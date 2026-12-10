//! Stub generation, in-place relocation patching, `__LINKEDIT` table builders, and Universal Fat Binary emission.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use obsidian_obj::RelocKind;
use super::super::*;

const BIND_OPCODE_DONE: u8 = 0x00;
const BIND_OPCODE_SET_DYLIB_ORDINAL_IMM: u8 = 0x10;
const BIND_OPCODE_SET_DYLIB_ORDINAL_ULEB: u8 = 0x20;
const BIND_OPCODE_SET_SYMBOL_TRAILING_FLAGS_IMM: u8 = 0x40;
const BIND_OPCODE_SET_TYPE_IMM: u8 = 0x50;
const BIND_TYPE_POINTER: u8 = 1;
const BIND_OPCODE_SET_SEGMENT_AND_OFFSET_ULEB: u8 = 0x70;
const BIND_OPCODE_DO_BIND: u8 = 0x90;

pub(super) struct LinkeditTables {
    pub bind_bytes: Vec<u8>,
    pub chained_bytes: Vec<u8>,
    pub export_bytes: Vec<u8>,
    pub nlists: Vec<(u32, u8, u8, u16, u64)>,
    pub strtab: Vec<u8>,
    pub indirect_syms: Vec<u32>,
    pub nlocalsym: u32,
    pub nextdefsym: u32,
    pub iundefsym: u32,
    pub nundefsym: u32,
}

/// Generates `__TEXT,__stubs` indirect-jump machine code targeting `__DATA,__got[i]`.
pub(super) fn generate_stubs(
    num_imports: usize,
    stubs_vm: u64,
    got_vm: u64,
    stub_size: u64,
    is_arm64: bool,
) -> Vec<u8> {
    let mut stubs_bytes = Vec::with_capacity((num_imports as u64 * stub_size) as usize);
    for idx in 0..num_imports {
        let stub_v = stubs_vm + (idx as u64) * stub_size;
        let got_slot_v = got_vm + (idx as u64) * 8;
        if is_arm64 {
            let page_delta = ((got_slot_v & !0xFFF) as i64) - ((stub_v & !0xFFF) as i64);
            let imm21 = (page_delta >> 12) as i32;
            let immlo = (imm21 as u32) & 0x3;
            let immhi = ((imm21 as u32) >> 2) & 0x7_FFFF;
            let adrp_x16: u32 = 0x9000_0010 | (immlo << 29) | (immhi << 5);
            let page_off = ((got_slot_v & 0xFFF) >> 3) as u32;
            let ldr_x16: u32 = 0xF940_0210 | (page_off << 10);
            let br_x16: u32 = 0xD61F_0200;
            stubs_bytes.extend_from_slice(&adrp_x16.to_le_bytes());
            stubs_bytes.extend_from_slice(&ldr_x16.to_le_bytes());
            stubs_bytes.extend_from_slice(&br_x16.to_le_bytes());
        } else {
            let disp32 = (got_slot_v as i64).wrapping_sub(stub_v as i64 + 6) as i32;
            stubs_bytes.push(0xFF);
            stubs_bytes.push(0x25);
            stubs_bytes.extend_from_slice(&disp32.to_le_bytes());
        }
    }
    stubs_bytes
}

/// Applies all internal and dynamic relocations in place across `.text` / `.rodata` / `.data`.
pub(super) fn apply_exec_relocs(
    linked: &mut Artifact,
    sym_to_import_slot: &[Option<usize>],
    got_vm: u64,
    stubs_vm: u64,
    stub_size: u64,
    sec_vaddr: &dyn Fn(SectionId) -> u64,
) -> Option<()> {
    let is_be = linked.target.is_big_endian();
    let relocs = linked.relocs.clone();
    for rel in &relocs {
        let sidx = rel.sym.index();
        let target_sym = &linked.symbols[sidx];
        let sym_vaddr = if let Some(target_sec) = target_sym.section {
            sec_vaddr(target_sec) + (target_sym.offset as u64)
        } else if let Some(imp_slot) = sym_to_import_slot[sidx] {
            match rel.kind {
                RelocKind::AArch64GotPage21
                | RelocKind::AArch64GotPageOff12Ldr64
                | RelocKind::GotPcRel32 => got_vm + (imp_slot as u64) * 8,
                _ => stubs_vm + (imp_slot as u64) * stub_size,
            }
        } else {
            return None;
        };
        let patch_vaddr = sec_vaddr(rel.section) + (rel.offset as u64);
        let sec_buf = linked.section_bytes_mut(rel.section)?;
        if !rel.kind.apply_in_place(
            sec_buf,
            rel.offset as usize,
            patch_vaddr,
            sym_vaddr,
            rel.addend,
            is_be,
        ) {
            return None;
        }
    }
    Some(())
}

/// Builds bind opcodes (or chained fixups + export trie), `nlist_64` symtab, indirect symtab, and strtab.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_linkedit_tables(
    linked: &Artifact,
    imports: &[(usize, u32)],
    use_chained_fixups: bool,
    has_data_seg: bool,
    has_rodata: bool,
    has_data: bool,
    has_bss: bool,
    text_nsects: u32,
    base_vm: u64,
    data_seg_fileoff: u64,
    page_size: u64,
    sec_vaddr: &dyn Fn(SectionId) -> u64,
) -> LinkeditTables {
    let has_imports = !imports.is_empty();
    let mut bind_bytes: Vec<u8> = Vec::new();
    let mut chained_bytes: Vec<u8> = Vec::new();
    let mut export_bytes: Vec<u8> = Vec::new();
    if use_chained_fixups {
        let num_segments: u32 = 3 + (has_data_seg as u32);
        let chained_imports: Vec<(String, u32)> = imports
            .iter()
            .map(|&(sidx, ord)| (format!("_{}", linked.symbols[sidx].name), ord))
            .collect();
        chained_bytes = encode_chained_fixups(
            &chained_imports,
            num_segments,
            2, // 0=__PAGEZERO, 1=__TEXT, 2=__DATA
            data_seg_fileoff,
            page_size as u16,
        );
        let mut export_entries: Vec<(String, u64)> = Vec::new();
        for sym in &linked.symbols {
            if sym.linkage != Linkage::Local
                && sym.visibility != obsidian_ir::Visibility::Hidden
                && sym.kind != SymbolKind::Extern
            {
                if let Some(sec) = sym.section {
                    let sym_off = sec_vaddr(sec) + (sym.offset as u64) - base_vm;
                    export_entries.push((format!("_{}", sym.name), sym_off));
                }
            }
        }
        export_bytes = encode_export_trie(&export_entries);
    } else if has_imports {
        for (slot, &(sidx, dylib_ord)) in imports.iter().enumerate() {
            if dylib_ord <= 15 {
                bind_bytes.push(BIND_OPCODE_SET_DYLIB_ORDINAL_IMM | (dylib_ord as u8));
            } else {
                bind_bytes.push(BIND_OPCODE_SET_DYLIB_ORDINAL_ULEB);
                push_uleb128(&mut bind_bytes, dylib_ord as u64);
            }
            bind_bytes.push(BIND_OPCODE_SET_SYMBOL_TRAILING_FLAGS_IMM);
            bind_bytes.push(b'_');
            bind_bytes.extend_from_slice(linked.symbols[sidx].name.as_bytes());
            bind_bytes.push(0);
            bind_bytes.push(BIND_OPCODE_SET_TYPE_IMM | BIND_TYPE_POINTER);
            bind_bytes.push(BIND_OPCODE_SET_SEGMENT_AND_OFFSET_ULEB | 2);
            push_uleb128(&mut bind_bytes, (slot as u64) * 8);
            bind_bytes.push(BIND_OPCODE_DO_BIND);
        }
        bind_bytes.push(BIND_OPCODE_DONE);
        align_vec(&mut bind_bytes, 8);
    }

    let sect_rodata: u8 = if has_rodata { (2 + (has_imports as u32)) as u8 } else { 0 };
    let sect_data: u8 = if has_data { (text_nsects + 1 + (has_imports as u32)) as u8 } else { 0 };
    let sect_bss: u8 = if has_bss { (text_nsects + 1 + (has_imports as u32) + (has_data as u32)) as u8 } else { 0 };

    let mut strtab: Vec<u8> = alloc::vec![0];
    let mut nlists: Vec<(u32, u8, u8, u16, u64)> = Vec::new();
    let sec_num = |s: SectionId| -> u8 {
        match s {
            SectionId::Text => 1,
            SectionId::Rodata => sect_rodata,
            SectionId::Data | SectionId::Tdata => sect_data,
            SectionId::Bss | SectionId::Tbss => sect_bss,
        }
    };
    for sym in &linked.symbols {
        if sym.linkage == Linkage::Local && sym.kind != SymbolKind::Extern {
            if let Some(sec) = sym.section {
                let strx = push_darwin_sym(&mut strtab, &sym.name);
                nlists.push((strx, N_SECT, sec_num(sec), 0, sec_vaddr(sec) + (sym.offset as u64)));
            }
        }
    }
    let nlocalsym = nlists.len() as u32;
    for sym in &linked.symbols {
        if sym.linkage != Linkage::Local && sym.kind != SymbolKind::Extern {
            if let Some(sec) = sym.section {
                let strx = push_darwin_sym(&mut strtab, &sym.name);
                let n_type = if sym.visibility == obsidian_ir::Visibility::Hidden {
                    N_SECT | N_EXT | N_PEXT
                } else {
                    N_SECT | N_EXT
                };
                nlists.push((strx, n_type, sec_num(sec), 0, sec_vaddr(sec) + (sym.offset as u64)));
            }
        }
    }
    let nextdefsym = (nlists.len() as u32) - nlocalsym;
    let iundefsym = nlocalsym + nextdefsym;
    for &(sidx, dylib_ord) in imports {
        let strx = push_darwin_sym(&mut strtab, &linked.symbols[sidx].name);
        let n_desc = ((dylib_ord as u16) & 0xFF) << 8;
        nlists.push((strx, N_UNDF | N_EXT, 0, n_desc, 0));
    }
    let nundefsym = imports.len() as u32;
    align_vec(&mut strtab, 8);

    let mut indirect_syms: Vec<u32> = Vec::with_capacity((nundefsym as usize) * 2);
    if has_imports {
        for k in 0..nundefsym {
            indirect_syms.push(iundefsym + k);
        }
        for k in 0..nundefsym {
            indirect_syms.push(iundefsym + k);
        }
    }
    LinkeditTables {
        bind_bytes,
        chained_bytes,
        export_bytes,
        nlists,
        strtab,
        indirect_syms,
        nlocalsym,
        nextdefsym,
        iundefsym,
        nundefsym,
    }
}

/// Combines an `x86_64` Mach-O binary and an `arm64` Mach-O binary into a single
/// Apple Universal Fat Binary (`FAT_MAGIC = 0xCAFEBABE`, 16 KiB page-aligned slices).
pub fn emit_universal_macho(x86_64_macho: &[u8], arm64_macho: &[u8]) -> Vec<u8> {
    // 16 KiB (`0x4000`, `2^14`) alignment required by macOS ARM64 kernel loader:
    let page_align: usize = 0x4000;
    let x86_off = page_align;
    let arm_off = align_up_usize(x86_off + x86_64_macho.len(), page_align);
    let total_len = arm_off + arm64_macho.len();

    let mut out = Vec::with_capacity(total_len);

    // `fat_header` (8 bytes, Big-Endian!):
    out.extend_from_slice(&FAT_MAGIC.to_be_bytes());
    out.extend_from_slice(&2u32.to_be_bytes()); // nfat_arch = 2

    // `fat_arch[0]` (`x86_64`, 20 bytes, Big-Endian!):
    out.extend_from_slice(&CPU_TYPE_X86_64.to_be_bytes());
    out.extend_from_slice(&CPU_SUBTYPE_X86_64_ALL.to_be_bytes());
    out.extend_from_slice(&(x86_off as u32).to_be_bytes());
    out.extend_from_slice(&(x86_64_macho.len() as u32).to_be_bytes());
    out.extend_from_slice(&14u32.to_be_bytes()); // align = 2^14 (16384)

    // `fat_arch[1]` (`arm64`, 20 bytes, Big-Endian!):
    out.extend_from_slice(&CPU_TYPE_ARM64.to_be_bytes());
    out.extend_from_slice(&CPU_SUBTYPE_ARM64_ALL.to_be_bytes());
    out.extend_from_slice(&(arm_off as u32).to_be_bytes());
    out.extend_from_slice(&(arm64_macho.len() as u32).to_be_bytes());
    out.extend_from_slice(&14u32.to_be_bytes()); // align = 2^14 (16384)

    out.resize(x86_off, 0);
    out.extend_from_slice(x86_64_macho);
    out.resize(arm_off, 0);
    out.extend_from_slice(arm64_macho);
    out
}

