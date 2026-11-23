//! Standalone static and dynamic ELF64 executable (`ET_EXEC`) writers.

use super::*;

/// Links internal relocations and emits a standalone 64-bit ELF executable (`ET_EXEC`)
/// with entry point `entry_sym_name` (e.g., `"_start"` or `"main"`).
pub fn emit_executable_elf(art: &Artifact, entry_sym_name: &str) -> Option<Vec<u8>> {
    let mut linked = art.clone();
    let is_be = linked.target.is_big_endian();
    let machine = elf_machine(linked.target.arch);

    // Find the entry symbol offset in `.text`:
    let entry_offset = linked
        .symbols
        .iter()
        .find(|s| s.name == entry_sym_name && s.section == Some(SectionId::Text))?
        .offset as u64;

    // Standard ELF64 base virtual address `0x0040_0000`:
    // File layout:
    //   0x000..0x040: Elf64_Ehdr (64 bytes)
    //   0x040..0x0B0: 2 x Elf64_Phdr (112 bytes: RX segment + RW segment)
    //   0x0B0..     : .text + .rodata (RX segment)
    let base_vaddr: u64 = 0x0040_0000;
    let text_file_off: u64 = 64 + 2 * 56; // 176 (0xB0)
    let text_vaddr = base_vaddr + text_file_off;
    let rodata_file_off = align_up_u64(text_file_off + (linked.text.len() as u64), 8);
    let rodata_vaddr = base_vaddr + rodata_file_off;

    let rx_filesz = rodata_file_off + (linked.rodata.len() as u64);
    let rw_file_off = align_up_u64(rx_filesz, 8);
    // Place RW data segment on the next 4 KiB page (`+ 0x1000`):
    let data_vaddr = base_vaddr + 0x1000 + (rw_file_off & 0xFFF);
    let bss_vaddr = data_vaddr + (linked.data.len() as u64);

    let section_vaddrs = [
        text_vaddr,
        rodata_vaddr,
        data_vaddr,
        bss_vaddr,
        0,
        0,
    ];
    if !linked.resolve_internal_relocs(&section_vaddrs) {
        return None;
    }

    let entry_vaddr = text_vaddr + entry_offset;
    let mut out = EndianBuf::new((rw_file_off as usize) + linked.data.len(), is_be);

    // 1. Elf64_Ehdr (64 bytes):
    out.push_bytes(&ELF_MAGIC);
    out.push_u8(ELFCLASS64);
    out.push_u8(if is_be { ELFDATA2MSB } else { ELFDATA2LSB });
    out.push_u8(EV_CURRENT);
    out.push_u8(ELFOSABI_NONE);
    out.push_u64(0);
    out.push_u16(ET_EXEC);
    out.push_u16(machine);
    out.push_u32(EV_CURRENT as u32);
    out.push_u64(entry_vaddr);
    out.push_u64(64); // e_phoff = 64
    out.push_u64(0);  // e_shoff = 0 (no section headers needed in standalone executable)
    out.push_u32(0);
    out.push_u16(64); // e_ehsize
    out.push_u16(56); // e_phentsize
    out.push_u16(2);  // e_phnum = 2
    out.push_u16(64);
    out.push_u16(0);
    out.push_u16(0);

    // 2. Program Header [0]: PT_LOAD (Read + Execute: Ehdr + Phdrs + .text + .rodata):
    write_phdr64(&mut out, PT_LOAD, PF_R | PF_X, 0, base_vaddr, base_vaddr, rx_filesz, rx_filesz, 0x1000);

    // 3. Program Header [1]: PT_LOAD (Read + Write: .data + .bss):
    let rw_filesz = linked.data.len() as u64;
    let rw_memsz = rw_filesz + linked.bss_size;
    write_phdr64(&mut out, PT_LOAD, PF_R | PF_W, rw_file_off, data_vaddr, data_vaddr, rw_filesz, rw_memsz, 0x1000);

    // 4. Write `.text`, `.rodata`, and `.data`:
    out.push_bytes(&linked.text);
    out.align_to(8);
    out.push_bytes(&linked.rodata);
    out.align_to(8);
    out.push_bytes(&linked.data);

    Some(out.buf)
}

/// Links internal relocations AND dynamic shared-library imports (`PT_INTERP`, `PT_DYNAMIC`,
/// `.dynsym`, `.dynstr`, `.hash`, `.rela.dyn` with `GLOB_DAT`, `.plt` stubs, and `.got`)
/// into a standalone 64-bit ELF dynamic executable (`ET_EXEC`).
///
/// `needed_libs` is a slice of `(soname, symbol_names)` pairs (e.g., `("libc.so.6", &["puts"])`
/// or `("libc.so.6", &[])` as a wildcard fallback).
pub fn emit_dynamic_executable_elf(
    art: &Artifact,
    entry_sym_name: &str,
    needed_libs: &[(&str, &[&str])],
) -> Option<Vec<u8>> {
    emit_dynamic_executable_elf_with_rpaths(art, entry_sym_name, needed_libs, &[])
}

/// Same as [`emit_dynamic_executable_elf`], additionally embedding `DT_RUNPATH` runtime
/// library search paths when `rpaths` is non-empty.
pub fn emit_dynamic_executable_elf_with_rpaths(
    art: &Artifact,
    entry_sym_name: &str,
    needed_libs: &[(&str, &[&str])],
    rpaths: &[&str],
) -> Option<Vec<u8>> {
    use alloc::string::String;
    use obsidian_ir::Arch;
    use obsidian_obj::RelocKind;

    const PT_DYNAMIC: u32 = 2;
    const PT_INTERP: u32 = 3;
    const PT_PHDR: u32 = 6;
    const DT_NULL: u64 = 0;
    const DT_NEEDED: u64 = 1;
    const DT_HASH: u64 = 4;
    const DT_STRTAB: u64 = 5;
    const DT_SYMTAB: u64 = 6;
    const DT_RELA: u64 = 7;
    const DT_RELASZ: u64 = 8;
    const DT_RELAENT: u64 = 9;
    const DT_STRSZ: u64 = 10;
    const DT_SYMENT: u64 = 11;
    const DT_RUNPATH: u64 = 29;
    const R_X86_64_GLOB_DAT: u64 = 6;
    const R_AARCH64_GLOB_DAT: u64 = 1025;

    let mut linked = art.clone();
    let is_be = linked.target.is_big_endian();
    let machine = elf_machine(linked.target.arch);
    let is_arm64 = linked.target.arch == Arch::AArch64;

    let entry_offset = linked
        .symbols
        .iter()
        .find(|s| s.name == entry_sym_name && s.section == Some(SectionId::Text))?
        .offset as u64;

    // Collect external symbols referenced by relocations:
    let mut imports: Vec<usize> = Vec::new();
    let mut sym_to_import: Vec<Option<usize>> = vec![None; linked.symbols.len()];
    for rel in &linked.relocs {
        let sidx = rel.sym.index();
        let sym = &linked.symbols[sidx];
        if sym.section.is_none() && sym_to_import[sidx].is_none() {
            // Confirm symbol is covered by `needed_libs`:
            let covered = needed_libs
                .iter()
                .any(|(_, syms)| syms.is_empty() || syms.iter().any(|&n| n == sym.name));
            if !covered {
                return None;
            }
            sym_to_import[sidx] = Some(imports.len());
            imports.push(sidx);
        }
    }

    if imports.is_empty() && needed_libs.is_empty() && rpaths.is_empty() {
        return emit_executable_elf(art, entry_sym_name);
    }

    let interp_bytes: &[u8] = match linked.target.arch {
        Arch::AArch64 => b"/lib/ld-linux-aarch64.so.1\0",
        Arch::X86_64 => b"/lib64/ld-linux-x86-64.so.2\0",
        _ => b"/lib64/ld-linux.so.2\0",
    };

    // Build `.dynstr`:
    let mut dynstr = Vec::with_capacity(128);
    dynstr.push(0);
    let mut lib_str_offs: Vec<u32> = Vec::with_capacity(needed_libs.len());
    for &(lib_name, _) in needed_libs {
        lib_str_offs.push(push_cstr(&mut dynstr, lib_name));
    }
    let runpath_str_off: Option<u32> = if !rpaths.is_empty() {
        let mut joined = String::new();
        for (i, &rp) in rpaths.iter().enumerate() {
            if i > 0 {
                joined.push(':');
            }
            joined.push_str(rp);
        }
        Some(push_cstr(&mut dynstr, &joined))
    } else {
        None
    };
    let mut sym_str_offs: Vec<u32> = Vec::with_capacity(imports.len());
    for &sidx in &imports {
        sym_str_offs.push(push_cstr(&mut dynstr, &linked.symbols[sidx].name));
    }

    // Build `.hash` (SysV hash table: nbucket=1, nchain=1+imports.len()):
    let nsyms = (1 + imports.len()) as u32;
    let mut hash_buf = EndianBuf::new(8 + (1 + nsyms as usize) * 4, is_be);
    hash_buf.push_u32(1); // nbucket
    hash_buf.push_u32(nsyms); // nchain
    hash_buf.push_u32(if nsyms > 1 { 1 } else { 0 }); // bucket[0]
    hash_buf.push_u32(0); // chain[0]
    for i in 1..nsyms {
        hash_buf.push_u32(if i + 1 < nsyms { i + 1 } else { 0 });
    }

    // Build `.dynsym` (24 bytes per Elf64_Sym):
    let mut dynsym_buf = EndianBuf::new((nsyms as usize) * 24, is_be);
    for _ in 0..24 {
        dynsym_buf.push_u8(0);
    }
    for &st_name in &sym_str_offs {
        dynsym_buf.push_u32(st_name);
        dynsym_buf.push_u8((STB_GLOBAL << 4) | STT_FUNC);
        dynsym_buf.push_u8(0);
        dynsym_buf.push_u16(0); // SHN_UNDEF
        dynsym_buf.push_u64(0);
        dynsym_buf.push_u64(0);
    }

    let base_vaddr: u64 = 0x0040_0000;
    let phdr_off: u64 = 64;
    let phdr_num: u64 = 5;
    let phdrs_end: u64 = phdr_off + phdr_num * 56; // 344

    // Layout inside RX PT_LOAD (starts at file_off=0, vaddr=base_vaddr):
    let interp_off = phdrs_end;
    let hash_off = align_up_u64(interp_off + interp_bytes.len() as u64, 4);
    let dynsym_off = align_up_u64(hash_off + hash_buf.buf.len() as u64, 8);
    let dynstr_off = dynsym_off + dynsym_buf.buf.len() as u64;
    let rela_off = align_up_u64(dynstr_off + dynstr.len() as u64, 8);
    let rela_size = (imports.len() as u64) * 24;
    let text_off = align_up_u64(rela_off + rela_size, 16);
    let stub_size: u64 = if is_arm64 { 12 } else { 6 };
    let plt_off = align_up_u64(text_off + linked.text.len() as u64, 16);
    let plt_size = (imports.len() as u64) * stub_size;
    let rodata_off = align_up_u64(plt_off + plt_size, 8);
    let rx_filesz = rodata_off + linked.rodata.len() as u64;

    // Layout inside RW PT_LOAD (placed on next 4 KiB page with matching page offset):
    let rw_file_off = align_up_u64(rx_filesz, 8);
    let rw_vaddr = align_up_u64(base_vaddr + rx_filesz, 0x1000) + (rw_file_off & 0xFFF);

    // `.dynamic`: N DT_NEEDED + optional DT_RUNPATH + 8 fixed tags + DT_NULL
    let dyn_entries = (needed_libs.len() + (runpath_str_off.is_some() as usize) + 9) as u64;
    let dynamic_off_in_rw: u64 = 0;
    let dynamic_size = dyn_entries * 16;
    let got_off_in_rw = align_up_u64(dynamic_off_in_rw + dynamic_size, 8);
    let got_size = (imports.len() as u64) * 8;
    let data_off_in_rw = align_up_u64(got_off_in_rw + got_size, 8);
    let bss_off_in_rw = align_up_u64(data_off_in_rw + linked.data.len() as u64, 8);
    let rw_filesz = data_off_in_rw + linked.data.len() as u64;
    let rw_memsz = bss_off_in_rw + linked.bss_size;

    let text_vaddr = base_vaddr + text_off;
    let plt_vaddr = base_vaddr + plt_off;
    let rodata_vaddr = base_vaddr + rodata_off;
    let dynamic_vaddr = rw_vaddr + dynamic_off_in_rw;
    let got_vaddr = rw_vaddr + got_off_in_rw;
    let data_vaddr = rw_vaddr + data_off_in_rw;
    let bss_vaddr = rw_vaddr + bss_off_in_rw;

    let sec_vaddr = |sec: SectionId| -> u64 {
        match sec {
            SectionId::Text => text_vaddr,
            SectionId::Rodata => rodata_vaddr,
            SectionId::Data => data_vaddr,
            SectionId::Bss => bss_vaddr,
            SectionId::Tdata => data_vaddr,
            SectionId::Tbss => bss_vaddr,
        }
    };

    // Build `.rela.dyn` (eager `GLOB_DAT` binding into `.got[i]`):
    let glob_dat_type = if is_arm64 {
        R_AARCH64_GLOB_DAT
    } else {
        R_X86_64_GLOB_DAT
    };
    let mut rela_buf = EndianBuf::new(rela_size as usize, is_be);
    for idx in 0..imports.len() {
        let r_offset = got_vaddr + (idx as u64) * 8;
        let sym_index = (idx as u64) + 1; // 1-based into `.dynsym`
        let r_info = (sym_index << 32) | glob_dat_type;
        rela_buf.push_u64(r_offset);
        rela_buf.push_u64(r_info);
        rela_buf.push_u64(0); // r_addend = 0
    }

    // Build `.plt` indirect-jump stubs targeting `.got[i]`:
    let mut plt_bytes = Vec::with_capacity(plt_size as usize);
    for idx in 0..imports.len() {
        let stub_v = plt_vaddr + (idx as u64) * stub_size;
        let got_slot_v = got_vaddr + (idx as u64) * 8;
        if is_arm64 {
            let page_delta = ((got_slot_v & !0xFFF) as i64) - ((stub_v & !0xFFF) as i64);
            let imm21 = (page_delta >> 12) as i32;
            let immlo = (imm21 as u32) & 0x3;
            let immhi = ((imm21 as u32) >> 2) & 0x7_FFFF;
            let adrp_x16: u32 = 0x9000_0010 | (immlo << 29) | (immhi << 5);
            let page_off = ((got_slot_v & 0xFFF) >> 3) as u32;
            let ldr_x16: u32 = 0xF940_0210 | (page_off << 10);
            let br_x16: u32 = 0xD61F_0200;
            plt_bytes.extend_from_slice(&adrp_x16.to_le_bytes());
            plt_bytes.extend_from_slice(&ldr_x16.to_le_bytes());
            plt_bytes.extend_from_slice(&br_x16.to_le_bytes());
        } else {
            let disp32 = (got_slot_v as i64).wrapping_sub(stub_v as i64 + 6) as i32;
            plt_bytes.push(0xFF);
            plt_bytes.push(0x25);
            plt_bytes.extend_from_slice(&disp32.to_le_bytes());
        }
    }

    // Apply all internal & external relocations:
    let relocs = linked.relocs.clone();
    for rel in &relocs {
        let sidx = rel.sym.index();
        let sym = &linked.symbols[sidx];
        let sym_vaddr = if let Some(sec) = sym.section {
            sec_vaddr(sec) + (sym.offset as u64)
        } else if let Some(imp_slot) = sym_to_import[sidx] {
            match rel.kind {
                RelocKind::AArch64GotPage21
                | RelocKind::AArch64GotPageOff12Ldr64
                | RelocKind::GotPcRel32 => {
                    got_vaddr + (imp_slot as u64) * 8
                }
                _ => plt_vaddr + (imp_slot as u64) * stub_size,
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

    // Build `.dynamic`:
    let mut dynamic_buf = EndianBuf::new(dynamic_size as usize, is_be);
    for &str_off in &lib_str_offs {
        dynamic_buf.push_u64(DT_NEEDED);
        dynamic_buf.push_u64(str_off as u64);
    }
    if let Some(rp_off) = runpath_str_off {
        dynamic_buf.push_u64(DT_RUNPATH);
        dynamic_buf.push_u64(rp_off as u64);
    }
    dynamic_buf.push_u64(DT_HASH);
    dynamic_buf.push_u64(base_vaddr + hash_off);
    dynamic_buf.push_u64(DT_STRTAB);
    dynamic_buf.push_u64(base_vaddr + dynstr_off);
    dynamic_buf.push_u64(DT_SYMTAB);
    dynamic_buf.push_u64(base_vaddr + dynsym_off);
    dynamic_buf.push_u64(DT_RELA);
    dynamic_buf.push_u64(base_vaddr + rela_off);
    dynamic_buf.push_u64(DT_RELASZ);
    dynamic_buf.push_u64(rela_size);
    dynamic_buf.push_u64(DT_RELAENT);
    dynamic_buf.push_u64(24);
    dynamic_buf.push_u64(DT_STRSZ);
    dynamic_buf.push_u64(dynstr.len() as u64);
    dynamic_buf.push_u64(DT_SYMENT);
    dynamic_buf.push_u64(24);
    dynamic_buf.push_u64(DT_NULL);
    dynamic_buf.push_u64(0);

    let entry_vaddr = text_vaddr + entry_offset;
    let mut out = EndianBuf::new((rw_file_off + rw_filesz) as usize, is_be);

    // 1. Elf64_Ehdr (64 bytes):
    out.push_bytes(&ELF_MAGIC);
    out.push_u8(ELFCLASS64);
    out.push_u8(if is_be { ELFDATA2MSB } else { ELFDATA2LSB });
    out.push_u8(EV_CURRENT);
    out.push_u8(ELFOSABI_NONE);
    out.push_u64(0);
    out.push_u16(ET_EXEC);
    out.push_u16(machine);
    out.push_u32(EV_CURRENT as u32);
    out.push_u64(entry_vaddr);
    out.push_u64(phdr_off);
    out.push_u64(0);
    out.push_u32(0);
    out.push_u16(64);
    out.push_u16(56);
    out.push_u16(phdr_num as u16);
    out.push_u16(64);
    out.push_u16(0);
    out.push_u16(0);

    // 2. Five Program Headers: PT_PHDR, PT_INTERP, PT_LOAD (RX), PT_LOAD (RW), PT_DYNAMIC
    write_phdr64(
        &mut out,
        PT_PHDR,
        PF_R,
        phdr_off,
        base_vaddr + phdr_off,
        base_vaddr + phdr_off,
        phdr_num * 56,
        phdr_num * 56,
        8,
    );
    write_phdr64(
        &mut out,
        PT_INTERP,
        PF_R,
        interp_off,
        base_vaddr + interp_off,
        base_vaddr + interp_off,
        interp_bytes.len() as u64,
        interp_bytes.len() as u64,
        1,
    );
    write_phdr64(
        &mut out,
        PT_LOAD,
        PF_R | PF_X,
        0,
        base_vaddr,
        base_vaddr,
        rx_filesz,
        rx_filesz,
        0x1000,
    );
    write_phdr64(
        &mut out,
        PT_LOAD,
        PF_R | PF_W,
        rw_file_off,
        rw_vaddr,
        rw_vaddr,
        rw_filesz,
        rw_memsz,
        0x1000,
    );
    write_phdr64(
        &mut out,
        PT_DYNAMIC,
        PF_R | PF_W,
        rw_file_off + dynamic_off_in_rw,
        dynamic_vaddr,
        dynamic_vaddr,
        dynamic_size,
        dynamic_size,
        8,
    );

    // 3. Emit RX payload:
    out.buf.resize(interp_off as usize, 0);
    out.push_bytes(interp_bytes);
    out.buf.resize(hash_off as usize, 0);
    out.push_bytes(&hash_buf.buf);
    out.buf.resize(dynsym_off as usize, 0);
    out.push_bytes(&dynsym_buf.buf);
    out.buf.resize(dynstr_off as usize, 0);
    out.push_bytes(&dynstr);
    out.buf.resize(rela_off as usize, 0);
    out.push_bytes(&rela_buf.buf);
    out.buf.resize(text_off as usize, 0);
    out.push_bytes(&linked.text);
    out.buf.resize(plt_off as usize, 0);
    out.push_bytes(&plt_bytes);
    out.buf.resize(rodata_off as usize, 0);
    out.push_bytes(&linked.rodata);

    // 4. Emit RW payload (`.dynamic`, `.got`, `.data`):
    out.buf.resize((rw_file_off + dynamic_off_in_rw) as usize, 0);
    out.push_bytes(&dynamic_buf.buf);
    out.buf.resize((rw_file_off + got_off_in_rw + got_size) as usize, 0);
    out.buf.resize((rw_file_off + data_off_in_rw) as usize, 0);
    out.push_bytes(&linked.data);

    Some(out.buf)
}

