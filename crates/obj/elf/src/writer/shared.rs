//! Standalone 64-bit ELF shared object (`.so`, `ET_DYN`) and Position-Independent Executable
//! (PIE, `ET_DYN` + `PT_INTERP` + `DF_1_PIE`) writers.

use obsidian_ir::Arch;
use obsidian_obj::RelocKind;

use super::*;

/// Standard SysV ELF symbol hash function (`DT_HASH`).
fn elf_hash(name: &[u8]) -> u32 {
    let mut h: u32 = 0;
    for &b in name {
        h = (h << 4).wrapping_add(b as u32);
        let g = h & 0xF000_0000;
        if g != 0 {
            h ^= g >> 24;
        }
        h &= !g;
    }
    h
}

/// Links internal relocations, exported symbols (`.dynsym`/`.dynstr`/`.hash`), and dynamic
/// shared-library imports (`.rela.dyn` `GLOB_DAT` + `RELATIVE`, `.plt`, `.got`) into a
/// standalone 64-bit ELF shared library (`.so`, `ET_DYN`) with `DT_SONAME`.
pub fn emit_shared_elf(
    art: &Artifact,
    soname: &str,
    needed_libs: &[(&str, &[&str])],
) -> Option<Vec<u8>> {
    emit_shared_elf_with_rpaths(art, soname, needed_libs, &[])
}

/// Same as [`emit_shared_elf`], additionally embedding `DT_RUNPATH` runtime library search
/// paths when `rpaths` is non-empty.
pub fn emit_shared_elf_with_rpaths(
    art: &Artifact,
    soname: &str,
    needed_libs: &[(&str, &[&str])],
    rpaths: &[&str],
) -> Option<Vec<u8>> {
    let soname_opt = if soname.is_empty() { None } else { Some(soname) };
    emit_et_dyn_elf(art, None, soname_opt, needed_libs, rpaths)
}

/// Links internal relocations, exported symbols, and dynamic shared-library imports into a
/// standalone 64-bit ELF Position-Independent Executable (PIE, `ET_DYN` with `PT_INTERP`,
/// `e_entry`, and `DT_FLAGS_1 = DF_1_PIE`).
pub fn emit_pie_executable_elf(
    art: &Artifact,
    entry_sym_name: &str,
    needed_libs: &[(&str, &[&str])],
) -> Option<Vec<u8>> {
    emit_pie_executable_elf_with_rpaths(art, entry_sym_name, needed_libs, &[])
}

/// Same as [`emit_pie_executable_elf`], additionally embedding `DT_RUNPATH` runtime library
/// search paths when `rpaths` is non-empty.
pub fn emit_pie_executable_elf_with_rpaths(
    art: &Artifact,
    entry_sym_name: &str,
    needed_libs: &[(&str, &[&str])],
    rpaths: &[&str],
) -> Option<Vec<u8>> {
    emit_et_dyn_elf(art, Some(entry_sym_name), None, needed_libs, rpaths)
}

fn emit_et_dyn_elf(
    art: &Artifact,
    entry_sym_name: Option<&str>,
    soname: Option<&str>,
    needed_libs: &[(&str, &[&str])],
    rpaths: &[&str],
) -> Option<Vec<u8>> {
    use alloc::string::String;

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
    const DT_SONAME: u64 = 14;
    const DT_RUNPATH: u64 = 29;
    const DT_RELACOUNT: u64 = 0x6FFF_FFF9;
    const DT_FLAGS_1: u64 = 0x6FFF_FFFB;
    const DF_1_PIE: u64 = 0x0800_0000;
    const R_X86_64_GLOB_DAT: u64 = 6;
    const R_X86_64_RELATIVE: u64 = 8;
    const R_AARCH64_GLOB_DAT: u64 = 1025;
    const R_AARCH64_RELATIVE: u64 = 1027;

    let mut linked = art.clone();
    let is_be = linked.target.is_big_endian();
    let machine = elf_machine(linked.target.arch);
    let is_arm64 = linked.target.arch == Arch::AArch64;
    let is_pie = entry_sym_name.is_some();

    let entry_offset: Option<u64> = if let Some(entry_name) = entry_sym_name {
        let off = linked
            .symbols
            .iter()
            .find(|s| s.name == entry_name && s.section == Some(SectionId::Text))?
            .offset as u64;
        Some(off)
    } else {
        None
    };

    // 1. Collect exported defined global symbols for `.dynsym` (excluding `Visibility::Hidden`):
    let mut exports: Vec<usize> = Vec::new();
    for (sidx, sym) in linked.symbols.iter().enumerate() {
        if sym.linkage != Linkage::Local
            && sym.visibility != obsidian_ir::Visibility::Hidden
            && sym.kind != SymbolKind::Extern
            && sym.section.is_some()
        {
            exports.push(sidx);
        }
    }

    // 2. Collect referenced external symbols for `.dynsym` + `.got` + `.plt`,
    //    and count internal `Abs64` relocations that require `R_*_RELATIVE` entries:
    let mut imports: Vec<usize> = Vec::new();
    let mut sym_to_import: Vec<Option<usize>> = vec![None; linked.symbols.len()];
    let mut num_relatives: usize = 0;

    for rel in &linked.relocs {
        let sidx = rel.sym.index();
        let sym = &linked.symbols[sidx];
        if sym.section.is_none() {
            if sym_to_import[sidx].is_none() {
                let covered = needed_libs
                    .iter()
                    .any(|(_, syms)| syms.is_empty() || syms.iter().any(|&n| n == sym.name));
                if !covered {
                    return None;
                }
                sym_to_import[sidx] = Some(imports.len());
                imports.push(sidx);
            }
        } else if rel.kind == RelocKind::Abs64 {
            num_relatives += 1;
        }
    }

    let interp_bytes: &[u8] = if is_pie {
        match linked.target.arch {
            Arch::AArch64 => b"/lib/ld-linux-aarch64.so.1\0",
            Arch::X86_64 => b"/lib64/ld-linux-x86-64.so.2\0",
            _ => b"/lib64/ld-linux.so.2\0",
        }
    } else {
        &[]
    };

    // 3. Build `.dynstr`:
    let mut dynstr = Vec::with_capacity(256);
    dynstr.push(0);
    let mut lib_str_offs: Vec<u32> = Vec::with_capacity(needed_libs.len());
    for &(lib_name, _) in needed_libs {
        lib_str_offs.push(push_cstr(&mut dynstr, lib_name));
    }
    let soname_str_off: Option<u32> = soname.map(|s| push_cstr(&mut dynstr, s));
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
    let mut export_str_offs: Vec<u32> = Vec::with_capacity(exports.len());
    for &sidx in &exports {
        export_str_offs.push(push_cstr(&mut dynstr, &linked.symbols[sidx].name));
    }
    let mut import_str_offs: Vec<u32> = Vec::with_capacity(imports.len());
    for &sidx in &imports {
        import_str_offs.push(push_cstr(&mut dynstr, &linked.symbols[sidx].name));
    }

    // 4. Build SysV `.hash` table over `[null, exports..., imports...]`:
    let nsyms = 1 + exports.len() + imports.len();
    let nbucket = nsyms.max(1);
    let mut buckets = vec![0u32; nbucket];
    let mut chains = vec![0u32; nsyms];
    for (i, &sidx) in exports.iter().enumerate() {
        let dynsym_idx = (1 + i) as u32;
        let b = (elf_hash(linked.symbols[sidx].name.as_bytes()) as usize) % nbucket;
        chains[dynsym_idx as usize] = buckets[b];
        buckets[b] = dynsym_idx;
    }
    for (i, &sidx) in imports.iter().enumerate() {
        let dynsym_idx = (1 + exports.len() + i) as u32;
        let b = (elf_hash(linked.symbols[sidx].name.as_bytes()) as usize) % nbucket;
        chains[dynsym_idx as usize] = buckets[b];
        buckets[b] = dynsym_idx;
    }
    let mut hash_buf = EndianBuf::new((2 + nbucket + nsyms) * 4, is_be);
    hash_buf.push_u32(nbucket as u32);
    hash_buf.push_u32(nsyms as u32);
    for &b in &buckets {
        hash_buf.push_u32(b);
    }
    for &c in &chains {
        hash_buf.push_u32(c);
    }

    // 5. Compute file & virtual layout (base_vaddr = 0 for ET_DYN):
    let base_vaddr: u64 = 0;
    let phdr_off: u64 = 64;
    let phdr_num: u64 = if is_pie { 5 } else { 4 };
    let phdrs_end: u64 = phdr_off + phdr_num * 56;

    let interp_off = phdrs_end;
    let hash_off = align_up_u64(interp_off + (interp_bytes.len() as u64), 4);
    let dynsym_off = align_up_u64(hash_off + (hash_buf.buf.len() as u64), 8);
    let dynsym_size = (nsyms as u64) * 24;
    let dynstr_off = dynsym_off + dynsym_size;
    let rela_off = align_up_u64(dynstr_off + (dynstr.len() as u64), 8);
    let total_relas = num_relatives + imports.len();
    let rela_size = (total_relas as u64) * 24;
    let text_off = align_up_u64(rela_off + rela_size, 16);
    let stub_size: u64 = if is_arm64 { 12 } else { 6 };
    let plt_off = align_up_u64(text_off + (linked.text.len() as u64), 16);
    let plt_size = (imports.len() as u64) * stub_size;
    let rodata_off = align_up_u64(plt_off + plt_size, 8);
    let rx_filesz = rodata_off + (linked.rodata.len() as u64);

    // RW segment on the next 4 KiB page with matching page offset:
    let rw_file_off = align_up_u64(rx_filesz, 8);
    let rw_vaddr = align_up_u64(base_vaddr + rx_filesz, 0x1000) + (rw_file_off & 0xFFF);

    // Count exact `.dynamic` entries:
    let dyn_entries: u64 = (needed_libs.len() as u64)
        + (soname_str_off.is_some() as u64)
        + (runpath_str_off.is_some() as u64)
        + 5 // HASH, STRTAB, SYMTAB, STRSZ, SYMENT
        + (if total_relas > 0 { 3 } else { 0 }) // RELA, RELASZ, RELAENT
        + (if num_relatives > 0 { 1 } else { 0 }) // RELACOUNT
        + (if is_pie { 1 } else { 0 }) // FLAGS_1 = DF_1_PIE
        + 1; // DT_NULL
    let dynamic_off_in_rw: u64 = 0;
    let dynamic_size = dyn_entries * 16;
    let got_off_in_rw = align_up_u64(dynamic_off_in_rw + dynamic_size, 8);
    let got_size = (imports.len() as u64) * 8;
    let data_off_in_rw = align_up_u64(got_off_in_rw + got_size, 8);
    let bss_off_in_rw = align_up_u64(data_off_in_rw + (linked.data.len() as u64), 8);
    let rw_filesz = data_off_in_rw + (linked.data.len() as u64);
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

    // 6. Populate `.dynsym` (null + exported defined symbols + imported undefined symbols):
    let mut dynsym_buf = EndianBuf::new(dynsym_size as usize, is_be);
    for _ in 0..24 {
        dynsym_buf.push_u8(0);
    }
    for (ei, &sidx) in exports.iter().enumerate() {
        let sym = &linked.symbols[sidx];
        let sec = sym.section.unwrap();
        let st_shndx: u16 = match sec {
            SectionId::Text | SectionId::Rodata => 1,
            SectionId::Data | SectionId::Bss | SectionId::Tdata | SectionId::Tbss => 2,
        };
        let st_value = sec_vaddr(sec) + (sym.offset as u64);
        let bind = if sym.linkage == Linkage::Weak { STB_WEAK } else { STB_GLOBAL };
        let st_other = match sym.visibility {
            obsidian_ir::Visibility::Protected => STV_PROTECTED,
            _ => STV_DEFAULT,
        };
        dynsym_buf.push_u32(export_str_offs[ei]);
        dynsym_buf.push_u8((bind << 4) | map_sym_type(sym.kind));
        dynsym_buf.push_u8(st_other);
        dynsym_buf.push_u16(st_shndx);
        dynsym_buf.push_u64(st_value);
        dynsym_buf.push_u64(sym.size as u64);
    }
    for &st_name in &import_str_offs {
        dynsym_buf.push_u32(st_name);
        dynsym_buf.push_u8((STB_GLOBAL << 4) | STT_FUNC);
        dynsym_buf.push_u8(0);
        dynsym_buf.push_u16(SHN_UNDEF);
        dynsym_buf.push_u64(0);
        dynsym_buf.push_u64(0);
    }

    // 7. Build `.plt` indirect-jump stubs targeting `.got[i]`:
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

    // 8. Apply all internal & external relocations and emit `.rela.dyn` (`RELATIVE` first, then `GLOB_DAT`):
    let relative_type = if is_arm64 {
        R_AARCH64_RELATIVE
    } else {
        R_X86_64_RELATIVE
    };
    let glob_dat_type = if is_arm64 {
        R_AARCH64_GLOB_DAT
    } else {
        R_X86_64_GLOB_DAT
    };
    let mut rela_buf = EndianBuf::new(rela_size as usize, is_be);

    let relocs = linked.relocs.clone();
    for rel in &relocs {
        let sidx = rel.sym.index();
        let sym = &linked.symbols[sidx];
        let patch_vaddr = sec_vaddr(rel.section) + (rel.offset as u64);
        let sym_vaddr = if let Some(sec) = sym.section {
            let v = sec_vaddr(sec) + (sym.offset as u64);
            if rel.kind == RelocKind::Abs64 {
                let addend_val = (v as i64).wrapping_add(rel.addend) as u64;
                rela_buf.push_u64(patch_vaddr);
                rela_buf.push_u64(relative_type);
                rela_buf.push_u64(addend_val);
            }
            v
        } else if let Some(imp_slot) = sym_to_import[sidx] {
            match rel.kind {
                RelocKind::AArch64GotPage21
                | RelocKind::AArch64GotPageOff12Ldr64
                | RelocKind::GotPcRel32 => got_vaddr + (imp_slot as u64) * 8,
                _ => plt_vaddr + (imp_slot as u64) * stub_size,
            }
        } else {
            return None;
        };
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

    for idx in 0..imports.len() {
        let r_offset = got_vaddr + (idx as u64) * 8;
        let sym_index = (1 + exports.len() + idx) as u64;
        let r_info = (sym_index << 32) | glob_dat_type;
        rela_buf.push_u64(r_offset);
        rela_buf.push_u64(r_info);
        rela_buf.push_u64(0);
    }
    debug_assert_eq!(rela_buf.buf.len() as u64, rela_size);

    // 9. Build `.dynamic`:
    let mut dynamic_buf = EndianBuf::new(dynamic_size as usize, is_be);
    for &str_off in &lib_str_offs {
        dynamic_buf.push_u64(DT_NEEDED);
        dynamic_buf.push_u64(str_off as u64);
    }
    if let Some(so_off) = soname_str_off {
        dynamic_buf.push_u64(DT_SONAME);
        dynamic_buf.push_u64(so_off as u64);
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
    dynamic_buf.push_u64(DT_STRSZ);
    dynamic_buf.push_u64(dynstr.len() as u64);
    dynamic_buf.push_u64(DT_SYMENT);
    dynamic_buf.push_u64(24);
    if total_relas > 0 {
        dynamic_buf.push_u64(DT_RELA);
        dynamic_buf.push_u64(base_vaddr + rela_off);
        dynamic_buf.push_u64(DT_RELASZ);
        dynamic_buf.push_u64(rela_size);
        dynamic_buf.push_u64(DT_RELAENT);
        dynamic_buf.push_u64(24);
    }
    if num_relatives > 0 {
        dynamic_buf.push_u64(DT_RELACOUNT);
        dynamic_buf.push_u64(num_relatives as u64);
    }
    if is_pie {
        dynamic_buf.push_u64(DT_FLAGS_1);
        dynamic_buf.push_u64(DF_1_PIE);
    }
    dynamic_buf.push_u64(DT_NULL);
    dynamic_buf.push_u64(0);
    debug_assert_eq!(dynamic_buf.buf.len() as u64, dynamic_size);

    let entry_vaddr = entry_offset.map(|off| text_vaddr + off).unwrap_or(0);
    let mut out = EndianBuf::new((rw_file_off + rw_filesz) as usize, is_be);

    // 10. Elf64_Ehdr (`ET_DYN`):
    out.push_bytes(&ELF_MAGIC);
    out.push_u8(ELFCLASS64);
    out.push_u8(if is_be { ELFDATA2MSB } else { ELFDATA2LSB });
    out.push_u8(EV_CURRENT);
    out.push_u8(ELFOSABI_NONE);
    out.push_u64(0);
    out.push_u16(ET_DYN);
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

    // 11. Program Headers: PT_PHDR, [PT_INTERP], PT_LOAD (RX), PT_LOAD (RW), PT_DYNAMIC:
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
    if is_pie {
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
    }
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

    // 12. Emit RX payload:
    if is_pie {
        out.buf.resize(interp_off as usize, 0);
        out.push_bytes(interp_bytes);
    }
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

    // 13. Emit RW payload (`.dynamic`, `.got`, `.data`):
    out.buf.resize((rw_file_off + dynamic_off_in_rw) as usize, 0);
    out.push_bytes(&dynamic_buf.buf);
    out.buf.resize((rw_file_off + got_off_in_rw + got_size) as usize, 0);
    out.buf.resize((rw_file_off + data_off_in_rw) as usize, 0);
    out.push_bytes(&linked.data);

    Some(out.buf)
}
