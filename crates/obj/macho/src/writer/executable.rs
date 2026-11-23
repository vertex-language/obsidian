//! Standalone static/dynamic Mach-O executable (`MH_EXECUTE`) and Universal Fat Binary writers.

use super::*;

/// Links internal relocations and serializes a standalone 64-bit Mach-O executable (`MH_EXECUTE`)
/// for macOS / iOS (`arm64` or `x86_64`) with `LC_MAIN` entry point `entry_sym_name`.
pub fn emit_executable_macho(art: &Artifact, entry_sym_name: &str) -> Option<Vec<u8>> {
    emit_dynamic_executable_macho(art, entry_sym_name, &[])
}

/// Links internal relocations AND dynamic shared-library imports (`__TEXT,__stubs`,
/// `__DATA,__got`, `LC_DYLD_INFO_ONLY` bind opcodes, and `LC_LOAD_DYLIB`) into a standalone
/// 64-bit Mach-O executable (`MH_EXECUTE`) with `LC_MAIN` entry point `entry_sym_name`.
///
/// Each entry in `dylibs` is `(install_path, symbol_names)`. If `symbol_names` is empty,
/// that dylib acts as a fallback wildcard library (e.g., `"/usr/lib/libSystem.B.dylib"`).
pub fn emit_dynamic_executable_macho(
    art: &Artifact,
    entry_sym_name: &str,
    dylibs: &[(&str, &[&str])],
) -> Option<Vec<u8>> {
    emit_dynamic_executable_macho_with_rpaths(art, entry_sym_name, dylibs, &[])
}

/// Same as [`emit_dynamic_executable_macho`], additionally emitting `LC_RPATH` load commands
/// for every path in `rpaths`.
pub fn emit_dynamic_executable_macho_with_rpaths(
    art: &Artifact,
    entry_sym_name: &str,
    dylibs: &[(&str, &[&str])],
    rpaths: &[&str],
) -> Option<Vec<u8>> {
    emit_macho_exec_inner(art, entry_sym_name, dylibs, rpaths, false)
}

/// Links internal relocations AND dynamic shared-library imports into a modern Apple Silicon /
/// macOS 12+ 64-bit PIE Mach-O executable (`MH_EXECUTE | MH_PIE`) using `LC_DYLD_CHAINED_FIXUPS`
/// (with `DYLD_CHAINED_PTR_64_OFFSET` chained GOT slots) and `LC_DYLD_EXPORTS_TRIE`.
pub fn emit_chained_executable_macho(
    art: &Artifact,
    entry_sym_name: &str,
    dylibs: &[(&str, &[&str])],
) -> Option<Vec<u8>> {
    emit_chained_executable_macho_with_rpaths(art, entry_sym_name, dylibs, &[])
}

/// Same as [`emit_chained_executable_macho`], additionally emitting `LC_RPATH` load commands
/// for every path in `rpaths`.
pub fn emit_chained_executable_macho_with_rpaths(
    art: &Artifact,
    entry_sym_name: &str,
    dylibs: &[(&str, &[&str])],
    rpaths: &[&str],
) -> Option<Vec<u8>> {
    emit_macho_exec_inner(art, entry_sym_name, dylibs, rpaths, true)
}

fn emit_macho_exec_inner(
    art: &Artifact,
    entry_sym_name: &str,
    dylibs: &[(&str, &[&str])],
    rpaths: &[&str],
    use_chained_fixups: bool,
) -> Option<Vec<u8>> {
    use alloc::format;
    use alloc::string::String;
    use obsidian_obj::RelocKind;

    const S_NON_LAZY_SYMBOL_POINTERS: u32 = 0x6;
    const S_SYMBOL_STUBS: u32 = 0x8;
    const BIND_OPCODE_DONE: u8 = 0x00;
    const BIND_OPCODE_SET_DYLIB_ORDINAL_IMM: u8 = 0x10;
    const BIND_OPCODE_SET_DYLIB_ORDINAL_ULEB: u8 = 0x20;
    const BIND_OPCODE_SET_SYMBOL_TRAILING_FLAGS_IMM: u8 = 0x40;
    const BIND_OPCODE_SET_TYPE_IMM: u8 = 0x50;
    const BIND_TYPE_POINTER: u8 = 1;
    const BIND_OPCODE_SET_SEGMENT_AND_OFFSET_ULEB: u8 = 0x70;
    const BIND_OPCODE_DO_BIND: u8 = 0x90;

    let mut linked = art.clone();
    let (cputype, cpusubtype) = macho_cpu_type(linked.target.arch);
    let platform = if matches!(linked.target.os, Os::Ios) {
        PLATFORM_IOS
    } else {
        PLATFORM_MACOS
    };

    let entry_offset = linked
        .symbols
        .iter()
        .find(|s| s.name == entry_sym_name && s.section == Some(SectionId::Text))?
        .offset as u64;

    // Build ordered list of `LC_LOAD_DYLIB` paths; always ensure `/usr/lib/libSystem.B.dylib` is present.
    let mut lib_paths: Vec<&str> = Vec::new();
    let mut lib_explicit_syms: Vec<&[&str]> = Vec::new();
    let mut has_libsystem = false;
    for &(path, syms) in dylibs {
        if path == "/usr/lib/libSystem.B.dylib" {
            has_libsystem = true;
        }
        lib_paths.push(path);
        lib_explicit_syms.push(syms);
    }
    if !has_libsystem {
        lib_paths.insert(0, "/usr/lib/libSystem.B.dylib");
        lib_explicit_syms.insert(0, &[]);
    }

    // Discover all external symbols actually referenced by relocations:
    // `(sym_idx, 1-based dylib_ordinal)`
    let mut imports: Vec<(usize, u32)> = Vec::new();
    let mut sym_to_import_slot: Vec<Option<usize>> = vec![None; linked.symbols.len()];
    for rel in &linked.relocs {
        let sidx = rel.sym.index();
        let sym = &linked.symbols[sidx];
        if sym.section.is_none() && sym_to_import_slot[sidx].is_none() {
            // Find matching dylib ordinal (1-based):
            let mut found_ord: Option<u32> = None;
            for (li, syms) in lib_explicit_syms.iter().enumerate() {
                if syms.iter().any(|&n| n == sym.name) {
                    found_ord = Some((li + 1) as u32);
                    break;
                }
            }
            if found_ord.is_none() {
                for (li, syms) in lib_explicit_syms.iter().enumerate() {
                    if syms.is_empty() {
                        found_ord = Some((li + 1) as u32);
                        break;
                    }
                }
            }
            let ord = found_ord?;
            let slot = imports.len();
            imports.push((sidx, ord));
            sym_to_import_slot[sidx] = Some(slot);
        }
    }

    let is_arm64 = linked.target.arch == obsidian_ir::Arch::AArch64;
    let page_size: u64 = if is_arm64 { 0x4000 } else { 0x1000 };
    let base_vm: u64 = 0x1_0000_0000; // 4 GiB (__PAGEZERO = 0..4 GiB)

    let has_imports = !imports.is_empty();
    let stub_size: u64 = if is_arm64 { 12 } else { 6 };
    let stubs_len: u64 = (imports.len() as u64) * stub_size;
    let got_len: u64 = (imports.len() as u64) * 8;

    let has_rodata = !linked.rodata.is_empty();
    let has_data = !linked.data.is_empty();
    let has_bss = linked.bss_size > 0;
    let has_data_seg = has_imports || has_data || has_bss;

    let text_nsects: u32 = 1 + (has_imports as u32) + (has_rodata as u32);
    let data_nsects: u32 = (has_imports as u32) + (has_data as u32) + (has_bss as u32);

    let pagezero_cmd_size: u32 = 72;
    let text_cmd_size: u32 = 72 + text_nsects * 80;
    let data_cmd_size: u32 = if has_data_seg { 72 + data_nsects * 80 } else { 0 };
    let linkedit_cmd_size: u32 = 72;
    let dyld_info_cmd_size: u32 = if use_chained_fixups { 0 } else { 48 };
    let chained_fixups_cmd_size: u32 = if use_chained_fixups { 16 } else { 0 };
    let exports_trie_cmd_size: u32 = if use_chained_fixups { 16 } else { 0 };
    let symtab_cmd_size: u32 = 24;
    let dysymtab_cmd_size: u32 = 80;
    let dylinker_cmd_size: u32 = 32; // 12 + "/usr/lib/dyld\0" (14) -> padded to 32
    let build_ver_cmd_size: u32 = 24;
    let main_cmd_size: u32 = 24;
    let dylib_cmd_sizes: Vec<u32> = lib_paths
        .iter()
        .map(|p| align_up_u64(24 + (p.len() as u64) + 1, 8) as u32)
        .collect();
    let total_dylib_cmds_size: u32 = dylib_cmd_sizes.iter().sum();
    let rpath_cmd_sizes: Vec<u32> = rpaths
        .iter()
        .map(|p| align_up_u64(12 + (p.len() as u64) + 1, 8) as u32)
        .collect();
    let total_rpath_cmds_size: u32 = rpath_cmd_sizes.iter().sum();
    let codesig_cmd_size: u32 = 16;

    let ncmds: u32 = (if use_chained_fixups { 10 } else { 9 })
        + (has_data_seg as u32)
        + (lib_paths.len() as u32)
        + (rpaths.len() as u32)
        + 1; // LC_CODE_SIGNATURE
    let sizeofcmds: u32 = pagezero_cmd_size
        + text_cmd_size
        + data_cmd_size
        + linkedit_cmd_size
        + dyld_info_cmd_size
        + chained_fixups_cmd_size
        + exports_trie_cmd_size
        + symtab_cmd_size
        + dysymtab_cmd_size
        + dylinker_cmd_size
        + build_ver_cmd_size
        + main_cmd_size
        + total_dylib_cmds_size
        + total_rpath_cmds_size
        + codesig_cmd_size;
    let header_and_cmds_size: u64 = 32 + (sizeofcmds as u64);

    // 1. Lay out __TEXT (starts at fileoff 0, vmaddr 0x1_0000_0000):
    //    Leave >= 256 bytes of header padding after load commands so `codesign` can append
    //    `LC_CODE_SIGNATURE` without overwriting the start of `__text`!
    let text_file_off = align_up_u64(header_and_cmds_size + 256, 16);
    let text_vm = base_vm + text_file_off;
    let mut text_cursor = text_file_off + (linked.text.len() as u64);

    let stubs_file_off = align_up_u64(text_cursor, 4);
    let stubs_vm = base_vm + stubs_file_off;
    if has_imports {
        text_cursor = stubs_file_off + stubs_len;
    }

    let rodata_file_off = align_up_u64(text_cursor, 8);
    let rodata_vm = base_vm + rodata_file_off;
    if has_rodata {
        text_cursor = rodata_file_off + (linked.rodata.len() as u64);
    }
    let text_seg_size = align_up_u64(text_cursor.max(1), page_size);

    // 2. Lay out __DATA (if present): __got (non-lazy pointers), __data, __bss
    let data_seg_vm = base_vm + text_seg_size;
    let data_seg_fileoff = text_seg_size;
    let got_vm = data_seg_vm;
    let mut data_cursor: u64 = if has_imports { got_len } else { 0 };
    let data_off_in_seg = align_up_u64(data_cursor, 8);
    let data_vm = data_seg_vm + data_off_in_seg;
    if has_data {
        data_cursor = data_off_in_seg + (linked.data.len() as u64);
    }
    let bss_off_in_seg = align_up_u64(data_cursor, 8);
    let bss_vm = data_seg_vm + bss_off_in_seg;
    let data_file_bytes = data_cursor;
    let data_seg_filesize = if data_file_bytes > 0 {
        align_up_u64(data_file_bytes, page_size)
    } else {
        0
    };
    let data_seg_vmsize = if has_data_seg {
        align_up_u64(bss_off_in_seg + linked.bss_size, page_size).max(page_size)
    } else {
        0
    };

    let sec_vaddr = |sec: SectionId| -> u64 {
        match sec {
            SectionId::Text => text_vm,
            SectionId::Rodata => rodata_vm,
            SectionId::Data => data_vm,
            SectionId::Bss => bss_vm,
            SectionId::Tdata => data_vm,
            SectionId::Tbss => bss_vm,
        }
    };

    // 3. Generate `__TEXT,__stubs` machine code (indirect jump through `__DATA,__got[i]`):
    let mut stubs_bytes = Vec::with_capacity(stubs_len as usize);
    for idx in 0..imports.len() {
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

    // 4. Apply all internal AND dynamic relocations in place across .text / .rodata / .data:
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
                | RelocKind::GotPcRel32 => {
                    got_vm + (imp_slot as u64) * 8
                }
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

    // 5. Build __LINKEDIT: bind opcodes (or chained fixups + export trie), symbol table (`nlist_64`),
    //    indirect symtab, and string table:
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
        // Segment index 2 is always `__DATA` (`0=__PAGEZERO, 1=__TEXT, 2=__DATA, 3=__LINKEDIT`).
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

    let sect_rodata: u8 = if has_rodata {
        (2 + (has_imports as u32)) as u8
    } else {
        0
    };
    let sect_data: u8 = if has_data {
        (text_nsects + 1 + (has_imports as u32)) as u8
    } else {
        0
    };
    let sect_bss: u8 = if has_bss {
        (text_nsects + 1 + (has_imports as u32) + (has_data as u32)) as u8
    } else {
        0
    };
    let map_exec_sect = |sec: Option<SectionId>| -> u8 {
        match sec {
            Some(SectionId::Text) => 1,
            Some(SectionId::Rodata) => sect_rodata,
            Some(SectionId::Data) => sect_data,
            Some(SectionId::Bss) => sect_bss,
            _ => 0,
        }
    };

    let mut strtab = Vec::with_capacity(128);
    strtab.push(0);
    let mut nlists: Vec<(u32, u8, u8, u16, u64)> = Vec::new();
    for sym in &linked.symbols {
        if sym.linkage == Linkage::Local && sym.kind != SymbolKind::Extern {
            let n_sect = map_exec_sect(sym.section);
            if n_sect == 0 {
                continue;
            }
            let strx = push_darwin_sym(&mut strtab, &sym.name);
            let n_value = sym.section.map(sec_vaddr).unwrap_or(0) + (sym.offset as u64);
            nlists.push((strx, N_SECT, n_sect, 0, n_value));
        }
    }
    let nlocalsym = nlists.len() as u32;
    for sym in &linked.symbols {
        if sym.linkage != Linkage::Local && sym.kind != SymbolKind::Extern {
            let n_sect = map_exec_sect(sym.section);
            if n_sect == 0 {
                continue;
            }
            let strx = push_darwin_sym(&mut strtab, &sym.name);
            let n_value = sym.section.map(sec_vaddr).unwrap_or(0) + (sym.offset as u64);
            nlists.push((strx, N_SECT | N_EXT, n_sect, 0, n_value));
        }
    }
    let nextdefsym = (nlists.len() as u32) - nlocalsym;
    let iundefsym = nlocalsym + nextdefsym;
    for &(sidx, dylib_ord) in &imports {
        let strx = push_darwin_sym(&mut strtab, &linked.symbols[sidx].name);
        let n_desc = ((dylib_ord as u16) & 0xFF) << 8;
        nlists.push((strx, N_UNDF | N_EXT, 0, n_desc, 0));
    }
    let nundefsym = imports.len() as u32;
    align_vec(&mut strtab, 8);

    // Indirect symbol table: first `nundefsym` entries for `__stubs`, next `nundefsym` for `__got`.
    let mut indirect_syms: Vec<u32> = Vec::with_capacity((nundefsym as usize) * 2);
    if has_imports {
        for k in 0..nundefsym {
            indirect_syms.push(iundefsym + k);
        }
        for k in 0..nundefsym {
            indirect_syms.push(iundefsym + k);
        }
    }

    let linkedit_fileoff = text_seg_size + data_seg_filesize;
    let linkedit_vm = base_vm + text_seg_size + data_seg_vmsize;
    let mut le_cursor = linkedit_fileoff;
    let bind_off: u32 = if !bind_bytes.is_empty() { le_cursor as u32 } else { 0 };
    let bind_size: u32 = bind_bytes.len() as u32;
    le_cursor += bind_bytes.len() as u64;
    let chained_off: u32 = if !chained_bytes.is_empty() { le_cursor as u32 } else { 0 };
    let chained_size: u32 = chained_bytes.len() as u32;
    le_cursor += chained_bytes.len() as u64;
    let export_off: u32 = if !export_bytes.is_empty() { le_cursor as u32 } else { 0 };
    let export_size: u32 = export_bytes.len() as u32;
    le_cursor += export_bytes.len() as u64;
    let symoff = le_cursor as u32;
    let symtab_bytes_len = (nlists.len() as u64) * 16;
    le_cursor += symtab_bytes_len;
    let indirectsym_off = if !indirect_syms.is_empty() {
        le_cursor as u32
    } else {
        0
    };
    let indirect_bytes_len = (indirect_syms.len() as u64) * 4;
    le_cursor += indirect_bytes_len;
    let stroff = le_cursor as u32;
    let strsize = strtab.len() as u32;
    le_cursor += strsize as u64;
    let codesig_off = align_up_u64(le_cursor, 16);
    let codesig_size = adhoc_code_signature_size(codesig_off, &linked.name);
    le_cursor = codesig_off + (codesig_size as u64);
    let linkedit_filesize = (le_cursor - linkedit_fileoff).max(16);
    let linkedit_vmsize = align_up_u64(linkedit_filesize, page_size);

    let mut out = Vec::with_capacity((linkedit_fileoff + linkedit_filesize) as usize);

    // --- mach_header_64 (32 bytes) ---
    push_u32(&mut out, MH_MAGIC_64);
    push_u32(&mut out, cputype);
    push_u32(&mut out, cpusubtype);
    push_u32(&mut out, MH_EXECUTE);
    push_u32(&mut out, ncmds);
    push_u32(&mut out, sizeofcmds);
    push_u32(&mut out, MH_NOUNDEFS | MH_DYLDLINK | MH_TWOLEVEL | MH_PIE);
    push_u32(&mut out, 0);

    // --- LC_SEGMENT_64 __PAGEZERO ---
    push_u32(&mut out, LC_SEGMENT_64);
    push_u32(&mut out, pagezero_cmd_size);
    push_fixed_str16(&mut out, "__PAGEZERO");
    push_u64(&mut out, 0);
    push_u64(&mut out, base_vm);
    push_u64(&mut out, 0);
    push_u64(&mut out, 0);
    push_u32(&mut out, 0);
    push_u32(&mut out, 0);
    push_u32(&mut out, 0);
    push_u32(&mut out, 0);

    // --- LC_SEGMENT_64 __TEXT ---
    push_u32(&mut out, LC_SEGMENT_64);
    push_u32(&mut out, text_cmd_size);
    push_fixed_str16(&mut out, "__TEXT");
    push_u64(&mut out, base_vm);
    push_u64(&mut out, text_seg_size);
    push_u64(&mut out, 0);
    push_u64(&mut out, text_seg_size);
    push_u32(&mut out, VM_PROT_READ | VM_PROT_EXECUTE);
    push_u32(&mut out, VM_PROT_READ | VM_PROT_EXECUTE);
    push_u32(&mut out, text_nsects);
    push_u32(&mut out, 0);

    write_sect64(
        &mut out,
        "__text",
        "__TEXT",
        text_vm,
        linked.text.len() as u64,
        text_file_off as u32,
        4,
        0,
        0,
        S_REGULAR | S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS,
    );
    if has_imports {
        write_sect64_reserved(
            &mut out,
            "__stubs",
            "__TEXT",
            stubs_vm,
            stubs_len,
            stubs_file_off as u32,
            2,
            0,
            0,
            S_SYMBOL_STUBS | S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS,
            0,
            stub_size as u32,
        );
    }
    if has_rodata {
        write_sect64(
            &mut out,
            "__const",
            "__TEXT",
            rodata_vm,
            linked.rodata.len() as u64,
            rodata_file_off as u32,
            3,
            0,
            0,
            S_REGULAR,
        );
    }

    // --- Optional LC_SEGMENT_64 __DATA ---
    if has_data_seg {
        push_u32(&mut out, LC_SEGMENT_64);
        push_u32(&mut out, data_cmd_size);
        push_fixed_str16(&mut out, "__DATA");
        push_u64(&mut out, data_seg_vm);
        push_u64(&mut out, data_seg_vmsize);
        push_u64(&mut out, data_seg_fileoff);
        push_u64(&mut out, data_seg_filesize);
        push_u32(&mut out, VM_PROT_READ | VM_PROT_WRITE);
        push_u32(&mut out, VM_PROT_READ | VM_PROT_WRITE);
        push_u32(&mut out, data_nsects);
        push_u32(&mut out, 0);

        if has_imports {
            write_sect64_reserved(
                &mut out,
                "__got",
                "__DATA",
                got_vm,
                got_len,
                data_seg_fileoff as u32,
                3,
                0,
                0,
                S_NON_LAZY_SYMBOL_POINTERS,
                nundefsym,
                0,
            );
        }
        if has_data {
            write_sect64(
                &mut out,
                "__data",
                "__DATA",
                data_vm,
                linked.data.len() as u64,
                (data_seg_fileoff + data_off_in_seg) as u32,
                3,
                0,
                0,
                S_REGULAR,
            );
        }
        if has_bss {
            write_sect64(
                &mut out,
                "__bss",
                "__DATA",
                bss_vm,
                linked.bss_size,
                0,
                3,
                0,
                0,
                S_ZEROFILL,
            );
        }
    }

    // --- LC_SEGMENT_64 __LINKEDIT ---
    push_u32(&mut out, LC_SEGMENT_64);
    push_u32(&mut out, linkedit_cmd_size);
    push_fixed_str16(&mut out, "__LINKEDIT");
    push_u64(&mut out, linkedit_vm);
    push_u64(&mut out, linkedit_vmsize);
    push_u64(&mut out, linkedit_fileoff);
    push_u64(&mut out, linkedit_filesize);
    push_u32(&mut out, VM_PROT_READ);
    push_u32(&mut out, VM_PROT_READ);
    push_u32(&mut out, 0);
    push_u32(&mut out, 0);

    if use_chained_fixups {
        // --- LC_DYLD_CHAINED_FIXUPS (16 bytes) ---
        push_u32(&mut out, LC_DYLD_CHAINED_FIXUPS);
        push_u32(&mut out, chained_fixups_cmd_size);
        push_u32(&mut out, chained_off);
        push_u32(&mut out, chained_size);

        // --- LC_DYLD_EXPORTS_TRIE (16 bytes) ---
        push_u32(&mut out, LC_DYLD_EXPORTS_TRIE);
        push_u32(&mut out, exports_trie_cmd_size);
        push_u32(&mut out, export_off);
        push_u32(&mut out, export_size);
    } else {
        // --- LC_DYLD_INFO_ONLY (48 bytes) ---
        push_u32(&mut out, LC_DYLD_INFO_ONLY);
        push_u32(&mut out, dyld_info_cmd_size);
        push_u32(&mut out, 0); // rebase_off
        push_u32(&mut out, 0); // rebase_size
        push_u32(&mut out, bind_off);
        push_u32(&mut out, bind_size);
        push_u32(&mut out, 0); // weak_bind_off
        push_u32(&mut out, 0); // weak_bind_size
        push_u32(&mut out, 0); // lazy_bind_off
        push_u32(&mut out, 0); // lazy_bind_size
        push_u32(&mut out, 0); // export_off
        push_u32(&mut out, 0); // export_size
    }

    // --- LC_SYMTAB (24 bytes) ---
    push_u32(&mut out, LC_SYMTAB);
    push_u32(&mut out, symtab_cmd_size);
    push_u32(&mut out, symoff);
    push_u32(&mut out, nlists.len() as u32);
    push_u32(&mut out, stroff);
    push_u32(&mut out, strsize);

    // --- LC_DYSYMTAB (80 bytes) ---
    push_u32(&mut out, LC_DYSYMTAB);
    push_u32(&mut out, dysymtab_cmd_size);
    push_u32(&mut out, 0);
    push_u32(&mut out, nlocalsym);
    push_u32(&mut out, nlocalsym);
    push_u32(&mut out, nextdefsym);
    push_u32(&mut out, iundefsym);
    push_u32(&mut out, nundefsym);
    push_u32(&mut out, 0); // tocoff
    push_u32(&mut out, 0); // ntoc
    push_u32(&mut out, 0); // modtaboff
    push_u32(&mut out, 0); // nmodtab
    push_u32(&mut out, 0); // extrefsymoff
    push_u32(&mut out, 0); // nextrefsyms
    push_u32(&mut out, indirectsym_off);
    push_u32(&mut out, indirect_syms.len() as u32);
    push_u32(&mut out, 0); // extreloff
    push_u32(&mut out, 0); // nextrel
    push_u32(&mut out, 0); // locreloff
    push_u32(&mut out, 0); // nlocrel

    // --- LC_LOAD_DYLINKER (32 bytes) ---
    push_u32(&mut out, LC_LOAD_DYLINKER);
    push_u32(&mut out, dylinker_cmd_size);
    push_u32(&mut out, 12); // name offset
    out.extend_from_slice(b"/usr/lib/dyld\0");
    out.resize(out.len() + (dylinker_cmd_size as usize - 12 - 14), 0);

    // --- LC_BUILD_VERSION (24 bytes) ---
    push_u32(&mut out, LC_BUILD_VERSION);
    push_u32(&mut out, build_ver_cmd_size);
    push_u32(&mut out, platform);
    push_u32(&mut out, if use_chained_fixups { 0x000C_0000 } else { 0x000B_0000 });
    push_u32(&mut out, 0x000E_0000); // sdk   = 14.0.0
    push_u32(&mut out, 0);

    // --- LC_MAIN (24 bytes) ---
    push_u32(&mut out, LC_MAIN);
    push_u32(&mut out, main_cmd_size);
    push_u64(&mut out, text_file_off + entry_offset);
    push_u64(&mut out, 0); // stacksize = default

    // --- LC_LOAD_DYLIB commands ---
    for (li, path) in lib_paths.iter().enumerate() {
        let cmd_sz = dylib_cmd_sizes[li];
        push_u32(&mut out, LC_LOAD_DYLIB);
        push_u32(&mut out, cmd_sz);
        push_u32(&mut out, 24);          // name offset
        push_u32(&mut out, 2);           // timestamp
        push_u32(&mut out, 0x0547_0000); // current_version
        push_u32(&mut out, 0x0001_0000); // compatibility_version
        out.extend_from_slice(path.as_bytes());
        out.push(0);
        let pad = (cmd_sz as usize) - 24 - (path.len() + 1);
        out.resize(out.len() + pad, 0);
    }

    // --- LC_RPATH commands ---
    for (ri, rp) in rpaths.iter().enumerate() {
        let cmd_sz = rpath_cmd_sizes[ri];
        push_u32(&mut out, LC_RPATH);
        push_u32(&mut out, cmd_sz);
        push_u32(&mut out, 12); // path offset
        out.extend_from_slice(rp.as_bytes());
        out.push(0);
        let pad = (cmd_sz as usize) - 12 - (rp.len() + 1);
        out.resize(out.len() + pad, 0);
    }

    // --- LC_CODE_SIGNATURE (16 bytes, last load command) ---
    push_u32(&mut out, LC_CODE_SIGNATURE);
    push_u32(&mut out, codesig_cmd_size);
    push_u32(&mut out, codesig_off as u32);
    push_u32(&mut out, codesig_size);

    debug_assert_eq!(out.len() as u64, header_and_cmds_size);

    // Write __TEXT segment payload:
    out.resize(text_file_off as usize, 0);
    out.extend_from_slice(&linked.text);
    if has_imports {
        out.resize(stubs_file_off as usize, 0);
        out.extend_from_slice(&stubs_bytes);
    }
    if has_rodata {
        out.resize(rodata_file_off as usize, 0);
        out.extend_from_slice(&linked.rodata);
    }
    out.resize(text_seg_size as usize, 0);

    // Write __DATA segment payload:
    if data_seg_filesize > 0 {
        if has_imports {
            if use_chained_fixups {
                for slot in 0..imports.len() {
                    let next_4b = if slot + 1 < imports.len() { 2 } else { 0 };
                    let word = chained_ptr_64_bind(slot as u32, next_4b);
                    push_u64(&mut out, word);
                }
            } else {
                // Zero-initialized GOT slots (populated at load time by dyld bind opcodes):
                out.resize(out.len() + (got_len as usize), 0);
            }
        }
        if has_data {
            out.resize((data_seg_fileoff + data_off_in_seg) as usize, 0);
            out.extend_from_slice(&linked.data);
        }
        out.resize((text_seg_size + data_seg_filesize) as usize, 0);
    }

    // Write __LINKEDIT payload:
    debug_assert_eq!(out.len() as u64, linkedit_fileoff);
    out.extend_from_slice(&bind_bytes);
    out.extend_from_slice(&chained_bytes);
    out.extend_from_slice(&export_bytes);
    for &(strx, n_type, n_sect, n_desc, n_value) in &nlists {
        out.extend_from_slice(&strx.to_le_bytes());
        out.push(n_type);
        out.push(n_sect);
        out.extend_from_slice(&n_desc.to_le_bytes());
        out.extend_from_slice(&n_value.to_le_bytes());
    }
    for &idx in &indirect_syms {
        out.extend_from_slice(&idx.to_le_bytes());
    }
    out.extend_from_slice(&strtab);
    out.resize(codesig_off as usize, 0);
    let sig_blob = build_adhoc_code_signature(&out, &linked.name, text_seg_size, true);
    debug_assert_eq!(sig_blob.len() as u32, codesig_size);
    out.extend_from_slice(&sig_blob);
    if (out.len() as u64) < linkedit_fileoff + linkedit_filesize {
        out.resize((linkedit_fileoff + linkedit_filesize) as usize, 0);
    }

    Some(out)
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

