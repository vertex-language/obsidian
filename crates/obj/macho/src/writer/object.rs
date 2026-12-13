//! Relocatable 64-bit Mach-O object file (`MH_OBJECT`) writer.

use super::*;

/// Serializes an [`Artifact`] into a 64-bit Mach-O relocatable object file (`.o`, `MH_OBJECT`).
///
/// ### Emitted Load Commands & Sections
/// 1. `mach_header_64` (`32 bytes`)
/// 2. `LC_SEGMENT_64` containing `__text`, `__const`, `__data`, optional `__thread_data` /
///    `__thread_vars` (Darwin TLV descriptors), `__bss`, and optional `__thread_bss`.
/// 3. `LC_BUILD_VERSION` (`24 bytes`)
/// 4. `LC_SYMTAB` (`24 bytes`)
/// 5. `LC_DYSYMTAB` (`80 bytes`, partitioning local defined, external defined, and undefined symbols)
pub fn emit_relocatable_macho(art: &Artifact) -> Vec<u8> {
    let (cputype, cpusubtype) = macho_cpu_type(art.target.arch);
    let platform = if matches!(art.target.os, Os::Ios) {
        PLATFORM_IOS
    } else {
        PLATFORM_MACOS
    };

    // Identify defined TLS symbols so we can synthesize Darwin `__DATA,__thread_vars` descriptors:
    let mut tls_slot_of_sym: Vec<Option<usize>> = vec![None; art.symbols.len()];
    let mut defined_tls_syms: Vec<usize> = Vec::new();
    for (orig_idx, sym) in art.symbols.iter().enumerate() {
        if sym.kind == SymbolKind::Tls && sym.section.is_some() {
            tls_slot_of_sym[orig_idx] = Some(defined_tls_syms.len());
            defined_tls_syms.push(orig_idx);
        }
    }

    let has_tdata = !art.tdata.is_empty();
    let has_tvars = !defined_tls_syms.is_empty();
    let has_debug_line = !art.debug_line.is_empty();
    let has_debug_info = !art.debug_info.is_empty();
    let has_debug_abbrev = !art.debug_abbrev.is_empty();
    // `__eh_frame` has no zero terminator on Mach-O (`ld` reads one as an empty CIE).
    let eh_frame = strip_eh_frame_terminator(&art.eh_frame);
    let has_eh_frame = !eh_frame.is_empty();
    let has_tbss = art.tbss_size > 0;

    // Assign 1-based Mach-O section indices (file-backed first, zerofill last):
    let mut next_sect: u8 = 4;
    let sect_tdata = if has_tdata {
        let s = next_sect;
        next_sect += 1;
        Some(s)
    } else {
        None
    };
    let sect_tvars = if has_tvars {
        let s = next_sect;
        next_sect += 1;
        Some(s)
    } else {
        None
    };
    if has_debug_line {
        next_sect += 1;
    }
    if has_debug_info {
        next_sect += 1;
    }
    if has_debug_abbrev {
        next_sect += 1;
    }
    if has_eh_frame {
        next_sect += 1;
    }
    let mut sect_custom: Vec<u8> = Vec::with_capacity(art.custom_sections.len());
    for _ in &art.custom_sections {
        sect_custom.push(next_sect);
        next_sect += 1;
    }
    let sect_bss = next_sect;
    next_sect += 1;
    let sect_tbss = if has_tbss {
        let s = next_sect;
        next_sect += 1;
        Some(s)
    } else {
        None
    };
    let nsects: u32 = (next_sect - 1) as u32;

    let seg_cmd_size: u32 = 72 + nsects * 80;
    let sizeofcmds: u32 = seg_cmd_size + 24 + 24 + 80;
    let header_and_cmds_size: usize = 32 + (sizeofcmds as usize);

    // 1. Compute virtual addresses of sections inside the single `.o` segment:
    let text_addr: u64 = 0;
    let rodata_addr: u64 = align_up_u64(text_addr + (art.text.len() as u64), 8);
    let data_addr: u64 = align_up_u64(rodata_addr + (art.rodata.len() as u64), 8);
    let mut cur_addr: u64 = align_up_u64(data_addr + (art.data.len() as u64), 8);

    let tdata_addr: u64 = cur_addr;
    if has_tdata {
        cur_addr = align_up_u64(cur_addr + (art.tdata.len() as u64), 8);
    }
    let tvars_size: u64 = (defined_tls_syms.len() as u64) * 24;
    let tvars_addr: u64 = cur_addr;
    if has_tvars {
        cur_addr = align_up_u64(cur_addr + tvars_size, 8);
    }
    let debug_line_addr: u64 = cur_addr;
    if has_debug_line {
        cur_addr = align_up_u64(cur_addr + (art.debug_line.len() as u64), 8);
    }
    let debug_info_addr: u64 = cur_addr;
    if has_debug_info {
        cur_addr = align_up_u64(cur_addr + (art.debug_info.len() as u64), 8);
    }
    let debug_abbrev_addr: u64 = cur_addr;
    if has_debug_abbrev {
        cur_addr = align_up_u64(cur_addr + (art.debug_abbrev.len() as u64), 8);
    }
    let eh_frame_addr: u64 = cur_addr;
    if has_eh_frame {
        cur_addr = align_up_u64(cur_addr + (eh_frame.len() as u64), 8);
    }
    let mut custom_addrs: Vec<u64> = Vec::with_capacity(art.custom_sections.len());
    for csec in &art.custom_sections {
        custom_addrs.push(cur_addr);
        cur_addr = align_up_u64(cur_addr + (csec.bytes.len() as u64), 8);
    }
    let bss_addr: u64 = cur_addr;
    cur_addr = align_up_u64(cur_addr + art.bss_size, 8);
    let tbss_addr: u64 = cur_addr;
    let vmsize: u64 = tbss_addr + art.tbss_size;

    let map_sect = |sec: Option<SectionId>| -> u8 {
        match sec {
            Some(SectionId::Text)   => 1,
            Some(SectionId::Rodata) => 2,
            Some(SectionId::Data)   => 3,
            Some(SectionId::Bss)    => sect_bss,
            Some(SectionId::Tdata)  => sect_tdata.unwrap_or(0),
            Some(SectionId::Tbss)   => sect_tbss.unwrap_or(0),
            None                    => 0,
        }
    };

    let sec_base_addr = |sec: SectionId| -> u64 {
        match sec {
            SectionId::Text   => text_addr,
            SectionId::Rodata => rodata_addr,
            SectionId::Data   => data_addr,
            SectionId::Bss    => bss_addr,
            SectionId::Tdata  => tdata_addr,
            SectionId::Tbss   => tbss_addr,
        }
    };

    // 2. Partition symbols into the 3 groups required by `LC_DYSYMTAB`:
    let mut strtab = Vec::with_capacity(128);
    strtab.push(0); // byte 0 is empty string

    let mut sym_remap = vec![0u32; art.symbols.len()];
    let mut tls_init_sym_idx = vec![0u32; defined_tls_syms.len()];
    let mut nlists: Vec<(u32, u8, u8, u16, u64)> =
        Vec::with_capacity(art.symbols.len() + defined_tls_syms.len() + 1);

    // Pass A: Local defined symbols
    for (orig_idx, sym) in art.symbols.iter().enumerate() {
        if sym.linkage == Linkage::Local && sym.kind != SymbolKind::Extern {
            sym_remap[orig_idx] = nlists.len() as u32;
            let strx = push_darwin_sym(&mut strtab, &sym.name);
            let n_desc = if sym.used { N_NO_DEAD_STRIP } else { 0 };
            if let Some(tlv_slot) = tls_slot_of_sym[orig_idx] {
                let n_sect = sect_tvars.unwrap();
                let n_value = tvars_addr + (tlv_slot as u64) * 24;
                nlists.push((strx, N_SECT, n_sect, n_desc, n_value));
            } else if let Some(ci) = sym.custom_section {
                let n_sect = sect_custom[ci as usize];
                let n_value = custom_addrs[ci as usize] + (sym.offset as u64);
                nlists.push((strx, N_SECT, n_sect, n_desc, n_value));
            } else {
                let n_sect = map_sect(sym.section);
                let n_value = sym.section.map(sec_base_addr).unwrap_or(0) + (sym.offset as u64);
                nlists.push((strx, N_SECT, n_sect, n_desc, n_value));
            }
        }
    }
    // Synthesize local `$tlv$init` backing symbols in `__thread_data` / `__thread_bss` for every defined TLS var:
    for (tlv_slot, &orig_idx) in defined_tls_syms.iter().enumerate() {
        let sym = &art.symbols[orig_idx];
        tls_init_sym_idx[tlv_slot] = nlists.len() as u32;
        let init_name = format!("{}$tlv$init", sym.name);
        let strx = push_darwin_sym(&mut strtab, &init_name);
        let n_sect = map_sect(sym.section);
        let n_value = sym.section.map(sec_base_addr).unwrap_or(0) + (sym.offset as u64);
        nlists.push((strx, N_SECT, n_sect, 0, n_value));
    }
    let nlocalsym = nlists.len() as u32;

    // Pass B: External defined symbols (`N_SECT | N_EXT`, plus `N_PEXT` for `Visibility::Hidden`)
    for (orig_idx, sym) in art.symbols.iter().enumerate() {
        if sym.linkage != Linkage::Local && sym.kind != SymbolKind::Extern {
            sym_remap[orig_idx] = nlists.len() as u32;
            let strx = push_darwin_sym(&mut strtab, &sym.name);
            let n_type = if sym.visibility == obsidian_ir::Visibility::Hidden {
                N_SECT | N_EXT | N_PEXT
            } else {
                N_SECT | N_EXT
            };
            let mut n_desc = if sym.linkage == Linkage::Weak { N_WEAK_DEF } else { 0 };
            if sym.used {
                n_desc |= N_NO_DEAD_STRIP;
            }
            if let Some(tlv_slot) = tls_slot_of_sym[orig_idx] {
                let n_sect = sect_tvars.unwrap();
                let n_value = tvars_addr + (tlv_slot as u64) * 24;
                nlists.push((strx, n_type, n_sect, n_desc, n_value));
            } else if let Some(ci) = sym.custom_section {
                let n_sect = sect_custom[ci as usize];
                let n_value = custom_addrs[ci as usize] + (sym.offset as u64);
                nlists.push((strx, n_type, n_sect, n_desc, n_value));
            } else {
                let n_sect = map_sect(sym.section);
                let n_value = sym.section.map(sec_base_addr).unwrap_or(0) + (sym.offset as u64);
                nlists.push((strx, n_type, n_sect, n_desc, n_value));
            }
        }
    }
    let nextdefsym = (nlists.len() as u32) - nlocalsym;

    // Pass C: Undefined external symbols (`N_UNDF | N_EXT`)
    for (orig_idx, sym) in art.symbols.iter().enumerate() {
        if sym.kind == SymbolKind::Extern {
            sym_remap[orig_idx] = nlists.len() as u32;
            let strx = push_darwin_sym(&mut strtab, &sym.name);
            nlists.push((strx, N_UNDF | N_EXT, 0, 0, 0));
        }
    }
    let tlv_bootstrap_sym_idx = if has_tvars {
        let idx = nlists.len() as u32;
        let strx = push_darwin_sym(&mut strtab, "_tlv_bootstrap");
        nlists.push((strx, N_UNDF | N_EXT, 0, 0, 0));
        idx
    } else {
        0
    };
    let nundefsym = (nlists.len() as u32) - nlocalsym - nextdefsym;

    // 3. Build section data & compute file offsets:
    let mut body = Vec::with_capacity(
        art.text.len() + art.rodata.len() + art.data.len() + art.tdata.len() + (tvars_size as usize) + 256,
    );

    let off_text = (header_and_cmds_size + body.len()) as u32;
    body.extend_from_slice(&art.text);
    align_vec(&mut body, 8);

    let off_rodata = (header_and_cmds_size + body.len()) as u32;
    body.extend_from_slice(&art.rodata);
    align_vec(&mut body, 8);

    let off_data = (header_and_cmds_size + body.len()) as u32;
    body.extend_from_slice(&art.data);
    align_vec(&mut body, 8);

    let off_tdata = if has_tdata {
        let off = (header_and_cmds_size + body.len()) as u32;
        body.extend_from_slice(&art.tdata);
        align_vec(&mut body, 8);
        off
    } else {
        0
    };

    let off_tvars = if has_tvars {
        let off = (header_and_cmds_size + body.len()) as u32;
        body.resize(body.len() + (tvars_size as usize), 0);
        align_vec(&mut body, 8);
        off
    } else {
        0
    };

    let off_debug_line = if has_debug_line {
        let off = (header_and_cmds_size + body.len()) as u32;
        body.extend_from_slice(&art.debug_line);
        align_vec(&mut body, 8);
        off
    } else {
        0
    };

    let off_debug_info = if has_debug_info {
        let off = (header_and_cmds_size + body.len()) as u32;
        body.extend_from_slice(&art.debug_info);
        align_vec(&mut body, 8);
        off
    } else {
        0
    };

    let off_debug_abbrev = if has_debug_abbrev {
        let off = (header_and_cmds_size + body.len()) as u32;
        body.extend_from_slice(&art.debug_abbrev);
        align_vec(&mut body, 8);
        off
    } else {
        0
    };

    let off_eh_frame = if has_eh_frame {
        let off = (header_and_cmds_size + body.len()) as u32;
        body.extend_from_slice(&place_eh_frame(eh_frame, text_addr, eh_frame_addr));
        align_vec(&mut body, 8);
        off
    } else {
        0
    };

    let mut off_custom: Vec<u32> = Vec::with_capacity(art.custom_sections.len());
    for csec in &art.custom_sections {
        let off = (header_and_cmds_size + body.len()) as u32;
        body.extend_from_slice(&csec.bytes);
        align_vec(&mut body, 8);
        off_custom.push(off);
    }

    let file_seg_size = body.len() as u64;

    // 4. Serialize relocations for all file-backed sections (`8 bytes` per `relocation_info`):
    let serialize_sec_relocs = |body: &mut Vec<u8>, target_sec: SectionId| -> (u32, u32) {
        let mut reloff = 0u32;
        let mut nreloc = 0u32;
        for rel in &art.relocs {
            if rel.section != target_sec {
                continue;
            }
            if nreloc == 0 {
                reloff = (header_and_cmds_size + body.len()) as u32;
            }
            let sym_num = sym_remap[rel.sym.index()] & 0x00FF_FFFF;
            let (mut r_type, r_pcrel, r_len) = macho_reloc_info(art.target.arch, rel.kind);
            if art.target.arch == obsidian_ir::Arch::X86_64
                && rel.kind == obsidian_obj::RelocKind::PcRel32
                && (rel.section != SectionId::Text
                    || art.text.get(rel.offset.wrapping_sub(1) as usize) != Some(&0xE8))
            {
                // RIP-relative data/function-pointer `LEA` uses `X86_64_RELOC_SIGNED` rather than `X86_64_RELOC_BRANCH`:
                r_type = X86_64_RELOC_SIGNED;
            }
            let r_extern = 1u32;
            let packed_info = sym_num
                | ((r_pcrel as u32) << 24)
                | (((r_len & 0x3) as u32) << 25)
                | (r_extern << 27)
                | (((r_type & 0xF) as u32) << 28);
            body.extend_from_slice(&(rel.offset as i32).to_le_bytes());
            body.extend_from_slice(&packed_info.to_le_bytes());
            nreloc += 1;
        }
        (reloff, nreloc)
    };
    let (reloff_text, nreloc_text) = serialize_sec_relocs(&mut body, SectionId::Text);
    let (reloff_rodata, nreloc_rodata) = serialize_sec_relocs(&mut body, SectionId::Rodata);
    let (reloff_data, nreloc_data) = serialize_sec_relocs(&mut body, SectionId::Data);
    let (reloff_tdata, nreloc_tdata) = if has_tdata {
        serialize_sec_relocs(&mut body, SectionId::Tdata)
    } else {
        (0, 0)
    };
    let (reloff_tvars, nreloc_tvars) = if has_tvars {
        let reloff = (header_and_cmds_size + body.len()) as u32;
        let unsigned_type = if art.target.arch == obsidian_ir::Arch::X86_64 {
            X86_64_RELOC_UNSIGNED
        } else {
            ARM64_RELOC_UNSIGNED
        };
        let r_len = 3u32; // 8-byte pointer
        let r_extern = 1u32;
        for (tlv_slot, &init_sym) in tls_init_sym_idx.iter().enumerate() {
            let base = (tlv_slot as i32) * 24;
            // Offset +0: pointer to `__tlv_bootstrap`
            let info_boot = (tlv_bootstrap_sym_idx & 0x00FF_FFFF)
                | (r_len << 25)
                | (r_extern << 27)
                | (((unsigned_type & 0xF) as u32) << 28);
            body.extend_from_slice(&base.to_le_bytes());
            body.extend_from_slice(&info_boot.to_le_bytes());
            // Offset +16: pointer to `_<sym>$tlv$init`
            let info_init = (init_sym & 0x00FF_FFFF)
                | (r_len << 25)
                | (r_extern << 27)
                | (((unsigned_type & 0xF) as u32) << 28);
            body.extend_from_slice(&(base + 16).to_le_bytes());
            body.extend_from_slice(&info_init.to_le_bytes());
        }
        (reloff, (defined_tls_syms.len() as u32) * 2)
    } else {
        (0, 0)
    };
    let mut custom_reloc_info: Vec<(u32, u32)> = Vec::with_capacity(art.custom_sections.len());
    for (ci, csec) in art.custom_sections.iter().enumerate() {
        let mut reloff = 0u32;
        let mut nreloc = 0u32;
        for &(cidx, ref rel) in &art.custom_relocs {
            if cidx as usize != ci {
                continue;
            }
            if nreloc == 0 {
                reloff = (header_and_cmds_size + body.len()) as u32;
            }
            let sym_num = sym_remap[rel.sym.index()] & 0x00FF_FFFF;
            let (mut r_type, r_pcrel, r_len) = macho_reloc_info(art.target.arch, rel.kind);
            if art.target.arch == obsidian_ir::Arch::X86_64
                && rel.kind == obsidian_obj::RelocKind::PcRel32
                && (!csec.is_exec || csec.bytes.get(rel.offset.wrapping_sub(1) as usize) != Some(&0xE8))
            {
                r_type = X86_64_RELOC_SIGNED;
            }
            let r_extern = 1u32;
            let packed_info = sym_num
                | ((r_pcrel as u32) << 24)
                | (((r_len & 0x3) as u32) << 25)
                | (r_extern << 27)
                | (((r_type & 0xF) as u32) << 28);
            body.extend_from_slice(&(rel.offset as i32).to_le_bytes());
            body.extend_from_slice(&packed_info.to_le_bytes());
            nreloc += 1;
        }
        custom_reloc_info.push((reloff, nreloc));
    }
    align_vec(&mut body, 8);

    // 5. Serialize `nlist_64` symbol table (`16 bytes` per entry):
    let symoff = (header_and_cmds_size + body.len()) as u32;
    for &(strx, n_type, n_sect, n_desc, n_value) in &nlists {
        body.extend_from_slice(&strx.to_le_bytes());
        body.push(n_type);
        body.push(n_sect);
        body.extend_from_slice(&n_desc.to_le_bytes());
        body.extend_from_slice(&n_value.to_le_bytes());
    }

    // 6. Append string table (`strtab`):
    let stroff = (header_and_cmds_size + body.len()) as u32;
    body.extend_from_slice(&strtab);
    let strsize = strtab.len() as u32;

    // 7. Assemble final Mach-O 64 file:
    let mut out = Vec::with_capacity(header_and_cmds_size + body.len());

    // --- mach_header_64 (32 bytes) ---
    push_u32(&mut out, MH_MAGIC_64);
    push_u32(&mut out, cputype);
    push_u32(&mut out, cpusubtype);
    push_u32(&mut out, MH_OBJECT);
    push_u32(&mut out, 4); // ncmds = 4 (LC_SEGMENT_64, LC_BUILD_VERSION, LC_SYMTAB, LC_DYSYMTAB)
    push_u32(&mut out, sizeofcmds);
    push_u32(&mut out, MH_SUBSECTIONS_VIA_SYMBOLS);
    push_u32(&mut out, 0); // reserved

    // --- Load Command 1: LC_SEGMENT_64 ---
    push_u32(&mut out, LC_SEGMENT_64);
    push_u32(&mut out, seg_cmd_size);
    push_fixed_str16(&mut out, ""); // unnamed segment in MH_OBJECT
    push_u64(&mut out, 0);          // vmaddr
    push_u64(&mut out, vmsize);     // vmsize
    push_u64(&mut out, header_and_cmds_size as u64); // fileoff
    push_u64(&mut out, file_seg_size);               // filesize
    push_u32(&mut out, VM_PROT_READ | VM_PROT_WRITE | VM_PROT_EXECUTE); // maxprot
    push_u32(&mut out, VM_PROT_READ | VM_PROT_WRITE | VM_PROT_EXECUTE); // initprot
    push_u32(&mut out, nsects);
    push_u32(&mut out, 0); // flags

    // Section 1: ("__TEXT", "__text")
    write_sect64(
        &mut out,
        "__text",
        "__TEXT",
        text_addr,
        art.text.len() as u64,
        off_text,
        4, // align = 2^4 = 16 bytes
        reloff_text,
        nreloc_text,
        S_REGULAR | S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS,
    );
    // Section 2: ("__TEXT", "__const")
    write_sect64(
        &mut out,
        "__const",
        "__TEXT",
        rodata_addr,
        art.rodata.len() as u64,
        off_rodata,
        3, // align = 2^3 = 8 bytes
        reloff_rodata,
        nreloc_rodata,
        S_REGULAR,
    );
    // Section 3: ("__DATA", "__data")
    write_sect64(
        &mut out,
        "__data",
        "__DATA",
        data_addr,
        art.data.len() as u64,
        off_data,
        3,
        reloff_data,
        nreloc_data,
        S_REGULAR,
    );
    if has_tdata {
        write_sect64(
            &mut out,
            "__thread_data",
            "__DATA",
            tdata_addr,
            art.tdata.len() as u64,
            off_tdata,
            3,
            reloff_tdata,
            nreloc_tdata,
            S_THREAD_LOCAL_REGULAR,
        );
    }
    if has_tvars {
        write_sect64(
            &mut out,
            "__thread_vars",
            "__DATA",
            tvars_addr,
            tvars_size,
            off_tvars,
            3,
            reloff_tvars,
            nreloc_tvars,
            S_THREAD_LOCAL_VARIABLES,
        );
    }
    if has_debug_line {
        const S_ATTR_DEBUG: u32 = 0x0200_0000;
        write_sect64(
            &mut out,
            "__debug_line",
            "__DWARF",
            debug_line_addr,
            art.debug_line.len() as u64,
            off_debug_line,
            0,
            0,
            0,
            S_REGULAR | S_ATTR_DEBUG,
        );
    }
    if has_debug_info {
        const S_ATTR_DEBUG: u32 = 0x0200_0000;
        write_sect64(
            &mut out,
            "__debug_info",
            "__DWARF",
            debug_info_addr,
            art.debug_info.len() as u64,
            off_debug_info,
            0,
            0,
            0,
            S_REGULAR | S_ATTR_DEBUG,
        );
    }
    if has_debug_abbrev {
        const S_ATTR_DEBUG: u32 = 0x0200_0000;
        write_sect64(
            &mut out,
            "__debug_abbrev",
            "__DWARF",
            debug_abbrev_addr,
            art.debug_abbrev.len() as u64,
            off_debug_abbrev,
            0,
            0,
            0,
            S_REGULAR | S_ATTR_DEBUG,
        );
    }
    if has_eh_frame {
        // `S_COALESCED | S_ATTR_NO_TOC | S_ATTR_STRIP_STATIC_SYMS | S_ATTR_LIVE_SUPPORT`, as
        // assemblers mark `__eh_frame`.
        write_sect64(
            &mut out,
            "__eh_frame",
            "__TEXT",
            eh_frame_addr,
            eh_frame.len() as u64,
            off_eh_frame,
            3,
            0,
            0,
            0x6800_000B,
        );
    }
    for (ci, csec) in art.custom_sections.iter().enumerate() {
        let (seg_name, sect_name) = parse_macho_seg_sect(&csec.name, csec.is_exec, csec.is_writable);
        let (reloff_c, nreloc_c) = custom_reloc_info[ci];
        let mut flags = S_REGULAR;
        if csec.is_exec {
            flags |= S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS;
        }
        if csec.no_dead_strip {
            flags |= S_ATTR_NO_DEAD_STRIP;
        }
        let align_log2 = (csec.align.max(1)).trailing_zeros();
        write_sect64(
            &mut out,
            sect_name,
            seg_name,
            custom_addrs[ci],
            csec.bytes.len() as u64,
            off_custom[ci],
            align_log2,
            reloff_c,
            nreloc_c,
            flags,
        );
    }
    // ("__DATA", "__bss")
    write_sect64(
        &mut out,
        "__bss",
        "__DATA",
        bss_addr,
        art.bss_size,
        0,
        3,
        0,
        0,
        S_ZEROFILL,
    );
    if has_tbss {
        write_sect64(
            &mut out,
            "__thread_bss",
            "__DATA",
            tbss_addr,
            art.tbss_size,
            0,
            3,
            0,
            0,
            S_THREAD_LOCAL_ZEROFILL,
        );
    }

    // --- Load Command 2: LC_BUILD_VERSION (24 bytes) ---
    push_u32(&mut out, LC_BUILD_VERSION);
    push_u32(&mut out, 24);
    push_u32(&mut out, platform);
    push_u32(&mut out, 0x000E_0000); // minos = 14.0.0
    push_u32(&mut out, 0x000E_0000); // sdk   = 14.0.0
    push_u32(&mut out, 0);           // ntools = 0

    // --- Load Command 3: LC_SYMTAB (24 bytes) ---
    push_u32(&mut out, LC_SYMTAB);
    push_u32(&mut out, 24);
    push_u32(&mut out, symoff);
    push_u32(&mut out, nlists.len() as u32);
    push_u32(&mut out, stroff);
    push_u32(&mut out, strsize);

    // --- Load Command 4: LC_DYSYMTAB (80 bytes) ---
    push_u32(&mut out, LC_DYSYMTAB);
    push_u32(&mut out, 80);
    push_u32(&mut out, 0);                        // ilocalsym
    push_u32(&mut out, nlocalsym);                // nlocalsym
    push_u32(&mut out, nlocalsym);                // iextdefsym
    push_u32(&mut out, nextdefsym);               // nextdefsym
    push_u32(&mut out, nlocalsym + nextdefsym);   // iundefsym
    push_u32(&mut out, nundefsym);                // nundefsym
    for _ in 0..12 {
        push_u32(&mut out, 0); // toc, modtab, extrefsyms, indirectsyms, extrel, locrel
    }

    debug_assert_eq!(out.len(), header_and_cmds_size);
    out.extend_from_slice(&body);
    out
}

/// Parses a custom section name (`"__SEG,__sect"` or `".my_sec"`) into Mach-O `(seg_name, sect_name)`.
pub(super) fn parse_macho_seg_sect<'a>(name: &'a str, is_exec: bool, is_writable: bool) -> (&'a str, &'a str) {
    if let Some((seg, sect)) = name.split_once(',') {
        (seg.trim(), sect.trim())
    } else if is_exec {
        ("__TEXT", name)
    } else if is_writable {
        ("__DATA", name)
    } else {
        ("__TEXT", name)
    }
}

/// `eh_frame` (as `obsidian_dwarf::emit_eh_frame` writes it, each FDE's `pc_begin` holding its
/// function's offset in `__text`) with every `pc_begin` turned into the PC-relative value it is
/// in this object, where `__text` is at `text_addr` and `__eh_frame` at `eh_addr`. Section
/// addresses are fixed in a relocatable Mach-O file, so `ld` reads these without relocations.
fn place_eh_frame(eh_frame: &[u8], text_addr: u64, eh_addr: u64) -> Vec<u8> {
    map_fde_pc_begins(eh_frame, |field, func| (text_addr as i64 + func) - (eh_addr as i64 + field as i64))
}

/// The inverse of [`place_eh_frame`], for reading an object back: each `pc_begin` becomes its
/// function's offset in `__text` again.
pub(super) fn unplace_eh_frame(eh_frame: &[u8], text_addr: u64, eh_addr: u64) -> Vec<u8> {
    map_fde_pc_begins(eh_frame, |field, pc_rel| (eh_addr as i64 + field as i64 + pc_rel) - text_addr as i64)
}

/// `eh_frame` with each FDE's 4-byte `pc_begin` replaced by `f(its offset in the section, its value)`.
fn map_fde_pc_begins(eh_frame: &[u8], f: impl Fn(usize, i64) -> i64) -> Vec<u8> {
    let mut out = eh_frame.to_vec();
    let mut at = 0usize;
    while at + 12 <= out.len() {
        let len = u32::from_le_bytes(out[at..at + 4].try_into().unwrap()) as usize;
        if len == 0 || len == 0xFFFF_FFFF {
            break;
        }
        let cie_pointer = u32::from_le_bytes(out[at + 4..at + 8].try_into().unwrap());
        if cie_pointer != 0 {
            let field = at + 8;
            let value = i32::from_le_bytes(out[field..field + 4].try_into().unwrap()) as i64;
            out[field..field + 4].copy_from_slice(&(f(field, value) as i32).to_le_bytes());
        }
        at += 4 + len;
    }
    out
}

/// `eh_frame` without the 4-byte zero entry that ends it in ELF.
fn strip_eh_frame_terminator(eh_frame: &[u8]) -> &[u8] {
    match eh_frame.len().checked_sub(4) {
        Some(n) if eh_frame[n..] == [0, 0, 0, 0] => &eh_frame[..n],
        _ => eh_frame,
    }
}
