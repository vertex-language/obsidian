//! Standalone static and dynamic Windows/UEFI PE32+ executable (`.exe`) writers.

use super::*;

/// Links internal relocations and emits a standalone 64-bit Windows/UEFI PE32+ executable (`.exe`).
pub fn emit_executable_pe(art: &Artifact, entry_sym_name: &str) -> Option<Vec<u8>> {
    emit_dynamic_executable_pe(art, entry_sym_name, &[])
}

/// Links internal relocations AND Windows DLL imports (`.idata` Import Directory Table,
/// Import Lookup Table, Import Address Table, Hint/Name Table, and `.text` jump thunks)
/// into a standalone 64-bit PE32+ executable (`.exe`).
///
/// `dlls` is a slice of `(dll_name, symbol_names)` pairs (e.g., `("kernel32.dll", &["ExitProcess"])`
/// or `("kernel32.dll", &[])` as a wildcard fallback).
pub fn emit_dynamic_executable_pe(
    art: &Artifact,
    entry_sym_name: &str,
    dlls: &[(&str, &[&str])],
) -> Option<Vec<u8>> {
    use obsidian_ir::Arch;
    use obsidian_obj::RelocKind;

    let mut linked = art.clone();
    let machine = coff_machine(linked.target.arch);
    let is_arm64 = linked.target.arch == Arch::AArch64;

    let entry_offset = linked
        .symbols
        .iter()
        .find(|s| s.name == entry_sym_name && s.section == Some(SectionId::Text))?
        .offset;

    // Group referenced external symbols by DLL index:
    let mut dll_imports: Vec<(&str, Vec<usize>)> =
        dlls.iter().map(|&(name, _)| (name, Vec::new())).collect();
    // Map `sym_idx -> (dll_idx, slot_within_dll, global_import_idx)`
    let mut sym_to_import: Vec<Option<(usize, usize, usize)>> = vec![None; linked.symbols.len()];
    let mut all_imports: Vec<(usize, usize, usize)> = Vec::new(); // (sym_idx, dll_idx, slot_in_dll)

    for rel in &linked.relocs {
        let sidx = rel.sym.index();
        let sym = &linked.symbols[sidx];
        if sym.section.is_none() && sym_to_import[sidx].is_none() {
            let mut found_dll: Option<usize> = None;
            for (di, &(_, syms)) in dlls.iter().enumerate() {
                if syms.iter().any(|&n| n == sym.name) {
                    found_dll = Some(di);
                    break;
                }
            }
            if found_dll.is_none() {
                for (di, &(_, syms)) in dlls.iter().enumerate() {
                    if syms.is_empty() {
                        found_dll = Some(di);
                        break;
                    }
                }
            }
            let di = found_dll?;
            let slot_in_dll = dll_imports[di].1.len();
            let global_idx = all_imports.len();
            dll_imports[di].1.push(sidx);
            all_imports.push((sidx, di, slot_in_dll));
            sym_to_import[sidx] = Some((di, slot_in_dll, global_idx));
        }
    }

    // Filter to DLLs that actually have >= 1 imported symbol:
    let active_dlls: Vec<(&str, Vec<usize>)> = dll_imports
        .into_iter()
        .filter(|(_, syms)| !syms.is_empty())
        .collect();
    let has_imports = !active_dlls.is_empty();

    // Recompute per-symbol `(active_dll_idx, slot_in_dll, global_idx)`:
    let mut flat_imports: Vec<(usize, usize, usize)> = Vec::new();
    sym_to_import.fill(None);
    for (adi, (_, syms)) in active_dlls.iter().enumerate() {
        for (slot, &sidx) in syms.iter().enumerate() {
            let gidx = flat_imports.len();
            sym_to_import[sidx] = Some((adi, slot, gidx));
            flat_imports.push((sidx, adi, slot));
        }
    }

    let image_base: u64 = 0x0000_0001_4000_0000;
    let sect_align: u32 = 0x1000;
    let file_align: u32 = 0x0200; // 512 bytes

    // Reserve thunk bytes at the end of `.text`:
    let stub_size: u32 = if is_arm64 { 12 } else { 6 };
    let thunks_off_in_text: u32 = align_up_u32(linked.text.len() as u32, 4);
    let total_text_len: u32 = if has_imports {
        thunks_off_in_text + (flat_imports.len() as u32) * stub_size
    } else {
        linked.text.len() as u32
    };

    // Dynamic page-aligned RVA layout:
    let text_rva: u32 = 0x1000;
    let text_vsize_aligned = align_up_u32(total_text_len.max(1), sect_align);
    let rdata_rva: u32 = text_rva + text_vsize_aligned;
    let rdata_vsize_aligned = align_up_u32((linked.rodata.len() as u32).max(1), sect_align);
    let data_rva: u32 = rdata_rva + rdata_vsize_aligned;
    let data_vsize_aligned = align_up_u32(
        ((linked.data.len() as u64 + linked.bss_size) as u32).max(1),
        sect_align,
    );
    let idata_rva: u32 = data_rva + data_vsize_aligned;

    // Build `.idata` section if `has_imports`:
    //   [IAT (all DLLs, null-terminated per DLL)]
    //   [ILT / OriginalFirstThunk (same layout)]
    //   [Import Directory Table (20 bytes * (active_dlls.len() + 1))]
    //   [DLL name ASCII strings]
    //   [IMAGE_IMPORT_BY_NAME Hint/Name entries]
    let mut idata_bytes: Vec<u8> = Vec::new();
    let mut iat_slot_rvas: Vec<u32> = vec![0; flat_imports.len()];
    let mut import_dir_rva: u32 = 0;
    let mut import_dir_size: u32 = 0;
    let mut iat_dir_rva: u32 = 0;
    let mut iat_dir_size: u32 = 0;

    if has_imports {
        // Number of u64 entries in IAT (and ILT): sum over DLLs of (syms.len() + 1)
        let mut dll_iat_offs: Vec<u32> = Vec::with_capacity(active_dlls.len());
        let mut cursor: u32 = 0;
        let mut g_cursor = 0usize;
        for (_, syms) in &active_dlls {
            dll_iat_offs.push(cursor);
            for _ in syms {
                iat_slot_rvas[g_cursor] = idata_rva + cursor;
                cursor += 8;
                g_cursor += 1;
            }
            cursor += 8; // null terminator entry
        }
        let iat_total_bytes = cursor;
        iat_dir_rva = idata_rva;
        iat_dir_size = iat_total_bytes;

        let ilt_base_off = iat_total_bytes;
        let dir_base_off = ilt_base_off + iat_total_bytes;
        import_dir_rva = idata_rva + dir_base_off;
        import_dir_size = ((active_dlls.len() as u32) + 1) * 20;

        let mut str_cursor = dir_base_off + import_dir_size;
        let mut dll_name_rvas: Vec<u32> = Vec::with_capacity(active_dlls.len());
        let mut str_blob: Vec<u8> = Vec::new();
        for &(dll_name, _) in &active_dlls {
            dll_name_rvas.push(idata_rva + str_cursor);
            str_blob.extend_from_slice(dll_name.as_bytes());
            str_blob.push(0);
            if str_blob.len() % 2 != 0 {
                str_blob.push(0);
            }
            str_cursor = dir_base_off + import_dir_size + (str_blob.len() as u32);
        }

        let mut hint_name_rvas: Vec<u32> = Vec::with_capacity(flat_imports.len());
        for &(sidx, _, _) in &flat_imports {
            hint_name_rvas.push(idata_rva + str_cursor);
            // u16 hint = 0 + NUL-terminated ASCII name, 2-byte aligned:
            str_blob.extend_from_slice(&0u16.to_le_bytes());
            str_blob.extend_from_slice(linked.symbols[sidx].name.as_bytes());
            str_blob.push(0);
            if str_blob.len() % 2 != 0 {
                str_blob.push(0);
            }
            str_cursor = dir_base_off + import_dir_size + (str_blob.len() as u32);
        }

        // Write IAT:
        let mut g_idx = 0usize;
        for (_, syms) in &active_dlls {
            for _ in syms {
                push_u64(&mut idata_bytes, hint_name_rvas[g_idx] as u64);
                g_idx += 1;
            }
            push_u64(&mut idata_bytes, 0);
        }
        // Write ILT (identical initial values to IAT):
        let iat_snapshot = idata_bytes.clone();
        idata_bytes.extend_from_slice(&iat_snapshot);

        // Write IMAGE_IMPORT_DESCRIPTOR array + 20-byte null terminator:
        for (di, _) in active_dlls.iter().enumerate() {
            push_u32(&mut idata_bytes, idata_rva + ilt_base_off + dll_iat_offs[di]); // OriginalFirstThunk
            push_u32(&mut idata_bytes, 0); // TimeDateStamp
            push_u32(&mut idata_bytes, 0); // ForwarderChain
            push_u32(&mut idata_bytes, dll_name_rvas[di]); // Name RVA
            push_u32(&mut idata_bytes, idata_rva + dll_iat_offs[di]); // FirstThunk (IAT)
        }
        for _ in 0..5 {
            push_u32(&mut idata_bytes, 0);
        }
        idata_bytes.extend_from_slice(&str_blob);
    }

    // Build indirect-jump thunks appended to `.text`:
    let mut thunks_bytes: Vec<u8> = Vec::new();
    if has_imports {
        for gidx in 0..flat_imports.len() {
            let thunk_vaddr =
                image_base + (text_rva as u64) + (thunks_off_in_text as u64) + (gidx as u64) * (stub_size as u64);
            let iat_vaddr = image_base + (iat_slot_rvas[gidx] as u64);
            if is_arm64 {
                let page_delta = ((iat_vaddr & !0xFFF) as i64) - ((thunk_vaddr & !0xFFF) as i64);
                let imm21 = (page_delta >> 12) as i32;
                let immlo = (imm21 as u32) & 0x3;
                let immhi = ((imm21 as u32) >> 2) & 0x7_FFFF;
                let adrp_x16: u32 = 0x9000_0010 | (immlo << 29) | (immhi << 5);
                let page_off = ((iat_vaddr & 0xFFF) >> 3) as u32;
                let ldr_x16: u32 = 0xF940_0210 | (page_off << 10);
                let br_x16: u32 = 0xD61F_0200;
                thunks_bytes.extend_from_slice(&adrp_x16.to_le_bytes());
                thunks_bytes.extend_from_slice(&ldr_x16.to_le_bytes());
                thunks_bytes.extend_from_slice(&br_x16.to_le_bytes());
            } else {
                let disp32 = (iat_vaddr as i64).wrapping_sub(thunk_vaddr as i64 + 6) as i32;
                thunks_bytes.push(0xFF);
                thunks_bytes.push(0x25);
                thunks_bytes.extend_from_slice(&disp32.to_le_bytes());
            }
        }
    }

    let bss_rva = data_rva + (linked.data.len() as u32);
    let sec_vaddr = |sec: SectionId| -> u64 {
        match sec {
            SectionId::Text => image_base + (text_rva as u64),
            SectionId::Rodata => image_base + (rdata_rva as u64),
            SectionId::Data => image_base + (data_rva as u64),
            SectionId::Bss => image_base + (bss_rva as u64),
            SectionId::Tdata => image_base + (data_rva as u64),
            SectionId::Tbss => image_base + (bss_rva as u64),
        }
    };

    // Patch all internal AND external relocations:
    let relocs = linked.relocs.clone();
    for rel in &relocs {
        let sidx = rel.sym.index();
        let sym = &linked.symbols[sidx];
        let sym_vaddr = if let Some(sec) = sym.section {
            sec_vaddr(sec) + (sym.offset as u64)
        } else if let Some((_, _, gidx)) = sym_to_import[sidx] {
            match rel.kind {
                RelocKind::AArch64GotPage21
                | RelocKind::AArch64GotPageOff12Ldr64
                | RelocKind::GotPcRel32 => {
                    image_base + (iat_slot_rvas[gidx] as u64)
                }
                _ => {
                    image_base
                        + (text_rva as u64)
                        + (thunks_off_in_text as u64)
                        + (gidx as u64) * (stub_size as u64)
                }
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
            false,
        ) {
            return None;
        }
    }

    if has_imports {
        linked.text.resize(thunks_off_in_text as usize, 0x90);
        linked.text.extend_from_slice(&thunks_bytes);
    }

    let text_raw_size = align_up_u32(linked.text.len() as u32, file_align);
    let rdata_raw_size = align_up_u32(linked.rodata.len() as u32, file_align);
    let data_raw_size = align_up_u32(linked.data.len() as u32, file_align);
    let idata_raw_size = if has_imports {
        align_up_u32(idata_bytes.len() as u32, file_align)
    } else {
        0
    };

    let num_sections: u16 = if has_imports { 4 } else { 3 };
    let headers_raw_size: u32 = 0x0200; // 512 bytes covers DOS + PE + COFF + OptHdr64 + up to 4 Shdrs (488 bytes)
    let text_file_ptr = headers_raw_size;
    let rdata_file_ptr = text_file_ptr + text_raw_size;
    let data_file_ptr = rdata_file_ptr + rdata_raw_size;
    let idata_file_ptr = data_file_ptr + data_raw_size;
    let size_of_image: u32 = if has_imports {
        idata_rva + align_up_u32((idata_bytes.len() as u32).max(1), sect_align)
    } else {
        idata_rva
    };

    let mut out = Vec::with_capacity((idata_file_ptr + idata_raw_size) as usize);

    // 1. Minimal 64-byte MS-DOS Header (`MZ`, `e_lfanew = 64` at offset `0x3C`):
    push_u16(&mut out, MZ_MAGIC);
    out.resize(0x3C, 0);
    push_u32(&mut out, 64);

    // 2. PE Signature (`"PE\0\0"`, 4 bytes) + IMAGE_FILE_HEADER (`20 bytes`):
    out.extend_from_slice(&PE_SIGNATURE);
    push_u16(&mut out, machine);
    push_u16(&mut out, num_sections);
    push_u32(&mut out, 0);
    push_u32(&mut out, 0);
    push_u32(&mut out, 0);
    push_u16(&mut out, 240);
    push_u16(&mut out, IMAGE_FILE_EXECUTABLE_IMAGE | IMAGE_FILE_LARGE_ADDRESS_AWARE);

    // 3. IMAGE_OPTIONAL_HEADER64 (240 bytes):
    push_u16(&mut out, PE32_PLUS_MAGIC);
    out.push(14);
    out.push(0);
    push_u32(&mut out, text_raw_size);
    push_u32(&mut out, rdata_raw_size + data_raw_size + idata_raw_size);
    push_u32(&mut out, 0);
    push_u32(&mut out, text_rva + entry_offset);
    push_u32(&mut out, text_rva);
    push_u64(&mut out, image_base);
    push_u32(&mut out, sect_align);
    push_u32(&mut out, file_align);
    push_u16(&mut out, 6);
    push_u16(&mut out, 0);
    push_u16(&mut out, 0);
    push_u16(&mut out, 0);
    push_u16(&mut out, 6);
    push_u16(&mut out, 0);
    push_u32(&mut out, 0);
    push_u32(&mut out, size_of_image);
    push_u32(&mut out, headers_raw_size);
    push_u32(&mut out, 0);
    push_u16(&mut out, IMAGE_SUBSYSTEM_WINDOWS_CUI);
    push_u16(&mut out, 0x8160);
    push_u64(&mut out, 0x10_0000);
    push_u64(&mut out, 0x1000);
    push_u64(&mut out, 0x10_0000);
    push_u64(&mut out, 0x1000);
    push_u32(&mut out, 0);
    push_u32(&mut out, 16);
    // 16 x IMAGE_DATA_DIRECTORY (128 bytes): [1] = Import Directory, [12] = IAT
    for dir_idx in 0..16u32 {
        if dir_idx == 1 && has_imports {
            push_u32(&mut out, import_dir_rva);
            push_u32(&mut out, import_dir_size);
        } else if dir_idx == 12 && has_imports {
            push_u32(&mut out, iat_dir_rva);
            push_u32(&mut out, iat_dir_size);
        } else {
            push_u64(&mut out, 0);
        }
    }

    // 4. IMAGE_SECTION_HEADERs:
    write_coff_shdr(
        &mut out,
        ".text",
        linked.text.len() as u32,
        text_rva,
        text_raw_size,
        text_file_ptr,
        0,
        0,
        IMAGE_SCN_CNT_CODE | IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ,
    );
    write_coff_shdr(
        &mut out,
        ".rdata",
        linked.rodata.len() as u32,
        rdata_rva,
        rdata_raw_size,
        rdata_file_ptr,
        0,
        0,
        IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ,
    );
    write_coff_shdr(
        &mut out,
        ".data",
        (linked.data.len() as u64 + linked.bss_size) as u32,
        data_rva,
        data_raw_size,
        data_file_ptr,
        0,
        0,
        IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE,
    );
    if has_imports {
        write_coff_shdr(
            &mut out,
            ".idata",
            idata_bytes.len() as u32,
            idata_rva,
            idata_raw_size,
            idata_file_ptr,
            0,
            0,
            IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE,
        );
    }

    // Pad headers to `headers_raw_size` (`0x200` = 512 bytes) and write sections:
    out.resize(headers_raw_size as usize, 0);
    out.extend_from_slice(&linked.text);
    out.resize(rdata_file_ptr as usize, 0);
    out.extend_from_slice(&linked.rodata);
    out.resize(data_file_ptr as usize, 0);
    out.extend_from_slice(&linked.data);
    out.resize(idata_file_ptr as usize, 0);
    if has_imports {
        out.extend_from_slice(&idata_bytes);
        out.resize((idata_file_ptr + idata_raw_size) as usize, 0);
    }

    Some(out)
}

