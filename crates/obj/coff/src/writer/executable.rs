//! Standalone static and dynamic Windows/UEFI PE32+ executable (`.exe`) writers.
//!
//! The image is laid out as:
//!
//! | Section  | Holds |
//! | -------- | ----- |
//! | `.text`  | code, then one jump thunk per imported function |
//! | `.rdata` | read-only data |
//! | `.data`  | initialized data, then zero-filled data (`.bss`) |
//! | `.tls`   | the thread-local template: initialized, then zero-filled (only with thread locals) |
//! | `.idata` | the import tables, the TLS directory and `_tls_index` |
//! | `.reloc` | base relocations for every absolute address, so the image can load anywhere (ASLR) |
//!
//! Thread locals use Windows' implicit TLS: code reads `_tls_index` and the
//! TEB's TLS array, then adds the variable's offset in `.tls` (`SECREL`). The
//! linker defines `_tls_index` and the TLS directory the loader reads.

use super::*;

/// Links internal relocations and emits a standalone 64-bit Windows/UEFI PE32+ executable (`.exe`).
pub fn emit_executable_pe(art: &Artifact, entry_sym_name: &str) -> Option<Vec<u8>> {
    emit_dynamic_executable_pe(art, entry_sym_name, &[])
}

/// `IMAGE_REL_BASED_DIR64`: a 64-bit address the loader adjusts by the load delta.
const IMAGE_REL_BASED_DIR64: u16 = 10;
/// `IMAGE_SCN_MEM_DISCARDABLE`.
const IMAGE_SCN_MEM_DISCARDABLE: u32 = 0x0200_0000;
/// `IMAGE_DLLCHARACTERISTICS_*`: high-entropy VA, dynamic base, NX compatible,
/// terminal-server aware.
const DLL_CHARACTERISTICS: u16 = 0x0020 | 0x0040 | 0x0100 | 0x8000;
/// Data directory indices.
const DIR_IMPORT: usize = 1;
const DIR_BASERELOC: usize = 5;
const DIR_TLS: usize = 9;
const DIR_IAT: usize = 12;
/// Where thread-local zero-filled data starts in `.tls`: after the
/// initialized part, rounded up to this.
const TLS_ALIGN: usize = 16;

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

    // `_tls_index` is the linker's to define, not an import.
    let tls_index_syms: Vec<usize> = linked
        .symbols
        .iter()
        .enumerate()
        .filter(|(_, s)| s.name == "_tls_index" && s.section.is_none())
        .map(|(i, _)| i)
        .collect();
    let has_tls = !tls_index_syms.is_empty()
        || !linked.tdata.is_empty()
        || linked.tbss_size > 0
        || linked
            .symbols
            .iter()
            .any(|s| matches!(s.section, Some(SectionId::Tdata | SectionId::Tbss)));

    // Group referenced external symbols by DLL index:
    let mut dll_imports: Vec<(&str, Vec<usize>)> =
        dlls.iter().map(|&(name, _)| (name, Vec::new())).collect();
    let mut sym_to_import: Vec<Option<(usize, usize, usize)>> = vec![None; linked.symbols.len()];

    for rel in &linked.relocs {
        let sidx = rel.sym.index();
        let sym = &linked.symbols[sidx];
        if sym.section.is_none() && sym_to_import[sidx].is_none() && !tls_index_syms.contains(&sidx) {
            let found_dll = dlls
                .iter()
                .position(|&(_, syms)| syms.iter().any(|&n| n == sym.name))
                .or_else(|| dlls.iter().position(|&(_, syms)| syms.is_empty()));
            let di = found_dll?;
            let slot_in_dll = dll_imports[di].1.len();
            dll_imports[di].1.push(sidx);
            sym_to_import[sidx] = Some((di, slot_in_dll, 0));
        }
    }

    // Keep only DLLs that something imports from, and number the imports:
    let active_dlls: Vec<(&str, Vec<usize>)> =
        dll_imports.into_iter().filter(|(_, syms)| !syms.is_empty()).collect();
    let has_imports = !active_dlls.is_empty();
    let mut flat_imports: Vec<usize> = Vec::new();
    sym_to_import.fill(None);
    for (adi, (_, syms)) in active_dlls.iter().enumerate() {
        for (slot, &sidx) in syms.iter().enumerate() {
            sym_to_import[sidx] = Some((adi, slot, flat_imports.len()));
            flat_imports.push(sidx);
        }
    }

    let image_base: u64 = 0x0000_0001_4000_0000;
    let sect_align: u32 = 0x1000;
    let file_align: u32 = 0x0200;

    // Thunks go at the end of `.text`:
    let stub_size: u32 = if is_arm64 { 12 } else { 6 };
    let thunks_off_in_text: u32 = align_up_u32(linked.text.len() as u32, 16);
    let total_text_len: u32 = if has_imports {
        thunks_off_in_text + (flat_imports.len() as u32) * stub_size
    } else {
        linked.text.len() as u32
    };

    // The thread-local template: initialized bytes, padded so zero-filled
    // data starts aligned, then the zero-filled data as explicit zeros. The
    // loader copies only the raw-data range into each thread's block and
    // leaves the rest of the block (`SizeOfZeroFill`) as the heap gave it,
    // so zero-initialized variables must be in the range, as MSVC's and
    // LLVM's linkers put them.
    let mut tls_template: Vec<u8> = Vec::new();
    let mut tbss_off_in_tls: u32 = 0;
    if has_tls {
        tls_template.extend_from_slice(&linked.tdata);
        if linked.tbss_size > 0 {
            let padded = linked.tdata.len().div_ceil(TLS_ALIGN) * TLS_ALIGN;
            tls_template.resize(padded, 0);
        }
        tbss_off_in_tls = tls_template.len() as u32;
        tls_template.resize(tls_template.len() + linked.tbss_size as usize, 0);
        if tls_template.is_empty() {
            // The loader wants a non-empty range.
            tls_template.resize(8, 0);
        }
    }
    let tls_vsize = tls_template.len() as u32;

    // Section RVAs, page-aligned, in file order:
    let text_rva: u32 = 0x1000;
    let rdata_rva: u32 = text_rva + align_up_u32(total_text_len.max(1), sect_align);
    let data_rva: u32 = rdata_rva + align_up_u32((linked.rodata.len() as u32).max(1), sect_align);
    let data_vsize = (linked.data.len() as u64 + linked.bss_size) as u32;
    let after_data = data_rva + align_up_u32(data_vsize.max(1), sect_align);
    let tls_rva: u32 = after_data;
    let idata_rva: u32 = if has_tls { tls_rva + align_up_u32(tls_vsize.max(1), sect_align) } else { after_data };

    // `.idata`:
    //   [IAT (per DLL, null-terminated)]
    //   [ILT (same layout)]
    //   [Import Directory Table]
    //   [DLL names, Hint/Name entries]
    //   [TLS directory, its callback list, `_tls_index`]
    let mut idata_bytes: Vec<u8> = Vec::new();
    let mut iat_slot_rvas: Vec<u32> = vec![0; flat_imports.len()];
    let mut import_dir_rva: u32 = 0;
    let mut import_dir_size: u32 = 0;
    let mut iat_dir_rva: u32 = 0;
    let mut iat_dir_size: u32 = 0;

    if has_imports {
        let mut dll_iat_offs: Vec<u32> = Vec::with_capacity(active_dlls.len());
        let mut cursor: u32 = 0;
        let mut g = 0usize;
        for (_, syms) in &active_dlls {
            dll_iat_offs.push(cursor);
            for _ in syms {
                iat_slot_rvas[g] = idata_rva + cursor;
                cursor += 8;
                g += 1;
            }
            cursor += 8;
        }
        let iat_total_bytes = cursor;
        iat_dir_rva = idata_rva;
        iat_dir_size = iat_total_bytes;

        let ilt_base_off = iat_total_bytes;
        let dir_base_off = ilt_base_off + iat_total_bytes;
        import_dir_rva = idata_rva + dir_base_off;
        import_dir_size = ((active_dlls.len() as u32) + 1) * 20;

        let strings_off = dir_base_off + import_dir_size;
        let mut str_blob: Vec<u8> = Vec::new();
        let mut dll_name_rvas: Vec<u32> = Vec::with_capacity(active_dlls.len());
        for &(dll_name, _) in &active_dlls {
            dll_name_rvas.push(idata_rva + strings_off + str_blob.len() as u32);
            str_blob.extend_from_slice(dll_name.as_bytes());
            str_blob.push(0);
            if str_blob.len() % 2 != 0 {
                str_blob.push(0);
            }
        }
        let mut hint_name_rvas: Vec<u32> = Vec::with_capacity(flat_imports.len());
        for &sidx in &flat_imports {
            hint_name_rvas.push(idata_rva + strings_off + str_blob.len() as u32);
            str_blob.extend_from_slice(&0u16.to_le_bytes());
            str_blob.extend_from_slice(linked.symbols[sidx].name.as_bytes());
            str_blob.push(0);
            if str_blob.len() % 2 != 0 {
                str_blob.push(0);
            }
        }

        // IAT, then the ILT with the same initial values:
        let mut g = 0usize;
        for (_, syms) in &active_dlls {
            for _ in syms {
                push_u64(&mut idata_bytes, hint_name_rvas[g] as u64);
                g += 1;
            }
            push_u64(&mut idata_bytes, 0);
        }
        let iat_snapshot = idata_bytes.clone();
        idata_bytes.extend_from_slice(&iat_snapshot);

        for (di, _) in active_dlls.iter().enumerate() {
            push_u32(&mut idata_bytes, idata_rva + ilt_base_off + dll_iat_offs[di]); // OriginalFirstThunk
            push_u32(&mut idata_bytes, 0); // TimeDateStamp
            push_u32(&mut idata_bytes, 0); // ForwarderChain
            push_u32(&mut idata_bytes, dll_name_rvas[di]); // Name
            push_u32(&mut idata_bytes, idata_rva + dll_iat_offs[di]); // FirstThunk
        }
        idata_bytes.extend_from_slice(&[0u8; 20]);
        idata_bytes.extend_from_slice(&str_blob);
    }

    // Absolute addresses the loader must adjust: (RVA of the 8 bytes).
    let mut base_relocs: Vec<u32> = Vec::new();

    // The TLS directory (`IMAGE_TLS_DIRECTORY64`), an empty callback list and `_tls_index`:
    let mut tls_dir_rva: u32 = 0;
    let mut tls_index_rva: u32 = 0;
    if has_tls {
        align_vec(&mut idata_bytes, 8);
        tls_dir_rva = idata_rva + idata_bytes.len() as u32;
        let callbacks_rva = tls_dir_rva + 40;
        tls_index_rva = callbacks_rva + 8;
        let va = |rva: u32| image_base + rva as u64;
        push_u64(&mut idata_bytes, va(tls_rva)); // StartAddressOfRawData
        push_u64(&mut idata_bytes, va(tls_rva + tls_template.len() as u32)); // EndAddressOfRawData
        push_u64(&mut idata_bytes, va(tls_index_rva)); // AddressOfIndex
        push_u64(&mut idata_bytes, va(callbacks_rva)); // AddressOfCallBacks
        push_u32(&mut idata_bytes, 0); // SizeOfZeroFill: the zeros are in the template
        push_u32(&mut idata_bytes, IMAGE_SCN_ALIGN_16BYTES); // Characteristics: the block's alignment
        push_u64(&mut idata_bytes, 0); // no callbacks
        push_u32(&mut idata_bytes, 0); // _tls_index, set by the loader
        push_u32(&mut idata_bytes, 0);
        for i in 0..4 {
            base_relocs.push(tls_dir_rva + i * 8);
        }
    }
    let has_idata = !idata_bytes.is_empty();
    let reloc_rva: u32 = if has_idata {
        idata_rva + align_up_u32(idata_bytes.len() as u32, sect_align)
    } else {
        idata_rva
    };

    // Jump thunks, one per imported function: `jmp [rip + IAT slot]` or
    // `adrp x16; ldr x16; br x16`.
    let mut thunks_bytes: Vec<u8> = Vec::new();
    for (gidx, iat_rva) in iat_slot_rvas.iter().enumerate() {
        let thunk_vaddr =
            image_base + (text_rva as u64) + (thunks_off_in_text as u64) + (gidx as u64) * (stub_size as u64);
        let iat_vaddr = image_base + (*iat_rva as u64);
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

    let bss_rva = data_rva + (linked.data.len() as u32);
    let sec_rva = |sec: SectionId| -> u32 {
        match sec {
            SectionId::Text => text_rva,
            SectionId::Rodata => rdata_rva,
            SectionId::Data => data_rva,
            SectionId::Bss => bss_rva,
            SectionId::Tdata => tls_rva,
            SectionId::Tbss => tls_rva + tbss_off_in_tls,
        }
    };
    let is_secrel = |k: RelocKind| {
        matches!(k, RelocKind::CoffSecrel32 | RelocKind::AArch64CoffSecrelHi12 | RelocKind::AArch64CoffSecrelLo12)
    };

    // Patch every relocation:
    let relocs = linked.relocs.clone();
    for rel in &relocs {
        let sidx = rel.sym.index();
        let sym = &linked.symbols[sidx];
        let target = if is_secrel(rel.kind) {
            // The variable's offset in the thread-local block.
            match sym.section {
                Some(SectionId::Tdata) => sym.offset as u64,
                Some(SectionId::Tbss) => (tbss_off_in_tls + sym.offset) as u64,
                _ => return None,
            }
        } else if let Some(sec) = sym.section {
            image_base + (sec_rva(sec) as u64) + (sym.offset as u64)
        } else if tls_index_syms.contains(&sidx) {
            image_base + tls_index_rva as u64
        } else if let Some((_, _, gidx)) = sym_to_import[sidx] {
            match rel.kind {
                RelocKind::AArch64GotPage21 | RelocKind::AArch64GotPageOff12Ldr64 | RelocKind::GotPcRel32 => {
                    image_base + (iat_slot_rvas[gidx] as u64)
                }
                _ => image_base + (text_rva as u64) + (thunks_off_in_text as u64) + (gidx as u64) * (stub_size as u64),
            }
        } else {
            return None;
        };
        let patch_rva = sec_rva(rel.section) + rel.offset;
        if rel.kind == RelocKind::Abs64 {
            base_relocs.push(patch_rva);
        }
        let sec_buf = linked.section_bytes_mut(rel.section)?;
        if !rel.kind.apply_in_place(
            sec_buf,
            rel.offset as usize,
            image_base + patch_rva as u64,
            target,
            rel.addend,
            false,
        ) {
            return None;
        }
    }
    // Relocations into thread-local data patch the template:
    tls_template[..linked.tdata.len()].copy_from_slice(&linked.tdata);

    if has_imports {
        linked.text.resize(thunks_off_in_text as usize, 0xCC);
        linked.text.extend_from_slice(&thunks_bytes);
    }

    let reloc_bytes = base_relocation_blocks(&mut base_relocs);

    // Section table: (name, contents, virtual size, RVA, characteristics).
    let rw = IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE;
    // An empty `.rdata` or `.data` still spans the page the layout above
    // gave it: a virtual size of 0 would leave a hole between sections,
    // and the loader rejects the image ("not a valid Win32 application").
    let mut sections: Vec<(&str, &[u8], u32, u32, u32)> = vec![
        (".text", &linked.text, linked.text.len() as u32, text_rva, IMAGE_SCN_CNT_CODE | IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ),
        (".rdata", &linked.rodata, (linked.rodata.len() as u32).max(1), rdata_rva, IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ),
        (".data", &linked.data, data_vsize.max(1), data_rva, rw),
    ];
    if has_tls {
        sections.push((".tls", &tls_template, tls_vsize, tls_rva, rw));
    }
    if has_idata {
        sections.push((".idata", &idata_bytes, idata_bytes.len() as u32, idata_rva, rw));
    }
    if !reloc_bytes.is_empty() {
        sections.push((
            ".reloc",
            &reloc_bytes,
            reloc_bytes.len() as u32,
            reloc_rva,
            IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_DISCARDABLE,
        ));
    }
    let size_of_image = sections
        .iter()
        .map(|&(_, _, vsize, rva, _)| rva + align_up_u32(vsize.max(1), sect_align))
        .max()
        .unwrap_or(text_rva);

    // DOS header (64) + "PE\0\0" (4) + COFF header (20) + optional header (240) + section headers.
    let headers_len = 64 + 4 + 20 + 240 + 40 * sections.len() as u32;
    let headers_raw_size = align_up_u32(headers_len, file_align);
    let mut file_ptrs: Vec<u32> = Vec::with_capacity(sections.len());
    let mut cursor = headers_raw_size;
    for &(_, bytes, _, _, _) in &sections {
        file_ptrs.push(cursor);
        cursor += align_up_u32(bytes.len() as u32, file_align);
    }
    let raw_size = |name: &str| -> u32 {
        sections
            .iter()
            .filter(|s| s.0 == name)
            .map(|s| align_up_u32(s.1.len() as u32, file_align))
            .sum()
    };
    let code_size = raw_size(".text");
    let init_data_size: u32 = sections
        .iter()
        .filter(|s| s.0 != ".text")
        .map(|s| align_up_u32(s.1.len() as u32, file_align))
        .sum();

    let mut out = Vec::with_capacity(cursor as usize);

    // 1. MS-DOS header (`MZ`, `e_lfanew = 64`):
    push_u16(&mut out, MZ_MAGIC);
    out.resize(0x3C, 0);
    push_u32(&mut out, 64);

    // 2. PE signature and IMAGE_FILE_HEADER:
    out.extend_from_slice(&PE_SIGNATURE);
    push_u16(&mut out, machine);
    push_u16(&mut out, sections.len() as u16);
    push_u32(&mut out, 0); // TimeDateStamp
    push_u32(&mut out, 0); // PointerToSymbolTable
    push_u32(&mut out, 0); // NumberOfSymbols
    push_u16(&mut out, 240); // SizeOfOptionalHeader
    push_u16(&mut out, IMAGE_FILE_EXECUTABLE_IMAGE | IMAGE_FILE_LARGE_ADDRESS_AWARE);

    // 3. IMAGE_OPTIONAL_HEADER64:
    push_u16(&mut out, PE32_PLUS_MAGIC);
    out.push(14); // MajorLinkerVersion
    out.push(0);
    push_u32(&mut out, code_size);
    push_u32(&mut out, init_data_size);
    push_u32(&mut out, 0); // SizeOfUninitializedData
    push_u32(&mut out, text_rva + entry_offset);
    push_u32(&mut out, text_rva); // BaseOfCode
    push_u64(&mut out, image_base);
    push_u32(&mut out, sect_align);
    push_u32(&mut out, file_align);
    push_u16(&mut out, 6); // MajorOperatingSystemVersion
    push_u16(&mut out, 0);
    push_u16(&mut out, 0); // MajorImageVersion
    push_u16(&mut out, 0);
    push_u16(&mut out, 6); // MajorSubsystemVersion
    push_u16(&mut out, 0);
    push_u32(&mut out, 0); // Win32VersionValue
    push_u32(&mut out, size_of_image);
    push_u32(&mut out, headers_raw_size);
    push_u32(&mut out, 0); // CheckSum
    push_u16(&mut out, IMAGE_SUBSYSTEM_WINDOWS_CUI);
    push_u16(&mut out, DLL_CHARACTERISTICS);
    // The main thread's stack: reserve 8 MiB, as Linux and macOS give, commit as it grows.
    push_u64(&mut out, 0x80_0000); // SizeOfStackReserve
    push_u64(&mut out, 0x1000); // SizeOfStackCommit
    push_u64(&mut out, 0x10_0000); // SizeOfHeapReserve
    push_u64(&mut out, 0x1000); // SizeOfHeapCommit
    push_u32(&mut out, 0); // LoaderFlags
    push_u32(&mut out, 16); // NumberOfRvaAndSizes
    let reloc_dir = if reloc_bytes.is_empty() { (0, 0) } else { (reloc_rva, reloc_bytes.len() as u32) };
    for dir in 0..16usize {
        let (rva, size) = match dir {
            DIR_IMPORT if has_imports => (import_dir_rva, import_dir_size),
            DIR_IAT if has_imports => (iat_dir_rva, iat_dir_size),
            DIR_TLS if has_tls => (tls_dir_rva, 40),
            DIR_BASERELOC => reloc_dir,
            _ => (0, 0),
        };
        push_u32(&mut out, rva);
        push_u32(&mut out, size);
    }

    // 4. Section headers:
    for (i, &(name, bytes, vsize, rva, flags)) in sections.iter().enumerate() {
        write_coff_shdr(
            &mut out,
            name,
            vsize,
            rva,
            align_up_u32(bytes.len() as u32, file_align),
            if bytes.is_empty() { 0 } else { file_ptrs[i] },
            0,
            0,
            flags,
        );
    }

    // 5. Section contents:
    out.resize(headers_raw_size as usize, 0);
    for (i, &(_, bytes, _, _, _)) in sections.iter().enumerate() {
        out.resize(file_ptrs[i] as usize, 0);
        out.extend_from_slice(bytes);
    }
    out.resize(cursor as usize, 0);

    Some(out)
}

/// The `.reloc` section: one block per 4 KiB page with an absolute address,
/// each entry `DIR64 << 12 | offset in the page`, blocks padded to 4 bytes.
fn base_relocation_blocks(rvas: &mut Vec<u32>) -> Vec<u8> {
    rvas.sort_unstable();
    rvas.dedup();
    let mut out = Vec::new();
    let mut i = 0;
    while i < rvas.len() {
        let page = rvas[i] & !0xFFF;
        let start = out.len();
        push_u32(&mut out, page);
        push_u32(&mut out, 0); // block size, filled in below
        while i < rvas.len() && rvas[i] & !0xFFF == page {
            push_u16(&mut out, (IMAGE_REL_BASED_DIR64 << 12) | (rvas[i] & 0xFFF) as u16);
            i += 1;
        }
        if (out.len() - start) % 4 != 0 {
            push_u16(&mut out, 0); // IMAGE_REL_BASED_ABSOLUTE padding
        }
        let size = (out.len() - start) as u32;
        out[start + 4..start + 8].copy_from_slice(&size.to_le_bytes());
    }
    out
}
