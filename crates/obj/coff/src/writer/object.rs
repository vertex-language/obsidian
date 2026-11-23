//! Relocatable Windows/UEFI COFF object file (`.obj`) writer.

use super::*;

/// Serializes an [`Artifact`] into a Microsoft COFF relocatable object file (`.obj`).
///
/// ### Emitted COFF Structure
/// 1. `IMAGE_FILE_HEADER` (`20 bytes`)
/// 2. 4 `IMAGE_SECTION_HEADER` entries (`4 * 40 = 160 bytes`):
///    - `[1]` `.text` (`IMAGE_SCN_CNT_CODE | IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ`)
///    - `[2]` `.rdata` (`IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ`)
///    - `[3]` `.data` (`IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE`)
///    - `[4]` `.bss` (`IMAGE_SCN_CNT_UNINITIALIZED_DATA | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE`)
/// 3. Section raw data (`.text`, `.rdata`, `.data`)
/// 4. 10-byte `IMAGE_RELOCATION` entries for `.text`
/// 5. 18-byte `IMAGE_SYMBOL` symbol table entries
/// 6. COFF string table (`4-byte` length prefix + null-terminated long names)
pub fn emit_relocatable_coff(art: &Artifact) -> Vec<u8> {
    let machine = coff_machine(art.target.arch);
    let has_tls = !art.tdata.is_empty()
        || art.tbss_size > 0
        || art.symbols.iter().any(|s| s.section.is_some_and(SectionId::is_tls));
    let has_pdata = !art.pdata.is_empty();
    let has_xdata = !art.xdata.is_empty();
    let has_debug_s = !art.debug_s.is_empty();
    let has_debug_t = !art.debug_t.is_empty();
    let first_custom_sec_num: i16 = 5
        + if has_tls { 1 } else { 0 }
        + if has_pdata { 1 } else { 0 }
        + if has_xdata { 1 } else { 0 }
        + if has_debug_s { 1 } else { 0 }
        + if has_debug_t { 1 } else { 0 };
    let nsects: u16 = (first_custom_sec_num as u16 - 1) + (art.custom_sections.len() as u16);
    let headers_size: usize = 20 + (nsects as usize) * 40;

    let mut tls_bytes = art.tdata.clone();
    if art.tbss_size > 0 {
        align_vec(&mut tls_bytes, 8);
    }
    let tbss_base_in_tls = tls_bytes.len() as u32;
    if art.tbss_size > 0 {
        tls_bytes.resize(tls_bytes.len() + (art.tbss_size as usize), 0);
    }

    let mut body = Vec::with_capacity(
        art.text.len() + art.rodata.len() + art.data.len() + tls_bytes.len() + 256,
    );

    let ptr_text = if art.text.is_empty() {
        0u32
    } else {
        (headers_size + body.len()) as u32
    };
    body.extend_from_slice(&art.text);
    align_vec(&mut body, 8);

    let ptr_rdata = if art.rodata.is_empty() {
        0u32
    } else {
        (headers_size + body.len()) as u32
    };
    body.extend_from_slice(&art.rodata);
    align_vec(&mut body, 8);

    let ptr_data = if art.data.is_empty() {
        0u32
    } else {
        (headers_size + body.len()) as u32
    };
    body.extend_from_slice(&art.data);
    align_vec(&mut body, 8);

    let ptr_tls = if !has_tls || tls_bytes.is_empty() {
        0u32
    } else {
        (headers_size + body.len()) as u32
    };
    if has_tls {
        body.extend_from_slice(&tls_bytes);
        align_vec(&mut body, 8);
    }

    let ptr_pdata = if !has_pdata {
        0u32
    } else {
        (headers_size + body.len()) as u32
    };
    if has_pdata {
        body.extend_from_slice(&art.pdata);
        align_vec(&mut body, 4);
    }

    let ptr_xdata = if !has_xdata {
        0u32
    } else {
        (headers_size + body.len()) as u32
    };
    if has_xdata {
        body.extend_from_slice(&art.xdata);
        align_vec(&mut body, 4);
    }

    let ptr_debug_s = if !has_debug_s {
        0u32
    } else {
        (headers_size + body.len()) as u32
    };
    if has_debug_s {
        body.extend_from_slice(&art.debug_s);
        align_vec(&mut body, 4);
    }

    let ptr_debug_t = if !has_debug_t {
        0u32
    } else {
        (headers_size + body.len()) as u32
    };
    if has_debug_t {
        body.extend_from_slice(&art.debug_t);
        align_vec(&mut body, 4);
    }

    let mut ptr_custom: Vec<u32> = Vec::with_capacity(art.custom_sections.len());
    for csec in &art.custom_sections {
        if csec.bytes.is_empty() {
            ptr_custom.push(0);
        } else {
            ptr_custom.push((headers_size + body.len()) as u32);
            body.extend_from_slice(&csec.bytes);
            align_vec(&mut body, 8);
        }
    }

    // Serialize 10-byte COFF relocation entries (`VirtualAddress: u32, SymbolTableIndex: u32, Type: u16`):
    let serialize_sec_relocs = |body: &mut Vec<u8>, target_sec: SectionId| -> (u32, u16) {
        let mut ptr_relocs = 0u32;
        let mut nrelocs = 0u16;
        for rel in &art.relocs {
            if rel.section != target_sec {
                continue;
            }
            if nrelocs == 0 {
                ptr_relocs = (headers_size + body.len()) as u32;
            }
            let r_type = coff_reloc_type(art.target.arch, rel.kind);
            body.extend_from_slice(&rel.offset.to_le_bytes());
            body.extend_from_slice(&rel.sym.0.to_le_bytes());
            body.extend_from_slice(&r_type.to_le_bytes());
            nrelocs += 1;
        }
        (ptr_relocs, nrelocs)
    };
    let (ptr_relocs_text, nrelocs_text) = serialize_sec_relocs(&mut body, SectionId::Text);
    let (ptr_relocs_rdata, nrelocs_rdata) = serialize_sec_relocs(&mut body, SectionId::Rodata);
    let (ptr_relocs_data, nrelocs_data) = serialize_sec_relocs(&mut body, SectionId::Data);
    let (ptr_relocs_tls, nrelocs_tls) = if has_tls {
        serialize_sec_relocs(&mut body, SectionId::Tdata)
    } else {
        (0, 0)
    };
    let mut custom_reloc_info: Vec<(u32, u16)> = Vec::with_capacity(art.custom_sections.len());
    for ci in 0..art.custom_sections.len() {
        let mut ptr_r = 0u32;
        let mut nr = 0u16;
        for &(cidx, ref rel) in &art.custom_relocs {
            if cidx as usize != ci {
                continue;
            }
            if nr == 0 {
                ptr_r = (headers_size + body.len()) as u32;
            }
            let r_type = coff_reloc_type(art.target.arch, rel.kind);
            body.extend_from_slice(&rel.offset.to_le_bytes());
            body.extend_from_slice(&rel.sym.0.to_le_bytes());
            body.extend_from_slice(&r_type.to_le_bytes());
            nr += 1;
        }
        custom_reloc_info.push((ptr_r, nr));
    }
    align_vec(&mut body, 4);

    // Serialize 18-byte COFF symbol records & string table (starts with 4-byte total size):
    let ptr_symtab = (headers_size + body.len()) as u32;
    let mut strtab = Vec::with_capacity(64);
    strtab.extend_from_slice(&4u32.to_le_bytes()); // initial size = 4 bytes

    // Pre-register any custom section names longer than 8 bytes in the COFF string table:
    let mut custom_shdr_names: Vec<alloc::string::String> =
        Vec::with_capacity(art.custom_sections.len());
    for csec in &art.custom_sections {
        if csec.name.len() <= 8 {
            custom_shdr_names.push(csec.name.clone());
        } else {
            let str_off = strtab.len() as u32;
            strtab.extend_from_slice(csec.name.as_bytes());
            strtab.push(0);
            custom_shdr_names.push(alloc::format!("/{str_off}"));
        }
    }

    for sym in &art.symbols {
        let name_bytes = sym.name.as_bytes();
        if name_bytes.len() <= 8 {
            let mut short_name = [0u8; 8];
            short_name[..name_bytes.len()].copy_from_slice(name_bytes);
            body.extend_from_slice(&short_name);
        } else {
            let str_off = strtab.len() as u32;
            strtab.extend_from_slice(name_bytes);
            strtab.push(0);
            body.extend_from_slice(&0u32.to_le_bytes()); // Zeroes == 0 means long name in string table!
            body.extend_from_slice(&str_off.to_le_bytes());
        }

        let value = match sym.section {
            Some(SectionId::Tbss) => tbss_base_in_tls + sym.offset,
            _ => sym.offset,
        };
        let sec_num: i16 = if let Some(ci) = sym.custom_section {
            first_custom_sec_num + (ci as i16)
        } else {
            match sym.section {
                Some(SectionId::Text)   => 1,
                Some(SectionId::Rodata) => 2,
                Some(SectionId::Data)   => 3,
                Some(SectionId::Bss)    => 4,
                Some(SectionId::Tdata) | Some(SectionId::Tbss) => 5,
                None                    => 0, // IMAGE_SYM_UNDEFINED
            }
        };
        let sym_type: u16 = if sym.kind == SymbolKind::Function {
            IMAGE_SYM_DTYPE_FUNCTION
        } else {
            0
        };
        let storage_class: u8 = if sym.linkage == Linkage::Local {
            IMAGE_SYM_CLASS_STATIC
        } else {
            IMAGE_SYM_CLASS_EXTERNAL
        };

        body.extend_from_slice(&value.to_le_bytes());
        body.extend_from_slice(&sec_num.to_le_bytes());
        body.extend_from_slice(&sym_type.to_le_bytes());
        body.push(storage_class);
        body.push(0); // NumberOfAuxSymbols = 0
    }

    // Patch final string-table byte size into `strtab[0..4]` and append to `body`:
    let strtab_len = strtab.len() as u32;
    strtab[0..4].copy_from_slice(&strtab_len.to_le_bytes());
    body.extend_from_slice(&strtab);

    let mut out = Vec::with_capacity(headers_size + body.len());

    // 1. IMAGE_FILE_HEADER (20 bytes):
    push_u16(&mut out, machine);
    push_u16(&mut out, nsects);
    push_u32(&mut out, 0); // TimeDateStamp
    push_u32(&mut out, ptr_symtab);
    push_u32(&mut out, art.symbols.len() as u32);
    push_u16(&mut out, 0); // SizeOfOptionalHeader = 0 for .obj
    push_u16(&mut out, 0); // Characteristics

    // 2. 4 x IMAGE_SECTION_HEADER (40 bytes each):
    // [1] .text
    write_coff_shdr(
        &mut out,
        ".text",
        0,
        0,
        art.text.len() as u32,
        ptr_text,
        ptr_relocs_text,
        nrelocs_text,
        IMAGE_SCN_CNT_CODE | IMAGE_SCN_ALIGN_16BYTES | IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ,
    );
    // [2] .rdata
    write_coff_shdr(
        &mut out,
        ".rdata",
        0,
        0,
        art.rodata.len() as u32,
        ptr_rdata,
        ptr_relocs_rdata,
        nrelocs_rdata,
        IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_ALIGN_8BYTES | IMAGE_SCN_MEM_READ,
    );
    // [3] .data
    write_coff_shdr(
        &mut out,
        ".data",
        0,
        0,
        art.data.len() as u32,
        ptr_data,
        ptr_relocs_data,
        nrelocs_data,
        IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_ALIGN_8BYTES | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE,
    );
    // [4] .bss
    write_coff_shdr(
        &mut out,
        ".bss",
        0,
        0,
        art.bss_size as u32,
        0,
        0,
        0,
        IMAGE_SCN_CNT_UNINITIALIZED_DATA | IMAGE_SCN_ALIGN_8BYTES | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE,
    );
    if has_tls {
        // [5] .tls$
        write_coff_shdr(
            &mut out,
            ".tls$",
            0,
            0,
            tls_bytes.len() as u32,
            ptr_tls,
            ptr_relocs_tls,
            nrelocs_tls,
            IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_ALIGN_8BYTES | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE,
        );
    }
    if has_pdata {
        write_coff_shdr(
            &mut out,
            ".pdata",
            0,
            0,
            art.pdata.len() as u32,
            ptr_pdata,
            0,
            0,
            IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_ALIGN_4BYTES | IMAGE_SCN_MEM_READ,
        );
    }
    if has_xdata {
        write_coff_shdr(
            &mut out,
            ".xdata",
            0,
            0,
            art.xdata.len() as u32,
            ptr_xdata,
            0,
            0,
            IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_ALIGN_4BYTES | IMAGE_SCN_MEM_READ,
        );
    }
    if has_debug_s {
        const IMAGE_SCN_MEM_DISCARDABLE: u32 = 0x0200_0000;
        write_coff_shdr(
            &mut out,
            ".debug$S",
            0,
            0,
            art.debug_s.len() as u32,
            ptr_debug_s,
            0,
            0,
            IMAGE_SCN_CNT_INITIALIZED_DATA
                | IMAGE_SCN_ALIGN_4BYTES
                | IMAGE_SCN_MEM_DISCARDABLE
                | IMAGE_SCN_MEM_READ,
        );
    }
    if has_debug_t {
        const IMAGE_SCN_MEM_DISCARDABLE: u32 = 0x0200_0000;
        write_coff_shdr(
            &mut out,
            ".debug$T",
            0,
            0,
            art.debug_t.len() as u32,
            ptr_debug_t,
            0,
            0,
            IMAGE_SCN_CNT_INITIALIZED_DATA
                | IMAGE_SCN_ALIGN_4BYTES
                | IMAGE_SCN_MEM_DISCARDABLE
                | IMAGE_SCN_MEM_READ,
        );
    }
    for (ci, csec) in art.custom_sections.iter().enumerate() {
        let (ptr_r, nr) = custom_reloc_info[ci];
        let mut chars = IMAGE_SCN_MEM_READ | IMAGE_SCN_ALIGN_8BYTES;
        if csec.is_exec {
            chars |= IMAGE_SCN_CNT_CODE | IMAGE_SCN_MEM_EXECUTE;
        } else {
            chars |= IMAGE_SCN_CNT_INITIALIZED_DATA;
        }
        if csec.is_writable {
            chars |= IMAGE_SCN_MEM_WRITE;
        }
        write_coff_shdr(
            &mut out,
            &custom_shdr_names[ci],
            0,
            0,
            csec.bytes.len() as u32,
            ptr_custom[ci],
            ptr_r,
            nr,
            chars,
        );
    }

    debug_assert_eq!(out.len(), headers_size);
    out.extend_from_slice(&body);
    out
}

#[derive(Clone, Copy)]
enum MappedCoffSec {
    Std(SectionId),
    Custom(u16),
}

/// Parses a Windows/UEFI COFF relocatable object file (`.obj`) back into an [`Artifact`].
pub fn read_relocatable_coff(bytes: &[u8]) -> Option<Artifact> {
    use alloc::string::String;
    use obsidian_ir::{Sym, Target, Visibility};
    use obsidian_obj::{CustomSection, Reloc, SymbolRecord};

    if bytes.len() < 20 {
        return None;
    }
    let machine = u16::from_le_bytes([bytes[0], bytes[1]]);
    let target = match machine {
        IMAGE_FILE_MACHINE_AMD64 => Target::x86_64_windows(),
        IMAGE_FILE_MACHINE_ARM64 => Target::aarch64_windows(),
        _ => return None,
    };
    let nsects = u16::from_le_bytes([bytes[2], bytes[3]]) as usize;
    let ptr_symtab = u32::from_le_bytes(bytes[8..12].try_into().ok()?) as usize;
    let nsyms = u32::from_le_bytes(bytes[12..16].try_into().ok()?) as usize;
    let opt_hdr_size = u16::from_le_bytes([bytes[16], bytes[17]]) as usize;
    if opt_hdr_size != 0 {
        return None; // PE executables have a non-zero OptionalHeader; relocatable `.obj` has 0
    }

    let shdrs_start = 20usize;
    let shdrs_end = shdrs_start.checked_add(nsects.checked_mul(40)?)?;
    if shdrs_end > bytes.len() {
        return None;
    }

    // Locate string table right after symbol table (`ptr_symtab + nsyms * 18`):
    let strtab_off = ptr_symtab.checked_add(nsyms.checked_mul(18)?)?;
    if strtab_off + 4 > bytes.len() {
        return None;
    }
    let strtab_size = u32::from_le_bytes(bytes[strtab_off..strtab_off + 4].try_into().ok()?) as usize;
    if strtab_size < 4 || strtab_off.checked_add(strtab_size)? > bytes.len() {
        return None;
    }
    let strtab = &bytes[strtab_off..strtab_off + strtab_size];

    let read_strtab_cstr = |off: usize| -> Option<&str> {
        let rest = strtab.get(off..)?;
        let nul = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
        core::str::from_utf8(&rest[..nul]).ok()
    };

    let mut art = Artifact::new("coff_object", target);
    // 1-based section mapping `sec_map[sec_num - 1]`:
    let mut sec_map: Vec<Option<MappedCoffSec>> = vec![None; nsects];
    let mut sec_relocs: Vec<(usize, usize)> = vec![(0, 0); nsects];

    for i in 0..nsects {
        let sh = &bytes[shdrs_start + i * 40..shdrs_start + (i + 1) * 40];
        let raw_name = &sh[0..8];
        let name_end = raw_name.iter().position(|&b| b == 0).unwrap_or(8);
        let raw_name_str = core::str::from_utf8(&raw_name[..name_end]).ok()?;
        let sec_name = if let Some(off_str) = raw_name_str.strip_prefix('/') {
            let off = off_str.trim().parse::<usize>().ok()?;
            read_strtab_cstr(off)?
        } else {
            raw_name_str
        };

        let vsize = u32::from_le_bytes(sh[8..12].try_into().ok()?);
        let raw_size = u32::from_le_bytes(sh[16..20].try_into().ok()?) as usize;
        let ptr_raw = u32::from_le_bytes(sh[20..24].try_into().ok()?) as usize;
        let ptr_rel = u32::from_le_bytes(sh[24..28].try_into().ok()?) as usize;
        let nrel = u16::from_le_bytes(sh[32..34].try_into().ok()?) as usize;
        let chars = u32::from_le_bytes(sh[36..40].try_into().ok()?);
        sec_relocs[i] = (ptr_rel, nrel);

        if sec_name == ".bss" || (chars & IMAGE_SCN_CNT_UNINITIALIZED_DATA) != 0 {
            art.bss_size = (raw_size as u64).max(vsize as u64);
            sec_map[i] = Some(MappedCoffSec::Std(SectionId::Bss));
            continue;
        }

        let data = if raw_size > 0 {
            bytes.get(ptr_raw..ptr_raw.checked_add(raw_size)?)?
        } else {
            &[]
        };

        match sec_name {
            ".text" => {
                art.text = data.to_vec();
                sec_map[i] = Some(MappedCoffSec::Std(SectionId::Text));
            }
            ".rdata" => {
                art.rodata = data.to_vec();
                sec_map[i] = Some(MappedCoffSec::Std(SectionId::Rodata));
            }
            ".data" => {
                art.data = data.to_vec();
                sec_map[i] = Some(MappedCoffSec::Std(SectionId::Data));
            }
            ".tls$" => {
                art.tdata = data.to_vec();
                sec_map[i] = Some(MappedCoffSec::Std(SectionId::Tdata));
            }
            ".pdata" => {
                art.pdata = data.to_vec();
            }
            ".xdata" => {
                art.xdata = data.to_vec();
            }
            ".debug$S" => {
                art.debug_s = data.to_vec();
            }
            ".debug$T" => {
                art.debug_t = data.to_vec();
            }
            _ => {
                let cidx = art.custom_sections.len() as u16;
                art.custom_sections.push(CustomSection {
                    name: String::from(sec_name),
                    is_exec: (chars & IMAGE_SCN_MEM_EXECUTE) != 0,
                    is_writable: (chars & IMAGE_SCN_MEM_WRITE) != 0,
                    no_dead_strip: false,
                    align: 8,
                    bytes: data.to_vec(),
                });
                sec_map[i] = Some(MappedCoffSec::Custom(cidx));
            }
        }
    }

    // Parse 18-byte `IMAGE_SYMBOL` records:
    let mut coff_to_art_sym: Vec<Option<Sym>> = vec![None; nsyms];
    let mut s_idx = 0usize;
    while s_idx < nsyms {
        let off = ptr_symtab + s_idx * 18;
        let rec = bytes.get(off..off + 18)?;
        let zeroes = u32::from_le_bytes(rec[0..4].try_into().ok()?);
        let name = if zeroes == 0 {
            let str_off = u32::from_le_bytes(rec[4..8].try_into().ok()?) as usize;
            read_strtab_cstr(str_off)?
        } else {
            let raw = &rec[0..8];
            let end = raw.iter().position(|&b| b == 0).unwrap_or(8);
            core::str::from_utf8(&raw[..end]).ok()?
        };
        let value = u32::from_le_bytes(rec[8..12].try_into().ok()?);
        let sec_num = i16::from_le_bytes([rec[12], rec[13]]);
        let sym_type = u16::from_le_bytes([rec[14], rec[15]]);
        let storage_class = rec[16];
        let num_aux = rec[17] as usize;

        if !name.is_empty() {
            if sec_num == 0 {
                let sym_id = Sym(art.symbols.len() as u32);
                art.symbols.push(SymbolRecord {
                    name: String::from(name),
                    kind: SymbolKind::Extern,
                    linkage: Linkage::Extern,
                    visibility: Visibility::Default,
                    section: None,
                    offset: 0,
                    size: 0,
                    align: 1,
                    custom_section: None,
                    used: false,
                });
                coff_to_art_sym[s_idx] = Some(sym_id);
            } else if sec_num > 0 && (sec_num as usize) <= nsects {
                if let Some(mapped) = sec_map[(sec_num as usize) - 1] {
                    let (section, custom_section) = match mapped {
                        MappedCoffSec::Std(s) => (Some(s), None),
                        MappedCoffSec::Custom(c) => {
                            let cs = &art.custom_sections[c as usize];
                            let sec = if cs.is_exec {
                                SectionId::Text
                            } else if cs.is_writable {
                                SectionId::Data
                            } else {
                                SectionId::Rodata
                            };
                            (Some(sec), Some(c))
                        }
                    };
                    let linkage = if storage_class == IMAGE_SYM_CLASS_STATIC {
                        Linkage::Local
                    } else {
                        Linkage::Export
                    };
                    let kind = if sym_type == IMAGE_SYM_DTYPE_FUNCTION
                        || (section == Some(SectionId::Text) && custom_section.is_none())
                    {
                        SymbolKind::Function
                    } else if section == Some(SectionId::Tdata) {
                        SymbolKind::Tls
                    } else {
                        SymbolKind::Data
                    };
                    let align = if kind == SymbolKind::Function { 16 } else { 8 };
                    let sym_id = Sym(art.symbols.len() as u32);
                    art.symbols.push(SymbolRecord {
                        name: String::from(name),
                        kind,
                        linkage,
                        visibility: Visibility::Default,
                        section,
                        offset: value,
                        size: 0,
                        align,
                        custom_section,
                        used: false,
                    });
                    coff_to_art_sym[s_idx] = Some(sym_id);
                }
            }
        }
        s_idx += 1 + num_aux;
    }

    // Parse 10-byte `IMAGE_RELOCATION` records per section:
    for i in 0..nsects {
        let Some(target_sec) = sec_map[i] else {
            continue;
        };
        let (ptr_rel, nrel) = sec_relocs[i];
        if nrel == 0 {
            continue;
        }
        for ri in 0..nrel {
            let roff = ptr_rel.checked_add(ri.checked_mul(10)?)?;
            let rec = bytes.get(roff..roff + 10)?;
            let r_vaddr = u32::from_le_bytes(rec[0..4].try_into().ok()?);
            let r_sym_idx = u32::from_le_bytes(rec[4..8].try_into().ok()?) as usize;
            let r_type = u16::from_le_bytes(rec[8..10].try_into().ok()?);
            let sym = coff_to_art_sym.get(r_sym_idx).copied().flatten()?;
            let kind = reloc_kind_from_coff_type(target.arch, r_type)?;

            match target_sec {
                MappedCoffSec::Std(sec_id) => {
                    art.add_reloc(Reloc {
                        section: sec_id,
                        offset: r_vaddr,
                        sym,
                        kind,
                        addend: 0,
                    });
                }
                MappedCoffSec::Custom(cidx) => {
                    art.add_custom_reloc(
                        cidx,
                        Reloc {
                            section: SectionId::Data,
                            offset: r_vaddr,
                            sym,
                            kind,
                            addend: 0,
                        },
                    );
                }
            }
        }
    }

    Some(art)
}

