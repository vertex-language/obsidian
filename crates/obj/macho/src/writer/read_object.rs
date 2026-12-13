//! Mach-O 64 relocatable object (`.o` `MH_OBJECT`) reader/parser.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use obsidian_ir::{Linkage, Os};
use obsidian_obj::{Artifact, SectionId, SymbolKind};

use crate::defs::*;

#[derive(Clone, Copy, PartialEq, Eq)]
enum MappedMachoSec {
    Std(SectionId),
    Custom(u16),
    Tvars,
    Debug,
}

/// Parses a 64-bit relocatable Mach-O object file (`.o`, `MH_OBJECT`) back into an [`Artifact`].
pub fn read_relocatable_macho(bytes: &[u8]) -> Option<Artifact> {
    use alloc::string::String;
    use obsidian_ir::{Sym, Target, Visibility};
    use obsidian_obj::{CustomSection, Reloc, SymbolRecord};

    if bytes.len() < 32 {
        return None;
    }
    let magic = u32::from_le_bytes(bytes[0..4].try_into().ok()?);
    if magic != MH_MAGIC_64 {
        return None;
    }
    let cputype = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
    let filetype = u32::from_le_bytes(bytes[12..16].try_into().ok()?);
    if filetype != MH_OBJECT {
        return None;
    }
    let ncmds = u32::from_le_bytes(bytes[16..20].try_into().ok()?) as usize;

    let mut target = match cputype {
        CPU_TYPE_ARM64 => Target::aarch64_macos(),
        CPU_TYPE_X86_64 => Target::x86_64_macos(),
        _ => return None,
    };

    // Walk load commands first to check `LC_BUILD_VERSION` platform and locate `LC_SEGMENT_64` / `LC_SYMTAB`:
    let mut seg_cmd_off: Option<usize> = None;
    let mut symtab_info: Option<(usize, usize, usize, usize)> = None;
    let mut cmd_cursor = 32usize;
    for _ in 0..ncmds {
        if cmd_cursor + 8 > bytes.len() {
            return None;
        }
        let cmd = u32::from_le_bytes(bytes[cmd_cursor..cmd_cursor + 4].try_into().ok()?);
        let cmdsize =
            u32::from_le_bytes(bytes[cmd_cursor + 4..cmd_cursor + 8].try_into().ok()?) as usize;
        if cmdsize < 8 || cmd_cursor + cmdsize > bytes.len() {
            return None;
        }
        match cmd {
            LC_SEGMENT_64 if seg_cmd_off.is_none() => {
                seg_cmd_off = Some(cmd_cursor);
            }
            LC_BUILD_VERSION if cmdsize >= 16 => {
                let platform =
                    u32::from_le_bytes(bytes[cmd_cursor + 8..cmd_cursor + 12].try_into().ok()?);
                if platform == PLATFORM_IOS {
                    target.os = Os::Ios;
                }
            }
            LC_SYMTAB if cmdsize >= 24 => {
                let symoff =
                    u32::from_le_bytes(bytes[cmd_cursor + 8..cmd_cursor + 12].try_into().ok()?)
                        as usize;
                let nsyms =
                    u32::from_le_bytes(bytes[cmd_cursor + 12..cmd_cursor + 16].try_into().ok()?)
                        as usize;
                let stroff =
                    u32::from_le_bytes(bytes[cmd_cursor + 16..cmd_cursor + 20].try_into().ok()?)
                        as usize;
                let strsize =
                    u32::from_le_bytes(bytes[cmd_cursor + 20..cmd_cursor + 24].try_into().ok()?)
                        as usize;
                symtab_info = Some((symoff, nsyms, stroff, strsize));
            }
            _ => {}
        }
        cmd_cursor += cmdsize;
    }

    let mut art = Artifact::new("macho_object", target);
    let seg_off = seg_cmd_off?;
    if seg_off + 72 > bytes.len() {
        return None;
    }
    let nsects = u32::from_le_bytes(bytes[seg_off + 64..seg_off + 68].try_into().ok()?) as usize;
    let sects_start = seg_off + 72;
    if sects_start.checked_add(nsects.checked_mul(80)?)? > bytes.len() {
        return None;
    }

    let mut sec_map: Vec<Option<MappedMachoSec>> = vec![None; nsects];
    let mut sec_addrs: Vec<u64> = vec![0; nsects];
    let mut sec_sizes: Vec<u64> = vec![0; nsects];
    let mut sec_relocs: Vec<(usize, usize)> = vec![(0, 0); nsects];
    let mut sec_file_offs: Vec<usize> = vec![0; nsects];
    let mut has_tvars = false;

    fn trim_fixed16(slice: &[u8]) -> Option<&str> {
        let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
        core::str::from_utf8(&slice[..end]).ok()
    }

    for i in 0..nsects {
        let sh = &bytes[sects_start + i * 80..sects_start + (i + 1) * 80];
        let sectname = trim_fixed16(&sh[0..16])?;
        let segname = trim_fixed16(&sh[16..32])?;
        let addr = u64::from_le_bytes(sh[32..40].try_into().ok()?);
        let size = u64::from_le_bytes(sh[40..48].try_into().ok()?);
        let offset = u32::from_le_bytes(sh[48..52].try_into().ok()?) as usize;
        let align_log2 = u32::from_le_bytes(sh[52..56].try_into().ok()?);
        let reloff = u32::from_le_bytes(sh[56..60].try_into().ok()?) as usize;
        let nreloc = u32::from_le_bytes(sh[60..64].try_into().ok()?) as usize;
        let flags = u32::from_le_bytes(sh[64..68].try_into().ok()?);

        sec_addrs[i] = addr;
        sec_sizes[i] = size;
        sec_relocs[i] = (reloff, nreloc);
        sec_file_offs[i] = offset;

        let sec_type = flags & 0xFF;
        if sec_type == S_ZEROFILL || (segname == "__DATA" && sectname == "__bss") {
            art.bss_size = size;
            sec_map[i] = Some(MappedMachoSec::Std(SectionId::Bss));
            continue;
        }
        if sec_type == S_THREAD_LOCAL_ZEROFILL
            || (segname == "__DATA" && sectname == "__thread_bss")
        {
            art.tbss_size = size;
            sec_map[i] = Some(MappedMachoSec::Std(SectionId::Tbss));
            continue;
        }

        let data = if size > 0 {
            bytes.get(offset..offset.checked_add(size as usize)?)?
        } else {
            &[]
        };

        match (segname, sectname) {
            ("__TEXT", "__text") => {
                art.text = data.to_vec();
                sec_map[i] = Some(MappedMachoSec::Std(SectionId::Text));
            }
            ("__TEXT", "__const") => {
                art.rodata = data.to_vec();
                sec_map[i] = Some(MappedMachoSec::Std(SectionId::Rodata));
            }
            ("__DATA", "__data") => {
                art.data = data.to_vec();
                sec_map[i] = Some(MappedMachoSec::Std(SectionId::Data));
            }
            ("__DATA", "__thread_data") => {
                art.tdata = data.to_vec();
                sec_map[i] = Some(MappedMachoSec::Std(SectionId::Tdata));
            }
            ("__DATA", "__thread_vars") => {
                has_tvars = true;
                sec_map[i] = Some(MappedMachoSec::Tvars);
            }
            ("__TEXT", "__eh_frame") => {
                let text_addr = (0..i)
                    .find(|&j| matches!(sec_map[j], Some(MappedMachoSec::Std(SectionId::Text))))
                    .map_or(0, |j| sec_addrs[j]);
                art.eh_frame = super::object::unplace_eh_frame(data, text_addr, addr);
                sec_map[i] = Some(MappedMachoSec::Debug);
            }
            ("__DWARF", "__debug_line") => {
                art.debug_line = data.to_vec();
                sec_map[i] = Some(MappedMachoSec::Debug);
            }
            ("__DWARF", "__debug_info") => {
                art.debug_info = data.to_vec();
                sec_map[i] = Some(MappedMachoSec::Debug);
            }
            ("__DWARF", "__debug_abbrev") => {
                art.debug_abbrev = data.to_vec();
                sec_map[i] = Some(MappedMachoSec::Debug);
            }
            _ => {
                let cidx = art.custom_sections.len() as u16;
                let cname = if sectname.starts_with('.') {
                    String::from(sectname)
                } else {
                    format!("{segname},{sectname}")
                };
                let is_exec =
                    (flags & (S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS)) != 0;
                let is_writable = segname == "__DATA" && !is_exec;
                art.custom_sections.push(CustomSection {
                    name: cname,
                    is_exec,
                    is_writable,
                    no_dead_strip: (flags & S_ATTR_NO_DEAD_STRIP) != 0,
                    align: 1u32 << align_log2.min(16),
                    bytes: data.to_vec(),
                });
                sec_map[i] = Some(MappedMachoSec::Custom(cidx));
            }
        }
    }

    // Parse `LC_SYMTAB`:
    let mut nlist_to_art_sym: Vec<Option<Sym>> = Vec::new();
    if let Some((symoff, nsyms, stroff, strsize)) = symtab_info {
        let strtab = bytes.get(stroff..stroff.checked_add(strsize)?)?;
        let read_cstr = |off: usize| -> Option<&str> {
            let rest = strtab.get(off..)?;
            let nul = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
            core::str::from_utf8(&rest[..nul]).ok()
        };

        // Pass 1: collect synthesized `<name>$tlv$init` backing offsets for Darwin TLS vars:
        let mut tlv_inits: Vec<(&str, SectionId, u32)> = Vec::new();
        for s_idx in 0..nsyms {
            let entry = symoff.checked_add(s_idx.checked_mul(16)?)?;
            let nl = bytes.get(entry..entry + 16)?;
            let strx = u32::from_le_bytes(nl[0..4].try_into().ok()?) as usize;
            let n_type = nl[4];
            let n_sect = nl[5] as usize;
            let n_value = u64::from_le_bytes(nl[8..16].try_into().ok()?);
            if (n_type & 0x0E) == N_SECT && n_sect >= 1 && n_sect <= nsects {
                let raw_name = read_cstr(strx)?;
                let stripped = raw_name.strip_prefix('_').unwrap_or(raw_name);
                if let Some(base_name) = stripped.strip_suffix("$tlv$init") {
                    if let Some(MappedMachoSec::Std(sec_id)) = sec_map[n_sect - 1] {
                        let off = n_value.saturating_sub(sec_addrs[n_sect - 1]) as u32;
                        tlv_inits.push((base_name, sec_id, off));
                    }
                }
            }
        }

        // Pass 2: build `art.symbols`:
        nlist_to_art_sym.resize(nsyms, None);
        for s_idx in 0..nsyms {
            let entry = symoff + s_idx * 16;
            let nl = &bytes[entry..entry + 16];
            let strx = u32::from_le_bytes(nl[0..4].try_into().ok()?) as usize;
            let n_type = nl[4];
            let n_sect = nl[5] as usize;
            let n_desc = u16::from_le_bytes([nl[6], nl[7]]);
            let n_value = u64::from_le_bytes(nl[8..16].try_into().ok()?);

            let raw_name = read_cstr(strx)?;
            if raw_name.is_empty() {
                continue;
            }
            let name = raw_name.strip_prefix('_').unwrap_or(raw_name);
            if name.ends_with("$tlv$init") || (has_tvars && name == "_tlv_bootstrap") {
                continue;
            }

            let visibility = if (n_type & N_PEXT) != 0 {
                Visibility::Hidden
            } else {
                Visibility::Default
            };
            let used = (n_desc & N_NO_DEAD_STRIP) != 0;

            if (n_type & 0x0E) == N_UNDF {
                let sym_id = Sym(art.symbols.len() as u32);
                art.symbols.push(SymbolRecord {
                    name: String::from(name),
                    kind: SymbolKind::Extern,
                    linkage: Linkage::Extern,
                    visibility,
                    section: None,
                    offset: 0,
                    size: 0,
                    align: 1,
                    custom_section: None,
                    used: false,
                });
                nlist_to_art_sym[s_idx] = Some(sym_id);
            } else if (n_type & 0x0E) == N_SECT && n_sect >= 1 && n_sect <= nsects {
                let linkage = if (n_type & N_EXT) == 0 {
                    Linkage::Local
                } else if (n_desc & N_WEAK_DEF) != 0 {
                    Linkage::Weak
                } else {
                    Linkage::Export
                };

                let Some(mapped) = sec_map[n_sect - 1] else {
                    continue;
                };
                match mapped {
                    MappedMachoSec::Tvars => {
                        let (tls_sec, tls_off) = tlv_inits
                            .iter()
                            .find(|&&(b, _, _)| b == name)
                            .map(|&(_, s, o)| (s, o))
                            .unwrap_or((SectionId::Tdata, 0));
                        let sym_id = Sym(art.symbols.len() as u32);
                        art.symbols.push(SymbolRecord {
                            name: String::from(name),
                            kind: SymbolKind::Tls,
                            linkage,
                            visibility,
                            section: Some(tls_sec),
                            offset: tls_off,
                            size: 8,
                            align: 8,
                            custom_section: None,
                            used,
                        });
                        nlist_to_art_sym[s_idx] = Some(sym_id);
                    }
                    MappedMachoSec::Std(sec_id) => {
                        let offset = n_value.saturating_sub(sec_addrs[n_sect - 1]) as u32;
                        let kind = if sec_id == SectionId::Text {
                            SymbolKind::Function
                        } else if matches!(sec_id, SectionId::Tdata | SectionId::Tbss) {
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
                            visibility,
                            section: Some(sec_id),
                            offset,
                            size: 0,
                            align,
                            custom_section: None,
                            used,
                        });
                        nlist_to_art_sym[s_idx] = Some(sym_id);
                    }
                    MappedMachoSec::Custom(cidx) => {
                        let offset = n_value.saturating_sub(sec_addrs[n_sect - 1]) as u32;
                        let cs = &art.custom_sections[cidx as usize];
                        let (sec_id, kind) = if cs.is_exec {
                            (SectionId::Text, SymbolKind::Function)
                        } else if cs.is_writable {
                            (SectionId::Data, SymbolKind::Data)
                        } else {
                            (SectionId::Rodata, SymbolKind::Data)
                        };
                        let sym_id = Sym(art.symbols.len() as u32);
                        art.symbols.push(SymbolRecord {
                            name: String::from(name),
                            kind,
                            linkage,
                            visibility,
                            section: Some(sec_id),
                            offset,
                            size: 0,
                            align: cs.align,
                            custom_section: Some(cidx),
                            used,
                        });
                        nlist_to_art_sym[s_idx] = Some(sym_id);
                    }
                    MappedMachoSec::Debug => {}
                }
            }
        }
    }

    // Infer symbol sizes from section boundaries / adjacent symbols:
    let num_art_syms = art.symbols.len();
    for i in 0..num_art_syms {
        if art.symbols[i].kind == SymbolKind::Extern || art.symbols[i].size > 0 {
            continue;
        }
        let sec = art.symbols[i].section;
        let csec = art.symbols[i].custom_section;
        let start = art.symbols[i].offset;
        let sec_end: u32 = if let Some(ci) = csec {
            art.custom_sections[ci as usize].bytes.len() as u32
        } else {
            match sec {
                Some(SectionId::Text) => art.text.len() as u32,
                Some(SectionId::Rodata) => art.rodata.len() as u32,
                Some(SectionId::Data) => art.data.len() as u32,
                Some(SectionId::Bss) => art.bss_size as u32,
                Some(SectionId::Tdata) => art.tdata.len() as u32,
                Some(SectionId::Tbss) => art.tbss_size as u32,
                None => start,
            }
        };
        let mut end = sec_end;
        for j in 0..num_art_syms {
            if i != j
                && art.symbols[j].kind != SymbolKind::Extern
                && art.symbols[j].section == sec
                && art.symbols[j].custom_section == csec
                && art.symbols[j].offset > start
                && art.symbols[j].offset < end
            {
                end = art.symbols[j].offset;
            }
        }
        art.symbols[i].size = end.saturating_sub(start);
    }

    // Parse 8-byte `relocation_info` records per section:
    for i in 0..nsects {
        let Some(target_sec) = sec_map[i] else {
            continue;
        };
        if matches!(target_sec, MappedMachoSec::Tvars | MappedMachoSec::Debug) {
            continue;
        }
        let (reloff, nreloc) = sec_relocs[i];
        if nreloc == 0 {
            continue;
        }
        let sec_file_off = sec_file_offs[i];
        for ri in 0..nreloc {
            let roff = reloff.checked_add(ri.checked_mul(8)?)?;
            let rec = bytes.get(roff..roff + 8)?;
            let r_addr = i32::from_le_bytes(rec[0..4].try_into().ok()?) as u32;
            let packed = u32::from_le_bytes(rec[4..8].try_into().ok()?);
            let sym_num = (packed & 0x00FF_FFFF) as usize;
            let r_pcrel = ((packed >> 24) & 1) != 0;
            let r_len = ((packed >> 25) & 3) as u8;
            let r_extern = ((packed >> 27) & 1) != 0;
            let r_type = ((packed >> 28) & 0xF) as u8;
            if !r_extern {
                continue;
            }
            let sym = nlist_to_art_sym.get(sym_num).copied().flatten()?;

            // Check instruction opcode at `sec_file_off + r_addr` for AArch64 `PAGEOFF12` (LDR vs ADD):
            let insn_off = sec_file_off.saturating_add(r_addr as usize);
            let is_ldr_insn = bytes
                .get(insn_off..insn_off + 4)
                .and_then(|b| b.try_into().ok())
                .map(|b: [u8; 4]| (u32::from_le_bytes(b) & 0x3B00_0000) == 0x3900_0000)
                .unwrap_or(false);

            let kind = reloc_kind_from_macho_info(target.arch, r_type, r_pcrel, r_len, is_ldr_insn)?;

            match target_sec {
                MappedMachoSec::Std(sec_id) => {
                    art.add_reloc(Reloc {
                        section: sec_id,
                        offset: r_addr,
                        sym,
                        kind,
                        addend: 0,
                    });
                }
                MappedMachoSec::Custom(cidx) => {
                    art.add_custom_reloc(
                        cidx,
                        Reloc {
                            section: SectionId::Data,
                            offset: r_addr,
                            sym,
                            kind,
                            addend: 0,
                        },
                    );
                }
                _ => {}
            }
        }
    }

    Some(art)
}

