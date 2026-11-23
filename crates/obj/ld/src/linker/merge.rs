//! Multi-artifact merging (`merge_artifacts`) and lazy static archive resolution (`link_with_archives`).

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use obsidian_ar::read_archive;
use obsidian_dwarf::{
    emit_codeview_sections, emit_debug_info_and_abbrev, emit_debug_info_and_abbrev_v5,
    emit_debug_line, emit_debug_line_v5, emit_eh_frame, emit_win64_unwind,
};
use obsidian_ir::{Arch, Linkage, Sym};
use obsidian_obj::{
    Artifact, CustomSection, DebugFunctionInfo, DebugVarInfo, FunctionUnwindInfo, LineRecord,
    Reloc, SectionId, SymbolKind, SymbolRecord,
};

use super::{align_vec, read_relocatable_object, LinkError};

/// - When `whole_archive == true` (`--whole-archive` / `-force_load`), every object member in
///   that archive is parsed and included unconditionally.
/// - When `whole_archive == false`, lazy demand-driven extraction iteratively pulls in only
///   archive members that define a currently unresolved `Extern` symbol until a fixed point is reached.
pub fn link_with_archives(
    objects: &[Artifact],
    archives: &[(&[u8], bool)],
    require_all_resolved: bool,
) -> Result<Artifact, LinkError> {
    let mut selected: Vec<Artifact> = objects.to_vec();
    // `(exported_sym_names, member_artifact, extracted)`
    let mut lazy_members: Vec<(Vec<String>, Artifact, bool)> = Vec::new();

    for &(ar_bytes, whole_archive) in archives {
        let Some((_, members)) = read_archive(ar_bytes) else {
            return Err(LinkError::EmptyArtifacts);
        };
        for m in members {
            let Some(art) = read_relocatable_object(&m.bytes) else {
                continue;
            };
            if whole_archive {
                selected.push(art);
            } else {
                let mut exports = m.exported_symbols;
                for s in &art.symbols {
                    if s.kind != SymbolKind::Extern
                        && matches!(s.linkage, Linkage::Export | Linkage::Weak)
                        && !exports.iter().any(|e| e == &s.name)
                    {
                        exports.push(s.name.clone());
                    }
                }
                lazy_members.push((exports, art, false));
            }
        }
    }

    // Demand-driven fixpoint loop over `lazy_members`:
    loop {
        let mut any_pulled = false;

        // Collect currently unresolved external symbol names across `selected`:
        let mut unresolved: Vec<String> = Vec::new();
        for art in &selected {
            for sym in &art.symbols {
                if sym.kind == SymbolKind::Extern {
                    let is_defined = selected.iter().any(|a| {
                        a.symbols.iter().any(|s| {
                            s.kind != SymbolKind::Extern
                                && matches!(s.linkage, Linkage::Export | Linkage::Weak)
                                && s.name == sym.name
                        })
                    });
                    if !is_defined && !unresolved.iter().any(|u| u == &sym.name) {
                        unresolved.push(sym.name.clone());
                    }
                }
            }
        }

        if unresolved.is_empty() {
            break;
        }

        for (exports, member_art, extracted) in &mut lazy_members {
            if *extracted {
                continue;
            }
            let defines_needed = exports.iter().any(|exp| {
                let stripped = exp.strip_prefix('_').unwrap_or(exp.as_str());
                unresolved
                    .iter()
                    .any(|u| u.as_str() == exp.as_str() || u.as_str() == stripped)
            });
            if defines_needed {
                *extracted = true;
                selected.push(member_art.clone());
                any_pulled = true;
                break; // Recompute defined/unresolved sets immediately after pulling a member
            }
        }

        if !any_pulled {
            break;
        }
    }

    merge_artifacts(&selected, require_all_resolved)
}

/// Merges multiple [`Artifact`]s into a single combined [`Artifact`], resolving
/// cross-module symbol references (`Extern` imports in one artifact matched against
/// `Export` definitions in another).
///
/// - If `require_all_resolved` is `true`, returns [`LinkError::UndefinedSymbol`] if any
///   imported symbol remains undefined after merging.
/// - If `require_all_resolved` is `false` (partial linking, equivalent to `ld -r`),
///   unresolved imports are preserved in the merged symbol table.
pub fn merge_artifacts(
    artifacts: &[Artifact],
    require_all_resolved: bool,
) -> Result<Artifact, LinkError> {
    let Some(first) = artifacts.first() else {
        return Err(LinkError::EmptyArtifacts);
    };

    let target = first.target;
    for art in &artifacts[1..] {
        if art.target.arch != target.arch || art.target.endian != target.endian {
            return Err(LinkError::TargetMismatch);
        }
    }

    let mut merged = Artifact::new(&first.name, target);
    let pad_byte = if target.arch == Arch::X86_64 || target.arch == Arch::X86_32 {
        0x90
    } else {
        0x00
    };

    // Per-artifact base offsets for each standard section `[Text, Rodata, Data, Bss, Tdata, Tbss]`:
    let mut sec_bases: Vec<[u32; 6]> = Vec::with_capacity(artifacts.len());
    // Per-artifact mapping `custom_sec_bases[art_idx][old_csec_idx] -> (new_csec_idx, byte_base)`:
    let mut custom_sec_bases: Vec<Vec<(u16, u32)>> = Vec::with_capacity(artifacts.len());
    // Per-artifact 1-based source file ID remap `file_id_remap[art_idx][old_file_id - 1] -> new_file_id`:
    let mut file_id_remap: Vec<Vec<u16>> = Vec::with_capacity(artifacts.len());

    for art in artifacts {
        align_vec(&mut merged.text, 16, pad_byte);
        let text_base = merged.text.len() as u32;
        merged.text.extend_from_slice(&art.text);

        align_vec(&mut merged.rodata, 8, 0);
        let rodata_base = merged.rodata.len() as u32;
        merged.rodata.extend_from_slice(&art.rodata);

        align_vec(&mut merged.data, 8, 0);
        let data_base = merged.data.len() as u32;
        merged.data.extend_from_slice(&art.data);

        merged.bss_size = (merged.bss_size + 7) & !7;
        let bss_base = merged.bss_size as u32;
        merged.bss_size += art.bss_size;

        align_vec(&mut merged.tdata, 8, 0);
        let tdata_base = merged.tdata.len() as u32;
        merged.tdata.extend_from_slice(&art.tdata);

        merged.tbss_size = (merged.tbss_size + 7) & !7;
        let tbss_base = merged.tbss_size as u32;
        merged.tbss_size += art.tbss_size;

        sec_bases.push([
            text_base,
            rodata_base,
            data_base,
            bss_base,
            tdata_base,
            tbss_base,
        ]);

        // Merge custom sections by section name:
        let mut csec_map = Vec::with_capacity(art.custom_sections.len());
        for cs in &art.custom_sections {
            let align = cs.align.max(1);
            let cs_pad = if cs.is_exec { pad_byte } else { 0 };
            if let Some(existing_idx) = merged
                .custom_sections
                .iter()
                .position(|s| s.name == cs.name)
            {
                let dst = &mut merged.custom_sections[existing_idx];
                align_vec(&mut dst.bytes, align as usize, cs_pad);
                let cs_base = dst.bytes.len() as u32;
                dst.bytes.extend_from_slice(&cs.bytes);
                dst.is_exec |= cs.is_exec;
                dst.is_writable |= cs.is_writable;
                dst.no_dead_strip |= cs.no_dead_strip;
                dst.align = dst.align.max(align);
                csec_map.push((existing_idx as u16, cs_base));
            } else {
                let new_ci = merged.custom_sections.len() as u16;
                merged.custom_sections.push(CustomSection {
                    name: cs.name.clone(),
                    is_exec: cs.is_exec,
                    is_writable: cs.is_writable,
                    no_dead_strip: cs.no_dead_strip,
                    align,
                    bytes: cs.bytes.clone(),
                });
                csec_map.push((new_ci, 0));
            }
        }
        custom_sec_bases.push(csec_map);

        // Deduplicate source file paths and build 1-based `file_id` remap table:
        let mut fmap = Vec::with_capacity(art.source_files.len());
        for path in &art.source_files {
            if let Some(pos) = merged.source_files.iter().position(|p| p == path) {
                fmap.push((pos + 1) as u16);
            } else {
                merged.source_files.push(path.clone());
                fmap.push(merged.source_files.len() as u16);
            }
        }
        file_id_remap.push(fmap);
    }

    // Pre-scan defined global symbols (`Linkage::Export` and `Linkage::Weak`) to resolve
    // COMDAT / weak deduplication and strong-overrides-weak rules:
    // `(name, winning_art_idx, winning_sym_idx, is_strong_export)`
    let mut global_winners: Vec<(&str, usize, usize, bool)> = Vec::new();
    for (art_idx, art) in artifacts.iter().enumerate() {
        for (sym_idx, sym) in art.symbols.iter().enumerate() {
            if sym.kind == SymbolKind::Extern {
                continue;
            }
            match sym.linkage {
                Linkage::Export => {
                    if let Some(entry) = global_winners
                        .iter_mut()
                        .find(|(n, _, _, _)| *n == sym.name.as_str())
                    {
                        if entry.3 {
                            return Err(LinkError::DuplicateSymbol(sym.name.clone()));
                        }
                        // Strong `Export` definition overrides earlier `Weak` definition:
                        *entry = (sym.name.as_str(), art_idx, sym_idx, true);
                    } else {
                        global_winners.push((sym.name.as_str(), art_idx, sym_idx, true));
                    }
                }
                Linkage::Weak => {
                    if !global_winners
                        .iter()
                        .any(|(n, _, _, _)| *n == sym.name.as_str())
                    {
                        global_winners.push((sym.name.as_str(), art_idx, sym_idx, false));
                    }
                }
                Linkage::Local | Linkage::Extern => {}
            }
        }
    }

    // Pass 1: Collect all defined symbols (`kind != SymbolKind::Extern`) across all artifacts,
    // deduplicating non-winning `Linkage::Weak` definitions to the winning symbol:
    let mut sym_remap: Vec<Vec<Sym>> = artifacts
        .iter()
        .map(|art| vec![Sym(u32::MAX); art.symbols.len()])
        .collect();
    let mut sym_is_winner: Vec<Vec<bool>> = artifacts
        .iter()
        .map(|art| vec![true; art.symbols.len()])
        .collect();

    // Pass 1a: Emit all `Linkage::Local` and winning `Export`/`Weak` symbols into `merged.symbols`:
    for (art_idx, art) in artifacts.iter().enumerate() {
        let bases = sec_bases[art_idx];
        let csec_map = &custom_sec_bases[art_idx];

        for (sym_idx, sym) in art.symbols.iter().enumerate() {
            if sym.kind == SymbolKind::Extern {
                continue;
            }
            if matches!(sym.linkage, Linkage::Export | Linkage::Weak) {
                let is_win = global_winners
                    .iter()
                    .any(|&(n, a_i, s_i, _)| a_i == art_idx && s_i == sym_idx && n == sym.name.as_str());
                if !is_win {
                    sym_is_winner[art_idx][sym_idx] = false;
                    continue;
                }
            }

            let (rebased_offset, mapped_csec) = if let Some(old_ci) = sym.custom_section {
                let (new_ci, cs_base) = csec_map[old_ci as usize];
                (sym.offset + cs_base, Some(new_ci))
            } else {
                let sec_base = sym.section.map(|s| bases[s as usize]).unwrap_or(0);
                (sym.offset + sec_base, None)
            };

            let new_sym = Sym(merged.symbols.len() as u32);
            merged.symbols.push(SymbolRecord {
                name: sym.name.clone(),
                kind: sym.kind,
                linkage: sym.linkage,
                visibility: sym.visibility,
                section: sym.section,
                offset: rebased_offset,
                size: sym.size,
                align: sym.align,
                custom_section: mapped_csec,
                used: sym.used,
            });
            sym_remap[art_idx][sym_idx] = new_sym;
        }
    }

    // Pass 1b: Point any non-winning `Linkage::Weak` symbol to its winning `merged.symbols` entry:
    for (art_idx, art) in artifacts.iter().enumerate() {
        for (sym_idx, sym) in art.symbols.iter().enumerate() {
            if sym.kind != SymbolKind::Extern && !sym_is_winner[art_idx][sym_idx] {
                if let Some(&(_, win_art, win_sym_idx, _)) = global_winners
                    .iter()
                    .find(|&&(n, _, _, _)| n == sym.name.as_str())
                {
                    let win_merged_sym = sym_remap[win_art][win_sym_idx];
                    sym_remap[art_idx][sym_idx] = win_merged_sym;
                    if sym.used {
                        merged.symbols[win_merged_sym.index()].used = true;
                    }
                    if (sym.visibility as u8) > (merged.symbols[win_merged_sym.index()].visibility as u8)
                        || sym.visibility == obsidian_ir::Visibility::Hidden
                    {
                        merged.symbols[win_merged_sym.index()].visibility = sym.visibility;
                    }
                }
            }
        }
    }

    // Pass 2: Resolve `SymbolKind::Extern` imports against `Export` or `Weak` symbols in `merged.symbols`:
    for (art_idx, art) in artifacts.iter().enumerate() {
        for (sym_idx, sym) in art.symbols.iter().enumerate() {
            if sym.kind != SymbolKind::Extern {
                continue;
            }
            if let Some(found_idx) = merged.symbols.iter().position(|s| {
                s.kind != SymbolKind::Extern
                    && matches!(s.linkage, Linkage::Export | Linkage::Weak)
                    && s.name == sym.name
            }) {
                sym_remap[art_idx][sym_idx] = Sym(found_idx as u32);
            } else if require_all_resolved {
                return Err(LinkError::UndefinedSymbol(sym.name.clone()));
            } else {
                // Deduplicate unresolved `Extern` symbols in partial linking (`ld -r`):
                if let Some(ext_idx) = merged
                    .symbols
                    .iter()
                    .position(|s| s.kind == SymbolKind::Extern && s.name == sym.name)
                {
                    sym_remap[art_idx][sym_idx] = Sym(ext_idx as u32);
                } else {
                    let new_sym = merged.declare_import(&sym.name);
                    sym_remap[art_idx][sym_idx] = new_sym;
                }
            }
        }
    }

    // Pass 3: Merge and rebase all standard relocations, custom-section relocations,
    // source line records, debug function records, and frame unwind records:
    for (art_idx, art) in artifacts.iter().enumerate() {
        let bases = sec_bases[art_idx];
        let text_base = bases[SectionId::Text as usize];
        let csec_map = &custom_sec_bases[art_idx];
        let fmap = &file_id_remap[art_idx];
        let map_fid = |fid: u16| -> u16 {
            if fid == 0 {
                0
            } else {
                fmap.get((fid as usize) - 1).copied().unwrap_or(0)
            }
        };

        for rel in &art.relocs {
            let rebased_off = rel.offset + bases[rel.section as usize];
            let mapped_sym = sym_remap[art_idx][rel.sym.index()];
            merged.add_reloc(Reloc {
                section: rel.section,
                offset: rebased_off,
                sym: mapped_sym,
                kind: rel.kind,
                addend: rel.addend,
            });
        }

        for &(old_ci, ref rel) in &art.custom_relocs {
            let (new_ci, cs_base) = csec_map[old_ci as usize];
            let mapped_sym = sym_remap[art_idx][rel.sym.index()];
            merged.add_custom_reloc(
                new_ci,
                Reloc {
                    section: rel.section,
                    offset: rel.offset + cs_base,
                    sym: mapped_sym,
                    kind: rel.kind,
                    addend: rel.addend,
                },
            );
        }

        for lr in &art.line_records {
            merged.line_records.push(LineRecord {
                code_offset: lr.code_offset + text_base,
                file_id: map_fid(lr.file_id),
                line: lr.line,
                col: lr.col,
            });
        }

        for df in &art.debug_functions {
            if df.is_external {
                let discarded_weak = art
                    .symbols
                    .iter()
                    .enumerate()
                    .any(|(s_i, s)| s.name == df.name && !sym_is_winner[art_idx][s_i]);
                if discarded_weak {
                    continue;
                }
            }
            let vars = df
                .vars
                .iter()
                .map(|v| DebugVarInfo {
                    name: v.name.clone(),
                    ty: v.ty,
                    is_param: v.is_param,
                    decl_file: map_fid(v.decl_file),
                    decl_line: v.decl_line,
                    location: v.location,
                })
                .collect();
            merged.debug_functions.push(DebugFunctionInfo {
                name: df.name.clone(),
                is_external: df.is_external,
                code_offset: df.code_offset + text_base,
                code_size: df.code_size,
                decl_file: map_fid(df.decl_file),
                decl_line: df.decl_line,
                ret_type: df.ret_type,
                vars,
            });
        }

        for uw in &art.unwind_records {
            if !sym_is_winner[art_idx][uw.func_sym.index()] {
                continue;
            }
            merged.unwind_records.push(FunctionUnwindInfo {
                func_sym: sym_remap[art_idx][uw.func_sym.index()],
                code_offset: uw.code_offset + text_base,
                code_size: uw.code_size,
                prologue_size: uw.prologue_size,
                stack_alloc: uw.stack_alloc,
                uses_fp: uw.uses_fp,
                saved_regs: uw.saved_regs.clone(),
                call_sites: uw.call_sites.clone(),
            });
        }
    }

    // Regenerate combined DWARF / CodeView / Unwind section bytes when present on any input artifact:
    let has_debug_line = artifacts.iter().any(|a| !a.debug_line.is_empty());
    let has_debug_info = artifacts.iter().any(|a| !a.debug_info.is_empty());
    let has_eh_frame = artifacts.iter().any(|a| !a.eh_frame.is_empty());
    let has_win_unwind = artifacts
        .iter()
        .any(|a| !a.pdata.is_empty() || !a.xdata.is_empty());
    let has_codeview = artifacts
        .iter()
        .any(|a| !a.debug_s.is_empty() || !a.debug_t.is_empty());

    if has_debug_line && !merged.line_records.is_empty() {
        let is_v5 = artifacts.iter().any(|a| {
            a.debug_line.len() >= 6 && u16::from_le_bytes([a.debug_line[4], a.debug_line[5]]) == 5
        });
        merged.debug_line = if is_v5 {
            emit_debug_line_v5(&merged)
        } else {
            emit_debug_line(&merged)
        };
    }
    if has_debug_info
        && (!merged.debug_functions.is_empty()
            || !merged.line_records.is_empty()
            || !merged.source_files.is_empty())
    {
        let is_v5 = artifacts.iter().any(|a| {
            a.debug_info.len() >= 6 && u16::from_le_bytes([a.debug_info[4], a.debug_info[5]]) == 5
        });
        let (info, abbrev) = if is_v5 {
            emit_debug_info_and_abbrev_v5(&merged)
        } else {
            emit_debug_info_and_abbrev(&merged)
        };
        merged.debug_info = info;
        merged.debug_abbrev = abbrev;
    }
    if has_eh_frame && !merged.unwind_records.is_empty() {
        merged.eh_frame = emit_eh_frame(&merged);
    }
    if has_win_unwind && !merged.unwind_records.is_empty() {
        let (pdata, xdata) = emit_win64_unwind(&merged);
        merged.pdata = pdata;
        merged.xdata = xdata;
    }
    if has_codeview && (!merged.debug_functions.is_empty() || !merged.line_records.is_empty()) {
        let (debug_s, debug_t) = emit_codeview_sections(&merged);
        merged.debug_s = debug_s;
        merged.debug_t = debug_t;
    }

    Ok(merged)
}
