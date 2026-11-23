//! Symbol stripping (`strip_artifact`) and reachability garbage collection (`gc_unused_symbols`).

use alloc::vec;
use alloc::vec::Vec;
use obsidian_ir::{Arch, Linkage, Sym};
use obsidian_obj::{Artifact, Reloc, SectionId, SymbolKind};

use super::align_vec;


/// Symbol and debug-section stripping mode for [`strip_artifact`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StripMode {
    /// Keep all debug sections and symbol table entries.
    None,
    /// Strip DWARF and CodeView debug sections (`.debug_line`, `.debug_info`, `.debug_abbrev`,
    /// `.debug$S`, `.debug$T`) and source-level debug records (`source_files`, `line_records`,
    /// `debug_functions`), while preserving unwind tables and the symbol table.
    Debuginfo,
    /// Strip all debug sections AND remove unreferenced local symbols from the symbol table.
    Symbols,
}

/// Applies `mode` to `art`, removing debug sections (`StripMode::Debuginfo`) and unreferenced
/// local symbol table entries (`StripMode::Symbols`).
pub fn strip_artifact(art: &mut Artifact, mode: StripMode) {
    if mode == StripMode::None {
        return;
    }
    art.debug_line.clear();
    art.debug_info.clear();
    art.debug_abbrev.clear();
    art.debug_s.clear();
    art.debug_t.clear();
    art.source_files.clear();
    art.line_records.clear();
    art.debug_functions.clear();

    if mode == StripMode::Symbols {
        let mut referenced = vec![false; art.symbols.len()];
        for rel in &art.relocs {
            if let Some(flag) = referenced.get_mut(rel.sym.index()) {
                *flag = true;
            }
        }
        for &(_, ref rel) in &art.custom_relocs {
            if let Some(flag) = referenced.get_mut(rel.sym.index()) {
                *flag = true;
            }
        }
        for uw in &art.unwind_records {
            if let Some(flag) = referenced.get_mut(uw.func_sym.index()) {
                *flag = true;
            }
        }

        let mut remap: Vec<Option<Sym>> = vec![None; art.symbols.len()];
        let mut new_symbols = Vec::with_capacity(art.symbols.len());
        for (i, sym) in art.symbols.drain(..).enumerate() {
            let keep = sym.linkage != Linkage::Local || sym.used || referenced[i];
            if keep {
                let new_id = Sym(new_symbols.len() as u32);
                new_symbols.push(sym);
                remap[i] = Some(new_id);
            }
        }
        art.symbols = new_symbols;

        for rel in &mut art.relocs {
            if let Some(new_sym) = remap[rel.sym.index()] {
                rel.sym = new_sym;
            }
        }
        for &mut (_, ref mut rel) in &mut art.custom_relocs {
            if let Some(new_sym) = remap[rel.sym.index()] {
                rel.sym = new_sym;
            }
        }
        for uw in &mut art.unwind_records {
            if let Some(new_sym) = remap[uw.func_sym.index()] {
                uw.func_sym = new_sym;
            }
        }
    }
}

/// Performs dead-symbol and dead-section reachability garbage collection (`--gc-sections` /
/// `-dead_strip`) on `art`, starting from `entry_roots` (e.g., `&["_start"]` or `&["main"]`),
/// any symbol marked `used: true` (`#[used]` / `SHF_GNU_RETAIN` / `N_NO_DEAD_STRIP`), and any
/// symbol or relocation residing in a custom section with `no_dead_strip: true`.
///
/// Unreachable defined symbols, their section bytes, their outgoing relocations, and any
/// unreferenced `Extern` imports are pruned from `art`.
pub fn gc_unused_symbols(art: &mut Artifact, entry_roots: &[&str]) {
    let nsyms = art.symbols.len();
    if nsyms == 0 {
        return;
    }

    let sec_len = |art: &Artifact, sec: Option<SectionId>, csec: Option<u16>| -> u32 {
        if let Some(ci) = csec {
            art.custom_sections
                .get(ci as usize)
                .map(|cs| cs.bytes.len() as u32)
                .unwrap_or(0)
        } else {
            match sec {
                Some(SectionId::Text) => art.text.len() as u32,
                Some(SectionId::Rodata) => art.rodata.len() as u32,
                Some(SectionId::Data) => art.data.len() as u32,
                Some(SectionId::Bss) => art.bss_size as u32,
                Some(SectionId::Tdata) => art.tdata.len() as u32,
                Some(SectionId::Tbss) => art.tbss_size as u32,
                None => 0,
            }
        }
    };

    // 1. Compute byte span `[start, end)` owned by each defined symbol in its section:
    let mut spans: Vec<(u32, u32)> = vec![(0, 0); nsyms];
    for i in 0..nsyms {
        if art.symbols[i].kind == SymbolKind::Extern {
            continue;
        }
        let sec = art.symbols[i].section;
        let csec = art.symbols[i].custom_section;
        let start = art.symbols[i].offset;
        let mut end = sec_len(art, sec, csec);
        for j in 0..nsyms {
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
        spans[i] = (start, end.max(start));
    }

    // 2. Seed worklist with entry roots, `used` symbols, and `no_dead_strip` custom sections:
    let mut reachable = vec![false; nsyms];
    let mut queue: Vec<usize> = Vec::new();
    for (i, sym) in art.symbols.iter().enumerate() {
        if sym.kind == SymbolKind::Extern {
            continue;
        }
        let is_root = entry_roots.iter().any(|&r| r == sym.name.as_str())
            || sym.used
            || sym.custom_section.is_some_and(|ci| {
                art.custom_sections
                    .get(ci as usize)
                    .is_some_and(|cs| cs.no_dead_strip)
            });
        if is_root && !reachable[i] {
            reachable[i] = true;
            queue.push(i);
        }
    }
    for &(ci, ref rel) in &art.custom_relocs {
        if art
            .custom_sections
            .get(ci as usize)
            .is_some_and(|cs| cs.no_dead_strip)
        {
            let target = rel.sym.index();
            if target < nsyms && !reachable[target] {
                reachable[target] = true;
                queue.push(target);
            }
        }
    }

    if queue.is_empty() {
        return;
    }

    // 3. Traverse outgoing relocations inside each reachable symbol's span:
    while let Some(u) = queue.pop() {
        if art.symbols[u].kind == SymbolKind::Extern {
            continue;
        }
        let (start, end) = spans[u];
        if let Some(ci) = art.symbols[u].custom_section {
            for &(cidx, ref rel) in &art.custom_relocs {
                if cidx == ci && rel.offset >= start && rel.offset < end {
                    let target = rel.sym.index();
                    if target < nsyms && !reachable[target] {
                        reachable[target] = true;
                        queue.push(target);
                    }
                }
            }
        } else if let Some(sec) = art.symbols[u].section {
            for rel in &art.relocs {
                if rel.section == sec && rel.offset >= start && rel.offset < end {
                    let target = rel.sym.index();
                    if target < nsyms && !reachable[target] {
                        reachable[target] = true;
                        queue.push(target);
                    }
                }
            }
        }
    }

    // 4. Compact standard sections that had dead symbols and record `(old_start, old_end, new_start)` ranges:
    let pad_byte = if matches!(art.target.arch, Arch::X86_64 | Arch::X86_32) {
        0x90
    } else {
        0x00
    };
    let mut std_range_maps: [Vec<(u32, u32, u32)>; 6] = [
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    ];

    for sec_id in [
        SectionId::Text,
        SectionId::Rodata,
        SectionId::Data,
        SectionId::Bss,
        SectionId::Tdata,
        SectionId::Tbss,
    ] {
        let mut sec_syms: Vec<usize> = (0..nsyms)
            .filter(|&i| {
                art.symbols[i].kind != SymbolKind::Extern
                    && art.symbols[i].custom_section.is_none()
                    && art.symbols[i].section == Some(sec_id)
            })
            .collect();
        sec_syms.sort_by_key(|&i| art.symbols[i].offset);

        let any_dead = sec_syms.iter().any(|&i| !reachable[i]);
        if !any_dead {
            for &i in &sec_syms {
                let (s, e) = spans[i];
                std_range_maps[sec_id as usize].push((s, e, s));
            }
            continue;
        }

        match sec_id {
            SectionId::Bss | SectionId::Tbss => {
                let mut new_size: u64 = 0;
                for &i in &sec_syms {
                    if !reachable[i] {
                        continue;
                    }
                    let align = (art.symbols[i].align as u64).max(1);
                    new_size = (new_size + align - 1) & !(align - 1);
                    let (old_s, old_e) = spans[i];
                    let sym_len = if art.symbols[i].size > 0 {
                        art.symbols[i].size as u64
                    } else {
                        (old_e - old_s) as u64
                    };
                    let new_s = new_size as u32;
                    art.symbols[i].offset = new_s;
                    std_range_maps[sec_id as usize].push((old_s, old_e, new_s));
                    new_size += sym_len;
                }
                if sec_id == SectionId::Bss {
                    art.bss_size = new_size;
                } else {
                    art.tbss_size = new_size;
                }
            }
            SectionId::Text | SectionId::Rodata | SectionId::Data | SectionId::Tdata => {
                let old_buf = match sec_id {
                    SectionId::Text => &art.text,
                    SectionId::Rodata => &art.rodata,
                    SectionId::Data => &art.data,
                    SectionId::Tdata => &art.tdata,
                    _ => unreachable!(),
                };
                let pad = if sec_id == SectionId::Text { pad_byte } else { 0 };
                let mut new_buf: Vec<u8> = Vec::with_capacity(old_buf.len());
                for &i in &sec_syms {
                    if !reachable[i] {
                        continue;
                    }
                    let align = (art.symbols[i].align as usize).max(1);
                    align_vec(&mut new_buf, align, pad);
                    let (old_s, old_e) = spans[i];
                    let copy_end = if art.symbols[i].size > 0 {
                        (old_s + art.symbols[i].size).min(old_e)
                    } else {
                        old_e
                    };
                    let new_s = new_buf.len() as u32;
                    if let Some(slice) = old_buf.get(old_s as usize..copy_end as usize) {
                        new_buf.extend_from_slice(slice);
                    }
                    art.symbols[i].offset = new_s;
                    std_range_maps[sec_id as usize].push((old_s, old_e, new_s));
                }
                match sec_id {
                    SectionId::Text => art.text = new_buf,
                    SectionId::Rodata => art.rodata = new_buf,
                    SectionId::Data => art.data = new_buf,
                    SectionId::Tdata => art.tdata = new_buf,
                    _ => unreachable!(),
                }
            }
        }
    }

    let map_offset = |ranges: &[(u32, u32, u32)], old_off: u32| -> Option<u32> {
        for &(old_s, old_e, new_s) in ranges {
            if old_off >= old_s && old_off < old_e {
                return Some(new_s + (old_off - old_s));
            }
        }
        None
    };

    // 5. Filter `art.symbols` down to reachable symbols and remap `Sym` indices:
    let mut sym_remap: Vec<Option<Sym>> = vec![None; nsyms];
    let mut new_symbols = Vec::with_capacity(nsyms);
    for (i, sym) in art.symbols.drain(..).enumerate() {
        if reachable[i] {
            let new_id = Sym(new_symbols.len() as u32);
            new_symbols.push(sym);
            sym_remap[i] = Some(new_id);
        }
    }
    art.symbols = new_symbols;

    // 6. Filter and rebase `art.relocs`, `art.custom_relocs`, `art.unwind_records`,
    //    `art.debug_functions`, and `art.line_records`:
    let mut new_relocs = Vec::with_capacity(art.relocs.len());
    for rel in art.relocs.drain(..) {
        let Some(new_sym) = sym_remap.get(rel.sym.index()).copied().flatten() else {
            continue;
        };
        let ranges = &std_range_maps[rel.section as usize];
        if let Some(new_off) = map_offset(ranges, rel.offset) {
            new_relocs.push(Reloc {
                section: rel.section,
                offset: new_off,
                sym: new_sym,
                kind: rel.kind,
                addend: rel.addend,
            });
        }
    }
    art.relocs = new_relocs;

    let mut new_custom_relocs = Vec::with_capacity(art.custom_relocs.len());
    for (ci, rel) in art.custom_relocs.drain(..) {
        if let Some(new_sym) = sym_remap.get(rel.sym.index()).copied().flatten() {
            new_custom_relocs.push((
                ci,
                Reloc {
                    section: rel.section,
                    offset: rel.offset,
                    sym: new_sym,
                    kind: rel.kind,
                    addend: rel.addend,
                },
            ));
        }
    }
    art.custom_relocs = new_custom_relocs;

    let text_ranges = &std_range_maps[SectionId::Text as usize];
    let mut new_unwinds = Vec::with_capacity(art.unwind_records.len());
    for mut uw in art.unwind_records.drain(..) {
        let Some(new_fn_sym) = sym_remap.get(uw.func_sym.index()).copied().flatten() else {
            continue;
        };
        if let Some(new_off) = map_offset(text_ranges, uw.code_offset) {
            uw.func_sym = new_fn_sym;
            uw.code_offset = new_off;
            new_unwinds.push(uw);
        }
    }
    art.unwind_records = new_unwinds;

    let mut new_dbg_fns = Vec::with_capacity(art.debug_functions.len());
    for mut df in art.debug_functions.drain(..) {
        if let Some(new_off) = map_offset(text_ranges, df.code_offset) {
            df.code_offset = new_off;
            new_dbg_fns.push(df);
        }
    }
    art.debug_functions = new_dbg_fns;

    let mut new_lines = Vec::with_capacity(art.line_records.len());
    for mut lr in art.line_records.drain(..) {
        if let Some(new_off) = map_offset(text_ranges, lr.code_offset) {
            lr.code_offset = new_off;
            new_lines.push(lr);
        }
    }
    art.line_records = new_lines;
}
