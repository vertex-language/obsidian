//! Multi-module IR linking (`merge_ir_modules`) with internal symbol renaming and `Sym` remapping.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use obsidian_ir::{AsmOperand, Function, Linkage, Module, Opcode, Sym, SymKind, TlsModel};

use super::LtoError;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum DefStrength {
    Extern,
    Weak,
    Strong,
}

fn sym_def_strength(m: &Module, kind: &SymKind) -> (bool, DefStrength) {
    match *kind {
        SymKind::Const(_) => (true, DefStrength::Strong), // always module-local
        SymKind::Global(i) => match m.globals[i].linkage {
            Linkage::Local => (true, DefStrength::Strong),
            Linkage::Extern => (false, DefStrength::Extern),
            Linkage::Weak => (false, DefStrength::Weak),
            Linkage::Export => (false, DefStrength::Strong),
        },
        SymKind::Tls(i) => match m.tls_vars[i].linkage {
            Linkage::Local => (true, DefStrength::Strong),
            Linkage::Extern => (false, DefStrength::Extern),
            Linkage::Weak => (false, DefStrength::Weak),
            Linkage::Export => (false, DefStrength::Strong),
        },
        SymKind::ExternFn(_) => (false, DefStrength::Extern),
        SymKind::Function(i) => {
            let f = &m.functions[i];
            let has_body = !f.blocks.is_empty() && !f.blocks[0].insts.is_empty();
            match f.linkage {
                Linkage::Local => (true, DefStrength::Strong),
                Linkage::Extern => (false, DefStrength::Extern),
                Linkage::Weak => (
                    false,
                    if has_body {
                        DefStrength::Weak
                    } else {
                        DefStrength::Extern
                    },
                ),
                Linkage::Export => (
                    false,
                    if has_body {
                        DefStrength::Strong
                    } else {
                        DefStrength::Extern
                    },
                ),
            }
        }
    }
}

/// Links multiple [`Module`]s into a single merged [`Module`], resolving cross-module symbols,
/// renaming colliding `Linkage::Local` definitions, deduplicating `Weak` symbols, merging debug
/// source file tables and `global_asm`, and remapping all `Sym` and `SourceLoc::file_id` handles.
pub fn merge_ir_modules(name: &str, modules: &[&Module]) -> Result<Module, LtoError> {
    if modules.is_empty() {
        return Err(LtoError::EmptyInput);
    }

    let mut merged_target = modules[0].target;
    for (idx, m) in modules.iter().enumerate().skip(1) {
        let t = m.target;
        if t.arch != merged_target.arch
            || t.os != merged_target.os
            || t.abi != merged_target.abi
            || t.endian != merged_target.endian
            || t.ptr_bits != merged_target.ptr_bits
            || t.obj_format != merged_target.obj_format
        {
            return Err(LtoError::IncompatibleTarget {
                module_index: idx,
                expected: merged_target,
                found: t,
            });
        }
        merged_target.features |= t.features;
        if t.tls_model == TlsModel::Emulated {
            merged_target.tls_model = TlsModel::Emulated;
        }
    }

    let mut out = Module::new(name, merged_target);

    // 1. Merge `source_files` and build per-module `file_id` remap tables (1-based):
    let mut file_id_maps: Vec<Vec<u16>> = Vec::with_capacity(modules.len());
    for m in modules {
        let mut fmap = vec![0u16; m.source_files.len() + 1];
        for (i, path) in m.source_files.iter().enumerate() {
            fmap[i + 1] = out.add_source_file(path);
        }
        file_id_maps.push(fmap);
    }

    // 2. Resolve non-local symbol winners (`name -> (mod_idx, old_sym_idx, strength)`):
    let mut global_winners: BTreeMap<String, (usize, usize, DefStrength)> = BTreeMap::new();
    let mut used_names: BTreeMap<String, usize> = BTreeMap::new();

    for (m_idx, m) in modules.iter().enumerate() {
        for (s_idx, (sname, kind)) in m.symbols.iter().enumerate() {
            let (is_local, strength) = sym_def_strength(m, kind);
            if is_local {
                continue;
            }
            match global_winners.get(sname).copied() {
                None => {
                    global_winners.insert(sname.clone(), (m_idx, s_idx, strength));
                }
                Some((_, _, prev_str)) => match (prev_str, strength) {
                    (DefStrength::Strong, DefStrength::Strong) => {
                        return Err(LtoError::DuplicateSymbol(sname.clone()));
                    }
                    (DefStrength::Extern, DefStrength::Weak | DefStrength::Strong)
                    | (DefStrength::Weak, DefStrength::Strong) => {
                        global_winners.insert(sname.clone(), (m_idx, s_idx, strength));
                    }
                    _ => {} // existing definition wins
                },
            }
        }
    }

    // Reserve all global winner names so renamed locals never collide with them:
    for sname in global_winners.keys() {
        used_names.insert(sname.clone(), 1);
    }

    // 3. Emit winning definitions and renamed locals into `out`, recording `sym_maps[m][old_s]`:
    let mut winner_out_sym: BTreeMap<String, Sym> = BTreeMap::new();
    let mut sym_maps: Vec<Vec<Sym>> = modules
        .iter()
        .map(|m| vec![Sym(u32::MAX); m.symbols.len()])
        .collect();

    // Track which module each emitted function/const/global/tls came from so we can remap its internals:
    let mut fn_origin: Vec<usize> = Vec::new();
    let mut const_origin: Vec<usize> = Vec::new();
    let mut global_origin: Vec<usize> = Vec::new();
    let mut tls_origin: Vec<usize> = Vec::new();

    for (m_idx, m) in modules.iter().enumerate() {
        for (s_idx, (sname, kind)) in m.symbols.iter().enumerate() {
            let (is_local, _) = sym_def_strength(m, kind);
            let final_name = if is_local {
                if !used_names.contains_key(sname) {
                    used_names.insert(sname.clone(), 1);
                    sname.clone()
                } else {
                    let mut cand = format!("{sname}.__lto_m{m_idx}");
                    let mut n = 1usize;
                    while used_names.contains_key(&cand) {
                        n += 1;
                        cand = format!("{sname}.__lto_m{m_idx}_{n}");
                    }
                    used_names.insert(cand.clone(), 1);
                    cand
                }
            } else {
                let &(win_m, win_s, _) = global_winners.get(sname).unwrap();
                if win_m != m_idx || win_s != s_idx {
                    // Resolved to winner in pass 4 below!
                    continue;
                }
                sname.clone()
            };

            let new_sym = match *kind {
                SymKind::Const(ci) => {
                    let mut c = m.consts[ci].clone();
                    c.name = final_name.clone();
                    let new_ci = out.consts.len();
                    out.consts.push(c);
                    const_origin.push(m_idx);
                    let sym = Sym(out.symbols.len() as u32);
                    out.symbols.push((final_name.clone(), SymKind::Const(new_ci)));
                    sym
                }
                SymKind::Global(gi) => {
                    let mut g = m.globals[gi].clone();
                    g.name = final_name.clone();
                    let new_gi = out.globals.len();
                    out.globals.push(g);
                    global_origin.push(m_idx);
                    let sym = Sym(out.symbols.len() as u32);
                    out.symbols.push((final_name.clone(), SymKind::Global(new_gi)));
                    sym
                }
                SymKind::Tls(ti) => {
                    let mut t = m.tls_vars[ti].clone();
                    t.name = final_name.clone();
                    let new_ti = out.tls_vars.len();
                    out.tls_vars.push(t);
                    tls_origin.push(m_idx);
                    let sym = Sym(out.symbols.len() as u32);
                    out.symbols.push((final_name.clone(), SymKind::Tls(new_ti)));
                    sym
                }
                SymKind::ExternFn(ei) => {
                    let mut ef = m.extern_fns[ei].clone();
                    ef.name = final_name.clone();
                    let new_ei = out.extern_fns.len();
                    out.extern_fns.push(ef);
                    let sym = Sym(out.symbols.len() as u32);
                    out.symbols
                        .push((final_name.clone(), SymKind::ExternFn(new_ei)));
                    sym
                }
                SymKind::Function(fi) => {
                    let mut f = m.functions[fi].clone();
                    f.name = final_name.clone();
                    let new_fi = out.functions.len();
                    out.functions.push(f);
                    fn_origin.push(m_idx);
                    let sym = Sym(out.symbols.len() as u32);
                    out.symbols
                        .push((final_name.clone(), SymKind::Function(new_fi)));
                    sym
                }
            };

            sym_maps[m_idx][s_idx] = new_sym;
            if !is_local {
                winner_out_sym.insert(sname.clone(), new_sym);
            }
        }
    }

    // 4. Fill remaining non-winning global/extern entries in `sym_maps` with their winning `Sym`:
    for (m_idx, m) in modules.iter().enumerate() {
        for (s_idx, (sname, _)) in m.symbols.iter().enumerate() {
            if sym_maps[m_idx][s_idx].0 == u32::MAX {
                if let Some(&win_sym) = winner_out_sym.get(sname) {
                    sym_maps[m_idx][s_idx] = win_sym;
                }
            }
        }
    }

    // 5. Remap all `Sym` handles inside relocs, functions, and `SourceLoc::file_id`:
    for (ci, c) in out.consts.iter_mut().enumerate() {
        let m_idx = const_origin[ci];
        for r in &mut c.relocs {
            r.sym = sym_maps[m_idx][r.sym.index()];
        }
    }
    for (gi, g) in out.globals.iter_mut().enumerate() {
        let m_idx = global_origin[gi];
        for r in &mut g.relocs {
            r.sym = sym_maps[m_idx][r.sym.index()];
        }
    }
    for (ti, t) in out.tls_vars.iter_mut().enumerate() {
        let m_idx = tls_origin[ti];
        for r in &mut t.relocs {
            r.sym = sym_maps[m_idx][r.sym.index()];
        }
    }
    for (fi, func) in out.functions.iter_mut().enumerate() {
        let m_idx = fn_origin[fi];
        let smap = &sym_maps[m_idx];
        let fmap = &file_id_maps[m_idx];
        remap_function_syms(func, smap);
        for loc in &mut func.locs {
            if (loc.file_id as usize) < fmap.len() {
                loc.file_id = fmap[loc.file_id as usize];
            }
        }
        if (func.active_loc.file_id as usize) < fmap.len() {
            func.active_loc.file_id = fmap[func.active_loc.file_id as usize];
        }
    }

    // 6. Concatenate module-level `global_asm`:
    for m in modules {
        for asm in &m.global_asm {
            out.global_asm.push(asm.clone());
        }
    }

    Ok(out)
}

pub(super) fn remap_function_syms(func: &mut Function, smap: &[Sym]) {
    for node in &mut func.insts {
        match node.op {
            Opcode::PtrSym | Opcode::Call | Opcode::TailCall => {
                let old = node.args[0] as usize;
                if old < smap.len() && smap[old].0 != u32::MAX {
                    node.args[0] = smap[old].0;
                }
            }
            _ => {}
        }
    }
    for u in &mut func.call_unwinds {
        let old = u.sym.index();
        if old < smap.len() && smap[old].0 != u32::MAX {
            u.sym = smap[old];
        }
    }
    for asm in &mut func.inline_asms {
        for op in &mut asm.operands {
            if let AsmOperand::Sym(sym) = op {
                let old = sym.index();
                if old < smap.len() && smap[old].0 != u32::MAX {
                    *sym = smap[old];
                }
            }
        }
    }
}
