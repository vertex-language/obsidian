//! Whole-program reachability dead-symbol pruning (`prune_dead_symbols`).

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use obsidian_ir::{AsmOperand, Linkage, Module, Opcode, Sym, SymKind};

use super::merge::remap_function_syms;

/// Removes unreachable internal functions, globals, constants, TLS variables, and extern
/// declarations from `module` via BFS from exported/weak/`used`/root symbols, compacting
/// all tables and remapping every `Sym` handle.
/// Returns the number of symbols pruned.
pub fn prune_dead_symbols(module: &mut Module, extra_roots: &[String]) -> usize {
    let n_syms = module.symbols.len();
    if n_syms == 0 {
        return 0;
    }

    let mut reachable = vec![false; n_syms];
    let mut worklist: Vec<usize> = Vec::new();
    let mark = |s_idx: usize, reach: &mut [bool], wl: &mut Vec<usize>| {
        if s_idx < reach.len() && !reach[s_idx] {
            reach[s_idx] = true;
            wl.push(s_idx);
        }
    };

    for (s_idx, (sname, kind)) in module.symbols.iter().enumerate() {
        let is_root = extra_roots.iter().any(|r| r == sname)
            || module.global_asm.iter().any(|asm| asm.contains(sname.as_str()))
            || match *kind {
                SymKind::Const(i) => module.consts[i].attrs.used,
                SymKind::Global(i) => {
                    let g = &module.globals[i];
                    g.attrs.used || matches!(g.linkage, Linkage::Export | Linkage::Weak)
                }
                SymKind::Tls(i) => {
                    let t = &module.tls_vars[i];
                    t.attrs.used || matches!(t.linkage, Linkage::Export | Linkage::Weak)
                }
                SymKind::ExternFn(_) => false,
                SymKind::Function(i) => {
                    let f = &module.functions[i];
                    matches!(f.linkage, Linkage::Export | Linkage::Weak)
                }
            };
        if is_root {
            mark(s_idx, &mut reachable, &mut worklist);
        }
    }

    while let Some(s_idx) = worklist.pop() {
        match module.symbols[s_idx].1 {
            SymKind::Const(ci) => {
                for r in &module.consts[ci].relocs {
                    mark(r.sym.index(), &mut reachable, &mut worklist);
                }
            }
            SymKind::Global(gi) => {
                for r in &module.globals[gi].relocs {
                    mark(r.sym.index(), &mut reachable, &mut worklist);
                }
            }
            SymKind::Tls(ti) => {
                for r in &module.tls_vars[ti].relocs {
                    mark(r.sym.index(), &mut reachable, &mut worklist);
                }
            }
            SymKind::ExternFn(_) => {}
            SymKind::Function(fi) => {
                let func = &module.functions[fi];
                for b in &func.blocks {
                    for &v in &b.insts {
                        let node = func.insts[v.index()];
                        match node.op {
                            Opcode::PtrSym | Opcode::Call | Opcode::TailCall => {
                                mark(node.args[0] as usize, &mut reachable, &mut worklist);
                            }
                            Opcode::CallUnwind => {
                                let u = &func.call_unwinds[node.args[1] as usize];
                                if u.callee_ptr.is_none() {
                                    mark(u.sym.index(), &mut reachable, &mut worklist);
                                }
                            }
                            Opcode::InlineAsm => {
                                let asm = &func.inline_asms[node.args[0] as usize];
                                for op in &asm.operands {
                                    if let AsmOperand::Sym(s) = *op {
                                        mark(s.index(), &mut reachable, &mut worklist);
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }

    let pruned = reachable.iter().filter(|&&r| !r).count();
    if pruned == 0 {
        return 0;
    }

    let mut new_consts = Vec::new();
    let mut new_globals = Vec::new();
    let mut new_tls = Vec::new();
    let mut new_externs = Vec::new();
    let mut new_funcs = Vec::new();
    let mut new_symbols = Vec::new();
    let mut smap = vec![Sym(u32::MAX); n_syms];

    let old_consts = core::mem::take(&mut module.consts);
    let old_globals = core::mem::take(&mut module.globals);
    let old_tls = core::mem::take(&mut module.tls_vars);
    let old_externs = core::mem::take(&mut module.extern_fns);
    let old_funcs = core::mem::take(&mut module.functions);
    let old_symbols = core::mem::take(&mut module.symbols);

    let mut opt_consts: Vec<Option<_>> = old_consts.into_iter().map(Some).collect();
    let mut opt_globals: Vec<Option<_>> = old_globals.into_iter().map(Some).collect();
    let mut opt_tls: Vec<Option<_>> = old_tls.into_iter().map(Some).collect();
    let mut opt_externs: Vec<Option<_>> = old_externs.into_iter().map(Some).collect();
    let mut opt_funcs: Vec<Option<_>> = old_funcs.into_iter().map(Some).collect();

    for (old_s_idx, (sname, kind)) in old_symbols.into_iter().enumerate() {
        if !reachable[old_s_idx] {
            continue;
        }
        let new_sym = Sym(new_symbols.len() as u32);
        let new_kind = match kind {
            SymKind::Const(i) => {
                let ni = new_consts.len();
                new_consts.push(opt_consts[i].take().unwrap());
                SymKind::Const(ni)
            }
            SymKind::Global(i) => {
                let ni = new_globals.len();
                new_globals.push(opt_globals[i].take().unwrap());
                SymKind::Global(ni)
            }
            SymKind::Tls(i) => {
                let ni = new_tls.len();
                new_tls.push(opt_tls[i].take().unwrap());
                SymKind::Tls(ni)
            }
            SymKind::ExternFn(i) => {
                let ni = new_externs.len();
                new_externs.push(opt_externs[i].take().unwrap());
                SymKind::ExternFn(ni)
            }
            SymKind::Function(i) => {
                let ni = new_funcs.len();
                new_funcs.push(opt_funcs[i].take().unwrap());
                SymKind::Function(ni)
            }
        };
        smap[old_s_idx] = new_sym;
        new_symbols.push((sname, new_kind));
    }

    for c in &mut new_consts {
        for r in &mut c.relocs {
            r.sym = smap[r.sym.index()];
        }
    }
    for g in &mut new_globals {
        for r in &mut g.relocs {
            r.sym = smap[r.sym.index()];
        }
    }
    for t in &mut new_tls {
        for r in &mut t.relocs {
            r.sym = smap[r.sym.index()];
        }
    }
    for f in &mut new_funcs {
        remap_function_syms(f, &smap);
    }

    module.consts = new_consts;
    module.globals = new_globals;
    module.tls_vars = new_tls;
    module.extern_fns = new_externs;
    module.functions = new_funcs;
    module.symbols = new_symbols;

    pruned
}
