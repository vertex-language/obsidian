//! Read-only vtable devirtualization (`devirtualize_vtable_calls`).

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use obsidian_ir::{Linkage, Module, Opcode, OptAttr, Sym, SymKind, Type, Value};

use crate::{dce, kill_inst, prune_tombstones, recompute_use_counts};

/// Resolves indirect calls (`CallIndirect`, `TailCallIndirect`, `CallUnwind { callee_ptr: Some(..) }`)
/// whose callee pointer was loaded from a constant offset inside a read-only vtable (`ConstDef`
/// or `is_readonly` `GlobalDef` relocation pointing to a function) into direct calls.
/// Returns the number of indirect call sites devirtualized.
pub fn devirtualize_vtable_calls(module: &mut Module) -> usize {
    // Helper: look up read-only function relocation at `(sym, byte_off)` with `addend == 0`:
    let resolve_ro_fn = |symbols: &[(String, SymKind)],
                         consts: &[obsidian_ir::ConstDef],
                         globals: &[obsidian_ir::GlobalDef],
                         vt_sym: Sym,
                         byte_off: i64|
     -> Option<Sym> {
        if byte_off < 0 || byte_off > (u32::MAX as i64) {
            return None;
        }
        let off_u32 = byte_off as u32;
        let relocs = match symbols.get(vt_sym.index()).map(|(_, k)| k)? {
            SymKind::Const(ci) => &consts[*ci].relocs,
            SymKind::Global(gi) => {
                let g = &globals[*gi];
                if !g.is_readonly || g.linkage == Linkage::Extern {
                    return None;
                }
                &g.relocs
            }
            _ => return None,
        };
        for r in relocs {
            if r.offset == off_u32 && r.addend == 0 {
                if matches!(
                    symbols.get(r.sym.index()).map(|(_, k)| k),
                    Some(SymKind::Function(_) | SymKind::ExternFn(_))
                ) {
                    return Some(r.sym);
                }
            }
        }
        None
    };

    let symbols = module.symbols.clone();
    let consts = module.consts.clone();
    let globals = module.globals.clone();
    let mut total_devirt = 0usize;

    for func in &mut module.functions {
        if func.blocks.is_empty() || func.attrs.opt == OptAttr::None {
            continue;
        }
        let n_insts = func.insts.len();
        // Track `ptr_origin[v] = Some((sym, byte_offset))` for `PtrSym` + constant `PtrAdd`:
        let mut ptr_origin: Vec<Option<(Sym, i64)>> = vec![None; n_insts];
        // Track `fn_ptr_target[v] = Some(target_sym)` for `PtrSym(@fn, 0)` and vtable `Load`:
        let mut fn_ptr_target: Vec<Option<Sym>> = vec![None; n_insts];

        for b in 0..func.blocks.len() {
            for &v in &func.blocks[b].insts {
                let node = func.insts[v.index()];
                match node.op {
                    Opcode::PtrSym => {
                        let sym = Sym(node.args[0]);
                        let off = node.args[1] as i32 as i64;
                        ptr_origin[v.index()] = Some((sym, off));
                        if off == 0
                            && matches!(
                                symbols.get(sym.index()).map(|(_, k)| k),
                                Some(SymKind::Function(_) | SymKind::ExternFn(_))
                            )
                        {
                            fn_ptr_target[v.index()] = Some(sym);
                        }
                    }
                    Opcode::PtrAdd => {
                        let base = Value(node.args[0]);
                        if let Some((sym, base_off)) = ptr_origin.get(base.index()).copied().flatten()
                        {
                            let delta = if node.has_inline_imm1() {
                                Some(node.inline_imm1() as i64)
                            } else {
                                func.const_bits(Value(node.args[1])).map(|b| b as i64)
                            };
                            if let Some(d) = delta {
                                if let Some(tot) = base_off.checked_add(d) {
                                    ptr_origin[v.index()] = Some((sym, tot));
                                }
                            }
                        }
                    }
                    Opcode::Load => {
                        if !node.is_volatile() && node.ty == Type::Ptr {
                            let ptr = Value(node.args[0]);
                            if let Some((vt_sym, base_off)) =
                                ptr_origin.get(ptr.index()).copied().flatten()
                            {
                                let tot_off = base_off + (node.aux16 as i64);
                                if let Some(target_fn) =
                                    resolve_ro_fn(&symbols, &consts, &globals, vt_sym, tot_off)
                                {
                                    fn_ptr_target[v.index()] = Some(target_fn);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        let mut func_changed = false;
        let mut candidate_dead_loads: Vec<Value> = Vec::new();
        for b in 0..func.blocks.len() {
            for &v in &func.blocks[b].insts {
                let node = func.insts[v.index()];
                match node.op {
                    Opcode::CallIndirect => {
                        let callee_v = Value(node.args[0]);
                        if let Some(target_sym) = fn_ptr_target.get(callee_v.index()).copied().flatten()
                        {
                            let n = &mut func.insts[v.index()];
                            n.op = Opcode::Call;
                            n.args[0] = target_sym.0;
                            if func.insts[callee_v.index()].op == Opcode::Load {
                                candidate_dead_loads.push(callee_v);
                            }
                            func_changed = true;
                            total_devirt += 1;
                        }
                    }
                    Opcode::TailCallIndirect => {
                        let callee_v = Value(node.args[0]);
                        if let Some(target_sym) = fn_ptr_target.get(callee_v.index()).copied().flatten()
                        {
                            let n = &mut func.insts[v.index()];
                            n.op = Opcode::TailCall;
                            n.args[0] = target_sym.0;
                            if func.insts[callee_v.index()].op == Opcode::Load {
                                candidate_dead_loads.push(callee_v);
                            }
                            func_changed = true;
                            total_devirt += 1;
                        }
                    }
                    Opcode::CallUnwind => {
                        let u_idx = node.args[1] as usize;
                        if let Some(callee_v) = func.call_unwinds[u_idx].callee_ptr {
                            if let Some(target_sym) =
                                fn_ptr_target.get(callee_v.index()).copied().flatten()
                            {
                                func.call_unwinds[u_idx].sym = target_sym;
                                func.call_unwinds[u_idx].callee_ptr = None;
                                if func.insts[callee_v.index()].op == Opcode::Load {
                                    candidate_dead_loads.push(callee_v);
                                }
                                func_changed = true;
                                total_devirt += 1;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        if func_changed {
            recompute_use_counts(func);
            let mut killed_any = false;
            for lv in candidate_dead_loads {
                if func.insts[lv.index()].use_count == 0 {
                    kill_inst(func, lv);
                    killed_any = true;
                }
            }
            if killed_any {
                prune_tombstones(func);
                dce::eliminate_dead_code(func);
                recompute_use_counts(func);
            }
        }
    }

    total_devirt
}
