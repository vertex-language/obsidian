//! Cold terminal basic-block outlining for `-Oz` / `opt(minsize)` functions.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use obsidian_ir::{
    BranchHint, CallConv, Function, InlineAttr, InstNode, Module, Opcode, OptAttr, SourceLoc,
    SymKind, Type, Value,
};

use crate::{kill_inst, recompute_use_counts, visit_operands};
use super::remap_non_terminator_node;

/// Outlines cold terminal basic blocks (`>= 4` instructions, ending in `Trap` or `Ret`) of
/// `opt(minsize)` (`-Oz`) functions into dedicated `local cold inline(never)` helper functions
/// so hot code stays compact and cold error/panic paths live in deferred cold `.text`.
/// Returns the number of cold blocks outlined.
pub fn outline_cold_blocks(module: &mut Module) -> usize {
    let orig_n_funcs = module.functions.len();
    if orig_n_funcs == 0 {
        return 0;
    }

    let cold_syms: Vec<bool> = module
        .symbols
        .iter()
        .map(|(_, kind)| match *kind {
            SymKind::Function(idx) => {
                let f = &module.functions[idx];
                f.attrs.cold || f.attrs.noreturn
            }
            _ => false,
        })
        .collect();

    let mut outlined_count = 0usize;

    for f_idx in 0..orig_n_funcs {
        let (fn_name, ret_tys) = {
            let f = &module.functions[f_idx];
            if f.attrs.opt != OptAttr::MinSize
                || f.attrs.cold
                || f.attrs.no_prologue
                || f.blocks.len() <= 1
                || f.return_types.len() > 1
            {
                continue;
            }
            (f.name.clone(), f.return_types.clone())
        };

        // Identify cold blocks via `BrIf` hints or calls to `cold`/`noreturn` symbols:
        let n_blocks = module.functions[f_idx].blocks.len();
        let mut is_cold_bb = vec![false; n_blocks];
        {
            let f = &module.functions[f_idx];
            for b in 0..n_blocks {
                if let Some(&last_v) = f.blocks[b].insts.last() {
                    let term = f.insts[last_v.index()];
                    if term.op == Opcode::BrIf {
                        let t = &f.br_if_targets[term.args[1] as usize];
                        match BranchHint::from_raw(term.subop) {
                            BranchHint::LikelyThen => {
                                if t.else_bb.index() > 0 && t.else_bb.index() < n_blocks {
                                    is_cold_bb[t.else_bb.index()] = true;
                                }
                            }
                            BranchHint::UnlikelyThen => {
                                if t.then_bb.index() > 0 && t.then_bb.index() < n_blocks {
                                    is_cold_bb[t.then_bb.index()] = true;
                                }
                            }
                            BranchHint::Neutral => {}
                        }
                    }
                }
                if b > 0 {
                    for &v in &f.blocks[b].insts {
                        let node = f.insts[v.index()];
                        if node.op == Opcode::Call
                            && cold_syms.get(node.args[0] as usize).copied().unwrap_or(false)
                        {
                            is_cold_bb[b] = true;
                        }
                    }
                }
            }
        }

        for b in 1..n_blocks {
            if !is_cold_bb[b] {
                continue;
            }
            let plan = {
                let f = &module.functions[f_idx];
                let bb = &f.blocks[b];
                if !bb.params.is_empty() || bb.insts.len() < 4 {
                    continue;
                }
                let last_op = f.insts[bb.insts.last().unwrap().index()].op;
                if !matches!(last_op, Opcode::Trap | Opcode::Ret) {
                    continue;
                }
                let mut defined_in_b = vec![false; f.insts.len()];
                let mut ok = true;
                for &v in &bb.insts {
                    let node = f.insts[v.index()];
                    if node.has_second_result()
                        || matches!(
                            node.op,
                            Opcode::StackSlot
                                | Opcode::StackAllocDyn
                                | Opcode::InlineAsm
                                | Opcode::Gpu
                                | Opcode::TargetIntrinsic
                                | Opcode::CallUnwind
                                | Opcode::ResumeUnwind
                                | Opcode::TailCall
                                | Opcode::TailCallIndirect
                                | Opcode::VaStart
                                | Opcode::VaEnd
                                | Opcode::VaArg
                                | Opcode::FrameAddr
                                | Opcode::ReturnAddr
                                | Opcode::ResultProj
                        )
                    {
                        ok = false;
                        break;
                    }
                    defined_in_b[v.index()] = true;
                }
                if !ok {
                    continue;
                }
                // Verify no value defined inside `b` escapes to another block:
                for other_b in 0..n_blocks {
                    if other_b == b {
                        continue;
                    }
                    for &v in &f.blocks[other_b].insts {
                        let node = f.insts[v.index()];
                        visit_operands(f, &node, |op_v| {
                            if defined_in_b.get(op_v.index()).copied().unwrap_or(false) {
                                ok = false;
                            }
                        });
                    }
                }
                if !ok {
                    continue;
                }
                // Collect live-in values used in `b` defined outside `b`:
                let mut live_ins: Vec<Value> = Vec::new();
                for &v in &bb.insts {
                    let node = f.insts[v.index()];
                    visit_operands(f, &node, |op_v| {
                        if !defined_in_b.get(op_v.index()).copied().unwrap_or(false)
                            && !live_ins.contains(&op_v)
                        {
                            live_ins.push(op_v);
                        }
                    });
                }
                if live_ins.len() > 4 {
                    continue;
                }
                let live_in_tys: Vec<Type> = live_ins.iter().map(|&v| f.value_type(v)).collect();
                if live_in_tys.iter().any(|&t| t == Type::Void) {
                    continue;
                }
                (live_ins, live_in_tys, last_op == Opcode::Trap)
            };

            let (live_ins, live_in_tys, ends_in_trap) = plan;
            let helper_ret_tys = if ends_in_trap {
                Vec::new()
            } else {
                ret_tys.clone()
            };
            let mut helper_name = format!("{fn_name}.__cold_b{b}");
            let mut suffix = 0usize;
            while module.find_symbol(&helper_name).is_some() {
                suffix += 1;
                helper_name = format!("{fn_name}.__cold_b{b}_{suffix}");
            }

            let mut helper = Function::local(&helper_name, &live_in_tys, &helper_ret_tys);
            helper.call_conv = CallConv::Cold;
            helper.attrs.cold = true;
            helper.attrs.noreturn = ends_in_trap;
            helper.attrs.inline = InlineAttr::Never;
            helper.attrs.opt = OptAttr::MinSize;

            {
                let f = &module.functions[f_idx];
                let mut val_map = vec![Value::NONE; f.insts.len()];
                for (&orig_v, &param_v) in live_ins.iter().zip(helper.blocks[0].params.iter()) {
                    val_map[orig_v.index()] = param_v;
                }
                for &v in &f.blocks[b].insts {
                    let orig_node = f.insts[v.index()];
                    if orig_node.op == Opcode::Tombstone {
                        continue;
                    }
                    let mut cloned = orig_node;
                    cloned.use_count = 0;
                    if cloned.op == Opcode::Ret {
                        let remapped_rets: Vec<Value> = f.value_lists[orig_node.args[0] as usize]
                            .iter()
                            .map(|&rv| {
                                let m = val_map[rv.index()];
                                if m == Value::NONE { rv } else { m }
                            })
                            .collect();
                        let list_idx = helper.value_lists.len() as u32;
                        helper.value_lists.push(remapped_rets);
                        cloned.args[0] = list_idx;
                    } else {
                        remap_non_terminator_node(&mut helper, f, &mut cloned, &val_map);
                    }
                    let new_v = Value(helper.insts.len() as u32);
                    helper.insts.push(cloned);
                    helper.blocks[0].insts.push(new_v);
                    val_map[v.index()] = new_v;
                }
            }
            recompute_use_counts(&mut helper);
            let helper_sym = module.add_function(helper);

            // Rewrite block `b` in `func` to a compact single call + terminator:
            {
                let f = &mut module.functions[f_idx];
                let old_insts = core::mem::take(&mut f.blocks[b].insts);
                for v in old_insts {
                    kill_inst(f, v);
                }
                let call_list_idx = f.value_lists.len() as u32;
                f.value_lists.push(live_ins);
                let call_ret_ty = helper_ret_tys.first().copied().unwrap_or(Type::Void);
                let call_v = Value(f.insts.len() as u32);
                f.insts.push(InstNode {
                    op: Opcode::Call,
                    ty: call_ret_ty,
                    subop: 0,
                    flags: 0,
                    use_count: 0,
                    aux16: 0,
                    args: [helper_sym.0, call_list_idx],
                });
                if !f.locs.is_empty() {
                    f.locs.push(SourceLoc::NONE);
                }
                f.blocks[b].insts.push(call_v);

                let term_v = Value(f.insts.len() as u32);
                if ends_in_trap {
                    f.insts.push(InstNode {
                        op: Opcode::Trap,
                        ty: Type::Void,
                        subop: obsidian_ir::TrapReason::Unreachable as u8,
                        flags: 0,
                        use_count: 0,
                        aux16: 0,
                        args: [0, 0],
                    });
                } else {
                    let ret_list = if call_ret_ty == Type::Void {
                        Vec::new()
                    } else {
                        vec![call_v]
                    };
                    let ret_list_idx = f.value_lists.len() as u32;
                    f.value_lists.push(ret_list);
                    f.insts.push(InstNode {
                        op: Opcode::Ret,
                        ty: Type::Void,
                        subop: 0,
                        flags: 0,
                        use_count: 0,
                        aux16: 0,
                        args: [ret_list_idx, 0],
                    });
                }
                if !f.locs.is_empty() {
                    f.locs.push(SourceLoc::NONE);
                }
                f.blocks[b].insts.push(term_v);
                recompute_use_counts(f);
            }
            outlined_count += 1;
        }
    }

    outlined_count
}
