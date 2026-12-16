//! Module-level small-function inlining and `-Oz` cold block outlining.
//!
//! - `mod.rs`: Eligibility analysis, per-function `OptAttr` budgets, single-block inlining, and
//!   cloned-instruction operand remapping.
//! - `multi_block.rs`: Multi-block CFG callee inlining with caller-block continuation splitting.
//! - `all.rs`: Inlining every call under a function, for targets without a call stack.
//! - `outline.rs`: Cold terminal basic-block outlining for `-Oz` / `opt(minsize)` functions.

mod all;
mod multi_block;
mod outline;

use alloc::vec;
use alloc::vec::Vec;
use obsidian_ir::{
    Function, InlineAttr, InstFlags, InstNode, Linkage, Module, Opcode, OptAttr, SourceLoc,
    SymKind, Type, Value,
};

use crate::{
    apply_value_substitutions, effective_opt_level, kill_inst, prune_tombstones,
    recompute_use_counts, OptLevel,
};

pub use self::all::inline_all_calls;
use self::multi_block::inline_multi_block_callee;
pub use self::outline::outline_cold_blocks;

const MAX_INLINE_BLOCKS: usize = 16;
const MAX_INLINES_PER_CALLER: usize = 96;

/// Inlines eligible small functions (both single-block and multi-block) across `module`
/// using a fixed instruction budget, returning the number of call sites inlined.
pub fn inline_small_functions(module: &mut Module, max_insts: usize) -> usize {
    inline_impl(module, None, max_insts)
}

/// Inlines eligible small functions across `module`, honoring per-function `OptAttr`
/// (`opt(none)`, `opt(size)`, `opt(minsize)`, `opt(speed)`) and module-level `OptLevel`.
pub fn inline_small_functions_with_level(module: &mut Module, module_level: OptLevel) -> usize {
    inline_impl(module, Some(module_level), module_level.inline_threshold())
}

fn inline_impl(
    module: &mut Module,
    module_level: Option<OptLevel>,
    default_max_insts: usize,
) -> usize {
    let n_funcs = module.functions.len();
    if n_funcs == 0 {
        return 0;
    }

    // Upper-bound instruction budget across all callers (in case a function has `opt(speed)` in a `-Os`/`-Oz` module):
    let max_budget = module
        .functions
        .iter()
        .map(|f| match module_level {
            Some(lvl) => effective_opt_level(f, lvl).inline_threshold(),
            None => default_max_insts,
        })
        .max()
        .unwrap_or(default_max_insts);
    if max_budget == 0 {
        return 0;
    }

    // Identify `cold` / `noreturn` symbols (e.g. panic/abort stubs) so calls to them
    // do not disqualify otherwise tiny helpers from inlining:
    let cold_syms: Vec<bool> = module
        .symbols
        .iter()
        .map(|(_, kind)| match *kind {
            SymKind::Function(f_idx) => {
                let f = &module.functions[f_idx];
                f.attrs.cold || f.attrs.noreturn
            }
            _ => false,
        })
        .collect();

    // Build `sym_idx -> func_idx` table for defined inlineable callees:
    let mut inlineable: Vec<Option<usize>> = vec![None; module.symbols.len()];
    for (sym_idx, (_, kind)) in module.symbols.iter().enumerate() {
        if let SymKind::Function(f_idx) = *kind {
            if is_inline_candidate(&module.functions[f_idx], max_budget, &cold_syms) {
                inlineable[sym_idx] = Some(f_idx);
            }
        }
    }

    // Snapshot candidate callees so we can mutably inline into callers without aliasing borrows:
    let snapshots: Vec<Option<Function>> = (0..n_funcs)
        .map(|f_idx| {
            if is_inline_candidate(&module.functions[f_idx], max_budget, &cold_syms) {
                Some(module.functions[f_idx].clone())
            } else {
                None
            }
        })
        .collect();

    let mut total_inlined = 0usize;

    for caller_idx in 0..n_funcs {
        let caller = &mut module.functions[caller_idx];
        if caller.blocks.is_empty() || caller.blocks[0].insts.is_empty() {
            continue;
        }
        let caller_level = module_level.map(|lvl| effective_opt_level(caller, lvl));
        let caller_max_insts = match caller_level {
            Some(lvl) => lvl.inline_threshold(),
            None => {
                if caller.attrs.opt == OptAttr::None {
                    0
                } else {
                    default_max_insts
                }
            }
        };
        if caller_max_insts == 0 {
            continue;
        }
        let allow_multi_block = caller_level != Some(OptLevel::SizeMin);

        let mut caller_inlined = 0usize;
        let mut subst: Vec<Option<Value>> = vec![None; caller.insts.len()];
        let mut hoisted_slots: Vec<Value> = Vec::new();
        let mut cont_counter = 0usize;

        let mut b = 0usize;
        while b < caller.blocks.len() && caller_inlined < MAX_INLINES_PER_CALLER {
            let old_insts = core::mem::take(&mut caller.blocks[b].insts);
            let mut new_insts = Vec::with_capacity(old_insts.len());
            let mut iter = old_insts.into_iter();
            let mut split_occurred = false;

            while let Some(inst_val) = iter.next() {
                let node = caller.insts[inst_val.index()];
                if caller_inlined < MAX_INLINES_PER_CALLER
                    && node.op == Opcode::Call
                    && !node.has_second_result()
                    && (node.subop & 0x80) == 0 // non-variadic
                    // A byval argument is a copy the callee may write; inlining would hand it the
                    // caller's memory instead.
                    && !caller.call_param_attrs(inst_val).iter().any(|a| a.byval_size > 0)
                    && let Some(Some(callee_idx)) = inlineable.get(node.args[0] as usize)
                    && *callee_idx != caller_idx
                    && let Some(callee) = snapshots[*callee_idx].as_ref()
                    && is_inline_candidate(callee, caller_max_insts, &cold_syms)
                {
                    let single_block = is_single_block_ret(callee);
                    if !single_block
                        && !allow_multi_block
                        && callee.attrs.inline != InlineAttr::Always
                    {
                        new_insts.push(inst_val);
                        continue;
                    }
                    let call_args = caller.value_lists[node.args[1] as usize].clone();
                    let ret_matches = match callee.return_types.as_slice() {
                        [] => node.ty == Type::Void,
                        [rt] => node.ty == *rt || node.ty == Type::Void,
                        _ => false,
                    };
                    if call_args.len() == callee.param_types.len()
                        && ret_matches
                    {
                        if single_block {
                            if let Some(&ret_val) = inline_single_block_callee(
                                caller,
                                callee,
                                &call_args,
                                &mut new_insts,
                                &mut hoisted_slots,
                            )
                            .first()
                            {
                                if subst.len() <= inst_val.index() {
                                    subst.resize(caller.insts.len(), None);
                                }
                                subst[inst_val.index()] = Some(ret_val);
                            }
                            kill_inst(caller, inst_val);
                            caller_inlined += 1;
                            continue;
                        } else {
                            // Multi-block (or trap-ending) callee: split block `b` at this call site!
                            let tail_insts: Vec<Value> = iter.collect();
                            caller.blocks[b].insts = core::mem::take(&mut new_insts);
                            let has_ret = node.ty != Type::Void && !callee.return_types.is_empty();
                            let cont_ret = inline_multi_block_callee(
                                caller,
                                b,
                                callee,
                                &call_args,
                                if has_ret { core::slice::from_ref(&node.ty) } else { &[] },
                                tail_insts,
                                &mut hoisted_slots,
                                cont_counter,
                            );
                            cont_counter += 1;
                            if let Some(&ret_param) = cont_ret.first() {
                                if subst.len() <= inst_val.index() {
                                    subst.resize(caller.insts.len(), None);
                                }
                                subst[inst_val.index()] = Some(ret_param);
                            }
                            kill_inst(caller, inst_val);
                            caller_inlined += 1;
                            split_occurred = true;
                            break;
                        }
                    }
                }
                new_insts.push(inst_val);
            }

            if !split_occurred {
                caller.blocks[b].insts = new_insts;
            }
            b += 1;
        }

        if !hoisted_slots.is_empty() {
            // Prepend hoisted callee `StackSlot`s to the entry block so they dominate every use:
            let orig_entry = core::mem::take(&mut caller.blocks[0].insts);
            hoisted_slots.extend(orig_entry);
            caller.blocks[0].insts = hoisted_slots;
        }

        if caller_inlined > 0 {
            if subst.len() < caller.insts.len() {
                subst.resize(caller.insts.len(), None);
            }
            apply_value_substitutions(caller, &subst);
            prune_tombstones(caller);
            recompute_use_counts(caller);
            total_inlined += caller_inlined;
        }
    }

    total_inlined
}

fn is_single_block_ret(func: &Function) -> bool {
    if func.blocks.len() != 1 || func.blocks[0].insts.is_empty() {
        return false;
    }
    let last_val = *func.blocks[0].insts.last().unwrap();
    func.insts[last_val.index()].op == Opcode::Ret
}

fn is_inline_candidate(func: &Function, max_insts: usize, cold_syms: &[bool]) -> bool {
    if func.linkage == Linkage::Extern
        || func.attrs.inline == InlineAttr::Never
        || func.attrs.opt == OptAttr::None
        || (func.attrs.cold && func.attrs.inline != InlineAttr::Always)
        || func.attrs.no_prologue
        || func.blocks.is_empty()
        || func.blocks.len() > MAX_INLINE_BLOCKS
        || func.return_types.len() > 1
        // Byval parameters are the callee's own copies (see the call-site check in `inline_impl`).
        || func.attrs.param_attrs.iter().any(|a| a.byval_size > 0)
    {
        return false;
    }
    let limit = if func.attrs.inline == InlineAttr::Always {
        max_insts * 2
    } else {
        max_insts
    };

    let mut total_live = 0usize;
    let mut hot_calls = 0usize;
    for block in &func.blocks {
        if block.insts.is_empty() {
            return false;
        }
        for &v in &block.insts {
            let node = func.insts[v.index()];
            if node.op == Opcode::Tombstone {
                continue;
            }
            total_live += 1;
            if total_live > limit {
                return false;
            }
            // Disallow dynamic stack allocation, unwinding, tail calls, variadic callee ops,
            // or inline asm inside inlined callees:
            if matches!(
                node.op,
                Opcode::StackAllocDyn
                    | Opcode::CallUnwind
                    | Opcode::ResumeUnwind
                    | Opcode::TailCall
                    | Opcode::TailCallIndirect
                    | Opcode::VaStart
                    | Opcode::VaEnd
                    | Opcode::VaArg
                    | Opcode::FrameAddr
                    | Opcode::ReturnAddr
                    | Opcode::InlineAsm
            ) {
                return false;
            }
            // Allow calls to `cold`/`noreturn` stubs (like panic/abort) and allow tiny wrappers
            // containing at most 1 non-cold direct call (e.g. `Atomic::load`, `isEmpty`, `appendSlice`):
            if node.op == Opcode::Call {
                let is_cold_target = cold_syms.get(node.args[0] as usize).copied().unwrap_or(false);
                if !is_cold_target && func.attrs.inline != InlineAttr::Always {
                    hot_calls += 1;
                    if hot_calls > 1 {
                        return false;
                    }
                }
            } else if node.op == Opcode::CallIndirect && func.attrs.inline != InlineAttr::Always {
                return false;
            }
        }
    }
    if hot_calls > 0 && func.attrs.inline != InlineAttr::Always && total_live > (limit / 2).max(16) {
        return false;
    }
    total_live > 0
}

/// Copies a one-block callee's instructions into `out_insts`; returns the values it returns.
fn inline_single_block_callee(
    caller: &mut Function,
    callee: &Function,
    call_args: &[Value],
    out_insts: &mut Vec<Value>,
    hoisted_slots: &mut Vec<Value>,
) -> Vec<Value> {
    let mut val_map: Vec<Value> = vec![Value::NONE; callee.insts.len()];
    for (&param_val, &arg_val) in callee.blocks[0].params.iter().zip(call_args.iter()) {
        val_map[param_val.index()] = arg_val;
    }

    let body = &callee.blocks[0].insts;
    for &c_val in &body[..body.len() - 1] {
        let mut node = callee.insts[c_val.index()];
        if node.op == Opcode::Tombstone || node.op == Opcode::ResultProj {
            continue;
        }
        remap_non_terminator_node(caller, callee, &mut node, &val_map);
        let new_val = Value(caller.insts.len() as u32);
        node.use_count = 0;
        caller.insts.push(node);
        if !caller.locs.is_empty() {
            let loc = callee.locs.get(c_val.index()).copied().unwrap_or(SourceLoc::NONE);
            caller.locs.push(loc);
        }
        val_map[c_val.index()] = new_val;

        for c_proj in callee.extra_result_values(c_val) {
            let orig_proj = callee.insts[c_proj.index()];
            let proj_val = Value(caller.insts.len() as u32);
            caller.insts.push(InstNode {
                op: Opcode::ResultProj,
                ty: orig_proj.ty,
                subop: orig_proj.subop,
                flags: 0,
                use_count: 0,
                aux16: 0,
                args: [new_val.0, orig_proj.args[1]],
            });
            if !caller.locs.is_empty() {
                let loc = callee.locs.get(c_val.index()).copied().unwrap_or(SourceLoc::NONE);
                caller.locs.push(loc);
            }
            val_map[c_proj.index()] = proj_val;
        }

        if node.op == Opcode::StackSlot {
            hoisted_slots.push(new_val);
        } else {
            out_insts.push(new_val);
        }
    }

    let ret_node = callee.insts[body[body.len() - 1].index()];
    let ret_list = &callee.value_lists[ret_node.args[0] as usize];
    ret_list
        .iter()
        .map(|&rv| {
            let m = val_map[rv.index()];
            if m == Value::NONE { rv } else { m }
        })
        .collect()
}


pub(super) fn remap_non_terminator_node(
    caller: &mut Function,
    callee: &Function,
    node: &mut InstNode,
    val_map: &[Value],
) {
    let map_val = |v: Value| -> Value {
        let m = val_map[v.index()];
        if m == Value::NONE { v } else { m }
    };

    if node.op == Opcode::Const && (node.flags & InstFlags::CONST_POOL64) != 0 {
        let old_idx = node.args[0] as usize;
        let new_pool_idx = caller.const_pool.len() as u32;
        caller.const_pool.push(callee.const_pool[old_idx]);
        if node.ty == Type::I128 {
            caller.const_pool.push(callee.const_pool[old_idx + 1]);
        }
        node.args[0] = new_pool_idx;
    } else if node.op == Opcode::Call {
        let remapped_args: Vec<Value> = callee.value_lists[node.args[1] as usize]
            .iter()
            .map(|&v| map_val(v))
            .collect();
        let list_idx = caller.value_lists.len() as u32;
        caller.value_lists.push(remapped_args);
        node.args[1] = list_idx;
    } else if node.op == Opcode::TargetIntrinsic {
        let remapped_args: Vec<Value> = callee.value_lists[node.args[0] as usize]
            .iter()
            .map(|&v| map_val(v))
            .collect();
        let list_idx = caller.value_lists.len() as u32;
        caller.value_lists.push(remapped_args);
        node.args[0] = list_idx;
    } else if node.op == Opcode::CallIndirect {
        node.args[0] = map_val(Value(node.args[0])).0;
        let remapped_args: Vec<Value> = callee.value_lists[node.args[1] as usize]
            .iter()
            .map(|&v| map_val(v))
            .collect();
        let list_idx = caller.value_lists.len() as u32;
        caller.value_lists.push(remapped_args);
        node.args[1] = list_idx;
    } else {
        // The third operand: decoded in the callee, re-encoded in the caller
        // (whose `wide_aux` slots differ). Covers every op that keeps one,
        // `add.carry`/`sub.borrow` included.
        if node.has_aux_value() {
            let v = map_val(callee.aux_value(node));
            node.aux16 = caller.encode_aux(v);
        }
        remap_node_operands(node, val_map);
    }
}

fn remap_node_operands(node: &mut InstNode, map: &[Value]) {
    let r = |raw: u32| -> u32 {
        let m = map[raw as usize];
        if m == Value::NONE { raw } else { m.0 }
    };
    match node.op {
        Opcode::Tombstone
        | Opcode::BlockParam
        | Opcode::ResultProj
        | Opcode::Const
        | Opcode::PtrSym
        | Opcode::StackSlot
        | Opcode::FrameAddr
        | Opcode::ReturnAddr
        | Opcode::Trap
        | Opcode::SpinHint
        | Opcode::MemFence => {}
        Opcode::Gpu | Opcode::FMath => {
            for i in 0..node.gpu_operand_count() {
                node.args[i] = r(node.args[i]);
            }
        }
        Opcode::Load | Opcode::LoadExt | Opcode::AtomicLoad => {
            node.args[0] = r(node.args[0]);
        }
        Opcode::Store | Opcode::AtomicStore => {
            node.args[0] = r(node.args[0]);
            if !node.has_inline_imm1() {
                node.args[1] = r(node.args[1]);
            }
        }
        Opcode::Clz
        | Opcode::Ctz
        | Opcode::Popcnt
        | Opcode::ByteSwap
        | Opcode::BitReverse
        | Opcode::Neg
        | Opcode::Not
        | Opcode::Abs
        | Opcode::ExtU
        | Opcode::ExtS
        | Opcode::Trunc
        | Opcode::Bitcast
        | Opcode::PtrToInt
        | Opcode::PtrFromInt
        | Opcode::FromFloatSatS
        | Opcode::FromFloatSatU
        | Opcode::FromFloatTruncS
        | Opcode::FromFloatTruncU
        | Opcode::FloatFromIntS
        | Opcode::FloatFromIntU
        | Opcode::FloatPromote
        | Opcode::FloatDemote
        | Opcode::FSqrt
        | Opcode::FFloor
        | Opcode::FCeil
        | Opcode::FTrunc
        | Opcode::FNearest
        | Opcode::MemPrefetch
        | Opcode::V128Splat
        | Opcode::V128ExtractLane
        | Opcode::V128Bitmask
        | Opcode::V128ReduceAdd
        | Opcode::V128ReduceMin
        | Opcode::V128ReduceMax => {
            node.args[0] = r(node.args[0]);
        }
        Opcode::MemCopy | Opcode::MemFill => {
            node.args[0] = r(node.args[0]);
            node.args[1] = r(node.args[1]);
        }
        Opcode::Select
        | Opcode::AtomicCas
        | Opcode::Fshl
        | Opcode::Fshr
        | Opcode::FFma
        | Opcode::V128Fma
        | Opcode::V128Bitselect => {
            node.args[0] = r(node.args[0]);
            node.args[1] = r(node.args[1]);
        }
        _ => {
            node.args[0] = r(node.args[0]);
            if !node.has_inline_imm1() {
                node.args[1] = r(node.args[1]);
            }
        }
    }
}
