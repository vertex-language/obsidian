//! Automatic Tail-Call Optimization (TCO).
//!
//! Rewrites sibling tail calls (`%r = call @f(args...); ret %r` or `call @f(args...); ret`)
//! into constant-stack `Opcode::TailCall` / `Opcode::TailCallIndirect` terminators whenever
//! no caller stack slots exist and all arguments fit in registers across all targets.

use obsidian_ir::{Function, Opcode, Type};

use crate::{kill_inst, prune_tombstones};

/// Converts eligible `Call` / `CallIndirect` immediately followed by `Ret` into
/// `TailCall` / `TailCallIndirect`. Returns the number of tail calls optimized.
pub fn optimize_tail_calls(func: &mut Function) -> usize {
    if func.attrs.no_prologue || func.attrs.variadic {
        return 0;
    }

    // Conservatively skip functions with any local `StackSlot` or `StackAllocDyn`
    // so a pointer to the caller's stack frame can never escape into a tail callee:
    if func
        .insts
        .iter()
        .any(|n| matches!(n.op, Opcode::StackSlot | Opcode::StackAllocDyn))
    {
        return 0;
    }

    let mut converted = 0usize;

    for b in 0..func.blocks.len() {
        // Find the last two live (non-tombstone) instructions in this block:
        let live: alloc::vec::Vec<_> = func.blocks[b]
            .insts
            .iter()
            .copied()
            .filter(|&v| func.insts[v.index()].op != Opcode::Tombstone)
            .collect();
        if live.len() < 2 {
            continue;
        }
        let call_val = live[live.len() - 2];
        let ret_val = live[live.len() - 1];

        let call_node = func.insts[call_val.index()];
        let ret_node = func.insts[ret_val.index()];

        if ret_node.op != Opcode::Ret
            || !matches!(call_node.op, Opcode::Call | Opcode::CallIndirect)
            || call_node.has_second_result()
            || (call_node.subop & 0x80) != 0
        {
            continue;
        }

        let ret_vals = &func.value_lists[ret_node.args[0] as usize];
        let ret_matches = if call_node.ty == Type::Void {
            ret_vals.is_empty() && func.return_types.is_empty()
        } else {
            ret_vals.len() == 1
                && ret_vals[0] == call_val
                && func.return_types.len() == 1
                && func.return_types[0] == call_node.ty
        };
        if !ret_matches {
            continue;
        }

        // Ensure all call arguments fit in hardware registers across Win64, SysV64, and AArch64
        // (at most 4 scalar/pointer arguments, no 16-byte stack-passed `I128`/`V128`):
        let call_args = &func.value_lists[call_node.args[1] as usize];
        if call_args.len() > 4
            || call_args
                .iter()
                .any(|&a| matches!(func.value_type(a), Type::I128 | Type::V128))
        {
            continue;
        }

        // Ensure `call_val` has no other uses beyond this `ret`:
        if call_node.ty != Type::Void && call_node.use_count > 1 {
            continue;
        }

        // Convert `Call` -> `TailCall` (`CallIndirect` -> `TailCallIndirect`) and remove `Ret`:
        let new_op = if call_node.op == Opcode::Call {
            Opcode::TailCall
        } else {
            Opcode::TailCallIndirect
        };
        func.insts[call_val.index()].op = new_op;
        func.insts[call_val.index()].ty = Type::Void;
        func.insts[call_val.index()].use_count = 0;
        kill_inst(func, ret_val);
        converted += 1;
    }

    if converted > 0 {
        prune_tombstones(func);
    }
    converted
}
