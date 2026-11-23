//! Dead Code Elimination (DCE), write-only/unused `StackSlot` removal, and trivial `BlockParam` cleanup.

use alloc::vec;
use alloc::vec::Vec;
use obsidian_ir::{Function, Opcode, Value};

use crate::{
    apply_value_substitutions, has_side_effects, kill_inst, prune_tombstones, recompute_use_counts,
    visit_operands,
};

/// Eliminates dead pure instructions, write-only `StackSlot`s, and trivial/unused `BlockParam`s.
/// Returns the total number of eliminated instructions/params.
pub fn eliminate_dead_code(func: &mut Function) -> usize {
    let mut removed = 0usize;

    loop {
        recompute_use_counts(func);
        let mut iter_removed = 0usize;

        // 1. Remove dead pure instructions (`use_count == 0`):
        for b in 0..func.blocks.len() {
            let insts = func.blocks[b].insts.clone();
            for inst_val in insts {
                let idx = inst_val.index();
                let node = func.insts[idx];
                if node.op == Opcode::Tombstone || has_side_effects(node.op) {
                    continue;
                }
                let second_used = node.has_second_result()
                    && idx + 1 < func.insts.len()
                    && func.insts[idx + 1].use_count > 0;
                if node.use_count == 0 && !second_used {
                    kill_inst(func, inst_val);
                    iter_removed += 1;
                }
            }
        }

        // 2. Remove unused or write-only `StackSlot`s (slots whose ONLY uses are `Store(slot, val)`):
        iter_removed += remove_write_only_stack_slots(func);

        // 3. Remove unused or trivial `BlockParam`s (on non-entry blocks `b > 0`):
        iter_removed += remove_trivial_block_params(func);

        if iter_removed == 0 {
            break;
        }
        prune_tombstones(func);
        removed += iter_removed;
    }

    recompute_use_counts(func);
    removed
}

fn remove_write_only_stack_slots(func: &mut Function) -> usize {
    let n = func.insts.len();
    let mut is_slot = vec![false; n];
    let mut only_stores = vec![true; n];
    let mut has_any_slot = false;

    for b in 0..func.blocks.len() {
        for &v in &func.blocks[b].insts {
            if func.insts[v.index()].op == Opcode::StackSlot {
                is_slot[v.index()] = true;
                has_any_slot = true;
            }
        }
    }
    if !has_any_slot {
        return 0;
    }

    for b in 0..func.blocks.len() {
        for &inst_val in &func.blocks[b].insts {
            let node = func.insts[inst_val.index()];
            if node.op == Opcode::Tombstone {
                continue;
            }
            if node.op == Opcode::Store {
                // `args[0]` is stored into; if `args[1]` is also a slot (address escapes!), mark escaped:
                if !node.has_inline_imm1() {
                    let val_op = Value(node.args[1]);
                    if is_slot.get(val_op.index()).copied().unwrap_or(false) {
                        only_stores[val_op.index()] = false;
                    }
                }
            } else {
                visit_operands(func, &node, |v| {
                    if is_slot.get(v.index()).copied().unwrap_or(false) {
                        only_stores[v.index()] = false;
                    }
                });
            }
        }
    }

    let mut removed = 0usize;
    for b in 0..func.blocks.len() {
        let insts = func.blocks[b].insts.clone();
        for inst_val in insts {
            let node = func.insts[inst_val.index()];
            if node.op == Opcode::Store {
                let ptr = Value(node.args[0]);
                if is_slot.get(ptr.index()).copied().unwrap_or(false) && only_stores[ptr.index()] {
                    kill_inst(func, inst_val);
                    removed += 1;
                }
            } else if node.op == Opcode::StackSlot && only_stores[inst_val.index()] {
                kill_inst(func, inst_val);
                removed += 1;
            }
        }
    }
    removed
}

fn remove_trivial_block_params(func: &mut Function) -> usize {
    let num_blocks = func.blocks.len();
    if num_blocks <= 1 {
        return 0;
    }

    // Collect incoming arg vectors for every block `b > 0`:
    let mut incoming: Vec<Vec<Vec<Value>>> = vec![Vec::new(); num_blocks];
    for b in 0..num_blocks {
        let Some(&last_val) = func.blocks[b].insts.last() else {
            continue;
        };
        let term = func.insts[last_val.index()];
        match term.op {
            Opcode::Br => {
                let target = term.args[0] as usize;
                if target < num_blocks {
                    incoming[target].push(func.value_lists[term.args[1] as usize].clone());
                }
            }
            Opcode::BrIf => {
                let t = &func.br_if_targets[term.args[1] as usize];
                if t.then_bb.index() < num_blocks {
                    incoming[t.then_bb.index()].push(t.then_args.clone());
                }
                if t.else_bb.index() < num_blocks {
                    incoming[t.else_bb.index()].push(t.else_args.clone());
                }
            }
            _ => {}
        }
    }

    // Mark-and-sweep ADCE liveness over SSA values so dead self-referential `BlockParam` cycles
    // (where a loop phi is only passed back to itself on a backedge) are cleanly eliminated:
    let n_insts = func.insts.len();
    let mut live_vals = vec![false; n_insts];
    let mut live_wl: Vec<Value> = Vec::new();
    let mark_live = |v: Value, live: &mut [bool], wl: &mut Vec<Value>| {
        if v.index() < live.len() && !live[v.index()] {
            live[v.index()] = true;
            wl.push(v);
        }
    };
    for b in 0..num_blocks {
        for &inst_val in &func.blocks[b].insts {
            let node = func.insts[inst_val.index()];
            if node.op == Opcode::Tombstone || !has_side_effects(node.op) {
                continue;
            }
            match node.op {
                Opcode::Br => {
                    // Edge arguments are pulled in lazily only when the target `BlockParam` is live.
                }
                Opcode::BrIf => {
                    mark_live(Value(node.args[0]), &mut live_vals, &mut live_wl);
                }
                _ => {
                    visit_operands(func, &node, |u| mark_live(u, &mut live_vals, &mut live_wl));
                }
            }
        }
    }
    while let Some(v) = live_wl.pop() {
        let node = func.insts[v.index()];
        match node.op {
            Opcode::Tombstone => {}
            Opcode::ResultProj => {
                mark_live(Value(node.args[0]), &mut live_vals, &mut live_wl);
            }
            Opcode::BlockParam => {
                let b = node.args[0] as usize;
                let p_idx = node.args[1] as usize;
                if b > 0 && b < num_blocks {
                    for edge_args in &incoming[b] {
                        if let Some(&arg_v) = edge_args.get(p_idx) {
                            mark_live(arg_v, &mut live_vals, &mut live_wl);
                        }
                    }
                }
            }
            _ => {
                visit_operands(func, &node, |u| mark_live(u, &mut live_vals, &mut live_wl));
            }
        }
    }

    let mut subst: Vec<Option<Value>> = vec![None; func.insts.len()];
    let mut remove_mask: Vec<Vec<bool>> = vec![Vec::new(); num_blocks];
    let mut removed = 0usize;

    for b in 1..num_blocks {
        let params = &func.blocks[b].params;
        if params.is_empty() {
            continue;
        }
        let mut mask = vec![false; params.len()];
        for (p_idx, &p_val) in params.iter().enumerate() {
            if func.insts[p_val.index()].use_count == 0 || !live_vals[p_val.index()] {
                mask[p_idx] = true;
                func.insts[p_val.index()].op = Opcode::Tombstone;
                removed += 1;
                continue;
            }
            // Check if all incoming values are the same single non-self value `unique_v`:
            let mut unique: Option<Value> = None;
            let mut trivial = !incoming[b].is_empty();
            for edge_args in &incoming[b] {
                let Some(&v) = edge_args.get(p_idx) else {
                    trivial = false;
                    break;
                };
                if v == p_val {
                    continue;
                }
                match unique {
                    None => unique = Some(v),
                    Some(prev) if prev == v => {}
                    Some(_) => {
                        trivial = false;
                        break;
                    }
                }
            }
            if trivial && let Some(rep) = unique {
                subst[p_val.index()] = Some(rep);
                func.insts[p_val.index()].op = Opcode::Tombstone;
                mask[p_idx] = true;
                removed += 1;
            }
        }
        remove_mask[b] = mask;
    }

    if removed == 0 {
        return 0;
    }

    // Apply substitutions before stripping param slots:
    apply_value_substitutions(func, &subst);

    // Strip removed params from `blocks[b].params` and re-index remaining params' `aux16` / `args[1]`:
    for b in 1..num_blocks {
        if remove_mask[b].is_empty() {
            continue;
        }
        let mask = &remove_mask[b];
        let mut new_params = Vec::new();
        for (i, &p) in func.blocks[b].params.iter().enumerate() {
            if !mask[i] {
                let new_i = new_params.len();
                func.insts[p.index()].aux16 = new_i as i16;
                func.insts[p.index()].args[1] = new_i as u32;
                new_params.push(p);
            }
        }
        func.blocks[b].params = new_params;
    }

    // Strip corresponding positions from every `Br` and `BrIf` edge arg list:
    for b in 0..num_blocks {
        let Some(&last_val) = func.blocks[b].insts.last() else {
            continue;
        };
        let term = func.insts[last_val.index()];
        match term.op {
            Opcode::Br => {
                let target = term.args[0] as usize;
                if target < num_blocks && !remove_mask[target].is_empty() {
                    let mask = &remove_mask[target];
                    let list = &mut func.value_lists[term.args[1] as usize];
                    let mut i = 0;
                    list.retain(|_| {
                        let keep = !mask.get(i).copied().unwrap_or(false);
                        i += 1;
                        keep
                    });
                }
            }
            Opcode::BrIf => {
                let targets = &mut func.br_if_targets[term.args[1] as usize];
                let tb = targets.then_bb.index();
                if tb < num_blocks && !remove_mask[tb].is_empty() {
                    let mask = &remove_mask[tb];
                    let mut i = 0;
                    targets.then_args.retain(|_| {
                        let keep = !mask.get(i).copied().unwrap_or(false);
                        i += 1;
                        keep
                    });
                }
                let eb = targets.else_bb.index();
                if eb < num_blocks && !remove_mask[eb].is_empty() {
                    let mask = &remove_mask[eb];
                    let mut i = 0;
                    targets.else_args.retain(|_| {
                        let keep = !mask.get(i).copied().unwrap_or(false);
                        i += 1;
                        keep
                    });
                }
            }
            _ => {}
        }
    }

    removed
}
