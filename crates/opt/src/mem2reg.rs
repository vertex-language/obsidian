//! Mem2Reg — Non-escaping scalar `StackSlot` promotion to SSA values & Basic Block Parameters.
//!
//! MIR emits a `StackSlot` (`alloca`) for every local variable. This pass identifies scalar
//! `StackSlot`s whose address never escapes (only accessed via direct offset-0 `Load`/`Store`
//! of uniform scalar type) and promotes them into pure SSA values using:
//! 1. Intra-block store-to-load forwarding & dead-store elimination.
//! 2. Full Cytron-style Iterated Dominance Frontier (IDF) Basic Block Parameter placement +
//!    dominator-tree preorder renaming.

use alloc::vec;
use alloc::vec::Vec;
use obsidian_ir::{AsmOperand, Block, BlockData, Function, InstNode, Opcode, SourceLoc, Type, Value};

use crate::cfg::DomTree;
use crate::{
    apply_value_substitutions, insert_const_in_block, kill_inst, prune_tombstones, visit_operands,
};

/// Promotes all eligible non-escaping scalar `StackSlot`s (up to 16 bytes, including `I128` and
/// `V128`) in `func` to SSA values. Splits `BrTable` critical edges when a candidate slot's
/// dominance frontier lands on a switch target so variables mutated across switches promote cleanly.
/// Returns the number of `StackSlot`s completely promoted and eliminated.
pub fn promote_stack_slots(func: &mut Function) -> usize {
    if func.blocks.is_empty() || func.insts.is_empty() {
        return 0;
    }

    let n_insts = func.insts.len();
    let mut n_blocks = func.blocks.len();

    // 1. Identify candidate scalar `StackSlot`s (<= 16 bytes) and verify none escape or have mismatched types/offsets:
    let mut is_candidate = vec![false; n_insts];
    let mut slot_ty: Vec<Option<Type>> = vec![None; n_insts];
    let mut def_blocks: Vec<Vec<usize>> = vec![Vec::new(); n_insts];
    let mut use_before_def_blocks: Vec<Vec<usize>> = vec![Vec::new(); n_insts];
    let mut has_any = false;

    for b in 0..n_blocks {
        for &v in &func.blocks[b].insts {
            let node = func.insts[v.index()];
            if node.op == Opcode::StackSlot && node.args[0] <= 16 {
                is_candidate[v.index()] = true;
                has_any = true;
            }
        }
    }
    if !has_any {
        return 0;
    }

    // Track blocks targeted by `BrTable` (split on demand if hit by a slot's IDF) and by
    // `InlineAsm` label operands (cannot carry block-parameter argument lists):
    let mut brtable_targets = vec![false; n_blocks];
    let mut asm_label_targets = vec![false; n_blocks];
    for b in 0..n_blocks {
        for &v in &func.blocks[b].insts {
            let node = func.insts[v.index()];
            if node.op == Opcode::InlineAsm {
                let asm = &func.inline_asms[node.args[0] as usize];
                for op in &asm.operands {
                    if let AsmOperand::Label(bb) = *op {
                        if bb.index() < n_blocks {
                            asm_label_targets[bb.index()] = true;
                        }
                    }
                }
            }
        }
        if let Some(&last_val) = func.blocks[b].insts.last() {
            let term = func.insts[last_val.index()];
            if term.op == Opcode::BrTable {
                let tbl = &func.br_tables[term.args[1] as usize];
                if tbl.default_bb.index() < n_blocks {
                    brtable_targets[tbl.default_bb.index()] = true;
                }
                for &(_, bb) in &tbl.cases {
                    if bb.index() < n_blocks {
                        brtable_targets[bb.index()] = true;
                    }
                }
            }
        }
    }

    // Scan every instruction to disqualify escaping, non-zero-offset, or mixed-type slots:
    for b in 0..n_blocks {
        for &inst_val in &func.blocks[b].insts {
            let node = func.insts[inst_val.index()];
            if node.op == Opcode::Tombstone {
                continue;
            }
            match node.op {
                Opcode::Load => {
                    let ptr = Value(node.args[0]);
                    if ptr.index() < n_insts && is_candidate[ptr.index()] {
                        let ok_ty = is_promotable_scalar_ty(node.ty)
                            && scalar_byte_size(node.ty) <= func.insts[ptr.index()].args[0];
                        if node.aux16 != 0 || !ok_ty {
                            is_candidate[ptr.index()] = false;
                        } else {
                            match slot_ty[ptr.index()] {
                                None => slot_ty[ptr.index()] = Some(node.ty),
                                Some(prev) if prev == node.ty => {}
                                Some(_) => is_candidate[ptr.index()] = false,
                            }
                            if !def_blocks[ptr.index()].contains(&b)
                                && !use_before_def_blocks[ptr.index()].contains(&b)
                            {
                                use_before_def_blocks[ptr.index()].push(b);
                            }
                        }
                    }
                }
                Opcode::Store => {
                    let ptr = Value(node.args[0]);
                    // If `args[1]` is a candidate slot itself, its address is being stored -> escapes!
                    if !node.has_inline_imm1() {
                        let stored_val = Value(node.args[1]);
                        if stored_val.index() < n_insts && is_candidate[stored_val.index()] {
                            is_candidate[stored_val.index()] = false;
                        }
                    }
                    if ptr.index() < n_insts && is_candidate[ptr.index()] {
                        let val_ty = if !node.has_inline_imm1() {
                            func.value_type(Value(node.args[1]))
                        } else {
                            Type::Void
                        };
                        let st_ty = if node.ty != Type::Void {
                            node.ty
                        } else {
                            val_ty
                        };
                        let ok_ty = !node.has_inline_imm1()
                            && val_ty == st_ty
                            && is_promotable_scalar_ty(st_ty)
                            && scalar_byte_size(st_ty) <= func.insts[ptr.index()].args[0];
                        if node.aux16 != 0 || !ok_ty {
                            is_candidate[ptr.index()] = false;
                        } else {
                            match slot_ty[ptr.index()] {
                                None => slot_ty[ptr.index()] = Some(st_ty),
                                Some(prev) if prev == st_ty => {}
                                Some(_) => is_candidate[ptr.index()] = false,
                            }
                            if !def_blocks[ptr.index()].contains(&b) {
                                def_blocks[ptr.index()].push(b);
                            }
                        }
                    }
                }
                _ => {
                    visit_operands(func, &node, |v| {
                        if v.index() < n_insts && is_candidate[v.index()] {
                            is_candidate[v.index()] = false;
                        }
                    });
                }
            }
        }
    }

    // Collect promotable slots (with a known scalar type) and detect any `BrTable` targets hit by IDFs:
    let mut dom = None;
    let mut df_opt = None;
    let mut need_brtable_split = vec![false; n_blocks];
    let mut any_brtable_split = false;

    // Pruned SSA IDF: compute exact backward liveness (`live_in[b]`) for each slot so
    // dead temporaries assigned inside loops never receive spurious loop-header `BlockParam`s.
    let compute_idf = |def_b: &[usize],
                       use_b: &[usize],
                       dom_tree: &DomTree,
                       df: &[Vec<usize>],
                       nb: usize,
                       asm_targets: &[bool]|
     -> Option<Vec<usize>> {
        if use_b.is_empty() {
            // Slot is never read before being written in any block -> no phis needed anywhere!
            return Some(Vec::new());
        }
        let mut has_def = vec![false; nb];
        for &db in def_b {
            if db < nb {
                has_def[db] = true;
            }
        }
        let mut live_in = vec![false; nb];
        let mut live_wl: Vec<usize> = Vec::with_capacity(use_b.len());
        for &ub in use_b {
            if ub < nb && !live_in[ub] {
                live_in[ub] = true;
                live_wl.push(ub);
            }
        }
        while let Some(b) = live_wl.pop() {
            for &p in &dom_tree.preds[b] {
                if p < nb && !has_def[p] && !live_in[p] {
                    live_in[p] = true;
                    live_wl.push(p);
                }
            }
        }

        let mut phi_blocks = vec![false; nb];
        let mut worklist: Vec<usize> = def_b.to_vec();
        let mut in_work = vec![false; nb];
        for &db in &worklist {
            in_work[db] = true;
        }
        while let Some(b) = worklist.pop() {
            for &y in &df[b] {
                if y == 0 || !live_in[y] {
                    continue;
                }
                if y < asm_targets.len() && asm_targets[y] {
                    return None;
                }
                if !phi_blocks[y] {
                    phi_blocks[y] = true;
                    if !in_work[y] {
                        in_work[y] = true;
                        worklist.push(y);
                    }
                }
            }
        }
        Some((0..nb).filter(|&b| phi_blocks[b]).collect())
    };

    let mut promoted_slots: Vec<(usize, Type, Vec<usize>)> = Vec::new();
    for idx in 0..n_insts {
        if !is_candidate[idx] {
            continue;
        }
        let Some(ty) = slot_ty[idx] else {
            // Never loaded or stored -> DCE will remove it.
            continue;
        };
        if ty == Type::Handle && (!def_blocks[idx].contains(&0) || use_before_def_blocks[idx].contains(&0)) {
            // `Type::Handle` has no zero-constant materialization, so only promote
            // handle slots whose definition in the entry block dominates all uses.
            continue;
        }
        if n_blocks == 1 || def_blocks[idx].is_empty() {
            promoted_slots.push((idx, ty, Vec::new()));
            continue;
        }
        if dom.is_none() {
            let d = DomTree::compute(func);
            let f = d.dominance_frontiers();
            dom = Some(d);
            df_opt = Some(f);
        }
        let d_ref = dom.as_ref().unwrap();
        let df = df_opt.as_ref().unwrap();
        let Some(idf_list) = compute_idf(
            &def_blocks[idx],
            &use_before_def_blocks[idx],
            d_ref,
            df,
            n_blocks,
            &asm_label_targets,
        ) else {
            continue;
        };
        for &y in &idf_list {
            if brtable_targets[y] {
                need_brtable_split[y] = true;
                any_brtable_split = true;
            }
        }
        promoted_slots.push((idx, ty, idf_list));
    }

    if promoted_slots.is_empty() {
        return 0;
    }

    // If any promoted slot's IDF landed on a `BrTable` target block, split those critical edges
    // by inserting dedicated trampoline blocks (`br target(...)`) and recompute DomTree/IDFs:
    if any_brtable_split {
        split_brtable_critical_edges(func, &need_brtable_split);
        n_blocks = func.blocks.len();
        let d = DomTree::compute(func);
        let f = d.dominance_frontiers();
        for &mut (idx, _, ref mut idf_list) in &mut promoted_slots {
            if !def_blocks[idx].is_empty() {
                *idf_list = compute_idf(
                    &def_blocks[idx],
                    &use_before_def_blocks[idx],
                    &d,
                    &f,
                    n_blocks,
                    &asm_label_targets,
                )
                .unwrap_or_default();
            }
        }
        dom = Some(d);
    }

    let dom = dom.unwrap_or_else(|| DomTree::compute(func));
    let num_promoted = promoted_slots.len();

    // Map `inst_idx -> slot_k` (`usize::MAX` if not promoted):
    let mut slot_to_k = vec![usize::MAX; n_insts];
    for (k, &(slot_idx, _, _)) in promoted_slots.iter().enumerate() {
        slot_to_k[slot_idx] = k;
    }

    // 2. Append new `BlockParam`s to every block in each slot's IDF:
    //    `block_phi_params[b]` holds `(slot_k, param_val)` in deterministic order.
    let mut block_phi_params: Vec<Vec<(usize, Value)>> = vec![Vec::new(); n_blocks];
    for (k, &(_, ty, ref idf_list)) in promoted_slots.iter().enumerate() {
        for &b in idf_list {
            let param_idx = func.blocks[b].params.len();
            let param_val = Value(func.insts.len() as u32);
            func.insts.push(InstNode {
                op: Opcode::BlockParam,
                ty,
                subop: 0,
                flags: 0,
                use_count: 0,
                aux16: param_idx as i16,
                args: [b as u32, param_idx as u32],
            });
            if !func.locs.is_empty() {
                func.locs.resize(func.insts.len(), SourceLoc::NONE);
            }
            func.blocks[b].params.push(param_val);
            block_phi_params[b].push((k, param_val));
        }
    }

    // 3. Dominator-tree preorder renaming:
    //    Maintain `def_stacks[k]` of reaching `Value` definitions for each promoted slot `k`.
    let mut def_stacks: Vec<Vec<Value>> = vec![Vec::new(); num_promoted];
    let mut zero_consts: Vec<Option<Value>> = vec![None; num_promoted];
    let mut subst: Vec<Option<Value>> = vec![None; func.insts.len()];

    rename_block(
        func,
        0,
        &dom,
        &slot_to_k,
        &promoted_slots,
        &block_phi_params,
        &mut def_stacks,
        &mut zero_consts,
        &mut subst,
    );

    // 4. Kill promoted `StackSlot` nodes, apply substitutions, and prune tombstones:
    for &(slot_idx, _, _) in &promoted_slots {
        kill_inst(func, Value(slot_idx as u32));
    }
    if subst.len() < func.insts.len() {
        subst.resize(func.insts.len(), None);
    }
    apply_value_substitutions(func, &subst);
    prune_tombstones(func);

    num_promoted
}

#[allow(clippy::too_many_arguments)]
fn rename_block(
    func: &mut Function,
    b: usize,
    dom: &DomTree,
    slot_to_k: &[usize],
    promoted_slots: &[(usize, Type, Vec<usize>)],
    block_phi_params: &[Vec<(usize, Value)>],
    def_stacks: &mut [Vec<Value>],
    zero_consts: &mut [Option<Value>],
    subst: &mut Vec<Option<Value>>,
) {
    let saved_depths: Vec<usize> = def_stacks.iter().map(|s| s.len()).collect();

    // Push any new BlockParams created for this block:
    for &(k, param_val) in &block_phi_params[b] {
        def_stacks[k].push(param_val);
    }

    let get_reaching = |func: &mut Function,
                        k: usize,
                        def_stacks: &[Vec<Value>],
                        zero_consts: &mut [Option<Value>]|
     -> Value {
        if let Some(&v) = def_stacks[k].last() {
            return v;
        }
        if let Some(z) = zero_consts[k] {
            return z;
        }
        let ty = promoted_slots[k].1;
        let z = insert_const_in_block(func, Block::ENTRY, ty, 0);
        zero_consts[k] = Some(z);
        z
    };

    // Walk instructions in block `b`:
    let inst_list: Vec<Value> = func.blocks[b].insts.clone();
    for inst_val in inst_list {
        let idx = inst_val.index();
        let node = func.insts[idx];
        match node.op {
            Opcode::Load => {
                let ptr = Value(node.args[0]);
                if ptr.index() < slot_to_k.len() {
                    let k = slot_to_k[ptr.index()];
                    if k != usize::MAX {
                        let reaching = get_reaching(func, k, def_stacks, zero_consts);
                        if subst.len() <= idx {
                            subst.resize(idx + 1, None);
                        }
                        subst[idx] = Some(reaching);
                        kill_inst(func, inst_val);
                    }
                }
            }
            Opcode::Store => {
                let ptr = Value(node.args[0]);
                if ptr.index() < slot_to_k.len() {
                    let k = slot_to_k[ptr.index()];
                    if k != usize::MAX {
                        let mut stored = Value(node.args[1]);
                        // Follow immediate substitutions in case `stored` came from an already-promoted load:
                        let mut hops = 0;
                        while hops < 16 {
                            if let Some(Some(next)) = subst.get(stored.index()) {
                                stored = *next;
                                hops += 1;
                            } else {
                                break;
                            }
                        }
                        def_stacks[k].push(stored);
                        kill_inst(func, inst_val);
                    }
                }
            }
            _ => {}
        }
    }

    // Populate outgoing CFG edge arguments for successor blocks that received new BlockParams:
    if let Some(&last_val) = func.blocks[b].insts.last() {
        let term = func.insts[last_val.index()];
        match term.op {
            Opcode::Br => {
                let target = term.args[0] as usize;
                let list_idx = term.args[1] as usize;
                if target < block_phi_params.len() && !block_phi_params[target].is_empty() {
                    let mut extra = Vec::with_capacity(block_phi_params[target].len());
                    for &(k, _) in &block_phi_params[target] {
                        extra.push(get_reaching(func, k, def_stacks, zero_consts));
                    }
                    func.value_lists[list_idx].extend(extra);
                }
            }
            Opcode::BrIf => {
                let t_idx = term.args[1] as usize;
                let then_bb = func.br_if_targets[t_idx].then_bb.index();
                let else_bb = func.br_if_targets[t_idx].else_bb.index();
                if then_bb < block_phi_params.len() && !block_phi_params[then_bb].is_empty() {
                    let mut extra = Vec::with_capacity(block_phi_params[then_bb].len());
                    for &(k, _) in &block_phi_params[then_bb] {
                        extra.push(get_reaching(func, k, def_stacks, zero_consts));
                    }
                    func.br_if_targets[t_idx].then_args.extend(extra);
                }
                if else_bb < block_phi_params.len() && !block_phi_params[else_bb].is_empty() {
                    let mut extra = Vec::with_capacity(block_phi_params[else_bb].len());
                    for &(k, _) in &block_phi_params[else_bb] {
                        extra.push(get_reaching(func, k, def_stacks, zero_consts));
                    }
                    func.br_if_targets[t_idx].else_args.extend(extra);
                }
            }
            Opcode::CallUnwind => {
                let u_idx = term.args[1] as usize;
                let normal_bb = func.call_unwinds[u_idx].normal_bb.index();
                let unwind_bb = func.call_unwinds[u_idx].unwind_bb.index();
                if normal_bb < block_phi_params.len() && !block_phi_params[normal_bb].is_empty() {
                    let mut extra = Vec::with_capacity(block_phi_params[normal_bb].len());
                    for &(k, _) in &block_phi_params[normal_bb] {
                        extra.push(get_reaching(func, k, def_stacks, zero_consts));
                    }
                    func.call_unwinds[u_idx].normal_args.extend(extra);
                }
                if unwind_bb < block_phi_params.len() && !block_phi_params[unwind_bb].is_empty() {
                    let mut extra = Vec::with_capacity(block_phi_params[unwind_bb].len());
                    for &(k, _) in &block_phi_params[unwind_bb] {
                        extra.push(get_reaching(func, k, def_stacks, zero_consts));
                    }
                    func.call_unwinds[u_idx].unwind_args.extend(extra);
                }
            }
            _ => {}
        }
    }

    // Recurse on dominator-tree children:
    for &child in &dom.children[b] {
        rename_block(
            func,
            child,
            dom,
            slot_to_k,
            promoted_slots,
            block_phi_params,
            def_stacks,
            zero_consts,
            subst,
        );
    }

    // Restore stacks on exit from `b`:
    for (k, &depth) in saved_depths.iter().enumerate() {
        def_stacks[k].truncate(depth);
    }
}

/// Splits every `BrTable` edge `b -> y` where `need_split[y]` is `true` by inserting a single
/// trampoline block `b_split: br y()` per distinct `(b, y)` pair.
fn split_brtable_critical_edges(func: &mut Function, need_split: &[bool]) {
    let orig_n_blocks = func.blocks.len();
    for b in 0..orig_n_blocks {
        let Some(&last_val) = func.blocks[b].insts.last() else {
            continue;
        };
        let term = func.insts[last_val.index()];
        if term.op != Opcode::BrTable {
            continue;
        }
        let tbl_idx = term.args[1] as usize;
        // Collect distinct targets in this BrTable that need edge splitting:
        let mut split_map: Vec<(usize, Block)> = Vec::new();
        let def_idx = func.br_tables[tbl_idx].default_bb.index();
        if def_idx < need_split.len() && need_split[def_idx] {
            split_map.push((def_idx, Block(0)));
        }
        for &(_, case_bb) in &func.br_tables[tbl_idx].cases {
            let c_idx = case_bb.index();
            if c_idx < need_split.len()
                && need_split[c_idx]
                && !split_map.iter().any(|&(t, _)| t == c_idx)
            {
                split_map.push((c_idx, Block(0)));
            }
        }
        if split_map.is_empty() {
            continue;
        }
        // Allocate one trampoline block per distinct target `y`:
        for entry in &mut split_map {
            let target_y = entry.0;
            let list_idx = func.value_lists.len() as u32;
            func.value_lists.push(Vec::new());
            let br_val = Value(func.insts.len() as u32);
            func.insts.push(InstNode {
                op: Opcode::Br,
                ty: Type::Void,
                subop: 0,
                flags: 0,
                use_count: 0,
                aux16: 0,
                args: [target_y as u32, list_idx],
            });
            if !func.locs.is_empty() {
                func.locs.push(SourceLoc::NONE);
            }
            let new_bb = Block(func.blocks.len() as u32);
            func.blocks.push(BlockData {
                name: alloc::string::String::new(),
                params: Vec::new(),
                insts: vec![br_val],
                unroll_hint: 0,
            });
            entry.1 = new_bb;
        }
        // Rewrite `default_bb` and `cases` in `func.br_tables[tbl_idx]`:
        let tbl = &mut func.br_tables[tbl_idx];
        if let Some(&(_, new_bb)) = split_map.iter().find(|&&(t, _)| t == tbl.default_bb.index()) {
            tbl.default_bb = new_bb;
        }
        for (_, case_bb) in &mut tbl.cases {
            if let Some(&(_, new_bb)) = split_map.iter().find(|&&(t, _)| t == case_bb.index()) {
                *case_bb = new_bb;
            }
        }
    }
}

#[inline]
const fn is_promotable_scalar_ty(ty: Type) -> bool {
    matches!(
        ty,
        Type::I1
            | Type::I8
            | Type::I16
            | Type::I32
            | Type::I64
            | Type::I128
            | Type::F16
            | Type::Bf16
            | Type::F32
            | Type::F64
            | Type::V32
            | Type::V64
            | Type::V128
            | Type::Ptr
            | Type::Handle
    )
}

#[inline]
const fn scalar_byte_size(ty: Type) -> u32 {
    match ty {
        Type::I1 | Type::I8 => 1,
        Type::I16 | Type::F16 | Type::Bf16 => 2,
        Type::I32 | Type::F32 | Type::V32 => 4,
        Type::I64 | Type::F64 | Type::V64 | Type::Ptr => 8,
        Type::I128 | Type::V128 => 16,
        Type::Void | Type::Handle => 0,
    }
}
