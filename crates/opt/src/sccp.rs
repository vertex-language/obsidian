//! Sparse Conditional Constant Propagation (Wegman-Zadeck SCCP).
//!
//! Simultaneously discovers unreachable CFG edges and propagates constant bit-patterns
//! across Basic Block Parameters (`BlockParam`), `Select`, and all constant-foldable
//! instructions, folding conditional `BrIf` and `BrTable` terminators into unconditional
//! `Br` jumps when their conditions/scrutinees prove constant.

use alloc::vec;
use alloc::vec::Vec;
use obsidian_ir::{Function, InstNode, Opcode, SourceLoc, Type, Value};

use crate::simplify::try_fold_const_with;
use crate::{
    apply_value_substitutions, has_side_effects, prune_tombstones, rewrite_as_const, visit_operands,
};

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum Lattice {
    /// Unvisited / unknown (optimistically constant until proven otherwise).
    Top,
    /// Proven single constant bit-pattern.
    Const(u64),
    /// Runtime-varying or conflicting constants.
    Overdefined,
}

impl Lattice {
    #[inline]
    fn meet(self, other: Self) -> Self {
        match (self, other) {
            (Lattice::Top, x) | (x, Lattice::Top) => x,
            (Lattice::Const(a), Lattice::Const(b)) if a == b => Lattice::Const(a),
            _ => Lattice::Overdefined,
        }
    }
}

/// Runs Sparse Conditional Constant Propagation on `func`.
/// Returns the number of instructions/block-params/branches simplified.
pub fn propagate_constants(func: &mut Function) -> usize {
    let num_blocks = func.blocks.len();
    let num_insts = func.insts.len();
    if num_blocks == 0 || num_insts == 0 {
        return 0;
    }

    // Build reverse SSA def -> users map (each user is `(block_idx, inst_val)`),
    // and collect block-param incoming edge descriptors `(from_bb, to_bb, arg_list_idx)`.
    let mut users: Vec<Vec<(usize, Value)>> = vec![Vec::new(); num_insts];
    for b in 0..num_blocks {
        for &inst_val in &func.blocks[b].insts {
            let node = func.insts[inst_val.index()];
            if node.op == Opcode::Tombstone {
                continue;
            }
            visit_operands(func, &node, |v| {
                if v.index() < num_insts {
                    users[v.index()].push((b, inst_val));
                }
            });
        }
    }

    // Map each `BlockParam` value to `(block_idx, param_pos)` for fast edge evaluation:
    let mut param_owner: Vec<Option<(usize, usize)>> = vec![None; num_insts];
    for b in 0..num_blocks {
        for (pos, &p) in func.blocks[b].params.iter().enumerate() {
            if p.index() < num_insts {
                param_owner[p.index()] = Some((b, pos));
            }
        }
    }

    let mut lattice = vec![Lattice::Top; num_insts];
    let mut block_reachable = vec![false; num_blocks];
    // Track executable edges `(from_bb, to_bb, edge_kind)` to avoid infinite re-queueing:
    // `edge_tag` distinguishes duplicate edges from the same `from_bb` to `to_bb`
    // (e.g., `br_if cond, bb1(%a), bb1(%b)` where then/else carry different args!).
    let mut exec_edges: Vec<(usize, usize, u32)> = Vec::new();
    let mut cfg_worklist: Vec<(usize, usize, u32)> = Vec::new();
    let mut ssa_worklist: Vec<Value> = Vec::new();

    // Seed entry block `Block(0)`: all entry function parameters are `Overdefined` (caller-provided).
    block_reachable[0] = true;
    for &p in &func.blocks[0].params {
        if p.index() < num_insts {
            lattice[p.index()] = Lattice::Overdefined;
        }
    }

    // Evaluate all instructions in entry block `0`:
    eval_block(
        func,
        0,
        &mut lattice,
        &mut exec_edges,
        &mut cfg_worklist,
        &mut ssa_worklist,
    );

    // Fixpoint loop over CFG & SSA worklists:
    while !cfg_worklist.is_empty() || !ssa_worklist.is_empty() {
        while let Some((from_bb, to_bb, tag)) = cfg_worklist.pop() {
            // Transfer block arguments along `(from_bb -> to_bb, tag)` into `to_bb.params`:
            let args = edge_args(func, from_bb, tag);
            let params = &func.blocks[to_bb].params;
            for (pos, &p_val) in params.iter().enumerate() {
                if let Some(&arg_val) = args.get(pos) {
                    let arg_lat = if arg_val.index() < num_insts {
                        lattice[arg_val.index()]
                    } else {
                        Lattice::Overdefined
                    };
                    let old = lattice[p_val.index()];
                    let merged = old.meet(arg_lat);
                    if merged != old {
                        lattice[p_val.index()] = merged;
                        ssa_worklist.push(p_val);
                    }
                }
            }

            if !block_reachable[to_bb] {
                block_reachable[to_bb] = true;
                eval_block(
                    func,
                    to_bb,
                    &mut lattice,
                    &mut exec_edges,
                    &mut cfg_worklist,
                    &mut ssa_worklist,
                );
            }
        }

        while let Some(changed_val) = ssa_worklist.pop() {
            for &(user_bb, user_inst) in &users[changed_val.index()] {
                if !block_reachable[user_bb] {
                    continue;
                }
                let node = func.insts[user_inst.index()];
                match node.op {
                    Opcode::Br | Opcode::BrIf | Opcode::BrTable => {
                        eval_terminator(
                            func,
                            user_bb,
                            &node,
                            &lattice,
                            &mut exec_edges,
                            &mut cfg_worklist,
                        );
                        // Also re-propagate block args along already-executable outgoing edges
                        // from `user_bb` (since `changed_val` may be a block arg on an already-live edge!):
                        propagate_live_outgoing_args(
                            func,
                            user_bb,
                            &exec_edges,
                            &mut lattice,
                            &mut ssa_worklist,
                        );
                    }
                    _ => {
                        eval_inst(func, user_inst, &mut lattice, &mut ssa_worklist);
                    }
                }
            }
        }
    }

    // Materialize proven constants and fold proven constant terminators:
    let mut changes = 0usize;
    let mut subst: Vec<Option<Value>> = vec![None; func.insts.len()];
    let mut has_subst = false;

    // 1. Rewrite pure non-const instructions in reachable blocks that proved `Const(bits)`:
    for b in 0..num_blocks {
        if !block_reachable[b] {
            continue;
        }
        let insts = func.blocks[b].insts.clone();
        for inst_val in insts {
            let idx = inst_val.index();
            let node = func.insts[idx];
            if node.op == Opcode::Tombstone
                || node.op == Opcode::Const
                || node.ty == Type::Void
                || node.has_second_result()
                || has_side_effects(node.op)
            {
                continue;
            }
            if matches!(node.ty, Type::V32 | Type::V64 | Type::V128 | Type::I128 | Type::Handle) {
                continue;
            }
            if let Lattice::Const(bits) = lattice[idx] {
                rewrite_as_const(func, inst_val, node.ty, bits);
                changes += 1;
            }
        }

        // 2. Fold `BrIf` / `BrTable` terminators whose condition/scrutinee proved `Const`:
        if let Some(&term_val) = func.blocks[b].insts.last() {
            let term = func.insts[term_val.index()];
            match term.op {
                Opcode::BrIf => {
                    let cond = Value(term.args[0]);
                    if let Lattice::Const(c) = lattice[cond.index()] {
                        let t = func.br_if_targets[term.args[1] as usize].clone();
                        let (dst_bb, dst_args) = if c != 0 {
                            (t.then_bb, t.then_args)
                        } else {
                            (t.else_bb, t.else_args)
                        };
                        let list_idx = func.value_lists.len() as u32;
                        func.value_lists.push(dst_args);
                        func.insts[term_val.index()] = InstNode {
                            op: Opcode::Br,
                            ty: Type::Void,
                            subop: 0,
                            flags: 0,
                            use_count: 0,
                            aux16: 0,
                            args: [dst_bb.0, list_idx],
                        };
                        changes += 1;
                    }
                }
                Opcode::BrTable => {
                    let scrut = Value(term.args[0]);
                    if let Lattice::Const(c) = lattice[scrut.index()] {
                        let tbl = func.br_tables[term.args[1] as usize].clone();
                        let dst_bb = tbl
                            .cases
                            .iter()
                            .find(|&&(k, _)| k == c)
                            .map(|&(_, bb)| bb)
                            .unwrap_or(tbl.default_bb);
                        let list_idx = func.value_lists.len() as u32;
                        func.value_lists.push(Vec::new());
                        func.insts[term_val.index()] = InstNode {
                            op: Opcode::Br,
                            ty: Type::Void,
                            subop: 0,
                            flags: 0,
                            use_count: 0,
                            aux16: 0,
                            args: [dst_bb.0, list_idx],
                        };
                        changes += 1;
                    }
                }
                _ => {}
            }
        }
    }

    // 3. Replace non-entry `BlockParam`s that proved `Const(bits)` with a materialized `Const`
    //    at the start of their owning block (DCE will clean up the unused param):
    for b in 1..num_blocks {
        if !block_reachable[b] {
            continue;
        }
        let params = func.blocks[b].params.clone();
        for p_val in params {
            if p_val.index() >= num_insts {
                continue;
            }
            let ty = func.insts[p_val.index()].ty;
            if matches!(ty, Type::Void | Type::V32 | Type::V64 | Type::V128 | Type::I128 | Type::Handle) {
                continue;
            }
            if let Lattice::Const(bits) = lattice[p_val.index()] {
                let new_val = Value(func.insts.len() as u32);
                func.insts.push(InstNode {
                    op: Opcode::Tombstone,
                    ty: Type::Void,
                    subop: 0,
                    flags: 0,
                    use_count: 0,
                    aux16: 0,
                    args: [0, 0],
                });
                if func.locs.len() < func.insts.len() {
                    func.locs.resize(func.insts.len(), SourceLoc::NONE);
                }
                rewrite_as_const(func, new_val, ty, bits);
                func.blocks[b].insts.insert(0, new_val);
                subst.resize(func.insts.len(), None);
                subst[p_val.index()] = Some(new_val);
                has_subst = true;
                changes += 1;
            }
        }
    }

    let _ = param_owner;
    if has_subst {
        apply_value_substitutions(func, &subst);
        prune_tombstones(func);
    }

    changes
}

fn eval_block(
    func: &Function,
    b: usize,
    lattice: &mut [Lattice],
    exec_edges: &mut Vec<(usize, usize, u32)>,
    cfg_worklist: &mut Vec<(usize, usize, u32)>,
    ssa_worklist: &mut Vec<Value>,
) {
    for &inst_val in &func.blocks[b].insts {
        let node = func.insts[inst_val.index()];
        match node.op {
            Opcode::Tombstone => {}
            Opcode::Br | Opcode::BrIf | Opcode::BrTable | Opcode::CallUnwind => {
                if node.op == Opcode::CallUnwind {
                    eval_inst(func, inst_val, lattice, ssa_worklist);
                }
                eval_terminator(func, b, &node, lattice, exec_edges, cfg_worklist);
            }
            _ => {
                eval_inst(func, inst_val, lattice, ssa_worklist);
            }
        }
    }
}

fn eval_inst(
    func: &Function,
    inst_val: Value,
    lattice: &mut [Lattice],
    ssa_worklist: &mut Vec<Value>,
) {
    let idx = inst_val.index();
    let node = func.insts[idx];
    if node.op == Opcode::Tombstone || node.ty == Type::Void {
        return;
    }

    let new_lat = if node.op == Opcode::Const {
        match func.const_bits(inst_val) {
            Some(bits) => Lattice::Const(bits),
            None => Lattice::Overdefined,
        }
    } else if node.op == Opcode::Select {
        let cond_v = Value(node.aux16 as u16 as u32);
        let t_v = Value(node.args[0]);
        let f_v = Value(node.args[1]);
        match lattice.get(cond_v.index()).copied().unwrap_or(Lattice::Overdefined) {
            Lattice::Top => Lattice::Top,
            Lattice::Const(c) => {
                let chosen = if c != 0 { t_v } else { f_v };
                lattice.get(chosen.index()).copied().unwrap_or(Lattice::Overdefined)
            }
            Lattice::Overdefined => {
                let tl = lattice.get(t_v.index()).copied().unwrap_or(Lattice::Overdefined);
                let fl = lattice.get(f_v.index()).copied().unwrap_or(Lattice::Overdefined);
                tl.meet(fl)
            }
        }
    } else if has_side_effects(node.op)
        || node.has_second_result()
        || matches!(node.ty, Type::V32 | Type::V64 | Type::V128 | Type::I128 | Type::Handle)
        || (node.op == Opcode::ICmp && func.value_type(Value(node.args[0])) == Type::I128)
    {
        Lattice::Overdefined
    } else {
        // Check if any operand is Overdefined or still Top:
        let mut any_overdef = false;
        let mut any_top = false;
        visit_operands(func, &node, |v| {
            match lattice.get(v.index()).copied().unwrap_or(Lattice::Overdefined) {
                Lattice::Overdefined => any_overdef = true,
                Lattice::Top => any_top = true,
                Lattice::Const(_) => {}
            }
        });
        if any_overdef {
            Lattice::Overdefined
        } else if any_top {
            Lattice::Top
        } else if let Some(bits) = try_fold_const_with(func, &node, |v| {
            match lattice.get(v.index()).copied() {
                Some(Lattice::Const(c)) => Some(c),
                _ => None,
            }
        }) {
            Lattice::Const(bits)
        } else {
            Lattice::Overdefined
        }
    };

    let old = lattice[idx];
    let merged = old.meet(new_lat);
    if merged != old {
        lattice[idx] = merged;
        ssa_worklist.push(inst_val);
    }

    // If `node` has a secondary result projection (`idx + 1`), mark it Overdefined too:
    if node.has_second_result() && idx + 1 < lattice.len() {
        let old2 = lattice[idx + 1];
        if old2 != Lattice::Overdefined {
            lattice[idx + 1] = Lattice::Overdefined;
            ssa_worklist.push(Value((idx + 1) as u32));
        }
    }
}

fn mark_edge_executable(
    from_bb: usize,
    to_bb: usize,
    tag: u32,
    exec_edges: &mut Vec<(usize, usize, u32)>,
    cfg_worklist: &mut Vec<(usize, usize, u32)>,
) {
    let key = (from_bb, to_bb, tag);
    if !exec_edges.contains(&key) {
        exec_edges.push(key);
        cfg_worklist.push(key);
    }
}

fn eval_terminator(
    func: &Function,
    b: usize,
    node: &InstNode,
    lattice: &[Lattice],
    exec_edges: &mut Vec<(usize, usize, u32)>,
    cfg_worklist: &mut Vec<(usize, usize, u32)>,
) {
    match node.op {
        Opcode::Br => {
            let dst = node.args[0] as usize;
            if dst < func.blocks.len() {
                mark_edge_executable(b, dst, 0, exec_edges, cfg_worklist);
            }
        }
        Opcode::BrIf => {
            let cond = Value(node.args[0]);
            let t = &func.br_if_targets[node.args[1] as usize];
            match lattice.get(cond.index()).copied().unwrap_or(Lattice::Overdefined) {
                Lattice::Top => {}
                Lattice::Const(c) => {
                    if c != 0 {
                        mark_edge_executable(b, t.then_bb.index(), 1, exec_edges, cfg_worklist);
                    } else {
                        mark_edge_executable(b, t.else_bb.index(), 2, exec_edges, cfg_worklist);
                    }
                }
                Lattice::Overdefined => {
                    mark_edge_executable(b, t.then_bb.index(), 1, exec_edges, cfg_worklist);
                    mark_edge_executable(b, t.else_bb.index(), 2, exec_edges, cfg_worklist);
                }
            }
        }
        Opcode::BrTable => {
            let scrut = Value(node.args[0]);
            let tbl = &func.br_tables[node.args[1] as usize];
            match lattice.get(scrut.index()).copied().unwrap_or(Lattice::Overdefined) {
                Lattice::Top => {}
                Lattice::Const(c) => {
                    if let Some((ci, &(_, bb))) =
                        tbl.cases.iter().enumerate().find(|&(_, &(k, _))| k == c)
                    {
                        mark_edge_executable(b, bb.index(), 10 + (ci as u32), exec_edges, cfg_worklist);
                    } else {
                        mark_edge_executable(b, tbl.default_bb.index(), 9, exec_edges, cfg_worklist);
                    }
                }
                Lattice::Overdefined => {
                    mark_edge_executable(b, tbl.default_bb.index(), 9, exec_edges, cfg_worklist);
                    for (ci, &(_, bb)) in tbl.cases.iter().enumerate() {
                        mark_edge_executable(b, bb.index(), 10 + (ci as u32), exec_edges, cfg_worklist);
                    }
                }
            }
        }
        Opcode::CallUnwind => {
            let u = &func.call_unwinds[node.args[1] as usize];
            mark_edge_executable(b, u.normal_bb.index(), 3, exec_edges, cfg_worklist);
            mark_edge_executable(b, u.unwind_bb.index(), 4, exec_edges, cfg_worklist);
        }
        _ => {}
    }
}

fn edge_args(func: &Function, from_bb: usize, tag: u32) -> &[Value] {
    let Some(&term_val) = func.blocks[from_bb].insts.last() else {
        return &[];
    };
    let term = &func.insts[term_val.index()];
    match (term.op, tag) {
        (Opcode::Br, 0) => &func.value_lists[term.args[1] as usize],
        (Opcode::BrIf, 1) => &func.br_if_targets[term.args[1] as usize].then_args,
        (Opcode::BrIf, 2) => &func.br_if_targets[term.args[1] as usize].else_args,
        (Opcode::CallUnwind, 3) => &func.call_unwinds[term.args[1] as usize].normal_args,
        (Opcode::CallUnwind, 4) => &func.call_unwinds[term.args[1] as usize].unwind_args,
        _ => &[],
    }
}

fn propagate_live_outgoing_args(
    func: &Function,
    from_bb: usize,
    exec_edges: &[(usize, usize, u32)],
    lattice: &mut [Lattice],
    ssa_worklist: &mut Vec<Value>,
) {
    let num_insts = lattice.len();
    for &(f, to_bb, tag) in exec_edges {
        if f != from_bb {
            continue;
        }
        let args = edge_args(func, from_bb, tag);
        for (pos, &p_val) in func.blocks[to_bb].params.iter().enumerate() {
            if let Some(&arg_val) = args.get(pos) {
                let arg_lat = if arg_val.index() < num_insts {
                    lattice[arg_val.index()]
                } else {
                    Lattice::Overdefined
                };
                let old = lattice[p_val.index()];
                let merged = old.meet(arg_lat);
                if merged != old {
                    lattice[p_val.index()] = merged;
                    ssa_worklist.push(p_val);
                }
            }
        }
    }
}
