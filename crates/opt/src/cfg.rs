//! CFG analysis (predecessors, successors, Cooper-Harvey-Kennedy dominator tree, dominance
//! frontiers) and CFG simplification (constant branches, jump threading, linear block merging,
//! unreachable pruning, and RPO reordering).

use alloc::vec;
use alloc::vec::Vec;
use obsidian_ir::{Block, BranchHint, Function, InstNode, Opcode, Type, Value};

use crate::{apply_value_substitutions, kill_inst, prune_tombstones};

/// CFG adjacency and dominator tree for a [`Function`].
pub struct DomTree {
    pub num_blocks: usize,
    pub preds: Vec<Vec<usize>>,
    pub succs: Vec<Vec<usize>>,
    /// Immediate dominator for each reachable block (`idom[0] == 0`; `usize::MAX` if unreachable).
    pub idom: Vec<usize>,
    /// Dominator tree children in block order.
    pub children: Vec<Vec<usize>>,
    /// Reverse postorder traversal of reachable blocks (`rpo[0] == 0`).
    pub rpo: Vec<usize>,
    /// RPO index for each block (`usize::MAX` if unreachable).
    pub rpo_num: Vec<usize>,
}

impl DomTree {
    /// Computes CFG edges, RPO numbering, and exact immediate dominators (Cooper-Harvey-Kennedy).
    pub fn compute(func: &Function) -> Self {
        let n = func.blocks.len();
        let mut succs = vec![Vec::new(); n];
        let mut preds = vec![Vec::new(); n];

        for b in 0..n {
            let s = block_successors(func, b);
            for &target in &s {
                if target < n {
                    if !succs[b].contains(&target) {
                        succs[b].push(target);
                    }
                    if !preds[target].contains(&b) {
                        preds[target].push(b);
                    }
                }
            }
        }

        // Iterative DFS postorder from Block(0):
        let mut visited = vec![false; n];
        let mut postorder = Vec::with_capacity(n);
        if n > 0 {
            let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
            visited[0] = true;
            while let Some((u, next_i)) = stack.pop() {
                if next_i < succs[u].len() {
                    stack.push((u, next_i + 1));
                    let v = succs[u][next_i];
                    if !visited[v] {
                        visited[v] = true;
                        stack.push((v, 0));
                    }
                } else {
                    postorder.push(u);
                }
            }
        }

        let mut rpo = postorder;
        rpo.reverse();
        let mut rpo_num = vec![usize::MAX; n];
        for (pos, &b) in rpo.iter().enumerate() {
            rpo_num[b] = pos;
        }

        // Cooper-Harvey-Kennedy iterative dominator algorithm:
        let mut idom = vec![usize::MAX; n];
        if n > 0 {
            idom[0] = 0;
        }
        let mut changed = true;
        while changed {
            changed = false;
            for &b in rpo.iter().skip(1) {
                let mut new_idom = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] != usize::MAX {
                        new_idom = p;
                        break;
                    }
                }
                if new_idom == usize::MAX {
                    continue;
                }
                for &p in &preds[b] {
                    if p != new_idom && idom[p] != usize::MAX {
                        new_idom = intersect(&idom, &rpo_num, p, new_idom);
                    }
                }
                if idom[b] != new_idom {
                    idom[b] = new_idom;
                    changed = true;
                }
            }
        }

        let mut children = vec![Vec::new(); n];
        for &b in rpo.iter().skip(1) {
            let parent = idom[b];
            if parent != usize::MAX && parent != b {
                children[parent].push(b);
            }
        }

        Self {
            num_blocks: n,
            preds,
            succs,
            idom,
            children,
            rpo,
            rpo_num,
        }
    }

    /// Returns `true` if block `a` dominates block `b` (`a` is on every path from entry to `b`).
    pub fn dominates(&self, a: usize, mut b: usize) -> bool {
        if a >= self.num_blocks || b >= self.num_blocks {
            return false;
        }
        if self.idom[a] == usize::MAX || self.idom[b] == usize::MAX {
            return false;
        }
        while b != a {
            let parent = self.idom[b];
            if parent == usize::MAX || parent == b {
                return false;
            }
            b = parent;
        }
        true
    }

    /// Computes the Dominance Frontier `df[b]` for every block `b`.
    pub fn dominance_frontiers(&self) -> Vec<Vec<usize>> {
        let mut df = vec![Vec::new(); self.num_blocks];
        for &b in &self.rpo {
            if self.preds[b].len() < 2 {
                continue;
            }
            for &p in &self.preds[b] {
                if self.idom[p] == usize::MAX {
                    continue;
                }
                let mut runner = p;
                while runner != self.idom[b] && runner != usize::MAX {
                    if !df[runner].contains(&b) {
                        df[runner].push(b);
                    }
                    if runner == self.idom[runner] {
                        break;
                    }
                    runner = self.idom[runner];
                }
            }
        }
        df
    }
}

fn intersect(idom: &[usize], rpo_num: &[usize], mut b1: usize, mut b2: usize) -> usize {
    while b1 != b2 {
        while rpo_num[b1] > rpo_num[b2] {
            b1 = idom[b1];
        }
        while rpo_num[b2] > rpo_num[b1] {
            b2 = idom[b2];
        }
    }
    b1
}

/// Returns the list of target block indices reachable from `block_idx`'s terminator.
pub fn block_successors(func: &Function, block_idx: usize) -> Vec<usize> {
    let Some(&last_val) = func.blocks[block_idx].insts.last() else {
        return Vec::new();
    };
    let term = func.insts[last_val.index()];
    match term.op {
        Opcode::Br => vec![term.args[0] as usize],
        Opcode::BrIf => {
            let t = &func.br_if_targets[term.args[1] as usize];
            vec![t.then_bb.index(), t.else_bb.index()]
        }
        Opcode::BrTable => {
            let tbl = &func.br_tables[term.args[1] as usize];
            let mut out = Vec::with_capacity(tbl.cases.len() + 1);
            out.push(tbl.default_bb.index());
            for &(_, bb) in &tbl.cases {
                out.push(bb.index());
            }
            out
        }
        Opcode::CallUnwind => {
            let u = &func.call_unwinds[term.args[1] as usize];
            vec![u.normal_bb.index(), u.unwind_bb.index()]
        }
        _ => Vec::new(),
    }
}

/// Simplifies the CFG of `func`, returning the number of blocks removed/merged.
pub fn simplify_cfg(func: &mut Function) -> usize {
    if func.blocks.is_empty() {
        return 0;
    }
    let orig_blocks = func.blocks.len();

    // 1. Fold constant `BrIf` and `BrTable` terminators into unconditional `Br`:
    fold_constant_branches(func);

    // 2. Thread jumps through trivial empty blocks (`bb(): br target(args)` with no params):
    thread_empty_blocks(func);

    // 3. Merge single-predecessor / single-successor linear blocks (`A -> B`):
    merge_linear_blocks(func);

    // 4. Prune unreachable blocks & reorder remaining blocks into Reverse Postorder (RPO)
    //    so `idom[b] < b` for every reachable block `b > 0`:
    prune_and_reorder_rpo(func);

    orig_blocks.saturating_sub(func.blocks.len())
}

fn fold_constant_branches(func: &mut Function) {
    for b in 0..func.blocks.len() {
        let Some(&last_val) = func.blocks[b].insts.last() else {
            continue;
        };
        let term = func.insts[last_val.index()];
        match term.op {
            Opcode::BrIf => {
                let cond_val = Value(term.args[0]);
                let targets = func.br_if_targets[term.args[1] as usize].clone();
                if let Some(bits) = func.const_bits(cond_val) {
                    let (target_bb, args) = if bits != 0 {
                        (targets.then_bb, targets.then_args)
                    } else {
                        (targets.else_bb, targets.else_args)
                    };
                    let list_idx = func.value_lists.len() as u32;
                    func.value_lists.push(args);
                    func.insts[last_val.index()] = InstNode {
                        op: Opcode::Br,
                        ty: Type::Void,
                        subop: 0,
                        flags: 0,
                        use_count: 0,
                        aux16: 0,
                        args: [target_bb.0, list_idx],
                    };
                } else if targets.then_bb == targets.else_bb && targets.then_args == targets.else_args
                {
                    let list_idx = func.value_lists.len() as u32;
                    func.value_lists.push(targets.then_args);
                    func.insts[last_val.index()] = InstNode {
                        op: Opcode::Br,
                        ty: Type::Void,
                        subop: 0,
                        flags: 0,
                        use_count: 0,
                        aux16: 0,
                        args: [targets.then_bb.0, list_idx],
                    };
                }
            }
            Opcode::BrTable => {
                let idx_val = Value(term.args[0]);
                if let Some(bits) = func.const_bits(idx_val) {
                    let tbl = &func.br_tables[term.args[1] as usize];
                    let target_bb = tbl
                        .cases
                        .iter()
                        .find(|&&(case_bits, _)| case_bits == bits)
                        .map(|&(_, bb)| bb)
                        .unwrap_or(tbl.default_bb);
                    let list_idx = func.value_lists.len() as u32;
                    func.value_lists.push(Vec::new());
                    func.insts[last_val.index()] = InstNode {
                        op: Opcode::Br,
                        ty: Type::Void,
                        subop: 0,
                        flags: 0,
                        use_count: 0,
                        aux16: 0,
                        args: [target_bb.0, list_idx],
                    };
                }
            }
            _ => {}
        }
    }
}

fn thread_empty_blocks(func: &mut Function) {
    let n = func.blocks.len();
    // Map each empty, param-less forwarding block `b` (`b > 0`) to `(target_bb, args)` if `args.is_empty()`:
    let mut forward: Vec<Option<Block>> = vec![None; n];
    for b in 1..n {
        if !func.blocks[b].params.is_empty() || func.blocks[b].insts.len() != 1 {
            continue;
        }
        let term = func.insts[func.blocks[b].insts[0].index()];
        if term.op == Opcode::Br {
            let target = Block(term.args[0]);
            if target.index() != b && func.value_lists[term.args[1] as usize].is_empty() {
                forward[b] = Some(target);
            }
        }
    }
    if forward.iter().all(|f| f.is_none()) {
        return;
    }

    let resolve_bb = |mut bb: Block| -> Block {
        let mut hops = 0;
        while hops < 16 {
            if let Some(Some(next)) = forward.get(bb.index()) {
                if *next == bb {
                    break;
                }
                bb = *next;
                hops += 1;
            } else {
                break;
            }
        }
        bb
    };

    for b in 0..n {
        let Some(&last_val) = func.blocks[b].insts.last() else {
            continue;
        };
        let term = func.insts[last_val.index()];
        match term.op {
            Opcode::Br => {
                if func.value_lists[term.args[1] as usize].is_empty() {
                    let nb = resolve_bb(Block(term.args[0]));
                    func.insts[last_val.index()].args[0] = nb.0;
                }
            }
            Opcode::BrIf => {
                let targets = &mut func.br_if_targets[term.args[1] as usize];
                if targets.then_args.is_empty() {
                    targets.then_bb = resolve_bb(targets.then_bb);
                }
                if targets.else_args.is_empty() {
                    targets.else_bb = resolve_bb(targets.else_bb);
                }
            }
            Opcode::BrTable => {
                let tbl = &mut func.br_tables[term.args[1] as usize];
                tbl.default_bb = resolve_bb(tbl.default_bb);
                for (_, bb) in &mut tbl.cases {
                    *bb = resolve_bb(*bb);
                }
            }
            Opcode::CallUnwind => {
                let u = &mut func.call_unwinds[term.args[1] as usize];
                u.normal_bb = resolve_bb(u.normal_bb);
                u.unwind_bb = resolve_bb(u.unwind_bb);
            }
            _ => {}
        }
    }
}

fn merge_linear_blocks(func: &mut Function) {
    loop {
        let n = func.blocks.len();
        let mut pred_counts = vec![0usize; n];
        for b in 0..n {
            for target in block_successors(func, b) {
                if target < n {
                    pred_counts[target] += 1;
                }
            }
        }

        let mut merged_any = false;
        let mut subst: Vec<Option<Value>> = vec![None; func.insts.len()];
        let mut has_subst = false;

        for a in 0..n {
            let Some(&last_val) = func.blocks[a].insts.last() else {
                continue;
            };
            let term = func.insts[last_val.index()];
            if term.op != Opcode::Br {
                continue;
            }
            let b = term.args[0] as usize;
            if b == 0 || b == a || b >= n || pred_counts[b] != 1 {
                continue;
            }
            // Merge `b` directly into `a`!
            let br_args = func.value_lists[term.args[1] as usize].clone();
            let b_params = core::mem::take(&mut func.blocks[b].params);
            for (param_val, arg_val) in b_params.into_iter().zip(br_args.into_iter()) {
                subst[param_val.index()] = Some(arg_val);
                func.insts[param_val.index()].op = Opcode::Tombstone;
                has_subst = true;
            }
            func.blocks[a].insts.pop(); // remove `br b`
            kill_inst(func, last_val);
            let b_insts = core::mem::take(&mut func.blocks[b].insts);
            func.blocks[a].insts.extend(b_insts);
            pred_counts[b] = 0;
            merged_any = true;
            break;
        }

        if has_subst {
            apply_value_substitutions(func, &subst);
        }
        if !merged_any {
            break;
        }
    }
    prune_tombstones(func);
}

/// Returns `true` if block `b` is a cold block (terminates in `Trap`/`ResumeUnwind`,
/// or calls a function marked `cold`/`noreturn` in `cold_syms`).
fn block_directly_cold(func: &Function, b: usize, cold_syms: &[bool]) -> bool {
    let insts = &func.blocks[b].insts;
    let Some(&last_val) = insts.last() else {
        return false;
    };
    let term = func.insts[last_val.index()];
    if matches!(term.op, Opcode::Trap | Opcode::ResumeUnwind) {
        return true;
    }
    if !cold_syms.is_empty() {
        for &v in insts {
            let node = func.insts[v.index()];
            let sym_idx = match node.op {
                Opcode::Call | Opcode::TailCall => Some(node.args[0] as usize),
                Opcode::CallUnwind => Some(func.call_unwinds[node.args[1] as usize].sym.index()),
                _ => None,
            };
            if let Some(si) = sym_idx {
                if cold_syms.get(si).copied().unwrap_or(false) {
                    return true;
                }
            }
        }
    }
    false
}

/// Computes per-block coldness flags, propagating coldness backward across blocks whose
/// successors are all cold.
fn compute_cold_blocks(func: &Function, cold_syms: &[bool]) -> Vec<bool> {
    let n = func.blocks.len();
    let mut is_cold = vec![false; n];
    for b in 0..n {
        is_cold[b] = block_directly_cold(func, b, cold_syms);
    }
    let mut changed = true;
    while changed {
        changed = false;
        for b in 1..n {
            if is_cold[b] {
                continue;
            }
            let succs = block_successors(func, b);
            if !succs.is_empty() && succs.iter().all(|&s| s < n && is_cold[s]) {
                is_cold[b] = true;
                changed = true;
            }
        }
    }
    is_cold
}

/// Returns the DFS successor visitation order for hot-first Reverse Postorder layout.
///
/// In DFS postorder -> reversed RPO, the successor visited **last** is placed **immediately after**
/// `b` (the hot fallthrough path), while the successor visited **first** is pushed to the cold tail.
fn ordered_successors_for_layout(func: &Function, b: usize, is_cold: &[bool]) -> Vec<usize> {
    let n = func.blocks.len();
    let Some(&last_val) = func.blocks[b].insts.last() else {
        return Vec::new();
    };
    let term = func.insts[last_val.index()];
    match term.op {
        Opcode::Br => vec![term.args[0] as usize],
        Opcode::BrIf => {
            let t = &func.br_if_targets[term.args[1] as usize];
            let then_b = t.then_bb.index();
            let else_b = t.else_bb.index();
            let hint = BranchHint::from_raw(term.subop);
            let then_cold = then_b < n && is_cold[then_b];
            let else_cold = else_b < n && is_cold[else_b];

            // Choose which successor should be the immediate hot fallthrough (placed LAST in DFS):
            let prefer_then_hot = match hint {
                BranchHint::LikelyThen => true,
                BranchHint::UnlikelyThen => false,
                BranchHint::Neutral => !then_cold && else_cold,
            };
            if prefer_then_hot {
                vec![else_b, then_b]
            } else {
                vec![then_b, else_b]
            }
        }
        Opcode::CallUnwind => {
            let u = &func.call_unwinds[term.args[1] as usize];
            // Exception landing pad (`unwind_bb`) is cold -> visit first so `normal_bb` falls through!
            vec![u.unwind_bb.index(), u.normal_bb.index()]
        }
        Opcode::BrTable => {
            let tbl = &func.br_tables[term.args[1] as usize];
            let mut cold_targets = Vec::new();
            let mut hot_targets = Vec::new();
            let def_b = tbl.default_bb.index();
            if def_b < n && is_cold[def_b] {
                cold_targets.push(def_b);
            } else {
                hot_targets.push(def_b);
            }
            for &(_, bb) in &tbl.cases {
                let bi = bb.index();
                if bi < n && is_cold[bi] {
                    cold_targets.push(bi);
                } else {
                    hot_targets.push(bi);
                }
            }
            cold_targets.extend(hot_targets);
            cold_targets
        }
        _ => Vec::new(),
    }
}

/// Reorders reachable basic blocks into a valid Reverse Postorder (preserving `idom[b] < b`)
/// guided by `BranchHint` (`br_if.likely` / `br_if.unlikely`), `Trap`/`ResumeUnwind`, and
/// calls to `FnAttrs::cold`/`noreturn` functions so hot paths fall through and cold blocks
/// are pushed to the tail of the function.
pub fn layout_blocks_hot_cold(func: &mut Function, cold_syms: &[bool]) {
    let n = func.blocks.len();
    if n <= 1 {
        return;
    }
    let is_cold = compute_cold_blocks(func, cold_syms);

    let mut succs = vec![Vec::new(); n];
    for b in 0..n {
        for target in ordered_successors_for_layout(func, b, &is_cold) {
            if target < n && !succs[b].contains(&target) {
                succs[b].push(target);
            }
        }
    }

    // Iterative DFS postorder from Block(0):
    let mut visited = vec![false; n];
    let mut postorder = Vec::with_capacity(n);
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
    visited[0] = true;
    while let Some((u, next_i)) = stack.pop() {
        if next_i < succs[u].len() {
            stack.push((u, next_i + 1));
            let v = succs[u][next_i];
            if !visited[v] {
                visited[v] = true;
                stack.push((v, 0));
            }
        } else {
            postorder.push(u);
        }
    }
    let mut rpo = postorder;
    rpo.reverse();

    let already_ordered = rpo.len() == n && rpo.iter().enumerate().all(|(i, &b)| i == b);
    if already_ordered {
        return;
    }

    apply_block_order(func, &rpo);
}

fn prune_and_reorder_rpo(func: &mut Function) {
    layout_blocks_hot_cold(func, &[]);
}

fn apply_block_order(func: &mut Function, rpo: &[usize]) {
    let n = func.blocks.len();
    let mut old_to_new = vec![Block(u32::MAX); n];
    for (new_idx, &old_idx) in rpo.iter().enumerate() {
        old_to_new[old_idx] = Block(new_idx as u32);
    }

    // Kill instructions and block params in unreachable blocks:
    for old_idx in 0..n {
        if old_to_new[old_idx].0 == u32::MAX {
            for &p in &func.blocks[old_idx].params {
                func.insts[p.index()].op = Opcode::Tombstone;
            }
            let dead: Vec<Value> = func.blocks[old_idx].insts.clone();
            for v in dead {
                kill_inst(func, v);
            }
        }
    }

    // Reorder `func.blocks` into `rpo`:
    let old_blocks = core::mem::take(&mut func.blocks);
    let mut old_slots: Vec<Option<obsidian_ir::BlockData>> =
        old_blocks.into_iter().map(Some).collect();
    let mut new_blocks = Vec::with_capacity(rpo.len());
    for (new_idx, &old_idx) in rpo.iter().enumerate() {
        let bd = old_slots[old_idx].take().unwrap();
        for &p in &bd.params {
            func.insts[p.index()].args[0] = new_idx as u32;
        }
        new_blocks.push(bd);
    }
    func.blocks = new_blocks;
    func.current_block = Block::ENTRY;

    // Remap all terminator target block IDs:
    for b in 0..func.blocks.len() {
        let Some(&last_val) = func.blocks[b].insts.last() else {
            continue;
        };
        let term = func.insts[last_val.index()];
        match term.op {
            Opcode::Br => {
                let nb = old_to_new[term.args[0] as usize];
                func.insts[last_val.index()].args[0] = nb.0;
            }
            Opcode::BrIf => {
                let targets = &mut func.br_if_targets[term.args[1] as usize];
                targets.then_bb = old_to_new[targets.then_bb.index()];
                targets.else_bb = old_to_new[targets.else_bb.index()];
            }
            Opcode::BrTable => {
                let tbl = &mut func.br_tables[term.args[1] as usize];
                tbl.default_bb = old_to_new[tbl.default_bb.index()];
                for (_, bb) in &mut tbl.cases {
                    *bb = old_to_new[bb.index()];
                }
            }
            Opcode::CallUnwind => {
                let u = &mut func.call_unwinds[term.args[1] as usize];
                u.normal_bb = old_to_new[u.normal_bb.index()];
                u.unwind_bb = old_to_new[u.unwind_bb.index()];
            }
            _ => {}
        }
    }
}
