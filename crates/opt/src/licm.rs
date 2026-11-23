//! Loop-Invariant Code Motion (LICM).
//!
//! Identifies natural loops via Cooper-Harvey-Kennedy dominator backedges
//! (`tail -> header` where `header` dominates `tail`) and hoists pure,
//! non-trapping loop-invariant computations out of loops into their dominating
//! preheader (innermost loops first so invariant chains hoist across loop nests).

use alloc::vec;
use alloc::vec::Vec;
use obsidian_ir::{Function, Opcode, Type};

use crate::cfg::DomTree;
use crate::{has_side_effects, visit_operands};

/// Hoists pure loop-invariant instructions out of natural loops in `func`.
/// Returns the total number of hoisted instructions.
pub fn hoist_loop_invariants(func: &mut Function) -> usize {
    let num_blocks = func.blocks.len();
    if num_blocks < 2 {
        return 0;
    }

    let dom = DomTree::compute(func);

    // 1. Discover natural loops by grouping backedges `(tail -> header)` by `header`:
    let mut header_tails: Vec<(usize, Vec<usize>)> = Vec::new();
    for &tail in &dom.rpo {
        for &header in &dom.succs[tail] {
            if dom.dominates(header, tail) {
                if let Some((_, tails)) = header_tails.iter_mut().find(|(h, _)| *h == header) {
                    if !tails.contains(&tail) {
                        tails.push(tail);
                    }
                } else {
                    header_tails.push((header, vec![tail]));
                }
            }
        }
    }

    if header_tails.is_empty() {
        return 0;
    }

    // Build `(header, in_loop_bitmap, loop_size)` for each natural loop:
    let mut loops: Vec<(usize, Vec<bool>, usize)> = Vec::with_capacity(header_tails.len());
    for (header, tails) in header_tails {
        let mut in_loop = vec![false; num_blocks];
        in_loop[header] = true;
        let mut work = Vec::new();
        for tail in tails {
            if !in_loop[tail] {
                in_loop[tail] = true;
                work.push(tail);
            }
        }
        while let Some(b) = work.pop() {
            for &p in &dom.preds[b] {
                if !in_loop[p] && dom.rpo_num[p] != usize::MAX {
                    in_loop[p] = true;
                    work.push(p);
                }
            }
        }
        let size = in_loop.iter().filter(|&&x| x).count();
        loops.push((header, in_loop, size));
    }

    // Process innermost loops first so invariant expressions can bubble out of nested loops:
    loops.sort_by_key(|&(_, _, size)| size);

    // Build `def_block[val_idx]` for every SSA value:
    let mut def_block = vec![usize::MAX; func.insts.len()];
    for (b, block) in func.blocks.iter().enumerate() {
        for &p in &block.params {
            if p.index() < def_block.len() {
                def_block[p.index()] = b;
            }
        }
        for &v in &block.insts {
            if v.index() < def_block.len() {
                def_block[v.index()] = b;
                if func.insts[v.index()].has_second_result() && v.index() + 1 < def_block.len() {
                    def_block[v.index() + 1] = b;
                }
            }
        }
    }

    let mut total_hoisted = 0usize;

    for (header, in_loop, _) in loops {
        // Choose a safe hoisting target block that dominates `header` and lies outside the loop:
        let outside_preds: Vec<usize> = dom.preds[header]
            .iter()
            .copied()
            .filter(|&p| !in_loop[p] && dom.rpo_num[p] != usize::MAX)
            .collect();

        let target_bb = if outside_preds.len() == 1
            && dom.succs[outside_preds[0]].len() == 1
            && outside_preds[0] != header
        {
            outside_preds[0]
        } else {
            let idom_h = dom.idom[header];
            if idom_h != usize::MAX && idom_h != header && !in_loop[idom_h] {
                idom_h
            } else {
                continue;
            }
        };

        if func.blocks[target_bb].insts.is_empty() {
            continue;
        }

        // Only hoist into `target_bb` when `target_bb` strictly dominates `header` (guaranteed above)
        // and all blocks in the loop are dominated by `header` (verify in case of irreducible CFG):
        let is_reducible = (0..num_blocks)
            .filter(|&b| in_loop[b])
            .all(|b| dom.dominates(header, b));
        if !is_reducible {
            continue;
        }

        // Iteratively hoist invariant instructions until fixpoint:
        loop {
            let mut hoisted_this_round = 0usize;
            for &b in &dom.rpo {
                if !in_loop[b] {
                    continue;
                }
                let mut keep = Vec::with_capacity(func.blocks[b].insts.len());
                let insts = core::mem::take(&mut func.blocks[b].insts);
                for inst_val in insts {
                    let idx = inst_val.index();
                    let node = func.insts[idx];
                    let candidate = node.op != Opcode::Tombstone
                        && node.op != Opcode::Const
                        && node.ty != Type::Void
                        && !node.has_second_result()
                        && !has_side_effects(node.op);

                    let mut invariant = candidate;
                    if invariant {
                        visit_operands(func, &node, |u| {
                            if u.index() >= def_block.len() {
                                invariant = false;
                                return;
                            }
                            let db = def_block[u.index()];
                            if db == usize::MAX || in_loop[db] || !dom.dominates(db, target_bb) {
                                invariant = false;
                            }
                        });
                    }

                    if invariant {
                        // Insert right before the terminator of `target_bb`:
                        let insert_pos = func.blocks[target_bb].insts.len() - 1;
                        func.blocks[target_bb].insts.insert(insert_pos, inst_val);
                        def_block[idx] = target_bb;
                        hoisted_this_round += 1;
                    } else {
                        keep.push(inst_val);
                    }
                }
                func.blocks[b].insts = keep;
            }

            total_hoisted += hoisted_this_round;
            if hoisted_this_round == 0 {
                break;
            }
        }
    }

    total_hoisted
}
