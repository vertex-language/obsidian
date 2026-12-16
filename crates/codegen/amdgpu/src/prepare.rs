//! What happens to a kernel's IR before its code is generated. An AMD GPU kernel here is one
//! function without calls: precise math, 128-bit division and long block copies become calls of functions in plain
//! IR, and every call is inlined. Then the control flow is put in a form
//! with fewer cases to handle:
//!
//! - `br_table` becomes a chain of compares and `br_if`s;
//! - `nand` read-modify-writes become compare-and-swap loops;
//! - the kernel ends in one `ret` block. A thread that exits early (`ret` in the middle,
//!   `trap.thread_exit`) branches there, where the others meet it;
//! - a `br_if` to a block that only traps becomes a [`TrapIf`] on the block: the whole wave
//!   stops when any of its threads traps, so this is no divergent control flow;
//! - the two targets of a `br_if` differ, nothing branches to the entry block, and a loop has
//!   one block that goes back to its header.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use obsidian_gpu::Cfg;
use obsidian_ir as ir;
use obsidian_ir::{AtomicRmwOp, Block, BrIfTarget, InstNode, IntCC, MemOrder, Opcode, TrapReason, Type, Value};

use crate::AmdgpuError;

/// The threads whose `cond` is `when` trap at the end of a block, before it branches.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct TrapIf {
    pub cond: Value,
    pub when: bool,
}

/// A module whose kernels are ready for instruction selection.
pub struct Prepared {
    pub module: ir::Module,
    /// Per function and block (empty for device functions).
    pub traps: Vec<Vec<Vec<TrapIf>>>,
}

/// `fast_math` leaves every `f32` and half math operation to the hardware's approximations.
pub fn prepare(m: &ir::Module, fast_math: bool) -> Result<Prepared, AmdgpuError> {
    let expanded = obsidian_gpu::math::expand_math(m, fast_math);
    let m = expanded.as_ref().unwrap_or(m);
    let expanded = obsidian_gpu::wide::expand_i128_division(m);
    let m = expanded.as_ref().unwrap_or(m);
    let expanded = obsidian_gpu::bulk::expand_bulk_memory(m);
    let m = expanded.as_ref().unwrap_or(m);
    let mut module = m.clone();
    let mut traps = vec![Vec::new(); m.functions.len()];
    for (fi, func) in m.functions.iter().enumerate() {
        if func.attrs.kernel.is_none() {
            // Inlined where it is called; nothing else refers to it.
            module.functions[fi].attrs.visible = false;
            continue;
        }
        let mut f = obsidian_opt::inline::inline_all_calls(m, fi).map_err(|e| AmdgpuError::in_func(&func.name, e))?;
        traps[fi] = normalize(&mut f)?;
        module.functions[fi] = f;
    }
    Ok(Prepared { module, traps })
}

fn normalize(f: &mut ir::Function) -> Result<Vec<Vec<TrapIf>>, AmdgpuError> {
    f.locs.clear();
    clear_unreachable(f);
    expand_tables(f);
    expand_nands(f);
    one_exit(f);
    let mut traps = lift_traps(f);
    clear_unreachable(f);
    split_entry(f, &mut traps);
    same_targets(f);
    one_latch(f);
    traps.resize(f.blocks.len(), Vec::new());
    if !Cfg::new(f).reducible {
        return Err(AmdgpuError::in_func(&f.name, "a loop that can be entered at more than one block is not supported on amdgpu"));
    }
    obsidian_opt::prune_tombstones(f);
    obsidian_opt::recompute_use_counts(f);
    for t in traps.iter().flatten() {
        let n = &mut f.insts[t.cond.index()].use_count;
        *n = n.saturating_add(1);
    }
    Ok(traps)
}

// ---- helpers ----------------------------------------------------------------------------

fn terminator(f: &ir::Function, b: usize) -> Option<(Value, InstNode)> {
    f.blocks[b].insts.last().map(|&v| (v, f.insts[v.index()]))
}

/// Takes the terminator off block `b` and continues emitting there.
fn reopen(f: &mut ir::Function, b: usize) {
    f.blocks[b].insts.pop();
    f.switch_to_block(Block(b as u32));
}

/// Calls `each` with every (target, arguments) of `b`'s `br` or `br_if`.
fn edit_targets(f: &mut ir::Function, b: usize, mut each: impl FnMut(&mut Block, &mut Vec<Value>)) {
    let Some((v, node)) = terminator(f, b) else { return };
    match node.op {
        Opcode::Br => {
            let mut to = Block(node.args[0]);
            each(&mut to, &mut f.value_lists[node.args[1] as usize]);
            f.insts[v.index()].args[0] = to.0;
        }
        Opcode::BrIf => {
            let t = &mut f.br_if_targets[node.args[1] as usize];
            each(&mut t.then_bb, &mut t.then_args);
            each(&mut t.else_bb, &mut t.else_args);
        }
        _ => {}
    }
}

fn clear_unreachable(f: &mut ir::Function) {
    let cfg = Cfg::new(f);
    for b in 0..f.blocks.len() {
        if !cfg.reachable(b) {
            for v in core::mem::take(&mut f.blocks[b].insts) {
                obsidian_opt::kill_inst(f, v);
            }
            f.blocks[b].params.clear();
        }
    }
}

// ---- steps ------------------------------------------------------------------------------

fn expand_tables(f: &mut ir::Function) {
    for b in 0..f.blocks.len() {
        let Some((_, node)) = terminator(f, b) else { continue };
        if node.op != Opcode::BrTable {
            continue;
        }
        let index = Value(node.args[0]);
        let t = f.value_type(index);
        let table = f.br_tables[node.args[1] as usize].clone();
        reopen(f, b);
        let cases: Vec<(u64, Block)> = table.cases.into_iter().filter(|c| c.1 != table.default_bb).collect();
        for (i, &(k, bb)) in cases.iter().enumerate() {
            let key = f.iconst(t, k as i64);
            let hit = f.icmp(t, IntCC::Eq, index, key);
            let next = if i + 1 == cases.len() { table.default_bb } else { f.new_block(&format!("case{}", i + 1), &[]) };
            f.br_if(hit, bb, &[], next, &[]);
            f.switch_to_block(next);
        }
        if cases.is_empty() {
            f.br(table.default_bb, &[]);
        }
    }
}

/// `old = nand p, x` as: load; loop { cas(old, ~(old & x)) } until it succeeds.
fn expand_nands(f: &mut ir::Function) {
    let mut b = 0;
    while b < f.blocks.len() {
        let at = f.blocks[b].insts.iter().position(|v| {
            let n = f.insts[v.index()];
            n.op == Opcode::AtomicRmw && n.subop & 15 == AtomicRmwOp::Nand as u8
        });
        let Some(at) = at else {
            b += 1;
            continue;
        };
        let v = f.blocks[b].insts[at];
        let node = f.insts[v.index()];
        let (p, t) = (Value(node.args[0]), node.ty);
        let order = [MemOrder::Relaxed, MemOrder::Acquire, MemOrder::Release, MemOrder::AcqRel, MemOrder::SeqCst][usize::from(node.subop >> 4).min(4)];
        let rest = f.blocks[b].insts.split_off(at + 1);
        f.blocks[b].insts.pop();
        let top = f.new_block("nand", &[t]);
        let done = f.new_block("nand_done", &[]);
        f.switch_to_block(Block(b as u32));
        let x = if node.has_inline_imm1() { f.iconst(t, i64::from(node.inline_imm1())) } else { Value(node.args[1]) };
        let ones = f.iconst(t, -1);
        let first = f.atomic_load(t, MemOrder::Relaxed, p);
        f.br(top, &[first]);
        let [old] = f.switch_to(top);
        let and = push(f, Opcode::And, t, [old.0, x.0]);
        let new = push(f, Opcode::Xor, t, [and.0, ones.0]);
        let (seen, ok) = f.atomic_cas(t, order, p, old, new);
        f.br_if(ok, done, &[], top, &[seen]);
        f.blocks[done.index()].insts = rest;
        // Everything that read the old value now reads the loop's.
        let mut subst = vec![None; f.insts.len()];
        subst[v.index()] = Some(seen);
        obsidian_opt::kill_inst(f, v);
        obsidian_opt::apply_value_substitutions(f, &subst);
        b += 1;
    }
}

fn push(f: &mut ir::Function, op: Opcode, ty: Type, args: [u32; 2]) -> Value {
    let v = Value(f.insts.len() as u32);
    f.insts.push(InstNode { op, ty, args, ..InstNode::TOMBSTONE });
    let b = f.current_block.index();
    f.blocks[b].insts.push(v);
    v
}

fn one_exit(f: &mut ir::Function) {
    let ends = |f: &ir::Function, b: usize| {
        terminator(f, b).is_some_and(|(_, n)| n.op == Opcode::Ret || n.op == Opcode::Trap && n.subop == TrapReason::ThreadExit as u8)
    };
    let all: Vec<usize> = (0..f.blocks.len()).filter(|&b| ends(f, b)).collect();
    if all.is_empty() {
        return;
    }
    let just_ret = |b: &&usize| f.blocks[**b].insts.len() == 1 && f.blocks[**b].params.is_empty() && **b != 0;
    let exit = match all.iter().find(just_ret) {
        Some(&b) => b,
        // The only end, with code before it, stays as it is.
        None if all.len() == 1 => all[0],
        None => f.new_block("exit", &[]).index(),
    };
    for &b in all.iter().filter(|&&b| b != exit) {
        reopen(f, b);
        f.br(Block(exit as u32), &[]);
    }
    if !f.blocks[exit].insts.is_empty() {
        reopen(f, exit);
    }
    f.switch_to_block(Block(exit as u32));
    f.ret(&[]);
}

fn lift_traps(f: &mut ir::Function) -> Vec<Vec<TrapIf>> {
    let mut out = vec![Vec::new(); f.blocks.len()];
    let only_traps: Vec<bool> = (0..f.blocks.len())
        .map(|b| f.blocks[b].insts.len() == 1 && f.insts[f.blocks[b].insts[0].index()].op == Opcode::Trap)
        .collect();
    for (b, traps) in out.iter_mut().enumerate() {
        let Some((_, node)) = terminator(f, b) else { continue };
        if node.op != Opcode::BrIf {
            continue;
        }
        let t: BrIfTarget = f.br_if_targets[node.args[1] as usize].clone();
        let when = only_traps[t.then_bb.index()];
        if !when && !only_traps[t.else_bb.index()] {
            continue;
        }
        traps.push(TrapIf { cond: Value(node.args[0]), when });
        reopen(f, b);
        if when { f.br(t.else_bb, &t.else_args) } else { f.br(t.then_bb, &t.then_args) };
    }
    out
}

/// Gives an entry block that is branched to a new one before it.
fn split_entry(f: &mut ir::Function, traps: &mut Vec<Vec<TrapIf>>) {
    if (0..f.blocks.len()).all(|b| !obsidian_gpu::successors(f, b).contains(&0)) {
        return;
    }
    let params = f.blocks[0].params.clone();
    let tys: Vec<Type> = params.iter().map(|&p| f.value_type(p)).collect();
    let body = f.new_block("body", &tys);
    let new = f.blocks[body.index()].params.clone();
    for b in 0..f.blocks.len() {
        edit_targets(f, b, |to, _| {
            if to.0 == 0 {
                *to = body;
            }
        });
    }
    f.blocks[body.index()].insts = core::mem::take(&mut f.blocks[0].insts);
    let mut subst = vec![None; f.insts.len()];
    for (&p, &q) in params.iter().zip(&new) {
        subst[p.index()] = Some(q);
    }
    obsidian_opt::apply_value_substitutions(f, &subst);
    traps.resize(f.blocks.len(), Vec::new());
    traps.swap(0, body.index());
    for t in traps.iter_mut().flatten() {
        t.cond = subst.get(t.cond.index()).copied().flatten().unwrap_or(t.cond);
    }
    f.switch_to_block(Block(0));
    f.br(body, &params);
}

/// A `br_if` with one target: a `br` when the arguments agree too, else the second edge gets
/// a block of its own.
fn same_targets(f: &mut ir::Function) {
    for b in 0..f.blocks.len() {
        let Some((_, node)) = terminator(f, b) else { continue };
        if node.op != Opcode::BrIf {
            continue;
        }
        let t = f.br_if_targets[node.args[1] as usize].clone();
        if t.then_bb != t.else_bb {
            continue;
        }
        if t.then_args == t.else_args {
            reopen(f, b);
            f.br(t.then_bb, &t.then_args);
        } else {
            let edge = f.new_block(&format!("edge{b}"), &[]);
            f.switch_to_block(edge);
            f.br(t.else_bb, &t.else_args);
            let t = &mut f.br_if_targets[node.args[1] as usize];
            t.else_bb = edge;
            t.else_args.clear();
        }
    }
}

/// Loops with several ways back to the header get one block all of them go through, and so do
/// those whose way back starts inside an inner loop: the block must come after all the others.
fn one_latch(f: &mut ir::Function) {
    let loops = Cfg::new(f).loops;
    for l in &loops {
        let inner = |b: usize| loops.iter().any(|m| m.header != l.header && l.blocks[m.header] && m.blocks[b]);
        if l.latches.len() < 2 && !l.latches.iter().any(|&b| inner(b)) {
            continue;
        }
        let header = Block(l.header as u32);
        let tys: Vec<Type> = f.blocks[l.header].params.iter().map(|&p| f.value_type(p)).collect();
        let name = format!("{}_latch", f.blocks[l.header].name);
        let latch = f.new_block(&name, &tys);
        for &b in &l.latches {
            edit_targets(f, b, |to, _| {
                if *to == header {
                    *to = latch;
                }
            });
        }
        let args = f.blocks[latch.index()].params.clone();
        f.switch_to_block(latch);
        f.br(header, &args);
    }
}
