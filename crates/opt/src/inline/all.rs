//! Inlining every call a function makes, whatever its size, for targets that run a kernel as
//! one piece of code (the AMD GPU backend).

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use obsidian_ir::{Function, InstFlags, InstNode, Module, Opcode, SourceLoc, SymKind, Type, Value};

use super::multi_block::inline_multi_block_callee;
use super::{inline_single_block_callee, is_single_block_ret};
use crate::{apply_value_substitutions, kill_inst, prune_tombstones, recompute_use_counts};

/// A copy of `module.functions[func]` with every call replaced by the callee's body, and the
/// calls in those bodies likewise, so that none is left.
///
/// `inline(never)` and size budgets are ignored. What cannot be inlined is an error saying why:
/// recursion, calls through a pointer, functions without a body, by-value aggregate arguments
/// and unwinding calls.
pub fn inline_all_calls(module: &Module, func: usize) -> Result<Function, String> {
    let mut flat: Vec<Option<Function>> = vec![None; module.functions.len()];
    let mut open = vec![false; module.functions.len()];
    flatten(module, func, &mut flat, &mut open)?;
    Ok(flat[func].take().expect("flattened above"))
}

/// Fills `flat[fi]` with the call-free form of function `fi`, its callees' first. `open` marks
/// the functions being flattened now, which a call must not reach again.
fn flatten(m: &Module, fi: usize, flat: &mut [Option<Function>], open: &mut [bool]) -> Result<(), String> {
    if flat[fi].is_some() {
        return Ok(());
    }
    let src = &m.functions[fi];
    if open[fi] {
        return Err(format!("@{} is recursive: it can call itself, and every call has to be inlined", src.name));
    }
    open[fi] = true;
    let mut f = src.clone();
    tail_calls_to_calls(&mut f);
    for b in 0..f.blocks.len() {
        for k in 0..f.blocks[b].insts.len() {
            let v = f.blocks[b].insts[k];
            let node = f.insts[v.index()];
            match node.op {
                Opcode::Call => {
                    let callee = callee_index(m, &f, node)?;
                    if f.call_param_attrs(v).iter().any(|a| a.byval_size > 0) {
                        return Err(format!("@{} passes an aggregate by value, which cannot be inlined", src.name));
                    }
                    flatten(m, callee, flat, open)?;
                }
                Opcode::CallIndirect | Opcode::TailCallIndirect => {
                    return Err(format!("@{} calls through a pointer; only direct calls can be inlined", src.name));
                }
                Opcode::CallUnwind | Opcode::ResumeUnwind => {
                    return Err(format!("@{} unwinds, which this target cannot do", src.name));
                }
                _ => {}
            }
        }
    }
    inline_flat_callees(m, &mut f, flat)?;
    open[fi] = false;
    flat[fi] = Some(f);
    Ok(())
}

fn callee_index(m: &Module, caller: &Function, call: InstNode) -> Result<usize, String> {
    let (name, kind) = &m.symbols[call.args[0] as usize];
    match *kind {
        SymKind::Function(ci) if m.functions[ci].blocks.iter().any(|b| !b.insts.is_empty()) => Ok(ci),
        _ => Err(format!("@{} calls @{name}, which has no body in this module", caller.name)),
    }
}

/// Rewrites `tailcall @f(..)` as a call and a `ret` of its results.
fn tail_calls_to_calls(f: &mut Function) {
    let tys = f.return_types.clone();
    for b in 0..f.blocks.len() {
        let Some(&last) = f.blocks[b].insts.last() else { continue };
        let node = f.insts[last.index()];
        if node.op != Opcode::TailCall {
            continue;
        }
        let call = Value(f.insts.len() as u32);
        f.insts.push(InstNode {
            op: Opcode::Call,
            ty: tys.first().copied().unwrap_or(Type::Void),
            flags: if tys.len() > 1 { InstFlags::HAS_SECOND_RESULT } else { 0 },
            ..node
        });
        for (k, &ty) in tys.iter().enumerate().skip(1) {
            f.insts.push(InstNode { op: Opcode::ResultProj, ty, subop: k as u8, args: [call.0, k as u32], ..InstNode::TOMBSTONE });
        }
        if !f.locs.is_empty() {
            f.locs.resize(f.insts.len(), SourceLoc::NONE);
        }
        let list = f.value_lists.len() as u32;
        f.value_lists.push((0..tys.len() as u32).map(|k| Value(call.0 + k)).collect());
        f.insts[last.index()] = InstNode { op: Opcode::Ret, args: [list, 0], ..InstNode::TOMBSTONE };
        let at = f.blocks[b].insts.len() - 1;
        f.blocks[b].insts.insert(at, call);
    }
}

/// Inlines every call in `f`; the callees in `flat` have none of their own.
fn inline_flat_callees(m: &Module, f: &mut Function, flat: &[Option<Function>]) -> Result<(), String> {
    let mut subst: Vec<Option<Value>> = Vec::new();
    let mut slots: Vec<Value> = Vec::new();
    let mut count = 0usize;
    let mut b = 0;
    // Continuation blocks are appended, so the walk reaches the calls after a split too.
    while b < f.blocks.len() {
        let insts = core::mem::take(&mut f.blocks[b].insts);
        let mut out = Vec::with_capacity(insts.len());
        let mut it = insts.into_iter();
        let mut split = false;
        while let Some(v) = it.next() {
            let node = f.insts[v.index()];
            if node.op != Opcode::Call {
                out.push(v);
                continue;
            }
            let ci = callee_index(m, f, node)?;
            let callee = flat[ci].as_ref().expect("callees are flattened first");
            // Arguments that are results of calls inlined already.
            let args: Vec<Value> = f.value_lists[node.args[1] as usize].iter().map(|&a| resolve(&subst, a)).collect();
            if args.len() != callee.param_types.len() {
                return Err(format!("@{} calls @{} with {} arguments; it takes {}", f.name, callee.name, args.len(), callee.param_types.len()));
            }
            let mut results = vec![v];
            results.extend(f.extra_result_values(v));
            // The callee's word on the types, which a call in text form may leave out.
            let wanted = results.iter().filter(|r| f.insts[r.index()].ty != Type::Void).count();
            let tys: Vec<Type> = callee.return_types.iter().copied().take(wanted).collect();
            let rets = if is_single_block_ret(callee) {
                inline_single_block_callee(f, callee, &args, &mut out, &mut slots)
            } else {
                f.blocks[b].insts = core::mem::take(&mut out);
                split = true;
                inline_multi_block_callee(f, b, callee, &args, &tys, it.by_ref().collect(), &mut slots, count)
            };
            count += 1;
            subst.resize(f.insts.len(), None);
            for (&r, &x) in results.iter().zip(&rets).take(tys.len()) {
                subst[r.index()] = Some(x);
            }
            kill_inst(f, v);
            if split {
                break;
            }
        }
        if !split {
            f.blocks[b].insts = out;
        }
        b += 1;
    }
    if count == 0 {
        return Ok(());
    }
    slots.append(&mut f.blocks[0].insts);
    f.blocks[0].insts = slots;
    // A call may return the result of one inlined after it: follow each chain to its end.
    let ends: Vec<Option<Value>> = (0..subst.len()).map(|i| subst[i].map(|x| resolve(&subst, x))).collect();
    apply_value_substitutions(f, &ends);
    prune_tombstones(f);
    recompute_use_counts(f);
    Ok(())
}

fn resolve(subst: &[Option<Value>], mut v: Value) -> Value {
    while let Some(Some(x)) = subst.get(v.index()) {
        v = *x;
    }
    v
}
