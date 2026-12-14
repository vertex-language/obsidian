//! Untyped instructions, terminators, calls, varargs, inline asm, and memory fences.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::func::Function;
use crate::meta::BranchHint;
use crate::node::{Block, Sym, Value};
use crate::opcode::{GpuOp, MemOrder, TrapReason};
use crate::types::{CallConv, Type};

use super::super::{ParseError, parse_quoted_string, parse_return_types, parse_type};
use super::{
    extract_call_ret_tys, parse_asm_reg_spec, parse_bb_and_args, parse_call_args, parse_mem_order, resolve_sym,
    resolve_val, split_asm_top_level, split_call_syntax, split_top_level_commas,
};

#[allow(clippy::too_many_arguments)]
pub(super) fn parse_untyped_inst(
    ln: usize,
    head: &str,
    rest: &str,
    has_lhs: bool,
    func: &mut Function,
    val_map: &BTreeMap<String, Value>,
    bb_map: &BTreeMap<String, Block>,
    sym_map: &BTreeMap<String, Sym>,
) -> Result<Option<Vec<Value>>, ParseError> {
    match head {
        "ret" => {
            let mut vals = Vec::new();
            if !rest.is_empty() {
                for tok in rest.split(',') {
                    vals.push(resolve_val(ln, tok, val_map)?);
                }
            }
            func.ret(&vals);
            return Ok(Some(Vec::new()));
        }
        "br" => {
            let (bb, args) = parse_bb_and_args(ln, rest, val_map, bb_map)?;
            func.br(bb, &args);
            return Ok(Some(Vec::new()));
        }
        "br_if" | "br_if.likely" | "br_if.unlikely" => {
            let hint = match head {
                "br_if.likely" => BranchHint::LikelyThen,
                "br_if.unlikely" => BranchHint::UnlikelyThen,
                _ => BranchHint::Neutral,
            };
            let parts = split_top_level_commas(rest);
            if parts.len() != 3 {
                return Err(ParseError::new(ln, "expected `br_if %cond, then_bb, else_bb`"));
            }
            let cond = resolve_val(ln, parts[0], val_map)?;
            let (then_bb, then_args) = parse_bb_and_args(ln, parts[1], val_map, bb_map)?;
            let (else_bb, else_args) = parse_bb_and_args(ln, parts[2], val_map, bb_map)?;
            func.br_if_with_hint(hint, cond, then_bb, &then_args, else_bb, &else_args);
            return Ok(Some(Vec::new()));
        }
        "br_table" => {
            let parts = split_top_level_commas(rest);
            if parts.len() < 3 {
                return Err(ParseError::new(ln, "invalid `br_table` syntax"));
            }
            let discr = resolve_val(ln, parts[0], val_map)?;
            let def_name = parts[1]
                .strip_prefix("default=")
                .ok_or_else(|| ParseError::new(ln, "expected `default=<bb>` in `br_table`"))?
                .trim();
            let def_bb = *bb_map
                .get(def_name)
                .ok_or_else(|| ParseError::new(ln, format!("unknown default block `{def_name}`")))?;
            let list_str = parts[2]
                .strip_prefix('[')
                .and_then(|s| s.strip_suffix(']'))
                .ok_or_else(|| ParseError::new(ln, "expected `[k: bb, ...]` in `br_table`"))?;
            let mut cases = Vec::new();
            for entry in list_str.split(',') {
                let e = entry.trim();
                if e.is_empty() {
                    continue;
                }
                let (k_s, bb_s) = e
                    .split_once(':')
                    .ok_or_else(|| ParseError::new(ln, format!("invalid br_table case `{e}`")))?;
                let k = k_s.trim().parse::<u64>().map_err(|_| ParseError::new(ln, "invalid case key"))?;
                let bb = *bb_map
                    .get(bb_s.trim())
                    .ok_or_else(|| ParseError::new(ln, format!("unknown block `{}`", bb_s.trim())))?;
                cases.push((k, bb));
            }
            func.switch_int(discr, def_bb, &cases);
            return Ok(Some(Vec::new()));
        }
        "asm" => {
            let parts = split_asm_top_level(rest);
            if parts.is_empty() {
                return Err(ParseError::new(ln, "expected template string in `asm`"));
            }
            let template = parse_quoted_string(ln, parts[0])?;
            let mut operands = Vec::new();
            let mut clobbers = Vec::new();
            let mut clobber_abi = None;
            let mut options = 0u16;
            for &part in &parts[1..] {
                let p = part.trim();
                if let Some(inner) = p.strip_prefix("in(") {
                    let (spec_s, val_s) = inner
                        .split_once(')')
                        .ok_or_else(|| ParseError::new(ln, format!("malformed asm `in(...)`: `{p}`")))?;
                    let reg = parse_asm_reg_spec(spec_s.trim());
                    let val = resolve_val(ln, val_s.trim(), val_map)?;
                    operands.push(crate::node::AsmOperand::In { reg, val });
                } else if let Some(inner) = p.strip_prefix("out(").or_else(|| p.strip_prefix("lateout(")) {
                    let late = p.starts_with("lateout(");
                    let (spec_s, after) = inner
                        .split_once(')')
                        .ok_or_else(|| ParseError::new(ln, format!("malformed asm `out(...)`: `{p}`")))?;
                    let reg = parse_asm_reg_spec(spec_s.trim());
                    let ty_s = after.trim().strip_prefix(':').unwrap_or("i64").trim();
                    let ty = parse_type(ln, ty_s)?;
                    operands.push(crate::node::AsmOperand::Out { reg, ty, late });
                } else if let Some(inner) = p.strip_prefix("inout(").or_else(|| p.strip_prefix("inlateout(")) {
                    let late = p.starts_with("inlateout(");
                    let (spec_s, after) = inner
                        .split_once(')')
                        .ok_or_else(|| ParseError::new(ln, format!("malformed asm `inout(...)`: `{p}`")))?;
                    let reg = parse_asm_reg_spec(spec_s.trim());
                    let (val_s, ty_s) = after
                        .trim()
                        .split_once(':')
                        .unwrap_or((after.trim(), "i64"));
                    let in_val = resolve_val(ln, val_s.trim(), val_map)?;
                    let ty = parse_type(ln, ty_s.trim())?;
                    operands.push(crate::node::AsmOperand::InOut {
                        reg,
                        in_val,
                        ty,
                        late,
                    });
                } else if let Some(imm_s) = p.strip_prefix("const ") {
                    let imm = imm_s
                        .trim()
                        .parse::<i64>()
                        .map_err(|_| ParseError::new(ln, format!("invalid asm const `{imm_s}`")))?;
                    operands.push(crate::node::AsmOperand::Const(imm));
                } else if let Some(sym_s) = p.strip_prefix("sym ") {
                    let sym = resolve_sym(ln, sym_s.trim(), sym_map)?;
                    operands.push(crate::node::AsmOperand::Sym(sym));
                } else if let Some(lbl_s) = p.strip_prefix("label ") {
                    let bb = bb_map
                        .get(lbl_s.trim())
                        .copied()
                        .ok_or_else(|| ParseError::new(ln, format!("unknown block `{}`", lbl_s.trim())))?;
                    operands.push(crate::node::AsmOperand::Label(bb));
                } else if let Some(cl_s) = p.strip_prefix("clobber(").and_then(|s| s.strip_suffix(')')) {
                    clobbers.push(parse_quoted_string(ln, cl_s.trim())?);
                } else if let Some(cc_s) = p.strip_prefix("clobber_abi(").and_then(|s| s.strip_suffix(')')) {
                    let name = parse_quoted_string(ln, cc_s.trim())?;
                    clobber_abi = Some(match name.as_str() {
                        "c" | "C" => CallConv::C,
                        "cold" => CallConv::Cold,
                        "preserve" => CallConv::Preserve,
                        _ => CallConv::Fast,
                    });
                } else if let Some(opt_s) = p.strip_prefix("options(").and_then(|s| s.strip_suffix(')')) {
                    let s = opt_s.trim();
                    options = if let Some(hex) = s.strip_prefix("0x") {
                        u16::from_str_radix(hex, 16).unwrap_or(0)
                    } else {
                        s.parse::<u16>().unwrap_or(0)
                    };
                }
            }
            return Ok(Some(func.inline_asm(crate::node::InlineAsmData {
                template,
                operands,
                clobbers,
                clobber_abi,
                options,
            })));
        }
        "trap" => {
            let reason = match rest {
                "bounds_check" => TrapReason::BoundsCheck,
                "int_overflow" => TrapReason::IntOverflow,
                "div_by_zero" => TrapReason::DivByZero,
                "abort" => TrapReason::Abort,
                "thread_exit" => TrapReason::ThreadExit,
                _ => TrapReason::Unreachable,
            };
            func.trap(reason);
            return Ok(Some(Vec::new()));
        }
        "stack.slot" => {
            let mut size = 8u32;
            let mut align = 8u32;
            for part in rest.split(',') {
                let p = part.trim();
                if let Some(v) = p.strip_prefix("size=") {
                    size = v.trim().parse().unwrap_or(8);
                } else if let Some(v) = p.strip_prefix("align=") {
                    align = v.trim().parse().unwrap_or(8);
                }
            }
            return Ok(Some(alloc::vec![func.stack_slot(size, align)]));
        }
        "stack.alloc_dyn" => {
            let parts = split_top_level_commas(rest);
            let bytes = resolve_val(ln, parts[0], val_map)?;
            let align = parts
                .get(1)
                .and_then(|s| s.strip_prefix("align="))
                .and_then(|v| v.trim().parse::<u32>().ok())
                .unwrap_or(16);
            return Ok(Some(alloc::vec![func.stack_alloc_dyn(bytes, align)]));
        }
        "mem.copy" | "mem.move" => {
            let parts = split_top_level_commas(rest);
            if parts.len() != 3 {
                return Err(ParseError::new(ln, format!("expected `{head} %dst, %src, len`")));
            }
            let dst = resolve_val(ln, parts[0], val_map)?;
            let src = resolve_val(ln, parts[1], val_map)?;
            let is_move = head == "mem.move";
            if parts[2].starts_with('%') {
                let len = resolve_val(ln, parts[2], val_map)?;
                if is_move {
                    func.mem_move(dst, src, len);
                } else {
                    func.mem_copy(dst, src, len);
                }
            } else {
                let len = parts[2].parse::<u16>().map_err(|_| ParseError::new(ln, format!("invalid {head} length")))?;
                if is_move {
                    func.mem_move_imm(dst, src, len);
                } else {
                    func.mem_copy_imm(dst, src, len);
                }
            }
            return Ok(Some(Vec::new()));
        }
        "va.start" | "va.end" => {
            let ap = resolve_val(ln, rest, val_map)?;
            if head == "va.start" {
                func.va_start(ap);
            } else {
                func.va_end(ap);
            }
            return Ok(Some(Vec::new()));
        }
        "mem.fill" => {
            let parts = split_top_level_commas(rest);
            let dst = resolve_val(ln, parts[0], val_map)?;
            let byte = resolve_val(ln, parts[1], val_map)?;
            if parts[2].starts_with('%') {
                let len = resolve_val(ln, parts[2], val_map)?;
                func.mem_fill(dst, byte, len);
            } else {
                let len = parts[2].parse::<u16>().map_err(|_| ParseError::new(ln, "invalid mem.fill length"))?;
                func.mem_fill_imm(dst, byte, len);
            }
            return Ok(Some(Vec::new()));
        }
        "mem.prefetch" => {
            let ptr = resolve_val(ln, rest, val_map)?;
            func.mem_prefetch(ptr);
            return Ok(Some(Vec::new()));
        }
        s if s.starts_with("mem.fence.") => {
            let order = parse_mem_order(ln, &s[10..])?;
            func.mem_fence(order);
            return Ok(Some(Vec::new()));
        }
        "cpu.spin_hint" => {
            func.spin_hint();
            return Ok(Some(Vec::new()));
        }
        "gpu.barrier" | "gpu.subgroup_barrier" => {
            let mut mem = 0u32;
            for tok in rest.split(',').map(str::trim).filter(|t| !t.is_empty()) {
                mem |= match tok {
                    "device" => GpuOp::MEM_DEVICE,
                    "group" => GpuOp::MEM_GROUP,
                    _ => return Err(ParseError::new(ln, format!("unknown gpu.barrier memory `{tok}`"))),
                };
            }
            if head == "gpu.barrier" {
                func.gpu_barrier(mem);
            } else {
                func.gpu_subgroup_barrier(mem);
            }
            return Ok(Some(Vec::new()));
        }
        "gpu.is_first" => return Ok(Some(alloc::vec![func.gpu_is_first()])),
        "gpu.ballot" | "gpu.any" | "gpu.all" | "gpu.quad.ballot" | "gpu.quad.any" | "gpu.quad.all" => {
            let op = GpuOp::from_name(&head[4..]).unwrap();
            let c = resolve_val(ln, rest, val_map)?;
            return Ok(Some(alloc::vec![func.gpu_vote(op, c)]));
        }
        s if s.starts_with("gpu.") => {
            match GpuOp::from_name(&s[4..]) {
                Some(op) if op.is_query() => return Ok(Some(alloc::vec![func.gpu_query(op)])),
                Some(op) => {
                    return Err(ParseError::new(
                        ln,
                        format!("gpu.{} needs a value type: `i32.gpu.{}`", op.as_str(), op.as_str()),
                    ))
                }
                None => return Err(ParseError::new(ln, format!("unknown GPU operation `{s}`"))),
            }
        }
        s if s.starts_with("air.") || s.starts_with("nvptx.") => {
            let desc = crate::intrinsics::lookup_by_name(s)
                .ok_or_else(|| ParseError::new(ln, format!("unknown target intrinsic `{s}`")))?;
            let mut args = Vec::new();
            let rest_trimmed = rest.trim();
            if !rest_trimmed.is_empty() {
                for a in split_top_level_commas(rest_trimmed) {
                    args.push(resolve_val(ln, a, val_map)?);
                }
            }
            if args.len() != desc.params.len() {
                return Err(ParseError::new(
                    ln,
                    format!("`{s}` expects {} operands, got {}", desc.params.len(), args.len()),
                ));
            }
            let v = func.target_intrinsic(desc.id, &args);
            return Ok(Some(if desc.ret == Type::Void { Vec::new() } else { alloc::vec![v] }));
        }
        "frame.addr" => return Ok(Some(alloc::vec![func.frame_addr()])),
        "frame.return_addr" => return Ok(Some(alloc::vec![func.return_addr()])),
        "call" | "tailcall" | "call.indirect" | "tailcall.indirect" => {
            let (callee_str, arg_list) = split_call_syntax(rest);
            let (args, attrs, fixed) = parse_call_args(ln, &arg_list, val_map)?;
            let indirect = head.ends_with(".indirect");
            let callee_ptr = if indirect { Some(resolve_val(ln, callee_str, val_map)?) } else { None };
            let sym = if indirect { None } else { Some(resolve_sym(ln, callee_str, sym_map)?) };
            if fixed.is_some() && head.starts_with("tailcall") {
                return Err(ParseError::new(ln, "a tail call can't be variadic"));
            }
            let results = if head.starts_with("tailcall") {
                match (sym, callee_ptr) {
                    (Some(s), _) => func.tail_call(s, &args),
                    (_, Some(p)) => func.tail_call_indirect(p, &args),
                    _ => unreachable!(),
                }
                Vec::new()
            } else {
                let ret_tys = extract_call_ret_tys(ln, rest)?;
                // With no `-> type`, a call whose result is used returns i64; otherwise nothing.
                let ret_ty = ret_tys.first().copied().unwrap_or(if has_lhs { Type::I64 } else { Type::Void });
                if fixed.is_some() && (head.starts_with("tailcall") || ret_tys.len() > 1) {
                    return Err(ParseError::new(ln, "a variadic call has at most one result"));
                }
                match (sym, callee_ptr, ret_tys.len() > 1) {
                    (Some(s), _, false) if fixed.is_some() => alloc::vec![func.call_variadic(s, fixed.unwrap(), &args, ret_ty)],
                    (_, Some(p), false) if fixed.is_some() => {
                        alloc::vec![func.call_indirect_variadic(p, fixed.unwrap(), &args, ret_ty)]
                    }
                    (Some(s), _, true) => func.call_multi(s, &args, &ret_tys),
                    (Some(s), _, false) => alloc::vec![func.call(s, &args, ret_ty)],
                    (_, Some(p), true) => func.call_indirect_multi(p, &args, &ret_tys),
                    (_, Some(p), false) => alloc::vec![func.call_indirect(p, &args, ret_ty)],
                    _ => unreachable!(),
                }
            };
            if !attrs.is_empty() {
                let call = match results.first() {
                    Some(&v) => v,
                    None => *func.blocks[func.current_block.index()].insts.last().unwrap(),
                };
                func.set_call_param_attrs(call, &attrs);
            }
            return Ok(Some(if results.first().is_some_and(|&v| func.insts[v.index()].ty == Type::Void) {
                Vec::new()
            } else {
                results
            }));
        }
        "call.unwind" | "call.indirect.unwind" => {
            let (call_part, after_arrow) = rest
                .split_once("->")
                .ok_or_else(|| ParseError::new(ln, "expected `->` in `call.unwind`"))?;
            let (call_head, ret_tys) = if let Some((ch, rt_str)) = call_part.split_once(':') {
                (ch.trim(), parse_return_types(ln, rt_str.trim())?)
            } else {
                (call_part.trim(), Vec::new())
            };
            let (callee_str, arg_list) = split_call_syntax(call_head);
            let (args, call_attrs, fixed) = parse_call_args(ln, &arg_list, val_map)?;
            if fixed.is_some() {
                return Err(ParseError::new(ln, "`call.unwind` can't be variadic"));
            }
            let default_ret = if has_lhs { Type::I64 } else { Type::Void };
            let branch_parts = split_top_level_commas(after_arrow);
            if branch_parts.len() != 2 {
                return Err(ParseError::new(
                    ln,
                    "expected `-> normal_bb(...), unwind unwind_bb(...)` in `call.unwind`",
                ));
            }
            let (normal_bb, normal_args) =
                parse_bb_and_args(ln, branch_parts[0], val_map, bb_map)?;
            let unwind_str = branch_parts[1]
                .strip_prefix("unwind")
                .map(|s| s.trim())
                .unwrap_or(branch_parts[1]);
            let (unwind_bb, unwind_args) = parse_bb_and_args(ln, unwind_str, val_map, bb_map)?;

            let results = if head == "call.indirect.unwind" {
                let callee_ptr = resolve_val(ln, callee_str, val_map)?;
                if ret_tys.len() > 1 {
                    func.call_indirect_unwind_multi(
                        callee_ptr, &args, &ret_tys, normal_bb, &normal_args, unwind_bb, &unwind_args,
                    )
                } else {
                    let ret_ty = ret_tys.first().copied().unwrap_or(default_ret);
                    alloc::vec![func.call_indirect_unwind(
                        callee_ptr, &args, ret_ty, normal_bb, &normal_args, unwind_bb, &unwind_args,
                    )]
                }
            } else {
                let sym = resolve_sym(ln, callee_str, sym_map)?;
                if ret_tys.len() > 1 {
                    func.call_unwind_multi(sym, &args, &ret_tys, normal_bb, &normal_args, unwind_bb, &unwind_args)
                } else {
                    let ret_ty = ret_tys.first().copied().unwrap_or(default_ret);
                    alloc::vec![func.call_unwind(sym, &args, ret_ty, normal_bb, &normal_args, unwind_bb, &unwind_args)]
                }
            };
            if !call_attrs.is_empty() {
                func.set_call_param_attrs(results[0], &call_attrs);
            }
            return Ok(Some(results));
        }
        "resume.unwind" => {
            let exn = resolve_val(ln, rest, val_map)?;
            func.resume_unwind(exn);
            return Ok(Some(Vec::new()));
        }
        _ if head.starts_with("mem.fence") => {
            let order = match head.strip_prefix("mem.fence.").unwrap_or("seqcst") {
                "relaxed" => MemOrder::Relaxed,
                "acquire" => MemOrder::Acquire,
                "release" => MemOrder::Release,
                "acqrel" => MemOrder::AcqRel,
                _ => MemOrder::SeqCst,
            };
            func.mem_fence(order);
            return Ok(Some(Vec::new()));
        }
        _ => {}
    }

    Ok(None)
}
