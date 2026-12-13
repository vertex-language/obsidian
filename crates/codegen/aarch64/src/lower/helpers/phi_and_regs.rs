//! AArch64 block-argument parallel moves, FP comparisons/loads/stores, and regalloc register helpers.

use super::super::*;
use super::{emit_aarch64_load, emit_aarch64_store, emit_materialize_const};

pub(in crate::lower) fn emit_single_block_arg_move(
    code: &mut Vec<u8>,
    func: &ir::Function,
    ra: &RegAllocResult,
    param_val: ir::Value,
    arg_val: ir::Value,
) {
    let ty = func.insts[param_val.index()].ty;
    if ty == ir::Type::I128 {
        let sl = load_i128_half(code, func, ra, arg_val, false, Gpr::X16);
        let sh = load_i128_half(code, func, ra, arg_val, true, Gpr::X17);
        commit_i128_pair(code, ra, param_val, sl, sh);
        return;
    }
    if matches!(ty, ir::Type::F32 | ir::Type::F64 | ir::Type::V128) {
        if let Some(dst_vec) = ra.loc(param_val).as_aarch64_vec() {
            let src_vec = load_val_vec(code, func, ra, arg_val, dst_vec, Gpr::X16);
            if dst_vec != src_vec {
                if ty == ir::Type::F32 {
                    emit(code, encode::fmov_f32_rr(dst_vec, src_vec));
                } else if ty == ir::Type::F64 {
                    emit(code, encode::fmov_f64_rr(dst_vec, src_vec));
                } else {
                    emit(code, encode::mov_v16b(dst_vec, src_vec));
                }
            }
        } else {
            let src_vec = load_val_vec(code, func, ra, arg_val, VecReg::V16, Gpr::X16);
            commit_dst_vec(code, func, ra, param_val, src_vec);
        }
    } else if let Some(dst_reg) = ra.loc(param_val).as_aarch64_gpr() {
        let src_reg = load_val_gpr(code, func, ra, arg_val, dst_reg);
        if dst_reg != src_reg {
            emit(code, encode::mov64_rr(dst_reg, src_reg));
        }
    } else {
        let src_reg = load_val_gpr(code, func, ra, arg_val, Gpr::X16);
        commit_dst_gpr(code, ra, param_val, src_reg);
    }
}

pub(in crate::lower) fn emit_block_arg_moves(
    code: &mut Vec<u8>,
    func: &ir::Function,
    ra: &RegAllocResult,
    target_bb: ir::Block,
    args: &[ir::Value],
) {
    let params = &func.blocks[target_bb.index()].params;
    let n = params.len().min(args.len());
    if n == 0 {
        return;
    }

    // Collect non-trivial moves, skipping self-copies where `param` and `arg` share the same reg/spill.
    let mut pending: Vec<(ir::Value, ir::Value)> = Vec::with_capacity(n);
    for (&param_val, &arg_val) in params[..n].iter().zip(args[..n].iter()) {
        let dst_loc = ra.loc(param_val);
        let src_loc = ra.loc(arg_val);
        let is_self_reg = dst_loc.is_reg() && dst_loc == src_loc;
        let is_self_spill = !dst_loc.is_reg()
            && !src_loc.is_reg()
            && ra.spill_sp_offset(param_val).is_some()
            && ra.spill_sp_offset(param_val) == ra.spill_sp_offset(arg_val);
        if is_self_reg || is_self_spill {
            continue;
        }
        pending.push((param_val, arg_val));
    }

    // Greedily schedule acyclic moves whose destination is not read by any other pending move:
    loop {
        let ready = (0..pending.len()).find(|&i| {
            let dst_val = pending[i].0;
            let dst_loc = ra.loc(dst_val);
            let dst_spill = ra.spill_sp_offset(dst_val);
            !(0..pending.len()).any(|j| {
                if j == i {
                    return false;
                }
                let src_val = pending[j].1;
                let src_loc = ra.loc(src_val);
                if dst_loc.is_reg() && locs_overlap(dst_loc, src_loc) {
                    return true;
                }
                if !dst_loc.is_reg() && dst_spill.is_some() && !src_loc.is_reg() {
                    return ra.spill_sp_offset(src_val) == dst_spill;
                }
                false
            })
        });
        if let Some(idx) = ready {
            let (param_val, arg_val) = pending.swap_remove(idx);
            emit_single_block_arg_move(code, func, ra, param_val, arg_val);
        } else {
            break;
        }
    }

    if pending.is_empty() {
        return;
    }

    // Any remaining moves form pure cycles: resolve safely via 16-byte-aligned stack pushes:
    let m = pending.len();
    let neg16 = PairOffset7::try_new_64(-16).unwrap();
    let pos16 = PairOffset7::try_new_64(16).unwrap();
    for (k, &(param_val, arg_val)) in pending.iter().enumerate() {
        let sp_shift = (k as i32) * 16;
        let ty = func.insts[param_val.index()].ty;
        if ty == ir::Type::I128 {
            let sl = load_i128_half_shifted(code, func, ra, arg_val, false, Gpr::X16, sp_shift);
            let sh = load_i128_half_shifted(code, func, ra, arg_val, true, Gpr::X17, sp_shift);
            emit(code, encode::stp64_pre(GprOrXzr::Gpr(sl), GprOrXzr::Gpr(sh), GprOrSp::Sp, neg16));
        } else if ty == ir::Type::V128 {
            let src_vec = if let Some(v) = ra.loc(arg_val).as_aarch64_vec() {
                v
            } else if func.insts[arg_val.index()].op == ir::Opcode::Const {
                emit(code, encode::fmov_f64_x64(VecReg::V16, GprOrXzr::Xzr));
                VecReg::V16
            } else if let Some(sp_off) = ra.spill_sp_offset(arg_val) {
                emit_aarch64_fp_load(code, VecReg::V16, frame_reg(ra), frame_off(ra, sp_off, sp_shift), ir::Type::V128);
                VecReg::V16
            } else {
                emit(code, encode::fmov_f64_x64(VecReg::V16, GprOrXzr::Xzr));
                VecReg::V16
            };
            emit(code, encode::sub64_imm(GprOrSp::Sp, GprOrSp::Sp, 16, false));
            emit_aarch64_fp_store(code, src_vec, GprOrSp::Sp, 0, ir::Type::V128);
        } else if matches!(ty, ir::Type::F32 | ir::Type::F64) {
            if let Some(src_vec) = ra.loc(arg_val).as_aarch64_vec() {
                emit(code, encode::fmov_x64_f64(GprOrXzr::Gpr(Gpr::X16), src_vec));
            } else if func.insts[arg_val.index()].op == ir::Opcode::Const {
                let bits = func.const_bits(arg_val).unwrap_or(0);
                emit_materialize_const(code, Gpr::X16, bits);
            } else if let Some(sp_off) = ra.spill_sp_offset(arg_val) {
                let ld_ty = if ty == ir::Type::F32 { ir::Type::I32 } else { ir::Type::I64 };
                emit_aarch64_load(code, Gpr::X16, frame_reg(ra), frame_off(ra, sp_off, sp_shift), ld_ty, None);
            } else {
                emit_materialize_const(code, Gpr::X16, 0);
            }
            emit(code, encode::stp64_pre(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Xzr, GprOrSp::Sp, neg16));
        } else {
            let src_reg = if let Some(r) = ra.loc(arg_val).as_aarch64_gpr() {
                r
            } else if func.insts[arg_val.index()].op == ir::Opcode::StackSlot {
                let slot_off = ra.stack_slot_sp_offset(arg_val).unwrap_or(0);
                emit_base_plus_offset(code, Gpr::X16, frame_reg(ra), frame_off(ra, slot_off, sp_shift));
                Gpr::X16
            } else if func.insts[arg_val.index()].op == ir::Opcode::Const {
                let bits = func.const_bits(arg_val).unwrap_or(0);
                emit_materialize_const(code, Gpr::X16, bits);
                Gpr::X16
            } else if let Some(sp_off) = ra.spill_sp_offset(arg_val) {
                emit_aarch64_load(code, Gpr::X16, frame_reg(ra), frame_off(ra, sp_off, sp_shift), ir::Type::I64, None);
                Gpr::X16
            } else {
                emit_materialize_const(code, Gpr::X16, 0);
                Gpr::X16
            };
            emit(code, encode::stp64_pre(GprOrXzr::Gpr(src_reg), GprOrXzr::Xzr, GprOrSp::Sp, neg16));
        }
    }

    for k in (0..m).rev() {
        let param_val = pending[k].0;
        let sp_shift = (k as i32) * 16;
        let ty = func.insts[param_val.index()].ty;
        if ty == ir::Type::I128 {
            emit(code, encode::ldp64_post(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17), GprOrSp::Sp, pos16));
            commit_i128_pair_shifted(code, ra, param_val, Gpr::X16, Gpr::X17, sp_shift);
            continue;
        }
        if ty == ir::Type::V128 {
            if let Some(dst_vec) = ra.loc(param_val).as_aarch64_vec() {
                emit_aarch64_fp_load(code, dst_vec, GprOrSp::Sp, 0, ir::Type::V128);
                emit(code, encode::add64_imm(GprOrSp::Sp, GprOrSp::Sp, 16, false));
            } else {
                emit_aarch64_fp_load(code, VecReg::V16, GprOrSp::Sp, 0, ir::Type::V128);
                emit(code, encode::add64_imm(GprOrSp::Sp, GprOrSp::Sp, 16, false));
                if let Some(sp_off) = ra.spill_sp_offset(param_val) {
                    emit_aarch64_fp_store(code, VecReg::V16, frame_reg(ra), frame_off(ra, sp_off, sp_shift), ir::Type::V128);
                }
            }
            continue;
        }
        emit(code, encode::ldp64_post(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Xzr, GprOrSp::Sp, pos16));
        if matches!(ty, ir::Type::F32 | ir::Type::F64) {
            if let Some(dst_vec) = ra.loc(param_val).as_aarch64_vec() {
                emit(code, encode::fmov_f64_x64(dst_vec, GprOrXzr::Gpr(Gpr::X16)));
            } else if let Some(sp_off) = ra.spill_sp_offset(param_val) {
                let st_ty = if ty == ir::Type::F32 { ir::Type::I32 } else { ir::Type::I64 };
                emit_aarch64_store(code, Gpr::X16, frame_reg(ra), frame_off(ra, sp_off, sp_shift), st_ty);
            }
        } else if let Some(dst_reg) = ra.loc(param_val).as_aarch64_gpr() {
            emit(code, encode::mov64_rr(dst_reg, Gpr::X16));
        } else if let Some(sp_off) = ra.spill_sp_offset(param_val) {
            emit_aarch64_store(code, Gpr::X16, frame_reg(ra), frame_off(ra, sp_off, sp_shift), ir::Type::I64);
        }
    }
}

pub(in crate::lower) fn emit_fcmp_flags(
    code: &mut Vec<u8>,
    func: &ir::Function,
    ra: &RegAllocResult,
    fcmp_node: &ir::InstNode,
) -> CondCode {
    let fcc = ir::FloatCC::from_raw(fcmp_node.subop).unwrap_or(ir::FloatCC::Eq);
    let lhs_val = ir::Value(fcmp_node.args[0]);
    let rhs_val = ir::Value(fcmp_node.args[1]);
    let op_ty = func.value_type(lhs_val);
    let lhs = load_val_vec(code, func, ra, lhs_val, VecReg::V16, Gpr::X16);
    let rhs = load_val_vec(code, func, ra, rhs_val, VecReg::V17, Gpr::X17);
    if op_ty == ir::Type::F32 {
        emit(code, encode::fcmp_f32(lhs, rhs));
    } else {
        emit(code, encode::fcmp_f64(lhs, rhs));
    }
    match fcc {
        ir::FloatCC::Eq  => CondCode::EQ,
        ir::FloatCC::Ne  => CondCode::NE,
        ir::FloatCC::Lt  => CondCode::MI,
        ir::FloatCC::Le  => CondCode::LS,
        ir::FloatCC::Gt  => CondCode::GT,
        ir::FloatCC::Ge  => CondCode::GE,
        ir::FloatCC::Ord => CondCode::VC,
        ir::FloatCC::Uno => CondCode::VS,
    }
}

pub(in crate::lower) fn emit_aarch64_fp_load(
    code: &mut Vec<u8>,
    dst: VecReg,
    base: GprOrSp,
    offset: i32,
    ty: ir::Type,
) {
    let scale: i32 = match ty {
        ir::Type::F32 => 4,
        ir::Type::V128 => 16,
        _ => 8,
    };
    if offset >= 0 && (offset % scale) == 0 && (offset / scale) <= 4095 {
        let scaled = (offset / scale) as u16;
        match ty {
            ir::Type::F32 => emit(code, encode::ldr_f32_uimm(dst, base, scaled)),
            ir::Type::V128 => emit(code, encode::ldr_q_uoff(dst, base, scaled)),
            _ => emit(code, encode::ldr_f64_uimm(dst, base, scaled)),
        }
        return;
    }
    if (-256..=255).contains(&offset) {
        let simm9 = offset as i16;
        match ty {
            ir::Type::F32 => emit(code, encode::ldur_f32(dst, base, simm9)),
            ir::Type::V128 => emit(code, encode::ldur_q(dst, base, simm9)),
            _ => emit(code, encode::ldur_f64(dst, base, simm9)),
        }
        return;
    }
    emit_base_plus_offset(code, Gpr::X16, base, offset);
    match ty {
        ir::Type::F32 => emit(code, encode::ldr_f32_uimm(dst, GprOrSp::Gpr(Gpr::X16), 0)),
        ir::Type::V128 => emit(code, encode::ldr_q_uoff(dst, GprOrSp::Gpr(Gpr::X16), 0)),
        _ => emit(code, encode::ldr_f64_uimm(dst, GprOrSp::Gpr(Gpr::X16), 0)),
    }
}

pub(in crate::lower) fn emit_aarch64_fp_store(
    code: &mut Vec<u8>,
    src: VecReg,
    base: GprOrSp,
    offset: i32,
    ty: ir::Type,
) {
    let scale: i32 = match ty {
        ir::Type::F32 => 4,
        ir::Type::V128 => 16,
        _ => 8,
    };
    if offset >= 0 && (offset % scale) == 0 && (offset / scale) <= 4095 {
        let scaled = (offset / scale) as u16;
        match ty {
            ir::Type::F32 => emit(code, encode::str_f32_uimm(src, base, scaled)),
            ir::Type::V128 => emit(code, encode::str_q_uoff(src, base, scaled)),
            _ => emit(code, encode::str_f64_uimm(src, base, scaled)),
        }
        return;
    }
    if (-256..=255).contains(&offset) {
        let simm9 = offset as i16;
        match ty {
            ir::Type::F32 => emit(code, encode::stur_f32(src, base, simm9)),
            ir::Type::V128 => emit(code, encode::stur_q(src, base, simm9)),
            _ => emit(code, encode::stur_f64(src, base, simm9)),
        }
        return;
    }
    emit_base_plus_offset(code, Gpr::X16, base, offset);
    match ty {
        ir::Type::F32 => emit(code, encode::str_f32_uimm(src, GprOrSp::Gpr(Gpr::X16), 0)),
        ir::Type::V128 => emit(code, encode::str_q_uoff(src, GprOrSp::Gpr(Gpr::X16), 0)),
        _ => emit(code, encode::str_f64_uimm(src, GprOrSp::Gpr(Gpr::X16), 0)),
    }
}

#[inline]
pub(in crate::lower) fn dst_vec(ra: &RegAllocResult, val: ir::Value, scratch: VecReg) -> VecReg {
    ra.loc(val).as_aarch64_vec().unwrap_or(scratch)
}

pub(in crate::lower) fn load_val_vec(
    code: &mut Vec<u8>,
    func: &ir::Function,
    ra: &RegAllocResult,
    val: ir::Value,
    scratch: VecReg,
    gpr_scratch: Gpr,
) -> VecReg {
    if let Some(reg) = ra.loc(val).as_aarch64_vec() {
        return reg;
    }
    let node = func.insts[val.index()];
    if node.op == ir::Opcode::Const {
        let bits = func.const_bits(val).unwrap_or(0);
        if bits == 0 {
            if node.ty == ir::Type::F32 {
                emit(code, encode::fmov_f32_w32(scratch, GprOrXzr::Xzr));
            } else {
                emit(code, encode::fmov_f64_x64(scratch, GprOrXzr::Xzr));
            }
        } else if node.ty == ir::Type::F32 {
            emit_materialize_const(code, gpr_scratch, (bits as u32) as u64);
            emit(code, encode::fmov_f32_w32(scratch, GprOrXzr::Gpr(gpr_scratch)));
        } else {
            emit_materialize_const(code, gpr_scratch, bits);
            emit(code, encode::fmov_f64_x64(scratch, GprOrXzr::Gpr(gpr_scratch)));
        }
        return scratch;
    }
    if let Some(sp_off) = ra.spill_sp_offset(val) {
        emit_aarch64_fp_load(code, scratch, frame_reg(ra), frame_off(ra, sp_off, 0), node.ty);
    }
    scratch
}

pub(in crate::lower) fn commit_dst_vec(
    code: &mut Vec<u8>,
    func: &ir::Function,
    ra: &RegAllocResult,
    val: ir::Value,
    src_reg: VecReg,
) {
    if let Some(sp_off) = ra.spill_sp_offset(val) {
        emit_aarch64_fp_store(code, src_reg, frame_reg(ra), frame_off(ra, sp_off, 0), func.insts[val.index()].ty);
    }
}

/// Returns the physical destination GPR for `val`, or `scratch` if `val` was spilled to the stack.
#[inline]
pub(in crate::lower) fn dst_gpr(ra: &RegAllocResult, val: ir::Value, scratch: Gpr) -> Gpr {
    ra.loc(val).as_aarch64_gpr().unwrap_or(scratch)
}

/// Ensures `val` is in a physical GPR, loading from its spill slot or rematerializing `StackSlot`/`Const` into `scratch` if needed.
pub(in crate::lower) fn load_val_gpr(
    code: &mut Vec<u8>,
    func: &ir::Function,
    ra: &RegAllocResult,
    val: ir::Value,
    scratch: Gpr,
) -> Gpr {
    if let Some(reg) = ra.loc(val).as_aarch64_gpr() {
        return reg;
    }
    if let Some(sp_off) = ra.byval_sp_offset(val) {
        emit_base_plus_offset(code, scratch, frame_reg(ra), frame_off(ra, sp_off, 0));
        return scratch;
    }
    let node = func.insts[val.index()];
    if node.op == ir::Opcode::StackSlot {
        let sp_off = ra.stack_slot_sp_offset(val).unwrap_or(0);
        emit_base_plus_offset(code, scratch, frame_reg(ra), frame_off(ra, sp_off, 0));
        return scratch;
    }
    if node.op == ir::Opcode::Const {
        let bits = func.const_bits(val).unwrap_or(0);
        emit_materialize_const(code, scratch, bits);
        return scratch;
    }
    if let Some(sp_off) = ra.spill_sp_offset(val) {
        emit_aarch64_load(code, scratch, frame_reg(ra), frame_off(ra, sp_off, 0), node.ty, None);
    }
    scratch
}

/// If `val` was spilled to the stack (`ArgLoc::Stack`), stores `src_reg` into `val`'s spill slot.
pub(in crate::lower) fn commit_dst_gpr(code: &mut Vec<u8>, ra: &RegAllocResult, val: ir::Value, src_reg: Gpr) {
    if let Some(sp_off) = ra.spill_sp_offset(val) {
        let ty = match ra.loc(val) {
            obsidian_abi::ArgLoc::Stack { size: 1, .. } => ir::Type::I8,
            obsidian_abi::ArgLoc::Stack { size: 2, .. } => ir::Type::I16,
            obsidian_abi::ArgLoc::Stack { size: 4, .. } => ir::Type::I32,
            _ => ir::Type::I64,
        };
        emit_aarch64_store(code, src_reg, frame_reg(ra), frame_off(ra, sp_off, 0), ty);
    }
}

#[inline]
pub(in crate::lower) fn gpr_of(ra: &RegAllocResult, val: ir::Value) -> Gpr {
    ra.loc(val).as_aarch64_gpr().unwrap_or(Gpr::X0)
}

#[inline]
pub(in crate::lower) fn emit(code: &mut Vec<u8>, inst: EncodedInst) {
    code.extend_from_slice(&inst.to_le_bytes());
}

// =============================================================================
// Full 128-bit Integer (`i128` / `u128`) Lowering for AArch64
// =============================================================================

pub(in crate::lower) fn locs_overlap(a: obsidian_abi::ArgLoc, b: obsidian_abi::ArgLoc) -> bool {
    use obsidian_abi::ArgLoc;
    match (a, b) {
        (ArgLoc::Reg { bank: b1, hw_reg: r1 }, ArgLoc::Reg { bank: b2, hw_reg: r2 }) => {
            b1 == b2 && r1 == r2
        }
        (
            ArgLoc::Reg { bank: b1, hw_reg: r1 },
            ArgLoc::RegPair { bank: b2, lo_reg, hi_reg },
        )
        | (
            ArgLoc::RegPair { bank: b2, lo_reg, hi_reg },
            ArgLoc::Reg { bank: b1, hw_reg: r1 },
        ) => b1 == b2 && (r1 == lo_reg || r1 == hi_reg),
        (
            ArgLoc::RegPair { bank: b1, lo_reg: l1, hi_reg: h1 },
            ArgLoc::RegPair { bank: b2, lo_reg: l2, hi_reg: h2 },
        ) => b1 == b2 && (l1 == l2 || l1 == h2 || h1 == l2 || h1 == h2),
        _ => false,
    }
}

pub(in crate::lower) fn attach_module_call_attrs(
    module: &ir::Module,
    func: &ir::Function,
) -> Option<ir::Function> {
    let mut needed: Vec<(ir::Value, Vec<ir::ParamAttr>)> = Vec::new();
    for (idx, node) in func.insts.iter().enumerate() {
        let direct_sym = if node.op == ir::Opcode::Call {
            Some(ir::Sym(node.args[0]))
        } else if node.op == ir::Opcode::CallUnwind {
            let u = &func.call_unwinds[node.args[1] as usize];
            if u.callee_ptr.is_none() {
                Some(u.sym)
            } else {
                None
            }
        } else {
            None
        };
        if let Some(sym) = direct_sym {
            let call_val = ir::Value(idx as u32);
            if func.call_param_attrs(call_val).is_empty() {
                let attrs = module.symbol_param_attrs(sym);
                if !attrs.is_empty() {
                    needed.push((call_val, attrs.to_vec()));
                }
            }
        }
    }
    if needed.is_empty() {
        None
    } else {
        let mut cloned = func.clone();
        for (cv, attrs) in needed {
            cloned.set_call_param_attrs(cv, &attrs);
        }
        Some(cloned)
    }
}

