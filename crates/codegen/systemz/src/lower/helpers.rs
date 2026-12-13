//! IBM z/Architecture register/addressing helpers, constant materialization, and block-param moves.

use super::*;
use obsidian_abi::RegBank;

pub(super) fn emit(code: &mut Vec<u8>, inst: EncodedInst) {
    code.extend_from_slice(inst.as_slice());
}

#[inline]
pub(super) fn gpr_from_id(id: u8) -> Gpr {
    Gpr::ALL[(id & 0x0F) as usize]
}

pub(super) fn mem_sp(disp: i32) -> MemBx<Gpr> {
    MemBx::base_disp(SP, Disp20::try_new(disp).unwrap_or(Disp20::ZERO))
}

pub(super) fn mem_base(base: Gpr, disp: i32) -> MemBx<Gpr> {
    debug_assert!(base.can_be_base_or_index(), "R0 cannot be used as SystemZ memory base");
    MemBx::base_disp(base, Disp20::try_new(disp).unwrap_or(Disp20::ZERO))
}

/// Materializes an arbitrary 64-bit constant into `dst`.
pub(super) fn emit_const_i64(code: &mut Vec<u8>, dst: Gpr, val: i64) {
    if let Ok(imm16) = i16::try_from(val) {
        emit(code, encode::lghi(dst, imm16));
    } else if let Ok(imm32) = i32::try_from(val) {
        emit(code, encode::lgfi(dst, imm32));
    } else {
        let u = val as u64;
        let hi = (u >> 32) as u32;
        let lo = u as u32;
        if hi == 0 {
            emit(code, encode::llilf(dst, lo));
        } else {
            emit(code, encode::llihf(dst, hi));
            if lo != 0 {
                emit(code, encode::iilf(dst, lo));
            }
        }
    }
}

/// Loads `val` into a GPR (returns its allocated GPR directly, or reloads from spill slot into `scratch`).
pub(super) fn load_gpr(
    code: &mut Vec<u8>,
    ra: &RegAllocResult,
    val: ir::Value,
    scratch: Gpr,
    frame_base_off: i32,
) -> Gpr {
    match ra.loc(val) {
        ArgLoc::Reg { hw_reg, .. } => gpr_from_id(hw_reg),
        ArgLoc::Stack { offset, .. } => {
            emit(code, encode::lg(scratch, mem_sp(frame_base_off + offset)));
            scratch
        }
        ArgLoc::RegPair { lo_reg, .. } => gpr_from_id(lo_reg),
    }
}

/// Stores `src_reg` into `val`'s assigned register or stack spill slot.
pub(super) fn store_gpr(
    code: &mut Vec<u8>,
    ra: &RegAllocResult,
    val: ir::Value,
    src_reg: Gpr,
    frame_base_off: i32,
) {
    match ra.loc(val) {
        ArgLoc::Reg { hw_reg, .. } => {
            let dst = gpr_from_id(hw_reg);
            if dst != src_reg {
                emit(code, encode::lgr(dst, src_reg));
            }
        }
        ArgLoc::Stack { offset, .. } => {
            emit(code, encode::stg(src_reg, mem_sp(frame_base_off + offset)));
        }
        ArgLoc::RegPair { lo_reg, .. } => {
            let dst = gpr_from_id(lo_reg);
            if dst != src_reg {
                emit(code, encode::lgr(dst, src_reg));
            }
        }
    }
}

/// Returns `val`'s assigned GPR if it lives in a register, otherwise `scratch`.
pub(super) fn dst_gpr(ra: &RegAllocResult, val: ir::Value, scratch: Gpr) -> Gpr {
    match ra.loc(val) {
        ArgLoc::Reg { hw_reg, .. } => gpr_from_id(hw_reg),
        ArgLoc::RegPair { lo_reg, .. } => gpr_from_id(lo_reg),
        ArgLoc::Stack { .. } => scratch,
    }
}

/// Loads a pointer value into a guaranteed non-R0 base register (`R1` if spilled or `R0`).
pub(super) fn load_base_gpr(
    code: &mut Vec<u8>,
    ra: &RegAllocResult,
    val: ir::Value,
    frame_base_off: i32,
) -> Gpr {
    let r = load_gpr(code, ra, val, SCRATCH1, frame_base_off);
    if r == Gpr::R0 {
        emit(code, encode::lgr(SCRATCH1, Gpr::R0));
        SCRATCH1
    } else {
        r
    }
}

/// Emits parallel register/spill moves for block-parameter handoff `(dst_val <- src_val)`
/// using `SCRATCH0`/`SCRATCH1` to break cycles safely.
pub(super) fn emit_block_param_moves(
    code: &mut Vec<u8>,
    ra: &RegAllocResult,
    dst_params: &[ir::Value],
    src_args: &[ir::Value],
    frame_base_off: i32,
) {
    let n = dst_params.len().min(src_args.len());
    if n == 0 {
        return;
    }

    let mut reg_moves: Vec<(Gpr, Gpr)> = Vec::new();
    let mut spill_writes: Vec<(ir::Value, ir::Value)> = Vec::new();
    let mut spill_loads: Vec<(ir::Value, Gpr)> = Vec::new();

    for i in 0..n {
        let s = src_args[i];
        let d = dst_params[i];
        if ra.loc(s) == ra.loc(d) {
            continue;
        }
        // Only GPRs (and GPR pairs) are moved here: this backend has no float or vector
        // lowering, and a vector register number read as a GPR could alias the scratch register.
        match (ra.loc(s), ra.loc(d)) {
            (
                ArgLoc::Reg { bank: RegBank::Gpr, hw_reg: sr },
                ArgLoc::Reg { bank: RegBank::Gpr, hw_reg: dr },
            ) => {
                reg_moves.push((gpr_from_id(sr), gpr_from_id(dr)));
            }
            (
                ArgLoc::RegPair { bank: RegBank::Gpr, lo_reg: sl, hi_reg: sh },
                ArgLoc::RegPair { bank: RegBank::Gpr, lo_reg: dl, hi_reg: dh },
            ) => {
                reg_moves.push((gpr_from_id(sl), gpr_from_id(dl)));
                reg_moves.push((gpr_from_id(sh), gpr_from_id(dh)));
            }
            (ArgLoc::Reg { bank, .. } | ArgLoc::RegPair { bank, .. }, _) if bank != RegBank::Gpr => {}
            (_, ArgLoc::Reg { bank, .. } | ArgLoc::RegPair { bank, .. }) if bank != RegBank::Gpr => {}
            (_, ArgLoc::Stack { .. }) => {
                spill_writes.push((s, d));
            }
            (ArgLoc::Stack { .. }, ArgLoc::Reg { hw_reg: dr, .. }) => {
                spill_loads.push((s, gpr_from_id(dr)));
            }
            _ => {}
        }
    }

    for (s, d) in spill_writes {
        let r = load_gpr(code, ra, s, SCRATCH0, frame_base_off);
        store_gpr(code, ra, d, r, frame_base_off);
    }

    // Sequentialize the parallel moves: emit any move whose destination no other move still
    // reads; when only cycles are left, park one source in SCRATCH0 (reserved, so never a move's
    // source or destination) and redirect its readers there.
    reg_moves.retain(|&(src, dst)| src != dst);
    while !reg_moves.is_empty() {
        if let Some(pos) = reg_moves
            .iter()
            .position(|&(_, dst)| !reg_moves.iter().any(|&(src, _)| src == dst))
        {
            let (src, dst) = reg_moves.swap_remove(pos);
            if src != dst {
                emit(code, encode::lgr(dst, src));
            }
        } else {
            let (src, dst) = reg_moves[0];
            emit(code, encode::lgr(SCRATCH0, src));
            reg_moves[0] = (SCRATCH0, dst);
            for m in &mut reg_moves[1..] {
                if m.0 == src {
                    m.0 = SCRATCH0;
                }
            }
        }
        reg_moves.retain(|&(src, dst)| src != dst);
    }

    for (s, dst) in spill_loads {
        let r = load_gpr(code, ra, s, dst, frame_base_off);
        if r != dst {
            emit(code, encode::lgr(dst, r));
        }
    }
}

pub(super) fn cond_mask_for_cc(cc: ir::IntCC) -> (CondMask, bool) {
    match cc {
        ir::IntCC::Eq => (CondMask::E, false),
        ir::IntCC::Ne => (CondMask::NE_CMP, false),
        ir::IntCC::Slt => (CondMask::L, false),
        ir::IntCC::Sle => (CondMask::LE, false),
        ir::IntCC::Sgt => (CondMask::H, false),
        ir::IntCC::Sge => (CondMask::HE, false),
        ir::IntCC::Ult => (CondMask::L, true),
        ir::IntCC::Ule => (CondMask::LE, true),
        ir::IntCC::Ugt => (CondMask::H, true),
        ir::IntCC::Uge => (CondMask::HE, true),
    }
}

