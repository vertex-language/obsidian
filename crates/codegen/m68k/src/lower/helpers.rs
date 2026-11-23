//! Motorola 68000 register/addressing helpers, constant materialization, and block-param moves.

use super::*;

pub(super) fn emit(code: &mut Vec<u8>, inst: EncodedInst) {
    code.extend_from_slice(inst.as_slice());
}

#[inline]
pub(super) fn dreg(id: u8) -> DataReg {
    DataReg::ALL[(id & 7) as usize]
}

#[inline]
pub(super) fn areg(id: u8) -> AddrReg {
    AddrReg::ALL[(id & 7) as usize]
}

#[inline]
pub(super) fn fp_slot_ea(offset: i32) -> EffAddr {
    EffAddr::AddrDisp16(FP, -((offset + 4) as i16))
}

#[inline]
pub(super) fn mem_ea(base: AddrReg, disp: i32) -> EffAddr {
    if disp == 0 {
        EffAddr::AddrIndirect(base)
    } else {
        EffAddr::AddrDisp16(base, disp as i16)
    }
}

pub(super) fn op_size_of(ty: ir::Type) -> OpSize {
    match ty {
        ir::Type::I1 | ir::Type::I8 => OpSize::Byte,
        ir::Type::I16 => OpSize::Word,
        _ => OpSize::Long,
    }
}

pub(super) fn emit_const_dreg(code: &mut Vec<u8>, dst: DataReg, val: i32) {
    if let Ok(imm8) = i8::try_from(val) {
        emit(code, encode::moveq(dst, imm8));
    } else {
        emit(
            code,
            encode::move_ea_ea(OpSize::Long, EffAddr::Immediate(val as u32), EffAddr::DataDirect(dst)),
        );
    }
}

pub(super) fn load_dreg(code: &mut Vec<u8>, ra: &RegAllocResult, val: ir::Value, scratch: DataReg) -> DataReg {
    match ra.loc(val) {
        ArgLoc::Reg { bank: RegBank::Gpr, hw_reg } => dreg(hw_reg),
        ArgLoc::Reg { bank: RegBank::Addr, hw_reg } => {
            emit(
                code,
                encode::move_ea_ea(
                    OpSize::Long,
                    EffAddr::AddrDirect(areg(hw_reg)),
                    EffAddr::DataDirect(scratch),
                ),
            );
            scratch
        }
        ArgLoc::Reg { bank: RegBank::FloatVec, hw_reg } => dreg(hw_reg),
        ArgLoc::RegPair { lo_reg, .. } => dreg(lo_reg),
        ArgLoc::Stack { offset, .. } => {
            emit(
                code,
                encode::move_ea_ea(OpSize::Long, fp_slot_ea(offset), EffAddr::DataDirect(scratch)),
            );
            scratch
        }
    }
}

pub(super) fn load_areg(code: &mut Vec<u8>, ra: &RegAllocResult, val: ir::Value, scratch: AddrReg) -> AddrReg {
    match ra.loc(val) {
        ArgLoc::Reg { bank: RegBank::Addr, hw_reg } => areg(hw_reg),
        ArgLoc::Reg { bank: RegBank::Gpr, hw_reg } => {
            emit(code, encode::movea(OpSize::Long, EffAddr::DataDirect(dreg(hw_reg)), scratch));
            scratch
        }
        ArgLoc::Stack { offset, .. } => {
            emit(code, encode::movea(OpSize::Long, fp_slot_ea(offset), scratch));
            scratch
        }
        _ => {
            emit(code, encode::movea(OpSize::Long, EffAddr::Immediate(0), scratch));
            scratch
        }
    }
}

pub(super) fn dst_dreg(ra: &RegAllocResult, val: ir::Value, scratch: DataReg) -> DataReg {
    match ra.loc(val) {
        ArgLoc::Reg { bank: RegBank::Gpr, hw_reg } => dreg(hw_reg),
        ArgLoc::RegPair { lo_reg, .. } => dreg(lo_reg),
        _ => scratch,
    }
}

pub(super) fn dst_areg(ra: &RegAllocResult, val: ir::Value, scratch: AddrReg) -> AddrReg {
    match ra.loc(val) {
        ArgLoc::Reg { bank: RegBank::Addr, hw_reg } => areg(hw_reg),
        _ => scratch,
    }
}

pub(super) fn store_dreg(code: &mut Vec<u8>, ra: &RegAllocResult, val: ir::Value, src: DataReg) {
    match ra.loc(val) {
        ArgLoc::Reg { bank: RegBank::Gpr, hw_reg } => {
            let dst = dreg(hw_reg);
            if dst != src {
                emit(
                    code,
                    encode::move_ea_ea(OpSize::Long, EffAddr::DataDirect(src), EffAddr::DataDirect(dst)),
                );
            }
        }
        ArgLoc::Reg { bank: RegBank::Addr, hw_reg } => {
            emit(code, encode::movea(OpSize::Long, EffAddr::DataDirect(src), areg(hw_reg)));
        }
        ArgLoc::RegPair { lo_reg, .. } => {
            let dst = dreg(lo_reg);
            if dst != src {
                emit(
                    code,
                    encode::move_ea_ea(OpSize::Long, EffAddr::DataDirect(src), EffAddr::DataDirect(dst)),
                );
            }
        }
        ArgLoc::Stack { offset, .. } => {
            emit(
                code,
                encode::move_ea_ea(OpSize::Long, EffAddr::DataDirect(src), fp_slot_ea(offset)),
            );
        }
        ArgLoc::Reg { bank: RegBank::FloatVec, .. } => {}
    }
}

pub(super) fn store_areg(code: &mut Vec<u8>, ra: &RegAllocResult, val: ir::Value, src: AddrReg) {
    match ra.loc(val) {
        ArgLoc::Reg { bank: RegBank::Addr, hw_reg } => {
            let dst = areg(hw_reg);
            if dst != src {
                emit(code, encode::movea(OpSize::Long, EffAddr::AddrDirect(src), dst));
            }
        }
        ArgLoc::Reg { bank: RegBank::Gpr, hw_reg } => {
            emit(
                code,
                encode::move_ea_ea(
                    OpSize::Long,
                    EffAddr::AddrDirect(src),
                    EffAddr::DataDirect(dreg(hw_reg)),
                ),
            );
        }
        ArgLoc::Stack { offset, .. } => {
            emit(
                code,
                encode::move_ea_ea(OpSize::Long, EffAddr::AddrDirect(src), fp_slot_ea(offset)),
            );
        }
        _ => {}
    }
}

pub(super) fn emit_block_param_moves(
    code: &mut Vec<u8>,
    ra: &RegAllocResult,
    dst_params: &[ir::Value],
    src_args: &[ir::Value],
) {
    let n = dst_params.len().min(src_args.len());
    if n == 0 {
        return;
    }

    let mut d_moves: Vec<(DataReg, DataReg)> = Vec::new();
    let mut a_moves: Vec<(AddrReg, AddrReg)> = Vec::new();
    let mut other_moves: Vec<(ir::Value, ir::Value)> = Vec::new();

    for i in 0..n {
        let s = src_args[i];
        let d = dst_params[i];
        if ra.loc(s) == ra.loc(d) {
            continue;
        }
        match (ra.loc(s), ra.loc(d)) {
            (
                ArgLoc::Reg { bank: RegBank::Gpr, hw_reg: sr },
                ArgLoc::Reg { bank: RegBank::Gpr, hw_reg: dr },
            ) => d_moves.push((dreg(sr), dreg(dr))),
            (
                ArgLoc::Reg { bank: RegBank::Addr, hw_reg: sr },
                ArgLoc::Reg { bank: RegBank::Addr, hw_reg: dr },
            ) => a_moves.push((areg(sr), areg(dr))),
            _ => other_moves.push((s, d)),
        }
    }

    for (s, d) in other_moves {
        if matches!(ra.loc(d), ArgLoc::Reg { bank: RegBank::Addr, .. }) {
            let a = load_areg(code, ra, s, SCRATCH_A);
            store_areg(code, ra, d, a);
        } else {
            let dr = load_dreg(code, ra, s, SCRATCH_D);
            store_dreg(code, ra, d, dr);
        }
    }

    while !d_moves.is_empty() {
        if let Some(pos) = d_moves
            .iter()
            .position(|&(_, dst)| !d_moves.iter().any(|&(src, _)| src == dst))
        {
            let (src, dst) = d_moves.swap_remove(pos);
            if src != dst {
                emit(
                    code,
                    encode::move_ea_ea(OpSize::Long, EffAddr::DataDirect(src), EffAddr::DataDirect(dst)),
                );
            }
        } else {
            let (src, dst) = d_moves[0];
            emit(
                code,
                encode::move_ea_ea(OpSize::Long, EffAddr::DataDirect(src), EffAddr::DataDirect(SCRATCH_D)),
            );
            d_moves[0] = (SCRATCH_D, dst);
            for m in &mut d_moves[1..] {
                if m.0 == src {
                    m.0 = SCRATCH_D;
                }
            }
        }
    }

    while !a_moves.is_empty() {
        if let Some(pos) = a_moves
            .iter()
            .position(|&(_, dst)| !a_moves.iter().any(|&(src, _)| src == dst))
        {
            let (src, dst) = a_moves.swap_remove(pos);
            if src != dst {
                emit(code, encode::movea(OpSize::Long, EffAddr::AddrDirect(src), dst));
            }
        } else {
            let (src, dst) = a_moves[0];
            emit(code, encode::movea(OpSize::Long, EffAddr::AddrDirect(src), SCRATCH_A));
            a_moves[0] = (SCRATCH_A, dst);
            for m in &mut a_moves[1..] {
                if m.0 == src {
                    m.0 = SCRATCH_A;
                }
            }
        }
    }
}

pub(super) fn cond_for_cc(cc: ir::IntCC) -> CondCode {
    match cc {
        ir::IntCC::Eq => CondCode::EQ,
        ir::IntCC::Ne => CondCode::NE,
        ir::IntCC::Slt => CondCode::LT,
        ir::IntCC::Sle => CondCode::LE,
        ir::IntCC::Sgt => CondCode::GT,
        ir::IntCC::Sge => CondCode::GE,
        ir::IntCC::Ult => CondCode::CS,
        ir::IntCC::Ule => CondCode::LS,
        ir::IntCC::Ugt => CondCode::HI,
        ir::IntCC::Uge => CondCode::CC,
    }
}

