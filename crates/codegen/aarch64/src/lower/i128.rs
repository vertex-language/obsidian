//! Full 128-bit (`i128` / `u128`) register-pair lowering for aarch64.

use super::*;

pub(super) fn is_i128_op(func: &ir::Function, node: &ir::InstNode) -> bool {
    match node.op {
        ir::Opcode::Const
        | ir::Opcode::Load
        | ir::Opcode::Add
        | ir::Opcode::Sub
        | ir::Opcode::Mul
        | ir::Opcode::And
        | ir::Opcode::Or
        | ir::Opcode::Xor
        | ir::Opcode::Not
        | ir::Opcode::Neg
        | ir::Opcode::Shl
        | ir::Opcode::ShrU
        | ir::Opcode::ShrS
        | ir::Opcode::ExtU
        | ir::Opcode::ExtS
        | ir::Opcode::Select => node.ty == ir::Type::I128,
        ir::Opcode::Store => func.value_type(ir::Value(node.args[1])) == ir::Type::I128,
        ir::Opcode::Trunc | ir::Opcode::ICmp => {
            func.value_type(ir::Value(node.args[0])) == ir::Type::I128
        }
        _ => false,
    }
}

pub(super) fn i128_reg_pair(ra: &RegAllocResult, val: ir::Value) -> Option<(Gpr, Gpr)> {
    match ra.loc(val) {
        obsidian_abi::ArgLoc::RegPair {
            bank: obsidian_abi::RegBank::Gpr,
            lo_reg,
            hi_reg,
        } => Some((Gpr::from_hw_id(lo_reg)?, Gpr::from_hw_id(hi_reg)?)),
        _ => None,
    }
}

pub(super) fn load_i128_half(
    code: &mut Vec<u8>,
    func: &ir::Function,
    ra: &RegAllocResult,
    val: ir::Value,
    is_hi: bool,
    scratch: Gpr,
) -> Gpr {
    load_i128_half_shifted(code, func, ra, val, is_hi, scratch, 0)
}

pub(super) fn load_i128_half_shifted(
    code: &mut Vec<u8>,
    func: &ir::Function,
    ra: &RegAllocResult,
    val: ir::Value,
    is_hi: bool,
    scratch: Gpr,
    sp_shift: i32,
) -> Gpr {
    if let Some((lo, hi)) = i128_reg_pair(ra, val) {
        return if is_hi { hi } else { lo };
    }
    let node = func.insts[val.index()];
    if node.op == ir::Opcode::Const {
        let bits = func.const_bits_i128(val).unwrap_or(0);
        let half = if is_hi { (bits >> 64) as u64 } else { bits as u64 };
        emit_materialize_const(code, scratch, half);
        return scratch;
    }
    if let Some(sp_off) = ra.spill_sp_offset(val) {
        let off = frame_off(ra, sp_off + if is_hi { 8 } else { 0 }, sp_shift);
        emit_aarch64_load(code, scratch, frame_reg(ra), off, ir::Type::I64, None);
        return scratch;
    }
    emit_materialize_const(code, scratch, 0);
    scratch
}

pub(super) fn store_i128_half(
    code: &mut Vec<u8>,
    ra: &RegAllocResult,
    val: ir::Value,
    is_hi: bool,
    src: Gpr,
) {
    if let Some((lo, hi)) = i128_reg_pair(ra, val) {
        let dst = if is_hi { hi } else { lo };
        if dst != src {
            emit(code, encode::mov64_rr(dst, src));
        }
    } else if let Some(sp_off) = ra.spill_sp_offset(val) {
        let off = sp_off + if is_hi { 8 } else { 0 };
        emit_aarch64_store(code, src, frame_reg(ra), frame_off(ra, off, 0), ir::Type::I64);
    }
}

pub(super) fn commit_i128_pair(
    code: &mut Vec<u8>,
    ra: &RegAllocResult,
    val: ir::Value,
    src_lo: Gpr,
    src_hi: Gpr,
) {
    commit_i128_pair_shifted(code, ra, val, src_lo, src_hi, 0);
}

pub(super) fn commit_i128_pair_shifted(
    code: &mut Vec<u8>,
    ra: &RegAllocResult,
    val: ir::Value,
    src_lo: Gpr,
    src_hi: Gpr,
    sp_shift: i32,
) {
    if let Some((dst_lo, dst_hi)) = i128_reg_pair(ra, val) {
        if src_hi == dst_lo && src_lo == dst_hi {
            // Pure swap via X16:
            emit(code, encode::mov64_rr(Gpr::X16, src_lo));
            emit(code, encode::mov64_rr(dst_lo, src_hi));
            emit(code, encode::mov64_rr(dst_hi, Gpr::X16));
        } else if src_hi == dst_lo {
            if dst_hi != src_hi {
                emit(code, encode::mov64_rr(dst_hi, src_hi));
            }
            if dst_lo != src_lo {
                emit(code, encode::mov64_rr(dst_lo, src_lo));
            }
        } else {
            if dst_lo != src_lo {
                emit(code, encode::mov64_rr(dst_lo, src_lo));
            }
            if dst_hi != src_hi {
                emit(code, encode::mov64_rr(dst_hi, src_hi));
            }
        }
    } else if let Some(sp_off) = ra.spill_sp_offset(val) {
        emit_aarch64_store(code, src_lo, frame_reg(ra), frame_off(ra, sp_off, sp_shift), ir::Type::I64);
        emit_aarch64_store(code, src_hi, frame_reg(ra), frame_off(ra, sp_off + 8, sp_shift), ir::Type::I64);
    }
}

pub(super) fn emit_i128_inst(
    code: &mut Vec<u8>,
    func: &ir::Function,
    ra: &RegAllocResult,
    inst_val: ir::Value,
    node: &ir::InstNode,
) {
    let shift0 = Shift::NONE;
    let neg16 = PairOffset7::try_new_64(-16).unwrap();
    let pos16 = PairOffset7::try_new_64(16).unwrap();

    match node.op {
        ir::Opcode::Const => {
            let bits = func.const_bits_i128(inst_val).unwrap_or(0);
            let lo_bits = bits as u64;
            let hi_bits = (bits >> 64) as u64;
            if let Some((d_lo, d_hi)) = i128_reg_pair(ra, inst_val) {
                emit_materialize_const(code, d_lo, lo_bits);
                emit_materialize_const(code, d_hi, hi_bits);
            } else {
                emit_materialize_const(code, Gpr::X16, lo_bits);
                store_i128_half(code, ra, inst_val, false, Gpr::X16);
                emit_materialize_const(code, Gpr::X16, hi_bits);
                store_i128_half(code, ra, inst_val, true, Gpr::X16);
            }
        }

        ir::Opcode::Load => {
            let ptr_val = ir::Value(node.args[0]);
            let off = node.aux16 as i32;
            let (base, eff_off) = if func.insts[ptr_val.index()].op == ir::Opcode::StackSlot {
                (frame_reg(ra), frame_off(ra, ra.stack_slot_sp_offset(ptr_val).unwrap_or(0) + off, 0))
            } else {
                let p = load_val_gpr(code, func, ra, ptr_val, Gpr::X17);
                (GprOrSp::Gpr(p), off)
            };
            // Save base in X17 if `d_lo` aliases `base`:
            if let Some((d_lo, d_hi)) = i128_reg_pair(ra, inst_val) {
                let safe_base = if base == GprOrSp::Gpr(d_lo) {
                    emit(code, encode::mov64_rr(Gpr::X17, d_lo));
                    GprOrSp::Gpr(Gpr::X17)
                } else {
                    base
                };
                emit_aarch64_load(code, d_lo, safe_base, eff_off, ir::Type::I64, None);
                emit_aarch64_load(code, d_hi, safe_base, eff_off + 8, ir::Type::I64, None);
            } else {
                emit_aarch64_load(code, Gpr::X16, base, eff_off, ir::Type::I64, None);
                store_i128_half(code, ra, inst_val, false, Gpr::X16);
                emit_aarch64_load(code, Gpr::X16, base, eff_off + 8, ir::Type::I64, None);
                store_i128_half(code, ra, inst_val, true, Gpr::X16);
            }
        }

        ir::Opcode::Store => {
            let ptr_val = ir::Value(node.args[0]);
            let val = ir::Value(node.args[1]);
            let off = node.aux16 as i32;
            let (base, eff_off) = if func.insts[ptr_val.index()].op == ir::Opcode::StackSlot {
                (frame_reg(ra), frame_off(ra, ra.stack_slot_sp_offset(ptr_val).unwrap_or(0) + off, 0))
            } else {
                let p = load_val_gpr(code, func, ra, ptr_val, Gpr::X17);
                if p != Gpr::X17 {
                    emit(code, encode::mov64_rr(Gpr::X17, p));
                }
                (GprOrSp::Gpr(Gpr::X17), off)
            };
            let lo = load_i128_half(code, func, ra, val, false, Gpr::X16);
            emit_aarch64_store(code, lo, base, eff_off, ir::Type::I64);
            let hi = load_i128_half(code, func, ra, val, true, Gpr::X16);
            emit_aarch64_store(code, hi, base, eff_off + 8, ir::Type::I64);
        }

        ir::Opcode::Add | ir::Opcode::Sub | ir::Opcode::And | ir::Opcode::Or | ir::Opcode::Xor => {
            let a = ir::Value(node.args[0]);
            let b = ir::Value(node.args[1]);
            let a_lo = load_i128_half(code, func, ra, a, false, Gpr::X16);
            let b_lo = load_i128_half(code, func, ra, b, false, Gpr::X17);
            // Compute low 64 bits into X16 (safe even if dst aliases `a_hi`/`b_hi`!):
            match node.op {
                ir::Opcode::Add => emit(code, encode::adds64_shifted(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(a_lo), GprOrXzr::Gpr(b_lo), shift0)),
                ir::Opcode::Sub => emit(code, encode::subs64_shifted(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(a_lo), GprOrXzr::Gpr(b_lo), shift0)),
                ir::Opcode::And => emit(code, encode::and64_shifted(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(a_lo), GprOrXzr::Gpr(b_lo), shift0)),
                ir::Opcode::Or  => emit(code, encode::orr64_shifted(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(a_lo), GprOrXzr::Gpr(b_lo), shift0)),
                _               => emit(code, encode::eor64_shifted(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(a_lo), GprOrXzr::Gpr(b_lo), shift0)),
            }
            // Push X16 on stack? Wait: if dst is in a register that doesn't alias a_hi/b_hi,
            // storing d_lo directly preserves NZCV! Only if `dst_lo` aliases `a_hi`/`b_hi` do we save X16:
            let dst_pair = i128_reg_pair(ra, inst_val);
            let a_hi_reg = i128_reg_pair(ra, a).map(|(_, h)| h);
            let b_hi_reg = i128_reg_pair(ra, b).map(|(_, h)| h);
            let alias_hi = dst_pair.is_some_and(|(dl, _)| a_hi_reg == Some(dl) || b_hi_reg == Some(dl));
            if alias_hi {
                // `stp` does NOT modify NZCV!
                emit(code, encode::stp64_pre(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Xzr, GprOrSp::Sp, neg16));
            } else {
                store_i128_half(code, ra, inst_val, false, Gpr::X16);
            }
            let sp_s = if alias_hi { 16 } else { 0 };
            let a_hi = load_i128_half_shifted(code, func, ra, a, true, Gpr::X16, sp_s);
            let b_hi = load_i128_half_shifted(code, func, ra, b, true, Gpr::X17, sp_s);
            match node.op {
                ir::Opcode::Add => emit(code, encode::adcs64(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(a_hi), GprOrXzr::Gpr(b_hi))),
                ir::Opcode::Sub => emit(code, encode::sbcs64(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(a_hi), GprOrXzr::Gpr(b_hi))),
                ir::Opcode::And => emit(code, encode::and64_shifted(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(a_hi), GprOrXzr::Gpr(b_hi), shift0)),
                ir::Opcode::Or  => emit(code, encode::orr64_shifted(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(a_hi), GprOrXzr::Gpr(b_hi), shift0)),
                _               => emit(code, encode::eor64_shifted(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(a_hi), GprOrXzr::Gpr(b_hi), shift0)),
            }
            if alias_hi {
                emit(code, encode::ldp64_post(GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Xzr, GprOrSp::Sp, pos16));
                commit_i128_pair(code, ra, inst_val, Gpr::X17, Gpr::X16);
            } else {
                store_i128_half(code, ra, inst_val, true, Gpr::X16);
            }
        }

        ir::Opcode::Not => {
            let a = ir::Value(node.args[0]);
            let a_lo = load_i128_half(code, func, ra, a, false, Gpr::X16);
            emit(code, encode::mvn64(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(a_lo)));
            let a_hi = load_i128_half(code, func, ra, a, true, Gpr::X17);
            emit(code, encode::mvn64(GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Gpr(a_hi)));
            commit_i128_pair(code, ra, inst_val, Gpr::X16, Gpr::X17);
        }

        ir::Opcode::Neg => {
            let a = ir::Value(node.args[0]);
            let a_lo = load_i128_half(code, func, ra, a, false, Gpr::X16);
            emit(code, encode::subs64_shifted(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Xzr, GprOrXzr::Gpr(a_lo), shift0));
            let a_hi = load_i128_half(code, func, ra, a, true, Gpr::X17);
            emit(code, encode::sbcs64(GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Xzr, GprOrXzr::Gpr(a_hi)));
            commit_i128_pair(code, ra, inst_val, Gpr::X16, Gpr::X17);
        }

        ir::Opcode::Mul => {
            // (a_lo, a_hi) * (b_lo, b_hi):
            //   res_lo = mul(a_lo, b_lo)
            //   res_hi = umulh(a_lo, b_lo) + a_lo * b_hi + a_hi * b_lo
            // Save inputs on a 32-byte scratch frame so we have unlimited scratch regs cleanly:
            let a = ir::Value(node.args[0]);
            let b = ir::Value(node.args[1]);
            let al = load_i128_half(code, func, ra, a, false, Gpr::X16);
            let ah = load_i128_half(code, func, ra, a, true, Gpr::X17);
            emit(code, encode::stp64_pre(GprOrXzr::Gpr(al), GprOrXzr::Gpr(ah), GprOrSp::Sp, neg16));
            let bl = load_i128_half_shifted(code, func, ra, b, false, Gpr::X16, 16);
            let bh = load_i128_half_shifted(code, func, ra, b, true, Gpr::X17, 16);
            emit(code, encode::stp64_pre(GprOrXzr::Gpr(bl), GprOrXzr::Gpr(bh), GprOrSp::Sp, neg16));
            // Stack: [SP+0]=b_lo, [SP+8]=b_hi, [SP+16]=a_lo, [SP+24]=a_hi
            // res_hi = umulh(a_lo, b_lo)
            emit_aarch64_load(code, Gpr::X16, GprOrSp::Sp, 16, ir::Type::I64, None); // a_lo
            emit_aarch64_load(code, Gpr::X17, GprOrSp::Sp, 0, ir::Type::I64, None);  // b_lo
            emit(code, encode::umulh64(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17)));
            emit(code, encode::stp64_pre(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Xzr, GprOrSp::Sp, neg16));
            // Stack: [SP+0]=hi_acc, [SP+16]=b_lo, [SP+24]=b_hi, [SP+32]=a_lo, [SP+40]=a_hi
            // hi_acc += a_lo * b_hi
            emit_aarch64_load(code, Gpr::X16, GprOrSp::Sp, 32, ir::Type::I64, None); // a_lo
            emit_aarch64_load(code, Gpr::X17, GprOrSp::Sp, 24, ir::Type::I64, None); // b_hi
            emit(code, encode::mul64(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17)));
            emit_aarch64_load(code, Gpr::X17, GprOrSp::Sp, 0, ir::Type::I64, None);  // hi_acc
            emit(code, encode::add64_shifted(GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X16), shift0));
            emit_aarch64_store(code, Gpr::X17, GprOrSp::Sp, 0, ir::Type::I64);
            // hi_acc += a_hi * b_lo
            emit_aarch64_load(code, Gpr::X16, GprOrSp::Sp, 40, ir::Type::I64, None); // a_hi
            emit_aarch64_load(code, Gpr::X17, GprOrSp::Sp, 16, ir::Type::I64, None); // b_lo
            emit(code, encode::mul64(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17)));
            emit_aarch64_load(code, Gpr::X17, GprOrSp::Sp, 0, ir::Type::I64, None);  // hi_acc
            emit(code, encode::add64_shifted(GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X16), shift0));
            emit_aarch64_store(code, Gpr::X17, GprOrSp::Sp, 0, ir::Type::I64);
            // res_lo = mul(a_lo, b_lo)
            emit_aarch64_load(code, Gpr::X16, GprOrSp::Sp, 32, ir::Type::I64, None); // a_lo
            emit_aarch64_load(code, Gpr::X17, GprOrSp::Sp, 16, ir::Type::I64, None); // b_lo
            emit(code, encode::mul64(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17)));
            emit_aarch64_load(code, Gpr::X17, GprOrSp::Sp, 0, ir::Type::I64, None);  // res_hi
            emit_sp_adjust(code, false, 48);
            commit_i128_pair(code, ra, inst_val, Gpr::X16, Gpr::X17);
        }

        ir::Opcode::Shl | ir::Opcode::ShrU | ir::Opcode::ShrS => {
            // Save (lo, hi) and shift amount `s` on a 32-byte scratch frame, then compute branchless 0..127 shift:
            let a = ir::Value(node.args[0]);
            let al = load_i128_half(code, func, ra, a, false, Gpr::X16);
            let ah = load_i128_half(code, func, ra, a, true, Gpr::X17);
            emit(code, encode::stp64_pre(GprOrXzr::Gpr(al), GprOrXzr::Gpr(ah), GprOrSp::Sp, neg16));
            let s_reg = if node.has_inline_imm1() {
                emit_materialize_const(code, Gpr::X16, node.inline_imm1() as u64);
                Gpr::X16
            } else {
                let sv = ir::Value(node.args[1]);
                if func.value_type(sv) == ir::Type::I128 {
                    load_i128_half_shifted(code, func, ra, sv, false, Gpr::X16, 16)
                } else if let Some(r) = ra.loc(sv).as_aarch64_gpr() {
                    r
                } else if func.insts[sv.index()].op == ir::Opcode::Const {
                    emit_materialize_const(code, Gpr::X16, func.const_bits(sv).unwrap_or(0));
                    Gpr::X16
                } else if let Some(sp_off) = ra.spill_sp_offset(sv) {
                    emit_aarch64_load(code, Gpr::X16, frame_reg(ra), frame_off(ra, sp_off, 16), ir::Type::I64, None);
                    Gpr::X16
                } else {
                    emit_materialize_const(code, Gpr::X16, 0);
                    Gpr::X16
                }
            };
            let mask63 = LogicalImm::try_encode64(63).unwrap();
            emit(code, encode::stp64_pre(GprOrXzr::Gpr(s_reg), GprOrXzr::Xzr, GprOrSp::Sp, neg16));
            // [SP+0]=s, [SP+8]=scratch, [SP+16]=a_lo, [SP+24]=a_hi
            emit_aarch64_load(code, Gpr::X16, GprOrSp::Sp, 0, ir::Type::I64, None); // s
            emit(code, encode::and64_imm(GprOrSp::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X16), mask63)); // s & 63
            emit(code, encode::movz64(GprOrXzr::Gpr(Gpr::X16), 63, 0));
            emit(code, encode::sub64_shifted(GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17), shift0)); // 63 - (s & 63)
            emit_aarch64_store(code, Gpr::X17, GprOrSp::Sp, 8, ir::Type::I64);

            if node.op == ir::Opcode::Shl {
                // carry = (a_lo >> 1) >> (63 - (s & 63))
                emit_aarch64_load(code, Gpr::X16, GprOrSp::Sp, 16, ir::Type::I64, None); // a_lo
                emit(code, encode::lsr64_imm(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), 1));
                emit_aarch64_load(code, Gpr::X17, GprOrSp::Sp, 8, ir::Type::I64, None); // 63 - s6
                emit(code, encode::lsrv64(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17))); // carry
                emit_aarch64_store(code, Gpr::X16, GprOrSp::Sp, 8, ir::Type::I64); // store carry at [SP+8]

                // out_hi_lt64 = (a_hi << s) | carry
                emit_aarch64_load(code, Gpr::X16, GprOrSp::Sp, 24, ir::Type::I64, None); // a_hi
                emit_aarch64_load(code, Gpr::X17, GprOrSp::Sp, 0, ir::Type::I64, None);  // s
                emit(code, encode::lslv64(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17)));
                emit_aarch64_load(code, Gpr::X17, GprOrSp::Sp, 8, ir::Type::I64, None);  // carry
                emit(code, encode::orr64_shifted(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17), shift0));
                emit_aarch64_store(code, Gpr::X16, GprOrSp::Sp, 24, ir::Type::I64); // [SP+24] = out_hi_lt64

                // out_lo_lt64 = a_lo << s
                emit_aarch64_load(code, Gpr::X16, GprOrSp::Sp, 16, ir::Type::I64, None); // a_lo
                emit_aarch64_load(code, Gpr::X17, GprOrSp::Sp, 0, ir::Type::I64, None);  // s
                emit(code, encode::lslv64(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17)));
                // Test bit 6 of s (`(s & 64) != 0`):
                let mask64 = LogicalImm::try_encode64(64).unwrap();
                emit(code, encode::and64_imm(GprOrSp::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X17), mask64));
                emit(code, encode::cmp64_imm(GprOrSp::Gpr(Gpr::X17), 0, false));
                // X17 = (s & 64) != 0 ? out_lo_lt64 : out_hi_lt64
                emit_aarch64_load(code, Gpr::X17, GprOrSp::Sp, 24, ir::Type::I64, None);
                emit(code, encode::csel64(GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17), CondCode::NE));
                // X16 = (s & 64) != 0 ? 0 : out_lo_lt64
                emit(code, encode::csel64(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Xzr, GprOrXzr::Gpr(Gpr::X16), CondCode::NE));
                emit_sp_adjust(code, false, 32);
                commit_i128_pair(code, ra, inst_val, Gpr::X16, Gpr::X17);
            } else {
                // ShrU / ShrS:
                // carry = (a_hi << 1) << (63 - (s & 63))
                emit_aarch64_load(code, Gpr::X16, GprOrSp::Sp, 24, ir::Type::I64, None); // a_hi
                emit(code, encode::lsl64_imm(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), 1));
                emit_aarch64_load(code, Gpr::X17, GprOrSp::Sp, 8, ir::Type::I64, None); // 63 - s6
                emit(code, encode::lslv64(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17)));
                emit_aarch64_store(code, Gpr::X16, GprOrSp::Sp, 8, ir::Type::I64); // [SP+8] = carry

                // out_lo_lt64 = (a_lo >>u s) | carry
                emit_aarch64_load(code, Gpr::X16, GprOrSp::Sp, 16, ir::Type::I64, None); // a_lo
                emit_aarch64_load(code, Gpr::X17, GprOrSp::Sp, 0, ir::Type::I64, None);  // s
                emit(code, encode::lsrv64(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17)));
                emit_aarch64_load(code, Gpr::X17, GprOrSp::Sp, 8, ir::Type::I64, None);  // carry
                emit(code, encode::orr64_shifted(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17), shift0));
                emit_aarch64_store(code, Gpr::X16, GprOrSp::Sp, 16, ir::Type::I64); // [SP+16] = out_lo_lt64

                // out_hi_lt64 = a_hi >>(u/s) s; sign_fill = ShrS ? (a_hi >>s 63) : 0
                emit_aarch64_load(code, Gpr::X16, GprOrSp::Sp, 24, ir::Type::I64, None); // a_hi
                if node.op == ir::Opcode::ShrS {
                    emit(code, encode::asr64_imm(GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X16), 63));
                    emit_aarch64_store(code, Gpr::X17, GprOrSp::Sp, 8, ir::Type::I64); // [SP+8] = sign_fill
                }
                emit_aarch64_load(code, Gpr::X17, GprOrSp::Sp, 0, ir::Type::I64, None);  // s
                if node.op == ir::Opcode::ShrS {
                    emit(code, encode::asrv64(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17)));
                } else {
                    emit(code, encode::lsrv64(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17)));
                }
                // X16 = out_hi_lt64
                let mask64 = LogicalImm::try_encode64(64).unwrap();
                emit(code, encode::and64_imm(GprOrSp::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X17), mask64));
                emit(code, encode::cmp64_imm(GprOrSp::Gpr(Gpr::X17), 0, false));
                // res_lo = (s & 64) != 0 ? out_hi_lt64 : out_lo_lt64 (into X17 first, wait: compute X17=res_hi, X16=res_lo)
                emit_aarch64_load(code, Gpr::X17, GprOrSp::Sp, 16, ir::Type::I64, None); // out_lo_lt64
                emit(code, encode::csel64(GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17), CondCode::NE));
                emit_aarch64_store(code, Gpr::X17, GprOrSp::Sp, 16, ir::Type::I64); // [SP+16] = final res_lo
                if node.op == ir::Opcode::ShrS {
                    emit_aarch64_load(code, Gpr::X17, GprOrSp::Sp, 8, ir::Type::I64, None); // sign_fill
                    emit(code, encode::csel64(GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X16), CondCode::NE));
                } else {
                    emit(code, encode::csel64(GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Xzr, GprOrXzr::Gpr(Gpr::X16), CondCode::NE));
                }
                emit_aarch64_load(code, Gpr::X16, GprOrSp::Sp, 16, ir::Type::I64, None); // final res_lo
                emit_sp_adjust(code, false, 32);
                commit_i128_pair(code, ra, inst_val, Gpr::X16, Gpr::X17);
            }
        }

        ir::Opcode::ExtU => {
            let src_val = ir::Value(node.args[0]);
            let src_ty = func.value_type(src_val);
            let src = load_val_gpr(code, func, ra, src_val, Gpr::X16);
            match src_ty {
                ir::Type::I1 => {
                    let m = LogicalImm::try_encode64(1).unwrap();
                    emit(code, encode::and64_imm(GprOrSp::Gpr(Gpr::X16), GprOrXzr::Gpr(src), m));
                }
                ir::Type::I8 => {
                    let m = LogicalImm::try_encode64(0xFF).unwrap();
                    emit(code, encode::and64_imm(GprOrSp::Gpr(Gpr::X16), GprOrXzr::Gpr(src), m));
                }
                ir::Type::I16 => {
                    let m = LogicalImm::try_encode64(0xFFFF).unwrap();
                    emit(code, encode::and64_imm(GprOrSp::Gpr(Gpr::X16), GprOrXzr::Gpr(src), m));
                }
                ir::Type::I32 => {
                    emit(code, encode::mov32_rr(Gpr::X16, src));
                }
                _ => {
                    if src != Gpr::X16 {
                        emit(code, encode::mov64_rr(Gpr::X16, src));
                    }
                }
            }
            emit(code, encode::movz64(GprOrXzr::Gpr(Gpr::X17), 0, 0));
            commit_i128_pair(code, ra, inst_val, Gpr::X16, Gpr::X17);
        }

        ir::Opcode::ExtS => {
            let src_val = ir::Value(node.args[0]);
            let src_ty = func.value_type(src_val);
            let src = load_val_gpr(code, func, ra, src_val, Gpr::X16);
            match src_ty {
                ir::Type::I1 => {
                    emit(code, encode::lsl64_imm(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(src), 63));
                    emit(code, encode::asr64_imm(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), 63));
                }
                ir::Type::I8 => {
                    emit(code, encode::lsl64_imm(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(src), 56));
                    emit(code, encode::asr64_imm(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), 56));
                }
                ir::Type::I16 => {
                    emit(code, encode::lsl64_imm(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(src), 48));
                    emit(code, encode::asr64_imm(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), 48));
                }
                ir::Type::I32 => {
                    emit(code, encode::lsl64_imm(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(src), 32));
                    emit(code, encode::asr64_imm(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), 32));
                }
                _ => {
                    if src != Gpr::X16 {
                        emit(code, encode::mov64_rr(Gpr::X16, src));
                    }
                }
            }
            emit(code, encode::asr64_imm(GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X16), 63));
            commit_i128_pair(code, ra, inst_val, Gpr::X16, Gpr::X17);
        }

        ir::Opcode::Trunc => {
            let src_val = ir::Value(node.args[0]);
            let dst = dst_gpr(ra, inst_val, Gpr::X16);
            let lo = load_i128_half(code, func, ra, src_val, false, dst);
            if lo != dst {
                emit(code, encode::mov64_rr(dst, lo));
            }
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::ICmp => {
            let cc = ir::IntCC::from_raw(node.subop).unwrap_or(ir::IntCC::Eq);
            let a = ir::Value(node.args[0]);
            let b = ir::Value(node.args[1]);
            let dst = dst_gpr(ra, inst_val, Gpr::X16);
            match cc {
                ir::IntCC::Eq | ir::IntCC::Ne => {
                    let a_lo = load_i128_half(code, func, ra, a, false, Gpr::X16);
                    let b_lo = load_i128_half(code, func, ra, b, false, Gpr::X17);
                    emit(code, encode::eor64_shifted(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(a_lo), GprOrXzr::Gpr(b_lo), shift0));
                    emit(code, encode::stp64_pre(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Xzr, GprOrSp::Sp, neg16));
                    let a_hi = load_i128_half_shifted(code, func, ra, a, true, Gpr::X16, 16);
                    let b_hi = load_i128_half_shifted(code, func, ra, b, true, Gpr::X17, 16);
                    emit(code, encode::eor64_shifted(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(a_hi), GprOrXzr::Gpr(b_hi), shift0));
                    emit(code, encode::ldp64_post(GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Xzr, GprOrSp::Sp, pos16));
                    emit(code, encode::orr64_shifted(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17), shift0));
                    emit(code, encode::cmp64_imm(GprOrSp::Gpr(Gpr::X16), 0, false));
                    let cond = if cc == ir::IntCC::Eq { CondCode::EQ } else { CondCode::NE };
                    emit(code, encode::cset64(GprOrXzr::Gpr(dst), cond));
                }
                _ => {
                    // Swap (a, b) for Ugt/Ule/Sgt/Sle so we only test C or N==V (never Z!):
                    let (lhs, rhs, cond) = match cc {
                        ir::IntCC::Ult => (a, b, CondCode::CC),
                        ir::IntCC::Uge => (a, b, CondCode::CS),
                        ir::IntCC::Ugt => (b, a, CondCode::CC),
                        ir::IntCC::Ule => (b, a, CondCode::CS),
                        ir::IntCC::Slt => (a, b, CondCode::LT),
                        ir::IntCC::Sge => (a, b, CondCode::GE),
                        ir::IntCC::Sgt => (b, a, CondCode::LT),
                        ir::IntCC::Sle => (b, a, CondCode::GE),
                        _ => unreachable!(),
                    };
                    let l_lo = load_i128_half(code, func, ra, lhs, false, Gpr::X16);
                    let r_lo = load_i128_half(code, func, ra, rhs, false, Gpr::X17);
                    emit(code, encode::subs64_shifted(GprOrXzr::Xzr, GprOrXzr::Gpr(l_lo), GprOrXzr::Gpr(r_lo), shift0));
                    let l_hi = load_i128_half(code, func, ra, lhs, true, Gpr::X16);
                    let r_hi = load_i128_half(code, func, ra, rhs, true, Gpr::X17);
                    emit(code, encode::sbcs64(GprOrXzr::Xzr, GprOrXzr::Gpr(l_hi), GprOrXzr::Gpr(r_hi)));
                    emit(code, encode::cset64(GprOrXzr::Gpr(dst), cond));
                }
            }
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::Select => {
            let cond_val = func.aux_value(&node);
            let t_val = ir::Value(node.args[0]);
            let f_val = ir::Value(node.args[1]);
            let cond_r = load_val_gpr(code, func, ra, cond_val, Gpr::X16);
            emit(code, encode::cmp64_imm(GprOrSp::Gpr(cond_r), 0, false));
            let t_lo = load_i128_half(code, func, ra, t_val, false, Gpr::X16);
            let f_lo = load_i128_half(code, func, ra, f_val, false, Gpr::X17);
            emit(code, encode::csel64(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(t_lo), GprOrXzr::Gpr(f_lo), CondCode::NE));
            emit(code, encode::stp64_pre(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Xzr, GprOrSp::Sp, neg16));
            let t_hi = load_i128_half_shifted(code, func, ra, t_val, true, Gpr::X16, 16);
            let f_hi = load_i128_half_shifted(code, func, ra, f_val, true, Gpr::X17, 16);
            emit(code, encode::csel64(GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Gpr(t_hi), GprOrXzr::Gpr(f_hi), CondCode::NE));
            emit(code, encode::ldp64_post(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Xzr, GprOrSp::Sp, pos16));
            commit_i128_pair(code, ra, inst_val, Gpr::X16, Gpr::X17);
        }

        _ => {}
    }
}
