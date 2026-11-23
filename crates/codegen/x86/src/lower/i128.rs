//! Full 128-bit (`i128` / `u128`) register-pair lowering for x86.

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

/// Loads either the low or high 64-bit half of an `I128` value WITHOUT modifying EFLAGS!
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
        let half = if is_hi { (bits >> 64) as i64 } else { (bits as u64) as i64 };
        // `movabs` NEVER modifies EFLAGS (unlike `xor r, r`)!
        emit(code, encode::movabs64_ri64(scratch, half));
        return scratch;
    }
    if let Some(sp_off) = ra.spill_sp_offset(val) {
        let off = sp_off + sp_shift + if is_hi { 8 } else { 0 };
        emit(code, encode::mov64_rm(scratch, MemoryOperand::base_disp(Gpr::Rsp, off)));
        return scratch;
    }
    emit(code, encode::movabs64_ri64(scratch, 0));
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
        emit(code, encode::mov64_mr(MemoryOperand::base_disp(Gpr::Rsp, off), src));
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
            emit(code, encode::mov64_rr(Gpr::R10, src_lo));
            emit(code, encode::mov64_rr(dst_lo, src_hi));
            emit(code, encode::mov64_rr(dst_hi, Gpr::R10));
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
        emit(code, encode::mov64_mr(MemoryOperand::base_disp(Gpr::Rsp, sp_off + sp_shift), src_lo));
        emit(code, encode::mov64_mr(MemoryOperand::base_disp(Gpr::Rsp, sp_off + sp_shift + 8), src_hi));
    }
}

pub(super) fn emit_i128_inst(
    code: &mut Vec<u8>,
    func: &ir::Function,
    ra: &RegAllocResult,
    inst_val: ir::Value,
    node: &ir::InstNode,
) {
    match node.op {
        ir::Opcode::Const => {
            let bits = func.const_bits_i128(inst_val).unwrap_or(0);
            let lo = (bits as u64) as i64;
            let hi = ((bits >> 64) as u64) as i64;
            if let Some((d_lo, d_hi)) = i128_reg_pair(ra, inst_val) {
                emit_materialize_const(code, d_lo, lo);
                emit_materialize_const(code, d_hi, hi);
            } else {
                emit_materialize_const(code, Gpr::R10, lo);
                store_i128_half(code, ra, inst_val, false, Gpr::R10);
                emit_materialize_const(code, Gpr::R10, hi);
                store_i128_half(code, ra, inst_val, true, Gpr::R10);
            }
        }

        ir::Opcode::Load => {
            let ptr_val = ir::Value(node.args[0]);
            let off = node.aux16 as i32;
            let (base, eff_off) = if func.insts[ptr_val.index()].op == ir::Opcode::StackSlot {
                (Gpr::Rsp, ra.stack_slot_sp_offset(ptr_val).unwrap_or(0) + off)
            } else {
                let p = load_val_gpr(code, func, ra, ptr_val, Gpr::R11);
                (p, off)
            };
            if let Some((d_lo, d_hi)) = i128_reg_pair(ra, inst_val) {
                let safe_base = if base == d_lo {
                    emit(code, encode::mov64_rr(Gpr::R11, d_lo));
                    Gpr::R11
                } else {
                    base
                };
                emit(code, encode::mov64_rm(d_lo, MemoryOperand::base_disp(safe_base, eff_off)));
                emit(code, encode::mov64_rm(d_hi, MemoryOperand::base_disp(safe_base, eff_off + 8)));
            } else {
                emit(code, encode::mov64_rm(Gpr::R10, MemoryOperand::base_disp(base, eff_off)));
                store_i128_half(code, ra, inst_val, false, Gpr::R10);
                emit(code, encode::mov64_rm(Gpr::R10, MemoryOperand::base_disp(base, eff_off + 8)));
                store_i128_half(code, ra, inst_val, true, Gpr::R10);
            }
        }

        ir::Opcode::Store => {
            let ptr_val = ir::Value(node.args[0]);
            let val = ir::Value(node.args[1]);
            let off = node.aux16 as i32;
            let (base, eff_off) = if func.insts[ptr_val.index()].op == ir::Opcode::StackSlot {
                (Gpr::Rsp, ra.stack_slot_sp_offset(ptr_val).unwrap_or(0) + off)
            } else {
                let p = load_val_gpr(code, func, ra, ptr_val, Gpr::R11);
                if p != Gpr::R11 {
                    emit(code, encode::mov64_rr(Gpr::R11, p));
                }
                (Gpr::R11, off)
            };
            let lo = load_i128_half(code, func, ra, val, false, Gpr::R10);
            emit(code, encode::mov64_mr(MemoryOperand::base_disp(base, eff_off), lo));
            let hi = load_i128_half(code, func, ra, val, true, Gpr::R10);
            emit(code, encode::mov64_mr(MemoryOperand::base_disp(base, eff_off + 8), hi));
        }

        ir::Opcode::Add | ir::Opcode::Sub | ir::Opcode::And | ir::Opcode::Or | ir::Opcode::Xor => {
            let a = ir::Value(node.args[0]);
            let b = ir::Value(node.args[1]);
            let a_lo = load_i128_half(code, func, ra, a, false, Gpr::R10);
            if a_lo != Gpr::R10 {
                emit(code, encode::mov64_rr(Gpr::R10, a_lo));
            }
            let b_lo = load_i128_half(code, func, ra, b, false, Gpr::R11);
            match node.op {
                ir::Opcode::Add => emit(code, encode::add64_rr(Gpr::R10, b_lo)),
                ir::Opcode::Sub => emit(code, encode::sub64_rr(Gpr::R10, b_lo)),
                ir::Opcode::And => emit(code, encode::and64_rr(Gpr::R10, b_lo)),
                ir::Opcode::Or  => emit(code, encode::or64_rr(Gpr::R10, b_lo)),
                _               => emit(code, encode::xor64_rr(Gpr::R10, b_lo)),
            }
            // Push low result (push NEVER modifies EFLAGS!) so dst_lo can never clobber a_hi/b_hi:
            emit(code, encode::push64_r(Gpr::R10));
            let a_hi = load_i128_half_shifted(code, func, ra, a, true, Gpr::R10, 8);
            if a_hi != Gpr::R10 {
                emit(code, encode::mov64_rr(Gpr::R10, a_hi));
            }
            let b_hi = load_i128_half_shifted(code, func, ra, b, true, Gpr::R11, 8);
            match node.op {
                ir::Opcode::Add => emit(code, encode::adc64_rr(Gpr::R10, b_hi)),
                ir::Opcode::Sub => emit(code, encode::sbb64_rr(Gpr::R10, b_hi)),
                ir::Opcode::And => emit(code, encode::and64_rr(Gpr::R10, b_hi)),
                ir::Opcode::Or  => emit(code, encode::or64_rr(Gpr::R10, b_hi)),
                _               => emit(code, encode::xor64_rr(Gpr::R10, b_hi)),
            }
            emit(code, encode::pop64_r(Gpr::R11)); // R11 = lo, R10 = hi
            commit_i128_pair(code, ra, inst_val, Gpr::R11, Gpr::R10);
        }

        ir::Opcode::Not => {
            let a = ir::Value(node.args[0]);
            let a_lo = load_i128_half(code, func, ra, a, false, Gpr::R10);
            if a_lo != Gpr::R10 {
                emit(code, encode::mov64_rr(Gpr::R10, a_lo));
            }
            emit(code, encode::not64_r(Gpr::R10));
            let a_hi = load_i128_half(code, func, ra, a, true, Gpr::R11);
            if a_hi != Gpr::R11 {
                emit(code, encode::mov64_rr(Gpr::R11, a_hi));
            }
            emit(code, encode::not64_r(Gpr::R11));
            commit_i128_pair(code, ra, inst_val, Gpr::R10, Gpr::R11);
        }

        ir::Opcode::Neg => {
            let a = ir::Value(node.args[0]);
            let al = load_i128_half(code, func, ra, a, false, Gpr::R10);
            if al != Gpr::R10 {
                emit(code, encode::mov64_rr(Gpr::R10, al));
            }
            emit(code, encode::neg64_r(Gpr::R10)); // CF = (al != 0)
            emit(code, encode::push64_r(Gpr::R10));
            let ah = load_i128_half_shifted(code, func, ra, a, true, Gpr::R11, 8);
            emit(code, encode::movabs64_ri64(Gpr::R10, 0));
            emit(code, encode::sbb64_rr(Gpr::R10, ah));
            emit(code, encode::pop64_r(Gpr::R11)); // R11 = lo, R10 = hi
            commit_i128_pair(code, ra, inst_val, Gpr::R11, Gpr::R10);
        }

        ir::Opcode::Mul => {
            // Preserve RAX & RDX around unsigned 64x64->128 `mul`:
            let a = ir::Value(node.args[0]);
            let b = ir::Value(node.args[1]);
            let al = load_i128_half(code, func, ra, a, false, Gpr::R10);
            let ah = load_i128_half(code, func, ra, a, true, Gpr::R11);
            emit(code, encode::push64_r(al));
            emit(code, encode::push64_r(ah));
            let bl = load_i128_half_shifted(code, func, ra, b, false, Gpr::R10, 16);
            let bh = load_i128_half_shifted(code, func, ra, b, true, Gpr::R11, 16);
            emit(code, encode::push64_r(bl));
            emit(code, encode::push64_r(bh));
            // Save RAX, RDX:
            emit(code, encode::push64_r(Gpr::Rax));
            emit(code, encode::push64_r(Gpr::Rdx));
            // Stack: [RSP+0]=old_rdx, [RSP+8]=old_rax, [RSP+16]=b_hi, [RSP+24]=b_lo, [RSP+32]=a_hi, [RSP+40]=a_lo
            emit(code, encode::mov64_rm(Gpr::Rax, MemoryOperand::base_disp(Gpr::Rsp, 40))); // a_lo
            emit(code, encode::mov64_rm(Gpr::R10, MemoryOperand::base_disp(Gpr::Rsp, 24))); // b_lo
            emit(code, encode::mul64_r(Gpr::R10)); // RDX:RAX = a_lo * b_lo
            // R10 = a_lo * b_hi
            emit(code, encode::mov64_rm(Gpr::R10, MemoryOperand::base_disp(Gpr::Rsp, 40)));
            emit(code, encode::mov64_rm(Gpr::R11, MemoryOperand::base_disp(Gpr::Rsp, 16)));
            emit(code, encode::imul64_rr(Gpr::R10, Gpr::R11));
            emit(code, encode::add64_rr(Gpr::Rdx, Gpr::R10));
            // R10 = a_hi * b_lo
            emit(code, encode::mov64_rm(Gpr::R10, MemoryOperand::base_disp(Gpr::Rsp, 32)));
            emit(code, encode::mov64_rm(Gpr::R11, MemoryOperand::base_disp(Gpr::Rsp, 24)));
            emit(code, encode::imul64_rr(Gpr::R10, Gpr::R11));
            emit(code, encode::add64_rr(Gpr::Rdx, Gpr::R10));
            // Move results into R10 (lo) and R11 (hi), restore RDX/RAX and drop 32 bytes:
            emit(code, encode::mov64_rr(Gpr::R10, Gpr::Rax));
            emit(code, encode::mov64_rr(Gpr::R11, Gpr::Rdx));
            emit(code, encode::pop64_r(Gpr::Rdx));
            emit(code, encode::pop64_r(Gpr::Rax));
            emit(code, encode::add64_ri(Gpr::Rsp, 32));
            commit_i128_pair(code, ra, inst_val, Gpr::R10, Gpr::R11);
        }

        ir::Opcode::Shl | ir::Opcode::ShrU | ir::Opcode::ShrS => {
            let a = ir::Value(node.args[0]);
            let al = load_i128_half(code, func, ra, a, false, Gpr::R10);
            let ah = load_i128_half(code, func, ra, a, true, Gpr::R11);
            emit(code, encode::push64_r(al));
            emit(code, encode::push64_r(ah));
            let s_reg = if node.has_inline_imm1() {
                emit_materialize_const(code, Gpr::R10, node.inline_imm1() as i64);
                Gpr::R10
            } else {
                let sv = ir::Value(node.args[1]);
                if func.value_type(sv) == ir::Type::I128 {
                    load_i128_half_shifted(code, func, ra, sv, false, Gpr::R10, 16)
                } else if let Some(r) = ra.loc(sv).as_x86_gpr() {
                    r
                } else if func.insts[sv.index()].op == ir::Opcode::Const {
                    emit_materialize_const(code, Gpr::R10, func.const_bits(sv).unwrap_or(0) as i64);
                    Gpr::R10
                } else if let Some(sp_off) = ra.spill_sp_offset(sv) {
                    emit(code, encode::mov64_rm(Gpr::R10, MemoryOperand::base_disp(Gpr::Rsp, sp_off + 16)));
                    Gpr::R10
                } else {
                    emit(code, encode::xor32_rr(Gpr::R10, Gpr::R10));
                    Gpr::R10
                }
            };
            emit(code, encode::push64_r(Gpr::Rcx));
            emit(code, encode::mov64_rr(Gpr::Rcx, s_reg));
            // [RSP+0]=old_rcx, [RSP+8]=a_hi, [RSP+16]=a_lo
            emit(code, encode::mov64_rm(Gpr::R10, MemoryOperand::base_disp(Gpr::Rsp, 16))); // R10 = lo
            emit(code, encode::mov64_rm(Gpr::R11, MemoryOperand::base_disp(Gpr::Rsp, 8)));  // R11 = hi
            if node.op == ir::Opcode::Shl {
                emit(code, encode::shld64_cl(Gpr::R11, Gpr::R10));
                emit(code, encode::shl64_cl(Gpr::R10));
                emit(code, encode::and64_ri(Gpr::Rcx, 64));
                emit(code, encode::cmovcc64_rr(CondCode::NE, Gpr::R11, Gpr::R10));
                emit(code, encode::movabs64_ri64(Gpr::Rcx, 0));
                emit(code, encode::cmovcc64_rr(CondCode::NE, Gpr::R10, Gpr::Rcx));
            } else {
                emit(code, encode::shrd64_cl(Gpr::R10, Gpr::R11));
                if node.op == ir::Opcode::ShrS {
                    emit(code, encode::sar64_cl(Gpr::R11));
                    // Compute sign_fill (`a_hi >>s 63`) into `[RSP+8]` BEFORE testing `rcx & 64`!
                    emit(code, encode::push64_r(Gpr::R10)); // save out_lo_lt64
                    emit(code, encode::mov64_rm(Gpr::R10, MemoryOperand::base_disp(Gpr::Rsp, 16))); // a_hi
                    emit(code, encode::sar64_ri(Gpr::R10, 63)); // sign_fill
                    emit(code, encode::mov64_mr(MemoryOperand::base_disp(Gpr::Rsp, 16), Gpr::R10));
                    emit(code, encode::pop64_r(Gpr::R10)); // restore out_lo_lt64
                } else {
                    emit(code, encode::shr64_cl(Gpr::R11));
                }
                emit(code, encode::and64_ri(Gpr::Rcx, 64));
                emit(code, encode::cmovcc64_rr(CondCode::NE, Gpr::R10, Gpr::R11));
                if node.op == ir::Opcode::ShrS {
                    // `mov` does NOT modify ZF from `and rcx, 64`!
                    emit(code, encode::mov64_rm(Gpr::Rcx, MemoryOperand::base_disp(Gpr::Rsp, 8)));
                } else {
                    emit(code, encode::movabs64_ri64(Gpr::Rcx, 0));
                }
                emit(code, encode::cmovcc64_rr(CondCode::NE, Gpr::R11, Gpr::Rcx));
            }
            emit(code, encode::pop64_r(Gpr::Rcx));
            emit(code, encode::add64_ri(Gpr::Rsp, 16));
            commit_i128_pair(code, ra, inst_val, Gpr::R10, Gpr::R11);
        }

        ir::Opcode::ExtU => {
            let src_val = ir::Value(node.args[0]);
            let src_ty = func.value_type(src_val);
            let src = load_val_gpr(code, func, ra, src_val, Gpr::R10);
            match src_ty {
                ir::Type::I1 => {
                    if src != Gpr::R10 {
                        emit(code, encode::mov64_rr(Gpr::R10, src));
                    }
                    emit(code, encode::and64_ri(Gpr::R10, 1));
                }
                ir::Type::I8 => emit(code, encode::movzx32_r8(Gpr::R10, src)),
                ir::Type::I16 => emit(code, encode::movzx32_r16(Gpr::R10, src)),
                ir::Type::I32 => emit(code, encode::mov32_rr(Gpr::R10, src)),
                _ => {
                    if src != Gpr::R10 {
                        emit(code, encode::mov64_rr(Gpr::R10, src));
                    }
                }
            }
            emit(code, encode::xor32_rr(Gpr::R11, Gpr::R11));
            commit_i128_pair(code, ra, inst_val, Gpr::R10, Gpr::R11);
        }

        ir::Opcode::ExtS => {
            let src_val = ir::Value(node.args[0]);
            let src_ty = func.value_type(src_val);
            let src = load_val_gpr(code, func, ra, src_val, Gpr::R10);
            match src_ty {
                ir::Type::I1 => {
                    if src != Gpr::R10 {
                        emit(code, encode::mov64_rr(Gpr::R10, src));
                    }
                    emit(code, encode::shl64_ri(Gpr::R10, 63));
                    emit(code, encode::sar64_ri(Gpr::R10, 63));
                }
                ir::Type::I8 => emit(code, encode::movsx64_r8(Gpr::R10, src)),
                ir::Type::I16 => emit(code, encode::movsx64_r16(Gpr::R10, src)),
                ir::Type::I32 => emit(code, encode::movsxd64_r32(Gpr::R10, src)),
                _ => {
                    if src != Gpr::R10 {
                        emit(code, encode::mov64_rr(Gpr::R10, src));
                    }
                }
            }
            emit(code, encode::mov64_rr(Gpr::R11, Gpr::R10));
            emit(code, encode::sar64_ri(Gpr::R11, 63));
            commit_i128_pair(code, ra, inst_val, Gpr::R10, Gpr::R11);
        }

        ir::Opcode::Trunc => {
            let src_val = ir::Value(node.args[0]);
            let dst = dst_gpr(ra, inst_val, Gpr::R10);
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
            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            match cc {
                ir::IntCC::Eq | ir::IntCC::Ne => {
                    let a_lo = load_i128_half(code, func, ra, a, false, Gpr::R10);
                    if a_lo != Gpr::R10 {
                        emit(code, encode::mov64_rr(Gpr::R10, a_lo));
                    }
                    let b_lo = load_i128_half(code, func, ra, b, false, Gpr::R11);
                    emit(code, encode::xor64_rr(Gpr::R10, b_lo));
                    emit(code, encode::push64_r(Gpr::R10));
                    let a_hi = load_i128_half_shifted(code, func, ra, a, true, Gpr::R10, 8);
                    if a_hi != Gpr::R10 {
                        emit(code, encode::mov64_rr(Gpr::R10, a_hi));
                    }
                    let b_hi = load_i128_half_shifted(code, func, ra, b, true, Gpr::R11, 8);
                    emit(code, encode::xor64_rr(Gpr::R10, b_hi));
                    emit(code, encode::pop64_r(Gpr::R11));
                    emit(code, encode::or64_rr(Gpr::R10, Gpr::R11));
                    let cond = if cc == ir::IntCC::Eq { CondCode::E } else { CondCode::NE };
                    emit(code, encode::setcc8_r(cond, dst));
                    emit(code, encode::movzx32_r8(dst, dst));
                }
                _ => {
                    // Swap (a, b) for Ugt/Ule/Sgt/Sle so we only test CF or SF==OF (never ZF!):
                    let (lhs, rhs, cond) = match cc {
                        ir::IntCC::Ult => (a, b, CondCode::B),
                        ir::IntCC::Uge => (a, b, CondCode::AE),
                        ir::IntCC::Ugt => (b, a, CondCode::B),
                        ir::IntCC::Ule => (b, a, CondCode::AE),
                        ir::IntCC::Slt => (a, b, CondCode::L),
                        ir::IntCC::Sge => (a, b, CondCode::GE),
                        ir::IntCC::Sgt => (b, a, CondCode::L),
                        ir::IntCC::Sle => (b, a, CondCode::GE),
                        _ => unreachable!(),
                    };
                    let l_lo = load_i128_half(code, func, ra, lhs, false, Gpr::R10);
                    if l_lo != Gpr::R10 {
                        emit(code, encode::mov64_rr(Gpr::R10, l_lo));
                    }
                    let r_lo = load_i128_half(code, func, ra, rhs, false, Gpr::R11);
                    emit(code, encode::sub64_rr(Gpr::R10, r_lo));
                    let l_hi = load_i128_half(code, func, ra, lhs, true, Gpr::R10);
                    if l_hi != Gpr::R10 {
                        emit(code, encode::mov64_rr(Gpr::R10, l_hi));
                    }
                    let r_hi = load_i128_half(code, func, ra, rhs, true, Gpr::R11);
                    emit(code, encode::sbb64_rr(Gpr::R10, r_hi));
                    emit(code, encode::setcc8_r(cond, dst));
                    emit(code, encode::movzx32_r8(dst, dst));
                }
            }
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::Select => {
            let cond_val = ir::Value(node.aux16 as u16 as u32);
            let t_val = ir::Value(node.args[0]);
            let f_val = ir::Value(node.args[1]);
            let cond_r = load_val_gpr(code, func, ra, cond_val, Gpr::R10);
            emit(code, encode::test64_rr(cond_r, cond_r));
            let f_lo = load_i128_half(code, func, ra, f_val, false, Gpr::R10);
            if f_lo != Gpr::R10 {
                emit(code, encode::mov64_rr(Gpr::R10, f_lo));
            }
            let t_lo = load_i128_half(code, func, ra, t_val, false, Gpr::R11);
            emit(code, encode::cmovcc64_rr(CondCode::NE, Gpr::R10, t_lo));
            emit(code, encode::push64_r(Gpr::R10));
            let f_hi = load_i128_half_shifted(code, func, ra, f_val, true, Gpr::R10, 8);
            if f_hi != Gpr::R10 {
                emit(code, encode::mov64_rr(Gpr::R10, f_hi));
            }
            let t_hi = load_i128_half_shifted(code, func, ra, t_val, true, Gpr::R11, 8);
            emit(code, encode::cmovcc64_rr(CondCode::NE, Gpr::R10, t_hi));
            emit(code, encode::pop64_r(Gpr::R11)); // R11 = lo, R10 = hi
            commit_i128_pair(code, ra, inst_val, Gpr::R11, Gpr::R10);
        }

        _ => {}
    }
}
