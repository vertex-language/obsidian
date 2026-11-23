//! Bitwise, shifts/rotates/funnel, bit-manipulation, `ICmp`, `Min`/`Max`, `Select`, and integer cast lowering.

use super::*;

pub(super) fn lower_bitops(ctx: LowerCtx<'_>, inst_val: ir::Value, node: ir::InstNode) {
    #[allow(unused_variables)]
    let idx = inst_val.index();
    #[allow(unused_variables, unused_mut)]
    let LowerCtx {
        target,
        func,
        sym_uses_got,
        sym_is_tls,
        tls_index_sym,
        unwind_resume_sym,
        emutls_get_addr_sym,
        ra,
        folded,
        saved_gprs,
        saved_vecs,
        has_dyn_alloc,
        needs_fp_lr_save,
        b_idx,
        code,
        relocs,
        patches,
        pending_call_sites,
        jump_table_patches,
    } = ctx;
    match node.op {
        ir::Opcode::And | ir::Opcode::Or | ir::Opcode::Xor => {
            let dst = dst_gpr(ra, inst_val, Gpr::X16);
            let lhs = GprOrXzr::Gpr(load_val_gpr(
                code,
                func,
                ra,
                ir::Value(node.args[0]),
                Gpr::X16,
            ));
            if node.has_inline_imm1() {
                let imm_u64 = (node.inline_imm1() as i64) as u64;
                if let Some(limm) = LogicalImm::try_encode64(imm_u64) {
                    let dst_sp = GprOrSp::Gpr(dst);
                    match node.op {
                        ir::Opcode::And => emit(code, encode::and64_imm(dst_sp, lhs, limm)),
                        ir::Opcode::Or  => emit(code, encode::orr64_imm(dst_sp, lhs, limm)),
                        _               => emit(code, encode::eor64_imm(dst_sp, lhs, limm)),
                    }
                } else {
                    emit_materialize_const(code, Gpr::X17, imm_u64);
                    let dst_xzr = GprOrXzr::Gpr(dst);
                    let rhs_xzr = GprOrXzr::Gpr(Gpr::X17);
                    match node.op {
                        ir::Opcode::And => emit(code, encode::and64_shifted(dst_xzr, lhs, rhs_xzr, Shift::NONE)),
                        ir::Opcode::Or  => emit(code, encode::orr64_shifted(dst_xzr, lhs, rhs_xzr, Shift::NONE)),
                        _               => emit(code, encode::eor64_shifted(dst_xzr, lhs, rhs_xzr, Shift::NONE)),
                    }
                }
            } else {
                let (rhs_reg, shift) =
                    resolve_shifted_reg(code, func, ra, folded, ir::Value(node.args[1]), Gpr::X17);
                let dst_xzr = GprOrXzr::Gpr(dst);
                let rhs_xzr = GprOrXzr::Gpr(rhs_reg);
                match node.op {
                    ir::Opcode::And => emit(code, encode::and64_shifted(dst_xzr, lhs, rhs_xzr, shift)),
                    ir::Opcode::Or  => emit(code, encode::orr64_shifted(dst_xzr, lhs, rhs_xzr, shift)),
                    _               => emit(code, encode::eor64_shifted(dst_xzr, lhs, rhs_xzr, shift)),
                }
            }
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::Shl | ir::Opcode::ShrU | ir::Opcode::ShrS => {
            let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
            let dst = GprOrXzr::Gpr(dst_reg);
            let lhs_val = ir::Value(node.args[0]);
            let lhs_reg = load_val_gpr(code, func, ra, lhs_val, Gpr::X16);
            let lhs = GprOrXzr::Gpr(lhs_reg);
            let const_shift = if node.has_inline_imm1() {
                Some(node.inline_imm1() as u8)
            } else {
                func.const_bits(ir::Value(node.args[1])).map(|b| b as u8)
            };

            if let Some(shift) = const_shift {
                match (node.op, node.ty) {
                    (ir::Opcode::Shl, ir::Type::I32)  => emit(code, encode::lsl32_imm(dst, lhs, shift)),
                    (ir::Opcode::Shl, _)              => emit(code, encode::lsl64_imm(dst, lhs, shift)),
                    (ir::Opcode::ShrU, ir::Type::I8)  => {
                        emit(code, encode::uxtb(dst, lhs));
                        emit(code, encode::lsr32_imm(dst, dst, shift));
                    }
                    (ir::Opcode::ShrU, ir::Type::I16) => {
                        emit(code, encode::uxth(dst, lhs));
                        emit(code, encode::lsr32_imm(dst, dst, shift));
                    }
                    (ir::Opcode::ShrU, ir::Type::I32) => emit(code, encode::lsr32_imm(dst, lhs, shift)),
                    (ir::Opcode::ShrU, _)             => emit(code, encode::lsr64_imm(dst, lhs, shift)),
                    (ir::Opcode::ShrS, ir::Type::I8)  => {
                        emit(code, encode::sxtb64(dst, lhs));
                        emit(code, encode::asr32_imm(dst, dst, shift));
                    }
                    (ir::Opcode::ShrS, ir::Type::I16) => {
                        emit(code, encode::sxth64(dst, lhs));
                        emit(code, encode::asr32_imm(dst, dst, shift));
                    }
                    (ir::Opcode::ShrS, ir::Type::I32) => emit(code, encode::asr32_imm(dst, lhs, shift)),
                    (_, _)                            => emit(code, encode::asr64_imm(dst, lhs, shift)),
                }
            } else {
                let rhs_reg = load_val_gpr(code, func, ra, ir::Value(node.args[1]), Gpr::X17);
                let rhs = GprOrXzr::Gpr(rhs_reg);
                match (node.op, node.ty) {
                    (ir::Opcode::Shl, ir::Type::I32)  => emit(code, encode::lslv32(dst, lhs, rhs)),
                    (ir::Opcode::Shl, _)              => emit(code, encode::lslv64(dst, lhs, rhs)),
                    (ir::Opcode::ShrU, ir::Type::I8)  => {
                        emit(code, encode::uxtb(GprOrXzr::Gpr(Gpr::X16), lhs));
                        emit(code, encode::lsrv32(dst, GprOrXzr::Gpr(Gpr::X16), rhs));
                    }
                    (ir::Opcode::ShrU, ir::Type::I16) => {
                        emit(code, encode::uxth(GprOrXzr::Gpr(Gpr::X16), lhs));
                        emit(code, encode::lsrv32(dst, GprOrXzr::Gpr(Gpr::X16), rhs));
                    }
                    (ir::Opcode::ShrU, ir::Type::I32) => emit(code, encode::lsrv32(dst, lhs, rhs)),
                    (ir::Opcode::ShrU, _)             => emit(code, encode::lsrv64(dst, lhs, rhs)),
                    (ir::Opcode::ShrS, ir::Type::I8)  => {
                        emit(code, encode::sxtb64(GprOrXzr::Gpr(Gpr::X16), lhs));
                        emit(code, encode::asrv32(dst, GprOrXzr::Gpr(Gpr::X16), rhs));
                    }
                    (ir::Opcode::ShrS, ir::Type::I16) => {
                        emit(code, encode::sxth64(GprOrXzr::Gpr(Gpr::X16), lhs));
                        emit(code, encode::asrv32(dst, GprOrXzr::Gpr(Gpr::X16), rhs));
                    }
                    (ir::Opcode::ShrS, ir::Type::I32) => emit(code, encode::asrv32(dst, lhs, rhs)),
                    (_, _)                            => emit(code, encode::asrv64(dst, lhs, rhs)),
                }
            }
            commit_dst_gpr(code, ra, inst_val, dst_reg);
        }

        ir::Opcode::Not => {
            let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
            let dst = GprOrXzr::Gpr(dst_reg);
            let src_reg = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::X16);
            let src = GprOrXzr::Gpr(src_reg);
            match node.ty {
                ir::Type::I1 => {
                    let one = LogicalImm::try_encode64(1).unwrap();
                    emit(code, encode::eor64_imm(GprOrSp::Gpr(dst_reg), src, one));
                }
                ir::Type::I8 => {
                    emit(code, encode::mvn64(dst, src));
                    emit(code, encode::uxtb(dst, dst));
                }
                ir::Type::I16 => {
                    emit(code, encode::mvn64(dst, src));
                    emit(code, encode::uxth(dst, dst));
                }
                ir::Type::I32 => {
                    emit(code, encode::mvn64(dst, src));
                    emit(code, encode::mov32_rr(dst_reg, dst_reg));
                }
                _ => emit(code, encode::mvn64(dst, src)),
            }
            commit_dst_gpr(code, ra, inst_val, dst_reg);
        }

        ir::Opcode::ExtU => {
            let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
            let dst = GprOrXzr::Gpr(dst_reg);
            let src_val = ir::Value(node.args[0]);
            let src_ty = func.value_type(src_val);
            let src_reg = load_val_gpr(code, func, ra, src_val, Gpr::X16);
            let src = GprOrXzr::Gpr(src_reg);
            match src_ty {
                ir::Type::I1 => {
                    let one = LogicalImm::try_encode64(1).unwrap();
                    emit(code, encode::and64_imm(GprOrSp::Gpr(dst_reg), src, one));
                }
                ir::Type::I8  => emit(code, encode::uxtb(dst, src)),
                ir::Type::I16 => emit(code, encode::uxth(dst, src)),
                ir::Type::I32 => emit(code, encode::mov32_rr(dst_reg, src_reg)),
                _ => {
                    if dst_reg != src_reg {
                        emit(code, encode::mov64_rr(dst_reg, src_reg));
                    }
                }
            }
            commit_dst_gpr(code, ra, inst_val, dst_reg);
        }

        ir::Opcode::ExtS => {
            let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
            let dst = GprOrXzr::Gpr(dst_reg);
            let src_val = ir::Value(node.args[0]);
            let src_ty = func.value_type(src_val);
            let src_reg = load_val_gpr(code, func, ra, src_val, Gpr::X16);
            let src = GprOrXzr::Gpr(src_reg);
            match src_ty {
                ir::Type::I1  => emit(code, encode::sbfm64(dst, src, 0, 0)),
                ir::Type::I8  => emit(code, encode::sxtb64(dst, src)),
                ir::Type::I16 => emit(code, encode::sxth64(dst, src)),
                ir::Type::I32 => emit(code, encode::sxtw64(dst, src)),
                _ => {
                    if dst_reg != src_reg {
                        emit(code, encode::mov64_rr(dst_reg, src_reg));
                    }
                }
            }
            commit_dst_gpr(code, ra, inst_val, dst_reg);
        }

        ir::Opcode::Trunc => {
            let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
            let dst = GprOrXzr::Gpr(dst_reg);
            let src_reg = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::X16);
            let src = GprOrXzr::Gpr(src_reg);
            match node.ty {
                ir::Type::I1 => {
                    let one = LogicalImm::try_encode64(1).unwrap();
                    emit(code, encode::and64_imm(GprOrSp::Gpr(dst_reg), src, one));
                }
                ir::Type::I8  => emit(code, encode::uxtb(dst, src)),
                ir::Type::I16 => emit(code, encode::uxth(dst, src)),
                ir::Type::I32 => emit(code, encode::mov32_rr(dst_reg, src_reg)),
                _ => {
                    if dst_reg != src_reg {
                        emit(code, encode::mov64_rr(dst_reg, src_reg));
                    }
                }
            }
            commit_dst_gpr(code, ra, inst_val, dst_reg);
        }

        ir::Opcode::PtrToInt | ir::Opcode::PtrFromInt => {
            let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
            let src_reg = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::X16);
            if dst_reg != src_reg {
                emit(code, encode::mov64_rr(dst_reg, src_reg));
            }
            commit_dst_gpr(code, ra, inst_val, dst_reg);
        }

        ir::Opcode::Bitcast => {
            let src_val = ir::Value(node.args[0]);
            let src_ty = func.value_type(src_val);
            match (src_ty, node.ty) {
                (ir::Type::F32, _) => {
                    let src = load_val_vec(code, func, ra, src_val, VecReg::V16, Gpr::X16);
                    let dst = dst_gpr(ra, inst_val, Gpr::X16);
                    emit(code, encode::fmov_w32_f32(GprOrXzr::Gpr(dst), src));
                    commit_dst_gpr(code, ra, inst_val, dst);
                }
                (ir::Type::F64, _) => {
                    let src = load_val_vec(code, func, ra, src_val, VecReg::V16, Gpr::X16);
                    let dst = dst_gpr(ra, inst_val, Gpr::X16);
                    emit(code, encode::fmov_x64_f64(GprOrXzr::Gpr(dst), src));
                    commit_dst_gpr(code, ra, inst_val, dst);
                }
                (_, ir::Type::F32) => {
                    let src = load_val_gpr(code, func, ra, src_val, Gpr::X16);
                    let dst = dst_vec(ra, inst_val, VecReg::V16);
                    emit(code, encode::fmov_f32_w32(dst, GprOrXzr::Gpr(src)));
                    commit_dst_vec(code, func, ra, inst_val, dst);
                }
                (_, ir::Type::F64) => {
                    let src = load_val_gpr(code, func, ra, src_val, Gpr::X16);
                    let dst = dst_vec(ra, inst_val, VecReg::V16);
                    emit(code, encode::fmov_f64_x64(dst, GprOrXzr::Gpr(src)));
                    commit_dst_vec(code, func, ra, inst_val, dst);
                }
                _ => {
                    let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
                    let src_reg = load_val_gpr(code, func, ra, src_val, Gpr::X16);
                    if dst_reg != src_reg {
                        emit(code, encode::mov64_rr(dst_reg, src_reg));
                    }
                    commit_dst_gpr(code, ra, inst_val, dst_reg);
                }
            }
        }

        ir::Opcode::AndNot | ir::Opcode::OrNot | ir::Opcode::XorNot => {
            let lhs = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::X16);
            let rhs = load_val_gpr(code, func, ra, ir::Value(node.args[1]), Gpr::X17);
            let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
            let (d, l, r) = (GprOrXzr::Gpr(dst_reg), GprOrXzr::Gpr(lhs), GprOrXzr::Gpr(rhs));
            match node.op {
                ir::Opcode::AndNot => emit(code, encode::bic64(d, l, r)),
                ir::Opcode::OrNot => emit(code, encode::orn64(d, l, r)),
                _ => emit(code, encode::eon64(d, l, r)),
            }
            commit_dst_gpr(code, ra, inst_val, dst_reg);
        }

        ir::Opcode::MinS | ir::Opcode::MinU | ir::Opcode::MaxS | ir::Opcode::MaxU => {
            let is_signed = matches!(node.op, ir::Opcode::MinS | ir::Opcode::MaxS);
            let lhs_raw = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::X16);
            let lhs = normalize_subword_aarch64(code, Gpr::X16, lhs_raw, node.ty, is_signed);
            let rhs_raw = load_val_gpr(code, func, ra, ir::Value(node.args[1]), Gpr::X17);
            let rhs = normalize_subword_aarch64(code, Gpr::X17, rhs_raw, node.ty, is_signed);
            let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
            emit(code, encode::cmp64_shifted(GprOrXzr::Gpr(lhs), GprOrXzr::Gpr(rhs), Shift::NONE));
            let cc = match node.op {
                ir::Opcode::MinS => CondCode::LT,
                ir::Opcode::MinU => CondCode::LO,
                ir::Opcode::MaxS => CondCode::GT,
                _ => CondCode::HI,
            };
            emit(code, encode::csel64(GprOrXzr::Gpr(dst_reg), GprOrXzr::Gpr(lhs), GprOrXzr::Gpr(rhs), cc));
            commit_dst_gpr(code, ra, inst_val, dst_reg);
        }

        ir::Opcode::Fshl | ir::Opcode::Fshr => {
            let is_left = node.op == ir::Opcode::Fshl;
            let width: u64 = match node.ty {
                ir::Type::I1 | ir::Type::I8 => 8,
                ir::Type::I16 => 16,
                ir::Type::I32 => 32,
                _ => 64,
            };
            let hi_val = ir::Value(node.args[0]);
            let lo_val = ir::Value(node.args[1]);
            let amt_val = ir::Value(node.aux16 as u16 as u32);
            let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
            // Preserve operands on a small 16-byte stack scratch if needed to avoid clobbers:
            // Compute: s = amt & (W - 1); inv = W - s.
            // For fshl: if s == 0 { hi } else { (hi << s) | (lo >> (W - s)) }
            // For fshr: if s == 0 { lo } else { (lo >> s) | (hi << (W - s)) }
            let neg32 = PairOffset7::try_new_64(-32).unwrap();
            let hi_r = load_val_gpr(code, func, ra, hi_val, Gpr::X16);
            let hi_n = normalize_subword_aarch64(code, Gpr::X16, hi_r, node.ty, false);
            let lo_r = load_val_gpr(code, func, ra, lo_val, Gpr::X17);
            let lo_n = normalize_subword_aarch64(code, Gpr::X17, lo_r, node.ty, false);
            emit(code, encode::stp64_pre(GprOrXzr::Gpr(hi_n), GprOrXzr::Gpr(lo_n), GprOrSp::Sp, neg32));
            // Load amt (adjusting SP offset by +32 if spilled!):
            let amt_r = if let Some(r) = ra.loc(amt_val).as_aarch64_gpr() {
                r
            } else if func.insts[amt_val.index()].op == ir::Opcode::Const {
                emit_materialize_const(code, Gpr::X16, func.const_bits(amt_val).unwrap_or(0));
                Gpr::X16
            } else if let Some(sp_off) = ra.spill_sp_offset(amt_val) {
                emit_aarch64_load(code, Gpr::X16, GprOrSp::Sp, sp_off + 32, ir::Type::I64, None);
                Gpr::X16
            } else {
                emit_materialize_const(code, Gpr::X16, 0);
                Gpr::X16
            };
            let mask_imm = LogicalImm::try_encode64(width - 1).unwrap();
            emit(code, encode::and64_imm(GprOrSp::Gpr(Gpr::X16), GprOrXzr::Gpr(amt_r), mask_imm));
            // Save s at [SP + 16]:
            emit(code, encode::str64_uimm(GprOrXzr::Gpr(Gpr::X16), GprOrSp::Sp, 2));
            // X17 = W - s:
            emit_materialize_const(code, Gpr::X17, width);
            emit(code, encode::sub64_shifted(GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X16), Shift::NONE));
            emit(code, encode::str64_uimm(GprOrXzr::Gpr(Gpr::X17), GprOrSp::Sp, 3));

            // Compute primary shifted part into X16, secondary into X17:
            if is_left {
                // part1 = hi << s
                emit(code, encode::ldr64_uimm(GprOrXzr::Gpr(Gpr::X16), GprOrSp::Sp, 0));
                emit(code, encode::ldr64_uimm(GprOrXzr::Gpr(Gpr::X17), GprOrSp::Sp, 2));
                emit(code, encode::lslv64(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17)));
                emit(code, encode::str64_uimm(GprOrXzr::Gpr(Gpr::X16), GprOrSp::Sp, 0)); // overwrite slot 0 with part1
                // part2 = lo >> (W - s) (zero if s == 0)
                emit(code, encode::ldr64_uimm(GprOrXzr::Gpr(Gpr::X16), GprOrSp::Sp, 1));
                emit(code, encode::ldr64_uimm(GprOrXzr::Gpr(Gpr::X17), GprOrSp::Sp, 3));
                emit(code, encode::lsrv64(GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17)));
                emit(code, encode::ldr64_uimm(GprOrXzr::Gpr(Gpr::X16), GprOrSp::Sp, 2)); // s
                emit(code, encode::cmp64_imm(GprOrSp::Gpr(Gpr::X16), 0, false));
                emit(code, encode::csel64(GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Xzr, GprOrXzr::Gpr(Gpr::X17), CondCode::EQ));
                emit(code, encode::ldr64_uimm(GprOrXzr::Gpr(Gpr::X16), GprOrSp::Sp, 0));
                emit(code, encode::orr64_shifted(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17), Shift::NONE));
            } else {
                // part1 = lo >> s
                emit(code, encode::ldr64_uimm(GprOrXzr::Gpr(Gpr::X16), GprOrSp::Sp, 1));
                emit(code, encode::ldr64_uimm(GprOrXzr::Gpr(Gpr::X17), GprOrSp::Sp, 2));
                emit(code, encode::lsrv64(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17)));
                emit(code, encode::str64_uimm(GprOrXzr::Gpr(Gpr::X16), GprOrSp::Sp, 1));
                // part2 = hi << (W - s) (zero if s == 0)
                emit(code, encode::ldr64_uimm(GprOrXzr::Gpr(Gpr::X16), GprOrSp::Sp, 0));
                emit(code, encode::ldr64_uimm(GprOrXzr::Gpr(Gpr::X17), GprOrSp::Sp, 3));
                emit(code, encode::lslv64(GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17)));
                emit(code, encode::ldr64_uimm(GprOrXzr::Gpr(Gpr::X16), GprOrSp::Sp, 2)); // s
                emit(code, encode::cmp64_imm(GprOrSp::Gpr(Gpr::X16), 0, false));
                emit(code, encode::csel64(GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Xzr, GprOrXzr::Gpr(Gpr::X17), CondCode::EQ));
                emit(code, encode::ldr64_uimm(GprOrXzr::Gpr(Gpr::X16), GprOrSp::Sp, 1));
                emit(code, encode::orr64_shifted(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17), Shift::NONE));
            }
            // Restore SP:
            emit_sp_adjust(code, false, 32);
            let res = normalize_subword_aarch64(code, Gpr::X16, Gpr::X16, node.ty, false);
            if dst_reg != res {
                emit(code, encode::mov64_rr(dst_reg, res));
            }
            commit_dst_gpr(code, ra, inst_val, dst_reg);
        }

        ir::Opcode::Rotl | ir::Opcode::Rotr => {
            let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
            let dst = GprOrXzr::Gpr(dst_reg);
            let lhs_reg = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::X16);
            let rhs_reg = load_val_gpr(code, func, ra, ir::Value(node.args[1]), Gpr::X17);
            let lhs = GprOrXzr::Gpr(lhs_reg);
            let rhs = GprOrXzr::Gpr(rhs_reg);
            let is_left = node.op == ir::Opcode::Rotl;
            match node.ty {
                ir::Type::I8 | ir::Type::I16 => {
                    let (bits, mask_u64) = if node.ty == ir::Type::I8 { (8u64, 7u64) } else { (16u64, 15u64) };
                    if node.ty == ir::Type::I8 {
                        emit(code, encode::uxtb(GprOrXzr::Gpr(Gpr::X16), lhs));
                    } else {
                        emit(code, encode::uxth(GprOrXzr::Gpr(Gpr::X16), lhs));
                    }
                    let limm = LogicalImm::try_encode64(mask_u64).unwrap();
                    emit(code, encode::and64_imm(GprOrSp::Gpr(Gpr::X17), rhs, limm));
                    let neg16 = PairOffset7::try_new_64(-16).unwrap();
                    let pos16 = PairOffset7::try_new_64(16).unwrap();
                    emit(code, encode::stp64_pre(GprOrXzr::Gpr(Gpr::X0), GprOrXzr::Gpr(Gpr::X1), GprOrSp::Sp, neg16));
                    emit_materialize_const(code, Gpr::X0, bits);
                    emit(code, encode::sub64_shifted(GprOrXzr::Gpr(Gpr::X0), GprOrXzr::Gpr(Gpr::X0), GprOrXzr::Gpr(Gpr::X17), Shift::NONE));
                    if is_left {
                        emit(code, encode::lslv32(GprOrXzr::Gpr(Gpr::X1), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17)));
                        emit(code, encode::lsrv32(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X0)));
                    } else {
                        emit(code, encode::lsrv32(GprOrXzr::Gpr(Gpr::X1), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17)));
                        emit(code, encode::lslv32(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X0)));
                    }
                    emit(code, encode::orr64_shifted(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X1), Shift::NONE));
                    if node.ty == ir::Type::I8 {
                        emit(code, encode::uxtb(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16)));
                    } else {
                        emit(code, encode::uxth(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16)));
                    }
                    emit(code, encode::ldp64_post(GprOrXzr::Gpr(Gpr::X0), GprOrXzr::Gpr(Gpr::X1), GprOrSp::Sp, pos16));
                    if dst_reg != Gpr::X16 {
                        emit(code, encode::mov64_rr(dst_reg, Gpr::X16));
                    }
                }
                ir::Type::I32 => {
                    if is_left {
                        emit(code, encode::sub64_shifted(GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Xzr, rhs, Shift::NONE));
                        emit(code, encode::rorv32(dst, lhs, GprOrXzr::Gpr(Gpr::X17)));
                    } else {
                        emit(code, encode::rorv32(dst, lhs, rhs));
                    }
                }
                _ => {
                    if is_left {
                        emit(code, encode::sub64_shifted(GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Xzr, rhs, Shift::NONE));
                        emit(code, encode::rorv64(dst, lhs, GprOrXzr::Gpr(Gpr::X17)));
                    } else {
                        emit(code, encode::rorv64(dst, lhs, rhs));
                    }
                }
            }
            commit_dst_gpr(code, ra, inst_val, dst_reg);
        }

        ir::Opcode::Clz => {
            let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
            let dst = GprOrXzr::Gpr(dst_reg);
            let src = GprOrXzr::Gpr(load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::X16));
            match node.ty {
                ir::Type::I8 => {
                    emit(code, encode::uxtb(GprOrXzr::Gpr(Gpr::X16), src));
                    emit(code, encode::clz32(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16)));
                    emit(code, encode::sub64_imm(GprOrSp::Gpr(dst_reg), GprOrSp::Gpr(Gpr::X16), 24, false));
                }
                ir::Type::I16 => {
                    emit(code, encode::uxth(GprOrXzr::Gpr(Gpr::X16), src));
                    emit(code, encode::clz32(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16)));
                    emit(code, encode::sub64_imm(GprOrSp::Gpr(dst_reg), GprOrSp::Gpr(Gpr::X16), 16, false));
                }
                ir::Type::I32 => emit(code, encode::clz32(dst, src)),
                _             => emit(code, encode::clz64(dst, src)),
            }
            commit_dst_gpr(code, ra, inst_val, dst_reg);
        }

        ir::Opcode::Ctz => {
            // Hardware synthesis on AArch64: `rbit` + `clz` (2 cycles)!
            let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
            let dst = GprOrXzr::Gpr(dst_reg);
            let src = GprOrXzr::Gpr(load_val_gpr(
                code,
                func,
                ra,
                ir::Value(node.args[0]),
                Gpr::X16,
            ));
            match node.ty {
                ir::Type::I8 => {
                    emit(code, encode::uxtb(GprOrXzr::Gpr(Gpr::X16), src));
                    let sent = LogicalImm::try_encode64(0x100).unwrap();
                    emit(code, encode::orr64_imm(GprOrSp::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), sent));
                    emit(code, encode::rbit32(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16)));
                    emit(code, encode::clz32(dst, GprOrXzr::Gpr(Gpr::X16)));
                }
                ir::Type::I16 => {
                    emit(code, encode::uxth(GprOrXzr::Gpr(Gpr::X16), src));
                    let sent = LogicalImm::try_encode64(0x1_0000).unwrap();
                    emit(code, encode::orr64_imm(GprOrSp::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), sent));
                    emit(code, encode::rbit32(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16)));
                    emit(code, encode::clz32(dst, GprOrXzr::Gpr(Gpr::X16)));
                }
                ir::Type::I32 => {
                    emit(code, encode::rbit32(dst, src));
                    emit(code, encode::clz32(dst, dst));
                }
                _ => {
                    emit(code, encode::rbit64(dst, src));
                    emit(code, encode::clz64(dst, dst));
                }
            }
            commit_dst_gpr(code, ra, inst_val, dst_reg);
        }

        ir::Opcode::Popcnt => {
            // Hardware NEON population count: `fmov d16, x_src; cnt v16.8b, v16.8b; addv b16, v16.8b; fmov w_dst, s16`
            let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
            let src_raw = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::X16);
            let src_reg = match node.ty {
                ir::Type::I8 => {
                    emit(code, encode::uxtb(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(src_raw)));
                    Gpr::X16
                }
                ir::Type::I16 => {
                    emit(code, encode::uxth(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(src_raw)));
                    Gpr::X16
                }
                ir::Type::I32 => {
                    emit(code, encode::mov32_rr(Gpr::X16, src_raw));
                    Gpr::X16
                }
                _ => src_raw,
            };
            emit(code, encode::fmov_f64_x64(VecReg::V16, GprOrXzr::Gpr(src_reg)));
            emit(code, encode::cnt_8b(VecReg::V16, VecReg::V16));
            emit(code, encode::addv_8b(VecReg::V16, VecReg::V16));
            emit(code, encode::fmov_w32_f32(GprOrXzr::Gpr(dst_reg), VecReg::V16));
            commit_dst_gpr(code, ra, inst_val, dst_reg);
        }

        ir::Opcode::BitReverse => {
            let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
            let dst = GprOrXzr::Gpr(dst_reg);
            let src = GprOrXzr::Gpr(load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::X16));
            match node.ty {
                ir::Type::I8 => {
                    emit(code, encode::rbit32(GprOrXzr::Gpr(Gpr::X16), src));
                    emit(code, encode::lsr32_imm(dst, GprOrXzr::Gpr(Gpr::X16), 24));
                }
                ir::Type::I16 => {
                    emit(code, encode::rbit32(GprOrXzr::Gpr(Gpr::X16), src));
                    emit(code, encode::lsr32_imm(dst, GprOrXzr::Gpr(Gpr::X16), 16));
                }
                ir::Type::I32 => emit(code, encode::rbit32(dst, src)),
                _             => emit(code, encode::rbit64(dst, src)),
            }
            commit_dst_gpr(code, ra, inst_val, dst_reg);
        }

        ir::Opcode::ByteSwap => {
            let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
            let dst = GprOrXzr::Gpr(dst_reg);
            let src = GprOrXzr::Gpr(load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::X16));
            match node.ty {
                ir::Type::I8 => emit(code, encode::uxtb(dst, src)),
                ir::Type::I16 => {
                    emit(code, encode::rev16_32(GprOrXzr::Gpr(Gpr::X16), src));
                    emit(code, encode::uxth(dst, GprOrXzr::Gpr(Gpr::X16)));
                }
                ir::Type::I32 => emit(code, encode::rev32(dst, src)),
                _             => emit(code, encode::rev64(dst, src)),
            }
            commit_dst_gpr(code, ra, inst_val, dst_reg);
        }

        ir::Opcode::ICmp => {
            let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
            let cc = emit_icmp_flags(code, func, ra, &node);
            emit(code, encode::cset64(GprOrXzr::Gpr(dst_reg), cc));
            commit_dst_gpr(code, ra, inst_val, dst_reg);
        }

        ir::Opcode::Select => {
            let cond_val = ir::Value(node.aux16 as u16 as u32);
            let cond_node = func.insts[cond_val.index()];

            if matches!(node.ty, ir::Type::F32 | ir::Type::F64) {
                let if_true = load_val_vec(
                    code,
                    func,
                    ra,
                    ir::Value(node.args[0]),
                    VecReg::V16,
                    Gpr::X16,
                );
                let if_false = load_val_vec(
                    code,
                    func,
                    ra,
                    ir::Value(node.args[1]),
                    VecReg::V17,
                    Gpr::X17,
                );
                let cc = if folded[cond_val.index()] && cond_node.op == ir::Opcode::ICmp {
                    emit_icmp_flags(code, func, ra, &cond_node)
                } else if folded[cond_val.index()] && cond_node.op == ir::Opcode::FCmp {
                    emit_fcmp_flags(code, func, ra, &cond_node)
                } else {
                    let cond_reg = load_val_gpr(code, func, ra, cond_val, Gpr::X16);
                    emit(code, encode::cmp64_imm(GprOrSp::Gpr(cond_reg), 0, false));
                    CondCode::NE
                };
                let dst = dst_vec(ra, inst_val, VecReg::V16);
                if node.ty == ir::Type::F32 {
                    emit(code, encode::fcsel_f32(dst, if_true, if_false, cc));
                } else {
                    emit(code, encode::fcsel_f64(dst, if_true, if_false, cc));
                }
                commit_dst_vec(code, func, ra, inst_val, dst);
            } else {
                let cc = if folded[cond_val.index()] && cond_node.op == ir::Opcode::ICmp {
                    emit_icmp_flags(code, func, ra, &cond_node)
                } else if folded[cond_val.index()] && cond_node.op == ir::Opcode::FCmp {
                    emit_fcmp_flags(code, func, ra, &cond_node)
                } else {
                    let cond_reg = load_val_gpr(code, func, ra, cond_val, Gpr::X16);
                    emit(code, encode::cmp64_imm(GprOrSp::Gpr(cond_reg), 0, false));
                    CondCode::NE
                };

                let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
                let if_true = GprOrXzr::Gpr(load_val_gpr(
                    code,
                    func,
                    ra,
                    ir::Value(node.args[0]),
                    Gpr::X16,
                ));
                let if_false = GprOrXzr::Gpr(load_val_gpr(
                    code,
                    func,
                    ra,
                    ir::Value(node.args[1]),
                    Gpr::X17,
                ));

                emit(
                    code,
                    encode::csel64(GprOrXzr::Gpr(dst_reg), if_true, if_false, cc),
                );
                commit_dst_gpr(code, ra, inst_val, dst_reg);
            }
        }

        ir::Opcode::Clmul => {
            let lhs_r = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::X16);
            let lhs = normalize_subword_aarch64(code, Gpr::X16, lhs_r, node.ty, false);
            let rhs_r = load_val_gpr(code, func, ra, ir::Value(node.args[1]), Gpr::X17);
            let rhs = normalize_subword_aarch64(code, Gpr::X17, rhs_r, node.ty, false);
            let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
            if target.has_feature(ir::AArch64Features::PMULL) {
                // ARMv8 Crypto hardware carry-less multiply (`PMULL V16.1Q, V16.1D, V17.1D`):
                emit(code, encode::fmov_f64_x64(VecReg::V16, GprOrXzr::Gpr(lhs)));
                emit(code, encode::fmov_f64_x64(VecReg::V17, GprOrXzr::Gpr(rhs)));
                emit(code, encode::pmull_1q(VecReg::V16, VecReg::V16, VecReg::V17));
                emit(code, encode::fmov_x64_f64(GprOrXzr::Gpr(dst_reg), VecReg::V16));
                match node.ty {
                    ir::Type::I8 => emit(code, encode::uxtb(GprOrXzr::Gpr(dst_reg), GprOrXzr::Gpr(dst_reg))),
                    ir::Type::I16 => emit(code, encode::uxth(GprOrXzr::Gpr(dst_reg), GprOrXzr::Gpr(dst_reg))),
                    ir::Type::I32 => emit(code, encode::mov32_rr(dst_reg, dst_reg)),
                    _ => {}
                }
                commit_dst_gpr(code, ra, inst_val, dst_reg);
                return;
            }
            // Carry-less multiply over GF(2) using a clean 100%-portable bit loop on stack scratch:
            // Stack slots: [SP+0]=a, [SP+8]=b, [SP+16]=acc
            let neg32 = PairOffset7::try_new_64(-32).unwrap();
            emit(code, encode::stp64_pre(GprOrXzr::Gpr(lhs), GprOrXzr::Gpr(rhs), GprOrSp::Sp, neg32));
            emit(code, encode::str64_uimm(GprOrXzr::Xzr, GprOrSp::Sp, 2));

            // Loop: while b != 0 { if (b & 1) acc ^= a; a <<= 1; b >>= 1; }
            let loop_top = code.len();
            emit(code, encode::ldr64_uimm(GprOrXzr::Gpr(Gpr::X17), GprOrSp::Sp, 1)); // b
            let cbz_done_pos = code.len();
            emit(code, encode::cbz64_rel19(GprOrXzr::Gpr(Gpr::X17), 0));
            // Load a into X16:
            emit(code, encode::ldr64_uimm(GprOrXzr::Gpr(Gpr::X16), GprOrSp::Sp, 0));
            // Check bit 0 of b: `tst x17, #1` -> if 0, skip xor!
            let mask1 = LogicalImm::try_encode64(1).unwrap();
            emit(code, encode::and64_imm(GprOrSp::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X17), mask1));
            let skip_xor_pos = code.len();
            emit(code, encode::cbz64_rel19(GprOrXzr::Gpr(Gpr::X17), 0));
            emit(code, encode::ldr64_uimm(GprOrXzr::Gpr(Gpr::X17), GprOrSp::Sp, 2)); // acc
            emit(code, encode::eor64_shifted(GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X16), Shift::NONE));
            emit(code, encode::str64_uimm(GprOrXzr::Gpr(Gpr::X17), GprOrSp::Sp, 2));
            let after_xor = code.len();
            // Patch `skip_xor`:
            let skip_words = ((after_xor - skip_xor_pos) / 4) as i32;
            let w = encode::cbz64_rel19(GprOrXzr::Gpr(Gpr::X17), skip_words).0;
            code[skip_xor_pos..skip_xor_pos + 4].copy_from_slice(&w.to_le_bytes());

            // a <<= 1; b >>= 1;
            emit(code, encode::lsl64_imm(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), 1));
            emit(code, encode::str64_uimm(GprOrXzr::Gpr(Gpr::X16), GprOrSp::Sp, 0));
            emit(code, encode::ldr64_uimm(GprOrXzr::Gpr(Gpr::X17), GprOrSp::Sp, 1));
            emit(code, encode::lsr64_imm(GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X17), 1));
            emit(code, encode::str64_uimm(GprOrXzr::Gpr(Gpr::X17), GprOrSp::Sp, 1));
            let back_words = ((loop_top as i32) - (code.len() as i32)) / 4;
            emit(code, encode::b_rel26(back_words));

            let done_pos = code.len();
            let done_words = ((done_pos - cbz_done_pos) / 4) as i32;
            let w_done = encode::cbz64_rel19(GprOrXzr::Gpr(Gpr::X17), done_words).0;
            code[cbz_done_pos..cbz_done_pos + 4].copy_from_slice(&w_done.to_le_bytes());

            emit(code, encode::ldr64_uimm(GprOrXzr::Gpr(Gpr::X16), GprOrSp::Sp, 2));
            emit_sp_adjust(code, false, 32);
            let res = normalize_subword_aarch64(code, Gpr::X16, Gpr::X16, node.ty, false);
            if dst_reg != res {
                emit(code, encode::mov64_rr(dst_reg, res));
            }
            commit_dst_gpr(code, ra, inst_val, dst_reg);
        }

        _ => unreachable!("unexpected opcode in lower_bitops"),
    }
}
