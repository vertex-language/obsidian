//! Integer ALU, division, overflow/saturating/carry arithmetic, bitwise/shifts, comparisons, casts, and constants.

use super::*;

pub(super) fn lower_alu(ctx: LowerCtx<'_>, inst_val: ir::Value, node: ir::InstNode) {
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
        ir::Opcode::Const => {
            if matches!(node.ty, ir::Type::F32 | ir::Type::F64) {
                let dst = dst_vec(ra, inst_val, VecReg::V16);
                let bits = func.const_bits(inst_val).unwrap_or(0);
                if bits == 0 {
                    if node.ty == ir::Type::F32 {
                        emit(code, encode::fmov_f32_w32(dst, GprOrXzr::Xzr));
                    } else {
                        emit(code, encode::fmov_f64_x64(dst, GprOrXzr::Xzr));
                    }
                } else if node.ty == ir::Type::F32 {
                    emit_materialize_const(code, Gpr::X16, (bits as u32) as u64);
                    emit(code, encode::fmov_f32_w32(dst, GprOrXzr::Gpr(Gpr::X16)));
                } else {
                    emit_materialize_const(code, Gpr::X16, bits);
                    emit(code, encode::fmov_f64_x64(dst, GprOrXzr::Gpr(Gpr::X16)));
                }
                commit_dst_vec(code, func, ra, inst_val, dst);
            } else {
                let dst = dst_gpr(ra, inst_val, Gpr::X16);
                let bits = func.const_bits(inst_val).unwrap_or(0);
                emit_materialize_const(code, dst, bits);
                commit_dst_gpr(code, ra, inst_val, dst);
            }
        }

        ir::Opcode::PtrAdd | ir::Opcode::Add => {
            let dst = dst_gpr(ra, inst_val, Gpr::X16);
            let lhs_val = ir::Value(node.args[0]);
            if node.has_inline_imm1() {
                let imm = node.inline_imm1();
                if func.insts[lhs_val.index()].op == ir::Opcode::StackSlot {
                    let sp_off = ra.stack_slot_sp_offset(lhs_val).unwrap_or(0) + imm;
                    emit_base_plus_offset(code, dst, frame_reg(ra), frame_off(ra, sp_off, 0));
                } else {
                    let lhs = load_val_gpr(code, func, ra, lhs_val, Gpr::X16);
                    emit_base_plus_offset(code, dst, GprOrSp::Gpr(lhs), imm);
                }
            } else {
                let lhs = load_val_gpr(code, func, ra, lhs_val, Gpr::X16);
                let rhs_val = ir::Value(node.args[1]);
                let (rhs_reg, shift) =
                    resolve_shifted_reg(code, func, ra, folded, rhs_val, Gpr::X17);
                emit(
                    code,
                    encode::add64_shifted(
                        GprOrXzr::Gpr(dst),
                        GprOrXzr::Gpr(lhs),
                        GprOrXzr::Gpr(rhs_reg),
                        shift,
                    ),
                );
            }
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::Sub | ir::Opcode::PtrDiff => {
            let dst = dst_gpr(ra, inst_val, Gpr::X16);
            let lhs = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::X16);
            if node.has_inline_imm1() {
                let imm = node.inline_imm1();
                emit_base_plus_offset(code, dst, GprOrSp::Gpr(lhs), -imm);
            } else {
                let rhs_val = ir::Value(node.args[1]);
                let (rhs_reg, shift) =
                    resolve_shifted_reg(code, func, ra, folded, rhs_val, Gpr::X17);
                emit(
                    code,
                    encode::sub64_shifted(
                        GprOrXzr::Gpr(dst),
                        GprOrXzr::Gpr(lhs),
                        GprOrXzr::Gpr(rhs_reg),
                        shift,
                    ),
                );
            }
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::Mul => {
            let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
            let lhs = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::X16);
            let rhs = load_val_gpr(code, func, ra, ir::Value(node.args[1]), Gpr::X17);
            emit(
                code,
                encode::mul64(GprOrXzr::Gpr(dst_reg), GprOrXzr::Gpr(lhs), GprOrXzr::Gpr(rhs)),
            );
            commit_dst_gpr(code, ra, inst_val, dst_reg);
        }

        ir::Opcode::DivU
        | ir::Opcode::DivS
        | ir::Opcode::RemU
        | ir::Opcode::RemS
        | ir::Opcode::DivRemU
        | ir::Opcode::DivRemS => {
            let lhs_val = ir::Value(node.args[0]);
            let rhs_val = ir::Value(node.args[1]);
            let is_signed = matches!(
                node.op,
                ir::Opcode::DivS | ir::Opcode::RemS | ir::Opcode::DivRemS
            );
            let is_32 = matches!(node.ty, ir::Type::I8 | ir::Type::I16 | ir::Type::I32);

            let load_ext_operand =
                |code: &mut Vec<u8>, val: ir::Value, scratch: Gpr| -> Gpr {
                    let r = load_val_gpr(code, func, ra, val, scratch);
                    match (node.ty, is_signed) {
                        (ir::Type::I8, true) => {
                            emit(
                                code,
                                encode::sxtb64(GprOrXzr::Gpr(scratch), GprOrXzr::Gpr(r)),
                            );
                            scratch
                        }
                        (ir::Type::I8, false) => {
                            emit(
                                code,
                                encode::uxtb(GprOrXzr::Gpr(scratch), GprOrXzr::Gpr(r)),
                            );
                            scratch
                        }
                        (ir::Type::I16, true) => {
                            emit(
                                code,
                                encode::sxth64(GprOrXzr::Gpr(scratch), GprOrXzr::Gpr(r)),
                            );
                            scratch
                        }
                        (ir::Type::I16, false) => {
                            emit(
                                code,
                                encode::uxth(GprOrXzr::Gpr(scratch), GprOrXzr::Gpr(r)),
                            );
                            scratch
                        }
                        _ => r,
                    }
                };

            let emit_div = |code: &mut Vec<u8>, rd: Gpr, rn: Gpr, rm: Gpr| {
                let d = GprOrXzr::Gpr(rd);
                let n = GprOrXzr::Gpr(rn);
                let m = GprOrXzr::Gpr(rm);
                match (is_signed, is_32) {
                    (true, true)   => emit(code, encode::sdiv32(d, n, m)),
                    (true, false)  => emit(code, encode::sdiv64(d, n, m)),
                    (false, true)  => emit(code, encode::udiv32(d, n, m)),
                    (false, false) => emit(code, encode::udiv64(d, n, m)),
                }
            };

            if matches!(node.op, ir::Opcode::DivU | ir::Opcode::DivS) {
                let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
                let lhs = load_ext_operand(code, lhs_val, Gpr::X16);
                let rhs = load_ext_operand(code, rhs_val, Gpr::X17);
                emit_div(code, dst_reg, lhs, rhs);
                commit_dst_gpr(code, ra, inst_val, dst_reg);
            } else if matches!(node.ty, ir::Type::I32 | ir::Type::I64)
                && ra.loc(lhs_val).as_aarch64_gpr().is_some()
            {
                let lhs = ra.loc(lhs_val).as_aarch64_gpr().unwrap();
                let rhs = load_val_gpr(code, func, ra, rhs_val, Gpr::X17);
                emit_div(code, Gpr::X16, lhs, rhs);
                if is_32 {
                    emit(
                        code,
                        encode::msub32(
                            GprOrXzr::Gpr(Gpr::X17),
                            GprOrXzr::Gpr(Gpr::X16),
                            GprOrXzr::Gpr(rhs),
                            GprOrXzr::Gpr(lhs),
                        ),
                    );
                } else {
                    emit(
                        code,
                        encode::msub64(
                            GprOrXzr::Gpr(Gpr::X17),
                            GprOrXzr::Gpr(Gpr::X16),
                            GprOrXzr::Gpr(rhs),
                            GprOrXzr::Gpr(lhs),
                        ),
                    );
                }
                if matches!(node.op, ir::Opcode::RemU | ir::Opcode::RemS) {
                    let dst = dst_gpr(ra, inst_val, Gpr::X17);
                    if dst != Gpr::X17 {
                        emit(code, encode::mov64_rr(dst, Gpr::X17));
                    }
                    commit_dst_gpr(code, ra, inst_val, dst);
                } else {
                    let dst0 = dst_gpr(ra, inst_val, Gpr::X16);
                    if dst0 != Gpr::X16 {
                        emit(code, encode::mov64_rr(dst0, Gpr::X16));
                    }
                    commit_dst_gpr(code, ra, inst_val, dst0);
                    let res2_val = ir::Value(inst_val.0 + 1);
                    let dst1 = dst_gpr(ra, res2_val, Gpr::X17);
                    if dst1 != Gpr::X17 {
                        emit(code, encode::mov64_rr(dst1, Gpr::X17));
                    }
                    commit_dst_gpr(code, ra, res2_val, dst1);
                }
            } else {
                // General path when `lhs` is spilled/const or narrow `I8`/`I16`:
                let lhs = load_ext_operand(code, lhs_val, Gpr::X16);
                let rhs = load_ext_operand(code, rhs_val, Gpr::X17);
                emit_div(code, Gpr::X16, lhs, rhs);
                if is_32 {
                    emit(
                        code,
                        encode::mul32(
                            GprOrXzr::Gpr(Gpr::X17),
                            GprOrXzr::Gpr(Gpr::X16),
                            GprOrXzr::Gpr(rhs),
                        ),
                    );
                } else {
                    emit(
                        code,
                        encode::mul64(
                            GprOrXzr::Gpr(Gpr::X17),
                            GprOrXzr::Gpr(Gpr::X16),
                            GprOrXzr::Gpr(rhs),
                        ),
                    );
                }
                if matches!(node.op, ir::Opcode::DivRemU | ir::Opcode::DivRemS) {
                    let dst0 = dst_gpr(ra, inst_val, Gpr::X16);
                    if dst0 != Gpr::X16 {
                        emit(code, encode::mov64_rr(dst0, Gpr::X16));
                    }
                    commit_dst_gpr(code, ra, inst_val, dst0);
                }
                let lhs2 = load_ext_operand(code, lhs_val, Gpr::X16);
                emit(
                    code,
                    encode::sub64_shifted(
                        GprOrXzr::Gpr(Gpr::X17),
                        GprOrXzr::Gpr(lhs2),
                        GprOrXzr::Gpr(Gpr::X17),
                        Shift::NONE,
                    ),
                );
                let rem_val = if matches!(node.op, ir::Opcode::RemU | ir::Opcode::RemS) {
                    inst_val
                } else {
                    ir::Value(inst_val.0 + 1)
                };
                let dst_rem = dst_gpr(ra, rem_val, Gpr::X17);
                if dst_rem != Gpr::X17 {
                    emit(code, encode::mov64_rr(dst_rem, Gpr::X17));
                }
                commit_dst_gpr(code, ra, rem_val, dst_rem);
            }
        }

        ir::Opcode::Neg => {
            if matches!(node.ty, ir::Type::F32 | ir::Type::F64) {
                let src = load_val_vec(
                    code,
                    func,
                    ra,
                    ir::Value(node.args[0]),
                    VecReg::V16,
                    Gpr::X16,
                );
                let dst = dst_vec(ra, inst_val, VecReg::V16);
                if node.ty == ir::Type::F32 {
                    emit(code, encode::fneg_f32(dst, src));
                } else {
                    emit(code, encode::fneg_f64(dst, src));
                }
                commit_dst_vec(code, func, ra, inst_val, dst);
            } else {
                let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
                let src = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::X16);
                emit(
                    code,
                    encode::sub64_shifted(
                        GprOrXzr::Gpr(dst_reg),
                        GprOrXzr::Xzr,
                        GprOrXzr::Gpr(src),
                        Shift::NONE,
                    ),
                );
                commit_dst_gpr(code, ra, inst_val, dst_reg);
            }
        }

        ir::Opcode::Abs => {
            if matches!(node.ty, ir::Type::F32 | ir::Type::F64) {
                let src = load_val_vec(
                    code,
                    func,
                    ra,
                    ir::Value(node.args[0]),
                    VecReg::V16,
                    Gpr::X16,
                );
                let dst = dst_vec(ra, inst_val, VecReg::V16);
                if node.ty == ir::Type::F32 {
                    emit(code, encode::fabs_f32(dst, src));
                } else {
                    emit(code, encode::fabs_f64(dst, src));
                }
                commit_dst_vec(code, func, ra, inst_val, dst);
            } else {
                let src_raw =
                    load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::X16);
                let src_reg = match node.ty {
                    ir::Type::I8 => {
                        emit(code, encode::sxtb64(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(src_raw)));
                        Gpr::X16
                    }
                    ir::Type::I16 => {
                        emit(code, encode::sxth64(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(src_raw)));
                        Gpr::X16
                    }
                    ir::Type::I32 => {
                        emit(code, encode::sxtw64(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(src_raw)));
                        Gpr::X16
                    }
                    _ => src_raw,
                };
                emit(
                    code,
                    encode::sub64_shifted(
                        GprOrXzr::Gpr(Gpr::X17),
                        GprOrXzr::Xzr,
                        GprOrXzr::Gpr(src_reg),
                        Shift::NONE,
                    ),
                );
                emit(code, encode::cmp64_imm(GprOrSp::Gpr(src_reg), 0, false));
                let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
                emit(
                    code,
                    encode::csel64(
                        GprOrXzr::Gpr(dst_reg),
                        GprOrXzr::Gpr(Gpr::X17),
                        GprOrXzr::Gpr(src_reg),
                        CondCode::LT,
                    ),
                );
                commit_dst_gpr(code, ra, inst_val, dst_reg);
            }
        }

        ir::Opcode::AddOvfS
        | ir::Opcode::AddOvfU
        | ir::Opcode::SubOvfS
        | ir::Opcode::SubOvfU
        | ir::Opcode::MulOvfS
        | ir::Opcode::MulOvfU
            if matches!(node.ty, ir::Type::I8 | ir::Type::I16) =>
        {
            // Narrow widths: on the operands extended to 64 bits the
            // operation is exact, and it overflowed if the result differs
            // from its own extension from the narrow width.
            let is_signed = matches!(node.op, ir::Opcode::AddOvfS | ir::Opcode::SubOvfS | ir::Opcode::MulOvfS);
            let lhs_raw = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::X16);
            let lhs = normalize_subword_aarch64(code, Gpr::X16, lhs_raw, node.ty, is_signed);
            let rhs_raw = load_val_gpr(code, func, ra, ir::Value(node.args[1]), Gpr::X17);
            let rhs = normalize_subword_aarch64(code, Gpr::X17, rhs_raw, node.ty, is_signed);
            let x16 = GprOrXzr::Gpr(Gpr::X16);
            let x17 = GprOrXzr::Gpr(Gpr::X17);
            let (l, r) = (GprOrXzr::Gpr(lhs), GprOrXzr::Gpr(rhs));
            match node.op {
                ir::Opcode::AddOvfS | ir::Opcode::AddOvfU => emit(code, encode::adds64_shifted(x16, l, r, Shift::NONE)),
                ir::Opcode::SubOvfS | ir::Opcode::SubOvfU => emit(code, encode::subs64_shifted(x16, l, r, Shift::NONE)),
                _ => emit(code, encode::mul64(x16, l, r)),
            }
            normalize_subword_aarch64(code, Gpr::X17, Gpr::X16, node.ty, is_signed);
            emit(code, encode::cmp64_shifted(x16, x17, Shift::NONE));
            emit(code, encode::cset64(x17, CondCode::NE));

            let dst0 = dst_gpr(ra, inst_val, Gpr::X16);
            if dst0 != Gpr::X16 {
                emit(code, encode::mov64_rr(dst0, Gpr::X16));
            }
            commit_dst_gpr(code, ra, inst_val, dst0);

            let res2_val = ir::Value(inst_val.0 + 1);
            let dst1 = dst_gpr(ra, res2_val, Gpr::X17);
            if dst1 != Gpr::X17 {
                emit(code, encode::mov64_rr(dst1, Gpr::X17));
            }
            commit_dst_gpr(code, ra, res2_val, dst1);
        }

        ir::Opcode::AddOvfS
        | ir::Opcode::AddOvfU
        | ir::Opcode::SubOvfS
        | ir::Opcode::SubOvfU => {
            let lhs = GprOrXzr::Gpr(load_val_gpr(
                code,
                func,
                ra,
                ir::Value(node.args[0]),
                Gpr::X16,
            ));
            let rhs = GprOrXzr::Gpr(load_val_gpr(
                code,
                func,
                ra,
                ir::Value(node.args[1]),
                Gpr::X17,
            ));
            let x16 = GprOrXzr::Gpr(Gpr::X16);
            let is_add = matches!(node.op, ir::Opcode::AddOvfS | ir::Opcode::AddOvfU);

            if node.ty == ir::Type::I32 {
                if is_add {
                    emit(code, encode::adds32_shifted(x16, lhs, rhs, Shift::NONE));
                } else {
                    emit(code, encode::subs32_shifted(x16, lhs, rhs, Shift::NONE));
                }
            } else if is_add {
                emit(code, encode::adds64_shifted(x16, lhs, rhs, Shift::NONE));
            } else {
                emit(code, encode::subs64_shifted(x16, lhs, rhs, Shift::NONE));
            }

            // Note: On AArch64, `SUBS` sets `C = !borrow`, so unsigned underflow is `CondCode::LO` (`C == 0`),
            // whereas `ADDS` sets `C = carry`, so unsigned overflow is `CondCode::HS` (`C == 1`).
            let ovf_cc = match node.op {
                ir::Opcode::AddOvfS | ir::Opcode::SubOvfS => CondCode::VS,
                ir::Opcode::AddOvfU                       => CondCode::HS,
                _                                         => CondCode::LO,
            };
            emit(code, encode::cset64(GprOrXzr::Gpr(Gpr::X17), ovf_cc));

            let dst0 = dst_gpr(ra, inst_val, Gpr::X16);
            if dst0 != Gpr::X16 {
                emit(code, encode::mov64_rr(dst0, Gpr::X16));
            }
            commit_dst_gpr(code, ra, inst_val, dst0);

            let res2_val = ir::Value(inst_val.0 + 1);
            let dst1 = dst_gpr(ra, res2_val, Gpr::X17);
            if dst1 != Gpr::X17 {
                emit(code, encode::mov64_rr(dst1, Gpr::X17));
            }
            commit_dst_gpr(code, ra, res2_val, dst1);
        }

        ir::Opcode::MulOvfS
        | ir::Opcode::MulOvfU
        | ir::Opcode::MulWideS
        | ir::Opcode::MulWideU => {
            let lhs_val = ir::Value(node.args[0]);
            let rhs_val = ir::Value(node.args[1]);
            let x16 = GprOrXzr::Gpr(Gpr::X16);
            let x17 = GprOrXzr::Gpr(Gpr::X17);

            if node.ty == ir::Type::I32
                && matches!(node.op, ir::Opcode::MulOvfS | ir::Opcode::MulOvfU)
            {
                let lhs = GprOrXzr::Gpr(load_val_gpr(code, func, ra, lhs_val, Gpr::X16));
                let rhs = GprOrXzr::Gpr(load_val_gpr(code, func, ra, rhs_val, Gpr::X17));
                if node.op == ir::Opcode::MulOvfS {
                    emit(code, encode::smull(x16, lhs, rhs));
                    emit(code, encode::sxtw64(x17, x16));
                    emit(code, encode::cmp64_shifted(x16, x17, Shift::NONE));
                    emit(code, encode::cset64(x17, CondCode::NE));
                    emit(code, encode::mov32_rr(Gpr::X16, Gpr::X16));
                } else {
                    emit(code, encode::umull(x16, lhs, rhs));
                    emit(code, encode::lsr64_imm(x17, x16, 32));
                    emit(code, encode::cmp64_imm(GprOrSp::Gpr(Gpr::X17), 0, false));
                    emit(code, encode::cset64(x17, CondCode::NE));
                    emit(code, encode::mov32_rr(Gpr::X16, Gpr::X16));
                }
                let dst0 = dst_gpr(ra, inst_val, Gpr::X16);
                if dst0 != Gpr::X16 {
                    emit(code, encode::mov64_rr(dst0, Gpr::X16));
                }
                commit_dst_gpr(code, ra, inst_val, dst0);
                let res2_val = ir::Value(inst_val.0 + 1);
                let dst1 = dst_gpr(ra, res2_val, Gpr::X17);
                if dst1 != Gpr::X17 {
                    emit(code, encode::mov64_rr(dst1, Gpr::X17));
                }
                commit_dst_gpr(code, ra, res2_val, dst1);
            } else {
                let is_signed = matches!(node.op, ir::Opcode::MulOvfS | ir::Opcode::MulWideS);
                let emit_high = |code: &mut Vec<u8>, rd: GprOrXzr, rn: GprOrXzr, rm: GprOrXzr| {
                    if is_signed {
                        emit(code, encode::smulh64(rd, rn, rm));
                    } else {
                        emit(code, encode::umulh64(rd, rn, rm));
                    }
                };

                if let Some(lhs_gpr) = ra.loc(lhs_val).as_aarch64_gpr() {
                    let lhs = GprOrXzr::Gpr(lhs_gpr);
                    let rhs = GprOrXzr::Gpr(load_val_gpr(code, func, ra, rhs_val, Gpr::X17));
                    emit(code, encode::mul64(x16, lhs, rhs));
                    emit_high(code, x17, lhs, rhs);
                } else if let Some(rhs_gpr) = ra.loc(rhs_val).as_aarch64_gpr() {
                    let lhs = GprOrXzr::Gpr(load_val_gpr(code, func, ra, lhs_val, Gpr::X16));
                    let rhs = GprOrXzr::Gpr(rhs_gpr);
                    emit_high(code, x17, lhs, rhs);
                    emit(code, encode::mul64(x16, lhs, rhs));
                } else {
                    // Both `lhs` and `rhs` are spilled/const: compute `high` into `X17`, reload `lhs` into `X16`, then compute `low` into `X16`!
                    let lhs = GprOrXzr::Gpr(load_val_gpr(code, func, ra, lhs_val, Gpr::X16));
                    let rhs = GprOrXzr::Gpr(load_val_gpr(code, func, ra, rhs_val, Gpr::X17));
                    emit(code, encode::mul64(x16, lhs, rhs));
                    let dst0 = dst_gpr(ra, inst_val, Gpr::X16);
                    if dst0 != Gpr::X16 {
                        emit(code, encode::mov64_rr(dst0, Gpr::X16));
                    }
                    commit_dst_gpr(code, ra, inst_val, dst0);
                    let lhs2 = GprOrXzr::Gpr(load_val_gpr(code, func, ra, lhs_val, Gpr::X16));
                    emit_high(code, x17, lhs2, rhs);
                    if matches!(node.op, ir::Opcode::MulOvfS | ir::Opcode::MulOvfU) {
                        let low_reg = load_val_gpr(code, func, ra, inst_val, Gpr::X16);
                        emit(code, encode::mov64_rr(Gpr::X16, low_reg));
                    }
                }

                if node.op == ir::Opcode::MulOvfS {
                    emit(code, encode::cmp64_shifted(x17, x16, Shift::asr(63)));
                    emit(code, encode::cset64(x17, CondCode::NE));
                } else if node.op == ir::Opcode::MulOvfU {
                    emit(code, encode::cmp64_imm(GprOrSp::Gpr(Gpr::X17), 0, false));
                    emit(code, encode::cset64(x17, CondCode::NE));
                }

                let dst0 = dst_gpr(ra, inst_val, Gpr::X16);
                if dst0 != Gpr::X16 {
                    emit(code, encode::mov64_rr(dst0, Gpr::X16));
                }
                commit_dst_gpr(code, ra, inst_val, dst0);

                let res2_val = ir::Value(inst_val.0 + 1);
                let dst1 = dst_gpr(ra, res2_val, Gpr::X17);
                if dst1 != Gpr::X17 {
                    emit(code, encode::mov64_rr(dst1, Gpr::X17));
                }
                commit_dst_gpr(code, ra, res2_val, dst1);
            }
        }

        ir::Opcode::AddSatS | ir::Opcode::AddSatU | ir::Opcode::SubSatS | ir::Opcode::SubSatU => {
            let is_signed = matches!(node.op, ir::Opcode::AddSatS | ir::Opcode::SubSatS);
            let is_sub = matches!(node.op, ir::Opcode::SubSatS | ir::Opcode::SubSatU);
            let bits: u32 = match node.ty {
                ir::Type::I1 | ir::Type::I8 => 8,
                ir::Type::I16 => 16,
                ir::Type::I32 => 32,
                _ => 64,
            };
            let lhs_raw = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::X16);
            let lhs = normalize_subword_aarch64(code, Gpr::X16, lhs_raw, node.ty, is_signed);
            let rhs_raw = load_val_gpr(code, func, ra, ir::Value(node.args[1]), Gpr::X17);
            let rhs = normalize_subword_aarch64(code, Gpr::X17, rhs_raw, node.ty, is_signed);
            let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);

            if bits == 64 {
                if is_sub {
                    emit(code, encode::subs64_shifted(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(lhs), GprOrXzr::Gpr(rhs), Shift::NONE));
                } else {
                    emit(code, encode::adds64_shifted(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(lhs), GprOrXzr::Gpr(rhs), Shift::NONE));
                }
                if is_signed {
                    // NZCV flags survive ASR & EOR!
                    // X17 = (X16 >>a 63) ^ 0x8000_0000_0000_0000 => i64::MAX if X16<0 else i64::MIN.
                    emit(code, encode::asr64_imm(GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X16), 63));
                    let sign_bit = LogicalImm::try_encode64(1u64 << 63).unwrap();
                    emit(code, encode::eor64_imm(GprOrSp::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X17), sign_bit));
                    emit(code, encode::csel64(GprOrXzr::Gpr(dst_reg), GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X16), CondCode::VS));
                } else if is_sub {
                    // ARM64 SUBS sets C=1 (HS) when NO borrow (`lhs >= rhs`):
                    emit(code, encode::csel64(GprOrXzr::Gpr(dst_reg), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Xzr, CondCode::HS));
                } else {
                    emit_materialize_const(code, Gpr::X17, u64::MAX);
                    emit(code, encode::csel64(GprOrXzr::Gpr(dst_reg), GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X16), CondCode::HS));
                }
            } else {
                // Sub-word (8/16/32) normalized to 64-bit: cannot overflow 64 bits!
                if is_sub {
                    emit(code, encode::sub64_shifted(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(lhs), GprOrXzr::Gpr(rhs), Shift::NONE));
                } else {
                    emit(code, encode::add64_shifted(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(lhs), GprOrXzr::Gpr(rhs), Shift::NONE));
                }
                if is_signed {
                    let max_s = (1i64 << (bits - 1)) - 1;
                    let min_s = -(1i64 << (bits - 1));
                    emit_materialize_const(code, Gpr::X17, max_s as u64);
                    emit(code, encode::cmp64_shifted(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17), Shift::NONE));
                    emit(code, encode::csel64(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X16), CondCode::GT));
                    emit_materialize_const(code, Gpr::X17, min_s as u64);
                    emit(code, encode::cmp64_shifted(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17), Shift::NONE));
                    emit(code, encode::csel64(GprOrXzr::Gpr(dst_reg), GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X16), CondCode::LT));
                } else if is_sub {
                    emit(code, encode::cmp64_imm(GprOrSp::Gpr(Gpr::X16), 0, false));
                    emit(code, encode::csel64(GprOrXzr::Gpr(dst_reg), GprOrXzr::Xzr, GprOrXzr::Gpr(Gpr::X16), CondCode::LT));
                } else {
                    let max_u = (1u64 << bits) - 1;
                    emit_materialize_const(code, Gpr::X17, max_u);
                    emit(code, encode::cmp64_shifted(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17), Shift::NONE));
                    emit(code, encode::csel64(GprOrXzr::Gpr(dst_reg), GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X16), CondCode::HI));
                }
            }
            commit_dst_gpr(code, ra, inst_val, dst_reg);
        }

        ir::Opcode::AddCarry | ir::Opcode::SubBorrow => {
            let is_sub = node.op == ir::Opcode::SubBorrow;
            let bits: u32 = match node.ty {
                ir::Type::I1 | ir::Type::I8 => 8,
                ir::Type::I16 => 16,
                ir::Type::I32 => 32,
                _ => 64,
            };
            let lhs_r = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::X16);
            let lhs = normalize_subword_aarch64(code, Gpr::X16, lhs_r, node.ty, false);
            let rhs_r = load_val_gpr(code, func, ra, ir::Value(node.args[1]), Gpr::X17);
            let rhs = normalize_subword_aarch64(code, Gpr::X17, rhs_r, node.ty, false);
            let carry_val = func.aux_value(&node);
            let res_dst = dst_gpr(ra, inst_val, Gpr::X16);
            let carry_proj = ir::Value(inst_val.0 + 1);
            let carry_dst = dst_gpr(ra, carry_proj, Gpr::X17);

            // Save lhs/rhs on stack briefly so X16/X17 can hold carry_in safely without aliasing:
            let neg16 = PairOffset7::try_new_64(-16).unwrap();
            let pos16 = PairOffset7::try_new_64(16).unwrap();
            emit(code, encode::stp64_pre(GprOrXzr::Gpr(lhs), GprOrXzr::Gpr(rhs), GprOrSp::Sp, neg16));
            let cin_r = if let Some(r) = ra.loc(carry_val).as_aarch64_gpr() {
                r
            } else if func.insts[carry_val.index()].op == ir::Opcode::Const {
                emit_materialize_const(code, Gpr::X16, func.const_bits(carry_val).unwrap_or(0));
                Gpr::X16
            } else if let Some(sp_off) = ra.spill_sp_offset(carry_val) {
                emit_aarch64_load(code, Gpr::X16, frame_reg(ra), frame_off(ra, sp_off, 16), ir::Type::I64, None);
                Gpr::X16
            } else {
                emit_materialize_const(code, Gpr::X16, 0);
                Gpr::X16
            };
            let mask1 = LogicalImm::try_encode64(1).unwrap();
            emit(code, encode::and64_imm(GprOrSp::Gpr(Gpr::X16), GprOrXzr::Gpr(cin_r), mask1));
            if bits == 64 {
                if is_sub {
                    // ARM64 SBCS computes `a - b - !C`: set C=1 when bin==0, C=0 when bin==1 (`CMP XZR, X16`):
                    emit(code, encode::cmp64_shifted(GprOrXzr::Xzr, GprOrXzr::Gpr(Gpr::X16), Shift::NONE));
                } else {
                    // Set C=1 when cin==1 (`CMP X16, #1`):
                    emit(code, encode::cmp64_imm(GprOrSp::Gpr(Gpr::X16), 1, false));
                }
                emit(code, encode::ldp64_post(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17), GprOrSp::Sp, pos16));
                if is_sub {
                    emit(code, encode::sbcs64(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17)));
                    emit(code, encode::csinc64(GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Xzr, GprOrXzr::Xzr, CondCode::HS)); // 1 if LO (borrow)
                } else {
                    emit(code, encode::adcs64(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17)));
                    emit(code, encode::csinc64(GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Xzr, GprOrXzr::Xzr, CondCode::LO)); // 1 if HS (carry)
                }
            } else {
                // Sub-word widened to 64-bit:
                emit(code, encode::ldr64_uimm(GprOrXzr::Gpr(Gpr::X17), GprOrSp::Sp, 0)); // lhs
                if is_sub {
                    emit(code, encode::sub64_shifted(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X16), Shift::NONE)); // lhs - bin
                    emit(code, encode::ldr64_uimm(GprOrXzr::Gpr(Gpr::X17), GprOrSp::Sp, 1)); // rhs
                    emit(code, encode::sub64_shifted(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17), Shift::NONE)); // lhs - rhs - bin
                } else {
                    emit(code, encode::add64_shifted(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X16), Shift::NONE)); // lhs + cin
                    emit(code, encode::ldr64_uimm(GprOrXzr::Gpr(Gpr::X17), GprOrSp::Sp, 1)); // rhs
                    emit(code, encode::add64_shifted(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17), Shift::NONE)); // lhs + rhs + cin
                }
                emit_sp_adjust(code, false, 16);
                emit(code, encode::lsr64_imm(GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X16), bits as u8));
                emit(code, encode::and64_imm(GprOrSp::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X17), mask1));
                let _ = normalize_subword_aarch64(code, Gpr::X16, Gpr::X16, node.ty, false);
            }
            if res_dst != Gpr::X16 {
                emit(code, encode::mov64_rr(res_dst, Gpr::X16));
            }
            commit_dst_gpr(code, ra, inst_val, res_dst);
            if carry_dst != Gpr::X17 {
                emit(code, encode::mov64_rr(carry_dst, Gpr::X17));
            }
            commit_dst_gpr(code, ra, carry_proj, carry_dst);
        }

        _ => unreachable!("unexpected opcode in lower_alu"),
    }
}
