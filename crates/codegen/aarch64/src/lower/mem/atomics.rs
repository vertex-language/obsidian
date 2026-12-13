//! Hardware atomic operations (`AtomicLoad`, `AtomicStore`, `AtomicCas`, `AtomicRmw`, including 128-bit).

use crate::lower::*;

pub(super) fn lower_atomic(ctx: LowerCtx<'_>, inst_val: ir::Value, node: ir::InstNode) {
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
        ir::Opcode::AtomicLoad => {
            let ptr_reg = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::X16);
            if node.ty == ir::Type::I128 {
                if ptr_reg != Gpr::X16 {
                    emit(code, encode::mov64_rr(Gpr::X16, ptr_reg));
                }
                let neg16 = PairOffset7::try_new_64(-16).unwrap();
                let pos16 = PairOffset7::try_new_64(16).unwrap();
                emit(
                    code,
                    encode::stp64_pre(
                        GprOrXzr::Gpr(Gpr::X0),
                        GprOrXzr::Gpr(Gpr::X1),
                        GprOrSp::Sp,
                        neg16,
                    ),
                );
                emit(
                    code,
                    encode::ldaxp64(
                        GprOrXzr::Gpr(Gpr::X0),
                        GprOrXzr::Gpr(Gpr::X1),
                        GprOrSp::Gpr(Gpr::X16),
                    ),
                );
                emit(code, encode::clrex());
                emit(code, encode::mov64_rr(Gpr::X16, Gpr::X0));
                emit(code, encode::mov64_rr(Gpr::X17, Gpr::X1));
                emit(
                    code,
                    encode::ldp64_post(
                        GprOrXzr::Gpr(Gpr::X0),
                        GprOrXzr::Gpr(Gpr::X1),
                        GprOrSp::Sp,
                        pos16,
                    ),
                );
                commit_i128_pair(code, ra, inst_val, Gpr::X16, Gpr::X17);
                return;
            }
            let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
            if node.subop == ir::MemOrder::Relaxed as u8 {
                emit_aarch64_load(code, dst_reg, GprOrSp::Gpr(ptr_reg), 0, node.ty, None);
            } else {
                let d = GprOrXzr::Gpr(dst_reg);
                let p = GprOrSp::Gpr(ptr_reg);
                match node.ty {
                    ir::Type::I1 | ir::Type::I8 => emit(code, encode::ldarb(d, p)),
                    ir::Type::I16               => emit(code, encode::ldarh(d, p)),
                    ir::Type::I32               => emit(code, encode::ldar32(d, p)),
                    _                           => emit(code, encode::ldar64(d, p)),
                }
            }
            commit_dst_gpr(code, ra, inst_val, dst_reg);
        }

        ir::Opcode::AtomicStore => {
            let ptr_val = ir::Value(node.args[0]);
            let val_operand = ir::Value(node.args[1]);
            let store_ty = if node.ty != ir::Type::Void {
                node.ty
            } else {
                func.value_type(val_operand)
            };
            let ptr_reg = load_val_gpr(code, func, ra, ptr_val, Gpr::X16);
            if store_ty == ir::Type::I128 {
                if ptr_reg != Gpr::X16 {
                    emit(code, encode::mov64_rr(Gpr::X16, ptr_reg));
                }
                let neg16 = PairOffset7::try_new_64(-16).unwrap();
                let pos16 = PairOffset7::try_new_64(16).unwrap();
                emit(
                    code,
                    encode::stp64_pre(
                        GprOrXzr::Gpr(Gpr::X0),
                        GprOrXzr::Gpr(Gpr::X1),
                        GprOrSp::Sp,
                        neg16,
                    ),
                );
                emit(
                    code,
                    encode::stp64_pre(
                        GprOrXzr::Gpr(Gpr::X2),
                        GprOrXzr::Gpr(Gpr::X3),
                        GprOrSp::Sp,
                        neg16,
                    ),
                );
                load_saved_i128_half_aarch64(code, func, ra, val_operand, false, Gpr::X0, 32);
                load_saved_i128_half_aarch64(code, func, ra, val_operand, true, Gpr::X1, 32);
                emit(
                    code,
                    encode::ldaxp64(
                        GprOrXzr::Gpr(Gpr::X2),
                        GprOrXzr::Gpr(Gpr::X3),
                        GprOrSp::Gpr(Gpr::X16),
                    ),
                );
                emit(
                    code,
                    encode::stlxp64(
                        GprOrXzr::Gpr(Gpr::X17),
                        GprOrXzr::Gpr(Gpr::X0),
                        GprOrXzr::Gpr(Gpr::X1),
                        GprOrSp::Gpr(Gpr::X16),
                    ),
                );
                emit(code, encode::cbnz64_rel19(GprOrXzr::Gpr(Gpr::X17), -2));
                emit(
                    code,
                    encode::ldp64_post(
                        GprOrXzr::Gpr(Gpr::X2),
                        GprOrXzr::Gpr(Gpr::X3),
                        GprOrSp::Sp,
                        pos16,
                    ),
                );
                emit(
                    code,
                    encode::ldp64_post(
                        GprOrXzr::Gpr(Gpr::X0),
                        GprOrXzr::Gpr(Gpr::X1),
                        GprOrSp::Sp,
                        pos16,
                    ),
                );
                return;
            }
            let val_reg = load_val_gpr(code, func, ra, val_operand, Gpr::X17);
            if node.subop == ir::MemOrder::Relaxed as u8 {
                emit_aarch64_store(code, val_reg, GprOrSp::Gpr(ptr_reg), 0, store_ty);
            } else {
                let v = GprOrXzr::Gpr(val_reg);
                let p = GprOrSp::Gpr(ptr_reg);
                match store_ty {
                    ir::Type::I1 | ir::Type::I8 => emit(code, encode::stlrb(v, p)),
                    ir::Type::I16               => emit(code, encode::stlrh(v, p)),
                    ir::Type::I32               => emit(code, encode::stlr32(v, p)),
                    _                           => emit(code, encode::stlr64(v, p)),
                }
            }
        }

        ir::Opcode::AtomicCas => {
            let ptr_val = ir::Value(node.args[0]);
            let exp_val = ir::Value(node.args[1]);
            let des_val = func.aux_value(&node);
            let ptr_reg = load_val_gpr(code, func, ra, ptr_val, Gpr::X16);
            if ptr_reg != Gpr::X16 {
                emit(code, encode::mov64_rr(Gpr::X16, ptr_reg));
            }
            if node.ty == ir::Type::I128 {
                let neg16 = PairOffset7::try_new_64(-16).unwrap();
                let pos16 = PairOffset7::try_new_64(16).unwrap();
                emit(
                    code,
                    encode::stp64_pre(
                        GprOrXzr::Gpr(Gpr::X0),
                        GprOrXzr::Gpr(Gpr::X1),
                        GprOrSp::Sp,
                        neg16,
                    ),
                );
                emit(
                    code,
                    encode::stp64_pre(
                        GprOrXzr::Gpr(Gpr::X2),
                        GprOrXzr::Gpr(Gpr::X3),
                        GprOrSp::Sp,
                        neg16,
                    ),
                );
                emit(
                    code,
                    encode::stp64_pre(
                        GprOrXzr::Gpr(Gpr::X4),
                        GprOrXzr::Gpr(Gpr::X5),
                        GprOrSp::Sp,
                        neg16,
                    ),
                );
                load_saved_i128_half_aarch64(code, func, ra, exp_val, false, Gpr::X0, 48);
                load_saved_i128_half_aarch64(code, func, ra, exp_val, true, Gpr::X1, 48);
                load_saved_i128_half_aarch64(code, func, ra, des_val, false, Gpr::X2, 48);
                load_saved_i128_half_aarch64(code, func, ra, des_val, true, Gpr::X3, 48);

                if target.has_feature(ir::AArch64Features::LSE) {
                    emit(code, encode::mov64_rr(Gpr::X4, Gpr::X0));
                    emit(code, encode::mov64_rr(Gpr::X5, Gpr::X1));
                    emit(
                        code,
                        encode::lse_caspal64(
                            GprOrXzr::Gpr(Gpr::X0),
                            GprOrXzr::Gpr(Gpr::X2),
                            GprOrSp::Gpr(Gpr::X16),
                        ),
                    );
                    emit(
                        code,
                        encode::eor64_shifted(
                            GprOrXzr::Gpr(Gpr::X4),
                            GprOrXzr::Gpr(Gpr::X0),
                            GprOrXzr::Gpr(Gpr::X4),
                            Shift::NONE,
                        ),
                    );
                    emit(
                        code,
                        encode::eor64_shifted(
                            GprOrXzr::Gpr(Gpr::X5),
                            GprOrXzr::Gpr(Gpr::X1),
                            GprOrXzr::Gpr(Gpr::X5),
                            Shift::NONE,
                        ),
                    );
                    emit(
                        code,
                        encode::orr64_shifted(
                            GprOrXzr::Gpr(Gpr::X4),
                            GprOrXzr::Gpr(Gpr::X4),
                            GprOrXzr::Gpr(Gpr::X5),
                            Shift::NONE,
                        ),
                    );
                    emit(code, encode::cmp64_imm(GprOrSp::Gpr(Gpr::X4), 0, false));
                    emit(code, encode::mov64_rr(Gpr::X16, Gpr::X0));
                    emit(code, encode::mov64_rr(Gpr::X17, Gpr::X1));
                } else {
                    let x0 = GprOrXzr::Gpr(Gpr::X0);
                    let x1 = GprOrXzr::Gpr(Gpr::X1);
                    let x2 = GprOrXzr::Gpr(Gpr::X2);
                    let x3 = GprOrXzr::Gpr(Gpr::X3);
                    let x4 = GprOrXzr::Gpr(Gpr::X4);
                    let x5 = GprOrXzr::Gpr(Gpr::X5);
                    let x17 = GprOrXzr::Gpr(Gpr::X17);
                    let p = GprOrSp::Gpr(Gpr::X16);
                    emit(code, encode::ldaxp64(x4, x5, p));
                    emit(code, encode::cmp64_shifted(x4, x0, Shift::NONE));
                    emit(code, encode::b_cond_rel19(CondCode::NE, 6));
                    emit(code, encode::cmp64_shifted(x5, x1, Shift::NONE));
                    emit(code, encode::b_cond_rel19(CondCode::NE, 4));
                    emit(code, encode::stlxp64(x17, x2, x3, p));
                    emit(code, encode::cbnz64_rel19(x17, -6));
                    emit(code, encode::b_rel26(2));
                    emit(code, encode::clrex());
                    emit(code, encode::mov64_rr(Gpr::X16, Gpr::X4));
                    emit(code, encode::mov64_rr(Gpr::X17, Gpr::X5));
                }

                emit(
                    code,
                    encode::ldp64_post(
                        GprOrXzr::Gpr(Gpr::X4),
                        GprOrXzr::Gpr(Gpr::X5),
                        GprOrSp::Sp,
                        pos16,
                    ),
                );
                emit(
                    code,
                    encode::ldp64_post(
                        GprOrXzr::Gpr(Gpr::X2),
                        GprOrXzr::Gpr(Gpr::X3),
                        GprOrSp::Sp,
                        pos16,
                    ),
                );
                emit(
                    code,
                    encode::ldp64_post(
                        GprOrXzr::Gpr(Gpr::X0),
                        GprOrXzr::Gpr(Gpr::X1),
                        GprOrSp::Sp,
                        pos16,
                    ),
                );
                commit_i128_pair(code, ra, inst_val, Gpr::X16, Gpr::X17);

                let res2_val = ir::Value(inst_val.0 + 1);
                emit(code, encode::cset64(GprOrXzr::Gpr(Gpr::X17), CondCode::EQ));
                let dst1 = dst_gpr(ra, res2_val, Gpr::X17);
                if dst1 != Gpr::X17 {
                    emit(code, encode::mov64_rr(dst1, Gpr::X17));
                }
                commit_dst_gpr(code, ra, res2_val, dst1);
                return;
            }
            let des_reg = load_val_gpr(code, func, ra, des_val, Gpr::X17);
            if des_reg != Gpr::X17 {
                emit(code, encode::mov64_rr(Gpr::X17, des_reg));
            }
            let neg16 = PairOffset7::try_new_64(-16).unwrap();
            let pos16 = PairOffset7::try_new_64(16).unwrap();
            emit(code, encode::stp64_pre(GprOrXzr::Gpr(Gpr::X0), GprOrXzr::Gpr(Gpr::X1), GprOrSp::Sp, neg16));
            emit(code, encode::stp64_pre(GprOrXzr::Gpr(Gpr::X2), GprOrXzr::Gpr(Gpr::X3), GprOrSp::Sp, neg16));

            // Load `expected` into `X0` (adjusted by +32 for pushed pairs) and `desired` into `X1`:
            if let Some(bits) = func.const_bits(exp_val) {
                emit_materialize_const(code, Gpr::X0, bits);
            } else if let Some(r) = ra.loc(exp_val).as_aarch64_gpr() {
                if r != Gpr::X0 {
                    emit(code, encode::mov64_rr(Gpr::X0, r));
                }
            } else if let Some(sp_off) = ra.spill_sp_offset(exp_val) {
                emit_aarch64_load(code, Gpr::X0, frame_reg(ra), frame_off(ra, sp_off, 32), ir::Type::I64, None);
            }
            match node.ty {
                ir::Type::I1 | ir::Type::I8 => emit(code, encode::uxtb(GprOrXzr::Gpr(Gpr::X0), GprOrXzr::Gpr(Gpr::X0))),
                ir::Type::I16               => emit(code, encode::uxth(GprOrXzr::Gpr(Gpr::X0), GprOrXzr::Gpr(Gpr::X0))),
                ir::Type::I32               => emit(code, encode::mov32_rr(Gpr::X0, Gpr::X0)),
                _                           => {}
            }
            emit(code, encode::mov64_rr(Gpr::X1, Gpr::X17));

            if target.has_feature(ir::AArch64Features::LSE) {
                // ARMv8.1 LSE single-instruction hardware CAS (`CASAL X0, X1, [X16]`):
                let size: u8 = match node.ty {
                    ir::Type::I1 | ir::Type::I8 => 0,
                    ir::Type::I16 => 1,
                    ir::Type::I32 => 2,
                    _ => 3,
                };
                emit(code, encode::mov64_rr(Gpr::X2, Gpr::X0));
                emit(
                    code,
                    encode::lse_casal(
                        size,
                        GprOrXzr::Gpr(Gpr::X0),
                        GprOrXzr::Gpr(Gpr::X1),
                        GprOrSp::Gpr(Gpr::X16),
                    ),
                );
                emit(
                    code,
                    encode::cmp64_shifted(
                        GprOrXzr::Gpr(Gpr::X0),
                        GprOrXzr::Gpr(Gpr::X2),
                        Shift::NONE,
                    ),
                );
                emit(code, encode::cset64(GprOrXzr::Gpr(Gpr::X17), CondCode::EQ));
                emit(code, encode::mov64_rr(Gpr::X16, Gpr::X0));
            } else {
                // ARMv8.0 LL/SC CAS loop: `X16 = ptr, X0 = expected, X1 = desired, X2 = old, X3 = status`
                let loop_top = code.len();
                let x2 = GprOrXzr::Gpr(Gpr::X2);
                let x3 = GprOrXzr::Gpr(Gpr::X3);
                let x1 = GprOrXzr::Gpr(Gpr::X1);
                let p = GprOrSp::Gpr(Gpr::X16);
                match node.ty {
                    ir::Type::I1 | ir::Type::I8 => emit(code, encode::ldaxrb(x2, p)),
                    ir::Type::I16               => emit(code, encode::ldaxrh(x2, p)),
                    ir::Type::I32               => emit(code, encode::ldaxr32(x2, p)),
                    _                           => emit(code, encode::ldaxr64(x2, p)),
                }
                emit(code, encode::cmp64_shifted(x2, GprOrXzr::Gpr(Gpr::X0), Shift::NONE));
                // Word +0: `b.ne +5` -> jumps over (`stlxr`, `cbnz`, `movz #1`, `b +3`) to `clrex`
                emit(code, encode::b_cond_rel19(CondCode::NE, 5));
                match node.ty {
                    ir::Type::I1 | ir::Type::I8 => emit(code, encode::stlxrb(x3, x1, p)),
                    ir::Type::I16               => emit(code, encode::stlxrh(x3, x1, p)),
                    ir::Type::I32               => emit(code, encode::stlxr32(x3, x1, p)),
                    _                           => emit(code, encode::stlxr64(x3, x1, p)),
                }
                let back_words = ((loop_top as isize) - (code.len() as isize)) as i32 / 4;
                emit(code, encode::cbnz64_rel19(x3, back_words));
                emit_materialize_const(code, Gpr::X17, 1);
                emit(code, encode::b_rel26(3));
                // Failure path (2 words): `clrex; mov x17, #0`
                emit(code, encode::clrex());
                emit_materialize_const(code, Gpr::X17, 0);
                // Done:
                emit(code, encode::mov64_rr(Gpr::X16, Gpr::X2));
            }
            emit(code, encode::ldp64_post(GprOrXzr::Gpr(Gpr::X2), GprOrXzr::Gpr(Gpr::X3), GprOrSp::Sp, pos16));
            emit(code, encode::ldp64_post(GprOrXzr::Gpr(Gpr::X0), GprOrXzr::Gpr(Gpr::X1), GprOrSp::Sp, pos16));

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

        ir::Opcode::AtomicRmw => {
            let rmw_op = node.subop & 0x0F;
            let ptr_reg = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::X16);
            if ptr_reg != Gpr::X16 {
                emit(code, encode::mov64_rr(Gpr::X16, ptr_reg));
            }
            if node.ty == ir::Type::I128 {
                let rhs_val = ir::Value(node.args[1]);
                let neg16 = PairOffset7::try_new_64(-16).unwrap();
                let pos16 = PairOffset7::try_new_64(16).unwrap();
                emit(
                    code,
                    encode::stp64_pre(
                        GprOrXzr::Gpr(Gpr::X0),
                        GprOrXzr::Gpr(Gpr::X1),
                        GprOrSp::Sp,
                        neg16,
                    ),
                );
                emit(
                    code,
                    encode::stp64_pre(
                        GprOrXzr::Gpr(Gpr::X2),
                        GprOrXzr::Gpr(Gpr::X3),
                        GprOrSp::Sp,
                        neg16,
                    ),
                );
                emit(
                    code,
                    encode::stp64_pre(
                        GprOrXzr::Gpr(Gpr::X4),
                        GprOrXzr::Gpr(Gpr::X5),
                        GprOrSp::Sp,
                        neg16,
                    ),
                );
                load_saved_i128_half_aarch64(code, func, ra, rhs_val, false, Gpr::X0, 48);
                load_saved_i128_half_aarch64(code, func, ra, rhs_val, true, Gpr::X1, 48);

                let loop_top = code.len();
                let x0 = GprOrXzr::Gpr(Gpr::X0);
                let x1 = GprOrXzr::Gpr(Gpr::X1);
                let x2 = GprOrXzr::Gpr(Gpr::X2);
                let x3 = GprOrXzr::Gpr(Gpr::X3);
                let x4 = GprOrXzr::Gpr(Gpr::X4);
                let x5 = GprOrXzr::Gpr(Gpr::X5);
                let x17 = GprOrXzr::Gpr(Gpr::X17);
                let p = GprOrSp::Gpr(Gpr::X16);
                emit(code, encode::ldaxp64(x2, x3, p));
                match rmw_op {
                    x if x == ir::AtomicRmwOp::Xchg as u8 => {
                        emit(code, encode::mov64_rr(Gpr::X4, Gpr::X0));
                        emit(code, encode::mov64_rr(Gpr::X5, Gpr::X1));
                    }
                    x if x == ir::AtomicRmwOp::Add as u8 => {
                        emit(code, encode::adds64_shifted(x4, x2, x0, Shift::NONE));
                        emit(code, encode::adcs64(x5, x3, x1));
                    }
                    x if x == ir::AtomicRmwOp::Sub as u8 => {
                        emit(code, encode::subs64_shifted(x4, x2, x0, Shift::NONE));
                        emit(code, encode::sbcs64(x5, x3, x1));
                    }
                    x if x == ir::AtomicRmwOp::And as u8 => {
                        emit(code, encode::and64_shifted(x4, x2, x0, Shift::NONE));
                        emit(code, encode::and64_shifted(x5, x3, x1, Shift::NONE));
                    }
                    x if x == ir::AtomicRmwOp::Or as u8 => {
                        emit(code, encode::orr64_shifted(x4, x2, x0, Shift::NONE));
                        emit(code, encode::orr64_shifted(x5, x3, x1, Shift::NONE));
                    }
                    x if x == ir::AtomicRmwOp::Xor as u8 => {
                        emit(code, encode::eor64_shifted(x4, x2, x0, Shift::NONE));
                        emit(code, encode::eor64_shifted(x5, x3, x1, Shift::NONE));
                    }
                    x if x == ir::AtomicRmwOp::Nand as u8 => {
                        emit(code, encode::and64_shifted(x4, x2, x0, Shift::NONE));
                        emit(code, encode::mvn64(x4, x4));
                        emit(code, encode::and64_shifted(x5, x3, x1, Shift::NONE));
                        emit(code, encode::mvn64(x5, x5));
                    }
                    x if x == ir::AtomicRmwOp::MaxS as u8 || x == ir::AtomicRmwOp::MaxU as u8 => {
                        let cc = if x == ir::AtomicRmwOp::MaxS as u8 {
                            CondCode::LT
                        } else {
                            CondCode::CC
                        };
                        emit(code, encode::subs64_shifted(GprOrXzr::Xzr, x2, x0, Shift::NONE));
                        emit(code, encode::sbcs64(GprOrXzr::Xzr, x3, x1));
                        emit(code, encode::csel64(x4, x0, x2, cc));
                        emit(code, encode::csel64(x5, x1, x3, cc));
                    }
                    x if x == ir::AtomicRmwOp::MinS as u8 || x == ir::AtomicRmwOp::MinU as u8 => {
                        let cc = if x == ir::AtomicRmwOp::MinS as u8 {
                            CondCode::LT
                        } else {
                            CondCode::CC
                        };
                        emit(code, encode::subs64_shifted(GprOrXzr::Xzr, x0, x2, Shift::NONE));
                        emit(code, encode::sbcs64(GprOrXzr::Xzr, x1, x3));
                        emit(code, encode::csel64(x4, x0, x2, cc));
                        emit(code, encode::csel64(x5, x1, x3, cc));
                    }
                    _ => {
                        emit(code, encode::mov64_rr(Gpr::X4, Gpr::X0));
                        emit(code, encode::mov64_rr(Gpr::X5, Gpr::X1));
                    }
                }
                emit(code, encode::stlxp64(x17, x4, x5, p));
                let back_words = ((loop_top as isize) - (code.len() as isize)) as i32 / 4;
                emit(code, encode::cbnz64_rel19(x17, back_words));
                emit(code, encode::mov64_rr(Gpr::X16, Gpr::X2));
                emit(code, encode::mov64_rr(Gpr::X17, Gpr::X3));
                emit(
                    code,
                    encode::ldp64_post(
                        GprOrXzr::Gpr(Gpr::X4),
                        GprOrXzr::Gpr(Gpr::X5),
                        GprOrSp::Sp,
                        pos16,
                    ),
                );
                emit(
                    code,
                    encode::ldp64_post(
                        GprOrXzr::Gpr(Gpr::X2),
                        GprOrXzr::Gpr(Gpr::X3),
                        GprOrSp::Sp,
                        pos16,
                    ),
                );
                emit(
                    code,
                    encode::ldp64_post(
                        GprOrXzr::Gpr(Gpr::X0),
                        GprOrXzr::Gpr(Gpr::X1),
                        GprOrSp::Sp,
                        pos16,
                    ),
                );
                commit_i128_pair(code, ra, inst_val, Gpr::X16, Gpr::X17);
                return;
            }
            let rhs_reg = load_val_gpr(code, func, ra, ir::Value(node.args[1]), Gpr::X17);
            if rhs_reg != Gpr::X17 {
                emit(code, encode::mov64_rr(Gpr::X17, rhs_reg));
            }

            if target.has_feature(ir::AArch64Features::LSE)
                && rmw_op != ir::AtomicRmwOp::Nand as u8
            {
                // ARMv8.1 LSE single-instruction hardware atomic RMW (`LD<op>AL` / `SWPAL`):
                let size: u8 = match node.ty {
                    ir::Type::I1 | ir::Type::I8 => 0,
                    ir::Type::I16 => 1,
                    ir::Type::I32 => 2,
                    _ => 3,
                };
                let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
                let lse_opc: u8 = if rmw_op == ir::AtomicRmwOp::Add as u8 {
                    0 // LDADDAL
                } else if rmw_op == ir::AtomicRmwOp::Sub as u8 {
                    emit(
                        code,
                        encode::sub64_shifted(
                            GprOrXzr::Gpr(Gpr::X17),
                            GprOrXzr::Xzr,
                            GprOrXzr::Gpr(Gpr::X17),
                            Shift::NONE,
                        ),
                    );
                    0 // LDADDAL(-rhs)
                } else if rmw_op == ir::AtomicRmwOp::And as u8 {
                    emit(
                        code,
                        encode::mvn64(GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X17)),
                    );
                    1 // LDCLRAL(~rhs)
                } else if rmw_op == ir::AtomicRmwOp::Xor as u8 {
                    2 // LDEORAL
                } else if rmw_op == ir::AtomicRmwOp::Or as u8 {
                    3 // LDSETAL
                } else if rmw_op == ir::AtomicRmwOp::MaxS as u8 {
                    4 // LDSMAXAL
                } else if rmw_op == ir::AtomicRmwOp::MinS as u8 {
                    5 // LDSMINAL
                } else if rmw_op == ir::AtomicRmwOp::MaxU as u8 {
                    6 // LDUMAXAL
                } else if rmw_op == ir::AtomicRmwOp::MinU as u8 {
                    7 // LDUMINAL
                } else {
                    8 // SWPAL (Xchg)
                };
                emit(
                    code,
                    encode::lse_ldop_al(
                        size,
                        lse_opc,
                        GprOrXzr::Gpr(Gpr::X17),
                        GprOrXzr::Gpr(dst_reg),
                        GprOrSp::Gpr(Gpr::X16),
                    ),
                );
                commit_dst_gpr(code, ra, inst_val, dst_reg);
                return;
            }

            let neg16 = PairOffset7::try_new_64(-16).unwrap();
            let pos16 = PairOffset7::try_new_64(16).unwrap();
            emit(code, encode::stp64_pre(GprOrXzr::Gpr(Gpr::X0), GprOrXzr::Gpr(Gpr::X1), GprOrSp::Sp, neg16));
            emit(code, encode::stp64_pre(GprOrXzr::Gpr(Gpr::X2), GprOrXzr::Gpr(Gpr::X3), GprOrSp::Sp, neg16));
            emit(code, encode::mov64_rr(Gpr::X0, Gpr::X17));

            // `X16 = ptr, X0 = rhs, X1 = old_val, X2 = new_val, X3 = status`
            let loop_top = code.len();
            let x0 = GprOrXzr::Gpr(Gpr::X0);
            let x1 = GprOrXzr::Gpr(Gpr::X1);
            let x2 = GprOrXzr::Gpr(Gpr::X2);
            let x3 = GprOrXzr::Gpr(Gpr::X3);
            let p = GprOrSp::Gpr(Gpr::X16);
            match node.ty {
                ir::Type::I1 | ir::Type::I8 => emit(code, encode::ldaxrb(x1, p)),
                ir::Type::I16               => emit(code, encode::ldaxrh(x1, p)),
                ir::Type::I32               => emit(code, encode::ldaxr32(x1, p)),
                _                           => emit(code, encode::ldaxr64(x1, p)),
            }
            match rmw_op {
                x if x == ir::AtomicRmwOp::Xchg as u8 => {
                    emit(code, encode::mov64_rr(Gpr::X2, Gpr::X0));
                }
                x if x == ir::AtomicRmwOp::Add as u8 => {
                    emit(code, encode::add64_shifted(x2, x1, x0, Shift::NONE));
                }
                x if x == ir::AtomicRmwOp::Sub as u8 => {
                    emit(code, encode::sub64_shifted(x2, x1, x0, Shift::NONE));
                }
                x if x == ir::AtomicRmwOp::And as u8 => {
                    emit(code, encode::and64_shifted(x2, x1, x0, Shift::NONE));
                }
                x if x == ir::AtomicRmwOp::Or as u8 => {
                    emit(code, encode::orr64_shifted(x2, x1, x0, Shift::NONE));
                }
                x if x == ir::AtomicRmwOp::Xor as u8 => {
                    emit(code, encode::eor64_shifted(x2, x1, x0, Shift::NONE));
                }
                x if x == ir::AtomicRmwOp::Nand as u8 => {
                    emit(code, encode::and64_shifted(x2, x1, x0, Shift::NONE));
                    emit(code, encode::mvn64(x2, x2));
                }
                x if x == ir::AtomicRmwOp::MaxS as u8
                    || x == ir::AtomicRmwOp::MinS as u8
                    || x == ir::AtomicRmwOp::MaxU as u8
                    || x == ir::AtomicRmwOp::MinU as u8 =>
                {
                    let is_signed = x == ir::AtomicRmwOp::MaxS as u8
                        || x == ir::AtomicRmwOp::MinS as u8;
                    let (lhs_c, rhs_c) = match (node.ty, is_signed) {
                        (ir::Type::I8, true) => {
                            emit(code, encode::sxtb64(x2, x1));
                            emit(code, encode::sxtb64(x3, x0));
                            (x2, x3)
                        }
                        (ir::Type::I16, true) => {
                            emit(code, encode::sxth64(x2, x1));
                            emit(code, encode::sxth64(x3, x0));
                            (x2, x3)
                        }
                        (ir::Type::I32, true) => {
                            emit(code, encode::sxtw64(x2, x1));
                            emit(code, encode::sxtw64(x3, x0));
                            (x2, x3)
                        }
                        (ir::Type::I8, false) => {
                            emit(code, encode::uxtb(x3, x0));
                            (x1, x3)
                        }
                        (ir::Type::I16, false) => {
                            emit(code, encode::uxth(x3, x0));
                            (x1, x3)
                        }
                        (ir::Type::I32, false) => {
                            emit(code, encode::mov32_rr(Gpr::X3, Gpr::X0));
                            (x1, x3)
                        }
                        _ => (x1, x0),
                    };
                    emit(code, encode::cmp64_shifted(lhs_c, rhs_c, Shift::NONE));
                    let cc = match x {
                        y if y == ir::AtomicRmwOp::MaxS as u8 => CondCode::GT,
                        y if y == ir::AtomicRmwOp::MinS as u8 => CondCode::LT,
                        y if y == ir::AtomicRmwOp::MaxU as u8 => CondCode::HI,
                        _                                     => CondCode::LO,
                    };
                    emit(code, encode::csel64(x2, lhs_c, rhs_c, cc));
                }
                _ => {
                    emit(code, encode::mov64_rr(Gpr::X2, Gpr::X0));
                }
            }
            match node.ty {
                ir::Type::I1 | ir::Type::I8 => emit(code, encode::stlxrb(x3, x2, p)),
                ir::Type::I16               => emit(code, encode::stlxrh(x3, x2, p)),
                ir::Type::I32               => emit(code, encode::stlxr32(x3, x2, p)),
                _                           => emit(code, encode::stlxr64(x3, x2, p)),
            }
            let back_words = ((loop_top as isize) - (code.len() as isize)) as i32 / 4;
            emit(code, encode::cbnz64_rel19(x3, back_words));
            emit(code, encode::mov64_rr(Gpr::X16, Gpr::X1));
            emit(code, encode::ldp64_post(GprOrXzr::Gpr(Gpr::X2), GprOrXzr::Gpr(Gpr::X3), GprOrSp::Sp, pos16));
            emit(code, encode::ldp64_post(GprOrXzr::Gpr(Gpr::X0), GprOrXzr::Gpr(Gpr::X1), GprOrSp::Sp, pos16));

            let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
            if dst_reg != Gpr::X16 {
                emit(code, encode::mov64_rr(dst_reg, Gpr::X16));
            }
            commit_dst_gpr(code, ra, inst_val, dst_reg);
        }


        _ => unreachable!(),
    }
}

fn load_saved_i128_half_aarch64(
    code: &mut Vec<u8>,
    func: &ir::Function,
    ra: &RegAllocResult,
    val: ir::Value,
    is_hi: bool,
    dst: Gpr,
    sp_shift: i32,
) {
    if let Some((lo, hi)) = i128_reg_pair(ra, val) {
        let src = if is_hi { hi } else { lo };
        match src {
            Gpr::X0 => emit_aarch64_load(code, dst, GprOrSp::Sp, sp_shift - 16, ir::Type::I64, None),
            Gpr::X1 => emit_aarch64_load(code, dst, GprOrSp::Sp, sp_shift - 8, ir::Type::I64, None),
            Gpr::X2 => emit_aarch64_load(code, dst, GprOrSp::Sp, sp_shift - 32, ir::Type::I64, None),
            Gpr::X3 => emit_aarch64_load(code, dst, GprOrSp::Sp, sp_shift - 24, ir::Type::I64, None),
            Gpr::X4 if sp_shift >= 48 => {
                emit_aarch64_load(code, dst, GprOrSp::Sp, sp_shift - 48, ir::Type::I64, None)
            }
            Gpr::X5 if sp_shift >= 48 => {
                emit_aarch64_load(code, dst, GprOrSp::Sp, sp_shift - 40, ir::Type::I64, None)
            }
            other => {
                if other != dst {
                    emit(code, encode::mov64_rr(dst, other));
                }
            }
        }
        return;
    }
    let r = load_i128_half_shifted(code, func, ra, val, is_hi, dst, sp_shift);
    if r != dst {
        emit(code, encode::mov64_rr(dst, r));
    }
}

