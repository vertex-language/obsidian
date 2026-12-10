//! Scalar IEEE-754 floating-point (`f32`/`f64`) and portable 128-bit SIMD (`v128`) lowering.

use super::*;

pub(super) fn lower_fp_simd(ctx: LowerCtx<'_>, inst_val: ir::Value, node: ir::InstNode) {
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
        ir::Opcode::FAdd
        | ir::Opcode::FSub
        | ir::Opcode::FMul
        | ir::Opcode::FDiv
        | ir::Opcode::FMin
        | ir::Opcode::FMax => {
            let lhs = load_val_vec(
                code,
                func,
                ra,
                ir::Value(node.args[0]),
                VecReg::V16,
                Gpr::X16,
            );
            let rhs = load_val_vec(
                code,
                func,
                ra,
                ir::Value(node.args[1]),
                VecReg::V17,
                Gpr::X17,
            );
            let dst = dst_vec(ra, inst_val, VecReg::V16);
            if node.ty == ir::Type::F32 {
                match node.op {
                    ir::Opcode::FAdd => emit(code, encode::fadd_f32(dst, lhs, rhs)),
                    ir::Opcode::FSub => emit(code, encode::fsub_f32(dst, lhs, rhs)),
                    ir::Opcode::FMul => emit(code, encode::fmul_f32(dst, lhs, rhs)),
                    ir::Opcode::FDiv => emit(code, encode::fdiv_f32(dst, lhs, rhs)),
                    ir::Opcode::FMin => emit(code, encode::fmin_f32(dst, lhs, rhs)),
                    _                => emit(code, encode::fmax_f32(dst, lhs, rhs)),
                }
            } else {
                match node.op {
                    ir::Opcode::FAdd => emit(code, encode::fadd_f64(dst, lhs, rhs)),
                    ir::Opcode::FSub => emit(code, encode::fsub_f64(dst, lhs, rhs)),
                    ir::Opcode::FMul => emit(code, encode::fmul_f64(dst, lhs, rhs)),
                    ir::Opcode::FDiv => emit(code, encode::fdiv_f64(dst, lhs, rhs)),
                    ir::Opcode::FMin => emit(code, encode::fmin_f64(dst, lhs, rhs)),
                    _                => emit(code, encode::fmax_f64(dst, lhs, rhs)),
                }
            }
            commit_dst_vec(code, func, ra, inst_val, dst);
        }

        ir::Opcode::FSqrt => {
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
                emit(code, encode::fsqrt_f32(dst, src));
            } else {
                emit(code, encode::fsqrt_f64(dst, src));
            }
            commit_dst_vec(code, func, ra, inst_val, dst);
        }

        ir::Opcode::FFloor | ir::Opcode::FCeil | ir::Opcode::FTrunc | ir::Opcode::FNearest => {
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
                match node.op {
                    ir::Opcode::FFloor   => emit(code, encode::frintm_f32(dst, src)),
                    ir::Opcode::FCeil    => emit(code, encode::frintp_f32(dst, src)),
                    ir::Opcode::FTrunc   => emit(code, encode::frintz_f32(dst, src)),
                    _                    => emit(code, encode::frintn_f32(dst, src)),
                }
            } else {
                match node.op {
                    ir::Opcode::FFloor   => emit(code, encode::frintm_f64(dst, src)),
                    ir::Opcode::FCeil    => emit(code, encode::frintp_f64(dst, src)),
                    ir::Opcode::FTrunc   => emit(code, encode::frintz_f64(dst, src)),
                    _                    => emit(code, encode::frintn_f64(dst, src)),
                }
            }
            commit_dst_vec(code, func, ra, inst_val, dst);
        }

        ir::Opcode::FloatPromote => {
            let src = load_val_vec(
                code,
                func,
                ra,
                ir::Value(node.args[0]),
                VecReg::V16,
                Gpr::X16,
            );
            let dst = dst_vec(ra, inst_val, VecReg::V16);
            emit(code, encode::fcvt_f64_f32(dst, src));
            commit_dst_vec(code, func, ra, inst_val, dst);
        }

        ir::Opcode::FloatDemote => {
            let src = load_val_vec(
                code,
                func,
                ra,
                ir::Value(node.args[0]),
                VecReg::V16,
                Gpr::X16,
            );
            let dst = dst_vec(ra, inst_val, VecReg::V16);
            emit(code, encode::fcvt_f32_f64(dst, src));
            commit_dst_vec(code, func, ra, inst_val, dst);
        }

        ir::Opcode::FloatFromIntS => {
            let src_val = ir::Value(node.args[0]);
            let src_ty = func.value_type(src_val);
            let src = load_val_gpr(code, func, ra, src_val, Gpr::X16);
            let gpr = match src_ty {
                ir::Type::I8 => {
                    emit(code, encode::sxtb64(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(src)));
                    GprOrXzr::Gpr(Gpr::X16)
                }
                ir::Type::I16 => {
                    emit(code, encode::sxth64(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(src)));
                    GprOrXzr::Gpr(Gpr::X16)
                }
                _ => GprOrXzr::Gpr(src),
            };
            let dst = dst_vec(ra, inst_val, VecReg::V16);
            match (node.ty, src_ty) {
                (ir::Type::F32, ir::Type::I64) => emit(code, encode::scvtf_f32_x64(dst, gpr)),
                (ir::Type::F32, _)             => emit(code, encode::scvtf_f32_w32(dst, gpr)),
                (_, ir::Type::I64)             => emit(code, encode::scvtf_f64_x64(dst, gpr)),
                (_, _)                         => emit(code, encode::scvtf_f64_w32(dst, gpr)),
            }
            commit_dst_vec(code, func, ra, inst_val, dst);
        }

        ir::Opcode::FloatFromIntU => {
            let src_val = ir::Value(node.args[0]);
            let src_ty = func.value_type(src_val);
            let src = load_val_gpr(code, func, ra, src_val, Gpr::X16);
            let gpr = match src_ty {
                ir::Type::I1 | ir::Type::I8 => {
                    emit(code, encode::uxtb(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(src)));
                    GprOrXzr::Gpr(Gpr::X16)
                }
                ir::Type::I16 => {
                    emit(code, encode::uxth(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(src)));
                    GprOrXzr::Gpr(Gpr::X16)
                }
                _ => GprOrXzr::Gpr(src),
            };
            let dst = dst_vec(ra, inst_val, VecReg::V16);
            match (node.ty, src_ty) {
                (ir::Type::F32, ir::Type::I64) => emit(code, encode::ucvtf_f32_x64(dst, gpr)),
                (ir::Type::F32, _)             => emit(code, encode::ucvtf_f32_w32(dst, gpr)),
                (_, ir::Type::I64)             => emit(code, encode::ucvtf_f64_x64(dst, gpr)),
                (_, _)                         => emit(code, encode::ucvtf_f64_w32(dst, gpr)),
            }
            commit_dst_vec(code, func, ra, inst_val, dst);
        }

        ir::Opcode::FromFloatTruncS | ir::Opcode::FromFloatSatS => {
            let src_val = ir::Value(node.args[0]);
            let src_ty = func.value_type(src_val);
            let src = load_val_vec(code, func, ra, src_val, VecReg::V16, Gpr::X16);
            let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
            let dst = GprOrXzr::Gpr(dst_reg);
            match (src_ty, node.ty) {
                (ir::Type::F32, ir::Type::I64) => emit(code, encode::fcvtzs_x64_f32(dst, src)),
                (ir::Type::F32, _)             => emit(code, encode::fcvtzs_w32_f32(dst, src)),
                (_, ir::Type::I64)             => emit(code, encode::fcvtzs_x64_f64(dst, src)),
                (_, _)                         => emit(code, encode::fcvtzs_w32_f64(dst, src)),
            }
            commit_dst_gpr(code, ra, inst_val, dst_reg);
        }

        ir::Opcode::FromFloatTruncU | ir::Opcode::FromFloatSatU => {
            let src_val = ir::Value(node.args[0]);
            let src_ty = func.value_type(src_val);
            let src = load_val_vec(code, func, ra, src_val, VecReg::V16, Gpr::X16);
            let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
            let dst = GprOrXzr::Gpr(dst_reg);
            match (src_ty, node.ty) {
                (ir::Type::F32, ir::Type::I64) => emit(code, encode::fcvtzu_x64_f32(dst, src)),
                (ir::Type::F32, _)             => emit(code, encode::fcvtzu_w32_f32(dst, src)),
                (_, ir::Type::I64)             => emit(code, encode::fcvtzu_x64_f64(dst, src)),
                (_, _)                         => emit(code, encode::fcvtzu_w32_f64(dst, src)),
            }
            commit_dst_gpr(code, ra, inst_val, dst_reg);
        }

        ir::Opcode::FCmp => {
            let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
            let cc = emit_fcmp_flags(code, func, ra, &node);
            emit(code, encode::cset64(GprOrXzr::Gpr(dst_reg), cc));
            commit_dst_gpr(code, ra, inst_val, dst_reg);
        }

        ir::Opcode::FFma => {
            let va = load_val_vec(code, func, ra, ir::Value(node.args[0]), VecReg::V16, Gpr::X16);
            let vb = load_val_vec(code, func, ra, ir::Value(node.args[1]), VecReg::V17, Gpr::X17);
            let vc_val = ir::Value(node.aux16 as u16 as u32);
            let vc = if let Some(r) = ra.loc(vc_val).as_aarch64_vec() {
                r
            } else {
                // Load third operand via GPR scratch into V18? Avoid touching V18 (might be allocated!):
                // Spill V16 if needed or load into dst if dst doesn't alias va/vb!
                let dst_c = dst_vec(ra, inst_val, VecReg::V16);
                if dst_c != va && dst_c != vb {
                    load_val_vec(code, func, ra, vc_val, dst_c, Gpr::X16)
                } else {
                    // Push va/vb if both scratch, load vc into dst_c:
                    let neg16 = PairOffset7::try_new_64(-16).unwrap();
                    let pos16 = PairOffset7::try_new_64(16).unwrap();
                    emit(code, encode::fmov_x64_f64(GprOrXzr::Gpr(Gpr::X16), va));
                    emit(code, encode::stp64_pre(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Xzr, GprOrSp::Sp, neg16));
                    if let Some(sp_off) = ra.spill_sp_offset(vc_val) {
                        emit_aarch64_fp_load(code, VecReg::V16, GprOrSp::Sp, sp_off + 16, node.ty);
                    } else {
                        let bits = func.const_bits(vc_val).unwrap_or(0);
                        emit_materialize_const(code, Gpr::X16, bits);
                        if node.ty == ir::Type::F32 {
                            emit(code, encode::fmov_f32_w32(VecReg::V16, GprOrXzr::Gpr(Gpr::X16)));
                        } else {
                            emit(code, encode::fmov_f64_x64(VecReg::V16, GprOrXzr::Gpr(Gpr::X16)));
                        }
                    }
                    emit(code, encode::ldp64_post(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Xzr, GprOrSp::Sp, pos16));
                    if node.ty == ir::Type::F32 {
                        emit(code, encode::fmov_f32_w32(dst_c, GprOrXzr::Gpr(Gpr::X16)));
                        emit(code, encode::fmadd_f32(dst_c, dst_c, vb, VecReg::V16));
                    } else {
                        emit(code, encode::fmov_f64_x64(dst_c, GprOrXzr::Gpr(Gpr::X16)));
                        emit(code, encode::fmadd_f64(dst_c, dst_c, vb, VecReg::V16));
                    }
                    commit_dst_vec(code, func, ra, inst_val, dst_c);
                    return;
                }
            };
            let dst = dst_vec(ra, inst_val, VecReg::V16);
            if node.ty == ir::Type::F32 {
                emit(code, encode::fmadd_f32(dst, va, vb, vc));
            } else {
                emit(code, encode::fmadd_f64(dst, va, vb, vc));
            }
            commit_dst_vec(code, func, ra, inst_val, dst);
        }

        ir::Opcode::FCopysign => {
            let mag = load_val_vec(code, func, ra, ir::Value(node.args[0]), VecReg::V16, Gpr::X16);
            let sign = load_val_vec(code, func, ra, ir::Value(node.args[1]), VecReg::V17, Gpr::X17);
            let dst = dst_vec(ra, inst_val, VecReg::V16);
            if node.ty == ir::Type::F32 {
                emit(code, encode::fmov_w32_f32(GprOrXzr::Gpr(Gpr::X16), mag));
                emit(code, encode::fmov_w32_f32(GprOrXzr::Gpr(Gpr::X17), sign));
                let mag_mask = LogicalImm::try_encode64(0x7FFF_FFFFu64).unwrap();
                let sgn_mask = LogicalImm::try_encode64(0x8000_0000u64).unwrap();
                emit(code, encode::and64_imm(GprOrSp::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), mag_mask));
                emit(code, encode::and64_imm(GprOrSp::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X17), sgn_mask));
                emit(code, encode::orr64_shifted(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17), Shift::NONE));
                emit(code, encode::fmov_f32_w32(dst, GprOrXzr::Gpr(Gpr::X16)));
            } else {
                emit(code, encode::fmov_x64_f64(GprOrXzr::Gpr(Gpr::X16), mag));
                emit(code, encode::fmov_x64_f64(GprOrXzr::Gpr(Gpr::X17), sign));
                let mag_mask = LogicalImm::try_encode64(0x7FFF_FFFF_FFFF_FFFFu64).unwrap();
                let sgn_mask = LogicalImm::try_encode64(0x8000_0000_0000_0000u64).unwrap();
                emit(code, encode::and64_imm(GprOrSp::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), mag_mask));
                emit(code, encode::and64_imm(GprOrSp::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X17), sgn_mask));
                emit(code, encode::orr64_shifted(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17), Shift::NONE));
                emit(code, encode::fmov_f64_x64(dst, GprOrXzr::Gpr(Gpr::X16)));
            }
            commit_dst_vec(code, func, ra, inst_val, dst);
        }

        // =============================================================
        // Portable 128-Bit NEON SIMD (`v128`)
        // =============================================================
        ir::Opcode::V128Splat => {
            let lane = ir::SimdLane::from_raw(node.subop).unwrap_or(ir::SimdLane::I32x4);
            let dst = dst_vec(ra, inst_val, VecReg::V16);
            match lane {
                ir::SimdLane::F32x4 => {
                    let s = load_val_vec(code, func, ra, ir::Value(node.args[0]), VecReg::V16, Gpr::X16);
                    emit(code, encode::dup_4s_elem0(dst, s));
                }
                ir::SimdLane::F64x2 => {
                    let s = load_val_vec(code, func, ra, ir::Value(node.args[0]), VecReg::V16, Gpr::X16);
                    emit(code, encode::dup_2d_elem0(dst, s));
                }
                ir::SimdLane::I8x16 => {
                    let r = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::X16);
                    emit(code, encode::dup_16b_gpr(dst, GprOrXzr::Gpr(r)));
                }
                ir::SimdLane::I16x8 => {
                    let r = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::X16);
                    emit(code, encode::dup_8h_gpr(dst, GprOrXzr::Gpr(r)));
                }
                ir::SimdLane::I32x4 => {
                    let r = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::X16);
                    emit(code, encode::dup_4s_gpr(dst, GprOrXzr::Gpr(r)));
                }
                ir::SimdLane::I64x2 => {
                    let r = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::X16);
                    emit(code, encode::dup_2d_gpr(dst, GprOrXzr::Gpr(r)));
                }
                _ => unreachable!("GPU-only vector lane on AArch64"),
            }
            commit_dst_vec(code, func, ra, inst_val, dst);
        }

        ir::Opcode::V128ExtractLane => {
            let lane = ir::SimdLane::from_raw(node.subop).unwrap_or(ir::SimdLane::I32x4);
            let lane_idx = node.aux16 as u8;
            let src = load_val_vec(code, func, ra, ir::Value(node.args[0]), VecReg::V16, Gpr::X16);
            match lane {
                ir::SimdLane::F32x4 => {
                    let dst = dst_vec(ra, inst_val, VecReg::V16);
                    emit(code, encode::dup_s_elem(dst, src, lane_idx));
                    commit_dst_vec(code, func, ra, inst_val, dst);
                }
                ir::SimdLane::F64x2 => {
                    let dst = dst_vec(ra, inst_val, VecReg::V16);
                    emit(code, encode::dup_d_elem(dst, src, lane_idx));
                    commit_dst_vec(code, func, ra, inst_val, dst);
                }
                _ => {
                    let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
                    match lane {
                        ir::SimdLane::I8x16 => emit(code, encode::umov_b(GprOrXzr::Gpr(dst_reg), src, lane_idx)),
                        ir::SimdLane::I16x8 => emit(code, encode::umov_h(GprOrXzr::Gpr(dst_reg), src, lane_idx)),
                        ir::SimdLane::I32x4 => emit(code, encode::umov_w(GprOrXzr::Gpr(dst_reg), src, lane_idx)),
                        _ => emit(code, encode::umov_x(GprOrXzr::Gpr(dst_reg), src, lane_idx)),
                    }
                    commit_dst_gpr(code, ra, inst_val, dst_reg);
                }
            }
        }

        ir::Opcode::V128ReplaceLane => {
            let lane = ir::SimdLane::from_raw(node.subop).unwrap_or(ir::SimdLane::I32x4);
            let lane_idx = node.aux16 as u8;
            let src_vec = load_val_vec(code, func, ra, ir::Value(node.args[0]), VecReg::V16, Gpr::X16);
            let dst = dst_vec(ra, inst_val, VecReg::V16);
            match lane {
                ir::SimdLane::F32x4 | ir::SimdLane::F64x2 => {
                    let elem = load_val_vec(code, func, ra, ir::Value(node.args[1]), VecReg::V17, Gpr::X17);
                    // If dst aliases elem, copy elem to V17 first!
                    let eff_elem = if dst == elem {
                        emit(code, encode::mov_v16b(VecReg::V17, elem));
                        VecReg::V17
                    } else {
                        elem
                    };
                    if dst != src_vec {
                        emit(code, encode::mov_v16b(dst, src_vec));
                    }
                    if lane == ir::SimdLane::F32x4 {
                        emit(code, encode::ins_s_elem0(dst, lane_idx, eff_elem));
                    } else {
                        emit(code, encode::ins_d_elem0(dst, lane_idx, eff_elem));
                    }
                }
                _ => {
                    let elem_r = load_val_gpr(code, func, ra, ir::Value(node.args[1]), Gpr::X17);
                    if dst != src_vec {
                        emit(code, encode::mov_v16b(dst, src_vec));
                    }
                    match lane {
                        ir::SimdLane::I8x16 => emit(code, encode::ins_b_gpr(dst, lane_idx, GprOrXzr::Gpr(elem_r))),
                        ir::SimdLane::I16x8 => emit(code, encode::ins_h_gpr(dst, lane_idx, GprOrXzr::Gpr(elem_r))),
                        ir::SimdLane::I32x4 => emit(code, encode::ins_w_gpr(dst, lane_idx, GprOrXzr::Gpr(elem_r))),
                        _ => emit(code, encode::ins_x_gpr(dst, lane_idx, GprOrXzr::Gpr(elem_r))),
                    }
                }
            }
            commit_dst_vec(code, func, ra, inst_val, dst);
        }

        ir::Opcode::V128Add | ir::Opcode::V128Sub | ir::Opcode::V128Mul => {
            let lane = ir::SimdLane::from_raw(node.subop).unwrap_or(ir::SimdLane::I32x4);
            let lhs = load_val_vec(code, func, ra, ir::Value(node.args[0]), VecReg::V16, Gpr::X16);
            let rhs = load_val_vec(code, func, ra, ir::Value(node.args[1]), VecReg::V17, Gpr::X17);
            let dst = dst_vec(ra, inst_val, VecReg::V16);
            match (node.op, lane) {
                (ir::Opcode::V128Add, ir::SimdLane::I8x16) => emit(code, encode::add_16b(dst, lhs, rhs)),
                (ir::Opcode::V128Add, ir::SimdLane::I16x8) => emit(code, encode::add_8h(dst, lhs, rhs)),
                (ir::Opcode::V128Add, ir::SimdLane::I32x4) => emit(code, encode::add_4s(dst, lhs, rhs)),
                (ir::Opcode::V128Add, ir::SimdLane::I64x2) => emit(code, encode::add_2d(dst, lhs, rhs)),
                (ir::Opcode::V128Add, ir::SimdLane::F32x4) => emit(code, encode::fadd_4s(dst, lhs, rhs)),
                (ir::Opcode::V128Add, ir::SimdLane::F64x2) => emit(code, encode::fadd_2d(dst, lhs, rhs)),
                (ir::Opcode::V128Sub, ir::SimdLane::I8x16) => emit(code, encode::sub_16b(dst, lhs, rhs)),
                (ir::Opcode::V128Sub, ir::SimdLane::I16x8) => emit(code, encode::sub_8h(dst, lhs, rhs)),
                (ir::Opcode::V128Sub, ir::SimdLane::I32x4) => emit(code, encode::sub_4s(dst, lhs, rhs)),
                (ir::Opcode::V128Sub, ir::SimdLane::I64x2) => emit(code, encode::sub_2d(dst, lhs, rhs)),
                (ir::Opcode::V128Sub, ir::SimdLane::F32x4) => emit(code, encode::fsub_4s(dst, lhs, rhs)),
                (ir::Opcode::V128Sub, ir::SimdLane::F64x2) => emit(code, encode::fsub_2d(dst, lhs, rhs)),
                (ir::Opcode::V128Mul, ir::SimdLane::I8x16) => emit(code, encode::mul_16b(dst, lhs, rhs)),
                (ir::Opcode::V128Mul, ir::SimdLane::I16x8) => emit(code, encode::mul_8h(dst, lhs, rhs)),
                (ir::Opcode::V128Mul, ir::SimdLane::I32x4) => emit(code, encode::mul_4s(dst, lhs, rhs)),
                (ir::Opcode::V128Mul, ir::SimdLane::I64x2) => {
                    // AArch64 NEON has no 64-bit vector multiply; compute lane 0 & lane 1 in GPRs:
                    emit(code, encode::umov_x(GprOrXzr::Gpr(Gpr::X16), lhs, 0));
                    emit(code, encode::umov_x(GprOrXzr::Gpr(Gpr::X17), rhs, 0));
                    emit(code, encode::mul64(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17)));
                    let lane1_lhs = if dst == lhs { VecReg::V16 } else { lhs };
                    let lane1_rhs = if dst == rhs { VecReg::V17 } else { rhs };
                    if dst == lhs && lhs != VecReg::V16 {
                        emit(code, encode::mov_v16b(VecReg::V16, lhs));
                    }
                    if dst == rhs && rhs != VecReg::V17 {
                        emit(code, encode::mov_v16b(VecReg::V17, rhs));
                    }
                    emit(code, encode::ins_x_gpr(dst, 0, GprOrXzr::Gpr(Gpr::X16)));
                    emit(code, encode::umov_x(GprOrXzr::Gpr(Gpr::X16), lane1_lhs, 1));
                    emit(code, encode::umov_x(GprOrXzr::Gpr(Gpr::X17), lane1_rhs, 1));
                    emit(code, encode::mul64(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17)));
                    emit(code, encode::ins_x_gpr(dst, 1, GprOrXzr::Gpr(Gpr::X16)));
                }
                (ir::Opcode::V128Mul, ir::SimdLane::F32x4) => emit(code, encode::fmul_4s(dst, lhs, rhs)),
                (ir::Opcode::V128Mul, ir::SimdLane::F64x2) => emit(code, encode::fmul_2d(dst, lhs, rhs)),
                _ => {}
            }
            commit_dst_vec(code, func, ra, inst_val, dst);
        }

        ir::Opcode::V128Fma => {
            // `a * b + c`: ARM64 `FMLA Vd, Vn, Vm` computes `Vd = Vd + Vn * Vm`!
            let lane = ir::SimdLane::from_raw(node.subop).unwrap_or(ir::SimdLane::F32x4);
            let va = load_val_vec(code, func, ra, ir::Value(node.args[0]), VecReg::V16, Gpr::X16);
            let vb = load_val_vec(code, func, ra, ir::Value(node.args[1]), VecReg::V17, Gpr::X17);
            let vc_val = ir::Value(node.aux16 as u16 as u32);
            let dst = dst_vec(ra, inst_val, VecReg::V16);
            // Ensure `va` and `vb` aren't clobbered when loading `vc` into `dst`:
            let eff_a = if dst == va {
                emit(code, encode::mov_v16b(VecReg::V16, va));
                VecReg::V16
            } else {
                va
            };
            let eff_b = if dst == vb {
                emit(code, encode::mov_v16b(VecReg::V17, vb));
                VecReg::V17
            } else {
                vb
            };
            let vc = load_val_vec(code, func, ra, vc_val, dst, Gpr::X16);
            if dst != vc {
                emit(code, encode::mov_v16b(dst, vc));
            }
            if lane == ir::SimdLane::F32x4 {
                emit(code, encode::fmla_4s(dst, eff_a, eff_b));
            } else {
                emit(code, encode::fmla_2d(dst, eff_a, eff_b));
            }
            commit_dst_vec(code, func, ra, inst_val, dst);
        }

        ir::Opcode::V128Bitselect => {
            // `(a & mask) | (b & ~mask)` -> ARM64 `BSL Vd, Vn, Vm` where Vd starts as `mask`!
            let va = load_val_vec(code, func, ra, ir::Value(node.args[0]), VecReg::V16, Gpr::X16);
            let vb = load_val_vec(code, func, ra, ir::Value(node.args[1]), VecReg::V17, Gpr::X17);
            let mask_val = ir::Value(node.aux16 as u16 as u32);
            let dst = dst_vec(ra, inst_val, VecReg::V16);
            let eff_a = if dst == va {
                emit(code, encode::mov_v16b(VecReg::V16, va));
                VecReg::V16
            } else {
                va
            };
            let eff_b = if dst == vb {
                emit(code, encode::mov_v16b(VecReg::V17, vb));
                VecReg::V17
            } else {
                vb
            };
            let vm = load_val_vec(code, func, ra, mask_val, dst, Gpr::X16);
            if dst != vm {
                emit(code, encode::mov_v16b(dst, vm));
            }
            emit(code, encode::bsl_16b(dst, eff_a, eff_b));
            commit_dst_vec(code, func, ra, inst_val, dst);
        }

        ir::Opcode::V128Bitmask => {
            let lane = ir::SimdLane::from_raw(node.subop).unwrap_or(ir::SimdLane::I8x16);
            let src = load_val_vec(code, func, ra, ir::Value(node.args[0]), VecReg::V16, Gpr::X16);
            let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
            emit_materialize_const(code, Gpr::X16, 0);
            let n = lane.lane_count();
            let msb_shift: u8 = match lane {
                ir::SimdLane::I8x16 => 7,
                ir::SimdLane::I16x8 => 15,
                ir::SimdLane::I32x4 | ir::SimdLane::F32x4 => 31,
                ir::SimdLane::I64x2 | ir::SimdLane::F64x2 => 63,
                _ => unreachable!("GPU-only vector lane on aarch64"),
            };
            for i in 0..n {
                match lane {
                    ir::SimdLane::I8x16 => emit(code, encode::umov_b(GprOrXzr::Gpr(Gpr::X17), src, i)),
                    ir::SimdLane::I16x8 => emit(code, encode::umov_h(GprOrXzr::Gpr(Gpr::X17), src, i)),
                    ir::SimdLane::I32x4 | ir::SimdLane::F32x4 => {
                        emit(code, encode::umov_w(GprOrXzr::Gpr(Gpr::X17), src, i))
                    }
                    ir::SimdLane::I64x2 | ir::SimdLane::F64x2 => {
                        emit(code, encode::umov_x(GprOrXzr::Gpr(Gpr::X17), src, i))
                    }
                    _ => unreachable!("GPU-only vector lane on aarch64"),
                }
                emit(code, encode::lsr64_imm(GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X17), msb_shift));
                emit(
                    code,
                    encode::orr64_shifted(
                        GprOrXzr::Gpr(Gpr::X16),
                        GprOrXzr::Gpr(Gpr::X16),
                        GprOrXzr::Gpr(Gpr::X17),
                        Shift::lsl(i),
                    ),
                );
            }
            if dst_reg != Gpr::X16 {
                emit(code, encode::mov64_rr(dst_reg, Gpr::X16));
            }
            commit_dst_gpr(code, ra, inst_val, dst_reg);
        }

        ir::Opcode::V128ReduceAdd => {
            let lane = ir::SimdLane::from_raw(node.subop).unwrap_or(ir::SimdLane::I32x4);
            let src = load_val_vec(code, func, ra, ir::Value(node.args[0]), VecReg::V16, Gpr::X16);
            match lane {
                ir::SimdLane::F32x4 => {
                    let dst = dst_vec(ra, inst_val, VecReg::V16);
                    emit(code, encode::faddp_4s(VecReg::V16, src, src));
                    emit(code, encode::faddp_2s_scalar(dst, VecReg::V16));
                    commit_dst_vec(code, func, ra, inst_val, dst);
                }
                ir::SimdLane::F64x2 => {
                    let dst = dst_vec(ra, inst_val, VecReg::V16);
                    emit(code, encode::faddp_2d_scalar(dst, src));
                    commit_dst_vec(code, func, ra, inst_val, dst);
                }
                ir::SimdLane::I8x16 => {
                    let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
                    emit(code, encode::addv_16b(VecReg::V16, src));
                    emit(code, encode::umov_b(GprOrXzr::Gpr(dst_reg), VecReg::V16, 0));
                    commit_dst_gpr(code, ra, inst_val, dst_reg);
                }
                ir::SimdLane::I16x8 => {
                    let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
                    emit(code, encode::addv_8h(VecReg::V16, src));
                    emit(code, encode::umov_h(GprOrXzr::Gpr(dst_reg), VecReg::V16, 0));
                    commit_dst_gpr(code, ra, inst_val, dst_reg);
                }
                ir::SimdLane::I32x4 => {
                    let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
                    emit(code, encode::addv_4s(VecReg::V16, src));
                    emit(code, encode::umov_w(GprOrXzr::Gpr(dst_reg), VecReg::V16, 0));
                    commit_dst_gpr(code, ra, inst_val, dst_reg);
                }
                ir::SimdLane::I64x2 => {
                    let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
                    emit(code, encode::addp_2d_scalar(VecReg::V16, src));
                    emit(code, encode::umov_x(GprOrXzr::Gpr(dst_reg), VecReg::V16, 0));
                    commit_dst_gpr(code, ra, inst_val, dst_reg);
                }
                _ => unreachable!("GPU-only vector lane on aarch64"),
            }
        }

        ir::Opcode::V128Swizzle => {
            let table = load_val_vec(code, func, ra, ir::Value(node.args[0]), VecReg::V16, Gpr::X16);
            let indices = load_val_vec(code, func, ra, ir::Value(node.args[1]), VecReg::V17, Gpr::X17);
            let dst = dst_vec(ra, inst_val, VecReg::V16);
            emit(code, encode::tbl_16b(dst, table, indices));
            commit_dst_vec(code, func, ra, inst_val, dst);
        }

        ir::Opcode::V128Shuffle => {
            let pool_idx = node.aux16 as u16 as usize;
            let lo = func.const_pool[pool_idx];
            let hi = func.const_pool[pool_idx + 1];
            let mut mask_a = [0u8; 16];
            let mut mask_b = [0u8; 16];
            let lanes_lo = lo.to_le_bytes();
            let lanes_hi = hi.to_le_bytes();
            for k in 0..16 {
                let lane = if k < 8 { lanes_lo[k] } else { lanes_hi[k - 8] };
                if lane < 16 {
                    mask_a[k] = lane;
                    mask_b[k] = 0xFF; // out-of-range -> 0 in TBL!
                } else {
                    mask_a[k] = 0xFF;
                    mask_b[k] = lane - 16;
                }
            }
            let va = load_val_vec(code, func, ra, ir::Value(node.args[0]), VecReg::V16, Gpr::X16);
            let vb = load_val_vec(code, func, ra, ir::Value(node.args[1]), VecReg::V17, Gpr::X17);
            let dst = dst_vec(ra, inst_val, VecReg::V16);
            // Preserve va/vb in scratch stack if either aliases dst or scratch:
            let neg32 = PairOffset7::try_new_64(-32).unwrap();
            emit(code, encode::stp64_pre(GprOrXzr::Xzr, GprOrXzr::Xzr, GprOrSp::Sp, neg32));
            emit(code, encode::str_q_uoff(va, GprOrSp::Sp, 0));
            emit(code, encode::str_q_uoff(vb, GprOrSp::Sp, 1));
            // Load mask_a into V17, compute `V16 = TBL(va, mask_a)`:
            emit_materialize_const(code, Gpr::X16, u64::from_le_bytes(mask_a[0..8].try_into().unwrap()));
            emit_materialize_const(code, Gpr::X17, u64::from_le_bytes(mask_a[8..16].try_into().unwrap()));
            emit(code, encode::ins_x_gpr(VecReg::V17, 0, GprOrXzr::Gpr(Gpr::X16)));
            emit(code, encode::ins_x_gpr(VecReg::V17, 1, GprOrXzr::Gpr(Gpr::X17)));
            emit(code, encode::ldr_q_uoff(VecReg::V16, GprOrSp::Sp, 0));
            emit(code, encode::tbl_16b(VecReg::V16, VecReg::V16, VecReg::V17));
            emit(code, encode::str_q_uoff(VecReg::V16, GprOrSp::Sp, 0)); // save part_a
            // Load mask_b into V17, compute `V17 = TBL(vb, mask_b)`:
            emit_materialize_const(code, Gpr::X16, u64::from_le_bytes(mask_b[0..8].try_into().unwrap()));
            emit_materialize_const(code, Gpr::X17, u64::from_le_bytes(mask_b[8..16].try_into().unwrap()));
            emit(code, encode::ins_x_gpr(VecReg::V17, 0, GprOrXzr::Gpr(Gpr::X16)));
            emit(code, encode::ins_x_gpr(VecReg::V17, 1, GprOrXzr::Gpr(Gpr::X17)));
            emit(code, encode::ldr_q_uoff(VecReg::V16, GprOrSp::Sp, 1));
            emit(code, encode::tbl_16b(VecReg::V17, VecReg::V16, VecReg::V17));
            // Combine `dst = part_a | part_b`:
            emit(code, encode::ldr_q_uoff(VecReg::V16, GprOrSp::Sp, 0));
            emit(code, encode::orr_16b(dst, VecReg::V16, VecReg::V17));
            emit_sp_adjust(code, false, 32);
            commit_dst_vec(code, func, ra, inst_val, dst);
        }

        ir::Opcode::V128ReduceMin | ir::Opcode::V128ReduceMax => {
            let is_min = node.op == ir::Opcode::V128ReduceMin;
            let is_signed = (node.subop & 0x80) != 0;
            let lane = ir::SimdLane::from_raw(node.subop & 0x7F).unwrap_or(ir::SimdLane::I32x4);
            let src = load_val_vec(code, func, ra, ir::Value(node.args[0]), VecReg::V16, Gpr::X16);
            match lane {
                ir::SimdLane::F32x4 => {
                    let dst = dst_vec(ra, inst_val, VecReg::V16);
                    if is_min {
                        emit(code, encode::fminv_4s(dst, src));
                    } else {
                        emit(code, encode::fmaxv_4s(dst, src));
                    }
                    commit_dst_vec(code, func, ra, inst_val, dst);
                }
                ir::SimdLane::F64x2 => {
                    let dst = dst_vec(ra, inst_val, VecReg::V16);
                    emit(code, encode::dup_d_elem(VecReg::V17, src, 1));
                    if is_min {
                        emit(code, encode::fmin_f64(dst, src, VecReg::V17));
                    } else {
                        emit(code, encode::fmax_f64(dst, src, VecReg::V17));
                    }
                    commit_dst_vec(code, func, ra, inst_val, dst);
                }
                ir::SimdLane::I64x2 => {
                    let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
                    emit(code, encode::umov_x(GprOrXzr::Gpr(Gpr::X16), src, 0));
                    emit(code, encode::umov_x(GprOrXzr::Gpr(Gpr::X17), src, 1));
                    emit(code, encode::cmp64_shifted(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17), Shift::NONE));
                    let cc = match (is_min, is_signed) {
                        (true, true) => CondCode::LT,
                        (true, false) => CondCode::LO,
                        (false, true) => CondCode::GT,
                        (false, false) => CondCode::HI,
                    };
                    emit(code, encode::csel64(GprOrXzr::Gpr(dst_reg), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17), cc));
                    commit_dst_gpr(code, ra, inst_val, dst_reg);
                }
                ir::SimdLane::I8x16 => {
                    let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
                    match (is_min, is_signed) {
                        (true, true) => emit(code, encode::sminv_16b(VecReg::V16, src)),
                        (true, false) => emit(code, encode::uminv_16b(VecReg::V16, src)),
                        (false, true) => emit(code, encode::smaxv_16b(VecReg::V16, src)),
                        (false, false) => emit(code, encode::umaxv_16b(VecReg::V16, src)),
                    }
                    emit(code, encode::umov_b(GprOrXzr::Gpr(dst_reg), VecReg::V16, 0));
                    commit_dst_gpr(code, ra, inst_val, dst_reg);
                }
                ir::SimdLane::I16x8 => {
                    let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
                    match (is_min, is_signed) {
                        (true, true) => emit(code, encode::sminv_8h(VecReg::V16, src)),
                        (true, false) => emit(code, encode::uminv_8h(VecReg::V16, src)),
                        (false, true) => emit(code, encode::smaxv_8h(VecReg::V16, src)),
                        (false, false) => emit(code, encode::umaxv_8h(VecReg::V16, src)),
                    }
                    emit(code, encode::umov_h(GprOrXzr::Gpr(dst_reg), VecReg::V16, 0));
                    commit_dst_gpr(code, ra, inst_val, dst_reg);
                }
                ir::SimdLane::I32x4 => {
                    let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
                    match (is_min, is_signed) {
                        (true, true) => emit(code, encode::sminv_4s(VecReg::V16, src)),
                        (true, false) => emit(code, encode::uminv_4s(VecReg::V16, src)),
                        (false, true) => emit(code, encode::smaxv_4s(VecReg::V16, src)),
                        (false, false) => emit(code, encode::umaxv_4s(VecReg::V16, src)),
                    }
                    emit(code, encode::umov_w(GprOrXzr::Gpr(dst_reg), VecReg::V16, 0));
                    commit_dst_gpr(code, ra, inst_val, dst_reg);
                }
                _ => unreachable!("GPU-only vector lane on aarch64"),
            }
        }

        _ => unreachable!("unexpected opcode in lower_fp_simd"),
    }
}
