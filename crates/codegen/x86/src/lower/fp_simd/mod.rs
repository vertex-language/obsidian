//! Scalar IEEE-754 floating-point (`f32`/`f64`) and portable 128-bit SIMD (`v128`) lowering.

mod simd;

use super::*;

pub(super) fn lower_fp_simd(ctx: LowerCtx<'_>, inst_val: ir::Value, node: ir::InstNode) {
    if matches!(
        node.op,
        ir::Opcode::V128Splat
            | ir::Opcode::V128ExtractLane
            | ir::Opcode::V128ReplaceLane
            | ir::Opcode::V128Add
            | ir::Opcode::V128Sub
            | ir::Opcode::V128Mul
            | ir::Opcode::V128Fma
            | ir::Opcode::V128Bitselect
            | ir::Opcode::V128Bitmask
            | ir::Opcode::V128ReduceAdd
            | ir::Opcode::V128Swizzle
            | ir::Opcode::V128Shuffle
            | ir::Opcode::V128ReduceMin
            | ir::Opcode::V128ReduceMax
    ) {
        simd::lower_v128(ctx, inst_val, node);
        return;
    }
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
        fp_scratch0,
        fp_scratch1,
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
            let lhs = load_val_xmm(
                code,
                func,
                ra,
                ir::Value(node.args[0]),
                fp_scratch0,
                Gpr::R10,
            );
            if lhs != fp_scratch0 {
                emit(code, encode::movaps_rr(fp_scratch0, lhs));
            }
            let rhs = load_val_xmm(
                code,
                func,
                ra,
                ir::Value(node.args[1]),
                fp_scratch1,
                Gpr::R11,
            );
            if node.ty == ir::Type::F32 {
                match node.op {
                    ir::Opcode::FAdd => emit(code, encode::addss_rr(fp_scratch0, rhs)),
                    ir::Opcode::FSub => emit(code, encode::subss_rr(fp_scratch0, rhs)),
                    ir::Opcode::FMul => emit(code, encode::mulss_rr(fp_scratch0, rhs)),
                    ir::Opcode::FDiv => emit(code, encode::divss_rr(fp_scratch0, rhs)),
                    ir::Opcode::FMin => emit(code, encode::minss_rr(fp_scratch0, rhs)),
                    _                => emit(code, encode::maxss_rr(fp_scratch0, rhs)),
                }
            } else {
                match node.op {
                    ir::Opcode::FAdd => emit(code, encode::addsd_rr(fp_scratch0, rhs)),
                    ir::Opcode::FSub => emit(code, encode::subsd_rr(fp_scratch0, rhs)),
                    ir::Opcode::FMul => emit(code, encode::mulsd_rr(fp_scratch0, rhs)),
                    ir::Opcode::FDiv => emit(code, encode::divsd_rr(fp_scratch0, rhs)),
                    ir::Opcode::FMin => emit(code, encode::minsd_rr(fp_scratch0, rhs)),
                    _                => emit(code, encode::maxsd_rr(fp_scratch0, rhs)),
                }
            }
            let dst = dst_xmm(ra, inst_val, fp_scratch0);
            if dst != fp_scratch0 {
                emit(code, encode::movaps_rr(dst, fp_scratch0));
            }
            commit_dst_xmm(code, func, ra, inst_val, dst);
        }

        ir::Opcode::FSqrt => {
            let src = load_val_xmm(
                code,
                func,
                ra,
                ir::Value(node.args[0]),
                fp_scratch0,
                Gpr::R10,
            );
            let dst = dst_xmm(ra, inst_val, fp_scratch0);
            if node.ty == ir::Type::F32 {
                emit(code, encode::sqrtss_rr(dst, src));
            } else {
                emit(code, encode::sqrtsd_rr(dst, src));
            }
            commit_dst_xmm(code, func, ra, inst_val, dst);
        }

        ir::Opcode::FFloor | ir::Opcode::FCeil | ir::Opcode::FTrunc | ir::Opcode::FNearest => {
            let src = load_val_xmm(
                code,
                func,
                ra,
                ir::Value(node.args[0]),
                fp_scratch0,
                Gpr::R10,
            );
            let dst = dst_xmm(ra, inst_val, fp_scratch0);
            let mode = match node.op {
                ir::Opcode::FNearest => 0x08,
                ir::Opcode::FFloor   => 0x09,
                ir::Opcode::FCeil    => 0x0A,
                _                    => 0x0B, // FTrunc
            };
            if node.ty == ir::Type::F32 {
                emit(code, encode::roundss_rri(dst, src, mode));
            } else {
                emit(code, encode::roundsd_rri(dst, src, mode));
            }
            commit_dst_xmm(code, func, ra, inst_val, dst);
        }

        ir::Opcode::FloatPromote => {
            let src = load_val_xmm(
                code,
                func,
                ra,
                ir::Value(node.args[0]),
                fp_scratch0,
                Gpr::R10,
            );
            let dst = dst_xmm(ra, inst_val, fp_scratch0);
            emit(code, encode::cvtss2sd_rr(dst, src));
            commit_dst_xmm(code, func, ra, inst_val, dst);
        }

        ir::Opcode::FloatDemote => {
            let src = load_val_xmm(
                code,
                func,
                ra,
                ir::Value(node.args[0]),
                fp_scratch0,
                Gpr::R10,
            );
            let dst = dst_xmm(ra, inst_val, fp_scratch0);
            emit(code, encode::cvtsd2ss_rr(dst, src));
            commit_dst_xmm(code, func, ra, inst_val, dst);
        }

        ir::Opcode::FloatFromIntS => {
            let src_val = ir::Value(node.args[0]);
            let src_ty = func.value_type(src_val);
            let src = load_val_gpr(code, func, ra, src_val, Gpr::R10);
            let gpr = match src_ty {
                ir::Type::I8 => {
                    emit(code, encode::movsx64_r8(Gpr::R10, src));
                    Gpr::R10
                }
                ir::Type::I16 => {
                    emit(code, encode::movsx64_r16(Gpr::R10, src));
                    Gpr::R10
                }
                _ => src,
            };
            let dst = dst_xmm(ra, inst_val, fp_scratch0);
            match (node.ty, src_ty) {
                (ir::Type::F32, ir::Type::I64) => emit(code, encode::cvtsi2ss64_rr(dst, gpr)),
                (ir::Type::F32, _)             => emit(code, encode::cvtsi2ss32_rr(dst, gpr)),
                (_, ir::Type::I64)             => emit(code, encode::cvtsi2sd64_rr(dst, gpr)),
                (_, _)                         => emit(code, encode::cvtsi2sd32_rr(dst, gpr)),
            }
            commit_dst_xmm(code, func, ra, inst_val, dst);
        }

        ir::Opcode::FloatFromIntU => {
            let src_val = ir::Value(node.args[0]);
            let src_ty = func.value_type(src_val);
            let src = load_val_gpr(code, func, ra, src_val, Gpr::R10);
            let gpr = match src_ty {
                ir::Type::I1 | ir::Type::I8 => {
                    emit(code, encode::movzx32_r8(Gpr::R10, src));
                    Gpr::R10
                }
                ir::Type::I16 => {
                    emit(code, encode::movzx32_r16(Gpr::R10, src));
                    Gpr::R10
                }
                ir::Type::I32 => {
                    emit(code, encode::mov32_rr(Gpr::R10, src));
                    Gpr::R10
                }
                _ => src,
            };
            let dst = dst_xmm(ra, inst_val, fp_scratch0);
            if node.ty == ir::Type::F32 {
                emit(code, encode::cvtsi2ss64_rr(dst, gpr));
            } else {
                emit(code, encode::cvtsi2sd64_rr(dst, gpr));
            }
            commit_dst_xmm(code, func, ra, inst_val, dst);
        }

        ir::Opcode::FromFloatTruncS
        | ir::Opcode::FromFloatSatS
        | ir::Opcode::FromFloatTruncU
        | ir::Opcode::FromFloatSatU => {
            let src_val = ir::Value(node.args[0]);
            let src_ty = func.value_type(src_val);
            let src = load_val_xmm(code, func, ra, src_val, fp_scratch0, Gpr::R10);
            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            let use_64 = node.ty == ir::Type::I64
                || matches!(node.op, ir::Opcode::FromFloatTruncU | ir::Opcode::FromFloatSatU);
            match (src_ty, use_64) {
                (ir::Type::F32, true)  => emit(code, encode::cvttss2si64_rr(dst, src)),
                (ir::Type::F32, false) => emit(code, encode::cvttss2si32_rr(dst, src)),
                (_, true)              => emit(code, encode::cvttsd2si64_rr(dst, src)),
                (_, false)             => emit(code, encode::cvttsd2si32_rr(dst, src)),
            }
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::FCmp => {
            let lhs_val = ir::Value(node.args[0]);
            let rhs_val = ir::Value(node.args[1]);
            let op_ty = func.value_type(lhs_val);
            let lhs = load_val_xmm(code, func, ra, lhs_val, fp_scratch0, Gpr::R10);
            let rhs = load_val_xmm(code, func, ra, rhs_val, fp_scratch1, Gpr::R11);
            let fcc = ir::FloatCC::from_raw(node.subop).unwrap_or(ir::FloatCC::Eq);
            let dst = dst_gpr(ra, inst_val, Gpr::R10);

            let emit_ucomi = |code: &mut Vec<u8>, a: SimdReg, b: SimdReg| {
                if op_ty == ir::Type::F32 {
                    emit(code, encode::ucomiss_rr(a, b));
                } else {
                    emit(code, encode::ucomisd_rr(a, b));
                }
            };

            match fcc {
                ir::FloatCC::Gt => {
                    emit_ucomi(code, lhs, rhs);
                    emit(code, encode::setcc8_r(CondCode::A, dst));
                    emit(code, encode::movzx32_r8(dst, dst));
                }
                ir::FloatCC::Ge => {
                    emit_ucomi(code, lhs, rhs);
                    emit(code, encode::setcc8_r(CondCode::AE, dst));
                    emit(code, encode::movzx32_r8(dst, dst));
                }
                ir::FloatCC::Lt => {
                    emit_ucomi(code, rhs, lhs);
                    emit(code, encode::setcc8_r(CondCode::A, dst));
                    emit(code, encode::movzx32_r8(dst, dst));
                }
                ir::FloatCC::Le => {
                    emit_ucomi(code, rhs, lhs);
                    emit(code, encode::setcc8_r(CondCode::AE, dst));
                    emit(code, encode::movzx32_r8(dst, dst));
                }
                ir::FloatCC::Ord => {
                    emit_ucomi(code, lhs, rhs);
                    emit(code, encode::setcc8_r(CondCode::NP, dst));
                    emit(code, encode::movzx32_r8(dst, dst));
                }
                ir::FloatCC::Uno => {
                    emit_ucomi(code, lhs, rhs);
                    emit(code, encode::setcc8_r(CondCode::P, dst));
                    emit(code, encode::movzx32_r8(dst, dst));
                }
                ir::FloatCC::Eq => {
                    emit_ucomi(code, lhs, rhs);
                    emit(code, encode::setcc8_r(CondCode::E, Gpr::R10));
                    emit(code, encode::setcc8_r(CondCode::NP, Gpr::R11));
                    emit(code, encode::and32_rr(Gpr::R10, Gpr::R11));
                    emit(code, encode::movzx32_r8(dst, Gpr::R10));
                }
                ir::FloatCC::Ne => {
                    emit_ucomi(code, lhs, rhs);
                    emit(code, encode::setcc8_r(CondCode::NE, Gpr::R10));
                    emit(code, encode::setcc8_r(CondCode::P, Gpr::R11));
                    emit(code, encode::or32_rr(Gpr::R10, Gpr::R11));
                    emit(code, encode::movzx32_r8(dst, Gpr::R10));
                }
            }
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::FFma => {
            let va = load_val_xmm(code, func, ra, ir::Value(node.args[0]), fp_scratch0, Gpr::R10);
            let vb = load_val_xmm(code, func, ra, ir::Value(node.args[1]), fp_scratch1, Gpr::R11);
            let vc_val = ir::Value(node.aux16 as u16 as u32);
            let dst = dst_xmm(ra, inst_val, fp_scratch0);
            // Copy `va` into `fp_scratch0`, multiply by `vb`, add `vc` (or FMA3 `vfmadd213`):
            if va != fp_scratch0 {
                emit(code, encode::movaps_rr(fp_scratch0, va));
            }
            if target.has_feature(ir::X86Features::FMA) {
                if let Some(vc_reg) = ra.loc(vc_val).as_x86_simd() {
                    if node.ty == ir::Type::F32 {
                        emit(code, encode::vfmadd213ss_xmm(fp_scratch0, vb, vc_reg));
                    } else {
                        emit(code, encode::vfmadd213sd_xmm(fp_scratch0, vb, vc_reg));
                    }
                } else {
                    if node.ty == ir::Type::F32 {
                        emit(code, encode::mulss_rr(fp_scratch0, vb));
                        let vc = load_val_xmm(code, func, ra, vc_val, fp_scratch1, Gpr::R11);
                        emit(code, encode::addss_rr(fp_scratch0, vc));
                    } else {
                        emit(code, encode::mulsd_rr(fp_scratch0, vb));
                        let vc = load_val_xmm(code, func, ra, vc_val, fp_scratch1, Gpr::R11);
                        emit(code, encode::addsd_rr(fp_scratch0, vc));
                    }
                }
            } else {
                // Baseline SSE2 fallback (`mul` + `add`):
                if node.ty == ir::Type::F32 {
                    emit(code, encode::mulss_rr(fp_scratch0, vb));
                    let vc = load_val_xmm(code, func, ra, vc_val, fp_scratch1, Gpr::R11);
                    emit(code, encode::addss_rr(fp_scratch0, vc));
                } else {
                    emit(code, encode::mulsd_rr(fp_scratch0, vb));
                    let vc = load_val_xmm(code, func, ra, vc_val, fp_scratch1, Gpr::R11);
                    emit(code, encode::addsd_rr(fp_scratch0, vc));
                }
            }
            if dst != fp_scratch0 {
                emit(code, encode::movaps_rr(dst, fp_scratch0));
            }
            commit_dst_xmm(code, func, ra, inst_val, dst);
        }

        ir::Opcode::FCopysign => {
            let mag = load_val_xmm(code, func, ra, ir::Value(node.args[0]), fp_scratch0, Gpr::R10);
            let sign = load_val_xmm(code, func, ra, ir::Value(node.args[1]), fp_scratch1, Gpr::R11);
            let dst = dst_xmm(ra, inst_val, fp_scratch0);
            if node.ty == ir::Type::F32 {
                emit(code, encode::movd_r32_xmm(Gpr::R10, mag));
                emit(code, encode::movd_r32_xmm(Gpr::R11, sign));
                emit(code, encode::and32_ri(Gpr::R10, 0x7FFF_FFFFu32 as i32));
                emit(code, encode::and32_ri(Gpr::R11, 0x8000_0000u32 as i32));
                emit(code, encode::or32_rr(Gpr::R10, Gpr::R11));
                emit(code, encode::movd_xmm_r32(dst, Gpr::R10));
            } else {
                emit(code, encode::movq_r64_xmm(Gpr::R10, mag));
                emit(code, encode::movq_r64_xmm(Gpr::R11, sign));
                // Clear sign bit of R10, keep only sign bit of R11:
                emit(code, encode::shl64_ri(Gpr::R10, 1));
                emit(code, encode::shr64_ri(Gpr::R10, 1));
                emit(code, encode::shr64_ri(Gpr::R11, 63));
                emit(code, encode::shl64_ri(Gpr::R11, 63));
                emit(code, encode::or64_rr(Gpr::R10, Gpr::R11));
                emit(code, encode::movq_xmm_r64(dst, Gpr::R10));
            }
            commit_dst_xmm(code, func, ra, inst_val, dst);
        }

        _ => {}
    }
}
