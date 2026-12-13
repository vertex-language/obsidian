//! Portable 128-bit SIMD (`v128`) lowering for x86-64 (SSE2 / SSSE3 / SSE4.1 / AVX).

use super::super::*;

pub(super) fn lower_v128(ctx: LowerCtx<'_>, inst_val: ir::Value, node: ir::InstNode) {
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
        // =============================================================
        // Portable 128-Bit SSE2/SSE4.1 SIMD (`v128`)
        // =============================================================
        ir::Opcode::V128Splat => {
            let lane = ir::SimdLane::from_raw(node.subop).unwrap_or(ir::SimdLane::I32x4);
            let dst = dst_xmm(ra, inst_val, fp_scratch0);
            match lane {
                ir::SimdLane::F32x4 => {
                    let s = load_val_xmm(code, func, ra, ir::Value(node.args[0]), fp_scratch0, Gpr::R10);
                    emit(code, encode::pshufd_rri(dst, s, 0x00));
                }
                ir::SimdLane::F64x2 => {
                    let s = load_val_xmm(code, func, ra, ir::Value(node.args[0]), fp_scratch0, Gpr::R10);
                    if dst != s {
                        emit(code, encode::movaps_rr(dst, s));
                    }
                    emit(code, encode::punpcklqdq_rr(dst, dst));
                }
                ir::SimdLane::I8x16 => {
                    let r = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R10);
                    emit(code, encode::movd_xmm_r32(dst, r));
                    emit(code, encode::punpcklbw_rr(dst, dst));
                    emit(code, encode::punpcklwd_rr(dst, dst));
                    emit(code, encode::pshufd_rri(dst, dst, 0x00));
                }
                ir::SimdLane::I16x8 => {
                    let r = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R10);
                    emit(code, encode::movd_xmm_r32(dst, r));
                    emit(code, encode::punpcklwd_rr(dst, dst));
                    emit(code, encode::pshufd_rri(dst, dst, 0x00));
                }
                ir::SimdLane::I32x4 => {
                    let r = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R10);
                    emit(code, encode::movd_xmm_r32(dst, r));
                    emit(code, encode::pshufd_rri(dst, dst, 0x00));
                }
                ir::SimdLane::I64x2 => {
                    let r = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R10);
                    emit(code, encode::movq_xmm_r64(dst, r));
                    emit(code, encode::punpcklqdq_rr(dst, dst));
                }
                _ => unreachable!("GPU-only vector lane on x86"),
            }
            commit_dst_xmm(code, func, ra, inst_val, dst);
        }

        ir::Opcode::V128ExtractLane => {
            let lane = ir::SimdLane::from_raw(node.subop).unwrap_or(ir::SimdLane::I32x4);
            let lane_idx = node.aux16 as u8;
            let src = load_val_xmm(code, func, ra, ir::Value(node.args[0]), fp_scratch0, Gpr::R10);
            match lane {
                ir::SimdLane::F32x4 => {
                    let dst = dst_xmm(ra, inst_val, fp_scratch0);
                    let shuf = lane_idx & 3;
                    emit(code, encode::pshufd_rri(dst, src, shuf));
                    commit_dst_xmm(code, func, ra, inst_val, dst);
                }
                ir::SimdLane::F64x2 => {
                    let dst = dst_xmm(ra, inst_val, fp_scratch0);
                    if dst != src {
                        emit(code, encode::movaps_rr(dst, src));
                    }
                    if (lane_idx & 1) == 1 {
                        emit(code, encode::psrldq_ri(dst, 8));
                    }
                    commit_dst_xmm(code, func, ra, inst_val, dst);
                }
                _ => {
                    let dst = dst_gpr(ra, inst_val, Gpr::R10);
                    match lane {
                        ir::SimdLane::I8x16 => emit(code, encode::pextrb_r_xmm_i(dst, src, lane_idx)),
                        ir::SimdLane::I16x8 => emit(code, encode::pextrw_r_xmm_i(dst, src, lane_idx)),
                        ir::SimdLane::I32x4 => emit(code, encode::pextrd_r_xmm_i(dst, src, lane_idx)),
                        _ => emit(code, encode::pextrq_r_xmm_i(dst, src, lane_idx)),
                    }
                    commit_dst_gpr(code, ra, inst_val, dst);
                }
            }
        }

        ir::Opcode::V128ReplaceLane => {
            let lane = ir::SimdLane::from_raw(node.subop).unwrap_or(ir::SimdLane::I32x4);
            let lane_idx = node.aux16 as u8;
            let src_vec = load_val_xmm(code, func, ra, ir::Value(node.args[0]), fp_scratch0, Gpr::R10);
            let dst = dst_xmm(ra, inst_val, fp_scratch0);
            match lane {
                ir::SimdLane::F32x4 => {
                    let elem = load_val_xmm(code, func, ra, ir::Value(node.args[1]), fp_scratch1, Gpr::R11);
                    emit(code, encode::movd_r32_xmm(Gpr::R11, elem));
                    if dst != src_vec {
                        emit(code, encode::movaps_rr(dst, src_vec));
                    }
                    emit(code, encode::pinsrd_xmm_r_i(dst, Gpr::R11, lane_idx));
                }
                ir::SimdLane::F64x2 => {
                    let elem = load_val_xmm(code, func, ra, ir::Value(node.args[1]), fp_scratch1, Gpr::R11);
                    emit(code, encode::movq_r64_xmm(Gpr::R11, elem));
                    if dst != src_vec {
                        emit(code, encode::movaps_rr(dst, src_vec));
                    }
                    emit(code, encode::pinsrq_xmm_r_i(dst, Gpr::R11, lane_idx));
                }
                _ => {
                    let elem_r = load_val_gpr(code, func, ra, ir::Value(node.args[1]), Gpr::R11);
                    if dst != src_vec {
                        emit(code, encode::movaps_rr(dst, src_vec));
                    }
                    match lane {
                        ir::SimdLane::I8x16 => emit(code, encode::pinsrb_xmm_r_i(dst, elem_r, lane_idx)),
                        ir::SimdLane::I16x8 => emit(code, encode::pinsrw_xmm_r_i(dst, elem_r, lane_idx)),
                        ir::SimdLane::I32x4 => emit(code, encode::pinsrd_xmm_r_i(dst, elem_r, lane_idx)),
                        _ => emit(code, encode::pinsrq_xmm_r_i(dst, elem_r, lane_idx)),
                    }
                }
            }
            commit_dst_xmm(code, func, ra, inst_val, dst);
        }

        ir::Opcode::V128Add | ir::Opcode::V128Sub | ir::Opcode::V128Mul => {
            let lane = ir::SimdLane::from_raw(node.subop).unwrap_or(ir::SimdLane::I32x4);
            let lhs = load_val_xmm(code, func, ra, ir::Value(node.args[0]), fp_scratch0, Gpr::R10);
            let rhs = load_val_xmm(code, func, ra, ir::Value(node.args[1]), fp_scratch1, Gpr::R11);
            let dst = dst_xmm(ra, inst_val, fp_scratch0);
            if lhs != fp_scratch0 {
                emit(code, encode::movaps_rr(fp_scratch0, lhs));
            }
            match (node.op, lane) {
                (ir::Opcode::V128Add, ir::SimdLane::I8x16) => emit(code, encode::paddb_rr(fp_scratch0, rhs)),
                (ir::Opcode::V128Add, ir::SimdLane::I16x8) => emit(code, encode::paddw_rr(fp_scratch0, rhs)),
                (ir::Opcode::V128Add, ir::SimdLane::I32x4) => emit(code, encode::paddd_rr(fp_scratch0, rhs)),
                (ir::Opcode::V128Add, ir::SimdLane::I64x2) => emit(code, encode::paddq_rr(fp_scratch0, rhs)),
                (ir::Opcode::V128Add, ir::SimdLane::F32x4) => emit(code, encode::addps_rr(fp_scratch0, rhs)),
                (ir::Opcode::V128Add, ir::SimdLane::F64x2) => emit(code, encode::addpd_rr(fp_scratch0, rhs)),
                (ir::Opcode::V128Sub, ir::SimdLane::I8x16) => emit(code, encode::psubb_rr(fp_scratch0, rhs)),
                (ir::Opcode::V128Sub, ir::SimdLane::I16x8) => emit(code, encode::psubw_rr(fp_scratch0, rhs)),
                (ir::Opcode::V128Sub, ir::SimdLane::I32x4) => emit(code, encode::psubd_rr(fp_scratch0, rhs)),
                (ir::Opcode::V128Sub, ir::SimdLane::I64x2) => emit(code, encode::psubq_rr(fp_scratch0, rhs)),
                (ir::Opcode::V128Sub, ir::SimdLane::F32x4) => emit(code, encode::subps_rr(fp_scratch0, rhs)),
                (ir::Opcode::V128Sub, ir::SimdLane::F64x2) => emit(code, encode::subpd_rr(fp_scratch0, rhs)),
                (ir::Opcode::V128Mul, ir::SimdLane::I8x16) => {
                    // SSE2 lacks packed 8-bit mul; scalar lane multiply into dst:
                    if rhs != fp_scratch1 {
                        emit(code, encode::movaps_rr(fp_scratch1, rhs));
                    }
                    for i in 0..16u8 {
                        emit(code, encode::pextrb_r_xmm_i(Gpr::R10, fp_scratch0, i));
                        emit(code, encode::pextrb_r_xmm_i(Gpr::R11, fp_scratch1, i));
                        emit(code, encode::imul64_rr(Gpr::R10, Gpr::R11));
                        emit(code, encode::pinsrb_xmm_r_i(fp_scratch0, Gpr::R10, i));
                    }
                }
                (ir::Opcode::V128Mul, ir::SimdLane::I16x8) => emit(code, encode::pmullw_rr(fp_scratch0, rhs)),
                (ir::Opcode::V128Mul, ir::SimdLane::I32x4) => emit(code, encode::pmulld_rr(fp_scratch0, rhs)),
                (ir::Opcode::V128Mul, ir::SimdLane::I64x2) => {
                    if rhs != fp_scratch1 {
                        emit(code, encode::movaps_rr(fp_scratch1, rhs));
                    }
                    for i in 0..2u8 {
                        emit(code, encode::pextrq_r_xmm_i(Gpr::R10, fp_scratch0, i));
                        emit(code, encode::pextrq_r_xmm_i(Gpr::R11, fp_scratch1, i));
                        emit(code, encode::imul64_rr(Gpr::R10, Gpr::R11));
                        emit(code, encode::pinsrq_xmm_r_i(fp_scratch0, Gpr::R10, i));
                    }
                }
                (ir::Opcode::V128Mul, ir::SimdLane::F32x4) => emit(code, encode::mulps_rr(fp_scratch0, rhs)),
                (ir::Opcode::V128Mul, ir::SimdLane::F64x2) => emit(code, encode::mulpd_rr(fp_scratch0, rhs)),
                _ => {}
            }
            if dst != fp_scratch0 {
                emit(code, encode::movaps_rr(dst, fp_scratch0));
            }
            commit_dst_xmm(code, func, ra, inst_val, dst);
        }

        ir::Opcode::V128Fma => {
            let lane = ir::SimdLane::from_raw(node.subop).unwrap_or(ir::SimdLane::F32x4);
            let va = load_val_xmm(code, func, ra, ir::Value(node.args[0]), fp_scratch0, Gpr::R10);
            let vb = load_val_xmm(code, func, ra, ir::Value(node.args[1]), fp_scratch1, Gpr::R11);
            let vc_val = func.aux_value(&node);
            let dst = dst_xmm(ra, inst_val, fp_scratch0);
            if va != fp_scratch0 {
                emit(code, encode::movaps_rr(fp_scratch0, va));
            }
            if target.has_feature(ir::X86Features::FMA) {
                if let Some(vc_reg) = ra.loc(vc_val).as_x86_simd() {
                    if lane == ir::SimdLane::F32x4 {
                        emit(code, encode::vfmadd213ps_xmm(fp_scratch0, vb, vc_reg));
                    } else {
                        emit(code, encode::vfmadd213pd_xmm(fp_scratch0, vb, vc_reg));
                    }
                } else if lane == ir::SimdLane::F32x4 {
                    emit(code, encode::mulps_rr(fp_scratch0, vb));
                    let vc = load_val_xmm(code, func, ra, vc_val, fp_scratch1, Gpr::R11);
                    emit(code, encode::addps_rr(fp_scratch0, vc));
                } else {
                    emit(code, encode::mulpd_rr(fp_scratch0, vb));
                    let vc = load_val_xmm(code, func, ra, vc_val, fp_scratch1, Gpr::R11);
                    emit(code, encode::addpd_rr(fp_scratch0, vc));
                }
            } else if lane == ir::SimdLane::F32x4 {
                emit(code, encode::mulps_rr(fp_scratch0, vb));
                let vc = load_val_xmm(code, func, ra, vc_val, fp_scratch1, Gpr::R11);
                emit(code, encode::addps_rr(fp_scratch0, vc));
            } else {
                emit(code, encode::mulpd_rr(fp_scratch0, vb));
                let vc = load_val_xmm(code, func, ra, vc_val, fp_scratch1, Gpr::R11);
                emit(code, encode::addpd_rr(fp_scratch0, vc));
            }
            if dst != fp_scratch0 {
                emit(code, encode::movaps_rr(dst, fp_scratch0));
            }
            commit_dst_xmm(code, func, ra, inst_val, dst);
        }

        ir::Opcode::V128Bitselect => {
            // `(a & mask) | (b & ~mask)` using `pand` + `pandn` + `por`!
            // `pandn dst, src` computes `(!dst) & src`!
            let va = load_val_xmm(code, func, ra, ir::Value(node.args[0]), fp_scratch0, Gpr::R10);
            let vb = load_val_xmm(code, func, ra, ir::Value(node.args[1]), fp_scratch1, Gpr::R11);
            let mask_val = func.aux_value(&node);
            let dst = dst_xmm(ra, inst_val, fp_scratch0);
            // Save `b` if spilled or in scratch1; compute `t0 = a & mask`, `t1 = (~mask) & b`, `t0 |= t1`:
            if va != fp_scratch0 {
                emit(code, encode::movaps_rr(fp_scratch0, va));
            }
            // If `vb` is in `fp_scratch1`, stash it briefly on stack so we can load `mask` into `fp_scratch1`:
            let stashed_vb = vb == fp_scratch1;
            if stashed_vb {
                emit(code, encode::sub64_ri(Gpr::Rsp, 16));
                emit(code, encode::movdqu_mr(MemoryOperand::base_disp(Gpr::Rsp, 0), fp_scratch1));
            }
            let vm = if let Some(r) = ra.loc(mask_val).as_x86_simd() {
                r
            } else if let Some(sp_off) = ra.spill_sp_offset(mask_val) {
                let shift = if stashed_vb { 16 } else { 0 };
                emit(code, encode::movdqu_rm(fp_scratch1, frame_mem(ra, sp_off, shift)));
                fp_scratch1
            } else {
                emit(code, encode::xorps_rr(fp_scratch1, fp_scratch1));
                fp_scratch1
            };
            emit(code, encode::pand_rr(fp_scratch0, vm)); // fp_scratch0 = a & mask
            if vm != fp_scratch1 {
                emit(code, encode::movaps_rr(fp_scratch1, vm));
            }
            if stashed_vb {
                // Load stashed `b` into `dst` (or via R10/R11? No, use a temp if needed):
                // Actually `pandn` needs `b` in a reg; since `dst` might be `fp_scratch0`,
                // stash `fp_scratch0` (`a & mask`) and compute `pandn`:
                emit(code, encode::sub64_ri(Gpr::Rsp, 16));
                emit(code, encode::movdqu_mr(MemoryOperand::base_disp(Gpr::Rsp, 0), fp_scratch0));
                emit(code, encode::movdqu_rm(fp_scratch0, MemoryOperand::base_disp(Gpr::Rsp, 16))); // b
                emit(code, encode::pandn_rr(fp_scratch1, fp_scratch0)); // (~mask) & b
                emit(code, encode::movdqu_rm(fp_scratch0, MemoryOperand::base_disp(Gpr::Rsp, 0))); // a & mask
                emit(code, encode::por_rr(fp_scratch0, fp_scratch1));
                emit(code, encode::add64_ri(Gpr::Rsp, 32));
            } else {
                emit(code, encode::pandn_rr(fp_scratch1, vb)); // (~mask) & b
                emit(code, encode::por_rr(fp_scratch0, fp_scratch1));
            }
            if dst != fp_scratch0 {
                emit(code, encode::movaps_rr(dst, fp_scratch0));
            }
            commit_dst_xmm(code, func, ra, inst_val, dst);
        }

        ir::Opcode::V128Bitmask => {
            let lane = ir::SimdLane::from_raw(node.subop).unwrap_or(ir::SimdLane::I8x16);
            let src = load_val_xmm(code, func, ra, ir::Value(node.args[0]), fp_scratch0, Gpr::R10);
            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            match lane {
                ir::SimdLane::I8x16 => emit(code, encode::pmovmskb_r_xmm(dst, src)),
                ir::SimdLane::I32x4 | ir::SimdLane::F32x4 => {
                    emit(code, encode::movmskps_r_xmm(dst, src))
                }
                ir::SimdLane::I64x2 | ir::SimdLane::F64x2 => {
                    emit(code, encode::movmskpd_r_xmm(dst, src))
                }
                ir::SimdLane::I16x8 => {
                    emit_materialize_const(code, Gpr::R10, 0);
                    for i in 0..8u8 {
                        emit(code, encode::pextrw_r_xmm_i(Gpr::R11, src, i));
                        emit(code, encode::shr64_ri(Gpr::R11, 15));
                        if i > 0 {
                            emit(code, encode::shl64_ri(Gpr::R11, i));
                        }
                        emit(code, encode::or64_rr(Gpr::R10, Gpr::R11));
                    }
                    if dst != Gpr::R10 {
                        emit(code, encode::mov64_rr(dst, Gpr::R10));
                    }
                }
                _ => unreachable!("GPU-only vector lane on x86"),
            }
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::V128ReduceAdd => {
            let lane = ir::SimdLane::from_raw(node.subop).unwrap_or(ir::SimdLane::I32x4);
            let src = load_val_xmm(code, func, ra, ir::Value(node.args[0]), fp_scratch0, Gpr::R10);
            if src != fp_scratch0 {
                emit(code, encode::movaps_rr(fp_scratch0, src));
            }
            match lane {
                ir::SimdLane::F32x4 => {
                    let dst = dst_xmm(ra, inst_val, fp_scratch0);
                    emit(code, encode::movaps_rr(fp_scratch1, fp_scratch0));
                    emit(code, encode::psrldq_ri(fp_scratch1, 8));
                    emit(code, encode::addps_rr(fp_scratch0, fp_scratch1));
                    emit(code, encode::movaps_rr(fp_scratch1, fp_scratch0));
                    emit(code, encode::psrldq_ri(fp_scratch1, 4));
                    emit(code, encode::addss_rr(fp_scratch0, fp_scratch1));
                    if dst != fp_scratch0 {
                        emit(code, encode::movaps_rr(dst, fp_scratch0));
                    }
                    commit_dst_xmm(code, func, ra, inst_val, dst);
                }
                ir::SimdLane::F64x2 => {
                    let dst = dst_xmm(ra, inst_val, fp_scratch0);
                    emit(code, encode::movaps_rr(fp_scratch1, fp_scratch0));
                    emit(code, encode::psrldq_ri(fp_scratch1, 8));
                    emit(code, encode::addsd_rr(fp_scratch0, fp_scratch1));
                    if dst != fp_scratch0 {
                        emit(code, encode::movaps_rr(dst, fp_scratch0));
                    }
                    commit_dst_xmm(code, func, ra, inst_val, dst);
                }
                ir::SimdLane::I64x2 => {
                    let dst = dst_gpr(ra, inst_val, Gpr::R10);
                    emit(code, encode::movaps_rr(fp_scratch1, fp_scratch0));
                    emit(code, encode::psrldq_ri(fp_scratch1, 8));
                    emit(code, encode::paddq_rr(fp_scratch0, fp_scratch1));
                    emit(code, encode::movq_r64_xmm(dst, fp_scratch0));
                    commit_dst_gpr(code, ra, inst_val, dst);
                }
                ir::SimdLane::I32x4 => {
                    let dst = dst_gpr(ra, inst_val, Gpr::R10);
                    emit(code, encode::movaps_rr(fp_scratch1, fp_scratch0));
                    emit(code, encode::psrldq_ri(fp_scratch1, 8));
                    emit(code, encode::paddd_rr(fp_scratch0, fp_scratch1));
                    emit(code, encode::movaps_rr(fp_scratch1, fp_scratch0));
                    emit(code, encode::psrldq_ri(fp_scratch1, 4));
                    emit(code, encode::paddd_rr(fp_scratch0, fp_scratch1));
                    emit(code, encode::movd_r32_xmm(dst, fp_scratch0));
                    commit_dst_gpr(code, ra, inst_val, dst);
                }
                ir::SimdLane::I16x8 => {
                    let dst = dst_gpr(ra, inst_val, Gpr::R10);
                    for shift in [8u8, 4, 2] {
                        emit(code, encode::movaps_rr(fp_scratch1, fp_scratch0));
                        emit(code, encode::psrldq_ri(fp_scratch1, shift));
                        emit(code, encode::paddw_rr(fp_scratch0, fp_scratch1));
                    }
                    emit(code, encode::pextrw_r_xmm_i(dst, fp_scratch0, 0));
                    commit_dst_gpr(code, ra, inst_val, dst);
                }
                ir::SimdLane::I8x16 => {
                    let dst = dst_gpr(ra, inst_val, Gpr::R10);
                    for shift in [8u8, 4, 2, 1] {
                        emit(code, encode::movaps_rr(fp_scratch1, fp_scratch0));
                        emit(code, encode::psrldq_ri(fp_scratch1, shift));
                        emit(code, encode::paddb_rr(fp_scratch0, fp_scratch1));
                    }
                    emit(code, encode::pextrb_r_xmm_i(dst, fp_scratch0, 0));
                    commit_dst_gpr(code, ra, inst_val, dst);
                }
                _ => unreachable!("GPU-only vector lane on x86"),
            }
        }

        ir::Opcode::V128Swizzle => {
            // A lane whose index is 16 or more is 0. `pshufb` zeroes a lane only when the index has
            // bit 7 set, and otherwise uses its low 4 bits, so first saturating-add 0x70 to every
            // index: 0..=15 become 0x70..=0x7F (same low bits), anything from 16 up gets bit 7.
            let table = load_val_xmm(code, func, ra, ir::Value(node.args[0]), fp_scratch0, Gpr::R10);
            let indices = load_val_xmm(code, func, ra, ir::Value(node.args[1]), fp_scratch1, Gpr::R11);
            let dst = dst_xmm(ra, inst_val, fp_scratch0);
            if indices != fp_scratch1 {
                emit(code, encode::movaps_rr(fp_scratch1, indices));
            }
            emit(code, encode::movabs64_ri64(Gpr::R10, 0x7070_7070_7070_7070));
            emit(code, encode::push64_r(Gpr::R10));
            emit(code, encode::push64_r(Gpr::R10));
            emit(code, encode::paddusb_rm(fp_scratch1, MemoryOperand::base_disp(Gpr::Rsp, 0)));
            emit(code, encode::add64_ri(Gpr::Rsp, 16));
            if table != fp_scratch0 {
                emit(code, encode::movaps_rr(fp_scratch0, table));
            }
            emit(code, encode::pshufb_rr(fp_scratch0, fp_scratch1));
            if dst != fp_scratch0 {
                emit(code, encode::movaps_rr(dst, fp_scratch0));
            }
            commit_dst_xmm(code, func, ra, inst_val, dst);
        }

        ir::Opcode::V128Shuffle => {
            let pool_idx = node.aux16 as u16 as usize;
            let lo = func.const_pool[pool_idx].to_le_bytes();
            let hi = func.const_pool[pool_idx + 1].to_le_bytes();
            let mut mask_a = [0x80u8; 16];
            let mut mask_b = [0x80u8; 16];
            for k in 0..16 {
                let lane = if k < 8 { lo[k] } else { hi[k - 8] };
                if lane < 16 {
                    mask_a[k] = lane;
                } else {
                    mask_b[k] = lane - 16;
                }
            }
            let va = load_val_xmm(code, func, ra, ir::Value(node.args[0]), fp_scratch0, Gpr::R10);
            let vb = load_val_xmm(code, func, ra, ir::Value(node.args[1]), fp_scratch1, Gpr::R11);
            let dst = dst_xmm(ra, inst_val, fp_scratch0);
            emit(code, encode::sub64_ri(Gpr::Rsp, 32));
            emit(code, encode::movdqu_mr(MemoryOperand::base_disp(Gpr::Rsp, 0), va));
            emit(code, encode::movdqu_mr(MemoryOperand::base_disp(Gpr::Rsp, 16), vb));
            // Load mask_a into fp_scratch1, shuffle `va` into fp_scratch0, save at [RSP+0]:
            emit_materialize_const(code, Gpr::R10, u64::from_le_bytes(mask_a[0..8].try_into().unwrap()) as i64);
            emit_materialize_const(code, Gpr::R11, u64::from_le_bytes(mask_a[8..16].try_into().unwrap()) as i64);
            emit(code, encode::movq_xmm_r64(fp_scratch1, Gpr::R10));
            emit(code, encode::pinsrq_xmm_r_i(fp_scratch1, Gpr::R11, 1));
            emit(code, encode::movdqu_rm(fp_scratch0, MemoryOperand::base_disp(Gpr::Rsp, 0)));
            emit(code, encode::pshufb_rr(fp_scratch0, fp_scratch1));
            emit(code, encode::movdqu_mr(MemoryOperand::base_disp(Gpr::Rsp, 0), fp_scratch0));
            // Load mask_b into fp_scratch1, shuffle `vb` into fp_scratch0:
            emit_materialize_const(code, Gpr::R10, u64::from_le_bytes(mask_b[0..8].try_into().unwrap()) as i64);
            emit_materialize_const(code, Gpr::R11, u64::from_le_bytes(mask_b[8..16].try_into().unwrap()) as i64);
            emit(code, encode::movq_xmm_r64(fp_scratch1, Gpr::R10));
            emit(code, encode::pinsrq_xmm_r_i(fp_scratch1, Gpr::R11, 1));
            emit(code, encode::movdqu_rm(fp_scratch0, MemoryOperand::base_disp(Gpr::Rsp, 16)));
            emit(code, encode::pshufb_rr(fp_scratch0, fp_scratch1));
            // OR with part_a:
            emit(code, encode::movdqu_rm(fp_scratch1, MemoryOperand::base_disp(Gpr::Rsp, 0)));
            emit(code, encode::por_rr(fp_scratch0, fp_scratch1));
            emit(code, encode::add64_ri(Gpr::Rsp, 32));
            if dst != fp_scratch0 {
                emit(code, encode::movaps_rr(dst, fp_scratch0));
            }
            commit_dst_xmm(code, func, ra, inst_val, dst);
        }

        ir::Opcode::V128ReduceMin | ir::Opcode::V128ReduceMax => {
            let is_min = node.op == ir::Opcode::V128ReduceMin;
            let is_signed = (node.subop & 0x80) != 0;
            let lane = ir::SimdLane::from_raw(node.subop & 0x7F).unwrap_or(ir::SimdLane::I32x4);
            let src = load_val_xmm(code, func, ra, ir::Value(node.args[0]), fp_scratch0, Gpr::R10);
            if src != fp_scratch0 {
                emit(code, encode::movaps_rr(fp_scratch0, src));
            }
            match lane {
                ir::SimdLane::F32x4 => {
                    let dst = dst_xmm(ra, inst_val, fp_scratch0);
                    for shift in [8u8, 4] {
                        emit(code, encode::movaps_rr(fp_scratch1, fp_scratch0));
                        emit(code, encode::psrldq_ri(fp_scratch1, shift));
                        if is_min {
                            emit(code, encode::minps_rr(fp_scratch0, fp_scratch1));
                        } else {
                            emit(code, encode::maxps_rr(fp_scratch0, fp_scratch1));
                        }
                    }
                    if dst != fp_scratch0 {
                        emit(code, encode::movaps_rr(dst, fp_scratch0));
                    }
                    commit_dst_xmm(code, func, ra, inst_val, dst);
                }
                ir::SimdLane::F64x2 => {
                    let dst = dst_xmm(ra, inst_val, fp_scratch0);
                    emit(code, encode::movaps_rr(fp_scratch1, fp_scratch0));
                    emit(code, encode::psrldq_ri(fp_scratch1, 8));
                    if is_min {
                        emit(code, encode::minpd_rr(fp_scratch0, fp_scratch1));
                    } else {
                        emit(code, encode::maxpd_rr(fp_scratch0, fp_scratch1));
                    }
                    if dst != fp_scratch0 {
                        emit(code, encode::movaps_rr(dst, fp_scratch0));
                    }
                    commit_dst_xmm(code, func, ra, inst_val, dst);
                }
                ir::SimdLane::I64x2 => {
                    let dst = dst_gpr(ra, inst_val, Gpr::R10);
                    emit(code, encode::pextrq_r_xmm_i(Gpr::R10, fp_scratch0, 0));
                    emit(code, encode::pextrq_r_xmm_i(Gpr::R11, fp_scratch0, 1));
                    emit(code, encode::cmp64_rr(Gpr::R10, Gpr::R11));
                    let take_r11 = match (is_min, is_signed) {
                        (true, true) => CondCode::G,
                        (true, false) => CondCode::A,
                        (false, true) => CondCode::L,
                        (false, false) => CondCode::B,
                    };
                    emit(code, encode::cmovcc64_rr(take_r11, Gpr::R10, Gpr::R11));
                    if dst != Gpr::R10 {
                        emit(code, encode::mov64_rr(dst, Gpr::R10));
                    }
                    commit_dst_gpr(code, ra, inst_val, dst);
                }
                ir::SimdLane::I32x4 => {
                    let dst = dst_gpr(ra, inst_val, Gpr::R10);
                    for shift in [8u8, 4] {
                        emit(code, encode::movaps_rr(fp_scratch1, fp_scratch0));
                        emit(code, encode::psrldq_ri(fp_scratch1, shift));
                        match (is_min, is_signed) {
                            (true, true) => emit(code, encode::pminsd_rr(fp_scratch0, fp_scratch1)),
                            (true, false) => emit(code, encode::pminud_rr(fp_scratch0, fp_scratch1)),
                            (false, true) => emit(code, encode::pmaxsd_rr(fp_scratch0, fp_scratch1)),
                            (false, false) => emit(code, encode::pmaxud_rr(fp_scratch0, fp_scratch1)),
                        }
                    }
                    emit(code, encode::movd_r32_xmm(dst, fp_scratch0));
                    commit_dst_gpr(code, ra, inst_val, dst);
                }
                ir::SimdLane::I16x8 => {
                    let dst = dst_gpr(ra, inst_val, Gpr::R10);
                    for shift in [8u8, 4, 2] {
                        emit(code, encode::movaps_rr(fp_scratch1, fp_scratch0));
                        emit(code, encode::psrldq_ri(fp_scratch1, shift));
                        match (is_min, is_signed) {
                            (true, true) => emit(code, encode::pminsw_rr(fp_scratch0, fp_scratch1)),
                            (true, false) => emit(code, encode::pminuw_rr(fp_scratch0, fp_scratch1)),
                            (false, true) => emit(code, encode::pmaxsw_rr(fp_scratch0, fp_scratch1)),
                            (false, false) => emit(code, encode::pmaxuw_rr(fp_scratch0, fp_scratch1)),
                        }
                    }
                    emit(code, encode::pextrw_r_xmm_i(dst, fp_scratch0, 0));
                    commit_dst_gpr(code, ra, inst_val, dst);
                }
                ir::SimdLane::I8x16 => {
                    let dst = dst_gpr(ra, inst_val, Gpr::R10);
                    for shift in [8u8, 4, 2, 1] {
                        emit(code, encode::movaps_rr(fp_scratch1, fp_scratch0));
                        emit(code, encode::psrldq_ri(fp_scratch1, shift));
                        match (is_min, is_signed) {
                            (true, true) => emit(code, encode::pminsb_rr(fp_scratch0, fp_scratch1)),
                            (true, false) => emit(code, encode::pminub_rr(fp_scratch0, fp_scratch1)),
                            (false, true) => emit(code, encode::pmaxsb_rr(fp_scratch0, fp_scratch1)),
                            (false, false) => emit(code, encode::pmaxub_rr(fp_scratch0, fp_scratch1)),
                        }
                    }
                    emit(code, encode::pextrb_r_xmm_i(dst, fp_scratch0, 0));
                    commit_dst_gpr(code, ra, inst_val, dst);
                }
                _ => unreachable!("GPU-only vector lane on x86"),
            }
        }

        _ => unreachable!("unexpected opcode in lower_fp_simd"),
    }
}
