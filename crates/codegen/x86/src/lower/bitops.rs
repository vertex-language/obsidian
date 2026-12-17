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
        ir::Opcode::And | ir::Opcode::Or | ir::Opcode::Xor => {
            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            let lhs_reg = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R10);
            if node.has_inline_imm1() {
                let imm = node.inline_imm1();
                if dst != lhs_reg {
                    emit(code, encode::mov64_rr(dst, lhs_reg));
                }
                match node.op {
                    ir::Opcode::And => emit(code, encode::and64_ri(dst, imm)),
                    ir::Opcode::Or  => emit(code, encode::or64_ri(dst, imm)),
                    _               => emit(code, encode::xor64_ri(dst, imm)),
                }
            } else {
                let rhs_reg = load_val_gpr(code, func, ra, ir::Value(node.args[1]), Gpr::R11);
                let other = if dst == lhs_reg {
                    rhs_reg
                } else if dst == rhs_reg {
                    lhs_reg
                } else {
                    emit(code, encode::mov64_rr(dst, lhs_reg));
                    rhs_reg
                };
                match node.op {
                    ir::Opcode::And => emit(code, encode::and64_rr(dst, other)),
                    ir::Opcode::Or  => emit(code, encode::or64_rr(dst, other)),
                    _               => emit(code, encode::xor64_rr(dst, other)),
                }
            }
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::Shl | ir::Opcode::ShrU | ir::Opcode::ShrS => {
            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            let lhs_val = ir::Value(node.args[0]);
            let const_shift = if node.has_inline_imm1() {
                Some(node.inline_imm1() as u8)
            } else {
                func.const_bits(ir::Value(node.args[1])).map(|b| b as u8)
            };

            if let Some(imm8) = const_shift {
                let lhs_reg = load_val_gpr(code, func, ra, lhs_val, Gpr::R10);
                if dst != lhs_reg {
                    emit(code, encode::mov64_rr(dst, lhs_reg));
                }
                match (node.op, node.ty) {
                    (ir::Opcode::Shl, ir::Type::I32)  => emit(code, encode::shl32_ri(dst, imm8)),
                    (ir::Opcode::Shl, _)              => emit(code, encode::shl64_ri(dst, imm8)),
                    (ir::Opcode::ShrU, ir::Type::I8)  => {
                        emit(code, encode::movzx32_r8(dst, dst));
                        emit(code, encode::shr32_ri(dst, imm8));
                    }
                    (ir::Opcode::ShrU, ir::Type::I16) => {
                        emit(code, encode::movzx32_r16(dst, dst));
                        emit(code, encode::shr32_ri(dst, imm8));
                    }
                    (ir::Opcode::ShrU, ir::Type::I32) => emit(code, encode::shr32_ri(dst, imm8)),
                    (ir::Opcode::ShrU, _)             => emit(code, encode::shr64_ri(dst, imm8)),
                    (ir::Opcode::ShrS, ir::Type::I8)  => {
                        emit(code, encode::movsx64_r8(dst, dst));
                        emit(code, encode::sar32_ri(dst, imm8));
                    }
                    (ir::Opcode::ShrS, ir::Type::I16) => {
                        emit(code, encode::movsx64_r16(dst, dst));
                        emit(code, encode::sar32_ri(dst, imm8));
                    }
                    (ir::Opcode::ShrS, ir::Type::I32) => emit(code, encode::sar32_ri(dst, imm8)),
                    (_, _)                            => emit(code, encode::sar64_ri(dst, imm8)),
                }
            } else if target.has_feature(ir::X86Features::BMI2)
                && matches!(node.ty, ir::Type::I64 | ir::Type::Ptr)
            {
                // BMI2 flagless 3-operand variable shift (`shlx`/`shrx`/`sarx`) — zero `RCX` clobber!
                let lhs_reg = load_val_gpr(code, func, ra, lhs_val, Gpr::R10);
                let rhs_reg = load_val_gpr(code, func, ra, ir::Value(node.args[1]), Gpr::R11);
                match node.op {
                    ir::Opcode::Shl  => emit(code, encode::shlx64_rrr(dst, lhs_reg, rhs_reg)),
                    ir::Opcode::ShrU => emit(code, encode::shrx64_rrr(dst, lhs_reg, rhs_reg)),
                    _                => emit(code, encode::sarx64_rrr(dst, lhs_reg, rhs_reg)),
                }
            } else {
                // Variable shift amount in `rhs`: preserve `RCX` in `R11` and shift `R10` by `CL`!
                let rhs_val = ir::Value(node.args[1]);
                let lhs_reg = load_val_gpr(code, func, ra, lhs_val, Gpr::R10);
                if lhs_reg != Gpr::R10 {
                    emit(code, encode::mov64_rr(Gpr::R10, lhs_reg));
                }
                emit(code, encode::mov64_rr(Gpr::R11, Gpr::Rcx));
                let rhs_reg = load_val_gpr(code, func, ra, rhs_val, Gpr::Rcx);
                if rhs_reg != Gpr::Rcx {
                    emit(code, encode::mov64_rr(Gpr::Rcx, rhs_reg));
                }
                match (node.op, node.ty) {
                    (ir::Opcode::Shl, ir::Type::I32)  => emit(code, encode::shl32_cl(Gpr::R10)),
                    (ir::Opcode::Shl, _)              => emit(code, encode::shl64_cl(Gpr::R10)),
                    (ir::Opcode::ShrU, ir::Type::I8)  => {
                        emit(code, encode::movzx32_r8(Gpr::R10, Gpr::R10));
                        emit(code, encode::shr32_cl(Gpr::R10));
                    }
                    (ir::Opcode::ShrU, ir::Type::I16) => {
                        emit(code, encode::movzx32_r16(Gpr::R10, Gpr::R10));
                        emit(code, encode::shr32_cl(Gpr::R10));
                    }
                    (ir::Opcode::ShrU, ir::Type::I32) => emit(code, encode::shr32_cl(Gpr::R10)),
                    (ir::Opcode::ShrU, _)             => emit(code, encode::shr64_cl(Gpr::R10)),
                    (ir::Opcode::ShrS, ir::Type::I8)  => {
                        emit(code, encode::movsx64_r8(Gpr::R10, Gpr::R10));
                        emit(code, encode::sar32_cl(Gpr::R10));
                    }
                    (ir::Opcode::ShrS, ir::Type::I16) => {
                        emit(code, encode::movsx64_r16(Gpr::R10, Gpr::R10));
                        emit(code, encode::sar32_cl(Gpr::R10));
                    }
                    (ir::Opcode::ShrS, ir::Type::I32) => emit(code, encode::sar32_cl(Gpr::R10)),
                    (_, _)                            => emit(code, encode::sar64_cl(Gpr::R10)),
                }
                emit(code, encode::mov64_rr(Gpr::Rcx, Gpr::R11));
                if dst != Gpr::R10 {
                    emit(code, encode::mov64_rr(dst, Gpr::R10));
                }
            }
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::Not => {
            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            let src = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R10);
            if dst != src {
                emit(code, encode::mov64_rr(dst, src));
            }
            match node.ty {
                ir::Type::I1 => emit(code, encode::xor32_ri(dst, 1)),
                ir::Type::I8 => {
                    emit(code, encode::not32_r(dst));
                    emit(code, encode::movzx32_r8(dst, dst));
                }
                ir::Type::I16 => {
                    emit(code, encode::not32_r(dst));
                    emit(code, encode::movzx32_r16(dst, dst));
                }
                ir::Type::I32 => emit(code, encode::not32_r(dst)),
                _ => emit(code, encode::not64_r(dst)),
            }
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::ExtU => {
            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            let src_val = ir::Value(node.args[0]);
            let src_ty = func.value_type(src_val);
            let src = load_val_gpr(code, func, ra, src_val, Gpr::R10);
            match src_ty {
                ir::Type::I1 => {
                    if dst != src {
                        emit(code, encode::mov64_rr(dst, src));
                    }
                    emit(code, encode::and32_ri(dst, 1));
                }
                ir::Type::I8  => emit(code, encode::movzx32_r8(dst, src)),
                ir::Type::I16 => emit(code, encode::movzx32_r16(dst, src)),
                ir::Type::I32 => emit(code, encode::mov32_rr(dst, src)),
                _ => {
                    if dst != src {
                        emit(code, encode::mov64_rr(dst, src));
                    }
                }
            }
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::ExtS => {
            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            let src_val = ir::Value(node.args[0]);
            let src_ty = func.value_type(src_val);
            let src = load_val_gpr(code, func, ra, src_val, Gpr::R10);
            match src_ty {
                ir::Type::I1 => {
                    if dst != src {
                        emit(code, encode::mov64_rr(dst, src));
                    }
                    emit(code, encode::and32_ri(dst, 1));
                    emit(code, encode::neg64_r(dst));
                }
                ir::Type::I8  => emit(code, encode::movsx64_r8(dst, src)),
                ir::Type::I16 => emit(code, encode::movsx64_r16(dst, src)),
                ir::Type::I32 => emit(code, encode::movsxd64_r32(dst, src)),
                _ => {
                    if dst != src {
                        emit(code, encode::mov64_rr(dst, src));
                    }
                }
            }
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::Trunc => {
            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            let src = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R10);
            match node.ty {
                ir::Type::I1 => {
                    if dst != src {
                        emit(code, encode::mov64_rr(dst, src));
                    }
                    emit(code, encode::and32_ri(dst, 1));
                }
                ir::Type::I8  => emit(code, encode::movzx32_r8(dst, src)),
                ir::Type::I16 => emit(code, encode::movzx32_r16(dst, src)),
                ir::Type::I32 => emit(code, encode::mov32_rr(dst, src)),
                _ => {
                    if dst != src {
                        emit(code, encode::mov64_rr(dst, src));
                    }
                }
            }
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::PtrToInt | ir::Opcode::PtrFromInt => {
            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            let src = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R10);
            if dst != src {
                emit(code, encode::mov64_rr(dst, src));
            }
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::Bitcast => {
            let src_val = ir::Value(node.args[0]);
            let src_ty = func.value_type(src_val);
            match (src_ty, node.ty) {
                (ir::Type::F32, _) => {
                    let src = load_val_xmm(code, func, ra, src_val, fp_scratch0, Gpr::R10);
                    let dst = dst_gpr(ra, inst_val, Gpr::R10);
                    emit(code, encode::movd_r32_xmm(dst, src));
                    commit_dst_gpr(code, ra, inst_val, dst);
                }
                (ir::Type::F64, _) => {
                    let src = load_val_xmm(code, func, ra, src_val, fp_scratch0, Gpr::R10);
                    let dst = dst_gpr(ra, inst_val, Gpr::R10);
                    emit(code, encode::movq_r64_xmm(dst, src));
                    commit_dst_gpr(code, ra, inst_val, dst);
                }
                (_, ir::Type::F32) => {
                    let src = load_val_gpr(code, func, ra, src_val, Gpr::R10);
                    let dst = dst_xmm(ra, inst_val, fp_scratch0);
                    emit(code, encode::movd_xmm_r32(dst, src));
                    commit_dst_xmm(code, func, ra, inst_val, dst);
                }
                (_, ir::Type::F64) => {
                    let src = load_val_gpr(code, func, ra, src_val, Gpr::R10);
                    let dst = dst_xmm(ra, inst_val, fp_scratch0);
                    emit(code, encode::movq_xmm_r64(dst, src));
                    commit_dst_xmm(code, func, ra, inst_val, dst);
                }
                _ => {
                    let dst = dst_gpr(ra, inst_val, Gpr::R10);
                    let src = load_val_gpr(code, func, ra, src_val, Gpr::R10);
                    if dst != src {
                        emit(code, encode::mov64_rr(dst, src));
                    }
                    commit_dst_gpr(code, ra, inst_val, dst);
                }
            }
        }

        ir::Opcode::AndNot | ir::Opcode::OrNot | ir::Opcode::XorNot => {
            let lhs = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R10);
            let rhs = load_val_gpr(code, func, ra, ir::Value(node.args[1]), Gpr::R11);
            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            if node.op == ir::Opcode::AndNot && target.has_feature(ir::X86Features::BMI1) {
                // BMI1 `andn dst, rhs, lhs` computes `(!rhs) & lhs` in a single 3-operand instruction!
                emit(code, encode::andn64_rrr(dst, rhs, lhs));
                commit_dst_gpr(code, ra, inst_val, dst);
                return;
            }
            if rhs != Gpr::R11 {
                emit(code, encode::mov64_rr(Gpr::R11, rhs));
            }
            emit(code, encode::not64_r(Gpr::R11));
            if lhs != Gpr::R10 {
                emit(code, encode::mov64_rr(Gpr::R10, lhs));
            }
            match node.op {
                ir::Opcode::AndNot => emit(code, encode::and64_rr(Gpr::R10, Gpr::R11)),
                ir::Opcode::OrNot => emit(code, encode::or64_rr(Gpr::R10, Gpr::R11)),
                _ => emit(code, encode::xor64_rr(Gpr::R10, Gpr::R11)),
            }
            if dst != Gpr::R10 {
                emit(code, encode::mov64_rr(dst, Gpr::R10));
            }
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::MinS | ir::Opcode::MinU | ir::Opcode::MaxS | ir::Opcode::MaxU => {
            let is_signed = matches!(node.op, ir::Opcode::MinS | ir::Opcode::MaxS);
            let lhs_raw = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R10);
            let lhs = normalize_subword_x86(code, Gpr::R10, lhs_raw, node.ty, is_signed);
            let rhs_raw = load_val_gpr(code, func, ra, ir::Value(node.args[1]), Gpr::R11);
            let rhs = normalize_subword_x86(code, Gpr::R11, rhs_raw, node.ty, is_signed);
            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            if lhs != Gpr::R10 {
                emit(code, encode::mov64_rr(Gpr::R10, lhs));
            }
            emit(code, encode::cmp64_rr(Gpr::R10, rhs));
            // Select `rhs` into R10 when `rhs` wins (i.e. inverse of `lhs` winning):
            let take_rhs_cc = match node.op {
                ir::Opcode::MinS => CondCode::G,
                ir::Opcode::MinU => CondCode::A,
                ir::Opcode::MaxS => CondCode::L,
                _ => CondCode::B,
            };
            emit(code, encode::cmovcc64_rr(take_rhs_cc, Gpr::R10, rhs));
            if dst != Gpr::R10 {
                emit(code, encode::mov64_rr(dst, Gpr::R10));
            }
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::Fshl | ir::Opcode::Fshr => {
            let is_left = node.op == ir::Opcode::Fshl;
            let width: i64 = match node.ty {
                ir::Type::I1 | ir::Type::I8 => 8,
                ir::Type::I16 => 16,
                ir::Type::I32 => 32,
                _ => 64,
            };
            let hi_val = ir::Value(node.args[0]);
            let lo_val = ir::Value(node.args[1]);
            let amt_val = func.aux_value(&node);
            let dst = dst_gpr(ra, inst_val, Gpr::R10);

            let hi_r = load_val_gpr(code, func, ra, hi_val, Gpr::R10);
            let hi_n = normalize_subword_x86(code, Gpr::R10, hi_r, node.ty, false);
            let lo_r = load_val_gpr(code, func, ra, lo_val, Gpr::R11);
            let lo_n = normalize_subword_x86(code, Gpr::R11, lo_r, node.ty, false);
            // Save RCX + hi + lo + s on stack:
            emit(code, encode::push64_r(Gpr::Rcx));
            emit(code, encode::push64_r(hi_n));
            emit(code, encode::push64_r(lo_n));
            // Load amt (sp shifted by +24):
            let amt_r = if let Some(r) = ra.loc(amt_val).as_x86_gpr() {
                r
            } else if func.insts[amt_val.index()].op == ir::Opcode::Const {
                emit_materialize_const(code, Gpr::R10, func.const_bits(amt_val).unwrap_or(0) as i64);
                Gpr::R10
            } else if let Some(sp_off) = ra.spill_sp_offset(amt_val) {
                emit(code, encode::mov64_rm(Gpr::R10, frame_mem(ra, sp_off, 24)));
                Gpr::R10
            } else {
                emit_materialize_const(code, Gpr::R10, 0);
                Gpr::R10
            };
            emit(code, encode::mov64_rr(Gpr::Rcx, amt_r));
            emit_materialize_const(code, Gpr::R11, width - 1);
            emit(code, encode::and64_rr(Gpr::Rcx, Gpr::R11)); // RCX = s
            // Primary in R10, secondary in R11:
            if is_left {
                emit(code, encode::mov64_rm(Gpr::R10, MemoryOperand::base_disp(Gpr::Rsp, 8))); // hi
                emit(code, encode::shl64_cl(Gpr::R10));
                // If s == 0, skip secondary:
                emit(code, encode::cmp64_ri(Gpr::Rcx, 0));
                let jz_pos = code.len();
                emit(code, encode::jcc_rel8(CondCode::E, 0));
                let body_start = code.len();
                emit(code, encode::mov64_rm(Gpr::R11, MemoryOperand::base_disp(Gpr::Rsp, 0))); // lo
                emit(code, encode::neg64_r(Gpr::Rcx));
                emit(code, encode::add64_ri(Gpr::Rcx, width as i32)); // RCX = W - s
                emit(code, encode::shr64_cl(Gpr::R11));
                emit(code, encode::or64_rr(Gpr::R10, Gpr::R11));
                code[jz_pos + 1] = (code.len() - body_start) as i8 as u8;
            } else {
                emit(code, encode::mov64_rm(Gpr::R10, MemoryOperand::base_disp(Gpr::Rsp, 0))); // lo
                emit(code, encode::shr64_cl(Gpr::R10));
                emit(code, encode::cmp64_ri(Gpr::Rcx, 0));
                let jz_pos = code.len();
                emit(code, encode::jcc_rel8(CondCode::E, 0));
                let body_start = code.len();
                emit(code, encode::mov64_rm(Gpr::R11, MemoryOperand::base_disp(Gpr::Rsp, 8))); // hi
                emit(code, encode::neg64_r(Gpr::Rcx));
                emit(code, encode::add64_ri(Gpr::Rcx, width as i32));
                emit(code, encode::shl64_cl(Gpr::R11));
                emit(code, encode::or64_rr(Gpr::R10, Gpr::R11));
                code[jz_pos + 1] = (code.len() - body_start) as i8 as u8;
            }
            emit(code, encode::pop64_r(Gpr::R11));
            emit(code, encode::pop64_r(Gpr::R11));
            emit(code, encode::pop64_r(Gpr::Rcx));
            let res = normalize_subword_x86(code, Gpr::R10, Gpr::R10, node.ty, false);
            if dst != res {
                emit(code, encode::mov64_rr(dst, res));
            }
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::Rotl | ir::Opcode::Rotr => {
            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            let lhs_reg = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R10);
            if lhs_reg != Gpr::R10 {
                emit(code, encode::mov64_rr(Gpr::R10, lhs_reg));
            }
            emit(code, encode::mov64_rr(Gpr::R11, Gpr::Rcx));
            let rhs_reg = load_val_gpr(code, func, ra, ir::Value(node.args[1]), Gpr::Rcx);
            if rhs_reg != Gpr::Rcx {
                emit(code, encode::mov64_rr(Gpr::Rcx, rhs_reg));
            }
            match (node.op, node.ty) {
                (ir::Opcode::Rotl, ir::Type::I8)  => {
                    emit(code, encode::rol8_cl(Gpr::R10));
                    emit(code, encode::movzx32_r8(Gpr::R10, Gpr::R10));
                }
                (ir::Opcode::Rotl, ir::Type::I16) => {
                    emit(code, encode::rol16_cl(Gpr::R10));
                    emit(code, encode::movzx32_r16(Gpr::R10, Gpr::R10));
                }
                (ir::Opcode::Rotl, ir::Type::I32) => emit(code, encode::rol32_cl(Gpr::R10)),
                (ir::Opcode::Rotl, _)             => emit(code, encode::rol64_cl(Gpr::R10)),
                (_, ir::Type::I8)                 => {
                    emit(code, encode::ror8_cl(Gpr::R10));
                    emit(code, encode::movzx32_r8(Gpr::R10, Gpr::R10));
                }
                (_, ir::Type::I16)                => {
                    emit(code, encode::ror16_cl(Gpr::R10));
                    emit(code, encode::movzx32_r16(Gpr::R10, Gpr::R10));
                }
                (_, ir::Type::I32)                => emit(code, encode::ror32_cl(Gpr::R10)),
                (_, _)                            => emit(code, encode::ror64_cl(Gpr::R10)),
            }
            emit(code, encode::mov64_rr(Gpr::Rcx, Gpr::R11));
            if dst != Gpr::R10 {
                emit(code, encode::mov64_rr(dst, Gpr::R10));
            }
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::Clz if !target.has_feature(ir::X86Features::LZCNT) => {
            // Without LZCNT: `bits - 1 - bsr(x)`, with bsr(0) taken as -1.
            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            let src = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R10);
            let bits = zero_extend_to_r10(code, src, node.ty);
            emit(code, encode::bsr64_rr(Gpr::R11, Gpr::R10));
            emit(code, encode::mov64_ri32(Gpr::R10, -1)); // leaves the flags alone
            emit(code, encode::cmovcc64_rr(CondCode::E, Gpr::R11, Gpr::R10));
            emit(code, encode::mov32_ri(dst, bits - 1));
            emit(code, encode::sub64_rr(dst, Gpr::R11));
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::Ctz if !target.has_feature(ir::X86Features::BMI1) => {
            // Without TZCNT: `bsf(x)`, with bsf(0) taken as the width.
            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            let src = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R10);
            let bits = zero_extend_to_r10(code, src, node.ty);
            emit(code, encode::bsf64_rr(Gpr::R11, Gpr::R10));
            emit(code, encode::mov32_ri(Gpr::R10, bits)); // leaves the flags alone
            emit(code, encode::cmovcc64_rr(CondCode::E, Gpr::R11, Gpr::R10));
            emit(code, encode::mov64_rr(dst, Gpr::R11));
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::Popcnt if !target.has_feature(ir::X86Features::POPCNT) => {
            // Without POPCNT: the SWAR bit count on the zero-extended value. It needs a third
            // register for the 64-bit masks: `dst` if that isn't R10, else RCX saved around it.
            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            let src = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R10);
            zero_extend_to_r10(code, src, node.ty);
            let k = if dst != Gpr::R10 { dst } else { Gpr::Rcx };
            if k == Gpr::Rcx {
                emit(code, encode::push64_r(Gpr::Rcx));
            }
            let (x, t) = (Gpr::R10, Gpr::R11);
            // x -= (x >> 1) & 0x55..
            emit(code, encode::movabs64_ri64(k, 0x5555_5555_5555_5555));
            emit(code, encode::mov64_rr(t, x));
            emit(code, encode::shr64_ri(t, 1));
            emit(code, encode::and64_rr(t, k));
            emit(code, encode::sub64_rr(x, t));
            // x = (x & 0x33..) + ((x >> 2) & 0x33..)
            emit(code, encode::movabs64_ri64(k, 0x3333_3333_3333_3333));
            emit(code, encode::mov64_rr(t, x));
            emit(code, encode::and64_rr(t, k));
            emit(code, encode::shr64_ri(x, 2));
            emit(code, encode::and64_rr(x, k));
            emit(code, encode::add64_rr(x, t));
            // x = (x + (x >> 4)) & 0x0f..
            emit(code, encode::mov64_rr(t, x));
            emit(code, encode::shr64_ri(t, 4));
            emit(code, encode::add64_rr(x, t));
            emit(code, encode::movabs64_ri64(k, 0x0F0F_0F0F_0F0F_0F0F));
            emit(code, encode::and64_rr(x, k));
            // The byte sums add up in the top byte: (x * 0x01..) >> 56
            emit(code, encode::movabs64_ri64(k, 0x0101_0101_0101_0101));
            emit(code, encode::imul64_rr(x, k));
            emit(code, encode::shr64_ri(x, 56));
            if k == Gpr::Rcx {
                emit(code, encode::pop64_r(Gpr::Rcx));
            }
            if dst != x {
                emit(code, encode::mov64_rr(dst, x));
            }
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::Clz => {
            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            let src = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R10);
            match node.ty {
                ir::Type::I8 => {
                    emit(code, encode::movzx32_r8(Gpr::R10, src));
                    emit(code, encode::lzcnt32_rr(dst, Gpr::R10));
                    emit(code, encode::sub32_ri(dst, 24));
                }
                ir::Type::I16 => {
                    emit(code, encode::movzx32_r16(Gpr::R10, src));
                    emit(code, encode::lzcnt32_rr(dst, Gpr::R10));
                    emit(code, encode::sub32_ri(dst, 16));
                }
                ir::Type::I32 => emit(code, encode::lzcnt32_rr(dst, src)),
                _             => emit(code, encode::lzcnt64_rr(dst, src)),
            }
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::Ctz => {
            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            let src = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R10);
            match node.ty {
                ir::Type::I8 => {
                    emit(code, encode::movzx32_r8(Gpr::R10, src));
                    emit(code, encode::or32_ri(Gpr::R10, 0x100));
                    emit(code, encode::tzcnt32_rr(dst, Gpr::R10));
                }
                ir::Type::I16 => {
                    emit(code, encode::movzx32_r16(Gpr::R10, src));
                    emit(code, encode::or32_ri(Gpr::R10, 0x1_0000));
                    emit(code, encode::tzcnt32_rr(dst, Gpr::R10));
                }
                ir::Type::I32 => emit(code, encode::tzcnt32_rr(dst, src)),
                _             => emit(code, encode::tzcnt64_rr(dst, src)),
            }
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::Popcnt => {
            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            let src = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R10);
            match node.ty {
                ir::Type::I8 => {
                    emit(code, encode::movzx32_r8(Gpr::R10, src));
                    emit(code, encode::popcnt32_rr(dst, Gpr::R10));
                }
                ir::Type::I16 => {
                    emit(code, encode::movzx32_r16(Gpr::R10, src));
                    emit(code, encode::popcnt32_rr(dst, Gpr::R10));
                }
                ir::Type::I32 => emit(code, encode::popcnt32_rr(dst, src)),
                _             => emit(code, encode::popcnt64_rr(dst, src)),
            }
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::ByteSwap => {
            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            let src = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R10);
            match node.ty {
                ir::Type::I8 => emit(code, encode::movzx32_r8(dst, src)),
                ir::Type::I16 => {
                    emit(code, encode::movzx32_r16(dst, src));
                    emit(code, encode::rol16_ri(dst, 8));
                    emit(code, encode::movzx32_r16(dst, dst));
                }
                ir::Type::I32 => {
                    if dst != src {
                        emit(code, encode::mov32_rr(dst, src));
                    }
                    emit(code, encode::bswap32_r(dst));
                }
                _ => {
                    if dst != src {
                        emit(code, encode::mov64_rr(dst, src));
                    }
                    emit(code, encode::bswap64_r(dst));
                }
            }
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::BitReverse => {
            let src = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R10);
            if src != Gpr::R10 {
                emit(code, encode::mov64_rr(Gpr::R10, src));
            }
            let bits = match node.ty {
                ir::Type::I8  => 8,
                ir::Type::I16 => 16,
                ir::Type::I32 => 32,
                _             => 64,
            };
            emit(code, encode::push64_r(Gpr::Rax));
            emit(code, encode::push64_r(Gpr::Rcx));
            emit(code, encode::xor32_rr(Gpr::R11, Gpr::R11));
            emit(code, encode::mov32_ri(Gpr::Rcx, bits));
            let loop_top = code.len();
            emit(code, encode::mov64_rr(Gpr::Rax, Gpr::R10));
            emit(code, encode::and32_ri(Gpr::Rax, 1));
            emit(code, encode::shl64_ri(Gpr::R11, 1));
            emit(code, encode::or64_rr(Gpr::R11, Gpr::Rax));
            emit(code, encode::shr64_ri(Gpr::R10, 1));
            emit(code, encode::sub32_ri(Gpr::Rcx, 1));
            let back_rel = (loop_top as isize - (code.len() as isize + 2)) as i8;
            emit(code, encode::jcc_rel8(CondCode::NE, back_rel));
            emit(code, encode::pop64_r(Gpr::Rcx));
            emit(code, encode::pop64_r(Gpr::Rax));
            let dst = dst_gpr(ra, inst_val, Gpr::R11);
            if dst != Gpr::R11 {
                emit(code, encode::mov64_rr(dst, Gpr::R11));
            }
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::ICmp => {
            // Standalone ICmp (not folded into `BrIf` or `Select`):
            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            let cc = emit_icmp_flags(code, func, ra, &node);
            emit(code, encode::setcc8_r(cc, dst));
            emit(code, encode::movzx32_r8(dst, dst));
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::Select => {
            let cond_val = func.aux_value(&node);
            let cond_node = func.insts[cond_val.index()];

            if matches!(node.ty, ir::Type::F32 | ir::Type::F64) {
                let t_xmm = load_val_xmm(
                    code,
                    func,
                    ra,
                    ir::Value(node.args[0]),
                    fp_scratch0,
                    Gpr::R10,
                );
                let f_xmm = load_val_xmm(
                    code,
                    func,
                    ra,
                    ir::Value(node.args[1]),
                    fp_scratch1,
                    Gpr::R11,
                );
                let cc = if folded[cond_val.index()] && cond_node.op == ir::Opcode::ICmp {
                    emit_icmp_flags(code, func, ra, &cond_node)
                } else {
                    let cond_reg = load_val_gpr(code, func, ra, cond_val, Gpr::R10);
                    emit(code, encode::test32_rr(cond_reg, cond_reg));
                    CondCode::NE
                };
                emit(code, encode::movq_r64_xmm(Gpr::R10, f_xmm));
                emit(code, encode::movq_r64_xmm(Gpr::R11, t_xmm));
                emit(code, encode::cmovcc64_rr(cc, Gpr::R10, Gpr::R11));
                let dst = dst_xmm(ra, inst_val, fp_scratch0);
                emit(code, encode::movq_xmm_r64(dst, Gpr::R10));
                commit_dst_xmm(code, func, ra, inst_val, dst);
            } else {
                let cc = if folded[cond_val.index()] && cond_node.op == ir::Opcode::ICmp {
                    emit_icmp_flags(code, func, ra, &cond_node)
                } else {
                    let cond_reg = load_val_gpr(code, func, ra, cond_val, Gpr::R10);
                    emit(code, encode::test32_rr(cond_reg, cond_reg));
                    CondCode::NE
                };
                let dst = dst_gpr(ra, inst_val, Gpr::R10);
                let if_true = load_val_gpr_preserve_flags(code, func, ra, ir::Value(node.args[0]), Gpr::R10);
                let if_false = load_val_gpr_preserve_flags(code, func, ra, ir::Value(node.args[1]), Gpr::R11);

                if dst == if_true {
                    // `dst` already holds `if_true` -> conditionally overwrite with `if_false` when `!cc`!
                    emit(code, encode::cmovcc64_rr(cc.invert(), dst, if_false));
                } else {
                    if dst != if_false {
                        emit(code, encode::mov64_rr(dst, if_false));
                    }
                    emit(code, encode::cmovcc64_rr(cc, dst, if_true));
                }
                commit_dst_gpr(code, ra, inst_val, dst);
            }
        }

        ir::Opcode::Clmul => {
            let lhs_r = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R10);
            let lhs = normalize_subword_x86(code, Gpr::R10, lhs_r, node.ty, false);
            let rhs_r = load_val_gpr(code, func, ra, ir::Value(node.args[1]), Gpr::R11);
            let rhs = normalize_subword_x86(code, Gpr::R11, rhs_r, node.ty, false);
            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            if target.has_feature(ir::X86Features::PCLMUL) {
                // Hardware GF(2) carry-less multiply via `PCLMULQDQ`!
                emit(code, encode::movq_xmm_r64(fp_scratch0, lhs));
                emit(code, encode::movq_xmm_r64(fp_scratch1, rhs));
                emit(code, encode::pclmulqdq_rri(fp_scratch0, fp_scratch1, 0));
                emit(code, encode::movq_r64_xmm(Gpr::R10, fp_scratch0));
                let res = normalize_subword_x86(code, Gpr::R10, Gpr::R10, node.ty, false);
                if dst != res {
                    emit(code, encode::mov64_rr(dst, res));
                }
                commit_dst_gpr(code, ra, inst_val, dst);
                return;
            }
            // Stack slots: [RSP+0]=acc, [RSP+8]=b, [RSP+16]=a
            emit(code, encode::push64_r(lhs));
            emit(code, encode::push64_r(rhs));
            emit_materialize_const(code, Gpr::R10, 0);
            emit(code, encode::push64_r(Gpr::R10));

            let loop_top = code.len();
            emit(code, encode::mov64_rm(Gpr::R11, MemoryOperand::base_disp(Gpr::Rsp, 8))); // b
            emit(code, encode::cmp64_ri(Gpr::R11, 0));
            let jz_done = code.len();
            emit(code, encode::jcc_rel8(CondCode::E, 0));
            let done_base = code.len();
            emit(code, encode::mov64_rm(Gpr::R10, MemoryOperand::base_disp(Gpr::Rsp, 16))); // a
            emit(code, encode::and32_ri(Gpr::R11, 1));
            emit(code, encode::cmp64_ri(Gpr::R11, 0));
            let jz_skip = code.len();
            emit(code, encode::jcc_rel8(CondCode::E, 0));
            let skip_base = code.len();
            emit(code, encode::mov64_rm(Gpr::R11, MemoryOperand::base_disp(Gpr::Rsp, 0))); // acc
            emit(code, encode::xor64_rr(Gpr::R11, Gpr::R10));
            emit(code, encode::mov64_mr(MemoryOperand::base_disp(Gpr::Rsp, 0), Gpr::R11));
            code[jz_skip + 1] = (code.len() - skip_base) as i8 as u8;

            emit(code, encode::shl64_ri(Gpr::R10, 1));
            emit(code, encode::mov64_mr(MemoryOperand::base_disp(Gpr::Rsp, 16), Gpr::R10));
            emit(code, encode::mov64_rm(Gpr::R11, MemoryOperand::base_disp(Gpr::Rsp, 8)));
            emit(code, encode::shr64_ri(Gpr::R11, 1));
            emit(code, encode::mov64_mr(MemoryOperand::base_disp(Gpr::Rsp, 8), Gpr::R11));
            let back_rel = (loop_top as i32) - ((code.len() + 5) as i32);
            emit(code, encode::jmp_rel32(back_rel));

            code[jz_done + 1] = (code.len() - done_base) as i8 as u8;
            emit(code, encode::pop64_r(Gpr::R10)); // acc
            emit(code, encode::add64_ri(Gpr::Rsp, 16));
            let res = normalize_subword_x86(code, Gpr::R10, Gpr::R10, node.ty, false);
            if dst != res {
                emit(code, encode::mov64_rr(dst, res));
            }
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        _ => unreachable!("unexpected opcode in lower_bitops"),
    }
}

/// Copies `src` into R10, zero-extended from `ty` to 64 bits, and returns `ty`'s width.
fn zero_extend_to_r10(code: &mut Vec<u8>, src: Gpr, ty: ir::Type) -> i32 {
    match ty {
        ir::Type::I1 => {
            emit(code, encode::movzx32_r8(Gpr::R10, src));
            emit(code, encode::and64_ri(Gpr::R10, 1));
            1
        }
        ir::Type::I8 => {
            emit(code, encode::movzx32_r8(Gpr::R10, src));
            8
        }
        ir::Type::I16 => {
            emit(code, encode::movzx32_r16(Gpr::R10, src));
            16
        }
        ir::Type::I32 => {
            emit(code, encode::mov32_rr(Gpr::R10, src));
            32
        }
        _ => {
            if src != Gpr::R10 {
                emit(code, encode::mov64_rr(Gpr::R10, src));
            }
            64
        }
    }
}
