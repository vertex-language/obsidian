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
        ir::Opcode::Const => {
            if matches!(node.ty, ir::Type::F32 | ir::Type::F64) {
                let dst = dst_xmm(ra, inst_val, fp_scratch0);
                let bits = func.const_bits(inst_val).unwrap_or(0);
                if bits == 0 {
                    emit(code, encode::xorps_rr(dst, dst));
                } else if node.ty == ir::Type::F32 {
                    emit_materialize_const(code, Gpr::R10, (bits as u32) as i64);
                    emit(code, encode::movd_xmm_r32(dst, Gpr::R10));
                } else {
                    emit_materialize_const(code, Gpr::R10, bits as i64);
                    emit(code, encode::movq_xmm_r64(dst, Gpr::R10));
                }
                commit_dst_xmm(code, func, ra, inst_val, dst);
            } else {
                let dst = dst_gpr(ra, inst_val, Gpr::R10);
                let bits = func.const_bits(inst_val).unwrap_or(0) as i64;
                emit_materialize_const(code, dst, bits);
                commit_dst_gpr(code, ra, inst_val, dst);
            }
        }

        ir::Opcode::PtrAdd | ir::Opcode::Add => {
            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            let lhs = ir::Value(node.args[0]);

            if node.has_inline_imm1() {
                let imm = node.inline_imm1();
                // If `lhs` is a `StackSlot`, fold `SP + slot_off + imm` into a single `LEA`!
                if func.insts[lhs.index()].op == ir::Opcode::StackSlot {
                    let sp_off = ra.stack_slot_sp_offset(lhs).unwrap_or(0) + imm;
                    emit(
                        code,
                        encode::lea64(dst, frame_mem(ra, sp_off, 0)),
                    );
                } else {
                    let lhs_reg = load_val_gpr(code, func, ra, lhs, Gpr::R10);
                    if dst == lhs_reg {
                        emit(code, encode::add64_ri(dst, imm));
                    } else {
                        // Non-destructive 3-operand addition via `LEA dst, [lhs + imm]`!
                        emit(
                            code,
                            encode::lea64(dst, MemoryOperand::base_disp(lhs_reg, imm)),
                        );
                    }
                }
            } else {
                let lhs_reg = load_val_gpr(code, func, ra, lhs, Gpr::R10);
                let rhs = ir::Value(node.args[1]);
                // Check if `rhs` is a single-use `shl idx, 1|2|3` folded into `LEA`:
                if let Some((idx_reg, scale)) =
                    try_extract_scaled_index(code, func, ra, rhs, Gpr::R11)
                {
                    emit(
                        code,
                        encode::lea64(
                            dst,
                            MemoryOperand::base_index_disp(lhs_reg, idx_reg, scale, 0),
                        ),
                    );
                } else {
                    let rhs_reg = load_val_gpr(code, func, ra, rhs, Gpr::R11);
                    if dst == lhs_reg {
                        emit(code, encode::add64_rr(dst, rhs_reg));
                    } else if dst == rhs_reg {
                        emit(code, encode::add64_rr(dst, lhs_reg));
                    } else {
                        // Non-destructive 3-operand register add via `LEA dst, [lhs + rhs]`!
                        emit(
                            code,
                            encode::lea64(
                                dst,
                                MemoryOperand::base_index_disp(lhs_reg, rhs_reg, Scale::S1, 0),
                            ),
                        );
                    }
                }
            }
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::Sub | ir::Opcode::PtrDiff => {
            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            let lhs_reg = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R10);
            if node.has_inline_imm1() {
                let imm = node.inline_imm1();
                if dst == lhs_reg {
                    emit(code, encode::sub64_ri(dst, imm));
                } else {
                    emit(
                        code,
                        encode::lea64(dst, MemoryOperand::base_disp(lhs_reg, -imm)),
                    );
                }
            } else {
                let rhs_reg = load_val_gpr(code, func, ra, ir::Value(node.args[1]), Gpr::R11);
                if dst == lhs_reg {
                    emit(code, encode::sub64_rr(dst, rhs_reg));
                } else if dst != rhs_reg {
                    emit(code, encode::mov64_rr(dst, lhs_reg));
                    emit(code, encode::sub64_rr(dst, rhs_reg));
                } else {
                    // `dst == rhs_reg` and `lhs_reg != rhs_reg`:
                    emit(code, encode::sub64_rr(dst, lhs_reg));
                    emit(code, encode::xor64_ri(dst, -1));
                    emit(code, encode::add64_ri(dst, 1));
                }
            }
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::Mul => {
            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            let lhs_reg = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R10);
            let rhs_reg = load_val_gpr(code, func, ra, ir::Value(node.args[1]), Gpr::R11);
            if dst == lhs_reg {
                emit(code, encode::imul64_rr(dst, rhs_reg));
            } else if dst == rhs_reg {
                emit(code, encode::imul64_rr(dst, lhs_reg));
            } else {
                emit(code, encode::mov64_rr(dst, lhs_reg));
                emit(code, encode::imul64_rr(dst, rhs_reg));
            }
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::Neg => {
            if node.ty == ir::Type::F32 {
                let src = load_val_xmm(
                    code,
                    func,
                    ra,
                    ir::Value(node.args[0]),
                    fp_scratch0,
                    Gpr::R10,
                );
                emit(code, encode::movd_r32_xmm(Gpr::R10, src));
                emit(code, encode::xor32_ri(Gpr::R10, 0x8000_0000u32 as i32));
                let dst = dst_xmm(ra, inst_val, fp_scratch0);
                emit(code, encode::movd_xmm_r32(dst, Gpr::R10));
                commit_dst_xmm(code, func, ra, inst_val, dst);
            } else if node.ty == ir::Type::F64 {
                let src = load_val_xmm(
                    code,
                    func,
                    ra,
                    ir::Value(node.args[0]),
                    fp_scratch0,
                    Gpr::R10,
                );
                emit(code, encode::movq_r64_xmm(Gpr::R10, src));
                emit_materialize_const(code, Gpr::R11, i64::MIN);
                emit(code, encode::xor64_rr(Gpr::R10, Gpr::R11));
                let dst = dst_xmm(ra, inst_val, fp_scratch0);
                emit(code, encode::movq_xmm_r64(dst, Gpr::R10));
                commit_dst_xmm(code, func, ra, inst_val, dst);
            } else {
                let dst = dst_gpr(ra, inst_val, Gpr::R10);
                let src = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R10);
                if dst != src {
                    emit(code, encode::mov64_rr(dst, src));
                }
                if node.ty == ir::Type::I32 {
                    emit(code, encode::neg32_r(dst));
                } else {
                    emit(code, encode::neg64_r(dst));
                }
                commit_dst_gpr(code, ra, inst_val, dst);
            }
        }

        ir::Opcode::Abs => {
            if node.ty == ir::Type::F32 {
                let src = load_val_xmm(
                    code,
                    func,
                    ra,
                    ir::Value(node.args[0]),
                    fp_scratch0,
                    Gpr::R10,
                );
                emit(code, encode::movd_r32_xmm(Gpr::R10, src));
                emit(code, encode::and32_ri(Gpr::R10, 0x7FFF_FFFFu32 as i32));
                let dst = dst_xmm(ra, inst_val, fp_scratch0);
                emit(code, encode::movd_xmm_r32(dst, Gpr::R10));
                commit_dst_xmm(code, func, ra, inst_val, dst);
            } else if node.ty == ir::Type::F64 {
                let src = load_val_xmm(
                    code,
                    func,
                    ra,
                    ir::Value(node.args[0]),
                    fp_scratch0,
                    Gpr::R10,
                );
                emit(code, encode::movq_r64_xmm(Gpr::R10, src));
                emit_materialize_const(code, Gpr::R11, i64::MAX);
                emit(code, encode::and64_rr(Gpr::R10, Gpr::R11));
                let dst = dst_xmm(ra, inst_val, fp_scratch0);
                emit(code, encode::movq_xmm_r64(dst, Gpr::R10));
                commit_dst_xmm(code, func, ra, inst_val, dst);
            } else {
                let src_raw =
                    load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R10);
                let src_norm =
                    normalize_subword_x86(code, Gpr::R10, src_raw, node.ty, true);
                if src_norm != Gpr::R10 {
                    emit(code, encode::mov64_rr(Gpr::R10, src_norm));
                }
                emit(code, encode::mov64_rr(Gpr::R11, Gpr::R10));
                emit(code, encode::neg64_r(Gpr::R11));
                emit(code, encode::test64_rr(Gpr::R10, Gpr::R10));
                emit(code, encode::cmovcc64_rr(CondCode::L, Gpr::R10, Gpr::R11));
                let dst = dst_gpr(ra, inst_val, Gpr::R10);
                if dst != Gpr::R10 {
                    emit(code, encode::mov64_rr(dst, Gpr::R10));
                }
                commit_dst_gpr(code, ra, inst_val, dst);
            }
        }

        ir::Opcode::DivS
        | ir::Opcode::DivU
        | ir::Opcode::RemS
        | ir::Opcode::RemU
        | ir::Opcode::DivRemS
        | ir::Opcode::DivRemU => {
            let lhs_reg = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R10);
            if lhs_reg != Gpr::R10 {
                emit(code, encode::mov64_rr(Gpr::R10, lhs_reg));
            }
            let rhs_reg = load_val_gpr(code, func, ra, ir::Value(node.args[1]), Gpr::R11);
            if rhs_reg != Gpr::R11 {
                emit(code, encode::mov64_rr(Gpr::R11, rhs_reg));
            }
            emit(code, encode::push64_r(Gpr::Rax));
            emit(code, encode::push64_r(Gpr::Rdx));
            emit(code, encode::mov64_rr(Gpr::Rax, Gpr::R10));

            let is_signed = matches!(
                node.op,
                ir::Opcode::DivS | ir::Opcode::RemS | ir::Opcode::DivRemS
            );
            if is_signed {
                match node.ty {
                    ir::Type::I8 => {
                        emit(code, encode::movsx64_r8(Gpr::Rax, Gpr::Rax));
                        emit(code, encode::movsx64_r8(Gpr::R11, Gpr::R11));
                        emit(code, encode::cqo());
                        emit(code, encode::idiv64_r(Gpr::R11));
                    }
                    ir::Type::I16 => {
                        emit(code, encode::movsx64_r16(Gpr::Rax, Gpr::Rax));
                        emit(code, encode::movsx64_r16(Gpr::R11, Gpr::R11));
                        emit(code, encode::cqo());
                        emit(code, encode::idiv64_r(Gpr::R11));
                    }
                    ir::Type::I32 => {
                        emit(code, encode::cdq());
                        emit(code, encode::idiv32_r(Gpr::R11));
                    }
                    _ => {
                        emit(code, encode::cqo());
                        emit(code, encode::idiv64_r(Gpr::R11));
                    }
                }
            } else {
                emit(code, encode::xor32_rr(Gpr::Rdx, Gpr::Rdx));
                match node.ty {
                    ir::Type::I8 => {
                        emit(code, encode::movzx32_r8(Gpr::Rax, Gpr::Rax));
                        emit(code, encode::movzx32_r8(Gpr::R11, Gpr::R11));
                        emit(code, encode::div32_r(Gpr::R11));
                    }
                    ir::Type::I16 => {
                        emit(code, encode::movzx32_r16(Gpr::Rax, Gpr::Rax));
                        emit(code, encode::movzx32_r16(Gpr::R11, Gpr::R11));
                        emit(code, encode::div32_r(Gpr::R11));
                    }
                    ir::Type::I32 => {
                        emit(code, encode::div32_r(Gpr::R11));
                    }
                    _ => {
                        emit(code, encode::div64_r(Gpr::R11));
                    }
                }
            }

            match node.op {
                ir::Opcode::DivS | ir::Opcode::DivU => {
                    emit(code, encode::mov64_rr(Gpr::R10, Gpr::Rax));
                }
                ir::Opcode::RemS | ir::Opcode::RemU => {
                    emit(code, encode::mov64_rr(Gpr::R10, Gpr::Rdx));
                }
                _ => {
                    emit(code, encode::mov64_rr(Gpr::R10, Gpr::Rax));
                    emit(code, encode::mov64_rr(Gpr::R11, Gpr::Rdx));
                }
            }

            emit(code, encode::pop64_r(Gpr::Rdx));
            emit(code, encode::pop64_r(Gpr::Rax));

            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            if dst != Gpr::R10 {
                emit(code, encode::mov64_rr(dst, Gpr::R10));
            }
            commit_dst_gpr(code, ra, inst_val, dst);

            if node.has_second_result() {
                let res2_val = ir::Value(inst_val.0 + 1);
                let dst2 = dst_gpr(ra, res2_val, Gpr::R11);
                if dst2 != Gpr::R11 {
                    emit(code, encode::mov64_rr(dst2, Gpr::R11));
                }
                commit_dst_gpr(code, ra, res2_val, dst2);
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
            let lhs_raw = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R10);
            let lhs = normalize_subword_x86(code, Gpr::R10, lhs_raw, node.ty, is_signed);
            if lhs != Gpr::R10 {
                emit(code, encode::mov64_rr(Gpr::R10, lhs));
            }
            let rhs_raw = load_val_gpr(code, func, ra, ir::Value(node.args[1]), Gpr::R11);
            let rhs = normalize_subword_x86(code, Gpr::R11, rhs_raw, node.ty, is_signed);
            match node.op {
                ir::Opcode::AddOvfS | ir::Opcode::AddOvfU => emit(code, encode::add64_rr(Gpr::R10, rhs)),
                ir::Opcode::SubOvfS | ir::Opcode::SubOvfU => emit(code, encode::sub64_rr(Gpr::R10, rhs)),
                _ => emit(code, encode::imul64_rr(Gpr::R10, rhs)),
            }
            let ext = normalize_subword_x86(code, Gpr::R11, Gpr::R10, node.ty, is_signed);
            emit(code, encode::cmp64_rr(Gpr::R10, ext));
            emit(code, encode::setcc8_r(CondCode::NE, Gpr::R11));
            emit(code, encode::movzx32_r8(Gpr::R11, Gpr::R11));

            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            if dst != Gpr::R10 {
                emit(code, encode::mov64_rr(dst, Gpr::R10));
            }
            commit_dst_gpr(code, ra, inst_val, dst);

            let res2_val = ir::Value(inst_val.0 + 1);
            let dst2 = dst_gpr(ra, res2_val, Gpr::R11);
            if dst2 != Gpr::R11 {
                emit(code, encode::mov64_rr(dst2, Gpr::R11));
            }
            commit_dst_gpr(code, ra, res2_val, dst2);
        }

        ir::Opcode::AddOvfS
        | ir::Opcode::AddOvfU
        | ir::Opcode::SubOvfS
        | ir::Opcode::SubOvfU => {
            let lhs_reg = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R10);
            if lhs_reg != Gpr::R10 {
                emit(code, encode::mov64_rr(Gpr::R10, lhs_reg));
            }
            let rhs_reg = load_val_gpr(code, func, ra, ir::Value(node.args[1]), Gpr::R11);
            let is_add = matches!(node.op, ir::Opcode::AddOvfS | ir::Opcode::AddOvfU);
            let is_signed = matches!(node.op, ir::Opcode::AddOvfS | ir::Opcode::SubOvfS);

            if node.ty == ir::Type::I32 {
                if is_add {
                    emit(code, encode::add32_rr(Gpr::R10, rhs_reg));
                } else {
                    emit(code, encode::sub32_rr(Gpr::R10, rhs_reg));
                }
            } else if is_add {
                emit(code, encode::add64_rr(Gpr::R10, rhs_reg));
            } else {
                emit(code, encode::sub64_rr(Gpr::R10, rhs_reg));
            }

            let ovf_cc = if is_signed { CondCode::O } else { CondCode::B };
            emit(code, encode::setcc8_r(ovf_cc, Gpr::R11));
            emit(code, encode::movzx32_r8(Gpr::R11, Gpr::R11));

            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            if dst != Gpr::R10 {
                emit(code, encode::mov64_rr(dst, Gpr::R10));
            }
            commit_dst_gpr(code, ra, inst_val, dst);

            let res2_val = ir::Value(inst_val.0 + 1);
            let dst2 = dst_gpr(ra, res2_val, Gpr::R11);
            if dst2 != Gpr::R11 {
                emit(code, encode::mov64_rr(dst2, Gpr::R11));
            }
            commit_dst_gpr(code, ra, res2_val, dst2);
        }

        ir::Opcode::MulOvfS
        | ir::Opcode::MulOvfU
        | ir::Opcode::MulWideS
        | ir::Opcode::MulWideU => {
            let lhs_reg = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R10);
            if lhs_reg != Gpr::R10 {
                emit(code, encode::mov64_rr(Gpr::R10, lhs_reg));
            }
            let rhs_reg = load_val_gpr(code, func, ra, ir::Value(node.args[1]), Gpr::R11);
            if rhs_reg != Gpr::R11 {
                emit(code, encode::mov64_rr(Gpr::R11, rhs_reg));
            }
            emit(code, encode::push64_r(Gpr::Rax));
            emit(code, encode::push64_r(Gpr::Rdx));
            emit(code, encode::mov64_rr(Gpr::Rax, Gpr::R10));

            match node.op {
                ir::Opcode::MulOvfS => {
                    if node.ty == ir::Type::I32 {
                        emit(code, encode::imul32_r(Gpr::R11));
                    } else {
                        emit(code, encode::imul64_r(Gpr::R11));
                    }
                    emit(code, encode::mov64_rr(Gpr::R10, Gpr::Rax));
                    emit(code, encode::setcc8_r(CondCode::O, Gpr::R11));
                    emit(code, encode::movzx32_r8(Gpr::R11, Gpr::R11));
                }
                ir::Opcode::MulOvfU => {
                    if node.ty == ir::Type::I32 {
                        emit(code, encode::mul32_r(Gpr::R11));
                    } else {
                        emit(code, encode::mul64_r(Gpr::R11));
                    }
                    emit(code, encode::mov64_rr(Gpr::R10, Gpr::Rax));
                    emit(code, encode::setcc8_r(CondCode::B, Gpr::R11));
                    emit(code, encode::movzx32_r8(Gpr::R11, Gpr::R11));
                }
                ir::Opcode::MulWideS => {
                    emit(code, encode::imul64_r(Gpr::R11));
                    emit(code, encode::mov64_rr(Gpr::R10, Gpr::Rax));
                    emit(code, encode::mov64_rr(Gpr::R11, Gpr::Rdx));
                }
                _ => {
                    emit(code, encode::mul64_r(Gpr::R11));
                    emit(code, encode::mov64_rr(Gpr::R10, Gpr::Rax));
                    emit(code, encode::mov64_rr(Gpr::R11, Gpr::Rdx));
                }
            }

            emit(code, encode::pop64_r(Gpr::Rdx));
            emit(code, encode::pop64_r(Gpr::Rax));

            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            if dst != Gpr::R10 {
                emit(code, encode::mov64_rr(dst, Gpr::R10));
            }
            commit_dst_gpr(code, ra, inst_val, dst);

            let res2_val = ir::Value(inst_val.0 + 1);
            let dst2 = dst_gpr(ra, res2_val, Gpr::R11);
            if dst2 != Gpr::R11 {
                emit(code, encode::mov64_rr(dst2, Gpr::R11));
            }
            commit_dst_gpr(code, ra, res2_val, dst2);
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
            let lhs_raw = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R10);
            let lhs = normalize_subword_x86(code, Gpr::R10, lhs_raw, node.ty, is_signed);
            let rhs_raw = load_val_gpr(code, func, ra, ir::Value(node.args[1]), Gpr::R11);
            let rhs = normalize_subword_x86(code, Gpr::R11, rhs_raw, node.ty, is_signed);
            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            if lhs != Gpr::R10 {
                emit(code, encode::mov64_rr(Gpr::R10, lhs));
            }

            if bits == 64 {
                if is_sub {
                    emit(code, encode::sub64_rr(Gpr::R10, rhs));
                } else {
                    emit(code, encode::add64_rr(Gpr::R10, rhs));
                }
                if is_signed {
                    // `jno +skip` over clamp sequence so flags are checked immediately:
                    let jcc_pos = code.len();
                    emit(code, encode::jcc_rel8(CondCode::NO, 0));
                    let body_start = code.len();
                    emit(code, encode::mov64_rr(Gpr::R11, Gpr::R10));
                    emit(code, encode::sar64_ri(Gpr::R11, 63));
                    emit_materialize_const(code, Gpr::R10, i64::MIN);
                    emit(code, encode::xor64_rr(Gpr::R10, Gpr::R11));
                    let skip = (code.len() - body_start) as i8;
                    code[jcc_pos + 1] = skip as u8;
                } else {
                    // CF is the borrow (sub) or carry (add). `sbb r11, r11` turns it into a mask
                    // (all ones when set) without another flag-setting instruction in between,
                    // which a materialized constant (`xor r11, r11`) would be.
                    emit(code, encode::sbb64_rr(Gpr::R11, Gpr::R11));
                    if is_sub {
                        emit(code, encode::not64_r(Gpr::R11));
                        emit(code, encode::and64_rr(Gpr::R10, Gpr::R11));
                    } else {
                        emit(code, encode::or64_rr(Gpr::R10, Gpr::R11));
                    }
                }
            } else {
                if is_sub {
                    emit(code, encode::sub64_rr(Gpr::R10, rhs));
                } else {
                    emit(code, encode::add64_rr(Gpr::R10, rhs));
                }
                if is_signed {
                    let max_s = (1i64 << (bits - 1)) - 1;
                    let min_s = -(1i64 << (bits - 1));
                    emit_materialize_const(code, Gpr::R11, max_s);
                    emit(code, encode::cmp64_rr(Gpr::R10, Gpr::R11));
                    emit(code, encode::cmovcc64_rr(CondCode::G, Gpr::R10, Gpr::R11));
                    emit_materialize_const(code, Gpr::R11, min_s);
                    emit(code, encode::cmp64_rr(Gpr::R10, Gpr::R11));
                    emit(code, encode::cmovcc64_rr(CondCode::L, Gpr::R10, Gpr::R11));
                } else if is_sub {
                    emit_materialize_const(code, Gpr::R11, 0);
                    emit(code, encode::cmp64_ri(Gpr::R10, 0));
                    emit(code, encode::cmovcc64_rr(CondCode::L, Gpr::R10, Gpr::R11));
                } else {
                    let max_u = ((1u64 << bits) - 1) as i64;
                    emit_materialize_const(code, Gpr::R11, max_u);
                    emit(code, encode::cmp64_rr(Gpr::R10, Gpr::R11));
                    emit(code, encode::cmovcc64_rr(CondCode::A, Gpr::R10, Gpr::R11));
                }
            }
            if dst != Gpr::R10 {
                emit(code, encode::mov64_rr(dst, Gpr::R10));
            }
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::AddCarry | ir::Opcode::SubBorrow => {
            let is_sub = node.op == ir::Opcode::SubBorrow;
            let bits: u32 = match node.ty {
                ir::Type::I1 | ir::Type::I8 => 8,
                ir::Type::I16 => 16,
                ir::Type::I32 => 32,
                _ => 64,
            };
            let lhs_r = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R10);
            let lhs = normalize_subword_x86(code, Gpr::R10, lhs_r, node.ty, false);
            let rhs_r = load_val_gpr(code, func, ra, ir::Value(node.args[1]), Gpr::R11);
            let rhs = normalize_subword_x86(code, Gpr::R11, rhs_r, node.ty, false);
            let carry_val = func.aux_value(&node);
            let res_dst = dst_gpr(ra, inst_val, Gpr::R10);
            let carry_proj = ir::Value(inst_val.0 + 1);
            let carry_dst = dst_gpr(ra, carry_proj, Gpr::R11);

            emit(code, encode::push64_r(lhs));
            emit(code, encode::push64_r(rhs));
            let cin_r = if let Some(r) = ra.loc(carry_val).as_x86_gpr() {
                r
            } else if func.insts[carry_val.index()].op == ir::Opcode::Const {
                emit_materialize_const(code, Gpr::R10, func.const_bits(carry_val).unwrap_or(0) as i64);
                Gpr::R10
            } else if let Some(sp_off) = ra.spill_sp_offset(carry_val) {
                emit(code, encode::mov64_rm(Gpr::R10, frame_mem(ra, sp_off, 16)));
                Gpr::R10
            } else {
                emit_materialize_const(code, Gpr::R10, 0);
                Gpr::R10
            };
            if cin_r != Gpr::R10 {
                emit(code, encode::mov64_rr(Gpr::R10, cin_r));
            }
            emit(code, encode::and32_ri(Gpr::R10, 1));
            if bits == 64 {
                // `neg r10` sets CF=1 iff (cin & 1) != 0!
                emit(code, encode::neg64_r(Gpr::R10));
                emit(code, encode::pop64_r(Gpr::R11)); // rhs (preserves CF!)
                emit(code, encode::pop64_r(Gpr::R10)); // lhs (preserves CF!)
                if is_sub {
                    emit(code, encode::sbb64_rr(Gpr::R10, Gpr::R11));
                } else {
                    emit(code, encode::adc64_rr(Gpr::R10, Gpr::R11));
                }
                emit(code, encode::setcc8_r(CondCode::B, Gpr::R11));
                emit(code, encode::and32_ri(Gpr::R11, 1));
            } else {
                emit(code, encode::pop64_r(Gpr::R11)); // rhs
                if is_sub {
                    emit(code, encode::add64_rr(Gpr::R11, Gpr::R10)); // rhs + bin
                    emit(code, encode::pop64_r(Gpr::R10)); // lhs
                    emit(code, encode::sub64_rr(Gpr::R10, Gpr::R11)); // lhs - (rhs + bin)
                } else {
                    emit(code, encode::add64_rr(Gpr::R11, Gpr::R10)); // rhs + cin
                    emit(code, encode::pop64_r(Gpr::R10)); // lhs
                    emit(code, encode::add64_rr(Gpr::R10, Gpr::R11)); // lhs + rhs + cin
                }
                emit(code, encode::mov64_rr(Gpr::R11, Gpr::R10));
                emit(code, encode::shr64_ri(Gpr::R11, bits as u8));
                emit(code, encode::and32_ri(Gpr::R11, 1));
                let _ = normalize_subword_x86(code, Gpr::R10, Gpr::R10, node.ty, false);
            }
            if res_dst != Gpr::R10 {
                emit(code, encode::mov64_rr(res_dst, Gpr::R10));
            }
            commit_dst_gpr(code, ra, inst_val, res_dst);
            if carry_dst != Gpr::R11 {
                emit(code, encode::mov64_rr(carry_dst, Gpr::R11));
            }
            commit_dst_gpr(code, ra, carry_proj, carry_dst);
        }

        _ => unreachable!("unexpected opcode in lower_alu"),
    }
}
