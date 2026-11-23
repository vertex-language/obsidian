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
        ir::Opcode::AtomicLoad => {
            let ptr_val = ir::Value(node.args[0]);
            if node.ty == ir::Type::I128 {
                let ptr_reg = load_val_gpr(code, func, ra, ptr_val, Gpr::R10);
                if ptr_reg != Gpr::R10 {
                    emit(code, encode::mov64_rr(Gpr::R10, ptr_reg));
                }
                emit(code, encode::push64_r(Gpr::Rax));
                emit(code, encode::push64_r(Gpr::Rdx));
                emit(code, encode::push64_r(Gpr::Rbx));
                emit(code, encode::push64_r(Gpr::Rcx));
                emit(code, encode::xor32_rr(Gpr::Rax, Gpr::Rax));
                emit(code, encode::xor32_rr(Gpr::Rdx, Gpr::Rdx));
                emit(code, encode::xor32_rr(Gpr::Rbx, Gpr::Rbx));
                emit(code, encode::xor32_rr(Gpr::Rcx, Gpr::Rcx));
                emit(code, encode::lock_cmpxchg16b_m(MemoryOperand::base_disp(Gpr::R10, 0)));
                emit(code, encode::mov64_rr(Gpr::R10, Gpr::Rax));
                emit(code, encode::mov64_rr(Gpr::R11, Gpr::Rdx));
                emit(code, encode::pop64_r(Gpr::Rcx));
                emit(code, encode::pop64_r(Gpr::Rbx));
                emit(code, encode::pop64_r(Gpr::Rdx));
                emit(code, encode::pop64_r(Gpr::Rax));
                commit_i128_pair(code, ra, inst_val, Gpr::R10, Gpr::R11);
                return;
            }
            let mem = resolve_mem_operand(code, func, ra, folded, ptr_val, 0);
            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            match node.ty {
                ir::Type::I1 | ir::Type::I8 => emit(code, encode::movzx32_rm8(dst, mem)),
                ir::Type::I16               => emit(code, encode::movzx32_rm16(dst, mem)),
                ir::Type::I32               => emit(code, encode::mov32_rm(dst, mem)),
                _                           => emit(code, encode::mov64_rm(dst, mem)),
            }
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::AtomicStore => {
            let ptr_val = ir::Value(node.args[0]);
            let val_operand = ir::Value(node.args[1]);
            let store_ty = if node.ty != ir::Type::Void {
                node.ty
            } else {
                func.value_type(val_operand)
            };
            if store_ty == ir::Type::I128 {
                let ptr_reg = load_val_gpr(code, func, ra, ptr_val, Gpr::R10);
                if ptr_reg != Gpr::R10 {
                    emit(code, encode::mov64_rr(Gpr::R10, ptr_reg));
                }
                emit(code, encode::push64_r(Gpr::Rax));
                emit(code, encode::push64_r(Gpr::Rdx));
                emit(code, encode::push64_r(Gpr::Rbx));
                emit(code, encode::push64_r(Gpr::Rcx));
                load_saved_i128_half_x86(code, func, ra, val_operand, false, Gpr::Rbx);
                load_saved_i128_half_x86(code, func, ra, val_operand, true, Gpr::Rcx);
                emit(code, encode::mov64_rm(Gpr::Rax, MemoryOperand::base_disp(Gpr::R10, 0)));
                emit(code, encode::mov64_rm(Gpr::Rdx, MemoryOperand::base_disp(Gpr::R10, 8)));
                let loop_top = code.len();
                emit(code, encode::lock_cmpxchg16b_m(MemoryOperand::base_disp(Gpr::R10, 0)));
                let back_rel = (loop_top as isize - (code.len() as isize + 2)) as i8;
                emit(code, encode::jcc_rel8(CondCode::NE, back_rel));
                emit(code, encode::pop64_r(Gpr::Rcx));
                emit(code, encode::pop64_r(Gpr::Rbx));
                emit(code, encode::pop64_r(Gpr::Rdx));
                emit(code, encode::pop64_r(Gpr::Rax));
                return;
            }
            let mem = resolve_mem_operand(code, func, ra, folded, ptr_val, 0);
            let val_reg = load_val_gpr(code, func, ra, val_operand, Gpr::R11);
            if node.subop == ir::MemOrder::SeqCst as u8 {
                if val_reg != Gpr::R11 {
                    emit(code, encode::mov64_rr(Gpr::R11, val_reg));
                }
                match store_ty {
                    ir::Type::I1 | ir::Type::I8 => emit(code, encode::xchg8_mr(mem, Gpr::R11)),
                    ir::Type::I16               => emit(code, encode::xchg16_mr(mem, Gpr::R11)),
                    ir::Type::I32               => emit(code, encode::xchg32_mr(mem, Gpr::R11)),
                    _                           => emit(code, encode::xchg64_mr(mem, Gpr::R11)),
                }
            } else {
                match store_ty {
                    ir::Type::I1 | ir::Type::I8 => emit(code, encode::mov8_mr(mem, val_reg)),
                    ir::Type::I16               => emit(code, encode::mov16_mr(mem, val_reg)),
                    ir::Type::I32               => emit(code, encode::mov32_mr(mem, val_reg)),
                    _                           => emit(code, encode::mov64_mr(mem, val_reg)),
                }
            }
        }

        ir::Opcode::AtomicCas => {
            let ptr_val = ir::Value(node.args[0]);
            let exp_val = ir::Value(node.args[1]);
            let des_val = ir::Value(node.aux16 as u16 as u32);
            if node.ty == ir::Type::I128 {
                let ptr_reg = load_val_gpr(code, func, ra, ptr_val, Gpr::R10);
                if ptr_reg != Gpr::R10 {
                    emit(code, encode::mov64_rr(Gpr::R10, ptr_reg));
                }
                emit(code, encode::push64_r(Gpr::Rax));
                emit(code, encode::push64_r(Gpr::Rdx));
                emit(code, encode::push64_r(Gpr::Rbx));
                emit(code, encode::push64_r(Gpr::Rcx));
                load_saved_i128_half_x86(code, func, ra, exp_val, false, Gpr::Rax);
                load_saved_i128_half_x86(code, func, ra, exp_val, true, Gpr::Rdx);
                load_saved_i128_half_x86(code, func, ra, des_val, false, Gpr::Rbx);
                load_saved_i128_half_x86(code, func, ra, des_val, true, Gpr::Rcx);
                emit(code, encode::lock_cmpxchg16b_m(MemoryOperand::base_disp(Gpr::R10, 0)));
                // `MOV` and `POP` never modify `EFLAGS`, so `ZF` from `LOCK CMPXCHG16B` stays live!
                emit(code, encode::mov64_rr(Gpr::R10, Gpr::Rax));
                emit(code, encode::mov64_rr(Gpr::R11, Gpr::Rdx));
                emit(code, encode::pop64_r(Gpr::Rcx));
                emit(code, encode::pop64_r(Gpr::Rbx));
                emit(code, encode::pop64_r(Gpr::Rdx));
                emit(code, encode::pop64_r(Gpr::Rax));
                commit_i128_pair(code, ra, inst_val, Gpr::R10, Gpr::R11);

                let res2_val = ir::Value(inst_val.0 + 1);
                emit(code, encode::setcc8_r(CondCode::E, Gpr::R11));
                emit(code, encode::movzx32_r8(Gpr::R11, Gpr::R11));
                let dst1 = dst_gpr(ra, res2_val, Gpr::R11);
                if dst1 != Gpr::R11 {
                    emit(code, encode::mov64_rr(dst1, Gpr::R11));
                }
                commit_dst_gpr(code, ra, res2_val, dst1);
                return;
            }
            let ptr_reg = load_val_gpr(code, func, ra, ptr_val, Gpr::R10);
            if ptr_reg != Gpr::R10 {
                emit(code, encode::mov64_rr(Gpr::R10, ptr_reg));
            }
            let des_reg = load_val_gpr(code, func, ra, des_val, Gpr::R11);
            if des_reg != Gpr::R11 {
                emit(code, encode::mov64_rr(Gpr::R11, des_reg));
            }
            emit(code, encode::push64_r(Gpr::Rax));
            if let Some(bits) = func.const_bits(exp_val) {
                emit_materialize_const(code, Gpr::Rax, bits as i64);
            } else if let Some(r) = ra.loc(exp_val).as_x86_gpr() {
                if r != Gpr::Rax {
                    emit(code, encode::mov64_rr(Gpr::Rax, r));
                }
            } else if let Some(sp_off) = ra.spill_sp_offset(exp_val) {
                emit(
                    code,
                    encode::mov64_rm(Gpr::Rax, MemoryOperand::base_disp(Gpr::Rsp, sp_off + 8)),
                );
            }
            let mem = MemoryOperand::base_disp(Gpr::R10, 0);
            match node.ty {
                ir::Type::I1 | ir::Type::I8 => {
                    emit(code, encode::lock_cmpxchg8_mr(mem, Gpr::R11));
                    emit(code, encode::movzx32_r8(Gpr::R10, Gpr::Rax));
                }
                ir::Type::I16 => {
                    emit(code, encode::lock_cmpxchg16_mr(mem, Gpr::R11));
                    emit(code, encode::movzx32_r16(Gpr::R10, Gpr::Rax));
                }
                ir::Type::I32 => {
                    emit(code, encode::lock_cmpxchg32_mr(mem, Gpr::R11));
                    emit(code, encode::mov32_rr(Gpr::R10, Gpr::Rax));
                }
                _ => {
                    emit(code, encode::lock_cmpxchg64_mr(mem, Gpr::R11));
                    emit(code, encode::mov64_rr(Gpr::R10, Gpr::Rax));
                }
            }
            emit(code, encode::setcc8_r(CondCode::E, Gpr::R11));
            emit(code, encode::movzx32_r8(Gpr::R11, Gpr::R11));
            emit(code, encode::pop64_r(Gpr::Rax));

            let dst0 = dst_gpr(ra, inst_val, Gpr::R10);
            if dst0 != Gpr::R10 {
                emit(code, encode::mov64_rr(dst0, Gpr::R10));
            }
            commit_dst_gpr(code, ra, inst_val, dst0);

            let res2_val = ir::Value(inst_val.0 + 1);
            let dst1 = dst_gpr(ra, res2_val, Gpr::R11);
            if dst1 != Gpr::R11 {
                emit(code, encode::mov64_rr(dst1, Gpr::R11));
            }
            commit_dst_gpr(code, ra, res2_val, dst1);
        }

        ir::Opcode::AtomicRmw => {
            let rmw_op = node.subop & 0x0F;
            let ptr_val = ir::Value(node.args[0]);
            let rhs_val = ir::Value(node.args[1]);
            if node.ty == ir::Type::I128 {
                let ptr_reg = load_val_gpr(code, func, ra, ptr_val, Gpr::R10);
                if ptr_reg != Gpr::R10 {
                    emit(code, encode::mov64_rr(Gpr::R10, ptr_reg));
                }
                emit(code, encode::push64_r(Gpr::Rax));
                emit(code, encode::push64_r(Gpr::Rdx));
                emit(code, encode::push64_r(Gpr::Rbx));
                emit(code, encode::push64_r(Gpr::Rcx));
                load_saved_i128_half_x86(code, func, ra, rhs_val, false, Gpr::Rbx);
                load_saved_i128_half_x86(code, func, ra, rhs_val, true, Gpr::Rcx);
                emit(code, encode::push64_r(Gpr::Rcx));
                emit(code, encode::push64_r(Gpr::Rbx));
                emit(code, encode::mov64_rm(Gpr::Rax, MemoryOperand::base_disp(Gpr::R10, 0)));
                emit(code, encode::mov64_rm(Gpr::Rdx, MemoryOperand::base_disp(Gpr::R10, 8)));

                let loop_top = code.len();
                emit(code, encode::mov64_rm(Gpr::Rbx, MemoryOperand::base_disp(Gpr::Rsp, 0)));
                emit(code, encode::mov64_rm(Gpr::Rcx, MemoryOperand::base_disp(Gpr::Rsp, 8)));
                match rmw_op {
                    x if x == ir::AtomicRmwOp::Xchg as u8 => {}
                    x if x == ir::AtomicRmwOp::Add as u8 => {
                        emit(code, encode::add64_rr(Gpr::Rbx, Gpr::Rax));
                        emit(code, encode::adc64_rr(Gpr::Rcx, Gpr::Rdx));
                    }
                    x if x == ir::AtomicRmwOp::Sub as u8 => {
                        emit(code, encode::mov64_rr(Gpr::R11, Gpr::Rbx));
                        emit(code, encode::mov64_rr(Gpr::Rbx, Gpr::Rax));
                        emit(code, encode::sub64_rr(Gpr::Rbx, Gpr::R11));
                        emit(code, encode::mov64_rr(Gpr::R11, Gpr::Rcx));
                        emit(code, encode::mov64_rr(Gpr::Rcx, Gpr::Rdx));
                        emit(code, encode::sbb64_rr(Gpr::Rcx, Gpr::R11));
                    }
                    x if x == ir::AtomicRmwOp::And as u8 => {
                        emit(code, encode::and64_rr(Gpr::Rbx, Gpr::Rax));
                        emit(code, encode::and64_rr(Gpr::Rcx, Gpr::Rdx));
                    }
                    x if x == ir::AtomicRmwOp::Or as u8 => {
                        emit(code, encode::or64_rr(Gpr::Rbx, Gpr::Rax));
                        emit(code, encode::or64_rr(Gpr::Rcx, Gpr::Rdx));
                    }
                    x if x == ir::AtomicRmwOp::Xor as u8 => {
                        emit(code, encode::xor64_rr(Gpr::Rbx, Gpr::Rax));
                        emit(code, encode::xor64_rr(Gpr::Rcx, Gpr::Rdx));
                    }
                    x if x == ir::AtomicRmwOp::Nand as u8 => {
                        emit(code, encode::and64_rr(Gpr::Rbx, Gpr::Rax));
                        emit(code, encode::not64_r(Gpr::Rbx));
                        emit(code, encode::and64_rr(Gpr::Rcx, Gpr::Rdx));
                        emit(code, encode::not64_r(Gpr::Rcx));
                    }
                    x if x == ir::AtomicRmwOp::MaxS as u8 || x == ir::AtomicRmwOp::MaxU as u8 => {
                        let cc = if x == ir::AtomicRmwOp::MaxS as u8 {
                            CondCode::L
                        } else {
                            CondCode::B
                        };
                        emit(code, encode::mov64_rr(Gpr::R11, Gpr::Rbx));
                        emit(code, encode::sub64_rr(Gpr::R11, Gpr::Rax));
                        emit(code, encode::mov64_rr(Gpr::R11, Gpr::Rcx));
                        emit(code, encode::sbb64_rr(Gpr::R11, Gpr::Rdx));
                        emit(code, encode::cmovcc64_rr(cc, Gpr::Rbx, Gpr::Rax));
                        emit(code, encode::cmovcc64_rr(cc, Gpr::Rcx, Gpr::Rdx));
                    }
                    x if x == ir::AtomicRmwOp::MinS as u8 || x == ir::AtomicRmwOp::MinU as u8 => {
                        let cc = if x == ir::AtomicRmwOp::MinS as u8 {
                            CondCode::L
                        } else {
                            CondCode::B
                        };
                        emit(code, encode::mov64_rr(Gpr::R11, Gpr::Rax));
                        emit(code, encode::sub64_rr(Gpr::R11, Gpr::Rbx));
                        emit(code, encode::mov64_rr(Gpr::R11, Gpr::Rdx));
                        emit(code, encode::sbb64_rr(Gpr::R11, Gpr::Rcx));
                        emit(code, encode::cmovcc64_rr(cc, Gpr::Rbx, Gpr::Rax));
                        emit(code, encode::cmovcc64_rr(cc, Gpr::Rcx, Gpr::Rdx));
                    }
                    _ => {}
                }
                emit(code, encode::lock_cmpxchg16b_m(MemoryOperand::base_disp(Gpr::R10, 0)));
                let back_rel = (loop_top as isize - (code.len() as isize + 2)) as i8;
                emit(code, encode::jcc_rel8(CondCode::NE, back_rel));
                emit(code, encode::add64_ri(Gpr::Rsp, 16));
                emit(code, encode::mov64_rr(Gpr::R10, Gpr::Rax));
                emit(code, encode::mov64_rr(Gpr::R11, Gpr::Rdx));
                emit(code, encode::pop64_r(Gpr::Rcx));
                emit(code, encode::pop64_r(Gpr::Rbx));
                emit(code, encode::pop64_r(Gpr::Rdx));
                emit(code, encode::pop64_r(Gpr::Rax));
                commit_i128_pair(code, ra, inst_val, Gpr::R10, Gpr::R11);
                return;
            }
            let ptr_reg = load_val_gpr(code, func, ra, ptr_val, Gpr::R10);
            if ptr_reg != Gpr::R10 {
                emit(code, encode::mov64_rr(Gpr::R10, ptr_reg));
            }
            let rhs_reg = load_val_gpr(code, func, ra, rhs_val, Gpr::R11);
            if rhs_reg != Gpr::R11 {
                emit(code, encode::mov64_rr(Gpr::R11, rhs_reg));
            }
            let mem = MemoryOperand::base_disp(Gpr::R10, 0);
            if rmw_op == ir::AtomicRmwOp::Xchg as u8 {
                match node.ty {
                    ir::Type::I1 | ir::Type::I8 => {
                        emit(code, encode::xchg8_mr(mem, Gpr::R11));
                        emit(code, encode::movzx32_r8(Gpr::R10, Gpr::R11));
                    }
                    ir::Type::I16 => {
                        emit(code, encode::xchg16_mr(mem, Gpr::R11));
                        emit(code, encode::movzx32_r16(Gpr::R10, Gpr::R11));
                    }
                    ir::Type::I32 => {
                        emit(code, encode::xchg32_mr(mem, Gpr::R11));
                        emit(code, encode::mov32_rr(Gpr::R10, Gpr::R11));
                    }
                    _ => {
                        emit(code, encode::xchg64_mr(mem, Gpr::R11));
                        emit(code, encode::mov64_rr(Gpr::R10, Gpr::R11));
                    }
                }
            } else if rmw_op == ir::AtomicRmwOp::Add as u8 || rmw_op == ir::AtomicRmwOp::Sub as u8 {
                if rmw_op == ir::AtomicRmwOp::Sub as u8 {
                    emit(code, encode::neg64_r(Gpr::R11));
                }
                match node.ty {
                    ir::Type::I1 | ir::Type::I8 => {
                        emit(code, encode::lock_xadd8_mr(mem, Gpr::R11));
                        emit(code, encode::movzx32_r8(Gpr::R10, Gpr::R11));
                    }
                    ir::Type::I16 => {
                        emit(code, encode::lock_xadd16_mr(mem, Gpr::R11));
                        emit(code, encode::movzx32_r16(Gpr::R10, Gpr::R11));
                    }
                    ir::Type::I32 => {
                        emit(code, encode::lock_xadd32_mr(mem, Gpr::R11));
                        emit(code, encode::mov32_rr(Gpr::R10, Gpr::R11));
                    }
                    _ => {
                        emit(code, encode::lock_xadd64_mr(mem, Gpr::R11));
                        emit(code, encode::mov64_rr(Gpr::R10, Gpr::R11));
                    }
                }
            } else {
                // General `lock cmpxchg` retry loop for `And`/`Or`/`Xor`/`Nand`/`Max*`/`Min*`:
                emit(code, encode::push64_r(Gpr::Rax));
                emit(code, encode::push64_r(Gpr::Rcx));
                emit(code, encode::mov64_rr(Gpr::Rcx, Gpr::R11));
                match node.ty {
                    ir::Type::I1 | ir::Type::I8 => emit(code, encode::movzx32_rm8(Gpr::Rax, mem)),
                    ir::Type::I16               => emit(code, encode::movzx32_rm16(Gpr::Rax, mem)),
                    ir::Type::I32               => emit(code, encode::mov32_rm(Gpr::Rax, mem)),
                    _                           => emit(code, encode::mov64_rm(Gpr::Rax, mem)),
                }
                let loop_top = code.len();
                emit(code, encode::mov64_rr(Gpr::R11, Gpr::Rax));
                match rmw_op {
                    x if x == ir::AtomicRmwOp::And as u8 => {
                        emit(code, encode::and64_rr(Gpr::R11, Gpr::Rcx));
                    }
                    x if x == ir::AtomicRmwOp::Or as u8 => {
                        emit(code, encode::or64_rr(Gpr::R11, Gpr::Rcx));
                    }
                    x if x == ir::AtomicRmwOp::Xor as u8 => {
                        emit(code, encode::xor64_rr(Gpr::R11, Gpr::Rcx));
                    }
                    x if x == ir::AtomicRmwOp::Nand as u8 => {
                        emit(code, encode::and64_rr(Gpr::R11, Gpr::Rcx));
                        emit(code, encode::not64_r(Gpr::R11));
                    }
                    x if x == ir::AtomicRmwOp::MaxS as u8
                        || x == ir::AtomicRmwOp::MinS as u8
                        || x == ir::AtomicRmwOp::MaxU as u8
                        || x == ir::AtomicRmwOp::MinU as u8 =>
                    {
                        let is_signed = x == ir::AtomicRmwOp::MaxS as u8
                            || x == ir::AtomicRmwOp::MinS as u8;
                        let old_n = normalize_subword_x86(code, Gpr::R11, Gpr::Rax, node.ty, is_signed);
                        if old_n != Gpr::R11 {
                            emit(code, encode::mov64_rr(Gpr::R11, old_n));
                        }
                        emit(code, encode::push64_r(Gpr::Rdx));
                        let rhs_n = normalize_subword_x86(code, Gpr::Rdx, Gpr::Rcx, node.ty, is_signed);
                        emit(code, encode::cmp64_rr(Gpr::R11, rhs_n));
                        let cc = match x {
                            y if y == ir::AtomicRmwOp::MaxS as u8 => CondCode::L,
                            y if y == ir::AtomicRmwOp::MinS as u8 => CondCode::G,
                            y if y == ir::AtomicRmwOp::MaxU as u8 => CondCode::B,
                            _                                     => CondCode::A,
                        };
                        emit(code, encode::cmovcc64_rr(cc, Gpr::R11, rhs_n));
                        emit(code, encode::pop64_r(Gpr::Rdx));
                    }
                    _ => {}
                }
                match node.ty {
                    ir::Type::I1 | ir::Type::I8 => emit(code, encode::lock_cmpxchg8_mr(mem, Gpr::R11)),
                    ir::Type::I16               => emit(code, encode::lock_cmpxchg16_mr(mem, Gpr::R11)),
                    ir::Type::I32               => emit(code, encode::lock_cmpxchg32_mr(mem, Gpr::R11)),
                    _                           => emit(code, encode::lock_cmpxchg64_mr(mem, Gpr::R11)),
                }
                let back_rel = (loop_top as isize - (code.len() as isize + 2)) as i8;
                emit(code, encode::jcc_rel8(CondCode::NE, back_rel));
                match node.ty {
                    ir::Type::I1 | ir::Type::I8 => emit(code, encode::movzx32_r8(Gpr::R10, Gpr::Rax)),
                    ir::Type::I16               => emit(code, encode::movzx32_r16(Gpr::R10, Gpr::Rax)),
                    ir::Type::I32               => emit(code, encode::mov32_rr(Gpr::R10, Gpr::Rax)),
                    _                           => emit(code, encode::mov64_rr(Gpr::R10, Gpr::Rax)),
                }
                emit(code, encode::pop64_r(Gpr::Rcx));
                emit(code, encode::pop64_r(Gpr::Rax));
            }
            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            if dst != Gpr::R10 {
                emit(code, encode::mov64_rr(dst, Gpr::R10));
            }
            commit_dst_gpr(code, ra, inst_val, dst);
        }


        _ => unreachable!(),
    }
}

fn load_saved_i128_half_x86(
    code: &mut Vec<u8>,
    func: &ir::Function,
    ra: &RegAllocResult,
    val: ir::Value,
    is_hi: bool,
    dst: Gpr,
) {
    if let Some((lo, hi)) = i128_reg_pair(ra, val) {
        let src = if is_hi { hi } else { lo };
        match src {
            Gpr::Rax => emit(code, encode::mov64_rm(dst, MemoryOperand::base_disp(Gpr::Rsp, 24))),
            Gpr::Rdx => emit(code, encode::mov64_rm(dst, MemoryOperand::base_disp(Gpr::Rsp, 16))),
            Gpr::Rbx => emit(code, encode::mov64_rm(dst, MemoryOperand::base_disp(Gpr::Rsp, 8))),
            Gpr::Rcx => emit(code, encode::mov64_rm(dst, MemoryOperand::base_disp(Gpr::Rsp, 0))),
            other => {
                if other != dst {
                    emit(code, encode::mov64_rr(dst, other));
                }
            }
        }
        return;
    }
    let r = load_i128_half_shifted(code, func, ra, val, is_hi, dst, 32);
    if r != dst {
        emit(code, encode::mov64_rr(dst, r));
    }
}

