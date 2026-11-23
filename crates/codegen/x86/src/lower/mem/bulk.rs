//! Bulk memory operations (`Opcode::MemCopy`, `Opcode::MemFill`) with bounded unrolling.

use crate::lower::*;

pub(super) fn lower_bulk_mem(ctx: LowerCtx<'_>, inst_val: ir::Value, node: ir::InstNode) {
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
        ir::Opcode::MemCopy => {
            const MAX_UNROLLED_MEMOP_BYTES: usize = 128;
            let dst_val = ir::Value(node.args[0]);
            let src_val = ir::Value(node.args[1]);
            let len_val = ir::Value(node.aux16 as u16 as u32);
            let allow_overlap = node.subop != 0;
            let const_len = if allow_overlap {
                None
            } else if node.has_inline_imm1() {
                Some((node.aux16 as u16) as usize)
            } else {
                func.const_bits(len_val).map(|b| b as usize)
            };
            if let Some(0) = const_len {
                // Zero-byte copy is a no-op.
            } else if let Some(len) = const_len.filter(|&l| l <= MAX_UNROLLED_MEMOP_BYTES) {
                let mut cur = 0usize;
                while cur + 8 <= len {
                    let src_mem = resolve_mem_operand(code, func, ra, folded, src_val, cur as i32);
                    emit(code, encode::mov64_rm(Gpr::R11, src_mem));
                    let dst_mem = resolve_mem_operand(code, func, ra, folded, dst_val, cur as i32);
                    emit(code, encode::mov64_mr(dst_mem, Gpr::R11));
                    cur += 8;
                }
                if cur + 4 <= len {
                    let src_mem = resolve_mem_operand(code, func, ra, folded, src_val, cur as i32);
                    emit(code, encode::mov32_rm(Gpr::R11, src_mem));
                    let dst_mem = resolve_mem_operand(code, func, ra, folded, dst_val, cur as i32);
                    emit(code, encode::mov32_mr(dst_mem, Gpr::R11));
                    cur += 4;
                }
                if cur + 2 <= len {
                    let src_mem = resolve_mem_operand(code, func, ra, folded, src_val, cur as i32);
                    emit(code, encode::movzx32_rm16(Gpr::R11, src_mem));
                    let dst_mem = resolve_mem_operand(code, func, ra, folded, dst_val, cur as i32);
                    emit(code, encode::mov16_mr(dst_mem, Gpr::R11));
                    cur += 2;
                }
                if cur < len {
                    let src_mem = resolve_mem_operand(code, func, ra, folded, src_val, cur as i32);
                    emit(code, encode::movzx32_rm8(Gpr::R11, src_mem));
                    let dst_mem = resolve_mem_operand(code, func, ra, folded, dst_val, cur as i32);
                    emit(code, encode::mov8_mr(dst_mem, Gpr::R11));
                }
            } else if let Some(len) = const_len {
                // Bounded unrolling: for large constant non-overlapping copies (> 128 bytes),
                // emit a compact `rep movsb` preserving `RDI`, `RSI`, and `RCX`.
                let dst_reg = load_val_gpr(code, func, ra, dst_val, Gpr::R10);
                if dst_reg != Gpr::R10 {
                    emit(code, encode::mov64_rr(Gpr::R10, dst_reg));
                }
                let src_reg = load_val_gpr(code, func, ra, src_val, Gpr::R11);
                if src_reg != Gpr::R11 {
                    emit(code, encode::mov64_rr(Gpr::R11, src_reg));
                }
                emit(code, encode::push64_r(Gpr::Rdi));
                emit(code, encode::push64_r(Gpr::Rsi));
                emit(code, encode::push64_r(Gpr::Rcx));
                emit(code, encode::mov64_rr(Gpr::Rdi, Gpr::R10));
                emit(code, encode::mov64_rr(Gpr::Rsi, Gpr::R11));
                emit_materialize_const(code, Gpr::Rcx, len as i64);
                emit(code, encode::rep_movsb());
                emit(code, encode::pop64_r(Gpr::Rcx));
                emit(code, encode::pop64_r(Gpr::Rsi));
                emit(code, encode::pop64_r(Gpr::Rdi));
            } else {
                // Overlap-safe (`memmove`) byte copy loop preserving `RAX` and `RCX`.
                let dst_reg = load_val_gpr(code, func, ra, dst_val, Gpr::R10);
                if dst_reg != Gpr::R10 {
                    emit(code, encode::mov64_rr(Gpr::R10, dst_reg));
                }
                let src_reg = load_val_gpr(code, func, ra, src_val, Gpr::R11);
                if src_reg != Gpr::R11 {
                    emit(code, encode::mov64_rr(Gpr::R11, src_reg));
                }
                emit(code, encode::push64_r(Gpr::Rax));
                emit(code, encode::push64_r(Gpr::Rcx));
                if node.has_inline_imm1() {
                    emit_materialize_const(code, Gpr::Rcx, (node.aux16 as u16) as i64);
                } else if let Some(bits) = func.const_bits(len_val) {
                    emit_materialize_const(code, Gpr::Rcx, bits as i64);
                } else if let Some(r) = ra.loc(len_val).as_x86_gpr() {
                    if r != Gpr::Rcx {
                        emit(code, encode::mov64_rr(Gpr::Rcx, r));
                    }
                } else if let Some(sp_off) = ra.spill_sp_offset(len_val) {
                    emit(
                        code,
                        encode::mov64_rm(Gpr::Rcx, MemoryOperand::base_disp(Gpr::Rsp, sp_off + 16)),
                    );
                }
                emit(code, encode::test64_rr(Gpr::Rcx, Gpr::Rcx));
                let jz_pos = code.len();
                emit(code, encode::jcc_rel8(CondCode::E, 0));
                // If `dst <= src` (`R10 <= R11`), copy forward; else copy backward!
                emit(code, encode::cmp64_rr(Gpr::R10, Gpr::R11));
                let jbe_fwd_pos = code.len();
                emit(code, encode::jcc_rel8(CondCode::BE, 0));
                // Backward copy:
                emit(code, encode::add64_rr(Gpr::R11, Gpr::Rcx));
                emit(code, encode::add64_rr(Gpr::R10, Gpr::Rcx));
                let bwd_top = code.len();
                emit(code, encode::sub64_ri(Gpr::R11, 1));
                emit(code, encode::sub64_ri(Gpr::R10, 1));
                emit(code, encode::movzx32_rm8(Gpr::Rax, MemoryOperand::base_disp(Gpr::R11, 0)));
                emit(code, encode::mov8_mr(MemoryOperand::base_disp(Gpr::R10, 0), Gpr::Rax));
                emit(code, encode::sub64_ri(Gpr::Rcx, 1));
                let bwd_rel = (bwd_top as isize - (code.len() as isize + 2)) as i8;
                emit(code, encode::jcc_rel8(CondCode::NE, bwd_rel));
                let jmp_done_pos = code.len();
                emit(code, encode::jmp_rel8(0));
                // Forward copy:
                let fwd_top = code.len();
                code[jbe_fwd_pos + 1] = (fwd_top as isize - (jbe_fwd_pos as isize + 2)) as u8;
                emit(code, encode::movzx32_rm8(Gpr::Rax, MemoryOperand::base_disp(Gpr::R11, 0)));
                emit(code, encode::mov8_mr(MemoryOperand::base_disp(Gpr::R10, 0), Gpr::Rax));
                emit(code, encode::add64_ri(Gpr::R11, 1));
                emit(code, encode::add64_ri(Gpr::R10, 1));
                emit(code, encode::sub64_ri(Gpr::Rcx, 1));
                let fwd_rel = (fwd_top as isize - (code.len() as isize + 2)) as i8;
                emit(code, encode::jcc_rel8(CondCode::NE, fwd_rel));
                let done_pos = code.len();
                code[jz_pos + 1] = (done_pos as isize - (jz_pos as isize + 2)) as u8;
                code[jmp_done_pos + 1] = (done_pos as isize - (jmp_done_pos as isize + 2)) as u8;
                emit(code, encode::pop64_r(Gpr::Rcx));
                emit(code, encode::pop64_r(Gpr::Rax));
            }
        }

        ir::Opcode::MemFill => {
            const MAX_UNROLLED_MEMOP_BYTES: usize = 128;
            let dst_val = ir::Value(node.args[0]);
            let byte_val = ir::Value(node.args[1]);
            let len_val = ir::Value(node.aux16 as u16 as u32);
            let const_len = if node.has_inline_imm1() {
                Some((node.aux16 as u16) as usize)
            } else {
                func.const_bits(len_val).map(|b| b as usize)
            };
            if let Some(0) = const_len {
                // Zero-byte fill is a no-op.
            } else if let Some(len) = const_len.filter(|&l| l <= MAX_UNROLLED_MEMOP_BYTES) {
                // Broadcast fill byte into 8-byte pattern in `R11`, keeping `R10` free for `dst`:
                if let Some(b) = func.const_bits(byte_val) {
                    let pat = u64::from_le_bytes([(b & 0xFF) as u8; 8]);
                    emit_materialize_const(code, Gpr::R11, pat as i64);
                } else {
                    let br = load_val_gpr(code, func, ra, byte_val, Gpr::R11);
                    if br != Gpr::R11 {
                        emit(code, encode::mov64_rr(Gpr::R11, br));
                    }
                    if len >= 2 {
                        emit(code, encode::movzx32_r8(Gpr::R11, Gpr::R11));
                        emit(
                            code,
                            encode::movabs64_ri64(Gpr::R10, 0x0101_0101_0101_0101u64 as i64),
                        );
                        emit(code, encode::imul64_rr(Gpr::R11, Gpr::R10));
                    }
                }
                let (dst_base, base_off) = if func.insts[dst_val.index()].op == ir::Opcode::StackSlot {
                    (Gpr::Rsp, ra.stack_slot_sp_offset(dst_val).unwrap_or(0))
                } else {
                    let r = load_val_gpr(code, func, ra, dst_val, Gpr::R10);
                    (r, 0)
                };
                let mut cur = 0usize;
                while cur + 8 <= len {
                    emit(
                        code,
                        encode::mov64_mr(
                            MemoryOperand::base_disp(dst_base, base_off + cur as i32),
                            Gpr::R11,
                        ),
                    );
                    cur += 8;
                }
                if cur + 4 <= len {
                    emit(
                        code,
                        encode::mov32_mr(
                            MemoryOperand::base_disp(dst_base, base_off + cur as i32),
                            Gpr::R11,
                        ),
                    );
                    cur += 4;
                }
                if cur + 2 <= len {
                    emit(
                        code,
                        encode::mov16_mr(
                            MemoryOperand::base_disp(dst_base, base_off + cur as i32),
                            Gpr::R11,
                        ),
                    );
                    cur += 2;
                }
                if cur < len {
                    emit(
                        code,
                        encode::mov8_mr(
                            MemoryOperand::base_disp(dst_base, base_off + cur as i32),
                            Gpr::R11,
                        ),
                    );
                }
            } else if let Some(len) = const_len {
                // Bounded unrolling: for large constant fills (> 128 bytes), emit `rep stosb`.
                let dst_reg = load_val_gpr(code, func, ra, dst_val, Gpr::R10);
                if dst_reg != Gpr::R10 {
                    emit(code, encode::mov64_rr(Gpr::R10, dst_reg));
                }
                let byte_reg = load_val_gpr(code, func, ra, byte_val, Gpr::R11);
                if byte_reg != Gpr::R11 {
                    emit(code, encode::mov64_rr(Gpr::R11, byte_reg));
                }
                emit(code, encode::push64_r(Gpr::Rdi));
                emit(code, encode::push64_r(Gpr::Rax));
                emit(code, encode::push64_r(Gpr::Rcx));
                emit(code, encode::mov64_rr(Gpr::Rdi, Gpr::R10));
                emit(code, encode::mov64_rr(Gpr::Rax, Gpr::R11));
                emit_materialize_const(code, Gpr::Rcx, len as i64);
                emit(code, encode::rep_stosb());
                emit(code, encode::pop64_r(Gpr::Rcx));
                emit(code, encode::pop64_r(Gpr::Rax));
                emit(code, encode::pop64_r(Gpr::Rdi));
            } else {
                let dst_reg = load_val_gpr(code, func, ra, dst_val, Gpr::R10);
                if dst_reg != Gpr::R10 {
                    emit(code, encode::mov64_rr(Gpr::R10, dst_reg));
                }
                let byte_reg = load_val_gpr(code, func, ra, byte_val, Gpr::R11);
                if byte_reg != Gpr::R11 {
                    emit(code, encode::mov64_rr(Gpr::R11, byte_reg));
                }
                emit(code, encode::push64_r(Gpr::Rcx));
                if node.has_inline_imm1() {
                    emit_materialize_const(code, Gpr::Rcx, (node.aux16 as u16) as i64);
                } else if let Some(bits) = func.const_bits(len_val) {
                    emit_materialize_const(code, Gpr::Rcx, bits as i64);
                } else if let Some(r) = ra.loc(len_val).as_x86_gpr() {
                    if r != Gpr::Rcx {
                        emit(code, encode::mov64_rr(Gpr::Rcx, r));
                    }
                } else if let Some(sp_off) = ra.spill_sp_offset(len_val) {
                    emit(
                        code,
                        encode::mov64_rm(Gpr::Rcx, MemoryOperand::base_disp(Gpr::Rsp, sp_off + 8)),
                    );
                }
                emit(code, encode::test64_rr(Gpr::Rcx, Gpr::Rcx));
                let jz_pos = code.len();
                emit(code, encode::jcc_rel8(CondCode::E, 0));
                let loop_top = code.len();
                emit(code, encode::mov8_mr(MemoryOperand::base_disp(Gpr::R10, 0), Gpr::R11));
                emit(code, encode::add64_ri(Gpr::R10, 1));
                emit(code, encode::sub64_ri(Gpr::Rcx, 1));
                let back_rel = (loop_top as isize - (code.len() as isize + 2)) as i8;
                emit(code, encode::jcc_rel8(CondCode::NE, back_rel));
                let done_pos = code.len();
                code[jz_pos + 1] = (done_pos as isize - (jz_pos as isize + 2)) as u8;
                emit(code, encode::pop64_r(Gpr::Rcx));
            }
        }


        _ => unreachable!(),
    }
}
