//! Pointer/symbol/TLS addressing, stack slots, loads/stores, bulk memory, and hardware atomics.

mod atomics;
mod bulk;
mod sym_tls;

use crate::lower::*;

pub(in crate::lower) fn lower_mem(ctx: LowerCtx<'_>, inst_val: ir::Value, node: ir::InstNode) {
    match node.op {
        ir::Opcode::PtrSym => return sym_tls::lower_ptr_sym(ctx, inst_val, node),
        ir::Opcode::MemCopy | ir::Opcode::MemFill => return bulk::lower_bulk_mem(ctx, inst_val, node),
        ir::Opcode::AtomicLoad
        | ir::Opcode::AtomicStore
        | ir::Opcode::AtomicCas
        | ir::Opcode::AtomicRmw => return atomics::lower_atomic(ctx, inst_val, node),
        _ => {}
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
        ir::Opcode::StackSlot => {
            // Only emit a standalone `LEA` if `StackSlot` was allocated a physical register;
            // if `ra.loc(inst_val)` is `ArgLoc::Stack`, it is either folded into `[rsp + disp]`
            // or rematerialized on the fly by `load_val_gpr`!
            if let Some(dst) = ra.loc(inst_val).as_x86_gpr() {
                let slot_off = ra.stack_slot_sp_offset(inst_val).unwrap_or(0);
                emit(
                    code,
                    encode::lea64(dst, frame_mem(ra, slot_off, 0)),
                );
            }
        }


        ir::Opcode::MemFence => {
            if node.subop == ir::MemOrder::SeqCst as u8 {
                emit(code, encode::mfence());
            }
        }

        ir::Opcode::SpinHint => {
            emit(code, encode::pause());
        }

        ir::Opcode::MemPrefetch => {
            let mem = resolve_mem_operand(code, func, ra, folded, ir::Value(node.args[0]), 0);
            emit(code, encode::prefetcht0_m(mem));
        }

        ir::Opcode::FrameAddr => {
            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            emit(code, encode::mov64_rr(dst, Gpr::Rbp));
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::ReturnAddr => {
            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            // Return address sits at `[RSP + sp_sub + saved_bytes]` (caller's `CALL` push):
            let ret_off = (ra.frame.sp_sub_bytes as i32)
                + (ra.frame.callee_saved_count as i32) * 8;
            emit(code, encode::mov64_rm(dst, frame_mem(ra, ret_off, 0)));
            commit_dst_gpr(code, ra, inst_val, dst);
        }


        ir::Opcode::Load => {
            let ptr_val = ir::Value(node.args[0]);
            let mem = resolve_mem_operand(code, func, ra, folded, ptr_val, node.aux16 as i32);
            if matches!(node.ty, ir::Type::F32 | ir::Type::F64 | ir::Type::V128) {
                let dst = dst_xmm(ra, inst_val, fp_scratch0);
                match node.ty {
                    ir::Type::F32 => emit(code, encode::movss_rm(dst, mem)),
                    ir::Type::V128 => emit(code, encode::movdqu_rm(dst, mem)),
                    _ => emit(code, encode::movsd_rm(dst, mem)),
                }
                commit_dst_xmm(code, func, ra, inst_val, dst);
            } else {
                let dst = dst_gpr(ra, inst_val, Gpr::R10);
                match node.ty {
                    ir::Type::I1 | ir::Type::I8 => emit(code, encode::movzx32_rm8(dst, mem)),
                    ir::Type::I16               => emit(code, encode::movzx32_rm16(dst, mem)),
                    ir::Type::I32               => emit(code, encode::mov32_rm(dst, mem)),
                    _                           => emit(code, encode::mov64_rm(dst, mem)),
                }
                commit_dst_gpr(code, ra, inst_val, dst);
            }
        }

        ir::Opcode::LoadExt => {
            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            let ptr_val = ir::Value(node.args[0]);
            let mem = resolve_mem_operand(code, func, ra, folded, ptr_val, node.aux16 as i32);
            let is_dst32 = node.ty == ir::Type::I32;
            match node.subop {
                x if x == ir::LoadExtKind::U8 as u8 => {
                    emit(code, encode::movzx32_rm8(dst, mem));
                }
                x if x == ir::LoadExtKind::S8 as u8 => {
                    if is_dst32 {
                        emit(code, encode::movsx32_rm8(dst, mem));
                    } else {
                        emit(code, encode::movsx64_rm8(dst, mem));
                    }
                }
                x if x == ir::LoadExtKind::U16 as u8 => {
                    emit(code, encode::movzx32_rm16(dst, mem));
                }
                x if x == ir::LoadExtKind::S16 as u8 => {
                    if is_dst32 {
                        emit(code, encode::movsx32_rm16(dst, mem));
                    } else {
                        emit(code, encode::movsx64_rm16(dst, mem));
                    }
                }
                x if x == ir::LoadExtKind::U32 as u8 => {
                    emit(code, encode::mov32_rm(dst, mem));
                }
                _ => {
                    emit(code, encode::movsxd64_rm32(dst, mem));
                }
            }
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        ir::Opcode::Store => {
            let ptr_val = ir::Value(node.args[0]);
            let val_operand = ir::Value(node.args[1]);
            // `resolve_mem_operand` guarantees that at most `R10` is used in `mem`,
            // leaving `R11` and `XMM15` free for loading/rematerializing `val_operand`!
            let mem = resolve_mem_operand(code, func, ra, folded, ptr_val, node.aux16 as i32);
            let store_ty = if node.ty != ir::Type::Void {
                node.ty
            } else {
                func.insts[val_operand.index()].ty
            };
            if matches!(store_ty, ir::Type::F32 | ir::Type::F64 | ir::Type::V128) {
                let val_xmm =
                    load_val_xmm(code, func, ra, val_operand, fp_scratch1, Gpr::R11);
                match store_ty {
                    ir::Type::F32 => emit(code, encode::movss_mr(mem, val_xmm)),
                    ir::Type::V128 => emit(code, encode::movdqu_mr(mem, val_xmm)),
                    _ => emit(code, encode::movsd_mr(mem, val_xmm)),
                }
            } else {
                let val_reg = load_val_gpr(code, func, ra, val_operand, Gpr::R11);
                match store_ty {
                    ir::Type::I1 | ir::Type::I8 => emit(code, encode::mov8_mr(mem, val_reg)),
                    ir::Type::I16               => emit(code, encode::mov16_mr(mem, val_reg)),
                    ir::Type::I32               => emit(code, encode::mov32_mr(mem, val_reg)),
                    _                           => emit(code, encode::mov64_mr(mem, val_reg)),
                }
            }
        }

        ir::Opcode::StackAllocDyn => {
            let bytes_r = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R10);
            let align = (node.args[1].max(16) as u64).next_power_of_two() as i64;
            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            if bytes_r != Gpr::R10 {
                emit(code, encode::mov64_rr(Gpr::R10, bytes_r));
            }
            // The block goes just below the current RSP, rounded down to `align`; RSP then moves
            // below it, leaving the outgoing call-argument area at the bottom of the stack so that
            // later calls don't write over the block. Frame slots are RBP-relative in this function.
            let outgoing = if ra.frame.uses_red_zone { 0 } else { ra.frame.locals_offset as i32 };
            emit_materialize_const(code, Gpr::R11, align - 1);
            emit(code, encode::add64_rr(Gpr::R10, Gpr::R11));
            emit(code, encode::mov64_rr(Gpr::R11, Gpr::Rsp));
            emit(code, encode::sub64_rr(Gpr::R11, Gpr::R10));
            emit_materialize_const(code, Gpr::R10, -align);
            emit(code, encode::and64_rr(Gpr::R11, Gpr::R10));
            emit(code, encode::lea64(Gpr::Rsp, MemoryOperand::base_disp(Gpr::R11, -outgoing)));
            emit(code, encode::mov64_rr(dst, Gpr::R11));
            commit_dst_gpr(code, ra, inst_val, dst);
        }

        _ => unreachable!("unexpected opcode in lower_mem"),

    }
}
