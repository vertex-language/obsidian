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
        needs_fp_lr_save,
        b_idx,
        code,
        relocs,
        patches,
        pending_call_sites,
        jump_table_patches,
    } = ctx;
    match node.op {
        ir::Opcode::StackSlot => {
            if let Some(dst) = ra.loc(inst_val).as_aarch64_gpr() {
                let sp_off = ra.stack_slot_sp_offset(inst_val).unwrap_or(0);
                emit_base_plus_offset(code, dst, frame_reg(ra), frame_off(ra, sp_off, 0));
            }
        }


        ir::Opcode::MemFence => {
            if node.subop == ir::MemOrder::Acquire as u8 {
                emit(code, encode::dmb_ishld());
            } else {
                emit(code, encode::dmb_ish());
            }
        }

        ir::Opcode::SpinHint => {
            emit(code, encode::yield_inst());
        }

        ir::Opcode::MemPrefetch => {
            let ptr_reg = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::X16);
            emit(code, encode::prfm_pldl1keep(GprOrSp::Gpr(ptr_reg)));
        }

        ir::Opcode::FrameAddr => {
            let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
            emit(code, encode::mov64_rr(dst_reg, Gpr::FP));
            commit_dst_gpr(code, ra, inst_val, dst_reg);
        }

        ir::Opcode::ReturnAddr => {
            let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
            if !ra.is_leaf || ra.dirty_callee_saved_mask != 0 {
                emit_aarch64_load(code, dst_reg, GprOrSp::Gpr(Gpr::FP), 8, ir::Type::Ptr, None);
            } else {
                emit(code, encode::mov64_rr(dst_reg, Gpr::LR));
            }
            commit_dst_gpr(code, ra, inst_val, dst_reg);
        }


        ir::Opcode::Load => {
            let (base, off) =
                resolve_base_and_offset(code, func, ra, folded, ir::Value(node.args[0]), node.aux16 as i32);
            if matches!(node.ty, ir::Type::F32 | ir::Type::F64 | ir::Type::V128) {
                let dst = dst_vec(ra, inst_val, VecReg::V16);
                emit_aarch64_fp_load(code, dst, base, off, node.ty);
                commit_dst_vec(code, func, ra, inst_val, dst);
            } else {
                let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
                emit_aarch64_load(code, dst_reg, base, off, node.ty, None);
                commit_dst_gpr(code, ra, inst_val, dst_reg);
            }
        }

        ir::Opcode::LoadExt => {
            let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
            let (base, off) =
                resolve_base_and_offset(code, func, ra, folded, ir::Value(node.args[0]), node.aux16 as i32);
            let ext = match node.subop {
                0 => ir::LoadExtKind::U8,
                1 => ir::LoadExtKind::S8,
                2 => ir::LoadExtKind::U16,
                3 => ir::LoadExtKind::S16,
                4 => ir::LoadExtKind::U32,
                _ => ir::LoadExtKind::S32,
            };
            emit_aarch64_load(code, dst_reg, base, off, node.ty, Some(ext));
            commit_dst_gpr(code, ra, inst_val, dst_reg);
        }

        ir::Opcode::Store => {
            let val_operand = ir::Value(node.args[1]);
            let store_ty = if node.ty != ir::Type::Void {
                node.ty
            } else {
                func.insts[val_operand.index()].ty
            };
            let (base, off) =
                resolve_base_and_offset(code, func, ra, folded, ir::Value(node.args[0]), node.aux16 as i32);
            if matches!(store_ty, ir::Type::F32 | ir::Type::F64 | ir::Type::V128) {
                let rt_vec =
                    load_val_vec(code, func, ra, val_operand, VecReg::V17, Gpr::X17);
                emit_aarch64_fp_store(code, rt_vec, base, off, store_ty);
            } else {
                let rt_reg = load_val_gpr(code, func, ra, val_operand, Gpr::X17);
                emit_aarch64_store(code, rt_reg, base, off, store_ty);
            }
        }

        ir::Opcode::StackAllocDyn => {
            let bytes_r = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::X16);
            let align = (node.args[1].max(16) as u64).next_power_of_two();
            let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
            // The block starts at `(sp - (bytes + align - 1)) & !(align - 1)`: aligned,
            // and at least `bytes` below the old SP. SP then goes below it by the
            // outgoing-argument area, since calls write stack arguments at `[SP + offset]`.
            emit_materialize_const(code, Gpr::X17, align - 1);
            emit(code, encode::add64_shifted(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(bytes_r), GprOrXzr::Gpr(Gpr::X17), Shift::NONE));
            emit(code, encode::sub_sp_reg(Gpr::X16));
            emit(code, encode::mov_gpr_sp(Gpr::X16));
            emit(code, encode::bic64(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17)));
            let outgoing = if ra.frame.uses_red_zone { 0 } else { (ra.frame.locals_offset + 15) & !15 };
            emit_base_plus_offset(code, Gpr::X17, GprOrSp::Gpr(Gpr::X16), -(outgoing as i32));
            emit(code, encode::mov_sp_gpr(Gpr::X17));
            if dst_reg != Gpr::X16 {
                emit(code, encode::mov64_rr(dst_reg, Gpr::X16));
            }
            commit_dst_gpr(code, ra, inst_val, dst_reg);
        }

        _ => unreachable!("unexpected opcode in lower_mem"),

    }
}
