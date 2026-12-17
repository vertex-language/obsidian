//! Shared x86 instruction lowering, addressing, flag, and block-argument helpers.

use super::*;

/// Identifies instructions that are folded into downstream SIB memory operands, `LEA`s, or `BrIf`/`Select`.
pub(super) fn compute_folded_nodes(func: &ir::Function) -> Vec<bool> {
    let n = func.insts.len();
    let mut folded = vec![false; n];
    let mut mem_or_branch_uses = vec![0u16; n];

    for block in &func.blocks {
        let mut prev_inst: Option<ir::Value> = None;
        for &inst_val in &block.insts {
            let node = func.insts[inst_val.index()];
            match node.op {
                ir::Opcode::Load | ir::Opcode::LoadExt | ir::Opcode::Store => {
                    let ptr = ir::Value(node.args[0]);
                    mem_or_branch_uses[ptr.index()] += 1;
                }
                ir::Opcode::BrIf => {
                    let cond = ir::Value(node.args[0]);
                    if func.insts[cond.index()].op == ir::Opcode::ICmp
                        && func.value_type(ir::Value(func.insts[cond.index()].args[0])) != ir::Type::I128
                        && func.insts[cond.index()].use_count == 1
                        && prev_inst == Some(cond)
                    {
                        folded[cond.index()] = true;
                    }
                }
                ir::Opcode::Select => {
                    let cond = func.aux_value(&node);
                    if node.ty != ir::Type::I128
                        && func.insts[cond.index()].op == ir::Opcode::ICmp
                        && func.value_type(ir::Value(func.insts[cond.index()].args[0])) != ir::Type::I128
                        && func.insts[cond.index()].use_count == 1
                        && prev_inst == Some(cond)
                    {
                        folded[cond.index()] = true;
                    }
                }
                ir::Opcode::PtrAdd | ir::Opcode::Add if !node.has_inline_imm1() => {
                    let rhs = ir::Value(node.args[1]);
                    let rhs_node = func.insts[rhs.index()];
                    if rhs_node.op == ir::Opcode::Shl
                        && rhs_node.use_count == 1
                        && rhs_node.has_inline_imm1()
                        && matches!(rhs_node.inline_imm1(), 1..=3)
                        && prev_inst == Some(rhs)
                    {
                        folded[rhs.index()] = true;
                    }
                }
                _ => {}
            }
            prev_inst = Some(inst_val);
        }
    }

    // If a `PtrAdd` is ONLY used as the pointer operand of `Load`/`Store` instructions,
    // its address math (`base + idx * scale`) folds directly into every `Load`/`Store`'s SIB byte!
    for idx in 0..n {
        let node = func.insts[idx];
        if node.op == ir::Opcode::PtrAdd
            && node.use_count > 0
            && node.use_count == mem_or_branch_uses[idx]
        {
            folded[idx] = true;
            // And if `PtrAdd`'s base is a `StackSlot`, count `PtrAdd`'s use of `StackSlot` as a memory use too!
            // Only then: any other base must be in a register for `resolve_mem_operand`, so a
            // `PtrAdd` used by folded `PtrAdd`s still has to be computed.
            let base = ir::Value(node.args[0]);
            if func.insts[base.index()].op == ir::Opcode::StackSlot {
                mem_or_branch_uses[base.index()] += 1;
            }
        }
    }

    // If a `StackSlot` is ONLY used as the pointer operand of `Load`/`Store` (or folded `PtrAdd`),
    // it folds directly into `[rsp + sp_off + disp]`!
    for idx in 0..n {
        let node = func.insts[idx];
        if node.op == ir::Opcode::StackSlot
            && node.use_count > 0
            && node.use_count == mem_or_branch_uses[idx]
        {
            folded[idx] = true;
        }
    }

    folded
}

/// Folds `ptr_val` + `offset` into an x86-64 [`MemoryOperand<Gpr>`] (`[base + index * scale + disp]`).
///
/// Guarantees that at most `Gpr::R10` (`SCRATCH0`) is left live inside the returned `MemoryOperand`,
/// so `Gpr::R11` (`SCRATCH1`) remains available for `Store`'s value operand.
pub(super) fn resolve_mem_operand(
    code: &mut Vec<u8>,
    func: &ir::Function,
    ra: &RegAllocResult,
    folded: &[bool],
    ptr_val: ir::Value,
    offset: i32,
) -> MemoryOperand<Gpr> {
    let ptr_node = func.insts[ptr_val.index()];
    if ptr_node.op == ir::Opcode::StackSlot {
        let sp_off = ra.stack_slot_sp_offset(ptr_val).unwrap_or(0);
        return frame_mem(ra, sp_off + offset, 0);
    }
    if ptr_node.op == ir::Opcode::PtrAdd {
        let base_val = ir::Value(ptr_node.args[0]);
        let base_is_slot = func.insts[base_val.index()].op == ir::Opcode::StackSlot;

        if ptr_node.has_inline_imm1() && base_is_slot {
            let sp_off = ra.stack_slot_sp_offset(base_val).unwrap_or(0);
            return frame_mem(ra, sp_off + ptr_node.inline_imm1() + offset, 0);
        }
        if folded[ptr_val.index()] {
            if ptr_node.has_inline_imm1() {
                let base_reg = load_val_gpr(code, func, ra, base_val, Gpr::R10);
                return MemoryOperand::base_disp(base_reg, ptr_node.inline_imm1() + offset);
            }

            let (base_reg, base_off) = if base_is_slot {
                frame_base_disp(ra, ra.stack_slot_sp_offset(base_val).unwrap_or(0) + offset, 0)
            } else {
                (load_val_gpr(code, func, ra, base_val, Gpr::R10), offset)
            };

            let rhs_val = ir::Value(ptr_node.args[1]);
            if let Some((idx_reg, scale)) = try_extract_scaled_index(code, func, ra, rhs_val, Gpr::R11) {
                let mem = MemoryOperand::base_index_disp(base_reg, idx_reg, scale, base_off);
                if idx_reg == Gpr::R11 {
                    emit(code, encode::lea64(Gpr::R10, mem));
                    return MemoryOperand::base_disp(Gpr::R10, 0);
                }
                return mem;
            }
            let idx_reg = load_val_gpr(code, func, ra, rhs_val, Gpr::R11);
            if idx_reg.can_be_index() {
                let mem = MemoryOperand::base_index_disp(base_reg, idx_reg, Scale::S1, base_off);
                if idx_reg == Gpr::R11 {
                    emit(code, encode::lea64(Gpr::R10, mem));
                    return MemoryOperand::base_disp(Gpr::R10, 0);
                }
                return mem;
            }
        }
    }
    let base_reg = load_val_gpr(code, func, ra, ptr_val, Gpr::R10);
    MemoryOperand::base_disp(base_reg, offset)
}

pub(super) fn try_extract_scaled_index(
    code: &mut Vec<u8>,
    func: &ir::Function,
    ra: &RegAllocResult,
    val: ir::Value,
    scratch: Gpr,
) -> Option<(Gpr, Scale)> {
    let node = func.insts[val.index()];
    if node.op == ir::Opcode::Shl && node.has_inline_imm1() {
        let scale = match node.inline_imm1() {
            1 => Scale::S2,
            2 => Scale::S4,
            3 => Scale::S8,
            _ => return None,
        };
        let idx_reg = load_val_gpr(code, func, ra, ir::Value(node.args[0]), scratch);
        if idx_reg.can_be_index() {
            return Some((idx_reg, scale));
        }
    }
    None
}

pub(super) fn normalize_subword_x86(
    code: &mut Vec<u8>,
    dst: Gpr,
    src: Gpr,
    ty: ir::Type,
    is_signed: bool,
) -> Gpr {
    match ty {
        ir::Type::I1 => {
            emit(code, encode::movzx32_r8(dst, src));
            emit(code, encode::and64_ri(dst, 1));
            dst
        }
        ir::Type::I8 => {
            if is_signed {
                emit(code, encode::movsx64_r8(dst, src));
            } else {
                emit(code, encode::movzx32_r8(dst, src));
            }
            dst
        }
        ir::Type::I16 => {
            if is_signed {
                emit(code, encode::movsx64_r16(dst, src));
            } else {
                emit(code, encode::movzx32_r16(dst, src));
            }
            dst
        }
        ir::Type::I32 => {
            if is_signed {
                emit(code, encode::movsxd64_r32(dst, src));
            } else {
                emit(code, encode::mov32_rr(dst, src));
            }
            dst
        }
        _ => src,
    }
}

pub(super) fn normalize_imm_for_ty(imm: i32, ty: ir::Type, is_signed: bool) -> i64 {
    match ty {
        ir::Type::I1 => (imm & 1) as i64,
        ir::Type::I8 => {
            if is_signed {
                (imm as i8) as i64
            } else {
                (imm as u8) as i64
            }
        }
        ir::Type::I16 => {
            if is_signed {
                (imm as i16) as i64
            } else {
                (imm as u16) as i64
            }
        }
        ir::Type::I32 => {
            if is_signed {
                imm as i64
            } else {
                (imm as u32) as i64
            }
        }
        _ => imm as i64,
    }
}

pub(super) fn emit_icmp_flags(
    code: &mut Vec<u8>,
    func: &ir::Function,
    ra: &RegAllocResult,
    icmp_node: &ir::InstNode,
) -> CondCode {
    let int_cc = ir::IntCC::from_raw(icmp_node.subop).unwrap_or(ir::IntCC::Eq);
    let cc = map_int_cc(int_cc);
    let is_signed = matches!(
        int_cc,
        ir::IntCC::Slt | ir::IntCC::Sle | ir::IntCC::Sgt | ir::IntCC::Sge
    );
    let lhs_val = ir::Value(icmp_node.args[0]);
    let op_ty = func.value_type(lhs_val);
    let lhs_raw = load_val_gpr(code, func, ra, lhs_val, Gpr::R10);
    let lhs_reg = normalize_subword_x86(code, Gpr::R10, lhs_raw, op_ty, is_signed);
    if icmp_node.has_inline_imm1() {
        let imm64 = normalize_imm_for_ty(icmp_node.inline_imm1(), op_ty, is_signed);
        if imm64 == 0 && matches!(cc, CondCode::E | CondCode::NE | CondCode::L | CondCode::GE) {
            emit(code, encode::test64_rr(lhs_reg, lhs_reg));
        } else if let Ok(imm32) = i32::try_from(imm64) {
            emit(code, encode::cmp64_ri(lhs_reg, imm32));
        } else {
            emit_materialize_const(code, Gpr::R11, imm64);
            emit(code, encode::cmp64_rr(lhs_reg, Gpr::R11));
        }
    } else {
        let rhs_raw = load_val_gpr(code, func, ra, ir::Value(icmp_node.args[1]), Gpr::R11);
        let rhs_reg = normalize_subword_x86(code, Gpr::R11, rhs_raw, op_ty, is_signed);
        emit(code, encode::cmp64_rr(lhs_reg, rhs_reg));
    }
    cc
}

pub(super) const fn map_int_cc(cc: ir::IntCC) -> CondCode {
    match cc {
        ir::IntCC::Eq  => CondCode::E,
        ir::IntCC::Ne  => CondCode::NE,
        ir::IntCC::Slt => CondCode::L,
        ir::IntCC::Sle => CondCode::LE,
        ir::IntCC::Sgt => CondCode::G,
        ir::IntCC::Sge => CondCode::GE,
        ir::IntCC::Ult => CondCode::B,
        ir::IntCC::Ule => CondCode::BE,
        ir::IntCC::Ugt => CondCode::A,
        ir::IntCC::Uge => CondCode::AE,
    }
}

pub(super) fn emit_materialize_const(code: &mut Vec<u8>, dst: Gpr, val: i64) {
    if val == 0 {
        // 2-byte `xor r32, r32` zero-idiom (0 execution ports, breaks false dependencies):
        emit(code, encode::xor32_rr(dst, dst));
    } else if val > 0 && val <= (u32::MAX as i64) {
        // 5-byte `mov r32, imm32` (implicitly zero-extends to 64 bits!):
        emit(code, encode::mov32_ri(dst, val as u32 as i32));
    } else if val >= (i32::MIN as i64) && val <= (i32::MAX as i64) {
        // 7-byte `mov r64, sign_ext_imm32`:
        emit(code, encode::mov64_ri32(dst, val as i32));
    } else {
        // Full 10-byte `movabs r64, imm64`:
        emit(code, encode::movabs64_ri64(dst, val));
    }
}

/// Materializes `val` into `dst` without modifying EFLAGS (uses `mov r32, 0`
/// instead of `xor r32, r32` when `val == 0`).
pub(super) fn emit_materialize_const_preserve_flags(code: &mut Vec<u8>, dst: Gpr, val: i64) {
    if val >= 0 && val <= (u32::MAX as i64) {
        // 5-byte `mov r32, imm32` (implicitly zero-extends to 64 bits and leaves EFLAGS untouched):
        emit(code, encode::mov32_ri(dst, val as u32 as i32));
    } else if val >= (i32::MIN as i64) && val <= (i32::MAX as i64) {
        // 7-byte `mov r64, sign_ext_imm32`:
        emit(code, encode::mov64_ri32(dst, val as i32));
    } else {
        // Full 10-byte `movabs r64, imm64`:
        emit(code, encode::movabs64_ri64(dst, val));
    }
}

pub(super) fn emit_single_block_arg_move(
    code: &mut Vec<u8>,
    func: &ir::Function,
    ra: &RegAllocResult,
    param_val: ir::Value,
    arg_val: ir::Value,
    fp_scratch0: SimdReg,
) {
    let ty = func.insts[param_val.index()].ty;
    if ty == ir::Type::I128 {
        let sl = load_i128_half(code, func, ra, arg_val, false, Gpr::R10);
        let sh = load_i128_half(code, func, ra, arg_val, true, Gpr::R11);
        commit_i128_pair(code, ra, param_val, sl, sh);
        return;
    }
    if matches!(ty, ir::Type::F32 | ir::Type::F64 | ir::Type::V128) {
        if let Some(dst_xmm) = ra.loc(param_val).as_x86_simd() {
            let src_xmm = load_val_xmm(code, func, ra, arg_val, dst_xmm, Gpr::R10);
            if dst_xmm != src_xmm {
                emit(code, encode::movaps_rr(dst_xmm, src_xmm));
            }
        } else {
            let src_xmm = load_val_xmm(code, func, ra, arg_val, fp_scratch0, Gpr::R10);
            commit_dst_xmm(code, func, ra, param_val, src_xmm);
        }
    } else if let Some(dst_reg) = ra.loc(param_val).as_x86_gpr() {
        let src_reg = load_val_gpr(code, func, ra, arg_val, dst_reg);
        if dst_reg != src_reg {
            emit(code, encode::mov64_rr(dst_reg, src_reg));
        }
    } else {
        let src_reg = load_val_gpr(code, func, ra, arg_val, Gpr::R10);
        commit_dst_gpr(code, ra, param_val, src_reg);
    }
}

pub(super) fn emit_block_arg_moves(
    code: &mut Vec<u8>,
    func: &ir::Function,
    ra: &RegAllocResult,
    target_bb: ir::Block,
    args: &[ir::Value],
    fp_scratch0: SimdReg,
) {
    let params = &func.blocks[target_bb.index()].params;
    let n = params.len().min(args.len());
    if n == 0 {
        return;
    }

    let mut pending: Vec<(ir::Value, ir::Value)> = Vec::with_capacity(n);
    for (&param_val, &arg_val) in params[..n].iter().zip(args[..n].iter()) {
        let dst_loc = ra.loc(param_val);
        let src_loc = ra.loc(arg_val);
        let is_self_reg = dst_loc.is_reg() && dst_loc == src_loc;
        let is_self_spill = !dst_loc.is_reg()
            && !src_loc.is_reg()
            && ra.spill_sp_offset(param_val).is_some()
            && ra.spill_sp_offset(param_val) == ra.spill_sp_offset(arg_val);
        if is_self_reg || is_self_spill {
            continue;
        }
        pending.push((param_val, arg_val));
    }

    // Greedily schedule acyclic moves whose destination is not read by any other pending move:
    loop {
        let ready = (0..pending.len()).find(|&i| {
            let dst_val = pending[i].0;
            let dst_loc = ra.loc(dst_val);
            let dst_spill = ra.spill_sp_offset(dst_val);
            !(0..pending.len()).any(|j| {
                if j == i {
                    return false;
                }
                let src_val = pending[j].1;
                let src_loc = ra.loc(src_val);
                if dst_loc.is_reg() && locs_overlap(dst_loc, src_loc) {
                    return true;
                }
                if !dst_loc.is_reg() && dst_spill.is_some() && !src_loc.is_reg() {
                    return ra.spill_sp_offset(src_val) == dst_spill;
                }
                false
            })
        });
        if let Some(idx) = ready {
            let (param_val, arg_val) = pending.swap_remove(idx);
            emit_single_block_arg_move(code, func, ra, param_val, arg_val, fp_scratch0);
        } else {
            break;
        }
    }

    if pending.is_empty() {
        return;
    }

    // Any remaining moves form pure cycles: resolve safely via temporary stack pushes:
    let m = pending.len();
    let mut shifts = Vec::with_capacity(m);
    let mut cur_shift = 0i32;
    for &(param_val, arg_val) in &pending {
        shifts.push(cur_shift);
        let ty = func.insts[param_val.index()].ty;
        if ty == ir::Type::I128 {
            let sl = load_i128_half_shifted(code, func, ra, arg_val, false, Gpr::R10, cur_shift);
            let sh = load_i128_half_shifted(code, func, ra, arg_val, true, Gpr::R11, cur_shift);
            emit(code, encode::push64_r(sl));
            emit(code, encode::push64_r(sh));
            cur_shift += 16;
            continue;
        }
        if ty == ir::Type::V128 {
            let src_xmm = if let Some(x) = ra.loc(arg_val).as_x86_simd() {
                x
            } else if func.insts[arg_val.index()].op == ir::Opcode::Const {
                emit(code, encode::xorps_rr(fp_scratch0, fp_scratch0));
                fp_scratch0
            } else if let Some(sp_off) = ra.spill_sp_offset(arg_val) {
                let mem = frame_mem(ra, sp_off, cur_shift);
                emit(code, encode::movdqu_rm(fp_scratch0, mem));
                fp_scratch0
            } else {
                emit(code, encode::xorps_rr(fp_scratch0, fp_scratch0));
                fp_scratch0
            };
            emit(code, encode::sub64_ri(Gpr::Rsp, 16));
            emit(code, encode::movdqu_mr(MemoryOperand::base_disp(Gpr::Rsp, 0), src_xmm));
            cur_shift += 16;
            continue;
        }
        let sp_shift = cur_shift;
        if matches!(ty, ir::Type::F32 | ir::Type::F64) {
            if let Some(src_xmm) = ra.loc(arg_val).as_x86_simd() {
                emit(code, encode::movq_r64_xmm(Gpr::R10, src_xmm));
            } else if func.insts[arg_val.index()].op == ir::Opcode::Const {
                let bits = func.const_bits(arg_val).unwrap_or(0) as i64;
                emit_materialize_const(code, Gpr::R10, bits);
            } else if let Some(sp_off) = ra.spill_sp_offset(arg_val) {
                let mem = frame_mem(ra, sp_off, sp_shift);
                if ty == ir::Type::F32 {
                    emit(code, encode::mov32_rm(Gpr::R10, mem));
                } else {
                    emit(code, encode::mov64_rm(Gpr::R10, mem));
                }
            } else {
                emit(code, encode::xor32_rr(Gpr::R10, Gpr::R10));
            }
            emit(code, encode::push64_r(Gpr::R10));
        } else {
            let src_reg = if let Some(r) = ra.loc(arg_val).as_x86_gpr() {
                r
            } else if func.insts[arg_val.index()].op == ir::Opcode::StackSlot {
                let slot_off = ra.stack_slot_sp_offset(arg_val).unwrap_or(0);
                emit(code, encode::lea64(Gpr::R10, frame_mem(ra, slot_off, sp_shift)));
                Gpr::R10
            } else if func.insts[arg_val.index()].op == ir::Opcode::Const {
                let bits = func.const_bits(arg_val).unwrap_or(0) as i64;
                emit_materialize_const(code, Gpr::R10, bits);
                Gpr::R10
            } else if let Some(sp_off) = ra.spill_sp_offset(arg_val) {
                emit(code, encode::mov64_rm(Gpr::R10, frame_mem(ra, sp_off, sp_shift)));
                Gpr::R10
            } else {
                emit(code, encode::xor32_rr(Gpr::R10, Gpr::R10));
                Gpr::R10
            };
            emit(code, encode::push64_r(src_reg));
        }
        cur_shift += 8;
    }

    for k in (0..m).rev() {
        let param_val = pending[k].0;
        let sp_shift = shifts[k];
        let ty = func.insts[param_val.index()].ty;
        if ty == ir::Type::I128 {
            emit(code, encode::pop64_r(Gpr::R11)); // hi
            emit(code, encode::pop64_r(Gpr::R10)); // lo
            commit_i128_pair_shifted(code, ra, param_val, Gpr::R10, Gpr::R11, sp_shift);
            continue;
        }
        if ty == ir::Type::V128 {
            if let Some(dst_xmm) = ra.loc(param_val).as_x86_simd() {
                emit(code, encode::movdqu_rm(dst_xmm, MemoryOperand::base_disp(Gpr::Rsp, 0)));
                emit(code, encode::add64_ri(Gpr::Rsp, 16));
            } else {
                emit(code, encode::movdqu_rm(fp_scratch0, MemoryOperand::base_disp(Gpr::Rsp, 0)));
                emit(code, encode::add64_ri(Gpr::Rsp, 16));
                if let Some(sp_off) = ra.spill_sp_offset(param_val) {
                    let mem = frame_mem(ra, sp_off, sp_shift);
                    emit(code, encode::movdqu_mr(mem, fp_scratch0));
                }
            }
            continue;
        }
        emit(code, encode::pop64_r(Gpr::R10));
        if matches!(ty, ir::Type::F32 | ir::Type::F64) {
            if let Some(dst_xmm) = ra.loc(param_val).as_x86_simd() {
                emit(code, encode::movq_xmm_r64(dst_xmm, Gpr::R10));
            } else if let Some(sp_off) = ra.spill_sp_offset(param_val) {
                let mem = frame_mem(ra, sp_off, sp_shift);
                if ty == ir::Type::F32 {
                    emit(code, encode::mov32_mr(mem, Gpr::R10));
                } else {
                    emit(code, encode::mov64_mr(mem, Gpr::R10));
                }
            }
        } else if let Some(dst_reg) = ra.loc(param_val).as_x86_gpr() {
            emit(code, encode::mov64_rr(dst_reg, Gpr::R10));
        } else if let Some(sp_off) = ra.spill_sp_offset(param_val) {
            let mem = frame_mem(ra, sp_off, sp_shift);
            emit(code, encode::mov64_mr(mem, Gpr::R10));
        }
    }
}

#[inline]
pub(super) fn dst_xmm(ra: &RegAllocResult, val: ir::Value, scratch: SimdReg) -> SimdReg {
    ra.loc(val).as_x86_simd().unwrap_or(scratch)
}

pub(super) fn load_val_xmm(
    code: &mut Vec<u8>,
    func: &ir::Function,
    ra: &RegAllocResult,
    val: ir::Value,
    scratch: SimdReg,
    gpr_scratch: Gpr,
) -> SimdReg {
    if let Some(reg) = ra.loc(val).as_x86_simd() {
        return reg;
    }
    let node = func.insts[val.index()];
    if node.op == ir::Opcode::Const {
        let bits = func.const_bits(val).unwrap_or(0);
        if bits == 0 {
            emit(code, encode::xorps_rr(scratch, scratch));
        } else if node.ty == ir::Type::F32 {
            emit_materialize_const(code, gpr_scratch, (bits as u32) as i64);
            emit(code, encode::movd_xmm_r32(scratch, gpr_scratch));
        } else {
            emit_materialize_const(code, gpr_scratch, bits as i64);
            emit(code, encode::movq_xmm_r64(scratch, gpr_scratch));
        }
        return scratch;
    }
    if let Some(sp_off) = ra.spill_sp_offset(val) {
        let mem = frame_mem(ra, sp_off, 0);
        match node.ty {
            ir::Type::F32 => emit(code, encode::movss_rm(scratch, mem)),
            ir::Type::V128 => emit(code, encode::movdqu_rm(scratch, mem)),
            _ => emit(code, encode::movsd_rm(scratch, mem)),
        }
    }
    scratch
}

pub(super) fn commit_dst_xmm(
    code: &mut Vec<u8>,
    func: &ir::Function,
    ra: &RegAllocResult,
    val: ir::Value,
    src_reg: SimdReg,
) {
    if let Some(sp_off) = ra.spill_sp_offset(val) {
        let mem = frame_mem(ra, sp_off, 0);
        match func.insts[val.index()].ty {
            ir::Type::F32 => emit(code, encode::movss_mr(mem, src_reg)),
            ir::Type::V128 => emit(code, encode::movdqu_mr(mem, src_reg)),
            _ => emit(code, encode::movsd_mr(mem, src_reg)),
        }
    }
}

/// Returns the physical destination GPR for `val`, or `scratch` if `val` was spilled to the stack.
#[inline]
pub(super) fn dst_gpr(ra: &RegAllocResult, val: ir::Value, scratch: Gpr) -> Gpr {
    ra.loc(val).as_x86_gpr().unwrap_or(scratch)
}

/// Ensures `val` is in a physical GPR, loading from its spill slot or rematerializing `StackSlot`/`Const` into `scratch` if needed.
pub(super) fn load_val_gpr(
    code: &mut Vec<u8>,
    func: &ir::Function,
    ra: &RegAllocResult,
    val: ir::Value,
    scratch: Gpr,
) -> Gpr {
    load_val_gpr_impl(code, func, ra, val, scratch, false)
}

/// Like [`load_val_gpr`], but guaranteed not to modify EFLAGS (safe between a
/// flag-setting `cmp`/`test` and a flag-consuming `cmovcc`/`setcc`/`jcc`).
pub(super) fn load_val_gpr_preserve_flags(
    code: &mut Vec<u8>,
    func: &ir::Function,
    ra: &RegAllocResult,
    val: ir::Value,
    scratch: Gpr,
) -> Gpr {
    load_val_gpr_impl(code, func, ra, val, scratch, true)
}

fn load_val_gpr_impl(
    code: &mut Vec<u8>,
    func: &ir::Function,
    ra: &RegAllocResult,
    val: ir::Value,
    scratch: Gpr,
    preserve_flags: bool,
) -> Gpr {
    if let Some(reg) = ra.loc(val).as_x86_gpr() {
        return reg;
    }
    if let Some(sp_off) = ra.byval_sp_offset(val) {
        emit(
            code,
            encode::lea64(scratch, frame_mem(ra, sp_off, 0)),
        );
        return scratch;
    }
    let node = func.insts[val.index()];
    if node.op == ir::Opcode::StackSlot {
        let sp_off = ra.stack_slot_sp_offset(val).unwrap_or(0);
        emit(
            code,
            encode::lea64(scratch, frame_mem(ra, sp_off, 0)),
        );
        return scratch;
    }
    if node.op == ir::Opcode::Const {
        let bits = func.const_bits(val).unwrap_or(0) as i64;
        if preserve_flags {
            emit_materialize_const_preserve_flags(code, scratch, bits);
        } else {
            emit_materialize_const(code, scratch, bits);
        }
        return scratch;
    }
    if let Some(sp_off) = ra.spill_sp_offset(val) {
        let mem = frame_mem(ra, sp_off, 0);
        match node.ty {
            ir::Type::I1 | ir::Type::I8 => emit(code, encode::movzx32_rm8(scratch, mem)),
            ir::Type::I16               => emit(code, encode::movzx32_rm16(scratch, mem)),
            ir::Type::I32               => emit(code, encode::mov32_rm(scratch, mem)),
            _                           => emit(code, encode::mov64_rm(scratch, mem)),
        }
    }
    scratch
}

/// If `val` was spilled to the stack (`ArgLoc::Stack`), stores `src_reg` into `val`'s spill slot.
pub(super) fn commit_dst_gpr(code: &mut Vec<u8>, ra: &RegAllocResult, val: ir::Value, src_reg: Gpr) {
    if let Some(sp_off) = ra.spill_sp_offset(val) {
        let mem = frame_mem(ra, sp_off, 0);
        let size = match ra.loc(val) {
            obsidian_abi::ArgLoc::Stack { size, .. } => size,
            _ => 8,
        };
        match size {
            1 => emit(code, encode::mov8_mr(mem, src_reg)),
            2 => emit(code, encode::mov16_mr(mem, src_reg)),
            4 => emit(code, encode::mov32_mr(mem, src_reg)),
            _ => emit(code, encode::mov64_mr(mem, src_reg)),
        }
    }
}

#[inline]
pub(super) fn emit(code: &mut Vec<u8>, inst: EncodedInst) {
    code.extend_from_slice(inst.as_slice());
}

// =============================================================================
// Full 128-bit Integer (`i128` / `u128`) Lowering for x86-64
// =============================================================================

pub(super) fn locs_overlap(a: obsidian_abi::ArgLoc, b: obsidian_abi::ArgLoc) -> bool {
    use obsidian_abi::ArgLoc;
    match (a, b) {
        (ArgLoc::Reg { bank: b1, hw_reg: r1 }, ArgLoc::Reg { bank: b2, hw_reg: r2 }) => {
            b1 == b2 && r1 == r2
        }
        (
            ArgLoc::Reg { bank: b1, hw_reg: r1 },
            ArgLoc::RegPair { bank: b2, lo_reg, hi_reg },
        )
        | (
            ArgLoc::RegPair { bank: b2, lo_reg, hi_reg },
            ArgLoc::Reg { bank: b1, hw_reg: r1 },
        ) => b1 == b2 && (r1 == lo_reg || r1 == hi_reg),
        (
            ArgLoc::RegPair { bank: b1, lo_reg: l1, hi_reg: h1 },
            ArgLoc::RegPair { bank: b2, lo_reg: l2, hi_reg: h2 },
        ) => b1 == b2 && (l1 == l2 || l1 == h2 || h1 == l2 || h1 == h2),
        _ => false,
    }
}

pub(super) fn attach_module_call_attrs(
    module: &ir::Module,
    func: &ir::Function,
) -> Option<ir::Function> {
    let mut needed: Vec<(ir::Value, Vec<ir::ParamAttr>)> = Vec::new();
    for (idx, node) in func.insts.iter().enumerate() {
        let direct_sym = if node.op == ir::Opcode::Call {
            Some(ir::Sym(node.args[0]))
        } else if node.op == ir::Opcode::CallUnwind {
            let u = &func.call_unwinds[node.args[1] as usize];
            if u.callee_ptr.is_none() {
                Some(u.sym)
            } else {
                None
            }
        } else {
            None
        };
        if let Some(sym) = direct_sym {
            let call_val = ir::Value(idx as u32);
            if func.call_param_attrs(call_val).is_empty() {
                let attrs = module.symbol_param_attrs(sym);
                if !attrs.is_empty() {
                    needed.push((call_val, attrs.to_vec()));
                }
            }
        }
    }
    if needed.is_empty() {
        None
    } else {
        let mut cloned = func.clone();
        for (cv, attrs) in needed {
            cloned.set_call_param_attrs(cv, &attrs);
        }
        Some(cloned)
    }
}


/// Where a frame slot lives that is `sp_off` bytes above RSP as the prologue leaves it, now
/// that `pushed` more bytes have been pushed: RSP-relative, except in a function with a dynamic
/// allocation, whose RSP moves at run time; there it is RBP-relative (see `restore_sp_from_fp`).
pub(super) fn frame_base_disp(ra: &RegAllocResult, sp_off: i32, pushed: i32) -> (Gpr, i32) {
    if ra.has_dyn_alloc {
        (Gpr::Rbp, sp_off - fp_to_sp_bytes(ra))
    } else {
        (Gpr::Rsp, sp_off + pushed)
    }
}

/// [`frame_base_disp`] as a memory operand.
pub(super) fn frame_mem(ra: &RegAllocResult, sp_off: i32, pushed: i32) -> MemoryOperand<Gpr> {
    let (base, disp) = frame_base_disp(ra, sp_off, pushed);
    MemoryOperand::base_disp(base, disp)
}

/// In a function with a frame pointer: how far RBP is above RSP as the prologue leaves it.
/// RBP is pushed first and points at that push; the other callee-saved pushes and the fixed
/// frame lie below it.
pub(super) fn fp_to_sp_bytes(ra: &RegAllocResult) -> i32 {
    (ra.frame.callee_saved_count.saturating_sub(1) as i32) * 8 + ra.frame.sp_sub_bytes as i32
}
