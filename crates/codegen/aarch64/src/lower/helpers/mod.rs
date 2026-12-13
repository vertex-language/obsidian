//! Shared aarch64 instruction lowering, addressing, flag, and block-argument helpers.

mod phi_and_regs;

pub(super) use phi_and_regs::*;

use super::*;

/// Identifies single-use `Shl`, `ICmp`, `StackSlot`, and immediate `PtrAdd` nodes folded into downstream AArch64 instructions.
pub(super) fn compute_folded_nodes(func: &ir::Function) -> Vec<bool> {
    let n = func.insts.len();
    let mut folded = vec![false; n];
    let mut mem_uses = vec![0u16; n];

    for block in &func.blocks {
        let mut prev_inst: Option<ir::Value> = None;
        for &inst_val in &block.insts {
            let node = func.insts[inst_val.index()];
            match node.op {
                ir::Opcode::Load | ir::Opcode::LoadExt | ir::Opcode::Store => {
                    let ptr = ir::Value(node.args[0]);
                    mem_uses[ptr.index()] += 1;
                    let ptr_node = func.insts[ptr.index()];
                    if ptr_node.op == ir::Opcode::PtrAdd
                        && ptr_node.has_inline_imm1()
                        && ptr_node.use_count == 1
                        && prev_inst == Some(ptr)
                        && func.insts[ptr_node.args[0] as usize].op != ir::Opcode::StackSlot
                    {
                        folded[ptr.index()] = true;
                    }
                }
                ir::Opcode::PtrAdd | ir::Opcode::Add | ir::Opcode::Sub | ir::Opcode::And | ir::Opcode::Or | ir::Opcode::Xor
                    if !node.has_inline_imm1() && node.ty != ir::Type::I128 =>
                {
                    let rhs = ir::Value(node.args[1]);
                    let rhs_node = func.insts[rhs.index()];
                    if matches!(rhs_node.op, ir::Opcode::Shl | ir::Opcode::ShrU)
                        && rhs_node.use_count == 1
                        && rhs_node.has_inline_imm1()
                        && (rhs_node.inline_imm1() as u32) < 64
                        && prev_inst == Some(rhs)
                    {
                        folded[rhs.index()] = true;
                    }
                }
                ir::Opcode::BrIf => {
                    let cond = ir::Value(node.args[0]);
                    let cond_node = func.insts[cond.index()];
                    if matches!(cond_node.op, ir::Opcode::ICmp | ir::Opcode::FCmp)
                        && !(cond_node.op == ir::Opcode::ICmp
                            && func.value_type(ir::Value(cond_node.args[0])) == ir::Type::I128)
                        && cond_node.use_count == 1
                        && prev_inst == Some(cond)
                    {
                        folded[cond.index()] = true;
                    }
                }
                ir::Opcode::Select => {
                    let cond = func.aux_value(&node);
                    let cond_node = func.insts[cond.index()];
                    if node.ty != ir::Type::I128
                        && matches!(cond_node.op, ir::Opcode::ICmp | ir::Opcode::FCmp)
                        && !(cond_node.op == ir::Opcode::ICmp
                            && func.value_type(ir::Value(cond_node.args[0])) == ir::Type::I128)
                        && cond_node.use_count == 1
                        && prev_inst == Some(cond)
                    {
                        folded[cond.index()] = true;
                    }
                }
                _ => {}
            }
            prev_inst = Some(inst_val);
        }
    }

    for idx in 0..n {
        let node = func.insts[idx];
        if node.op == ir::Opcode::PtrAdd
            && node.has_inline_imm1()
            && node.use_count > 0
            && node.use_count == mem_uses[idx]
            && func.insts[node.args[0] as usize].op == ir::Opcode::StackSlot
        {
            folded[idx] = true;
            let base = ir::Value(node.args[0]);
            mem_uses[base.index()] += 1;
        }
    }

    for idx in 0..n {
        let node = func.insts[idx];
        if node.op == ir::Opcode::StackSlot
            && node.use_count > 0
            && node.use_count == mem_uses[idx]
        {
            folded[idx] = true;
        }
    }

    folded
}

/// Adjusts `SP` by `bytes` (`SUB` when `is_sub == true`, `ADD` when `is_sub == false`),
/// supporting frame sizes up to 16 MiB via AArch64 `shift12` (`LSL #12`).
pub(super) fn emit_sp_adjust(code: &mut Vec<u8>, is_sub: bool, bytes: u32) {
    let hi12 = ((bytes >> 12) & 0xFFF) as u16;
    let lo12 = (bytes & 0xFFF) as u16;
    if hi12 > 0 {
        if is_sub {
            emit(code, encode::sub64_imm(GprOrSp::Sp, GprOrSp::Sp, hi12, true));
        } else {
            emit(code, encode::add64_imm(GprOrSp::Sp, GprOrSp::Sp, hi12, true));
        }
    }
    if lo12 > 0 {
        if is_sub {
            emit(code, encode::sub64_imm(GprOrSp::Sp, GprOrSp::Sp, lo12, false));
        } else {
            emit(code, encode::add64_imm(GprOrSp::Sp, GprOrSp::Sp, lo12, false));
        }
    }
}

/// Computes `dst = base + offset` for any signed 32-bit `offset`, where `base` can be `SP` or a `Gpr`.
/// `sp = x29 - below`: back to the SP the prologue left, from the frame
/// record, after `stack.alloc_dyn` moved SP. Uses only `X17`.
pub(super) fn emit_sp_from_fp(code: &mut Vec<u8>, below: u32) {
    if below == 0 {
        emit(code, encode::mov_sp_gpr(Gpr::FP));
        return;
    }
    emit_base_plus_offset(code, Gpr::X17, GprOrSp::Gpr(Gpr::FP), -(below as i32));
    emit(code, encode::mov_sp_gpr(Gpr::X17));
}

pub(super) fn emit_base_plus_offset(code: &mut Vec<u8>, dst: Gpr, base: GprOrSp, offset: i32) {
    let dst_sp = GprOrSp::Gpr(dst);
    if offset == 0 {
        match base {
            GprOrSp::Sp => emit(code, encode::add64_imm(dst_sp, GprOrSp::Sp, 0, false)),
            GprOrSp::Gpr(b) if b != dst => emit(code, encode::mov64_rr(dst, b)),
            GprOrSp::Gpr(_) => {}
        }
        return;
    }

    let is_neg = offset < 0;
    let abs_off = offset.unsigned_abs();
    if abs_off <= 0xFF_FFFF {
        let hi12 = ((abs_off >> 12) & 0xFFF) as u16;
        let lo12 = (abs_off & 0xFFF) as u16;
        let mut cur_base = base;
        if hi12 > 0 {
            if is_neg {
                emit(code, encode::sub64_imm(dst_sp, cur_base, hi12, true));
            } else {
                emit(code, encode::add64_imm(dst_sp, cur_base, hi12, true));
            }
            cur_base = dst_sp;
        }
        if lo12 > 0 {
            if is_neg {
                emit(code, encode::sub64_imm(dst_sp, cur_base, lo12, false));
            } else {
                emit(code, encode::add64_imm(dst_sp, cur_base, lo12, false));
            }
        }
    } else {
        // Materialize large 32-bit offset into `X17` (or `dst` if `base` does not alias `dst`):
        let base_gpr = match base {
            GprOrSp::Sp => {
                emit(code, encode::add64_imm(GprOrSp::Gpr(Gpr::X16), GprOrSp::Sp, 0, false));
                Gpr::X16
            }
            GprOrSp::Gpr(g) => g,
        };
        emit_materialize_const(code, Gpr::X17, (offset as i64) as u64);
        emit(
            code,
            encode::add64_shifted(
                GprOrXzr::Gpr(dst),
                GprOrXzr::Gpr(base_gpr),
                GprOrXzr::Gpr(Gpr::X17),
                Shift::NONE,
            ),
        );
    }
}

/// Resolves `ptr_val` + `extra_offset` into an AArch64 `(base: GprOrSp, total_offset: i32)`,
/// folding `StackSlot` (`[sp, #slot_off]`) and immediate `PtrAdd` chains in $O(1)$.
pub(super) fn resolve_base_and_offset(
    code: &mut Vec<u8>,
    func: &ir::Function,
    ra: &RegAllocResult,
    folded: &[bool],
    ptr_val: ir::Value,
    extra_offset: i32,
) -> (GprOrSp, i32) {
    let ptr_node = func.insts[ptr_val.index()];
    if ptr_node.op == ir::Opcode::StackSlot {
        let sp_off = ra.stack_slot_sp_offset(ptr_val).unwrap_or(0);
        return (frame_reg(ra), frame_off(ra, sp_off + extra_offset, 0));
    }
    if ptr_node.op == ir::Opcode::PtrAdd && ptr_node.has_inline_imm1() {
        let base_val = ir::Value(ptr_node.args[0]);
        let imm = ptr_node.inline_imm1();
        if func.insts[base_val.index()].op == ir::Opcode::StackSlot {
            let sp_off = ra.stack_slot_sp_offset(base_val).unwrap_or(0);
            return (frame_reg(ra), frame_off(ra, sp_off + imm + extra_offset, 0));
        }
        if folded[ptr_val.index()] {
            let base_reg = load_val_gpr(code, func, ra, base_val, Gpr::X16);
            return (GprOrSp::Gpr(base_reg), imm + extra_offset);
        }
    }
    let base_reg = load_val_gpr(code, func, ra, ptr_val, Gpr::X16);
    (GprOrSp::Gpr(base_reg), extra_offset)
}

/// Emits a 1-, 2-, 4-, or 8-byte AArch64 memory load (zero- or sign-extending),
/// automatically folding out-of-range offsets into `X16` when needed.
pub(super) fn emit_aarch64_load(
    code: &mut Vec<u8>,
    dst_reg: Gpr,
    base: GprOrSp,
    offset: i32,
    ty: ir::Type,
    ext: Option<ir::LoadExtKind>,
) {
    let rt = GprOrXzr::Gpr(dst_reg);
    let (scale, is_signed): (i32, bool) = match ext {
        Some(ir::LoadExtKind::U8)  => (1, false),
        Some(ir::LoadExtKind::S8)  => (1, true),
        Some(ir::LoadExtKind::U16) => (2, false),
        Some(ir::LoadExtKind::S16) => (2, true),
        Some(ir::LoadExtKind::U32) => (4, false),
        Some(ir::LoadExtKind::S32) => (4, true),
        None => match ty {
            ir::Type::I1 | ir::Type::I8 => (1, false),
            ir::Type::I16               => (2, false),
            ir::Type::I32               => (4, false),
            _                           => (8, false),
        },
    };

    // Fast path 1: 12-bit scaled unsigned immediate (`0..=4095 * scale`):
    if offset >= 0 && (offset % scale) == 0 && (offset / scale) <= 4095 {
        let uimm = (offset / scale) as u16;
        match (scale, is_signed) {
            (1, false) => emit(code, encode::ldrb_uimm(rt, base, uimm)),
            (1, true)  => emit(code, encode::ldrsb64_uimm(rt, base, uimm)),
            (2, false) => emit(code, encode::ldrh_uimm(rt, base, uimm)),
            (2, true)  => emit(code, encode::ldrsh64_uimm(rt, base, uimm)),
            (4, false) => emit(code, encode::ldr32_uimm(rt, base, uimm)),
            (4, true)  => emit(code, encode::ldrsw64_uimm(rt, base, uimm)),
            _          => emit(code, encode::ldr64_uimm(rt, base, uimm)),
        }
        return;
    }

    // Fast path 2: 9-bit unscaled signed immediate (`-256..=255`):
    if (-256..=255).contains(&offset) {
        let simm9 = offset as i16;
        match (scale, is_signed) {
            (1, false) => emit(code, encode::ldurb(rt, base, simm9)),
            (1, true)  => emit(code, encode::ldursb64(rt, base, simm9)),
            (2, false) => emit(code, encode::ldurh(rt, base, simm9)),
            (2, true)  => emit(code, encode::ldursh64(rt, base, simm9)),
            (4, false) => emit(code, encode::ldur32(rt, base, simm9)),
            (4, true)  => emit(code, encode::ldursw64(rt, base, simm9)),
            _          => emit(code, encode::ldur64(rt, base, simm9)),
        }
        return;
    }

    // General path: materialize effective address `base + offset` directly into `dst_reg` and load
    // `[dst_reg, #0]`. Using `dst_reg` avoids clobbering `X16`/`X17` when a caller holds another
    // operand (e.g. a Store destination pointer) in `X16` while loading a spilled value into `X17`!
    emit_base_plus_offset(code, dst_reg, base, offset);
    let addr_base = GprOrSp::Gpr(dst_reg);
    match (scale, is_signed) {
        (1, false) => emit(code, encode::ldrb_uimm(rt, addr_base, 0)),
        (1, true)  => emit(code, encode::ldrsb64_uimm(rt, addr_base, 0)),
        (2, false) => emit(code, encode::ldrh_uimm(rt, addr_base, 0)),
        (2, true)  => emit(code, encode::ldrsh64_uimm(rt, addr_base, 0)),
        (4, false) => emit(code, encode::ldr32_uimm(rt, addr_base, 0)),
        (4, true)  => emit(code, encode::ldrsw64_uimm(rt, addr_base, 0)),
        _          => emit(code, encode::ldr64_uimm(rt, addr_base, 0)),
    }
}

/// Emits a 1-, 2-, 4-, or 8-byte AArch64 memory store,
/// automatically folding out-of-range offsets into `X16` when needed (leaving `X17` intact).
pub(super) fn emit_aarch64_store(
    code: &mut Vec<u8>,
    src_reg: Gpr,
    base: GprOrSp,
    offset: i32,
    ty: ir::Type,
) {
    let rt = GprOrXzr::Gpr(src_reg);
    let scale: i32 = match ty {
        ir::Type::I1 | ir::Type::I8 => 1,
        ir::Type::I16               => 2,
        ir::Type::I32               => 4,
        _                           => 8,
    };

    if offset >= 0 && (offset % scale) == 0 && (offset / scale) <= 4095 {
        let uimm = (offset / scale) as u16;
        match scale {
            1 => emit(code, encode::strb_uimm(rt, base, uimm)),
            2 => emit(code, encode::strh_uimm(rt, base, uimm)),
            4 => emit(code, encode::str32_uimm(rt, base, uimm)),
            _ => emit(code, encode::str64_uimm(rt, base, uimm)),
        }
        return;
    }

    if (-256..=255).contains(&offset) {
        let simm9 = offset as i16;
        match scale {
            1 => emit(code, encode::sturb(rt, base, simm9)),
            2 => emit(code, encode::sturh(rt, base, simm9)),
            4 => emit(code, encode::stur32(rt, base, simm9)),
            _ => emit(code, encode::stur64(rt, base, simm9)),
        }
        return;
    }

    let addr_gpr = if src_reg == Gpr::X16 { Gpr::X17 } else { Gpr::X16 };
    emit_base_plus_offset(code, addr_gpr, base, offset);
    let addr_base = GprOrSp::Gpr(addr_gpr);
    match scale {
        1 => emit(code, encode::strb_uimm(rt, addr_base, 0)),
        2 => emit(code, encode::strh_uimm(rt, addr_base, 0)),
        4 => emit(code, encode::str32_uimm(rt, addr_base, 0)),
        _ => emit(code, encode::str64_uimm(rt, addr_base, 0)),
    }
}

pub(super) fn resolve_shifted_reg(
    code: &mut Vec<u8>,
    func: &ir::Function,
    ra: &RegAllocResult,
    folded: &[bool],
    val: ir::Value,
    scratch: Gpr,
) -> (Gpr, Shift) {
    let node = func.insts[val.index()];
    if folded[val.index()] && node.use_count == 1 && node.has_inline_imm1() {
        let amt = (node.inline_imm1() & 0x3F) as u8;
        match node.op {
            ir::Opcode::Shl => {
                let inner = load_val_gpr(code, func, ra, ir::Value(node.args[0]), scratch);
                return (inner, Shift::lsl(amt));
            }
            ir::Opcode::ShrU => {
                let inner = load_val_gpr(code, func, ra, ir::Value(node.args[0]), scratch);
                return (inner, Shift::lsr(amt));
            }
            _ => {}
        }
    }
    (load_val_gpr(code, func, ra, val, scratch), Shift::NONE)
}

pub(super) fn normalize_subword_aarch64(
    code: &mut Vec<u8>,
    dst: Gpr,
    src: Gpr,
    ty: ir::Type,
    is_signed: bool,
) -> Gpr {
    let rd = GprOrXzr::Gpr(dst);
    let rn = GprOrXzr::Gpr(src);
    match ty {
        ir::Type::I1 => {
            emit(code, encode::ubfm64(rd, rn, 0, 0));
            dst
        }
        ir::Type::I8 => {
            if is_signed {
                emit(code, encode::sxtb64(rd, rn));
            } else {
                emit(code, encode::uxtb(rd, rn));
            }
            dst
        }
        ir::Type::I16 => {
            if is_signed {
                emit(code, encode::sxth64(rd, rn));
            } else {
                emit(code, encode::uxth(rd, rn));
            }
            dst
        }
        ir::Type::I32 => {
            if is_signed {
                emit(code, encode::sxtw64(rd, rn));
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
    let lhs_raw = load_val_gpr(code, func, ra, lhs_val, Gpr::X16);
    let lhs = normalize_subword_aarch64(code, Gpr::X16, lhs_raw, op_ty, is_signed);
    if icmp_node.has_inline_imm1() {
        let imm = normalize_imm_for_ty(icmp_node.inline_imm1(), op_ty, is_signed);
        if (0..=4095).contains(&imm) {
            emit(code, encode::cmp64_imm(GprOrSp::Gpr(lhs), imm as u16, false));
        } else {
            emit_materialize_const(code, Gpr::X17, imm as u64);
            emit(
                code,
                encode::cmp64_shifted(GprOrXzr::Gpr(lhs), GprOrXzr::Gpr(Gpr::X17), Shift::NONE),
            );
        }
    } else {
        let rhs_raw = load_val_gpr(code, func, ra, ir::Value(icmp_node.args[1]), Gpr::X17);
        let rhs = normalize_subword_aarch64(code, Gpr::X17, rhs_raw, op_ty, is_signed);
        emit(
            code,
            encode::cmp64_shifted(GprOrXzr::Gpr(lhs), GprOrXzr::Gpr(rhs), Shift::NONE),
        );
    }
    cc
}

pub(super) const fn map_int_cc(cc: ir::IntCC) -> CondCode {
    match cc {
        ir::IntCC::Eq  => CondCode::EQ,
        ir::IntCC::Ne  => CondCode::NE,
        ir::IntCC::Slt => CondCode::LT,
        ir::IntCC::Sle => CondCode::LE,
        ir::IntCC::Sgt => CondCode::GT,
        ir::IntCC::Sge => CondCode::GE,
        ir::IntCC::Ult => CondCode::LO,
        ir::IntCC::Ule => CondCode::LS,
        ir::IntCC::Ugt => CondCode::HI,
        ir::IntCC::Uge => CondCode::HS,
    }
}

pub(super) fn emit_materialize_const(code: &mut Vec<u8>, dst: Gpr, bits: u64) {
    let rd = GprOrXzr::Gpr(dst);
    if bits == 0 {
        emit(code, encode::movz64(rd, 0, 0));
        return;
    }
    if bits == u64::MAX {
        emit(code, encode::movn64(rd, 0, 0));
        return;
    }

    let mut first = true;
    for hw in 0..4u8 {
        let chunk = ((bits >> (hw * 16)) & 0xFFFF) as u16;
        if chunk != 0 {
            if first {
                emit(code, encode::movz64(rd, chunk, hw));
                first = false;
            } else {
                emit(code, encode::movk64(rd, chunk, hw));
            }
        }
    }
}


/// Bytes from `x29` (the frame record) down to the SP the prologue leaves:
/// the callee-saved pairs and the locals area.
pub(in crate::lower) fn fp_to_sp_bytes(ra: &RegAllocResult) -> u32 {
    let pairs = (ra.dirty_callee_saved_mask & 0x7FFF_FFFF).count_ones().div_ceil(2);
    16 * pairs + ra.frame.sp_sub_bytes
}

/// The base register for frame slots (spills, stack slots, incoming stack
/// arguments). `stack.alloc_dyn` moves SP by a runtime amount, so a function
/// that uses it reaches its frame from `x29` instead.
pub(in crate::lower) fn frame_reg(ra: &RegAllocResult) -> GprOrSp {
    if ra.has_dyn_alloc { GprOrSp::Gpr(Gpr::FP) } else { GprOrSp::Sp }
}

/// The offset from [`frame_reg`] of a frame location `sp_off` bytes above the
/// SP the prologue left, while `pushed` more bytes are pushed below it.
pub(in crate::lower) fn frame_off(ra: &RegAllocResult, sp_off: i32, pushed: i32) -> i32 {
    if ra.has_dyn_alloc { sp_off - fp_to_sp_bytes(ra) as i32 } else { sp_off + pushed }
}
