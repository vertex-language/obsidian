//! Constant Folding, Algebraic Identity Simplification, and Strength Reduction.

use alloc::vec;
use alloc::vec::Vec;
use obsidian_ir::{FloatCC, Function, InstFlags, IntCC, Opcode, Type, Value};

use crate::{apply_value_substitutions, kill_inst, prune_tombstones, rewrite_as_const};

/// Simplifies instructions across `func` via constant folding, algebraic identities,
/// and power-of-2 strength reduction. Returns the number of instructions simplified.
pub fn simplify_instructions(func: &mut Function) -> usize {
    let mut simplified = 0usize;
    let mut subst: Vec<Option<Value>> = vec![None; func.insts.len()];
    let mut has_subst = false;

    for b in 0..func.blocks.len() {
        let insts = func.blocks[b].insts.clone();
        for inst_val in insts {
            let idx = inst_val.index();
            let node = func.insts[idx];
            if node.op == Opcode::Tombstone
                || node.op == Opcode::Const
                || node.has_second_result()
                || node.ty == Type::I128
                || node.ty == Type::V128
                || (node.op == Opcode::ICmp && func.value_type(Value(node.args[0])) == Type::I128)
            {
                continue;
            }

            // 1. Try constant folding:
            if let Some(const_bits) = try_fold_const(func, &node) {
                rewrite_as_const(func, inst_val, node.ty, const_bits);
                simplified += 1;
                continue;
            }

            // 2. Try algebraic identity / copy replacement (`inst => existing_val` or `Const(0)`):
            match try_algebraic_identity(func, &node) {
                Some(Identity::ReplaceWith(v)) => {
                    subst[idx] = Some(v);
                    kill_inst(func, inst_val);
                    has_subst = true;
                    simplified += 1;
                    continue;
                }
                Some(Identity::ConstBits(bits)) => {
                    rewrite_as_const(func, inst_val, node.ty, bits);
                    simplified += 1;
                    continue;
                }
                Some(Identity::StrengthReduce { op, lhs, imm }) => {
                    func.insts[idx].op = op;
                    func.insts[idx].flags |= InstFlags::INLINE_IMM1;
                    func.insts[idx].args[0] = lhs.0;
                    func.insts[idx].args[1] = imm as u32;
                    simplified += 1;
                    continue;
                }
                Some(Identity::InvertICmp(inner_val)) => {
                    let inner = func.insts[inner_val.index()];
                    if let Some(inv_cc) = IntCC::from_raw(inner.subop).map(invert_int_cc) {
                        func.insts[idx].op = Opcode::ICmp;
                        func.insts[idx].ty = Type::I1;
                        func.insts[idx].subop = inv_cc as u8;
                        func.insts[idx].flags = inner.flags;
                        func.insts[idx].args = inner.args;
                        simplified += 1;
                        continue;
                    }
                }
                None => {}
            }
        }
    }

    if has_subst {
        apply_value_substitutions(func, &subst);
        prune_tombstones(func);
    }
    simplified
}

enum Identity {
    ReplaceWith(Value),
    ConstBits(u64),
    StrengthReduce { op: Opcode, lhs: Value, imm: i32 },
    InvertICmp(Value),
}

fn invert_int_cc(cc: IntCC) -> IntCC {
    match cc {
        IntCC::Eq => IntCC::Ne,
        IntCC::Ne => IntCC::Eq,
        IntCC::Ult => IntCC::Uge,
        IntCC::Ule => IntCC::Ugt,
        IntCC::Ugt => IntCC::Ule,
        IntCC::Uge => IntCC::Ult,
        IntCC::Slt => IntCC::Sge,
        IntCC::Sle => IntCC::Sgt,
        IntCC::Sgt => IntCC::Sle,
        IntCC::Sge => IntCC::Slt,
    }
}

fn rhs_const_with(
    node: &obsidian_ir::InstNode,
    get_const: &mut impl FnMut(Value) -> Option<u64>,
) -> Option<u64> {
    if node.has_inline_imm1() {
        Some((node.inline_imm1() as i64) as u64)
    } else {
        get_const(Value(node.args[1]))
    }
}

fn rhs_const(func: &Function, node: &obsidian_ir::InstNode) -> Option<u64> {
    rhs_const_with(node, &mut |v| func.const_bits(v))
}

fn mask_for_ty(ty: Type, v: u64) -> u64 {
    match ty {
        Type::I1 => v & 1,
        Type::I8 => v & 0xFF,
        Type::I16 => v & 0xFFFF,
        Type::I32 => v & 0xFFFF_FFFF,
        _ => v,
    }
}

fn sign_ext_for_ty(ty: Type, v: u64) -> i64 {
    match ty {
        Type::I1 => {
            if (v & 1) != 0 {
                -1
            } else {
                0
            }
        }
        Type::I8 => (v as i8) as i64,
        Type::I16 => (v as i16) as i64,
        Type::I32 => (v as i32) as i64,
        _ => v as i64,
    }
}

fn bit_width(ty: Type) -> u32 {
    match ty {
        Type::I1 => 1,
        Type::I8 => 8,
        Type::I16 => 16,
        Type::I32 => 32,
        _ => 64,
    }
}

fn try_fold_const(func: &Function, node: &obsidian_ir::InstNode) -> Option<u64> {
    try_fold_const_with(func, node, |v| func.const_bits(v))
}

/// Attempts to constant-fold `node` using an arbitrary constant-lookup oracle `get_const`
/// (shared between local `simplify` and global `sccp`).
pub(crate) fn try_fold_const_with(
    func: &Function,
    node: &obsidian_ir::InstNode,
    mut get_const: impl FnMut(Value) -> Option<u64>,
) -> Option<u64> {
    match node.op {
        Opcode::Add => {
            let a = get_const(Value(node.args[0]))?;
            let b = rhs_const_with(node, &mut get_const)?;
            Some(mask_for_ty(node.ty, a.wrapping_add(b)))
        }
        Opcode::Sub => {
            let a = get_const(Value(node.args[0]))?;
            let b = rhs_const_with(node, &mut get_const)?;
            Some(mask_for_ty(node.ty, a.wrapping_sub(b)))
        }
        Opcode::Mul => {
            let a = get_const(Value(node.args[0]))?;
            let b = rhs_const_with(node, &mut get_const)?;
            Some(mask_for_ty(node.ty, a.wrapping_mul(b)))
        }
        Opcode::DivU => {
            let a = mask_for_ty(node.ty, get_const(Value(node.args[0]))?);
            let b = mask_for_ty(node.ty, rhs_const_with(node, &mut get_const)?);
            if b == 0 {
                return None;
            }
            Some(mask_for_ty(node.ty, a / b))
        }
        Opcode::RemU => {
            let a = mask_for_ty(node.ty, get_const(Value(node.args[0]))?);
            let b = mask_for_ty(node.ty, rhs_const_with(node, &mut get_const)?);
            if b == 0 {
                return None;
            }
            Some(mask_for_ty(node.ty, a % b))
        }
        Opcode::DivS => {
            let a = sign_ext_for_ty(node.ty, get_const(Value(node.args[0]))?);
            let b = sign_ext_for_ty(node.ty, rhs_const_with(node, &mut get_const)?);
            if b == 0 || (a == i64::MIN && b == -1) {
                return None;
            }
            Some(mask_for_ty(node.ty, a.wrapping_div(b) as u64))
        }
        Opcode::RemS => {
            let a = sign_ext_for_ty(node.ty, get_const(Value(node.args[0]))?);
            let b = sign_ext_for_ty(node.ty, rhs_const_with(node, &mut get_const)?);
            if b == 0 || (a == i64::MIN && b == -1) {
                return None;
            }
            Some(mask_for_ty(node.ty, a.wrapping_rem(b) as u64))
        }
        Opcode::And => {
            let a = get_const(Value(node.args[0]))?;
            let b = rhs_const_with(node, &mut get_const)?;
            Some(mask_for_ty(node.ty, a & b))
        }
        Opcode::Or => {
            let a = get_const(Value(node.args[0]))?;
            let b = rhs_const_with(node, &mut get_const)?;
            Some(mask_for_ty(node.ty, a | b))
        }
        Opcode::Xor => {
            let a = get_const(Value(node.args[0]))?;
            let b = rhs_const_with(node, &mut get_const)?;
            Some(mask_for_ty(node.ty, a ^ b))
        }
        Opcode::Shl => {
            let a = get_const(Value(node.args[0]))?;
            let b = rhs_const_with(node, &mut get_const)? as u32;
            let w = bit_width(node.ty).max(32);
            Some(mask_for_ty(node.ty, a.wrapping_shl(b % w)))
        }
        Opcode::ShrU => {
            let a = mask_for_ty(node.ty, get_const(Value(node.args[0]))?);
            let b = rhs_const_with(node, &mut get_const)? as u32;
            let w = bit_width(node.ty).max(32);
            Some(mask_for_ty(node.ty, a.wrapping_shr(b % w)))
        }
        Opcode::ShrS => {
            let a = sign_ext_for_ty(node.ty, get_const(Value(node.args[0]))?);
            let b = rhs_const_with(node, &mut get_const)? as u32;
            let w = bit_width(node.ty).max(32);
            Some(mask_for_ty(node.ty, a.wrapping_shr(b % w) as u64))
        }
        Opcode::Neg => {
            let a = get_const(Value(node.args[0]))?;
            match node.ty {
                Type::F16 => Some((a as u16 ^ 0x8000) as u64),
                Type::Bf16 => Some((a as u16 ^ 0x8000) as u64),
                Type::F32 => Some(((-f32::from_bits(a as u32)).to_bits()) as u64),
                Type::F64 => Some((-f64::from_bits(a)).to_bits()),
                _ => Some(mask_for_ty(node.ty, (-(a as i64)) as u64)),
            }
        }
        Opcode::Abs => {
            let a = get_const(Value(node.args[0]))?;
            match node.ty {
                Type::F16 | Type::Bf16 => Some((a as u16 & 0x7FFF) as u64),
                Type::F32 => Some((a as u32 & 0x7FFF_FFFF) as u64),
                Type::F64 => Some(a & 0x7FFF_FFFF_FFFF_FFFF),
                _ => {
                    let s = sign_ext_for_ty(node.ty, a);
                    Some(mask_for_ty(node.ty, s.wrapping_abs() as u64))
                }
            }
        }
        Opcode::Not => {
            let a = get_const(Value(node.args[0]))?;
            Some(mask_for_ty(node.ty, !a))
        }
        Opcode::ExtU => {
            let src_val = Value(node.args[0]);
            let a = get_const(src_val)?;
            let src_ty = func.value_type(src_val);
            Some(mask_for_ty(node.ty, mask_for_ty(src_ty, a)))
        }
        Opcode::ExtS => {
            let src_val = Value(node.args[0]);
            let a = get_const(src_val)?;
            let src_ty = func.value_type(src_val);
            Some(mask_for_ty(node.ty, sign_ext_for_ty(src_ty, a) as u64))
        }
        Opcode::Trunc => {
            let a = get_const(Value(node.args[0]))?;
            Some(mask_for_ty(node.ty, a))
        }
        Opcode::ICmp => {
            let lhs_val = Value(node.args[0]);
            let a = get_const(lhs_val)?;
            let b = rhs_const_with(node, &mut get_const)?;
            let op_ty = func.value_type(lhs_val);
            let cc = IntCC::from_raw(node.subop)?;
            let au = mask_for_ty(op_ty, a);
            let bu = mask_for_ty(op_ty, b);
            let as_ = sign_ext_for_ty(op_ty, a);
            let bs_ = sign_ext_for_ty(op_ty, b);
            let res = match cc {
                IntCC::Eq => au == bu,
                IntCC::Ne => au != bu,
                IntCC::Ult => au < bu,
                IntCC::Ule => au <= bu,
                IntCC::Ugt => au > bu,
                IntCC::Uge => au >= bu,
                IntCC::Slt => as_ < bs_,
                IntCC::Sle => as_ <= bs_,
                IntCC::Sgt => as_ > bs_,
                IntCC::Sge => as_ >= bs_,
            };
            Some(u64::from(res))
        }
        Opcode::FAdd | Opcode::FSub | Opcode::FMul | Opcode::FDiv => {
            let a = get_const(Value(node.args[0]))?;
            let b = get_const(Value(node.args[1]))?;
            if node.ty == Type::F16 {
                // Computed in f32 and rounded once: f32 carries more than twice f16's
                // precision, so the result is the correctly rounded f16.
                let fa = obsidian_ir::f16_bits_to_f32(a as u16);
                let fb = obsidian_ir::f16_bits_to_f32(b as u16);
                let r = match node.op {
                    Opcode::FAdd => fa + fb,
                    Opcode::FSub => fa - fb,
                    Opcode::FMul => fa * fb,
                    _ => fa / fb,
                };
                Some(u64::from(obsidian_ir::f32_to_f16_bits(r)))
            } else if node.ty == Type::Bf16 {
                let fa = obsidian_ir::bf16_bits_to_f32(a as u16);
                let fb = obsidian_ir::bf16_bits_to_f32(b as u16);
                let r = match node.op {
                    Opcode::FAdd => fa + fb,
                    Opcode::FSub => fa - fb,
                    Opcode::FMul => fa * fb,
                    _ => fa / fb,
                };
                Some(u64::from(obsidian_ir::f32_to_bf16_bits(r)))
            } else if node.ty == Type::F32 {
                let fa = f32::from_bits(a as u32);
                let fb = f32::from_bits(b as u32);
                let r = match node.op {
                    Opcode::FAdd => fa + fb,
                    Opcode::FSub => fa - fb,
                    Opcode::FMul => fa * fb,
                    _ => fa / fb,
                };
                Some(r.to_bits() as u64)
            } else {
                let fa = f64::from_bits(a);
                let fb = f64::from_bits(b);
                let r = match node.op {
                    Opcode::FAdd => fa + fb,
                    Opcode::FSub => fa - fb,
                    Opcode::FMul => fa * fb,
                    _ => fa / fb,
                };
                Some(r.to_bits())
            }
        }
        Opcode::FCmp => {
            let lhs_val = Value(node.args[0]);
            let a = get_const(lhs_val)?;
            let b = get_const(Value(node.args[1]))?;
            let cc = FloatCC::from_raw(node.subop)?;
            let lhs_ty = func.value_type(lhs_val);
            let (fa, fb) = if lhs_ty == Type::F16 {
                (obsidian_ir::f16_bits_to_f32(a as u16) as f64, obsidian_ir::f16_bits_to_f32(b as u16) as f64)
            } else if lhs_ty == Type::Bf16 {
                (obsidian_ir::bf16_bits_to_f32(a as u16) as f64, obsidian_ir::bf16_bits_to_f32(b as u16) as f64)
            } else if lhs_ty == Type::F32 {
                (f32::from_bits(a as u32) as f64, f32::from_bits(b as u32) as f64)
            } else {
                (f64::from_bits(a), f64::from_bits(b))
            };
            let res = match cc {
                FloatCC::Eq => fa == fb,
                FloatCC::Ne => fa != fb,
                FloatCC::Lt => fa < fb,
                FloatCC::Le => fa <= fb,
                FloatCC::Gt => fa > fb,
                FloatCC::Ge => fa >= fb,
                FloatCC::Ord => !fa.is_nan() && !fb.is_nan(),
                FloatCC::Uno => fa.is_nan() || fb.is_nan(),
            };
            Some(u64::from(res))
        }
        Opcode::Popcnt => {
            let a = mask_for_ty(node.ty, get_const(Value(node.args[0]))?);
            Some(a.count_ones() as u64)
        }
        Opcode::Clz => {
            let a = mask_for_ty(node.ty, get_const(Value(node.args[0]))?);
            let shift = 64 - bit_width(node.ty);
            Some((a.leading_zeros() - shift) as u64)
        }
        Opcode::Ctz => {
            let a = mask_for_ty(node.ty, get_const(Value(node.args[0]))?);
            let w = bit_width(node.ty);
            Some(a.trailing_zeros().min(w) as u64)
        }
        Opcode::ByteSwap => {
            let a = get_const(Value(node.args[0]))?;
            match node.ty {
                Type::I8 => Some(a & 0xFF),
                Type::I16 => Some((a as u16).swap_bytes() as u64),
                Type::I32 => Some((a as u32).swap_bytes() as u64),
                _ => Some(a.swap_bytes()),
            }
        }
        Opcode::BitReverse => {
            let a = get_const(Value(node.args[0]))?;
            match node.ty {
                Type::I8 => Some((a as u8).reverse_bits() as u64),
                Type::I16 => Some((a as u16).reverse_bits() as u64),
                Type::I32 => Some((a as u32).reverse_bits() as u64),
                _ => Some(a.reverse_bits()),
            }
        }
        _ => None,
    }
}

fn try_algebraic_identity(func: &Function, node: &obsidian_ir::InstNode) -> Option<Identity> {
    let lhs = Value(node.args[0]);
    let lhs_c = func.const_bits(lhs);
    let rhs_val = if node.has_inline_imm1() {
        None
    } else {
        Some(Value(node.args[1]))
    };
    let rhs_c = rhs_const(func, node);

    match node.op {
        Opcode::Add => {
            if rhs_c == Some(0) {
                return Some(Identity::ReplaceWith(lhs));
            }
            if lhs_c == Some(0) && let Some(r) = rhs_val {
                return Some(Identity::ReplaceWith(r));
            }
        }
        Opcode::PtrAdd => {
            if rhs_c == Some(0) {
                return Some(Identity::ReplaceWith(lhs));
            }
        }
        Opcode::Sub => {
            if rhs_c == Some(0) {
                return Some(Identity::ReplaceWith(lhs));
            }
            if rhs_val == Some(lhs) {
                return Some(Identity::ConstBits(0));
            }
        }
        Opcode::Mul => {
            if rhs_c == Some(0) || lhs_c == Some(0) {
                return Some(Identity::ConstBits(0));
            }
            if rhs_c == Some(1) {
                return Some(Identity::ReplaceWith(lhs));
            }
            if lhs_c == Some(1) && let Some(r) = rhs_val {
                return Some(Identity::ReplaceWith(r));
            }
            // Strength reduction: `x * 2^k => x << k`
            if let Some(c) = rhs_c && c.is_power_of_two() && c > 1 {
                let shift = c.trailing_zeros() as i32;
                if shift < bit_width(node.ty) as i32 {
                    return Some(Identity::StrengthReduce {
                        op: Opcode::Shl,
                        lhs,
                        imm: shift,
                    });
                }
            }
        }
        Opcode::DivU => {
            if rhs_c == Some(1) {
                return Some(Identity::ReplaceWith(lhs));
            }
            if let Some(c) = rhs_c && c.is_power_of_two() && c > 1 {
                let shift = c.trailing_zeros() as i32;
                if shift < bit_width(node.ty) as i32 {
                    return Some(Identity::StrengthReduce {
                        op: Opcode::ShrU,
                        lhs,
                        imm: shift,
                    });
                }
            }
        }
        Opcode::RemU => {
            if rhs_c == Some(1) {
                return Some(Identity::ConstBits(0));
            }
            if let Some(c) = rhs_c && c.is_power_of_two() && c > 1 && c <= (i32::MAX as u64) {
                return Some(Identity::StrengthReduce {
                    op: Opcode::And,
                    lhs,
                    imm: (c - 1) as i32,
                });
            }
        }
        Opcode::And => {
            if rhs_c == Some(0) || lhs_c == Some(0) {
                return Some(Identity::ConstBits(0));
            }
            let all_ones = mask_for_ty(node.ty, u64::MAX);
            if rhs_c.map(|c| mask_for_ty(node.ty, c)) == Some(all_ones) {
                return Some(Identity::ReplaceWith(lhs));
            }
            if lhs_c.map(|c| mask_for_ty(node.ty, c)) == Some(all_ones) && let Some(r) = rhs_val {
                return Some(Identity::ReplaceWith(r));
            }
            if rhs_val == Some(lhs) {
                return Some(Identity::ReplaceWith(lhs));
            }
            // Idempotent bitmask `and(and(x, c), c) => and(x, c)` and `and(icmp, 1) => icmp`:
            if let Some(c) = rhs_c && lhs.index() < func.insts.len() {
                let lhs_node = func.insts[lhs.index()];
                if lhs_node.op == Opcode::And && rhs_const(func, &lhs_node) == Some(c) {
                    return Some(Identity::ReplaceWith(lhs));
                }
                if matches!(lhs_node.op, Opcode::ICmp | Opcode::FCmp)
                    && (c & 1) == 1
                    && func.value_type(lhs) == node.ty
                {
                    return Some(Identity::ReplaceWith(lhs));
                }
            }
        }
        Opcode::Or => {
            if rhs_c == Some(0) {
                return Some(Identity::ReplaceWith(lhs));
            }
            if lhs_c == Some(0) && let Some(r) = rhs_val {
                return Some(Identity::ReplaceWith(r));
            }
            if rhs_val == Some(lhs) {
                return Some(Identity::ReplaceWith(lhs));
            }
        }
        Opcode::Xor => {
            if rhs_c == Some(0) {
                return Some(Identity::ReplaceWith(lhs));
            }
            if lhs_c == Some(0) && let Some(r) = rhs_val {
                return Some(Identity::ReplaceWith(r));
            }
            if rhs_val == Some(lhs) {
                return Some(Identity::ConstBits(0));
            }
            // Boolean negation of a comparison: `xor(icmp(cc, a, b), 1) => icmp(!cc, a, b)`
            if rhs_c == Some(1)
                && node.ty == Type::I1
                && lhs.index() < func.insts.len()
                && func.insts[lhs.index()].op == Opcode::ICmp
            {
                return Some(Identity::InvertICmp(lhs));
            }
        }
        Opcode::Shl | Opcode::ShrU | Opcode::ShrS => {
            if rhs_c == Some(0) {
                return Some(Identity::ReplaceWith(lhs));
            }
        }
        Opcode::Select => {
            let cond = Value(node.aux16 as u16 as u32);
            let t_val = Value(node.args[0]);
            let f_val = Value(node.args[1]);
            if t_val == f_val {
                return Some(Identity::ReplaceWith(t_val));
            }
            if let Some(bits) = func.const_bits(cond) {
                return Some(Identity::ReplaceWith(if bits != 0 { t_val } else { f_val }));
            }
        }
        Opcode::ExtU | Opcode::ExtS | Opcode::Trunc => {
            if func.value_type(lhs) == node.ty {
                return Some(Identity::ReplaceWith(lhs));
            }
            // Collapse round-trip `trunc(ext.u(x)) => x` and `trunc(ext.s(x)) => x`
            // (crucial for MIR bool `icmp -> ext.u i8 -> trunc i1 -> br_if` -> `cmp + b.cc`!).
            if node.op == Opcode::Trunc && lhs.index() < func.insts.len() {
                let lhs_node = func.insts[lhs.index()];
                if matches!(lhs_node.op, Opcode::ExtU | Opcode::ExtS) {
                    let orig = Value(lhs_node.args[0]);
                    if func.value_type(orig) == node.ty {
                        return Some(Identity::ReplaceWith(orig));
                    }
                }
            }
        }
        Opcode::ICmp => {
            if rhs_val == Some(lhs) {
                let cc = IntCC::from_raw(node.subop)?;
                let res = matches!(
                    cc,
                    IntCC::Eq | IntCC::Ule | IntCC::Uge | IntCC::Sle | IntCC::Sge
                );
                return Some(Identity::ConstBits(u64::from(res)));
            }
            // Simplify redundant boolean comparisons against 0:
            //   `icmp ne (x: i1), 0 => x`
            //   `icmp eq (icmp(cc, a, b)), 0 => icmp(!cc, a, b)`
            if rhs_c == Some(0) && func.value_type(lhs) == Type::I1 {
                let cc = IntCC::from_raw(node.subop)?;
                if cc == IntCC::Ne {
                    return Some(Identity::ReplaceWith(lhs));
                }
                if cc == IntCC::Eq
                    && lhs.index() < func.insts.len()
                    && func.insts[lhs.index()].op == Opcode::ICmp
                {
                    return Some(Identity::InvertICmp(lhs));
                }
            }
        }
        _ => {}
    }
    None
}
