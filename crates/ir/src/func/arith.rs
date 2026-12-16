//! Integer arithmetic, bitwise, scalar float, comparison, and selection builders for [`Function`].

use super::*;

/// `op` on two constants whose high bits (above `ty`) do not matter: the result's bits, with
/// the same freedom. Shift amounts are modulo the width of `ty`.
fn fold_binop(op: Opcode, ty: Type, a: u128, b: u128) -> Option<u128> {
    let width = match ty {
        Type::I1 => 1,
        Type::I8 => 8,
        Type::I16 => 16,
        Type::I32 => 32,
        Type::I128 => 128,
        _ => 64,
    };
    let by = (b % width) as u32;
    Some(match op {
        Opcode::Add => a.wrapping_add(b),
        Opcode::Sub => a.wrapping_sub(b),
        Opcode::Mul => a.wrapping_mul(b),
        Opcode::And => a & b,
        Opcode::Or => a | b,
        Opcode::Xor => a ^ b,
        Opcode::Shl => a << by,
        Opcode::ShrU => (a & (u128::MAX >> (128 - width))) >> by,
        _ => return None,
    })
}

impl Function {
    /// The integer constant of type `ty` with the low bits of `bits`.
    fn int_const(&mut self, ty: Type, bits: u128) -> Value {
        if ty == Type::I128 { self.i128_const(bits as i128) } else { self.iconst(ty, bits as i64) }
    }

    // =========================================================================
    // 2. Integer Arithmetic & Bitwise Operations (with O(1) Constant/Identity Folding)
    // =========================================================================

    pub fn binop(&mut self, op: Opcode, ty: Type, a: Value, b: Value) -> Value {
        // O(1) Constant Folding when both inputs are `Const`:
        if let (Some(ca), Some(cb)) = (self.const_bits_i128(a), self.const_bits_i128(b))
            && let Some(bits) = fold_binop(op, ty, ca, cb)
        {
            return self.int_const(ty, bits);
        }
        // O(1) Algebraic Identities (`x + 0 -> x`, `x - 0 -> x`, `x * 1 -> x`, `x ^ x -> 0`):
        if self.const_bits_i128(b) == Some(0)
            && matches!(op, Opcode::Add | Opcode::Sub | Opcode::Or | Opcode::Xor | Opcode::Shl | Opcode::ShrU | Opcode::ShrS)
        {
            return a;
        }
        if self.const_bits_i128(b) == Some(1) && matches!(op, Opcode::Mul | Opcode::DivU | Opcode::DivS) {
            return a;
        }
        if a == b && matches!(op, Opcode::Sub | Opcode::Xor) {
            return self.iconst(ty, 0);
        }

        self.bump_use(a);
        self.bump_use(b);
        self.push_node(InstNode {
            op,
            ty,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [a.0, b.0],
        })
    }

    pub fn binop_imm(&mut self, op: Opcode, ty: Type, a: Value, imm: i32) -> Value {
        if imm == 0
            && matches!(op, Opcode::Add | Opcode::Sub | Opcode::Or | Opcode::Xor | Opcode::Shl | Opcode::ShrU | Opcode::ShrS)
        {
            return a;
        }
        if matches!(op, Opcode::Add | Opcode::Sub | Opcode::Shl)
            && let Some(ca) = self.const_bits_i128(a)
            && let Some(bits) = fold_binop(op, ty, ca, imm as i128 as u128)
        {
            return self.int_const(ty, bits);
        }
        self.bump_use(a);
        self.push_node(InstNode {
            op,
            ty,
            subop: 0,
            flags: InstFlags::INLINE_IMM1,
            use_count: 0,
            aux16: 0,
            args: [a.0, imm as u32],
        })
    }

    #[inline]
    pub fn add(&mut self, ty: Type, a: Value, b: Value) -> Value {
        self.binop(Opcode::Add, ty, a, b)
    }

    #[inline]
    pub fn add_imm(&mut self, ty: Type, a: Value, imm: i32) -> Value {
        self.binop_imm(Opcode::Add, ty, a, imm)
    }

    #[inline]
    pub fn sub(&mut self, ty: Type, a: Value, b: Value) -> Value {
        self.binop(Opcode::Sub, ty, a, b)
    }

    #[inline]
    pub fn sub_imm(&mut self, ty: Type, a: Value, imm: i32) -> Value {
        self.binop_imm(Opcode::Sub, ty, a, imm)
    }

    #[inline]
    pub fn mul(&mut self, ty: Type, a: Value, b: Value) -> Value {
        self.binop(Opcode::Mul, ty, a, b)
    }

    #[inline]
    pub fn and(&mut self, ty: Type, a: Value, b: Value) -> Value {
        self.binop(Opcode::And, ty, a, b)
    }

    #[inline]
    pub fn and_imm(&mut self, ty: Type, a: Value, imm: i32) -> Value {
        self.binop_imm(Opcode::And, ty, a, imm)
    }

    #[inline]
    pub fn or(&mut self, ty: Type, a: Value, b: Value) -> Value {
        self.binop(Opcode::Or, ty, a, b)
    }

    #[inline]
    pub fn xor(&mut self, ty: Type, a: Value, b: Value) -> Value {
        self.binop(Opcode::Xor, ty, a, b)
    }

    #[inline]
    pub fn shl(&mut self, ty: Type, a: Value, amt: Value) -> Value {
        self.binop(Opcode::Shl, ty, a, amt)
    }

    #[inline]
    pub fn shl_imm(&mut self, ty: Type, a: Value, amt: i32) -> Value {
        self.binop_imm(Opcode::Shl, ty, a, amt)
    }

    #[inline]
    pub fn shr_u(&mut self, ty: Type, a: Value, amt: Value) -> Value {
        self.binop(Opcode::ShrU, ty, a, amt)
    }

    #[inline]
    pub fn shr_u_imm(&mut self, ty: Type, a: Value, amt: i32) -> Value {
        self.binop_imm(Opcode::ShrU, ty, a, amt)
    }

    #[inline]
    pub fn shr_s(&mut self, ty: Type, a: Value, amt: Value) -> Value {
        self.binop(Opcode::ShrS, ty, a, amt)
    }

    #[inline]
    pub fn shr_s_imm(&mut self, ty: Type, a: Value, amt: i32) -> Value {
        self.binop_imm(Opcode::ShrS, ty, a, amt)
    }

    #[inline]
    pub fn div_s(&mut self, ty: Type, a: Value, b: Value) -> Value {
        self.binop(Opcode::DivS, ty, a, b)
    }

    #[inline]
    pub fn div_u(&mut self, ty: Type, a: Value, b: Value) -> Value {
        self.binop(Opcode::DivU, ty, a, b)
    }

    #[inline]
    pub fn rem_s(&mut self, ty: Type, a: Value, b: Value) -> Value {
        self.binop(Opcode::RemS, ty, a, b)
    }

    #[inline]
    pub fn rem_u(&mut self, ty: Type, a: Value, b: Value) -> Value {
        self.binop(Opcode::RemU, ty, a, b)
    }

    #[inline]
    pub fn neg(&mut self, ty: Type, a: Value) -> Value {
        self.unop(Opcode::Neg, ty, a)
    }

    #[inline]
    pub fn not(&mut self, ty: Type, a: Value) -> Value {
        self.unop(Opcode::Not, ty, a)
    }

    #[inline]
    pub fn ext_u(&mut self, dst_ty: Type, src: Value) -> Value {
        if self.value_type(src) == dst_ty {
            return src;
        }
        self.unop(Opcode::ExtU, dst_ty, src)
    }

    #[inline]
    pub fn ext_s(&mut self, dst_ty: Type, src: Value) -> Value {
        if self.value_type(src) == dst_ty {
            return src;
        }
        self.unop(Opcode::ExtS, dst_ty, src)
    }

    #[inline]
    pub fn trunc(&mut self, dst_ty: Type, src: Value) -> Value {
        if self.value_type(src) == dst_ty {
            return src;
        }
        self.unop(Opcode::Trunc, dst_ty, src)
    }

    #[inline]
    pub fn bitcast(&mut self, dst_ty: Type, src: Value) -> Value {
        if self.value_type(src) == dst_ty {
            return src;
        }
        self.unop(Opcode::Bitcast, dst_ty, src)
    }

    // --- Floating-Point Arithmetic & Conversions (`f32`, `f64`) ---

    #[inline]
    pub fn fadd(&mut self, ty: Type, a: Value, b: Value) -> Value {
        self.binop(Opcode::FAdd, ty, a, b)
    }

    #[inline]
    pub fn fsub(&mut self, ty: Type, a: Value, b: Value) -> Value {
        self.binop(Opcode::FSub, ty, a, b)
    }

    #[inline]
    pub fn fmul(&mut self, ty: Type, a: Value, b: Value) -> Value {
        self.binop(Opcode::FMul, ty, a, b)
    }

    #[inline]
    pub fn fdiv(&mut self, ty: Type, a: Value, b: Value) -> Value {
        self.binop(Opcode::FDiv, ty, a, b)
    }

    #[inline]
    pub fn fsqrt(&mut self, ty: Type, a: Value) -> Value {
        self.unop(Opcode::FSqrt, ty, a)
    }

    #[inline]
    pub fn fneg(&mut self, ty: Type, a: Value) -> Value {
        self.unop(Opcode::Neg, ty, a)
    }

    #[inline]
    pub fn fmin(&mut self, ty: Type, a: Value, b: Value) -> Value {
        self.binop(Opcode::FMin, ty, a, b)
    }

    #[inline]
    pub fn fmax(&mut self, ty: Type, a: Value, b: Value) -> Value {
        self.binop(Opcode::FMax, ty, a, b)
    }

    #[inline]
    pub fn f32_add(&mut self, a: Value, b: Value) -> Value {
        self.fadd(Type::F32, a, b)
    }

    #[inline]
    pub fn f32_sub(&mut self, a: Value, b: Value) -> Value {
        self.fsub(Type::F32, a, b)
    }

    #[inline]
    pub fn f32_mul(&mut self, a: Value, b: Value) -> Value {
        self.fmul(Type::F32, a, b)
    }

    #[inline]
    pub fn f32_div(&mut self, a: Value, b: Value) -> Value {
        self.fdiv(Type::F32, a, b)
    }

    #[inline]
    pub fn f32_neg(&mut self, a: Value) -> Value {
        self.fneg(Type::F32, a)
    }

    #[inline]
    pub fn f32_sqrt(&mut self, a: Value) -> Value {
        self.fsqrt(Type::F32, a)
    }

    #[inline]
    pub fn f64_add(&mut self, a: Value, b: Value) -> Value {
        self.fadd(Type::F64, a, b)
    }

    #[inline]
    pub fn f64_sub(&mut self, a: Value, b: Value) -> Value {
        self.fsub(Type::F64, a, b)
    }

    #[inline]
    pub fn f64_mul(&mut self, a: Value, b: Value) -> Value {
        self.fmul(Type::F64, a, b)
    }

    #[inline]
    pub fn f64_div(&mut self, a: Value, b: Value) -> Value {
        self.fdiv(Type::F64, a, b)
    }

    #[inline]
    pub fn f64_neg(&mut self, a: Value) -> Value {
        self.fneg(Type::F64, a)
    }

    #[inline]
    pub fn f64_sqrt(&mut self, a: Value) -> Value {
        self.fsqrt(Type::F64, a)
    }

    #[inline]
    pub fn float_from_int_s(&mut self, dst_float_ty: Type, src_int: Value) -> Value {
        self.unop(Opcode::FloatFromIntS, dst_float_ty, src_int)
    }

    #[inline]
    pub fn float_from_int_u(&mut self, dst_float_ty: Type, src_int: Value) -> Value {
        self.unop(Opcode::FloatFromIntU, dst_float_ty, src_int)
    }

    #[inline]
    pub fn from_float_trunc_s(&mut self, dst_int_ty: Type, src_float: Value) -> Value {
        self.unop(Opcode::FromFloatTruncS, dst_int_ty, src_float)
    }

    #[inline]
    pub fn from_float_trunc_u(&mut self, dst_int_ty: Type, src_float: Value) -> Value {
        self.unop(Opcode::FromFloatTruncU, dst_int_ty, src_float)
    }

    #[inline]
    pub fn from_float_sat_s(&mut self, dst_int_ty: Type, src_float: Value) -> Value {
        self.unop(Opcode::FromFloatSatS, dst_int_ty, src_float)
    }

    #[inline]
    pub fn from_float_sat_u(&mut self, dst_int_ty: Type, src_float: Value) -> Value {
        self.unop(Opcode::FromFloatSatU, dst_int_ty, src_float)
    }

    /// `f32` → `f64`.
    #[inline]
    pub fn float_promote(&mut self, src_f32: Value) -> Value {
        self.float_promote_to(Type::F64, src_f32)
    }

    /// `f64` → `f32`.
    #[inline]
    pub fn float_demote(&mut self, src_f64: Value) -> Value {
        self.float_demote_to(Type::F32, src_f64)
    }

    /// Widens `src` to the float type `to` (exact).
    #[inline]
    pub fn float_promote_to(&mut self, to: Type, src: Value) -> Value {
        self.unop(Opcode::FloatPromote, to, src)
    }

    /// Narrows `src` to the float type `to`, rounding to nearest even.
    #[inline]
    pub fn float_demote_to(&mut self, to: Type, src: Value) -> Value {
        self.unop(Opcode::FloatDemote, to, src)
    }

    pub fn unop(&mut self, op: Opcode, ty: Type, a: Value) -> Value {
        self.bump_use(a);
        self.push_node(InstNode {
            op,
            ty,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [a.0, 0],
        })
    }

    // --- Two-Output Arithmetic (`add.ovf_*`, `sub.ovf_*`, `mul.ovf_*`, `mul.wide_*`, `divrem.*`) ---

    pub fn add_ovf_s(&mut self, ty: Type, a: Value, b: Value) -> (Value, Value) {
        self.bump_use(a);
        self.bump_use(b);
        self.push_two_result_node(
            InstNode {
                op: Opcode::AddOvfS,
                ty,
                subop: 0,
                flags: 0,
                use_count: 0,
                aux16: 0,
                args: [a.0, b.0],
            },
            Type::I1,
        )
    }

    pub fn add_ovf_u(&mut self, ty: Type, a: Value, b: Value) -> (Value, Value) {
        self.bump_use(a);
        self.bump_use(b);
        self.push_two_result_node(
            InstNode {
                op: Opcode::AddOvfU,
                ty,
                subop: 0,
                flags: 0,
                use_count: 0,
                aux16: 0,
                args: [a.0, b.0],
            },
            Type::I1,
        )
    }

    pub fn sub_ovf_s(&mut self, ty: Type, a: Value, b: Value) -> (Value, Value) {
        self.bump_use(a);
        self.bump_use(b);
        self.push_two_result_node(
            InstNode {
                op: Opcode::SubOvfS,
                ty,
                subop: 0,
                flags: 0,
                use_count: 0,
                aux16: 0,
                args: [a.0, b.0],
            },
            Type::I1,
        )
    }

    pub fn sub_ovf_u(&mut self, ty: Type, a: Value, b: Value) -> (Value, Value) {
        self.bump_use(a);
        self.bump_use(b);
        self.push_two_result_node(
            InstNode {
                op: Opcode::SubOvfU,
                ty,
                subop: 0,
                flags: 0,
                use_count: 0,
                aux16: 0,
                args: [a.0, b.0],
            },
            Type::I1,
        )
    }

    pub fn mul_ovf_s(&mut self, ty: Type, a: Value, b: Value) -> (Value, Value) {
        self.bump_use(a);
        self.bump_use(b);
        self.push_two_result_node(
            InstNode {
                op: Opcode::MulOvfS,
                ty,
                subop: 0,
                flags: 0,
                use_count: 0,
                aux16: 0,
                args: [a.0, b.0],
            },
            Type::I1,
        )
    }

    pub fn mul_ovf_u(&mut self, ty: Type, a: Value, b: Value) -> (Value, Value) {
        self.bump_use(a);
        self.bump_use(b);
        self.push_two_result_node(
            InstNode {
                op: Opcode::MulOvfU,
                ty,
                subop: 0,
                flags: 0,
                use_count: 0,
                aux16: 0,
                args: [a.0, b.0],
            },
            Type::I1,
        )
    }

    pub fn mul_wide_s(&mut self, ty: Type, a: Value, b: Value) -> (Value, Value) {
        self.bump_use(a);
        self.bump_use(b);
        self.push_two_result_node(
            InstNode {
                op: Opcode::MulWideS,
                ty,
                subop: 0,
                flags: 0,
                use_count: 0,
                aux16: 0,
                args: [a.0, b.0],
            },
            ty,
        )
    }

    pub fn mul_wide_u(&mut self, ty: Type, a: Value, b: Value) -> (Value, Value) {
        self.bump_use(a);
        self.bump_use(b);
        self.push_two_result_node(
            InstNode {
                op: Opcode::MulWideU,
                ty,
                subop: 0,
                flags: 0,
                use_count: 0,
                aux16: 0,
                args: [a.0, b.0],
            },
            ty,
        )
    }

    pub fn divrem_s(&mut self, ty: Type, a: Value, b: Value) -> (Value, Value) {
        self.bump_use(a);
        self.bump_use(b);
        self.push_two_result_node(
            InstNode {
                op: Opcode::DivRemS,
                ty,
                subop: 0,
                flags: 0,
                use_count: 0,
                aux16: 0,
                args: [a.0, b.0],
            },
            ty,
        )
    }

    pub fn divrem_u(&mut self, ty: Type, a: Value, b: Value) -> (Value, Value) {
        self.bump_use(a);
        self.bump_use(b);
        self.push_two_result_node(
            InstNode {
                op: Opcode::DivRemU,
                ty,
                subop: 0,
                flags: 0,
                use_count: 0,
                aux16: 0,
                args: [a.0, b.0],
            },
            ty,
        )
    }
}
