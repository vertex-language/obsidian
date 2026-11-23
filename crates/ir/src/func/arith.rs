//! Integer arithmetic, bitwise, scalar float, comparison, and selection builders for [`Function`].

use super::*;

impl Function {
    // =========================================================================
    // 2. Integer Arithmetic & Bitwise Operations (with O(1) Constant/Identity Folding)
    // =========================================================================

    pub fn binop(&mut self, op: Opcode, ty: Type, a: Value, b: Value) -> Value {
        // O(1) Constant Folding when both inputs are `Const`:
        if let (Some(ca), Some(cb)) = (self.const_bits(a), self.const_bits(b)) {
            match op {
                Opcode::Add => return self.iconst(ty, (ca as i64).wrapping_add(cb as i64)),
                Opcode::Sub => return self.iconst(ty, (ca as i64).wrapping_sub(cb as i64)),
                Opcode::Mul => return self.iconst(ty, (ca as i64).wrapping_mul(cb as i64)),
                Opcode::And => return self.iconst(ty, (ca & cb) as i64),
                Opcode::Or  => return self.iconst(ty, (ca | cb) as i64),
                Opcode::Xor => return self.iconst(ty, (ca ^ cb) as i64),
                Opcode::Shl => return self.iconst(ty, ca.wrapping_shl(cb as u32) as i64),
                Opcode::ShrU => return self.iconst(ty, ca.wrapping_shr(cb as u32) as i64),
                _ => {}
            }
        }
        // O(1) Algebraic Identities (`x + 0 -> x`, `x - 0 -> x`, `x * 1 -> x`, `x ^ x -> 0`):
        if self.const_bits(b) == Some(0)
            && matches!(op, Opcode::Add | Opcode::Sub | Opcode::Or | Opcode::Xor | Opcode::Shl | Opcode::ShrU | Opcode::ShrS)
        {
            return a;
        }
        if self.const_bits(b) == Some(1) && matches!(op, Opcode::Mul | Opcode::DivU | Opcode::DivS) {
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
        if let Some(ca) = self.const_bits(a) {
            let cb = imm as i64;
            match op {
                Opcode::Add => return self.iconst(ty, (ca as i64).wrapping_add(cb)),
                Opcode::Sub => return self.iconst(ty, (ca as i64).wrapping_sub(cb)),
                Opcode::Shl => return self.iconst(ty, ca.wrapping_shl(imm as u32) as i64),
                _ => {}
            }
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

    #[inline]
    pub fn float_promote(&mut self, src_f32: Value) -> Value {
        self.unop(Opcode::FloatPromote, Type::F64, src_f32)
    }

    #[inline]
    pub fn float_demote(&mut self, src_f64: Value) -> Value {
        self.unop(Opcode::FloatDemote, Type::F32, src_f64)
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

    // --- Explicit `i32_*` and `i64_*` Convenience Wrappers ---

    #[inline]
    pub fn i32_add(&mut self, a: Value, b: Value) -> Value {
        self.add(Type::I32, a, b)
    }

    #[inline]
    pub fn i32_sub(&mut self, a: Value, b: Value) -> Value {
        self.sub(Type::I32, a, b)
    }

    #[inline]
    pub fn i64_add(&mut self, a: Value, b: Value) -> Value {
        self.add(Type::I64, a, b)
    }

    #[inline]
    pub fn i64_add_imm(&mut self, a: Value, imm: i32) -> Value {
        self.add_imm(Type::I64, a, imm)
    }

    #[inline]
    pub fn i64_sub(&mut self, a: Value, b: Value) -> Value {
        self.sub(Type::I64, a, b)
    }

    #[inline]
    pub fn i64_sub_imm(&mut self, a: Value, imm: i32) -> Value {
        self.sub_imm(Type::I64, a, imm)
    }

    #[inline]
    pub fn i64_mul(&mut self, a: Value, b: Value) -> Value {
        self.mul(Type::I64, a, b)
    }

    #[inline]
    pub fn i64_and(&mut self, a: Value, b: Value) -> Value {
        self.and(Type::I64, a, b)
    }

    #[inline]
    pub fn i64_and_imm(&mut self, a: Value, imm: i32) -> Value {
        self.and_imm(Type::I64, a, imm)
    }

    #[inline]
    pub fn i64_or(&mut self, a: Value, b: Value) -> Value {
        self.or(Type::I64, a, b)
    }

    #[inline]
    pub fn i64_xor(&mut self, a: Value, b: Value) -> Value {
        self.xor(Type::I64, a, b)
    }

    #[inline]
    pub fn i64_shl(&mut self, a: Value, amt: Value) -> Value {
        self.shl(Type::I64, a, amt)
    }

    #[inline]
    pub fn i64_shl_imm(&mut self, a: Value, amt: i32) -> Value {
        self.shl_imm(Type::I64, a, amt)
    }

    #[inline]
    pub fn i64_shr_u(&mut self, a: Value, amt: Value) -> Value {
        self.shr_u(Type::I64, a, amt)
    }

    #[inline]
    pub fn i64_shr_u_imm(&mut self, a: Value, amt: i32) -> Value {
        self.shr_u_imm(Type::I64, a, amt)
    }

    #[inline]
    pub fn i64_shr_s(&mut self, a: Value, amt: Value) -> Value {
        self.shr_s(Type::I64, a, amt)
    }

    #[inline]
    pub fn i64_shr_s_imm(&mut self, a: Value, amt: i32) -> Value {
        self.shr_s_imm(Type::I64, a, amt)
    }

    #[inline]
    pub fn i64_div_s(&mut self, a: Value, b: Value) -> Value {
        self.div_s(Type::I64, a, b)
    }

    #[inline]
    pub fn i64_div_u(&mut self, a: Value, b: Value) -> Value {
        self.div_u(Type::I64, a, b)
    }

    #[inline]
    pub fn i64_rem_s(&mut self, a: Value, b: Value) -> Value {
        self.rem_s(Type::I64, a, b)
    }

    #[inline]
    pub fn i64_rem_u(&mut self, a: Value, b: Value) -> Value {
        self.rem_u(Type::I64, a, b)
    }

    #[inline]
    pub fn i32_div_s(&mut self, a: Value, b: Value) -> Value {
        self.div_s(Type::I32, a, b)
    }

    #[inline]
    pub fn i32_div_u(&mut self, a: Value, b: Value) -> Value {
        self.div_u(Type::I32, a, b)
    }

    #[inline]
    pub fn i32_rem_s(&mut self, a: Value, b: Value) -> Value {
        self.rem_s(Type::I32, a, b)
    }

    #[inline]
    pub fn i32_rem_u(&mut self, a: Value, b: Value) -> Value {
        self.rem_u(Type::I32, a, b)
    }

    #[inline]
    pub fn i64_neg(&mut self, a: Value) -> Value {
        self.neg(Type::I64, a)
    }

    #[inline]
    pub fn i32_neg(&mut self, a: Value) -> Value {
        self.neg(Type::I32, a)
    }

    #[inline]
    pub fn i64_not(&mut self, a: Value) -> Value {
        self.not(Type::I64, a)
    }

    #[inline]
    pub fn i32_not(&mut self, a: Value) -> Value {
        self.not(Type::I32, a)
    }

    #[inline]
    pub fn i1_not(&mut self, a: Value) -> Value {
        self.not(Type::I1, a)
    }

    #[inline]
    pub fn i64_clz(&mut self, a: Value) -> Value {
        self.unop(Opcode::Clz, Type::I64, a)
    }

    #[inline]
    pub fn i64_ctz(&mut self, a: Value) -> Value {
        self.unop(Opcode::Ctz, Type::I64, a)
    }

    #[inline]
    pub fn i64_popcnt(&mut self, a: Value) -> Value {
        self.unop(Opcode::Popcnt, Type::I64, a)
    }

    #[inline]
    pub fn i64_byte_swap(&mut self, a: Value) -> Value {
        self.unop(Opcode::ByteSwap, Type::I64, a)
    }

    #[inline]
    pub fn i64_add_ovf_s(&mut self, a: Value, b: Value) -> (Value, Value) {
        self.add_ovf_s(Type::I64, a, b)
    }

    #[inline]
    pub fn i64_add_ovf_u(&mut self, a: Value, b: Value) -> (Value, Value) {
        self.add_ovf_u(Type::I64, a, b)
    }

    #[inline]
    pub fn i64_sub_ovf_s(&mut self, a: Value, b: Value) -> (Value, Value) {
        self.sub_ovf_s(Type::I64, a, b)
    }

    #[inline]
    pub fn i64_sub_ovf_u(&mut self, a: Value, b: Value) -> (Value, Value) {
        self.sub_ovf_u(Type::I64, a, b)
    }

    #[inline]
    pub fn i64_mul_ovf_s(&mut self, a: Value, b: Value) -> (Value, Value) {
        self.mul_ovf_s(Type::I64, a, b)
    }

    #[inline]
    pub fn i64_mul_ovf_u(&mut self, a: Value, b: Value) -> (Value, Value) {
        self.mul_ovf_u(Type::I64, a, b)
    }

    #[inline]
    pub fn i64_mul_wide_s(&mut self, a: Value, b: Value) -> (Value, Value) {
        self.mul_wide_s(Type::I64, a, b)
    }

    #[inline]
    pub fn i64_mul_wide_u(&mut self, a: Value, b: Value) -> (Value, Value) {
        self.mul_wide_u(Type::I64, a, b)
    }

    #[inline]
    pub fn i64_divrem_s(&mut self, a: Value, b: Value) -> (Value, Value) {
        self.divrem_s(Type::I64, a, b)
    }

    #[inline]
    pub fn i64_divrem_u(&mut self, a: Value, b: Value) -> (Value, Value) {
        self.divrem_u(Type::I64, a, b)
    }

    // =========================================================================
    // 3. Comparisons & Branchless Select
    // =========================================================================

    pub fn icmp(&mut self, _operand_ty: Type, cc: IntCC, a: Value, b: Value) -> Value {
        self.bump_use(a);
        self.bump_use(b);
        self.push_node(InstNode {
            op: Opcode::ICmp,
            ty: Type::I1,
            subop: cc as u8,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [a.0, b.0],
        })
    }

    pub fn icmp_imm(&mut self, _operand_ty: Type, cc: IntCC, a: Value, imm: i32) -> Value {
        self.bump_use(a);
        self.push_node(InstNode {
            op: Opcode::ICmp,
            ty: Type::I1,
            subop: cc as u8,
            flags: InstFlags::INLINE_IMM1,
            use_count: 0,
            aux16: 0,
            args: [a.0, imm as u32],
        })
    }

    #[inline]
    pub fn i64_cmp(&mut self, cc: IntCC, a: Value, b: Value) -> Value {
        self.icmp(Type::I64, cc, a, b)
    }

    #[inline]
    pub fn i64_cmp_imm(&mut self, cc: IntCC, a: Value, imm: i32) -> Value {
        self.icmp_imm(Type::I64, cc, a, imm)
    }

    pub fn fcmp(&mut self, cc: FloatCC, a: Value, b: Value) -> Value {
        self.bump_use(a);
        self.bump_use(b);
        self.push_node(InstNode {
            op: Opcode::FCmp,
            ty: Type::I1,
            subop: cc as u8,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [a.0, b.0],
        })
    }

    /// Emits `<ty>.select %cond, %if_true, %if_false`.
    pub fn select(&mut self, ty: Type, cond: Value, if_true: Value, if_false: Value) -> Value {
        self.bump_use(cond);
        self.bump_use(if_true);
        self.bump_use(if_false);
        self.push_node(InstNode {
            op: Opcode::Select,
            ty,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: cond.0 as i16,
            args: [if_true.0, if_false.0],
        })
    }

    #[inline]
    pub fn i64_select(&mut self, cond: Value, if_true: Value, if_false: Value) -> Value {
        self.select(Type::I64, cond, if_true, if_false)
    }

}
