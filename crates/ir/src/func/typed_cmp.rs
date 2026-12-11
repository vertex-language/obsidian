//! Typed `i32`/`i64` arithmetic convenience builders and comparison/select builders.

use crate::func::Function;
use crate::node::{InstFlags, InstNode, Value};
use crate::opcode::{FloatCC, IntCC, Opcode};
use crate::types::Type;

impl Function {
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
        let aux = self.encode_aux(cond);
        self.push_node(InstNode {
            op: Opcode::Select,
            ty,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: aux,
            args: [if_true.0, if_false.0],
        })
    }

    #[inline]
    pub fn i64_select(&mut self, cond: Value, if_true: Value, if_false: Value) -> Value {
        self.select(Type::I64, cond, if_true, if_false)
    }

}
