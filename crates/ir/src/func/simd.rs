//! SIMD `v128` lanes/shuffles, carry/borrow arithmetic, `clmul`, FP rounding, and dynamic stack alloc.

use super::*;

impl Function {
    // =========================================================================
    // 4.5. Portable 128-Bit SIMD (`v128`)
    // =========================================================================

    /// Emits `%v = v128.splat.<lane> %scalar` (broadcast scalar across all lanes of a 128-bit vector).
    pub fn v128_splat(&mut self, lane: SimdLane, scalar: Value) -> Value {
        self.bump_use(scalar);
        self.push_node(InstNode {
            op: Opcode::V128Splat,
            ty: Type::V128,
            subop: lane as u8,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [scalar.0, 0],
        })
    }

    /// Emits `%s = v128.extract_lane.<lane> %vec, lane_idx`.
    pub fn v128_extract_lane(&mut self, lane: SimdLane, vec: Value, lane_idx: u8) -> Value {
        self.bump_use(vec);
        self.push_node(InstNode {
            op: Opcode::V128ExtractLane,
            ty: lane.elem_type(),
            subop: lane as u8,
            flags: 0,
            use_count: 0,
            aux16: lane_idx as i16,
            args: [vec.0, 0],
        })
    }

    /// Emits `%v = v128.replace_lane.<lane> %vec, %val, lane_idx`.
    pub fn v128_replace_lane(&mut self, lane: SimdLane, vec: Value, val: Value, lane_idx: u8) -> Value {
        self.bump_use(vec);
        self.bump_use(val);
        self.push_node(InstNode {
            op: Opcode::V128ReplaceLane,
            ty: Type::V128,
            subop: lane as u8,
            flags: 0,
            use_count: 0,
            aux16: lane_idx as i16,
            args: [vec.0, val.0],
        })
    }

    /// Emits `%v = v128.add.<lane> %a, %b`.
    pub fn v128_add(&mut self, lane: SimdLane, a: Value, b: Value) -> Value {
        self.bump_use(a);
        self.bump_use(b);
        self.push_node(InstNode {
            op: Opcode::V128Add,
            ty: Type::V128,
            subop: lane as u8,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [a.0, b.0],
        })
    }

    /// Emits `%v = v128.sub.<lane> %a, %b`.
    pub fn v128_sub(&mut self, lane: SimdLane, a: Value, b: Value) -> Value {
        self.bump_use(a);
        self.bump_use(b);
        self.push_node(InstNode {
            op: Opcode::V128Sub,
            ty: Type::V128,
            subop: lane as u8,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [a.0, b.0],
        })
    }

    /// Emits `%v = v128.mul.<lane> %a, %b`.
    pub fn v128_mul(&mut self, lane: SimdLane, a: Value, b: Value) -> Value {
        self.bump_use(a);
        self.bump_use(b);
        self.push_node(InstNode {
            op: Opcode::V128Mul,
            ty: Type::V128,
            subop: lane as u8,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [a.0, b.0],
        })
    }

    /// Emits `%v = v128.fma.<lane> %a, %b, %c` (`a * b + c` lane-wise for `f32x4`/`f64x2`).
    pub fn v128_fma(&mut self, lane: SimdLane, a: Value, b: Value, c: Value) -> Value {
        self.bump_use(a);
        self.bump_use(b);
        self.bump_use(c);
        self.push_node(InstNode {
            op: Opcode::V128Fma,
            ty: Type::V128,
            subop: lane as u8,
            flags: 0,
            use_count: 0,
            aux16: c.0 as i16,
            args: [a.0, b.0],
        })
    }

    /// Emits `%v = v128.bitselect %mask, %a, %b` (`(a & mask) | (b & ~mask)`).
    pub fn v128_bitselect(&mut self, mask: Value, a: Value, b: Value) -> Value {
        self.bump_use(mask);
        self.bump_use(a);
        self.bump_use(b);
        self.push_node(InstNode {
            op: Opcode::V128Bitselect,
            ty: Type::V128,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: mask.0 as i16,
            args: [a.0, b.0],
        })
    }

    /// Emits `%m = v128.bitmask.<lane> %vec -> i32` (packs the MSB of each lane into a bitmask).
    pub fn v128_bitmask(&mut self, lane: SimdLane, vec: Value) -> Value {
        self.bump_use(vec);
        self.push_node(InstNode {
            op: Opcode::V128Bitmask,
            ty: Type::I32,
            subop: lane as u8,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [vec.0, 0],
        })
    }

    /// Emits `%sum = v128.reduce_add.<lane> %vec -> elem_ty` (horizontal lane sum).
    pub fn v128_reduce_add(&mut self, lane: SimdLane, vec: Value) -> Value {
        self.bump_use(vec);
        self.push_node(InstNode {
            op: Opcode::V128ReduceAdd,
            ty: lane.elem_type(),
            subop: lane as u8,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [vec.0, 0],
        })
    }

    /// Emits `%min = v128.reduce_min.<lane> %vec -> elem_ty` (horizontal lane minimum; `signed` selects signed vs unsigned for integer lanes).
    pub fn v128_reduce_min(&mut self, lane: SimdLane, vec: Value, signed: bool) -> Value {
        self.bump_use(vec);
        self.push_node(InstNode {
            op: Opcode::V128ReduceMin,
            ty: lane.elem_type(),
            subop: (lane as u8) | if signed { 0x80 } else { 0 },
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [vec.0, 0],
        })
    }

    /// Emits `%max = v128.reduce_max.<lane> %vec -> elem_ty` (horizontal lane maximum; `signed` selects signed vs unsigned for integer lanes).
    pub fn v128_reduce_max(&mut self, lane: SimdLane, vec: Value, signed: bool) -> Value {
        self.bump_use(vec);
        self.push_node(InstNode {
            op: Opcode::V128ReduceMax,
            ty: lane.elem_type(),
            subop: (lane as u8) | if signed { 0x80 } else { 0 },
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [vec.0, 0],
        })
    }

    /// Emits `%v = v128.swizzle %table, %indices` (dynamic 16-byte lookup; out-of-range `>= 16` produces `0`).
    pub fn v128_swizzle(&mut self, table: Value, indices: Value) -> Value {
        self.bump_use(table);
        self.bump_use(indices);
        self.push_node(InstNode {
            op: Opcode::V128Swizzle,
            ty: Type::V128,
            subop: SimdLane::I8x16 as u8,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [table.0, indices.0],
        })
    }

    /// Emits `%v = v128.shuffle %a, %b, [lanes; 16]` (selects 16 bytes from `a` (`0..16`) and `b` (`16..32`)).
    pub fn v128_shuffle(&mut self, a: Value, b: Value, lanes: [u8; 16]) -> Value {
        self.bump_use(a);
        self.bump_use(b);
        let lo = u64::from_le_bytes([
            lanes[0], lanes[1], lanes[2], lanes[3], lanes[4], lanes[5], lanes[6], lanes[7],
        ]);
        let hi = u64::from_le_bytes([
            lanes[8], lanes[9], lanes[10], lanes[11], lanes[12], lanes[13], lanes[14], lanes[15],
        ]);
        let pool_idx = self.const_pool.len() as i16;
        self.const_pool.push(lo);
        self.const_pool.push(hi);
        self.push_node(InstNode {
            op: Opcode::V128Shuffle,
            ty: Type::V128,
            subop: SimdLane::I8x16 as u8,
            flags: InstFlags::CONST_POOL64,
            use_count: 0,
            aux16: pool_idx,
            args: [a.0, b.0],
        })
    }

    /// Emits `%res, %carry_out = <ty>.add.carry %a, %b, %carry_in` (`res = a + b + (carry_in & 1)`).
    pub fn add_carry(&mut self, ty: Type, a: Value, b: Value, carry_in: Value) -> (Value, Value) {
        self.bump_use(a);
        self.bump_use(b);
        self.bump_use(carry_in);
        self.push_two_result_node(
            InstNode {
                op: Opcode::AddCarry,
                ty,
                subop: 0,
                flags: 0,
                use_count: 0,
                aux16: carry_in.0 as i16,
                args: [a.0, b.0],
            },
            Type::I1,
        )
    }

    /// Emits `%res, %borrow_out = <ty>.sub.borrow %a, %b, %borrow_in` (`res = a - b - (borrow_in & 1)`).
    pub fn sub_borrow(&mut self, ty: Type, a: Value, b: Value, borrow_in: Value) -> (Value, Value) {
        self.bump_use(a);
        self.bump_use(b);
        self.bump_use(borrow_in);
        self.push_two_result_node(
            InstNode {
                op: Opcode::SubBorrow,
                ty,
                subop: 0,
                flags: 0,
                use_count: 0,
                aux16: borrow_in.0 as i16,
                args: [a.0, b.0],
            },
            Type::I1,
        )
    }

    /// Emits `%r = <ty>.clmul %a, %b` (carry-less multiplication over GF(2), low width bits).
    pub fn clmul(&mut self, ty: Type, a: Value, b: Value) -> Value {
        self.binop(Opcode::Clmul, ty, a, b)
    }

    /// Emits `%p = stack.alloc_dyn %bytes, align=M` (dynamic 16-byte-aligned stack allocation).
    pub fn stack_alloc_dyn(&mut self, bytes: Value, align: u32) -> Value {
        self.bump_use(bytes);
        self.push_node(InstNode {
            op: Opcode::StackAllocDyn,
            ty: Type::Ptr,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [bytes.0, align.max(16)],
        })
    }

    /// Emits `%r = <ty>.abs %a` (integer or floating-point absolute value).
    pub fn abs(&mut self, ty: Type, a: Value) -> Value {
        self.unop(Opcode::Abs, ty, a)
    }

    /// Emits `%r = <ty>.floor %a` (floating-point floor toward -infinity).
    pub fn ffloor(&mut self, ty: Type, a: Value) -> Value {
        self.unop(Opcode::FFloor, ty, a)
    }

    /// Emits `%r = <ty>.ceil %a` (floating-point ceiling toward +infinity).
    pub fn fceil(&mut self, ty: Type, a: Value) -> Value {
        self.unop(Opcode::FCeil, ty, a)
    }

    /// Emits `%r = <ty>.trunc %a` (floating-point truncate toward zero).
    pub fn ftrunc(&mut self, ty: Type, a: Value) -> Value {
        self.unop(Opcode::FTrunc, ty, a)
    }

    /// Emits `%r = <ty>.nearest %a` (floating-point round to nearest even).
    pub fn fnearest(&mut self, ty: Type, a: Value) -> Value {
        self.unop(Opcode::FNearest, ty, a)
    }
}
