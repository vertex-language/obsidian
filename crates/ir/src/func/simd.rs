//! SIMD `v128` lanes/shuffles, carry/borrow arithmetic, `clmul`, FP rounding, and dynamic stack alloc.

use super::*;

impl Function {
    // =========================================================================
    // 4.5. Portable 128-Bit SIMD (`v128`)
    // =========================================================================

    /// Emits `%v = <vty>.splat.<lane> %scalar` (broadcast scalar across all lanes of a vector).
    pub fn v128_splat(&mut self, lane: SimdLane, scalar: Value) -> Value {
        self.bump_use(scalar);
        self.push_node(InstNode {
            op: Opcode::V128Splat,
            ty: lane.vec_type(),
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

    /// Emits `%v = <vty>.replace_lane.<lane> %vec, %val, lane_idx`.
    pub fn v128_replace_lane(&mut self, lane: SimdLane, vec: Value, val: Value, lane_idx: u8) -> Value {
        self.bump_use(vec);
        self.bump_use(val);
        self.push_node(InstNode {
            op: Opcode::V128ReplaceLane,
            ty: lane.vec_type(),
            subop: lane as u8,
            flags: 0,
            use_count: 0,
            aux16: lane_idx as i16,
            args: [vec.0, val.0],
        })
    }

    /// Emits `%v = <vty>.add.<lane> %a, %b`.
    pub fn v128_add(&mut self, lane: SimdLane, a: Value, b: Value) -> Value {
        self.bump_use(a);
        self.bump_use(b);
        self.push_node(InstNode {
            op: Opcode::V128Add,
            ty: lane.vec_type(),
            subop: lane as u8,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [a.0, b.0],
        })
    }

    /// Emits `%v = <vty>.sub.<lane> %a, %b`.
    pub fn v128_sub(&mut self, lane: SimdLane, a: Value, b: Value) -> Value {
        self.bump_use(a);
        self.bump_use(b);
        self.push_node(InstNode {
            op: Opcode::V128Sub,
            ty: lane.vec_type(),
            subop: lane as u8,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [a.0, b.0],
        })
    }

    /// Emits `%v = <vty>.mul.<lane> %a, %b`.
    pub fn v128_mul(&mut self, lane: SimdLane, a: Value, b: Value) -> Value {
        self.bump_use(a);
        self.bump_use(b);
        self.push_node(InstNode {
            op: Opcode::V128Mul,
            ty: lane.vec_type(),
            subop: lane as u8,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [a.0, b.0],
        })
    }

    /// Emits `%v = <vty>.fma.<lane> %a, %b, %c` (`a * b + c` lane-wise).
    pub fn v128_fma(&mut self, lane: SimdLane, a: Value, b: Value, c: Value) -> Value {
        self.bump_use(a);
        self.bump_use(b);
        self.bump_use(c);
        let aux = self.encode_aux(c);
        self.push_node(InstNode {
            op: Opcode::V128Fma,
            ty: lane.vec_type(),
            subop: lane as u8,
            flags: 0,
            use_count: 0,
            aux16: aux,
            args: [a.0, b.0],
        })
    }

    /// Emits `%v = <vty>.bitselect %mask, %a, %b` (`(a & mask) | (b & ~mask)`).
    pub fn vec_bitselect(&mut self, ty: Type, mask: Value, a: Value, b: Value) -> Value {
        self.bump_use(mask);
        self.bump_use(a);
        self.bump_use(b);
        let subop = match ty {
            Type::V32 => SimdLane::I8x4 as u8,
            Type::V64 => SimdLane::I8x8 as u8,
            _ => SimdLane::I8x16 as u8,
        };
        let aux = self.encode_aux(mask);
        self.push_node(InstNode {
            op: Opcode::V128Bitselect,
            ty,
            subop,
            flags: 0,
            use_count: 0,
            aux16: aux,
            args: [a.0, b.0],
        })
    }

    /// Emits `%v = v128.bitselect %mask, %a, %b` (`(a & mask) | (b & ~mask)`).
    pub fn v128_bitselect(&mut self, mask: Value, a: Value, b: Value) -> Value {
        self.vec_bitselect(Type::V128, mask, a, b)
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

    /// Emits `%v = <vty>.swizzle %table, %indices` (dynamic byte lookup; out-of-range produces `0`).
    pub fn vec_swizzle(&mut self, ty: Type, table: Value, indices: Value) -> Value {
        self.bump_use(table);
        self.bump_use(indices);
        let lane = match ty {
            Type::V32 => SimdLane::I8x4,
            Type::V64 => SimdLane::I8x8,
            _ => SimdLane::I8x16,
        };
        self.push_node(InstNode {
            op: Opcode::V128Swizzle,
            ty,
            subop: lane as u8,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [table.0, indices.0],
        })
    }

    /// Emits `%v = v128.swizzle %table, %indices` (dynamic 16-byte lookup; out-of-range `>= 16` produces `0`).
    pub fn v128_swizzle(&mut self, table: Value, indices: Value) -> Value {
        self.vec_swizzle(Type::V128, table, indices)
    }

    /// Emits `%v = <vty>.shuffle %a, %b, [lanes; N]` (N = 4 for v32, 8 for v64, 16 for v128).
    pub fn vec_shuffle(&mut self, ty: Type, a: Value, b: Value, lanes: &[u8]) -> Value {
        self.bump_use(a);
        self.bump_use(b);
        let mut buf = [0u8; 16];
        let n = lanes.len().min(16);
        buf[..n].copy_from_slice(&lanes[..n]);
        let lo = u64::from_le_bytes(buf[0..8].try_into().unwrap());
        let hi = u64::from_le_bytes(buf[8..16].try_into().unwrap());
        let pool_idx = self.const_pool.len() as i16;
        self.const_pool.push(lo);
        if ty == Type::V128 {
            self.const_pool.push(hi);
        }
        let lane = match ty {
            Type::V32 => SimdLane::I8x4,
            Type::V64 => SimdLane::I8x8,
            _ => SimdLane::I8x16,
        };
        self.push_node(InstNode {
            op: Opcode::V128Shuffle,
            ty,
            subop: lane as u8,
            flags: InstFlags::CONST_POOL64,
            use_count: 0,
            aux16: pool_idx,
            args: [a.0, b.0],
        })
    }

    /// Emits `%v = v128.shuffle %a, %b, [lanes; 16]` (selects 16 bytes from `a` (`0..16`) and `b` (`16..32`)).
    pub fn v128_shuffle(&mut self, a: Value, b: Value, lanes: [u8; 16]) -> Value {
        self.vec_shuffle(Type::V128, a, b, &lanes)
    }

    /// Emits `%res, %carry_out = <ty>.add.carry %a, %b, %carry_in` (`res = a + b + (carry_in & 1)`).
    pub fn add_carry(&mut self, ty: Type, a: Value, b: Value, carry_in: Value) -> (Value, Value) {
        self.bump_use(a);
        self.bump_use(b);
        self.bump_use(carry_in);
        let aux = self.encode_aux(carry_in);
        self.push_two_result_node(
            InstNode {
                op: Opcode::AddCarry,
                ty,
                subop: 0,
                flags: 0,
                use_count: 0,
                aux16: aux,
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
        let aux = self.encode_aux(borrow_in);
        self.push_two_result_node(
            InstNode {
                op: Opcode::SubBorrow,
                ty,
                subop: 0,
                flags: 0,
                use_count: 0,
                aux16: aux,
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
