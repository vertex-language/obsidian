//! Memory load/store, bulk memory, atomic, bit-manipulation, and frame builders for [`Function`].

use super::*;

impl Function {
    // =========================================================================
    // 4. Memory Loads, Stores & Atomics
    // =========================================================================

    /// Emits `<ty>.load %ptr [, offset=N]`.
    pub fn load(&mut self, ty: Type, ptr: Value, offset: i16) -> Value {
        self.load_aligned(ty, ptr, offset, None)
    }

    /// Emits `<ty>.load %ptr [, offset=N] [, align=A]`.
    pub fn load_aligned(&mut self, ty: Type, ptr: Value, offset: i16, align: Option<u32>) -> Value {
        self.bump_use(ptr);
        let flags = align.and_then(InstNode::encode_align).unwrap_or(0);
        self.push_node(InstNode {
            op: Opcode::Load,
            ty,
            subop: 0,
            flags,
            use_count: 0,
            aux16: offset,
            args: [ptr.0, 0],
        })
    }

    /// Emits `<ty>.load.ext_<kind> %ptr [, offset=N]`.
    pub fn load_ext(&mut self, ty: Type, ext: LoadExtKind, ptr: Value, offset: i16) -> Value {
        self.load_ext_aligned(ty, ext, ptr, offset, None)
    }

    /// Emits `<ty>.load.ext_<kind> %ptr [, offset=N] [, align=A]`.
    pub fn load_ext_aligned(
        &mut self,
        ty: Type,
        ext: LoadExtKind,
        ptr: Value,
        offset: i16,
        align: Option<u32>,
    ) -> Value {
        self.bump_use(ptr);
        let flags = align.and_then(InstNode::encode_align).unwrap_or(0);
        self.push_node(InstNode {
            op: Opcode::LoadExt,
            ty,
            subop: ext as u8,
            flags,
            use_count: 0,
            aux16: offset,
            args: [ptr.0, 0],
        })
    }

    #[inline]
    pub fn i1_load(&mut self, ptr: Value, offset: i16) -> Value {
        self.load(Type::I1, ptr, offset)
    }

    #[inline]
    pub fn i8_load(&mut self, ptr: Value, offset: i16) -> Value {
        self.load(Type::I8, ptr, offset)
    }

    #[inline]
    pub fn i16_load(&mut self, ptr: Value, offset: i16) -> Value {
        self.load(Type::I16, ptr, offset)
    }

    #[inline]
    pub fn i32_load(&mut self, ptr: Value, offset: i16) -> Value {
        self.load(Type::I32, ptr, offset)
    }

    #[inline]
    pub fn i64_load(&mut self, ptr: Value, offset: i16) -> Value {
        self.load(Type::I64, ptr, offset)
    }

    #[inline]
    pub fn ptr_load(&mut self, ptr: Value, offset: i16) -> Value {
        self.load(Type::Ptr, ptr, offset)
    }

    #[inline]
    pub fn f32_load(&mut self, ptr: Value, offset: i16) -> Value {
        self.load(Type::F32, ptr, offset)
    }

    #[inline]
    pub fn f64_load(&mut self, ptr: Value, offset: i16) -> Value {
        self.load(Type::F64, ptr, offset)
    }

    #[inline]
    pub fn v128_load(&mut self, ptr: Value, offset: i16) -> Value {
        self.load(Type::V128, ptr, offset)
    }

    /// Emits `<ty>.store %ptr, %val [, offset=N]`.
    pub fn store(&mut self, ty: Type, ptr: Value, val: Value, offset: i16) {
        self.store_aligned(ty, ptr, val, offset, None);
    }

    /// Emits `<ty>.store %ptr, %val [, offset=N] [, align=A]`.
    pub fn store_aligned(&mut self, ty: Type, ptr: Value, val: Value, offset: i16, align: Option<u32>) {
        self.bump_use(ptr);
        self.bump_use(val);
        let flags = align.and_then(InstNode::encode_align).unwrap_or(0);
        self.push_node(InstNode {
            op: Opcode::Store,
            ty,
            subop: 0,
            flags,
            use_count: 0,
            aux16: offset,
            args: [ptr.0, val.0],
        });
    }

    #[inline]
    pub fn i1_store(&mut self, ptr: Value, val: Value, offset: i16) {
        self.store(Type::I1, ptr, val, offset);
    }

    #[inline]
    pub fn i8_store(&mut self, ptr: Value, val: Value, offset: i16) {
        self.store(Type::I8, ptr, val, offset);
    }

    #[inline]
    pub fn i16_store(&mut self, ptr: Value, val: Value, offset: i16) {
        self.store(Type::I16, ptr, val, offset);
    }

    #[inline]
    pub fn i32_store(&mut self, ptr: Value, val: Value, offset: i16) {
        self.store(Type::I32, ptr, val, offset);
    }

    #[inline]
    pub fn i64_store(&mut self, ptr: Value, val: Value, offset: i16) {
        self.store(Type::I64, ptr, val, offset);
    }

    #[inline]
    pub fn ptr_store(&mut self, ptr: Value, val: Value, offset: i16) {
        self.store(Type::Ptr, ptr, val, offset);
    }

    #[inline]
    pub fn f32_store(&mut self, ptr: Value, val: Value, offset: i16) {
        self.store(Type::F32, ptr, val, offset);
    }

    #[inline]
    pub fn f64_store(&mut self, ptr: Value, val: Value, offset: i16) {
        self.store(Type::F64, ptr, val, offset);
    }

    #[inline]
    pub fn v128_store(&mut self, ptr: Value, val: Value, offset: i16) {
        self.store(Type::V128, ptr, val, offset);
    }

    /// Emits `mem.copy %dst, %src, %len`.
    pub fn mem_copy(&mut self, dst: Value, src: Value, len: Value) {
        self.bump_use(dst);
        self.bump_use(src);
        self.bump_use(len);
        let aux = self.encode_aux(len);
        self.push_node(InstNode {
            op: Opcode::MemCopy,
            ty: Type::Void,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: aux,
            args: [dst.0, src.0],
        });
    }

    /// Emits `mem.copy %dst, %src, len_bytes` with a constant byte count (`0..=65535`).
    pub fn mem_copy_imm(&mut self, dst: Value, src: Value, len_bytes: u16) {
        if len_bytes == 0 {
            return;
        }
        self.bump_use(dst);
        self.bump_use(src);
        self.push_node(InstNode {
            op: Opcode::MemCopy,
            ty: Type::Void,
            subop: 0,
            flags: InstFlags::INLINE_IMM1,
            use_count: 0,
            aux16: len_bytes as i16,
            args: [dst.0, src.0],
        });
    }

    /// Emits overlap-safe `mem.copy` (`memmove`) with dynamic byte length `%len`.
    pub fn mem_move(&mut self, dst: Value, src: Value, len: Value) {
        self.bump_use(dst);
        self.bump_use(src);
        self.bump_use(len);
        let aux = self.encode_aux(len);
        self.push_node(InstNode {
            op: Opcode::MemCopy,
            ty: Type::Void,
            subop: 1,
            flags: 0,
            use_count: 0,
            aux16: aux,
            args: [dst.0, src.0],
        });
    }

    /// Emits overlap-safe `mem.move %dst, %src, len_bytes` with a constant byte count (`0..=65535`).
    pub fn mem_move_imm(&mut self, dst: Value, src: Value, len_bytes: u16) {
        if len_bytes == 0 {
            return;
        }
        self.bump_use(dst);
        self.bump_use(src);
        self.push_node(InstNode {
            op: Opcode::MemCopy,
            ty: Type::Void,
            subop: 1,
            flags: InstFlags::INLINE_IMM1,
            use_count: 0,
            aux16: len_bytes as i16,
            args: [dst.0, src.0],
        });
    }

    /// Emits `mem.fill %dst, %byte_val, %len`.
    pub fn mem_fill(&mut self, dst: Value, byte_val: Value, len: Value) {
        self.bump_use(dst);
        self.bump_use(byte_val);
        self.bump_use(len);
        let aux = self.encode_aux(len);
        self.push_node(InstNode {
            op: Opcode::MemFill,
            ty: Type::Void,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: aux,
            args: [dst.0, byte_val.0],
        });
    }

    /// Emits `mem.fill %dst, %byte_val, len_bytes` with a constant byte count (`0..=65535`).
    pub fn mem_fill_imm(&mut self, dst: Value, byte_val: Value, len_bytes: u16) {
        if len_bytes == 0 {
            return;
        }
        self.bump_use(dst);
        self.bump_use(byte_val);
        self.push_node(InstNode {
            op: Opcode::MemFill,
            ty: Type::Void,
            subop: 0,
            flags: InstFlags::INLINE_IMM1,
            use_count: 0,
            aux16: len_bytes as i16,
            args: [dst.0, byte_val.0],
        });
    }

    /// Emits `<ty>.atomic.load.<order> %ptr`.
    pub fn atomic_load(&mut self, ty: Type, order: MemOrder, ptr: Value) -> Value {
        self.bump_use(ptr);
        self.push_node(InstNode {
            op: Opcode::AtomicLoad,
            ty,
            subop: order as u8,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [ptr.0, 0],
        })
    }

    /// Emits `<ty>.atomic.store.<order> %ptr, %val`.
    pub fn atomic_store(&mut self, ty: Type, order: MemOrder, ptr: Value, val: Value) {
        self.bump_use(ptr);
        self.bump_use(val);
        self.push_node(InstNode {
            op: Opcode::AtomicStore,
            ty,
            subop: order as u8,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [ptr.0, val.0],
        });
    }

    /// Emits `<ty>.atomic.rmw.<op>.<order> %ptr, %val`.
    pub fn atomic_rmw(
        &mut self,
        ty: Type,
        rmw_op: AtomicRmwOp,
        order: MemOrder,
        ptr: Value,
        val: Value,
    ) -> Value {
        self.bump_use(ptr);
        self.bump_use(val);
        let subop = ((order as u8) << 4) | (rmw_op as u8 & 0x0F);
        self.push_node(InstNode {
            op: Opcode::AtomicRmw,
            ty,
            subop,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [ptr.0, val.0],
        })
    }

    /// Emits `%old, %ok = <ty>.atomic.cas.<order> %ptr, %expected, %desired -> (ty, i1)`.
    pub fn atomic_cas(
        &mut self,
        ty: Type,
        order: MemOrder,
        ptr: Value,
        expected: Value,
        desired: Value,
    ) -> (Value, Value) {
        self.bump_use(ptr);
        self.bump_use(expected);
        self.bump_use(desired);
        let aux = self.encode_aux(desired);
        self.push_two_result_node(
            InstNode {
                op: Opcode::AtomicCas,
                ty,
                subop: order as u8,
                flags: 0,
                use_count: 0,
                aux16: aux,
                args: [ptr.0, expected.0],
            },
            Type::I1,
        )
    }

    /// Emits `i128.atomic.load.<order> %ptr -> i128`.
    #[inline]
    pub fn i128_atomic_load(&mut self, order: MemOrder, ptr: Value) -> Value {
        self.atomic_load(Type::I128, order, ptr)
    }

    /// Emits `i128.atomic.store.<order> %ptr, %val`.
    #[inline]
    pub fn i128_atomic_store(&mut self, order: MemOrder, ptr: Value, val: Value) {
        self.atomic_store(Type::I128, order, ptr, val)
    }

    /// Emits `i128.atomic.rmw.<op>.<order> %ptr, %val -> i128`.
    #[inline]
    pub fn i128_atomic_rmw(
        &mut self,
        rmw_op: AtomicRmwOp,
        order: MemOrder,
        ptr: Value,
        val: Value,
    ) -> Value {
        self.atomic_rmw(Type::I128, rmw_op, order, ptr, val)
    }

    /// Emits `%old, %ok = i128.atomic.cas.<order> %ptr, %expected, %desired -> (i128, i1)`.
    #[inline]
    pub fn i128_atomic_cas(
        &mut self,
        order: MemOrder,
        ptr: Value,
        expected: Value,
        desired: Value,
    ) -> (Value, Value) {
        self.atomic_cas(Type::I128, order, ptr, expected, desired)
    }

    /// Emits `mem.fence.<order>`.
    pub fn mem_fence(&mut self, order: MemOrder) {
        self.push_node(InstNode {
            op: Opcode::MemFence,
            ty: Type::Void,
            subop: order as u8,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [0, 0],
        });
    }

    /// Emits `spin.hint` (`pause` on x86-64, `yield` on AArch64).
    pub fn spin_hint(&mut self) {
        self.push_node(InstNode {
            op: Opcode::SpinHint,
            ty: Type::Void,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [0, 0],
        });
    }

    /// Emits `%r = <ty>.rotl %val, %amt`.
    pub fn rotl(&mut self, ty: Type, val: Value, amt: Value) -> Value {
        self.binop(Opcode::Rotl, ty, val, amt)
    }

    /// Emits `%r = <ty>.rotr %val, %amt`.
    pub fn rotr(&mut self, ty: Type, val: Value, amt: Value) -> Value {
        self.binop(Opcode::Rotr, ty, val, amt)
    }

    /// Emits `%r = <ty>.clz %a`.
    pub fn clz(&mut self, ty: Type, a: Value) -> Value {
        self.unop(Opcode::Clz, ty, a)
    }

    /// Emits `%r = <ty>.ctz %a`.
    pub fn ctz(&mut self, ty: Type, a: Value) -> Value {
        self.unop(Opcode::Ctz, ty, a)
    }

    /// Emits `%r = <ty>.popcnt %a`.
    pub fn popcnt(&mut self, ty: Type, a: Value) -> Value {
        self.unop(Opcode::Popcnt, ty, a)
    }

    /// Emits `%r = <ty>.bswap %a`.
    pub fn byte_swap(&mut self, ty: Type, a: Value) -> Value {
        self.unop(Opcode::ByteSwap, ty, a)
    }

    /// Emits `%r = <ty>.bitreverse %a`.
    pub fn bit_reverse(&mut self, ty: Type, a: Value) -> Value {
        self.unop(Opcode::BitReverse, ty, a)
    }

    /// Emits `%r = <ty>.min.s %a, %b` (signed integer minimum).
    pub fn min_s(&mut self, ty: Type, a: Value, b: Value) -> Value {
        self.binop(Opcode::MinS, ty, a, b)
    }

    /// Emits `%r = <ty>.min.u %a, %b` (unsigned integer minimum).
    pub fn min_u(&mut self, ty: Type, a: Value, b: Value) -> Value {
        self.binop(Opcode::MinU, ty, a, b)
    }

    /// Emits `%r = <ty>.max.s %a, %b` (signed integer maximum).
    pub fn max_s(&mut self, ty: Type, a: Value, b: Value) -> Value {
        self.binop(Opcode::MaxS, ty, a, b)
    }

    /// Emits `%r = <ty>.max.u %a, %b` (unsigned integer maximum).
    pub fn max_u(&mut self, ty: Type, a: Value, b: Value) -> Value {
        self.binop(Opcode::MaxU, ty, a, b)
    }

    /// Emits `%r = <ty>.add.sat_s %a, %b` (signed saturating addition).
    pub fn add_sat_s(&mut self, ty: Type, a: Value, b: Value) -> Value {
        self.binop(Opcode::AddSatS, ty, a, b)
    }

    /// Emits `%r = <ty>.add.sat_u %a, %b` (unsigned saturating addition).
    pub fn add_sat_u(&mut self, ty: Type, a: Value, b: Value) -> Value {
        self.binop(Opcode::AddSatU, ty, a, b)
    }

    /// Emits `%r = <ty>.sub.sat_s %a, %b` (signed saturating subtraction).
    pub fn sub_sat_s(&mut self, ty: Type, a: Value, b: Value) -> Value {
        self.binop(Opcode::SubSatS, ty, a, b)
    }

    /// Emits `%r = <ty>.sub.sat_u %a, %b` (unsigned saturating subtraction).
    pub fn sub_sat_u(&mut self, ty: Type, a: Value, b: Value) -> Value {
        self.binop(Opcode::SubSatU, ty, a, b)
    }

    /// Emits `%r = <ty>.and_not %a, %b` (`a & !b`, ARM64 `BIC`).
    pub fn and_not(&mut self, ty: Type, a: Value, b: Value) -> Value {
        self.binop(Opcode::AndNot, ty, a, b)
    }

    /// Emits `%r = <ty>.or_not %a, %b` (`a | !b`, ARM64 `ORN`).
    pub fn or_not(&mut self, ty: Type, a: Value, b: Value) -> Value {
        self.binop(Opcode::OrNot, ty, a, b)
    }

    /// Emits `%r = <ty>.xor_not %a, %b` (`!(a ^ b)`, ARM64 `EON`).
    pub fn xor_not(&mut self, ty: Type, a: Value, b: Value) -> Value {
        self.binop(Opcode::XorNot, ty, a, b)
    }

    /// Emits `%r = <ty>.fshl %hi, %lo, %amt` (funnel shift left: high bits of `(hi:lo) << (amt % W)`).
    pub fn fshl(&mut self, ty: Type, hi: Value, lo: Value, amt: Value) -> Value {
        self.bump_use(hi);
        self.bump_use(lo);
        self.bump_use(amt);
        let aux = self.encode_aux(amt);
        self.push_node(InstNode {
            op: Opcode::Fshl,
            ty,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: aux,
            args: [hi.0, lo.0],
        })
    }

    /// Emits `%r = <ty>.fshr %hi, %lo, %amt` (funnel shift right: low bits of `(hi:lo) >> (amt % W)`).
    pub fn fshr(&mut self, ty: Type, hi: Value, lo: Value, amt: Value) -> Value {
        self.bump_use(hi);
        self.bump_use(lo);
        self.bump_use(amt);
        let aux = self.encode_aux(amt);
        self.push_node(InstNode {
            op: Opcode::Fshr,
            ty,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: aux,
            args: [hi.0, lo.0],
        })
    }

    /// Emits `%r = <ty>.fma %a, %b, %c` (fused multiply-add `a * b + c` for `f32`/`f64`).
    pub fn ffma(&mut self, ty: Type, a: Value, b: Value, c: Value) -> Value {
        self.bump_use(a);
        self.bump_use(b);
        self.bump_use(c);
        let aux = self.encode_aux(c);
        self.push_node(InstNode {
            op: Opcode::FFma,
            ty,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: aux,
            args: [a.0, b.0],
        })
    }

    /// Emits `%r = <ty>.copysign %mag, %sign` (magnitude of `mag` with IEEE-754 sign bit of `sign`).
    pub fn fcopysign(&mut self, ty: Type, mag: Value, sign: Value) -> Value {
        self.binop(Opcode::FCopysign, ty, mag, sign)
    }

    /// Emits `mem.prefetch %ptr` (L1 read prefetch hint).
    pub fn mem_prefetch(&mut self, ptr: Value) {
        self.bump_use(ptr);
        self.push_node(InstNode {
            op: Opcode::MemPrefetch,
            ty: Type::Void,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [ptr.0, 0],
        });
    }

    /// Emits `%fp = frame.addr` (current frame pointer `RBP` / `X29`).
    pub fn frame_addr(&mut self) -> Value {
        self.push_node(InstNode {
            op: Opcode::FrameAddr,
            ty: Type::Ptr,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [0, 0],
        })
    }

    /// Emits `%ra = frame.return_addr` (caller return address).
    pub fn return_addr(&mut self) -> Value {
        self.push_node(InstNode {
            op: Opcode::ReturnAddr,
            ty: Type::Ptr,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [0, 0],
        })
    }

}
