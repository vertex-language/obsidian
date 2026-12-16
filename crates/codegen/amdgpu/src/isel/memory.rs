//! Loads, stores, atomics and the memory model.
//!
//! **Pointers.** A pointer whose memory space is known to be group or private memory is a
//! 32-bit offset into it (a constant, for a variable or stack slot); any other is a 64-bit
//! flat address, where group and private memory appear in an *aperture*: the high half is the
//! aperture's base, the low half the offset. A pointer becomes flat where its space is no
//! longer known: where it meets one of another space, is stored, or turns into an integer.
//!
//! **Ordering** follows LLVM's memory model for GFX10-GFX11 at agent scope for device memory
//! and workgroup scope for group memory. A release waits until everything the wave did before
//! is done; an acquire waits for its own access and then empties the caches that other waves
//! do not write through: L0 (per compute unit), and L1 (per shader array) at agent scope.
//! GFX12 says the same differently: an access and an invalidate name the scope they are for.
//! On GFX942 (LLVM's `SIGfx940CacheControl`) an atomic load or store names the agent scope
//! (`sc1`) to bypass the caches of the compute unit; a release writes back L2 (`buffer_wbl2
//! sc1`) and an acquire invalidates (`buffer_inv sc1`). The waves of a group share a compute
//! unit there, so group scope needs neither.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use obsidian_ir as ir;
use obsidian_ir::{GpuOp, MemSpace, Opcode, Type};
use obsidian_isa_amdgpu::{code, Arch, Mods, Operand};

use super::{Isel, Val};
use crate::mir::{Class, Opnd};
use crate::AmdgpuError;

/// `s_waitcnt` immediates: `expcnt` 2:0, `lgkmcnt` 9:4, `vmcnt` 15:10, all ones for no wait.
const WAIT_LGKM: u16 = 0xfc07;
const WAIT_VM: u16 = 0x03f7;
/// GFX12 scopes: the shader engine (which a group is all in), and the device.
const SCOPE_SE: u8 = 1;
const SCOPE_DEV: u8 = 2;

impl Isel<'_> {
    // ---- pointers -----------------------------------------------------------------------

    pub(super) fn space(&self, p: ir::Value) -> MemSpace {
        self.spaces.get(self.fi, p).unwrap_or(MemSpace::Generic)
    }

    /// Whether pointer `p` is a 32-bit offset into group or private memory.
    pub(super) fn is_offset(&self, p: ir::Value) -> bool {
        matches!(self.space(p), MemSpace::Group | MemSpace::Private)
    }

    /// The dwords value `v` takes.
    pub(super) fn dwords_of(&self, v: ir::Value) -> Result<u8, AmdgpuError> {
        let t = self.ty(v);
        if t == Type::Ptr && self.is_offset(v) { Ok(1) } else { self.dwords(t) }
    }

    /// Defines `v`, a pointer to offset `at` of group or private memory.
    pub(super) fn def_offset(&mut self, v: ir::Value, at: u32, natural: MemSpace) {
        let x = Val::Imm(u128::from(at));
        let x = if self.is_offset(v) { x } else { self.flat(x, natural) };
        self.def(v, x);
    }

    /// The flat address of offset `x` in `space`.
    fn flat(&mut self, x: Val, space: MemSpace) -> Val {
        let base = if space == MemSpace::Group { code::SHARED_BASE } else { code::PRIVATE_BASE };
        let s = self.vr(Class::S, 2);
        self.f.emit("s_mov_b64", &[Self::dst(s, 2)], &[Opnd::Phys(Operand::special(base))]);
        let class = if self.is_v(x) { Class::V } else { Class::S };
        let r = self.vr(class, 2);
        self.mov(Val::R { r, lo: 0, n: 1 }, x);
        self.mov(Val::R { r, lo: 1, n: 1 }, Val::R { r: s, lo: 1, n: 1 });
        Self::whole(r, 2)
    }

    /// Pointer (or any other value) `v` as data: a flat address if it is a pointer.
    pub(super) fn data(&mut self, v: ir::Value) -> Result<Val, AmdgpuError> {
        let x = self.val(v)?;
        if self.ty(v) != Type::Ptr || !self.is_offset(v) {
            return Ok(x);
        }
        if self.func.const_bits(v) == Some(0) {
            return Ok(x); // null
        }
        Ok(self.flat(x, self.space(v)))
    }

    pub(super) fn ptr_add(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), AmdgpuError> {
        let (a0, a1) = (ir::Value(node.args[0]), ir::Value(node.args[1]));
        let x = self.val(a0)?;
        let t = if self.is_offset(v) { Type::I32 } else { Type::I64 };
        let off = if node.has_inline_imm1() {
            Val::Imm(node.inline_imm1() as i128 as u128)
        } else {
            let (o, from) = (self.val(a1)?, self.ty(a1));
            match (t, from) {
                (Type::I32, Type::I64) => Self::part(o, 0),
                _ if t == from => o,
                _ => self.cast(v, Opcode::ExtS, from, t, o)?,
            }
        };
        let r = match (x, off) {
            (Val::Imm(a), Val::Imm(b)) if t == Type::I32 => Val::Imm(a.wrapping_add(b) & 0xffff_ffff),
            _ => self.int_binop(v, Opcode::Add, t, x, off)?,
        };
        self.def(v, r);
        Ok(())
    }

    pub(super) fn ptr_diff(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), AmdgpuError> {
        let (a0, a1) = (ir::Value(node.args[0]), ir::Value(node.args[1]));
        let r = if self.is_offset(a0) && self.space(a0) == self.space(a1) {
            let (x, y) = (self.val(a0)?, self.val(a1)?);
            let d = self.int_binop(v, Opcode::Sub, Type::I32, x, y)?;
            if node.ty == Type::I64 { self.cast(v, Opcode::ExtS, Type::I32, Type::I64, d)? } else { d }
        } else {
            let (x, y) = (self.data(a0)?, self.data(a1)?);
            let d = self.int_binop(v, Opcode::Sub, Type::I64, x, y)?;
            if node.ty == Type::I64 { d } else { Self::part(d, 0) }
        };
        self.def(v, r);
        Ok(())
    }

    // ---- accesses -----------------------------------------------------------------------

    /// How to reach `offset` bytes past `p`: the instruction family, its address operands,
    /// and the offset left for the instruction itself.
    fn address(&mut self, p: ir::Value, offset: i64) -> Result<Address, AmdgpuError> {
        let x = self.val(p)?;
        let space = self.space(p);
        let (family, range) = match space {
            MemSpace::Device | MemSpace::Const => (Family::Global, -4096..4096),
            MemSpace::Generic => (Family::Flat, 0..4096),
            MemSpace::Group => (Family::Ds, 0..65536),
            MemSpace::Private => (Family::Scratch, -4096..4096),
        };
        let off = Opnd::Phys(Operand::Off);
        if let (Val::Imm(at), true) = (x, self.is_offset(p)) {
            let at = i64::from((at as i64 + offset) as u32);
            let (addr, offset) = match family {
                Family::Scratch if range.contains(&at) => (off, at),
                Family::Ds => {
                    let zero = self.in_vgprs(Val::Imm(0), 1);
                    (self.o(zero), at)
                }
                _ => {
                    let a = self.in_vgprs(Val::Imm(at as u128), 1);
                    (self.o(a), 0)
                }
            };
            if !range.contains(&offset) {
                return Err(self.err(format!("an access at offset {at} of group memory, which ends at 65536")));
            }
            return Ok(Address { family, addr, offset: offset as i32 });
        }
        let n = if self.is_offset(p) { 1 } else { 2 };
        // An LDS access adds its offset without wrapping, so a negative index that a positive
        // offset makes up for must be added first; offsets this backend folds come from the
        // IR's field offsets, which start from a valid pointer.
        let (x, offset) = if range.contains(&offset) {
            (x, offset as i32)
        } else {
            (self.int_binop(p, Opcode::Add, if n == 1 { Type::I32 } else { Type::I64 }, x, Val::Imm(offset as i128 as u128))?, 0)
        };
        let x = self.in_vgprs(x, n);
        Ok(Address { family, addr: self.o(x), offset })
    }

    /// Emits a memory instruction: `[dst,] address, data..`, spelt for its family. An `atomic`
    /// one is seen by, and reads what was last written by, the whole device.
    fn access(&mut self, name: &str, a: &Address, dst: Option<Opnd>, data: &[Opnd], atomic: bool) {
        let mut uses: Vec<Opnd> = alloc::vec![a.addr];
        uses.extend_from_slice(data);
        if matches!(a.family, Family::Global | Family::Scratch) {
            uses.push(Opnd::Phys(Operand::Off));
        }
        let defs: &[Opnd] = match &dst {
            Some(d) => core::slice::from_ref(d),
            None => &[],
        };
        // `scratch_store off, data, off`: the address comes first either way.
        self.f.emit(name, defs, &uses).m = match a.family {
            Family::Global | Family::Flat if atomic && self.gfx12() => {
                let th = u8::from(dst.is_some() && name.contains("_atomic_"));
                Mods { offset: a.offset, scope: SCOPE_DEV, th, ..Mods::default() }
            }
            // `sc0` for a value returned, `sc1` (kept in `dlc`) for agent scope on a load or store.
            Family::Global | Family::Flat if atomic && self.gfx942() => {
                let rmw = name.contains("_atomic_");
                Mods { offset: a.offset, glc: rmw && dst.is_some(), dlc: !rmw, ..Mods::default() }
            }
            Family::Global | Family::Flat => Mods { offset: a.offset, glc: atomic && dst.is_some(), ..Mods::default() },
            _ => Mods { offset: a.offset, ..Mods::default() },
        };
    }

    /// The size suffix of a load or store of `t`, and its register's dwords.
    fn kind(&self, t: Type, what: &str) -> Result<(&'static str, u8), AmdgpuError> {
        Ok(match t {
            Type::I8 => ("8", 1),
            Type::I16 | Type::F16 | Type::Bf16 => ("16", 1),
            Type::I32 | Type::F32 | Type::V32 => ("b32", 1),
            Type::I64 | Type::F64 | Type::Ptr | Type::V64 => ("b64", 2),
            Type::I128 | Type::V128 => ("b128", 4),
            _ => return Err(self.err(format!("{what} {t:?} is not supported on amdgpu yet"))),
        })
    }

    pub(super) fn load(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), AmdgpuError> {
        let t = node.ty;
        let (kind, n) = if node.op == Opcode::LoadExt {
            let k = match node.subop {
                0 => "u8",
                1 => "i8",
                2 => "u16",
                3 => "i16",
                _ => "b32",
            };
            (String::from(k), 1)
        } else {
            let (k, n) = self.kind(t, "loading")?;
            (if k.starts_with('b') { String::from(k) } else { format!("u{k}") }, n)
        };
        let a = self.address(ir::Value(node.args[0]), node.aux16 as i64)?;
        let r = self.vr(Class::V, n);
        self.access(&format!("{}_load_{kind}", a.family.prefix()), &a, Some(Self::dst(r, n)), &[], false);
        let x = Self::whole(r, n);
        let x = if node.op == Opcode::LoadExt && t == Type::I64 {
            let signed = matches!(node.subop, 1 | 3 | 5);
            self.widen(v, x, 2, signed)?
        } else {
            x
        };
        self.def(v, x);
        Ok(())
    }

    pub(super) fn store(&mut self, node: &ir::InstNode) -> Result<(), AmdgpuError> {
        let (kind, n) = self.kind(node.ty, "storing")?;
        let x = if node.has_inline_imm1() { Val::Imm(node.inline_imm1() as i128 as u128) } else { self.data(ir::Value(node.args[1]))? };
        let a = self.address(ir::Value(node.args[0]), node.aux16 as i64)?;
        let data = self.in_vgprs(x, n);
        let kind = kind.trim_start_matches('b');
        self.access(&format!("{}_store_b{kind}", a.family.prefix()), &a, None, &[self.o(data)], false);
        Ok(())
    }

    // ---- ordering -----------------------------------------------------------------------

    fn wait(&mut self, simm: u16) {
        if !self.gfx12() {
            self.f.emit("s_waitcnt", &[], &[]).m.simm = simm;
            return;
        }
        // (What `lgkmcnt` counts matters here for group memory only.)
        self.f.emit(match (simm & !WAIT_VM == 0, simm & !WAIT_LGKM == 0) {
            (true, true) => "s_wait_loadcnt_dscnt",
            (true, false) => "s_wait_loadcnt",
            _ => "s_wait_dscnt",
        }, &[], &[]);
    }

    /// Waits for every store of the wave to be done.
    fn wait_stores(&mut self) {
        if self.gfx12() {
            self.f.emit("s_wait_storecnt", &[], &[]);
        } else {
            self.f.emit("s_waitcnt_vscnt", &[Self::null()], &[]);
        }
    }

    /// Everything the wave did to memory before is done and visible.
    fn release(&mut self) {
        if self.gfx942() {
            // The write-back is in order with the stores; GFX9 counts both in `vmcnt`.
            self.f.emit_on(Arch::Gfx942, "buffer_wbl2", &[], &[]).m.dlc = true;
            self.wait(WAIT_VM & WAIT_LGKM);
            return;
        }
        self.wait(WAIT_VM & WAIT_LGKM);
        self.wait_stores();
    }

    /// [`Self::release`] before an atomic access to `space`. On GFX942 the waves of a group
    /// share one cache, which keeps their device memory accesses in order: at group scope only
    /// group memory is waited for.
    fn release_to(&mut self, space: MemSpace) {
        if self.gfx942() && space == MemSpace::Group {
            self.wait(WAIT_LGKM);
        } else {
            self.release();
        }
    }

    /// What other threads of the group (`agent`: of the device) released can be read.
    fn invalidate(&mut self, agent: bool) {
        if self.gfx942() {
            if agent {
                self.f.emit_on(Arch::Gfx942, "buffer_inv", &[], &[]).m.dlc = true;
            }
            return;
        }
        if self.gfx12() {
            self.f.emit("global_inv", &[], &[]).m.scope = if agent { SCOPE_DEV } else { SCOPE_SE };
            return;
        }
        if agent {
            self.f.emit("buffer_gl1_inv", &[], &[]);
        }
        self.f.emit("buffer_gl0_inv", &[], &[]);
    }

    /// Waits for an atomic access just made, then makes what it read from visible.
    fn acquire(&mut self, family: Family, returns: bool) {
        match family {
            Family::Ds => self.wait(WAIT_LGKM),
            _ if !returns => {
                self.wait_stores();
                if family == Family::Flat {
                    self.wait(WAIT_LGKM);
                }
            }
            Family::Flat => self.wait(WAIT_VM & WAIT_LGKM),
            _ => self.wait(WAIT_VM),
        }
        self.invalidate(family != Family::Ds);
    }

    pub(super) fn fence(&mut self, order: u8) {
        if order == 0 {
            return;
        }
        if order == 1 && self.gfx942() {
            // An acquire has nothing to write back.
            self.wait(WAIT_VM & WAIT_LGKM);
        } else {
            self.release();
        }
        if order != 2 {
            self.invalidate(true);
        }
    }

    /// `gpu.barrier`: the waves of the group meet, each with its memory accesses of the kinds
    /// named done, and what the others did visible.
    pub(super) fn barrier(&mut self, flags: u32) {
        if flags & GpuOp::MEM_DEVICE != 0 && self.gfx942() {
            // Group scope: the group's waves share a cache that keeps their accesses to device
            // memory in order, so as LLVM's, the barrier waits for group memory only.
            self.wait(WAIT_LGKM);
        } else if flags & GpuOp::MEM_DEVICE != 0 {
            self.release();
        } else if flags & GpuOp::MEM_GROUP != 0 {
            self.wait(WAIT_LGKM);
        }
        if self.gfx12() {
            // Barrier -1 is the group's own.
            self.f.emit("s_barrier_signal", &[], &[Opnd::Phys(Operand::int(-1))]);
            self.f.emit("s_barrier_wait", &[], &[]).m.simm = -1i16 as u16;
        } else {
            self.f.emit("s_barrier", &[], &[]);
        }
        if flags & GpuOp::MEM_DEVICE != 0 {
            self.invalidate(false);
        }
    }

    // ---- atomics ------------------------------------------------------------------------

    pub(super) fn atomic(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), AmdgpuError> {
        let (pv, xv) = (ir::Value(node.args[0]), ir::Value(node.args[1]));
        let space = self.space(pv);
        if space == MemSpace::Private {
            return Err(self.err("atomics on a thread's own stack are not supported on amdgpu"));
        }
        let t = node.ty;
        let order = if node.op == Opcode::AtomicRmw { node.subop >> 4 } else { node.subop };
        // (A store's own order is never acquire, nor a load's release.)
        let (acquires, releases) = (matches!(order, 1 | 3 | 4), matches!(order, 2..=4));
        match node.op {
            Opcode::AtomicLoad => {
                if order == 4 && self.gfx942() {
                    // (A load writes nothing back: it waits, as LLVM's does.)
                    self.wait(if space == MemSpace::Group { WAIT_LGKM } else { WAIT_VM & WAIT_LGKM });
                } else if order == 4 {
                    self.release_to(space);
                }
                let (kind, n) = self.kind(t, "atomically loading")?;
                let kind = if kind.starts_with('b') { String::from(kind) } else { format!("u{kind}") };
                let a = self.address(pv, 0)?;
                let r = self.vr(Class::V, n);
                self.access(&format!("{}_load_{kind}", a.family.prefix()), &a, Some(Self::dst(r, n)), &[], true);
                if acquires {
                    self.acquire(a.family, true);
                }
                self.def(v, Self::whole(r, n));
            }
            Opcode::AtomicStore => {
                if releases {
                    self.release_to(space);
                }
                let x = if node.has_inline_imm1() { Val::Imm(node.inline_imm1() as i128 as u128) } else { self.data(xv)? };
                let (kind, n) = self.kind(if node.has_inline_imm1() { t } else { self.ty(xv) }, "atomically storing")?;
                let a = self.address(pv, 0)?;
                let data = self.in_vgprs(x, n);
                let kind = kind.trim_start_matches('b');
                self.access(&format!("{}_store_b{kind}", a.family.prefix()), &a, None, &[self.o(data)], true);
            }
            Opcode::AtomicRmw => {
                let x = if node.has_inline_imm1() { Val::Imm(node.inline_imm1() as i128 as u128) } else { self.data(xv)? };
                let (name, x) = self.rmw_name(v, node.subop & 15, t, x)?;
                if releases {
                    self.release_to(space);
                }
                let n = self.dwords(t)?;
                let a = self.address(pv, 0)?;
                let data = self.in_vgprs(x, n);
                let returns = self.func.insts[v.index()].use_count > 0;
                let (pre, rtn) = match a.family {
                    Family::Ds => ("ds", if returns { "_rtn" } else { "" }),
                    f => (f.prefix(), "_atomic"),
                };
                let (verb, ty) = name;
                let name = match (a.family, verb) {
                    (Family::Ds, "swap") => format!("ds_storexchg_rtn_{ty}"),
                    (Family::Ds, _) => format!("ds_{verb}{rtn}_{ty}"),
                    _ => format!("{pre}{rtn}_{verb}_{ty}"),
                };
                // An exchange in LDS always returns the old value.
                let has_dst = returns || name.starts_with("ds_storexchg");
                let dst = has_dst.then(|| self.vr(Class::V, n));
                self.access(&name, &a, dst.map(|r| Self::dst(r, n)), &[self.o(data)], true);
                if acquires {
                    self.acquire(a.family, has_dst);
                }
                if let Some(r) = dst {
                    self.def(v, Self::whole(r, n));
                }
            }
            _ => {
                if t == Type::F32 {
                    return Err(self.err("atomic.cas on f32; compare the bits as i32"));
                }
                let n = match t {
                    Type::I32 => 1,
                    Type::I64 | Type::Ptr => 2,
                    _ => return Err(self.err(format!("atomic.cas on {t:?} is not supported on amdgpu yet"))),
                };
                let (old, new) = (self.data(xv)?, self.data(self.func.aux_value(node))?);
                if releases {
                    self.release_to(space);
                }
                let a = self.address(pv, 0)?;
                let r = self.vr(Class::V, n);
                let bits = 32 * u32::from(n);
                if a.family == Family::Ds {
                    let (new, cmp) = (self.in_vgprs(new, n), self.in_vgprs(old, n));
                    self.access(&format!("ds_cmpstore_rtn_b{bits}"), &a, Some(Self::dst(r, n)), &[self.o(new), self.o(cmp)], true);
                } else {
                    // One tuple: the new value, then the one to compare with.
                    let pair = self.vr(Class::V, 2 * n);
                    for i in 0..n {
                        self.mov(Val::R { r: pair, lo: i, n: 1 }, Self::part(new, i));
                        self.mov(Val::R { r: pair, lo: n + i, n: 1 }, Self::part(old, i));
                    }
                    self.access(&format!("{}_atomic_cmpswap_b{bits}", a.family.prefix()), &a, Some(Self::dst(r, n)), &[Self::dst(pair, 2 * n)], true);
                }
                if acquires {
                    self.acquire(a.family, true);
                }
                let seen = Self::whole(r, n);
                self.def(v, seen);
                let ok = ir::Value(v.0 + 1);
                if self.func.insts[ok.index()].use_count > 0 {
                    let old = self.src_n(old, n);
                    let m = self.mask_reg();
                    self.f.emit(&format!("v_cmp_eq_u{bits}"), &[self.m(m)], &[old, self.o(seen)]);
                    self.def(ok, Val::Mask(m));
                }
            }
        }
        Ok(())
    }

    /// The verb and type suffix of a read-modify-write, and the operand it takes.
    fn rmw_name(&mut self, v: ir::Value, op: u8, t: Type, x: Val) -> Result<((&'static str, &'static str), Val), AmdgpuError> {
        use ir::AtomicRmwOp as A;
        let wide = match t {
            Type::I32 => false,
            Type::I64 => true,
            Type::F32 if op == A::Add as u8 => return Ok((("add", "f32"), x)),
            Type::F32 if op == A::Sub as u8 => {
                let r = self.vr(Class::V, 1);
                self.f.emit("v_xor_b32", &[Self::dst(r, 1)], &[Opnd::Phys(Operand::Lit(0x8000_0000)), self.o(x)]);
                return Ok((("add", "f32"), Self::whole(r, 1)));
            }
            Type::F32 if op == A::Xchg as u8 => return Ok((("swap", "b32"), x)),
            Type::Ptr if op == A::Xchg as u8 => return Ok((("swap", "b64"), x)),
            _ => return Err(self.err(format!("this atomic read-modify-write on {t:?} is not supported on amdgpu yet"))),
        };
        let ty = |narrow: &'static str, w: &'static str| if wide { w } else { narrow };
        let _ = v;
        Ok((
            match op {
                x if x == A::Add as u8 => ("add", ty("u32", "u64")),
                x if x == A::Sub as u8 => ("sub", ty("u32", "u64")),
                x if x == A::And as u8 => ("and", ty("b32", "b64")),
                x if x == A::Or as u8 => ("or", ty("b32", "b64")),
                x if x == A::Xor as u8 => ("xor", ty("b32", "b64")),
                x if x == A::Xchg as u8 => ("swap", ty("b32", "b64")),
                x if x == A::MaxS as u8 => ("max", ty("i32", "i64")),
                x if x == A::MinS as u8 => ("min", ty("i32", "i64")),
                x if x == A::MaxU as u8 => ("max", ty("u32", "u64")),
                x if x == A::MinU as u8 => ("min", ty("u32", "u64")),
                _ => return Err(self.err("an atomic nand that was not expanded (internal error)")),
            },
            x,
        ))
    }
}

/// The instructions that reach a memory space.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum Family {
    Global,
    Flat,
    Ds,
    Scratch,
}

impl Family {
    fn prefix(self) -> &'static str {
        match self {
            Self::Global => "global",
            Self::Flat => "flat",
            Self::Ds => "ds",
            Self::Scratch => "scratch",
        }
    }
}

struct Address {
    family: Family,
    addr: Opnd,
    offset: i32,
}
