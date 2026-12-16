//! Integer arithmetic, comparisons, selects and conversions.

use alloc::format;

use obsidian_ir as ir;
use obsidian_ir::{IntCC, Opcode, Type};
use obsidian_isa_amdgpu::{code, Operand};

use super::ints::int_bits;
use super::{imm32, lane_bits, mirror, Isel, Val};
use crate::mir::{Class, Opnd};
use crate::AmdgpuError;

impl Isel<'_> {
    /// The operand for `x`, `n` dwords wide (64-bit immediates must be inline constants).
    pub(super) fn src_n(&mut self, x: Val, n: u8) -> Opnd {
        match x {
            Val::Imm(b) if n == 2 => {
                let i = b as i64;
                if (-16..=64).contains(&i) {
                    Opnd::Phys(Operand::int(i))
                } else if let Operand::Const(c) = Operand::f32(f64::from_bits(b as u64) as f32)
                    && c != code::INV_2PI // (not the same number in both formats)
                    && f64::from(f64::from_bits(b as u64) as f32).to_bits() == b as u64
                {
                    Opnd::Phys(Operand::Const(c))
                } else {
                    let v = self.in_vgprs(x, 2);
                    self.o(v)
                }
            }
            Val::R { r, lo, .. } => Opnd::Virt { r, lo, n },
            _ => self.o(x),
        }
    }

    /// The two sources of a VALU instruction, swapped when commutative so that a non-VGPR
    /// comes first (where the 32-bit form takes it).
    pub(super) fn commute(&mut self, x: Val, y: Val, commutative: bool) -> (Opnd, Opnd) {
        if commutative && self.is_v(x) && !self.is_v(y) { (self.o(y), self.o(x)) } else { (self.o(x), self.o(y)) }
    }

    /// Zero- or sign-extends a narrow integer kept in 32 bits.
    pub(super) fn clean(&mut self, x: Val, t: Type, signed: bool) -> Val {
        let bits = match t {
            Type::I8 => 8,
            Type::I16 => 16,
            _ => return x,
        };
        if let Val::Imm(b) = x {
            let m = (1u128 << bits) - 1;
            let v = b & m;
            return Val::Imm(if signed && v >> (bits - 1) != 0 { (v | !m) & 0xffff_ffff } else { v });
        }
        if self.is_v(x) {
            let r = self.vr(Class::V, 1);
            let op = if signed { "v_bfe_i32" } else { "v_bfe_u32" };
            self.f.emit(op, &[Self::dst(r, 1)], &[self.o(x), Opnd::Phys(Operand::int(0)), Opnd::Phys(Operand::int(bits))]);
            Self::whole(r, 1)
        } else {
            let r = self.vr(Class::S, 1);
            let op = if signed { "s_bfe_i32" } else { "s_bfe_u32" };
            self.f.emit(op, &[Self::dst(r, 1)], &[self.o(x), Opnd::Phys(Operand::Lit((bits as u32) << 16))]);
            Self::whole(r, 1)
        }
    }

    pub(super) fn int_binop(&mut self, v: ir::Value, op: Opcode, t: Type, x: Val, y: Val) -> Result<Val, AmdgpuError> {
        use Opcode as O;
        if let (Val::Imm(a), Val::Imm(b)) = (x, y)
            && t != Type::I1
            && let Some(r) = super::ints::fold(op, int_bits(t), a, b)
        {
            return Ok(Val::Imm(r));
        }
        if t == Type::I1 {
            return self.bool_binop(op, x, y);
        }
        let n = match t {
            Type::I8 | Type::I16 | Type::I32 => 1,
            Type::I64 | Type::Ptr => 2,
            Type::I128 => 4,
            _ => return Err(self.err(format!("{op:?} on {t:?} is not supported on amdgpu yet"))),
        };
        // A multiply by a power of two is a shift.
        if op == O::Mul {
            let pow2 = |z: Val| match z {
                Val::Imm(b) if (b & super::ints::low_bits(int_bits(t))).is_power_of_two() => Some(u128::from(b.trailing_zeros())),
                _ => None,
            };
            if let Some(k) = pow2(y).filter(|_| !matches!(x, Val::Imm(_))) {
                return self.int_binop(v, O::Shl, t, x, Val::Imm(k));
            }
            if let Some(k) = pow2(x).filter(|_| !matches!(y, Val::Imm(_))) {
                return self.int_binop(v, O::Shl, t, y, Val::Imm(k));
            }
        }
        if n > 1 && matches!(op, O::MinS | O::MinU | O::MaxS | O::MaxU) {
            let cc = match op {
                O::MinS => IntCC::Slt,
                O::MinU => IntCC::Ult,
                O::MaxS => IntCC::Sgt,
                _ => IntCC::Ugt,
            };
            let c = self.compare(v, cc, t, x, y, false)?;
            return Ok(self.sel(c, x, y, n));
        }
        if n == 4 && !matches!(op, O::Add | O::Sub | O::And | O::Or | O::Xor) {
            return self.wide_binop(op, x, y);
        }
        let vector = self.div.is_divergent(v) || self.is_v(x) || self.is_v(y);
        // The instructions take a shift amount modulo 32 or 64.
        let y = match (op, t) {
            (O::Shl | O::ShrU | O::ShrS, Type::I8 | Type::I16) => {
                self.int_binop(v, O::And, Type::I32, Self::part(y, 0), Val::Imm(if t == Type::I8 { 7 } else { 15 }))?
            }
            _ => y,
        };
        // Narrow values: shifts right, min and max need their real bits.
        let (x, y) = if n == 1 && matches!(op, O::ShrU | O::ShrS | O::MinS | O::MinU | O::MaxS | O::MaxU) {
            let signed = matches!(op, O::ShrS | O::MinS | O::MaxS);
            let y = if matches!(op, O::ShrU | O::ShrS) { y } else { self.clean(y, t, signed) };
            (self.clean(x, t, signed), y)
        } else {
            (x, y)
        };
        if n == 1 {
            return Ok(if vector {
                let r = self.vr(Class::V, 1);
                let (name, commutative, rev) = match op {
                    O::Add => ("v_add_nc_u32", true, false),
                    O::Sub => ("v_sub_nc_u32", false, false),
                    O::Mul => ("v_mul_lo_u32", true, false),
                    O::And => ("v_and_b32", true, false),
                    O::Or => ("v_or_b32", true, false),
                    O::Xor => ("v_xor_b32", true, false),
                    O::Shl => ("v_lshlrev_b32", false, true),
                    O::ShrU => ("v_lshrrev_b32", false, true),
                    O::ShrS => ("v_ashrrev_i32", false, true),
                    O::MinS => ("v_min_i32", true, false),
                    O::MinU => ("v_min_u32", true, false),
                    O::MaxS => ("v_max_i32", true, false),
                    _ => ("v_max_u32", true, false),
                };
                let (a, b2) = if rev { (self.o(y), self.o(x)) } else { self.commute(x, y, commutative) };
                self.f.emit(name, &[Self::dst(r, 1)], &[a, b2]);
                Self::whole(r, 1)
            } else {
                let r = self.vr(Class::S, 1);
                let name = match op {
                    O::Add => "s_add_u32",
                    O::Sub => "s_sub_u32",
                    O::Mul => "s_mul_i32",
                    O::And => "s_and_b32",
                    O::Or => "s_or_b32",
                    O::Xor => "s_xor_b32",
                    O::Shl => "s_lshl_b32",
                    O::ShrU => "s_lshr_b32",
                    O::ShrS => "s_ashr_i32",
                    O::MinS => "s_min_i32",
                    O::MinU => "s_min_u32",
                    O::MaxS => "s_max_i32",
                    _ => "s_max_u32",
                };
                self.f.emit(name, &[Self::dst(r, 1)], &[self.o(x), self.o(y)]);
                Self::whole(r, 1)
            });
        }
        // 64 and 128 bits.
        let (xl, xh, yl, yh) = (Self::part(x, 0), Self::part(x, 1), Self::part(y, 0), Self::part(y, 1));
        if vector {
            let r = self.vr(Class::V, n);
            let hi = Opnd::Virt { r, lo: 1, n: 1 };
            match op {
                O::Add | O::Sub => {
                    let (c0, c1) = if op == O::Add { ("v_add_co_u32", "v_add_co_ci_u32") } else { ("v_sub_co_u32", "v_sub_co_ci_u32") };
                    for i in 0..n {
                        let d = Opnd::Virt { r, lo: i, n: 1 };
                        let (a, b2) = self.commute(Self::part(x, i), Self::part(y, i), op == O::Add);
                        let carry = if i + 1 < n { self.vcc() } else { Self::null() };
                        if i == 0 {
                            self.f.emit(c0, &[d, carry], &[a, b2]);
                        } else {
                            self.f.emit(c1, &[d, carry], &[a, b2, self.vcc()]);
                        }
                    }
                }
                O::And | O::Or | O::Xor => {
                    let name = match op {
                        O::And => "v_and_b32",
                        O::Or => "v_or_b32",
                        _ => "v_xor_b32",
                    };
                    for i in 0..n {
                        let (a, b2) = self.commute(Self::part(x, i), Self::part(y, i), true);
                        self.f.emit(name, &[Opnd::Virt { r, lo: i, n: 1 }], &[a, b2]);
                    }
                }
                O::Shl | O::ShrU | O::ShrS => {
                    let name = match op {
                        O::Shl => "v_lshlrev_b64",
                        O::ShrU => "v_lshrrev_b64",
                        _ => "v_ashrrev_i64",
                    };
                    let xs = self.src_n(x, 2);
                    let amt = self.o(yl);
                    self.f.emit(name, &[Self::dst(r, 2)], &[amt, xs]);
                }
                O::Mul => {
                    // lo*lo widened, plus both cross products in the high half.
                    let xl = self.inline_or_vgpr(xl);
                    self.f.vregs[r as usize].early_clobber = true;
                    self.f.emit("v_mad_u64_u32", &[Self::dst(r, 2), Self::null()], &[self.o(xl), self.o(yl), Opnd::Phys(Operand::int(0))]);
                    let t1 = self.vr(Class::V, 1);
                    let (a, b2) = self.commute(xl, yh, true);
                    self.f.emit("v_mul_lo_u32", &[Self::dst(t1, 1)], &[a, b2]);
                    let t2 = self.vr(Class::V, 1);
                    let (a, b2) = self.commute(xh, yl, true);
                    self.f.emit("v_mul_lo_u32", &[Self::dst(t2, 1)], &[a, b2]);
                    self.f.emit("v_add3_u32", &[hi], &[hi, Self::dst(t1, 1), Self::dst(t2, 1)]);
                }
                _ => return Err(self.err(format!("{op:?} on i64 is not supported on amdgpu yet"))),
            }
            Ok(Self::whole(r, n))
        } else {
            let r = self.vr(Class::S, n);
            let (lo, hi) = (Opnd::Virt { r, lo: 0, n: 1 }, Opnd::Virt { r, lo: 1, n: 1 });
            match op {
                O::Add | O::Sub => {
                    let (c0, c1) = if op == O::Add { ("s_add_u32", "s_addc_u32") } else { ("s_sub_u32", "s_subb_u32") };
                    for i in 0..n {
                        let uses = [self.o(Self::part(x, i)), self.o(Self::part(y, i))];
                        self.f.emit(if i == 0 { c0 } else { c1 }, &[Opnd::Virt { r, lo: i, n: 1 }], &uses);
                    }
                }
                O::And | O::Or | O::Xor => {
                    let name = match op {
                        O::And => "s_and_b32",
                        O::Or => "s_or_b32",
                        _ => "s_xor_b32",
                    };
                    for i in 0..n {
                        let uses = [self.o(Self::part(x, i)), self.o(Self::part(y, i))];
                        self.f.emit(name, &[Opnd::Virt { r, lo: i, n: 1 }], &uses);
                    }
                }
                O::Shl | O::ShrU | O::ShrS => {
                    let name = match op {
                        O::Shl => "s_lshl_b64",
                        O::ShrU => "s_lshr_b64",
                        _ => "s_ashr_i64",
                    };
                    let small = if let Val::Imm(b) = x { Some(Operand::int(b as i64)) } else { None };
                    let xs = match small {
                        Some(c @ Operand::Const(_)) => Opnd::Phys(c),
                        _ => {
                            let s = self.in_sgprs(x, 2);
                            self.o(s)
                        }
                    };
                    self.f.emit(name, &[Self::dst(r, 2)], &[xs, self.o(yl)]);
                }
                O::Mul => {
                    let t1 = self.vr(Class::S, 1);
                    let t2 = self.vr(Class::S, 1);
                    self.f.emit("s_mul_hi_u32", &[hi], &[self.o(xl), self.o(yl)]);
                    self.f.emit("s_mul_i32", &[Self::dst(t1, 1)], &[self.o(xl), self.o(yh)]);
                    self.f.emit("s_mul_i32", &[Self::dst(t2, 1)], &[self.o(xh), self.o(yl)]);
                    self.f.emit("s_add_u32", &[hi], &[hi, Self::dst(t1, 1)]);
                    self.f.emit("s_add_u32", &[hi], &[hi, Self::dst(t2, 1)]);
                    self.f.emit("s_mul_i32", &[lo], &[self.o(xl), self.o(yl)]);
                }
                _ => return Err(self.err(format!("{op:?} on i64 is not supported on amdgpu yet"))),
            }
            Ok(Self::whole(r, n))
        }
    }

    /// An operation on booleans: on 0/1 values when both are uniform, else on lane masks.
    fn bool_binop(&mut self, op: Opcode, x: Val, y: Val) -> Result<Val, AmdgpuError> {
        use Opcode as O;
        let name = match op {
            O::And | O::Mul | O::MinU | O::MaxS => "s_and",
            O::Or | O::MaxU | O::MinS => "s_or",
            O::Xor | O::Add | O::Sub => "s_xor",
            _ => return Err(self.err(format!("{op:?} on I1 is not supported on amdgpu"))),
        };
        if let (Val::Mask(_), _) | (_, Val::Mask(_)) = (x, y) {
            let (x, y) = if matches!(x, Val::Mask(_)) { (x, y) } else { (y, x) };
            let r = self.mask_reg();
            let one = match y {
                Val::Imm(b) => Some(b & 1 != 0),
                _ => None,
            };
            match (name, one) {
                ("s_xor", Some(true)) => {
                    let op = self.b("s_and_not1");
                    self.f.emit(&op, &[self.m(r)], &[self.exec(), self.o(x)]);
                }
                ("s_and", Some(true)) | ("s_or" | "s_xor", Some(false)) => return Ok(x),
                ("s_and", Some(false)) => return Ok(Val::Imm(0)),
                ("s_or", Some(true)) => return Ok(Val::Imm(1)),
                _ => {
                    let y = self.lane_mask(y);
                    let op = self.b(name);
                    self.f.emit(&op, &[self.m(r)], &[self.o(x), self.o(y)]);
                }
            }
            return Ok(Val::Mask(r));
        }
        let bit = |x: Val| if let Val::Imm(b) = x { Val::Imm(b & 1) } else { x };
        let (x, y) = (bit(x), bit(y));
        let (x, y) = (self.in_sgprs(x, 1), self.in_sgprs(y, 1));
        let r = self.vr(Class::S, 1);
        self.f.emit(&format!("{name}_b32"), &[Self::dst(r, 1)], &[self.o(x), self.o(y)]);
        Ok(Self::whole(r, 1))
    }

    pub(super) fn inline_or_vgpr(&mut self, x: Val) -> Val {
        match x {
            Val::Imm(b) if !matches!(imm32(b as u32), Operand::Const(_)) => self.in_vgprs(x, 1),
            _ => x,
        }
    }

    pub(super) fn icmp(&mut self, v: ir::Value, cc: IntCC, a0: ir::Value, a1: ir::Value, node: &ir::InstNode) -> Result<Val, AmdgpuError> {
        let t = self.ty(a0);
        let imm = node.has_inline_imm1().then(|| Val::Imm(node.inline_imm1() as i128 as u128));
        // Offsets into the same memory compare as they are; other pointers as flat addresses.
        let offsets = t == Type::Ptr && self.is_offset(a0) && (imm.is_some() || self.space(a0) == self.space(a1));
        let mut operand = |a: ir::Value| if t == Type::Ptr && !offsets { self.data(a) } else { self.val(a) };
        let (mut x, mut y) = (operand(a0)?, match imm {
            Some(y) => y,
            None => operand(a1)?,
        });
        let mut t = if offsets { Type::I32 } else { t };
        if t == Type::I1 {
            if matches!(cc, IntCC::Eq | IntCC::Ne) {
                let ne = self.bool_binop(Opcode::Xor, x, y)?;
                return if cc == IntCC::Ne { Ok(ne) } else { self.bool_binop(Opcode::Xor, ne, Val::Imm(1)) };
            }
            // A set sign bit is -1.
            let ext = if matches!(cc, IntCC::Slt | IntCC::Sle | IntCC::Sgt | IntCC::Sge) { Opcode::ExtS } else { Opcode::ExtU };
            let bit = |x: Val| if let Val::Imm(b) = x { Val::Imm(if ext == Opcode::ExtS && b & 1 != 0 { 0xffff_ffff } else { b & 1 }) } else { x };
            (x, y) = (bit(x), bit(y));
            if !matches!(x, Val::Imm(_)) {
                x = self.cast(v, ext, Type::I1, Type::I32, x)?;
            }
            if !matches!(y, Val::Imm(_)) {
                y = self.cast(v, ext, Type::I1, Type::I32, y)?;
            }
            t = Type::I32;
        }
        self.compare(v, cc, t, x, y, true)
    }

    /// `x cc y`, for value `v`. If `fuse`, the result may be left in SCC for the branch right
    /// after it.
    pub(super) fn compare(&mut self, v: ir::Value, cc: IntCC, t: Type, x: Val, y: Val, fuse: bool) -> Result<Val, AmdgpuError> {
        if let (Val::Imm(a), Val::Imm(b)) = (x, y) {
            return Ok(Val::Imm(super::ints::fold_cmp(cc, int_bits(t), a, b).into()));
        }
        if t == Type::I128 {
            return self.wide_compare(cc, x, y);
        }
        let signed = matches!(cc, IntCC::Slt | IntCC::Sle | IntCC::Sgt | IntCC::Sge);
        let (x, y) = (self.clean(x, t, signed), self.clean(y, t, signed));
        let n = self.dwords(t)?;
        let name = match cc {
            IntCC::Eq => "eq",
            IntCC::Ne => if self.div.is_divergent(v) || self.is_v(x) || self.is_v(y) { "ne" } else { "lg" },
            IntCC::Slt | IntCC::Ult => "lt",
            IntCC::Sle | IntCC::Ule => "le",
            IntCC::Sgt | IntCC::Ugt => "gt",
            IntCC::Sge | IntCC::Uge => "ge",
        };
        let sz = match (signed, n) {
            (true, 1) => "i32",
            (false, 1) => "u32",
            (true, _) => "i64",
            (false, _) => "u64",
        };
        let scalar_ok = !(self.div.is_divergent(v) || self.is_v(x) || self.is_v(y)) && (n == 1 || matches!(cc, IntCC::Eq | IntCC::Ne));
        if scalar_ok {
            let sz = if n == 2 { "u64" } else { sz };
            let (xo, yo) = if n == 2 {
                let xs = self.in_sgprs(x, 2);
                let ys = match y {
                    Val::Imm(b) if (-16..=64).contains(&(b as i64)) => Opnd::Phys(Operand::int(b as i64)),
                    _ => {
                        let s = self.in_sgprs(y, 2);
                        self.o(s)
                    }
                };
                (self.src_n(xs, 2), ys)
            } else {
                (self.o(x), self.o(y))
            };
            self.f.emit(&format!("s_cmp_{name}_{sz}"), &[], &[xo, yo]);
            if fuse && self.feeds_branch(v) {
                // SCC is the condition; the branch reads it there.
                self.scc_cond = Some(v);
                return Ok(Val::Imm(0));
            }
            let r = self.vr(Class::S, 1);
            self.f.emit("s_cselect_b32", &[Self::dst(r, 1)], &[Opnd::Phys(Operand::int(1)), Opnd::Phys(Operand::int(0))]);
            return Ok(Self::whole(r, 1));
        }
        let name = if name == "lg" { "ne" } else { name };
        // The VGPR second, where the 32-bit and `v_cmpx` forms want it.
        let (x, y, name) = if self.is_v(x) && !self.is_v(y) { (y, x, mirror(name)) } else { (x, y, name) };
        let r = self.vr(Class::S, lane_bits(self.wave64));
        let (xo, yo) = (self.src_n(x, n), self.src_n(y, n));
        self.f.emit(&format!("v_cmp_{name}_{sz}"), &[Self::dst(r, lane_bits(self.wave64))], &[xo, yo]);
        Ok(Val::Mask(r))
    }

    pub(super) fn select(&mut self, v: ir::Value, t: Type, c: Val, x: Val, y: Val) -> Result<Val, AmdgpuError> {
        if t == Type::I1 {
            let uniform = !matches!(c, Val::Mask(_)) && !matches!(x, Val::Mask(_)) && !matches!(y, Val::Mask(_));
            if uniform {
                self.set_scc(c);
                let r = self.vr(Class::S, 1);
                let (xs, ys) = (self.in_sgprs(x, 1), self.in_sgprs(y, 1));
                self.f.emit("s_cselect_b32", &[Self::dst(r, 1)], &[self.o(xs), self.o(ys)]);
                return Ok(Self::whole(r, 1));
            }
            let n = lane_bits(self.wave64);
            let (c, x, y) = (self.lane_mask(c), self.lane_mask(x), self.lane_mask(y));
            let (t1, t2, r) = (self.vr(Class::S, n), self.vr(Class::S, n), self.vr(Class::S, n));
            let (and, andn2, or) = (self.b("s_and"), self.b("s_and_not1"), self.b("s_or"));
            self.f.emit(&and, &[Self::dst(t1, n)], &[self.o(c), self.o(x)]);
            self.f.emit(&andn2, &[Self::dst(t2, n)], &[self.o(y), self.o(c)]);
            self.f.emit(&or, &[Self::dst(r, n)], &[Self::dst(t1, n), Self::dst(t2, n)]);
            return Ok(Val::Mask(r));
        }
        let n = self.dwords_of(v)?;
        let vector = self.div.is_divergent(v) || matches!(c, Val::Mask(_)) || self.is_v(x) || self.is_v(y);
        if !vector && n == 4 {
            return Ok(self.sel(c, x, y, n));
        }
        if !vector {
            self.set_scc(c);
            let r = self.vr(Class::S, n);
            let op = if n == 2 { "s_cselect_b64" } else { "s_cselect_b32" };
            let (xo, yo) = if n == 2 {
                let (xs, ys) = (self.in_sgprs(x, 2), self.in_sgprs(y, 2));
                (self.o(xs), self.o(ys))
            } else {
                (self.o(x), self.o(y))
            };
            self.f.emit(op, &[Self::dst(r, n)], &[xo, yo]);
            return Ok(Self::whole(r, n));
        }
        let m = self.lane_mask(c);
        let r = self.vr(Class::V, n);
        for i in 0..n {
            // `v_cndmask_b32 d, false, true, mask`.
            let (yi, xi) = (Self::part(y, i), Self::part(x, i));
            let xi = if self.is_v(xi) { xi } else { self.in_vgprs(xi, 1) };
            self.f.emit("v_cndmask_b32", &[Opnd::Virt { r, lo: i, n: 1 }], &[self.o(yi), self.o(xi), self.o(m)]);
        }
        Ok(Self::whole(r, n))
    }

    pub(super) fn cast(&mut self, v: ir::Value, op: Opcode, from: Type, to: Type, x: Val) -> Result<Val, AmdgpuError> {
        let (fw, tw) = (self.dwords(from)?, self.dwords(to)?);
        if from == Type::I1 {
            // 0/1 from a boolean.
            if let Val::Mask(m) = x {
                let r = self.vr(Class::V, 1);
                let one = if op == Opcode::ExtS { -1 } else { 1 };
                self.f.emit("v_cndmask_b32", &[Self::dst(r, 1)], &[Opnd::Phys(Operand::int(0)), Opnd::Phys(Operand::int(one)), self.o(Val::Mask(m))]);
                let lo = Self::whole(r, 1);
                return self.widen(v, lo, tw, op == Opcode::ExtS);
            }
            let lo = if op == Opcode::ExtS { self.int_binop(v, Opcode::Sub, Type::I32, Val::Imm(0), x)? } else { x };
            return self.widen(v, lo, tw, op == Opcode::ExtS);
        }
        match op {
            Opcode::ExtU | Opcode::ExtS => {
                let signed = op == Opcode::ExtS;
                if let Val::Imm(b) = x {
                    let bits = int_bits(from);
                    return Ok(Val::Imm(if signed { super::ints::signed(b, bits) as u128 } else { b & super::ints::low_bits(bits) }));
                }
                let lo = self.clean(x, from, signed);
                if tw == 1 {
                    return Ok(lo);
                }
                if fw == tw {
                    return Ok(x);
                }
                self.widen(v, if fw == 1 { lo } else { x }, tw, signed)
            }
            Opcode::Trunc => {
                if to == Type::I1 {
                    let lo = Self::part(x, 0);
                    if self.is_v(lo) || self.div.is_divergent(v) {
                        let r = self.vr(Class::S, lane_bits(self.wave64));
                        let bit = self.vr(Class::V, 1);
                        self.f.emit("v_and_b32", &[Self::dst(bit, 1)], &[Opnd::Phys(Operand::int(1)), self.o(lo)]);
                        self.f.emit("v_cmp_ne_u32", &[self.m(r)], &[Opnd::Phys(Operand::int(0)), Self::dst(bit, 1)]);
                        return Ok(Val::Mask(r));
                    }
                    let r = self.vr(Class::S, 1);
                    self.f.emit("s_and_b32", &[Self::dst(r, 1)], &[self.o(lo), Opnd::Phys(Operand::int(1))]);
                    return Ok(Self::whole(r, 1));
                }
                Ok(Self::sub(x, 0, tw))
            }
            _ => {
                // Bitcasts and pointer/integer conversions of the same width keep the bits.
                if fw == tw {
                    Ok(x)
                } else if tw < fw {
                    Ok(Self::sub(x, 0, tw))
                } else {
                    self.widen(v, x, tw, false)
                }
            }
        }
    }

    /// `x`, one or two dwords, widened to `n`, zero- or sign-extended.
    pub(super) fn widen(&mut self, v: ir::Value, x: Val, n: u8, signed: bool) -> Result<Val, AmdgpuError> {
        let from = if let Val::R { n, .. } = x { n } else { 1 };
        if n <= from {
            return Ok(x);
        }
        if let Val::Imm(b) = x {
            let b = b & 0xffff_ffff;
            return Ok(Val::Imm(if signed && b >> 31 != 0 { b | u128::MAX << 32 } else { b }));
        }
        if let Val::R { r, lo: 0, n: 1 } = x
            && !signed
            && n == 2
            && self.f.vregs[r as usize].hi_free
        {
            self.f.emit("v_mov_b32", &[Opnd::Virt { r, lo: 1, n: 1 }], &[Opnd::Phys(Operand::int(0))]);
            return Ok(Self::whole(r, 2));
        }
        let vector = self.is_v(x) || self.div.is_divergent(v);
        let r = self.vr(if vector { Class::V } else { Class::S }, n);
        let d = |i: u8| Val::R { r, lo: i, n: 1 };
        for i in 0..from {
            self.mov(d(i), Self::part(x, i));
        }
        if signed {
            let (top, to) = (self.o(Self::part(x, from - 1)), self.o(d(from)));
            if vector {
                self.f.emit("v_ashrrev_i32", &[to], &[Opnd::Phys(Operand::int(31)), top]);
            } else {
                self.f.emit("s_ashr_i32", &[to], &[top, Opnd::Phys(Operand::int(31))]);
            }
        }
        for i in from + u8::from(signed)..n {
            self.mov(d(i), if signed { d(from) } else { Val::Imm(0) });
        }
        Ok(Self::whole(r, n))
    }
}
