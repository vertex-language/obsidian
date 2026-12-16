//! Integer operations without an instruction of their own: wide and checked arithmetic,
//! division, funnel shifts, bit counts. They are put together from
//! [`Isel::int_binop`]'s operations, so each runs on the scalar unit when its operands are
//! uniform, except where only the vector unit has the instruction.

use alloc::format;

use obsidian_ir as ir;
use obsidian_ir::{IntCC, Opcode, Type};
use obsidian_isa_amdgpu::Operand;

use super::waves::int;
use super::{Isel, Val};
use crate::mir::{Class, Opnd};
use crate::AmdgpuError;

pub(super) fn int_bits(t: Type) -> u32 {
    match t {
        Type::I1 => 1,
        Type::I8 => 8,
        Type::I16 => 16,
        Type::I32 => 32,
        Type::I128 => 128,
        _ => 64,
    }
}

pub(super) fn low_bits(bits: u32) -> u128 {
    if bits >= 128 { u128::MAX } else { (1 << bits) - 1 }
}

/// The value of `bits` bits of `x`, sign-extended.
pub(super) fn signed(x: u128, bits: u32) -> i128 {
    (x << (128 - bits)) as i128 >> (128 - bits)
}

pub(super) fn fold(op: Opcode, bits: u32, a: u128, b: u128) -> Option<u128> {
    use Opcode as O;
    let (ua, ub) = (a & low_bits(bits), b & low_bits(bits));
    let (sa, sb) = (signed(a, bits), signed(b, bits));
    let by = ub as u32 & (bits - 1);
    let r = match op {
        O::Add => a.wrapping_add(b),
        O::Sub => a.wrapping_sub(b),
        O::Mul => a.wrapping_mul(b),
        O::And => a & b,
        O::Or => a | b,
        O::Xor => a ^ b,
        O::Shl => ua << by,
        O::ShrU => ua >> by,
        O::ShrS => (sa >> by) as u128,
        O::MinS => sa.min(sb) as u128,
        O::MaxS => sa.max(sb) as u128,
        O::MinU => ua.min(ub),
        O::MaxU => ua.max(ub),
        _ => return None,
    };
    Some(r & low_bits(bits))
}

pub(super) fn fold_cmp(cc: IntCC, bits: u32, a: u128, b: u128) -> bool {
    let (ua, ub) = (a & low_bits(bits), b & low_bits(bits));
    let (sa, sb) = (signed(a, bits), signed(b, bits));
    match cc {
        IntCC::Eq => ua == ub,
        IntCC::Ne => ua != ub,
        IntCC::Slt => sa < sb,
        IntCC::Sle => sa <= sb,
        IntCC::Sgt => sa > sb,
        IntCC::Sge => sa >= sb,
        IntCC::Ult => ua < ub,
        IntCC::Ule => ua <= ub,
        IntCC::Ugt => ua > ub,
        IntCC::Uge => ua >= ub,
    }
}

fn k(x: i128) -> Val {
    Val::Imm(x as u128)
}

impl Isel<'_> {
    // ---- building blocks ----------------------------------------------------------------

    /// `n` dwords of `x` from `lo` on.
    pub(super) fn sub(x: Val, lo: u8, n: u8) -> Val {
        match x {
            Val::R { r, lo: at, .. } => Val::R { r, lo: at + lo, n },
            Val::Imm(b) => Val::Imm(b >> (32 * u32::from(lo)) & low_bits(32 * u32::from(n))),
            Val::Mask(_) => x,
        }
    }

    /// One value from its dwords, lowest first (a constant is one dword).
    pub(super) fn pack(&mut self, parts: &[Val]) -> Val {
        let mut dw = alloc::vec::Vec::with_capacity(4);
        for &p in parts {
            match p {
                Val::R { n, .. } => (0..n).for_each(|i| dw.push(Self::part(p, i))),
                _ => dw.push(p),
            }
        }
        if dw.iter().all(|x| matches!(x, Val::Imm(_))) {
            let bits = dw.iter().enumerate().fold(0, |b, (i, x)| if let Val::Imm(w) = x { b | (w & 0xffff_ffff) << (32 * i) } else { b });
            return Val::Imm(bits);
        }
        let n = dw.len() as u8;
        // Already together?
        if let Val::R { r, lo, .. } = dw[0]
            && dw.iter().enumerate().all(|(i, &x)| x == Val::R { r, lo: lo + i as u8, n: 1 })
        {
            return Val::R { r, lo, n };
        }
        let class = if dw.iter().any(|&x| self.is_v(x)) { Class::V } else { Class::S };
        let r = self.vr(class, n);
        for (i, &x) in dw.iter().enumerate() {
            self.mov(Val::R { r, lo: i as u8, n: 1 }, x);
        }
        Self::whole(r, n)
    }

    /// `x op y`, for the instruction being lowered.
    pub(super) fn bin(&mut self, op: Opcode, t: Type, x: Val, y: Val) -> Result<Val, AmdgpuError> {
        use Opcode as O;
        if let (Val::Imm(a), Val::Imm(b)) = (x, y)
            && let Some(r) = fold(op, int_bits(t), a, b)
        {
            return Ok(Val::Imm(r));
        }
        if let (Val::Imm(0), O::Add | O::Sub | O::Or | O::Xor | O::Shl | O::ShrU | O::ShrS) = (y, op)
            && t != Type::I1
        {
            return Ok(x);
        }
        self.int_binop(self.now, op, t, x, y)
    }

    pub(super) fn cmp(&mut self, cc: IntCC, t: Type, x: Val, y: Val) -> Result<Val, AmdgpuError> {
        self.compare(self.now, cc, t, x, y, false)
    }

    /// `c ? x : y`, `n` dwords.
    pub(super) fn sel(&mut self, c: Val, x: Val, y: Val, n: u8) -> Val {
        if let Val::Imm(b) = c {
            return if b & 1 != 0 { x } else { y };
        }
        if matches!(c, Val::Mask(_)) || self.is_v(x) || self.is_v(y) {
            let m = self.lane_mask(c);
            return self.pick(m, x, y, n);
        }
        self.set_scc(c);
        let r = self.vr(Class::S, n);
        for i in 0..n {
            let uses = [self.o(Self::part(x, i)), self.o(Self::part(y, i))];
            self.f.emit("s_cselect_b32", &[Opnd::Virt { r, lo: i, n: 1 }], &uses);
        }
        Self::whole(r, n)
    }

    pub(super) fn ext(&mut self, x: Val, from: Type, to: Type, signed: bool) -> Result<Val, AmdgpuError> {
        self.cast(self.now, if signed { Opcode::ExtS } else { Opcode::ExtU }, from, to, x)
    }

    fn not(&mut self, t: Type, x: Val) -> Result<Val, AmdgpuError> {
        self.bin(Opcode::Xor, t, x, Val::Imm(low_bits(int_bits(t))))
    }

    /// A shift amount, within the width of `t`.
    fn amount(&mut self, t: Type, y: Val) -> Result<Val, AmdgpuError> {
        self.bin(Opcode::And, Type::I32, Self::part(y, 0), k(i128::from(int_bits(t)) - 1))
    }

    // ---- 128 bits -----------------------------------------------------------------------

    /// What [`Isel::int_binop`] does dword by dword for other types.
    pub(super) fn wide_binop(&mut self, op: Opcode, x: Val, y: Val) -> Result<Val, AmdgpuError> {
        use Opcode as O;
        const L: Type = Type::I64;
        let (xl, xh) = (Self::sub(x, 0, 2), Self::sub(x, 2, 2));
        let (lo, hi) = match op {
            O::Mul => {
                let (yl, yh) = (Self::sub(y, 0, 2), Self::sub(y, 2, 2));
                let (lo, hi) = self.mul_wide(L, xl, yl, false)?;
                let a = self.bin(O::Mul, L, xl, yh)?;
                let b = self.bin(O::Mul, L, xh, yl)?;
                let hi = self.bin(O::Add, L, hi, a)?;
                (lo, self.bin(O::Add, L, hi, b)?)
            }
            O::Shl | O::ShrU | O::ShrS => {
                let a = self.amount(Type::I128, y)?;
                let big = self.cmp(IntCC::Uge, Type::I32, a, k(64))?;
                // (A 64-bit shift takes its amount modulo 64.)
                let a = self.bin(O::And, Type::I32, a, k(63))?;
                let rest = self.bin(O::Xor, Type::I32, a, k(63))?;
                if op == O::Shl {
                    let l = self.bin(O::Shl, L, xl, a)?;
                    let h = self.bin(O::Shl, L, xh, a)?;
                    let t = self.bin(O::ShrU, L, xl, k(1))?;
                    let t = self.bin(O::ShrU, L, t, rest)?;
                    let h = self.bin(O::Or, L, h, t)?;
                    (self.sel(big, k(0), l, 2), self.sel(big, l, h, 2))
                } else {
                    let l = self.bin(O::ShrU, L, xl, a)?;
                    let h = self.bin(op, L, xh, a)?;
                    let t = self.bin(O::Shl, L, xh, k(1))?;
                    let t = self.bin(O::Shl, L, t, rest)?;
                    let l = self.bin(O::Or, L, l, t)?;
                    let fill = if op == O::ShrS { self.bin(op, Type::I32, Self::part(x, 3), k(31))? } else { k(0) };
                    let fill = if let Val::Imm(0) = fill { fill } else { self.pack(&[fill, fill]) };
                    (self.sel(big, h, l, 2), self.sel(big, fill, h, 2))
                }
            }
            _ => return Err(self.err(format!("{op:?} on I128 is not supported on amdgpu yet"))),
        };
        let dw = [Self::part(lo, 0), Self::part(lo, 1), Self::part(hi, 0), Self::part(hi, 1)];
        Ok(self.pack(&dw))
    }

    pub(super) fn wide_compare(&mut self, cc: IntCC, x: Val, y: Val) -> Result<Val, AmdgpuError> {
        use Opcode as O;
        if matches!(cc, IntCC::Eq | IntCC::Ne) {
            let mut any = k(0);
            for i in 0..4 {
                let d = self.bin(O::Xor, Type::I32, Self::part(x, i), Self::part(y, i))?;
                any = self.bin(O::Or, Type::I32, d, any)?;
            }
            return self.cmp(cc, Type::I32, any, k(0));
        }
        let (strict, low) = match cc {
            IntCC::Slt => (cc, IntCC::Ult),
            IntCC::Sle => (IntCC::Slt, IntCC::Ule),
            IntCC::Sgt => (cc, IntCC::Ugt),
            IntCC::Sge => (IntCC::Sgt, IntCC::Uge),
            IntCC::Ult | IntCC::Ule => (IntCC::Ult, cc),
            _ => (IntCC::Ugt, cc),
        };
        let (xl, xh, yl, yh) = (Self::sub(x, 0, 2), Self::sub(x, 2, 2), Self::sub(y, 0, 2), Self::sub(y, 2, 2));
        let above = self.cmp(strict, Type::I64, xh, yh)?;
        let same = self.cmp(IntCC::Eq, Type::I64, xh, yh)?;
        let below = self.cmp(low, Type::I64, xl, yl)?;
        let t = self.bin(O::And, Type::I1, same, below)?;
        self.bin(O::Or, Type::I1, above, t)
    }

    // ---- multiplication -----------------------------------------------------------------

    /// `a * b + c`, 64 bits from 32.
    fn mad64(&mut self, a: Val, b: Val, c: Val) -> Val {
        let r = self.vr(Class::V, 2);
        self.f.vregs[r as usize].early_clobber = true;
        let c = self.src_n(c, 2);
        let uses = [self.o(a), self.o(b), c];
        self.f.emit("v_mad_u64_u32", &[Self::dst(r, 2), Self::null()], &uses);
        Self::whole(r, 2)
    }

    /// The low and high halves of the whole product.
    pub(super) fn mul_wide(&mut self, t: Type, x: Val, y: Val, signed: bool) -> Result<(Val, Val), AmdgpuError> {
        use Opcode as O;
        match t {
            Type::I8 | Type::I16 => {
                let (x, y) = (self.clean(x, t, signed), self.clean(y, t, signed));
                let p = self.bin(O::Mul, Type::I32, x, y)?;
                let hi = self.bin(O::ShrU, Type::I32, p, k(int_bits(t).into()))?;
                Ok((p, hi))
            }
            Type::I32 => {
                let lo = self.bin(O::Mul, t, x, y)?;
                let uses = [self.o(x), self.o(y)];
                let hi = match (self.is_v(x) || self.is_v(y), signed) {
                    (true, true) => self.valu("v_mul_hi_i32", &uses),
                    (true, false) => self.valu("v_mul_hi_u32", &uses),
                    (false, true) => self.salu("s_mul_hi_i32", &uses),
                    (false, false) => self.salu("s_mul_hi_u32", &uses),
                };
                Ok((lo, hi))
            }
            Type::I64 => {
                let (x0, x1, y0, y1) = (Self::part(x, 0), Self::part(x, 1), Self::part(y, 0), Self::part(y, 1));
                let lo = self.mad64(x0, y0, k(0));
                let carry = self.pack(&[Self::part(lo, 1), k(0)]);
                let a = self.mad64(x1, y0, carry);
                let low = self.pack(&[Self::part(a, 0), k(0)]);
                let b = self.mad64(x0, y1, low);
                let up = self.pack(&[Self::part(a, 1), k(0)]);
                let hi = self.mad64(x1, y1, up);
                let up = self.pack(&[Self::part(b, 1), k(0)]);
                let mut hi = self.bin(O::Add, t, hi, up)?;
                if signed {
                    // Each negative factor counted 2^64 times the other one too much.
                    for (p, q) in [(x, y), (y, x)] {
                        let s = self.bin(O::ShrS, Type::I32, Self::part(p, 1), k(31))?;
                        let s = self.pack(&[s, s]);
                        let s = self.bin(O::And, t, s, q)?;
                        hi = self.bin(O::Sub, t, hi, s)?;
                    }
                }
                Ok((self.pack(&[Self::part(lo, 0), Self::part(b, 0)]), hi))
            }
            _ => Err(self.err(format!("a widening multiply of {t:?} is not supported on amdgpu"))),
        }
    }

    // ---- division -----------------------------------------------------------------------

    /// Quotient and remainder. A zero divisor gives some value, and does not trap.
    pub(super) fn div_rem(&mut self, t: Type, x: Val, y: Val, signed: bool) -> Result<(Val, Val), AmdgpuError> {
        use Opcode as O;
        match t {
            Type::I8 | Type::I16 => {
                let (x, y) = (self.clean(x, t, signed), self.clean(y, t, signed));
                return self.div_rem(Type::I32, x, y, signed);
            }
            Type::I32 | Type::I64 => {}
            _ => return Err(self.err(format!("dividing {t:?} is not supported on amdgpu"))),
        }
        let bits = int_bits(t);
        if let Val::Imm(d) = y
            && (d & low_bits(bits)).is_power_of_two()
            && !(signed && d >> (bits - 1) & 1 != 0)
        {
            let d = d & low_bits(bits);
            let s = i128::from(d.trailing_zeros());
            // Rounding toward zero: a negative dividend is moved up by the divisor less one.
            let up = if signed && s > 0 {
                let sign = self.bin(O::ShrS, t, x, k(i128::from(bits) - 1))?;
                let bias = self.bin(O::ShrU, t, sign, k(i128::from(bits) - s))?;
                self.bin(O::Add, t, x, bias)?
            } else {
                x
            };
            let q = self.bin(if signed { O::ShrS } else { O::ShrU }, t, up, k(s))?;
            let whole = self.bin(O::And, t, up, Val::Imm(!(d - 1) & low_bits(bits)))?;
            let r = if signed { self.bin(O::Sub, t, x, whole)? } else { self.bin(O::And, t, x, Val::Imm(d - 1))? };
            return Ok((q, r));
        }
        if !signed {
            return if t == Type::I32 { self.udiv32(x, y) } else { self.udiv64(x, y) };
        }
        let (sx, sy) = (self.sign_of(t, x)?, self.sign_of(t, y)?);
        let (ax, ay) = (self.flip(t, x, sx)?, self.flip(t, y, sy)?);
        let (q, r) = self.div_rem(t, ax, ay, false)?;
        let sq = self.bin(O::Xor, t, sx, sy)?;
        Ok((self.flip(t, q, sq)?, self.flip(t, r, sx)?))
    }

    /// All ones if `x` is negative, else 0.
    fn sign_of(&mut self, t: Type, x: Val) -> Result<Val, AmdgpuError> {
        let top = if t == Type::I64 { 1 } else { 0 };
        let s = self.bin(Opcode::ShrS, Type::I32, Self::part(x, top), k(31))?;
        Ok(if top == 1 { self.pack(&[s, s]) } else { s })
    }

    /// `x`, negated if `s` is all ones.
    fn flip(&mut self, t: Type, x: Val, s: Val) -> Result<Val, AmdgpuError> {
        let y = self.bin(Opcode::Xor, t, x, s)?;
        self.bin(Opcode::Sub, t, y, s)
    }

    /// If `r >= d`, one more in the quotient.
    fn correct(&mut self, t: Type, q: Val, r: Val, d: Val) -> Result<(Val, Val), AmdgpuError> {
        use Opcode as O;
        let n = if t == Type::I64 { 2 } else { 1 };
        let m = self.cmp(IntCC::Uge, t, r, d)?;
        let (q1, r1) = (self.bin(O::Add, t, q, k(1))?, self.bin(O::Sub, t, r, d)?);
        Ok((self.sel(m, q1, q, n), self.sel(m, r1, r, n)))
    }

    /// 2^32 / y from an `f32` reciprocal, one step of Newton's method in integers, and a
    /// quotient at most 2 too small.
    fn udiv32(&mut self, x: Val, y: Val) -> Result<(Val, Val), AmdgpuError> {
        use Opcode as O;
        let t = Type::I32;
        let (x, y) = (self.in_vgprs(x, 1), self.in_vgprs(y, 1));
        let d = self.valu("v_cvt_f32_u32", &[self.o(y)]);
        let r = self.valu("v_rcp_iflag_f32", &[self.o(d)]);
        // Just below 2^32, so that the reciprocal is never too large.
        let r = self.valu("v_mul_f32", &[Opnd::Phys(Operand::Lit(0x4f7f_fffe)), self.o(r)]);
        let z = self.valu("v_cvt_u32_f32", &[self.o(r)]);
        let ny = self.bin(O::Sub, t, k(0), y)?;
        let e = self.bin(O::Mul, t, ny, z)?;
        let e = self.valu("v_mul_hi_u32", &[self.o(z), self.o(e)]);
        let z = self.bin(O::Add, t, z, e)?;
        let q = self.valu("v_mul_hi_u32", &[self.o(x), self.o(z)]);
        let p = self.bin(O::Mul, t, q, y)?;
        let r = self.bin(O::Sub, t, x, p)?;
        let (q, r) = self.correct(t, q, r, y)?;
        self.correct(t, q, r, y)
    }

    /// The same in 64 bits, with two steps of Newton's method.
    fn udiv64(&mut self, x: Val, y: Val) -> Result<(Val, Val), AmdgpuError> {
        use Opcode as O;
        let t = Type::I64;
        let l = |x: u32| Opnd::Phys(Operand::Lit(x));
        let (x, y) = (self.in_vgprs(x, 2), self.in_vgprs(y, 2));
        let lo = self.valu("v_cvt_f32_u32", &[self.o(Self::part(y, 0))]);
        let hi = self.valu("v_cvt_f32_u32", &[self.o(Self::part(y, 1))]);
        let d = self.valu("v_fma_f32", &[l(0x4f80_0000), self.o(hi), self.o(lo)]); // hi * 2^32 + lo
        let r = self.valu("v_rcp_f32", &[self.o(d)]);
        let r = self.valu("v_mul_f32", &[l(0x5f7f_fffc), self.o(r)]); // just below 2^64
        let h = self.valu("v_mul_f32", &[l(0x2f80_0000), self.o(r)]);
        let h = self.valu("v_trunc_f32", &[self.o(h)]);
        let r = self.valu("v_fma_f32", &[l(0xcf80_0000), self.o(h), self.o(r)]);
        let (zl, zh) = (self.valu("v_cvt_u32_f32", &[self.o(r)]), self.valu("v_cvt_u32_f32", &[self.o(h)]));
        let mut z = self.pack(&[zl, zh]);
        let ny = self.bin(O::Sub, t, k(0), y)?;
        for _ in 0..2 {
            let e = self.bin(O::Mul, t, ny, z)?;
            let (_, e) = self.mul_wide(t, z, e, false)?;
            z = self.bin(O::Add, t, z, e)?;
        }
        let (_, q) = self.mul_wide(t, x, z, false)?;
        let p = self.bin(O::Mul, t, q, y)?;
        let r = self.bin(O::Sub, t, x, p)?;
        let (q, r) = self.correct(t, q, r, y)?;
        self.correct(t, q, r, y)
    }

    // ---- checked and saturating arithmetic ----------------------------------------------

    /// The wrapped result, and whether the true one does not fit.
    fn overflow(&mut self, op: Opcode, t: Type, x: Val, y: Val) -> Result<(Val, Val), AmdgpuError> {
        use Opcode as O;
        let signed = matches!(op, O::AddOvfS | O::SubOvfS | O::MulOvfS);
        let plain = match op {
            O::AddOvfS | O::AddOvfU => O::Add,
            O::SubOvfS | O::SubOvfU => O::Sub,
            _ => O::Mul,
        };
        if matches!(t, Type::I8 | Type::I16) {
            // Exact in 32 bits (as a signed or an unsigned number).
            let (x, y) = (self.clean(x, t, signed), self.clean(y, t, signed));
            let r = self.bin(plain, Type::I32, x, y)?;
            let back = self.clean(r, t, signed);
            return Ok((r, self.cmp(IntCC::Ne, Type::I32, back, r)?));
        }
        if plain == O::Mul {
            let (lo, hi) = self.mul_wide(t, x, y, signed)?;
            let want = if signed { self.sign_of(t, lo)? } else { k(0) };
            return Ok((lo, self.cmp(IntCC::Ne, t, hi, want)?));
        }
        let r = self.bin(plain, t, x, y)?;
        let o = match (plain, signed) {
            (O::Add, false) => self.cmp(IntCC::Ult, t, r, x)?,
            (_, false) => self.cmp(IntCC::Ult, t, x, y)?,
            _ => {
                // The operands' signs call for another sign than the result has.
                let top = (int_bits(t) / 32 - 1) as u8;
                let (x, y, s) = (Self::part(x, top), Self::part(y, top), Self::part(r, top));
                let a = self.bin(O::Xor, Type::I32, x, if plain == O::Add { s } else { y })?;
                let b = self.bin(O::Xor, Type::I32, if plain == O::Add { y } else { x }, s)?;
                let c = self.bin(O::And, Type::I32, a, b)?;
                self.cmp(IntCC::Slt, Type::I32, c, k(0))?
            }
        };
        Ok((r, o))
    }

    fn saturate(&mut self, op: Opcode, t: Type, x: Val, y: Val) -> Result<Val, AmdgpuError> {
        use Opcode as O;
        let bits = int_bits(t);
        let (checked, signed) = match op {
            O::AddSatS => (O::AddOvfS, true),
            O::SubSatS => (O::SubOvfS, true),
            O::AddSatU => (O::AddOvfU, false),
            _ => (O::SubOvfU, false),
        };
        let (r, o) = self.overflow(checked, t, x, y)?;
        let n = self.dwords(t)?;
        let limit = if signed {
            // The limit on the first operand's side: it and the true result have the same sign.
            let top = n - 1;
            let h = if bits < 32 { self.clean(x, t, true) } else { Self::part(x, top) };
            let s = self.bin(O::ShrS, Type::I32, h, k(31))?;
            let h = self.bin(O::Xor, Type::I32, s, Val::Imm(low_bits((bits - 1) % 32)))?;
            let low = self.bin(O::Xor, Type::I32, s, Val::Imm(0xffff_ffff))?;
            let mut dw = [low; 4];
            dw[usize::from(top)] = h;
            self.pack(&dw[..usize::from(n)])
        } else if checked == O::AddOvfU {
            Val::Imm(low_bits(bits))
        } else {
            k(0)
        };
        Ok(self.sel(o, limit, r, n))
    }

    /// `x + y + c` or `x - y - c`, and the carry or borrow out.
    fn carry(&mut self, add: bool, t: Type, x: Val, y: Val, c: Val, ct: Type) -> Result<(Val, Val), AmdgpuError> {
        use Opcode as O;
        let c = if ct == Type::I1 { c } else { self.bin(O::And, Type::I32, Self::part(c, 0), k(1))? };
        let c = if ct == Type::I1 { self.ext(c, ct, Type::I32, false)? } else { c };
        if matches!(t, Type::I8 | Type::I16) {
            let (x, y) = (self.clean(x, t, false), self.clean(y, t, false));
            let op = if add { O::Add } else { O::Sub };
            let s = self.bin(op, Type::I32, x, y)?;
            let r = self.bin(op, Type::I32, s, c)?;
            let out = self.clean(r, t, false);
            return Ok((r, self.cmp(IntCC::Ne, Type::I32, out, r)?));
        }
        let c = self.ext(c, Type::I32, t, false)?;
        let checked = if add { O::AddOvfU } else { O::SubOvfU };
        let (s, o1) = self.overflow(checked, t, x, y)?;
        let (r, o2) = self.overflow(checked, t, s, c)?;
        Ok((r, self.bin(O::Or, Type::I1, o1, o2)?))
    }

    // ---- shifts and bits ----------------------------------------------------------------

    /// The high (`Fshl`) or low (`Fshr`) half of `hi:lo` shifted by `by`.
    fn funnel(&mut self, op: Opcode, t: Type, hi: Val, lo: Val, by: Val) -> Result<Val, AmdgpuError> {
        use Opcode as O;
        let left = op == O::Fshl;
        if t == Type::I32 && (self.is_v(hi) || self.is_v(lo) || self.is_v(by)) {
            let align = |me: &mut Self, h: Val, l: Val, by: Val| {
                let by = if let Val::Imm(b) = by { int(i64::from(b as u8 & 31)) } else { me.o(by) };
                let uses = [me.o(h), me.o(l), by];
                me.valu("v_alignbit_b32", &uses)
            };
            return Ok(match by {
                Val::Imm(b) if left && b & 31 == 0 => hi,
                Val::Imm(b) if left => align(self, hi, lo, k(i128::from(32 - (b as u32 & 31)))),
                _ if left => {
                    // One place to the right first: then 31 - by more, never 32.
                    let l = align(self, hi, lo, k(1));
                    let h = self.bin(O::ShrU, t, hi, k(1))?;
                    let by = self.not(t, by)?;
                    align(self, h, l, by)
                }
                _ => align(self, hi, lo, by),
            });
        }
        let by = self.amount(t, by)?;
        let rest = self.bin(O::Xor, Type::I32, by, k(i128::from(int_bits(t)) - 1))?;
        let (a, b) = if left {
            let a = self.bin(O::Shl, t, hi, by)?;
            let b = self.bin(O::ShrU, t, lo, k(1))?;
            (a, self.bin(O::ShrU, t, b, rest)?)
        } else {
            let a = self.bin(O::ShrU, t, lo, by)?;
            let b = self.bin(O::Shl, t, hi, k(1))?;
            (a, self.bin(O::Shl, t, b, rest)?)
        };
        self.bin(O::Or, t, a, b)
    }

    /// Zeros above the highest set bit, or below the lowest; the width if there is none.
    fn zeros(&mut self, t: Type, x: Val, leading: bool) -> Result<Val, AmdgpuError> {
        use Opcode as O;
        let bits = int_bits(t);
        let name = if leading { "v_clz_i32_u32" } else { "v_ctz_i32_b32" };
        if bits < 32 {
            if leading {
                let x = self.clean(x, t, false);
                let n = self.valu(name, &[self.o(x)]);
                let n = self.valu("v_min_u32", &[int(32), self.o(n)]);
                return self.bin(O::Sub, Type::I32, n, k(i128::from(32 - bits)));
            }
            let x = self.bin(O::Or, Type::I32, x, Val::Imm(1 << bits))?;
            return Ok(self.valu(name, &[self.o(x)]));
        }
        // The instruction gives -1 for 0. From the dword looked at last to the first one:
        let n = (bits / 32) as u8;
        let mut best = int(32);
        for i in 0..n {
            let at = if leading { i } else { n - 1 - i };
            let here = self.valu(name, &[self.o(Self::part(x, at))]);
            if i > 0 {
                let more = self.valu("v_add_nc_u32", &[int(32), best]);
                best = self.o(more);
            }
            let r = self.valu("v_min_u32", &[best, self.o(here)]);
            best = self.o(r);
        }
        let Opnd::Virt { r, .. } = best else { unreachable!() };
        self.ext(Self::whole(r, 1), Type::I32, if bits > 32 { t } else { Type::I32 }, false)
    }

    /// `x`'s dwords, each through `name`, in reverse order.
    fn reversed(&mut self, n: u8, x: Val, f: impl Fn(&mut Self, Val) -> Val) -> Val {
        let dw: alloc::vec::Vec<Val> = (0..n).rev().map(|i| f(self, Self::part(x, i))).collect();
        self.pack(&dw)
    }

    /// The operations of this file; `false` if `node` is none of them.
    pub(super) fn int_inst(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<bool, AmdgpuError> {
        use Opcode as O;
        let t = node.ty;
        let (a0, a1) = (ir::Value(node.args[0]), ir::Value(node.args[1]));
        let second = ir::Value(v.0 + 1);
        let bits = int_bits(t);
        macro_rules! rhs {
            () => {
                if node.has_inline_imm1() { Val::Imm(node.inline_imm1() as i128 as u128) } else { self.val(a1)? }
            };
        }
        if t == Type::I1 {
            // (Only the checked and bit operations get here; none means much for a boolean.)
            return Ok(false);
        }
        let r = match node.op {
            O::DivS | O::DivU | O::RemS | O::RemU | O::DivRemS | O::DivRemU => {
                let (x, y) = (self.val(a0)?, rhs!());
                let (q, r) = self.div_rem(t, x, y, matches!(node.op, O::DivS | O::RemS | O::DivRemS))?;
                if matches!(node.op, O::DivRemS | O::DivRemU) {
                    self.def(second, r);
                }
                if matches!(node.op, O::RemS | O::RemU) { r } else { q }
            }
            O::MulWideS | O::MulWideU => {
                let (x, y) = (self.val(a0)?, rhs!());
                let (lo, hi) = self.mul_wide(t, x, y, node.op == O::MulWideS)?;
                self.def(second, hi);
                lo
            }
            O::AddOvfS | O::AddOvfU | O::SubOvfS | O::SubOvfU | O::MulOvfS | O::MulOvfU => {
                let (x, y) = (self.val(a0)?, rhs!());
                let (r, o) = self.overflow(node.op, t, x, y)?;
                let o = self.bool_of(second, o);
                self.def(second, o);
                r
            }
            O::AddSatS | O::AddSatU | O::SubSatS | O::SubSatU => {
                let (x, y) = (self.val(a0)?, rhs!());
                self.saturate(node.op, t, x, y)?
            }
            O::AddCarry | O::SubBorrow => {
                let (x, y) = (self.val(a0)?, self.val(a1)?);
                let cv = self.func.aux_value(node);
                let (c, ct) = (self.val(cv)?, self.ty(cv));
                let (r, o) = self.carry(node.op == O::AddCarry, t, x, y, c, ct)?;
                let o = self.bool_of(second, o);
                self.def(second, o);
                r
            }
            O::AndNot | O::OrNot | O::XorNot => {
                let (x, y) = (self.val(a0)?, rhs!());
                let y = self.not(t, y)?;
                let op = match node.op {
                    O::AndNot => O::And,
                    O::OrNot => O::Or,
                    _ => O::Xor,
                };
                self.bin(op, t, x, y)?
            }
            O::Rotl | O::Rotr => {
                let (x, y) = (self.val(a0)?, rhs!());
                self.funnel(if node.op == O::Rotl { O::Fshl } else { O::Fshr }, t, x, x, y)?
            }
            O::Fshl | O::Fshr => {
                let (x, y) = (self.val(a0)?, self.val(a1)?);
                let by = self.val(self.func.aux_value(node))?;
                self.funnel(node.op, t, x, y, by)?
            }
            O::Clz | O::Ctz => {
                let x = self.val(a0)?;
                self.zeros(t, x, node.op == O::Clz)?
            }
            O::Popcnt => {
                let x = self.val(a0)?;
                let x = self.clean(x, t, false);
                let mut sum = int(0);
                for i in 0..self.dwords(t)? {
                    let s = self.valu("v_bcnt_u32_b32", &[self.o(Self::part(x, i)), sum]);
                    sum = self.o(s);
                }
                let Opnd::Virt { r, .. } = sum else { unreachable!() };
                self.ext(Self::whole(r, 1), Type::I32, if bits > 32 { t } else { Type::I32 }, false)?
            }
            O::ByteSwap if bits == 8 => self.val(a0)?,
            O::ByteSwap => {
                let x = self.val(a0)?;
                let pattern = if bits == 16 { 0x0c0c_0001 } else { 0x0001_0203 };
                self.reversed(self.dwords(t)?, x, |me, w| {
                    let w = me.o(w);
                    me.valu("v_perm_b32", &[w, w, Opnd::Phys(Operand::Lit(pattern))])
                })
            }
            O::BitReverse => {
                let x = self.val(a0)?;
                let r = self.reversed(self.dwords(t)?, x, |me, w| me.valu("v_bfrev_b32", &[me.o(w)]));
                if bits < 32 { self.bin(O::ShrU, Type::I32, r, k(i128::from(32 - bits)))? } else { r }
            }
            O::Clmul => {
                let (x, y) = (self.val(a0)?, rhs!());
                let y = self.in_vgprs(y, self.dwords(t)?);
                let mut sum = k(0);
                for i in 0..bits {
                    // All ones if bit `i` of `y` is set.
                    let m = self.valu("v_bfe_i32", &[self.o(Self::part(y, (i / 32) as u8)), int(i64::from(i % 32)), int(1)]);
                    let m = self.pack(&alloc::vec![m; usize::from(self.dwords(t)?)]);
                    let p = self.bin(O::Shl, t, x, k(i.into()))?;
                    let p = self.bin(O::And, t, p, m)?;
                    sum = self.bin(O::Xor, t, p, sum)?;
                }
                sum
            }
            _ => return Ok(false),
        };
        self.def(v, r);
        Ok(true)
    }

    /// The boolean `x` as `v` must hold it: a mask when `v` is divergent.
    fn bool_of(&mut self, v: ir::Value, x: Val) -> Val {
        if self.div.is_divergent(v) && !matches!(x, Val::Imm(_)) { self.lane_mask(x) } else { x }
    }
}
