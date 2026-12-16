//! Floating point: arithmetic, conversions, division, square roots, fast math.
//!
//! - `f32` and `f64` have instructions for everything but division and square root, whose
//!   hardware approximations are refined until the result is correctly rounded.
//! - `f16` adds, multiplies, fuses and compares in the packed instructions' low half;
//!   everything else, and all of `bf16`, is computed in `f32` and rounded once to 16 bits.
//!   Every 16-bit float is an exact `f32`, and `f32` has at least `2p + 2` bits for both
//!   (`p` = 11 and 8), so `+ - * / sqrt` come out correctly rounded. `bf16` `fma` goes through
//!   `f64`, where the product is exact, and the sum is rounded to odd.
//! - `f64` and integers of more than 24 bits reach 16 bits through `f32` rounded to odd, which
//!   makes the second rounding correct.
//!
//! The mode register keeps denormals of every size, and rounds to nearest even.
//! A half is the low 16 bits of a register, whose high bits mean nothing.

use alloc::format;

use obsidian_ir as ir;
use obsidian_ir::{FloatCC, MathOp, Opcode, Type};
use obsidian_isa_amdgpu::{code, Mods, Operand};

use super::waves::int;
use super::{imm32, mirror, Isel, Val};
use crate::mir::{Class, Opnd};
use crate::AmdgpuError;

pub(super) fn is_half(t: Type) -> bool {
    matches!(t, Type::F16 | Type::Bf16)
}

fn f(x: f32) -> Opnd {
    Opnd::Phys(Operand::f32(x))
}

fn lit(x: u32) -> Opnd {
    Opnd::Phys(imm32(x))
}

/// Source modifiers: the sources `neg` and `abs` name are negated, made absolute.
fn mods(neg: u8, abs: u8) -> Mods {
    Mods { neg, abs, ..Mods::default() }
}

/// The floating-point constant `c` made absolute and then negated: the literal of an `f32`, or
/// the high half of an `f64`'s.
fn signed_const(c: Operand, neg: bool, abs: bool) -> Option<Operand> {
    let sign = |minus: bool| if abs { neg } else { minus != neg };
    Some(match c {
        Operand::Lit(x) => Operand::Lit(x & 0x7fff_ffff | u32::from(sign(x >> 31 != 0)) << 31),
        Operand::Const(code::ZERO) => if neg { Operand::Lit(0x8000_0000) } else { c },
        // 0.5, -0.5, 1, -1, 2, -2, 4, -4.
        Operand::Const(x) if (code::HALF..code::HALF + 8).contains(&x) => Operand::Const((x & !1) | u16::from(sign(x & 1 != 0))),
        _ => return None,
    })
}

/// `v_cmp_class` bits for what a square root returns as it is: ±0 and +∞.
const ZERO_OR_INF: u32 = 0x260;

impl Isel<'_> {
    // ---- emitting -----------------------------------------------------------------------

    /// A VALU result of `n` dwords, with source modifiers.
    pub(super) fn op_m(&mut self, name: &str, n: u8, uses: &[Opnd], mut m: Mods) -> Val {
        let r = self.vr(Class::V, n);
        let mut srcs = uses.to_vec();
        if m.neg_hi == 0 {
            // A constant takes its sign itself (an assembler cannot spell a negated literal).
            for (k, s) in srcs.iter_mut().enumerate() {
                let bit = 1u8 << k;
                if let Opnd::Phys(c) = *s
                    && (m.neg | m.abs) & bit != 0
                    && let Some(c) = signed_const(c, m.neg & bit != 0, m.abs & bit != 0)
                {
                    *s = Opnd::Phys(c);
                    m.neg &= !bit;
                    m.abs &= !bit;
                }
            }
        }
        self.f.emit(name, &[Self::dst(r, n)], &srcs).m = m;
        Self::whole(r, n)
    }

    pub(super) fn op2(&mut self, name: &str, uses: &[Opnd]) -> Val {
        self.op_m(name, 2, uses, Mods::default())
    }

    /// The lanes a `v_cmp` is true for.
    pub(super) fn lanes(&mut self, name: &str, uses: &[Opnd], m: Mods) -> Val {
        let r = self.mask_reg();
        let d = self.m(r);
        self.f.emit(name, &[d], uses).m = m;
        Val::Mask(r)
    }

    /// `x` in the lanes of `mask`, `y` in the others.
    pub(super) fn pick(&mut self, mask: Val, x: Val, y: Val, n: u8) -> Val {
        let r = self.vr(Class::V, n);
        for i in 0..n {
            let (xi, yi) = (Self::part(x, i), Self::part(y, i));
            let uses = [self.o(yi), self.o(xi), self.o(mask)];
            self.f.emit("v_cndmask_b32", &[Opnd::Virt { r, lo: i, n: 1 }], &uses);
        }
        Self::whole(r, n)
    }

    /// `x` as the source of a floating-point instruction on `t`.
    fn fs(&mut self, x: Val, t: Type) -> Opnd {
        match (x, t) {
            (Val::Imm(b), Type::F64) => {
                let b = b as u64;
                // A literal is the high half of an `f64`.
                let o = self.src_f64(b);
                if let Some(o) = o {
                    return o;
                }
                let s = self.in_sgprs(x, 2);
                self.o(s)
            }
            // The constant's bits are not those of a constant in a packed instruction.
            (Val::Imm(_), Type::F16) => {
                let v = self.in_vgprs(x, 1);
                self.o(v)
            }
            (_, Type::F64) => self.src_n(x, 2),
            _ => self.o(x),
        }
    }

    fn src_f64(&self, b: u64) -> Option<Opnd> {
        let x = f64::from_bits(b);
        if b == 0 {
            return Some(int(0));
        }
        if let o @ Operand::Const(c) = Operand::f32(x as f32)
            && f64::from(x as f32).to_bits() == b
            && c != code::INV_2PI
        {
            return Some(Opnd::Phys(o));
        }
        (b as u32 == 0).then_some(Opnd::Phys(Operand::Lit((b >> 32) as u32)))
    }

    /// An instruction on `f64`s: `uses` are values.
    fn d(&mut self, name: &str, uses: &[Val], neg: u8) -> Val {
        let mut ops = [Opnd::None; 3];
        for (o, &x) in ops.iter_mut().zip(uses) {
            *o = self.fs(x, Type::F64);
        }
        self.op_m(name, 2, &ops[..uses.len()], mods(neg, 0))
    }

    // ---- halves -------------------------------------------------------------------------

    /// The half `x` as an `f32`, exactly.
    pub(super) fn half_to_f32(&mut self, x: Val, t: Type) -> Val {
        if let Val::Imm(b) = x {
            let v = if t == Type::F16 { ir::types::f16_bits_to_f32(b as u16) } else { ir::types::bf16_bits_to_f32(b as u16) };
            return Val::Imm(v.to_bits().into());
        }
        if t == Type::F16 { self.valu("v_cvt_f32_f16", &[self.o(x)]) } else { self.valu("v_lshlrev_b32", &[int(16), self.o(x)]) }
    }

    /// The `f32` `x` rounded to nearest even as a half.
    pub(super) fn f32_to_half(&mut self, x: Val, t: Type) -> Val {
        if let Val::Imm(b) = x {
            // (Nor does `v_fma_mixlo_f16` take an `f32` literal, as LLVM has it.)
            let v = f32::from_bits(b as u32);
            return Val::Imm(if t == Type::F16 { ir::types::f32_to_f16_bits(v) } else { ir::types::f32_to_bf16_bits(v) }.into());
        }
        if t == Type::F16 {
            // x * 1 + -0, rounded to f16.
            let r = self.vr(Class::V, 1);
            self.f.emit("v_fma_mixlo_f16", &[Self::dst(r, 1)], &[self.o(x), f(1.0), int(0)]).m = mods(0b100, 0);
            return Self::whole(r, 1);
        }
        let u = self.in_vgprs(x, 1);
        let odd = self.valu("v_bfe_u32", &[self.o(u), int(16), int(1)]);
        let sum = self.valu("v_add3_u32", &[self.o(u), self.o(odd), lit(0x7fff)]);
        let r = self.valu("v_lshrrev_b32", &[int(16), self.o(sum)]);
        // A NaN's payload must not round up into infinity.
        let nan = self.lanes("v_cmp_u_f32", &[self.o(u), self.o(u)], Mods::default());
        let quiet = self.valu("v_lshrrev_b32", &[int(16), self.o(u)]);
        let quiet = self.valu("v_or_b32", &[int(64), self.o(quiet)]);
        self.pick(nan, quiet, r, 1)
    }

    /// The `f64` `x` as an `f32`, rounded to odd.
    fn f64_to_odd(&mut self, x: Val) -> Val {
        let x = self.in_vgprs(x, 2);
        let xo = self.o(x);
        let z = self.valu("v_cvt_f32_f64", &[xo]);
        let back = self.op2("v_cvt_f64_f32", &[self.o(z)]);
        let over = self.lanes("v_cmp_gt_f64", &[self.o(back), xo], mods(0, 3));
        let off = self.lanes("v_cmp_lg_f64", &[self.o(back), xo], Mods::default());
        let less = self.pick(over, Val::Imm(0xffff_ffff), Val::Imm(0), 1);
        let t = self.valu("v_add_nc_u32", &[self.o(z), self.o(less)]);
        let odd = self.pick(off, Val::Imm(1), Val::Imm(0), 1);
        self.valu("v_or_b32", &[self.o(t), self.o(odd)])
    }

    /// Float `x` of type `from` as a `to`.
    pub(super) fn fconvert(&mut self, x: Val, from: Type, to: Type) -> Val {
        match (from, to) {
            _ if from == to => x,
            (Type::F32, Type::F64) => self.op2("v_cvt_f64_f32", &[self.o(x)]),
            (Type::F64, Type::F32) => {
                let x = self.fs(x, Type::F64);
                self.valu("v_cvt_f32_f64", &[x])
            }
            (Type::F32, _) => self.f32_to_half(x, to),
            (Type::F64, _) => {
                let z = self.f64_to_odd(x);
                self.f32_to_half(z, to)
            }
            _ => {
                let w = self.half_to_f32(x, from);
                self.fconvert(w, Type::F32, to)
            }
        }
    }

    // ---- arithmetic ---------------------------------------------------------------------

    /// `x op y` in the packed `f16` instructions, on both halves of a dword.
    pub(super) fn packed_f16(&mut self, op: Opcode, x: Val, y: Val) -> Val {
        let uses = [self.fs(x, Type::F16), self.fs(y, Type::F16)];
        let name = match op {
            Opcode::FMul => "v_pk_mul_f16",
            Opcode::FMin => "v_pk_min_f16",
            Opcode::FMax => "v_pk_max_f16",
            _ => "v_pk_add_f16",
        };
        let neg = if op == Opcode::FSub { 2 } else { 0 };
        self.op_m(name, 1, &uses, Mods { neg, neg_hi: neg, ..Mods::default() })
    }

    /// `add`, `sub`, `mul`, `min`, `max` or `div` of floats.
    pub(super) fn fbin(&mut self, op: Opcode, t: Type, x: Val, y: Val) -> Val {
        use Opcode as O;
        match (op, t) {
            (O::FDiv, Type::F32) => return self.fdiv32(x, y),
            (O::FDiv, Type::F64) => return self.fdiv64(x, y),
            (O::FAdd | O::FSub | O::FMul | O::FMin | O::FMax, Type::F16) => return self.packed_f16(op, x, y),
            (_, Type::F16 | Type::Bf16) => {
                let (a, b) = (self.half_to_f32(x, t), self.half_to_f32(y, t));
                let r = self.fbin(op, Type::F32, a, b);
                return self.f32_to_half(r, t);
            }
            _ => {}
        }
        let base = match op {
            O::FAdd => "add",
            O::FSub => "sub",
            O::FMul => "mul",
            O::FMin => "min",
            _ => "max",
        };
        if t == Type::F32 {
            let (xo, yo) = self.commute(x, y, op != O::FSub);
            return self.valu(&format!("v_{base}_f32"), &[xo, yo]);
        }
        match op {
            O::FSub => self.d("v_add_f64", &[x, y], 2),
            _ => self.d(&format!("v_{base}_f64"), &[x, y], 0),
        }
    }

    /// `x * y + z` in `f64`, rounded to odd, for `x * y` exact in `f64`.
    fn exact_sum(&mut self, x: Val, y: Val, z: Val) -> Result<Val, AmdgpuError> {
        let d = Type::F64;
        let p = self.fbin(Opcode::FMul, d, x, y);
        let s = self.fbin(Opcode::FAdd, d, p, z);
        // What the sum lost (Knuth's two-sum).
        let t = self.fbin(Opcode::FSub, d, s, p);
        let u = self.fbin(Opcode::FSub, d, s, t);
        let a = self.fbin(Opcode::FSub, d, p, u);
        let b = self.fbin(Opcode::FSub, d, z, t);
        let e = self.fbin(Opcode::FAdd, d, a, b);
        // The odd neighbour toward it: down one first if it has the other sign.
        let down = self.valu("v_xor_b32", &[self.o(Self::part(e, 1)), self.o(Self::part(s, 1))]);
        let down = self.valu("v_ashrrev_i32", &[int(31), self.o(down)]);
        let down = self.pack(&[down, down]);
        let r = self.bin(Opcode::Add, Type::I64, s, down)?;
        let odd = self.valu("v_or_b32", &[int(1), self.o(Self::part(r, 0))]);
        let odd = self.pack(&[odd, Self::part(r, 1)]);
        let lost = self.lanes("v_cmp_lg_f64", &[int(0), self.o(e)], Mods::default());
        Ok(self.pick(lost, odd, s, 2))
    }

    pub(super) fn ffma(&mut self, t: Type, x: Val, y: Val, z: Val) -> Result<Val, AmdgpuError> {
        if t == Type::Bf16 {
            let [x, y, z] = [x, y, z].map(|x| self.fconvert(x, t, Type::F64));
            let r = self.exact_sum(x, y, z)?;
            return Ok(self.fconvert(r, Type::F64, t));
        }
        let uses = [self.fs(x, t), self.fs(y, t), self.fs(z, t)];
        Ok(match t {
            Type::F64 => self.op2("v_fma_f64", &uses),
            Type::F16 => self.valu("v_pk_fma_f16", &uses),
            _ => self.valu("v_fma_f32", &uses),
        })
    }

    /// Negates, or takes the absolute value of, a float: both only change the sign bit.
    pub(super) fn fsign(&mut self, op: Opcode, t: Type, x: Val) -> Result<Val, AmdgpuError> {
        let sign: u128 = match t {
            Type::F64 => 1 << 63,
            Type::F32 => 1 << 31,
            _ => 1 << 15,
        };
        let top = if t == Type::F64 { 1 } else { 0 };
        let (op, k) = if op == Opcode::Neg { (Opcode::Xor, sign) } else { (Opcode::And, sign - 1) };
        let h = self.bin(op, Type::I32, Self::part(x, top), Self::part(Val::Imm(k), top))?;
        Ok(if top == 1 { self.pack(&[Self::part(x, 0), h]) } else { h })
    }

    /// `x` with the sign of `y`.
    pub(super) fn copysign(&mut self, t: Type, x: Val, y: Val) -> Val {
        let top = if t == Type::F64 { 1 } else { 0 };
        let mask = if is_half(t) { 0x7fff } else { 0x7fff_ffff };
        let uses = [lit(mask), self.o(Self::part(x, top)), self.o(Self::part(y, top))];
        let h = self.valu("v_bfi_b32", &uses);
        if top == 1 { self.pack(&[Self::part(x, 0), h]) } else { h }
    }

    /// Rounds to an integer.
    pub(super) fn fround(&mut self, op: Opcode, t: Type, x: Val) -> Val {
        if is_half(t) {
            // (The result has no more bits than a half holds.)
            let w = self.half_to_f32(x, t);
            let r = self.fround(op, Type::F32, w);
            return self.f32_to_half(r, t);
        }
        let name = match op {
            Opcode::FFloor => "floor",
            Opcode::FCeil => "ceil",
            Opcode::FTrunc => "trunc",
            _ => "rndne",
        };
        let x = self.fs(x, t);
        if t == Type::F64 { self.op2(&format!("v_{name}_f64"), &[x]) } else { self.valu(&format!("v_{name}_f32"), &[x]) }
    }

    /// The lanes in which `x cc y`.
    pub(super) fn fcmp(&mut self, cc: FloatCC, t: Type, x: Val, y: Val) -> Val {
        if is_half(t) {
            let (a, b) = (self.half_to_f32(x, t), self.half_to_f32(y, t));
            return self.fcmp(cc, Type::F32, a, b);
        }
        let name = match cc {
            FloatCC::Eq => "eq",
            FloatCC::Ne => "neq",
            FloatCC::Lt => "lt",
            FloatCC::Le => "le",
            FloatCC::Gt => "gt",
            FloatCC::Ge => "ge",
            FloatCC::Ord => "o",
            FloatCC::Uno => "u",
        };
        // The VGPR second, where the 32-bit form wants it.
        let (x, y, name) = if self.is_v(x) && !self.is_v(y) { (y, x, mirror(name)) } else { (x, y, name) };
        let uses = [self.fs(x, t), self.fs(y, t)];
        let sfx = if t == Type::F64 { "f64" } else { "f32" };
        self.lanes(&format!("v_cmp_{name}_{sfx}"), &uses, Mods::default())
    }

    // ---- division and square root -------------------------------------------------------

    /// `v_div_scale`: the operand of `a / b` that `which` is, scaled so that nothing on the way
    /// to the quotient overflows or loses bits. The numerator's leaves in VCC which lanes
    /// `v_div_fmas` must scale back.
    fn div_scale(&mut self, sfx: &str, n: u8, which: Opnd, b: Opnd, a: Opnd, vcc: bool) -> Opnd {
        let r = self.vr(Class::V, n);
        let mask = if vcc { self.vcc() } else { Self::null() };
        self.f.emit(&format!("v_div_scale_{sfx}"), &[Self::dst(r, n), mask], &[which, b, a]);
        Self::dst(r, n)
    }

    /// Correctly rounded `x / y`: Newton's method on a scaled `1/y`, then on the quotient.
    fn fdiv32(&mut self, x: Val, y: Val) -> Val {
        if self.fast_math {
            let r = self.valu("v_rcp_f32", &[self.o(y)]);
            let (a, b) = self.commute(x, r, true);
            return self.valu("v_mul_f32", &[a, b]);
        }
        let (a, b) = (self.in_vgprs(x, 1), self.in_vgprs(y, 1));
        let (a, b) = (self.o(a), self.o(b));
        let d = self.div_scale("f32", 1, b, b, a, false);
        let r0 = self.valu("v_rcp_f32", &[d]);
        let e = self.op_m("v_fma_f32", 1, &[d, self.o(r0), f(1.0)], mods(1, 0));
        let r = self.valu("v_fma_f32", &[self.o(e), self.o(r0), self.o(r0)]);
        let n = self.div_scale("f32", 1, a, b, a, true);
        let q0 = self.valu("v_mul_f32", &[n, self.o(r)]);
        let t = self.op_m("v_fma_f32", 1, &[d, self.o(q0), n], mods(1, 0));
        let q = self.valu("v_fma_f32", &[self.o(t), self.o(r), self.o(q0)]);
        let t = self.op_m("v_fma_f32", 1, &[d, self.o(q), n], mods(1, 0));
        let q = self.valu("v_div_fmas_f32", &[self.o(t), self.o(r), self.o(q)]);
        self.valu("v_div_fixup_f32", &[self.o(q), b, a])
    }

    fn fdiv64(&mut self, x: Val, y: Val) -> Val {
        let (a, b) = (self.in_vgprs(x, 2), self.in_vgprs(y, 2));
        let (a, b) = (self.o(a), self.o(b));
        let d = self.div_scale("f64", 2, b, b, a, false);
        let mut r = self.op2("v_rcp_f64", &[d]);
        for _ in 0..2 {
            let e = self.op_m("v_fma_f64", 2, &[d, self.o(r), f(1.0)], mods(1, 0));
            r = self.op2("v_fma_f64", &[self.o(r), self.o(e), self.o(r)]);
        }
        let n = self.div_scale("f64", 2, a, b, a, true);
        let q = self.op2("v_mul_f64", &[n, self.o(r)]);
        // (LLVM goes without this step. Then a subnormal quotient that is exactly a tie can be
        // one off: `q` is not it yet, and its correction below is inexact.)
        let t = self.op_m("v_fma_f64", 2, &[d, self.o(q), n], mods(1, 0));
        let q = self.op2("v_fma_f64", &[self.o(t), self.o(r), self.o(q)]);
        let t = self.op_m("v_fma_f64", 2, &[d, self.o(q), n], mods(1, 0));
        let q = self.op2("v_div_fmas_f64", &[self.o(t), self.o(r), self.o(q)]);
        self.op2("v_div_fixup_f64", &[self.o(q), b, a])
    }

    /// Correctly rounded square root.
    pub(super) fn fsqrt(&mut self, t: Type, x: Val) -> Val {
        match t {
            Type::F32 if self.fast_math => self.valu("v_sqrt_f32", &[self.o(x)]),
            Type::F32 => self.sqrt32(x),
            Type::F64 => self.sqrt64(x),
            _ => {
                let w = self.half_to_f32(x, t);
                let r = self.fsqrt(Type::F32, w);
                self.f32_to_half(r, t)
            }
        }
    }

    /// The hardware's root is within 1 ulp: the sign of `x - s * s'`, for the neighbours `s'`
    /// of `s`, tells which of the three is nearest. Small arguments are scaled by 2^32, so
    /// that the residues are exact.
    fn sqrt32(&mut self, x: Val) -> Val {
        let x = self.in_vgprs(x, 1);
        let none = Mods::default();
        let small = self.lanes("v_cmp_gt_f32", &[lit(0x0f80_0000), self.o(x)], none);
        let up = self.valu("v_mul_f32", &[lit(0x4f80_0000), self.o(x)]);
        let x = self.pick(small, up, x, 1);
        let s = self.valu("v_sqrt_f32", &[self.o(x)]);
        let below = self.valu("v_add_nc_u32", &[int(-1), self.o(s)]);
        let above = self.valu("v_add_nc_u32", &[int(1), self.o(s)]);
        let e0 = self.op_m("v_fma_f32", 1, &[self.o(below), self.o(s), self.o(x)], mods(1, 0));
        let e1 = self.op_m("v_fma_f32", 1, &[self.o(above), self.o(s), self.o(x)], mods(1, 0));
        let m = self.lanes("v_cmp_ge_f32", &[int(0), self.o(e0)], none);
        let r = self.pick(m, below, s, 1);
        let m = self.lanes("v_cmp_lt_f32", &[int(0), self.o(e1)], none);
        let r = self.pick(m, above, r, 1);
        let down = self.valu("v_mul_f32", &[lit(0x3780_0000), self.o(r)]);
        let r = self.pick(small, down, r, 1);
        let m = self.lanes("v_cmp_class_f32", &[self.o(x), lit(ZERO_OR_INF)], none);
        self.pick(m, x, r, 1)
    }

    /// Goldschmidt's method from the hardware's `1/sqrt(x)`; arguments below 2^-767 are scaled
    /// by 2^256.
    fn sqrt64(&mut self, x: Val) -> Val {
        let x = self.in_vgprs(x, 2);
        let none = Mods::default();
        let small = self.lanes("v_cmp_gt_f64", &[Opnd::Phys(Operand::Lit(0x1000_0000)), self.o(x)], none);
        let up = self.pick(small, Val::Imm(256), Val::Imm(0), 1);
        let x = self.op2("v_ldexp_f64", &[self.o(x), self.o(up)]);
        let y = self.op2("v_rsq_f64", &[self.o(x)]);
        let g = self.op2("v_mul_f64", &[self.o(x), self.o(y)]);
        let h = self.op2("v_mul_f64", &[self.o(y), f(0.5)]);
        let r = self.op_m("v_fma_f64", 2, &[self.o(h), self.o(g), f(0.5)], mods(1, 0));
        let mut g = self.op2("v_fma_f64", &[self.o(g), self.o(r), self.o(g)]);
        let h = self.op2("v_fma_f64", &[self.o(h), self.o(r), self.o(h)]);
        for _ in 0..2 {
            let d = self.op_m("v_fma_f64", 2, &[self.o(g), self.o(g), self.o(x)], mods(1, 0));
            g = self.op2("v_fma_f64", &[self.o(d), self.o(h), self.o(g)]);
        }
        let down = self.pick(small, Val::Imm(-128i32 as u32 as u128), Val::Imm(0), 1);
        let g = self.op2("v_ldexp_f64", &[self.o(g), self.o(down)]);
        let m = self.lanes("v_cmp_class_f64", &[self.o(x), lit(ZERO_OR_INF)], none);
        self.pick(m, x, g, 2)
    }

    /// `.fast` math: the hardware's approximations. (Precise math was expanded before.)
    pub(super) fn fast(&mut self, op: MathOp, t: Type, x: Val, y: Option<Val>) -> Result<Val, AmdgpuError> {
        if is_half(t) {
            let x = self.half_to_f32(x, t);
            let y = y.map(|y| self.half_to_f32(y, t));
            let r = self.fast(op, Type::F32, x, y)?;
            return Ok(self.f32_to_half(r, t));
        }
        if t != Type::F32 {
            return Err(self.err(format!("{t:?}.{}.fast is not supported on amdgpu", op.as_str())));
        }
        Ok(match op {
            MathOp::Exp2 => self.valu("v_exp_f32", &[self.o(x)]),
            MathOp::Exp => {
                let t = self.valu("v_mul_f32", &[f(core::f32::consts::LOG2_E), self.o(x)]);
                self.valu("v_exp_f32", &[self.o(t)])
            }
            MathOp::Log2 => self.log2(x),
            MathOp::Log => {
                let l = self.log2(x);
                self.valu("v_mul_f32", &[f(core::f32::consts::LN_2), self.o(l)])
            }
            MathOp::Pow => {
                let l = self.log2(x);
                let (a, b) = self.commute(y.expect("pow takes two operands"), l, true);
                let t = self.valu("v_mul_f32", &[a, b]);
                self.valu("v_exp_f32", &[self.o(t)])
            }
            MathOp::Sin | MathOp::Cos => {
                let t = self.turns(x);
                self.valu(if op == MathOp::Sin { "v_sin_f32" } else { "v_cos_f32" }, &[self.o(t)])
            }
            MathOp::Tan => {
                let t = self.turns(x);
                let s = self.valu("v_sin_f32", &[self.o(t)]);
                let c = self.valu("v_cos_f32", &[self.o(t)]);
                let r = self.valu("v_rcp_f32", &[self.o(c)]);
                self.valu("v_mul_f32", &[self.o(s), self.o(r)])
            }
            MathOp::Rsqrt => self.valu("v_rsq_f32", &[self.o(x)]),
        })
    }

    /// `v_log_f32` takes a denormal for 0: those are scaled by 2^32 first.
    fn log2(&mut self, x: Val) -> Val {
        let x = self.in_vgprs(x, 1);
        let small = self.lanes("v_cmp_gt_f32", &[lit(0x0080_0000), self.o(x)], Mods::default());
        let up = self.valu("v_mul_f32", &[lit(0x4f80_0000), self.o(x)]);
        let x = self.pick(small, up, x, 1);
        let l = self.valu("v_log_f32", &[self.o(x)]);
        let by = self.pick(small, Val::Imm(32f32.to_bits().into()), Val::Imm(0), 1);
        self.valu("v_sub_f32", &[self.o(l), self.o(by)])
    }

    /// An angle in turns, 0 to 1: what `v_sin_f32` and `v_cos_f32` take.
    fn turns(&mut self, x: Val) -> Val {
        let t = self.valu("v_mul_f32", &[Opnd::Phys(Operand::Const(code::INV_2PI)), self.o(x)]);
        self.valu("v_fract_f32", &[self.o(t)])
    }

    // ---- integers and floats ------------------------------------------------------------

    /// Integer `x` of type `from` as a float.
    pub(super) fn int_to_float(&mut self, x: Val, from: Type, to: Type, signed: bool) -> Result<Val, AmdgpuError> {
        if from == Type::I128 {
            return Err(self.err(format!("converting I128 to {to:?} is not supported on amdgpu")));
        }
        let wide = from == Type::I64;
        if from == Type::I1 {
            let x = self.ext(x, from, Type::I32, signed)?;
            return self.int_to_float(x, Type::I32, to, signed);
        }
        let x = self.clean(x, from, signed);
        match to {
            Type::F64 if wide => {
                let hi = self.op2(if signed { "v_cvt_f64_i32" } else { "v_cvt_f64_u32" }, &[self.o(Self::part(x, 1))]);
                let hi = self.op2("v_ldexp_f64", &[self.o(hi), int(32)]);
                let lo = self.op2("v_cvt_f64_u32", &[self.o(Self::part(x, 0))]);
                Ok(self.op2("v_add_f64", &[self.o(hi), self.o(lo)]))
            }
            Type::F64 => Ok(self.op2(if signed { "v_cvt_f64_i32" } else { "v_cvt_f64_u32" }, &[self.o(x)])),
            Type::F32 if !wide => Ok(self.valu(if signed { "v_cvt_f32_i32" } else { "v_cvt_f32_u32" }, &[self.o(x)])),
            Type::F32 => self.big_to_f32(x, from, signed, false),
            _ => {
                let z = if matches!(from, Type::I8 | Type::I16) {
                    self.int_to_float(x, from, Type::F32, signed)? // exact
                } else {
                    self.big_to_f32(x, from, signed, true)?
                };
                Ok(self.f32_to_half(z, to))
            }
        }
    }

    /// An `i32` or `i64` as an `f32`, rounded to nearest even or to odd: the magnitude's first
    /// 32 bits from the highest one set down, the lowest standing for all that is left out.
    fn big_to_f32(&mut self, x: Val, from: Type, signed: bool, odd: bool) -> Result<Val, AmdgpuError> {
        use Opcode as O;
        let n = if from == Type::I64 { 2 } else { 1 };
        let x = self.in_vgprs(x, n);
        let top = self.o(Self::part(x, n - 1));
        let x = if signed {
            let s = self.valu("v_ashrrev_i32", &[int(31), top]);
            let s = if n == 2 { self.pack(&[s, s]) } else { s };
            let t = self.bin(O::Xor, from, x, s)?;
            self.bin(O::Sub, from, t, s)?
        } else {
            x
        };
        let hi = Self::part(x, n - 1);
        let lz = self.valu("v_clz_i32_u32", &[self.o(hi)]);
        let lz = self.valu("v_min_u32", &[int(32), self.o(lz)]);
        let mut m = if n == 2 {
            let t = self.op2("v_lshlrev_b64", &[self.o(lz), self.o(x)]);
            let rest = self.valu("v_min_u32", &[int(1), self.o(Self::part(t, 0))]);
            self.valu("v_or_b32", &[self.o(Self::part(t, 1)), self.o(rest)])
        } else {
            self.valu("v_lshlrev_b32", &[self.o(lz), self.o(x)])
        };
        let mut e = self.valu("v_sub_nc_u32", &[int(if n == 2 { 32 } else { 0 }), self.o(lz)]);
        if odd {
            if n == 2 {
                // An integer below 2^32 starts in the low half, perhaps far down in it.
                let lz = self.valu("v_clz_i32_u32", &[self.o(m)]);
                m = self.valu("v_lshlrev_b32", &[self.o(lz), self.o(m)]);
                e = self.valu("v_sub_nc_u32", &[self.o(e), self.o(lz)]);
            }
            // 24 bits, which `f32` holds exactly.
            let rest = self.valu("v_and_b32", &[lit(0xff), self.o(m)]);
            let rest = self.valu("v_add_nc_u32", &[lit(0xff), self.o(rest)]);
            let t = self.valu("v_or_b32", &[self.o(m), self.o(rest)]);
            m = self.valu("v_and_b32", &[lit(0xffff_ff00), self.o(t)]);
        }
        let r = self.valu("v_cvt_f32_u32", &[self.o(m)]);
        let r = self.valu("v_ldexp_f32", &[self.o(r), self.o(e)]);
        Ok(if signed { self.valu("v_bfi_b32", &[lit(0x7fff_ffff), self.o(r), top]) } else { r })
    }

    /// Float `x` rounded toward zero to an integer, saturating, NaN to 0.
    pub(super) fn float_to_int(&mut self, x: Val, from: Type, to: Type, signed: bool, sat: bool) -> Result<Val, AmdgpuError> {
        use Opcode as O;
        if is_half(from) {
            let w = self.half_to_f32(x, from);
            return self.float_to_int(w, Type::F32, to, signed, sat);
        }
        match to {
            Type::I8 | Type::I16 | Type::I32 => {
                let xs = self.fs(x, from);
                let (i, sfx) = (if signed { "i32" } else { "u32" }, if from == Type::F64 { "f64" } else { "f32" });
                let r = self.valu(&format!("v_cvt_{i}_{sfx}"), &[xs]);
                let bits = match to {
                    Type::I8 => 8,
                    Type::I16 => 16,
                    _ => return Ok(r),
                };
                if !sat {
                    return Ok(r);
                }
                let (lo, hi) = if signed { (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1) } else { (0, (1i64 << bits) - 1) };
                let k = |x: i64| Val::Imm(x as i128 as u128);
                let r = self.bin(if signed { O::MinS } else { O::MinU }, Type::I32, r, k(hi))?;
                if signed { self.bin(O::MaxS, Type::I32, r, k(lo)) } else { Ok(r) }
            }
            Type::I64 => {
                let x = self.fconvert(x, from, Type::F64);
                let x = self.in_vgprs(x, 2);
                let t = self.op2("v_trunc_f64", &[self.o(x)]);
                let t = if signed { t } else { self.op2("v_max_f64", &[self.o(t), int(0)]) };
                let h = self.op2("v_ldexp_f64", &[self.o(t), int(-32)]);
                let h = self.op2("v_floor_f64", &[self.o(h)]);
                // t - h * 2^32
                let l = self.op2("v_fma_f64", &[Opnd::Phys(Operand::Lit(0xc1f0_0000)), self.o(h), self.o(t)]);
                let lo = self.valu("v_cvt_u32_f64", &[self.o(l)]);
                let hi = self.valu(if signed { "v_cvt_i32_f64" } else { "v_cvt_u32_f64" }, &[self.o(h)]);
                // Out of range the high half saturates by itself.
                let max = if signed { 0x43e0_0000 } else { 0x43f0_0000 };
                let none = Mods::default();
                let over = self.lanes("v_cmp_le_f64", &[Opnd::Phys(Operand::Lit(max)), self.o(t)], none);
                let mut lo = self.pick(over, Val::Imm(0xffff_ffff), lo, 1);
                if signed {
                    let under = self.lanes("v_cmp_gt_f64", &[Opnd::Phys(Operand::Lit(0xc3e0_0000)), self.o(t)], none);
                    lo = self.pick(under, Val::Imm(0), lo, 1);
                }
                Ok(self.pack(&[lo, hi]))
            }
            _ => Err(self.err(format!("converting {from:?} to {to:?} is not supported on amdgpu"))),
        }
    }

}
