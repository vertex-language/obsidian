//! The simulator's floating point: what the GFX11 instructions compute, as its ISA document
//! says. The approximate ones (`v_rcp_*`, `v_rsq_*`, `v_sqrt_f32`, `v_exp_f32`, `v_log_f32`) are
//! deliberately wrong by as much as they may be, in a direction that depends on the argument,
//! so that code which refines them is tested against the worst and not the best.

use super::sim::SInst;

/// 24 bits that depend on every bit of `x`.
fn pick(x: u64) -> u64 {
    (x ^ x >> 29).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 33 & 0xff_ffff
}

/// An `f32` less than 1 ulp from `x`: the one above it or the one below.
fn within_one(x: f64, seed: u32) -> f32 {
    let near = x as f32;
    if !near.is_normal() || f64::from(near) == x {
        return near;
    }
    // The neighbour on the other side of `x`.
    let up = (x.abs() > f64::from(near).abs()) as u32;
    let far = f32::from_bits(near.to_bits() - 1 + 2 * up);
    if pick(seed.into()) & 1 == 0 || !far.is_normal() { near } else { far }
}

/// `1 / x`, less than 1 ulp off, but the nearest one for a divisor whose fraction is all ones.
/// There AMD's division sequence gives a wrong last bit unless the hardware rounds up; LLVM
/// uses that sequence for correctly rounded division, so the hardware must.
fn rcp(x: f32) -> f32 {
    let r = 1.0 / f64::from(x);
    if x.to_bits() & 0x7f_ffff == 0x7f_ffff { r as f32 } else { within_one(r, x.to_bits()) }
}

/// The same for `f64`, where the hardware gives some 24 bits.
fn rcp64(x: f64) -> f64 {
    let ones = (1u64 << 52) - 1;
    if x.to_bits() & ones == ones { 1.0 / x } else { roughly(1.0 / x, x.to_bits()) }
}

/// `x` moved by a relative error of up to 2^-24.
fn roughly(x: f64, seed: u64) -> f64 {
    if !x.is_normal() {
        return x;
    }
    let e = (pick(seed) as f64 / f64::from(1 << 23) - 1.0) * f64::from_bits(0x3e70_0000_0000_0000);
    x.mul_add(e, x)
}

pub fn pow2(e: i32) -> f64 {
    if e >= -1022 { f64::from_bits(((e.min(1023) + 1023) as u64) << 52) } else { f64::from_bits(1u64 << (e + 1074).max(0)) }
}

pub fn ldexp64(x: f64, e: i32) -> f64 {
    match e {
        // (Past these the result is 0 or infinity.)
        1024.. => x * pow2(1023) * pow2((e - 1023).min(1023)),
        -1074..=1023 => x * pow2(e),
        _ => x * pow2(-1074) * pow2(-1074),
    }
}

/// `a + b` rounded to odd.
fn add_odd(a: f64, b: f64) -> f64 {
    let s = a + b;
    if !s.is_finite() {
        return s;
    }
    let t = s - a;
    let err = (a - (s - t)) + (b - t);
    if err == 0.0 || s.to_bits() & 1 != 0 {
        return s;
    }
    // Toward the true sum, which is no multiple of the last bit.
    if (err > 0.0) == (s > 0.0) { f64::from_bits(s.to_bits() + 1) } else { f64::from_bits(s.to_bits() - 1) }
}

/// The nearest `f16` to `x`, ties to even.
pub fn to_f16(x: f64) -> u16 {
    let sign = if x.is_sign_negative() { 0x8000 } else { 0 };
    let a = x.abs();
    if x.is_nan() {
        return sign | 0x7e00;
    }
    if a >= 65520.0 {
        return sign | 0x7c00;
    }
    let e = ((a.to_bits() >> 52) as i32 - 1023).max(-14);
    let q = (a * pow2(10 - e)).round_ties_even() as u16;
    sign | if q < 1024 { q } else { (((e + 15) as u16) << 10) + (q - 1024) }
}

pub fn f16_val(h: u16) -> f64 {
    let (e, m) = (h >> 10 & 31, f64::from(h & 1023));
    let a = match e {
        0 => m * pow2(-24),
        31 if m == 0.0 => f64::INFINITY,
        31 => f64::NAN,
        _ => (m + 1024.0) * pow2(i32::from(e) - 25),
    };
    if h >> 15 != 0 { -a } else { a }
}

/// `a * b + c` on `f16`s, rounded once.
pub fn fma_f16(a: f64, b: f64, c: f64) -> u16 {
    to_f16(add_odd(a * b, c))
}

/// IEEE 754-2008 `minNum` / `maxNum`, with -0 below +0.
pub fn minmax(max: bool, a: f64, b: f64) -> f64 {
    match (a.is_nan(), b.is_nan()) {
        (true, _) => return b,
        (_, true) => return a,
        _ => {}
    }
    if a == 0.0 && b == 0.0 {
        return if (a.is_sign_negative() || b.is_sign_negative()) && !max || a.is_sign_negative() && b.is_sign_negative() { -0.0 } else { 0.0 };
    }
    if (a < b) != max { a } else { b }
}

fn exp32(x: f32) -> i32 {
    (x.to_bits() >> 23 & 0xff) as i32
}

fn exp64(x: f64) -> i32 {
    (x.to_bits() >> 52 & 0x7ff) as i32
}

/// `v_div_scale`: the scaled operand, and whether `v_div_fmas` must scale the quotient.
/// `inverse` tells whether `1 / den` is subnormal, `quotient` whether `num / den` is, or
/// nearly: the hardware goes by the exponents. (The limits are those of an RX 9070 XT.)
struct Scale {
    near_max: bool,
    den_subnormal: bool,
    inverse: bool,
    quotient: bool,
    num_tiny: bool,
}

impl Scale {
    /// The power by which to scale (in units of 64 for `f32` and 128 for `f64`), and VCC.
    fn decide(&self, is_den: bool, is_num: bool) -> (i32, bool) {
        if self.near_max {
            (i32::from(is_den), true)
        } else if self.den_subnormal {
            (1, false)
        } else if self.inverse && self.quotient {
            // The manual says to scale the divisor up here, which would overflow: 1 / it is
            // subnormal because it is near the top of the range. The hardware scales it down.
            (-i32::from(is_den), true)
        } else if self.inverse {
            (-1, false)
        } else if self.quotient {
            (i32::from(is_num), true)
        } else {
            (i32::from(self.num_tiny), false)
        }
    }
}

pub fn div_scale32(which: f32, den: f32, num: f32) -> (f32, bool) {
    if num == 0.0 || den == 0.0 {
        return (f32::NAN, false);
    }
    let sub = |x: f64| x != 0.0 && x.abs() < pow2(-126);
    let s = Scale {
        near_max: exp32(num) - exp32(den) >= 96,
        den_subnormal: exp32(den) == 0,
        inverse: sub(1.0 / f64::from(den)),
        quotient: exp32(num) - exp32(den) <= -96,
        num_tiny: exp32(num) <= 24,
    };
    let (k, vcc) = s.decide(which.to_bits() == den.to_bits(), which.to_bits() == num.to_bits());
    ((f64::from(which) * pow2(64 * k)) as f32, vcc)
}

pub fn div_scale64(which: f64, den: f64, num: f64) -> (f64, bool) {
    if num == 0.0 || den == 0.0 {
        return (f64::NAN, false);
    }
    let sub = |x: f64| x.abs() < pow2(-1022);
    let s = Scale {
        near_max: exp64(num) - exp64(den) >= 768,
        den_subnormal: exp64(den) == 0,
        inverse: sub(1.0 / den),
        quotient: exp64(num) - exp64(den) <= -768,
        num_tiny: exp64(num) <= 53,
    };
    let (k, vcc) = s.decide(which.to_bits() == den.to_bits(), which.to_bits() == num.to_bits());
    (ldexp64(which, 128 * k), vcc)
}

/// `v_div_fmas`: `a * b + c`, scaled back if `vcc`, all rounded once.
pub fn div_fmas32(a: f32, b: f32, c: f32, vcc: bool) -> f32 {
    if !vcc {
        return a.mul_add(b, c);
    }
    let x = add_odd(f64::from(a) * f64::from(b), f64::from(c));
    (x * pow2(if exp32(c) > 127 { 64 } else { -64 })) as f32
}

pub fn div_fmas64(a: f64, b: f64, c: f64, vcc: bool) -> f64 {
    if !vcc {
        return a.mul_add(b, c);
    }
    if exp64(c) > 1023 {
        return a.mul_add(b, c) * pow2(128);
    }
    let r = a.mul_add(b, c) * pow2(-128);
    if !r.is_finite() || r.abs() >= pow2(-1021) {
        return r;
    }
    // A subnormal result, rounded once: in units of the smallest one, `c` is exact, and
    // `a * b` only decides which way a value near the middle goes.
    let sign = c.signum();
    let x = c.abs() * pow2(946);
    let y = a * sign * pow2(473) * (b * pow2(473));
    let n = x.floor();
    let past = (x - n - 0.5) + y;
    let up = past > 0.0 || past == 0.0 && n % 2.0 == 1.0;
    sign * f64::from_bits(n as u64 + u64::from(up))
}

pub fn div_fixup(q: f64, den: f64, num: f64) -> f64 {
    let negative = den.is_sign_negative() != num.is_sign_negative();
    let a = if num.is_nan() {
        return num;
    } else if den.is_nan() {
        return den;
    } else if num == 0.0 && den == 0.0 || num.is_infinite() && den.is_infinite() {
        return f64::NAN;
    } else if den == 0.0 || num.is_infinite() {
        f64::INFINITY
    } else if den.is_infinite() || num == 0.0 {
        0.0
    } else if q.is_nan() {
        // (The document has overflow and underflow cases here, by exponent.)
        f64::INFINITY
    } else {
        q.abs()
    };
    if negative { -a } else { a }
}

/// `v_cmp_class`.
pub fn class(bits: u32, nan: bool, quiet: bool, neg: bool, zero: bool, inf: bool, subnormal: bool) -> bool {
    let k = if nan {
        u32::from(quiet)
    } else if inf {
        if neg { 2 } else { 9 }
    } else if zero {
        if neg { 5 } else { 6 }
    } else if subnormal {
        if neg { 4 } else { 7 }
    } else if neg {
        3
    } else {
        8
    };
    bits >> k & 1 != 0
}

/// A one-operand `f32` instruction.
pub fn unary32(op: &str, x: f32) -> Option<f32> {
    let d = f64::from(x);
    let seed = x.to_bits();
    Some(match op {
        "v_rcp_f32" | "v_rcp_iflag_f32" => rcp(x),
        "v_sqrt_f32" => within_one(d.sqrt(), seed),
        "v_rsq_f32" => within_one(1.0 / d.sqrt(), seed),
        "v_exp_f32" => within_one(d.exp2(), seed),
        "v_log_f32" => within_one(if x.is_subnormal() { f64::NEG_INFINITY } else { d.log2() }, seed),
        "v_sin_f32" => (d * core::f64::consts::TAU).sin() as f32,
        "v_cos_f32" => (d * core::f64::consts::TAU).cos() as f32,
        "v_fract_f32" => (x - x.floor()).min(f32::from_bits(0x3f7f_ffff)),
        "v_floor_f32" => x.floor(),
        "v_ceil_f32" => x.ceil(),
        "v_trunc_f32" => x.trunc(),
        "v_rndne_f32" => x.round_ties_even(),
        _ => return None,
    })
}

pub fn unary64(op: &str, x: f64) -> Option<f64> {
    Some(match op {
        "v_rcp_f64" => rcp64(x),
        "v_rsq_f64" => roughly(1.0 / x.sqrt(), x.to_bits()),
        "v_floor_f64" => x.floor(),
        "v_ceil_f64" => x.ceil(),
        "v_trunc_f64" => x.trunc(),
        "v_rndne_f64" => x.round_ties_even(),
        _ => return None,
    })
}

/// A packed instruction on one dword of each source.
pub fn packed(i: &SInst, s: [u32; 3]) -> Option<u32> {
    let bit = |m: &[u8], k: usize, or: u8| m.get(k).copied().unwrap_or(or) != 0;
    let mut r = 0;
    for h in 0..2 {
        let half = |k: usize| -> u16 {
            let hi = if h == 0 { bit(&i.op_sel, k, 0) } else { bit(&i.op_sel_hi, k, 1) };
            (s[k] >> if hi { 16 } else { 0 }) as u16
        };
        let f = |k: usize| {
            let x = f16_val(half(k));
            if bit(if h == 0 { &i.neg_lo } else { &i.neg_hi }, k, 0) { -x } else { x }
        };
        let x = match i.op.as_str() {
            "v_pk_add_f16" => to_f16(f(0) + f(1)),
            "v_pk_mul_f16" => to_f16(f(0) * f(1)),
            "v_pk_fma_f16" => fma_f16(f(0), f(1), f(2)),
            "v_pk_min_f16" => to_f16(minmax(false, f(0), f(1))),
            "v_pk_max_f16" => to_f16(minmax(true, f(0), f(1))),
            "v_pk_add_u16" => half(0).wrapping_add(half(1)),
            "v_pk_sub_u16" => half(0).wrapping_sub(half(1)),
            "v_pk_mul_lo_u16" => half(0).wrapping_mul(half(1)),
            _ => return None,
        };
        r |= u32::from(x) << (16 * h);
    }
    Some(r)
}

/// `v_fma_mixlo_f16`: each source an `f32`, or a half if `op_sel_hi` says so.
pub fn mixlo(i: &SInst, s: [u32; 3]) -> u16 {
    let v: [f64; 3] = core::array::from_fn(|k| {
        if i.op_sel_hi.get(k) == Some(&1) {
            f16_val((s[k] >> if i.op_sel.get(k) == Some(&1) { 16 } else { 0 }) as u16)
        } else {
            f64::from(f32::from_bits(s[k]))
        }
    });
    to_f16(add_odd(v[0] * v[1], v[2]))
}

/// `v_perm_b32`.
pub fn perm(hi: u32, lo: u32, sel: u32) -> u32 {
    let bytes = u64::from(hi) << 32 | u64::from(lo);
    (0..4).fold(0, |r, k| {
        let b = match sel >> (8 * k) & 0xff {
            s @ 0..=7 => (bytes >> (8 * s)) as u32 & 0xff,
            s @ 8..=11 => if bytes >> (16 * (s - 8) + 15) & 1 != 0 { 0xff } else { 0 },
            12 => 0,
            _ => 0xff,
        };
        r | b << (8 * k)
    })
}
