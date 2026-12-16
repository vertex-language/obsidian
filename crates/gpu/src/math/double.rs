//! `f64` math.
//!
//! - `sin`, `cos`, `tan`: musl's kernels (`k_sin.c`, `k_cos.c`, `k_tan.c`) and its medium
//!   `__rem_pio2` (three-step Cody–Waite) below 2^20·π/2; above, a Payne–Hanek reduction:
//!   the significand times a 192-bit window of 2/π taken from a 1216-bit table.
//! - `exp`: fdlibm's `e_exp.c`, on a double-double argument, scaled by 2^k in two steps so
//!   subnormal results round once.
//! - `log`, `log2`, and `pow`'s logarithm: ln of the reduced significand as a double-double,
//!   2·atanh(s) with `s` and s³ in double-double and the rest of the series in `f64`;
//!   `pow` is exp(y·ln|x|) with the product kept in double-double, then C99's special cases.
//! - `rsqrt`: 1 / sqrt(x), both correctly rounded.
//!
//! Checked on an NVIDIA GPU against glibc: within 1 ulp (`pow` 2).

use alloc::vec::Vec;

use obsidian_ir::{FloatCC, IntCC, MathOp, Opcode, Type, Value};

use super::{B, INVLN2, LN2HI, LN2LO, TWO_M64};

/// 2/π's first 1216 fraction bits.
pub const TWO_OVER_PI64: [u64; 19] = [
    0xA2F9836E4E441529, 0xFC2757D1F534DDC0, 0xDB6295993C439041, 0xFE5163ABDEBBC561, 0xB7246E3A424DD2E0,
    0x06492EEA09D1921C, 0xFE1DEB1CB129A73E, 0xE88235F52EBB4484, 0xE99C7026B45F7E41, 0x3991D639835339F4,
    0x9C845F8BBDF9283B, 0x1FF897FFDE05980F, 0xEF2F118B5A0A6D1F, 0x6D367ECF27CB09B7, 0x4F463F669E5FEA2D,
    0x7527BAC7EBE5F17B, 0x3D0739F78A5292EA, 0x6BFB5FB11F8D5D08, 0x56033046FC7B6BAB,
];
/// The constant holding a zero word, then [`TWO_OVER_PI64`], in an expanded module.
pub const TWO_OVER_PI64_SYM: &str = "__obs_two_over_pi64";

// Double-double constants: hi + lo.
const PIO2_H: f64 = core::f64::consts::FRAC_PI_2;
const PIO2_L: f64 = 6.123233995736766e-17;
const TWO_THIRDS_H: f64 = 0.6666666666666666;
const TWO_THIRDS_L: f64 = 3.700743415417188e-17;
const LOG2E_H: f64 = core::f64::consts::LOG2_E;
const LOG2E_L: f64 = 2.0355273740931033e-17;
const LN2_H: f64 = core::f64::consts::LN_2;
const LN2_L: f64 = 2.3190468138462996e-17;

// rem_pio2.c
const INV_PIO2: f64 = core::f64::consts::FRAC_2_PI;
const PIO2_1: f64 = 1.57079632673412561417e+00;
const PIO2_1T: f64 = 6.07710050650619224932e-11;
const PIO2_2: f64 = 6.07710050630396597660e-11;
const PIO2_2T: f64 = 2.02226624879595063154e-21;
const PIO2_3: f64 = 2.02226624871116645580e-21;
const PIO2_3T: f64 = 8.47842766036889956997e-32;
// k_sin.c
const S1: f64 = -1.66666666666666324348e-01;
const S2: f64 = 8.33333333332248946124e-03;
const S3: f64 = -1.98412698298579493134e-04;
const S4: f64 = 2.75573137070700676789e-06;
const S5: f64 = -2.50507602534068634195e-08;
const S6: f64 = 1.58969099521155010221e-10;
// k_cos.c
const C1: f64 = 4.16666666666666019037e-02;
const C2: f64 = -1.38888888888741095749e-03;
const C3: f64 = 2.48015872894767294178e-05;
const C4: f64 = -2.75573143513906633035e-07;
const C5: f64 = 2.08757232129817482790e-09;
const C6: f64 = -1.13596475577881948265e-11;
// k_tan.c
const T: [f64; 13] = [
    3.33333333333334091986e-01,
    1.33333333333201242699e-01,
    5.39682539762260521377e-02,
    2.18694882948595424599e-02,
    8.86323982359930005737e-03,
    3.59207910759131235356e-03,
    1.45620945432529025516e-03,
    5.88041240820264096874e-04,
    2.46463134818469906812e-04,
    7.81794442939557092300e-05,
    7.14072491382608190305e-05,
    -1.85586374855275456654e-05,
    2.59073051863633712884e-05,
];
const PIO4: f64 = core::f64::consts::FRAC_PI_4;
const PIO4_LO: f64 = 3.06161699786838301793e-17;

impl B {
    /// `(s, e)` with `s + e == a + b` exactly.
    fn two_sum(&mut self, a: Value, b: Value) -> (Value, Value) {
        let s = self.add(a, b);
        let bb = self.sub(s, a);
        let aa = self.sub(s, bb);
        let db = self.sub(b, bb);
        let da = self.sub(a, aa);
        let e = self.add(da, db);
        (s, e)
    }

    /// [`Self::two_sum`] for `|a| >= |b|`.
    fn fast_two_sum(&mut self, a: Value, b: Value) -> (Value, Value) {
        let s = self.add(a, b);
        let t = self.sub(s, a);
        let e = self.sub(b, t);
        (s, e)
    }

    /// The biased exponent of an `f64`, as `i32`.
    fn exp_field(&mut self, x: Value) -> Value {
        let h = self.high(x);
        let e = self.ik(Opcode::ShrU, h, 20);
        self.ik(Opcode::And, e, 2047)
    }

    /// The high word of an `f64`'s bits.
    fn high(&mut self, x: Value) -> Value {
        let b = self.f.bitcast(Type::I64, x);
        let h = self.ik(Opcode::ShrU, b, 32);
        self.f.trunc(Type::I32, h)
    }

    /// The same without the sign.
    fn abs_hi(&mut self, x: Value) -> Value {
        let h = self.high(x);
        self.ik(Opcode::And, h, 0x7fff_ffff)
    }

    /// Whether the sign bit of `x` is set.
    fn sign(&mut self, x: Value) -> Value {
        let h = self.high(x);
        self.icmp(IntCC::Slt, h, 0)
    }

    /// `c ? -x : x`.
    fn neg_if(&mut self, c: Value, x: Value) -> Value {
        let n = self.neg(x);
        self.sel(c, n, x)
    }

    /// e^(hi + lo), `lo` far smaller than `hi`; NaN is the caller's.
    fn exp_dd(&mut self, ah: Value, al: Value) -> Value {
        let (lo, hi, zero) = (self.d(-760.0), self.d(720.0), self.d(0.0));
        let c = self.f.fmax(Type::F64, ah, lo);
        let c = self.f.fmin(Type::F64, c, hi);
        // Clamped (or NaN): the low part means nothing.
        let same = self.fcmp(FloatCC::Eq, c, ah);
        let al = self.sel(same, al, zero);
        let t = self.mulk(c, INVLN2);
        let (kf, k) = self.nearest(t);
        let khi = self.mulk(kf, LN2HI);
        let hi = self.sub(c, khi);
        let klo = self.mulk(kf, LN2LO);
        let lo = self.sub(klo, al);
        let y = self.exp_tail(hi, lo);
        // 2^k in two steps: the first is exact, the second rounds once.
        let k1 = self.ik(Opcode::ShrS, k, 1);
        let k2 = self.f.sub(Type::I32, k, k1);
        let s1 = self.pow2(k1);
        let s2 = self.pow2(k2);
        let y = self.mul(y, s1);
        self.mul(y, s2)
    }

    /// ln x as a double-double, for a positive finite x (others give garbage).
    fn log_dd(&mut self, x: Value) -> (Value, Value) {
        // Subnormals: scale by 2^54.
        let min = self.d(f64::MIN_POSITIVE);
        let sub = self.fcmp(FloatCC::Lt, x, min);
        let xs = self.mulk(x, 18014398509481984.0);
        let x1 = self.sel(sub, xs, x);
        let (m54, zero) = (self.i(-54), self.i(0));
        let k = self.sel(sub, m54, zero);
        // musl's log.c: x = 2^k·m with m in [√2/2, √2).
        let bits = self.f.bitcast(Type::I64, x1);
        let hx = self.high(x1);
        let hx = self.ik(Opcode::Add, hx, 0x3ff0_0000 - 0x3fe6_a09e);
        let ke = self.ik(Opcode::ShrU, hx, 20);
        let ke = self.ik(Opcode::Sub, ke, 1023);
        let k = self.f.add(Type::I32, k, ke);
        let hx = self.ik(Opcode::And, hx, 0xfffff);
        let hx = self.ik(Opcode::Add, hx, 0x3fe6_a09e);
        let m = self.with_high(bits, hx);
        let f = self.subk(m, 1.0);
        // s = f / (2 + f), as a double-double.
        let dh = self.addk(f, 2.0);
        let dt = self.subk(dh, 2.0);
        let dl = self.sub(f, dt);
        let sh = self.div(f, dh);
        let nsh = self.neg(sh);
        let rem = self.fma(nsh, dh, f);
        let rem = self.fma(nsh, dl, rem);
        let sl = self.div(rem, dh);
        // z = s², s³ and (2/3)s³ as double-doubles.
        let zh = self.mul(sh, sh);
        let nzh = self.neg(zh);
        let zl = self.fma(sh, sh, nzh);
        let two_sh = self.add(sh, sh);
        let zl = self.fma(two_sh, sl, zl);
        let ph = self.mul(sh, zh);
        let nph = self.neg(ph);
        let pl = self.fma(sh, zh, nph);
        let pl = self.fma(sh, zl, pl);
        let pl = self.fma(sl, zh, pl);
        let (tt, ttl) = (self.d(TWO_THIRDS_H), self.d(TWO_THIRDS_L));
        let mh = self.mul(ph, tt);
        let nmh = self.neg(mh);
        let ml = self.fma(ph, tt, nmh);
        let ml = self.fma(ph, ttl, ml);
        let ml = self.fma(pl, tt, ml);
        // The rest of 2·atanh(s): s⁵·(2/5 + 2/7·s² + ... + 2/27·s²²).
        let q: Vec<f64> = (2..=13).map(|i| 2.0 / f64::from(2 * i + 1)).collect();
        let qv = self.horner(zh, &q);
        let z2 = self.mul(zh, zh);
        let t1 = self.mul(sh, z2);
        let tail = self.mul(t1, qv);
        // k·ln2 + 2s + (2/3)s³ + tail.
        let kf = self.f.float_from_int_s(Type::F64, k);
        let a = self.mulk(kf, LN2HI);
        let (h1, e1) = self.two_sum(a, two_sh);
        let (h2, e2) = self.two_sum(h1, mh);
        let two_sl = self.add(sl, sl);
        let lo = self.add(ml, two_sl);
        let kl = self.mulk(kf, LN2LO);
        let lo = self.add(lo, kl);
        let lo = self.add(lo, tail);
        let lo = self.add(lo, e2);
        let lo = self.add(lo, e1);
        self.fast_two_sum(h2, lo)
    }

    /// `log`'s special cases over `r`.
    fn log_special(&mut self, x: Value, r: Value) -> Value {
        let (inf, ninf, nan, zero) = (self.d(f64::INFINITY), self.d(f64::NEG_INFINITY), self.d(f64::NAN), self.d(0.0));
        let c = self.fcmp(FloatCC::Eq, x, inf);
        let r = self.sel(c, x, r);
        let c = self.fcmp(FloatCC::Eq, x, zero);
        let r = self.sel(c, ninf, r);
        let c = self.fcmp(FloatCC::Lt, x, zero);
        let r = self.sel(c, nan, r);
        let c = self.is_nan(x);
        self.sel(c, x, r)
    }

    /// `(n, y0, y1)`: x = n·π/2 + y0 + y1, |y0 + y1| <= π/4. Continues in a new block.
    fn rem_pio2_64(&mut self, x: Value) -> (Value, Value, Value) {
        let ix = self.abs_hi(x);
        let medium = self.f.new_block("medium", &[]);
        let large = self.f.new_block("large", &[]);
        let done = self.f.new_block("reduced", &[Type::I32, Type::F64, Type::F64]);
        let big = self.icmp(IntCC::Uge, ix, 0x4139_21fb);
        self.f.br_if(big, large, &[], medium, &[]);

        // musl's medium case, every round computed, the needed one kept.
        self.f.switch_to_block(medium);
        let t = self.mulk(x, INV_PIO2);
        let (fnr, n) = self.nearest(t);
        let a = self.mulk(fnr, PIO2_1);
        let r1 = self.sub(x, a);
        let w1 = self.mulk(fnr, PIO2_1T);
        let y01 = self.sub(r1, w1);
        let ex = self.ik(Opcode::ShrU, ix, 20);
        let c2 = self.far(ex, y01, 16);
        let (r2, w2, y02) = self.round(fnr, r1, PIO2_2, PIO2_2T);
        let c3 = self.far(ex, y02, 49);
        let c3 = self.and(c2, c3);
        let (r3, w3, y03) = self.round(fnr, r2, PIO2_3, PIO2_3T);
        let rr = self.sel(c3, r3, r2);
        let rr = self.sel(c2, rr, r1);
        let ww = self.sel(c3, w3, w2);
        let ww = self.sel(c2, ww, w1);
        let yy = self.sel(c3, y03, y02);
        let y0 = self.sel(c2, yy, y01);
        let u = self.sub(rr, y0);
        let y1 = self.sub(u, ww);
        self.f.br(done, &[n, y0, y1]);

        self.f.switch_to_block(large);
        let (n, y0, y1) = self.payne_hanek(x);
        self.f.br(done, &[n, y0, y1]);
        let [n, y0, y1] = self.f.switch_to(done);
        (n, y0, y1)
    }

    /// Whether subtracting cancelled more than `lim` bits: `y`'s exponent that far below `ex`.
    fn far(&mut self, ex: Value, y: Value, lim: i32) -> Value {
        let ey = self.exp_field(y);
        let diff = self.f.sub(Type::I32, ex, ey);
        self.icmp(IntCC::Sgt, diff, lim)
    }

    /// The next round of the medium reduction, with the next bits of π/2.
    fn round(&mut self, fnr: Value, r: Value, pa: f64, pt: f64) -> (Value, Value, Value) {
        let w = self.mulk(fnr, pa);
        let r2 = self.sub(r, w);
        let u = self.sub(r, r2);
        let u = self.sub(u, w);
        let wt = self.mulk(fnr, pt);
        let w2 = self.sub(wt, u);
        let y = self.sub(r2, w2);
        (r2, w2, y)
    }

    /// The large-argument reduction: `(n, y0, y1)`. x·2/π mod 4 is the significand M times 192
    /// bits of 2/π starting where the bits above make multiples of 4: bits 190 and 191 of the
    /// product are the quadrant, the 128 below the fraction.
    fn payne_hanek(&mut self, x: Value) -> (Value, Value, Value) {
        let e = self.exp_field(x);
        let bits = self.f.bitcast(Type::I64, x);
        let (frac, one) = (self.l((1 << 52) - 1), self.l(1 << 52));
        let mm = self.f.and(Type::I64, bits, frac);
        let mm = self.f.or(Type::I64, mm, one);
        // The window starts at table bit E + 62, E = e - 1075: table bit j is 2/π's bit j - 63
        // (the first word is 0), so the bits left out weigh M·2^2 or more, and P·2^-190 is
        // x·2/π mod 4.
        let st = self.ik(Opcode::Sub, e, 1013);
        let wi = self.ik(Opcode::ShrU, st, 6);
        // (Infinity and NaN, whose result is replaced, stay in the table too: 1034 / 64 = 16.)
        let pt = self.table_at(wi, 8);
        let w: [Value; 4] = core::array::from_fn(|i| self.load(Type::I64, pt, 8 * i as i16));
        let st = self.f.ext_u(Type::I64, st);
        let [t2, t1, t0]: [Value; 3] = core::array::from_fn(|k| self.f.fshl(Type::I64, w[k], w[k + 1], st));
        // P = M·T mod 2^192.
        let (p0, h0) = self.f.mul_wide_u(Type::I64, mm, t0);
        let (l1, h1) = self.f.mul_wide_u(Type::I64, mm, t1);
        let l2 = self.f.mul(Type::I64, mm, t2);
        let (p1, c) = self.f.add_ovf_u(Type::I64, h0, l1);
        let c = self.f.ext_u(Type::I64, c);
        let p2 = self.f.add(Type::I64, h1, l2);
        let p2 = self.f.add(Type::I64, p2, c);
        let q = self.ik(Opcode::ShrU, p2, 62);
        let two = self.l(2);
        let fh = self.f.fshl(Type::I64, p2, p1, two);
        let fl = self.f.fshl(Type::I64, p1, p0, two);
        // A fraction of a half or more rounds up to the next quadrant, as its signed value.
        let up = self.ik(Opcode::ShrU, fh, 63);
        let q = self.f.add(Type::I64, q, up);
        let n = self.f.trunc(Type::I32, q);
        let n = self.ik(Opcode::And, n, 3);
        let neg = self.icmp(IntCC::Slt, fh, 0);
        let (nh, nl) = (self.f.not(Type::I64, fh), self.f.not(Type::I64, fl));
        let one = self.l(1);
        let (nl, c) = self.f.add_ovf_u(Type::I64, nl, one);
        let c = self.f.ext_u(Type::I64, c);
        let nh = self.f.add(Type::I64, nh, c);
        let fh = self.sel(neg, nh, fh);
        let fl = self.sel(neg, nl, fl);
        // Normalize the 128 bits: shift by whole words first, then by the rest.
        let hz = self.icmp(IntCC::Eq, fh, 0);
        let zero = self.l(0);
        let hh = self.sel(hz, fl, fh);
        let ll = self.sel(hz, zero, fl);
        let sh = self.f.clz(Type::I64, hh);
        let base = self.sel(hz, two, zero);
        let words = self.ik(Opcode::Shl, base, 5);
        let lz = self.f.add(Type::I64, words, sh);
        let hh = self.f.fshl(Type::I64, hh, ll, sh);
        let ll = self.f.shl(Type::I64, ll, sh);
        // (a + b·2^-64)·2^(-53-lz), times π/2 in double-double.
        let a53 = self.ik(Opcode::ShrU, hh, 11);
        let af = self.f.float_from_int_u(Type::F64, a53);
        let bw = self.ik(Opcode::Shl, hh, 53);
        let lb = self.ik(Opcode::ShrU, ll, 11);
        let bw = self.f.or(Type::I64, bw, lb);
        let bf = self.f.float_from_int_u(Type::F64, bw);
        let bf = self.mulk(bf, TWO_M64);
        let (ph, pl) = (self.d(PIO2_H), self.d(PIO2_L));
        let yh = self.mul(af, ph);
        let nyh = self.neg(yh);
        let yl = self.fma(af, ph, nyh);
        let yl = self.fma(af, pl, yl);
        let yl = self.fma(bf, ph, yl);
        let lz = self.f.trunc(Type::I32, lz);
        let m53 = self.i(-53);
        let se = self.f.sub(Type::I32, m53, lz);
        let scale = self.pow2(se);
        let yh = self.mul(yh, scale);
        let yl = self.mul(yl, scale);
        let (a0, a1) = self.fast_two_sum(yh, yl);
        // The fraction's sign, then x's.
        let xneg = self.sign(x);
        let flip = self.f.xor(Type::I1, neg, xneg);
        let y0 = self.neg_if(flip, a0);
        let y1 = self.neg_if(flip, a1);
        let zero = self.i(0);
        let nn = self.f.sub(Type::I32, zero, n);
        let n = self.sel(xneg, nn, n);
        (n, y0, y1)
    }

    fn k_sin(&mut self, x: Value, y: Value) -> Value {
        let z = self.mul(x, x);
        let w = self.mul(z, z);
        let a = self.horner(z, &[S2, S3, S4]);
        let zw = self.mul(z, w);
        let b = self.horner(z, &[S5, S6]);
        let b = self.mul(zw, b);
        let r = self.add(a, b);
        let v = self.mul(z, x);
        let hy = self.mulk(y, 0.5);
        let vr = self.mul(v, r);
        let t = self.sub(hy, vr);
        let t = self.mul(z, t);
        let t = self.sub(t, y);
        let vs = self.mulk(v, S1);
        let t = self.sub(t, vs);
        self.sub(x, t)
    }

    fn k_cos(&mut self, x: Value, y: Value) -> Value {
        let z = self.mul(x, x);
        let w = self.mul(z, z);
        let a = self.horner(z, &[C1, C2, C3]);
        let a = self.mul(z, a);
        let b = self.horner(z, &[C4, C5, C6]);
        let ww = self.mul(w, w);
        let b = self.mul(ww, b);
        let r = self.add(a, b);
        let hz = self.mulk(z, 0.5);
        let w = self.ksub(1.0, hz);
        let u = self.ksub(1.0, w);
        let u = self.sub(u, hz);
        let zr = self.mul(z, r);
        let xy = self.mul(x, y);
        let v = self.sub(zr, xy);
        let u = self.add(u, v);
        self.add(w, u)
    }

    /// The high word of `x`, its low word zeroed.
    fn head(&mut self, x: Value) -> Value {
        let b = self.f.bitcast(Type::I64, x);
        let b = self.ik(Opcode::ShrU, b, 32);
        let b = self.ik(Opcode::Shl, b, 32);
        self.f.bitcast(Type::F64, b)
    }

    /// tan(x + y), or -1/tan(x + y) when `odd`.
    fn k_tan(&mut self, x: Value, y: Value, odd: Value) -> Value {
        let hx = self.abs_hi(x);
        let big = self.icmp(IntCC::Uge, hx, 0x3FE5_9428);
        let sign = self.sign(x);
        let xa = self.neg_if(sign, x);
        let ya = self.neg_if(sign, y);
        let u = self.ksub(PIO4, xa);
        let v = self.ksub(PIO4_LO, ya);
        let xb = self.add(u, v);
        let zero = self.d(0.0);
        let x = self.sel(big, xb, x);
        let y = self.sel(big, zero, y);
        let z = self.mul(x, x);
        let w = self.mul(z, z);
        let r = self.horner(w, &[T[1], T[3], T[5], T[7], T[9], T[11]]);
        let v = self.horner(w, &[T[2], T[4], T[6], T[8], T[10], T[12]]);
        let v = self.mul(z, v);
        let s = self.mul(z, x);
        let rv = self.add(r, v);
        let t = self.mul(s, rv);
        let t = self.add(t, y);
        let t = self.mul(z, t);
        let t = self.add(y, t);
        let st0 = self.mulk(s, T[0]);
        let r = self.add(t, st0);
        let w = self.add(x, r);
        // |x| >= 0.6744: tan(π/4 - x) form.
        let (one, minus) = (self.d(1.0), self.d(-1.0));
        let sv = self.sel(odd, minus, one);
        let ww = self.mul(w, w);
        let wps = self.add(w, sv);
        let q = self.div(ww, wps);
        let q = self.sub(r, q);
        let q = self.add(x, q);
        let q = self.mulk(q, 2.0);
        let vb = self.sub(sv, q);
        let vb = self.neg_if(sign, vb);
        // -1/(x + r), accurately.
        let w0 = self.head(w);
        let u = self.sub(w0, x);
        let v2 = self.sub(r, u);
        let a = self.div(minus, w);
        let a0 = self.head(a);
        let t = self.mul(a0, w0);
        let t = self.add(one, t);
        let t2 = self.mul(a0, v2);
        let t = self.add(t, t2);
        let t = self.mul(a, t);
        let res_odd = self.add(a0, t);
        let small = self.sel(odd, res_odd, w);
        self.sel(big, vb, small)
    }

    fn trig64(&mut self, op: MathOp, x: Value) -> Value {
        let (n, y0, y1) = self.rem_pio2_64(x);
        let r = if op == MathOp::Tan {
            let odd = self.f.trunc(Type::I1, n);
            self.k_tan(y0, y1, odd)
        } else {
            let s = self.k_sin(y0, y1);
            let c = self.k_cos(y0, y1);
            // sin: s, c, -s, -c; cos: c, -s, -c, s.
            let q = if op == MathOp::Cos { self.ik(Opcode::Add, n, 1) } else { n };
            let odd = self.f.trunc(Type::I1, q);
            let b1 = self.ik(Opcode::And, q, 2);
            let lower = self.icmp(IntCC::Ne, b1, 0);
            let v = self.sel(odd, c, s);
            self.neg_if(lower, v)
        };
        // |x| < 2^-26: x (sin, tan) or 1 (cos); inf and NaN: NaN.
        let ix = self.abs_hi(x);
        let tiny = self.icmp(IntCC::Ult, ix, 0x3e50_0000);
        let small = if op == MathOp::Cos { self.d(1.0) } else { x };
        let r = self.sel(tiny, small, r);
        let bad = self.icmp(IntCC::Uge, ix, 0x7ff0_0000);
        let nan = self.sub(x, x);
        self.sel(bad, nan, r)
    }

    fn pow64(&mut self, x: Value, y: Value) -> Value {
        let ax = self.f.abs(Type::F64, x);
        let (lh, ll) = self.log_dd(ax);
        let ph = self.mul(y, lh);
        let nph = self.neg(ph);
        let pl = self.fma(y, lh, nph);
        let pl = self.fma(y, ll, pl);
        let mag = self.exp_dd(ph, pl);
        // y an integer, an odd one.
        let yi = self.f.ftrunc(Type::F64, y);
        let yint = self.fcmp(FloatCC::Eq, yi, y);
        let h = self.mulk(y, 0.5);
        let hi = self.f.ftrunc(Type::F64, h);
        let hfrac = self.fcmp(FloatCC::Ne, hi, h);
        let yodd = self.and(yint, hfrac);
        let (zero, one, inf, nan) = (self.d(0.0), self.d(1.0), self.d(f64::INFINITY), self.d(f64::NAN));
        let ylt0 = self.fcmp(FloatCC::Lt, y, zero);
        // |x| = 0 or ∞.
        let z0 = self.fcmp(FloatCC::Eq, ax, zero);
        let m0 = self.sel(ylt0, inf, zero);
        let mag = self.sel(z0, m0, mag);
        let xi = self.fcmp(FloatCC::Eq, ax, inf);
        let mi = self.sel(ylt0, zero, inf);
        let mag = self.sel(xi, mi, mag);
        // y = ±∞.
        let ay = self.f.abs(Type::F64, y);
        let yinf = self.fcmp(FloatCC::Eq, ay, inf);
        let below = self.fcmp(FloatCC::Lt, ax, one);
        let shrinks = self.f.xor(Type::I1, below, ylt0);
        let my = self.sel(shrinks, zero, inf);
        let is1 = self.fcmp(FloatCC::Eq, ax, one);
        let my = self.sel(is1, one, my);
        let mag = self.sel(yinf, my, mag);
        // The sign: x negative (or -0) and y odd.
        let xneg = self.sign(x);
        let neg = self.and(xneg, yodd);
        let r = self.neg_if(neg, mag);
        // Negative finite x to a finite non-integer power: NaN.
        let xlt0 = self.fcmp(FloatCC::Lt, x, zero);
        let xfin = self.fcmp(FloatCC::Lt, ax, inf);
        let yfin = self.fcmp(FloatCC::Lt, ay, inf);
        let c = self.and(xlt0, xfin);
        let c = self.and(c, yfin);
        let nonint = self.f.not(Type::I1, yint);
        let c = self.and(c, nonint);
        let r = self.sel(c, nan, r);
        let nx = self.fcmp(FloatCC::Uno, x, y);
        let r = self.sel(nx, nan, r);
        // pow(1, y) and pow(x, ±0) are 1, NaN or not.
        let x1 = self.fcmp(FloatCC::Eq, x, one);
        let y0 = self.fcmp(FloatCC::Eq, y, zero);
        let c = self.or(x1, y0);
        self.sel(c, one, r)
    }

    pub(super) fn math_f64(&mut self, op: MathOp, x: Value, y: Option<Value>) -> Value {
        match op {
            MathOp::Exp | MathOp::Exp2 => {
                let r = if op == MathOp::Exp {
                    let z = self.d(0.0);
                    self.exp_dd(x, z)
                } else {
                    let (lh, ll) = (self.d(LN2_H), self.d(LN2_L));
                    let hi = self.mul(x, lh);
                    let nhi = self.neg(hi);
                    let lo = self.fma(x, lh, nhi);
                    let lo = self.fma(x, ll, lo);
                    self.exp_dd(hi, lo)
                };
                let nan = self.is_nan(x);
                self.sel(nan, x, r)
            }
            MathOp::Log => {
                let (h, l) = self.log_dd(x);
                let r = self.add(h, l);
                self.log_special(x, r)
            }
            MathOp::Log2 => {
                let (h, l) = self.log_dd(x);
                let (eh, el) = (self.d(LOG2E_H), self.d(LOG2E_L));
                let p = self.mul(h, eh);
                let np = self.neg(p);
                let e = self.fma(h, eh, np);
                let e = self.fma(h, el, e);
                let e = self.fma(l, eh, e);
                let r = self.add(p, e);
                self.log_special(x, r)
            }
            MathOp::Sin | MathOp::Cos | MathOp::Tan => self.trig64(op, x),
            MathOp::Pow => self.pow64(x, y.expect("pow takes two operands")),
            MathOp::Rsqrt => self.recip_sqrt(x),
        }
    }
}
