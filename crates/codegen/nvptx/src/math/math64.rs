//! `f64` math: `exp`, `exp2`, `log`, `log2`, `sin`, `cos`, `tan`, `pow`, `rsqrt`.
//!
//! Always precise; `.fast` changes nothing, as PTX has no approximate `f64` instructions
//! worth the error.
//!
//! - `sin`, `cos`, `tan`: musl's kernels (`k_sin.c`, `k_cos.c`, `k_tan.c`) and its medium
//!   `__rem_pio2` (three-step Cody–Waite) below 2^20·π/2; above, a Payne–Hanek reduction:
//!   the significand times a 192-bit window of 2/π taken from a 1216-bit table.
//! - `exp`: fdlibm's `e_exp.c`, on a double-double argument, scaled by 2^k in two steps so
//!   subnormal results round once.
//! - `log`, `log2`, and `pow`'s logarithm: ln of the reduced significand as a double-double,
//!   2·atanh(s) with `s` and s³ in double-double and the rest of the series in `f64`;
//!   `pow` is exp(y·ln|x|) with the product kept in double-double, then C99's special cases.
//! - `rsqrt`: `sqrt.rn` then `rcp.rn`.
//!
//! Checked on the GPU against glibc: within 1 ulp (`pow` 2).

use alloc::format;
use alloc::string::ToString;

use obsidian_ir::MathOp;

use super::{INVLN2, LN2HI, LN2LO, P};
use crate::lower::{d, Fx, Rc, Reg};

/// 2/π's first 1216 fraction bits.
pub const TWO_OVER_PI64: [u64; 19] = [
    0xA2F9836E4E441529, 0xFC2757D1F534DDC0, 0xDB6295993C439041, 0xFE5163ABDEBBC561, 0xB7246E3A424DD2E0,
    0x06492EEA09D1921C, 0xFE1DEB1CB129A73E, 0xE88235F52EBB4484, 0xE99C7026B45F7E41, 0x3991D639835339F4,
    0x9C845F8BBDF9283B, 0x1FF897FFDE05980F, 0xEF2F118B5A0A6D1F, 0x6D367ECF27CB09B7, 0x4F463F669E5FEA2D,
    0x7527BAC7EBE5F17B, 0x3D0739F78A5292EA, 0x6BFB5FB11F8D5D08, 0x56033046FC7B6BAB,
];
/// The table in the module: a zero word, then [`TWO_OVER_PI64`].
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

type D = dyn core::fmt::Display;

impl Fx<'_, '_> {
    fn r64(&mut self) -> Reg {
        self.reg(Rc::B64)
    }

    fn op64(&mut self, s: &str, a: &D) -> Reg {
        let r = self.r64();
        self.op(format!("{s} {r}, {a}"));
        r
    }

    fn op64_2(&mut self, s: &str, a: &D, b: &D) -> Reg {
        let r = self.r64();
        self.op(format!("{s} {r}, {a}, {b}"));
        r
    }

    fn neg64(&mut self, a: Reg) -> Reg {
        self.op64("neg.f64", &a)
    }

    fn sel64(&mut self, p: Reg, a: &D, b: &D) -> Reg {
        let r = self.r64();
        let (a, b) = (a.to_string(), b.to_string());
        let t = if a.starts_with("0d") || b.starts_with("0d") { "f64" } else { "b64" };
        self.op(format!("selp.{t} {r}, {a}, {b}, {p}"));
        r
    }

    fn p64(&mut self, cmp: &str, a: &D, b: &D) -> Reg {
        let p = self.reg(Rc::Pred);
        self.op(format!("setp.{cmp} {p}, {a}, {b}"));
        p
    }

    fn pand(&mut self, a: Reg, b: Reg) -> Reg {
        let p = self.reg(Rc::Pred);
        self.op(format!("and.pred {p}, {a}, {b}"));
        p
    }

    /// `(s, e)` with `s + e == a + b` exactly.
    fn two_sum(&mut self, a: Reg, b: Reg) -> (Reg, Reg) {
        let s = self.f2("add", a, b);
        let bb = self.f2("sub", s, a);
        let aa = self.f2("sub", s, bb);
        let db = self.f2("sub", b, bb);
        let da = self.f2("sub", a, aa);
        let e = self.f2("add", da, db);
        (s, e)
    }

    /// [`Self::two_sum`] for `|a| >= |b|`.
    fn fast_two_sum(&mut self, a: Reg, b: Reg) -> (Reg, Reg) {
        let s = self.f2("add", a, b);
        let t = self.f2("sub", s, a);
        let e = self.f2("sub", b, t);
        (s, e)
    }

    /// 2^k for an `s32` k in [-1022, 1023].
    fn pow2(&mut self, k: Reg) -> Reg {
        let t = self.reg(Rc::B32);
        self.op(format!("add.s32 {t}, {k}, 1023"));
        let w = self.op64("cvt.u64.u32", &t);
        self.op64_2("shl.b64", &w, &52)
    }

    /// The biased exponent of an `f64`, as `s32`.
    fn exp_field(&mut self, x: Reg) -> Reg {
        let t = self.op64_2("shr.u64", &x, &52);
        let e = self.reg(Rc::B32);
        self.op(format!("cvt.u32.u64 {e}, {t}"));
        self.op(format!("and.b32 {e}, {e}, 2047"));
        e
    }

    /// The high word of an `f64`'s bits without the sign, as `u32`.
    fn abs_hi(&mut self, x: Reg) -> Reg {
        let t = self.op64_2("shr.u64", &x, &32);
        let h = self.reg(Rc::B32);
        self.op(format!("cvt.u32.u64 {h}, {t}"));
        self.op(format!("and.b32 {h}, {h}, 2147483647"));
        h
    }

    /// e^(hi + lo), `lo` far smaller than `hi`; NaN is the caller's.
    fn exp_dd(&mut self, ah: Reg, al: Reg) -> Reg {
        let c = self.op64_2("max.f64", &ah, &d(-760.0));
        self.op(format!("min.f64 {c}, {c}, {}", d(720.0)));
        // Clamped (or NaN): the low part means nothing.
        let same = self.p64("eq.f64", &c, &ah);
        let al = self.sel64(same, &al, &d(0.0));
        let t = self.f2("mul", c, d(INVLN2));
        let kf = self.op64("cvt.rni.f64.f64", &t);
        let k = self.reg(Rc::B32);
        self.op(format!("cvt.rzi.s32.f64 {k}, {kf}"));
        let khi = self.f2("mul", kf, d(LN2HI));
        let hi = self.f2("sub", c, khi);
        let klo = self.f2("mul", kf, d(LN2LO));
        let lo = self.f2("sub", klo, al);
        let r = self.f2("sub", hi, lo);
        let t2 = self.f2("mul", r, r);
        let poly = self.horner(t2, &P);
        let tp = self.f2("mul", t2, poly);
        let cc = self.f2("sub", r, tp);
        let rc = self.f2("mul", r, cc);
        let two_c = self.op64_2("sub.rn.f64", &d(2.0), &cc);
        let q = self.op64_2("div.rn.f64", &rc, &two_c);
        let a = self.f2("sub", lo, q);
        let b = self.f2("sub", a, hi);
        let y = self.op64_2("sub.rn.f64", &d(1.0), &b);
        // 2^k in two steps: the first is exact, the second rounds once.
        let (k1, k2) = (self.reg(Rc::B32), self.reg(Rc::B32));
        self.op(format!("shr.s32 {k1}, {k}, 1"));
        self.op(format!("sub.s32 {k2}, {k}, {k1}"));
        let s1 = self.pow2(k1);
        let s2 = self.pow2(k2);
        let y = self.f2("mul", y, s1);
        self.f2("mul", y, s2)
    }

    /// ln x as a double-double, for a positive finite x (others give garbage).
    fn log_dd(&mut self, x: Reg) -> (Reg, Reg) {
        // Subnormals: scale by 2^54.
        let sub = self.p64("lt.f64", &x, &d(f64::MIN_POSITIVE));
        let xs = self.f2("mul", x, d(18014398509481984.0));
        let x1 = self.sel64(sub, &xs, &x);
        let k = self.reg(Rc::B32);
        self.op(format!("selp.s32 {k}, -54, 0, {sub}"));
        // musl's log.c: x = 2^k·m with m in [√2/2, √2).
        let hx = self.op64_2("shr.u64", &x1, &32);
        self.op(format!("add.s64 {hx}, {hx}, {}", 0x3ff0_0000u64 - 0x3fe6_a09e));
        let ke = self.op64_2("shr.u64", &hx, &20);
        let k2 = self.reg(Rc::B32);
        self.op(format!("cvt.u32.u64 {k2}, {ke}"));
        self.op(format!("sub.s32 {k2}, {k2}, 1023"));
        self.op(format!("add.s32 {k}, {k}, {k2}"));
        self.op(format!("and.b64 {hx}, {hx}, 1048575"));
        self.op(format!("add.s64 {hx}, {hx}, 1072079006"));
        self.op(format!("shl.b64 {hx}, {hx}, 32"));
        let low = self.op64_2("and.b64", &x1, &4294967295u64);
        let m = self.op64_2("or.b64", &hx, &low);
        let f = self.op64_2("sub.rn.f64", &m, &d(1.0));
        // s = f / (2 + f), as a double-double.
        let dh = self.op64_2("add.rn.f64", &f, &d(2.0));
        let dt = self.op64_2("sub.rn.f64", &dh, &d(2.0));
        let dl = self.f2("sub", f, dt);
        let sh = self.op64_2("div.rn.f64", &f, &dh);
        let nsh = self.neg64(sh);
        let rem = self.fma64(nsh, dh, f);
        let rem = self.fma64(nsh, dl, rem);
        let sl = self.op64_2("div.rn.f64", &rem, &dh);
        // z = s², s³ and (2/3)s³ as double-doubles.
        let zh = self.f2("mul", sh, sh);
        let nzh = self.neg64(zh);
        let zl = self.fma64(sh, sh, nzh);
        let two_sh = self.f2("add", sh, sh);
        let zl = self.fma64(two_sh, sl, zl);
        let ph = self.f2("mul", sh, zh);
        let nph = self.neg64(ph);
        let pl = self.fma64(sh, zh, nph);
        let pl = self.fma64(sh, zl, pl);
        let pl = self.fma64(sl, zh, pl);
        let mh = self.f2("mul", ph, d(TWO_THIRDS_H));
        let nmh = self.neg64(mh);
        let ml = self.fma64(ph, d(TWO_THIRDS_H), nmh);
        let ml = self.fma64(ph, d(TWO_THIRDS_L), ml);
        let ml = self.fma64(pl, d(TWO_THIRDS_H), ml);
        // The rest of 2·atanh(s): s⁵·(2/5 + 2/7·s² + ... + 2/27·s²²).
        let q: alloc::vec::Vec<f64> = (2..=13).map(|i| 2.0 / f64::from(2 * i + 1)).collect();
        let qv = self.horner(zh, &q);
        let z2 = self.f2("mul", zh, zh);
        let t1 = self.f2("mul", sh, z2);
        let tail = self.f2("mul", t1, qv);
        // k·ln2 + 2s + (2/3)s³ + tail.
        let kf = self.op64("cvt.rn.f64.s32", &k);
        let a = self.f2("mul", kf, d(LN2HI));
        let (h1, e1) = self.two_sum(a, two_sh);
        let (h2, e2) = self.two_sum(h1, mh);
        let two_sl = self.f2("add", sl, sl);
        let lo = self.f2("add", ml, two_sl);
        let kl = self.f2("mul", kf, d(LN2LO));
        let lo = self.f2("add", lo, kl);
        let lo = self.f2("add", lo, tail);
        let lo = self.f2("add", lo, e2);
        let lo = self.f2("add", lo, e1);
        self.fast_two_sum(h2, lo)
    }

    /// `log`'s special cases over `r`.
    fn log_special(&mut self, x: Reg, r: Reg) -> Reg {
        let inf = self.p64("eq.f64", &x, &d(f64::INFINITY));
        let r = self.sel64(inf, &x, &r);
        let zero = self.p64("eq.f64", &x, &d(0.0));
        let r = self.sel64(zero, &d(f64::NEG_INFINITY), &r);
        let neg = self.p64("lt.f64", &x, &d(0.0));
        let r = self.sel64(neg, &d(f64::NAN), &r);
        let nan = self.p64("nan.f64", &x, &x);
        self.sel64(nan, &x, &r)
    }

    /// `(n, y0, y1)`: x = n·π/2 + y0 + y1, |y0 + y1| <= π/4.
    fn rem_pio2_64(&mut self, x: Reg) -> (Reg, Reg, Reg) {
        let ix = self.abs_hi(x);
        let (n, y0, y1) = (self.reg(Rc::B32), self.r64(), self.r64());
        // musl's medium case, every round computed, the needed one kept.
        let t = self.f2("mul", x, d(INV_PIO2));
        let fnr = self.op64("cvt.rni.f64.f64", &t);
        self.op(format!("cvt.rzi.s32.f64 {n}, {fnr}"));
        let a = self.f2("mul", fnr, d(PIO2_1));
        let r1 = self.f2("sub", x, a);
        let w1 = self.f2("mul", fnr, d(PIO2_1T));
        let y01 = self.f2("sub", r1, w1);
        let ex = self.reg(Rc::B32);
        self.op(format!("shr.u32 {ex}, {ix}, 20"));
        let round = |fx: &mut Self, r: Reg, pa: f64, pt: f64| -> (Reg, Reg, Reg) {
            let w = fx.f2("mul", fnr, d(pa));
            let r2 = fx.f2("sub", r, w);
            let u = fx.f2("sub", r, r2);
            let u = fx.f2("sub", u, w);
            let wt = fx.f2("mul", fnr, d(pt));
            let w2 = fx.f2("sub", wt, u);
            let y = fx.f2("sub", r2, w2);
            (r2, w2, y)
        };
        let far = |fx: &mut Self, y: Reg, lim: u32| -> Reg {
            let ey = fx.exp_field(y);
            let diff = fx.reg(Rc::B32);
            fx.op(format!("sub.s32 {diff}, {ex}, {ey}"));
            let p = fx.reg(Rc::Pred);
            fx.op(format!("setp.gt.s32 {p}, {diff}, {lim}"));
            p
        };
        let c2 = far(self, y01, 16);
        let (r2, w2, y02) = round(self, r1, PIO2_2, PIO2_2T);
        let c3 = far(self, y02, 49);
        let c3 = self.pand(c2, c3);
        let (r3, w3, y03) = round(self, r2, PIO2_3, PIO2_3T);
        let rr = self.sel64(c3, &r3, &r2);
        let rr = self.sel64(c2, &rr, &r1);
        let ww = self.sel64(c3, &w3, &w2);
        let ww = self.sel64(c2, &ww, &w1);
        let yy = self.sel64(c3, &y03, &y02);
        self.op(format!("selp.b64 {y0}, {yy}, {y01}, {c2}"));
        let u = self.f2("sub", rr, y0);
        self.op(format!("sub.rn.f64 {y1}, {u}, {ww}"));
        let big = self.reg(Rc::Pred);
        self.op(format!("setp.ge.u32 {big}, {ix}, {}", 0x4139_21fbu32));
        let done = self.new_label();
        self.op(format!("@!{big} bra {done}"));
        self.payne_hanek(x, n, y0, y1);
        self.label(&done);
        (n, y0, y1)
    }

    /// The large-argument reduction into `n`, `y0`, `y1`. x·2/π mod 4 is the significand M
    /// times 192 bits of 2/π starting where the bits above make multiples of 4: bits 190 and
    /// 191 of the product are the quadrant, the 128 below the fraction.
    fn payne_hanek(&mut self, x: Reg, n: Reg, y0: Reg, y1: Reg) {
        self.cx.need_two_over_pi64 = true;
        let e = self.exp_field(x);
        let mm = self.op64_2("and.b64", &x, &0x000F_FFFF_FFFF_FFFFu64);
        self.op(format!("or.b64 {mm}, {mm}, {}", 1u64 << 52));
        // The window starts at table bit E + 62, E = e - 1075: table bit j is 2/π's bit j - 63
        // (the first word is 0), so the bits left out weigh M·2^2 or more, and P·2^-190 is
        // x·2/π mod 4.
        let st = self.reg(Rc::B32);
        self.op(format!("sub.s32 {st}, {e}, 1013"));
        let (wi, bo, ibo) = (self.reg(Rc::B32), self.reg(Rc::B32), self.reg(Rc::B32));
        self.op(format!("shr.u32 {wi}, {st}, 6"));
        self.op(format!("and.b32 {bo}, {st}, 63"));
        self.op(format!("sub.s32 {ibo}, 64, {bo}"));
        let base = self.op64("mov.u64", &TWO_OVER_PI64_SYM);
        let off = self.r64();
        self.op(format!("mul.wide.u32 {off}, {wi}, 8"));
        let pt = self.op64_2("add.s64", &base, &off);
        let w: [Reg; 4] = core::array::from_fn(|_| self.reg(Rc::B64));
        for (i, wr) in w.iter().enumerate() {
            self.op(format!("ld.global.nc.u64 {wr}, [{pt}+{}]", 8 * i));
        }
        let mut tw = [w[0]; 3];
        for k in 0..3 {
            let a = self.op64_2("shl.b64", &w[k], &bo);
            let b = self.op64_2("shr.u64", &w[k + 1], &ibo);
            tw[k] = self.op64_2("or.b64", &a, &b);
        }
        let (t2, t1, t0) = (tw[0], tw[1], tw[2]);
        // P = M·T mod 2^192.
        let p0 = self.op64_2("mul.lo.u64", &mm, &t0);
        let h0 = self.op64_2("mul.hi.u64", &mm, &t0);
        let l1 = self.op64_2("mul.lo.u64", &mm, &t1);
        let h1 = self.op64_2("mul.hi.u64", &mm, &t1);
        let l2 = self.op64_2("mul.lo.u64", &mm, &t2);
        let (p1, p2) = (self.r64(), self.r64());
        self.op(format!("add.cc.u64 {p1}, {h0}, {l1}"));
        self.op(format!("addc.u64 {p2}, {h1}, {l2}"));
        let q = self.op64_2("shr.u64", &p2, &62);
        let fh = self.op64_2("shl.b64", &p2, &2);
        let u = self.op64_2("shr.u64", &p1, &62);
        self.op(format!("or.b64 {fh}, {fh}, {u}"));
        let fl = self.op64_2("shl.b64", &p1, &2);
        let u = self.op64_2("shr.u64", &p0, &62);
        self.op(format!("or.b64 {fl}, {fl}, {u}"));
        // A fraction of a half or more rounds up to the next quadrant, as its signed value.
        let up = self.op64_2("shr.u64", &fh, &63);
        self.op(format!("add.s64 {q}, {q}, {up}"));
        self.op(format!("cvt.u32.u64 {n}, {q}"));
        self.op(format!("and.b32 {n}, {n}, 3"));
        let neg = self.p64("lt.s64", &fh, &0);
        let (nh, nl) = (self.op64("not.b64", &fh), self.op64("not.b64", &fl));
        self.op(format!("add.cc.u64 {nl}, {nl}, 1"));
        self.op(format!("addc.u64 {nh}, {nh}, 0"));
        let fh = self.sel64(neg, &nh, &fh);
        let fl = self.sel64(neg, &nl, &fl);
        // Normalize the 128 bits.
        let (lzh, lzl, lz) = (self.reg(Rc::B32), self.reg(Rc::B32), self.reg(Rc::B32));
        self.op(format!("clz.b64 {lzh}, {fh}"));
        self.op(format!("clz.b64 {lzl}, {fl}"));
        self.op(format!("add.s32 {lzl}, {lzl}, 64"));
        let hz = self.p64("eq.u64", &fh, &0);
        self.op(format!("selp.b32 {lz}, {lzl}, {lzh}, {hz}"));
        let (sh, ish, sh2) = (self.reg(Rc::B32), self.reg(Rc::B32), self.reg(Rc::B32));
        self.op(format!("min.u32 {sh}, {lz}, 63"));
        self.op(format!("sub.s32 {ish}, 64, {sh}"));
        self.op(format!("sub.s32 {sh2}, {lz}, 64"));
        self.op(format!("max.s32 {sh2}, {sh2}, 0"));
        let a = self.op64_2("shl.b64", &fh, &sh);
        let b = self.op64_2("shr.u64", &fl, &ish);
        let hs = self.op64_2("or.b64", &a, &b);
        let ls = self.op64_2("shl.b64", &fl, &sh);
        let hb = self.op64_2("shl.b64", &fl, &sh2);
        let ge64 = self.reg(Rc::Pred);
        self.op(format!("setp.ge.u32 {ge64}, {lz}, 64"));
        let hh = self.sel64(ge64, &hb, &hs);
        let ll = self.sel64(ge64, &0, &ls);
        // (a + b·2^-64)·2^(-53-lz), times π/2 in double-double.
        let a53 = self.op64_2("shr.u64", &hh, &11);
        let af = self.op64("cvt.rn.f64.u64", &a53);
        let bw = self.op64_2("and.b64", &hh, &2047);
        self.op(format!("shl.b64 {bw}, {bw}, 53"));
        let lb = self.op64_2("shr.u64", &ll, &11);
        self.op(format!("or.b64 {bw}, {bw}, {lb}"));
        let bf = self.op64("cvt.rn.f64.u64", &bw);
        let bf = self.f2("mul", bf, d(f64::from_bits(0x3BF0_0000_0000_0000)));
        let yh = self.f2("mul", af, d(PIO2_H));
        let nyh = self.neg64(yh);
        let yl = self.fma64(af, d(PIO2_H), nyh);
        let yl = self.fma64(af, d(PIO2_L), yl);
        let yl = self.fma64(bf, d(PIO2_H), yl);
        let se = self.reg(Rc::B32);
        self.op(format!("sub.s32 {se}, -53, {lz}"));
        let scale = self.pow2(se);
        let yh = self.f2("mul", yh, scale);
        let yl = self.f2("mul", yl, scale);
        let (a0, a1) = self.fast_two_sum(yh, yl);
        // The fraction's sign, then x's.
        let xneg = self.p64("lt.s64", &x, &0);
        let flip = self.reg(Rc::Pred);
        self.op(format!("xor.pred {flip}, {neg}, {xneg}"));
        let (na0, na1) = (self.neg64(a0), self.neg64(a1));
        self.op(format!("selp.b64 {y0}, {na0}, {a0}, {flip}"));
        self.op(format!("selp.b64 {y1}, {na1}, {a1}, {flip}"));
        let nn = self.reg(Rc::B32);
        self.op(format!("neg.s32 {nn}, {n}"));
        self.op(format!("selp.b32 {n}, {nn}, {n}, {xneg}"));
    }

    fn k_sin(&mut self, x: Reg, y: Reg) -> Reg {
        let z = self.f2("mul", x, x);
        let w = self.f2("mul", z, z);
        let a = self.horner(z, &[S2, S3, S4]);
        let zw = self.f2("mul", z, w);
        let b = self.horner(z, &[S5, S6]);
        let b = self.f2("mul", zw, b);
        let r = self.f2("add", a, b);
        let v = self.f2("mul", z, x);
        let hy = self.f2("mul", y, d(0.5));
        let vr = self.f2("mul", v, r);
        let t = self.f2("sub", hy, vr);
        let t = self.f2("mul", z, t);
        let t = self.f2("sub", t, y);
        let vs = self.f2("mul", v, d(S1));
        let t = self.f2("sub", t, vs);
        self.f2("sub", x, t)
    }

    fn k_cos(&mut self, x: Reg, y: Reg) -> Reg {
        let z = self.f2("mul", x, x);
        let w = self.f2("mul", z, z);
        let a = self.horner(z, &[C1, C2, C3]);
        let a = self.f2("mul", z, a);
        let b = self.horner(z, &[C4, C5, C6]);
        let ww = self.f2("mul", w, w);
        let b = self.f2("mul", ww, b);
        let r = self.f2("add", a, b);
        let hz = self.f2("mul", z, d(0.5));
        let w = self.op64_2("sub.rn.f64", &d(1.0), &hz);
        let u = self.op64_2("sub.rn.f64", &d(1.0), &w);
        let u = self.f2("sub", u, hz);
        let zr = self.f2("mul", z, r);
        let xy = self.f2("mul", x, y);
        let v = self.f2("sub", zr, xy);
        let u = self.f2("add", u, v);
        self.f2("add", w, u)
    }

    /// tan(x + y), or -1/tan(x + y) when `odd`.
    fn k_tan(&mut self, x: Reg, y: Reg, odd: Reg) -> Reg {
        let hx = self.abs_hi(x);
        let big = self.reg(Rc::Pred);
        self.op(format!("setp.ge.u32 {big}, {hx}, {}", 0x3FE5_9428u32));
        let sign = self.p64("lt.s64", &x, &0);
        let (nx, ny) = (self.neg64(x), self.neg64(y));
        let xa = self.sel64(sign, &nx, &x);
        let ya = self.sel64(sign, &ny, &y);
        let u = self.op64_2("sub.rn.f64", &d(PIO4), &xa);
        let v = self.op64_2("sub.rn.f64", &d(PIO4_LO), &ya);
        let xb = self.f2("add", u, v);
        let x = self.sel64(big, &xb, &x);
        let y = self.sel64(big, &d(0.0), &y);
        let z = self.f2("mul", x, x);
        let w = self.f2("mul", z, z);
        let r = self.horner(w, &[T[1], T[3], T[5], T[7], T[9], T[11]]);
        let v = self.horner(w, &[T[2], T[4], T[6], T[8], T[10], T[12]]);
        let v = self.f2("mul", z, v);
        let s = self.f2("mul", z, x);
        let rv = self.f2("add", r, v);
        let t = self.f2("mul", s, rv);
        let t = self.f2("add", t, y);
        let t = self.f2("mul", z, t);
        let t = self.f2("add", y, t);
        let st0 = self.f2("mul", s, d(T[0]));
        let r = self.f2("add", t, st0);
        let w = self.f2("add", x, r);
        // |x| >= 0.6744: tan(π/4 - x) form.
        let sv = self.sel64(odd, &d(-1.0), &d(1.0));
        let ww = self.f2("mul", w, w);
        let wps = self.f2("add", w, sv);
        let q = self.op64_2("div.rn.f64", &ww, &wps);
        let q = self.f2("sub", r, q);
        let q = self.f2("add", x, q);
        let q = self.f2("mul", q, d(2.0));
        let vb = self.f2("sub", sv, q);
        let nvb = self.neg64(vb);
        let vb = self.sel64(sign, &nvb, &vb);
        // -1/(x + r), accurately.
        let mask = -4294967296i64;
        let w0 = self.op64_2("and.b64", &w, &mask);
        let u = self.f2("sub", w0, x);
        let v2 = self.f2("sub", r, u);
        let a = self.op64_2("div.rn.f64", &d(-1.0), &w);
        let a0 = self.op64_2("and.b64", &a, &mask);
        let t = self.f2("mul", a0, w0);
        let t = self.op64_2("add.rn.f64", &d(1.0), &t);
        let t2 = self.f2("mul", a0, v2);
        let t = self.f2("add", t, t2);
        let t = self.f2("mul", a, t);
        let res_odd = self.f2("add", a0, t);
        let small = self.sel64(odd, &res_odd, &w);
        self.sel64(big, &vb, &small)
    }

    fn trig64(&mut self, op: MathOp, x: Reg) -> Reg {
        let (n, y0, y1) = self.rem_pio2_64(x);
        let q = self.reg(Rc::B32);
        self.op(format!("and.b32 {q}, {n}, 3"));
        let r = if op == MathOp::Tan {
            let odd = self.reg(Rc::Pred);
            let b = self.reg(Rc::B32);
            self.op(format!("and.b32 {b}, {n}, 1"));
            self.op(format!("setp.ne.u32 {odd}, {b}, 0"));
            self.k_tan(y0, y1, odd)
        } else {
            let s = self.k_sin(y0, y1);
            let c = self.k_cos(y0, y1);
            let (ns, nc) = (self.neg64(s), self.neg64(c));
            // sin: s, c, -s, -c; cos: c, -s, -c, s.
            let order = if op == MathOp::Sin { [s, c, ns, nc] } else { [c, ns, nc, s] };
            let mut r = order[3];
            for (i, v) in order.iter().enumerate().take(3).rev() {
                let p = self.reg(Rc::Pred);
                self.op(format!("setp.eq.u32 {p}, {q}, {i}"));
                r = self.sel64(p, v, &r);
            }
            r
        };
        // |x| < 2^-26: x (sin, tan) or 1 (cos); inf and NaN: NaN.
        let ix = self.abs_hi(x);
        let tiny = self.reg(Rc::Pred);
        self.op(format!("setp.lt.u32 {tiny}, {ix}, {}", 0x3e50_0000u32));
        let small: alloc::string::String = if op == MathOp::Cos { d(1.0) } else { x.to_string() };
        let r = self.sel64(tiny, &small, &r);
        let bad = self.reg(Rc::Pred);
        self.op(format!("setp.ge.u32 {bad}, {ix}, {}", 0x7ff0_0000u32));
        let nan = self.f2("sub", x, x);
        self.sel64(bad, &nan, &r)
    }

    fn pow64(&mut self, x: Reg, y: Reg) -> Reg {
        let ax = self.op64("abs.f64", &x);
        let (lh, ll) = self.log_dd(ax);
        let ph = self.f2("mul", y, lh);
        let nph = self.neg64(ph);
        let pl = self.fma64(y, lh, nph);
        let pl = self.fma64(y, ll, pl);
        let mag = self.exp_dd(ph, pl);
        // y an integer, an odd one.
        let yi = self.op64("cvt.rzi.f64.f64", &y);
        let yint = self.p64("eq.f64", &yi, &y);
        let h = self.f2("mul", y, d(0.5));
        let hi = self.op64("cvt.rzi.f64.f64", &h);
        let hfrac = self.p64("ne.f64", &hi, &h);
        let yodd = self.pand(yint, hfrac);
        let ylt0 = self.p64("lt.f64", &y, &d(0.0));
        let inf = d(f64::INFINITY);
        let zero = d(0.0);
        // |x| = 0 or ∞.
        let z0 = self.p64("eq.f64", &ax, &zero);
        let m0 = self.sel64(ylt0, &inf, &zero);
        let mag = self.sel64(z0, &m0, &mag);
        let xi = self.p64("eq.f64", &ax, &inf);
        let mi = self.sel64(ylt0, &zero, &inf);
        let mag = self.sel64(xi, &mi, &mag);
        // y = ±∞.
        let ay = self.op64("abs.f64", &y);
        let yinf = self.p64("eq.f64", &ay, &inf);
        let below = self.p64("lt.f64", &ax, &d(1.0));
        let x_ = self.reg(Rc::Pred);
        self.op(format!("xor.pred {x_}, {below}, {ylt0}"));
        let my = self.sel64(x_, &zero, &inf);
        let one = self.p64("eq.f64", &ax, &d(1.0));
        let my = self.sel64(one, &d(1.0), &my);
        let mag = self.sel64(yinf, &my, &mag);
        // The sign: x negative (or -0) and y odd.
        let xneg = self.p64("lt.s64", &x, &0);
        let neg = self.pand(xneg, yodd);
        let nmag = self.neg64(mag);
        let r = self.sel64(neg, &nmag, &mag);
        // Negative finite x to a finite non-integer power: NaN.
        let xlt0 = self.p64("lt.f64", &x, &zero);
        let xfin = self.p64("lt.f64", &ax, &inf);
        let yfin = self.p64("lt.f64", &ay, &inf);
        let c = self.pand(xlt0, xfin);
        let c = self.pand(c, yfin);
        let nonint = self.reg(Rc::Pred);
        self.op(format!("not.pred {nonint}, {yint}"));
        let c = self.pand(c, nonint);
        let r = self.sel64(c, &d(f64::NAN), &r);
        let nx = self.p64("nan.f64", &x, &y);
        let r = self.sel64(nx, &d(f64::NAN), &r);
        // pow(1, y) and pow(x, ±0) are 1, NaN or not.
        let x1 = self.p64("eq.f64", &x, &d(1.0));
        let r = self.sel64(x1, &d(1.0), &r);
        let y0 = self.p64("eq.f64", &y, &zero);
        self.sel64(y0, &d(1.0), &r)
    }

    pub(crate) fn math_f64(&mut self, op: MathOp, x: Reg, y: Option<Reg>) -> Reg {
        match op {
            MathOp::Exp | MathOp::Exp2 => {
                let r = if op == MathOp::Exp {
                    let z = self.op64("mov.f64", &d(0.0));
                    self.exp_dd(x, z)
                } else {
                    let hi = self.f2("mul", x, d(LN2_H));
                    let nhi = self.neg64(hi);
                    let lo = self.fma64(x, d(LN2_H), nhi);
                    let lo = self.fma64(x, d(LN2_L), lo);
                    self.exp_dd(hi, lo)
                };
                let nan = self.p64("nan.f64", &x, &x);
                self.sel64(nan, &x, &r)
            }
            MathOp::Log => {
                let (h, l) = self.log_dd(x);
                let r = self.f2("add", h, l);
                self.log_special(x, r)
            }
            MathOp::Log2 => {
                let (h, l) = self.log_dd(x);
                let p = self.f2("mul", h, d(LOG2E_H));
                let np = self.neg64(p);
                let e = self.fma64(h, d(LOG2E_H), np);
                let e = self.fma64(h, d(LOG2E_L), e);
                let e = self.fma64(l, d(LOG2E_H), e);
                let r = self.f2("add", p, e);
                self.log_special(x, r)
            }
            MathOp::Sin | MathOp::Cos | MathOp::Tan => self.trig64(op, x),
            MathOp::Pow => self.pow64(x, y.unwrap()),
            MathOp::Rsqrt => {
                let s = self.op64("sqrt.rn.f64", &x);
                self.op64("rcp.rn.f64", &s)
            }
        }
    }
}
