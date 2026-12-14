//! Precise and fast math: `f32` here (`exp`, `exp2`, `log`, `log2`, `sin`, `cos`, `tan`, `pow`, `rsqrt`), `f64` in `math64`.
//!
//! - **Fast** (`.fast`, or `fast_math`): PTX's approximate instructions (`ex2.approx`,
//!   `lg2.approx`, `sin.approx`, `cos.approx`, `rsqrt.approx`), a few ulp near zero and
//!   worse for large `sin`/`cos` arguments.
//! - **Precise**: the `f32` argument is widened to `f64` and run through fdlibm's algorithms
//!   (`e_exp.c`, `e_log.c`, and `k_sinf.c` / `k_cosf.c` / `k_tanf.c` with `__rem_pio2f`), then
//!   rounded once to `f32`. Checked on the host against the system libm: within 0.5 ulp for
//!   `exp`, `exp2`, `log`, `log2`, `sin`, `cos` and `pow`, and 0.8 ulp for `tan`, for
//!   arguments across the whole `f32` range (`sin`/`cos`/`tan` of huge arguments use a 2/π
//!   table reduction). The cost is `f64` arithmetic, slow on consumer GPUs: use `.fast`
//!   where speed matters more than the last bits.
//!
//! No libdevice: the backend writes all of it.

use alloc::format;
use alloc::string::ToString;

use obsidian_ir as ir;
use obsidian_ir::{MathOp, Type};

use crate::lower::{d, f, Fx, Rc, Reg};
use crate::PtxError;

mod math64;
pub use math64::{TWO_OVER_PI64, TWO_OVER_PI64_SYM};

// fdlibm e_exp.c
const LN2HI: f64 = 6.93147180369123816490e-01;
const LN2LO: f64 = 1.90821492927058770002e-10;
const INVLN2: f64 = 1.44269504088896338700e+00;
const P: [f64; 5] = [
    1.66666666666666019037e-01,
    -2.77777777770155933842e-03,
    6.61375632143793436117e-05,
    -1.65339022054652515390e-06,
    4.13813679705723846039e-08,
];
// fdlibm e_log.c
const LG: [f64; 7] = [
    6.666666666666735130e-01,
    3.999999999940941908e-01,
    2.857142874366239149e-01,
    2.222219843214978396e-01,
    1.818357216161805012e-01,
    1.531383769920937332e-01,
    1.479819860511658591e-01,
];
// k_sinf.c, k_cosf.c, k_tanf.c
const S: [f64; 4] = [
    -0.166666666416265235595,
    0.0083333293858894631756,
    -0.000198393348360966317347,
    0.0000027183114939898219064,
];
const C: [f64; 4] = [
    -0.499999997251031003120,
    0.0416666233237390631894,
    -0.00138867637746099294692,
    0.0000243904487962774090654,
];
const T: [f64; 6] = [
    0.333331395030791399758,
    0.133392002712976742718,
    0.0533812378445670393523,
    0.0245283181166547278873,
    0.00297435743359967304927,
    0.00946564784943673166728,
];
// e_rem_pio2f.c
const INVPIO2: f64 = 6.36619772367581382433e-01;
const PIO2_1: f64 = 1.57079631090164184570e+00;
const PIO2_1T: f64 = 1.58932547735281966916e-08;
const PIO2: f64 = core::f64::consts::FRAC_PI_2;

/// The first 256 bits of 2/π's fraction, for reducing huge `sin`/`cos`/`tan` arguments.
pub const TWO_OVER_PI: [u32; 8] =
    [0xA2F9836E, 0x4E441529, 0xFC2757D1, 0xF534DDC0, 0xDB629599, 0x3C439041, 0xFE5163AB, 0xDEBBC561];
pub const TWO_OVER_PI_SYM: &str = "__obs_two_over_pi";

impl Fx<'_, '_> {
    /// `op a, b` on `f64` registers, rounded to nearest (so `ptxas` does not contract it).
    fn f2(&mut self, op: &str, a: impl core::fmt::Display, b: impl core::fmt::Display) -> Reg {
        let r = self.reg(Rc::B64);
        self.op(format!("{op}.rn.f64 {r}, {a}, {b}"));
        r
    }

    /// `a*b + c`, fused. At most one operand is left an immediate.
    fn fma64(&mut self, a: impl core::fmt::Display, b: impl core::fmt::Display, c: impl core::fmt::Display) -> Reg {
        let (a, mut b, c) = (a.to_string(), b.to_string(), c.to_string());
        let imm = |s: &str| s.starts_with("0d");
        if imm(&b) && (imm(&a) || imm(&c)) {
            let t = self.reg(Rc::B64);
            self.op(format!("mov.f64 {t}, {b}"));
            b = t.to_string();
        }
        let r = self.reg(Rc::B64);
        self.op(format!("fma.rn.f64 {r}, {a}, {b}, {c}"));
        r
    }

    /// `c[0] + x*(c[1] + x*(... c[n-1]))`.
    fn horner(&mut self, x: Reg, c: &[f64]) -> Reg {
        let n = c.len();
        let mut acc = self.reg(Rc::B64);
        self.op(format!("mov.f64 {acc}, {}", d(c[n - 1])));
        for &k in c[..n - 1].iter().rev() {
            acc = self.fma64(acc, x, d(k));
        }
        acc
    }

    /// e^x for an `f64` x (NaN is handled by the caller), clamped to where an `f32` result is
    /// zero or infinite at the ends.
    fn exp64(&mut self, x: Reg) -> Reg {
        let xc = self.reg(Rc::B64);
        self.op(format!("max.f64 {xc}, {x}, {}", d(-110.0)));
        self.op(format!("min.f64 {xc}, {xc}, {}", d(100.0)));
        let t = self.f2("mul", xc, d(INVLN2));
        let kf = self.reg(Rc::B64);
        self.op(format!("cvt.rni.f64.f64 {kf}, {t}"));
        let k = self.reg(Rc::B32);
        self.op(format!("cvt.rzi.s32.f64 {k}, {kf}"));
        let khi = self.f2("mul", kf, d(LN2HI));
        let hi = self.f2("sub", xc, khi);
        let lo = self.f2("mul", kf, d(LN2LO));
        let r = self.f2("sub", hi, lo);
        let t2 = self.f2("mul", r, r);
        let poly = self.horner(t2, &P);
        let tp = self.f2("mul", t2, poly);
        let c = self.f2("sub", r, tp);
        let rc = self.f2("mul", r, c);
        let two_c = self.reg(Rc::B64);
        self.op(format!("sub.rn.f64 {two_c}, {}, {c}", d(2.0)));
        let q = self.reg(Rc::B64);
        self.op(format!("div.rn.f64 {q}, {rc}, {two_c}"));
        let a = self.f2("sub", lo, q);
        let b = self.f2("sub", a, hi);
        let y = self.reg(Rc::B64);
        self.op(format!("sub.rn.f64 {y}, {}, {b}", d(1.0)));
        // 2^k: exponent field k + 1023.
        let e = self.reg(Rc::B32);
        self.op(format!("add.s32 {e}, {k}, 1023"));
        let scale = self.reg(Rc::B64);
        self.op(format!("cvt.u64.u32 {scale}, {e}"));
        self.op(format!("shl.b64 {scale}, {scale}, 52"));
        self.f2("mul", y, scale)
    }

    /// ln x for a positive, finite, normal `f64` x.
    fn log64(&mut self, x: Reg) -> Reg {
        let (lo, hx) = (self.reg(Rc::B32), self.reg(Rc::B32));
        self.op(format!("mov.b64 {{{lo}, {hx}}}, {x}"));
        self.op(format!("add.s32 {hx}, {hx}, {}", 0x3ff00000 - 0x3fe6a09e));
        let k = self.reg(Rc::B32);
        self.op(format!("shr.s32 {k}, {hx}, 20"));
        self.op(format!("sub.s32 {k}, {k}, 1023"));
        self.op(format!("and.b32 {hx}, {hx}, 1048575"));
        self.op(format!("add.s32 {hx}, {hx}, {}", 0x3fe6a09e));
        let xn = self.reg(Rc::B64);
        self.op(format!("mov.b64 {xn}, {{{lo}, {hx}}}"));
        let fr = self.f2("sub", xn, d(1.0));
        let ff = self.f2("mul", fr, fr);
        let hfsq = self.f2("mul", ff, d(0.5));
        let den = self.f2("add", fr, d(2.0));
        let s = self.reg(Rc::B64);
        self.op(format!("div.rn.f64 {s}, {fr}, {den}"));
        let z = self.f2("mul", s, s);
        let w = self.f2("mul", z, z);
        let even = self.horner(w, &[LG[1], LG[3], LG[5]]);
        let t1 = self.f2("mul", w, even);
        let odd = self.horner(w, &[LG[0], LG[2], LG[4], LG[6]]);
        let t2 = self.f2("mul", z, odd);
        let rr = self.f2("add", t2, t1);
        let dk = self.reg(Rc::B64);
        self.op(format!("cvt.rn.f64.s32 {dk}, {k}"));
        let hr = self.f2("add", hfsq, rr);
        let a = self.f2("mul", s, hr);
        let klo = self.f2("mul", dk, d(L2LO));
        let a = self.f2("add", a, klo);
        let a = self.f2("sub", a, hfsq);
        let a = self.f2("add", a, fr);
        let khi = self.f2("mul", dk, d(L2HI));
        self.f2("add", a, khi)
    }

    /// `n` (quadrant, s32) and `y = x - n·π/2` (f64, |y| ≤ π/4) for an `f32` x.
    fn rem_pio2(&mut self, x: Reg) -> (Reg, Reg) {
        let (n, y) = (self.reg(Rc::B32), self.reg(Rc::B64));
        let bits = self.reg(Rc::B32);
        self.op(format!("mov.b32 {bits}, {x}"));
        let abs = self.reg(Rc::B32);
        self.op(format!("and.b32 {abs}, {bits}, 2147483647"));
        let big = self.reg(Rc::Pred);
        // |x| >= 2^27: the table reduction.
        self.op(format!("setp.ge.u32 {big}, {abs}, 1291845632"));
        let (large, done) = (self.new_label(), self.new_label());
        self.op(format!("@{big} bra {large}"));
        // fdlibm's medium reduction.
        let xd = self.reg(Rc::B64);
        self.op(format!("cvt.f64.f32 {xd}, {x}"));
        let t = self.f2("mul", xd, d(INVPIO2));
        let nf = self.reg(Rc::B64);
        self.op(format!("cvt.rni.f64.f64 {nf}, {t}"));
        self.op(format!("cvt.rzi.s32.f64 {n}, {nf}"));
        let a = self.f2("mul", nf, d(PIO2_1));
        let a = self.f2("sub", xd, a);
        let b = self.f2("mul", nf, d(PIO2_1T));
        self.op(format!("sub.rn.f64 {y}, {a}, {b}"));
        self.op(format!("bra {done}"));
        // x = m·2^e with m the 24-bit significand; the bits of 2/π from e-1 on, times m,
        // give x·2/π mod 4 as a 2.62 fixed-point number.
        self.label(&large);
        self.cx.need_two_over_pi = true;
        let (ex, m) = (self.reg(Rc::B32), self.reg(Rc::B32));
        self.op(format!("shr.u32 {ex}, {abs}, 23"));
        self.op(format!("and.b32 {m}, {abs}, 8388607"));
        self.op(format!("or.b32 {m}, {m}, 8388608"));
        let o = self.reg(Rc::B32);
        self.op(format!("sub.s32 {o}, {ex}, 152"));
        let (q, sh) = (self.reg(Rc::B32), self.reg(Rc::B32));
        self.op(format!("shr.u32 {q}, {o}, 5"));
        self.op(format!("and.b32 {sh}, {o}, 31"));
        let (base, off, pt) = (self.reg(Rc::B64), self.reg(Rc::B64), self.reg(Rc::B64));
        self.op(format!("mov.u64 {base}, {TWO_OVER_PI_SYM}"));
        self.op(format!("mul.wide.u32 {off}, {q}, 4"));
        self.op(format!("add.s64 {pt}, {base}, {off}"));
        let words: [Reg; 4] = core::array::from_fn(|_| self.reg(Rc::B32));
        for (i, w) in words.iter().enumerate() {
            self.op(format!("ld.global.nc.u32 {w}, [{pt}+{}]", 4 * i));
        }
        let mut p = [Reg { c: Rc::B64, n: 0 }; 3];
        for k in 0..3 {
            let wk = self.reg(Rc::B32);
            self.op(format!("shf.l.clamp.b32 {wk}, {}, {}, {sh}", words[k + 1], words[k]));
            p[k] = self.reg(Rc::B64);
            self.op(format!("mul.wide.u32 {}, {m}, {wk}", p[k]));
        }
        // hi64 = (p0 << 32) + p1 + (p2 >> 32), wrapping.
        let hi = self.reg(Rc::B64);
        self.op(format!("shl.b64 {hi}, {}, 32", p[0]));
        self.op(format!("add.s64 {hi}, {hi}, {}", p[1]));
        let p2h = self.reg(Rc::B64);
        self.op(format!("shr.u64 {p2h}, {}, 32", p[2]));
        self.op(format!("add.s64 {hi}, {hi}, {p2h}"));
        // Round to the nearest quadrant; the rest is a signed fraction of a quadrant.
        let nn = self.reg(Rc::B64);
        self.op(format!("add.s64 {nn}, {hi}, 2305843009213693952"));
        self.op(format!("shr.u64 {nn}, {nn}, 62"));
        self.op(format!("cvt.u32.u64 {n}, {nn}"));
        let fs = self.reg(Rc::B64);
        self.op(format!("shl.b64 {fs}, {hi}, 2"));
        let fd = self.reg(Rc::B64);
        self.op(format!("cvt.rn.f64.s64 {fd}, {fs}"));
        let scale = self.reg(Rc::B64);
        self.op(format!("mov.f64 {scale}, {}", d(PIO2 * f64::from_bits(0x3BF0_0000_0000_0000))));
        self.op(format!("mul.rn.f64 {y}, {fd}, {scale}"));
        let neg = self.reg(Rc::Pred);
        self.op(format!("setp.lt.s32 {neg}, {bits}, 0"));
        let (ny, nq) = (self.reg(Rc::B64), self.reg(Rc::B32));
        self.op(format!("neg.f64 {ny}, {y}"));
        self.op(format!("neg.s32 {nq}, {n}"));
        self.op(format!("selp.f64 {y}, {ny}, {y}, {neg}"));
        self.op(format!("selp.b32 {n}, {nq}, {n}, {neg}"));
        self.label(&done);
        (n, y)
    }

    fn sin_poly(&mut self, y: Reg) -> Reg {
        let z = self.f2("mul", y, y);
        let w = self.f2("mul", z, z);
        let r = self.fma64(z, d(S[3]), d(S[2]));
        let s = self.f2("mul", z, y);
        let a = self.fma64(z, d(S[1]), d(S[0]));
        let a = self.fma64(s, a, y);
        let sw = self.f2("mul", s, w);
        self.fma64(sw, r, a)
    }

    fn cos_poly(&mut self, y: Reg) -> Reg {
        let z = self.f2("mul", y, y);
        let w = self.f2("mul", z, z);
        let r = self.fma64(z, d(C[3]), d(C[2]));
        let a = self.fma64(z, d(C[0]), d(1.0));
        let a = self.fma64(w, d(C[1]), a);
        let wz = self.f2("mul", w, z);
        self.fma64(wz, r, a)
    }

    /// tan(y), or -1/tan(y) when `odd`.
    fn tan_poly(&mut self, y: Reg, odd: Reg) -> Reg {
        let z = self.f2("mul", y, y);
        let r = self.fma64(z, d(T[5]), d(T[4]));
        let t = self.fma64(z, d(T[3]), d(T[2]));
        let w = self.f2("mul", z, z);
        let s = self.f2("mul", z, y);
        let u = self.fma64(z, d(T[1]), d(T[0]));
        let wr = self.fma64(w, r, t);
        let a = self.fma64(s, u, y);
        let sw = self.f2("mul", s, w);
        let res = self.fma64(sw, wr, a);
        let inv = self.reg(Rc::B64);
        self.op(format!("rcp.rn.f64 {inv}, {res}"));
        self.op(format!("neg.f64 {inv}, {inv}"));
        let out = self.reg(Rc::B64);
        self.op(format!("selp.f64 {out}, {inv}, {res}, {odd}"));
        out
    }

    /// `if p { a } else { b }` for `f32` registers, into a fresh register.
    fn sel32(&mut self, p: Reg, a: impl core::fmt::Display, b: Reg) -> Reg {
        let r = self.reg(Rc::B32);
        self.op(format!("selp.f32 {r}, {a}, {b}, {p}"));
        r
    }

    fn demote(&mut self, x: Reg) -> Reg {
        let r = self.reg(Rc::B32);
        self.op(format!("cvt.rn.f32.f64 {r}, {x}"));
        r
    }

    fn widen(&mut self, x: Reg) -> Reg {
        let r = self.reg(Rc::B64);
        self.op(format!("cvt.f64.f32 {r}, {x}"));
        r
    }

    fn pred(&mut self, cmp: &str, a: Reg, b: impl core::fmt::Display) -> Reg {
        let p = self.reg(Rc::Pred);
        self.op(format!("setp.{cmp}.f32 {p}, {a}, {b}"));
        p
    }

    fn exp_f32(&mut self, xd: Reg, x: Reg) -> Reg {
        let e = self.exp64(xd);
        let r = self.demote(e);
        let nan = self.pred("nan", x, x);
        self.sel32(nan, x, r)
    }

    /// ln |x| in f64 for an `f32` x, with the special cases left to the caller.
    fn log_core(&mut self, x: Reg) -> Reg {
        let ax = self.reg(Rc::B32);
        self.op(format!("abs.f32 {ax}, {x}"));
        // Keep the core away from 0 and infinity; the caller patches those results.
        let safe = self.reg(Rc::B32);
        self.op(format!("max.f32 {safe}, {ax}, {}", f(f32::from_bits(1))));
        self.op(format!("min.f32 {safe}, {safe}, {}", f(f32::MAX)));
        let xd = self.widen(safe);
        self.log64(xd)
    }

    fn log_fix(&mut self, x: Reg, r: Reg) -> Reg {
        let neg = self.pred("lt", x, f(0.0));
        let r = self.sel32(neg, f(f32::NAN), r);
        let zero = self.pred("eq", x, f(0.0));
        let r = self.sel32(zero, f(f32::NEG_INFINITY), r);
        let inf = self.pred("eq", x, f(f32::INFINITY));
        let r = self.sel32(inf, f(f32::INFINITY), r);
        let nan = self.pred("nan", x, x);
        self.sel32(nan, x, r)
    }

    fn trig(&mut self, op: MathOp, x: Reg) -> Reg {
        let (n, y) = self.rem_pio2(x);
        let out = match op {
            MathOp::Tan => {
                let odd = self.reg(Rc::B32);
                self.op(format!("and.b32 {odd}, {n}, 1"));
                let p = self.reg(Rc::Pred);
                self.op(format!("setp.ne.b32 {p}, {odd}, 0"));
                self.tan_poly(y, p)
            }
            _ => {
                let s = self.sin_poly(y);
                let c = self.cos_poly(y);
                // sin: quadrants s, c, -s, -c; cos: c, -s, -c, s.
                let q = self.reg(Rc::B32);
                if op == MathOp::Cos {
                    self.op(format!("add.s32 {q}, {n}, 1"));
                } else {
                    self.op(format!("mov.b32 {q}, {n}"));
                }
                let (b0, b1) = (self.reg(Rc::B32), self.reg(Rc::B32));
                self.op(format!("and.b32 {b0}, {q}, 1"));
                self.op(format!("and.b32 {b1}, {q}, 2"));
                let (p0, p1) = (self.reg(Rc::Pred), self.reg(Rc::Pred));
                self.op(format!("setp.ne.b32 {p0}, {b0}, 0"));
                self.op(format!("setp.ne.b32 {p1}, {b1}, 0"));
                let v = self.reg(Rc::B64);
                self.op(format!("selp.f64 {v}, {c}, {s}, {p0}"));
                let nv = self.reg(Rc::B64);
                self.op(format!("neg.f64 {nv}, {v}"));
                let o = self.reg(Rc::B64);
                self.op(format!("selp.f64 {o}, {nv}, {v}, {p1}"));
                o
            }
        };
        let r = self.demote(out);
        // sin, cos, tan of infinity or NaN are NaN.
        let ax = self.reg(Rc::B32);
        self.op(format!("abs.f32 {ax}, {x}"));
        let bad = self.pred("equ", ax, f(f32::INFINITY));
        let nanv = self.reg(Rc::B32);
        self.op(format!("sub.f32 {nanv}, {x}, {x}"));
        self.sel32(bad, nanv, r)
    }

    fn pow_f32(&mut self, x: Reg, y: Reg) -> Reg {
        let l = self.log_core(x);
        let ax = self.reg(Rc::B32);
        self.op(format!("abs.f32 {ax}, {x}"));
        // log|x| is -inf at 0 and +inf at infinity.
        let z = self.pred("eq", ax, f(0.0));
        let ninf = self.reg(Rc::B64);
        self.op(format!("mov.f64 {ninf}, {}", d(f64::NEG_INFINITY)));
        let l2 = self.reg(Rc::B64);
        self.op(format!("selp.f64 {l2}, {ninf}, {l}, {z}"));
        let inf = self.pred("eq", ax, f(f32::INFINITY));
        let pinf = self.reg(Rc::B64);
        self.op(format!("mov.f64 {pinf}, {}", d(f64::INFINITY)));
        let l3 = self.reg(Rc::B64);
        self.op(format!("selp.f64 {l3}, {pinf}, {l2}, {inf}"));
        let yd = self.widen(y);
        let t = self.f2("mul", yd, l3);
        let e = self.exp64(t);
        let r = self.demote(e);
        // Signs and special cases, as C's powf.
        let yr = self.reg(Rc::B32);
        self.op(format!("cvt.rni.f32.f32 {yr}, {y}"));
        let is_int = self.pred("eq", yr, y);
        let h = self.reg(Rc::B32);
        self.op(format!("mul.rn.f32 {h}, {y}, {}", f(0.5)));
        let hr = self.reg(Rc::B32);
        self.op(format!("cvt.rni.f32.f32 {hr}, {h}"));
        let half_frac = self.pred("neu", hr, h);
        let odd = self.reg(Rc::Pred);
        self.op(format!("and.pred {odd}, {is_int}, {half_frac}"));
        let xb = self.reg(Rc::B32);
        self.op(format!("mov.b32 {xb}, {x}"));
        let xneg = self.reg(Rc::Pred);
        self.op(format!("setp.lt.s32 {xneg}, {xb}, 0"));
        let flip = self.reg(Rc::Pred);
        self.op(format!("and.pred {flip}, {odd}, {xneg}"));
        let nr = self.reg(Rc::B32);
        self.op(format!("neg.f32 {nr}, {r}"));
        let r = self.sel32(flip, nr, r);
        // x < 0 (finite) and y not an integer: NaN.
        let lt0 = self.pred("lt", x, f(0.0));
        let fin = self.pred("ne", ax, f(f32::INFINITY));
        let dom = self.reg(Rc::Pred);
        self.op(format!("and.pred {dom}, {lt0}, {fin}"));
        let notint = self.reg(Rc::Pred);
        self.op(format!("not.pred {notint}, {is_int}"));
        self.op(format!("and.pred {dom}, {dom}, {notint}"));
        let r = self.sel32(dom, f(f32::NAN), r);
        let xn = self.pred("nan", x, x);
        let yn = self.pred("nan", y, y);
        let anynan = self.reg(Rc::Pred);
        self.op(format!("or.pred {anynan}, {xn}, {yn}"));
        let r = self.sel32(anynan, f(f32::NAN), r);
        // |x| == 1 and y infinite, x == 1, y == 0: 1.
        let one = self.pred("eq", ax, f(1.0));
        let ay = self.reg(Rc::B32);
        self.op(format!("abs.f32 {ay}, {y}"));
        let yinf = self.pred("eq", ay, f(f32::INFINITY));
        let p1 = self.reg(Rc::Pred);
        self.op(format!("and.pred {p1}, {one}, {yinf}"));
        let x1 = self.pred("eq", x, f(1.0));
        self.op(format!("or.pred {p1}, {p1}, {x1}"));
        let y0 = self.pred("eq", y, f(0.0));
        self.op(format!("or.pred {p1}, {p1}, {y0}"));
        self.sel32(p1, f(1.0), r)
    }

    pub fn fmath(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), PtxError> {
        let op = MathOp::from_raw(node.subop).ok_or_else(|| self.err("bad MathOp"))?;
        if !matches!(node.ty, Type::F32 | Type::F64) {
            return Err(self.err(format!("{:?}.{} is not supported on nvptx", node.ty, op.as_str())));
        }
        let fast = node.subop & MathOp::FAST != 0 || self.cx.opts.fast_math;
        let x = self.val(ir::Value(node.args[0]))?;
        let y = if op.arity() == 2 { Some(self.val(ir::Value(node.args[1]))?) } else { None };
        if node.ty == Type::F64 {
            let r = self.math_f64(op, x, y);
            self.def(v, r);
            return Ok(());
        }
        let r = if fast { self.fast_math(op, x, y) } else { self.precise_math(op, x, y) };
        self.def(v, r);
        Ok(())
    }

    pub(crate) fn fast_math(&mut self, op: MathOp, x: Reg, y: Option<Reg>) -> Reg {
        let r = self.reg(Rc::B32);
        let log2e = f(core::f32::consts::LOG2_E);
        let ln2 = f(core::f32::consts::LN_2);
        match op {
            MathOp::Exp => {
                let t = self.reg(Rc::B32);
                self.op(format!("mul.f32 {t}, {x}, {log2e}"));
                self.op(format!("ex2.approx.f32 {r}, {t}"));
            }
            MathOp::Exp2 => self.op(format!("ex2.approx.f32 {r}, {x}")),
            MathOp::Log => {
                let t = self.reg(Rc::B32);
                self.op(format!("lg2.approx.f32 {t}, {x}"));
                self.op(format!("mul.f32 {r}, {t}, {ln2}"));
            }
            MathOp::Log2 => self.op(format!("lg2.approx.f32 {r}, {x}")),
            MathOp::Sin => self.op(format!("sin.approx.f32 {r}, {x}")),
            MathOp::Cos => self.op(format!("cos.approx.f32 {r}, {x}")),
            MathOp::Tan => {
                let (s, c) = (self.reg(Rc::B32), self.reg(Rc::B32));
                self.op(format!("sin.approx.f32 {s}, {x}"));
                self.op(format!("cos.approx.f32 {c}, {x}"));
                self.op(format!("div.approx.f32 {r}, {s}, {c}"));
            }
            MathOp::Pow => {
                let (l, t) = (self.reg(Rc::B32), self.reg(Rc::B32));
                self.op(format!("lg2.approx.f32 {l}, {x}"));
                self.op(format!("mul.f32 {t}, {}, {l}", y.unwrap()));
                self.op(format!("ex2.approx.f32 {r}, {t}"));
            }
            MathOp::Rsqrt => self.op(format!("rsqrt.approx.f32 {r}, {x}")),
        }
        r
    }

    pub(crate) fn precise_math(&mut self, op: MathOp, x: Reg, y: Option<Reg>) -> Reg {
        match op {
            MathOp::Exp => {
                let xd = self.widen(x);
                self.exp_f32(xd, x)
            }
            MathOp::Exp2 => {
                let xd = self.widen(x);
                let t = self.f2("mul", xd, d(core::f64::consts::LN_2));
                self.exp_f32(t, x)
            }
            MathOp::Log | MathOp::Log2 => {
                let mut l = self.log_core(x);
                if op == MathOp::Log2 {
                    l = self.f2("mul", l, d(core::f64::consts::LOG2_E));
                }
                let r = self.demote(l);
                self.log_fix(x, r)
            }
            MathOp::Sin | MathOp::Cos | MathOp::Tan => self.trig(op, x),
            MathOp::Pow => self.pow_f32(x, y.unwrap()),
            MathOp::Rsqrt => {
                let xd = self.widen(x);
                let s = self.reg(Rc::B64);
                self.op(format!("sqrt.rn.f64 {s}, {xd}"));
                self.op(format!("rcp.rn.f64 {s}, {s}"));
                self.demote(s)
            }
        }
    }
}

// fdlibm e_log.c splits ln 2 the same way e_exp.c does.
const L2HI: f64 = LN2HI;
const L2LO: f64 = LN2LO;
