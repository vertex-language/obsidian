//! 16-bit floats: `f16` and `bf16`, kept in `.b16` registers.
//!
//! - `f16` adds, subtracts, multiplies and fuses natively (`add.rn.f16`, `fma.rn.f16`,
//!   `sm_53`+).
//! - Everything else, and all of `bf16`, is computed in `f32` and rounded once to 16 bits.
//!   Every 16-bit float is an exact `f32`. For `+ - * / sqrt` the `f32` result rounded to
//!   16 bits is the correctly rounded 16-bit result: `f32` has at least `2p + 2` bits for both
//!   (`p` = 11 and 8).
//! - `bf16` `fma` goes through `f64`: `a * b` is exact there, so only the addition rounds
//!   before the final rounding, and `f64` has the bits for that to be harmless too.
//! - `f32` → `bf16` rounds to nearest even with integer arithmetic (`cvt.rn.bf16.f32` from
//!   `sm_80`). `f64` and 64-bit integers reach 16 bits through `f32` rounded to odd, which
//!   makes the second rounding correct.

use alloc::format;
use alloc::string::ToString;

use obsidian_ir as ir;
use obsidian_ir::{FloatCC, GpuOp, MathOp, Opcode, Type};

use super::{is_half, Fx, Rc, Reg};
use crate::PtxError;

impl Fx<'_, '_> {
    /// `x` (an `f16` / `bf16` in a `.b16` register) as an `f32`. Exact.
    pub fn half_to_f32(&mut self, x: Reg, t: Type) -> Reg {
        let r = self.reg(Rc::B32);
        if t == Type::F16 {
            self.op(format!("cvt.f32.f16 {r}, {x}"));
        } else {
            self.op(format!("cvt.u32.u16 {r}, {x}"));
            self.op(format!("shl.b32 {r}, {r}, 16"));
        }
        r
    }

    /// `f32` `x` rounded to nearest even as an `f16` / `bf16`.
    pub fn f32_to_half(&mut self, x: Reg, t: Type) -> Reg {
        let r = self.reg(Rc::B16);
        if t == Type::F16 {
            self.op(format!("cvt.rn.f16.f32 {r}, {x}"));
        } else if self.cx.sm >= 80 {
            self.op(format!("cvt.rn.bf16.f32 {r}, {x}"));
        } else {
            let u = self.reg(Rc::B32);
            self.op(format!("mov.b32 {u}, {x}"));
            self.bits_to_bf16(r, u);
        }
        r
    }

    /// `r` = `f32` bits `u` rounded to nearest even as `bf16`; NaN stays NaN (quieted).
    fn bits_to_bf16(&mut self, r: Reg, u: Reg) {
        let (lsb, sum, hi, nan, q, p) =
            (self.reg(Rc::B32), self.reg(Rc::B32), self.reg(Rc::B32), self.reg(Rc::B32), self.reg(Rc::B32), self.reg(Rc::Pred));
        self.op(format!("bfe.u32 {lsb}, {u}, 16, 1"));
        self.op(format!("add.u32 {lsb}, {lsb}, 32767"));
        self.op(format!("add.u32 {sum}, {u}, {lsb}"));
        self.op(format!("shr.u32 {hi}, {sum}, 16"));
        self.op(format!("shr.u32 {nan}, {u}, 16"));
        self.op(format!("or.b32 {nan}, {nan}, 64"));
        // NaN: |u| > 0x7F800000.
        self.op(format!("and.b32 {q}, {u}, 2147483647"));
        self.op(format!("setp.gt.u32 {p}, {q}, 2139095040"));
        self.op(format!("selp.b32 {hi}, {nan}, {hi}, {p}"));
        self.op(format!("cvt.u16.u32 {r}, {hi}"));
    }

    /// `f32` bits `u` with the lowest bit set when `inexact`: rounding to odd.
    fn sticky(&mut self, u: Reg, inexact: Reg) -> Reg {
        let (o, r) = (self.reg(Rc::B32), self.reg(Rc::B32));
        self.op(format!("or.b32 {o}, {u}, 1"));
        self.op(format!("selp.b32 {r}, {o}, {u}, {inexact}"));
        r
    }

    /// `f64` `x` rounded to nearest even as an `f16` / `bf16`.
    pub fn f64_to_half(&mut self, x: Reg, t: Type) -> Reg {
        let r = self.reg(Rc::B16);
        if t == Type::F16 {
            self.op(format!("cvt.rn.f16.f64 {r}, {x}"));
            return r;
        }
        let (z, back, p, u) = (self.reg(Rc::B32), self.reg(Rc::B64), self.reg(Rc::Pred), self.reg(Rc::B32));
        self.op(format!("cvt.rz.f32.f64 {z}, {x}"));
        self.op(format!("cvt.f64.f32 {back}, {z}"));
        self.op(format!("setp.neu.f64 {p}, {back}, {x}"));
        self.op(format!("mov.b32 {u}, {z}"));
        let u = self.sticky(u, p);
        self.bits_to_bf16(r, u);
        r
    }

    /// Integer `x` (register class of `it`, `.s32`-style name `ity`) as an `f16` / `bf16`.
    fn int_to_half(&mut self, x: &str, ity: &str, t: Type) -> Reg {
        let r = self.reg(Rc::B16);
        if t == Type::F16 {
            self.op(format!("cvt.rn.f16.{ity} {r}, {x}"));
            return r;
        }
        let small = matches!(ity, "s16" | "u16");
        let z = self.reg(Rc::B32);
        if small {
            // Exact in f32.
            self.op(format!("cvt.rn.f32.{ity} {z}, {x}"));
            let u = self.reg(Rc::B32);
            self.op(format!("mov.b32 {u}, {z}"));
            self.bits_to_bf16(r, u);
            return r;
        }
        let wide = ity.ends_with("64");
        let back = self.reg(if wide { Rc::B64 } else { Rc::B32 });
        let (p, u) = (self.reg(Rc::Pred), self.reg(Rc::B32));
        self.op(format!("cvt.rz.f32.{ity} {z}, {x}"));
        self.op(format!("cvt.rzi.{ity}.f32 {back}, {z}"));
        self.op(format!("setp.ne.{ity} {p}, {back}, {x}"));
        self.op(format!("mov.b32 {u}, {z}"));
        let u = self.sticky(u, p);
        self.bits_to_bf16(r, u);
        r
    }

    /// Lowers `node` if it computes or reads a 16-bit float; `false` leaves it to `inst`.
    pub(super) fn half_inst(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<bool, PtxError> {
        use Opcode as O;
        let t = node.ty;
        let a0 = ir::Value(node.args[0]);
        let a1 = ir::Value(node.args[1]);
        let src_half = matches!(
            node.op,
            O::FCmp | O::FloatPromote | O::FromFloatSatS | O::FromFloatSatU | O::FromFloatTruncS | O::FromFloatTruncU
        ) && is_half(self.ty_of(a0));
        if !is_half(t) && !src_half {
            return Ok(false);
        }
        match node.op {
            O::Neg | O::Abs | O::FCopysign => {
                let a = self.val(a0)?;
                let r = self.defnew(v)?;
                match node.op {
                    O::Neg => self.op(format!("xor.b16 {r}, {a}, -32768")),
                    O::Abs => self.op(format!("and.b16 {r}, {a}, 32767")),
                    _ => {
                        let b = self.val(a1)?;
                        let (m, s) = (self.reg(Rc::B16), self.reg(Rc::B16));
                        self.op(format!("and.b16 {m}, {a}, 32767"));
                        self.op(format!("and.b16 {s}, {b}, -32768"));
                        self.op(format!("or.b16 {r}, {m}, {s}"));
                    }
                }
            }
            O::FAdd | O::FSub | O::FMul if t == Type::F16 => {
                let (a, b) = (self.val(a0)?, self.val(a1)?);
                let r = self.defnew(v)?;
                let n = match node.op {
                    O::FAdd => "add",
                    O::FSub => "sub",
                    _ => "mul",
                };
                self.op(format!("{n}.rn.f16 {r}, {a}, {b}"));
            }
            O::FFma if t == Type::F16 => {
                let (a, b) = (self.val(a0)?, self.val(a1)?);
                let c = self.val(self.func.aux_value(node))?;
                let r = self.defnew(v)?;
                self.op(format!("fma.rn.f16 {r}, {a}, {b}, {c}"));
            }
            O::FFma => {
                let (a, b) = (self.val(a0)?, self.val(a1)?);
                let c = self.val(self.func.aux_value(node))?;
                let mut w = alloc::vec::Vec::new();
                for x in [a, b, c] {
                    let f = self.half_to_f32(x, t);
                    let d = self.reg(Rc::B64);
                    self.op(format!("cvt.f64.f32 {d}, {f}"));
                    w.push(d);
                }
                let s = self.reg(Rc::B64);
                self.op(format!("fma.rn.f64 {s}, {}, {}, {}", w[0], w[1], w[2]));
                let h = self.f64_to_half(s, t);
                self.def(v, h);
            }
            O::FAdd | O::FSub | O::FMul | O::FDiv | O::FMin | O::FMax => {
                let (a, b) = (self.val(a0)?, self.val(a1)?);
                let (fa, fb) = (self.half_to_f32(a, t), self.half_to_f32(b, t));
                let s = self.reg(Rc::B32);
                let ins = match node.op {
                    O::FAdd => "add.rn.f32",
                    O::FSub => "sub.rn.f32",
                    O::FMul => "mul.rn.f32",
                    O::FDiv => "div.rn.f32",
                    O::FMin => "min.f32",
                    _ => "max.f32",
                };
                self.op(format!("{ins} {s}, {fa}, {fb}"));
                let h = self.f32_to_half(s, t);
                self.def(v, h);
            }
            O::FSqrt | O::FFloor | O::FCeil | O::FTrunc | O::FNearest => {
                let a = self.val(a0)?;
                let fa = self.half_to_f32(a, t);
                let s = self.reg(Rc::B32);
                let ins = match node.op {
                    O::FSqrt => "sqrt.rn.f32",
                    O::FFloor => "cvt.rmi.f32.f32",
                    O::FCeil => "cvt.rpi.f32.f32",
                    O::FTrunc => "cvt.rzi.f32.f32",
                    _ => "cvt.rni.f32.f32",
                };
                self.op(format!("{ins} {s}, {fa}"));
                let h = self.f32_to_half(s, t);
                self.def(v, h);
            }
            O::FMath => {
                let op = MathOp::from_raw(node.subop).ok_or_else(|| self.err("bad MathOp"))?;
                let fast = node.subop & MathOp::FAST != 0 || self.cx.opts.fast_math;
                let x = self.val(a0)?;
                let x = self.half_to_f32(x, t);
                let y = if op.arity() == 2 {
                    let y = self.val(a1)?;
                    Some(self.half_to_f32(y, t))
                } else {
                    None
                };
                let s = if fast { self.fast_math(op, x, y) } else { self.precise_math(op, x, y) };
                let h = self.f32_to_half(s, t);
                self.def(v, h);
            }
            O::FCmp => {
                let st = self.ty_of(a0);
                let (a, b) = (self.val(a0)?, self.val(a1)?);
                let (fa, fb) = (self.half_to_f32(a, st), self.half_to_f32(b, st));
                let cc = match FloatCC::from_raw(node.subop).ok_or_else(|| self.err("bad FloatCC"))? {
                    FloatCC::Eq => "eq",
                    FloatCC::Ne => "neu",
                    FloatCC::Lt => "lt",
                    FloatCC::Le => "le",
                    FloatCC::Gt => "gt",
                    FloatCC::Ge => "ge",
                    FloatCC::Ord => "num",
                    FloatCC::Uno => "nan",
                };
                let r = self.defnew(v)?;
                self.op(format!("setp.{cc}.f32 {r}, {fa}, {fb}"));
            }
            O::FloatPromote => {
                // From a 16-bit float to f32 / f64 (exact).
                let st = self.ty_of(a0);
                let x = self.val(a0)?;
                let r = self.defnew(v)?;
                match (st, t) {
                    (Type::F16, Type::F64) => self.op(format!("cvt.f64.f16 {r}, {x}")),
                    (_, Type::F64) => {
                        let f = self.half_to_f32(x, st);
                        self.op(format!("cvt.f64.f32 {r}, {f}"));
                    }
                    (_, Type::F32) => {
                        let f = self.half_to_f32(x, st);
                        self.mov(r, f);
                    }
                    _ => return Err(self.err(format!("promote {st:?} to {t:?}"))),
                }
            }
            O::FloatDemote => {
                let st = self.ty_of(a0);
                let x = self.val(a0)?;
                let h = match st {
                    Type::F32 => self.f32_to_half(x, t),
                    Type::F64 => self.f64_to_half(x, t),
                    // f16 <-> bf16: through f32, which holds both exactly.
                    s if is_half(s) => {
                        let f = self.half_to_f32(x, s);
                        self.f32_to_half(f, t)
                    }
                    _ => return Err(self.err(format!("demote {st:?} to {t:?}"))),
                };
                self.def(v, h);
            }
            O::FloatFromIntS | O::FloatFromIntU => {
                let signed = node.op == O::FloatFromIntS;
                let st = self.ty_of(a0);
                let (x, ity) = if st == Type::I1 {
                    let p = self.val(a0)?;
                    (self.pred_to_int(p, Rc::B32, signed).to_string(), if signed { "s32" } else { "u32" })
                } else {
                    let x = self.clean_val(a0, signed)?;
                    (x, if signed { super::sty(st) } else { super::uty(st) })
                };
                let h = self.int_to_half(&x, ity, t);
                self.def(v, h);
            }
            O::FromFloatSatS | O::FromFloatSatU | O::FromFloatTruncS | O::FromFloatTruncU => {
                let signed = matches!(node.op, O::FromFloatSatS | O::FromFloatTruncS);
                let st = self.ty_of(a0);
                let x = self.val(a0)?;
                let f = self.half_to_f32(x, st);
                let r = self.defnew(v)?;
                self.float_to_int(r, f, "f32", t, signed)?;
            }
            O::Gpu => return self.gpu_half(v, node),
            O::AtomicLoad | O::AtomicStore | O::AtomicRmw | O::AtomicCas => {
                return Err(self.err(format!("{t:?} atomics are not supported on nvptx; use i16 and bitcast")));
            }
            // Constants, loads, stores, selects, bitcasts and calls move the bits as `.b16`.
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// A warp operation on a 16-bit float. Shuffles and broadcasts move the bits in a 32-bit
    /// register; reductions and scans add, or compare, in `f32` and round once at the end.
    fn gpu_half(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<bool, PtxError> {
        use GpuOp as G;
        let op = GpuOp::from_raw(node.subop).ok_or_else(|| self.err("bad GpuOp"))?;
        let arith = matches!(
            op,
            G::ReduceAdd | G::ReduceMin | G::ReduceMax | G::QuadReduceAdd | G::QuadReduceMin | G::QuadReduceMax | G::ScanInclAdd | G::ScanExclAdd
        );
        let t = node.ty;
        let a0 = ir::Value(node.args[0]);
        let x = self.val(a0)?;
        let wide = if arith {
            self.half_to_f32(x, t)
        } else {
            let w = self.reg(Rc::B32);
            self.op(format!("cvt.u32.u16 {w}, {x}"));
            w
        };
        // Lower the 32-bit form with the operand and result retyped, then put them back.
        let wt = if arith { Type::F32 } else { Type::I32 };
        let mut n2 = *node;
        n2.ty = wt;
        self.def(a0, wide);
        let prev = self.ty_over.insert(a0.0, wt);
        self.ty_over.insert(v.0, wt);
        let res = self.gpu(v, &n2);
        self.def(a0, x);
        match prev {
            Some(p) => self.ty_over.insert(a0.0, p),
            None => self.ty_over.remove(&a0.0),
        };
        self.ty_over.remove(&v.0);
        res?;
        let r = self.val(v)?;
        let h = if arith {
            self.f32_to_half(r, t)
        } else {
            let h = self.reg(Rc::B16);
            self.op(format!("cvt.u16.u32 {h}, {r}"));
            h
        };
        self.def(v, h);
        Ok(true)
    }
}
