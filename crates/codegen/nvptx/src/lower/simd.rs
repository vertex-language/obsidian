//! Portable SIMD (`v32`, `v64`, `v128`) on PTX, which has no vector ALU: each vector is one,
//! two or four `.b32` words (`%rq`), and lane operations work on the words.
//!
//! - 32-bit lanes are the words themselves; 64-bit lanes are word pairs (`mov.b64 %rd,
//!   {lo, hi}`); 16-bit lanes are word halves; 8-bit lanes are taken out with `bfe` and put
//!   back with `bfi`.
//! - `f16` lanes add, subtract, multiply and fuse two at a time (`add.rn.f16x2`). `bf16`
//!   lanes go through `f32`, like scalar `bf16`.
//! - Loads and stores use `ld.v4` / `ld.v2` when the address is aligned to the vector, and
//!   words, halves or bytes otherwise.
//! - Reductions run from lane 0 upwards, as on AIR.

use alloc::format;
use alloc::string::ToString;
use alloc::string::String;
use alloc::vec::Vec;

use obsidian_ir as ir;
use obsidian_ir::{MemSpace, Opcode, SimdLane, Type};

use super::{bits, is_vec, rc_of, Fx, Rc, Reg};
use crate::PtxError;

/// The width of one lane in bits.
fn lane_bits(lane: SimdLane) -> u32 {
    bits(lane.elem_type())
}

impl Fx<'_, '_> {
    fn lane_of(&self, node: &ir::InstNode) -> Result<SimdLane, PtxError> {
        SimdLane::from_raw(node.subop & 0x7f).ok_or_else(|| self.err("bad SimdLane"))
    }

    /// Lane `k` of vector `x` in a register of the lane type's class.
    fn lane_get(&mut self, x: Reg, lane: SimdLane, k: u32) -> Reg {
        match lane_bits(lane) {
            64 => {
                let r = self.reg(Rc::B64);
                self.op(format!("mov.b64 {r}, {{{}, {}}}", x.word(2 * k), x.word(2 * k + 1)));
                r
            }
            32 => {
                let r = self.reg(Rc::B32);
                self.op(format!("mov.b32 {r}, {}", x.word(k)));
                r
            }
            16 => {
                let (lo, hi) = (self.reg(Rc::B16), self.reg(Rc::B16));
                self.op(format!("mov.b32 {{{lo}, {hi}}}, {}", x.word(k / 2)));
                if k % 2 == 0 { lo } else { hi }
            }
            _ => {
                let (w, r) = (self.reg(Rc::B32), self.reg(Rc::B16));
                self.op(format!("bfe.u32 {w}, {}, {}, 8", x.word(k / 4), 8 * (k % 4)));
                self.op(format!("cvt.u16.u32 {r}, {w}"));
                r
            }
        }
    }

    /// Writes `vals` (one register per lane) into vector `out`.
    fn lanes_pack(&mut self, out: Reg, lane: SimdLane, vals: &[Reg]) {
        match lane_bits(lane) {
            64 => {
                for (k, x) in vals.iter().enumerate() {
                    let k = k as u32;
                    self.op(format!("mov.b64 {{{}, {}}}, {x}", out.word(2 * k), out.word(2 * k + 1)));
                }
            }
            32 => {
                for (k, x) in vals.iter().enumerate() {
                    self.op(format!("mov.b32 {}, {x}", out.word(k as u32)));
                }
            }
            16 => {
                for (j, pair) in vals.chunks(2).enumerate() {
                    self.op(format!("mov.b32 {}, {{{}, {}}}", out.word(j as u32), pair[0], pair[1]));
                }
            }
            _ => {
                for (j, quad) in vals.chunks(4).enumerate() {
                    let w = out.word(j as u32);
                    self.op(format!("cvt.u32.u16 {w}, {}", quad[0]));
                    for (i, b) in quad.iter().enumerate().skip(1) {
                        let t = self.reg(Rc::B32);
                        self.op(format!("cvt.u32.u16 {t}, {b}"));
                        self.op(format!("bfi.b32 {w}, {t}, {w}, {}, 8", 8 * i));
                    }
                }
            }
        }
    }

    /// Lane `k` of `out` (a copy of the input already) set to `x`.
    fn lane_set(&mut self, out: Reg, lane: SimdLane, k: u32, x: Reg) {
        match lane_bits(lane) {
            64 => self.op(format!("mov.b64 {{{}, {}}}, {x}", out.word(2 * k), out.word(2 * k + 1))),
            32 => self.op(format!("mov.b32 {}, {x}", out.word(k))),
            16 => {
                let (lo, hi) = (self.reg(Rc::B16), self.reg(Rc::B16));
                let w = out.word(k / 2);
                self.op(format!("mov.b32 {{{lo}, {hi}}}, {w}"));
                if k % 2 == 0 {
                    self.op(format!("mov.b32 {w}, {{{x}, {hi}}}"));
                } else {
                    self.op(format!("mov.b32 {w}, {{{lo}, {x}}}"));
                }
            }
            _ => {
                let t = self.reg(Rc::B32);
                let w = out.word(k / 4);
                self.op(format!("cvt.u32.u16 {t}, {x}"));
                self.op(format!("bfi.b32 {w}, {t}, {w}, {}, 8", 8 * (k % 4)));
            }
        }
    }

    /// One lane of a lane-wise `add` / `sub` / `mul` / `fma` (`c` only for `fma`).
    fn lane_arith(&mut self, op: Opcode, elem: Type, a: Reg, b: Reg, c: Option<Reg>) -> Reg {
        if elem == Type::Bf16 {
            let fa = self.half_to_f32(a, elem);
            let fb = self.half_to_f32(b, elem);
            if let Some(c) = c {
                let fc = self.half_to_f32(c, elem);
                let d: Vec<Reg> = [fa, fb, fc]
                    .into_iter()
                    .map(|x| {
                        let d = self.reg(Rc::B64);
                        self.op(format!("cvt.f64.f32 {d}, {x}"));
                        d
                    })
                    .collect();
                let s = self.reg(Rc::B64);
                self.op(format!("fma.rn.f64 {s}, {}, {}, {}", d[0], d[1], d[2]));
                return self.f64_to_half(s, elem);
            }
            let s = self.reg(Rc::B32);
            let n = match op {
                Opcode::V128Add => "add",
                Opcode::V128Sub => "sub",
                _ => "mul",
            };
            self.op(format!("{n}.rn.f32 {s}, {fa}, {fb}"));
            return self.f32_to_half(s, elem);
        }
        let r = self.reg(rc_of(elem).unwrap());
        let (ity, fty) = match elem {
            Type::I8 | Type::I16 => ("s16", None),
            Type::I32 => ("s32", None),
            Type::I64 => ("s64", None),
            Type::F16 => ("", Some("f16")),
            Type::F32 => ("", Some("f32")),
            _ => ("", Some("f64")),
        };
        match (op, fty, c) {
            (_, Some(ft), Some(c)) => self.op(format!("fma.rn.{ft} {r}, {a}, {b}, {c}")),
            (_, None, Some(c)) => self.op(format!("mad.lo.{ity} {r}, {a}, {b}, {c}")),
            (Opcode::V128Add, Some(ft), _) => self.op(format!("add.rn.{ft} {r}, {a}, {b}")),
            (Opcode::V128Sub, Some(ft), _) => self.op(format!("sub.rn.{ft} {r}, {a}, {b}")),
            (_, Some(ft), _) => self.op(format!("mul.rn.{ft} {r}, {a}, {b}")),
            (Opcode::V128Add, None, _) => self.op(format!("add.{ity} {r}, {a}, {b}")),
            (Opcode::V128Sub, None, _) => self.op(format!("sub.{ity} {r}, {a}, {b}")),
            _ => self.op(format!("mul.lo.{ity} {r}, {a}, {b}")),
        }
        r
    }

    /// `min` / `max` of two lanes; `signed` for integer lanes.
    fn lane_minmax(&mut self, max: bool, elem: Type, signed: bool, a: Reg, b: Reg) -> Reg {
        let op = if max { "max" } else { "min" };
        match elem {
            Type::F16 | Type::Bf16 => {
                let (fa, fb) = (self.half_to_f32(a, elem), self.half_to_f32(b, elem));
                let s = self.reg(Rc::B32);
                self.op(format!("{op}.f32 {s}, {fa}, {fb}"));
                // Exact: the result is one of the inputs.
                self.f32_to_half(s, elem)
            }
            Type::F32 | Type::F64 => {
                let r = self.reg(rc_of(elem).unwrap());
                self.op(format!("{op}.{} {r}, {a}, {b}", super::fty(elem)));
                r
            }
            _ => {
                let (a, b) = if elem == Type::I8 {
                    (self.clean(a.to_string(), elem, signed), self.clean(b.to_string(), elem, signed))
                } else {
                    (a.to_string(), b.to_string())
                };
                let r = self.reg(rc_of(elem).unwrap());
                let ty = if signed { super::sty(elem) } else { super::uty(elem) };
                self.op(format!("{op}.{ty} {r}, {a}, {b}"));
                r
            }
        }
    }

    /// A vector load: `ld.v4` / `ld.v2` when aligned, else words, halves or bytes.
    fn vec_load(&mut self, r: Reg, qual: &str, p: Reg, off: i64, align: u32) {
        let n = r.c.words();
        let bytes = 4 * n;
        if n == 1 || align >= bytes {
            let v = if n == 1 { String::new() } else { format!(".v{n}") };
            self.op(format!("ld{qual}{v}.b32 {r}, {}", Self::addr(p, off)));
        } else if align >= 4 {
            for i in 0..n {
                self.op(format!("ld{qual}.b32 {}, {}", r.word(i), Self::addr(p, off + 4 * i64::from(i))));
            }
        } else if align == 2 {
            for i in 0..n {
                let (lo, hi) = (self.reg(Rc::B16), self.reg(Rc::B16));
                self.op(format!("ld{qual}.b16 {lo}, {}", Self::addr(p, off + 4 * i64::from(i))));
                self.op(format!("ld{qual}.b16 {hi}, {}", Self::addr(p, off + 4 * i64::from(i) + 2)));
                self.op(format!("mov.b32 {}, {{{lo}, {hi}}}", r.word(i)));
            }
        } else {
            let mut vals = Vec::new();
            for b in 0..bytes {
                let x = self.reg(Rc::B16);
                self.op(format!("ld{qual}.u8 {x}, {}", Self::addr(p, off + i64::from(b))));
                vals.push(x);
            }
            self.lanes_pack(r, SimdLane::I8x16, &vals);
        }
    }

    fn vec_store(&mut self, x: Reg, qual: &str, p: Reg, off: i64, align: u32) {
        let n = x.c.words();
        let bytes = 4 * n;
        if n == 1 || align >= bytes {
            let v = if n == 1 { String::new() } else { format!(".v{n}") };
            self.op(format!("st{qual}{v}.b32 {}, {x}", Self::addr(p, off)));
        } else if align >= 4 {
            for i in 0..n {
                self.op(format!("st{qual}.b32 {}, {}", Self::addr(p, off + 4 * i64::from(i)), x.word(i)));
            }
        } else if align == 2 {
            for i in 0..n {
                let (lo, hi) = (self.reg(Rc::B16), self.reg(Rc::B16));
                self.op(format!("mov.b32 {{{lo}, {hi}}}, {}", x.word(i)));
                self.op(format!("st{qual}.b16 {}, {lo}", Self::addr(p, off + 4 * i64::from(i))));
                self.op(format!("st{qual}.b16 {}, {hi}", Self::addr(p, off + 4 * i64::from(i) + 2)));
            }
        } else {
            for b in 0..bytes {
                let v = self.lane_get(x, SimdLane::I8x16, b);
                self.op(format!("st{qual}.u8 {}, {v}", Self::addr(p, off + i64::from(b))));
            }
        }
    }

    /// Lowers `node` if it is a vector operation or moves a vector; `false` leaves it to `inst`.
    pub(super) fn vec_inst(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<bool, PtxError> {
        use Opcode as O;
        let t = node.ty;
        let a0 = ir::Value(node.args[0]);
        let a1 = ir::Value(node.args[1]);
        let simd = matches!(
            node.op,
            O::V128Splat
                | O::V128ExtractLane
                | O::V128ReplaceLane
                | O::V128Shuffle
                | O::V128Swizzle
                | O::V128Add
                | O::V128Sub
                | O::V128Mul
                | O::V128Fma
                | O::V128Bitselect
                | O::V128Bitmask
                | O::V128ReduceAdd
                | O::V128ReduceMin
                | O::V128ReduceMax
        );
        let moves_vec = match node.op {
            O::Load | O::Store | O::Select => is_vec(t),
            O::Bitcast => is_vec(t) || is_vec(self.ty_of(a0)),
            O::AtomicLoad | O::AtomicStore | O::AtomicRmw | O::AtomicCas => is_vec(t),
            _ => false,
        };
        if !simd && !moves_vec {
            return Ok(false);
        }
        match node.op {
            O::Load => {
                let pv = a0;
                let p = self.val(pv)?;
                let space = self.space(pv);
                let vol = node.is_volatile();
                let qual = format!(
                    "{}{}{}",
                    if vol { ".volatile" } else { "" },
                    Self::ss(space),
                    if space == MemSpace::Const && !vol { ".nc" } else { "" }
                );
                let r = self.defnew(v)?;
                let align = node.explicit_align().unwrap_or(bits(t) / 8);
                self.vec_load(r, &qual, p, i64::from(node.aux16), align);
            }
            O::Store => {
                let p = self.val(a0)?;
                let space = self.space(a0);
                let qual = format!("{}{}", if node.is_volatile() { ".volatile" } else { "" }, Self::ss(space));
                let x = self.val(a1)?;
                let align = node.explicit_align().unwrap_or(bits(t) / 8);
                self.vec_store(x, &qual, p, i64::from(node.aux16), align);
            }
            O::Select => {
                let c = self.val(self.func.aux_value(node))?;
                let (x, y) = (self.val(a0)?, self.val(a1)?);
                let r = self.defnew(v)?;
                for i in 0..r.c.words() {
                    self.op(format!("selp.b32 {}, {}, {}, {c}", r.word(i), x.word(i), y.word(i)));
                }
            }
            O::Bitcast => {
                let st = self.ty_of(a0);
                let x = self.val(a0)?;
                if bits(st) != bits(t) {
                    return Err(self.err(format!("bitcast {st:?} to {t:?}: the sizes differ")));
                }
                let r = self.defnew(v)?;
                match (is_vec(st), is_vec(t)) {
                    (true, true) => self.mov(r, x),
                    (false, true) => match st {
                        Type::Ptr => {
                            let g = self.generic(a0)?;
                            self.op(format!("mov.b64 {{{}, {}}}, {g}", r.word(0), r.word(1)));
                        }
                        Type::I64 | Type::F64 => self.op(format!("mov.b64 {{{}, {}}}, {x}", r.word(0), r.word(1))),
                        Type::I32 | Type::F32 => self.op(format!("mov.b32 {}, {x}", r.word(0))),
                        _ => return Err(self.err(format!("bitcast {st:?} to {t:?}"))),
                    },
                    (true, false) => match t {
                        Type::I64 | Type::F64 => self.op(format!("mov.b64 {r}, {{{}, {}}}", x.word(0), x.word(1))),
                        Type::I32 | Type::F32 => self.op(format!("mov.b32 {r}, {}", x.word(0))),
                        _ => return Err(self.err(format!("bitcast {st:?} to {t:?}"))),
                    },
                    _ => unreachable!(),
                }
            }
            O::AtomicLoad | O::AtomicStore | O::AtomicRmw | O::AtomicCas => {
                return Err(self.err("vector atomics are not supported on nvptx"));
            }
            O::V128Splat => {
                let lane = self.lane_of(node)?;
                let x = self.val(a0)?;
                let r = self.reg_for(lane.vec_type())?;
                self.def(v, r);
                let n = r.c.words();
                match lane_bits(lane) {
                    64 => {
                        for k in 0..n / 2 {
                            self.op(format!("mov.b64 {{{}, {}}}, {x}", r.word(2 * k), r.word(2 * k + 1)));
                        }
                    }
                    32 => {
                        for k in 0..n {
                            self.op(format!("mov.b32 {}, {x}", r.word(k)));
                        }
                    }
                    16 => {
                        for k in 0..n {
                            self.op(format!("mov.b32 {}, {{{x}, {x}}}", r.word(k)));
                        }
                    }
                    _ => {
                        let w = r.word(0);
                        self.op(format!("cvt.u32.u16 {w}, {x}"));
                        self.op(format!("and.b32 {w}, {w}, 255"));
                        self.op(format!("mul.lo.u32 {w}, {w}, 16843009"));
                        for k in 1..n {
                            self.op(format!("mov.b32 {}, {w}", r.word(k)));
                        }
                    }
                }
            }
            O::V128ExtractLane => {
                let lane = self.lane_of(node)?;
                let x = self.val(a0)?;
                let k = u32::from(node.aux16 as u16);
                let l = self.lane_get(x, lane, k);
                self.def(v, l);
            }
            O::V128ReplaceLane => {
                let lane = self.lane_of(node)?;
                let (x, y) = (self.val(a0)?, self.val(a1)?);
                let k = u32::from(node.aux16 as u16);
                let r = self.reg_for(lane.vec_type())?;
                self.def(v, r);
                self.mov(r, x);
                self.lane_set(r, lane, k, y);
            }
            O::V128Add | O::V128Sub | O::V128Mul | O::V128Fma => {
                let lane = self.lane_of(node)?;
                let elem = lane.elem_type();
                let (a, b) = (self.val(a0)?, self.val(a1)?);
                let c = if node.op == O::V128Fma { Some(self.val(self.func.aux_value(node))?) } else { None };
                let r = self.reg_for(lane.vec_type())?;
                self.def(v, r);
                if elem == Type::F16 {
                    // Two lanes per instruction.
                    for i in 0..r.c.words() {
                        let (w, x, y) = (r.word(i), a.word(i), b.word(i));
                        match (node.op, c) {
                            (_, Some(c)) => self.op(format!("fma.rn.f16x2 {w}, {x}, {y}, {}", c.word(i))),
                            (O::V128Add, _) => self.op(format!("add.rn.f16x2 {w}, {x}, {y}")),
                            (O::V128Sub, _) => self.op(format!("sub.rn.f16x2 {w}, {x}, {y}")),
                            _ => self.op(format!("mul.rn.f16x2 {w}, {x}, {y}")),
                        }
                    }
                    return Ok(true);
                }
                let count = bits(lane.vec_type()) / lane_bits(lane);
                let mut vals = Vec::new();
                for k in 0..count {
                    let (x, y) = (self.lane_get(a, lane, k), self.lane_get(b, lane, k));
                    let z = match c {
                        Some(c) => Some(self.lane_get(c, lane, k)),
                        None => None,
                    };
                    vals.push(self.lane_arith(node.op, elem, x, y, z));
                }
                self.lanes_pack(r, lane, &vals);
            }
            O::V128Bitselect => {
                let (a, b) = (self.val(a0)?, self.val(a1)?);
                let m = self.val(self.func.aux_value(node))?;
                let r = self.defnew(v)?;
                // (a & m) | (b & ~m): lop3 with a = 0xF0, b = 0xCC, m = 0xAA.
                for i in 0..r.c.words() {
                    self.op(format!("lop3.b32 {}, {}, {}, {}, 0xE4", r.word(i), a.word(i), b.word(i), m.word(i)));
                }
            }
            O::V128Bitmask => {
                let lane = self.lane_of(node)?;
                let x = self.val(a0)?;
                let lb = lane_bits(lane);
                let count = bits(lane.vec_type()) / lb;
                let r = self.defnew(v)?;
                self.op(format!("mov.b32 {r}, 0"));
                for k in 0..count {
                    // The lane's top bit.
                    let top = (k + 1) * lb - 1;
                    let (w, pos) = (top / 32, top % 32);
                    let t = self.reg(Rc::B32);
                    self.op(format!("bfe.u32 {t}, {}, {pos}, 1", x.word(w)));
                    if k > 0 {
                        self.op(format!("shl.b32 {t}, {t}, {k}"));
                    }
                    self.op(format!("or.b32 {r}, {r}, {t}"));
                }
            }
            O::V128ReduceAdd | O::V128ReduceMin | O::V128ReduceMax => {
                let lane = self.lane_of(node)?;
                let elem = lane.elem_type();
                let signed = node.subop & 0x80 != 0;
                let x = self.val(a0)?;
                let count = bits(lane.vec_type()) / lane_bits(lane);
                let mut acc = self.lane_get(x, lane, 0);
                for k in 1..count {
                    let e = self.lane_get(x, lane, k);
                    acc = match node.op {
                        O::V128ReduceAdd => self.lane_arith(O::V128Add, elem, acc, e, None),
                        op => self.lane_minmax(op == O::V128ReduceMax, elem, signed, acc, e),
                    };
                }
                self.def(v, acc);
            }
            O::V128Shuffle => {
                let vt = t;
                let r = self.reg_for(vt)?;
                self.def(v, r);
                let (a, b) = (self.val(a0)?, self.val(a1)?);
                let n = r.c.words();
                let count = 4 * n as usize;
                let at = node.aux16 as u16 as usize;
                let pool = |k: usize| self.func.const_pool.get(at + k).copied().unwrap_or(0).to_le_bytes();
                let idx: Vec<usize> = pool(0).iter().chain(pool(1).iter()).take(count).map(|&x| usize::from(x) % (2 * count)).collect();
                // Source word `s` of a ++ b.
                let src = |s: usize| if s < n as usize { a.word(s as u32) } else { b.word((s - n as usize) as u32) };
                for j in 0..n as usize {
                    let bytes = &idx[4 * j..4 * j + 4];
                    let mut words: Vec<usize> = Vec::new();
                    for &i in bytes {
                        if !words.contains(&(i / 4)) {
                            words.push(i / 4);
                        }
                    }
                    let w = r.word(j as u32);
                    // The first two source words with one prmt, then each further word merged in.
                    let (s0, s1) = (words[0], *words.get(1).unwrap_or(&words[0]));
                    let mut sel = 0u32;
                    for (k, &i) in bytes.iter().enumerate() {
                        let nib = if i / 4 == s0 {
                            i % 4
                        } else if i / 4 == s1 {
                            4 + i % 4
                        } else {
                            0
                        };
                        sel |= (nib as u32) << (4 * k);
                    }
                    self.op(format!("prmt.b32 {w}, {}, {}, {sel:#06x}", src(s0), src(s1)));
                    for &s in words.iter().skip(2) {
                        let mut sel = 0u32;
                        for (k, &i) in bytes.iter().enumerate() {
                            let nib = if i / 4 == s { 4 + i % 4 } else { k };
                            sel |= (nib as u32) << (4 * k);
                        }
                        self.op(format!("prmt.b32 {w}, {w}, {}, {sel:#06x}", src(s)));
                    }
                }
            }
            O::V128Swizzle => {
                let (tab, ix) = (self.val(a0)?, self.val(a1)?);
                let r = self.reg_for(t)?;
                self.def(v, r);
                let n = r.c.words();
                let count = 4 * n;
                let mut vals = Vec::new();
                for i in 0..count {
                    let (k, sel, p) = (self.reg(Rc::B32), self.reg(Rc::B32), self.reg(Rc::Pred));
                    self.op(format!("bfe.u32 {k}, {}, {}, 8", ix.word(i / 4), 8 * (i % 4)));
                    self.op(format!("setp.lt.u32 {p}, {k}, {count}"));
                    self.op(format!("and.b32 {sel}, {k}, 7"));
                    let byte = self.reg(Rc::B32);
                    match n {
                        1 => self.op(format!("prmt.b32 {byte}, {}, {}, {sel}", tab.word(0), tab.word(0))),
                        2 => self.op(format!("prmt.b32 {byte}, {}, {}, {sel}", tab.word(0), tab.word(1))),
                        _ => {
                            let (lo, hi, up) = (self.reg(Rc::B32), self.reg(Rc::B32), self.reg(Rc::Pred));
                            self.op(format!("prmt.b32 {lo}, {}, {}, {sel}", tab.word(0), tab.word(1)));
                            self.op(format!("prmt.b32 {hi}, {}, {}, {sel}", tab.word(2), tab.word(3)));
                            self.op(format!("setp.ge.u32 {up}, {k}, 8"));
                            self.op(format!("selp.b32 {byte}, {hi}, {lo}, {up}"));
                        }
                    }
                    self.op(format!("selp.b32 {byte}, {byte}, 0, {p}"));
                    let b16 = self.reg(Rc::B16);
                    self.op(format!("cvt.u16.u32 {b16}, {byte}"));
                    vals.push(b16);
                }
                self.lanes_pack(r, SimdLane::I8x16, &vals);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}
