//! Integer arithmetic, comparisons, casts, shifts, bit counts, saturating/overflow/carry ops for PTX.

use alloc::format;
use alloc::string::ToString;

use obsidian_gpu::SymSpace;
use obsidian_ir as ir;
use obsidian_ir::{IntCC, MemSpace, Opcode, SymKind, Type};

use crate::PtxError;
use super::{bits, bty, fty, rc_of, sty, uty, Fx, Rc, Reg};

impl Fx<'_, '_> {
    pub fn widen64(&mut self, r: Reg, t: Type, signed: bool) -> Reg {
        match t {
            Type::I64 | Type::Ptr => r,
            Type::I1 => self.pred_to_int(r, Rc::B64, false),
            Type::I32 => {
                let o = self.reg(Rc::B64);
                self.op(format!("cvt.{0}64.{0}32 {o}, {r}", if signed { "s" } else { "u" }));
                o
            }
            _ => {
                let c = self.clean(r.to_string(), t, signed);
                let o = self.reg(Rc::B64);
                self.op(format!("cvt.{0}64.{0}16 {o}, {c}", if signed { "s" } else { "u" }));
                o
            }
        }
    }

    /// Writes the low bits of `.b64` register `x` into `r` (of type `t`).
    pub(super) fn narrow_from64(&mut self, r: Reg, x: Reg, t: Type) {
        match t {
            Type::I64 | Type::Ptr => self.mov(r, x),
            Type::I32 => self.op(format!("cvt.u32.u64 {r}, {x}")),
            Type::I8 | Type::I16 => self.op(format!("cvt.u16.u64 {r}, {x}")),
            _ => {
                let o = self.reg(Rc::B64);
                self.op(format!("and.b64 {o}, {x}, 1"));
                self.op(format!("setp.ne.b64 {r}, {o}, 0"));
            }
        }
    }

    pub(super) fn ptr_sym(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), PtxError> {
        let sym = node.args[0] as usize;
        let off = node.args[1] as i32;
        let raw = self.reg(Rc::B64);
        let from = match obsidian_gpu::sym_space(self.cx.ir, ir::Sym(sym as u32)) {
            SymSpace::Data(s) => {
                let name = self.cx.data_name(sym);
                self.op(format!("mov.u64 {raw}, {name}"));
                s
            }
            SymSpace::Function => {
                let SymKind::Function(fi) = self.cx.ir.symbols[sym].1 else {
                    return Err(self.err("address of an extern function"));
                };
                let name = self.cx.fn_names[fi].clone();
                self.op(format!("mov.u64 {raw}, {name}"));
                MemSpace::Generic
            }
            SymSpace::Tls => return Err(self.err("thread-local data on a GPU")),
        };
        let p = if off != 0 {
            let o = self.reg(Rc::B64);
            self.op(format!("add.s64 {o}, {raw}, {off}"));
            o
        } else {
            raw
        };
        let to = self.space(v);
        let c = self.convert_ptr(p, from, to);
        self.def(v, c);
        Ok(())
    }

    pub(super) fn int_binop(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), PtxError> {
        use Opcode as O;
        let t = node.ty;
        let a = self.val(ir::Value(node.args[0]))?;
        let b = self.rhs(node)?;
        let r = self.defnew(v)?;
        if t == Type::I1 {
            let b = if node.has_inline_imm1() {
                let p = self.reg(Rc::Pred);
                self.op(format!("mov.pred {p}, {}", -(node.inline_imm1() & 1)));
                p.to_string()
            } else {
                b
            };
            let op = match node.op {
                O::And | O::Mul => "and",
                O::Or => "or",
                _ => "xor", // add and sub are xor mod 2
            };
            self.op(format!("{op}.pred {r}, {a}, {b}"));
            return Ok(());
        }
        let s = match node.op {
            O::Add => format!("add.{} {r}, {a}, {b}", sty(t)),
            O::Sub => format!("sub.{} {r}, {a}, {b}", sty(t)),
            O::Mul => format!("mul.lo.{} {r}, {a}, {b}", sty(t)),
            O::And => format!("and.{} {r}, {a}, {b}", bty(t)),
            O::Or => format!("or.{} {r}, {a}, {b}", bty(t)),
            _ => format!("xor.{} {r}, {a}, {b}", bty(t)),
        };
        self.op(s);
        Ok(())
    }

    pub(super) fn icmp(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), PtxError> {
        let a0 = ir::Value(node.args[0]);
        let t = self.ty_of(a0);
        let cc = IntCC::from_raw(node.subop).ok_or_else(|| self.err("bad IntCC"))?;
        let signed = matches!(cc, IntCC::Slt | IntCC::Sle | IntCC::Sgt | IntCC::Sge);
        let (op, ty) = match cc {
            IntCC::Eq => ("eq", "b"),
            IntCC::Ne => ("ne", "b"),
            IntCC::Slt => ("lt", "s"),
            IntCC::Sle => ("le", "s"),
            IntCC::Sgt => ("gt", "s"),
            IntCC::Sge => ("ge", "s"),
            IntCC::Ult => ("lt", "u"),
            IntCC::Ule => ("le", "u"),
            IntCC::Ugt => ("gt", "u"),
            IntCC::Uge => ("ge", "u"),
        };
        let rhs_imm = node.has_inline_imm1().then(|| i64::from(node.inline_imm1()));
        let r = self.defnew(v)?;
        match t {
            Type::I1 => {
                let a = self.val(a0)?;
                let ai = self.pred_to_int(a, Rc::B32, signed);
                let bi = match rhs_imm {
                    Some(i) => (if signed { -(i & 1) } else { i & 1 }).to_string(),
                    None => {
                        let b = self.val(ir::Value(node.args[1]))?;
                        self.pred_to_int(b, Rc::B32, signed).to_string()
                    }
                };
                self.op(format!("setp.{op}.{}32 {r}, {ai}, {bi}", if ty == "b" { "b" } else { ty }));
            }
            Type::Ptr => {
                let a1 = ir::Value(node.args[1]);
                let (a, b) = match rhs_imm {
                    Some(i) => (self.generic(a0)?.to_string(), i.to_string()),
                    None if self.space(a0) == self.space(a1) => (self.val(a0)?.to_string(), self.val(a1)?.to_string()),
                    None => (self.generic(a0)?.to_string(), self.generic(a1)?.to_string()),
                };
                self.op(format!("setp.{op}.{}64 {r}, {a}, {b}", if ty == "b" { "b" } else { ty }));
            }
            _ => {
                let a = self.clean_val(a0, signed)?;
                let b = match rhs_imm {
                    Some(i) => {
                        let s = Self::imm(t, i);
                        self.clean(s, t, signed)
                    }
                    None => self.clean_val(ir::Value(node.args[1]), signed)?,
                };
                let w = if t == Type::I8 { 16 } else { bits(t) };
                self.op(format!("setp.{op}.{ty}{w} {r}, {a}, {b}"));
            }
        }
        Ok(())
    }

    pub(super) fn int_cast(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), PtxError> {
        use Opcode as O;
        let a0 = ir::Value(node.args[0]);
        let src = self.ty_of(a0);
        let t = node.ty;
        let x = self.val(a0)?;
        let r = self.defnew(v)?;
        if node.op == O::Trunc {
            if t.is_float() {
                // `f32.trunc` spelled as Trunc on a float type: round toward zero.
                let ft = fty(t);
                self.op(format!("cvt.rzi.{ft}.{ft} {r}, {x}"));
                return Ok(());
            }
            match t {
                Type::I1 => {
                    let one = self.reg(rc_of(src).unwrap());
                    self.op(format!("and.{} {one}, {x}, 1", bty(src)));
                    self.op(format!("setp.ne.{} {r}, {one}, 0", bty(src)));
                }
                _ if rc_of(t) == rc_of(src) => self.mov(r, x),
                Type::I8 | Type::I16 => self.op(format!("cvt.u16.{} {r}, {x}", uty(src))),
                _ => self.op(format!("cvt.u32.u64 {r}, {x}")),
            }
            return Ok(());
        }
        let signed = node.op == O::ExtS;
        if src == Type::I1 {
            let one = if signed { "-1" } else { "1" };
            self.op(format!("selp.{} {r}, {one}, 0, {x}", bty(t)));
            return Ok(());
        }
        let c = self.clean(x.to_string(), src, signed);
        let k = if signed { "s" } else { "u" };
        let sw = if src == Type::I8 { 16 } else { bits(src) };
        if rc_of(t) == rc_of(src) {
            self.op(format!("mov.{} {r}, {c}", bty(t)));
        } else {
            self.op(format!("cvt.{k}{}.{k}{sw} {r}, {c}", bits(t)));
        }
        Ok(())
    }

    pub(super) fn shift(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), PtxError> {
        use Opcode as O;
        let t = node.ty;
        if t == Type::I1 {
            // Every shift amount is 0 modulo 1.
            let a = self.val(ir::Value(node.args[0]))?;
            let r = self.defnew(v)?;
            self.mov(r, a);
            return Ok(());
        }
        let w = i64::from(bits(t));
        // The amount, taken modulo the width, as a .u32 operand.
        let amt = if node.has_inline_imm1() {
            (i64::from(node.inline_imm1()) & (w - 1)).to_string()
        } else {
            let av = ir::Value(node.args[1]);
            match self.func.const_bits(av) {
                Some(c) => ((c as i64) & (w - 1)).to_string(),
                None => {
                    let a = self.val(av)?.to_string();
                    let a32 = self.to_u32(&a, self.ty_of(av));
                    let m = self.reg(Rc::B32);
                    self.op(format!("and.b32 {m}, {a32}, {}", w - 1));
                    m.to_string()
                }
            }
        };
        let a = self.val(ir::Value(node.args[0]))?;
        let bt = bty(t);
        match node.op {
            O::Shl => {
                let r = self.defnew(v)?;
                self.op(format!("shl.{bt} {r}, {a}, {amt}"));
            }
            O::ShrU => {
                let c = self.clean(a.to_string(), t, false);
                let r = self.defnew(v)?;
                self.op(format!("shr.{} {r}, {c}, {amt}", uty(t)));
            }
            O::ShrS => {
                let c = self.clean(a.to_string(), t, true);
                let r = self.defnew(v)?;
                self.op(format!("shr.{} {r}, {c}, {amt}", sty(t)));
            }
            _ => {
                let left = node.op == O::Rotl;
                let r = self.defnew(v)?;
                if t == Type::I32 {
                    let dir = if left { "l" } else { "r" };
                    self.op(format!("shf.{dir}.wrap.b32 {r}, {a}, {a}, {amt}"));
                } else {
                    // (a << n) | (a >> (w - n)), with both amounts modulo w.
                    let c = self.clean(a.to_string(), t, false);
                    let inv = match amt.parse::<i64>() {
                        Ok(n) => ((w - n) & (w - 1)).to_string(),
                        Err(_) => {
                            let inv = self.reg(Rc::B32);
                            self.op(format!("sub.s32 {inv}, {w}, {amt}"));
                            self.op(format!("and.b32 {inv}, {inv}, {}", w - 1));
                            inv.to_string()
                        }
                    };
                    let (l, rr) = if left { (amt.clone(), inv) } else { (inv, amt.clone()) };
                    let hi = self.reg(rc_of(t).unwrap());
                    let lo = self.reg(rc_of(t).unwrap());
                    self.op(format!("shl.{bt} {hi}, {c}, {l}"));
                    self.op(format!("shr.{} {lo}, {c}, {rr}", uty(t)));
                    self.op(format!("or.{bt} {r}, {hi}, {lo}"));
                }
            }
        }
        Ok(())
    }

    pub(super) fn funnel(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), PtxError> {
        let t = node.ty;
        let hi = self.val(ir::Value(node.args[0]))?;
        let lo = self.val(ir::Value(node.args[1]))?;
        let av = ir::Value(node.aux16 as u16 as u32);
        let w = i64::from(bits(t));
        let a = self.val(av)?.to_string();
        let a32 = self.to_u32(&a, self.ty_of(av));
        let n = self.reg(Rc::B32);
        self.op(format!("and.b32 {n}, {a32}, {}", w - 1));
        let left = node.op == Opcode::Fshl;
        let r = self.defnew(v)?;
        if t == Type::I32 {
            // shf.{l,r} d, lo, hi, n: the high (l) or low (r) word of {hi:lo} shifted by n.
            let dir = if left { "l" } else { "r" };
            self.op(format!("shf.{dir}.wrap.b32 {r}, {lo}, {hi}, {n}"));
            return Ok(());
        }
        if t == Type::I1 {
            self.mov(r, if left { hi } else { lo });
            return Ok(());
        }
        // fshl = n == 0 ? hi : (hi << n) | (lo >> (w - n)); fshr = n == 0 ? lo : (lo >> n) | (hi << (w - n)).
        let bt = bty(t);
        let c_lo = self.clean(lo.to_string(), t, false);
        let c_hi = self.clean(hi.to_string(), t, false);
        let inv = self.reg(Rc::B32);
        self.op(format!("sub.s32 {inv}, {w}, {n}"));
        let x = self.reg(rc_of(t).unwrap());
        let y = self.reg(rc_of(t).unwrap());
        let o = self.reg(rc_of(t).unwrap());
        if left {
            self.op(format!("shl.{bt} {x}, {c_hi}, {n}"));
            self.op(format!("shr.{} {y}, {c_lo}, {inv}", uty(t)));
        } else {
            self.op(format!("shr.{} {x}, {c_lo}, {n}", uty(t)));
            self.op(format!("shl.{bt} {y}, {c_hi}, {inv}"));
        }
        self.op(format!("or.{bt} {o}, {x}, {y}"));
        let z = self.reg(Rc::Pred);
        self.op(format!("setp.eq.u32 {z}, {n}, 0"));
        let keep = if left { c_hi } else { c_lo };
        self.op(format!("selp.{bt} {r}, {keep}, {o}, {z}"));
        Ok(())
    }

    pub(super) fn bitcount(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), PtxError> {
        use Opcode as O;
        let t = node.ty;
        let a0 = ir::Value(node.args[0]);
        let r = self.defnew(v)?;
        if t == Type::I1 {
            let a = self.val(a0)?;
            match node.op {
                O::Clz | O::Ctz => self.op(format!("not.pred {r}, {a}")),
                _ => self.mov(r, a),
            }
            return Ok(());
        }
        let w = bits(t);
        // Work in 32 or 64 bits.
        let (x, ww) = if w < 32 {
            let c = self.clean_val(a0, false)?;
            let x = self.reg(Rc::B32);
            self.op(format!("cvt.u32.u16 {x}, {c}"));
            (x, 32)
        } else {
            (self.val(a0)?, w)
        };
        let bt = if ww == 64 { "b64" } else { "b32" };
        let wide = if ww == 64 { Rc::B64 } else { Rc::B32 };
        let count = |fx: &mut Self, c: Reg| -> Reg {
            // `clz`/`popc` give a .u32 count; return it in the result's width.
            match t {
                Type::I64 => {
                    let o = fx.reg(Rc::B64);
                    fx.op(format!("cvt.u64.u32 {o}, {c}"));
                    o
                }
                Type::I8 | Type::I16 => {
                    let o = fx.reg(Rc::B16);
                    fx.op(format!("cvt.u16.u32 {o}, {c}"));
                    o
                }
                _ => c,
            }
        };
        match node.op {
            O::Clz => {
                let c = self.reg(Rc::B32);
                self.op(format!("clz.{bt} {c}, {x}"));
                if w < 32 {
                    self.op(format!("sub.s32 {c}, {c}, {}", 32 - w));
                }
                let o = count(self, c);
                self.mov(r, o);
            }
            O::Ctz => {
                // ctz(x) = clz(brev(x)); a narrow x gets bit w set so ctz(0) = w.
                let y = if w < 32 {
                    let y = self.reg(Rc::B32);
                    self.op(format!("or.b32 {y}, {x}, {}", 1u32 << w));
                    y
                } else {
                    x
                };
                let b = self.reg(wide);
                self.op(format!("brev.{bt} {b}, {y}"));
                let c = self.reg(Rc::B32);
                self.op(format!("clz.{bt} {c}, {b}"));
                let o = count(self, c);
                self.mov(r, o);
            }
            O::Popcnt => {
                let c = self.reg(Rc::B32);
                self.op(format!("popc.{bt} {c}, {x}"));
                let o = count(self, c);
                self.mov(r, o);
            }
            O::BitReverse => {
                let b = self.reg(wide);
                self.op(format!("brev.{bt} {b}, {x}"));
                if w < 32 {
                    let s = self.reg(Rc::B32);
                    self.op(format!("shr.u32 {s}, {b}, {}", 32 - w));
                    self.op(format!("cvt.u16.u32 {r}, {s}"));
                } else {
                    self.mov(r, b);
                }
            }
            _ => match w {
                8 => self.mov(r, self.val(a0)?),
                16 => {
                    let s = self.reg(Rc::B32);
                    // bytes [1, 0] of x
                    self.op(format!("prmt.b32 {s}, {x}, 0, 0x01U"));
                    self.op(format!("cvt.u16.u32 {r}, {s}"));
                }
                32 => self.op(format!("prmt.b32 {r}, {x}, 0, 0x123U")),
                _ => {
                    let (lo, hi) = (self.reg(Rc::B32), self.reg(Rc::B32));
                    self.op(format!("mov.b64 {{{lo}, {hi}}}, {x}"));
                    let (nlo, nhi) = (self.reg(Rc::B32), self.reg(Rc::B32));
                    self.op(format!("prmt.b32 {nlo}, {hi}, 0, 0x123U"));
                    self.op(format!("prmt.b32 {nhi}, {lo}, 0, 0x123U"));
                    self.op(format!("mov.b64 {r}, {{{nlo}, {nhi}}}"));
                }
            },
        }
        Ok(())
    }

    pub(super) fn saturating(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), PtxError> {
        use Opcode as O;
        let t = node.ty;
        let add = matches!(node.op, O::AddSatS | O::AddSatU);
        let signed = matches!(node.op, O::AddSatS | O::SubSatS);
        if t == Type::I32 && add && signed {
            let a = self.val(ir::Value(node.args[0]))?;
            let b = self.rhs(node)?;
            let r = self.defnew(v)?;
            self.op(format!("add.sat.s32 {r}, {a}, {b}"));
            return Ok(());
        }
        if t == Type::I1 {
            return Err(self.err("saturating i1 arithmetic"));
        }
        let a = self.clean_val(ir::Value(node.args[0]), signed)?;
        let b = self.clean_rhs(node, signed)?;
        let r = self.defnew(v)?;
        let w = bits(t);
        let c = rc_of(t).unwrap();
        let bt = bty(t);
        if w == 8 {
            // Exact in 16 bits, then clamp.
            let s = self.reg(Rc::B16);
            self.op(format!("{}.s16 {s}, {a}, {b}", if add { "add" } else { "sub" }));
            let (lo, hi) = if signed { (-128, 127) } else { (0, 255) };
            self.op(format!("max.s16 {s}, {s}, {lo}"));
            self.op(format!("min.s16 {r}, {s}, {hi}"));
            return Ok(());
        }
        let s = self.reg(c);
        self.op(format!("{}.{} {s}, {a}, {b}", if add { "add" } else { "sub" }, sty(t)));
        if !signed {
            // Unsigned: overflow if the sum wrapped below a, or the difference above a.
            let p = self.reg(Rc::Pred);
            let cmp = if add { "lt" } else { "gt" };
            self.op(format!("setp.{cmp}.{} {p}, {s}, {a}", uty(t)));
            let lim = if add { "-1" } else { "0" };
            self.op(format!("selp.{bt} {r}, {lim}, {s}, {p}"));
            return Ok(());
        }
        // Signed: overflow if ((a ^ s) & (b ^ s)) < 0 for add, ((a ^ b) & (a ^ s)) < 0 for sub;
        // then the result is MAX when a >= 0, MIN when a < 0.
        let (x, y, z) = (self.reg(c), self.reg(c), self.reg(c));
        if add {
            self.op(format!("xor.{bt} {x}, {a}, {s}"));
            self.op(format!("xor.{bt} {y}, {b}, {s}"));
        } else {
            self.op(format!("xor.{bt} {x}, {a}, {b}"));
            self.op(format!("xor.{bt} {y}, {a}, {s}"));
        }
        self.op(format!("and.{bt} {z}, {x}, {y}"));
        let ov = self.reg(Rc::Pred);
        self.op(format!("setp.lt.{} {ov}, {z}, 0", sty(t)));
        let neg = self.reg(Rc::Pred);
        self.op(format!("setp.lt.{} {neg}, {a}, 0", sty(t)));
        let (min, max) = match w {
            16 => ("-32768", "32767"),
            32 => ("-2147483648", "2147483647"),
            _ => ("-9223372036854775808", "9223372036854775807"),
        };
        let lim = self.reg(c);
        self.op(format!("selp.{bt} {lim}, {min}, {max}, {neg}"));
        self.op(format!("selp.{bt} {r}, {lim}, {s}, {ov}"));
        Ok(())
    }

    pub(super) fn overflow(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), PtxError> {
        use Opcode as O;
        let t = node.ty;
        if t == Type::I1 {
            return Err(self.err("overflow-checked i1 arithmetic"));
        }
        let signed = matches!(node.op, O::AddOvfS | O::SubOvfS | O::MulOvfS);
        let a = self.clean_val(ir::Value(node.args[0]), signed)?;
        let b = self.clean_rhs(node, signed)?;
        let r = self.defnew(v)?;
        let ov = self.reg(Rc::Pred);
        self.def(ir::Value(v.0 + 1), ov);
        let c = rc_of(t).unwrap();
        let bt = bty(t);
        let w = bits(t);
        match node.op {
            O::AddOvfU | O::SubOvfU if w == 8 => {
                let s = self.reg(Rc::B16);
                self.op(format!("{}.s16 {s}, {a}, {b}", if node.op == O::AddOvfU { "add" } else { "sub" }));
                self.mov(r, s);
                let hi = self.reg(Rc::B16);
                self.op(format!("and.b16 {hi}, {s}, 0xFF00"));
                self.op(format!("setp.ne.b16 {ov}, {hi}, 0"));
            }
            O::AddOvfU => {
                self.op(format!("add.{} {r}, {a}, {b}", uty(t)));
                self.op(format!("setp.lt.{} {ov}, {r}, {a}", uty(t)));
            }
            O::SubOvfU => {
                self.op(format!("sub.{} {r}, {a}, {b}", uty(t)));
                self.op(format!("setp.lt.{} {ov}, {a}, {b}", uty(t)));
            }
            O::AddOvfS | O::SubOvfS => {
                let add = node.op == O::AddOvfS;
                self.op(format!("{}.{} {r}, {a}, {b}", if add { "add" } else { "sub" }, sty(t)));
                let s = self.clean(r.to_string(), t, true);
                let (x, y, z) = (self.reg(c), self.reg(c), self.reg(c));
                if add {
                    self.op(format!("xor.{bt} {x}, {a}, {s}"));
                    self.op(format!("xor.{bt} {y}, {b}, {s}"));
                } else {
                    self.op(format!("xor.{bt} {x}, {a}, {b}"));
                    self.op(format!("xor.{bt} {y}, {a}, {s}"));
                }
                self.op(format!("and.{bt} {z}, {x}, {y}"));
                let zc = self.clean(z.to_string(), t, true);
                self.op(format!("setp.lt.{} {ov}, {zc}, 0", sty(t)));
            }
            _ if w == 8 => {
                let p = self.reg(Rc::B16);
                self.op(format!("mul.lo.s16 {p}, {a}, {b}"));
                self.mov(r, p);
                let back = self.clean(p.to_string(), Type::I8, signed);
                self.op(format!("setp.ne.b16 {ov}, {back}, {p}"));
            }
            O::MulOvfU => {
                let hi = self.reg(c);
                self.op(format!("mul.lo.{} {r}, {a}, {b}", uty(t)));
                self.op(format!("mul.hi.{} {hi}, {a}, {b}", uty(t)));
                self.op(format!("setp.ne.{bt} {ov}, {hi}, 0"));
            }
            _ => {
                let (hi, sign) = (self.reg(c), self.reg(c));
                self.op(format!("mul.lo.{} {r}, {a}, {b}", sty(t)));
                self.op(format!("mul.hi.{} {hi}, {a}, {b}", sty(t)));
                self.op(format!("shr.{} {sign}, {r}, {}", sty(t), w - 1));
                self.op(format!("setp.ne.{bt} {ov}, {hi}, {sign}"));
            }
        }
        Ok(())
    }

    pub(super) fn carry(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), PtxError> {
        let t = node.ty;
        if matches!(t, Type::I1 | Type::I8) {
            return Err(self.err("add.carry / sub.borrow on i1 or i8 is not supported on nvptx yet"));
        }
        let add = node.op == Opcode::AddCarry;
        let a = self.val(ir::Value(node.args[0]))?;
        let b = self.val(ir::Value(node.args[1]))?;
        let cv = ir::Value(node.aux16 as u16 as u32);
        let c = rc_of(t).unwrap();
        let cin = if self.ty_of(cv) == Type::I1 {
            let p = self.val(cv)?;
            self.pred_to_int(p, c, false)
        } else {
            let x = self.val(cv)?;
            let x = match (rc_of(self.ty_of(cv)), c) {
                (Some(sc), dc) if sc == dc => x,
                _ => {
                    let w = self.widen64(x, self.ty_of(cv), false);
                    let o = self.reg(c);
                    self.narrow_from64(o, w, t);
                    o
                }
            };
            let o = self.reg(c);
            self.op(format!("and.{} {o}, {x}, 1", bty(t)));
            o
        };
        let r = self.defnew(v)?;
        let co = self.reg(Rc::Pred);
        self.def(ir::Value(v.0 + 1), co);
        let s1 = self.reg(c);
        let (p1, p2) = (self.reg(Rc::Pred), self.reg(Rc::Pred));
        let u = uty(t);
        if add {
            self.op(format!("add.{u} {s1}, {a}, {b}"));
            self.op(format!("setp.lt.{u} {p1}, {s1}, {a}"));
            self.op(format!("add.{u} {r}, {s1}, {cin}"));
            self.op(format!("setp.lt.{u} {p2}, {r}, {s1}"));
        } else {
            self.op(format!("sub.{u} {s1}, {a}, {b}"));
            self.op(format!("setp.lt.{u} {p1}, {a}, {b}"));
            self.op(format!("sub.{u} {r}, {s1}, {cin}"));
            self.op(format!("setp.lt.{u} {p2}, {s1}, {cin}"));
        }
        self.op(format!("or.pred {co}, {p1}, {p2}"));
        Ok(())
    }
}
