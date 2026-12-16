//! Core PTX instruction lowering dispatch (`Fx::inst`).

use alloc::format;
use alloc::string::ToString;

use obsidian_ir as ir;
use obsidian_ir::{FloatCC, MemSpace, Opcode, Type};

use crate::target::Feature;
use crate::PtxError;
use super::{bits, bty, fty, rc_of, sty, uty, Fx, Rc};

impl Fx<'_, '_> {
    pub(super) fn inst(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), PtxError> {
        use Opcode as O;
        let a0 = ir::Value(node.args[0]);
        let a1 = ir::Value(node.args[1]);
        let t = node.ty;
        if self.half_inst(v, node)? || self.vec_inst(v, node)? {
            return Ok(());
        }
        match node.op {
            O::Tombstone | O::BlockParam | O::ResultProj | O::MemPrefetch => {}
            O::Const => {
                let bits = self.func.const_bits(v).unwrap_or(0);
                let r = self.defnew(v)?;
                match t {
                    Type::I1 => self.op(format!("mov.pred {r}, {}", if bits & 1 != 0 { -1 } else { 0 })),
                    Type::F32 => self.op(format!("mov.b32 {r}, 0f{:08X}", bits as u32)),
                    Type::F64 => self.op(format!("mov.b64 {r}, 0d{bits:016X}")),
                    _ => self.op(format!("mov.{} {r}, {}", bty(t), Self::imm(t, bits as i64))),
                }
            }
            O::PtrSym => self.ptr_sym(v, node)?,
            O::PtrAdd => {
                let base = self.val(a0)?;
                let off = if node.has_inline_imm1() {
                    i64::from(node.inline_imm1()).to_string()
                } else {
                    let o = self.val(a1)?;
                    self.widen64(o, self.ty_of(a1), true).to_string()
                };
                let r = self.defnew(v)?;
                self.op(format!("add.s64 {r}, {base}, {off}"));
            }
            O::PtrDiff => {
                let (a, b) = if self.space(a0) == self.space(a1) {
                    (self.val(a0)?, self.val(a1)?)
                } else {
                    (self.generic(a0)?, self.generic(a1)?)
                };
                let dfr = self.reg(Rc::B64);
                self.op(format!("sub.s64 {dfr}, {a}, {b}"));
                let r = self.defnew(v)?;
                self.narrow_from64(r, dfr, t);
            }
            O::PtrToInt => {
                let g = self.generic(a0)?;
                let r = self.defnew(v)?;
                self.narrow_from64(r, g, t);
            }
            O::PtrFromInt => {
                let x = self.val(a0)?;
                let w = self.widen64(x, self.ty_of(a0), false);
                let r = self.defnew(v)?;
                let s = self.space(v);
                let c = self.convert_ptr(w, MemSpace::Generic, s);
                self.mov(r, c);
            }
            O::StackSlot => {
                let n = self.locals.len();
                let name = format!("__local_{}_{n}", self.fi);
                let size = node.args[0].max(1);
                let align = node.args[1].max(1);
                self.locals.push(format!(".local .align {align} .b8 {name}[{size}];"));
                let raw = self.reg(Rc::B64);
                self.op(format!("mov.u64 {raw}, {name}"));
                let s = self.space(v);
                let c = self.convert_ptr(raw, MemSpace::Private, s);
                self.def(v, c);
            }
            O::StackAllocDyn => {
                self.cx.need(Feature::Alloca);
                let n = self.val(a0)?;
                let n64 = self.widen64(n, self.ty_of(a0), false);
                // `args[1]` is the alignment (the builder makes it at least 16).
                let align = node.args[1].max(8);
                let raw = self.reg(Rc::B64);
                self.op(format!("alloca.u64 {raw}, {n64}, {align}"));
                let s = self.space(v);
                let c = self.convert_ptr(raw, MemSpace::Private, s);
                self.def(v, c);
            }
            O::Add | O::Sub | O::Mul | O::And | O::Or | O::Xor => self.int_binop(v, node)?,
            O::DivS | O::DivU | O::RemS | O::RemU => {
                let signed = matches!(node.op, O::DivS | O::RemS);
                if t == Type::I1 {
                    return Err(self.err("i1 division"));
                }
                let a = self.clean_val(a0, signed)?;
                let b = self.clean_rhs(node, signed)?;
                let r = self.defnew(v)?;
                let op = if matches!(node.op, O::DivS | O::DivU) { "div" } else { "rem" };
                let ty = if signed { sty(t) } else { uty(t) };
                self.op(format!("{op}.{ty} {r}, {a}, {b}"));
            }
            O::DivRemS | O::DivRemU => {
                let signed = node.op == O::DivRemS;
                let a = self.clean_val(a0, signed)?;
                let b = self.clean_rhs(node, signed)?;
                let ty = if signed { sty(t) } else { uty(t) };
                let q = self.defnew(v)?;
                let rm = self.reg_for(t)?;
                self.def(ir::Value(v.0 + 1), rm);
                self.op(format!("div.{ty} {q}, {a}, {b}"));
                self.op(format!("rem.{ty} {rm}, {a}, {b}"));
            }
            O::MulWideS | O::MulWideU => {
                let signed = node.op == O::MulWideS;
                let lo = self.defnew(v)?;
                let hi = self.reg_for(t)?;
                self.def(ir::Value(v.0 + 1), hi);
                if t == Type::I8 {
                    let a = self.clean_val(a0, signed)?;
                    let b = self.clean_rhs(node, signed)?;
                    self.op(format!("mul.lo.s16 {lo}, {a}, {b}"));
                    let sh = if signed { "shr.s16" } else { "shr.u16" };
                    self.op(format!("{sh} {hi}, {lo}, 8"));
                } else {
                    let a = self.val(a0)?;
                    let b = self.rhs(node)?;
                    let ty = if signed { sty(t) } else { uty(t) };
                    self.op(format!("mul.lo.{ty} {lo}, {a}, {b}"));
                    self.op(format!("mul.hi.{ty} {hi}, {a}, {b}"));
                }
            }
            O::AddOvfS | O::AddOvfU | O::SubOvfS | O::SubOvfU | O::MulOvfS | O::MulOvfU => self.overflow(v, node)?,
            O::AddCarry | O::SubBorrow => self.carry(v, node)?,
            O::Neg => {
                let a = self.val(a0)?;
                let r = self.defnew(v)?;
                match t {
                    Type::F32 | Type::F64 => self.op(format!("neg.{} {r}, {a}", fty(t))),
                    Type::I1 => self.mov(r, a),
                    _ => self.op(format!("neg.{} {r}, {a}", sty(t))),
                }
            }
            O::Abs => {
                let r = self.defnew(v)?;
                match t {
                    Type::F32 | Type::F64 => {
                        let a = self.val(a0)?;
                        self.op(format!("abs.{} {r}, {a}", fty(t)));
                    }
                    Type::I1 => {
                        let a = self.val(a0)?;
                        self.mov(r, a);
                    }
                    _ => {
                        let a = self.clean_val(a0, true)?;
                        self.op(format!("abs.{} {r}, {a}", sty(t)));
                    }
                }
            }
            O::Not => {
                let a = self.val(a0)?;
                let r = self.defnew(v)?;
                if t == Type::I1 {
                    self.op(format!("not.pred {r}, {a}"));
                } else {
                    self.op(format!("not.{} {r}, {a}", bty(t)));
                }
            }
            O::AndNot | O::OrNot | O::XorNot => {
                let a = self.val(a0)?;
                let b = self.rhs(node)?;
                let (bt, nt) = if t == Type::I1 { ("pred", Rc::Pred) } else { (bty(t), rc_of(t).unwrap()) };
                let nb = self.reg(nt);
                let r = self.defnew(v)?;
                match node.op {
                    O::XorNot => {
                        self.op(format!("xor.{bt} {nb}, {a}, {b}"));
                        self.op(format!("not.{bt} {r}, {nb}"));
                    }
                    op => {
                        self.op(format!("not.{bt} {nb}, {b}"));
                        let o = if op == O::AndNot { "and" } else { "or" };
                        self.op(format!("{o}.{bt} {r}, {a}, {nb}"));
                    }
                }
            }
            O::Shl | O::ShrU | O::ShrS | O::Rotl | O::Rotr => self.shift(v, node)?,
            O::Fshl | O::Fshr => self.funnel(v, node)?,
            O::Clz | O::Ctz | O::Popcnt | O::BitReverse | O::ByteSwap => self.bitcount(v, node)?,
            O::MinS | O::MinU | O::MaxS | O::MaxU => {
                let signed = matches!(node.op, O::MinS | O::MaxS);
                let a = self.clean_val(a0, signed)?;
                let b = self.clean_rhs(node, signed)?;
                let r = self.defnew(v)?;
                let op = if matches!(node.op, O::MinS | O::MinU) { "min" } else { "max" };
                let ty = if signed { sty(t) } else { uty(t) };
                self.op(format!("{op}.{ty} {r}, {a}, {b}"));
            }
            O::AddSatS | O::AddSatU | O::SubSatS | O::SubSatU => self.saturating(v, node)?,
            O::ICmp => self.icmp(v, node)?,
            O::FCmp => {
                let a = self.val(a0)?;
                let b = self.val(a1)?;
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
                let ft = fty(self.ty_of(a0));
                let r = self.defnew(v)?;
                self.op(format!("setp.{cc}.{ft} {r}, {a}, {b}"));
            }
            O::Select => {
                let c = self.val(self.func.aux_value(&node))?;
                let x = self.val(a0)?;
                let y = self.val(a1)?;
                let r = self.defnew(v)?;
                if t == Type::I1 {
                    let (p1, nc, p2) = (self.reg(Rc::Pred), self.reg(Rc::Pred), self.reg(Rc::Pred));
                    self.op(format!("and.pred {p1}, {c}, {x}"));
                    self.op(format!("not.pred {nc}, {c}"));
                    self.op(format!("and.pred {p2}, {nc}, {y}"));
                    self.op(format!("or.pred {r}, {p1}, {p2}"));
                } else {
                    self.op(format!("selp.{} {r}, {x}, {y}, {c}", bty(t)));
                }
            }
            O::ExtU | O::ExtS | O::Trunc => self.int_cast(v, node)?,
            O::Bitcast => {
                let src = self.ty_of(a0);
                let r = self.defnew(v)?;
                if src == Type::Ptr {
                    let g = self.generic(a0)?;
                    self.mov(r, g);
                } else if t == Type::Ptr {
                    let x = self.val(a0)?;
                    let s = self.space(v);
                    let c = self.convert_ptr(x, MemSpace::Generic, s);
                    self.mov(r, c);
                } else {
                    let x = self.val(a0)?;
                    self.op(format!("mov.{} {r}, {x}", bty(t)));
                }
            }
            O::FloatFromIntS | O::FloatFromIntU => {
                let signed = node.op == O::FloatFromIntS;
                let st = self.ty_of(a0);
                let (x, it) = if st == Type::I1 {
                    let p = self.val(a0)?;
                    (self.pred_to_int(p, Rc::B32, signed).to_string(), if signed { "s32" } else { "u32" })
                } else {
                    let x = self.clean_val(a0, signed)?;
                    (x, if signed { sty(st) } else { uty(st) })
                };
                let r = self.defnew(v)?;
                self.op(format!("cvt.rn.{}.{it} {r}, {x}", fty(t)));
            }
            O::FromFloatSatS | O::FromFloatSatU | O::FromFloatTruncS | O::FromFloatTruncU => {
                let signed = matches!(node.op, O::FromFloatSatS | O::FromFloatTruncS);
                let x = self.val(a0)?;
                let ft = fty(self.ty_of(a0));
                let r = self.defnew(v)?;
                self.float_to_int(r, x, ft, t, signed)?;
            }
            O::FloatPromote => {
                let x = self.val(a0)?;
                let r = self.defnew(v)?;
                self.op(format!("cvt.f64.f32 {r}, {x}"));
            }
            O::FloatDemote => {
                let x = self.val(a0)?;
                let r = self.defnew(v)?;
                self.op(format!("cvt.rn.f32.f64 {r}, {x}"));
            }
            O::FAdd | O::FSub | O::FMul | O::FDiv => {
                let a = self.val(a0)?;
                let b = self.val(a1)?;
                let r = self.defnew(v)?;
                let ft = fty(t);
                let fast = self.fast();
                let one = match t {
                    Type::F32 => 1f32.to_bits().into(),
                    _ => 1f64.to_bits(),
                };
                let recip = self.func.const_bits(a0) == Some(one);
                let s = match (node.op, fast, t) {
                    (O::FDiv, false, _) if recip => format!("rcp.rn.{ft} {r}, {b}"),
                    (O::FDiv, true, Type::F32) => format!("div.full.f32 {r}, {a}, {b}"),
                    (O::FDiv, _, _) => format!("div.rn.{ft} {r}, {a}, {b}"),
                    (op, true, _) => {
                        let n = match op {
                            O::FAdd => "add",
                            O::FSub => "sub",
                            _ => "mul",
                        };
                        format!("{n}.{ft} {r}, {a}, {b}")
                    }
                    (op, false, _) => {
                        let n = match op {
                            O::FAdd => "add",
                            O::FSub => "sub",
                            _ => "mul",
                        };
                        format!("{n}.rn.{ft} {r}, {a}, {b}")
                    }
                };
                self.op(s);
            }
            O::FSqrt => {
                let a = self.val(a0)?;
                let r = self.defnew(v)?;
                if self.fast() && t == Type::F32 {
                    self.op(format!("sqrt.approx.f32 {r}, {a}"));
                } else {
                    self.op(format!("sqrt.rn.{} {r}, {a}", fty(t)));
                }
            }
            O::FFma => {
                let a = self.val(a0)?;
                let b = self.val(a1)?;
                let c = self.val(self.func.aux_value(&node))?;
                let r = self.defnew(v)?;
                self.op(format!("fma.rn.{} {r}, {a}, {b}, {c}", fty(t)));
            }
            O::FCopysign => {
                // PTX: `copysign d, a, b` is b's magnitude with a's sign.
                let mag = self.val(a0)?;
                let sign = self.val(a1)?;
                let r = self.defnew(v)?;
                self.op(format!("copysign.{} {r}, {sign}, {mag}", fty(t)));
            }
            O::FFloor | O::FCeil | O::FTrunc | O::FNearest => {
                let a = self.val(a0)?;
                let r = self.defnew(v)?;
                let m = match node.op {
                    O::FFloor => "rmi",
                    O::FCeil => "rpi",
                    O::FTrunc => "rzi",
                    _ => "rni",
                };
                let ft = fty(t);
                self.op(format!("cvt.{m}.{ft}.{ft} {r}, {a}"));
            }
            O::FMin | O::FMax => {
                let a = self.val(a0)?;
                let b = self.val(a1)?;
                let r = self.defnew(v)?;
                let op = if node.op == O::FMin { "min" } else { "max" };
                self.op(format!("{op}.{} {r}, {a}, {b}", fty(t)));
            }
            O::FMath => self.fmath(v, node)?,
            O::Load | O::LoadExt => self.load(v, node)?,
            O::Store => self.store(node)?,
            O::MemCopy | O::MemFill => self.bulk(node)?,
            O::AtomicLoad | O::AtomicStore | O::AtomicRmw | O::AtomicCas => self.atomic(v, node)?,
            O::MemFence => match node.subop {
                0 => {}
                4 => self.op("fence.sc.gpu"),
                _ => self.op("fence.acq_rel.gpu"),
            },
            O::Call | O::TailCall => self.call(v, node, false)?,
            O::CallIndirect | O::TailCallIndirect => self.call(v, node, true)?,
            O::Br => {
                let target = node.args[0] as usize;
                let args = self.func.value_lists[node.args[1] as usize].clone();
                self.copies(target, &args)?;
                let l = self.block_label(target)?;
                self.op(format!("bra {l}"));
            }
            O::BrIf => {
                let c = self.val(a0)?;
                let tg = self.func.br_if_targets[node.args[1] as usize].clone();
                let (tl, el) = (self.block_label(tg.then_bb.index())?, self.block_label(tg.else_bb.index())?);
                if tg.then_args.is_empty() && tg.else_args.is_empty() {
                    self.op(format!("@{c} bra {tl}"));
                    self.op(format!("bra {el}"));
                } else {
                    let skip = self.new_label();
                    self.op(format!("@!{c} bra {skip}"));
                    self.copies(tg.then_bb.index(), &tg.then_args)?;
                    self.op(format!("bra {tl}"));
                    self.label(&skip);
                    self.copies(tg.else_bb.index(), &tg.else_args)?;
                    self.op(format!("bra {el}"));
                }
            }
            O::BrTable => {
                let tb = self.func.br_tables[node.args[1] as usize].clone();
                let xt = self.ty_of(a0);
                let x = self.clean_val(a0, false)?;
                if self.jump_table(&tb, xt, &x)? {
                    return Ok(());
                }
                for &(val, bb) in &tb.cases {
                    let l = self.block_label(bb.index())?;
                    let p = self.reg(Rc::Pred);
                    let mask = if bits(xt) >= 64 { u64::MAX } else { (1u64 << bits(xt)) - 1 };
                    self.op(format!("setp.eq.{} {p}, {x}, {}", uty(xt), val & mask));
                    self.op(format!("@{p} bra {l}"));
                }
                let l = self.block_label(tb.default_bb.index())?;
                self.op(format!("bra {l}"));
            }
            O::Ret => {
                let vals = self.func.value_lists[node.args[0] as usize].clone();
                match vals.as_slice() {
                    [] => {}
                    [r] => {
                        let rt = self.ty_of(*r);
                        let x = self.val(*r)?;
                        self.abi_store("func_retval0", rt, x);
                    }
                    rs => {
                        // Several results: one byte array (`ret_layout`).
                        let tys: crate::Vec<Type> = rs.iter().map(|&r| self.ty_of(r)).collect();
                        let (offsets, _, _) = Self::ret_layout(&tys);
                        for ((&r, &t), off) in rs.iter().zip(&tys).zip(offsets) {
                            let x = self.val(r)?;
                            self.abi_store(&format!("func_retval0+{off}"), t, x);
                        }
                    }
                }
                self.op("ret");
            }
            O::Trap => {
                if node.subop != obsidian_ir::TrapReason::ThreadExit as u8 {
                    self.op("trap");
                }
                self.op("exit");
            }
            O::Gpu => self.gpu(v, node)?,
            O::TargetIntrinsic => self.target_intrinsic(v, node)?,
            O::InlineAsm => self.inline_asm(v, node)?,
            O::SpinHint => {
                self.cx.need(Feature::NanoSleep);
                self.op("nanosleep.u32 32");
            }
            O::Clmul => self.clmul(v, node)?,
            other => return Err(self.err(format!("`{}` is not supported on nvptx yet", other.op_name()))),
        }
        Ok(())
    }

    /// `r` (integer type `t`) = float `x` (PTX type `ft`) rounded toward zero, saturating, NaN
    /// to 0.
    pub(super) fn float_to_int(&mut self, r: super::Reg, x: super::Reg, ft: &str, t: Type, signed: bool) -> Result<(), PtxError> {
        match t {
            Type::I32 | Type::I64 => {
                let it = if signed { sty(t) } else { uty(t) };
                // cvt.rzi saturates, and maps NaN to 0.
                self.op(format!("cvt.rzi.{it}.{ft} {r}, {x}"));
            }
            Type::I8 | Type::I16 => {
                let w = self.reg(Rc::B32);
                let it = if signed { "s32" } else { "u32" };
                self.op(format!("cvt.rzi.{it}.{ft} {w}, {x}"));
                let (lo, hi) = match (t, signed) {
                    (Type::I8, true) => (-128, 127),
                    (Type::I8, false) => (0, 255),
                    (_, true) => (-32768, 32767),
                    _ => (0, 65535),
                };
                let c = self.reg(Rc::B32);
                self.op(format!("max.{it} {c}, {w}, {lo}"));
                self.op(format!("min.{it} {c}, {c}, {hi}"));
                self.op(format!("cvt.u16.u32 {r}, {c}"));
            }
            _ => return Err(self.err("float to i1 conversion")),
        }
        Ok(())
    }

    /// A dense `br_table` as `brx.idx` over a `.branchtargets` list; `false` if the cases are
    /// too few or too spread out, and a compare chain is better.
    fn jump_table(&mut self, tb: &ir::BrTableData, xt: Type, x: &str) -> Result<bool, PtxError> {
        let mask = if bits(xt) >= 64 { u64::MAX } else { (1u64 << bits(xt)) - 1 };
        let vals: alloc::vec::Vec<u64> = tb.cases.iter().map(|&(v, _)| v & mask).collect();
        if vals.len() < 4 {
            return Ok(false);
        }
        let (lo, hi) = (*vals.iter().min().unwrap(), *vals.iter().max().unwrap());
        let span = hi - lo + 1;
        if span > 1024 || span > 4 * vals.len() as u64 {
            return Ok(false);
        }
        let default = self.block_label(tb.default_bb.index())?;
        let mut targets = alloc::vec![default.clone(); span as usize];
        // The first case with a value wins, as in the compare chain.
        for (i, &(_, bb)) in tb.cases.iter().enumerate().rev() {
            targets[(vals[i] - lo) as usize] = self.block_label(bb.index())?;
        }
        // idx = x - lo, unsigned; out of range goes to the default.
        let wide = bits(xt) > 32;
        let (d, p, idx) = (self.reg(if wide { Rc::B64 } else { Rc::B32 }), self.reg(Rc::Pred), self.reg(Rc::B32));
        if wide {
            self.op(format!("sub.s64 {d}, {x}, {lo}"));
            self.op(format!("setp.ge.u64 {p}, {d}, {span}"));
            self.op(format!("@{p} bra {default}"));
            self.op(format!("cvt.u32.u64 {idx}, {d}"));
        } else {
            let x32 = self.to_u32(x, xt);
            self.op(format!("sub.s32 {d}, {x32}, {}", lo as u32 as i32));
            self.op(format!("setp.ge.u32 {p}, {d}, {span}"));
            self.op(format!("@{p} bra {default}"));
            self.mov(idx, d);
        }
        let tab = self.new_label();
        self.raw(&format!("{tab}: .branchtargets {};", targets.join(", ")));
        self.op(format!("brx.idx {idx}, {tab}"));
        Ok(true)
    }

    /// `clmul`: carry-less multiplication, the low bits. A loop over `b`'s bits.
    fn clmul(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), PtxError> {
        let t = node.ty;
        let a = self.val(ir::Value(node.args[0]))?;
        let b = self.rhs(node)?;
        let r = self.defnew(v)?;
        if t == Type::I1 {
            self.op(format!("and.pred {r}, {a}, {b}"));
            return Ok(());
        }
        let c = rc_of(t).unwrap();
        let bt = bty(t);
        let (aa, bb, tmp, bit, n, p, q) =
            (self.reg(c), self.reg(c), self.reg(c), self.reg(c), self.reg(Rc::B32), self.reg(Rc::Pred), self.reg(Rc::Pred));
        self.op(format!("mov.{bt} {r}, 0"));
        self.op(format!("mov.{bt} {aa}, {a}"));
        self.op(format!("mov.{bt} {bb}, {b}"));
        self.op(format!("mov.u32 {n}, {}", bits(t)));
        let (top, done) = (self.new_label(), self.new_label());
        self.label(&top);
        self.op(format!("setp.eq.u32 {p}, {n}, 0"));
        self.op(format!("@{p} bra {done}"));
        self.op(format!("and.{bt} {bit}, {bb}, 1"));
        self.op(format!("setp.ne.{bt} {q}, {bit}, 0"));
        self.op(format!("xor.{bt} {tmp}, {r}, {aa}"));
        self.op(format!("selp.{bt} {r}, {tmp}, {r}, {q}"));
        self.op(format!("shl.{bt} {aa}, {aa}, 1"));
        self.op(format!("shr.{} {bb}, {bb}, 1", uty(t)));
        self.op(format!("sub.u32 {n}, {n}, 1"));
        self.op(format!("bra {top}"));
        self.label(&done);
        Ok(())
    }
}
