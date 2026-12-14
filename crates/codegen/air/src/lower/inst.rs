//! Scalar, bitwise, float, comparison, and conversion instruction lowering for AIR.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use obsidian_ir as ir;
use obsidian_ir::{FloatCC, IntCC, MathOp, Opcode, SymKind};
use obsidian_llvm_bc::{self as bc, Inst, Op, Pred, Value};

use crate::spaces::{DEVICE, THREAD};
use crate::AirError;
use super::{fsuf, Fx, PURE};

impl Fx<'_, '_> {
    pub(super) fn inst(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), AirError> {
        use Opcode as O;
        let two_results = matches!(
            node.op,
            O::AtomicCas
                | O::AddCarry
                | O::SubBorrow
                | O::MulWideS
                | O::MulWideU
                | O::AddOvfS
                | O::AddOvfU
                | O::SubOvfS
                | O::SubOvfU
                | O::MulOvfS
                | O::MulOvfU
                | O::DivRemS
                | O::DivRemU
                | O::Call
                | O::CallIndirect
        );
        if node.has_second_result() && !two_results {
            return Err(self.err(format!("`{}` (two results) is not supported on AIR yet", node.op.op_name())));
        }
        let a0 = ir::Value(node.args[0]);
        match node.op {
            O::Tombstone | O::BlockParam | O::ResultProj => {}
            O::Const => {
                let bits = self.func.const_bits(v).unwrap_or(0);
                let x = match node.ty {
                    ir::Type::F32 => {
                        let f = self.cx.m.float();
                        self.cx.m.const_float_bits(f, bits & 0xFFFF_FFFF)
                    }
                    ir::Type::F16 => {
                        let h = self.cx.m.half();
                        self.cx.m.const_float_bits(h, bits & 0xFFFF)
                    }
                    ir::Type::Bf16 => {
                        let bf = self.ty(ir::Type::Bf16, DEVICE)?;
                        self.cx.m.const_float_bits(bf, bits & 0xFFFF)
                    }
                    t => self.int_const(t, bits as i64)?,
                };
                self.def(v, x);
            }
            O::PtrSym => {
                let sym_idx = node.args[0] as usize;
                let off_i32 = node.args[1] as i32;
                let i8t = self.int(8);
                match self.cx.ir.symbols[sym_idx].1 {
                    SymKind::Function(fi) => {
                        let fid = self.cx.funcs[fi].ok_or_else(|| self.err("function address not lowered"))?;
                        let to = self.cx.m.ptr(i8t, THREAD);
                        let x = if self.cx.m.opaque_pointers {
                            Value::Func(fid)
                        } else {
                            self.cast(Op::Bitcast, to, Value::Func(fid))
                        };
                        self.def(v, x);
                    }
                    SymKind::ExternFn(ei) => {
                        let caller = self.func.name.clone();
                        let fid = self.cx.declare_extern(ei, &caller)?;
                        let to = self.cx.m.ptr(i8t, THREAD);
                        let x = if self.cx.m.opaque_pointers {
                            Value::Func(fid)
                        } else {
                            self.cast(Op::Bitcast, to, Value::Func(fid))
                        };
                        self.def(v, x);
                    }
                    _ => {
                        let g = self.cx.global(sym_idx).map_err(|e| self.err(e))?;
                        let (elem, space) = {
                            let gl = &self.cx.m.globals[g.0 as usize];
                            (gl.elem, gl.space)
                        };
                        let i64t = self.int(64);
                        let pt = self.cx.m.ptr(i8t, space);
                        let x = if matches!(self.cx.m.type_of(elem), bc::Type::Array { .. }) {
                            let zero = self.cx.m.const_int(i64t, 0);
                            let off = self.cx.m.const_int(i64t, i64::from(off_i32));
                            let mut i = Inst::new(Op::Gep, pt, vec![Value::Global(g), zero, off]);
                            i.inbounds = true;
                            i.elem = Some(elem);
                            self.push(i)
                        } else {
                            let base = if self.cx.m.opaque_pointers {
                                Value::Global(g)
                            } else {
                                self.cast(Op::Bitcast, pt, Value::Global(g))
                            };
                            if off_i32 == 0 {
                                base
                            } else {
                                let off = self.cx.m.const_int(i64t, i64::from(off_i32));
                                self.gep_i8(base, off)
                            }
                        };
                        self.def(v, x);
                    }
                }
            }
            O::PtrAdd => {
                let p = self.val(a0)?;
                let off = if node.has_inline_imm1() {
                    let i64t = self.int(64);
                    self.cx.m.const_int(i64t, i64::from(node.inline_imm1()))
                } else {
                    let o = self.val(ir::Value(node.args[1]))?;
                    self.widen_to_i64(o)
                };
                let x = self.gep_i8(p, off);
                self.def(v, x);
            }
            O::PtrDiff => {
                let i64t = self.int(64);
                let a = self.val(a0)?;
                let b = self.val(ir::Value(node.args[1]))?;
                let ai = self.cast(Op::PtrToInt, i64t, a);
                let bi = self.cast(Op::PtrToInt, i64t, b);
                let d = self.bin(Op::Sub, i64t, ai, bi);
                let rt = self.ty(node.ty, DEVICE)?;
                let x = if rt == i64t { d } else { self.cast(Op::Trunc, rt, d) };
                self.def(v, x);
            }
            O::PtrToInt => {
                let rt = self.ty(node.ty, DEVICE)?;
                let p = self.val(a0)?;
                let x = self.cast(Op::PtrToInt, rt, p);
                self.def(v, x);
            }
            O::PtrFromInt => {
                let s = self.space(v);
                let rt = self.ty(ir::Type::Ptr, s)?;
                let iv = self.val(a0)?;
                let iv = self.widen_to_i64(iv);
                let x = self.cast(Op::IntToPtr, rt, iv);
                self.def(v, x);
            }
            O::StackSlot => {
                if let Some(mat_ty) = self.handle_tys[v.index()] {
                    // Handle-typed slot (e.g. `<64 x float>` simdgroup matrix): allocate
                    // the vector type directly in thread address space.
                    let pm = self.cx.m.ptr(mat_ty, THREAD);
                    let mut a = Inst::new(Op::Alloca, pm, Vec::new());
                    a.elem = Some(mat_ty);
                    a.align = 4;
                    let aid = self.entry_inst(a);
                    self.def(v, Value::Inst(aid));
                    return Ok(());
                }
                // `alloca [N x i8]` and its `i8*` view, both at the top of the entry block.
                let i8t = self.int(8);
                let i64t = self.int(64);
                let arr = self.cx.m.array(i8t, u64::from(node.args[0]));
                let pa = self.cx.m.ptr(arr, THREAD);
                let mut a = Inst::new(Op::Alloca, pa, Vec::new());
                a.elem = Some(arr);
                a.align = node.args[1].max(1);
                let aid = self.entry_inst(a);
                let zero = self.cx.m.const_int(i64t, 0);
                let pt = self.cx.m.ptr(i8t, THREAD);
                let mut g = Inst::new(Op::Gep, pt, vec![Value::Inst(aid), zero, zero]);
                g.inbounds = true;
                g.elem = Some(arr);
                let gid = self.entry_inst(g);
                self.def(v, Value::Inst(gid));
            }
            O::Add | O::Sub | O::Mul | O::And | O::Or | O::Xor | O::DivS | O::DivU | O::RemS | O::RemU => {
                let ty = self.ty(node.ty, DEVICE)?;
                let a = self.val(a0)?;
                let b = self.rhs(node)?;
                let op = match node.op {
                    O::Add => Op::Add,
                    O::Sub => Op::Sub,
                    O::Mul => Op::Mul,
                    O::And => Op::And,
                    O::Or => Op::Or,
                    O::Xor => Op::Xor,
                    O::DivS => Op::SDiv,
                    O::DivU => Op::UDiv,
                    O::RemS => Op::SRem,
                    _ => Op::URem,
                };
                let x = self.bin(op, ty, a, b);
                self.def(v, x);
            }
            O::Shl | O::ShrU | O::ShrS | O::Rotl | O::Rotr => {
                // Shift amounts are taken modulo the width, as on every CPU target.
                let ty = self.ty(node.ty, DEVICE)?;
                let bits = i64::from(node.ty.fixed_bits().unwrap_or(32));
                let a = self.val(a0)?;
                let mask = self.int_const(node.ty, bits - 1)?;
                let amt_const = if node.has_inline_imm1() {
                    Some(i64::from(node.inline_imm1()))
                } else {
                    self.func.const_bits(ir::Value(node.args[1])).map(|b| b as i64)
                };
                let n = match amt_const {
                    Some(c) => self.int_const(node.ty, c & (bits - 1))?,
                    None => {
                        let amt = self.rhs(node)?;
                        self.bin(Op::And, ty, amt, mask)
                    }
                };
                let x = match node.op {
                    O::Shl => self.bin(Op::Shl, ty, a, n),
                    O::ShrU => self.bin(Op::LShr, ty, a, n),
                    O::ShrS => self.bin(Op::AShr, ty, a, n),
                    _ => {
                        let zero = self.int_const(node.ty, 0)?;
                        let neg = self.bin(Op::Sub, ty, zero, n);
                        let m = self.bin(Op::And, ty, neg, mask);
                        let (l, r) = if node.op == O::Rotl { (n, m) } else { (m, n) };
                        let hi = self.bin(Op::Shl, ty, a, l);
                        let lo = self.bin(Op::LShr, ty, a, r);
                        self.bin(Op::Or, ty, hi, lo)
                    }
                };
                self.def(v, x);
            }
            O::Not | O::AndNot | O::OrNot | O::XorNot => {
                let ty = self.ty(node.ty, DEVICE)?;
                let ones = self.int_const(node.ty, -1)?;
                let a = self.val(a0)?;
                let x = match node.op {
                    O::Not => self.bin(Op::Xor, ty, a, ones),
                    O::AndNot | O::OrNot => {
                        let b = self.rhs(node)?;
                        let nb = self.bin(Op::Xor, ty, b, ones);
                        self.bin(if node.op == O::AndNot { Op::And } else { Op::Or }, ty, a, nb)
                    }
                    _ => {
                        let b = self.rhs(node)?;
                        let x = self.bin(Op::Xor, ty, a, b);
                        self.bin(Op::Xor, ty, x, ones)
                    }
                };
                self.def(v, x);
            }
            O::MulWideS | O::MulWideU | O::AddOvfS | O::AddOvfU | O::SubOvfS | O::SubOvfU | O::MulOvfS | O::MulOvfU | O::DivRemS | O::DivRemU | O::AddCarry | O::SubBorrow => self.two_results(v, node)?,
            O::FCopysign => {
                // Apple's compiler does this with masks too: |mag| with sign's sign bit.
                let ty = self.ty(node.ty, DEVICE)?;
                let (it, bits) = if matches!(node.ty, ir::Type::F16 | ir::Type::Bf16) {
                    (ir::Type::I16, 16)
                } else {
                    (ir::Type::I32, 32)
                };
                if !matches!(node.ty, ir::Type::F16 | ir::Type::Bf16 | ir::Type::F32) {
                    return Err(self.err(format!("copysign on {:?}", node.ty)));
                }
                let int = self.ty(it, DEVICE)?;
                let mag = self.val(a0)?;
                let sign = self.val(ir::Value(node.args[1]))?;
                let (m, s) = (self.cast(Op::Bitcast, int, mag), self.cast(Op::Bitcast, int, sign));
                let sign_bit = self.int_const(it, i64::MIN >> (64 - bits))?;
                let rest = self.int_const(it, !(i64::MIN >> (64 - bits)))?;
                let m = self.bin(Op::And, int, m, rest);
                let s = self.bin(Op::And, int, s, sign_bit);
                let r = self.bin(Op::Or, int, m, s);
                let x = self.cast(Op::Bitcast, ty, r);
                self.def(v, x);
            }
            O::Fshl | O::Fshr => {
                // fshl: (hi << s) | (lo >> (w - s)); fshr: (lo >> s) | (hi << (w - s)); with
                // s = amt % w, and a shift by w (poison in LLVM) selected away when s == 0.
                let t = node.ty;
                let w = i64::from(t.fixed_bits().filter(|_| t.is_int() && t != ir::Type::I1).ok_or_else(|| self.err(format!("funnel shift on {t:?}")))?);
                let ty = self.ty(t, DEVICE)?;
                let hi = self.val(a0)?;
                let lo = self.val(ir::Value(node.args[1]))?;
                let amt = self.val(self.func.aux_value(&node))?;
                let amt = self.fit_int(amt, ty);
                let mask = self.int_const(t, w - 1)?;
                let s = self.bin(Op::And, ty, amt, mask);
                let wc = self.int_const(t, w)?;
                let back = self.bin(Op::Sub, ty, wc, s);
                let r = if node.op == O::Fshl {
                    let x = self.bin(Op::Shl, ty, hi, s);
                    let y = self.bin(Op::LShr, ty, lo, back);
                    self.bin(Op::Or, ty, x, y)
                } else {
                    let x = self.bin(Op::LShr, ty, lo, s);
                    let y = self.bin(Op::Shl, ty, hi, back);
                    self.bin(Op::Or, ty, x, y)
                };
                let zero = self.int_const(t, 0)?;
                let none = self.icmp(Pred::Eq, s, zero);
                let x = self.select(none, if node.op == O::Fshl { hi } else { lo }, r);
                self.def(v, x);
            }
            // Hints with nothing to do on a GPU.
            O::MemPrefetch | O::SpinHint => {}
            O::ByteSwap => {
                // No AIR intrinsic: move each byte into place.
                let ty = self.ty(node.ty, DEVICE)?;
                let bytes = i64::from(node.ty.fixed_bits().unwrap_or(32)) / 8;
                let a = self.val(a0)?;
                let mut x = a;
                if bytes > 1 {
                    let ff = self.int_const(node.ty, 0xff)?;
                    let mut acc = None;
                    for k in 0..bytes {
                        let sh = if k == 0 {
                            a
                        } else {
                            let c = self.int_const(node.ty, 8 * k)?;
                            self.bin(Op::LShr, ty, a, c)
                        };
                        let byte = self.bin(Op::And, ty, sh, ff);
                        let dst = bytes - 1 - k;
                        let moved = if dst == 0 {
                            byte
                        } else {
                            let c = self.int_const(node.ty, 8 * dst)?;
                            self.bin(Op::Shl, ty, byte, c)
                        };
                        acc = Some(match acc {
                            None => moved,
                            Some(p) => self.bin(Op::Or, ty, p, moved),
                        });
                    }
                    x = acc.unwrap();
                }
                self.def(v, x);
            }
            O::Neg => {
                let ty = self.ty(node.ty, DEVICE)?;
                let a = self.val(a0)?;
                let x = if node.ty.is_float() {
                    let mut i = Inst::new(Op::FNeg, ty, vec![a]);
                    i.fast = self.cx.opts.fast_math;
                    self.push(i)
                } else {
                    let zero = self.int_const(node.ty, 0)?;
                    self.bin(Op::Sub, ty, zero, a)
                };
                self.def(v, x);
            }
            O::Abs => {
                let ty = self.ty(node.ty, DEVICE)?;
                let a = self.val(a0)?;
                let x = if node.ty == ir::Type::Bf16 {
                    let i16t = self.int(16);
                    let bits = self.cast(Op::Bitcast, i16t, a);
                    let mask = self.cx.m.const_int(i16t, 0x7FFF);
                    let cleared = self.bin(Op::And, i16t, bits, mask);
                    self.cast(Op::Bitcast, ty, cleared)
                } else if node.ty.is_float() {
                    let name = format!("air.fabs.{}", fsuf(node.ty));
                    self.call(&name, ty, vec![a], PURE)
                } else {
                    let zero = self.int_const(node.ty, 0)?;
                    let neg = self.bin(Op::Sub, ty, zero, a);
                    let lt = self.icmp(Pred::Slt, a, zero);
                    self.select(lt, neg, a)
                };
                self.def(v, x);
            }
            O::Clz | O::Ctz | O::Popcnt | O::BitReverse => {
                let ty = self.ty(node.ty, DEVICE)?;
                let suf = self.type_suffix(ty)?;
                let a = self.val(a0)?;
                let x = match node.op {
                    O::Clz | O::Ctz => {
                        let f = self.cx.m.const_bool(false);
                        let n = if node.op == O::Clz { "clz" } else { "ctz" };
                        self.call(&format!("air.{n}.{suf}"), ty, vec![a, f], PURE)
                    }
                    O::Popcnt => self.call(&format!("air.popcount.{suf}"), ty, vec![a], PURE),
                    _ => self.call(&format!("air.reverse_bits.{suf}"), ty, vec![a], PURE),
                };
                self.def(v, x);
            }
            O::MinS | O::MinU | O::MaxS | O::MaxU | O::AddSatS | O::AddSatU | O::SubSatS | O::SubSatU => {
                let ty = self.ty(node.ty, DEVICE)?;
                let suf = self.type_suffix(ty)?;
                let (name, sign) = match node.op {
                    O::MinS => ("min", "s"),
                    O::MinU => ("min", "u"),
                    O::MaxS => ("max", "s"),
                    O::MaxU => ("max", "u"),
                    O::AddSatS => ("add_sat", "s"),
                    O::AddSatU => ("add_sat", "u"),
                    O::SubSatS => ("sub_sat", "s"),
                    _ => ("sub_sat", "u"),
                };
                let a = self.val(a0)?;
                let b = self.rhs(node)?;
                let x = self.call(&format!("air.{name}.{sign}.{suf}"), ty, vec![a, b], PURE);
                self.def(v, x);
            }
            O::ICmp => {
                let a = self.val(a0)?;
                let b = if node.has_inline_imm1() {
                    let t = self.func.insts[a0.index()].ty;
                    self.int_const(t, i64::from(node.inline_imm1()))?
                } else {
                    self.val(ir::Value(node.args[1]))?
                };
                let pred = match IntCC::from_raw(node.subop).ok_or_else(|| self.err("bad IntCC"))? {
                    IntCC::Eq => Pred::Eq,
                    IntCC::Ne => Pred::Ne,
                    IntCC::Slt => Pred::Slt,
                    IntCC::Sle => Pred::Sle,
                    IntCC::Sgt => Pred::Sgt,
                    IntCC::Sge => Pred::Sge,
                    IntCC::Ult => Pred::Ult,
                    IntCC::Ule => Pred::Ule,
                    IntCC::Ugt => Pred::Ugt,
                    IntCC::Uge => Pred::Uge,
                };
                let x = self.icmp(pred, a, b);
                self.def(v, x);
            }
            O::FromFloatSatS | O::FromFloatSatU => {
                // fptosi / fptoui with the out-of-range and NaN cases selected away.
                let signed = node.op == O::FromFloatSatS;
                let t = node.ty;
                let bits = i32::from(t.fixed_bits().unwrap_or(32));
                if !t.is_int() || t == ir::Type::I1 || bits > 64 {
                    return Err(self.err(format!("from_float.sat to {t:?}")));
                }
                let to = self.ty(t, DEVICE)?;
                let mut x = self.val(a0)?;
                let f = self.cx.m.float();
                if matches!(self.func.insts[a0.index()].ty, ir::Type::F16 | ir::Type::Bf16) {
                    // Every f16 / bf16 is an exact f32, so saturate in f32.
                    x = self.cast(Op::FPExt, f, x);
                }
                // The limits as powers of two, exact in f32.
                let pow2 = |e: i32| f32::from_bits(((e + 127) as u32) << 23);
                let (lo, hi) = if signed { (-pow2(bits - 1), pow2(bits - 1)) } else { (0.0, pow2(bits)) };
                let (min, max) = if signed {
                    (i64::MIN >> (64 - bits), i64::MAX >> (64 - bits))
                } else {
                    (0, if bits == 64 { -1 } else { (1i64 << bits) - 1 })
                };
                let lo_c = self.cx.m.const_float_bits(f, u64::from(lo.to_bits()));
                let hi_c = self.cx.m.const_float_bits(f, u64::from(hi.to_bits()));
                let raw = self.cast(if signed { Op::FPToSI } else { Op::FPToUI }, to, x);
                let (min_c, max_c, zero) = (self.int_const(t, min)?, self.int_const(t, max)?, self.int_const(t, 0)?);
                let too_big = self.fcmp(Pred::FOge, x, hi_c);
                let too_small = self.fcmp(Pred::FOlt, x, lo_c);
                let nan = self.fcmp(Pred::FUno, x, x);
                let r = self.select(too_big, max_c, raw);
                let r = self.select(too_small, min_c, r);
                let r = self.select(nan, zero, r);
                self.def(v, r);
            }
            O::FCmp => {
                let a = self.val(a0)?;
                let b = self.val(ir::Value(node.args[1]))?;
                let pred = match FloatCC::from_raw(node.subop).ok_or_else(|| self.err("bad FloatCC"))? {
                    FloatCC::Eq => Pred::FOeq,
                    FloatCC::Ne => Pred::FUne,
                    FloatCC::Lt => Pred::FOlt,
                    FloatCC::Le => Pred::FOle,
                    FloatCC::Gt => Pred::FOgt,
                    FloatCC::Ge => Pred::FOge,
                    FloatCC::Ord => Pred::FOrd,
                    FloatCC::Uno => Pred::FUno,
                };
                let i1 = self.int(1);
                let mut i = Inst::new(Op::FCmp, i1, vec![a, b]);
                i.pred = Some(pred);
                i.fast = self.cx.opts.fast_math;
                let x = self.push(i);
                self.def(v, x);
            }
            O::V128Splat
            | O::V128ExtractLane
            | O::V128ReplaceLane
            | O::V128Add
            | O::V128Sub
            | O::V128Mul
            | O::V128Fma
            | O::V128Bitselect
            | O::V128Bitmask
            | O::V128ReduceAdd
            | O::V128ReduceMin
            | O::V128ReduceMax
            | O::V128Swizzle
            | O::V128Shuffle => self.v128(v, node)?,
            O::Select => {
                let c = self.val(self.func.aux_value(&node))?;
                let t = self.val(a0)?;
                let e = self.val(ir::Value(node.args[1]))?;
                let x = self.select(c, t, e);
                self.def(v, x);
            }
            O::ExtU | O::ExtS | O::Trunc | O::Bitcast | O::FloatFromIntS | O::FloatFromIntU | O::FromFloatTruncS
            | O::FromFloatTruncU => {
                let to = self.ty(node.ty, DEVICE)?;
                let a = self.val(a0)?;
                let src = self.func.insts[a0.index()].ty;
                let op = match node.op {
                    O::ExtU => Op::ZExt,
                    O::ExtS => Op::SExt,
                    O::Trunc if node.ty.is_float() => {
                        let x = if node.ty == ir::Type::Bf16 {
                            let f32t = self.cx.m.float();
                            let w = self.cast(Op::FPExt, f32t, a);
                            let r = self.call("air.trunc.f32", f32t, vec![w], PURE);
                            self.cast(Op::FPTrunc, to, r)
                        } else {
                            let name = format!("air.trunc.{}", fsuf(node.ty));
                            self.call(&name, to, vec![a], PURE)
                        };
                        self.def(v, x);
                        return Ok(());
                    }
                    O::Trunc => Op::Trunc,
                    O::Bitcast => {
                        if src == ir::Type::Ptr && node.ty == ir::Type::Ptr {
                            let s_from = self.space(a0);
                            let s_to = self.space(v);
                            let dst_ty = self.ty(ir::Type::Ptr, s_to)?;
                            let x = if s_from == s_to { a } else { self.cast(Op::AddrSpaceCast, dst_ty, a) };
                            self.def(v, x);
                            return Ok(());
                        } else if src == ir::Type::Ptr {
                            let i64t = self.int(64);
                            let pi = self.cast(Op::PtrToInt, i64t, a);
                            let x = if to == i64t { pi } else { self.cast(Op::Bitcast, to, pi) };
                            self.def(v, x);
                            return Ok(());
                        } else if node.ty == ir::Type::Ptr {
                            let s_to = self.space(v);
                            let dst_ty = self.ty(ir::Type::Ptr, s_to)?;
                            let i64t = self.int(64);
                            let iv = if self.vty(a) == i64t { a } else { self.cast(Op::Bitcast, i64t, a) };
                            let x = self.cast(Op::IntToPtr, dst_ty, iv);
                            self.def(v, x);
                            return Ok(());
                        }
                        Op::Bitcast
                    }
                    // Apple's compiler converts between half/bfloat and integers with
                    // `air.convert.*`, not `sitofp` / `fptosi`.
                    O::FloatFromIntS | O::FloatFromIntU | O::FromFloatTruncS | O::FromFloatTruncU
                        if matches!(node.ty, ir::Type::F16 | ir::Type::Bf16)
                            || matches!(src, ir::Type::F16 | ir::Type::Bf16) =>
                    {
                        let flt = if matches!(node.ty, ir::Type::F16 | ir::Type::Bf16) { node.ty } else { src };
                        let int = if flt == node.ty { src } else { node.ty };
                        let bits = int.fixed_bits().unwrap_or(32);
                        let fs = if flt == ir::Type::Bf16 { "bf16" } else { "f16" };
                        let k = if matches!(node.op, O::FloatFromIntS | O::FromFloatTruncS) { "s" } else { "u" };
                        let name = if flt == node.ty {
                            format!("air.convert.f.{fs}.{k}.i{bits}")
                        } else {
                            format!("air.convert.{k}.i{bits}.f.{fs}")
                        };
                        let x = self.call(&name, to, vec![a], PURE);
                        self.def(v, x);
                        return Ok(());
                    }
                    O::FloatFromIntS => Op::SIToFP,
                    O::FloatFromIntU => Op::UIToFP,
                    O::FromFloatTruncS => Op::FPToSI,
                    _ => Op::FPToUI,
                };
                let x = if src == node.ty { a } else { self.cast(op, to, a) };
                self.def(v, x);
            }
            O::FloatPromote | O::FloatDemote => {
                let to = self.ty(node.ty, DEVICE)?;
                let a = self.val(a0)?;
                let op = if node.op == O::FloatPromote { Op::FPExt } else { Op::FPTrunc };
                let x = self.cast(op, to, a);
                self.def(v, x);
            }
            O::FAdd | O::FSub | O::FMul | O::FDiv => {
                let ty = self.ty(node.ty, DEVICE)?;
                let a = self.val(a0)?;
                let b = self.val(ir::Value(node.args[1]))?;
                let op = match node.op {
                    O::FAdd => Op::FAdd,
                    O::FSub => Op::FSub,
                    O::FMul => Op::FMul,
                    _ => Op::FDiv,
                };
                let x = self.bin(op, ty, a, b);
                self.def(v, x);
            }
            O::FSqrt | O::FFloor | O::FCeil | O::FTrunc | O::FNearest => {
                let ty = self.ty(node.ty, DEVICE)?;
                let a = self.val(a0)?;
                // `half` has no `fast_` forms; `bfloat` promotes to `float`.
                let fast = self.cx.opts.fast_math && matches!(node.ty, ir::Type::F32 | ir::Type::Bf16);
                let base = match node.op {
                    O::FSqrt => if fast { "fast_sqrt" } else { "sqrt" },
                    O::FFloor => "floor",
                    O::FCeil => "ceil",
                    O::FTrunc => "trunc",
                    _ => "rint",
                };
                let x = if node.ty == ir::Type::Bf16 {
                    let f32t = self.cx.m.float();
                    let w = self.cast(Op::FPExt, f32t, a);
                    let r = self.call(&format!("air.{base}.f32"), f32t, vec![w], PURE);
                    self.cast(Op::FPTrunc, ty, r)
                } else {
                    let name = format!("air.{base}.{}", fsuf(node.ty));
                    self.call(&name, ty, vec![a], PURE)
                };
                self.def(v, x);
            }
            O::FMin | O::FMax => {
                let ty = self.ty(node.ty, DEVICE)?;
                let a = self.val(a0)?;
                let b = self.val(ir::Value(node.args[1]))?;
                let base = if node.op == O::FMin { "fmin" } else { "fmax" };
                let x = if node.ty == ir::Type::Bf16 {
                    let f32t = self.cx.m.float();
                    let (wa, wb) = (self.cast(Op::FPExt, f32t, a), self.cast(Op::FPExt, f32t, b));
                    let r = self.call(&format!("air.{base}.f32"), f32t, vec![wa, wb], PURE);
                    self.cast(Op::FPTrunc, ty, r)
                } else {
                    let name = format!("air.{base}.{}", fsuf(node.ty));
                    self.call(&name, ty, vec![a, b], PURE)
                };
                self.def(v, x);
            }
            O::FFma => {
                let ty = self.ty(node.ty, DEVICE)?;
                let a = self.val(a0)?;
                let b = self.val(ir::Value(node.args[1]))?;
                let c = self.val(self.func.aux_value(&node))?;
                let x = if node.ty == ir::Type::Bf16 {
                    let f32t = self.cx.m.float();
                    let (wa, wb, wc) = (
                        self.cast(Op::FPExt, f32t, a),
                        self.cast(Op::FPExt, f32t, b),
                        self.cast(Op::FPExt, f32t, c),
                    );
                    let r = self.call("air.fma.f32", f32t, vec![wa, wb, wc], PURE);
                    self.cast(Op::FPTrunc, ty, r)
                } else {
                    let name = format!("air.fma.{}", fsuf(node.ty));
                    self.call(&name, ty, vec![a, b, c], PURE)
                };
                self.def(v, x);
            }
            O::FMath => {
                let op = MathOp::from_raw(node.subop).ok_or_else(|| self.err("bad MathOp"))?;
                // `half` has no `fast_` forms; `bfloat` computes in `f32` and demotes.
                let fast = (node.subop & MathOp::FAST != 0 || self.cx.opts.fast_math)
                    && matches!(node.ty, ir::Type::F32 | ir::Type::Bf16);
                let ty = self.ty(node.ty, DEVICE)?;
                let x = if node.ty == ir::Type::Bf16 {
                    let f32t = self.cx.m.float();
                    let mut args = vec![self.cast(Op::FPExt, f32t, self.val(a0)?)];
                    if op.arity() == 2 {
                        let b = self.val(ir::Value(node.args[1]))?;
                        args.push(self.cast(Op::FPExt, f32t, b));
                    }
                    let name = format!("air.{}{}.f32", if fast { "fast_" } else { "" }, op.as_str());
                    let r = self.call(&name, f32t, args, PURE);
                    self.cast(Op::FPTrunc, ty, r)
                } else {
                    let mut args = vec![self.val(a0)?];
                    if op.arity() == 2 {
                        args.push(self.val(ir::Value(node.args[1]))?);
                    }
                    let name = format!("air.{}{}.{}", if fast { "fast_" } else { "" }, op.as_str(), fsuf(node.ty));
                    self.call(&name, ty, args, PURE)
                };
                self.def(v, x);
            }
            _ => self.inst_mem_ctl(v, node)?,
        }
        Ok(())
    }
}
