//! SIMD vector lowering (`v32`, `v64`, `v128`) for AIR.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use obsidian_ir as ir;
use obsidian_llvm_bc::{self as bc, Inst, Op, Pred, TypeId, Value};

use crate::spaces::DEVICE;
use crate::AirError;
use super::{fsuf, Fx, PURE};

impl Fx<'_, '_> {
    /// `<N x T>` for a lane kind.
    fn lanes_ty(&mut self, lane: ir::SimdLane) -> Result<TypeId, AirError> {
        let elem = self.ty(lane.elem_type(), DEVICE)?;
        Ok(self.cx.m.vector(elem, u32::from(lane.lane_count())))
    }

    /// The same-width integer lanes of `lane` (`f32x4` → `i32x4`, `f16x4` → `i16x4`, etc.).
    fn int_lanes(lane: ir::SimdLane) -> ir::SimdLane {
        use ir::SimdLane as L;
        match lane {
            L::F32x4 => L::I32x4,
            L::F64x2 => L::I64x2,
            L::F16x8 | L::Bf16x8 => L::I16x8,
            L::F32x2 => L::I32x2,
            L::F16x4 | L::Bf16x4 => L::I16x4,
            L::F16x2 | L::Bf16x2 => L::I16x2,
            l => l,
        }
    }

    /// A vector value viewed as `lane`'s vector type.
    fn as_lanes(&mut self, v: Value, lane: ir::SimdLane) -> Result<Value, AirError> {
        let t = self.lanes_ty(lane)?;
        Ok(if self.vty(v) == t { v } else { self.cast(Op::Bitcast, t, v) })
    }

    /// A lane vector back in its IR carrier shape (`v32`, `v64`, or `v128`).
    pub(super) fn to_vec_carrier(&mut self, vty: ir::Type, x: Value) -> Result<Value, AirError> {
        let t = self.ty(vty, DEVICE)?;
        Ok(if self.vty(x) == t { x } else { self.cast(Op::Bitcast, t, x) })
    }

    fn v128_operand(&mut self, v: ir::Value, lane: ir::SimdLane) -> Result<Value, AirError> {
        let x = self.val(v)?;
        self.as_lanes(x, lane)
    }

    fn extract(&mut self, vec: Value, i: i64) -> Value {
        let vt = self.vty(vec);
        let elem = match self.cx.m.type_of(vt) {
            bc::Type::Vector { elem, .. } => *elem,
            _ => unreachable!("extractelement from a non-vector"),
        };
        let idx = self.i32c(i);
        self.push(Inst::new(Op::ExtractElement, elem, vec![vec, idx]))
    }

    fn insert(&mut self, vec: Value, x: Value, i: Value) -> Value {
        let t = self.vty(vec);
        self.push(Inst::new(Op::InsertElement, t, vec![vec, x, i]))
    }

    fn shuffle(&mut self, a: Value, b: Value, mask: Vec<i32>) -> Value {
        let vt = self.vty(a);
        let elem = match self.cx.m.type_of(vt) {
            bc::Type::Vector { elem, .. } => *elem,
            _ => unreachable!("shufflevector of a non-vector"),
        };
        let t = self.cx.m.vector(elem, mask.len() as u32);
        let mut i = Inst::new(Op::ShuffleVector, t, vec![a, b]);
        i.indices = mask;
        self.push(i)
    }

    /// Lowers the `v32.*`, `v64.*`, and `v128.*` operations.
    pub(super) fn v128(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), AirError> {
        use ir::Opcode as O;
        let lane = ir::SimdLane::from_raw(node.subop & 0x7f).ok_or_else(|| self.err("bad vector lane kind"))?;
        if lane == ir::SimdLane::F64x2 {
            return Err(self.err("Apple GPUs have no f64"));
        }
        let vty = if node.op == O::V128Bitselect { node.ty } else { lane.vec_type() };
        let float = lane.is_float();
        let n = i64::from(lane.lane_count());
        let a0 = ir::Value(node.args[0]);
        let a1 = ir::Value(node.args[1]);
        let a2 = ir::Value(node.aux16 as u16 as u32);
        let x = match node.op {
            O::V128Splat => {
                let s = self.val(a0)?;
                let t = self.lanes_ty(lane)?;
                let undef = self.cx.m.undef(t);
                let zero = self.i32c(0);
                let one = self.insert(undef, s, zero);
                let splat = self.shuffle(one, undef, vec![0; n as usize]);
                self.to_vec_carrier(vty, splat)?
            }
            O::V128ExtractLane => {
                let a = self.v128_operand(a0, lane)?;
                self.extract(a, i64::from(node.aux16))
            }
            O::V128ReplaceLane => {
                let a = self.v128_operand(a0, lane)?;
                let s = self.val(a1)?;
                let idx = self.i32c(i64::from(node.aux16));
                let r = self.insert(a, s, idx);
                self.to_vec_carrier(vty, r)?
            }
            O::V128Add | O::V128Sub | O::V128Mul => {
                let a = self.v128_operand(a0, lane)?;
                let b = self.v128_operand(a1, lane)?;
                let op = match (node.op, float) {
                    (O::V128Add, false) => Op::Add,
                    (O::V128Sub, false) => Op::Sub,
                    (O::V128Mul, false) => Op::Mul,
                    (O::V128Add, true) => Op::FAdd,
                    (O::V128Sub, true) => Op::FSub,
                    _ => Op::FMul,
                };
                let t = self.lanes_ty(lane)?;
                let r = self.bin(op, t, a, b);
                self.to_vec_carrier(vty, r)?
            }
            O::V128Fma => {
                let a = self.v128_operand(a0, lane)?;
                let b = self.v128_operand(a1, lane)?;
                let c = self.v128_operand(a2, lane)?;
                let t = self.lanes_ty(lane)?;
                let direct = match lane {
                    ir::SimdLane::F32x4 => Some("air.fma.v4f32"),
                    ir::SimdLane::F32x2 => Some("air.fma.v2f32"),
                    ir::SimdLane::F16x4 => Some("air.fma.v4f16"),
                    ir::SimdLane::F16x2 => Some("air.fma.v2f16"),
                    _ => None,
                };
                let r = if let Some(name) = direct {
                    self.call(name, t, vec![a, b, c], PURE)
                } else {
                    let et = self.ty(lane.elem_type(), DEVICE)?;
                    let f32t = self.cx.m.float();
                    let mut acc = self.cx.m.undef(t);
                    for i in 0..n {
                        let (ea, eb, ec) = (self.extract(a, i), self.extract(b, i), self.extract(c, i));
                        let er = if lane.elem_type() == ir::Type::Bf16 {
                            let (fa, fb, fc) = (
                                self.cast(Op::FPExt, f32t, ea),
                                self.cast(Op::FPExt, f32t, eb),
                                self.cast(Op::FPExt, f32t, ec),
                            );
                            let fr = self.call("air.fma.f32", f32t, vec![fa, fb, fc], PURE);
                            self.cast(Op::FPTrunc, et, fr)
                        } else {
                            self.call(&format!("air.fma.{}", fsuf(lane.elem_type())), et, vec![ea, eb, ec], PURE)
                        };
                        let at = self.i32c(i);
                        acc = self.insert(acc, er, at);
                    }
                    acc
                };
                self.to_vec_carrier(vty, r)?
            }
            O::V128Bitselect => {
                // b ^ ((a ^ b) & mask): the bits of `a` where `mask` is set, else `b`'s.
                let mask = self.val(a2)?;
                let a = self.val(a0)?;
                let b = self.val(a1)?;
                let t = self.vty(a);
                let d = self.bin(Op::Xor, t, a, b);
                let d = self.bin(Op::And, t, d, mask);
                self.bin(Op::Xor, t, b, d)
            }
            O::V128Bitmask => {
                let ints = Self::int_lanes(lane);
                let a = self.v128_operand(a0, ints)?;
                let i32t = self.int(32);
                let zero_lane = self.int_const(ints.elem_type(), 0)?;
                let mut acc = self.i32c(0);
                for i in 0..n {
                    let e = self.extract(a, i);
                    let neg = self.icmp(Pred::Slt, e, zero_lane);
                    let bit = self.cast(Op::ZExt, i32t, neg);
                    let sh = self.i32c(i);
                    let bit = self.bin(Op::Shl, i32t, bit, sh);
                    acc = self.bin(Op::Or, i32t, acc, bit);
                }
                acc
            }
            O::V128ReduceAdd | O::V128ReduceMin | O::V128ReduceMax => {
                let a = self.v128_operand(a0, lane)?;
                let elem_ir = lane.elem_type();
                let et = self.ty(elem_ir, DEVICE)?;
                let f32t = self.cx.m.float();
                let signed = node.subop & 0x80 != 0;
                let mut acc = self.extract(a, 0);
                for i in 1..n {
                    let e = self.extract(a, i);
                    acc = match (node.op, float) {
                        (O::V128ReduceAdd, false) => self.bin(Op::Add, et, acc, e),
                        (O::V128ReduceAdd, true) => self.bin(Op::FAdd, et, acc, e),
                        (_, true) => {
                            let op_name = if node.op == O::V128ReduceMin { "fmin" } else { "fmax" };
                            if elem_ir == ir::Type::Bf16 {
                                let (fa, fb) = (self.cast(Op::FPExt, f32t, acc), self.cast(Op::FPExt, f32t, e));
                                let fr = self.call(&format!("air.{op_name}.f32"), f32t, vec![fa, fb], PURE);
                                self.cast(Op::FPTrunc, et, fr)
                            } else {
                                self.call(&format!("air.{op_name}.{}", fsuf(elem_ir)), et, vec![acc, e], PURE)
                            }
                        }
                        (op, false) => {
                            let pred = match (op == O::V128ReduceMin, signed) {
                                (true, true) => Pred::Slt,
                                (true, false) => Pred::Ult,
                                (false, true) => Pred::Sgt,
                                (false, false) => Pred::Ugt,
                            };
                            let keep = self.icmp(pred, acc, e);
                            self.select(keep, acc, e)
                        }
                    };
                }
                acc
            }
            O::V128Swizzle => {
                let (bytes, count) = match vty {
                    ir::Type::V32 => (ir::SimdLane::I8x4, 4i64),
                    ir::Type::V64 => (ir::SimdLane::I8x8, 8i64),
                    _ => (ir::SimdLane::I8x16, 16i64),
                };
                let table = self.v128_operand(a0, bytes)?;
                let idx = self.v128_operand(a1, bytes)?;
                let (i8t, i32t) = (self.int(8), self.int(32));
                let t = self.lanes_ty(bytes)?;
                let mut acc = self.cx.m.undef(t);
                let (limit, mask_c, zero) = (
                    self.cx.m.const_int(i8t, count),
                    self.cx.m.const_int(i8t, count - 1),
                    self.cx.m.const_int(i8t, 0),
                );
                for i in 0..count {
                    let k = self.extract(idx, i);
                    let in_range = self.icmp(Pred::Ult, k, limit);
                    let k = self.bin(Op::And, i8t, k, mask_c);
                    let k = self.cast(Op::ZExt, i32t, k);
                    let b = self.push(Inst::new(Op::ExtractElement, i8t, vec![table, k]));
                    let b = self.select(in_range, b, zero);
                    let at = self.i32c(i);
                    acc = self.insert(acc, b, at);
                }
                self.to_vec_carrier(vty, acc)?
            }
            _ => {
                // V128Shuffle: 4 / 8 / 16 byte indices into a ++ b, from the constant pool.
                let (bytes, count) = match vty {
                    ir::Type::V32 => (ir::SimdLane::I8x4, 4usize),
                    ir::Type::V64 => (ir::SimdLane::I8x8, 8usize),
                    _ => (ir::SimdLane::I8x16, 16usize),
                };
                let at = node.aux16 as u16 as usize;
                let word = |k: usize| self.func.const_pool.get(at + k).copied().unwrap_or(0).to_le_bytes();
                let mask: Vec<i32> = word(0).iter().chain(&word(1)).take(count).map(|&b| i32::from(b)).collect();
                let a = self.v128_operand(a0, bytes)?;
                let b = self.v128_operand(a1, bytes)?;
                let r = self.shuffle(a, b, mask);
                self.to_vec_carrier(vty, r)?
            }
        };
        self.def(v, x);
        Ok(())
    }
}
