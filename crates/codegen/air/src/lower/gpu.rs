//! GPU subgroup/quad/barrier operations and `air.*` target intrinsics (textures, samplers, 8×8 MMA).

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use obsidian_ir as ir;
use obsidian_ir::GpuOp;
use obsidian_llvm_bc::{Attr, Inst, Op, Value};

use crate::spaces::{self, CONSTANT, DEVICE, GROUP};
use crate::AirError;
use super::builtins::Builtin;
use super::{Fx, ATOMIC, CONVERGENT};

impl Fx<'_, '_> {
    pub(super) fn gpu(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), AirError> {
        let op = GpuOp::from_raw(node.subop).ok_or_else(|| self.err("bad GpuOp"))?;
        if let Some((b, comp)) = Builtin::of(op) {
            let bv = *self.builtin_vals.get(&b).ok_or_else(|| self.err("builtin not threaded"))?;
            let x = if self.cx.builtins.is_vector(b) {
                let i32t = self.int(32);
                let c = self.i32c(i64::from(comp));
                self.push(Inst::new(Op::ExtractElement, i32t, vec![bv, c]))
            } else {
                bv
            };
            self.def(v, x);
            return Ok(());
        }
        let void = self.void();
        match op {
            GpuOp::Barrier => {
                let (f, one) = (self.i32c(i64::from(node.args[0])), self.i32c(1));
                self.call("air.wg.barrier", void, vec![f, one], CONVERGENT);
            }
            GpuOp::SubgroupBarrier => {
                let (f, one) = (self.i32c(i64::from(node.args[0])), self.i32c(1));
                self.call("air.simdgroup.barrier", void, vec![f, one], CONVERGENT);
            }
            GpuOp::IsFirst => {
                let i1 = self.int(1);
                let x = self.call("air.simd_is_first", i1, Vec::new(), CONVERGENT);
                self.def(v, x);
            }
            GpuOp::Ballot | GpuOp::Any | GpuOp::All | GpuOp::QuadBallot | GpuOp::QuadAny | GpuOp::QuadAll => {
                let c = self.val(ir::Value(node.args[0]))?;
                let (i1t, i64t) = (self.int(1), self.int(64));
                let x = match op {
                    GpuOp::Ballot => self.call("air.simd_ballot.i64", i64t, vec![c], CONVERGENT),
                    GpuOp::Any => self.call("air.simd_any", i1t, vec![c], CONVERGENT),
                    GpuOp::All => self.call("air.simd_all", i1t, vec![c], CONVERGENT),
                    GpuOp::QuadBallot => {
                        let i16t = self.int(16);
                        let raw = self.call("air.quad_ballot", i16t, vec![c], CONVERGENT);
                        let mask = self.cx.m.const_int(i16t, 15);
                        let masked = self.bin(Op::And, i16t, raw, mask);
                        self.cast(Op::ZExt, i64t, masked)
                    }
                    GpuOp::QuadAny => self.call("air.quad_any", i1t, vec![c], CONVERGENT),
                    _ => self.call("air.quad_all", i1t, vec![c], CONVERGENT),
                };
                self.def(v, x);
            }
            _ => {
                use GpuOp as G;
                let ty = self.ty(node.ty, DEVICE)?;
                let is_int = !node.ty.is_float();
                let (name, sign) = match op {
                    G::QuadShuffle => ("quad_shuffle", "s"),
                    G::QuadShuffleXor => ("quad_shuffle_xor", "s"),
                    G::QuadShuffleUp => ("quad_shuffle_up", "s"),
                    G::QuadShuffleDown => ("quad_shuffle_down", "s"),
                    G::QuadBroadcast => ("quad_broadcast", "s"),
                    G::QuadReduceAdd => ("quad_sum", "s"),
                    G::QuadReduceMin | G::QuadReduceMinS => ("quad_min", "s"),
                    G::QuadReduceMax | G::QuadReduceMaxS => ("quad_max", "s"),
                    G::QuadReduceMinU => ("quad_min", "u"),
                    G::QuadReduceMaxU => ("quad_max", "u"),
                    G::Shuffle => ("simd_shuffle", "s"),
                    G::ShuffleXor => ("simd_shuffle_xor", "s"),
                    G::ShuffleUp => ("simd_shuffle_up", "s"),
                    G::ShuffleDown => ("simd_shuffle_down", "s"),
                    G::Broadcast => ("simd_broadcast", "s"),
                    G::BroadcastFirst => ("simd_broadcast_first", "s"),
                    G::ReduceAdd => ("simd_sum", "s"),
                    G::ReduceMin | G::ReduceMinS => ("simd_min", "s"),
                    G::ReduceMax | G::ReduceMaxS => ("simd_max", "s"),
                    G::ReduceMinU => ("simd_min", "u"),
                    G::ReduceMaxU => ("simd_max", "u"),
                    G::ScanInclAdd => ("simd_prefix_inclusive_sum", "s"),
                    _ => ("simd_prefix_exclusive_sum", "s"),
                };
                if is_int && matches!(op, G::ReduceMin | G::ReduceMax | G::QuadReduceMin | G::QuadReduceMax) {
                    return Err(self.err("integer gpu.reduce.min/max need a sign: reduce.min_s, reduce.min_u"));
                }
                if node.ty == ir::Type::Bf16 {
                    let arg0 = self.val(ir::Value(node.args[0]))?;
                    let is_move = matches!(
                        op,
                        G::QuadShuffle
                            | G::QuadShuffleXor
                            | G::QuadShuffleUp
                            | G::QuadShuffleDown
                            | G::QuadBroadcast
                            | G::Shuffle
                            | G::ShuffleXor
                            | G::ShuffleUp
                            | G::ShuffleDown
                            | G::Broadcast
                            | G::BroadcastFirst
                    );
                    let x = if is_move {
                        let i16t = self.int(16);
                        let bits = self.cast(Op::Bitcast, i16t, arg0);
                        let mut args = vec![bits];
                        if op.operand_count() == 2 {
                            let lane = self.val(ir::Value(node.args[1]))?;
                            args.push(self.cast(Op::Trunc, i16t, lane));
                        }
                        let r = self.call(&format!("air.{name}.s.i16"), i16t, args, CONVERGENT);
                        self.cast(Op::Bitcast, ty, r)
                    } else {
                        let f32t = self.cx.m.float();
                        let w = self.cast(Op::FPExt, f32t, arg0);
                        let r = self.call(&format!("air.{name}.f32"), f32t, vec![w], CONVERGENT);
                        self.cast(Op::FPTrunc, ty, r)
                    };
                    self.def(v, x);
                    return Ok(());
                }
                let suf = self.type_suffix(ty)?;
                let full = if is_int { format!("air.{name}.{sign}.{suf}") } else { format!("air.{name}.{suf}") };
                let mut args = vec![self.val(ir::Value(node.args[0]))?];
                if op.operand_count() == 2 {
                    // The shuffles take their lane as a ushort.
                    let lane = self.val(ir::Value(node.args[1]))?;
                    let i16t = self.int(16);
                    args.push(self.cast(Op::Trunc, i16t, lane));
                }
                let x = self.call(&full, ty, args, CONVERGENT);
                self.def(v, x);
            }
        }
        Ok(())
    }

    fn tex_access_code(&self, tex: ir::Value, default: i64) -> i64 {
        if let Some(k) = &self.func.attrs.kernel {
            if let Some(idx) = self.func.blocks[0].params.iter().position(|&p| p == tex) {
                if let Some(p) = k.params.get(idx) {
                    return match p.access {
                        ir::Access::Read => 1,
                        ir::Access::Write => 2,
                        ir::Access::ReadWrite => 3,
                        ir::Access::Sample => 0,
                    };
                }
            }
        }
        default
    }

    pub(super) fn target_intrinsic(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), AirError> {
        use obsidian_ir::intrinsics::air::AirIntrinsic as A;
        let id = node.aux16 as u16;
        let intr = A::from_id(id).ok_or_else(|| self.err(format!("unknown target intrinsic id {id}")))?;
        let ir_args = self.func.value_lists[node.args[0] as usize].clone();
        match intr {
            A::ReadTexture2dF32 | A::ReadTexture2dU32 => {
                let tex_v = ir_args[0];
                let tex_raw = self.val(tex_v)?;
                let t2d = self.cx.tex2d_type();
                let tex = self.typed_ptr(tex_raw, t2d);
                let coord = self.val(ir_args[1])?;
                let i32t = self.int(32);
                let i8t = self.int(8);
                let coord_ty = self.cx.m.vector(i32t, 2);
                let coord = if self.vty(coord) == coord_ty { coord } else { self.cast(Op::Bitcast, coord_ty, coord) };
                let (zero, acc) = (self.i32c(0), self.i32c(self.tex_access_code(tex_v, 1)));
                let (name, vec_ty) = if intr == A::ReadTexture2dF32 {
                    let f32t = self.cx.m.float();
                    ("air.read_texture_2d.v4f32", self.cx.m.vector(f32t, 4))
                } else {
                    ("air.read_texture_2d.u.v4i32", self.cx.m.vector(i32t, 4))
                };
                let ret_ty = self.cx.m.struct_type(None, vec![vec_ty, i8t], false);
                let pair = self.call(name, ret_ty, vec![tex, coord, zero, acc], &[Attr::NoUnwind, Attr::ReadOnly]);
                let mut ev = Inst::new(Op::ExtractValue, vec_ty, vec![pair]);
                ev.indices = vec![0];
                let res = self.push(ev);
                let carrier = self.to_vec_carrier(ir::Type::V128, res)?;
                self.def(v, carrier);
            }
            A::WriteTexture2dF32 | A::WriteTexture2dU32 => {
                let tex_v = ir_args[0];
                let tex_raw = self.val(tex_v)?;
                let t2d = self.cx.tex2d_type();
                let tex = self.typed_ptr(tex_raw, t2d);
                let coord = self.val(ir_args[1])?;
                let val_raw = self.val(ir_args[2])?;
                let i32t = self.int(32);
                let coord_ty = self.cx.m.vector(i32t, 2);
                let coord = if self.vty(coord) == coord_ty { coord } else { self.cast(Op::Bitcast, coord_ty, coord) };
                let (name, vec_ty) = if intr == A::WriteTexture2dF32 {
                    let f32t = self.cx.m.float();
                    ("air.write_texture_2d.v4f32", self.cx.m.vector(f32t, 4))
                } else {
                    ("air.write_texture_2d.u.v4i32", self.cx.m.vector(i32t, 4))
                };
                let val = if self.vty(val_raw) == vec_ty { val_raw } else { self.cast(Op::Bitcast, vec_ty, val_raw) };
                let (zero, acc) = (self.i32c(0), self.i32c(self.tex_access_code(tex_v, 2)));
                let void = self.void();
                self.call(name, void, vec![tex, coord, val, zero, acc], &[Attr::NoUnwind]);
            }
            A::SampleTexture2dF32 => {
                let tex_raw = self.val(ir_args[0])?;
                let samp_raw = self.val(ir_args[1])?;
                let uv_raw = self.val(ir_args[2])?;
                let t2d = self.cx.tex2d_type();
                let st = self.cx.sampler_type();
                let tex = self.typed_ptr(tex_raw, t2d);
                let samp = self.typed_ptr(samp_raw, st);
                let f32t = self.cx.m.float();
                let i32t = self.int(32);
                let i8t = self.int(8);
                let uv_ty = self.cx.m.vector(f32t, 2);
                let uv = if self.vty(uv_raw) == uv_ty { uv_raw } else { self.cast(Op::Bitcast, uv_ty, uv_raw) };
                let vec_ty = self.cx.m.vector(f32t, 4);
                let ret_ty = self.cx.m.struct_type(None, vec![vec_ty, i8t], false);
                let i32x2 = self.cx.m.vector(i32t, 2);
                let b_true = self.cx.m.const_bool(true);
                let z_off = self.cx.m.zero(i32x2);
                let b_false = self.cx.m.const_bool(false);
                let f_zero = self.cx.m.zero(f32t);
                let i_zero = self.i32c(0);
                let pair = self.call(
                    "air.sample_texture_2d.v4f32",
                    ret_ty,
                    vec![tex, samp, uv, b_true, z_off, b_false, f_zero, f_zero, i_zero],
                    &[Attr::NoUnwind, Attr::ReadOnly],
                );
                let mut ev = Inst::new(Op::ExtractValue, vec_ty, vec![pair]);
                ev.indices = vec![0];
                let res = self.push(ev);
                let carrier = self.to_vec_carrier(ir::Type::V128, res)?;
                self.def(v, carrier);
            }
            A::GetReadSampler => {
                let gid = self.cx.get_sampler_state();
                let st = self.cx.sampler_type();
                let ptr_ty = self.cx.m.ptr(st, CONSTANT);
                let gval = Value::Global(gid);
                let samp = if self.cx.m.opaque_pointers {
                    gval
                } else {
                    self.cast(Op::Bitcast, ptr_ty, gval)
                };
                self.def(v, samp);
            }
            A::AtomicFetchAddTexture2dU32
            | A::AtomicFetchMinTexture2dU32
            | A::AtomicFetchMaxTexture2dU32
            | A::AtomicFetchXchgTexture2dU32 => {
                let tex_raw = self.val(ir_args[0])?;
                let t2d = self.cx.tex2d_type();
                let tex = self.typed_ptr(tex_raw, t2d);
                let coord = self.val(ir_args[1])?;
                let val_raw = self.val(ir_args[2])?;
                let i32t = self.int(32);
                let coord_ty = self.cx.m.vector(i32t, 2);
                let coord = if self.vty(coord) == coord_ty { coord } else { self.cast(Op::Bitcast, coord_ty, coord) };
                let vec_ty = self.cx.m.vector(i32t, 4);
                let val = if self.vty(val_raw) == vec_ty { val_raw } else { self.cast(Op::Bitcast, vec_ty, val_raw) };
                let name = match intr {
                    A::AtomicFetchAddTexture2dU32 => "air.atomic_fetch_add_explicit_texture_2d.u.v4i32",
                    A::AtomicFetchMinTexture2dU32 => "air.atomic_fetch_min_explicit_texture_2d.u.v4i32",
                    A::AtomicFetchMaxTexture2dU32 => "air.atomic_fetch_max_explicit_texture_2d.u.v4i32",
                    A::AtomicFetchXchgTexture2dU32 => "air.atomic_exchange_explicit_texture_2d.u.v4i32",
                    _ => unreachable!(),
                };
                let (zero, acc) = (self.i32c(0), self.i32c(3));
                let res = self.call(name, vec_ty, vec![tex, coord, val, zero, acc], ATOMIC);
                self.def(v, res);
            }
            A::SimdgroupMatrix8x8LoadF32 | A::SimdgroupMatrix8x8LoadF16 => {
                let ptr_v = ir_args[0];
                let sp = self.space(ptr_v);
                let p_suf = match sp {
                    DEVICE => "p1",
                    GROUP => "p3",
                    other => {
                        return Err(self.err(format!(
                            "simdgroup_matrix_8x8_load requires device or group memory, got {}",
                            spaces::space_name(other)
                        )));
                    }
                };
                let is_f16 = intr == A::SimdgroupMatrix8x8LoadF16;
                let (elem_ty, tsuf) = if is_f16 { (self.cx.m.half(), "f16") } else { (self.cx.m.float(), "f32") };
                let mat_ty = self.cx.m.vector(elem_ty, 64);
                let ptr_raw = self.val(ptr_v)?;
                let ptr = self.typed_ptr(ptr_raw, elem_ty);
                let stride = self.val(ir_args[1])?;
                let i64t = self.int(64);
                let i64x2 = self.cx.m.vector(i64t, 2);
                let z_off = self.cx.m.zero(i64x2);
                let b_false = self.cx.m.const_bool(false);
                let name = format!("air.simdgroup_matrix_8x8_load.v64{tsuf}.{p_suf}{tsuf}");
                let mat = self.call(&name, mat_ty, vec![ptr, stride, z_off, b_false], &[Attr::NoUnwind, Attr::Convergent]);
                self.def(v, mat);
            }
            A::SimdgroupMatrix8x8MmaF32 | A::SimdgroupMatrix8x8MmaF16 => {
                let is_f16 = intr == A::SimdgroupMatrix8x8MmaF16;
                let (elem_ty, tsuf) = if is_f16 { (self.cx.m.half(), "f16") } else { (self.cx.m.float(), "f32") };
                let mat_ty = self.cx.m.vector(elem_ty, 64);
                let a = self.val(ir_args[0])?;
                let b = self.val(ir_args[1])?;
                let c = self.val(ir_args[2])?;
                let name = format!("air.simdgroup_matrix_8x8_multiply_accumulate.v64{tsuf}.v64{tsuf}.v64{tsuf}.v64{tsuf}");
                let res = self.call(&name, mat_ty, vec![a, b, c], &[Attr::NoUnwind, Attr::ReadNone, Attr::Convergent]);
                self.def(v, res);
            }
            A::SimdgroupMatrix8x8MmaF16F32 => {
                let f32t = self.cx.m.float();
                let mat_f32 = self.cx.m.vector(f32t, 64);
                let a = self.val(ir_args[0])?;
                let b = self.val(ir_args[1])?;
                let c = self.val(ir_args[2])?;
                let name = "air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32";
                let res = self.call(name, mat_f32, vec![a, b, c], &[Attr::NoUnwind, Attr::ReadNone, Attr::Convergent]);
                self.def(v, res);
            }
            A::SimdgroupMatrix8x8StoreF32 | A::SimdgroupMatrix8x8StoreF16 => {
                let ptr_v = ir_args[1];
                let sp = self.space(ptr_v);
                let p_suf = match sp {
                    DEVICE => "p1",
                    GROUP => "p3",
                    other => {
                        return Err(self.err(format!(
                            "simdgroup_matrix_8x8_store requires device or group memory, got {}",
                            spaces::space_name(other)
                        )));
                    }
                };
                let is_f16 = intr == A::SimdgroupMatrix8x8StoreF16;
                let (elem_ty, tsuf) = if is_f16 { (self.cx.m.half(), "f16") } else { (self.cx.m.float(), "f32") };
                let mat = self.val(ir_args[0])?;
                let ptr_raw = self.val(ptr_v)?;
                let ptr = self.typed_ptr(ptr_raw, elem_ty);
                let stride = self.val(ir_args[2])?;
                let i64t = self.int(64);
                let i64x2 = self.cx.m.vector(i64t, 2);
                let z_off = self.cx.m.zero(i64x2);
                let b_false = self.cx.m.const_bool(false);
                let void = self.void();
                let name = format!("air.simdgroup_matrix_8x8_store.v64{tsuf}.{p_suf}{tsuf}");
                self.call(&name, void, vec![mat, ptr, stride, z_off, b_false], &[Attr::NoUnwind, Attr::Convergent]);
            }
            A::SimdgroupMatrix8x8ZeroF32 | A::SimdgroupMatrix8x8ZeroF16 => {
                let elem_ty = if intr == A::SimdgroupMatrix8x8ZeroF16 {
                    self.cx.m.half()
                } else {
                    self.cx.m.float()
                };
                let mat_ty = self.cx.m.vector(elem_ty, 64);
                let z = self.cx.m.zero(mat_ty);
                self.def(v, z);
            }
        }
        Ok(())
    }
}
