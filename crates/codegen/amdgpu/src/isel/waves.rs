//! IDs and the operations among the lanes of a wave.
//!
//! - **Votes** are arithmetic on lane masks: `ballot` is the mask itself.
//! - **Shuffles** are `ds_bpermute_b32`: each lane names, as a byte offset of 4 per lane, the
//!   lane it reads. A lane that is not active reads as 0.
//! - **Reductions and scans** run on the whole wave, with EXEC all ones, the lanes that are
//!   not active taking part with the operation's identity: a butterfly for a reduction, a
//!   ladder of shifts by 1, 2, 4, 8 and 16 lanes (and 32 in wave64) for a scan. Their results are copied out
//!   after EXEC is back, so that they change no register of a lane that is not there.

use alloc::format;

use obsidian_ir as ir;
use obsidian_ir::{GpuOp, Type};
use obsidian_isa_amdgpu::{Op, Operand};

use super::{imm32, Isel, Val};
use crate::mir::{Class, Opnd};
use crate::AmdgpuError;

pub(super) fn int(i: i64) -> Opnd {
    Opnd::Phys(Operand::int(i))
}

/// The instruction that combines two values, and the value that changes nothing.
fn combiner(op: GpuOp, t: Type) -> (&'static str, u32) {
    use GpuOp as G;
    match op {
        G::ReduceAdd | G::QuadReduceAdd | G::ScanInclAdd | G::ScanExclAdd if t == Type::F32 => ("v_add_f32", 0x8000_0000),
        G::ReduceAdd | G::QuadReduceAdd | G::ScanInclAdd | G::ScanExclAdd => ("v_add_nc_u32", 0),
        // The other operand wins over a NaN.
        G::ReduceMin | G::QuadReduceMin => ("v_min_f32", 0x7fc0_0000),
        G::ReduceMax | G::QuadReduceMax => ("v_max_f32", 0x7fc0_0000),
        G::ReduceMinS | G::QuadReduceMinS => ("v_min_i32", 0x7fff_ffff),
        G::ReduceMinU | G::QuadReduceMinU => ("v_min_u32", 0xffff_ffff),
        G::ReduceMaxS | G::QuadReduceMaxS => ("v_max_i32", 0x8000_0000),
        _ => ("v_max_u32", 0),
    }
}

impl Isel<'_> {
    /// A one-dword VALU result.
    pub(super) fn valu(&mut self, name: &str, uses: &[Opnd]) -> Val {
        let r = self.vr(Class::V, 1);
        self.f.emit(name, &[Self::dst(r, 1)], uses);
        Self::whole(r, 1)
    }

    pub(super) fn salu(&mut self, name: &str, uses: &[Opnd]) -> Val {
        let r = self.vr(Class::S, 1);
        self.f.emit(name, &[Self::dst(r, 1)], uses);
        Self::whole(r, 1)
    }

    fn lane_id(&mut self) -> Val {
        let r = self.valu("v_mbcnt_lo_u32_b32", &[int(-1), int(0)]);
        if self.wave64 { self.valu("v_mbcnt_hi_u32_b32", &[int(-1), self.o(r)]) } else { r }
    }

    fn local_index(&mut self) -> Val {
        // x + size_x * (y + size_y * z)
        let (x, y, z) = (self.lid[0].unwrap(), self.lid[1].unwrap(), self.lid[2].unwrap());
        let (sx, sy) = (self.hidden[3].unwrap(), self.hidden[4].unwrap());
        let t = self.valu("v_mad_u32_u24", &[self.o(sy), self.o(z), self.o(y)]);
        self.valu("v_mad_u32_u24", &[self.o(sx), self.o(t), self.o(x)])
    }

    pub(super) fn gpu(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), AmdgpuError> {
        use GpuOp as G;
        let op = GpuOp::from_raw(node.subop).ok_or_else(|| self.err("bad GpuOp"))?;
        let dim = |first: GpuOp| (op as u8 - first as u8) as usize;
        let (a0, a1) = (ir::Value(node.args[0]), ir::Value(node.args[1]));
        let r = match op {
            G::GroupIdX | G::GroupIdY | G::GroupIdZ => Self::whole(self.wg[dim(G::GroupIdX)].unwrap(), 1),
            G::LocalIdX | G::LocalIdY | G::LocalIdZ => self.lid[dim(G::LocalIdX)].unwrap(),
            G::GroupSizeX | G::GroupSizeY | G::GroupSizeZ => self.hidden[3 + dim(G::GroupSizeX)].unwrap(),
            G::GridGroupsX | G::GridGroupsY | G::GridGroupsZ => self.hidden[dim(G::GridGroupsX)].unwrap(),
            G::GridSizeX | G::GridSizeY | G::GridSizeZ => {
                let d = dim(G::GridSizeX);
                let (n, s) = (self.hidden[d].unwrap(), self.hidden[3 + d].unwrap());
                self.salu("s_mul_i32", &[self.o(n), self.o(s)])
            }
            G::ThreadIdX | G::ThreadIdY | G::ThreadIdZ => {
                // group_id * group_size + local_id, in one v_mad_u64_u32 (the low half).
                let d = dim(G::ThreadIdX);
                let (g, s, l) = (self.wg[d].unwrap(), self.hidden[3 + d].unwrap(), self.lid[d].unwrap());
                let Val::R { r: lr, .. } = l else { unreachable!() };
                let r = self.vr(Class::V, 2);
                self.f.vregs[r as usize].early_clobber = true;
                self.f.vregs[r as usize].hi_free = true;
                self.f.emit("v_mad_u64_u32", &[Self::dst(r, 2), Self::null()], &[Self::dst(g, 1), self.o(s), Opnd::Wide(lr)]);
                Val::R { r, lo: 0, n: 1 }
            }
            G::LocalIndex => self.local_index(),
            G::LaneId => self.lane_id(),
            G::QuadLaneId => {
                let l = self.lane_id();
                self.valu("v_and_b32", &[int(3), self.o(l)])
            }
            // The dispatcher fills waves with threads in the order of their local index.
            G::SubgroupId => {
                let i = self.local_index();
                self.valu("v_lshrrev_b32", &[int(if self.wave64 { 6 } else { 5 }), self.o(i)])
            }
            G::SubgroupSize => Val::Imm(if self.wave64 { 64 } else { 32 }),
            G::Subgroups => {
                let [x, y, z] = [3, 4, 5].map(|k| self.hidden[k].unwrap());
                let lanes = if self.wave64 { 64 } else { 32 };
                let n = self.salu("s_mul_i32", &[self.o(x), self.o(y)]);
                let n = self.salu("s_mul_i32", &[self.o(n), self.o(z)]);
                let n = self.salu("s_add_u32", &[self.o(n), int(lanes - 1)]);
                self.salu("s_lshr_b32", &[self.o(n), int(i64::from(lanes.trailing_zeros()))])
            }
            G::Barrier => {
                self.barrier(node.args[0]);
                return Ok(());
            }
            // The lanes of a wave run in step, and see each other's memory accesses in order.
            G::SubgroupBarrier => return Ok(()),
            G::Ballot if self.wave64 => {
                let m = self.val(a0)?;
                // The mask is the `i64`.
                match self.active(m) {
                    Val::Mask(t) => Self::whole(t, 2),
                    x => x,
                }
            }
            G::Ballot => {
                let m = self.val(a0)?;
                let m = self.active(m);
                let r = self.vr(Class::S, 2);
                self.mov(Val::R { r, lo: 0, n: 1 }, m);
                self.mov(Val::R { r, lo: 1, n: 1 }, Val::Imm(0));
                Self::whole(r, 2)
            }
            G::Any | G::All => {
                let x = self.val(a0)?;
                match x {
                    Val::Mask(_) if op == G::Any => {
                        self.set_scc(x);
                        self.scc_to_bool()
                    }
                    Val::Mask(_) => {
                        let (andn2, t) = (self.b("s_and_not1"), self.mask_reg());
                        self.f.emit(&andn2, &[self.o(Val::Mask(t))], &[self.exec(), self.o(x)]);
                        let r = self.vr(Class::S, 1);
                        self.f.emit("s_cselect_b32", &[Self::dst(r, 1)], &[int(0), int(1)]);
                        Self::whole(r, 1)
                    }
                    _ => x,
                }
            }
            G::IsFirst if self.wave64 => {
                // 1 shifted to the lowest bit of EXEC.
                let n = self.salu("s_ctz_i32_b64", &[self.exec()]);
                let m = self.mask_reg();
                self.f.emit("s_lshl_b64", &[self.o(Val::Mask(m))], &[int(1), self.o(n)]);
                Val::Mask(m)
            }
            G::IsFirst => {
                // The lowest bit of EXEC.
                let n = self.salu("s_sub_u32", &[int(0), self.exec()]);
                let m = self.mask_reg();
                self.f.emit("s_and_b32", &[self.o(Val::Mask(m))], &[self.exec(), self.o(n)]);
                Val::Mask(m)
            }
            G::BroadcastFirst => {
                let x = self.val(a0)?;
                if self.is_v(x) { self.in_sgprs(x, 1) } else { x }
            }
            G::Broadcast => {
                let (x, lane) = (self.val(a0)?, self.val(a1)?);
                if self.is_v(x) {
                    let lane = match lane {
                        Val::Imm(l) => Val::Imm(l & self.last_lane()),
                        _ => self.in_sgprs(lane, 1),
                    };
                    self.salu("v_readlane_b32", &[self.o(x), self.o(lane)])
                } else {
                    x
                }
            }
            G::Shuffle | G::ShuffleXor | G::ShuffleUp | G::ShuffleDown | G::QuadShuffle | G::QuadShuffleXor | G::QuadBroadcast
            | G::QuadShuffleUp | G::QuadShuffleDown => {
                let (x, k) = (self.val(a0)?, self.val(a1)?);
                let lane = self.source_lane(op, k);
                self.read_lane(x, lane)
            }
            G::QuadBallot | G::QuadAny | G::QuadAll => {
                let x = self.val(a0)?;
                // `all`: no active lane of the quad is without it.
                let votes = if op == G::QuadAll {
                    let m = self.lane_mask(x);
                    let andn2 = self.b("s_and_not1");
                    let t = self.mask_reg();
                    self.f.emit(&andn2, &[self.o(Val::Mask(t))], &[self.exec(), self.o(m)]);
                    Val::Mask(t)
                } else {
                    self.active(x)
                };
                let lane = self.lane_id();
                let shift = self.valu("v_and_b32", &[int(if self.wave64 { 60 } else { 28 }), self.o(lane)]);
                let q = if self.wave64 {
                    let w = self.vr(Class::V, 2);
                    self.f.emit("v_lshrrev_b64", &[Self::dst(w, 2)], &[self.o(shift), self.o(votes)]);
                    Val::R { r: w, lo: 0, n: 1 }
                } else {
                    self.valu("v_lshrrev_b32", &[self.o(shift), self.o(votes)])
                };
                let q = self.valu("v_and_b32", &[int(15), self.o(q)]);
                if op == G::QuadBallot {
                    self.widen(v, q, 2, false)?
                } else {
                    let m = self.mask_reg();
                    let cmp = if op == G::QuadAny { "v_cmp_ne_u32" } else { "v_cmp_eq_u32" };
                    self.f.emit(cmp, &[self.o(Val::Mask(m))], &[int(0), self.o(q)]);
                    Val::Mask(m)
                }
            }
            G::ReduceAdd | G::ReduceMin | G::ReduceMax | G::ReduceMinS | G::ReduceMinU | G::ReduceMaxS | G::ReduceMaxU => {
                let steps: &[u32] = if self.wave64 { &[32, 16, 8, 4, 2, 1] } else { &[16, 8, 4, 2, 1] };
                let r = self.whole_wave(op, node.ty, a0, steps)?;
                self.in_sgprs(r, 1)
            }
            G::QuadReduceAdd | G::QuadReduceMin | G::QuadReduceMax | G::QuadReduceMinS | G::QuadReduceMinU | G::QuadReduceMaxS
            | G::QuadReduceMaxU => {
                let r = self.whole_wave(op, node.ty, a0, &[2, 1])?;
                self.valu("v_mov_b32", &[self.o(r)])
            }
            G::ScanInclAdd | G::ScanExclAdd => {
                let steps: &[u32] = if self.wave64 { &[1, 2, 4, 8, 16, 32] } else { &[1, 2, 4, 8, 16] };
                let r = self.whole_wave(op, node.ty, a0, steps)?;
                self.valu("v_mov_b32", &[self.o(r)])
            }
            G::VertexId | G::InstanceId => {
                return Err(self.err(format!("gpu.{} is a graphics shader query, not supported on amdgpu", op.as_str())));
            }
        };
        self.def(v, r);
        Ok(())
    }

    /// The `i1` `x` as a mask with bits of active lanes only.
    fn active(&mut self, x: Val) -> Val {
        match x {
            Val::Mask(_) => {
                let (and, t) = (self.b("s_and"), self.mask_reg());
                self.f.emit(&and, &[self.o(Val::Mask(t))], &[self.o(x), self.exec()]);
                Val::Mask(t)
            }
            _ if self.wave64 => self.lane_mask(x),
            _ => {
                let m = self.lane_mask(x);
                Self::part(m, 0)
            }
        }
    }

    /// The lane each lane reads in shuffle `op` by `k`. Shifting up or down, a lane whose
    /// source is outside the wave (or quad) keeps its own value.
    fn source_lane(&mut self, op: GpuOp, k: Val) -> Val {
        use GpuOp as G;
        let lane = |me: &mut Self| me.lane_id();
        match op {
            G::Shuffle => k,
            G::ShuffleXor => {
                let l = lane(self);
                self.valu("v_xor_b32", &[self.o(k), self.o(l)])
            }
            G::QuadShuffle | G::QuadBroadcast | G::QuadShuffleXor => {
                let l = lane(self);
                if op == G::QuadShuffleXor {
                    let k = self.masked_amount(k, 3);
                    self.valu("v_xor_b32", &[self.o(k), self.o(l)])
                } else {
                    // The quad's bits of the lane, the rest of `k`.
                    let k = self.in_vgprs(k, 1);
                    self.valu("v_bfi_b32", &[int(3), self.o(k), self.o(l)])
                }
            }
            _ => {
                let quad = matches!(op, G::QuadShuffleUp | G::QuadShuffleDown);
                let up = matches!(op, G::ShuffleUp | G::QuadShuffleUp);
                let l = lane(self);
                let k = self.masked_amount(k, self.last_lane() as u32);
                let k = self.in_vgprs(k, 1);
                let at = if quad { self.valu("v_and_b32", &[int(3), self.o(l)]) } else { l };
                let m = self.mask_reg();
                let m = self.o(Val::Mask(m));
                let moved = if up {
                    self.f.emit("v_cmp_le_u32", &[m], &[self.o(k), self.o(at)]);
                    self.valu("v_sub_nc_u32", &[self.o(l), self.o(k)])
                } else {
                    let to = self.valu("v_add_nc_u32", &[self.o(at), self.o(k)]);
                    self.f.emit("v_cmp_ge_u32", &[m], &[int(if quad { 3 } else { self.last_lane() as i64 }), self.o(to)]);
                    self.valu("v_add_nc_u32", &[self.o(l), self.o(k)])
                };
                self.valu("v_cndmask_b32", &[self.o(l), self.o(moved), m])
            }
        }
    }

    /// The highest lane number: 31 or 63.
    fn last_lane(&self) -> u128 {
        if self.wave64 { 63 } else { 31 }
    }

    fn masked_amount(&mut self, k: Val, mask: u32) -> Val {
        match k {
            Val::Imm(b) => Val::Imm(b & u128::from(mask)),
            _ if self.is_v(k) => self.valu("v_and_b32", &[Opnd::Phys(imm32(mask)), self.o(k)]),
            _ => self.salu("s_and_b32", &[self.o(k), Opnd::Phys(imm32(mask))]),
        }
    }

    /// `x` of lane `lane` (modulo the wave's size).
    fn read_lane(&mut self, x: Val, lane: Val) -> Val {
        let addr = match lane {
            Val::Imm(l) => self.in_vgprs(Val::Imm((l & self.last_lane()) * 4), 1),
            _ => self.valu("v_lshlrev_b32", &[int(2), self.o(lane)]),
        };
        let x = self.in_vgprs(x, 1);
        self.valu("ds_bpermute_b32", &[self.o(addr), self.o(x)])
    }

    /// Runs a reduction (a butterfly over `steps`) or a scan (a ladder) of `x` on the whole
    /// wave; the result is in every lane of a VGPR only this holds.
    fn whole_wave(&mut self, op: GpuOp, t: Type, x: ir::Value, steps: &[u32]) -> Result<Val, AmdgpuError> {
        let x = self.val(x)?;
        if matches!(t, Type::F16 | Type::Bf16) {
            // In `f32`, rounded once at the end.
            let w = self.half_to_f32(x, t);
            let r = self.reduce(op, Type::F32, w, steps)?;
            return Ok(self.f32_to_half(r, t));
        }
        self.reduce(op, t, x, steps)
    }

    fn reduce(&mut self, op: GpuOp, t: Type, x: Val, steps: &[u32]) -> Result<Val, AmdgpuError> {
        if !matches!(t, Type::I32 | Type::F32) {
            return Err(self.err(format!("gpu.{} on {t:?} is not supported on amdgpu yet", op.as_str())));
        }
        self.f.whole_wave = true;
        let (combine, identity) = combiner(op, t);
        debug_assert!(Op::from_name(combine).is_some());
        let identity = Opnd::Phys(imm32(identity));
        let saved = self.mask_reg();
        let saved = self.o(Val::Mask(saved));
        let or_save = self.b("s_or_saveexec");
        self.f.emit(&or_save, &[saved], &[int(-1)]);
        let x = self.in_vgprs(x, 1);
        let mut acc = self.valu("v_cndmask_b32", &[identity, self.o(x), saved]);
        let lane = self.lane_id();
        let at = self.valu("v_lshlrev_b32", &[int(2), self.o(lane)]);
        let scan = matches!(op, GpuOp::ScanInclAdd | GpuOp::ScanExclAdd);
        // The value `k` lanes down, `below` for the first `k` lanes.
        let shifted = |me: &mut Self, acc: Val, k: u32, below: Opnd| {
            let from = me.valu("v_add_nc_u32", &[int(-4 * i64::from(k)), me.o(at)]);
            let y = me.valu("ds_bpermute_b32", &[me.o(from), me.o(acc)]);
            // The lanes `k` and up.
            let m = if me.wave64 {
                let m = me.vr(Class::S, 2);
                let up = u64::MAX << k;
                for (i, half) in [up as u32, (up >> 32) as u32].into_iter().enumerate() {
                    me.f.emit("s_mov_b32", &[Opnd::Virt { r: m, lo: i as u8, n: 1 }], &[Opnd::Phys(imm32(half))]);
                }
                Val::Mask(m)
            } else {
                me.salu("s_mov_b32", &[Opnd::Phys(imm32(u32::MAX << k))])
            };
            me.valu("v_cndmask_b32", &[below, me.o(y), me.o(m)])
        };
        if op == GpuOp::ScanExclAdd {
            acc = shifted(self, acc, 1, int(0));
        }
        for &k in steps {
            let y = if scan {
                shifted(self, acc, k, identity)
            } else {
                let from = self.valu("v_xor_b32", &[Opnd::Phys(imm32(4 * k)), self.o(at)]);
                self.valu("ds_bpermute_b32", &[self.o(from), self.o(acc)])
            };
            acc = self.valu(combine, &[self.o(acc), self.o(y)]);
        }
        let mov = self.b("s_mov");
        let exec = self.exec();
        self.f.emit(&mov, &[exec], &[saved]);
        Ok(acc)
    }
}
