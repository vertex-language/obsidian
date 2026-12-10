//! `gpu.*` operations and atomics.
//!
//! - Thread queries read PTX special registers (`%tid`, `%ntid`, `%ctaid`, `%nctaid`,
//!   `%laneid`). A subgroup is a 32-lane warp; `subgroup_id` is `local_index / 32`, not
//!   `%warpid` (which the PTX ISA says can change during a thread's life).
//! - Warp operations act on the lanes that are active now (`activemask.b32`): the same
//!   lanes Obsidian's subgroup operations are defined over.
//! - Atomics carry an explicit scope: `.gpu` for device memory, `.cta` for group memory.

use alloc::format;
use alloc::string::{String, ToString};

use obsidian_ir as ir;
use obsidian_ir::{AtomicRmwOp, GpuOp, MemOrder, MemSpace, Opcode, Type};

use crate::lower::{bty, Fx, Rc, Reg};
use crate::target::Feature;
use crate::PtxError;

impl Fx<'_, '_> {
    fn special(&mut self, name: &str) -> Reg {
        let r = self.reg(Rc::B32);
        self.op(format!("mov.u32 {r}, {name}"));
        r
    }

    /// `tid.x + ntid.x * (tid.y + ntid.y * tid.z)`.
    fn local_index(&mut self) -> Reg {
        let (tx, ty, tz) = (self.special("%tid.x"), self.special("%tid.y"), self.special("%tid.z"));
        let (nx, ny) = (self.special("%ntid.x"), self.special("%ntid.y"));
        let a = self.reg(Rc::B32);
        self.op(format!("mad.lo.s32 {a}, {ny}, {tz}, {ty}"));
        let r = self.reg(Rc::B32);
        self.op(format!("mad.lo.s32 {r}, {nx}, {a}, {tx}"));
        r
    }

    /// The mask of active lanes.
    fn active_mask(&mut self) -> Reg {
        self.cx.need(Feature::ActiveMask);
        let m = self.reg(Rc::B32);
        self.op(format!("activemask.b32 {m}"));
        m
    }

    /// The lowest set bit's index in `m` (`m` nonzero): `clz(brev(m))`.
    fn lowest_lane(&mut self, m: Reg) -> Reg {
        let b = self.reg(Rc::B32);
        self.op(format!("brev.b32 {b}, {m}"));
        let l = self.reg(Rc::B32);
        self.op(format!("clz.b32 {l}, {b}"));
        l
    }

    /// `a <op> b` for a warp reduction or scan step.
    fn combine(&mut self, op: GpuOp, t: Type, a: Reg, b: Reg) -> Reg {
        use GpuOp as G;
        let r = self.reg(Rc::B32);
        let s = match (op, t) {
            (G::ReduceAdd | G::QuadReduceAdd | G::ScanInclAdd | G::ScanExclAdd, Type::F32) => format!("add.rn.f32 {r}, {a}, {b}"),
            (G::ReduceAdd | G::QuadReduceAdd | G::ScanInclAdd | G::ScanExclAdd, _) => format!("add.s32 {r}, {a}, {b}"),
            (G::ReduceMin | G::QuadReduceMin, _) => format!("min.f32 {r}, {a}, {b}"),
            (G::ReduceMax | G::QuadReduceMax, _) => format!("max.f32 {r}, {a}, {b}"),
            (G::ReduceMinS | G::QuadReduceMinS, _) => format!("min.s32 {r}, {a}, {b}"),
            (G::ReduceMinU | G::QuadReduceMinU, _) => format!("min.u32 {r}, {a}, {b}"),
            (G::ReduceMaxS | G::QuadReduceMaxS, _) => format!("max.s32 {r}, {a}, {b}"),
            _ => format!("max.u32 {r}, {a}, {b}"),
        };
        self.op(s);
        r
    }

    pub fn gpu(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), PtxError> {
        use GpuOp as G;
        let op = GpuOp::from_raw(node.subop).ok_or_else(|| self.err("bad GpuOp"))?;
        let comp = |i: u32| ["x", "y", "z"][i as usize];
        let base = |first: GpuOp| (op as u8 - first as u8) as u32;
        let a0 = ir::Value(node.args[0]);
        match op {
            G::ThreadIdX | G::ThreadIdY | G::ThreadIdZ => {
                let c = comp(base(G::ThreadIdX));
                let (tid, ntid, ctaid) =
                    (self.special(&format!("%tid.{c}")), self.special(&format!("%ntid.{c}")), self.special(&format!("%ctaid.{c}")));
                let r = self.defnew(v)?;
                self.op(format!("mad.lo.s32 {r}, {ctaid}, {ntid}, {tid}"));
            }
            G::GroupIdX | G::GroupIdY | G::GroupIdZ => {
                let r = self.special(&format!("%ctaid.{}", comp(base(G::GroupIdX))));
                self.def(v, r);
            }
            G::GroupSizeX | G::GroupSizeY | G::GroupSizeZ => {
                let r = self.special(&format!("%ntid.{}", comp(base(G::GroupSizeX))));
                self.def(v, r);
            }
            G::GridGroupsX | G::GridGroupsY | G::GridGroupsZ => {
                let r = self.special(&format!("%nctaid.{}", comp(base(G::GridGroupsX))));
                self.def(v, r);
            }
            G::LocalIdX | G::LocalIdY | G::LocalIdZ => {
                let r = self.special(&format!("%tid.{}", comp(base(G::LocalIdX))));
                self.def(v, r);
            }
            G::LocalIndex => {
                let r = self.local_index();
                self.def(v, r);
            }
            G::LaneId => {
                let r = self.special("%laneid");
                self.def(v, r);
            }
            G::SubgroupId => {
                let li = self.local_index();
                let r = self.defnew(v)?;
                self.op(format!("shr.u32 {r}, {li}, 5"));
            }
            G::SubgroupSize => {
                let r = self.defnew(v)?;
                self.op(format!("mov.u32 {r}, 32"));
            }
            G::Subgroups => {
                let (nx, ny, nz) = (self.special("%ntid.x"), self.special("%ntid.y"), self.special("%ntid.z"));
                let n = self.reg(Rc::B32);
                self.op(format!("mul.lo.s32 {n}, {nx}, {ny}"));
                self.op(format!("mul.lo.s32 {n}, {n}, {nz}"));
                self.op(format!("add.s32 {n}, {n}, 31"));
                let r = self.defnew(v)?;
                self.op(format!("shr.u32 {r}, {n}, 5"));
            }
            G::GridSizeX | G::GridSizeY | G::GridSizeZ => {
                let c = comp(base(G::GridSizeX));
                let (t, g) = (self.special(&format!("%ntid.{c}")), self.special(&format!("%nctaid.{c}")));
                let r = self.defnew(v)?;
                self.op(format!("mul.lo.s32 {r}, {t}, {g}"));
            }
            G::QuadLaneId => {
                let l = self.special("%laneid");
                let r = self.defnew(v)?;
                self.op(format!("and.b32 {r}, {l}, 3"));
            }
            G::SubgroupBarrier => {
                let m = self.active_mask();
                self.op(format!("bar.warp.sync {m}"));
            }
            G::QuadShuffle | G::QuadShuffleXor | G::QuadShuffleUp | G::QuadShuffleDown | G::QuadBroadcast => {
                // Width-4 sub-warp shuffle: c = ((32 - 4) << 8) | clamp = 0x1c00 | clamp.
                let x = self.val(a0)?;
                let lane = self.val(ir::Value(node.args[1]))?;
                let m = self.active_mask();
                let (mode, c) = match op {
                    G::QuadShuffleXor => ("bfly", 0x1c03),
                    G::QuadShuffleUp => ("up", 0x1c00),
                    G::QuadShuffleDown => ("down", 0x1c03),
                    _ => ("idx", 0x1c03),
                };
                let r = self.defnew(v)?;
                self.op(format!("shfl.sync.{mode}.b32 {r}, {x}, {lane}, {c}, {m}"));
            }
            G::QuadBallot | G::QuadAny | G::QuadAll => {
                let p = self.val(a0)?;
                let m = self.active_mask();
                let b = self.reg(Rc::B32);
                self.op(format!("vote.sync.ballot.b32 {b}, {p}, {m}"));
                let lane = self.special("%laneid");
                let shift = self.reg(Rc::B32);
                self.op(format!("and.b32 {shift}, {lane}, -4"));
                let q = self.reg(Rc::B32);
                self.op(format!("shr.b32 {q}, {b}, {shift}"));
                self.op(format!("and.b32 {q}, {q}, 15"));
                let r = self.defnew(v)?;
                match op {
                    G::QuadBallot => self.op(format!("cvt.u64.u32 {r}, {q}")),
                    G::QuadAny => self.op(format!("setp.ne.b32 {r}, {q}, 0")),
                    _ => {
                        let am = self.reg(Rc::B32);
                        self.op(format!("shr.b32 {am}, {m}, {shift}"));
                        self.op(format!("and.b32 {am}, {am}, 15"));
                        self.op(format!("setp.eq.b32 {r}, {q}, {am}"));
                    }
                }
            }
            G::QuadReduceAdd
            | G::QuadReduceMin
            | G::QuadReduceMax
            | G::QuadReduceMinS
            | G::QuadReduceMinU
            | G::QuadReduceMaxS
            | G::QuadReduceMaxU => {
                let x = self.val(a0)?;
                let t = node.ty;
                let m = self.active_mask();
                let mut acc = x;
                for k in [2, 1] {
                    let y = self.reg(Rc::B32);
                    self.op(format!("shfl.sync.bfly.b32 {y}, {acc}, {k}, 7171, {m}"));
                    acc = self.combine(op, t, acc, y);
                }
                let r = self.defnew(v)?;
                self.mov(r, acc);
            }
            G::Barrier => {
                // bar.sync orders shared and global memory among the CTA's threads.
                self.op("bar.sync 0");
            }
            G::Ballot => {
                let p = self.val(a0)?;
                let m = self.active_mask();
                let b = self.reg(Rc::B32);
                self.op(format!("vote.sync.ballot.b32 {b}, {p}, {m}"));
                let r = self.defnew(v)?;
                self.op(format!("cvt.u64.u32 {r}, {b}"));
            }
            G::Any | G::All => {
                let p = self.val(a0)?;
                let m = self.active_mask();
                let r = self.defnew(v)?;
                let mode = if op == G::Any { "any" } else { "all" };
                self.op(format!("vote.sync.{mode}.pred {r}, {p}, {m}"));
            }
            G::IsFirst => {
                let m = self.active_mask();
                let first = self.lowest_lane(m);
                let lane = self.special("%laneid");
                let r = self.defnew(v)?;
                self.op(format!("setp.eq.u32 {r}, {lane}, {first}"));
            }
            G::Shuffle | G::ShuffleXor | G::ShuffleUp | G::ShuffleDown | G::Broadcast => {
                let x = self.val(a0)?;
                let lane = self.val(ir::Value(node.args[1]))?;
                let m = self.active_mask();
                let (mode, c) = match op {
                    G::ShuffleXor => ("bfly", 31),
                    G::ShuffleUp => ("up", 0),
                    G::ShuffleDown => ("down", 31),
                    _ => ("idx", 31),
                };
                let r = self.defnew(v)?;
                self.op(format!("shfl.sync.{mode}.b32 {r}, {x}, {lane}, {c}, {m}"));
            }
            G::BroadcastFirst => {
                let x = self.val(a0)?;
                let m = self.active_mask();
                let first = self.lowest_lane(m);
                let r = self.defnew(v)?;
                self.op(format!("shfl.sync.idx.b32 {r}, {x}, {first}, 31, {m}"));
            }
            G::ReduceAdd | G::ReduceMin | G::ReduceMax | G::ReduceMinS | G::ReduceMinU | G::ReduceMaxS | G::ReduceMaxU => {
                let x = self.val(a0)?;
                let t = node.ty;
                let m = self.active_mask();
                let r = self.defnew(v)?;
                if t == Type::I32 && self.cx.sm >= 80 {
                    let (name, ty) = match op {
                        G::ReduceAdd => ("add", "s32"),
                        G::ReduceMinS => ("min", "s32"),
                        G::ReduceMinU => ("min", "u32"),
                        G::ReduceMaxS => ("max", "s32"),
                        _ => ("max", "u32"),
                    };
                    self.op(format!("redux.sync.{name}.{ty} {r}, {x}, {m}"));
                } else {
                    self.reduce_tree(op, t, x, m, r);
                }
            }
            G::ScanInclAdd | G::ScanExclAdd => {
                let x = self.val(a0)?;
                let m = self.active_mask();
                let r = self.defnew(v)?;
                self.scan(op, node.ty, x, m, r);
            }
            G::VertexId | G::InstanceId => {
                return Err(self.err(format!("gpu.{} is a graphics shader query, not supported on PTX", op.as_str())));
            }
        }
        Ok(())
    }

    /// A reduction over the active lanes, every lane getting the result: a butterfly when
    /// the whole warp is active, else a walk over the mask's lanes.
    fn reduce_tree(&mut self, op: GpuOp, t: Type, x: Reg, m: Reg, r: Reg) {
        let (partial, done) = (self.new_label(), self.new_label());
        let full = self.reg(Rc::Pred);
        self.op(format!("setp.ne.b32 {full}, {m}, -1"));
        self.op(format!("@{full} bra {partial}"));
        let mut acc = x;
        for k in [16, 8, 4, 2, 1] {
            let y = self.reg(Rc::B32);
            self.op(format!("shfl.sync.bfly.b32 {y}, {acc}, {k}, 31, -1"));
            acc = self.combine(op, t, acc, y);
        }
        self.mov(r, acc);
        self.op(format!("bra {done}"));
        self.label(&partial);
        // Lanes in mask order; every active lane runs the same iterations.
        let first = self.lowest_lane(m);
        let rest = self.reg(Rc::B32);
        self.op(format!("shfl.sync.idx.b32 {r}, {x}, {first}, 31, {m}"));
        let one = self.reg(Rc::B32);
        self.op(format!("sub.s32 {one}, {m}, 1"));
        self.op(format!("and.b32 {rest}, {m}, {one}"));
        let top = self.new_label();
        self.label(&top);
        let empty = self.reg(Rc::Pred);
        self.op(format!("setp.eq.b32 {empty}, {rest}, 0"));
        self.op(format!("@{empty} bra {done}"));
        let l = self.lowest_lane(rest);
        let y = self.reg(Rc::B32);
        self.op(format!("shfl.sync.idx.b32 {y}, {x}, {l}, 31, {m}"));
        let c = self.combine(op, t, r, y);
        self.mov(r, c);
        let dec = self.reg(Rc::B32);
        self.op(format!("sub.s32 {dec}, {rest}, 1"));
        self.op(format!("and.b32 {rest}, {rest}, {dec}"));
        self.op(format!("bra {top}"));
        self.label(&done);
    }

    /// A prefix sum over the active lanes in lane order.
    fn scan(&mut self, op: GpuOp, t: Type, x: Reg, m: Reg, r: Reg) {
        let incl = op == GpuOp::ScanInclAdd;
        let zero = if t == Type::F32 { "0f00000000" } else { "0" };
        let lane = self.special("%laneid");
        let (partial, done) = (self.new_label(), self.new_label());
        let full = self.reg(Rc::Pred);
        self.op(format!("setp.ne.b32 {full}, {m}, -1"));
        self.op(format!("@{full} bra {partial}"));
        // Whole warp: a shfl.up ladder, then (exclusive) shift up one lane.
        let mut acc = x;
        for k in [1, 2, 4, 8, 16] {
            let (y, ok) = (self.reg(Rc::B32), self.reg(Rc::Pred));
            self.op(format!("shfl.sync.up.b32 {y}|{ok}, {acc}, {k}, 0, -1"));
            let s = self.combine(op, t, acc, y);
            let n = self.reg(Rc::B32);
            self.op(format!("selp.b32 {n}, {s}, {acc}, {ok}"));
            acc = n;
        }
        if incl {
            self.mov(r, acc);
        } else {
            let (y, ok) = (self.reg(Rc::B32), self.reg(Rc::Pred));
            self.op(format!("shfl.sync.up.b32 {y}|{ok}, {acc}, 1, 0, -1"));
            self.op(format!("selp.b32 {r}, {y}, {zero}, {ok}"));
        }
        self.op(format!("bra {done}"));
        // Some lanes inactive: walk the mask, adding the lanes below (or at) this one.
        self.label(&partial);
        self.op(format!("mov.b32 {r}, {zero}"));
        let rest = self.reg(Rc::B32);
        self.op(format!("mov.b32 {rest}, {m}"));
        let top = self.new_label();
        self.label(&top);
        let empty = self.reg(Rc::Pred);
        self.op(format!("setp.eq.b32 {empty}, {rest}, 0"));
        self.op(format!("@{empty} bra {done}"));
        let l = self.lowest_lane(rest);
        let y = self.reg(Rc::B32);
        self.op(format!("shfl.sync.idx.b32 {y}, {x}, {l}, 31, {m}"));
        let take = self.reg(Rc::Pred);
        self.op(format!("setp.{}.u32 {take}, {l}, {lane}", if incl { "le" } else { "lt" }));
        let s = self.combine(op, t, r, y);
        self.op(format!("selp.b32 {r}, {s}, {r}, {take}"));
        let dec = self.reg(Rc::B32);
        self.op(format!("sub.s32 {dec}, {rest}, 1"));
        self.op(format!("and.b32 {rest}, {rest}, {dec}"));
        self.op(format!("bra {top}"));
        self.label(&done);
    }

    // ---- atomics ----------------------------------------------------------------------

    pub fn atomic(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), PtxError> {
        let pv = ir::Value(node.args[0]);
        let space = self.space(pv);
        let (ss, scope) = match space {
            MemSpace::Device | MemSpace::Const => (".global", ".gpu"),
            MemSpace::Group => (".shared", ".cta"),
            MemSpace::Generic => ("", ".gpu"),
            MemSpace::Private => return Err(self.err("atomics on private memory")),
        };
        let t = node.ty;
        let t = if node.op == Opcode::AtomicStore {
            let vt = self.ty_of(ir::Value(node.args[1]));
            if node.has_inline_imm1() { t } else { vt }
        } else {
            t
        };
        if !matches!(t, Type::I32 | Type::I64 | Type::F32 | Type::Ptr) {
            return Err(self.err(format!("{t:?} atomics are not supported on nvptx (i32, i64, f32 and ptr are)")));
        }
        let p = self.val(pv)?;
        let order_raw = if node.op == Opcode::AtomicRmw { node.subop >> 4 } else { node.subop };
        let order = match order_raw {
            0 => MemOrder::Relaxed,
            1 => MemOrder::Acquire,
            2 => MemOrder::Release,
            3 => MemOrder::AcqRel,
            _ => MemOrder::SeqCst,
        };
        let seq = order == MemOrder::SeqCst;
        if seq {
            self.op(format!("fence.sc{scope}"));
        }
        let bt = bty(t);
        match node.op {
            Opcode::AtomicLoad => {
                let sem = if order == MemOrder::Relaxed || order == MemOrder::Release { "relaxed" } else { "acquire" };
                let raw = self.reg(if t == Type::F32 { Rc::B32 } else if t == Type::I32 { Rc::B32 } else { Rc::B64 });
                self.op(format!("ld.{sem}{scope}{ss}.{bt} {raw}, [{p}]"));
                if t == Type::Ptr {
                    let to = self.space(v);
                    let c = self.convert_ptr(raw, MemSpace::Generic, to);
                    self.def(v, c);
                } else {
                    self.def(v, raw);
                }
            }
            Opcode::AtomicStore => {
                let sem = if order == MemOrder::Relaxed || order == MemOrder::Acquire { "relaxed" } else { "release" };
                let x = if node.has_inline_imm1() {
                    node.inline_imm1().to_string()
                } else if t == Type::Ptr {
                    self.generic(ir::Value(node.args[1]))?.to_string()
                } else {
                    self.val(ir::Value(node.args[1]))?.to_string()
                };
                self.op(format!("st.{sem}{scope}{ss}.{bt} [{p}], {x}"));
            }
            Opcode::AtomicRmw => {
                let sem = Self::rmw_sem(order);
                let rmw = match node.subop & 0x0F {
                    0 => AtomicRmwOp::Add,
                    1 => AtomicRmwOp::Sub,
                    2 => AtomicRmwOp::And,
                    3 => AtomicRmwOp::Or,
                    4 => AtomicRmwOp::Xor,
                    5 => AtomicRmwOp::Nand,
                    6 => AtomicRmwOp::Xchg,
                    7 => AtomicRmwOp::MaxS,
                    8 => AtomicRmwOp::MinS,
                    9 => AtomicRmwOp::MaxU,
                    _ => AtomicRmwOp::MinU,
                };
                let xv = ir::Value(node.args[1]);
                let x = if node.has_inline_imm1() {
                    node.inline_imm1().to_string()
                } else if t == Type::Ptr {
                    self.generic(xv)?.to_string()
                } else {
                    self.val(xv)?.to_string()
                };
                let w = if t == Type::I32 || t == Type::F32 { "32" } else { "64" };
                let is_f = t == Type::F32;
                if (t == Type::Ptr && rmw != AtomicRmwOp::Xchg) || (is_f && !matches!(rmw, AtomicRmwOp::Add | AtomicRmwOp::Sub | AtomicRmwOp::Xchg)) {
                    return Err(self.err(format!("atomic {} on {t:?}", rmw.as_str())));
                }
                let raw = self.reg(if w == "32" { Rc::B32 } else { Rc::B64 });
                let pre = format!("atom.{sem}{scope}{ss}");
                match rmw {
                    AtomicRmwOp::Nand => {
                        // A compare-and-swap loop.
                        let (cur, n, nn) = (raw, self.reg(raw.c), self.reg(raw.c));
                        let again = self.reg(Rc::Pred);
                        self.op(format!("ld.relaxed{scope}{ss}.b{w} {cur}, [{p}]"));
                        let top = self.new_label();
                        self.label(&top);
                        self.op(format!("and.b{w} {n}, {cur}, {x}"));
                        self.op(format!("not.b{w} {n}, {n}"));
                        self.op(format!("{pre}.cas.b{w} {nn}, [{p}], {cur}, {n}"));
                        self.op(format!("setp.ne.b{w} {again}, {nn}, {cur}"));
                        self.op(format!("mov.b{w} {cur}, {nn}"));
                        self.op(format!("@{again} bra {top}"));
                    }
                    AtomicRmwOp::Sub => {
                        let neg = self.reg(raw.c);
                        if is_f {
                            self.op(format!("neg.f32 {neg}, {x}"));
                            self.op(format!("{pre}.add.f32 {raw}, [{p}], {neg}"));
                        } else {
                            self.op(format!("neg.s{w} {neg}, {x}"));
                            self.op(format!("{pre}.add.u{w} {raw}, [{p}], {neg}"));
                        }
                    }
                    _ => {
                        let (name, ty) = match rmw {
                            AtomicRmwOp::Add if is_f => ("add", String::from("f32")),
                            AtomicRmwOp::Add => ("add", format!("u{w}")),
                            AtomicRmwOp::And => ("and", format!("b{w}")),
                            AtomicRmwOp::Or => ("or", format!("b{w}")),
                            AtomicRmwOp::Xor => ("xor", format!("b{w}")),
                            AtomicRmwOp::Xchg => ("exch", format!("b{w}")),
                            AtomicRmwOp::MaxS => ("max", format!("s{w}")),
                            AtomicRmwOp::MinS => ("min", format!("s{w}")),
                            AtomicRmwOp::MaxU => ("max", format!("u{w}")),
                            _ => ("min", format!("u{w}")),
                        };
                        self.op(format!("{pre}.{name}.{ty} {raw}, [{p}], {x}"));
                    }
                }
                if t == Type::Ptr {
                    let to = self.space(v);
                    let c = self.convert_ptr(raw, MemSpace::Generic, to);
                    self.def(v, c);
                } else {
                    self.def(v, raw);
                }
            }
            _ => {
                let sem = Self::rmw_sem(order);
                if t == Type::F32 {
                    return Err(self.err("atomic.cas on f32; compare the bits as i32"));
                }
                let ev = ir::Value(node.args[1]);
                let dv = ir::Value(node.aux16 as u16 as u32);
                let (e, d) = if t == Type::Ptr {
                    (self.generic(ev)?, self.generic(dv)?)
                } else {
                    (self.val(ev)?, self.val(dv)?)
                };
                let w = if t == Type::I32 { "32" } else { "64" };
                let raw = self.reg(if w == "32" { Rc::B32 } else { Rc::B64 });
                self.op(format!("atom.{sem}{scope}{ss}.cas.b{w} {raw}, [{p}], {e}, {d}"));
                let ok = self.reg(Rc::Pred);
                self.op(format!("setp.eq.b{w} {ok}, {raw}, {e}"));
                if t == Type::Ptr {
                    let to = self.space(v);
                    let c = self.convert_ptr(raw, MemSpace::Generic, to);
                    self.def(v, c);
                } else {
                    self.def(v, raw);
                }
                self.def(ir::Value(v.0 + 1), ok);
            }
        }
        Ok(())
    }

    fn rmw_sem(order: MemOrder) -> &'static str {
        match order {
            MemOrder::Relaxed => "relaxed",
            MemOrder::Acquire => "acquire",
            MemOrder::Release => "release",
            // seq_cst is a fence.sc followed by an acq_rel operation.
            _ => "acq_rel",
        }
    }
}
