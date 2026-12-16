//! Divergence analysis: which values may differ between the threads of one subgroup.
//!
//! A value is **divergent** when it can hold different values in threads that run together
//! (one SIMD wave, one warp); otherwise it is **uniform**. A branch on a divergent
//! condition is a divergent branch. The rules are those of LLVM's
//! `GenericUniformityAnalysis`:
//!
//! - **Sources:** `gpu.local_id`, `gpu.thread_id`, `gpu.local_index`, `gpu.lane_id`,
//!   `gpu.is_first`, `gpu.quad_lane_id`, shuffles, scans and quad operations; atomics; calls.
//! - **Data:** an instruction with a divergent operand is divergent, except the subgroup
//!   operations whose result is the same in every thread (`broadcast`, `broadcast_first`,
//!   `ballot`, `any`, `all`, `reduce.*`). A load through a divergent address is divergent.
//! - **Sync:** a block parameter is divergent where two paths from a divergent branch meet,
//!   since the threads arrive with values from different paths: at any block both sides can
//!   reach before all the threads have gathered again (at [`Cfg::join`], which counts).
//! - **Time:** when threads can leave a loop on different trips, a value made in the loop is
//!   divergent where it is used after it ([`Divergence::escapes`]), as each thread has the
//!   one of its own last trip. Inside the loop it may still be uniform.

use alloc::vec;
use alloc::vec::Vec;

use obsidian_ir::{Function, GpuOp, Opcode, Value};

use crate::cfg::Cfg;

/// The result for one function.
#[derive(Clone, Debug)]
pub struct Divergence {
    /// Per value (instruction results and block parameters): may differ between the threads
    /// that run its block together.
    pub value: Vec<bool>,
    /// Per block: its terminator is a conditional branch on a divergent value.
    pub branch: Vec<bool>,
    /// Per loop of `cfg`: its threads may leave it on different trips.
    pub divergent_loop: Vec<bool>,
    /// Per value: the block that makes it (`usize::MAX` for none, or for a constant, a symbol
    /// or a stack slot, which are the same on every trip).
    pub home: Vec<usize>,
    pub cfg: Cfg,
}

impl Divergence {
    pub fn is_divergent(&self, v: Value) -> bool {
        self.value.get(v.index()).copied().unwrap_or(true)
    }

    /// `v`, used in `block`, was made in a loop that does not hold `block` and that threads
    /// may have left on different trips.
    pub fn escapes(&self, v: Value, block: usize) -> bool {
        let home = self.home.get(v.index()).copied().unwrap_or(usize::MAX);
        if home == usize::MAX {
            return false;
        }
        self.cfg.loops_of(home).take_while(|&l| !self.cfg.loops[l].blocks[block]).any(|l| self.divergent_loop[l])
    }

    /// `v` may differ between the threads that use it in `block`.
    pub fn is_divergent_in(&self, v: Value, block: usize) -> bool {
        self.is_divergent(v) || self.escapes(v, block)
    }
}

fn gpu_source(op: GpuOp) -> bool {
    use GpuOp as G;
    matches!(
        op,
        G::ThreadIdX
            | G::ThreadIdY
            | G::ThreadIdZ
            | G::LocalIdX
            | G::LocalIdY
            | G::LocalIdZ
            | G::LocalIndex
            | G::LaneId
            | G::IsFirst
            | G::QuadLaneId
            | G::VertexId
            | G::InstanceId
    )
}

/// Subgroup operations whose result is the same in every active thread.
fn gpu_uniform_result(op: GpuOp) -> bool {
    use GpuOp as G;
    matches!(
        op,
        G::Broadcast
            | G::BroadcastFirst
            | G::Ballot
            | G::Any
            | G::All
            | G::ReduceAdd
            | G::ReduceMin
            | G::ReduceMax
            | G::ReduceMinS
            | G::ReduceMinU
            | G::ReduceMaxS
            | G::ReduceMaxU
    )
}

fn gpu_divergent_result(op: GpuOp) -> bool {
    use GpuOp as G;
    matches!(
        op,
        G::Shuffle
            | G::ShuffleXor
            | G::ShuffleUp
            | G::ShuffleDown
            | G::ScanInclAdd
            | G::ScanExclAdd
            | G::QuadShuffle
            | G::QuadShuffleXor
            | G::QuadBroadcast
            | G::QuadShuffleUp
            | G::QuadShuffleDown
            | G::QuadBallot
            | G::QuadAny
            | G::QuadAll
            | G::QuadReduceAdd
            | G::QuadReduceMin
            | G::QuadReduceMax
            | G::QuadReduceMinS
            | G::QuadReduceMinU
            | G::QuadReduceMaxS
            | G::QuadReduceMaxU
    )
}

/// Runs the analysis on `func`. `per_thread` tells whether a pointer may lead to memory each
/// thread has its own copy of (its stack), where the same address holds different values.
pub fn divergence(func: &Function, per_thread: impl Fn(Value) -> bool) -> Divergence {
    let n = func.insts.len();
    let nb = func.blocks.len();
    let cfg = Cfg::new(func);
    let incoming = crate::incoming(func);

    let mut home = vec![usize::MAX; n];
    for (b, block) in func.blocks.iter().enumerate() {
        for &v in block.params.iter().chain(&block.insts) {
            if !matches!(func.insts[v.index()].op, Opcode::Const | Opcode::PtrSym | Opcode::StackSlot) {
                home[v.index()] = b;
                func.extra_result_values(v).iter().for_each(|x| home[x.index()] = b);
            }
        }
    }

    // Sources that do not depend on operands.
    let mut value: Vec<bool> = func
        .insts
        .iter()
        .map(|node| match node.op {
            Opcode::Gpu => GpuOp::from_raw(node.subop).is_some_and(|op| gpu_source(op) || gpu_divergent_result(op)),
            Opcode::AtomicRmw | Opcode::AtomicCas | Opcode::AtomicLoad => true,
            Opcode::Call | Opcode::CallIndirect | Opcode::CallUnwind | Opcode::InlineAsm | Opcode::TargetIntrinsic => true,
            Opcode::Load | Opcode::LoadExt => per_thread(Value(node.args[0])),
            _ => false,
        })
        .collect();
    // The further results of those.
    for i in 0..n {
        if func.insts[i].op == Opcode::ResultProj {
            value[i] = value[func.insts[i].args[0] as usize];
        }
    }
    let divergent_loop = vec![false; cfg.loops.len()];
    let mut d = Divergence { value, branch: vec![false; nb], divergent_loop, home, cfg };

    let mut changed = true;
    while changed {
        changed = false;
        for b in 0..nb {
            for &v in &func.blocks[b].insts {
                let node = &func.insts[v.index()];
                if d.value[v.index()] || node.op == Opcode::Gpu && GpuOp::from_raw(node.subop).is_some_and(gpu_uniform_result) {
                    continue;
                }
                let mut any = false;
                obsidian_opt::visit_operands(func, node, |o| any |= d.is_divergent_in(o, b));
                if any {
                    d.value[v.index()] = true;
                    func.extra_result_values(v).iter().for_each(|x| d.value[x.index()] = true);
                    changed = true;
                }
            }
            // Block parameters: data from any incoming argument. Arguments count as used here,
            // not where they are passed.
            for (pi, &p) in func.blocks[b].params.iter().enumerate() {
                if !d.value[p.index()] && incoming[b].get(pi).is_some_and(|args| args.iter().any(|&a| d.is_divergent_in(a, b))) {
                    d.value[p.index()] = true;
                    changed = true;
                }
            }
        }
        // Divergent branches: the parameters of the blocks where their paths meet, and the
        // loops they leave.
        for b in 0..nb {
            let Some(&last) = func.blocks[b].insts.last() else { continue };
            let node = &func.insts[last.index()];
            let div = matches!(node.op, Opcode::BrIf | Opcode::BrTable) && d.is_divergent_in(Value(node.args[0]), b);
            if !div || d.branch[b] || !d.cfg.reachable(b) {
                continue;
            }
            d.branch[b] = true;
            changed = true;
            let join = d.cfg.join(b);
            for l in d.cfg.loops_of(b).collect::<Vec<_>>() {
                d.divergent_loop[l] |= join.is_none_or(|j| !d.cfg.loops[l].blocks[j]);
            }
            let mut sides = vec![0u32; nb];
            for &s in &d.cfg.succs[b] {
                let mut set = d.cfg.reach(&[s], join);
                if let Some(j) = join {
                    set[j] = true;
                }
                sides.iter_mut().zip(&set).for_each(|(n, &x)| *n += u32::from(x));
            }
            for (j, _) in sides.iter().enumerate().filter(|&(_, &n)| n > 1) {
                for &p in &func.blocks[j].params {
                    d.value[p.index()] = true;
                }
            }
        }
    }
    d
}
