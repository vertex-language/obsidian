//! AIR GPU builtin arguments (`thread_position_in_grid`, `vertex_id`, etc.) and call-graph propagation.

use alloc::vec;
use alloc::vec::Vec;

use obsidian_ir as ir;
use obsidian_ir::{GpuOp, Opcode, SymKind};

/// A kernel argument the GPU fills in: what the `gpu.*` index and size queries read.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum Builtin {
    PosInGrid,
    PosInGroup,
    GroupPosInGrid,
    ThreadsPerGroup,
    GroupsPerGrid,
    IndexInGroup,
    IndexInSimd,
    SimdIndexInGroup,
    SimdsPerGroup,
    ThreadsPerSimd,
    ThreadsPerGrid,
    IndexInQuad,
    VertexId,
    InstanceId,
}

pub const BUILTINS: [Builtin; 14] = [
    Builtin::PosInGrid,
    Builtin::PosInGroup,
    Builtin::GroupPosInGrid,
    Builtin::ThreadsPerGroup,
    Builtin::GroupsPerGrid,
    Builtin::IndexInGroup,
    Builtin::IndexInSimd,
    Builtin::SimdIndexInGroup,
    Builtin::SimdsPerGroup,
    Builtin::ThreadsPerSimd,
    Builtin::ThreadsPerGrid,
    Builtin::IndexInQuad,
    Builtin::VertexId,
    Builtin::InstanceId,
];

/// The builtins Metal sizes by the grid's dimensions: in one kernel they are all `uint` or
/// all `uint3`.
const GRID_SHAPED: u16 = (1 << Builtin::PosInGrid as u16)
    | (1 << Builtin::PosInGroup as u16)
    | (1 << Builtin::GroupPosInGrid as u16)
    | (1 << Builtin::ThreadsPerGroup as u16)
    | (1 << Builtin::GroupsPerGrid as u16)
    | (1 << Builtin::ThreadsPerGrid as u16);

impl Builtin {
    /// The descriptor's name.
    pub fn air_name(self) -> &'static str {
        match self {
            Self::PosInGrid => "air.thread_position_in_grid",
            Self::PosInGroup => "air.thread_position_in_threadgroup",
            Self::GroupPosInGrid => "air.threadgroup_position_in_grid",
            Self::ThreadsPerGroup => "air.threads_per_threadgroup",
            Self::GroupsPerGrid => "air.threadgroups_per_grid",
            Self::IndexInGroup => "air.thread_index_in_threadgroup",
            Self::IndexInSimd => "air.thread_index_in_simdgroup",
            Self::SimdIndexInGroup => "air.simdgroup_index_in_threadgroup",
            Self::SimdsPerGroup => "air.simdgroups_per_threadgroup",
            Self::ThreadsPerSimd => "air.threads_per_simdgroup",
            Self::ThreadsPerGrid => "air.threads_per_grid",
            Self::IndexInQuad => "air.thread_index_in_quadgroup",
            Self::VertexId => "air.vertex_id",
            Self::InstanceId => "air.instance_id",
        }
    }

    /// The argument's name in `.ll`.
    pub fn arg_name(self) -> &'static str {
        &self.air_name()[4..]
    }

    fn bit(self) -> u16 {
        1 << (self as u16)
    }

    /// The builtin a query reads, and which component.
    pub fn of(op: GpuOp) -> Option<(Self, u32)> {
        use GpuOp as G;
        Some(match op {
            G::ThreadIdX => (Self::PosInGrid, 0),
            G::ThreadIdY => (Self::PosInGrid, 1),
            G::ThreadIdZ => (Self::PosInGrid, 2),
            G::GroupIdX => (Self::GroupPosInGrid, 0),
            G::GroupIdY => (Self::GroupPosInGrid, 1),
            G::GroupIdZ => (Self::GroupPosInGrid, 2),
            G::GroupSizeX => (Self::ThreadsPerGroup, 0),
            G::GroupSizeY => (Self::ThreadsPerGroup, 1),
            G::GroupSizeZ => (Self::ThreadsPerGroup, 2),
            G::GridGroupsX => (Self::GroupsPerGrid, 0),
            G::GridGroupsY => (Self::GroupsPerGrid, 1),
            G::GridGroupsZ => (Self::GroupsPerGrid, 2),
            G::LocalIdX => (Self::PosInGroup, 0),
            G::LocalIdY => (Self::PosInGroup, 1),
            G::LocalIdZ => (Self::PosInGroup, 2),
            G::LocalIndex => (Self::IndexInGroup, 0),
            G::LaneId => (Self::IndexInSimd, 0),
            G::SubgroupId => (Self::SimdIndexInGroup, 0),
            G::SubgroupSize => (Self::ThreadsPerSimd, 0),
            G::Subgroups => (Self::SimdsPerGroup, 0),
            G::GridSizeX => (Self::ThreadsPerGrid, 0),
            G::GridSizeY => (Self::ThreadsPerGrid, 1),
            G::GridSizeZ => (Self::ThreadsPerGrid, 2),
            G::QuadLaneId => (Self::IndexInQuad, 0),
            G::VertexId => (Self::VertexId, 0),
            G::InstanceId => (Self::InstanceId, 0),
            _ => return None,
        })
    }
}

/// Which builtins each function needs (directly or through its callees), and which are read
/// as vectors anywhere (`.y`/`.z`), so are passed as `uint3` everywhere.
pub struct BuiltinUse {
    pub per_fn: Vec<u16>,
    pub vector: u16,
}

impl BuiltinUse {
    pub fn list(&self, fi: usize) -> impl Iterator<Item = Builtin> + '_ {
        let mask = self.per_fn[fi];
        BUILTINS.into_iter().filter(move |b| mask & b.bit() != 0)
    }

    pub fn is_vector(&self, b: Builtin) -> bool {
        self.vector & b.bit() != 0
    }
}

pub fn builtin_use(m: &ir::Module, reach: &[usize]) -> BuiltinUse {
    let mut per_fn = vec![0u16; m.functions.len()];
    let mut vector = 0u16;
    let mut calls: Vec<Vec<usize>> = vec![Vec::new(); m.functions.len()];
    for &fi in reach {
        let func = &m.functions[fi];
        for b in &func.blocks {
            for &v in &b.insts {
                let node = func.insts[v.index()];
                match node.op {
                    Opcode::Gpu => {
                        if let Some((bi, comp)) = GpuOp::from_raw(node.subop).and_then(Builtin::of) {
                            per_fn[fi] |= bi.bit();
                            if comp != 0 {
                                vector |= bi.bit();
                            }
                        }
                    }
                    Opcode::Call => {
                        if let SymKind::Function(ci) = m.symbols[node.args[0] as usize].1 {
                            calls[fi].push(ci);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for &fi in reach {
            for &ci in &calls[fi] {
                let add = per_fn[ci] & !per_fn[fi];
                if add != 0 {
                    per_fn[fi] |= add;
                    changed = true;
                }
            }
        }
    }
    if vector & GRID_SHAPED != 0 {
        vector |= GRID_SHAPED;
    }
    BuiltinUse { per_fn, vector }
}

