//! GPU index/barrier/subgroup/quad operations (`GpuOp`) and transcendental math (`MathOp`).

/// The index and size queries take no operands and produce `i32`. `Barrier` keeps its memory
/// flags (`GpuOp::MEM_DEVICE | GpuOp::MEM_GROUP`) in `args[0]`. The subgroup operations take
/// their value in `args[0]` and, for shuffles and broadcast, a lane (`i32`) in `args[1]`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum GpuOp {
    ThreadIdX = 0, ThreadIdY, ThreadIdZ,
    GroupIdX, GroupIdY, GroupIdZ,
    GroupSizeX, GroupSizeY, GroupSizeZ,
    GridGroupsX, GridGroupsY, GridGroupsZ,
    LocalIdX, LocalIdY, LocalIdZ,
    LocalIndex,
    LaneId,
    SubgroupId,
    SubgroupSize,
    Subgroups,
    Barrier,
    Shuffle,
    ShuffleXor,
    ShuffleUp,
    ShuffleDown,
    Broadcast,
    BroadcastFirst,
    Ballot,
    Any,
    All,
    IsFirst,
    ReduceAdd,
    ReduceMin,
    ReduceMax,
    ReduceMinS,
    ReduceMinU,
    ReduceMaxS,
    ReduceMaxU,
    ScanInclAdd,
    ScanExclAdd,
    GridSizeX,
    GridSizeY,
    GridSizeZ,
    QuadLaneId,
    QuadShuffle,
    QuadShuffleXor,
    QuadBroadcast,
    SubgroupBarrier,
    QuadShuffleUp,
    QuadShuffleDown,
    QuadBallot,
    QuadAny,
    QuadAll,
    QuadReduceAdd,
    QuadReduceMin,
    QuadReduceMax,
    QuadReduceMinS,
    QuadReduceMinU,
    QuadReduceMaxS,
    QuadReduceMaxU,
    VertexId,
    InstanceId,
}

impl GpuOp {
    /// `gpu.barrier` memory flag: order device memory across the barrier.
    pub const MEM_DEVICE: u32 = 1;
    /// `gpu.barrier` memory flag: order group memory across the barrier.
    pub const MEM_GROUP: u32 = 2;

    pub const ALL: [Self; 62] = [
        Self::ThreadIdX, Self::ThreadIdY, Self::ThreadIdZ,
        Self::GroupIdX, Self::GroupIdY, Self::GroupIdZ,
        Self::GroupSizeX, Self::GroupSizeY, Self::GroupSizeZ,
        Self::GridGroupsX, Self::GridGroupsY, Self::GridGroupsZ,
        Self::LocalIdX, Self::LocalIdY, Self::LocalIdZ,
        Self::LocalIndex, Self::LaneId, Self::SubgroupId, Self::SubgroupSize, Self::Subgroups,
        Self::Barrier,
        Self::Shuffle, Self::ShuffleXor, Self::ShuffleUp, Self::ShuffleDown,
        Self::Broadcast, Self::BroadcastFirst,
        Self::Ballot, Self::Any, Self::All, Self::IsFirst,
        Self::ReduceAdd, Self::ReduceMin, Self::ReduceMax,
        Self::ReduceMinS, Self::ReduceMinU, Self::ReduceMaxS, Self::ReduceMaxU,
        Self::ScanInclAdd, Self::ScanExclAdd,
        Self::GridSizeX, Self::GridSizeY, Self::GridSizeZ, Self::QuadLaneId,
        Self::QuadShuffle, Self::QuadShuffleXor, Self::QuadBroadcast,
        Self::SubgroupBarrier,
        Self::QuadShuffleUp, Self::QuadShuffleDown,
        Self::QuadBallot, Self::QuadAny, Self::QuadAll,
        Self::QuadReduceAdd, Self::QuadReduceMin, Self::QuadReduceMax,
        Self::QuadReduceMinS, Self::QuadReduceMinU, Self::QuadReduceMaxS, Self::QuadReduceMaxU,
        Self::VertexId, Self::InstanceId,
    ];

    #[inline]
    pub const fn from_raw(raw: u8) -> Option<Self> {
        if (raw as usize) < Self::ALL.len() {
            Some(Self::ALL[raw as usize])
        } else {
            None
        }
    }

    /// The `.obs` name after `gpu.`: `thread_id.x`, `barrier`, `shuffle.xor`, `reduce.min_s`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ThreadIdX => "thread_id.x",
            Self::ThreadIdY => "thread_id.y",
            Self::ThreadIdZ => "thread_id.z",
            Self::GroupIdX => "group_id.x",
            Self::GroupIdY => "group_id.y",
            Self::GroupIdZ => "group_id.z",
            Self::GroupSizeX => "group_size.x",
            Self::GroupSizeY => "group_size.y",
            Self::GroupSizeZ => "group_size.z",
            Self::GridGroupsX => "grid_groups.x",
            Self::GridGroupsY => "grid_groups.y",
            Self::GridGroupsZ => "grid_groups.z",
            Self::LocalIdX => "local_id.x",
            Self::LocalIdY => "local_id.y",
            Self::LocalIdZ => "local_id.z",
            Self::LocalIndex => "local_index",
            Self::LaneId => "lane_id",
            Self::SubgroupId => "subgroup_id",
            Self::SubgroupSize => "subgroup_size",
            Self::Subgroups => "subgroups",
            Self::Barrier => "barrier",
            Self::Shuffle => "shuffle",
            Self::ShuffleXor => "shuffle.xor",
            Self::ShuffleUp => "shuffle.up",
            Self::ShuffleDown => "shuffle.down",
            Self::Broadcast => "broadcast",
            Self::BroadcastFirst => "broadcast_first",
            Self::Ballot => "ballot",
            Self::Any => "any",
            Self::All => "all",
            Self::IsFirst => "is_first",
            Self::ReduceAdd => "reduce.add",
            Self::ReduceMin => "reduce.min",
            Self::ReduceMax => "reduce.max",
            Self::ReduceMinS => "reduce.min_s",
            Self::ReduceMinU => "reduce.min_u",
            Self::ReduceMaxS => "reduce.max_s",
            Self::ReduceMaxU => "reduce.max_u",
            Self::ScanInclAdd => "scan.incl.add",
            Self::ScanExclAdd => "scan.excl.add",
            Self::GridSizeX => "grid_size.x",
            Self::GridSizeY => "grid_size.y",
            Self::GridSizeZ => "grid_size.z",
            Self::QuadLaneId => "quad_lane_id",
            Self::QuadShuffle => "quad.shuffle",
            Self::QuadShuffleXor => "quad.shuffle.xor",
            Self::QuadBroadcast => "quad.broadcast",
            Self::SubgroupBarrier => "subgroup_barrier",
            Self::QuadShuffleUp => "quad.shuffle.up",
            Self::QuadShuffleDown => "quad.shuffle.down",
            Self::QuadBallot => "quad.ballot",
            Self::QuadAny => "quad.any",
            Self::QuadAll => "quad.all",
            Self::QuadReduceAdd => "quad.reduce.add",
            Self::QuadReduceMin => "quad.reduce.min",
            Self::QuadReduceMax => "quad.reduce.max",
            Self::QuadReduceMinS => "quad.reduce.min_s",
            Self::QuadReduceMinU => "quad.reduce.min_u",
            Self::QuadReduceMaxS => "quad.reduce.max_s",
            Self::QuadReduceMaxU => "quad.reduce.max_u",
            Self::VertexId => "vertex_id",
            Self::InstanceId => "instance_id",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|op| op.as_str() == name)
    }

    /// Index and size queries: no operands, an `i32` result, the same value however often asked.
    #[inline]
    pub const fn is_query(self) -> bool {
        (self as u8) <= (Self::Subgroups as u8)
            || matches!(
                self,
                Self::GridSizeX
                    | Self::GridSizeY
                    | Self::GridSizeZ
                    | Self::QuadLaneId
                    | Self::VertexId
                    | Self::InstanceId
            )
    }

    /// `gpu.barrier` and `gpu.subgroup_barrier`: no result, a memory-flag operand.
    #[inline]
    pub const fn is_barrier(self) -> bool {
        matches!(self, Self::Barrier | Self::SubgroupBarrier)
    }

    /// Barriers and subgroup operations: they must not be moved across control flow
    /// (LLVM's `convergent`), so the optimizer treats them as having side effects.
    #[inline]
    pub const fn is_convergent(self) -> bool {
        !self.is_query()
    }

    /// Operations whose result type is the instruction's own type, written `<ty>.gpu.<op>`.
    #[inline]
    pub const fn is_typed(self) -> bool {
        matches!(
            self,
            Self::Shuffle
                | Self::ShuffleXor
                | Self::ShuffleUp
                | Self::ShuffleDown
                | Self::Broadcast
                | Self::BroadcastFirst
                | Self::ReduceAdd
                | Self::ReduceMin
                | Self::ReduceMax
                | Self::ReduceMinS
                | Self::ReduceMinU
                | Self::ReduceMaxS
                | Self::ReduceMaxU
                | Self::ScanInclAdd
                | Self::ScanExclAdd
                | Self::QuadShuffle
                | Self::QuadShuffleXor
                | Self::QuadShuffleUp
                | Self::QuadShuffleDown
                | Self::QuadBroadcast
                | Self::QuadReduceAdd
                | Self::QuadReduceMin
                | Self::QuadReduceMax
                | Self::QuadReduceMinS
                | Self::QuadReduceMinU
                | Self::QuadReduceMaxS
                | Self::QuadReduceMaxU
        )
    }

    /// Number of `Value` operands.
    #[inline]
    pub const fn operand_count(self) -> usize {
        match self {
            Self::Shuffle
            | Self::ShuffleXor
            | Self::ShuffleUp
            | Self::ShuffleDown
            | Self::Broadcast
            | Self::QuadShuffle
            | Self::QuadShuffleXor
            | Self::QuadShuffleUp
            | Self::QuadShuffleDown
            | Self::QuadBroadcast => 2,
            Self::BroadcastFirst
            | Self::Ballot
            | Self::Any
            | Self::All
            | Self::ReduceAdd
            | Self::ReduceMin
            | Self::ReduceMax
            | Self::ReduceMinS
            | Self::ReduceMinU
            | Self::ReduceMaxS
            | Self::ReduceMaxU
            | Self::ScanInclAdd
            | Self::ScanExclAdd
            | Self::QuadBallot
            | Self::QuadAny
            | Self::QuadAll
            | Self::QuadReduceAdd
            | Self::QuadReduceMin
            | Self::QuadReduceMax
            | Self::QuadReduceMinS
            | Self::QuadReduceMinU
            | Self::QuadReduceMaxS
            | Self::QuadReduceMaxU => 1,
            _ => 0,
        }
    }
}

/// The function of an [`Opcode::FMath`] instruction (low 7 bits of `InstNode::subop`;
/// bit 7 is [`MathOp::FAST`]).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum MathOp {
    Exp = 0,
    Exp2,
    Log,
    Log2,
    Sin,
    Cos,
    Tan,
    Pow,
    Rsqrt,
}

impl MathOp {
    /// `subop` bit selecting the fast (lower-precision) form: `f32.exp.fast`.
    pub const FAST: u8 = 0x80;

    pub const ALL: [Self; 9] = [
        Self::Exp, Self::Exp2, Self::Log, Self::Log2, Self::Sin, Self::Cos, Self::Tan, Self::Pow, Self::Rsqrt,
    ];

    #[inline]
    pub const fn from_raw(raw: u8) -> Option<Self> {
        let i = (raw & !Self::FAST) as usize;
        if i < Self::ALL.len() {
            Some(Self::ALL[i])
        } else {
            None
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exp => "exp",
            Self::Exp2 => "exp2",
            Self::Log => "log",
            Self::Log2 => "log2",
            Self::Sin => "sin",
            Self::Cos => "cos",
            Self::Tan => "tan",
            Self::Pow => "pow",
            Self::Rsqrt => "rsqrt",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|op| op.as_str() == name)
    }

    /// Number of operands: `pow` takes two, the rest one.
    #[inline]
    pub const fn arity(self) -> usize {
        match self {
            Self::Pow => 2,
            _ => 1,
        }
    }
}

