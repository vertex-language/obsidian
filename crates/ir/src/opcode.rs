//! `.obs` Bedrock SSA Opcodes (`ir::Opcode`), comparison predicates (`ir::IntCC`, `ir::FloatCC`),
//! and memory / atomic modifiers.

/// Integer and pointer comparison predicate (`cmp.eq`, `cmp.slt`, `cmp.ult`, etc.).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum IntCC {
    Eq  = 0,
    Ne  = 1,
    Slt = 2,
    Sle = 3,
    Sgt = 4,
    Sge = 5,
    Ult = 6,
    Ule = 7,
    Ugt = 8,
    Uge = 9,
}

impl IntCC {
    pub const ALL: [Self; 10] = [
        Self::Eq,
        Self::Ne,
        Self::Slt,
        Self::Sle,
        Self::Sgt,
        Self::Sge,
        Self::Ult,
        Self::Ule,
        Self::Ugt,
        Self::Uge,
    ];

    #[inline]
    pub const fn from_raw(raw: u8) -> Option<Self> {
        if (raw as usize) < Self::ALL.len() {
            Some(Self::ALL[raw as usize])
        } else {
            None
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Eq  => "eq",
            Self::Ne  => "ne",
            Self::Slt => "slt",
            Self::Sle => "sle",
            Self::Sgt => "sgt",
            Self::Sge => "sge",
            Self::Ult => "ult",
            Self::Ule => "ule",
            Self::Ugt => "ugt",
            Self::Uge => "uge",
        }
    }

    /// Logical negation of the comparison (`!(a cc b)`).
    #[inline]
    pub const fn invert(self) -> Self {
        match self {
            Self::Eq  => Self::Ne,
            Self::Ne  => Self::Eq,
            Self::Slt => Self::Sge,
            Self::Sge => Self::Slt,
            Self::Sle => Self::Sgt,
            Self::Sgt => Self::Sle,
            Self::Ult => Self::Uge,
            Self::Uge => Self::Ult,
            Self::Ule => Self::Ugt,
            Self::Ugt => Self::Ule,
        }
    }

    /// Swaps left and right operands (`a cc b` <-> `b cc' a`).
    #[inline]
    pub const fn commute(self) -> Self {
        match self {
            Self::Eq  => Self::Eq,
            Self::Ne  => Self::Ne,
            Self::Slt => Self::Sgt,
            Self::Sgt => Self::Slt,
            Self::Sle => Self::Sge,
            Self::Sge => Self::Sle,
            Self::Ult => Self::Ugt,
            Self::Ugt => Self::Ult,
            Self::Ule => Self::Uge,
            Self::Uge => Self::Ule,
        }
    }
}

/// IEEE-754 floating-point comparison predicate.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum FloatCC {
    Eq  = 0,
    Ne  = 1,
    Lt  = 2,
    Le  = 3,
    Gt  = 4,
    Ge  = 5,
    /// Ordered (neither operand is `NaN`).
    Ord = 6,
    /// Unordered (at least one operand is `NaN` — `is_nan()`).
    Uno = 7,
}

impl FloatCC {
    pub const ALL: [Self; 8] = [
        Self::Eq,
        Self::Ne,
        Self::Lt,
        Self::Le,
        Self::Gt,
        Self::Ge,
        Self::Ord,
        Self::Uno,
    ];

    #[inline]
    pub const fn from_raw(raw: u8) -> Option<Self> {
        if (raw as usize) < Self::ALL.len() {
            Some(Self::ALL[raw as usize])
        } else {
            None
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Eq  => "eq",
            Self::Ne  => "ne",
            Self::Lt  => "lt",
            Self::Le  => "le",
            Self::Gt  => "gt",
            Self::Ge  => "ge",
            Self::Ord => "ord",
            Self::Uno => "uno",
        }
    }
}

/// Atomic memory ordering (`relaxed`, `acquire`, `release`, `acqrel`, `seqcst`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum MemOrder {
    Relaxed = 0,
    Acquire = 1,
    Release = 2,
    AcqRel  = 3,
    SeqCst  = 4,
}

impl MemOrder {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Relaxed => "relaxed",
            Self::Acquire => "acquire",
            Self::Release => "release",
            Self::AcqRel  => "acqrel",
            Self::SeqCst  => "seqcst",
        }
    }
}

/// Atomic read-modify-write operation kind.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum AtomicRmwOp {
    Add  = 0,
    Sub  = 1,
    And  = 2,
    Or   = 3,
    Xor  = 4,
    Nand = 5,
    Xchg = 6,
    MaxS = 7,
    MinS = 8,
    MaxU = 9,
    MinU = 10,
}

impl AtomicRmwOp {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Add  => "add",
            Self::Sub  => "sub",
            Self::And  => "and",
            Self::Or   => "or",
            Self::Xor  => "xor",
            Self::Nand => "nand",
            Self::Xchg => "xchg",
            Self::MaxS => "max_s",
            Self::MinS => "min_s",
            Self::MaxU => "max_u",
            Self::MinU => "min_u",
        }
    }
}

/// Extending load kind (`load.ext_u8`, `load.ext_s8`, etc.).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum LoadExtKind {
    U8  = 0,
    S8  = 1,
    U16 = 2,
    S16 = 3,
    U32 = 4,
    S32 = 5,
}

impl LoadExtKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::U8  => "ext_u8",
            Self::S8  => "ext_s8",
            Self::U16 => "ext_u16",
            Self::S16 => "ext_s16",
            Self::U32 => "ext_u32",
            Self::S32 => "ext_s32",
        }
    }
}

/// Intentional hardware trap reason (`trap <reason>`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum TrapReason {
    Unreachable = 0,
    BoundsCheck = 1,
    IntOverflow = 2,
    DivByZero   = 3,
    Abort       = 4,
}

impl TrapReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unreachable => "unreachable",
            Self::BoundsCheck => "bounds_check",
            Self::IntOverflow => "int_overflow",
            Self::DivByZero   => "div_by_zero",
            Self::Abort       => "abort",
        }
    }
}

/// `.obs` Bedrock SSA Opcodes (`1 byte` discriminant).
///
/// Paired with `InstNode::ty` (`ir::Type`), `(ty, op)` uniquely identifies `<type>.<op>`
/// (for example, `(Type::I64, Opcode::Add)` is `i64.add`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum Opcode {
    // --- 0. Structural SSA Slots ---
    /// Dead or fused instruction slot; ignored during codegen.
    Tombstone = 0,
    /// Incoming function or basic-block parameter: `args = [block_id, param_index]`.
    BlockParam,
    /// Secondary output projection of a multi-value instruction: `args = [primary_inst_id, result_idx]`.
    ResultProj,

    // --- 1. Constants, Symbols, Pointers, Stack & Variadics ---
    /// Inline 32-bit sign-extended constant (`args[0] as i32`) or 64-bit constant pool index.
    Const,
    /// `ptr.sym @sym, offset`: `args = [sym_id, offset_i32]`.
    PtrSym,
    /// `ptr.add %base, %offset`: `args = [base, offset]`.
    PtrAdd,
    /// `ptr.diff %p1, %p2`: `args = [p1, p2]`.
    PtrDiff,
    /// `ptr.to_int` / `ptr.from_int`.
    PtrToInt,
    PtrFromInt,
    /// `stack.slot size=N, align=M`: `args = [size_bytes, align_bytes]`.
    StackSlot,
    /// `stack.alloc_dyn %bytes, align=M`: `args = [bytes_val, align_bytes]`.
    StackAllocDyn,
    FrameAddr,
    ReturnAddr,
    VaStart,
    VaEnd,
    VaArg,

    // --- 2. Integer Arithmetic (Standard, Overflow, Saturating, Carry, Widening) ---
    Add,
    Sub,
    Mul,
    Neg,
    Abs,
    DivS,
    DivU,
    RemS,
    RemU,
    /// Produces `(quotient, remainder)` via `ResultProj`.
    DivRemS,
    DivRemU,
    /// Produces `(result, overflow_i1)` via `ResultProj`.
    AddOvfS,
    AddOvfU,
    SubOvfS,
    SubOvfU,
    MulOvfS,
    MulOvfU,
    /// Saturating arithmetic (`MIN..=MAX`).
    AddSatS,
    AddSatU,
    SubSatS,
    SubSatU,
    /// Carry-chained arithmetic (`args = [a, b]`, `aux16 = carry_in_i1`), produces `(res, carry_out_i1)`.
    AddCarry,
    SubBorrow,
    /// Widening multiply (`args = [a, b]`), produces `(low, high)` via `ResultProj`.
    MulWideS,
    MulWideU,

    // --- 3. Bitwise, Shifts & Bit Manipulation ---
    And,
    Or,
    Xor,
    Not,
    AndNot,
    OrNot,
    XorNot,
    Shl,
    ShrU,
    ShrS,
    Rotl,
    Rotr,
    /// Funnel shifts: `args = [hi, lo]`, `aux16 = amt`.
    Fshl,
    Fshr,
    Clz,
    Ctz,
    Popcnt,
    ByteSwap,
    BitReverse,
    Clmul,

    // --- 4. Comparisons & Branchless Selection ---
    /// Integer / pointer comparison: `subop = IntCC as u8`, `args = [lhs, rhs]`, `ty = Type::I1`.
    ICmp,
    /// Floating-point comparison: `subop = FloatCC as u8`, `args = [lhs, rhs]`, `ty = Type::I1`.
    FCmp,
    /// `<type>.select %cond_i1, %if_true, %if_false`.
    Select,
    MinS,
    MinU,
    MaxS,
    MaxU,

    // --- 5. Width Conversions, Casts & Bitcasts ---
    ExtU,
    ExtS,
    Trunc,
    Bitcast,
    FromFloatSatS,
    FromFloatSatU,
    FromFloatTruncS,
    FromFloatTruncU,
    FloatFromIntS,
    FloatFromIntU,
    FloatPromote,
    FloatDemote,

    // --- 6. Floating-Point Math (`f32`, `f64`) ---
    FAdd,
    FSub,
    FMul,
    FDiv,
    FSqrt,
    FFma,
    FCopysign,
    FFloor,
    FCeil,
    FTrunc,
    FNearest,
    FMin,
    FMax,

    // --- 7. Memory, Bulk Memory, Prefetch & Atomics ---
    /// `<type>.load %ptr, offset=N`: `args[0] = ptr`, `aux16 = offset`.
    Load,
    /// Extending load (`subop = LoadExtKind as u8`).
    LoadExt,
    /// `<type>.store %ptr, %val, offset=N`: `args = [ptr, val]`, `aux16 = offset`.
    Store,
    /// `mem.copy %dst, %src, %len`.
    MemCopy,
    /// `mem.fill %dst, %byte, %len`.
    MemFill,
    MemPrefetch,
    AtomicLoad,
    AtomicStore,
    AtomicRmw,
    /// Produces `(old_val, success_i1)` via `ResultProj`.
    AtomicCas,
    MemFence,
    SpinHint,

    // --- 8. Calls, Control Flow & Terminators ---
    Call,
    CallIndirect,
    CallUnwind,
    ResumeUnwind,
    TailCall,
    TailCallIndirect,
    Br,
    BrIf,
    BrTable,
    Ret,
    Trap,

    // --- 9. Portable 128-Bit SIMD (`v128`, lane format in `subop`) ---
    V128Splat,
    V128ExtractLane,
    V128ReplaceLane,
    V128Shuffle,
    V128Swizzle,
    V128Add,
    V128Sub,
    V128Mul,
    V128Fma,
    V128Bitselect,
    V128Bitmask,
    V128ReduceAdd,
    V128ReduceMin,
    V128ReduceMax,
    /// Inline assembly block (`asm "..."`, side-table index in `args[0]`).
    InlineAsm,

    // --- 10. GPU (`subop = GpuOp as u8`) and transcendental math (`subop = MathOp | fast`) ---
    /// `gpu.<op>`: a GPU index query, barrier or subgroup operation. Operands, if any, in `args`.
    Gpu,
    /// `<f32|f64>.<math>[.fast] %a[, %b]`: `exp`, `log`, `sin`, `pow`, `rsqrt`, ...
    FMath,
}

/// The operation of an [`Opcode::Gpu`] instruction (`InstNode::subop`).
///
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
}

impl GpuOp {
    /// `gpu.barrier` memory flag: order device memory across the barrier.
    pub const MEM_DEVICE: u32 = 1;
    /// `gpu.barrier` memory flag: order group memory across the barrier.
    pub const MEM_GROUP: u32 = 2;

    pub const ALL: [Self; 40] = [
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
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|op| op.as_str() == name)
    }

    /// Index and size queries: no operands, an `i32` result, the same value however often asked.
    #[inline]
    pub const fn is_query(self) -> bool {
        (self as u8) <= (Self::Subgroups as u8)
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
        )
    }

    /// Number of `Value` operands.
    #[inline]
    pub const fn operand_count(self) -> usize {
        match self {
            Self::Shuffle | Self::ShuffleXor | Self::ShuffleUp | Self::ShuffleDown | Self::Broadcast => 2,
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
            | Self::ScanExclAdd => 1,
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

impl Opcode {
    /// Returns `true` if this opcode is a basic-block terminator (`br`, `br_if`, `ret`, `trap`, etc.).
    #[inline]
    pub const fn is_terminator(self) -> bool {
        matches!(
            self,
            Self::Br
                | Self::BrIf
                | Self::BrTable
                | Self::CallUnwind
                | Self::ResumeUnwind
                | Self::TailCall
                | Self::TailCallIndirect
                | Self::Ret
                | Self::Trap
        )
    }

    /// Returns the `.obs` operation suffix (the `<op>` in `<type>.<op>`).
    pub const fn op_name(self) -> &'static str {
        match self {
            Self::Tombstone        => "tombstone",
            Self::BlockParam       => "param",
            Self::ResultProj       => "proj",
            Self::Const            => "const",
            Self::PtrSym           => "sym",
            Self::PtrAdd           => "add",
            Self::PtrDiff          => "diff",
            Self::PtrToInt         => "to_int",
            Self::PtrFromInt       => "from_int",
            Self::StackSlot        => "stack.slot",
            Self::StackAllocDyn    => "stack.alloc_dyn",
            Self::FrameAddr        => "frame.addr",
            Self::ReturnAddr       => "frame.return_addr",
            Self::VaStart          => "va.start",
            Self::VaEnd            => "va.end",
            Self::VaArg            => "va.arg",
            Self::Add | Self::FAdd | Self::V128Add => "add",
            Self::Sub | Self::FSub | Self::V128Sub => "sub",
            Self::Mul | Self::FMul | Self::V128Mul => "mul",
            Self::Neg              => "neg",
            Self::Abs              => "abs",
            Self::DivS             => "div.s",
            Self::DivU             => "div.u",
            Self::RemS             => "rem.s",
            Self::RemU             => "rem.u",
            Self::DivRemS          => "divrem.s",
            Self::DivRemU          => "divrem.u",
            Self::AddOvfS          => "add.ovf_s",
            Self::AddOvfU          => "add.ovf_u",
            Self::SubOvfS          => "sub.ovf_s",
            Self::SubOvfU          => "sub.ovf_u",
            Self::MulOvfS          => "mul.ovf_s",
            Self::MulOvfU          => "mul.ovf_u",
            Self::AddSatS          => "add.sat_s",
            Self::AddSatU          => "add.sat_u",
            Self::SubSatS          => "sub.sat_s",
            Self::SubSatU          => "sub.sat_u",
            Self::AddCarry         => "add.carry",
            Self::SubBorrow        => "sub.borrow",
            Self::MulWideS         => "mul.wide_s",
            Self::MulWideU         => "mul.wide_u",
            Self::And              => "and",
            Self::Or               => "or",
            Self::Xor              => "xor",
            Self::Not              => "not",
            Self::AndNot           => "and_not",
            Self::OrNot            => "or_not",
            Self::XorNot           => "xor_not",
            Self::Shl              => "shl",
            Self::ShrU             => "shr.u",
            Self::ShrS             => "shr.s",
            Self::Rotl             => "rotl",
            Self::Rotr             => "rotr",
            Self::Fshl             => "fshl",
            Self::Fshr             => "fshr",
            Self::Clz              => "clz",
            Self::Ctz              => "ctz",
            Self::Popcnt           => "popcnt",
            Self::ByteSwap         => "byte_swap",
            Self::BitReverse       => "bit_reverse",
            Self::Clmul            => "clmul",
            Self::ICmp | Self::FCmp => "cmp",
            Self::Select           => "select",
            Self::MinS             => "min.s",
            Self::MinU             => "min.u",
            Self::MaxS             => "max.s",
            Self::MaxU             => "max.u",
            Self::ExtU             => "ext.u",
            Self::ExtS             => "ext.s",
            Self::Trunc            => "trunc",
            Self::Bitcast          => "bitcast",
            Self::FromFloatSatS    => "from_float.sat_s",
            Self::FromFloatSatU    => "from_float.sat_u",
            Self::FromFloatTruncS  => "from_float.trunc_s",
            Self::FromFloatTruncU  => "from_float.trunc_u",
            Self::FloatFromIntS    => "from_int.s",
            Self::FloatFromIntU    => "from_int.u",
            Self::FloatPromote     => "promote",
            Self::FloatDemote      => "demote",
            Self::FDiv             => "div",
            Self::FSqrt            => "sqrt",
            Self::FFma | Self::V128Fma => "fma",
            Self::FCopysign        => "copysign",
            Self::FFloor           => "floor",
            Self::FCeil            => "ceil",
            Self::FTrunc           => "trunc",
            Self::FNearest         => "nearest",
            Self::FMin             => "min",
            Self::FMax             => "max",
            Self::Load             => "load",
            Self::LoadExt          => "load",
            Self::Store            => "store",
            Self::MemCopy          => "mem.copy",
            Self::MemFill          => "mem.fill",
            Self::MemPrefetch      => "mem.prefetch",
            Self::AtomicLoad       => "atomic.load",
            Self::AtomicStore      => "atomic.store",
            Self::AtomicRmw        => "atomic.rmw",
            Self::AtomicCas        => "atomic.cas",
            Self::MemFence         => "mem.fence",
            Self::SpinHint         => "cpu.spin_hint",
            Self::Call             => "call",
            Self::CallIndirect     => "call.indirect",
            Self::CallUnwind       => "call.unwind",
            Self::ResumeUnwind     => "resume.unwind",
            Self::TailCall         => "tailcall",
            Self::TailCallIndirect => "tailcall.indirect",
            Self::Br               => "br",
            Self::BrIf             => "br_if",
            Self::BrTable          => "br_table",
            Self::Ret              => "ret",
            Self::Trap             => "trap",
            Self::V128Splat        => "splat",
            Self::V128ExtractLane  => "extract_lane",
            Self::V128ReplaceLane  => "replace_lane",
            Self::V128Shuffle      => "shuffle",
            Self::V128Swizzle      => "swizzle",
            Self::V128Bitselect    => "bitselect",
            Self::V128Bitmask      => "bitmask",
            Self::V128ReduceAdd    => "reduce_add",
            Self::V128ReduceMin    => "reduce_min",
            Self::V128ReduceMax    => "reduce_max",
            Self::InlineAsm        => "asm",
            Self::Gpu              => "gpu",
            Self::FMath            => "math",
        }
    }

    /// All Bedrock opcodes in exact `#[repr(u8)]` discriminant order (used by `.obsbc` bitcode decoding).
    pub const ALL: &'static [Self] = &[
        Self::Tombstone,
        Self::BlockParam,
        Self::ResultProj,
        Self::Const,
        Self::PtrSym,
        Self::PtrAdd,
        Self::PtrDiff,
        Self::PtrToInt,
        Self::PtrFromInt,
        Self::StackSlot,
        Self::StackAllocDyn,
        Self::FrameAddr,
        Self::ReturnAddr,
        Self::VaStart,
        Self::VaEnd,
        Self::VaArg,
        Self::Add,
        Self::Sub,
        Self::Mul,
        Self::Neg,
        Self::Abs,
        Self::DivS,
        Self::DivU,
        Self::RemS,
        Self::RemU,
        Self::DivRemS,
        Self::DivRemU,
        Self::AddOvfS,
        Self::AddOvfU,
        Self::SubOvfS,
        Self::SubOvfU,
        Self::MulOvfS,
        Self::MulOvfU,
        Self::AddSatS,
        Self::AddSatU,
        Self::SubSatS,
        Self::SubSatU,
        Self::AddCarry,
        Self::SubBorrow,
        Self::MulWideS,
        Self::MulWideU,
        Self::And,
        Self::Or,
        Self::Xor,
        Self::Not,
        Self::AndNot,
        Self::OrNot,
        Self::XorNot,
        Self::Shl,
        Self::ShrU,
        Self::ShrS,
        Self::Rotl,
        Self::Rotr,
        Self::Fshl,
        Self::Fshr,
        Self::Clz,
        Self::Ctz,
        Self::Popcnt,
        Self::ByteSwap,
        Self::BitReverse,
        Self::Clmul,
        Self::ICmp,
        Self::FCmp,
        Self::Select,
        Self::MinS,
        Self::MinU,
        Self::MaxS,
        Self::MaxU,
        Self::ExtU,
        Self::ExtS,
        Self::Trunc,
        Self::Bitcast,
        Self::FromFloatSatS,
        Self::FromFloatSatU,
        Self::FromFloatTruncS,
        Self::FromFloatTruncU,
        Self::FloatFromIntS,
        Self::FloatFromIntU,
        Self::FloatPromote,
        Self::FloatDemote,
        Self::FAdd,
        Self::FSub,
        Self::FMul,
        Self::FDiv,
        Self::FSqrt,
        Self::FFma,
        Self::FCopysign,
        Self::FFloor,
        Self::FCeil,
        Self::FTrunc,
        Self::FNearest,
        Self::FMin,
        Self::FMax,
        Self::Load,
        Self::LoadExt,
        Self::Store,
        Self::MemCopy,
        Self::MemFill,
        Self::MemPrefetch,
        Self::AtomicLoad,
        Self::AtomicStore,
        Self::AtomicRmw,
        Self::AtomicCas,
        Self::MemFence,
        Self::SpinHint,
        Self::Call,
        Self::CallIndirect,
        Self::CallUnwind,
        Self::ResumeUnwind,
        Self::TailCall,
        Self::TailCallIndirect,
        Self::Br,
        Self::BrIf,
        Self::BrTable,
        Self::Ret,
        Self::Trap,
        Self::V128Splat,
        Self::V128ExtractLane,
        Self::V128ReplaceLane,
        Self::V128Shuffle,
        Self::V128Swizzle,
        Self::V128Add,
        Self::V128Sub,
        Self::V128Mul,
        Self::V128Fma,
        Self::V128Bitselect,
        Self::V128Bitmask,
        Self::V128ReduceAdd,
        Self::V128ReduceMin,
        Self::V128ReduceMax,
        Self::InlineAsm,
        Self::Gpu,
        Self::FMath,
    ];

    /// Safely decodes a raw `u8` opcode tag into an [`Opcode`].
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        let idx = raw as usize;
        if idx < Self::ALL.len() {
            Some(Self::ALL[idx])
        } else {
            None
        }
    }
}

const _: () = {
    let mut i = 0;
    while i < Opcode::ALL.len() {
        assert!(Opcode::ALL[i] as usize == i);
        i += 1;
    }
};
