//! SM and PTX ISA versions.
//!
//! The output declares the lowest `.version` it needs: the SM's minimum, raised by the
//! features the module uses. Lower versions load on more drivers.
//!
//! The rows come from NVIDIA's PTX ISA release notes and are to be confirmed against them.

/// The oldest SM this backend writes for: the scoped memory model (`atom.relaxed.gpu`,
/// `fence.acq_rel.gpu`) and independent thread scheduling start at `sm_70`.
pub const MIN_SM: u16 = 70;

/// `(sm, minimum PTX ISA version)`, ascending. An SM between rows takes the row below it.
const SM_PTX: &[(u16, (u8, u8))] = &[
    (70, (6, 0)),
    (72, (6, 1)),
    (75, (6, 3)),
    (80, (7, 0)),
    (86, (7, 1)),
    (87, (7, 4)),
    (89, (7, 8)),
    (90, (7, 8)),
    (100, (8, 6)),
    (120, (8, 7)),
];

/// The minimum PTX ISA version for `sm`.
pub fn sm_min_ptx(sm: u16) -> (u8, u8) {
    let mut v = SM_PTX[0].1;
    for &(row, ptx) in SM_PTX {
        if sm >= row {
            v = ptx;
        }
    }
    v
}

/// Features that raise the PTX version above the SM's minimum.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Feature {
    /// `activemask.b32`, used by every warp operation.
    ActiveMask,
    /// `alloca`, for `stack.alloc_dyn`.
    Alloca,
    /// `nanosleep`, for `spin_hint`.
    NanoSleep,
    /// `mma.sync.aligned.m16n8k8` and `ldmatrix.sync.aligned.m8n8` (`sm_75`+).
    Mma,
    /// `mma.sync.aligned.m16n8k16` (`sm_80`+).
    MmaSm80,
    /// `cp.async.ca/cg.shared.global`, `commit_group`, `wait_group` (`sm_80`+).
    CpAsync,
}

impl Feature {
    pub fn min_ptx(self) -> (u8, u8) {
        match self {
            Self::ActiveMask => (6, 2),
            Self::Alloca => (7, 3),
            Self::NanoSleep => (6, 3),
            Self::Mma => (6, 5),
            Self::MmaSm80 | Self::CpAsync => (7, 0),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::ActiveMask => "warp operations (activemask)",
            Self::Alloca => "stack.alloc_dyn (alloca)",
            Self::NanoSleep => "spin_hint (nanosleep)",
            Self::Mma => "Tensor Core mma.sync / ldmatrix (sm_75+, PTX 6.5)",
            Self::MmaSm80 => "Tensor Core mma.sync.m16n8k16 (sm_80+, PTX 7.0)",
            Self::CpAsync => "asynchronous copy cp.async (sm_80+, PTX 7.0)",
        }
    }
}
