//! AMD GPU processors (`gfx1100`, `gfx942`, `gfx11-generic`…) and their subtarget features.
//!
//! [`Target::gpu`](super::Target::gpu) holds the processor's `EF_AMDGPU_MACH_*` value from
//! `llvm/include/llvm/BinaryFormat/ELF.h`, which is also the low byte of the code object's
//! `e_flags`. [`Target::features`](super::Target::features) holds [`AmdGpuFeatures`], and
//! [`Target::os_version`](super::Target::os_version)`.0` the code object version (5 or 6).

/// Instruction-set family: each has its own encodings, hazards and memory-model table.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum AmdGpuFamily {
    /// GCN 5 (Vega): gfx900–gfx90c.
    Gfx9,
    /// CDNA 2: gfx90a.
    Gfx90a,
    /// CDNA 3: gfx942, gfx950.
    Gfx94,
    /// RDNA 2: gfx1030–gfx1036.
    Gfx10_3,
    /// RDNA 3 and 3.5: gfx1100–gfx1103, gfx1150–gfx1153.
    Gfx11,
    /// RDNA 4: gfx1200, gfx1201.
    Gfx12,
}

impl AmdGpuFamily {
    /// Returns `true` for families that run only 64-lane waves (GCN and CDNA).
    #[inline]
    pub const fn wave64_only(self) -> bool {
        matches!(self, Self::Gfx9 | Self::Gfx90a | Self::Gfx94)
    }
}

/// One AMD GPU processor, or a generic target that covers a family.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct AmdGpuProc {
    /// The LLVM processor name: `gfx1100`, `gfx11-generic`.
    pub name: &'static str,
    /// `EF_AMDGPU_MACH_*`.
    pub mach: u8,
    pub family: AmdGpuFamily,
    /// [`AmdGpuProc`] property bits (`XNACK`, `PACKED_TID`, `INIT16_BUG`…).
    pub props: u16,
}

impl AmdGpuProc {
    /// The processor supports the `xnack` feature (page-fault replay).
    pub const XNACK: u16 = 1 << 0;
    /// The processor supports the `sramecc` feature.
    pub const SRAMECC: u16 = 1 << 1;
    /// Work-item IDs arrive packed in `v0` (10 bits each) instead of one VGPR each.
    pub const PACKED_TID: u16 = 1 << 2;
    /// Scratch addressing is set up by the hardware: no private segment buffer or flat scratch
    /// init in user SGPRs.
    pub const ARCH_FLAT_SCRATCH: u16 = 1 << 3;
    /// Workgroup IDs are in `ttmp9` / `ttmp7`, not in system SGPRs.
    pub const ARCH_SGPRS: u16 = 1 << 4;
    /// In wave32, at least 16 user plus system SGPRs must be enabled (`FeatureUserSGPRInit16Bug`).
    pub const INIT16_BUG: u16 = 1 << 5;
    /// A generic target (`gfx11-generic`): needs code object v6 and sets a generic version.
    pub const GENERIC: u16 = 1 << 6;

    /// Returns `true` if every bit of `prop` is set.
    #[inline]
    pub const fn has(self, prop: u16) -> bool {
        self.props & prop == prop
    }

    /// Returns `true` for generic targets.
    #[inline]
    pub const fn is_generic(self) -> bool {
        self.has(Self::GENERIC)
    }

    /// The lowest code object version that can describe this processor.
    #[inline]
    pub const fn min_code_object(self) -> u8 {
        if self.is_generic() { 6 } else { 5 }
    }

    /// The `EF_AMDGPU_GENERIC_VERSION` this compiler writes for a generic target, or 0.
    #[inline]
    pub const fn generic_version(self) -> u8 {
        if self.is_generic() { 1 } else { 0 }
    }

    /// Finds a processor by its LLVM name (`gfx1100`, `gfx11-generic`).
    pub fn from_name(name: &str) -> Option<Self> {
        AMDGPU_PROCS.iter().copied().find(|p| p.name == name)
    }

    /// Finds a processor by its `EF_AMDGPU_MACH_*` value.
    pub fn from_mach(mach: u16) -> Option<Self> {
        AMDGPU_PROCS.iter().copied().find(|p| u16::from(p.mach) == mach)
    }
}

const fn p(name: &'static str, mach: u8, family: AmdGpuFamily, props: u16) -> AmdGpuProc {
    AmdGpuProc { name, mach, family, props }
}

const X: u16 = AmdGpuProc::XNACK;
const E: u16 = AmdGpuProc::SRAMECC;
const T: u16 = AmdGpuProc::PACKED_TID;
const S: u16 = AmdGpuProc::ARCH_FLAT_SCRATCH;
const A: u16 = AmdGpuProc::ARCH_SGPRS;
const B: u16 = AmdGpuProc::INIT16_BUG;
const G: u16 = AmdGpuProc::GENERIC;

use AmdGpuFamily::{Gfx9, Gfx90a, Gfx94, Gfx10_3, Gfx11, Gfx12};

/// The processors Obsidian knows, from `ELF.h` and `AMDGPUUsage.md` ("Processors", "Generic
/// processors"). Each one's family must also have encoder tables before code can be emitted.
pub const AMDGPU_PROCS: &[AmdGpuProc] = &[
    p("gfx900", 0x2c, Gfx9, X),
    p("gfx906", 0x2f, Gfx9, X | E),
    p("gfx908", 0x30, Gfx9, X | E),
    p("gfx9-generic", 0x51, Gfx9, X | G),
    p("gfx90a", 0x3f, Gfx90a, X | E | T),
    p("gfx942", 0x4c, Gfx94, X | E | T | S),
    p("gfx950", 0x4f, Gfx94, X | E | T | S),
    p("gfx9-4-generic", 0x5f, Gfx94, X | E | T | S | G),
    p("gfx1030", 0x36, Gfx10_3, 0),
    p("gfx1031", 0x37, Gfx10_3, 0),
    p("gfx1032", 0x38, Gfx10_3, 0),
    p("gfx1033", 0x39, Gfx10_3, 0),
    p("gfx1034", 0x3e, Gfx10_3, 0),
    p("gfx1035", 0x3d, Gfx10_3, 0),
    p("gfx1036", 0x45, Gfx10_3, 0),
    p("gfx10-3-generic", 0x53, Gfx10_3, G),
    p("gfx1100", 0x41, Gfx11, T | S | B),
    p("gfx1101", 0x46, Gfx11, T | S),
    p("gfx1102", 0x47, Gfx11, T | S | B),
    p("gfx1103", 0x44, Gfx11, T | S),
    p("gfx1150", 0x43, Gfx11, T | S),
    p("gfx1151", 0x4a, Gfx11, T | S),
    p("gfx1152", 0x55, Gfx11, T | S),
    p("gfx1153", 0x58, Gfx11, T | S),
    p("gfx11-generic", 0x54, Gfx11, T | S | B | G),
    p("gfx1200", 0x48, Gfx12, T | S | A),
    p("gfx1201", 0x4e, Gfx12, T | S | A),
    p("gfx12-generic", 0x59, Gfx12, T | S | A | G),
];

/// Subtarget feature bits for `amdgpu` (`Target::features`).
///
/// `xnack` and `sramecc` each have three states: neither bit set is LLVM's "any" (the code runs
/// with the feature on or off), and the `_ON` / `_OFF` bit pins it.
pub struct AmdGpuFeatures;

impl AmdGpuFeatures {
    /// 64-lane waves. Always set on GCN and CDNA; optional on RDNA, where wave32 is the default.
    pub const WAVE64: u64 = 1 << 0;
    pub const XNACK_ON: u64 = 1 << 1;
    pub const XNACK_OFF: u64 = 1 << 2;
    pub const SRAMECC_ON: u64 = 1 << 3;
    pub const SRAMECC_OFF: u64 = 1 << 4;
    /// CU mode on RDNA: a workgroup's waves share one CU (and its L0) instead of a WGP.
    pub const CUMODE: u64 = 1 << 5;

    /// Applies one feature token (`wavefrontsize64`, `xnack`, `sramecc`, `cumode`) to `features`,
    /// with `enable` from its `+` / `-` prefix. Returns `false` for an unknown name.
    pub fn apply(features: &mut u64, name: &str, enable: bool) -> bool {
        let (on, off) = match name {
            "wavefrontsize64" | "wave64" => {
                set(features, Self::WAVE64, enable);
                return true;
            }
            "wavefrontsize32" | "wave32" => {
                set(features, Self::WAVE64, !enable);
                return true;
            }
            "cumode" => {
                set(features, Self::CUMODE, enable);
                return true;
            }
            "xnack" => (Self::XNACK_ON, Self::XNACK_OFF),
            "sramecc" => (Self::SRAMECC_ON, Self::SRAMECC_OFF),
            _ => return false,
        };
        *features &= !(on | off);
        *features |= if enable { on } else { off };
        true
    }

    /// The `features="..."` spelling of `features`, leaving out `WAVE64` (written `wave=64`).
    /// Empty when no other bit is set.
    pub fn spelling(features: u64) -> alloc::string::String {
        let mut out = alloc::string::String::new();
        for (bit, tok) in [
            (Self::XNACK_ON, "+xnack"),
            (Self::XNACK_OFF, "-xnack"),
            (Self::SRAMECC_ON, "+sramecc"),
            (Self::SRAMECC_OFF, "-sramecc"),
            (Self::CUMODE, "+cumode"),
        ] {
            if features & bit != 0 {
                if !out.is_empty() {
                    out.push(',');
                }
                out.push_str(tok);
            }
        }
        out
    }
}

fn set(features: &mut u64, bit: u64, on: bool) {
    if on {
        *features |= bit;
    } else {
        *features &= !bit;
    }
}
