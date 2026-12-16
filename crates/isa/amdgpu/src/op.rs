//! Opcodes: one table per family, each entry a name, an encoding format and an opcode.

use crate::gfx11_ops::GFX11_OPS;
use crate::gfx12_ops::GFX12_OPS;

/// A generation of the instruction set, with its own opcode table and memory encodings.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum Arch {
    #[default]
    Gfx11,
    /// GFX12.0 (RDNA 4). Not GFX12.5, which encodes some instructions differently.
    Gfx12,
}

impl Arch {
    const fn ops(self) -> &'static [OpDesc] {
        match self {
            Self::Gfx11 => GFX11_OPS,
            Self::Gfx12 => GFX12_OPS,
        }
    }
}

/// What GFX12 calls the instructions it renamed. Each does the same, but the `min` and `max`
/// ones: they return the number when the other operand is a signaling NaN, where GFX11
/// returns a quiet NaN in IEEE mode.
const GFX12_NAMES: &[(&str, &str)] = &[
    ("ds_max_f32", "ds_max_num_f32"),
    ("ds_max_f64", "ds_max_num_f64"),
    ("ds_max_rtn_f32", "ds_max_num_rtn_f32"),
    ("ds_max_rtn_f64", "ds_max_num_rtn_f64"),
    ("ds_min_f32", "ds_min_num_f32"),
    ("ds_min_f64", "ds_min_num_f64"),
    ("ds_min_rtn_f32", "ds_min_num_rtn_f32"),
    ("ds_min_rtn_f64", "ds_min_num_rtn_f64"),
    ("flat_atomic_max_f32", "flat_atomic_max_num_f32"),
    ("flat_atomic_min_f32", "flat_atomic_min_num_f32"),
    ("global_atomic_csub_u32", "global_atomic_sub_clamp_u32"),
    ("global_atomic_max_f32", "global_atomic_max_num_f32"),
    ("global_atomic_min_f32", "global_atomic_min_num_f32"),
    ("s_add_i32", "s_add_co_i32"),
    ("s_add_u32", "s_add_co_u32"),
    ("s_addc_u32", "s_add_co_ci_u32"),
    ("s_addk_i32", "s_addk_co_i32"),
    ("s_sub_i32", "s_sub_co_i32"),
    ("s_sub_u32", "s_sub_co_u32"),
    ("s_subb_u32", "s_sub_co_ci_u32"),
    ("s_waitcnt_depctr", "s_wait_alu"),
    ("v_mad_i64_i32", "v_mad_co_i64_i32"),
    ("v_mad_u64_u32", "v_mad_co_u64_u32"),
    ("v_max3_f32", "v_max3_num_f32"),
    ("v_max_f32", "v_max_num_f32"),
    ("v_max_f64", "v_max_num_f64"),
    ("v_maxmin_f32", "v_maxmin_num_f32"),
    ("v_med3_f32", "v_med3_num_f32"),
    ("v_min3_f32", "v_min3_num_f32"),
    ("v_min_f32", "v_min_num_f32"),
    ("v_min_f64", "v_min_num_f64"),
    ("v_minmax_f32", "v_minmax_num_f32"),
    ("v_pk_max_f16", "v_pk_max_num_f16"),
    ("v_pk_min_f16", "v_pk_min_num_f16"),
];

/// Instruction encoding format.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum Fmt {
    /// Scalar ALU, one source: `s_mov_b32`.
    Sop1,
    /// Scalar ALU, two sources: `s_add_u32`.
    Sop2,
    /// Scalar ALU with a 16-bit immediate: `s_movk_i32`.
    Sopk,
    /// Scalar compare into SCC: `s_cmp_eq_u32`.
    Sopc,
    /// Scalar program control: `s_endpgm`, `s_waitcnt`, branches.
    Sopp,
    /// Scalar memory loads: `s_load_b32`.
    Smem,
    /// Vector ALU, one source (32-bit, or the VOP3 form `_e64`).
    Vop1,
    /// Vector ALU, two sources (32-bit, or `_e64`).
    Vop2,
    /// Vector compare (32-bit into VCC, or `_e64` into any SGPR mask).
    Vopc,
    /// Vector ALU, 64-bit encoding only.
    Vop3,
    /// `Vop3` with a scalar destination: `v_add_co_u32`, `v_mad_u64_u32`, `v_div_scale_f32`.
    Vop3b,
    /// Packed and mixed-precision vector ALU: `v_pk_add_f16`.
    Vop3p,
    /// LDS: `ds_load_b32`, `ds_add_rtn_u32`, `ds_bpermute_b32`.
    Ds,
    /// Flat (generic address) memory.
    Flat,
    /// Global memory.
    Global,
    /// Scratch (private) memory.
    Scratch,
    /// GFX11's vector cache invalidates, with no operands: `buffer_gl0_inv`, `buffer_gl1_inv`.
    Mubuf,
}

impl Fmt {
    /// Formats with both a 32-bit form and a VOP3 form (`_e32` / `_e64`).
    #[inline]
    pub const fn has_e64(self) -> bool {
        matches!(self, Self::Vop1 | Self::Vop2 | Self::Vopc)
    }
}

/// One opcode: name, format, opcode number, and what the generator learned about its syntax.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct OpDesc {
    pub name: &'static str,
    pub fmt: Fmt,
    pub code: u16,
    pub flags: u16,
}

impl OpDesc {
    /// Has a 32-bit form (`_e32`).
    pub const E32: u16 = 1 << 0;
    /// The 32-bit form prints without `_e32` (`v_nop`, `v_fmamk_f32`).
    pub const NOSUF: u16 = 1 << 1;
    /// Its 16-bit immediate prints in hex.
    pub const HEXIMM: u16 = 1 << 2;
    /// SOP1 with only a destination (`s_getpc_b64`).
    pub const DST_ONLY: u16 = 1 << 3;
    /// SOP1 with only a source (`s_setpc_b64`).
    pub const SRC_ONLY: u16 = 1 << 4;
    /// SOP1 with no operands.
    pub const NO_OPS: u16 = 1 << 5;
    /// DS fields present, in assembly order.
    pub const DS_VDST: u16 = 1 << 6;
    pub const DS_ADDR: u16 = 1 << 7;
    pub const DS_DATA0: u16 = 1 << 8;
    pub const DS_DATA1: u16 = 1 << 9;
    /// A zero immediate prints as `0x0`, not `0`.
    pub const HEX0: u16 = 1 << 10;
    /// The VOP3 form prints without `_e64`.
    pub const NOSUF64: u16 = 1 << 11;

    pub(crate) const fn new(name: &'static str, fmt: Fmt, code: u16) -> Self {
        Self { name, fmt, code, flags: 0 }
    }

    pub(crate) const fn f(mut self, flags: u16) -> Self {
        self.flags = flags;
        self
    }

    #[inline]
    pub const fn has(&self, flag: u16) -> bool {
        self.flags & flag != 0
    }
}

/// An opcode of one generation's table: its index, with the top bit set for GFX12.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct Op(u16);

impl Op {
    const GFX12: u16 = 1 << 15;

    const fn at(arch: Arch, i: usize) -> Self {
        Self(i as u16 | if matches!(arch, Arch::Gfx12) { Self::GFX12 } else { 0 })
    }

    /// Looks a GFX11 opcode up by its LLVM name, without `_e32` / `_e64`.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::on(Arch::Gfx11, name)
    }

    /// Looks an opcode of `arch` up by its LLVM name there.
    pub fn on(arch: Arch, name: &str) -> Option<Self> {
        arch.ops().binary_search_by(|d| d.name.cmp(name)).ok().map(|i| Self::at(arch, i))
    }

    /// The generation whose table this is from.
    #[inline]
    pub const fn arch(self) -> Arch {
        if self.0 & Self::GFX12 != 0 { Arch::Gfx12 } else { Arch::Gfx11 }
    }

    /// The GFX12 instruction that does what this GFX11 one does, with the same operands.
    /// None for what works differently there (waits, barriers, cache control) or is gone.
    pub fn to_gfx12(self) -> Option<Self> {
        let name = self.name();
        let new = GFX12_NAMES.iter().find(|n| n.0 == name).map_or(name, |n| n.1);
        if matches!(name, "s_waitcnt") { None } else { Self::on(Arch::Gfx12, new) }
    }

    /// The other way around: the GFX11 instruction that [`Op::to_gfx12`] makes this of.
    pub fn to_gfx11(self) -> Option<Self> {
        let name = self.name();
        let old = GFX12_NAMES.iter().find(|n| n.1 == name).map_or(name, |n| n.0);
        Self::on(Arch::Gfx11, old)
    }

    /// Like [`Op::from_name`], but panics on an unknown name: for code that names
    /// instructions as constants.
    #[track_caller]
    pub fn named(name: &str) -> Self {
        match Self::from_name(name) {
            Some(op) => op,
            None => panic!("unknown GFX11 instruction `{name}`"),
        }
    }

    #[inline]
    pub fn desc(self) -> &'static OpDesc {
        &self.arch().ops()[(self.0 & !Self::GFX12) as usize]
    }

    #[inline]
    pub fn name(self) -> &'static str {
        self.desc().name
    }

    #[inline]
    pub fn fmt(self) -> Fmt {
        self.desc().fmt
    }

    /// Every opcode of `arch`.
    pub fn all(arch: Arch) -> impl Iterator<Item = Self> {
        (0..arch.ops().len()).map(move |i| Self::at(arch, i))
    }
}
