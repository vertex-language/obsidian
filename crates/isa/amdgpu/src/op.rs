//! Opcodes: one table per family, each entry a name, an encoding format and an opcode.

use alloc::string::String;

use crate::gfx11_ops::GFX11_OPS;
use crate::gfx12_ops::GFX12_OPS;
use crate::gfx942_ops::GFX942_OPS;

/// A generation of the instruction set, with its own opcode table and memory encodings.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum Arch {
    #[default]
    Gfx11,
    /// GFX12.0 (RDNA 4). Not GFX12.5, which encodes some instructions differently.
    Gfx12,
    /// GFX9.4 (CDNA 3: `gfx940`, `gfx941`, `gfx942`): the GFX9 encodings, with the cache
    /// bits `sc0`, `sc1` and `nt` where GFX9 has `glc` and `slc`. Wave64 only.
    Gfx942,
}

impl Arch {
    const fn ops(self) -> &'static [OpDesc] {
        match self {
            Self::Gfx11 => GFX11_OPS,
            Self::Gfx12 => GFX12_OPS,
            Self::Gfx942 => GFX942_OPS,
        }
    }

    /// Every instruction of this generation's table.
    pub fn all(self) -> impl Iterator<Item = Op> {
        (0..self.ops().len()).map(move |i| Op::at(self, i))
    }

    /// GFX9 and its CDNA descendants.
    #[inline]
    pub const fn is_gfx9(self) -> bool {
        matches!(self, Self::Gfx942)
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

/// What GFX942 calls the instructions GFX11 has under another name (and the same operands,
/// but for `ds_cmpstore_*`, whose last two GFX9 swaps). Loads, stores and atomics of memory
/// are renamed by rule, in [`gfx942_name`].
const GFX942_NAMES: &[(&str, &str)] = &[
    ("s_and_not1_b32", "s_andn2_b32"),
    ("s_and_not1_b64", "s_andn2_b64"),
    ("s_or_not1_b32", "s_orn2_b32"),
    ("s_or_not1_b64", "s_orn2_b64"),
    ("s_and_not1_saveexec_b64", "s_andn2_saveexec_b64"),
    ("s_or_not1_saveexec_b64", "s_orn2_saveexec_b64"),
    ("s_ctz_i32_b32", "s_ff1_i32_b32"),
    ("s_ctz_i32_b64", "s_ff1_i32_b64"),
    ("s_clz_i32_u32", "s_flbit_i32_b32"),
    ("s_clz_i32_u64", "s_flbit_i32_b64"),
    ("s_cls_i32", "s_flbit_i32"),
    ("s_cls_i32_i64", "s_flbit_i32_i64"),
    ("v_add_nc_u32", "v_add_u32"),
    ("v_sub_nc_u32", "v_sub_u32"),
    ("v_subrev_nc_u32", "v_subrev_u32"),
    ("v_add_nc_u16", "v_add_u16"),
    ("v_sub_nc_u16", "v_sub_u16"),
    ("v_add_nc_i16", "v_add_i16"),
    ("v_sub_nc_i16", "v_sub_i16"),
    ("v_add_nc_i32", "v_add_i32"),
    ("v_sub_nc_i32", "v_sub_i32"),
    ("v_add_co_ci_u32", "v_addc_co_u32"),
    ("v_sub_co_ci_u32", "v_subb_co_u32"),
    ("v_subrev_co_ci_u32", "v_subbrev_co_u32"),
    ("v_clz_i32_u32", "v_ffbh_u32"),
    ("v_cls_i32", "v_ffbh_i32"),
    ("v_ctz_i32_b32", "v_ffbl_b32"),
    ("v_cvt_pk_rtz_f16_f32", "v_cvt_pkrtz_f16_f32"),
    ("ds_storexchg_rtn_b32", "ds_wrxchg_rtn_b32"),
    ("ds_storexchg_rtn_b64", "ds_wrxchg_rtn_b64"),
    ("ds_cmpstore_b32", "ds_cmpst_b32"),
    ("ds_cmpstore_b64", "ds_cmpst_b64"),
    ("ds_cmpstore_rtn_b32", "ds_cmpst_rtn_b32"),
    ("ds_cmpstore_rtn_b64", "ds_cmpst_rtn_b64"),
    ("ds_cmpstore_f32", "ds_cmpst_f32"),
    ("ds_cmpstore_rtn_f32", "ds_cmpst_rtn_f32"),
];

/// The GFX942 name of a GFX11 memory instruction: `global_load_b32` is `global_load_dword`,
/// `ds_load_u8` is `ds_read_u8`, `global_atomic_max_i32` is `global_atomic_smax`.
fn gfx942_name(name: &str) -> Option<String> {
    let (space, rest) = name.split_once('_')?;
    let mut out = String::new();
    if space == "s" {
        // `s_load_b64` is `s_load_dwordx2`.
        let (head, w) = rest.rsplit_once("_b")?;
        if !matches!(head, "load" | "buffer_load" | "store" | "buffer_store") {
            return None;
        }
        out.push_str("s_");
        out.push_str(head);
        out.push('_');
        out.push_str(dwords(w)?);
        return Some(out);
    }
    if space == "ds" {
        let rest = rest.strip_prefix("load").map(|r| (true, r)).or_else(|| rest.strip_prefix("store").map(|r| (false, r)));
        let (load, r) = rest?;
        // `ds_load_2addr_stride64_b32` is `ds_read2st64_b32`.
        let r = r.replace("_2addr_stride64", "2st64").replace("_2addr", "2");
        out.push_str(if load { "ds_read" } else { "ds_write" });
        out.push_str(&r);
        return Some(out);
    }
    if !matches!(space, "global" | "flat" | "scratch") {
        return None;
    }
    out.push_str(space);
    if let Some(a) = rest.strip_prefix("atomic_") {
        let (op, ty) = a.rsplit_once('_')?;
        let wide = matches!(ty, "u64" | "b64" | "i64");
        let op = match (op, ty) {
            ("min" | "max", "i32" | "i64") => if op == "min" { "smin" } else { "smax" },
            ("min" | "max", "u32" | "u64") => if op == "min" { "umin" } else { "umax" },
            (_, "f32" | "f64") => {
                out.push_str("_atomic_");
                out.push_str(a);
                return Some(out);
            }
            _ => op,
        };
        out.push_str("_atomic_");
        out.push_str(op);
        if wide {
            out.push_str("_x2");
        }
        return Some(out);
    }
    let (kind, ty) = rest.rsplit_once('_')?;
    out.push('_');
    let d16 = kind.strip_suffix("_d16_hi").map(|k| (k, "_d16_hi")).or_else(|| kind.strip_suffix("_d16").map(|k| (k, "_d16")));
    let (kind, suffix) = d16.unwrap_or((kind, ""));
    out.push_str(kind);
    out.push('_');
    out.push_str(match ty {
        "u8" => "ubyte",
        "i8" => "sbyte",
        "u16" => "ushort",
        "i16" => "sshort",
        "b8" => "byte",
        "b16" => "short",
        _ => dwords(ty.strip_prefix('b')?)?,
    });
    out.push_str(suffix);
    Some(out)
}

/// `dword`, `dwordx2`… for a width in bits.
fn dwords(bits: &str) -> Option<&'static str> {
    Some(match bits {
        "32" => "dword",
        "64" => "dwordx2",
        "96" => "dwordx3",
        "128" => "dwordx4",
        "256" => "dwordx8",
        "512" => "dwordx16",
        _ => return None,
    })
}

/// An opcode of one generation's table: its index, with bit 15 set for GFX12 and bit 14 for
/// GFX942.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct Op(u16);

impl Op {
    const GFX12: u16 = 1 << 15;
    const GFX942: u16 = 1 << 14;
    const INDEX: u16 = Self::GFX942 - 1;

    const fn at(arch: Arch, i: usize) -> Self {
        Self(i as u16 | match arch {
            Arch::Gfx11 => 0,
            Arch::Gfx12 => Self::GFX12,
            Arch::Gfx942 => Self::GFX942,
        })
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
        if self.0 & Self::GFX12 != 0 {
            Arch::Gfx12
        } else if self.0 & Self::GFX942 != 0 {
            Arch::Gfx942
        } else {
            Arch::Gfx11
        }
    }

    /// The GFX12 instruction that does what this GFX11 one does, with the same operands.
    /// None for what works differently there (waits, barriers, cache control) or is gone.
    pub fn to_gfx12(self) -> Option<Self> {
        let name = self.name();
        let new = GFX12_NAMES.iter().find(|n| n.0 == name).map_or(name, |n| n.1);
        if matches!(name, "s_waitcnt") { None } else { Self::on(Arch::Gfx12, new) }
    }

    /// The GFX942 instruction that does what this GFX11 one does. None for what works
    /// differently there (waits, cache control, `v_cmpx_*`, which also writes VCC on GFX9) or
    /// is not there; `ds_cmpstore_*` takes its last two operands the other way around.
    pub fn to_gfx942(self) -> Option<Self> {
        let name = self.name();
        if matches!(name, "s_waitcnt" | "s_waitcnt_vscnt" | "s_waitcnt_depctr" | "s_delay_alu" | "s_clause") {
            return None;
        }
        if let Some(n) = GFX942_NAMES.iter().find(|n| n.0 == name) {
            return Self::on(Arch::Gfx942, n.1);
        }
        if let Some(n) = gfx942_name(name) {
            return Self::on(Arch::Gfx942, &n);
        }
        Self::on(Arch::Gfx942, name)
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
        &self.arch().ops()[(self.0 & Self::INDEX) as usize]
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
