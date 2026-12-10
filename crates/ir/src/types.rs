//! The 11 `.obs` Bedrock types (`ir::Type`), symbol linkage (`ir::Linkage`), and calling conventions (`ir::CallConv`).

/// The 11 built-in `.obs` Bedrock primitive types (plus `Void` for non-value instructions).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum Type {
    /// No output value (`store`, `br`, `br_if`, `ret` with 0 values).
    Void = 0,
    /// `i1`: 1-bit boolean condition (`*.cmp.*`, `.ovf_*`, `.cas`).
    I1   = 1,
    /// `i8`: 8-bit signless integer.
    I8   = 2,
    /// `i16`: 16-bit signless integer.
    I16  = 3,
    /// `i32`: 32-bit signless integer.
    I32  = 4,
    /// `i64`: 64-bit signless integer.
    I64  = 5,
    /// `i128`: 128-bit signless integer.
    I128 = 6,
    /// `f32`: IEEE-754 binary32 single-precision float.
    F32  = 7,
    /// `f64`: IEEE-754 binary64 double-precision float.
    F64  = 8,
    /// `ptr`: Target-sized memory address.
    Ptr  = 9,
    /// `v128`: 128-bit SIMD vector register.
    V128 = 10,
    /// `f16`: IEEE-754 binary16 half-precision float (GPU targets; AArch64 FP16).
    F16  = 11,
    /// `bf16`: Brain floating-point 16-bit (MSL 3.1+, macOS 14+ / GPU targets).
    Bf16 = 12,
    /// `v64`: 64-bit SIMD vector (`float2`, `uint2`, `half4`, `bfloat4`, `i16x4`, `i8x8`).
    V64  = 13,
    /// `v32`: 32-bit SIMD vector (`half2`, `bfloat2`, `i16x2`, `i8x4`).
    V32  = 14,
    /// `handle`: opaque GPU value (e.g. an 8×8 SIMD-group matrix tile).
    Handle = 15,
}

impl Type {
    /// Returns the human-readable `.obs` type name (`"i64"`, `"ptr"`, `"v128"`, etc.).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Void => "void",
            Self::I1   => "i1",
            Self::I8   => "i8",
            Self::I16  => "i16",
            Self::I32  => "i32",
            Self::I64  => "i64",
            Self::I128 => "i128",
            Self::F16  => "f16",
            Self::Bf16 => "bf16",
            Self::F32  => "f32",
            Self::F64  => "f64",
            Self::Ptr  => "ptr",
            Self::V32  => "v32",
            Self::V64  => "v64",
            Self::V128 => "v128",
            Self::Handle => "handle",
        }
    }

    #[inline]
    pub const fn is_int(self) -> bool {
        matches!(
            self,
            Self::I1 | Self::I8 | Self::I16 | Self::I32 | Self::I64 | Self::I128
        )
    }

    #[inline]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F16 | Self::Bf16 | Self::F32 | Self::F64)
    }

    #[inline]
    pub const fn is_vector(self) -> bool {
        matches!(self, Self::V32 | Self::V64 | Self::V128)
    }

    /// Returns the bit width for fixed-size types (`None` for `Void` or target-dependent `Ptr`).
    #[inline]
    pub const fn fixed_bits(self) -> Option<u16> {
        match self {
            Self::Void => None,
            Self::I1   => Some(1),
            Self::I8   => Some(8),
            Self::I16 | Self::F16 | Self::Bf16 => Some(16),
            Self::I32 | Self::F32 | Self::V32 => Some(32),
            Self::I64 | Self::F64 | Self::V64 => Some(64),
            Self::I128 | Self::V128 => Some(128),
            Self::Ptr | Self::Handle => None,
        }
    }
}

/// The `f32` an IEEE-754 binary16 bit pattern holds (exact: every `f16` is an `f32`).
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1f);
    let man = u32::from(h & 0x3ff);
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            // Subnormal: shift the mantissa up until its leading bit is the implicit one.
            let mut e: u32 = 127 - 15 + 1;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (man << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

/// `x` as an IEEE-754 binary16 bit pattern, rounded to nearest, ties to even. NaNs stay
/// (quiet) NaNs; values past `f16::MAX` become infinity.
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x7f_ffff;
    if exp == 0xff {
        let nan = if man != 0 { 0x200 | (man >> 13) as u16 } else { 0 };
        return sign | 0x7c00 | nan;
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        // Subnormal (or zero): the value is `r * 2^-24`.
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let rem = m & ((1u32 << shift) - 1);
        let mut r = m >> shift;
        if rem > half || (rem == half && r & 1 == 1) {
            r += 1;
        }
        return sign | r as u16;
    }
    let mut r = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && r & 1 == 1) {
        // A carry out of the mantissa bumps the exponent, up to infinity: still correct.
        r += 1;
    }
    sign | r as u16
}

/// The `f32` a bfloat16 bit pattern holds (exact: `bf16` is the top 16 bits of `f32`).
#[inline]
pub fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

/// `x` as a bfloat16 bit pattern, rounded to nearest, ties to even. NaNs stay quiet NaNs.
pub fn f32_to_bf16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let exp = (b >> 23) & 0xff;
    let man = b & 0x7f_ffff;
    if exp == 0xff && man != 0 {
        return ((b >> 16) | 0x0040) as u16;
    }
    let lsb = (b >> 16) & 1;
    let rounding = 0x7fffu32 + lsb;
    b.wrapping_add(rounding).wrapping_shr(16) as u16
}

/// SIMD lane interpretation for `v128`, `v64` and `v32` vectors.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum SimdLane {
    // 128-bit (`v128`)
    I8x16 = 0,
    I16x8 = 1,
    I32x4 = 2,
    I64x2 = 3,
    F32x4 = 4,
    F64x2 = 5,
    F16x8 = 6,
    Bf16x8 = 7,
    // 64-bit (`v64`)
    I8x8 = 8,
    I16x4 = 9,
    I32x2 = 10,
    F32x2 = 11,
    F16x4 = 12,
    Bf16x4 = 13,
    // 32-bit (`v32`)
    I8x4 = 14,
    I16x2 = 15,
    F16x2 = 16,
    Bf16x2 = 17,
}

impl SimdLane {
    #[inline]
    pub const fn from_raw(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::I8x16),
            1 => Some(Self::I16x8),
            2 => Some(Self::I32x4),
            3 => Some(Self::I64x2),
            4 => Some(Self::F32x4),
            5 => Some(Self::F64x2),
            6 => Some(Self::F16x8),
            7 => Some(Self::Bf16x8),
            8 => Some(Self::I8x8),
            9 => Some(Self::I16x4),
            10 => Some(Self::I32x2),
            11 => Some(Self::F32x2),
            12 => Some(Self::F16x4),
            13 => Some(Self::Bf16x4),
            14 => Some(Self::I8x4),
            15 => Some(Self::I16x2),
            16 => Some(Self::F16x2),
            17 => Some(Self::Bf16x2),
            _ => None,
        }
    }

    #[inline]
    pub const fn vec_type(self) -> Type {
        match self {
            Self::I8x16 | Self::I16x8 | Self::I32x4 | Self::I64x2 | Self::F32x4 | Self::F64x2 | Self::F16x8 | Self::Bf16x8 => Type::V128,
            Self::I8x8 | Self::I16x4 | Self::I32x2 | Self::F32x2 | Self::F16x4 | Self::Bf16x4 => Type::V64,
            Self::I8x4 | Self::I16x2 | Self::F16x2 | Self::Bf16x2 => Type::V32,
        }
    }

    #[inline]
    pub const fn elem_type(self) -> Type {
        match self {
            Self::I8x16 | Self::I8x8 | Self::I8x4 => Type::I8,
            Self::I16x8 | Self::I16x4 | Self::I16x2 => Type::I16,
            Self::I32x4 | Self::I32x2 => Type::I32,
            Self::I64x2 => Type::I64,
            Self::F32x4 | Self::F32x2 => Type::F32,
            Self::F64x2 => Type::F64,
            Self::F16x8 | Self::F16x4 | Self::F16x2 => Type::F16,
            Self::Bf16x8 | Self::Bf16x4 | Self::Bf16x2 => Type::Bf16,
        }
    }

    #[inline]
    pub const fn lane_count(self) -> u8 {
        match self {
            Self::I8x16 => 16,
            Self::I16x8 | Self::F16x8 | Self::Bf16x8 | Self::I8x8 => 8,
            Self::I32x4 | Self::F32x4 | Self::I16x4 | Self::F16x4 | Self::Bf16x4 | Self::I8x4 => 4,
            Self::I64x2 | Self::F64x2 | Self::I32x2 | Self::F32x2 | Self::I16x2 | Self::F16x2 | Self::Bf16x2 => 2,
        }
    }

    /// Parses a lane spelling (`i8x16`, …, `bf16x2`).
    pub fn from_name(s: &str) -> Option<Self> {
        (0..18).filter_map(Self::from_raw).find(|l| l.as_str() == s)
    }

    #[inline]
    pub const fn is_float(self) -> bool {
        matches!(
            self,
            Self::F32x4 | Self::F64x2 | Self::F16x8 | Self::Bf16x8 | Self::F32x2 | Self::F16x4 | Self::Bf16x4 | Self::F16x2 | Self::Bf16x2
        )
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::I8x16 => "i8x16",
            Self::I16x8 => "i16x8",
            Self::I32x4 => "i32x4",
            Self::I64x2 => "i64x2",
            Self::F32x4 => "f32x4",
            Self::F64x2 => "f64x2",
            Self::F16x8 => "f16x8",
            Self::Bf16x8 => "bf16x8",
            Self::I8x8 => "i8x8",
            Self::I16x4 => "i16x4",
            Self::I32x2 => "i32x2",
            Self::F32x2 => "f32x2",
            Self::F16x4 => "f16x4",
            Self::Bf16x4 => "bf16x4",
            Self::I8x4 => "i8x4",
            Self::I16x2 => "i16x2",
            Self::F16x2 => "f16x2",
            Self::Bf16x2 => "bf16x2",
        }
    }
}

/// Symbol linkage in `.obs` (`local`, `export`, `extern`, or `weak`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum Linkage {
    /// `local`: Internal to this module; eligible for inlining and dead-stripping.
    Local  = 0,
    /// `export`: Publicly visible symbol in the object file / binary.
    Export = 1,
    /// `extern`: Imported from another object file or shared library.
    Extern = 2,
    /// `weak`: Publicly visible weak/linkonce symbol (`N_WEAK_DEF` / `STB_WEAK`).
    Weak   = 3,
}

/// Symbol dynamic visibility (`default`, `hidden`, `protected`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum Visibility {
    /// `default`: Publicly visible and preemptible across shared library boundaries (`STV_DEFAULT`).
    #[default]
    Default   = 0,
    /// `hidden`: Visible across object files inside the same link unit, but hidden from `.dynsym` / `.edata` / dylib exports (`STV_HIDDEN` / `N_PEXT`).
    Hidden    = 1,
    /// `protected`: Visible in `.dynsym`, but intra-module references bind directly to the local definition (`STV_PROTECTED`).
    Protected = 2,
}

impl Visibility {
    pub const fn as_obs_str(self) -> Option<&'static str> {
        match self {
            Self::Default   => None,
            Self::Hidden    => Some("hidden"),
            Self::Protected => Some("protected"),
        }
    }
}

impl Linkage {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Local  => "local",
            Self::Export => "export",
            Self::Extern => "extern",
            Self::Weak   => "weak",
        }
    }
}

/// Calling convention for functions and call instructions.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum CallConv {
    /// Default Obsidian fast register convention.
    #[default]
    Fast     = 0,
    /// Platform C ABI (`SysV64`, `AAPCS64`, `Win64`, etc.).
    C        = 1,
    /// Cold path (callee preserves most registers to keep hot caller register pressure low).
    Cold     = 2,
    /// Preserve-all (used for runtime hooks / profiling).
    Preserve = 3,
}

impl CallConv {
    pub const fn as_obs_str(self) -> Option<&'static str> {
        match self {
            Self::Fast     => None,
            Self::C        => Some("cc(c)"),
            Self::Cold     => Some("cc(cold)"),
            Self::Preserve => Some("cc(preserve)"),
        }
    }
}
