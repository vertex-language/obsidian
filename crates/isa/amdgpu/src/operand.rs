//! Operands. A register is named by its 9-bit source code (`s5` is 5, `vcc_lo` 106, `v0`
//! 256) and a dword count, so `v[2:3]` is `{ code: 258, count: 2 }`.

/// 9-bit source operand codes (GFX10+ numbering; GFX11 swaps `null` and `m0`).
pub mod code {
    pub const SGPR_MAX: u16 = 105;
    pub const VCC_LO: u16 = 106;
    pub const VCC_HI: u16 = 107;
    pub const TTMP0: u16 = 108;
    pub const TTMP15: u16 = 123;
    pub const NULL: u16 = 124;
    pub const M0: u16 = 125;
    pub const EXEC_LO: u16 = 126;
    pub const EXEC_HI: u16 = 127;
    /// Inline integer 0; 129–192 are 1–64, 193–208 are −1 to −16.
    pub const ZERO: u16 = 128;
    pub const SHARED_BASE: u16 = 235;
    pub const SHARED_LIMIT: u16 = 236;
    pub const PRIVATE_BASE: u16 = 237;
    pub const PRIVATE_LIMIT: u16 = 238;
    pub const POPS_EXITING_WAVE_ID: u16 = 239;
    /// Inline floats 0.5, −0.5, 1.0, −1.0, 2.0, −2.0, 4.0, −4.0, then 1/(2π).
    pub const HALF: u16 = 240;
    pub const INV_2PI: u16 = 248;
    pub const SCC: u16 = 253;
    pub const LDS_DIRECT: u16 = 254;
    pub const LITERAL: u16 = 255;
    pub const VGPR0: u16 = 256;
}

/// One operand of an [`Inst`](crate::Inst).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum Operand {
    /// An unused slot.
    #[default]
    None,
    /// A register or register tuple: SGPRs, VGPRs, TTMPs and the named specials.
    Reg { code: u16, count: u8 },
    /// An inline constant: integer −16..=64 or one of the inline floats.
    Const(u16),
    /// A 32-bit literal, encoded as an extra dword after the instruction.
    Lit(u32),
    /// `off`: no address register (flat `saddr`, scratch `vaddr`).
    Off,
}

/// The inline float constants by code, from 240.
pub const INLINE_F32: [f32; 8] = [0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0];

impl Operand {
    #[inline]
    pub const fn s(n: u8) -> Self {
        Self::Reg { code: n as u16, count: 1 }
    }

    /// `s[n:n+count-1]`.
    #[inline]
    pub const fn sn(n: u8, count: u8) -> Self {
        Self::Reg { code: n as u16, count }
    }

    #[inline]
    pub const fn v(n: u8) -> Self {
        Self::Reg { code: code::VGPR0 + n as u16, count: 1 }
    }

    /// `v[n:n+count-1]`.
    #[inline]
    pub const fn vn(n: u8, count: u8) -> Self {
        Self::Reg { code: code::VGPR0 + n as u16, count }
    }

    /// A named special register (`code::VCC_LO`, `code::EXEC_LO`, `code::M0`…).
    #[inline]
    pub const fn special(code: u16) -> Self {
        Self::Reg { code, count: 1 }
    }

    /// `vcc` in wave64, `vcc_lo` in wave32: the lane-mask register.
    #[inline]
    pub const fn vcc(wave64: bool) -> Self {
        Self::Reg { code: code::VCC_LO, count: if wave64 { 2 } else { 1 } }
    }

    /// `exec` in wave64, `exec_lo` in wave32.
    #[inline]
    pub const fn exec(wave64: bool) -> Self {
        Self::Reg { code: code::EXEC_LO, count: if wave64 { 2 } else { 1 } }
    }

    /// An integer: inline when −16..=64, otherwise a literal.
    pub const fn int(i: i64) -> Self {
        if i >= 0 && i <= 64 {
            Self::Const(code::ZERO + i as u16)
        } else if i < 0 && i >= -16 {
            Self::Const((192 - i) as u16)
        } else {
            Self::Lit(i as u32)
        }
    }

    /// An `f32`: inline when it is one of the inline floats, otherwise a literal.
    pub fn f32(x: f32) -> Self {
        for (i, c) in INLINE_F32.iter().enumerate() {
            if c.to_bits() == x.to_bits() {
                return Self::Const(code::HALF + i as u16);
            }
        }
        if x.to_bits() == 0 {
            return Self::Const(code::ZERO);
        }
        if x.to_bits() == 0x3e22f983 {
            return Self::Const(code::INV_2PI);
        }
        Self::Lit(x.to_bits())
    }

    /// The 9-bit source code: the register's first code, the inline constant, 255 for a
    /// literal, `null` for `off`, and 0x80 (inline 0) for an unused slot.
    #[inline]
    pub const fn src_code(self) -> u16 {
        match self {
            Self::None => code::ZERO,
            Self::Reg { code, .. } => code,
            Self::Const(c) => c,
            Self::Lit(_) => code::LITERAL,
            Self::Off => code::NULL,
        }
    }

    #[inline]
    pub const fn is_vgpr(self) -> bool {
        matches!(self, Self::Reg { code, .. } if code >= code::VGPR0)
    }

    #[inline]
    pub const fn is_none(self) -> bool {
        matches!(self, Self::None)
    }

    /// The literal value, if this is a literal.
    #[inline]
    pub const fn lit(self) -> Option<u32> {
        match self {
            Self::Lit(v) => Some(v),
            _ => None,
        }
    }
}
