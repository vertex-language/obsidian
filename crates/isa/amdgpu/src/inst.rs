//! One machine instruction: an opcode, its operands in assembly order, and modifiers.

use crate::op::{Fmt, Op};
use crate::operand::Operand;

/// The most operands any instruction prints (`v_add_co_ci_u32_e32 vdst, vcc, src0, src1, vcc`).
pub const MAX_OPS: usize = 6;

/// Modifiers. Per-source bits (`neg`, `abs`, `op_sel`…) are indexed by source number, not
/// operand position: bit 0 is `src0`.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub struct Mods {
    /// Negate (`-v1`); on VOP3P, `neg_lo`.
    pub neg: u8,
    /// Absolute value (`|v1|`).
    pub abs: u8,
    /// VOP3P `neg_hi`.
    pub neg_hi: u8,
    /// `op_sel`; on VOP3, bit 3 selects the destination half.
    pub op_sel: u8,
    /// VOP3P `op_sel_hi`; `None` is the instruction's default.
    pub op_sel_hi: Option<u8>,
    pub clamp: bool,
    /// Output modifier: 1 `mul:2`, 2 `mul:4`, 3 `div:2`.
    pub omod: u8,
    /// Memory offset (DS `offset` / `offset0`, FLAT, SMEM).
    pub offset: i32,
    /// DS `offset1`.
    pub offset1: u8,
    pub glc: bool,
    pub slc: bool,
    pub dlc: bool,
    pub gds: bool,
    /// GFX12 memory instructions: how far a write must be seen, or a read be fresh: 0 the
    /// compute unit, 1 the shader engine, 2 the device, 3 the system.
    pub scope: u8,
    /// GFX12 memory instructions: the temporal hint. On an atomic, bit 0 returns the old value.
    pub th: u8,
    /// The 16-bit immediate of SOPP and SOPK.
    pub simm: u16,
}

/// One machine instruction.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct Inst {
    pub op: Op,
    /// For VOP1, VOP2 and VOPC: use the 64-bit VOP3 form (`_e64`).
    pub e64: bool,
    /// Operands in assembly order; unused slots are [`Operand::None`].
    pub ops: [Operand; MAX_OPS],
    pub m: Mods,
}

impl Inst {
    /// An instruction with `ops` in assembly order and no modifiers. Panics on more than
    /// [`MAX_OPS`] operands.
    pub fn new(op: Op, ops: &[Operand]) -> Self {
        let mut all = [Operand::None; MAX_OPS];
        all[..ops.len()].copy_from_slice(ops);
        Self { op, e64: !op.fmt().has_e64() || !op.desc().has(crate::op::OpDesc::E32), ops: all, m: Mods::default() }
    }

    /// The same instruction in its 32-bit form (VOP1, VOP2, VOPC with an `_e32` form).
    pub fn e32(mut self) -> Self {
        self.e64 = false;
        self
    }

    /// The same instruction in its VOP3 form.
    pub fn e64(mut self) -> Self {
        self.e64 = true;
        self
    }

    /// The 32-bit form when the instruction has one and its operands fit it (a VGPR where
    /// the short form needs one, VCC as an implicit carry or mask), as `llvm-mc` chooses;
    /// otherwise `self` unchanged.
    pub fn shrink(self) -> Self {
        let has_e32 = self.op.fmt().has_e64() && self.op.desc().has(crate::op::OpDesc::E32);
        if has_e32 && crate::parse::fits_e32(&self) { self.e32() } else { self }
    }

    pub fn with(mut self, m: Mods) -> Self {
        self.m = m;
        self
    }

    /// The number of operands in use.
    pub fn num_ops(&self) -> usize {
        self.ops.iter().rposition(|o| !o.is_none()).map_or(0, |i| i + 1)
    }

    /// How many leading operands are destinations.
    pub fn num_dsts(&self) -> usize {
        let name = self.op.name();
        let gfx9 = self.op.arch().is_gfx9();
        match self.op.fmt() {
            Fmt::Vop3b => 2,
            Fmt::Vop2 if is_carry(name) || is_carry_out(name) => 2,
            // GFX9's `v_cmpx_*` write the mask to their destination too.
            Fmt::Vopc if is_cmpx(name) && !gfx9 => 0,
            Fmt::Vop1 if self.num_ops() == 0 => 0,
            Fmt::Vop1 | Fmt::Vop2 | Fmt::Vopc | Fmt::Vop3 | Fmt::Vop3p => 1,
            _ => 0,
        }
    }
}

/// VOP2 instructions that write and read a carry in VCC (`v_add_co_ci_u32`; GFX9's
/// `v_addc_co_u32`).
pub(crate) fn is_carry(name: &str) -> bool {
    matches!(name, "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" | "v_addc_co_u32" | "v_subb_co_u32" | "v_subbrev_co_u32")
}

/// GFX9 VOP2 instructions that write a carry to VCC and read none (`v_add_co_u32_e32 v1, vcc,
/// v2, v3`). GFX11's are VOP3 only.
pub(crate) fn is_carry_out(name: &str) -> bool {
    matches!(name, "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32")
}

/// `v_cmpx_*`: compare into EXEC, with no destination operand.
pub(crate) fn is_cmpx(name: &str) -> bool {
    name.starts_with("v_cmpx_")
}

/// VOP2 with a literal between the sources (`v_fmamk_f32 vdst, src0, K, vsrc1`).
pub(crate) fn is_madmk(name: &str) -> bool {
    name.starts_with("v_fmamk_") || name.starts_with("v_madmk_")
}

/// VOP2 with a literal last (`v_fmaak_f32 vdst, src0, vsrc1, K`).
pub(crate) fn is_madak(name: &str) -> bool {
    name.starts_with("v_fmaak_") || name.starts_with("v_madak_")
}

/// VOP2 that reads VCC as an implicit mask in its 32-bit form.
pub(crate) fn is_cndmask(name: &str) -> bool {
    name.starts_with("v_cndmask_")
}

/// VOP3P mixed-precision instructions, whose `op_sel_hi` defaults to 0.
pub(crate) fn is_mix(name: &str) -> bool {
    name.starts_with("v_fma_mix")
}
