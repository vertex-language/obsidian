//! Stateless 1-instruction x86-64 hardware byte encoders and exact byte-length calculators.
//!
//! Everything in this module is pure silicon bit-packing from the Intel SDM / AMD64 manuals:
//! - No heap allocations (`EncodedInst` is a 16-byte stack value: `[u8; 15]` + `len: u8`).
//! - No optimization heuristics, no jump label tables, and no object file logic.
//! - Every helper is `const fn` so instruction encodings and exact byte lengths can even be
//!   evaluated at compile time.

use crate::addr::MemoryOperand;
use crate::cond::CondCode;
use crate::regs::{Gpr, SimdReg};

/// A single encoded x86-64 machine instruction (1 to 15 bytes, stack-allocated, `#[repr(C)]`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct EncodedInst {
    pub bytes: [u8; 15],
    pub len: u8,
}

impl EncodedInst {
    pub const EMPTY: Self = Self {
        bytes: [0; 15],
        len: 0,
    };

    /// Returns the active instruction bytes (`&self.bytes[..self.len]`).
    #[inline]
    pub const fn as_slice(&self) -> &[u8] {
        // Safety: `self.len` is always `<= 15`.
        unsafe { core::slice::from_raw_parts(self.bytes.as_ptr(), self.len as usize) }
    }

    #[inline]
    pub const fn push(&mut self, byte: u8) {
        self.bytes[self.len as usize] = byte;
        self.len += 1;
    }

    #[inline]
    pub const fn push_i8(&mut self, val: i8) {
        self.push(val as u8);
    }

    #[inline]
    pub const fn push_i32_le(&mut self, val: i32) {
        let b = val.to_le_bytes();
        self.push(b[0]);
        self.push(b[1]);
        self.push(b[2]);
        self.push(b[3]);
    }

    #[inline]
    pub const fn push_i64_le(&mut self, val: i64) {
        let b = val.to_le_bytes();
        let mut i = 0;
        while i < 8 {
            self.push(b[i]);
            i += 1;
        }
    }
}

// =============================================================================
// Internal Hardware Bit-Packing Helpers (REX, VEX, ModR/M, SIB)
// =============================================================================

#[inline]
const fn modrm(mod_bits: u8, reg_low3: u8, rm_low3: u8) -> u8 {
    ((mod_bits & 0b11) << 6) | ((reg_low3 & 0b111) << 3) | (rm_low3 & 0b111)
}

#[inline]
const fn sib(scale_bits: u8, index_low3: u8, base_low3: u8) -> u8 {
    ((scale_bits & 0b11) << 6) | ((index_low3 & 0b111) << 3) | (base_low3 & 0b111)
}

/// Emits a `REX` prefix byte (`0x40 | W<<3 | R<<2 | X<<1 | B`) if any bit is set
/// or if `force_rex` is true (needed for `SPL`/`BPL`/`SIL`/`DIL`).
#[inline]
const fn emit_rex(
    out: &mut EncodedInst,
    w: bool,
    r: u8,
    x: u8,
    b: u8,
    force_rex: bool,
) {
    let bits = ((w as u8) << 3) | ((r & 1) << 2) | ((x & 1) << 1) | (b & 1);
    if bits != 0 || force_rex {
        out.push(0x40 | bits);
    }
}

/// Extracts `(rex_x, rex_b)` extension bits required by a `MemoryOperand<Gpr>`.
#[inline]
const fn mem_rex_xb(mem: &MemoryOperand<Gpr>) -> (u8, u8) {
    match *mem {
        MemoryOperand::RipRelative { .. } => (0, 0),
        MemoryOperand::BaseIndex { base, index, .. } => {
            let x = match index {
                Some((idx, _)) => idx.rex_bit(),
                None => 0,
            };
            let b = match base {
                Some(base_reg) => base_reg.rex_bit(),
                None => 0,
            };
            (x, b)
        }
    }
}

/// Appends `ModR/M` + optional `SIB` + displacement bytes for `reg_field` (`0..=7`)
/// and `mem` (`MemoryOperand<Gpr>`), following all x86-64 silicon rules.
#[inline]
const fn emit_modrm_mem(out: &mut EncodedInst, reg_low3: u8, mem: &MemoryOperand<Gpr>) {
    match *mem {
        MemoryOperand::RipRelative { disp32 } => {
            // [rip + disp32]: mod = 0b00, rm = 0b101
            out.push(modrm(0b00, reg_low3, 0b101));
            out.push_i32_le(disp32);
        }
        MemoryOperand::BaseIndex {
            base: None,
            index,
            disp,
        } => {
            // Baseless SIB ([index * scale + disp32] or [disp32]):
            // mod = 0b00, rm = 0b100 (SIB), SIB.base = 0b101 + disp32
            out.push(modrm(0b00, reg_low3, 0b100));
            match index {
                Some((idx, scale)) => out.push(sib(scale.sib_bits(), idx.low3(), 0b101)),
                None => out.push(sib(0b00, 0b100, 0b101)),
            }
            out.push_i32_le(disp.value());
        }
        MemoryOperand::BaseIndex {
            base: Some(base_reg),
            index,
            disp,
        } => {
            // Determine displacement mode (0-byte mod=00, 1-byte mod=01, or 4-byte mod=10)
            let disp_len = mem.disp_byte_len();
            let mod_bits = match disp_len {
                0 => 0b00,
                1 => 0b01,
                _ => 0b10,
            };

            if let Some((idx_reg, scale)) = index {
                // Indexed SIB addressing: rm = 0b100
                out.push(modrm(mod_bits, reg_low3, 0b100));
                out.push(sib(scale.sib_bits(), idx_reg.low3(), base_reg.low3()));
            } else if base_reg.base_requires_sib() {
                // RSP (4) or R12 (12) without index: silicon requires SIB with index = 0b100 (none)
                out.push(modrm(mod_bits, reg_low3, 0b100));
                out.push(sib(0b00, 0b100, 0b100)); // 0x24
            } else {
                // Direct ModR/M base register
                out.push(modrm(mod_bits, reg_low3, base_reg.low3()));
            }

            if disp_len == 1 {
                out.push_i8(disp.value() as i8);
            } else if disp_len == 4 {
                out.push_i32_le(disp.value());
            }
        }
    }
}

/// Emits a 2-byte (`C5`) or 3-byte (`C4`) VEX prefix.
///
/// - `map_select`: `1` = `0F`, `2` = `0F 38`, `3` = `0F 3A`
/// - `pp`: `0` = none, `1` = `66`, `2` = `F3`, `3` = `F2`
#[inline]
const fn emit_vex(
    out: &mut EncodedInst,
    rex_w: bool,
    rex_r: u8,
    rex_x: u8,
    rex_b: u8,
    vvvv_reg: u8,
    vec_256: bool,
    map_select: u8,
    pp: u8,
) {
    let r_inv = (rex_r ^ 1) & 1;
    let x_inv = (rex_x ^ 1) & 1;
    let b_inv = (rex_b ^ 1) & 1;
    let vvvv_inv = (!vvvv_reg) & 0x0F;
    let l_bit = if vec_256 { 1 } else { 0 };

    // Can use compact 2-byte VEX (`0xC5`) iff `rex_w == false`, `rex_x == 0`, `rex_b == 0`, and `map_select == 1` (`0F`)
    if !rex_w && rex_x == 0 && rex_b == 0 && map_select == 1 {
        out.push(0xC5);
        out.push((r_inv << 7) | (vvvv_inv << 3) | (l_bit << 2) | (pp & 0b11));
    } else {
        out.push(0xC4);
        out.push((r_inv << 7) | (x_inv << 6) | (b_inv << 5) | (map_select & 0b1_1111));
        out.push(((rex_w as u8) << 7) | (vvvv_inv << 3) | (l_bit << 2) | (pp & 0b11));
    }
}

mod alu;
mod fp_simd;
mod mem_branch;

pub use alu::*;
pub use fp_simd::*;
pub use mem_branch::*;
