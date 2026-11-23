//! Stateless 32-bit Little-Endian instruction encoders for AArch64 (`A64`).
//!
//! Every AArch64 instruction is a fixed-width 32-bit word (`u32`) stored in
//! Little-Endian byte order in instruction memory.

use crate::addr::{LogicalImm, PairOffset7, Shift};
use crate::cond::CondCode;
use crate::regs::{Gpr, GprOrSp, GprOrXzr, VecReg};

/// A 32-bit encoded AArch64 (`A64`) instruction word.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EncodedInst(pub u32);

impl EncodedInst {
    /// Returns the raw 32-bit instruction word.
    #[inline(always)]
    pub const fn word(self) -> u32 {
        self.0
    }

    /// Returns the 4-byte Little-Endian representation stored in instruction memory.
    #[inline(always)]
    pub const fn to_le_bytes(self) -> [u8; 4] {
        self.0.to_le_bytes()
    }

    /// Every `A64` instruction is strictly 4 bytes long.
    #[inline(always)]
    pub const fn len(self) -> usize {
        4
    }

    /// Always `false` (every `A64` instruction is 4 bytes).
    #[inline(always)]
    pub const fn is_empty(self) -> bool {
        false
    }
}

mod alu;
mod fp_simd;
mod mem_branch;

pub use alu::*;
pub use fp_simd::*;
pub use mem_branch::*;
