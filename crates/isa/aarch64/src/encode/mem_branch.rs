//! AArch64 memory load/store, branch, system, atomic, barrier, and bit-manipulation encoders.

use super::*;

// ============================================================================
// 6. Loads and Stores (8-bit, 16-bit, 32-bit, 64-bit Single & Paired)
// ============================================================================

/// Encodes `LDRB Wt, [Xn|SP, #pimm]` where `imm12_unscaled` is the unsigned byte offset (`0..=4095`).
#[inline]
pub const fn ldrb_uimm(rt: GprOrXzr, base: GprOrSp, imm12_unscaled: u16) -> EncodedInst {
    let w = 0x3940_0000
        | (((imm12_unscaled & 0xFFF) as u32) << 10)
        | ((base.hw_id5() as u32) << 5)
        | (rt.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `LDURB Wt, [Xn|SP, #simm9]` (8-bit zero-extending load with signed 9-bit byte offset `-256..=255`).
#[inline]
pub const fn ldurb(rt: GprOrXzr, base: GprOrSp, simm9: i16) -> EncodedInst {
    let w = 0x3840_0000
        | (((simm9 as u32) & 0x1FF) << 12)
        | ((base.hw_id5() as u32) << 5)
        | (rt.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `LDRSB Xt, [Xn|SP, #pimm]` (8-bit load sign-extended to 64-bit `Xt`, unsigned byte offset `0..=4095`).
#[inline]
pub const fn ldrsb64_uimm(rt: GprOrXzr, base: GprOrSp, imm12_unscaled: u16) -> EncodedInst {
    let w = 0x3980_0000
        | (((imm12_unscaled & 0xFFF) as u32) << 10)
        | ((base.hw_id5() as u32) << 5)
        | (rt.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `LDURSB Xt, [Xn|SP, #simm9]` (8-bit load sign-extended to 64-bit `Xt`, signed 9-bit byte offset `-256..=255`).
#[inline]
pub const fn ldursb64(rt: GprOrXzr, base: GprOrSp, simm9: i16) -> EncodedInst {
    let w = 0x3880_0000
        | (((simm9 as u32) & 0x1FF) << 12)
        | ((base.hw_id5() as u32) << 5)
        | (rt.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `STRB Wt, [Xn|SP, #pimm]` where `imm12_unscaled` is the unsigned byte offset (`0..=4095`).
#[inline]
pub const fn strb_uimm(rt: GprOrXzr, base: GprOrSp, imm12_unscaled: u16) -> EncodedInst {
    let w = 0x3900_0000
        | (((imm12_unscaled & 0xFFF) as u32) << 10)
        | ((base.hw_id5() as u32) << 5)
        | (rt.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `STURB Wt, [Xn|SP, #simm9]` (8-bit store with signed 9-bit byte offset `-256..=255`).
#[inline]
pub const fn sturb(rt: GprOrXzr, base: GprOrSp, simm9: i16) -> EncodedInst {
    let w = 0x3800_0000
        | (((simm9 as u32) & 0x1FF) << 12)
        | ((base.hw_id5() as u32) << 5)
        | (rt.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `LDRH Wt, [Xn|SP, #pimm]` where `imm12_scaled2` is the unsigned byte offset divided by 2 (`0..=4095`).
#[inline]
pub const fn ldrh_uimm(rt: GprOrXzr, base: GprOrSp, imm12_scaled2: u16) -> EncodedInst {
    let w = 0x7940_0000
        | (((imm12_scaled2 & 0xFFF) as u32) << 10)
        | ((base.hw_id5() as u32) << 5)
        | (rt.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `LDURH Wt, [Xn|SP, #simm9]` (16-bit zero-extending load with signed 9-bit byte offset `-256..=255`).
#[inline]
pub const fn ldurh(rt: GprOrXzr, base: GprOrSp, simm9: i16) -> EncodedInst {
    let w = 0x7840_0000
        | (((simm9 as u32) & 0x1FF) << 12)
        | ((base.hw_id5() as u32) << 5)
        | (rt.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `LDRSH Xt, [Xn|SP, #pimm]` (16-bit load sign-extended to 64-bit `Xt`, unsigned offset / 2 `0..=4095`).
#[inline]
pub const fn ldrsh64_uimm(rt: GprOrXzr, base: GprOrSp, imm12_scaled2: u16) -> EncodedInst {
    let w = 0x7980_0000
        | (((imm12_scaled2 & 0xFFF) as u32) << 10)
        | ((base.hw_id5() as u32) << 5)
        | (rt.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `LDURSH Xt, [Xn|SP, #simm9]` (16-bit load sign-extended to 64-bit `Xt`, signed 9-bit byte offset `-256..=255`).
#[inline]
pub const fn ldursh64(rt: GprOrXzr, base: GprOrSp, simm9: i16) -> EncodedInst {
    let w = 0x7880_0000
        | (((simm9 as u32) & 0x1FF) << 12)
        | ((base.hw_id5() as u32) << 5)
        | (rt.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `STRH Wt, [Xn|SP, #pimm]` where `imm12_scaled2` is the unsigned byte offset divided by 2 (`0..=4095`).
#[inline]
pub const fn strh_uimm(rt: GprOrXzr, base: GprOrSp, imm12_scaled2: u16) -> EncodedInst {
    let w = 0x7900_0000
        | (((imm12_scaled2 & 0xFFF) as u32) << 10)
        | ((base.hw_id5() as u32) << 5)
        | (rt.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `STURH Wt, [Xn|SP, #simm9]` (16-bit store with signed 9-bit byte offset `-256..=255`).
#[inline]
pub const fn sturh(rt: GprOrXzr, base: GprOrSp, simm9: i16) -> EncodedInst {
    let w = 0x7800_0000
        | (((simm9 as u32) & 0x1FF) << 12)
        | ((base.hw_id5() as u32) << 5)
        | (rt.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `LDR Wt, [Xn|SP, #pimm]` where `imm12_scaled4` is the unsigned byte offset divided by 4 (`0..=4095`).
#[inline]
pub const fn ldr32_uimm(rt: GprOrXzr, base: GprOrSp, imm12_scaled4: u16) -> EncodedInst {
    let w = 0xB940_0000
        | (((imm12_scaled4 & 0xFFF) as u32) << 10)
        | ((base.hw_id5() as u32) << 5)
        | (rt.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `LDUR Wt, [Xn|SP, #simm9]` (32-bit zero-extending load with signed 9-bit byte offset `-256..=255`).
#[inline]
pub const fn ldur32(rt: GprOrXzr, base: GprOrSp, simm9: i16) -> EncodedInst {
    let w = 0xB840_0000
        | (((simm9 as u32) & 0x1FF) << 12)
        | ((base.hw_id5() as u32) << 5)
        | (rt.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `LDRSW Xt, [Xn|SP, #pimm]` (32-bit load sign-extended to 64-bit `Xt`, unsigned offset / 4 `0..=4095`).
#[inline]
pub const fn ldrsw64_uimm(rt: GprOrXzr, base: GprOrSp, imm12_scaled4: u16) -> EncodedInst {
    let w = 0xB980_0000
        | (((imm12_scaled4 & 0xFFF) as u32) << 10)
        | ((base.hw_id5() as u32) << 5)
        | (rt.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `LDURSW Xt, [Xn|SP, #simm9]` (32-bit load sign-extended to 64-bit `Xt`, signed 9-bit byte offset `-256..=255`).
#[inline]
pub const fn ldursw64(rt: GprOrXzr, base: GprOrSp, simm9: i16) -> EncodedInst {
    let w = 0xB880_0000
        | (((simm9 as u32) & 0x1FF) << 12)
        | ((base.hw_id5() as u32) << 5)
        | (rt.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `STR Wt, [Xn|SP, #pimm]` where `imm12_scaled4` is the unsigned byte offset divided by 4 (`0..=4095`).
#[inline]
pub const fn str32_uimm(rt: GprOrXzr, base: GprOrSp, imm12_scaled4: u16) -> EncodedInst {
    let w = 0xB900_0000
        | (((imm12_scaled4 & 0xFFF) as u32) << 10)
        | ((base.hw_id5() as u32) << 5)
        | (rt.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `STUR Wt, [Xn|SP, #simm9]` (32-bit store with signed 9-bit byte offset `-256..=255`).
#[inline]
pub const fn stur32(rt: GprOrXzr, base: GprOrSp, simm9: i16) -> EncodedInst {
    let w = 0xB800_0000
        | (((simm9 as u32) & 0x1FF) << 12)
        | ((base.hw_id5() as u32) << 5)
        | (rt.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `LDR Xt, [Xn|SP, #pimm]` where `imm12_scaled` is the unsigned offset divided by 8 (`0..=4095`).
#[inline]
pub const fn ldr64_uimm(rt: GprOrXzr, base: GprOrSp, imm12_scaled: u16) -> EncodedInst {
    let w = 0xF940_0000
        | (((imm12_scaled & 0xFFF) as u32) << 10)
        | ((base.hw_id5() as u32) << 5)
        | (rt.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `STR Xt, [Xn|SP, #pimm]` where `imm12_scaled` is the unsigned offset divided by 8 (`0..=4095`).
#[inline]
pub const fn str64_uimm(rt: GprOrXzr, base: GprOrSp, imm12_scaled: u16) -> EncodedInst {
    let w = 0xF900_0000
        | (((imm12_scaled & 0xFFF) as u32) << 10)
        | ((base.hw_id5() as u32) << 5)
        | (rt.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `LDUR Xt, [Xn|SP, #simm9]` (64-bit Load Register with unscaled signed 9-bit byte offset `-256..=255`).
#[inline]
pub const fn ldur64(rt: GprOrXzr, base: GprOrSp, simm9: i16) -> EncodedInst {
    let w = 0xF840_0000
        | (((simm9 as u32) & 0x1FF) << 12)
        | ((base.hw_id5() as u32) << 5)
        | (rt.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `STUR Xt, [Xn|SP, #simm9]` (64-bit Store Register with unscaled signed 9-bit byte offset `-256..=255`).
#[inline]
pub const fn stur64(rt: GprOrXzr, base: GprOrSp, simm9: i16) -> EncodedInst {
    let w = 0xF800_0000
        | (((simm9 as u32) & 0x1FF) << 12)
        | ((base.hw_id5() as u32) << 5)
        | (rt.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `LDP Xt1, Xt2, [Xn|SP, #imm]` (Signed offset, no writeback).
#[inline]
pub const fn ldp64_offset(
    rt1: GprOrXzr,
    rt2: GprOrXzr,
    base: GprOrSp,
    offset: PairOffset7,
) -> EncodedInst {
    let w = 0xA940_0000
        | (offset.hw_bits7() << 15)
        | ((rt2.hw_id5() as u32) << 10)
        | ((base.hw_id5() as u32) << 5)
        | (rt1.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `STP Xt1, Xt2, [Xn|SP, #imm]` (Signed offset, no writeback).
#[inline]
pub const fn stp64_offset(
    rt1: GprOrXzr,
    rt2: GprOrXzr,
    base: GprOrSp,
    offset: PairOffset7,
) -> EncodedInst {
    let w = 0xA900_0000
        | (offset.hw_bits7() << 15)
        | ((rt2.hw_id5() as u32) << 10)
        | ((base.hw_id5() as u32) << 5)
        | (rt1.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `STP Xt1, Xt2, [Xn|SP, #imm]!` (Pre-indexed writeback — classic function prologue push).
#[inline]
pub const fn stp64_pre(
    rt1: GprOrXzr,
    rt2: GprOrXzr,
    base: GprOrSp,
    offset: PairOffset7,
) -> EncodedInst {
    let w = 0xA980_0000
        | (offset.hw_bits7() << 15)
        | ((rt2.hw_id5() as u32) << 10)
        | ((base.hw_id5() as u32) << 5)
        | (rt1.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `STP Xt1, Xt2, [Xn|SP], #imm` (Post-indexed writeback — compact 16-byte copy/fill loop).
#[inline]
pub const fn stp64_post(
    rt1: GprOrXzr,
    rt2: GprOrXzr,
    base: GprOrSp,
    offset: PairOffset7,
) -> EncodedInst {
    let w = 0xA880_0000
        | (offset.hw_bits7() << 15)
        | ((rt2.hw_id5() as u32) << 10)
        | ((base.hw_id5() as u32) << 5)
        | (rt1.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `LDP Xt1, Xt2, [Xn|SP], #imm` (Post-indexed writeback — classic function epilogue pop).
#[inline]
pub const fn ldp64_post(
    rt1: GprOrXzr,
    rt2: GprOrXzr,
    base: GprOrSp,
    offset: PairOffset7,
) -> EncodedInst {
    let w = 0xA8C0_0000
        | (offset.hw_bits7() << 15)
        | ((rt2.hw_id5() as u32) << 10)
        | ((base.hw_id5() as u32) << 5)
        | (rt1.hw_id5() as u32);
    EncodedInst(w)
}

// ============================================================================
// 7. Control Flow & System Instructions
// ============================================================================

/// Encodes `B label` where `imm26_words` is the signed PC-relative offset in 4-byte instructions (`±128 MiB`).
#[inline]
pub const fn b_rel26(imm26_words: i32) -> EncodedInst {
    EncodedInst(0x1400_0000 | ((imm26_words as u32) & 0x03FF_FFFF))
}

/// Encodes `BL label` where `imm26_words` is the signed PC-relative offset in 4-byte instructions (`±128 MiB`).
#[inline]
pub const fn bl_rel26(imm26_words: i32) -> EncodedInst {
    EncodedInst(0x9400_0000 | ((imm26_words as u32) & 0x03FF_FFFF))
}

/// Encodes `B.cond label` where `imm19_words` is the signed PC-relative offset in 4-byte instructions (`±1 MiB`).
#[inline]
pub const fn b_cond_rel19(cond: CondCode, imm19_words: i32) -> EncodedInst {
    let w = 0x5400_0000
        | (((imm19_words as u32) & 0x7_FFFF) << 5)
        | (cond.hw_nibble() as u32);
    EncodedInst(w)
}

/// Encodes `CBZ Xt, label` (64-bit Compare and Branch if Zero, `±1 MiB`).
#[inline]
pub const fn cbz64_rel19(rt: GprOrXzr, imm19_words: i32) -> EncodedInst {
    let w = 0xB400_0000
        | (((imm19_words as u32) & 0x7_FFFF) << 5)
        | (rt.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `CBNZ Xt, label` (64-bit Compare and Branch if Non-Zero, `±1 MiB`).
#[inline]
pub const fn cbnz64_rel19(rt: GprOrXzr, imm19_words: i32) -> EncodedInst {
    let w = 0xB500_0000
        | (((imm19_words as u32) & 0x7_FFFF) << 5)
        | (rt.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `TBZ Xt, #bit, label` (Test bit `0..=63` and Branch if Zero, `±32 KiB`).
#[inline]
pub const fn tbz_rel14(rt: GprOrXzr, bit: u8, imm14_words: i16) -> EncodedInst {
    let b5 = ((bit as u32) >> 5) & 1;
    let b40 = (bit as u32) & 0x1F;
    let w = (b5 << 31)
        | 0x3600_0000
        | (b40 << 19)
        | (((imm14_words as u32) & 0x3FFF) << 5)
        | (rt.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `TBNZ Xt, #bit, label` (Test bit `0..=63` and Branch if Non-Zero, `±32 KiB`).
#[inline]
pub const fn tbnz_rel14(rt: GprOrXzr, bit: u8, imm14_words: i16) -> EncodedInst {
    let b5 = ((bit as u32) >> 5) & 1;
    let b40 = (bit as u32) & 0x1F;
    let w = (b5 << 31)
        | 0x3700_0000
        | (b40 << 19)
        | (((imm14_words as u32) & 0x3FFF) << 5)
        | (rt.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `BR Xn` (Indirect Branch to Register).
#[inline]
pub const fn br(rn: Gpr) -> EncodedInst {
    EncodedInst(0xD61F_0000 | ((rn.hw_id5() as u32) << 5))
}

/// Encodes `BLR Xn` (Indirect Branch with Link to Register).
#[inline]
pub const fn blr(rn: Gpr) -> EncodedInst {
    EncodedInst(0xD63F_0000 | ((rn.hw_id5() as u32) << 5))
}

/// Encodes `RET Xn` (Subroutine Return via Register `Xn`).
#[inline]
pub const fn ret(rn: Gpr) -> EncodedInst {
    EncodedInst(0xD65F_0000 | ((rn.hw_id5() as u32) << 5))
}

/// Encodes `RET` (Subroutine Return via default Link Register `X30`/`LR` -> `0xD65F03C0`).
#[inline]
pub const fn ret_lr() -> EncodedInst {
    ret(Gpr::X30)
}

/// Encodes `SVC #imm16` (Supervisor Call / OS syscall).
#[inline]
pub const fn svc(imm16: u16) -> EncodedInst {
    EncodedInst(0xD400_0001 | ((imm16 as u32) << 5))
}

/// Encodes `BRK #imm16` (Software Breakpoint trap).
#[inline]
pub const fn brk(imm16: u16) -> EncodedInst {
    EncodedInst(0xD420_0000 | ((imm16 as u32) << 5))
}

/// Encodes `NOP` (`0xD503201F`).
#[inline]
pub const fn nop() -> EncodedInst {
    EncodedInst(0xD503_201F)
}


// ============================================================================
// Atomics (ARMv8.0 Acquire/Release & LL/SC), Barriers, Rotates & Bit-Ops
// ============================================================================

/// Encodes `DMB ISH` (Full inner-shareable data memory barrier).
#[inline]
pub const fn dmb_ish() -> EncodedInst {
    EncodedInst(0xD503_3BBF)
}

/// Encodes `DMB ISHLD` (Inner-shareable load-only acquire memory barrier).
#[inline]
pub const fn dmb_ishld() -> EncodedInst {
    EncodedInst(0xD503_39BF)
}

/// Encodes `YIELD` (Spin-loop hint).
#[inline]
pub const fn yield_inst() -> EncodedInst {
    EncodedInst(0xD503_203F)
}

/// Encodes `CLREX` (Clear exclusive monitor).
#[inline]
pub const fn clrex() -> EncodedInst {
    EncodedInst(0xD503_3F5F)
}

/// Encodes `LDARB Wt, [Xn]` (8-bit load-acquire).
#[inline]
pub const fn ldarb(rt: GprOrXzr, rn: GprOrSp) -> EncodedInst {
    EncodedInst(0x08DF_FC00 | ((rn.hw_id5() as u32) << 5) | (rt.hw_id5() as u32))
}

/// Encodes `LDARH Wt, [Xn]` (16-bit load-acquire).
#[inline]
pub const fn ldarh(rt: GprOrXzr, rn: GprOrSp) -> EncodedInst {
    EncodedInst(0x48DF_FC00 | ((rn.hw_id5() as u32) << 5) | (rt.hw_id5() as u32))
}

/// Encodes `LDAR Wt, [Xn]` (32-bit load-acquire).
#[inline]
pub const fn ldar32(rt: GprOrXzr, rn: GprOrSp) -> EncodedInst {
    EncodedInst(0x88DF_FC00 | ((rn.hw_id5() as u32) << 5) | (rt.hw_id5() as u32))
}

/// Encodes `LDAR Xt, [Xn]` (64-bit load-acquire).
#[inline]
pub const fn ldar64(rt: GprOrXzr, rn: GprOrSp) -> EncodedInst {
    EncodedInst(0xC8DF_FC00 | ((rn.hw_id5() as u32) << 5) | (rt.hw_id5() as u32))
}

/// Encodes `STLRB Wt, [Xn]` (8-bit store-release).
#[inline]
pub const fn stlrb(rt: GprOrXzr, rn: GprOrSp) -> EncodedInst {
    EncodedInst(0x089F_FC00 | ((rn.hw_id5() as u32) << 5) | (rt.hw_id5() as u32))
}

/// Encodes `STLRH Wt, [Xn]` (16-bit store-release).
#[inline]
pub const fn stlrh(rt: GprOrXzr, rn: GprOrSp) -> EncodedInst {
    EncodedInst(0x489F_FC00 | ((rn.hw_id5() as u32) << 5) | (rt.hw_id5() as u32))
}

/// Encodes `STLR Wt, [Xn]` (32-bit store-release).
#[inline]
pub const fn stlr32(rt: GprOrXzr, rn: GprOrSp) -> EncodedInst {
    EncodedInst(0x889F_FC00 | ((rn.hw_id5() as u32) << 5) | (rt.hw_id5() as u32))
}

/// Encodes `STLR Xt, [Xn]` (64-bit store-release).
#[inline]
pub const fn stlr64(rt: GprOrXzr, rn: GprOrSp) -> EncodedInst {
    EncodedInst(0xC89F_FC00 | ((rn.hw_id5() as u32) << 5) | (rt.hw_id5() as u32))
}

/// Encodes `LDAXRB Wt, [Xn]` (8-bit load-acquire exclusive).
#[inline]
pub const fn ldaxrb(rt: GprOrXzr, rn: GprOrSp) -> EncodedInst {
    EncodedInst(0x085F_FC00 | ((rn.hw_id5() as u32) << 5) | (rt.hw_id5() as u32))
}

/// Encodes `LDAXRH Wt, [Xn]` (16-bit load-acquire exclusive).
#[inline]
pub const fn ldaxrh(rt: GprOrXzr, rn: GprOrSp) -> EncodedInst {
    EncodedInst(0x485F_FC00 | ((rn.hw_id5() as u32) << 5) | (rt.hw_id5() as u32))
}

/// Encodes `LDAXR Wt, [Xn]` (32-bit load-acquire exclusive).
#[inline]
pub const fn ldaxr32(rt: GprOrXzr, rn: GprOrSp) -> EncodedInst {
    EncodedInst(0x885F_FC00 | ((rn.hw_id5() as u32) << 5) | (rt.hw_id5() as u32))
}

/// Encodes `LDAXR Xt, [Xn]` (64-bit load-acquire exclusive).
#[inline]
pub const fn ldaxr64(rt: GprOrXzr, rn: GprOrSp) -> EncodedInst {
    EncodedInst(0xC85F_FC00 | ((rn.hw_id5() as u32) << 5) | (rt.hw_id5() as u32))
}

/// Encodes `STLXRB Ws, Wt, [Xn]` (8-bit store-release exclusive; `Ws = 0` on success).
#[inline]
pub const fn stlxrb(rs: GprOrXzr, rt: GprOrXzr, rn: GprOrSp) -> EncodedInst {
    EncodedInst(
        0x0800_FC00
            | ((rs.hw_id5() as u32) << 16)
            | ((rn.hw_id5() as u32) << 5)
            | (rt.hw_id5() as u32),
    )
}

/// Encodes `STLXRH Ws, Wt, [Xn]` (16-bit store-release exclusive; `Ws = 0` on success).
#[inline]
pub const fn stlxrh(rs: GprOrXzr, rt: GprOrXzr, rn: GprOrSp) -> EncodedInst {
    EncodedInst(
        0x4800_FC00
            | ((rs.hw_id5() as u32) << 16)
            | ((rn.hw_id5() as u32) << 5)
            | (rt.hw_id5() as u32),
    )
}

/// Encodes `STLXR Ws, Wt, [Xn]` (32-bit store-release exclusive; `Ws = 0` on success).
#[inline]
pub const fn stlxr32(rs: GprOrXzr, rt: GprOrXzr, rn: GprOrSp) -> EncodedInst {
    EncodedInst(
        0x8800_FC00
            | ((rs.hw_id5() as u32) << 16)
            | ((rn.hw_id5() as u32) << 5)
            | (rt.hw_id5() as u32),
    )
}

/// Encodes `STLXR Ws, Xt, [Xn]` (64-bit store-release exclusive; `Ws = 0` on success).
#[inline]
pub const fn stlxr64(rs: GprOrXzr, rt: GprOrXzr, rn: GprOrSp) -> EncodedInst {
    EncodedInst(
        0xC800_FC00
            | ((rs.hw_id5() as u32) << 16)
            | ((rn.hw_id5() as u32) << 5)
            | (rt.hw_id5() as u32),
    )
}

/// Encodes `LDAXP Xt1, Xt2, [Xn]` (128-bit register-pair load-acquire exclusive).
#[inline]
pub const fn ldaxp64(rt1: GprOrXzr, rt2: GprOrXzr, rn: GprOrSp) -> EncodedInst {
    EncodedInst(
        0xC87F_8000
            | ((rt2.hw_id5() as u32) << 10)
            | ((rn.hw_id5() as u32) << 5)
            | (rt1.hw_id5() as u32),
    )
}

/// Encodes `STLXP Ws, Xt1, Xt2, [Xn]` (128-bit register-pair store-release exclusive; `Ws = 0` on success).
#[inline]
pub const fn stlxp64(rs: GprOrXzr, rt1: GprOrXzr, rt2: GprOrXzr, rn: GprOrSp) -> EncodedInst {
    EncodedInst(
        0xC820_8000
            | ((rs.hw_id5() as u32) << 16)
            | ((rt2.hw_id5() as u32) << 10)
            | ((rn.hw_id5() as u32) << 5)
            | (rt1.hw_id5() as u32),
    )
}

/// Encodes `RORV Wd, Wn, Wm` (32-bit variable rotate right).
#[inline]
pub const fn rorv32(rd: GprOrXzr, rn: GprOrXzr, rm: GprOrXzr) -> EncodedInst {
    EncodedInst(
        0x1AC0_2C00
            | ((rm.hw_id5() as u32) << 16)
            | ((rn.hw_id5() as u32) << 5)
            | (rd.hw_id5() as u32),
    )
}

/// Encodes `RORV Xd, Xn, Xm` (64-bit variable rotate right).
#[inline]
pub const fn rorv64(rd: GprOrXzr, rn: GprOrXzr, rm: GprOrXzr) -> EncodedInst {
    EncodedInst(
        0x9AC0_2C00
            | ((rm.hw_id5() as u32) << 16)
            | ((rn.hw_id5() as u32) << 5)
            | (rd.hw_id5() as u32),
    )
}

/// Encodes `CLZ Wd, Wn` (32-bit count leading zeros).
#[inline]
pub const fn clz32(rd: GprOrXzr, rn: GprOrXzr) -> EncodedInst {
    EncodedInst(0x5AC0_1000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `RBIT Wd, Wn` (32-bit bit reverse).
#[inline]
pub const fn rbit32(rd: GprOrXzr, rn: GprOrXzr) -> EncodedInst {
    EncodedInst(0x5AC0_0000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `REV Wd, Wn` (32-bit byte swap).
#[inline]
pub const fn rev32(rd: GprOrXzr, rn: GprOrXzr) -> EncodedInst {
    EncodedInst(0x5AC0_0800 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `REV16 Wd, Wn` (16-bit halfword byte swap).
#[inline]
pub const fn rev16_32(rd: GprOrXzr, rn: GprOrXzr) -> EncodedInst {
    EncodedInst(0x5AC0_0400 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes NEON `CNT Vd.8B, Vn.8B` (per-byte population count across 64 bits).
#[inline]
pub const fn cnt_8b(vd: VecReg, vn: VecReg) -> EncodedInst {
    EncodedInst(0x0E20_5800 | ((vn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32))
}

/// Encodes NEON `ADDV Bd, Vn.8B` (horizontal byte sum across 8 lanes into low 8 bits of `Vd`, zeroing bits 8..127).
#[inline]
pub const fn addv_8b(vd: VecReg, vn: VecReg) -> EncodedInst {
    EncodedInst(0x0E31_B800 | ((vn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32))
}


// ============================================================================
// ARMv8.1 LSE Single-Instruction Hardware Atomics (`+lse`)
// ============================================================================

/// Encodes ARMv8.1 LSE atomic load-op-acquire-release (`LD<op>AL Rs, Rt, [Rn]`):
/// - `size`: `0=8b`, `1=16b`, `2=32b`, `3=64b`
/// - `opc`: `0=ADD`, `1=CLR`, `2=EOR`, `3=SET`, `4=SMAX`, `5=SMIN`, `6=UMAX`, `7=UMIN`, `8=SWP`
#[inline]
pub const fn lse_ldop_al(size: u8, opc: u8, rs: GprOrXzr, rt: GprOrXzr, rn: GprOrSp) -> EncodedInst {
    EncodedInst(
        (((size & 0x3) as u32) << 30)
            | 0x38E0_0000
            | (((opc & 0xF) as u32) << 12)
            | ((rs.hw_id5() as u32) << 16)
            | ((rn.hw_id5() as u32) << 5)
            | (rt.hw_id5() as u32),
    )
}

/// Encodes ARMv8.1 LSE compare-and-swap acquire-release (`CASAL Rs, Rt, [Rn]`):
/// Compares `[Rn]` against `Rs`; if equal, writes `Rt` to `[Rn]`. Always writes previous `[Rn]` into `Rs`.
/// - `size`: `0=8b`, `1=16b`, `2=32b`, `3=64b`
#[inline]
pub const fn lse_casal(size: u8, rs: GprOrXzr, rt: GprOrXzr, rn: GprOrSp) -> EncodedInst {
    EncodedInst(
        (((size & 0x3) as u32) << 30)
            | 0x08E0_FC00
            | ((rs.hw_id5() as u32) << 16)
            | ((rn.hw_id5() as u32) << 5)
            | (rt.hw_id5() as u32),
    )
}

/// Encodes ARMv8.1 LSE 128-bit compare-and-swap pair acquire-release (`CASPAL Xs, X(s+1), Xt, X(t+1), [Xn]`):
/// Compares 128-bit `[Xn]` against `X(s+1):Xs`; if equal, writes `X(t+1):Xt` to `[Xn]`.
/// Always loads previous 128-bit `[Xn]` into `X(s+1):Xs`. `rs_even` and `rt_even` must be even-numbered GPRs.
#[inline]
pub const fn lse_caspal64(rs_even: GprOrXzr, rt_even: GprOrXzr, rn: GprOrSp) -> EncodedInst {
    EncodedInst(
        0x4860_FC00
            | ((rs_even.hw_id5() as u32) << 16)
            | ((rn.hw_id5() as u32) << 5)
            | (rt_even.hw_id5() as u32),
    )
}
