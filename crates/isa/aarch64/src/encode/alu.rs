//! AArch64 integer ALU, logical, shift, multiply/divide, bitfield, and conditional-select encoders.

use super::*;

// ============================================================================
// 1. Move Wide Immediate & PC-Relative Addressing
// ============================================================================

/// Encodes `MOVZ Xd, #imm16, LSL #(hw * 16)` (Move 16-bit immediate to 64-bit register, zeroing other bits).
/// `hw` must be `0..=3` (corresponding to `LSL #0`, `#16`, `#32`, `#48`).
#[inline]
pub const fn movz64(rd: GprOrXzr, imm16: u16, hw: u8) -> EncodedInst {
    let w = 0xD280_0000
        | (((hw & 0x3) as u32) << 21)
        | ((imm16 as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `MOVN Xd, #imm16, LSL #(hw * 16)` (Move inverted 16-bit immediate to 64-bit register).
#[inline]
pub const fn movn64(rd: GprOrXzr, imm16: u16, hw: u8) -> EncodedInst {
    let w = 0x9280_0000
        | (((hw & 0x3) as u32) << 21)
        | ((imm16 as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `MOVK Xd, #imm16, LSL #(hw * 16)` (Move 16-bit immediate to 64-bit register, keeping other bits).
#[inline]
pub const fn movk64(rd: GprOrXzr, imm16: u16, hw: u8) -> EncodedInst {
    let w = 0xF280_0000
        | (((hw & 0x3) as u32) << 21)
        | ((imm16 as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `ADR Xd, #imm21` (Form PC-relative byte address within `±1 MiB`).
#[inline]
pub const fn adr(rd: GprOrXzr, imm21_bytes: i32) -> EncodedInst {
    let u = (imm21_bytes as u32) & 0x1F_FFFF;
    let immlo = u & 0x3;
    let immhi = (u >> 2) & 0x7_FFFF;
    EncodedInst((immlo << 29) | 0x1000_0000 | (immhi << 5) | (rd.hw_id5() as u32))
}

/// Encodes `ADRP Xd, #imm21_pages` (Form PC-relative 4 KiB page address within `±4 GiB`).
#[inline]
pub const fn adrp(rd: GprOrXzr, imm21_pages: i32) -> EncodedInst {
    let u = (imm21_pages as u32) & 0x1F_FFFF;
    let immlo = u & 0x3;
    let immhi = (u >> 2) & 0x7_FFFF;
    EncodedInst(0x8000_0000 | (immlo << 29) | 0x1000_0000 | (immhi << 5) | (rd.hw_id5() as u32))
}

// ============================================================================
// 2. Add/Subtract (Immediate, 64-bit) — Register 31 is SP (or XZR for S-variant Rd)
// ============================================================================

/// Encodes `ADD Xd|SP, Xn|SP, #imm12 {, LSL #12}` (64-bit Add Immediate, no flags).
#[inline]
pub const fn add64_imm(rd: GprOrSp, rn: GprOrSp, imm12: u16, shift12: bool) -> EncodedInst {
    let sh = (shift12 as u32) << 22;
    let w = 0x9100_0000
        | sh
        | (((imm12 & 0xFFF) as u32) << 10)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `ADDS Xd|XZR, Xn|SP, #imm12 {, LSL #12}` (64-bit Add Immediate, setting `NZCV`).
#[inline]
pub const fn adds64_imm(rd: GprOrXzr, rn: GprOrSp, imm12: u16, shift12: bool) -> EncodedInst {
    let sh = (shift12 as u32) << 22;
    let w = 0xB100_0000
        | sh
        | (((imm12 & 0xFFF) as u32) << 10)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `SUB Xd|SP, Xn|SP, #imm12 {, LSL #12}` (64-bit Subtract Immediate, no flags).
#[inline]
pub const fn sub64_imm(rd: GprOrSp, rn: GprOrSp, imm12: u16, shift12: bool) -> EncodedInst {
    let sh = (shift12 as u32) << 22;
    let w = 0xD100_0000
        | sh
        | (((imm12 & 0xFFF) as u32) << 10)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `SUBS Xd|XZR, Xn|SP, #imm12 {, LSL #12}` (64-bit Subtract Immediate, setting `NZCV`).
#[inline]
pub const fn subs64_imm(rd: GprOrXzr, rn: GprOrSp, imm12: u16, shift12: bool) -> EncodedInst {
    let sh = (shift12 as u32) << 22;
    let w = 0xF100_0000
        | sh
        | (((imm12 & 0xFFF) as u32) << 10)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `CMP Xn|SP, #imm12 {, LSL #12}` (Hardware alias for `SUBS XZR, Xn|SP, #imm12`).
#[inline]
pub const fn cmp64_imm(rn: GprOrSp, imm12: u16, shift12: bool) -> EncodedInst {
    subs64_imm(GprOrXzr::Xzr, rn, imm12, shift12)
}

// ============================================================================
// 3. Add/Subtract & Logical (Shifted Register, 64-bit) — Register 31 is XZR
// ============================================================================

/// Encodes `ADD Xd, Xn, Xm {, shift #amount}` (64-bit Add Shifted Register, no flags).
#[inline]
pub const fn add64_shifted(
    rd: GprOrXzr,
    rn: GprOrXzr,
    rm: GprOrXzr,
    shift: Shift,
) -> EncodedInst {
    let w = 0x8B00_0000
        | ((shift.kind as u32) << 22)
        | ((rm.hw_id5() as u32) << 16)
        | (((shift.amount & 0x3F) as u32) << 10)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `ADDS Xd, Xn, Xm {, shift #amount}` (64-bit Add Shifted Register, setting `NZCV`).
#[inline]
pub const fn adds64_shifted(
    rd: GprOrXzr,
    rn: GprOrXzr,
    rm: GprOrXzr,
    shift: Shift,
) -> EncodedInst {
    let w = 0xAB00_0000
        | ((shift.kind as u32) << 22)
        | ((rm.hw_id5() as u32) << 16)
        | (((shift.amount & 0x3F) as u32) << 10)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `SUB Xd, Xn, Xm {, shift #amount}` (64-bit Subtract Shifted Register, no flags).
#[inline]
pub const fn sub64_shifted(
    rd: GprOrXzr,
    rn: GprOrXzr,
    rm: GprOrXzr,
    shift: Shift,
) -> EncodedInst {
    let w = 0xCB00_0000
        | ((shift.kind as u32) << 22)
        | ((rm.hw_id5() as u32) << 16)
        | (((shift.amount & 0x3F) as u32) << 10)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `SUBS Xd, Xn, Xm {, shift #amount}` (64-bit Subtract Shifted Register, setting `NZCV`).
#[inline]
pub const fn subs64_shifted(
    rd: GprOrXzr,
    rn: GprOrXzr,
    rm: GprOrXzr,
    shift: Shift,
) -> EncodedInst {
    let w = 0xEB00_0000
        | ((shift.kind as u32) << 22)
        | ((rm.hw_id5() as u32) << 16)
        | (((shift.amount & 0x3F) as u32) << 10)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `CMP Xn, Xm {, shift #amount}` (Hardware alias for `SUBS XZR, Xn, Xm {, shift}`).
#[inline]
pub const fn cmp64_shifted(rn: GprOrXzr, rm: GprOrXzr, shift: Shift) -> EncodedInst {
    subs64_shifted(GprOrXzr::Xzr, rn, rm, shift)
}

/// Encodes `AND Xd, Xn, Xm {, shift #amount}` (64-bit Bitwise AND Shifted Register).
#[inline]
pub const fn and64_shifted(
    rd: GprOrXzr,
    rn: GprOrXzr,
    rm: GprOrXzr,
    shift: Shift,
) -> EncodedInst {
    let w = 0x8A00_0000
        | ((shift.kind as u32) << 22)
        | ((rm.hw_id5() as u32) << 16)
        | (((shift.amount & 0x3F) as u32) << 10)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `ORR Xd, Xn, Xm {, shift #amount}` (64-bit Bitwise OR Shifted Register).
#[inline]
pub const fn orr64_shifted(
    rd: GprOrXzr,
    rn: GprOrXzr,
    rm: GprOrXzr,
    shift: Shift,
) -> EncodedInst {
    let w = 0xAA00_0000
        | ((shift.kind as u32) << 22)
        | ((rm.hw_id5() as u32) << 16)
        | (((shift.amount & 0x3F) as u32) << 10)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `EOR Xd, Xn, Xm {, shift #amount}` (64-bit Bitwise XOR Shifted Register).
#[inline]
pub const fn eor64_shifted(
    rd: GprOrXzr,
    rn: GprOrXzr,
    rm: GprOrXzr,
    shift: Shift,
) -> EncodedInst {
    let w = 0xCA00_0000
        | ((shift.kind as u32) << 22)
        | ((rm.hw_id5() as u32) << 16)
        | (((shift.amount & 0x3F) as u32) << 10)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `MOV Xd, Xm` for general-purpose registers (Hardware alias for `ORR Xd, XZR, Xm`).
#[inline]
pub const fn mov64_rr(rd: Gpr, rm: Gpr) -> EncodedInst {
    orr64_shifted(GprOrXzr::Gpr(rd), GprOrXzr::Xzr, GprOrXzr::Gpr(rm), Shift::NONE)
}

/// Encodes `ADDS Wd, Wn, Wm {, shift #amount}` (32-bit Add Shifted Register, setting 32-bit `NZCV`).
#[inline]
pub const fn adds32_shifted(
    rd: GprOrXzr,
    rn: GprOrXzr,
    rm: GprOrXzr,
    shift: Shift,
) -> EncodedInst {
    let w = 0x2B00_0000
        | ((shift.kind as u32) << 22)
        | ((rm.hw_id5() as u32) << 16)
        | (((shift.amount & 0x1F) as u32) << 10)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `SUBS Wd, Wn, Wm {, shift #amount}` (32-bit Subtract Shifted Register, setting 32-bit `NZCV`).
#[inline]
pub const fn subs32_shifted(
    rd: GprOrXzr,
    rn: GprOrXzr,
    rm: GprOrXzr,
    shift: Shift,
) -> EncodedInst {
    let w = 0x6B00_0000
        | ((shift.kind as u32) << 22)
        | ((rm.hw_id5() as u32) << 16)
        | (((shift.amount & 0x1F) as u32) << 10)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `ORR Wd, Wn, Wm {, shift #amount}` (32-bit Bitwise OR Shifted Register; zero-extends to 64-bit `Xd`).
#[inline]
pub const fn orr32_shifted(
    rd: GprOrXzr,
    rn: GprOrXzr,
    rm: GprOrXzr,
    shift: Shift,
) -> EncodedInst {
    let w = 0x2A00_0000
        | ((shift.kind as u32) << 22)
        | ((rm.hw_id5() as u32) << 16)
        | (((shift.amount & 0x1F) as u32) << 10)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `MOV Wd, Wm` (Hardware alias for `ORR Wd, WZR, Wm`; zero-extends 32-bit `Wm` to 64-bit `Xd`).
#[inline]
pub const fn mov32_rr(rd: Gpr, rm: Gpr) -> EncodedInst {
    orr32_shifted(GprOrXzr::Gpr(rd), GprOrXzr::Xzr, GprOrXzr::Gpr(rm), Shift::NONE)
}

/// Encodes `ORN Xd, Xn, Xm {, shift #amount}` (`Xd = Xn | ~shift(Xm)`).
#[inline]
pub const fn orn64_shifted(
    rd: GprOrXzr,
    rn: GprOrXzr,
    rm: GprOrXzr,
    shift: Shift,
) -> EncodedInst {
    let w = 0xAA20_0000
        | ((shift.kind as u32) << 22)
        | ((rm.hw_id5() as u32) << 16)
        | (((shift.amount & 0x3F) as u32) << 10)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `MVN Xd, Xm` (`Xd = ~Xm`, hardware alias for `ORN Xd, XZR, Xm`).
#[inline]
pub const fn mvn64(rd: GprOrXzr, rm: GprOrXzr) -> EncodedInst {
    orn64_shifted(rd, GprOrXzr::Xzr, rm, Shift::NONE)
}

// ============================================================================
// 4. Logical Immediate (64-bit, 13-bit N:immr:imms Bitmask)
// ============================================================================

/// Encodes `AND Xd|SP, Xn, #bitmask` using a pre-validated 13-bit [`LogicalImm`].
#[inline]
pub const fn and64_imm(rd: GprOrSp, rn: GprOrXzr, imm: LogicalImm) -> EncodedInst {
    let w = 0x9200_0000
        | (imm.hw_bits13() << 10)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `ORR Xd|SP, Xn, #bitmask` using a pre-validated 13-bit [`LogicalImm`].
#[inline]
pub const fn orr64_imm(rd: GprOrSp, rn: GprOrXzr, imm: LogicalImm) -> EncodedInst {
    let w = 0xB200_0000
        | (imm.hw_bits13() << 10)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `EOR Xd|SP, Xn, #bitmask` using a pre-validated 13-bit [`LogicalImm`].
#[inline]
pub const fn eor64_imm(rd: GprOrSp, rn: GprOrXzr, imm: LogicalImm) -> EncodedInst {
    let w = 0xD200_0000
        | (imm.hw_bits13() << 10)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `ANDS Xd|XZR, Xn, #bitmask` (sets `NZCV`; `Rd = XZR` is `TST Xn, #bitmask`).
#[inline]
pub const fn ands64_imm(rd: GprOrXzr, rn: GprOrXzr, imm: LogicalImm) -> EncodedInst {
    let w = 0xF200_0000
        | (imm.hw_bits13() << 10)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

// ============================================================================
// 5. Multiply / Divide, Bitfield, Bit Manipulation & Conditional Select
// ============================================================================

/// Encodes `MADD Xd, Xn, Xm, Xa` (`Xd = Xa + Xn * Xm`).
#[inline]
pub const fn madd64(rd: GprOrXzr, rn: GprOrXzr, rm: GprOrXzr, ra: GprOrXzr) -> EncodedInst {
    let w = 0x9B00_0000
        | ((rm.hw_id5() as u32) << 16)
        | ((ra.hw_id5() as u32) << 10)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `MSUB Xd, Xn, Xm, Xa` (`Xd = Xa - Xn * Xm`).
#[inline]
pub const fn msub64(rd: GprOrXzr, rn: GprOrXzr, rm: GprOrXzr, ra: GprOrXzr) -> EncodedInst {
    let w = 0x9B00_8000
        | ((rm.hw_id5() as u32) << 16)
        | ((ra.hw_id5() as u32) << 10)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `MUL Xd, Xn, Xm` (Hardware alias for `MADD Xd, Xn, Xm, XZR`).
#[inline]
pub const fn mul64(rd: GprOrXzr, rn: GprOrXzr, rm: GprOrXzr) -> EncodedInst {
    madd64(rd, rn, rm, GprOrXzr::Xzr)
}

/// Encodes `MADD Wd, Wn, Wm, Wa` (`Wd = Wa + Wn * Wm`).
#[inline]
pub const fn madd32(rd: GprOrXzr, rn: GprOrXzr, rm: GprOrXzr, ra: GprOrXzr) -> EncodedInst {
    let w = 0x1B00_0000
        | ((rm.hw_id5() as u32) << 16)
        | ((ra.hw_id5() as u32) << 10)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `MSUB Wd, Wn, Wm, Wa` (`Wd = Wa - Wn * Wm`).
#[inline]
pub const fn msub32(rd: GprOrXzr, rn: GprOrXzr, rm: GprOrXzr, ra: GprOrXzr) -> EncodedInst {
    let w = 0x1B00_8000
        | ((rm.hw_id5() as u32) << 16)
        | ((ra.hw_id5() as u32) << 10)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `MUL Wd, Wn, Wm` (Hardware alias for `MADD Wd, Wn, Wm, WZR`).
#[inline]
pub const fn mul32(rd: GprOrXzr, rn: GprOrXzr, rm: GprOrXzr) -> EncodedInst {
    madd32(rd, rn, rm, GprOrXzr::Xzr)
}

/// Encodes `SMULL Xd, Wn, Wm` (`Xd = SignExtend(Wn) * SignExtend(Wm)`, hardware alias for `SMADDL Xd, Wn, Wm, XZR`).
#[inline]
pub const fn smull(rd: GprOrXzr, rn: GprOrXzr, rm: GprOrXzr) -> EncodedInst {
    let w = 0x9B20_7C00
        | ((rm.hw_id5() as u32) << 16)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `UMULL Xd, Wn, Wm` (`Xd = ZeroExtend(Wn) * ZeroExtend(Wm)`, hardware alias for `UMADDL Xd, Wn, Wm, XZR`).
#[inline]
pub const fn umull(rd: GprOrXzr, rn: GprOrXzr, rm: GprOrXzr) -> EncodedInst {
    let w = 0x9BA0_7C00
        | ((rm.hw_id5() as u32) << 16)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `SMULH Xd, Xn, Xm` (Upper 64 bits of 128-bit signed product `Xn *s Xm`).
#[inline]
pub const fn smulh64(rd: GprOrXzr, rn: GprOrXzr, rm: GprOrXzr) -> EncodedInst {
    let w = 0x9B40_7C00
        | ((rm.hw_id5() as u32) << 16)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `UMULH Xd, Xn, Xm` (Upper 64 bits of 128-bit unsigned product `Xn *u Xm`).
#[inline]
pub const fn umulh64(rd: GprOrXzr, rn: GprOrXzr, rm: GprOrXzr) -> EncodedInst {
    let w = 0x9BC0_7C00
        | ((rm.hw_id5() as u32) << 16)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `UDIV Xd, Xn, Xm` (64-bit Unsigned Divide; division by zero returns 0 in hardware).
#[inline]
pub const fn udiv64(rd: GprOrXzr, rn: GprOrXzr, rm: GprOrXzr) -> EncodedInst {
    let w = 0x9AC0_0800
        | ((rm.hw_id5() as u32) << 16)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `SDIV Xd, Xn, Xm` (64-bit Signed Divide; division by zero returns 0 in hardware).
#[inline]
pub const fn sdiv64(rd: GprOrXzr, rn: GprOrXzr, rm: GprOrXzr) -> EncodedInst {
    let w = 0x9AC0_0C00
        | ((rm.hw_id5() as u32) << 16)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `UDIV Wd, Wn, Wm` (32-bit Unsigned Divide; division by zero returns 0 in hardware).
#[inline]
pub const fn udiv32(rd: GprOrXzr, rn: GprOrXzr, rm: GprOrXzr) -> EncodedInst {
    let w = 0x1AC0_0800
        | ((rm.hw_id5() as u32) << 16)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `SDIV Wd, Wn, Wm` (32-bit Signed Divide; division by zero returns 0 in hardware).
#[inline]
pub const fn sdiv32(rd: GprOrXzr, rn: GprOrXzr, rm: GprOrXzr) -> EncodedInst {
    let w = 0x1AC0_0C00
        | ((rm.hw_id5() as u32) << 16)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `UBFM Xd, Xn, #immr, #imms` (64-bit Unsigned Bitfield Move; backing opcode for `LSL`/`LSR`/`UBFX`).
#[inline]
pub const fn ubfm64(rd: GprOrXzr, rn: GprOrXzr, immr: u8, imms: u8) -> EncodedInst {
    let w = 0xD340_0000
        | (((immr & 0x3F) as u32) << 16)
        | (((imms & 0x3F) as u32) << 10)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `UBFM Wd, Wn, #immr, #imms` (32-bit Unsigned Bitfield Move; backing opcode for 32-bit `LSL`/`LSR`/`UXTB`/`UXTH`).
#[inline]
pub const fn ubfm32(rd: GprOrXzr, rn: GprOrXzr, immr: u8, imms: u8) -> EncodedInst {
    let w = 0x5300_0000
        | (((immr & 0x1F) as u32) << 16)
        | (((imms & 0x1F) as u32) << 10)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `SBFM Xd, Xn, #immr, #imms` (64-bit Signed Bitfield Move; backing opcode for `ASR`/`SXTB`/`SXTH`/`SXTW`).
#[inline]
pub const fn sbfm64(rd: GprOrXzr, rn: GprOrXzr, immr: u8, imms: u8) -> EncodedInst {
    let w = 0x9340_0000
        | (((immr & 0x3F) as u32) << 16)
        | (((imms & 0x3F) as u32) << 10)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `SBFM Wd, Wn, #immr, #imms` (32-bit Signed Bitfield Move; backing opcode for 32-bit `ASR`).
#[inline]
pub const fn sbfm32(rd: GprOrXzr, rn: GprOrXzr, immr: u8, imms: u8) -> EncodedInst {
    let w = 0x1300_0000
        | (((immr & 0x1F) as u32) << 16)
        | (((imms & 0x1F) as u32) << 10)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `LSL Xd, Xn, #shift` (Hardware alias for `UBFM Xd, Xn, #(-shift MOD 64), #(63 - shift)`).
#[inline]
pub const fn lsl64_imm(rd: GprOrXzr, rn: GprOrXzr, shift: u8) -> EncodedInst {
    let s = shift & 0x3F;
    ubfm64(rd, rn, (64 - s) & 0x3F, 63 - s)
}

/// Encodes `LSL Wd, Wn, #shift` (Hardware alias for `UBFM Wd, Wn, #(-shift MOD 32), #(31 - shift)`).
#[inline]
pub const fn lsl32_imm(rd: GprOrXzr, rn: GprOrXzr, shift: u8) -> EncodedInst {
    let s = shift & 0x1F;
    ubfm32(rd, rn, (32 - s) & 0x1F, 31 - s)
}

/// Encodes `LSR Xd, Xn, #shift` (Hardware alias for `UBFM Xd, Xn, #shift, #63`).
#[inline]
pub const fn lsr64_imm(rd: GprOrXzr, rn: GprOrXzr, shift: u8) -> EncodedInst {
    ubfm64(rd, rn, shift & 0x3F, 63)
}

/// Encodes `LSR Wd, Wn, #shift` (Hardware alias for `UBFM Wd, Wn, #shift, #31`).
#[inline]
pub const fn lsr32_imm(rd: GprOrXzr, rn: GprOrXzr, shift: u8) -> EncodedInst {
    ubfm32(rd, rn, shift & 0x1F, 31)
}

/// Encodes `ASR Xd, Xn, #shift` (Hardware alias for `SBFM Xd, Xn, #shift, #63`).
#[inline]
pub const fn asr64_imm(rd: GprOrXzr, rn: GprOrXzr, shift: u8) -> EncodedInst {
    sbfm64(rd, rn, shift & 0x3F, 63)
}

/// Encodes `ASR Wd, Wn, #shift` (Hardware alias for `SBFM Wd, Wn, #shift, #31`).
#[inline]
pub const fn asr32_imm(rd: GprOrXzr, rn: GprOrXzr, shift: u8) -> EncodedInst {
    sbfm32(rd, rn, shift & 0x1F, 31)
}

/// Encodes `UXTB Wd, Wn` (Zero-extend low 8 bits to 64-bit `Xd`, alias for `UBFM Wd, Wn, #0, #7`).
#[inline]
pub const fn uxtb(rd: GprOrXzr, rn: GprOrXzr) -> EncodedInst {
    ubfm32(rd, rn, 0, 7)
}

/// Encodes `UXTH Wd, Wn` (Zero-extend low 16 bits to 64-bit `Xd`, alias for `UBFM Wd, Wn, #0, #15`).
#[inline]
pub const fn uxth(rd: GprOrXzr, rn: GprOrXzr) -> EncodedInst {
    ubfm32(rd, rn, 0, 15)
}

/// Encodes `SXTB Xd, Wn` (Sign-extend low 8 bits to 64-bit `Xd`, alias for `SBFM Xd, Xn, #0, #7`).
#[inline]
pub const fn sxtb64(rd: GprOrXzr, rn: GprOrXzr) -> EncodedInst {
    sbfm64(rd, rn, 0, 7)
}

/// Encodes `SXTH Xd, Wn` (Sign-extend low 16 bits to 64-bit `Xd`, alias for `SBFM Xd, Xn, #0, #15`).
#[inline]
pub const fn sxth64(rd: GprOrXzr, rn: GprOrXzr) -> EncodedInst {
    sbfm64(rd, rn, 0, 15)
}

/// Encodes `SXTW Xd, Wn` (Sign-extend low 32 bits to 64-bit `Xd`, alias for `SBFM Xd, Xn, #0, #31`).
#[inline]
pub const fn sxtw64(rd: GprOrXzr, rn: GprOrXzr) -> EncodedInst {
    sbfm64(rd, rn, 0, 31)
}

/// Encodes `LSLV Xd, Xn, Xm` (`LSL Xd, Xn, Xm`, 64-bit variable logical shift left).
#[inline]
pub const fn lslv64(rd: GprOrXzr, rn: GprOrXzr, rm: GprOrXzr) -> EncodedInst {
    let w = 0x9AC0_2000
        | ((rm.hw_id5() as u32) << 16)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `LSRV Xd, Xn, Xm` (`LSR Xd, Xn, Xm`, 64-bit variable logical shift right).
#[inline]
pub const fn lsrv64(rd: GprOrXzr, rn: GprOrXzr, rm: GprOrXzr) -> EncodedInst {
    let w = 0x9AC0_2400
        | ((rm.hw_id5() as u32) << 16)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `ASRV Xd, Xn, Xm` (`ASR Xd, Xn, Xm`, 64-bit variable arithmetic shift right).
#[inline]
pub const fn asrv64(rd: GprOrXzr, rn: GprOrXzr, rm: GprOrXzr) -> EncodedInst {
    let w = 0x9AC0_2800
        | ((rm.hw_id5() as u32) << 16)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `LSLV Wd, Wn, Wm` (`LSL Wd, Wn, Wm`, 32-bit variable logical shift left).
#[inline]
pub const fn lslv32(rd: GprOrXzr, rn: GprOrXzr, rm: GprOrXzr) -> EncodedInst {
    let w = 0x1AC0_2000
        | ((rm.hw_id5() as u32) << 16)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `LSRV Wd, Wn, Wm` (`LSR Wd, Wn, Wm`, 32-bit variable logical shift right).
#[inline]
pub const fn lsrv32(rd: GprOrXzr, rn: GprOrXzr, rm: GprOrXzr) -> EncodedInst {
    let w = 0x1AC0_2400
        | ((rm.hw_id5() as u32) << 16)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `ASRV Wd, Wn, Wm` (`ASR Wd, Wn, Wm`, 32-bit variable arithmetic shift right).
#[inline]
pub const fn asrv32(rd: GprOrXzr, rn: GprOrXzr, rm: GprOrXzr) -> EncodedInst {
    let w = 0x1AC0_2800
        | ((rm.hw_id5() as u32) << 16)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `RBIT Xd, Xn` (Reverse all 64 bits).
#[inline]
pub const fn rbit64(rd: GprOrXzr, rn: GprOrXzr) -> EncodedInst {
    EncodedInst(0xDAC0_0000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `REV Xd, Xn` (Reverse bytes in 64-bit register — `bswap64`).
#[inline]
pub const fn rev64(rd: GprOrXzr, rn: GprOrXzr) -> EncodedInst {
    EncodedInst(0xDAC0_0C00 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `CLZ Xd, Xn` (Count Leading Zeros in 64-bit register).
#[inline]
pub const fn clz64(rd: GprOrXzr, rn: GprOrXzr) -> EncodedInst {
    EncodedInst(0xDAC0_1000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `CSEL Xd, Xn, Xm, cond` (`Xd = cond ? Xn : Xm`).
#[inline]
pub const fn csel64(rd: GprOrXzr, rn: GprOrXzr, rm: GprOrXzr, cond: CondCode) -> EncodedInst {
    let w = 0x9A80_0000
        | ((rm.hw_id5() as u32) << 16)
        | ((cond.hw_nibble() as u32) << 12)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `CSINC Xd, Xn, Xm, cond` (`Xd = cond ? Xn : (Xm + 1)`).
#[inline]
pub const fn csinc64(rd: GprOrXzr, rn: GprOrXzr, rm: GprOrXzr, cond: CondCode) -> EncodedInst {
    let w = 0x9A80_0400
        | ((rm.hw_id5() as u32) << 16)
        | ((cond.hw_nibble() as u32) << 12)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `CSET Xd, cond` (`Xd = cond ? 1 : 0`, hardware alias for `CSINC Xd, XZR, XZR, invert(cond)`).
#[inline]
pub const fn cset64(rd: GprOrXzr, cond: CondCode) -> EncodedInst {
    csinc64(rd, GprOrXzr::Xzr, GprOrXzr::Xzr, cond.invert())
}

