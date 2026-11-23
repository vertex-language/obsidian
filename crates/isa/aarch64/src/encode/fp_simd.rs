//! AArch64 scalar floating-point (`S`/`D`) and 128-bit NEON (`V`) SIMD encoders.

use super::*;

// ============================================================================
// 8. Scalar Floating-Point (`S0..S31` 32-bit `f32`, `D0..D31` 64-bit `f64`)
// ============================================================================

/// Encodes `LDR St, [Xn|SP, #pimm]` where `imm12_scaled` is the unsigned offset divided by 4 (`0..=4095`).
#[inline]
pub const fn ldr_f32_uimm(rt: VecReg, base: GprOrSp, imm12_scaled: u16) -> EncodedInst {
    let w = 0xBD40_0000
        | (((imm12_scaled & 0xFFF) as u32) << 10)
        | ((base.hw_id5() as u32) << 5)
        | (rt.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `LDUR St, [Xn|SP, #simm9]` (32-bit float load with signed 9-bit byte offset `-256..=255`).
#[inline]
pub const fn ldur_f32(rt: VecReg, base: GprOrSp, simm9: i16) -> EncodedInst {
    let w = 0xBC40_0000
        | (((simm9 as u32) & 0x1FF) << 12)
        | ((base.hw_id5() as u32) << 5)
        | (rt.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `STR St, [Xn|SP, #pimm]` where `imm12_scaled` is the unsigned offset divided by 4 (`0..=4095`).
#[inline]
pub const fn str_f32_uimm(rt: VecReg, base: GprOrSp, imm12_scaled: u16) -> EncodedInst {
    let w = 0xBD00_0000
        | (((imm12_scaled & 0xFFF) as u32) << 10)
        | ((base.hw_id5() as u32) << 5)
        | (rt.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `STUR St, [Xn|SP, #simm9]` (32-bit float store with signed 9-bit byte offset `-256..=255`).
#[inline]
pub const fn stur_f32(rt: VecReg, base: GprOrSp, simm9: i16) -> EncodedInst {
    let w = 0xBC00_0000
        | (((simm9 as u32) & 0x1FF) << 12)
        | ((base.hw_id5() as u32) << 5)
        | (rt.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `LDR Dt, [Xn|SP, #pimm]` where `imm12_scaled` is the unsigned offset divided by 8 (`0..=4095`).
#[inline]
pub const fn ldr_f64_uimm(rt: VecReg, base: GprOrSp, imm12_scaled: u16) -> EncodedInst {
    let w = 0xFD40_0000
        | (((imm12_scaled & 0xFFF) as u32) << 10)
        | ((base.hw_id5() as u32) << 5)
        | (rt.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `LDUR Dt, [Xn|SP, #simm9]` (64-bit float load with signed 9-bit byte offset `-256..=255`).
#[inline]
pub const fn ldur_f64(rt: VecReg, base: GprOrSp, simm9: i16) -> EncodedInst {
    let w = 0xFC40_0000
        | (((simm9 as u32) & 0x1FF) << 12)
        | ((base.hw_id5() as u32) << 5)
        | (rt.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `STR Dt, [Xn|SP, #pimm]` where `imm12_scaled` is the unsigned offset divided by 8 (`0..=4095`).
#[inline]
pub const fn str_f64_uimm(rt: VecReg, base: GprOrSp, imm12_scaled: u16) -> EncodedInst {
    let w = 0xFD00_0000
        | (((imm12_scaled & 0xFFF) as u32) << 10)
        | ((base.hw_id5() as u32) << 5)
        | (rt.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `STUR Dt, [Xn|SP, #simm9]` (64-bit float store with signed 9-bit byte offset `-256..=255`).
#[inline]
pub const fn stur_f64(rt: VecReg, base: GprOrSp, simm9: i16) -> EncodedInst {
    let w = 0xFC00_0000
        | (((simm9 as u32) & 0x1FF) << 12)
        | ((base.hw_id5() as u32) << 5)
        | (rt.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `FMOV Sd, Sn` (32-bit float register move).
#[inline]
pub const fn fmov_f32_rr(rd: VecReg, rn: VecReg) -> EncodedInst {
    EncodedInst(0x1E20_4000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `FMOV Dd, Dn` (64-bit float register move).
#[inline]
pub const fn fmov_f64_rr(rd: VecReg, rn: VecReg) -> EncodedInst {
    EncodedInst(0x1E60_4000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `FMOV Sd, Wn` (Bitwise transfer from 32-bit GPR `Wn` to 32-bit float `Sd`).
#[inline]
pub const fn fmov_f32_w32(rd: VecReg, rn: GprOrXzr) -> EncodedInst {
    EncodedInst(0x1E27_0000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `FMOV Wd, Sn` (Bitwise transfer from 32-bit float `Sn` to 32-bit GPR `Wd`).
#[inline]
pub const fn fmov_w32_f32(rd: GprOrXzr, rn: VecReg) -> EncodedInst {
    EncodedInst(0x1E26_0000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `FMOV Dd, Xn` (Bitwise transfer from 64-bit GPR `Xn` to 64-bit float `Dd`).
#[inline]
pub const fn fmov_f64_x64(rd: VecReg, rn: GprOrXzr) -> EncodedInst {
    EncodedInst(0x9E67_0000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `FMOV Xd, Dn` (Bitwise transfer from 64-bit float `Dn` to 64-bit GPR `Xd`).
#[inline]
pub const fn fmov_x64_f64(rd: GprOrXzr, rn: VecReg) -> EncodedInst {
    EncodedInst(0x9E66_0000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

#[inline]
const fn fp_rrr(base_word: u32, rd: VecReg, rn: VecReg, rm: VecReg) -> EncodedInst {
    let w = base_word
        | ((rm.hw_id5() as u32) << 16)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

#[inline] pub const fn fadd_f32(rd: VecReg, rn: VecReg, rm: VecReg) -> EncodedInst { fp_rrr(0x1E20_2800, rd, rn, rm) }
#[inline] pub const fn fadd_f64(rd: VecReg, rn: VecReg, rm: VecReg) -> EncodedInst { fp_rrr(0x1E60_2800, rd, rn, rm) }
#[inline] pub const fn fsub_f32(rd: VecReg, rn: VecReg, rm: VecReg) -> EncodedInst { fp_rrr(0x1E20_3800, rd, rn, rm) }
#[inline] pub const fn fsub_f64(rd: VecReg, rn: VecReg, rm: VecReg) -> EncodedInst { fp_rrr(0x1E60_3800, rd, rn, rm) }
#[inline] pub const fn fmul_f32(rd: VecReg, rn: VecReg, rm: VecReg) -> EncodedInst { fp_rrr(0x1E20_0800, rd, rn, rm) }
#[inline] pub const fn fmul_f64(rd: VecReg, rn: VecReg, rm: VecReg) -> EncodedInst { fp_rrr(0x1E60_0800, rd, rn, rm) }
#[inline] pub const fn fdiv_f32(rd: VecReg, rn: VecReg, rm: VecReg) -> EncodedInst { fp_rrr(0x1E20_1800, rd, rn, rm) }
#[inline] pub const fn fdiv_f64(rd: VecReg, rn: VecReg, rm: VecReg) -> EncodedInst { fp_rrr(0x1E60_1800, rd, rn, rm) }
#[inline] pub const fn fmax_f32(rd: VecReg, rn: VecReg, rm: VecReg) -> EncodedInst { fp_rrr(0x1E20_4800, rd, rn, rm) }
#[inline] pub const fn fmax_f64(rd: VecReg, rn: VecReg, rm: VecReg) -> EncodedInst { fp_rrr(0x1E60_4800, rd, rn, rm) }
#[inline] pub const fn fmin_f32(rd: VecReg, rn: VecReg, rm: VecReg) -> EncodedInst { fp_rrr(0x1E20_5800, rd, rn, rm) }
#[inline] pub const fn fmin_f64(rd: VecReg, rn: VecReg, rm: VecReg) -> EncodedInst { fp_rrr(0x1E60_5800, rd, rn, rm) }

/// Encodes `FNEG Sd, Sn` (`Sd = -Sn`).
#[inline]
pub const fn fneg_f32(rd: VecReg, rn: VecReg) -> EncodedInst {
    EncodedInst(0x1E21_4000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `FNEG Dd, Dn` (`Dd = -Dn`).
#[inline]
pub const fn fneg_f64(rd: VecReg, rn: VecReg) -> EncodedInst {
    EncodedInst(0x1E61_4000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `FSQRT Sd, Sn`.
#[inline]
pub const fn fsqrt_f32(rd: VecReg, rn: VecReg) -> EncodedInst {
    EncodedInst(0x1E21_C000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `FSQRT Dd, Dn`.
#[inline]
pub const fn fsqrt_f64(rd: VecReg, rn: VecReg) -> EncodedInst {
    EncodedInst(0x1E61_C000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `FCMP Sn, Sm` (sets `NZCV` flags for 32-bit float comparison).
#[inline]
pub const fn fcmp_f32(rn: VecReg, rm: VecReg) -> EncodedInst {
    EncodedInst(0x1E20_2000 | ((rm.hw_id5() as u32) << 16) | ((rn.hw_id5() as u32) << 5))
}

/// Encodes `FCMP Dn, Dm` (sets `NZCV` flags for 64-bit float comparison).
#[inline]
pub const fn fcmp_f64(rn: VecReg, rm: VecReg) -> EncodedInst {
    EncodedInst(0x1E60_2000 | ((rm.hw_id5() as u32) << 16) | ((rn.hw_id5() as u32) << 5))
}

/// Encodes `FCSEL Sd, Sn, Sm, cond` (`Sd = cond ? Sn : Sm`).
#[inline]
pub const fn fcsel_f32(rd: VecReg, rn: VecReg, rm: VecReg, cond: CondCode) -> EncodedInst {
    let w = 0x1E20_0C00
        | ((rm.hw_id5() as u32) << 16)
        | ((cond.hw_nibble() as u32) << 12)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `FCSEL Dd, Dn, Dm, cond` (`Dd = cond ? Dn : Dm`).
#[inline]
pub const fn fcsel_f64(rd: VecReg, rn: VecReg, rm: VecReg, cond: CondCode) -> EncodedInst {
    let w = 0x1E60_0C00
        | ((rm.hw_id5() as u32) << 16)
        | ((cond.hw_nibble() as u32) << 12)
        | ((rn.hw_id5() as u32) << 5)
        | (rd.hw_id5() as u32);
    EncodedInst(w)
}

/// Encodes `FCVT Dd, Sn` (`f32 -> f64` promotion).
#[inline]
pub const fn fcvt_f64_f32(rd: VecReg, rn: VecReg) -> EncodedInst {
    EncodedInst(0x1E22_C000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `FCVT Sd, Dn` (`f64 -> f32` demotion).
#[inline]
pub const fn fcvt_f32_f64(rd: VecReg, rn: VecReg) -> EncodedInst {
    EncodedInst(0x1E62_4000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `SCVTF Sd, Wn` (Signed 32-bit integer to `f32`).
#[inline]
pub const fn scvtf_f32_w32(rd: VecReg, rn: GprOrXzr) -> EncodedInst {
    EncodedInst(0x1E22_0000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `SCVTF Sd, Xn` (Signed 64-bit integer to `f32`).
#[inline]
pub const fn scvtf_f32_x64(rd: VecReg, rn: GprOrXzr) -> EncodedInst {
    EncodedInst(0x9E22_0000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `SCVTF Dd, Wn` (Signed 32-bit integer to `f64`).
#[inline]
pub const fn scvtf_f64_w32(rd: VecReg, rn: GprOrXzr) -> EncodedInst {
    EncodedInst(0x1E62_0000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `SCVTF Dd, Xn` (Signed 64-bit integer to `f64`).
#[inline]
pub const fn scvtf_f64_x64(rd: VecReg, rn: GprOrXzr) -> EncodedInst {
    EncodedInst(0x9E62_0000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `UCVTF Sd, Wn` (Unsigned 32-bit integer to `f32`).
#[inline]
pub const fn ucvtf_f32_w32(rd: VecReg, rn: GprOrXzr) -> EncodedInst {
    EncodedInst(0x1E23_0000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `UCVTF Sd, Xn` (Unsigned 64-bit integer to `f32`).
#[inline]
pub const fn ucvtf_f32_x64(rd: VecReg, rn: GprOrXzr) -> EncodedInst {
    EncodedInst(0x9E23_0000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `UCVTF Dd, Wn` (Unsigned 32-bit integer to `f64`).
#[inline]
pub const fn ucvtf_f64_w32(rd: VecReg, rn: GprOrXzr) -> EncodedInst {
    EncodedInst(0x1E63_0000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `UCVTF Dd, Xn` (Unsigned 64-bit integer to `f64`).
#[inline]
pub const fn ucvtf_f64_x64(rd: VecReg, rn: GprOrXzr) -> EncodedInst {
    EncodedInst(0x9E63_0000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `FCVTZS Wd, Sn` (`f32 -> i32` truncating toward zero, saturating on overflow/NaN).
#[inline]
pub const fn fcvtzs_w32_f32(rd: GprOrXzr, rn: VecReg) -> EncodedInst {
    EncodedInst(0x1E38_0000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `FCVTZS Xd, Sn` (`f32 -> i64` truncating toward zero, saturating on overflow/NaN).
#[inline]
pub const fn fcvtzs_x64_f32(rd: GprOrXzr, rn: VecReg) -> EncodedInst {
    EncodedInst(0x9E38_0000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `FCVTZS Wd, Dn` (`f64 -> i32` truncating toward zero, saturating on overflow/NaN).
#[inline]
pub const fn fcvtzs_w32_f64(rd: GprOrXzr, rn: VecReg) -> EncodedInst {
    EncodedInst(0x1E78_0000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `FCVTZS Xd, Dn` (`f64 -> i64` truncating toward zero, saturating on overflow/NaN).
#[inline]
pub const fn fcvtzs_x64_f64(rd: GprOrXzr, rn: VecReg) -> EncodedInst {
    EncodedInst(0x9E78_0000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `FCVTZU Wd, Sn` (`f32 -> u32` truncating toward zero, saturating on overflow/NaN).
#[inline]
pub const fn fcvtzu_w32_f32(rd: GprOrXzr, rn: VecReg) -> EncodedInst {
    EncodedInst(0x1E39_0000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `FCVTZU Xd, Sn` (`f32 -> u64` truncating toward zero, saturating on overflow/NaN).
#[inline]
pub const fn fcvtzu_x64_f32(rd: GprOrXzr, rn: VecReg) -> EncodedInst {
    EncodedInst(0x9E39_0000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `FCVTZU Wd, Dn` (`f64 -> u32` truncating toward zero, saturating on overflow/NaN).
#[inline]
pub const fn fcvtzu_w32_f64(rd: GprOrXzr, rn: VecReg) -> EncodedInst {
    EncodedInst(0x1E79_0000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `FCVTZU Xd, Dn` (`f64 -> u64` truncating toward zero, saturating on overflow/NaN).
#[inline]
pub const fn fcvtzu_x64_f64(rd: GprOrXzr, rn: VecReg) -> EncodedInst {
    EncodedInst(0x9E79_0000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `FABS Sd, Sn` (`f32` absolute value).
#[inline]
pub const fn fabs_f32(rd: VecReg, rn: VecReg) -> EncodedInst {
    EncodedInst(0x1E20_C000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `FABS Dd, Dn` (`f64` absolute value).
#[inline]
pub const fn fabs_f64(rd: VecReg, rn: VecReg) -> EncodedInst {
    EncodedInst(0x1E60_C000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `FRINTN Sd, Sn` (`f32` round to nearest, ties to even).
#[inline]
pub const fn frintn_f32(rd: VecReg, rn: VecReg) -> EncodedInst {
    EncodedInst(0x1E24_4000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `FRINTN Dd, Dn` (`f64` round to nearest, ties to even).
#[inline]
pub const fn frintn_f64(rd: VecReg, rn: VecReg) -> EncodedInst {
    EncodedInst(0x1E64_4000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `FRINTP Sd, Sn` (`f32` ceiling / round toward +infinity).
#[inline]
pub const fn frintp_f32(rd: VecReg, rn: VecReg) -> EncodedInst {
    EncodedInst(0x1E24_C000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `FRINTP Dd, Dn` (`f64` ceiling / round toward +infinity).
#[inline]
pub const fn frintp_f64(rd: VecReg, rn: VecReg) -> EncodedInst {
    EncodedInst(0x1E64_C000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `FRINTM Sd, Sn` (`f32` floor / round toward -infinity).
#[inline]
pub const fn frintm_f32(rd: VecReg, rn: VecReg) -> EncodedInst {
    EncodedInst(0x1E25_4000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `FRINTM Dd, Dn` (`f64` floor / round toward -infinity).
#[inline]
pub const fn frintm_f64(rd: VecReg, rn: VecReg) -> EncodedInst {
    EncodedInst(0x1E65_4000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `FRINTZ Sd, Sn` (`f32` truncate / round toward zero).
#[inline]
pub const fn frintz_f32(rd: VecReg, rn: VecReg) -> EncodedInst {
    EncodedInst(0x1E25_C000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `FRINTZ Dd, Dn` (`f64` truncate / round toward zero).
#[inline]
pub const fn frintz_f64(rd: VecReg, rn: VecReg) -> EncodedInst {
    EncodedInst(0x1E65_C000 | ((rn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}


// =============================================================================
// Bitwise-Not, FMA, Prefetch & 128-Bit NEON SIMD (`v128`) Encoders
// =============================================================================

/// Encodes `BIC Xd, Xn, Xm` (`Xd = Xn & !Xm`).
#[inline]
pub const fn bic64(rd: GprOrXzr, rn: GprOrXzr, rm: GprOrXzr) -> EncodedInst {
    EncodedInst(
        0x8A20_0000
            | ((rm.hw_id5() as u32) << 16)
            | ((rn.hw_id5() as u32) << 5)
            | (rd.hw_id5() as u32),
    )
}

/// Encodes `ORN Xd, Xn, Xm` (`Xd = Xn | !Xm`).
#[inline]
pub const fn orn64(rd: GprOrXzr, rn: GprOrXzr, rm: GprOrXzr) -> EncodedInst {
    EncodedInst(
        0xAA20_0000
            | ((rm.hw_id5() as u32) << 16)
            | ((rn.hw_id5() as u32) << 5)
            | (rd.hw_id5() as u32),
    )
}

/// Encodes `EON Xd, Xn, Xm` (`Xd = Xn ^ !Xm`).
#[inline]
pub const fn eon64(rd: GprOrXzr, rn: GprOrXzr, rm: GprOrXzr) -> EncodedInst {
    EncodedInst(
        0xCA20_0000
            | ((rm.hw_id5() as u32) << 16)
            | ((rn.hw_id5() as u32) << 5)
            | (rd.hw_id5() as u32),
    )
}

/// Encodes `FMADD Sd, Sn, Sm, Sa` (`Sd = Sn * Sm + Sa`).
#[inline]
pub const fn fmadd_f32(rd: VecReg, rn: VecReg, rm: VecReg, ra: VecReg) -> EncodedInst {
    EncodedInst(
        0x1F00_0000
            | ((rm.hw_id5() as u32) << 16)
            | ((ra.hw_id5() as u32) << 10)
            | ((rn.hw_id5() as u32) << 5)
            | (rd.hw_id5() as u32),
    )
}

/// Encodes `FMADD Dd, Dn, Dm, Da` (`Dd = Dn * Dm + Da`).
#[inline]
pub const fn fmadd_f64(rd: VecReg, rn: VecReg, rm: VecReg, ra: VecReg) -> EncodedInst {
    EncodedInst(
        0x1F40_0000
            | ((rm.hw_id5() as u32) << 16)
            | ((ra.hw_id5() as u32) << 10)
            | ((rn.hw_id5() as u32) << 5)
            | (rd.hw_id5() as u32),
    )
}

/// Encodes `PRFM PLDL1KEEP, [Xn]` (L1 data cache read prefetch).
#[inline]
pub const fn prfm_pldl1keep(rn: GprOrSp) -> EncodedInst {
    EncodedInst(0xF980_0000 | ((rn.hw_id5() as u32) << 5))
}

/// Encodes `LDR Qt, [Xn, #(imm12 * 16)]` (128-bit vector load, scaled unsigned offset).
#[inline]
pub const fn ldr_q_uoff(rt: VecReg, rn: GprOrSp, scaled_imm12: u16) -> EncodedInst {
    EncodedInst(
        0x3DC0_0000
            | (((scaled_imm12 as u32) & 0xFFF) << 10)
            | ((rn.hw_id5() as u32) << 5)
            | (rt.hw_id5() as u32),
    )
}

/// Encodes `STR Qt, [Xn, #(imm12 * 16)]` (128-bit vector store, scaled unsigned offset).
#[inline]
pub const fn str_q_uoff(rt: VecReg, rn: GprOrSp, scaled_imm12: u16) -> EncodedInst {
    EncodedInst(
        0x3D80_0000
            | (((scaled_imm12 as u32) & 0xFFF) << 10)
            | ((rn.hw_id5() as u32) << 5)
            | (rt.hw_id5() as u32),
    )
}

/// Encodes `LDUR Qt, [Xn, #simm9]` (128-bit unscaled signed-offset load).
#[inline]
pub const fn ldur_q(rt: VecReg, rn: GprOrSp, simm9: i16) -> EncodedInst {
    EncodedInst(
        0x3CC0_0000
            | (((simm9 as i32 as u32) & 0x1FF) << 12)
            | ((rn.hw_id5() as u32) << 5)
            | (rt.hw_id5() as u32),
    )
}

/// Encodes `STUR Qt, [Xn, #simm9]` (128-bit unscaled signed-offset store).
#[inline]
pub const fn stur_q(rt: VecReg, rn: GprOrSp, simm9: i16) -> EncodedInst {
    EncodedInst(
        0x3C80_0000
            | (((simm9 as i32 as u32) & 0x1FF) << 12)
            | ((rn.hw_id5() as u32) << 5)
            | (rt.hw_id5() as u32),
    )
}

/// Encodes `MOV Vd.16B, Vn.16B` (`ORR Vd.16B, Vn.16B, Vn.16B`).
#[inline]
pub const fn mov_v16b(vd: VecReg, vn: VecReg) -> EncodedInst {
    EncodedInst(
        0x4EA0_1C00
            | ((vn.hw_id5() as u32) << 16)
            | ((vn.hw_id5() as u32) << 5)
            | (vd.hw_id5() as u32),
    )
}

#[inline]
const fn neon_rrr(base: u32, vd: VecReg, vn: VecReg, vm: VecReg) -> EncodedInst {
    EncodedInst(
        base | ((vm.hw_id5() as u32) << 16) | ((vn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32),
    )
}

/// Encodes `DUP Vd.16B, Wn` (broadcast low 8 bits of `Rn` to all 16 byte lanes).
#[inline]
pub const fn dup_16b_gpr(vd: VecReg, rn: GprOrXzr) -> EncodedInst {
    EncodedInst(0x4E01_0C00 | ((rn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32))
}

/// Encodes `DUP Vd.8H, Wn` (broadcast low 16 bits of `Rn` to all 8 halfword lanes).
#[inline]
pub const fn dup_8h_gpr(vd: VecReg, rn: GprOrXzr) -> EncodedInst {
    EncodedInst(0x4E02_0C00 | ((rn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32))
}

/// Encodes `DUP Vd.4S, Wn` (broadcast 32-bit `Rn` to all 4 word lanes).
#[inline]
pub const fn dup_4s_gpr(vd: VecReg, rn: GprOrXzr) -> EncodedInst {
    EncodedInst(0x4E04_0C00 | ((rn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32))
}

/// Encodes `DUP Vd.2D, Xn` (broadcast 64-bit `Rn` to both doubleword lanes).
#[inline]
pub const fn dup_2d_gpr(vd: VecReg, rn: GprOrXzr) -> EncodedInst {
    EncodedInst(0x4E08_0C00 | ((rn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32))
}

/// Encodes `DUP Vd.4S, Vn.S[0]` (broadcast scalar `f32` in lane 0 to all 4 lanes).
#[inline]
pub const fn dup_4s_elem0(vd: VecReg, vn: VecReg) -> EncodedInst {
    EncodedInst(0x4E04_0400 | ((vn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32))
}

/// Encodes `DUP Vd.2D, Vn.D[0]` (broadcast scalar `f64` in lane 0 to both lanes).
#[inline]
pub const fn dup_2d_elem0(vd: VecReg, vn: VecReg) -> EncodedInst {
    EncodedInst(0x4E08_0400 | ((vn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32))
}

/// Encodes `UMOV Wd, Vn.B[idx]` (`idx` in `0..16`).
#[inline]
pub const fn umov_b(rd: GprOrXzr, vn: VecReg, idx: u8) -> EncodedInst {
    let imm5 = (((idx & 0xF) as u32) << 1) | 0b00001;
    EncodedInst(0x0E00_3C00 | (imm5 << 16) | ((vn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `UMOV Wd, Vn.H[idx]` (`idx` in `0..8`).
#[inline]
pub const fn umov_h(rd: GprOrXzr, vn: VecReg, idx: u8) -> EncodedInst {
    let imm5 = (((idx & 0x7) as u32) << 2) | 0b00010;
    EncodedInst(0x0E00_3C00 | (imm5 << 16) | ((vn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `UMOV Wd, Vn.S[idx]` (`idx` in `0..4`).
#[inline]
pub const fn umov_w(rd: GprOrXzr, vn: VecReg, idx: u8) -> EncodedInst {
    let imm5 = (((idx & 0x3) as u32) << 3) | 0b00100;
    EncodedInst(0x0E00_3C00 | (imm5 << 16) | ((vn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes `UMOV Xd, Vn.D[idx]` (`idx` in `0..2`).
#[inline]
pub const fn umov_x(rd: GprOrXzr, vn: VecReg, idx: u8) -> EncodedInst {
    let imm5 = (((idx & 0x1) as u32) << 4) | 0b01000;
    EncodedInst(0x4E00_3C00 | (imm5 << 16) | ((vn.hw_id5() as u32) << 5) | (rd.hw_id5() as u32))
}

/// Encodes scalar `DUP Sd, Vn.S[idx]` (extracts `f32` lane `idx` into scalar `Sd`).
#[inline]
pub const fn dup_s_elem(vd: VecReg, vn: VecReg, idx: u8) -> EncodedInst {
    let imm5 = (((idx & 0x3) as u32) << 3) | 0b00100;
    EncodedInst(0x5E00_0400 | (imm5 << 16) | ((vn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32))
}

/// Encodes scalar `DUP Dd, Vn.D[idx]` (extracts `f64` lane `idx` into scalar `Dd`).
#[inline]
pub const fn dup_d_elem(vd: VecReg, vn: VecReg, idx: u8) -> EncodedInst {
    let imm5 = (((idx & 0x1) as u32) << 4) | 0b01000;
    EncodedInst(0x5E00_0400 | (imm5 << 16) | ((vn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32))
}

/// Encodes `INS Vd.B[idx], Wn` (`idx` in `0..16`).
#[inline]
pub const fn ins_b_gpr(vd: VecReg, idx: u8, rn: GprOrXzr) -> EncodedInst {
    let imm5 = (((idx & 0xF) as u32) << 1) | 0b00001;
    EncodedInst(0x4E00_1C00 | (imm5 << 16) | ((rn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32))
}

/// Encodes `INS Vd.H[idx], Wn` (`idx` in `0..8`).
#[inline]
pub const fn ins_h_gpr(vd: VecReg, idx: u8, rn: GprOrXzr) -> EncodedInst {
    let imm5 = (((idx & 0x7) as u32) << 2) | 0b00010;
    EncodedInst(0x4E00_1C00 | (imm5 << 16) | ((rn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32))
}

/// Encodes `INS Vd.S[idx], Wn` (`idx` in `0..4`).
#[inline]
pub const fn ins_w_gpr(vd: VecReg, idx: u8, rn: GprOrXzr) -> EncodedInst {
    let imm5 = (((idx & 0x3) as u32) << 3) | 0b00100;
    EncodedInst(0x4E00_1C00 | (imm5 << 16) | ((rn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32))
}

/// Encodes `INS Vd.D[idx], Xn` (`idx` in `0..2`).
#[inline]
pub const fn ins_x_gpr(vd: VecReg, idx: u8, rn: GprOrXzr) -> EncodedInst {
    let imm5 = (((idx & 0x1) as u32) << 4) | 0b01000;
    EncodedInst(0x4E00_1C00 | (imm5 << 16) | ((rn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32))
}

/// Encodes `INS Vd.S[idx], Vn.S[0]` (`idx` in `0..4`).
#[inline]
pub const fn ins_s_elem0(vd: VecReg, idx: u8, vn: VecReg) -> EncodedInst {
    let imm5 = (((idx & 0x3) as u32) << 3) | 0b00100;
    EncodedInst(0x6E00_0400 | (imm5 << 16) | ((vn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32))
}

/// Encodes `INS Vd.D[idx], Vn.D[0]` (`idx` in `0..2`).
#[inline]
pub const fn ins_d_elem0(vd: VecReg, idx: u8, vn: VecReg) -> EncodedInst {
    let imm5 = (((idx & 0x1) as u32) << 4) | 0b01000;
    EncodedInst(0x6E00_0400 | (imm5 << 16) | ((vn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32))
}

#[inline] pub const fn add_16b(vd: VecReg, vn: VecReg, vm: VecReg) -> EncodedInst { neon_rrr(0x4E20_8400, vd, vn, vm) }
#[inline] pub const fn add_8h(vd: VecReg, vn: VecReg, vm: VecReg) -> EncodedInst { neon_rrr(0x4E60_8400, vd, vn, vm) }
#[inline] pub const fn add_4s(vd: VecReg, vn: VecReg, vm: VecReg) -> EncodedInst { neon_rrr(0x4EA0_8400, vd, vn, vm) }
#[inline] pub const fn add_2d(vd: VecReg, vn: VecReg, vm: VecReg) -> EncodedInst { neon_rrr(0x4EE0_8400, vd, vn, vm) }
#[inline] pub const fn fadd_4s(vd: VecReg, vn: VecReg, vm: VecReg) -> EncodedInst { neon_rrr(0x4E20_D400, vd, vn, vm) }
#[inline] pub const fn fadd_2d(vd: VecReg, vn: VecReg, vm: VecReg) -> EncodedInst { neon_rrr(0x4E60_D400, vd, vn, vm) }

#[inline] pub const fn sub_16b(vd: VecReg, vn: VecReg, vm: VecReg) -> EncodedInst { neon_rrr(0x6E20_8400, vd, vn, vm) }
#[inline] pub const fn sub_8h(vd: VecReg, vn: VecReg, vm: VecReg) -> EncodedInst { neon_rrr(0x6E60_8400, vd, vn, vm) }
#[inline] pub const fn sub_4s(vd: VecReg, vn: VecReg, vm: VecReg) -> EncodedInst { neon_rrr(0x6EA0_8400, vd, vn, vm) }
#[inline] pub const fn sub_2d(vd: VecReg, vn: VecReg, vm: VecReg) -> EncodedInst { neon_rrr(0x6EE0_8400, vd, vn, vm) }
#[inline] pub const fn fsub_4s(vd: VecReg, vn: VecReg, vm: VecReg) -> EncodedInst { neon_rrr(0x4EA0_D400, vd, vn, vm) }
#[inline] pub const fn fsub_2d(vd: VecReg, vn: VecReg, vm: VecReg) -> EncodedInst { neon_rrr(0x4EE0_D400, vd, vn, vm) }

#[inline] pub const fn mul_16b(vd: VecReg, vn: VecReg, vm: VecReg) -> EncodedInst { neon_rrr(0x4E20_9C00, vd, vn, vm) }
#[inline] pub const fn mul_8h(vd: VecReg, vn: VecReg, vm: VecReg) -> EncodedInst { neon_rrr(0x4E60_9C00, vd, vn, vm) }
#[inline] pub const fn mul_4s(vd: VecReg, vn: VecReg, vm: VecReg) -> EncodedInst { neon_rrr(0x4EA0_9C00, vd, vn, vm) }
#[inline] pub const fn fmul_4s(vd: VecReg, vn: VecReg, vm: VecReg) -> EncodedInst { neon_rrr(0x6E20_DC00, vd, vn, vm) }
#[inline] pub const fn fmul_2d(vd: VecReg, vn: VecReg, vm: VecReg) -> EncodedInst { neon_rrr(0x6E60_DC00, vd, vn, vm) }

#[inline] pub const fn fmla_4s(vd: VecReg, vn: VecReg, vm: VecReg) -> EncodedInst { neon_rrr(0x4E20_CC00, vd, vn, vm) }
#[inline] pub const fn fmla_2d(vd: VecReg, vn: VecReg, vm: VecReg) -> EncodedInst { neon_rrr(0x4E60_CC00, vd, vn, vm) }

/// Encodes `BSL Vd.16B, Vn.16B, Vm.16B` (`Vd = (Vn & Vd) | (Vm & ~Vd)`).
#[inline]
pub const fn bsl_16b(vd: VecReg, vn: VecReg, vm: VecReg) -> EncodedInst {
    neon_rrr(0x6E60_1C00, vd, vn, vm)
}

/// Encodes `ADDV Bd, Vn.16B` (horizontal sum of 16 bytes into low byte of `Vd`).
#[inline]
pub const fn addv_16b(vd: VecReg, vn: VecReg) -> EncodedInst {
    EncodedInst(0x4E31_B800 | ((vn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32))
}

/// Encodes `ADDV Hd, Vn.8H` (horizontal sum of 8 halfwords into low 16 bits of `Vd`).
#[inline]
pub const fn addv_8h(vd: VecReg, vn: VecReg) -> EncodedInst {
    EncodedInst(0x4E71_B800 | ((vn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32))
}

/// Encodes `ADDV Sd, Vn.4S` (horizontal sum of 4 words into low 32 bits of `Vd`).
#[inline]
pub const fn addv_4s(vd: VecReg, vn: VecReg) -> EncodedInst {
    EncodedInst(0x4EB1_B800 | ((vn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32))
}

/// Encodes `ADDP Dd, Vn.2D` (horizontal sum of 2 64-bit lanes into `Dd`).
#[inline]
pub const fn addp_2d_scalar(vd: VecReg, vn: VecReg) -> EncodedInst {
    EncodedInst(0x5EF1_B800 | ((vn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32))
}

/// Encodes `FADDP Vd.4S, Vn.4S, Vm.4S` (vector pairwise f32 add).
#[inline]
pub const fn faddp_4s(vd: VecReg, vn: VecReg, vm: VecReg) -> EncodedInst {
    neon_rrr(0x6E20_D400, vd, vn, vm)
}

/// Encodes `FADDP Sd, Vn.2S` (scalar pairwise f32 add).
#[inline]
pub const fn faddp_2s_scalar(vd: VecReg, vn: VecReg) -> EncodedInst {
    EncodedInst(0x7E30_D800 | ((vn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32))
}

/// Encodes `FADDP Dd, Vn.2D` (scalar pairwise f64 add).
#[inline]
pub const fn faddp_2d_scalar(vd: VecReg, vn: VecReg) -> EncodedInst {
    EncodedInst(0x7E70_D800 | ((vn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32))
}

/// Encodes `ADCS Xd, Xn, Xm` (64-bit add with carry, updating NZCV flags).
#[inline]
pub const fn adcs64(rd: GprOrXzr, rn: GprOrXzr, rm: GprOrXzr) -> EncodedInst {
    EncodedInst(
        0xBA00_0000
            | ((rm.hw_id5() as u32) << 16)
            | ((rn.hw_id5() as u32) << 5)
            | (rd.hw_id5() as u32),
    )
}

/// Encodes `SBCS Xd, Xn, Xm` (64-bit subtract with borrow/carry, updating NZCV flags).
#[inline]
pub const fn sbcs64(rd: GprOrXzr, rn: GprOrXzr, rm: GprOrXzr) -> EncodedInst {
    EncodedInst(
        0xFA00_0000
            | ((rm.hw_id5() as u32) << 16)
            | ((rn.hw_id5() as u32) << 5)
            | (rd.hw_id5() as u32),
    )
}

/// Encodes `SUB SP, SP, Xm` (extended-register dynamic stack pointer subtraction).
#[inline]
pub const fn sub_sp_reg(rm: Gpr) -> EncodedInst {
    EncodedInst(0xCB20_63FF | ((rm.hw_id5() as u32) << 16))
}

/// Encodes `LDRSW Xt, [Xn, Xm, LSL #2]` (64-bit sign-extended 32-bit indexed load, scaled by 4).
/// Ideal for O(1) PC-relative jump table dispatch.
#[inline]
pub const fn ldrsw64_reg_lsl2(rt: GprOrXzr, rn: Gpr, rm: Gpr) -> EncodedInst {
    EncodedInst(
        0xB8A0_7800
            | ((rm.hw_id5() as u32) << 16)
            | ((rn.hw_id5() as u32) << 5)
            | (rt.hw_id5() as u32),
    )
}

/// Encodes `MOV SP, Xn` (`ADD SP, Xn, #0`).
#[inline]
pub const fn mov_sp_gpr(rn: Gpr) -> EncodedInst {
    EncodedInst(0x9100_001F | ((rn.hw_id5() as u32) << 5))
}

/// Encodes `MOV Xd, SP` (`ADD Xd, SP, #0`).
#[inline]
pub const fn mov_gpr_sp(rd: Gpr) -> EncodedInst {
    EncodedInst(0x9100_03E0 | (rd.hw_id5() as u32))
}

/// Encodes `BR Xn` (indirect branch / tail call).
#[inline]
pub const fn br_reg(rn: Gpr) -> EncodedInst {
    EncodedInst(0xD61F_0000 | ((rn.hw_id5() as u32) << 5))
}

/// Encodes `TBL Vd.16B, {Vn.16B}, Vm.16B` (16-byte vector table lookup; index >= 16 yields 0).
#[inline]
pub const fn tbl_16b(vd: VecReg, vn: VecReg, vm: VecReg) -> EncodedInst {
    neon_rrr(0x4E00_0000, vd, vn, vm)
}

/// Encodes `ORR Vd.16B, Vn.16B, Vm.16B` (128-bit bitwise OR).
#[inline]
pub const fn orr_16b(vd: VecReg, vn: VecReg, vm: VecReg) -> EncodedInst {
    neon_rrr(0x4EA0_1C00, vd, vn, vm)
}

#[inline] pub const fn sminv_16b(vd: VecReg, vn: VecReg) -> EncodedInst { EncodedInst(0x4E31_A800 | ((vn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32)) }
#[inline] pub const fn sminv_8h(vd: VecReg, vn: VecReg) -> EncodedInst { EncodedInst(0x4E71_A800 | ((vn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32)) }
#[inline] pub const fn sminv_4s(vd: VecReg, vn: VecReg) -> EncodedInst { EncodedInst(0x4EB1_A800 | ((vn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32)) }
#[inline] pub const fn uminv_16b(vd: VecReg, vn: VecReg) -> EncodedInst { EncodedInst(0x6E31_A800 | ((vn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32)) }
#[inline] pub const fn uminv_8h(vd: VecReg, vn: VecReg) -> EncodedInst { EncodedInst(0x6E71_A800 | ((vn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32)) }
#[inline] pub const fn uminv_4s(vd: VecReg, vn: VecReg) -> EncodedInst { EncodedInst(0x6EB1_A800 | ((vn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32)) }
#[inline] pub const fn smaxv_16b(vd: VecReg, vn: VecReg) -> EncodedInst { EncodedInst(0x4E30_A800 | ((vn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32)) }
#[inline] pub const fn smaxv_8h(vd: VecReg, vn: VecReg) -> EncodedInst { EncodedInst(0x4E70_A800 | ((vn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32)) }
#[inline] pub const fn smaxv_4s(vd: VecReg, vn: VecReg) -> EncodedInst { EncodedInst(0x4EB0_A800 | ((vn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32)) }
#[inline] pub const fn umaxv_16b(vd: VecReg, vn: VecReg) -> EncodedInst { EncodedInst(0x6E30_A800 | ((vn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32)) }
#[inline] pub const fn umaxv_8h(vd: VecReg, vn: VecReg) -> EncodedInst { EncodedInst(0x6E70_A800 | ((vn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32)) }
#[inline] pub const fn umaxv_4s(vd: VecReg, vn: VecReg) -> EncodedInst { EncodedInst(0x6EB0_A800 | ((vn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32)) }
#[inline] pub const fn fminv_4s(vd: VecReg, vn: VecReg) -> EncodedInst { EncodedInst(0x6EB0_F800 | ((vn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32)) }
#[inline] pub const fn fmaxv_4s(vd: VecReg, vn: VecReg) -> EncodedInst { EncodedInst(0x6E30_F800 | ((vn.hw_id5() as u32) << 5) | (vd.hw_id5() as u32)) }

/// Encodes ARMv8 Crypto `PMULL Vd.1Q, Vn.1D, Vm.1D` (`+pmull` — 64×64→128-bit GF(2) polynomial multiply).
#[inline]
pub const fn pmull_1q(vd: VecReg, vn: VecReg, vm: VecReg) -> EncodedInst {
    EncodedInst(
        0x0EE0_E000
            | ((vm.hw_id5() as u32) << 16)
            | ((vn.hw_id5() as u32) << 5)
            | (vd.hw_id5() as u32),
    )
}
