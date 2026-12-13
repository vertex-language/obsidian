//! x86-64 scalar/vector SSE2, SSSE3, SSE4.1, AVX, and FMA (`XMM`/`YMM`) encoders.

use super::*;

// =============================================================================
// 6. Scalar & Vector SSE / AVX / FMA (`XMM` / `YMM`)
// =============================================================================

#[inline]
const fn sse_rr(prefix: u8, opcode: u8, dst: SimdReg, src: SimdReg) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    if prefix != 0 {
        out.push(prefix);
    }
    emit_rex(&mut out, false, dst.rex_bit(), 0, src.rex_bit(), false);
    out.push(0x0F);
    out.push(opcode);
    out.push(modrm(0b11, dst.low3(), src.low3()));
    out
}

#[inline]
const fn sse_rm(prefix: u8, opcode: u8, reg: SimdReg, mem: MemoryOperand<Gpr>) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    if prefix != 0 {
        out.push(prefix);
    }
    let (x, b) = mem_rex_xb(&mem);
    emit_rex(&mut out, false, reg.rex_bit(), x, b, false);
    out.push(0x0F);
    out.push(opcode);
    emit_modrm_mem(&mut out, reg.low3(), &mem);
    out
}

/// `movaps dst, src` (`0F 28 /r`, 3–4 bytes)
#[inline]
pub const fn movaps_rr(dst: SimdReg, src: SimdReg) -> EncodedInst {
    sse_rr(0, 0x28, dst, src)
}

/// `xorps dst, src` (`0F 57 /r`, 3–4 bytes)
#[inline]
pub const fn xorps_rr(dst: SimdReg, src: SimdReg) -> EncodedInst {
    sse_rr(0, 0x57, dst, src)
}

/// `movss dst, [mem]` (`F3 0F 10 /r`)
#[inline]
pub const fn movss_rm(dst: SimdReg, mem: MemoryOperand<Gpr>) -> EncodedInst {
    sse_rm(0xF3, 0x10, dst, mem)
}

/// `movss [mem], src` (`F3 0F 11 /r`)
#[inline]
pub const fn movss_mr(mem: MemoryOperand<Gpr>, src: SimdReg) -> EncodedInst {
    sse_rm(0xF3, 0x11, src, mem)
}

/// `movsd dst, [mem]` (`F2 0F 10 /r`)
#[inline]
pub const fn movsd_rm(dst: SimdReg, mem: MemoryOperand<Gpr>) -> EncodedInst {
    sse_rm(0xF2, 0x10, dst, mem)
}

/// `movsd [mem], src` (`F2 0F 11 /r`)
#[inline]
pub const fn movsd_mr(mem: MemoryOperand<Gpr>, src: SimdReg) -> EncodedInst {
    sse_rm(0xF2, 0x11, src, mem)
}

/// `movd dst_xmm, src_gpr32` (`66 0F 6E /r`)
#[inline]
pub const fn movd_xmm_r32(dst: SimdReg, src: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0x66);
    emit_rex(&mut out, false, dst.rex_bit(), 0, src.rex_bit(), false);
    out.push(0x0F);
    out.push(0x6E);
    out.push(modrm(0b11, dst.low3(), src.low3()));
    out
}

/// `movq dst_xmm, src_gpr64` (`66 + REX.W + 0F 6E /r`)
#[inline]
pub const fn movq_xmm_r64(dst: SimdReg, src: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0x66);
    emit_rex(&mut out, true, dst.rex_bit(), 0, src.rex_bit(), false);
    out.push(0x0F);
    out.push(0x6E);
    out.push(modrm(0b11, dst.low3(), src.low3()));
    out
}

/// `movd dst_gpr32, src_xmm` (`66 0F 7E /r`)
#[inline]
pub const fn movd_r32_xmm(dst: Gpr, src: SimdReg) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0x66);
    emit_rex(&mut out, false, src.rex_bit(), 0, dst.rex_bit(), false);
    out.push(0x0F);
    out.push(0x7E);
    out.push(modrm(0b11, src.low3(), dst.low3()));
    out
}

/// `movq dst_gpr64, src_xmm` (`66 + REX.W + 0F 7E /r`)
#[inline]
pub const fn movq_r64_xmm(dst: Gpr, src: SimdReg) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0x66);
    emit_rex(&mut out, true, src.rex_bit(), 0, dst.rex_bit(), false);
    out.push(0x0F);
    out.push(0x7E);
    out.push(modrm(0b11, src.low3(), dst.low3()));
    out
}

#[inline] pub const fn addss_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0xF3, 0x58, dst, src) }
#[inline] pub const fn addsd_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0xF2, 0x58, dst, src) }
#[inline] pub const fn subss_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0xF3, 0x5C, dst, src) }
#[inline] pub const fn subsd_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0xF2, 0x5C, dst, src) }
#[inline] pub const fn mulss_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0xF3, 0x59, dst, src) }
#[inline] pub const fn mulsd_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0xF2, 0x59, dst, src) }
#[inline] pub const fn divss_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0xF3, 0x5E, dst, src) }
#[inline] pub const fn divsd_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0xF2, 0x5E, dst, src) }
#[inline] pub const fn sqrtss_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0xF3, 0x51, dst, src) }
#[inline] pub const fn sqrtsd_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0xF2, 0x51, dst, src) }
#[inline] pub const fn minss_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0xF3, 0x5D, dst, src) }
#[inline] pub const fn minsd_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0xF2, 0x5D, dst, src) }
#[inline] pub const fn maxss_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0xF3, 0x5F, dst, src) }
#[inline] pub const fn maxsd_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0xF2, 0x5F, dst, src) }

/// `ucomiss lhs, rhs` (`0F 2E /r`, scalar `f32` unordered compare setting `ZF, PF, CF`)
#[inline]
pub const fn ucomiss_rr(lhs: SimdReg, rhs: SimdReg) -> EncodedInst {
    sse_rr(0, 0x2E, lhs, rhs)
}

/// `ucomisd lhs, rhs` (`66 0F 2E /r`, scalar `f64` unordered compare setting `ZF, PF, CF`)
#[inline]
pub const fn ucomisd_rr(lhs: SimdReg, rhs: SimdReg) -> EncodedInst {
    sse_rr(0x66, 0x2E, lhs, rhs)
}

/// `cvtss2sd dst, src` (`F3 0F 5A /r`, `f32 -> f64` promotion)
#[inline]
pub const fn cvtss2sd_rr(dst: SimdReg, src: SimdReg) -> EncodedInst {
    sse_rr(0xF3, 0x5A, dst, src)
}

/// `cvtsd2ss dst, src` (`F2 0F 5A /r`, `f64 -> f32` demotion)
#[inline]
pub const fn cvtsd2ss_rr(dst: SimdReg, src: SimdReg) -> EncodedInst {
    sse_rr(0xF2, 0x5A, dst, src)
}

#[inline]
const fn cvtsi2fp_rr(prefix: u8, rex_w: bool, dst: SimdReg, src: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(prefix);
    emit_rex(&mut out, rex_w, dst.rex_bit(), 0, src.rex_bit(), false);
    out.push(0x0F);
    out.push(0x2A);
    out.push(modrm(0b11, dst.low3(), src.low3()));
    out
}

#[inline]
const fn cvttfp2si_rr(prefix: u8, rex_w: bool, dst: Gpr, src: SimdReg) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(prefix);
    emit_rex(&mut out, rex_w, dst.rex_bit(), 0, src.rex_bit(), false);
    out.push(0x0F);
    out.push(0x2C);
    out.push(modrm(0b11, dst.low3(), src.low3()));
    out
}

/// `cvtsi2ss dst_xmm, src_gpr32` (`F3 0F 2A /r`)
#[inline]
pub const fn cvtsi2ss32_rr(dst: SimdReg, src: Gpr) -> EncodedInst {
    cvtsi2fp_rr(0xF3, false, dst, src)
}

/// `cvtsi2ss dst_xmm, src_gpr64` (`F3 + REX.W + 0F 2A /r`)
#[inline]
pub const fn cvtsi2ss64_rr(dst: SimdReg, src: Gpr) -> EncodedInst {
    cvtsi2fp_rr(0xF3, true, dst, src)
}

/// `cvtsi2sd dst_xmm, src_gpr32` (`F2 0F 2A /r`)
#[inline]
pub const fn cvtsi2sd32_rr(dst: SimdReg, src: Gpr) -> EncodedInst {
    cvtsi2fp_rr(0xF2, false, dst, src)
}

/// `cvtsi2sd dst_xmm, src_gpr64` (`F2 + REX.W + 0F 2A /r`, 5 bytes)
#[inline]
pub const fn cvtsi2sd64_rr(dst: SimdReg, src: Gpr) -> EncodedInst {
    cvtsi2fp_rr(0xF2, true, dst, src)
}

/// `cvttss2si dst_gpr32, src_xmm` (`F3 0F 2C /r`)
#[inline]
pub const fn cvttss2si32_rr(dst: Gpr, src: SimdReg) -> EncodedInst {
    cvttfp2si_rr(0xF3, false, dst, src)
}

/// `cvttss2si dst_gpr64, src_xmm` (`F3 + REX.W + 0F 2C /r`)
#[inline]
pub const fn cvttss2si64_rr(dst: Gpr, src: SimdReg) -> EncodedInst {
    cvttfp2si_rr(0xF3, true, dst, src)
}

/// `cvttsd2si dst_gpr32, src_xmm` (`F2 0F 2C /r`)
#[inline]
pub const fn cvttsd2si32_rr(dst: Gpr, src: SimdReg) -> EncodedInst {
    cvttfp2si_rr(0xF2, false, dst, src)
}

/// `cvttsd2si dst_gpr64, src_xmm` (`F2 + REX.W + 0F 2C /r`)
#[inline]
pub const fn cvttsd2si64_rr(dst: Gpr, src: SimdReg) -> EncodedInst {
    cvttfp2si_rr(0xF2, true, dst, src)
}

/// AVX `vxorps dst, src1, src2` (`VEX.128.0F.WIG 57 /r`, uses compact 2-byte `C5` VEX when `src2 < XMM8`!)
#[inline]
pub const fn vxorps_xmm(dst: SimdReg, src1: SimdReg, src2: SimdReg) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_vex(&mut out, false, dst.rex_bit(), 0, src2.rex_bit(), src1.hw_id(), false, 1, 0);
    out.push(0x57);
    out.push(modrm(0b11, dst.low3(), src2.low3()));
    out
}

/// FMA3 `vfmadd213sd dst, src1, src2` (`VEX.LIG.66.0F38.W1 A9 /r`, `dst = (dst * src1) + src2`)
#[inline]
pub const fn vfmadd213sd_xmm(dst: SimdReg, src1: SimdReg, src2: SimdReg) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_vex(&mut out, true, dst.rex_bit(), 0, src2.rex_bit(), src1.hw_id(), false, 2, 1);
    out.push(0xA9);
    out.push(modrm(0b11, dst.low3(), src2.low3()));
    out
}

/// FMA3 `vfmadd213ps dst, src1, src2` (`VEX.128.66.0F38.W0 A8 /r`, 4×f32 `dst = (dst * src1) + src2`)
#[inline]
pub const fn vfmadd213ps_xmm(dst: SimdReg, src1: SimdReg, src2: SimdReg) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_vex(&mut out, false, dst.rex_bit(), 0, src2.rex_bit(), src1.hw_id(), false, 2, 1);
    out.push(0xA8);
    out.push(modrm(0b11, dst.low3(), src2.low3()));
    out
}

/// FMA3 `vfmadd213pd dst, src1, src2` (`VEX.128.66.0F38.W1 A8 /r`, 2×f64 `dst = (dst * src1) + src2`)
#[inline]
pub const fn vfmadd213pd_xmm(dst: SimdReg, src1: SimdReg, src2: SimdReg) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_vex(&mut out, true, dst.rex_bit(), 0, src2.rex_bit(), src1.hw_id(), false, 2, 1);
    out.push(0xA8);
    out.push(modrm(0b11, dst.low3(), src2.low3()));
    out
}

/// `pclmulqdq dst, src, imm8` (`66 [REX] 0F 3A 44 /r ib`, 64×64→128-bit GF(2) carry-less multiply)
#[inline]
pub const fn pclmulqdq_rri(dst: SimdReg, src: SimdReg, imm8: u8) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0x66);
    emit_rex(&mut out, false, dst.rex_bit(), 0, src.rex_bit(), false);
    out.push(0x0F);
    out.push(0x3A);
    out.push(0x44);
    out.push(modrm(0b11, dst.low3(), src.low3()));
    out.push(imm8);
    out
}

/// SSE4.1 `roundss dst, src, imm8` (`66 [REX] 0F 3A 0A /r ib`, scalar `f32` round:
/// `0x08` = nearest even, `0x09` = floor, `0x0A` = ceil, `0x0B` = trunc).
#[inline]
pub const fn roundss_rri(dst: SimdReg, src: SimdReg, mode: u8) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0x66);
    emit_rex(&mut out, false, dst.rex_bit(), 0, src.rex_bit(), false);
    out.push(0x0F);
    out.push(0x3A);
    out.push(0x0A);
    out.push(modrm(0b11, dst.low3(), src.low3()));
    out.push(mode);
    out
}

/// SSE4.1 `roundsd dst, src, imm8` (`66 [REX] 0F 3A 0B /r ib`, scalar `f64` round:
/// `0x08` = nearest even, `0x09` = floor, `0x0A` = ceil, `0x0B` = trunc).
#[inline]
pub const fn roundsd_rri(dst: SimdReg, src: SimdReg, mode: u8) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0x66);
    emit_rex(&mut out, false, dst.rex_bit(), 0, src.rex_bit(), false);
    out.push(0x0F);
    out.push(0x3A);
    out.push(0x0B);
    out.push(modrm(0b11, dst.low3(), src.low3()));
    out.push(mode);
    out
}


// =============================================================================
// Prefetch, Scalar FMA & 128-Bit Packed SSE2/SSE4.1 (`v128`) Encoders
// =============================================================================

/// `prefetcht0 [mem]` (`[REX] 0F 18 /1`) — prefetch cache line into all cache levels.
#[inline]
pub const fn prefetcht0_m(mem: MemoryOperand<Gpr>) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    let (x, b) = mem_rex_xb(&mem);
    emit_rex(&mut out, false, 0, x, b, false);
    out.push(0x0F);
    out.push(0x18);
    emit_modrm_mem(&mut out, 1, &mem);
    out
}

/// `vfmadd213ss dst, src1, src2` (`VEX.LIG.66.0F38.W0 A9 /r` — `dst = src1 * dst + src2`).
#[inline]
pub const fn vfmadd213ss_xmm(dst: SimdReg, src1: SimdReg, src2: SimdReg) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_vex(&mut out, false, dst.rex_bit(), 0, src2.rex_bit(), src1.hw_id(), false, 2, 1);
    out.push(0xA9);
    out.push(modrm(0b11, dst.low3(), src2.low3()));
    out
}

/// `movdqu dst_xmm, [mem]` (`F3 [REX] 0F 6F /r`) — unaligned 128-bit vector load.
#[inline]
pub const fn movdqu_rm(dst: SimdReg, mem: MemoryOperand<Gpr>) -> EncodedInst {
    sse_rm(0xF3, 0x6F, dst, mem)
}

/// `movdqu [mem], src_xmm` (`F3 [REX] 0F 7F /r`) — unaligned 128-bit vector store.
#[inline]
pub const fn movdqu_mr(mem: MemoryOperand<Gpr>, src: SimdReg) -> EncodedInst {
    sse_rm(0xF3, 0x7F, src, mem)
}

#[inline] pub const fn paddb_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0x66, 0xFC, dst, src) }
#[inline] pub const fn paddw_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0x66, 0xFD, dst, src) }
#[inline] pub const fn paddd_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0x66, 0xFE, dst, src) }
#[inline] pub const fn paddq_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0x66, 0xD4, dst, src) }
#[inline] pub const fn addps_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0, 0x58, dst, src) }
#[inline] pub const fn addpd_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0x66, 0x58, dst, src) }

#[inline] pub const fn psubb_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0x66, 0xF8, dst, src) }
#[inline] pub const fn psubw_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0x66, 0xF9, dst, src) }
#[inline] pub const fn psubd_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0x66, 0xFA, dst, src) }
#[inline] pub const fn psubq_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0x66, 0xFB, dst, src) }
#[inline] pub const fn subps_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0, 0x5C, dst, src) }
#[inline] pub const fn subpd_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0x66, 0x5C, dst, src) }

#[inline] pub const fn pmullw_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0x66, 0xD5, dst, src) }
#[inline] pub const fn mulps_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0, 0x59, dst, src) }
#[inline] pub const fn mulpd_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0x66, 0x59, dst, src) }

/// `pmulld dst, src` (`66 [REX] 0F 38 40 /r`, SSE4.1 — packed 32-bit integer multiply).
#[inline]
pub const fn pmulld_rr(dst: SimdReg, src: SimdReg) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0x66);
    emit_rex(&mut out, false, dst.rex_bit(), 0, src.rex_bit(), false);
    out.push(0x0F);
    out.push(0x38);
    out.push(0x40);
    out.push(modrm(0b11, dst.low3(), src.low3()));
    out
}

#[inline] pub const fn pand_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0x66, 0xDB, dst, src) }
#[inline] pub const fn pandn_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0x66, 0xDF, dst, src) }
#[inline] pub const fn por_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0x66, 0xEB, dst, src) }
#[inline] pub const fn pxor_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0x66, 0xEF, dst, src) }

#[inline] pub const fn punpcklbw_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0x66, 0x60, dst, src) }
#[inline] pub const fn punpcklwd_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0x66, 0x61, dst, src) }
#[inline] pub const fn punpcklqdq_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0x66, 0x6C, dst, src) }

/// `pshufd dst, src, imm8` (`66 [REX] 0F 70 /r ib`).
#[inline]
pub const fn pshufd_rri(dst: SimdReg, src: SimdReg, imm8: u8) -> EncodedInst {
    let mut out = sse_rr(0x66, 0x70, dst, src);
    out.push(imm8);
    out
}

/// `psrldq dst, imm8` (`66 [REX] 0F 73 /3 ib`) — shift 128-bit XMM right by `imm8` bytes.
#[inline]
pub const fn psrldq_ri(dst: SimdReg, imm8: u8) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0x66);
    emit_rex(&mut out, false, 0, 0, dst.rex_bit(), false);
    out.push(0x0F);
    out.push(0x73);
    out.push(modrm(0b11, 3, dst.low3()));
    out.push(imm8);
    out
}

/// `pmovmskb dst_gpr32, src_xmm` (`66 [REX] 0F D7 /r`) — 16-bit byte MSB mask.
#[inline]
pub const fn pmovmskb_r_xmm(dst: Gpr, src: SimdReg) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0x66);
    emit_rex(&mut out, false, dst.rex_bit(), 0, src.rex_bit(), false);
    out.push(0x0F);
    out.push(0xD7);
    out.push(modrm(0b11, dst.low3(), src.low3()));
    out
}

/// `movmskps dst_gpr32, src_xmm` (`[REX] 0F 50 /r`) — 4-bit 32-bit-lane MSB mask.
#[inline]
pub const fn movmskps_r_xmm(dst: Gpr, src: SimdReg) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_rex(&mut out, false, dst.rex_bit(), 0, src.rex_bit(), false);
    out.push(0x0F);
    out.push(0x50);
    out.push(modrm(0b11, dst.low3(), src.low3()));
    out
}

/// `movmskpd dst_gpr32, src_xmm` (`66 [REX] 0F 50 /r`) — 2-bit 64-bit-lane MSB mask.
#[inline]
pub const fn movmskpd_r_xmm(dst: Gpr, src: SimdReg) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0x66);
    emit_rex(&mut out, false, dst.rex_bit(), 0, src.rex_bit(), false);
    out.push(0x0F);
    out.push(0x50);
    out.push(modrm(0b11, dst.low3(), src.low3()));
    out
}

/// `pextrb dst_gpr32, src_xmm, imm8` (`66 [REX] 0F 3A 14 /r ib`, SSE4.1).
#[inline]
pub const fn pextrb_r_xmm_i(dst: Gpr, src: SimdReg, lane: u8) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0x66);
    emit_rex(&mut out, false, src.rex_bit(), 0, dst.rex_bit(), false);
    out.push(0x0F);
    out.push(0x3A);
    out.push(0x14);
    out.push(modrm(0b11, src.low3(), dst.low3()));
    out.push(lane & 0xF);
    out
}

/// `pextrw dst_gpr32, src_xmm, imm8` (`66 [REX] 0F C5 /r ib`, SSE2).
#[inline]
pub const fn pextrw_r_xmm_i(dst: Gpr, src: SimdReg, lane: u8) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0x66);
    emit_rex(&mut out, false, dst.rex_bit(), 0, src.rex_bit(), false);
    out.push(0x0F);
    out.push(0xC5);
    out.push(modrm(0b11, dst.low3(), src.low3()));
    out.push(lane & 0x7);
    out
}

/// `pextrd dst_gpr32, src_xmm, imm8` (`66 [REX] 0F 3A 16 /r ib`, SSE4.1).
#[inline]
pub const fn pextrd_r_xmm_i(dst: Gpr, src: SimdReg, lane: u8) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0x66);
    emit_rex(&mut out, false, src.rex_bit(), 0, dst.rex_bit(), false);
    out.push(0x0F);
    out.push(0x3A);
    out.push(0x16);
    out.push(modrm(0b11, src.low3(), dst.low3()));
    out.push(lane & 0x3);
    out
}

/// `pextrq dst_gpr64, src_xmm, imm8` (`66 REX.W 0F 3A 16 /r ib`, SSE4.1).
#[inline]
pub const fn pextrq_r_xmm_i(dst: Gpr, src: SimdReg, lane: u8) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0x66);
    emit_rex(&mut out, true, src.rex_bit(), 0, dst.rex_bit(), false);
    out.push(0x0F);
    out.push(0x3A);
    out.push(0x16);
    out.push(modrm(0b11, src.low3(), dst.low3()));
    out.push(lane & 0x1);
    out
}

/// `pinsrb dst_xmm, src_gpr32, imm8` (`66 [REX] 0F 3A 20 /r ib`, SSE4.1).
#[inline]
pub const fn pinsrb_xmm_r_i(dst: SimdReg, src: Gpr, lane: u8) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0x66);
    emit_rex(&mut out, false, dst.rex_bit(), 0, src.rex_bit(), false);
    out.push(0x0F);
    out.push(0x3A);
    out.push(0x20);
    out.push(modrm(0b11, dst.low3(), src.low3()));
    out.push(lane & 0xF);
    out
}

/// `pinsrw dst_xmm, src_gpr32, imm8` (`66 [REX] 0F C4 /r ib`, SSE2).
#[inline]
pub const fn pinsrw_xmm_r_i(dst: SimdReg, src: Gpr, lane: u8) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0x66);
    emit_rex(&mut out, false, dst.rex_bit(), 0, src.rex_bit(), false);
    out.push(0x0F);
    out.push(0xC4);
    out.push(modrm(0b11, dst.low3(), src.low3()));
    out.push(lane & 0x7);
    out
}

/// `pinsrd dst_xmm, src_gpr32, imm8` (`66 [REX] 0F 3A 22 /r ib`, SSE4.1).
#[inline]
pub const fn pinsrd_xmm_r_i(dst: SimdReg, src: Gpr, lane: u8) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0x66);
    emit_rex(&mut out, false, dst.rex_bit(), 0, src.rex_bit(), false);
    out.push(0x0F);
    out.push(0x3A);
    out.push(0x22);
    out.push(modrm(0b11, dst.low3(), src.low3()));
    out.push(lane & 0x3);
    out
}

/// `pinsrq dst_xmm, src_gpr64, imm8` (`66 REX.W 0F 3A 22 /r ib`, SSE4.1).
#[inline]
pub const fn pinsrq_xmm_r_i(dst: SimdReg, src: Gpr, lane: u8) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0x66);
    emit_rex(&mut out, true, dst.rex_bit(), 0, src.rex_bit(), false);
    out.push(0x0F);
    out.push(0x3A);
    out.push(0x22);
    out.push(modrm(0b11, dst.low3(), src.low3()));
    out.push(lane & 0x1);
    out
}

#[inline]
const fn sse38_rr(op3: u8, dst: SimdReg, src: SimdReg) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0x66);
    emit_rex(&mut out, false, dst.rex_bit(), 0, src.rex_bit(), false);
    out.push(0x0F);
    out.push(0x38);
    out.push(op3);
    out.push(modrm(0b11, dst.low3(), src.low3()));
    out
}

/// `pshufb dst, src` (`66 [REX] 0F 38 00 /r`, SSSE3 — packed 16-byte shuffle).
#[inline] pub const fn pshufb_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse38_rr(0x00, dst, src) }
#[inline] pub const fn pminsb_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse38_rr(0x38, dst, src) }
#[inline] pub const fn pminsd_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse38_rr(0x39, dst, src) }
#[inline] pub const fn pminuw_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse38_rr(0x3A, dst, src) }
#[inline] pub const fn pminud_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse38_rr(0x3B, dst, src) }
#[inline] pub const fn pmaxsb_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse38_rr(0x3C, dst, src) }
#[inline] pub const fn pmaxsd_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse38_rr(0x3D, dst, src) }
#[inline] pub const fn pmaxuw_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse38_rr(0x3E, dst, src) }
#[inline] pub const fn pmaxud_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse38_rr(0x3F, dst, src) }
/// `paddusb dst, src` (`66 [REX] 0F DC /r`): add packed unsigned bytes, saturating at 255.
#[inline] pub const fn paddusb_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0x66, 0xDC, dst, src) }
/// `paddusb dst, [mem]` (`66 [REX] 0F DC /r`).
#[inline] pub const fn paddusb_rm(dst: SimdReg, mem: MemoryOperand<Gpr>) -> EncodedInst { sse_rm(0x66, 0xDC, dst, mem) }
#[inline] pub const fn pminub_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0x66, 0xDA, dst, src) }
#[inline] pub const fn pmaxub_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0x66, 0xDE, dst, src) }
#[inline] pub const fn pminsw_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0x66, 0xEA, dst, src) }
#[inline] pub const fn pmaxsw_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0x66, 0xEE, dst, src) }
#[inline] pub const fn minps_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0, 0x5D, dst, src) }
#[inline] pub const fn maxps_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0, 0x5F, dst, src) }
#[inline] pub const fn minpd_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0x66, 0x5D, dst, src) }
#[inline] pub const fn maxpd_rr(dst: SimdReg, src: SimdReg) -> EncodedInst { sse_rr(0x66, 0x5F, dst, src) }
