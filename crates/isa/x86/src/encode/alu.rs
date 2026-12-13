//! x86-64 integer ALU, shifts/rotates, bit-manipulation, atomic, and barrier encoders.

use super::*;

// =============================================================================
// 3. Binary Integer ALU (`ADD`, `SUB`, `AND`, `OR`, `XOR`, `CMP`, `TEST`)
// =============================================================================

#[inline]
const fn alu_rr(rex_w: bool, opcode_byte: u8, dst: Gpr, src: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_rex(&mut out, rex_w, src.rex_bit(), 0, dst.rex_bit(), false);
    out.push(opcode_byte);
    out.push(modrm(0b11, src.low3(), dst.low3()));
    out
}

#[inline]
const fn alu_rm(rex_w: bool, opcode_byte: u8, dst: Gpr, mem: MemoryOperand<Gpr>) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    let (x, b) = mem_rex_xb(&mem);
    emit_rex(&mut out, rex_w, dst.rex_bit(), x, b, false);
    out.push(opcode_byte);
    emit_modrm_mem(&mut out, dst.low3(), &mem);
    out
}

#[inline]
const fn alu_ri(rex_w: bool, ext_digit: u8, dst: Gpr, imm: i32) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_rex(&mut out, rex_w, 0, 0, dst.rex_bit(), false);
    if imm >= (i8::MIN as i32) && imm <= (i8::MAX as i32) {
        out.push(0x83);
        out.push(modrm(0b11, ext_digit, dst.low3()));
        out.push_i8(imm as i8);
    } else {
        out.push(0x81);
        out.push(modrm(0b11, ext_digit, dst.low3()));
        out.push_i32_le(imm);
    }
    out
}

#[inline] pub const fn add64_rr(dst: Gpr, src: Gpr) -> EncodedInst { alu_rr(true,  0x01, dst, src) }
#[inline] pub const fn add32_rr(dst: Gpr, src: Gpr) -> EncodedInst { alu_rr(false, 0x01, dst, src) }
#[inline] pub const fn add64_rm(dst: Gpr, mem: MemoryOperand<Gpr>) -> EncodedInst { alu_rm(true,  0x03, dst, mem) }
#[inline] pub const fn add32_rm(dst: Gpr, mem: MemoryOperand<Gpr>) -> EncodedInst { alu_rm(false, 0x03, dst, mem) }
#[inline] pub const fn add64_ri(dst: Gpr, imm: i32) -> EncodedInst { alu_ri(true,  0, dst, imm) }
#[inline] pub const fn add32_ri(dst: Gpr, imm: i32) -> EncodedInst { alu_ri(false, 0, dst, imm) }

#[inline] pub const fn sub64_rr(dst: Gpr, src: Gpr) -> EncodedInst { alu_rr(true,  0x29, dst, src) }
#[inline] pub const fn sub32_rr(dst: Gpr, src: Gpr) -> EncodedInst { alu_rr(false, 0x29, dst, src) }
#[inline] pub const fn sub64_rm(dst: Gpr, mem: MemoryOperand<Gpr>) -> EncodedInst { alu_rm(true,  0x2B, dst, mem) }
#[inline] pub const fn sub32_rm(dst: Gpr, mem: MemoryOperand<Gpr>) -> EncodedInst { alu_rm(false, 0x2B, dst, mem) }
#[inline] pub const fn sub64_ri(dst: Gpr, imm: i32) -> EncodedInst { alu_ri(true,  5, dst, imm) }
#[inline] pub const fn sub32_ri(dst: Gpr, imm: i32) -> EncodedInst { alu_ri(false, 5, dst, imm) }

#[inline] pub const fn and64_rr(dst: Gpr, src: Gpr) -> EncodedInst { alu_rr(true,  0x21, dst, src) }
#[inline] pub const fn and32_rr(dst: Gpr, src: Gpr) -> EncodedInst { alu_rr(false, 0x21, dst, src) }
#[inline] pub const fn and64_ri(dst: Gpr, imm: i32) -> EncodedInst { alu_ri(true,  4, dst, imm) }
#[inline] pub const fn and32_ri(dst: Gpr, imm: i32) -> EncodedInst { alu_ri(false, 4, dst, imm) }

#[inline] pub const fn or64_rr(dst: Gpr, src: Gpr) -> EncodedInst  { alu_rr(true,  0x09, dst, src) }
#[inline] pub const fn or32_rr(dst: Gpr, src: Gpr) -> EncodedInst  { alu_rr(false, 0x09, dst, src) }
#[inline] pub const fn or64_ri(dst: Gpr, imm: i32) -> EncodedInst  { alu_ri(true,  1, dst, imm) }
#[inline] pub const fn or32_ri(dst: Gpr, imm: i32) -> EncodedInst  { alu_ri(false, 1, dst, imm) }

#[inline] pub const fn xor64_rr(dst: Gpr, src: Gpr) -> EncodedInst { alu_rr(true,  0x31, dst, src) }
#[inline] pub const fn xor32_rr(dst: Gpr, src: Gpr) -> EncodedInst { alu_rr(false, 0x31, dst, src) }
#[inline] pub const fn xor64_ri(dst: Gpr, imm: i32) -> EncodedInst { alu_ri(true,  6, dst, imm) }
#[inline] pub const fn xor32_ri(dst: Gpr, imm: i32) -> EncodedInst { alu_ri(false, 6, dst, imm) }

#[inline] pub const fn cmp64_rr(lhs: Gpr, rhs: Gpr) -> EncodedInst { alu_rr(true,  0x39, lhs, rhs) }
#[inline] pub const fn cmp32_rr(lhs: Gpr, rhs: Gpr) -> EncodedInst { alu_rr(false, 0x39, lhs, rhs) }
#[inline] pub const fn cmp64_rm(lhs: Gpr, mem: MemoryOperand<Gpr>) -> EncodedInst { alu_rm(true,  0x3B, lhs, mem) }
#[inline] pub const fn cmp32_rm(lhs: Gpr, mem: MemoryOperand<Gpr>) -> EncodedInst { alu_rm(false, 0x3B, lhs, mem) }
#[inline] pub const fn cmp64_mr(mem: MemoryOperand<Gpr>, rhs: Gpr) -> EncodedInst { alu_rm(true,  0x39, rhs, mem) }
#[inline] pub const fn cmp32_mr(mem: MemoryOperand<Gpr>, rhs: Gpr) -> EncodedInst { alu_rm(false, 0x39, rhs, mem) }
#[inline] pub const fn cmp64_ri(lhs: Gpr, imm: i32) -> EncodedInst { alu_ri(true,  7, lhs, imm) }
#[inline] pub const fn cmp32_ri(lhs: Gpr, imm: i32) -> EncodedInst { alu_ri(false, 7, lhs, imm) }

/// `cmp byte ptr [mem], rhs8_low` (`38 /r`)
#[inline]
pub const fn cmp8_mr(mem: MemoryOperand<Gpr>, rhs8: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    let (x, b) = mem_rex_xb(&mem);
    emit_rex(
        &mut out,
        false,
        rhs8.rex_bit(),
        x,
        b,
        rhs8.needs_rex_for_byte_low(),
    );
    out.push(0x38);
    emit_modrm_mem(&mut out, rhs8.low3(), &mem);
    out
}

/// `cmp byte ptr [mem], imm8` (`80 /7 ib`)
#[inline]
pub const fn cmp8_mi(mem: MemoryOperand<Gpr>, imm8: i8) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    let (x, b) = mem_rex_xb(&mem);
    emit_rex(&mut out, false, 0, x, b, false);
    out.push(0x80);
    emit_modrm_mem(&mut out, 7, &mem);
    out.push_i8(imm8);
    out
}

#[inline] pub const fn test64_rr(lhs: Gpr, rhs: Gpr) -> EncodedInst { alu_rr(true,  0x85, lhs, rhs) }
#[inline] pub const fn test32_rr(lhs: Gpr, rhs: Gpr) -> EncodedInst { alu_rr(false, 0x85, lhs, rhs) }

// =============================================================================
// 4. Unary ALU, Shifts & Bit Manipulation (`ABM`, `BMI1`, `BMI2`)
// =============================================================================

/// `imul dst64, src64` (`REX.W + 0F AF /r`)
#[inline]
pub const fn imul64_rr(dst: Gpr, src: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_rex(&mut out, true, dst.rex_bit(), 0, src.rex_bit(), false);
    out.push(0x0F);
    out.push(0xAF);
    out.push(modrm(0b11, dst.low3(), src.low3()));
    out
}

/// `imul dst32, src32` (`0F AF /r`, sets `OF = CF` on 32-bit signed overflow)
#[inline]
pub const fn imul32_rr(dst: Gpr, src: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_rex(&mut out, false, dst.rex_bit(), 0, src.rex_bit(), false);
    out.push(0x0F);
    out.push(0xAF);
    out.push(modrm(0b11, dst.low3(), src.low3()));
    out
}

#[inline]
const fn shift_ri(rex_w: bool, digit: u8, dst: Gpr, imm8: u8) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_rex(&mut out, rex_w, 0, 0, dst.rex_bit(), false);
    if imm8 == 1 {
        out.push(0xD1);
        out.push(modrm(0b11, digit, dst.low3()));
    } else {
        out.push(0xC1);
        out.push(modrm(0b11, digit, dst.low3()));
        out.push(imm8);
    }
    out
}

#[inline]
const fn shift_cl(rex_w: bool, digit: u8, dst: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_rex(&mut out, rex_w, 0, 0, dst.rex_bit(), false);
    out.push(0xD3);
    out.push(modrm(0b11, digit, dst.low3()));
    out
}

/// `shl dst64, imm8` (`REX.W + C1 /4 ib` or `REX.W + D1 /4` when `imm8 == 1`)
#[inline]
pub const fn shl64_ri(dst: Gpr, imm8: u8) -> EncodedInst {
    shift_ri(true, 4, dst, imm8)
}

/// `shl dst32, imm8` (`C1 /4 ib` or `D1 /4` when `imm8 == 1`)
#[inline]
pub const fn shl32_ri(dst: Gpr, imm8: u8) -> EncodedInst {
    shift_ri(false, 4, dst, imm8)
}

/// `shr dst64, imm8` (`REX.W + C1 /5 ib` or `REX.W + D1 /5` when `imm8 == 1`)
#[inline]
pub const fn shr64_ri(dst: Gpr, imm8: u8) -> EncodedInst {
    shift_ri(true, 5, dst, imm8)
}

/// `shr dst32, imm8` (`C1 /5 ib` or `D1 /5` when `imm8 == 1`)
#[inline]
pub const fn shr32_ri(dst: Gpr, imm8: u8) -> EncodedInst {
    shift_ri(false, 5, dst, imm8)
}

/// `sar dst64, imm8` (`REX.W + C1 /7 ib` or `REX.W + D1 /7` when `imm8 == 1`)
#[inline]
pub const fn sar64_ri(dst: Gpr, imm8: u8) -> EncodedInst {
    shift_ri(true, 7, dst, imm8)
}

/// `sar dst32, imm8` (`C1 /7 ib` or `D1 /7` when `imm8 == 1`)
#[inline]
pub const fn sar32_ri(dst: Gpr, imm8: u8) -> EncodedInst {
    shift_ri(false, 7, dst, imm8)
}

/// `shl dst64, cl` (`REX.W + D3 /4`)
#[inline]
pub const fn shl64_cl(dst: Gpr) -> EncodedInst {
    shift_cl(true, 4, dst)
}

/// `shl dst32, cl` (`D3 /4`)
#[inline]
pub const fn shl32_cl(dst: Gpr) -> EncodedInst {
    shift_cl(false, 4, dst)
}

/// `shr dst64, cl` (`REX.W + D3 /5`)
#[inline]
pub const fn shr64_cl(dst: Gpr) -> EncodedInst {
    shift_cl(true, 5, dst)
}

/// `shr dst32, cl` (`D3 /5`)
#[inline]
pub const fn shr32_cl(dst: Gpr) -> EncodedInst {
    shift_cl(false, 5, dst)
}

/// `sar dst64, cl` (`REX.W + D3 /7`)
#[inline]
pub const fn sar64_cl(dst: Gpr) -> EncodedInst {
    shift_cl(true, 7, dst)
}

/// `sar dst32, cl` (`D3 /7`)
#[inline]
pub const fn sar32_cl(dst: Gpr) -> EncodedInst {
    shift_cl(false, 7, dst)
}

#[inline]
const fn unary_f7_r(rex_w: bool, digit: u8, reg: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_rex(&mut out, rex_w, 0, 0, reg.rex_bit(), false);
    out.push(0xF7);
    out.push(modrm(0b11, digit, reg.low3()));
    out
}

/// `not dst64` (`REX.W + F7 /2`)
#[inline]
pub const fn not64_r(dst: Gpr) -> EncodedInst {
    unary_f7_r(true, 2, dst)
}

/// `not dst32` (`F7 /2`)
#[inline]
pub const fn not32_r(dst: Gpr) -> EncodedInst {
    unary_f7_r(false, 2, dst)
}

/// `neg dst64` (`REX.W + F7 /3`)
#[inline]
pub const fn neg64_r(dst: Gpr) -> EncodedInst {
    unary_f7_r(true, 3, dst)
}

/// `neg dst32` (`F7 /3`)
#[inline]
pub const fn neg32_r(dst: Gpr) -> EncodedInst {
    unary_f7_r(false, 3, dst)
}

/// `mul src64` (`RDX:RAX = RAX * src64`, unsigned; sets `OF = CF = (RDX != 0)`) (`REX.W + F7 /4`)
#[inline]
pub const fn mul64_r(src: Gpr) -> EncodedInst {
    unary_f7_r(true, 4, src)
}

/// `mul src32` (`EDX:EAX = EAX * src32`, unsigned; sets `OF = CF = (EDX != 0)`) (`F7 /4`)
#[inline]
pub const fn mul32_r(src: Gpr) -> EncodedInst {
    unary_f7_r(false, 4, src)
}

/// `imul src64` (`RDX:RAX = RAX * src64`, signed; sets `OF = CF` on 64-bit overflow) (`REX.W + F7 /5`)
#[inline]
pub const fn imul64_r(src: Gpr) -> EncodedInst {
    unary_f7_r(true, 5, src)
}

/// `imul src32` (`EDX:EAX = EAX * src32`, signed; sets `OF = CF` on 32-bit overflow) (`F7 /5`)
#[inline]
pub const fn imul32_r(src: Gpr) -> EncodedInst {
    unary_f7_r(false, 5, src)
}

/// `div src64` (`RAX = RDX:RAX / src64`, `RDX = RDX:RAX % src64`, unsigned) (`REX.W + F7 /6`)
#[inline]
pub const fn div64_r(src: Gpr) -> EncodedInst {
    unary_f7_r(true, 6, src)
}

/// `div src32` (`EAX = EDX:EAX / src32`, `EDX = EDX:EAX % src32`, unsigned) (`F7 /6`)
#[inline]
pub const fn div32_r(src: Gpr) -> EncodedInst {
    unary_f7_r(false, 6, src)
}

/// `idiv src64` (`RAX = RDX:RAX / src64`, `RDX = RDX:RAX % src64`, signed) (`REX.W + F7 /7`)
#[inline]
pub const fn idiv64_r(src: Gpr) -> EncodedInst {
    unary_f7_r(true, 7, src)
}

/// `idiv src32` (`EAX = EDX:EAX / src32`, `EDX = EDX:EAX % src32`, signed) (`F7 /7`)
#[inline]
pub const fn idiv32_r(src: Gpr) -> EncodedInst {
    unary_f7_r(false, 7, src)
}

/// `cqo` (`RDX:RAX = sign_extend(RAX)`, `48 99`, 2 bytes)
#[inline]
pub const fn cqo() -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0x48);
    out.push(0x99);
    out
}

/// `cdq` (`EDX:EAX = sign_extend(EAX)`, `99`, 1 byte)
#[inline]
pub const fn cdq() -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0x99);
    out
}

/// `popcnt dst64, src64` (`F3 + REX.W + 0F B8 /r`)
#[inline]
pub const fn popcnt64_rr(dst: Gpr, src: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0xF3);
    emit_rex(&mut out, true, dst.rex_bit(), 0, src.rex_bit(), false);
    out.push(0x0F);
    out.push(0xB8);
    out.push(modrm(0b11, dst.low3(), src.low3()));
    out
}

/// `tzcnt dst64, src64` (`F3 + REX.W + 0F BC /r`)
#[inline]
pub const fn tzcnt64_rr(dst: Gpr, src: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0xF3);
    emit_rex(&mut out, true, dst.rex_bit(), 0, src.rex_bit(), false);
    out.push(0x0F);
    out.push(0xBC);
    out.push(modrm(0b11, dst.low3(), src.low3()));
    out
}

/// `bsf dst64, src64` (`REX.W 0F BC /r`): index of the lowest set bit; ZF=1 (and `dst`
/// undefined) when `src` is 0.
#[inline]
pub const fn bsf64_rr(dst: Gpr, src: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_rex(&mut out, true, dst.rex_bit(), 0, src.rex_bit(), false);
    out.push(0x0F);
    out.push(0xBC);
    out.push(modrm(0b11, dst.low3(), src.low3()));
    out
}

/// `bsr dst64, src64` (`REX.W 0F BD /r`): index of the highest set bit; ZF=1 (and `dst`
/// undefined) when `src` is 0.
#[inline]
pub const fn bsr64_rr(dst: Gpr, src: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_rex(&mut out, true, dst.rex_bit(), 0, src.rex_bit(), false);
    out.push(0x0F);
    out.push(0xBD);
    out.push(modrm(0b11, dst.low3(), src.low3()));
    out
}

/// `lzcnt dst64, src64` (`F3 + REX.W + 0F BD /r`)
#[inline]
pub const fn lzcnt64_rr(dst: Gpr, src: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0xF3);
    emit_rex(&mut out, true, dst.rex_bit(), 0, src.rex_bit(), false);
    out.push(0x0F);
    out.push(0xBD);
    out.push(modrm(0b11, dst.low3(), src.low3()));
    out
}

/// BMI1 `andn dst64, src1, src2` (`VEX.LZ.0F38.W1 F2 /r`, `dst = !src1 & src2`)
#[inline]
pub const fn andn64_rrr(dst: Gpr, src1: Gpr, src2: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_vex(&mut out, true, dst.rex_bit(), 0, src2.rex_bit(), src1.hw_id(), false, 2, 0);
    out.push(0xF2);
    out.push(modrm(0b11, dst.low3(), src2.low3()));
    out
}

/// BMI2 `shlx dst64, src, cnt` (`VEX.LZ.66.0F38.W1 F7 /r`, flagless 3-operand shift left!)
#[inline]
pub const fn shlx64_rrr(dst: Gpr, src: Gpr, cnt: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_vex(&mut out, true, dst.rex_bit(), 0, src.rex_bit(), cnt.hw_id(), false, 2, 1);
    out.push(0xF7);
    out.push(modrm(0b11, dst.low3(), src.low3()));
    out
}

/// BMI2 `sarx dst64, src, cnt` (`VEX.LZ.F3.0F38.W1 F7 /r`, flagless 3-operand arithmetic shift right!)
#[inline]
pub const fn sarx64_rrr(dst: Gpr, src: Gpr, cnt: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_vex(&mut out, true, dst.rex_bit(), 0, src.rex_bit(), cnt.hw_id(), false, 2, 2);
    out.push(0xF7);
    out.push(modrm(0b11, dst.low3(), src.low3()));
    out
}

/// BMI2 `shrx dst64, src, cnt` (`VEX.LZ.F2.0F38.W1 F7 /r`, flagless 3-operand logical shift right!)
#[inline]
pub const fn shrx64_rrr(dst: Gpr, src: Gpr, cnt: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_vex(&mut out, true, dst.rex_bit(), 0, src.rex_bit(), cnt.hw_id(), false, 2, 3);
    out.push(0xF7);
    out.push(modrm(0b11, dst.low3(), src.low3()));
    out
}

/// BMI2 `pext dst64, src, mask` (`VEX.LZ.F3.0F38.W1 F5 /r`)
#[inline]
pub const fn pext64_rrr(dst: Gpr, src: Gpr, mask: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_vex(&mut out, true, dst.rex_bit(), 0, mask.rex_bit(), src.hw_id(), false, 2, 2);
    out.push(0xF5);
    out.push(modrm(0b11, dst.low3(), mask.low3()));
    out
}


// ============================================================================
// Atomics, Memory Barriers, Rotates & Sub-Word Bit Manipulation
// ============================================================================

/// `mfence` (`0F AE F0`, full serializing memory fence).
#[inline]
pub const fn mfence() -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0x0F);
    out.push(0xAE);
    out.push(0xF0);
    out
}

/// `pause` (`F3 90`, spin-loop hint).
#[inline]
pub const fn pause() -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0xF3);
    out.push(0x90);
    out
}

/// `rol dst64, cl` (`REX.W + D3 /0`)
#[inline]
pub const fn rol64_cl(dst: Gpr) -> EncodedInst {
    shift_cl(true, 0, dst)
}

/// `rol dst32, cl` (`D3 /0`)
#[inline]
pub const fn rol32_cl(dst: Gpr) -> EncodedInst {
    shift_cl(false, 0, dst)
}

/// `rol dst16, cl` (`66 [REX] D3 /0`)
#[inline]
pub const fn rol16_cl(dst: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0x66);
    emit_rex(&mut out, false, 0, 0, dst.rex_bit(), false);
    out.push(0xD3);
    out.push(modrm(0b11, 0, dst.low3()));
    out
}

/// `rol dst8, cl` (`[REX] D2 /0`)
#[inline]
pub const fn rol8_cl(dst: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_rex(&mut out, false, 0, 0, dst.rex_bit(), dst.needs_rex_for_byte_low());
    out.push(0xD2);
    out.push(modrm(0b11, 0, dst.low3()));
    out
}

/// `ror dst64, cl` (`REX.W + D3 /1`)
#[inline]
pub const fn ror64_cl(dst: Gpr) -> EncodedInst {
    shift_cl(true, 1, dst)
}

/// `ror dst32, cl` (`D3 /1`)
#[inline]
pub const fn ror32_cl(dst: Gpr) -> EncodedInst {
    shift_cl(false, 1, dst)
}

/// `ror dst16, cl` (`66 [REX] D3 /1`)
#[inline]
pub const fn ror16_cl(dst: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0x66);
    emit_rex(&mut out, false, 0, 0, dst.rex_bit(), false);
    out.push(0xD3);
    out.push(modrm(0b11, 1, dst.low3()));
    out
}

/// `ror dst8, cl` (`[REX] D2 /1`)
#[inline]
pub const fn ror8_cl(dst: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_rex(&mut out, false, 0, 0, dst.rex_bit(), dst.needs_rex_for_byte_low());
    out.push(0xD2);
    out.push(modrm(0b11, 1, dst.low3()));
    out
}

/// `rol dst64, imm8` (`REX.W + C1 /0 ib`)
#[inline]
pub const fn rol64_ri(dst: Gpr, imm8: u8) -> EncodedInst {
    shift_ri(true, 0, dst, imm8)
}

/// `rol dst32, imm8` (`C1 /0 ib`)
#[inline]
pub const fn rol32_ri(dst: Gpr, imm8: u8) -> EncodedInst {
    shift_ri(false, 0, dst, imm8)
}

/// `rol dst16, imm8` (`66 [REX] C1 /0 ib`)
#[inline]
pub const fn rol16_ri(dst: Gpr, imm8: u8) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0x66);
    emit_rex(&mut out, false, 0, 0, dst.rex_bit(), false);
    out.push(0xC1);
    out.push(modrm(0b11, 0, dst.low3()));
    out.push(imm8);
    out
}

/// `ror dst64, imm8` (`REX.W + C1 /1 ib`)
#[inline]
pub const fn ror64_ri(dst: Gpr, imm8: u8) -> EncodedInst {
    shift_ri(true, 1, dst, imm8)
}

/// `ror dst32, imm8` (`C1 /1 ib`)
#[inline]
pub const fn ror32_ri(dst: Gpr, imm8: u8) -> EncodedInst {
    shift_ri(false, 1, dst, imm8)
}

/// `bswap reg32` (`[REX] 0F C8+rd`)
#[inline]
pub const fn bswap32_r(reg: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_rex(&mut out, false, 0, 0, reg.rex_bit(), false);
    out.push(0x0F);
    out.push(0xC8 + reg.low3());
    out
}

/// `lzcnt dst32, src32` (`F3 [REX] 0F BD /r`)
#[inline]
pub const fn lzcnt32_rr(dst: Gpr, src: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0xF3);
    emit_rex(&mut out, false, dst.rex_bit(), 0, src.rex_bit(), false);
    out.push(0x0F);
    out.push(0xBD);
    out.push(modrm(0b11, dst.low3(), src.low3()));
    out
}

/// `tzcnt dst32, src32` (`F3 [REX] 0F BC /r`)
#[inline]
pub const fn tzcnt32_rr(dst: Gpr, src: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0xF3);
    emit_rex(&mut out, false, dst.rex_bit(), 0, src.rex_bit(), false);
    out.push(0x0F);
    out.push(0xBC);
    out.push(modrm(0b11, dst.low3(), src.low3()));
    out
}

/// `popcnt dst32, src32` (`F3 [REX] 0F B8 /r`)
#[inline]
pub const fn popcnt32_rr(dst: Gpr, src: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0xF3);
    emit_rex(&mut out, false, dst.rex_bit(), 0, src.rex_bit(), false);
    out.push(0x0F);
    out.push(0xB8);
    out.push(modrm(0b11, dst.low3(), src.low3()));
    out
}

/// Atomic `xchg byte ptr [mem], reg8` (`[REX] 86 /r`, implicit hardware LOCK).
#[inline]
pub const fn xchg8_mr(mem: MemoryOperand<Gpr>, reg: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    let (x, b) = mem_rex_xb(&mem);
    emit_rex(&mut out, false, reg.rex_bit(), x, b, reg.needs_rex_for_byte_low());
    out.push(0x86);
    emit_modrm_mem(&mut out, reg.low3(), &mem);
    out
}

/// Atomic `xchg word ptr [mem], reg16` (`66 [REX] 87 /r`, implicit hardware LOCK).
#[inline]
pub const fn xchg16_mr(mem: MemoryOperand<Gpr>, reg: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0x66);
    let (x, b) = mem_rex_xb(&mem);
    emit_rex(&mut out, false, reg.rex_bit(), x, b, false);
    out.push(0x87);
    emit_modrm_mem(&mut out, reg.low3(), &mem);
    out
}

/// Atomic `xchg dword ptr [mem], reg32` (`[REX] 87 /r`, implicit hardware LOCK).
#[inline]
pub const fn xchg32_mr(mem: MemoryOperand<Gpr>, reg: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    let (x, b) = mem_rex_xb(&mem);
    emit_rex(&mut out, false, reg.rex_bit(), x, b, false);
    out.push(0x87);
    emit_modrm_mem(&mut out, reg.low3(), &mem);
    out
}

/// Atomic `xchg qword ptr [mem], reg64` (`REX.W + 87 /r`, implicit hardware LOCK).
#[inline]
pub const fn xchg64_mr(mem: MemoryOperand<Gpr>, reg: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    let (x, b) = mem_rex_xb(&mem);
    emit_rex(&mut out, true, reg.rex_bit(), x, b, false);
    out.push(0x87);
    emit_modrm_mem(&mut out, reg.low3(), &mem);
    out
}

/// `lock xadd byte ptr [mem], reg8` (`F0 [REX] 0F C0 /r`, returns old value in `reg8`).
#[inline]
pub const fn lock_xadd8_mr(mem: MemoryOperand<Gpr>, reg: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0xF0);
    let (x, b) = mem_rex_xb(&mem);
    emit_rex(&mut out, false, reg.rex_bit(), x, b, reg.needs_rex_for_byte_low());
    out.push(0x0F);
    out.push(0xC0);
    emit_modrm_mem(&mut out, reg.low3(), &mem);
    out
}

/// `lock xadd word ptr [mem], reg16` (`F0 66 [REX] 0F C1 /r`).
#[inline]
pub const fn lock_xadd16_mr(mem: MemoryOperand<Gpr>, reg: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0xF0);
    out.push(0x66);
    let (x, b) = mem_rex_xb(&mem);
    emit_rex(&mut out, false, reg.rex_bit(), x, b, false);
    out.push(0x0F);
    out.push(0xC1);
    emit_modrm_mem(&mut out, reg.low3(), &mem);
    out
}

/// `lock xadd dword ptr [mem], reg32` (`F0 [REX] 0F C1 /r`).
#[inline]
pub const fn lock_xadd32_mr(mem: MemoryOperand<Gpr>, reg: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0xF0);
    let (x, b) = mem_rex_xb(&mem);
    emit_rex(&mut out, false, reg.rex_bit(), x, b, false);
    out.push(0x0F);
    out.push(0xC1);
    emit_modrm_mem(&mut out, reg.low3(), &mem);
    out
}

/// `lock xadd qword ptr [mem], reg64` (`F0 REX.W 0F C1 /r`).
#[inline]
pub const fn lock_xadd64_mr(mem: MemoryOperand<Gpr>, reg: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0xF0);
    let (x, b) = mem_rex_xb(&mem);
    emit_rex(&mut out, true, reg.rex_bit(), x, b, false);
    out.push(0x0F);
    out.push(0xC1);
    emit_modrm_mem(&mut out, reg.low3(), &mem);
    out
}

/// `lock cmpxchg byte ptr [mem], reg8` (`F0 [REX] 0F B0 /r`; compares `[mem]` with `AL`, sets `ZF`).
#[inline]
pub const fn lock_cmpxchg8_mr(mem: MemoryOperand<Gpr>, desired: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0xF0);
    let (x, b) = mem_rex_xb(&mem);
    emit_rex(&mut out, false, desired.rex_bit(), x, b, desired.needs_rex_for_byte_low());
    out.push(0x0F);
    out.push(0xB0);
    emit_modrm_mem(&mut out, desired.low3(), &mem);
    out
}

/// `lock cmpxchg word ptr [mem], reg16` (`F0 66 [REX] 0F B1 /r`; compares `[mem]` with `AX`, sets `ZF`).
#[inline]
pub const fn lock_cmpxchg16_mr(mem: MemoryOperand<Gpr>, desired: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0xF0);
    out.push(0x66);
    let (x, b) = mem_rex_xb(&mem);
    emit_rex(&mut out, false, desired.rex_bit(), x, b, false);
    out.push(0x0F);
    out.push(0xB1);
    emit_modrm_mem(&mut out, desired.low3(), &mem);
    out
}

/// `lock cmpxchg dword ptr [mem], reg32` (`F0 [REX] 0F B1 /r`; compares `[mem]` with `EAX`, sets `ZF`).
#[inline]
pub const fn lock_cmpxchg32_mr(mem: MemoryOperand<Gpr>, desired: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0xF0);
    let (x, b) = mem_rex_xb(&mem);
    emit_rex(&mut out, false, desired.rex_bit(), x, b, false);
    out.push(0x0F);
    out.push(0xB1);
    emit_modrm_mem(&mut out, desired.low3(), &mem);
    out
}

/// `lock cmpxchg qword ptr [mem], reg64` (`F0 REX.W 0F B1 /r`; compares `[mem]` with `RAX`, sets `ZF`).
#[inline]
pub const fn lock_cmpxchg64_mr(mem: MemoryOperand<Gpr>, desired: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0xF0);
    let (x, b) = mem_rex_xb(&mem);
    emit_rex(&mut out, true, desired.rex_bit(), x, b, false);
    out.push(0x0F);
    out.push(0xB1);
    emit_modrm_mem(&mut out, desired.low3(), &mem);
    out
}

/// `lock cmpxchg16b oword ptr [mem]` (`F0 REX.W 0F C7 /1`; compares 128-bit `[mem]` with `RDX:RAX`,
/// if equal sets `ZF = 1` and stores `RCX:RBX` into `[mem]`, else clears `ZF = 0` and loads `[mem]` into `RDX:RAX`).
#[inline]
pub const fn lock_cmpxchg16b_m(mem: MemoryOperand<Gpr>) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0xF0);
    let (x, b) = mem_rex_xb(&mem);
    emit_rex(&mut out, true, 0, x, b, false);
    out.push(0x0F);
    out.push(0xC7);
    emit_modrm_mem(&mut out, 1, &mem);
    out
}


/// `adc dst, src` (`REX.W 11 /r`) — 64-bit add with carry (`dst += src + CF`).
#[inline]
pub const fn adc64_rr(dst: Gpr, src: Gpr) -> EncodedInst {
    alu_rr(true, 0x11, dst, src)
}

/// `sbb dst, src` (`REX.W 19 /r`) — 64-bit subtract with borrow (`dst -= src + CF`).
#[inline]
pub const fn sbb64_rr(dst: Gpr, src: Gpr) -> EncodedInst {
    alu_rr(true, 0x19, dst, src)
}

/// `shld dst, src, cl` (`REX.W 0F A5 /r`) — 64-bit double-precision left shift by `CL`.
#[inline]
pub const fn shld64_cl(dst: Gpr, src: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_rex(&mut out, true, src.rex_bit(), 0, dst.rex_bit(), true);
    out.push(0x0F);
    out.push(0xA5);
    out.push(modrm(0b11, src.low3(), dst.low3()));
    out
}

/// `shrd dst, src, cl` (`REX.W 0F AD /r`) — 64-bit double-precision right shift by `CL`.
#[inline]
pub const fn shrd64_cl(dst: Gpr, src: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_rex(&mut out, true, src.rex_bit(), 0, dst.rex_bit(), true);
    out.push(0x0F);
    out.push(0xAD);
    out.push(modrm(0b11, src.low3(), dst.low3()));
    out
}
