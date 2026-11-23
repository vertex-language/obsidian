//! x86-64 data movement, `LEA`, stack, control-flow, and system instruction encoders.

use super::*;

// =============================================================================
// 1. Data Movement, Zero/Sign Extension & Stack Instructions
// =============================================================================

/// `mov dst64, src64` (`REX.W + 89 /r`, 3 bytes)
#[inline]
pub const fn mov64_rr(dst: Gpr, src: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_rex(&mut out, true, src.rex_bit(), 0, dst.rex_bit(), false);
    out.push(0x89);
    out.push(modrm(0b11, src.low3(), dst.low3()));
    out
}

/// `mov dst32, src32` (`89 /r`, 2 bytes, or 3 bytes if `R8D..R15D` is used)
#[inline]
pub const fn mov32_rr(dst: Gpr, src: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_rex(&mut out, false, src.rex_bit(), 0, dst.rex_bit(), false);
    out.push(0x89);
    out.push(modrm(0b11, src.low3(), dst.low3()));
    out
}

/// `mov dst64, [mem]` (`REX.W + 8B /r`)
#[inline]
pub const fn mov64_rm(dst: Gpr, mem: MemoryOperand<Gpr>) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    let (x, b) = mem_rex_xb(&mem);
    emit_rex(&mut out, true, dst.rex_bit(), x, b, false);
    out.push(0x8B);
    emit_modrm_mem(&mut out, dst.low3(), &mem);
    out
}

/// `mov dst32, [mem]` (`8B /r`, zero-extends to 64 bits)
#[inline]
pub const fn mov32_rm(dst: Gpr, mem: MemoryOperand<Gpr>) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    let (x, b) = mem_rex_xb(&mem);
    emit_rex(&mut out, false, dst.rex_bit(), x, b, false);
    out.push(0x8B);
    emit_modrm_mem(&mut out, dst.low3(), &mem);
    out
}

/// `mov [mem], src64` (`REX.W + 89 /r`)
#[inline]
pub const fn mov64_mr(mem: MemoryOperand<Gpr>, src: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    let (x, b) = mem_rex_xb(&mem);
    emit_rex(&mut out, true, src.rex_bit(), x, b, false);
    out.push(0x89);
    emit_modrm_mem(&mut out, src.low3(), &mem);
    out
}

/// `mov [mem], src32` (`89 /r`)
#[inline]
pub const fn mov32_mr(mem: MemoryOperand<Gpr>, src: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    let (x, b) = mem_rex_xb(&mem);
    emit_rex(&mut out, false, src.rex_bit(), x, b, false);
    out.push(0x89);
    emit_modrm_mem(&mut out, src.low3(), &mem);
    out
}

/// `mov word ptr [mem], src16` (`66 + [REX] + 89 /r`)
#[inline]
pub const fn mov16_mr(mem: MemoryOperand<Gpr>, src16: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0x66);
    let (x, b) = mem_rex_xb(&mem);
    emit_rex(&mut out, false, src16.rex_bit(), x, b, false);
    out.push(0x89);
    emit_modrm_mem(&mut out, src16.low3(), &mem);
    out
}

/// `mov byte ptr [mem], src8_low` (`88 /r`, forces `REX` for `SPL`/`BPL`/`SIL`/`DIL`)
#[inline]
pub const fn mov8_mr(mem: MemoryOperand<Gpr>, src8: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    let (x, b) = mem_rex_xb(&mem);
    emit_rex(
        &mut out,
        false,
        src8.rex_bit(),
        x,
        b,
        src8.needs_rex_for_byte_low(),
    );
    out.push(0x88);
    emit_modrm_mem(&mut out, src8.low3(), &mem);
    out
}

/// `mov dst32, imm32` (`B8+rd id`, 5 bytes for `EAX..EDI`, 6 bytes for `R8D..R15D`)
#[inline]
pub const fn mov32_ri(dst: Gpr, imm32: i32) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_rex(&mut out, false, 0, 0, dst.rex_bit(), false);
    out.push(0xB8 + dst.low3());
    out.push_i32_le(imm32);
    out
}

/// `mov dst64, sign_ext_imm32` (`REX.W + C7 /0 id`, 7 bytes, 1 DSB slot)
#[inline]
pub const fn mov64_ri32(dst: Gpr, imm32: i32) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_rex(&mut out, true, 0, 0, dst.rex_bit(), false);
    out.push(0xC7);
    out.push(modrm(0b11, 0, dst.low3()));
    out.push_i32_le(imm32);
    out
}

/// `movabs dst64, imm64` (`REX.W + B8+rd io`, 10 bytes, consumes 2 DSB slots)
#[inline]
pub const fn movabs64_ri64(dst: Gpr, imm64: i64) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_rex(&mut out, true, 0, 0, dst.rex_bit(), false);
    out.push(0xB8 + dst.low3());
    out.push_i64_le(imm64);
    out
}

/// `movzx dst32, src8_low` (`0F B6 /r`, zero-extends 8-bit register to 32/64 bits)
#[inline]
pub const fn movzx32_r8(dst: Gpr, src8: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_rex(
        &mut out,
        false,
        dst.rex_bit(),
        0,
        src8.rex_bit(),
        src8.needs_rex_for_byte_low(),
    );
    out.push(0x0F);
    out.push(0xB6);
    out.push(modrm(0b11, dst.low3(), src8.low3()));
    out
}

/// `movzx dst32, byte ptr [mem]` (`0F B6 /r`, zero-extends 8-bit memory to 32/64 bits)
#[inline]
pub const fn movzx32_rm8(dst: Gpr, mem: MemoryOperand<Gpr>) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    let (x, b) = mem_rex_xb(&mem);
    emit_rex(&mut out, false, dst.rex_bit(), x, b, false);
    out.push(0x0F);
    out.push(0xB6);
    emit_modrm_mem(&mut out, dst.low3(), &mem);
    out
}

/// `movzx dst32, src16` (`0F B7 /r`, zero-extends 16-bit register to 32/64 bits)
#[inline]
pub const fn movzx32_r16(dst: Gpr, src16: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_rex(&mut out, false, dst.rex_bit(), 0, src16.rex_bit(), false);
    out.push(0x0F);
    out.push(0xB7);
    out.push(modrm(0b11, dst.low3(), src16.low3()));
    out
}

/// `movzx dst32, word ptr [mem]` (`0F B7 /r`, zero-extends 16-bit memory to 32/64 bits)
#[inline]
pub const fn movzx32_rm16(dst: Gpr, mem: MemoryOperand<Gpr>) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    let (x, b) = mem_rex_xb(&mem);
    emit_rex(&mut out, false, dst.rex_bit(), x, b, false);
    out.push(0x0F);
    out.push(0xB7);
    emit_modrm_mem(&mut out, dst.low3(), &mem);
    out
}

/// `movsx dst64, src8_low` (`REX.W + 0F BE /r`, sign-extends 8-bit register to 64 bits)
#[inline]
pub const fn movsx64_r8(dst: Gpr, src8: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_rex(&mut out, true, dst.rex_bit(), 0, src8.rex_bit(), true);
    out.push(0x0F);
    out.push(0xBE);
    out.push(modrm(0b11, dst.low3(), src8.low3()));
    out
}

/// `movsx dst64, byte ptr [mem]` (`REX.W + 0F BE /r`, sign-extends 8-bit memory to 64 bits)
#[inline]
pub const fn movsx64_rm8(dst: Gpr, mem: MemoryOperand<Gpr>) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    let (x, b) = mem_rex_xb(&mem);
    emit_rex(&mut out, true, dst.rex_bit(), x, b, false);
    out.push(0x0F);
    out.push(0xBE);
    emit_modrm_mem(&mut out, dst.low3(), &mem);
    out
}

/// `movsx dst32, byte ptr [mem]` (`0F BE /r`, sign-extends 8-bit memory to 32 bits)
#[inline]
pub const fn movsx32_rm8(dst: Gpr, mem: MemoryOperand<Gpr>) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    let (x, b) = mem_rex_xb(&mem);
    emit_rex(&mut out, false, dst.rex_bit(), x, b, false);
    out.push(0x0F);
    out.push(0xBE);
    emit_modrm_mem(&mut out, dst.low3(), &mem);
    out
}

/// `movsx dst64, src16` (`REX.W + 0F BF /r`, sign-extends 16-bit register to 64 bits)
#[inline]
pub const fn movsx64_r16(dst: Gpr, src16: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_rex(&mut out, true, dst.rex_bit(), 0, src16.rex_bit(), false);
    out.push(0x0F);
    out.push(0xBF);
    out.push(modrm(0b11, dst.low3(), src16.low3()));
    out
}

/// `movsx dst64, word ptr [mem]` (`REX.W + 0F BF /r`, sign-extends 16-bit memory to 64 bits)
#[inline]
pub const fn movsx64_rm16(dst: Gpr, mem: MemoryOperand<Gpr>) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    let (x, b) = mem_rex_xb(&mem);
    emit_rex(&mut out, true, dst.rex_bit(), x, b, false);
    out.push(0x0F);
    out.push(0xBF);
    emit_modrm_mem(&mut out, dst.low3(), &mem);
    out
}

/// `movsx dst32, word ptr [mem]` (`0F BF /r`, sign-extends 16-bit memory to 32 bits)
#[inline]
pub const fn movsx32_rm16(dst: Gpr, mem: MemoryOperand<Gpr>) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    let (x, b) = mem_rex_xb(&mem);
    emit_rex(&mut out, false, dst.rex_bit(), x, b, false);
    out.push(0x0F);
    out.push(0xBF);
    emit_modrm_mem(&mut out, dst.low3(), &mem);
    out
}

/// `movsxd dst64, src32` (`REX.W + 63 /r`)
#[inline]
pub const fn movsxd64_r32(dst: Gpr, src32: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_rex(&mut out, true, dst.rex_bit(), 0, src32.rex_bit(), false);
    out.push(0x63);
    out.push(modrm(0b11, dst.low3(), src32.low3()));
    out
}

/// `movsxd dst64, dword ptr [mem]` (`REX.W + 63 /r`, sign-extends 32-bit memory to 64 bits)
#[inline]
pub const fn movsxd64_rm32(dst: Gpr, mem: MemoryOperand<Gpr>) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    let (x, b) = mem_rex_xb(&mem);
    emit_rex(&mut out, true, dst.rex_bit(), x, b, false);
    out.push(0x63);
    emit_modrm_mem(&mut out, dst.low3(), &mem);
    out
}

/// `cmovcc dst64, src64` (`REX.W + 0F 40+cc /r`)
#[inline]
pub const fn cmovcc64_rr(cc: CondCode, dst: Gpr, src: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_rex(&mut out, true, dst.rex_bit(), 0, src.rex_bit(), false);
    out.push(0x0F);
    out.push(0x40 + cc.hw_nibble());
    out.push(modrm(0b11, dst.low3(), src.low3()));
    out
}

/// `push src64` (`50+rd` — 1 byte for `RAX..RDI`, 2 bytes for `R8..R15`)
#[inline]
pub const fn push64_r(src: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_rex(&mut out, false, 0, 0, src.rex_bit(), false);
    out.push(0x50 + src.low3());
    out
}

/// `pop dst64` (`58+rd` — 1 byte for `RAX..RDI`, 2 bytes for `R8..R15`)
#[inline]
pub const fn pop64_r(dst: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_rex(&mut out, false, 0, 0, dst.rex_bit(), false);
    out.push(0x58 + dst.low3());
    out
}

/// `bswap dst64` (`REX.W + 0F C8+rd`, 3 bytes)
#[inline]
pub const fn bswap64_r(dst: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_rex(&mut out, true, 0, 0, dst.rex_bit(), false);
    out.push(0x0F);
    out.push(0xC8 + dst.low3());
    out
}

// =============================================================================
// 2. Non-Destructive 3-Way Address Math (`LEA`)
// =============================================================================

/// `lea dst64, [mem]` (`REX.W + 8D /r`)
#[inline]
pub const fn lea64(dst: Gpr, mem: MemoryOperand<Gpr>) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    let (x, b) = mem_rex_xb(&mem);
    emit_rex(&mut out, true, dst.rex_bit(), x, b, false);
    out.push(0x8D);
    emit_modrm_mem(&mut out, dst.low3(), &mem);
    out
}

/// `lea dst32, [mem]` (`8D /r`, zero-extends to 64 bits)
#[inline]
pub const fn lea32(dst: Gpr, mem: MemoryOperand<Gpr>) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    let (x, b) = mem_rex_xb(&mem);
    emit_rex(&mut out, false, dst.rex_bit(), x, b, false);
    out.push(0x8D);
    emit_modrm_mem(&mut out, dst.low3(), &mem);
    out
}


// =============================================================================
// 5. Control Flow, Flag Materialization & System Instructions
// =============================================================================

/// `jmp rel8` (`EB cb`, 2 bytes)
#[inline]
pub const fn jmp_rel8(rel8: i8) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0xEB);
    out.push_i8(rel8);
    out
}

/// `jmp rel32` (`E9 cd`, 5 bytes)
#[inline]
pub const fn jmp_rel32(rel32: i32) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0xE9);
    out.push_i32_le(rel32);
    out
}

/// `jcc rel8` (`70+cc cb`, 2 bytes)
#[inline]
pub const fn jcc_rel8(cc: CondCode, rel8: i8) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0x70 + cc.hw_nibble());
    out.push_i8(rel8);
    out
}

/// `jcc rel32` (`0F 80+cc cd`, 6 bytes)
#[inline]
pub const fn jcc_rel32(cc: CondCode, rel32: i32) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0x0F);
    out.push(0x80 + cc.hw_nibble());
    out.push_i32_le(rel32);
    out
}

/// `setcc dst8_low` (`0F 90+cc /0`, 3–4 bytes)
#[inline]
pub const fn setcc8_r(cc: CondCode, dst8: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_rex(&mut out, false, 0, 0, dst8.rex_bit(), dst8.needs_rex_for_byte_low());
    out.push(0x0F);
    out.push(0x90 + cc.hw_nibble());
    out.push(modrm(0b11, 0, dst8.low3()));
    out
}

/// `call rel32` (`E8 cd`, 5 bytes)
#[inline]
pub const fn call_rel32(rel32: i32) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0xE8);
    out.push_i32_le(rel32);
    out
}

/// `call r64` (`FF /2`, 2–3 bytes)
#[inline]
pub const fn call64_r(target: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_rex(&mut out, false, 0, 0, target.rex_bit(), false);
    out.push(0xFF);
    out.push(modrm(0b11, 2, target.low3()));
    out
}

/// `ret` (`C3`, 1 byte)
#[inline]
pub const fn ret() -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0xC3);
    out
}

/// `ud2` (`0F 0B`, 2 bytes)
#[inline]
pub const fn ud2() -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0x0F);
    out.push(0x0B);
    out
}

/// `syscall` (`0F 05`, 2 bytes)
#[inline]
pub const fn syscall() -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0x0F);
    out.push(0x05);
    out
}


/// `jmp target` (`[REX.B] FF /4`) — 64-bit indirect jump (tail call).
#[inline]
pub const fn jmp64_r(target: Gpr) -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    emit_rex(&mut out, false, 0, 0, target.rex_bit(), false);
    out.push(0xFF);
    out.push(modrm(0b11, 4, target.low3()));
    out
}

/// `rep movsb` (`F3 A4`, 2 bytes) — bulk non-overlapping byte copy (`RSI` -> `RDI`, `RCX` bytes).
#[inline]
pub const fn rep_movsb() -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0xF3);
    out.push(0xA4);
    out
}

/// `rep stosb` (`F3 AA`, 2 bytes) — bulk byte fill (`AL` -> `[RDI]`, `RCX` bytes).
#[inline]
pub const fn rep_stosb() -> EncodedInst {
    let mut out = EncodedInst::EMPTY;
    out.push(0xF3);
    out.push(0xAA);
    out
}
