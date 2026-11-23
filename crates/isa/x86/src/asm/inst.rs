//! x86-64 Intel & AT&T mnemonic matching and machine-byte encoding.

use alloc::format;
use alloc::vec::Vec;

use crate::encode;

use super::parse::*;
use super::{AsmError, AsmReloc, AsmRelocKind, PendingPatch};

pub(super) fn assemble_inst(
    line: usize,
    mut s: &str,
    att_syntax: bool,
    bytes: &mut Vec<u8>,
    relocs: &mut Vec<AsmReloc>,
    patches: &mut Vec<PendingPatch>,
) -> Result<(), AsmError> {
    let mut has_lock = false;
    if let Some(rest) = s
        .strip_prefix("lock ")
        .or_else(|| s.strip_prefix("LOCK "))
        .or_else(|| s.strip_prefix("lock\t"))
    {
        has_lock = true;
        s = rest.trim();
    }

    let (mnem_raw, rest) = match s.find(|c: char| c.is_whitespace()) {
        Some(pos) => (&s[..pos], s[pos..].trim()),
        None => (s, ""),
    };
    let mnem_low = mnem_raw.to_ascii_lowercase();
    let (mnem, att_w) = if att_syntax {
        strip_att_suffix(&mnem_low)
    } else {
        (mnem_low.as_str(), None)
    };

    let mut ops = split_operands(rest);
    // In AT&T syntax, 2-operand instructions are `op src, dst`; reverse them to Intel `op dst, src`:
    if att_syntax && ops.len() == 2 {
        ops.swap(0, 1);
    }

    // Lock-prefixed atomic instructions:
    if has_lock {
        match mnem {
            "cmpxchg16b" => {
                let (mem, _, _) = parse_mem(ops.first().copied().unwrap_or(""), att_syntax)
                    .ok_or_else(|| AsmError::new(line, "expected memory operand for `lock cmpxchg16b`"))?;
                emit(bytes, encode::lock_cmpxchg16b_m(mem));
                return Ok(());
            }
            "cmpxchg" => {
                let (mem, _, mw) = parse_mem(ops.first().copied().unwrap_or(""), att_syntax)
                    .ok_or_else(|| AsmError::new(line, "expected memory operand for `lock cmpxchg`"))?;
                let (reg, rw) = parse_gpr(ops.get(1).copied().unwrap_or(""))
                    .ok_or_else(|| AsmError::new(line, "expected register operand for `lock cmpxchg`"))?;
                let w = att_w.or(mw).unwrap_or(rw);
                emit(
                    bytes,
                    match w {
                        RegWidth::B8 => encode::lock_cmpxchg8_mr(mem, reg),
                        RegWidth::B16 => encode::lock_cmpxchg16_mr(mem, reg),
                        RegWidth::B32 => encode::lock_cmpxchg32_mr(mem, reg),
                        RegWidth::B64 => encode::lock_cmpxchg64_mr(mem, reg),
                    },
                );
                return Ok(());
            }
            "xadd" => {
                let (mem, _, mw) = parse_mem(ops.first().copied().unwrap_or(""), att_syntax)
                    .ok_or_else(|| AsmError::new(line, "expected memory operand for `lock xadd`"))?;
                let (reg, rw) = parse_gpr(ops.get(1).copied().unwrap_or(""))
                    .ok_or_else(|| AsmError::new(line, "expected register operand for `lock xadd`"))?;
                let w = att_w.or(mw).unwrap_or(rw);
                emit(
                    bytes,
                    match w {
                        RegWidth::B8 => encode::lock_xadd8_mr(mem, reg),
                        RegWidth::B16 => encode::lock_xadd16_mr(mem, reg),
                        RegWidth::B32 => encode::lock_xadd32_mr(mem, reg),
                        RegWidth::B64 => encode::lock_xadd64_mr(mem, reg),
                    },
                );
                return Ok(());
            }
            _ => return Err(AsmError::new(line, format!("unsupported lock instruction `{s}`"))),
        }
    }

    // Conditional jumps `j<cc>`:
    if let Some(cc_s) = mnem.strip_prefix('j') {
        if cc_s != "mp" {
            if let Some(cc) = parse_cond(cc_s) {
                let target = ops.first().copied().ok_or_else(|| AsmError::new(line, "missing jcc target"))?;
                emit(bytes, encode::jcc_rel32(cc, 0));
                let disp32 = bytes.len() - 4;
                let next_ip = bytes.len();
                push_branch_patch(line, disp32, next_ip, target, true, patches);
                return Ok(());
            }
        }
    }
    // Conditional set `set<cc>`:
    if let Some(cc_s) = mnem.strip_prefix("set") {
        if let Some(cc) = parse_cond(cc_s) {
            let (r, _) = parse_gpr(ops.first().copied().unwrap_or(""))
                .ok_or_else(|| AsmError::new(line, "invalid reg for setcc"))?;
            emit(bytes, encode::setcc8_r(cc, r));
            return Ok(());
        }
    }
    // Conditional move `cmov<cc>`:
    if let Some(cc_s) = mnem.strip_prefix("cmov") {
        if let Some(cc) = parse_cond(cc_s) {
            let (dst, _w) = parse_gpr(ops.first().copied().unwrap_or(""))
                .ok_or_else(|| AsmError::new(line, "invalid dst for cmovcc"))?;
            let (src, _) = parse_gpr(ops.get(1).copied().unwrap_or(""))
                .ok_or_else(|| AsmError::new(line, "invalid src for cmovcc"))?;
            emit(bytes, encode::cmovcc64_rr(cc, dst, src));
            return Ok(());
        }
    }

    match mnem {
        "nop" => bytes.push(0x90),
        "ret" => emit(bytes, encode::ret()),
        "pause" => emit(bytes, encode::pause()),
        "mfence" => emit(bytes, encode::mfence()),
        "lfence" => bytes.extend_from_slice(&[0x0F, 0xAE, 0xE8]),
        "sfence" => bytes.extend_from_slice(&[0x0F, 0xAE, 0xF8]),
        "ud2" => emit(bytes, encode::ud2()),
        "int3" => bytes.push(0xCC),
        "syscall" => bytes.extend_from_slice(&[0x0F, 0x05]),
        "rdtsc" => bytes.extend_from_slice(&[0x0F, 0x31]),
        "cpuid" => bytes.extend_from_slice(&[0x0F, 0xA2]),
        "clc" => bytes.push(0xF8),
        "stc" => bytes.push(0xF9),
        "cqo" => emit(bytes, encode::cqo()),
        "cdq" => emit(bytes, encode::cdq()),
        "push" => {
            let (r, _) = parse_gpr(ops.first().copied().unwrap_or(""))
                .ok_or_else(|| AsmError::new(line, "invalid reg for `push`"))?;
            emit(bytes, encode::push64_r(r));
        }
        "pop" => {
            let (r, _) = parse_gpr(ops.first().copied().unwrap_or(""))
                .ok_or_else(|| AsmError::new(line, "invalid reg for `pop`"))?;
            emit(bytes, encode::pop64_r(r));
        }
        "jmp" => {
            let target = ops.first().copied().ok_or_else(|| AsmError::new(line, "missing jmp target"))?;
            if let Some((r, _)) = parse_gpr(target.trim_start_matches('*')) {
                emit(bytes, encode::jmp64_r(r));
            } else {
                emit(bytes, encode::jmp_rel32(0));
                let disp32 = bytes.len() - 4;
                let next_ip = bytes.len();
                push_branch_patch(line, disp32, next_ip, target, true, patches);
            }
        }
        "call" => {
            let target = ops.first().copied().ok_or_else(|| AsmError::new(line, "missing call target"))?;
            if let Some((r, _)) = parse_gpr(target.trim_start_matches('*')) {
                emit(bytes, encode::call64_r(r));
            } else {
                emit(bytes, encode::call_rel32(0));
                let disp32 = bytes.len() - 4;
                let next_ip = bytes.len();
                push_branch_patch(line, disp32, next_ip, target, true, patches);
            }
        }
        "lea" => {
            let (dst, _) = parse_gpr(ops.first().copied().unwrap_or(""))
                .ok_or_else(|| AsmError::new(line, "invalid dst for `lea`"))?;
            let (mem, sym, _) = parse_mem(ops.get(1).copied().unwrap_or(""), att_syntax)
                .ok_or_else(|| AsmError::new(line, "invalid mem operand for `lea`"))?;
            emit(bytes, encode::lea64(dst, mem));
            if let Some(sym_name) = sym {
                let disp32 = (bytes.len() - 4) as u32;
                relocs.push(AsmReloc {
                    offset: disp32,
                    symbol: sym_name,
                    kind: AsmRelocKind::PcRel32,
                    addend: -4,
                });
            }
        }
        "mov" | "movabs" => {
            let dst_s = ops.first().copied().ok_or_else(|| AsmError::new(line, "missing dst"))?;
            let src_s = ops.get(1).copied().ok_or_else(|| AsmError::new(line, "missing src"))?;
            if let Some((dst, dw)) = parse_gpr(dst_s) {
                if let Some((src, _)) = parse_gpr(src_s) {
                    let w = att_w.unwrap_or(dw);
                    emit(bytes, if w == RegWidth::B32 { encode::mov32_rr(dst, src) } else { encode::mov64_rr(dst, src) });
                } else if let Some((mem, sym, mw)) = parse_mem(src_s, att_syntax) {
                    let w = att_w.or(mw).unwrap_or(dw);
                    emit(
                        bytes,
                        match w {
                            RegWidth::B8 => encode::movzx32_rm8(dst, mem),
                            RegWidth::B16 => encode::movzx32_rm16(dst, mem),
                            RegWidth::B32 => encode::mov32_rm(dst, mem),
                            RegWidth::B64 => encode::mov64_rm(dst, mem),
                        },
                    );
                    if let Some(sym_name) = sym {
                        let disp32 = (bytes.len() - 4) as u32;
                        relocs.push(AsmReloc {
                            offset: disp32,
                            symbol: sym_name,
                            kind: AsmRelocKind::PcRel32,
                            addend: -4,
                        });
                    }
                } else if let Some(imm) = parse_int(src_s) {
                    let w = att_w.unwrap_or(dw);
                    if mnem == "movabs" || (w == RegWidth::B64 && (imm < i32::MIN as i64 || imm > i32::MAX as i64)) {
                        emit(bytes, encode::movabs64_ri64(dst, imm));
                    } else if w == RegWidth::B32 {
                        emit(bytes, encode::mov32_ri(dst, imm as i32));
                    } else {
                        emit(bytes, encode::mov64_ri32(dst, imm as i32));
                    }
                } else {
                    return Err(AsmError::new(line, format!("invalid mov src `{src_s}`")));
                }
            } else if let Some((mem, _, mw)) = parse_mem(dst_s, att_syntax) {
                let (src, sw) = parse_gpr(src_s)
                    .ok_or_else(|| AsmError::new(line, format!("expected reg src for store `{s}`")))?;
                let w = att_w.or(mw).unwrap_or(sw);
                emit(
                    bytes,
                    match w {
                        RegWidth::B8 => encode::mov8_mr(mem, src),
                        RegWidth::B16 => encode::mov16_mr(mem, src),
                        RegWidth::B32 => encode::mov32_mr(mem, src),
                        RegWidth::B64 => encode::mov64_mr(mem, src),
                    },
                );
            } else {
                return Err(AsmError::new(line, format!("invalid mov `{s}`")));
            }
        }
        "xchg" => {
            let dst_s = ops.first().copied().unwrap_or("");
            let src_s = ops.get(1).copied().unwrap_or("");
            if let Some((mem, _, mw)) = parse_mem(dst_s, att_syntax) {
                let (r, rw) = parse_gpr(src_s).ok_or_else(|| AsmError::new(line, "invalid xchg reg"))?;
                let w = att_w.or(mw).unwrap_or(rw);
                emit(
                    bytes,
                    match w {
                        RegWidth::B8 => encode::xchg8_mr(mem, r),
                        RegWidth::B16 => encode::xchg16_mr(mem, r),
                        RegWidth::B32 => encode::xchg32_mr(mem, r),
                        RegWidth::B64 => encode::xchg64_mr(mem, r),
                    },
                );
            } else if let Some((mem, _, mw)) = parse_mem(src_s, att_syntax) {
                let (r, rw) = parse_gpr(dst_s).ok_or_else(|| AsmError::new(line, "invalid xchg reg"))?;
                let w = att_w.or(mw).unwrap_or(rw);
                emit(
                    bytes,
                    match w {
                        RegWidth::B8 => encode::xchg8_mr(mem, r),
                        RegWidth::B16 => encode::xchg16_mr(mem, r),
                        RegWidth::B32 => encode::xchg32_mr(mem, r),
                        RegWidth::B64 => encode::xchg64_mr(mem, r),
                    },
                );
            } else {
                return Err(AsmError::new(line, format!("unsupported reg-reg xchg `{s}`")));
            }
        }
        "add" | "sub" | "and" | "or" | "xor" | "cmp" | "adc" | "sbb" => {
            let (dst, dw) = parse_gpr(ops.first().copied().unwrap_or(""))
                .ok_or_else(|| AsmError::new(line, format!("invalid dst for `{mnem}`")))?;
            let src_s = ops.get(1).copied().ok_or_else(|| AsmError::new(line, format!("missing src for `{mnem}`")))?;
            let is32 = att_w.unwrap_or(dw) == RegWidth::B32;
            if let Some((src, _)) = parse_gpr(src_s) {
                let inst = match (mnem, is32) {
                    ("add", true) => encode::add32_rr(dst, src),
                    ("add", false) => encode::add64_rr(dst, src),
                    ("sub", true) => encode::sub32_rr(dst, src),
                    ("sub", false) => encode::sub64_rr(dst, src),
                    ("and", true) => encode::and32_rr(dst, src),
                    ("and", false) => encode::and64_rr(dst, src),
                    ("or", true) => encode::or32_rr(dst, src),
                    ("or", false) => encode::or64_rr(dst, src),
                    ("xor", true) => encode::xor32_rr(dst, src),
                    ("xor", false) => encode::xor64_rr(dst, src),
                    ("cmp", true) => encode::cmp32_rr(dst, src),
                    ("cmp", false) => encode::cmp64_rr(dst, src),
                    ("adc", _) => encode::adc64_rr(dst, src),
                    _ => encode::sbb64_rr(dst, src),
                };
                emit(bytes, inst);
            } else if let Some(imm) = parse_int(src_s) {
                let imm32 = imm as i32;
                let inst = match (mnem, is32) {
                    ("add", true) => encode::add32_ri(dst, imm32),
                    ("add", false) => encode::add64_ri(dst, imm32),
                    ("sub", true) => encode::sub32_ri(dst, imm32),
                    ("sub", false) => encode::sub64_ri(dst, imm32),
                    ("and", true) => encode::and32_ri(dst, imm32),
                    ("and", false) => encode::and64_ri(dst, imm32),
                    ("or", true) => encode::or32_ri(dst, imm32),
                    ("or", false) => encode::or64_ri(dst, imm32),
                    ("xor", true) => encode::xor32_ri(dst, imm32),
                    ("xor", false) => encode::xor64_ri(dst, imm32),
                    ("cmp", true) => encode::cmp32_ri(dst, imm32),
                    ("cmp", false) => encode::cmp64_ri(dst, imm32),
                    _ => return Err(AsmError::new(line, format!("imm not supported for `{mnem}`"))),
                };
                emit(bytes, inst);
            } else {
                return Err(AsmError::new(line, format!("invalid alu src `{src_s}`")));
            }
        }
        "inc" => {
            let (dst, dw) = parse_gpr(ops.first().copied().unwrap_or(""))
                .ok_or_else(|| AsmError::new(line, "invalid reg for `inc`"))?;
            emit(bytes, if dw == RegWidth::B32 { encode::add32_ri(dst, 1) } else { encode::add64_ri(dst, 1) });
        }
        "dec" => {
            let (dst, dw) = parse_gpr(ops.first().copied().unwrap_or(""))
                .ok_or_else(|| AsmError::new(line, "invalid reg for `dec`"))?;
            emit(bytes, if dw == RegWidth::B32 { encode::sub32_ri(dst, 1) } else { encode::sub64_ri(dst, 1) });
        }
        "test" => {
            let (a, aw) = parse_gpr(ops.first().copied().unwrap_or(""))
                .ok_or_else(|| AsmError::new(line, "invalid reg for `test`"))?;
            let (b, _) = parse_gpr(ops.get(1).copied().unwrap_or(""))
                .ok_or_else(|| AsmError::new(line, "invalid reg for `test`"))?;
            emit(bytes, if aw == RegWidth::B32 { encode::test32_rr(a, b) } else { encode::test64_rr(a, b) });
        }
        "imul" => {
            let (dst, dw) = parse_gpr(ops.first().copied().unwrap_or(""))
                .ok_or_else(|| AsmError::new(line, "invalid dst for `imul`"))?;
            let (src, _) = parse_gpr(ops.get(1).copied().unwrap_or(""))
                .ok_or_else(|| AsmError::new(line, "invalid src for `imul`"))?;
            emit(bytes, if dw == RegWidth::B32 { encode::imul32_rr(dst, src) } else { encode::imul64_rr(dst, src) });
        }
        "neg" | "not" | "mul" | "div" | "idiv" => {
            let (r, rw) = parse_gpr(ops.first().copied().unwrap_or(""))
                .ok_or_else(|| AsmError::new(line, format!("invalid reg for `{mnem}`")))?;
            let is32 = att_w.unwrap_or(rw) == RegWidth::B32;
            let inst = match (mnem, is32) {
                ("neg", true) => encode::neg32_r(r),
                ("neg", false) => encode::neg64_r(r),
                ("not", true) => encode::not32_r(r),
                ("not", false) => encode::not64_r(r),
                ("mul", true) => encode::mul32_r(r),
                ("mul", false) => encode::mul64_r(r),
                ("div", true) => encode::div32_r(r),
                ("div", false) => encode::div64_r(r),
                (_, true) => encode::idiv32_r(r),
                (_, false) => encode::idiv64_r(r),
            };
            emit(bytes, inst);
        }
        "shl" | "sal" | "shr" | "sar" | "rol" | "ror" => {
            let (dst, dw) = parse_gpr(ops.first().copied().unwrap_or(""))
                .ok_or_else(|| AsmError::new(line, format!("invalid dst for `{mnem}`")))?;
            let amt_s = ops.get(1).copied().unwrap_or("1");
            let is32 = att_w.unwrap_or(dw) == RegWidth::B32;
            if amt_s.trim_start_matches('%').eq_ignore_ascii_case("cl") {
                let inst = match (mnem, is32) {
                    ("shl" | "sal", true) => encode::shl32_cl(dst),
                    ("shl" | "sal", false) => encode::shl64_cl(dst),
                    ("shr", true) => encode::shr32_cl(dst),
                    ("shr", false) => encode::shr64_cl(dst),
                    ("sar", true) => encode::sar32_cl(dst),
                    ("sar", false) => encode::sar64_cl(dst),
                    ("rol", true) => encode::rol32_cl(dst),
                    ("rol", false) => encode::rol64_cl(dst),
                    (_, true) => encode::ror32_cl(dst),
                    (_, false) => encode::ror64_cl(dst),
                };
                emit(bytes, inst);
            } else {
                let imm = parse_int(amt_s).ok_or_else(|| AsmError::new(line, "invalid shift imm"))? as u8;
                let inst = match (mnem, is32) {
                    ("shl" | "sal", true) => encode::shl32_ri(dst, imm),
                    ("shl" | "sal", false) => encode::shl64_ri(dst, imm),
                    ("shr", true) => encode::shr32_ri(dst, imm),
                    ("shr", false) => encode::shr64_ri(dst, imm),
                    ("sar", true) => encode::sar32_ri(dst, imm),
                    ("sar", false) => encode::sar64_ri(dst, imm),
                    _ => return Err(AsmError::new(line, format!("imm rotate unsupported `{s}`"))),
                };
                emit(bytes, inst);
            }
        }
        "bswap" => {
            let (r, rw) = parse_gpr(ops.first().copied().unwrap_or(""))
                .ok_or_else(|| AsmError::new(line, "invalid reg for `bswap`"))?;
            emit(bytes, if rw == RegWidth::B32 { encode::bswap32_r(r) } else { encode::bswap64_r(r) });
        }
        "popcnt" | "lzcnt" | "tzcnt" => {
            let (dst, dw) = parse_gpr(ops.first().copied().unwrap_or(""))
                .ok_or_else(|| AsmError::new(line, "invalid dst"))?;
            let (src, _) = parse_gpr(ops.get(1).copied().unwrap_or(""))
                .ok_or_else(|| AsmError::new(line, "invalid src"))?;
            let is32 = dw == RegWidth::B32;
            let inst = match (mnem, is32) {
                ("popcnt", true) => encode::popcnt32_rr(dst, src),
                ("popcnt", false) => encode::popcnt64_rr(dst, src),
                ("lzcnt", true) => encode::lzcnt32_rr(dst, src),
                ("lzcnt", false) => encode::lzcnt64_rr(dst, src),
                (_, true) => encode::tzcnt32_rr(dst, src),
                (_, false) => encode::tzcnt64_rr(dst, src),
            };
            emit(bytes, inst);
        }
        "movaps" | "addss" | "addsd" | "subss" | "subsd" | "mulss" | "mulsd" | "divss" | "divsd"
        | "sqrtss" | "sqrtsd" | "pxor" | "xorps" | "xorpd" => {
            let dst = parse_xmm(ops.first().copied().unwrap_or(""))
                .ok_or_else(|| AsmError::new(line, "invalid xmm dst"))?;
            let src = parse_xmm(ops.get(1).copied().unwrap_or(""))
                .ok_or_else(|| AsmError::new(line, "invalid xmm src"))?;
            let inst = match mnem {
                "movaps" => encode::movaps_rr(dst, src),
                "addss" => encode::addss_rr(dst, src),
                "addsd" => encode::addsd_rr(dst, src),
                "subss" => encode::subss_rr(dst, src),
                "subsd" => encode::subsd_rr(dst, src),
                "mulss" => encode::mulss_rr(dst, src),
                "mulsd" => encode::mulsd_rr(dst, src),
                "divss" => encode::divss_rr(dst, src),
                "divsd" => encode::divsd_rr(dst, src),
                "sqrtss" => encode::sqrtss_rr(dst, src),
                "sqrtsd" => encode::sqrtsd_rr(dst, src),
                "xorps" | "xorpd" => encode::xorps_rr(dst, src),
                _ => encode::pxor_rr(dst, src),
            };
            emit(bytes, inst);
        }
        _ => return Err(AsmError::new(line, format!("unsupported x86-64 instruction `{s}`"))),
    }
    Ok(())
}
