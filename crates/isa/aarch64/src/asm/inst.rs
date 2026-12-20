//! AArch64 (`A64`) mnemonic matching and machine-word encoding.

use alloc::format;
use alloc::string::ToString;
use alloc::vec::Vec;

use crate::addr::{LogicalImm, PairOffset7, Shift};
use crate::encode::{self, EncodedInst};
use crate::regs::{GprOrSp, GprOrXzr};

use super::parse::*;
use super::{AsmError, AsmReloc, AsmRelocKind, PatchKind, PendingPatch};

pub(super) fn assemble_inst(
    line: usize,
    s: &str,
    bytes: &mut Vec<u8>,
    relocs: &mut Vec<AsmReloc>,
    patches: &mut Vec<PendingPatch>,
) -> Result<(), AsmError> {
    let (mnem_raw, rest) = match s.find(|c: char| c.is_whitespace()) {
        Some(pos) => (&s[..pos], s[pos..].trim()),
        None => (s, ""),
    };
    let mnem = mnem_raw.to_ascii_lowercase();
    let ops = split_operands(rest);

    let req_reg = |i: usize| -> Result<RegKind, AsmError> {
        let tok = ops.get(i).copied().ok_or_else(|| AsmError::new(line, format!("missing operand {i} for `{mnem}`")))?;
        parse_reg(tok).ok_or_else(|| AsmError::new(line, format!("invalid register `{tok}`")))
    };
    let req_xzr = |i: usize| -> Result<(GprOrXzr, bool), AsmError> {
        let r = req_reg(i)?;
        let g = r.as_gpr_or_xzr().ok_or_else(|| AsmError::new(line, format!("SP not allowed in operand {i} of `{mnem}`")))?;
        Ok((g, r.is_32()))
    };
    let req_sp = |i: usize| -> Result<(GprOrSp, bool), AsmError> {
        let r = req_reg(i)?;
        let g = r.as_gpr_or_sp().ok_or_else(|| AsmError::new(line, format!("XZR not allowed in operand {i} of `{mnem}`")))?;
        Ok((g, r.is_32()))
    };

    if let Some(r) = super::simd::assemble_simd(line, &mnem, &ops, bytes) {
        return r;
    }

    // Conditional branch `b.<cond> label` / `b<cond> label`:
    if let Some(cc_str) = mnem.strip_prefix("b.") {
        let cc = parse_cond(cc_str).ok_or_else(|| AsmError::new(line, format!("unknown cond `{cc_str}`")))?;
        let target = ops.first().copied().ok_or_else(|| AsmError::new(line, "missing branch target"))?;
        let off = bytes.len();
        emit_w(bytes, encode::b_cond_rel19(cc, 0));
        push_branch_patch(line, off, PatchKind::BCond19, target, patches);
        return Ok(());
    }

    match mnem.as_str() {
        "nop" => emit_w(bytes, encode::nop()),
        "yield" => emit_w(bytes, encode::yield_inst()),
        "clrex" => emit_w(bytes, encode::clrex()),
        "isb" => emit_w(bytes, EncodedInst(0xD503_3FDF)),
        "dsb" => emit_w(bytes, EncodedInst(0xD503_3F9F)),
        "dmb" => {
            let opt = ops.first().copied().unwrap_or("ish").to_ascii_lowercase();
            if opt == "ishld" {
                emit_w(bytes, encode::dmb_ishld());
            } else {
                emit_w(bytes, encode::dmb_ish());
            }
        }
        "ret" => {
            if let Some(tok) = ops.first() {
                let r = parse_reg(tok)
                    .and_then(RegKind::as_gpr)
                    .ok_or_else(|| AsmError::new(line, format!("invalid ret reg `{tok}`")))?;
                emit_w(bytes, encode::ret(r));
            } else {
                emit_w(bytes, encode::ret_lr());
            }
        }
        "brk" => {
            let imm = ops.first().and_then(|x| parse_int(x)).unwrap_or(0) as u16;
            emit_w(bytes, encode::brk(imm));
        }
        "svc" => {
            let imm = ops.first().and_then(|x| parse_int(x)).unwrap_or(0) as u16;
            emit_w(bytes, encode::svc(imm));
        }
        "mrs" => {
            let (rt, _) = req_xzr(0)?;
            let sys = ops.get(1).copied().unwrap_or("").to_ascii_lowercase();
            let enc: u32 = match sys.as_str() {
                "cntvct_el0" => 0xD53B_E040,
                "cntfrq_el0" => 0xD53B_E000,
                "tpidr_el0" => 0xD53B_D040,
                "tpidrro_el0" => 0xD53B_D060,
                "nzcv" => 0xD53B_4200,
                "fpcr" => 0xD53B_4400,
                "fpsr" => 0xD53B_4420,
                _ => return Err(AsmError::new(line, format!("unsupported sysreg `{sys}` in `mrs`"))),
            };
            emit_w(bytes, EncodedInst(enc | (rt.hw_id5() as u32)));
        }
        "msr" => {
            let sys = ops.first().copied().unwrap_or("").to_ascii_lowercase();
            let (rt, _) = req_xzr(1)?;
            let enc: u32 = match sys.as_str() {
                "tpidr_el0" => 0xD51B_D040,
                "nzcv" => 0xD51B_4200,
                "fpcr" => 0xD51B_4400,
                "fpsr" => 0xD51B_4420,
                _ => return Err(AsmError::new(line, format!("unsupported sysreg `{sys}` in `msr`"))),
            };
            emit_w(bytes, EncodedInst(enc | (rt.hw_id5() as u32)));
        }
        "mov" => {
            let rd = req_reg(0)?;
            let rhs = ops.get(1).copied().ok_or_else(|| AsmError::new(line, "missing rhs for `mov`"))?;
            if let Some(rm) = parse_reg(rhs) {
                if matches!(rd, RegKind::Sp | RegKind::Wsp) {
                    let g = rm.as_gpr().ok_or_else(|| AsmError::new(line, "invalid src for `mov sp, ...`"))?;
                    emit_w(bytes, encode::add64_imm(GprOrSp::Sp, GprOrSp::Gpr(g), 0, false));
                } else if matches!(rm, RegKind::Sp | RegKind::Wsp) {
                    let g = rd.as_gpr().ok_or_else(|| AsmError::new(line, "invalid dst for `mov ..., sp`"))?;
                    emit_w(bytes, encode::mov_gpr_sp(g));
                } else {
                    let d = rd.as_gpr_or_xzr().unwrap();
                    let s = rm.as_gpr_or_xzr().unwrap();
                    if rd.is_32() {
                        emit_w(bytes, encode::orr32_shifted(d, GprOrXzr::Xzr, s, Shift::NONE));
                    } else {
                        emit_w(bytes, encode::orr64_shifted(d, GprOrXzr::Xzr, s, Shift::NONE));
                    }
                }
            } else {
                let imm = parse_u64(line, rhs)?;
                let d = rd.as_gpr_or_xzr().ok_or_else(|| AsmError::new(line, "cannot mov imm into sp"))?;
                emit_mov_imm(bytes, d, rd.is_32(), imm);
            }
        }
        "movz" | "movk" | "movn" => {
            let (rd, is32) = req_xzr(0)?;
            let imm16 = parse_u64(line, ops.get(1).copied().unwrap_or("0"))? as u16;
            let shift_bits = ops
                .get(2)
                .and_then(|s| s.split_whitespace().nth(1))
                .and_then(parse_int)
                .unwrap_or(0) as u8;
            let hw = shift_bits / 16;
            let inst = match mnem.as_str() {
                "movz" => maybe32(encode::movz64(rd, imm16, hw), is32),
                "movk" => maybe32(encode::movk64(rd, imm16, hw), is32),
                _ => maybe32(encode::movn64(rd, imm16, hw), is32),
            };
            emit_w(bytes, inst);
        }
        "mvn" => {
            let (rd, is32) = req_xzr(0)?;
            let (rm, _) = req_xzr(1)?;
            emit_w(bytes, maybe32(encode::mvn64(rd, rm), is32));
        }
        "neg" => {
            let (rd, is32) = req_xzr(0)?;
            let (rm, _) = req_xzr(1)?;
            emit_w(
                bytes,
                maybe32(encode::sub64_shifted(rd, GprOrXzr::Xzr, rm, Shift::NONE), is32),
            );
        }
        "add" | "adds" | "sub" | "subs" => {
            let is_sub = mnem.starts_with("sub");
            let sets_flags = mnem.ends_with('s');
            let rhs_tok = ops.get(2).copied().ok_or_else(|| AsmError::new(line, format!("missing rhs for `{mnem}`")))?;
            // Check `:lo12:sym` relocation syntax on `add xd, xn, :lo12:sym`:
            if !is_sub && !sets_flags && (rhs_tok.starts_with(":lo12:") || rhs_tok.ends_with("@PAGEOFF")) {
                let (rd, _) = req_sp(0)?;
                let (rn, _) = req_sp(1)?;
                let sym = rhs_tok
                    .trim_start_matches(":lo12:")
                    .trim_end_matches("@PAGEOFF")
                    .trim();
                let off = bytes.len() as u32;
                emit_w(bytes, encode::add64_imm(rd, rn, 0, false));
                relocs.push(AsmReloc {
                    offset: off,
                    symbol: sym.to_string(),
                    kind: AsmRelocKind::PageOff12Add,
                    addend: 0,
                });
                return Ok(());
            }
            if let Some(rm_reg) = parse_reg(rhs_tok) {
                let (rd, is32) = req_xzr(0)?;
                let (rn, _) = req_xzr(1)?;
                let rm = rm_reg.as_gpr_or_xzr().ok_or_else(|| AsmError::new(line, "invalid rm"))?;
                let sh = parse_shift(ops.get(3).copied());
                let inst = match (is_sub, sets_flags) {
                    (false, false) => maybe32(encode::add64_shifted(rd, rn, rm, sh), is32),
                    (false, true) => maybe32(encode::adds64_shifted(rd, rn, rm, sh), is32),
                    (true, false) => maybe32(encode::sub64_shifted(rd, rn, rm, sh), is32),
                    (true, true) => maybe32(encode::subs64_shifted(rd, rn, rm, sh), is32),
                };
                emit_w(bytes, inst);
            } else {
                let imm = parse_u64(line, rhs_tok)?;
                let shift12 = ops
                    .get(3)
                    .map(|s| s.to_ascii_lowercase().contains("12"))
                    .unwrap_or(false)
                    || (imm > 0xFFF && (imm & 0xFFF) == 0 && (imm >> 12) <= 0xFFF);
                let imm12 = if shift12 && imm > 0xFFF { (imm >> 12) as u16 } else { imm as u16 };
                let (rn, is32) = req_sp(1)?;
                if sets_flags {
                    let (rd, _) = req_xzr(0)?;
                    let inst = if is_sub {
                        maybe32(encode::subs64_imm(rd, rn, imm12, shift12), is32)
                    } else {
                        maybe32(encode::adds64_imm(rd, rn, imm12, shift12), is32)
                    };
                    emit_w(bytes, inst);
                } else {
                    let (rd, _) = req_sp(0)?;
                    let inst = if is_sub {
                        maybe32(encode::sub64_imm(rd, rn, imm12, shift12), is32)
                    } else {
                        maybe32(encode::add64_imm(rd, rn, imm12, shift12), is32)
                    };
                    emit_w(bytes, inst);
                }
            }
        }
        "adc" | "adcs" | "sbc" | "sbcs" => {
            let (rd, _) = req_xzr(0)?;
            let (rn, _) = req_xzr(1)?;
            let (rm, _) = req_xzr(2)?;
            let w = match mnem.as_str() {
                "adcs" => encode::adcs64(rd, rn, rm),
                "sbcs" => encode::sbcs64(rd, rn, rm),
                "adc" => EncodedInst(
                    0x9A00_0000
                        | ((rm.hw_id5() as u32) << 16)
                        | ((rn.hw_id5() as u32) << 5)
                        | (rd.hw_id5() as u32),
                ),
                _ => EncodedInst(
                    0xDA00_0000
                        | ((rm.hw_id5() as u32) << 16)
                        | ((rn.hw_id5() as u32) << 5)
                        | (rd.hw_id5() as u32),
                ),
            };
            emit_w(bytes, w);
        }
        "mul" => {
            let (rd, is32) = req_xzr(0)?;
            let (rn, _) = req_xzr(1)?;
            let (rm, _) = req_xzr(2)?;
            emit_w(bytes, if is32 { encode::mul32(rd, rn, rm) } else { encode::mul64(rd, rn, rm) });
        }
        "madd" | "msub" => {
            let (rd, _) = req_xzr(0)?;
            let (rn, _) = req_xzr(1)?;
            let (rm, _) = req_xzr(2)?;
            let (ra, _) = req_xzr(3)?;
            emit_w(
                bytes,
                if mnem == "madd" {
                    encode::madd64(rd, rn, rm, ra)
                } else {
                    encode::msub64(rd, rn, rm, ra)
                },
            );
        }
        "smulh" => {
            let (rd, _) = req_xzr(0)?;
            let (rn, _) = req_xzr(1)?;
            let (rm, _) = req_xzr(2)?;
            emit_w(
                bytes,
                EncodedInst(
                    0x9B40_7C00
                        | ((rm.hw_id5() as u32) << 16)
                        | ((rn.hw_id5() as u32) << 5)
                        | (rd.hw_id5() as u32),
                ),
            );
        }
        "umulh" => {
            let (rd, _) = req_xzr(0)?;
            let (rn, _) = req_xzr(1)?;
            let (rm, _) = req_xzr(2)?;
            emit_w(
                bytes,
                EncodedInst(
                    0x9BC0_7C00
                        | ((rm.hw_id5() as u32) << 16)
                        | ((rn.hw_id5() as u32) << 5)
                        | (rd.hw_id5() as u32),
                ),
            );
        }
        "sdiv" | "udiv" => {
            let (rd, is32) = req_xzr(0)?;
            let (rn, _) = req_xzr(1)?;
            let (rm, _) = req_xzr(2)?;
            let inst = match (mnem.as_str(), is32) {
                ("sdiv", true) => encode::sdiv32(rd, rn, rm),
                ("sdiv", false) => encode::sdiv64(rd, rn, rm),
                (_, true) => encode::udiv32(rd, rn, rm),
                (_, false) => encode::udiv64(rd, rn, rm),
            };
            emit_w(bytes, inst);
        }
        "and" | "ands" | "orr" | "orn" | "eor" | "eon" | "bic" => {
            let (rd, is32) = req_xzr(0)?;
            let (rn, _) = req_xzr(1)?;
            let rhs_tok = ops.get(2).copied().ok_or_else(|| AsmError::new(line, format!("missing rhs for `{mnem}`")))?;
            if let Some(rm_r) = parse_reg(rhs_tok) {
                let rm = rm_r.as_gpr_or_xzr().ok_or_else(|| AsmError::new(line, "invalid rm"))?;
                let sh = parse_shift(ops.get(3).copied());
                let inst = match mnem.as_str() {
                    "and" => maybe32(encode::and64_shifted(rd, rn, rm, sh), is32),
                    "ands" => maybe32(
                        EncodedInst(encode::and64_shifted(rd, rn, rm, sh).word() | 0x6000_0000),
                        is32,
                    ),
                    "orr" => maybe32(encode::orr64_shifted(rd, rn, rm, sh), is32),
                    "eor" => maybe32(encode::eor64_shifted(rd, rn, rm, sh), is32),
                    "bic" => maybe32(encode::bic64(rd, rn, rm), is32),
                    "orn" => maybe32(encode::orn64(rd, rn, rm), is32),
                    "eon" => maybe32(encode::eon64(rd, rn, rm), is32),
                    _ => return Err(AsmError::new(line, format!("unsupported `{mnem}` width"))),
                };
                emit_w(bytes, inst);
            } else {
                let imm = parse_u64(line, rhs_tok)?;
                let limm = LogicalImm::try_encode64(imm)
                    .ok_or_else(|| AsmError::new(line, format!("non-encodable logical imm `{rhs_tok}`")))?;
                let rd_sp = req_sp(0)?.0;
                let inst = match mnem.as_str() {
                    "and" => encode::and64_imm(rd_sp, rn, limm),
                    "orr" => encode::orr64_imm(rd_sp, rn, limm),
                    "eor" => encode::eor64_imm(rd_sp, rn, limm),
                    _ => return Err(AsmError::new(line, format!("immediate not supported for `{mnem}`"))),
                };
                emit_w(bytes, inst);
            }
        }
        "lsl" | "lsr" | "asr" | "ror" => {
            let (rd, is32) = req_xzr(0)?;
            let (rn, _) = req_xzr(1)?;
            let rhs_tok = ops.get(2).copied().ok_or_else(|| AsmError::new(line, format!("missing shift amount for `{mnem}`")))?;
            if let Some(rm_r) = parse_reg(rhs_tok) {
                let rm = rm_r.as_gpr_or_xzr().unwrap();
                let inst = match (mnem.as_str(), is32) {
                    ("lsl", true) => encode::lslv32(rd, rn, rm),
                    ("lsl", false) => encode::lslv64(rd, rn, rm),
                    ("lsr", true) => encode::lsrv32(rd, rn, rm),
                    ("lsr", false) => encode::lsrv64(rd, rn, rm),
                    ("asr", true) => encode::asrv32(rd, rn, rm),
                    ("asr", false) => encode::asrv64(rd, rn, rm),
                    ("ror", true) => encode::rorv32(rd, rn, rm),
                    _ => encode::rorv64(rd, rn, rm),
                };
                emit_w(bytes, inst);
            } else {
                let amt = parse_u64(line, rhs_tok)? as u8;
                let inst = match (mnem.as_str(), is32) {
                    ("lsl", true) => encode::lsl32_imm(rd, rn, amt),
                    ("lsl", false) => encode::lsl64_imm(rd, rn, amt),
                    ("lsr", true) => encode::lsr32_imm(rd, rn, amt),
                    ("lsr", false) => encode::lsr64_imm(rd, rn, amt),
                    ("asr", true) => encode::asr32_imm(rd, rn, amt),
                    ("asr", false) => encode::asr64_imm(rd, rn, amt),
                    _ => return Err(AsmError::new(line, format!("immediate ror unsupported `{s}`"))),
                };
                emit_w(bytes, inst);
            }
        }
        "cmp" | "cmn" => {
            let is_cmn = mnem == "cmn";
            let rhs_tok = ops.get(1).copied().ok_or_else(|| AsmError::new(line, "missing cmp rhs"))?;
            if let Some(rm_r) = parse_reg(rhs_tok) {
                let (rn, is32) = req_xzr(0)?;
                let rm = rm_r.as_gpr_or_xzr().unwrap();
                let sh = parse_shift(ops.get(2).copied());
                let inst = if is_cmn {
                    maybe32(encode::adds64_shifted(GprOrXzr::Xzr, rn, rm, sh), is32)
                } else {
                    maybe32(encode::cmp64_shifted(rn, rm, sh), is32)
                };
                emit_w(bytes, inst);
            } else {
                let (rn, is32) = req_sp(0)?;
                let imm = parse_u64(line, rhs_tok)? as u16;
                let inst = if is_cmn {
                    maybe32(encode::adds64_imm(GprOrXzr::Xzr, rn, imm, false), is32)
                } else {
                    maybe32(encode::cmp64_imm(rn, imm, false), is32)
                };
                emit_w(bytes, inst);
            }
        }
        "tst" => {
            let (rn, is32) = req_xzr(0)?;
            let (rm, _) = req_xzr(1)?;
            emit_w(
                bytes,
                maybe32(
                    EncodedInst(
                        encode::and64_shifted(GprOrXzr::Xzr, rn, rm, Shift::NONE).word()
                            | 0x6000_0000,
                    ),
                    is32,
                ),
            );
        }
        "csel" => {
            let (rd, _) = req_xzr(0)?;
            let (rn, _) = req_xzr(1)?;
            let (rm, _) = req_xzr(2)?;
            let cc = parse_cond(ops.get(3).copied().unwrap_or("eq"))
                .ok_or_else(|| AsmError::new(line, "invalid cond in `csel`"))?;
            emit_w(bytes, encode::csel64(rd, rn, rm, cc));
        }
        "cset" => {
            let (rd, _) = req_xzr(0)?;
            let cc = parse_cond(ops.get(1).copied().unwrap_or("eq"))
                .ok_or_else(|| AsmError::new(line, "invalid cond in `cset`"))?;
            emit_w(bytes, encode::cset64(rd, cc));
        }
        "clz" => {
            let (rd, is32) = req_xzr(0)?;
            let (rn, _) = req_xzr(1)?;
            emit_w(bytes, if is32 { encode::clz32(rd, rn) } else { encode::clz64(rd, rn) });
        }
        "rbit" => {
            let (rd, is32) = req_xzr(0)?;
            let (rn, _) = req_xzr(1)?;
            emit_w(bytes, if is32 { encode::rbit32(rd, rn) } else { encode::rbit64(rd, rn) });
        }
        "rev" => {
            let (rd, is32) = req_xzr(0)?;
            let (rn, _) = req_xzr(1)?;
            emit_w(bytes, if is32 { encode::rev32(rd, rn) } else { encode::rev64(rd, rn) });
        }
        "rev16" => {
            let (rd, _) = req_xzr(0)?;
            let (rn, _) = req_xzr(1)?;
            emit_w(bytes, encode::rev16_32(rd, rn));
        }
        "sxtb" => {
            let (rd, _) = req_xzr(0)?;
            let (rn, _) = req_xzr(1)?;
            emit_w(bytes, encode::sxtb64(rd, rn));
        }
        "sxth" => {
            let (rd, _) = req_xzr(0)?;
            let (rn, _) = req_xzr(1)?;
            emit_w(bytes, encode::sxth64(rd, rn));
        }
        "sxtw" => {
            let (rd, _) = req_xzr(0)?;
            let (rn, _) = req_xzr(1)?;
            emit_w(bytes, encode::sxtw64(rd, rn));
        }
        "uxtb" => {
            let (rd, _) = req_xzr(0)?;
            let (rn, _) = req_xzr(1)?;
            emit_w(bytes, encode::uxtb(rd, rn));
        }
        "uxth" => {
            let (rd, _) = req_xzr(0)?;
            let (rn, _) = req_xzr(1)?;
            emit_w(bytes, encode::uxth(rd, rn));
        }
        "adrp" => {
            let (rd, _) = req_xzr(0)?;
            let sym = ops
                .get(1)
                .copied()
                .ok_or_else(|| AsmError::new(line, "missing symbol for `adrp`"))?
                .trim_end_matches("@PAGE");
            let off = bytes.len() as u32;
            emit_w(bytes, encode::adrp(rd, 0));
            relocs.push(AsmReloc {
                offset: off,
                symbol: sym.to_string(),
                kind: AsmRelocKind::AdrpPage21,
                addend: 0,
            });
        }
        "b" | "bl" => {
            let target = ops.first().copied().ok_or_else(|| AsmError::new(line, "missing branch target"))?;
            let off = bytes.len();
            if mnem == "bl" {
                emit_w(bytes, encode::bl_rel26(0));
                push_branch_patch(line, off, PatchKind::Bl26, target, patches);
            } else {
                emit_w(bytes, encode::b_rel26(0));
                push_branch_patch(line, off, PatchKind::B26, target, patches);
            }
        }
        "br" | "blr" => {
            let r = req_reg(0)?
                .as_gpr()
                .ok_or_else(|| AsmError::new(line, "invalid indirect branch reg"))?;
            emit_w(bytes, if mnem == "blr" { encode::blr(r) } else { encode::br(r) });
        }
        "cbz" | "cbnz" => {
            let (rt, _) = req_xzr(0)?;
            let target = ops.get(1).copied().ok_or_else(|| AsmError::new(line, "missing cbz target"))?;
            let off = bytes.len();
            emit_w(
                bytes,
                if mnem == "cbz" {
                    encode::cbz64_rel19(rt, 0)
                } else {
                    encode::cbnz64_rel19(rt, 0)
                },
            );
            push_branch_patch(line, off, PatchKind::Cbz19, target, patches);
        }
        "tbz" | "tbnz" => {
            let (rt, _) = req_xzr(0)?;
            let bit = parse_u64(line, ops.get(1).copied().unwrap_or("0"))? as u8;
            let target = ops.get(2).copied().ok_or_else(|| AsmError::new(line, "missing tbz target"))?;
            let off = bytes.len();
            emit_w(
                bytes,
                if mnem == "tbz" {
                    encode::tbz_rel14(rt, bit, 0)
                } else {
                    encode::tbnz_rel14(rt, bit, 0)
                },
            );
            push_branch_patch(line, off, PatchKind::Tbz14, target, patches);
        }
        "ldr" | "str" | "ldrb" | "strb" | "ldrh" | "strh" | "ldur" | "stur" => {
            let (rt, is32) = req_xzr(0)?;
            let mem_s = ops.get(1).copied().ok_or_else(|| AsmError::new(line, "missing mem operand"))?;
            let (base, off, pre_idx) = parse_mem_addr(line, mem_s)?;
            if pre_idx || ops.get(2).is_some() {
                return Err(AsmError::new(line, format!("{mnem} with writeback is not supported")));
            }
            let bad = || AsmError::new(line, format!("{mnem} offset {off} out of range"));
            // The scaled unsigned forms take a 12-bit multiple of the access
            // size; the unscaled ones a signed 9-bit byte offset.
            let scaled = |size: i32| -> Option<u16> {
                (off >= 0 && off % size == 0 && off / size <= 0xFFF).then(|| (off / size) as u16)
            };
            let unscaled = || -> Option<i16> { (-256..=255).contains(&off).then_some(off as i16) };
            let size = if is32 { 4 } else { 8 };
            let inst = match mnem.as_str() {
                "ldrb" => encode::ldrb_uimm(rt, base, scaled(1).ok_or_else(bad)?),
                "strb" => encode::strb_uimm(rt, base, scaled(1).ok_or_else(bad)?),
                "ldrh" => encode::ldrh_uimm(rt, base, scaled(2).ok_or_else(bad)?),
                "strh" => encode::strh_uimm(rt, base, scaled(2).ok_or_else(bad)?),
                "ldur" | "stur" => {
                    let o = unscaled().ok_or_else(bad)?;
                    match (mnem.as_str(), is32) {
                        ("ldur", true) => encode::ldur32(rt, base, o),
                        ("ldur", false) => encode::ldur64(rt, base, o),
                        ("stur", true) => encode::stur32(rt, base, o),
                        _ => encode::stur64(rt, base, o),
                    }
                }
                "ldr" => match (scaled(size), is32) {
                    (Some(o), true) => encode::ldr32_uimm(rt, base, o),
                    (Some(o), false) => encode::ldr64_uimm(rt, base, o),
                    (None, true) => encode::ldur32(rt, base, unscaled().ok_or_else(bad)?),
                    (None, false) => encode::ldur64(rt, base, unscaled().ok_or_else(bad)?),
                },
                _ => match (scaled(size), is32) {
                    (Some(o), true) => encode::str32_uimm(rt, base, o),
                    (Some(o), false) => encode::str64_uimm(rt, base, o),
                    (None, true) => encode::stur32(rt, base, unscaled().ok_or_else(bad)?),
                    (None, false) => encode::stur64(rt, base, unscaled().ok_or_else(bad)?),
                },
            };
            emit_w(bytes, inst);
        }
        "ldp" | "stp" => {
            let (rt1, _) = req_xzr(0)?;
            let (rt2, _) = req_xzr(1)?;
            let mem_s = ops.get(2).copied().ok_or_else(|| AsmError::new(line, "missing mem operand"))?;
            let (base, mut off, pre_idx) = parse_mem_addr(line, mem_s)?;
            let post_idx = ops.get(3).is_some();
            if let Some(post_s) = ops.get(3) {
                off = parse_int(post_s).unwrap_or(0) as i32;
            }
            let poff = i16::try_from(off)
                .ok()
                .and_then(PairOffset7::try_new_64)
                .ok_or_else(|| AsmError::new(line, format!("invalid ldp/stp offset {off}")))?;
            let inst = match (mnem.as_str(), pre_idx, post_idx) {
                ("stp", true, _) => encode::stp64_pre(rt1, rt2, base, poff),
                ("stp", _, _) => encode::stp64_offset(rt1, rt2, base, poff),
                ("ldp", _, true) => encode::ldp64_post(rt1, rt2, base, poff),
                _ => encode::ldp64_offset(rt1, rt2, base, poff),
            };
            emit_w(bytes, inst);
        }
        "ldar" | "stlr" | "ldaxr" => {
            let (rt, is32) = req_xzr(0)?;
            let (base, _, _) = parse_mem_addr(line, ops.get(1).copied().unwrap_or("[x0]"))?;
            let inst = match (mnem.as_str(), is32) {
                ("ldar", true) => encode::ldar32(rt, base),
                ("ldar", false) => encode::ldar64(rt, base),
                ("stlr", true) => encode::stlr32(rt, base),
                ("stlr", false) => encode::stlr64(rt, base),
                (_, true) => encode::ldaxr32(rt, base),
                (_, false) => encode::ldaxr64(rt, base),
            };
            emit_w(bytes, inst);
        }
        "stlxr" => {
            let (rs, _) = req_xzr(0)?;
            let (rt, is32) = req_xzr(1)?;
            let (base, _, _) = parse_mem_addr(line, ops.get(2).copied().unwrap_or("[x0]"))?;
            emit_w(bytes, if is32 { encode::stlxr32(rs, rt, base) } else { encode::stlxr64(rs, rt, base) });
        }
        "ldaxp" => {
            let (rt1, _) = req_xzr(0)?;
            let (rt2, _) = req_xzr(1)?;
            let (base, _, _) = parse_mem_addr(line, ops.get(2).copied().unwrap_or("[x0]"))?;
            emit_w(bytes, encode::ldaxp64(rt1, rt2, base));
        }
        "stlxp" => {
            let (rs, _) = req_xzr(0)?;
            let (rt1, _) = req_xzr(1)?;
            let (rt2, _) = req_xzr(2)?;
            let (base, _, _) = parse_mem_addr(line, ops.get(3).copied().unwrap_or("[x0]"))?;
            emit_w(bytes, encode::stlxp64(rs, rt1, rt2, base));
        }
        "caspal" => {
            let (rs, _) = req_xzr(0)?;
            let (rt, _) = req_xzr(2)?;
            let (base, _, _) = parse_mem_addr(line, ops.get(4).copied().unwrap_or("[x0]"))?;
            emit_w(bytes, encode::lse_caspal64(rs, rt, base));
        }
        "fadd" | "fsub" | "fmul" | "fdiv" => {
            let (vd, k) = parse_vec_reg(ops.first().copied().unwrap_or(""))
                .ok_or_else(|| AsmError::new(line, "invalid fp dst reg"))?;
            let (vn, _) = parse_vec_reg(ops.get(1).copied().unwrap_or(""))
                .ok_or_else(|| AsmError::new(line, "invalid fp src1 reg"))?;
            let (vm, _) = parse_vec_reg(ops.get(2).copied().unwrap_or(""))
                .ok_or_else(|| AsmError::new(line, "invalid fp src2 reg"))?;
            let is_f32 = k == 's';
            let inst = match (mnem.as_str(), is_f32) {
                ("fadd", true) => encode::fadd_f32(vd, vn, vm),
                ("fadd", false) => encode::fadd_f64(vd, vn, vm),
                ("fsub", true) => encode::fsub_f32(vd, vn, vm),
                ("fsub", false) => encode::fsub_f64(vd, vn, vm),
                ("fmul", true) => encode::fmul_f32(vd, vn, vm),
                ("fmul", false) => encode::fmul_f64(vd, vn, vm),
                (_, true) => encode::fdiv_f32(vd, vn, vm),
                (_, false) => encode::fdiv_f64(vd, vn, vm),
            };
            emit_w(bytes, inst);
        }
        "fsqrt" | "fneg" | "fabs" => {
            let (vd, k) = parse_vec_reg(ops.first().copied().unwrap_or(""))
                .ok_or_else(|| AsmError::new(line, "invalid fp dst reg"))?;
            let (vn, _) = parse_vec_reg(ops.get(1).copied().unwrap_or(""))
                .ok_or_else(|| AsmError::new(line, "invalid fp src reg"))?;
            let is_f32 = k == 's';
            let inst = match (mnem.as_str(), is_f32) {
                ("fsqrt", true) => encode::fsqrt_f32(vd, vn),
                ("fsqrt", false) => encode::fsqrt_f64(vd, vn),
                ("fneg", true) => encode::fneg_f32(vd, vn),
                ("fneg", false) => encode::fneg_f64(vd, vn),
                (_, true) => encode::fabs_f32(vd, vn),
                (_, false) => encode::fabs_f64(vd, vn),
            };
            emit_w(bytes, inst);
        }
        "fmov" => {
            let dst_s = ops.first().copied().unwrap_or("");
            let src_s = ops.get(1).copied().unwrap_or("");
            match (parse_vec_reg(dst_s), parse_vec_reg(src_s)) {
                (Some((vd, k)), Some((vn, _))) => {
                    emit_w(bytes, if k == 's' { encode::fmov_f32_rr(vd, vn) } else { encode::fmov_f64_rr(vd, vn) });
                }
                (Some((vd, _)), None) => {
                    let (rn, _) = req_xzr(1)?;
                    emit_w(bytes, encode::fmov_f64_x64(vd, rn));
                }
                (None, Some((vn, _))) => {
                    let (rd, _) = req_xzr(0)?;
                    emit_w(bytes, encode::fmov_x64_f64(rd, vn));
                }
                _ => return Err(AsmError::new(line, format!("invalid fmov operands `{s}`"))),
            }
        }
        _ => return Err(AsmError::new(line, format!("unsupported AArch64 instruction `{s}`"))),
    }
    Ok(())
}
