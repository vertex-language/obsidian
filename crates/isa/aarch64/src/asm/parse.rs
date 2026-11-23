//! AArch64 assembly operand, register, immediate, shift, condition, and addressing parsers.

use alloc::format;
use alloc::string::ToString;
use alloc::vec::Vec;

use crate::addr::Shift;
use crate::cond::CondCode;
use crate::encode::{self, EncodedInst};
use crate::regs::{Gpr, GprOrSp, GprOrXzr, VecReg};

use super::{AsmError, PatchKind, PendingPatch};

pub(super) fn emit_w(bytes: &mut Vec<u8>, inst: EncodedInst) {
    bytes.extend_from_slice(&inst.to_le_bytes());
}

pub(super) fn split_operands(rest: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut bracket_depth = 0usize;
    let mut start = 0usize;
    for (i, b) in rest.bytes().enumerate() {
        match b {
            b'[' => bracket_depth += 1,
            b']' => bracket_depth = bracket_depth.saturating_sub(1),
            b',' if bracket_depth == 0 => {
                out.push(rest[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    if start < rest.len() {
        let tail = rest[start..].trim();
        if !tail.is_empty() {
            out.push(tail);
        }
    }
    out
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) enum RegKind {
    X(Gpr),
    W(Gpr),
    Xzr,
    Wzr,
    Sp,
    Wsp,
}

impl RegKind {
    pub(super) fn is_32(self) -> bool {
        matches!(self, Self::W(_) | Self::Wzr | Self::Wsp)
    }
    pub(super) fn as_gpr_or_xzr(self) -> Option<GprOrXzr> {
        match self {
            Self::X(g) | Self::W(g) => Some(GprOrXzr::Gpr(g)),
            Self::Xzr | Self::Wzr => Some(GprOrXzr::Xzr),
            _ => None,
        }
    }
    pub(super) fn as_gpr_or_sp(self) -> Option<GprOrSp> {
        match self {
            Self::X(g) | Self::W(g) => Some(GprOrSp::Gpr(g)),
            Self::Sp | Self::Wsp => Some(GprOrSp::Sp),
            _ => None,
        }
    }
    pub(super) fn as_gpr(self) -> Option<Gpr> {
        match self {
            Self::X(g) | Self::W(g) => Some(g),
            _ => None,
        }
    }
}

pub(super) fn parse_reg(s: &str) -> Option<RegKind> {
    let low = s.trim().to_ascii_lowercase();
    match low.as_str() {
        "xzr" => return Some(RegKind::Xzr),
        "wzr" => return Some(RegKind::Wzr),
        "sp" => return Some(RegKind::Sp),
        "wsp" => return Some(RegKind::Wsp),
        "fp" => return Some(RegKind::X(Gpr::FP)),
        "lr" => return Some(RegKind::X(Gpr::LR)),
        _ => {}
    }
    if let Some(rest) = low.strip_prefix('x') {
        let n: u8 = rest.parse().ok()?;
        return Gpr::from_hw_id(n).map(RegKind::X);
    }
    if let Some(rest) = low.strip_prefix('w') {
        let n: u8 = rest.parse().ok()?;
        return Gpr::from_hw_id(n).map(RegKind::W);
    }
    None
}

pub(super) fn parse_vec_reg(s: &str) -> Option<(VecReg, char)> {
    let low = s.trim().to_ascii_lowercase();
    let first = low.chars().next()?;
    if matches!(first, 'v' | 'd' | 's' | 'q' | 'h' | 'b') {
        let num_part = low[1..].split('.').next()?;
        let n: u8 = num_part.parse().ok()?;
        if n < 32 {
            // SAFETY-free: construct VecReg via hw_id5 lookup:
            return vec_from_hw_id(n).map(|v| (v, first));
        }
    }
    None
}

pub(super) fn vec_from_hw_id(n: u8) -> Option<VecReg> {
    const ALL: [VecReg; 32] = [
        VecReg::V0, VecReg::V1, VecReg::V2, VecReg::V3, VecReg::V4, VecReg::V5, VecReg::V6, VecReg::V7,
        VecReg::V8, VecReg::V9, VecReg::V10, VecReg::V11, VecReg::V12, VecReg::V13, VecReg::V14, VecReg::V15,
        VecReg::V16, VecReg::V17, VecReg::V18, VecReg::V19, VecReg::V20, VecReg::V21, VecReg::V22, VecReg::V23,
        VecReg::V24, VecReg::V25, VecReg::V26, VecReg::V27, VecReg::V28, VecReg::V29, VecReg::V30, VecReg::V31,
    ];
    ALL.get(n as usize).copied()
}

pub(super) fn parse_int(s: &str) -> Option<i64> {
    let t = s.trim().trim_start_matches('#');
    if let Some(neg) = t.strip_prefix('-') {
        let mag = if let Some(hex) = neg.strip_prefix("0x").or_else(|| neg.strip_prefix("0X")) {
            i64::from_str_radix(hex, 16).ok()?
        } else {
            neg.parse::<i64>().ok()?
        };
        Some(-mag)
    } else if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok().map(|u| u as i64)
    } else if let Some(bin) = t.strip_prefix("0b").or_else(|| t.strip_prefix("0B")) {
        u64::from_str_radix(bin, 2).ok().map(|u| u as i64)
    } else {
        t.parse::<i64>().ok()
    }
}

pub(super) fn parse_u64(line: usize, s: &str) -> Result<u64, AsmError> {
    let t = s.trim().trim_start_matches('#');
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16)
            .map_err(|_| AsmError::new(line, format!("invalid hex literal `{s}`")))
    } else if let Some(v) = parse_int(t) {
        Ok(v as u64)
    } else {
        Err(AsmError::new(line, format!("invalid integer literal `{s}`")))
    }
}

pub(super) fn parse_cond(s: &str) -> Option<CondCode> {
    match s.trim().to_ascii_lowercase().as_str() {
        "eq" => Some(CondCode::EQ),
        "ne" => Some(CondCode::NE),
        "cs" | "hs" => Some(CondCode::CS),
        "cc" | "lo" => Some(CondCode::CC),
        "mi" => Some(CondCode::MI),
        "pl" => Some(CondCode::PL),
        "vs" => Some(CondCode::VS),
        "vc" => Some(CondCode::VC),
        "hi" => Some(CondCode::HI),
        "ls" => Some(CondCode::LS),
        "ge" => Some(CondCode::GE),
        "lt" => Some(CondCode::LT),
        "gt" => Some(CondCode::GT),
        "le" => Some(CondCode::LE),
        "al" => Some(CondCode::AL),
        _ => None,
    }
}

pub(super) fn parse_shift(s: Option<&str>) -> Shift {
    let Some(raw) = s else {
        return Shift::NONE;
    };
    let mut parts = raw.split_whitespace();
    let kind_s = parts.next().unwrap_or("").to_ascii_lowercase();
    let amt = parts.next().and_then(parse_int).unwrap_or(0) as u8;
    match kind_s.as_str() {
        "lsr" => Shift::lsr(amt),
        "asr" => Shift::asr(amt),
        "ror" => Shift::ror(amt),
        _ => Shift::lsl(amt),
    }
}

#[inline]
pub(super) fn maybe32(inst: EncodedInst, is32: bool) -> EncodedInst {
    if is32 {
        EncodedInst(inst.word() & 0x7FFF_FFFF)
    } else {
        inst
    }
}

pub(super) fn push_branch_patch(
    line: usize,
    offset: usize,
    kind: PatchKind,
    target_str: &str,
    patches: &mut Vec<PendingPatch>,
) {
    let t = target_str.trim();
    if let Some(num_s) = t.strip_suffix('b').or_else(|| t.strip_suffix('B')) {
        if let Ok(id) = num_s.parse::<u32>() {
            patches.push(PendingPatch {
                line,
                offset,
                kind,
                target: t.to_string(),
                numeric_dir: -1,
                numeric_id: id,
            });
            return;
        }
    }
    if let Some(num_s) = t.strip_suffix('f').or_else(|| t.strip_suffix('F')) {
        if let Ok(id) = num_s.parse::<u32>() {
            patches.push(PendingPatch {
                line,
                offset,
                kind,
                target: t.to_string(),
                numeric_dir: 1,
                numeric_id: id,
            });
            return;
        }
    }
    patches.push(PendingPatch {
        line,
        offset,
        kind,
        target: t.to_string(),
        numeric_dir: 0,
        numeric_id: 0,
    });
}

pub(super) fn parse_mem_addr(line: usize, s: &str) -> Result<(GprOrSp, i32, bool), AsmError> {
    let t = s.trim();
    let pre_idx = t.ends_with('!');
    let core = t.trim_end_matches('!').trim();
    let inner = core
        .strip_prefix('[')
        .and_then(|x| x.strip_suffix(']'))
        .ok_or_else(|| AsmError::new(line, format!("expected memory operand `[base, #off]`, got `{s}`")))?;
    let mut parts = inner.split(',');
    let base_s = parts.next().unwrap_or("").trim();
    let base = parse_reg(base_s)
        .and_then(RegKind::as_gpr_or_sp)
        .ok_or_else(|| AsmError::new(line, format!("invalid base register `{base_s}`")))?;
    let off = if let Some(off_s) = parts.next() {
        parse_int(off_s.trim()).unwrap_or(0) as i32
    } else {
        0
    };
    Ok((base, off, pre_idx))
}

pub(super) fn emit_mov_imm(bytes: &mut Vec<u8>, rd: GprOrXzr, is32: bool, imm: u64) {
    if is32 {
        let v = imm as u32;
        emit_w(bytes, maybe32(encode::movz64(rd, (v & 0xFFFF) as u16, 0), true));
        if (v >> 16) != 0 {
            emit_w(bytes, maybe32(encode::movk64(rd, (v >> 16) as u16, 1), true));
        }
    } else if imm == 0 {
        emit_w(bytes, encode::movz64(rd, 0, 0));
    } else if (!imm) <= 0xFFFF {
        emit_w(bytes, encode::movn64(rd, (!imm) as u16, 0));
    } else {
        let mut first = true;
        for hw in 0..4u8 {
            let chunk = ((imm >> (hw * 16)) & 0xFFFF) as u16;
            if chunk != 0 {
                if first {
                    emit_w(bytes, encode::movz64(rd, chunk, hw));
                    first = false;
                } else {
                    emit_w(bytes, encode::movk64(rd, chunk, hw));
                }
            }
        }
    }
}

