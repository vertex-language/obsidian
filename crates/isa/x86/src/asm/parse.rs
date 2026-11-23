//! x86-64 Intel & AT&T assembly operand, register, immediate, condition, and memory parsers.

use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::addr::{MemoryOperand, Scale};
use crate::cond::CondCode;
use crate::encode::EncodedInst;
use crate::regs::{Gpr, SimdReg};

use super::PendingPatch;

pub(super) fn emit(bytes: &mut Vec<u8>, inst: EncodedInst) {
    bytes.extend_from_slice(inst.as_slice());
}

pub(super) fn split_operands(rest: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (i, b) in rest.bytes().enumerate() {
        match b {
            b'[' | b'(' => depth += 1,
            b']' | b')' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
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

pub(super) fn parse_int(s: &str) -> Option<i64> {
    let t = s.trim().trim_start_matches('$');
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

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) enum RegWidth {
    B8,
    B16,
    B32,
    B64,
}

pub(super) fn parse_gpr(s: &str) -> Option<(Gpr, RegWidth)> {
    let low = s.trim().trim_start_matches('%').to_ascii_lowercase();
    match low.as_str() {
        "rax" => Some((Gpr::Rax, RegWidth::B64)),
        "rcx" => Some((Gpr::Rcx, RegWidth::B64)),
        "rdx" => Some((Gpr::Rdx, RegWidth::B64)),
        "rbx" => Some((Gpr::Rbx, RegWidth::B64)),
        "rsp" => Some((Gpr::Rsp, RegWidth::B64)),
        "rbp" => Some((Gpr::Rbp, RegWidth::B64)),
        "rsi" => Some((Gpr::Rsi, RegWidth::B64)),
        "rdi" => Some((Gpr::Rdi, RegWidth::B64)),
        "r8"  => Some((Gpr::R8, RegWidth::B64)),
        "r9"  => Some((Gpr::R9, RegWidth::B64)),
        "r10" => Some((Gpr::R10, RegWidth::B64)),
        "r11" => Some((Gpr::R11, RegWidth::B64)),
        "r12" => Some((Gpr::R12, RegWidth::B64)),
        "r13" => Some((Gpr::R13, RegWidth::B64)),
        "r14" => Some((Gpr::R14, RegWidth::B64)),
        "r15" => Some((Gpr::R15, RegWidth::B64)),

        "eax" => Some((Gpr::Rax, RegWidth::B32)),
        "ecx" => Some((Gpr::Rcx, RegWidth::B32)),
        "edx" => Some((Gpr::Rdx, RegWidth::B32)),
        "ebx" => Some((Gpr::Rbx, RegWidth::B32)),
        "esp" => Some((Gpr::Rsp, RegWidth::B32)),
        "ebp" => Some((Gpr::Rbp, RegWidth::B32)),
        "esi" => Some((Gpr::Rsi, RegWidth::B32)),
        "edi" => Some((Gpr::Rdi, RegWidth::B32)),
        "r8d"  => Some((Gpr::R8, RegWidth::B32)),
        "r9d"  => Some((Gpr::R9, RegWidth::B32)),
        "r10d" => Some((Gpr::R10, RegWidth::B32)),
        "r11d" => Some((Gpr::R11, RegWidth::B32)),
        "r12d" => Some((Gpr::R12, RegWidth::B32)),
        "r13d" => Some((Gpr::R13, RegWidth::B32)),
        "r14d" => Some((Gpr::R14, RegWidth::B32)),
        "r15d" => Some((Gpr::R15, RegWidth::B32)),

        "ax" => Some((Gpr::Rax, RegWidth::B16)),
        "cx" => Some((Gpr::Rcx, RegWidth::B16)),
        "dx" => Some((Gpr::Rdx, RegWidth::B16)),
        "bx" => Some((Gpr::Rbx, RegWidth::B16)),
        "sp" => Some((Gpr::Rsp, RegWidth::B16)),
        "bp" => Some((Gpr::Rbp, RegWidth::B16)),
        "si" => Some((Gpr::Rsi, RegWidth::B16)),
        "di" => Some((Gpr::Rdi, RegWidth::B16)),
        "r8w"  => Some((Gpr::R8, RegWidth::B16)),
        "r9w"  => Some((Gpr::R9, RegWidth::B16)),
        "r10w" => Some((Gpr::R10, RegWidth::B16)),
        "r11w" => Some((Gpr::R11, RegWidth::B16)),
        "r12w" => Some((Gpr::R12, RegWidth::B16)),
        "r13w" => Some((Gpr::R13, RegWidth::B16)),
        "r14w" => Some((Gpr::R14, RegWidth::B16)),
        "r15w" => Some((Gpr::R15, RegWidth::B16)),

        "al" => Some((Gpr::Rax, RegWidth::B8)),
        "cl" => Some((Gpr::Rcx, RegWidth::B8)),
        "dl" => Some((Gpr::Rdx, RegWidth::B8)),
        "bl" => Some((Gpr::Rbx, RegWidth::B8)),
        "spl" => Some((Gpr::Rsp, RegWidth::B8)),
        "bpl" => Some((Gpr::Rbp, RegWidth::B8)),
        "sil" => Some((Gpr::Rsi, RegWidth::B8)),
        "dil" => Some((Gpr::Rdi, RegWidth::B8)),
        "r8b"  => Some((Gpr::R8, RegWidth::B8)),
        "r9b"  => Some((Gpr::R9, RegWidth::B8)),
        "r10b" => Some((Gpr::R10, RegWidth::B8)),
        "r11b" => Some((Gpr::R11, RegWidth::B8)),
        "r12b" => Some((Gpr::R12, RegWidth::B8)),
        "r13b" => Some((Gpr::R13, RegWidth::B8)),
        "r14b" => Some((Gpr::R14, RegWidth::B8)),
        "r15b" => Some((Gpr::R15, RegWidth::B8)),
        _ => None,
    }
}

pub(super) fn parse_xmm(s: &str) -> Option<SimdReg> {
    let low = s.trim().trim_start_matches('%').to_ascii_lowercase();
    let rest = low.strip_prefix("xmm")?;
    let n: u8 = rest.parse().ok()?;
    const XMMS: [SimdReg; 16] = [
        SimdReg::V0, SimdReg::V1, SimdReg::V2, SimdReg::V3,
        SimdReg::V4, SimdReg::V5, SimdReg::V6, SimdReg::V7,
        SimdReg::V8, SimdReg::V9, SimdReg::V10, SimdReg::V11,
        SimdReg::V12, SimdReg::V13, SimdReg::V14, SimdReg::V15,
    ];
    XMMS.get(n as usize).copied()
}

pub(super) fn parse_cond(s: &str) -> Option<CondCode> {
    match s {
        "o" => Some(CondCode::O),
        "no" => Some(CondCode::NO),
        "b" | "c" | "nae" => Some(CondCode::B),
        "ae" | "nb" | "nc" => Some(CondCode::AE),
        "e" | "z" => Some(CondCode::E),
        "ne" | "nz" => Some(CondCode::NE),
        "be" | "na" => Some(CondCode::BE),
        "a" | "nbe" => Some(CondCode::A),
        "s" => Some(CondCode::S),
        "ns" => Some(CondCode::NS),
        "p" | "pe" => Some(CondCode::P),
        "np" | "po" => Some(CondCode::NP),
        "l" | "nge" => Some(CondCode::L),
        "ge" | "nl" => Some(CondCode::GE),
        "le" | "ng" => Some(CondCode::LE),
        "g" | "nle" => Some(CondCode::G),
        _ => None,
    }
}

/// Parses an Intel (`[base + idx*scale + disp]` / `qword ptr [rip + sym]`) or AT&T (`disp(%base,%idx,scale)`)
/// memory operand, optionally returning an unresolved RIP-relative symbol name.
pub(super) fn parse_mem(s: &str, att_syntax: bool) -> Option<(MemoryOperand<Gpr>, Option<String>, Option<RegWidth>)> {
    let mut t = s.trim();
    let mut hint_width = None;
    let low = t.to_ascii_lowercase();
    for (pref, w) in [
        ("oword ptr ", RegWidth::B64),
        ("qword ptr ", RegWidth::B64),
        ("dword ptr ", RegWidth::B32),
        ("word ptr ", RegWidth::B16),
        ("byte ptr ", RegWidth::B8),
    ] {
        if low.starts_with(pref) {
            hint_width = Some(w);
            t = t[pref.len()..].trim();
            break;
        }
    }

    if let Some(inner) = t.strip_prefix('[').and_then(|x| x.strip_suffix(']')) {
        return parse_intel_mem_inner(inner, hint_width);
    }
    if att_syntax && t.contains('(') && t.ends_with(')') {
        let lp = t.find('(')?;
        let disp_str = t[..lp].trim();
        let inner = &t[lp + 1..t.len() - 1];
        let parts: Vec<&str> = inner.split(',').map(|x| x.trim()).collect();
        let base_s = parts.first().copied().unwrap_or("");
        if base_s.trim_start_matches('%').eq_ignore_ascii_case("rip") {
            let sym = if disp_str.is_empty() { None } else { Some(disp_str.to_string()) };
            return Some((MemoryOperand::rip_rel(0), sym, hint_width));
        }
        let base = parse_gpr(base_s).map(|(g, _)| g)?;
        let disp = if disp_str.is_empty() { 0 } else { parse_int(disp_str)? as i32 };
        if let Some(idx_s) = parts.get(1).filter(|x| !x.is_empty()) {
            let idx = parse_gpr(idx_s).map(|(g, _)| g)?;
            let scale = match parts.get(2).and_then(|x| parse_int(x)).unwrap_or(1) {
                2 => Scale::S2,
                4 => Scale::S4,
                8 => Scale::S8,
                _ => Scale::S1,
            };
            return Some((MemoryOperand::base_index_disp(base, idx, scale, disp), None, hint_width));
        }
        return Some((MemoryOperand::base_disp(base, disp), None, hint_width));
    }
    None
}

pub(super) fn parse_intel_mem_inner(
    inner: &str,
    hint_width: Option<RegWidth>,
) -> Option<(MemoryOperand<Gpr>, Option<String>, Option<RegWidth>)> {
    // Tokenize signed terms (`+` / `-`):
    let mut terms: Vec<(i32, &str)> = Vec::new();
    let mut sign = 1i32;
    let mut start = 0usize;
    for (i, b) in inner.bytes().enumerate() {
        if b == b'+' || b == b'-' {
            let tok = inner[start..i].trim();
            if !tok.is_empty() {
                terms.push((sign, tok));
            }
            sign = if b == b'-' { -1 } else { 1 };
            start = i + 1;
        }
    }
    let tail = inner[start..].trim();
    if !tail.is_empty() {
        terms.push((sign, tail));
    }

    let mut is_rip = false;
    let mut base: Option<Gpr> = None;
    let mut index: Option<(Gpr, Scale)> = None;
    let mut disp: i32 = 0;
    let mut rip_sym: Option<String> = None;

    for (sgn, tok) in terms {
        if tok.eq_ignore_ascii_case("rip") {
            is_rip = true;
            continue;
        }
        if let Some((lhs, rhs)) = tok.split_once('*') {
            if let (Some((g, _)), Some(sc)) = (parse_gpr(lhs), parse_int(rhs)) {
                let scale = match sc {
                    2 => Scale::S2,
                    4 => Scale::S4,
                    8 => Scale::S8,
                    _ => Scale::S1,
                };
                index = Some((g, scale));
                continue;
            }
        }
        if let Some((g, _)) = parse_gpr(tok) {
            if base.is_none() {
                base = Some(g);
            } else {
                index = Some((g, Scale::S1));
            }
        } else if let Some(imm) = parse_int(tok) {
            disp = disp.wrapping_add(sgn * (imm as i32));
        } else {
            rip_sym = Some(tok.to_string());
        }
    }

    if is_rip {
        return Some((MemoryOperand::rip_rel(disp), rip_sym, hint_width));
    }
    let b = base?;
    if let Some((idx, sc)) = index {
        Some((MemoryOperand::base_index_disp(b, idx, sc, disp), None, hint_width))
    } else {
        Some((MemoryOperand::base_disp(b, disp), None, hint_width))
    }
}

pub(super) fn push_branch_patch(
    line: usize,
    disp32_off: usize,
    next_ip: usize,
    target_str: &str,
    allow_external: bool,
    patches: &mut Vec<PendingPatch>,
) {
    let t = target_str.trim();
    if let Some(num_s) = t.strip_suffix('b').or_else(|| t.strip_suffix('B')) {
        if let Ok(id) = num_s.parse::<u32>() {
            patches.push(PendingPatch {
                line,
                disp32_off,
                next_ip,
                target: t.to_string(),
                numeric_dir: -1,
                numeric_id: id,
                allow_external: false,
            });
            return;
        }
    }
    if let Some(num_s) = t.strip_suffix('f').or_else(|| t.strip_suffix('F')) {
        if let Ok(id) = num_s.parse::<u32>() {
            patches.push(PendingPatch {
                line,
                disp32_off,
                next_ip,
                target: t.to_string(),
                numeric_dir: 1,
                numeric_id: id,
                allow_external: false,
            });
            return;
        }
    }
    patches.push(PendingPatch {
        line,
        disp32_off,
        next_ip,
        target: t.to_string(),
        numeric_dir: 0,
        numeric_id: 0,
        allow_external,
    });
}

pub(super) fn strip_att_suffix(mnem: &str) -> (&str, Option<RegWidth>) {
    // Do not strip suffixes from mnemonics that naturally end in `b`/`w`/`l`/`q` like `sub`, `sbb`, `imul`, `shl`, `rol`, `call`, `bswap`, `cqo`:
    if matches!(
        mnem,
        "sub" | "sbb" | "imul" | "mul" | "shl" | "sal" | "rol" | "call" | "jl" | "jnl" | "jg"
            | "jge" | "jle" | "jb" | "jnb" | "jbe" | "cmovl" | "cmovb" | "cmovg" | "setl"
            | "setb" | "setg" | "cqo" | "cdq" | "cpuid" | "rdtsc" | "syscall"
    ) {
        return (mnem, None);
    }
    if let Some(base) = mnem.strip_suffix('q') {
        return (base, Some(RegWidth::B64));
    }
    if let Some(base) = mnem.strip_suffix('l') {
        if matches!(
            base,
            "mov" | "add" | "sub" | "and" | "or" | "xor" | "cmp" | "test" | "lea" | "push" | "pop"
                | "neg" | "not" | "imul" | "xchg" | "xadd" | "cmpxchg"
        ) {
            return (base, Some(RegWidth::B32));
        }
    }
    if let Some(base) = mnem.strip_suffix('w') {
        if matches!(base, "mov" | "add" | "sub" | "and" | "or" | "xor" | "cmp" | "xchg" | "xadd" | "cmpxchg") {
            return (base, Some(RegWidth::B16));
        }
    }
    if let Some(base) = mnem.strip_suffix('b') {
        if matches!(base, "mov" | "add" | "sub" | "and" | "or" | "xor" | "cmp" | "xchg" | "xadd" | "cmpxchg") {
            return (base, Some(RegWidth::B8));
        }
    }
    (mnem, None)
}

