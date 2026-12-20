//! Advanced SIMD and Crypto-extension instructions for the AArch64 textual assembler:
//! 128-bit `q` loads and stores, `aese`/`aesd`/`aesmc`/`aesimc`, `pmull`/`pmull2`,
//! vector bitwise ops, `ext`, byte reversals, `add`, `dup`, `movi` and lane moves.
//!
//! [`assemble_simd`] returns `None` when the statement is not a vector form, so the
//! scalar matcher in `inst.rs` handles it.

use alloc::format;
use alloc::vec::Vec;

use super::parse::*;
use super::AsmError;
use crate::encode::EncodedInst;

/// A vector register operand: `v3.16b`, `v3.2d`, `v3.d[1]`, or a scalar view (`q3`, `d3`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct VecOp {
    n: u32,
    /// Arrangement (`"16b"`, `"2d"`, `"1q"`…) or element (`"d"`, `"s"`…), lower-case.
    arr: [u8; 3],
    arr_len: u8,
    /// Lane index for `vN.T[i]`.
    lane: Option<u32>,
}

impl VecOp {
    fn arr(&self) -> &str {
        core::str::from_utf8(&self.arr[..self.arr_len as usize]).unwrap_or("")
    }
}

fn parse_vec(s: &str) -> Option<VecOp> {
    let low = s.trim();
    let rest = low.strip_prefix('v').or_else(|| low.strip_prefix('V'))?;
    let (num, tail) = match rest.find('.') {
        Some(p) => (&rest[..p], &rest[p + 1..]),
        None => return None,
    };
    let n: u32 = num.parse().ok()?;
    if n >= 32 {
        return None;
    }
    let (arr_s, lane) = match tail.find('[') {
        Some(p) => {
            let idx = tail[p + 1..].strip_suffix(']')?.trim().parse().ok()?;
            (&tail[..p], Some(idx))
        }
        None => (tail, None),
    };
    let arr_s = arr_s.trim();
    if arr_s.is_empty() || arr_s.len() > 3 {
        return None;
    }
    let mut arr = [0u8; 3];
    for (i, b) in arr_s.bytes().enumerate() {
        arr[i] = b.to_ascii_lowercase();
    }
    Some(VecOp { n, arr, arr_len: arr_s.len() as u8, lane })
}

/// `d0`…`d31` (64-bit scalar view of a vector register).
fn parse_d(s: &str) -> Option<u32> {
    let low = s.trim();
    let rest = low.strip_prefix('d').or_else(|| low.strip_prefix('D'))?;
    let n: u32 = rest.parse().ok()?;
    (n < 32).then_some(n)
}

/// `q0`…`q31` (128-bit scalar view of a vector register).
fn parse_q(s: &str) -> Option<u32> {
    let low = s.trim();
    let rest = low.strip_prefix('q').or_else(|| low.strip_prefix('Q'))?;
    let n: u32 = rest.parse().ok()?;
    (n < 32).then_some(n)
}

fn gpr_num(s: &str) -> Option<(u32, bool)> {
    let r = parse_reg(s)?;
    match r {
        RegKind::X(g) => Some((g.hw_id5() as u32, false)),
        RegKind::W(g) => Some((g.hw_id5() as u32, true)),
        RegKind::Xzr => Some((31, false)),
        RegKind::Wzr => Some((31, true)),
        _ => None,
    }
}

fn base_num(s: &str) -> Option<u32> {
    match parse_reg(s)? {
        RegKind::X(g) => Some(g.hw_id5() as u32),
        RegKind::Sp => Some(31),
        _ => None,
    }
}

fn imm(s: &str) -> Option<i64> {
    parse_int(s)
}

/// Assembles `mnem ops` if it is one of the supported vector forms.
pub(super) fn assemble_simd(line: usize, mnem: &str, ops: &[&str], bytes: &mut Vec<u8>) -> Option<Result<(), AsmError>> {
    let first_is_vec = ops.first().is_some_and(|o| parse_vec(o).is_some());
    let first_is_q = ops.first().is_some_and(|o| parse_q(o).is_some());
    let first_is_d = ops.first().is_some_and(|o| parse_d(o).is_some());
    let any_vec = ops.iter().any(|o| parse_vec(o).is_some());
    let err = |msg: alloc::string::String| Some(Err(AsmError::new(line, msg)));
    let emit = |bytes: &mut Vec<u8>, w: u32| {
        emit_w(bytes, EncodedInst(w));
        Some(Ok(()))
    };
    let v = |i: usize| -> Option<VecOp> { ops.get(i).and_then(|o| parse_vec(o)) };

    match mnem {
        "ldr" | "str" if first_is_q => {
            let t = parse_q(ops[0]).unwrap();
            let Some(mem) = ops.get(1) else { return err(format!("missing memory operand for `{mnem}`")) };
            let core = mem.trim();
            let pre = core.ends_with('!');
            let inner = core.trim_end_matches('!').trim();
            let Some(inner) = inner.strip_prefix('[').and_then(|x| x.strip_suffix(']')) else {
                return err(format!("expected `[xN, #imm]`, got `{mem}`"));
            };
            let mut parts = inner.split(',');
            let Some(n) = base_num(parts.next().unwrap_or("")) else { return err(format!("bad base register in `{mem}`")) };
            let off = parts.next().and_then(imm).unwrap_or(0);
            let load = mnem == "ldr";
            if let Some(post) = ops.get(2) {
                let Some(p) = imm(post) else { return err(format!("bad post-index `{post}`")) };
                if !(-256..=255).contains(&p) {
                    return err(format!("post-index {p} out of range"));
                }
                let base = if load { 0x3CC0_0400 } else { 0x3C80_0400 };
                return emit(bytes, base | (((p as u32) & 0x1FF) << 12) | (n << 5) | t);
            }
            if pre {
                if !(-256..=255).contains(&off) {
                    return err(format!("pre-index {off} out of range"));
                }
                let base = if load { 0x3CC0_0C00 } else { 0x3C80_0C00 };
                return emit(bytes, base | (((off as u32) & 0x1FF) << 12) | (n << 5) | t);
            }
            if off >= 0 && off % 16 == 0 && off / 16 <= 0xFFF {
                let base = if load { 0x3DC0_0000 } else { 0x3D80_0000 };
                return emit(bytes, base | (((off / 16) as u32) << 10) | (n << 5) | t);
            }
            if (-256..=255).contains(&off) {
                // ldur/stur q
                let base = if load { 0x3CC0_0000 } else { 0x3C80_0000 };
                return emit(bytes, base | (((off as u32) & 0x1FF) << 12) | (n << 5) | t);
            }
            err(format!("offset {off} out of range for `{mnem} q`"))
        }
        "ldr" | "str" if first_is_d => {
            let t = parse_d(ops[0]).unwrap();
            let Some(mem) = ops.get(1) else { return err(format!("missing memory operand for `{mnem}`")) };
            let core = mem.trim();
            if core.ends_with('!') {
                return err(format!("pre-index `{mnem} d` isn't supported"));
            }
            let Some(inner) = core.strip_prefix('[').and_then(|x| x.strip_suffix(']')) else {
                return err(format!("expected `[xN, #imm]`, got `{mem}`"));
            };
            let mut parts = inner.split(',');
            let Some(n) = base_num(parts.next().unwrap_or("")) else { return err(format!("bad base register in `{mem}`")) };
            let off = parts.next().and_then(imm).unwrap_or(0);
            let load = mnem == "ldr";
            if let Some(post) = ops.get(2) {
                let Some(p) = imm(post) else { return err(format!("bad post-index `{post}`")) };
                if !(-256..=255).contains(&p) {
                    return err(format!("post-index {p} out of range"));
                }
                let base = if load { 0xFC40_0400 } else { 0xFC00_0400 };
                return emit(bytes, base | (((p as u32) & 0x1FF) << 12) | (n << 5) | t);
            }
            if off >= 0 && off % 8 == 0 && off / 8 <= 0xFFF {
                let base = if load { 0xFD40_0000 } else { 0xFD00_0000 };
                return emit(bytes, base | (((off / 8) as u32) << 10) | (n << 5) | t);
            }
            if (-256..=255).contains(&off) {
                let base = if load { 0xFC40_0000 } else { 0xFC00_0000 };
                return emit(bytes, base | (((off as u32) & 0x1FF) << 12) | (n << 5) | t);
            }
            err(format!("offset {off} out of range for `{mnem} d`"))
        }
        // SHA-256 / SHA-512 (FEAT_SHA256, FEAT_SHA512): `sha256h q0, q1, v2.4s`, `sha256su0 v0.4s, v1.4s`…
        "sha256h" | "sha256h2" | "sha512h" | "sha512h2" if first_is_q => {
            let (Some(d), Some(n), Some(m)) = (parse_q(ops[0]), ops.get(1).and_then(|o| parse_q(o)), v(2)) else {
                return err(format!("`{mnem}` takes qD, qN, vM"))
            };
            let base = match mnem {
                "sha256h" => 0x5E00_4000,
                "sha256h2" => 0x5E00_5000,
                "sha512h" => 0xCE60_8000,
                _ => 0xCE60_8400,
            };
            emit(bytes, base | (m.n << 16) | (n << 5) | d)
        }
        "sha256su0" | "sha512su0" if first_is_vec => {
            let (Some(d), Some(n)) = (v(0), v(1)) else { return err(format!("`{mnem}` takes two vector registers")) };
            let base = if mnem == "sha256su0" { 0x5E28_2800 } else { 0xCEC0_8000 };
            emit(bytes, base | (n.n << 5) | d.n)
        }
        "sha256su1" | "sha512su1" | "rax1" if first_is_vec => {
            let (Some(d), Some(n), Some(m)) = (v(0), v(1), v(2)) else { return err(format!("`{mnem}` takes three vector registers")) };
            let base = match mnem {
                "sha256su1" => 0x5E00_6000,
                "sha512su1" => 0xCE60_8800,
                _ => 0xCE60_8C00,
            };
            emit(bytes, base | (m.n << 16) | (n.n << 5) | d.n)
        }
        // SHA-3 (FEAT_SHA3): `eor3`/`bcax vD.16b, vN.16b, vM.16b, vA.16b`, `xar vD.2d, vN.2d, vM.2d, #imm`.
        "eor3" | "bcax" if first_is_vec => {
            let (Some(d), Some(n), Some(m), Some(a)) = (v(0), v(1), v(2), v(3)) else {
                return err(format!("`{mnem}` takes four vector registers"))
            };
            let base = if mnem == "eor3" { 0xCE00_0000 } else { 0xCE20_0000 };
            emit(bytes, base | (m.n << 16) | (a.n << 10) | (n.n << 5) | d.n)
        }
        "xar" if first_is_vec => {
            let (Some(d), Some(n), Some(m)) = (v(0), v(1), v(2)) else { return err("`xar` takes three vector registers".into()) };
            let Some(i) = ops.get(3).and_then(|s| imm(s)) else { return err("`xar` needs a rotate amount".into()) };
            if !(0..64).contains(&i) {
                return err(format!("`xar` rotate {i} out of range"));
            }
            emit(bytes, 0xCE80_0000 | (m.n << 16) | ((i as u32) << 10) | (n.n << 5) | d.n)
        }
        "aese" | "aesd" | "aesmc" | "aesimc" if first_is_vec => {
            let (Some(d), Some(n)) = (v(0), v(1)) else { return err(format!("`{mnem}` takes vD.16b, vN.16b")) };
            let base = match mnem {
                "aese" => 0x4E28_4800,
                "aesd" => 0x4E28_5800,
                "aesmc" => 0x4E28_6800,
                _ => 0x4E28_7800,
            };
            emit(bytes, base | (n.n << 5) | d.n)
        }
        "pmull" | "pmull2" if first_is_vec => {
            let (Some(d), Some(n), Some(m)) = (v(0), v(1), v(2)) else { return err(format!("`{mnem}` takes three vector registers")) };
            let q = if mnem == "pmull2" { 1 << 30 } else { 0 };
            let size = match d.arr() {
                "1q" => 3u32 << 22,
                "8h" => 0,
                other => return err(format!("unsupported `{mnem}` arrangement `{other}`")),
            };
            emit(bytes, 0x0E20_E000 | q | size | (m.n << 16) | (n.n << 5) | d.n)
        }
        "eor" | "and" | "orr" | "bic" | "orn" | "bsl" | "bit" | "bif" if first_is_vec => {
            let (Some(d), Some(n), Some(m)) = (v(0), v(1), v(2)) else { return err(format!("`{mnem}` takes three vector registers")) };
            let q = if d.arr() == "16b" { 1 << 30 } else { 0 };
            let base = match mnem {
                "and" => 0x0E20_1C00,
                "bic" => 0x0E60_1C00,
                "orr" => 0x0EA0_1C00,
                "orn" => 0x0EE0_1C00,
                "eor" => 0x2E20_1C00,
                "bsl" => 0x2E60_1C00,
                "bit" => 0x2EA0_1C00,
                _ => 0x2EE0_1C00,
            };
            emit(bytes, base | q | (m.n << 16) | (n.n << 5) | d.n)
        }
        "ext" if first_is_vec => {
            let (Some(d), Some(n), Some(m)) = (v(0), v(1), v(2)) else { return err("`ext` takes three vector registers".into()) };
            let Some(i) = ops.get(3).and_then(|s| imm(s)) else { return err("`ext` needs an index".into()) };
            let q = if d.arr() == "16b" { 1 << 30 } else { 0 };
            if !(0..16).contains(&i) {
                return err(format!("`ext` index {i} out of range"));
            }
            emit(bytes, 0x2E00_0000 | q | (m.n << 16) | ((i as u32) << 11) | (n.n << 5) | d.n)
        }
        "rev64" | "rev32" | "rev16" | "rbit" | "not" | "mvn" | "cnt" if first_is_vec => {
            let (Some(d), Some(n)) = (v(0), v(1)) else { return err(format!("`{mnem}` takes two vector registers")) };
            let q = if d.arr() == "16b" || d.arr() == "8h" || d.arr() == "4s" { 1 << 30 } else { 0 };
            let size = match d.arr() {
                "16b" | "8b" => 0u32,
                "8h" | "4h" => 1 << 22,
                "4s" | "2s" => 2 << 22,
                other => return err(format!("unsupported `{mnem}` arrangement `{other}`")),
            };
            let base = match mnem {
                "rev64" => 0x0E20_0800 | size,
                "rev32" => 0x2E20_0800 | size,
                "rev16" => 0x0E20_1800 | size,
                "rbit" => 0x2E60_5800,
                "cnt" => 0x0E20_5800,
                _ => 0x2E20_5800,
            };
            emit(bytes, base | q | (n.n << 5) | d.n)
        }
        "add" | "sub" if first_is_vec => {
            let (Some(d), Some(n), Some(m)) = (v(0), v(1), v(2)) else { return err(format!("`{mnem}` takes three vector registers")) };
            let (q, size) = match d.arr() {
                "16b" => (1u32, 0u32),
                "8b" => (0, 0),
                "8h" => (1, 1),
                "4h" => (0, 1),
                "4s" => (1, 2),
                "2s" => (0, 2),
                "2d" => (1, 3),
                other => return err(format!("unsupported `{mnem}` arrangement `{other}`")),
            };
            let base = if mnem == "add" { 0x0E20_8400 } else { 0x2E20_8400 };
            emit(bytes, base | (q << 30) | (size << 22) | (m.n << 16) | (n.n << 5) | d.n)
        }
        "shl" | "ushr" | "sshr" if first_is_vec => {
            let (Some(d), Some(n)) = (v(0), v(1)) else { return err(format!("`{mnem}` takes two vector registers")) };
            let Some(sh) = ops.get(2).and_then(|s| imm(s)) else { return err(format!("`{mnem}` needs a shift")) };
            let (q, esize) = match d.arr() {
                "16b" => (1u32, 8i64),
                "8b" => (0, 8),
                "8h" => (1, 16),
                "4h" => (0, 16),
                "4s" => (1, 32),
                "2s" => (0, 32),
                "2d" => (1, 64),
                other => return err(format!("unsupported `{mnem}` arrangement `{other}`")),
            };
            let immhb = if mnem == "shl" {
                if !(0..esize).contains(&sh) {
                    return err(format!("shift {sh} out of range"));
                }
                (esize + sh) as u32
            } else {
                if !(1..=esize).contains(&sh) {
                    return err(format!("shift {sh} out of range"));
                }
                (2 * esize - sh) as u32
            };
            let base = match mnem {
                "shl" => 0x0F00_5400,
                "ushr" => 0x2F00_0400,
                _ => 0x0F00_0400,
            };
            emit(bytes, base | (q << 30) | (immhb << 16) | (n.n << 5) | d.n)
        }
        "dup" if first_is_vec => {
            let d = v(0).unwrap();
            let Some(src) = ops.get(1) else { return err("`dup` needs a source".into()) };
            let (q, imm5) = match d.arr() {
                "16b" => (1u32, 0b00001u32),
                "8b" => (0, 0b00001),
                "8h" => (1, 0b00010),
                "4h" => (0, 0b00010),
                "4s" => (1, 0b00100),
                "2s" => (0, 0b00100),
                "2d" => (1, 0b01000),
                other => return err(format!("unsupported `dup` arrangement `{other}`")),
            };
            if let Some((r, _)) = gpr_num(src) {
                return emit(bytes, 0x0E00_0C00 | (q << 30) | (imm5 << 16) | (r << 5) | d.n);
            }
            if let Some(s) = parse_vec(src) {
                let Some(i) = s.lane else { return err("`dup` from a vector needs a lane".into()) };
                let shift = imm5.trailing_zeros() + 1;
                return emit(bytes, 0x0E00_0400 | (q << 30) | ((imm5 | (i << shift)) << 16) | (s.n << 5) | d.n);
            }
            err(format!("bad `dup` source `{src}`"))
        }
        "movi" if first_is_vec => {
            let d = v(0).unwrap();
            let Some(i) = ops.get(1).and_then(|s| imm(s)) else { return err("`movi` needs an immediate".into()) };
            match d.arr() {
                "16b" | "8b" => {
                    if !(0..=255).contains(&i) {
                        return err(format!("`movi` immediate {i} out of range"));
                    }
                    let q = if d.arr() == "16b" { 1u32 << 30 } else { 0 };
                    let i = i as u32;
                    emit(bytes, 0x0F00_E400 | q | ((i >> 5) << 16) | ((i & 0x1F) << 5) | d.n)
                }
                "2d" if i == 0 => emit(bytes, 0x6F00_E400 | d.n),
                other => err(format!("unsupported `movi` form `{other}`")),
            }
        }
        "mov" | "ins" | "umov" if any_vec => {
            let (Some(a), Some(b)) = (ops.first(), ops.get(1)) else { return err(format!("`{mnem}` needs two operands")) };
            let lane_imm5 = |arr: &str, i: u32| -> Option<(u32, u32)> {
                // (imm5, index shift)
                match arr {
                    "b" => Some((0b00001 | (i << 1), 1)),
                    "h" => Some((0b00010 | (i << 2), 2)),
                    "s" => Some((0b00100 | (i << 3), 3)),
                    "d" => Some((0b01000 | (i << 4), 4)),
                    _ => None,
                }
            };
            match (parse_vec(a), parse_vec(b)) {
                (Some(d), Some(n)) if d.lane.is_none() && n.lane.is_none() => {
                    // mov vD.16b, vN.16b == orr vD, vN, vN
                    let q = if d.arr() == "16b" { 1 << 30 } else { 0 };
                    emit(bytes, 0x0EA0_1C00 | q | (n.n << 16) | (n.n << 5) | d.n)
                }
                (Some(d), Some(n)) => {
                    let (Some(di), Some(ni)) = (d.lane, n.lane) else { return err("lane move needs two lanes".into()) };
                    let Some((imm5, sh)) = lane_imm5(d.arr(), di) else { return err("bad lane".into()) };
                    let imm4 = ni << (sh - 1);
                    emit(bytes, 0x6E00_0400 | (imm5 << 16) | (imm4 << 11) | (n.n << 5) | d.n)
                }
                (Some(d), None) => {
                    let Some(i) = d.lane else { return err(format!("`{mnem}` into a vector needs a lane")) };
                    let Some((r, _)) = gpr_num(b) else { return err(format!("bad source `{b}`")) };
                    let Some((imm5, _)) = lane_imm5(d.arr(), i) else { return err("bad lane".into()) };
                    emit(bytes, 0x4E00_1C00 | (imm5 << 16) | (r << 5) | d.n)
                }
                (None, Some(n)) => {
                    let Some(i) = n.lane else { return err(format!("`{mnem}` from a vector needs a lane")) };
                    let Some((r, is32)) = gpr_num(a) else { return err(format!("bad destination `{a}`")) };
                    let Some((imm5, _)) = lane_imm5(n.arr(), i) else { return err("bad lane".into()) };
                    let q = if is32 { 0 } else { 1 << 30 };
                    emit(bytes, 0x0E00_3C00 | q | (imm5 << 16) | (n.n << 5) | r)
                }
                (None, None) => None,
            }
        }
        _ => None,
    }
}
