//! A parser for LLVM's AMDGPU assembly syntax, one instruction at a time.
//!
//! It reads what the printer writes, plus the shorthand `llvm-mc` accepts for it: a missing
//! `_e32` / `_e64` suffix picks the 32-bit form when the operands allow it.

use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::inst::{is_carry, is_carry_out, is_cmpx, is_cndmask, is_mix, Inst, Mods, MAX_OPS};
use crate::op::{Arch, Fmt, Op, OpDesc};
use crate::operand::{code, Operand, INLINE_F32};
use crate::print::{ATOMIC_HINTS, LOAD_HINTS, SCOPES, STORE_HINTS, WAIT_ALU_FIELDS};

/// Why a line didn't parse.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ParseError {
    /// The mnemonic isn't in the opcode table.
    UnknownOp(String),
    /// Syntax this parser doesn't read yet (`hwreg(...)`, DPP, true16 halves…).
    Unsupported(String),
    /// Malformed operands or modifiers.
    Bad(String),
}

fn bad(msg: impl ToString) -> ParseError {
    ParseError::Bad(msg.to_string())
}

fn unsupported(msg: impl ToString) -> ParseError {
    ParseError::Unsupported(msg.to_string())
}

/// Parses one GFX11 instruction in LLVM syntax (`v_add_f32_e32 v5, v1, v2`).
pub fn parse_inst(text: &str) -> Result<Inst, ParseError> {
    parse_inst_for(Arch::Gfx11, text)
}

/// Parses one instruction of `arch` in LLVM syntax.
pub fn parse_inst_for(arch: Arch, text: &str) -> Result<Inst, ParseError> {
    let text = text.trim();
    let (mnemonic, rest) = match text.find(char::is_whitespace) {
        Some(i) => (&text[..i], text[i..].trim()),
        None => (text, ""),
    };
    let (name, forced) = if let Some(n) = mnemonic.strip_suffix("_e32") {
        (n, Some(false))
    } else if let Some(n) = mnemonic.strip_suffix("_e64") {
        (n, Some(true))
    } else {
        (mnemonic, None)
    };
    let op = Op::on(arch, name).ok_or_else(|| ParseError::UnknownOp(mnemonic.to_string()))?;
    let d = op.desc();
    let mut m = Mods::default();

    if name == "s_waitcnt" && rest.contains('(') {
        m.simm = if arch.is_gfx9() { parse_waitcnt_gfx9(rest)? } else { parse_waitcnt(rest)? };
        return Ok(Inst::new(op, &[]).with(m));
    }
    if name.starts_with("s_setreg") {
        return Err(unsupported("hwreg"));
    }
    if name == "s_wait_alu" && rest.contains('(') {
        m.simm = parse_wait_alu(rest)?;
        return Ok(Inst::new(op, &[]).with(m));
    }

    let (operand_texts, modifier_texts) = split_operands(rest)?;
    let mut ops: Vec<Operand> = Vec::new();
    let mut neg_abs: Vec<(bool, bool)> = Vec::new();
    for t in &operand_texts {
        let (o, neg, abs) = parse_operand(t, d.name, arch)?;
        ops.push(o);
        neg_abs.push((neg, abs));
    }

    // Immediates that live in a field rather than an operand slot.
    match d.fmt {
        Fmt::Sopp | Fmt::Sopk => {
            if let Some(v) = ops.last().copied().and_then(imm_value)
                && (d.fmt == Fmt::Sopp || ops.len() > 1 || d.name == "s_version")
            {
                m.simm = v as u16;
                ops.pop();
            }
        }
        Fmt::Smem => {
            if let Some(v) = ops.get(2).copied().and_then(imm_value) {
                m.offset = v as i32;
                ops.truncate(2);
            }
        }
        _ => {}
    }
    if ops.len() > MAX_OPS {
        return Err(bad("too many operands"));
    }

    let mut op_sel_list: Option<Vec<u8>> = None;
    for t in &modifier_texts {
        let t = t.as_str();
        match t {
            "clamp" => m.clamp = true,
            // GFX942's cache bits, kept in GFX9's fields.
            "sc0" if arch.is_gfx9() => m.glc = true,
            "nt" if arch.is_gfx9() => m.slc = true,
            "sc1" if arch.is_gfx9() => m.dlc = true,
            "glc" => m.glc = true,
            "slc" => m.slc = true,
            "dlc" => m.dlc = true,
            "gds" => m.gds = true,
            "mul:2" => m.omod = 1,
            "mul:4" => m.omod = 2,
            "div:2" => m.omod = 3,
            _ => {
                let (key, val) = t.split_once(':').ok_or_else(|| unsupported(t))?;
                match key {
                    "offset" if val.contains('(') => return Err(unsupported(t)),
                    "offset" => m.offset = parse_int(val).ok_or_else(|| bad(t))? as i32,
                    "offset0" => m.offset = parse_int(val).ok_or_else(|| bad(t))? as i32,
                    "scope" => m.scope = SCOPES.iter().position(|s| *s == val).ok_or_else(|| unsupported(t))? as u8,
                    "th" => m.th = parse_th(val).ok_or_else(|| unsupported(t))?,
                    "offset1" => m.offset1 = parse_int(val).ok_or_else(|| bad(t))? as u8,
                    "op_sel" => op_sel_list = Some(parse_bits(val).ok_or_else(|| bad(t))?),
                    "op_sel_hi" => {
                        let bits = parse_bits(val).ok_or_else(|| bad(t))?;
                        let mut hi = if is_mix(d.name) { 0 } else { 7u8 };
                        for (i, b) in bits.iter().enumerate() {
                            hi = hi & !(1 << i) | b << i;
                        }
                        m.op_sel_hi = Some(hi);
                    }
                    "neg_lo" => m.neg = pack(&parse_bits(val).ok_or_else(|| bad(t))?),
                    "neg_hi" => m.neg_hi = pack(&parse_bits(val).ok_or_else(|| bad(t))?),
                    _ => return Err(unsupported(t)),
                }
            }
        }
    }

    let mut inst = Inst::new(op, &ops);
    inst.m = m;
    let ndst = inst.num_dsts();
    for (i, &(neg, abs)) in neg_abs.iter().enumerate() {
        if !(neg || abs) {
            continue;
        }
        if i < ndst || i - ndst >= 3 || (d.fmt == Fmt::Vop3p && !is_mix(d.name)) {
            return Err(bad("modifier on an operand that takes none"));
        }
        inst.m.neg |= u8::from(neg) << (i - ndst);
        if is_mix(d.name) {
            inst.m.neg_hi |= u8::from(abs) << (i - ndst);
        } else {
            inst.m.abs |= u8::from(abs) << (i - ndst);
        }
    }
    if let Some(bits) = op_sel_list {
        inst.m.op_sel = if d.fmt == Fmt::Vop3p {
            pack(&bits)
        } else {
            // VOP3: one bit per source, then the destination's.
            let nsrc = ops.len() - ndst;
            if bits.len() == nsrc + 1 {
                let (srcs, dst) = bits.split_at(nsrc);
                pack(srcs) | dst[0] << 3
            } else {
                pack(&bits)
            }
        };
    }
    inst.e64 = match forced {
        Some(e) => e,
        None => !d.fmt.has_e64() || !(d.has(OpDesc::E32) && fits_e32(&inst)),
    };
    Ok(inst)
}

/// Whether a VOP1 / VOP2 / VOPC instruction can use its 32-bit form, as `llvm-mc` picks it.
pub(crate) fn fits_e32(inst: &Inst) -> bool {
    let m = &inst.m;
    if m.abs | m.neg | m.op_sel != 0 || m.clamp || m.omod != 0 {
        return false;
    }
    let name = inst.op.name();
    let o = &inst.ops;
    let vcc = |op: Operand| matches!(op, Operand::Reg { code: code::VCC_LO, .. });
    let gfx9 = inst.op.arch().is_gfx9();
    match inst.op.fmt() {
        Fmt::Vop2 if is_carry_out(name) => o[0].is_vgpr() && vcc(o[1]) && o[3].is_vgpr() && o[4].is_none(),
        Fmt::Vopc if gfx9 => vcc(o[0]) && o[2].is_vgpr(),
        Fmt::Vop1 => inst.num_ops() == 0 || o[0].is_vgpr() || name == "v_readfirstlane_b32",
        Fmt::Vop2 if is_carry(name) => o[0].is_vgpr() && vcc(o[1]) && o[3].is_vgpr() && vcc(o[4]),
        Fmt::Vop2 if is_cndmask(name) => o[0].is_vgpr() && o[2].is_vgpr() && vcc(o[3]),
        Fmt::Vop2 if crate::inst::is_madmk(name) => o[0].is_vgpr() && o[2].lit().is_some() && o[3].is_vgpr(),
        Fmt::Vop2 if crate::inst::is_madak(name) => o[0].is_vgpr() && o[2].is_vgpr() && o[3].lit().is_some(),
        Fmt::Vop2 => o[0].is_vgpr() && o[2].is_vgpr() && o[3].is_none(),
        Fmt::Vopc if is_cmpx(name) => o[1].is_vgpr(),
        Fmt::Vopc => vcc(o[0]) && o[2].is_vgpr(),
        _ => false,
    }
}

/// Splits `rest` into comma-separated operands and the space-separated modifiers after them.
fn split_operands(rest: &str) -> Result<(Vec<String>, Vec<String>), ParseError> {
    let mut parts = Vec::new();
    let (mut depth, mut start) = (0i32, 0usize);
    for (i, c) in rest.char_indices() {
        match c {
            '[' | '(' => depth += 1,
            ']' | ')' => depth -= 1,
            ',' if depth == 0 => {
                parts.push(rest[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    if depth != 0 {
        return Err(bad("unbalanced brackets"));
    }
    let last = rest[start..].trim();
    let mut operands: Vec<String> = parts.iter().map(|s| s.to_string()).collect();
    let mut modifiers = Vec::new();
    // The last part holds the last operand (if any), then the modifiers.
    let mut toks = split_ws(last).into_iter();
    if let Some(first) = toks.next() {
        if is_modifier(first) {
            modifiers.push(first.to_string());
        } else {
            operands.push(first.to_string());
        }
    }
    modifiers.extend(toks.map(|t| t.to_string()));
    if operands.iter().any(|o| o.is_empty()) {
        return Err(bad("empty operand"));
    }
    Ok((operands, modifiers))
}

/// Splits on whitespace outside brackets (`op_sel:[0, 1]`).
fn split_ws(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let (mut depth, mut start) = (0i32, None);
    for (i, c) in s.char_indices() {
        match c {
            '[' | '(' => depth += 1,
            ']' | ')' => depth -= 1,
            _ => {}
        }
        if c.is_whitespace() && depth == 0 {
            if let Some(st) = start.take() {
                out.push(&s[st..i]);
            }
        } else if start.is_none() {
            start = Some(i);
        }
    }
    if let Some(st) = start {
        out.push(&s[st..]);
    }
    out
}

fn is_modifier(t: &str) -> bool {
    // `offset:4`, `op_sel:[0,1]`: a `:` before any `[`. Register ranges (`v[1:2]`) put the
    // `[` first.
    let colon = t.find(':');
    let bracket = t.find('[');
    matches!(t, "clamp" | "glc" | "slc" | "dlc" | "gds" | "sc0" | "sc1" | "nt")
        || matches!((colon, bracket), (Some(c), None) if c > 0)
        || matches!((colon, bracket), (Some(c), Some(b)) if c < b)
}

/// One operand with its `-` and `|..|` modifiers.
fn parse_operand(t: &str, name: &str, arch: Arch) -> Result<(Operand, bool, bool), ParseError> {
    let mut s = t.trim();
    let mut neg = false;
    let mut abs = false;
    if let Some(inner) = s.strip_prefix("neg(").and_then(|r| r.strip_suffix(')')) {
        neg = true;
        s = inner;
    } else if s.starts_with("-|") || (s.starts_with('-') && !s[1..].starts_with(|c: char| c.is_ascii_digit())) {
        neg = true;
        s = &s[1..];
    }
    if let Some(inner) = s.strip_prefix('|').and_then(|r| r.strip_suffix('|')) {
        abs = true;
        s = inner;
    } else if let Some(inner) = s.strip_prefix("abs(").and_then(|r| r.strip_suffix(')')) {
        abs = true;
        s = inner;
    }
    if neg && s.starts_with(|c: char| c.is_ascii_digit()) {
        // `-|1.0|` and the like: a modifier on a constant.
        let o = parse_plain(s, name, arch)?;
        return Ok((o, true, abs));
    }
    Ok((parse_plain(s, name, arch)?, neg, abs))
}

fn parse_plain(s: &str, name: &str, arch: Arch) -> Result<Operand, ParseError> {
    if let Some(o) = parse_reg(s, arch)? {
        return Ok(o);
    }
    if s == "off" {
        return Ok(Operand::Off);
    }
    if let Some(i) = parse_int(s) {
        if !(-(1i64 << 31)..(1i64 << 32)).contains(&i) {
            return Err(bad(s));
        }
        return Ok(Operand::int(i));
    }
    if let Some(x) = parse_float(s) {
        return Ok(float_operand(x, name));
    }
    Err(unsupported(s))
}

/// A float written in the source: inline when it is one, otherwise a literal in the
/// instruction's float format (`f64` keeps the high dword).
fn float_operand(x: f64, name: &str) -> Operand {
    for (i, c) in INLINE_F32.iter().enumerate() {
        if f64::from(*c) == x {
            return Operand::Const(code::HALF + i as u16);
        }
    }
    if x == 0.0 && x.is_sign_positive() {
        return Operand::Const(code::ZERO);
    }
    if (x - 0.15915494309189532).abs() < 1e-8 {
        return Operand::Const(code::INV_2PI);
    }
    if name.contains("f64") {
        Operand::Lit((x.to_bits() >> 32) as u32)
    } else {
        Operand::Lit((x as f32).to_bits())
    }
}

fn parse_reg(s: &str, arch: Arch) -> Result<Option<Operand>, ParseError> {
    if arch.is_gfx9() {
        let gfx9 = match s {
            "flat_scratch" => Some((102, 2)),
            "flat_scratch_lo" => Some((102, 1)),
            "flat_scratch_hi" => Some((103, 1)),
            "xnack_mask" => Some((104, 2)),
            "xnack_mask_lo" => Some((104, 1)),
            "xnack_mask_hi" => Some((105, 1)),
            "src_vccz" | "vccz" => Some((251, 1)),
            "src_execz" | "execz" => Some((252, 1)),
            "null" => return Err(bad("GFX9 has no `null`")),
            _ => None,
        };
        if let Some((c, count)) = gfx9 {
            return Ok(Some(Operand::Reg { code: c, count }));
        }
    }
    let special = match s {
        "vcc_lo" => Some((code::VCC_LO, 1)),
        "vcc_hi" => Some((code::VCC_HI, 1)),
        "vcc" => Some((code::VCC_LO, 2)),
        "null" => Some((code::NULL, 1)),
        "m0" => Some((code::M0, 1)),
        "exec_lo" => Some((code::EXEC_LO, 1)),
        "exec_hi" => Some((code::EXEC_HI, 1)),
        "exec" => Some((code::EXEC_LO, 2)),
        "src_scc" | "scc" => Some((code::SCC, 1)),
        "src_shared_base" | "shared_base" => Some((code::SHARED_BASE, 2)),
        "src_shared_limit" | "shared_limit" => Some((code::SHARED_LIMIT, 2)),
        "src_private_base" | "private_base" => Some((code::PRIVATE_BASE, 2)),
        "src_private_limit" | "private_limit" => Some((code::PRIVATE_LIMIT, 2)),
        "src_pops_exiting_wave_id" | "pops_exiting_wave_id" => Some((code::POPS_EXITING_WAVE_ID, 1)),
        "src_lds_direct" | "lds_direct" => Some((code::LDS_DIRECT, 1)),
        _ => None,
    };
    if let Some((c, count)) = special {
        return Ok(Some(Operand::Reg { code: c, count }));
    }
    let (base, rest) = if let Some(r) = s.strip_prefix("ttmp") {
        (code::TTMP0, r)
    } else if let Some(r) = s.strip_prefix('s') {
        (0, r)
    } else if let Some(r) = s.strip_prefix('v') {
        (code::VGPR0, r)
    } else {
        return Ok(None);
    };
    let (lo, hi) = if let Some(range) = rest.strip_prefix('[').and_then(|r| r.strip_suffix(']')) {
        let (a, b) = range.split_once(':').ok_or_else(|| bad(s))?;
        (a.trim().parse::<u16>().map_err(|_| bad(s))?, b.trim().parse::<u16>().map_err(|_| bad(s))?)
    } else if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
        let n = rest.parse::<u16>().map_err(|_| bad(s))?;
        (n, n)
    } else if rest.contains('.') {
        return Err(unsupported(s));
    } else {
        return Ok(None);
    };
    let limit = match base {
        code::TTMP0 => 15,
        0 => code::SGPR_MAX,
        _ => 255,
    };
    if hi < lo || hi > limit {
        return Err(bad(s));
    }
    Ok(Some(Operand::Reg { code: base + lo, count: (hi - lo + 1) as u8 }))
}

/// Decimal or `0x` hex, with an optional `-`.
pub(crate) fn parse_int(s: &str) -> Option<i64> {
    let (neg, body) = match s.strip_prefix('-') {
        Some(b) => (true, b),
        None => (false, s),
    };
    let v = if let Some(h) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
        i64::from_str_radix(h, 16).ok()?
    } else if !body.is_empty() && body.bytes().all(|b| b.is_ascii_digit()) {
        body.parse::<i64>().ok()?
    } else {
        return None;
    };
    Some(if neg { -v } else { v })
}

fn parse_float(s: &str) -> Option<f64> {
    if !s.contains(['.', 'e']) {
        return None;
    }
    s.parse::<f64>().ok()
}

/// The integer value of an immediate operand.
fn imm_value(o: Operand) -> Option<i64> {
    match o {
        Operand::Const(c @ 128..=192) => Some(i64::from(c) - 128),
        Operand::Const(c @ 193..=208) => Some(192 - i64::from(c)),
        Operand::Lit(v) => Some(i64::from(v)),
        _ => None,
    }
}

/// `[0,1,1]` -> `[0, 1, 1]`.
fn parse_bits(s: &str) -> Option<Vec<u8>> {
    let inner = s.strip_prefix('[')?.strip_suffix(']')?;
    inner.split(',').map(|b| match b.trim() {
        "0" => Some(0),
        "1" => Some(1),
        _ => None,
    }).collect()
}

fn pack(bits: &[u8]) -> u8 {
    bits.iter().enumerate().fold(0, |acc, (i, b)| acc | b << i)
}

/// `TH_LOAD_NT`, `TH_ATOMIC_RETURN`.
fn parse_th(s: &str) -> Option<u8> {
    if let Some(a) = s.strip_prefix("TH_ATOMIC_") {
        return ATOMIC_HINTS.iter().position(|h| *h == a).map(|i| i as u8);
    }
    if let Some(l) = s.strip_prefix("TH_LOAD_") {
        return if l == "BYPASS" { Some(3) } else { LOAD_HINTS.iter().position(|h| *h == l).map(|i| i as u8) };
    }
    let w = s.strip_prefix("TH_STORE_")?;
    if w == "BYPASS" { Some(3) } else { STORE_HINTS.iter().position(|h| *h == w).map(|i| i as u8) }
}

/// `depctr_va_vcc(0) depctr_sa_sdst(0)`, separated by spaces.
fn parse_wait_alu(s: &str) -> Result<u16, ParseError> {
    // Every field at its maximum (no wait); bits 5 and 6 are unused, and print as 0.
    let mut v = WAIT_ALU_FIELDS.iter().fold(0, |v, f| v | ((1 << f.2) - 1) << f.1);
    for part in s.split_whitespace() {
        let (name, rest) = part.split_once('(').ok_or_else(|| bad(part))?;
        let n = rest.strip_suffix(')').and_then(parse_int).ok_or_else(|| bad(part))?;
        let f = WAIT_ALU_FIELDS.iter().find(|f| name.strip_prefix("depctr_") == Some(f.0)).ok_or_else(|| unsupported(part))?;
        let mask = (1u16 << f.2) - 1;
        if !(0..=i64::from(mask)).contains(&n) {
            return Err(bad(part));
        }
        v = v & !(mask << f.1) | (n as u16) << f.1;
    }
    Ok(v)
}

/// GFX9's `s_waitcnt`: `vmcnt` in bits 3:0 and 15:14, `expcnt` in 6:4, `lgkmcnt` in 11:8.
fn parse_waitcnt_gfx9(s: &str) -> Result<u16, ParseError> {
    let mut v: u16 = 0xcf7f;
    for part in s.split(|c: char| c == '&' || c == ',' || c.is_whitespace()).filter(|p| !p.is_empty()) {
        let (name, rest) = part.split_once('(').ok_or_else(|| bad(part))?;
        let n = parse_int(rest.strip_suffix(')').ok_or_else(|| bad(part))?).ok_or_else(|| bad(part))? as u16;
        match name {
            "vmcnt" if n <= 0x3f => v = v & !0xc00f | n & 0xf | (n >> 4) << 14,
            "expcnt" if n <= 7 => v = v & !0x70 | n << 4,
            "lgkmcnt" if n <= 0xf => v = v & !0xf00 | n << 8,
            "vmcnt" | "expcnt" | "lgkmcnt" => return Err(bad(part)),
            _ => return Err(unsupported(part)),
        }
    }
    Ok(v)
}

/// `vmcnt(0) expcnt(1) lgkmcnt(2)`, separated by spaces, `&` or `,`.
fn parse_waitcnt(s: &str) -> Result<u16, ParseError> {
    // Every counter at its maximum (no wait); bit 3 is unused.
    let mut v: u16 = !(1 << 3);
    for part in s.split(|c: char| c == '&' || c == ',' || c.is_whitespace()).filter(|p| !p.is_empty()) {
        let (name, rest) = part.split_once('(').ok_or_else(|| bad(part))?;
        let n = parse_int(rest.strip_suffix(')').ok_or_else(|| bad(part))?).ok_or_else(|| bad(part))? as u16;
        let (shift, mask) = match name {
            "vmcnt" => (10, 0x3f),
            "expcnt" => (0, 7),
            "lgkmcnt" => (4, 0x3f),
            _ => return Err(unsupported(part)),
        };
        if n > mask {
            return Err(bad(part));
        }
        v = v & !(mask << shift) | n << shift;
    }
    Ok(v)
}
