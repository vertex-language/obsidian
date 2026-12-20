//! `#![no_std]` AArch64 (`A64`) textual assembler (`assemble`).
//!
//! Encodes inline assembly (`Opcode::InlineAsm`) and module-level `global_asm` templates
//! directly into Little-Endian 32-bit `A64` machine words, local branch patches, exported
//! symbol definitions, and unresolved external relocations with zero external dependencies.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::encode;

mod inst;
mod parse;
mod simd;

use self::inst::assemble_inst;
use self::parse::*;
/// Relocation kind produced by the AArch64 textual assembler for unresolved external symbols.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AsmRelocKind {
    Call26,
    Branch26,
    AdrpPage21,
    PageOff12Add,
    PageOff12Ldr64,
}

/// An external symbol relocation emitted by [`assemble`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AsmReloc {
    pub offset: u32,
    pub symbol: String,
    pub kind: AsmRelocKind,
    pub addend: i64,
}

/// A symbol label defined inside an assembled buffer.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AsmSymbolDef {
    pub name: String,
    pub offset: u32,
    pub is_global: bool,
}

/// Output of [`assemble`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AsmOutput {
    pub bytes: Vec<u8>,
    pub relocs: Vec<AsmReloc>,
    pub symbols: Vec<AsmSymbolDef>,
}

/// Error returned when parsing or encoding AArch64 assembly fails.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AsmError {
    pub line: usize,
    pub message: String,
}

impl AsmError {
    pub(super) fn new(line: usize, msg: impl Into<String>) -> Self {
        Self {
            line,
            message: msg.into(),
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub(super) enum PatchKind {
    B26,
    Bl26,
    BCond19,
    Cbz19,
    Tbz14,
}

pub(super) struct PendingPatch {
    pub(super) line: usize,
    pub(super) offset: usize,
    pub(super) kind: PatchKind,
    pub(super) target: String,
    pub(super) numeric_dir: i8, // -1 = backward (`1b`), +1 = forward (`1f`), 0 = named label
    pub(super) numeric_id: u32,
}

/// Assembles AArch64 GAS-syntax assembly text into machine code bytes, relocations, and symbol definitions.
pub fn assemble(src: &str) -> Result<AsmOutput, AsmError> {
    let mut bytes: Vec<u8> = Vec::new();
    let mut relocs: Vec<AsmReloc> = Vec::new();
    let mut labels: BTreeMap<String, u32> = BTreeMap::new();
    let mut numeric_labels: Vec<(u32, u32)> = Vec::new();
    let mut globals: Vec<String> = Vec::new();
    let mut sym_order: Vec<String> = Vec::new();
    let mut patches: Vec<PendingPatch> = Vec::new();

    for (raw_idx, raw_line) in src.lines().enumerate() {
        let line_no = raw_idx + 1;
        let cleaned = strip_line_comment(raw_line);
        for stmt in split_statements(cleaned) {
            let mut s = stmt.trim();
            if s.is_empty() {
                continue;
            }
            // Strip any leading labels (`foo:`, `1:`, `.Lloop:`):
            while let Some((lbl, rest)) = split_leading_label(s) {
                let off = bytes.len() as u32;
                if let Ok(num) = lbl.parse::<u32>() {
                    numeric_labels.push((num, off));
                } else {
                    if !labels.contains_key(lbl) {
                        sym_order.push(lbl.to_string());
                    }
                    labels.insert(lbl.to_string(), off);
                }
                s = rest.trim();
            }
            if s.is_empty() {
                continue;
            }
            if s.starts_with('.') {
                handle_directive(line_no, s, &mut bytes, &mut globals)?;
                continue;
            }
            assemble_inst(line_no, s, &mut bytes, &mut relocs, &mut patches)?;
        }
    }

    // Resolve local label patches and convert unresolved named `b`/`bl` targets into external relocs:
    for p in patches {
        let target_off = if p.numeric_dir != 0 {
            resolve_numeric_label(&numeric_labels, p.numeric_id, p.offset as u32, p.numeric_dir)
        } else {
            labels.get(&p.target).copied()
        };
        if let Some(t_off) = target_off {
            let delta_words = ((t_off as i32) - (p.offset as i32)) / 4;
            let mut w = u32::from_le_bytes(bytes[p.offset..p.offset + 4].try_into().unwrap());
            match p.kind {
                PatchKind::B26 | PatchKind::Bl26 => {
                    w = (w & 0xFC00_0000) | ((delta_words as u32) & 0x03FF_FFFF);
                }
                PatchKind::BCond19 | PatchKind::Cbz19 => {
                    w = (w & 0xFF00_001F) | (((delta_words as u32) & 0x7_FFFF) << 5);
                }
                PatchKind::Tbz14 => {
                    w = (w & 0xFFF8_001F) | (((delta_words as u32) & 0x3FFF) << 5);
                }
            }
            bytes[p.offset..p.offset + 4].copy_from_slice(&w.to_le_bytes());
        } else if p.numeric_dir == 0 && matches!(p.kind, PatchKind::B26 | PatchKind::Bl26) {
            relocs.push(AsmReloc {
                offset: p.offset as u32,
                symbol: p.target,
                kind: if matches!(p.kind, PatchKind::Bl26) {
                    AsmRelocKind::Call26
                } else {
                    AsmRelocKind::Branch26
                },
                addend: 0,
            });
        } else {
            return Err(AsmError::new(
                p.line,
                format!("unresolved AArch64 label `{}`", p.target),
            ));
        }
    }

    let mut symbols = Vec::with_capacity(sym_order.len());
    for name in sym_order {
        if let Some(&offset) = labels.get(&name) {
            let is_global = globals.iter().any(|g| g == &name);
            symbols.push(AsmSymbolDef {
                name,
                offset,
                is_global,
            });
        }
    }

    Ok(AsmOutput {
        bytes,
        relocs,
        symbols,
    })
}

fn resolve_numeric_label(
    numeric_labels: &[(u32, u32)],
    id: u32,
    pc: u32,
    dir: i8,
) -> Option<u32> {
    if dir < 0 {
        numeric_labels
            .iter()
            .rev()
            .find(|&&(n, off)| n == id && off <= pc)
            .map(|&(_, off)| off)
    } else {
        numeric_labels
            .iter()
            .find(|&&(n, off)| n == id && off > pc)
            .map(|&(_, off)| off)
    }
}

fn strip_line_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_quotes = false;
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            in_quotes = !in_quotes;
        } else if !in_quotes && bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            return &line[..i];
        }
        i += 1;
    }
    line
}

fn split_statements(line: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut in_quotes = false;
    let mut start = 0usize;
    for (i, b) in line.bytes().enumerate() {
        if b == b'"' {
            in_quotes = !in_quotes;
        } else if b == b';' && !in_quotes {
            out.push(&line[start..i]);
            start = i + 1;
        }
    }
    if start < line.len() {
        out.push(&line[start..]);
    }
    out
}

fn split_leading_label(s: &str) -> Option<(&str, &str)> {
    let mut in_quotes = false;
    for (i, ch) in s.char_indices() {
        if ch == '"' {
            in_quotes = !in_quotes;
        } else if !in_quotes {
            if ch == ':' {
                let candidate = s[..i].trim();
                if !candidate.is_empty()
                    && !candidate.contains(' ')
                    && !candidate.contains('\t')
                    && !candidate.contains(',')
                    && !candidate.contains('[')
                {
                    return Some((candidate, &s[i + 1..]));
                }
                return None;
            }
            if ch == ' ' || ch == '\t' || ch == '[' {
                return None;
            }
        }
    }
    None
}

fn handle_directive(
    line: usize,
    s: &str,
    bytes: &mut Vec<u8>,
    globals: &mut Vec<String>,
) -> Result<(), AsmError> {
    let (dir, rest) = match s.find(|c: char| c.is_whitespace()) {
        Some(pos) => (&s[..pos], s[pos..].trim()),
        None => (s, ""),
    };
    match dir {
        ".global" | ".globl" => {
            for sym in rest.split(',') {
                let name = sym.trim();
                if !name.is_empty() {
                    globals.push(name.to_string());
                }
            }
        }
        ".text" | ".local" | ".type" | ".size" | ".section" | ".cfi_startproc" | ".cfi_endproc"
        | ".arch" | ".cpu" | ".file" | ".loc" => {}
        ".p2align" | ".align" => {
            let p2 = parse_int(rest.split(',').next().unwrap_or("2"))
                .unwrap_or(2)
                .clamp(0, 12) as usize;
            let align = 1usize << p2;
            while (bytes.len() % align) != 0 {
                if align >= 4 && (bytes.len() % 4) == 0 {
                    emit_w(bytes, encode::nop());
                } else {
                    bytes.push(0);
                }
            }
        }
        ".balign" => {
            let align = parse_int(rest).unwrap_or(4).max(1) as usize;
            while (bytes.len() % align) != 0 {
                bytes.push(0);
            }
        }
        ".inst" => {
            for item in rest.split(',') {
                let v = parse_u64(line, item.trim())? as u32;
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        ".byte" => {
            for item in rest.split(',') {
                let v = parse_int(item.trim())
                    .ok_or_else(|| AsmError::new(line, format!("invalid .byte `{item}`")))?;
                bytes.push(v as u8);
            }
        }
        ".short" | ".hword" | ".2byte" => {
            for item in rest.split(',') {
                let v = parse_int(item.trim())
                    .ok_or_else(|| AsmError::new(line, format!("invalid .hword `{item}`")))?;
                bytes.extend_from_slice(&(v as u16).to_le_bytes());
            }
        }
        ".word" | ".long" | ".4byte" => {
            for item in rest.split(',') {
                let v = parse_u64(line, item.trim())? as u32;
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        ".quad" | ".xword" | ".8byte" => {
            for item in rest.split(',') {
                let v = parse_u64(line, item.trim())?;
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        ".zero" | ".space" => {
            let n = parse_u64(line, rest.split(',').next().unwrap_or("0").trim())? as usize;
            bytes.resize(bytes.len() + n, 0);
        }
        ".ascii" | ".asciz" | ".string" => {
            let unesc = unescape_asm_str(line, rest)?;
            bytes.extend_from_slice(unesc.as_bytes());
            if dir != ".ascii" {
                bytes.push(0);
            }
        }
        _ => {}
    }
    Ok(())
}

fn unescape_asm_str(line: usize, s: &str) -> Result<String, AsmError> {
    let t = s.trim();
    if !t.starts_with('"') || !t.ends_with('"') || t.len() < 2 {
        return Err(AsmError::new(line, format!("expected quoted string `{s}`")));
    }
    let mut out = String::new();
    let mut chars = t[1..t.len() - 1].chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('r') => out.push('\r'),
                Some('0') => out.push('\0'),
                Some('\\') => out.push('\\'),
                Some('"') => out.push('"'),
                Some(x) => out.push(x),
                None => {}
            }
        } else {
            out.push(c);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::assemble;

    fn word(src: &str) -> u32 {
        let out = assemble(src).unwrap_or_else(|e| panic!("{src}: {e:?}"));
        u32::from_le_bytes(out.bytes[..4].try_into().unwrap())
    }

    fn rejects(src: &str) {
        assert!(assemble(src).is_err(), "`{src}` should be rejected");
    }

    #[test]
    fn load_store_offsets_in_range() {
        assert_eq!(word("ldur x0, [x1, #-256]"), 0xF850_0020);
        assert_eq!(word("stur w2, [x3, #255]"), 0xB80F_F062);
        assert_eq!(word("ldrb w0, [x1, #4095]"), 0x397F_FC20);
        assert_eq!(word("ldrh w0, [x1, #8190]"), 0x797F_FC20);
        assert_eq!(word("ldr x0, [x1, #32760]"), 0xF97F_FC20);
        // Not a multiple of 8, so the unscaled form.
        assert_eq!(word("ldr x0, [x1, #12]"), 0xF840_C020);
    }

    #[test]
    fn load_store_offsets_out_of_range_are_errors() {
        rejects("ldur x0, [x1, #256]");
        rejects("stur x0, [x1, #-257]");
        rejects("ldrb w0, [x1, #4096]");
        rejects("strb w0, [x1, #-1]");
        rejects("ldrh w0, [x1, #8192]");
        rejects("ldrh w0, [x1, #3]");
        rejects("ldr x0, [x1, #32768]");
        rejects("str w0, [x1, #-300]");
        rejects("ldr x0, [x1, #300]");
        rejects("ldr x0, [x1, #16]!");
    }
}
