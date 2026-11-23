//! `#![no_std]` x86-64 textual assembler (`assemble`, `assemble_with_syntax`).
//!
//! Encodes inline assembly (`Opcode::InlineAsm`) and module-level `global_asm` templates
//! (both Intel and AT&T syntax) directly into x86-64 machine code bytes, local branch patches,
//! symbol definitions, and `PcRel32` external relocations with zero external dependencies.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

mod inst;
mod parse;

use self::inst::assemble_inst;
use self::parse::*;
/// Relocation kind emitted by the x86-64 assembler for external symbols.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AsmRelocKind {
    PcRel32,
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

/// Error returned when parsing or encoding x86-64 assembly fails.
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

pub(super) struct PendingPatch {
    pub(super) line: usize,
    pub(super) disp32_off: usize,
    pub(super) next_ip: usize,
    pub(super) target: String,
    pub(super) numeric_dir: i8,
    pub(super) numeric_id: u32,
    pub(super) allow_external: bool,
}

/// Assembles x86-64 Intel-syntax assembly text into machine bytes, relocations, and symbols.
pub fn assemble(src: &str) -> Result<AsmOutput, AsmError> {
    assemble_with_syntax(src, false)
}

/// Assembles x86-64 assembly text using Intel (`att_syntax == false`) or AT&T (`att_syntax == true`) syntax.
pub fn assemble_with_syntax(src: &str, mut att_syntax: bool) -> Result<AsmOutput, AsmError> {
    let mut bytes: Vec<u8> = Vec::new();
    let mut relocs: Vec<AsmReloc> = Vec::new();
    let mut labels: BTreeMap<String, u32> = BTreeMap::new();
    let mut numeric_labels: Vec<(u32, u32)> = Vec::new();
    let mut globals: Vec<String> = Vec::new();
    let mut sym_order: Vec<String> = Vec::new();
    let mut patches: Vec<PendingPatch> = Vec::new();

    for (raw_idx, raw_line) in src.lines().enumerate() {
        let line_no = raw_idx + 1;
        let cleaned = strip_comment(raw_line);
        for stmt in split_statements(cleaned) {
            let mut s = stmt.trim();
            if s.is_empty() {
                continue;
            }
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
                handle_directive(line_no, s, &mut bytes, &mut globals, &mut att_syntax)?;
                continue;
            }
            assemble_inst(line_no, s, att_syntax, &mut bytes, &mut relocs, &mut patches)?;
        }
    }

    for p in patches {
        let target_off = if p.numeric_dir != 0 {
            resolve_numeric_label(&numeric_labels, p.numeric_id, p.disp32_off as u32, p.numeric_dir)
        } else {
            labels.get(&p.target).copied()
        };
        if let Some(t_off) = target_off {
            let rel32 = (t_off as i32) - (p.next_ip as i32);
            bytes[p.disp32_off..p.disp32_off + 4].copy_from_slice(&rel32.to_le_bytes());
        } else if p.numeric_dir == 0 && p.allow_external {
            relocs.push(AsmReloc {
                offset: p.disp32_off as u32,
                symbol: p.target,
                kind: AsmRelocKind::PcRel32,
                addend: -4,
            });
        } else {
            return Err(AsmError::new(
                p.line,
                format!("unresolved x86-64 label `{}`", p.target),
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

fn strip_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_quotes = false;
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            in_quotes = !in_quotes;
        } else if !in_quotes {
            if bytes[i] == b'#' {
                return &line[..i];
            }
            if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                return &line[..i];
            }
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
    att_syntax: &mut bool,
) -> Result<(), AsmError> {
    let (dir, rest) = match s.find(|c: char| c.is_whitespace()) {
        Some(pos) => (&s[..pos], s[pos..].trim()),
        None => (s, ""),
    };
    match dir {
        ".intel_syntax" => *att_syntax = false,
        ".att_syntax" => *att_syntax = true,
        ".global" | ".globl" => {
            for sym in rest.split(',') {
                let name = sym.trim();
                if !name.is_empty() {
                    globals.push(name.to_string());
                }
            }
        }
        ".text" | ".local" | ".type" | ".size" | ".section" | ".cfi_startproc" | ".cfi_endproc"
        | ".file" | ".loc" => {}
        ".p2align" | ".align" => {
            let p2 = parse_int(rest.split(',').next().unwrap_or("4"))
                .unwrap_or(4)
                .clamp(0, 12) as usize;
            let align = 1usize << p2;
            while (bytes.len() % align) != 0 {
                bytes.push(0x90);
            }
        }
        ".balign" => {
            let align = parse_int(rest).unwrap_or(16).max(1) as usize;
            while (bytes.len() % align) != 0 {
                bytes.push(0x90);
            }
        }
        ".byte" => {
            for item in rest.split(',') {
                let v = parse_int(item.trim())
                    .ok_or_else(|| AsmError::new(line, format!("invalid .byte `{item}`")))?;
                bytes.push(v as u8);
            }
        }
        ".short" | ".word" | ".2byte" => {
            for item in rest.split(',') {
                let v = parse_int(item.trim())
                    .ok_or_else(|| AsmError::new(line, format!("invalid .short `{item}`")))?;
                bytes.extend_from_slice(&(v as u16).to_le_bytes());
            }
        }
        ".long" | ".4byte" => {
            for item in rest.split(',') {
                let v = parse_int(item.trim())
                    .ok_or_else(|| AsmError::new(line, format!("invalid .long `{item}`")))?;
                bytes.extend_from_slice(&(v as u32).to_le_bytes());
            }
        }
        ".quad" | ".8byte" => {
            for item in rest.split(',') {
                let v = parse_int(item.trim())
                    .ok_or_else(|| AsmError::new(line, format!("invalid .quad `{item}`")))?;
                bytes.extend_from_slice(&(v as u64).to_le_bytes());
            }
        }
        ".zero" | ".space" => {
            let n = parse_int(rest.split(',').next().unwrap_or("0").trim()).unwrap_or(0) as usize;
            bytes.resize(bytes.len() + n, 0);
        }
        ".ascii" | ".asciz" | ".string" => {
            let t = rest.trim();
            if t.starts_with('"') && t.ends_with('"') && t.len() >= 2 {
                bytes.extend_from_slice(t[1..t.len() - 1].as_bytes());
                if dir != ".ascii" {
                    bytes.push(0);
                }
            }
        }
        _ => {}
    }
    Ok(())
}
