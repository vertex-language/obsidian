//! Function body and instruction parser (`obsidian-ir::parse::inst`).

mod typed;
mod untyped;

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::func::Function;
use crate::node::{Block, Sym, Value};
use crate::opcode::{AtomicRmwOp, MemOrder};
use crate::types::Type;

use super::{FnHeader, ParseError, parse_param_list, parse_return_types};

pub(super) fn parse_function_body(
    body_lines: &[(usize, &str)],
    hdr: &FnHeader,
    sym_map: &BTreeMap<String, Sym>,
) -> Result<Function, ParseError> {
    let param_tys: Vec<Type> = hdr.params.iter().map(|(_, t)| *t).collect();
    let mut func = Function::new(&hdr.name, hdr.linkage, &param_tys, &hdr.returns);
    func.call_conv = hdr.call_conv;
    func.attrs.visibility = hdr.visibility;
    func.attrs.inline = hdr.inline;
    func.attrs.opt = hdr.opt;
    func.attrs.cold = hdr.cold;
    func.attrs.noreturn = hdr.noreturn;
    func.attrs.no_prologue = hdr.no_prologue;
    func.attrs.align = hdr.align;
    func.attrs.kernel = hdr.kernel.clone();
    func.attrs.visible = hdr.visible;
    func.attrs.variadic = hdr.variadic;
    func.attrs.section = hdr.section.clone();
    func.attrs.param_attrs = hdr.param_attrs.clone();
    func.attrs.ret_ext = hdr.ret_ext;

    let mut val_map: BTreeMap<String, Value> = BTreeMap::new();
    let mut bb_map: BTreeMap<String, Block> = BTreeMap::new();

    // Map entry block parameters:
    let entry_params: Vec<Value> = func.blocks[0].params.clone();
    for ((pname, _), val) in hdr.params.iter().zip(entry_params) {
        val_map.insert(pname.clone(), val);
    }

    // Pass 1: Pre-declare all basic blocks and their BlockParams so forward branches resolve:
    let mut first_bb = true;
    for &(ln, line) in body_lines {
        if line.is_empty() || !line.ends_with(':') {
            continue;
        }
        let label_part = &line[..line.len() - 1].trim();
        let (bb_name, bb_params) = if let Some(lp) = label_part.find('(') {
            let rp = label_part
                .rfind(')')
                .ok_or_else(|| ParseError::new(ln, "unclosed `(` in block label"))?;
            (&label_part[..lp].trim()[..], parse_param_list(ln, &label_part[lp + 1..rp])?)
        } else {
            (*label_part, Vec::new())
        };

        if first_bb {
            func.blocks[0].name = bb_name.to_string();
            bb_map.insert(bb_name.to_string(), Block::ENTRY);
            first_bb = false;
        } else {
            let ptys: Vec<Type> = bb_params.iter().map(|(_, t)| *t).collect();
            let bb = func.new_block(bb_name, &ptys);
            bb_map.insert(bb_name.to_string(), bb);
            let created_params: Vec<Value> = func.blocks[bb.index()].params.clone();
            for ((pname, _), pval) in bb_params.into_iter().zip(created_params) {
                val_map.insert(pname, pval);
            }
        }
    }

    // Pass 2: Emit instructions into each basic block:
    for &(ln, line) in body_lines {
        if line.is_empty() {
            continue;
        }
        if line.ends_with(':') {
            let label_part = line[..line.len() - 1].trim();
            let bb_name = label_part.split('(').next().unwrap_or(label_part).trim();
            let bb = *bb_map
                .get(bb_name)
                .ok_or_else(|| ParseError::new(ln, format!("unknown block `{bb_name}`")))?;
            func.switch_to_block(bb);
            continue;
        }

        // Split optional LHS (`%vN = rhs` or `%vN, %vM = rhs`):
        let (lhs_names, rhs) = if let Some((l, r)) = split_assignment(line) {
            let names: Vec<String> = l.split(',').map(|s| s.trim().to_string()).collect();
            (names, r.trim())
        } else {
            (Vec::new(), line)
        };

        let has_lhs = !lhs_names.is_empty();
        let produced = parse_and_emit_inst(ln, rhs, has_lhs, &mut func, &val_map, &bb_map, sym_map)?;
        for (name, val) in lhs_names.into_iter().zip(produced) {
            val_map.insert(name, val);
        }
    }

    Ok(func)
}

fn split_assignment(line: &str) -> Option<(&str, &str)> {
    // Only treat `=` as assignment if the LHS begins with `%`:
    if !line.starts_with('%') {
        return None;
    }
    let eq = line.find('=')?;
    Some((&line[..eq], &line[eq + 1..]))
}

fn resolve_val(ln: usize, tok: &str, val_map: &BTreeMap<String, Value>) -> Result<Value, ParseError> {
    let tok = tok.trim();
    val_map
        .get(tok)
        .copied()
        .ok_or_else(|| ParseError::new(ln, format!("undefined SSA value `{tok}`")))
}

fn resolve_sym(ln: usize, tok: &str, sym_map: &BTreeMap<String, Sym>) -> Result<Sym, ParseError> {
    let name = tok
        .trim()
        .strip_prefix('@')
        .ok_or_else(|| ParseError::new(ln, format!("expected `@symbol`, got `{tok}`")))?;
    sym_map
        .get(name)
        .copied()
        .ok_or_else(|| ParseError::new(ln, format!("undefined symbol `@{name}`")))
}

fn parse_bb_and_args(
    ln: usize,
    s: &str,
    val_map: &BTreeMap<String, Value>,
    bb_map: &BTreeMap<String, Block>,
) -> Result<(Block, Vec<Value>), ParseError> {
    let s = s.trim();
    if let Some(lp) = s.find('(') {
        let rp = s
            .rfind(')')
            .ok_or_else(|| ParseError::new(ln, format!("unclosed `(` in `{s}`")))?;
        let name = s[..lp].trim();
        let bb = *bb_map
            .get(name)
            .ok_or_else(|| ParseError::new(ln, format!("unknown block `{name}`")))?;
        let mut args = Vec::new();
        let inner = s[lp + 1..rp].trim();
        if !inner.is_empty() {
            for a in inner.split(',') {
                args.push(resolve_val(ln, a, val_map)?);
            }
        }
        Ok((bb, args))
    } else {
        let bb = *bb_map
            .get(s)
            .ok_or_else(|| ParseError::new(ln, format!("unknown block `{s}`")))?;
        Ok((bb, Vec::new()))
    }
}

pub(super) fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0i32;
    let mut start = 0usize;
    for (i, ch) in s.char_indices() {
        match ch {
            '(' | '[' => depth += 1,
            ')' | ']' => depth -= 1,
            ',' if depth == 0 => {
                parts.push(s[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        parts.push(tail);
    }
    parts
}

#[allow(clippy::too_many_arguments)]
fn parse_and_emit_inst(
    ln: usize,
    rhs: &str,
    has_lhs: bool,
    func: &mut Function,
    val_map: &BTreeMap<String, Value>,
    bb_map: &BTreeMap<String, Block>,
    sym_map: &BTreeMap<String, Sym>,
) -> Result<Vec<Value>, ParseError> {
    let (head, rest) = match rhs.find(char::is_whitespace) {
        Some(pos) => (&rhs[..pos], rhs[pos..].trim()),
        None => (rhs, ""),
    };


    if let Some(vals) = untyped::parse_untyped_inst(ln, head, rest, has_lhs, func, val_map, bb_map, sym_map)? {
        return Ok(vals);
    }

    typed::parse_typed_inst(ln, rhs, head, rest, func, val_map, sym_map)
}

pub(in crate::parse) fn split_asm_top_level(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut in_quotes = false;
    let mut escape = false;
    let mut depth = 0usize;
    let mut start = 0usize;
    for (i, b) in s.bytes().enumerate() {
        if in_quotes {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_quotes = false;
            }
        } else {
            match b {
                b'"' => in_quotes = true,
                b'(' | b'[' => depth += 1,
                b')' | b']' => depth = depth.saturating_sub(1),
                b',' if depth == 0 => {
                    out.push(s[start..i].trim());
                    start = i + 1;
                }
                _ => {}
            }
        }
    }
    if start < s.len() {
        out.push(s[start..].trim());
    }
    out
}

fn parse_asm_reg_spec(s: &str) -> crate::node::AsmRegSpec {
    if s == "reg" {
        crate::node::AsmRegSpec::Reg
    } else if s == "vreg" || s == "xmm_reg" {
        crate::node::AsmRegSpec::VecReg
    } else {
        crate::node::AsmRegSpec::Explicit(String::from(s.trim_matches('"')))
    }
}

fn parse_mem_order(ln: usize, s: &str) -> Result<MemOrder, ParseError> {
    match s {
        "relaxed" => Ok(MemOrder::Relaxed),
        "acquire" => Ok(MemOrder::Acquire),
        "release" => Ok(MemOrder::Release),
        "acqrel" => Ok(MemOrder::AcqRel),
        "seqcst" => Ok(MemOrder::SeqCst),
        _ => Err(ParseError::new(ln, format!("unknown MemOrder `{s}`"))),
    }
}

fn parse_atomic_rmw_op(ln: usize, s: &str) -> Result<AtomicRmwOp, ParseError> {
    match s {
        "add" => Ok(AtomicRmwOp::Add),
        "sub" => Ok(AtomicRmwOp::Sub),
        "and" => Ok(AtomicRmwOp::And),
        "or" => Ok(AtomicRmwOp::Or),
        "xor" => Ok(AtomicRmwOp::Xor),
        "nand" => Ok(AtomicRmwOp::Nand),
        "xchg" => Ok(AtomicRmwOp::Xchg),
        "max_s" => Ok(AtomicRmwOp::MaxS),
        "min_s" => Ok(AtomicRmwOp::MinS),
        "max_u" => Ok(AtomicRmwOp::MaxU),
        "min_u" => Ok(AtomicRmwOp::MinU),
        _ => Err(ParseError::new(ln, format!("unknown AtomicRmwOp `{s}`"))),
    }
}

fn extract_mem_attrs(ln: usize, extras: &[&str]) -> Result<(i16, Option<u32>), ParseError> {
    let mut offset = 0i16;
    let mut align = None;
    for &part in extras {
        let p = part.trim();
        if let Some(v) = p.strip_prefix("offset=") {
            offset = v
                .trim()
                .parse::<i16>()
                .map_err(|_| ParseError::new(ln, format!("invalid offset `{p}`")))?;
        } else if let Some(v) = p.strip_prefix("align=") {
            let a = v
                .trim()
                .parse::<u32>()
                .map_err(|_| ParseError::new(ln, format!("invalid align `{p}`")))?;
            if crate::node::InstNode::encode_align(a).is_none() {
                return Err(ParseError::new(ln, format!("align `{a}` must be a power of two (1..=16384)")));
            }
            align = Some(a);
        } else if !p.is_empty() {
            return Err(ParseError::new(ln, format!("unknown memory attribute `{p}`")));
        }
    }
    Ok((offset, align))
}

fn split_call_syntax(s: &str) -> (&str, Vec<&str>) {
    let base = s.split("->").next().unwrap_or(s).trim();
    if let Some(lp) = base.find('(') {
        let rp = base.rfind(')').unwrap_or(base.len());
        let callee = base[..lp].trim();
        (callee, split_top_level_commas(base[lp + 1..rp].trim()))
    } else {
        (base, Vec::new())
    }
}

/// Call arguments, each `%v [byval(size, align)] [sext|zext]`: the values, their ABI attributes,
/// and for a variadic call (`...` after the fixed arguments) the number of fixed arguments.
fn parse_call_args(
    ln: usize,
    args: &[&str],
    val_map: &BTreeMap<String, Value>,
) -> Result<(Vec<Value>, Vec<crate::meta::ParamAttr>, Option<u8>), ParseError> {
    let mut vals = Vec::new();
    let mut attrs = Vec::new();
    let mut fixed = None;
    for a in args {
        let a = a.trim();
        if a == "..." {
            if fixed.is_some() {
                return Err(ParseError::new(ln, "`...` appears twice in a call"));
            }
            fixed = Some(u8::try_from(vals.len()).ok().filter(|&n| n < 0x80).ok_or_else(|| {
                ParseError::new(ln, "a variadic call takes at most 127 fixed arguments")
            })?);
            continue;
        }
        let (v, attr_s) = match a.find(char::is_whitespace) {
            Some(i) => (&a[..i], &a[i..]),
            None => (a, ""),
        };
        vals.push(resolve_val(ln, v, val_map)?);
        attrs.push(super::header::parse_param_attr(ln, attr_s)?);
    }
    Ok((vals, super::header::trim_param_attrs(attrs), fixed))
}

fn extract_call_ret_tys(ln: usize, s: &str) -> Result<Vec<Type>, ParseError> {
    if let Some((_, ret_s)) = s.split_once("->") {
        parse_return_types(ln, ret_s.trim())
    } else {
        Ok(Vec::new())
    }
}
