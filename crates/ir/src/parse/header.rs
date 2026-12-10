//! Top-level declaration and function/kernel/shader header parsers.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::meta::{
    Access, InlineAttr, InterpMode, KernelAttrs, KernelParam, MemSpace, OptAttr, ShaderStage,
    StageOutput,
};
use crate::types::{CallConv, Linkage, Type, Visibility};
use super::{inst, parse_param_list, parse_return_types, parse_type, ParseError};

pub(super) fn parse_const_decl(ln: usize, rest: &str) -> Result<(String, Vec<u8>, u32, Option<(u32, Type)>), ParseError> {
    // `const @NAME: [N x i8], align=M[, fn_const(IDX, TY)]` or `const @NAME: [N x i8] = "str", align=M`
    let (name_part, after_colon) = rest
        .split_once(':')
        .ok_or_else(|| ParseError::new(ln, "expected `:` in const declaration"))?;
    let name = name_part
        .trim()
        .strip_prefix('@')
        .ok_or_else(|| ParseError::new(ln, "expected `@name` in const declaration"))?
        .to_string();
    let align = extract_align(after_colon).unwrap_or(1);
    let fn_const = if let Some(pos) = after_colon.find("fn_const(") {
        let inner = &after_colon[pos + 9..];
        let rp = inner.find(')').ok_or_else(|| ParseError::new(ln, "unclosed `fn_const(...)`"))?;
        let parts: Vec<&str> = inner[..rp].split(',').map(str::trim).collect();
        if parts.len() != 2 {
            return Err(ParseError::new(ln, "expected `fn_const(index, type)`"));
        }
        let idx = parts[0].parse::<u32>().map_err(|_| ParseError::new(ln, "invalid fn_const index"))?;
        let ty = parse_type(ln, parts[1])?;
        Some((idx, ty))
    } else {
        None
    };
    let mut len = 0usize;
    if let Some(lb) = after_colon.find('[') {
        if let Some(x_pos) = after_colon[lb + 1..].find('x') {
            len = after_colon[lb + 1..lb + 1 + x_pos]
                .trim()
                .parse::<usize>()
                .unwrap_or(0);
        }
    }
    let bytes = if let Some(q1) = after_colon.find('"') {
        let rem = &after_colon[q1 + 1..];
        let q2 = rem
            .rfind('"')
            .ok_or_else(|| ParseError::new(ln, "unterminated string literal in const"))?;
        unescape_str(&rem[..q2])
    } else {
        alloc::vec![0u8; len]
    };
    Ok((name, bytes, align, fn_const))
}

fn unescape_str(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len());
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'\\' && i + 1 < b.len() {
            match b[i + 1] {
                b'n' => out.push(b'\n'),
                b'r' => out.push(b'\r'),
                b't' => out.push(b'\t'),
                b'0' => out.push(0),
                b'\\' => out.push(b'\\'),
                b'"' => out.push(b'"'),
                other => out.push(other),
            }
            i += 2;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    out
}

pub(super) fn parse_global_decl(ln: usize, rest: &str) -> Result<(String, i64, u32), ParseError> {
    let (name_part, after_colon) = rest
        .split_once(':')
        .ok_or_else(|| ParseError::new(ln, "expected `:` in global declaration"))?;
    let name = name_part
        .trim()
        .strip_prefix('@')
        .ok_or_else(|| ParseError::new(ln, "expected `@name` in global declaration"))?
        .to_string();
    let align = extract_align(after_colon).unwrap_or(8);
    let init = if let Some((_, rhs)) = after_colon.split_once('=') {
        let num_str = rhs.split(',').next().unwrap_or("0").trim();
        num_str.parse::<i64>().unwrap_or(0)
    } else {
        0
    };
    Ok((name, init, align))
}

/// `@name: [N x i8], align=A, space(group)`.
pub(super) fn parse_space_global_decl(ln: usize, rest: &str) -> Result<(String, u32, u32, MemSpace), ParseError> {
    let (name_part, after_colon) = rest
        .split_once(':')
        .ok_or_else(|| ParseError::new(ln, "expected `:` in global declaration"))?;
    let name = name_part
        .trim()
        .strip_prefix('@')
        .ok_or_else(|| ParseError::new(ln, "expected `@name` in global declaration"))?
        .to_string();
    let size = after_colon
        .trim()
        .strip_prefix('[')
        .and_then(|r| r.split_once(" x i8]"))
        .and_then(|(n, _)| n.trim().parse::<u32>().ok())
        .ok_or_else(|| ParseError::new(ln, "expected `[N x i8]` in space global"))?;
    let align = extract_align(after_colon).unwrap_or(4);
    let sp = after_colon.find("space(").map(|i| &after_colon[i + 6..]).unwrap_or("");
    let sp = sp.split(')').next().unwrap_or("").trim();
    let space = MemSpace::from_name(sp).ok_or_else(|| ParseError::new(ln, format!("unknown memory space `{sp}`")))?;
    Ok((name, size, align, space))
}

pub(super) fn parse_tls_decl(ln: usize, rest: &str) -> Result<(String, i32, Option<Vec<u8>>, u32), ParseError> {
    let (name_part, after_colon) = rest
        .split_once(':')
        .ok_or_else(|| ParseError::new(ln, "expected `:` in tls declaration"))?;
    let name = name_part
        .trim()
        .strip_prefix('@')
        .ok_or_else(|| ParseError::new(ln, "expected `@name` in tls declaration"))?
        .to_string();
    let align = extract_align(after_colon).unwrap_or(4);
    if after_colon.trim_start().starts_with('[') {
        let lb = after_colon.find('[').unwrap();
        let x_pos = after_colon[lb + 1..].find('x').unwrap_or(0);
        let len = after_colon[lb + 1..lb + 1 + x_pos]
            .trim()
            .parse::<usize>()
            .unwrap_or(0);
        Ok((name, 0, Some(alloc::vec![0u8; len]), align))
    } else {
        let init = if let Some((_, rhs)) = after_colon.split_once('=') {
            rhs.split(',').next().unwrap_or("0").trim().parse::<i32>().unwrap_or(0)
        } else {
            0
        };
        Ok((name, init, None, align))
    }
}

fn extract_align(s: &str) -> Option<u32> {
    let pos = s.find("align=")?;
    let rem = &s[pos + 6..];
    let num = rem.split(|c: char| !c.is_ascii_digit()).next()?;
    num.parse::<u32>().ok()
}


pub(super) fn parse_extern_fn(
    ln: usize,
    line: &str,
) -> Result<(String, CallConv, Vec<Type>, Vec<Type>, bool), ParseError> {
    let fn_pos = line
        .find("fn @")
        .ok_or_else(|| ParseError::new(ln, "expected `fn @name(...)` in extern declaration"))?;
    let prefix = &line[..fn_pos];
    let cc = if prefix.contains("cc(c)") {
        CallConv::C
    } else if prefix.contains("cc(cold)") {
        CallConv::Cold
    } else if prefix.contains("cc(preserve)") {
        CallConv::Preserve
    } else {
        CallConv::Fast
    };
    let rest = &line[fn_pos + 4..];
    let lp = rest
        .find('(')
        .ok_or_else(|| ParseError::new(ln, "expected `(` in extern fn"))?;
    let rp = rest
        .find(')')
        .ok_or_else(|| ParseError::new(ln, "expected `)` in extern fn"))?;
    let name = rest[..lp].trim().to_string();
    let params_str = rest[lp + 1..rp].trim();
    let mut params = Vec::new();
    let mut is_variadic = false;
    if !params_str.is_empty() {
        for part in params_str.split(',') {
            let p = part.trim();
            if p == "..." {
                is_variadic = true;
            } else if let Some((_, ty_s)) = p.split_once(':') {
                params.push(parse_type(ln, ty_s)?);
            } else if !p.is_empty() {
                params.push(parse_type(ln, p)?);
            }
        }
    }
    let after_rp = rest[rp + 1..].trim();
    let returns = if let Some(ret_s) = after_rp.strip_prefix("->") {
        parse_return_types(ln, ret_s)?
    } else {
        Vec::new()
    };
    Ok((name, cc, params, returns, is_variadic))
}

pub(super) struct FnHeader {
    pub(super) name: String,
    pub(super) linkage: Linkage,
    pub(super) visibility: Visibility,
    pub(super) call_conv: CallConv,
    pub(super) inline: InlineAttr,
    pub(super) opt: OptAttr,
    pub(super) cold: bool,
    pub(super) noreturn: bool,
    pub(super) no_prologue: bool,
    pub(super) align: u16,
    pub(super) params: Vec<(String, Type)>,
    pub(super) returns: Vec<Type>,
    pub(super) kernel: Option<KernelAttrs>,
    pub(super) visible: bool,
}

pub(super) fn parse_fn_header(ln: usize, line: &str) -> Result<FnHeader, ParseError> {
    let line = line.strip_suffix('{').unwrap_or(line).trim();
    let fn_pos = line
        .find("fn @")
        .ok_or_else(|| ParseError::new(ln, "expected `fn @name(...)` in function header"))?;
    let prefix = &line[..fn_pos];
    let mut linkage = Linkage::Local;
    let mut visibility = Visibility::Default;
    let mut call_conv = CallConv::Fast;
    let mut inline = InlineAttr::Auto;
    let mut opt = OptAttr::Default;
    let mut cold = false;
    let mut noreturn = false;
    let mut no_prologue = false;
    let mut align = 0u16;
    let mut stage: Option<ShaderStage> = None;
    let mut is_visible = false;
    let mut max_threads = 0u32;

    for tok in prefix.split_whitespace() {
        match tok {
            "export" => linkage = Linkage::Export,
            "local" => linkage = Linkage::Local,
            "weak" => linkage = Linkage::Weak,
            "extern" => linkage = Linkage::Extern,
            "hidden" => visibility = Visibility::Hidden,
            "protected" => visibility = Visibility::Protected,
            "default" => visibility = Visibility::Default,
            "cc(c)" => call_conv = CallConv::C,
            "cc(cold)" => call_conv = CallConv::Cold,
            "cc(preserve)" => call_conv = CallConv::Preserve,
            "inline(hint)" => inline = InlineAttr::Hint,
            "inline(always)" => inline = InlineAttr::Always,
            "inline(never)" => inline = InlineAttr::Never,
            "opt(none)" => opt = OptAttr::None,
            "opt(size)" => opt = OptAttr::Size,
            "opt(minsize)" => opt = OptAttr::MinSize,
            "opt(speed)" => opt = OptAttr::Speed,
            "cold" => cold = true,
            "noreturn" => noreturn = true,
            "no_prologue" => no_prologue = true,
            "kernel" => stage = Some(ShaderStage::Compute),
            "vertex" => stage = Some(ShaderStage::Vertex),
            "fragment" => stage = Some(ShaderStage::Fragment),
            "visible" => is_visible = true,
            other if other.starts_with("max_threads(") && other.ends_with(')') => {
                max_threads = other[12..other.len() - 1]
                    .parse::<u32>()
                    .map_err(|_| ParseError::new(ln, format!("invalid `{other}`")))?;
            }
            other if other.starts_with("align(") && other.ends_with(')') => {
                align = other[6..other.len() - 1].parse::<u16>().unwrap_or(0);
            }
            _ => {}
        }
    }

    let rest = &line[fn_pos + 4..];
    let lp = rest
        .find('(')
        .ok_or_else(|| ParseError::new(ln, "expected `(` in function header"))?;
    let rp = matching_paren(rest, lp)
        .ok_or_else(|| ParseError::new(ln, "expected `)` in function header"))?;
    let name = rest[..lp].trim().to_string();
    let after_rp = rest[rp + 1..].trim();
    let (params, returns, kernel) = if let Some(stage) = stage {
        let (params, bindings) = parse_kernel_params(ln, &rest[lp + 1..rp])?;
        let (returns, outputs) = if let Some(ret_s) = after_rp.strip_prefix("->") {
            if stage == ShaderStage::Compute {
                (parse_return_types(ln, ret_s)?, Vec::new())
            } else {
                parse_stage_outputs(ln, ret_s)?
            }
        } else {
            (Vec::new(), Vec::new())
        };
        (params, returns, Some(KernelAttrs { stage, params: bindings, outputs, max_threads }))
    } else {
        let params = parse_param_list(ln, &rest[lp + 1..rp])?;
        let returns = if let Some(ret_s) = after_rp.strip_prefix("->") {
            parse_return_types(ln, ret_s)?
        } else {
            Vec::new()
        };
        (params, returns, None)
    };

    Ok(FnHeader {
        name,
        linkage,
        visibility,
        call_conv,
        inline,
        opt,
        cold,
        noreturn,
        no_prologue,
        align,
        params,
        returns,
        kernel,
        visible: is_visible,
    })
}

/// Index of the `)` closing the `(` at byte `open`.
fn matching_paren(s: &str, open: usize) -> Option<usize> {
    let mut depth = 0usize;
    for (i, c) in s[open..].char_indices() {
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(open + i);
                }
            }
            _ => {}
        }
    }
    None
}

/// Kernel parameters: `%a: ptr(device, f32, read)`, `%t: ptr(group, i32)`, `%n: i32`.
fn parse_kernel_params(ln: usize, s: &str) -> Result<(Vec<(String, Type)>, Vec<KernelParam>), ParseError> {
    let mut params = Vec::new();
    let mut bindings = Vec::new();
    for p in inst::split_top_level_commas(s.trim()) {
        if p.is_empty() {
            continue;
        }
        let (vname, ty_s) = p
            .split_once(':')
            .ok_or_else(|| ParseError::new(ln, format!("expected `%name: <ty>` in `{p}`")))?;
        let ty_s = ty_s.trim();
        if let Some(inner) = ty_s.strip_prefix("ptr(").and_then(|r| r.strip_suffix(')')) {
            let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
            if parts.len() < 2 || parts.len() > 3 {
                return Err(ParseError::new(ln, format!("expected `ptr(space, elem[, read])`, got `{ty_s}`")));
            }
            let space = MemSpace::from_name(parts[0])
                .filter(|s| *s != MemSpace::Generic)
                .ok_or_else(|| ParseError::new(ln, format!("unknown memory space `{}`", parts[0])))?;
            let elem = parse_type(ln, parts[1])?;
            let access = match parts.get(2) {
                None => Access::ReadWrite,
                Some(&"read") => Access::Read,
                Some(other) => return Err(ParseError::new(ln, format!("unknown access `{other}`"))),
            };
            params.push((vname.trim().to_string(), Type::Ptr));
            bindings.push(KernelParam::buffer(space, elem, access));
        } else if let Some(inner) = ty_s.strip_prefix("texture2d(").and_then(|r| r.strip_suffix(')')) {
            let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
            if parts.len() != 2 {
                return Err(ParseError::new(ln, format!("expected `texture2d(elem, access)`, got `{ty_s}`")));
            }
            let elem = parse_type(ln, parts[0])?;
            let access = Access::from_name(parts[1])
                .ok_or_else(|| ParseError::new(ln, format!("unknown texture access `{}`", parts[1])))?;
            params.push((vname.trim().to_string(), Type::Ptr));
            bindings.push(KernelParam::texture2d(elem, access));
        } else if ty_s == "sampler" {
            params.push((vname.trim().to_string(), Type::Ptr));
            bindings.push(KernelParam::sampler());
        } else if let Some(inner) = ty_s.strip_prefix("attr(").and_then(|r| r.strip_suffix(')')) {
            let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
            if parts.len() != 2 {
                return Err(ParseError::new(ln, format!("expected `attr(loc, ty)`, got `{ty_s}`")));
            }
            let loc = parts[0].parse::<u16>().map_err(|_| ParseError::new(ln, format!("invalid attr loc `{}`", parts[0])))?;
            let elem = parse_type(ln, parts[1])?;
            params.push((vname.trim().to_string(), elem));
            bindings.push(KernelParam::vertex_input(loc, elem));
        } else if ty_s == "position" {
            params.push((vname.trim().to_string(), Type::V128));
            bindings.push(KernelParam::stage_position());
        } else if let Some(inner) = ty_s.strip_prefix("in(").and_then(|r| r.strip_suffix(')')) {
            let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
            if parts.len() < 2 || parts.len() > 3 {
                return Err(ParseError::new(ln, format!("expected `in(loc, ty[, interp])`, got `{ty_s}`")));
            }
            let loc = parts[0].parse::<u16>().map_err(|_| ParseError::new(ln, format!("invalid in loc `{}`", parts[0])))?;
            let elem = parse_type(ln, parts[1])?;
            let interp = match parts.get(2) {
                None => InterpMode::Perspective,
                Some(name) => InterpMode::from_name(name)
                    .ok_or_else(|| ParseError::new(ln, format!("unknown interpolation `{name}`")))?,
            };
            params.push((vname.trim().to_string(), elem));
            bindings.push(KernelParam::fragment_input(loc, elem, interp));
        } else if ty_s == "ptr" {
            return Err(ParseError::new(ln, "kernel pointer params name their space: `ptr(device, f32)`"));
        } else {
            let ty = parse_type(ln, ty_s)?;
            params.push((vname.trim().to_string(), ty));
            bindings.push(KernelParam::scalar(ty));
        }
    }
    Ok((params, bindings))
}

fn parse_stage_outputs(ln: usize, s: &str) -> Result<(Vec<Type>, Vec<StageOutput>), ParseError> {
    let s = s.trim();
    let inner = if s.starts_with('(') && s.ends_with(')') { &s[1..s.len() - 1] } else { s };
    let mut tys = Vec::new();
    let mut outs = Vec::new();
    for item in inst::split_top_level_commas(inner) {
        if item.is_empty() {
            continue;
        }
        let (lhs, ty_s) = item
            .split_once(':')
            .ok_or_else(|| ParseError::new(ln, format!("expected stage output binding like `position: v128` or `color(0): v128`, got `{item}`")))?;
        let lhs = lhs.trim();
        let ty = parse_type(ln, ty_s)?;
        let out = if lhs == "position" {
            StageOutput { kind: crate::meta::StageOutputKind::Position, loc: 0, ty }
        } else if let Some(loc_s) = lhs.strip_prefix("out(").and_then(|r| r.strip_suffix(')')) {
            let loc = loc_s.trim().parse::<u16>().map_err(|_| ParseError::new(ln, format!("invalid out loc `{loc_s}`")))?;
            StageOutput::vertex_out(loc, ty)
        } else if let Some(loc_s) = lhs.strip_prefix("color(").and_then(|r| r.strip_suffix(')')) {
            let loc = loc_s.trim().parse::<u16>().map_err(|_| ParseError::new(ln, format!("invalid color loc `{loc_s}`")))?;
            StageOutput::render_target(loc, ty)
        } else {
            return Err(ParseError::new(ln, format!("unknown stage output `{lhs}`")));
        };
        tys.push(ty);
        outs.push(out);
    }
    Ok((tys, outs))
}

