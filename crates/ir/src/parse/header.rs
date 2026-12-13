//! Top-level declaration and function/kernel/shader header parsers.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::meta::{
    Access, ArgExt, InlineAttr, ParamAttr, InterpMode, KernelAttrs, KernelParam, MemSpace, OptAttr, ShaderStage,
    StageOutput,
};
use crate::types::{CallConv, Linkage, Type, Visibility};
use super::{inst, parse_return_types, parse_type, ParseError};

/// A `const`, `global` or `tls` declaration, before it's added to the module.
///
/// ```text
/// const  @NAME: [N x i8] (= INIT)? (, ATTR)*
/// global (MOD)* @NAME: ([N x i8] | TYPE) (= INIT)? (, ATTR)*
/// tls    (MOD)* @NAME: ([N x i8] | TYPE) (= INIT)? (, ATTR)*
///
/// MOD  ::= local | export | weak | extern | readonly
/// INIT ::= "escaped string" | x"hex bytes" | integer
/// ATTR ::= align=N | reloc(OFFSET, @sym[, ADDEND]) | section("name") | used
///        | hidden | protected | fn_const(INDEX, TYPE) | space(NAME)
/// ```
pub(super) struct DataDecl {
    pub(super) name: String,
    pub(super) linkage: Option<Linkage>,
    pub(super) readonly: bool,
    /// `Some(len)` for `[len x i8]`, `None` for a scalar type.
    pub(super) array_len: Option<usize>,
    pub(super) ty: Type,
    /// Initializer bytes (`"..."` or `x"..."`), padded with zeros to the array length.
    pub(super) bytes: Option<Vec<u8>>,
    /// Integer initializer of a scalar.
    pub(super) int_init: i128,
    pub(super) align: Option<u32>,
    pub(super) relocs: Vec<(u32, String, i64)>,
    pub(super) section: Option<String>,
    pub(super) used: bool,
    pub(super) visibility: Visibility,
    pub(super) fn_const: Option<(u32, Type)>,
    pub(super) space: MemSpace,
}

impl DataDecl {
    /// The initializer as bytes: the explicit bytes, or `size` zeros.
    pub(super) fn init_bytes(&self) -> Vec<u8> {
        let len = self.array_len.unwrap_or(0);
        let mut b = self.bytes.clone().unwrap_or_default();
        if b.len() < len {
            b.resize(len, 0);
        }
        b
    }

    /// Applies the attributes shared by every kind of data symbol.
    pub(super) fn apply_attrs(&self, attrs: &mut crate::meta::SymAttrs) {
        attrs.section = self.section.clone();
        attrs.used = self.used;
        attrs.visibility = self.visibility;
        attrs.fn_const = self.fn_const;
        attrs.space = self.space;
    }
}

pub(super) fn parse_data_decl(ln: usize, kind: &str, rest: &str) -> Result<DataDecl, ParseError> {
    let at = rest
        .find('@')
        .ok_or_else(|| ParseError::new(ln, format!("expected `@name` in {kind} declaration")))?;
    let mut linkage = None;
    let mut readonly = false;
    for tok in rest[..at].split_whitespace() {
        match tok {
            "local" => linkage = Some(Linkage::Local),
            "export" => linkage = Some(Linkage::Export),
            "weak" => linkage = Some(Linkage::Weak),
            "extern" => linkage = Some(Linkage::Extern),
            "readonly" => readonly = true,
            other => return Err(ParseError::new(ln, format!("unknown {kind} modifier `{other}`"))),
        }
    }
    let (name, after_colon) = rest[at + 1..]
        .split_once(':')
        .ok_or_else(|| ParseError::new(ln, format!("expected `:` in {kind} declaration")))?;
    let name = name.trim().to_string();
    let parts = inst::split_asm_top_level(after_colon.trim());
    let first = parts.first().copied().unwrap_or("");
    let (ty_s, init_s) = match first.split_once('=') {
        Some((t, i)) => (t.trim(), Some(i.trim())),
        None => (first.trim(), None),
    };

    let (array_len, ty) = if let Some(inner) = ty_s.strip_prefix('[').and_then(|r| r.strip_suffix(']')) {
        let n = inner
            .split_once('x')
            .filter(|(_, elem)| elem.trim() == "i8")
            .and_then(|(n, _)| n.trim().parse::<usize>().ok())
            .ok_or_else(|| ParseError::new(ln, format!("expected `[N x i8]`, got `{ty_s}`")))?;
        (Some(n), Type::I8)
    } else {
        (None, parse_type(ln, ty_s)?)
    };

    let mut bytes = None;
    let mut int_init = 0i128;
    if let Some(init) = init_s {
        if let Some(hex) = init.strip_prefix("x\"").and_then(|r| r.strip_suffix('"')) {
            bytes = Some(parse_hex_bytes(ln, hex)?);
        } else if init.starts_with('"') {
            let inner = init
                .strip_prefix('"')
                .and_then(|r| r.strip_suffix('"'))
                .ok_or_else(|| ParseError::new(ln, "unterminated string literal"))?;
            bytes = Some(unescape_str(inner));
        } else {
            int_init = parse_int_literal(init)
                .ok_or_else(|| ParseError::new(ln, format!("invalid initializer `{init}`")))?;
        }
    }
    if let (Some(len), Some(b)) = (array_len, &bytes) {
        if b.len() > len {
            return Err(ParseError::new(ln, format!("initializer has {} bytes, but the type holds {len}", b.len())));
        }
    }

    let mut decl = DataDecl {
        name,
        linkage,
        readonly,
        array_len,
        ty,
        bytes,
        int_init,
        align: None,
        relocs: Vec::new(),
        section: None,
        used: false,
        visibility: Visibility::Default,
        fn_const: None,
        space: MemSpace::Generic,
    };
    for attr in parts.iter().skip(1) {
        let attr = attr.trim();
        if let Some(v) = attr.strip_prefix("align=") {
            decl.align = Some(v.trim().parse::<u32>().map_err(|_| ParseError::new(ln, format!("invalid `{attr}`")))?);
        } else if let Some(inner) = attr.strip_prefix("reloc(").and_then(|r| r.strip_suffix(')')) {
            let f: Vec<&str> = inner.split(',').map(str::trim).collect();
            let bad = || ParseError::new(ln, format!("expected `reloc(offset, @sym[, addend])`, got `{attr}`"));
            if f.len() < 2 || f.len() > 3 {
                return Err(bad());
            }
            let off = f[0].parse::<u32>().map_err(|_| bad())?;
            let sym = f[1].strip_prefix('@').ok_or_else(bad)?.to_string();
            let add = match f.get(2) {
                Some(a) => parse_int_literal(a).ok_or_else(bad)? as i64,
                None => 0,
            };
            decl.relocs.push((off, sym, add));
        } else if let Some(inner) = attr.strip_prefix("section(").and_then(|r| r.strip_suffix(')')) {
            decl.section = Some(super::parse_quoted_string(ln, inner)?);
        } else if attr == "used" {
            decl.used = true;
        } else if attr == "hidden" {
            decl.visibility = Visibility::Hidden;
        } else if attr == "protected" {
            decl.visibility = Visibility::Protected;
        } else if let Some(inner) = attr.strip_prefix("fn_const(").and_then(|r| r.strip_suffix(')')) {
            let f: Vec<&str> = inner.split(',').map(str::trim).collect();
            if f.len() != 2 {
                return Err(ParseError::new(ln, "expected `fn_const(index, type)`"));
            }
            let idx = f[0].parse::<u32>().map_err(|_| ParseError::new(ln, "invalid fn_const index"))?;
            decl.fn_const = Some((idx, parse_type(ln, f[1])?));
        } else if let Some(inner) = attr.strip_prefix("space(").and_then(|r| r.strip_suffix(')')) {
            decl.space = MemSpace::from_name(inner.trim())
                .ok_or_else(|| ParseError::new(ln, format!("unknown memory space `{}`", inner.trim())))?;
        } else if !attr.is_empty() {
            return Err(ParseError::new(ln, format!("unknown {kind} attribute `{attr}`")));
        }
    }
    Ok(decl)
}

/// An integer literal: decimal or `0x` hex, optionally negative, `_` separators allowed.
pub(super) fn parse_int_literal(s: &str) -> Option<i128> {
    let s: String = s.trim().chars().filter(|&c| c != '_').collect();
    let (neg, body) = match s.strip_prefix('-') {
        Some(b) => (true, b),
        None => (false, s.strip_prefix('+').unwrap_or(&s)),
    };
    let v = if let Some(h) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
        u128::from_str_radix(h, 16).ok()? as i128
    } else {
        body.parse::<u128>().ok()? as i128
    };
    Some(if neg { v.wrapping_neg() } else { v })
}

fn parse_hex_bytes(ln: usize, hex: &str) -> Result<Vec<u8>, ParseError> {
    let digits: Vec<u8> = hex.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if digits.len() % 2 != 0 {
        return Err(ParseError::new(ln, "odd number of hex digits in `x\"...\"`"));
    }
    let nib = |b: u8| (b as char).to_digit(16).map(|d| d as u8);
    digits
        .chunks(2)
        .map(|p| match (nib(p[0]), nib(p[1])) {
            (Some(h), Some(l)) => Ok(h << 4 | l),
            _ => Err(ParseError::new(ln, "invalid hex digit in `x\"...\"`")),
        })
        .collect()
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
                b'x' if i + 3 < b.len() => {
                    let hex = core::str::from_utf8(&b[i + 2..i + 4]).ok().and_then(|h| u8::from_str_radix(h, 16).ok());
                    if let Some(v) = hex {
                        out.push(v);
                        i += 4;
                        continue;
                    }
                    out.push(b'x');
                }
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

pub(super) struct ExternHeader {
    pub(super) name: String,
    pub(super) call_conv: CallConv,
    pub(super) params: Vec<Type>,
    pub(super) param_attrs: Vec<ParamAttr>,
    pub(super) returns: Vec<Type>,
    pub(super) ret_ext: ArgExt,
    pub(super) is_variadic: bool,
}

pub(super) fn parse_extern_fn(ln: usize, line: &str) -> Result<ExternHeader, ParseError> {
    let fn_pos = line
        .find("fn @")
        .ok_or_else(|| ParseError::new(ln, "expected `fn @name(...)` in extern declaration"))?;
    let prefix = &line[..fn_pos];
    let call_conv = if prefix.contains("cc(c)") {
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
    let rp = matching_paren(rest, lp).ok_or_else(|| ParseError::new(ln, "expected `)` in extern fn"))?;
    let name = rest[..lp].trim().to_string();
    let mut params = Vec::new();
    let mut param_attrs = Vec::new();
    let mut is_variadic = false;
    for p in inst::split_top_level_commas(rest[lp + 1..rp].trim()) {
        if p == "..." {
            is_variadic = true;
        } else if !p.is_empty() {
            let (_, ty, attr) = parse_param(ln, p)?;
            params.push(ty);
            param_attrs.push(attr);
        }
    }
    let (returns, ret_ext) = parse_returns_with_ext(ln, rest[rp + 1..].trim())?;
    Ok(ExternHeader { name, call_conv, params, param_attrs: trim_param_attrs(param_attrs), returns, ret_ext, is_variadic })
}

/// `[%name:] type [byval(size, align)] [sext|zext]`.
pub(super) fn parse_param(ln: usize, p: &str) -> Result<(Option<String>, Type, ParamAttr), ParseError> {
    let (name, rest) = match p.split_once(':') {
        Some((n, r)) if n.trim().starts_with('%') => (Some(n.trim().to_string()), r.trim()),
        _ => (None, p.trim()),
    };
    let (ty_s, attrs_s) = match rest.find(char::is_whitespace) {
        Some(i) => (&rest[..i], rest[i..].trim()),
        None => (rest, ""),
    };
    let ty = parse_type(ln, ty_s)?;
    Ok((name, ty, parse_param_attr(ln, attrs_s)?))
}

/// `byval(size, align)`, `sext`, `zext`, in any order.
pub(super) fn parse_param_attr(ln: usize, s: &str) -> Result<ParamAttr, ParseError> {
    let mut attr = ParamAttr::NONE;
    let mut rest = s.trim();
    while !rest.is_empty() {
        if let Some(r) = rest.strip_prefix("byval(") {
            let close = r.find(')').ok_or_else(|| ParseError::new(ln, "unclosed `byval(`"))?;
            let f: Vec<&str> = r[..close].split(',').map(str::trim).collect();
            let bad = || ParseError::new(ln, format!("expected `byval(size, align)`, got `byval({}`", &r[..=close]));
            if f.len() != 2 {
                return Err(bad());
            }
            attr.byval_size = f[0].parse().map_err(|_| bad())?;
            attr.byval_align = f[1].parse().map_err(|_| bad())?;
            rest = r[close + 1..].trim_start();
        } else if let Some(r) = rest.strip_prefix("sext") {
            attr.ext = ArgExt::Sext;
            rest = r.trim_start();
        } else if let Some(r) = rest.strip_prefix("zext") {
            attr.ext = ArgExt::Zext;
            rest = r.trim_start();
        } else {
            return Err(ParseError::new(ln, format!("unknown parameter attribute `{rest}`")));
        }
    }
    Ok(attr)
}

/// Drops trailing parameters without attributes, so a list with none is empty.
pub(super) fn trim_param_attrs(mut attrs: Vec<ParamAttr>) -> Vec<ParamAttr> {
    while attrs.last() == Some(&ParamAttr::NONE) {
        attrs.pop();
    }
    attrs
}

/// `-> ty [sext|zext]` or `-> (ty, ...)`; nothing for no results.
fn parse_returns_with_ext(ln: usize, s: &str) -> Result<(Vec<Type>, ArgExt), ParseError> {
    let Some(ret_s) = s.strip_prefix("->") else {
        return Ok((Vec::new(), ArgExt::None));
    };
    let ret_s = ret_s.trim();
    let (ret_s, ext) = if let Some(r) = ret_s.strip_suffix("sext") {
        (r.trim(), ArgExt::Sext)
    } else if let Some(r) = ret_s.strip_suffix("zext") {
        (r.trim(), ArgExt::Zext)
    } else {
        (ret_s, ArgExt::None)
    };
    Ok((parse_return_types(ln, ret_s)?, ext))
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
    pub(super) variadic: bool,
    pub(super) section: Option<String>,
    pub(super) param_attrs: Vec<ParamAttr>,
    pub(super) ret_ext: ArgExt,
}

pub(super) fn parse_fn_header(ln: usize, line: &str) -> Result<FnHeader, ParseError> {
    let line = line.strip_suffix('{').unwrap_or(line).trim();
    let fn_pos = line
        .find("fn @")
        .ok_or_else(|| ParseError::new(ln, "expected `fn @name(...)` in function header"))?;
    let mut prefix = &line[..fn_pos];
    // `section("...")` may hold spaces: take it out before splitting on whitespace.
    let mut section = None;
    let prefix_owned;
    if let Some(at) = prefix.find("section(") {
        let close = prefix[at..].rfind(')').map(|c| at + c).ok_or_else(|| ParseError::new(ln, "unclosed `section(`"))?;
        section = Some(super::parse_quoted_string(ln, &prefix[at + 8..close])?);
        prefix_owned = format!("{} {}", &prefix[..at], &prefix[close + 1..]);
        prefix = &prefix_owned;
    }
    let mut variadic = false;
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
            "variadic" => variadic = true,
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
    let mut param_attrs = Vec::new();
    let mut ret_ext = ArgExt::None;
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
        let mut params = Vec::new();
        for p in inst::split_top_level_commas(rest[lp + 1..rp].trim()) {
            if p.is_empty() {
                continue;
            }
            let (pname, ty, attr) = parse_param(ln, p)?;
            let pname = pname.ok_or_else(|| ParseError::new(ln, format!("expected `%name: <ty>` in `{p}`")))?;
            params.push((pname, ty));
            param_attrs.push(attr);
        }
        let (returns, ext) = parse_returns_with_ext(ln, after_rp)?;
        ret_ext = ext;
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
        variadic,
        section,
        param_attrs: trim_param_attrs(param_attrs),
        ret_ext,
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

