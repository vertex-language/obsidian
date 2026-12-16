//! Human-readable `.obs` text parser (`parse_module`).

mod header;
mod inst;
mod target;

pub use self::target::{parse_air_triple, parse_amdgpu_triple, parse_nvptx_triple, DEFAULT_SM};

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

use crate::meta::MemSpace;
use crate::module::Module;
use crate::node::Sym;
use crate::target::Target;
use crate::types::{Linkage, Type};

use self::header::{parse_data_decl, parse_extern_fn, parse_fn_header, DataDecl, FnHeader};
use self::inst::parse_function_body;
use self::target::parse_target_line;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParseError {
    /// 1-based line number where parsing failed.
    pub line: usize,
    /// Human-readable error message.
    pub message: String,
}

impl ParseError {
    fn new(line: usize, message: impl Into<String>) -> Self {
        Self {
            line,
            message: message.into(),
        }
    }
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, ".obs parse error on line {}: {}", self.line, self.message)
    }
}

/// Parses a complete `.obs` text module into an [`ir::Module`](Module).
pub fn parse_module(input: &str) -> Result<Module, ParseError> {
    let lines: Vec<(usize, &str)> = input
        .lines()
        .enumerate()
        .map(|(i, l)| (i + 1, strip_comment(l).trim()))
        .collect();

    let mut idx = 0usize;
    let mut mod_name = String::from("module");
    let mut target = Target::x86_64_linux();

    // Parse optional `module @name` and `target ...` headers:
    while idx < lines.len() {
        let (ln, line) = lines[idx];
        if line.is_empty() {
            idx += 1;
            continue;
        }
        if let Some(rest) = line.strip_prefix("module ") {
            mod_name = rest
                .trim()
                .strip_prefix('@')
                .ok_or_else(|| ParseError::new(ln, "expected `@name` after `module`"))?
                .to_string();
            idx += 1;
        } else if let Some(rest) = line.strip_prefix("target ") {
            target = parse_target_line(ln, rest)?;
            idx += 1;
        } else {
            break;
        }
    }

    let mut module = Module::new(&mod_name, target);
    let mut sym_map: BTreeMap<String, Sym> = BTreeMap::new();

    // Pass 1: Collect top-level declarations (`const`, `global`, `tls`, `extern fn`) and forward-declare functions
    // so mutual/forward calls and symbol references resolve in Pass 2:
    let mut fn_spans: Vec<(usize, usize, Sym, FnHeader)> = Vec::new();
    // Pointer relocations in data, resolved once every symbol is declared:
    let mut pending_relocs: Vec<(Sym, Vec<(u32, String, i64)>, usize)> = Vec::new();

    while idx < lines.len() {
        let (ln, line) = lines[idx];
        if line.is_empty() {
            idx += 1;
            continue;
        }
        if let Some(rest) = line.strip_prefix("global_asm ") {
            let s = parse_quoted_string(ln, rest.trim())?;
            module.add_global_asm(&s);
            idx += 1;
        } else if let Some(rest) = line.strip_prefix("const ") {
            let d = parse_data_decl(ln, "const", rest)?;
            if d.array_len.is_none() || d.linkage.is_some() || d.readonly {
                return Err(ParseError::new(ln, "a const is `const @NAME: [N x i8] = ...`"));
            }
            let sym = module.add_const(&d.name, &d.init_bytes(), d.align.unwrap_or(1));
            if let crate::module::SymKind::Const(ci) = module.symbols[sym.index()].1 {
                d.apply_attrs(&mut module.consts[ci].attrs);
            }
            pending_relocs.push((sym, d.relocs.clone(), ln));
            sym_map.insert(d.name, sym);
            idx += 1;
        } else if let Some(rest) = line.strip_prefix("global ") {
            let d = parse_data_decl(ln, "global", rest)?;
            let sym = add_global(&mut module, ln, &d)?;
            pending_relocs.push((sym, d.relocs.clone(), ln));
            sym_map.insert(d.name, sym);
            idx += 1;
        } else if let Some(rest) = line.strip_prefix("tls ") {
            let d = parse_data_decl(ln, "tls", rest)?;
            let sym = add_tls(&mut module, ln, &d)?;
            pending_relocs.push((sym, d.relocs.clone(), ln));
            sym_map.insert(d.name, sym);
            idx += 1;
        } else if line.starts_with("extern ") && !line.ends_with('{') {
            let e = parse_extern_fn(ln, line)?;
            let sym = module.add_extern_fn(&e.name, e.call_conv, &e.params, &e.returns, e.is_variadic);
            if let crate::module::SymKind::ExternFn(ei) = module.symbols[sym.index()].1 {
                module.extern_fns[ei].param_attrs = e.param_attrs;
                module.extern_fns[ei].ret_ext = e.ret_ext;
            }
            sym_map.insert(e.name, sym);
            idx += 1;
        } else if line.ends_with('{') {
            let hdr = parse_fn_header(ln, line)?;
            let body_start = idx + 1;
            let mut body_end = body_start;
            while body_end < lines.len() && lines[body_end].1 != "}" {
                body_end += 1;
            }
            if body_end >= lines.len() {
                return Err(ParseError::new(ln, format!("unclosed function `@{}`", hdr.name)));
            }
            let param_tys: Vec<Type> = hdr.params.iter().map(|(_, t)| *t).collect();
            let sym = module.declare_function(
                &hdr.name,
                hdr.linkage,
                hdr.call_conv,
                &param_tys,
                &hdr.returns,
            );
            sym_map.insert(hdr.name.clone(), sym);
            fn_spans.push((body_start, body_end, sym, hdr));
            idx = body_end + 1;
        } else {
            return Err(ParseError::new(
                ln,
                format!("unexpected top-level declaration: `{line}`"),
            ));
        }
    }

    for (data_sym, relocs, ln) in pending_relocs {
        for (offset, name, addend) in relocs {
            let target = *sym_map
                .get(&name)
                .ok_or_else(|| ParseError::new(ln, format!("undefined symbol `@{name}` in reloc")))?;
            let r = crate::module::DataReloc { offset, sym: target, addend };
            match module.symbols[data_sym.index()].1 {
                crate::module::SymKind::Const(i) => module.consts[i].relocs.push(r),
                crate::module::SymKind::Global(i) => module.globals[i].relocs.push(r),
                crate::module::SymKind::Tls(i) => module.tls_vars[i].relocs.push(r),
                _ => {}
            }
        }
    }

    // Pass 2: Parse each function body with full symbol table populated:
    for (body_start, body_end, sym, hdr) in fn_spans {
        let func = parse_function_body(&lines[body_start..body_end], &hdr, &sym_map)?;
        module.define_function_body(sym, func);
    }

    Ok(module)
}

/// `global` declarations: a byte array, a scalar, or GPU memory in a `space(...)`.
fn add_global(module: &mut Module, ln: usize, d: &DataDecl) -> Result<Sym, ParseError> {
    let linkage = d.linkage.unwrap_or(Linkage::Export);
    let sym = match (d.space, d.array_len) {
        (MemSpace::Group, Some(len)) => module.add_group_buffer(&d.name, len as u32, d.align.unwrap_or(4)),
        (MemSpace::Private, Some(len)) => module.add_global_bytes_with_linkage(
            &d.name,
            &alloc::vec![0u8; len],
            d.align.unwrap_or(4),
            &[],
            d.linkage.unwrap_or(Linkage::Local),
            false,
        ),
        (MemSpace::Generic, Some(_)) => module.add_global_bytes_with_linkage(
            &d.name,
            &d.init_bytes(),
            d.align.unwrap_or(8),
            &[],
            linkage,
            d.readonly,
        ),
        (MemSpace::Generic, None) => {
            let sym = module.add_global_i64(&d.name, d.int_init as i64, d.align.unwrap_or(8));
            if let crate::module::SymKind::Global(gi) = module.symbols[sym.index()].1 {
                let g = &mut module.globals[gi];
                g.ty = d.ty;
                g.init_bits = d.int_init as u64 & type_mask(d.ty);
                g.linkage = linkage;
                g.is_readonly = d.readonly;
            }
            sym
        }
        (space, _) => {
            return Err(ParseError::new(ln, format!("globals in space({}) are not supported", space.as_str())));
        }
    };
    if let crate::module::SymKind::Global(gi) = module.symbols[sym.index()].1 {
        d.apply_attrs(&mut module.globals[gi].attrs);
    }
    Ok(sym)
}

/// `tls` declarations: a byte array, or a scalar (its bytes are the little-endian value).
fn add_tls(module: &mut Module, ln: usize, d: &DataDecl) -> Result<Sym, ParseError> {
    if d.space != MemSpace::Generic || d.readonly {
        return Err(ParseError::new(ln, "a tls variable takes no `space(...)` or `readonly`"));
    }
    let linkage = d.linkage.unwrap_or(Linkage::Local);
    let sym = if d.array_len.is_some() {
        module.add_tls_bytes_with_linkage(&d.name, &d.init_bytes(), d.align.unwrap_or(4), &[], linkage)
    } else {
        let sym = module.add_tls_i32(&d.name, d.int_init as i32, d.align.unwrap_or(4));
        if let crate::module::SymKind::Tls(ti) = module.symbols[sym.index()].1 {
            let t = &mut module.tls_vars[ti];
            let size = scalar_size(d.ty);
            t.ty = d.ty;
            t.init_bits = d.int_init as u64 & type_mask(d.ty);
            t.bytes = (d.int_init as u128).to_le_bytes()[..size.min(16)].to_vec();
            t.linkage = linkage;
        }
        sym
    };
    if let crate::module::SymKind::Tls(ti) = module.symbols[sym.index()].1 {
        d.apply_attrs(&mut module.tls_vars[ti].attrs);
    }
    Ok(sym)
}

/// Bytes of a scalar of `ty` (pointers count as 8).
fn scalar_size(ty: Type) -> usize {
    ty.fixed_bits().map_or(8, |b| (usize::from(b) + 7) / 8).max(1)
}

/// The bits a scalar of `ty` keeps (`init_bits` is stored zero-extended).
fn type_mask(ty: Type) -> u64 {
    match scalar_size(ty) {
        1 => 0xff,
        2 => 0xffff,
        4 => 0xffff_ffff,
        _ => u64::MAX,
    }
}

pub(super) fn parse_quoted_string(ln: usize, s: &str) -> Result<String, ParseError> {
    let trimmed = s.trim();
    if !trimmed.starts_with('"') || !trimmed.ends_with('"') || trimmed.len() < 2 {
        return Err(ParseError::new(ln, format!("expected quoted string, got `{s}`")));
    }
    let inner = &trimmed[1..trimmed.len() - 1];
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('r') => out.push('\r'),
                Some('\\') => out.push('\\'),
                Some('"') => out.push('"'),
                Some(other) => out.push(other),
                None => out.push('\\'),
            }
        } else {
            out.push(ch);
        }
    }
    Ok(out)
}

pub(super) fn strip_comment(line: &str) -> &str {
    let mut in_quotes = false;
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'"' && (i == 0 || bytes[i - 1] != b'\\') {
            in_quotes = !in_quotes;
        } else if !in_quotes {
            if bytes[i] == b';' || (bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/')
            {
                return &line[..i];
            }
        }
        i += 1;
    }
    line
}


pub(super) fn parse_type(ln: usize, s: &str) -> Result<Type, ParseError> {
    match s.trim() {
        "void" => Ok(Type::Void),
        "i1" => Ok(Type::I1),
        "i8" => Ok(Type::I8),
        "i16" => Ok(Type::I16),
        "i32" => Ok(Type::I32),
        "i64" => Ok(Type::I64),
        "i128" => Ok(Type::I128),
        "f16" => Ok(Type::F16),
        "bf16" => Ok(Type::Bf16),
        "f32" => Ok(Type::F32),
        "f64" => Ok(Type::F64),
        "ptr" => Ok(Type::Ptr),
        "v32" => Ok(Type::V32),
        "v64" => Ok(Type::V64),
        "v128" => Ok(Type::V128),
        "handle" => Ok(Type::Handle),
        other => Err(ParseError::new(ln, format!("unknown type `{other}`"))),
    }
}


pub(super) fn parse_return_types(ln: usize, s: &str) -> Result<Vec<Type>, ParseError> {
    let s = s.trim();
    if s.is_empty() {
        return Ok(Vec::new());
    }
    if let Some(inner) = s.strip_prefix('(').and_then(|x| x.strip_suffix(')')) {
        let mut out = Vec::new();
        for part in inner.split(',') {
            let p = part.trim();
            if !p.is_empty() {
                out.push(parse_type(ln, p)?);
            }
        }
        Ok(out)
    } else {
        Ok(alloc::vec![parse_type(ln, s)?])
    }
}


pub(super) fn parse_param_list(ln: usize, s: &str) -> Result<Vec<(String, Type)>, ParseError> {
    let s = s.trim();
    if s.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for part in s.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let (vname, ty_s) = p
            .split_once(':')
            .ok_or_else(|| ParseError::new(ln, format!("expected `%name: <ty>` in `{p}`")))?;
        out.push((vname.trim().to_string(), parse_type(ln, ty_s)?));
    }
    Ok(out)
}

