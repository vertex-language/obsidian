//! `#![no_std]` `.obs` Text Parser (`parse_module`).
//!
//! Parses human-readable `.obs` IR text (including round-tripping output produced by
//! [`crate::fmt`]) directly into a verified [`Module`] with zero external dependencies.

mod inst;
use inst::parse_function_body;

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

use crate::meta::{Access, InlineAttr, KernelAttrs, KernelParam, MemSpace, OptAttr};
use crate::module::Module;
use crate::node::Sym;
use crate::target::{Abi, Arch, ObjFormat, Os, Target, TlsModel};
use crate::types::{CallConv, Linkage, Type, Visibility};

/// Error returned when parsing `.obs` text fails.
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
            let (name, bytes, align) = parse_const_decl(ln, rest)?;
            let sym = module.add_const(&name, &bytes, align);
            sym_map.insert(name, sym);
            idx += 1;
        } else if let Some(rest) = line.strip_prefix("global ").filter(|r| r.contains("space(")) {
            let (name, size, align, space) = parse_space_global_decl(ln, rest)?;
            let sym = if space == MemSpace::Group {
                module.add_group_buffer(&name, size, align)
            } else {
                return Err(ParseError::new(ln, format!("globals in space({}) are not supported", space.as_str())));
            };
            sym_map.insert(name, sym);
            idx += 1;
        } else if let Some(rest) = line.strip_prefix("global ") {
            let (name, init_i64, align) = parse_global_decl(ln, rest)?;
            let sym = module.add_global_i64(&name, init_i64, align);
            sym_map.insert(name, sym);
            idx += 1;
        } else if let Some(rest) = line.strip_prefix("tls ") {
            let (name, init_i32, bytes_opt, align) = parse_tls_decl(ln, rest)?;
            let sym = if let Some(bytes) = bytes_opt {
                module.add_tls_bytes_with_linkage(&name, &bytes, align, &[], Linkage::Local)
            } else {
                module.add_tls_i32(&name, init_i32, align)
            };
            sym_map.insert(name, sym);
            idx += 1;
        } else if line.starts_with("extern ") && !line.ends_with('{') {
            let (name, cc, params, returns, is_variadic) = parse_extern_fn(ln, line)?;
            let sym = module.add_extern_fn(&name, cc, &params, &returns, is_variadic);
            sym_map.insert(name, sym);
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

    // Pass 2: Parse each function body with full symbol table populated:
    for (body_start, body_end, sym, hdr) in fn_spans {
        let func = parse_function_body(&lines[body_start..body_end], &hdr, &sym_map)?;
        module.define_function_body(sym, func);
    }

    Ok(module)
}

fn parse_quoted_string(ln: usize, s: &str) -> Result<String, ParseError> {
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

fn strip_comment(line: &str) -> &str {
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

fn parse_target_line(ln: usize, rest: &str) -> Result<Target, ParseError> {
    let trimmed = rest.trim().trim_matches('"');
    if !trimmed.contains('=') {
        return match trimmed {
            "x86_64-linux" | "x86_64-unknown-linux-gnu" => Ok(Target::x86_64_linux()),
            "x86_64-macos" | "x86_64-apple-darwin" => Ok(Target::x86_64_macos()),
            "x86_64-windows" | "x86_64-pc-windows-msvc" => Ok(Target::x86_64_windows()),
            "aarch64-linux" | "aarch64-unknown-linux-gnu" => Ok(Target::aarch64_linux()),
            "aarch64-macos" | "aarch64-apple-darwin" | "arm64-macos" | "arm64-apple-darwin" => {
                Ok(Target::aarch64_macos())
            }
            "aarch64-windows" | "aarch64-pc-windows-msvc" => Ok(Target::aarch64_windows()),
            "aarch64-android" | "aarch64-linux-android" => Ok(Target::aarch64_android()),
            "x86_64-android" | "x86_64-linux-android" => Ok(Target::x86_64_android()),
            t if t.starts_with("nvptx64") => parse_nvptx_triple(t)
                .ok_or_else(|| ParseError::new(ln, format!("unknown target triple `{trimmed}`"))),
            t if t.starts_with("air64") => parse_air_triple(t)
                .ok_or_else(|| ParseError::new(ln, format!("unknown target triple `{trimmed}`"))),
            _ => Err(ParseError::new(
                ln,
                format!("unknown target triple `{trimmed}`"),
            )),
        };
    }

    let mut arch = Arch::X86_64;
    let mut os = Os::Linux;
    let mut abi = Abi::SysV64;
    let mut feat_spec: Option<String> = None;
    let mut tls_model_override: Option<TlsModel> = None;
    let mut os_version = (0u8, 0u8);
    let mut gpu = 0u16;
    for part in split_target_kvs(rest) {
        let kv = part.trim();
        if let Some((k, v)) = kv.split_once('=') {
            let v = v.trim().trim_matches('"');
            match k.trim() {
                "arch" => {
                    arch = match v {
                        "x86_64" => Arch::X86_64,
                        "x86_32" => Arch::X86_32,
                        "aarch64" => Arch::AArch64,
                        "systemz" => Arch::SystemZ,
                        "m68k" => Arch::M68k,
                        "riscv64" => Arch::Riscv64,
                        "wasm32" => Arch::Wasm32,
                        "wasm64" => Arch::Wasm64,
                        "air64" => Arch::Air64,
                        "nvptx64" => Arch::NvPtx64,
                        _ => return Err(ParseError::new(ln, format!("unknown arch `{v}`"))),
                    };
                }
                "os" => {
                    os = match v {
                        "linux" => Os::Linux,
                        "macos" => Os::MacOs,
                        "windows" => Os::Windows,
                        "freebsd" => Os::FreeBsd,
                        "ios" => Os::Ios,
                        "android" => Os::Android,
                        "wasi" => Os::Wasi,
                        "cuda" => Os::Cuda,
                        "none" | "bare" => Os::None,
                        _ => return Err(ParseError::new(ln, format!("unknown os `{v}`"))),
                    };
                }
                "abi" => {
                    abi = match v {
                        "none" => Abi::None,
                        "sysv64" => Abi::SysV64,
                        "darwin" | "darwin_arm64" => Abi::Darwin,
                        "msvc" | "win64" => Abi::Msvc,
                        "gnu" | "aapcs64" | "s390x" => Abi::Gnu,
                        "musl" => Abi::Musl,
                        "eabi" | "m68k" => Abi::Eabi,
                        _ => return Err(ParseError::new(ln, format!("unknown abi `{v}`"))),
                    };
                }
                "features" => {
                    feat_spec = Some(v.to_string());
                }
                "gpu" => {
                    gpu = parse_sm(v).ok_or_else(|| ParseError::new(ln, format!("invalid gpu `{v}` (expected sm_NN)")))?;
                }
                "os_version" | "ptx" => {
                    os_version = parse_os_version(v)
                        .ok_or_else(|| ParseError::new(ln, format!("invalid os_version `{v}`")))?;
                }
                "tls" => {
                    tls_model_override = Some(match v {
                        "native" => TlsModel::Native,
                        "emulated" => TlsModel::Emulated,
                        _ => return Err(ParseError::new(ln, format!("unknown tls model `{v}`"))),
                    });
                }
                _ => {}
            }
        }
    }
    let obj_format = match os {
        _ if arch == Arch::Air64 => ObjFormat::MetalLib,
        _ if arch == Arch::NvPtx64 => ObjFormat::Ptx,
        Os::MacOs | Os::Ios => ObjFormat::MachO,
        Os::Windows => ObjFormat::Coff,
        Os::Wasi => ObjFormat::Wasm,
        _ => ObjFormat::Elf,
    };
    let mut target =
        Target::new(arch, os, abi, obj_format).with_os_version(os_version.0, os_version.1).with_gpu(gpu);
    if arch == Arch::NvPtx64 && gpu == 0 {
        target = target.with_gpu(DEFAULT_SM);
    }
    if let Some(tm) = tls_model_override {
        target = target.with_tls_model(tm);
    }
    if let Some(ref fs) = feat_spec {
        if !target.apply_feature_flags(fs) {
            return Err(ParseError::new(ln, format!("unknown target feature(s) `{fs}`")));
        }
    }
    Ok(target)
}

/// `MAJOR[.MINOR[.PATCH]]` -> `(major, minor)`.
fn parse_os_version(s: &str) -> Option<(u8, u8)> {
    let mut it = s.split('.');
    let major = it.next()?.parse::<u8>().ok()?;
    let minor = match it.next() {
        Some(m) => m.parse::<u8>().ok()?,
        None => 0,
    };
    Some((major, minor))
}

/// The SM `nvptx64` targets get when none is named.
pub const DEFAULT_SM: u16 = 75;

/// `sm_75`, `sm75` or `75` -> 75.
fn parse_sm(s: &str) -> Option<u16> {
    let n = s.strip_prefix("sm_").or_else(|| s.strip_prefix("sm")).unwrap_or(s);
    let n = n.trim_end_matches(|c: char| c.is_ascii_alphabetic());
    n.parse::<u16>().ok().filter(|&v| v >= 10)
}

/// Parses an NVIDIA target: `nvptx64`, `nvptx64-nvidia-cuda`, `nvptx64-sm80`,
/// `nvptx64-sm_80`, `nvptx64-sm80-ptx8.0`.
pub fn parse_nvptx_triple(t: &str) -> Option<Target> {
    let rest = t.strip_prefix("nvptx64")?;
    let rest = rest.strip_prefix("-nvidia-cuda").unwrap_or(rest);
    let mut sm = DEFAULT_SM;
    let mut ptx = (0u8, 0u8);
    for part in rest.split('-').filter(|p| !p.is_empty()) {
        if let Some(v) = part.strip_prefix("ptx") {
            ptx = parse_os_version(v)?;
        } else if part.starts_with("sm") {
            sm = parse_sm(part)?;
        } else {
            return None;
        }
    }
    Some(Target::nvptx64_cuda(sm, ptx))
}

/// `air64-macos13`, `air64-macos14.2`, `air64-apple-macosx13.0.0`, or `air64_v25-apple-macosx13.0.0`.
pub fn parse_air_triple(t: &str) -> Option<Target> {
    let rest = t.strip_prefix("air64")?;
    let rest = match rest.strip_prefix("_v") {
        Some(r) => &r[r.find('-')?..],
        None => rest,
    };
    let rest = rest.strip_prefix('-')?;
    let rest = rest.strip_prefix("apple-").unwrap_or(rest);
    let ver = rest.strip_prefix("macosx").or_else(|| rest.strip_prefix("macos"))?;
    let (major, minor) = parse_os_version(ver)?;
    Some(Target::air64_macos(major, minor))
}

fn split_target_kvs(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut in_quotes = false;
    let mut start = 0usize;
    for (i, b) in s.bytes().enumerate() {
        if b == b'"' {
            in_quotes = !in_quotes;
        } else if b == b',' && !in_quotes {
            out.push(&s[start..i]);
            start = i + 1;
        }
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}

fn parse_type(ln: usize, s: &str) -> Result<Type, ParseError> {
    match s.trim() {
        "void" => Ok(Type::Void),
        "i1" => Ok(Type::I1),
        "i8" => Ok(Type::I8),
        "i16" => Ok(Type::I16),
        "i32" => Ok(Type::I32),
        "i64" => Ok(Type::I64),
        "i128" => Ok(Type::I128),
        "f32" => Ok(Type::F32),
        "f64" => Ok(Type::F64),
        "ptr" => Ok(Type::Ptr),
        "v128" => Ok(Type::V128),
        other => Err(ParseError::new(ln, format!("unknown type `{other}`"))),
    }
}

fn parse_const_decl(ln: usize, rest: &str) -> Result<(String, Vec<u8>, u32), ParseError> {
    // `const @NAME: [N x i8], align=M` or `const @NAME: [N x i8] = "str", align=M`
    let (name_part, after_colon) = rest
        .split_once(':')
        .ok_or_else(|| ParseError::new(ln, "expected `:` in const declaration"))?;
    let name = name_part
        .trim()
        .strip_prefix('@')
        .ok_or_else(|| ParseError::new(ln, "expected `@name` in const declaration"))?
        .to_string();
    let align = extract_align(after_colon).unwrap_or(1);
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
    Ok((name, bytes, align))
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

fn parse_global_decl(ln: usize, rest: &str) -> Result<(String, i64, u32), ParseError> {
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
fn parse_space_global_decl(ln: usize, rest: &str) -> Result<(String, u32, u32, MemSpace), ParseError> {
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

fn parse_tls_decl(ln: usize, rest: &str) -> Result<(String, i32, Option<Vec<u8>>, u32), ParseError> {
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

fn parse_return_types(ln: usize, s: &str) -> Result<Vec<Type>, ParseError> {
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

fn parse_extern_fn(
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

struct FnHeader {
    name: String,
    linkage: Linkage,
    visibility: Visibility,
    call_conv: CallConv,
    inline: InlineAttr,
    opt: OptAttr,
    cold: bool,
    noreturn: bool,
    no_prologue: bool,
    align: u16,
    params: Vec<(String, Type)>,
    returns: Vec<Type>,
    kernel: Option<KernelAttrs>,
}

fn parse_fn_header(ln: usize, line: &str) -> Result<FnHeader, ParseError> {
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
    let mut is_kernel = false;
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
            "kernel" => is_kernel = true,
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
    let (params, kernel) = if is_kernel {
        let (params, bindings) = parse_kernel_params(ln, &rest[lp + 1..rp])?;
        (params, Some(KernelAttrs { params: bindings, max_threads }))
    } else {
        (parse_param_list(ln, &rest[lp + 1..rp])?, None)
    };
    let after_rp = rest[rp + 1..].trim();
    let returns = if let Some(ret_s) = after_rp.strip_prefix("->") {
        parse_return_types(ln, ret_s)?
    } else {
        Vec::new()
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

fn parse_param_list(ln: usize, s: &str) -> Result<Vec<(String, Type)>, ParseError> {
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

