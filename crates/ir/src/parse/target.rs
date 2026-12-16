//! Target specification and GPU triple parsers (`air64-*`, `nvptx64-*`, `amdgpu-*`, `target arch=...`).

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::target::{Abi, AmdGpuFeatures, AmdGpuProc, Arch, ObjFormat, Os, Target, TlsModel};
use super::ParseError;

pub(super) fn parse_target_line(ln: usize, rest: &str) -> Result<Target, ParseError> {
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
            "systemz-linux" | "s390x-linux" | "s390x-unknown-linux-gnu" => Ok(Target::systemz_linux()),
            "m68k-bare" | "m68k-none" | "m68k-unknown-none-elf" => Ok(Target::m68k_bare()),
            "riscv64-linux" | "riscv64gc-unknown-linux-gnu" => Ok(Target::riscv64_linux()),
            "wasm32-wasi" | "wasm32-wasip1" => Ok(Target::wasm32_wasi()),
            t if t.starts_with("nvptx64") => parse_nvptx_triple(t)
                .ok_or_else(|| ParseError::new(ln, format!("unknown target triple `{trimmed}`"))),
            t if t.starts_with("amdgpu") || t.starts_with("amdgcn") => parse_amdgpu_triple(t)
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
    let mut gpu_name: Option<String> = None;
    let mut os_set = false;
    let mut code_object: Option<u8> = None;
    let mut wave: Option<u32> = None;
    for part in split_target_kvs(rest) {
        let kv = part.trim();
        if let Some((k, v)) = kv.split_once('=') {
            let v = v.trim().trim_matches('"');
            match k.trim() {
                "arch" => {
                    arch = arch_from_name(v)
                        .ok_or_else(|| ParseError::new(ln, format!("unknown arch `{v}`")))?;
                }
                "os" => {
                    os_set = true;
                    os = match v {
                        "linux" => Os::Linux,
                        "macos" => Os::MacOs,
                        "windows" => Os::Windows,
                        "freebsd" => Os::FreeBsd,
                        "ios" => Os::Ios,
                        "visionos" | "xros" => Os::VisionOs,
                        "android" => Os::Android,
                        "wasi" => Os::Wasi,
                        "cuda" => Os::Cuda,
                        "amdhsa" => Os::AmdHsa,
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
                    gpu_name = Some(v.to_string());
                }
                "co" => {
                    code_object = Some(
                        v.parse::<u8>()
                            .ok()
                            .filter(|c| matches!(c, 5 | 6))
                            .ok_or_else(|| ParseError::new(ln, format!("invalid co `{v}` (expected 5 or 6)")))?,
                    );
                }
                "wave" => {
                    wave = Some(match v {
                        "32" => 32,
                        "64" => 64,
                        _ => return Err(ParseError::new(ln, format!("invalid wave `{v}` (expected 32 or 64)"))),
                    });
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
    if arch == Arch::AmdGpu {
        if os_set && os != Os::AmdHsa {
            return Err(ParseError::new(ln, format!("amdgpu needs os=amdhsa, not `{}`", os.as_str())));
        }
        let name = gpu_name.ok_or_else(|| ParseError::new(ln, "amdgpu needs gpu=gfxNNNN"))?;
        let proc = AmdGpuProc::from_name(&name)
            .ok_or_else(|| ParseError::new(ln, format!("unknown amdgpu processor `{name}`")))?;
        let mut features = 0u64;
        if let Some(fs) = feat_spec.as_deref() {
            let mut t = Target::new(Arch::AmdGpu, Os::AmdHsa, Abi::None, ObjFormat::Hsaco);
            if !t.apply_feature_flags(fs) {
                return Err(ParseError::new(ln, format!("unknown target feature(s) `{fs}`")));
            }
            features = t.features;
        }
        match wave {
            Some(32) if proc.family.wave64_only() => {
                return Err(ParseError::new(ln, format!("{} runs only 64-lane waves", proc.name)));
            }
            Some(32) => features &= !AmdGpuFeatures::WAVE64,
            Some(_) => features |= AmdGpuFeatures::WAVE64,
            None => {}
        }
        let co = code_object.unwrap_or(proc.min_code_object());
        if co < proc.min_code_object() {
            return Err(ParseError::new(ln, format!("{} needs co={}", proc.name, proc.min_code_object())));
        }
        return Ok(Target::amdgpu(proc, features, co));
    }
    let gpu = match gpu_name {
        Some(v) => parse_sm(&v).ok_or_else(|| ParseError::new(ln, format!("invalid gpu `{v}` (expected sm_NN)")))?,
        None => 0,
    };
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

/// Parses an AMD target: `amdgpu-gfx1100`, `amdgpu-gfx11-generic`, `amdgpu-gfx1100-wave64`,
/// `amdgpu-gfx1100-co6`, and LLVM's target IDs `amdgcn-amd-amdhsa--gfx90a:sramecc+:xnack-`
/// (also with `-unknown-` in place of `--`).
pub fn parse_amdgpu_triple(t: &str) -> Option<Target> {
    let rest = t.strip_prefix("amdgpu").or_else(|| t.strip_prefix("amdgcn"))?;
    let rest = rest.strip_prefix("-amd-amdhsa").unwrap_or(rest);
    // `-unknown-gfx…` and `--gfx…` (an empty environment) after the vendor and OS.
    let rest = rest.strip_prefix("-unknown").unwrap_or(rest);
    let rest = rest.strip_prefix("--").or_else(|| rest.strip_prefix('-'))?;
    // The longest processor name that starts `rest`, since `gfx11-generic` contains a `-`.
    let proc = crate::target::AMDGPU_PROCS
        .iter()
        .filter(|p| rest.starts_with(p.name))
        .max_by_key(|p| p.name.len())
        .copied()?;
    let mut tail = &rest[proc.name.len()..];
    let mut features = 0u64;
    // Target-ID features: `:xnack+`, `:sramecc-`.
    while let Some(after) = tail.strip_prefix(':') {
        // Each feature ends at its sign, so a `-` right after it is a suffix separator.
        let end = after.find(['+', '-'])? + 1;
        let tok = &after[..end];
        let (name, on) = match tok.as_bytes().last()? {
            b'+' => (&tok[..tok.len() - 1], true),
            b'-' => (&tok[..tok.len() - 1], false),
            _ => return None,
        };
        if !matches!(name, "xnack" | "sramecc") || !AmdGpuFeatures::apply(&mut features, name, on) {
            return None;
        }
        tail = &after[end..];
    }
    let mut co = proc.min_code_object();
    for part in tail.split('-').filter(|p| !p.is_empty()) {
        match part {
            "wave64" => features |= AmdGpuFeatures::WAVE64,
            "wave32" if !proc.family.wave64_only() => {}
            "co5" | "co6" => co = part.as_bytes()[2] - b'0',
            _ => return None,
        }
    }
    if co < proc.min_code_object() {
        return None;
    }
    Some(Target::amdgpu(proc, features, co))
}

/// `air64-macos13`, `air64-ios17`, `air64-visionos2`, `air64-xros1`, `air64-apple-macosx13.0.0`, etc.
pub fn parse_air_triple(t: &str) -> Option<Target> {
    let rest = t.strip_prefix("air64")?;
    let rest = match rest.strip_prefix("_v") {
        Some(r) => &r[r.find('-')?..],
        None => rest,
    };
    let rest = rest.strip_prefix('-')?;
    let rest = rest.strip_prefix("apple-").unwrap_or(rest);
    if let Some(ver) = rest.strip_prefix("macosx").or_else(|| rest.strip_prefix("macos")) {
        let (major, minor) = parse_os_version(ver)?;
        return Some(Target::air64_macos(major, minor));
    }
    if let Some(ver) = rest.strip_prefix("ios") {
        let (major, minor) = parse_os_version(ver)?;
        return Some(Target::air64_ios(major, minor));
    }
    if let Some(ver) = rest.strip_prefix("visionos").or_else(|| rest.strip_prefix("xros")) {
        let (major, minor) = parse_os_version(ver)?;
        return Some(Target::air64_visionos(major, minor));
    }
    None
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


/// Every architecture, so the parser accepts each name [`Arch::as_str`] prints.
const ALL_ARCHES: [Arch; 30] = [
    Arch::X86_64, Arch::X86_32, Arch::AArch64, Arch::SystemZ, Arch::M68k, Arch::Arm,
    Arch::Thumb2, Arch::PowerPC64, Arch::Sparc64, Arch::Riscv64, Arch::Riscv32,
    Arch::LoongArch64, Arch::Mips64, Arch::Lanai, Arch::Arc, Arch::CSky, Arch::AmdGpu,
    Arch::NvPtx64, Arch::SpirV, Arch::DirectX, Arch::Ve, Arch::Wasm32, Arch::Wasm64, Arch::Bpf,
    Arch::Hexagon, Arch::Avr, Arch::Msp430, Arch::XCore, Arch::Xtensa, Arch::Air64,
];

/// An `arch=` value: a canonical name, or one of the aliases `x86_32`, `arm64` and `s390x`.
fn arch_from_name(v: &str) -> Option<Arch> {
    match v {
        "x86_32" => Some(Arch::X86_32),
        "arm64" => Some(Arch::AArch64),
        "s390x" => Some(Arch::SystemZ),
        _ => ALL_ARCHES.iter().copied().find(|a| a.as_str() == v),
    }
}
