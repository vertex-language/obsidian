//! Standalone `obsidian` CLI (`verify`, `opt`, `compile`, `build`, `run`) for `.obs` Bedrock SSA IR files.

use std::env;
use std::fs;
use std::process;

use obsidian::{codegen_air, codegen_amdgpu, codegen_nvptx, ir, jit, ld, obj, opt};

fn usage() -> ! {
    eprintln!(
        "Obsidian Compiler Toolkit CLI\n\
         \n\
         USAGE:\n\
           obsidian verify  <input.obs> [--strict]\n\
           obsidian opt     <input.obs> [-O0|-O1|-O2|-O3] [-o <output.obs>]\n\
           obsidian compile <input.obs> [--target=<t>] [-O0|-O1|-O2|-O3] [-o <output.o>]\n\
                            [--emit=metallib|air|air-ll|ptx|hsaco|asm] [--fast-math]   (GPU targets)\n\
           obsidian build   <inputs.obs...> [--target=<t>] [--features=<spec>] [-O0|-O1|-O2|-O3] [--entry=<name>]\n\
                            [--dynamic | --pie | --shared [--soname=<name>]] [--lib=<path[:sym1,sym2]>] [--no-sign] [-o <out>]\n\
           obsidian run     <input.obs> [-O0|-O1|-O2|-O3] [--fn=<name>]\n\
         \n\
         TARGETS:\n\
           x86_64-linux | x86_64-macos | x86_64-windows |\n\
           aarch64-linux | aarch64-macos | aarch64-windows |\n\
           air64-macos13 | air64-macos14 | air64-macos15 | air64-macos26   (Apple GPU, .metallib)\n\
           nvptx64 | nvptx64-sm80 | nvptx64-sm90 | nvptx64-sm86-ptx7.1   (NVIDIA GPU, .ptx; default sm_75)\n\
           amdgpu-gfx1100 | amdgpu-gfx1201 | amdgpu-gfx11-generic | amdgpu-gfx12-generic |\n\
           amdgpu-gfx942 | amdgpu-gfx9-4-generic   (AMD GPU, .hsaco)"
    );
    process::exit(2);
}

fn parse_target_flag(s: &str) -> Option<ir::Target> {
    match s {
        "x86_64-linux" | "x86_64-unknown-linux-gnu" => Some(ir::Target::x86_64_linux()),
        "x86_64-macos" | "x86_64-apple-darwin" => Some(ir::Target::x86_64_macos()),
        "x86_64-windows" | "x86_64-pc-windows-msvc" => Some(ir::Target::x86_64_windows()),
        "aarch64-linux" | "aarch64-unknown-linux-gnu" => Some(ir::Target::aarch64_linux()),
        "aarch64-macos" | "aarch64-apple-darwin" | "arm64-macos" | "arm64-apple-darwin" => {
            Some(ir::Target::aarch64_macos())
        }
        "aarch64-windows" | "aarch64-pc-windows-msvc" => Some(ir::Target::aarch64_windows()),
        "systemz-linux" | "s390x-linux" | "s390x-unknown-linux-gnu" => {
            Some(ir::Target::systemz_linux())
        }
        "m68k" | "m68k-bare" | "m68k-unknown-none" => Some(ir::Target::m68k_bare()),
        "air64" | "air64-macos" => Some(ir::Target::air64_macos(13, 0)),
        s if s.starts_with("air64") => ir::parse_air_triple(s),
        s if s.starts_with("nvptx64") => ir::parse_nvptx_triple(s),
        s if s.starts_with("amdgpu") || s.starts_with("amdgcn") => ir::parse_amdgpu_triple(s),
        _ => None,
    }
}

fn parse_lib_spec(spec: &str) -> ld::DynamicLib {
    if let Some((name, syms)) = spec.split_once(':') {
        let sym_list: Vec<&str> = syms
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if sym_list.is_empty() {
            ld::DynamicLib::wildcard(name.trim())
        } else {
            ld::DynamicLib::with_symbols(name.trim(), &sym_list)
        }
    } else {
        ld::DynamicLib::wildcard(spec.trim())
    }
}

fn default_dynamic_lib(target: ir::Target) -> ld::DynamicLib {
    match target.obj_format {
        ir::ObjFormat::MachO => ld::DynamicLib::wildcard("/usr/lib/libSystem.B.dylib"),
        ir::ObjFormat::Coff => ld::DynamicLib::wildcard("kernel32.dll"),
        _ => ld::DynamicLib::wildcard("libc.so.6"),
    }
}

fn default_entry_point(target: ir::Target, artifacts: &[obj::Artifact]) -> String {
    let preferred = match target.obj_format {
        ir::ObjFormat::MachO => "main",
        ir::ObjFormat::Coff => "mainCRTStartup",
        _ => "_start",
    };
    let has_sym = |name: &str| {
        artifacts.iter().any(|art| {
            art.symbols
                .iter()
                .any(|s| s.name == name && s.section == Some(obj::SectionId::Text))
        })
    };
    if has_sym(preferred) {
        preferred.to_string()
    } else if has_sym("main") {
        "main".to_string()
    } else {
        preferred.to_string()
    }
}

fn host_target() -> ir::Target {
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        ir::Target::aarch64_macos()
    }
    #[cfg(all(target_arch = "x86_64", target_os = "macos"))]
    {
        ir::Target::x86_64_macos()
    }
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    {
        ir::Target::aarch64_linux()
    }
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        ir::Target::x86_64_linux()
    }
    #[cfg(all(target_arch = "x86_64", target_os = "windows"))]
    {
        ir::Target::x86_64_windows()
    }
    #[cfg(all(target_arch = "aarch64", target_os = "windows"))]
    {
        ir::Target::aarch64_windows()
    }
}

fn load_and_verify_module(
    input_path: &str,
    target_override: Option<ir::Target>,
    feature_flags: Option<&str>,
    strict: bool,
) -> ir::Module {
    let src = fs::read_to_string(input_path).unwrap_or_else(|e| {
        eprintln!("error reading `{input_path}`: {e}");
        process::exit(1);
    });

    let mut module = ir::parse_module(&src).unwrap_or_else(|e| {
        eprintln!("{input_path}: {e}");
        process::exit(1);
    });
    if let Some(t) = target_override {
        module.target = t;
    }
    if let Some(flags) = feature_flags {
        if !module.target.apply_feature_flags(flags) {
            eprintln!("error: unknown target feature(s) `{flags}` for arch `{}`", module.target.arch.as_str());
            process::exit(2);
        }
    }

    let verify_opts = if strict {
        ir::VerifyOptions::STRICT
    } else {
        ir::VerifyOptions::default()
    };

    if let Err(errs) = ir::verify_module_with_options(&module, verify_opts) {
        for err in &errs {
            eprintln!("{input_path}: {err}");
        }
        process::exit(1);
    }

    module
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() < 2 {
        usage();
    }

    let cmd = args[0].as_str();
    let mut input_paths: Vec<String> = Vec::new();
    let mut opt_level = opt::OptLevel::None;
    let mut out_path: Option<String> = None;
    let mut target_override: Option<ir::Target> = None;
    let mut feature_flags: Option<String> = None;
    let mut entry_fn: Option<String> = None;
    let mut strict = false;
    let mut dynamic = false;
    let mut pie = false;
    let mut shared = false;
    let mut soname: Option<String> = None;
    let mut dynamic_libs: Vec<ld::DynamicLib> = Vec::new();
    let mut no_sign = false;
    let mut emit: Option<String> = None;
    let mut fast_math = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-O0" => opt_level = opt::OptLevel::None,
            "-O1" => opt_level = opt::OptLevel::Basic,
            "-Os" => opt_level = opt::OptLevel::Size,
            "-Oz" => opt_level = opt::OptLevel::SizeMin,
            "-O2" | "-O" => opt_level = opt::OptLevel::Default,
            "-O3" => opt_level = opt::OptLevel::Aggressive,
            "--strict" => strict = true,
            "--dynamic" => dynamic = true,
            "--pie" => pie = true,
            "--shared" => shared = true,
            "--no-sign" => no_sign = true,
            "--fast-math" => fast_math = true,
            s if s.starts_with("--emit=") => {
                emit = Some(s["--emit=".len()..].to_string());
            }
            "-o" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: expected output path after `-o`");
                    process::exit(2);
                }
                out_path = Some(args[i].clone());
            }
            s if s.starts_with("--target=") => {
                let t = &s["--target=".len()..];
                target_override = Some(parse_target_flag(t).unwrap_or_else(|| {
                    eprintln!("error: unknown target `{t}`");
                    process::exit(2);
                }));
            }
            s if s.starts_with("--features=") => {
                feature_flags = Some(s["--features=".len()..].to_string());
            }
            s if s.starts_with("--soname=") => {
                soname = Some(s["--soname=".len()..].to_string());
            }
            s if s.starts_with("--fn=") => {
                entry_fn = Some(s["--fn=".len()..].to_string());
            }
            s if s.starts_with("--entry=") => {
                entry_fn = Some(s["--entry=".len()..].to_string());
            }
            s if s.starts_with("--lib=") => {
                dynamic = true;
                dynamic_libs.push(parse_lib_spec(&s["--lib=".len()..]));
            }
            other if other.starts_with('-') => {
                eprintln!("error: unknown option `{other}`");
                usage();
            }
            path => input_paths.push(path.to_string()),
        }
        i += 1;
    }

    if input_paths.is_empty() {
        eprintln!("error: expected at least one `.obs` input file");
        usage();
    }

    if cmd == "build" {
        let mut artifacts: Vec<obj::Artifact> = Vec::with_capacity(input_paths.len());
        let mut first_mod_name = String::new();
        let mut link_target: Option<ir::Target> = None;

        for path in &input_paths {
            let mut module =
                load_and_verify_module(path, target_override, feature_flags.as_deref(), strict);
            if module.target.arch.is_gpu() {
                eprintln!("error: `{path}` is for a GPU ({}): use `obsidian compile`", module.target.arch.as_str());
                process::exit(1);
            }
            if first_mod_name.is_empty() {
                first_mod_name = module.name.clone();
            }
            if let Some(prev) = link_target {
                if module.target.arch != prev.arch || module.target.obj_format != prev.obj_format {
                    eprintln!(
                        "error: target mismatch in `{path}` (use `--target=<t>` to unify targets)"
                    );
                    process::exit(1);
                }
            } else {
                link_target = Some(module.target);
            }
            if opt_level != opt::OptLevel::None {
                opt::optimize_module(&mut module, opt_level);
                if let Err(errs) = ir::verify_module_with_options(&module, ir::VerifyOptions::STRICT)
                {
                    for err in &errs {
                        eprintln!("post-opt {path}: {err}");
                    }
                    process::exit(1);
                }
            }
            artifacts.push(obsidian::compile_module_to_artifact(&module));
        }

        let target = link_target.unwrap();
        let entry = entry_fn.unwrap_or_else(|| default_entry_point(target, &artifacts));

        let dst = out_path.unwrap_or_else(|| {
            if shared {
                match target.obj_format {
                    ir::ObjFormat::MachO => format!("lib{first_mod_name}.dylib"),
                    ir::ObjFormat::Coff => format!("{first_mod_name}.dll"),
                    _ => format!("lib{first_mod_name}.so"),
                }
            } else if target.obj_format == ir::ObjFormat::Coff {
                format!("{first_mod_name}.exe")
            } else {
                first_mod_name.clone()
            }
        });

        let (exe_bytes, kind_label) = if shared {
            let lib_id = soname.unwrap_or_else(|| dst.clone());
            if dynamic_libs.is_empty() {
                dynamic_libs.push(default_dynamic_lib(target));
            }
            (
                ld::link_shared_library(&artifacts, &lib_id, &dynamic_libs),
                "shared library",
            )
        } else if pie {
            if dynamic_libs.is_empty() {
                dynamic_libs.push(default_dynamic_lib(target));
            }
            (
                ld::link_pie_executable(&artifacts, &entry, &dynamic_libs),
                "PIE executable",
            )
        } else if dynamic {
            if dynamic_libs.is_empty() {
                dynamic_libs.push(default_dynamic_lib(target));
            }
            (
                ld::link_dynamic_executable(&artifacts, &entry, &dynamic_libs),
                "dynamic executable",
            )
        } else {
            (ld::link_executable(&artifacts, &entry), "executable")
        };
        let exe_bytes = exe_bytes.unwrap_or_else(|e| {
            eprintln!("link error: {e:?}");
            process::exit(1);
        });
        fs::write(&dst, &exe_bytes).unwrap_or_else(|e| {
            eprintln!("error writing `{dst}`: {e}");
            process::exit(1);
        });

        #[cfg(unix)]
        if target.obj_format != ir::ObjFormat::Coff {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&dst, fs::Permissions::from_mode(0o755));
        }

        #[cfg(target_os = "macos")]
        if target.obj_format == ir::ObjFormat::MachO && !no_sign {
            let status = process::Command::new("codesign")
                .args(["-s", "-", "-f", &dst])
                .stdout(process::Stdio::null())
                .stderr(process::Stdio::null())
                .status();
            if let Ok(st) = status {
                if !st.success() {
                    eprintln!("warning: ad-hoc `codesign -s - -f {dst}` failed");
                }
            }
        }
        let _ = no_sign;

        if shared {
            println!(
                "Linked {kind_label} ({} bytes, {}) -> {dst}",
                exe_bytes.len(),
                target.obj_format.as_str()
            );
        } else {
            println!(
                "Linked {kind_label} ({} bytes, entry=@{}, {}) -> {dst}",
                exe_bytes.len(),
                entry,
                target.obj_format.as_str()
            );
        }
        return;
    }

    if input_paths.len() != 1 {
        eprintln!("error: `{cmd}` expects exactly one `.obs` input file");
        usage();
    }
    let mut module = load_and_verify_module(
        &input_paths[0],
        target_override,
        feature_flags.as_deref(),
        strict,
    );

    match cmd {
        "verify" => {
            println!("OK: module @{} ({} functions)", module.name, module.functions.len());
        }
        "opt" => {
            let level = if opt_level == opt::OptLevel::None {
                opt::OptLevel::Default
            } else {
                opt_level
            };
            let stats = opt::optimize_module(&mut module, level);
            if let Err(errs) = ir::verify_module_with_options(&module, ir::VerifyOptions::STRICT) {
                for err in &errs {
                    eprintln!("post-opt {err}");
                }
                process::exit(1);
            }
            let rendered = module.to_string();
            if let Some(path) = out_path {
                fs::write(&path, &rendered).unwrap_or_else(|e| {
                    eprintln!("error writing `{path}`: {e}");
                    process::exit(1);
                });
            } else {
                print!("{rendered}");
            }
            eprintln!(
                "; opt stats: sroa={} mem2reg={} memopt={} simplified={} sccp={} cse={} licm={} tco={} dce={} blocks_removed={} inlined={}",
                stats.slots_sroa_split,
                stats.slots_promoted,
                stats.mem_ops_eliminated,
                stats.insts_simplified,
                stats.insts_sccp_folded,
                stats.insts_cse_eliminated,
                stats.insts_licm_hoisted,
                stats.tail_calls_optimized,
                stats.insts_dce_removed,
                stats.blocks_removed,
                stats.calls_inlined
            );
        }
        "compile" if module.target.arch == ir::Arch::Air64 => {
            if opt_level != opt::OptLevel::None {
                opt::optimize_module(&mut module, opt_level);
            }
            let options = codegen_air::AirOptions { fast_math, ..Default::default() };
            let air = codegen_air::lower_module(&module, &options).unwrap_or_else(|e| {
                eprintln!("{}: {e}", input_paths[0]);
                process::exit(1);
            });
            let (bytes, ext, what) = match emit.as_deref().unwrap_or("metallib") {
                "metallib" => (air.metallib(), "metallib", "metallib"),
                "air" => (air.bitcode(), "air", "AIR bitcode"),
                "air-ll" | "ll" => (air.text().into_bytes(), "ll", "AIR text"),
                other => {
                    eprintln!("error: unknown --emit `{other}` (metallib, air, air-ll)");
                    process::exit(2);
                }
            };
            let dst = out_path.unwrap_or_else(|| format!("{}.{ext}", module.name));
            if dst == "-" {
                use std::io::Write;
                std::io::stdout().write_all(&bytes).unwrap();
                return;
            }
            fs::write(&dst, &bytes).unwrap_or_else(|e| {
                eprintln!("error writing `{dst}`: {e}");
                process::exit(1);
            });
            let names: Vec<&str> = air.entries.iter().map(|(n, _, _)| n.as_str()).collect();
            let os_label = match air.target_os {
                ir::Os::Ios => "iOS",
                ir::Os::VisionOs => "visionOS",
                _ => "macOS",
            };
            println!(
                "Wrote {what} ({} bytes, AIR {}.{}, {os_label} {}.{}, entries: {}) -> {dst}",
                bytes.len(),
                air.air.0,
                air.air.1,
                air.os.0,
                air.os.1,
                names.join(", ")
            );
        }
        "compile" if module.target.arch == ir::Arch::NvPtx64 => {
            if opt_level != opt::OptLevel::None {
                opt::optimize_module(&mut module, opt_level);
            }
            if let Some(e) = emit.as_deref().filter(|e| *e != "ptx") {
                eprintln!("error: unknown --emit `{e}` for nvptx64 (ptx)");
                process::exit(2);
            }
            let options = codegen_nvptx::PtxOptions { fast_math };
            let ptx = codegen_nvptx::lower_module(&module, &options).unwrap_or_else(|e| {
                eprintln!("{}: {e}", input_paths[0]);
                process::exit(1);
            });
            let dst = out_path.unwrap_or_else(|| format!("{}.ptx", module.name));
            if dst == "-" {
                print!("{}", ptx.text);
                return;
            }
            fs::write(&dst, &ptx.text).unwrap_or_else(|e| {
                eprintln!("error writing `{dst}`: {e}");
                process::exit(1);
            });
            let names: Vec<&str> = ptx.kernels.iter().map(|k| k.name.as_str()).collect();
            println!(
                "Wrote PTX ({} bytes, sm_{}, PTX {}.{}, kernels: {}) -> {dst}",
                ptx.text.len(),
                ptx.sm,
                ptx.ptx.0,
                ptx.ptx.1,
                names.join(", ")
            );
        }
        "compile" if module.target.arch == ir::Arch::AmdGpu => {
            let options = codegen_amdgpu::AmdgpuOptions { fast_math };
            let obj = obsidian::compile_module_to_hsaco_opt(&mut module, opt_level, &options).unwrap_or_else(|e| {
                eprintln!("{}: {e}", input_paths[0]);
                process::exit(1);
            });
            let (bytes, ext, what) = match emit.as_deref().unwrap_or("hsaco") {
                "hsaco" => (obj.bytes, "hsaco", "code object"),
                "asm" => (obj.asm.into_bytes(), "s", "assembly"),
                other => {
                    eprintln!("error: unknown --emit `{other}` for amdgpu (hsaco, asm)");
                    process::exit(2);
                }
            };
            let dst = out_path.unwrap_or_else(|| format!("{}.{ext}", module.name));
            if dst == "-" {
                use std::io::Write;
                std::io::stdout().write_all(&bytes).unwrap();
                return;
            }
            fs::write(&dst, &bytes).unwrap_or_else(|e| {
                eprintln!("error writing `{dst}`: {e}");
                process::exit(1);
            });
            let names: Vec<&str> = obj.kernels.iter().map(|k| k.name.as_str()).collect();
            println!("Wrote {what} ({} bytes, {}, kernels: {}) -> {dst}", bytes.len(), obj.proc, names.join(", "));
        }
        "compile" => {
            if emit.is_some() || fast_math {
                eprintln!("error: --emit and --fast-math are for GPU targets");
                process::exit(2);
            }
            let bytes = obsidian::compile_module_to_object_opt(&mut module, opt_level);
            let dst = out_path.unwrap_or_else(|| {
                let ext = if module.target.obj_format == ir::ObjFormat::Coff {
                    "obj"
                } else {
                    "o"
                };
                format!("{}.{ext}", module.name)
            });
            fs::write(&dst, &bytes).unwrap_or_else(|e| {
                eprintln!("error writing `{dst}`: {e}");
                process::exit(1);
            });
            println!("Wrote {} bytes -> {dst}", bytes.len());
        }
        "run" => {
            module.target = host_target();
            // The JIT has no loader to set up native TLS; it provides `__emutls_get_address`.
            module.target.tls_model = ir::TlsModel::Emulated;
            if opt_level != opt::OptLevel::None {
                opt::optimize_module(&mut module, opt_level);
            }
            let art = obsidian::compile_module_to_artifact(&module);
            let engine = jit::JitModule::from_artifact(&art).unwrap_or_else(|e| {
                eprintln!("JIT error: {e}");
                process::exit(1);
            });
            let fn_name = entry_fn.as_deref().unwrap_or("main");
            let func: unsafe extern "C" fn() -> i64 =
                unsafe { engine.get_fn(fn_name) }.unwrap_or_else(|| {
                    eprintln!("error: function `@{fn_name}` not found in module");
                    process::exit(1);
                });
            let result = unsafe { func() };
            println!("{result}");
        }
        _ => usage(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_lib_spec_wildcard_and_explicit() {
        let wild = parse_lib_spec("/usr/lib/libSystem.B.dylib");
        assert_eq!(wild.name, "/usr/lib/libSystem.B.dylib");
        assert!(wild.symbols.is_empty());

        let explicit = parse_lib_spec("kernel32.dll:ExitProcess,WriteFile");
        assert_eq!(explicit.name, "kernel32.dll");
        assert_eq!(explicit.symbols, vec!["ExitProcess", "WriteFile"]);
    }
}
