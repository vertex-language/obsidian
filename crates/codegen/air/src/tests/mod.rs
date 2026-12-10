mod advanced;
mod compute;
mod ops_quad;
mod types_vectors;

extern crate std;

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use std::path::PathBuf;

use obsidian_ir::parse_module;

use crate::*;

pub(super) const HEADER: &str = "target arch=air64, os=macos, abi=none, os_version=13.0\n";

pub(super) fn module(body: &str) -> obsidian_ir::Module {
    module_for(HEADER, body)
}

pub(super) fn module_for(header: &str, body: &str) -> obsidian_ir::Module {
    let text = std::format!("module @k\n{header}\n{body}");
    let m = parse_module(&text).unwrap_or_else(|e| panic!("parse: {e:?}\n{text}"));
    obsidian_ir::verify_module(&m).unwrap_or_else(|e| panic!("verify: {e:?}\n{text}"));
    m
}

pub(super) fn lower(body: &str) -> AirModule {
    lower_module(&module(body), &AirOptions::default()).unwrap_or_else(|e| panic!("{e}"))
}

fn llvm_bin() -> Option<PathBuf> {
    let candidates = [
        std::env::var("LLVM_BIN").ok(),
        Some(String::from("/opt/homebrew/opt/llvm/bin")),
        Some(String::from("/usr/local/opt/llvm/bin")),
    ];
    candidates.into_iter().flatten().map(PathBuf::from).find(|p| p.join("llvm-dis").exists())
}

/// Xcode's Metal toolchain: `metal-opt` (LLVM with the real AIR target) and the
/// `metallib` linker. `None` without Xcode.
fn apple_tools() -> Option<&'static (PathBuf, PathBuf)> {
    static TOOLS: std::sync::OnceLock<Option<(PathBuf, PathBuf)>> = std::sync::OnceLock::new();
    TOOLS
        .get_or_init(|| {
            let find = |tool: &str| -> Option<PathBuf> {
                let out = std::process::Command::new("xcrun").args(["-f", tool]).output().ok()?;
                if !out.status.success() {
                    return None;
                }
                Some(PathBuf::from(String::from_utf8(out.stdout).ok()?.trim()))
            };
            Some((find("metal-opt")?, find("metallib")?))
        })
        .as_ref()
}

/// Checks each `.air` file with Apple's tools: `metal-opt` verifies it against the AIR
/// target, and `metallib` must link it.
fn apple_check(paths: &[(String, PathBuf)], air: &AirModule) {
    let Some((opt, metallib)) = apple_tools() else {
        std::eprintln!("skipping Apple checks: no Xcode Metal toolchain");
        return;
    };
    for (file, path) in paths {
        let out = std::process::Command::new(opt).args(["-passes=verify", "-disable-output"]).arg(path).output().unwrap();
        assert!(out.status.success(), "metal-opt -verify {file}: {}\n{}", String::from_utf8_lossy(&out.stderr), air.text());
        let lib = path.with_extension("apple.metallib");
        let out = std::process::Command::new(metallib).arg(path).arg("-o").arg(&lib).output().unwrap();
        assert!(out.status.success(), "metallib {file}: {}", String::from_utf8_lossy(&out.stderr));
    }
}

/// Runs Apple's AIR verifier and linker, and LLVM's bitcode reader and IR verifier, over
/// the module and each kernel's extract; returns the disassembly of the whole module
/// (empty when LLVM is not installed).
pub(super) fn llvm_check(name: &str, air: &AirModule) -> String {
    let dir = std::env::temp_dir().join(std::format!("obsidian-air-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut files = alloc::vec![(String::from("all"), air.bitcode())];
    for (k, f) in &air.kernels {
        let one = air.module.extract(*f);
        files.push((k.clone(), obsidian_llvm_bc::wrap_darwin(&obsidian_llvm_bc::write_bitcode(&one))));
    }
    let mut paths = Vec::new();
    for (file, bytes) in &files {
        let path = dir.join(std::format!("{file}.air"));
        std::fs::write(&path, bytes).unwrap();
        paths.push((file.clone(), path));
    }
    apple_check(&paths, air);
    let done = |dis: String| -> String {
        if std::env::var("AIR_KEEP").is_err() { let _ = std::fs::remove_dir_all(&dir); } else { std::eprintln!("kept {}", dir.display()); }
        dis
    };
    let Some(bin) = llvm_bin() else {
        std::eprintln!("skipping LLVM checks: no LLVM tools (set LLVM_BIN or install llvm)");
        return done(String::new());
    };
    let mut dis = String::new();
    for (file, path) in paths {
        let out = std::process::Command::new(bin.join("llvm-bcanalyzer")).arg(&path).output().unwrap();
        assert!(out.status.success(), "llvm-bcanalyzer {file}: {}", String::from_utf8_lossy(&out.stderr));
        // `opt` has no AIR target, so verify against another 64-bit one: the module, its
        // types and its metadata are checked all the same.
        let out = std::process::Command::new(bin.join("opt"))
            .args(["-passes=verify", "-disable-output", "-mtriple=aarch64-apple-macosx"])
            .arg(&path)
            .output()
            .unwrap();
        assert!(out.status.success(), "opt -verify {file}: {}\n{}", String::from_utf8_lossy(&out.stderr), air.text());
        let out = std::process::Command::new(bin.join("llvm-dis")).arg(&path).arg("-o").arg("-").output().unwrap();
        assert!(out.status.success(), "llvm-dis {file}: {}", String::from_utf8_lossy(&out.stderr));
        if file == "all" {
            dis = String::from_utf8(out.stdout).unwrap();
        }
    }
    done(dis)
}

pub(super) fn assert_has(text: &str, needles: &[&str]) {
    for n in needles {
        assert!(text.contains(n), "missing `{n}` in:\n{text}");
    }
}

pub(super) const VECTOR_ADD: &str = r#"
export kernel fn @vector_add(%a: ptr(device, f32, read), %b: ptr(device, f32, read), %c: ptr(device, f32), %n: i32) {
entry:
    %gid = gpu.thread_id.x
    %ok = i32.cmp.ult %gid, %n
    br_if %ok, body, done
body:
    %four = i32.const 4
    %off = i32.mul %gid, %four
    %off64 = i64.ext.u %off
    %pa = ptr.add %a, %off64
    %x = f32.load %pa
    %pb = ptr.add %b, %off64
    %y = f32.load %pb
    %s = f32.add %x, %y
    %pc = ptr.add %c, %off64
    f32.store %pc, %s
    br done
done:
    ret
}
"#;


// ---- on the GPU -------------------------------------------------------------------

/// The Swift harness, built once; `None` without `swiftc`.
pub(super) fn harness() -> Option<&'static PathBuf> {
    static HARNESS: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    HARNESS
        .get_or_init(|| {
            let src = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests_data/run_metal.swift");
            let dir = std::env::temp_dir().join(std::format!("obsidian-air-harness-{}", std::process::id()));
            std::fs::create_dir_all(&dir).ok()?;
            let exe = dir.join("run_metal");
            let out = std::process::Command::new("swiftc").args(["-O", "-o"]).arg(&exe).arg(&src).output().ok()?;
            if !out.status.success() {
                std::eprintln!("swiftc failed: {}", String::from_utf8_lossy(&out.stderr));
                return None;
            }
            Some(exe)
        })
        .as_ref()
}

/// Runs `kernel` from `air`'s metallib on the GPU; returns the harness's lines, or `None`
/// when there is no Swift or Metal here.
pub(super) fn gpu_run(air: &AirModule, kernel: &str, threads: u32, group: u32, args: &[&str]) -> Option<Vec<String>> {
    let Some(exe) = harness() else {
        std::eprintln!("skipping GPU run: no swiftc");
        return None;
    };
    // Unique per call: tests run in parallel and several dispatch the same kernel name.
    static RUN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let run = RUN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(std::format!("obsidian-air-run-{}-{run}-{kernel}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let lib = dir.join("k.metallib");
    std::fs::write(&lib, air.metallib()).unwrap();
    let out = std::process::Command::new(exe)
        .arg(&lib)
        .arg(kernel)
        .arg(threads.to_string())
        .arg(group.to_string())
        .args(args)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    if stderr.contains("no Metal device") {
        std::eprintln!("skipping GPU run: no Metal device");
        return None;
    }
    assert!(out.status.success(), "{kernel}: {stderr}\n{}", air.text());
    let _ = std::fs::remove_dir_all(&dir);
    Some(String::from_utf8(out.stdout).unwrap().lines().map(String::from).collect())
}


pub(super) const INTS: &str = include_str!("../../../../gpu/tests_data/ints.obs");
pub(super) const MATH: &str = include_str!("../../../../gpu/tests_data/math.obs");
pub(super) const WARP: &str = include_str!("../../../../gpu/tests_data/warp.obs");

/// `body` lowered as written and after `-O3`, each checked by LLVM.
pub(super) fn lower_both(name: &str, body: &str) -> [AirModule; 2] {
    let plain = lower(body);
    llvm_check(name, &plain);
    let mut m = module(body);
    obsidian_opt::optimize_module(&mut m, obsidian_opt::OptLevel::Aggressive);
    obsidian_ir::verify_module(&m).unwrap_or_else(|e| panic!("verify after -O3: {e:?}\n{m}"));
    let opt = lower_module(&m, &AirOptions::default()).unwrap_or_else(|e| panic!("after -O3: {e}"));
    llvm_check(&format!("{name}-O3"), &opt);
    [plain, opt]
}

pub(super) fn values<T: core::str::FromStr>(line: &str) -> Vec<T>
where
    T::Err: core::fmt::Debug,
{
    let (_, vals) = line.split_once(": ").unwrap();
    vals.split(',').filter(|v| !v.is_empty()).map(|v| v.parse().unwrap()).collect()
}

pub(super) fn csv<T: ToString>(v: &[T]) -> String {
    v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")
}

