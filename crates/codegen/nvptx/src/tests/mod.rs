//! `.obs` kernels through the NVPTX backend.
//!
//! Three levels, each skipped when its tool is missing:
//! - the PTX text, checked here;
//! - `ptxas` (from the CUDA toolkit, or `pip install nvidia-cuda-nvcc-cu12`), which assembles
//!   every module; set `PTXAS` to its path if it is not on `PATH`;
//! - an NVIDIA GPU, through `tests_data/run_cuda.py` (Python and the CUDA driver).
//!
//! On a machine that should have them, `OBSIDIAN_REQUIRE_PTXAS=1` and `OBSIDIAN_REQUIRE_CUDA=1`
//! turn the skips into failures.

mod gpu_exec;
mod halves_simd;
mod lowering;

extern crate std;

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use std::path::PathBuf;
use std::sync::OnceLock;

use obsidian_ir::parse_module;

use crate::*;

pub(super) fn module_sm(body: &str, sm: u16) -> obsidian_ir::Module {
    let text = format!("module @k\ntarget arch=nvptx64, os=cuda, abi=none, gpu=sm_{sm}\n\n{body}");
    let m = parse_module(&text).unwrap_or_else(|e| panic!("parse: {e:?}\n{text}"));
    obsidian_ir::verify_module(&m).unwrap_or_else(|e| panic!("verify: {e:?}\n{text}"));
    m
}

/// Lowers `body` for `sm`, and an `-O3` copy too (the optimizer makes shapes hand-written IR
/// does not: inline immediates, folded selects, inlined calls); both go through `ptxas`.
pub(super) fn lower_sm(body: &str, sm: u16) -> PtxModule {
    let p = lower_module(&module_sm(body, sm), &PtxOptions::default()).unwrap_or_else(|e| panic!("{e}"));
    ptxas_check(&p);
    ptxas_check(&lower_opt(body, sm));
    p
}

pub(super) fn lower_opt(body: &str, sm: u16) -> PtxModule {
    let mut m = module_sm(body, sm);
    obsidian_opt::optimize_module(&mut m, obsidian_opt::OptLevel::Aggressive);
    obsidian_ir::verify_module(&m).unwrap_or_else(|e| panic!("verify after -O3: {e:?}\n{m}"));
    lower_module(&m, &PtxOptions::default()).unwrap_or_else(|e| panic!("after -O3: {e}\n{m}"))
}

pub(super) fn lower(body: &str) -> PtxModule {
    lower_sm(body, 75)
}

pub(super) fn assert_has(text: &str, needles: &[&str]) {
    for n in needles {
        assert!(text.contains(n), "missing `{n}` in:\n{text}");
    }
}

fn required(var: &str) -> bool {
    std::env::var(var).map(|v| v == "1").unwrap_or(false)
}

fn scratch(tag: &str) -> PathBuf {
    static N: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
    let n = N.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("obsidian-nvptx-{}-{tag}-{n}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

// ---- ptxas ------------------------------------------------------------------------------

fn ptxas() -> Option<&'static PathBuf> {
    static PTXAS: OnceLock<Option<PathBuf>> = OnceLock::new();
    PTXAS
        .get_or_init(|| {
            let cand = std::env::var("PTXAS").unwrap_or_else(|_| String::from("ptxas"));
            let ok = std::process::Command::new(&cand).arg("--version").output().map(|o| o.status.success()).unwrap_or(false);
            ok.then(|| PathBuf::from(cand))
        })
        .as_ref()
}

/// Assembles the module with `ptxas` for its own SM. With `NVPTX_DUMP=dir`, also writes it there.
pub(super) fn ptxas_check(p: &PtxModule) {
    if let Ok(dir) = std::env::var("NVPTX_DUMP") {
        static N: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
        let n = N.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        let name = p.kernels.first().map(|k| k.name.clone()).unwrap_or_default();
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(PathBuf::from(dir).join(format!("{name}_sm{}_{n}.ptx", p.sm)), &p.text).unwrap();
    }
    let Some(bin) = ptxas() else {
        assert!(!required("OBSIDIAN_REQUIRE_PTXAS"), "OBSIDIAN_REQUIRE_PTXAS=1 but ptxas was not found (set PTXAS)");
        return;
    };
    let dir = scratch("ptxas");
    let src = dir.join("k.ptx");
    std::fs::write(&src, &p.text).unwrap();
    let out = std::process::Command::new(bin)
        .arg(format!("-arch=sm_{}", p.sm))
        .arg(&src)
        .arg("-o")
        .arg(dir.join("k.cubin"))
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let err = String::from_utf8_lossy(&out.stderr);
    if !out.status.success() && err.contains("is not defined for option 'gpu-name'") {
        // This ptxas is too new or too old for the SM (CUDA 13 dropped sm_70 and sm_72).
        std::eprintln!("ptxas does not know sm_{}; not checked", p.sm);
        return;
    }
    assert!(out.status.success(), "ptxas: {err}\n{}", numbered(&p.text));
}

fn numbered(text: &str) -> String {
    text.lines().enumerate().map(|(i, l)| format!("{:4} {l}\n", i + 1)).collect()
}

// ---- the GPU ----------------------------------------------------------------------------

fn harness() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests_data/run_cuda.py")
}

fn python() -> String {
    std::env::var("PYTHON").unwrap_or_else(|_| String::from("python3"))
}

/// The GPU's SM, or `None` without Python, the CUDA driver or a device.
fn device_sm() -> Option<u16> {
    static SM: OnceLock<Option<u16>> = OnceLock::new();
    let sm = *SM.get_or_init(|| {
        let out = std::process::Command::new(python()).arg(harness()).arg("--info").output().ok()?;
        if !out.status.success() {
            std::eprintln!("no CUDA: {}", String::from_utf8_lossy(&out.stderr).trim());
            return None;
        }
        String::from_utf8_lossy(&out.stdout).trim().strip_prefix("sm_")?.parse().ok()
    });
    if sm.is_none() {
        assert!(!required("OBSIDIAN_REQUIRE_CUDA"), "OBSIDIAN_REQUIRE_CUDA=1 but no CUDA device could be used");
    }
    sm
}

/// Lowers `body` for the GPU here, or `None` (skip) without one. The module targets the
/// device's SM, capped at `cap`.
pub(super) fn lower_for_gpu(body: &str, cap: u16) -> Option<PtxModule> {
    let sm = device_sm()?;
    Some(lower_sm(body, sm.min(cap)))
}

/// Runs `kernel`; returns the harness's `argI: ...` lines.
pub(super) fn gpu_run(p: &PtxModule, kernel: &str, threads: u32, group: u32, args: &[&str]) -> Vec<String> {
    gpu_run_dims(p, kernel, &threads.to_string(), &group.to_string(), args)
}

/// [`gpu_run`] with 2D or 3D sizes: `threads` and `group` are `N`, `NxM` or `NxMxK`.
pub(super) fn gpu_run_dims(p: &PtxModule, kernel: &str, threads: &str, group: &str, args: &[&str]) -> Vec<String> {
    let dir = scratch(kernel);
    let src = dir.join("k.ptx");
    std::fs::write(&src, &p.text).unwrap();
    let out = std::process::Command::new(python())
        .arg(harness())
        .arg(&src)
        .arg(kernel)
        .arg(threads)
        .arg(group)
        .args(args)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{kernel}: {}\n{}",
        String::from_utf8_lossy(&out.stderr),
        numbered(&p.text)
    );
    let _ = std::fs::remove_dir_all(&dir);
    String::from_utf8(out.stdout).unwrap().lines().map(String::from).collect()
}

/// The values of `argI: v,v,...`.
pub(super) fn values<T: core::str::FromStr>(line: &str) -> Vec<T>
where
    T::Err: core::fmt::Debug,
{
    let (_, vals) = line.split_once(": ").unwrap();
    if vals.is_empty() {
        return Vec::new();
    }
    vals.split(',').map(|v| v.parse().unwrap()).collect()
}

pub(super) fn csv<T: ToString>(v: &[T]) -> String {
    v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")
}

include!("../../../../gpu/tests_data/expect.rs");
include!("../../../../gpu/tests_data/expect64.rs");

// ---- kernels ----------------------------------------------------------------------------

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

