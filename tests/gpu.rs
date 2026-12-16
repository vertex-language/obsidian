//! GPU targets: the same kernels lowered to Metal (AIR, in a `.metallib`),
//! CUDA (PTX) and HIP (AMD GPUs, in a `.hsaco`), before and after optimization.
//!
//! Lowering and the containers are checked on every machine. Each further
//! step runs when its tool is here:
//! - `xcrun metal-opt` verifies the AIR bitcode;
//! - `swiftc` and a Metal device run the kernels (`run_metal.swift`);
//! - `ptxas` (set `PTXAS` if it's not on `PATH`) assembles the PTX;
//! - `llvm-mc` and `llvm-objdump` (in `OBSIDIAN_LLVM_BIN`) read the AMD code.
//!
//! The backends' own crates test each operation in detail; this checks the
//! whole path from one module to every GPU family.

mod common;

use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

use obsidian::{codegen_air, codegen_amdgpu, codegen_nvptx, ir, metallib, opt};

const AIR_TARGET: &str = "target air64-macos14";
const PTX_TARGET: &str = "target arch=nvptx64, os=cuda, abi=none, gpu=sm_75";

const SAXPY: &str = r#"
export kernel fn @saxpy(%x: ptr(device, f32, read), %y: ptr(device, f32), %a: f32, %n: i32) {
entry:
    %i = gpu.thread_id.x
    %ok = i32.cmp.ult %i, %n
    br_if %ok, body, done

body:
    %i64 = i64.ext.u %i
    %four = i64.const 4
    %off = i64.mul %i64, %four
    %px = ptr.add %x, %off
    %py = ptr.add %y, %off
    %vx = f32.load %px
    %vy = f32.load %py
    %r = f32.fma %a, %vx, %vy
    f32.store %py, %r
    br done

done:
    ret
}
"#;

const RENDER: &str = r#"
export vertex fn @vs() -> (position: v128, out(0): v128) {
entry:
    %vid = gpu.vertex_id
    %c0 = i32.const 0
    %c1 = i32.const 1
    %is0 = i32.cmp.eq %vid, %c0
    %is1 = i32.cmp.eq %vid, %c1
    %m1 = f32.const -1.0
    %p3 = f32.const 3.0
    %z0 = f32.const 0.0
    %p1 = f32.const 1.0
    %x = f32.select %is1, %p3, %m1
    %not_v2 = i1.or %is0, %is1
    %y = f32.select %not_v2, %m1, %p3
    %p0 = v128.splat.f32x4 %z0
    %p1v = v128.replace_lane.f32x4 %p0, %x, 0
    %p2v = v128.replace_lane.f32x4 %p1v, %y, 1
    %pos = v128.replace_lane.f32x4 %p2v, %p1, 3
    %r = f32.const 1.0
    %g = f32.const 0.5
    %b = f32.const 0.0
    %c_base = v128.splat.f32x4 %p1
    %cr = v128.replace_lane.f32x4 %c_base, %r, 0
    %crg = v128.replace_lane.f32x4 %cr, %g, 1
    %col = v128.replace_lane.f32x4 %crg, %b, 2
    ret %pos, %col
}

export fragment fn @fs(%pos: position, %col: in(0, v128, perspective)) -> color(0): v128 {
entry:
    ret %col
}
"#;

fn module(target_line: &str, body: &str, level: opt::OptLevel) -> ir::Module {
    let text = format!("module @gpu\n{target_line}\n{body}");
    let mut m = ir::parse_module(&text).unwrap_or_else(|e| panic!("parse: {e:?}\n{text}"));
    ir::verify_module(&m).unwrap();
    if level != opt::OptLevel::None {
        opt::optimize_module(&mut m, level);
        ir::verify_module(&m).unwrap_or_else(|e| panic!("after {level:?}: {e:?}\n{m}"));
    }
    m
}

fn on_path_or_env(var: &str, program: &str) -> Option<PathBuf> {
    if let Ok(p) = std::env::var(var) {
        return Some(PathBuf::from(p));
    }
    Command::new(program).arg("--version").output().ok().filter(|o| o.status.success()).map(|_| PathBuf::from(program))
}

// ---------------------------------------------------------------------------
// Metal
// ---------------------------------------------------------------------------

/// `xcrun metal-opt -passes=verify` on the AIR bitcode, where it exists.
fn metal_verify(air: &codegen_air::AirModule) {
    if !cfg!(target_os = "macos") {
        return;
    }
    let dir = common::scratch_dir("air_verify");
    let bc = dir.join("m.air");
    std::fs::write(&bc, air.bitcode()).unwrap();
    if let Ok(out) = Command::new("xcrun").args(["metal-opt", "-passes=verify", "-disable-output"]).arg(&bc).output() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let missing_tool = stderr.contains("unable to find utility");
        assert!(out.status.success() || missing_tool, "metal-opt verify failed:\n{stderr}\n{}", air.text());
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The Metal runner, built once from `run_metal.swift`, on a Mac with `swiftc`.
fn metal_runner() -> Option<&'static PathBuf> {
    static BIN: OnceLock<Option<PathBuf>> = OnceLock::new();
    BIN.get_or_init(|| {
        if !cfg!(target_os = "macos") {
            return None;
        }
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("crates/codegen/air/tests_data/run_metal.swift");
        let bin = common::scratch_dir("metal_runner").join("run_metal");
        let out = Command::new("swiftc").arg(&src).arg("-o").arg(&bin).output().ok()?;
        out.status.success().then_some(bin)
    })
    .as_ref()
}

/// Runs a metallib with the Metal runner; `None` without a Metal device.
fn run_metal(lib: &[u8], args: &[&str]) -> Option<String> {
    let runner = metal_runner()?;
    let dir = common::scratch_dir("metal_run");
    let path = dir.join("k.metallib");
    std::fs::write(&path, lib).unwrap();
    let mut cmd = Command::new(runner);
    if args.first() == Some(&"--render") {
        cmd.arg("--render").arg(&path).args(&args[1..]);
    } else {
        cmd.arg(&path).args(args);
    }
    let out = cmd.output().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let stderr = String::from_utf8_lossy(&out.stderr);
    if stderr.contains("no Metal device") {
        return None;
    }
    assert!(out.status.success(), "Metal run failed: {stderr}");
    Some(String::from_utf8(out.stdout).unwrap())
}

#[test]
fn metal_compute_kernel() {
    for level in [opt::OptLevel::None, opt::OptLevel::Aggressive] {
        let m = module(AIR_TARGET, SAXPY, level);
        let air = codegen_air::lower_module(&m, &codegen_air::AirOptions::default()).unwrap();
        metal_verify(&air);
        let lib = air.metallib();
        let parsed = metallib::read(&lib).unwrap();
        assert_eq!(parsed.functions.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(), ["saxpy"], "{level:?}");
        let args = ["saxpy", "8", "8", "buf:f32:1,2,3,4,5,6,7,8", "buf:f32:10,20,30,40,50,60,70,80", "val:f32:2.5", "val:i32:6"];
        let Some(stdout) = run_metal(&lib, &args) else { continue };
        let y = stdout.lines().find(|l| l.starts_with("arg1: ")).unwrap();
        assert_eq!(y, "arg1: 12.5,25.0,37.5,50.0,62.5,75.0,70.0,80.0", "{level:?}: n = 6 leaves the last two alone");
    }
}

#[test]
fn metal_render_pipeline() {
    let m = module(AIR_TARGET, RENDER, opt::OptLevel::None);
    let air = codegen_air::lower_module(&m, &codegen_air::AirOptions::default()).unwrap();
    metal_verify(&air);
    let lib = air.metallib();
    let mut names: Vec<_> = metallib::read(&lib).unwrap().functions.into_iter().map(|f| f.name).collect();
    names.sort();
    assert_eq!(names, ["fs", "vs"]);
    let Some(stdout) = run_metal(&lib, &["--render", "vs", "fs", "2", "2"]) else { return };
    let pixels: Vec<f32> = stdout.trim().strip_prefix("pixels: ").unwrap().split(',').map(|s| s.parse().unwrap()).collect();
    assert_eq!(pixels.len(), 16);
    for px in pixels.chunks_exact(4) {
        assert_eq!(px, [1.0, 0.5, 0.0, 1.0], "the full-screen triangle covers every pixel in orange");
    }
}

// ---------------------------------------------------------------------------
// CUDA
// ---------------------------------------------------------------------------

/// `ptxas` assembles the PTX, where it's installed.
fn ptxas_check(ptx: &str, sm: &str) {
    let Some(ptxas) = on_path_or_env("PTXAS", "ptxas") else { return };
    let dir = common::scratch_dir("ptxas");
    let src = dir.join("k.ptx");
    std::fs::write(&src, ptx).unwrap();
    let out = Command::new(&ptxas).arg(format!("-arch={sm}")).arg(&src).arg("-o").arg(dir.join("k.cubin")).output().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(out.status.success(), "ptxas failed:\n{}\n{ptx}", String::from_utf8_lossy(&out.stderr));
}

#[test]
fn cuda_compute_kernel() {
    for level in [opt::OptLevel::None, opt::OptLevel::Aggressive] {
        let m = module(PTX_TARGET, SAXPY, level);
        let ptx = codegen_nvptx::compile_ptx(&m, &codegen_nvptx::PtxOptions::default())
            .unwrap_or_else(|e| panic!("{level:?}: {e}"));
        for want in [".version", ".target sm_75", ".address_size 64", ".visible .entry saxpy", "fma.rn.f32", "%tid.x"] {
            assert!(ptx.contains(want), "{level:?}: `{want}` missing:\n{ptx}");
        }
        ptxas_check(&ptx, "sm_75");
    }
}

/// Graphics stages are Metal-only; the PTX backend refuses them with an error.
#[test]
fn cuda_rejects_graphics_stages() {
    let m = module(PTX_TARGET, RENDER, opt::OptLevel::None);
    assert!(codegen_nvptx::compile_ptx(&m, &codegen_nvptx::PtxOptions::default()).is_err());
}

// ---------------------------------------------------------------------------
// HIP
// ---------------------------------------------------------------------------

fn amd_module(proc: &str, body: &str) -> ir::Module {
    module(&format!("target amdgpu-{proc}"), body, opt::OptLevel::None)
}

/// LLVM's `tool` on `file`, where it's installed.
fn llvm(tool: &str, args: &[&str], file: &std::path::Path) -> Option<String> {
    let bin = std::env::var_os("OBSIDIAN_LLVM_BIN")?;
    let out = Command::new(PathBuf::from(bin).join(tool)).args(args).arg(file).output().unwrap();
    assert!(out.status.success(), "{tool} failed:\n{}", String::from_utf8_lossy(&out.stderr));
    Some(String::from_utf8(out.stdout).unwrap())
}

/// `llvm-mc` assembles the listing, and `llvm-objdump` finds the kernel in the code object.
fn llvm_check(obj: &codegen_amdgpu::CodeObject) {
    let dir = common::scratch_dir("hsaco");
    let (asm, file) = (dir.join("k.s"), dir.join("k.hsaco"));
    std::fs::write(&asm, &obj.asm).unwrap();
    std::fs::write(&file, &obj.bytes).unwrap();
    let mcpu = format!("-mcpu={}", obj.proc);
    llvm("llvm-mc", &["-triple=amdgcn-amd-amdhsa", &mcpu, "-filetype=null"], &asm);
    if let Some(dump) = llvm("llvm-objdump", &["-d", &format!("-{mcpu}")], &file) {
        assert!(dump.contains("<saxpy>:") && dump.contains("s_endpgm"), "{dump}");
        assert!(!dump.contains("<unknown>"), "{dump}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn hip_compute_kernel() {
    for proc in ["gfx1100", "gfx1201", "gfx11-generic", "gfx12-generic"] {
        for level in [opt::OptLevel::None, opt::OptLevel::Aggressive] {
            let mut m = amd_module(proc, SAXPY);
            let obj = obsidian::compile_module_to_hsaco_opt(&mut m, level, &codegen_amdgpu::AmdgpuOptions::default())
                .unwrap_or_else(|e| panic!("{proc} {level:?}: {e}"));
            assert_eq!(&obj.bytes[..4], b"\x7fELF", "{proc} {level:?}");
            assert_eq!(u16::from_le_bytes([obj.bytes[18], obj.bytes[19]]), 224, "EM_AMDGPU");
            assert_eq!(obj.proc, proc);
            // The host finds a kernel by its name and its descriptor's.
            assert!(obj.bytes.windows(10).any(|w| w == b"\0saxpy.kd\0"), "{proc} {level:?}");
            let [k] = &obj.kernels[..] else { panic!("{:?}", obj.kernels) };
            assert_eq!((k.name.as_str(), k.params.len()), ("saxpy", 4));
            for want in ["saxpy:", "v_fma_f32", "global_store_b32", "s_endpgm"] {
                assert!(obj.asm.contains(want), "{proc} {level:?}: `{want}` missing:\n{}", obj.asm);
            }
            llvm_check(&obj);
        }
    }
}

/// What the backend has no code for it refuses, by name: graphics stages, other families,
/// 64-wide waves. So it does a module for another target.
#[test]
fn hip_rejects_what_it_cannot_compile() {
    let error = |m: &ir::Module| obsidian::compile_module_to_hsaco(m, &codegen_amdgpu::AmdgpuOptions::default()).unwrap_err().to_string();
    assert!(obsidian::compile_module_to_hsaco(&amd_module("gfx1100", RENDER), &codegen_amdgpu::AmdgpuOptions::default()).is_err());
    assert!(error(&amd_module("gfx942", SAXPY)).contains("gfx942"));
    assert!(error(&amd_module("gfx1100-wave64", SAXPY)).contains("wave64"));
    assert!(error(&module(PTX_TARGET, SAXPY, opt::OptLevel::None)).contains("not amdgpu"));
}
