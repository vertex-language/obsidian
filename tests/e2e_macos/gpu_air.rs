//! End-to-End macOS Apple GPU (`air64`) execution tests via the top-level `obsidian` crate.
//!
//! Compiles `.obs` GPU modules (compute kernels, vertex/fragment shaders, 8×8 SIMD-group MMA)
//! through `obsidian::ir` -> `obsidian::opt` -> `obsidian::codegen_air` -> `.metallib`, verifies
//! with Apple's `metal-opt`, and executes on the live Apple Silicon Metal GPU.

use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

use obsidian::{codegen_air, ir, metallib, opt};

fn metal_runner() -> Option<&'static PathBuf> {
    static BIN: OnceLock<Option<PathBuf>> = OnceLock::new();
    BIN.get_or_init(|| {
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("crates/codegen/air/tests_data/run_metal.swift");
        if !src.exists() {
            return None;
        }
        let bin = std::env::temp_dir().join(format!("obsidian-e2e-metal-{}", std::process::id()));
        let out = Command::new("swiftc")
            .args([src.to_str().unwrap(), "-o", bin.to_str().unwrap()])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        Some(bin)
    })
    .as_ref()
}

/// A fresh temporary directory. Tests run in parallel threads of one
/// process, so the process id alone doesn't keep their files apart.
fn scratch_dir(tag: &str) -> std::path::PathBuf {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    std::env::temp_dir().join(format!("obsidian-e2e-{tag}-{}-{n}", std::process::id()))
}

fn metal_opt_verify(air: &codegen_air::AirModule) {
    let dir = scratch_dir("verify");
    let _ = std::fs::create_dir_all(&dir);
    let bc = dir.join("m.air");
    std::fs::write(&bc, air.bitcode()).unwrap();
    if let Ok(out) = Command::new("xcrun")
        .args(["metal-opt", "-passes=verify", "-disable-output", bc.to_str().unwrap()])
        .output()
    {
        assert!(
            out.status.success(),
            "xcrun metal-opt verify failed:\n{}\n{}",
            String::from_utf8_lossy(&out.stderr),
            air.text()
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_e2e_macos_air_compute_o0_and_o3() {
    let src = r#"
module @e2e_saxpy
target air64-macos14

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
    for level in [opt::OptLevel::None, opt::OptLevel::Aggressive] {
        let mut m = ir::parse_module(src).unwrap();
        ir::verify_module(&m).unwrap();
        if level != opt::OptLevel::None {
            opt::optimize_module(&mut m, level);
            ir::verify_module(&m).unwrap();
        }
        let air = codegen_air::lower_module(&m, &codegen_air::AirOptions::default()).unwrap();
        metal_opt_verify(&air);
        let lib_bytes = air.metallib();
        let parsed = metallib::read(&lib_bytes).unwrap();
        assert_eq!(parsed.functions.len(), 1);
        assert_eq!(parsed.functions[0].name, "saxpy");

        let Some(runner) = metal_runner() else { continue };
        let dir = scratch_dir(&format!("run-{level:?}"));
        std::fs::create_dir_all(&dir).unwrap();
        let lib_path = dir.join("saxpy.metallib");
        std::fs::write(&lib_path, &lib_bytes).unwrap();
        let out = Command::new(runner)
            .args([
                lib_path.to_str().unwrap(),
                "saxpy",
                "8",
                "8",
                "buf:f32:1,2,3,4,5,6,7,8",
                "buf:f32:10,20,30,40,50,60,70,80",
                "val:f32:2.5",
                "val:i32:6",
            ])
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        if stderr.contains("no Metal device") {
            let _ = std::fs::remove_dir_all(&dir);
            continue;
        }
        assert!(out.status.success(), "GPU run failed: {stderr}");
        let stdout = String::from_utf8(out.stdout).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let y_line = stdout.lines().find(|l| l.starts_with("arg1: ")).unwrap();
        assert_eq!(y_line, "arg1: 12.5,25.0,37.5,50.0,62.5,75.0,70.0,80.0");
    }
}

#[test]
fn test_e2e_macos_air_render_pipeline() {
    let src = r#"
module @e2e_render
target air64-macos14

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
    let m = ir::parse_module(src).unwrap();
    ir::verify_module(&m).unwrap();
    let air = codegen_air::lower_module(&m, &codegen_air::AirOptions::default()).unwrap();
    metal_opt_verify(&air);
    let lib_bytes = air.metallib();

    let Some(runner) = metal_runner() else { return };
    let dir = scratch_dir("render");
    std::fs::create_dir_all(&dir).unwrap();
    let lib_path = dir.join("render.metallib");
    std::fs::write(&lib_path, &lib_bytes).unwrap();
    let out = Command::new(runner)
        .args(["--render", lib_path.to_str().unwrap(), "vs", "fs", "2", "2"])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    if stderr.contains("no Metal device") {
        let _ = std::fs::remove_dir_all(&dir);
        return;
    }
    assert!(out.status.success(), "render failed: {stderr}");
    let stdout = String::from_utf8(out.stdout).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let pixels: Vec<f32> = stdout
        .trim()
        .strip_prefix("pixels: ")
        .unwrap()
        .split(',')
        .map(|s| s.parse::<f32>().unwrap())
        .collect();
    assert_eq!(pixels.len(), 16);
    for px in pixels.chunks_exact(4) {
        assert_eq!(px, &[1.0, 0.5, 0.0, 1.0]);
    }
}
