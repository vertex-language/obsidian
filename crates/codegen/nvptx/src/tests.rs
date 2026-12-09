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

extern crate std;

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use std::path::PathBuf;
use std::sync::OnceLock;

use obsidian_ir::parse_module;

use crate::*;

fn module_sm(body: &str, sm: u16) -> obsidian_ir::Module {
    let text = format!("module @k\ntarget arch=nvptx64, os=cuda, abi=none, gpu=sm_{sm}\n\n{body}");
    let m = parse_module(&text).unwrap_or_else(|e| panic!("parse: {e:?}\n{text}"));
    obsidian_ir::verify_module(&m).unwrap_or_else(|e| panic!("verify: {e:?}\n{text}"));
    m
}

/// Lowers `body` for `sm`, and an `-O3` copy too (the optimizer makes shapes hand-written IR
/// does not: inline immediates, folded selects, inlined calls); both go through `ptxas`.
fn lower_sm(body: &str, sm: u16) -> PtxModule {
    let p = lower_module(&module_sm(body, sm), &PtxOptions::default()).unwrap_or_else(|e| panic!("{e}"));
    ptxas_check(&p);
    ptxas_check(&lower_opt(body, sm));
    p
}

fn lower_opt(body: &str, sm: u16) -> PtxModule {
    let mut m = module_sm(body, sm);
    obsidian_opt::optimize_module(&mut m, obsidian_opt::OptLevel::Aggressive);
    obsidian_ir::verify_module(&m).unwrap_or_else(|e| panic!("verify after -O3: {e:?}\n{m}"));
    lower_module(&m, &PtxOptions::default()).unwrap_or_else(|e| panic!("after -O3: {e}\n{m}"))
}

fn lower(body: &str) -> PtxModule {
    lower_sm(body, 75)
}

fn assert_has(text: &str, needles: &[&str]) {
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
fn ptxas_check(p: &PtxModule) {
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
    assert!(
        out.status.success(),
        "ptxas: {}\n{}",
        String::from_utf8_lossy(&out.stderr),
        numbered(&p.text)
    );
    let _ = std::fs::remove_dir_all(&dir);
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
fn lower_for_gpu(body: &str, cap: u16) -> Option<PtxModule> {
    let sm = device_sm()?;
    Some(lower_sm(body, sm.min(cap)))
}

/// Runs `kernel`; returns the harness's `argI: ...` lines.
fn gpu_run(p: &PtxModule, kernel: &str, threads: u32, group: u32, args: &[&str]) -> Vec<String> {
    let dir = scratch(kernel);
    let src = dir.join("k.ptx");
    std::fs::write(&src, &p.text).unwrap();
    let out = std::process::Command::new(python())
        .arg(harness())
        .arg(&src)
        .arg(kernel)
        .arg(threads.to_string())
        .arg(group.to_string())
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
fn values<T: core::str::FromStr>(line: &str) -> Vec<T>
where
    T::Err: core::fmt::Debug,
{
    let (_, vals) = line.split_once(": ").unwrap();
    if vals.is_empty() {
        return Vec::new();
    }
    vals.split(',').map(|v| v.parse().unwrap()).collect()
}

fn csv<T: ToString>(v: &[T]) -> String {
    v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")
}

include!("../../../gpu/tests_data/expect.rs");

// ---- kernels ----------------------------------------------------------------------------

const VECTOR_ADD: &str = r#"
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

#[test]
fn vector_add_lowers_to_ptx() {
    let p = lower(VECTOR_ADD);
    assert_eq!((p.sm, p.ptx), (75, (6, 3)));
    assert_has(
        &p.text,
        &[
            ".version 6.3\n.target sm_75\n.address_size 64\n",
            ".visible .entry vector_add(\n\t.param .u64 .ptr .global .align 4 vector_add_param_0,",
            "\t.param .u32 vector_add_param_3\n)",
            "ld.param.u64 %rd",
            "%tid.x;",
            "mad.lo.s32 %r",
            "setp.lt.u32 %p",
            "ld.global.b32 %r",
            "add.rn.f32 %r",
            "st.global.b32 [%rd",
            "ret;",
        ],
    );
    assert_eq!(p.kernels.len(), 1);
    assert_eq!(p.kernels[0].params.len(), 4);
    assert_eq!(p.c_string().last(), Some(&0));
}

#[test]
fn device_calls_loops_and_stack_slots() {
    let p = lower(include_str!("../tests_data/sum.obs"));
    assert_has(
        &p.text,
        &[
            ".func (.param .b32 func_retval0) index()",
            ".func scale(\n\t.param .b64 scale_param_0,\n\t.param .b32 scale_param_1\n);",
            ".local .align 4 .b8 __local_",
            "st.local.b32 [%rd",
            "ld.local.b32 %r",
            "call (retval0), index, ();",
            "call scale, (param0, param1);",
            "cvt.rn.f32.s32 %r",
            "bra $L__BB",
        ],
    );
}

#[test]
fn group_memory_barriers_warp_ops_and_math() {
    let p = lower(
        r#"
global @tile: [1024 x i8], align=4, space(group)

export kernel max_threads(256) fn @reduce(%a: ptr(device, f32, read), %out: ptr(device, f32), %n: i32) {
entry:
    %tid = gpu.thread_id.x
    %lid = gpu.local_id.x
    %four = i32.const 4
    %off = i32.mul %tid, %four
    %off64 = i64.ext.u %off
    %p = ptr.add %a, %off64
    %x = f32.load %p
    %e = f32.exp.fast %x
    %l = f32.log %e
    %loff = i32.mul %lid, %four
    %loff64 = i64.ext.u %loff
    %t = ptr.sym @tile
    %tp = ptr.add %t, %loff64
    f32.store %tp, %l
    gpu.barrier group
    %v = f32.load %tp
    %s = f32.gpu.reduce.add %v
    %lane = i32.const 1
    %y = f32.gpu.shuffle.xor %s, %lane
    %w = f32.pow %y, %x
    %sn = f32.sin %w
    %first = gpu.is_first
    br_if %first, write, done
write:
    f32.store %out, %sn
    br done
done:
    ret
}
"#,
    );
    assert_has(
        &p.text,
        &[
            ".shared .align 4 .b8 tile[1024];",
            ".maxntid 256, 1, 1",
            "ex2.approx.f32",
            "mov.u64 %rd",
            "st.shared.b32 [%rd",
            "bar.sync 0;",
            "ld.shared.b32 %r",
            "activemask.b32 %r",
            "shfl.sync.bfly.b32 %r",
            "shfl.sync.idx.b32 %r",
            "brev.b32",
            "setp.eq.u32 %p",
            // precise log / pow / sin run in f64
            "cvt.f64.f32 %rd",
            "div.rn.f64",
            "ld.global.nc.u32",
            ".global .align 4 .u32 __obs_two_over_pi[8] = {0xA2F9836E,",
        ],
    );
    assert_eq!(p.ptx, (6, 3));
}

#[test]
fn atomics_and_integer_ops() {
    let p = lower(
        r#"
global @counts: [64 x i8], align=4, space(group)

export kernel fn @hist(%data: ptr(device, i32, read), %bins: ptr(device, i32), %wide: ptr(device, i64)) {
entry:
    %i = gpu.thread_id.x
    %four = i32.const 4
    %off = i32.mul %i, %four
    %off64 = i64.ext.u %off
    %p = ptr.add %data, %off64
    %v = i32.load %p
    %sh = i32.const 28
    %b = i32.shr.u %v, %sh
    %m = i32.min.u %b, %sh
    %c = i32.popcnt %m
    %boff = i32.mul %c, %four
    %boff64 = i64.ext.u %boff
    %bp = ptr.add %bins, %boff64
    %one = i32.const 1
    %old = i32.atomic.rmw.add.relaxed %bp, %one
    %o2 = i32.atomic.rmw.max_s.seqcst %bp, %v
    %o3 = i32.atomic.rmw.nand.acqrel %bp, %v
    %got = i32.atomic.load.acquire %bp
    i32.atomic.store.release %bp, %got
    %zero = i32.const 0
    %prev, %ok = i32.atomic.cas.relaxed %bp, %zero, %one
    %w64 = i64.ext.u %v
    %o4 = i64.atomic.rmw.sub.relaxed %wide, %w64
    %g = ptr.sym @counts
    %o5 = i32.atomic.rmw.xchg.relaxed %g, %v
    mem.fence seqcst
    ret
}
"#,
    );
    assert_has(
        &p.text,
        &[
            "shr.u32 %r",
            "min.u32 %r",
            "popc.b32 %r",
            "atom.relaxed.gpu.global.add.u32 %r",
            "fence.sc.gpu;\n\tatom.acq_rel.gpu.global.max.s32 %r",
            "atom.acq_rel.gpu.global.cas.b32 %r",
            "ld.acquire.gpu.global.b32 %r",
            "st.release.gpu.global.b32 [%rd",
            "atom.relaxed.gpu.global.cas.b32 %r",
            "neg.s64 %rd",
            "atom.relaxed.gpu.global.add.u64 %rd",
            "atom.relaxed.cta.shared.exch.b32 %r",
        ],
    );
}

#[test]
fn spaces_meet_as_generic_pointers() {
    // @pick reads through a device pointer and a group pointer: on PTX that is a generic
    // pointer, converted where each is made.
    let p = lower(
        r#"
fn @pick(%p: ptr) -> f32 {
entry:
    %v = f32.load %p
    ret %v
}

global @tile: [64 x i8], align=4, space(group)
const @lut: [4 x i8] = "ABCD", align=4

export kernel fn @k(%out: ptr(device, f32), %src: ptr(const, i8)) {
entry:
    %a = call @pick(%out)
    %t = ptr.sym @tile
    %b = call @pick(%t)
    %s = f32.add %a, %b
    f32.store %out, %s
    %l = ptr.sym @lut
    %c = i32.load.ext_u8 %l, offset=2
    %d = i32.load.ext_u8 %src
    %e = i32.add %c, %d
    %f = f32.from_int.u %e
    f32.store %out, %f, offset=4
    ret
}
"#,
    );
    assert_has(
        &p.text,
        &[
            "cvta.shared.u64 %rd",
            "ld.b32 %r",
            "st.b32 [%rd",
            ".global .align 4 .b8 lut[4] = {65, 66, 67, 68};",
            "ld.global.nc.u8 %r",
        ],
    );
}

#[test]
fn versions_follow_the_sm_and_features() {
    let body = r#"
export kernel fn @r(%out: ptr(device, i32)) {
entry:
    %i = gpu.lane_id
    %s = i32.gpu.reduce.add %i
    i32.store %out, %s
    ret
}
"#;
    let p75 = lower_sm(body, 75);
    assert!(!p75.text.contains("redux.sync"), "{}", p75.text);
    assert_has(&p75.text, &["shfl.sync.bfly.b32", "add.s32"]);
    let p80 = lower_sm(body, 80);
    assert_eq!(p80.ptx, (7, 0));
    assert_has(&p80.text, &[".version 7.0\n.target sm_80", "redux.sync.add.s32 %r"]);
    let p70 = lower_sm(body, 70);
    // activemask raises sm_70's 6.0 to 6.2.
    assert_eq!(p70.ptx, (6, 2));
    assert_eq!(sm_min_ptx(90), (7, 8));
    assert_eq!(sm_min_ptx(120), (8, 7));

    // A ptx= ceiling below what the module needs is an error.
    let text = format!("module @k\ntarget arch=nvptx64, os=cuda, abi=none, gpu=sm_75, ptx=6.0\n{body}");
    let m = parse_module(&text).unwrap();
    let e = lower_module(&m, &PtxOptions::default()).err().expect("ceiling ignored");
    assert!(e.msg.contains("6.3") && e.msg.contains("6.0"), "{e}");

    let text = format!("module @k\ntarget arch=nvptx64, os=cuda, abi=none, gpu=sm_60\n{body}");
    let m = parse_module(&text).unwrap();
    assert!(lower_module(&m, &PtxOptions::default()).is_err());
}

#[test]
fn unsupported_programs_are_errors() {
    let m = module_sm(
        r#"
export kernel fn @k(%a: ptr(group, f32), %b: ptr(group, f32)) {
entry:
    ret
}
"#,
        75,
    );
    let e = lower_module(&m, &PtxOptions::default()).err().expect("two group params accepted");
    assert!(e.msg.contains("ptr(group)"), "{e}");

    let m = module_sm(
        r#"
export kernel fn @k(%a: ptr(device, i8)) {
entry:
    %one = i8.const 1
    %o = i8.atomic.rmw.add.relaxed %a, %one
    ret
}
"#,
        75,
    );
    let e = lower_module(&m, &PtxOptions::default()).err().expect("i8 atomic accepted");
    assert!(e.msg.contains("atomics"), "{e}");

    let mut m = module_sm(VECTOR_ADD, 75);
    m.target.arch = obsidian_ir::Arch::Air64;
    assert!(lower_module(&m, &PtxOptions::default()).is_err());
}

#[test]
fn fast_math_uses_approximate_instructions() {
    let body = r#"
export kernel fn @m(%out: ptr(device, f32), %x: f32) {
entry:
    %a = f32.sin %x
    %b = f32.div %a, %x
    %c = f32.rsqrt %b
    f32.store %out, %c
    ret
}
"#;
    let m = module_sm(body, 75);
    let fast = lower_module(&m, &PtxOptions { fast_math: true }).unwrap();
    ptxas_check(&fast);
    assert_has(&fast.text, &["sin.approx.f32", "div.full.f32", "rsqrt.approx.f32"]);
    let precise = lower_module(&m, &PtxOptions::default()).unwrap();
    assert_has(&precise.text, &["div.rn.f32", "sqrt.rn.f64", "rcp.rn.f64"]);
    assert!(!precise.text.contains(".approx"), "{}", precise.text);
}

// ---- on the GPU -------------------------------------------------------------------------

#[test]
fn gpu_vector_add() {
    let Some(p) = lower_for_gpu(VECTOR_ADD, 120) else { return };
    let out = gpu_run(
        &p,
        "vector_add",
        8,
        8,
        &["buf:f32:1,2,3,4,5,6,7,8", "buf:f32:10,20,30,40,50,60,70,80", "zero:f32:8", "val:i32:6"],
    );
    assert_eq!(out[2], "arg2: 11.0,22.0,33.0,44.0,55.0,66.0,0.0,0.0");
}

#[test]
fn gpu_loops_device_calls_and_stack_slots() {
    let Some(p) = lower_for_gpu(include_str!("../tests_data/sum.obs"), 120) else { return };
    let out = gpu_run(&p, "sum", 4, 4, &["zero:f32:4", "val:i32:4"]);
    // (0 + 1 + 2 + 3) * 0.5 at every thread's index.
    assert_eq!(out[0], "arg0: 3.0,3.0,3.0,3.0");
}

#[test]
fn gpu_group_memory_barrier_and_warp_sum() {
    let body = r#"
global @tile: [256 x i8], align=4, space(group)

export kernel max_threads(64) fn @shift(%a: ptr(device, f32, read), %out: ptr(device, f32)) {
entry:
    %tid = gpu.thread_id.x
    %lid = gpu.local_id.x
    %four = i32.const 4
    %off = i32.mul %tid, %four
    %off64 = i64.ext.u %off
    %p = ptr.add %a, %off64
    %x = f32.load %p
    %loff = i32.mul %lid, %four
    %loff64 = i64.ext.u %loff
    %t = ptr.sym @tile
    %tp = ptr.add %t, %loff64
    f32.store %tp, %x
    gpu.barrier group
    %one = i32.const 1
    %nl = i32.xor %lid, %one
    %noff = i32.mul %nl, %four
    %noff64 = i64.ext.u %noff
    %np = ptr.add %t, %noff64
    %y = f32.load %np
    %s = f32.gpu.reduce.add %x
    %r = f32.add %y, %s
    %q = ptr.add %out, %off64
    f32.store %q, %r
    ret
}
"#;
    lower(body);
    let Some(p) = lower_for_gpu(body, 120) else { return };
    // Four threads: a partial warp.
    let out = gpu_run(&p, "shift", 4, 4, &["buf:f32:1,2,3,4", "zero:f32:4"]);
    assert_eq!(out[1], "arg1: 12.0,11.0,14.0,13.0");
    // Two full warps.
    let a: Vec<f32> = (0..64).map(|i| i as f32).collect();
    let out = gpu_run(&p, "shift", 64, 64, &[&format!("buf:f32:{}", csv(&a)), "zero:f32:64"]);
    let got: Vec<f32> = values(&out[1]);
    for (i, g) in got.iter().enumerate() {
        let warp = (i / 32) * 32;
        let sum: f32 = (warp..warp + 32).map(|k| k as f32).sum();
        assert_eq!(*g, (i ^ 1) as f32 + sum, "lane {i}");
    }
}

#[test]
fn gpu_atomics() {
    let body = r#"
export kernel fn @count(%bins: ptr(device, i32), %flag: ptr(device, i32), %wide: ptr(device, i64), %f: ptr(device, f32)) {
entry:
    %i = gpu.thread_id.x
    %three = i32.const 3
    %b = i32.and %i, %three
    %four = i32.const 4
    %boff = i32.mul %b, %four
    %boff64 = i64.ext.u %boff
    %bp = ptr.add %bins, %boff64
    %one = i32.const 1
    %old = i32.atomic.rmw.add.relaxed %bp, %one
    %zero = i32.const 0
    %prev, %ok = i32.atomic.cas.relaxed %flag, %zero, %one
    %i64 = i64.ext.u %i
    %o = i64.atomic.rmw.add.seqcst %wide, %i64
    %mx = i32.atomic.rmw.max_u.acqrel %flag, %i
    %fi = f32.from_int.u %i
    %of = f32.atomic.rmw.add.relaxed %f, %fi
    ret
}
"#;
    lower(body);
    let Some(p) = lower_for_gpu(body, 120) else { return };
    let out = gpu_run(&p, "count", 64, 32, &["zero:i32:4", "zero:i32:1", "zero:i64:1", "zero:f32:1"]);
    assert_eq!(out[0], "arg0: 16,16,16,16");
    // The cas set it to 1 once; max_u then raised it to the largest thread index.
    assert_eq!(out[1], "arg1: 63");
    assert_eq!(out[2], "arg2: 2016");
    assert_eq!(out[3], "arg3: 2016.0");
}

const WARP: &str = include_str!("../../../gpu/tests_data/warp.obs");


#[test]
fn gpu_warp_operations() {
    // sm_75: shuffle trees; the device's own SM: redux.sync from sm_80.
    lower_sm(WARP, 75);
    lower_sm(WARP, 80);
    let Some(dev) = device_sm() else { return };
    let mut sms = vec![75.min(dev)];
    if dev >= 80 {
        sms.push(dev.min(120));
    }
    for sm in sms {
        let p = lower_sm(WARP, sm);
        for g in [32usize, 20, 1] {
            let out = gpu_run(&p, "warp", g as u32, g as u32, &[&format!("zero:i32:{}", g * 8), &format!("zero:f32:{}", g * 2)]);
            let bad = check_warp(&values::<i32>(&out[0]), &values::<f32>(&out[1]), g);
            assert!(bad.is_empty(), "sm_{sm}:\n{}", bad.join("\n"));
        }
    }
}

#[test]
fn gpu_dynamic_group_memory() {
    let body = r#"
export kernel fn @rev(%a: ptr(device, f32, read), %out: ptr(device, f32), %t: ptr(group, f32)) {
entry:
    %lid = gpu.local_id.x
    %n = gpu.group_size.x
    %four = i32.const 4
    %off = i32.mul %lid, %four
    %off64 = i64.ext.u %off
    %p = ptr.add %a, %off64
    %x = f32.load %p
    %tp = ptr.add %t, %off64
    f32.store %tp, %x
    gpu.barrier group
    %one = i32.const 1
    %last = i32.sub %n, %one
    %r = i32.sub %last, %lid
    %roff = i32.mul %r, %four
    %roff64 = i64.ext.u %roff
    %rp = ptr.add %t, %roff64
    %y = f32.load %rp
    %q = ptr.add %out, %off64
    f32.store %q, %y
    ret
}
"#;
    lower(body);
    let Some(p) = lower_for_gpu(body, 120) else { return };
    assert_eq!(p.kernels[0].params.len(), 3);
    let a: Vec<f32> = (0..128).map(|i| i as f32).collect();
    let out = gpu_run(&p, "rev", 128, 128, &[&format!("buf:f32:{}", csv(&a)), "zero:f32:128", "group:512"]);
    let got: Vec<f32> = values(&out[1]);
    let want: Vec<f32> = (0..128).rev().map(|i| i as f32).collect();
    assert_eq!(got, want);
}

#[test]
fn gpu_spaces_meet_as_generic_pointers() {
    let body = r#"
fn @pick(%p: ptr) -> f32 {
entry:
    %v = f32.load %p
    ret %v
}

global @tile: [64 x i8], align=4, space(group)

export kernel fn @k(%out: ptr(device, f32)) {
entry:
    %t = ptr.sym @tile
    %seven = f32.const 7.0
    f32.store %t, %seven
    gpu.barrier group
    %a = call @pick(%out)
    %b = call @pick(%t)
    %s = f32.add %a, %b
    f32.store %out, %s
    ret
}
"#;
    lower(body);
    let Some(p) = lower_for_gpu(body, 120) else { return };
    let out = gpu_run(&p, "k", 1, 1, &["buf:f32:5"]);
    assert_eq!(out[0], "arg0: 12.0");
}

/// One thread per (a, b) pair; 32 results each.
const INTS: &str = include_str!("../../../gpu/tests_data/ints.obs");


#[test]
fn gpu_integer_ops() {
    // Lowers here even without a GPU.
    lower(INTS);
    let Some(p) = lower_for_gpu(INTS, 120) else { return };
    let a: Vec<i32> = INT_PAIRS.iter().map(|p| p.0).collect();
    let b: Vec<i32> = INT_PAIRS.iter().map(|p| p.1).collect();
    let n = INT_PAIRS.len();
    let out = gpu_run(
        &p,
        "ints",
        n as u32,
        n as u32,
        &[&format!("buf:i32:{}", csv(&a)), &format!("buf:i32:{}", csv(&b)), &format!("zero:i32:{}", n * 32)],
    );
    let bad = check_ints(&values(&out[2]));
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// One thread per input; 16 results each: nine precise, seven fast.
const MATH: &str = include_str!("../../../gpu/tests_data/math.obs");



#[test]
fn gpu_math() {
    lower(MATH);
    let Some(p) = lower_for_gpu(MATH, 120) else { return };
    let xs = math_inputs();
    let n = xs.len();
    let inputs: Vec<String> = xs.iter().map(|x| format!("{x:e}")).collect();
    let out = gpu_run(
        &p,
        "math",
        n.div_ceil(32) as u32 * 32,
        32,
        &[&format!("buf:f32:{}", inputs.join(",")), &format!("zero:f32:{}", n * 16), &format!("val:i32:{n}")],
    );
    // f64 libm rounded to f32 is within 1 ulp of correctly rounded.
    let tol = MathTolerance { precise: [1; 9], ftz: false, trig_range: f32::INFINITY };
    let bad = check_math(&xs, &values(&out[1]), &tol);
    assert!(bad.is_empty(), "{} wrong:\n{}", bad.len(), bad.join("\n"));
}
