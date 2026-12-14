use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::*;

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
    let Some(p) = lower_for_gpu(include_str!("../../tests_data/sum.obs"), 120) else { return };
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

const WARP: &str = include_str!("../../../../gpu/tests_data/warp.obs");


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
const INTS: &str = include_str!("../../../../gpu/tests_data/ints.obs");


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
const MATH: &str = include_str!("../../../../gpu/tests_data/math.obs");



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


/// The body of one of AIR's golden kernels (`codegen/air/tests_data/kernels`), without its
/// `module` and `target` lines, so it can be given an `nvptx64` target.
fn air_kernel(name: &str) -> String {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../air/tests_data/kernels").join(name);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    text.lines().filter(|l| !l.starts_with("module ") && !l.starts_with("target ")).collect::<Vec<_>>().join("\n")
}

/// The shared suite: AIR's ten golden kernels, unchanged, through `ptxas` at three SMs and
/// on the GPU, with the results the Metal tests expect.
#[test]
fn gpu_air_golden_kernels() {
    let names = [
        "01_vector_add.obs",
        "02_saxpy.obs",
        "03_reduce_sum.obs",
        "04_prefix_scan.obs",
        "05_dot_product.obs",
        "06_histogram.obs",
        "07_matmul_naive.obs",
        "08_transpose_tiled.obs",
        "09_softmax_subgroup.obs",
        "10_half_vec4_scale.obs",
    ];
    for n in names {
        let body = air_kernel(n);
        for sm in [75, 80, 90] {
            lower_sm(&body, sm);
        }
    }
    let Some(sm) = device_sm() else { return };
    let gpu = |n: &str| lower_sm(&air_kernel(n), sm.min(120));

    let out = gpu_run(&gpu(names[0]), "vector_add", 8, 8, &["buf:f32:1,2,3,4,5,6,7,8", "buf:f32:10,20,30,40,50,60,70,80", "zero:f32:8", "val:i32:6"]);
    assert_eq!(out[2], "arg2: 11.0,22.0,33.0,44.0,55.0,66.0,0.0,0.0");

    let out = gpu_run(&gpu(names[1]), "saxpy", 4, 4, &["buf:f32:1,2,3,4", "buf:f32:10,20,30,40", "val:f32:3.0", "val:i32:4"]);
    assert_eq!(out[1], "arg1: 13.0,26.0,39.0,52.0");

    // Two groups of one warp each.
    let a: Vec<f32> = (0..64).map(|i| i as f32).collect();
    let out = gpu_run(&gpu(names[2]), "reduce_sum", 64, 32, &[&format!("buf:f32:{}", csv(&a)), "zero:f32:2"]);
    assert_eq!(out[1], "arg1: 496.0,1520.0");

    let p = gpu(names[3]);
    let out = gpu_run(&p, "prefix_scan", 8, 8, &["buf:i32:1,2,3,4,5,6,7,8", "zero:i32:8", "zero:i32:8"]);
    assert_eq!(out[1], "arg1: 1,3,6,10,15,21,28,36");
    assert_eq!(out[2], "arg2: 0,1,3,6,10,15,21,28");
    // A full warp takes the shuffle ladder, not the mask walk.
    let xs: Vec<i32> = (1..=32).collect();
    let out = gpu_run(&p, "prefix_scan", 32, 32, &[&format!("buf:i32:{}", csv(&xs)), "zero:i32:32", "zero:i32:32"]);
    let incl: Vec<i32> = xs.iter().scan(0, |s, x| { *s += x; Some(*s) }).collect();
    let excl: Vec<i32> = incl.iter().zip(&xs).map(|(s, x)| s - x).collect();
    assert_eq!(values::<i32>(&out[1]), incl);
    assert_eq!(values::<i32>(&out[2]), excl);

    // 64 threads: two warps each add their partial sum.
    let b = vec![2.0f32; 64];
    let out = gpu_run(&gpu(names[4]), "dot_product", 64, 64, &[&format!("buf:f32:{}", csv(&a)), &format!("buf:f32:{}", csv(&b)), "zero:f32:1"]);
    assert_eq!(out[2], "arg2: 4032.0");

    let out = gpu_run(&gpu(names[5]), "histogram", 8, 8, &["buf:i32:0,1,1,2,2,2,7,7", "zero:i32:8", "val:i32:8"]);
    assert_eq!(out[1], "arg1: 1,2,3,0,0,0,0,2");

    // 6x6 in a grid of 8x8 threads (groups of 4x4): the edge threads do nothing.
    let n = 6usize;
    let ma: Vec<f32> = (0..n * n).map(|i| (i % 7) as f32 - 3.0).collect();
    let mb: Vec<f32> = (0..n * n).map(|i| (i % 5) as f32 * 0.5).collect();
    let out = gpu_run_dims(
        &gpu(names[6]),
        "matmul",
        "8x8",
        "4x4",
        &[&format!("buf:f32:{}", csv(&ma)), &format!("buf:f32:{}", csv(&mb)), &format!("zero:f32:{}", n * n), &format!("val:i32:{n}")],
    );
    let mut want = vec![0f32; n * n];
    for r in 0..n {
        for c in 0..n {
            let mut acc = 0f32;
            for k in 0..n {
                acc = ma[r * n + k].mul_add(mb[k * n + c], acc);
            }
            want[r * n + c] = acc;
        }
    }
    assert_eq!(values::<f32>(&out[2]), want);

    // 16x16 through 8x8 tiles. The kernel reads its tile transposed and also writes `out`
    // transposed, so it is not a transpose: thread (gx, gy) of the tile at (x0, y0) writes
    // out[gx * w + gy] = in[(y0 + lx) * w + x0 + ly]. Within one tile that is a copy. The
    // check is of what the IR says, the same on every backend.
    let w = 16usize;
    let m: Vec<f32> = (0..w * w).map(|i| i as f32).collect();
    let out = gpu_run_dims(&gpu(names[7]), "transpose", "16x16", "8x8", &[&format!("buf:f32:{}", csv(&m)), &format!("zero:f32:{}", w * w), &format!("val:i32:{w}")]);
    let got: Vec<f32> = values(&out[1]);
    for gy in 0..w {
        for gx in 0..w {
            let (lx, ly) = (gx % 8, gy % 8);
            let (x0, y0) = (gx - lx, gy - ly);
            assert_eq!(got[gx * w + gy], m[(y0 + lx) * w + x0 + ly], "transpose thread ({gx}, {gy})");
        }
    }

    // One warp; precise exp, IEEE division.
    let xs: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.37).collect();
    let out = gpu_run(&gpu(names[8]), "softmax", 32, 32, &[&format!("buf:f32:{}", csv(&xs)), "zero:f32:32"]);
    let mx = xs.iter().cloned().fold(f32::MIN, f32::max);
    let es: Vec<f64> = xs.iter().map(|x| f64::from(x - mx).exp()).collect();
    let total: f64 = es.iter().sum();
    let got: Vec<f32> = values(&out[1]);
    for (i, (g, e)) in got.iter().zip(&es).enumerate() {
        let w = e / total;
        assert!((f64::from(*g) - w).abs() <= 1e-6 * w.max(1e-3), "softmax[{i}]: {g} vs {w}");
    }
    let s: f32 = got.iter().sum();
    assert!((s - 1.0).abs() < 1e-5, "softmax sums to {s}");

    // f32x4 vectors scaled by an f16 parameter, four lanes per thread.
    let v: Vec<f32> = (0..8).map(|i| i as f32 * 0.25 - 1.5).collect();
    let out = gpu_run(&gpu(names[9]), "vec4_scale", 2, 2, &[&format!("buf:f32:{}", csv(&v)), "zero:f32:8", "val:f16:2.5"]);
    assert_eq!(values::<f32>(&out[1]), v.iter().map(|x| x * 2.5).collect::<Vec<_>>());
}

const MATH64: &str = r#"
export kernel fn @math64(%xs: ptr(device, f64, read), %ys: ptr(device, f64, read), %out: ptr(device, f64), %n: i32) {
entry:
    %t = gpu.thread_id.x
    %ok = i32.cmp.ult %t, %n
    br_if %ok, body, done
body:
    %eight = i32.const 8
    %off = i32.mul %t, %eight
    %off64 = i64.ext.u %off
    %px = ptr.add %xs, %off64
    %x = f64.load %px
    %py = ptr.add %ys, %off64
    %y = f64.load %py
    %c72 = i32.const 72
    %row = i32.mul %t, %c72
    %row64 = i64.ext.u %row
    %o = ptr.add %out, %row64
    %r0 = f64.exp %x
    f64.store %o, %r0
    %r1 = f64.exp2 %x
    f64.store %o, %r1, offset=8
    %r2 = f64.log %x
    f64.store %o, %r2, offset=16
    %r3 = f64.log2 %x
    f64.store %o, %r3, offset=24
    %r4 = f64.sin %x
    f64.store %o, %r4, offset=32
    %r5 = f64.cos %x
    f64.store %o, %r5, offset=40
    %r6 = f64.tan.fast %x
    f64.store %o, %r6, offset=48
    %r7 = f64.pow %x, %y
    f64.store %o, %r7, offset=56
    %r8 = f64.rsqrt %x
    f64.store %o, %r8, offset=64
    br done
done:
    ret
}
"#;

/// Units in the last place between two `f64`s; NaN matches NaN.
fn ulps64(a: f64, b: f64) -> u64 {
    if a.is_nan() && b.is_nan() || a.to_bits() == b.to_bits() {
        return 0;
    }
    if a.is_nan() || b.is_nan() || a.is_infinite() || b.is_infinite() {
        return u64::MAX;
    }
    let key = |v: f64| {
        let b = v.to_bits() as i64;
        if b < 0 { i64::MIN - b } else { b }
    };
    key(a).abs_diff(key(b))
}

/// `(x, y)` pairs: special values, hard cases and pseudo-random ones across the range.
fn math64_inputs() -> Vec<(f64, f64)> {
    let specials = [
        0.0, -0.0, 1.0, -1.0, 0.5, 2.0, 10.0, -2.5, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, f64::MAX, f64::MIN_POSITIVE,
        1e-310, 5e-324, -1e-310, 1e22, 1e300, -1e300, 5.319372648326541e255, 1.5707963267948966, 3.141592653589793,
        4.71238898038469, 6.283185307179586, 0.7853981633974483, 0.6744, 1647099.0, 1647100.0, 1e6, 3.0e15, 709.78,
        709.7827128933841, 710.0, -708.0, -745.0, -745.2, -750.0, 1024.0, 1023.99, -1074.0, -1075.5, 1e-20, -1e-9,
        1.0000000000000002, 0.9999999999999999, 1.4142135623730951, 0.7071067811865476, 2.0f64.powi(-1022) * 1.5,
    ];
    let ys = [2.5, -3.0, 0.5, 3.0, -0.5, 1e-3, 100.0, -1022.0];
    let mut v: Vec<(f64, f64)> = Vec::new();
    for (i, &x) in specials.iter().enumerate() {
        v.push((x, ys[i % ys.len()]));
    }
    // pow's own special cases.
    let pow_cases = [
        (0.0, -1.0), (-0.0, -1.0), (-0.0, 3.0), (-0.0, 0.5), (0.0, f64::NEG_INFINITY), (-1.0, f64::INFINITY), (0.5, f64::INFINITY),
        (2.0, f64::NEG_INFINITY), (f64::NEG_INFINITY, 3.0), (f64::NEG_INFINITY, -3.0), (f64::NEG_INFINITY, 2.5), (-2.0, 0.5),
        (-2.0, 3.0), (-2.0, 1e300), (f64::NAN, 0.0), (1.0, f64::NAN), (2.0, 1023.0), (2.0, -1074.0), (2.0, 1024.0), (-8.0, -1.0 / 3.0),
        (10.0, 308.0), (10.0, -323.0), (1.0000001, 1e9), (0.9999999, 1e9), (1e-300, -1.02), (7.0, 2.0),
    ];
    v.extend(pow_cases);
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    for i in 0..1024 {
        let r = next();
        let m = r & 0x000F_FFFF_FFFF_FFFF;
        let x = match i % 4 {
            // Anywhere in the range, either sign.
            0 => f64::from_bits(r & !(0x7FFu64 << 52) | ((next() % 2046 + 1) << 52)),
            // Moderate: 2^-30 .. 2^30.
            1 => f64::from_bits(m | ((1023 - 30 + next() % 61) << 52)) * if r >> 63 != 0 { -1.0 } else { 1.0 },
            // Near 1.
            2 => 1.0 + (m as f64 / (1u64 << 52) as f64 - 0.5) * 2f64.powi(-((next() % 40) as i32)),
            // -760 .. 720, for exp.
            _ => (m as f64 / (1u64 << 52) as f64) * 1480.0 - 760.0,
        };
        // pow: a positive base and an exponent keeping the result mostly finite.
        let b = f64::from_bits(m | ((1023 - 20 + next() % 41) << 52));
        let y = ((next() % 20001) as f64 / 10000.0 - 1.0) * 700.0 / b.ln().abs().max(1e-3);
        v.push((x, y));
        if i % 2 == 0 {
            v.push((b, y));
        }
    }
    v
}

#[test]
fn gpu_math64() {
    let p = lower(MATH64);
    assert_has(&p.text, &["__obs_two_over_pi64", "fma.rn.f64", "div.rn.f64"]);
    let Some(sm) = device_sm() else { return };
    let p = lower_sm(MATH64, sm.min(120));
    let v = math64_inputs();
    let n = v.len();
    let fmt = |f: &dyn Fn(&(f64, f64)) -> f64| v.iter().map(|p| format!("{:e}", f(p))).collect::<Vec<_>>().join(",");
    let out = gpu_run(
        &p,
        "math64",
        n.div_ceil(64) as u32 * 64,
        64,
        &[&format!("buf:f64:{}", fmt(&|p| p.0)), &format!("buf:f64:{}", fmt(&|p| p.1)), &format!("zero:f64:{}", n * 9), &format!("val:i32:{n}")],
    );
    let o: Vec<f64> = values(&out[2]);
    let names = ["exp", "exp2", "log", "log2", "sin", "cos", "tan", "pow", "rsqrt"];
    let tol = [1, 1, 1, 1, 1, 1, 1, 2, 1];
    let mut bad = Vec::new();
    let mut worst = [0u64; 9];
    for (i, &(x, y)) in v.iter().enumerate() {
        let mut want = [x.exp(), x.exp2(), x.ln(), x.log2(), x.sin(), x.cos(), x.tan(), x.powf(y), 1.0 / x.sqrt()];
        // 6381956970095103·2^797, the double closest to a multiple of π/2: glibc is 8 and 14
        // ulp off here; these are from a 2400-bit π.
        if x == 5.319372648326541e255 {
            want[4..7].copy_from_slice(&[1.0, -4.687165924254628e-19, -2.133485385753704e18]);
        }
        for k in 0..9 {
            let got = o[i * 9 + k];
            let u = ulps64(got, want[k]);
            if u != u64::MAX {
                worst[k] = worst[k].max(u);
            }
            if u > tol[k] {
                let arg = if k == 7 { format!("{x:e}, {y:e}") } else { format!("{x:e}") };
                bad.push(format!("{}({arg}): got {got:e}, want {:e} ({} ulp)", names[k], want[k], if u == u64::MAX { "∞".into() } else { u.to_string() }));
            }
        }
    }
    std::eprintln!("f64 math, worst ulp over {n} inputs: {:?}", names.iter().zip(worst).collect::<Vec<_>>());
    assert!(bad.is_empty(), "{} wrong:\n{}", bad.len(), bad.iter().take(60).cloned().collect::<Vec<_>>().join("\n"));
}

#[test]
fn gpu_two_results() {
    let Some(p) = lower_for_gpu(super::lowering::PAIRS_SRC, 120) else { return };
    let out = gpu_run(&p, "pairs", 4, 4, &["zero:i64:4"]);
    // (i + 1) + i at every thread's index.
    assert_eq!(out[0], "arg0: 1,3,5,7");
}
