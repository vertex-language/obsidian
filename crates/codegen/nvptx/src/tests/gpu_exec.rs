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

