//! `f16`, `bf16` and the portable vectors (`v32`, `v64`, `v128`), checked on the GPU against
//! host arithmetic rounded exactly.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use super::*;

// ---- host references --------------------------------------------------------------------

/// `x` rounded to nearest even in a binary format with `man` fraction bits and `ebits`
/// exponent bits (`f16`: 10, 5; `bf16`: 7, 8), as bits. NaN becomes the format's quiet NaN.
fn round_to(x: f64, man: u32, ebits: u32) -> u16 {
    let bias = (1i32 << (ebits - 1)) - 1;
    let sign = if x.is_sign_negative() { 1u16 << 15 } else { 0 };
    let inf = (((1u32 << ebits) - 1) << man) as u16;
    if x.is_nan() {
        return inf | (1 << (man - 1));
    }
    let a = x.abs();
    if a.is_infinite() {
        return sign | inf;
    }
    if a == 0.0 {
        return sign;
    }
    let emin = 1 - bias;
    let e = (a.log2().floor() as i32).max(emin);
    // A power-of-two quantum: the division and multiplication are exact.
    let q = 2f64.powi(e - man as i32);
    let r = (a / q).round_ties_even() * q;
    if r >= 2f64.powi(bias + 1) {
        return sign | inf;
    }
    let e2 = (r.log2().floor() as i32).max(emin);
    let bits = if r < 2f64.powi(emin) {
        (r / 2f64.powi(emin - man as i32)) as u32
    } else {
        let frac = (r / 2f64.powi(e2 - man as i32)) as u32 - (1 << man);
        (((e2 + bias) as u32) << man) | frac
    };
    sign | bits as u16
}

fn to_f16(x: f64) -> u16 {
    round_to(x, 10, 5)
}

fn to_bf16(x: f64) -> u16 {
    round_to(x, 7, 8)
}

fn f16_val(h: u16) -> f64 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = i32::from((h >> 10) & 31);
    let m = f64::from(h & 1023);
    match e {
        0 => s * m * 2f64.powi(-24),
        31 if m == 0.0 => s * f64::INFINITY,
        31 => f64::NAN,
        _ => s * (1.0 + m / 1024.0) * 2f64.powi(e - 15),
    }
}

fn bf16_val(h: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(h) << 16))
}

/// IEEE 754-2019 `minimum` / `maximum` of numbers, as PTX's `min` / `max` give them: a NaN
/// operand yields the other, and -0 is below +0.
fn fminmax(x: f64, y: f64, max: bool) -> f64 {
    if x.is_nan() {
        return y;
    }
    if y.is_nan() {
        return x;
    }
    if x == 0.0 && y == 0.0 {
        let neg = if max { x.is_sign_negative() && y.is_sign_negative() } else { x.is_sign_negative() || y.is_sign_negative() };
        return if neg { -0.0 } else { 0.0 };
    }
    if max { x.max(y) } else { x.min(y) }
}

/// Two 16-bit float bit patterns are the same value (any NaN equals any NaN).
fn same16(a: u16, b: u16, val: fn(u16) -> f64) -> bool {
    a == b || (val(a).is_nan() && val(b).is_nan())
}

// ---- scalar f16 / bf16 ------------------------------------------------------------------

/// Per element: 18 `f16` results, 18 `bf16` results and 6 `i32` results.
const HALVES: &str = r#"
export kernel fn @halves(%a: ptr(device, f16, read), %b: ptr(device, f16, read), %ba: ptr(device, bf16, read), %bb: ptr(device, bf16, read), %oh: ptr(device, f16), %ob: ptr(device, bf16), %oi: ptr(device, i32), %n: i32) {
entry:
    %i = gpu.thread_id.x
    %ok = i32.cmp.ult %i, %n
    br_if %ok, body, done
body:
    %i64 = i64.ext.u %i
    %two = i64.const 2
    %off = i64.mul %i64, %two
    %pa = ptr.add %a, %off
    %x = f16.load %pa
    %pb = ptr.add %b, %off
    %y = f16.load %pb
    %h0 = f16.add %x, %y
    %h1 = f16.sub %x, %y
    %h2 = f16.mul %x, %y
    %h3 = f16.div %x, %y
    %h4 = f16.fma %x, %y, %x
    %ax = f16.abs %x
    %h5 = f16.sqrt %ax
    %h6 = f16.min %x, %y
    %h7 = f16.max %x, %y
    %h8 = f16.neg %x
    %h9 = f16.copysign %x, %y
    %h10 = f16.floor %x
    %h11 = f16.nearest %x
    %xf = f32.promote %x
    %k = f32.const 1.1
    %xk = f32.mul %xf, %k
    %h12 = f16.demote %xk
    %xd = f64.promote %x
    %three = f64.const 3.0
    %x3 = f64.div %xd, %three
    %h13 = f16.demote %x3
    %ii = i32.const 1000
    %im = i32.mul %i, %ii
    %h14 = f16.from_int.s %im
    %h15 = f16.exp %x
    %xb = bf16.demote %xf
    %xbf = f32.promote %xb
    %h16 = f16.demote %xbf
    %h17 = f16.ceil %x
    %c36 = i64.const 36
    %oo = i64.mul %i64, %c36
    %po = ptr.add %oh, %oo
    f16.store %po, %h0
    f16.store %po, %h1, offset=2
    f16.store %po, %h2, offset=4
    f16.store %po, %h3, offset=6
    f16.store %po, %h4, offset=8
    f16.store %po, %h5, offset=10
    f16.store %po, %h6, offset=12
    f16.store %po, %h7, offset=14
    f16.store %po, %h8, offset=16
    f16.store %po, %h9, offset=18
    f16.store %po, %h10, offset=20
    f16.store %po, %h11, offset=22
    f16.store %po, %h12, offset=24
    f16.store %po, %h13, offset=26
    f16.store %po, %h14, offset=28
    f16.store %po, %h15, offset=30
    f16.store %po, %h16, offset=32
    f16.store %po, %h17, offset=34
    %pba = ptr.add %ba, %off
    %u = bf16.load %pba
    %pbb = ptr.add %bb, %off
    %w = bf16.load %pbb
    %g0 = bf16.add %u, %w
    %g1 = bf16.sub %u, %w
    %g2 = bf16.mul %u, %w
    %g3 = bf16.div %u, %w
    %g4 = bf16.fma %u, %w, %u
    %au = bf16.abs %u
    %g5 = bf16.sqrt %au
    %g6 = bf16.min %u, %w
    %g7 = bf16.max %u, %w
    %g8 = bf16.neg %u
    %g9 = bf16.copysign %u, %w
    %g10 = bf16.floor %u
    %g11 = bf16.nearest %u
    %uf = f32.promote %u
    %uk = f32.mul %uf, %k
    %g12 = bf16.demote %uk
    %ud = f64.promote %u
    %u3 = f64.div %ud, %three
    %g13 = bf16.demote %u3
    %big = i64.const 123456789
    %bi = i64.ext.u %i
    %bm = i64.mul %bi, %big
    %g14 = bf16.from_int.s %bm
    %g15 = bf16.exp %u
    %g16 = bf16.demote %xf
    %g17 = bf16.ceil %u
    %pb2 = ptr.add %ob, %oo
    bf16.store %pb2, %g0
    bf16.store %pb2, %g1, offset=2
    bf16.store %pb2, %g2, offset=4
    bf16.store %pb2, %g3, offset=6
    bf16.store %pb2, %g4, offset=8
    bf16.store %pb2, %g5, offset=10
    bf16.store %pb2, %g6, offset=12
    bf16.store %pb2, %g7, offset=14
    bf16.store %pb2, %g8, offset=16
    bf16.store %pb2, %g9, offset=18
    bf16.store %pb2, %g10, offset=20
    bf16.store %pb2, %g11, offset=22
    bf16.store %pb2, %g12, offset=24
    bf16.store %pb2, %g13, offset=26
    bf16.store %pb2, %g14, offset=28
    bf16.store %pb2, %g15, offset=30
    bf16.store %pb2, %g16, offset=32
    bf16.store %pb2, %g17, offset=34
    %lt = f16.cmp.lt %x, %y
    %i0 = i32.ext.u %lt
    %i1 = i32.from_float.sat_s %x
    %le = bf16.cmp.le %u, %w
    %i2 = i32.ext.u %le
    %i3 = i32.from_float.trunc_u %u
    %i4 = i16.bitcast %x
    %i4w = i32.ext.u %i4
    %sel = f16.select %lt, %x, %y
    %i5h = i16.bitcast %sel
    %i5 = i32.ext.u %i5h
    %c24 = i64.const 24
    %io = i64.mul %i64, %c24
    %pi = ptr.add %oi, %io
    i32.store %pi, %i0
    i32.store %pi, %i1, offset=4
    i32.store %pi, %i2, offset=8
    i32.store %pi, %i3, offset=12
    i32.store %pi, %i4w, offset=16
    i32.store %pi, %i5, offset=20
    br done
done:
    ret
}
"#;

/// The inputs: ordinary values, subnormals, overflow, signed zeros and NaN.
fn half_inputs() -> (Vec<f64>, Vec<f64>) {
    let mut a = vec![1.5, -2.25, 0.1, 3.0, 65504.0, 6.0e-8, -0.0, 7.75, 1000.0, -300.5, 0.333, 2.0e-5, 100.0, f64::NAN, 1.0e-3, -1.0];
    let mut b = vec![2.0, 0.75, -0.3, 0.0, 2.0, 1.0e-7, 0.0, -7.75, 0.001, 12.5, 3.0, -2.0e-5, 1.0e5, 1.0, 1.0e-3, -1.0];
    for k in 0..16 {
        let t = f64::from(k);
        a.push((t * 0.731 - 5.0) * 1.37f64.powi(k % 7));
        b.push((t * -0.419 + 3.0) * 0.83f64.powi(k % 5));
    }
    (a, b)
}

#[test]
fn halves_lower_for_every_sm() {
    for sm in [70, 75, 80, 90] {
        let p = lower_sm(HALVES, sm);
        if sm < 80 {
            assert!(!p.text.contains("cvt.rn.bf16.f32"), "bf16 rounding needs sm_80:\n{}", p.text);
        } else {
            assert!(p.text.contains("cvt.rn.bf16.f32"));
        }
        assert_has(&p.text, &["add.rn.f16", "fma.rn.f16", "cvt.f32.f16", "cvt.rn.f16.f64", ".param .u64 .ptr .global .align 2"]);
    }
}

#[test]
fn gpu_halves() {
    let Some(sm) = device_sm() else { return };
    let (af, bf) = half_inputs();
    let n = af.len();
    let a: Vec<u16> = af.iter().map(|&x| to_f16(x)).collect();
    let b: Vec<u16> = bf.iter().map(|&x| to_f16(x)).collect();
    let ba: Vec<u16> = af.iter().map(|&x| to_bf16(x * 1.0e30)).collect();
    let bb: Vec<u16> = bf.iter().map(|&x| to_bf16(x)).collect();
    // Run at sm_75 (bf16 rounded with integer arithmetic) and at the device's SM.
    for target in [75, sm.min(120)] {
        let p = lower_sm(HALVES, target);
        let out = gpu_run(
            &p,
            "halves",
            n.div_ceil(32) as u32 * 32,
            32,
            &[
                &format!("buf:u16:{}", csv(&a)),
                &format!("buf:u16:{}", csv(&b)),
                &format!("buf:u16:{}", csv(&ba)),
                &format!("buf:u16:{}", csv(&bb)),
                &format!("zero:u16:{}", n * 18),
                &format!("zero:u16:{}", n * 18),
                &format!("zero:i32:{}", n * 6),
                &format!("val:i32:{n}"),
            ],
        );
        let oh: Vec<u16> = values(&out[4]);
        let ob: Vec<u16> = values(&out[5]);
        let oi: Vec<i32> = values(&out[6]);
        let mut bad = Vec::new();
        for i in 0..n {
            let (x, y) = (f16_val(a[i]), f16_val(b[i]));
            let k = f64::from(1.1f32);
            let want_h = [
                to_f16(x + y),
                to_f16(x - y),
                to_f16(x * y),
                to_f16(x / y),
                to_f16(x.mul_add(y, x)),
                to_f16(x.abs().sqrt()),
                to_f16(fminmax(x, y, false)),
                to_f16(fminmax(x, y, true)),
                a[i] ^ 0x8000,
                (a[i] & 0x7fff) | (b[i] & 0x8000),
                to_f16(x.floor()),
                to_f16(x.round_ties_even()),
                to_f16(f64::from((x as f32) * 1.1f32)),
                to_f16(x / 3.0),
                to_f16((i as f64) * 1000.0),
                to_f16(x.exp()),
                to_f16(bf16_val(to_bf16(x))),
                to_f16(x.ceil()),
            ];
            let _ = k;
            for (j, w) in want_h.iter().enumerate() {
                let g = oh[i * 18 + j];
                // exp is within one f16 ulp: the f32 result is rounded a second time.
                let ok = same16(g, *w, f16_val) || (j == 15 && (i32::from(g) - i32::from(*w)).abs() <= 1);
                if !ok {
                    bad.push(format!("sm_{target} f16 op {j} x={x} y={y}: got {g:#06x} ({}), want {w:#06x} ({})", f16_val(g), f16_val(*w)));
                }
            }
            let (u, w2) = (bf16_val(ba[i]), bf16_val(bb[i]));
            let want_b = [
                to_bf16(u + w2),
                to_bf16(u - w2),
                to_bf16(u * w2),
                to_bf16(u / w2),
                to_bf16(u.mul_add(w2, u)),
                to_bf16(u.abs().sqrt()),
                to_bf16(fminmax(u, w2, false)),
                to_bf16(fminmax(u, w2, true)),
                ba[i] ^ 0x8000,
                (ba[i] & 0x7fff) | (bb[i] & 0x8000),
                to_bf16(u.floor()),
                to_bf16(u.round_ties_even()),
                to_bf16(f64::from((u as f32) * 1.1f32)),
                to_bf16(u / 3.0),
                to_bf16((i as f64) * 123456789.0),
                to_bf16(u.exp()),
                to_bf16(x),
                to_bf16(u.ceil()),
            ];
            for (j, w) in want_b.iter().enumerate() {
                let g = ob[i * 18 + j];
                let ok = same16(g, *w, bf16_val) || (j == 15 && (i32::from(g) - i32::from(*w)).abs() <= 1);
                if !ok {
                    bad.push(format!("sm_{target} bf16 op {j} u={u} w={w2}: got {g:#06x} ({}), want {w:#06x} ({})", bf16_val(g), bf16_val(*w)));
                }
            }
            let sat = |v: f64| if v.is_nan() { 0 } else { v.trunc().clamp(i32::MIN as f64, i32::MAX as f64) as i64 };
            let want_i: [i64; 6] = [
                i64::from(x < y),
                sat(x),
                i64::from(u <= w2),
                if u.is_nan() { 0 } else { u.trunc().clamp(0.0, u32::MAX as f64) as i64 },
                i64::from(a[i]),
                i64::from(if x < y { a[i] } else { b[i] }),
            ];
            for (j, w) in want_i.iter().enumerate() {
                let g = oi[i * 6 + j];
                if g as u32 != *w as u32 {
                    bad.push(format!("sm_{target} int op {j} x={x} y={y} u={u} w={w2}: got {g}, want {w}"));
                }
            }
        }
        assert!(bad.is_empty(), "{} wrong:\n{}", bad.len(), bad.join("\n"));
    }
}

// ---- vectors ----------------------------------------------------------------------------

/// One thread. `%in` holds, in 16-byte vectors: integers A B C (0..3), f32 A B C (3..6),
/// f64 A B C (6..9), f16 A B C (9..12), bf16 A B C (12..15), swizzle indices (15), then v64
/// f16x4 and f32x2 data and a v32 f16x2. `%out` gets 32 vector slots, 17 scalar words, and
/// two unaligned vector stores.
const VECS: &str = r#"
fn @dev(%a: v128, %b: v128) -> v128 {
entry:
    %d = v128.sub.i32x4 %a, %b
    ret %d
}

export kernel fn @vecs(%in: ptr(device, i32, read), %out: ptr(device, i32), %flag: i32) {
entry:
    %a = v128.load %in
    %b = v128.load %in, offset=16
    %c = v128.load %in, offset=32
    %fa = v128.load %in, offset=48
    %fb = v128.load %in, offset=64
    %fc = v128.load %in, offset=80
    %da = v128.load %in, offset=96
    %db = v128.load %in, offset=112
    %dc = v128.load %in, offset=128
    %ha = v128.load %in, offset=144
    %hb = v128.load %in, offset=160
    %hc = v128.load %in, offset=176
    %ga = v128.load %in, offset=192
    %gb = v128.load %in, offset=208
    %gc = v128.load %in, offset=224
    %ix = v128.load %in, offset=240
    %h4 = v64.load %in, offset=256, align=8
    %f2 = v64.load %in, offset=264, align=8
    %q = v32.load %in, offset=272
    %r0 = v128.add.i32x4 %a, %b
    v128.store %out, %r0
    %r1 = v128.sub.i16x8 %a, %b
    v128.store %out, %r1, offset=16
    %r2 = v128.mul.i8x16 %a, %b
    v128.store %out, %r2, offset=32
    %r3 = v128.mul.i64x2 %a, %b
    v128.store %out, %r3, offset=48
    %r4 = v128.sub.i64x2 %a, %b
    v128.store %out, %r4, offset=64
    %r5 = v128.add.i8x16 %a, %b
    v128.store %out, %r5, offset=80
    %r6 = v128.add.f32x4 %fa, %fb
    v128.store %out, %r6, offset=96
    %r7 = v128.fma.f32x4 %fa, %fb, %fc
    v128.store %out, %r7, offset=112
    %r8 = v128.fma.f64x2 %da, %db, %dc
    v128.store %out, %r8, offset=128
    %r9 = v128.add.f16x8 %ha, %hb
    v128.store %out, %r9, offset=144
    %r10 = v128.fma.f16x8 %ha, %hb, %hc
    v128.store %out, %r10, offset=160
    %r11 = v128.mul.bf16x8 %ga, %gb
    v128.store %out, %r11, offset=176
    %r12 = v128.fma.bf16x8 %ga, %gb, %gc
    v128.store %out, %r12, offset=192
    %r13 = v128.bitselect %c, %a, %b
    v128.store %out, %r13, offset=208
    %r14 = v128.shuffle %a, %b, [16, 17, 18, 19, 0, 1, 2, 3, 20, 21, 22, 23, 4, 5, 6, 7]
    v128.store %out, %r14, offset=224
    %r15 = v128.shuffle %a, %b, [0, 31, 5, 22, 9, 14, 27, 3, 18, 1, 30, 12, 7, 25, 16, 11]
    v128.store %out, %r15, offset=240
    %r16 = v128.swizzle %a, %ix
    v128.store %out, %r16, offset=256
    %r17 = v128.load %in, offset=4, align=4
    v128.store %out, %r17, offset=272
    %r18 = v128.load %in, offset=1, align=1
    v128.store %out, %r18, offset=288
    %r19 = v128.load %in, offset=2, align=2
    v128.store %out, %r19, offset=304
    %e8 = v128.extract_lane.i8x16 %a, 5
    %r20 = v128.splat.i8x16 %e8
    v128.store %out, %r20, offset=320
    %e16 = v128.extract_lane.i16x8 %b, 3
    %r21 = v128.splat.i16x8 %e16
    v128.store %out, %r21, offset=336
    %e64 = v128.extract_lane.i64x2 %a, 1
    %r22 = v128.splat.i64x2 %e64
    v128.store %out, %r22, offset=352
    %ef = v128.extract_lane.f32x4 %fb, 2
    %r23 = v128.splat.f32x4 %ef
    v128.store %out, %r23, offset=368
    %eb0 = v128.extract_lane.i8x16 %b, 0
    %r24 = v128.replace_lane.i8x16 %a, %eb0, 9
    v128.store %out, %r24, offset=384
    %ea7 = v128.extract_lane.i16x8 %a, 7
    %r25 = v128.replace_lane.i16x8 %b, %ea7, 6
    v128.store %out, %r25, offset=400
    %eb64 = v128.extract_lane.i64x2 %b, 0
    %r26 = v128.replace_lane.i64x2 %a, %eb64, 0
    v128.store %out, %r26, offset=416
    %eh1 = v128.extract_lane.f16x8 %hb, 1
    %r27 = v128.replace_lane.f16x8 %ha, %eh1, 4
    v128.store %out, %r27, offset=432
    %zero = i32.const 0
    %on = i32.cmp.ne %flag, %zero
    %r28 = v128.select %on, %a, %b
    v128.store %out, %r28, offset=448
    %r29 = call @dev(%a, %b) -> v128
    %r29b = v128.add.i32x4 %r29, %c
    v128.store %out, %r29b, offset=464
    %h4s = v64.add.f16x4 %h4, %h4
    v64.store %out, %h4s, offset=480, align=8
    %f2s = v64.add.f32x2 %f2, %f2
    v64.store %out, %f2s, offset=488, align=8
    %q2 = v32.mul.f16x2 %q, %q
    v32.store %out, %q2, offset=496
    %f2i = i64.bitcast %f2
    %f2v = v64.bitcast %f2i
    %f2e = v64.extract_lane.f32x2 %f2v, 1
    f32.store %out, %f2e, offset=500
    %e4 = v64.extract_lane.f16x4 %h4, 3
    %e4i = i16.bitcast %e4
    %e4w = i32.ext.u %e4i
    i32.store %out, %e4w, offset=504
    %s0 = v128.bitmask.i8x16 %a
    i32.store %out, %s0, offset=512
    %s1 = v128.bitmask.i16x8 %a
    i32.store %out, %s1, offset=516
    %s2 = v128.bitmask.i32x4 %a
    i32.store %out, %s2, offset=520
    %s3 = v128.bitmask.i64x2 %a
    i32.store %out, %s3, offset=524
    %s4b = v128.reduce_add.i8x16 %a
    %s4 = i32.ext.u %s4b
    i32.store %out, %s4, offset=528
    %s5b = v128.reduce_min.i8x16.s %a
    %s5 = i32.ext.s %s5b
    i32.store %out, %s5, offset=532
    %s6h = v128.reduce_max.i16x8.u %a
    %s6 = i32.ext.u %s6h
    i32.store %out, %s6, offset=536
    %s7 = v128.reduce_add.i32x4 %a
    i32.store %out, %s7, offset=540
    %s8 = v128.reduce_min.i32x4.s %a
    i32.store %out, %s8, offset=544
    %s9f = v128.reduce_max.f32x4 %fa
    %s9 = i32.bitcast %s9f
    i32.store %out, %s9, offset=548
    %s10h = v128.reduce_add.f16x8 %ha
    %s10i = i16.bitcast %s10h
    %s10 = i32.ext.u %s10i
    i32.store %out, %s10, offset=552
    %s11l = v128.reduce_add.i64x2 %a
    %s11 = i32.trunc %s11l
    i32.store %out, %s11, offset=556
    %s12 = v128.reduce_max.i32x4.u %a
    i32.store %out, %s12, offset=560
    %s13h = v128.reduce_min.bf16x8 %ga
    %s13i = i16.bitcast %s13h
    %s13 = i32.ext.u %s13i
    i32.store %out, %s13, offset=564
    %s14f = v128.reduce_add.f32x4 %fa
    %s14 = i32.bitcast %s14f
    i32.store %out, %s14, offset=568
    %s15d = v128.extract_lane.f64x2 %da, 1
    %s15 = i64.bitcast %s15d
    i64.store %out, %s15, offset=576
    %s16 = v128.reduce_max.i16x8.s %b
    %s16w = i32.ext.s %s16
    i32.store %out, %s16w, offset=584
    v128.store %out, %r0, offset=601, align=1
    v128.store %out, %r1, offset=622, align=2
    ret
}
"#;

fn lanes<const N: usize>(v: &[u8]) -> Vec<[u8; N]> {
    v.chunks(N).map(|c| c.try_into().unwrap()).collect()
}

/// Lane-wise `f(a, b, c)` over `N`-byte lanes of three 16-byte vectors.
fn lanewise<const N: usize>(a: &[u8], b: &[u8], c: &[u8], f: impl Fn([u8; N], [u8; N], [u8; N]) -> [u8; N]) -> Vec<u8> {
    let (la, lb, lc) = (lanes::<N>(a), lanes::<N>(b), lanes::<N>(c));
    (0..16 / N).flat_map(|i| f(la[i], lb[i], lc[i])).collect()
}

fn u16s(b: [u8; 2]) -> u16 {
    u16::from_le_bytes(b)
}

/// The host model of `@vecs`: the expected `%out` bytes.
fn vecs_expected(inp: &[u8], flag: bool) -> Vec<u8> {
    let v = |k: usize| inp[16 * k..16 * k + 16].to_vec();
    let (a, b, c) = (v(0), v(1), v(2));
    let (fa, fb, fc) = (v(3), v(4), v(5));
    let (da, db, dc) = (v(6), v(7), v(8));
    let (ha, hb, hc) = (v(9), v(10), v(11));
    let (ga, gb, gc) = (v(12), v(13), v(14));
    let ix = v(15);
    let mut out = vec![0u8; 640];
    let mut put = |off: usize, bytes: &[u8]| out[off..off + bytes.len()].copy_from_slice(bytes);
    let i32x4 = |x: [u8; 4]| i32::from_le_bytes(x);
    put(0, &lanewise::<4>(&a, &b, &c, |x, y, _| i32x4(x).wrapping_add(i32x4(y)).to_le_bytes()));
    put(16, &lanewise::<2>(&a, &b, &c, |x, y, _| u16s(x).wrapping_sub(u16s(y)).to_le_bytes()));
    put(32, &lanewise::<1>(&a, &b, &c, |x, y, _| [x[0].wrapping_mul(y[0])]));
    put(48, &lanewise::<8>(&a, &b, &c, |x, y, _| u64::from_le_bytes(x).wrapping_mul(u64::from_le_bytes(y)).to_le_bytes()));
    put(64, &lanewise::<8>(&a, &b, &c, |x, y, _| u64::from_le_bytes(x).wrapping_sub(u64::from_le_bytes(y)).to_le_bytes()));
    put(80, &lanewise::<1>(&a, &b, &c, |x, y, _| [x[0].wrapping_add(y[0])]));
    let f = |x: [u8; 4]| f32::from_le_bytes(x);
    put(96, &lanewise::<4>(&fa, &fb, &fc, |x, y, _| (f(x) + f(y)).to_le_bytes()));
    put(112, &lanewise::<4>(&fa, &fb, &fc, |x, y, z| f(x).mul_add(f(y), f(z)).to_le_bytes()));
    let d = |x: [u8; 8]| f64::from_le_bytes(x);
    put(128, &lanewise::<8>(&da, &db, &dc, |x, y, z| d(x).mul_add(d(y), d(z)).to_le_bytes()));
    let h = |x: [u8; 2]| f16_val(u16s(x));
    put(144, &lanewise::<2>(&ha, &hb, &hc, |x, y, _| to_f16(h(x) + h(y)).to_le_bytes()));
    put(160, &lanewise::<2>(&ha, &hb, &hc, |x, y, z| to_f16(h(x).mul_add(h(y), h(z))).to_le_bytes()));
    let g = |x: [u8; 2]| bf16_val(u16s(x));
    put(176, &lanewise::<2>(&ga, &gb, &gc, |x, y, _| to_bf16(g(x) * g(y)).to_le_bytes()));
    put(192, &lanewise::<2>(&ga, &gb, &gc, |x, y, z| to_bf16(g(x).mul_add(g(y), g(z))).to_le_bytes()));
    put(208, &(0..16).map(|i| (a[i] & c[i]) | (b[i] & !c[i])).collect::<Vec<_>>());
    let ab: Vec<u8> = a.iter().chain(&b).copied().collect();
    let shuf = |idx: [usize; 16]| idx.iter().map(|&i| ab[i]).collect::<Vec<_>>();
    put(224, &shuf([16, 17, 18, 19, 0, 1, 2, 3, 20, 21, 22, 23, 4, 5, 6, 7]));
    put(240, &shuf([0, 31, 5, 22, 9, 14, 27, 3, 18, 1, 30, 12, 7, 25, 16, 11]));
    put(256, &ix.iter().map(|&k| if k < 16 { a[usize::from(k)] } else { 0 }).collect::<Vec<_>>());
    put(272, &inp[4..20]);
    put(288, &inp[1..17]);
    put(304, &inp[2..18]);
    put(320, &[a[5]; 16]);
    put(336, &[b[6], b[7]].repeat(8));
    put(352, &a[8..16].repeat(2));
    put(368, &fb[8..12].repeat(4));
    let mut r = a.clone();
    r[9] = b[0];
    put(384, &r);
    let mut r = b.clone();
    r[12..14].copy_from_slice(&a[14..16]);
    put(400, &r);
    let mut r = a.clone();
    r[0..8].copy_from_slice(&b[0..8]);
    put(416, &r);
    let mut r = ha.clone();
    r[8..10].copy_from_slice(&hb[2..4]);
    put(432, &r);
    put(448, if flag { &a } else { &b });
    let sub = lanewise::<4>(&a, &b, &c, |x, y, _| i32x4(x).wrapping_sub(i32x4(y)).to_le_bytes());
    put(464, &lanewise::<4>(&sub, &c, &c, |x, y, _| i32x4(x).wrapping_add(i32x4(y)).to_le_bytes()));
    let h4 = &inp[256..264];
    put(480, &h4.chunks(2).flat_map(|x| to_f16(h([x[0], x[1]]) * 2.0).to_le_bytes()).collect::<Vec<_>>());
    let f2 = &inp[264..272];
    put(488, &f2.chunks(4).flat_map(|x| (f(x.try_into().unwrap()) * 2.0).to_le_bytes()).collect::<Vec<_>>());
    let q = &inp[272..276];
    put(496, &q.chunks(2).flat_map(|x| to_f16(h([x[0], x[1]]).powi(2)).to_le_bytes()).collect::<Vec<_>>());
    put(500, &f2[4..8]);
    put(504, &u32::from(u16s([h4[6], h4[7]])).to_le_bytes());
    let mask = |n: usize| -> u32 { (0..16 / n).map(|k| u32::from(a[k * n + n - 1] >> 7) << k).sum() };
    put(512, &mask(1).to_le_bytes());
    put(516, &mask(2).to_le_bytes());
    put(520, &mask(4).to_le_bytes());
    put(524, &mask(8).to_le_bytes());
    put(528, &u32::from(a.iter().fold(0u8, |s, &x| s.wrapping_add(x))).to_le_bytes());
    put(532, &i32::from(a.iter().map(|&x| x as i8).min().unwrap()).to_le_bytes());
    put(536, &u32::from(lanes::<2>(&a).into_iter().map(u16s).max().unwrap()).to_le_bytes());
    let ai: Vec<i32> = lanes::<4>(&a).into_iter().map(i32x4).collect();
    put(540, &ai.iter().fold(0i32, |s, &x| s.wrapping_add(x)).to_le_bytes());
    put(544, &ai.iter().min().unwrap().to_le_bytes());
    let fl: Vec<f32> = lanes::<4>(&fa).into_iter().map(f).collect();
    put(548, &fl.iter().copied().fold(fl[0], f32::max).to_bits().to_le_bytes());
    let hl: Vec<u16> = lanes::<2>(&ha).into_iter().map(u16s).collect();
    let hs = hl[1..].iter().fold(hl[0], |s, &x| to_f16(f16_val(s) + f16_val(x)));
    put(552, &u32::from(hs).to_le_bytes());
    let al: Vec<u64> = lanes::<8>(&a).into_iter().map(u64::from_le_bytes).collect();
    put(556, &(al[0].wrapping_add(al[1]) as u32).to_le_bytes());
    put(560, &ai.iter().map(|&x| x as u32).max().unwrap().to_le_bytes());
    let gl: Vec<u16> = lanes::<2>(&ga).into_iter().map(u16s).collect();
    let gm = gl[1..].iter().fold(gl[0], |s, &x| to_bf16(fminmax(bf16_val(s), bf16_val(x), false)));
    put(564, &u32::from(gm).to_le_bytes());
    put(568, &fl[1..].iter().fold(fl[0], |s, &x| s + x).to_bits().to_le_bytes());
    put(576, &da[8..16]);
    put(584, &i32::from(lanes::<2>(&b).into_iter().map(|x| u16s(x) as i16).max().unwrap()).to_le_bytes());
    let (r0, r1) = (out[0..16].to_vec(), out[16..32].to_vec());
    out[601..617].copy_from_slice(&r0);
    out[622..638].copy_from_slice(&r1);
    out
}

/// The inputs of `@vecs`, as bytes.
fn vecs_input() -> Vec<u8> {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut inp = Vec::new();
    for _ in 0..6 {
        inp.extend_from_slice(&rnd().to_le_bytes());
    }
    for k in 0..12 {
        inp.extend_from_slice(&((k as f32 - 5.5) * 1.75 + 0.1).to_le_bytes());
    }
    for k in 0..6 {
        inp.extend_from_slice(&((k as f64 - 2.5) * 1.0e10 / 3.0).to_le_bytes());
    }
    for k in 0..24 {
        inp.extend_from_slice(&to_f16((k as f64 - 11.0) * 0.37 + 0.01).to_le_bytes());
    }
    for k in 0..24 {
        inp.extend_from_slice(&to_bf16((k as f64 - 13.0) * 3.3e5 + 7.0).to_le_bytes());
    }
    // Swizzle indices: some out of range.
    inp.extend_from_slice(&[3, 15, 16, 200, 0, 8, 9, 7, 12, 255, 1, 2, 14, 13, 4, 5]);
    for k in 0..4 {
        inp.extend_from_slice(&to_f16(k as f64 * 1.5 - 2.0).to_le_bytes());
    }
    inp.extend_from_slice(&1.25f32.to_le_bytes());
    inp.extend_from_slice(&(-3.5f32).to_le_bytes());
    inp.extend_from_slice(&to_f16(0.75).to_le_bytes());
    inp.extend_from_slice(&to_f16(-12.0).to_le_bytes());
    inp.resize(288, 0);
    inp
}

#[test]
fn vectors_lower_for_every_sm() {
    for sm in [70, 75, 80, 90] {
        let p = lower_sm(VECS, sm);
        assert_has(
            &p.text,
            &["ld.global.v4.b32", "st.global.v4.b32", "add.rn.f16x2", "fma.rn.f16x2", "prmt.b32", "lop3.b32", ".param .align 16 .b8 dev_param_0[16]", "st.param.v4.b32"],
        );
    }
    // A vector kernel parameter is a 16-byte aligned array, as CUDA passes float4.
    let p = lower(
        r#"
export kernel fn @k(%v: v128, %out: ptr(device, v128)) {
entry:
    v128.store %out, %v
    ret
}
"#,
    );
    assert_has(&p.text, &[".param .align 16 .b8 k_param_0[16]", "ld.param.v4.b32"]);
}

#[test]
fn gpu_vectors() {
    let Some(sm) = device_sm() else { return };
    let inp = vecs_input();
    let words: Vec<u32> = inp.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    for target in [75, sm.min(120)] {
        let p = lower_sm(VECS, target);
        for flag in [0, 1] {
            let out = gpu_run(&p, "vecs", 1, 1, &[&format!("buf:u32:{}", csv(&words)), "zero:u32:160", &format!("val:i32:{flag}")]);
            let got: Vec<u8> = values::<u32>(&out[1]).iter().flat_map(|w| w.to_le_bytes()).collect();
            let want = vecs_expected(&inp, flag == 1);
            let mut bad = Vec::new();
            for slot in 0..40 {
                let (g, w) = (&got[16 * slot..16 * slot + 16], &want[16 * slot..16 * slot + 16]);
                if g != w {
                    bad.push(format!("sm_{target} flag {flag} bytes {}..{}: got {g:02x?}\n                         want {w:02x?}", 16 * slot, 16 * slot + 16));
                }
            }
            assert!(bad.is_empty(), "{} wrong:\n{}", bad.len(), bad.join("\n"));
        }
    }
}

// ---- warp operations on 16-bit floats ---------------------------------------------------

const WARP_HALVES: &str = r#"
export kernel fn @warph(%out: ptr(device, i16)) {
entry:
    %tid = gpu.thread_id.x
    %lid = gpu.lane_id
    %lf = f32.from_int.u %lid
    %half = f32.const 0.5
    %q = f32.const 0.25
    %t = f32.mul %lf, %half
    %u = f32.add %t, %q
    %x = f16.demote %u
    %big = f32.const 1000.0
    %ub = f32.mul %u, %big
    %y = bf16.demote %ub
    %one = i32.const 1
    %three = i32.const 3
    %r0 = f16.gpu.shuffle.xor %x, %one
    %r1 = f16.gpu.broadcast %x, %three
    %r2 = f16.gpu.reduce.add %x
    %r3 = f16.gpu.reduce.max %x
    %r4 = f16.gpu.scan.incl.add %x
    %r5 = bf16.gpu.reduce.add %y
    %r6 = bf16.gpu.shuffle.xor %y, %one
    %r7 = bf16.gpu.reduce.min %y
    %c16 = i32.const 16
    %slot = i32.mul %tid, %c16
    %slot64 = i64.ext.u %slot
    %p = ptr.add %out, %slot64
    %i0 = i16.bitcast %r0
    i16.store %p, %i0
    %i1 = i16.bitcast %r1
    i16.store %p, %i1, offset=2
    %i2 = i16.bitcast %r2
    i16.store %p, %i2, offset=4
    %i3 = i16.bitcast %r3
    i16.store %p, %i3, offset=6
    %i4 = i16.bitcast %r4
    i16.store %p, %i4, offset=8
    %i5 = i16.bitcast %r5
    i16.store %p, %i5, offset=10
    %i6 = i16.bitcast %r6
    i16.store %p, %i6, offset=12
    %i7 = i16.bitcast %r7
    i16.store %p, %i7, offset=14
    ret
}
"#;

#[test]
fn gpu_warp_halves() {
    for sm in [75, 80] {
        lower_sm(WARP_HALVES, sm);
    }
    let Some(sm) = device_sm() else { return };
    let p = lower_sm(WARP_HALVES, sm.min(120));
    // A full warp, then 20 active lanes.
    for n in [32usize, 20] {
        let out = gpu_run(&p, "warph", n as u32, n as u32, &[&format!("zero:u16:{}", n * 8)]);
        let got: Vec<u16> = values(&out[0]);
        let xs: Vec<f64> = (0..n).map(|l| l as f64 * 0.5 + 0.25).collect();
        let ys: Vec<f64> = xs.iter().map(|&u| bf16_val(to_bf16(f64::from(u as f32 * 1000.0)))).collect();
        // Reductions and scans add in f32 and round once.
        let sum32 = |v: &[f64]| v.iter().fold(0f32, |s, &x| s + x as f32) as f64;
        let mut bad = Vec::new();
        for l in 0..n {
            let want = [
                to_f16(xs[l ^ 1]),
                to_f16(xs[3]),
                to_f16(sum32(&xs)),
                to_f16(xs[n - 1]),
                to_f16(sum32(&xs[..=l])),
                to_bf16(sum32(&ys)),
                to_bf16(ys[l ^ 1]),
                to_bf16(ys[0]),
            ];
            for (j, w) in want.iter().enumerate() {
                let g = got[l * 8 + j];
                if g != *w {
                    bad.push(format!("{n} lanes, lane {l}, op {j}: got {g:#06x}, want {w:#06x}"));
                }
            }
        }
        assert!(bad.is_empty(), "{} wrong:\n{}", bad.len(), bad.join("\n"));
    }
}

// ---- inline PTX, jump tables, small atomics, function tables ----------------------------

const EXTRAS: &str = r#"
global_asm ".func (.param .b32 r) obs_triple(.param .b32 x)\n{\n\t.reg .b32 %t<2>;\n\tld.param.b32 %t0, [x];\n\tmul.lo.s32 %t1, %t0, 3;\n\tst.param.b32 [r], %t1;\n\tret;\n}"

global @msg: [8 x i8] = "abcdefg\0", align=8
const @ops: [16 x i8], align=8, reloc(0, @add1), reloc(8, @dbl)
const @pmsg: [8 x i8], align=8, reloc(0, @msg, 2)

fn @add1(%x: i32) -> i32 {
entry:
    %one = i32.const 1
    %r = i32.add %x, %one
    ret %r
}

fn @dbl(%x: i32) -> i32 {
entry:
    %r = i32.add %x, %x
    ret %r
}

export kernel fn @extras(%out: ptr(device, i32), %bytes: ptr(device, i8), %halves: ptr(device, i16), %n: i32) {
entry:
    %tid = gpu.thread_id.x
    %c64 = i32.const 64
    %slot = i32.mul %tid, %c64
    %slot64 = i64.ext.u %slot
    %o = ptr.add %out, %slot64
    ; inline PTX: one output, an inout with a const, a predicate, a call into global_asm
    %k = i32.const 77777
    %hi = asm "mul.hi.u32 {0}, {1}, {2};", out(reg): i32, in(reg) %tid, in(reg) %k
    i32.store %o, %hi
    %acc = asm "add.s32 {0}, {0}, {1};", inout(reg) %tid: i32, const 1000
    i32.store %o, %acc, offset=4
    %big = asm "setp.gt.u32 {0}, {1}, 10;", out(reg): i1, in(reg) %tid
    %bigw = i32.ext.u %big
    i32.store %o, %bigw, offset=8
    %tr = asm "{{ .param .b32 p; .param .b32 r; st.param.b32 [p], {1}; call (r), obs_triple, (p); ld.param.b32 {0}, [r]; }}", out(reg): i32, in(reg) %tid
    i32.store %o, %tr, offset=12
    ; clmul at three widths
    %ca = i32.const -2147483637
    %cl = i32.clmul %ca, %tid
    i32.store %o, %cl, offset=16
    %ta = i64.ext.u %tid
    %cb = i64.const 81985529216486895
    %cl64 = i64.clmul %cb, %ta
    %cl64lo = i32.trunc %cl64
    i32.store %o, %cl64lo, offset=20
    %sh = i64.const 32
    %cl64hi64 = i64.shr.u %cl64, %sh
    %cl64hi = i32.trunc %cl64hi64
    i32.store %o, %cl64hi, offset=24
    %t8 = i8.trunc %tid
    %c8 = i8.const -107
    %cl8 = i8.clmul %t8, %c8
    %cl8w = i32.ext.u %cl8
    i32.store %o, %cl8w, offset=28
    ; a dense br_table: brx.idx
    %seven = i32.const 7
    %sel = i32.and %tid, %seven
    br_table %sel, default=d, [0: c0, 1: c1, 2: c2, 3: c3, 4: c4, 5: c5]
c0:
    %v0 = i32.const 100
    br join(%v0)
c1:
    %v1 = i32.const 101
    br join(%v1)
c2:
    %v2 = i32.const 102
    br join(%v2)
c3:
    %v3 = i32.const 103
    br join(%v3)
c4:
    %v4 = i32.const 104
    br join(%v4)
c5:
    %v5 = i32.const 105
    br join(%v5)
d:
    %vd = i32.const -1
    br join(%vd)
join(%jv: i32):
    i32.store %o, %jv, offset=32
    cpu.spin_hint
    ; function pointers from a table in data
    %one = i32.const 1
    %which = i32.and %tid, %one
    %eight = i32.const 8
    %toff = i32.mul %which, %eight
    %toff64 = i64.ext.u %toff
    %tab = ptr.sym @ops
    %slotp = ptr.add %tab, %toff64
    %fp = ptr.load %slotp
    %fr = call.indirect %fp(%tid) -> i32
    i32.store %o, %fr, offset=36
    ; a pointer to data, from data
    %pm = ptr.sym @pmsg
    %mp = ptr.load %pm
    %ch = i8.load %mp
    %chw = i32.ext.u %ch
    i32.store %o, %chw, offset=40
    ; stack.alloc_dyn keeps its alignment
    %sz = i64.const 40
    %dyn = stack.alloc_dyn %sz, align=64
    %dynw = ptr.to_int %dyn
    %m63 = i64.const 63
    %mis = i64.and %dynw, %m63
    %misw = i32.trunc %mis
    i32.store %o, %misw, offset=44
    ; i8 / i16 atomics: four bytes and two halves shared by every thread
    %three = i32.const 3
    %b = i32.and %tid, %three
    %b64 = i64.ext.u %b
    %bp = ptr.add %bytes, %b64
    %t8b = i8.trunc %tid
    %old8 = i8.atomic.rmw.add.relaxed %bp, %t8b
    %bp4 = ptr.add %bytes, 4
    %mx8 = i8.atomic.rmw.max_s.relaxed %bp4, %t8b
    %bp5 = ptr.add %bytes, 5
    %or8 = i8.atomic.rmw.or.relaxed %bp5, %t8b
    %bp6 = ptr.add %bytes, 6
    %xc8 = i8.atomic.rmw.xchg.relaxed %bp6, %t8b
    %bp7 = ptr.add %bytes, 7
    %z8 = i8.const 0
    %prev8, %ok8 = i8.atomic.cas.relaxed %bp7, %z8, %t8b
    %okw = i32.ext.u %ok8
    i32.store %o, %okw, offset=48
    %w2 = i32.and %tid, %one
    %two = i32.const 2
    %h2 = i32.mul %w2, %two
    %h64 = i64.ext.u %h2
    %hp = ptr.add %halves, %h64
    %t16 = i16.trunc %tid
    %k16 = i16.const 300
    %t16k = i16.mul %t16, %k16
    %sub16 = i16.atomic.rmw.sub.acqrel %hp, %t16k
    %hp4 = ptr.add %halves, 4
    %mn16 = i16.atomic.rmw.min_u.seqcst %hp4, %t16k
    %hp6 = ptr.add %halves, 6
    %and16 = i16.atomic.rmw.and.relaxed %hp6, %t16k
    %ld16 = i16.atomic.load.acquire %hp6
    %ld16w = i32.ext.u %ld16
    i32.store %o, %ld16w, offset=52
    ret
}
"#;

#[test]
fn extras_lower() {
    for sm in [70, 75, 80, 90] {
        let p = lower_sm(EXTRAS, sm);
        assert_has(
            &p.text,
            &["mul.hi.u32", ".branchtargets", "brx.idx", "nanosleep.u32", "obs_triple", "generic(", "atom.relaxed.gpu.global.cas.b32", ".u64 ops[2] = {add1, dbl}"],
        );
    }
}

#[test]
fn gpu_extras() {
    let Some(sm) = device_sm() else { return };
    let p = lower_sm(EXTRAS, sm.min(120));
    let n = 64u32;
    // Byte 6 and the halves start non-zero: xchg and min/and have something to work on.
    let out = gpu_run(
        &p,
        "extras",
        n,
        32,
        &[&format!("zero:i32:{}", n * 16), "buf:u8:0,0,0,0,0,0,9,0", "buf:u16:60000,1000,65535,65535", &format!("val:i32:{n}")],
    );
    let o: Vec<i64> = values(&out[0]);
    let clmul = |a: u64, b: u64, w: u32| -> u64 {
        let mut r = 0u64;
        for i in 0..w {
            if (b >> i) & 1 != 0 {
                r ^= a << i;
            }
        }
        if w == 64 { r } else { r & ((1u64 << w) - 1) }
    };
    let mut bad = Vec::new();
    for t in 0..u64::from(n) {
        let row = &o[(t * 16) as usize..(t * 16 + 16) as usize];
        let want: [i64; 14] = [
            ((t * 77777) >> 32) as i64,
            (t + 1000) as i64,
            i64::from(t > 10),
            (t * 3) as i64,
            clmul(0x8000_000b, t, 32) as u32 as i32 as i64,
            clmul(0x0123_4567_89ab_cdef, t, 64) as u32 as i32 as i64,
            (clmul(0x0123_4567_89ab_cdef, t, 64) >> 32) as u32 as i32 as i64,
            clmul(t & 0xff, 0x95, 8) as i64,
            if t % 8 < 6 { 100 + (t % 8) as i64 } else { -1 },
            if t % 2 == 0 { t as i64 + 1 } else { 2 * t as i64 },
            i64::from(b'c'),
            0,
            -999, // checked below: exactly one thread's cas succeeds
            -999,
        ];
        for (j, w) in want.iter().enumerate().take(12) {
            if row[j] as i32 as i64 != *w {
                bad.push(format!("thread {t} result {j}: got {}, want {w}", row[j]));
            }
        }
    }
    let oks: i64 = (0..n as usize).map(|t| o[t * 16 + 12]).sum();
    if oks != 1 {
        bad.push(format!("i8 cas: {oks} threads succeeded, want 1"));
    }
    let bytes: Vec<u8> = values(&out[1]);
    let sums: Vec<u8> = (0..4).map(|k| (0..n).filter(|t| t % 4 == k).fold(0u8, |s, t| s.wrapping_add(t as u8))).collect();
    if bytes[..4] != sums[..] {
        bad.push(format!("i8 add: got {:?}, want {sums:?}", &bytes[..4]));
    }
    if bytes[4] != (n - 1) as u8 {
        bad.push(format!("i8 max_s: got {}, want {}", bytes[4], n - 1));
    }
    let ors = (0..n).fold(0u8, |s, t| s | t as u8);
    if bytes[5] != ors {
        bad.push(format!("i8 or: got {}, want {ors}", bytes[5]));
    }
    if bytes[6] >= n as u8 {
        bad.push(format!("i8 xchg: got {}, want some thread's index", bytes[6]));
    }
    if bytes[7] == 0 || bytes[7] >= n as u8 {
        bad.push(format!("i8 cas: byte 7 is {}, want the winning thread's index", bytes[7]));
    }
    let halves: Vec<u16> = values(&out[2]);
    let sub = |start: u16, k: u32| (0..n).filter(|t| t % 2 == k).fold(start, |s, t| s.wrapping_sub((t * 300) as u16));
    let mn = (0..n).map(|t| (t * 300) as u16).min().unwrap().min(65535);
    let and = (0..n).fold(65535u16, |s, t| s & (t * 300) as u16);
    let want_h = [sub(60000, 0), sub(1000, 1), mn, and];
    if halves != want_h {
        bad.push(format!("i16 atomics: got {halves:?}, want {want_h:?}"));
    }
    assert!(bad.is_empty(), "{} wrong:\n{}", bad.len(), bad.join("\n"));
}

const BULK: &str = r#"
export kernel fn @bulk(%src: ptr(device, i8), %out: ptr(device, i8), %mv: ptr(device, i8), %n: i32) {
entry:
    %len = i64.ext.u %n
    mem.copy %out, %src, %len
    %o1 = ptr.add %out, 65
    %s3 = ptr.add %src, 3
    mem.copy %o1, %s3, %len
    %o2 = ptr.add %out, 128
    %b = i8.const -85
    mem.fill %o2, %b, %len
    %o3 = ptr.add %out, 197
    mem.fill %o3, %b, %len
    %m8 = ptr.add %mv, 8
    mem.move %m8, %mv, %len
    %m64 = ptr.add %mv, 64
    %m72 = ptr.add %mv, 72
    mem.move %m64, %m72, %len
    ret
}
"#;

#[test]
fn gpu_bulk_memory() {
    let p = lower_sm(BULK, 75);
    assert_has(&p.text, &["ld.global.u64", "st.global.u64", "st.global.u8"]);
    let Some(sm) = device_sm() else { return };
    let p = lower_sm(BULK, sm.min(120));
    let src: Vec<u8> = (0..64u32).map(|i| (i * 7 + 1) as u8).collect();
    let mv: Vec<u8> = (0..128u32).map(|i| (i * 13 + 5) as u8).collect();
    let n = 45usize;
    let out = gpu_run(&p, "bulk", 1, 1, &[&format!("buf:u8:{}", csv(&src)), "zero:u8:256", &format!("buf:u8:{}", csv(&mv)), &format!("val:i32:{n}")]);
    let mut want = vec![0u8; 256];
    want[..n].copy_from_slice(&src[..n]);
    want[65..65 + n].copy_from_slice(&src[3..3 + n]);
    want[128..128 + n].fill(0xAB);
    want[197..197 + n].fill(0xAB);
    let mut wmv = mv.clone();
    wmv.copy_within(0..n, 8);
    wmv.copy_within(72..72 + n, 64);
    let got: Vec<u8> = values(&out[1]);
    assert_eq!(got, want, "mem.copy / mem.fill");
    let got: Vec<u8> = values(&out[2]);
    assert_eq!(got, wmv, "mem.move");
}
