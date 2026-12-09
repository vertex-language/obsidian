// Expected results for the shared GPU test kernels in this folder (`ints.obs`, `math.obs`,
// `warp.obs`). Each backend's tests `include!` this file and run the kernels on their own
// GPU; the checks return the wrong results as messages.
//
// Needs `alloc::{format, string::String, vec, vec::Vec}` in scope.

/// `(a, b)` inputs for `ints.obs`, one thread each: no `b == 0` (also in its low byte) and
/// no `MIN / -1`.
const INT_PAIRS: [(i32, i32); 20] = [
    (0, 1),
    (1, 31),
    (-1, 1),
    (i32::MIN, 1),
    (i32::MAX, 1),
    (0x1234_5678, 4),
    (-123_456, 7),
    (100, -3),
    (255, 2),
    (-128, -1),
    (7, 33),
    (0x0F0F_0F0F, 0x7000_0005),
    (65535, 300),
    (-1, -1),
    (1_000_000, 3000),
    (0x80, 8),
    (i32::MAX, i32::MAX),
    (i32::MIN, i32::MIN + 1),
    (-7, 2),
    (0x00F0_0000, -64),
];

/// The 32 results `ints.obs` writes for one pair.
fn ints_expected(a: i32, b: i32) -> [i32; 32] {
    let (ua, ub) = (a as u32, b as u32);
    let n = ub & 31;
    let (a8, b8) = (a as i8, b as i8);
    let a16 = a as u16;
    let ab = (ua as u64) | ((ub as u64) << 32);
    let fa = a as f32;
    [
        ua.leading_zeros() as i32,
        ua.trailing_zeros() as i32,
        ua.count_ones() as i32,
        ua.swap_bytes() as i32,
        ua.reverse_bits() as i32,
        ua.rotate_left(n) as i32,
        ua.rotate_right(n) as i32,
        (ua & !ub) as i32,
        a >> n,
        (ua << n) as i32,
        a.saturating_add(b),
        ua.saturating_sub(ub) as i32,
        ((ua as u64 * ub as u64) >> 32) as i32,
        a.checked_add(b).is_none() as i32,
        a.wrapping_div(b),
        (ua % ub) as i32,
        a8.saturating_add(b8) as i32,
        a8.wrapping_div(b8) as i32,
        a16.leading_zeros() as i32,
        (a8 >> ((b8 as u8) & 7)) as i32,
        (a8 < b8) as i32,
        (((a as i64) * (b as i64)) as u64 >> 32) as i32,
        ab.rotate_left(13) as u32 as i32,
        a16.swap_bytes() as i32,
        (fa * 1000.0) as i32,
        (fa as u8) as i32,
        a.min(b),
        ua.max(ub) as i32,
        ab.trailing_zeros() as i32,
        ab.count_ones() as i32,
        !(ua ^ ub) as i32,
        (ua < ub) as i32,
    ]
}

/// Checks `ints.obs`'s output (32 per pair, in `INT_PAIRS` order).
fn check_ints(got: &[i32]) -> Vec<String> {
    let mut bad = Vec::new();
    for (t, &(a, b)) in INT_PAIRS.iter().enumerate() {
        let want = ints_expected(a, b);
        for j in 0..32 {
            if got[t * 32 + j] != want[j] {
                bad.push(format!("({a}, {b}) result {j}: got {} want {}", got[t * 32 + j], want[j]));
            }
        }
    }
    bad
}

/// Inputs for `math.obs`: special values, then 200 spread over the whole `f32` range.
fn math_inputs() -> Vec<f32> {
    let mut xs: Vec<f32> = vec![
        0.0, -0.0, 0.5, -1.5, 1.0, 2.0, 3.14159, 10.0, 100.0, -50.0, 1e-3, 1e5, 1e10, 3e38, -3e38, 88.0, 88.7, -87.0,
        -100.0, 1e-40, 0.7853982, 1.5707964, 2.3561945, 1e-20, 123.456, 1e8, 4.0e9, 16777216.0, -0.1, 7.0,
    ];
    xs.extend([f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::MIN_POSITIVE, f32::MAX]);
    let mut seed = 0x1234_5678u32;
    for _ in 0..200 {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let e = (seed >> 24) as i32 - 128;
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let m = 1.0 + (seed >> 8) as f32 / 16_777_216.0;
        let s = if seed & 1 == 0 { 1.0 } else { -1.0 };
        xs.push(s * m * f32::from_bits(((e.clamp(-126, 127) + 127) as u32) << 23));
    }
    xs
}

/// Distance in units in the last place; NaN equals NaN.
fn ulps(a: f32, b: f32) -> u64 {
    if (a.is_nan() && b.is_nan()) || a == b {
        return 0;
    }
    if a.is_nan() || b.is_nan() {
        return u64::MAX;
    }
    let key = |x: f32| {
        let i = x.to_bits() as i32;
        if i < 0 { i64::from(i32::MIN) - i64::from(i) } else { i64::from(i) }
    };
    (key(a) - key(b)).unsigned_abs()
}

const MATH_NAMES: [&str; 9] = ["exp", "exp2", "log", "log2", "sin", "cos", "tan", "pow", "rsqrt"];

/// `f64` libm rounded to `f32`, in `math.obs`'s order.
fn math_reference(x: f32) -> [f32; 9] {
    let d = f64::from(x);
    [
        d.exp() as f32,
        d.exp2() as f32,
        d.ln() as f32,
        d.log2() as f32,
        d.sin() as f32,
        d.cos() as f32,
        d.tan() as f32,
        d.powf(2.5) as f32,
        (1.0 / d.sqrt()) as f32,
    ]
}

/// Tolerances for `check_math`.
struct MathTolerance {
    /// Allowed ulps per precise op, in `MATH_NAMES` order.
    precise: [u64; 9],
    /// The GPU flushes `f32` subnormals to zero (inputs and results).
    ftz: bool,
    /// Largest |x| for which `sin`, `cos` and `tan` are checked (precise forms).
    trig_range: f32,
}

/// Checks `math.obs`'s output (16 per input: nine precise, then exp, log, sin, cos, pow,
/// rsqrt and exp2 fast).
fn check_math(xs: &[f32], got: &[f32], tol: &MathTolerance) -> Vec<String> {
    let flush = |v: f32| if tol.ftz && v != 0.0 && v.abs() < f32::MIN_POSITIVE { 0.0f32.copysign(v) } else { v };
    let mut bad = Vec::new();
    for (t, &x0) in xs.iter().enumerate() {
        let x = flush(x0);
        let want = math_reference(x);
        for j in 0..9 {
            if (4..=6).contains(&j) && x.abs() > tol.trig_range {
                continue;
            }
            let g = got[t * 16 + j];
            let w = flush(want[j]);
            // A flushing GPU may give 0 for a subnormal result, of either sign.
            // A flushing GPU may still pass a subnormal through (sin x = x), or give 0 for
            // a subnormal result: accept the reference for the flushed or unflushed input.
            let raw = math_reference(x0)[j];
            let ok = ulps(g, w) <= tol.precise[j]
                || (tol.ftz && (ulps(g, raw) <= tol.precise[j] || ulps(g, flush(raw)) <= tol.precise[j]))
                || (tol.ftz && g == 0.0 && (want[j].abs() < f32::MIN_POSITIVE || raw.abs() < f32::MIN_POSITIVE));
            if !ok {
                bad.push(format!("{}({x0:e}) = {g:e}, want {w:e} ({} ulp)", MATH_NAMES[j], ulps(g, w)));
            }
        }
        // Fast forms: loose, on their usual domains.
        if x.is_finite() && x.abs() <= 80.0 && x.abs() >= 1e-3 {
            let d = f64::from(x);
            let mut fast = vec![(d.exp(), got[t * 16 + 9], "exp.fast"), (d.exp2(), got[t * 16 + 15], "exp2.fast")];
            if x.abs() <= 10.0 {
                fast.push((d.sin(), got[t * 16 + 11], "sin.fast"));
                fast.push((d.cos(), got[t * 16 + 12], "cos.fast"));
            }
            if x > 0.0 {
                fast.push((d.ln(), got[t * 16 + 10], "log.fast"));
                fast.push((d.powf(2.5), got[t * 16 + 13], "pow.fast"));
                fast.push((1.0 / d.sqrt(), got[t * 16 + 14], "rsqrt.fast"));
            }
            for (w, g, name) in fast {
                let err = (f64::from(g) - w).abs();
                if !(err <= 1e-5 * w.abs() + 2e-6) && !(w.is_infinite() && g.is_infinite()) && !(w.abs() > 3.4e38) {
                    bad.push(format!("{name}({x0:e}) = {g:e}, want {w:e}"));
                }
            }
        }
    }
    bad
}

/// Checks `warp.obs`'s output for `g` threads in one group (one partial or full subgroup):
/// 8 ints and 2 floats per thread.
fn check_warp(ints: &[i32], floats: &[f32], g: usize) -> Vec<String> {
    let mut bad = Vec::new();
    let n = g as i32;
    let odd_mask = (0..g).filter(|k| k % 2 == 1).fold(0u32, |m, k| m | (1 << k)) as i32;
    for t in 0..g {
        let l = t as i32;
        let want = [(l + 1) * (l + 2) / 2, l * (l + 1) / 2, 100 - (n - 1), n - 1, n * (n - 1) / 2, odd_mask, 1000, (t == 0) as i32];
        let names = ["scan.incl", "scan.excl", "reduce.min_s", "reduce.max_u", "reduce.add", "ballot", "broadcast_first", "is_first"];
        for j in 0..8 {
            if ints[t * 8 + j] != want[j] {
                bad.push(format!("group {g}, lane {t}: {} = {}, want {}", names[j], ints[t * 8 + j], want[j]));
            }
        }
        let fw = [(n * (n - 1) / 2) as f32, (l * (l + 1) / 2) as f32];
        for (j, name) in ["f32 reduce.add", "f32 scan.incl"].iter().enumerate() {
            if floats[t * 2 + j] != fw[j] {
                bad.push(format!("group {g}, lane {t}: {name} = {}, want {}", floats[t * 2 + j], fw[j]));
            }
        }
    }
    bad
}
