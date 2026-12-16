// Expected results for `math64.obs`, like `expect.rs`, which it needs `include!`d beside it.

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

/// Checks `math64.obs`'s output (nine per input, in `MATH_NAMES` order): the wrong results, and
/// the largest error of each function in ulps. `tan` is the error allowed for it: 1 where the
/// host's own is within 1 ulp (glibc), 2 where it is not (macOS).
fn check_math64(inputs: &[(f64, f64)], o: &[f64], tan: u64) -> (Vec<String>, [u64; 9]) {
    let tol = [1, 1, 1, 1, 1, 1, tan, 2, 1];
    let mut bad = Vec::new();
    let mut worst = [0u64; 9];
    for (i, &(x, y)) in inputs.iter().enumerate() {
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
                bad.push(format!("{}({arg}): got {got:e}, want {:e} ({} ulp)", MATH_NAMES[k], want[k], if u == u64::MAX { "∞".into() } else { u.to_string() }));
            }
        }
    }
    (bad, worst)
}
