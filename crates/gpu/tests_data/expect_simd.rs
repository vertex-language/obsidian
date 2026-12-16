// Expected results for the shared test kernels on 16-bit floats and vectors (`halves.obs`,
// `warp_halves.obs`, `vecs.obs`), from host arithmetic rounded exactly. `include!`d like
// `expect.rs`.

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

// ---- halves.obs ---------------------------------------------------------------------------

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

/// The bits of `halves.obs`'s inputs: `%a`, `%b`, `%ba`, `%bb`.
fn half_bits() -> [Vec<u16>; 4] {
    let (a, b) = half_inputs();
    [
        a.iter().map(|&x| to_f16(x)).collect(),
        b.iter().map(|&x| to_f16(x)).collect(),
        a.iter().map(|&x| to_bf16(x * 1.0e30)).collect(),
        b.iter().map(|&x| to_bf16(x)).collect(),
    ]
}

/// Checks `halves.obs`'s outputs for the inputs `%a`, `%b`, `%ba`, `%bb`.
fn check_halves([a, b, ba, bb]: [&[u16]; 4], oh: &[u16], ob: &[u16], oi: &[i32]) -> Vec<String> {
    let n = a.len();
    let mut bad = Vec::new();
    for i in 0..n {
        let (x, y) = (f16_val(a[i]), f16_val(b[i]));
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
        for (j, w) in want_h.iter().enumerate() {
            let g = oh[i * 18 + j];
            // exp is within one f16 ulp: the f32 result is rounded a second time.
            let ok = same16(g, *w, f16_val) || (j == 15 && (i32::from(g) - i32::from(*w)).abs() <= 1);
            if !ok {
                bad.push(format!("f16 op {j} x={x} y={y}: got {g:#06x} ({}), want {w:#06x} ({})", f16_val(g), f16_val(*w)));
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
                bad.push(format!("bf16 op {j} u={u} w={w2}: got {g:#06x} ({}), want {w:#06x} ({})", bf16_val(g), bf16_val(*w)));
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
                bad.push(format!("int op {j} x={x} y={y} u={u} w={w2}: got {g}, want {w}"));
            }
        }
    }
    bad
}

// ---- vecs.obs -----------------------------------------------------------------------------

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

/// Where `vecs.obs`'s output differs from the expected one.
fn diff_slots(got: &[u8], want: &[u8]) -> Vec<String> {
    let mut bad = Vec::new();
    for slot in 0..40 {
        let (g, w) = (&got[16 * slot..16 * slot + 16], &want[16 * slot..16 * slot + 16]);
        if g != w {
            bad.push(format!("bytes {}..{}: got {g:02x?}\n                         want {w:02x?}", 16 * slot, 16 * slot + 16));
        }
    }
    bad
}

// ---- warp_halves.obs ----------------------------------------------------------------------

/// Checks `warp_halves.obs`'s output for one group of `n` threads (at most 32).
fn check_warp_halves(got: &[u16], n: usize) -> Vec<String> {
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
    bad
}
