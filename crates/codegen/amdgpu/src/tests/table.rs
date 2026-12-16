//! Every scalar operation at every width, from tables of `(what it is in the IR, what the host
//! makes of it)`. Each table runs with its operands varying between threads (VALU code), the
//! same in all of them (SALU code where there is any), and constant (inline and literal
//! operands, strength reduction, folding).

use alloc::boxed::Box;
use alloc::vec;

use super::sim::Arg;
use super::suite::{line, try_run, In};
use super::*;

pub(super) type Want = Box<dyn Fn(u128, u128, u128) -> Vec<u128>>;

/// One operation: `text` with `$a`, `$b`, `$c` for its operands and `$0`, `$1` for its results.
pub(super) struct Case {
    pub text: String,
    pub outs: Vec<&'static str>,
    pub want: Want,
}

pub(super) fn case(text: impl Into<String>, outs: &[&'static str], want: impl Fn(u128, u128, u128) -> Vec<u128> + 'static) -> Case {
    Case { text: text.into(), outs: outs.to_vec(), want: Box::new(want) }
}

pub(super) fn width(t: &str) -> u32 {
    match t {
        "bf16" => 16,
        _ => t[1..].parse().unwrap(),
    }
}

pub(super) fn mask(w: u32) -> u128 {
    if w == 128 { u128::MAX } else { (1 << w) - 1 }
}

/// The signed value of the low `w` bits of `x`.
pub(super) fn sx(x: u128, w: u32) -> i128 {
    (x << (128 - w)) as i128 >> (128 - w)
}

/// How an operand reaches the kernel.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum Source {
    /// A buffer, one value per thread.
    Thread,
    /// A kernel parameter.
    Param,
    Const,
}

pub(super) type Triple = [u128; 3];

/// The constant `x` of type `t`.
pub(super) fn constant(t: &str, x: u128) -> Option<String> {
    let finite = |v: f64, s: String| (v.is_finite() && (v != 0.0 || !v.is_sign_negative())).then_some(s);
    match t {
        "f64" => finite(f64::from_bits(x as u64), format!("{:?}", f64::from_bits(x as u64))),
        "f32" => finite(f32::from_bits(x as u32).into(), format!("{:?}", f32::from_bits(x as u32))),
        "f16" | "bf16" | "v128" | "v64" | "v32" => None,
        _ => Some(format!("{}", sx(x, width(t)))),
    }
}

/// The kernel of `cases` on operands of type `t` from `from`; the constants are those of `row`.
fn source(t: &str, cases: &[Case], from: [Source; 3], row: &Triple) -> Option<String> {
    let slots: usize = cases.iter().map(|c| c.outs.len()).sum();
    let names = ["a", "b", "c"];
    let mut src = String::from("export kernel fn @k(%in: ptr(device, i8, read), %out: ptr(device, i8)");
    for (n, f) in names.iter().zip(from) {
        if f == Source::Param {
            src += &format!(", %{n}: {t}");
        }
    }
    src += ") {\nentry:\n    %tid = gpu.thread_id.x\n    %id = i64.ext.u %tid\n";
    src += "    %s48 = i64.const 48\n    %ioff = i64.mul %id, %s48\n    %ip = ptr.add %in, %ioff\n";
    src += &format!("    %sout = i64.const {}\n    %ooff = i64.mul %id, %sout\n    %op = ptr.add %out, %ooff\n", 16 * slots);
    for (i, (n, f)) in names.iter().zip(from).enumerate() {
        match f {
            Source::Thread => src += &format!("    %{n} = {t}.load %ip, offset={}\n", 16 * i),
            Source::Param => {}
            Source::Const => src += &format!("    %{n} = {t}.const {}\n", constant(t, row[i])?),
        }
    }
    let mut slot = 0;
    for (i, c) in cases.iter().enumerate() {
        let mut text = c.text.replace("$a", "%a").replace("$b", "%b").replace("$c", "%c").replace('#', &format!("{i}"));
        for j in 0..c.outs.len() {
            text = text.replace(&format!("${j}"), &format!("%r{i}_{j}"));
        }
        text.split('\n').for_each(|l| src += &format!("    {l}\n"));
        for (j, o) in c.outs.iter().enumerate() {
            if *o == "i1" {
                src += &format!("    %w{i}_{j} = i32.ext.u %r{i}_{j}\n    i32.store %op, %w{i}_{j}, offset={}\n", 16 * slot);
            } else {
                src += &format!("    {o}.store %op, %r{i}_{j}, offset={}\n", 16 * slot);
            }
            slot += 1;
        }
    }
    Some(src + "    ret\n}\n")
}

/// Runs `cases` of operand type `t` on `inputs` with the operands from `from`; what differs.
fn differences(t: &str, cases: &[Case], inputs: &[Triple], from: [Source; 3], fast: bool, same: &dyn Fn(&str, u128, u128) -> bool) -> Vec<String> {
    each_cpu(|_| differences_here(t, cases, inputs, from, fast, same)).concat()
}

fn differences_here(t: &str, cases: &[Case], inputs: &[Triple], from: [Source; 3], fast: bool, same: &dyn Fn(&str, u128, u128) -> bool) -> Vec<String> {
    let size = (width(t) / 8) as usize;
    let slots: usize = cases.iter().map(|c| c.outs.len()).sum();
    let single = from.contains(&Source::Const) || from.contains(&Source::Param);
    let mut bad = Vec::new();
    let mut last: Option<(String, crate::Lowered)> = None;
    // Hardware takes 1024 threads a group: more than that go in several full ones, the rows over
    // again in the last.
    const GROUP: usize = 1024;
    let full = inputs.len().next_multiple_of(GROUP);
    let padded: Vec<Triple> = if inputs.len() > GROUP { inputs.iter().cycle().take(full).copied().collect() } else { inputs.to_vec() };
    for rows in padded.chunks(if single { 1 } else { padded.len() }) {
        let Some(src) = source(t, cases, from, &rows[0]) else { continue };
        let mut args = vec![In::Buf(rows.iter().flatten().flat_map(|x| x.to_le_bytes()).collect()), In::Buf(vec![0; 16 * slots * rows.len()])];
        for (i, f) in from.iter().enumerate() {
            if *f == Source::Param {
                let x = rows[0][i] & mask(width(t));
                args.push(In::Val(match size {
                    16 => Arg::U128(x),
                    8 => Arg::U64(x as u64),
                    4 => Arg::U32(x as u32),
                    _ => Arg::U16(x as u16),
                }));
            }
        }
        // (With parameters the source is the same for every row.)
        if last.as_ref().is_none_or(|l| l.0 != src) {
            last = Some((src.clone(), lower_with(&src, fast)));
        }
        let l = &last.as_ref().unwrap().1;
        let out = try_run(l, "k", &args, line(rows.len() as u32), line(rows.len().min(GROUP) as u32)).unwrap_or_else(|e| panic!("{t} {from:?}: {e}"));
        let got: Vec<u128> = out[1].chunks(16).map(|c| u128::from_le_bytes(c.try_into().unwrap())).collect();
        for (row, got) in rows.iter().zip(got.chunks(slots)) {
            let [a, b, c] = row.map(|x| x & mask(width(t)));
            let mut slot = 0;
            for case in cases {
                let want = (case.want)(a, b, c);
                assert_eq!(want.len(), case.outs.len());
                for (w, o) in want.iter().zip(&case.outs) {
                    let w = w & mask(width(o));
                    if !same(o, got[slot], w) {
                        bad.push(format!("{t} {from:?} `{}` a={a:#x} b={b:#x} c={c:#x}: got {:#x}, want {w:#x}", case.text, got[slot]));
                    }
                    slot += 1;
                }
            }
        }
    }
    bad
}

const MODES: [[Source; 3]; 6] = {
    use Source::*;
    [[Thread; 3], [Param; 3], [Thread, Const, Thread], [Const, Thread, Const], [Param, Const, Param], [Const; 3]]
};

fn check_table(t: &str, cases: &[Case], inputs: &[Triple], few: usize, same: &dyn Fn(&str, u128, u128) -> bool) {
    let mut bad = Vec::new();
    for from in MODES {
        // One compilation per row with constants: fewer of them, spread over the table.
        let rows: Vec<Triple> = if from.contains(&Source::Const) { inputs.iter().step_by(inputs.len().div_ceil(few)).copied().collect() } else { inputs.to_vec() };
        bad.extend(differences(t, cases, &rows, from, false, same));
    }
    assert!(bad.is_empty(), "{} wrong:\n{}", bad.len(), bad.iter().take(40).cloned().collect::<Vec<_>>().join("\n"));
}

fn exact(_: &str, a: u128, b: u128) -> bool {
    a == b
}

pub(super) struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// Operands of `w` bits: every pair of the interesting ones is too many, so each with a few
/// others, then random ones of random lengths.
pub(super) fn int_inputs(w: u32) -> Vec<Triple> {
    let one = 1u128;
    let mut xs = vec![0, 1, 2, 3, 5, 7, 10, 64, 100, mask(w), mask(w) - 1, one << (w - 1), (one << (w - 1)) - 1, (one << (w - 1)) + 1, one << (w / 2), (one << (w / 2)) - 1, mask(w) - 99];
    xs.iter_mut().for_each(|x| *x &= mask(w));
    let mut rng = Rng(0x2545_f491_4f6c_dd1d ^ u64::from(w));
    let mut v = Vec::new();
    for (i, &x) in xs.iter().enumerate() {
        for k in [0, 1, 5, 9, 11] {
            v.push([x, xs[(i + k) % xs.len()], xs[(i * 3 + k) % xs.len()]]);
        }
    }
    for _ in 0..64 {
        let mut r = || {
            let x = u128::from(rng.next()) << 64 | u128::from(rng.next());
            let x = (x & mask(w)) >> (rng.next() % u64::from(w));
            if rng.next() % 3 == 0 { x.wrapping_neg() & mask(w) } else { x }
        };
        v.push([r(), r(), r()]);
    }
    v
}

/// What every integer type has.
pub(super) fn int_cases(t: &'static str) -> Vec<Case> {
    let w = width(t);
    let m = mask(w);
    let one = move |f: fn(u128, u128) -> u128| move |a: u128, b: u128, _: u128| vec![f(a, b)];
    let mut v = Vec::new();
    let mut two = |name: &str, f: Want| v.push(Case { text: format!("$0 = {t}.{name} $a, $b"), outs: vec![t], want: f });
    two("add", Box::new(one(|a, b| a.wrapping_add(b))));
    two("sub", Box::new(one(|a, b| a.wrapping_sub(b))));
    two("mul", Box::new(one(|a, b| a.wrapping_mul(b))));
    two("and", Box::new(one(|a, b| a & b)));
    two("or", Box::new(one(|a, b| a | b)));
    two("xor", Box::new(one(|a, b| a ^ b)));
    two("and_not", Box::new(one(|a, b| a & !b)));
    two("or_not", Box::new(one(|a, b| a | !b)));
    two("xor_not", Box::new(one(|a, b| a ^ !b)));
    two("shl", Box::new(move |a, b, _| vec![a << (b % u128::from(w))]));
    two("shr.u", Box::new(move |a, b, _| vec![a >> (b % u128::from(w))]));
    two("shr.s", Box::new(move |a, b, _| vec![(sx(a, w) >> (b % u128::from(w))) as u128]));
    let rotl = move |a: u128, n: u32| if n == 0 { a } else { (a << n | a >> (w - n)) & m };
    two("rotl", Box::new(move |a, b, _| vec![rotl(a, (b % u128::from(w)) as u32)]));
    two("rotr", Box::new(move |a, b, _| vec![rotl(a, (w - (b % u128::from(w)) as u32) % w)]));
    two("min.s", Box::new(move |a, b, _| vec![sx(a, w).min(sx(b, w)) as u128]));
    two("max.s", Box::new(move |a, b, _| vec![sx(a, w).max(sx(b, w)) as u128]));
    two("min.u", Box::new(one(|a, b| a.min(b))));
    two("max.u", Box::new(one(|a, b| a.max(b))));
    // The exact signed sum or difference, saturated to 128 bits (no less out of range).
    let sat_s = move |r: Option<i128>, up: bool| {
        let (lo, hi) = (sx(1 << (w - 1), w), (m >> 1) as i128);
        r.unwrap_or(if up { hi } else { lo }).clamp(lo, hi) as u128
    };
    two("add.sat_s", Box::new(move |a, b, _| vec![sat_s(sx(a, w).checked_add(sx(b, w)), sx(b, w) > 0)]));
    two("sub.sat_s", Box::new(move |a, b, _| vec![sat_s(sx(a, w).checked_sub(sx(b, w)), sx(b, w) < 0)]));
    two("add.sat_u", Box::new(move |a, b, _| vec![a.saturating_add(b).min(m)]));
    two("sub.sat_u", Box::new(one(|a, b| a.saturating_sub(b))));
    let fits_s = move |r: Option<i128>| r.is_none_or(|r| sx(r as u128, w) != r) as u128;
    let fits_u = move |r: Option<u128>| r.is_none_or(|r| r > m) as u128;
    let mut ovf = |name: &str, f: Want| v.push(Case { text: format!("$0, $1 = {t}.{name} $a, $b"), outs: vec![t, "i1"], want: f });
    ovf("add.ovf_s", Box::new(move |a, b, _| vec![a.wrapping_add(b), fits_s(sx(a, w).checked_add(sx(b, w)))]));
    ovf("sub.ovf_s", Box::new(move |a, b, _| vec![a.wrapping_sub(b), fits_s(sx(a, w).checked_sub(sx(b, w)))]));
    ovf("add.ovf_u", Box::new(move |a, b, _| vec![a.wrapping_add(b), fits_u(a.checked_add(b))]));
    ovf("sub.ovf_u", Box::new(move |a, b, _| vec![a.wrapping_sub(b), (a < b) as u128]));
    if w <= 64 {
        ovf("mul.ovf_s", Box::new(move |a, b, _| vec![a.wrapping_mul(b), fits_s(Some(sx(a, w) * sx(b, w)))]));
        ovf("mul.ovf_u", Box::new(move |a, b, _| vec![a.wrapping_mul(b), fits_u(Some(a * b))]));
        v.push(case(format!("$0, $1 = {t}.mul.wide_s $a, $b"), &[t, t], move |a, b, _| {
            let p = sx(a, w) * sx(b, w);
            vec![p as u128, (p >> w) as u128]
        }));
        v.push(case(format!("$0, $1 = {t}.mul.wide_u $a, $b"), &[t, t], move |a, b, _| vec![a * b, (a * b) >> w]));
    }
    v.push(case(format!("%bit# = i1.trunc $c\n$0, $1 = {t}.add.carry $a, $b, %bit#"), &[t, "i1"], move |a, b, c| {
        let (s, o) = a.overflowing_add(b);
        let (s, p) = s.overflowing_add(c & 1);
        vec![s, (o | p | (s > m)) as u128]
    }));
    v.push(case(format!("%bit# = i1.trunc $c\n$0, $1 = {t}.sub.borrow $a, $b, %bit#"), &[t, "i1"], move |a, b, c| {
        let (s, o) = a.overflowing_sub(b);
        let (s, p) = s.overflowing_sub(c & 1);
        vec![s, (o | p) as u128]
    }));
    v.push(case(format!("$0 = {t}.fshl $a, $b, $c"), &[t], move |a, b, c| {
        let n = (c % u128::from(w)) as u32;
        vec![if n == 0 { a } else { a << n | b >> (w - n) }]
    }));
    v.push(case(format!("$0 = {t}.fshr $a, $b, $c"), &[t], move |a, b, c| {
        let n = (c % u128::from(w)) as u32;
        vec![if n == 0 { b } else { b >> n | a << (w - n) }]
    }));
    if w <= 64 {
        v.push(case(format!("$0 = {t}.clmul $a, $b"), &[t], move |a, b, _| vec![(0..w).filter(|i| b >> i & 1 != 0).fold(0, |s, i| s ^ (a << i))]));
    }
    let mut un = |name: &str, f: Want| v.push(Case { text: format!("$0 = {t}.{name} $a"), outs: vec![t], want: f });
    un("neg", Box::new(one(|a, _| a.wrapping_neg())));
    un("not", Box::new(one(|a, _| !a)));
    un("abs", Box::new(move |a, _, _| vec![sx(a, w).unsigned_abs()]));
    un("clz", Box::new(move |a, _, _| vec![u128::from((a << (128 - w)).leading_zeros().min(w))]));
    un("ctz", Box::new(move |a, _, _| vec![u128::from(a.trailing_zeros().min(w))]));
    un("popcnt", Box::new(one(|a, _| a.count_ones().into())));
    un("byte_swap", Box::new(move |a, _, _| vec![a.swap_bytes() >> (128 - w)]));
    un("bit_reverse", Box::new(move |a, _, _| vec![a.reverse_bits() >> (128 - w)]));
    for (cc, f) in [("eq", (|a, b, _, _| a == b) as fn(u128, u128, i128, i128) -> bool), ("ne", |a, b, _, _| a != b), ("ult", |a, b, _, _| a < b), ("ule", |a, b, _, _| a <= b), ("ugt", |a, b, _, _| a > b), ("uge", |a, b, _, _| a >= b), ("slt", |_, _, a, b| a < b), ("sle", |_, _, a, b| a <= b), ("sgt", |_, _, a, b| a > b), ("sge", |_, _, a, b| a >= b)] {
        v.push(case(format!("$0 = {t}.cmp.{cc} $a, $b"), &["i1"], move |a, b, _| vec![f(a, b, sx(a, w), sx(b, w)) as u128]));
        v.push(case(format!("%is# = {t}.cmp.{cc} $a, $b\n$0 = {t}.select %is#, $c, $a"), &[t], move |a, b, c| vec![if f(a, b, sx(a, w), sx(b, w)) { c } else { a }]));
    }
    for to in ["i8", "i16", "i32", "i64", "i128"] {
        if width(to) < w {
            v.push(case(format!("$0 = {to}.trunc $a"), &[to], |a, _, _| vec![a]));
        } else if width(to) > w {
            v.push(case(format!("$0 = {to}.ext.u $a"), &[to], |a, _, _| vec![a]));
            v.push(case(format!("$0 = {to}.ext.s $a"), &[to], move |a, _, _| vec![sx(a, w) as u128]));
        }
    }
    v
}

pub(super) const INT_TYPES: [&str; 5] = ["i8", "i16", "i32", "i64", "i128"];

#[test]
fn integers() {
    for t in INT_TYPES {
        check_table(t, &int_cases(t), &int_inputs(width(t)), 40, &exact);
    }
}

pub(super) fn div_cases(t: &'static str) -> Vec<Case> {
    let w = width(t);
    let s = move |f: fn(i128, i128) -> i128| move |a: u128, b: u128, _: u128| vec![f(sx(a, w), sx(b, w)) as u128];
    vec![
        case(format!("$0 = {t}.div.s $a, $b"), &[t], s(|a, b| a.wrapping_div(b))),
        case(format!("$0 = {t}.rem.s $a, $b"), &[t], s(|a, b| a.wrapping_rem(b))),
        case(format!("$0 = {t}.div.u $a, $b"), &[t], |a, b, _| vec![a / b]),
        case(format!("$0 = {t}.rem.u $a, $b"), &[t], |a, b, _| vec![a % b]),
        case(format!("$0, $1 = {t}.divrem.s $a, $b"), &[t, t], move |a, b, _| {
            let (a, b) = (sx(a, w), sx(b, w));
            vec![a.wrapping_div(b) as u128, a.wrapping_rem(b) as u128]
        }),
        case(format!("$0, $1 = {t}.divrem.u $a, $b"), &[t, t], |a, b, _| vec![a / b, a % b]),
    ]
}

/// Division, where the IR defines it: not by zero, and not the least value by -1.
#[test]
fn integer_division() {
    for t in INT_TYPES {
        let w = width(t);
        let mut inputs = int_inputs(w);
        // Quotients just below, at and above a whole number: where an estimate goes wrong.
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for _ in 0..80 {
            let half = mask(w) >> (rng.next() % u64::from(w));
            let b = (u128::from(rng.next()) << 64 | u128::from(rng.next())) & half;
            if b != 0 {
                let q = (u128::from(rng.next()) << 64 | u128::from(rng.next())) % (mask(w) / b).saturating_add(1);
                inputs.push([q.wrapping_mul(b).wrapping_sub(1) & mask(w), b, 0]);
                inputs.push([q.wrapping_mul(b) & mask(w), b, 0]);
            }
        }
        inputs.retain(|&[a, b, _]| b != 0 && !(a == 1 << (w - 1) && b == mask(w)));
        check_table(t, &div_cases(t), &inputs, 12, &exact);
    }
}

// ---- floating point ---------------------------------------------------------------------

/// Equal, or both NaN.
pub(super) fn same_value(t: &str, a: u128, b: u128) -> bool {
    a == b
        || match t {
            "f64" => f64::from_bits(a as u64).is_nan() && f64::from_bits(b as u64).is_nan() && a >> 64 == 0,
            "f32" => f32::from_bits(a as u32).is_nan() && f32::from_bits(b as u32).is_nan() && a >> 32 == 0,
            "f16" => a & 0x7fff > 0x7c00 && b & 0x7fff > 0x7c00 && a >> 16 == 0,
            "bf16" => a & 0x7fff > 0x7f80 && b & 0x7fff > 0x7f80 && a >> 16 == 0,
            _ => false,
        }
}

macro_rules! float_table {
    ($inputs:ident, $cases:ident, $t:literal, $f:ident, $bits:ident, $exp:expr, $man:expr) => {
        /// Special values (signaling NaNs too), the ends of the range, random ones anywhere and near one another.
        pub(super) fn $inputs() -> Vec<Triple> {
            let tiny = $f::from_bits(1);
            let xs = [
                0.0, -0.0, 1.0, -1.0, 0.5, 1.5, 2.5, -2.5, 3.0, 10.0, 0.1, $f::MAX, $f::MIN, $f::MIN_POSITIVE, -$f::MIN_POSITIVE, tiny, -tiny,
                $f::MIN_POSITIVE - tiny, $f::INFINITY, $f::NEG_INFINITY, $f::NAN, $f::EPSILON, 1.0 + $f::EPSILON, 1.0 - $f::EPSILON / 2.0,
                1.0 / (2.0 * $f::EPSILON), 1.0 / $f::EPSILON + 1.0, 1e9, -255.5, 4294967295.0, 4294967296.0, -2147483648.0, 1.8446744073709552e19,
                -9.223372036854775808e18, 0.7, $f::from_bits($f::INFINITY.to_bits() + 1), $f::from_bits($f::NEG_INFINITY.to_bits() + 0x1234),
            ];
            let mut v = Vec::new();
            for (i, &x) in xs.iter().enumerate() {
                for k in [0, 1, 7, 13, 21] {
                    v.push([x, xs[(i + k) % xs.len()], xs[(i * 5 + k) % xs.len()]].map(|x: $f| u128::from(x.to_bits())));
                }
            }
            let mut rng = Rng(0xdead_beef_cafe_f00d);
            for i in 0..400 {
                let mut r = |spread: u64| {
                    let bias = (1u64 << ($exp - 1)) - 1;
                    let e = if spread == 0 { rng.next() % (1 << $exp) } else { bias - spread / 2 + rng.next() % spread };
                    u128::from((rng.next() as $bits) << ($exp + $man) | (e as $bits) << $man | (rng.next() as $bits) & ((1 << $man) - 1))
                };
                let spread = [0, 4, 60, 4][i % 4];
                v.push([r(spread), r(spread), r(spread)]);
            }
            v
        }

        pub(super) fn $cases() -> Vec<Case> {
            let f = |x: u128| $f::from_bits(x as $bits);
            let b = |x: $f| vec![u128::from(x.to_bits())];
            let t = $t;
            let mut v = vec![
                case(format!("$0 = {t}.add $a, $b"), &[t], move |x, y, _| b(f(x) + f(y))),
                case(format!("$0 = {t}.sub $a, $b"), &[t], move |x, y, _| b(f(x) - f(y))),
                case(format!("$0 = {t}.mul $a, $b"), &[t], move |x, y, _| b(f(x) * f(y))),
                case(format!("$0 = {t}.div $a, $b"), &[t], move |x, y, _| b(f(x) / f(y))),
                case(format!("$0 = {t}.fma $a, $b, $c"), &[t], move |x, y, z| b(f(x).mul_add(f(y), f(z)))),
                case(format!("%n# = {t}.neg $a\n$0 = {t}.fma %n#, $b, $c"), &[t], move |x, y, z| b((-f(x)).mul_add(f(y), f(z)))),
                case(format!("%m# = {t}.abs $b\n$0 = {t}.mul $a, %m#"), &[t], move |x, y, _| b(f(x) * f(y).abs())),
                case(format!("$0 = {t}.sqrt $a"), &[t], move |x, _, _| b(f(x).sqrt())),
                case(format!("$0 = {t}.neg $a"), &[t], move |x, _, _| b(-f(x))),
                case(format!("$0 = {t}.abs $a"), &[t], move |x, _, _| b(f(x).abs())),
                case(format!("$0 = {t}.copysign $a, $b"), &[t], move |x, y, _| b(f(x).copysign(f(y)))),
                case(format!("$0 = {t}.floor $a"), &[t], move |x, _, _| b(f(x).floor())),
                case(format!("$0 = {t}.ceil $a"), &[t], move |x, _, _| b(f(x).ceil())),
                case(format!("$0 = {t}.trunc $a"), &[t], move |x, _, _| b(f(x).trunc())),
                case(format!("$0 = {t}.nearest $a"), &[t], move |x, _, _| b(f(x).round_ties_even())),
                case(format!("$0 = {t}.min $a, $b"), &[t], move |x, y, _| b(least(f(x).into(), f(y).into(), false) as $f)),
                case(format!("$0 = {t}.max $a, $b"), &[t], move |x, y, _| b(least(f(x).into(), f(y).into(), true) as $f)),
            ];
            for (cc, g) in [("eq", (|x, y| x == y) as fn($f, $f) -> bool), ("ne", |x, y| x != y), ("lt", |x, y| x < y), ("le", |x, y| x <= y), ("gt", |x, y| x > y), ("ge", |x, y| x >= y)] {
                v.push(case(format!("$0 = {t}.cmp.{cc} $a, $b"), &["i1"], move |x, y, _| vec![g(f(x), f(y)) as u128]));
                v.push(case(format!("%is# = {t}.cmp.{cc} $a, $b\n$0 = {t}.select %is#, $c, $a"), &[t], move |x, y, z| vec![if g(f(x), f(y)) { z } else { x }]));
            }
            v.push(case("$0 = i32.from_float.sat_s $a", &["i32"], move |x, _, _| vec![f(x) as i32 as u128]));
            v.push(case("$0 = i32.from_float.sat_u $a", &["i32"], move |x, _, _| vec![f(x) as u32 as u128]));
            v.push(case("$0 = i64.from_float.sat_s $a", &["i64"], move |x, _, _| vec![f(x) as i64 as u128]));
            v.push(case("$0 = i64.from_float.sat_u $a", &["i64"], move |x, _, _| vec![f(x) as u64 as u128]));
            v.push(case("$0 = i16.from_float.sat_s $a", &["i16"], move |x, _, _| vec![f(x) as i16 as u128]));
            v.push(case("$0 = i16.from_float.sat_u $a", &["i16"], move |x, _, _| vec![f(x) as u16 as u128]));
            v.push(case("$0 = i8.from_float.sat_s $a", &["i8"], move |x, _, _| vec![f(x) as i8 as u128]));
            v
        }
    };
}

/// `minimumNumber` / `maximumNumber`: a NaN gives way to a number, and -0 is below +0.
fn least(x: f64, y: f64, max: bool) -> f64 {
    if x.is_nan() || y.is_nan() {
        return if x.is_nan() { y } else { x };
    }
    let first = if x == y { x.is_sign_negative() } else { x < y };
    if first != max { x } else { y }
}

float_table!(f32_inputs, f32_cases, "f32", f32, u32, 8, 23);
float_table!(f64_inputs, f64_cases, "f64", f64, u64, 11, 52);

#[test]
fn f32_operations() {
    let mut cases = f32_cases();
    let f = |x: u128| f32::from_bits(x as u32);
    cases.push(case("$0 = f64.promote $a", &["f64"], move |x, _, _| vec![f64::from(f(x)).to_bits().into()]));
    check_table("f32", &cases, &f32_inputs(), 16, &same_value);
}

#[test]
fn f64_operations() {
    let mut cases = f64_cases();
    let f = |x: u128| f64::from_bits(x as u64);
    cases.push(case("$0 = f32.demote $a", &["f32"], move |x, _, _| vec![(f(x) as f32).to_bits().into()]));
    check_table("f64", &cases, &f64_inputs(), 16, &same_value);
}

/// What a folded operation leaves above a narrow constant is not part of it: 64 * 64 is 0 in
/// `i8`, and so is anything times that. A float constant is folded too.
#[test]
fn folded_constants_are_clean() {
    let cases = [
        case("%k# = i8.const 64\n%p#, %o# = i8.mul.ovf_u %k#, %k#\n$0 = i8.mul $a, %p#", &["i8"], |_, _, _| vec![0]),
        case("%k# = i8.const 72\n%l# = i8.const 4\n%p#, %o# = i8.mul.ovf_u %k#, %l#\n$0 = i8.mul $a, %p#", &["i8"], |a, _, _| vec![a << 5]),
        case("%f# = f32.const -1.2844886\n%g# = f32.abs %f#\n$0 = f16.demote %g#", &["f16"], |_, _, _| vec![0x3d23]),
        case("%f# = f32.const -1.2844886\n%g# = f32.abs %f#\n$0 = bf16.demote %g#", &["bf16"], |_, _, _| vec![0x3fa4]),
    ];
    check_table("i8", &cases, &int_inputs(8), 4, &exact);
}

/// An `f64` literal is its high half, and one of 1 to 64 would read as that integer.
#[test]
fn doubles_with_a_small_high_half() {
    let f = |x: u128| f64::from_bits(x as u64);
    let cases: Vec<Case> = [1u64, 64, 65, 0x8000_0001]
        .map(|high| {
            let c = f64::from_bits(high << 32);
            case(format!("%k# = i64.const {}\n%d# = f64.bitcast %k#\n$0 = f64.mul $a, %d#", (high << 32) as i64), &["f64"], move |x, _, _| vec![(f(x) * c).to_bits().into()])
        })
        .into();
    let inputs = [1.0f64, -3.5, 2f64.powi(40), 2f64.powi(900)].map(|x| [x.to_bits().into(), 0, 0]);
    check_table("f64", &cases, &inputs, 4, &same_value);
}

/// Subnormal quotients exactly between two values, and as near to it as they come: the last
/// step of a division must see which of the three it is.
#[test]
fn subnormal_quotients_near_ties() {
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let mut inputs = [Vec::new(), Vec::new()];
    for i in 0..4000u64 {
        for (wide, inputs) in inputs.iter_mut().enumerate() {
            let (man, low) = if wide == 1 { (52, -1074) } else { (23, -149) };
            // `(2n + 1) / 2` of the smallest value, times a divisor short enough to be exact.
            let len = 2 + rng.next() % (man - 3);
            let odd = (rng.next() & ((1 << len) - 1)) | 1 | 1 << (len - 1);
            let den = (rng.next() & ((1 << (man - len)) - 1)) | 1;
            let e = (rng.next() % 900) as i32 * (man as i32 + 1) / 53;
            let num = if i % 2 == 0 { odd * den } else { odd * den - 1 + rng.next() % 3 };
            let (num, den) = (num as f64 * f64::from(low + e).exp2(), den as f64 * f64::from(e + 1).exp2());
            inputs.push(if wide == 1 { [num.to_bits().into(), den.to_bits().into(), 0] } else { [(num as f32).to_bits().into(), (den as f32).to_bits().into(), 0] });
        }
    }
    let f = |x: u128| f32::from_bits(x as u32);
    let d = |x: u128| f64::from_bits(x as u64);
    let narrow = [case("$0 = f32.div $a, $b", &["f32"], move |x, y, _| vec![(f(x) / f(y)).to_bits().into()])];
    let wide = [case("$0 = f64.div $a, $b", &["f64"], move |x, y, _| vec![(d(x) / d(y)).to_bits().into()])];
    let mut bad = differences("f32", &narrow, &inputs[0], [Source::Thread; 3], false, &same_value);
    bad.extend(differences("f64", &wide, &inputs[1], [Source::Thread; 3], false, &same_value));
    assert!(bad.is_empty(), "{} wrong:\n{}", bad.len(), bad.iter().take(20).cloned().collect::<Vec<_>>().join("\n"));
}

/// Integers to floating point, rounded once from the exact value, and the truncating
/// conversions back for values in range.
#[test]
fn integer_and_float_conversions() {
    for t in ["i8", "i16", "i32", "i64"] {
        let w = width(t);
        let mut cases = vec![
            case("$0 = f32.from_int.s $a", &["f32"], move |a, _, _| vec![(sx(a, w) as f32).to_bits().into()]),
            case("$0 = f32.from_int.u $a", &["f32"], |a, _, _| vec![(a as f32).to_bits().into()]),
            case("$0 = f64.from_int.s $a", &["f64"], move |a, _, _| vec![(sx(a, w) as f64).to_bits().into()]),
            case("$0 = f64.from_int.u $a", &["f64"], |a, _, _| vec![(a as f64).to_bits().into()]),
        ];
        if w <= 32 {
            cases.push(case(format!("%d# = f64.from_int.s $a\n$0 = {t}.from_float.trunc_s %d#"), &[t], |a, _, _| vec![a]));
            cases.push(case(format!("%d# = f64.from_int.u $a\n$0 = {t}.from_float.trunc_u %d#"), &[t], |a, _, _| vec![a]));
        }
        // Around the rounding boundaries of `f32` and `f64`.
        let mut inputs = int_inputs(w);
        for e in 24..w {
            for d in [0u128, 1, 2, 3] {
                for q in [24u32, 53] {
                    if e > q {
                        let half = 1u128 << (e - q);
                        inputs.push([((1 << e) + half + d).wrapping_sub(1) & mask(w), 0, 0]);
                        inputs.push([((1 << e) + 3 * half + d).wrapping_sub(1) & mask(w), 0, 0]);
                    }
                }
            }
        }
        check_table(t, &cases, &inputs, 12, &same_value);
    }
}

// ---- 16-bit floats ------------------------------------------------------------------------

/// A 16-bit format: its fraction bits and exponent bits.
#[derive(Copy, Clone)]
pub(super) struct Half {
    pub name: &'static str,
    man: u32,
    ebits: u32,
}

pub(super) const F16: Half = Half { name: "f16", man: 10, ebits: 5 };
pub(super) const BF16: Half = Half { name: "bf16", man: 7, ebits: 8 };

impl Half {
    fn bias(self) -> i32 {
        (1 << (self.ebits - 1)) - 1
    }

    fn inf(self) -> u128 {
        ((1 << self.ebits) - 1) << self.man
    }

    /// `(negative, m, e)` with the value `m * 2^e`, if finite.
    fn parts(self, x: u128) -> Option<(bool, u128, i32)> {
        let a = x & 0x7fff;
        let (e, m) = ((a >> self.man) as i32, a & ((1 << self.man) - 1));
        let low = 1 - self.bias() - self.man as i32;
        (a < self.inf()).then(|| (x >> 15 & 1 != 0, if e == 0 { m } else { m | 1 << self.man }, low + (e - 1).max(0)))
    }

    /// The exact value.
    fn value(self, x: u128) -> f64 {
        match self.parts(x) {
            Some((neg, m, e)) => (if neg { -1.0 } else { 1.0 }) * m as f64 * 2f64.powi(e),
            None if x & 0x7fff == self.inf() => if x >> 15 & 1 != 0 { f64::NEG_INFINITY } else { f64::INFINITY },
            None => f64::NAN,
        }
    }

    /// `m * 2^e` rounded to nearest even, in integers.
    fn round(self, neg: bool, m: u128, e: i32) -> u128 {
        let sign = u128::from(neg) << 15;
        if m == 0 {
            return sign;
        }
        let low = 1 - self.bias() - self.man as i32;
        let len = 128 - m.leading_zeros() as i32;
        // The exponent of the last place kept.
        let last = (e + len - 1 - self.man as i32).max(low);
        let drop = last - e;
        let q = if drop <= 0 {
            m << -drop
        } else if drop > 127 {
            0
        } else {
            let (q, r, half) = (m >> drop, m & ((1 << drop) - 1), 1u128 << (drop - 1));
            q + u128::from(r > half || r == half && q & 1 != 0)
        };
        // A carry out of the fraction moves on into the exponent.
        sign | (q + (((last - low) as u128) << self.man)).min(self.inf())
    }

    pub fn from(self, x: f64) -> u128 {
        if x.is_nan() {
            return self.inf() | 1 << (self.man - 1);
        }
        if x.is_infinite() {
            return self.inf() | u128::from(x < 0.0) << 15;
        }
        let b = x.to_bits();
        let (e, m) = ((b >> 52 & 0x7ff) as i32, u128::from(b & ((1 << 52) - 1)));
        self.round(x.is_sign_negative(), if e == 0 { m } else { m | 1 << 52 }, e.max(1) - 1075)
    }

    /// `a * b + c`, rounded once.
    fn fma(self, a: u128, b: u128, c: u128) -> u128 {
        let special = || self.from(self.value(a).mul_add(self.value(b), self.value(c)));
        let (Some((na, ma, ea)), Some((nb, mb, eb)), Some((nc, mc, ec))) = (self.parts(a), self.parts(b), self.parts(c)) else { return special() };
        let (np, mp, ep) = (na != nb, ma * mb, ea + eb);
        if mp == 0 || mc == 0 {
            return special();
        }
        // Over a common exponent; a term more than 80 places below the other counts as one
        // unit below them, which is enough to tell its side of a tie.
        let unit = ep.min(ec).max(ep.max(ec) - 80);
        let at = |m: u128, e: i32| if e < unit { 1 } else { (m << (e - unit)) as i128 };
        let (p, c) = (at(mp, ep), at(mc, ec));
        let s = (if np { -p } else { p }) + (if nc { -c } else { c });
        if s == 0 { 0 } else { self.round(s < 0, s.unsigned_abs(), unit) }
    }
}

pub(super) fn half_cases(h: Half) -> Vec<Case> {
    let t = h.name;
    let v = move |x: u128| h.value(x);
    let r = move |x: f64| vec![h.from(x)];
    let mut cs = vec![
        case(format!("$0 = {t}.add $a, $b"), &[t], move |x, y, _| r(v(x) + v(y))),
        case(format!("$0 = {t}.sub $a, $b"), &[t], move |x, y, _| r(v(x) - v(y))),
        case(format!("$0 = {t}.mul $a, $b"), &[t], move |x, y, _| r(v(x) * v(y))),
        case(format!("$0 = {t}.div $a, $b"), &[t], move |x, y, _| r(v(x) / v(y))),
        case(format!("$0 = {t}.fma $a, $b, $c"), &[t], move |x, y, z| vec![h.fma(x, y, z)]),
        case(format!("$0 = {t}.min $a, $b"), &[t], move |x, y, _| r(least(v(x), v(y), false))),
        case(format!("$0 = {t}.max $a, $b"), &[t], move |x, y, _| r(least(v(x), v(y), true))),
        case(format!("$0 = {t}.copysign $a, $b"), &[t], |x, y, _| vec![x & 0x7fff | y & 0x8000]),
        case(format!("$0 = {t}.neg $a"), &[t], |x, _, _| vec![x ^ 0x8000]),
        case(format!("$0 = {t}.abs $a"), &[t], |x, _, _| vec![x & 0x7fff]),
        case(format!("$0 = {t}.sqrt $a"), &[t], move |x, _, _| r(v(x).sqrt())),
        case(format!("$0 = {t}.floor $a"), &[t], move |x, _, _| r(v(x).floor())),
        case(format!("$0 = {t}.ceil $a"), &[t], move |x, _, _| r(v(x).ceil())),
        case(format!("$0 = {t}.trunc $a"), &[t], move |x, _, _| r(v(x).trunc())),
        case(format!("$0 = {t}.nearest $a"), &[t], move |x, _, _| r(v(x).round_ties_even())),
        case("$0 = f32.promote $a", &["f32"], move |x, _, _| vec![(v(x) as f32).to_bits().into()]),
        case("$0 = f64.promote $a", &["f64"], move |x, _, _| vec![v(x).to_bits().into()]),
        case("$0 = i32.from_float.sat_s $a", &["i32"], move |x, _, _| vec![v(x) as i32 as u128]),
        case("$0 = i32.from_float.sat_u $a", &["i32"], move |x, _, _| vec![v(x) as u32 as u128]),
        case("$0 = i64.from_float.sat_s $a", &["i64"], move |x, _, _| vec![v(x) as i64 as u128]),
        case("$0 = i64.from_float.sat_u $a", &["i64"], move |x, _, _| vec![v(x) as u64 as u128]),
        case("$0 = i8.from_float.sat_s $a", &["i8"], move |x, _, _| vec![v(x) as i8 as u128]),
        case("$0 = i16.from_float.sat_u $a", &["i16"], move |x, _, _| vec![v(x) as u16 as u128]),
    ];
    for (cc, g) in [("eq", (|x, y| x == y) as fn(f64, f64) -> bool), ("ne", |x, y| x != y), ("lt", |x, y| x < y), ("le", |x, y| x <= y), ("gt", |x, y| x > y), ("ge", |x, y| x >= y)] {
        cs.push(case(format!("$0 = {t}.cmp.{cc} $a, $b"), &["i1"], move |x, y, _| vec![g(v(x), v(y)) as u128]));
        cs.push(case(format!("%is# = {t}.cmp.{cc} $a, $b\n$0 = {t}.select %is#, $c, $a"), &[t], move |x, y, z| vec![if g(v(x), v(y)) { z } else { x }]));
    }
    cs
}

/// Every value of each format as the first operand, with operands close to it and far away
/// (a fused product far from the third operand is where a second rounding shows).
#[test]
fn every_half() {
    for h in [F16, BF16] {
        let mut rng = Rng(0x0123_4567_89ab_cdef);
        let rows: Vec<Triple> = (0..1u128 << 16)
            .map(|a| {
                let any = u128::from(rng.next() & 0xffff);
                let near = a.wrapping_add(u128::from(rng.next() % 2048)).wrapping_sub(1024) & 0xffff;
                let one = h.from(1.0) + u128::from(rng.next() % 64);
                // A power of two times an odd value: exact ties for the sum.
                let pow = (u128::from(rng.next()) % (1 << h.ebits)) << h.man;
                let b = [any, near, one, pow][(rng.next() % 4) as usize];
                let c = [any, near, u128::from(rng.next() & 0x83ff), pow ^ 0x8000][(rng.next() % 4) as usize];
                [a, b, c]
            })
            .collect();
        let mut bad = Vec::new();
        for rows in rows.chunks(1 << 13) {
            bad.extend(differences(h.name, &half_cases(h), rows, [Source::Thread; 3], false, &same_value));
        }
        let few: Vec<Triple> = rows.iter().step_by(521).copied().collect();
        bad.extend(differences(h.name, &half_cases(h), &few, [Source::Param; 3], false, &same_value));
        assert!(bad.is_empty(), "{} wrong:\n{}", bad.len(), bad.iter().take(40).cloned().collect::<Vec<_>>().join("\n"));
    }
}

/// `bf16` `fma` where the sum is a tie but for a term 2^-60 below it.
#[test]
fn bf16_fma_breaks_distant_ties() {
    let one = BF16.from(1.0);
    let tiny = BF16.from(2f64.powi(-70));
    // (1 + 2^-7)(1 + 2^-1) = 1.5 + 1.5 * 2^-7: half way between two bf16 values.
    let rows = [[one + 1, one + 64, tiny], [one + 1, one + 64, tiny | 0x8000], [one + 1, one + 64, 0]];
    let want: Vec<u128> = rows.iter().map(|&[a, b, c]| BF16.fma(a, b, c)).collect();
    assert_ne!(want[0], want[1], "the sides of a tie");
    let bad = differences("bf16", &half_cases(BF16), &rows, [Source::Thread; 3], false, &same_value);
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// Wider floats and integers to halves, rounded once.
#[test]
fn conversions_to_halves() {
    for h in [F16, BF16] {
        let t = h.name;
        // Just off the ties between neighbouring halves, where rounding twice goes wrong.
        let mut rng = Rng(0xfeed_face_0bad_cafe);
        let ties: Vec<f64> = (0..1500)
            .map(|_| {
                let x = h.value(u128::from(rng.next() & 0xffff) % h.inf());
                let y = h.value((u128::from(x.to_bits() != 0) + h.from(x)).min(h.inf() - 1));
                let m = (x + y) / 2.0;
                [m, f64::from_bits(m.to_bits() + 1), f64::from_bits(m.to_bits().saturating_sub(1)), -m, m * (1.0 + 2f64.powi(-40)), m * (1.0 - 2f64.powi(-25))][(rng.next() % 6) as usize]
            })
            .collect();
        let mut d = f64_inputs();
        d.extend(ties.iter().map(|x| [u128::from(x.to_bits()), 0, 0]));
        let bad = differences("f64", &[case(format!("$0 = {t}.demote $a"), &[t], move |x, _, _| vec![h.from(f64::from_bits(x as u64))])], &d, [Source::Thread; 3], false, &same_value);
        assert!(bad.is_empty(), "{}", bad.join("\n"));
        let mut s = f32_inputs();
        s.extend(ties.iter().map(|&x| [u128::from((x as f32).to_bits()), 0, 0]));
        let bad = differences("f32", &[case(format!("$0 = {t}.demote $a"), &[t], move |x, _, _| vec![h.from(f32::from_bits(x as u32).into())])], &s, [Source::Thread; 3], false, &same_value);
        assert!(bad.is_empty(), "{}", bad.join("\n"));
        for i in ["i8", "i16", "i32", "i64"] {
            let w = width(i);
            let mut rows = int_inputs(w);
            for e in h.man + 1..w {
                let half = 1u128 << (e - h.man - 1);
                for d in [0u128, 1, 2] {
                    rows.push([((1 << e) + half + d).wrapping_sub(1) & mask(w), 0, 0]);
                    rows.push([((1 << e) + 3 * half + d).wrapping_sub(1) & mask(w), 0, 0]);
                }
            }
            let cases = [
                case(format!("$0 = {t}.from_int.u $a"), &[t], move |a, _, _| vec![h.round(false, a, 0)]),
                case(format!("$0 = {t}.from_int.s $a"), &[t], move |a, _, _| vec![h.round(sx(a, w) < 0, sx(a, w).unsigned_abs(), 0)]),
            ];
            let bad = differences(i, &cases, &rows, [Source::Thread; 3], false, &same_value);
            assert!(bad.is_empty(), "{}", bad.join("\n"));
        }
    }
}

// ---- vectors ------------------------------------------------------------------------------

/// Every operation on every lane shape of `v128`, `v64` and `v32`, against its scalar one.
pub(super) fn vector_cases(t: &'static str, lane: &'static str) -> Vec<Case> {
    let (elem, count) = lane.split_once('x').unwrap();
    let elem: &'static str = ["i8", "i16", "i32", "i64", "f16", "bf16", "f32", "f64"].into_iter().find(|e| *e == elem).unwrap();
    let (n, w) = (count.parse::<u32>().unwrap(), width(elem));
    let get = move |x: u128, i: u32| x >> (i * w) & mask(w);
    let each = move |f: &dyn Fn(u32) -> u128| vec![(0..n).fold(0, |v, i| v | (f(i) & mask(w)) << (i * w))];
    let mut v = Vec::new();
    let add = move |x: u128, y: u128| scalar(elem, '+', x, y, 0);
    for (name, op) in [("add", '+'), ("sub", '-'), ("mul", '*')] {
        v.push(case(format!("$0 = {t}.{name}.{lane} $a, $b"), &[t], move |a, b, _| each(&|i| scalar(elem, op, get(a, i), get(b, i), 0))));
    }
    if elem.contains('f') {
        v.push(case(format!("$0 = {t}.fma.{lane} $a, $b, $c"), &[t], move |a, b, c| each(&|i| scalar(elem, 'f', get(a, i), get(b, i), get(c, i)))));
        for (name, op) in [("min", '<'), ("max", '>')] {
            v.push(case(format!("$0 = {t}.reduce_{name}.{lane} $a"), &[elem], move |a, _, _| vec![(1..n).fold(get(a, 0), |s, i| scalar(elem, op, s, get(a, i), 0))]));
        }
    } else {
        for (name, max) in [("min", false), ("max", true)] {
            v.push(case(format!("$0 = {t}.reduce_{name}.{lane}.s $a"), &[elem], move |a, _, _| {
                let l = (0..n).map(|i| sx(get(a, i), w));
                vec![if max { l.max() } else { l.min() }.unwrap() as u128]
            }));
            v.push(case(format!("$0 = {t}.reduce_{name}.{lane}.u $a"), &[elem], move |a, _, _| {
                let l = (0..n).map(|i| get(a, i));
                vec![if max { l.max() } else { l.min() }.unwrap()]
            }));
        }
    }
    v.push(case(format!("$0 = {t}.reduce_add.{lane} $a"), &[elem], move |a, _, _| vec![(1..n).fold(get(a, 0), |s, i| add(s, get(a, i)))]));
    v.push(case(format!("$0 = {t}.bitmask.{lane} $a"), &["i32"], move |a, _, _| vec![(0..n).fold(0, |m, i| m | (get(a, i) >> (w - 1)) << i)]));
    v.push(case(format!("$0 = {t}.bitselect $c, $a, $b"), &[t], |a, b, c| vec![a & c | b & !c]));
    for i in 0..n {
        let j = (i * 5 + 1) % n;
        v.push(case(format!("$0 = {t}.extract_lane.{lane} $a, {i}"), &[elem], move |a, _, _| vec![get(a, i)]));
        v.push(case(format!("%l# = {t}.extract_lane.{lane} $b, {j}\n$0 = {t}.replace_lane.{lane} $a, %l#, {i}"), &[t], move |a, b, _| each(&|k| if k == i { get(b, j) } else { get(a, k) })));
        v.push(case(format!("%l# = {t}.extract_lane.{lane} $a, {i}\n$0 = {t}.splat.{lane} %l#"), &[t], move |a, _, _| each(&|_| get(a, i))));
    }
    v
}

/// One scalar operation: `+ - *`, `f` fused, `<` least, `>` greatest.
fn scalar(t: &str, op: char, x: u128, y: u128, z: u128) -> u128 {
    if !t.contains('f') {
        return match op {
            '+' => x.wrapping_add(y),
            '-' => x.wrapping_sub(y),
            _ => x.wrapping_mul(y),
        };
    }
    let exact = |x: f64, y: f64| match op {
        '+' => x + y,
        '-' => x - y,
        '*' => x * y,
        op => least(x, y, op == '>'),
    };
    match t {
        "f32" => {
            let [x, y, z] = [x, y, z].map(|v| f32::from_bits(v as u32));
            (if op == 'f' { x.mul_add(y, z) } else { exact(x.into(), y.into()) as f32 }).to_bits().into()
        }
        "f64" => {
            let [x, y, z] = [x, y, z].map(|v| f64::from_bits(v as u64));
            (if op == 'f' { x.mul_add(y, z) } else { exact(x, y) }).to_bits().into()
        }
        _ => {
            let h = if t == "f16" { F16 } else { BF16 };
            if op == 'f' { h.fma(x, y, z) } else { h.from(exact(h.value(x), h.value(y))) }
        }
    }
}

pub(super) const SHAPES: [(&str, &[&str]); 3] = [
    ("v128", &["i8x16", "i16x8", "i32x4", "i64x2", "f32x4", "f64x2", "f16x8", "bf16x8"]),
    ("v64", &["i8x8", "i16x4", "i32x2", "f32x2", "f16x4", "bf16x4"]),
    ("v32", &["i8x4", "i16x2", "f16x2", "bf16x2"]),
];

/// Lanes near one, so that float operations have something to do, and any bits at all.
pub(super) fn vector_inputs(t: &str, lane: &str) -> Vec<Triple> {
    let elem = lane.split_once('x').unwrap().0;
    let w = width(elem);
    let mut rng = Rng(0x5bd1_e995_7b93_a1c7);
    let mut lane = |k: usize| {
        let any = u128::from(rng.next());
        mask(w) & match (elem, k % 4) {
            (_, 0) => any,
            ("f16", _) => (F16.from(1.0) + any % 4096) | any & 0x8000,
            ("bf16", _) => (BF16.from(1.0) + any % 1024) | any & 0x8000,
            ("f32", _) => (u128::from(1f32.to_bits()) + any % (1 << 26)) | any & (1 << 31),
            ("f64", _) => (u128::from(1f64.to_bits()) + any % (1 << 55)) | any & (1 << 63),
            _ => any >> (any % u128::from(w)),
        }
    };
    (0..64).map(|k| [(); 3].map(|()| (0..width(t) / w).fold(0, |v, i| v | lane(k) << (i * w)))).collect()
}

/// NaN lanes are equal whatever their payload.
pub(super) fn same_lanes(lane: &str) -> impl Fn(&str, u128, u128) -> bool + '_ {
    let elem = lane.split_once('x').unwrap().0;
    move |t, a, b| {
        if !t.starts_with('v') {
            return same_value(t, a, b);
        }
        let w = width(elem);
        a == b || (0..width(t) / w).all(|i| same_value(elem, a >> (i * w) & mask(w), b >> (i * w) & mask(w)))
    }
}

#[test]
fn vectors_of_every_shape() {
    for (t, lanes) in SHAPES {
        for lane in lanes {
            let (cases, inputs) = (vector_cases(t, lane), vector_inputs(t, lane));
            for from in [[Source::Thread; 3], [Source::Param; 3], [Source::Thread, Source::Param, Source::Thread]] {
                let bad = differences(t, &cases, &inputs, from, false, &same_lanes(lane));
                assert!(bad.is_empty(), "{lane}: {} wrong:\n{}", bad.len(), bad.iter().take(30).cloned().collect::<Vec<_>>().join("\n"));
            }
        }
    }
}

// ---- fast math ----------------------------------------------------------------------------

/// With the fast-math option `f32` division and square root are the hardware's, within 3 ulp
/// where nothing over- or underflows.
#[test]
fn fast_division_and_square_root() {
    let f = |x: u128| f32::from_bits(x as u32);
    let cases = [
        case("$0 = f32.div $a, $b", &["f32"], move |x, y, _| vec![(f(x) / f(y)).to_bits().into()]),
        case("%p# = f32.abs $a\n$0 = f32.sqrt %p#", &["f32"], move |x, _, _| vec![f(x).abs().sqrt().to_bits().into()]),
    ];
    let normal = |x: u128| f(x).is_finite() && (1e-15..1e15).contains(&f(x).abs());
    let inputs: Vec<Triple> = f32_inputs().into_iter().filter(|r| normal(r[0]) && normal(r[1])).collect();
    assert!(inputs.len() > 300);
    let bad = differences("f32", &cases, &inputs, [Source::Thread; 3], true, &|_, a, b| a.abs_diff(b) <= 3);
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    let approximate = lower_with(&source("f32", &cases, [Source::Thread; 3], &inputs[0]).unwrap(), true).asm;
    assert!(!approximate.contains("v_div_fixup") && approximate.contains("v_rcp_f32"), "{approximate}");
}

/// One kernel of every table and operand mode, for the checker and LLVM.
pub(super) fn sources() -> Vec<String> {
    let mut v = Vec::new();
    let mut add = |t: &str, cases: Vec<Case>, inputs: Vec<Triple>| {
        v.extend(MODES.iter().filter_map(|&from| inputs.iter().skip(13).find_map(|row| source(t, &cases, from, row))));
    };
    for t in INT_TYPES {
        let divisors = int_inputs(width(t)).into_iter().filter(|r| r[1] != 0).collect();
        add(t, int_cases(t), int_inputs(width(t)));
        add(t, div_cases(t), divisors);
    }
    add("f32", f32_cases(), f32_inputs());
    add("f64", f64_cases(), f64_inputs());
    for h in [F16, BF16] {
        add(h.name, half_cases(h), vec![[0x3c01, 0x4200, 0x3555]; 14]);
    }
    for (t, lanes) in SHAPES {
        lanes.iter().for_each(|lane| add(t, vector_cases(t, lane), vector_inputs(t, lane)));
    }
    v
}
