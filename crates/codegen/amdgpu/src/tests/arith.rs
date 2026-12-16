//! Arithmetic: the shared integer, math, 16-bit float and vector kernels against the host
//! expectations the CUDA and Metal tests use, then every operation and width they leave out.

use super::sim::Arg;
use super::suite::{body, exec, exec_with, floats, line, val, zeros, In};
use super::*;

mod expect {
    #![allow(dead_code, clippy::all)]
    use super::*;
    use alloc::{string::ToString, vec};
    include!("../../../../gpu/tests_data/expect.rs");
    include!("../../../../gpu/tests_data/expect64.rs");
    include!("../../../../gpu/tests_data/expect_simd.rs");

    pub fn pairs() -> &'static [(i32, i32)] {
        &INT_PAIRS
    }
    pub fn ints(got: &[i32]) -> Vec<String> {
        check_ints(got)
    }
    pub fn math(got: &[f32], precise: [u64; 9]) -> Vec<String> {
        check_math(&math_inputs(), got, &MathTolerance { precise, ftz: false, trig_range: f32::INFINITY })
    }
    pub fn xs() -> Vec<f32> {
        math_inputs()
    }
    pub fn xs64() -> Vec<(f64, f64)> {
        math64_inputs()
    }
    pub fn math64(inputs: &[(f64, f64)], got: &[f64], tan: u64) -> (Vec<String>, [u64; 9]) {
        check_math64(inputs, got, tan)
    }
    pub fn ulp64(a: f64, b: f64) -> u64 {
        ulps64(a, b)
    }
    pub fn half_inputs16() -> [Vec<u16>; 4] {
        half_bits()
    }
    pub fn halves(x: [&[u16]; 4], oh: &[u16], ob: &[u16], oi: &[i32]) -> Vec<String> {
        check_halves(x, oh, ob, oi)
    }
    pub fn warp_halves(got: &[u16], n: usize) -> Vec<String> {
        check_warp_halves(got, n)
    }
    pub fn vecs_in() -> Vec<u8> {
        vecs_input()
    }
    pub fn vecs(got: &[u8], inp: &[u8], flag: bool) -> Vec<String> {
        diff_slots(got, &vecs_expected(inp, flag))
    }
}

fn no_errors(what: &str, bad: &[String]) {
    assert!(bad.is_empty(), "{what}: {} wrong:\n{}", bad.len(), bad.iter().take(60).cloned().collect::<Vec<_>>().join("\n"));
}

fn bytes<const N: usize, T: Copy>(xs: &[T], f: fn(T) -> [u8; N]) -> In {
    In::Buf(xs.iter().flat_map(|&x| f(x)).collect())
}

fn read<const N: usize, T>(b: &[u8], f: fn([u8; N]) -> T) -> Vec<T> {
    b.chunks(N).map(|c| f(c.try_into().unwrap())).collect()
}

const INTS: &str = include_str!("../../../../gpu/tests_data/ints.obs");
const MATH: &str = include_str!("../../../../gpu/tests_data/math.obs");
const MATH64: &str = include_str!("../../../../gpu/tests_data/math64.obs");
const HALVES: &str = include_str!("../../../../gpu/tests_data/halves.obs");
const WARP_HALVES: &str = include_str!("../../../../gpu/tests_data/warp_halves.obs");
const VECS: &str = include_str!("../../../../gpu/tests_data/vecs.obs");
const SOFTMAX: &str = include_str!("../../../air/tests_data/kernels/09_softmax_subgroup.obs");
const VEC4_SCALE: &str = include_str!("../../../air/tests_data/kernels/10_half_vec4_scale.obs");

#[test]
fn shared_integer_operations() {
    let n = expect::pairs().len();
    let a: Vec<i32> = expect::pairs().iter().map(|p| p.0).collect();
    let b: Vec<i32> = expect::pairs().iter().map(|p| p.1).collect();
    let out = exec(INTS, "ints", &[bytes(&a, i32::to_le_bytes), bytes(&b, i32::to_le_bytes), zeros(n * 32)], line(n as u32), line(n as u32));
    no_errors("ints", &expect::ints(&read(&out[2], i32::from_le_bytes)));
}

#[test]
fn shared_f32_math() {
    let xs = expect::xs();
    let n = xs.len();
    // With fast math the precise forms are the fast ones too, checked only as such.
    for (fast, tol) in [(false, [1; 9]), (true, [u64::MAX; 9])] {
        let args = [floats(&xs), zeros(n * 16), val(n as u32)];
        let out = exec_with(MATH, fast, "math", &args, line(n.next_multiple_of(32) as u32), line(32));
        no_errors("math", &expect::math(&read_f32s(&out[1]), tol));
    }
}

#[test]
fn shared_f64_math() {
    let v = expect::xs64();
    let n = v.len();
    let (x, y): (Vec<f64>, Vec<f64>) = v.iter().copied().unzip();
    let args = [bytes(&x, f64::to_le_bytes), bytes(&y, f64::to_le_bytes), zeros(n * 18), val(n as u32)];
    let out = exec(MATH64, "math64", &args, line(n.next_multiple_of(64) as u32), line(64));
    let (bad, worst) = expect::math64(&v, &read(&out[2], f64::from_le_bytes), if cfg!(target_os = "macos") { 2 } else { 1 });
    std::eprintln!("f64 math, worst ulp: {worst:?}");
    no_errors("math64", &bad);
}

/// `tan` at points where the host's own is off by more than 1 ulp, from 80-digit arithmetic.
#[test]
fn f64_tan_against_exact_values() {
    let want = [
        (7.0, 0.8714479827243188),
        (0.9999999999959898, 1.557407724641165),
        (0.9680254948337845, 1.4530401150740657),
        (455462.7137447535, 1.2447787215593826),
        (1.5102516730794305e129, 3.8329009426658835),
        (-3.3115070464141367e102, -0.840048116598863),
        (-2.6253152163296153e202, 3.259865906444791),
        (-561.6590200500216, 0.8187419487233218),
        (0.6744, 0.799441007199113),
        (1.5707963267948966, 1.633123935319537e16),
        (0.7853981633974483, 0.9999999999999999),
    ];
    let n = want.len();
    let x: Vec<f64> = want.iter().map(|w| w.0).collect();
    let args = [bytes(&x, f64::to_le_bytes), bytes(&x, f64::to_le_bytes), zeros(n * 18), val(n as u32)];
    let out = exec(MATH64, "math64", &args, line(64), line(64));
    for (o, (x, w)) in read(&out[2], f64::from_le_bytes).chunks(9).zip(want) {
        assert!(expect::ulp64(o[6], w) <= 1, "tan({x:e}) = {:e}, want {w:e}", o[6]);
    }
}

#[test]
fn shared_half_operations() {
    let h = expect::half_inputs16();
    let n = h[0].len();
    let mut args: Vec<In> = h.iter().map(|x| bytes(x, u16::to_le_bytes)).collect();
    args.extend([zeros(n * 9), zeros(n * 9), zeros(n * 6), val(n as u32)]);
    let out = exec(HALVES, "halves", &args, line(32), line(32));
    let bad = expect::halves(h.each_ref().map(|x| &x[..]), &read(&out[4], u16::from_le_bytes), &read(&out[5], u16::from_le_bytes), &read(&out[6], i32::from_le_bytes));
    no_errors("halves", &bad);
}

#[test]
fn shared_wave_operations_on_halves() {
    for n in [32usize, 20] {
        let out = exec(WARP_HALVES, "warph", &[zeros(n * 4)], line(n as u32), line(n as u32));
        no_errors("warp halves", &expect::warp_halves(&read(&out[0], u16::from_le_bytes), n));
    }
}

#[test]
fn shared_vector_operations() {
    let inp = expect::vecs_in();
    for flag in [false, true] {
        let out = exec(VECS, "vecs", &[In::Buf(inp.clone()), zeros(160), val(flag.into())], line(1), line(1));
        no_errors("vecs", &expect::vecs(&out[1], &inp, flag));
    }
}

/// The last two of AIR's golden kernels: a softmax over a wave, and a vector scaled by an
/// `f16` parameter.
#[test]
fn air_golden_arithmetic() {
    let xs: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.37).collect();
    let mx = xs.iter().copied().fold(f32::MIN, f32::max);
    let es: Vec<f64> = xs.iter().map(|x| f64::from(x - mx).exp()).collect();
    let total: f64 = es.iter().sum();
    for fast in [false, true] {
        let out = exec_with(&body(SOFTMAX), fast, "softmax", &[floats(&xs), zeros(32)], line(32), line(32));
        for (i, (g, e)) in read_f32s(&out[1]).iter().zip(&es).enumerate() {
            let w = e / total;
            assert!((f64::from(*g) - w).abs() <= 1e-6 * w.max(1e-3), "softmax[{i}]: {g} vs {w}");
        }
    }
    let v: Vec<f32> = (0..8).map(|i| i as f32 * 0.25 - 1.5).collect();
    let out = exec(&body(VEC4_SCALE), "vec4_scale", &[floats(&v), zeros(8), In::Val(Arg::U16(0x4100))], line(2), line(2));
    assert_eq!(read_f32s(&out[1]), v.iter().map(|x| x * 2.5).collect::<Vec<_>>());
}

/// Constant data behind the kernel descriptors, read by two kernels: at a varying index, at
/// one the same for every thread, at a fixed offset, and in narrow elements.
const TABLES: &str = r#"
const @primes: [32 x i8] = "\x02\x00\x00\x00\x03\x00\x00\x00\x05\x00\x00\x00\x07\x00\x00\x00\x0b\x00\x00\x00\x0d\x00\x00\x00\x11\x00\x00\x00\x13\x00\x00\x00", align=4
const @odd: [3 x i8] = "xyz", align=1
const @wide: [16 x i8] = "ABCDEFGHIJKLMNOP", align=16

export kernel fn @first(%out: ptr(device, i32), %k: i32) {
entry:
    %t = gpu.thread_id.x
    %tid = i64.ext.u %t
    %four = i64.const 4
    %seven = i64.const 7
    %i = i64.and %tid, %seven
    %off = i64.mul %i, %four
    %p = ptr.sym @primes
    %pi = ptr.add %p, %off
    %a = i32.load %pi
    %k64 = i64.ext.u %k
    %koff = i64.mul %k64, %four
    %pk = ptr.add %p, %koff
    %b = i32.load %pk
    %q = ptr.sym @primes, offset=16
    %c = i32.load %q, offset=4
    %ten = i32.const 100
    %bb = i32.mul %b, %ten
    %s = i32.add %a, %bb
    %tt = i32.const 10000
    %cc = i32.mul %c, %tt
    %r = i32.add %s, %cc
    %o = i64.mul %tid, %four
    %po = ptr.add %out, %o
    i32.store %po, %r
    ret
}

export kernel fn @second(%out: ptr(device, i32)) {
entry:
    %t = gpu.thread_id.x
    %tid = i64.ext.u %t
    %three = i64.const 3
    %i = i64.rem.u %tid, %three
    %p = ptr.sym @odd
    %pi = ptr.add %p, %i
    %a = i32.load.ext_u8 %pi
    %w = ptr.sym @wide, offset=3
    %fifteen = i64.const 12
    %j = i64.rem.u %tid, %fifteen
    %wj = ptr.add %w, %j
    %b = i32.load.ext_u8 %wj
    %k = i32.const 256
    %bb = i32.mul %b, %k
    %r = i32.add %a, %bb
    %four = i64.const 4
    %o = i64.mul %tid, %four
    %po = ptr.add %out, %o
    i32.store %po, %r
    ret
}
"#;

#[test]
fn constant_tables() {
    const PRIMES: [u32; 8] = [2, 3, 5, 7, 11, 13, 17, 19];
    let out = exec(TABLES, "first", &[zeros(64), val(6)], line(64), line(32));
    let want: Vec<u32> = (0..64).map(|t| PRIMES[t % 8] + 100 * PRIMES[6] + 10000 * PRIMES[5]).collect();
    assert_eq!(read_u32s(&out[0]), want);
    let out = exec(TABLES, "second", &[zeros(64)], line(64), line(32));
    let want: Vec<u32> = (0..64).map(|t| u32::from(b"xyz"[t % 3]) + 256 * u32::from(b"DEFGHIJKLMNO"[t % 12])).collect();
    assert_eq!(read_u32s(&out[0]), want);
}

/// The address of a group variable plus an offset.
const GROUP_OFFSET: &str = r#"
global @pad: [64 x i8], align=4, space(group)
global @tile: [512 x i8], align=4, space(group)

export kernel fn @k(%out: ptr(device, i32)) {
entry:
    %l = gpu.local_id.x
    %lid = i64.ext.u %l
    %four = i64.const 4
    %o = i64.mul %lid, %four
    %t = ptr.sym @tile
    %pt = ptr.add %t, %o
    i32.store %pt, %l
    gpu.barrier group
    %u = ptr.sym @tile, offset=40
    %pu = ptr.add %u, %o
    %x = i32.load %pu
    %po = ptr.add %out, %o
    i32.store %po, %x
    ret
}
"#;

#[test]
fn offset_into_group_memory() {
    let out = exec(GROUP_OFFSET, "k", &[zeros(32)], line(32), line(32));
    assert_eq!(read_u32s(&out[0])[..22], (10..32).collect::<Vec<_>>()[..]);
}

/// Parameters of 16 bytes: an `i128` at a multiple of 8, a vector at one of 16 (as LLVM
/// lays them out).
#[test]
fn wide_parameters() {
    let src = r#"
export kernel fn @k(%out: ptr(device, i8), %a: i32, %v: v128, %h: f16, %w: i128) {
entry:
    v128.store %out, %v
    i128.store %out, %w, offset=16
    %x = f32.promote %h
    f32.store %out, %x, offset=32
    i32.store %out, %a, offset=36
    ret
}
"#;
    let (v, w) = (0x0123_4567_89ab_cdef_1122_3344_5566_7788u128, u128::MAX / 7);
    let k = lower(src).object.kernels[0].meta.clone();
    assert_eq!(k.args.iter().map(|a| a.offset).take(5).collect::<Vec<_>>(), [0, 8, 16, 32, 40]);
    let args = [zeros(10), val(9), In::Val(Arg::U128(v)), In::Val(Arg::U16(0x3e00)), In::Val(Arg::U128(w))];
    let out = exec(src, "k", &args, line(1), line(1));
    assert_eq!(out[0][..32], [v.to_le_bytes(), w.to_le_bytes()].concat()[..]);
    assert_eq!(read_f32s(&out[0][32..36]), [1.5]);
    assert_eq!(read_u32s(&out[0][36..]), [9]);
}

pub(super) fn sources() -> Vec<String> {
    [INTS, MATH, MATH64, HALVES, WARP_HALVES, VECS, SOFTMAX, VEC4_SCALE, TABLES.split("export kernel fn @second").next().unwrap(), GROUP_OFFSET].iter().map(|s| body(s)).collect()
}
