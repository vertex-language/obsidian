//! `f16`, `bf16` and the portable vectors (`v32`, `v64`, `v128`), checked on the GPU against
//! host arithmetic rounded exactly.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use super::*;

include!("../../../../gpu/tests_data/expect_simd.rs");

// ---- scalar f16 / bf16 ------------------------------------------------------------------

/// Per element: 18 `f16` results, 18 `bf16` results and 6 `i32` results.
const HALVES: &str = include_str!("../../../../gpu/tests_data/halves.obs");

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
    let [a, b, ba, bb] = half_bits();
    let n = a.len();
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
        let bad = check_halves([&a, &b, &ba, &bb], &oh, &ob, &oi);
        assert!(bad.is_empty(), "sm_{target}: {} wrong:\n{}", bad.len(), bad.join("\n"));
    }
}

// ---- vectors ----------------------------------------------------------------------------

/// One thread. `%in` holds, in 16-byte vectors: integers A B C (0..3), f32 A B C (3..6),
/// f64 A B C (6..9), f16 A B C (9..12), bf16 A B C (12..15), swizzle indices (15), then v64
/// f16x4 and f32x2 data and a v32 f16x2. `%out` gets 32 vector slots, 17 scalar words, and
/// two unaligned vector stores.
const VECS: &str = include_str!("../../../../gpu/tests_data/vecs.obs");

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
            let bad = diff_slots(&got, &want);
            assert!(bad.is_empty(), "sm_{target} flag {flag}: {} wrong:\n{}", bad.len(), bad.join("\n"));
        }
    }
}

// ---- warp operations on 16-bit floats ---------------------------------------------------

const WARP_HALVES: &str = include_str!("../../../../gpu/tests_data/warp_halves.obs");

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
        let bad = check_warp_halves(&got, n);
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
