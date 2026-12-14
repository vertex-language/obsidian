use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::{lower_module, AirOptions};
use super::*;

const HALF: &str = r#"
export kernel fn @half(%a: ptr(device, f16, read), %out: ptr(device, f16), %wide: ptr(device, f32), %ints: ptr(device, i32), %n: i32) {
entry:
    %i = gpu.thread_id.x
    %ok = i32.cmp.ult %i, %n
    br_if %ok, body, done
body:
    %two = i32.const 2
    %off = i32.mul %i, %two
    %off64 = i64.ext.u %off
    %pa = ptr.add %a, %off64
    %x = f16.load %pa
    %c16 = i32.const 16
    %row = i32.mul %i, %c16
    %row64 = i64.ext.u %row
    %o = ptr.add %out, %row64
    %k = f16.const 1.5
    %r0 = f16.add %x, %k
    f16.store %o, %r0
    %r1 = f16.mul %x, %x
    f16.store %o, %r1, offset=2
    %r2 = f16.sqrt %x
    f16.store %o, %r2, offset=4
    %r3 = f16.fma %x, %x, %k
    f16.store %o, %r3, offset=6
    %r4 = f16.exp2 %x
    f16.store %o, %r4, offset=8
    %t = i32.from_float.trunc_s %x
    %t2 = i32.mul %t, %two
    %r5 = f16.from_int.s %t2
    f16.store %o, %r5, offset=10
    %r6 = f16.gpu.reduce.add %x
    f16.store %o, %r6, offset=12
    %w = f32.promote %x
    %three = f32.const 3.0
    %w3 = f32.mul %w, %three
    %r7 = f16.demote %w3
    f16.store %o, %r7, offset=14
    %four = i32.const 4
    %woff = i32.mul %i, %four
    %woff64 = i64.ext.u %woff
    %pw = ptr.add %wide, %woff64
    f32.store %pw, %w
    %big = f16.const 60000.0
    %sq = f16.mul %big, %x
    %sat = i32.from_float.sat_u %sq
    %pi = ptr.add %ints, %woff64
    i32.store %pi, %sat
    br done
done:
    ret
}
"#;

#[test]
fn half_lowers_to_air() {
    let air = lower(HALF);
    assert_has(
        &air.text(),
        &[
            "define void @half(half addrspace(1)* %arg0, half addrspace(1)* %arg1",
            "fadd half",
            "0xH3E00",
            "call half @air.sqrt.f16(half",
            "call half @air.fma.f16(half",
            "call half @air.exp2.f16(half",
            "call i32 @air.convert.s.i32.f.f16(half",
            "call half @air.convert.f.f16.s.i32(i32",
            "call half @air.simd_sum.f16(half",
            "fpext half",
            "fptrunc float",
            "!\"air.arg_type_size\", i32 2, !\"air.arg_type_align_size\", i32 2, !\"air.arg_type_name\", !\"half\"",
        ],
    );
}

#[test]
fn half_round_trips_through_text_and_bitcode() {
    let m = module(HALF);
    let text = std::format!("{m}");
    assert!(text.contains("f16.const 1.5"), "{text}");
    assert!(text.contains("f16.const 60000.0"), "{text}");
    let again = obsidian_ir::parse_module(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert_eq!(std::format!("{again}"), text);
    let bytes = obsidian_ir::encode_bitcode(&m);
    let back = obsidian_ir::decode_bitcode(&bytes).unwrap();
    assert_eq!(std::format!("{back}"), text);
}

/// CPU targets take `f16` (in software, `opt::soft_half`) but not `v64`.
#[test]
fn half_is_accepted_on_cpu_targets_but_v64_is_not() {
    let src = "module @t\ntarget arch=aarch64, os=macos, abi=none\n\nexport fn @f() -> f16 {\nentry:\n    %a = f16.const 1.0\n    ret %a\n}\n";
    let m = obsidian_ir::parse_module(src).unwrap();
    obsidian_ir::verify_module(&m).unwrap_or_else(|e| panic!("{e:?}"));
    let src = "module @t\ntarget arch=aarch64, os=macos, abi=none\n\nexport fn @f(%a: v64) -> v64 {\nentry:\n    ret %a\n}\n";
    let m = obsidian_ir::parse_module(src).unwrap();
    let errs = obsidian_ir::verify_module(&m).unwrap_err();
    assert!(errs.iter().any(|e| e.message.contains("uses v64")), "{errs:?}");
}

#[test]
fn gpu_half() {
    // 32 lanes of 0.25, 0.5, ... 8.0: the SIMD-group sum is 132.
    let xs: Vec<f32> = (1..=32).map(|k| k as f32 * 0.25).collect();
    let inputs: Vec<String> = xs.iter().map(|x| std::format!("{x}")).collect();
    for (i, air) in lower_both("half", HALF).iter().enumerate() {
        let Some(out) = gpu_run(
            air,
            "half",
            32,
            32,
            &[
                &std::format!("buf:f16:{}", inputs.join(",")),
                "zero:f16:256",
                "zero:f32:32",
                "zero:i32:32",
                "val:i32:32",
            ],
        ) else {
            return;
        };
        let level = ["-O0", "-O3"][i];
        let got: Vec<f32> = values(&out[1]);
        let wide: Vec<f32> = values(&out[2]);
        let ints: Vec<i64> = values(&out[3]);
        let h = |v: f32| obsidian_ir::f16_bits_to_f32(obsidian_ir::f32_to_f16_bits(v));
        for (t, &x) in xs.iter().enumerate() {
            let row = &got[t * 8..t * 8 + 8];
            let want = [
                h(x + 1.5),
                h(x * x),
                h(x.sqrt()),
                h(x.mul_add(x, 1.5)),
                h(x.exp2()),
                (x.trunc() * 2.0),
                132.0,
                h(x * 3.0),
            ];
            for (j, (&g, &w)) in row.iter().zip(&want).enumerate() {
                // Half math is within a few ulp (MSL spec, table 7.3); f16 has 10 mantissa bits.
                let tol = if j == 4 { w.abs() * 4.0 / 1024.0 } else { w.abs() / 1024.0 };
                assert!((g - w).abs() <= tol, "{level} lane {t} op {j}: got {g}, want {w}");
            }
            assert_eq!(wide[t], x, "{level} promote lane {t}");
            // 60000 * x overflows to +inf past x = 1.09, which saturates to u32::MAX.
            let prod = h(60000.0 * x);
            let sat = if prod.is_infinite() { u32::MAX } else { prod as u32 };
            assert_eq!(ints[t] as i32, sat as i32, "{level} sat lane {t}");
        }
    }
}

/// Every `v128` operation, on one thread: float lanes into `%fo`, integer lanes into `%io`.
const V128: &str = r#"
export kernel fn @vec(%a: ptr(device, f32, read), %b: ptr(device, i32, read), %fo: ptr(device, f32), %io: ptr(device, i32)) {
entry:
    %gid = gpu.thread_id.x
    %fa = v128.load %a
    %fb = v128.load %a, offset=16
    %s = v128.add.f32x4 %fa, %fb
    v128.store %fo, %s
    %m = v128.mul.f32x4 %fa, %fb
    v128.store %fo, %m, offset=16
    %f = v128.fma.f32x4 %fa, %fb, %fa
    v128.store %fo, %f, offset=32
    %k = f32.const 2.5
    %sp = v128.splat.f32x4 %k
    v128.store %fo, %sp, offset=48
    %r = v128.replace_lane.f32x4 %fa, %k, 2
    v128.store %fo, %r, offset=64
    %e = v128.extract_lane.f32x4 %fb, 3
    f32.store %fo, %e, offset=80
    %ra = v128.reduce_add.f32x4 %fb
    f32.store %fo, %ra, offset=84
    %rmin = v128.reduce_min.f32x4 %fb
    f32.store %fo, %rmin, offset=88
    %rmax = v128.reduce_max.f32x4 %fb
    f32.store %fo, %rmax, offset=92
    %zero = i32.const 0
    %c = i32.cmp.eq %gid, %zero
    %sel = v128.select %c, %m, %s
    v128.store %fo, %sel, offset=96
    %ia = v128.load %b
    %ib = v128.load %b, offset=16
    %ix = v128.load %b, offset=32
    %d = v128.sub.i32x4 %ib, %ia
    v128.store %io, %d
    %bm = v128.bitmask.i32x4 %ia
    i32.store %io, %bm, offset=16
    %mn = v128.reduce_min.i32x4.s %ia
    i32.store %io, %mn, offset=20
    %mx = v128.reduce_max.i32x4.u %ia
    i32.store %io, %mx, offset=24
    %h = v128.add.i16x8 %ia, %ib
    v128.store %io, %h, offset=32
    %bb = v128.add.i8x16 %ia, %ib
    v128.store %io, %bb, offset=48
    %sh = v128.shuffle %ia, %ib, [16, 17, 18, 19, 0, 1, 2, 3, 20, 21, 22, 23, 4, 5, 6, 7]
    v128.store %io, %sh, offset=64
    %sw = v128.swizzle %ib, %ix
    v128.store %io, %sw, offset=80
    %low = i32.const 65535
    %mask = v128.splat.i32x4 %low
    %bs = v128.bitselect %mask, %ia, %ib
    v128.store %io, %bs, offset=96
    %byte = v128.extract_lane.i8x16 %ia, 4
    %byte32 = i32.ext.s %byte
    i32.store %io, %byte32, offset=112
    %q = i64.const -3
    %qs = v128.splat.i64x2 %q
    %qa = v128.add.i64x2 %qs, %ib
    v128.store %io, %qa, offset=116
    %hm = v128.reduce_max.i16x8.s %ia
    %hm32 = i32.ext.s %hm
    i32.store %io, %hm32, offset=132
    ret
}
"#;

#[test]
fn v128_round_trips_through_text_and_bitcode() {
    let m = module(V128);
    let text = std::format!("{m}");
    for want in [
        "v128.fma.f32x4 %v",
        "v128.extract_lane.f32x4 %v",
        "v128.reduce_min.i32x4.s %v",
        "v128.reduce_max.i32x4.u %v",
        "v128.reduce_min.f32x4 %v",
        "v128.shuffle %v",
        "[16, 17, 18, 19, 0, 1, 2, 3, 20, 21, 22, 23, 4, 5, 6, 7]",
        "v128.bitselect %v",
        "v128.load %v",
    ] {
        assert!(text.contains(want), "missing `{want}`:\n{text}");
    }
    let again = obsidian_ir::parse_module(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert_eq!(std::format!("{again}"), text);
    let back = obsidian_ir::decode_bitcode(&obsidian_ir::encode_bitcode(&m)).unwrap();
    assert_eq!(std::format!("{back}"), text);
}

#[test]
fn v128_verifier_checks_lanes() {
    let bad = [
        ("%x = f32.const 1.0\n    %v = v128.splat.i32x4 %x", "takes a I32 lane value"),
        ("%x = i32.const 1\n    %v = v128.splat.i32x4 %x\n    %w = v128.fma.i32x4 %v, %v, %v", "needs float lanes"),
        ("%x = i32.const 1\n    %v = v128.add.i32x4 %x, %x", "operands must be v128"),
    ];
    for (body, want) in bad {
        let src = std::format!("module @k\n{HEADER}\nexport fn @f() {{\nentry:\n    {body}\n    ret\n}}\n");
        let m = obsidian_ir::parse_module(&src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        let errs = obsidian_ir::verify_module(&m).unwrap_err();
        assert!(errs.iter().any(|e| e.message.contains(want)), "{want}: {errs:?}");
    }
    for (body, want) in [
        ("%x = i32.const 1\n    %v = v128.splat.i32x4 %x\n    %e = v128.extract_lane.i32x4 %v, 4", "past 4 lanes"),
        ("%x = i32.const 1\n    %v = v128.splat.i32x4 %x\n    %e = v128.reduce_min.i32x4 %v", "need a sign"),
    ] {
        let src = std::format!("module @k\n{HEADER}\nexport fn @f() {{\nentry:\n    {body}\n    ret\n}}\n");
        let e = obsidian_ir::parse_module(&src).unwrap_err();
        assert!(std::format!("{e:?}").contains(want), "{want}: {e:?}");
    }
}

#[test]
fn v128_lowers_to_air_vectors() {
    let air = lower(V128);
    assert_has(
        &air.text(),
        &[
            "load <4 x i32>, <4 x i32> addrspace(1)*",
            ", align 4",
            "bitcast <4 x i32> %",
            "fadd <4 x float>",
            "call <4 x float> @air.fma.v4f32(<4 x float>",
            "shufflevector <4 x float>",
            "add <8 x i16>",
            "add <16 x i8>",
            "add <2 x i64>",
            "shufflevector <16 x i8>",
            "select i1 %",
            "extractelement <16 x i8>",
        ],
    );
}

#[test]
fn gpu_v128() {
    let fa = [1.0f32, 2.0, 3.0, 4.0];
    let fb = [5.0f32, 6.0, 7.5, 8.0];
    let ia = [1i32, -2, 3, -4];
    let ib = [10i32, 20, 30, 40];
    // Byte indices into ib: lane 1, lane 0, out of range (0x80 → 0), lane 3.
    let ix = [0x0706_0504i32, 0x0302_0100, 0x8080_8080u32 as i32, 0x0F0E_0D0C];
    let fl: Vec<String> = fa.iter().chain(&fb).map(|x| std::format!("{x}")).collect();
    let il: Vec<String> = ia.iter().chain(&ib).chain(&ix).map(|x| std::format!("{x}")).collect();
    for (lvl, air) in lower_both("v128", V128).iter().enumerate() {
        let Some(out) = gpu_run(
            air,
            "vec",
            1,
            1,
            &[&std::format!("buf:f32:{}", fl.join(",")), &std::format!("buf:i32:{}", il.join(",")), "zero:f32:28", "zero:i32:40"],
        ) else {
            return;
        };
        let level = ["-O0", "-O3"][lvl];
        let fo: Vec<f32> = values(&out[2]);
        let io: Vec<i32> = values(&out[3]);
        let lanes = |f: &dyn Fn(usize) -> f32| -> Vec<f32> { (0..4).map(f).collect() };
        let mut want_f = Vec::new();
        want_f.extend(lanes(&|i| fa[i] + fb[i]));
        want_f.extend(lanes(&|i| fa[i] * fb[i]));
        want_f.extend(lanes(&|i| fa[i].mul_add(fb[i], fa[i])));
        want_f.extend([2.5; 4]);
        want_f.extend([1.0, 2.0, 2.5, 4.0]);
        want_f.extend([8.0, 26.5, 5.0, 8.0]);
        want_f.extend(lanes(&|i| fa[i] * fb[i]));
        assert_eq!(fo, want_f, "{level} float lanes");

        // Integer results, computed on the bytes the way the lanes see them.
        let bytes = |v: &[i32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let words = |b: &[u8]| -> Vec<i32> { b.chunks(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect() };
        let (ba, bb) = (bytes(&ia), bytes(&ib));
        let h: Vec<u8> = ba
            .chunks(2)
            .zip(bb.chunks(2))
            .flat_map(|(x, y)| (i16::from_le_bytes([x[0], x[1]]).wrapping_add(i16::from_le_bytes([y[0], y[1]]))).to_le_bytes())
            .collect();
        let b8: Vec<u8> = ba.iter().zip(&bb).map(|(x, y)| x.wrapping_add(*y)).collect();
        let q: Vec<u8> = bb
            .chunks(8)
            .flat_map(|c| i64::from_le_bytes(c.try_into().unwrap()).wrapping_add(-3).to_le_bytes())
            .collect();
        let hmax = ba.chunks(2).map(|c| i16::from_le_bytes([c[0], c[1]])).max().unwrap();
        let mut want_i = Vec::new();
        want_i.extend((0..4).map(|i| ib[i] - ia[i]));
        want_i.push(0b1010);
        want_i.push(-4);
        want_i.push(-2);
        want_i.push(0);
        want_i.extend(words(&h));
        want_i.extend(words(&b8));
        want_i.extend([10, 1, 20, -2]);
        want_i.extend([20, 10, 0, 40]);
        want_i.extend([1, 65534, 3, 65532]);
        want_i.push(-2);
        want_i.extend(words(&q));
        want_i.push(i32::from(hmax));
        want_i.extend([0; 6]);
        assert_eq!(io, want_i, "{level} integer lanes");
    }
}

/// copysign, funnel shifts, add/sub with carry, hints, tail calls, quad operations and the
/// grid-size and quad-lane builtins. `thread_id.y` beside `group_size.x` makes Metal want
/// every grid-shaped builtin as `uint3`.

#[test]
fn gpu_bf16_and_version_gate() {
    let body = r#"
export kernel fn @bf16_k(%a: ptr(device, bf16, read), %out: ptr(device, bf16), %wide: ptr(device, f32)) {
entry:
    %i = gpu.thread_id.x
    %two = i32.const 2
    %off = i32.mul %i, %two
    %off64 = i64.ext.u %off
    %pa = ptr.add %a, %off64
    %x = bf16.load %pa
    %k = bf16.const 1.5
    %y = bf16.add %x, %k
    %z = bf16.fma %x, %y, %k
    %w = f32.promote %z
    %d = bf16.demote %w
    %po = ptr.add %out, %off64
    bf16.store %po, %d
    %four = i32.const 4
    %woff = i32.mul %i, %four
    %woff64 = i64.ext.u %woff
    %pw = ptr.add %wide, %woff64
    f32.store %pw, %w
    ret
}
"#;
    // Rejected on macOS 13 (AIR 2.5 / MSL 3.0).
    let m13 = module_for("target arch=air64, os=macos, abi=none, os_version=13.0\n", body);
    let err = lower_module(&m13, &AirOptions::default()).err().expect("bf16 accepted on macOS 13");
    assert!(err.msg.contains("bf16"), "{err}");

    // Works on macOS 14+ (AIR 2.6 / MSL 3.1) and round-trips through text + bitcode.
    let m14 = module_for("target arch=air64, os=macos, abi=none, os_version=14.0\n", body);
    let text = std::format!("{m14}");
    assert!(text.contains("bf16.const 1.5"), "{text}");
    let reparsed = obsidian_ir::parse_module(&text).unwrap();
    assert_eq!(std::format!("{reparsed}"), text);
    let bc = obsidian_ir::encode_bitcode(&m14);
    assert_eq!(std::format!("{}", obsidian_ir::decode_bitcode(&bc).unwrap()), text);

    let air = lower_module(&m14, &AirOptions::default()).unwrap();
    assert_has(&air.text(), &["bfloat", "0xR3FC0", "!\"bfloat\""]);
    llvm_check("bf16", &air);

    let xs = [1.0f32, 2.0, -3.0, 4.5];
    let bits: Vec<u16> = xs.iter().map(|&v| obsidian_ir::f32_to_bf16_bits(v)).collect();
    let Some(out) = gpu_run(&air, "bf16_k", 4, 4, &[&format!("buf:u16:{}", csv(&bits)), "zero:u16:4", "zero:f32:4"]) else {
        return;
    };
    let got_bits: Vec<u16> = values(&out[1]);
    let got_f32: Vec<f32> = values(&out[2]);
    for (k, &x) in xs.iter().enumerate() {
        let bf = |v: f32| obsidian_ir::bf16_bits_to_f32(obsidian_ir::f32_to_bf16_bits(v));
        let y = bf(x + 1.5);
        let z = bf(x * y + 1.5);
        assert_eq!(got_f32[k], z, "lane {k}");
        assert_eq!(got_bits[k], obsidian_ir::f32_to_bf16_bits(z), "bits lane {k}");
    }
}

#[test]
fn gpu_aligned_v128_narrow_vectors_and_multi_return() {
    let body = r#"
fn @split_sum(%a: v64, %b: v64) -> (f32, f32) {
entry:
    %s = v64.add.f32x2 %a, %b
    %x = v64.extract_lane.f32x2 %s, 0
    %y = v64.extract_lane.f32x2 %s, 1
    ret %x, %y
}

export kernel fn @vec_align_ret(%v4_in: ptr(device, f32, read), %v4_out: ptr(device, f32), %v2_in: ptr(device, f32, read), %h4_in: ptr(device, f16, read), %h4_out: ptr(device, f16), %h2_in: ptr(device, f16, read), %h2_out: ptr(device, f16), %pair_out: ptr(device, f32)) {
entry:
    %va = v128.load %v4_in, align=16
    %vb = v128.load %v4_in, offset=16, align=16
    %vs = v128.add.f32x4 %va, %vb
    v128.store %v4_out, %vs, align=16

    %a2 = v64.load %v2_in, align=8
    %b2 = v64.load %v2_in, offset=8, align=8
    %rx, %ry = call @split_sum(%a2, %b2) -> (f32, f32)
    f32.store %pair_out, %rx, align=4
    f32.store %pair_out, %ry, offset=4, align=4

    %ha = v64.load %h4_in, align=8
    %hb = v64.load %h4_in, offset=8, align=8
    %hs = v64.add.f16x4 %ha, %hb
    v64.store %h4_out, %hs, align=8

    %qa = v32.load %h2_in, align=4
    %qb = v32.load %h2_in, offset=4, align=4
    %qs = v32.mul.f16x2 %qa, %qb
    v32.store %h2_out, %qs, align=4
    ret
}
"#;
    let m = module(body);
    let text = std::format!("{m}");
    assert!(text.contains("align=16"), "{text}");
    assert_eq!(std::format!("{}", obsidian_ir::parse_module(&text).unwrap()), text);
    let bc = obsidian_ir::encode_bitcode(&m);
    assert_eq!(std::format!("{}", obsidian_ir::decode_bitcode(&bc).unwrap()), text);

    for air in lower_both("vec_align_ret", body).iter() {
        assert_has(&air.text(), &["align 16", "define { float, float } @split_sum", "<2 x float>", "<4 x half>", "<2 x half>"]);
        let Some(out) = gpu_run(
            air,
            "vec_align_ret",
            1,
            1,
            &[
                "buf:f32:1,2,3,4,10,20,30,40",
                "zero:f32:4",
                "buf:f32:5,6,7,8",
                "buf:f16:1,2,3,4,0.5,1.5,2.5,3.5",
                "zero:f16:4",
                "buf:f16:2,3,4,5",
                "zero:f16:2",
                "zero:f32:2",
            ],
        ) else {
            return;
        };
        assert_eq!(values::<f32>(&out[1]), [11.0, 22.0, 33.0, 44.0]);
        assert_eq!(values::<f32>(&out[4]), [1.5, 3.5, 5.5, 7.5]);
        assert_eq!(values::<f32>(&out[6]), [8.0, 15.0]);
        assert_eq!(values::<f32>(&out[7]), [12.0, 14.0]);
    }
}

