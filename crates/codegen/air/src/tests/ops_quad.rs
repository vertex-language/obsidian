use alloc::string::String;
use alloc::vec::Vec;

use crate::{lower_module, AirOptions};
use super::*;

const EASY: &str = r#"
fn @add1(%a: i32) -> i32 {
entry:
    %one = i32.const 1
    %r = i32.add %a, %one
    ret %r
}

fn @via_tail(%a: i32) -> i32 {
entry:
    tailcall @add1(%a)
}

export kernel fn @easy(%xs: ptr(device, f32, read), %ys: ptr(device, i32, read), %out: ptr(device, i32), %fout: ptr(device, f32)) {
entry:
    %i = gpu.thread_id.x
    %iy = gpu.thread_id.y
    %gs = gpu.group_size.x
    %four = i32.const 4
    %off = i32.mul %i, %four
    %off64 = i64.ext.u %off
    %px = ptr.add %xs, %off64
    mem.prefetch %px
    cpu.spin_hint
    %x = f32.load %px
    %py = ptr.add %ys, %off64
    %y = i32.load %py
    %c64 = i32.const 64
    %row = i32.mul %i, %c64
    %row64 = i64.ext.u %row
    %o = ptr.add %out, %row64
    %seven = i32.const 7
    %r0 = i32.fshl %y, %i, %seven
    i32.store %o, %r0
    %r1 = i32.fshr %y, %i, %seven
    i32.store %o, %r1, offset=4
    %r2 = i32.fshl %y, %i, %i
    i32.store %o, %r2, offset=8
    %one = i32.const 1
    %odd = i32.and %i, %one
    %cin = i32.cmp.ne %odd, %one
    %m1 = i32.const -1
    %r3, %c3 = i32.add.carry %y, %m1, %cin
    i32.store %o, %r3, offset=12
    %c3w = i32.ext.u %c3
    i32.store %o, %c3w, offset=16
    %r5, %b5 = i32.sub.borrow %i, %y, %cin
    i32.store %o, %r5, offset=20
    %b5w = i32.ext.u %b5
    i32.store %o, %b5w, offset=24
    %q = gpu.quad_lane_id
    i32.store %o, %q, offset=28
    %two = i32.const 2
    %three = i32.const 3
    %qs = i32.gpu.quad.shuffle %i, %one
    i32.store %o, %qs, offset=32
    %qx = i32.gpu.quad.shuffle.xor %i, %two
    i32.store %o, %qx, offset=36
    %qb = i32.gpu.quad.broadcast %i, %three
    i32.store %o, %qb, offset=40
    %grid = gpu.grid_size.x
    i32.store %o, %grid, offset=44
    i32.store %o, %iy, offset=48
    i32.store %o, %gs, offset=52
    %t = call @via_tail(%y)
    i32.store %o, %t, offset=56
    %y8 = i8.trunc %y
    %i8 = i8.trunc %i
    %three8 = i8.const 3
    %f8 = i8.fshl %y8, %i8, %three8
    %f8w = i32.ext.u %f8
    i32.store %o, %f8w, offset=60
    gpu.subgroup_barrier device
    %yf = f32.from_int.s %y
    %cs = f32.copysign %x, %yf
    %eight = i32.const 8
    %foff = i32.mul %i, %eight
    %foff64 = i64.ext.u %foff
    %of = ptr.add %fout, %foff64
    f32.store %of, %cs
    %xh = f16.demote %x
    %yh = f16.demote %yf
    %ch = f16.copysign %xh, %yh
    %cw = f32.promote %ch
    f32.store %of, %cw, offset=4
    ret
}
"#;

#[test]
fn easy_ops_lower_to_air() {
    let air = lower(EASY);
    let text = air.text();
    assert_has(
        &text,
        &[
            "@air.quad_shuffle.s.i32(i32",
            "@air.quad_shuffle_xor.s.i32(i32",
            "@air.quad_broadcast.s.i32(i32",
            "call void @air.simdgroup.barrier(i32 1, i32 1)",
            "!\"air.threads_per_grid\", !\"air.arg_type_name\", !\"uint3\"",
            "!\"air.threads_per_threadgroup\", !\"air.arg_type_name\", !\"uint3\"",
            "!\"air.thread_index_in_quadgroup\", !\"air.arg_type_name\", !\"uint\"",
            "bitcast float",
            "and i16",
        ],
    );
    assert!(!text.contains("prefetch") && !text.contains("tail call"), "{text}");
    let m = module(EASY);
    let printed = std::format!("{m}");
    for want in ["i32.fshl %v", "i32.add.carry %v", "i32.sub.borrow %v", "gpu.subgroup_barrier device", "i32.gpu.quad.shuffle.xor %v", "gpu.grid_size.x"] {
        assert!(printed.contains(want), "missing `{want}`:\n{printed}");
    }
    let again = obsidian_ir::parse_module(&printed).unwrap_or_else(|e| panic!("{e}\n{printed}"));
    assert_eq!(std::format!("{again}"), printed);
}

#[test]
fn gpu_easy_ops() {
    let xs: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.75).collect();
    let ys: Vec<i32> = (0..32u32).map(|i| i.wrapping_mul(0x9E37_79B9).rotate_left(i) as i32).collect();
    let xl: Vec<String> = xs.iter().map(|x| std::format!("{x}")).collect();
    let yl: Vec<String> = ys.iter().map(|y| std::format!("{y}")).collect();
    for (lvl, air) in lower_both("easy", EASY).iter().enumerate() {
        let Some(out) = gpu_run(
            air,
            "easy",
            32,
            32,
            &[&std::format!("buf:f32:{}", xl.join(",")), &std::format!("buf:i32:{}", yl.join(",")), "zero:i32:512", "zero:f32:64"],
        ) else {
            return;
        };
        let level = ["-O0", "-O3"][lvl];
        let io: Vec<i32> = values(&out[2]);
        let fo: Vec<f32> = values(&out[3]);
        for i in 0..32u32 {
            let y = ys[i as usize] as u32;
            let x = xs[i as usize];
            let fshl = |hi: u32, lo: u32, s: u32| if s % 32 == 0 { hi } else { (hi << (s % 32)) | (lo >> (32 - s % 32)) };
            let fshr = |hi: u32, lo: u32, s: u32| if s % 32 == 0 { lo } else { (lo >> (s % 32)) | (hi << (32 - s % 32)) };
            let cin = u32::from(i & 1 == 0);
            let (s1, c1) = y.overflowing_add(u32::MAX);
            let (r3, c2) = s1.overflowing_add(cin);
            let (d1, b1) = i.overflowing_sub(y);
            let (r5, b2) = d1.overflowing_sub(cin);
            let quad = i & !3;
            let (y8, i8) = (y as u8, i as u8);
            let f8 = (y8 << 3) | (i8 >> 5);
            let want: [u32; 16] = [
                fshl(y, i, 7),
                fshr(y, i, 7),
                fshl(y, i, i),
                r3,
                u32::from(c1 || c2),
                r5,
                u32::from(b1 || b2),
                i & 3,
                quad + 1,
                i ^ 2,
                quad + 3,
                32,
                0,
                32,
                y.wrapping_add(1),
                u32::from(f8),
            ];
            let got: Vec<u32> = io[i as usize * 16..i as usize * 16 + 16].iter().map(|&v| v as u32).collect();
            assert_eq!(got, want, "{level} lane {i}");
            let yf = ys[i as usize] as f32;
            assert_eq!(fo[i as usize * 2].to_bits(), x.copysign(yf).to_bits(), "{level} copysign f32 lane {i}");
            let h = obsidian_ir::f16_bits_to_f32(obsidian_ir::f32_to_f16_bits(x));
            assert_eq!(fo[i as usize * 2 + 1].to_bits(), h.copysign(yf).to_bits(), "{level} copysign f16 lane {i}");
        }
    }
}


#[test]
fn gpu_quad_ops_and_64bit_atomics() {
    let quad_body = r#"
export kernel fn @quads(%a: ptr(device, i32, read), %out: ptr(device, i32)) {
entry:
    %i = gpu.thread_id.x
    %four = i32.const 4
    %off = i32.mul %i, %four
    %off64 = i64.ext.u %off
    %pa = ptr.add %a, %off64
    %x = i32.load %pa
    %one = i32.const 1
    %u = i32.gpu.quad.shuffle.up %x, %one
    %d = i32.gpu.quad.shuffle.down %x, %one
    %zero = i32.const 0
    %pos = i32.cmp.sgt %x, %zero
    %bal = gpu.quad.ballot %pos
    %bal32 = i32.trunc %bal
    %any = gpu.quad.any %pos
    %any32 = i32.ext.u %any
    %all = gpu.quad.all %pos
    %all32 = i32.ext.u %all
    %sum = i32.gpu.quad.reduce.add %x
    %mn = i32.gpu.quad.reduce.min_s %x
    %mx = i32.gpu.quad.reduce.max_s %x
    %stride = i32.const 32
    %row = i32.mul %i, %stride
    %row64 = i64.ext.u %row
    %o = ptr.add %out, %row64
    i32.store %o, %u
    i32.store %o, %d, offset=4
    i32.store %o, %bal32, offset=8
    i32.store %o, %any32, offset=12
    i32.store %o, %all32, offset=16
    i32.store %o, %sum, offset=20
    i32.store %o, %mn, offset=24
    i32.store %o, %mx, offset=28
    ret
}
"#;
    // Note: quad_ballot / quad_any / quad_all / quad_sum / quad_min / quad_max require macOS 15 / AIR 2.7+.
    let m15 = module_for("target arch=air64, os=macos, abi=none, os_version=15.0\n", quad_body);
    let air = lower_module(&m15, &AirOptions::default()).unwrap();
    assert_has(
        &air.text(),
        &[
            "air.quad_shuffle_up.s.i32",
            "air.quad_shuffle_down.s.i32",
            "air.quad_ballot",
            "air.quad_any",
            "air.quad_all",
            "air.quad_sum.s.i32",
            "air.quad_min.s.i32",
            "air.quad_max.s.i32",
        ],
    );
    llvm_check("quads", &air);
    if let Some(out) = gpu_run(&air, "quads", 8, 8, &["buf:i32:1,-2,3,4,5,6,7,8", "zero:i32:64"]) {
        let got: Vec<i32> = values(&out[1]);
        // Quad 0: [1, -2, 3, 4] -> pos mask = 0b1101 = 13, any=1, all=0, sum=6, min=-2, max=4
        // lane 1 up(1) = lane 0 (1), lane 1 down(1) = lane 2 (3)
        assert_eq!(got[8..16], [1, 3, 13, 1, 0, 6, -2, 4]);
        // Quad 1: [5, 6, 7, 8] -> pos mask = 0b1111 = 15, any=1, all=1, sum=26, min=5, max=8
        // lane 5 (ql=1) up(1)=5, down(1)=7
        assert_eq!(got[40..48], [5, 7, 15, 1, 1, 26, 5, 8]);
    }

    // 64-bit device atomic min_u / max_u (AIR 2.6+ / Apple GPU family 9).
    let a64_body = r#"
export kernel fn @a64(%dst: ptr(device, i64)) {
entry:
    %i = gpu.thread_id.x
    %i64 = i64.ext.u %i
    %ten = i64.const 10
    %v = i64.add %i64, %ten
    %p1 = ptr.add %dst, 8
    %r0 = i64.atomic.rmw.min_u.relaxed %dst, %v
    %r1 = i64.atomic.rmw.max_u.relaxed %p1, %v
    ret
}
"#;
    let m14 = module_for("target arch=air64, os=macos, abi=none, os_version=14.0\n", a64_body);
    let air64 = lower_module(&m14, &AirOptions::default()).unwrap();
    assert_has(&air64.text(), &["air.atomic.global.min.u.i64", "air.atomic.global.max.u.i64"]);
    llvm_check("a64", &air64);
    // 64-bit atomic min/max requires Apple GPU family 9 (M3+); on M1/M2 (AGXMetal13_x)
    // metal-opt and metallib verify the AIR, and we only dispatch on Apple9+ hardware.
    if let Some(exe) = harness() {
        let dir = std::env::temp_dir().join(std::format!("obsidian-air-a64-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let lib = dir.join("a64.metallib");
        std::fs::write(&lib, air64.metallib()).unwrap();
        let out = std::process::Command::new(exe)
            .args([lib.to_str().unwrap(), "a64", "8", "8", "buf:u64:100,0"])
            .output()
            .unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        if out.status.success() {
            let lines: Vec<String> = String::from_utf8(out.stdout).unwrap().lines().map(String::from).collect();
            assert_eq!(values::<u64>(&lines[0]), [10, 17]);
        } else {
            let err = String::from_utf8_lossy(&out.stderr);
            assert!(err.contains("Unsupported") || err.contains("no Metal device"), "unexpected a64 failure: {err}");
        }
    }
}

