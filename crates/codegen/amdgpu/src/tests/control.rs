//! Kernels for control flow, arithmetic and memory, run in the simulator and compared with
//! the same computation in Rust.

use super::sim::{run, Arg, Memory};
use super::*;

/// Runs a kernel with one output buffer of `n` u32s (filled with 0xffffffff first) plus
/// `extra` arguments after it; returns the output.
fn run_out(src: &str, n: usize, extra: &[Arg], groups: [u32; 3], size: [u32; 3]) -> Vec<u32> {
    let outs = each_cpu(|_| run_once(src, n, extra, groups, size));
    assert!(outs.iter().all(|o| *o == outs[0]), "the processors disagree");
    outs.into_iter().next().unwrap()
}

fn run_once(src: &str, n: usize, extra: &[Arg], groups: [u32; 3], size: [u32; 3]) -> Vec<u32> {
    let l = lower(src);
    if std::env::var("OBSIDIAN_AMDGPU_SHOW").is_ok() {
        std::eprintln!("{}", l.asm);
    }
    let mut mem = Memory::new();
    let out = mem.alloc(u32s(&alloc::vec![u32::MAX; n]));
    let mut args = alloc::vec![Arg::Buffer(out)];
    args.extend_from_slice(extra);
    run(&l, "k", &args, groups, size, &mut mem).unwrap_or_else(|e| panic!("{e}\n{}", l.asm));
    read_u32s(mem.get(out))
}

const STORE_AT_I: &str = "
    %i64 = i64.ext.u %i
    %four = i64.const 4
    %off = i64.mul %i64, %four
    %p = ptr.add %out, %off
";

fn divergent_if_else_with_a_phi_src() -> String {
    format!(
        "
export kernel fn @k(%out: ptr(device, i32), %n: i32) {{
entry:
    %i = gpu.thread_id.x
    %c = i32.cmp.ult %i, %n
    br_if %c, then, else
then:
    %three = i32.const 3
    %a = i32.mul %i, %three
    br join(%a)
else:
    %k = i32.const 1000
    %b = i32.add %i, %k
    br join(%b)
join(%r: i32):
{STORE_AT_I}
    i32.store %p, %r
    ret
}}
"
    )
}

#[test]
fn divergent_if_else_with_a_phi() {
    let src = divergent_if_else_with_a_phi_src();
    let out = run_out(&src, 64, &[Arg::U32(21)], [2, 1, 1], [32, 1, 1]);
    for (i, &x) in out.iter().enumerate() {
        let i = i as u32;
        assert_eq!(x, if i < 21 { i * 3 } else { i + 1000 }, "out[{i}]");
    }
}

fn nested_divergent_ifs_src() -> String {
    format!(
        "
export kernel fn @k(%out: ptr(device, i32)) {{
entry:
    %i = gpu.thread_id.x
    %one = i32.const 1
    %zero = i32.const 0
    %bit = i32.and %i, %one
    %even = i32.cmp.eq %bit, %zero
    br_if %even, a, join(%zero)
a:
    %sixteen = i32.const 16
    %small = i32.cmp.ult %i, %sixteen
    br_if %small, b, ajoin(%one)
b:
    %eleven = i32.const 11
    br ajoin(%eleven)
ajoin(%x: i32):
    br join(%x)
join(%r: i32):
{STORE_AT_I}
    i32.store %p, %r
    ret
}}
"
    )
}

#[test]
fn nested_divergent_ifs() {
    let src = nested_divergent_ifs_src();
    let out = run_out(&src, 64, &[], [1, 1, 1], [64, 1, 1]);
    for (i, &x) in out.iter().enumerate() {
        let want = if i % 2 != 0 { 0 } else if i < 16 { 11 } else { 1 };
        assert_eq!(x, want, "out[{i}]");
    }
}

fn uniform_loop_sums_a_row_src() -> String {
    String::from("
export kernel fn @k(%out: ptr(device, i32), %in: ptr(device, i32, read), %m: i32) {
entry:
    %i = gpu.thread_id.x
    %zero = i32.const 0
    br loop(%zero, %zero)
loop(%j: i32, %acc: i32):
    %base = i32.mul %i, %m
    %idx = i32.add %base, %j
    %idx64 = i64.ext.u %idx
    %four = i64.const 4
    %off = i64.mul %idx64, %four
    %p = ptr.add %in, %off
    %x = i32.load %p
    %acc2 = i32.add %acc, %x
    %one = i32.const 1
    %j2 = i32.add %j, %one
    %more = i32.cmp.ult %j2, %m
    br_if %more, loop(%j2, %acc2), done
done:
    %i64 = i64.ext.u %i
    %four2 = i64.const 4
    %o = i64.mul %i64, %four2
    %q = ptr.add %out, %o
    i32.store %q, %acc2
    ret
}
")
}

#[test]
fn uniform_loop_sums_a_row() {
    each_cpu(|_| sum_rows());
}

fn sum_rows() {
    let src = uniform_loop_sums_a_row_src();
    let src = src.as_str();
    let (n, m) = (48usize, 5usize);
    let input: Vec<u32> = (0..n * m).map(|k| (k * 7 % 13) as u32).collect();
    let l = lower(src);
    if std::env::var("OBSIDIAN_AMDGPU_SHOW").is_ok() {
        std::eprintln!("{}", l.asm);
    }
    let mut mem = Memory::new();
    let out = mem.alloc(u32s(&alloc::vec![0; n]));
    let inp = mem.alloc(u32s(&input));
    run(&l, "k", &[Arg::Buffer(out), Arg::Buffer(inp), Arg::U32(m as u32)], [3, 1, 1], [16, 1, 1], &mut mem).unwrap_or_else(|e| panic!("{e}\n{}", l.asm));
    let got = read_u32s(mem.get(out));
    for i in 0..n {
        let want: u32 = input[i * m..(i + 1) * m].iter().sum();
        assert_eq!(got[i], want, "out[{i}]");
    }
}

fn uniform_branch_on_an_argument_src() -> String {
    format!(
        "
export kernel fn @k(%out: ptr(device, i32), %mode: i32, %k: i32) {{
entry:
    %i = gpu.thread_id.x
    %two = i32.const 2
    %big = i32.cmp.sgt %mode, %two
    br_if %big, a, b
a:
    %x = i32.mul %k, %mode
    br join(%x)
b:
    %y = i32.sub %k, %mode
    br join(%y)
join(%u: i32):
    %r = i32.add %u, %i
{STORE_AT_I}
    i32.store %p, %r
    ret
}}
"
    )
}

#[test]
fn uniform_branch_on_an_argument() {
    let src = uniform_branch_on_an_argument_src();
    for (mode, k) in [(5u32, 7u32), (1, 7), (-3i32 as u32, 10)] {
        let out = run_out(&src, 32, &[Arg::U32(mode), Arg::U32(k)], [1, 1, 1], [32, 1, 1]);
        let u = if (mode as i32) > 2 { k.wrapping_mul(mode) } else { k.wrapping_sub(mode) };
        for (i, &x) in out.iter().enumerate() {
            assert_eq!(x, u.wrapping_add(i as u32), "mode {mode}: out[{i}]");
        }
    }
}

fn selects_conversions_and_wide_integers_src() -> String {
    format!(
        "
export kernel fn @k(%out: ptr(device, i32), %n: i32, %s: i64) {{
entry:
    %i = gpu.thread_id.x
    %c = i32.cmp.ult %i, %n
    %sq = i32.mul %i, %i
    %zero = i32.const 0
    %neg = i32.sub %zero, %i
    %sel = i32.select %c, %sq, %neg
    %f = f32.from_int.u %i
    %half = f32.const 0.5
    %h = f32.mul %f, %half
    %hi = i32.from_float.trunc_s %h
    %w = i64.ext.s %sel
    %ws = i64.mul %w, %s
    %sh = i64.const 3
    %wt = i64.shr.s %ws, %sh
    %lo = i32.trunc %wt
    %m = i32.max.s %lo, %hi
    %t = i32.xor %m, %sel
{STORE_AT_I}
    i32.store %p, %t
    ret
}}
"
    )
}

#[test]
fn selects_conversions_and_wide_integers() {
    let src = selects_conversions_and_wide_integers_src();
    let s = -123_456_789_012i64;
    let out = run_out(&src, 32, &[Arg::U32(20), Arg::U64(s as u64)], [1, 1, 1], [32, 1, 1]);
    for (i, &x) in out.iter().enumerate() {
        let i = i as i32;
        let sel = if (i as u32) < 20 { i.wrapping_mul(i) } else { -i };
        let hi = (i as f32 * 0.5) as i32;
        let lo = ((sel as i64).wrapping_mul(s) >> 3) as i32;
        assert_eq!(x as i32, lo.max(hi) ^ sel, "out[{i}]");
    }
}

fn narrow_loads_and_stores_src() -> String {
    String::from("
export kernel fn @k(%out: ptr(device, i8), %in: ptr(device, i16, read)) {
entry:
    %i = gpu.thread_id.x
    %i64 = i64.ext.u %i
    %two = i64.const 2
    %off = i64.mul %i64, %two
    %p = ptr.add %in, %off
    %x = i32.load.ext_s16 %p
    %k = i32.const 3
    %y = i32.add %x, %k
    %b = i8.trunc %y
    %q = ptr.add %out, %i64
    i8.store %q, %b
    ret
}
")
}

#[test]
fn narrow_loads_and_stores() {
    each_cpu(|_| load_and_store_narrow());
}

fn load_and_store_narrow() {
    let src = narrow_loads_and_stores_src();
    let src = src.as_str();
    let l = lower(src);
    let input: Vec<i16> = (0..40).map(|k| (k * 997 - 20000) as i16).collect();
    let mut mem = Memory::new();
    let out = mem.alloc(alloc::vec![0xee; 64]);
    let inp = mem.alloc(input.iter().flat_map(|x| x.to_le_bytes()).collect());
    run(&l, "k", &[Arg::Buffer(out), Arg::Buffer(inp)], [1, 1, 1], [40, 1, 1], &mut mem).unwrap_or_else(|e| panic!("{e}\n{}", l.asm));
    let got = mem.get(out);
    for i in 0..64 {
        let want = if i < 40 { (input[i] as i32 + 3) as u8 } else { 0xee };
        assert_eq!(got[i], want, "out[{i}]");
    }
}

fn two_dimensional_ids_src() -> String {
    String::from("
export kernel fn @k(%out: ptr(device, i32), %width: i32) {
entry:
    %x = gpu.thread_id.x
    %y = gpu.thread_id.y
    %lx = gpu.local_id.x
    %ly = gpu.local_id.y
    %li = gpu.local_index
    %row = i32.mul %y, %width
    %i = i32.add %row, %x
    %k = i32.const 1000
    %a = i32.mul %ly, %k
    %b = i32.add %a, %lx
    %sh = i32.const 16
    %c = i32.shl %li, %sh
    %v = i32.or %b, %c
    %i64 = i64.ext.u %i
    %four = i64.const 4
    %off = i64.mul %i64, %four
    %p = ptr.add %out, %off
    i32.store %p, %v
    ret
}
")
}

#[test]
fn two_dimensional_ids() {
    let src = two_dimensional_ids_src();
    let src = src.as_str();
    // 3 x 2 groups of 8 x 4 threads: a 24 x 8 grid.
    let (w, h) = (24usize, 8usize);
    let out = run_out(src, w * h, &[Arg::U32(w as u32)], [3, 2, 1], [8, 4, 1]);
    for y in 0..h {
        for x in 0..w {
            let (lx, ly) = (x % 8, y % 4);
            let li = ly * 8 + lx;
            assert_eq!(out[y * w + x], (ly * 1000 + lx + (li << 16)) as u32, "({x}, {y})");
        }
    }
}

fn boolean_phi_at_a_divergent_join_src() -> String {
    format!(
        "
export kernel fn @k(%out: ptr(device, i32), %n: i32) {{
entry:
    %i = gpu.thread_id.x
    %c = i32.cmp.ult %i, %n
    br_if %c, then, else
then:
    %five = i32.const 5
    %t = i32.cmp.ugt %i, %five
    br join(%t)
else:
    %three = i32.const 3
    %bit = i32.and %i, %three
    %zero = i32.const 0
    %e = i32.cmp.eq %bit, %zero
    br join(%e)
join(%b: i1):
    %one = i32.const 1
    %two = i32.const 2
    %r = i32.select %b, %one, %two
{STORE_AT_I}
    i32.store %p, %r
    ret
}}
"
    )
}

#[test]
fn boolean_phi_at_a_divergent_join() {
    let src = boolean_phi_at_a_divergent_join_src();
    let out = run_out(&src, 32, &[Arg::U32(12)], [1, 1, 1], [32, 1, 1]);
    for (i, &x) in out.iter().enumerate() {
        let b = if i < 12 { i > 5 } else { i % 4 == 0 };
        assert_eq!(x, if b { 1 } else { 2 }, "out[{i}]");
    }
}

/// Every kernel above, for the tests that check all of them.
pub(super) fn sources() -> Vec<String> {
    alloc::vec![divergent_if_else_with_a_phi_src(), nested_divergent_ifs_src(), uniform_branch_on_an_argument_src(), selects_conversions_and_wide_integers_src(), boolean_phi_at_a_divergent_join_src(), uniform_loop_sums_a_row_src(), narrow_loads_and_stores_src(), two_dimensional_ids_src()]
}
