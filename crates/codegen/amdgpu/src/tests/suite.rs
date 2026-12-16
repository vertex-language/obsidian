//! The shared GPU test suite (the kernels the NVPTX and AIR backends run on hardware), and
//! kernels for what is AMD's own in it: memory spaces, ordering, traps, every wave operation.

use alloc::vec;

use super::sim::{run, Arg, Memory};
use super::*;

/// What a kernel is given: a buffer of bytes (read back after), or another argument.
#[derive(Clone)]
pub(super) enum In {
    Buf(Vec<u8>),
    Val(Arg),
}

pub(super) fn zeros(dwords: usize) -> In {
    In::Buf(vec![0; 4 * dwords])
}

pub(super) fn floats(xs: &[f32]) -> In {
    In::Buf(f32s(xs))
}

fn ints(xs: &[u32]) -> In {
    In::Buf(u32s(xs))
}

pub(super) fn val(x: u32) -> In {
    In::Val(Arg::U32(x))
}

/// Checks and runs kernel `name` over `grid` threads in groups of `size`, compiled for each
/// processor; the buffers after, which must be the same.
pub(super) fn try_exec(src: &str, name: &str, args: &[In], grid: [u32; 3], size: [u32; 3]) -> Result<Vec<Vec<u8>>, String> {
    agree(src, false, name, args, grid, size)
}

fn agree(src: &str, fast: bool, name: &str, args: &[In], grid: [u32; 3], size: [u32; 3]) -> Result<Vec<Vec<u8>>, String> {
    let outs = each_cpu(|cpu| try_run(&lower_with(src, fast), name, args, grid, size).map_err(|e| format!("{cpu}: {e}")));
    let outs = outs.into_iter().collect::<Result<Vec<_>, _>>()?;
    assert!(outs.iter().all(|o| *o == outs[0]), "the processors disagree on `{name}`");
    Ok(outs.into_iter().next().unwrap())
}

pub(super) fn try_run(l: &crate::Lowered, name: &str, args: &[In], grid: [u32; 3], size: [u32; 3]) -> Result<Vec<Vec<u8>>, String> {
    if std::env::var("OBSIDIAN_AMDGPU_SHOW").is_ok() {
        std::eprintln!("{}", l.asm);
    }
    let k = l.object.kernels.iter().find(|k| k.meta.name == name).expect("kernel");
    let errs = check::check(&sim::program(l, name)?, &k.descriptor, &k.meta);
    if !errs.is_empty() {
        return Err(format!("{}\n{}", errs.join("\n"), l.asm));
    }
    let mut mem = Memory::new();
    let mut bufs = Vec::new();
    let args: Vec<Arg> = args
        .iter()
        .map(|a| match a {
            In::Buf(b) => {
                bufs.push(mem.alloc(b.clone()));
                Arg::Buffer(*bufs.last().unwrap())
            }
            In::Val(v) => *v,
        })
        .collect();
    let groups = [0, 1, 2].map(|d| grid[d] / size[d]);
    run(l, name, &args, groups, size, &mut mem).map_err(|e| format!("{e}\n{}", l.asm))?;
    Ok(bufs.iter().map(|&b| mem.get(b).to_vec()).collect())
}

pub(super) fn exec(src: &str, name: &str, args: &[In], grid: [u32; 3], size: [u32; 3]) -> Vec<Vec<u8>> {
    try_exec(src, name, args, grid, size).unwrap_or_else(|e| panic!("{e}"))
}

/// [`exec`] with or without the fast-math option.
pub(super) fn exec_with(src: &str, fast: bool, name: &str, args: &[In], grid: [u32; 3], size: [u32; 3]) -> Vec<Vec<u8>> {
    agree(src, fast, name, args, grid, size).unwrap_or_else(|e| panic!("{e}"))
}

pub(super) fn line(n: u32) -> [u32; 3] {
    [n, 1, 1]
}

/// A kernel file without its `module` and `target` lines.
pub(super) fn body(text: &str) -> String {
    text.lines().filter(|l| !l.starts_with("module ") && !l.starts_with("target ")).collect::<Vec<_>>().join("\n")
}

const SUM: &str = include_str!("../../../nvptx/tests_data/sum.obs");

/// A loop, device calls, a stack slot.
#[test]
fn loops_device_calls_and_stack_slots() {
    let out = exec(SUM, "sum", &[zeros(4), val(4)], line(4), line(4));
    assert_eq!(read_f32s(&out[0]), [3.0; 4]);
    let out = exec(SUM, "sum", &[zeros(100), val(9)], line(100), line(50));
    assert_eq!(read_f32s(&out[0]), [18.0; 100]);
}

const SHIFT: &str = r#"
global @tile: [256 x i8], align=4, space(group)

export kernel max_threads(64) fn @shift(%a: ptr(device, f32, read), %out: ptr(device, f32)) {
entry:
    %tid = gpu.thread_id.x
    %lid = gpu.local_id.x
    %four = i32.const 4
    %off = i32.mul %tid, %four
    %off64 = i64.ext.u %off
    %p = ptr.add %a, %off64
    %x = f32.load %p
    %loff = i32.mul %lid, %four
    %loff64 = i64.ext.u %loff
    %t = ptr.sym @tile
    %tp = ptr.add %t, %loff64
    f32.store %tp, %x
    gpu.barrier group
    %one = i32.const 1
    %nl = i32.xor %lid, %one
    %noff = i32.mul %nl, %four
    %noff64 = i64.ext.u %noff
    %np = ptr.add %t, %noff64
    %y = f32.load %np
    %s = f32.gpu.reduce.add %x
    %r = f32.add %y, %s
    %q = ptr.add %out, %off64
    f32.store %q, %r
    ret
}
"#;

#[test]
fn group_memory_barrier_and_subgroup_sum() {
    let out = exec(SHIFT, "shift", &[floats(&[1.0, 2.0, 3.0, 4.0]), zeros(4)], line(4), line(4));
    assert_eq!(read_f32s(&out[1]), [12.0, 11.0, 14.0, 13.0]);
    // (Two waves in wave32, one in wave64.)
    let a: Vec<f32> = (0..64).map(|i| i as f32).collect();
    let out = exec(SHIFT, "shift", &[floats(&a), zeros(64)], line(64), line(64));
    for (i, g) in read_f32s(&out[1]).iter().enumerate() {
        let wave = (i / lanes()) * lanes();
        let sum: f32 = (wave..wave + lanes()).map(|k| k as f32).sum();
        assert_eq!(*g, (i ^ 1) as f32 + sum, "lane {i}");
    }
}

const COUNT: &str = r#"
export kernel fn @count(%bins: ptr(device, i32), %flag: ptr(device, i32), %wide: ptr(device, i64), %f: ptr(device, f32)) {
entry:
    %i = gpu.thread_id.x
    %three = i32.const 3
    %b = i32.and %i, %three
    %four = i32.const 4
    %boff = i32.mul %b, %four
    %boff64 = i64.ext.u %boff
    %bp = ptr.add %bins, %boff64
    %one = i32.const 1
    %old = i32.atomic.rmw.add.relaxed %bp, %one
    %zero = i32.const 0
    %prev, %ok = i32.atomic.cas.relaxed %flag, %zero, %one
    %i64 = i64.ext.u %i
    %o = i64.atomic.rmw.add.seqcst %wide, %i64
    %mx = i32.atomic.rmw.max_u.acqrel %flag, %i
    %fi = f32.from_int.u %i
    %of = f32.atomic.rmw.add.relaxed %f, %fi
    ret
}
"#;

#[test]
fn atomics() {
    let out = exec(COUNT, "count", &[zeros(4), zeros(1), zeros(2), zeros(1)], line(64), line(32));
    assert_eq!(read_u32s(&out[0]), [16; 4]);
    assert_eq!(read_u32s(&out[1]), [63]);
    assert_eq!(read_u32s(&out[2]), [2016, 0]);
    assert_eq!(read_f32s(&out[3]), [2016.0]);
}

mod expect {
    #![allow(dead_code, clippy::all)]
    use super::*;
    include!("../../../../gpu/tests_data/expect.rs");

    pub fn warp(ints: &[i32], floats: &[f32], g: usize) -> Vec<String> {
        check_warp(ints, floats, g)
    }
}

const WARP: &str = include_str!("../../../../gpu/tests_data/warp.obs");

#[test]
fn wave_operations_on_whole_and_partial_waves() {
    for g in [32usize, 20, 1] {
        let out = exec(WARP, "warp", &[zeros(g * 8), zeros(g * 2)], line(g as u32), line(g as u32));
        let xs: Vec<i32> = read_u32s(&out[0]).iter().map(|&x| x as i32).collect();
        let bad = expect::warp(&xs, &read_f32s(&out[1]), g);
        assert!(bad.is_empty(), "{g} threads:\n{}", bad.join("\n"));
    }
}

const REV: &str = r#"
global @pad: [20 x i8], align=4, space(group)

export kernel fn @rev(%a: ptr(device, f32, read), %out: ptr(device, f32), %t: ptr(group, f32)) {
entry:
    %lid = gpu.local_id.x
    %n = gpu.group_size.x
    %pad = ptr.sym @pad
    %minus = i32.const -1
    i32.store %pad, %minus, offset=16
    %four = i32.const 4
    %off = i32.mul %lid, %four
    %off64 = i64.ext.u %off
    %p = ptr.add %a, %off64
    %x = f32.load %p
    %tp = ptr.add %t, %off64
    f32.store %tp, %x
    gpu.barrier group
    %one = i32.const 1
    %last = i32.sub %n, %one
    %r = i32.sub %last, %lid
    %roff = i32.mul %r, %four
    %roff64 = i64.ext.u %roff
    %rp = ptr.add %t, %roff64
    %y = f32.load %rp
    %q = ptr.add %out, %off64
    f32.store %q, %y
    ret
}
"#;

#[test]
fn dynamic_group_memory() {
    let a: Vec<f32> = (0..128).map(|i| i as f32).collect();
    let out = exec(REV, "rev", &[floats(&a), zeros(128), In::Val(Arg::Group(512))], line(128), line(128));
    let want: Vec<f32> = (0..128).rev().map(|i| i as f32).collect();
    assert_eq!(read_f32s(&out[1]), want);
    assert_eq!(lower(REV).object.kernels[0].meta.group_segment_fixed_size, 32);
}

const PICK: &str = r#"
fn @pick(%p: ptr) -> f32 {
entry:
    %v = f32.load %p
    ret %v
}

fn @choose(%c: i1, %a: ptr, %b: ptr) -> ptr {
entry:
    br_if %c, x(%a), x(%b)
x(%p: ptr):
    ret %p
}

global @tile: [64 x i8], align=4, space(group)

export kernel fn @k(%out: ptr(device, f32)) {
entry:
    %slot = stack.slot size=8, align=4
    %nine = f32.const 9.0
    f32.store %slot, %nine, offset=4
    %t = ptr.sym @tile
    %seven = f32.const 7.0
    f32.store %t, %seven
    gpu.barrier group
    %a = call @pick(%out)
    %b = call @pick(%t)
    %c4 = i64.const 4
    %s4 = ptr.add %slot, %c4
    %c = call @pick(%s4)
    %s = f32.add %a, %b
    %s2 = f32.add %s, %c
    %i = gpu.thread_id.x
    %one = i32.const 1
    %bit = i32.and %i, %one
    %odd = i32.cmp.eq %bit, %one
    %q = call @choose(%odd, %s4, %t) -> ptr
    %d = call @pick(%q)
    %e = f32.add %s2, %d
    %three = i32.const 2
    %oi = i32.shl %i, %three
    %oi64 = i64.ext.u %oi
    %o = ptr.add %out, %oi64
    f32.store %o, %e, offset=4
    ret
}
"#;

#[test]
fn spaces_meet_as_generic_pointers() {
    let out = exec(PICK, "k", &[floats(&[5.0, 0.0, 0.0])], line(2), line(2));
    assert_eq!(read_f32s(&out[0]), [5.0, 28.0, 30.0]);
}

const PAIRS: &str = r#"
fn @split(%x: i32) -> (i8, i32) {
entry:
    %t = i8.trunc %x
    %one = i32.const 1
    %y = i32.add %x, %one
    ret %t, %y
}

fn @wide(%x: i32) -> (i32, i64) {
entry:
    %w = i64.ext.s %x
    %a, %b = call @split(%x) -> (i8, i32)
    ret %b, %w
}

export kernel fn @pairs(%out: ptr(device, i64)) {
entry:
    %tid = gpu.thread_id.x
    %a, %b = call @wide(%tid) -> (i32, i64)
    %c = i64.ext.s %a
    %s = i64.add %c, %b
    %eight = i64.const 8
    %t64 = i64.ext.u %tid
    %off = i64.mul %t64, %eight
    %p = ptr.add %out, %off
    i64.store %p, %s
    ret
}
"#;

#[test]
fn functions_with_two_results() {
    let out = exec(PAIRS, "pairs", &[zeros(80)], line(40), line(40));
    let want: Vec<u32> = (0..40).flat_map(|i| [2 * i + 1, 0]).collect();
    assert_eq!(read_u32s(&out[0]), want);
}

const AIR: [&str; 8] = [
    include_str!("../../../air/tests_data/kernels/01_vector_add.obs"),
    include_str!("../../../air/tests_data/kernels/02_saxpy.obs"),
    include_str!("../../../air/tests_data/kernels/03_reduce_sum.obs"),
    include_str!("../../../air/tests_data/kernels/04_prefix_scan.obs"),
    include_str!("../../../air/tests_data/kernels/05_dot_product.obs"),
    include_str!("../../../air/tests_data/kernels/06_histogram.obs"),
    include_str!("../../../air/tests_data/kernels/07_matmul_naive.obs"),
    include_str!("../../../air/tests_data/kernels/08_transpose_tiled.obs"),
];

/// AIR's golden kernels, unchanged, with the results the Metal and CUDA tests expect. The last
/// two (softmax, `half` vectors) are in [`arith`].
#[test]
fn air_golden_kernels() {
    let k = |i: usize| body(AIR[i - 1]);
    let a8: Vec<f32> = (1..=8).map(|i| i as f32).collect();
    let b8: Vec<f32> = a8.iter().map(|x| 10.0 * x).collect();
    let out = exec(&k(1), "vector_add", &[floats(&a8), floats(&b8), zeros(8), val(6)], line(8), line(8));
    assert_eq!(read_f32s(&out[2]), [11.0, 22.0, 33.0, 44.0, 55.0, 66.0, 0.0, 0.0]);

    let args = [floats(&a8[..4]), floats(&b8[..4]), val(3.0f32.to_bits()), val(4)];
    let out = exec(&k(2), "saxpy", &args, line(4), line(4));
    assert_eq!(read_f32s(&out[1]), [13.0, 26.0, 39.0, 52.0]);

    let a: Vec<f32> = (0..64).map(|i| i as f32).collect();
    let out = exec(&k(3), "reduce_sum", &[floats(&a), zeros(2)], line(64), line(32));
    assert_eq!(read_f32s(&out[1]), [496.0, 1520.0]);

    for n in [8u32, 32] {
        let xs: Vec<u32> = (1..=n).collect();
        let out = exec(&k(4), "prefix_scan", &[ints(&xs), zeros(n as usize), zeros(n as usize)], line(n), line(n));
        let incl: Vec<u32> = xs.iter().scan(0, |s, x| { *s += x; Some(*s) }).collect();
        let excl: Vec<u32> = incl.iter().zip(&xs).map(|(s, x)| s - x).collect();
        assert_eq!(read_u32s(&out[1]), incl);
        assert_eq!(read_u32s(&out[2]), excl);
    }

    let out = exec(&k(5), "dot_product", &[floats(&a), floats(&[2.0; 64]), zeros(1)], line(64), line(64));
    assert_eq!(read_f32s(&out[2]), [4032.0]);

    let out = exec(&k(6), "histogram", &[ints(&[0, 1, 1, 2, 2, 2, 7, 7]), zeros(8), val(8)], line(8), line(8));
    assert_eq!(read_u32s(&out[1]), [1, 2, 3, 0, 0, 0, 0, 2]);

    // 6x6 in a grid of 8x8 threads: the edge threads do nothing.
    let n = 6usize;
    let ma: Vec<f32> = (0..n * n).map(|i| (i % 7) as f32 - 3.0).collect();
    let mb: Vec<f32> = (0..n * n).map(|i| (i % 5) as f32 * 0.5).collect();
    let out = exec(&k(7), "matmul", &[floats(&ma), floats(&mb), zeros(n * n), val(n as u32)], [8, 8, 1], [4, 4, 1]);
    let want: Vec<f32> = (0..n * n).map(|i| (0..n).fold(0f32, |acc, k| ma[i / n * n + k].mul_add(mb[k * n + i % n], acc))).collect();
    assert_eq!(read_f32s(&out[2]), want);

    // See the NVPTX tests for what this one computes.
    let w = 16usize;
    let m: Vec<f32> = (0..w * w).map(|i| i as f32).collect();
    let out = exec(&k(8), "transpose", &[floats(&m), zeros(w * w), val(w as u32)], [16, 16, 1], [8, 8, 1]);
    let got = read_f32s(&out[1]);
    for gy in 0..w {
        for gx in 0..w {
            let (lx, ly) = (gx % 8, gy % 8);
            let (x0, y0) = (gx - lx, gy - ly);
            assert_eq!(got[gx * w + gy], m[(y0 + lx) * w + x0 + ly], "thread ({gx}, {gy})");
        }
    }
}

// ---- wave operations, each against its definition ---------------------------------------

/// One result of an operation per thread, over the threads `%x` picks: `op` in a block only
/// part of the wave runs, so that the other lanes' registers are there to be spoilt.
fn wave_kernel(ops: &[String]) -> String {
    let n = ops.len();
    let mut s = format!(
        "
export kernel fn @k(%in: ptr(device, i32, read), %out: ptr(device, i32), %k: i32) {{
entry:
    %i = gpu.thread_id.x
    %row = i32.const {stride}
    %r = i32.mul %i, %row
    %r64 = i64.ext.u %r
    %o = ptr.add %out, %r64
    %eight = i32.const 8
    %ii = i32.mul %i, %eight
    %ii64 = i64.ext.u %ii
    %pi = ptr.add %in, %ii64
    %x = i32.load %pi
    %on = i32.load %pi, offset=4
    %keep = i32.mul %x, %x
    %fx = f32.from_int.s %x
    %one = i32.const 1
    %odd = i32.and %x, %one
    %c = i32.cmp.ne %odd, %one
    %zero = i32.const 0
    %go = i32.cmp.ne %on, %zero
    br_if %go, body, done
body:
",
        stride = 4 * (n + 1)
    );
    for (k, op) in ops.iter().enumerate() {
        s.push_str(&op.replace('#', &format!("{k}")));
        s.push_str(&format!("\n    i32.store %o, %r{k}, offset={}\n", 4 * k));
    }
    s.push_str(&format!("    br done\ndone:\n    i32.store %o, %keep, offset={}\n    ret\n}}\n", 4 * n));
    s
}

#[test]
fn every_wave_operation() {
    let int = |name: &str| format!("    %r# = i32.gpu.{name}");
    let float = |name: &str| format!("    %f# = f32.gpu.{name} %fx\n    %r# = i32.from_float.trunc_s %f#");
    let mask = |name: &str| format!("    %b# = gpu.{name} %c\n    %r# = i32.trunc %b#");
    let bit = |name: &str| format!("    %b# = gpu.{name} %c\n    %r# = i32.ext.u %b#");
    // (kernel text, what lane `l` gets from `x`, the odd flags and the active lanes)
    type Want = fn(usize, &[i32], &[bool], u32) -> i32;
    const ID: fn(usize) -> usize = |l| l & !3;
    fn lanes(a: &[bool]) -> impl Iterator<Item = usize> + '_ {
        (0..a.len()).filter(|&l| a[l])
    }
    fn at(x: &[i32], a: &[bool], l: usize) -> i32 {
        if a[l] { x[l] } else { 0 }
    }
    fn even(x: i32) -> bool {
        x & 1 != 1
    }
    let cases: Vec<(String, Want)> = vec![
        (int("shuffle %x, %k"), |_, x, a, k| at(x, a, k as usize & (x.len() - 1))),
        (int("shuffle %x, %x"), |l, x, a, _| at(x, a, x[l] as usize & (x.len() - 1))),
        (int("shuffle.xor %x, %k"), |l, x, a, k| at(x, a, (l ^ k as usize) & (x.len() - 1))),
        (int("shuffle.up %x, %k"), |l, x, a, k| if l >= k as usize { at(x, a, l - k as usize) } else { x[l] }),
        (int("shuffle.down %x, %k"), |l, x, a, k| if l + (k as usize) < x.len() { at(x, a, l + k as usize) } else { x[l] }),
        (int("broadcast_first %x"), |_, x, a, _| x[lanes(a).next().unwrap()]),
        (int("quad.shuffle %x, %k"), |l, x, a, k| at(x, a, ID(l) | k as usize & 3)),
        (int("quad.shuffle.xor %x, %k"), |l, x, a, k| at(x, a, l ^ (k as usize & 3))),
        (int("quad.shuffle.up %x, %one"), |l, x, a, _| if l & 3 >= 1 { at(x, a, l - 1) } else { x[l] }),
        (int("quad.shuffle.down %x, %one"), |l, x, a, _| if l & 3 < 3 { at(x, a, l + 1) } else { x[l] }),
        (int("reduce.add %x"), |_, x, a, _| lanes(a).map(|l| x[l]).sum()),
        (int("reduce.min_s %x"), |_, x, a, _| lanes(a).map(|l| x[l]).min().unwrap()),
        (int("reduce.max_s %x"), |_, x, a, _| lanes(a).map(|l| x[l]).max().unwrap()),
        (int("reduce.min_u %x"), |_, x, a, _| lanes(a).map(|l| x[l] as u32).min().unwrap() as i32),
        (int("reduce.max_u %x"), |_, x, a, _| lanes(a).map(|l| x[l] as u32).max().unwrap() as i32),
        (int("quad.reduce.add %x"), |l, x, a, _| lanes(a).filter(|&m| ID(m) == ID(l)).map(|l| x[l]).sum()),
        (int("quad.reduce.min_s %x"), |l, x, a, _| lanes(a).filter(|&m| ID(m) == ID(l)).map(|l| x[l]).min().unwrap()),
        (int("quad.reduce.max_u %x"), |l, x, a, _| lanes(a).filter(|&m| ID(m) == ID(l)).map(|l| x[l] as u32).max().unwrap() as i32),
        (int("scan.incl.add %x"), |l, x, a, _| lanes(a).filter(|&m| m <= l).map(|l| x[l]).sum()),
        (int("scan.excl.add %x"), |l, x, a, _| lanes(a).filter(|&m| m < l).map(|l| x[l]).sum()),
        (float("reduce.add"), |_, x, a, _| lanes(a).map(|l| x[l]).sum()),
        (float("reduce.min"), |_, x, a, _| lanes(a).map(|l| x[l]).min().unwrap()),
        (float("reduce.max"), |_, x, a, _| lanes(a).map(|l| x[l]).max().unwrap()),
        (float("quad.reduce.max"), |l, x, a, _| lanes(a).filter(|&m| ID(m) == ID(l)).map(|l| x[l]).max().unwrap()),
        (float("scan.excl.add"), |l, x, a, _| lanes(a).filter(|&m| m < l).map(|l| x[l]).sum()),
        (mask("ballot"), |_, x, a, _| lanes(a).filter(|&l| even(x[l])).map(|l| 1u64 << l).sum::<u64>() as i32),
        (bit("any"), |_, x, a, _| lanes(a).any(|l| even(x[l])) as i32),
        (bit("all"), |_, x, a, _| lanes(a).all(|l| even(x[l])) as i32),
        (mask("quad.ballot"), |l, x, a, _| lanes(a).filter(|&m| ID(m) == ID(l) && even(x[m])).map(|m| 1 << (m & 3)).sum()),
        (bit("quad.any"), |l, x, a, _| lanes(a).any(|m| ID(m) == ID(l) && even(x[m])) as i32),
        (bit("quad.all"), |l, x, a, _| lanes(a).all(|m| ID(m) != ID(l) || even(x[m])) as i32),
        (String::from("    %b# = gpu.is_first\n    %r# = i32.ext.u %b#"), |l, _, a, _| (lanes(a).next() == Some(l)) as i32),
        (String::from("    %r# = gpu.quad_lane_id"), |l, _, _, _| (l & 3) as i32),
        (String::from("    %r# = gpu.subgroups"), |_, _, _, _| 1),
        (String::from("    %r# = gpu.grid_size.x"), |_, x, _, _| x.len() as i32),
    ];
    let src = wave_kernel(&cases.iter().map(|c| c.0.clone()).collect::<Vec<_>>());
    let mut seed = 12345u32;
    let mut random = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        seed >> 8
    };
    let w = super::lanes();
    for round in 0..6u32 {
        let x: Vec<i32> = (0..w).map(|_| random() as i32 % 2000 - 1000).map(|v| if round == 5 { v & !1 } else { v }).collect();
        let mut a: Vec<bool> = (0..w).map(|_| round == 0 || random() % 3 != 0).collect();
        if round == 1 {
            a.fill(false);
        }
        a[random() as usize % w] = true;
        let k = [0, 1, 2, 5, 17, 31][round as usize];
        let input: Vec<u32> = (0..w).flat_map(|l| [x[l] as u32, a[l] as u32]).collect();
        let n = cases.len() + 1;
        let out = exec(&src, "k", &[ints(&input), zeros(w * n), val(k)], line(w as u32), line(w as u32));
        let got = read_u32s(&out[1]);
        for l in 0..w {
            assert_eq!(got[l * n + n - 1] as i32, x[l] * x[l], "round {round}, lane {l}: a register of the outer code");
            for (j, (text, want)) in cases.iter().enumerate().filter(|_| a[l]) {
                assert_eq!(got[l * n + j] as i32, want(l, &x, &a, k), "round {round}, lane {l}, k = {k}: {text}");
            }
        }
    }
}

/// `gpu.broadcast` reads one named lane.
const BROADCAST: &str = "
export kernel fn @k(%out: ptr(device, i32), %k: i32) {
entry:
    %i = gpu.thread_id.x
    %s = gpu.subgroup_id
    %seven = i32.const 7
    %x = i32.mul %i, %seven
    %a = i32.gpu.broadcast %x, %k
    %five = i32.const 5
    %b = i32.gpu.broadcast %x, %five
    %c = i32.add %a, %b
    %n = gpu.subgroups
    %sn = i32.mul %s, %n
    %sh = i32.const 16
    %hi = i32.shl %sn, %sh
    %r = i32.add %c, %hi
    %four = i32.const 4
    %off = i32.mul %i, %four
    %off64 = i64.ext.u %off
    %p = ptr.add %out, %off64
    i32.store %p, %r
    ret
}
";

#[test]
fn broadcast_and_subgroup_ids() {
    let out = exec(BROADCAST, "k", &[zeros(80), val(11)], line(80), line(80));
    let l = lanes() as u32;
    for (i, &x) in read_u32s(&out[0]).iter().enumerate() {
        let w = i as u32 / l;
        assert_eq!(x, 7 * (2 * l * w + 16) + ((w * 80u32.div_ceil(l)) << 16), "thread {i}");
    }
}

// ---- ordering ---------------------------------------------------------------------------

/// Wave 0 writes device memory and then a flag; wave 1 waits for the flag and reads. Both
/// first read the data, so a cache holds the old value.
fn message(store: &str, load: &str, fences: [&str; 2], flag: &str) -> String {
    format!(
        "
global @lds: [4 x i8], align=4, space(group)

export kernel fn @k(%data: ptr(device, i32), %dflag: ptr(device, i32), %out: ptr(device, i32)) {{
entry:
    %i = gpu.thread_id.x
    %gflag = ptr.sym @lds
    %zero = i32.const 0
    i32.store %gflag, %zero
    gpu.barrier group
    %four = i32.const 4
    %last = i32.const {last}
    %lane = i32.and %i, %last
    %off = i32.mul %lane, %four
    %off64 = i64.ext.u %off
    %p = ptr.add %data, %off64
    %old = i32.load %p
    %s = gpu.subgroup_id
    %w0 = i32.cmp.eq %s, %zero
    br_if %w0, write, wait
write:
    %k = i32.const 100
    %v = i32.add %i, %k
    i32.store %p, %v
    {}
    %one = i32.const 1
    {store} {flag}, %one
    br done
wait:
    %f = {load} {flag}
    %no = i32.cmp.eq %f, %zero
    br_if %no, wait, read
read:
    {}
    %x = i32.load %p
    %y = i32.add %x, %old
    %q = ptr.add %out, %off64
    i32.store %q, %y
    br done
done:
    ret
}}
",
        fences[0],
        fences[1],
        last = lanes() - 1
    )
}

#[test]
fn release_and_acquire_order_memory() {
    // Two waves: the first writes, the second reads.
    let l = lanes();
    let want: Vec<u32> = (100..100 + l as u32).collect();
    let run = |src: &str| read_u32s(&exec(src, "k", &[zeros(l), zeros(1), zeros(l)], line(2 * l as u32), line(2 * l as u32))[2]);
    let (rel, acq) = ("i32.atomic.store.release", "i32.atomic.load.acquire");
    let (rlx, rlxl) = ("i32.atomic.store.relaxed", "i32.atomic.load.relaxed");
    for flag in ["%dflag", "%gflag"] {
        assert_eq!(run(&message(rel, acq, ["", ""], flag)), want, "release/acquire on {flag}");
        assert_eq!(run(&message("i32.atomic.store.seqcst", "i32.atomic.load.seqcst", ["", ""], flag)), want, "seqcst on {flag}");
        assert_eq!(run(&message(rlx, rlxl, ["mem.fence.release", "mem.fence.acquire"], flag)), want, "fences on {flag}");
        // The simulator's memory is weak enough to tell: without the order, old values.
        // (A GPU may still get it right. On GFX942 the waves of a group share a cache that
        // keeps their accesses in order, so it does.)
        let relaxed = run(&message(rlx, rlxl, ["", ""], flag));
        assert!(jobs::on_hardware() || lanes() == 64 || relaxed != want, "relaxed on {flag}");
    }
}

/// Each wave writes its half of a buffer; after the barrier it reads the other's.
fn exchange(barrier: &str) -> String {
    format!(
        "
export kernel fn @k(%data: ptr(device, i32), %out: ptr(device, i32)) {{
entry:
    %i = gpu.thread_id.x
    %four = i32.const 4
    %off = i32.mul %i, %four
    %off64 = i64.ext.u %off
    %p = ptr.add %data, %off64
    %wave = i32.const {lanes}
    %j = i32.xor %i, %wave
    %joff = i32.mul %j, %four
    %joff64 = i64.ext.u %joff
    %pj = ptr.add %data, %joff64
    %before = i32.load %pj
    gpu.barrier group
    i32.store %p, %i
    {barrier}
    %x = i32.load %pj
    %y = i32.add %x, %before
    %q = ptr.add %out, %off64
    i32.store %q, %y
    ret
}}
",
        lanes = lanes()
    )
}

#[test]
fn barriers_order_the_memory_they_name() {
    let n = 2 * lanes();
    let run = |b: &str| read_u32s(&exec(&exchange(b), "k", &[zeros(n), zeros(n)], line(n as u32), line(n as u32))[1]);
    let want: Vec<u32> = (0..n as u32).map(|i| i ^ lanes() as u32).collect();
    assert_eq!(run("gpu.barrier device"), want);
    assert_eq!(run("gpu.barrier device, group"), want);
    // (On GFX942 the group's waves share a cache that keeps their accesses in order.)
    let group = run("gpu.barrier group");
    assert!(jobs::on_hardware() || lanes() == 64 || group != want);
}

/// Every read-modify-write, in each kind of memory, by one thread.
#[test]
fn atomic_operations_in_every_space() {
    type Op = fn(u64, u64, bool) -> u64;
    let ops: [(&str, Op); 11] = [
        ("add", |a, b, _| a.wrapping_add(b)),
        ("sub", |a, b, _| a.wrapping_sub(b)),
        ("and", |a, b, _| a & b),
        ("or", |a, b, _| a | b),
        ("xor", |a, b, _| a ^ b),
        ("nand", |a, b, _| !(a & b)),
        ("xchg", |_, b, _| b),
        ("max_s", |a, b, w| if w { (a as i64).max(b as i64) as u64 } else { (a as i32).max(b as i32) as u64 }),
        ("min_s", |a, b, w| if w { (a as i64).min(b as i64) as u64 } else { (a as i32).min(b as i32) as u64 }),
        ("max_u", |a, b, _| a.max(b)),
        ("min_u", |a, b, _| a.min(b)),
    ];
    for wide in [false, true] {
        let (t, n, trim) = if wide { ("i64", 8, u64::MAX) } else { ("i32", 4, 0xffff_ffff) };
        for space in ["device", "group", "generic"] {
            let mut s = String::from("\nglobal @lds: [8 x i8], align=8, space(group)\n\nexport kernel fn @k(%out: ptr(device, i64), %m: ptr(device, i64), %a: i64, %b: i64, %c: i32) {\nentry:\n    %g = ptr.sym @lds\n    %zero = i32.const 0\n    %sel = i32.cmp.eq %c, %zero\n");
            let p = match space {
                "device" => "%m",
                "group" => "%g",
                _ => {
                    s.push_str("    %p = ptr.select %sel, %g, %m\n");
                    "%p"
                }
            };
            if wide {
                s.push_str("    %x = i64.add %a, %b\n    %x1 = i64.sub %x, %b\n    %y = i64.add %b, %a\n    %y1 = i64.sub %y, %a\n");
            } else {
                s.push_str("    %x1 = i32.trunc %a\n    %y1 = i32.trunc %b\n");
            }
            for (j, (name, _)) in ops.iter().enumerate() {
                let order = ["relaxed", "acquire", "release", "acqrel", "seqcst"][j % 5];
                s.push_str(&format!("    {t}.atomic.store.release {p}, %x1\n    %o{j} = {t}.atomic.rmw.{name}.{order} {p}, %y1\n    %l{j} = {t}.atomic.load.acquire {p}\n"));
                s.push_str(&format!("    {t}.store %out, %o{j}, offset={}\n    {t}.store %out, %l{j}, offset={}\n", 16 * j, 16 * j + 8));
            }
            // A compare and swap that fails, then one that succeeds.
            let j = ops.len();
            s.push_str(&format!("    {t}.atomic.store.release {p}, %x1\n"));
            for (k, want) in [(0, "%y1"), (1, "%x1")] {
                let at = 16 * j + 24 * k;
                s.push_str(&format!("    %s{k}, %ok{k} = {t}.atomic.cas.acqrel {p}, {want}, %y1\n    %z{k} = i32.ext.u %ok{k}\n    {t}.store %out, %s{k}, offset={at}\n    i32.store %out, %z{k}, offset={}\n    %w{k} = {t}.atomic.load.relaxed {p}\n    {t}.store %out, %w{k}, offset={}\n", at + 8, at + 16));
            }
            s.push_str("    ret\n}\n");
            let (a, b) = (0x8000_0001_f000_1234u64, 0x0123_4567_7654_0003u64);
            for c in 0..if space == "generic" { 2 } else { 1 } {
                let args = [zeros(4 * ops.len() + 12), zeros(2), In::Val(Arg::U64(a)), In::Val(Arg::U64(b)), val(c)];
                let out = exec(&s, "k", &args, line(1), line(1));
                let get = |at: usize| out[0][at..at + n].iter().rev().fold(0u64, |v, &x| v << 8 | u64::from(x));
                let (a, b) = (a & trim, b & trim);
                for (j, (name, f)) in ops.iter().enumerate() {
                    assert_eq!(get(16 * j), a, "{t} {name} in {space}: the old value");
                    assert_eq!(get(16 * j + 8), f(a, b, wide) & trim, "{t} {name} in {space}");
                }
                let at = 16 * ops.len();
                assert_eq!([get(at), get(at + 8) & 1, get(at + 16)], [a, 0, a], "{t} cas in {space}, failing");
                assert_eq!([get(at + 24), get(at + 32) & 1, get(at + 40)], [a, 1, b], "{t} cas in {space}");
            }
        }
    }
}

// ---- leaving early ----------------------------------------------------------------------

const TRAPS: &str = "
export kernel fn @k(%out: ptr(device, i32), %n: i32) {
entry:
    %i = gpu.thread_id.x
    %ok = i32.cmp.ult %i, %n
    br_if %ok, fine, bad
fine:
    %four = i32.const 4
    %off = i32.mul %i, %four
    %off64 = i64.ext.u %off
    %p = ptr.add %out, %off64
    i32.store %p, %i
    ret
bad:
    trap bounds_check
}
";

#[test]
fn a_trap_stops_the_kernel() {
    let want: Vec<u32> = (0..32).collect();
    assert_eq!(read_u32s(&exec(TRAPS, "k", &[zeros(32), val(32)], line(32), line(32))[0]), want);
    let e = try_exec(TRAPS, "k", &[zeros(32), val(31)], line(32), line(32)).unwrap_err();
    assert!(e.contains("trapped"), "{e}");
}

const EXITS: &str = "
fn @leave(%i: i32, %n: i32) -> i32 {
entry:
    %c = i32.cmp.uge %i, %n
    br_if %c, out, in
out:
    trap thread_exit
in:
    %one = i32.const 1
    %r = i32.add %i, %one
    ret %r
}

export kernel fn @k(%out: ptr(device, i32), %n: i32, %m: i32) {
entry:
    %i = gpu.thread_id.x
    %c = i32.cmp.eq %i, %m
    br_if %c, early, go
early:
    ret
go:
    %x = call @leave(%i, %n)
    %four = i32.const 4
    %off = i32.mul %i, %four
    %off64 = i64.ext.u %off
    %p = ptr.add %out, %off64
    i32.store %p, %x
    ret
}
";

#[test]
fn threads_exit_early() {
    let out = exec(EXITS, "k", &[zeros(64), val(40), val(7)], line(64), line(64));
    let want: Vec<u32> = (0..64).map(|i| if i < 40 && i != 7 { i + 1 } else { 0 }).collect();
    assert_eq!(read_u32s(&out[0]), want);
}

/// Loops each thread leaves on its own trip, with what it carried: the number of Collatz
/// steps, the trip count (a uniform value inside the loop) and whether the last step was odd
/// (a boolean made in the loop), with an inner divergent loop and a `continue`.
const COLLATZ: &str = "
export kernel fn @k(%out: ptr(device, i32)) {
entry:
    %i = gpu.thread_id.x
    %one = i32.const 1
    %zero = i32.const 0
    %x0 = i32.add %i, %one
    %no = i1.const 0
    br head(%x0, %zero, %no)
head(%x: i32, %trip: i32, %was: i1):
    %stop = i32.cmp.eq %x, %one
    br_if %stop, done, step
step:
    %bit = i32.and %x, %one
    %odd = i32.cmp.eq %bit, %one
    %trip1 = i32.add %trip, %one
    br_if %odd, up, down(%x)
up:
    %three = i32.const 3
    %x3 = i32.mul %x, %three
    %x31 = i32.add %x3, %one
    br head(%x31, %trip1, %odd)
down(%y: i32):
    %h = i32.shr.u %y, %one
    %b2 = i32.and %h, %one
    %again = i32.cmp.eq %b2, %zero
    br_if %again, down(%h), downed
downed:
    br head(%h, %trip1, %odd)
done:
    %sixteen = i32.const 16
    %w = i32.ext.u %was
    %hi = i32.shl %w, %sixteen
    %r = i32.or %trip, %hi
    %four = i32.const 4
    %off = i32.mul %i, %four
    %off64 = i64.ext.u %off
    %p = ptr.add %out, %off64
    i32.store %p, %r
    ret
}
";

#[test]
fn loops_left_on_different_trips() {
    let out = exec(COLLATZ, "k", &[zeros(64)], line(64), line(64));
    for (i, &got) in read_u32s(&out[0]).iter().enumerate() {
        let (mut x, mut trips, mut was) = (i as u32 + 1, 0, 0);
        while x != 1 {
            was = x & 1;
            x = if x & 1 == 1 { 3 * x + 1 } else { x >> x.trailing_zeros() };
            trips += 1;
        }
        assert_eq!(got, trips | was << 16, "thread {i}");
    }
}

/// A table on a value that differs between threads, and the same one on an argument.
const TABLE: &str = "
export kernel fn @k(%out: ptr(device, i32), %n: i32) {
entry:
    %i = gpu.thread_id.x
    %seven = i32.const 7
    %s = i32.and %i, %seven
    br_table %s, default=other, [0: zero, 1: one, 2: two, 3: zero]
zero:
    br next(%i)
one:
    %a = i32.mul %i, %seven
    br next(%a)
two:
    %b = i32.sub %seven, %i
    br next(%b)
other:
    %c = i32.const -1
    br next(%c)
next(%x: i32):
    br_table %n, default=same, [0: ten, 1: fixed]
same:
    br last(%x)
fixed:
    br last(%seven)
ten:
    %t = i32.const 10
    %z = i32.add %x, %t
    br last(%z)
last(%w: i32):
    %four = i32.const 4
    %off = i32.mul %i, %four
    %off64 = i64.ext.u %off
    %p = ptr.add %out, %off64
    i32.store %p, %w
    ret
}
";

#[test]
fn branch_tables() {
    for n in 0..4 {
        let out = exec(TABLE, "k", &[zeros(64), val(n)], line(64), line(64));
        for (i, &x) in (0i32..).zip(&read_u32s(&out[0])) {
            let a = match i & 7 {
                0 | 3 => i,
                1 => 7 * i,
                2 => 7 - i,
                _ => -1,
            };
            let want = [a + 10, 7, a, a][n as usize];
            assert_eq!(x as i32, want, "n = {n}, thread {i}");
        }
    }
}

/// Every kernel above, for the tests that check all of them.
pub(super) fn sources() -> Vec<String> {
    let mut v: Vec<String> = [SUM, SHIFT, COUNT, WARP, REV, PICK, PAIRS, BROADCAST, TRAPS, EXITS, COLLATZ, TABLE].iter().map(|s| String::from(*s)).collect();
    v.extend(AIR.iter().map(|s| body(s)));
    v.push(message("i32.atomic.store.release", "i32.atomic.load.acquire", ["", ""], "%dflag"));
    v.push(message("i32.atomic.store.relaxed", "i32.atomic.load.relaxed", ["mem.fence.release", "mem.fence.acquire"], "%gflag"));
    v.push(exchange("gpu.barrier device, group"));
    v.extend(arith::sources());
    v.extend(table::sources());
    v.extend(chains::sources());
    v
}
