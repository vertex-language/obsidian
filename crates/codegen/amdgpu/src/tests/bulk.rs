//! `mem.copy`, `mem.move` and `mem.fill`, which `obsidian_gpu::bulk` turns into loads, stores and
//! loops: run in the simulator and checked byte for byte against the same operations on the host.

use super::sim::{run, Arg, Memory};
use super::*;
use alloc::vec;

/// Bytes with no runs, so a byte out of place shows.
fn pattern(n: usize, seed: u32) -> Vec<u8> {
    (0..n as u32).map(|i| (i.wrapping_mul(seed) ^ (i >> 3)).wrapping_add(seed) as u8).collect()
}

const FILL: u8 = 0xAB;

/// Lengths that only the kernel knows: each of 64 threads gets its own, from a buffer, and works
/// at addresses with every alignment.
const VARIABLE: &str = r#"
export kernel fn @var(%src: ptr(device, i8, read), %out: ptr(device, i8), %mv: ptr(device, i8), %lens: ptr(device, i32, read)) {
entry:
    %t = gpu.thread_id.x
    %four = i32.const 4
    %ti = i32.mul %t, %four
    %ti64 = i64.ext.u %ti
    %pl = ptr.add %lens, %ti64
    %n = i32.load %pl
    %len = i64.ext.u %n
    %c400 = i32.const 400
    %base = i32.mul %t, %c400
    %b64 = i64.ext.u %base
    %o = ptr.add %out, %b64
    %m = ptr.add %mv, %b64
    %o1 = ptr.add %o, 1
    %s3 = ptr.add %src, 3
    mem.copy %o1, %s3, %len
    %o2 = ptr.add %o, 200
    %x = i8.const -85
    mem.fill %o2, %x, %n
    %m8 = ptr.add %m, 8
    mem.move %m8, %m, %len
    %m200 = ptr.add %m, 200
    %m205 = ptr.add %m, 205
    mem.move %m200, %m205, %len
    ret
}
"#;

/// Every length from 0 to 31, then up to 187 in steps of 5: short, 16-byte, and loop with a
/// remainder of every size.
fn variable_lengths() -> Vec<u32> {
    (0..64).map(|t| if t < 32 { t } else { 32 + (t - 32) * 5 }).collect()
}

#[test]
fn variable_lengths_run() {
    each_cpu(|_| {
        let l = lower(VARIABLE);
        let lens = variable_lengths();
        let src = pattern(256, 7);
        let mv = pattern(64 * 400, 13);
        let mut mem = Memory::new();
        let ps = mem.alloc(src.clone());
        let po = mem.alloc(vec![0; 64 * 400]);
        let pm = mem.alloc(mv.clone());
        let pl = mem.alloc(u32s(&lens));
        let args = [Arg::Buffer(ps), Arg::Buffer(po), Arg::Buffer(pm), Arg::Buffer(pl)];
        run(&l, "var", &args, [1, 1, 1], [64, 1, 1], &mut mem).unwrap_or_else(|e| panic!("{e}\n{}", l.asm));

        let mut out = vec![0u8; 64 * 400];
        let mut want_mv = mv;
        for (t, &n) in lens.iter().enumerate() {
            let (b, n) = (t * 400, n as usize);
            out[b + 1..b + 1 + n].copy_from_slice(&src[3..3 + n]);
            out[b + 200..b + 200 + n].fill(FILL);
            want_mv.copy_within(b..b + n, b + 8);
            want_mv.copy_within(b + 205..b + 205 + n, b + 200);
        }
        check("out", mem.get(po), &out, 400, &lens);
        check("mv", mem.get(pm), &want_mv, 400, &lens);
    });
}

/// The bytes that differ, as runs, with the thread (or case) whose bytes they are among.
fn check(what: &str, got: &[u8], want: &[u8], stride: usize, lens: &[u32]) {
    let bad: Vec<usize> = (0..want.len()).filter(|&i| got[i] != want[i]).collect();
    let Some(&first) = bad.first() else { return };
    let mut runs = Vec::new();
    let mut start = first;
    for w in bad.windows(2).filter(|w| w[1] != w[0] + 1).map(|w| w[0]).chain(bad.last().copied()) {
        let t = start / stride;
        runs.push(format!(
            "case {t} (length {}) bytes {}..={}: got {:02x?}, want {:02x?}",
            lens.get(t).copied().unwrap_or(0),
            start % stride,
            w % stride,
            &got[start..=w.min(start + 23)],
            &want[start..=w.min(start + 23)]
        ));
        start = bad.iter().copied().find(|&i| i > w).unwrap_or(w);
    }
    panic!("{what}: {} bytes differ\n{}", bad.len(), runs.iter().take(12).cloned().collect::<Vec<_>>().join("\n"));
}

/// Constant lengths, for both the unrolled form (up to 128 bytes) and the loop.
const CONST_LENS: [u32; 21] = [1, 2, 3, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 64, 100, 127, 128, 129, 200, 255, 300];

fn constant_kernel() -> String {
    let mut s = String::from(
        "export kernel fn @fixed(%src: ptr(device, i8, read), %out: ptr(device, i8), %mv: ptr(device, i8)) {\nentry:\n    %x = i8.const -85\n    %s3 = ptr.add %src, 3\n",
    );
    for (i, n) in CONST_LENS.iter().enumerate() {
        let b = i * 700;
        // One length as a constant value rather than written in the instruction.
        let len = if *n == 200 {
            s.push_str(&format!("    %len{i} = i64.const {n}\n"));
            format!("%len{i}")
        } else {
            format!("{n}")
        };
        s.push_str(&format!(
            "    %o{i} = ptr.add %out, {b1}\n    mem.copy %o{i}, %s3, {len}\n    %f{i} = ptr.add %out, {b2}\n    mem.fill %f{i}, %x, {len}\n",
            b1 = b + 1,
            b2 = b + 320
        ));
        s.push_str(&format!(
            "    %m{i} = ptr.add %mv, {b}\n    %u{i} = ptr.add %mv, {b8}\n    mem.move %u{i}, %m{i}, {len}\n    %d{i} = ptr.add %mv, {b330}\n    %e{i} = ptr.add %mv, {b335}\n    mem.move %d{i}, %e{i}, {len}\n",
            b8 = b + 8,
            b330 = b + 330,
            b335 = b + 335
        ));
    }
    s.push_str("    ret\n}\n");
    s
}

#[test]
fn constant_lengths_run() {
    let text = constant_kernel();
    each_cpu(|_| {
        let l = lower(&text);
        let k = CONST_LENS.len() * 700;
        let src = pattern(512, 7);
        let mv = pattern(k, 13);
        let mut mem = Memory::new();
        let ps = mem.alloc(src.clone());
        let po = mem.alloc(vec![0; k]);
        let pm = mem.alloc(mv.clone());
        run(&l, "fixed", &[Arg::Buffer(ps), Arg::Buffer(po), Arg::Buffer(pm)], [1, 1, 1], [1, 1, 1], &mut mem)
            .unwrap_or_else(|e| panic!("{e}\n{}", l.asm));

        let mut out = vec![0u8; k];
        let mut want_mv = mv;
        for (i, &n) in CONST_LENS.iter().enumerate() {
            let (b, n) = (i * 700, n as usize);
            out[b + 1..b + 1 + n].copy_from_slice(&src[3..3 + n]);
            out[b + 320..b + 320 + n].fill(FILL);
            want_mv.copy_within(b..b + n, b + 8);
            want_mv.copy_within(b + 335..b + 335 + n, b + 330);
        }
        check("out", mem.get(po), &out, 700, &CONST_LENS);
        check("mv", mem.get(pm), &want_mv, 700, &CONST_LENS);
    });
}

/// The same operations on a stack slot (private memory) and on group memory, written out to
/// device memory at the end.
const LOCAL: &str = r#"
export kernel fn @local(%src: ptr(device, i8, read), %out: ptr(device, i8), %g: ptr(group, i8), %n: i32) {
entry:
    %len = i64.ext.u %n
    %x = i8.const 90
    %s3 = ptr.add %src, 3
    %s = stack.slot size=320, align=4
    mem.fill %s, %x, 320
    %s5 = ptr.add %s, 5
    mem.copy %s5, %s3, %len
    %s9 = ptr.add %s, 9
    mem.move %s9, %s5, %len
    %s2 = ptr.add %s, 2
    %s6 = ptr.add %s, 6
    mem.move %s2, %s6, 37
    mem.copy %out, %s, 320
    mem.fill %g, %x, 320
    %g5 = ptr.add %g, 5
    mem.copy %g5, %s3, %len
    %g9 = ptr.add %g, 9
    mem.move %g9, %g5, %len
    %g2 = ptr.add %g, 2
    %g6 = ptr.add %g, 6
    mem.move %g2, %g6, 37
    %o2 = ptr.add %out, 320
    mem.copy %o2, %g, 320
    ret
}
"#;

#[test]
fn private_and_group_memory_run() {
    each_cpu(|_| {
        let l = lower(LOCAL);
        let src = pattern(256, 7);
        for n in [0u32, 5, 15, 16, 17, 100, 250] {
            let mut mem = Memory::new();
            let ps = mem.alloc(src.clone());
            let po = mem.alloc(vec![0; 640]);
            let args = [Arg::Buffer(ps), Arg::Buffer(po), Arg::Group(320), Arg::U32(n)];
            run(&l, "local", &args, [1, 1, 1], [1, 1, 1], &mut mem).unwrap_or_else(|e| panic!("n={n}: {e}\n{}", l.asm));
            let n = n as usize;
            let mut one = vec![90u8; 320];
            one[5..5 + n].copy_from_slice(&src[3..3 + n]);
            one.copy_within(5..5 + n, 9);
            one.copy_within(6..43, 2);
            let want = [one.clone(), one].concat();
            check(&format!("out (n={n})"), mem.get(po), &want, 320, &[n as u32; 2]);
        }
    });
}

/// The loops move 16 bytes at a time, in every kind of memory.
#[test]
fn wide_moves_are_16_bytes() {
    each_cpu(|cpu| {
        let gfx942 = cpu == "gfx942";
        let (load, store) = if gfx942 { ("global_load_dwordx4", "global_store_dwordx4") } else { ("global_load_b128", "global_store_b128") };
        let var = build(VARIABLE).asm;
        assert!(var.contains(load) && var.contains(store), "{cpu}\n{var}");
        let local = build(LOCAL).asm;
        let names = if gfx942 { ["scratch_store_dwordx4", "ds_write_b128", "ds_read_b128"] } else { ["scratch_store_b128", "ds_store_b128", "ds_load_b128"] };
        for i in names {
            assert!(local.contains(i), "{cpu}: no {i}\n{local}");
        }
    });
}
