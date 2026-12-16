//! Random arithmetic: chains of the operations of the [`table`](super::table), each on results
//! of others, parameters, constants and loaded values. A table tries each operation by
//! itself; here what one leaves behind (garbage above a narrow value, a condition in SCC or a
//! mask, a constant half folded) meets the next one's assumptions.
//!
//! `OBSIDIAN_AMDGPU_FUZZ=<count>` runs more of them, `OBSIDIAN_AMDGPU_SEED=<n>` just one.

use alloc::vec;

use super::sim::Arg;
use super::suite::{line, try_run, In};
use super::table::*;
use super::*;

/// More than one wave, the second in part.
const THREADS: usize = 40;

/// The operations of one operand type. Those of vectors go by their lanes.
struct Table {
    t: &'static str,
    /// What a result of type `t` has in it, to tell NaNs.
    lane: Option<&'static str>,
    cases: Vec<Case>,
    divides: bool,
    inputs: Vec<Triple>,
}

/// What the tables test by hand: conversions between the kinds of types, and `i1`.
fn crossings() -> Vec<(&'static str, Vec<Case>)> {
    let same = |from: &'static str, to: &'static str| (from, case(format!("$0 = {to}.bitcast $a"), &[to], |a, _, _| vec![a]));
    let mut all = vec![
        same("i32", "f32"), same("f32", "i32"), same("i64", "f64"), same("f64", "i64"), same("i16", "f16"), same("f16", "i16"), same("i16", "bf16"),
        same("bf16", "i16"), same("i64", "v64"), same("v64", "i64"), same("i32", "v32"), same("v32", "i32"), same("i128", "v128"), same("v128", "i128"),
        ("f64", case("$0 = f32.demote $a", &["f32"], |a, _, _| vec![(f64::from_bits(a as u64) as f32).to_bits().into()])),
        ("f64", case("$0 = f16.demote $a", &["f16"], |a, _, _| vec![F16.from(f64::from_bits(a as u64))])),
        ("f32", case("$0 = f64.promote $a", &["f64"], |a, _, _| vec![f64::from(f32::from_bits(a as u32)).to_bits().into()])),
        ("f32", case("$0 = f16.demote $a", &["f16"], |a, _, _| vec![F16.from(f32::from_bits(a as u32).into())])),
        ("f32", case("$0 = bf16.demote $a", &["bf16"], |a, _, _| vec![BF16.from(f32::from_bits(a as u32).into())])),
        ("i1", case("$0 = i1.and $a, $b", &["i1"], |a, b, _| vec![a & b])),
        ("i1", case("$0 = i1.or $a, $b", &["i1"], |a, b, _| vec![a | b])),
        ("i1", case("$0 = i1.xor $a, $b", &["i1"], |a, b, _| vec![a ^ b])),
    ];
    for t in INT_TYPES {
        all.push(("i1", case(format!("$0 = {t}.ext.u $a"), &[t], |a, _, _| vec![a])));
        let w = width(t);
        if w > 64 {
            continue;
        }
        all.push((t, case("$0 = f32.from_int.s $a", &["f32"], move |a, _, _| vec![(sx(a, w) as f32).to_bits().into()])));
        all.push((t, case("$0 = f32.from_int.u $a", &["f32"], |a, _, _| vec![(a as f32).to_bits().into()])));
        all.push((t, case("$0 = f64.from_int.s $a", &["f64"], move |a, _, _| vec![(sx(a, w) as f64).to_bits().into()])));
        all.push((t, case("$0 = f64.from_int.u $a", &["f64"], |a, _, _| vec![(a as f64).to_bits().into()])));
        if w <= 32 {
            for h in [F16, BF16] {
                all.push((t, case(format!("$0 = {}.from_int.s $a", h.name), &[h.name], move |a, _, _| vec![h.from(sx(a, w) as f64)])));
                all.push((t, case(format!("$0 = {}.from_int.u $a", h.name), &[h.name], move |a, _, _| vec![h.from(a as f64)])));
            }
        }
    }
    let mut by_type: Vec<(&'static str, Vec<Case>)> = Vec::new();
    for (t, c) in all {
        match by_type.iter_mut().find(|x| x.0 == t) {
            Some(x) => x.1.push(c),
            None => by_type.push((t, vec![c])),
        }
    }
    by_type
}

fn tables() -> Vec<Table> {
    let mut v = Vec::new();
    let mut add = |t, lane, cases, divides, inputs| v.push(Table { t, lane, cases, divides, inputs });
    let halves = |h: Half| (0..64u128).map(|i| [h.from(i as f64 - 20.0), h.from(1.0 / (i as f64 + 0.3)), i * 1021 % 0x7000]).collect::<Vec<_>>();
    for t in INT_TYPES {
        add(t, None, int_cases(t), false, int_inputs(width(t)));
        add(t, None, div_cases(t), true, int_inputs(width(t)));
    }
    add("f32", None, f32_cases(), false, f32_inputs());
    add("f64", None, f64_cases(), false, f64_inputs());
    add("f16", None, half_cases(F16), false, halves(F16));
    add("bf16", None, half_cases(BF16), false, halves(BF16));
    for (t, lanes) in SHAPES {
        for lane in lanes {
            add(t, Some(*lane), vector_cases(t, lane), false, vector_inputs(t, lane));
        }
    }
    for (t, cases) in crossings() {
        let inputs = match t {
            "f32" => f32_inputs(),
            "f64" => f64_inputs(),
            "f16" => halves(F16),
            "bf16" => halves(BF16),
            "v128" | "v64" | "v32" => vector_inputs(t, SHAPES.iter().find(|s| s.0 == t).unwrap().1[0]),
            "i1" => vec![[0, 1, 1], [1, 0, 1]],
            _ => int_inputs(width(t)),
        };
        add(t, None, cases, false, inputs);
    }
    v
}

/// A value: its name, and what it is in each thread.
struct Value {
    t: &'static str,
    name: String,
    threads: Vec<u128>,
}

struct Chain {
    src: String,
    args: Vec<In>,
    /// What is stored: where in a thread's row, of which type and lanes, by which operation.
    stores: Vec<(usize, &'static str, Option<&'static str>, String, Vec<u128>)>,
    row: usize,
}

/// NaNs have no one representation: a chain goes on only without them.
fn has_nan(t: &str, lane: Option<&str>, x: u128) -> bool {
    let (t, n) = lane.filter(|_| t.starts_with('v')).map_or((t, 1), |l| l.split_once('x').map(|(e, n)| (e, n.parse().unwrap())).unwrap());
    // `same_value` calls two different values the same only if both are NaNs. (One flipped bit
    // may make an infinity of a NaN, but not two.)
    t.contains('f') && (0..n).any(|i| {
        let x = x >> (i * width(t)) & mask(width(t));
        same_value(t, x, x ^ 1) || same_value(t, x, x ^ 2)
    })
}

fn generate(seed: u64, tables: &[Table]) -> Chain {
    let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    (0..8).for_each(|_| _ = rng.next());
    let mut below = move |n: usize| (rng.next() >> 20) as usize % n;
    let mut values: Vec<Value> = Vec::new();
    let mut params = String::new();
    let mut body = String::new();
    let mut args = Vec::new();
    let mut input: Vec<u8> = vec![0; 16 * THREADS * 8];
    let mut loads = 0;
    let mut stores = Vec::new();
    let mut row = 0;
    let mut tries = 0;
    let len = 4 + below(26);
    let mut n = 0;
    while n < len && tries < 400 {
        tries += 1;
        let table = &tables[below(tables.len())];
        let t = table.t;
        // Mostly go on from what there is.
        if n > 2 && below(8) != 0 && !values.iter().any(|v| v.t == t) {
            continue;
        }
        let case = &table.cases[below(table.cases.len())];
        let ops: Vec<usize> = (0..3)
            .map(|k| {
                let had: Vec<usize> = values.iter().enumerate().filter(|v| v.1.t == t).map(|v| v.0).collect();
                if !case.text.contains(["$a", "$b", "$c"][k]) {
                    return had.first().copied().unwrap_or(usize::MAX);
                }
                if !had.is_empty() && below(5) != 0 {
                    // The last ones more often.
                    let k = had.len() - 1 - below(had.len()).min(below(had.len()));
                    return had[k];
                }
                let any = |below: &mut dyn FnMut(usize) -> usize| table.inputs[below(table.inputs.len())][below(3)] & mask(width(t));
                let name = format!("%x{}", values.len());
                let x = any(&mut below);
                let source = below(4);
                let fresh = if source == 0 && let Some(c) = constant(t, x) && t != "i1" {
                    body += &format!("    {name} = {t}.const {c}\n");
                    vec![x; THREADS]
                } else if source == 1 && width(t) > 1 {
                    params += &format!(", {name}: {t}");
                    args.push(In::Val(match width(t) {
                        128 => Arg::U128(x),
                        64 => Arg::U64(x as u64),
                        32 => Arg::U32(x as u32),
                        _ => Arg::U16(x as u16),
                    }));
                    vec![x; THREADS]
                } else if loads < 8 {
                    let xs: Vec<u128> = (0..THREADS).map(|_| any(&mut below)).collect();
                    for (i, x) in xs.iter().enumerate() {
                        input[16 * (8 * i + loads)..][..16].copy_from_slice(&x.to_le_bytes());
                    }
                    if t == "i1" {
                        body += &format!("    {name}w = i32.load %ip, offset={}\n    {name}o = i32.const 1\n    {name} = i32.cmp.eq {name}w, {name}o\n", 16 * loads);
                    } else {
                        body += &format!("    {name} = {t}.load %ip, offset={}\n", 16 * loads);
                    }
                    loads += 1;
                    xs
                } else {
                    return usize::MAX;
                };
                values.push(Value { t, name, threads: fresh });
                values.len() - 1
            })
            .collect();
        let uses: Vec<usize> = (0..3).filter(|&k| case.text.contains(["$a", "$b", "$c"][k])).collect();
        if uses.iter().any(|&k| ops[k] == usize::MAX) {
            continue;
        }
        let at = |k: usize, i: usize| if uses.contains(&k) { values[ops[k]].threads[i] } else { 0 };
        let w = width(t);
        if table.divides && (0..THREADS).any(|i| at(1, i) == 0 || at(0, i) == 1 << (w - 1) && at(1, i) == mask(w)) {
            continue;
        }
        let rows: Vec<Vec<u128>> = (0..THREADS).map(|i| (case.want)(at(0, i), at(1, i), at(2, i))).collect();
        let outs: Vec<Vec<u128>> = case.outs.iter().enumerate().map(|(j, o)| rows.iter().map(|r| r[j] & mask(width(o))).collect()).collect();
        if case.outs.iter().zip(&outs).any(|(o, xs)| xs.iter().any(|&x| has_nan(o, table.lane, x))) {
            continue;
        }
        let mut text = case.text.replace('#', &format!("{n}"));
        for &k in &uses {
            text = text.replace(["$a", "$b", "$c"][k], &values[ops[k]].name);
        }
        for (j, (&o, xs)) in case.outs.iter().zip(outs).enumerate() {
            let name = format!("%r{n}_{j}");
            text = text.replace(&format!("${j}"), &name);
            values.push(Value { t: o, name, threads: xs });
        }
        text.split('\n').for_each(|l| body += &format!("    {l}\n"));
        // Every other result is stored, and all of the last few.
        for v in &values[values.len() - case.outs.len()..] {
            if below(2) == 0 || n + 4 > len {
                if v.t == "i1" {
                    body += &format!("    %w{n} = i32.ext.u {}\n    i32.store %op, %w{n}, offset={row}\n", v.name);
                } else {
                    body += &format!("    {}.store %op, {}, offset={row}\n", v.t, v.name);
                }
                stores.push((row, v.t, table.lane, text.clone(), v.threads.clone()));
                row += 16;
            }
        }
        n += 1;
    }
    let src = format!(
        "export kernel fn @k(%in: ptr(device, i8, read), %out: ptr(device, i8){params}) {{\nentry:\n    %tid = gpu.thread_id.x\n    %id = i64.ext.u %tid\n    \
         %sin = i64.const 128\n    %ioff = i64.mul %id, %sin\n    %ip = ptr.add %in, %ioff\n    %sout = i64.const {row}\n    %ooff = i64.mul %id, %sout\n    \
         %op = ptr.add %out, %ooff\n{body}    ret\n}}\n"
    );
    let mut all = vec![In::Buf(input), In::Buf(vec![0; row * THREADS])];
    all.extend(args);
    Chain { src, args: all, stores, row }
}

/// A few of them, for the tests that check listings.
pub(super) fn sources() -> Vec<String> {
    let tables = tables();
    (0..60).map(|seed| generate(seed, &tables).src).collect()
}

fn check_one(seed: u64, tables: &[Table]) -> Result<usize, String> {
    each_cpu(|cpu| check_here(seed, tables).map_err(|e| format!("{cpu}: {e}"))).into_iter().sum()
}

fn check_here(seed: u64, tables: &[Table]) -> Result<usize, String> {
    let c = generate(seed, tables);
    let l = crate::lower_module(&module(&c.src), &AmdgpuOptions::default()).map_err(|e| format!("seed {seed}: {e}\n{}", c.src))?;
    let grid = line(THREADS as u32);
    let out = try_run(&l, "k", &c.args, grid, grid).map_err(|e| format!("seed {seed}: {e}\n{}", c.src))?;
    for (at, t, lane, text, want) in &c.stores {
        for (i, &want) in want.iter().enumerate() {
            let got = u128::from_le_bytes(out[1][c.row * i + at..][..16].try_into().unwrap());
            let same = if let Some(lane) = lane { same_lanes(lane)(t, got, want) } else { same_value(t, got, want) };
            if !same {
                return Err(format!("seed {seed}, thread {i}: `{text}`: got {got:#x}, want {want:#x}\n{}\n{}", c.src, l.asm));
            }
        }
    }
    Ok(c.stores.len())
}

#[test]
fn random_arithmetic() {
    let num = |name: &str| std::env::var(name).ok().and_then(|s| s.parse::<u64>().ok());
    if let Some(seed) = num("OBSIDIAN_AMDGPU_SEED") {
        return check_one(seed, &tables()).map(|_| ()).unwrap_or_else(|e| panic!("{e}"));
    }
    let count = num("OBSIDIAN_AMDGPU_FUZZ").unwrap_or(400);
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get() as u64);
    let one = move |core: u64| {
        let tables = tables();
        (core..count).step_by(cores as usize).map(|seed| check_one(seed, &tables)).sum::<Result<usize, String>>()
    };
    let results: Vec<_> = (0..cores).map(|core| std::thread::spawn(move || one(core))).collect();
    let stores: usize = results.into_iter().map(|r| r.join().unwrap().unwrap_or_else(|e| panic!("{e}"))).sum();
    assert!(stores as u64 > 4 * count, "{stores} results in {count} kernels");
}
