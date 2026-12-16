//! Random control flow: kernels with any reducible flow graph (loops in loops, several exits,
//! `continue`, jumps into shared tails, early returns, traps that do not happen), run in the
//! simulator and, thread by thread, by an interpreter that knows nothing of waves.
//!
//! `OBSIDIAN_AMDGPU_FUZZ=<count>` runs more of them, `OBSIDIAN_AMDGPU_SEED=<n>` just one.

use alloc::vec;

use obsidian_gpu::Cfg;

use super::sim::{Arg, Dispatch, Memory, Program};
use super::*;

/// Output words per thread: one per slot, then what the thread returned with.
const SLOTS: usize = 4;
const WORDS: usize = SLOTS + 4;
const THREADS: usize = 44;
const FUEL: u32 = 7;

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 20) as usize % n
    }

    fn one_in(&mut self, n: usize) -> bool {
        self.below(n) == 0
    }

    fn pick<T: Copy>(&mut self, xs: &[T]) -> T {
        xs[self.below(xs.len())]
    }
}

/// A value: an index into each thread's table. The `i1`s are 0 or 1.
type V = usize;

#[derive(Clone, Debug)]
enum Op {
    Const(i32),
    Arg,
    Thread,
    Bin(&'static str, V, V),
    Cmp(&'static str, V, V),
    Bool(&'static str, V, V),
    Select(V, V, V),
    Ext(V),
    /// Adds to a word of the thread's output; the sum.
    Slot(usize, V),
    /// The same on the stack.
    Stack(V),
    /// 1, by way of a reduction: the wave's maximum is not below the thread's value.
    Max(V),
    /// The value itself: a thread for which it holds knows that it holds for some thread.
    Any(V),
}

#[derive(Clone, Debug)]
enum Term {
    Br(usize, [V; 4]),
    If(V, usize, [V; 4], usize, [V; 4]),
    /// Traps if the fuel is above what a thread starts with.
    Trap(usize, [V; 4]),
    Ret,
}

struct Blk {
    /// `x`, `y`, the fuel left for going around loops, and a boolean.
    params: [V; 4],
    ops: Vec<(V, Op)>,
    term: Term,
}

struct Kernel {
    blocks: Vec<Blk>,
    values: usize,
}

fn generate(r: &mut Rng) -> Kernel {
    let n = 2 + r.below(12);
    // Loops: nested or disjoint runs of blocks, entered at the first.
    let mut loops: Vec<(usize, usize)> = Vec::new();
    for _ in 0..r.below(4) {
        let h = 1 + r.below(n - 1);
        let l = h + r.below(n - h);
        let fits = |&(a, b): &(usize, usize)| l < a || h > b || (h > a && l <= b) || (a > h && b <= l);
        if l + 1 < n && loops.iter().all(fits) {
            loops.push((h, l));
        }
    }
    // Where an edge may go: forward, not into the middle of a loop, or back to the header of
    // a loop around it.
    let forward = |r: &mut Rng, b: usize| {
        let mut t = b + 1 + if r.one_in(2) { 0 } else { r.below(n - b - 1) };
        while let Some(l) = loops.iter().find(|l| t > l.0 && t <= l.1 && !(b >= l.0 && b <= l.1)) {
            t = l.0;
        }
        t
    };
    enum Shape {
        Ret,
        Br(usize),
        If(usize, usize),
        /// Back to a header while there is fuel.
        Again(usize, usize),
        Trap(usize),
    }
    let shapes: Vec<Shape> = (0..n)
        .map(|b| {
            if b + 1 == n || b > 0 && r.one_in(12) {
                return Shape::Ret;
            }
            let around: Vec<usize> = loops.iter().filter(|l| b >= l.0 && b <= l.1).map(|l| l.0).collect();
            let last = loops.iter().find(|l| l.1 == b).map(|l| l.0);
            let next = forward(r, b);
            match last {
                Some(h) => Shape::Again(h, next),
                None if !around.is_empty() && r.one_in(5) => Shape::Again(r.pick(&around), next),
                None if r.one_in(14) => Shape::Trap(next),
                None if r.one_in(4) => Shape::Br(next),
                None => Shape::If(next, forward(r, b)),
            }
        })
        .collect();
    let succs = shapes
        .iter()
        .map(|s| match *s {
            Shape::Ret => vec![],
            Shape::Br(t) | Shape::Trap(t) => vec![t],
            Shape::If(t, e) | Shape::Again(t, e) => vec![t, e],
        })
        .collect();
    let cfg = Cfg::from_succs(succs);

    // Values, of which a block may use those of the blocks that dominate it.
    let mut values = 0;
    let mut new = || {
        values += 1;
        values - 1
    };
    let params: Vec<[V; 4]> = (0..n).map(|_| [new(), new(), new(), new()]).collect();
    let mut made: Vec<(Vec<V>, Vec<V>)> = Vec::new();
    let mut blocks = Vec::new();
    for (b, shape) in shapes.iter().enumerate() {
        let (mut ints, mut bools) = (Vec::new(), Vec::new());
        let mut d = cfg.reachable(b).then(|| cfg.idom(b)).flatten();
        while let Some(x) = d {
            // (`idom` of the entry may be itself.)
            if x >= b {
                break;
            }
            ints.extend(made[x].0.iter().copied());
            bools.extend(made[x].1.iter().copied());
            d = cfg.idom(x).filter(|&y| y != x);
        }
        let [x, y, fuel, flag] = params[b];
        let (mut my_ints, mut my_bools) = (vec![x, y], vec![flag]);
        let mut ops = Vec::new();
        if b == 0 {
            // The entry's "parameters" are made from constants and IDs.
            ops.push((x, if r.one_in(2) { Op::Thread } else { Op::Arg }));
            ops.push((y, Op::Arg));
            ops.push((fuel, Op::Const(FUEL as i32)));
            ops.push((flag, Op::Cmp("ult", x, fuel)));
            let t = new();
            ops.push((t, Op::Thread));
            my_ints.push(t);
        }
        for _ in 0..r.below(6) {
            // Own values half of the time.
            let int = |r: &mut Rng, mine: &[V]| if ints.is_empty() || r.one_in(2) { r.pick(mine) } else { r.pick(&ints) };
            let boolean = |r: &mut Rng, mine: &[V]| if bools.is_empty() || r.one_in(2) { r.pick(mine) } else { r.pick(&bools) };
            let (i, j) = (int(r, &my_ints), int(r, &my_ints));
            let (p, q) = (boolean(r, &my_bools), boolean(r, &my_bools));
            let op = match r.below(16) {
                0 => Op::Const(r.below(9) as i32 - 2),
                1 => Op::Arg,
                2..=5 => Op::Bin(r.pick(&["add", "sub", "xor", "mul", "and", "max.s", "min.u"]), i, j),
                6..=8 => Op::Cmp(r.pick(&["eq", "ne", "slt", "uge", "sgt"]), i, j),
                9 => Op::Bool(r.pick(&["and", "or", "xor"]), p, q),
                10 => Op::Select(p, i, j),
                11 => Op::Ext(p),
                12 => Op::Slot(r.below(SLOTS), i),
                13 => Op::Stack(i),
                14 => Op::Max(i),
                _ => Op::Any(p),
            };
            let v = new();
            if matches!(op, Op::Cmp(..) | Op::Bool(..) | Op::Any(_)) { my_bools.push(v) } else { my_ints.push(v) }
            ops.push((v, op));
        }
        // A condition that differs between threads, and one bit of it, so that both ways happen.
        let args = |r: &mut Rng, fuel: V| {
            let all: Vec<V> = my_ints.iter().chain(&ints).copied().collect();
            let flags: Vec<V> = my_bools.iter().chain(&bools).copied().collect();
            [r.pick(&all), r.pick(&all), fuel, r.pick(&flags)]
        };
        let term = match *shape {
            Shape::Ret => Term::Ret,
            Shape::Br(t) => Term::Br(t, args(r, fuel)),
            Shape::Trap(t) => Term::Trap(t, args(r, fuel)),
            Shape::If(t, e) => {
                let (ta, ea) = (args(r, fuel), args(r, fuel));
                let c = if r.one_in(3) { r.pick(&my_bools) } else { bit(r, &mut ops, &mut new, &my_ints) };
                Term::If(c, t, ta, e, ea)
            }
            Shape::Again(h, e) => {
                let (one, less, zero, left) = (new(), new(), new(), new());
                let (ta, ea) = (args(r, less), args(r, fuel));
                ops.push((one, Op::Const(1)));
                ops.push((less, Op::Bin("sub", fuel, one)));
                ops.push((zero, Op::Const(0)));
                ops.push((left, Op::Cmp("ne", fuel, zero)));
                let c = if r.one_in(4) {
                    left
                } else {
                    let (c, both) = (bit(r, &mut ops, &mut new, &my_ints), new());
                    ops.push((both, Op::Bool("and", c, left)));
                    both
                };
                // The way back first or second.
                if r.one_in(2) {
                    Term::If(c, h, ta, e, ea)
                } else {
                    let (one, not) = (new(), new());
                    ops.push((one, Op::Cmp("eq", fuel, fuel)));
                    ops.push((not, Op::Bool("xor", c, one)));
                    Term::If(not, e, ea, h, ta)
                }
            }
        };
        made.push((my_ints, my_bools));
        blocks.push(Blk { params: params[b], ops, term });
    }
    Kernel { blocks, values }
}

/// Whether bit `k` of some value of the block is set.
fn bit(r: &mut Rng, ops: &mut Vec<(V, Op)>, new: &mut impl FnMut() -> V, ints: &[V]) -> V {
    let (k, b, zero, c) = (new(), new(), new(), new());
    ops.push((k, Op::Const(1 << r.below(4))));
    ops.push((b, Op::Bin("and", r.pick(ints), k)));
    ops.push((zero, Op::Const(0)));
    ops.push((c, Op::Cmp("ne", b, zero)));
    c
}

fn text(k: &Kernel) -> String {
    let mut s = String::from("\nexport kernel fn @k(%out: ptr(device, i32), %n: i32) {\n");
    let args = |a: &[V; 4]| format!("(%v{}, %v{}, %v{}, %v{})", a[0], a[1], a[2], a[3]);
    for (b, blk) in k.blocks.iter().enumerate() {
        let p = blk.params;
        if b == 0 {
            s.push_str("b0:\n    %tid = gpu.thread_id.x\n    %stack = stack.slot size=4, align=4\n    %z = i32.const 0\n    i32.store %stack, %z\n");
            s.push_str(&format!("    %row = i32.const {}\n    %at = i32.mul %tid, %row\n    %at64 = i64.ext.u %at\n    %o = ptr.add %out, %at64\n", 4 * WORDS));
        } else {
            s.push_str(&format!("b{b}(%v{}: i32, %v{}: i32, %v{}: i32, %v{}: i1):\n", p[0], p[1], p[2], p[3]));
        }
        for (v, op) in &blk.ops {
            s.push_str(&match op {
                Op::Const(c) => format!("    %v{v} = i32.const {c}\n"),
                // (Not a plain copy, which the IR has no instruction for.)
                Op::Arg => format!("    %v{v}a = i32.const 3\n    %v{v} = i32.add %n, %v{v}a\n"),
                Op::Thread => format!("    %v{v} = gpu.thread_id.x\n"),
                Op::Bin(o, a, b) => format!("    %v{v} = i32.{o} %v{a}, %v{b}\n"),
                Op::Cmp(o, a, b) => format!("    %v{v} = i32.cmp.{o} %v{a}, %v{b}\n"),
                Op::Bool(o, a, b) => format!("    %v{v} = i1.{o} %v{a}, %v{b}\n"),
                Op::Select(c, a, b) => format!("    %v{v} = i32.select %v{c}, %v{a}, %v{b}\n"),
                Op::Ext(c) => format!("    %v{v} = i32.ext.u %v{c}\n"),
                Op::Slot(i, a) => format!(
                    "    %v{v}a = i32.load %o, offset={0}\n    %v{v} = i32.add %v{v}a, %v{a}\n    i32.store %o, %v{v}, offset={0}\n",
                    4 * i
                ),
                Op::Stack(a) => format!("    %v{v}a = i32.load %stack\n    %v{v} = i32.add %v{v}a, %v{a}\n    i32.store %stack, %v{v}\n"),
                Op::Max(a) => format!("    %v{v}a = i32.gpu.reduce.max_s %v{a}\n    %v{v}b = i32.cmp.sge %v{v}a, %v{a}\n    %v{v} = i32.ext.u %v{v}b\n"),
                Op::Any(c) => format!("    %v{v}a = gpu.any %v{c}\n    %v{v} = i1.and %v{v}a, %v{c}\n"),
            });
        }
        s.push_str(&match &blk.term {
            Term::Br(t, a) => format!("    br b{t}{}\n", args(a)),
            Term::If(c, t, a, e, d) => format!("    br_if %v{c}, b{t}{}, b{e}{}\n", args(a), args(d)),
            Term::Trap(t, a) => format!("    %f{b} = i32.const {FUEL}\n    %g{b} = i32.cmp.ugt %v{}, %f{b}\n    br_if %g{b}, bad, b{t}{}\n", p[2], args(a)),
            Term::Ret => {
                let mut s = String::new();
                for (i, v) in p[..3].iter().enumerate() {
                    s.push_str(&format!("    i32.store %o, %v{v}, offset={}\n", 4 * (SLOTS + i)));
                }
                s.push_str(&format!("    %e{b} = i32.ext.u %v{}\n    i32.store %o, %e{b}, offset={}\n    ret\n", p[3], 4 * (SLOTS + 3)));
                s
            }
        });
    }
    if k.blocks.iter().any(|b| matches!(b.term, Term::Trap(..))) {
        s.push_str("bad:\n    trap bounds_check\n");
    }
    s.push_str("}\n");
    s
}

/// What thread `tid` leaves in its output words.
fn interpret(k: &Kernel, tid: u32, n: u32) -> Vec<u32> {
    let mut v = vec![0u32; k.values];
    let mut out = vec![0u32; WORDS];
    let mut stack = 0u32;
    let mut b = 0;
    loop {
        let blk = &k.blocks[b];
        for &(d, ref op) in &blk.ops {
            v[d] = match *op {
                Op::Const(c) => c as u32,
                Op::Arg => n.wrapping_add(3),
                Op::Thread => tid,
                Op::Bin(o, a, b) => {
                    let (a, b) = (v[a], v[b]);
                    match o {
                        "add" => a.wrapping_add(b),
                        "sub" => a.wrapping_sub(b),
                        "xor" => a ^ b,
                        "mul" => a.wrapping_mul(b),
                        "and" => a & b,
                        "max.s" => (a as i32).max(b as i32) as u32,
                        _ => a.min(b),
                    }
                }
                Op::Cmp(o, a, b) => {
                    let (a, b) = (v[a], v[b]);
                    u32::from(match o {
                        "eq" => a == b,
                        "ne" => a != b,
                        "slt" => (a as i32) < b as i32,
                        "sgt" => a as i32 > b as i32,
                        "ult" => a < b,
                        _ => a >= b,
                    })
                }
                Op::Bool(o, a, b) => match o {
                    "and" => v[a] & v[b],
                    "or" => v[a] | v[b],
                    _ => v[a] ^ v[b],
                },
                Op::Select(c, a, b) => if v[c] != 0 { v[a] } else { v[b] },
                Op::Ext(c) | Op::Any(c) => v[c],
                Op::Slot(i, a) => {
                    out[i] = out[i].wrapping_add(v[a]);
                    out[i]
                }
                Op::Stack(a) => {
                    stack = stack.wrapping_add(v[a]);
                    stack
                }
                Op::Max(_) => 1,
            };
        }
        let (to, args) = match &blk.term {
            Term::Br(t, a) | Term::Trap(t, a) => (*t, a),
            Term::If(c, t, a, e, d) => if v[*c] != 0 { (*t, a) } else { (*e, d) },
            Term::Ret => {
                for i in 0..4 {
                    out[SLOTS + i] = v[blk.params[i]];
                }
                return out;
            }
        };
        let vals = args.map(|a| v[a]);
        for (p, x) in k.blocks[to].params.iter().zip(vals) {
            v[*p] = x;
        }
        b = to;
    }
}

fn random(seed: u64) -> (Rng, Kernel) {
    let mut r = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    (0..8).for_each(|_| _ = r.below(2));
    let k = generate(&mut r);
    (r, k)
}

/// A few of them, for the tests that check listings.
pub(super) fn sources() -> Vec<String> {
    (0..12).map(|seed| text(&random(seed).1)).collect()
}

fn check_one(seed: u64) -> Result<(), String> {
    each_cpu(|cpu| check_here(seed).map_err(|e| format!("{cpu}: {e}"))).into_iter().collect()
}

fn check_here(seed: u64) -> Result<(), String> {
    let (mut r, k) = random(seed);
    let src = text(&k);
    let l = crate::lower_module(&module(&src), &AmdgpuOptions::default()).map_err(|e| format!("{e}\n{src}"))?;
    let n = r.below(40) as u32;
    let ker = &l.object.kernels[0];
    let prog = Program::from_asm(super::sim::arch_of(&l), &l.asm, "k")?;
    let fail = |e: String| format!("seed {seed}, n = {n}: {e}\n{src}\n{}", l.asm);
    let errs = check::check(&prog, &ker.descriptor, &ker.meta);
    if !errs.is_empty() {
        return Err(fail(errs.join("\n")));
    }
    let mut mem = Memory::new();
    let out = mem.alloc(vec![0; 4 * WORDS * THREADS]);
    let (args, groups, size) = ([Arg::Buffer(out), Arg::U32(n)], [1, 1, 1], [THREADS as u32, 1, 1]);
    let job = jobs::before(&l, "k", &args, groups, size, &mem);
    Dispatch { prog: &prog, kd: ker.descriptor, meta: &ker.meta, args: &args, groups, size }.run(&mut mem).map_err(fail)?;
    jobs::after(job, &args, &mut mem)?;
    let got = read_u32s(mem.get(out));
    for t in 0..THREADS {
        let want = interpret(&k, t as u32, n);
        if got[t * WORDS..][..WORDS] != want {
            return Err(fail(format!("thread {t}: got {:?}, want {want:?}", &got[t * WORDS..][..WORDS])));
        }
    }
    Ok(())
}

#[test]
fn random_control_flow() {
    let num = |name: &str| std::env::var(name).ok().and_then(|s| s.parse::<u64>().ok());
    if let Some(seed) = num("OBSIDIAN_AMDGPU_SEED") {
        return check_one(seed).unwrap_or_else(|e| panic!("{e}"));
    }
    for seed in 0..num("OBSIDIAN_AMDGPU_FUZZ").unwrap_or(500) {
        check_one(seed).unwrap_or_else(|e| panic!("{e}"));
    }
}
