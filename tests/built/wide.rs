//! Built case: functions with more than 32,767 values, whose third
//! operands live in `wide_aux` slots.

use super::Built;
use crate::{Opt, RunLine};
use obsidian::ir;

pub fn cases() -> Vec<Built> {
    vec![wide_select(), wide_select_inlined()]
}

pub fn run(func: &str, args: &[i64], expected: i64) -> RunLine {
    RunLine { line: 0, func: func.to_string(), args: args.to_vec(), expected: Some(expected) }
}

/// `@wide(%x)`: 40,000 values first, then selects whose conditions are past
/// %32767, so their third operand lives in a `wide_aux` slot rather than in
/// `aux16`. 709 for x = 0, 905 for x = -40000.
fn wide_select() -> Built {
    let mut m = ir::Module::new("wide", ir::Target::x86_64_linux());
    let mut f = ir::Function::export("wide", &[ir::Type::I64], &[ir::Type::I64]);
    let [x] = f.params();
    let mut acc = x;
    for _ in 0..40_000 {
        acc = f.i64_add_imm(acc, 1);
    }
    let ne = f.i64_cmp_imm(ir::IntCC::Ne, acc, 0);
    let eq = f.i64_cmp_imm(ir::IntCC::Eq, acc, 0);
    let seven = f.i64_const(7);
    let nine = f.i64_const(9);
    let s1 = f.select(ir::Type::I64, ne, seven, nine);
    let s2 = f.select(ir::Type::I64, eq, seven, nine);
    let s3 = f.select(ir::Type::I64, ne, nine, seven);
    let hundred = f.i64_const(100);
    let hi = f.i64_mul(s1, hundred);
    let lo = f.i64_add(hi, s2);
    let zero_if_same = f.i64_sub(s3, nine);
    let r = f.i64_add(lo, zero_if_same);
    f.ret(&[r]);
    assert_eq!(f.wide_aux.len(), 2, "two distinct wide conditions, two slots");
    m.add_function(f);
    Built {
        name: "wide_select".into(),
        module: m,
        runs: vec![run("wide", &[0], 709), run("wide", &[-40_000], 905)],
        opts: vec![Opt::O0, Opt::O2],
    }
}

/// Inlining `pick` into a caller with 40,000 values gives its condition one
/// of the caller's wide slots. 709 for x = 0, 907 for x = -40000.
fn wide_select_inlined() -> Built {
    let mut m = ir::Module::new("wide_inline", ir::Target::x86_64_linux());
    let mut pick = ir::Function::local("pick", &[ir::Type::I64], &[ir::Type::I64]);
    let [p] = pick.params();
    let nz = pick.i64_cmp_imm(ir::IntCC::Ne, p, 0);
    let seven = pick.i64_const(7);
    let nine = pick.i64_const(9);
    let s = pick.select(ir::Type::I64, nz, seven, nine);
    pick.ret(&[s]);
    let pick = m.add_function(pick);
    let mut caller = ir::Function::export("caller", &[ir::Type::I64], &[ir::Type::I64]);
    let [x] = caller.params();
    let mut acc = x;
    for _ in 0..40_000 {
        acc = caller.i64_add_imm(acc, 1);
    }
    let r1 = caller.call(pick, &[acc], ir::Type::I64);
    let r2 = caller.call(pick, &[x], ir::Type::I64);
    let hundred = caller.i64_const(100);
    let hi = caller.i64_mul(r1, hundred);
    let r = caller.i64_add(hi, r2);
    caller.ret(&[r]);
    m.add_function(caller);
    Built {
        name: "wide_select_inlined".into(),
        module: m,
        runs: vec![run("caller", &[0], 709), run("caller", &[-40_000], 907)],
        opts: vec![Opt::O0, Opt::O2],
    }
}
