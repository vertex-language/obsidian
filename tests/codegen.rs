//! Instruction selection that can be checked from the machine code alone,
//! on any machine: target features turning on instructions, jump tables,
//! and register allocation choices.
//!
//! What a program computes is the filetests' job (`tests/filetests/`, which
//! also build `; features:` variants); this file checks *which* instructions
//! come out.

mod common;

use obsidian::ir::{self, AtomicRmwOp, Function, MemOrder, Module, Type};

fn text(m: &Module) -> Vec<u8> {
    ir::verify_module_with_options(m, ir::VerifyOptions::STRICT).unwrap();
    common::compile(m).unwrap().text
}

fn words(text: &[u8]) -> Vec<u32> {
    text.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn with_features(mut target: ir::Target, flags: &str) -> ir::Target {
    assert!(target.apply_feature_flags(flags), "unknown features `{flags}`");
    target
}

// ---------------------------------------------------------------------------
// AArch64
// ---------------------------------------------------------------------------

fn aarch64_atomics_and_clmul(target: ir::Target) -> Module {
    let mut m = Module::new("features", target);
    let mut f = Function::export("atomics", &[Type::Ptr], &[Type::I64]);
    let [p] = f.params();
    let ten = f.i64_const(10);
    let new = f.i64_const(999);
    let old = f.atomic_rmw(Type::I64, AtomicRmwOp::Add, MemOrder::AcqRel, p, ten);
    let (seen, _) = f.atomic_cas(Type::I64, MemOrder::SeqCst, p, ten, new);
    let r = f.i64_add(old, seen);
    f.ret(&[r]);
    m.add_function(f);
    let mut f = Function::export("clmul", &[Type::I64, Type::I64], &[Type::I64]);
    let [a, b] = f.params();
    let r = f.clmul(Type::I64, a, b);
    f.ret(&[r]);
    m.add_function(f);
    m
}

const LDADDAL_X: (u32, u32) = (0xFFE0_FC00, 0xF8E0_0000);
const CASAL_X: (u32, u32) = (0xFFE0_FC00, 0xC8E0_FC00);
const PMULL_1D: (u32, u32) = (0xFFE0_FC00, 0x0EE0_E000);
const LDAXR_X: (u32, u32) = (0xFFFF_FC00, 0xC85F_FC00);

fn any(words: &[u32], (mask, bits): (u32, u32)) -> bool {
    words.iter().any(|&w| w & mask == bits)
}

/// `+lse` turns read-modify-write and compare-and-swap into single LDADDAL
/// and CASAL instructions, and `+pmull` makes `clmul` a PMULL; without
/// them it's exclusive-load/store loops and a software carry-less multiply.
#[test]
fn aarch64_lse_and_pmull() {
    for base in ["aarch64-linux", "aarch64-macos", "aarch64-windows"] {
        let target = common::cpu_target(base).unwrap().target;
        let plain = words(&text(&aarch64_atomics_and_clmul(target)));
        let featured = words(&text(&aarch64_atomics_and_clmul(with_features(target, "+lse,+pmull"))));
        assert!(any(&featured, LDADDAL_X), "{base} +lse: no LDADDAL");
        assert!(any(&featured, CASAL_X), "{base} +lse: no CASAL");
        assert!(any(&featured, PMULL_1D), "{base} +pmull: no PMULL");
        assert!(!any(&featured, LDAXR_X), "{base} +lse: still an LDAXR loop");
        assert!(!any(&plain, LDADDAL_X) && !any(&plain, PMULL_1D), "{base}: LSE or PMULL without the features");
        assert!(any(&plain, LDAXR_X), "{base}: no LDAXR loop without +lse");
    }
}

/// A dense switch (keys 10..=19, a gap at 15).
fn dense_switch(target: ir::Target) -> Module {
    let mut m = Module::new("switch", target);
    let mut f = Function::export("dense_switch", &[Type::I64, Type::I64], &[Type::I64]);
    let [k, base] = f.params();
    let default = f.new_block("def", &[]);
    let blocks: Vec<_> = (0..10).map(|i| f.new_block(&format!("c{i}"), &[])).collect();
    let cases: Vec<_> = (0..10u64).filter(|&i| i != 5).map(|i| (10 + i, blocks[i as usize])).collect();
    f.switch_int(k, default, &cases);
    let [] = f.switch_to(default);
    let r = f.i64_add_imm(base, -1);
    f.ret(&[r]);
    for (i, &bb) in blocks.iter().enumerate() {
        let [] = f.switch_to(bb);
        let r = f.i64_add_imm(base, 100 * (i as i32 + 1));
        f.ret(&[r]);
    }
    m.add_function(f);
    m
}

/// A dense switch becomes a jump table: an indexed load of a 32-bit offset
/// and an indirect branch, not a chain of compares.
#[test]
fn jump_tables() {
    const LDRSW_REG: (u32, u32) = (0xFFE0_0C00, 0xB8A0_0800);
    const BR: (u32, u32) = (0xFFFF_FC1F, 0xD61F_0000);
    for t in common::cpu_targets() {
        let code = text(&dense_switch(t.target));
        let ok = match t.name {
            n if n.starts_with("aarch64") => {
                let w = words(&code);
                any(&w, LDRSW_REG) && any(&w, BR)
            }
            // `jmp reg` (FF /4 with a register operand).
            n if n.starts_with("x86_64") => code.windows(2).any(|w| w[0] == 0xFF && w[1] & 0xF8 == 0xE0),
            _ => continue,
        };
        assert!(ok, "{}: dense_switch has no jump table", t.name);
    }
}

/// Floating-point values live across calls go in callee-saved D8-D15 on
/// AArch64 (the low halves only are callee-saved, and nothing else is).
#[test]
fn aarch64_fp_values_across_calls_use_d8_to_d15() {
    for base in ["aarch64-linux", "aarch64-macos", "aarch64-windows"] {
        let target = common::cpu_target(base).unwrap().target;
        let mut m = Module::new("fp_across_calls", target);
        let mut clobber = Function::export("fp_clobber", &[Type::F64, Type::F64], &[Type::F64]);
        clobber.attrs.inline = ir::InlineAttr::Never;
        let [x, y] = clobber.params();
        let r = clobber.f64_sub(x, y);
        clobber.ret(&[r]);
        let clobber = m.add_function(clobber);
        let mut f = Function::export("fp_across_calls", &[Type::F64; 4], &[Type::F64]);
        let [a, b, c, d] = f.params();
        let r1 = f.call(clobber, &[a, b], Type::F64);
        let r2 = f.call(clobber, &[c, d], Type::F64);
        let s = f.f64_add(a, b);
        let s = f.f64_add(s, c);
        let s = f.f64_add(s, d);
        let s = f.f64_add(s, r1);
        let s = f.f64_add(s, r2);
        f.ret(&[s]);
        let ra = obsidian::regalloc::allocate_registers(target, &f);
        assert_ne!(ra.dirty_callee_saved_vec_mask, 0, "{base}: values live across calls weren't kept in D8-D15");
        assert_eq!(ra.dirty_callee_saved_vec_mask & !0x0000_FF00, 0, "{base}: callee-saved vector registers outside D8-D15");
        m.add_function(f);
        text(&m);
    }
}

// ---------------------------------------------------------------------------
// x86-64
// ---------------------------------------------------------------------------

/// `popcnt`, `clz`, `ctz` and `clmul` in one module.
fn x86_bit_ops(target: ir::Target) -> Module {
    let mut m = Module::new("bits", target);
    let mut f = Function::export("bit_ops", &[Type::I64, Type::I64], &[Type::I64]);
    let [a, b] = f.params();
    let p = f.popcnt(Type::I64, a);
    let l = f.clz(Type::I64, a);
    let t = f.ctz(Type::I64, b);
    let c = f.clmul(Type::I64, a, b);
    let s = f.i64_add(p, l);
    let s = f.i64_add(s, t);
    let s = f.i64_add(s, c);
    f.ret(&[s]);
    m.add_function(f);
    m
}

/// An `F3 [REX] 0F op` instruction (POPCNT B8, TZCNT BC, LZCNT BD).
fn has_f3_0f(code: &[u8], op: u8) -> bool {
    code.windows(4).any(|w| w[0] == 0xF3 && (w[1] & 0xF0 == 0x40 && w[2] == 0x0F && w[3] == op || w[1] == 0x0F && w[2] == op))
}

/// PCLMULQDQ: `66 [REX] 0F 3A 44`.
fn has_pclmul(code: &[u8]) -> bool {
    code.windows(4).any(|w| w[0] == 0x0F && w[1] == 0x3A && w[2] == 0x44)
        || code.windows(5).any(|w| w[1] == 0x0F && w[2] == 0x3A && w[3] == 0x44)
}

/// `+popcnt`, `+lzcnt`, `+bmi1` and `+pclmul` select POPCNT, LZCNT, TZCNT
/// and PCLMULQDQ; the baseline uses none of them.
#[test]
fn x86_64_bit_instruction_features() {
    for base in ["x86_64-linux", "x86_64-macos", "x86_64-windows"] {
        let target = common::cpu_target(base).unwrap().target;
        let plain = text(&x86_bit_ops(target));
        let featured = text(&x86_bit_ops(with_features(target, "+popcnt,+lzcnt,+bmi1,+pclmul")));
        assert!(has_f3_0f(&featured, 0xB8), "{base} +popcnt: no POPCNT");
        assert!(has_f3_0f(&featured, 0xBD), "{base} +lzcnt: no LZCNT");
        assert!(has_f3_0f(&featured, 0xBC), "{base} +bmi1: no TZCNT");
        assert!(has_pclmul(&featured), "{base} +pclmul: no PCLMULQDQ");
        assert!(!has_f3_0f(&plain, 0xB8) && !has_f3_0f(&plain, 0xBD), "{base}: POPCNT or LZCNT without the features");
        assert!(!has_pclmul(&plain), "{base}: PCLMULQDQ without the feature");
    }
}
