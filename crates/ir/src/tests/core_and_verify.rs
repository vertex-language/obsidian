use alloc::string::ToString;
use crate as ir;

#[test]
fn test_inst_node_is_16_bytes() {
    assert_eq!(core::mem::size_of::<ir::InstNode>(), 16);
    assert_eq!(core::mem::align_of::<ir::InstNode>(), 16);
}

#[test]
fn test_constant_and_identity_folding() {
    let mut f = ir::Function::export("fold_test", &[ir::Type::I64], &[ir::Type::I64]);
    let [v_x] = f.params();

    // 1. `x + 0` folds immediately to `x` without emitting an Add node:
    let v_add0 = f.i64_add_imm(v_x, 0);
    assert_eq!(v_add0, v_x);

    // 2. `const(10) + const(32)` folds immediately to `const(42)`:
    let c10 = f.i64_const(10);
    let c32 = f.i64_const(32);
    let c42 = f.i64_add(c10, c32);
    assert_eq!(f.value_opcode(c42), ir::Opcode::Const);
    assert_eq!(f.const_bits(c42), Some(42));

    // 3. `x ^ x` folds immediately to `const(0)`:
    let v_zero = f.i64_xor(v_x, v_x);
    assert_eq!(f.const_bits(v_zero), Some(0));

    f.ret(&[c42]);
}

#[test]
fn test_multi_value_result_projections() {
    let mut f = ir::Function::export(
        "ovf_and_divrem",
        &[ir::Type::I64, ir::Type::I64],
        &[ir::Type::I64, ir::Type::I64],
    );
    let [v_a, v_b] = f.params();

    let (v_sum, v_ovf) = f.i64_add_ovf_u(v_a, v_b);
    assert_eq!(v_ovf.0, v_sum.0 + 1);
    assert_eq!(f.value_type(v_sum), ir::Type::I64);
    assert_eq!(f.value_type(v_ovf), ir::Type::I1);

    let (v_q, v_r) = f.i64_divrem_u(v_sum, v_b);
    let v_picked = f.i64_select(v_ovf, v_r, v_q);
    f.ret(&[v_picked, v_r]);

    assert_eq!(f.use_count(v_ovf), 1);
    assert_eq!(f.use_count(v_r), 2);
}

#[test]
fn test_targets_and_module_formatting() {
    let s390x = ir::Target::systemz_linux();
    assert!(s390x.is_big_endian());
    assert_eq!(s390x.ptr_bytes(), 8);

    let m68k = ir::Target::m68k_bare();
    assert!(m68k.is_big_endian());
    assert_eq!(m68k.ptr_bytes(), 4);

    let mut m = ir::Module::new("demo", ir::Target::x86_64_linux());
    let cnt = m.add_global_i64("COUNTER", 0, 8);

    let mut f = ir::Function::export("inc_counter", &[], &[ir::Type::I64]);
    let ptr = f.ptr_sym(cnt, 0);
    let one = f.i64_const(1);
    let old = f.atomic_rmw(
        ir::Type::I64,
        ir::AtomicRmwOp::Add,
        ir::MemOrder::Relaxed,
        ptr,
        one,
    );
    f.ret(&[old]);
    m.add_function(f);

    let text = m.to_string();
    assert!(text.contains("module @demo"));
    assert!(text.contains("target arch=x86_64, os=linux, abi=sysv64"));
    assert!(text.contains("global @COUNTER: i64 = 0, align=8"));
    assert!(text.contains("%v0 = ptr.sym @COUNTER"));
    assert!(ir::verify_module_with_options(&m, ir::VerifyOptions::STRICT).is_ok());
}

#[test]
fn test_verifier_accepts_valid_loop_and_multi_result_ir() {
    let mut f = ir::Function::export("sum_loop", &[ir::Type::I64], &[ir::Type::I64]);
    let [n] = f.params();
    let loop_bb = f.new_block("loop", &[ir::Type::I64, ir::Type::I64]);
    let exit_bb = f.new_block("exit", &[ir::Type::I64]);
    let z = f.i64_const(0);
    f.br(loop_bb, &[z, z]);

    let [i, acc] = f.switch_to(loop_bb);
    let (next_acc, ovf) = f.i64_add_ovf_u(acc, i);
    let next_i = f.i64_add_imm(i, 1);
    let cond = f.i64_cmp(ir::IntCC::Ult, next_i, n);
    let c_false = f.i1_const(false);
    let keep_going = f.select(ir::Type::I1, ovf, c_false, cond);
    f.br_if(keep_going, loop_bb, &[next_i, next_acc], exit_bb, &[next_acc]);

    let [res] = f.switch_to(exit_bb);
    f.ret(&[res]);

    assert!(ir::verify_function_with_options(&f, ir::VerifyOptions::STRICT).is_ok());
}

#[test]
fn test_verifier_catches_dominance_edge_and_type_errors() {
    // 1. Missing terminator:
    let mut f1 = ir::Function::export("no_term", &[ir::Type::I64], &[ir::Type::I64]);
    let [x] = f1.params();
    let _ = f1.i64_add_imm(x, 1);
    let errs = ir::verify_function(&f1).unwrap_err();
    assert!(errs.iter().any(|e| e.message.contains("terminator")));

    // 2. Dominance violation: value defined in `then_bb` used in `merge_bb` without block param!
    let mut f2 = ir::Function::export("bad_dom", &[ir::Type::I1, ir::Type::I64], &[ir::Type::I64]);
    let [c, x] = f2.params();
    let then_bb = f2.new_block("then", &[]);
    let else_bb = f2.new_block("else", &[]);
    let merge_bb = f2.new_block("merge", &[]);
    f2.br_if(c, then_bb, &[], else_bb, &[]);

    let [] = f2.switch_to(then_bb);
    let only_in_then = f2.i64_add_imm(x, 10);
    f2.br(merge_bb, &[]);

    let [] = f2.switch_to(else_bb);
    f2.br(merge_bb, &[]);

    let [] = f2.switch_to(merge_bb);
    f2.ret(&[only_in_then]);
    let errs = ir::verify_function(&f2).unwrap_err();
    assert!(errs.iter().any(|e| e.message.contains("does not dominate")));

    // 3. Branch arg type mismatch + return type mismatch:
    let mut f3 = ir::Function::export("bad_types", &[ir::Type::I32], &[ir::Type::I64]);
    let [x32] = f3.params();
    let next_bb = f3.new_block("next", &[ir::Type::I64]);
    f3.br(next_bb, &[x32]);
    let [p64] = f3.switch_to(next_bb);
    let _ = p64;
    f3.ret(&[x32]);
    let errs = ir::verify_function(&f3).unwrap_err();
    assert!(errs.iter().any(|e| e.message.contains("branch arg 0")));
    assert!(errs.iter().any(|e| e.message.contains("Ret value 0")));

    // 4. Strict use_count mismatch:
    let mut f4 = ir::Function::export("bad_uses", &[ir::Type::I64], &[ir::Type::I64]);
    let [a] = f4.params();
    let b = f4.i64_add_imm(a, 1);
    f4.ret(&[b]);
    f4.insts[b.index()].use_count = 99;
    assert!(ir::verify_function(&f4).is_ok());
    let errs = ir::verify_function_with_options(&f4, ir::VerifyOptions::STRICT).unwrap_err();
    assert!(errs.iter().any(|e| e.message.contains("use_count mismatch")));
}

#[test]
fn test_verifier_catches_module_reloc_and_call_sym_errors() {
    let mut m = ir::Module::new("bad_mod", ir::Target::aarch64_macos());
    let data_sym = m.add_const("STR", b"hi", 1);
    // Out-of-bounds data relocation offset:
    m.add_const_reloc(data_sym, 16, data_sym, 0);

    let mut f = ir::Function::export("bad_call", &[], &[]);
    // Calling a Const symbol instead of a Function/ExternFn:
    let _ = f.call(data_sym, &[], ir::Type::Void);
    f.ret(&[]);
    m.add_function(f);

    let errs = ir::verify_module(&m).unwrap_err();
    assert!(errs.iter().any(|e| e.message.contains("exceeding buffer length")));
    assert!(errs.iter().any(|e| e.message.contains("expected Function or ExternFn")));
}
