#[allow(unused_imports)]
use super::count_op;
use crate::*;
use obsidian_ir::{IntCC, Opcode, Type};

#[test]
fn test_mem2reg_promotes_loop_stack_slots_and_eliminates_memory_ops() {
    // Compute sum(0..n) using mutable stack slots `i` and `acc`, simulating unoptimized MIR.
    let mut f = Function::export("sum_slots", &[Type::I64], &[Type::I64]);
    let [v_n] = f.params();
    let slot_i = f.stack_slot(8, 8);
    let slot_acc = f.stack_slot(8, 8);
    let zero = f.i64_const(0);
    f.i64_store(slot_i, zero, 0);
    f.i64_store(slot_acc, zero, 0);

    let loop_bb = f.new_block("loop", &[]);
    let body_bb = f.new_block("body", &[]);
    let exit_bb = f.new_block("exit", &[]);
    f.br(loop_bb, &[]);

    let [] = f.switch_to(loop_bb);
    let cur_i = f.i64_load(slot_i, 0);
    let cond = f.i64_cmp(IntCC::Ult, cur_i, v_n);
    f.br_if(cond, body_bb, &[], exit_bb, &[]);

    let [] = f.switch_to(body_bb);
    let b_i = f.i64_load(slot_i, 0);
    let b_acc = f.i64_load(slot_acc, 0);
    let next_acc = f.i64_add(b_acc, b_i);
    let next_i = f.i64_add_imm(b_i, 1);
    f.i64_store(slot_acc, next_acc, 0);
    f.i64_store(slot_i, next_i, 0);
    f.br(loop_bb, &[]);

    let [] = f.switch_to(exit_bb);
    let res = f.i64_load(slot_acc, 0);
    f.ret(&[res]);

    assert_eq!(count_op(&f, Opcode::StackSlot), 2);
    assert_eq!(count_op(&f, Opcode::Load), 4);
    assert_eq!(count_op(&f, Opcode::Store), 4);

    let stats = optimize_function(&mut f, OptLevel::Default);
    assert_eq!(stats.slots_promoted, 2);
    assert_eq!(count_op(&f, Opcode::StackSlot), 0);
    assert_eq!(count_op(&f, Opcode::Load), 0);
    assert_eq!(count_op(&f, Opcode::Store), 0);
    // Loop header should now carry 2 promoted block params (`i` and `acc`).
    assert!(f.blocks.iter().any(|b| b.params.len() == 2));
}

#[test]
fn test_simplify_const_fold_identities_and_strength_reduction() {
    let mut f = Function::export("math_opt", &[Type::I64], &[Type::I64]);
    let [x] = f.params();
    let c0 = f.i64_const(0);
    let c1 = f.i64_const(1);
    let c8 = f.i64_const(8);
    let c4 = f.i64_const(4);
    let c16 = f.i64_const(16);

    let t0 = f.i64_add(x, c0); // -> x
    let t1 = f.i64_mul(t0, c1); // -> x
    let t2 = f.i64_sub(x, x); // -> 0
    let t3 = f.i64_add(t1, t2); // -> x
    let t4 = f.i64_mul(t3, c8); // -> x << 3
    let t5 = f.div_u(Type::I64, t4, c4); // -> (x << 3) >>u 2
    let t6 = f.rem_u(Type::I64, t5, c16); // -> ((x << 3) >>u 2) & 15
    let c10 = f.i64_const(10);
    let c32 = f.i64_const(32);
    let folded = f.i64_add(c10, c32); // -> 42
    let out = f.i64_add(t6, folded);
    f.ret(&[out]);

    let stats = optimize_function(&mut f, OptLevel::Default);
    assert!(stats.insts_simplified > 0);
    assert_eq!(count_op(&f, Opcode::Mul), 0);
    assert_eq!(count_op(&f, Opcode::DivU), 0);
    assert_eq!(count_op(&f, Opcode::RemU), 0);
    assert_eq!(count_op(&f, Opcode::Sub), 0);
    assert_eq!(count_op(&f, Opcode::Shl), 1);
    assert_eq!(count_op(&f, Opcode::ShrU), 1);
    assert_eq!(count_op(&f, Opcode::And), 1);
}

#[test]
fn test_cse_deduplicates_commutative_expressions() {
    let mut f = Function::export("cse_comm", &[Type::I64, Type::I64], &[Type::I64]);
    let [a, b] = f.params();
    let s1 = f.i64_add(a, b);
    let s2 = f.i64_add(b, a); // Commutative duplicate of s1!
    let prod = f.i64_mul(s1, s2);
    f.ret(&[prod]);

    assert_eq!(count_op(&f, Opcode::Add), 2);
    let stats = optimize_function(&mut f, OptLevel::Default);
    assert!(stats.insts_cse_eliminated >= 1);
    assert_eq!(count_op(&f, Opcode::Add), 1);
}

#[test]
fn test_cfg_const_branch_pruning_and_block_merging() {
    let mut f = Function::export("cfg_prune", &[Type::I64], &[Type::I64]);
    let [x] = f.params();
    let then_bb = f.new_block("then", &[]);
    let else_bb = f.new_block("else", &[]);
    let merge_bb = f.new_block("merge", &[Type::I64]);

    let c_true = f.i1_const(true);
    f.br_if(c_true, then_bb, &[], else_bb, &[]);

    let [] = f.switch_to(then_bb);
    let y = f.i64_add_imm(x, 7);
    f.br(merge_bb, &[y]);

    let [] = f.switch_to(else_bb);
    let z = f.i64_add_imm(x, 99);
    f.br(merge_bb, &[z]);

    let [res] = f.switch_to(merge_bb);
    f.ret(&[res]);

    assert_eq!(f.blocks.len(), 4);
    let stats = optimize_function(&mut f, OptLevel::Default);
    assert!(stats.blocks_removed >= 3);
    // Entire function collapses into a single entry block: `return x + 7`!
    assert_eq!(f.blocks.len(), 1);
}

/// Shift amounts are modulo the width of the type, so `i8` 0x81 shifted by 9 is shifted by 1.
#[test]
fn test_narrow_constant_shifts_wrap_at_the_width() {
    for (op, ty, x, by, want) in [
        (Opcode::Shl, Type::I8, 0x81, 9, 0x02),
        (Opcode::ShrU, Type::I8, 0x81, 9, 0x40),
        (Opcode::ShrS, Type::I8, 0x81, 9, 0xc0),
        (Opcode::Shl, Type::I16, 0x8001, 17, 0x0002),
        (Opcode::ShrU, Type::I16, 0x8001, 17, 0x4000),
        (Opcode::ShrU, Type::I32, 0x8000_0001, 33, 0x4000_0000),
    ] {
        let mut func = Function::export("shift", &[], &[]);
        let (a, b) = (func.iconst(ty, x), func.iconst(ty, by));
        // (The builder would fold this itself.)
        let node = obsidian_ir::InstNode { op, flags: 0, args: [a.0, b.0], ..func.insts[a.index()].clone() };
        assert_eq!(crate::simplify::try_fold_const_with(&func, &node, |v| func.const_bits(v)), Some(want), "{op:?} {ty:?}");
    }
}

#[test]
fn test_sccp_cyclic_constant_and_dead_branch_folding() {
    // Classic SCCP case that local constant folding CANNOT solve alone:
    // Loop carries `%k = 7` on entry, checks `if %k == 7` (always true!),
    // and along the taken branch passes `%k` back as `7`, while the dead untaken
    // branch passes `999`. Optimistic SCCP proves `%k == 7` everywhere and collapses
    // the branch + dead path cleanly!
    let mut f = Function::export("sccp_loop", &[Type::I64], &[Type::I64]);
    let [n] = f.params();
    let hdr = f.new_block("hdr", &[Type::I64, Type::I64]);
    let body_t = f.new_block("body_t", &[]);
    let body_f = f.new_block("body_f", &[]);
    let exit = f.new_block("exit", &[]);

    let c0 = f.i64_const(0);
    let c7 = f.i64_const(7);
    f.br(hdr, &[c0, c7]);

    let [i, k] = f.switch_to(hdr);
    let cond_loop = f.i64_cmp(IntCC::Slt, i, n);
    let check = f.new_block("check", &[]);
    f.br_if(cond_loop, check, &[], exit, &[]);

    let [] = f.switch_to(check);
    let is_seven = f.i64_cmp(IntCC::Eq, k, c7);
    f.br_if(is_seven, body_t, &[], body_f, &[]);

    let [] = f.switch_to(body_t);
    let one = f.i64_const(1);
    let i_next = f.i64_add(i, one);
    f.br(hdr, &[i_next, k]);

    let [] = f.switch_to(body_f);
    let c999 = f.i64_const(999);
    f.br(hdr, &[i, c999]);

    let [] = f.switch_to(exit);
    let ans = f.i64_mul(k, c7); // 7 * 7 == 49!
    f.ret(&[ans]);

    assert!(obsidian_ir::verify_function_with_options(&f, obsidian_ir::VerifyOptions::STRICT).is_ok());
    let stats = optimize_function(&mut f, OptLevel::Default);
    assert!(stats.insts_sccp_folded > 0, "SCCP should fold cyclic constant %k == 7");
    assert!(obsidian_ir::verify_function_with_options(&f, obsidian_ir::VerifyOptions::STRICT).is_ok());

    // `body_f` must be completely eliminated, and `ans = k * 7` folded to `49`:
    assert_eq!(count_op(&f, Opcode::Mul), 0, "k * 7 should fold to constant 49");
    let ret_inst = f.blocks.iter().flat_map(|b| b.insts.iter()).find(|&&v| f.insts[v.index()].op == Opcode::Ret).copied().unwrap();
    let ret_val = f.value_lists[f.insts[ret_inst.index()].args[0] as usize][0];
    assert_eq!(f.const_bits(ret_val), Some(49));
}

#[test]
fn test_licm_hoists_invariant_chain_out_of_loop() {
    // Loop sums `acc += (a * b + c) + i` for `i = 0..n`.
    // Both `a * b` and `(a * b) + c` are loop-invariant and must be hoisted into bb0!
    let mut f = Function::export(
        "licm_sum",
        &[Type::I64, Type::I64, Type::I64, Type::I64],
        &[Type::I64],
    );
    let [n, a, b, c] = f.params();
    let hdr = f.new_block("hdr", &[Type::I64, Type::I64]);
    let body = f.new_block("body", &[]);
    let exit = f.new_block("exit", &[]);

    let zero = f.i64_const(0);
    let one = f.i64_const(1);
    f.br(hdr, &[zero, zero]);

    let [i, acc] = f.switch_to(hdr);
    let cond = f.i64_cmp(IntCC::Slt, i, n);
    f.br_if(cond, body, &[], exit, &[]);

    let [] = f.switch_to(body);
    let inv1 = f.i64_mul(a, b);
    let inv2 = f.i64_add(inv1, c);
    let step = f.i64_add(inv2, i);
    let acc_next = f.i64_add(acc, step);
    let i_next = f.i64_add(i, one);
    f.br(hdr, &[i_next, acc_next]);

    let [] = f.switch_to(exit);
    f.ret(&[acc]);

    assert!(obsidian_ir::verify_function_with_options(&f, obsidian_ir::VerifyOptions::STRICT).is_ok());
    let stats = optimize_function(&mut f, OptLevel::Default);
    assert!(stats.insts_licm_hoisted >= 2, "expected both `a * b` and `a * b + c` to be hoisted, got {}", stats.insts_licm_hoisted);
    assert!(obsidian_ir::verify_function_with_options(&f, obsidian_ir::VerifyOptions::STRICT).is_ok());

    // Entry block bb0 must now contain the hoisted `Mul` instruction:
    assert!(
        f.blocks[0].insts.iter().any(|&v| f.insts[v.index()].op == Opcode::Mul),
        "invariant `a * b` must be hoisted into entry preheader bb0"
    );
    // Loop body must no longer contain any `Mul` instruction:
    for bb in f.blocks.iter().skip(1) {
        assert!(
            !bb.insts.iter().any(|&v| f.insts[v.index()].op == Opcode::Mul),
            "loop body should not contain invariant Mul after LICM"
        );
    }
}

#[test]
fn test_memopt_store_to_load_rle_dse_and_alias_safety() {
    // Test 1: Store-to-load forwarding, Redundant Load Elimination, and Dead Store Elimination.
    // Function takes `(p: ptr, x: i64, y: i64) -> i64`:
    //   store [p + 0] = x       // dead store (overwritten before any load/escape)
    //   store [p + 0] = y       // live store
    //   a = load [p + 0]        // forwarded -> y
    //   b = load [p + 8]        // first load from p+8
    //   c = load [p + 8]        // redundant load -> b
    //   return a + b + c
    let mut f = Function::export(
        "memopt_basic",
        &[Type::Ptr, Type::I64, Type::I64],
        &[Type::I64],
    );
    let [p, x, y] = f.params();
    f.i64_store(p, x, 0);
    f.i64_store(p, y, 0);
    let a = f.i64_load(p, 0);
    let p8 = f.ptr_add_imm(p, 8);
    let b = f.i64_load(p8, 0);
    let c = f.i64_load(p, 8);
    let s1 = f.i64_add(a, b);
    let s2 = f.i64_add(s1, c);
    f.ret(&[s2]);

    assert!(obsidian_ir::verify_function_with_options(&f, obsidian_ir::VerifyOptions::STRICT).is_ok());
    let stats = optimize_function(&mut f, OptLevel::Default);
    assert!(
        stats.mem_ops_eliminated >= 3,
        "expected DSE + store-to-load + RLE >= 3, got {}",
        stats.mem_ops_eliminated
    );
    assert_eq!(count_op(&f, Opcode::Store), 1, "first dead store should be eliminated");
    assert_eq!(count_op(&f, Opcode::Load), 1, "forwarded load and redundant load should be eliminated");
    assert!(obsidian_ir::verify_function_with_options(&f, obsidian_ir::VerifyOptions::STRICT).is_ok());

    // Test 2: Alias safety — an unknown pointer store `store [q + 0] = y` must invalidate
    // cached values for `[p + 0]` and must NOT delete the earlier store to `[p + 0]`.
    let mut f_alias = Function::export(
        "memopt_alias",
        &[Type::Ptr, Type::Ptr, Type::I64, Type::I64],
        &[Type::I64],
    );
    let [p, q, x, y] = f_alias.params();
    f_alias.i64_store(p, x, 0);
    f_alias.i64_store(q, y, 0);
    let v = f_alias.i64_load(p, 0);
    f_alias.ret(&[v]);

    let stats_alias = optimize_function(&mut f_alias, OptLevel::Default);
    assert_eq!(stats_alias.mem_ops_eliminated, 0, "may-alias store must prevent forwarding and DSE");
    assert_eq!(count_op(&f_alias, Opcode::Store), 2);
    assert_eq!(count_op(&f_alias, Opcode::Load), 1);
    assert!(obsidian_ir::verify_function_with_options(&f_alias, obsidian_ir::VerifyOptions::STRICT).is_ok());
}

#[test]
fn test_tco_converts_tail_recursive_call_and_respects_stack_slot_safety() {
    // 1. Safe tail-recursive function `sum_down(n, acc)`:
    let mut f = Function::export("sum_down", &[Type::I64, Type::I64], &[Type::I64]);
    let sym_self = obsidian_ir::Sym(0);
    let [n, acc] = f.params();
    let done_bb = f.new_block("done", &[]);
    let rec_bb = f.new_block("rec", &[]);
    let z = f.i64_const(0);
    let is_zero = f.i64_cmp(IntCC::Eq, n, z);
    f.br_if(is_zero, done_bb, &[], rec_bb, &[]);

    let [] = f.switch_to(done_bb);
    f.ret(&[acc]);

    let [] = f.switch_to(rec_bb);
    let n1 = f.i64_add_imm(n, -1);
    let acc1 = f.i64_add(acc, n);
    let res = f.call(sym_self, &[n1, acc1], Type::I64);
    f.ret(&[res]);

    assert!(obsidian_ir::verify_function_with_options(&f, obsidian_ir::VerifyOptions::STRICT).is_ok());
    let stats = optimize_function(&mut f, OptLevel::Default);
    assert_eq!(stats.tail_calls_optimized, 1, "expected Call+Ret to convert to TailCall");
    assert_eq!(count_op(&f, Opcode::Call), 0);
    assert_eq!(count_op(&f, Opcode::TailCall), 1);
    assert!(obsidian_ir::verify_function_with_options(&f, obsidian_ir::VerifyOptions::STRICT).is_ok());

    // 2. Unsafe case: function passes address of its own `StackSlot` to the callee!
    // TCO must NOT fire because destroying the caller frame would dangle the pointer.
    let callee_sym = obsidian_ir::Sym(1);
    let mut f_unsafe = Function::export("no_tco_stack_escape", &[Type::I64], &[Type::I64]);
    let [x] = f_unsafe.params();
    let slot = f_unsafe.stack_slot(8, 8);
    f_unsafe.i64_store(slot, x, 0);
    let r = f_unsafe.call(callee_sym, &[slot], Type::I64);
    f_unsafe.ret(&[r]);

    let stats_unsafe = optimize_function(&mut f_unsafe, OptLevel::Default);
    assert_eq!(stats_unsafe.tail_calls_optimized, 0, "must not TCO when caller has live StackSlot");
    assert_eq!(count_op(&f_unsafe, Opcode::Call), 1);
    assert_eq!(count_op(&f_unsafe, Opcode::TailCall), 0);
}
