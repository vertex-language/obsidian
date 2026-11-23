#[allow(unused_imports)]
use super::count_op;
use crate::*;
use obsidian_ir::{IntCC, Opcode, Type};

#[test]
fn test_sroa_splits_struct_slot_and_promotes_fields_to_ssa() {
    // Simulate a 24-byte struct `{ a: i64 @ 0, b: i32 @ 8, c: i64 @ 16 }` on the stack
    // accessed via both direct offset Loads/Stores and `ptr.add` projections across a loop!
    let mut f = Function::export("struct_loop", &[Type::I64], &[Type::I64]);
    let [n] = f.params();
    let st = f.stack_slot(24, 8);
    let p_b = f.ptr_add_imm(st, 8);
    let p_c = f.ptr_add_imm(st, 16);
    let z64 = f.i64_const(0);
    let one32 = f.i32_const(1);
    f.i64_store(st, z64, 0);
    f.i32_store(p_b, one32, 0);
    f.i64_store(p_c, z64, 0);

    let loop_bb = f.new_block("loop", &[]);
    let body_bb = f.new_block("body", &[]);
    let exit_bb = f.new_block("exit", &[]);
    f.br(loop_bb, &[]);

    let [] = f.switch_to(loop_bb);
    let cur_a = f.i64_load(st, 0);
    let cond = f.i64_cmp(IntCC::Ult, cur_a, n);
    f.br_if(cond, body_bb, &[], exit_bb, &[]);

    let [] = f.switch_to(body_bb);
    let a_v = f.i64_load(st, 0);
    let b_v = f.i32_load(p_b, 0);
    let c_v = f.i64_load(st, 16); // mixed direct offset & ptr_add to offset 16!
    let b_ext = f.ext_u(Type::I64, b_v);
    let new_c = f.i64_add(c_v, b_ext);
    let new_a = f.i64_add_imm(a_v, 1);
    f.i64_store(p_c, new_c, 0);
    f.i64_store(st, new_a, 0);
    f.br(loop_bb, &[]);

    let [] = f.switch_to(exit_bb);
    let final_c = f.i64_load(p_c, 0);
    f.ret(&[final_c]);

    assert!(obsidian_ir::verify_function_with_options(&f, obsidian_ir::VerifyOptions::STRICT).is_ok());

    let stats = optimize_function(&mut f, OptLevel::Default);
    assert_eq!(stats.slots_sroa_split, 1);
    assert_eq!(stats.slots_promoted, 3);
    assert_eq!(count_op(&f, Opcode::StackSlot), 0);
    assert_eq!(count_op(&f, Opcode::Load), 0);
    assert_eq!(count_op(&f, Opcode::Store), 0);
    assert!(obsidian_ir::verify_function_with_options(&f, obsidian_ir::VerifyOptions::STRICT).is_ok());
}

#[test]
fn test_sroa_respects_overlapping_union_accesses() {
    // Overlapping i64 @ 0 and i32 @ 4 must NOT be split by SROA:
    let mut f = Function::export("union_slot", &[Type::I64], &[Type::I32]);
    let [x] = f.params();
    let slot = f.stack_slot(8, 8);
    f.i64_store(slot, x, 0);
    let hi = f.i32_load(slot, 4);
    f.ret(&[hi]);

    let stats = optimize_function(&mut f, OptLevel::Default);
    assert_eq!(stats.slots_sroa_split, 0);
    assert_eq!(count_op(&f, Opcode::StackSlot), 1);
    assert!(obsidian_ir::verify_function_with_options(&f, obsidian_ir::VerifyOptions::STRICT).is_ok());
}

#[test]
fn test_sroa_scalarizes_stack_memcopy_and_memfill_into_ssa() {
    // 24-byte struct `{ a: i32 (0), pad (4..8), b: i64 (8), c: f64 (16) }`:
    // Zero-initialized via `mem.fill`, fields written, copied to `s2` via `mem.copy`,
    // modified in `s2`, and loaded back. Both stack slots and both mem ops must vanish into SSA!
    let mut f = Function::export("struct_copy_fill", &[Type::I32, Type::I64, Type::F64], &[Type::I64]);
    let [a_in, b_in, c_in] = f.params();
    let s1 = f.stack_slot(24, 8);
    let s2 = f.stack_slot(24, 8);
    let zero_b = f.i8_const(0);
    f.mem_fill_imm(s1, zero_b, 24);
    f.i32_store(s1, a_in, 0);
    f.f64_store(s1, c_in, 16);
    f.mem_copy_imm(s2, s1, 24);
    let b_cur = f.i64_load(s2, 8);
    let b_new = f.i64_add(b_cur, b_in);
    f.i64_store(s2, b_new, 8);

    let a_out = f.i32_load(s2, 0);
    let a_ext = f.ext_s(Type::I64, a_out);
    let b_out = f.i64_load(s2, 8);
    let c_out = f.f64_load(s2, 16);
    let c_int = f.from_float_trunc_s(Type::I64, c_out);
    let s01 = f.i64_add(a_ext, b_out);
    let total = f.i64_add(s01, c_int);
    f.ret(&[total]);

    let stats = optimize_function(&mut f, OptLevel::Default);
    assert!(stats.slots_sroa_split > 0);
    assert!(stats.slots_promoted > 0);
    let live_ops: alloc::vec::Vec<Opcode> = f
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter().map(|v| f.insts[v.index()].op))
        .collect();
    assert!(!live_ops.contains(&Opcode::StackSlot), "all aggregate StackSlots must promote: {live_ops:?}");
    assert!(!live_ops.contains(&Opcode::MemCopy), "MemCopy must be scalarized: {live_ops:?}");
    assert!(!live_ops.contains(&Opcode::MemFill), "MemFill must be scalarized: {live_ops:?}");
    assert!(obsidian_ir::verify_function_with_options(&f, obsidian_ir::VerifyOptions::STRICT).is_ok());

    // One-sided `mem.copy(local_slot, ext_ptr, 16)`: copying from an external pointer parameter
    // into a non-escaping local struct must also scalarize and eliminate `local_slot`!
    let mut f2 = Function::export("copy_from_ext_ptr", &[Type::Ptr], &[Type::I64]);
    let [ext_ptr] = f2.params();
    let local = f2.stack_slot(16, 8);
    f2.mem_copy_imm(local, ext_ptr, 16);
    let x0 = f2.i64_load(local, 0);
    let x1 = f2.i64_load(local, 8);
    let sum = f2.i64_add(x0, x1);
    f2.ret(&[sum]);

    optimize_function(&mut f2, OptLevel::Default);
    let live_ops2: alloc::vec::Vec<Opcode> = f2
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter().map(|v| f2.insts[v.index()].op))
        .collect();
    assert!(!live_ops2.contains(&Opcode::StackSlot), "local StackSlot must vanish: {live_ops2:?}");
    assert!(!live_ops2.contains(&Opcode::MemCopy), "one-sided MemCopy must scalarize: {live_ops2:?}");
    assert!(obsidian_ir::verify_function_with_options(&f2, obsidian_ir::VerifyOptions::STRICT).is_ok());
}

#[test]
fn test_sroa_and_mem2reg_promote_i128_and_v128_slots() {
    let mut f = Function::export(
        "promote_16b_slots",
        &[Type::I1, Type::I128, Type::V128],
        &[Type::I128],
    );
    let [cond, a128, v_in] = f.params();
    // 32-byte aggregate holding `{ x: i128 (0), v: v128 (16) }` plus a standalone 16-byte `i128` slot:
    let agg = f.stack_slot(32, 16);
    let acc_slot = f.stack_slot(16, 16);
    f.i128_store(agg, a128, 0);
    f.v128_store(agg, v_in, 16);
    let init = f.i128_const(10);
    f.i128_store(acc_slot, init, 0);

    let then_bb = f.new_block("then", &[]);
    let else_bb = f.new_block("else", &[]);
    let merge_bb = f.new_block("merge", &[]);
    f.br_if(cond, then_bb, &[], else_bb, &[]);

    let [] = f.switch_to(then_bb);
    let cur = f.i128_load(agg, 0);
    let cur_v = f.v128_load(agg, 16);
    let doubled_v = f.v128_add(obsidian_ir::SimdLane::I64x2, cur_v, cur_v);
    f.v128_store(agg, doubled_v, 16);
    let one = f.i128_const(1);
    let next = f.i128_add(cur, one);
    f.i128_store(acc_slot, next, 0);
    f.br(merge_bb, &[]);

    let [] = f.switch_to(else_bb);
    let two = f.i128_const(2);
    let cur2 = f.i128_load(acc_slot, 0);
    let next2 = f.i128_add(cur2, two);
    f.i128_store(acc_slot, next2, 0);
    f.br(merge_bb, &[]);

    let [] = f.switch_to(merge_bb);
    let final_acc = f.i128_load(acc_slot, 0);
    let final_v = f.v128_load(agg, 16);
    let lane0 = f.v128_extract_lane(obsidian_ir::SimdLane::I64x2, final_v, 0);
    let lane0_128 = f.ext_u(Type::I128, lane0);
    let res = f.i128_add(final_acc, lane0_128);
    f.ret(&[res]);

    optimize_function(&mut f, OptLevel::Default);
    let has_slot = f.blocks.iter().any(|b| {
        b.insts
            .iter()
            .any(|v| f.insts[v.index()].op == Opcode::StackSlot)
    });
    assert!(!has_slot, "all 16-byte I128 and V128 slots must be promoted to SSA");
    let has_i128_bp = f.blocks[1..]
        .iter()
        .any(|b| b.params.iter().any(|p| f.insts[p.index()].ty == Type::I128));
    let has_v128_bp = f.blocks[1..]
        .iter()
        .any(|b| b.params.iter().any(|p| f.insts[p.index()].ty == Type::V128));
    assert!(has_i128_bp, "expected promoted Type::I128 BlockParam at merge");
    assert!(has_v128_bp, "expected promoted Type::V128 BlockParam at merge");
    assert!(obsidian_ir::verify_function_with_options(&f, obsidian_ir::VerifyOptions::STRICT).is_ok());
}

#[test]
fn test_mem2reg_brtable_critical_edge_splitting() {
    // Switch with `default` AND `case 2` jumping directly to `bb_merge` (critical edges),
    // while `case 0` and `case 1` mutate `slot` before branching to `bb_merge`:
    let mut f = Function::export("switch_promote", &[Type::I64], &[Type::I64]);
    let [sel] = f.params();
    let slot = f.stack_slot(8, 8);
    let init = f.i64_const(100);
    f.i64_store(slot, init, 0);

    let arm0 = f.new_block("arm0", &[]);
    let arm1 = f.new_block("arm1", &[]);
    let merge = f.new_block("merge", &[]);

    f.br_table(sel, merge, &[arm0, arm1, merge]);

    let [] = f.switch_to(arm0);
    let v0 = f.i64_const(200);
    f.i64_store(slot, v0, 0);
    f.br(merge, &[]);

    let [] = f.switch_to(arm1);
    let cur = f.i64_load(slot, 0);
    let v1 = f.i64_add_imm(cur, 55);
    f.i64_store(slot, v1, 0);
    f.br(merge, &[]);

    let [] = f.switch_to(merge);
    let out = f.i64_load(slot, 0);
    f.ret(&[out]);

    let promoted = mem2reg::promote_stack_slots(&mut f);
    recompute_use_counts(&mut f);
    assert_eq!(promoted, 1, "StackSlot across BrTable critical edges must be promoted");
    let has_slot = f.blocks.iter().any(|b| {
        b.insts
            .iter()
            .any(|v| f.insts[v.index()].op == Opcode::StackSlot)
    });
    assert!(!has_slot, "StackSlot must be completely eliminated");
    assert!(
        !f.blocks[merge.index()].params.is_empty(),
        "merge block must have a promoted BlockParam"
    );
    obsidian_ir::verify_function_with_options(&f, obsidian_ir::VerifyOptions::STRICT)
        .expect("strict verification must pass after BrTable critical-edge split");
}

#[test]
fn test_sroa_overlapping_self_memmove_preserves_field_order() {
    // 12-byte struct `[a: i32 (0), b: i32 (4), c: i32 (8)]` with overlapping `mem.move(s+4, s+0, 8)`:
    // SROA loads `s+0` and `s+4` BEFORE storing to `s+4` and `s+8`, so `c` receives old `b` (not old `a`!).
    let mut f = Function::export("self_memmove", &[Type::I32, Type::I32], &[Type::I32]);
    let [a, b] = f.params();
    let s = f.stack_slot(12, 4);
    f.i32_store(s, a, 0);
    f.i32_store(s, b, 4);
    let dst = f.ptr_add_imm(s, 4);
    let len8 = f.i64_const(8);
    f.mem_move(dst, s, len8);
    let out_b = f.i32_load(s, 4);
    let out_c = f.i32_load(s, 8);
    let sum = f.i32_add(out_b, out_c);
    f.ret(&[sum]);

    optimize_function(&mut f, OptLevel::Default);
    assert_eq!(count_op(&f, Opcode::StackSlot), 0, "self-memmove struct must promote to SSA");
    assert_eq!(count_op(&f, Opcode::MemCopy), 0, "self-memmove must be scalarized");
    obsidian_ir::verify_function_with_options(&f, obsidian_ir::VerifyOptions::STRICT).unwrap();
}

#[test]
fn test_sroa_nonzero_memfill_and_i1_guard() {
    // 1. Non-zero `0xAA` MemFill into `{ i16, i32, i64, i128 }` promotes completely to SSA:
    let mut f = Function::export("nonzero_fill", &[], &[Type::I64]);
    let s = f.stack_slot(32, 16);
    let b_aa = f.i8_const(0xAAu8 as i8);
    f.mem_fill_imm(s, b_aa, 32);
    let v16 = f.i16_load(s, 0);
    let v32 = f.i32_load(s, 4);
    let v64 = f.i64_load(s, 8);
    let v128 = f.i128_load(s, 16);
    let e16 = f.ext_u(Type::I64, v16);
    let e32 = f.ext_u(Type::I64, v32);
    let t128 = f.trunc(Type::I64, v128);
    let s0 = f.i64_add(e16, e32);
    let s1 = f.i64_add(v64, t128);
    let out = f.i64_add(s0, s1);
    f.ret(&[out]);

    optimize_function(&mut f, OptLevel::Default);
    assert_eq!(count_op(&f, Opcode::StackSlot), 0);
    assert_eq!(count_op(&f, Opcode::MemFill), 0);
    obsidian_ir::verify_function_with_options(&f, obsidian_ir::VerifyOptions::STRICT).unwrap();

    // 2. Non-boolean `0xFF` MemFill on a slot with a `Type::I1` field must NOT silently corrupt I1:
    let mut f_i1 = Function::export("fill_i1_guard", &[], &[Type::I1]);
    let s_i1 = f_i1.stack_slot(8, 8);
    let b_ff = f_i1.i8_const(-1);
    f_i1.mem_fill_imm(s_i1, b_ff, 8);
    let flag = f_i1.load(Type::I1, s_i1, 0);
    f_i1.ret(&[flag]);

    optimize_function(&mut f_i1, OptLevel::Default);
    assert_eq!(count_op(&f_i1, Opcode::MemFill), 1, "I1 guard must keep 0xFF MemFill intact");
    obsidian_ir::verify_function_with_options(&f_i1, obsidian_ir::VerifyOptions::STRICT).unwrap();
}

#[test]
fn test_mem2reg_brtable_inside_loop_critical_edge_splitting() {
    // Loop header dispatches via `BrTable` where `default` and `case 2` loop directly back to `hdr`,
    // while `case 0` mutates `acc` and loops back, and `case 1` exits:
    let mut f = Function::export("loop_switch", &[Type::I64], &[Type::I64]);
    let [sel] = f.params();
    let acc = f.stack_slot(8, 8);
    let init = f.i64_const(1);
    f.i64_store(acc, init, 0);

    let hdr = f.new_block("hdr", &[]);
    let arm0 = f.new_block("arm0", &[]);
    let exit = f.new_block("exit", &[]);
    f.br(hdr, &[]);

    let [] = f.switch_to(hdr);
    f.br_table(sel, hdr, &[arm0, exit, hdr]);

    let [] = f.switch_to(arm0);
    let cur = f.i64_load(acc, 0);
    let nxt = f.i64_add_imm(cur, 3);
    f.i64_store(acc, nxt, 0);
    f.br(hdr, &[]);

    let [] = f.switch_to(exit);
    let res = f.i64_load(acc, 0);
    f.ret(&[res]);

    optimize_function(&mut f, OptLevel::Default);
    assert_eq!(count_op(&f, Opcode::StackSlot), 0, "loop BrTable StackSlot must promote");
    obsidian_ir::verify_function_with_options(&f, obsidian_ir::VerifyOptions::STRICT).unwrap();
}
