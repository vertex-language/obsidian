#[allow(unused_imports)]
use crate::{compile_function, compile_module};
use obsidian_ir as ir;

#[test]
fn test_slice_len_aarch64_codegen() {
    let mut f = ir::Function::export("Slice_len", &[ir::Type::Ptr], &[ir::Type::I64]);
    let [v_self] = f.params();
    let v_n = f.i64_load(v_self, 8);
    f.ret(&[v_n]);

    let compiled = compile_function(ir::Target::aarch64_macos(), &f);
    assert_eq!(compiled.code.len(), 8);
    let w0 = u32::from_le_bytes(compiled.code[0..4].try_into().unwrap());
    let w1 = u32::from_le_bytes(compiled.code[4..8].try_into().unwrap());
    assert_eq!(w0, 0xF940_0400); // ldr x0, [x0, #8]
    assert_eq!(w1, 0xD65F_03C0); // ret
}

#[test]
fn test_stp_store_pair_fusion() {
    let mut f = ir::Function::export(
        "store_pair",
        &[ir::Type::Ptr, ir::Type::I64, ir::Type::I64],
        &[],
    );
    let [v_ptr, v_a, v_b] = f.params();
    f.i64_store(v_ptr, v_a, 0);
    f.i64_store(v_ptr, v_b, 8);
    f.ret(&[]);

    let compiled = compile_function(ir::Target::aarch64_macos(), &f);
    // Two 8-byte stores fused into 1 `stp x1, x2, [x0, #0]` + `ret` = 8 bytes total!
    assert_eq!(compiled.code.len(), 8);
    let w0 = u32::from_le_bytes(compiled.code[0..4].try_into().unwrap());
    assert_eq!(w0, 0xA900_0801); // stp x1, x2, [x0]
}

#[test]
fn test_adrp_and_bl_relocations() {
    let mut m = ir::Module::new("aarch64_reloc", ir::Target::aarch64_macos());
    let cnt_sym = m.add_global_i64("COUNTER", 0, 8);
    let ext_sym = m.add_extern_fn("helper", ir::CallConv::C, &[ir::Type::Ptr], &[ir::Type::I64], false);

    let mut f = ir::Function::export("call_with_global", &[], &[ir::Type::I64]);
    let v_ptr = f.ptr_sym(cnt_sym, 0);
    let v_res = f.call(ext_sym, &[v_ptr], ir::Type::I64);
    f.ret(&[v_res]);
    m.add_function(f);

    let art = compile_module(&m);
    // 3 relocations: ADRP Page21, ADD PageOff12, and BL Call26:
    assert_eq!(art.relocs.len(), 3);
}

#[test]
fn test_aarch64_stack_slot_stp_ldp_and_subword_loads() {
    let mut f = ir::Function::export(
        "stack_slot_pair_and_bytes",
        &[ir::Type::I64, ir::Type::I64],
        &[ir::Type::I64],
    );
    let [v_a, v_b] = f.params();
    let slot_pair = f.stack_slot(16, 8);
    let slot_byte = f.stack_slot(1, 1);

    // Two adjacent 8-byte stores to `slot_pair` fuse into 1 `stp x0, x1, [sp, #off]`:
    f.i64_store(slot_pair, v_a, 0);
    f.i64_store(slot_pair, v_b, 8);

    let c_byte = f.i8_const(-10);
    f.i8_store(slot_byte, c_byte, 0);

    let l0 = f.i64_load(slot_pair, 0);
    let l1 = f.i64_load(slot_pair, 8);
    let lb = f.load_ext(ir::Type::I64, ir::LoadExtKind::S8, slot_byte, 0);

    let sum0 = f.i64_add(l0, l1);
    let sum1 = f.i64_add(sum0, lb);
    f.ret(&[sum1]);

    let compiled = compile_function(ir::Target::aarch64_macos(), &f);
    assert_eq!(compiled.code.len() % 4, 0);
}

#[test]
fn test_aarch64_phase2_checked_arith_shifts_casts_switch_and_calls() {
    let mut f = ir::Function::export(
        "phase2_aarch64_all",
        &[
            ir::Type::I64,
            ir::Type::I64,
            ir::Type::I64,
            ir::Type::I64,
            ir::Type::I64,
            ir::Type::I64,
            ir::Type::I64,
            ir::Type::I64,
            ir::Type::I64,
            ir::Type::Ptr,
        ],
        &[ir::Type::I64, ir::Type::I64],
    );
    let [p0, p1, p2, p3, p4, p5, p6, p7, p8, fn_ptr] = f.params();

    let (sum, ovf1) = f.i64_add_ovf_s(p0, p1);
    let (diff, ovf2) = f.i64_sub_ovf_u(sum, p2);
    let (prod, ovf3) = f.i64_mul_ovf_s(diff, p3);
    let q = f.i64_div_s(prod, p4);
    let r = f.i64_rem_s(prod, p4);

    let shl_v = f.i64_shl(q, p5);
    let shr_s = f.i64_shr_s(shl_v, p5);
    let neg_v = f.i64_neg(shr_s);
    let not_b = f.i1_not(ovf1);
    let ext_b = f.ext_u(ir::Type::I64, not_b);
    let trunc8 = f.trunc(ir::Type::I8, neg_v);
    let sext64 = f.ext_s(ir::Type::I64, trunc8);

    let src_slot = f.stack_slot(16, 8);
    let dst_slot = f.stack_slot(16, 8);
    f.i64_store(src_slot, sext64, 0);
    f.i64_store(src_slot, p8, 8);
    f.mem_copy_imm(dst_slot, src_slot, 16);
    let copied = f.i64_load(dst_slot, 8);

    let (pair0, pair1) = f.call_indirect_pair(
        fn_ptr,
        &[p0, p1, p2, p3, p4, p5, p6, p7, copied],
        ir::Type::I64,
        ir::Type::I64,
    );

    let bb_case1 = f.new_block("case1", &[]);
    let bb_default = f.new_block("default", &[]);
    f.switch_int(ext_b, bb_default, &[(0, bb_case1)]);

    f.switch_to_block(bb_case1);
    let res_a = f.i64_add(pair0, r);
    let ovf2_ext = f.ext_u(ir::Type::I64, ovf2);
    let res_b = f.i64_add(pair1, ovf2_ext);
    f.ret(&[res_a, res_b]);

    f.switch_to_block(bb_default);
    let ovf3_ext = f.ext_u(ir::Type::I64, ovf3);
    f.ret(&[pair0, ovf3_ext]);

    let compiled = compile_function(ir::Target::aarch64_macos(), &f);
    assert!(!compiled.code.is_empty());
    assert_eq!(compiled.code.len() % 4, 0);
}

#[test]
fn test_aarch64_loop_alignment_and_cold_function_segregation() {
    let mut m = ir::Module::new("layout_arm64", ir::Target::aarch64_macos());

    // Define a `cold` function FIRST in the module:
    let mut cold_fn = ir::Function::export("cold_err", &[ir::Type::I64], &[ir::Type::I64]);
    cold_fn.set_cold(true);
    let [cx] = cold_fn.params();
    let cr = cold_fn.i64_add_imm(cx, -1);
    cold_fn.ret(&[cr]);
    m.add_function(cold_fn);

    // Define a hot looping function SECOND in the module:
    let mut hot_fn = ir::Function::export("hot_loop", &[ir::Type::I64], &[ir::Type::I64]);
    let [n] = hot_fn.params();
    let hdr = hot_fn.new_block("hdr", &[ir::Type::I64, ir::Type::I64]);
    let body = hot_fn.new_block("body", &[]);
    let exit = hot_fn.new_block("exit", &[]);
    let z = hot_fn.i64_const(0);
    hot_fn.br(hdr, &[z, z]);

    let [i, acc] = hot_fn.switch_to(hdr);
    let c = hot_fn.i64_cmp(ir::IntCC::Slt, i, n);
    hot_fn.br_if(c, body, &[], exit, &[]);

    let [] = hot_fn.switch_to(body);
    let acc1 = hot_fn.i64_add(acc, i);
    let i1 = hot_fn.i64_add_imm(i, 1);
    hot_fn.br(hdr, &[i1, acc1]);

    let [] = hot_fn.switch_to(exit);
    hot_fn.ret(&[acc]);
    m.add_function(hot_fn);

    let art = compile_module(&m);
    let cold_sym = art.symbols.iter().find(|s| s.name == "cold_err").unwrap();
    let hot_sym = art.symbols.iter().find(|s| s.name == "hot_loop").unwrap();
    assert!(
        hot_sym.offset < cold_sym.offset,
        "hot_loop (off={}) must be placed before cold_err (off={}) in .text",
        hot_sym.offset,
        cold_sym.offset
    );
    assert!(hot_sym.align >= 16, "looping function must be >= 16-byte aligned");
    assert_eq!(hot_sym.offset % 16, 0);
}
