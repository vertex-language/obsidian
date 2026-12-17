#[allow(unused_imports)]
use crate::{compile_function, compile_module};
use obsidian_ir as ir;

#[test]
fn test_slice_len_codegen() {
    let mut f = ir::Function::export("Slice_len", &[ir::Type::Ptr], &[ir::Type::I64]);
    let [v_self] = f.params();
    let v_n = f.i64_load(v_self, 8);
    f.ret(&[v_n]);

    let compiled = compile_function(ir::Target::x86_64_linux(), &f);
    // mov rax, [rdi + 8] (48 8B 47 08) + ret (C3)
    assert_eq!(compiled.code, &[0x48, 0x8B, 0x47, 0x08, 0xC3]);
}

#[test]
fn test_lea_fusion_and_branch_patching() {
    let mut f = ir::Function::export("clamp_zero", &[ir::Type::I64], &[ir::Type::I64]);
    let [v_x] = f.params();
    let neg_bb = f.new_block("neg", &[]);
    let pos_bb = f.new_block("pos", &[]);

    let v_is_neg = f.i64_cmp_imm(ir::IntCC::Slt, v_x, 0);
    f.br_if(v_is_neg, neg_bb, &[], pos_bb, &[]);

    f.switch_to_block(neg_bb);
    let zero = f.i64_const(0);
    f.ret(&[zero]);

    f.switch_to_block(pos_bb);
    f.ret(&[v_x]);

    let compiled = compile_function(ir::Target::x86_64_linux(), &f);
    assert!(!compiled.code.is_empty());
    // Last byte of the function is `ret` (`0xC3`):
    assert_eq!(*compiled.code.last().unwrap(), 0xC3);
}

#[test]
fn test_module_compilation_with_relocations() {
    let mut m = ir::Module::new("reloc_mod", ir::Target::x86_64_linux());
    let ext_sym = m.add_extern_fn("ext_fn", ir::CallConv::C, &[ir::Type::I64], &[ir::Type::I64], false);

    let mut f = ir::Function::export("caller", &[ir::Type::I64], &[ir::Type::I64]);
    let [v_x] = f.params();
    let v_res = f.call(ext_sym, &[v_x], ir::Type::I64);
    f.ret(&[v_res]);
    m.add_function(f);

    let art = compile_module(&m);
    assert_eq!(art.relocs.len(), 1);
    assert_eq!(art.relocs[0].sym, ext_sym);
    assert_eq!(art.relocs[0].addend, -4);
}

#[test]
fn test_x86_multi_stack_slots_subword_mem_and_spills() {
    let mut f = ir::Function::export(
        "x86_slots_and_spills",
        &[ir::Type::I64],
        &[ir::Type::I64],
    );
    let [v_in] = f.params();

    let slot_byte = f.stack_slot(1, 1);
    let slot_half = f.stack_slot(2, 2);
    let slot_word = f.stack_slot(4, 4);
    let slot_pair = f.stack_slot(16, 8);

    let b_neg = f.i8_const(-5);
    f.i8_store(slot_byte, b_neg, 0);
    let h_val = f.i16_const(1000);
    f.i16_store(slot_half, h_val, 0);
    let w_val = f.i32_const(50000);
    f.i32_store(slot_word, w_val, 0);
    f.i64_store(slot_pair, v_in, 0);
    f.i64_store(slot_pair, v_in, 8);

    let ld_s8 = f.load_ext(ir::Type::I64, ir::LoadExtKind::S8, slot_byte, 0);
    let ld_u16 = f.i16_load(slot_half, 0);
    let ld_s32 = f.load_ext(ir::Type::I64, ir::LoadExtKind::S32, slot_word, 0);

    // Force register spilling with 18 simultaneously live values:
    let mut live = [v_in; 18];
    for i in 1..18 {
        live[i] = f.i64_add_imm(live[i - 1], i as i32);
    }

    let mut total = f.i64_add(ld_s8, ld_u16);
    total = f.i64_add(total, ld_s32);
    for v in live {
        total = f.i64_add(total, v);
    }
    f.ret(&[total]);

    let compiled = compile_function(ir::Target::x86_64_linux(), &f);
    assert!(!compiled.code.is_empty());
    assert_eq!(*compiled.code.last().unwrap(), 0xC3); // ends with `ret`
}

#[test]
fn test_x86_phase2_checked_arith_shifts_casts_switch_and_calls() {
    let mut f = ir::Function::export(
        "phase2_x86_all",
        &[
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
    let [p0, p1, p2, p3, p4, p5, p6, fn_ptr] = f.params();

    // Checked arithmetic & division/remainder:
    let (sum, ovf1) = f.i64_add_ovf_s(p0, p1);
    let (diff, ovf2) = f.i64_sub_ovf_u(sum, p2);
    let (prod, ovf3) = f.i64_mul_ovf_s(diff, p3);
    let q = f.i64_div_s(prod, p4);
    let r = f.i64_rem_s(prod, p4);

    // Variable shifts, unary ops, casts:
    let shl_v = f.i64_shl(q, p5);
    let shr_s = f.i64_shr_s(shl_v, p5);
    let neg_v = f.i64_neg(shr_s);
    let not_b = f.i1_not(ovf1);
    let ext_b = f.ext_u(ir::Type::I64, not_b);
    let trunc8 = f.trunc(ir::Type::I8, neg_v);
    let sext64 = f.ext_s(ir::Type::I64, trunc8);

    // Stack slots + MemCopy:
    let src_slot = f.stack_slot(16, 8);
    let dst_slot = f.stack_slot(16, 8);
    f.i64_store(src_slot, sext64, 0);
    f.i64_store(src_slot, p6, 8);
    f.mem_copy_imm(dst_slot, src_slot, 16);
    let copied = f.i64_load(dst_slot, 8);

    // Indirect call returning a 2-register pair + outgoing 7-arg stack call:
    let (pair0, pair1) = f.call_indirect_pair(
        fn_ptr,
        &[p0, p1, p2, p3, p4, p5, copied],
        ir::Type::I64,
        ir::Type::I64,
    );

    // Multi-way switch_int (`BrTable`):
    let bb_case1 = f.new_block("case1", &[]);
    let bb_default = f.new_block("default", &[]);
    f.switch_int(ext_b, bb_default, &[(0, bb_case1)]);

    f.switch_to_block(bb_case1);
    let res_a = f.i64_add(pair0, r);
    let ovf_23 = f.ext_u(ir::Type::I64, ovf2);
    let res_b = f.i64_add(pair1, ovf_23);
    f.ret(&[res_a, res_b]);

    f.switch_to_block(bb_default);
    let ovf3_ext = f.ext_u(ir::Type::I64, ovf3);
    f.ret(&[pair0, ovf3_ext]);

    let compiled_sysv = compile_function(ir::Target::x86_64_linux(), &f);
    assert!(!compiled_sysv.code.is_empty());
    assert!(compiled_sysv.regalloc.frame.sp_sub_bytes >= 16);

    let compiled_win = compile_function(ir::Target::x86_64_windows(), &f);
    assert!(!compiled_win.code.is_empty());
    assert!(compiled_win.regalloc.frame.sp_sub_bytes >= 56);
}

#[test]
fn test_x86_dsb_loop_alignment_and_cold_function_segregation() {
    let mut m = ir::Module::new("layout_x86", ir::Target::x86_64_linux());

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
    assert!(hot_sym.align >= 32, "looping x86-64 function must be >= 32-byte DSB aligned");
    assert_eq!(hot_sym.offset % 32, 0);
    // Verify canonical multi-byte NOP (`0F 1F`) was emitted to align the loop header to 32 bytes:
    let hot_bytes = &art.text[hot_sym.offset as usize..(hot_sym.offset + hot_sym.size) as usize];
    assert!(
        hot_bytes.windows(2).any(|w| w == [0x0F, 0x1F]),
        "expected canonical multi-byte NOP padding before 32-byte aligned loop header"
    );
}

#[test]
fn test_x86_subtarget_feature_dispatch_bmi_fma_pclmul() {
    let mut f = ir::Function::export(
        "feat_ops",
        &[ir::Type::I64, ir::Type::I64, ir::Type::F64, ir::Type::F64, ir::Type::F64],
        &[ir::Type::I64],
    );
    let [a, b, x, y, z] = f.params();
    let an = f.and_not(ir::Type::I64, a, b);
    let sh = f.shl(ir::Type::I64, an, b);
    let sr = f.shr_u(ir::Type::I64, sh, b);
    let sa = f.shr_s(ir::Type::I64, sr, b);
    let cm = f.clmul(ir::Type::I64, sa, b);
    let fm = f.ffma(ir::Type::F64, x, y, z);
    let fi = f.from_float_trunc_s(ir::Type::I64, fm);
    let out = f.i64_add(cm, fi);
    f.ret(&[out]);

    // 1. Baseline x86-64 (features = 0): must NOT emit VEX 0F38 (`C4 .. 02`) or PCLMULQDQ (`0F 3A 44`):
    let has_vex_0f38 = |bytes: &[u8]| {
        bytes
            .windows(2)
            .any(|w| w[0] == 0xC4 && (w[1] & 0x1F) == 2 && (w[1] & 0xE0) != 0)
    };
    let base_code = compile_function(ir::Target::x86_64_linux(), &f).code;
    assert!(!has_vex_0f38(&base_code), "baseline x86-64 must not emit VEX 0F38 instructions");
    assert!(
        !base_code.windows(3).any(|w| w == [0x0F, 0x3A, 0x44]),
        "baseline x86-64 must not emit PCLMULQDQ"
    );

    // 2. With `+bmi1,+bmi2,+fma,+pclmul`: must emit VEX BMI1 `andn`, BMI2 `shlx/shrx/sarx`,
    //    FMA3 `vfmadd213sd`, and `pclmulqdq` — and be substantially smaller than baseline!
    let mut feat_target = ir::Target::x86_64_linux();
    assert!(feat_target.apply_feature_flags("+bmi1,+bmi2,+fma,+pclmul"));
    let feat_code = compile_function(feat_target, &f).code;
    assert!(has_vex_0f38(&feat_code), "enabled BMI/FMA must emit VEX 0F38 instructions");
    assert!(
        feat_code.windows(3).any(|w| w == [0x0F, 0x3A, 0x44]),
        "enabled +pclmul must emit hardware PCLMULQDQ"
    );
    assert!(
        feat_code.len() < base_code.len(),
        "hardware BMI/FMA/PCLMUL ({} B) should be smaller than software fallback ({} B)",
        feat_code.len(),
        base_code.len()
    );
}

#[test]
fn test_x86_i8_i16_overflow_lowering() {
    use alloc::vec::Vec;
    use obsidian_isa_x86::{CondCode, Gpr, encode};

    // Helper: every narrow overflow op must normalize both operands from I8/I16,
    // perform the exact 64-bit op, re-extend the result from I8/I16, compare
    // against the 64-bit result, and materialize the overflow flag via `setne` + `movzx`.
    let ops = [
        ("add_ovf_s_i8", ir::Type::I8, true, "add"),
        ("add_ovf_u_i8", ir::Type::I8, false, "add"),
        ("sub_ovf_s_i8", ir::Type::I8, true, "sub"),
        ("sub_ovf_u_i8", ir::Type::I8, false, "sub"),
        ("mul_ovf_s_i8", ir::Type::I8, true, "mul"),
        ("mul_ovf_u_i8", ir::Type::I8, false, "mul"),
        ("add_ovf_s_i16", ir::Type::I16, true, "add"),
        ("add_ovf_u_i16", ir::Type::I16, false, "add"),
        ("sub_ovf_s_i16", ir::Type::I16, true, "sub"),
        ("sub_ovf_u_i16", ir::Type::I16, false, "sub"),
        ("mul_ovf_s_i16", ir::Type::I16, true, "mul"),
        ("mul_ovf_u_i16", ir::Type::I16, false, "mul"),
    ];

    let expected_cmp = encode::cmp64_rr(Gpr::R10, Gpr::R11);
    let expected_setne = encode::setcc8_r(CondCode::NE, Gpr::R11);
    let expected_zext = encode::movzx32_r8(Gpr::R11, Gpr::R11);

    for (name, ty, signed, kind) in ops {
        let mut f = ir::Function::export(name, &[ty, ty], &[ty, ir::Type::I1]);
        let [a, b] = f.params();
        let (res, ovf) = match (kind, signed) {
            ("add", true) => f.add_ovf_s(ty, a, b),
            ("add", false) => f.add_ovf_u(ty, a, b),
            ("sub", true) => f.sub_ovf_s(ty, a, b),
            ("sub", false) => f.sub_ovf_u(ty, a, b),
            ("mul", true) => f.mul_ovf_s(ty, a, b),
            ("mul", false) => f.mul_ovf_u(ty, a, b),
            _ => unreachable!(),
        };
        f.ret(&[res, ovf]);

        let compiled = compile_function(ir::Target::x86_64_linux(), &f);
        assert_eq!(*compiled.code.last().unwrap(), 0xC3, "{name}: must end with ret");

        // Verify the narrow extension of the 64-bit result into R11, followed by
        // `cmp r10, r11; setne r11b; movzx r11d, r11b`:
        let expected_reext = match (ty, signed) {
            (ir::Type::I8, true) => encode::movsx64_r8(Gpr::R11, Gpr::R10),
            (ir::Type::I8, false) => encode::movzx32_r8(Gpr::R11, Gpr::R10),
            (ir::Type::I16, true) => encode::movsx64_r16(Gpr::R11, Gpr::R10),
            (ir::Type::I16, false) => encode::movzx32_r16(Gpr::R11, Gpr::R10),
            _ => unreachable!(),
        };
        let expected_op = match kind {
            "add" => encode::add64_rr(Gpr::R10, Gpr::R11),
            "sub" => encode::sub64_rr(Gpr::R10, Gpr::R11),
            "mul" => encode::imul64_rr(Gpr::R10, Gpr::R11),
            _ => unreachable!(),
        };
        let mut seq = Vec::new();
        seq.extend_from_slice(expected_op.as_slice());
        seq.extend_from_slice(expected_reext.as_slice());
        seq.extend_from_slice(expected_cmp.as_slice());
        seq.extend_from_slice(expected_setne.as_slice());
        seq.extend_from_slice(expected_zext.as_slice());
        assert!(
            compiled.code.windows(seq.len()).any(|w| w == seq.as_slice()),
            "{name}: expected narrow overflow check sequence {:02X?} in {:02X?}",
            seq,
            compiled.code
        );
    }
}

#[test]
fn test_x86_select_zero_const_preserves_flags() {
    use obsidian_isa_x86::{encode, Gpr};

    // Force `zero`, `one`, and the `Select` result to spill/rematerialize by
    // keeping 16 other GPR values live across the `Select`.
    let mut f = ir::Function::export(
        "select_zero_under_pressure",
        &[ir::Type::I64],
        &[ir::Type::I64],
    );
    let [v_in] = f.params();
    let mut live = [v_in; 16];
    for i in 1..16 {
        live[i] = f.i64_add_imm(live[i - 1], i as i32);
    }
    let z0 = f.i64_const(0);
    let one = f.i64_const(1);
    let mut live2 = [v_in; 16];
    for i in 1..16 {
        live2[i] = f.i64_add_imm(live2[i - 1], (i + 20) as i32);
    }
    let cond = f.i64_cmp_imm(ir::IntCC::Eq, v_in, 6);
    let sel = f.select(ir::Type::I64, cond, z0, one);

    let mut acc = sel;
    for v in live {
        acc = f.i64_add(acc, v);
    }
    for v in live2 {
        acc = f.i64_add(acc, v);
    }
    // Non-folding uses after `live`/`live2` so `z0` and `one` have the longest
    // intervals and are spilled/rematerialized at `Select`.
    acc = f.i64_sub(one, acc);
    acc = f.i64_sub(z0, acc);
    f.ret(&[acc]);

    let compiled = compile_function(ir::Target::x86_64_linux(), &f);
    let bad_xor_r10 = encode::xor32_rr(Gpr::R10, Gpr::R10);
    let bad_xor_r11 = encode::xor32_rr(Gpr::R11, Gpr::R11);
    let mov_zero_r10 = encode::mov32_ri(Gpr::R10, 0);
    let mov_zero_r11 = encode::mov32_ri(Gpr::R11, 0);
    // Verify the exact window between `cmp rdi, 6` and `cmove`:
    // `mov r10d, 0` must be emitted (no flag-clobbering `xor r10d/r11d`).
    let cmp_seq = encode::cmp64_ri(Gpr::Rdi, 6);
    let cmp_pos = compiled
        .code
        .windows(cmp_seq.as_slice().len())
        .position(|w| w == cmp_seq.as_slice())
        .expect("expected cmp rdi, 6");
    let after_cmp = &compiled.code[cmp_pos + cmp_seq.as_slice().len()..];
    let cmov_pos = after_cmp
        .windows(2)
        .position(|w| w == [0x0F, 0x44])
        .expect("expected cmove after cmp");
    let between = &after_cmp[..cmov_pos];
    assert!(
        between.windows(mov_zero_r10.as_slice().len()).any(|w| w == mov_zero_r10.as_slice())
            || between.windows(mov_zero_r11.as_slice().len()).any(|w| w == mov_zero_r11.as_slice()),
        "expected flag-preserving `mov r10d/r11d, 0` between cmp and cmov: {:02X?}",
        between
    );
    assert!(
        !between.windows(bad_xor_r10.as_slice().len()).any(|w| w == bad_xor_r10.as_slice())
            && !between.windows(bad_xor_r11.as_slice().len()).any(|w| w == bad_xor_r11.as_slice()),
        "must not emit flag-clobbering `xor r10d/r11d` between cmp and cmov: {:02X?}",
        between
    );
}
