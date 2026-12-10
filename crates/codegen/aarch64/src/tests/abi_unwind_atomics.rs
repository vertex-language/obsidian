#[allow(unused_imports)]
use crate::{compile_function, compile_module};
use obsidian_ir as ir;

#[test]
fn test_aarch64_phase3_floats_and_data_relocs() {
    let mut m = ir::Module::new("phase3_arm64", ir::Target::aarch64_macos());
    let str_sym = m.add_const("STR_HELLO", b"hello_arm64", 1);
    let slice_sym = m.add_const_with_relocs(
        "SLICE_HELLO",
        &[0u8; 16],
        8,
        &[ir::DataReloc {
            offset: 0,
            sym: str_sym,
            addend: 0,
        }],
    );
    let _global_ptr = m.add_global_bytes(
        "GLOBAL_SLICE_PTR",
        &[0u8; 8],
        8,
        &[ir::DataReloc {
            offset: 0,
            sym: slice_sym,
            addend: 0,
        }],
    );

    let mut f = ir::Function::export(
        "f64_arm64_ops",
        &[ir::Type::F64, ir::Type::F64, ir::Type::I64, ir::Type::F32],
        &[ir::Type::I64],
    );
    let [a, b, n, f32_in] = f.params();
    let slot = f.stack_slot(16, 8);
    f.f64_store(slot, a, 0);
    f.f32_store(slot, f32_in, 8);

    let a_ld = f.f64_load(slot, 0);
    let f32_ld = f.f32_load(slot, 8);
    let promoted = f.float_promote(f32_ld);
    let n_f64 = f.float_from_int_s(ir::Type::F64, n);

    let prod = f.f64_mul(a_ld, b);
    let sum = f.f64_add(prod, promoted);
    let diff = f.f64_sub(sum, n_f64);
    let neg = f.f64_neg(diff);
    let root = f.f64_sqrt(a_ld);
    let is_gt = f.fcmp(ir::FloatCC::Gt, root, neg);
    let chosen = f.select(ir::Type::F64, is_gt, root, neg);
    let out_i64 = f.from_float_trunc_s(ir::Type::I64, chosen);
    f.ret(&[out_i64]);
    m.add_function(f);

    let art = compile_module(&m);
    assert_eq!(art.relocs.len(), 2);
    // A const holding a pointer lives in data: Mach-O forbids relocations in
    // `__TEXT,__const` (ld64: "illegal text-relocations").
    assert_eq!(art.relocs[0].section, obsidian_obj::SectionId::Data);
    assert_eq!(art.relocs[1].section, obsidian_obj::SectionId::Data);
    let slice = art.symbols.iter().find(|s| s.name == "SLICE_HELLO").unwrap();
    assert_eq!(slice.section, Some(obsidian_obj::SectionId::Data));
    let text = art.symbols.iter().find(|s| s.name == "STR_HELLO").unwrap();
    assert_eq!(text.section, Some(obsidian_obj::SectionId::Rodata));
}

#[test]
fn test_aarch64_float_and_mixed_pair_call_returns() {
    for target in [ir::Target::aarch64_macos(), ir::Target::aarch64_linux()] {
        let mut m = ir::Module::new("pair_ret_arm64", target);

        let mut swap_ff = ir::Function::export(
            "swap_f64",
            &[ir::Type::F64, ir::Type::F64],
            &[ir::Type::F64, ir::Type::F64],
        );
        let [a, b] = swap_ff.params();
        swap_ff.ret(&[b, a]);
        let sym_swap_ff = m.add_function(swap_ff);

        let mut mix_if = ir::Function::export(
            "mix_i64_f64",
            &[ir::Type::I64, ir::Type::F64],
            &[ir::Type::I64, ir::Type::F64],
        );
        let [ix, fy] = mix_if.params();
        let ix2 = mix_if.i64_add_imm(ix, 7);
        let fy2 = mix_if.f64_add(fy, fy);
        mix_if.ret(&[ix2, fy2]);
        let sym_mix_if = m.add_function(mix_if);

        let mut mix_fi = ir::Function::export(
            "mix_f64_i64",
            &[ir::Type::F64, ir::Type::I64],
            &[ir::Type::F64, ir::Type::I64],
        );
        let [fa, ib] = mix_fi.params();
        mix_fi.ret(&[fa, ib]);
        let sym_mix_fi = m.add_function(mix_fi);

        let mut caller = ir::Function::export(
            "caller_pairs",
            &[ir::Type::F64, ir::Type::F64, ir::Type::I64, ir::Type::Ptr],
            &[ir::Type::I64, ir::Type::F64],
        );
        let [p0, p1, p2, fn_ptr] = caller.params();
        let (s0, s1) =
            caller.call_pair(sym_swap_ff, &[p0, p1], ir::Type::F64, ir::Type::F64);
        let f_diff = caller.f64_sub(s0, s1);
        let (mi, mf) =
            caller.call_pair(sym_mix_if, &[p2, f_diff], ir::Type::I64, ir::Type::F64);
        let (fi_f, fi_i) =
            caller.call_pair(sym_mix_fi, &[mf, mi], ir::Type::F64, ir::Type::I64);
        let (ind_f0, ind_f1) = caller.call_indirect_pair(
            fn_ptr,
            &[fi_f, p1],
            ir::Type::F64,
            ir::Type::F64,
        );
        let f_out = caller.f64_add(ind_f0, ind_f1);
        caller.ret(&[fi_i, f_out]);
        m.add_function(caller);

        let art = compile_module(&m);
        assert_eq!(art.text.len() % 4, 0);
        assert_eq!(art.relocs.len(), 3);
    }
}

#[test]
fn test_aarch64_hfa4_and_byval_codegen() {
    let mut m = ir::Module::new("arm64_hfa4", ir::Target::aarch64_macos());

    let mut hfa4 = ir::Function::export(
        "rotate_hfa4",
        &[ir::Type::F64, ir::Type::F64, ir::Type::F64, ir::Type::F64],
        &[ir::Type::F64, ir::Type::F64, ir::Type::F64, ir::Type::F64],
    );
    let [a, b, c, d] = hfa4.params();
    hfa4.ret(&[b, c, d, a]);
    let sym_hfa4 = m.add_function(hfa4);

    let mut caller = ir::Function::export(
        "call_hfa4",
        &[ir::Type::F64, ir::Type::F64, ir::Type::F64, ir::Type::F64],
        &[ir::Type::F64],
    );
    let [x0, x1, x2, x3] = caller.params();
    let rets = caller.call_multi(
        sym_hfa4,
        &[x0, x1, x2, x3],
        &[ir::Type::F64, ir::Type::F64, ir::Type::F64, ir::Type::F64],
    );
    let s01 = caller.f64_add(rets[0], rets[1]);
    let s23 = caller.f64_add(rets[2], rets[3]);
    let tot = caller.f64_add(s01, s23);
    caller.ret(&[tot]);
    m.add_function(caller);

    let printed = alloc::format!("{m}");
    let reparsed = ir::parse_module(&printed).expect("round-trip 4-element HFA IR");
    let art = compile_module(&reparsed);
    assert_eq!(art.text.len() % 4, 0);
}

#[test]
fn test_aarch64_unwind_indirect_pair_and_128bit_atomics() {
    for use_lse in [false, true] {
        let mut target = ir::Target::aarch64_macos();
        if use_lse {
            target = target.with_features(ir::AArch64Features::LSE);
        }
        let mut m = ir::Module::new("arm64_unwind_atomic128", target);

        let mut callee = ir::Function::export(
            "pair_callee",
            &[ir::Type::I64, ir::Type::F64],
            &[ir::Type::I64, ir::Type::F64],
        );
        let [a, b] = callee.params();
        let a2 = callee.i64_add_imm(a, 5);
        callee.ret(&[a2, b]);
        let sym_callee = m.add_function(callee);

        let mut caller = ir::Function::export(
            "unwind_pair_caller",
            &[ir::Type::I64, ir::Type::F64],
            &[ir::Type::I64],
        );
        let [x, y] = caller.params();
        let bb_cont1 = caller.new_block("cont1", &[]);
        let bb_cont2 = caller.new_block("cont2", &[]);
        let bb_lp = caller.new_block("lpad", &[]);
        let (r0, r1) = caller.call_unwind_pair(
            sym_callee,
            &[x, y],
            ir::Type::I64,
            ir::Type::F64,
            bb_cont1,
            &[],
            bb_lp,
            &[],
        );
        caller.switch_to_block(bb_cont1);
        let fn_ptr = caller.ptr_sym(sym_callee, 0);
        let (r2, _r3) = caller.call_indirect_unwind_pair(
            fn_ptr,
            &[r0, r1],
            ir::Type::I64,
            ir::Type::F64,
            bb_cont2,
            &[],
            bb_lp,
            &[],
        );
        caller.switch_to_block(bb_cont2);
        caller.ret(&[r2]);
        caller.switch_to_block(bb_lp);
        let zero = caller.i64_const(0);
        caller.ret(&[zero]);
        m.add_function(caller);

        let mut a128 = ir::Function::export(
            "atomic128_arm64",
            &[ir::Type::Ptr, ir::Type::I128, ir::Type::I128],
            &[ir::Type::I128],
        );
        let [ptr, exp, des] = a128.params();
        a128.i128_atomic_store(ir::MemOrder::SeqCst, ptr, exp);
        let ld = a128.i128_atomic_load(ir::MemOrder::Acquire, ptr);
        let (old_cas, _ok) = a128.i128_atomic_cas(ir::MemOrder::SeqCst, ptr, ld, des);
        let r_add = a128.i128_atomic_rmw(ir::AtomicRmwOp::Add, ir::MemOrder::SeqCst, ptr, old_cas);
        let r_max = a128.i128_atomic_rmw(ir::AtomicRmwOp::MaxU, ir::MemOrder::SeqCst, ptr, des);
        let out = a128.i128_xor(r_add, r_max);
        a128.ret(&[out]);
        m.add_function(a128);

        ir::verify_module_with_options(&m, ir::VerifyOptions::STRICT).expect("strict verify");
        let art = compile_module(&m);
        assert_eq!(art.text.len() % 4, 0);
        let unwind_rec = art
            .unwind_records
            .iter()
            .find(|u| art.symbols[u.func_sym.index()].name == "unwind_pair_caller")
            .unwrap();
        assert_eq!(unwind_rec.call_sites.len(), 2);

        let words: alloc::vec::Vec<u32> = art
            .text
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        // `LDAXP` has fixed mask `0xC87F_8000` (ignoring Rt2/Rn/Rt1 bits):
        assert!(
            words.iter().any(|&w| (w & 0xFFFF_8000) == 0xC87F_8000),
            "AArch64 128-bit atomics must emit LDAXP"
        );
        if use_lse {
            // `CASPAL X0, X1, X2, X3, [X16]` -> `0x4860_FC00 | (0<<16) | (16<<5) | 2 = 0x4860_FE02`:
            assert!(
                words.contains(&0x4860_FE02),
                "AArch64 +lse 128-bit CAS must emit CASPAL X0, X1, X2, X3, [X16]"
            );
        }
    }
}

#[test]
fn test_aarch64_cyclic_i128_and_v128_block_param_swaps() {
    let mut f = ir::Function::export(
        "swap_128_arm64",
        &[ir::Type::I64, ir::Type::I128, ir::Type::I128, ir::Type::V128, ir::Type::V128],
        &[ir::Type::I128],
    );
    let [n, a0, b0, va0, vb0] = f.params();
    let hdr = f.new_block(
        "hdr",
        &[ir::Type::I64, ir::Type::I128, ir::Type::I128, ir::Type::V128, ir::Type::V128],
    );
    let exit = f.new_block("exit", &[ir::Type::I128]);
    let z = f.i64_const(0);
    f.br(hdr, &[z, a0, b0, va0, vb0]);

    let [i, a, b, va, vb] = f.switch_to(hdr);
    let next_i = f.i64_add_imm(i, 1);
    let cond = f.i64_cmp(ir::IntCC::Slt, next_i, n);
    f.br_if(cond, hdr, &[next_i, b, a, vb, va], exit, &[a]);

    let [res] = f.switch_to(exit);
    f.ret(&[res]);

    let compiled = compile_function(ir::Target::aarch64_macos(), &f);
    assert!(!compiled.code.is_empty());
    assert_eq!(compiled.code.len() % 4, 0);
}

#[test]
fn test_aarch64_inline_asm_lateout_and_memop_boundaries() {
    let mut m = ir::Module::new("arm64_asm_memop_bounds", ir::Target::aarch64_macos());
    let mut f_asm = ir::Function::export("arm64_lateout", &[ir::Type::I64], &[ir::Type::I64]);
    let [x] = f_asm.params();
    let outs = f_asm.inline_asm(ir::InlineAsmData {
        template: alloc::string::String::from("add {0}, {1}, #{2}"),
        operands: alloc::vec![
            ir::AsmOperand::Out {
                reg: ir::AsmRegSpec::Reg,
                ty: ir::Type::I64,
                late: true,
            },
            ir::AsmOperand::In {
                reg: ir::AsmRegSpec::Reg,
                val: x,
            },
            ir::AsmOperand::Const(15),
        ],
        clobbers: alloc::vec![],
        clobber_abi: None,
        options: ir::AsmOptions::NOMEM | ir::AsmOptions::PRESERVES_FLAGS,
    });
    f_asm.ret(&[outs[0]]);
    m.add_function(f_asm);

    for (name, len) in [("cp_0", 0u16), ("cp_128", 128), ("cp_129", 129)] {
        let mut fc = ir::Function::export(name, &[ir::Type::Ptr, ir::Type::Ptr], &[]);
        let [d, s] = fc.params();
        fc.mem_copy_imm(d, s, len);
        fc.ret(&[]);
        m.add_function(fc);
    }
    for (name, len) in [("fl_0", 0u16), ("fl_128", 128), ("fl_129", 129)] {
        let mut ff = ir::Function::export(name, &[ir::Type::Ptr, ir::Type::I8], &[]);
        let [d, b] = ff.params();
        ff.mem_fill_imm(d, b, len);
        ff.ret(&[]);
        m.add_function(ff);
    }

    let art = compile_module(&m);
    let sym_size = |name: &str| art.symbols.iter().find(|s| s.name == name).unwrap().size;
    // 129B uses compact 16-byte `ldp`/`stp` loop and must be strictly smaller than 128B unrolled!
    assert!(
        sym_size("cp_129") < sym_size("cp_128"),
        "cp_129 ({}B) must be smaller than unrolled cp_128 ({}B)",
        sym_size("cp_129"),
        sym_size("cp_128")
    );
    assert_eq!(sym_size("cp_0"), 4, "0B copy is just `ret`");
    assert_eq!(sym_size("fl_0"), 4, "0B fill is just `ret`");
}
