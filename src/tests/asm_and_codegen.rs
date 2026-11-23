#[allow(unused_imports)]
use crate::{compile_module_to_artifact, compile_module_to_asm, compile_module_to_asm_with_syntax, compile_module_to_object, ir, obj, opt, AsmSyntax};

#[test]
fn test_compile_module_to_asm_x86_intel_att_and_aarch64_gas() {
    use crate::{compile_module_to_asm, compile_module_to_asm_with_syntax, AsmSyntax};

    for target in [ir::Target::x86_64_linux(), ir::Target::aarch64_macos()] {
        let mut m = ir::Module::new("asm_print", target);
        let fid = m.add_source_file("src/demo.obs");
        let msg = m.add_const("MSG", b"hi\0", 1);
        let _ptr_tbl = m.add_const_with_relocs(
            "TBL",
            &[0u8; 8],
            8,
            &[ir::DataReloc {
                offset: 0,
                sym: msg,
                addend: 0,
            }],
        );

        let mut helper = ir::Function::export("inc_val", &[ir::Type::I64], &[ir::Type::I64]);
        helper.set_source_loc(ir::SourceLoc::new(fid, 10, 1));
        let [x] = helper.params();
        let y = helper.i64_add_imm(x, 1);
        helper.ret(&[y]);
        let sym_helper = m.add_function(helper);

        let mut main_fn = ir::Function::export("entry_fn", &[ir::Type::I64], &[ir::Type::I64]);
        main_fn.set_source_loc(ir::SourceLoc::new(fid, 20, 4));
        let [v] = main_fn.params();
        let r = main_fn.call(sym_helper, &[v], ir::Type::I64);
        main_fn.ret(&[r]);
        m.add_function(main_fn);

        let asm_intel = compile_module_to_asm(&m);
        assert!(asm_intel.contains(".file 1 \"src/demo.obs\""));
        assert!(asm_intel.contains(".loc 1 10 1"));
        assert!(asm_intel.contains(".loc 1 20 4"));
        assert!(asm_intel.contains(".quad"));

        if target.arch == ir::Arch::X86_64 {
            assert!(asm_intel.contains(".intel_syntax noprefix"));
            assert!(asm_intel.contains("call inc_val"));
            assert!(asm_intel.contains("ret"));

            let asm_att = compile_module_to_asm_with_syntax(&m, AsmSyntax::Att);
            assert!(!asm_att.contains(".intel_syntax"));
            assert!(asm_att.contains("callq inc_val"));
            assert!(asm_att.contains("retq"));
        } else {
            assert!(asm_intel.contains(".globl _inc_val"));
            assert!(asm_intel.contains("bl _inc_val"));
            assert!(asm_intel.contains("ret"));
        }
    }
}

#[test]
fn test_bounded_unrolling_large_memcopy_and_memfill_x86_and_aarch64() {
    let make_mod = |target: ir::Target| {
        let mut m = ir::Module::new("large_memops", target);
        let mut f_cp = ir::Function::export("copy_512", &[ir::Type::Ptr, ir::Type::Ptr], &[]);
        let [dst, src] = f_cp.params();
        f_cp.mem_copy_imm(dst, src, 512);
        f_cp.ret(&[]);
        m.add_function(f_cp);

        let mut f_fl = ir::Function::export("fill_512", &[ir::Type::Ptr, ir::Type::I8], &[]);
        let [fdst, fbyte] = f_fl.params();
        f_fl.mem_fill_imm(fdst, fbyte, 512);
        f_fl.ret(&[]);
        m.add_function(f_fl);
        m
    };

    // x86-64: must use compact `rep movsb` and `rep stosb` instead of 64+ unrolled `mov`s:
    let m_x86 = make_mod(ir::Target::x86_64_linux());
    let art_x86 = crate::compile_module_to_artifact(&m_x86);
    assert!(
        art_x86.text.len() < 160,
        "x86-64 512B copy+fill must be compact, got {} bytes",
        art_x86.text.len()
    );
    let asm_x86 = crate::compile_module_to_asm(&m_x86);
    assert!(asm_x86.contains("rep movsb"), "x86-64 512B copy must emit rep movsb:\n{asm_x86}");
    assert!(asm_x86.contains("rep stosb"), "x86-64 512B fill must emit rep stosb:\n{asm_x86}");

    // AArch64: must use compact 16-byte `ldp`/`stp` post-indexed loop instead of 64+ unrolled `ldr`/`str`s:
    let m_arm = make_mod(ir::Target::aarch64_macos());
    let art_arm = crate::compile_module_to_artifact(&m_arm);
    assert!(
        art_arm.text.len() < 256,
        "AArch64 512B copy+fill must be compact, got {} bytes",
        art_arm.text.len()
    );
    let asm_arm = crate::compile_module_to_asm(&m_arm);
    assert!(asm_arm.contains("ldp "), "AArch64 512B copy must emit ldp loop:\n{asm_arm}");
    assert!(asm_arm.contains("stp "), "AArch64 512B fill/copy must emit stp loop:\n{asm_arm}");
}

#[test]
fn test_size_opt_suppresses_loop_header_alignment_padding_x86_and_aarch64() {
    let make_loop_mod = |target: ir::Target| {
        let mut m = ir::Module::new("loop_align_test", target);
        let mut f = ir::Function::export("sum_loop", &[ir::Type::I64], &[ir::Type::I64]);
        let [n] = f.params();
        let loop_bb = f.new_block("loop", &[ir::Type::I64, ir::Type::I64]);
        let exit_bb = f.new_block("exit", &[ir::Type::I64]);
        let z = f.i64_const(0);
        f.br(loop_bb, &[z, z]);
        let [i, acc] = f.switch_to(loop_bb);
        let next_acc = f.i64_add(acc, i);
        let next_i = f.i64_add_imm(i, 1);
        let cont = f.i64_cmp(ir::IntCC::Ult, next_i, n);
        f.br_if(cont, loop_bb, &[next_i, next_acc], exit_bb, &[next_acc]);
        let [out] = f.switch_to(exit_bb);
        f.ret(&[out]);
        m.add_function(f);
        m
    };

    for target in [ir::Target::x86_64_linux(), ir::Target::aarch64_macos()] {
        let mut m_o2 = make_loop_mod(target);
        let mut m_oz = make_loop_mod(target);
        crate::opt::optimize_module(&mut m_o2, crate::opt::OptLevel::Default);
        crate::opt::optimize_module(&mut m_oz, crate::opt::OptLevel::SizeMin);

        let art_o2 = crate::compile_module_to_artifact(&m_o2);
        let art_oz = crate::compile_module_to_artifact(&m_oz);
        let sym_o2 = art_o2.symbols.iter().find(|s| s.name == "sum_loop").unwrap();
        let sym_oz = art_oz.symbols.iter().find(|s| s.name == "sum_loop").unwrap();

        assert!(
            sym_oz.align < sym_o2.align,
            "expected -Oz entry align ({}) < -O2 entry align ({}) for {:?}",
            sym_oz.align,
            sym_o2.align,
            target.arch
        );
        assert!(
            art_oz.text.len() <= art_o2.text.len(),
            "expected -Oz text ({} B) <= -O2 text ({} B) for {:?}",
            art_oz.text.len(),
            art_o2.text.len(),
            target.arch
        );
    }
}

#[test]
fn test_per_function_opt_speed_overrides_module_oz_alignment() {
    for target in [ir::Target::x86_64_linux(), ir::Target::aarch64_macos()] {
        let mut m = ir::Module::new("mixed_opt_attrs", target);
        for (name, opt_attr) in [
            ("loop_default_oz", ir::OptAttr::Default),
            ("loop_force_speed", ir::OptAttr::Speed),
        ] {
            let mut f = ir::Function::export(name, &[ir::Type::I64], &[ir::Type::I64]);
            f.set_opt_attr(opt_attr);
            let [n] = f.params();
            let lbb = f.new_block("loop", &[ir::Type::I64, ir::Type::I64]);
            let ebb = f.new_block("exit", &[ir::Type::I64]);
            let z = f.i64_const(0);
            f.br(lbb, &[z, z]);
            let [i, acc] = f.switch_to(lbb);
            let na = f.i64_add(acc, i);
            let ni = f.i64_add_imm(i, 1);
            let c = f.i64_cmp(ir::IntCC::Ult, ni, n);
            f.br_if(c, lbb, &[ni, na], ebb, &[na]);
            let [out] = f.switch_to(ebb);
            f.ret(&[out]);
            m.add_function(f);
        }

        opt::optimize_module(&mut m, opt::OptLevel::SizeMin);
        let art = compile_module_to_artifact(&m);
        let s_oz = art.symbols.iter().find(|s| s.name == "loop_default_oz").unwrap();
        let s_spd = art.symbols.iter().find(|s| s.name == "loop_force_speed").unwrap();
        assert!(
            s_oz.align < s_spd.align,
            "opt(speed) function must retain loop alignment ({}) over module -Oz ({}) on {:?}",
            s_spd.align,
            s_oz.align,
            target.arch
        );
    }
}
