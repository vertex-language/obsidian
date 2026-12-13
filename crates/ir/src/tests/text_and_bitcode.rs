use alloc::string::ToString;
use crate as ir;

#[test]
fn test_obs_text_parser_round_trip_and_strict_verify() {
    let mut m = ir::Module::new("roundtrip", ir::Target::aarch64_macos());
    let g = m.add_global_i64("ACC", 7, 8);

    let mut f_sum = ir::Function::export("sum_to", &[ir::Type::I64], &[ir::Type::I64]);
    let [n] = f_sum.params();
    let loop_bb = f_sum.new_block("loop", &[ir::Type::I64, ir::Type::I64]);
    let exit_bb = f_sum.new_block("exit", &[ir::Type::I64]);
    let z = f_sum.i64_const(0);
    f_sum.br(loop_bb, &[z, z]);

    let [i, acc] = f_sum.switch_to(loop_bb);
    let next_acc = f_sum.i64_add(acc, i);
    let next_i = f_sum.i64_add_imm(i, 1);
    let cont = f_sum.i64_cmp(ir::IntCC::Ult, next_i, n);
    f_sum.br_if(cont, loop_bb, &[next_i, next_acc], exit_bb, &[next_acc]);

    let [res] = f_sum.switch_to(exit_bb);
    let gp = f_sum.ptr_sym(g, 0);
    let gv = f_sum.i64_load(gp, 0);
    let out = f_sum.i64_add(res, gv);
    f_sum.ret(&[out]);
    m.add_function(f_sum);

    let text = m.to_string();
    let parsed = ir::parse_module(&text).expect("parse_module failed");
    assert_eq!(parsed.name, "roundtrip");
    assert_eq!(parsed.target.arch, ir::Arch::AArch64);
    assert_eq!(parsed.target.os, ir::Os::MacOs);
    assert_eq!(parsed.functions.len(), 1);
    assert!(ir::verify_module_with_options(&parsed, ir::VerifyOptions::STRICT).is_ok());
}

#[test]
fn test_obsbc_binary_bitcode_lossless_round_trip_and_corruption_checks() {
    let mut m = ir::Module::new("bitcode_full", ir::Target::x86_64_android());
    let file1 = m.add_source_file("src/main.rs");
    m.add_global_asm(".text\n.globl asm_stub\nasm_stub:\nret\n");

    let c_str = m.add_const("HELLO", b"hello obsidian\0", 8);
    let g_var = m.add_global_bytes_with_linkage(
        "VTABLE",
        &[0u8; 16],
        8,
        &[ir::DataReloc {
            offset: 0,
            sym: c_str,
            addend: 4,
        }],
        ir::Linkage::Export,
        true,
    );
    let t_var = m.add_tls_i32("THREAD_ID", 99, 4);
    let ext = m.add_extern_fn(
        "ext_sink",
        ir::CallConv::C,
        &[ir::Type::I64, ir::Type::Ptr],
        &[ir::Type::I64],
        false,
    );
    m.set_symbol_param_ext(ext, 0, ir::ArgExt::Zext);
    m.set_symbol_ret_ext(ext, ir::ArgExt::Sext);

    let mut f = ir::Function::export("rich_fn", &[ir::Type::I64, ir::Type::I128], &[ir::Type::I64]);
    f.set_opt_attr(ir::OptAttr::MinSize);
    f.set_inline(ir::InlineAttr::Hint);
    f.set_section(".text.hot");
    f.set_source_loc(ir::SourceLoc::new(file1, 42, 7));
    let [x, big] = f.params();
    let big_c = f.i128_const(0x1122_3344_5566_7788_99AA_BBCC_DDEE_FF00u128 as i128);
    let big_sum = f.i128_add(big, big_c);
    let lo = f.trunc(ir::Type::I64, big_sum);
    let p_g = f.ptr_sym(g_var, 8);
    let p_t = f.ptr_sym(t_var, 0);
    let tv = f.i32_load(p_t, 0);
    let tv64 = f.ext_s(ir::Type::I64, tv);
    let asm_outs = f.inline_asm(ir::InlineAsmData {
        template: alloc::string::String::from("add {0}, {1}"),
        operands: alloc::vec![
            ir::AsmOperand::InOut {
                reg: ir::AsmRegSpec::Reg,
                in_val: x,
                ty: ir::Type::I64,
                late: false,
            },
            ir::AsmOperand::In {
                reg: ir::AsmRegSpec::Explicit(alloc::string::String::from("rcx")),
                val: lo,
            },
            ir::AsmOperand::Const(7),
            ir::AsmOperand::Sym(ext),
        ],
        clobbers: alloc::vec![alloc::string::String::from("cc")],
        clobber_abi: Some(ir::CallConv::C),
        options: ir::AsmOptions::NOMEM,
    });
    let call_r = f.call(ext, &[asm_outs[0], p_g], ir::Type::I64);
    let final_v = f.i64_add(call_r, tv64);
    f.ret(&[final_v]);
    m.add_function(f);

    let text = m.to_string();
    let encoded = ir::encode_bitcode(&m);
    assert_eq!(&encoded[0..4], &ir::BITCODE_MAGIC);
    assert!(
        encoded.len() < text.len(),
        "binary .obsbc ({} B) should be smaller than textual .obs ({} B)",
        encoded.len(),
        text.len()
    );

    let decoded = ir::decode_bitcode(&encoded).expect("decode_bitcode failed");
    assert_eq!(decoded, m, "decoded .obsbc module must be bit-for-bit identical");
    assert!(ir::verify_module_with_options(&decoded, ir::VerifyOptions::STRICT).is_ok());

    // Corrupted magic / truncated buffer must cleanly return Err(BitcodeError):
    assert!(ir::decode_bitcode(b"NOPE1234").is_err());
    assert!(ir::decode_bitcode(&encoded[..12]).is_err());

    // Also verify `opt(minsize)` round-trips through textual `.obs`:
    assert!(text.contains("opt(minsize)"));
    let reparsed = ir::parse_module(&text).expect("parse_module with opt(minsize)");
    assert_eq!(reparsed.functions[0].attrs.opt, ir::OptAttr::MinSize);
}

#[test]
fn test_bitcode_empty_module_and_all_opt_attrs() {
    let empty = ir::Module::new("empty_mod", ir::Target::aarch64_linux());
    let enc_empty = ir::encode_bitcode(&empty);
    let dec_empty = ir::decode_bitcode(&enc_empty).expect("decode empty module");
    assert_eq!(dec_empty, empty);

    let mut m = ir::Module::new("all_attrs", ir::Target::x86_64_windows());
    let opts = [
        ir::OptAttr::Default,
        ir::OptAttr::None,
        ir::OptAttr::Size,
        ir::OptAttr::MinSize,
        ir::OptAttr::Speed,
    ];
    let ccs = [
        ir::CallConv::Fast,
        ir::CallConv::C,
        ir::CallConv::Cold,
        ir::CallConv::Preserve,
    ];
    let vis = [
        ir::Visibility::Default,
        ir::Visibility::Hidden,
        ir::Visibility::Protected,
    ];
    let links = [
        ir::Linkage::Local,
        ir::Linkage::Export,
        ir::Linkage::Weak,
        ir::Linkage::Export,
    ];
    for (i, &opt) in opts.iter().enumerate() {
        let mut f = ir::Function::new(
            &alloc::format!("fn_{i}"),
            links[i % links.len()],
            &[ir::Type::I64],
            &[ir::Type::I64],
        );
        f.call_conv = ccs[i % ccs.len()];
        f.set_opt_attr(opt);
        f.set_visibility(vis[i % vis.len()]);
        f.set_cold(i == 2);
        f.set_align(if i == 4 { 32 } else { 0 });
        let [x] = f.params();
        f.ret(&[x]);
        m.add_function(f);
    }

    let enc = ir::encode_bitcode(&m);
    let dec = ir::decode_bitcode(&enc).expect("decode all_attrs");
    assert_eq!(dec, m);
    assert!(ir::verify_module_with_options(&dec, ir::VerifyOptions::STRICT).is_ok());
}

#[test]
fn test_bitcode_brtable_call_unwind_simd_and_call_param_attrs() {
    let mut m = ir::Module::new("complex_cfg_bc", ir::Target::aarch64_macos());
    let ext = m.add_extern_fn(
        "may_throw",
        ir::CallConv::C,
        &[ir::Type::Ptr, ir::Type::I8],
        &[ir::Type::I64],
        false,
    );
    m.set_symbol_param_byval(ext, 0, 24, 8);
    m.set_symbol_param_ext(ext, 1, ir::ArgExt::Sext);

    let mut f = ir::Function::export(
        "complex_fn",
        &[ir::Type::I64, ir::Type::Ptr, ir::Type::I8, ir::Type::V128],
        &[ir::Type::I64],
    );
    let [sel, ptr, b8, vec_in] = f.params();
    let arm0 = f.new_block("arm0", &[]);
    let arm1 = f.new_block("arm1", &[]);
    let norm = f.new_block("norm", &[ir::Type::I64]);
    let lpad = f.new_block("lpad", &[ir::Type::Ptr]);
    f.blocks[arm0.index()].unroll_hint = 4;

    f.br_table(sel, arm1, &[arm0, arm1]);

    let [] = f.switch_to(arm0);
    let vsum = f.v128_add(ir::SimdLane::I64x2, vec_in, vec_in);
    let lane = f.v128_extract_lane(ir::SimdLane::I64x2, vsum, 0);
    let (ovf_s, _) = f.i64_add_ovf_s(lane, sel);
    let call_u = f.call_unwind(ext, &[ptr, b8], ir::Type::I64, norm, &[ovf_s], lpad, &[ptr]);
    f.set_call_param_attrs(
        call_u,
        &[
            ir::ParamAttr::byval(24, 8),
            ir::ParamAttr::with_ext(ir::ArgExt::Sext),
        ],
    );

    let [] = f.switch_to(arm1);
    let _ = f.call_indirect_unwind(ptr, &[ptr, b8], ir::Type::I64, norm, &[sel], lpad, &[ptr]);

    let [nval] = f.switch_to(norm);
    f.ret(&[nval]);

    let [exc] = f.switch_to(lpad);
    f.resume_unwind(exc);
    m.add_function(f);

    let enc = ir::encode_bitcode(&m);
    let dec = ir::decode_bitcode(&enc).expect("decode complex CFG bitcode");
    assert_eq!(dec, m);
    assert!(ir::verify_module_with_options(&dec, ir::VerifyOptions::STRICT).is_ok());
}

#[test]
fn test_bitcode_rejects_bad_version_and_truncated_streams() {
    let mut m = ir::Module::new("trunc_test", ir::Target::x86_64_linux());
    let mut f = ir::Function::export("id", &[ir::Type::I64], &[ir::Type::I64]);
    let [x] = f.params();
    f.ret(&[x]);
    m.add_function(f);

    let enc = ir::encode_bitcode(&m);
    let mut bad_ver = enc.clone();
    bad_ver[4] = 99;
    bad_ver[5] = 0;
    let err = ir::decode_bitcode(&bad_ver).unwrap_err();
    assert!(err.message.contains("unsupported .obsbc version"));

    for cut in 0..enc.len() {
        assert!(
            ir::decode_bitcode(&enc[..cut]).is_err(),
            "prefix of length {cut} / {} should return Err",
            enc.len()
        );
    }
}

/// Every module-level form and attribute, and the instructions whose text used to lose
/// information, must survive print -> parse unchanged: the bitcode is compared byte for byte.
#[test]
fn text_round_trip_keeps_data_attributes_and_call_details() {
    use ir::{ArgExt, CallConv, FloatCC, Linkage, ParamAttr, Type, Visibility};

    let mut m = ir::Module::new("everything", ir::Target::x86_64_linux());

    // Consts: text, binary, zero-filled, and one holding relocations.
    m.add_const("TEXT", b"hi \"there\"\\\n\0", 1);
    let bin = m.add_const("BIN", &[0xe8, 0x03, 0, 0, 0, 0, 0, 0, 0xff, 0], 8);
    m.add_const("ZERO", &[0; 16], 16);
    let vtable = m.add_const("VTABLE", &[0; 16], 8);
    if let ir::SymKind::Const(i) = m.symbols[bin.index()].1 {
        let a = &mut m.consts[i].attrs;
        a.section = Some(".rodata.bin".to_string());
        a.used = true;
        a.visibility = Visibility::Hidden;
    }

    // Globals: a scalar, a read-only local byte table, an extern declaration.
    m.add_global_i64("COUNTER", -5, 8);
    let table = m.add_global_bytes_with_linkage("TABLE", &[1, 2, 3, 4], 4, &[], Linkage::Local, true);
    m.declare_static("EXT_DATA", 8);

    // Thread-locals: a negative i32, an exported byte buffer.
    m.add_tls_i32("TL_COUNT", -1, 4);
    m.add_tls_bytes_with_linkage("TL_BUF", &[9, 0, 0, 0, 0, 0, 0, 0], 8, &[], Linkage::Export);

    // An extern with parameter and return attributes.
    let ext = m.add_extern_fn("ext_fn", CallConv::C, &[Type::I8, Type::Ptr], &[Type::I8], true);
    m.extern_fns[0].param_attrs = alloc::vec![ParamAttr { ext: ArgExt::Sext, ..ParamAttr::NONE }, ParamAttr::byval(24, 8)];
    m.extern_fns[0].ret_ext = ArgExt::Zext;

    // Callees returning i128, f64 and nothing.
    let mut wide = ir::Function::local("wide", &[], &[Type::I128]);
    let w = wide.i128_const(-(1i128 << 100));
    wide.ret(&[w]);
    let wide = m.add_function(wide);
    let mut fp = ir::Function::local("fp", &[Type::I8, Type::Ptr], &[Type::F64]);
    fp.set_param_ext(0, ArgExt::Sext);
    fp.set_param_byval(1, 24, 8);
    let x = fp.f64_const(2.5);
    fp.ret(&[x]);
    let fp = m.add_function(fp);
    let mut nothing = ir::Function::local("nothing", &[], &[]);
    nothing.set_ret_ext(ArgExt::None);
    nothing.ret(&[]);
    let nothing = m.add_function(nothing);

    // A variadic function in its own section using the rest.
    let mut f = ir::Function::export("main", &[Type::I32], &[Type::I8]);
    f.set_variadic(true);
    f.attrs.section = Some(".text.main".to_string());
    f.set_ret_ext(ArgExt::Sext);
    let ap = f.stack_slot(24, 8);
    f.va_start(ap);
    let va = f.va_arg(Type::I32, ap);
    f.va_end(ap);
    let h = f.f64_const(1.5);
    let lt = f.fcmp(FloatCC::Lt, h, h);
    let uno = f.fcmp(FloatCC::Uno, h, h);
    let _ = (va, lt, uno);
    let dst = f.stack_slot(64, 8);
    let src = f.ptr_sym(table, 0);
    let len = f.i64_const(4);
    let byte = f.i8_const(7);
    f.mem_copy_imm(dst, src, 4);
    f.mem_move(dst, src, len);
    f.mem_move_imm(dst, src, 3);
    f.mem_fill_imm(dst, byte, 40);
    f.mem_fill(dst, byte, len);
    let r128 = f.call(wide, &[], Type::I128);
    let _ = r128;
    let agg = f.stack_slot(24, 8);
    let rf = f.call(fp, &[byte, agg], Type::F64);
    f.set_call_param_attrs(rf, &[ParamAttr { ext: ArgExt::Sext, ..ParamAttr::NONE }, ParamAttr::byval(24, 8)]);
    let _ = rf;
    f.call(nothing, &[], Type::Void);
    let re = f.call(ext, &[byte, agg], Type::I8);
    f.set_call_param_attrs(re, &[ParamAttr::NONE, ParamAttr::byval(24, 8)]);
    let fptr = f.ptr_sym(fp, 0);
    let ri = f.call_indirect(fptr, &[byte, agg], Type::F64);
    f.set_call_param_attrs(ri, &[ParamAttr { ext: ArgExt::Zext, ..ParamAttr::NONE }]);
    let printf = f.call_variadic(ext, 1, &[byte, agg, len], Type::I8);
    f.set_call_param_attrs(printf, &[ParamAttr { ext: ArgExt::Sext, ..ParamAttr::NONE }]);
    f.call_variadic(ext, 2, &[byte, agg], Type::Void);
    f.call_indirect_variadic(fptr, 0, &[], Type::F64);
    f.ret(&[re]);
    m.add_function(f);

    // Relocations: the vtable points at two functions, the table at the vtable.
    m.add_const_reloc(vtable, 0, fp, 0);
    m.add_const_reloc(vtable, 8, nothing, 16);
    m.add_global_reloc(table, 0, vtable, -8);

    let text = m.to_string();
    let parsed = ir::parse_module(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert_eq!(parsed.consts, m.consts, "{text}");
    assert_eq!(parsed.globals, m.globals, "{text}");
    assert_eq!(parsed.tls_vars, m.tls_vars, "{text}");
    assert_eq!(parsed.extern_fns, m.extern_fns, "{text}");
    for (p, o) in parsed.functions.iter().zip(&m.functions) {
        assert_eq!(p.attrs, o.attrs, "@{}\n{text}", o.name);
        assert_eq!(p.insts, o.insts, "@{}\n{text}", o.name);
        assert_eq!(p.call_param_attrs, o.call_param_attrs, "@{}\n{text}", o.name);
    }
    assert!(ir::encode_bitcode(&parsed) == ir::encode_bitcode(&m), "bitcode differs after a text round trip:\n{text}");
    assert_eq!(parsed.to_string(), text);
}

/// Every named target parses from its short `target` line, and every target's printed
/// `target arch=..., os=..., abi=...` line parses back to the same target.
#[test]
fn target_lines_parse_and_round_trip() {
    let named = [
        ("x86_64-linux", ir::Target::x86_64_linux()),
        ("x86_64-macos", ir::Target::x86_64_macos()),
        ("x86_64-windows", ir::Target::x86_64_windows()),
        ("aarch64-linux", ir::Target::aarch64_linux()),
        ("aarch64-macos", ir::Target::aarch64_macos()),
        ("aarch64-windows", ir::Target::aarch64_windows()),
        ("aarch64-android", ir::Target::aarch64_android()),
        ("x86_64-android", ir::Target::x86_64_android()),
        ("systemz-linux", ir::Target::systemz_linux()),
        ("s390x-unknown-linux-gnu", ir::Target::systemz_linux()),
        ("m68k-bare", ir::Target::m68k_bare()),
        ("riscv64-linux", ir::Target::riscv64_linux()),
        ("wasm32-wasi", ir::Target::wasm32_wasi()),
    ];
    for (name, target) in named {
        let parsed = ir::parse_module(&alloc::format!("target {name}\n"))
            .unwrap_or_else(|e| panic!("`target {name}`: {e:?}"));
        assert_eq!(parsed.target, target, "`target {name}`");
        let printed = ir::Module::new("m", target).to_string();
        let back = ir::parse_module(&printed).unwrap_or_else(|e| panic!("{printed}: {e:?}"));
        assert_eq!(back.target, target, "{printed}");
    }
}
