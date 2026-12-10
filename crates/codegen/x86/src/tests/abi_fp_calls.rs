#[allow(unused_imports)]
use crate::{compile_function, compile_module};
use obsidian_ir as ir;

#[test]
fn test_x86_phase3_floats_and_data_relocs() {
    let mut m = ir::Module::new("phase3_x86", ir::Target::x86_64_linux());
    let str_sym = m.add_const("STR_HELLO", b"hello_obsidian", 1);
    // Fat slice constant in `.rodata` (`[ptr: 8 bytes, len: 8 bytes]`) with embedded pointer relocation:
    let mut fat_slice_bytes = [0u8; 16];
    fat_slice_bytes[8..16].copy_from_slice(&14u64.to_le_bytes());
    let slice_sym = m.add_const_with_relocs(
        "SLICE_HELLO",
        &fat_slice_bytes,
        8,
        &[ir::DataReloc {
            offset: 0,
            sym: str_sym,
            addend: 0,
        }],
    );
    // Mutable global in `.data` pointing to `SLICE_HELLO`:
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
        "f64_quadratic",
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
    let demoted = f.float_demote(chosen);
    let back_f64 = f.float_promote(demoted);
    let out_i64 = f.from_float_trunc_s(ir::Type::I64, back_f64);
    f.ret(&[out_i64]);
    m.add_function(f);

    let art = compile_module(&m);
    assert_eq!(art.relocs.len(), 2);
    // A const holding a pointer lives in data, not read-only text.
    assert_eq!(art.relocs[0].section, obsidian_obj::SectionId::Data);
    assert_eq!(art.relocs[1].section, obsidian_obj::SectionId::Data);
}

#[test]
fn test_win64_xmm_abi_safety_variadics_got_and_float_math() {
    // 1. Win64: Verify callee-saved XMM6..XMM15 are NEVER allocated, and variadic floats mirror into GPRs:
    let win_target = ir::Target::x86_64_windows();
    let mut m_win = ir::Module::new("win64_test", win_target);
    let ext_var = m_win.add_extern_fn(
        "printf",
        ir::CallConv::C,
        &[ir::Type::Ptr],
        &[ir::Type::I32],
        true,
    );
    let fmt = m_win.add_const("FMT", b"%f\0", 1);
    let ext_data = m_win.add_global_bytes_with_linkage(
        "EXT_G",
        &[],
        8,
        &[],
        ir::Linkage::Extern,
        false,
    );

    let mut f = ir::Function::export(
        "win_fp_and_varargs",
        &[ir::Type::F64, ir::Type::F64, ir::Type::F64, ir::Type::F64],
        &[ir::Type::F64],
    );
    let [a, b, c, d] = f.params();
    let s1 = f.f64_add(a, b);
    let s2 = f.f64_add(c, d);
    let s3 = f.f64_mul(s1, s2);
    let ab = f.abs(ir::Type::F64, s3);
    let fl = f.ffloor(ir::Type::F64, ab);
    let ce = f.fceil(ir::Type::F64, fl);
    let tr = f.ftrunc(ir::Type::F64, ce);
    let nr = f.fnearest(ir::Type::F64, tr);
    let fmt_ptr = f.ptr_sym(fmt, 0);
    let _ = f.ptr_sym(ext_data, 0);
    let _ = f.call_variadic(ext_var, 1, &[fmt_ptr, nr], ir::Type::I32);
    f.ret(&[nr]);
    let compiled = compile_function(win_target, &f);
    assert_ne!(
        compiled.regalloc.dirty_callee_saved_vec_mask, 0,
        "Win64 should promote call-spanning float `nr` into a callee-saved XMM6..XMM15 register"
    );
    for loc in &compiled.regalloc.locations {
        if let Some(xmm) = loc.as_x86_simd() {
            let id = xmm as u8;
            assert!(
                id != 4 && id != 5,
                "Win64 must never allocate scratch XMM4/XMM5, got {xmm:?}"
            );
            if id >= 6 {
                assert!(
                    (compiled.regalloc.dirty_callee_saved_vec_mask & (1u32 << id)) != 0,
                    "Win64 callee-saved {xmm:?} must be recorded in dirty_callee_saved_vec_mask"
                );
            }
        }
    }
    // Verify prologue saves (`F3 0F 7F` movdqu store) and epilogue restores (`F3 0F 6F` movdqu load):
    assert!(
        compiled.code.windows(3).any(|w| w == [0xF3, 0x0F, 0x7F]),
        "Win64 prologue must save dirty callee-saved XMM register via movdqu"
    );
    assert!(
        compiled.code.windows(3).any(|w| w == [0xF3, 0x0F, 0x6F]),
        "Win64 epilogue must restore dirty callee-saved XMM register via movdqu"
    );
    m_win.add_function(f);
    let art_win = compile_module(&m_win);
    assert!(
        art_win
            .relocs
            .iter()
            .all(|r| r.kind != obsidian_obj::RelocKind::GotPcRel32),
        "Windows COFF should not emit ELF/Mach-O GOT relocations"
    );

    // 2. Linux SysV64: Extern globals emit `GotPcRel32`, and variadic calls compile cleanly:
    let linux_target = ir::Target::x86_64_linux();
    let mut m_lin = ir::Module::new("linux_got_varargs", linux_target);
    let ext_g = m_lin.add_global_bytes_with_linkage(
        "stdout",
        &[],
        8,
        &[],
        ir::Linkage::Extern,
        false,
    );
    let printf = m_lin.add_extern_fn(
        "printf",
        ir::CallConv::C,
        &[ir::Type::Ptr],
        &[ir::Type::I32],
        true,
    );
    let fmt_lin = m_lin.add_const("FMT", b"%f\0", 1);
    let mut f_lin = ir::Function::export("main", &[ir::Type::F64], &[ir::Type::I32]);
    let [x] = f_lin.params();
    let _g = f_lin.ptr_sym(ext_g, 0);
    let p = f_lin.ptr_sym(fmt_lin, 0);
    let r = f_lin.call_variadic(printf, 1, &[p, x], ir::Type::I32);
    f_lin.ret(&[r]);
    m_lin.add_function(f_lin);
    let art_lin = compile_module(&m_lin);
    assert!(
        art_lin
            .relocs
            .iter()
            .any(|r| r.kind == obsidian_obj::RelocKind::GotPcRel32),
        "Linux x86-64 extern global must emit GotPcRel32"
    );
}

#[test]
fn test_x86_float_and_mixed_pair_call_returns() {
    for target in [ir::Target::x86_64_linux(), ir::Target::x86_64_windows()] {
        let mut m = ir::Module::new("pair_ret_x86", target);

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
        assert!(!art.text.is_empty());
        assert_eq!(art.relocs.len(), 3);
    }
}

#[test]
fn test_x86_byval_win64_i128_c_abi_and_narrow_int_ext() {
    // 1. SysV64 `byval(24, 8)` callee & caller + `ArgExt::Sext` / `ArgExt::Zext`:
    let mut m_sysv = ir::Module::new("byval_sysv", ir::Target::x86_64_linux());
    let mut sum_struct = ir::Function::export(
        "sum_vec3_i64",
        &[ir::Type::Ptr, ir::Type::I8],
        &[ir::Type::I16],
    );
    sum_struct.set_param_byval(0, 24, 8);
    sum_struct.set_param_ext(1, ir::ArgExt::Sext);
    sum_struct.set_ret_ext(ir::ArgExt::Sext);
    let [s_ptr, scale_i8] = sum_struct.params();
    let f0 = sum_struct.i64_load(s_ptr, 0);
    let f1 = sum_struct.i64_load(s_ptr, 8);
    let f2 = sum_struct.i64_load(s_ptr, 16);
    let s01 = sum_struct.i64_add(f0, f1);
    let s012 = sum_struct.i64_add(s01, f2);
    let sc64 = sum_struct.ext_s(ir::Type::I64, scale_i8);
    let tot = sum_struct.i64_add(s012, sc64);
    let out16 = sum_struct.trunc(ir::Type::I16, tot);
    sum_struct.ret(&[out16]);
    let sym_sum = m_sysv.add_function(sum_struct);

    let mut caller = ir::Function::export("call_byval", &[ir::Type::I64], &[ir::Type::I16]);
    let [v] = caller.params();
    let slot = caller.stack_slot(24, 8);
    caller.i64_store(slot, v, 0);
    caller.i64_store(slot, v, 8);
    caller.i64_store(slot, v, 16);
    let neg3 = caller.i8_const(-3);
    let res = caller.call(sym_sum, &[slot, neg3], ir::Type::I16);
    caller.ret(&[res]);
    m_sysv.add_function(caller);

    let art_sysv = compile_module(&m_sysv);
    assert!(!art_sysv.text.is_empty());

    // 2. Win64 `CallConv::C` indirect `i128` parameters + `XMM0` `i128` return:
    let mut m_win = ir::Module::new("win_i128_c", ir::Target::x86_64_windows());
    let mut add128 = ir::Function::export(
        "win_add_i128",
        &[ir::Type::I128, ir::Type::I128],
        &[ir::Type::I128],
    );
    add128.set_call_conv(ir::CallConv::C);
    let [a, b] = add128.params();
    let s = add128.i128_add(a, b);
    add128.ret(&[s]);
    let sym_add128 = m_win.add_function(add128);

    let mut win_caller = ir::Function::export(
        "win_call_i128",
        &[ir::Type::I128, ir::Type::I128],
        &[ir::Type::I128],
    );
    win_caller.set_call_conv(ir::CallConv::C);
    let [ca, cb] = win_caller.params();
    let cr = win_caller.call(sym_add128, &[ca, cb], ir::Type::I128);
    win_caller.ret(&[cr]);
    m_win.add_function(win_caller);

    let art_win = compile_module(&m_win);
    assert!(!art_win.text.is_empty());
}
