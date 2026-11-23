#[allow(unused_imports)]
use super::*;

#[test]
fn test_e2e_macos_phase10_i128_varargs_callee_and_call_unwind() {
    let target = ir::Target::aarch64_macos();
    let mut m = ir::Module::new("phase10_130_of_130", target);

    // 1. i128 arithmetic helper called by another i128 function:
    //    `i128_add_mul(a: i128, b: i128) -> i128 { return (a + b) * 3 - (a ^ b); }`
    let mut f_i128_arith = ir::Function::export(
        "i128_arith",
        &[ir::Type::I128, ir::Type::I128],
        &[ir::Type::I128],
    );
    let [a, b] = f_i128_arith.params();
    let sum = f_i128_arith.i128_add(a, b);
    let c3 = f_i128_arith.i128_const(3);
    let prod = f_i128_arith.i128_mul(sum, c3);
    let x = f_i128_arith.i128_xor(a, b);
    let out = f_i128_arith.i128_sub(prod, x);
    f_i128_arith.ret(&[out]);
    let arith_sym = m.add_function(f_i128_arith);

    // 2. i128 variable shifts (`Shl`, `ShrU`, `ShrS`) + StackSlot load/store + call:
    let mut f_shl = ir::Function::export(
        "i128_shl_fn",
        &[ir::Type::I128, ir::Type::I64],
        &[ir::Type::I128],
    );
    let [v, s] = f_shl.params();
    let r = f_shl.i128_shl(v, s);
    f_shl.ret(&[r]);
    m.add_function(f_shl);

    let mut f_shru = ir::Function::export(
        "i128_shru_fn",
        &[ir::Type::I128, ir::Type::I64],
        &[ir::Type::I128],
    );
    let [v, s] = f_shru.params();
    let r = f_shru.i128_shr_u(v, s);
    f_shru.ret(&[r]);
    m.add_function(f_shru);

    let mut f_shrs = ir::Function::export(
        "i128_shrs_fn",
        &[ir::Type::I128, ir::Type::I64],
        &[ir::Type::I128],
    );
    let [v, s] = f_shrs.params();
    let r = f_shrs.i128_shr_s(v, s);
    f_shrs.ret(&[r]);
    m.add_function(f_shrs);

    // 3. i128 comparisons (Eq, Ult, Ugt, Slt, Sgt) + ExtS/ExtU/Trunc/Select + Call:
    let mut f_cmp = ir::Function::export(
        "i128_cmp_and_call",
        &[ir::Type::I128, ir::Type::I128],
        &[ir::Type::I64],
    );
    let [ca, cb] = f_cmp.params();
    let slot = f_cmp.stack_slot(16, 16);
    f_cmp.i128_store(slot, ca, 0);
    let loaded_a = f_cmp.i128_load(slot, 0);
    let called = f_cmp.call(arith_sym, &[loaded_a, cb], ir::Type::I128);
    let is_slt = f_cmp.i128_cmp(ir::IntCC::Slt, ca, cb);
    let is_ult = f_cmp.i128_cmp(ir::IntCC::Ult, ca, cb);
    let is_eq = f_cmp.i128_cmp(ir::IntCC::Eq, ca, cb);
    let picked = f_cmp.i128_select(is_slt, called, cb);
    let low64 = f_cmp.trunc(ir::Type::I64, picked);
    let b0 = f_cmp.ext_u(ir::Type::I64, is_slt);
    let b1 = f_cmp.ext_u(ir::Type::I64, is_ult);
    let b2 = f_cmp.ext_u(ir::Type::I64, is_eq);
    let s1 = f_cmp.i64_shl_imm(b1, 1);
    let s2 = f_cmp.i64_shl_imm(b2, 2);
    let flags = f_cmp.i64_or(b0, s1);
    let flags = f_cmp.i64_or(flags, s2);
    let res = f_cmp.i64_xor(low64, flags);
    f_cmp.ret(&[res]);
    m.add_function(f_cmp);

    // 4. Variadic callee (`VaStart`, `VaArg`, `VaEnd`) + variadic caller!
    let mut f_va_sum = ir::Function::export("va_sum", &[ir::Type::I64], &[ir::Type::I64]);
    f_va_sum.set_variadic(true);
    let [count] = f_va_sum.params();
    let ap_slot = f_va_sum.stack_slot(8, 8);
    f_va_sum.va_start(ap_slot);
    let loop_bb = f_va_sum.new_block("loop", &[ir::Type::I64, ir::Type::I64]);
    let body_bb = f_va_sum.new_block("body", &[]);
    let done_bb = f_va_sum.new_block("done", &[]);
    let z0 = f_va_sum.i64_const(0);
    let o1 = f_va_sum.i64_const(1);
    f_va_sum.br(loop_bb, &[z0, z0]);
    let [idx, acc] = f_va_sum.switch_to(loop_bb);
    let cond = f_va_sum.i64_cmp(ir::IntCC::Slt, idx, count);
    f_va_sum.br_if(cond, body_bb, &[], done_bb, &[]);
    let [] = f_va_sum.switch_to(body_bb);
    let next_arg = f_va_sum.va_arg(ir::Type::I64, ap_slot);
    let acc2 = f_va_sum.i64_add(acc, next_arg);
    let idx2 = f_va_sum.i64_add(idx, o1);
    f_va_sum.br(loop_bb, &[idx2, acc2]);
    let [] = f_va_sum.switch_to(done_bb);
    f_va_sum.va_end(ap_slot);
    f_va_sum.ret(&[acc]);
    let va_sum_sym = m.add_function(f_va_sum);

    let mut f_va_driver = ir::Function::export("call_va_sum", &[], &[ir::Type::I64]);
    let c4 = f_va_driver.i64_const(4);
    let c10 = f_va_driver.i64_const(10);
    let c20 = f_va_driver.i64_const(20);
    let c30 = f_va_driver.i64_const(30);
    let c40 = f_va_driver.i64_const(40);
    let total = f_va_driver.call_variadic(va_sum_sym, 1, &[c4, c10, c20, c30, c40], ir::Type::I64);
    f_va_driver.ret(&[total]);
    m.add_function(f_va_driver);

    // 5. `CallUnwind` + `ResumeUnwind` + LSDA call-site emission:
    let mut f_safe = ir::Function::export("safe_add", &[ir::Type::I64, ir::Type::I64], &[ir::Type::I64]);
    let [sa, sb] = f_safe.params();
    let sr = f_safe.i64_add(sa, sb);
    f_safe.ret(&[sr]);
    let safe_sym = m.add_function(f_safe);

    let mut f_inv = ir::Function::export("invoke_safe_add", &[ir::Type::I64, ir::Type::I64], &[ir::Type::I64]);
    let [ia, ib] = f_inv.params();
    let normal_bb = f_inv.new_block("normal", &[]);
    let unwind_bb = f_inv.new_block("unwind_lp", &[]);
    let inv_res = f_inv.call_unwind(safe_sym, &[ia, ib], ir::Type::I64, normal_bb, &[], unwind_bb, &[]);
    let [] = f_inv.switch_to(normal_bb);
    let bonus = f_inv.i64_const(2);
    let final_v = f_inv.i64_add(inv_res, bonus);
    f_inv.ret(&[final_v]);
    let [] = f_inv.switch_to(unwind_bb);
    let null_exn = f_inv.ptr_const(0);
    f_inv.resume_unwind(null_exn);
    m.add_function(f_inv);

    ir::verify_module_with_options(&m, ir::VerifyOptions::STRICT)
        .expect("strict verify Phase 10 module");

    let art = obsidian::compile_module_to_artifact(&m);
    // Verify `invoke_safe_add` emitted a CallSiteUnwind + valid LSDA bytes!
    let inv_unwind = art
        .unwind_records
        .iter()
        .find(|u| art.symbols[u.func_sym.index()].name == "invoke_safe_add")
        .expect("unwind record for invoke_safe_add");
    assert_eq!(inv_unwind.call_sites.len(), 1);
    assert!(inv_unwind.call_sites[0].landing_pad_offset > inv_unwind.call_sites[0].call_offset);
    let lsda = obsidian::dwarf::emit_lsda(inv_unwind);
    assert!(lsda.len() >= 8 && lsda[0] == 0xFF && lsda[1] == 0xFF && lsda[2] == 0x01);

    let jit = obsidian::jit::JitModule::from_artifact_with_resolver(&art, |name| {
        if name == "_Unwind_Resume" {
            // Stub address for JIT linking (never called on non-unwinding normal path)
            Some(0x1000usize as *const u8)
        } else {
            None
        }
    })
    .expect("JIT load Phase 10 module");

    unsafe {
        let f_arith: unsafe extern "C" fn(i128, i128) -> i128 = jit.get_fn("i128_arith").unwrap();
        let a_v: i128 = 0x0123_4567_89AB_CDEF_FEDC_BA98_7654_3210;
        let b_v: i128 = 0x0000_0001_0000_0002_0000_0003_0000_0004;
        let expected = a_v.wrapping_add(b_v).wrapping_mul(3).wrapping_sub(a_v ^ b_v);
        assert_eq!(f_arith(a_v, b_v), expected);

        let f_shl: unsafe extern "C" fn(i128, i64) -> i128 = jit.get_fn("i128_shl_fn").unwrap();
        let f_shru: unsafe extern "C" fn(u128, i64) -> u128 = jit.get_fn("i128_shru_fn").unwrap();
        let f_shrs: unsafe extern "C" fn(i128, i64) -> i128 = jit.get_fn("i128_shrs_fn").unwrap();
        let sample_u: u128 = 0xF123_4567_89AB_CDEF_1122_3344_5566_7788;
        let sample_i: i128 = sample_u as i128; // negative!
        for sh in [0i64, 1, 7, 37, 63, 64, 65, 100, 127] {
            assert_eq!(f_shl(sample_i, sh), sample_i.wrapping_shl(sh as u32), "shl {sh}");
            assert_eq!(f_shru(sample_u, sh), sample_u.wrapping_shr(sh as u32), "shru {sh}");
            assert_eq!(f_shrs(sample_i, sh), sample_i.wrapping_shr(sh as u32), "shrs {sh}");
        }

        let f_cmp: unsafe extern "C" fn(i128, i128) -> i64 =
            jit.get_fn("i128_cmp_and_call").unwrap();
        // a = -5 (<s 10, >u 10), b = 10 -> is_slt=1, is_ult=0, is_eq=0 => flags = 0b001
        let exp_called = (-5i128).wrapping_add(10).wrapping_mul(3).wrapping_sub(-5i128 ^ 10);
        assert_eq!(f_cmp(-5, 10), (exp_called as i64) ^ 0b001);
        // a = 10, b = 10 -> is_slt=0, is_ult=0, is_eq=1 => flags = 0b100, picked = cb = 10
        assert_eq!(f_cmp(10, 10), 10 ^ 0b100);

        let f_va: unsafe extern "C" fn() -> i64 = jit.get_fn("call_va_sum").unwrap();
        assert_eq!(f_va(), 100);

        let f_invoke: unsafe extern "C" fn(i64, i64) -> i64 =
            jit.get_fn("invoke_safe_add").unwrap();
        assert_eq!(f_invoke(19, 21), 42);
    }

    // Also verify the exact same 130/130 module compiles cleanly to x86_64 Linux ELF & Win64 COFF!
    let mut m_x86 = m.clone();
    m_x86.target = ir::Target::x86_64_linux();
    assert!(!obsidian::compile_module_to_object(&m_x86).is_empty());
    m_x86.target = ir::Target::x86_64_windows();
    assert!(!obsidian::compile_module_to_object(&m_x86).is_empty());
}



#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "jit"))]

#[test]
fn test_jit_float_and_mixed_pair_call_returns() {
    use obsidian::ir::{Function, Module, Target, Type};
    use obsidian::jit::JitModule;

    let mut m = Module::new("jit_pair_returns", Target::aarch64_macos());

    // 1. (f64, f64) -> (f64, f64) with swapped return registers (V0 <-> V1):
    let mut swap_ff = Function::export(
        "swap_f64",
        &[Type::F64, Type::F64],
        &[Type::F64, Type::F64],
    );
    let [a, b] = swap_ff.params();
    swap_ff.ret(&[b, a]);
    let sym_swap_ff = m.add_function(swap_ff);

    // 2. (i64, f64) -> (i64, f64) mixed GPR + FP return in (X0, V0):
    let mut mix_if = Function::export(
        "mix_i64_f64",
        &[Type::I64, Type::F64],
        &[Type::I64, Type::F64],
    );
    let [ix, fy] = mix_if.params();
    let ix_out = mix_if.i64_add_imm(ix, 10);
    let two = mix_if.f64_const(2.0);
    let fy_out = mix_if.f64_mul(fy, two);
    mix_if.ret(&[ix_out, fy_out]);
    let sym_mix_if = m.add_function(mix_if);

    // 3. (f64, i64) -> (f64, i64) mixed FP + GPR return in (V0, X0):
    let mut mix_fi = Function::export(
        "mix_f64_i64",
        &[Type::F64, Type::I64],
        &[Type::F64, Type::I64],
    );
    let [fa, ib] = mix_fi.params();
    let three_half = mix_fi.f64_const(3.5);
    let fa_out = mix_fi.f64_add(fa, three_half);
    let four = mix_fi.i64_const(4);
    let ib_out = mix_fi.i64_mul(ib, four);
    mix_fi.ret(&[fa_out, ib_out]);
    let sym_mix_fi = m.add_function(mix_fi);

    // 4. Caller exercising direct `call_pair` and indirect `call_indirect_pair` across all 3 pair signatures:
    let mut driver = Function::export(
        "run_pair_tests",
        &[Type::F64, Type::F64, Type::I64, Type::Ptr],
        &[Type::I64],
    );
    let [x, y, n, out_f64_ptr] = driver.params();

    // Direct call to `swap_f64(x, y)` -> `(y, x)`:
    let (s0, s1) = driver.call_pair(sym_swap_ff, &[x, y], Type::F64, Type::F64);
    // d0 = s0 - s1 = y - x
    let d0 = driver.f64_sub(s0, s1);

    // Direct call to `mix_i64_f64(n, d0)` -> `(n + 10, (y - x) * 2.0)`:
    let (i1, f1) = driver.call_pair(sym_mix_if, &[n, d0], Type::I64, Type::F64);

    // Direct call to `mix_f64_i64(f1, i1)` -> `((y - x) * 2.0 + 3.5, (n + 10) * 4)`:
    let (f2, i2) = driver.call_pair(sym_mix_fi, &[f1, i1], Type::F64, Type::I64);

    // Indirect call to `swap_f64(f2, x)` -> `(x, f2)`:
    let fn_swap = driver.ptr_sym(sym_swap_ff, 0);
    let (ind0, ind1) = driver.call_indirect_pair(fn_swap, &[f2, x], Type::F64, Type::F64);

    // Indirect call to `mix_i64_f64(i2, ind1)` -> `(i2 + 10, f2 * 2.0)`:
    let fn_mix_if = driver.ptr_sym(sym_mix_if, 0);
    let (i3, f3) = driver.call_indirect_pair(fn_mix_if, &[i2, ind1], Type::I64, Type::F64);

    // Store `ind0` (= x) and `f3` (= f2 * 2.0) to `out_f64_ptr[0..2]`:
    driver.f64_store(out_f64_ptr, ind0, 0);
    driver.f64_store(out_f64_ptr, f3, 8);
    driver.ret(&[i3]);
    m.add_function(driver);

    obsidian::ir::verify_module_with_options(&m, obsidian::ir::VerifyOptions::STRICT)
        .expect("strict verify");
    let art = obsidian::compile_module_to_artifact(&m);
    let jit = JitModule::from_artifact(&art).expect("JIT load pair returns");
    unsafe {
        let f_run: unsafe extern "C" fn(f64, f64, i64, *mut f64) -> i64 =
            jit.get_fn("run_pair_tests").unwrap();
        let mut floats = [0.0f64; 2];
        // x = 4.25, y = 10.75, n = 5
        // d0 = 10.75 - 4.25 = 6.5
        // (i1, f1) = (15, 13.0)
        // (f2, i2) = (16.5, 60)
        // (ind0, ind1) = (4.25, 16.5)
        // (i3, f3) = (70, 33.0)
        let res_i = f_run(4.25, 10.75, 5, floats.as_mut_ptr());
        assert_eq!(res_i, 70);
        assert_eq!(floats[0], 4.25);
        assert_eq!(floats[1], 33.0);
    }
}

#[test]
fn test_jit_byval_aggregate_hfa3_hfa4_and_narrow_int_ext() {
    use obsidian::ir::{ArgExt, Function, Module, Target, Type};
    use obsidian::jit::JitModule;

    let mut m = Module::new("jit_byval_hfa_ext", Target::aarch64_macos());

    // 1. On-stack `byval(24, 8)` aggregate parameter: callee mutates its on-stack copy and sums fields
    //    without modifying the caller's original stack slot!
    let mut consume_byval = Function::export(
        "consume_vec3_byval",
        &[Type::Ptr, Type::I8],
        &[Type::I64],
    );
    consume_byval.set_param_byval(0, 24, 8);
    consume_byval.set_param_ext(1, ArgExt::Sext);
    let [agg_ptr, delta_i8] = consume_byval.params();
    let v0 = consume_byval.i64_load(agg_ptr, 0);
    let v1 = consume_byval.i64_load(agg_ptr, 8);
    let v2 = consume_byval.i64_load(agg_ptr, 16);
    // Overwrite `[agg_ptr + 0]` on the callee's by-value stack copy to prove the caller's struct is untouched:
    let clobber = consume_byval.i64_const(999_999);
    consume_byval.i64_store(agg_ptr, clobber, 0);
    let d64 = consume_byval.ext_s(Type::I64, delta_i8);
    let s01 = consume_byval.i64_add(v0, v1);
    let s012 = consume_byval.i64_add(s01, v2);
    let total = consume_byval.i64_add(s012, d64);
    consume_byval.ret(&[total]);
    let sym_consume = m.add_function(consume_byval);

    // 2. 4-element Homogeneous Floating-Point Aggregate (HFA) returning `(f64, f64, f64, f64)` in `D0..D3`
    //    with a 4-register cyclic rotation `ret %b, %c, %d, %a`:
    let mut hfa4 = Function::export(
        "rotate_hfa4",
        &[Type::F64, Type::F64, Type::F64, Type::F64],
        &[Type::F64, Type::F64, Type::F64, Type::F64],
    );
    let [a, b, c, d] = hfa4.params();
    hfa4.ret(&[b, c, d, a]);
    let sym_hfa4 = m.add_function(hfa4);

    // 3. 3-element HFA returning `(f64, f64, f64)` in `D0..D2`:
    let mut hfa3 = Function::export(
        "scale_hfa3",
        &[Type::F64, Type::F64, Type::F64],
        &[Type::F64, Type::F64, Type::F64],
    );
    let [x, y, z] = hfa3.params();
    let two = hfa3.f64_const(2.0);
    let x2 = hfa3.f64_mul(x, two);
    let y2 = hfa3.f64_mul(y, two);
    let z2 = hfa3.f64_mul(z, two);
    hfa3.ret(&[z2, x2, y2]);
    let sym_hfa3 = m.add_function(hfa3);

    // 4. Driver exercising `byval(24, 8)`, `ArgExt::Sext`, direct `call_multi` (4-element HFA),
    //    and indirect `call_indirect_multi` (3-element HFA):
    let mut driver = Function::export(
        "run_byval_and_hfa",
        &[Type::I64, Type::I64, Type::I64, Type::Ptr],
        &[Type::I64],
    );
    let [f0, f1, f2, out_f64_ptr] = driver.params();
    let slot = driver.stack_slot(24, 8);
    driver.i64_store(slot, f0, 0);
    driver.i64_store(slot, f1, 8);
    driver.i64_store(slot, f2, 16);
    let neg5 = driver.i8_const(-5);
    let byval_sum = driver.call(sym_consume, &[slot, neg5], Type::I64);
    // Verify caller's original `slot[0]` is still `f0` (not `999_999`):
    let orig_f0 = driver.i64_load(slot, 0);
    let out_int = driver.i64_add(byval_sum, orig_f0);

    let c1 = driver.f64_const(1.5);
    let c2 = driver.f64_const(2.5);
    let c3 = driver.f64_const(3.5);
    let c4 = driver.f64_const(4.5);
    let r4 = driver.call_multi(
        sym_hfa4,
        &[c1, c2, c3, c4],
        &[Type::F64, Type::F64, Type::F64, Type::F64],
    );
    // `r4` == `[2.5, 3.5, 4.5, 1.5]`
    let fn_hfa3 = driver.ptr_sym(sym_hfa3, 0);
    let r3 = driver.call_indirect_multi(
        fn_hfa3,
        &[r4[0], r4[1], r4[2]],
        &[Type::F64, Type::F64, Type::F64],
    );
    // `r3` == `[4.5 * 2, 2.5 * 2, 3.5 * 2]` == `[9.0, 5.0, 7.0]`
    driver.f64_store(out_f64_ptr, r3[0], 0);
    driver.f64_store(out_f64_ptr, r3[1], 8);
    driver.f64_store(out_f64_ptr, r3[2], 16);
    driver.f64_store(out_f64_ptr, r4[3], 24);
    driver.ret(&[out_int]);
    m.add_function(driver);

    obsidian::ir::verify_module_with_options(&m, obsidian::ir::VerifyOptions::STRICT)
        .expect("strict verify byval + HFA");
    let art = obsidian::compile_module_to_artifact(&m);
    let jit = JitModule::from_artifact(&art).expect("JIT load byval + HFA");
    unsafe {
        let f_run: unsafe extern "C" fn(i64, i64, i64, *mut f64) -> i64 =
            jit.get_fn("run_byval_and_hfa").unwrap();
        let mut floats = [0.0f64; 4];
        // f0 = 10, f1 = 20, f2 = 30, delta = -5 -> byval_sum = 55; orig_f0 = 10 -> out_int = 65
        let res = f_run(10, 20, 30, floats.as_mut_ptr());
        assert_eq!(res, 65);
        assert_eq!(floats, [9.0, 5.0, 7.0, 1.5]);
    }
}
