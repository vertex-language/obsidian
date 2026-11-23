#[allow(unused_imports)]
use super::*;

#[test]
fn test_e2e_macos_phase4_scalar_ops_and_v128_neon_simd_live_jit() {
    let target = ir::Target::aarch64_macos();
    let mut m = ir::Module::new("phase4_live", target);

    // 1. Scalar saturating arith, min/max, bitwise-not, funnel shifts:
    let mut f_sat = ir::Function::export(
        "sat_and_minmax",
        &[ir::Type::I64, ir::Type::I64],
        &[ir::Type::I64],
    );
    let [a, b] = f_sat.params();
    let r = f_sat.add_sat_s(ir::Type::I64, a, b);
    f_sat.ret(&[r]);
    m.add_function(f_sat);

    let mut f_sub_sat_u = ir::Function::export(
        "sub_sat_u64",
        &[ir::Type::I64, ir::Type::I64],
        &[ir::Type::I64],
    );
    let [a, b] = f_sub_sat_u.params();
    let r = f_sub_sat_u.sub_sat_u(ir::Type::I64, a, b);
    f_sub_sat_u.ret(&[r]);
    m.add_function(f_sub_sat_u);

    let mut f_add_sat_u8 = ir::Function::export(
        "add_sat_u8",
        &[ir::Type::I8, ir::Type::I8],
        &[ir::Type::I8],
    );
    let [a, b] = f_add_sat_u8.params();
    let r = f_add_sat_u8.add_sat_u(ir::Type::I8, a, b);
    f_add_sat_u8.ret(&[r]);
    m.add_function(f_add_sat_u8);

    let mut f_minmax = ir::Function::export(
        "min_max_s64",
        &[ir::Type::I64, ir::Type::I64],
        &[ir::Type::I64],
    );
    let [a, b] = f_minmax.params();
    let mn = f_minmax.min_s(ir::Type::I64, a, b);
    let mx = f_minmax.max_s(ir::Type::I64, a, b);
    let diff = f_minmax.i64_sub(mx, mn);
    f_minmax.ret(&[diff]);
    m.add_function(f_minmax);

    let mut f_bitnot = ir::Function::export(
        "bitnot_combo",
        &[ir::Type::I64, ir::Type::I64],
        &[ir::Type::I64],
    );
    let [a, b] = f_bitnot.params();
    let r1 = f_bitnot.and_not(ir::Type::I64, a, b);
    let r2 = f_bitnot.or_not(ir::Type::I64, r1, b);
    let r3 = f_bitnot.xor_not(ir::Type::I64, r2, a);
    f_bitnot.ret(&[r3]);
    m.add_function(f_bitnot);

    let mut f_funnel = ir::Function::export(
        "funnel_left",
        &[ir::Type::I64, ir::Type::I64, ir::Type::I64],
        &[ir::Type::I64],
    );
    let [hi, lo, amt] = f_funnel.params();
    let r = f_funnel.fshl(ir::Type::I64, hi, lo, amt);
    f_funnel.ret(&[r]);
    m.add_function(f_funnel);

    let mut f_fp = ir::Function::export(
        "fma_copysign_f64",
        &[ir::Type::F64, ir::Type::F64, ir::Type::F64, ir::Type::F64],
        &[ir::Type::F64],
    );
    let [fa, fb, fc, fsgn] = f_fp.params();
    let fma_v = f_fp.ffma(ir::Type::F64, fa, fb, fc);
    let signed_v = f_fp.fcopysign(ir::Type::F64, fma_v, fsgn);
    f_fp.ret(&[signed_v]);
    m.add_function(f_fp);

    // 2. Portable 128-bit NEON SIMD (`i32x4` load/splat/add/mul/replace/reduce_add + `f32x4` FMA + `bitselect` + `bitmask`):
    let mut f_simd_i32 = ir::Function::export(
        "simd_i32x4_dot_and_store",
        &[ir::Type::Ptr, ir::Type::Ptr, ir::Type::Ptr],
        &[ir::Type::I32],
    );
    let [pa, pb, pout] = f_simd_i32.params();
    f_simd_i32.mem_prefetch(pa);
    let va = f_simd_i32.v128_load(pa, 0);
    let vb = f_simd_i32.v128_load(pb, 0);
    let prod = f_simd_i32.v128_mul(ir::SimdLane::I32x4, va, vb);
    let one = f_simd_i32.i32_const(1);
    let v_ones = f_simd_i32.v128_splat(ir::SimdLane::I32x4, one);
    let added = f_simd_i32.v128_add(ir::SimdLane::I32x4, prod, v_ones);
    let c99 = f_simd_i32.i32_const(99);
    let replaced = f_simd_i32.v128_replace_lane(ir::SimdLane::I32x4, added, c99, 2);
    f_simd_i32.v128_store(pout, replaced, 0);
    let sum = f_simd_i32.v128_reduce_add(ir::SimdLane::I32x4, replaced);
    f_simd_i32.ret(&[sum]);
    m.add_function(f_simd_i32);

    let mut f_simd_f32 = ir::Function::export(
        "simd_f32x4_fma_reduce",
        &[ir::Type::Ptr, ir::Type::Ptr, ir::Type::Ptr],
        &[ir::Type::F32],
    );
    let [pa, pb, pc] = f_simd_f32.params();
    let va = f_simd_f32.v128_load(pa, 0);
    let vb = f_simd_f32.v128_load(pb, 0);
    let vc = f_simd_f32.v128_load(pc, 0);
    let vfma = f_simd_f32.v128_fma(ir::SimdLane::F32x4, va, vb, vc);
    let total = f_simd_f32.v128_reduce_add(ir::SimdLane::F32x4, vfma);
    f_simd_f32.ret(&[total]);
    m.add_function(f_simd_f32);

    let mut f_simd_mask = ir::Function::export(
        "simd_bitselect_and_bitmask",
        &[ir::Type::Ptr, ir::Type::Ptr, ir::Type::Ptr],
        &[ir::Type::I32],
    );
    let [pmask, pa, pb] = f_simd_mask.params();
    let vmask = f_simd_mask.v128_load(pmask, 0);
    let va = f_simd_mask.v128_load(pa, 0);
    let vb = f_simd_mask.v128_load(pb, 0);
    let sel = f_simd_mask.v128_bitselect(vmask, va, vb);
    let bm = f_simd_mask.v128_bitmask(ir::SimdLane::I32x4, sel);
    f_simd_mask.ret(&[bm]);
    m.add_function(f_simd_mask);

    assert!(ir::verify_module_with_options(&m, ir::VerifyOptions::STRICT).is_ok());

    let art = obsidian::compile_module_to_artifact(&m);
    let jit = obsidian_jit::JitModule::from_artifact(&art).expect("Phase 4 JIT load failed");

    unsafe {
        let sat_s64: unsafe extern "C" fn(i64, i64) -> i64 = jit.get_fn("sat_and_minmax").unwrap();
        assert_eq!(sat_s64(i64::MAX, 10), i64::MAX);
        assert_eq!(sat_s64(i64::MIN, -10), i64::MIN);
        assert_eq!(sat_s64(100, -40), 60);

        let sub_u64: unsafe extern "C" fn(u64, u64) -> u64 = jit.get_fn("sub_sat_u64").unwrap();
        assert_eq!(sub_u64(5, 20), 0);
        assert_eq!(sub_u64(50, 8), 42);

        let add_u8: unsafe extern "C" fn(u8, u8) -> u8 = jit.get_fn("add_sat_u8").unwrap();
        assert_eq!(add_u8(200, 100), 255);
        assert_eq!(add_u8(20, 22), 42);

        let mm: unsafe extern "C" fn(i64, i64) -> i64 = jit.get_fn("min_max_s64").unwrap();
        assert_eq!(mm(-10, 32), 42);
        assert_eq!(mm(32, -10), 42);

        let bn: unsafe extern "C" fn(u64, u64) -> u64 = jit.get_fn("bitnot_combo").unwrap();
        let (a_in, b_in) = (0xF0F0_1234u64, 0x0FF0_5678u64);
        let expected_bn = !(((a_in & !b_in) | !b_in) ^ a_in);
        assert_eq!(bn(a_in, b_in), expected_bn);

        let fl: unsafe extern "C" fn(u64, u64, u64) -> u64 = jit.get_fn("funnel_left").unwrap();
        assert_eq!(fl(0x1234_5678_9ABC_DEF0, 0xFEDC_BA98_7654_3210, 0), 0x1234_5678_9ABC_DEF0);
        assert_eq!(fl(0x1234_5678_9ABC_DEF0, 0xFEDC_BA98_7654_3210, 16), 0x5678_9ABC_DEF0_FEDC);

        let fp: unsafe extern "C" fn(f64, f64, f64, f64) -> f64 = jit.get_fn("fma_copysign_f64").unwrap();
        assert_eq!(fp(3.0, 4.0, 5.0, -1.0), -17.0);
        assert_eq!(fp(3.0, 4.0, 5.0, 2.0), 17.0);

        let simd_i32: unsafe extern "C" fn(*const i32, *const i32, *mut i32) -> i32 =
            jit.get_fn("simd_i32x4_dot_and_store").unwrap();
        let a_arr = [2i32, 3, 4, 5];
        let b_arr = [10i32, 20, 30, 40];
        let mut out_arr = [0i32; 4];
        // prod = [20, 60, 120, 200] -> +1 = [21, 61, 121, 201] -> replace lane 2 with 99 => [21, 61, 99, 201]
        let sum = simd_i32(a_arr.as_ptr(), b_arr.as_ptr(), out_arr.as_mut_ptr());
        assert_eq!(out_arr, [21, 61, 99, 201]);
        assert_eq!(sum, 21 + 61 + 99 + 201);

        let simd_f32: unsafe extern "C" fn(*const f32, *const f32, *const f32) -> f32 =
            jit.get_fn("simd_f32x4_fma_reduce").unwrap();
        let fa_arr = [1.0f32, 2.0, 3.0, 4.0];
        let fb_arr = [2.0f32, 3.0, 4.0, 5.0];
        let fc_arr = [0.5f32, 0.5, 0.5, 0.5];
        // [2.5, 6.5, 12.5, 20.5] -> sum = 42.0!
        assert_eq!(simd_f32(fa_arr.as_ptr(), fb_arr.as_ptr(), fc_arr.as_ptr()), 42.0);

        let simd_mask: unsafe extern "C" fn(*const u32, *const i32, *const i32) -> i32 =
            jit.get_fn("simd_bitselect_and_bitmask").unwrap();
        let mask_arr = [0xFFFF_FFFFu32, 0, 0xFFFF_FFFF, 0];
        let lhs_arr = [-1i32, 10, -5, 20];
        let rhs_arr = [5i32, -2, 7, 3];
        // selected = [-1, -2, -5, 3] -> sign bits [1, 1, 1, 0] -> bitmask 0b0111 = 7!
        assert_eq!(simd_mask(mask_arr.as_ptr(), lhs_arr.as_ptr(), rhs_arr.as_ptr()), 0b0111);
    }

    // Also verify the exact same IR module compiles cleanly to x86_64 Linux ELF & Win64 COFF!
    let mut m_x86 = m.clone();
    m_x86.target = ir::Target::x86_64_linux();
    assert!(!obsidian::compile_module_to_object(&m_x86).is_empty());
    m_x86.target = ir::Target::x86_64_windows();
    assert!(!obsidian::compile_module_to_object(&m_x86).is_empty());
}

#[test]
fn test_e2e_macos_phase6_tailcall_carry_clmul_alloca_and_full_v128_simd() {
    let target = ir::Target::aarch64_macos();
    let mut m = ir::Module::new("phase6_live", target);

    // 1. Tail-recursive sum: `tail_sum(n, acc) = if n == 0 { acc } else { tailcall tail_sum(n - 1, acc + n) }`
    //    Calling with n = 50_000 proves true zero-stack-growth sibling tail call!
    let sym_tail = m.declare_function(
        "tail_sum",
        ir::Linkage::Export,
        ir::CallConv::C,
        &[ir::Type::I64, ir::Type::I64],
        &[ir::Type::I64],
    );
    let mut f_tail = ir::Function::export(
        "tail_sum",
        &[ir::Type::I64, ir::Type::I64],
        &[ir::Type::I64],
    );
    let [n, acc] = f_tail.params();
    let done_bb = f_tail.new_block("done", &[]);
    let rec_bb = f_tail.new_block("rec", &[]);
    let z = f_tail.i64_const(0);
    let is_zero = f_tail.i64_cmp(ir::IntCC::Eq, n, z);
    f_tail.br_if(is_zero, done_bb, &[], rec_bb, &[]);
    let [] = f_tail.switch_to(done_bb);
    f_tail.ret(&[acc]);
    let [] = f_tail.switch_to(rec_bb);
    let n1 = f_tail.i64_add_imm(n, -1);
    let acc1 = f_tail.i64_add(acc, n);
    f_tail.tail_call(sym_tail, &[n1, acc1]);
    m.define_function_body(sym_tail, f_tail);

    // 2. Indirect tail call: `tail_ind(fn_ptr, x, y) -> tailcall.indirect fn_ptr(x, y)`
    let mut f_ind = ir::Function::export(
        "tail_ind",
        &[ir::Type::Ptr, ir::Type::I64, ir::Type::I64],
        &[ir::Type::I64],
    );
    let [fp, x, y] = f_ind.params();
    f_ind.tail_call_indirect(fp, &[x, y]);
    m.add_function(f_ind);

    // 3. `AddCarry` & `SubBorrow` 128-bit addition (`add128(a_lo, a_hi, b_lo, b_hi, out_ptr) -> carry_out`):
    let mut f_adc = ir::Function::export(
        "add_carry_128",
        &[ir::Type::I64, ir::Type::I64, ir::Type::I64, ir::Type::I64, ir::Type::Ptr],
        &[ir::Type::I64],
    );
    let [a_lo, a_hi, b_lo, b_hi, out_p] = f_adc.params();
    let c0 = f_adc.i1_const(false);
    let (s_lo, c1) = f_adc.add_carry(ir::Type::I64, a_lo, b_lo, c0);
    let (s_hi, c2) = f_adc.add_carry(ir::Type::I64, a_hi, b_hi, c1);
    f_adc.i64_store(out_p, s_lo, 0);
    f_adc.i64_store(out_p, s_hi, 8);
    let c2_ext = f_adc.ext_u(ir::Type::I64, c2);
    f_adc.ret(&[c2_ext]);
    m.add_function(f_adc);

    let mut f_sbb = ir::Function::export(
        "sub_borrow_128",
        &[ir::Type::I64, ir::Type::I64, ir::Type::I64, ir::Type::I64, ir::Type::Ptr],
        &[ir::Type::I64],
    );
    let [a_lo, a_hi, b_lo, b_hi, out_p] = f_sbb.params();
    let b0 = f_sbb.i1_const(false);
    let (d_lo, b1) = f_sbb.sub_borrow(ir::Type::I64, a_lo, b_lo, b0);
    let (d_hi, b2) = f_sbb.sub_borrow(ir::Type::I64, a_hi, b_hi, b1);
    f_sbb.i64_store(out_p, d_lo, 0);
    f_sbb.i64_store(out_p, d_hi, 8);
    let b2_ext = f_sbb.ext_u(ir::Type::I64, b2);
    f_sbb.ret(&[b2_ext]);
    m.add_function(f_sbb);

    // 4. `Clmul` (GF(2) polynomial multiply):
    let mut f_clmul = ir::Function::export(
        "clmul64",
        &[ir::Type::I64, ir::Type::I64],
        &[ir::Type::I64],
    );
    let [ca, cb] = f_clmul.params();
    let cm = f_clmul.clmul(ir::Type::I64, ca, cb);
    f_clmul.ret(&[cm]);
    m.add_function(f_clmul);

    // 5. `StackAllocDyn` (dynamic runtime-sized stack array):
    let mut f_dyn = ir::Function::export("dyn_alloca_sum", &[ir::Type::I64], &[ir::Type::I64]);
    let [count] = f_dyn.params();
    let bytes = f_dyn.i64_shl_imm(count, 3);
    let buf = f_dyn.stack_alloc_dyn(bytes, 16);
    let v11 = f_dyn.i64_const(11);
    let v31 = f_dyn.i64_const(31);
    f_dyn.i64_store(buf, v11, 0);
    f_dyn.i64_store(buf, v31, 8);
    let r0 = f_dyn.i64_load(buf, 0);
    let r1 = f_dyn.i64_load(buf, 8);
    let tot = f_dyn.i64_add(r0, r1);
    f_dyn.ret(&[tot]);
    m.add_function(f_dyn);

    // 6. Full `v128` SIMD completion: `V128Swizzle`, `V128Shuffle`, `V128ReduceMin`, `V128ReduceMax`:
    let mut f_swiz = ir::Function::export(
        "simd_swizzle_and_shuffle",
        &[ir::Type::Ptr, ir::Type::Ptr, ir::Type::Ptr, ir::Type::Ptr],
        &[ir::Type::I32],
    );
    let [pa, pb, pidx, pout] = f_swiz.params();
    let va = f_swiz.v128_load(pa, 0);
    let vb = f_swiz.v128_load(pb, 0);
    let vidx = f_swiz.v128_load(pidx, 0);
    let sw = f_swiz.v128_swizzle(va, vidx);
    // Shuffle: take first 8 bytes from `sw` (0..8) and next 8 bytes from `vb` (16..24):
    let shuf = f_swiz.v128_shuffle(
        sw,
        vb,
        [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23],
    );
    f_swiz.v128_store(pout, shuf, 0);
    let mn = f_swiz.v128_reduce_min(ir::SimdLane::I32x4, vb, true);
    let mx = f_swiz.v128_reduce_max(ir::SimdLane::I32x4, vb, true);
    let span = f_swiz.sub(ir::Type::I32, mx, mn);
    f_swiz.ret(&[span]);
    m.add_function(f_swiz);

    assert!(ir::verify_module_with_options(&m, ir::VerifyOptions::STRICT).is_ok());

    let art = obsidian::compile_module_to_artifact(&m);
    let jit = obsidian_jit::JitModule::from_artifact(&art).expect("Phase 6 JIT load failed");

    unsafe {
        let tail_sum: unsafe extern "C" fn(i64, i64) -> i64 = jit.get_fn("tail_sum").unwrap();
        assert_eq!(tail_sum(50_000, 0), 50_000 * 50_001 / 2);

        let tail_ind: unsafe extern "C" fn(*const u8, i64, i64) -> i64 = jit.get_fn("tail_ind").unwrap();
        let target_ptr = jit.get_symbol_ptr("tail_sum").unwrap();
        assert_eq!(tail_ind(target_ptr, 100, 0), 5050);

        let adc: unsafe extern "C" fn(u64, u64, u64, u64, *mut [u64; 2]) -> u64 =
            jit.get_fn("add_carry_128").unwrap();
        let mut out128 = [0u64; 2];
        let carry = adc(u64::MAX, 1, 2, 3, &mut out128);
        assert_eq!(out128, [1, 5]);
        assert_eq!(carry, 0);
        let carry2 = adc(u64::MAX, u64::MAX, 1, 0, &mut out128);
        assert_eq!(out128, [0, 0]);
        assert_eq!(carry2, 1);

        let sbb: unsafe extern "C" fn(u64, u64, u64, u64, *mut [u64; 2]) -> u64 =
            jit.get_fn("sub_borrow_128").unwrap();
        let borrow = sbb(0, 5, 1, 2, &mut out128);
        assert_eq!(out128, [u64::MAX, 2]);
        assert_eq!(borrow, 0);

        let clmul: unsafe extern "C" fn(u64, u64) -> u64 = jit.get_fn("clmul64").unwrap();
        // (x + 1) * (x + 1) in GF(2) == x^2 + 1 => 0b11 * 0b11 == 0b101 (5)!
        assert_eq!(clmul(0b11, 0b11), 0b101);
        assert_eq!(clmul(0b1011, 0b1101), 0b1111111); // (x^3+x+1)(x^3+x^2+1) = x^6+x^5+x^4+x^3+x^2+x+1

        let dyn_sum: unsafe extern "C" fn(i64) -> i64 = jit.get_fn("dyn_alloca_sum").unwrap();
        assert_eq!(dyn_sum(16), 42);

        let swiz: unsafe extern "C" fn(*const u8, *const i32, *const u8, *mut u8) -> i32 =
            jit.get_fn("simd_swizzle_and_shuffle").unwrap();
        let table: [u8; 16] = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160];
        let b_i32: [i32; 4] = [-10, 32, 5, 12];
        let indices: [u8; 16] = [3, 0, 20, 1, 7, 2, 255, 4, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut out_bytes = [0u8; 16];
        let span = swiz(table.as_ptr(), b_i32.as_ptr(), indices.as_ptr(), out_bytes.as_mut_ptr());
        // max(32) - min(-10) = 42!
        assert_eq!(span, 42);
        // First 8 bytes come from swizzle(table, indices): [40, 10, 0, 20, 80, 30, 0, 50]
        assert_eq!(&out_bytes[0..8], &[40, 10, 0, 20, 80, 30, 0, 50]);
        // Next 8 bytes come from first 8 bytes of `b_i32` (-10i32, 32i32):
        assert_eq!(&out_bytes[8..12], &(-10i32).to_le_bytes());
        assert_eq!(&out_bytes[12..16], &32i32.to_le_bytes());
    }

    // Verify the exact same Phase 6 IR module compiles cleanly to x86_64 Linux ELF & Win64 COFF!
    let mut m_x86 = m.clone();
    m_x86.target = ir::Target::x86_64_linux();
    assert!(!obsidian::compile_module_to_object(&m_x86).is_empty());
    m_x86.target = ir::Target::x86_64_windows();
    assert!(!obsidian::compile_module_to_object(&m_x86).is_empty());
}
