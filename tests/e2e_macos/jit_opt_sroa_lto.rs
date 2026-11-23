#[allow(unused_imports)]
use super::*;

#[test]
fn test_jit_sroa_memops_i128_v128_brtable_and_large_memcopy_memfill() {
    use obsidian::ir::{Function, IntCC, Module, Opcode, SimdLane, Target, Type};
    use obsidian::jit::JitModule;

    let mut m = Module::new("sroa_mem2reg_large_memop_jit", Target::aarch64_macos());

    // 1. SROA MemFill + MemCopy struct copy with padding -> 0 StackSlots, live execution:
    let mut f_sroa = Function::export("sroa_copy_fill", &[Type::I32, Type::I64], &[Type::I64]);
    let [a_in, b_in] = f_sroa.params();
    let s1 = f_sroa.stack_slot(24, 8);
    let s2 = f_sroa.stack_slot(24, 8);
    let z8 = f_sroa.i8_const(0);
    f_sroa.mem_fill_imm(s1, z8, 24);
    f_sroa.i32_store(s1, a_in, 0);
    f_sroa.i64_store(s1, b_in, 8);
    f_sroa.mem_copy_imm(s2, s1, 24);
    let a_ld = f_sroa.i32_load(s2, 0);
    let a_ext = f_sroa.ext_s(Type::I64, a_ld);
    let b_ld = f_sroa.i64_load(s2, 8);
    let z_ld = f_sroa.i64_load(s2, 16); // zero-initialized by MemFill!
    let t0 = f_sroa.i64_add(a_ext, b_ld);
    let t1 = f_sroa.i64_add(t0, z_ld);
    f_sroa.ret(&[t1]);
    m.add_function(f_sroa);

    // 2. Promoted 16-byte `Type::I128` + `Type::V128` slots across a loop (with cyclic V128 swap!):
    let mut f_16b = Function::export("loop_i128_v128_slots", &[Type::I64], &[Type::I64]);
    let [n] = f_16b.params();
    let cnt_slot = f_16b.stack_slot(8, 8);
    let acc128_slot = f_16b.stack_slot(16, 16);
    let va_slot = f_16b.stack_slot(16, 16);
    let vb_slot = f_16b.stack_slot(16, 16);
    let c0 = f_16b.i64_const(0);
    let c1_128 = f_16b.i128_const(0);
    let c10 = f_16b.i64_const(10);
    let c20 = f_16b.i64_const(20);
    let va0 = f_16b.v128_splat(SimdLane::I64x2, c10);
    let vb0 = f_16b.v128_splat(SimdLane::I64x2, c20);
    f_16b.i64_store(cnt_slot, c0, 0);
    f_16b.i128_store(acc128_slot, c1_128, 0);
    f_16b.v128_store(va_slot, va0, 0);
    f_16b.v128_store(vb_slot, vb0, 0);

    let loop_hdr = f_16b.new_block("loop_hdr", &[]);
    let loop_body = f_16b.new_block("loop_body", &[]);
    let loop_exit = f_16b.new_block("loop_exit", &[]);
    f_16b.br(loop_hdr, &[]);

    let [] = f_16b.switch_to(loop_hdr);
    let cur_i = f_16b.i64_load(cnt_slot, 0);
    let cond = f_16b.i64_cmp(IntCC::Slt, cur_i, n);
    f_16b.br_if(cond, loop_body, &[], loop_exit, &[]);

    let [] = f_16b.switch_to(loop_body);
    let cur_acc = f_16b.i128_load(acc128_slot, 0);
    let cur_va = f_16b.v128_load(va_slot, 0);
    let cur_vb = f_16b.v128_load(vb_slot, 0);
    let lane_a = f_16b.v128_extract_lane(SimdLane::I64x2, cur_va, 0);
    let lane_a_128 = f_16b.ext_u(Type::I128, lane_a);
    let next_acc = f_16b.i128_add(cur_acc, lane_a_128);
    // Swap `va` and `vb` across the loop backedge (tests cyclic `V128` BlockParam moves!):
    f_16b.v128_store(va_slot, cur_vb, 0);
    f_16b.v128_store(vb_slot, cur_va, 0);
    f_16b.i128_store(acc128_slot, next_acc, 0);
    let next_i = f_16b.i64_add_imm(cur_i, 1);
    f_16b.i64_store(cnt_slot, next_i, 0);
    f_16b.br(loop_hdr, &[]);

    let [] = f_16b.switch_to(loop_exit);
    let done_acc = f_16b.i128_load(acc128_slot, 0);
    let done_lo = f_16b.trunc(Type::I64, done_acc);
    let done_va = f_16b.v128_load(va_slot, 0);
    let done_lane = f_16b.v128_extract_lane(SimdLane::I64x2, done_va, 1);
    let out_sum = f_16b.i64_add(done_lo, done_lane);
    f_16b.ret(&[out_sum]);
    m.add_function(f_16b);

    // 3. `BrTable` critical-edge splitting in `mem2reg`:
    let mut f_sw = Function::export("switch_crit_edge", &[Type::I64], &[Type::I64]);
    let [sel] = f_sw.params();
    let sw_slot = f_sw.stack_slot(8, 8);
    let sw_init = f_sw.i64_const(77);
    f_sw.i64_store(sw_slot, sw_init, 0);
    let arm0 = f_sw.new_block("arm0", &[]);
    let arm1 = f_sw.new_block("arm1", &[]);
    let sw_merge = f_sw.new_block("sw_merge", &[]);
    f_sw.br_table(sel, sw_merge, &[arm0, arm1, sw_merge]);

    let [] = f_sw.switch_to(arm0);
    let a0v = f_sw.i64_const(111);
    f_sw.i64_store(sw_slot, a0v, 0);
    f_sw.br(sw_merge, &[]);

    let [] = f_sw.switch_to(arm1);
    let a1v = f_sw.i64_const(222);
    f_sw.i64_store(sw_slot, a1v, 0);
    f_sw.br(sw_merge, &[]);

    let [] = f_sw.switch_to(sw_merge);
    let sw_res = f_sw.i64_load(sw_slot, 0);
    f_sw.ret(&[sw_res]);
    m.add_function(f_sw);

    // 4. Large constant `MemCopy` (307B = 19*16 + 3) and `MemFill` (307B const, 307B dyn, 37B unrolled):
    let mut f_lcp = Function::export("large_copy_307", &[Type::Ptr, Type::Ptr], &[]);
    let [cp_dst, cp_src] = f_lcp.params();
    f_lcp.mem_copy_imm(cp_dst, cp_src, 307);
    f_lcp.ret(&[]);
    m.add_function(f_lcp);

    let mut f_lfl_c = Function::export("large_fill_const_307", &[Type::Ptr], &[]);
    let [flc_dst] = f_lfl_c.params();
    let b5a = f_lfl_c.i8_const(0x5A);
    f_lfl_c.mem_fill_imm(flc_dst, b5a, 307);
    f_lfl_c.ret(&[]);
    m.add_function(f_lfl_c);

    let mut f_lfl_d = Function::export("large_fill_dyn_307", &[Type::Ptr, Type::I8], &[]);
    let [fld_dst, fld_b] = f_lfl_d.params();
    f_lfl_d.mem_fill_imm(fld_dst, fld_b, 307);
    f_lfl_d.ret(&[]);
    m.add_function(f_lfl_d);

    let mut f_sfl = Function::export("small_fill_37", &[Type::Ptr, Type::I8], &[]);
    let [sf_dst, sf_b] = f_sfl.params();
    f_sfl.mem_fill_imm(sf_dst, sf_b, 37);
    f_sfl.ret(&[]);
    m.add_function(f_sfl);

    // Optimize the entire module with `-O2` (`OptLevel::Default`) and verify 0 StackSlots remain!
    obsidian::opt::optimize_module(&mut m, obsidian::opt::OptLevel::Default);
    for func in &m.functions {
        let has_slot = func.blocks.iter().any(|b| {
            b.insts
                .iter()
                .any(|v| func.insts[v.index()].op == Opcode::StackSlot)
        });
        assert!(
            !has_slot,
            "function `{}` should have 0 StackSlots after OptLevel::Default",
            func.name
        );
    }

    let art = obsidian::compile_module_to_artifact(&m);
    let jit = JitModule::from_artifact(&art).expect("JIT load optimized module");
    unsafe {
        let sroa_fn: unsafe extern "C" fn(i32, i64) -> i64 = jit.get_fn("sroa_copy_fill").unwrap();
        assert_eq!(sroa_fn(-12, 1000), 988);

        let loop_fn: unsafe extern "C" fn(i64) -> i64 = jit.get_fn("loop_i128_v128_slots").unwrap();
        // n = 5 iterations: va starts 10, vb starts 20 -> adds 10, 20, 10, 20, 10 = 70; after 5 swaps va = 20 -> 70 + 20 = 90
        assert_eq!(loop_fn(5), 90);
        // n = 4 iterations: adds 10, 20, 10, 20 = 60; after 4 swaps va = 10 -> 60 + 10 = 70
        assert_eq!(loop_fn(4), 70);

        let sw_fn: unsafe extern "C" fn(i64) -> i64 = jit.get_fn("switch_crit_edge").unwrap();
        assert_eq!(sw_fn(0), 111);
        assert_eq!(sw_fn(1), 222);
        assert_eq!(sw_fn(2), 77);
        assert_eq!(sw_fn(99), 77);

        let cp_fn: unsafe extern "C" fn(*mut u8, *const u8) = jit.get_fn("large_copy_307").unwrap();
        let src: Vec<u8> = (0..307).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
        let mut dst = vec![0xEEu8; 320];
        cp_fn(dst.as_mut_ptr().add(4), src.as_ptr());
        assert_eq!(&dst[..4], &[0xEE; 4], "leading sentinel intact");
        assert_eq!(&dst[4..4 + 307], &src[..], "all 307 bytes copied exactly");
        assert_eq!(&dst[4 + 307..], &[0xEE; 9], "trailing sentinel intact");

        let flc_fn: unsafe extern "C" fn(*mut u8) = jit.get_fn("large_fill_const_307").unwrap();
        let mut fbuf = vec![0xCCu8; 320];
        flc_fn(fbuf.as_mut_ptr().add(3));
        assert_eq!(&fbuf[..3], &[0xCC; 3]);
        assert!(fbuf[3..3 + 307].iter().all(|&b| b == 0x5A));
        assert_eq!(&fbuf[3 + 307..], &[0xCC; 10]);

        let fld_fn: unsafe extern "C" fn(*mut u8, u8) = jit.get_fn("large_fill_dyn_307").unwrap();
        let mut dbuf = vec![0x11u8; 320];
        fld_fn(dbuf.as_mut_ptr().add(5), 0xA5);
        assert_eq!(&dbuf[..5], &[0x11; 5]);
        assert!(dbuf[5..5 + 307].iter().all(|&b| b == 0xA5));
        assert_eq!(&dbuf[5 + 307..], &[0x11; 8]);

        let sf_fn: unsafe extern "C" fn(*mut u8, u8) = jit.get_fn("small_fill_37").unwrap();
        let mut sbuf = vec![0x77u8; 48];
        sf_fn(sbuf.as_mut_ptr().add(2), 0x3C);
        assert_eq!(&sbuf[..2], &[0x77; 2]);
        assert!(sbuf[2..2 + 37].iter().all(|&b| b == 0x3C));
        assert_eq!(&sbuf[2 + 37..], &[0x77; 9]);
    }
}

#[test]
fn test_jit_bitcode_lto_devirt_ipsccp_and_oz_cold_outlining() {
    use obsidian::ir::{
        decode_bitcode, encode_bitcode, CallConv, DataReloc, Function, IntCC, Linkage, Module,
        OptAttr, Target, Type,
    };
    use obsidian::jit::JitModule;
    use obsidian::opt::{merge_ir_modules, optimize_lto, optimize_module, LtoConfig, OptLevel};

    // 1. Two separate modules -> `.obsbc` binary bitcode round-trip -> `merge_ir_modules`
    //    -> `optimize_lto` (vtable devirtualization + IPSCCP + cross-module inlining + pruning) -> live JIT!
    let mut ma = Module::new("jit_lto_a", Target::aarch64_macos());
    let mut vm = Function::export("impl_compute", &[Type::I64], &[Type::I64]);
    let [vx] = vm.params();
    let c5 = vm.i64_const(5);
    let m5 = vm.i64_mul(vx, c5);
    let r5 = vm.i64_add_imm(m5, 3);
    vm.ret(&[r5]);
    let vm_sym = ma.add_function(vm);
    ma.add_global_bytes_with_linkage(
        "MY_VTABLE",
        &[0u8; 8],
        8,
        &[DataReloc {
            offset: 0,
            sym: vm_sym,
            addend: 0,
        }],
        Linkage::Export,
        true,
    );
    let mut local_a = Function::local("dup_local", &[Type::I64], &[Type::I64]);
    let [la] = local_a.params();
    let la_r = local_a.i64_add_imm(la, 1000);
    local_a.ret(&[la_r]);
    ma.add_function(local_a);

    let mut mb = Module::new("jit_lto_b", Target::aarch64_macos());
    let ext_vt = mb.declare_static("MY_VTABLE", 8);
    let mut local_b = Function::local("dup_local", &[Type::I64], &[Type::I64]);
    let [lb] = local_b.params();
    let lb_r = local_b.i64_add_imm(lb, 10);
    local_b.ret(&[lb_r]);
    let lb_sym = mb.add_function(local_b);

    let mut run_fn = Function::export("lto_entry", &[Type::I64], &[Type::I64]);
    let [rx] = run_fn.params();
    let vt_p = run_fn.ptr_sym(ext_vt, 0);
    let fp = run_fn.load(Type::Ptr, vt_p, 0);
    let virt_res = run_fn.call_indirect(fp, &[rx], Type::I64);
    let total = run_fn.call(lb_sym, &[virt_res], Type::I64);
    run_fn.ret(&[total]);
    mb.add_function(run_fn);

    let dec_a = decode_bitcode(&encode_bitcode(&ma)).unwrap();
    let dec_b = decode_bitcode(&encode_bitcode(&mb)).unwrap();
    let mut merged = merge_ir_modules("jit_lto_merged", &[&dec_a, &dec_b]).unwrap();
    let lto_stats = optimize_lto(
        &mut merged,
        &LtoConfig {
            opt_level: OptLevel::Default,
            exported_roots: vec![String::from("lto_entry")],
            internalize: true,
        },
    );
    assert_eq!(lto_stats.calls_devirtualized, 1);
    assert_eq!(merged.functions.len(), 1);

    let art_lto = obsidian::compile_module_to_artifact(&merged);
    let jit_lto = JitModule::from_artifact(&art_lto).expect("JIT load LTO module");
    unsafe {
        let f: unsafe extern "C" fn(i64) -> i64 = jit_lto.get_fn("lto_entry").unwrap();
        // (7 * 5 + 3) + 10 = 48
        assert_eq!(f(7), 48);
        assert_eq!(f(-2), 3);
    }

    // 2. Live Apple Silicon execution of `-Oz` cold-outlined function (both hot & cold outlined paths!):
    let mut m_oz = Module::new("jit_oz_outline", Target::aarch64_macos());
    let mut f_oz = Function::export("oz_checked", &[Type::I64], &[Type::I64]);
    f_oz.call_conv = CallConv::C;
    f_oz.set_opt_attr(OptAttr::MinSize);
    let [x] = f_oz.params();
    let hot = f_oz.new_block("hot", &[]);
    let cold = f_oz.new_block("cold", &[]);
    let zero = f_oz.i64_const(0);
    let ge = f_oz.i64_cmp(IntCC::Sge, x, zero);
    f_oz.br_if_likely(ge, hot, &[], cold, &[]);

    let [] = f_oz.switch_to(hot);
    let hr = f_oz.i64_add_imm(x, 100);
    f_oz.ret(&[hr]);

    let [] = f_oz.switch_to(cold);
    let c1 = f_oz.i64_add_imm(x, -1);
    let c2 = f_oz.i64_mul(c1, x);
    let c3 = f_oz.i64_add_imm(c2, 7);
    let c4 = f_oz.i64_sub(c3, x);
    f_oz.ret(&[c4]);
    m_oz.add_function(f_oz);

    let oz_stats = optimize_module(&mut m_oz, OptLevel::SizeMin);
    assert_eq!(oz_stats.cold_blocks_outlined, 1);
    let art_oz = obsidian::compile_module_to_artifact(&m_oz);
    let jit_oz = JitModule::from_artifact(&art_oz).expect("JIT load -Oz outlined module");
    unsafe {
        let f: unsafe extern "C" fn(i64) -> i64 = jit_oz.get_fn("oz_checked").unwrap();
        assert_eq!(f(5), 105);
        // Cold outlined path for x = -3: ((-3 - 1) * -3) + 7 - (-3) = 12 + 7 + 3 = 22
        assert_eq!(f(-3), 22);
    }
}

#[test]
fn test_jit_sroa_overlapping_self_memmove_nonzero_fill_and_impure_ipsccp() {
    use obsidian::ir::{Function, IntCC, Module, Opcode, OptAttr, Target, TrapReason, Type};
    use obsidian::jit::JitModule;
    use obsidian::opt::{optimize_lto, optimize_module, LtoConfig, OptLevel};

    let mut m = Module::new("jit_edge_opt", Target::aarch64_macos());

    // 1. Overlapping self-`mem.move(s+4, s+0, 8)` inside 12-byte stack struct `[a, b, c]`:
    //    After move: slot[4..8] = old a, slot[8..12] = old b! Returns `slot[4] * 100 + slot[8]`.
    let mut f_ov = Function::export("sroa_self_move", &[Type::I32, Type::I32], &[Type::I32]);
    let [a, b] = f_ov.params();
    let s = f_ov.stack_slot(12, 4);
    f_ov.i32_store(s, a, 0);
    f_ov.i32_store(s, b, 4);
    let s_plus4 = f_ov.ptr_add_imm(s, 4);
    let c8 = f_ov.i64_const(8);
    f_ov.mem_move(s_plus4, s, c8);
    let new_b = f_ov.i32_load(s, 4);
    let new_c = f_ov.i32_load(s, 8);
    let c100 = f_ov.i32_const(100);
    let scaled = f_ov.mul(Type::I32, new_b, c100);
    let sum = f_ov.i32_add(scaled, new_c);
    f_ov.ret(&[sum]);
    m.add_function(f_ov);

    // 2. Non-zero constant `MemFill` (`0x5A`) promoted by SROA into `i32` (`0x5A5A_5A5A`) and `i64`:
    let mut f_nf = Function::export("sroa_fill_5a", &[], &[Type::I64]);
    let sf = f_nf.stack_slot(16, 8);
    let b5a = f_nf.i8_const(0x5A);
    f_nf.mem_fill_imm(sf, b5a, 16);
    let lo32 = f_nf.i32_load(sf, 0);
    let lo64 = f_nf.ext_u(Type::I64, lo32);
    let hi64 = f_nf.i64_load(sf, 8);
    let xr = f_nf.i64_xor(lo64, hi64);
    f_nf.ret(&[xr]);
    m.add_function(f_nf);

    // 3. Impure IPSCCP: stores parameter into global `G_LOG` AND always returns `77`:
    let g_log = m.add_global_i64("G_LOG", 0, 8);
    let mut f_imp = Function::local("log_and_77", &[Type::I64], &[Type::I64]);
    let [lx] = f_imp.params();
    let gp = f_imp.ptr_sym(g_log, 0);
    f_imp.i64_store(gp, lx, 0);
    let c77 = f_imp.i64_const(77);
    f_imp.ret(&[c77]);
    let imp_sym = m.add_function(f_imp);

    let mut f_call_imp = Function::export("run_impure_ipsccp", &[Type::I64], &[Type::I64]);
    let [ix] = f_call_imp.params();
    let r77 = f_call_imp.call(imp_sym, &[ix], Type::I64);
    let gp2 = f_call_imp.ptr_sym(g_log, 0);
    let logged = f_call_imp.i64_load(gp2, 0);
    let tot = f_call_imp.i64_add(r77, logged);
    f_call_imp.ret(&[tot]);
    m.add_function(f_call_imp);

    // 4. `-Oz` cold `Trap` block outlining (hot path runs cleanly without trapping):
    let mut f_trap = Function::export("oz_hot_no_trap", &[Type::I64], &[Type::I64]);
    f_trap.set_opt_attr(OptAttr::MinSize);
    let [tx] = f_trap.params();
    let hot = f_trap.new_block("hot", &[]);
    let cold = f_trap.new_block("cold_trap", &[]);
    let tz = f_trap.i64_const(0);
    let ok = f_trap.i64_cmp(IntCC::Sgt, tx, tz);
    f_trap.br_if_likely(ok, hot, &[], cold, &[]);
    let [] = f_trap.switch_to(hot);
    let hr = f_trap.i64_add_imm(tx, 9);
    f_trap.ret(&[hr]);
    let [] = f_trap.switch_to(cold);
    let t1 = f_trap.i64_add_imm(tx, 1);
    let t2 = f_trap.i64_mul(t1, tx);
    let _t3 = f_trap.i64_add_imm(t2, 3);
    f_trap.trap(TrapReason::Unreachable);
    m.add_function(f_trap);

    let _ = optimize_lto(
        &mut m,
        &LtoConfig {
            opt_level: OptLevel::Default,
            exported_roots: vec![
                String::from("sroa_self_move"),
                String::from("sroa_fill_5a"),
                String::from("run_impure_ipsccp"),
                String::from("oz_hot_no_trap"),
            ],
            internalize: true,
        },
    );
    let _ = optimize_module(&mut m, OptLevel::Default);

    // Confirm SROA eliminated all StackSlots from `sroa_self_move` and `sroa_fill_5a`:
    for fname in ["sroa_self_move", "sroa_fill_5a"] {
        let f = m.functions.iter().find(|f| f.name == fname).unwrap();
        assert!(!f.blocks.iter().any(|b| b.insts.iter().any(|v| f.insts[v.index()].op == Opcode::StackSlot)));
    }

    let art = obsidian::compile_module_to_artifact(&m);
    let jit = JitModule::from_artifact(&art).expect("JIT load edge opt module");
    unsafe {
        let f_mv: unsafe extern "C" fn(i32, i32) -> i32 = jit.get_fn("sroa_self_move").unwrap();
        // a=17, b=23 -> new_b=17, new_c=23 -> 17*100 + 23 = 1723 (if non-overlap-safe would be 1717!)
        assert_eq!(f_mv(17, 23), 1723);

        let f_5a: unsafe extern "C" fn() -> i64 = jit.get_fn("sroa_fill_5a").unwrap();
        let expected = (0x5A5A_5A5Au64 ^ 0x5A5A_5A5A_5A5A_5A5Au64) as i64;
        assert_eq!(f_5a(), expected);

        let f_imp_jit: unsafe extern "C" fn(i64) -> i64 = jit.get_fn("run_impure_ipsccp").unwrap();
        // Global store side effect MUST have executed (logged = 123) + constant return 77 = 200!
        assert_eq!(f_imp_jit(123), 200);

        let f_oz_t: unsafe extern "C" fn(i64) -> i64 = jit.get_fn("oz_hot_no_trap").unwrap();
        assert_eq!(f_oz_t(33), 42);
    }
}
