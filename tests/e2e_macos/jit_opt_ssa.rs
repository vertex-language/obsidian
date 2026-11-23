#[allow(unused_imports)]
use super::*;

#[test]
fn test_e2e_macos_opt_mem2reg_cyclic_block_params_cse_and_inline() {
    let target = ir::Target::aarch64_macos();

    // 1. Fibonacci using StackSlots (`a`, `b`, `i`, `tmp`) with a cyclic swap on the loop backedge.
    //    Mem2Reg promotes all 4 slots into loop Basic Block Parameters `(a, b, i)`, where the
    //    backedge passes `(b, a + b, i + 1)` — exercising BOTH Mem2Reg AND cycle-safe parallel
    //    block-argument moves in AArch64 codegen!
    let mut fn_fib = ir::Function::export("fib_slots", &[ir::Type::I64], &[ir::Type::I64]);
    let [v_n] = fn_fib.params();
    let slot_a = fn_fib.stack_slot(8, 8);
    let slot_b = fn_fib.stack_slot(8, 8);
    let slot_i = fn_fib.stack_slot(8, 8);
    let slot_tmp = fn_fib.stack_slot(8, 8);
    let zero = fn_fib.i64_const(0);
    let one = fn_fib.i64_const(1);
    fn_fib.i64_store(slot_a, zero, 0);
    fn_fib.i64_store(slot_b, one, 0);
    fn_fib.i64_store(slot_i, zero, 0);

    let loop_bb = fn_fib.new_block("loop", &[]);
    let body_bb = fn_fib.new_block("body", &[]);
    let exit_bb = fn_fib.new_block("exit", &[]);
    fn_fib.br(loop_bb, &[]);

    let [] = fn_fib.switch_to(loop_bb);
    let cur_i = fn_fib.i64_load(slot_i, 0);
    let cond = fn_fib.i64_cmp(ir::IntCC::Ult, cur_i, v_n);
    fn_fib.br_if(cond, body_bb, &[], exit_bb, &[]);

    let [] = fn_fib.switch_to(body_bb);
    let a = fn_fib.i64_load(slot_a, 0);
    let b = fn_fib.i64_load(slot_b, 0);
    let sum = fn_fib.i64_add(a, b);
    fn_fib.i64_store(slot_tmp, b, 0);
    let next_a = fn_fib.i64_load(slot_tmp, 0);
    fn_fib.i64_store(slot_a, next_a, 0);
    fn_fib.i64_store(slot_b, sum, 0);
    let i_val = fn_fib.i64_load(slot_i, 0);
    let next_i = fn_fib.i64_add_imm(i_val, 1);
    fn_fib.i64_store(slot_i, next_i, 0);
    fn_fib.br(loop_bb, &[]);

    let [] = fn_fib.switch_to(exit_bb);
    let res = fn_fib.i64_load(slot_a, 0);
    fn_fib.ret(&[res]);

    // Compile unoptimized (-O0) and optimized (-O3) and verify BOTH produce identical Fibonacci values:
    let compiled_o0 = codegen_aarch64::compile_function(target, &fn_fib);

    let mut fn_fib_opt = fn_fib.clone();
    let stats = obsidian::opt::optimize_function(&mut fn_fib_opt, obsidian::opt::OptLevel::Aggressive);
    assert_eq!(stats.slots_promoted, 4, "all 4 stack slots must be promoted to SSA");
    assert!(
        fn_fib_opt
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .all(|v| !matches!(
                fn_fib_opt.insts[v.index()].op,
                ir::Opcode::StackSlot | ir::Opcode::Load | ir::Opcode::Store
            )),
        "optimized Fibonacci should have zero stack slots, loads, or stores"
    );
    let compiled_o3 = codegen_aarch64::compile_function(target, &fn_fib_opt);
    assert!(
        compiled_o3.code.len() < compiled_o0.code.len(),
        "optimized AArch64 code ({} B) should be smaller than -O0 ({} B)",
        compiled_o3.code.len(),
        compiled_o0.code.len()
    );

    unsafe {
        let jit_o0 = JitBuffer::new(&compiled_o0.code);
        let jit_o3 = JitBuffer::new(&compiled_o3.code);
        let f_o0: unsafe extern "C" fn(u64) -> u64 = core::mem::transmute(jit_o0.ptr);
        let f_o3: unsafe extern "C" fn(u64) -> u64 = core::mem::transmute(jit_o3.ptr);

        let expected: [u64; 13] = [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144];
        for (n, &exp) in expected.iter().enumerate() {
            assert_eq!(f_o0(n as u64), exp, "O0 fib({n}) mismatch");
            assert_eq!(f_o3(n as u64), exp, "O3 fib({n}) mismatch");
        }
        assert_eq!(f_o3(30), 832_040);
        assert_eq!(f_o0(30), 832_040);
    }

    // 2. Direct 2-way register swap in a loop (`br loop(b, a, i+1)`) to explicitly torture-test
    //    cycle resolution in AArch64 `emit_block_arg_moves`!
    let mut fn_swap = ir::Function::export(
        "swap_loop",
        &[ir::Type::I64, ir::Type::I64, ir::Type::I64],
        &[ir::Type::I64],
    );
    let [p_a, p_b, p_n] = fn_swap.params();
    let s_loop = fn_swap.new_block("loop", &[ir::Type::I64, ir::Type::I64, ir::Type::I64]);
    let s_exit = fn_swap.new_block("exit", &[ir::Type::I64]);
    let z0 = fn_swap.i64_const(0);
    fn_swap.br(s_loop, &[p_a, p_b, z0]);

    let [la, lb, li] = fn_swap.switch_to(s_loop);
    let lcond = fn_swap.i64_cmp(ir::IntCC::Ult, li, p_n);
    let lnext_i = fn_swap.i64_add_imm(li, 1);
    // Pure cycle: la <- lb, lb <- la!
    fn_swap.br_if(lcond, s_loop, &[lb, la, lnext_i], s_exit, &[la]);

    let [final_a] = fn_swap.switch_to(s_exit);
    fn_swap.ret(&[final_a]);

    let compiled_swap = codegen_aarch64::compile_function(target, &fn_swap);
    unsafe {
        let jit = JitBuffer::new(&compiled_swap.code);
        let f: unsafe extern "C" fn(i64, i64, i64) -> i64 = core::mem::transmute(jit.ptr);
        assert_eq!(f(111, 222, 0), 111);
        assert_eq!(f(111, 222, 1), 222);
        assert_eq!(f(111, 222, 2), 111);
        assert_eq!(f(111, 222, 7), 222);
        assert_eq!(f(111, 222, 8), 111);
    }
}


#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "jit"))]

#[test]
fn test_e2e_macos_phase7_obs_parser_round_trip_and_jit() {
    // 1. Hand-written `.obs` text parsed directly, verified strictly, optimized, and JIT-run:
    let src = r#"
module @phase7_cli_jit
target aarch64-apple-darwin

export fn @sum_to(%n: i64) -> i64 {
bb0:
  %zero = i64.const 0
  %one = i64.const 1
  br bb1(%zero, %zero)

bb1(%i: i64, %acc: i64):
  %cond = i64.cmp.slt %i, %n
  br_if %cond, bb2, bb3

bb2:
  %next_acc = i64.add %acc, %i
  %next_i = i64.add %i, %one
  br bb1(%next_i, %next_acc)

bb3:
  ret %acc
}
"#;
    let mut parsed = ir::parse_module(src).expect("parse hand-written .obs");
    assert_eq!(parsed.target.arch, ir::Arch::AArch64);
    assert_eq!(parsed.target.os, ir::Os::MacOs);
    ir::verify_module_with_options(&parsed, ir::VerifyOptions::STRICT)
        .expect("strict verify parsed .obs");

    // 2. Optimize, print back to `.obs` text, re-parse, verify, and JIT-execute:
    obsidian::opt::optimize_module(&mut parsed, obsidian::opt::OptLevel::Default);
    let printed = format!("{parsed}");
    let reparsed = ir::parse_module(&printed).expect("reparse formatted .obs");
    ir::verify_module_with_options(&reparsed, ir::VerifyOptions::STRICT)
        .expect("strict verify reparsed .obs");

    let art = obsidian::compile_module_to_artifact(&reparsed);
    let jit = obsidian::jit::JitModule::from_artifact(&art).expect("JIT load reparsed .obs");
    unsafe {
        let sum_to: unsafe extern "C" fn(i64) -> i64 = jit.get_fn("sum_to").unwrap();
        assert_eq!(sum_to(10), 45);
        assert_eq!(sum_to(101), 5050);
    }
}


#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "jit"))]

#[test]
fn test_e2e_macos_phase8_callee_saved_fp_licm_and_sccp() {
    let target = ir::Target::aarch64_macos();
    let mut m = ir::Module::new("phase8_regalloc_opt", target);

    // 1. Callee that aggressively uses many volatile FP registers (clobbering V0..V7):
    let mut clobber = ir::Function::export(
        "fp_clobber",
        &[ir::Type::F64, ir::Type::F64],
        &[ir::Type::F64],
    );
    clobber.attrs.inline = ir::InlineAttr::Never;
    let [x, y] = clobber.params();
    let c1 = clobber.f64_const(1.5);
    let c2 = clobber.f64_const(2.5);
    let t1 = clobber.f64_add(x, c1);
    let t2 = clobber.f64_mul(y, c2);
    let res = clobber.f64_sub(t1, t2);
    clobber.ret(&[res]);
    let clobber_sym = m.add_function(clobber);

    // 2. Caller holding 4 f64 parameters live ACROSS two calls to `fp_clobber`!
    //    RegAlloc must promote them into callee-saved `D8..D15` instead of spilling!
    let mut caller = ir::Function::export(
        "fp_across_calls",
        &[ir::Type::F64, ir::Type::F64, ir::Type::F64, ir::Type::F64],
        &[ir::Type::F64],
    );
    let [a, b, c, d] = caller.params();
    let r1 = caller.call(clobber_sym, &[a, b], ir::Type::F64);
    let r2 = caller.call(clobber_sym, &[c, d], ir::Type::F64);
    let s1 = caller.f64_add(a, b);
    let s2 = caller.f64_add(c, d);
    let s3 = caller.f64_add(s1, s2);
    let s4 = caller.f64_add(s3, r1);
    let total = caller.f64_add(s4, r2);
    caller.ret(&[total]);

    // Verify regalloc actually allocated callee-saved D8..D15 for call-spanning f64 values!
    let ra = obsidian::regalloc::allocate_registers(target, &caller);
    assert_ne!(
        ra.dirty_callee_saved_vec_mask, 0,
        "AArch64 must allocate callee-saved D8..D15 for call-spanning f64 values"
    );
    assert_eq!(
        ra.dirty_callee_saved_vec_mask & !0x0000_FF00,
        0,
        "AArch64 dirty_callee_saved_vec_mask must only contain D8..D15"
    );
    m.add_function(caller);

    // 3. Loop with invariant chain `(a * b + c)` for LICM + live execution:
    let mut licm_fn = ir::Function::export(
        "licm_loop",
        &[ir::Type::I64, ir::Type::I64, ir::Type::I64, ir::Type::I64],
        &[ir::Type::I64],
    );
    let [n, la, lb, lc] = licm_fn.params();
    let hdr = licm_fn.new_block("hdr", &[ir::Type::I64, ir::Type::I64]);
    let body = licm_fn.new_block("body", &[]);
    let exit = licm_fn.new_block("exit", &[]);
    let z0 = licm_fn.i64_const(0);
    let o1 = licm_fn.i64_const(1);
    licm_fn.br(hdr, &[z0, z0]);
    let [i, acc] = licm_fn.switch_to(hdr);
    let cmp = licm_fn.i64_cmp(ir::IntCC::Slt, i, n);
    licm_fn.br_if(cmp, body, &[], exit, &[]);
    let [] = licm_fn.switch_to(body);
    let inv1 = licm_fn.i64_mul(la, lb);
    let inv2 = licm_fn.i64_add(inv1, lc);
    let step = licm_fn.i64_add(inv2, i);
    let acc2 = licm_fn.i64_add(acc, step);
    let i2 = licm_fn.i64_add(i, o1);
    licm_fn.br(hdr, &[i2, acc2]);
    let [] = licm_fn.switch_to(exit);
    licm_fn.ret(&[acc]);
    m.add_function(licm_fn);

    let stats = obsidian::opt::optimize_module(&mut m, obsidian::opt::OptLevel::Default);
    assert!(stats.insts_licm_hoisted >= 2);
    ir::verify_module_with_options(&m, ir::VerifyOptions::STRICT).expect("strict verify post-opt");

    let art = obsidian::compile_module_to_artifact(&m);
    let jit = obsidian::jit::JitModule::from_artifact(&art).expect("JIT load phase8");
    unsafe {
        let f_fp: unsafe extern "C" fn(f64, f64, f64, f64) -> f64 =
            jit.get_fn("fp_across_calls").unwrap();
        // a=10, b=2, c=6, d=4:
        // r1 = (10 + 1.5) - (2 * 2.5) = 11.5 - 5.0 = 6.5
        // r2 = (6 + 1.5) - (4 * 2.5) = 7.5 - 10.0 = -2.5
        // total = (10 + 2 + 6 + 4) + 6.5 + (-2.5) = 22.0 + 4.0 = 26.0
        let got = f_fp(10.0, 2.0, 6.0, 4.0);
        assert!((got - 26.0).abs() < 1e-12, "expected 26.0, got {got}");

        let f_licm: unsafe extern "C" fn(i64, i64, i64, i64) -> i64 =
            jit.get_fn("licm_loop").unwrap();
        // n=5, a=3, b=4, c=2 => inv = 14; sum_{i=0..5} (14 + i) = 5*14 + 10 = 80
        assert_eq!(f_licm(5, 3, 4, 2), 80);
    }
}


#[cfg(all(feature = "jit", target_os = "macos", target_arch = "aarch64"))]

#[test]
fn test_e2e_macos_phase11_jump_tables_regalloc_tco_and_memopt() {
    use obsidian::ir::{self, Function, IntCC, Module, Opcode, Target, Type};
    use obsidian::jit::JitModule;
    use obsidian::opt::{self, OptLevel};

    let mut m = Module::new("phase11_opt_codegen", Target::aarch64_macos());

    // 1. Dense 10-case BrTable switch (keys 10..=19 with a gap at 15 -> default)
    //    Should lower to an inline O(1) PC-relative jump table (`adr` + `ldrsw` + `add` + `br`)!
    {
        let mut f = Function::export("dense_switch", &[Type::I64, Type::I64], &[Type::I64]);
        let [k, base] = f.params();
        let default_bb = f.new_block("def", &[]);
        let mut case_bbs = Vec::new();
        for idx in 0..10usize {
            case_bbs.push(f.new_block(&format!("c{idx}"), &[]));
        }
        let mut cases = Vec::new();
        for idx in 0..10u64 {
            if idx == 5 {
                continue; // leave key 15 as a gap -> default
            }
            cases.push((10 + idx, case_bbs[idx as usize]));
        }
        f.switch_int(k, default_bb, &cases);

        let [] = f.switch_to(default_bb);
        let d_out = f.i64_add_imm(base, -1);
        f.ret(&[d_out]);

        for idx in 0..10usize {
            let [] = f.switch_to(case_bbs[idx]);
            let mul = f.i64_const((idx as i64 + 1) * 11);
            let r = f.i64_add(base, mul);
            f.ret(&[r]);
        }
        m.add_function(f);
    }

    // 2. Normal recursive `call` + `ret` -> automatic TCO (`tco.rs`) at -O2!
    //    Executes 200,000 deep calls without stack overflow.
    {
        let sym_self = m.declare_function(
            "tco_sum",
            ir::Linkage::Export,
            ir::CallConv::C,
            &[Type::I64, Type::I64],
            &[Type::I64],
        );
        let mut f = Function::export("tco_sum", &[Type::I64, Type::I64], &[Type::I64]);
        let [n, acc] = f.params();
        let done_bb = f.new_block("done", &[]);
        let rec_bb = f.new_block("rec", &[]);
        let z = f.i64_const(0);
        let is_zero = f.i64_cmp(IntCC::Eq, n, z);
        f.br_if(is_zero, done_bb, &[], rec_bb, &[]);

        let [] = f.switch_to(done_bb);
        f.ret(&[acc]);

        let [] = f.switch_to(rec_bb);
        let n1 = f.i64_add_imm(n, -1);
        let acc1 = f.i64_add(acc, n);
        let r = f.call(sym_self, &[n1, acc1], Type::I64);
        f.ret(&[r]);
        m.define_function_body(sym_self, f);
    }

    // 3. Intra-block `memopt.rs`: DSE + Store-to-Load Forwarding + RLE
    {
        let mut f = Function::export("memopt_rw", &[Type::Ptr, Type::I64, Type::I64], &[Type::I64]);
        let [p, x, y] = f.params();
        f.i64_store(p, x, 0); // dead store
        f.i64_store(p, y, 0); // live store
        let a = f.i64_load(p, 0); // forwarded -> y
        let p8 = f.ptr_add_imm(p, 8);
        let b = f.i64_load(p8, 0);
        let c = f.i64_load(p, 8); // redundant load -> b
        let s1 = f.i64_add(a, b);
        let s2 = f.i64_add(s1, c);
        f.ret(&[s2]);
        m.add_function(f);
    }

    // 4. High register pressure (26 simultaneously live values across a loop) to exercise
    //    Poletto-Sarkar furthest-use spill eviction & loop BlockParam coalescing.
    {
        let mut f = Function::export("pressure_and_coalesce", &[Type::I64, Type::I64], &[Type::I64]);
        let [n, seed] = f.params();
        let mut live = Vec::new();
        for i in 0..26i64 {
            let k = f.i64_const(i.wrapping_mul(37).wrapping_add(3));
            let v = f.i64_xor(seed, k);
            live.push(v);
        }
        let hdr = f.new_block("hdr", &[Type::I64, Type::I64, Type::I64]);
        let body = f.new_block("body", &[]);
        let exit = f.new_block("exit", &[]);
        let z = f.i64_const(0);
        f.br(hdr, &[z, seed, live[0]]);

        let [i, a, b] = f.switch_to(hdr);
        let cond = f.i64_cmp(IntCC::Slt, i, n);
        f.br_if(cond, body, &[], exit, &[]);

        let [] = f.switch_to(body);
        let a1 = f.i64_add(a, b);
        let b1 = f.i64_xor(b, i);
        let i1 = f.i64_add_imm(i, 1);
        f.br(hdr, &[i1, a1, b1]);

        let [] = f.switch_to(exit);
        let mut total = f.i64_add(a, b);
        for v in live {
            total = f.i64_add(total, v);
        }
        f.ret(&[total]);
        m.add_function(f);
    }

    ir::verify_module_with_options(&m, ir::VerifyOptions::STRICT)
        .expect("Phase 11 IR must verify strictly before opt");

    let stats = opt::optimize_module(&mut m, OptLevel::Default);
    assert!(
        stats.tail_calls_optimized >= 1,
        "expected TCO to optimize `tco_sum`, got stats: {stats:?}"
    );
    assert!(
        stats.mem_ops_eliminated >= 3,
        "expected memopt to eliminate >= 3 ops in `memopt_rw`, got stats: {stats:?}"
    );
    // Verify `tco_sum` now contains `TailCall` and zero `Call`:
    let tco_fn = m.functions.iter().find(|f| f.name == "tco_sum").unwrap();
    let has_tail = tco_fn
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .any(|v| tco_fn.insts[v.index()].op == Opcode::TailCall);
    assert!(has_tail, "tco_sum must contain Opcode::TailCall after -O2");

    ir::verify_module_with_options(&m, ir::VerifyOptions::STRICT)
        .expect("Phase 11 IR must verify strictly after opt");

    let art = obsidian::compile_module_to_artifact(&m);

    // Check emitted AArch64 machine code for `dense_switch` contains `ldrsw x16, [x17, x16, lsl #2]`
    // (`0xB8B0_7A30`) and `br x17` (`0xD61F_0220`) — proving the O(1) jump table fired!
    let mut found_ldrsw = false;
    let mut found_br_x17 = false;
    for chunk in art.text.chunks_exact(4) {
        let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if word == 0xB8B0_7A30 {
            found_ldrsw = true;
        }
        if word == 0xD61F_0220 {
            found_br_x17 = true;
        }
    }
    assert!(found_ldrsw && found_br_x17, "dense_switch must emit AArch64 O(1) jump table (ldrsw + br x17)");

    // Execute all four functions live on Apple Silicon via obsidian-jit!
    let jit = JitModule::from_artifact(&art).expect("JIT load Phase 11");
    unsafe {
        let f_sw: unsafe extern "C" fn(i64, i64) -> i64 = jit.get_fn("dense_switch").unwrap();
        for k in 8..=22i64 {
            let expected = if (10..=19).contains(&k) && k != 15 {
                1000 + (k - 10 + 1) * 11
            } else {
                999
            };
            assert_eq!(f_sw(k, 1000), expected, "dense_switch({k}, 1000)");
        }

        let f_tco: unsafe extern "C" fn(i64, i64) -> i64 = jit.get_fn("tco_sum").unwrap();
        // 200,000 deep recursion: would stack-overflow without TCO!
        assert_eq!(f_tco(200_000, 0), 200_000i64 * 200_001 / 2);

        let f_mem: unsafe extern "C" fn(*mut i64, i64, i64) -> i64 =
            jit.get_fn("memopt_rw").unwrap();
        let mut buf = [0i64, 33i64];
        let res = f_mem(buf.as_mut_ptr(), 999, 42);
        assert_eq!(buf[0], 42, "live store must write y=42 to buf[0]");
        assert_eq!(res, 42 + 33 + 33);

        let f_press: unsafe extern "C" fn(i64, i64) -> i64 =
            jit.get_fn("pressure_and_coalesce").unwrap();
        for (n, seed) in [(0, 17), (10, 0x1234_5678), (50, -999)] {
            let live: Vec<i64> = (0..26i64)
                .map(|i| seed ^ i.wrapping_mul(37).wrapping_add(3))
                .collect();
            let mut a = seed;
            let mut b = live[0];
            for i in 0..n {
                a = a.wrapping_add(b);
                b ^= i;
            }
            let mut expected = a.wrapping_add(b);
            for v in live {
                expected = expected.wrapping_add(v);
            }
            assert_eq!(f_press(n, seed), expected, "pressure_and_coalesce({n}, {seed})");
        }
    }

    // Also compile the optimized Phase 11 module to x86-64 Linux ELF and Win64 COFF!
    let mut m_x86 = m.clone();
    m_x86.target = Target::x86_64_linux();
    assert!(!obsidian::compile_module_to_object(&m_x86).is_empty());
    m_x86.target = Target::x86_64_windows();
    assert!(!obsidian::compile_module_to_object(&m_x86).is_empty());
}
