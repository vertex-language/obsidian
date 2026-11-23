#[allow(unused_imports)]
use super::*;

#[test]
fn test_e2e_macos_phase12_differential_opt_fuzz_jit() {
    use obsidian::ir::{self, Function, IntCC, Module, Target, Type, Value};
    use obsidian::jit::JitModule;
    use obsidian::opt::{self, OptLevel};

    // Deterministic SplitMix64 PRNG so failures are 100% reproducible.
    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn range(&mut self, n: usize) -> usize {
            (self.next_u64() as usize) % n
        }
        fn pick<'a, T>(&mut self, slice: &'a [T]) -> &'a T {
            &slice[self.range(slice.len())]
        }
    }

    const ALL_CC: [IntCC; 10] = [
        IntCC::Eq,
        IntCC::Ne,
        IntCC::Slt,
        IntCC::Sle,
        IntCC::Sgt,
        IntCC::Sge,
        IntCC::Ult,
        IntCC::Ule,
        IntCC::Ugt,
        IntCC::Uge,
    ];

    fn emit_random_alu(f: &mut Function, pool: &mut Vec<Value>, rng: &mut Rng, count: usize) {
        for _ in 0..count {
            let lhs = *rng.pick(pool);
            let rhs = *rng.pick(pool);
            let v = match rng.range(14) {
                0 => f.i64_add(lhs, rhs),
                1 => f.i64_sub(lhs, rhs),
                2 => f.i64_mul(lhs, rhs),
                3 => f.i64_and(lhs, rhs),
                4 => f.i64_or(lhs, rhs),
                5 => f.i64_xor(lhs, rhs),
                6 => {
                    let imm = ((rng.next_u64() as i64) % 257) as i32;
                    f.i64_add_imm(lhs, imm)
                }
                7 => f.neg(Type::I64, lhs),
                8 => f.not(Type::I64, lhs),
                9 => {
                    let mask = f.i64_const(63);
                    let sh = f.i64_and(rhs, mask);
                    match rng.range(3) {
                        0 => f.shl(Type::I64, lhs, sh),
                        1 => f.shr_u(Type::I64, lhs, sh),
                        _ => f.shr_s(Type::I64, lhs, sh),
                    }
                }
                10 => {
                    let cc = *rng.pick(&ALL_CC);
                    let cmp = f.i64_cmp(cc, lhs, rhs);
                    let t_val = *rng.pick(pool);
                    let f_val = *rng.pick(pool);
                    f.select(Type::I64, cmp, t_val, f_val)
                }
                11 => {
                    // Subword trunc + zero/sign extend round-trip
                    let sub_ty = match rng.range(3) {
                        0 => Type::I8,
                        1 => Type::I16,
                        _ => Type::I32,
                    };
                    let tr = f.trunc(sub_ty, lhs);
                    if rng.range(2) == 0 {
                        f.ext_u(Type::I64, tr)
                    } else {
                        f.ext_s(Type::I64, tr)
                    }
                }
                12 => {
                    // Safe non-zero divisor (or constant) for div/rem strength reduction & folding
                    let d = f.i64_const(match rng.range(4) {
                        0 => 2,
                        1 => 8,
                        2 => 16,
                        _ => 7,
                    });
                    if rng.range(2) == 0 {
                        f.div_u(Type::I64, lhs, d)
                    } else {
                        f.rem_u(Type::I64, lhs, d)
                    }
                }
                _ => {
                    let c = f.i64_const((rng.next_u64() as i64) >> 40);
                    f.i64_add(lhs, c)
                }
            };
            pool.push(v);
        }
    }

    let test_inputs: [(i64, i64); 8] = [
        (0, 0),
        (1, 2),
        (-1, 1),
        (42, -17),
        (0x1234_5678, 0x00FF_00AA),
        (-999999, 123456),
        (7, 7),
        (i64::MIN / 4, i64::MAX / 4),
    ];

    let mut rng = Rng(0x0B51_D1A0_2026_1234);

    for seed_idx in 0..60usize {
        let mut m = Module::new(&format!("fuzz_{seed_idx}"), Target::aarch64_macos());

        // Small local helper function to exercise inlining & calls
        let mut helper = Function::local("helper", &[Type::I64, Type::I64], &[Type::I64]);
        let [ha, hb] = helper.params();
        let mut hpool = vec![ha, hb];
        emit_random_alu(&mut helper, &mut hpool, &mut rng, 5);
        let h_ret = *hpool.last().unwrap();
        helper.ret(&[h_ret]);
        let helper_sym = m.add_function(helper);

        // Main entry function `fuzz_fn(a: i64, b: i64) -> i64`
        let mut f = Function::export("fuzz_fn", &[Type::I64, Type::I64], &[Type::I64]);
        let [a, b] = f.params();
        let mut pool = vec![a, b];

        // Stack slots: one scalar slot (mem2reg), one 16-byte struct slot (SROA + memopt)
        let s_scalar = f.stack_slot(8, 8);
        let s_pair = f.stack_slot(16, 8);
        let p_hi = f.ptr_add_imm(s_pair, 8);

        f.i64_store(s_scalar, a, 0);
        // Intentional dead store + overwrite + forwarded load for memopt/SROA
        f.i64_store(s_pair, a, 0);
        f.i64_store(s_pair, b, 0);
        f.i64_store(p_hi, a, 0);
        let loaded_lo = f.i64_load(s_pair, 0);
        let loaded_hi = f.i64_load(s_pair, 8);
        pool.push(loaded_lo);
        pool.push(loaded_hi);

        emit_random_alu(&mut f, &mut pool, &mut rng, 8);

        // Diamond branch merging through BlockParams (exercises SCCP, CSE, CFG opt)
        let then_bb = f.new_block("then", &[]);
        let else_bb = f.new_block("else", &[]);
        let merge_bb = f.new_block("merge", &[Type::I64, Type::I64]);

        let c_lhs = *rng.pick(&pool);
        let c_rhs = *rng.pick(&pool);
        let cond = f.i64_cmp(*rng.pick(&ALL_CC), c_lhs, c_rhs);
        f.br_if(cond, then_bb, &[], else_bb, &[]);

        let [] = f.switch_to(then_bb);
        let mut tpool = pool.clone();
        emit_random_alu(&mut f, &mut tpool, &mut rng, 4);
        let tv1 = *tpool.last().unwrap();
        let tv2 = f.call(helper_sym, &[tv1, b], Type::I64);
        f.i64_store(s_scalar, tv2, 0);
        f.br(merge_bb, &[tv1, tv2]);

        let [] = f.switch_to(else_bb);
        let mut epool = pool.clone();
        emit_random_alu(&mut f, &mut epool, &mut rng, 4);
        let ev1 = *epool.last().unwrap();
        let ev2 = *rng.pick(&epool);
        f.i64_store(p_hi, ev1, 0);
        f.br(merge_bb, &[ev1, ev2]);

        let [m1, m2] = f.switch_to(merge_bb);
        pool.push(m1);
        pool.push(m2);
        let s_val = f.i64_load(s_scalar, 0);
        let hi_val = f.i64_load(p_hi, 0);
        pool.push(s_val);
        pool.push(hi_val);

        // Counted loop (0..bound, bound in 2..=8) with loop-invariant work (LICM + coalescing)
        let hdr_bb = f.new_block("hdr", &[Type::I64, Type::I64]);
        let body_bb = f.new_block("body", &[]);
        let after_loop_bb = f.new_block("after_loop", &[]);

        let zero = f.i64_const(0);
        let bound = f.i64_const(2 + (rng.range(7) as i64));
        f.br(hdr_bb, &[zero, m1]);

        let [idx, acc] = f.switch_to(hdr_bb);
        let lcond = f.i64_cmp(IntCC::Slt, idx, bound);
        f.br_if(lcond, body_bb, &[], after_loop_bb, &[]);

        let [] = f.switch_to(body_bb);
        // Loop-invariant computation + loop-variant accumulation
        let inv1 = f.i64_mul(a, b);
        let inv2 = f.i64_xor(inv1, m2);
        let step = f.i64_add(inv2, idx);
        let acc_next = match rng.range(3) {
            0 => f.i64_add(acc, step),
            1 => f.i64_xor(acc, step),
            _ => f.i64_sub(acc, step),
        };
        let idx_next = f.i64_add_imm(idx, 1);
        f.br(hdr_bb, &[idx_next, acc_next]);

        let [] = f.switch_to(after_loop_bb);
        pool.push(acc);

        // Every 3rd seed also appends a dense 6-case BrTable switch to fuzz jump tables!
        if seed_idx % 3 == 0 {
            let sw_def = f.new_block("sw_def", &[]);
            let sw_merge = f.new_block("sw_merge", &[Type::I64]);
            let mut cases = Vec::new();
            let mut case_bbs = Vec::new();
            for k in 0..6u64 {
                let bb = f.new_block(&format!("sw_{k}"), &[]);
                case_bbs.push(bb);
                cases.push((k, bb));
            }
            let mask7 = f.i64_const(7);
            let discr = f.i64_and(acc, mask7);
            f.switch_int(discr, sw_def, &cases);

            let [] = f.switch_to(sw_def);
            let d_v = f.i64_add_imm(acc, 13);
            f.br(sw_merge, &[d_v]);

            for (k, bb) in case_bbs.into_iter().enumerate() {
                let [] = f.switch_to(bb);
                let c_v = f.i64_add_imm(acc, (k as i32) * 19 + 1);
                f.br(sw_merge, &[c_v]);
            }

            let [sw_res] = f.switch_to(sw_merge);
            let final_call = f.call(helper_sym, &[sw_res, s_val], Type::I64);
            f.ret(&[final_call]);
        } else {
            emit_random_alu(&mut f, &mut pool, &mut rng, 4);
            let last = *pool.last().unwrap();
            let final_v = f.call(helper_sym, &[last, hi_val], Type::I64);
            f.ret(&[final_v]);
        }

        m.add_function(f);

        // Verify strictly before optimization!
        ir::verify_module_with_options(&m, ir::VerifyOptions::STRICT)
            .unwrap_or_else(|e| panic!("seed {seed_idx} invalid pre-opt IR: {e:?}"));

        // Compile & JIT at -O0, -O2, and -O3
        let mut m_o2 = m.clone();
        opt::optimize_module(&mut m_o2, OptLevel::Default);
        ir::verify_module_with_options(&m_o2, ir::VerifyOptions::STRICT)
            .unwrap_or_else(|e| panic!("seed {seed_idx} invalid post-O2 IR: {e:?}"));

        let mut m_o3 = m.clone();
        opt::optimize_module(&mut m_o3, OptLevel::Aggressive);
        ir::verify_module_with_options(&m_o3, ir::VerifyOptions::STRICT)
            .unwrap_or_else(|e| panic!("seed {seed_idx} invalid post-O3 IR: {e:?}"));

        let art_o0 = obsidian::compile_module_to_artifact(&m);
        let art_o2 = obsidian::compile_module_to_artifact(&m_o2);
        let art_o3 = obsidian::compile_module_to_artifact(&m_o3);

        let jit_o0 = JitModule::from_artifact(&art_o0).expect("JIT O0");
        let jit_o2 = JitModule::from_artifact(&art_o2).expect("JIT O2");
        let jit_o3 = JitModule::from_artifact(&art_o3).expect("JIT O3");

        unsafe {
            let f0: unsafe extern "C" fn(i64, i64) -> i64 = jit_o0.get_fn("fuzz_fn").unwrap();
            let f2: unsafe extern "C" fn(i64, i64) -> i64 = jit_o2.get_fn("fuzz_fn").unwrap();
            let f3: unsafe extern "C" fn(i64, i64) -> i64 = jit_o3.get_fn("fuzz_fn").unwrap();

            for &(in_a, in_b) in &test_inputs {
                let r0 = f0(in_a, in_b);
                let r2 = f2(in_a, in_b);
                let r3 = f3(in_a, in_b);
                assert_eq!(
                    r0, r2,
                    "DIFFERENTIAL MISMATCH (-O0 vs -O2) on seed {seed_idx} inputs=({in_a}, {in_b}):\nO0={r0:#x} O2={r2:#x}\nPre-opt:\n{m}\nPost-O2:\n{m_o2}"
                );
                assert_eq!(
                    r0, r3,
                    "DIFFERENTIAL MISMATCH (-O0 vs -O3) on seed {seed_idx} inputs=({in_a}, {in_b}):\nO0={r0:#x} O3={r3:#x}\nPre-opt:\n{m}\nPost-O3:\n{m_o3}"
                );
            }
        }

        // Periodically verify x86-64 ELF and Win64 COFF compilation on the optimized fuzzed modules too!
        if seed_idx % 10 == 0 {
            let mut mx = m_o3.clone();
            mx.target = Target::x86_64_linux();
            assert!(!obsidian::compile_module_to_object(&mx).is_empty());
            mx.target = Target::x86_64_windows();
            assert!(!obsidian::compile_module_to_object(&mx).is_empty());
        }
    }
}
