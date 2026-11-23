#[allow(unused_imports)]
use super::*;

#[test]
fn test_jit_unwind_indirect_pair_and_128bit_atomics() {
    use obsidian::ir::{AArch64Features, AtomicRmwOp, Function, MemOrder, Module, Target, Type};
    use obsidian::jit::JitModule;

    for use_lse in [false, true] {
        let mut target = Target::aarch64_macos();
        if use_lse {
            target = target.with_features(AArch64Features::LSE);
        }
        let mut m = Module::new("jit_unwind_atomic128", target);

        // 1. Pair-returning callees for direct `call_unwind_pair` & indirect `call_indirect_unwind_pair`:
        let mut mix_if = Function::export(
            "mix_if_unwind",
            &[Type::I64, Type::F64],
            &[Type::I64, Type::F64],
        );
        let [a, b] = mix_if.params();
        let a2 = mix_if.i64_add_imm(a, 11);
        let b2 = mix_if.f64_add(b, b);
        mix_if.ret(&[a2, b2]);
        let sym_mix_if = m.add_function(mix_if);

        let mut mix_fi = Function::export(
            "mix_fi_unwind",
            &[Type::F64, Type::I64],
            &[Type::F64, Type::I64],
        );
        let [fa, ib] = mix_fi.params();
        let half = mix_fi.f64_const(0.5);
        let fa2 = mix_fi.f64_add(fa, half);
        let ib2 = mix_fi.i64_add_imm(ib, 29);
        mix_fi.ret(&[fa2, ib2]);
        let sym_mix_fi = m.add_function(mix_fi);

        let mut caller = Function::export(
            "run_unwind_pairs",
            &[Type::I64, Type::F64, Type::Ptr],
            &[Type::I64],
        );
        let [x, y, out_f_ptr] = caller.params();
        let bb_cont1 = caller.new_block("cont1", &[]);
        let bb_cont2 = caller.new_block("cont2", &[]);
        let bb_lp = caller.new_block("lpad", &[]);
        let (i1, f1) = caller.call_unwind_pair(
            sym_mix_if,
            &[x, y],
            Type::I64,
            Type::F64,
            bb_cont1,
            &[],
            bb_lp,
            &[],
        );
        caller.switch_to_block(bb_cont1);
        let fp_fi = caller.ptr_sym(sym_mix_fi, 0);
        let (f2, i2) = caller.call_indirect_unwind_pair(
            fp_fi,
            &[f1, i1],
            Type::F64,
            Type::I64,
            bb_cont2,
            &[],
            bb_lp,
            &[],
        );
        caller.switch_to_block(bb_cont2);
        caller.f64_store(out_f_ptr, f2, 0);
        caller.ret(&[i2]);
        caller.switch_to_block(bb_lp);
        let neg1 = caller.i64_const(-1);
        caller.ret(&[neg1]);
        m.add_function(caller);

        // 2. 128-bit atomic load / store / CAS (fail + succeed) / RMW (`Add`, `Sub`, `Xor`, `MaxS`, `MinU`, `Xchg`):
        let mut a_store = Function::export("a128_store", &[Type::Ptr, Type::I128], &[]);
        let [p, v] = a_store.params();
        a_store.i128_atomic_store(MemOrder::SeqCst, p, v);
        a_store.ret(&[]);
        m.add_function(a_store);

        let mut a_load = Function::export("a128_load", &[Type::Ptr], &[Type::I128]);
        let [p] = a_load.params();
        let ld = a_load.i128_atomic_load(MemOrder::Acquire, p);
        a_load.ret(&[ld]);
        m.add_function(a_load);

        let mut a_cas = Function::export(
            "a128_cas",
            &[Type::Ptr, Type::I128, Type::I128, Type::Ptr],
            &[Type::I128],
        );
        let [p, exp, des, ok_out] = a_cas.params();
        let (old, ok) = a_cas.i128_atomic_cas(MemOrder::SeqCst, p, exp, des);
        let ok64 = a_cas.ext_u(Type::I64, ok);
        a_cas.i64_store(ok_out, ok64, 0);
        a_cas.ret(&[old]);
        m.add_function(a_cas);

        let mut a_rmw = Function::export(
            "a128_rmw_ops",
            &[Type::Ptr, Type::I128, Type::I128, Type::I128, Type::I128],
            &[Type::I128],
        );
        let [p, d_add, d_sub, d_xor, d_max] = a_rmw.params();
        let o1 = a_rmw.i128_atomic_rmw(AtomicRmwOp::Add, MemOrder::SeqCst, p, d_add);
        let o2 = a_rmw.i128_atomic_rmw(AtomicRmwOp::Sub, MemOrder::SeqCst, p, d_sub);
        let o3 = a_rmw.i128_atomic_rmw(AtomicRmwOp::Xor, MemOrder::SeqCst, p, d_xor);
        let o4 = a_rmw.i128_atomic_rmw(AtomicRmwOp::MaxU, MemOrder::SeqCst, p, d_max);
        let s12 = a_rmw.i128_add(o1, o2);
        let s34 = a_rmw.i128_add(o3, o4);
        let total = a_rmw.i128_add(s12, s34);
        a_rmw.ret(&[total]);
        m.add_function(a_rmw);

        obsidian::ir::verify_module_with_options(&m, obsidian::ir::VerifyOptions::STRICT)
            .expect("strict verify unwind + atomic128");
        let art = obsidian::compile_module_to_artifact(&m);
        let unwind_rec = art
            .unwind_records
            .iter()
            .find(|u| art.symbols[u.func_sym.index()].name == "run_unwind_pairs")
            .unwrap();
        assert_eq!(unwind_rec.call_sites.len(), 2);

        let jit = JitModule::from_artifact(&art).expect("JIT load unwind + atomic128");
        unsafe {
            let f_unwind: unsafe extern "C" fn(i64, f64, *mut f64) -> i64 =
                jit.get_fn("run_unwind_pairs").unwrap();
            let mut out_f = 0.0f64;
            // x = 100 -> i1 = 111 -> i2 = 140; y = 3.25 -> f1 = 6.5 -> f2 = 7.0
            assert_eq!(f_unwind(100, 3.25, &mut out_f), 140);
            assert_eq!(out_f, 7.0);

            let f_store: unsafe extern "C" fn(*mut u128, u128) = jit.get_fn("a128_store").unwrap();
            let f_load: unsafe extern "C" fn(*const u128) -> u128 = jit.get_fn("a128_load").unwrap();
            let f_cas: unsafe extern "C" fn(*mut u128, u128, u128, *mut i64) -> u128 =
                jit.get_fn("a128_cas").unwrap();
            let f_rmw: unsafe extern "C" fn(*mut u128, u128, u128, u128, u128) -> u128 =
                jit.get_fn("a128_rmw_ops").unwrap();

            #[repr(align(16))]
            struct Aligned128(u128);
            let mut cell = Aligned128(0);
            let init: u128 = 0x1122_3344_5566_7788_99AA_BBCC_DDEE_FF01;
            f_store(&mut cell.0, init);
            assert_eq!(f_load(&cell.0), init, "use_lse={use_lse} atomic128 load/store");

            // Failing CAS (wrong expected):
            let mut ok_flag = -1i64;
            let wrong_exp = init ^ 1;
            let next_val: u128 = 0x0000_0000_0000_0002_FFFF_FFFF_FFFF_FFFF;
            let old_fail = f_cas(&mut cell.0, wrong_exp, next_val, &mut ok_flag);
            assert_eq!(old_fail, init, "use_lse={use_lse} CAS fail returns current value");
            assert_eq!(ok_flag, 0, "use_lse={use_lse} CAS fail sets ok=0");
            assert_eq!(cell.0, init);

            // Succeeding CAS (matching expected):
            let old_ok = f_cas(&mut cell.0, init, next_val, &mut ok_flag);
            assert_eq!(old_ok, init, "use_lse={use_lse} CAS success returns old value");
            assert_eq!(ok_flag, 1, "use_lse={use_lse} CAS success sets ok=1");
            assert_eq!(cell.0, next_val);

            // 128-bit RMW carry/borrow across the 64-bit word boundary:
            // Start: next_val = (hi=2, lo=0xFFFF_FFFF_FFFF_FFFF)
            // +1 -> (hi=3, lo=0)                   (o1 = next_val)
            // -2 -> (hi=2, lo=0xFFFF_FFFF_FFFF_FFFE) (o2 = next_val + 1)
            // ^0xFF -> (hi=2, lo=0xFFFF_FFFF_FFFF_FF01) (o3 = next_val - 1)
            // max_u(hi=5, lo=0x42) -> (hi=5, lo=0x42)   (o4 = (next_val - 1) ^ 0xFF)
            let d_add = 1u128;
            let d_sub = 2u128;
            let d_xor = 0xFFu128;
            let d_max = (5u128 << 64) | 0x42;
            let o1 = next_val;
            let o2 = o1.wrapping_add(d_add);
            let o3 = o2.wrapping_sub(d_sub);
            let o4 = o3 ^ d_xor;
            let expected_sum = o1.wrapping_add(o2).wrapping_add(o3).wrapping_add(o4);
            let got_sum = f_rmw(&mut cell.0, d_add, d_sub, d_xor, d_max);
            assert_eq!(got_sum, expected_sum, "use_lse={use_lse} atomic128 RMW returned old values");
            assert_eq!(cell.0, d_max, "use_lse={use_lse} atomic128 RMW final memory value");
        }
    }
}
