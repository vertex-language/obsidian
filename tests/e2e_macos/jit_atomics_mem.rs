#[allow(unused_imports)]
use super::*;

#[test]
fn test_e2e_macos_atomics_fences_memfill_memmove_and_bitops() {
    let target = ir::Target::aarch64_macos();

    // 1. Live `MAP_JIT` test of Atomics (`AtomicLoad`, `AtomicStore`, `AtomicRmw`, `AtomicCas`, `MemFence`, `SpinHint`):
    let mut fn_atom = ir::Function::export(
        "test_atomics",
        &[ir::Type::Ptr],
        &[ir::Type::I64],
    );
    let [ptr] = fn_atom.params();
    let c10 = fn_atom.i64_const(10);
    fn_atom.atomic_store(ir::Type::I64, ir::MemOrder::Release, ptr, c10);
    fn_atom.mem_fence(ir::MemOrder::SeqCst);
    fn_atom.spin_hint();
    let v0 = fn_atom.atomic_load(ir::Type::I64, ir::MemOrder::Acquire, ptr); // 10

    let c5 = fn_atom.i64_const(5);
    let old_add = fn_atom.atomic_rmw(ir::Type::I64, ir::AtomicRmwOp::Add, ir::MemOrder::AcqRel, ptr, c5); // old=10, *ptr=15
    let c3 = fn_atom.i64_const(3);
    let old_sub = fn_atom.atomic_rmw(ir::Type::I64, ir::AtomicRmwOp::Sub, ir::MemOrder::AcqRel, ptr, c3); // old=15, *ptr=12
    let c0x30 = fn_atom.i64_const(0x30);
    let old_or = fn_atom.atomic_rmw(ir::Type::I64, ir::AtomicRmwOp::Or, ir::MemOrder::AcqRel, ptr, c0x30); // old=12, *ptr=60 (0x3C)
    let c0x0f = fn_atom.i64_const(0x0F);
    let _old_xor = fn_atom.atomic_rmw(ir::Type::I64, ir::AtomicRmwOp::Xor, ir::MemOrder::AcqRel, ptr, c0x0f); // *ptr=0x33=51
    let c100 = fn_atom.i64_const(100);
    let _old_max = fn_atom.atomic_rmw(ir::Type::I64, ir::AtomicRmwOp::MaxS, ir::MemOrder::AcqRel, ptr, c100); // *ptr=100

    // Failing CAS: expected=99 != 100 -> ok=0, old=100
    let c99 = fn_atom.i64_const(99);
    let c777 = fn_atom.i64_const(777);
    let (cas_fail_old, cas_fail_ok) =
        fn_atom.atomic_cas(ir::Type::I64, ir::MemOrder::SeqCst, ptr, c99, c777);
    // Succeeding CAS: expected=100 == 100 -> ok=1, old=100, *ptr=200
    let c200 = fn_atom.i64_const(200);
    let (cas_ok_old, cas_ok_flag) =
        fn_atom.atomic_cas(ir::Type::I64, ir::MemOrder::SeqCst, ptr, c100, c200);

    let final_v = fn_atom.atomic_load(ir::Type::I64, ir::MemOrder::SeqCst, ptr); // 200
    let ok0 = fn_atom.ext_u(ir::Type::I64, cas_fail_ok); // 0
    let ok1 = fn_atom.ext_u(ir::Type::I64, cas_ok_flag); // 1

    let mut sum = fn_atom.i64_add(v0, old_add); // 20
    sum = fn_atom.i64_add(sum, old_sub); // 35
    sum = fn_atom.i64_add(sum, old_or); // 47
    sum = fn_atom.i64_add(sum, cas_fail_old); // 147
    sum = fn_atom.i64_add(sum, cas_ok_old); // 247
    sum = fn_atom.i64_add(sum, final_v); // 447
    sum = fn_atom.i64_add(sum, ok0); // 447
    sum = fn_atom.i64_add(sum, ok1); // 448
    fn_atom.ret(&[sum]);

    let compiled_atom = codegen_aarch64::compile_function(target, &fn_atom);
    unsafe {
        let jit = JitBuffer::new(&compiled_atom.code);
        let f: unsafe extern "C" fn(*mut i64) -> i64 = core::mem::transmute(jit.ptr);
        let mut cell: i64 = 0;
        assert_eq!(f(&mut cell as *mut i64), 448);
        assert_eq!(cell, 200);
    }

    // 2. Live `MAP_JIT` test of `MemFill` and overlapping `mem_move` (dst > src):
    let mut fn_mem = ir::Function::export("test_memfill_memmove", &[ir::Type::Ptr], &[ir::Type::I64]);
    let [buf] = fn_mem.params();
    let fill_b = fn_mem.i8_const(0x41); // 'A'
    let c8 = fn_mem.i64_const(8);
    fn_mem.mem_fill(buf, fill_b, c8);
    // Write [1, 2, 3, 4] at buf[0..4], then overlap-copy buf[0..4] -> buf[2..6] (dst > src!):
    for i in 0..4i32 {
        let v = fn_mem.i8_const((i + 1) as i8);
        fn_mem.i8_store(buf, v, i as i16);
    }
    let dst_overlap = fn_mem.ptr_add_imm(buf, 2);
    let c4 = fn_mem.i64_const(4);
    fn_mem.mem_move(dst_overlap, buf, c4);
    // Expected buffer: [1, 2, 1, 2, 3, 4, 0x41, 0x41]
    let b2 = fn_mem.load_ext(ir::Type::I64, ir::LoadExtKind::U8, buf, 2);
    let b3 = fn_mem.load_ext(ir::Type::I64, ir::LoadExtKind::U8, buf, 3);
    let b4 = fn_mem.load_ext(ir::Type::I64, ir::LoadExtKind::U8, buf, 4);
    let b5 = fn_mem.load_ext(ir::Type::I64, ir::LoadExtKind::U8, buf, 5);
    let b6 = fn_mem.load_ext(ir::Type::I64, ir::LoadExtKind::U8, buf, 6);
    let mut total = fn_mem.i64_add(b2, b3);
    total = fn_mem.i64_add(total, b4);
    total = fn_mem.i64_add(total, b5);
    total = fn_mem.i64_add(total, b6);
    fn_mem.ret(&[total]);

    let compiled_mem = codegen_aarch64::compile_function(target, &fn_mem);
    unsafe {
        let jit = JitBuffer::new(&compiled_mem.code);
        let f: unsafe extern "C" fn(*mut u8) -> i64 = core::mem::transmute(jit.ptr);
        let mut buf_arr = [0u8; 8];
        // 1 + 2 + 3 + 4 + 0x41 (65) = 75
        assert_eq!(f(buf_arr.as_mut_ptr()), 75);
        assert_eq!(buf_arr, [1, 2, 1, 2, 3, 4, 0x41, 0x41]);
    }

    // 3. Live `MAP_JIT` test of width-exact `Popcnt`, `Clz`, `Ctz`, `ByteSwap`, `BitReverse`, `Rotl`, `Rotr`:
    let mut fn_bits = ir::Function::export(
        "test_bitops",
        &[ir::Type::I32, ir::Type::I64],
        &[ir::Type::I64],
    );
    let [x32, x64] = fn_bits.params();
    let pop64 = fn_bits.popcnt(ir::Type::I64, x64);
    let pop32 = fn_bits.popcnt(ir::Type::I32, x32);
    let clz32 = fn_bits.clz(ir::Type::I32, x32);
    let ctz32 = fn_bits.ctz(ir::Type::I32, x32);
    let c4_32 = fn_bits.i32_const(4);
    let rol32 = fn_bits.rotl(ir::Type::I32, x32, c4_32);
    let ror32 = fn_bits.rotr(ir::Type::I32, rol32, c4_32);
    let rev8_in = fn_bits.i8_const(0b0000_1101u8 as i8);
    let rev8 = fn_bits.bit_reverse(ir::Type::I8, rev8_in); // 0b1011_0000 = 176
    let bsw16_in = fn_bits.i16_const(0x1234);
    let bsw16 = fn_bits.byte_swap(ir::Type::I16, bsw16_in); // 0x3412

    let pop32_64 = fn_bits.ext_u(ir::Type::I64, pop32);
    let clz32_64 = fn_bits.ext_u(ir::Type::I64, clz32);
    let ctz32_64 = fn_bits.ext_u(ir::Type::I64, ctz32);
    let ror32_64 = fn_bits.ext_u(ir::Type::I64, ror32);
    let rev8_64 = fn_bits.ext_u(ir::Type::I64, rev8);
    let bsw16_64 = fn_bits.ext_u(ir::Type::I64, bsw16);

    let mut acc = fn_bits.i64_add(pop64, pop32_64);
    acc = fn_bits.i64_add(acc, clz32_64);
    acc = fn_bits.i64_add(acc, ctz32_64);
    acc = fn_bits.i64_add(acc, ror32_64);
    acc = fn_bits.i64_add(acc, rev8_64);
    acc = fn_bits.i64_add(acc, bsw16_64);
    fn_bits.ret(&[acc]);

    let compiled_bits = codegen_aarch64::compile_function(target, &fn_bits);
    unsafe {
        let jit = JitBuffer::new(&compiled_bits.code);
        let f: unsafe extern "C" fn(u32, u64) -> u64 = core::mem::transmute(jit.ptr);
        let a32: u32 = 0x00F0_0010; // popcnt=5, clz=8, ctz=4, rotl/rotr roundtrip = 0x00F0_0010
        let a64: u64 = 0xF0F0_F0F0_0F0F_0F0F; // popcnt=32
        let expected = 32u64 + 5 + 8 + 4 + (a32 as u64) + 176 + 0x3412;
        assert_eq!(f(a32, a64), expected);
    }
}

#[test]
fn test_e2e_macos_subtarget_features_lse_atomics_and_pmull() {
    use obsidian::ir::{self, AArch64Features, AtomicRmwOp, Function, MemOrder, Module, Target, Type};
    use obsidian::jit::JitModule;

    // Enable Apple Silicon M1+ subtarget features (`+lse`, `+pmull`, `+dotprod`):
    let target = Target::aarch64_macos().with_features(AArch64Features::APPLE_M1);
    let mut m = Module::new("arm64_features", target);

    // 1. LSE single-instruction AtomicRmw + AtomicCas across all ops:
    {
        let mut f = Function::export("lse_atomics", &[Type::Ptr], &[Type::I64]);
        let [p] = f.params();
        let c10 = f.i64_const(10);
        let c3 = f.i64_const(3);
        let c_mask = f.i64_const(0xFF);
        let c_or = f.i64_const(0x100);
        let c_xor = f.i64_const(0x0F);
        let c_big = f.i64_const(500);
        let c_xchg = f.i64_const(77);
        let c_new = f.i64_const(999);

        // Start: *p = 100 -> add 10 => old=100, *p=110 -> sub 3 => old=110, *p=107
        let o1 = f.atomic_rmw(Type::I64, AtomicRmwOp::Add, MemOrder::AcqRel, p, c10);
        let o2 = f.atomic_rmw(Type::I64, AtomicRmwOp::Sub, MemOrder::AcqRel, p, c3);
        // *p = 107 -> and 0xFF => *p=107 -> or 0x100 => *p=363 -> xor 0x0F => *p=356
        let _ = f.atomic_rmw(Type::I64, AtomicRmwOp::And, MemOrder::AcqRel, p, c_mask);
        let _ = f.atomic_rmw(Type::I64, AtomicRmwOp::Or, MemOrder::AcqRel, p, c_or);
        let _ = f.atomic_rmw(Type::I64, AtomicRmwOp::Xor, MemOrder::AcqRel, p, c_xor);
        // *p = 356 -> max_s 500 => old=356, *p=500 -> xchg 77 => old=500, *p=77
        let o3 = f.atomic_rmw(Type::I64, AtomicRmwOp::MaxS, MemOrder::AcqRel, p, c_big);
        let o4 = f.atomic_rmw(Type::I64, AtomicRmwOp::Xchg, MemOrder::AcqRel, p, c_xchg);
        // CAS fail (expect 10 != 77) -> old=77, ok=0; then CAS succeed (expect 77 -> 999) -> old=77, ok=1
        let (cas_f_old, cas_f_ok) = f.atomic_cas(Type::I64, MemOrder::SeqCst, p, c10, c_new);
        let (cas_s_old, cas_s_ok) = f.atomic_cas(Type::I64, MemOrder::SeqCst, p, c_xchg, c_new);
        let ok_f64 = f.ext_u(Type::I64, cas_f_ok);
        let ok_s64 = f.ext_u(Type::I64, cas_s_ok);

        let s1 = f.i64_add(o1, o2);
        let s2 = f.i64_add(o3, o4);
        let s3 = f.i64_add(cas_f_old, cas_s_old);
        let s4 = f.i64_add(ok_f64, ok_s64);
        let t1 = f.i64_add(s1, s2);
        let t2 = f.i64_add(s3, s4);
        let out = f.i64_add(t1, t2);
        f.ret(&[out]);
        m.add_function(f);
    }

    // 2. ARMv8 Crypto hardware `PMULL` for `Clmul`:
    {
        let mut f = Function::export("hw_clmul", &[Type::I64, Type::I64], &[Type::I64]);
        let [a, b] = f.params();
        let r = f.clmul(Type::I64, a, b);
        f.ret(&[r]);
        m.add_function(f);
    }

    ir::verify_module_with_options(&m, ir::VerifyOptions::STRICT).expect("strict verify");
    let art = obsidian::compile_module_to_artifact(&m);

    // Inspect emitted AArch64 words to confirm real LSE (`LDADDAL` / `CASAL`) and `PMULL` instructions!
    let words: Vec<u32> = art
        .text
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let has_lse_ldaddal = words.iter().any(|&w| (w & 0xFFE0_FC00) == 0xF8E0_0000);
    let has_lse_casal = words.iter().any(|&w| (w & 0xFFE0_FC00) == 0xC8E0_FC00);
    let has_pmull = words.iter().any(|&w| (w & 0xFFE0_FC00) == 0x0EE0_E000);
    assert!(has_lse_ldaddal, "expected ARMv8.1 LSE LDADDAL with +lse");
    assert!(has_lse_casal, "expected ARMv8.1 LSE CASAL with +lse");
    assert!(has_pmull, "expected ARMv8 Crypto PMULL with +pmull");

    // Execute both live on Apple Silicon via obsidian-jit!
    let jit = JitModule::from_artifact(&art).expect("JIT load ARM64 LSE/PMULL");
    unsafe {
        let f_atom: unsafe extern "C" fn(*mut i64) -> i64 = jit.get_fn("lse_atomics").unwrap();
        let mut slot: i64 = 100;
        let sum = f_atom(&mut slot as *mut i64);
        assert_eq!(slot, 999, "final LSE CAS must store 999");
        // o1=100, o2=110, o3=356, o4=500, cas_f_old=77, cas_s_old=77, ok_f=0, ok_s=1
        assert_eq!(sum, 100 + 110 + 356 + 500 + 77 + 77 + 0 + 1);

        let f_clmul: unsafe extern "C" fn(u64, u64) -> u64 = jit.get_fn("hw_clmul").unwrap();
        // Software GF(2) reference:
        let ref_clmul = |a: u64, b: u64| -> u64 {
            let mut acc = 0u64;
            for bit in 0..64 {
                if ((b >> bit) & 1) != 0 {
                    acc ^= a.wrapping_shl(bit);
                }
            }
            acc
        };
        for (a, b) in [
            (0u64, 0u64),
            (1, 1),
            (0b1011, 0b1101),
            (0xDEAD_BEEF, 0xCAFE_BABE),
            (0x1234_5678_9ABC_DEF0, 0x0FED_CBA9_8765_4321),
        ] {
            assert_eq!(f_clmul(a, b), ref_clmul(a, b), "PMULL clmul({a:#x}, {b:#x})");
        }
    }
}

#[test]
fn test_jit_memcopy_memfill_exact_0_128_129_byte_boundaries() {
    use obsidian::ir::{Function, Module, Target, Type};
    use obsidian::jit::JitModule;

    let mut m = Module::new("memop_exact_bounds", Target::aarch64_macos());
    for (name, len) in [("copy_0", 0u16), ("copy_128", 128), ("copy_129", 129)] {
        let mut f = Function::export(name, &[Type::Ptr, Type::Ptr], &[]);
        let [d, s] = f.params();
        f.mem_copy_imm(d, s, len);
        f.ret(&[]);
        m.add_function(f);
    }
    for (name, len) in [("fill_0", 0u16), ("fill_128", 128), ("fill_129", 129)] {
        let mut f = Function::export(name, &[Type::Ptr, Type::I8], &[]);
        let [d, b] = f.params();
        f.mem_fill_imm(d, b, len);
        f.ret(&[]);
        m.add_function(f);
    }

    let art = obsidian::compile_module_to_artifact(&m);
    let jit = JitModule::from_artifact(&art).expect("JIT load boundary memops");
    unsafe {
        for (name, len) in [("copy_0", 0usize), ("copy_128", 128), ("copy_129", 129)] {
            let f: unsafe extern "C" fn(*mut u8, *const u8) = jit.get_fn(name).unwrap();
            let src: Vec<u8> = (0..len).map(|i| ((i * 19 + 5) & 0xFF) as u8).collect();
            let mut dst = vec![0xDDu8; len + 16];
            f(dst.as_mut_ptr().add(8), src.as_ptr());
            assert_eq!(&dst[..8], &[0xDD; 8], "{name} leading sentinel");
            assert_eq!(&dst[8..8 + len], &src[..], "{name} payload");
            assert_eq!(&dst[8 + len..], &[0xDD; 8], "{name} trailing sentinel");
        }
        for (name, len) in [("fill_0", 0usize), ("fill_128", 128), ("fill_129", 129)] {
            let f: unsafe extern "C" fn(*mut u8, u8) = jit.get_fn(name).unwrap();
            let mut dst = vec![0xBBu8; len + 16];
            f(dst.as_mut_ptr().add(8), 0x42);
            assert_eq!(&dst[..8], &[0xBB; 8], "{name} leading sentinel");
            assert!(dst[8..8 + len].iter().all(|&b| b == 0x42), "{name} payload");
            assert_eq!(&dst[8 + len..], &[0xBB; 8], "{name} trailing sentinel");
        }
    }
}
