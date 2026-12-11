#[allow(unused_imports)]
use super::*;

#[test]
fn test_e2e_macos_in_memory_jit_max_pair_at_and_loop() {
    let target = ir::Target::aarch64_macos();

    // 1. Compile `@max_pair_at(%base: ptr, %idx: i64) -> i64`:
    let mut fn_max = ir::Function::export(
        "max_pair_at",
        &[ir::Type::Ptr, ir::Type::I64],
        &[ir::Type::I64],
    );
    let [v_base, v_idx] = fn_max.params();
    let v_scaled = fn_max.i64_shl_imm(v_idx, 3);
    let v_elem   = fn_max.ptr_add(v_base, v_scaled);
    let v_a      = fn_max.i64_load(v_elem, 16);
    let v_b      = fn_max.i64_load(v_elem, 24);
    let v_gt     = fn_max.i64_cmp(ir::IntCC::Sgt, v_a, v_b);
    let v_best   = fn_max.i64_select(v_gt, v_a, v_b);
    fn_max.ret(&[v_best]);

    let compiled_max = codegen_aarch64::compile_function(target, &fn_max);

    // Execute `@max_pair_at` directly in memory on Apple Silicon via `MAP_JIT`:
    unsafe {
        let jit_buf = JitBuffer::new(&compiled_max.code);
        let max_pair_fn: unsafe extern "C" fn(*const i64, u64) -> i64 =
            core::mem::transmute(jit_buf.ptr);

        // Array elements: index 0..8
        // For idx = 1: elem = base + 8, loads *(elem + 16) = data[3] = 999 and *(elem + 24) = data[4] = 444 -> returns 999!
        // For idx = 2: elem = base + 16, loads *(elem + 16) = data[4] = 444 and *(elem + 24) = data[5] = 777 -> returns 777!
        let data: [i64; 8] = [10, 20, 30, 999, 444, 777, 888, 123];
        assert_eq!(max_pair_fn(data.as_ptr(), 1), 999);
        assert_eq!(max_pair_fn(data.as_ptr(), 2), 777);
        assert_eq!(max_pair_fn(data.as_ptr(), 3), 888);
    }

    // 2. Compile `@sum_to_n(%n: i64) -> i64` with Basic Block Parameters (`loop(%i, %sum):`):
    let mut fn_sum = ir::Function::export("sum_to_n", &[ir::Type::I64], &[ir::Type::I64]);
    let [v_n] = fn_sum.params();
    let loop_bb = fn_sum.new_block("loop", &[ir::Type::I64, ir::Type::I64]);
    let exit_bb = fn_sum.new_block("exit", &[ir::Type::I64]);

    let zero = fn_sum.i64_const(0);
    fn_sum.br(loop_bb, &[zero, zero]);

    let [v_i, v_sum] = fn_sum.switch_to(loop_bb);
    let v_next_sum = fn_sum.i64_add(v_sum, v_i);
    let v_next_i   = fn_sum.i64_add_imm(v_i, 1);
    let v_cont     = fn_sum.i64_cmp(ir::IntCC::Ult, v_next_i, v_n);
    fn_sum.br_if(v_cont, loop_bb, &[v_next_i, v_next_sum], exit_bb, &[v_next_sum]);

    let [v_final] = fn_sum.switch_to(exit_bb);
    fn_sum.ret(&[v_final]);

    let compiled_sum = codegen_aarch64::compile_function(target, &fn_sum);

    unsafe {
        let jit_buf = JitBuffer::new(&compiled_sum.code);
        let sum_fn: unsafe extern "C" fn(u64) -> u64 = core::mem::transmute(jit_buf.ptr);
        // sum(0..100) = 99 * 100 / 2 = 4950
        assert_eq!(sum_fn(100), 4950);
        // sum(0..1000) = 999 * 1000 / 2 = 499_500
        assert_eq!(sum_fn(1000), 499_500);
    }
}

#[test]
fn test_e2e_macos_multi_stack_slots_subword_loads_and_register_spills() {
    let target = ir::Target::aarch64_macos();

    // 1. Multiple `stack.slot`s with 8-bit, 16-bit, 32-bit, and 64-bit stores & signed/unsigned extending loads:
    let mut fn_slots = ir::Function::export(
        "test_slots_and_subwords",
        &[ir::Type::I64, ir::Type::I64],
        &[ir::Type::I64],
    );
    let [v_a, v_b] = fn_slots.params();

    let s_b = fn_slots.stack_slot(1, 1);
    let s_h = fn_slots.stack_slot(2, 2);
    let s_w = fn_slots.stack_slot(4, 4);
    let s_pair = fn_slots.stack_slot(16, 8);

    // Store -20 as i8, -300 as i16, -40000 as i32, and (v_a, v_b) as i64 pair:
    let c_b = fn_slots.i8_const(-20);
    fn_slots.i8_store(s_b, c_b, 0);
    let c_h = fn_slots.i16_const(-300);
    fn_slots.i16_store(s_h, c_h, 0);
    let c_w = fn_slots.i32_const(-40_000);
    fn_slots.i32_store(s_w, c_w, 0);
    fn_slots.i64_store(s_pair, v_a, 0);
    fn_slots.i64_store(s_pair, v_b, 8);

    // Load back via sign-extending loads (`S8`, `S16`, `S32`) and 64-bit loads via `ptr.add`:
    let ld_b = fn_slots.load_ext(ir::Type::I64, ir::LoadExtKind::S8, s_b, 0);
    let ld_h = fn_slots.load_ext(ir::Type::I64, ir::LoadExtKind::S16, s_h, 0);
    let ld_w = fn_slots.load_ext(ir::Type::I64, ir::LoadExtKind::S32, s_w, 0);
    let p_second = fn_slots.ptr_add_imm(s_pair, 8);
    let ld_p0 = fn_slots.i64_load(s_pair, 0);
    let ld_p1 = fn_slots.i64_load(p_second, 0);

    let mut acc = fn_slots.i64_add(ld_p0, ld_p1);
    acc = fn_slots.i64_add(acc, ld_b);
    acc = fn_slots.i64_add(acc, ld_h);
    acc = fn_slots.i64_add(acc, ld_w);
    fn_slots.ret(&[acc]);

    let compiled_slots = codegen_aarch64::compile_function(target, &fn_slots);
    unsafe {
        let jit_buf = JitBuffer::new(&compiled_slots.code);
        let slots_fn: unsafe extern "C" fn(i64, i64) -> i64 = core::mem::transmute(jit_buf.ptr);
        // 50_000 + 10_000 - 20 - 300 - 40_000 = 19_680
        assert_eq!(slots_fn(50_000, 10_000), 19_680);
    }

    // 2. High register pressure: 32 simultaneously live SSA values + stack slot local:
    let mut fn_spill = ir::Function::export("test_32_live_spills", &[ir::Type::I64], &[ir::Type::I64]);
    let [v_base] = fn_spill.params();
    let local_slot = fn_spill.stack_slot(8, 8);
    fn_spill.i64_store(local_slot, v_base, 0);

    let mut vals = [v_base; 32];
    for i in 1..32 {
        vals[i] = fn_spill.i64_add_imm(vals[i - 1], 1);
    }
    let mut total = fn_spill.i64_load(local_slot, 0);
    for v in vals {
        total = fn_spill.i64_add(total, v);
    }
    fn_spill.ret(&[total]);

    let compiled_spill = codegen_aarch64::compile_function(target, &fn_spill);
    // Verify that register spilling actually occurred (>26 values live simultaneously):
    assert!(
        compiled_spill
            .regalloc
            .locations
            .iter()
            .any(|loc| matches!(loc, obsidian::abi::ArgLoc::Stack { size, .. } if *size > 0))
    );
    unsafe {
        let jit_buf = JitBuffer::new(&compiled_spill.code);
        let spill_fn: unsafe extern "C" fn(i64) -> i64 = core::mem::transmute(jit_buf.ptr);
        // For v_base = 10: local_slot (10) + sum_{i=0..31} (10 + i) = 10 + 32*10 + (31*32)/2 = 330 + 496 = 826
        assert_eq!(spill_fn(10), 826);
    }
}

#[test]
fn test_e2e_macos_phase2_checked_arith_divrem_casts_switch_memcopy_and_stack_calls() {
    let target = ir::Target::aarch64_macos();

    // -------------------------------------------------------------------------
    // 1. Checked arithmetic (`add_ovf_s`, `sub_ovf_u`, `mul_ovf_s`, `mul_ovf_u`)
    // -------------------------------------------------------------------------
    let mut fn_ovf = ir::Function::export(
        "test_checked_arith",
        &[ir::Type::I64, ir::Type::I64, ir::Type::I64],
        &[ir::Type::I64],
    );
    let [a, b, mode] = fn_ovf.params();
    let bb_add_s = fn_ovf.new_block("add_s", &[]);
    let bb_sub_u = fn_ovf.new_block("sub_u", &[]);
    let bb_mul_s = fn_ovf.new_block("mul_s", &[]);
    let bb_mul_u = fn_ovf.new_block("mul_u", &[]);
    fn_ovf.switch_int(mode, bb_mul_u, &[(0, bb_add_s), (1, bb_sub_u), (2, bb_mul_s)]);

    fn_ovf.switch_to_block(bb_add_s);
    let (_, ovf_as) = fn_ovf.i64_add_ovf_s(a, b);
    let r_as = fn_ovf.ext_u(ir::Type::I64, ovf_as);
    fn_ovf.ret(&[r_as]);

    fn_ovf.switch_to_block(bb_sub_u);
    let (_, ovf_su) = fn_ovf.i64_sub_ovf_u(a, b);
    let r_su = fn_ovf.ext_u(ir::Type::I64, ovf_su);
    fn_ovf.ret(&[r_su]);

    fn_ovf.switch_to_block(bb_mul_s);
    let (_, ovf_ms) = fn_ovf.i64_mul_ovf_s(a, b);
    let r_ms = fn_ovf.ext_u(ir::Type::I64, ovf_ms);
    fn_ovf.ret(&[r_ms]);

    fn_ovf.switch_to_block(bb_mul_u);
    let (_, ovf_mu) = fn_ovf.mul_ovf_u(ir::Type::I64, a, b);
    let r_mu = fn_ovf.ext_u(ir::Type::I64, ovf_mu);
    fn_ovf.ret(&[r_mu]);

    let compiled_ovf = codegen_aarch64::compile_function(target, &fn_ovf);
    unsafe {
        let jit_buf = JitBuffer::new(&compiled_ovf.code);
        let ovf_fn: unsafe extern "C" fn(i64, i64, i64) -> i64 = core::mem::transmute(jit_buf.ptr);
        // Mode 0: signed add overflow
        assert_eq!(ovf_fn(100, 200, 0), 0);
        assert_eq!(ovf_fn(i64::MAX, 1, 0), 1);
        assert_eq!(ovf_fn(i64::MIN, -1, 0), 1);
        // Mode 1: unsigned sub underflow (borrow)
        assert_eq!(ovf_fn(10, 10, 1), 0);
        assert_eq!(ovf_fn(10, 11, 1), 1);
        assert_eq!(ovf_fn(0, 1, 1), 1);
        // Mode 2: signed mul overflow
        assert_eq!(ovf_fn(1_000_000, -1_000_000, 2), 0);
        assert_eq!(ovf_fn(i64::MAX, 2, 2), 1);
        assert_eq!(ovf_fn(i64::MIN, -1, 2), 1);
        // Mode 3 (default): unsigned mul overflow
        assert_eq!(ovf_fn(1_000_000, 1_000_000, 99), 0);
        assert_eq!(ovf_fn(-1, 2, 99), 1); // u64::MAX * 2 overflows
    }

    // -------------------------------------------------------------------------
    // 2. Signed/unsigned division & remainder, variable shifts, casts, MemCopy
    // -------------------------------------------------------------------------
    let mut fn_ops = ir::Function::export(
        "test_divrem_shifts_casts_memcopy",
        &[ir::Type::I64, ir::Type::I64, ir::Type::I64],
        &[ir::Type::I64],
    );
    let [x, y, sh] = fn_ops.params();
    let q = fn_ops.i64_div_s(x, y); // -100 / 7 = -14
    let r = fn_ops.i64_rem_s(x, y); // -100 % 7 = -2
    let shl_q = fn_ops.i64_shl(q, sh); // -14 << 2 = -56
    let shr_q = fn_ops.i64_shr_s(shl_q, sh); // -56 >>s 2 = -14
    let t8 = fn_ops.trunc(ir::Type::I8, r); // -2 as i8 (0xFE)
    let sext = fn_ops.ext_s(ir::Type::I64, t8); // -2
    let uext = fn_ops.ext_u(ir::Type::I64, t8); // 254

    let s_src = fn_ops.stack_slot(24, 8);
    let s_dst = fn_ops.stack_slot(24, 8);
    fn_ops.i64_store(s_src, shr_q, 0);
    fn_ops.i64_store(s_src, sext, 8);
    fn_ops.i64_store(s_src, uext, 16);
    fn_ops.mem_copy_imm(s_dst, s_src, 24);

    let d0 = fn_ops.i64_load(s_dst, 0);
    let d1 = fn_ops.i64_load(s_dst, 8);
    let d2 = fn_ops.i64_load(s_dst, 16);
    let sum01 = fn_ops.i64_add(d0, d1);
    let res = fn_ops.i64_add(sum01, d2);
    fn_ops.ret(&[res]);

    let compiled_ops = codegen_aarch64::compile_function(target, &fn_ops);
    unsafe {
        let jit_buf = JitBuffer::new(&compiled_ops.code);
        let ops_fn: unsafe extern "C" fn(i64, i64, i64) -> i64 = core::mem::transmute(jit_buf.ptr);
        // (-14) + (-2) + 254 = 238
        assert_eq!(ops_fn(-100, 7, 2), 238);
    }

    // -------------------------------------------------------------------------
    // 3. 10-argument stack-passing callee + indirect call returning a 2-register Pair
    // -------------------------------------------------------------------------
    let mut fn_callee10 = ir::Function::export(
        "callee_10_args_pair_ret",
        &[
            ir::Type::I64,
            ir::Type::I64,
            ir::Type::I64,
            ir::Type::I64,
            ir::Type::I64,
            ir::Type::I64,
            ir::Type::I64,
            ir::Type::I64,
            ir::Type::I64, // arg 8: passed on stack at [SP + 0]
            ir::Type::I64, // arg 9: passed on stack at [SP + 8]
        ],
        &[ir::Type::I64, ir::Type::I64],
    );
    let [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9] = fn_callee10.params();
    let mut reg_sum = fn_callee10.i64_add(a0, a1);
    for v in [a2, a3, a4, a5, a6, a7] {
        reg_sum = fn_callee10.i64_add(reg_sum, v);
    }
    let stack_sum = fn_callee10.i64_add(a8, a9);
    fn_callee10.ret(&[reg_sum, stack_sum]);

    let mut fn_caller = ir::Function::export(
        "caller_indirect_10_args",
        &[ir::Type::Ptr, ir::Type::I64],
        &[ir::Type::I64],
    );
    let [callee_ptr, base] = fn_caller.params();
    let mut args = [base; 10];
    for i in 1..10 {
        args[i] = fn_caller.i64_add_imm(base, i as i32);
    }
    let (r_regs, r_stack) =
        fn_caller.call_indirect_pair(callee_ptr, &args, ir::Type::I64, ir::Type::I64);
    let c100 = fn_caller.i64_const(100);
    let scaled_stack = fn_caller.i64_mul(r_stack, c100);
    let combined = fn_caller.i64_add(r_regs, scaled_stack);
    fn_caller.ret(&[combined]);

    let compiled_callee10 = codegen_aarch64::compile_function(target, &fn_callee10);
    let compiled_caller = codegen_aarch64::compile_function(target, &fn_caller);
    unsafe {
        let jit_callee = JitBuffer::new(&compiled_callee10.code);
        let jit_caller = JitBuffer::new(&compiled_caller.code);
        let caller_fn: unsafe extern "C" fn(*const u8, i64) -> i64 =
            core::mem::transmute(jit_caller.ptr);
        // For base = 10:
        // args[0..8] = 10..17 -> reg_sum = 8*10 + 28 = 108
        // args[8..10] = 18, 19 -> stack_sum = 37
        // combined = 108 + 37 * 100 = 3808
        assert_eq!(caller_fn(jit_callee.ptr, 10), 3808);
    }
}

#[test]
fn test_e2e_macos_obsidian_jit_artifact_with_data_and_host_callback() {
    extern "C" fn host_triple_plus_one(x: i64) -> i64 {
        x * 3 + 1
    }

    let target = ir::Target::aarch64_macos();
    let mut m = ir::Module::new("jit_demo", target);
    let base_const = m.add_const("BASE_VAL", &5i64.to_le_bytes(), 8);
    let counter = m.add_global_i64("HIT_COUNT", 0, 8);
    let host_sym = m.add_extern_fn(
        "host_triple_plus_one",
        ir::CallConv::C,
        &[ir::Type::I64],
        &[ir::Type::I64],
        false,
    );

    // Multi-block helper to exercise SROA + multi-block inlining + strict verifier before JIT:
    let mut clamp_fn = ir::Function::local("clamp_nonneg", &[ir::Type::I64], &[ir::Type::I64]);
    let [cx] = clamp_fn.params();
    let slot = clamp_fn.stack_slot(16, 8);
    clamp_fn.i64_store(slot, cx, 0);
    let zero = clamp_fn.i64_const(0);
    clamp_fn.i64_store(slot, zero, 8);
    let v0 = clamp_fn.i64_load(slot, 0);
    let is_neg = clamp_fn.i64_cmp(ir::IntCC::Slt, v0, zero);
    let neg_bb = clamp_fn.new_block("neg", &[]);
    let pos_bb = clamp_fn.new_block("pos", &[]);
    clamp_fn.br_if(is_neg, neg_bb, &[], pos_bb, &[]);
    let [] = clamp_fn.switch_to(neg_bb);
    let z2 = clamp_fn.i64_load(slot, 8);
    clamp_fn.ret(&[z2]);
    let [] = clamp_fn.switch_to(pos_bb);
    let v1 = clamp_fn.i64_load(slot, 0);
    clamp_fn.ret(&[v1]);
    let clamp_sym = m.add_function(clamp_fn);

    // Exported JIT entrypoint: `step(x)` increments `HIT_COUNT`, loads `BASE_VAL` (5),
    // calls `clamp_nonneg(x)`, invokes host callback `host_triple_plus_one(clamped + 5)`,
    // and returns `callback_res + HIT_COUNT`.
    let mut f = ir::Function::export("step", &[ir::Type::I64], &[ir::Type::I64]);
    let [x] = f.params();
    let clamped = f.call(clamp_sym, &[x], ir::Type::I64);
    let p_base = f.ptr_sym(base_const, 0);
    let base_v = f.i64_load(p_base, 0);
    let arg = f.i64_add(clamped, base_v);
    let scaled = f.call(host_sym, &[arg], ir::Type::I64);
    let p_cnt = f.ptr_sym(counter, 0);
    let old_cnt = f.i64_load(p_cnt, 0);
    let new_cnt = f.i64_add_imm(old_cnt, 1);
    f.i64_store(p_cnt, new_cnt, 0);
    let total = f.i64_add(scaled, new_cnt);
    f.ret(&[total]);
    m.add_function(f);

    assert!(ir::verify_module_with_options(&m, ir::VerifyOptions::STRICT).is_ok());
    obsidian::opt::optimize_module(&mut m, obsidian::opt::OptLevel::Default);
    assert!(ir::verify_module_with_options(&m, ir::VerifyOptions::STRICT).is_ok());

    let art = obsidian::compile_module_to_artifact(&m);
    let jit = obsidian_jit::JitModule::from_artifact_with_resolver(&art, |name| {
        if name == "host_triple_plus_one" {
            Some(host_triple_plus_one as *const u8)
        } else {
            None
        }
    })
    .expect("JitModule load failed");

    unsafe {
        let step_fn: unsafe extern "C" fn(i64) -> i64 = jit.get_fn("step").expect("missing step");
        // Call 1: x = 7 -> clamp=7 -> arg=12 -> host=37 -> cnt=1 -> total=38
        assert_eq!(step_fn(7), 38);
        // Call 2: x = -10 -> clamp=0 -> arg=5 -> host=16 -> cnt=2 -> total=18
        assert_eq!(step_fn(-10), 18);
    }
}

/// `LDP`/`STP` fusion must not narrow stack offsets to 16 bits: in a frame over 64 KiB, an
/// offset such as `0xff78` used to wrap to `-0x88` and touch memory below `sp`.
#[test]
fn test_e2e_macos_jit_pair_fusion_in_frames_over_64k() {
    let target = ir::Target::aarch64_macos();
    let offsets: Vec<i32> = (64_960..66_096).step_by(8).collect();

    // `fused_loads`: plain stores (b at +8 first, so they can't pair), then a fused `ldp`.
    // `fused_stores`: a fused `stp`, then plain loads (+8 first, so they can't pair).
    for fuse_loads in [true, false] {
        let mut f = ir::Function::export(
            if fuse_loads { "fused_loads" } else { "fused_stores" },
            &[ir::Type::I64, ir::Type::I64],
            &[ir::Type::I64],
        );
        let [v_a, v_b] = f.params();
        let slot = f.stack_slot(70_000, 16);
        let mut acc = f.i64_const(0);
        for &off in &offsets {
            let p = f.ptr_add_imm(slot, off);
            let (x, y) = if fuse_loads {
                f.i64_store(p, v_b, 8);
                f.i64_store(p, v_a, 0);
                let x = f.i64_load(p, 0);
                let y = f.i64_load(p, 8);
                (x, y)
            } else {
                f.i64_store(p, v_a, 0);
                f.i64_store(p, v_b, 8);
                let y = f.i64_load(p, 8);
                let x = f.i64_load(p, 0);
                (x, y)
            };
            // acc = acc * 3 + x - y: any value read from the wrong place changes the result.
            let three = f.i64_const(3);
            let t = f.i64_mul(acc, three);
            let t = f.i64_add(t, x);
            acc = f.i64_sub(t, y);
        }
        f.ret(&[acc]);

        let compiled = codegen_aarch64::compile_function(target, &f);
        let (a, b) = (1_000_003_i64, 7_i64);
        let mut want = 0_i64;
        for _ in &offsets {
            want = want.wrapping_mul(3).wrapping_add(a).wrapping_sub(b);
        }
        unsafe {
            let jit_buf = JitBuffer::new(&compiled.code);
            let run: unsafe extern "C" fn(i64, i64) -> i64 = core::mem::transmute(jit_buf.ptr);
            assert_eq!(run(a, b), want, "fuse_loads = {fuse_loads}");
        }
    }
}

/// The frame pointer `x29` a callback reads.
static mut CALLBACK_FRAMES: [u64; 2] = [0; 2];

/// Reads its own `x29`, then the frame record it points at: the caller's
/// `x29`, which a JIT function with a frame must have set up.
extern "C" fn read_frame_chain() -> i64 {
    unsafe {
        let fp0: u64;
        core::arch::asm!("mov {}, x29", out(reg) fp0);
        let fp1 = *(fp0 as *const u64);
        let fp2 = *(fp1 as *const u64);
        CALLBACK_FRAMES = [fp1, fp2];
    }
    7
}

/// A function with a frame points `x29` at its frame record, so the chain
/// from a callee leads through it to its caller; and a function that moves
/// SP with `stack.alloc_dyn` still restores it from there.
#[test]
fn test_e2e_macos_jit_frame_pointer_chain() {
    let target = ir::Target::aarch64_macos();
    let mut f = ir::Function::export("calls_back", &[ir::Type::Ptr, ir::Type::I64], &[ir::Type::I64]);
    let [cb, n] = f.params();
    // `n` lives across the call (a callee-saved register), and the buffer
    // moves SP below the frame.
    let size = f.i64_const(64);
    let buf = f.stack_alloc_dyn(size, 16);
    f.i64_store(buf, n, 0);
    let r = f.call_indirect(cb, &[], ir::Type::I64);
    let back = f.i64_load(buf, 0);
    let sum = f.i64_add(r, back);
    let total = f.i64_add(sum, n);
    f.ret(&[total]);
    let compiled = codegen_aarch64::compile_function(target, &f);
    unsafe {
        let jit = JitBuffer::new(&compiled.code);
        let run: unsafe extern "C" fn(extern "C" fn() -> i64, i64) -> i64 = core::mem::transmute(jit.ptr);
        let caller_fp: u64;
        core::arch::asm!("mov {}, x29", out(reg) caller_fp);
        assert_eq!(run(read_frame_chain, 100), 207);
        let [jit_fp, next] = CALLBACK_FRAMES;
        assert_ne!(jit_fp, caller_fp, "the JIT function didn't set up x29");
        assert_eq!(next, caller_fp, "the JIT function's frame record doesn't lead to its caller");
    }
}

/// `@wide(%x)`: 40,000 values first, then two `select`s whose conditions are
/// past %32767, so `aux16` holds `wide_aux` slots rather than the values.
/// Returns `select(ne, 7, 9) * 100 + select(eq, 7, 9) + (select(ne, 9, 7) - 9)`
/// for `ne`/`eq` = `x + 40000 != 0` / `== 0`: 709 for x = 0, 905 for -40000.
fn build_wide_select(name: &str, linkage_export: bool) -> ir::Function {
    let mut f = if linkage_export {
        ir::Function::export(name, &[ir::Type::I64], &[ir::Type::I64])
    } else {
        ir::Function::local(name, &[ir::Type::I64], &[ir::Type::I64])
    };
    let [x] = f.params();
    let mut acc = x;
    for _ in 0..40_000 {
        acc = f.i64_add_imm(acc, 1);
    }
    let ne = f.i64_cmp_imm(ir::IntCC::Ne, acc, 0);
    let eq = f.i64_cmp_imm(ir::IntCC::Eq, acc, 0);
    assert!(ne.0 > 32_767 && eq.0 > 32_767);
    let seven = f.i64_const(7);
    let nine = f.i64_const(9);
    let s1 = f.select(ir::Type::I64, ne, seven, nine);
    let s2 = f.select(ir::Type::I64, eq, seven, nine);
    // The same condition again shares its slot.
    let s3 = f.select(ir::Type::I64, ne, nine, seven);
    let hundred = f.i64_const(100);
    let hi = f.i64_mul(s1, hundred);
    let lo = f.i64_add(hi, s2);
    let zero_if_same = f.i64_sub(s3, nine);
    let r = f.i64_add(lo, zero_if_same);
    f.ret(&[r]);
    f
}

/// Third operands past `aux16`'s inline range: printed, verified, encoded
/// and run correctly, before and after optimization (which inlines the
/// function into a caller, with its own slots).
#[test]
fn test_e2e_macos_jit_wide_third_operands() {
    let target = ir::Target::aarch64_macos();
    let f = build_wide_select("wide", true);
    assert_eq!(f.wide_aux.len(), 2, "two distinct wide conditions, two slots");
    ir::verify_function(&f).expect("verifies");
    let text = format!("{f}");
    assert!(text.contains(&format!("i64.select %v{}", 40_001)), "select prints its real condition");

    // Bitcode keeps the slots.
    let mut m = ir::Module::new("wide", target);
    m.add_function(f.clone());
    let back = ir::decode_bitcode(&ir::encode_bitcode(&m)).expect("decodes");
    assert_eq!(back.functions[0].wide_aux, f.wide_aux);

    let compiled = codegen_aarch64::compile_function(target, &f);
    unsafe {
        let jit = JitBuffer::new(&compiled.code);
        let run: unsafe extern "C" fn(i64) -> i64 = core::mem::transmute(jit.ptr);
        assert_eq!(run(0), 709);
        assert_eq!(run(-40_000), 905);
    }

    // Optimized on its own: CSE, simplification and SCCP see wide operands.
    let mut m = ir::Module::new("wide_opt", target);
    m.add_function(build_wide_select("wide", true));
    obsidian::opt::optimize_module(&mut m, obsidian::opt::OptLevel::Default);
    ir::verify_module(&m).expect("optimized module verifies");
    let compiled = codegen_aarch64::compile_function(target, &m.functions[0]);
    unsafe {
        let jit = JitBuffer::new(&compiled.code);
        let run: unsafe extern "C" fn(i64) -> i64 = core::mem::transmute(jit.ptr);
        assert_eq!(run(0), 709);
        assert_eq!(run(-40_000), 905);
    }

    // Inlining into a big caller: `pick`'s condition lands past %32767 in
    // `caller` and gets one of caller's slots. 709 for x = 0, 907 for -40000.
    let mut m = ir::Module::new("wide_inline", target);
    let mut pick = ir::Function::local("pick", &[ir::Type::I64], &[ir::Type::I64]);
    let [p] = pick.params();
    let nz = pick.i64_cmp_imm(ir::IntCC::Ne, p, 0);
    let seven = pick.i64_const(7);
    let nine = pick.i64_const(9);
    let s = pick.select(ir::Type::I64, nz, seven, nine);
    pick.ret(&[s]);
    let pick = m.add_function(pick);
    let mut caller = ir::Function::export("caller", &[ir::Type::I64], &[ir::Type::I64]);
    let [x] = caller.params();
    let mut acc = x;
    for _ in 0..40_000 {
        acc = caller.i64_add_imm(acc, 1);
    }
    let r1 = caller.call(pick, &[acc], ir::Type::I64);
    let r2 = caller.call(pick, &[x], ir::Type::I64);
    let hundred = caller.i64_const(100);
    let hi = caller.i64_mul(r1, hundred);
    let r = caller.i64_add(hi, r2);
    caller.ret(&[r]);
    m.add_function(caller);
    obsidian::opt::optimize_module(&mut m, obsidian::opt::OptLevel::Default);
    ir::verify_module(&m).expect("inlined module verifies");
    let caller = m.functions.iter().find(|f| f.name == "caller").unwrap();
    let text = format!("{caller}");
    assert!(!text.contains("call @"), "pick wasn't inlined:\n{}", text.lines().rev().take(12).collect::<Vec<_>>().join("\n"));
    assert!(!caller.wide_aux.is_empty(), "inlined conditions should be wide");
    let compiled = codegen_aarch64::compile_function(target, caller);
    unsafe {
        let jit = JitBuffer::new(&compiled.code);
        let run: unsafe extern "C" fn(i64) -> i64 = core::mem::transmute(jit.ptr);
        assert_eq!(run(0), 709);
        assert_eq!(run(-40_000), 907);
    }
}

/// Inlining remaps `add.carry`'s carry-in like its other operands. It used
/// to keep the callee's value number, which in the caller named something
/// else.
#[test]
fn test_e2e_macos_jit_inlined_add_carry_keeps_its_carry() {
    let target = ir::Target::aarch64_macos();
    let mut m = ir::Module::new("carry_inline", target);
    // add3(a, b, c) = a + b + (c != 0)
    let mut add3 = ir::Function::local("add3", &[ir::Type::I64, ir::Type::I64, ir::Type::I64], &[ir::Type::I64]);
    let [a, b, c] = add3.params();
    let carry = add3.i64_cmp_imm(ir::IntCC::Ne, c, 0);
    let (sum, _carry_out) = add3.add_carry(ir::Type::I64, a, b, carry);
    add3.ret(&[sum]);
    let add3 = m.add_function(add3);
    // caller(x) = add3(x, 10, 1) * 1000 + add3(x, 20, 0), with padding so
    // the caller's value numbers don't line up with the callee's.
    let mut caller = ir::Function::export("caller", &[ir::Type::I64], &[ir::Type::I64]);
    let [x] = caller.params();
    let mut pad = x;
    for _ in 0..7 {
        pad = caller.i64_add_imm(pad, 0);
    }
    let ten = caller.i64_const(10);
    let one = caller.i64_const(1);
    let twenty = caller.i64_const(20);
    let zero = caller.i64_const(0);
    let r1 = caller.call(add3, &[pad, ten, one], ir::Type::I64);
    let r2 = caller.call(add3, &[pad, twenty, zero], ir::Type::I64);
    let k = caller.i64_const(1000);
    let hi = caller.i64_mul(r1, k);
    let r = caller.i64_add(hi, r2);
    caller.ret(&[r]);
    m.add_function(caller);
    obsidian::opt::optimize_module(&mut m, obsidian::opt::OptLevel::Default);
    ir::verify_module(&m).expect("verifies");
    let caller = m.functions.iter().find(|f| f.name == "caller").unwrap();
    assert!(!format!("{caller}").contains("call @"), "add3 wasn't inlined");
    let compiled = codegen_aarch64::compile_function(target, caller);
    unsafe {
        let jit = JitBuffer::new(&compiled.code);
        let run: unsafe extern "C" fn(i64) -> i64 = core::mem::transmute(jit.ptr);
        // x = 5: add3(5, 10, 1) = 16, add3(5, 20, 0) = 25.
        assert_eq!(run(5), 16_025);
    }
}
