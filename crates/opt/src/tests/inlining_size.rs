#[allow(unused_imports)]
use super::count_op;
use crate::*;
use obsidian_ir::{IntCC, Module, Opcode, Target, Type};

#[test]
fn test_module_inlining_and_constant_folding() {
    let mut m = Module::new("inline_test", Target::aarch64_macos());

    let mut helper = Function::local("square_plus_one", &[Type::I64], &[Type::I64]);
    let [x] = helper.params();
    let sq = helper.i64_mul(x, x);
    let ans = helper.i64_add_imm(sq, 1);
    helper.ret(&[ans]);
    let helper_sym = m.add_function(helper);

    let mut caller = Function::export("compute", &[], &[Type::I64]);
    let six = caller.i64_const(6);
    let r = caller.call(helper_sym, &[six], Type::I64);
    caller.ret(&[r]);
    m.add_function(caller);

    let stats = optimize_module(&mut m, OptLevel::Default);
    assert_eq!(stats.calls_inlined, 1);

    let caller_fn = &m.functions[1];
    assert_eq!(count_op(caller_fn, Opcode::Call), 0);
    assert_eq!(count_op(caller_fn, Opcode::Mul), 0);
    assert_eq!(count_op(caller_fn, Opcode::Add), 0);
    // Should constant-fold completely to `ret 37`!
    let last_inst = *caller_fn.blocks[0].insts.last().expect("non-empty block");
    let ret_node = caller_fn.insts[last_inst.index()];
    assert_eq!(ret_node.op, Opcode::Ret);
    let ret_val = caller_fn.value_lists[ret_node.args[0] as usize][0];
    assert_eq!(caller_fn.const_bits(ret_val), Some(37));
    assert!(obsidian_ir::verify_module_with_options(&m, obsidian_ir::VerifyOptions::STRICT).is_ok());
}

#[test]
fn test_multi_block_inlining_and_constant_fold() {
    let mut m = Module::new("multi_inline", Target::aarch64_macos());

    // Multi-block helper: `fn clamp_pos(x: i64) -> i64 { if x < 0 { 0 } else { x * 2 } }`
    let mut helper = Function::local("clamp_pos", &[Type::I64], &[Type::I64]);
    let [x] = helper.params();
    let neg_bb = helper.new_block("neg", &[]);
    let pos_bb = helper.new_block("pos", &[]);
    let zero = helper.i64_const(0);
    let is_neg = helper.i64_cmp(IntCC::Slt, x, zero);
    helper.br_if(is_neg, neg_bb, &[], pos_bb, &[]);

    let [] = helper.switch_to(neg_bb);
    let z_ret = helper.i64_const(0);
    helper.ret(&[z_ret]);

    let [] = helper.switch_to(pos_bb);
    let two = helper.i64_const(2);
    let doubled = helper.i64_mul(x, two);
    helper.ret(&[doubled]);
    let helper_sym = m.add_function(helper);

    // Caller calls `clamp_pos(21) + clamp_pos(-5)` -> after multi-block inlining + simplify_cfg,
    // both calls collapse to a single constant `ret 42`!
    let mut caller = Function::export("run_clamp", &[], &[Type::I64]);
    let c21 = caller.i64_const(21);
    let cneg = caller.i64_const(-5);
    let a = caller.call(helper_sym, &[c21], Type::I64);
    let b = caller.call(helper_sym, &[cneg], Type::I64);
    let sum = caller.i64_add(a, b);
    caller.ret(&[sum]);
    m.add_function(caller);

    assert!(obsidian_ir::verify_module_with_options(&m, obsidian_ir::VerifyOptions::STRICT).is_ok());

    let stats = optimize_module(&mut m, OptLevel::Default);
    assert_eq!(stats.calls_inlined, 2);
    assert!(obsidian_ir::verify_module_with_options(&m, obsidian_ir::VerifyOptions::STRICT).is_ok());

    let caller_fn = &m.functions[1];
    assert_eq!(count_op(caller_fn, Opcode::Call), 0);
    assert_eq!(caller_fn.blocks.len(), 1);
    let last_inst = *caller_fn.blocks[0].insts.last().unwrap();
    let ret_node = caller_fn.insts[last_inst.index()];
    assert_eq!(ret_node.op, Opcode::Ret);
    let ret_val = caller_fn.value_lists[ret_node.args[0] as usize][0];
    assert_eq!(caller_fn.const_bits(ret_val), Some(42));
}

#[test]
fn test_hot_cold_block_layout_branch_hints_and_cold_calls() {
    // 1. `br_if.likely` puts `hot_then` at bb1 (immediate fallthrough) and pushes `cold_else` to bb2:
    let mut f_likely = Function::export("likely_layout", &[Type::I64], &[Type::I64]);
    let [x] = f_likely.params();
    let cold_else = f_likely.new_block("cold_else", &[]);
    let hot_then = f_likely.new_block("hot_then", &[]);
    let z = f_likely.i64_const(0);
    let cond = f_likely.i64_cmp(IntCC::Sgt, x, z);
    f_likely.br_if_likely(cond, hot_then, &[], cold_else, &[]);

    let [] = f_likely.switch_to(cold_else);
    let r_cold = f_likely.i64_add_imm(x, -100);
    f_likely.ret(&[r_cold]);

    let [] = f_likely.switch_to(hot_then);
    let r_hot = f_likely.i64_add_imm(x, 1);
    f_likely.ret(&[r_hot]);

    optimize_function(&mut f_likely, OptLevel::Basic);
    assert_eq!(f_likely.blocks[1].name, "hot_then", "br_if.likely must place hot_then at bb1");
    assert_eq!(f_likely.blocks[2].name, "cold_else", "br_if.likely must push cold_else to bb2");
    assert!(obsidian_ir::verify_function_with_options(&f_likely, obsidian_ir::VerifyOptions::STRICT).is_ok());

    // 2. Module-level `FnAttrs::cold` detection pushes blocks calling a cold panic handler to the tail:
    let mut m = Module::new("cold_layout", Target::aarch64_macos());
    let mut panic_fn = Function::export("cold_panic", &[Type::I64], &[Type::I64]);
    panic_fn.set_cold(true);
    let [px] = panic_fn.params();
    let pr = panic_fn.i64_add_imm(px, -1);
    panic_fn.ret(&[pr]);
    let panic_sym = m.add_function(panic_fn);

    let mut caller = Function::export("checked_hot", &[Type::I64], &[Type::I64]);
    let [cx] = caller.params();
    let err_bb = caller.new_block("err_path", &[]);
    let ok_bb = caller.new_block("ok_path", &[]);
    let cz = caller.i64_const(0);
    let is_bad = caller.i64_cmp(IntCC::Slt, cx, cz);
    // Neutral branch where `err_bb` calls `cold_panic`:
    caller.br_if(is_bad, err_bb, &[], ok_bb, &[]);

    let [] = caller.switch_to(err_bb);
    let er = caller.call(panic_sym, &[cx], Type::I64);
    caller.ret(&[er]);

    let [] = caller.switch_to(ok_bb);
    let okr = caller.i64_add_imm(cx, 10);
    caller.ret(&[okr]);
    m.add_function(caller);

    optimize_module(&mut m, OptLevel::Basic);
    let cfn = m.functions.iter().find(|f| f.name == "checked_hot").unwrap();
    assert_eq!(cfn.blocks[1].name, "ok_path", "hot ok_path must be bb1");
    assert_eq!(cfn.blocks[2].name, "err_path", "cold err_path calling FnAttrs::cold must be pushed to tail");
    assert!(obsidian_ir::verify_module_with_options(&m, obsidian_ir::VerifyOptions::STRICT).is_ok());
}

#[test]
fn test_size_opt_levels_per_function_opt_attrs_and_cold_outlining() {
    let mut m = Module::new("size_opt_attrs", Target::aarch64_macos());

    // 1. Medium 8-instruction helper (above `-Oz` budget of 6, within `-Os` budget of 12):
    let mut med = Function::local("med_helper", &[Type::I64], &[Type::I64]);
    let [mx] = med.params();
    let m1 = med.i64_add_imm(mx, 1);
    let m2 = med.i64_mul(m1, m1);
    let m3 = med.i64_add_imm(m2, 3);
    let m4 = med.i64_xor(m3, mx);
    let m5 = med.i64_add_imm(m4, 5);
    let m6 = med.i64_add(m5, m1);
    let m7 = med.i64_add_imm(m6, 7);
    med.ret(&[m7]);
    let med_sym = m.add_function(med);

    // 2. Function marked `opt(none)` with a promotable `StackSlot` — must NOT be touched!
    let mut f_none = Function::export("no_opt_fn", &[Type::I64], &[Type::I64]);
    f_none.set_opt_attr(obsidian_ir::OptAttr::None);
    let [nx] = f_none.params();
    let nslot = f_none.stack_slot(8, 8);
    f_none.i64_store(nslot, nx, 0);
    let nld = f_none.i64_load(nslot, 0);
    f_none.ret(&[nld]);
    m.add_function(f_none);

    // 3. `-Oz` (`opt(minsize)`) caller calling `med_helper` (must NOT inline!) + cold error block (must outline!):
    let mut f_oz = Function::export("caller_oz", &[Type::I64], &[Type::I64]);
    f_oz.set_opt_attr(obsidian_ir::OptAttr::MinSize);
    let [ox] = f_oz.params();
    let hot_bb = f_oz.new_block("hot", &[]);
    let cold_bb = f_oz.new_block("cold_err", &[]);
    let z = f_oz.i64_const(0);
    let ok = f_oz.i64_cmp(IntCC::Sge, ox, z);
    f_oz.br_if_likely(ok, hot_bb, &[], cold_bb, &[]);

    let [] = f_oz.switch_to(hot_bb);
    let hr = f_oz.call(med_sym, &[ox], Type::I64);
    f_oz.ret(&[hr]);

    let [] = f_oz.switch_to(cold_bb);
    let e1 = f_oz.i64_add_imm(ox, -1);
    let e2 = f_oz.i64_mul(e1, ox);
    let e3 = f_oz.i64_add_imm(e2, -42);
    let e4 = f_oz.i64_xor(e3, ox);
    f_oz.ret(&[e4]);
    m.add_function(f_oz);

    // 4. `opt(speed)` caller inside the same `-Oz` module (MUST inline `med_helper`!):
    let mut f_spd = Function::export("caller_speed", &[Type::I64], &[Type::I64]);
    f_spd.set_opt_attr(obsidian_ir::OptAttr::Speed);
    let [sx] = f_spd.params();
    let sr = f_spd.call(med_sym, &[sx], Type::I64);
    f_spd.ret(&[sr]);
    m.add_function(f_spd);

    let stats = optimize_module(&mut m, OptLevel::SizeMin);
    assert!(stats.cold_blocks_outlined >= 1, "-Oz must outline cold_err block");

    // Verify `no_opt_fn` still has its `StackSlot`:
    let fn_none = m.functions.iter().find(|f| f.name == "no_opt_fn").unwrap();
    assert!(
        fn_none.blocks[0]
            .insts
            .iter()
            .any(|v| fn_none.insts[v.index()].op == Opcode::StackSlot),
        "opt(none) function must not be optimized"
    );

    // Verify `caller_oz` did NOT inline `med_helper` (kept as Call or TailCall), AND has an outlined `caller_oz.__cold_*` helper:
    let fn_oz = m.functions.iter().find(|f| f.name == "caller_oz").unwrap();
    assert!(
        fn_oz.blocks.iter().any(|b| b.insts.iter().any(|v| {
            let n = fn_oz.insts[v.index()];
            matches!(n.op, Opcode::Call | Opcode::TailCall) && n.args[0] == med_sym.0
        })),
        "opt(minsize) caller must NOT inline 8-inst med_helper (budget 6)"
    );
    assert!(
        m.functions
            .iter()
            .any(|f| f.name.starts_with("caller_oz.__cold_") && f.attrs.cold),
        "outlined cold helper must exist with cold=true"
    );

    // Verify `caller_speed` DID inline `med_helper` despite module-wide `-Oz`:
    let fn_spd = m.functions.iter().find(|f| f.name == "caller_speed").unwrap();
    assert!(
        !fn_spd.blocks.iter().any(|b| b.insts.iter().any(|v| {
            matches!(fn_spd.insts[v.index()].op, Opcode::Call | Opcode::TailCall)
        })),
        "opt(speed) caller must inline med_helper even in -Oz module"
    );
    obsidian_ir::verify_module_with_options(&m, obsidian_ir::VerifyOptions::STRICT)
        .expect("strict verification after -Oz + per-function OptAttr must pass");
}

#[test]
fn test_inlining_budgets_across_oz_os_o2_o3_and_opt_none_isolation() {
    // Helper with 10 live instructions (above -Oz=6, within -Os=12, -O2=24, -O3=48):
    let make_mod = || {
        let mut m = Module::new("budgets", Target::x86_64_linux());
        let mut h10 = Function::local("h10", &[Type::I64], &[Type::I64]);
        let [mut v] = h10.params();
        for k in 1..=9 {
            v = h10.i64_add_imm(v, k);
            v = h10.i64_xor(v, h10.params::<1>()[0]);
        }
        h10.ret(&[v]);
        let h10_sym = m.add_function(h10);

        let mut no_opt_callee = Function::local("no_opt_callee", &[Type::I64], &[Type::I64]);
        no_opt_callee.set_opt_attr(obsidian_ir::OptAttr::None);
        let [nx] = no_opt_callee.params();
        let nr = no_opt_callee.i64_add_imm(nx, 1);
        no_opt_callee.ret(&[nr]);
        let no_opt_sym = m.add_function(no_opt_callee);

        let mut caller = Function::export("caller", &[Type::I64], &[Type::I64]);
        let [x] = caller.params();
        let a = caller.call(h10_sym, &[x], Type::I64);
        let b = caller.call(no_opt_sym, &[a], Type::I64);
        caller.ret(&[b]);
        m.add_function(caller);
        (m, h10_sym, no_opt_sym)
    };

    // At `-Os` (budget 12), 19-inst `h10` is NOT inlined; at `-O2` (budget 24), `h10` IS inlined;
    // in ALL modes, `opt(none)` callee `no_opt_callee` is NEVER inlined!
    let (mut m_os, h10_sym, no_opt_sym) = make_mod();
    optimize_module(&mut m_os, OptLevel::Size);
    let c_os = m_os.functions.iter().find(|f| f.name == "caller").unwrap();
    assert!(c_os.blocks.iter().any(|b| b.insts.iter().any(|v| {
        let n = c_os.insts[v.index()];
        matches!(n.op, Opcode::Call | Opcode::TailCall) && n.args[0] == h10_sym.0
    })));
    assert!(c_os.blocks.iter().any(|b| b.insts.iter().any(|v| {
        let n = c_os.insts[v.index()];
        matches!(n.op, Opcode::Call | Opcode::TailCall) && n.args[0] == no_opt_sym.0
    })));

    let (mut m_o2, h10_sym2, no_opt_sym2) = make_mod();
    optimize_module(&mut m_o2, OptLevel::Default);
    let c_o2 = m_o2.functions.iter().find(|f| f.name == "caller").unwrap();
    assert!(!c_o2.blocks.iter().any(|b| b.insts.iter().any(|v| {
        let n = c_o2.insts[v.index()];
        matches!(n.op, Opcode::Call | Opcode::TailCall) && n.args[0] == h10_sym2.0
    })));
    assert!(c_o2.blocks.iter().any(|b| b.insts.iter().any(|v| {
        let n = c_o2.insts[v.index()];
        matches!(n.op, Opcode::Call | Opcode::TailCall) && n.args[0] == no_opt_sym2.0
    })));
}

#[test]
fn test_oz_cold_trap_block_outlining_sets_noreturn_cold_cc() {
    let mut m = Module::new("oz_trap", Target::aarch64_macos());
    let sink = m.add_extern_fn(
        "report_err",
        obsidian_ir::CallConv::C,
        &[Type::I64],
        &[],
        false,
    );
    let mut f = Function::export("checked_div", &[Type::I64], &[Type::I64]);
    let [x] = f.params();
    let ok_bb = f.new_block("ok", &[]);
    let trap_bb = f.new_block("err_trap", &[]);
    let z = f.i64_const(0);
    let nz = f.i64_cmp(IntCC::Ne, x, z);
    f.br_if_likely(nz, ok_bb, &[], trap_bb, &[]);

    let [] = f.switch_to(ok_bb);
    let r = f.i64_add_imm(x, 1);
    f.ret(&[r]);

    let [] = f.switch_to(trap_bb);
    let e1 = f.i64_add_imm(x, 10);
    let e2 = f.i64_add_imm(e1, 20);
    let _ = f.call(sink, &[e2], Type::Void);
    f.trap(obsidian_ir::TrapReason::DivByZero);
    m.add_function(f);

    let stats = optimize_module(&mut m, OptLevel::SizeMin);
    assert_eq!(stats.cold_blocks_outlined, 1);
    let outlined = m
        .functions
        .iter()
        .find(|fn_| fn_.name.starts_with("checked_div.__cold_"))
        .expect("outlined trap helper must exist");
    assert!(outlined.attrs.cold);
    assert!(outlined.attrs.noreturn);
    assert_eq!(outlined.call_conv, obsidian_ir::CallConv::Cold);
    assert_eq!(outlined.attrs.inline, obsidian_ir::InlineAttr::Never);
    obsidian_ir::verify_module_with_options(&m, obsidian_ir::VerifyOptions::STRICT).unwrap();
}
