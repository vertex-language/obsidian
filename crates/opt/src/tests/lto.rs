#[allow(unused_imports)]
use super::count_op;
use crate::*;
use obsidian_ir::{IntCC, Module, Opcode, Target, Type};

#[test]
fn test_lto_merge_internal_rename_devirt_ipsccp_inline_and_dead_prune() {
    // Module A: defines colliding `local @helper`, `export @vmethod`, read-only `global @VTABLE`,
    // `export @const_scale`, and an unreachable `local @dead_unused`:
    let mut mod_a = Module::new("mod_a", Target::aarch64_macos());

    let mut helper_a = Function::local("helper", &[Type::I64], &[Type::I64]);
    let [ha] = helper_a.params();
    let ha_r = helper_a.i64_add_imm(ha, 100);
    helper_a.ret(&[ha_r]);
    let _ha_sym = mod_a.add_function(helper_a);

    let mut vmethod = Function::export("vmethod", &[Type::I64], &[Type::I64]);
    let [vx] = vmethod.params();
    let c3 = vmethod.i64_const(3);
    let mul = vmethod.i64_mul(vx, c3);
    let res = vmethod.i64_add_imm(mul, 7);
    vmethod.ret(&[res]);
    let vm_sym = mod_a.add_function(vmethod);

    let _vtable_sym = mod_a.add_global_bytes_with_linkage(
        "VTABLE",
        &[0u8; 8],
        8,
        &[obsidian_ir::DataReloc {
            offset: 0,
            sym: vm_sym,
            addend: 0,
        }],
        obsidian_ir::Linkage::Export,
        true,
    );

    // `const_scale(flag)`: if flag == 1 returns 10, else returns 99.
    // Once internalized + IPSCCP sees all callers pass `1`, it folds to constant `10`!
    let mut cscale = Function::export("const_scale", &[Type::I64], &[Type::I64]);
    let [flag] = cscale.params();
    let c1 = cscale.i64_const(1);
    let eq1 = cscale.i64_cmp(IntCC::Eq, flag, c1);
    let t_bb = cscale.new_block("is_one", &[]);
    let e_bb = cscale.new_block("other", &[]);
    cscale.br_if(eq1, t_bb, &[], e_bb, &[]);
    let [] = cscale.switch_to(t_bb);
    let r10 = cscale.i64_const(10);
    cscale.ret(&[r10]);
    let [] = cscale.switch_to(e_bb);
    let r99 = cscale.i64_const(99);
    cscale.ret(&[r99]);
    mod_a.add_function(cscale);

    let mut dead_fn = Function::local("dead_unused", &[], &[Type::I64]);
    let dz = dead_fn.i64_const(0);
    dead_fn.ret(&[dz]);
    mod_a.add_function(dead_fn);

    // Module B: defines its own colliding `local @helper`, imports `@VTABLE` and `@const_scale`,
    // and defines `export @entry(x)`:
    let mut mod_b = Module::new("mod_b", Target::aarch64_macos());
    let mut helper_b = Function::local("helper", &[Type::I64], &[Type::I64]);
    let [hb] = helper_b.params();
    let hb_r = helper_b.i64_add_imm(hb, 1);
    helper_b.ret(&[hb_r]);
    let hb_sym = mod_b.add_function(helper_b);

    let ext_vtable = mod_b.declare_static("VTABLE", 8);
    let ext_cscale = mod_b.add_extern_fn(
        "const_scale",
        obsidian_ir::CallConv::Fast,
        &[Type::I64],
        &[Type::I64],
        false,
    );

    let mut entry = Function::export("entry", &[Type::I64], &[Type::I64]);
    let [x] = entry.params();
    let vt_ptr = entry.ptr_sym(ext_vtable, 0);
    let fn_ptr = entry.load(Type::Ptr, vt_ptr, 0);
    let v_res = entry.call_indirect(fn_ptr, &[x], Type::I64);
    let one = entry.i64_const(1);
    let sc = entry.call(ext_cscale, &[one], Type::I64);
    let h = entry.call(hb_sym, &[v_res], Type::I64);
    let total = entry.i64_add(h, sc);
    entry.ret(&[total]);
    mod_b.add_function(entry);

    // Round-trip both modules through `.obsbc` binary bitcode before LTO merge:
    let bc_a = obsidian_ir::encode_bitcode(&mod_a);
    let bc_b = obsidian_ir::encode_bitcode(&mod_b);
    let dec_a = obsidian_ir::decode_bitcode(&bc_a).expect("decode mod_a");
    let dec_b = obsidian_ir::decode_bitcode(&bc_b).expect("decode mod_b");

    let mut merged = merge_ir_modules("lto_linked", &[&dec_a, &dec_b]).expect("merge_ir_modules");
    obsidian_ir::verify_module_with_options(&merged, obsidian_ir::VerifyOptions::STRICT)
        .expect("merged IR must pass strict verify");
    // Both colliding `local @helper` symbols must coexist with distinct names before pruning:
    assert_eq!(
        merged
            .functions
            .iter()
            .filter(|f| f.name == "helper" || f.name.starts_with("helper.__lto_"))
            .count(),
        2
    );

    let stats = optimize_lto(
        &mut merged,
        &LtoConfig {
            opt_level: OptLevel::Default,
            exported_roots: alloc::vec![alloc::string::String::from("entry")],
            internalize: true,
        },
    );
    assert!(stats.symbols_internalized >= 2, "non-root exports must be internalized");
    assert_eq!(stats.calls_devirtualized, 1, "vtable CallIndirect must be devirtualized");
    assert!(stats.ipsccp_propagated >= 1, "const_scale(1) must be IPSCCP-propagated");
    assert!(stats.symbols_pruned >= 4, "unreachable/inlined symbols must be pruned");
    assert_eq!(merged.functions.len(), 1, "only `entry` should survive after LTO");
    assert_eq!(merged.functions[0].name, "entry");
    let has_any_call = merged.functions[0].blocks.iter().any(|b| {
        b.insts.iter().any(|v| {
            matches!(
                merged.functions[0].insts[v.index()].op,
                Opcode::Call | Opcode::CallIndirect
            )
        })
    });
    assert!(!has_any_call, "`entry` should have all calls devirtualized, folded, and inlined");
    obsidian_ir::verify_module_with_options(&merged, obsidian_ir::VerifyOptions::STRICT)
        .expect("post-LTO module must pass strict verify");
}

#[test]
fn test_lto_merge_errors_empty_incompatible_target_and_duplicate_strong() {
    assert_eq!(merge_ir_modules("empty", &[]), Err(LtoError::EmptyInput));

    let m_arm = Module::new("a", Target::aarch64_macos());
    let m_x86 = Module::new("b", Target::x86_64_linux());
    assert!(matches!(
        merge_ir_modules("bad_target", &[&m_arm, &m_x86]),
        Err(LtoError::IncompatibleTarget { module_index: 1, .. })
    ));

    let mut m1 = Module::new("m1", Target::x86_64_linux());
    let mut f1 = Function::export("clash", &[], &[]);
    f1.ret(&[]);
    m1.add_function(f1);

    let mut m2 = Module::new("m2", Target::x86_64_linux());
    let mut f2 = Function::export("clash", &[], &[]);
    f2.ret(&[]);
    m2.add_function(f2);

    assert_eq!(
        merge_ir_modules("dup", &[&m1, &m2]),
        Err(LtoError::DuplicateSymbol(alloc::string::String::from("clash")))
    );
}

#[test]
fn test_lto_weak_deduplication_and_strong_override() {
    let mut m_weak1 = Module::new("w1", Target::x86_64_linux());
    let mut fw1 = Function::new("shared_fn", obsidian_ir::Linkage::Weak, &[], &[Type::I64]);
    let c1 = fw1.i64_const(11);
    fw1.ret(&[c1]);
    m_weak1.add_function(fw1);

    let mut m_weak2 = Module::new("w2", Target::x86_64_linux());
    let mut fw2 = Function::new("shared_fn", obsidian_ir::Linkage::Weak, &[], &[Type::I64]);
    let c2 = fw2.i64_const(22);
    fw2.ret(&[c2]);
    m_weak2.add_function(fw2);

    // Weak + Weak -> first weak wins (returns 11):
    let merged_ww = merge_ir_modules("ww", &[&m_weak1, &m_weak2]).unwrap();
    assert_eq!(merged_ww.functions.len(), 1);
    assert_eq!(merged_ww.functions[0].const_bits(merged_ww.functions[0].blocks[0].insts[0]), Some(11));

    // Weak + Strong -> Strong overrides Weak (returns 99):
    let mut m_strong = Module::new("strong", Target::x86_64_linux());
    let mut fs = Function::export("shared_fn", &[], &[Type::I64]);
    let c99 = fs.i64_const(99);
    fs.ret(&[c99]);
    m_strong.add_function(fs);

    let merged_ws = merge_ir_modules("ws", &[&m_weak1, &m_strong]).unwrap();
    assert_eq!(merged_ws.functions.len(), 1);
    assert_eq!(merged_ws.functions[0].linkage, obsidian_ir::Linkage::Export);
    assert_eq!(merged_ws.functions[0].const_bits(merged_ws.functions[0].blocks[0].insts[0]), Some(99));
}

#[test]
fn test_lto_devirt_multi_slot_vtable_tailcall_and_call_unwind() {
    let mut m = Module::new("multi_devirt", Target::x86_64_linux());

    let mut target_a = Function::local("slot0_fn", &[Type::I64], &[Type::I64]);
    let [a] = target_a.params();
    let ra = target_a.i64_add_imm(a, 1);
    target_a.ret(&[ra]);
    let sym_a = m.add_function(target_a);

    let mut target_b = Function::local("slot1_fn", &[Type::I64], &[Type::I64]);
    let [b] = target_b.params();
    let rb = target_b.i64_add_imm(b, 2);
    target_b.ret(&[rb]);
    let sym_b = m.add_function(target_b);

    let vtable = m.add_const_with_relocs(
        "MULTI_VT",
        &[0u8; 16],
        8,
        &[
            obsidian_ir::DataReloc { offset: 0, sym: sym_a, addend: 0 },
            obsidian_ir::DataReloc { offset: 8, sym: sym_b, addend: 0 },
        ],
    );

    // Caller 1: `TailCallIndirect` through slot 1 (`offset = 8`):
    let mut f_tc = Function::export("tc_caller", &[Type::I64], &[Type::I64]);
    let [x] = f_tc.params();
    let vt = f_tc.ptr_sym(vtable, 0);
    let slot1_ptr = f_tc.ptr_add_imm(vt, 8);
    let fp1 = f_tc.load(Type::Ptr, slot1_ptr, 0);
    f_tc.tail_call_indirect(fp1, &[x]);
    m.add_function(f_tc);

    // Caller 2: `CallIndirectUnwind` through slot 0 (`offset = 0`):
    let mut f_uw = Function::export("uw_caller", &[Type::I64], &[Type::I64]);
    let [y] = f_uw.params();
    let norm = f_uw.new_block("norm", &[]);
    let lpad = f_uw.new_block("lpad", &[Type::Ptr]);
    let vt2 = f_uw.ptr_sym(vtable, 0);
    let fp0 = f_uw.load(Type::Ptr, vt2, 0);
    let cu_res = f_uw.call_indirect_unwind(fp0, &[y], Type::I64, norm, &[], lpad, &[vt2]);
    let [] = f_uw.switch_to(norm);
    f_uw.ret(&[cu_res]);
    let [exc] = f_uw.switch_to(lpad);
    f_uw.resume_unwind(exc);
    m.add_function(f_uw);

    let devirt = devirtualize_vtable_calls(&mut m);
    assert_eq!(devirt, 2, "both TailCallIndirect and CallIndirectUnwind must devirtualize");

    let fn_tc = m.functions.iter().find(|f| f.name == "tc_caller").unwrap();
    assert_eq!(count_op(fn_tc, Opcode::TailCall), 1);
    assert_eq!(count_op(fn_tc, Opcode::TailCallIndirect), 0);

    let fn_uw = m.functions.iter().find(|f| f.name == "uw_caller").unwrap();
    assert!(fn_uw.call_unwinds[0].callee_ptr.is_none());
    assert_eq!(fn_uw.call_unwinds[0].sym, sym_a);
    obsidian_ir::verify_module_with_options(&m, obsidian_ir::VerifyOptions::STRICT).unwrap();
}

#[test]
fn test_lto_ipsccp_preserves_impure_call_and_prune_keeps_used_and_global_asm_roots() {
    let mut m = Module::new("impure_and_roots", Target::x86_64_linux());
    let g_side = m.add_global_i64("SIDE_EFFECT", 0, 8);
    // Mark a local constant `used = true` so `prune_dead_symbols` must keep it:
    let used_c = m.add_const("USED_METADATA", b"keep-me", 1);
    if let obsidian_ir::SymKind::Const(ci) = m.symbols[used_c.index()].1 {
        m.consts[ci].attrs.used = true;
    }
    // Reference a local helper from `global_asm`:
    let mut asm_target = Function::local("asm_kept_fn", &[], &[]);
    asm_target.ret(&[]);
    m.add_function(asm_target);
    m.add_global_asm(".text\ncall asm_kept_fn\n");

    // Impure function that stores to `SIDE_EFFECT` AND always returns constant `42`:
    let mut impure = Function::local("impure_const42", &[Type::I64], &[Type::I64]);
    let [v] = impure.params();
    let gp = impure.ptr_sym(g_side, 0);
    impure.i64_store(gp, v, 0);
    let c42 = impure.i64_const(42);
    impure.ret(&[c42]);
    let imp_sym = m.add_function(impure);

    let mut caller = Function::export("main_entry", &[Type::I64], &[Type::I64]);
    let [x] = caller.params();
    let r = caller.call(imp_sym, &[x], Type::I64);
    let out = caller.i64_add_imm(r, 8);
    caller.ret(&[out]);
    m.add_function(caller);

    let prop = interprocedural_sccp(&mut m);
    assert!(prop >= 1, "IPSCCP must fold return of impure_const42");
    // The call to `impure_const42` MUST still be present for its side effect, while return folds to 50!
    let main_fn = m.functions.iter().find(|f| f.name == "main_entry").unwrap();
    assert_eq!(count_op(main_fn, Opcode::Call), 1, "side-effecting call must NOT be deleted");
    let ret_val = main_fn.value_lists[main_fn.insts[main_fn.blocks[0].insts.last().unwrap().index()].args[0] as usize][0];
    assert_eq!(main_fn.const_bits(ret_val), Some(50));

    let _ = prune_dead_symbols(&mut m, &[]);
    assert!(m.find_symbol("USED_METADATA").is_some(), "#[used] const must survive pruning");
    assert!(m.find_symbol("asm_kept_fn").is_some(), "global_asm-referenced fn must survive pruning");
    obsidian_ir::verify_module_with_options(&m, obsidian_ir::VerifyOptions::STRICT).unwrap();
}
