//! x86-64 programs compiled and run in-process with `obsidian-jit`, on any
//! x86-64 Unix host (Linux included).

#![cfg(all(target_arch = "x86_64", unix))]

use obsidian::ir;
use obsidian::jit::JitModule;

/// `dst[idx] = src[i]` the way an unoptimizing frontend writes it: every
/// operand lives in a stack slot and is loaded just before it's needed, so
/// the `PtrAdd` that forms `&dst[idx]` comes several instructions before the
/// store that uses it. The address's registers must survive those loads.
#[test]
fn ptr_add_survives_loads_before_its_store() {
    let target = ir::Target::x86_64_linux();
    let mut m = ir::Module::new("ptr_add_fold", target);

    let ptr = ir::Type::Ptr;
    let i64t = ir::Type::I64;
    let mut f = ir::Function::export("copy_byte", &[ptr, ptr, i64t, i64t], &[]);
    let [p_dst, p_src, p_i, p_idx] = f.params();
    let s_dst = f.stack_slot(8, 8);
    let s_src = f.stack_slot(8, 8);
    let s_i = f.stack_slot(8, 8);
    let s_idx = f.stack_slot(8, 8);
    f.ptr_store(s_dst, p_dst, 0);
    f.ptr_store(s_src, p_src, 0);
    f.i64_store(s_i, p_i, 0);
    f.i64_store(s_idx, p_idx, 0);

    let dst = f.ptr_load(s_dst, 0);
    let idx = f.i64_load(s_idx, 0);
    let at = f.ptr_add(dst, idx);
    let src = f.ptr_load(s_src, 0);
    let i = f.i64_load(s_i, 0);
    let from = f.ptr_add(src, i);
    let byte = f.i8_load(from, 0);
    f.i8_store(at, byte, 0);
    f.ret(&[]);
    m.add_function(f);

    let art = obsidian::compile_module_to_artifact(&m);
    let jit = JitModule::from_artifact(&art).expect("JIT load copy_byte");
    let copy_byte: extern "C" fn(*mut u8, *const u8, i64, i64) = unsafe {
        core::mem::transmute(jit.get_symbol_ptr("copy_byte").expect("copy_byte"))
    };

    let src = *b"hi there";
    let mut dst = [0u8; 16];
    for (k, _) in src.iter().enumerate() {
        copy_byte(dst.as_mut_ptr(), src.as_ptr(), k as i64, k as i64 + 4);
    }
    assert_eq!(&dst[4..12], b"hi there", "dst = {dst:?}");
}

/// A `PtrAdd` whose only uses are loads, stores and other `PtrAdd`s that fold
/// into loads and stores still has to be computed: those folded `PtrAdd`s
/// address memory from its register. The optimizer can leave such a
/// `PtrAdd` numbered after the ones built on it, as here.
#[test]
fn ptr_add_used_by_folded_ptr_adds_is_computed() {
    let target = ir::Target::x86_64_linux();
    let mut m = ir::Module::new("ptr_add_chain", target);

    // fn swap_fields(p: ptr) { let q = p + 8; let t = q[16]; q[16] = q[0]; q[0] = t; q[8] = 7 }
    let mut f = ir::Function::export("swap_fields", &[ir::Type::Ptr], &[]);
    let [p] = f.params();
    // `q16` and `q8` are made first, so they're numbered before `q`, then
    // pointed at `q` once it exists, and moved after it.
    let q16 = f.ptr_add_imm(p, 16);
    let q8 = f.ptr_add_imm(p, 8);
    let q = f.ptr_add_imm(p, 8);
    f.insts[q16.index()].args[0] = q.0;
    f.insts[q8.index()].args[0] = q.0;
    let insts = &mut f.blocks[0].insts;
    insts.retain(|&v| v != q);
    insts.insert(0, q);
    let t = f.i64_load(q16, 0);
    let first = f.i64_load(q, 0);
    f.i64_store(q16, first, 0);
    f.i64_store(q, t, 0);
    let seven = f.i64_const(7);
    f.i64_store(q8, seven, 0);
    f.ret(&[]);
    obsidian::opt::recompute_use_counts(&mut f);
    m.add_function(f);

    let art = obsidian::compile_module_to_artifact(&m);
    let jit = JitModule::from_artifact(&art).expect("JIT load swap_fields");
    let swap_fields: extern "C" fn(*mut i64) = unsafe {
        core::mem::transmute(jit.get_symbol_ptr("swap_fields").expect("swap_fields"))
    };

    let mut words = [0i64, 10, 20, 30, 40];
    swap_fields(words.as_mut_ptr());
    assert_eq!(words, [0, 30, 7, 10, 40]);
}
