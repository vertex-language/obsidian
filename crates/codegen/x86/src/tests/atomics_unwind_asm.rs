#[allow(unused_imports)]
use crate::{compile_function, compile_module};
use obsidian_ir as ir;

#[test]
fn test_x86_atomics_fences_memfill_memmove_and_bitops() {
    let target = ir::Target::x86_64_linux();
    let mut f = ir::Function::export(
        "x86_atomics_and_bits",
        &[ir::Type::Ptr, ir::Type::Ptr, ir::Type::I64, ir::Type::I32],
        &[ir::Type::I64],
    );
    let [p1, p2, n, x32] = f.params();
    let byte_a = f.i8_const(0x55);
    f.mem_fill(p1, byte_a, n);
    f.mem_move(p2, p1, n);
    f.mem_fence(ir::MemOrder::SeqCst);
    f.spin_hint();
    let c1 = f.i64_const(1);
    let c2 = f.i64_const(2);
    f.atomic_store(ir::Type::I64, ir::MemOrder::SeqCst, p1, c1);
    let ld = f.atomic_load(ir::Type::I64, ir::MemOrder::Acquire, p1);
    let r_add = f.atomic_rmw(ir::Type::I64, ir::AtomicRmwOp::Add, ir::MemOrder::AcqRel, p1, c2);
    let r_or = f.atomic_rmw(ir::Type::I64, ir::AtomicRmwOp::Or, ir::MemOrder::AcqRel, p1, c1);
    let r_max = f.atomic_rmw(ir::Type::I64, ir::AtomicRmwOp::MaxS, ir::MemOrder::AcqRel, p1, n);
    let (cas_old, cas_ok) = f.atomic_cas(ir::Type::I64, ir::MemOrder::SeqCst, p1, c1, c2);
    let ok64 = f.ext_u(ir::Type::I64, cas_ok);

    let c3 = f.i32_const(3);
    let rl = f.rotl(ir::Type::I32, x32, c3);
    let rr = f.rotr(ir::Type::I32, rl, c3);
    let cl = f.clz(ir::Type::I32, rr);
    let ct = f.ctz(ir::Type::I32, cl);
    let pp = f.popcnt(ir::Type::I32, ct);
    let bs = f.byte_swap(ir::Type::I32, pp);
    let br = f.bit_reverse(ir::Type::I32, bs);
    let br64 = f.ext_u(ir::Type::I64, br);

    let s1 = f.i64_add(ld, r_add);
    let s2 = f.i64_add(r_or, r_max);
    let s3 = f.i64_add(cas_old, ok64);
    let s4 = f.i64_add(s1, s2);
    let s5 = f.i64_add(s3, br64);
    let out = f.i64_add(s4, s5);
    f.ret(&[out]);

    let compiled = compile_function(target, &f);
    // Verify LOCK prefix (0xF0), MFENCE (0F AE F0), and PAUSE (F3 90) are present in machine code:
    assert!(compiled.code.windows(3).any(|w| w == [0x0F, 0xAE, 0xF0]));
    assert!(compiled.code.windows(2).any(|w| w == [0xF3, 0x90]));
    assert!(compiled.code.contains(&0xF0));
}

#[test]
fn test_x86_unwind_indirect_pair_and_128bit_atomics() {
    let mut m = ir::Module::new("x86_unwind_and_atomic128", ir::Target::x86_64_linux());

    // Pair-returning callee: `(i64, f64) -> (i64, f64)`
    let mut callee = ir::Function::export(
        "pair_callee",
        &[ir::Type::I64, ir::Type::F64],
        &[ir::Type::I64, ir::Type::F64],
    );
    let [a, b] = callee.params();
    let a2 = callee.i64_add_imm(a, 5);
    callee.ret(&[a2, b]);
    let sym_callee = m.add_function(callee);

    // Caller using both direct `call_unwind_pair` and indirect `call_indirect_unwind_pair`:
    let mut caller = ir::Function::export(
        "unwind_pair_caller",
        &[ir::Type::I64, ir::Type::F64],
        &[ir::Type::I64],
    );
    let [x, y] = caller.params();
    let bb_cont1 = caller.new_block("cont1", &[]);
    let bb_cont2 = caller.new_block("cont2", &[]);
    let bb_lp = caller.new_block("lpad", &[]);
    let (r0, r1) = caller.call_unwind_pair(
        sym_callee,
        &[x, y],
        ir::Type::I64,
        ir::Type::F64,
        bb_cont1,
        &[],
        bb_lp,
        &[],
    );
    caller.switch_to_block(bb_cont1);
    let fn_ptr = caller.ptr_sym(sym_callee, 0);
    let (r2, _r3) = caller.call_indirect_unwind_pair(
        fn_ptr,
        &[r0, r1],
        ir::Type::I64,
        ir::Type::F64,
        bb_cont2,
        &[],
        bb_lp,
        &[],
    );
    caller.switch_to_block(bb_cont2);
    caller.ret(&[r2]);
    caller.switch_to_block(bb_lp);
    let zero = caller.i64_const(0);
    caller.ret(&[zero]);
    m.add_function(caller);

    // Function exercising all 128-bit atomic ops (`AtomicLoad`, `AtomicStore`, `AtomicCas`, `AtomicRmw`):
    let mut a128 = ir::Function::export(
        "atomic128_x86",
        &[ir::Type::Ptr, ir::Type::I128, ir::Type::I128],
        &[ir::Type::I128],
    );
    let [ptr, exp, des] = a128.params();
    a128.i128_atomic_store(ir::MemOrder::SeqCst, ptr, exp);
    let ld = a128.i128_atomic_load(ir::MemOrder::Acquire, ptr);
    let (old_cas, _ok) = a128.i128_atomic_cas(ir::MemOrder::SeqCst, ptr, ld, des);
    let r_add = a128.i128_atomic_rmw(ir::AtomicRmwOp::Add, ir::MemOrder::SeqCst, ptr, old_cas);
    let r_sub = a128.i128_atomic_rmw(ir::AtomicRmwOp::Sub, ir::MemOrder::SeqCst, ptr, exp);
    let r_max = a128.i128_atomic_rmw(ir::AtomicRmwOp::MaxS, ir::MemOrder::SeqCst, ptr, des);
    let r_min = a128.i128_atomic_rmw(ir::AtomicRmwOp::MinU, ir::MemOrder::SeqCst, ptr, r_add);
    let combined = a128.i128_xor(r_sub, r_max);
    let out = a128.i128_add(combined, r_min);
    a128.ret(&[out]);
    m.add_function(a128);

    let printed = alloc::format!("{m}");
    let reparsed = ir::parse_module(&printed).expect("round-trip unwind + atomic128 IR");
    ir::verify_module_with_options(&reparsed, ir::VerifyOptions::STRICT)
        .expect("strict verify unwind + atomic128 IR");
    let art = compile_module(&reparsed);
    let unwind_rec = art
        .unwind_records
        .iter()
        .find(|u| art.symbols[u.func_sym.index()].name == "unwind_pair_caller")
        .unwrap();
    assert_eq!(unwind_rec.call_sites.len(), 2, "must record both direct and indirect CallUnwind sites");
    // `LOCK CMPXCHG16B [r10]` encodes as `F0 49 0F C7 0A`:
    assert!(
        art.text.windows(5).any(|w| w == [0xF0, 0x49, 0x0F, 0xC7, 0x0A]),
        "x86-64 128-bit atomics must emit `LOCK CMPXCHG16B [r10]`"
    );
}

#[test]
fn test_x86_inline_asm_global_asm_and_roundtrip() {
    let mut m = ir::Module::new("x86_asm_mod", ir::Target::x86_64_linux());
    m.add_global_asm(
        ".globl x86_global_add\n\
         x86_global_add:\n\
             mov rax, rdi\n\
             add rax, rsi\n\
             ret\n",
    );

    let mut f = ir::Function::export(
        "x86_inline_demo",
        &[ir::Type::I64, ir::Type::I64],
        &[ir::Type::I64],
    );
    let [a, b] = f.params();
    // Intel syntax inline asm with early-clobber out, inout, const, explicit reg, and clobber_abi:
    let outs = f.inline_asm(ir::InlineAsmData {
        template: alloc::string::String::from(
            "mov {0}, {1}; add {0}, {2}; add {0}, {3}; nop",
        ),
        operands: alloc::vec![
            ir::AsmOperand::Out {
                reg: ir::AsmRegSpec::Reg,
                ty: ir::Type::I64,
                late: false,
            },
            ir::AsmOperand::In {
                reg: ir::AsmRegSpec::Reg,
                val: a,
            },
            ir::AsmOperand::In {
                reg: ir::AsmRegSpec::Explicit(alloc::string::String::from("rcx")),
                val: b,
            },
            ir::AsmOperand::Const(7),
        ],
        clobbers: alloc::vec![alloc::string::String::from("r11")],
        clobber_abi: Some(ir::CallConv::C),
        options: ir::AsmOptions::NOMEM,
    });
    // AT&T syntax inline asm (`att_syntax`):
    let outs2 = f.inline_asm(ir::InlineAsmData {
        template: alloc::string::String::from("addq $3, {0}"),
        operands: alloc::vec![ir::AsmOperand::InOut {
            reg: ir::AsmRegSpec::Reg,
            in_val: outs[0],
            ty: ir::Type::I64,
            late: false,
        }],
        clobbers: alloc::vec![],
        clobber_abi: None,
        options: ir::AsmOptions::ATT_SYNTAX | ir::AsmOptions::NOMEM,
    });
    f.ret(&[outs2[0]]);
    m.add_function(f);

    let printed = alloc::format!("{m}");
    let reparsed = ir::parse_module(&printed).expect("round-trip inline_asm + global_asm IR");
    ir::verify_module_with_options(&reparsed, ir::VerifyOptions::STRICT)
        .expect("strict verify inline_asm + global_asm IR");
    let art = compile_module(&reparsed);
    assert!(
        art.symbols
            .iter()
            .any(|s| s.name == "x86_global_add" && s.linkage == ir::Linkage::Export),
        "global_asm exported symbol must be registered in Artifact"
    );
    assert!(!art.text.is_empty());
}

#[test]
fn test_x86_cyclic_i128_and_v128_block_param_swaps() {
    let mut f = ir::Function::export(
        "swap_128",
        &[ir::Type::I64, ir::Type::I128, ir::Type::I128, ir::Type::V128, ir::Type::V128],
        &[ir::Type::I128],
    );
    let [n, a0, b0, va0, vb0] = f.params();
    let hdr = f.new_block(
        "hdr",
        &[ir::Type::I64, ir::Type::I128, ir::Type::I128, ir::Type::V128, ir::Type::V128],
    );
    let exit = f.new_block("exit", &[ir::Type::I128]);
    let z = f.i64_const(0);
    f.br(hdr, &[z, a0, b0, va0, vb0]);

    let [i, a, b, va, vb] = f.switch_to(hdr);
    let next_i = f.i64_add_imm(i, 1);
    let cond = f.i64_cmp(ir::IntCC::Slt, next_i, n);
    // Cyclic backedge swaps BOTH (a, b) I128 pair AND (va, vb) V128 pair!
    f.br_if(cond, hdr, &[next_i, b, a, vb, va], exit, &[a]);

    let [res] = f.switch_to(exit);
    f.ret(&[res]);

    let compiled = compile_function(ir::Target::x86_64_linux(), &f);
    assert!(!compiled.code.is_empty());
}

#[test]
fn test_x86_inline_asm_att_syntax_lateout_and_memop_boundaries() {
    let mut m = ir::Module::new("x86_asm_and_memop_bounds", ir::Target::x86_64_linux());

    // 1. AT&T syntax inline asm with `lateout` + `const`:
    let mut f_att = ir::Function::export("att_add", &[ir::Type::I64], &[ir::Type::I64]);
    let [x] = f_att.params();
    let outs = f_att.inline_asm(ir::InlineAsmData {
        template: alloc::string::String::from("movq {1}, {0}\naddq ${2}, {0}"),
        operands: alloc::vec![
            ir::AsmOperand::Out {
                reg: ir::AsmRegSpec::Reg,
                ty: ir::Type::I64,
                late: true,
            },
            ir::AsmOperand::In {
                reg: ir::AsmRegSpec::Reg,
                val: x,
            },
            ir::AsmOperand::Const(42),
        ],
        clobbers: alloc::vec![],
        clobber_abi: None,
        options: ir::AsmOptions::ATT_SYNTAX | ir::AsmOptions::NOMEM,
    });
    f_att.ret(&[outs[0]]);
    m.add_function(f_att);

    // 2. Exact MemCopy / MemFill bounded-unrolling boundaries: 0B (no-op), 128B (unrolled), 129B (`rep movsb`/`rep stosb`):
    for (name, len) in [("cp_0", 0u16), ("cp_128", 128), ("cp_129", 129)] {
        let mut fc = ir::Function::export(name, &[ir::Type::Ptr, ir::Type::Ptr], &[]);
        let [d, s] = fc.params();
        fc.mem_copy_imm(d, s, len);
        fc.ret(&[]);
        m.add_function(fc);
    }
    for (name, len) in [("fl_0", 0u16), ("fl_128", 128), ("fl_129", 129)] {
        let mut ff = ir::Function::export(name, &[ir::Type::Ptr, ir::Type::I8], &[]);
        let [d, b] = ff.params();
        ff.mem_fill_imm(d, b, len);
        ff.ret(&[]);
        m.add_function(ff);
    }

    let art = compile_module(&m);
    let sym_size = |name: &str| art.symbols.iter().find(|s| s.name == name).unwrap().size;
    // 129B uses compact `rep movsb` / `rep stosb` and must be strictly smaller than 128B unrolled!
    assert!(
        sym_size("cp_129") < sym_size("cp_128"),
        "cp_129 ({}B) must be smaller than unrolled cp_128 ({}B)",
        sym_size("cp_129"),
        sym_size("cp_128")
    );
    assert!(
        sym_size("fl_129") < sym_size("fl_128"),
        "fl_129 ({}B) must be smaller than unrolled fl_128 ({}B)",
        sym_size("fl_129"),
        sym_size("fl_128")
    );
    assert!(sym_size("cp_0") <= 4 && sym_size("fl_0") <= 4);
}
