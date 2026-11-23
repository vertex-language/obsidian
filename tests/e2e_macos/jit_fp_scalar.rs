#[allow(unused_imports)]
use super::*;

#[test]
fn test_e2e_macos_phase3_scalar_f32_f64_and_data_relocations() {
    let target = ir::Target::aarch64_macos();

    // 1. Live `MAP_JIT` execution of `f64` and `f32` arithmetic, conversions, `fcmp`, `fsqrt`, `fneg`, and stack slots:
    let mut fn_fp = ir::Function::export(
        "test_fp_pipeline",
        &[ir::Type::F64, ir::Type::F64, ir::Type::I64, ir::Type::F32],
        &[ir::Type::F64],
    );
    let [a, b, i_val, f32_bias] = fn_fp.params();
    let slot = fn_fp.stack_slot(16, 8);
    fn_fp.f64_store(slot, a, 0);
    fn_fp.f32_store(slot, f32_bias, 8);

    let a_mem = fn_fp.f64_load(slot, 0);
    let bias32 = fn_fp.f32_load(slot, 8);
    let bias64 = fn_fp.float_promote(bias32);
    let i_as_f64 = fn_fp.float_from_int_s(ir::Type::F64, i_val);

    // root = sqrt(a_mem), prod = b * i_as_f64, total = (root + prod) - (-bias64)
    let root = fn_fp.f64_sqrt(a_mem);
    let prod = fn_fp.f64_mul(b, i_as_f64);
    let sum = fn_fp.f64_add(root, prod);
    let neg_bias = fn_fp.f64_neg(bias64);
    let total = fn_fp.f64_sub(sum, neg_bias);

    let c10 = fn_fp.f64_const(10.0);
    let is_ge_10 = fn_fp.fcmp(ir::FloatCC::Ge, total, c10);
    let c_zero = fn_fp.f64_const(0.0);
    let result = fn_fp.select(ir::Type::F64, is_ge_10, total, c_zero);
    fn_fp.ret(&[result]);

    let compiled_fp = codegen_aarch64::compile_function(target, &fn_fp);
    unsafe {
        let jit_buf = JitBuffer::new(&compiled_fp.code);
        let fp_fn: unsafe extern "C" fn(f64, f64, i64, f32) -> f64 =
            core::mem::transmute(jit_buf.ptr);
        // sqrt(144.0) + (2.5 * 4) - (-1.5) = 12.0 + 10.0 + 1.5 = 23.5 (>= 10.0 -> 23.5)
        let out = fp_fn(144.0, 2.5, 4, 1.5f32);
        assert!((out - 23.5).abs() < 1e-9);
        // sqrt(4.0) + (1.0 * 2) - (-0.5) = 2.0 + 2.0 + 0.5 = 4.5 (< 10.0 -> 0.0)
        let out_low = fp_fn(4.0, 1.0, 2, 0.5f32);
        assert_eq!(out_low, 0.0);
    }

    // 2. Float -> Int truncating conversions (signed and unsigned):
    let mut fn_f2i = ir::Function::export(
        "test_float_to_int",
        &[ir::Type::F64, ir::Type::F32],
        &[ir::Type::I64],
    );
    let [d_in, s_in] = fn_f2i.params();
    let si = fn_f2i.from_float_trunc_s(ir::Type::I64, d_in);
    let ui = fn_f2i.from_float_trunc_u(ir::Type::I64, s_in);
    let res = fn_f2i.i64_add(si, ui);
    fn_f2i.ret(&[res]);

    let compiled_f2i = codegen_aarch64::compile_function(target, &fn_f2i);
    unsafe {
        let jit_buf = JitBuffer::new(&compiled_f2i.code);
        let f2i_fn: unsafe extern "C" fn(f64, f32) -> i64 = core::mem::transmute(jit_buf.ptr);
        // trunc(-42.9) + trunc(100.75) = -42 + 100 = 58
        assert_eq!(f2i_fn(-42.9, 100.75f32), 58);
    }

    // 3. Verify `.rodata` and `.data` pointer relocations across Mach-O, ELF, and COFF object files:
    let mut m = ir::Module::new("reloc_data_test", target);
    let s_raw = m.add_const("RAW_BYTES", b"obsidian_pure", 1);
    let mut fat_bytes = [0u8; 16];
    fat_bytes[8..16].copy_from_slice(&13u64.to_le_bytes());
    let s_slice = m.add_const_with_relocs(
        "FAT_SLICE",
        &fat_bytes,
        8,
        &[ir::DataReloc {
            offset: 0,
            sym: s_raw,
            addend: 0,
        }],
    );
    let _g_ptr = m.add_global_bytes(
        "GLOBAL_PTR",
        &[0u8; 8],
        8,
        &[ir::DataReloc {
            offset: 0,
            sym: s_slice,
            addend: 8,
        }],
    );
    let art = codegen_aarch64::compile_module(&m);
    assert_eq!(art.relocs.len(), 2);

    let macho_bytes = macho::emit_relocatable_macho(&art);
    assert!(macho_bytes.len() > 552);
    let elf_bytes = obsidian::elf::emit_relocatable_elf(&art);
    assert_eq!(&elf_bytes[0..4], b"\x7FELF");
    let coff_bytes = obsidian::coff::emit_relocatable_coff(&art);
    assert!(!coff_bytes.is_empty());
}

#[test]
fn test_e2e_macos_variadics_got_float_math_and_cyclic_fp_args() {
    let target = ir::Target::aarch64_macos();

    // 1. Live `MAP_JIT` test of `Abs`, `FFloor`, `FCeil`, `FTrunc`, `FNearest`, and cyclic FP arg swap:
    let mut fn_math = ir::Function::export(
        "test_abs_and_rounding",
        &[ir::Type::I64, ir::Type::F64],
        &[ir::Type::I64],
    );
    let [n, x] = fn_math.params();
    let abs_n = fn_math.abs(ir::Type::I64, n);
    let abs_x = fn_math.abs(ir::Type::F64, x);
    let fl = fn_math.ffloor(ir::Type::F64, x);
    let ce = fn_math.fceil(ir::Type::F64, x);
    let tr = fn_math.ftrunc(ir::Type::F64, x);
    let nr = fn_math.fnearest(ir::Type::F64, x);
    let s1 = fn_math.f64_add(abs_x, fl);
    let s2 = fn_math.f64_add(ce, tr);
    let s3 = fn_math.f64_add(s1, s2);
    let s4 = fn_math.f64_add(s3, nr);
    let c10 = fn_math.f64_const(10.0);
    let scaled = fn_math.f64_mul(s4, c10);
    let rounded_i = fn_math.from_float_trunc_s(ir::Type::I64, scaled);
    let out = fn_math.i64_add(abs_n, rounded_i);
    fn_math.ret(&[out]);

    let compiled_math = codegen_aarch64::compile_function(target, &fn_math);
    unsafe {
        let jit = JitBuffer::new(&compiled_math.code);
        let f: unsafe extern "C" fn(i64, f64) -> i64 = core::mem::transmute(jit.ptr);
        // For n = -17, x = -2.7:
        // abs_n = 17
        // abs_x = 2.7, floor(-2.7) = -3.0, ceil(-2.7) = -2.0, trunc(-2.7) = -2.0, nearest(-2.7) = -3.0
        // sum = 2.7 - 3.0 - 2.0 - 2.0 - 3.0 = -7.3 -> * 10 = -73 -> 17 + (-73) = -56
        assert_eq!(f(-17, -2.7), -56);
        // For n = 5, x = 2.5 (ties to even -> nearest(2.5) = 2.0):
        // abs_x = 2.5, floor = 2.0, ceil = 3.0, trunc = 2.0, nearest = 2.0
        // sum = 11.5 -> * 10 = 115 -> 5 + 115 = 120
        assert_eq!(f(5, 2.5), 120);
    }

    // 2. Cyclic float argument marshaling (`V0, V1` swapped into `V1, V0` for callee `sub_fp(x, y) = x - y`):
    let mut fn_sub = ir::Function::export(
        "sub_fp",
        &[ir::Type::F64, ir::Type::F64],
        &[ir::Type::F64],
    );
    let [sx, sy] = fn_sub.params();
    let sdiff = fn_sub.f64_sub(sx, sy);
    fn_sub.ret(&[sdiff]);

    let mut fn_swap = ir::Function::export(
        "swap_call_fp",
        &[ir::Type::F64, ir::Type::F64, ir::Type::Ptr],
        &[ir::Type::F64],
    );
    let [a, b, callee_ptr] = fn_swap.params();
    let swapped_res = fn_swap.call_indirect(callee_ptr, &[b, a], ir::Type::F64);
    fn_swap.ret(&[swapped_res]);

    let compiled_sub = codegen_aarch64::compile_function(target, &fn_sub);
    let compiled_swap = codegen_aarch64::compile_function(target, &fn_swap);
    unsafe {
        let jit_sub = JitBuffer::new(&compiled_sub.code);
        let jit_swap = JitBuffer::new(&compiled_swap.code);
        let swap_fn: unsafe extern "C" fn(f64, f64, *const u8) -> f64 =
            core::mem::transmute(jit_swap.ptr);
        // swap_call_fp(10.0, 3.0, sub_fp) => sub_fp(3.0, 10.0) = -7.0
        assert!((swap_fn(10.0, 3.0, jit_sub.ptr) - (-7.0)).abs() < 1e-9);
    }

    // 3. Linked macOS arm64 binary exercising Darwin ARM64 stack variadics (`snprintf`) AND
    //    GOT-indirect external data symbol (`extern __stdoutp` + `fflush`):
    let mut m = ir::Module::new("varargs_and_got_mac", target);
    let fmt_sym = m.add_const("FMT", b"n=%d f=%.1f s=%s\0", 1);
    let tag_sym = m.add_const("TAG", b"ok\0", 1);
    let stdout_global = m.add_global_bytes_with_linkage(
        "__stdoutp",
        &[],
        8,
        &[],
        ir::Linkage::Extern,
        false,
    );
    let snprintf_sym = m.add_extern_fn(
        "snprintf",
        ir::CallConv::C,
        &[ir::Type::Ptr, ir::Type::I64, ir::Type::Ptr],
        &[ir::Type::I32],
        true,
    );
    let puts_sym = m.add_extern_fn(
        "puts",
        ir::CallConv::C,
        &[ir::Type::Ptr],
        &[ir::Type::I32],
        false,
    );
    let fflush_sym = m.add_extern_fn(
        "fflush",
        ir::CallConv::C,
        &[ir::Type::Ptr],
        &[ir::Type::I32],
        false,
    );

    let mut fn_main = ir::Function::export("main", &[], &[ir::Type::I32]);
    let buf = fn_main.stack_slot(64, 8);
    let cap = fn_main.i64_const(64);
    let fmt = fn_main.ptr_sym(fmt_sym, 0);
    let arg_n = fn_main.i32_const(42);
    let arg_f = fn_main.f64_const(3.5);
    let arg_s = fn_main.ptr_sym(tag_sym, 0);
    let written = fn_main.call_variadic(
        snprintf_sym,
        3,
        &[buf, cap, fmt, arg_n, arg_f, arg_s],
        ir::Type::I32,
    );
    let _ = fn_main.call(puts_sym, &[buf], ir::Type::I32);

    // Load `FILE *stdout = *__stdoutp` via GOT relocation and call `fflush(stdout)`:
    let stdout_addr = fn_main.ptr_sym(stdout_global, 0);
    let stdout_fp = fn_main.load(ir::Type::Ptr, stdout_addr, 0);
    let _ = fn_main.call(fflush_sym, &[stdout_fp], ir::Type::I32);

    fn_main.ret(&[written]);
    m.add_function(fn_main);

    let art = codegen_aarch64::compile_module(&m);
    assert!(
        art.relocs
            .iter()
            .any(|r| r.kind == obsidian::obj::RelocKind::AArch64GotPage21),
        "expected AArch64GotPage21 for extern __stdoutp"
    );
    assert!(
        art.relocs
            .iter()
            .any(|r| r.kind == obsidian::obj::RelocKind::AArch64GotPageOff12Ldr64),
        "expected AArch64GotPageOff12Ldr64 for extern __stdoutp"
    );

    let macho_bytes = macho::emit_relocatable_macho(&art);
    let tmp_dir = std::env::temp_dir();
    let obj_path = tmp_dir.join("obsidian_e2e_varargs_got.o");
    let exe_path = tmp_dir.join("obsidian_e2e_varargs_got_bin");
    std::fs::write(&obj_path, &macho_bytes).expect("failed to write Mach-O .o");

    let link_status = Command::new("cc")
        .arg(&obj_path)
        .arg("-o")
        .arg(&exe_path)
        .status()
        .expect("failed to link Mach-O .o");
    assert!(link_status.success(), "linking varargs + GOT binary failed");

    let output = Command::new(&exe_path)
        .output()
        .expect("failed to execute varargs + GOT binary");
    let stdout_str = String::from_utf8_lossy(&output.stdout);
    assert_eq!(stdout_str, "n=42 f=3.5 s=ok\n");
    // `snprintf` returns 15 ("n=42 f=3.5 s=ok")
    assert_eq!(output.status.code(), Some(15));

    let _ = std::fs::remove_file(&obj_path);
    let _ = std::fs::remove_file(&exe_path);
}
