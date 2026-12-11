#[allow(unused_imports)]
use super::*;

#[test]
fn test_e2e_macos_native_macho_executable_stdout_and_exit_code() {
    let target = ir::Target::aarch64_macos();
    let mut module = ir::Module::new("hello_mac", target);

    let msg = b"Hello from Obsidian IR on Mac!\n";
    let greeting_sym = module.add_const("GREETING", msg, 8);
    let write_sym = module.add_extern_fn(
        "write",
        ir::CallConv::C,
        &[ir::Type::I32, ir::Type::Ptr, ir::Type::I64],
        &[ir::Type::I64],
        false,
    );

    // 1. Helper function: `export fn @compute_magic(%a: i64, %b: i64) -> i64`
    //    Computes `(a + b) * 2` -> for (13, 8) returns 42!
    let mut fn_magic = ir::Function::export(
        "compute_magic",
        &[ir::Type::I64, ir::Type::I64],
        &[ir::Type::I64],
    );
    let [v_a, v_b] = fn_magic.params();
    let v_sum = fn_magic.i64_add(v_a, v_b);
    let v_ans = fn_magic.i64_shl_imm(v_sum, 1);
    fn_magic.ret(&[v_ans]);
    let magic_sym = module.add_function(fn_magic);

    // 2. Entry function: `export fn @main() -> i64`
    //    Calls `@write(1, @GREETING, 31)` and returns `@compute_magic(13, 8)` (42).
    let mut fn_main = ir::Function::export("main", &[], &[ir::Type::I64]);
    let v_fd  = fn_main.i32_const(1);
    let v_buf = fn_main.ptr_sym(greeting_sym, 0);
    let v_len = fn_main.i64_const(msg.len() as i64);
    let _written = fn_main.call(write_sym, &[v_fd, v_buf, v_len], ir::Type::I64);

    let v_13 = fn_main.i64_const(13);
    let v_8  = fn_main.i64_const(8);
    let v_exit_code = fn_main.call(magic_sym, &[v_13, v_8], ir::Type::I64);
    fn_main.ret(&[v_exit_code]);
    module.add_function(fn_main);

    // Print the human-readable `.obs` IR blueprint:
    println!("--- Generated .obs IR Module ---\n{module}");

    // 3. Compile `.obs` IR -> AArch64 machine code `Artifact` -> Mach-O 64 `.o` bytes:
    let artifact = codegen_aarch64::compile_module(&module);
    let macho_o_bytes = macho::emit_relocatable_macho(&artifact);

    let tmp_dir = std::env::temp_dir();
    let obj_path = tmp_dir.join("obsidian_e2e_hello.o");
    let exe_path = tmp_dir.join("obsidian_e2e_hello_bin");
    std::fs::write(&obj_path, &macho_o_bytes).expect("failed to write Mach-O .o file");

    // 4. Link the Mach-O `.o` file into a standalone macOS arm64 executable and run it:
    let link_status = Command::new("cc")
        .arg(&obj_path)
        .arg("-o")
        .arg(&exe_path)
        .status()
        .expect("failed to invoke system linker on Mach-O .o");
    assert!(link_status.success(), "Mach-O .o linking failed");

    let output = Command::new(&exe_path)
        .output()
        .expect("failed to execute compiled Obsidian binary");

    let stdout_str = String::from_utf8_lossy(&output.stdout);
    println!("--- Program Output ---\n{stdout_str}");
    assert_eq!(stdout_str, "Hello from Obsidian IR on Mac!\n");
    assert_eq!(output.status.code(), Some(42));

    let _ = std::fs::remove_file(&obj_path);
    let _ = std::fs::remove_file(&exe_path);
}

/// Two TLS variables, a worker thread that reads and overwrites them, and a
/// `main` that exits 42 if each thread saw its own copies.
fn build_tls_module(target: ir::Target) -> ir::Module {
    let mut module = ir::Module::new("tls_mac", target);

    // Initialized TLS variable (`__DATA,__thread_data`) = 100
    let tls_init = module.add_tls_bytes_with_linkage(
        "TLS_INIT",
        &100i64.to_le_bytes(),
        8,
        &[],
        ir::Linkage::Local,
    );
    // Zero-initialized TLS variable (`__DATA,__thread_bss`) = 0
    let tls_zero = module.add_tls_bytes_with_linkage(
        "TLS_ZERO",
        &0i64.to_le_bytes(),
        8,
        &[],
        ir::Linkage::Export,
    );

    let pthread_create_sym = module.add_extern_fn(
        "pthread_create",
        ir::CallConv::C,
        &[ir::Type::Ptr, ir::Type::Ptr, ir::Type::Ptr, ir::Type::Ptr],
        &[ir::Type::I32],
        false,
    );
    let pthread_join_sym = module.add_extern_fn(
        "pthread_join",
        ir::CallConv::C,
        &[ir::Type::Ptr, ir::Type::Ptr],
        &[ir::Type::I32],
        false,
    );

    // Worker thread: reads fresh TLS_INIT (100) and TLS_ZERO (0), overwrites them with 999 / 888,
    // and returns `init + zero` (100) as a `void*`.
    let mut fn_worker = ir::Function::local("worker", &[ir::Type::Ptr], &[ir::Type::Ptr]);
    let [_arg] = fn_worker.params();
    let p_init = fn_worker.ptr_sym(tls_init, 0);
    let p_zero = fn_worker.ptr_sym(tls_zero, 0);
    let v_init = fn_worker.i64_load(p_init, 0);
    let v_zero = fn_worker.i64_load(p_zero, 0);
    let c999 = fn_worker.i64_const(999);
    let c888 = fn_worker.i64_const(888);
    fn_worker.i64_store(p_init, c999, 0);
    fn_worker.i64_store(p_zero, c888, 0);
    let sum = fn_worker.i64_add(v_init, v_zero);
    let ret_ptr = fn_worker.ptr_from_int(sum);
    fn_worker.ret(&[ret_ptr]);
    let worker_sym = module.add_function(fn_worker);

    // Main thread: mutates its own TLS_INIT -> 150 and TLS_ZERO -> 7, spawns worker, joins it,
    // verifies worker saw (100 + 0 == 100) AND main's own TLS is still (150, 7) -> exits 42!
    let mut fn_main = ir::Function::export("main", &[], &[ir::Type::I32]);
    let mp_init = fn_main.ptr_sym(tls_init, 0);
    let mp_zero = fn_main.ptr_sym(tls_zero, 0);
    let c150 = fn_main.i64_const(150);
    let c7 = fn_main.i64_const(7);
    fn_main.i64_store(mp_init, c150, 0);
    fn_main.i64_store(mp_zero, c7, 0);

    let tid_slot = fn_main.stack_slot(8, 8);
    let ret_slot = fn_main.stack_slot(8, 8);
    let zero_i64 = fn_main.i64_const(0);
    let null_ptr = fn_main.ptr_from_int(zero_i64);
    let worker_fn_ptr = fn_main.ptr_sym(worker_sym, 0);
    let _rc1 = fn_main.call(
        pthread_create_sym,
        &[tid_slot, null_ptr, worker_fn_ptr, null_ptr],
        ir::Type::I32,
    );
    let tid = fn_main.load(ir::Type::Ptr, tid_slot, 0);
    let _rc2 = fn_main.call(pthread_join_sym, &[tid, ret_slot], ir::Type::I32);

    let worker_res = fn_main.i64_load(ret_slot, 0);
    // Re-fetch TLS pointers after pthread_join to prove thread isolation:
    let mp_init2 = fn_main.ptr_sym(tls_init, 0);
    let mp_zero2 = fn_main.ptr_sym(tls_zero, 0);
    let main_init = fn_main.i64_load(mp_init2, 0);
    let main_zero = fn_main.i64_load(mp_zero2, 0);

    // Expected: worker_res (100) + main_init (150) + main_zero (7) == 257 -> exit 42!
    let t1 = fn_main.i64_add(worker_res, main_init);
    let total = fn_main.i64_add(t1, main_zero);
    let c257 = fn_main.i64_const(257);
    let ok = fn_main.i64_cmp(ir::IntCC::Eq, total, c257);
    let c42 = fn_main.i32_const(42);
    let c1 = fn_main.i32_const(1);
    let exit_code = fn_main.select(ir::Type::I32, ok, c42, c1);
    fn_main.ret(&[exit_code]);
    module.add_function(fn_main);
    module
}

/// An x86_64 object using thread-locals links: its `mov rdi, [rip + _v@TLVP]`
/// carries `X86_64_RELOC_TLV`, which ld64 accepts. (This machine can't run
/// the result without Rosetta.)
#[test]
fn test_e2e_macos_x86_64_macho_tls_links() {
    let mut module = build_tls_module(ir::Target::x86_64_macos());
    let macho_o = obsidian::compile_module_to_object_opt(&mut module, obsidian::opt::OptLevel::Default);
    let tmp_dir = std::env::temp_dir();
    let obj_path = tmp_dir.join(format!("obsidian_e2e_tls_x86_{}.o", std::process::id()));
    let exe_path = tmp_dir.join(format!("obsidian_e2e_tls_x86_{}_bin", std::process::id()));
    std::fs::write(&obj_path, &macho_o).expect("failed to write x86_64 TLS Mach-O .o");
    let link = Command::new("cc")
        .args(["-arch", "x86_64"])
        .arg(&obj_path)
        .arg("-o")
        .arg(&exe_path)
        .output()
        .expect("failed to invoke cc linker");
    let _ = std::fs::remove_file(&obj_path);
    let _ = std::fs::remove_file(&exe_path);
    assert!(
        link.status.success(),
        "x86_64 TLS Mach-O link failed: {}",
        String::from_utf8_lossy(&link.stderr)
    );
}

#[test]
fn test_e2e_macos_native_macho_multithreaded_tls() {
    let mut module = build_tls_module(ir::Target::aarch64_macos());

    let macho_o = obsidian::compile_module_to_object_opt(&mut module, obsidian::opt::OptLevel::Default);
    let tmp_dir = std::env::temp_dir();
    let obj_path = tmp_dir.join("obsidian_e2e_tls.o");
    let exe_path = tmp_dir.join("obsidian_e2e_tls_bin");
    std::fs::write(&obj_path, &macho_o).expect("failed to write TLS Mach-O .o");

    let link = Command::new("cc")
        .arg(&obj_path)
        .arg("-o")
        .arg(&exe_path)
        .output()
        .expect("failed to invoke cc linker");
    assert!(
        link.status.success(),
        "TLS Mach-O link failed: {}",
        String::from_utf8_lossy(&link.stderr)
    );

    let run = Command::new(&exe_path)
        .output()
        .expect("failed to run TLS executable");
    assert_eq!(run.status.code(), Some(42), "TLS runtime isolation check failed");

    let _ = std::fs::remove_file(&obj_path);
    let _ = std::fs::remove_file(&exe_path);
}

/// Minimal macOS `MAP_JIT` executable page wrapper using `mmap` + `pthread_jit_write_protect_np` + `sys_icache_invalidate`.

#[test]
fn test_e2e_macos_phase9_custom_sections_used_and_macho_exe_linking() {
    use std::process::Command;

    // -------------------------------------------------------------------------
    // 1. Custom linker sections (`FnAttrs::section`, `SymAttrs::section`) & `SymAttrs::used`
    //    across Mach-O, ELF, and COFF!
    // -------------------------------------------------------------------------
    let build_custom_sec_module = |target: ir::Target, data_sec: &str, code_sec: &str| {
        let mut m = ir::Module::new("phase9_custom_sec", target);
        let g_sym = m.add_global_bytes_with_linkage(
            "MY_MAGIC",
            &0x1122_3344_5566_7788u64.to_le_bytes(),
            8,
            &[],
            ir::Linkage::Export,
            true,
        );
        // Set custom section and `used = true` on `MY_MAGIC`:
        m.globals[0].attrs.section = Some(String::from(data_sec));
        m.globals[0].attrs.used = true;

        let mut helper = ir::Function::export("custom_fn", &[], &[ir::Type::I64]);
        helper.attrs.section = Some(String::from(code_sec));
        let ptr = helper.ptr_sym(g_sym, 0);
        let v = helper.load(ir::Type::I64, ptr, 0);
        helper.ret(&[v]);
        m.add_function(helper);
        m
    };

    // 1a. ELF x86-64: verify custom `.my_magic` and `.my_code` appear in emitted ELF .o:
    let m_elf = build_custom_sec_module(ir::Target::x86_64_linux(), ".my_magic", ".my_code");
    let elf_bytes = obsidian::compile_module_to_object(&m_elf);
    assert!(elf_bytes.windows(9).any(|w| w == b".my_magic"));
    assert!(elf_bytes.windows(8).any(|w| w == b".my_code"));

    // 1b. COFF Win64: verify custom section names appear in emitted COFF .obj:
    let m_coff = build_custom_sec_module(ir::Target::x86_64_windows(), ".my_magic", ".my_code");
    let coff_bytes = obsidian::compile_module_to_object(&m_coff);
    assert!(coff_bytes.windows(9).any(|w| w == b".my_magic"));
    assert!(coff_bytes.windows(8).any(|w| w == b".my_code"));

    // 1c. Mach-O ARM64: verify `__DATA,__my_magic` + `NO_DEAD_STRIP` + `__TEXT,__my_code` with Apple `otool`!
    let m_macho = build_custom_sec_module(
        ir::Target::aarch64_macos(),
        "__DATA,__my_magic",
        "__TEXT,__my_code",
    );
    let macho_obj = obsidian::compile_module_to_object(&m_macho);
    let tmp_dir = std::env::temp_dir().join("obsidian_phase9_test");
    let _ = std::fs::create_dir_all(&tmp_dir);
    let obj_path = tmp_dir.join("custom_sec.o");
    std::fs::write(&obj_path, &macho_obj).expect("write custom_sec.o");

    let otool_obj = Command::new("otool")
        .args(["-lv", obj_path.to_str().unwrap()])
        .output()
        .expect("run otool -lv on custom_sec.o");
    assert!(otool_obj.status.success());
    let otool_txt = String::from_utf8_lossy(&otool_obj.stdout);
    assert!(
        otool_txt.contains("sectname __my_magic") && otool_txt.contains("NO_DEAD_STRIP"),
        "expected __my_magic with NO_DEAD_STRIP in otool output:\n{otool_txt}"
    );
    assert!(
        otool_txt.contains("sectname __my_code"),
        "expected __my_code in otool output:\n{otool_txt}"
    );

    // -------------------------------------------------------------------------
    // 2. Built-in `obsidian_ld::link_executable` multi-module Mach-O `MH_EXECUTE`!
    //    Zero system linker used — link two ARM64 modules in-memory, ad-hoc codesign,
    //    and execute directly on Apple Silicon!
    // -------------------------------------------------------------------------
    let target = ir::Target::aarch64_macos();

    // Module A: defines `.data` global `BASE = 30`, `.rodata` const `BONUS = 2`,
    //           and exports `compute(x: i32) -> i32 { return x + BASE + BONUS; }`
    let mut m_math = ir::Module::new("math_mod", target);
    let base_g = m_math.add_global_bytes_with_linkage(
        "BASE",
        &30i32.to_le_bytes(),
        4,
        &[],
        ir::Linkage::Local,
        false,
    );
    let bonus_c = m_math.add_const("BONUS", &2i32.to_le_bytes(), 4);
    let mut f_compute = ir::Function::export("compute", &[ir::Type::I32], &[ir::Type::I32]);
    let [x] = f_compute.params();
    let p_base = f_compute.ptr_sym(base_g, 0);
    let v_base = f_compute.load(ir::Type::I32, p_base, 0);
    let p_bonus = f_compute.ptr_sym(bonus_c, 0);
    let v_bonus = f_compute.load(ir::Type::I32, p_bonus, 0);
    let s1 = f_compute.i32_add(x, v_base);
    let s2 = f_compute.i32_add(s1, v_bonus);
    f_compute.ret(&[s2]);
    m_math.add_function(f_compute);

    // Module B: imports `compute`, exports `main() -> i32 { return compute(10); }` (= 42!)
    let mut m_main = ir::Module::new("main_mod", target);
    let ext_compute = m_main.add_extern_fn(
        "compute",
        ir::CallConv::C,
        &[ir::Type::I32],
        &[ir::Type::I32],
        false,
    );
    let mut f_main = ir::Function::export("main", &[], &[ir::Type::I32]);
    let c10 = f_main.i32_const(10);
    let ans = f_main.call(ext_compute, &[c10], ir::Type::I32);
    f_main.ret(&[ans]);
    m_main.add_function(f_main);

    let art_math = obsidian::compile_module_to_artifact(&m_math);
    let art_main = obsidian::compile_module_to_artifact(&m_main);

    let exe_bytes = obsidian::ld::link_executable(&[art_main, art_math], "main")
        .expect("obsidian_ld::link_executable should emit standalone Mach-O executable");
    assert_eq!(
        u32::from_le_bytes(exe_bytes[0..4].try_into().unwrap()),
        obsidian::macho::defs::MH_MAGIC_64
    );
    assert_eq!(
        u32::from_le_bytes(exe_bytes[12..16].try_into().unwrap()),
        obsidian::macho::defs::MH_EXECUTE
    );

    let exe_path = tmp_dir.join("obsidian_ld_macho_exe");
    std::fs::write(&exe_path, &exe_bytes).expect("write Mach-O executable");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&exe_path, std::fs::Permissions::from_mode(0o755))
            .expect("chmod +x");
    }

    // Verify Mach-O load commands via `otool -hl`:
    let otool_exe = Command::new("otool")
        .args(["-hl", exe_path.to_str().unwrap()])
        .output()
        .expect("run otool -hl");
    assert!(otool_exe.status.success());
    let otool_exe_txt = String::from_utf8_lossy(&otool_exe.stdout);
    assert!(otool_exe_txt.contains("LC_MAIN"), "missing LC_MAIN:\n{otool_exe_txt}");
    assert!(otool_exe_txt.contains("segname __TEXT"), "missing __TEXT:\n{otool_exe_txt}");
    assert!(otool_exe_txt.contains("segname __DATA"), "missing __DATA:\n{otool_exe_txt}");

    // Ad-hoc sign for Apple Silicon kernel execution and RUN IT LIVE!
    let sign = Command::new("codesign")
        .args(["-s", "-", "-f", exe_path.to_str().unwrap()])
        .output()
        .expect("run codesign -s -");
    assert!(
        sign.status.success(),
        "codesign failed: {}",
        String::from_utf8_lossy(&sign.stderr)
    );

    let run = Command::new(&exe_path)
        .output()
        .expect("execute standalone obsidian-ld Mach-O binary");
    assert_eq!(
        run.status.code(),
        Some(42),
        "standalone Mach-O exe returned {:?}, stderr={}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
