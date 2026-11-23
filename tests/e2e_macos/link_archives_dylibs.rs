#[allow(unused_imports)]
use super::*;

#[test]
fn test_e2e_macos_static_archive_ar_linking_with_system_ld() {
    let target = ir::Target::aarch64_macos();

    // Library module 1: `export fn @add_ten(x: i64) -> i64`
    let mut mod_a = ir::Module::new("lib_a", target);
    let mut fn_a = ir::Function::export("add_ten", &[ir::Type::I64], &[ir::Type::I64]);
    let [ax] = fn_a.params();
    let ares = fn_a.i64_add_imm(ax, 10);
    fn_a.ret(&[ares]);
    mod_a.add_function(fn_a);

    // Library module 2: `export fn @mul_three(x: i64) -> i64`
    let mut mod_b = ir::Module::new("lib_b", target);
    let mut fn_b = ir::Function::export("mul_three", &[ir::Type::I64], &[ir::Type::I64]);
    let [bx] = fn_b.params();
    let c3 = fn_b.i64_const(3);
    let bres = fn_b.i64_mul(bx, c3);
    fn_b.ret(&[bres]);
    mod_b.add_function(fn_b);

    // Pack both into a native BSD/Darwin static archive (`libobs_e2e_math.a`):
    let ar_bytes = obsidian::compile_modules_to_archive(&[
        ("lib_a.o", &mod_a),
        ("lib_b_long_member_name_test.o", &mod_b),
    ]);

    // Main module importing both symbols from the `.a` archive:
    let mut mod_main = ir::Module::new("main_mod", target);
    let sym_add = mod_main.add_extern_fn("add_ten", ir::CallConv::C, &[ir::Type::I64], &[ir::Type::I64], false);
    let sym_mul = mod_main.add_extern_fn("mul_three", ir::CallConv::C, &[ir::Type::I64], &[ir::Type::I64], false);
    let mut fn_main = ir::Function::export("main", &[], &[ir::Type::I64]);
    let c4 = fn_main.i64_const(4);
    let s1 = fn_main.call(sym_add, &[c4], ir::Type::I64);
    let s2 = fn_main.call(sym_mul, &[s1], ir::Type::I64);
    fn_main.ret(&[s2]);
    mod_main.add_function(fn_main);
    assert!(ir::verify_module_with_options(&mod_main, ir::VerifyOptions::STRICT).is_ok());

    let main_o_bytes = obsidian::compile_module_to_object(&mod_main);

    let tmp_dir = std::env::temp_dir();
    let ar_path = tmp_dir.join("libobs_e2e_math.a");
    let obj_path = tmp_dir.join("obsidian_e2e_ar_main.o");
    let exe_path = tmp_dir.join("obsidian_e2e_ar_bin");
    std::fs::write(&ar_path, &ar_bytes).expect("failed to write .a archive");
    std::fs::write(&obj_path, &main_o_bytes).expect("failed to write main .o");

    let link_status = Command::new("cc")
        .arg(&obj_path)
        .arg(&ar_path)
        .arg("-o")
        .arg(&exe_path)
        .status()
        .expect("failed to invoke system linker with .a archive");
    assert!(link_status.success(), "linking against obsidian-ar .a archive failed");

    let output = Command::new(&exe_path).output().expect("failed to execute binary");
    // (4 + 10) * 3 == 42!
    assert_eq!(output.status.code(), Some(42));

    let _ = std::fs::remove_file(&ar_path);
    let _ = std::fs::remove_file(&obj_path);
    let _ = std::fs::remove_file(&exe_path);
}

#[test]
fn test_e2e_macos_phase12_dynamic_linking_live_macho_elf_pe() {
    use obsidian::ir::{CallConv, Function, Module, Target, Type};
    use obsidian::ld::{link_dynamic_executable, DynamicLib};
    use std::process::Command;

    // Two separate ARM64 macOS modules:
    //   - `m_greeter`: calls external `puts` from `/usr/lib/libSystem.B.dylib` with a `.rodata` string!
    //   - `m_entry`: defines `main()` calling `say_hello()` and returning exit code 42!
    let mut m_greeter = Module::new("greeter", Target::aarch64_macos());
    let puts_sym = m_greeter.add_extern_fn("puts", CallConv::C, &[Type::Ptr], &[Type::I32], false);
    let msg_sym = m_greeter.add_const("HELLO_MSG", b"Hello from obsidian-ld dynamic Mach-O!\0", 1);

    let mut f_hello = Function::export("say_hello", &[], &[Type::I32]);
    let msg_ptr = f_hello.ptr_sym(msg_sym, 0);
    let _ = f_hello.call(puts_sym, &[msg_ptr], Type::I32);
    let ret42 = f_hello.i32_const(42);
    f_hello.ret(&[ret42]);
    m_greeter.add_function(f_hello);

    let mut m_entry = Module::new("entry", Target::aarch64_macos());
    let hello_sym = m_entry.add_extern_fn("say_hello", CallConv::C, &[], &[Type::I32], false);
    let mut f_main = Function::export("main", &[], &[Type::I32]);
    let code = f_main.call(hello_sym, &[], Type::I32);
    f_main.ret(&[code]);
    m_entry.add_function(f_main);

    let art1 = obsidian::compile_module_to_artifact(&m_greeter);
    let art2 = obsidian::compile_module_to_artifact(&m_entry);

    // Link BOTH modules + external `puts` from `/usr/lib/libSystem.B.dylib` directly into a
    // standalone macOS ARM64 Mach-O dynamic executable with ZERO system linker (`ld` / `cc`)!
    let exe_bytes = link_dynamic_executable(
        &[art1, art2],
        "main",
        &[DynamicLib::with_symbols("/usr/lib/libSystem.B.dylib", &["puts"])],
    )
    .expect("obsidian-ld dynamic Mach-O link");

    let exe_path = std::env::temp_dir().join("obsidian_phase12_dyn_macho_live");
    std::fs::write(&exe_path, &exe_bytes).expect("write dynamic Mach-O");

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&exe_path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    // Ad-hoc sign for Apple Silicon macOS execution:
    let sign = Command::new("codesign")
        .args(["-s", "-", "-f", exe_path.to_str().unwrap()])
        .output()
        .expect("run codesign");
    assert!(
        sign.status.success(),
        "codesign failed: {}",
        String::from_utf8_lossy(&sign.stderr)
    );

    // Execute our standalone dynamically-linked Mach-O binary directly on macOS!
    let run = Command::new(&exe_path).output().expect("execute dynamic Mach-O");
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    let _ = std::fs::remove_file(&exe_path);

    assert_eq!(
        run.status.code(),
        Some(42),
        "expected exit code 42 from dynamic Mach-O, got {:?}; stdout={stdout:?}, stderr={stderr:?}",
        run.status
    );
    assert_eq!(
        stdout, "Hello from obsidian-ld dynamic Mach-O!\n",
        "expected puts() in libSystem.B.dylib to print greeting!"
    );
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]

#[test]
fn test_e2e_macos_shared_dylib_dlopen_and_chained_fixups_pie() {
    use obsidian::ir::{CallConv, Function, Module, Target, Type};
    use obsidian::ld::{link_pie_executable, link_shared_library, DynamicLib};
    use std::ffi::{CStr, CString};
    use std::os::raw::{c_char, c_int, c_void};
    use std::process::Command;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
        fn dlerror() -> *const c_char;
    }
    const RTLD_NOW: c_int = 0x2;

    let tmp_dir = std::env::temp_dir().join("obsidian_shared_pie_e2e");
    let _ = std::fs::create_dir_all(&tmp_dir);

    // -------------------------------------------------------------------------
    // Part A: Build a 2-module ARM64 `.dylib` via `obsidian::ld::link_shared_library`
    //         (ZERO system linker!), codesign it, and load + call it LIVE via `dlopen`/`dlsym`!
    // -------------------------------------------------------------------------
    let target = Target::aarch64_macos();

    let mut m_math = Module::new("dylib_math", target);
    let mut f_add = Function::export("add_mul", &[Type::I64, Type::I64], &[Type::I64]);
    let [a, b] = f_add.params();
    let prod = f_add.i64_mul(a, b);
    f_add.ret(&[prod]);
    m_math.add_function(f_add);

    let mut m_str = Module::new("dylib_str", target);
    let strlen_sym = m_str.add_extern_fn("strlen", CallConv::C, &[Type::Ptr], &[Type::I64], false);
    let msg_sym = m_str.add_const("MSG", b"Obsidian dylib ok!\n\0", 1);
    let mut f_len = Function::export("greet_len", &[], &[Type::I64]);
    let msg_p = f_len.ptr_sym(msg_sym, 0);
    let len = f_len.call(strlen_sym, &[msg_p], Type::I64);
    f_len.ret(&[len]);
    m_str.add_function(f_len);

    let art_math = obsidian::compile_module_to_artifact(&m_math);
    let art_str = obsidian::compile_module_to_artifact(&m_str);

    let dylib_path = tmp_dir.join("libobs_live_test.dylib");
    let dylib_bytes = link_shared_library(
        &[art_math, art_str],
        dylib_path.to_str().unwrap(),
        &[DynamicLib::with_symbols("/usr/lib/libSystem.B.dylib", &["strlen"])],
    )
    .expect("link_shared_library Mach-O .dylib");
    std::fs::write(&dylib_path, &dylib_bytes).expect("write .dylib");

    let sign_dylib = Command::new("codesign")
        .args(["-s", "-", "-f", dylib_path.to_str().unwrap()])
        .output()
        .expect("codesign .dylib");
    assert!(
        sign_dylib.status.success(),
        "codesign .dylib failed: {}",
        String::from_utf8_lossy(&sign_dylib.stderr)
    );

    let c_path = CString::new(dylib_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        if handle.is_null() {
            let err = dlerror();
            let msg = if err.is_null() {
                "unknown dlopen error".to_string()
            } else {
                CStr::from_ptr(err).to_string_lossy().into_owned()
            };
            panic!("dlopen failed for obsidian-ld .dylib: {msg}");
        }

        let sym_add = CString::new("add_mul").unwrap();
        let fn_add_ptr = dlsym(handle, sym_add.as_ptr());
        assert!(!fn_add_ptr.is_null(), "dlsym(add_mul) returned NULL");
        let add_mul_fn: extern "C" fn(i64, i64) -> i64 = std::mem::transmute(fn_add_ptr);
        assert_eq!(add_mul_fn(6, 7), 42);
        assert_eq!(add_mul_fn(-9, 11), -99);

        let sym_len = CString::new("greet_len").unwrap();
        let fn_len_ptr = dlsym(handle, sym_len.as_ptr());
        assert!(!fn_len_ptr.is_null(), "dlsym(greet_len) returned NULL");
        let greet_len_fn: extern "C" fn() -> i64 = std::mem::transmute(fn_len_ptr);
        assert_eq!(greet_len_fn(), 19);

        assert_eq!(dlclose(handle), 0);
    }

    // -------------------------------------------------------------------------
    // Part B: Build a modern ARM64 PIE executable using `LC_DYLD_CHAINED_FIXUPS` +
    //         `LC_DYLD_EXPORTS_TRIE` via `obsidian::ld::link_pie_executable` and RUN IT LIVE!
    // -------------------------------------------------------------------------
    let mut m_pie = Module::new("chained_pie", target);
    let puts_sym = m_pie.add_extern_fn("puts", CallConv::C, &[Type::Ptr], &[Type::I32], false);
    let pie_msg = m_pie.add_const("PIE_MSG", b"Hello from LC_DYLD_CHAINED_FIXUPS PIE!\0", 1);
    let mut f_main = Function::export("main", &[], &[Type::I32]);
    let p = f_main.ptr_sym(pie_msg, 0);
    let _ = f_main.call(puts_sym, &[p], Type::I32);
    let c42 = f_main.i32_const(42);
    f_main.ret(&[c42]);
    m_pie.add_function(f_main);

    let art_pie = obsidian::compile_module_to_artifact(&m_pie);
    let pie_bytes = link_pie_executable(
        &[art_pie],
        "main",
        &[DynamicLib::with_symbols("/usr/lib/libSystem.B.dylib", &["puts"])],
    )
    .expect("link_pie_executable Mach-O chained fixups");

    let pie_path = tmp_dir.join("obsidian_chained_pie");
    std::fs::write(&pie_path, &pie_bytes).expect("write chained PIE");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&pie_path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    let otool_pie = Command::new("otool")
        .args(["-hl", pie_path.to_str().unwrap()])
        .output()
        .expect("otool -hl");
    let otool_txt = String::from_utf8_lossy(&otool_pie.stdout);
    assert!(
        otool_txt.contains("LC_DYLD_CHAINED_FIXUPS"),
        "expected LC_DYLD_CHAINED_FIXUPS in otool output:\n{otool_txt}"
    );
    assert!(
        otool_txt.contains("LC_DYLD_EXPORTS_TRIE"),
        "expected LC_DYLD_EXPORTS_TRIE in otool output:\n{otool_txt}"
    );

    let sign_pie = Command::new("codesign")
        .args(["-s", "-", "-f", pie_path.to_str().unwrap()])
        .output()
        .expect("codesign chained PIE");
    assert!(
        sign_pie.status.success(),
        "codesign chained PIE failed: {}",
        String::from_utf8_lossy(&sign_pie.stderr)
    );

    let run_pie = Command::new(&pie_path).output().expect("run chained PIE");
    let stdout = String::from_utf8_lossy(&run_pie.stdout);
    let stderr = String::from_utf8_lossy(&run_pie.stderr);
    let _ = std::fs::remove_dir_all(&tmp_dir);

    assert_eq!(
        run_pie.status.code(),
        Some(42),
        "chained PIE returned {:?}; stdout={stdout:?}, stderr={stderr:?}",
        run_pie.status
    );
    assert_eq!(stdout, "Hello from LC_DYLD_CHAINED_FIXUPS PIE!\n");
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]

#[test]
fn test_e2e_macos_self_contained_archive_linking_rpath_and_builtin_adhoc_codesign() {
    use obsidian::ir::{CallConv, Function, Module, Target, Type};
    use obsidian::ld::{
        gc_unused_symbols, link_pie_executable_with_rpaths, link_shared_library,
        link_with_archives, DynamicLib,
    };
    use std::process::Command;

    let target = Target::aarch64_macos();
    let tmp_dir = std::env::temp_dir().join("obsidian_self_signed_rpath_e2e");
    let _ = std::fs::create_dir_all(&tmp_dir);

    // 1. Build a shared library `@rpath/libobs_self_signed.dylib` exporting `dylib_mul(a, b) -> a * b`:
    let mut m_dylib = Module::new("self_signed_dylib", target);
    let mut f_mul = Function::export("dylib_mul", &[Type::I64, Type::I64], &[Type::I64]);
    let [da, db] = f_mul.params();
    let dprod = f_mul.i64_mul(da, db);
    f_mul.ret(&[dprod]);
    m_dylib.add_function(f_mul);

    let art_dylib = obsidian::compile_module_to_artifact(&m_dylib);
    let dylib_bytes = link_shared_library(&[art_dylib], "@rpath/libobs_self_signed.dylib", &[])
        .expect("link @rpath/libobs_self_signed.dylib");
    let dylib_path = tmp_dir.join("libobs_self_signed.dylib");
    std::fs::write(&dylib_path, &dylib_bytes).expect("write .dylib");

    // 2. Build a static `.a` archive with two members:
    //    - `used_member.o`: defines `ar_add_ten(x) -> x + 10`
    //    - `unused_member.o`: defines `ar_unused()` calling nonexistent `never_defined_sym`
    let mut m_ar_used = Module::new("ar_used", target);
    let mut f_add10 = Function::export("ar_add_ten", &[Type::I64], &[Type::I64]);
    let [ax] = f_add10.params();
    let ax10 = f_add10.i64_add_imm(ax, 10);
    f_add10.ret(&[ax10]);
    m_ar_used.add_function(f_add10);

    let mut m_ar_unused = Module::new("ar_unused", target);
    let bad_ext = m_ar_unused.add_extern_fn("never_defined_sym", CallConv::C, &[], &[Type::I64], false);
    let mut f_unused = Function::export("ar_unused_fn", &[], &[Type::I64]);
    let bad_call = f_unused.call(bad_ext, &[], Type::I64);
    f_unused.ret(&[bad_call]);
    m_ar_unused.add_function(f_unused);

    let ar_bytes = obsidian::compile_modules_to_archive(&[
        ("unused_member.o", &m_ar_unused),
        ("used_member.o", &m_ar_used),
    ]);

    // 3. Build main module with a dead function `dead_in_main` + `main() -> dylib_mul(ar_add_ten(4), 3)` (= 42):
    let mut m_main = Module::new("main_rpath_ar", target);
    let ext_ar_add = m_main.add_extern_fn("ar_add_ten", CallConv::C, &[Type::I64], &[Type::I64], false);
    let ext_dylib_mul =
        m_main.add_extern_fn("dylib_mul", CallConv::C, &[Type::I64, Type::I64], &[Type::I64], false);
    let ext_dead = m_main.add_extern_fn("unreferenced_dead_import", CallConv::C, &[], &[Type::I64], false);

    let mut f_dead = Function::local("dead_in_main", &[], &[Type::I64]);
    let dead_r = f_dead.call(ext_dead, &[], Type::I64);
    f_dead.ret(&[dead_r]);
    m_main.add_function(f_dead);

    let mut f_main = Function::export("main", &[], &[Type::I64]);
    let c4 = f_main.i64_const(4);
    let c3 = f_main.i64_const(3);
    let s1 = f_main.call(ext_ar_add, &[c4], Type::I64);
    let s2 = f_main.call(ext_dylib_mul, &[s1, c3], Type::I64);
    f_main.ret(&[s2]);
    m_main.add_function(f_main);

    let art_main = obsidian::compile_module_to_artifact(&m_main);

    // 4. Link `art_main` with lazy archive extraction (`whole_archive = false`), then GC unused symbols:
    let mut merged = link_with_archives(&[art_main], &[(&ar_bytes, false)], false)
        .expect("lazy archive extraction + merge");
    gc_unused_symbols(&mut merged, &["main"]);
    assert!(!merged.symbols.iter().any(|s| s.name == "dead_in_main"));
    assert!(!merged.symbols.iter().any(|s| s.name == "unreferenced_dead_import"));

    // 5. Emit standalone PIE executable with `LC_RPATH` pointing to `tmp_dir` and built-in ad-hoc `LC_CODE_SIGNATURE`:
    let exe_bytes = link_pie_executable_with_rpaths(
        &[merged],
        "main",
        &[DynamicLib::with_symbols(
            "@rpath/libobs_self_signed.dylib",
            &["dylib_mul"],
        )],
        &[tmp_dir.to_str().unwrap()],
    )
    .expect("link PIE with LC_RPATH and built-in ad-hoc LC_CODE_SIGNATURE");

    let exe_path = tmp_dir.join("obsidian_self_signed_pie");
    std::fs::write(&exe_path, &exe_bytes).expect("write PIE executable");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&exe_path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    // 6. Verify BOTH `.dylib` and PIE executable pass Apple's `codesign -vv` AND run directly
    //    on Apple Silicon WITHOUT invoking `codesign -s -`!
    for path in [&dylib_path, &exe_path] {
        let verify_cs = Command::new("codesign")
            .args(["-vv", path.to_str().unwrap()])
            .output()
            .expect("run codesign -vv");
        assert!(
            verify_cs.status.success(),
            "codesign -vv rejected built-in ad-hoc signature for {:?}: {}",
            path,
            String::from_utf8_lossy(&verify_cs.stderr)
        );
    }

    let run = Command::new(&exe_path)
        .output()
        .expect("execute self-signed PIE binary directly on Apple Silicon");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    assert_eq!(
        run.status.code(),
        Some(42),
        "self-signed PIE with @rpath dylib returned {:?}, stderr={}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );
}
