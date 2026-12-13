//! Objects, archives and linking: programs linked by the system toolchain
//! from obsidian objects, and executables and shared libraries linked by
//! `obsidian-ld` itself, run on this machine. Plus object read-back and LTO.
//!
//! Tests that link with the system C compiler run for every target this
//! machine can run (`common::exec_runner`); tests of `obsidian-ld` use this
//! machine's own object format.

mod common;

use std::path::{Path, PathBuf};

use common::CpuTarget;
use obsidian::ir::{self, CallConv, Function, IntCC, Linkage, Module, Sym, Type};
use obsidian::ld::{self, DynamicLib};

/// Targets this machine can link and run programs for, with their runners.
fn runnable() -> Vec<(CpuTarget, common::ExecRunner)> {
    common::cpu_targets().into_iter().filter_map(|t| common::exec_runner(&t).map(|r| (t, r))).collect()
}

fn compile(m: &Module) -> obsidian::obj::Artifact {
    ir::verify_module(m).unwrap_or_else(|e| panic!("{}: {e:?}", m.name));
    common::compile(m).unwrap_or_else(|e| panic!("{}: {e}", m.name))
}

fn object(m: &Module) -> Vec<u8> {
    common::emit(&compile(m)).unwrap_or_else(|e| panic!("{}: {e}", m.name))
}

// ---------------------------------------------------------------------------
// Linked by the system toolchain
// ---------------------------------------------------------------------------

/// A program that prints with `puts` and exits 42, compiled for every
/// target and run on each one this machine can run.
#[test]
fn hello_program() {
    let build = |target: ir::Target| {
        let mut m = Module::new("hello", target);
        let greeting = m.add_const("GREETING", b"Hello from obsidian!\0", 1);
        let puts = m.add_extern_fn("puts", CallConv::C, &[Type::Ptr], &[Type::I32], false);
        let mut magic = Function::export("compute_magic", &[Type::I64, Type::I64], &[Type::I64]);
        let [a, b] = magic.params();
        let s = magic.i64_add(a, b);
        let r = magic.i64_shl_imm(s, 1);
        magic.ret(&[r]);
        let magic = m.add_function(magic);
        let mut main = Function::export("main", &[], &[Type::I32]);
        let p = main.ptr_sym(greeting, 0);
        main.call(puts, &[p], Type::I32);
        let a = main.i64_const(13);
        let b = main.i64_const(8);
        let r = main.call(magic, &[a, b], Type::I64);
        let r = main.trunc(Type::I32, r);
        main.ret(&[r]);
        m.add_function(main);
        m
    };
    for t in common::cpu_targets() {
        object(&build(t.target));
    }
    for (t, runner) in runnable() {
        let out = common::link_and_run(&runner, &[object(&build(t.target))], "hello").unwrap();
        assert_eq!(out.stdout, "Hello from obsidian!\n", "{}", t.name);
        assert_eq!(out.code, Some(42), "{}: {}", t.name, out.stderr);
    }
}

/// An archive of two obsidian objects (one with a member name longer than
/// 16 bytes), linked into a program by the system linker.
#[test]
fn static_archive() {
    let lib = |target: ir::Target| {
        let mut a = Module::new("lib_a", target);
        let mut f = Function::export("add_ten", &[Type::I64], &[Type::I64]);
        let [x] = f.params();
        let r = f.i64_add_imm(x, 10);
        f.ret(&[r]);
        a.add_function(f);
        let mut b = Module::new("lib_b", target);
        let mut f = Function::export("mul_three", &[Type::I64], &[Type::I64]);
        let [x] = f.params();
        let k = f.i64_const(3);
        let r = f.i64_mul(x, k);
        f.ret(&[r]);
        b.add_function(f);
        obsidian::compile_modules_to_archive(&[("lib_a.o", &a), ("lib_b_long_member_name_test.o", &b)])
    };
    let main = |target: ir::Target| {
        let mut m = Module::new("main", target);
        let add = m.add_extern_fn("add_ten", CallConv::C, &[Type::I64], &[Type::I64], false);
        let mul = m.add_extern_fn("mul_three", CallConv::C, &[Type::I64], &[Type::I64], false);
        let mut f = Function::export("main", &[], &[Type::I32]);
        let four = f.i64_const(4);
        let s = f.call(add, &[four], Type::I64);
        let s = f.call(mul, &[s], Type::I64);
        let s = f.trunc(Type::I32, s);
        f.ret(&[s]);
        m.add_function(f);
        m
    };
    for t in common::cpu_targets() {
        assert!(lib(t.target).starts_with(b"!<arch>\n"), "{}", t.name);
    }
    for (t, runner) in runnable() {
        let archive = lib(t.target);
        let out = common::link_files_and_run(&runner, &[("main.o", &object(&main(t.target))), ("libmath.a", &archive)], &[], "archive")
            .unwrap();
        assert_eq!(out.code, Some(42), "{}: {}", t.name, out.stderr);
    }
}

/// Two thread-locals, a worker thread that reads and overwrites them, and a
/// `main` that exits 42 if each thread saw its own copies.
fn tls_threads_module(target: ir::Target) -> Module {
    let mut m = Module::new("tls_threads", target);
    let tls_init = m.add_tls_bytes_with_linkage("TLS_INIT", &100i64.to_le_bytes(), 8, &[], Linkage::Local);
    let tls_zero = m.add_tls_bytes_with_linkage("TLS_ZERO", &0i64.to_le_bytes(), 8, &[], Linkage::Export);
    let create = m.add_extern_fn("pthread_create", CallConv::C, &[Type::Ptr; 4], &[Type::I32], false);
    let join = m.add_extern_fn("pthread_join", CallConv::C, &[Type::Ptr, Type::Ptr], &[Type::I32], false);

    let mut w = Function::local("worker", &[Type::Ptr], &[Type::Ptr]);
    let [_] = w.params();
    let pi = w.ptr_sym(tls_init, 0);
    let pz = w.ptr_sym(tls_zero, 0);
    let vi = w.i64_load(pi, 0);
    let vz = w.i64_load(pz, 0);
    let a = w.i64_const(999);
    let b = w.i64_const(888);
    w.i64_store(pi, a, 0);
    w.i64_store(pz, b, 0);
    let sum = w.i64_add(vi, vz);
    let r = w.ptr_from_int(sum);
    w.ret(&[r]);
    let worker = m.add_function(w);

    let mut f = Function::export("main", &[], &[Type::I32]);
    let pi = f.ptr_sym(tls_init, 0);
    let pz = f.ptr_sym(tls_zero, 0);
    let a = f.i64_const(150);
    let b = f.i64_const(7);
    f.i64_store(pi, a, 0);
    f.i64_store(pz, b, 0);
    let tid = f.stack_slot(8, 8);
    let ret = f.stack_slot(8, 8);
    let zero = f.i64_const(0);
    let null = f.ptr_from_int(zero);
    let wp = f.ptr_sym(worker, 0);
    f.call(create, &[tid, null, wp, null], Type::I32);
    let t = f.load(Type::Ptr, tid, 0);
    f.call(join, &[t, ret], Type::I32);
    let from_worker = f.i64_load(ret, 0);
    let mi = f.i64_load(pi, 0);
    let mz = f.i64_load(pz, 0);
    let t1 = f.i64_add(from_worker, mi);
    let total = f.i64_add(t1, mz);
    let want = f.i64_const(257);
    let ok = f.i64_cmp(IntCC::Eq, total, want);
    let c42 = f.i32_const(42);
    let c1 = f.i32_const(1);
    let code = f.select(Type::I32, ok, c42, c1);
    f.ret(&[code]);
    m.add_function(f);
    m
}

/// Native thread-locals with pthreads, at O2: each thread gets its own
/// initialized copy (100 + 0 in the worker, then 150 + 7 in main = 257).
#[test]
fn threads_and_thread_locals() {
    let unix = |t: &CpuTarget| t.name.ends_with("-linux") || t.name.ends_with("-macos");
    let build = |target| {
        let mut m = tls_threads_module(target);
        obsidian::opt::optimize_module(&mut m, obsidian::opt::OptLevel::Default);
        m
    };
    for t in common::cpu_targets().iter().filter(|t| unix(t)) {
        object(&build(t.target));
    }
    for (t, runner) in runnable().into_iter().filter(|(t, _)| unix(t)) {
        let out = common::link_files_and_run(&runner, &[("tls.o", &object(&build(t.target)))], &["-pthread"], "tls").unwrap();
        assert_eq!(out.code, Some(42), "{}: thread-locals weren't per-thread: {}", t.name, out.stderr);
    }
}

/// Custom section names, and `used` on a global, in each object format.
#[test]
fn custom_sections() {
    let build = |target: ir::Target, data: &str, code: &str| {
        let mut m = Module::new("custom_sections", target);
        let g = m.add_global_bytes_with_linkage("MY_MAGIC", &0x1122_3344_5566_7788u64.to_le_bytes(), 8, &[], Linkage::Export, true);
        m.globals[0].attrs.section = Some(data.to_string());
        m.globals[0].attrs.used = true;
        let mut f = Function::export("custom_fn", &[], &[Type::I64]);
        f.attrs.section = Some(code.to_string());
        let p = f.ptr_sym(g, 0);
        let v = f.load(Type::I64, p, 0);
        f.ret(&[v]);
        m.add_function(f);
        object(&m)
    };
    let has = |bytes: &[u8], s: &str| bytes.windows(s.len()).any(|w| w == s.as_bytes());
    for (target, data, code, data_name, code_name) in [
        (ir::Target::x86_64_linux(), ".my_magic", ".my_code", ".my_magic", ".my_code"),
        (ir::Target::aarch64_linux(), ".my_magic", ".my_code", ".my_magic", ".my_code"),
        (ir::Target::x86_64_windows(), ".my_magic", ".my_code", ".my_magic", ".my_code"),
        (ir::Target::aarch64_macos(), "__DATA,__my_magic", "__TEXT,__my_code", "__my_magic", "__my_code"),
    ] {
        let bytes = build(target, data, code);
        assert!(has(&bytes, data_name) && has(&bytes, code_name), "{target:?}: section names missing");
    }
}

// ---------------------------------------------------------------------------
// Linked by obsidian-ld
// ---------------------------------------------------------------------------

/// This machine's object format, if obsidian-ld can make programs for it here.
fn host() -> Option<CpuTarget> {
    common::host_target()
}

fn is_elf(t: &CpuTarget) -> bool {
    t.name.ends_with("-linux")
}

fn is_macho(t: &CpuTarget) -> bool {
    t.name.ends_with("-macos")
}

/// The C library to bind imports against.
fn libc(t: &CpuTarget) -> &'static str {
    if is_macho(t) { "/usr/lib/libSystem.B.dylib" } else { "libc.so.6" }
}

/// The entry point for a program whose `main` symbol returns its exit
/// code. dyld calls `main` on macOS; on Linux there's no crt, so a `start`
/// calls `main` and then `exit` with its result (which flushes stdio). Returns the entry name and
/// the extra libc imports it needs.
fn add_entry(m: &mut Module, t: &CpuTarget, main: Sym) -> (&'static str, Vec<&'static str>) {
    if is_macho(t) {
        return ("main", vec![]);
    }
    let exit = m.add_extern_fn("exit", CallConv::C, &[Type::I32], &[], false);
    let mut f = Function::export("start", &[], &[]);
    let code = f.call(main, &[], Type::I32);
    f.call(exit, &[code], Type::Void);
    f.trap(ir::TrapReason::Unreachable);
    m.add_function(f);
    ("start", vec!["exit"])
}

/// Writes an executable or library, makes it executable, and on macOS signs
/// it ad hoc (arm64 macOS won't run unsigned code).
fn write_binary(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, bytes).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    #[cfg(target_os = "macos")]
    {
        let sign = std::process::Command::new("codesign").args(["-s", "-", "-f"]).arg(&path).output().unwrap();
        assert!(sign.status.success(), "codesign: {}", String::from_utf8_lossy(&sign.stderr));
    }
    path
}

/// A two-module program, `say_hello` (prints with `puts`) and `main`,
/// linked by obsidian-ld as a dynamic executable and as a PIE.
#[cfg(unix)]
#[test]
fn obsidian_ld_dynamic_and_pie_executables() {
    let Some(t) = host() else { return };
    if !is_elf(&t) && !is_macho(&t) {
        return;
    }
    for pie in [false, true] {
        let mut greeter = Module::new("greeter", t.target);
        let puts = greeter.add_extern_fn("puts", CallConv::C, &[Type::Ptr], &[Type::I32], false);
        let msg = greeter.add_const("HELLO_MSG", b"Hello from obsidian-ld!\0", 1);
        let mut f = Function::export("say_hello", &[], &[Type::I32]);
        let p = f.ptr_sym(msg, 0);
        f.call(puts, &[p], Type::I32);
        let r = f.i32_const(42);
        f.ret(&[r]);
        greeter.add_function(f);

        let mut entry = Module::new("entry", t.target);
        let hello = entry.add_extern_fn("say_hello", CallConv::C, &[], &[Type::I32], false);
        let mut f = Function::export("main", &[], &[Type::I32]);
        let code = f.call(hello, &[], Type::I32);
        f.ret(&[code]);
        let main = entry.add_function(f);
        let (entry_name, mut imports) = add_entry(&mut entry, &t, main);
        imports.push("puts");

        let arts = [compile(&greeter), compile(&entry)];
        let libs = [DynamicLib::with_symbols(libc(&t), &imports)];
        let bytes = if pie {
            ld::link_pie_executable(&arts, entry_name, &libs)
        } else {
            ld::link_dynamic_executable(&arts, entry_name, &libs)
        }
        .unwrap_or_else(|e| panic!("pie={pie}: {e:?}"));
        let dir = common::scratch_dir("ld_exe");
        let exe = write_binary(&dir, "prog", &bytes);
        let out = common::run_program(&exe, &[]).unwrap();
        assert_eq!(out.stdout, "Hello from obsidian-ld!\n", "pie={pie}");
        assert_eq!(out.code, Some(42), "pie={pie}: {}", out.stderr);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// A shared library linked by obsidian-ld, loaded with `dlopen`, its
/// functions (one calling `strlen` in libc) called through `dlsym`.
#[cfg(unix)]
#[test]
fn obsidian_ld_shared_library() {
    use std::ffi::{c_char, c_int, c_void, CStr, CString};
    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlerror() -> *const c_char;
    }
    const RTLD_NOW: c_int = 2;
    let Some(t) = host() else { return };
    if !is_elf(&t) && !is_macho(&t) {
        return;
    }
    let mut math = Module::new("dylib_math", t.target);
    let mut f = Function::export("add_mul", &[Type::I64, Type::I64], &[Type::I64]);
    let [a, b] = f.params();
    let p = f.i64_mul(a, b);
    f.ret(&[p]);
    math.add_function(f);
    let mut text = Module::new("dylib_str", t.target);
    let strlen = text.add_extern_fn("strlen", CallConv::C, &[Type::Ptr], &[Type::I64], false);
    let msg = text.add_const("MSG", b"Obsidian dylib ok!\n\0", 1);
    let mut f = Function::export("greet_len", &[], &[Type::I64]);
    let p = f.ptr_sym(msg, 0);
    let n = f.call(strlen, &[p], Type::I64);
    f.ret(&[n]);
    text.add_function(f);

    let dir = common::scratch_dir("ld_shared");
    let name = if is_macho(&t) { "libobs_test.dylib" } else { "libobs_test.so" };
    let path = dir.join(name);
    let bytes = ld::link_shared_library(
        &[compile(&math), compile(&text)],
        path.to_str().unwrap(),
        &[DynamicLib::with_symbols(libc(&t), &["strlen"])],
    )
    .unwrap();
    let path = write_binary(&dir, name, &bytes);
    let c_path = CString::new(path.to_str().unwrap()).unwrap();
    unsafe {
        let h = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!h.is_null(), "dlopen: {}", CStr::from_ptr(dlerror()).to_string_lossy());
        let add = dlsym(h, c"add_mul".as_ptr());
        let len = dlsym(h, c"greet_len".as_ptr());
        assert!(!add.is_null() && !len.is_null(), "exports missing");
        let add: extern "C" fn(i64, i64) -> i64 = std::mem::transmute(add);
        let len: extern "C" fn() -> i64 = std::mem::transmute(len);
        assert_eq!(add(6, 7), 42);
        assert_eq!(len(), 19);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Lazy archive extraction (a member nobody needs, which references an
/// undefined symbol, stays out), dead-code removal of an unused import, and
/// a PIE that finds its shared library through an rpath.
#[cfg(unix)]
#[test]
fn obsidian_ld_archives_gc_and_rpath() {
    let Some(t) = host() else { return };
    if !is_elf(&t) && !is_macho(&t) {
        return;
    }
    let dir = common::scratch_dir("ld_rpath");
    let lib_file = if is_macho(&t) { "libobs_rpath.dylib" } else { "libobs_rpath.so" };
    let install_name = if is_macho(&t) { format!("@rpath/{lib_file}") } else { lib_file.to_string() };

    let mut m = Module::new("rpath_lib", t.target);
    let mut f = Function::export("dylib_mul", &[Type::I64, Type::I64], &[Type::I64]);
    let [a, b] = f.params();
    let p = f.i64_mul(a, b);
    f.ret(&[p]);
    m.add_function(f);
    let lib = ld::link_shared_library(&[compile(&m)], &install_name, &[]).unwrap();
    write_binary(&dir, lib_file, &lib);

    let mut used = Module::new("ar_used", t.target);
    let mut f = Function::export("ar_add_ten", &[Type::I64], &[Type::I64]);
    let [x] = f.params();
    let r = f.i64_add_imm(x, 10);
    f.ret(&[r]);
    used.add_function(f);
    let mut unused = Module::new("ar_unused", t.target);
    let bad = unused.add_extern_fn("never_defined_sym", CallConv::C, &[], &[Type::I64], false);
    let mut f = Function::export("ar_unused_fn", &[], &[Type::I64]);
    let r = f.call(bad, &[], Type::I64);
    f.ret(&[r]);
    unused.add_function(f);
    let archive = obsidian::compile_modules_to_archive(&[("unused_member.o", &unused), ("used_member.o", &used)]);

    let mut m = Module::new("main_rpath_ar", t.target);
    let add = m.add_extern_fn("ar_add_ten", CallConv::C, &[Type::I64], &[Type::I64], false);
    let mul = m.add_extern_fn("dylib_mul", CallConv::C, &[Type::I64, Type::I64], &[Type::I64], false);
    let dead_import = m.add_extern_fn("unreferenced_dead_import", CallConv::C, &[], &[Type::I64], false);
    let mut f = Function::local("dead_in_main", &[], &[Type::I64]);
    let r = f.call(dead_import, &[], Type::I64);
    f.ret(&[r]);
    m.add_function(f);
    let mut f = Function::export("main", &[], &[Type::I32]);
    let four = f.i64_const(4);
    let three = f.i64_const(3);
    let s = f.call(add, &[four], Type::I64);
    let s = f.call(mul, &[s, three], Type::I64);
    let s = f.trunc(Type::I32, s);
    f.ret(&[s]);
    let main = m.add_function(f);
    let (entry, imports) = add_entry(&mut m, &t, main);

    let mut merged = ld::link_with_archives(&[compile(&m)], &[(&archive, false)], false).expect("lazy archive extraction");
    assert!(
        !merged.symbols.iter().any(|s| s.name == "never_defined_sym"),
        "the unused archive member was pulled in"
    );
    ld::gc_unused_symbols(&mut merged, &[entry]);
    assert!(
        !merged.symbols.iter().any(|s| s.name == "unreferenced_dead_import"),
        "gc_unused_symbols kept a dead import"
    );
    let mut libs = vec![DynamicLib::with_symbols(lib_file, &["dylib_mul"])];
    if !imports.is_empty() {
        libs.push(DynamicLib::with_symbols(libc(&t), &imports));
    }
    let exe = ld::link_pie_executable_with_rpaths(&[merged], entry, &libs, &[dir.to_str().unwrap()]).unwrap();
    let exe = write_binary(&dir, "prog", &exe);
    let out = common::run_program(&exe, &[]).unwrap();
    assert_eq!(out.code, Some(42), "{}", out.stderr);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A fully static executable from obsidian-ld, with no C library: on Linux
/// `start` exits with a raw system call in inline asm; on macOS `main` is
/// called through LC_MAIN.
#[test]
fn obsidian_ld_static_executable() {
    let Some(t) = host() else { return };
    let mut math = Module::new("math", t.target);
    let base = math.add_global_bytes_with_linkage("BASE", &30i32.to_le_bytes(), 4, &[], Linkage::Local, false);
    let bonus = math.add_const("BONUS", &2i32.to_le_bytes(), 4);
    let mut f = Function::export("compute", &[Type::I32], &[Type::I32]);
    let [x] = f.params();
    let pb = f.ptr_sym(base, 0);
    let b = f.load(Type::I32, pb, 0);
    let pk = f.ptr_sym(bonus, 0);
    let k = f.load(Type::I32, pk, 0);
    let s = f.i32_add(x, b);
    let s = f.i32_add(s, k);
    f.ret(&[s]);
    math.add_function(f);

    let mut main = Module::new("main", t.target);
    let compute = main.add_extern_fn("compute", CallConv::C, &[Type::I32], &[Type::I32], false);
    let entry = if is_macho(&t) {
        let mut f = Function::export("main", &[], &[Type::I32]);
        let ten = f.i32_const(10);
        let r = f.call(compute, &[ten], Type::I32);
        f.ret(&[r]);
        main.add_function(f);
        "main"
    } else if is_elf(&t) {
        let (nr, template) = match t.name {
            "x86_64-linux" => (60, "mov edi, {0:e}\nmov eax, {1}\nsyscall"),
            "aarch64-linux" => (93, "mov w0, {0:w}\nmov x8, #{1}\nsvc #0"),
            _ => return,
        };
        let mut f = Function::export("start", &[], &[]);
        let ten = f.i32_const(10);
        let r = f.call(compute, &[ten], Type::I32);
        let _ = f.inline_asm(ir::InlineAsmData {
            template: template.to_string(),
            operands: vec![ir::AsmOperand::In { reg: ir::AsmRegSpec::Reg, val: r }, ir::AsmOperand::Const(nr)],
            clobbers: vec![],
            clobber_abi: None,
            options: ir::AsmOptions::NORETURN | ir::AsmOptions::NOSTACK,
        });
        f.trap(ir::TrapReason::Unreachable);
        main.add_function(f);
        "start"
    } else {
        return;
    };
    let bytes = ld::link_executable(&[compile(&main), compile(&math)], entry).unwrap();
    let dir = common::scratch_dir("ld_static");
    let exe = write_binary(&dir, "prog", &bytes);
    let out = common::run_program(&exe, &[]).unwrap();
    assert_eq!(out.code, Some(42), "{}", out.stderr);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Objects read back by obsidian-ld (ELF, Mach-O and COFF, x86-64 and
/// arm64) define the same symbols the artifact did.
#[test]
fn object_read_back() {
    for t in common::cpu_targets().iter().filter(|t| !matches!(t.name, "systemz-linux" | "m68k-bare")) {
        let mut m = Module::new("readback", t.target);
        let k = m.add_const("TABLE", &[1, 2, 3, 4, 5, 6, 7, 8], 8);
        let g = m.add_global_i64("COUNTER", 5, 8);
        let ext = m.add_extern_fn("external_fn", CallConv::C, &[Type::I64], &[Type::I64], false);
        let mut f = Function::export("uses_everything", &[Type::I64], &[Type::I64]);
        let [x] = f.params();
        let pk = f.ptr_sym(k, 0);
        let a = f.i64_load(pk, 0);
        let pg = f.ptr_sym(g, 0);
        let b = f.i64_load(pg, 0);
        let c = f.call(ext, &[x], Type::I64);
        let s = f.i64_add(a, b);
        let s = f.i64_add(s, c);
        f.ret(&[s]);
        m.add_function(f);
        let art = compile(&m);
        let bytes = common::emit(&art).unwrap();
        let back = ld::read_relocatable_object(&bytes).unwrap_or_else(|| panic!("{}: not read back", t.name));
        for name in ["uses_everything", "COUNTER"] {
            assert!(
                back.symbols.iter().any(|s| s.name == name && s.section.is_some()),
                "{}: {name} isn't defined in the object read back",
                t.name
            );
        }
        assert!(
            back.symbols.iter().any(|s| s.name == "external_fn" && s.section.is_none()),
            "{}: external_fn isn't an undefined symbol in the object read back",
            t.name
        );
        assert_eq!(back.relocs.len(), art.relocs.len(), "{}: relocation count changed", t.name);
    }
}

// ---------------------------------------------------------------------------
// Link-time optimization
// ---------------------------------------------------------------------------

/// Two modules through bitcode, merged, and LTO'd: a call through a vtable
/// in the other module is devirtualized, two local functions with the same
/// name stay apart, and everything not reachable from the root is dropped.
#[test]
fn lto_devirtualizes_and_internalizes() {
    use obsidian::opt::{merge_ir_modules, optimize_lto, LtoConfig, OptLevel};
    let target = host().map(|t| t.target).unwrap_or(ir::Target::x86_64_linux());
    let mut a = Module::new("lto_a", target);
    let mut f = Function::export("impl_compute", &[Type::I64], &[Type::I64]);
    let [x] = f.params();
    let five = f.i64_const(5);
    let m5 = f.i64_mul(x, five);
    let r = f.i64_add_imm(m5, 3);
    f.ret(&[r]);
    let imp = a.add_function(f);
    a.add_global_bytes_with_linkage("MY_VTABLE", &[0; 8], 8, &[ir::DataReloc { offset: 0, sym: imp, addend: 0 }], Linkage::Export, true);
    let mut f = Function::local("dup_local", &[Type::I64], &[Type::I64]);
    let [x] = f.params();
    let r = f.i64_add_imm(x, 1000);
    f.ret(&[r]);
    a.add_function(f);

    let mut b = Module::new("lto_b", target);
    let vt = b.declare_static("MY_VTABLE", 8);
    let mut f = Function::local("dup_local", &[Type::I64], &[Type::I64]);
    let [x] = f.params();
    let r = f.i64_add_imm(x, 10);
    f.ret(&[r]);
    let dup = b.add_function(f);
    let mut f = Function::export("lto_entry", &[Type::I64], &[Type::I64]);
    let [x] = f.params();
    let pv = f.ptr_sym(vt, 0);
    let fp = f.load(Type::Ptr, pv, 0);
    let v = f.call_indirect(fp, &[x], Type::I64);
    let t = f.call(dup, &[v], Type::I64);
    f.ret(&[t]);
    b.add_function(f);

    let a = ir::decode_bitcode(&ir::encode_bitcode(&a)).unwrap();
    let b = ir::decode_bitcode(&ir::encode_bitcode(&b)).unwrap();
    let mut merged = merge_ir_modules("lto_merged", &[&a, &b]).unwrap();
    let stats = optimize_lto(
        &mut merged,
        &LtoConfig { opt_level: OptLevel::Default, exported_roots: vec!["lto_entry".into()], internalize: true },
    );
    assert_eq!(stats.calls_devirtualized, 1);
    assert_eq!(merged.functions.len(), 1, "only lto_entry should be left:\n{merged}");
    ir::verify_module(&merged).unwrap();
    for t in common::cpu_targets() {
        let mut m = merged.clone();
        m.target = t.target;
        object(&m);
    }
    if host().is_some() {
        let jit = common::jit_load(&compile(&merged), &[]).unwrap();
        let f: extern "C" fn(i64) -> i64 = unsafe { jit.get_fn("lto_entry") }.unwrap();
        assert_eq!(f(7), 48, "(7 * 5 + 3) + 10");
        assert_eq!(f(-2), 3);
    }
}
