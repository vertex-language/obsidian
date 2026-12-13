//! Shared harness for obsidian's integration tests.
//!
//! Every test is written once and compiled for every CPU target. What a
//! test can also *run* depends on the machine: code for the host's own
//! target runs in-process through `obsidian-jit` and as a linked executable,
//! and other targets run as executables when an emulator and a C toolchain
//! for them are installed (qemu-user and a cross `gcc` on Linux, Rosetta on
//! Apple Silicon). Nothing here names a host in a test: the harness asks
//! what this machine can do.

#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::process::Command;

use obsidian::{ir, obj};

/// A CPU target obsidian compiles for, by its `.obs` name.
#[derive(Clone, Copy, Debug)]
pub struct CpuTarget {
    pub name: &'static str,
    pub target: ir::Target,
}

/// Every CPU target in the README's table, in that order.
pub fn cpu_targets() -> Vec<CpuTarget> {
    vec![
        CpuTarget { name: "aarch64-macos", target: ir::Target::aarch64_macos() },
        CpuTarget { name: "x86_64-macos", target: ir::Target::x86_64_macos() },
        CpuTarget { name: "x86_64-linux", target: ir::Target::x86_64_linux() },
        CpuTarget { name: "aarch64-linux", target: ir::Target::aarch64_linux() },
        CpuTarget { name: "x86_64-windows", target: ir::Target::x86_64_windows() },
        CpuTarget { name: "aarch64-windows", target: ir::Target::aarch64_windows() },
        CpuTarget { name: "systemz-linux", target: ir::Target::systemz_linux() },
        CpuTarget { name: "m68k-bare", target: ir::Target::m68k_bare() },
    ]
}

pub fn cpu_target(name: &str) -> Option<CpuTarget> {
    cpu_targets().into_iter().find(|t| t.name == name)
}

/// The target this test binary itself runs on, if obsidian has one for it.
pub fn host_target() -> Option<CpuTarget> {
    let name = if cfg!(all(target_arch = "x86_64", target_os = "linux")) {
        "x86_64-linux"
    } else if cfg!(all(target_arch = "aarch64", target_os = "linux")) {
        "aarch64-linux"
    } else if cfg!(all(target_arch = "x86_64", target_os = "macos")) {
        "x86_64-macos"
    } else if cfg!(all(target_arch = "aarch64", target_os = "macos")) {
        "aarch64-macos"
    } else if cfg!(all(target_arch = "x86_64", target_os = "windows")) {
        "x86_64-windows"
    } else if cfg!(all(target_arch = "aarch64", target_os = "windows")) {
        "aarch64-windows"
    } else if cfg!(all(target_arch = "s390x", target_os = "linux")) {
        "systemz-linux"
    } else {
        return None;
    };
    cpu_target(name)
}

pub fn is_host(target: &CpuTarget) -> bool {
    host_target().is_some_and(|h| h.name == target.name)
}

// ---------------------------------------------------------------------------
// Running programs as executables
// ---------------------------------------------------------------------------

/// How to turn an object for one target into an executable and run it here.
#[derive(Clone, Debug)]
pub struct ExecRunner {
    /// The C compiler driver and its leading arguments; the object and
    /// `-o <exe>` are appended.
    pub link: Vec<String>,
    /// What to put before the executable to run it (an emulator), if anything.
    pub run_prefix: Vec<String>,
}

fn on_path(program: &str) -> bool {
    let Some(paths) = std::env::var_os("PATH") else { return false };
    std::env::split_paths(&paths).any(|dir| {
        let p = dir.join(program);
        p.is_file() || p.with_extension("exe").is_file()
    })
}

fn strings(parts: &[&str]) -> Vec<String> {
    parts.iter().map(|s| s.to_string()).collect()
}

/// A runner for `target` on this machine, or `None` if nothing here can run it.
pub fn exec_runner(target: &CpuTarget) -> Option<ExecRunner> {
    if is_host(target) {
        let cc = ["cc", "clang", "gcc"].into_iter().find(|c| on_path(c))?;
        let mut link = vec![cc.to_string()];
        if target.name.ends_with("-linux") {
            link.push("-no-pie".into());
        }
        return Some(ExecRunner { link, run_prefix: vec![] });
    }
    match target.name {
        // Rosetta runs x86-64 binaries on Apple Silicon, when it's installed.
        "x86_64-macos" if host_target().is_some_and(|h| h.name == "aarch64-macos") && rosetta_installed() => {
            on_path("cc").then(|| ExecRunner {
                link: strings(&["cc", "-arch", "x86_64"]),
                run_prefix: strings(&["arch", "-x86_64"]),
            })
        }
        "aarch64-linux" => linux_cross("aarch64-linux-gnu", "qemu-aarch64"),
        "x86_64-linux" => linux_cross("x86_64-linux-gnu", "qemu-x86_64"),
        "systemz-linux" => linux_cross("s390x-linux-gnu", "qemu-s390x"),
        _ => None,
    }
}

/// Whether `arch -x86_64` can run a program: without Rosetta it fails with
/// "Bad CPU type in executable" (and exit status 1, which would read as a
/// wrong result).
fn rosetta_installed() -> bool {
    static INSTALLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *INSTALLED.get_or_init(|| {
        std::process::Command::new("arch")
            .args(["-x86_64", "/usr/bin/true"])
            .output()
            .is_ok_and(|o| o.status.success())
    })
}

fn linux_cross(triple: &str, qemu: &str) -> Option<ExecRunner> {
    if !cfg!(target_os = "linux") {
        return None;
    }
    let gcc = format!("{triple}-gcc");
    if !on_path(&gcc) || !on_path(qemu) {
        return None;
    }
    Some(ExecRunner {
        link: vec![gcc, "-no-pie".into()],
        run_prefix: vec![qemu.into(), "-L".into(), format!("/usr/{triple}")],
    })
}

/// The result of running a program.
#[derive(Debug)]
pub struct RunOutput {
    pub code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
}

/// Links `objects` with `runner`, runs the executable, and returns what it did.
pub fn link_and_run(runner: &ExecRunner, objects: &[Vec<u8>], tag: &str) -> Result<RunOutput, String> {
    let named: Vec<(String, &[u8])> = objects.iter().enumerate().map(|(i, b)| (format!("part{i}.o"), b.as_slice())).collect();
    let refs: Vec<(&str, &[u8])> = named.iter().map(|(n, b)| (n.as_str(), *b)).collect();
    link_files_and_run(runner, &refs, &[], tag)
}

/// Writes `inputs` (objects and archives, by file name), links them with
/// `runner` and `extra_args`, runs the executable, and returns what it did.
pub fn link_files_and_run(
    runner: &ExecRunner,
    inputs: &[(&str, &[u8])],
    extra_args: &[&str],
    tag: &str,
) -> Result<RunOutput, String> {
    let dir = scratch_dir(tag);
    let mut link = Command::new(&runner.link[0]);
    link.args(&runner.link[1..]);
    for (name, bytes) in inputs {
        let path = dir.join(name);
        std::fs::write(&path, bytes).map_err(|e| format!("writing {}: {e}", path.display()))?;
        link.arg(&path);
    }
    let exe = dir.join("prog");
    link.arg("-o").arg(&exe).args(extra_args);
    let out = link.output().map_err(|e| format!("running {}: {e}", runner.link[0]))?;
    if !out.status.success() {
        return Err(format!(
            "linking with {} failed:\n{}",
            runner.link.join(" "),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let result = run_program(&exe, &runner.run_prefix);
    let _ = std::fs::remove_dir_all(&dir);
    result
}

/// How long a test program may run before it's killed.
const RUN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// Runs `exe` (after `prefix`, an emulator, if any) with a time limit.
pub fn run_program(exe: &Path, prefix: &[String]) -> Result<RunOutput, String> {
    let mut cmd = if prefix.is_empty() {
        Command::new(exe)
    } else {
        let mut c = Command::new(&prefix[0]);
        c.args(&prefix[1..]).arg(exe);
        c
    };
    let mut child = cmd
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| format!("running {}: {e}", exe.display()))?;
    let mut out_pipe = child.stdout.take().unwrap();
    let mut err_pipe = child.stderr.take().unwrap();
    let out_reader = std::thread::spawn(move || {
        let mut v = Vec::new();
        let _ = std::io::Read::read_to_end(&mut out_pipe, &mut v);
        v
    });
    let err_reader = std::thread::spawn(move || {
        let mut v = Vec::new();
        let _ = std::io::Read::read_to_end(&mut err_pipe, &mut v);
        v
    });
    let started = std::time::Instant::now();
    let status = loop {
        if let Some(st) = child.try_wait().map_err(|e| e.to_string())? {
            break st;
        }
        if started.elapsed() > RUN_TIMEOUT {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("{} didn't finish in {}s and was killed", exe.display(), RUN_TIMEOUT.as_secs()));
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    };
    Ok(RunOutput {
        code: status.code(),
        stdout: String::from_utf8_lossy(&out_reader.join().unwrap_or_default()).into_owned(),
        stderr: String::from_utf8_lossy(&err_reader.join().unwrap_or_default()).into_owned(),
    })
}

/// A new empty directory under the system temp dir. Tests run in parallel
/// threads of one process, so each call gets its own.
pub fn scratch_dir(tag: &str) -> PathBuf {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let safe: String = tag.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
    let dir = std::env::temp_dir().join(format!("obsidian-test-{}-{n}-{safe}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

// ---------------------------------------------------------------------------
// Catching panics as errors
// ---------------------------------------------------------------------------

thread_local! {
    static CATCHING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static PANIC_MESSAGE: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

/// Runs `f`, turning a panic into `Err(message)`, so one broken case is a
/// reported failure rather than the end of the run. Panic output is kept
/// out of the test log; the message comes back in the error.
pub fn catch<T>(f: impl FnOnce() -> T) -> Result<T, String> {
    static HOOK: std::sync::Once = std::sync::Once::new();
    HOOK.call_once(|| {
        let default = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if CATCHING.with(|c| c.get()) {
                let msg = if let Some(s) = info.payload().downcast_ref::<&str>() {
                    s.to_string()
                } else if let Some(s) = info.payload().downcast_ref::<String>() {
                    s.clone()
                } else {
                    "panic".to_string()
                };
                let at = info.location().map(|l| format!(" (at {}:{})", l.file(), l.line())).unwrap_or_default();
                PANIC_MESSAGE.with(|m| *m.borrow_mut() = Some(format!("{msg}{at}")));
            } else {
                default(info);
            }
        }));
    });
    let outer = CATCHING.with(|c| c.replace(true));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    CATCHING.with(|c| c.set(outer));
    result.map_err(|_| PANIC_MESSAGE.with(|m| m.borrow_mut().take()).unwrap_or_else(|| "panic".to_string()))
}

/// Runs `f` on a thread with a large stack: some tests build functions
/// with tens of thousands of values, and the passes recurse.
pub fn with_big_stack<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    std::thread::scope(|s| {
        std::thread::Builder::new()
            .stack_size(256 << 20)
            .spawn_scoped(s, f)
            .expect("spawn")
            .join()
            .unwrap_or_else(|e| std::panic::resume_unwind(e))
    })
}

// ---------------------------------------------------------------------------
// Compiling
// ---------------------------------------------------------------------------

/// Compiles `module` for its target, with panics as errors.
pub fn compile(module: &ir::Module) -> Result<obj::Artifact, String> {
    catch(|| obsidian::compile_module_to_artifact(module))
}

/// Compiles `module` for the JIT: as [`compile`], with emulated thread-locals, since the JIT
/// has no loader to set up native TLS (it provides `__emutls_get_address` itself).
pub fn compile_for_jit(module: &ir::Module) -> Result<obj::Artifact, String> {
    let mut module = module.clone();
    module.target.tls_model = ir::TlsModel::Emulated;
    compile(&module)
}

/// Emits object file bytes for `artifact`, with panics as errors.
pub fn emit(artifact: &obj::Artifact) -> Result<Vec<u8>, String> {
    catch(|| obsidian::emit_object_bytes(artifact))
}

/// `module` retargeted at `target`.
pub fn retarget(module: &ir::Module, target: ir::Target) -> ir::Module {
    let mut m = module.clone();
    m.target = target;
    m
}

/// Reads a test data file under `tests/`.
pub fn data_path(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join(rel)
}

// ---------------------------------------------------------------------------
// The JIT
// ---------------------------------------------------------------------------

/// Looks `name` up among the symbols already loaded in this process (libc,
/// the unwinder, the test binary), for JIT code that calls out to them.
pub fn host_symbol(name: &str) -> Option<*const u8> {
    #[cfg(unix)]
    {
        unsafe extern "C" {
            fn dlsym(handle: *mut std::ffi::c_void, symbol: *const std::ffi::c_char) -> *mut std::ffi::c_void;
        }
        // RTLD_DEFAULT: null on Linux and the BSDs, -2 on macOS.
        #[cfg(target_vendor = "apple")]
        let handle = -2isize as *mut std::ffi::c_void;
        #[cfg(not(target_vendor = "apple"))]
        let handle = std::ptr::null_mut();
        let c = std::ffi::CString::new(name).ok()?;
        let p = unsafe { dlsym(handle, c.as_ptr()) };
        if p.is_null() { None } else { Some(p as *const u8) }
    }
    #[cfg(not(unix))]
    {
        let _ = name;
        None
    }
}

/// Loads `artifact` into the JIT, resolving external symbols with
/// [`host_symbol`] after `extra`.
pub fn jit_load(
    artifact: &obj::Artifact,
    extra: &[(&str, *const u8)],
) -> Result<obsidian_jit::JitModule, String> {
    let extra: Vec<(String, usize)> = extra.iter().map(|(n, p)| (n.to_string(), *p as usize)).collect();
    catch(|| {
        obsidian_jit::JitModule::from_artifact_with_resolver(artifact, |name| {
            extra.iter().find(|(n, _)| n == name).map(|(_, p)| *p as *const u8).or_else(|| host_symbol(name))
        })
    })?
    .map_err(|e| format!("loading into the JIT: {e}"))
}
