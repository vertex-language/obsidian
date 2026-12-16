use std::fs;
use std::process::Command;

#[test]
fn test_obsidian_cli_build_cross_elf_and_pe() {
    let bin = env!("CARGO_BIN_EXE_obsidian");
    let tmp = std::env::temp_dir();

    // 1. Linux x86-64 dynamic ELF via `obsidian build --target=x86_64-linux --dynamic`
    let elf_obs = tmp.join("obsidian_cli_build_elf.obs");
    let elf_out = tmp.join("obsidian_cli_build_elf.bin");
    fs::write(
        &elf_obs,
        r#"
module @cli_elf
target x86_64-linux

const @MSG: [3 x i8] = "hi\0", align=1
extern cc(c) fn @puts(%p0: ptr) -> i32

export fn @_start() -> i32 {
entry:
    %v0 = ptr.sym @MSG
    %v1 = call @puts(%v0) -> i32
    ret %v1
}
"#,
    )
    .unwrap();

    let st = Command::new(bin)
        .args([
            "build",
            elf_obs.to_str().unwrap(),
            "-O2",
            "--target=x86_64-linux",
            "--dynamic",
            "-o",
            elf_out.to_str().unwrap(),
        ])
        .output()
        .expect("run obsidian build elf");
    assert!(
        st.status.success(),
        "obsidian build elf failed: {}",
        String::from_utf8_lossy(&st.stderr)
    );
    let elf_bytes = fs::read(&elf_out).unwrap();
    assert_eq!(&elf_bytes[0..4], b"\x7FELF");
    assert!(elf_bytes
        .windows(b"/lib64/ld-linux-x86-64.so.2".len())
        .any(|w| w == b"/lib64/ld-linux-x86-64.so.2"));
    assert!(elf_bytes.windows(b"libc.so.6".len()).any(|w| w == b"libc.so.6"));
    let _ = fs::remove_file(&elf_obs);
    let _ = fs::remove_file(&elf_out);

    // 2. Windows x86-64 dynamic PE32+ `.exe` via `obsidian build --target=x86_64-windows --lib=kernel32.dll:ExitProcess`
    let pe_obs = tmp.join("obsidian_cli_build_pe.obs");
    let pe_out = tmp.join("obsidian_cli_build_pe.exe");
    fs::write(
        &pe_obs,
        r#"
module @cli_pe
target x86_64-windows

extern cc(c) fn @ExitProcess(%p0: i32)

export fn @mainCRTStartup() {
entry:
    %v0 = i32.const 42
    call @ExitProcess(%v0)
    ret
}
"#,
    )
    .unwrap();

    let st = Command::new(bin)
        .args([
            "build",
            pe_obs.to_str().unwrap(),
            "-O2",
            "--target=x86_64-windows",
            "--lib=kernel32.dll:ExitProcess",
            "-o",
            pe_out.to_str().unwrap(),
        ])
        .output()
        .expect("run obsidian build pe");
    assert!(
        st.status.success(),
        "obsidian build pe failed: {}",
        String::from_utf8_lossy(&st.stderr)
    );
    let pe_bytes = fs::read(&pe_out).unwrap();
    assert_eq!(&pe_bytes[0..2], b"MZ");
    assert_eq!(&pe_bytes[64..68], b"PE\0\0");
    assert!(pe_bytes
        .windows(b"kernel32.dll\0".len())
        .any(|w| w == b"kernel32.dll\0"));
    assert!(pe_bytes
        .windows(b"ExitProcess\0".len())
        .any(|w| w == b"ExitProcess\0"));
    let _ = fs::remove_file(&pe_obs);
    let _ = fs::remove_file(&pe_out);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn test_obsidian_cli_build_live_macos_arm64_multi_file_dynamic_exe() {
    let bin = env!("CARGO_BIN_EXE_obsidian");
    let tmp = std::env::temp_dir();

    let mod_a = tmp.join("obsidian_cli_live_a.obs");
    let mod_b = tmp.join("obsidian_cli_live_b.obs");
    let exe_out = tmp.join("obsidian_cli_live_app");

    fs::write(
        &mod_a,
        r#"
module @greeter
target aarch64-macos

const @MSG: [31 x i8] = "Hello from obsidian build CLI!\0", align=1
extern cc(c) fn @puts(%p0: ptr) -> i32

export fn @greet_and_score() -> i32 {
entry:
    %v0 = ptr.sym @MSG
    %v1 = call @puts(%v0) -> i32
    %v2 = i32.const 42
    ret %v2
}
"#,
    )
    .unwrap();

    fs::write(
        &mod_b,
        r#"
module @entry_mod
target aarch64-macos

extern cc(c) fn @greet_and_score() -> i32

export fn @main() -> i32 {
entry:
    %v0 = call @greet_and_score() -> i32
    ret %v0
}
"#,
    )
    .unwrap();

    let build = Command::new(bin)
        .args([
            "build",
            mod_a.to_str().unwrap(),
            mod_b.to_str().unwrap(),
            "-O2",
            "--strict",
            "--dynamic",
            "-o",
            exe_out.to_str().unwrap(),
        ])
        .output()
        .expect("run obsidian build live macOS");
    assert!(
        build.status.success(),
        "obsidian build failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );

    // Execute the built binary directly on Apple Silicon (already chmod +x and ad-hoc signed by `obsidian build`)!
    let run = Command::new(&exe_out).output().expect("execute built binary");
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    let _ = fs::remove_file(&mod_a);
    let _ = fs::remove_file(&mod_b);
    let _ = fs::remove_file(&exe_out);

    assert_eq!(
        run.status.code(),
        Some(42),
        "expected exit code 42, got {:?}; stdout={stdout:?} stderr={stderr:?}",
        run.status
    );
    assert_eq!(stdout, "Hello from obsidian build CLI!\n");
}

/// `--target=amdgpu-...` writes a code object, or the assembly; what can't work says why.
#[test]
fn test_obsidian_cli_compile_amdgpu() {
    let obs = std::env::temp_dir().join(format!("obsidian_cli_amdgpu_{}.obs", std::process::id()));
    let out = obs.with_extension("hsaco");
    let text = "
module @doubler

export kernel fn @twice(%p: ptr(device, i32)) {
entry:
    %x = i32.load %p
    %y = i32.add %x, %x
    i32.store %p, %y
    ret
}
";
    fs::write(&obs, text).unwrap();
    let run = |cmd: &str, args: &[&str]| Command::new(env!("CARGO_BIN_EXE_obsidian")).arg(cmd).arg(&obs).args(args).output().unwrap();
    let (stdout, stderr) = (|o: &std::process::Output| String::from_utf8_lossy(&o.stdout).into_owned(), |o: &std::process::Output| String::from_utf8_lossy(&o.stderr).into_owned());

    let o = run("compile", &["--target=amdgpu-gfx1100", "-O2", "-o", out.to_str().unwrap()]);
    assert!(o.status.success(), "{}", stderr(&o));
    assert!(stdout(&o).contains("gfx1100, kernels: twice"), "{}", stdout(&o));
    let file = fs::read(&out).unwrap();
    assert_eq!((&file[..4], file[18]), (&b"\x7fELF"[..], 224));

    let o = run("compile", &["--target=amdgpu-gfx1201", "--emit=asm", "-o", "-"]);
    assert!(stdout(&o).starts_with("twice:") && stdout(&o).contains("s_wait_loadcnt"), "{}{}", stdout(&o), stderr(&o));

    for (cmd, args, what) in [
        ("compile", &["--target=amdgpu-gfx1100", "--emit=ptx"][..], "(hsaco, asm)"),
        ("compile", &["--target=amdgpu-gfx942"], "gfx942 is not supported yet"),
        ("compile", &["--target=amdgpu-gfx9999"], "unknown target"),
        ("build", &["--target=amdgpu-gfx1100"], "use `obsidian compile`"),
    ] {
        let o = run(cmd, args);
        assert!(!o.status.success() && stderr(&o).contains(what), "{args:?}: {}", stderr(&o));
    }
    let _ = fs::remove_file(&obs);
    let _ = fs::remove_file(&out);
}
