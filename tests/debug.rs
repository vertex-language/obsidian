//! Debug and unwind information: DWARF line tables, DIEs and CFI on ELF and
//! Mach-O, `.pdata`/`.xdata` and CodeView on COFF.
//!
//! Every object format is checked on every machine by looking for its
//! sections. Where a DWARF dumper is installed (`llvm-dwarfdump`,
//! `dwarfdump` or binutils `readelf`), it reads this machine's objects
//! back; where a C compiler is, the object is linked and run.

mod common;

use std::process::Command;

use obsidian::ir::{self, Function, Module, SourceLoc, Type};

fn has(bytes: &[u8], name: &str) -> bool {
    bytes.windows(name.len()).any(|w| w == name.as_bytes())
}

/// `main` with a source location on each line, plus a function with no
/// prologue at all.
fn line_module(target: ir::Target) -> Module {
    let mut m = Module::new("dwarf_demo", target);
    let file = m.add_source_file("src/demo.vs");
    let mut f = Function::export("main", &[], &[Type::I32]);
    f.set_source_loc(SourceLoc::new(file, 10, 5));
    let a = f.i32_const(20);
    f.set_source_loc(SourceLoc::new(file, 11, 5));
    let b = f.i32_const(22);
    f.set_source_loc(SourceLoc::new(file, 12, 5));
    let s = f.i32_add(a, b);
    f.ret(&[s]);
    m.add_function(f);
    let mut f = Function::export("raw_id", &[Type::I64], &[Type::I64]);
    f.set_no_prologue(true);
    let [x] = f.params();
    f.ret(&[x]);
    m.add_function(f);
    ir::verify_module_with_options(&m, ir::VerifyOptions::STRICT).unwrap();
    m
}

/// A function with parameters, a local and locations, for DIEs.
fn rich_module(target: ir::Target) -> Module {
    let mut m = Module::new("rich_debug", target);
    let file = m.add_source_file("src/calc.vs");
    let mut f = Function::export("sum_with_local", &[Type::I64, Type::I64], &[Type::I64]);
    f.set_source_loc(SourceLoc::new(file, 14, 1));
    let [a, b] = f.params();
    let slot = f.stack_slot(8, 8);
    f.set_source_loc(SourceLoc::new(file, 15, 5));
    let s = f.i64_add(a, b);
    f.i64_store(slot, s, 0);
    f.set_source_loc(SourceLoc::new(file, 16, 5));
    let v = f.i64_load(slot, 0);
    f.ret(&[v]);
    m.add_function(f);
    m
}

/// A DWARF dumper on this machine, as (program, arguments before the file).
fn dwarf_dumper() -> Option<(&'static str, &'static [&'static str])> {
    let works = |p: &str| Command::new(p).arg("--version").output().is_ok_and(|o| o.status.success());
    if works("llvm-dwarfdump") {
        Some(("llvm-dwarfdump", &["--debug-info", "--debug-line"]))
    } else if cfg!(target_os = "macos") && works("dwarfdump") {
        Some(("dwarfdump", &["--debug-info", "--debug-line"]))
    } else if works("readelf") {
        Some(("readelf", &["--debug-dump=info,rawline"]))
    } else {
        None
    }
}

fn dump(object: &[u8], tag: &str) -> Option<String> {
    let (program, args) = dwarf_dumper()?;
    let dir = common::scratch_dir(tag);
    let path = dir.join("debug.o");
    std::fs::write(&path, object).unwrap();
    let out = Command::new(program).args(args).arg(&path).output().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(out.status.success(), "{program} failed:\n{}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(!text.contains("Warning") && !text.contains("error:"), "{program} complained:\n{text}");
    Some(text)
}

/// The start addresses of the FDEs in `object`'s CFI, sorted, as a DWARF dumper reads them
/// (`pc=START...END`, `pc=START..END` in readelf). `None` without a dumper.
fn fde_starts(object: &[u8]) -> Option<Vec<u64>> {
    let works = |p: &str| Command::new(p).arg("--version").output().is_ok_and(|o| o.status.success());
    let (program, args): (&str, &[&str]) = if works("llvm-dwarfdump") {
        ("llvm-dwarfdump", &["--eh-frame"])
    } else if cfg!(target_os = "macos") && works("dwarfdump") {
        ("dwarfdump", &["--eh-frame"])
    } else if works("readelf") {
        ("readelf", &["--debug-dump=frames"])
    } else {
        return None;
    };
    let dir = common::scratch_dir("frames");
    let path = dir.join("frames.o");
    std::fs::write(&path, object).unwrap();
    let out = Command::new(program).args(args).arg(&path).output().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(out.status.success(), "{program} failed:\n{}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8_lossy(&out.stdout);
    let mut starts: Vec<u64> = text
        .lines()
        .filter(|l| l.contains(" FDE "))
        .filter_map(|l| {
            let pc = l.split("pc=").nth(1)?;
            u64::from_str_radix(pc.split('.').next()?, 16).ok()
        })
        .collect();
    starts.sort();
    Some(starts)
}

/// Line tables and CFI for every target, unwind records (one with an empty
/// prologue), and on this machine: the line table read back by a DWARF
/// dumper and the program linked and run.
#[test]
fn line_tables_and_unwind_info() {
    let mut problems = Vec::new();
    for t in common::cpu_targets() {
        let m = line_module(t.target);
        let art = obsidian::compile_module_to_artifact_with_unwind(&m);
        assert_eq!(art.unwind_records.len(), 2, "{}", t.name);
        let raw = art.unwind_records.iter().find(|r| art.symbols[r.func_sym.index()].name == "raw_id");
        assert_eq!(raw.map(|r| r.prologue_size), Some(0), "{}: raw_id has no prologue", t.name);
        let object = common::emit(&art).unwrap();
        let wanted: &[&str] = match t.name {
            n if n.ends_with("-windows") => &[".pdata", ".xdata"],
            "m68k-bare" => &[],
            n if n.ends_with("-macos") => &["__debug_line", "__eh_frame"],
            _ => &[".debug_line", ".eh_frame"],
        };
        if !wanted.is_empty() && !t.name.ends_with("-windows") && (art.debug_line.is_empty() || art.eh_frame.is_empty()) {
            problems.push(format!("{}: the artifact has no line table or CFI", t.name));
        }
        for section in wanted {
            if !has(&object, section) {
                problems.push(format!("{}: no {section} in the object", t.name));
            }
        }
        if !common::is_host(&t) {
            continue;
        }
        if let Some(text) = dump(&object, "lines") {
            for want in ["demo.vs", "10", "12"] {
                assert!(text.contains(want), "{}: `{want}` isn't in the line table:\n{text}", t.name);
            }
        }
        if let Some(starts) = fde_starts(&object) {
            let mut want: Vec<u64> = art.unwind_records.iter().map(|r| r.code_offset as u64).collect();
            want.sort();
            if starts != want {
                problems.push(format!("{}: FDEs start at {starts:x?}, the functions at {want:x?}", t.name));
            }
        }
        if let Some(runner) = common::exec_runner(&t) {
            let out = common::link_and_run(&runner, &[object], "debug_exe").unwrap();
            assert_eq!(out.code, Some(42), "{}: {}", t.name, out.stderr);
        }
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

/// `.debug_info` and `.debug_abbrev` in DWARF 4 and 5 (compile unit,
/// subprogram, parameters, a local), and CodeView on COFF.
#[test]
fn debug_info_entries_and_codeview() {
    let mut problems = Vec::new();
    for t in common::cpu_targets().into_iter().filter(|t| t.name != "m68k-bare") {
        for v5 in [false, true] {
            let mut art = obsidian::compile_module_to_artifact(&rich_module(t.target));
            if v5 {
                obsidian::dwarf::attach_debug_and_unwind_v5(&mut art);
            } else {
                obsidian::dwarf::attach_debug_and_unwind(&mut art);
            }
            let object = common::emit(&art).unwrap();
            let what = format!("{} DWARF {}", t.name, if v5 { 5 } else { 4 });
            if t.name.ends_with("-windows") {
                for section in [".pdata", ".xdata", ".debug$S", ".debug$T", "sum_with_local"] {
                    if !has(&object, section) {
                        problems.push(format!("{what}: no {section}"));
                    }
                }
                continue;
            }
            if art.debug_info.is_empty() || art.debug_abbrev.is_empty() {
                problems.push(format!("{what}: no DIEs"));
            }
            if !common::is_host(&t) {
                continue;
            }
            let Some(text) = dump(&object, "dies") else { continue };
            for want in [
                "DW_TAG_compile_unit",
                "DW_TAG_subprogram",
                "sum_with_local",
                "DW_TAG_formal_parameter",
                "DW_TAG_variable",
                "calc.vs",
            ] {
                assert!(text.contains(want), "{what}: `{want}` missing:\n{text}");
            }
            let version = if v5 { 5 } else { 4 };
            assert!(
                text.contains(&format!("version = 0x000{version}")) || text.contains(&format!("Version:       {version}")),
                "{what}: wrong compile unit version:\n{text}"
            );
        }
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}
