#[allow(unused_imports)]
use super::*;

#[test]
fn test_e2e_macos_phase5_dwarf_debug_line_unwind_and_no_prologue_fn() {
    let target = ir::Target::aarch64_macos();
    let mut m = ir::Module::new("dwarf_demo", target);
    let file_id = m.add_source_file("src/demo.vs");

    let mut f_main = ir::Function::export("main", &[], &[ir::Type::I64]);
    f_main.set_source_loc(ir::SourceLoc::new(file_id, 10, 5));
    let a = f_main.i64_const(20);
    f_main.set_source_loc(ir::SourceLoc::new(file_id, 11, 5));
    let b = f_main.i64_const(22);
    f_main.set_source_loc(ir::SourceLoc::new(file_id, 12, 5));
    let sum = f_main.i64_add(a, b);
    f_main.ret(&[sum]);
    m.add_function(f_main);

    // `no_prologue` function (zero compiler-generated prologue/epilogue stack adjustments):
    let mut f_no_prologue = ir::Function::export("raw_id", &[ir::Type::I64], &[ir::Type::I64]);
    f_no_prologue.set_no_prologue(true);
    let [nx] = f_no_prologue.params();
    f_no_prologue.ret(&[nx]);
    m.add_function(f_no_prologue);

    assert!(ir::verify_module_with_options(&m, ir::VerifyOptions::STRICT).is_ok());

    // 1. Mach-O `.o` with `__DWARF,__debug_line` — verify with Apple `dwarfdump` AND `cc` link+run:
    let macho_art = obsidian::compile_module_to_artifact_with_unwind(&m);
    assert!(!macho_art.debug_line.is_empty());
    assert!(!macho_art.eh_frame.is_empty());
    assert_eq!(macho_art.unwind_records.len(), 2);
    assert_eq!(macho_art.unwind_records[1].prologue_size, 0); // raw_id has 0-byte prologue!

    let macho_o = obsidian::emit_object_bytes(&macho_art);
    let tmp_dir = std::env::temp_dir();
    let obj_path = tmp_dir.join("obsidian_e2e_dwarf.o");
    let exe_path = tmp_dir.join("obsidian_e2e_dwarf_bin");
    std::fs::write(&obj_path, &macho_o).expect("failed to write Mach-O .o");

    let dump = Command::new("dwarfdump")
        .arg("--debug-line")
        .arg(&obj_path)
        .output()
        .expect("failed to invoke dwarfdump");
    assert!(dump.status.success(), "dwarfdump failed: {}", String::from_utf8_lossy(&dump.stderr));
    let dump_txt = String::from_utf8_lossy(&dump.stdout);
    assert!(dump_txt.contains("src/demo.vs"), "dwarfdump output missing file name:\n{dump_txt}");
    assert!(dump_txt.contains("10"), "dwarfdump output missing line 10:\n{dump_txt}");
    assert!(dump_txt.contains("12"), "dwarfdump output missing line 12:\n{dump_txt}");

    let link = Command::new("cc")
        .arg(&obj_path)
        .arg("-o")
        .arg(&exe_path)
        .status()
        .expect("failed to link Mach-O .o with debug info");
    assert!(link.success(), "linking Mach-O .o with __DWARF,__debug_line failed");
    let run = Command::new(&exe_path).output().expect("failed to execute binary");
    assert_eq!(run.status.code(), Some(42));

    let _ = std::fs::remove_file(&obj_path);
    let _ = std::fs::remove_file(&exe_path);

    // 2. ELF x86-64 `.o` carries both `.debug_line` and `.eh_frame`:
    let mut m_elf = m.clone();
    m_elf.target = ir::Target::x86_64_linux();
    let elf_art = obsidian::compile_module_to_artifact_with_unwind(&m_elf);
    assert!(!elf_art.debug_line.is_empty());
    assert!(!elf_art.eh_frame.is_empty());
    let elf_o = obsidian::emit_object_bytes(&elf_art);
    assert!(elf_o.windows(11).any(|w| w == b".debug_line"));
    assert!(elf_o.windows(9).any(|w| w == b".eh_frame"));

    // 3. Windows x64 COFF `.obj` carries `.pdata` and `.xdata`:
    let mut m_win = m;
    m_win.target = ir::Target::x86_64_windows();
    let win_art = obsidian::compile_module_to_artifact_with_unwind(&m_win);
    assert!(!win_art.pdata.is_empty());
    assert!(!win_art.xdata.is_empty());
    let win_obj = obsidian::emit_object_bytes(&win_art);
    assert!(win_obj.windows(6).any(|w| w == b".pdata"));
    assert!(win_obj.windows(6).any(|w| w == b".xdata"));
}


#[cfg(all(target_os = "macos", target_arch = "aarch64"))]

#[test]
fn test_e2e_macos_dwarf_v5_debug_info_abbrev_and_codeview_pdb() {
    use obsidian::ir::{Function, Module, SourceLoc, Target, Type};
    use std::process::Command;

    let mut m = Module::new("rich_debug", Target::aarch64_macos());
    let fid = m.add_source_file("src/calc.vs");

    let mut f = Function::export("sum_with_local", &[Type::I64, Type::I64], &[Type::I64]);
    f.set_source_loc(SourceLoc::new(fid, 14, 1));
    let [a, b] = f.params();
    let slot = f.stack_slot(8, 8);
    f.set_source_loc(SourceLoc::new(fid, 15, 5));
    let s = f.i64_add(a, b);
    f.i64_store(slot, s, 0);
    f.set_source_loc(SourceLoc::new(fid, 16, 5));
    let loaded = f.i64_load(slot, 0);
    f.ret(&[loaded]);
    m.add_function(f);

    let tmp_dir = std::env::temp_dir().join("obsidian_rich_debug_e2e");
    let _ = std::fs::create_dir_all(&tmp_dir);

    // 1. Verify BOTH DWARF v4 and DWARF v5 Mach-O `.o` with Apple `dwarfdump --verify` & `--debug-info --debug-line`:
    for (is_v5, fname) in [(false, "rich_v4.o"), (true, "rich_v5.o")] {
        let mut art = obsidian::compile_module_to_artifact(&m);
        if is_v5 {
            obsidian::dwarf::attach_debug_and_unwind_v5(&mut art);
        } else {
            obsidian::dwarf::attach_debug_and_unwind(&mut art);
        }
        assert!(!art.debug_line.is_empty());
        assert!(!art.debug_info.is_empty());
        assert!(!art.debug_abbrev.is_empty());

        let obj_bytes = obsidian::emit_object_bytes(&art);
        let obj_path = tmp_dir.join(fname);
        std::fs::write(&obj_path, &obj_bytes).expect("write Mach-O .o");

        let verify = Command::new("dwarfdump")
            .args(["--verify", obj_path.to_str().unwrap()])
            .output()
            .expect("run dwarfdump --verify");
        assert!(
            verify.status.success(),
            "dwarfdump --verify failed for {fname}:\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&verify.stdout),
            String::from_utf8_lossy(&verify.stderr)
        );

        let dump = Command::new("dwarfdump")
            .args(["--debug-info", "--debug-line", obj_path.to_str().unwrap()])
            .output()
            .expect("run dwarfdump --debug-info --debug-line");
        assert!(dump.status.success());
        let txt = String::from_utf8_lossy(&dump.stdout);
        assert!(txt.contains("DW_TAG_compile_unit"), "missing CU in {fname}:\n{txt}");
        assert!(txt.contains("DW_TAG_subprogram"), "missing subprogram in {fname}:\n{txt}");
        assert!(txt.contains("sum_with_local"), "missing fn name in {fname}:\n{txt}");
        assert!(txt.contains("DW_TAG_formal_parameter"), "missing param DIE in {fname}:\n{txt}");
        assert!(txt.contains("DW_TAG_variable"), "missing local variable DIE in {fname}:\n{txt}");
        assert!(txt.contains("src/calc.vs"), "missing source file in {fname}:\n{txt}");
        if is_v5 {
            assert!(txt.contains("version = 0x0005"), "expected DWARF v5 header:\n{txt}");
        }
    }

    // 2. Verify ELF `.o` carries `.debug_info`, `.debug_abbrev`, `.debug_line`, `.eh_frame`:
    let mut m_elf = m.clone();
    m_elf.target = Target::x86_64_linux();
    let mut elf_art = obsidian::compile_module_to_artifact(&m_elf);
    obsidian::dwarf::attach_debug_and_unwind_v5(&mut elf_art);
    let elf_o = obsidian::emit_object_bytes(&elf_art);
    assert!(elf_o.windows(11).any(|w| w == b".debug_info"));
    assert!(elf_o.windows(13).any(|w| w == b".debug_abbrev"));
    assert!(elf_o.windows(11).any(|w| w == b".debug_line"));
    assert!(elf_o.windows(9).any(|w| w == b".eh_frame"));

    // 3. Verify Windows COFF `.obj` carries `.pdata`, `.xdata`, `.debug$S`, and `.debug$T`:
    let mut m_win = m;
    m_win.target = Target::x86_64_windows();
    let mut win_art = obsidian::compile_module_to_artifact(&m_win);
    obsidian::dwarf::attach_debug_and_unwind(&mut win_art);
    let win_obj = obsidian::emit_object_bytes(&win_art);
    assert!(win_obj.windows(6).any(|w| w == b".pdata"));
    assert!(win_obj.windows(6).any(|w| w == b".xdata"));
    assert!(win_obj.windows(8).any(|w| w == b".debug$S"));
    assert!(win_obj.windows(8).any(|w| w == b".debug$T"));
    assert!(win_obj.windows(14).any(|w| w == b"sum_with_local"));

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
