#[allow(unused_imports)]
use crate::{emit_relocatable_object, link_executable, merge_artifacts, LinkError};
#[allow(unused_imports)]
use obsidian_codegen_x86::compile_module as compile_x86;
use obsidian_ir as ir;

#[test]
fn test_cross_module_linking_and_duplicate_symbol_detection() {
    let target = ir::Target::x86_64_windows();

    let mut mod1 = ir::Module::new("m1", target);
    let mut f1 = ir::Function::export("helper", &[ir::Type::I64], &[ir::Type::I64]);
    let [v] = f1.params();
    let v2 = f1.i64_add_imm(v, 10);
    f1.ret(&[v2]);
    mod1.add_function(f1);

    let mut mod2 = ir::Module::new("m2", target);
    let h_sym = mod2.add_extern_fn("helper", ir::CallConv::C, &[ir::Type::I64], &[ir::Type::I64], false);
    let mut f2 = ir::Function::export("mainCRTStartup", &[], &[ir::Type::I64]);
    let c5 = f2.i64_const(5);
    let res = f2.call(h_sym, &[c5], ir::Type::I64);
    f2.ret(&[res]);
    mod2.add_function(f2);

    let art1 = compile_x86(&mod1);
    let art2 = compile_x86(&mod2);

    // Link both modules into a standalone Windows PE32+ `.exe`:
    let pe = link_executable(&[art1.clone(), art2], "mainCRTStartup").unwrap();
    assert_eq!(&pe[0..2], b"MZ");

    // Linking `art1` with itself triggers `DuplicateSymbol("helper")`:
    assert_eq!(
        merge_artifacts(&[art1.clone(), art1.clone()], false),
        Err(LinkError::DuplicateSymbol("helper".into()))
    );

    // `emit_relocatable_object` dispatches to COFF `.obj` (`Machine = 0x8664`):
    let coff = emit_relocatable_object(&art1);
    assert_eq!(u16::from_le_bytes([coff[0], coff[1]]), 0x8664);
}

#[test]
fn test_weak_comdat_dedup_strong_override_and_extern_to_weak() {
    let target = ir::Target::x86_64_linux();

    // Module 1: defines `weak fn @mono_fn() -> i64 { ret 10 }`
    let mut m1 = ir::Module::new("m1_weak", target);
    let mut f_w1 = ir::Function::new("mono_fn", ir::Linkage::Weak, &[], &[ir::Type::I64]);
    let c10 = f_w1.i64_const(10);
    f_w1.ret(&[c10]);
    m1.add_function(f_w1);

    // Module 2: also defines `weak fn @mono_fn() -> i64 { ret 10 }` + `weak fn @only_weak() -> i64 { ret 7 }`
    let mut m2 = ir::Module::new("m2_weak", target);
    let mut f_w2 = ir::Function::new("mono_fn", ir::Linkage::Weak, &[], &[ir::Type::I64]);
    let c10_b = f_w2.i64_const(10);
    f_w2.ret(&[c10_b]);
    m2.add_function(f_w2);

    let mut f_ow = ir::Function::new("only_weak", ir::Linkage::Weak, &[], &[ir::Type::I64]);
    let c7 = f_ow.i64_const(7);
    f_ow.ret(&[c7]);
    m2.add_function(f_ow);

    // Module 3: imports both `mono_fn` and `only_weak` as `Extern` and calls them from `_start`:
    let mut m3 = ir::Module::new("m3_caller", target);
    let ext_mono = m3.add_extern_fn("mono_fn", ir::CallConv::C, &[], &[ir::Type::I64], false);
    let ext_ow = m3.add_extern_fn("only_weak", ir::CallConv::C, &[], &[ir::Type::I64], false);
    let mut f_start = ir::Function::export("_start", &[], &[ir::Type::I64]);
    let r1 = f_start.call(ext_mono, &[], ir::Type::I64);
    let r2 = f_start.call(ext_ow, &[], ir::Type::I64);
    let sum = f_start.i64_add(r1, r2);
    f_start.ret(&[sum]);
    m3.add_function(f_start);

    let art1 = compile_x86(&m1);
    let art2 = compile_x86(&m2);
    let art3 = compile_x86(&m3);

    // 1. Merging duplicate `Weak` definitions + `Extern` imports resolves cleanly with 1 `mono_fn` symbol:
    let merged_weak = merge_artifacts(&[art1.clone(), art2.clone(), art3.clone()], true)
        .expect("weak COMDAT deduplication and extern-to-weak resolution");
    let mono_syms: alloc::vec::Vec<_> = merged_weak
        .symbols
        .iter()
        .filter(|s| s.name == "mono_fn")
        .collect();
    assert_eq!(mono_syms.len(), 1, "duplicate Weak symbols must be deduplicated");
    assert_eq!(mono_syms[0].linkage, ir::Linkage::Weak);

    // 2. Strong `Export` definition of `mono_fn` overrides `Weak` definitions regardless of artifact order:
    let mut m_strong = ir::Module::new("m_strong", target);
    let mut f_strong = ir::Function::export("mono_fn", &[], &[ir::Type::I64]);
    let c99 = f_strong.i64_const(99);
    f_strong.ret(&[c99]);
    m_strong.add_function(f_strong);
    let art_strong = compile_x86(&m_strong);

    for order in [
        [art1.clone(), art_strong.clone(), art2.clone(), art3.clone()],
        [art_strong.clone(), art1.clone(), art2.clone(), art3.clone()],
    ] {
        let merged = merge_artifacts(&order, true).expect("strong overrides weak");
        let sym = merged.symbols.iter().find(|s| s.name == "mono_fn").unwrap();
        assert_eq!(sym.linkage, ir::Linkage::Export);
        assert_eq!(
            merged.symbols.iter().filter(|s| s.name == "mono_fn").count(),
            1
        );
    }
}

#[test]
fn test_merge_artifacts_custom_sections_debug_and_unwind() {
    let target = ir::Target::x86_64_linux();

    let mut m1 = ir::Module::new("m1_dbg", target);
    let f1_id = m1.add_source_file("src/a.obs");
    let mut fn1 = ir::Function::export("fn_one", &[ir::Type::I64], &[ir::Type::I64]);
    fn1.set_source_loc(ir::SourceLoc::new(f1_id, 10, 1));
    let [x] = fn1.params();
    let x1 = fn1.i64_add_imm(x, 1);
    fn1.ret(&[x1]);
    let sym_fn1 = m1.add_function(fn1);
    let c1 = m1.add_const_with_relocs(
        "INIT_1",
        &[0u8; 8],
        8,
        &[ir::DataReloc {
            offset: 0,
            sym: sym_fn1,
            addend: 0,
        }],
    );
    if let ir::SymKind::Const(ci) = m1.symbols[c1.index()].1 {
        m1.consts[ci].attrs.section = Some(".init_array".into());
        m1.consts[ci].attrs.used = true;
    }

    let mut m2 = ir::Module::new("m2_dbg", target);
    let f2_shared = m2.add_source_file("src/a.obs"); // shared with m1 -> must deduplicate!
    let f2_new = m2.add_source_file("src/b.obs");
    let mut fn2 = ir::Function::export("fn_two", &[ir::Type::I64], &[ir::Type::I64]);
    fn2.set_source_loc(ir::SourceLoc::new(f2_shared, 20, 1));
    let [y] = fn2.params();
    fn2.set_source_loc(ir::SourceLoc::new(f2_new, 30, 5));
    let y2 = fn2.i64_add_imm(y, 2);
    fn2.ret(&[y2]);
    let sym_fn2 = m2.add_function(fn2);
    let c2 = m2.add_const_with_relocs(
        "INIT_2",
        &[0u8; 8],
        8,
        &[ir::DataReloc {
            offset: 0,
            sym: sym_fn2,
            addend: 0,
        }],
    );
    if let ir::SymKind::Const(ci) = m2.symbols[c2.index()].1 {
        m2.consts[ci].attrs.section = Some(".init_array".into());
        m2.consts[ci].attrs.used = true;
    }

    let mut art1 = compile_x86(&m1);
    art1.source_files = m1.source_files.clone();
    obsidian_dwarf::attach_debug_and_unwind(&mut art1);

    let mut art2 = compile_x86(&m2);
    art2.source_files = m2.source_files.clone();
    obsidian_dwarf::attach_debug_and_unwind(&mut art2);

    let merged = merge_artifacts(&[art1, art2], true).expect("merge custom + debug + unwind");

    // 1. Custom section `.init_array` merged from both modules (8 + 8 = 16 bytes) with 2 rebased relocs:
    assert_eq!(merged.custom_sections.len(), 1);
    assert_eq!(merged.custom_sections[0].name, ".init_array");
    assert_eq!(merged.custom_sections[0].bytes.len(), 16);
    assert!(merged.custom_sections[0].no_dead_strip);
    assert_eq!(merged.custom_relocs.len(), 2);
    assert_eq!(merged.custom_relocs[0].1.offset, 0);
    assert_eq!(merged.custom_relocs[1].1.offset, 8);

    // 2. Source files deduplicated (`["src/a.obs", "src/b.obs"]`), line records & debug functions rebased:
    assert_eq!(merged.source_files, alloc::vec!["src/a.obs", "src/b.obs"]);
    assert_eq!(merged.debug_functions.len(), 2);
    assert!(merged.debug_functions[1].code_offset > merged.debug_functions[0].code_offset);
    assert!(merged.line_records.iter().any(|lr| lr.file_id == 2 && lr.line == 30));

    // 3. Unwind records merged and rebased, and combined DWARF / `.eh_frame` regenerated:
    assert_eq!(merged.unwind_records.len(), 2);
    assert!(merged.unwind_records[1].code_offset > merged.unwind_records[0].code_offset);
    assert!(!merged.debug_line.is_empty());
    assert!(!merged.debug_info.is_empty());
    assert!(!merged.eh_frame.is_empty());
}

#[test]
fn test_read_relocatable_object_lazy_archives_gc_strip_and_rpaths() {
    use crate::{
        gc_unused_symbols, link_dynamic_executable_with_rpaths,
        link_pie_executable_with_rpaths, link_shared_library_with_rpaths, link_with_archives,
        read_relocatable_object, strip_artifact, DynamicLib, StripMode,
    };
    use obsidian_ar::{emit_archive, exported_symbols_for_artifact, ArchiveKind, ArchiveMember};
    use obsidian_codegen_aarch64::compile_module as compile_aarch64;

    // 1. Round-trip `emit_relocatable_object` -> `read_relocatable_object` across ELF, Mach-O, and COFF,
    //    plus lazy archive extraction (`link_with_archives`):
    for target in [
        ir::Target::x86_64_linux(),
        ir::Target::aarch64_macos(),
        ir::Target::x86_64_windows(),
    ] {
        let compile = |m: &ir::Module| {
            if target.arch == ir::Arch::AArch64 {
                compile_aarch64(m)
            } else {
                compile_x86(m)
            }
        };

        // Archive Member 1 (`needed_a.o`): defines `step_a(x) -> step_b(x + 10)`
        let mut m_a = ir::Module::new("needed_a", target);
        let ext_b = m_a.add_extern_fn("step_b", ir::CallConv::C, &[ir::Type::I64], &[ir::Type::I64], false);
        let mut f_a = ir::Function::export("step_a", &[ir::Type::I64], &[ir::Type::I64]);
        let [xa] = f_a.params();
        let xa10 = f_a.i64_add_imm(xa, 10);
        let ra = f_a.call(ext_b, &[xa10], ir::Type::I64);
        f_a.ret(&[ra]);
        m_a.add_function(f_a);

        // Archive Member 2 (`needed_b.o`): defines `step_b(x) -> x * 3` (transitively pulled by `needed_a.o`!)
        let mut m_b = ir::Module::new("needed_b", target);
        let mut f_b = ir::Function::export("step_b", &[ir::Type::I64], &[ir::Type::I64]);
        let [xb] = f_b.params();
        let c3 = f_b.i64_const(3);
        let rb = f_b.i64_mul(xb, c3);
        f_b.ret(&[rb]);
        m_b.add_function(f_b);

        // Archive Member 3 (`unused_dead.o`): defines `unused_fn` which calls nonexistent `missing_ext_sym`.
        // With lazy archive extraction (`whole_archive = false`), `unused_dead.o` must NOT be pulled in!
        let mut m_unused = ir::Module::new("unused_dead", target);
        let ext_missing = m_unused.add_extern_fn("missing_ext_sym", ir::CallConv::C, &[], &[ir::Type::I64], false);
        let mut f_u = ir::Function::export("unused_fn", &[], &[ir::Type::I64]);
        let ru = f_u.call(ext_missing, &[], ir::Type::I64);
        f_u.ret(&[ru]);
        m_unused.add_function(f_u);

        let art_a = compile(&m_a);
        let art_b = compile(&m_b);
        let art_u = compile(&m_unused);

        let obj_a = emit_relocatable_object(&art_a);
        let obj_b = emit_relocatable_object(&art_b);
        let obj_u = emit_relocatable_object(&art_u);

        // Verify `read_relocatable_object` parses each format back into an `Artifact`:
        let parsed_a = read_relocatable_object(&obj_a).expect("parse relocatable object A");
        assert!(parsed_a.symbols.iter().any(|s| s.name == "step_a"));
        assert!(!parsed_a.relocs.is_empty());

        let ar_kind = ArchiveKind::for_target(target);
        let ar_bytes = emit_archive(
            ar_kind,
            &[
                ArchiveMember {
                    name: "unused_dead.o",
                    bytes: &obj_u,
                    exported_symbols: exported_symbols_for_artifact(&art_u),
                },
                ArchiveMember {
                    name: "needed_a.o",
                    bytes: &obj_a,
                    exported_symbols: exported_symbols_for_artifact(&art_a),
                },
                ArchiveMember {
                    name: "needed_b_very_long_archive_member_name.o",
                    bytes: &obj_b,
                    exported_symbols: exported_symbols_for_artifact(&art_b),
                },
            ],
        );

        // Main module calling `step_a(4)` -> pulls `needed_a.o` -> transitively pulls `needed_b.o`:
        let mut m_main = ir::Module::new("main_mod", target);
        let ext_a = m_main.add_extern_fn("step_a", ir::CallConv::C, &[ir::Type::I64], &[ir::Type::I64], false);
        let mut f_main = ir::Function::export("main", &[], &[ir::Type::I64]);
        let c4 = f_main.i64_const(4);
        let ans = f_main.call(ext_a, &[c4], ir::Type::I64);
        f_main.ret(&[ans]);
        m_main.add_function(f_main);
        let art_main = compile(&m_main);

        // Lazy extraction (`whole_archive = false`) succeeds and skips `unused_dead.o`:
        let linked_art = link_with_archives(&[art_main.clone()], &[(&ar_bytes, false)], true)
            .expect("lazy archive link should pull needed_a and needed_b while skipping unused_dead");
        assert!(linked_art.symbols.iter().any(|s| s.name == "step_a"));
        assert!(linked_art.symbols.iter().any(|s| s.name == "step_b"));
        assert!(!linked_art.symbols.iter().any(|s| s.name == "unused_fn"));

        // Whole-archive (`whole_archive = true`) pulls `unused_dead.o` and fails on `missing_ext_sym`:
        assert_eq!(
            link_with_archives(&[art_main], &[(&ar_bytes, true)], true),
            Err(LinkError::UndefinedSymbol("missing_ext_sym".into()))
        );
    }

    // 2. Dead-section / dead-symbol garbage collection (`gc_unused_symbols`) & strip modes:
    {
        let target = ir::Target::x86_64_linux();
        let mut m = ir::Module::new("gc_test", target);
        let fid = m.add_source_file("src/gc.obs");

        let live_const = m.add_const("LIVE_CONST", &[42u8; 8], 8);
        let _dead_const = m.add_const("DEAD_CONST", &[99u8; 64], 8);
        let kept_sym = m.add_const("KEPT_USED_CONST", &[7u8; 8], 8);
        if let ir::SymKind::Const(ci) = m.symbols[kept_sym.index()].1 {
            m.consts[ci].attrs.used = true;
        }

        let mut f_helper = ir::Function::local("live_helper", &[], &[ir::Type::I64]);
        f_helper.set_source_loc(ir::SourceLoc::new(fid, 10, 1));
        let p_live = f_helper.ptr_sym(live_const, 0);
        let v_live = f_helper.i64_load(p_live, 0);
        f_helper.ret(&[v_live]);
        let helper_sym = m.add_function(f_helper);

        let dead_ext = m.add_extern_fn("dead_external_import", ir::CallConv::C, &[], &[ir::Type::I64], false);
        let mut f_dead = ir::Function::export("dead_exported_fn", &[], &[ir::Type::I64]);
        let v_dead = f_dead.call(dead_ext, &[], ir::Type::I64);
        f_dead.ret(&[v_dead]);
        m.add_function(f_dead);

        let mut f_start = ir::Function::export("_start", &[], &[ir::Type::I64]);
        f_start.set_source_loc(ir::SourceLoc::new(fid, 20, 1));
        let res = f_start.call(helper_sym, &[], ir::Type::I64);
        f_start.ret(&[res]);
        m.add_function(f_start);

        let mut art = compile_x86(&m);
        art.source_files = m.source_files.clone();
        obsidian_dwarf::attach_debug_and_unwind(&mut art);
        let orig_text_len = art.text.len();
        let orig_rodata_len = art.rodata.len();

        gc_unused_symbols(&mut art, &["_start"]);

        assert!(art.symbols.iter().any(|s| s.name == "_start"));
        assert!(art.symbols.iter().any(|s| s.name == "live_helper"));
        assert!(art.symbols.iter().any(|s| s.name == "LIVE_CONST"));
        assert!(art.symbols.iter().any(|s| s.name == "KEPT_USED_CONST"));
        assert!(!art.symbols.iter().any(|s| s.name == "dead_exported_fn"));
        assert!(!art.symbols.iter().any(|s| s.name == "DEAD_CONST"));
        assert!(!art.symbols.iter().any(|s| s.name == "dead_external_import"));
        assert!(art.text.len() < orig_text_len, ".text must shrink after GC");
        assert!(art.rodata.len() < orig_rodata_len, ".rodata must shrink after GC");

        // After GC removed `dead_external_import`, static executable linking now succeeds!
        let exe = link_executable(&[art.clone()], "_start").expect("static link after GC");
        assert_eq!(&exe[0..4], b"\x7FELF");

        // Test `StripMode::Debuginfo` and `StripMode::Symbols`:
        strip_artifact(&mut art, StripMode::Debuginfo);
        assert!(art.debug_line.is_empty() && art.debug_info.is_empty());
        assert!(!art.eh_frame.is_empty(), "eh_frame unwind must survive Debuginfo strip");

        // Clear relocs/unwinds as in a fully linked image and strip local symbols:
        art.relocs.clear();
        art.unwind_records.clear();
        strip_artifact(&mut art, StripMode::Symbols);
        assert!(!art.symbols.iter().any(|s| s.name == "live_helper" && !s.used));
        assert!(art.symbols.iter().any(|s| s.name == "_start"));
    }

    // 3. Verify `DT_RUNPATH` (ELF) and `LC_RPATH` + `LC_CODE_SIGNATURE` (Mach-O):
    {
        let mut m_elf = ir::Module::new("rpath_elf", ir::Target::x86_64_linux());
        let puts = m_elf.add_extern_fn("puts", ir::CallConv::C, &[ir::Type::Ptr], &[ir::Type::I32], false);
        let msg = m_elf.add_const("M", b"rp\0", 1);
        let mut f = ir::Function::export("_start", &[], &[ir::Type::I32]);
        let p = f.ptr_sym(msg, 0);
        let r = f.call(puts, &[p], ir::Type::I32);
        f.ret(&[r]);
        m_elf.add_function(f);
        let art_elf = compile_x86(&m_elf);

        let elf_dyn = link_dynamic_executable_with_rpaths(
            &[art_elf.clone()],
            "_start",
            &[DynamicLib::with_symbols("libc.so.6", &["puts"])],
            &["$ORIGIN/../lib", "/opt/obsidian/lib"],
        )
        .expect("ELF dynamic link with rpaths");
        assert!(
            elf_dyn
                .windows(b"$ORIGIN/../lib:/opt/obsidian/lib\0".len())
                .any(|w| w == b"$ORIGIN/../lib:/opt/obsidian/lib\0")
        );

        let elf_pie = link_pie_executable_with_rpaths(
            &[art_elf.clone()],
            "_start",
            &[DynamicLib::with_symbols("libc.so.6", &["puts"])],
            &["$ORIGIN/lib"],
        )
        .expect("ELF PIE link with rpaths");
        assert!(elf_pie.windows(b"$ORIGIN/lib\0".len()).any(|w| w == b"$ORIGIN/lib\0"));

        let elf_so = link_shared_library_with_rpaths(
            &[art_elf],
            "librp.so",
            &[DynamicLib::with_symbols("libc.so.6", &["puts"])],
            &["$ORIGIN"],
        )
        .expect("ELF .so link with rpaths");
        assert!(elf_so.windows(b"$ORIGIN\0".len()).any(|w| w == b"$ORIGIN\0"));

        let mut m_mac = ir::Module::new("rpath_mac", ir::Target::aarch64_macos());
        let puts_m = m_mac.add_extern_fn("puts", ir::CallConv::C, &[ir::Type::Ptr], &[ir::Type::I32], false);
        let msg_m = m_mac.add_const("M", b"mac\0", 1);
        let mut fm = ir::Function::export("main", &[], &[ir::Type::I32]);
        let pm = fm.ptr_sym(msg_m, 0);
        let rm = fm.call(puts_m, &[pm], ir::Type::I32);
        fm.ret(&[rm]);
        m_mac.add_function(fm);
        let art_mac = compile_aarch64(&m_mac);

        let mac_pie = link_pie_executable_with_rpaths(
            &[art_mac],
            "main",
            &[DynamicLib::with_symbols("/usr/lib/libSystem.B.dylib", &["puts"])],
            &["@executable_path/../Frameworks"],
        )
        .expect("Mach-O PIE link with rpaths");
        // Check LC_RPATH (0x8000_001C), LC_CODE_SIGNATURE (0x0000_001D), and CSMAGIC_EMBEDDED_SIGNATURE (0xFADE_0CC0 BE):
        assert!(mac_pie.windows(4).any(|w| w == 0x8000_001Cu32.to_le_bytes()));
        assert!(mac_pie.windows(4).any(|w| w == 0x0000_001Du32.to_le_bytes()));
        assert!(mac_pie.windows(4).any(|w| w == 0xFADE_0CC0u32.to_be_bytes()));
        assert!(
            mac_pie
                .windows(b"@executable_path/../Frameworks\0".len())
                .any(|w| w == b"@executable_path/../Frameworks\0")
        );
    }
}
