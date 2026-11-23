#[allow(unused_imports)]
use crate::{emit_relocatable_object, link_executable, merge_artifacts, LinkError};
#[allow(unused_imports)]
use obsidian_codegen_x86::compile_module as compile_x86;
use obsidian_ir as ir;

#[test]
fn test_dynamic_linking_elf_pe_and_macho() {
    use crate::{link_dynamic_executable, DynamicLib};
    use obsidian_codegen_aarch64::compile_module as compile_aarch64;

    // 1. Linux x86_64 dynamic ELF importing `puts` and `exit` from `libc.so.6`:
    {
        let mut m = ir::Module::new("dyn_elf", ir::Target::x86_64_linux());
        let puts_sym = m.add_extern_fn("puts", ir::CallConv::C, &[ir::Type::Ptr], &[ir::Type::I32], false);
        let exit_sym = m.add_extern_fn("exit", ir::CallConv::C, &[ir::Type::I32], &[], false);
        let msg = m.add_const("MSG", b"hi\0", 1);

        let mut f = ir::Function::export("_start", &[], &[]);
        let p = f.ptr_sym(msg, 0);
        let _ = f.call(puts_sym, &[p], ir::Type::I32);
        let zero = f.i32_const(0);
        let _ = f.call(exit_sym, &[zero], ir::Type::Void);
        f.ret(&[]);
        m.add_function(f);

        let art = compile_x86(&m);
        // Missing `exit` must return UndefinedSymbol("exit"):
        assert_eq!(
            link_dynamic_executable(&[art.clone()], "_start", &[DynamicLib::with_symbols("libc.so.6", &["puts"])]),
            Err(LinkError::UndefinedSymbol("exit".into()))
        );
        let elf = link_dynamic_executable(
            &[art],
            "_start",
            &[DynamicLib::with_symbols("libc.so.6", &["puts", "exit"])],
        )
        .expect("dynamic ELF link");
        assert_eq!(&elf[0..4], b"\x7FELF");
        // 5 Program Headers: PT_PHDR, PT_INTERP, PT_LOAD(RX), PT_LOAD(RW), PT_DYNAMIC
        assert_eq!(u16::from_le_bytes([elf[56], elf[57]]), 5);
        assert!(elf.windows(b"/lib64/ld-linux-x86-64.so.2".len()).any(|w| w == b"/lib64/ld-linux-x86-64.so.2"));
        assert!(elf.windows(b"libc.so.6".len()).any(|w| w == b"libc.so.6"));
        assert!(elf.windows(b"puts\0".len()).any(|w| w == b"puts\0"));
        assert!(elf.windows(b"exit\0".len()).any(|w| w == b"exit\0"));
    }

    // 2. Linux AArch64 dynamic ELF importing `puts` from `libc.so.6`:
    {
        let mut m = ir::Module::new("dyn_elf_arm64", ir::Target::aarch64_linux());
        let puts_sym = m.add_extern_fn("puts", ir::CallConv::C, &[ir::Type::Ptr], &[ir::Type::I32], false);
        let msg = m.add_const("MSG", b"hi\0", 1);
        let mut f = ir::Function::export("_start", &[], &[ir::Type::I32]);
        let p = f.ptr_sym(msg, 0);
        let r = f.call(puts_sym, &[p], ir::Type::I32);
        f.ret(&[r]);
        m.add_function(f);

        let art = compile_aarch64(&m);
        let elf = link_dynamic_executable(&[art], "_start", &[DynamicLib::wildcard("libc.so.6")])
            .expect("dynamic AArch64 ELF link");
        assert!(elf.windows(b"/lib/ld-linux-aarch64.so.1".len()).any(|w| w == b"/lib/ld-linux-aarch64.so.1"));
    }

    // 3. Windows x86_64 dynamic PE32+ `.exe` importing `ExitProcess` from `kernel32.dll`:
    {
        let mut m = ir::Module::new("dyn_pe", ir::Target::x86_64_windows());
        let exit_sym = m.add_extern_fn("ExitProcess", ir::CallConv::C, &[ir::Type::I32], &[], false);
        let mut f = ir::Function::export("mainCRTStartup", &[], &[]);
        let code = f.i32_const(42);
        let _ = f.call(exit_sym, &[code], ir::Type::Void);
        f.ret(&[]);
        m.add_function(f);

        let art = compile_x86(&m);
        let pe = link_dynamic_executable(
            &[art],
            "mainCRTStartup",
            &[DynamicLib::with_symbols("kernel32.dll", &["ExitProcess"])],
        )
        .expect("dynamic PE32+ link");
        assert_eq!(&pe[0..2], b"MZ");
        assert_eq!(&pe[64..68], b"PE\0\0");
        // NumberOfSections == 4 (.text, .rdata, .data, .idata)
        assert_eq!(u16::from_le_bytes([pe[70], pe[71]]), 4);
        // DataDirectory[1] (Import Table) RVA & Size must be non-zero (offset = 64 + 4 + 20 + 112 + 8 = 208):
        let imp_rva = u32::from_le_bytes([pe[208], pe[209], pe[210], pe[211]]);
        let imp_sz = u32::from_le_bytes([pe[212], pe[213], pe[214], pe[215]]);
        assert!(imp_rva >= 0x4000 && imp_sz >= 40, "expected valid Import Directory");
        // DataDirectory[12] (IAT) RVA & Size must be non-zero (offset = 200 + 12*8 = 296):
        let iat_rva = u32::from_le_bytes([pe[296], pe[297], pe[298], pe[299]]);
        let iat_sz = u32::from_le_bytes([pe[300], pe[301], pe[302], pe[303]]);
        assert!(iat_rva >= 0x4000 && iat_sz >= 16, "expected valid IAT Directory");
        assert!(pe.windows(b"kernel32.dll\0".len()).any(|w| w == b"kernel32.dll\0"));
        assert!(pe.windows(b"ExitProcess\0".len()).any(|w| w == b"ExitProcess\0"));
    }
}

#[test]
fn test_shared_libraries_and_pie_elf_pe_macho() {
    use crate::{link_pie_executable, link_shared_library, DynamicLib};
    use obsidian_codegen_aarch64::compile_module as compile_aarch64;

    // 1. Linux x86_64 `.so` (`ET_DYN` + `DT_SONAME` + `.dynsym` exports + `.rela.dyn` GLOB_DAT & RELATIVE):
    {
        let mut m = ir::Module::new("math_so", ir::Target::x86_64_linux());
        let puts_sym = m.add_extern_fn("puts", ir::CallConv::C, &[ir::Type::Ptr], &[ir::Type::I32], false);
        let msg = m.add_const("MSG", b"so\0", 1);

        let mut f_add = ir::Function::export("add_two", &[ir::Type::I64], &[ir::Type::I64]);
        let [vx] = f_add.params();
        let v2 = f_add.i64_add_imm(vx, 2);
        f_add.ret(&[v2]);
        let add_sym = m.add_function(f_add);

        // Global pointer table in `.data` holding `&add_two` -> triggers `R_X86_64_RELATIVE`!
        let _fp_tbl = m.add_global_bytes_with_linkage(
            "FN_PTR_TBL",
            &[0u8; 8],
            8,
            &[ir::DataReloc { offset: 0, sym: add_sym, addend: 0 }],
            ir::Linkage::Export,
            false,
        );

        let mut f_say = ir::Function::export("say_so", &[], &[ir::Type::I32]);
        let p = f_say.ptr_sym(msg, 0);
        let r = f_say.call(puts_sym, &[p], ir::Type::I32);
        f_say.ret(&[r]);
        m.add_function(f_say);

        let art = compile_x86(&m);
        let so = link_shared_library(
            &[art],
            "libmath.so.1",
            &[DynamicLib::with_symbols("libc.so.6", &["puts"])],
        )
        .expect("ELF .so link");

        assert_eq!(&so[0..4], b"\x7FELF");
        // e_type == ET_DYN (3)
        assert_eq!(u16::from_le_bytes([so[16], so[17]]), 3);
        // e_entry == 0 for shared library
        assert_eq!(u64::from_le_bytes(so[24..32].try_into().unwrap()), 0);
        // 4 program headers (no PT_INTERP)
        assert_eq!(u16::from_le_bytes([so[56], so[57]]), 4);
        assert!(so.windows(b"libmath.so.1\0".len()).any(|w| w == b"libmath.so.1\0"));
        assert!(so.windows(b"add_two\0".len()).any(|w| w == b"add_two\0"));
        assert!(so.windows(b"say_so\0".len()).any(|w| w == b"say_so\0"));
        assert!(so.windows(b"FN_PTR_TBL\0".len()).any(|w| w == b"FN_PTR_TBL\0"));
        assert!(so.windows(b"puts\0".len()).any(|w| w == b"puts\0"));
    }

    // 2. Linux x86_64 & AArch64 PIE executables (`ET_DYN` + `PT_INTERP` + non-zero `e_entry` + `DF_1_PIE`):
    for target in [ir::Target::x86_64_linux(), ir::Target::aarch64_linux()] {
        let mut m = ir::Module::new("pie_exe", target);
        let puts_sym = m.add_extern_fn("puts", ir::CallConv::C, &[ir::Type::Ptr], &[ir::Type::I32], false);
        let msg = m.add_const("MSG", b"pie\0", 1);
        let mut f = ir::Function::export("_start", &[], &[ir::Type::I32]);
        let p = f.ptr_sym(msg, 0);
        let r = f.call(puts_sym, &[p], ir::Type::I32);
        f.ret(&[r]);
        m.add_function(f);

        let art = if target.arch == ir::Arch::AArch64 {
            compile_aarch64(&m)
        } else {
            compile_x86(&m)
        };
        let pie = link_pie_executable(
            &[art],
            "_start",
            &[DynamicLib::with_symbols("libc.so.6", &["puts"])],
        )
        .expect("ELF PIE link");

        assert_eq!(&pie[0..4], b"\x7FELF");
        // e_type == ET_DYN (3)
        assert_eq!(u16::from_le_bytes([pie[16], pie[17]]), 3);
        // Non-zero e_entry inside RX segment
        let entry = u64::from_le_bytes(pie[24..32].try_into().unwrap());
        assert!(entry > 0, "PIE executable must have non-zero e_entry");
        // 5 program headers (includes PT_INTERP)
        assert_eq!(u16::from_le_bytes([pie[56], pie[57]]), 5);
        // Check DT_FLAGS_1 (0x6ffffffb) + DF_1_PIE (0x0800_0000) pair exists:
        let mut expected_tag = [0u8; 16];
        expected_tag[0..8].copy_from_slice(&0x6FFF_FFFBu64.to_le_bytes());
        expected_tag[8..16].copy_from_slice(&0x0800_0000u64.to_le_bytes());
        assert!(pie.windows(16).any(|w| w == expected_tag), "missing DT_FLAGS_1=DF_1_PIE");
    }

    // 3. Windows x86_64 PE32+ `.dll` (`IMAGE_FILE_DLL` + `.edata` sorted exports + `.idata`):
    {
        let mut m = ir::Module::new("win_math_dll", ir::Target::x86_64_windows());
        let ext_fn = m.add_extern_fn("GetLastError", ir::CallConv::C, &[], &[ir::Type::I32], false);

        // Intentionally define exports out of alphabetical order (`zeta`, `alpha`, `beta`)
        // to prove `.edata` sorts Export Name Pointer Table lexicographically!
        let mut f_z = ir::Function::export("zeta", &[ir::Type::I64], &[ir::Type::I64]);
        let [vz] = f_z.params();
        f_z.ret(&[vz]);
        m.add_function(f_z);

        let mut f_a = ir::Function::export("alpha", &[], &[ir::Type::I32]);
        let r = f_a.call(ext_fn, &[], ir::Type::I32);
        f_a.ret(&[r]);
        m.add_function(f_a);

        let mut f_b = ir::Function::export("beta", &[ir::Type::I64], &[ir::Type::I64]);
        let [vb] = f_b.params();
        let vb2 = f_b.i64_add_imm(vb, 1);
        f_b.ret(&[vb2]);
        m.add_function(f_b);

        let art = compile_x86(&m);
        let dll = link_shared_library(
            &[art],
            "math.dll",
            &[DynamicLib::with_symbols("kernel32.dll", &["GetLastError"])],
        )
        .expect("Windows .dll link");

        assert_eq!(&dll[0..2], b"MZ");
        assert_eq!(&dll[64..68], b"PE\0\0");
        // Characteristics at offset 64 + 4 + 18 = 86 must include IMAGE_FILE_DLL (0x2000):
        let chars = u16::from_le_bytes([dll[86], dll[87]]);
        assert_ne!(chars & 0x2000, 0, "expected IMAGE_FILE_DLL flag");
        // 5 sections: .text, .rdata, .data, .edata, .idata
        assert_eq!(u16::from_le_bytes([dll[70], dll[71]]), 5);
        // DataDirectory[0] (Export Table) at offset 200:
        let exp_rva = u32::from_le_bytes([dll[200], dll[201], dll[202], dll[203]]);
        let exp_sz = u32::from_le_bytes([dll[204], dll[205], dll[206], dll[207]]);
        assert!(exp_rva >= 0x4000 && exp_sz >= 40, "expected valid Export Directory");
        // DataDirectory[1] (Import Table) at offset 208:
        let imp_rva = u32::from_le_bytes([dll[208], dll[209], dll[210], dll[211]]);
        let imp_sz = u32::from_le_bytes([dll[212], dll[213], dll[214], dll[215]]);
        assert!(imp_rva > exp_rva && imp_sz >= 40, "expected valid Import Directory");
        // Verify `.edata` section header exists & exported names appear in sorted order:
        assert!(dll.windows(6).any(|w| w == b".edata"));
        let pos_alpha = dll.windows(6).position(|w| w == b"alpha\0").unwrap();
        let pos_beta = dll.windows(5).position(|w| w == b"beta\0").unwrap();
        let pos_zeta = dll.windows(5).position(|w| w == b"zeta\0").unwrap();
        assert!(pos_alpha < pos_beta && pos_beta < pos_zeta, "exports must be sorted lexicographically");
    }

    // 4. Mach-O ARM64 `.dylib` (`MH_DYLIB` + `LC_ID_DYLIB` + Export Trie) & chained-fixups PIE:
    {
        let mut m = ir::Module::new("mac_shared", ir::Target::aarch64_macos());
        let puts_sym = m.add_extern_fn("puts", ir::CallConv::C, &[ir::Type::Ptr], &[ir::Type::I32], false);
        let msg = m.add_const("M", b"mac\0", 1);
        let mut f = ir::Function::export("main", &[], &[ir::Type::I32]);
        let p = f.ptr_sym(msg, 0);
        let r = f.call(puts_sym, &[p], ir::Type::I32);
        f.ret(&[r]);
        m.add_function(f);

        let art = compile_aarch64(&m);
        let dylib = link_shared_library(
            &[art.clone()],
            "@rpath/libmac_shared.dylib",
            &[DynamicLib::with_symbols("/usr/lib/libSystem.B.dylib", &["puts"])],
        )
        .expect("Mach-O .dylib link");
        assert_eq!(u32::from_le_bytes(dylib[0..4].try_into().unwrap()), 0xFEED_FACF);
        assert_eq!(u32::from_le_bytes(dylib[12..16].try_into().unwrap()), 0x6); // MH_DYLIB
        assert!(dylib.windows(b"@rpath/libmac_shared.dylib\0".len()).any(|w| w == b"@rpath/libmac_shared.dylib\0"));

        let pie = link_pie_executable(
            &[art],
            "main",
            &[DynamicLib::with_symbols("/usr/lib/libSystem.B.dylib", &["puts"])],
        )
        .expect("Mach-O chained-fixups PIE link");
        assert_eq!(u32::from_le_bytes(pie[0..4].try_into().unwrap()), 0xFEED_FACF);
        assert_eq!(u32::from_le_bytes(pie[12..16].try_into().unwrap()), 0x2); // MH_EXECUTE
        // Check LC_DYLD_CHAINED_FIXUPS (0x80000034) and LC_DYLD_EXPORTS_TRIE (0x80000033) load commands exist:
        assert!(pie.windows(4).any(|w| w == 0x8000_0034u32.to_le_bytes()));
        assert!(pie.windows(4).any(|w| w == 0x8000_0033u32.to_le_bytes()));
    }
}

#[test]
fn test_symbol_visibility_hidden_protected_across_elf_macho_pe() {
    use crate::link_shared_library;
    use obsidian_codegen_aarch64::compile_module as compile_aarch64;

    // 1. `.obs` text formatting & round-trip parsing of `hidden` and `protected`:
    let mut m_ir = ir::Module::new("vis_ir", ir::Target::x86_64_linux());
    let mut fh = ir::Function::export("hidden_fn", &[], &[ir::Type::I64]);
    fh.set_visibility(ir::Visibility::Hidden);
    let c1 = fh.i64_const(1);
    fh.ret(&[c1]);
    m_ir.add_function(fh);

    let mut fp = ir::Function::export("prot_fn", &[], &[ir::Type::I64]);
    fp.set_visibility(ir::Visibility::Protected);
    let c2 = fp.i64_const(2);
    fp.ret(&[c2]);
    m_ir.add_function(fp);

    let printed = alloc::format!("{m_ir}");
    assert!(printed.contains("export hidden fn @hidden_fn("));
    assert!(printed.contains("export protected fn @prot_fn("));
    let reparsed = ir::parse_module(&printed).expect("parse visibility");
    assert_eq!(reparsed.functions[0].attrs.visibility, ir::Visibility::Hidden);
    assert_eq!(
        reparsed.functions[1].attrs.visibility,
        ir::Visibility::Protected
    );

    // 2. Cross-module `Hidden` helper called by `Default` public API in ELF `.so`, Windows `.dll`, and Mach-O `.dylib`:
    for target in [
        ir::Target::x86_64_linux(),
        ir::Target::x86_64_windows(),
        ir::Target::aarch64_macos(),
    ] {
        let mut mod_a = ir::Module::new("mod_a", target);
        let mut secret =
            ir::Function::export("internal_secret_helper", &[ir::Type::I64], &[ir::Type::I64]);
        secret.set_visibility(ir::Visibility::Hidden);
        let [x] = secret.params();
        let y = secret.i64_add_imm(x, 42);
        secret.ret(&[y]);
        mod_a.add_function(secret);

        let mut mod_b = ir::Module::new("mod_b", target);
        let ext_secret = mod_b.add_extern_fn(
            "internal_secret_helper",
            ir::CallConv::C,
            &[ir::Type::I64],
            &[ir::Type::I64],
            false,
        );
        let mut pub_api =
            ir::Function::export("public_api_entry", &[ir::Type::I64], &[ir::Type::I64]);
        let [p] = pub_api.params();
        let r = pub_api.call(ext_secret, &[p], ir::Type::I64);
        pub_api.ret(&[r]);
        mod_b.add_function(pub_api);

        let (art_a, art_b) = if target.arch == ir::Arch::AArch64 {
            (compile_aarch64(&mod_a), compile_aarch64(&mod_b))
        } else {
            (compile_x86(&mod_a), compile_x86(&mod_b))
        };

        let shlib = link_shared_library(&[art_a, art_b], "libvis", &[])
            .expect("link shared library with cross-module Hidden symbol");

        // `public_api_entry` MUST be exported, while `internal_secret_helper` MUST NOT appear in dynamic exports!
        assert!(
            shlib
                .windows(b"public_api_entry".len())
                .any(|w| w == b"public_api_entry")
        );
        if target.obj_format != ir::ObjFormat::MachO {
            // In ELF `.so` (which has only `.dynstr`) and PE `.dll` (which has only `.edata`),
            // `internal_secret_helper` is completely absent from the binary's dynamic export strings!
            assert!(
                !shlib
                    .windows(b"internal_secret_helper".len())
                    .any(|w| w == b"internal_secret_helper"),
                "Hidden symbol must be excluded from dynamic export table on {:?}",
                target.obj_format
            );
        }
    }
}
