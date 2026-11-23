#[allow(unused_imports)]
use crate::{compile_module_to_artifact, compile_module_to_asm, compile_module_to_asm_with_syntax, compile_module_to_object, ir, obj, opt, AsmSyntax};

#[test]
fn test_all_six_host_targets_dispatch() {
    let targets = [
        ir::Target::x86_64_linux(),
        ir::Target::x86_64_macos(),
        ir::Target::x86_64_windows(),
        ir::Target::aarch64_linux(),
        ir::Target::aarch64_macos(),
        ir::Target::aarch64_windows(),
    ];
    for target in targets {
        let mut m = ir::Module::new("dispatch_test", target);
        let mut f = ir::Function::export("add_one", &[ir::Type::I64], &[ir::Type::I64]);
        let [x] = f.params();
        let y = f.i64_add_imm(x, 1);
        f.ret(&[y]);
        m.add_function(f);

        let obj_bytes = compile_module_to_object(&m);
        assert!(!obj_bytes.is_empty());
    }
}

#[test]
fn test_all_six_host_targets_tls_object_emission() {
    let targets = [
        ir::Target::x86_64_linux(),
        ir::Target::x86_64_macos(),
        ir::Target::x86_64_windows(),
        ir::Target::aarch64_linux(),
        ir::Target::aarch64_macos(),
        ir::Target::aarch64_windows(),
    ];
    for target in targets {
        let mut m = ir::Module::new("tls_dispatch", target);
        let tls_init = m.add_tls_bytes_with_linkage(
            "TL_INIT",
            &42i64.to_le_bytes(),
            8,
            &[],
            ir::Linkage::Export,
        );
        let tls_zero = m.add_tls_bytes_with_linkage(
            "TL_ZERO",
            &0i64.to_le_bytes(),
            8,
            &[],
            ir::Linkage::Local,
        );
        let mut f = ir::Function::export("read_tls", &[], &[ir::Type::I64]);
        let p1 = f.ptr_sym(tls_init, 0);
        let p2 = f.ptr_sym(tls_zero, 0);
        let v1 = f.i64_load(p1, 0);
        let v2 = f.i64_load(p2, 0);
        let s = f.i64_add(v1, v2);
        f.ret(&[s]);
        m.add_function(f);

        let obj_bytes = compile_module_to_object(&m);
        assert!(!obj_bytes.is_empty());
    }
}

#[test]
fn test_emulated_tls_x86_and_aarch64_android() {
    use crate::{compile_module_to_artifact, obj};

    for target in [ir::Target::x86_64_android(), ir::Target::aarch64_android()] {
        assert_eq!(target.tls_model, ir::TlsModel::Emulated);
        let mut m = ir::Module::new("emutls_mod", target);
        let tl_init = m.add_tls_bytes_with_linkage(
            "TL_INIT",
            &0x1122_3344_5566_7788u64.to_le_bytes(),
            8,
            &[],
            ir::Linkage::Export,
        );
        let tl_zero = m.add_tls_bytes_with_linkage(
            "TL_ZERO",
            &0u64.to_le_bytes(),
            8,
            &[],
            ir::Linkage::Local,
        );
        let mut f = ir::Function::export("read_emutls", &[], &[ir::Type::I64]);
        let p1 = f.ptr_sym(tl_init, 0);
        let p2 = f.ptr_sym(tl_zero, 0);
        let v1 = f.i64_load(p1, 0);
        let v2 = f.i64_load(p2, 0);
        let sum = f.i64_add(v1, v2);
        f.ret(&[sum]);
        m.add_function(f);

        let art = compile_module_to_artifact(&m);
        // Verify `__emutls_v.TL_INIT`, `__emutls_t.TL_INIT`, `__emutls_v.TL_ZERO`, `__emutls_get_address`:
        assert!(art.symbols.iter().any(|s| s.name == "__emutls_v.TL_INIT" && s.section == Some(obj::SectionId::Data)));
        assert!(art.symbols.iter().any(|s| s.name == "__emutls_t.TL_INIT" && s.section == Some(obj::SectionId::Rodata)));
        assert!(art.symbols.iter().any(|s| s.name == "__emutls_v.TL_ZERO" && s.section == Some(obj::SectionId::Data)));
        assert!(!art.symbols.iter().any(|s| s.name == "__emutls_t.TL_ZERO"));
        let get_addr_idx = art
            .symbols
            .iter()
            .position(|s| s.name == "__emutls_get_address" && s.section.is_none())
            .expect("must import __emutls_get_address");
        assert!(
            art.relocs
                .iter()
                .filter(|r| r.section == obj::SectionId::Text && r.sym.index() == get_addr_idx)
                .count()
                >= 2,
            "must emit call relocs to __emutls_get_address for both TLS accesses"
        );
        // Data relocation at offset 24 of `__emutls_v.TL_INIT` must point to `__emutls_t.TL_INIT`:
        let v_init = art.symbols.iter().find(|s| s.name == "__emutls_v.TL_INIT").unwrap();
        let t_init_idx = art.symbols.iter().position(|s| s.name == "__emutls_t.TL_INIT").unwrap();
        assert!(art.relocs.iter().any(|r| {
            r.section == obj::SectionId::Data
                && r.offset == v_init.offset + 24
                && r.sym.index() == t_init_idx
                && r.kind == obj::RelocKind::Abs64
        }));
    }
}
