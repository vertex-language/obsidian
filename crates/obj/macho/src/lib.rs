#![no_std]
#![doc = include_str!("../README.md")]

extern crate alloc;

pub mod defs;
pub mod tbd;
pub mod writer;

pub use crate::tbd::{parse_tbd, TbdLibrary};
pub use crate::writer::{
    adhoc_code_signature_size, build_adhoc_code_signature, chained_ptr_64_bind,
    emit_chained_executable_macho, emit_chained_executable_macho_with_rpaths, emit_dylib_macho,
    emit_dylib_macho_with_rpaths, emit_dynamic_executable_macho,
    emit_dynamic_executable_macho_with_rpaths, emit_executable_macho, emit_relocatable_macho,
    emit_macho_image, emit_universal_macho, encode_chained_fixups, encode_export_trie, read_relocatable_macho,
    sha256, ImageDylib, ImageError, ImageOptions,
};

#[cfg(test)]
mod tests {
    use crate::{defs::*, emit_relocatable_macho, emit_universal_macho};
    use obsidian_codegen_aarch64::compile_module as compile_aarch64;
    use obsidian_codegen_x86::compile_module as compile_x86;
    use obsidian_ir as ir;

    #[test]
    fn test_arm64_and_x86_64_macho_object_generation() {
        let mut m = ir::Module::new("macho_test", ir::Target::aarch64_macos());
        let ext = m.add_extern_fn("puts", ir::CallConv::C, &[ir::Type::Ptr], &[ir::Type::I32], false);
        let msg = m.add_const("MSG", b"hello\0", 1);

        let mut f = ir::Function::export("say_hi", &[], &[ir::Type::I32]);
        let ptr = f.ptr_sym(msg, 0);
        let res = f.call(ext, &[ptr], ir::Type::I32);
        f.ret(&[res]);
        m.add_function(f);

        let art = compile_aarch64(&m);
        let macho = emit_relocatable_macho(&art);
        assert_eq!(u32::from_le_bytes(macho[0..4].try_into().unwrap()), MH_MAGIC_64);
        assert_eq!(u32::from_le_bytes(macho[4..8].try_into().unwrap()), CPU_TYPE_ARM64);
        assert_eq!(u32::from_le_bytes(macho[12..16].try_into().unwrap()), MH_OBJECT);

        let mut m_x86 = ir::Module::new("macho_x86", ir::Target::x86_64_macos());
        let mut fx = ir::Function::export("id", &[ir::Type::I64], &[ir::Type::I64]);
        let [vx] = fx.params();
        fx.ret(&[vx]);
        m_x86.add_function(fx);

        let macho_x86 = emit_relocatable_macho(&compile_x86(&m_x86));
        let fat = emit_universal_macho(&macho_x86, &macho);
        assert_eq!(u32::from_be_bytes(fat[0..4].try_into().unwrap()), FAT_MAGIC);
    }

    /// dyld maps every page `dyld_chained_starts_in_segment` lists from the
    /// file, so a segment whose `.bss` runs past its file contents must list
    /// only its file-backed pages: listing the rest maps `__LINKEDIT` over
    /// the zero-fill (seen as a never-ending `OnceLock` wait in a program).
    #[test]
    fn image_chain_starts_list_only_file_backed_pages() {
        use crate::{emit_macho_image, ImageDylib, ImageOptions};
        use obsidian_obj::{Artifact, Reloc, RelocKind, SectionId};

        let mut art = Artifact::new("t", ir::Target::aarch64_macos());
        // main: mov w0, #0; ret
        let main = art.define_function("main", ir::Linkage::Export, 4, 0, &[0x00, 0x00, 0x80, 0x52, 0xc0, 0x03, 0x5f, 0xd6]);
        art.define_data_non_bss("ptr", ir::Linkage::Local, 8, &[0; 8]);
        art.add_reloc(Reloc { section: SectionId::Data, offset: 0, sym: main, kind: RelocKind::Abs64, addend: 0 });
        art.define_bss("zeros", ir::Linkage::Local, 8, 0x10000);
        let dylibs = [ImageDylib { install_name: "/usr/lib/libSystem.B.dylib", exports: None }];
        let opts = ImageOptions { entry: "main", dylibs: &dylibs, rpaths: &[], min_os: 0x000b_0000, sdk: 0x000b_0000, ident: "t" };
        let image = emit_macho_image(&art, &opts).unwrap();

        let u32_at = |o: usize| u32::from_le_bytes(image[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(image[o..o + 8].try_into().unwrap());
        let mut segments = alloc::vec::Vec::new(); // (vmsize, filesize), in load-command order
        let mut fixups = None;
        let mut at = 32;
        for _ in 0..u32_at(16) {
            match u32_at(at) {
                LC_SEGMENT_64 => segments.push((u64_at(at + 32), u64_at(at + 48))),
                LC_DYLD_CHAINED_FIXUPS => fixups = Some(u32_at(at + 8) as usize),
                _ => {}
            }
            at += u32_at(at + 4) as usize;
        }
        let header = fixups.expect("no LC_DYLD_CHAINED_FIXUPS");
        let starts = header + u32_at(header + 4) as usize;
        assert_eq!(u32_at(starts) as usize, segments.len());
        let mut checked_data = false;
        for (i, &(vmsize, filesize)) in segments.iter().enumerate() {
            let off = u32_at(starts + 4 + 4 * i) as usize;
            if off == 0 {
                continue;
            }
            let seg = starts + off;
            let page_size = u64::from(u16::from_le_bytes(image[seg + 4..seg + 6].try_into().unwrap()));
            let page_count = u64::from(u16::from_le_bytes(image[seg + 20..seg + 22].try_into().unwrap()));
            assert!(page_count * page_size <= filesize, "segment {i}: {page_count} pages listed, {filesize:#x} bytes in the file");
            checked_data |= vmsize > filesize;
        }
        assert!(checked_data, "no segment with zero-fill past its file contents");
    }

    #[test]
    fn sha256_matches_the_standard_test_vectors() {
        fn hex(d: [u8; 32]) -> alloc::string::String {
            d.iter().map(|b| alloc::format!("{b:02x}")).collect()
        }
        assert_eq!(hex(crate::sha256(b"")), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(hex(crate::sha256(b"abc")), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(
            hex(crate::sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        // Long enough for the block loop (the SHA-256 instructions on Apple Silicon).
        let million_a = alloc::vec![b'a'; 1_000_000];
        assert_eq!(hex(crate::sha256(&million_a)), "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
    }
}
