#![no_std]
#![doc = include_str!("../README.md")]

extern crate alloc;

pub mod defs;
pub mod leb;
pub mod module;
pub mod writer;

pub use crate::defs::{ExportKind, ValType, WasmRelocType};
pub use crate::module::{
    ConstExpr, DataSegment, ElementSegment, Export, FuncBody, FuncType, GlobalDef, GlobalType,
    Import, ImportDesc, Limits, LinkingSection, TableType, WasmComdat, WasmModule, WasmReloc,
    WasmSegmentInfo, WasmSymbol,
};
pub use crate::writer::emit_relocatable_wasm;

#[cfg(test)]
mod tests {
    use alloc::string::String;
    use alloc::vec;
    use alloc::vec::Vec;
    use obsidian_ir::{Linkage, Target};
    use obsidian_obj::{Artifact, Reloc, RelocKind, SectionId};

    use crate::defs::*;
    use crate::leb::{push_sleb128_i32_fixed5, push_uleb128_u32_fixed5};
    use crate::*;

    #[test]
    fn test_wasm_module_all_core_sections_encode() {
        let mut m = WasmModule::new();
        let ty_log = m.add_type(FuncType::new(&[ValType::I32], &[]));
        let ty_add = m.add_type(FuncType::new(&[ValType::I32, ValType::I32], &[ValType::I32]));
        // Deduplication check: adding the same signature returns the same type index:
        assert_eq!(
            m.add_type(FuncType::new(&[ValType::I32, ValType::I32], &[ValType::I32])),
            ty_add
        );

        let imp_log = m.add_import_function("env", "log_i32", ty_log);
        assert_eq!(imp_log, 0);

        let mem_idx = m.add_memory(Limits::new(1, Some(4)));
        assert_eq!(mem_idx, 0);

        let glob_idx = m.add_global(
            GlobalType {
                val_type: ValType::I32,
                mutable: true,
            },
            ConstExpr::I32Const(100),
        );
        assert_eq!(glob_idx, 0);

        // fn add_and_bump(a: i32, b: i32) -> i32 {
        //   let sum = a + b + global[0];
        //   log_i32(sum);
        //   sum
        // }
        let body = FuncBody::new(
            &[(1, ValType::I32)], // local 2: i32
            &[
                0x20, 0x00, // local.get 0
                0x20, 0x01, // local.get 1
                0x6A,       // i32.add
                0x23, 0x00, // global.get 0
                0x6A,       // i32.add
                0x22, 0x02, // local.tee 2
                0x10, 0x00, // call 0 (log_i32)
                0x20, 0x02, // local.get 2
            ],
        );
        let fn_idx = m.add_function(ty_add, body);
        assert_eq!(fn_idx, 1);

        m.add_export("memory", ExportKind::Memory, mem_idx);
        m.add_export("counter", ExportKind::Global, glob_idx);
        m.add_export("add_and_bump", ExportKind::Function, fn_idx);
        m.add_data_segment(DataSegment::active_mem0(0, b"hello wasm!\0".to_vec()));

        let bytes = m.encode();
        assert_eq!(&bytes[0..4], &WASM_MAGIC);
        assert_eq!(&bytes[4..8], &WASM_VERSION);

        // Walk section IDs to confirm exact spec ascending order:
        // Type(1), Import(2), Function(3), Memory(5), Global(6), Export(7), Code(10), Data(11)
        let mut sec_ids = Vec::new();
        let mut i = 8usize;
        while i < bytes.len() {
            let sid = bytes[i];
            i += 1;
            let mut size = 0u32;
            let mut shift = 0u32;
            loop {
                let b = bytes[i];
                i += 1;
                size |= ((b & 0x7F) as u32) << shift;
                if (b & 0x80) == 0 {
                    break;
                }
                shift += 7;
            }
            sec_ids.push(sid);
            i += size as usize;
        }
        assert_eq!(i, bytes.len());
        assert_eq!(
            sec_ids,
            vec![
                SEC_TYPE,
                SEC_IMPORT,
                SEC_FUNCTION,
                SEC_MEMORY,
                SEC_GLOBAL,
                SEC_EXPORT,
                SEC_CODE,
                SEC_DATA,
            ]
        );
    }

    #[test]
    fn test_wasm_relocatable_linking_v2_and_reloc_sections() {
        let mut art = Artifact::new("wasm_obj", Target::wasm32_wasi());
        let imp_sym = art.declare_import("ext_helper");
        let ro_sym = art.define_rodata("GREETING", Linkage::Local, 4, b"hello\0");

        // Raw Wasm function body with 5-byte relocatable call & i32.const address:
        //   0x00 (0 locals)
        //   0x41 <5-byte sleb addr> (i32.const @GREETING)
        //   0x1A (drop)
        //   0x10 <5-byte uleb fn_idx> (call @ext_helper)
        //   0x0B (end)
        let mut body = vec![0x00, 0x41];
        let data_rel_off = body.len() as u32;
        push_sleb128_i32_fixed5(&mut body, 0);
        body.push(0x1A); // drop
        body.push(0x10); // call
        let call_rel_off = body.len() as u32;
        push_uleb128_u32_fixed5(&mut body, 0);
        body.push(OP_END);

        let _fn_sym = art.define_function("run_me", Linkage::Export, 1, 0x00, &body);
        art.add_reloc(Reloc {
            section: SectionId::Text,
            offset: data_rel_off,
            sym: ro_sym,
            kind: RelocKind::Abs32,
            addend: 0,
        });
        art.add_reloc(Reloc {
            section: SectionId::Text,
            offset: call_rel_off,
            sym: imp_sym,
            kind: RelocKind::PcRel32,
            addend: 0,
        });

        let wasm = emit_relocatable_wasm(&art);
        assert_eq!(&wasm[0..4], &WASM_MAGIC);
        assert!(wasm.windows(b"linking".len()).any(|w| w == b"linking"));
        assert!(wasm.windows(b"reloc.CODE".len()).any(|w| w == b"reloc.CODE"));
        assert!(wasm.windows(b"run_me".len()).any(|w| w == b"run_me"));
        assert!(wasm.windows(b"ext_helper".len()).any(|w| w == b"ext_helper"));
        assert!(wasm.windows(b".rodata".len()).any(|w| w == b".rodata"));

        // Verify custom sections appear after Data section:
        let mut custom_names: Vec<String> = Vec::new();
        let mut i = 8usize;
        while i < wasm.len() {
            let sid = wasm[i];
            i += 1;
            let mut size = 0u32;
            let mut shift = 0u32;
            loop {
                let b = wasm[i];
                i += 1;
                size |= ((b & 0x7F) as u32) << shift;
                if (b & 0x80) == 0 {
                    break;
                }
                shift += 7;
            }
            let payload = &wasm[i..i + size as usize];
            if sid == SEC_CUSTOM {
                let nlen = payload[0] as usize;
                custom_names.push(String::from_utf8(payload[1..1 + nlen].to_vec()).unwrap());
            }
            i += size as usize;
        }
        assert_eq!(custom_names, vec!["linking", "reloc.CODE"]);
    }
}
