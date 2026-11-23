#![no_std]

//! Obsidian `#![no_std]` Debug Info, Line Table & Frame Unwind Emitter (`obsidian-dwarf`).
//!
//! Translates format-agnostic [`obsidian_obj::LineRecord`], [`obsidian_obj::DebugFunctionInfo`],
//! and [`obsidian_obj::FunctionUnwindInfo`] metadata attached to an [`obsidian_obj::Artifact`]
//! into native debug and unwind sections with zero external dependencies:
//! - **DWARF v4 & v5 `.debug_line`** (`emit_debug_line`, `emit_debug_line_v5`) for ELF & Mach-O.
//! - **DWARF v4 & v5 `.debug_info` / `.debug_abbrev`** (`emit_debug_info_and_abbrev`,
//!   `emit_debug_info_and_abbrev_v5`) with `DW_TAG_compile_unit`, `DW_TAG_subprogram`,
//!   `DW_TAG_formal_parameter`, and `DW_TAG_variable` DIEs.
//! - **Windows CodeView C13 `.debug$S` / `.debug$T` & PDB70 `RSDS`** (`emit_codeview_sections`,
//!   `emit_codeview_rsds_pdb70`) for COFF/PE targets.
//! - **DWARF CFI `.eh_frame` & Itanium LSDA** (`emit_eh_frame`, `emit_lsda`) and **Win64 `.pdata`/`.xdata`** (`emit_win64_unwind`).

extern crate alloc;

use alloc::vec::Vec;
use obsidian_ir::ObjFormat;
use obsidian_obj::Artifact;

pub mod codeview;
pub mod info;
pub mod line;
pub mod unwind;

pub use crate::codeview::{emit_codeview_rsds_pdb70, emit_codeview_sections, CV_SIGNATURE_C13};
pub use crate::info::{emit_debug_info_and_abbrev, emit_debug_info_and_abbrev_v5};
pub use crate::line::{emit_debug_line, emit_debug_line_v5};
pub use crate::unwind::{
    emit_eh_frame, emit_lsda, emit_win64_seh_scope_table, emit_win64_unwind,
    emit_win64_unwind_with_handler, make_unwind_info, UNW_FLAG_CHAININFO, UNW_FLAG_EHANDLER,
    UNW_FLAG_NHANDLER, UNW_FLAG_UHANDLER,
};

/// Encodes an unsigned integer as DWARF ULEB128.
pub fn write_uleb128(out: &mut Vec<u8>, mut val: u64) {
    loop {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

/// Encodes a signed integer as DWARF SLEB128.
pub fn write_sleb128(out: &mut Vec<u8>, mut val: i64) {
    loop {
        let byte = (val & 0x7F) as u8;
        val >>= 7;
        let done = (val == 0 && (byte & 0x40) == 0) || (val == -1 && (byte & 0x40) != 0);
        if done {
            out.push(byte);
            break;
        } else {
            out.push(byte | 0x80);
        }
    }
}

/// Automatically generates and attaches debug and unwind sections onto `art` according to
/// `art.target.obj_format`:
/// - **ELF / Mach-O**: DWARF v4 `.debug_line`, `.debug_info`, `.debug_abbrev`, and `.eh_frame`.
/// - **Windows COFF**: Win64 `.pdata`/`.xdata` and CodeView C13 `.debug$S`/`.debug$T`.
pub fn attach_debug_and_unwind(art: &mut Artifact) {
    attach_debug_and_unwind_with_version(art, false);
}

/// Same as [`attach_debug_and_unwind`], emitting **DWARF v5** `.debug_line`, `.debug_info`,
/// and `.debug_abbrev` on ELF / Mach-O targets.
pub fn attach_debug_and_unwind_v5(art: &mut Artifact) {
    attach_debug_and_unwind_with_version(art, true);
}

fn attach_debug_and_unwind_with_version(art: &mut Artifact, use_dwarf_v5: bool) {
    match art.target.obj_format {
        ObjFormat::Coff => {
            if !art.unwind_records.is_empty() {
                let (pdata, xdata) = emit_win64_unwind(art);
                art.pdata = pdata;
                art.xdata = xdata;
            }
            if !art.debug_functions.is_empty() || !art.line_records.is_empty() {
                let (debug_s, debug_t) = emit_codeview_sections(art);
                art.debug_s = debug_s;
                art.debug_t = debug_t;
            }
        }
        _ => {
            if !art.line_records.is_empty() {
                art.debug_line = if use_dwarf_v5 {
                    emit_debug_line_v5(art)
                } else {
                    emit_debug_line(art)
                };
            }
            if !art.debug_functions.is_empty()
                || !art.line_records.is_empty()
                || !art.source_files.is_empty()
            {
                let (info, abbrev) = if use_dwarf_v5 {
                    emit_debug_info_and_abbrev_v5(art)
                } else {
                    emit_debug_info_and_abbrev(art)
                };
                art.debug_info = info;
                art.debug_abbrev = abbrev;
            }
            if !art.unwind_records.is_empty() {
                art.eh_frame = emit_eh_frame(art);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::String;
    use alloc::vec;
    use obsidian_ir::{Linkage, Target, Type};
    use obsidian_obj::{DebugFunctionInfo, DebugVarInfo, DebugVarLocation, LineRecord};

    #[test]
    fn test_dwarf_v4_and_v5_info_abbrev_line_and_eh_frame() {
        let mut art = Artifact::new("dbg_mod", Target::aarch64_macos());
        art.source_files.push(String::from("src/main.vs"));
        let code = [0xC0u8, 0x03, 0x5F, 0xD6, 0xC0, 0x03, 0x5F, 0xD6, 0xC0, 0x03, 0x5F, 0xD6, 0xC0, 0x03, 0x5F, 0xD6];
        let sym = art.define_function("main", Linkage::Export, 4, 0, &code);
        art.line_records.push(LineRecord {
            code_offset: 0,
            file_id: 1,
            line: 10,
            col: 5,
        });
        art.line_records.push(LineRecord {
            code_offset: 8,
            file_id: 1,
            line: 12,
            col: 1,
        });
        art.debug_functions.push(DebugFunctionInfo {
            name: String::from("main"),
            is_external: true,
            code_offset: 0,
            code_size: 16,
            decl_file: 1,
            decl_line: 9,
            ret_type: Type::I32,
            vars: vec![
                DebugVarInfo {
                    name: String::from("argc"),
                    ty: Type::I32,
                    is_param: true,
                    decl_file: 1,
                    decl_line: 9,
                    location: DebugVarLocation::Register(0),
                },
                DebugVarInfo {
                    name: String::from("acc"),
                    ty: Type::I64,
                    is_param: false,
                    decl_file: 1,
                    decl_line: 10,
                    location: DebugVarLocation::FrameOffset(-16),
                },
            ],
        });
        art.unwind_records.push(make_unwind_info(
            sym,
            0,
            16,
            8,
            32,
            true,
            vec![(29, -16), (30, -8)],
        ));

        // 1. DWARF v4:
        let mut art_v4 = art.clone();
        attach_debug_and_unwind(&mut art_v4);
        assert_eq!(u16::from_le_bytes([art_v4.debug_line[4], art_v4.debug_line[5]]), 4);
        assert_eq!(u16::from_le_bytes([art_v4.debug_info[4], art_v4.debug_info[5]]), 4);
        assert!(!art_v4.debug_abbrev.is_empty());
        assert!(art_v4.debug_info.windows(4).any(|w| w == b"argc"));
        assert!(art_v4.debug_info.windows(3).any(|w| w == b"acc"));
        assert!(art_v4.eh_frame.len() >= 32);
        assert_eq!(&art_v4.eh_frame[art_v4.eh_frame.len() - 4..], &[0, 0, 0, 0]);

        // 2. DWARF v5:
        let mut art_v5 = art;
        attach_debug_and_unwind_v5(&mut art_v5);
        assert_eq!(u16::from_le_bytes([art_v5.debug_line[4], art_v5.debug_line[5]]), 5);
        assert_eq!(art_v5.debug_line[6], 8); // address_size = 8
        assert_eq!(u16::from_le_bytes([art_v5.debug_info[4], art_v5.debug_info[5]]), 5);
        assert_eq!(art_v5.debug_info[6], 1); // DW_UT_compile
        assert_eq!(art_v5.debug_info[7], 8); // address_size = 8
    }

    #[test]
    fn test_win64_pdata_xdata_and_codeview_pdb_records() {
        let mut art = Artifact::new("win_mod", Target::x86_64_windows());
        art.source_files.push(String::from("src\\foo.vs"));
        let sym = art.define_function("foo", Linkage::Export, 16, 0x90, &[0xC3; 32]);
        art.line_records.push(LineRecord {
            code_offset: 0,
            file_id: 1,
            line: 5,
            col: 1,
        });
        art.debug_functions.push(DebugFunctionInfo {
            name: String::from("foo"),
            is_external: true,
            code_offset: 0,
            code_size: 32,
            decl_file: 1,
            decl_line: 4,
            ret_type: Type::I64,
            vars: vec![DebugVarInfo {
                name: String::from("x"),
                ty: Type::I64,
                is_param: true,
                decl_file: 1,
                decl_line: 4,
                location: DebugVarLocation::FrameOffset(-8),
            }],
        });
        art.unwind_records.push(make_unwind_info(sym, 0, 32, 12, 48, true, vec![]));

        attach_debug_and_unwind(&mut art);
        assert_eq!(art.pdata.len(), 12);
        assert!(art.xdata.len() >= 8);
        assert_eq!(art.xdata[0], 1);
        assert_eq!(u32::from_le_bytes(art.debug_s[0..4].try_into().unwrap()), CV_SIGNATURE_C13);
        assert_eq!(u32::from_le_bytes(art.debug_t[0..4].try_into().unwrap()), CV_SIGNATURE_C13);
        assert!(art.debug_s.windows(4).any(|w| w == b"foo\0"));
        assert!(art.debug_s.windows(2).any(|w| w == b"x\0"));
        assert!(art.debug_s.windows(10).any(|w| w == b"src\\foo.vs"));
        assert!(art.debug_t.windows(4).any(|w| w == b"foo\0"));

        let rsds = emit_codeview_rsds_pdb70("C:\\out\\win_mod.pdb", [0xAB; 16], 1);
        assert_eq!(&rsds[0..4], b"RSDS");
        assert!(rsds.windows(11).any(|w| w == b"win_mod.pdb"));
    }

    #[test]
    fn test_win64_seh_personality_and_scope_table() {
        use obsidian_obj::CallSiteUnwind;

        let mut art = Artifact::new("win_seh_mod", Target::x86_64_windows());
        let sym = art.define_function("try_fn", Linkage::Export, 16, 0x90, &[0x90; 64]);
        let mut info = make_unwind_info(sym, 0x100, 64, 8, 48, true, vec![]);
        info.call_sites.push(CallSiteUnwind {
            call_offset: 16,
            call_len: 5,
            landing_pad_offset: 48,
        });
        info.call_sites.push(CallSiteUnwind {
            call_offset: 28,
            call_len: 3,
            landing_pad_offset: 56,
        });
        art.unwind_records.push(info);

        let (pdata, xdata) = emit_win64_unwind_with_handler(&art, 0x4020);
        assert_eq!(pdata.len(), 12);
        // Version = 1, Flags = UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER (0x03) -> 1 | (3 << 3) = 0x19:
        assert_eq!(xdata[0], 1 | ((UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER) << 3));
        let count_of_codes = xdata[2] as usize;
        let aligned_codes = (count_of_codes + 1) & !1;
        let handler_off = 4 + aligned_codes * 2;
        let handler_rva = u32::from_le_bytes(xdata[handler_off..handler_off + 4].try_into().unwrap());
        assert_eq!(handler_rva, 0x4020);

        // SCOPE_TABLE starts right after the 4-byte ExceptionHandler RVA:
        let scope_off = handler_off + 4;
        let scope_count = u32::from_le_bytes(xdata[scope_off..scope_off + 4].try_into().unwrap());
        assert_eq!(scope_count, 2);

        let read_u32 = |off: usize| u32::from_le_bytes(xdata[off..off + 4].try_into().unwrap());
        // Entry 0:
        assert_eq!(read_u32(scope_off + 4), 0x100 + 16);
        assert_eq!(read_u32(scope_off + 8), 0x100 + 21);
        assert_eq!(read_u32(scope_off + 12), 1); // EXCEPTION_EXECUTE_HANDLER
        assert_eq!(read_u32(scope_off + 16), 0x100 + 48);
        // Entry 1:
        assert_eq!(read_u32(scope_off + 20), 0x100 + 28);
        assert_eq!(read_u32(scope_off + 24), 0x100 + 31);
        assert_eq!(read_u32(scope_off + 28), 1);
        assert_eq!(read_u32(scope_off + 32), 0x100 + 56);
    }
}
