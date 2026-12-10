//! DWARF v4 and v5 `.debug_info` and `.debug_abbrev` DIE emitters
//! (`DW_TAG_compile_unit`, `DW_TAG_base_type`, `DW_TAG_pointer_type`,
//! `DW_TAG_subprogram`, `DW_TAG_formal_parameter`, and `DW_TAG_variable`).

use alloc::string::String;
use alloc::vec::Vec;
use obsidian_ir::{Linkage, Type};
use obsidian_obj::{Artifact, DebugFunctionInfo, DebugVarLocation, SectionId, SymbolKind};

use crate::{write_sleb128, write_uleb128};

// --- DWARF Tag Codes ---
const DW_TAG_FORMAL_PARAMETER: u64 = 0x05;
const DW_TAG_POINTER_TYPE: u64     = 0x0F;
const DW_TAG_COMPILE_UNIT: u64     = 0x11;
const DW_TAG_BASE_TYPE: u64        = 0x24;
const DW_TAG_SUBPROGRAM: u64       = 0x2E;
const DW_TAG_VARIABLE: u64         = 0x34;

// --- DWARF Children Flags ---
const DW_CHILDREN_NO: u8  = 0x00;
const DW_CHILDREN_YES: u8 = 0x01;

// --- DWARF Attribute Codes ---
const DW_AT_LOCATION: u64   = 0x02;
const DW_AT_NAME: u64       = 0x03;
const DW_AT_BYTE_SIZE: u64  = 0x0B;
const DW_AT_STMT_LIST: u64  = 0x10;
const DW_AT_LOW_PC: u64     = 0x11;
const DW_AT_HIGH_PC: u64    = 0x12;
const DW_AT_LANGUAGE: u64   = 0x13;
const DW_AT_COMP_DIR: u64   = 0x1B;
const DW_AT_PRODUCER: u64   = 0x25;
const DW_AT_DECL_FILE: u64  = 0x3A;
const DW_AT_DECL_LINE: u64  = 0x3B;
const DW_AT_ENCODING: u64   = 0x3E;
const DW_AT_EXTERNAL: u64   = 0x3F;
const DW_AT_FRAME_BASE: u64 = 0x40;
const DW_AT_TYPE: u64       = 0x49;

// --- DWARF Form Codes ---
const DW_FORM_ADDR: u64         = 0x01;
const DW_FORM_DATA2: u64        = 0x05;
const DW_FORM_DATA4: u64        = 0x06;
const DW_FORM_STRING: u64       = 0x08;
const DW_FORM_DATA1: u64        = 0x0B;
const DW_FORM_REF4: u64         = 0x13;
const DW_FORM_SEC_OFFSET: u64   = 0x17;
const DW_FORM_EXPRLOC: u64      = 0x18;
const DW_FORM_FLAG_PRESENT: u64 = 0x19;

// --- DWARF Base Type Encodings ---
const DW_ATE_BOOLEAN: u8 = 0x02;
const DW_ATE_FLOAT: u8   = 0x04;
const DW_ATE_SIGNED: u8  = 0x05;

// --- DWARF Location Expression Opcodes ---
const DW_OP_REG0: u8           = 0x50;
const DW_OP_REGX: u8           = 0x90;
const DW_OP_FBREG: u8          = 0x91;
const DW_OP_CALL_FRAME_CFA: u8 = 0x9C;

// --- DWARF Language & Unit Type ---
const DW_LANG_C99: u16   = 0x000C;
const DW_UT_COMPILE: u8  = 0x01;

// Abbreviation codes emitted into `.debug_abbrev`:
const ABBREV_CU_WITH_LINES: u64    = 1;
const ABBREV_CU_NO_LINES: u64      = 2;
const ABBREV_BASE_TYPE: u64        = 3;
const ABBREV_PTR_TYPE: u64         = 4;
const ABBREV_SUBPROG_EXT_TY: u64   = 5;
const ABBREV_SUBPROG_EXT_VOID: u64 = 6;
const ABBREV_SUBPROG_LOC_TY: u64   = 7;
const ABBREV_SUBPROG_LOC_VOID: u64 = 8;
const ABBREV_FORMAL_PARAM: u64     = 9;
const ABBREV_LOCAL_VAR: u64        = 10;

fn push_abbrev(out: &mut Vec<u8>, code: u64, tag: u64, has_children: u8, attrs: &[(u64, u64)]) {
    write_uleb128(out, code);
    write_uleb128(out, tag);
    out.push(has_children);
    for &(attr, form) in attrs {
        write_uleb128(out, attr);
        write_uleb128(out, form);
    }
    out.push(0);
    out.push(0);
}

fn build_debug_abbrev() -> Vec<u8> {
    let mut ab = Vec::with_capacity(256);

    push_abbrev(
        &mut ab,
        ABBREV_CU_WITH_LINES,
        DW_TAG_COMPILE_UNIT,
        DW_CHILDREN_YES,
        &[
            (DW_AT_PRODUCER, DW_FORM_STRING),
            (DW_AT_LANGUAGE, DW_FORM_DATA2),
            (DW_AT_NAME, DW_FORM_STRING),
            (DW_AT_COMP_DIR, DW_FORM_STRING),
            (DW_AT_LOW_PC, DW_FORM_ADDR),
            (DW_AT_HIGH_PC, DW_FORM_DATA4),
            (DW_AT_STMT_LIST, DW_FORM_SEC_OFFSET),
        ],
    );
    push_abbrev(
        &mut ab,
        ABBREV_CU_NO_LINES,
        DW_TAG_COMPILE_UNIT,
        DW_CHILDREN_YES,
        &[
            (DW_AT_PRODUCER, DW_FORM_STRING),
            (DW_AT_LANGUAGE, DW_FORM_DATA2),
            (DW_AT_NAME, DW_FORM_STRING),
            (DW_AT_COMP_DIR, DW_FORM_STRING),
            (DW_AT_LOW_PC, DW_FORM_ADDR),
            (DW_AT_HIGH_PC, DW_FORM_DATA4),
        ],
    );
    push_abbrev(
        &mut ab,
        ABBREV_BASE_TYPE,
        DW_TAG_BASE_TYPE,
        DW_CHILDREN_NO,
        &[
            (DW_AT_NAME, DW_FORM_STRING),
            (DW_AT_ENCODING, DW_FORM_DATA1),
            (DW_AT_BYTE_SIZE, DW_FORM_DATA1),
        ],
    );
    push_abbrev(
        &mut ab,
        ABBREV_PTR_TYPE,
        DW_TAG_POINTER_TYPE,
        DW_CHILDREN_NO,
        &[(DW_AT_BYTE_SIZE, DW_FORM_DATA1)],
    );

    let subprog_ext_ty = [
        (DW_AT_NAME, DW_FORM_STRING),
        (DW_AT_DECL_FILE, DW_FORM_DATA2),
        (DW_AT_DECL_LINE, DW_FORM_DATA4),
        (DW_AT_LOW_PC, DW_FORM_ADDR),
        (DW_AT_HIGH_PC, DW_FORM_DATA4),
        (DW_AT_FRAME_BASE, DW_FORM_EXPRLOC),
        (DW_AT_EXTERNAL, DW_FORM_FLAG_PRESENT),
        (DW_AT_TYPE, DW_FORM_REF4),
    ];
    push_abbrev(&mut ab, ABBREV_SUBPROG_EXT_TY, DW_TAG_SUBPROGRAM, DW_CHILDREN_YES, &subprog_ext_ty);

    let subprog_ext_void = [
        (DW_AT_NAME, DW_FORM_STRING),
        (DW_AT_DECL_FILE, DW_FORM_DATA2),
        (DW_AT_DECL_LINE, DW_FORM_DATA4),
        (DW_AT_LOW_PC, DW_FORM_ADDR),
        (DW_AT_HIGH_PC, DW_FORM_DATA4),
        (DW_AT_FRAME_BASE, DW_FORM_EXPRLOC),
        (DW_AT_EXTERNAL, DW_FORM_FLAG_PRESENT),
    ];
    push_abbrev(&mut ab, ABBREV_SUBPROG_EXT_VOID, DW_TAG_SUBPROGRAM, DW_CHILDREN_YES, &subprog_ext_void);

    let subprog_loc_ty = [
        (DW_AT_NAME, DW_FORM_STRING),
        (DW_AT_DECL_FILE, DW_FORM_DATA2),
        (DW_AT_DECL_LINE, DW_FORM_DATA4),
        (DW_AT_LOW_PC, DW_FORM_ADDR),
        (DW_AT_HIGH_PC, DW_FORM_DATA4),
        (DW_AT_FRAME_BASE, DW_FORM_EXPRLOC),
        (DW_AT_TYPE, DW_FORM_REF4),
    ];
    push_abbrev(&mut ab, ABBREV_SUBPROG_LOC_TY, DW_TAG_SUBPROGRAM, DW_CHILDREN_YES, &subprog_loc_ty);

    let subprog_loc_void = [
        (DW_AT_NAME, DW_FORM_STRING),
        (DW_AT_DECL_FILE, DW_FORM_DATA2),
        (DW_AT_DECL_LINE, DW_FORM_DATA4),
        (DW_AT_LOW_PC, DW_FORM_ADDR),
        (DW_AT_HIGH_PC, DW_FORM_DATA4),
        (DW_AT_FRAME_BASE, DW_FORM_EXPRLOC),
    ];
    push_abbrev(&mut ab, ABBREV_SUBPROG_LOC_VOID, DW_TAG_SUBPROGRAM, DW_CHILDREN_YES, &subprog_loc_void);

    let var_attrs = [
        (DW_AT_NAME, DW_FORM_STRING),
        (DW_AT_DECL_FILE, DW_FORM_DATA2),
        (DW_AT_DECL_LINE, DW_FORM_DATA4),
        (DW_AT_TYPE, DW_FORM_REF4),
        (DW_AT_LOCATION, DW_FORM_EXPRLOC),
    ];
    push_abbrev(&mut ab, ABBREV_FORMAL_PARAM, DW_TAG_FORMAL_PARAMETER, DW_CHILDREN_NO, &var_attrs);
    push_abbrev(&mut ab, ABBREV_LOCAL_VAR, DW_TAG_VARIABLE, DW_CHILDREN_NO, &var_attrs);

    ab.push(0); // end of abbrev table
    ab
}

fn push_addr(out: &mut Vec<u8>, val: u64, ptr_size: usize) {
    if ptr_size == 8 {
        out.extend_from_slice(&val.to_le_bytes());
    } else {
        out.extend_from_slice(&(val as u32).to_le_bytes());
    }
}

fn push_cstr(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(s.as_bytes());
    out.push(0);
}

fn push_exprloc_location(out: &mut Vec<u8>, loc: DebugVarLocation) {
    let mut expr = Vec::with_capacity(8);
    match loc {
        DebugVarLocation::FrameOffset(off) => {
            expr.push(DW_OP_FBREG);
            write_sleb128(&mut expr, off as i64);
        }
        DebugVarLocation::Register(reg) => {
            if reg < 32 {
                expr.push(DW_OP_REG0 + reg);
            } else {
                expr.push(DW_OP_REGX);
                write_uleb128(&mut expr, reg as u64);
            }
        }
    }
    write_uleb128(out, expr.len() as u64);
    out.extend_from_slice(&expr);
}

/// Emits DWARF v4 `(.debug_info, .debug_abbrev)` sections for `art` containing a full
/// `DW_TAG_compile_unit`, base/pointer types, `DW_TAG_subprogram` DIEs, `DW_TAG_formal_parameter`
/// DIEs, and `DW_TAG_variable` DIEs.
pub fn emit_debug_info_and_abbrev(art: &Artifact) -> (Vec<u8>, Vec<u8>) {
    emit_debug_info_inner(art, 4)
}

/// Emits **DWARF v5** `(.debug_info, .debug_abbrev)` sections (`DW_UT_compile` header format).
pub fn emit_debug_info_and_abbrev_v5(art: &Artifact) -> (Vec<u8>, Vec<u8>) {
    emit_debug_info_inner(art, 5)
}

fn collect_debug_functions(art: &Artifact) -> Vec<DebugFunctionInfo> {
    if !art.debug_functions.is_empty() {
        return art.debug_functions.clone();
    }
    let mut out = Vec::new();
    for sym in &art.symbols {
        if sym.kind == SymbolKind::Function && sym.section == Some(SectionId::Text) {
            out.push(DebugFunctionInfo {
                name: sym.name.clone(),
                is_external: sym.linkage != Linkage::Local,
                code_offset: sym.offset,
                code_size: sym.size,
                decl_file: if art.source_files.is_empty() { 0 } else { 1 },
                decl_line: 1,
                ret_type: Type::Void,
                vars: Vec::new(),
            });
        }
    }
    out
}

fn emit_debug_info_inner(art: &Artifact, version: u16) -> (Vec<u8>, Vec<u8>) {
    let funcs = collect_debug_functions(art);
    if funcs.is_empty() && art.source_files.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let ptr_size = art.target.ptr_bytes() as usize;
    let abbrev = build_debug_abbrev();

    // Reserve header bytes at start of `.debug_info` so DIE CU-relative offsets (`DW_FORM_ref4`)
    // are exact as we write each DIE!
    // DWARF v4 header = 11 bytes (unit_length:4, version:2, abbrev_off:4, addr_size:1)
    // DWARF v5 header = 12 bytes (unit_length:4, version:2, unit_type:1, addr_size:1, abbrev_off:4)
    let hdr_len: usize = if version >= 5 { 12 } else { 11 };
    let mut info = Vec::with_capacity(256);
    info.resize(hdr_len, 0);

    let has_lines = !art.line_records.is_empty() || !art.debug_line.is_empty();
    let cu_name: &str = art
        .source_files
        .first()
        .map(String::as_str)
        .unwrap_or(art.name.as_str());

    // 1. `DW_TAG_compile_unit`:
    write_uleb128(
        &mut info,
        if has_lines {
            ABBREV_CU_WITH_LINES
        } else {
            ABBREV_CU_NO_LINES
        },
    );
    push_cstr(&mut info, "Obsidian Compiler");
    info.extend_from_slice(&DW_LANG_C99.to_le_bytes());
    push_cstr(&mut info, cu_name);
    push_cstr(&mut info, ".");
    push_addr(&mut info, 0, ptr_size); // DW_AT_low_pc
    info.extend_from_slice(&(art.text.len() as u32).to_le_bytes()); // DW_AT_high_pc (offset)
    if has_lines {
        info.extend_from_slice(&0u32.to_le_bytes()); // DW_AT_stmt_list = 0
    }

    // 2. Emit canonical primitive & pointer type DIEs and record their CU-relative offsets:
    let emit_base = |info: &mut Vec<u8>, name: &str, enc: u8, sz: u8| -> u32 {
        let off = info.len() as u32;
        write_uleb128(info, ABBREV_BASE_TYPE);
        push_cstr(info, name);
        info.push(enc);
        info.push(sz);
        off
    };
    let ty_i1 = emit_base(&mut info, "bool", DW_ATE_BOOLEAN, 1);
    let ty_i8 = emit_base(&mut info, "i8", DW_ATE_SIGNED, 1);
    let ty_i16 = emit_base(&mut info, "i16", DW_ATE_SIGNED, 2);
    let ty_i32 = emit_base(&mut info, "i32", DW_ATE_SIGNED, 4);
    let ty_i64 = emit_base(&mut info, "i64", DW_ATE_SIGNED, 8);
    let ty_i128 = emit_base(&mut info, "i128", DW_ATE_SIGNED, 16);
    let ty_f32 = emit_base(&mut info, "f32", DW_ATE_FLOAT, 4);
    let ty_f64 = emit_base(&mut info, "f64", DW_ATE_FLOAT, 8);
    let ty_v128 = emit_base(&mut info, "v128", DW_ATE_SIGNED, 16);
    let ty_ptr = {
        let off = info.len() as u32;
        write_uleb128(&mut info, ABBREV_PTR_TYPE);
        info.push(ptr_size as u8);
        off
    };

    let map_ty_ref = |ty: Type| -> Option<u32> {
        match ty {
            Type::Void => None,
            Type::I1 => Some(ty_i1),
            Type::I8 => Some(ty_i8),
            Type::I16 | Type::F16 | Type::Bf16 => Some(ty_i16),
            Type::I32 | Type::V32 => Some(ty_i32),
            Type::I64 | Type::V64 => Some(ty_i64),
            Type::I128 => Some(ty_i128),
            Type::F32 => Some(ty_f32),
            Type::F64 => Some(ty_f64),
            Type::V128 => Some(ty_v128),
            Type::Ptr | Type::Handle => Some(ty_ptr),
        }
    };

    // 3. Emit `DW_TAG_subprogram` + child `DW_TAG_formal_parameter` / `DW_TAG_variable` DIEs:
    for f in &funcs {
        let ret_ref = map_ty_ref(f.ret_type);
        let abbrev_code = match (f.is_external, ret_ref.is_some()) {
            (true, true) => ABBREV_SUBPROG_EXT_TY,
            (true, false) => ABBREV_SUBPROG_EXT_VOID,
            (false, true) => ABBREV_SUBPROG_LOC_TY,
            (false, false) => ABBREV_SUBPROG_LOC_VOID,
        };
        write_uleb128(&mut info, abbrev_code);
        push_cstr(&mut info, &f.name);
        info.extend_from_slice(&f.decl_file.to_le_bytes());
        info.extend_from_slice(&f.decl_line.to_le_bytes());
        push_addr(&mut info, f.code_offset as u64, ptr_size);
        info.extend_from_slice(&f.code_size.to_le_bytes());
        // DW_AT_frame_base = exprloc [DW_OP_call_frame_cfa]
        info.push(1);
        info.push(DW_OP_CALL_FRAME_CFA);
        if let Some(tref) = ret_ref {
            info.extend_from_slice(&tref.to_le_bytes());
        }

        for v in &f.vars {
            let v_tref = map_ty_ref(v.ty).unwrap_or(ty_i64);
            write_uleb128(
                &mut info,
                if v.is_param {
                    ABBREV_FORMAL_PARAM
                } else {
                    ABBREV_LOCAL_VAR
                },
            );
            push_cstr(&mut info, &v.name);
            info.extend_from_slice(&v.decl_file.to_le_bytes());
            info.extend_from_slice(&v.decl_line.to_le_bytes());
            info.extend_from_slice(&v_tref.to_le_bytes());
            push_exprloc_location(&mut info, v.location);
        }
        info.push(0); // end of subprogram children
    }

    info.push(0); // end of compile_unit children

    // 4. Patch CU header bytes:
    let unit_length = (info.len() - 4) as u32;
    info[0..4].copy_from_slice(&unit_length.to_le_bytes());
    info[4..6].copy_from_slice(&version.to_le_bytes());
    if version >= 5 {
        info[6] = DW_UT_COMPILE;
        info[7] = ptr_size as u8;
        info[8..12].copy_from_slice(&0u32.to_le_bytes()); // debug_abbrev_offset
    } else {
        info[6..10].copy_from_slice(&0u32.to_le_bytes()); // debug_abbrev_offset
        info[10] = ptr_size as u8;
    }

    (info, abbrev)
}
