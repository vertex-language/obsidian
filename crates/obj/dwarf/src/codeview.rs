//! Windows CodeView C13 (`.debug$S`, `.debug$T`) and PDB70 (`RSDS`) debug record emitters
//! for Microsoft COFF `.obj` and PE32+ binaries.

use alloc::vec::Vec;
use obsidian_ir::{Arch, Linkage, Type};
use obsidian_obj::{Artifact, DebugFunctionInfo, DebugVarLocation, SectionId, SymbolKind};

/// CodeView C13 section header signature (`CV_SIGNATURE_C13 = 4`).
pub const CV_SIGNATURE_C13: u32 = 4;

// --- CodeView Subsection Kinds (`.debug$S`) ---
pub const DEBUG_S_SYMBOLS: u32     = 0x0000_00F1;
pub const DEBUG_S_LINES: u32       = 0x0000_00F2;
pub const DEBUG_S_STRINGTABLE: u32 = 0x0000_00F3;
pub const DEBUG_S_FILECHKSMS: u32  = 0x0000_00F4;

// --- CodeView Symbol Record Kinds ---
const S_OBJNAME: u16                    = 0x1101;
const S_COMPILE3: u16                   = 0x113C;
const S_LOCAL: u16                      = 0x113E;
const S_DEFRANGE_REGISTER: u16          = 0x1141;
const S_DEFRANGE_FRAMEPOINTER_REL: u16  = 0x1142;
const S_LPROC32_ID: u16                 = 0x1146;
const S_GPROC32_ID: u16                 = 0x1147;
const S_PROC_ID_END: u16                = 0x114F;

// --- CodeView Type Leaf Kinds (`.debug$T`) ---
const LF_PROCEDURE: u16 = 0x1008;
const LF_ARGLIST: u16   = 0x1201;
const LF_FUNC_ID: u16   = 0x1601;

// --- CodeView Built-in Primitive Type Indices ---
const T_VOID: u32    = 0x0003;
const T_BOOL08: u32  = 0x0030;
const T_REAL32: u32  = 0x0040;
const T_REAL64: u32  = 0x0041;
const T_INT1: u32    = 0x0068;
const T_INT2: u32    = 0x0072;
const T_INT4: u32    = 0x0074;
const T_INT8: u32    = 0x0076;
const T_INT16: u32   = 0x0078;
const T_32PVOID: u32 = 0x0403;
const T_64PVOID: u32 = 0x0603;

// --- CodeView CPU IDs (`CV_CPU_TYPE_e`) ---
const CV_CFL_X64: u16   = 0x00D0;
const CV_CFL_ARM64: u16 = 0x00F6;
const CV_CFL_80386: u16 = 0x0003;

fn map_cv_type(ty: Type, ptr_bits: u8) -> u32 {
    match ty {
        Type::Void => T_VOID,
        Type::I1 => T_BOOL08,
        Type::I8 => T_INT1,
        Type::I16 | Type::F16 | Type::Bf16 => T_INT2,
        Type::I32 | Type::V32 => T_INT4,
        Type::I64 | Type::V64 => T_INT8,
        Type::I128 | Type::V128 => T_INT16,
        Type::F32 => T_REAL32,
        Type::F64 => T_REAL64,
        Type::Ptr | Type::Handle => {
            if ptr_bits == 64 {
                T_64PVOID
            } else {
                T_32PVOID
            }
        }
    }
}

/// Appends CodeView descending pad bytes (`0xF3`, `0xF2`, `0xF1`) to reach a 4-byte boundary.
fn pad_cv_record(buf: &mut Vec<u8>) {
    let rem = buf.len() % 4;
    if rem != 0 {
        let need = 4 - rem;
        for k in (1..=need).rev() {
            buf.push(0xF0 | (k as u8));
        }
    }
}

/// Writes a length-prefixed CodeView record (`u16 len_after_len_field`, `u16 kind`, payload, 4B pad).
fn push_cv_record(out: &mut Vec<u8>, kind: u16, payload: &[u8]) {
    let mut body = Vec::with_capacity(2 + payload.len() + 3);
    body.extend_from_slice(&kind.to_le_bytes());
    body.extend_from_slice(payload);
    pad_cv_record(&mut body);
    out.extend_from_slice(&(body.len() as u16).to_le_bytes());
    out.extend_from_slice(&body);
}

/// Writes a CodeView C13 subsection (`u32 subsec_type`, `u32 payload_len`, payload, 0-pad to 4B).
fn push_cv_subsection(out: &mut Vec<u8>, kind: u32, payload: &[u8]) {
    out.extend_from_slice(&kind.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    while out.len() % 4 != 0 {
        out.push(0);
    }
}

fn collect_cv_functions(art: &Artifact) -> Vec<DebugFunctionInfo> {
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

/// Emits Windows CodeView C13 `(.debug$S, .debug$T)` section buffers for `art`.
///
/// - `.debug$T` carries `LF_ARGLIST`, `LF_PROCEDURE`, and `LF_FUNC_ID` type records starting at type index `0x1000`.
/// - `.debug$S` carries `DEBUG_S_SYMBOLS` (`S_OBJNAME`, `S_COMPILE3`, `S_GPROC32_ID`/`S_LPROC32_ID`,
///   `S_LOCAL`, `S_DEFRANGE_*`, `S_PROC_ID_END`), `DEBUG_S_STRINGTABLE`, `DEBUG_S_FILECHKSMS`,
///   and `DEBUG_S_LINES`.
pub fn emit_codeview_sections(art: &Artifact) -> (Vec<u8>, Vec<u8>) {
    let funcs = collect_cv_functions(art);
    if funcs.is_empty() && art.line_records.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let ptr_bits = art.target.ptr_bits;

    // 1. Build `.debug$T` (type records: 3 records per function -> LF_ARGLIST, LF_PROCEDURE, LF_FUNC_ID):
    let mut debug_t = Vec::with_capacity(64 + funcs.len() * 64);
    debug_t.extend_from_slice(&CV_SIGNATURE_C13.to_le_bytes());

    let mut next_ti: u32 = 0x1000;
    let mut func_type_ids: Vec<u32> = Vec::with_capacity(funcs.len());

    for f in &funcs {
        let param_types: Vec<u32> = f
            .vars
            .iter()
            .filter(|v| v.is_param)
            .map(|v| map_cv_type(v.ty, ptr_bits))
            .collect();

        // LF_ARGLIST: u32 count, u32[] arg_types
        let arglist_ti = next_ti;
        next_ti += 1;
        let mut arg_payload = Vec::with_capacity(4 + param_types.len() * 4);
        arg_payload.extend_from_slice(&(param_types.len() as u32).to_le_bytes());
        for &pt in &param_types {
            arg_payload.extend_from_slice(&pt.to_le_bytes());
        }
        push_cv_record(&mut debug_t, LF_ARGLIST, &arg_payload);

        // LF_PROCEDURE: u32 rvtype, u8 calltype=0 (CV_CALL_NEAR_C), u8 funcattr=0, u16 parmcount, u32 arglist_ti
        let proc_ti = next_ti;
        next_ti += 1;
        let mut proc_payload = Vec::with_capacity(12);
        proc_payload.extend_from_slice(&map_cv_type(f.ret_type, ptr_bits).to_le_bytes());
        proc_payload.push(0); // CV_CALL_NEAR_C
        proc_payload.push(0); // funcattr
        proc_payload.extend_from_slice(&(param_types.len() as u16).to_le_bytes());
        proc_payload.extend_from_slice(&arglist_ti.to_le_bytes());
        push_cv_record(&mut debug_t, LF_PROCEDURE, &proc_payload);

        // LF_FUNC_ID: u32 parent_scope=0, u32 func_type=proc_ti, NUL-terminated name
        let func_id_ti = next_ti;
        next_ti += 1;
        let mut fid_payload = Vec::with_capacity(8 + f.name.len() + 1);
        fid_payload.extend_from_slice(&0u32.to_le_bytes());
        fid_payload.extend_from_slice(&proc_ti.to_le_bytes());
        fid_payload.extend_from_slice(f.name.as_bytes());
        fid_payload.push(0);
        push_cv_record(&mut debug_t, LF_FUNC_ID, &fid_payload);

        func_type_ids.push(func_id_ti);
    }

    // 2. Build `.debug$S`:
    let mut debug_s = Vec::with_capacity(256);
    debug_s.extend_from_slice(&CV_SIGNATURE_C13.to_le_bytes());

    // 2a. `DEBUG_S_SYMBOLS`:
    let mut syms_payload = Vec::with_capacity(128);

    // S_OBJNAME: u32 signature=0, NUL-terminated module name
    let mut obj_p = Vec::with_capacity(4 + art.name.len() + 1);
    obj_p.extend_from_slice(&0u32.to_le_bytes());
    obj_p.extend_from_slice(art.name.as_bytes());
    obj_p.push(0);
    push_cv_record(&mut syms_payload, S_OBJNAME, &obj_p);

    // S_COMPILE3: flags(4), machine(2), fe_ver(8), be_ver(8), version_str\0
    let cv_cpu: u16 = match art.target.arch {
        Arch::AArch64 => CV_CFL_ARM64,
        Arch::X86_32 => CV_CFL_80386,
        _ => CV_CFL_X64,
    };
    let mut comp_p = Vec::with_capacity(48);
    comp_p.extend_from_slice(&0u32.to_le_bytes()); // flags (language=C)
    comp_p.extend_from_slice(&cv_cpu.to_le_bytes());
    for _ in 0..8 {
        comp_p.extend_from_slice(&0u16.to_le_bytes()); // FE/BE major, minor, build, QFE
    }
    comp_p.extend_from_slice(b"Obsidian Compiler 0.1\0");
    push_cv_record(&mut syms_payload, S_COMPILE3, &comp_p);

    // Per-function `S_GPROC32_ID` / `S_LPROC32_ID` + `S_LOCAL` + `S_DEFRANGE_*` + `S_PROC_ID_END`:
    for (fi, f) in funcs.iter().enumerate() {
        let mut proc_p = Vec::with_capacity(36 + f.name.len() + 1);
        proc_p.extend_from_slice(&0u32.to_le_bytes()); // pParent
        proc_p.extend_from_slice(&0u32.to_le_bytes()); // pEnd
        proc_p.extend_from_slice(&0u32.to_le_bytes()); // pNext
        proc_p.extend_from_slice(&f.code_size.to_le_bytes()); // len
        proc_p.extend_from_slice(&0u32.to_le_bytes()); // DbgStart
        proc_p.extend_from_slice(&f.code_size.to_le_bytes()); // DbgEnd
        proc_p.extend_from_slice(&func_type_ids[fi].to_le_bytes()); // typind (LF_FUNC_ID)
        proc_p.extend_from_slice(&f.code_offset.to_le_bytes()); // off
        proc_p.extend_from_slice(&1u16.to_le_bytes()); // seg (.text = section 1)
        proc_p.push(0); // flags
        proc_p.extend_from_slice(f.name.as_bytes());
        proc_p.push(0);
        push_cv_record(
            &mut syms_payload,
            if f.is_external { S_GPROC32_ID } else { S_LPROC32_ID },
            &proc_p,
        );

        for v in &f.vars {
            let mut loc_p = Vec::with_capacity(8 + v.name.len() + 1);
            loc_p.extend_from_slice(&map_cv_type(v.ty, ptr_bits).to_le_bytes());
            let vflags: u16 = if v.is_param { 0x0001 } else { 0x0000 }; // fIsParam
            loc_p.extend_from_slice(&vflags.to_le_bytes());
            loc_p.extend_from_slice(v.name.as_bytes());
            loc_p.push(0);
            push_cv_record(&mut syms_payload, S_LOCAL, &loc_p);

            match v.location {
                DebugVarLocation::FrameOffset(off) => {
                    // S_DEFRANGE_FRAMEPOINTER_REL: i32 off_frame_ptr, range(off_start:u32, isect:u16, cb_range:u16)
                    let mut dr = Vec::with_capacity(12);
                    dr.extend_from_slice(&off.to_le_bytes());
                    dr.extend_from_slice(&f.code_offset.to_le_bytes());
                    dr.extend_from_slice(&1u16.to_le_bytes());
                    dr.extend_from_slice(&(f.code_size.min(u16::MAX as u32) as u16).to_le_bytes());
                    push_cv_record(&mut syms_payload, S_DEFRANGE_FRAMEPOINTER_REL, &dr);
                }
                DebugVarLocation::Register(reg) => {
                    // S_DEFRANGE_REGISTER: u16 reg, u16 attr=0, range(off_start:u32, isect:u16, cb_range:u16)
                    let mut dr = Vec::with_capacity(12);
                    dr.extend_from_slice(&(reg as u16).to_le_bytes());
                    dr.extend_from_slice(&0u16.to_le_bytes());
                    dr.extend_from_slice(&f.code_offset.to_le_bytes());
                    dr.extend_from_slice(&1u16.to_le_bytes());
                    dr.extend_from_slice(&(f.code_size.min(u16::MAX as u32) as u16).to_le_bytes());
                    push_cv_record(&mut syms_payload, S_DEFRANGE_REGISTER, &dr);
                }
            }
        }

        push_cv_record(&mut syms_payload, S_PROC_ID_END, &[]);
    }
    push_cv_subsection(&mut debug_s, DEBUG_S_SYMBOLS, &syms_payload);

    // 2b. `DEBUG_S_STRINGTABLE` + `DEBUG_S_FILECHKSMS` + `DEBUG_S_LINES` (when source/line records exist):
    if !art.source_files.is_empty() || !art.line_records.is_empty() {
        let mut strtab = Vec::new();
        strtab.push(0);
        let mut file_str_offs: Vec<u32> = Vec::new();
        if art.source_files.is_empty() {
            file_str_offs.push(strtab.len() as u32);
            strtab.extend_from_slice(art.name.as_bytes());
            strtab.push(0);
        } else {
            for path in &art.source_files {
                file_str_offs.push(strtab.len() as u32);
                strtab.extend_from_slice(path.as_bytes());
                strtab.push(0);
            }
        }
        push_cv_subsection(&mut debug_s, DEBUG_S_STRINGTABLE, &strtab);

        // `DEBUG_S_FILECHKSMS`: 8 bytes per file (u32 str_off, u8 chksum_len=0, u8 chksum_kind=0, u16 pad)
        let mut chksms = Vec::with_capacity(file_str_offs.len() * 8);
        for &soff in &file_str_offs {
            chksms.extend_from_slice(&soff.to_le_bytes());
            chksms.push(0);
            chksms.push(0);
            chksms.push(0);
            chksms.push(0);
        }
        push_cv_subsection(&mut debug_s, DEBUG_S_FILECHKSMS, &chksms);

        // `DEBUG_S_LINES`:
        if !art.line_records.is_empty() {
            let mut recs = art.line_records.clone();
            recs.sort_by_key(|r| r.code_offset);
            let mut lines_p = Vec::new();
            lines_p.extend_from_slice(&0u32.to_le_bytes()); // offCon
            lines_p.extend_from_slice(&1u16.to_le_bytes()); // segCon (.text = 1)
            lines_p.extend_from_slice(&0u16.to_le_bytes()); // flags
            lines_p.extend_from_slice(&(art.text.len() as u32).to_le_bytes()); // cbCon

            let file_idx = recs[0].file_id.saturating_sub(1) as u32;
            let file_chksm_off = file_idx * 8;
            let n_lines = recs.len() as u32;
            let cb_block = 12 + n_lines * 8;
            lines_p.extend_from_slice(&file_chksm_off.to_le_bytes());
            lines_p.extend_from_slice(&n_lines.to_le_bytes());
            lines_p.extend_from_slice(&cb_block.to_le_bytes());
            for rec in &recs {
                lines_p.extend_from_slice(&rec.code_offset.to_le_bytes());
                // Bits 0..24 = start line, bit 31 = fStatement (1):
                let line_word = (rec.line & 0x00FF_FFFF) | 0x8000_0000;
                lines_p.extend_from_slice(&line_word.to_le_bytes());
            }
            push_cv_subsection(&mut debug_s, DEBUG_S_LINES, &lines_p);
        }
    }

    (debug_s, debug_t)
}

/// Emits a Windows PE32+ CodeView PDB 7.0 (`RSDS`) debug directory payload
/// (`IMAGE_DEBUG_TYPE_CODEVIEW = 2`) linking a PE binary to its external `.pdb` file.
pub fn emit_codeview_rsds_pdb70(pdb_path: &str, guid: [u8; 16], age: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(24 + pdb_path.len() + 1);
    out.extend_from_slice(b"RSDS");
    out.extend_from_slice(&guid);
    out.extend_from_slice(&age.to_le_bytes());
    out.extend_from_slice(pdb_path.as_bytes());
    out.push(0);
    out
}
