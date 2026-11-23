//! DWARF v4 and DWARF v5 `.debug_line` line-number program encoders.

use alloc::vec::Vec;
use obsidian_ir::Arch;
use obsidian_obj::Artifact;

use crate::{write_sleb128, write_uleb128};

const DW_LNS_COPY: u8 = 1;
const DW_LNS_ADVANCE_PC: u8 = 2;
const DW_LNS_ADVANCE_LINE: u8 = 3;
const DW_LNS_SET_FILE: u8 = 4;
const DW_LNS_SET_COLUMN: u8 = 5;

const DW_LNE_END_SEQUENCE: u8 = 1;
const DW_LNE_SET_ADDRESS: u8 = 2;

// DWARF v5 Line Number Header Content Type & Form codes:
const DW_LNCT_PATH: u64 = 1;
const DW_LNCT_DIRECTORY_INDEX: u64 = 2;
const DW_FORM_STRING: u64 = 0x08;
const DW_FORM_UDATA: u64 = 0x0F;

/// Serializes `art.source_files` and `art.line_records` into a standard DWARF v4 `.debug_line`
/// section buffer. Returns an empty `Vec` if `art.line_records` is empty.
pub fn emit_debug_line(art: &Artifact) -> Vec<u8> {
    if art.line_records.is_empty() {
        return Vec::new();
    }

    let min_inst_len: u8 = match art.target.arch {
        Arch::AArch64 => 4,
        _ => 1,
    };
    let ptr_size = art.target.ptr_bytes() as usize;

    // 1. Build header body (everything after `header_length`):
    let mut header = Vec::new();
    header.push(min_inst_len); // minimum_instruction_length
    header.push(1);            // maximum_operations_per_instruction (DWARF v4)
    header.push(1);            // default_is_stmt = true
    header.push((-5i8) as u8); // line_base = -5
    header.push(14);           // line_range = 14
    header.push(13);           // opcode_base = 13
    // standard_opcode_lengths[1..=12]:
    header.extend_from_slice(&[0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1]);

    // include_directories (empty, terminated by single NUL):
    header.push(0);

    // file_names table: each entry is `name\0`, `dir_idx=0`, `mtime=0`, `size=0`:
    if art.source_files.is_empty() {
        header.extend_from_slice(art.name.as_bytes());
        header.push(0);
        header.push(0);
        header.push(0);
        header.push(0);
    } else {
        for path in &art.source_files {
            header.extend_from_slice(path.as_bytes());
            header.push(0);
            write_uleb128(&mut header, 0); // directory index
            write_uleb128(&mut header, 0); // mtime
            write_uleb128(&mut header, 0); // file size
        }
    }
    header.push(0); // end of file_names table

    // 2. Build line number program (1-based file indices in DWARF v4):
    let prog = encode_line_program(art, min_inst_len, ptr_size, false);

    // 3. Assemble complete DWARF v4 compilation unit:
    let unit_length = 2u32 + 4u32 + (header.len() as u32) + (prog.len() as u32);
    let mut out = Vec::with_capacity(4 + unit_length as usize);
    out.extend_from_slice(&unit_length.to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes()); // DWARF version 4
    out.extend_from_slice(&(header.len() as u32).to_le_bytes());
    out.extend_from_slice(&header);
    out.extend_from_slice(&prog);
    out
}

/// Serializes `art.source_files` and `art.line_records` into a **DWARF v5** `.debug_line`
/// section buffer (DWARF 5 §6.2.4 header with `address_size`, `segment_selector_size`,
/// `directory_entry_format`, and 0-based `file_name_entry_format` tables).
pub fn emit_debug_line_v5(art: &Artifact) -> Vec<u8> {
    if art.line_records.is_empty() {
        return Vec::new();
    }

    let min_inst_len: u8 = match art.target.arch {
        Arch::AArch64 => 4,
        _ => 1,
    };
    let ptr_size = art.target.ptr_bytes() as usize;

    // 1. Build DWARF v5 header body (everything after `header_length`):
    let mut header = Vec::new();
    header.push(min_inst_len); // minimum_instruction_length
    header.push(1);            // maximum_operations_per_instruction
    header.push(1);            // default_is_stmt = true
    header.push((-5i8) as u8); // line_base = -5
    header.push(14);           // line_range = 14
    header.push(13);           // opcode_base = 13
    header.extend_from_slice(&[0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1]);

    // directory_entry_format_count = 1: (DW_LNCT_path, DW_FORM_string)
    header.push(1);
    write_uleb128(&mut header, DW_LNCT_PATH);
    write_uleb128(&mut header, DW_FORM_STRING);
    // directories_count = 1: entry 0 = "."
    write_uleb128(&mut header, 1);
    header.extend_from_slice(b".\0");

    // file_name_entry_format_count = 2: (DW_LNCT_path, DW_FORM_string), (DW_LNCT_directory_index, DW_FORM_udata)
    header.push(2);
    write_uleb128(&mut header, DW_LNCT_PATH);
    write_uleb128(&mut header, DW_FORM_STRING);
    write_uleb128(&mut header, DW_LNCT_DIRECTORY_INDEX);
    write_uleb128(&mut header, DW_FORM_UDATA);

    // DWARF v5 file table is 0-indexed (index 0 = primary compilation unit file, indices 1..N = art.source_files):
    let primary = art
        .source_files
        .first()
        .map(|s| s.as_str())
        .unwrap_or(art.name.as_str());
    let file_count = 1 + art.source_files.len().max(1);
    write_uleb128(&mut header, file_count as u64);
    // Entry 0: primary CU file
    header.extend_from_slice(primary.as_bytes());
    header.push(0);
    write_uleb128(&mut header, 0);
    // Entries 1..=N: matching 1-based `LineRecord::file_id` directly!
    if art.source_files.is_empty() {
        header.extend_from_slice(art.name.as_bytes());
        header.push(0);
        write_uleb128(&mut header, 0);
    } else {
        for path in &art.source_files {
            header.extend_from_slice(path.as_bytes());
            header.push(0);
            write_uleb128(&mut header, 0);
        }
    }

    // 2. Build line number program:
    let prog = encode_line_program(art, min_inst_len, ptr_size, true);

    // 3. Assemble complete DWARF v5 unit:
    //    version(2) + address_size(1) + segment_selector_size(1) + header_length(4) + header + prog
    let unit_length = 2u32 + 1u32 + 1u32 + 4u32 + (header.len() as u32) + (prog.len() as u32);
    let mut out = Vec::with_capacity(4 + unit_length as usize);
    out.extend_from_slice(&unit_length.to_le_bytes());
    out.extend_from_slice(&5u16.to_le_bytes()); // DWARF version 5
    out.push(ptr_size as u8);                   // address_size
    out.push(0);                                // segment_selector_size
    out.extend_from_slice(&(header.len() as u32).to_le_bytes());
    out.extend_from_slice(&header);
    out.extend_from_slice(&prog);
    out
}

fn encode_line_program(
    art: &Artifact,
    min_inst_len: u8,
    ptr_size: usize,
    _is_v5: bool,
) -> Vec<u8> {
    let mut prog = Vec::new();
    let mut cur_file: u16 = 1;
    let mut cur_line: i64 = 1;
    let mut cur_col: u16 = 0;

    let mut recs = art.line_records.clone();
    recs.sort_by_key(|r| r.code_offset);

    let first_addr = recs[0].code_offset as u64;
    prog.push(0); // extended opcode marker
    write_uleb128(&mut prog, (1 + ptr_size) as u64);
    prog.push(DW_LNE_SET_ADDRESS);
    if ptr_size == 8 {
        prog.extend_from_slice(&first_addr.to_le_bytes());
    } else {
        prog.extend_from_slice(&(first_addr as u32).to_le_bytes());
    }
    let mut cur_addr: u64 = first_addr;

    for rec in &recs {
        let target_addr = rec.code_offset as u64;
        if target_addr > cur_addr {
            let delta_units = (target_addr - cur_addr) / (min_inst_len as u64);
            if delta_units > 0 {
                prog.push(DW_LNS_ADVANCE_PC);
                write_uleb128(&mut prog, delta_units);
                cur_addr += delta_units * (min_inst_len as u64);
            }
        }
        let target_file = rec.file_id.max(1);
        if target_file != cur_file {
            prog.push(DW_LNS_SET_FILE);
            write_uleb128(&mut prog, target_file as u64);
            cur_file = target_file;
        }
        if rec.col != cur_col {
            prog.push(DW_LNS_SET_COLUMN);
            write_uleb128(&mut prog, rec.col as u64);
            cur_col = rec.col;
        }
        let target_line = rec.line as i64;
        if target_line != cur_line {
            prog.push(DW_LNS_ADVANCE_LINE);
            write_sleb128(&mut prog, target_line - cur_line);
            cur_line = target_line;
        }
        prog.push(DW_LNS_COPY);
    }

    let end_addr = art.text.len() as u64;
    if end_addr > cur_addr {
        let delta_units = (end_addr - cur_addr) / (min_inst_len as u64);
        if delta_units > 0 {
            prog.push(DW_LNS_ADVANCE_PC);
            write_uleb128(&mut prog, delta_units);
        }
    }
    prog.push(0);
    prog.push(1);
    prog.push(DW_LNE_END_SEQUENCE);
    prog
}
