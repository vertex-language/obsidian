//! DWARF CFI `.eh_frame`, Itanium LSDA (`.gcc_except_table`), and Windows x64 `.pdata`/`.xdata`
//! frame-unwinding encoders.

use alloc::vec::Vec;
use obsidian_ir::Arch;
use obsidian_obj::{Artifact, FunctionUnwindInfo};

use crate::{write_sleb128, write_uleb128};

const DW_CFA_NOP: u8 = 0x00;
const DW_CFA_ADVANCE_LOC_MASK: u8 = 0x40;
const DW_CFA_ADVANCE_LOC1: u8 = 0x02;
const DW_CFA_ADVANCE_LOC2: u8 = 0x03;
const DW_CFA_OFFSET_MASK: u8 = 0x80;
const DW_CFA_DEF_CFA: u8 = 0x0C;
const DW_CFA_DEF_CFA_OFFSET: u8 = 0x0E;
const DW_EH_PE_PCREL_SDATA4: u8 = 0x1B;

/// Serializes `art.unwind_records` into a DWARF CFI `.eh_frame` section buffer
/// (one CIE followed by one FDE per function, terminated by a 4-byte zero sentinel).
pub fn emit_eh_frame(art: &Artifact) -> Vec<u8> {
    if art.unwind_records.is_empty() {
        return Vec::new();
    }

    let (code_align, data_align, ra_reg, sp_reg, fp_reg, init_cfa_off, init_ra_saved) =
        match art.target.arch {
            Arch::AArch64 => (4u64, -8i64, 30u64, 31u64, 29u64, 0u64, false),
            _ => (1u64, -8i64, 16u64, 7u64, 6u64, 8u64, true), // x86-64 SysV/Darwin
        };

    let mut out = Vec::new();

    // 1. Emit CIE (Common Information Entry):
    let mut cie_body = Vec::new();
    cie_body.extend_from_slice(&0u32.to_le_bytes()); // CIE_id = 0 in `.eh_frame`
    cie_body.push(1);                                // CIE version = 1
    cie_body.extend_from_slice(b"zR\0");             // augmentation: sized + FDE pointer encoding
    write_uleb128(&mut cie_body, code_align);
    write_sleb128(&mut cie_body, data_align);
    write_uleb128(&mut cie_body, ra_reg);
    write_uleb128(&mut cie_body, 1);                 // augmentation data length = 1
    cie_body.push(DW_EH_PE_PCREL_SDATA4);            // FDE pointer encoding

    cie_body.push(DW_CFA_DEF_CFA);
    write_uleb128(&mut cie_body, sp_reg);
    write_uleb128(&mut cie_body, init_cfa_off);
    if init_ra_saved {
        cie_body.push(DW_CFA_OFFSET_MASK | (ra_reg as u8));
        write_uleb128(&mut cie_body, 1);
    }
    while (4 + cie_body.len()) % 8 != 0 {
        cie_body.push(DW_CFA_NOP);
    }
    out.extend_from_slice(&(cie_body.len() as u32).to_le_bytes());
    out.extend_from_slice(&cie_body);

    // 2. Emit one FDE (Frame Description Entry) per function:
    for info in &art.unwind_records {
        let fde_start = out.len();
        let mut fde_body = Vec::new();
        let cie_ptr = (fde_start + 4) as u32;
        fde_body.extend_from_slice(&cie_ptr.to_le_bytes());
        fde_body.extend_from_slice(&(info.code_offset as i32).to_le_bytes());
        fde_body.extend_from_slice(&info.code_size.to_le_bytes());
        write_uleb128(&mut fde_body, 0);

        if info.prologue_size > 0
            && (info.stack_alloc > 0 || info.uses_fp || !info.saved_regs.is_empty())
        {
            let delta = (info.prologue_size as u64) / code_align;
            if delta > 0 && delta < 64 {
                fde_body.push(DW_CFA_ADVANCE_LOC_MASK | (delta as u8));
            } else if delta <= 0xFF {
                fde_body.push(DW_CFA_ADVANCE_LOC1);
                fde_body.push(delta as u8);
            } else {
                fde_body.push(DW_CFA_ADVANCE_LOC2);
                fde_body.extend_from_slice(&(delta as u16).to_le_bytes());
            }

            if info.uses_fp {
                // The frame pointer points at the 16-byte frame record (saved frame pointer and
                // return address) just below the CFA, on x86-64 and AArch64 alike.
                fde_body.push(DW_CFA_DEF_CFA);
                write_uleb128(&mut fde_body, fp_reg);
                write_uleb128(&mut fde_body, 16);
            } else {
                let total_cfa = init_cfa_off + (info.stack_alloc as u64);
                if total_cfa != init_cfa_off {
                    fde_body.push(DW_CFA_DEF_CFA_OFFSET);
                    write_uleb128(&mut fde_body, total_cfa);
                }
            }
            for &(dwarf_reg, cfa_off) in &info.saved_regs {
                if cfa_off <= 0 && ((-cfa_off) % 8 == 0) {
                    let factored = ((-cfa_off) / 8) as u64;
                    if dwarf_reg < 64 {
                        fde_body.push(DW_CFA_OFFSET_MASK | dwarf_reg);
                        write_uleb128(&mut fde_body, factored);
                    }
                }
            }
        }

        while (4 + fde_body.len()) % 8 != 0 {
            fde_body.push(DW_CFA_NOP);
        }
        out.extend_from_slice(&(fde_body.len() as u32).to_le_bytes());
        out.extend_from_slice(&fde_body);
    }

    out.extend_from_slice(&0u32.to_le_bytes());
    out
}

/// Serializes an Itanium C++ ABI Language-Specific Data Area (LSDA / `.gcc_except_table`)
/// call-site table for `info.call_sites` (populated by `Opcode::CallUnwind`).
pub fn emit_lsda(info: &FunctionUnwindInfo) -> Vec<u8> {
    if info.call_sites.is_empty() {
        return Vec::new();
    }
    let mut cs_table = Vec::new();
    for cs in &info.call_sites {
        write_uleb128(&mut cs_table, cs.call_offset as u64);
        write_uleb128(&mut cs_table, cs.call_len as u64);
        write_uleb128(&mut cs_table, cs.landing_pad_offset as u64);
        write_uleb128(&mut cs_table, 0);
    }
    let mut out = Vec::with_capacity(4 + cs_table.len());
    out.push(0xFF); // DW_EH_PE_omit for LPStart
    out.push(0xFF); // DW_EH_PE_omit for TType
    out.push(0x01); // DW_EH_PE_uleb128 for call-site table entries
    write_uleb128(&mut out, cs_table.len() as u64);
    out.extend_from_slice(&cs_table);
    out
}

/// Windows x64 `UNWIND_INFO` flag: no exception or termination handler (`0x00`).
pub const UNW_FLAG_NHANDLER: u8 = 0x00;
/// Windows x64 `UNWIND_INFO` flag: function has an exception handler (`0x01`).
pub const UNW_FLAG_EHANDLER: u8 = 0x01;
/// Windows x64 `UNWIND_INFO` flag: function has a termination/unwind handler (`0x02`).
pub const UNW_FLAG_UHANDLER: u8 = 0x02;
/// Windows x64 `UNWIND_INFO` flag: chained unwind info (`0x04`).
pub const UNW_FLAG_CHAININFO: u8 = 0x04;

/// Serializes a Windows x64 `__C_specific_handler` `SCOPE_TABLE` (`Count: u32` followed by
/// 16-byte `[BeginAddress, EndAddress, HandlerAddress, JumpTarget]` `SCOPE_RECORD` entries)
/// for `info.call_sites` (populated by `Opcode::CallUnwind`).
pub fn emit_win64_seh_scope_table(info: &FunctionUnwindInfo) -> Vec<u8> {
    if info.call_sites.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(4 + info.call_sites.len() * 16);
    out.extend_from_slice(&(info.call_sites.len() as u32).to_le_bytes());
    for cs in &info.call_sites {
        let begin_addr = info.code_offset + cs.call_offset;
        let end_addr = begin_addr + cs.call_len;
        // `EXCEPTION_EXECUTE_HANDLER` (`1`) tells `__C_specific_handler` to transfer control to `JumpTarget`:
        let handler_addr: u32 = 1;
        let jump_target = if cs.landing_pad_offset != 0 {
            info.code_offset + cs.landing_pad_offset
        } else {
            0
        };
        out.extend_from_slice(&begin_addr.to_le_bytes());
        out.extend_from_slice(&end_addr.to_le_bytes());
        out.extend_from_slice(&handler_addr.to_le_bytes());
        out.extend_from_slice(&jump_target.to_le_bytes());
    }
    out
}

/// Serializes `art.unwind_records` into Windows x64 `(.pdata, .xdata)` section buffers.
pub fn emit_win64_unwind(art: &Artifact) -> (Vec<u8>, Vec<u8>) {
    emit_win64_unwind_with_handler(art, 0)
}

/// Serializes `art.unwind_records` into Windows x64 `(.pdata, .xdata)` section buffers,
/// using `handler_rva` as the 32-bit `ExceptionHandler` RVA in `.xdata` for any function
/// with unwinding call sites (`!info.call_sites.is_empty()`).
pub fn emit_win64_unwind_with_handler(art: &Artifact, handler_rva: u32) -> (Vec<u8>, Vec<u8>) {
    if art.unwind_records.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let mut pdata = Vec::with_capacity(art.unwind_records.len() * 12);
    let mut xdata = Vec::new();

    for info in &art.unwind_records {
        while (xdata.len() % 4) != 0 {
            xdata.push(0);
        }
        let xdata_off = xdata.len() as u32;

        pdata.extend_from_slice(&info.code_offset.to_le_bytes());
        pdata.extend_from_slice(&(info.code_offset + info.code_size).to_le_bytes());
        pdata.extend_from_slice(&xdata_off.to_le_bytes());

        let mut codes: Vec<u16> = Vec::new();
        let prolog_off = info.prologue_size.min(255) as u8;
        let code = |op: u8, op_info: u8| (prolog_off as u16) | ((((op_info << 4) | op) as u16) << 8);

        // `saved_regs` lists the GPR pushes in prologue order (DWARF numbers); the rest of
        // `stack_alloc` is one `sub rsp`. Unwind codes run in reverse prologue order.
        let pushes: Vec<u8> = info
            .saved_regs
            .iter()
            .filter_map(|&(dwarf, _)| win64_gpr_from_dwarf(dwarf))
            .collect();
        let pushes = if pushes.len() == info.saved_regs.len() && (pushes.len() as u32) * 8 <= info.stack_alloc {
            pushes
        } else {
            Vec::new()
        };
        let alloc = info.stack_alloc - (pushes.len() as u32) * 8;
        // A frame pointer is RBP pushed first; it then points `below` bytes above the final RSP.
        // Windows describes it as if set last, `FrameOffset * 16` bytes above RSP.
        let below = alloc + (pushes.len().saturating_sub(1) as u32) * 8;
        let frame_offset = if info.uses_fp && pushes.first() == Some(&WIN64_RBP) && below % 16 == 0 && below / 16 <= 15 {
            Some((below / 16) as u8)
        } else {
            None
        };
        if frame_offset.is_some() {
            codes.push(code(UWOP_SET_FPREG, 0));
        }
        if alloc >= 8 && alloc <= 128 && (alloc % 8) == 0 {
            codes.push(code(UWOP_ALLOC_SMALL, ((alloc - 8) / 8) as u8));
        } else if alloc > 128 && (alloc % 8) == 0 {
            let scaled = alloc / 8;
            if scaled <= u16::MAX as u32 {
                codes.push(code(UWOP_ALLOC_LARGE, 0));
                codes.push(scaled as u16);
            } else {
                codes.push(code(UWOP_ALLOC_LARGE, 1));
                codes.push((alloc & 0xFFFF) as u16);
                codes.push((alloc >> 16) as u16);
            }
        }
        for &reg in pushes.iter().rev() {
            codes.push(code(UWOP_PUSH_NONVOL, reg));
        }

        let flags = if info.call_sites.is_empty() {
            UNW_FLAG_NHANDLER
        } else {
            UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER
        };
        xdata.push(1 | (flags << 3));
        xdata.push(prolog_off);
        xdata.push(codes.len() as u8);
        xdata.push(match frame_offset {
            Some(off) => WIN64_RBP | (off << 4),
            None => 0,
        });
        for c in &codes {
            xdata.extend_from_slice(&c.to_le_bytes());
        }
        if (codes.len() & 1) != 0 {
            xdata.extend_from_slice(&0u16.to_le_bytes());
        }
        if !info.call_sites.is_empty() {
            xdata.extend_from_slice(&handler_rva.to_le_bytes());
            xdata.extend_from_slice(&emit_win64_seh_scope_table(info));
        }
    }

    (pdata, xdata)
}

/// Helper to build a [`FunctionUnwindInfo`] record cleanly.
pub fn make_unwind_info(
    func_sym: obsidian_ir::Sym,
    code_offset: u32,
    code_size: u32,
    prologue_size: u16,
    stack_alloc: u32,
    uses_fp: bool,
    saved_regs: Vec<(u8, i32)>,
) -> FunctionUnwindInfo {
    FunctionUnwindInfo {
        func_sym,
        code_offset,
        code_size,
        prologue_size,
        stack_alloc,
        uses_fp,
        saved_regs,
        call_sites: Vec::new(),
    }
}

const UWOP_PUSH_NONVOL: u8 = 0;
const UWOP_ALLOC_LARGE: u8 = 1;
const UWOP_ALLOC_SMALL: u8 = 2;
const UWOP_SET_FPREG: u8 = 3;
/// RBP in the Windows x64 register numbering.
const WIN64_RBP: u8 = 5;

/// Maps an x86-64 DWARF register number (`rax, rdx, rcx, rbx, rsi, rdi, rbp, rsp, r8..r15`)
/// to the Windows x64 unwind numbering (`rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi, r8..r15`).
fn win64_gpr_from_dwarf(dwarf: u8) -> Option<u8> {
    Some(match dwarf {
        0 => 0,
        1 => 2,
        2 => 1,
        3 => 3,
        4 => 6,
        5 => 7,
        6 => 5,
        7 => 4,
        8..=15 => dwarf,
        _ => return None,
    })
}
