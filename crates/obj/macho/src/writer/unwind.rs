//! An image's unwind information on arm64: `__unwind_info`, and `__eh_frame`
//! for the functions it can't describe in a compact encoding.
//!
//! Debuggers, crash reports, profilers and `_Unwind_Backtrace` find a
//! function's frame through `__unwind_info`, which maps each function to a
//! 32-bit encoding (`<mach-o/compact_unwind_encoding.h>`):
//!
//! - `UNWIND_ARM64_MODE_FRAME`: a frame record (`stp x29, x30, [sp, #-16]!;
//!   mov x29, sp`), and no other callee-saved register.
//! - `UNWIND_ARM64_MODE_FRAMELESS`: a leaf that only moves `sp`, by a
//!   multiple of 16.
//! - `UNWIND_ARM64_MODE_DWARF`: anything else. The low 24 bits are the offset
//!   of the function's FDE in `__eh_frame`.
//!
//! Obsidian's prologue doesn't keep the layout the compact frame mode's
//! register bits assume (`x19` at `fp - 8`, `x20` at `fp - 16`, in fixed
//! pairs), so a function that saves `x19`–`x28` gets an FDE: CFA is
//! `x29 + 16`, and each register is where its [`FunctionUnwindInfo`] says.
//! `d8`–`d15`, saved below the locals, aren't described.
//!
//! `__unwind_info` has only regular second-level pages, and no personalities
//! or LSDAs: Vertex doesn't unwind.

use alloc::vec::Vec;

use obsidian_obj::{Artifact, FunctionUnwindInfo};

const UNWIND_SECTION_VERSION: u32 = 1;
const UNWIND_SECOND_LEVEL_REGULAR: u32 = 2;
const UNWIND_ARM64_MODE_FRAMELESS: u32 = 0x0200_0000;
const UNWIND_ARM64_MODE_DWARF: u32 = 0x0300_0000;
const UNWIND_ARM64_MODE_FRAME: u32 = 0x0400_0000;
const UNWIND_ARM64_FRAMELESS_STACK_SIZE_MASK: u32 = 0x00FF_F000;
const UNWIND_DWARF_SECTION_OFFSET_MASK: u32 = 0x00FF_FFFF;
/// Entries in one regular second-level page: what fits in 4 KiB, as Apple's
/// `ld` writes them.
const ENTRIES_PER_PAGE: usize = (4096 - 8) / 8;

const DW_CFA_ADVANCE_LOC: u8 = 0x40;
const DW_CFA_OFFSET: u8 = 0x80;
const DW_CFA_ADVANCE_LOC1: u8 = 0x02;
const DW_CFA_ADVANCE_LOC2: u8 = 0x03;
const DW_CFA_DEF_CFA: u8 = 0x0C;
const DW_CFA_DEF_CFA_REGISTER: u8 = 0x0D;
const DW_CFA_DEF_CFA_OFFSET: u8 = 0x0E;
const DW_CFA_NOP: u8 = 0x00;
const DW_EH_PE_PCREL_SDATA4: u8 = 0x1B;
const FP: u8 = 29;
const LR: u8 = 30;
const SP: u8 = 31;

/// An image's unwind information, before addresses are known. Sizes don't
/// depend on addresses, so the sections can be laid out first and filled in
/// by [`Unwind::finish`].
pub(super) struct Unwind {
    /// `(text offset, encoding)`, sorted by offset. Encoding 0 is "no
    /// information", for a gap between functions.
    rows: Vec<(u32, u32)>,
    /// Where the last function ends, as a text offset.
    end: u32,
    eh_frame: Vec<u8>,
    /// Each FDE's `pc_begin` field: its offset in `eh_frame`, and the text
    /// offset of its function.
    pc_begins: Vec<(u32, u32)>,
}

impl Unwind {
    /// Plans `art`'s unwind information (arm64). `None` if it has no
    /// functions with unwind records.
    pub(super) fn plan(art: &Artifact) -> Option<Unwind> {
        let mut records: Vec<&FunctionUnwindInfo> =
            art.unwind_records.iter().filter(|r| r.code_size > 0).collect();
        if records.is_empty() {
            return None;
        }
        records.sort_by_key(|r| r.code_offset);

        let mut eh_frame = cie();
        let mut pc_begins = Vec::new();
        let mut rows: Vec<(u32, u32)> = Vec::with_capacity(records.len() + 1);
        let mut end = 0u32;
        for r in records {
            if r.code_offset < end {
                continue; // overlapping records: keep the first
            }
            if r.code_offset > end {
                rows.push((end, 0));
            }
            let encoding = match compact_encoding(r) {
                Some(e) => e,
                None => {
                    let fde_at = eh_frame.len() as u32;
                    if fde_at & !UNWIND_DWARF_SECTION_OFFSET_MASK != 0 {
                        0 // past what the encoding can point at
                    } else {
                        let pc_begin = fde(&mut eh_frame, r);
                        pc_begins.push((pc_begin, r.code_offset));
                        UNWIND_ARM64_MODE_DWARF | fde_at
                    }
                }
            };
            rows.push((r.code_offset, encoding));
            end = r.code_offset + r.code_size;
        }
        if pc_begins.is_empty() {
            eh_frame.clear();
        }
        Some(Unwind { rows, end, eh_frame, pc_begins })
    }

    /// The size of `__unwind_info`.
    pub(super) fn unwind_info_size(&self) -> usize {
        let pages = self.rows.len().div_ceil(ENTRIES_PER_PAGE);
        28 + 12 * (pages + 1) + 8 * pages + 8 * self.rows.len()
    }

    /// The size of `__eh_frame` (0: no FDEs, so no section).
    pub(super) fn eh_frame_size(&self) -> usize {
        self.eh_frame.len()
    }

    /// The two sections' bytes, now that `__text` is at `text` (an offset
    /// from the image's Mach-O header) and `__eh_frame` at `eh_frame` (an
    /// address in the same space; unused without FDEs).
    pub(super) fn finish(self, text: u32, eh_frame: u32) -> (Vec<u8>, Vec<u8>) {
        let pages: Vec<&[(u32, u32)]> = self.rows.chunks(ENTRIES_PER_PAGE).collect();
        let index_at = 28u32;
        let lsda_at = index_at + 12 * (pages.len() as u32 + 1);
        let mut info = Vec::with_capacity(self.unwind_info_size());
        for v in [UNWIND_SECTION_VERSION, index_at, 0, index_at, 0, index_at, pages.len() as u32 + 1] {
            push_u32(&mut info, v);
        }
        let mut page_at = lsda_at;
        for page in &pages {
            push_u32(&mut info, text + page[0].0);
            push_u32(&mut info, page_at);
            push_u32(&mut info, lsda_at);
            page_at += 8 + 8 * page.len() as u32;
        }
        // The sentinel: where the last function ends.
        push_u32(&mut info, text + self.end);
        push_u32(&mut info, 0);
        push_u32(&mut info, lsda_at);
        for page in &pages {
            push_u32(&mut info, UNWIND_SECOND_LEVEL_REGULAR);
            info.extend_from_slice(&8u16.to_le_bytes());
            info.extend_from_slice(&(page.len() as u16).to_le_bytes());
            for &(off, encoding) in *page {
                push_u32(&mut info, text + off);
                push_u32(&mut info, encoding);
            }
        }
        debug_assert_eq!(info.len(), self.unwind_info_size());

        let mut eh = self.eh_frame;
        for (field, func) in self.pc_begins {
            let pc_rel = (text + func).wrapping_sub(eh_frame + field) as i32;
            eh[field as usize..field as usize + 4].copy_from_slice(&pc_rel.to_le_bytes());
        }
        (info, eh)
    }
}

/// `r`'s compact encoding, if one describes it exactly.
fn compact_encoding(r: &FunctionUnwindInfo) -> Option<u32> {
    if r.uses_fp {
        let only_frame_record = r.saved_regs.iter().all(|&(reg, _)| reg == FP || reg == LR);
        return only_frame_record.then_some(UNWIND_ARM64_MODE_FRAME);
    }
    if !r.saved_regs.is_empty() || r.stack_alloc % 16 != 0 {
        return None;
    }
    let size = (r.stack_alloc / 16) << 12;
    (size & !UNWIND_ARM64_FRAMELESS_STACK_SIZE_MASK == 0).then_some(UNWIND_ARM64_MODE_FRAMELESS | size)
}

/// The one CIE: code alignment 1, data alignment -8, return address in
/// `x30`, FDE addresses PC-relative 4-byte, and CFA = `sp` on entry.
fn cie() -> Vec<u8> {
    let mut body = Vec::new();
    push_u32(&mut body, 0); // CIE id
    body.push(1); // version
    body.extend_from_slice(b"zR\0");
    body.push(1); // code alignment factor
    body.push(0x78); // data alignment factor: sleb128 -8
    body.push(LR);
    body.push(1); // augmentation data length
    body.push(DW_EH_PE_PCREL_SDATA4);
    body.extend_from_slice(&[DW_CFA_DEF_CFA, SP, 0]);
    entry(body)
}

/// Appends `r`'s FDE to `eh` and returns the offset of its `pc_begin`.
///
/// Obsidian's arm64 prologue: with a frame record, `stp x29, x30, [sp,
/// #-16]!` then `mov x29, sp` start it, and the rest only stores registers
/// and moves `sp`; without one, it only moves `sp`. Rows: after each of the
/// first two instructions, and at the prologue's end.
fn fde(eh: &mut Vec<u8>, r: &FunctionUnwindInfo) -> u32 {
    let at = eh.len() as u32;
    let mut body = Vec::new();
    push_u32(&mut body, at + 4); // CIE pointer: back to offset 0
    let pc_begin = at + 4 + body.len() as u32;
    push_u32(&mut body, 0); // pc_begin, filled in by `finish`
    push_u32(&mut body, r.code_size);
    body.push(0); // augmentation data length
    let mut pc = 0u32;
    let mut advance = |body: &mut Vec<u8>, to: u32| {
        let delta = to.saturating_sub(pc);
        pc = pc.max(to);
        match delta {
            0 => {}
            1..=0x3F => body.push(DW_CFA_ADVANCE_LOC | delta as u8),
            0x40..=0xFF => body.extend_from_slice(&[DW_CFA_ADVANCE_LOC1, delta as u8]),
            _ => {
                body.push(DW_CFA_ADVANCE_LOC2);
                body.extend_from_slice(&(delta.min(0xFFFF) as u16).to_le_bytes());
            }
        }
    };
    if r.uses_fp {
        advance(&mut body, 4);
        body.extend_from_slice(&[DW_CFA_DEF_CFA_OFFSET, 16]);
        body.extend_from_slice(&[DW_CFA_OFFSET | FP, 2, DW_CFA_OFFSET | LR, 1]);
        advance(&mut body, 8);
        body.extend_from_slice(&[DW_CFA_DEF_CFA_REGISTER, FP]);
        advance(&mut body, u32::from(r.prologue_size));
        for &(reg, off) in &r.saved_regs {
            if reg != FP && reg != LR && reg < 64 && off < 0 && off % 8 == 0 {
                body.push(DW_CFA_OFFSET | reg);
                push_uleb(&mut body, (-off / 8) as u64);
            }
        }
    } else if r.stack_alloc > 0 {
        advance(&mut body, u32::from(r.prologue_size));
        body.push(DW_CFA_DEF_CFA_OFFSET);
        push_uleb(&mut body, u64::from(r.stack_alloc));
    }
    eh.extend_from_slice(&entry(body));
    pc_begin
}

/// A CIE or FDE: its length, then `body` padded with `DW_CFA_nop` to a
/// multiple of 8 bytes in all.
fn entry(mut body: Vec<u8>) -> Vec<u8> {
    while (4 + body.len()) % 8 != 0 {
        body.push(DW_CFA_NOP);
    }
    let mut out = Vec::with_capacity(4 + body.len());
    push_u32(&mut out, body.len() as u32);
    out.extend_from_slice(&body);
    out
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_uleb(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let byte = (v & 0x7F) as u8;
        v >>= 7;
        if v == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use obsidian_ir::Sym;

    fn record(code_offset: u32, code_size: u32, uses_fp: bool, stack_alloc: u32, saved_regs: &[(u8, i32)]) -> FunctionUnwindInfo {
        FunctionUnwindInfo {
            func_sym: Sym(0),
            code_offset,
            code_size,
            prologue_size: if uses_fp { 16 } else { 4 },
            stack_alloc,
            uses_fp,
            saved_regs: saved_regs.to_vec(),
            call_sites: Vec::new(),
        }
    }

    fn u32_at(b: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
    }

    #[test]
    fn encodings_rows_and_fde_addresses() {
        let mut art = Artifact::new("t", obsidian_ir::Target::aarch64_macos());
        // Out of order, with a gap between 0x20 and 0x30.
        art.unwind_records = alloc::vec![
            record(0x30, 0x40, true, 48, &[(29, -16), (30, -8), (19, -32), (20, -24)]),
            record(0x00, 0x10, true, 16, &[(29, -16), (30, -8)]),
            record(0x10, 0x10, false, 32, &[]),
        ];
        let u = Unwind::plan(&art).unwrap();
        assert_eq!(
            u.rows,
            [(0x00, UNWIND_ARM64_MODE_FRAME), (0x10, UNWIND_ARM64_MODE_FRAMELESS | 0x2000), (0x20, 0), (0x30, UNWIND_ARM64_MODE_DWARF | 0x18)]
        );
        let (text, eh_at) = (0x4000u32, 0x9000u32);
        let (info, eh) = u.finish(text, eh_at);

        // Header, two index entries (one page and the sentinel), one page.
        assert_eq!(u32_at(&info, 0), UNWIND_SECTION_VERSION);
        assert_eq!(u32_at(&info, 24), 2);
        assert_eq!(u32_at(&info, 28), text);
        assert_eq!(u32_at(&info, 40), text + 0x70); // sentinel: the last function's end
        let page = u32_at(&info, 32) as usize;
        assert_eq!(u32_at(&info, page), UNWIND_SECOND_LEVEL_REGULAR);
        assert_eq!(u16::from_le_bytes([info[page + 6], info[page + 7]]), 4);
        assert_eq!(u32_at(&info, page + 8 + 3 * 8), text + 0x30);

        // The FDE at 0x18 points back at the CIE and at its function.
        assert_eq!(u32_at(&eh, 0x18 + 4), 0x18 + 4);
        let pc_begin = 0x18 + 8;
        let target = (eh_at + pc_begin as u32).wrapping_add(u32_at(&eh, pc_begin));
        assert_eq!(target, text + 0x30);
        assert_eq!(u32_at(&eh, pc_begin + 4), 0x40);
    }

    #[test]
    fn frameless_stack_too_big_for_compact_needs_dwarf() {
        let mut art = Artifact::new("t", obsidian_ir::Target::aarch64_macos());
        art.unwind_records = alloc::vec![record(0, 8, false, 4096 * 16, &[]), record(8, 8, false, 0, &[])];
        let u = Unwind::plan(&art).unwrap();
        assert_eq!(u.rows, [(0, UNWIND_ARM64_MODE_DWARF | 0x18), (8, UNWIND_ARM64_MODE_FRAMELESS)]);
        assert!(u.eh_frame_size() > 0x18);
    }
}
