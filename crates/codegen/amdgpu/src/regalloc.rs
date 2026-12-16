//! Register allocation: linear scan over the laid-out instruction stream.
//!
//! The stream is in execution order for divergent regions (a region's `then` side runs, then
//! its `else` side, with EXEC narrowed), so one interval per virtual register, from its first
//! appearance to its last, is a correct live range there. Loops need one fix: a register live
//! into a loop header stays live to the loop's last backward branch, so its value survives the
//! next trip. And where lanes leave a loop on different trips, those that have left hold values
//! while the others go around again: a register written in a loop and read after it belongs to
//! its value from the loop's header on. (A VGPR only if some code writes to lanes that are not
//! active; nothing else can reach it.)
//!
//! SGPR tuples are aligned (a pair to an even register, four or more to a multiple of four);
//! VGPR tuples need no alignment on GFX10 and later, and start at an even register on GFX942
//! (a register read as the low half of a 64-bit operand too). A register whose last read is in an
//! instruction may be reused for that instruction's result. There is no spilling yet: running
//! out of registers is an error.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use obsidian_isa_amdgpu::{code, Arch, Operand};

use crate::kernel::Usage;
use crate::mir::{Class, Item, MFunc, Opnd};
use crate::AmdgpuError;

/// SGPRs `s0`..`s105` (GFX10 and later; GFX9 has `s0`..`s101`, then `flat_scratch` and the
/// XNACK mask).
const NUM_SGPRS: u16 = 106;
const NUM_SGPRS_GFX9: u16 = 102;

/// A physical assignment: the operand code of each virtual register's first dword.
pub struct Assignment {
    pub phys: Vec<u16>,
    pub usage: Usage,
}

pub fn allocate(f: &MFunc, max_vgprs: u16, arch: Arch, func_name: &str) -> Result<Assignment, AmdgpuError> {
    let gfx9 = arch.is_gfx9();
    let num_sgprs = if gfx9 { NUM_SGPRS_GFX9 } else { NUM_SGPRS };
    let n = f.vregs.len();
    let mut start = vec![usize::MAX; n];
    let mut end = vec![0usize; n];
    let mut label_pos = vec![0usize; f.labels as usize];
    let mut back: Vec<(usize, usize)> = Vec::new();
    let mut idx = 0usize;
    let mut uses_vcc = false;
    let mut wide_extra = vec![false; n];
    for item in &f.items {
        match item {
            Item::Label(l) => label_pos[*l as usize] = idx,
            Item::Inst(i) => {
                for o in &i.ops {
                    if let Some(r) = o.virt() {
                        let r = r as usize;
                        start[r] = start[r].min(idx);
                        end[r] = end[r].max(idx);
                        if let Opnd::Wide(_) = o {
                            wide_extra[r] = true;
                        }
                    }
                    if let Opnd::Phys(Operand::Reg { code: code::VCC_LO, .. }) = o {
                        uses_vcc = true;
                    }
                }
                idx += 1;
            }
        }
    }
    let mut idx = 0usize;
    for item in &f.items {
        if let Item::Inst(i) = item {
            if let Some(t) = i.target
                && label_pos[t as usize] <= idx
            {
                back.push((label_pos[t as usize], idx));
            }
            idx += 1;
        }
    }
    for (r, v) in f.vregs.iter().enumerate() {
        if v.fixed.is_some() {
            start[r] = 0;
        }
    }
    // Live into a loop header: live to the latch. Live out of a loop: live from its header.
    let mut changed = true;
    while changed {
        changed = false;
        for &(header, latch) in &back {
            for r in 0..n {
                if start[r] < header && end[r] >= header && end[r] < latch {
                    end[r] = latch;
                    changed = true;
                }
                if start[r] != usize::MAX
                    && start[r] > header
                    && start[r] <= latch
                    && end[r] > latch
                    && (f.vregs[r].class == Class::S || f.whole_wave)
                {
                    start[r] = header;
                    changed = true;
                }
            }
        }
    }

    let mut order: Vec<usize> = (0..n).filter(|&r| start[r] != usize::MAX).collect();
    order.sort_by_key(|&r| (start[r], f.vregs[r].fixed.is_none()));
    let mut phys = vec![0u16; n];
    // Per physical register: the start and end of the interval holding it, if any.
    let mut s_busy: Vec<Option<(usize, usize)>> = vec![None; NUM_SGPRS as usize];
    let mut v_busy: Vec<Option<(usize, usize)>> = vec![None; 256];
    let (mut max_s, mut max_v) = (0u16, 0u16);
    for &r in &order {
        let v = f.vregs[r];
        let w = v.width as usize;
        let (busy, limit, align) = match v.class {
            Class::S => (&mut s_busy, num_sgprs as usize, if w >= 4 { 4 } else if w == 2 { 2 } else { 1 }),
            Class::V => (&mut v_busy, max_vgprs as usize, if gfx9 && (w >= 2 || wide_extra[r]) { 2 } else { 1 }),
        };
        // Free registers whose interval ended before this one starts, or at its start when
        // that was a read (a value read for the last time by the instruction defining this
        // one), not another result of the same instruction.
        let st = start[r];
        let ec = v.early_clobber;
        let free = |b: &Option<(usize, usize)>| b.is_none_or(|(s, e)| e < st || (e == st && s < st && !ec));
        let base = match v.fixed {
            Some(c) => {
                let b = if v.class == Class::V { (c - code::VGPR0) as usize } else { c as usize };
                if !(b..b + w).all(|i| i < busy.len() && free(&busy[i])) {
                    return Err(AmdgpuError::in_func(func_name, "an input register is taken (internal error)"));
                }
                b
            }
            None => {
                let mut found = None;
                let mut b = 0;
                while b + w <= limit {
                    if (b..b + w).all(|i| free(&busy[i])) {
                        found = Some(b);
                        break;
                    }
                    b += align;
                }
                found.ok_or_else(|| {
                    AmdgpuError::in_func(
                        func_name,
                        format!("out of {} registers (spilling is not supported yet)", if v.class == Class::S { "scalar" } else { "vector" }),
                    )
                })?
            }
        };
        for slot in busy.iter_mut().skip(base).take(w) {
            *slot = Some((start[r], end[r]));
        }
        let top = (base + w + usize::from(wide_extra[r])) as u16;
        match v.class {
            Class::S => {
                phys[r] = base as u16;
                max_s = max_s.max(top);
            }
            Class::V => {
                phys[r] = code::VGPR0 + base as u16;
                max_v = max_v.max(top);
            }
        }
    }
    // GFX9 counts VCC, `flat_scratch` and the XNACK mask too, as LLVM always does on GFX942.
    let sgprs = max_s as u32 + if gfx9 { 6 } else if uses_vcc { 2 } else { 0 };
    Ok(Assignment { phys, usage: Usage { sgprs, vgprs: max_v as u32 } })
}

/// The physical operand for `o`.
pub fn resolve(o: Opnd, a: &Assignment) -> Operand {
    match o {
        Opnd::None => Operand::None,
        Opnd::Phys(p) => p,
        Opnd::Virt { r, lo, n } => Operand::Reg { code: a.phys[r as usize] + lo as u16, count: n },
        Opnd::Wide(r) => Operand::Reg { code: a.phys[r as usize], count: 2 },
    }
}
