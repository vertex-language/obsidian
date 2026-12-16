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
//! instruction may be reused for that instruction's result.
//!
//! Out of SGPRs, the value live there that is needed furthest ahead is *spilled* to lanes of a
//! VGPR kept for that through the whole function: `v_writelane_b32` after each instruction
//! that writes it, `v_readlane_b32` into a register of its own before each that reads it, both
//! regardless of EXEC. Then allocation starts again. The values worth it are long-lived and
//! seldom read, as the entry masks of masked control flow are (which can fill GFX942's SGPRs,
//! each mask two of them). Running out of VGPRs is an error: VGPRs are not spilled yet.

use alloc::vec;
use alloc::vec::Vec;

use obsidian_isa_amdgpu::{code, Arch, Mods, Op, Operand, MAX_OPS};

use crate::kernel::Usage;
use crate::mir::{Class, Item, MFunc, MInst, Opnd};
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

/// Why an allocation failed.
enum Fail {
    /// Out of SGPRs, with the SGPR values live there: `(vreg, end of its interval)`.
    Sgprs(Vec<(usize, usize)>),
    Other(AmdgpuError),
}

/// Allocates `f`'s registers, spilling SGPRs into VGPR lanes as needed (which changes `f`).
pub fn allocate(f: &mut MFunc, max_vgprs: u16, arch: Arch, func_name: &str) -> Result<Assignment, AmdgpuError> {
    let num_sgprs = sgpr_limit(arch);
    let lanes: u8 = if arch.is_gfx9() { 64 } else { 32 };
    // The spill VGPRs, with the lanes used in the last one.
    let mut slot: Option<(u32, u8)> = None;
    let mut unspillable = vec![false; f.vregs.len()];
    let mut spilled = 0u32;
    loop {
        match try_allocate(f, max_vgprs, num_sgprs, arch, func_name) {
            Ok(mut a) => {
                a.usage.sgpr_spills = spilled;
                return Ok(a);
            }
            Err(Fail::Other(e)) => return Err(e),
            Err(Fail::Sgprs(live)) => {
                unspillable.resize(f.vregs.len(), false);
                let victim = live
                    .iter()
                    .filter(|&&(r, _)| f.vregs[r].fixed.is_none() && !unspillable[r])
                    .max_by_key(|&&(r, end)| (end, f.vregs[r].width))
                    .map(|&(r, _)| r);
                let Some(r) = victim else {
                    return Err(AmdgpuError::in_func(func_name, "out of scalar registers"));
                };
                let w = f.vregs[r].width;
                let (v, at) = match slot {
                    Some((v, used)) if used + w <= lanes => (v, used),
                    _ => {
                        let v = f.vreg(Class::V, 1);
                        f.vregs[v as usize].pinned = true;
                        (v, 0)
                    }
                };
                slot = Some((v, at + w));
                spilled += u32::from(w);
                spill(f, r as u32, v, at, arch);
                unspillable.resize(f.vregs.len(), true);
                unspillable[r] = true;
            }
        }
    }
}

/// SGPRs to allocate from. (Tests may lower it, to spill on every kernel of the suite.)
fn sgpr_limit(arch: Arch) -> u16 {
    let all = if arch.is_gfx9() { NUM_SGPRS_GFX9 } else { NUM_SGPRS };
    #[cfg(test)]
    if let Some(n) = std::env::var("OBSIDIAN_AMDGPU_SGPR_LIMIT").ok().and_then(|n| n.parse::<u16>().ok()) {
        return n.min(all);
    }
    all
}

/// Moves vreg `r` to lanes `at..` of VGPR vreg `v`: each instruction reading it reads a new
/// vreg loaded just before, and each writing it writes a new vreg stored just after.
fn spill(f: &mut MFunc, r: u32, v: u32, at: u8, arch: Arch) {
    let w = f.vregs[r as usize].width;
    let op = |name: &str| if arch == Arch::Gfx942 { Op::on(Arch::Gfx942, name).expect("a GFX942 instruction") } else { Op::named(name) };
    let (read, write) = (op("v_readlane_b32"), op("v_writelane_b32"));
    let lane = |d: u8| Opnd::Phys(Operand::int(i64::from(at + d)));
    let inst = |op: Op, ops: &[Opnd]| {
        let mut all = [Opnd::None; MAX_OPS];
        all[..ops.len()].copy_from_slice(ops);
        Item::Inst(MInst { op, ops: all, m: Mods::default(), ndefs: 1, target: None, reloc: None })
    };
    let items = core::mem::take(&mut f.items);
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Item::Inst(mut i) = item else {
            out.push(item);
            continue;
        };
        let nd = i.ndefs as usize;
        let is_r = |o: &Opnd| matches!(o, Opnd::Virt { r: x, .. } if *x == r);
        let reads = i.ops[nd..].iter().any(is_r);
        let writes = i.ops[..nd].iter().any(is_r);
        if !reads && !writes {
            out.push(Item::Inst(i));
            continue;
        }
        let t = f.vreg(Class::S, w);
        if reads {
            for d in 0..w {
                out.push(inst(read, &[Opnd::Virt { r: t, lo: d, n: 1 }, Opnd::Virt { r: v, lo: 0, n: 1 }, lane(d)]));
            }
        }
        let mut written = 0u8; // dwords, as bits
        for (k, o) in i.ops.iter_mut().enumerate() {
            if let Opnd::Virt { r: x, lo, n } = *o
                && x == r
            {
                *o = Opnd::Virt { r: t, lo, n };
                if k < nd {
                    written |= (((1u16 << n) - 1) << lo) as u8;
                }
            }
        }
        out.push(Item::Inst(i));
        for d in (0..w).filter(|d| written >> d & 1 != 0) {
            out.push(inst(write, &[Opnd::Virt { r: v, lo: 0, n: 1 }, Opnd::Virt { r: t, lo: d, n: 1 }, lane(d)]));
        }
    }
    f.items = out;
}

fn try_allocate(f: &MFunc, max_vgprs: u16, num_sgprs: u16, arch: Arch, func_name: &str) -> Result<Assignment, Fail> {
    let gfx9 = arch.is_gfx9();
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
        if v.pinned && start[r] != usize::MAX {
            start[r] = 0;
            end[r] = idx;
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
                    return Err(Fail::Other(AmdgpuError::in_func(func_name, "an input register is taken (internal error)")));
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
                match found {
                    Some(b) => b,
                    None if v.class == Class::S => {
                        let live = (0..n)
                            .filter(|&q| f.vregs[q].class == Class::S && start[q] != usize::MAX && start[q] <= st && end[q] >= st)
                            .map(|q| (q, end[q]))
                            .collect();
                        return Err(Fail::Sgprs(live));
                    }
                    None => {
                        return Err(Fail::Other(AmdgpuError::in_func(
                            func_name,
                            "out of vector registers (VGPRs are not spilled yet)",
                        )))
                    }
                }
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
    Ok(Assignment { phys, usage: Usage { sgprs, vgprs: max_v as u32, sgpr_spills: 0 } })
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
