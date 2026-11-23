//! Physical register assignment, spill-slot allocation, occupancy tracking, and inline-asm register parsing.

use alloc::vec::Vec;
use obsidian_abi::{AbiSig, ArgLoc, RegBank};
use obsidian_ir::{Arch, Target, Type};

use super::ActiveReg;

#[allow(clippy::too_many_arguments)]
pub(super) fn alloc_value_loc(
    target: Target,
    abi: &AbiSig,
    ty: Type,
    range: crate::liveness::LiveRange,
    tied_src0_reg: Option<u8>,
    is_false_dep_op: bool,
    false_dep_ring_cursor: &mut u8,
    occupied_gpr_mask: &mut u32,
    occupied_addr_mask: &mut u32,
    occupied_vec_mask: &mut u32,
    dirty_callee_saved_mask: &mut u32,
    dirty_callee_saved_vec_mask: &mut u32,
    spill_offset: &mut u32,
) -> ArgLoc {
    // 1. Floating-point and SIMD vector types (`F32`, `F64`, `V128`):
    //    - Caller-saved scratch regs reserved for codegen:
    //        x86-64 SysV64: XMM14 & XMM15 -> caller pool XMM0..XMM13 (14 regs)
    //        x86-64 Win64 : XMM4  & XMM5  -> caller pool XMM0..XMM3 (4 regs) + callee-saved XMM6..XMM15 (10 regs, full 128-bit)
    //        AArch64      : V16   & V17   -> caller pool V0..V7, V18..V31 (22 regs) + callee-saved D8..D15 (8 regs, low 64-bit)
    if matches!(ty, Type::F32 | Type::F64 | Type::V128) {
        let scratch_vec_mask = match target.arch {
            Arch::AArch64 => (1u32 << 16) | (1u32 << 17), // V16 & V17
            Arch::X86_64 if target.os == obsidian_ir::Os::Windows => (1u32 << 4) | (1u32 << 5), // XMM4 & XMM5
            Arch::X86_64 => (1u32 << 14) | (1u32 << 15), // XMM14 & XMM15
            _ => 0,
        };
        let caller_vec_pool = (abi.caller_saved_vec_mask & !scratch_vec_mask) & !*occupied_vec_mask;
        let callee_vec_pool = abi.callee_saved_vec_mask & !*occupied_vec_mask;

        if range.spans_call {
            // Only allocate a callee-saved FP/SIMD reg across a call if the full value width is ABI-preserved
            // (Win64 preserves full 128-bit XMM6..XMM15; AArch64 preserves only low 64-bit D8..D15, not V128):
            let vec_callee_safe = ty != Type::V128 || target.arch != Arch::AArch64;
            if vec_callee_safe {
                if let Some(vreg) = pick_free_bit(callee_vec_pool) {
                    *occupied_vec_mask |= 1u32 << vreg;
                    *dirty_callee_saved_vec_mask |= 1u32 << vreg;
                    return ArgLoc::float_vec(vreg);
                }
            }
            return alloc_spill_slot(ty, target.ptr_bytes(), spill_offset);
        }

        // Non-call-spanning: prefer return-register hint (`XMM0`/`XMM1`, `V0`/`V1`) or caller-saved vector registers first, then fall back to callee-saved!
        if let Some(hint) = range.hint_reg {
            if (caller_vec_pool & (1u32 << hint)) != 0 {
                *occupied_vec_mask |= 1u32 << hint;
                return ArgLoc::float_vec(hint);
            }
        }
        if let Some(vreg) = pick_free_bit(caller_vec_pool) {
            *occupied_vec_mask |= 1u32 << vreg;
            return ArgLoc::float_vec(vreg);
        }
        if let Some(vreg) = pick_free_bit(callee_vec_pool) {
            *occupied_vec_mask |= 1u32 << vreg;
            *dirty_callee_saved_vec_mask |= 1u32 << vreg;
            return ArgLoc::float_vec(vreg);
        }
        return alloc_spill_slot(ty, target.ptr_bytes(), spill_offset);
    }

    // 1b. 128-bit integer (`Type::I128`) allocated as a 64-bit GPR pair (`ArgLoc::RegPair`) or 16-byte spill slot:
    if ty == Type::I128 {
        let pool = if range.spans_call {
            abi.callee_saved_gpr_mask & !*occupied_gpr_mask
        } else {
            (abi.caller_saved_gpr_mask | abi.callee_saved_gpr_mask) & !*occupied_gpr_mask
        };
        // Prefer caller-saved regs first when `!range.spans_call`:
        let pick_one = |occ: u32| -> Option<u8> {
            if !range.spans_call {
                pick_free_bit(abi.caller_saved_gpr_mask & !occ)
                    .or_else(|| pick_free_bit(abi.callee_saved_gpr_mask & !occ))
            } else {
                pick_free_bit(abi.callee_saved_gpr_mask & !occ)
            }
        };
        let _ = pool;
        if let Some(lo) = pick_one(*occupied_gpr_mask) {
            if let Some(hi) = pick_one(*occupied_gpr_mask | (1u32 << lo)) {
                *occupied_gpr_mask |= (1u32 << lo) | (1u32 << hi);
                if (abi.callee_saved_gpr_mask & (1u32 << lo)) != 0 {
                    *dirty_callee_saved_mask |= 1u32 << lo;
                }
                if (abi.callee_saved_gpr_mask & (1u32 << hi)) != 0 {
                    *dirty_callee_saved_mask |= 1u32 << hi;
                }
                return ArgLoc::gpr_pair(lo, hi);
            }
        }
        return alloc_spill_slot(ty, target.ptr_bytes(), spill_offset);
    }

    // 2. M68k Address Register bank (`A0..A5`) for pointer values (`Type::Ptr`):
    if target.arch == Arch::M68k && ty == Type::Ptr {
        let free_addr = !*occupied_addr_mask & 0b0011_1111; // A0..A5 (A6=FP, A7=SP reserved)
        if let Some(areg) = pick_free_bit(free_addr) {
            *occupied_addr_mask |= 1u32 << areg;
            if areg >= 2 {
                // A2..A5 are callee-saved on M68k (bits 10..=13 in unified mask):
                *dirty_callee_saved_mask |= 1u32 << (areg + 8);
            }
            return ArgLoc::addr_reg(areg);
        }
        return alloc_spill_slot(ty, target.ptr_bytes(), spill_offset);
    }

    // 3. General-Purpose Integer / Pointer Register bank (`RegBank::Gpr`):
    //    3a. If this value does not cross a call and has a return-register hint (`RAX`/`X0`), prefer it!
    if !range.spans_call {
        if let Some(hint) = range.hint_reg {
            let allocatable_gprs = abi.caller_saved_gpr_mask | abi.callee_saved_gpr_mask;
            if (allocatable_gprs & (1u32 << hint)) != 0 && (*occupied_gpr_mask & (1u32 << hint)) == 0 {
                *occupied_gpr_mask |= 1u32 << hint;
                if (abi.callee_saved_gpr_mask & (1u32 << hint)) != 0 {
                    *dirty_callee_saved_mask |= 1u32 << hint;
                }
                return ArgLoc::gpr(hint);
            }
        }
    }

    //    3b. Two-address destructive operand tie (`tied_src0_reg`):
    if !range.spans_call && !is_false_dep_op {
        if let Some(src0_reg) = tied_src0_reg {
            if (*occupied_gpr_mask & (1u32 << src0_reg)) == 0 {
                *occupied_gpr_mask |= 1u32 << src0_reg;
                if (abi.callee_saved_gpr_mask & (1u32 << src0_reg)) != 0 {
                    *dirty_callee_saved_mask |= 1u32 << src0_reg;
                }
                return ArgLoc::gpr(src0_reg);
            }
        }
    }

    //    3c. 4-Register False-Dependency Rotation Ring (`RAX, RCX, RDX, R8..R11` on x86-64):
    if is_false_dep_op && !range.spans_call {
        let free_caller = abi.caller_saved_gpr_mask & !*occupied_gpr_mask;
        if let Some(rot_reg) = pick_nth_free_bit(free_caller, *false_dep_ring_cursor) {
            *false_dep_ring_cursor = (*false_dep_ring_cursor + 1) & 3;
            *occupied_gpr_mask |= 1u32 << rot_reg;
            return ArgLoc::gpr(rot_reg);
        }
    }

    //    3d. Standard caller-saved vs callee-saved selection based on `range.spans_call`:
    let primary_pool = if range.spans_call {
        abi.callee_saved_gpr_mask & !*occupied_gpr_mask
    } else {
        abi.caller_saved_gpr_mask & !*occupied_gpr_mask
    };

    if let Some(reg) = pick_free_bit(primary_pool) {
        *occupied_gpr_mask |= 1u32 << reg;
        if (abi.callee_saved_gpr_mask & (1u32 << reg)) != 0 {
            *dirty_callee_saved_mask |= 1u32 << reg;
        }
        return ArgLoc::gpr(reg);
    }

    //    3e. Fallback to the secondary pool (callee-saved if caller-saved is full):
    let fallback_pool = abi.callee_saved_gpr_mask & !*occupied_gpr_mask;
    if let Some(reg) = pick_free_bit(fallback_pool) {
        *occupied_gpr_mask |= 1u32 << reg;
        *dirty_callee_saved_mask |= 1u32 << reg;
        return ArgLoc::gpr(reg);
    }

    //    3f. All physical registers are occupied -> allocate a stack spill slot!
    alloc_spill_slot(ty, target.ptr_bytes(), spill_offset)
}

pub(super) fn alloc_spill_slot(ty: Type, ptr_bytes: u8, spill_offset: &mut u32) -> ArgLoc {
    let size = match ty {
        Type::I1 | Type::I8 => 1u32,
        Type::I16 => 2,
        Type::I32 | Type::F32 => 4,
        Type::I128 | Type::V128 => 16,
        Type::Ptr => ptr_bytes as u32,
        _ => 8,
    };
    let align = size.min(16);
    *spill_offset = (*spill_offset + align - 1) & !(align - 1);
    let loc = ArgLoc::Stack {
        offset: *spill_offset as i32,
        size: size as u8,
        align: align as u8,
    };
    *spill_offset += size;
    loc
}

#[inline]
pub(super) fn pick_free_bit(mask: u32) -> Option<u8> {
    if mask == 0 {
        None
    } else {
        Some(mask.trailing_zeros() as u8)
    }
}

/// Picks the `nth` (modulo popcount) set bit in `mask` for 4-register ring rotation.
#[inline]
pub(super) fn pick_nth_free_bit(mask: u32, nth: u8) -> Option<u8> {
    let count = mask.count_ones();
    if count == 0 {
        return None;
    }
    let target_idx = (nth as u32) % count;
    let mut m = mask;
    let mut i = 0;
    while i < target_idx {
        m &= m - 1;
        i += 1;
    }
    Some(m.trailing_zeros() as u8)
}

#[inline]
pub(super) fn mark_occupied(
    bank: RegBank,
    hw_reg: u8,
    gpr_mask: &mut u32,
    addr_mask: &mut u32,
    vec_mask: &mut u32,
) {
    match bank {
        RegBank::Gpr      => *gpr_mask |= 1u32 << hw_reg,
        RegBank::Addr     => *addr_mask |= 1u32 << hw_reg,
        RegBank::FloatVec => *vec_mask |= 1u32 << hw_reg,
    }
}

#[inline]
pub(super) fn unmark_occupied(
    bank: RegBank,
    hw_reg: u8,
    gpr_mask: &mut u32,
    addr_mask: &mut u32,
    vec_mask: &mut u32,
) {
    match bank {
        RegBank::Gpr      => *gpr_mask &= !(1u32 << hw_reg),
        RegBank::Addr     => *addr_mask &= !(1u32 << hw_reg),
        RegBank::FloatVec => *vec_mask &= !(1u32 << hw_reg),
    }
}

pub(super) fn register_active(
    loc: ArgLoc,
    end_point: u32,
    val_idx: u32,
    evictable: bool,
    active: &mut Vec<ActiveReg>,
) {
    match loc {
        ArgLoc::Reg { bank, hw_reg } => {
            active.push(ActiveReg { bank, hw_reg, end_point, val_idx, evictable });
        }
        ArgLoc::RegPair { bank, lo_reg, hi_reg } => {
            active.push(ActiveReg { bank, hw_reg: lo_reg, end_point, val_idx, evictable: false });
            active.push(ActiveReg { bank, hw_reg: hi_reg, end_point, val_idx, evictable: false });
        }
        ArgLoc::Stack { .. } => {}
    }
}

pub(super) fn release_loc(
    loc: ArgLoc,
    gpr_mask: &mut u32,
    addr_mask: &mut u32,
    vec_mask: &mut u32,
) {
    match loc {
        ArgLoc::Reg { bank, hw_reg } => unmark_occupied(bank, hw_reg, gpr_mask, addr_mask, vec_mask),
        ArgLoc::RegPair { bank, lo_reg, hi_reg } => {
            unmark_occupied(bank, lo_reg, gpr_mask, addr_mask, vec_mask);
            unmark_occupied(bank, hi_reg, gpr_mask, addr_mask, vec_mask);
        }
        ArgLoc::Stack { .. } => {}
    }
}

pub(super) fn expire_old_intervals(
    current_point: u32,
    active: &mut Vec<ActiveReg>,
    gpr_mask: &mut u32,
    addr_mask: &mut u32,
    vec_mask: &mut u32,
) {
    let mut i = 0;
    while i < active.len() {
        if active[i].end_point <= current_point {
            let expired = active.swap_remove(i);
            unmark_occupied(expired.bank, expired.hw_reg, gpr_mask, addr_mask, vec_mask);
        } else {
            i += 1;
        }
    }
}

pub(super) fn parse_asm_phys_reg_hw(arch: Arch, raw: &str) -> Option<(RegBank, u8)> {
    let s = raw.trim().trim_start_matches('%');
    match arch {
        Arch::X86_64 | Arch::X86_32 => match s {
            "rax" | "eax" | "ax" | "al" => Some((RegBank::Gpr, 0)),
            "rcx" | "ecx" | "cx" | "cl" => Some((RegBank::Gpr, 1)),
            "rdx" | "edx" | "dx" | "dl" => Some((RegBank::Gpr, 2)),
            "rbx" | "ebx" | "bx" | "bl" => Some((RegBank::Gpr, 3)),
            "rsp" | "esp" | "sp" | "spl" => Some((RegBank::Gpr, 4)),
            "rbp" | "ebp" | "bp" | "bpl" => Some((RegBank::Gpr, 5)),
            "rsi" | "esi" | "si" | "sil" => Some((RegBank::Gpr, 6)),
            "rdi" | "edi" | "di" | "dil" => Some((RegBank::Gpr, 7)),
            "r8" | "r8d" | "r8w" | "r8b" => Some((RegBank::Gpr, 8)),
            "r9" | "r9d" | "r9w" | "r9b" => Some((RegBank::Gpr, 9)),
            "r10" | "r10d" | "r10w" | "r10b" => Some((RegBank::Gpr, 10)),
            "r11" | "r11d" | "r11w" | "r11b" => Some((RegBank::Gpr, 11)),
            "r12" | "r12d" | "r12w" | "r12b" => Some((RegBank::Gpr, 12)),
            "r13" | "r13d" | "r13w" | "r13b" => Some((RegBank::Gpr, 13)),
            "r14" | "r14d" | "r14w" | "r14b" => Some((RegBank::Gpr, 14)),
            "r15" | "r15d" | "r15w" | "r15b" => Some((RegBank::Gpr, 15)),
            _ => {
                let rest = s.strip_prefix("xmm").or_else(|| s.strip_prefix("ymm"))?;
                let n: u8 = rest.parse().ok()?;
                (n < 16).then_some((RegBank::FloatVec, n))
            }
        },
        Arch::AArch64 => {
            if s == "fp" {
                return Some((RegBank::Gpr, 29));
            }
            if s == "lr" {
                return Some((RegBank::Gpr, 30));
            }
            if let Some(rest) = s.strip_prefix('x').or_else(|| s.strip_prefix('w')) {
                let n: u8 = rest.parse().ok()?;
                return (n < 31).then_some((RegBank::Gpr, n));
            }
            if let Some(rest) = s
                .strip_prefix('v')
                .or_else(|| s.strip_prefix('d'))
                .or_else(|| s.strip_prefix('s'))
                .or_else(|| s.strip_prefix('q'))
            {
                let n: u8 = rest.parse().ok()?;
                return (n < 32).then_some((RegBank::FloatVec, n));
            }
            None
        }
        _ => None,
    }
}
