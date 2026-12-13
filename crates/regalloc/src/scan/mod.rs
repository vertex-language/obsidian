//! Hardware-aware linear-scan register allocator (`RegAllocResult`, `allocate_registers`).

use alloc::vec;
use alloc::vec::Vec;
use obsidian_abi::{AbiSig, ArgLoc, FrameLayout, RegBank};
use obsidian_ir::{Arch, Function, Opcode, Os, Target, Type, Value};
use crate::liveness::LivenessInfo;

mod alloc_loc;

use self::alloc_loc::*;
/// Complete physical register assignment and stack frame layout for an [`ir::Function`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RegAllocResult {
    /// Computed calling convention signature for the function.
    pub abi: AbiSig,
    /// Physical location (`ArgLoc::Reg`, `ArgLoc::RegPair`, or `ArgLoc::Stack` spill slot)
    /// assigned to each `Value(i)` (`locations[val.index()]`).
    pub locations: Vec<ArgLoc>,
    /// Live intervals and call-site points for the function.
    pub liveness: LivenessInfo,
    /// Bitmask of callee-saved GPRs allocated by this function (must be saved/restored in prologue/epilogue).
    pub dirty_callee_saved_mask: u32,
    /// Bitmask of callee-saved FP/SIMD registers allocated by this function (`XMM6..XMM15` on Win64,
    /// `D8..D15` on AArch64) that must be saved/restored in prologue/epilogue.
    pub dirty_callee_saved_vec_mask: u32,
    /// Byte offset inside the function's local/spill region where dirty callee-saved FP/SIMD registers
    /// are stored (`0` if `dirty_callee_saved_vec_mask == 0`).
    pub vec_save_local_offset: u32,
    /// Local offset of the 176-byte register save area of a variadic x86-64 System V function:
    /// RDI, RSI, RDX, RCX, R8, R9 at 0..48, then XMM0..XMM7 at 48..176. `va.start` points
    /// the `va_list` at it. `None` for every other function.
    pub va_save_local_offset: Option<u32>,
    /// `true` if the function has a dynamic stack allocation (`stack.alloc_dyn`), which moves
    /// the stack pointer at run time, so frame slots can't be addressed from it.
    pub has_dyn_alloc: bool,
    /// Total stack frame bytes used by static `stack.slot`s plus register spill slots (and FP/SIMD save slots).
    pub local_and_spill_bytes: u32,
    /// `true` if the function makes zero calls (`Opcode::Call` / `CallIndirect`).
    pub is_leaf: bool,
    /// Final aligned prologue/epilogue stack frame layout (including leaf Red-Zone optimization).
    pub frame: FrameLayout,
}

impl RegAllocResult {
    /// Returns the physical [`ArgLoc`] assigned to `val`.
    #[inline]
    pub fn loc(&self, val: Value) -> ArgLoc {
        self.locations[val.index()]
    }

    /// Returns the signed byte offset from `SP`/`RSP` (after the function prologue)
    /// for a relative byte offset inside the function's local/spill region.
    #[inline]
    pub const fn sp_offset_for_local(&self, local_offset: u32) -> i32 {
        if self.frame.uses_red_zone {
            let rz_size = ((self.local_and_spill_bytes + 15) & !15) as i32;
            (local_offset as i32) - rz_size
        } else {
            (self.frame.locals_offset + local_offset) as i32
        }
    }

    /// If `val` is an `Opcode::StackSlot`, returns its signed byte offset from `SP`/`RSP` after the prologue.
    #[inline]
    pub fn stack_slot_sp_offset(&self, val: Value) -> Option<i32> {
        let off = *self.liveness.slot_offsets.get(val.index())?;
        if off == u32::MAX {
            None
        } else {
            Some(self.sp_offset_for_local(off))
        }
    }

    /// If `val` was spilled to a stack slot or passed as an incoming stack parameter (`ArgLoc::Stack` with `size > 0`),
    /// returns its signed byte offset from `SP`/`RSP` after the function prologue.
    #[inline]
    pub fn spill_sp_offset(&self, val: Value) -> Option<i32> {
        match self.loc(val) {
            ArgLoc::Stack { offset, size, .. } if size > 0 => {
                // Check if `val` is an incoming function entry parameter (`Value(0..abi.params.len())`)
                // that was passed on the caller's stack frame:
                if val.index() < self.abi.params.len() && self.abi.params[val.index()].is_stack() {
                    return Some(self.incoming_arg_sp_offset(offset));
                }
                Some(self.sp_offset_for_local(offset as u32))
            }
            _ => None,
        }
    }

    /// If `val` is an incoming `byval(size, align)` aggregate parameter (`ArgLoc::Stack` with `size == 0`),
    /// returns the signed byte offset from `SP`/`RSP` (after the function prologue) to the on-stack struct.
    #[inline]
    pub fn byval_sp_offset(&self, val: Value) -> Option<i32> {
        if val.index() < self.abi.params.len() {
            if let ArgLoc::Stack {
                offset, size: 0, ..
            } = self.abi.params[val.index()]
            {
                return Some(self.incoming_arg_sp_offset(offset));
            }
        }
        None
    }

    /// Computes the signed byte offset from `SP`/`RSP` (after the prologue) to a caller-passed stack parameter
    /// located at `[SP_entry + caller_offset]` (or `[RSP_entry + 8 + caller_offset]` on x86-64).
    #[inline]
    pub const fn incoming_arg_sp_offset(&self, caller_offset: i32) -> i32 {
        // Distinguish x86-64 (where `CALL` pushes an 8-byte return address and each saved GPR is 8 bytes)
        // from AArch64 (where `FP/LR` and each saved GPR are pushed in 16-byte `STP` pairs) via `reserved_gpr_mask`:
        let is_aarch64 = (self.abi.reserved_gpr_mask & (1u32 << 29)) != 0;
        if is_aarch64 {
            let fp_lr_bytes = if !self.is_leaf || self.dirty_callee_saved_mask != 0 {
                16
            } else {
                0
            };
            let saved_pair_bytes = (((self.frame.callee_saved_count as i32) + 1) / 2) * 16;
            (self.frame.sp_sub_bytes as i32) + fp_lr_bytes + saved_pair_bytes + caller_offset
        } else {
            let saved_bytes = (self.frame.callee_saved_count as i32) * 8;
            (self.frame.sp_sub_bytes as i32) + saved_bytes + 8 + caller_offset
        }
    }
}

/// Active register occupancy state during the linear scan.
#[derive(Copy, Clone, Debug)]
pub(super) struct ActiveReg {
    pub(super) bank: RegBank,
    pub(super) hw_reg: u8,
    pub(super) end_point: u32,
    pub(super) val_idx: u32,
    pub(super) evictable: bool,
}

/// Runs hardware-aware linear-scan register allocation on `func` for `target`.
pub fn allocate_registers(target: Target, func: &Function) -> RegAllocResult {
    allocate_registers_with_tls(target, func, &[])
}

/// Runs hardware-aware linear-scan register allocation on `func` for `target`,
/// treating `Opcode::PtrSym` references to symbols marked `true` in `sym_is_tls`
/// as call sites on Darwin targets (where TLS access invokes `_tlv_get_addr`).
pub fn allocate_registers_with_tls(
    target: Target,
    func: &Function,
    sym_is_tls: &[bool],
) -> RegAllocResult {
    allocate_registers_with_folds(target, func, sym_is_tls, &[])
}

/// [`allocate_registers_with_tls`], for a backend that folds the `PtrAdd`s
/// marked `true` in `folded` into the loads and stores that use them (see
/// [`LivenessInfo::compute_with_folds`]).
pub fn allocate_registers_with_folds(
    target: Target,
    func: &Function,
    sym_is_tls: &[bool],
    folded: &[bool],
) -> RegAllocResult {
    let abi = AbiSig::for_function(target, func);

    // Extract return-register hints from `abi.returns`:
    let mut ret_hints = Vec::with_capacity(abi.returns.len());
    for loc in &abi.returns {
        match *loc {
            ArgLoc::Reg { hw_reg, .. } => ret_hints.push(Some(hw_reg)),
            _ => ret_hints.push(None),
        }
    }

    let tls_is_call = matches!(target.os, Os::MacOs | Os::Ios)
        || target.tls_model == obsidian_ir::TlsModel::Emulated;
    let liveness = LivenessInfo::compute_with_folds(func, &ret_hints, tls_is_call, sym_is_tls, folded);
    let num_insts = func.insts.len();
    let mut locations = vec![
        ArgLoc::Stack {
            offset: 0,
            size: 0,
            align: 1,
        };
        num_insts
    ];

    let mut active: Vec<ActiveReg> = Vec::with_capacity(16);

    // Precompute block-parameter coalescing targets (`arg_val -> block_param_val`)
    // so loop-backedge updates coalesce directly into the header's BlockParam register!
    let mut bp_coalesce_target: Vec<Option<usize>> = vec![None; num_insts];
    for block in &func.blocks {
        if let Some(&term_val) = block.insts.last() {
            let term = func.insts[term_val.index()];
            match term.op {
                Opcode::Br => {
                    let dst_params = &func.blocks[term.args[0] as usize].params;
                    let args = &func.value_lists[term.args[1] as usize];
                    for (&p, &a) in dst_params.iter().zip(args.iter()) {
                        if a.index() < num_insts && bp_coalesce_target[a.index()].is_none() {
                            bp_coalesce_target[a.index()] = Some(p.index());
                        }
                    }
                }
                Opcode::BrIf => {
                    let t = &func.br_if_targets[term.args[1] as usize];
                    for (&p, &a) in func.blocks[t.then_bb.index()].params.iter().zip(t.then_args.iter()) {
                        if a.index() < num_insts && bp_coalesce_target[a.index()].is_none() {
                            bp_coalesce_target[a.index()] = Some(p.index());
                        }
                    }
                    for (&p, &a) in func.blocks[t.else_bb.index()].params.iter().zip(t.else_args.iter()) {
                        if a.index() < num_insts && bp_coalesce_target[a.index()].is_none() {
                            bp_coalesce_target[a.index()] = Some(p.index());
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let scratch_gpr_mask = match target.arch {
        Arch::X86_64  => (1u32 << 10) | (1u32 << 11), // Reserve R10 & R11 for spill/remat scratch
        Arch::AArch64 => (1u32 << 16) | (1u32 << 17), // Reserve X16 (IP0) & X17 (IP1) for scratch
        Arch::SystemZ => (1u32 << 0) | (1u32 << 1),   // Reserve R0 (illegal base/index) & R1 for scratch
        Arch::M68k    => 1u32 << 7,                   // Reserve D7 for spill/remat scratch
        _             => 0,
    };
    let has_dyn_alloc = func.insts.iter().any(|n| n.op == Opcode::StackAllocDyn);
    let mut occupied_gpr_mask = abi.reserved_gpr_mask | scratch_gpr_mask;
    let mut occupied_addr_mask = if target.arch == Arch::M68k {
        1u32 << 5 // Reserve A5 as scratch address register on M68k
    } else {
        0u32
    };
    let mut occupied_vec_mask = 0u32;
    let mut dirty_callee_saved_mask = 0u32;
    let mut dirty_callee_saved_vec_mask = 0u32;
    if has_dyn_alloc && target.arch == Arch::X86_64 {
        // Reserve RBP (hw_id 5) as the frame-pointer anchor for dynamic `stack.alloc_dyn`:
        occupied_gpr_mask |= 1u32 << 5;
        dirty_callee_saved_mask |= 1u32 << 5;
    }
    // Any callee-saved register explicitly named as a clobber or output in `Opcode::InlineAsm`
    // must be saved/restored by the function prologue/epilogue (unless `no_prologue` is set):
    if !func.attrs.no_prologue && !func.inline_asms.is_empty() {
        for asm in &func.inline_asms {
            for name in &asm.clobbers {
                if let Some((bank, hw)) = parse_asm_phys_reg_hw(target.arch, name) {
                    match bank {
                        RegBank::Gpr if (abi.callee_saved_gpr_mask & (1u32 << hw)) != 0 => {
                            dirty_callee_saved_mask |= 1u32 << hw;
                        }
                        RegBank::FloatVec if (abi.callee_saved_vec_mask & (1u32 << hw)) != 0 => {
                            dirty_callee_saved_vec_mask |= 1u32 << hw;
                        }
                        _ => {}
                    }
                }
            }
            for op in &asm.operands {
                if let obsidian_ir::AsmOperand::Out {
                    reg: obsidian_ir::AsmRegSpec::Explicit(name),
                    ..
                }
                | obsidian_ir::AsmOperand::InOut {
                    reg: obsidian_ir::AsmRegSpec::Explicit(name),
                    ..
                } = op
                {
                    if let Some((bank, hw)) = parse_asm_phys_reg_hw(target.arch, name) {
                        match bank {
                            RegBank::Gpr if (abi.callee_saved_gpr_mask & (1u32 << hw)) != 0 => {
                                dirty_callee_saved_mask |= 1u32 << hw;
                            }
                            RegBank::FloatVec if (abi.callee_saved_vec_mask & (1u32 << hw)) != 0 => {
                                dirty_callee_saved_vec_mask |= 1u32 << hw;
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }
    let mut spill_offset = liveness.static_slot_bytes;
    let mut false_dep_ring_cursor = 0u8;

    let is_two_addr_arch = matches!(target.arch, Arch::X86_64 | Arch::X86_32 | Arch::M68k);
    let ptr_bytes = target.ptr_bytes();

    // 1. Pre-color entry block parameters (`Block(0)`):
    let entry_params = &func.blocks[0].params;
    for (i, &param_val) in entry_params.iter().enumerate() {
        let range = liveness.ranges[param_val.index()];
        let abi_loc = abi.params[i];

        // Win64 `CallConv::C` passes `Type::I128` parameters indirectly via a pointer in a single GPR
        // (`RCX`/`RDX`/`R8`/`R9`) or on the stack. Allocate a 128-bit `RegPair` (disjoint from incoming
        // parameter GPRs) or 16-byte spill slot so the prologue can dereference the pointer into `param_val`:
        if func.insts[param_val.index()].ty == Type::I128
            && matches!(abi_loc, ArgLoc::Reg { bank: RegBank::Gpr, .. })
        {
            let win64_arg_gprs: u32 = (1u32 << 1) | (1u32 << 2) | (1u32 << 8) | (1u32 << 9);
            let saved_arg_bits = occupied_gpr_mask & win64_arg_gprs;
            occupied_gpr_mask |= win64_arg_gprs;
            let loc = alloc_value_loc(
                target,
                &abi,
                Type::I128,
                range,
                None,
                false,
                &mut false_dep_ring_cursor,
                &mut occupied_gpr_mask,
                &mut occupied_addr_mask,
                &mut occupied_vec_mask,
                &mut dirty_callee_saved_mask,
                &mut dirty_callee_saved_vec_mask,
                &mut spill_offset,
            );
            occupied_gpr_mask = (occupied_gpr_mask & !win64_arg_gprs) | saved_arg_bits;
            locations[param_val.index()] = loc;
            if range.last_use_point > 0 {
                register_active(loc, range.last_use_point, param_val.0, false, &mut active);
            } else {
                release_loc(
                    loc,
                    &mut occupied_gpr_mask,
                    &mut occupied_addr_mask,
                    &mut occupied_vec_mask,
                );
            }
            continue;
        }

        // If an entry parameter lives in a caller-saved register AND its live range crosses a `Call`,
        // promote it to a callee-saved register (GPR or FP/SIMD when full width is preserved) or spill slot:
        if range.spans_call && abi_loc.is_reg() {
            if matches!(abi_loc, ArgLoc::Reg { bank: RegBank::FloatVec, .. }) {
                let ty = func.insts[param_val.index()].ty;
                // On AArch64 only low 64 bits (D8..D15) are callee-saved, so V128 must still spill across calls.
                // On Win64 full 128-bit XMM6..XMM15 are non-volatile.
                let vec_callee_safe = ty != Type::V128 || target.arch != Arch::AArch64;
                if vec_callee_safe {
                    if let Some(callee_vreg) =
                        pick_free_bit(abi.callee_saved_vec_mask & !occupied_vec_mask)
                    {
                        let loc = ArgLoc::float_vec(callee_vreg);
                        locations[param_val.index()] = loc;
                        occupied_vec_mask |= 1u32 << callee_vreg;
                        dirty_callee_saved_vec_mask |= 1u32 << callee_vreg;
                        active.push(ActiveReg {
                            bank: RegBank::FloatVec,
                            hw_reg: callee_vreg,
                            end_point: range.last_use_point,
                            val_idx: param_val.0,
                            evictable: false,
                        });
                        continue;
                    }
                }
                locations[param_val.index()] = alloc_spill_slot(ty, ptr_bytes, &mut spill_offset);
                continue;
            }
            if matches!(abi_loc, ArgLoc::RegPair { bank: RegBank::Gpr, .. }) {
                let free_callee = abi.callee_saved_gpr_mask & !occupied_gpr_mask;
                if let Some(lo) = pick_free_bit(free_callee) {
                    if let Some(hi) = pick_free_bit(free_callee & !(1u32 << lo)) {
                        let loc = ArgLoc::gpr_pair(lo, hi);
                        locations[param_val.index()] = loc;
                        occupied_gpr_mask |= (1u32 << lo) | (1u32 << hi);
                        dirty_callee_saved_mask |= (1u32 << lo) | (1u32 << hi);
                        active.push(ActiveReg { bank: RegBank::Gpr, hw_reg: lo, end_point: range.last_use_point, val_idx: param_val.0, evictable: false });
                        active.push(ActiveReg { bank: RegBank::Gpr, hw_reg: hi, end_point: range.last_use_point, val_idx: param_val.0, evictable: false });
                        continue;
                    }
                }
                let ty = func.insts[param_val.index()].ty;
                locations[param_val.index()] = alloc_spill_slot(ty, ptr_bytes, &mut spill_offset);
                continue;
            }
            if let Some(callee_reg) = pick_free_bit(abi.callee_saved_gpr_mask & !occupied_gpr_mask) {
                let loc = ArgLoc::gpr(callee_reg);
                locations[param_val.index()] = loc;
                occupied_gpr_mask |= 1u32 << callee_reg;
                dirty_callee_saved_mask |= 1u32 << callee_reg;
                active.push(ActiveReg {
                    bank: RegBank::Gpr,
                    hw_reg: callee_reg,
                    end_point: range.last_use_point,
                    val_idx: param_val.0,
                    evictable: false,
                });
                continue;
            }
            let ty = func.insts[param_val.index()].ty;
            locations[param_val.index()] = alloc_spill_slot(ty, ptr_bytes, &mut spill_offset);
            continue;
        }

        locations[param_val.index()] = abi_loc;
        match abi_loc {
            ArgLoc::Reg { bank, hw_reg } => {
                mark_occupied(
                    bank,
                    hw_reg,
                    &mut occupied_gpr_mask,
                    &mut occupied_addr_mask,
                    &mut occupied_vec_mask,
                );
                if range.last_use_point > 0 {
                    active.push(ActiveReg {
                        bank,
                        hw_reg,
                        end_point: range.last_use_point,
                        val_idx: param_val.0,
                        evictable: false,
                    });
                } else {
                    unmark_occupied(
                        bank,
                        hw_reg,
                        &mut occupied_gpr_mask,
                        &mut occupied_addr_mask,
                        &mut occupied_vec_mask,
                    );
                }
            }
            ArgLoc::RegPair { bank, lo_reg, hi_reg } => {
                mark_occupied(bank, lo_reg, &mut occupied_gpr_mask, &mut occupied_addr_mask, &mut occupied_vec_mask);
                mark_occupied(bank, hi_reg, &mut occupied_gpr_mask, &mut occupied_addr_mask, &mut occupied_vec_mask);
                if range.last_use_point > 0 {
                    active.push(ActiveReg { bank, hw_reg: lo_reg, end_point: range.last_use_point, val_idx: param_val.0, evictable: false });
                    active.push(ActiveReg { bank, hw_reg: hi_reg, end_point: range.last_use_point, val_idx: param_val.0, evictable: false });
                } else {
                    unmark_occupied(bank, lo_reg, &mut occupied_gpr_mask, &mut occupied_addr_mask, &mut occupied_vec_mask);
                    unmark_occupied(bank, hi_reg, &mut occupied_gpr_mask, &mut occupied_addr_mask, &mut occupied_vec_mask);
                }
            }
            ArgLoc::Stack { .. } => {}
        }
    }

    // 2. Walk blocks and instructions linearly in program-point order:
    for (b_idx, block) in func.blocks.iter().enumerate() {
        // Allocate registers for non-entry block parameters (`loop(%i, %sum):`):
        if b_idx > 0 && !block.params.is_empty() {
            let bp_point = liveness.ranges[block.params[0].index()].def_point;
            expire_old_intervals(
                bp_point,
                &mut active,
                &mut occupied_gpr_mask,
                &mut occupied_addr_mask,
                &mut occupied_vec_mask,
            );
            for &p_val in &block.params {
                let ty = func.insts[p_val.index()].ty;
                let range = liveness.ranges[p_val.index()];
                let loc = alloc_value_loc(
                    target,
                    &abi,
                    ty,
                    range,
                    None,
                    false,
                    &mut false_dep_ring_cursor,
                    &mut occupied_gpr_mask,
                    &mut occupied_addr_mask,
                    &mut occupied_vec_mask,
                    &mut dirty_callee_saved_mask,
                    &mut dirty_callee_saved_vec_mask,
                    &mut spill_offset,
                );
                locations[p_val.index()] = loc;
                register_active(loc, range.last_use_point, p_val.0, false, &mut active);
            }
        }

        for &inst_val in &block.insts {
            let idx = inst_val.index();
            let node = func.insts[idx];
            if node.op == Opcode::Tombstone || node.op == Opcode::ResultProj || node.ty == Type::Void {
                continue;
            }

            let point = liveness.inst_points[idx];

            // Expire any active registers whose `last_use_point <= point` BEFORE allocating `dst`,
            // so dead input registers (including two-address `src0`!) become available right at `point`!
            expire_old_intervals(
                point,
                &mut active,
                &mut occupied_gpr_mask,
                &mut occupied_addr_mask,
                &mut occupied_vec_mask,
            );

            let range = liveness.ranges[idx];

            // `StackSlot` produces a constant frame-relative pointer (`SP + slot_off`):
            // - If it only feeds `Load`/`Store` (`last_use_point <= point`) or spans a `Call`,
            //   never occupy a GPR or spill slot for it—codegen folds `[SP + sp_off]` or rematerializes it!
            if node.op == Opcode::StackSlot {
                let slot_off = liveness.slot_offsets[idx];
                if range.last_use_point <= point || range.spans_call {
                    locations[idx] = ArgLoc::Stack {
                        offset: slot_off as i32,
                        size: 0,
                        align: 1,
                    };
                    continue;
                }
                let free_caller = abi.caller_saved_gpr_mask & !occupied_gpr_mask;
                let chosen = range
                    .hint_reg
                    .filter(|&h| (occupied_gpr_mask & (1u32 << h)) == 0)
                    .or_else(|| pick_free_bit(free_caller));
                if let Some(reg) = chosen {
                    occupied_gpr_mask |= 1u32 << reg;
                    if (abi.callee_saved_gpr_mask & (1u32 << reg)) != 0 {
                        dirty_callee_saved_mask |= 1u32 << reg;
                    }
                    let loc = ArgLoc::gpr(reg);
                    locations[idx] = loc;
                    register_active(loc, range.last_use_point, inst_val.0, false, &mut active);
                } else {
                    locations[idx] = ArgLoc::Stack {
                        offset: slot_off as i32,
                        size: 0,
                        align: 1,
                    };
                }
                continue;
            }

            // Check if this instruction is a two-address destructive operation where `src0` just died at `point`:
            let mut tied_src0_reg: Option<u8> = None;
            if is_two_addr_arch
                && matches!(
                    node.op,
                    Opcode::Add
                        | Opcode::Sub
                        | Opcode::Mul
                        | Opcode::And
                        | Opcode::Or
                        | Opcode::Xor
                        | Opcode::Shl
                        | Opcode::ShrU
                        | Opcode::ShrS
                )
            {
                let src0 = Value(node.args[0]);
                if liveness.ranges[src0.index()].last_use_point == point {
                    if let ArgLoc::Reg { bank: RegBank::Gpr, hw_reg } = locations[src0.index()] {
                        if (occupied_gpr_mask & (1u32 << hw_reg)) == 0 {
                            tied_src0_reg = Some(hw_reg);
                        }
                    }
                }
            }

            // Check if this instruction is an x86 false-dependency unary bit-count (`Clz`, `Ctz`, `Popcnt`):
            let is_false_dep_op = target.arch == Arch::X86_64
                && matches!(node.op, Opcode::Clz | Opcode::Ctz | Opcode::Popcnt);

            // Check if this instruction feeds a loop/merge BlockParam that already has an assigned GPR
            // (coalescing avoids backedge copy moves!):
            let mut range = liveness.ranges[idx];
            if range.hint_reg.is_none() {
                if let Some(target_param_idx) = bp_coalesce_target[idx] {
                    if let ArgLoc::Reg { bank: RegBank::Gpr, hw_reg } = locations[target_param_idx] {
                        let compatible = !range.spans_call
                            || (abi.callee_saved_gpr_mask & (1u32 << hw_reg)) != 0;
                        if compatible {
                            range.hint_reg = Some(hw_reg);
                        }
                    }
                }
            }

            let mut loc = alloc_value_loc(
                target,
                &abi,
                node.ty,
                range,
                tied_src0_reg,
                is_false_dep_op,
                &mut false_dep_ring_cursor,
                &mut occupied_gpr_mask,
                &mut occupied_addr_mask,
                &mut occupied_vec_mask,
                &mut dirty_callee_saved_mask,
                &mut dirty_callee_saved_vec_mask,
                &mut spill_offset,
            );

            // Poletto-Sarkar furthest-use spill eviction: if a hot short-lived single-GPR value
            // was forced to spill, evict an active GPR whose `end_point` is strictly further away!
            if !loc.is_reg()
                && !matches!(node.ty, Type::F32 | Type::F64 | Type::V128 | Type::I128)
                && !(target.arch == Arch::M68k && node.ty == Type::Ptr)
                && range.last_use_point > point
            {
                let mut best_victim: Option<(usize, u32)> = None;
                for (ai, entry) in active.iter().enumerate() {
                    if entry.bank == RegBank::Gpr
                        && entry.evictable
                        && entry.end_point > range.last_use_point
                    {
                        let reg_ok = !range.spans_call
                            || (abi.callee_saved_gpr_mask & (1u32 << entry.hw_reg)) != 0;
                        if reg_ok && best_victim.is_none_or(|(_, ep)| entry.end_point > ep) {
                            best_victim = Some((ai, entry.end_point));
                        }
                    }
                }
                if let Some((victim_ai, _)) = best_victim {
                    let victim = active.swap_remove(victim_ai);
                    let victim_ty = func.insts[victim.val_idx as usize].ty;
                    locations[victim.val_idx as usize] =
                        alloc_spill_slot(victim_ty, ptr_bytes, &mut spill_offset);
                    loc = ArgLoc::gpr(victim.hw_reg);
                }
            }

            locations[idx] = loc;
            if range.last_use_point > point {
                let can_evict = matches!(loc, ArgLoc::Reg { bank: RegBank::Gpr, .. })
                    && !matches!(node.op, Opcode::StackSlot | Opcode::Const);
                register_active(loc, range.last_use_point, inst_val.0, can_evict, &mut active);
            } else {
                // Value is dead immediately after definition: free its register right away!
                release_loc(
                    loc,
                    &mut occupied_gpr_mask,
                    &mut occupied_addr_mask,
                    &mut occupied_vec_mask,
                );
            }

            // If this instruction produces secondary results (`ResultProj` at `idx + 1..`), allocate them too:
            if node.has_second_result() {
                let mut proj_idx = idx + 1;
                while proj_idx < num_insts
                    && func.insts[proj_idx].op == Opcode::ResultProj
                    && func.insts[proj_idx].args[0] == inst_val.0
                {
                    let ty_k = func.insts[proj_idx].ty;
                    let range_k = liveness.ranges[proj_idx];
                    let loc_k = alloc_value_loc(
                        target,
                        &abi,
                        ty_k,
                        range_k,
                        None,
                        false,
                        &mut false_dep_ring_cursor,
                        &mut occupied_gpr_mask,
                        &mut occupied_addr_mask,
                        &mut occupied_vec_mask,
                        &mut dirty_callee_saved_mask,
                        &mut dirty_callee_saved_vec_mask,
                        &mut spill_offset,
                    );
                    locations[proj_idx] = loc_k;
                    if range_k.last_use_point > point {
                        register_active(
                            loc_k,
                            range_k.last_use_point,
                            proj_idx as u32,
                            false,
                            &mut active,
                        );
                    } else {
                        release_loc(
                            loc_k,
                            &mut occupied_gpr_mask,
                            &mut occupied_addr_mask,
                            &mut occupied_vec_mask,
                        );
                    }
                    proj_idx += 1;
                }
            }
        }
    }

    let is_leaf = liveness.call_points.is_empty();
    let mut max_outgoing_call_stack_bytes = if is_leaf {
        0
    } else {
        (abi.shadow_space_bytes as u32).max(abi.stack_arg_bytes)
    };
    if !is_leaf {
        let is_darwin_arm64 = target.arch == Arch::AArch64
            && matches!(target.os, obsidian_ir::Os::MacOs | obsidian_ir::Os::Ios);
        for (inst_idx, node) in func.insts.iter().enumerate() {
            if matches!(node.op, Opcode::Call | Opcode::CallIndirect | Opcode::CallUnwind) {
                let inst_val = Value(inst_idx as u32);
                let call_attrs = func.call_param_attrs(inst_val);
                let arg_vals: &[Value] = if node.op == Opcode::CallUnwind {
                    &func.call_unwinds[node.args[1] as usize].args
                } else {
                    &func.value_lists[node.args[1] as usize]
                };
                let arg_types: Vec<Type> = arg_vals
                    .iter()
                    .map(|&v| func.insts[v.index()].ty)
                    .collect();
                let is_variadic = (node.subop & 0x80) != 0;
                let needed = if is_variadic && is_darwin_arm64 {
                    let fixed_count = ((node.subop & 0x7F) as usize).min(arg_types.len());
                    let fixed_attrs = if call_attrs.len() > fixed_count {
                        &call_attrs[..fixed_count]
                    } else {
                        call_attrs
                    };
                    let fixed_abi = AbiSig::compute_with_attrs(
                        target,
                        obsidian_ir::CallConv::C,
                        &arg_types[..fixed_count],
                        fixed_attrs,
                        &[],
                    );
                    let varargs_bytes = ((arg_types.len() - fixed_count) as u32) * 8;
                    ((fixed_abi.stack_arg_bytes + varargs_bytes + 15) & !15)
                        + obsidian_abi::aarch64::byval_copy_bytes(fixed_attrs)
                } else if target.arch == Arch::AArch64 {
                    let call_abi = AbiSig::compute_with_attrs(
                        target,
                        obsidian_ir::CallConv::C,
                        &arg_types,
                        call_attrs,
                        &[],
                    );
                    ((call_abi.stack_arg_bytes + 15) & !15) + obsidian_abi::aarch64::byval_copy_bytes(call_attrs)
                } else {
                    let call_abi = AbiSig::compute_with_attrs(
                        target,
                        obsidian_ir::CallConv::C,
                        &arg_types,
                        call_attrs,
                        &[],
                    );
                    call_abi.stack_arg_bytes
                };
                if needed > max_outgoing_call_stack_bytes {
                    max_outgoing_call_stack_bytes = needed;
                }
            }
        }
    }
    // Reserve aligned stack slots inside the local/spill region for dirty callee-saved FP/SIMD regs:
    let vec_save_local_offset = if dirty_callee_saved_vec_mask != 0 {
        let slot_size = if target.arch == Arch::AArch64 { 8u32 } else { 16u32 };
        spill_offset = (spill_offset + slot_size - 1) & !(slot_size - 1);
        let base = spill_offset;
        spill_offset += dirty_callee_saved_vec_mask.count_ones() * slot_size;
        base
    } else {
        0
    };

    let va_save_local_offset = if func.attrs.variadic
        && target.arch == Arch::X86_64
        && target.os != obsidian_ir::Os::Windows
    {
        spill_offset = (spill_offset + 15) & !15;
        let base = spill_offset;
        spill_offset += 176;
        Some(base)
    } else {
        None
    };

    let has_pushed_ret = matches!(target.arch, Arch::X86_64 | Arch::X86_32 | Arch::M68k);
    let frame = FrameLayout::compute(
        &abi,
        spill_offset,
        max_outgoing_call_stack_bytes,
        is_leaf && spill_offset == 0 && dirty_callee_saved_vec_mask == 0,
        dirty_callee_saved_mask,
        ptr_bytes,
        has_pushed_ret,
    );

    RegAllocResult {
        abi,
        locations,
        liveness,
        dirty_callee_saved_mask,
        dirty_callee_saved_vec_mask,
        vec_save_local_offset,
        va_save_local_offset,
        has_dyn_alloc,
        local_and_spill_bytes: spill_offset,
        is_leaf,
        frame,
    }
}

