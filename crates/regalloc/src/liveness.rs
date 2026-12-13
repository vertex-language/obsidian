//! Linear-time SSA live-interval analysis (`LiveRange`, `LivenessInfo`).

use alloc::vec;
use alloc::vec::Vec;
use obsidian_ir::{Function, Opcode, Type, Value};

/// Half-open live interval `[def_point, last_use_point]` for a single SSA [`Value`].
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct LiveRange {
    /// Linear program point (`0..num_points`) where this value is defined.
    pub def_point: u32,
    /// Linear program point (`>= def_point`) of the last instruction that reads this value.
    pub last_use_point: u32,
    /// `true` if a function call (`Call`, `CallIndirect`, `CallUnwind`) occurs strictly
    /// while this value is live (`def_point < call_point < last_use_point`).
    pub spans_call: bool,
    /// Optional preferred physical register hint (e.g., return register `RAX`/`X0` if this value is returned).
    pub hint_reg: Option<u8>,
}

impl LiveRange {
    /// Returns `true` if this value's lifetime expires at or before `point`.
    #[inline]
    pub const fn expires_at_or_before(self, point: u32) -> bool {
        self.last_use_point <= point
    }
}

/// Complete liveness and call-site table for an [`ir::Function`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LivenessInfo {
    /// Indexed by `Value(i).index()`.
    pub ranges: Vec<LiveRange>,
    /// Linear program point assigned to each `Value(i)`.
    pub inst_points: Vec<u32>,
    /// Program points of all non-tail `Call` / `CallIndirect` instructions.
    pub call_points: Vec<u32>,
    /// Per-instruction relative byte offset inside the local stack-slot region for `Opcode::StackSlot`
    /// (`u32::MAX` for non-`StackSlot` instructions).
    pub slot_offsets: Vec<u32>,
    /// Total bytes requested by static `stack.slot` instructions in the function.
    pub static_slot_bytes: u32,
}

impl LivenessInfo {
    /// Computes live intervals, call-spanning flags, and return-register hints in $O(N)$ time.
    pub fn compute(func: &Function, ret_hint_regs: &[Option<u8>]) -> Self {
        Self::compute_with_tls(func, ret_hint_regs, false, &[])
    }

    /// Computes live intervals, optionally treating `Opcode::PtrSym` targeting a TLS symbol
    /// as a call site (required on Darwin/Mach-O where TLS access invokes `_tlv_get_addr`).
    pub fn compute_with_tls(
        func: &Function,
        ret_hint_regs: &[Option<u8>],
        tls_is_call: bool,
        sym_is_tls: &[bool],
    ) -> Self {
        Self::compute_with_folds(func, ret_hint_regs, tls_is_call, sym_is_tls, &[])
    }

    /// [`compute_with_tls`](Self::compute_with_tls), for a backend that folds
    /// the `PtrAdd`s marked `true` in `folded` into the addressing mode of the
    /// loads and stores that use them: their operands stay live until those
    /// accesses, which read them in the `PtrAdd`'s place.
    pub fn compute_with_folds(
        func: &Function,
        ret_hint_regs: &[Option<u8>],
        tls_is_call: bool,
        sym_is_tls: &[bool],
        folded: &[bool],
    ) -> Self {
        let num_insts = func.insts.len();
        let mut ranges = vec![
            LiveRange {
                def_point: 0,
                last_use_point: 0,
                spans_call: false,
                hint_reg: None,
            };
            num_insts
        ];
        let mut inst_points = vec![0u32; num_insts];
        let mut call_points = Vec::new();
        let mut slot_offsets = vec![u32::MAX; num_insts];
        let mut static_slot_bytes = 0u32;

        let mut point = 1u32;

        // Entry parameters are live from program point 0:
        for &p in &func.blocks[0].params {
            ranges[p.index()].def_point = 0;
            ranges[p.index()].last_use_point = 0;
        }

        let mut block_start_points = vec![0u32; func.blocks.len()];

        // Walk blocks and instructions in layout order:
        for (b_idx, block) in func.blocks.iter().enumerate() {
            let block_start_point = point;
            block_start_points[b_idx] = block_start_point;
            if b_idx > 0 {
                for &p in &block.params {
                    ranges[p.index()].def_point = point;
                    ranges[p.index()].last_use_point = point;
                }
                point += 1;
            }

            for &inst_val in &block.insts {
                let idx = inst_val.index();
                let node = func.insts[idx];
                if node.op == Opcode::Tombstone {
                    continue;
                }

                inst_points[idx] = point;
                ranges[idx].def_point = point;
                if ranges[idx].last_use_point < point {
                    ranges[idx].last_use_point = point;
                }
                if node.has_second_result() {
                    let mut proj_idx = idx + 1;
                    while proj_idx < num_insts
                        && func.insts[proj_idx].op == Opcode::ResultProj
                        && func.insts[proj_idx].args[0] == inst_val.0
                    {
                        inst_points[proj_idx] = point;
                        ranges[proj_idx].def_point = point;
                        if ranges[proj_idx].last_use_point < point {
                            ranges[proj_idx].last_use_point = point;
                        }
                        proj_idx += 1;
                    }
                }

                // Extend `last_use_point` for all operands read by `node`:
                match node.op {
                    Opcode::Const | Opcode::FrameAddr | Opcode::ReturnAddr | Opcode::Trap | Opcode::SpinHint | Opcode::MemFence => {}
                    Opcode::PtrSym => {
                        if tls_is_call
                            && sym_is_tls
                                .get(node.args[0] as usize)
                                .copied()
                                .unwrap_or(false)
                        {
                            call_points.push(point);
                        }
                    }
                    Opcode::StackSlot => {
                        let size = node.args[0];
                        let align = node.args[1].max(1);
                        static_slot_bytes = (static_slot_bytes + align - 1) & !(align - 1);
                        slot_offsets[idx] = static_slot_bytes;
                        static_slot_bytes += size;
                    }
                    Opcode::Load | Opcode::LoadExt => {
                        extend_address_use(func, folded, &mut ranges, Value(node.args[0]), point);
                    }
                    Opcode::Store => {
                        extend_address_use(func, folded, &mut ranges, Value(node.args[0]), point);
                        if !node.has_inline_imm1() {
                            extend_use(&mut ranges, Value(node.args[1]), point);
                        }
                    }
                    Opcode::Clz | Opcode::Ctz | Opcode::Popcnt | Opcode::ByteSwap | Opcode::BitReverse | Opcode::Neg | Opcode::Not | Opcode::Abs | Opcode::ExtU | Opcode::ExtS | Opcode::Trunc | Opcode::Bitcast | Opcode::PtrToInt | Opcode::PtrFromInt | Opcode::FromFloatSatS | Opcode::FromFloatSatU | Opcode::FromFloatTruncS | Opcode::FromFloatTruncU | Opcode::FloatFromIntS | Opcode::FloatFromIntU | Opcode::FloatPromote | Opcode::FloatDemote | Opcode::FSqrt | Opcode::FFloor | Opcode::FCeil | Opcode::FTrunc | Opcode::FNearest | Opcode::AtomicLoad | Opcode::MemPrefetch | Opcode::StackAllocDyn | Opcode::V128Splat | Opcode::V128ExtractLane | Opcode::V128Bitmask | Opcode::V128ReduceAdd | Opcode::V128ReduceMin | Opcode::V128ReduceMax => {
                        extend_use(&mut ranges, Value(node.args[0]), point);
                    }
                    Opcode::MemCopy | Opcode::MemFill => {
                        extend_use(&mut ranges, Value(node.args[0]), point);
                        extend_use(&mut ranges, Value(node.args[1]), point);
                        if !node.has_inline_imm1() {
                            extend_use(&mut ranges, func.aux_value(&node), point);
                        }
                    }
                    Opcode::Select | Opcode::AtomicCas | Opcode::AddCarry | Opcode::SubBorrow | Opcode::Fshl | Opcode::Fshr | Opcode::FFma | Opcode::V128Fma | Opcode::V128Bitselect => {
                        extend_use(&mut ranges, func.aux_value(&node), point);
                        extend_use(&mut ranges, Value(node.args[0]), point);
                        extend_use(&mut ranges, Value(node.args[1]), point);
                    }
                    Opcode::Call | Opcode::TailCall => {
                        if node.op == Opcode::Call {
                            call_points.push(point);
                        }
                        let args = &func.value_lists[node.args[1] as usize];
                        for &arg in args {
                            extend_use(&mut ranges, arg, point);
                        }
                    }
                    Opcode::CallUnwind => {
                        call_points.push(point);
                        let u = &func.call_unwinds[node.args[1] as usize];
                        if let Some(ptr) = u.callee_ptr {
                            extend_use(&mut ranges, ptr, point);
                        }
                        for &arg in &u.args {
                            extend_use(&mut ranges, arg, point);
                        }
                        for &arg in &u.normal_args {
                            extend_use(&mut ranges, arg, point);
                        }
                        for &arg in &u.unwind_args {
                            extend_use(&mut ranges, arg, point);
                        }
                        if u.normal_bb.index() <= b_idx {
                            extend_loop_carried(&mut ranges, block_start_points[u.normal_bb.index()], point);
                        }
                        if u.unwind_bb.index() <= b_idx {
                            extend_loop_carried(&mut ranges, block_start_points[u.unwind_bb.index()], point);
                        }
                    }
                    Opcode::ResumeUnwind | Opcode::VaStart | Opcode::VaEnd | Opcode::VaArg => {
                        if node.op == Opcode::ResumeUnwind {
                            call_points.push(point);
                        }
                        extend_use(&mut ranges, Value(node.args[0]), point);
                    }
                    Opcode::InlineAsm => {
                        let asm = &func.inline_asms[node.args[0] as usize];
                        let has_explicit_or_clobber = asm.clobber_abi.is_some()
                            || !asm.clobbers.is_empty()
                            || asm.operands.iter().any(|op| {
                                matches!(
                                    op,
                                    obsidian_ir::AsmOperand::In {
                                        reg: obsidian_ir::AsmRegSpec::Explicit(_),
                                        ..
                                    } | obsidian_ir::AsmOperand::Out {
                                        reg: obsidian_ir::AsmRegSpec::Explicit(_),
                                        ..
                                    } | obsidian_ir::AsmOperand::InOut {
                                        reg: obsidian_ir::AsmRegSpec::Explicit(_),
                                        ..
                                    }
                                )
                            });
                        if has_explicit_or_clobber {
                            call_points.push(point);
                        }
                        for op in &asm.operands {
                            match *op {
                                obsidian_ir::AsmOperand::In { val, .. } => {
                                    extend_use(&mut ranges, val, point);
                                }
                                obsidian_ir::AsmOperand::InOut { in_val, .. } => {
                                    extend_use(&mut ranges, in_val, point);
                                }
                                obsidian_ir::AsmOperand::Label(bb) if bb.index() <= b_idx => {
                                    extend_loop_carried(
                                        &mut ranges,
                                        block_start_points[bb.index()],
                                        point,
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                    Opcode::CallIndirect | Opcode::TailCallIndirect => {
                        if node.op == Opcode::CallIndirect {
                            call_points.push(point);
                        }
                        extend_use(&mut ranges, Value(node.args[0]), point);
                        let args = &func.value_lists[node.args[1] as usize];
                        for &arg in args {
                            extend_use(&mut ranges, arg, point);
                        }
                    }
                    Opcode::Br => {
                        let target_bb = node.args[0] as usize;
                        let args = &func.value_lists[node.args[1] as usize];
                        for &arg in args {
                            extend_use(&mut ranges, arg, point);
                        }
                        // If this is a backward loop edge (`target_bb <= b_idx`), any value live at
                        // the top of `target_bb` must remain live through the end of the loop (`point`)!
                        if target_bb <= b_idx {
                            extend_loop_carried(&mut ranges, block_start_points[target_bb], point);
                        }
                    }
                    Opcode::BrIf => {
                        extend_use(&mut ranges, Value(node.args[0]), point);
                        let targets = &func.br_if_targets[node.args[1] as usize];
                        for &arg in &targets.then_args {
                            extend_use(&mut ranges, arg, point);
                        }
                        for &arg in &targets.else_args {
                            extend_use(&mut ranges, arg, point);
                        }
                        if targets.then_bb.index() <= b_idx {
                            extend_loop_carried(
                                &mut ranges,
                                block_start_points[targets.then_bb.index()],
                                point,
                            );
                        }
                        if targets.else_bb.index() <= b_idx {
                            extend_loop_carried(
                                &mut ranges,
                                block_start_points[targets.else_bb.index()],
                                point,
                            );
                        }
                    }
                    Opcode::BrTable => {
                        extend_use(&mut ranges, Value(node.args[0]), point);
                        let tbl = &func.br_tables[node.args[1] as usize];
                        let mut min_loop_header: Option<u32> = None;
                        if tbl.default_bb.index() <= b_idx {
                            let sp = block_start_points[tbl.default_bb.index()];
                            min_loop_header = Some(min_loop_header.map_or(sp, |m| m.min(sp)));
                        }
                        for &(_, bb) in &tbl.cases {
                            if bb.index() <= b_idx {
                                let sp = block_start_points[bb.index()];
                                min_loop_header = Some(min_loop_header.map_or(sp, |m| m.min(sp)));
                            }
                        }
                        if let Some(hdr_pt) = min_loop_header {
                            extend_loop_carried(&mut ranges, hdr_pt, point);
                        }
                    }
                    Opcode::Ret => {
                        let vals = &func.value_lists[node.args[0] as usize];
                        for (ret_i, &v) in vals.iter().enumerate() {
                            extend_use(&mut ranges, v, point);
                            if let Some(Some(hw_reg)) = ret_hint_regs.get(ret_i) {
                                ranges[v.index()].hint_reg = Some(*hw_reg);
                            }
                        }
                    }
                    _ => {
                        extend_use(&mut ranges, Value(node.args[0]), point);
                        if !node.has_inline_imm1() {
                            extend_use(&mut ranges, Value(node.args[1]), point);
                        }
                    }
                }

                point += 1;
            }
        }

        // Mark values whose live interval `[def_point, last_use_point]` spans a `Call`:
        if !call_points.is_empty() {
            for (idx, r) in ranges.iter_mut().enumerate() {
                if func.insts[idx].ty == Type::Void {
                    continue;
                }
                for &cp in &call_points {
                    if r.def_point < cp && cp < r.last_use_point {
                        r.spans_call = true;
                        break;
                    }
                }
            }
        }

        Self {
            ranges,
            inst_points,
            call_points,
            slot_offsets,
            static_slot_bytes,
        }
    }
}

#[inline]
/// A load or store at `point` reads its pointer `ptr`, or what the backend
/// folds into the access's addressing mode in its place:
/// - a `StackSlot` becomes `[SP + slot_off + offset]`, and reads no register;
/// - a `PtrAdd` marked in `folded` becomes `[base + index * scale + disp]`:
///   its base and index (or, for an index `shl` by 1..=3, the value shifted)
///   are read here, at the access, not at the `PtrAdd`, and must keep their
///   registers until then.
fn extend_address_use(func: &Function, folded: &[bool], ranges: &mut [LiveRange], ptr: Value, point: u32) {
    let node = func.insts[ptr.index()];
    if node.op == Opcode::StackSlot {
        return;
    }
    extend_use(ranges, ptr, point);
    if node.op != Opcode::PtrAdd || !folded.get(ptr.index()).copied().unwrap_or(false) {
        return;
    }
    let base = Value(node.args[0]);
    if func.insts[base.index()].op != Opcode::StackSlot {
        extend_use(ranges, base, point);
    }
    if !node.has_inline_imm1() {
        let index = Value(node.args[1]);
        extend_use(ranges, index, point);
        let index_node = func.insts[index.index()];
        if index_node.op == Opcode::Shl && index_node.has_inline_imm1() {
            extend_use(ranges, Value(index_node.args[0]), point);
        }
    }
}

fn extend_use(ranges: &mut [LiveRange], val: Value, point: u32) {
    if let Some(r) = ranges.get_mut(val.index()) {
        if r.last_use_point < point {
            r.last_use_point = point;
        }
    }
}

fn extend_loop_carried(ranges: &mut [LiveRange], loop_header_point: u32, backedge_point: u32) {
    for r in ranges.iter_mut() {
        if r.def_point < loop_header_point && r.last_use_point >= loop_header_point && r.last_use_point < backedge_point {
            r.last_use_point = backedge_point;
        }
    }
}
