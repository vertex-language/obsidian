//! Shared IR traversal, value substitution, constant rewriting, and use-count utilities.

use alloc::vec;
use alloc::vec::Vec;
use obsidian_ir::{Block, Function, InstFlags, InstNode, Opcode, Type, Value};

/// Returns `true` if `op` has observable side effects or control-flow behavior and must not be
/// removed by DCE or hoisted/deduplicated by CSE.
#[inline]
pub fn has_side_effects(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::Store
            | Opcode::Load
            | Opcode::LoadExt
            | Opcode::MemCopy
            | Opcode::MemFill
            | Opcode::MemPrefetch
            | Opcode::AtomicLoad
            | Opcode::AtomicStore
            | Opcode::AtomicRmw
            | Opcode::AtomicCas
            | Opcode::MemFence
            | Opcode::SpinHint
            | Opcode::Call
            | Opcode::CallIndirect
            | Opcode::CallUnwind
            | Opcode::ResumeUnwind
            | Opcode::TailCall
            | Opcode::TailCallIndirect
            | Opcode::Br
            | Opcode::BrIf
            | Opcode::BrTable
            | Opcode::Ret
            | Opcode::Trap
            | Opcode::StackSlot
            | Opcode::StackAllocDyn
            | Opcode::VaStart
            | Opcode::VaEnd
            | Opcode::VaArg
            | Opcode::InlineAsm
            | Opcode::Gpu
            | Opcode::TargetIntrinsic
            | Opcode::DivS
            | Opcode::DivU
            | Opcode::RemS
            | Opcode::RemU
            | Opcode::DivRemS
            | Opcode::DivRemU
            | Opcode::BlockParam
            | Opcode::ResultProj
            | Opcode::Tombstone
    )
}

/// Visits every `Value` operand read by `node` inside `func`.
pub fn visit_operands(func: &Function, node: &InstNode, mut f: impl FnMut(Value)) {
    match node.op {
        Opcode::Tombstone
        | Opcode::BlockParam
        | Opcode::ResultProj
        | Opcode::Const
        | Opcode::PtrSym
        | Opcode::StackSlot
        | Opcode::FrameAddr
        | Opcode::ReturnAddr
        | Opcode::Trap
        | Opcode::SpinHint
        | Opcode::MemFence => {}
        Opcode::Gpu | Opcode::FMath => {
            for i in 0..node.gpu_operand_count() {
                f(Value(node.args[i]));
            }
        }
        Opcode::Load | Opcode::LoadExt | Opcode::AtomicLoad | Opcode::ResumeUnwind => {
            f(Value(node.args[0]));
        }
        Opcode::Store | Opcode::AtomicStore => {
            f(Value(node.args[0]));
            if !node.has_inline_imm1() {
                f(Value(node.args[1]));
            }
        }
        Opcode::Clz
        | Opcode::Ctz
        | Opcode::Popcnt
        | Opcode::ByteSwap
        | Opcode::BitReverse
        | Opcode::Neg
        | Opcode::Not
        | Opcode::Abs
        | Opcode::ExtU
        | Opcode::ExtS
        | Opcode::Trunc
        | Opcode::Bitcast
        | Opcode::PtrToInt
        | Opcode::PtrFromInt
        | Opcode::FromFloatSatS
        | Opcode::FromFloatSatU
        | Opcode::FromFloatTruncS
        | Opcode::FromFloatTruncU
        | Opcode::FloatFromIntS
        | Opcode::FloatFromIntU
        | Opcode::FloatPromote
        | Opcode::FloatDemote
        | Opcode::FSqrt
        | Opcode::FFloor
        | Opcode::FCeil
        | Opcode::FTrunc
        | Opcode::FNearest
        | Opcode::MemPrefetch
        | Opcode::StackAllocDyn
        | Opcode::V128Splat
        | Opcode::V128ExtractLane
        | Opcode::V128Bitmask
        | Opcode::V128ReduceAdd
        | Opcode::V128ReduceMin
        | Opcode::V128ReduceMax => {
            f(Value(node.args[0]));
        }
        Opcode::MemCopy | Opcode::MemFill => {
            f(Value(node.args[0]));
            f(Value(node.args[1]));
            if !node.has_inline_imm1() {
                f(Value(node.aux16 as u16 as u32));
            }
        }
        Opcode::Select
        | Opcode::AtomicCas
        | Opcode::AddCarry
        | Opcode::SubBorrow
        | Opcode::Fshl
        | Opcode::Fshr
        | Opcode::FFma
        | Opcode::V128Fma
        | Opcode::V128Bitselect => {
            f(Value(node.args[0]));
            f(Value(node.args[1]));
            f(Value(node.aux16 as u16 as u32));
        }
        Opcode::Call | Opcode::TailCall => {
            for &arg in &func.value_lists[node.args[1] as usize] {
                f(arg);
            }
        }
        Opcode::TargetIntrinsic => {
            for &arg in &func.value_lists[node.args[0] as usize] {
                f(arg);
            }
        }
        Opcode::CallUnwind => {
            let u = &func.call_unwinds[node.args[1] as usize];
            if let Some(ptr) = u.callee_ptr {
                f(ptr);
            }
            for &arg in &u.args {
                f(arg);
            }
            for &arg in &u.normal_args {
                f(arg);
            }
            for &arg in &u.unwind_args {
                f(arg);
            }
        }
        Opcode::InlineAsm => {
            let asm = &func.inline_asms[node.args[0] as usize];
            for op in &asm.operands {
                match *op {
                    obsidian_ir::AsmOperand::In { val, .. } => f(val),
                    obsidian_ir::AsmOperand::InOut { in_val, .. } => f(in_val),
                    _ => {}
                }
            }
        }
        Opcode::CallIndirect | Opcode::TailCallIndirect => {
            f(Value(node.args[0]));
            for &arg in &func.value_lists[node.args[1] as usize] {
                f(arg);
            }
        }
        Opcode::Br => {
            for &arg in &func.value_lists[node.args[1] as usize] {
                f(arg);
            }
        }
        Opcode::BrIf => {
            f(Value(node.args[0]));
            let targets = &func.br_if_targets[node.args[1] as usize];
            for &arg in &targets.then_args {
                f(arg);
            }
            for &arg in &targets.else_args {
                f(arg);
            }
        }
        Opcode::BrTable => {
            f(Value(node.args[0]));
        }
        Opcode::Ret => {
            for &v in &func.value_lists[node.args[0] as usize] {
                f(v);
            }
        }
        _ => {
            f(Value(node.args[0]));
            if !node.has_inline_imm1() {
                f(Value(node.args[1]));
            }
        }
    }
}

/// Applies a value substitution map `subst` across every live instruction and terminator in `func`.
///
/// Follows transitive chains (`a -> b -> c`) automatically.
pub fn apply_value_substitutions(func: &mut Function, subst: &[Option<Value>]) -> bool {
    let resolve = |mut v: Value| -> Value {
        let mut hops = 0;
        while hops < 32 {
            if let Some(Some(next)) = subst.get(v.index()) {
                if *next == v {
                    break;
                }
                v = *next;
                hops += 1;
            } else {
                break;
            }
        }
        v
    };

    let mut changed = false;
    let num_blocks = func.blocks.len();
    for b in 0..num_blocks {
        let inst_ids: Vec<Value> = func.blocks[b].insts.clone();
        for inst_val in inst_ids {
            let idx = inst_val.index();
            let mut node = func.insts[idx];
            let mut node_changed = false;
            match node.op {
                Opcode::Tombstone
                | Opcode::BlockParam
                | Opcode::ResultProj
                | Opcode::Const
                | Opcode::PtrSym
                | Opcode::StackSlot
                | Opcode::FrameAddr
                | Opcode::ReturnAddr
                | Opcode::Trap
                | Opcode::SpinHint
                | Opcode::MemFence => {}
                Opcode::Gpu | Opcode::FMath => {
                    for i in 0..node.gpu_operand_count() {
                        let nv = resolve(Value(node.args[i]));
                        if nv.0 != node.args[i] {
                            node.args[i] = nv.0;
                            node_changed = true;
                        }
                    }
                }
                Opcode::Load | Opcode::LoadExt | Opcode::AtomicLoad | Opcode::ResumeUnwind => {
                    let nv = resolve(Value(node.args[0]));
                    if nv.0 != node.args[0] {
                        node.args[0] = nv.0;
                        node_changed = true;
                    }
                }
                Opcode::Store | Opcode::AtomicStore => {
                    let n0 = resolve(Value(node.args[0]));
                    if n0.0 != node.args[0] {
                        node.args[0] = n0.0;
                        node_changed = true;
                    }
                    if !node.has_inline_imm1() {
                        let n1 = resolve(Value(node.args[1]));
                        if n1.0 != node.args[1] {
                            node.args[1] = n1.0;
                            node_changed = true;
                        }
                    }
                }
                Opcode::Clz
                | Opcode::Ctz
                | Opcode::Popcnt
                | Opcode::ByteSwap
                | Opcode::BitReverse
                | Opcode::Neg
                | Opcode::Not
                | Opcode::Abs
                | Opcode::ExtU
                | Opcode::ExtS
                | Opcode::Trunc
                | Opcode::Bitcast
                | Opcode::PtrToInt
                | Opcode::PtrFromInt
                | Opcode::FromFloatSatS
                | Opcode::FromFloatSatU
                | Opcode::FromFloatTruncS
                | Opcode::FromFloatTruncU
                | Opcode::FloatFromIntS
                | Opcode::FloatFromIntU
                | Opcode::FloatPromote
                | Opcode::FloatDemote
                | Opcode::FSqrt
                | Opcode::FFloor
                | Opcode::FCeil
                | Opcode::FTrunc
                | Opcode::FNearest
                | Opcode::MemPrefetch
                | Opcode::StackAllocDyn
                | Opcode::V128Splat
                | Opcode::V128ExtractLane
                | Opcode::V128Bitmask
                | Opcode::V128ReduceAdd
                | Opcode::V128ReduceMin
                | Opcode::V128ReduceMax => {
                    let n0 = resolve(Value(node.args[0]));
                    if n0.0 != node.args[0] {
                        node.args[0] = n0.0;
                        node_changed = true;
                    }
                }
                Opcode::MemCopy | Opcode::MemFill => {
                    let n0 = resolve(Value(node.args[0]));
                    if n0.0 != node.args[0] {
                        node.args[0] = n0.0;
                        node_changed = true;
                    }
                    let n1 = resolve(Value(node.args[1]));
                    if n1.0 != node.args[1] {
                        node.args[1] = n1.0;
                        node_changed = true;
                    }
                    if !node.has_inline_imm1() {
                        let old_aux = Value(node.aux16 as u16 as u32);
                        let n2 = resolve(old_aux);
                        if n2 != old_aux && n2.0 <= u16::MAX as u32 {
                            node.aux16 = n2.0 as u16 as i16;
                            node_changed = true;
                        }
                    }
                }
                Opcode::Select
                | Opcode::AtomicCas
                | Opcode::AddCarry
                | Opcode::SubBorrow
                | Opcode::Fshl
                | Opcode::Fshr
                | Opcode::FFma
                | Opcode::V128Fma
                | Opcode::V128Bitselect => {
                    let n0 = resolve(Value(node.args[0]));
                    if n0.0 != node.args[0] {
                        node.args[0] = n0.0;
                        node_changed = true;
                    }
                    let n1 = resolve(Value(node.args[1]));
                    if n1.0 != node.args[1] {
                        node.args[1] = n1.0;
                        node_changed = true;
                    }
                    let old_aux = Value(node.aux16 as u16 as u32);
                    let n2 = resolve(old_aux);
                    if n2 != old_aux && n2.0 <= u16::MAX as u32 {
                        node.aux16 = n2.0 as u16 as i16;
                        node_changed = true;
                    }
                }
                Opcode::Call | Opcode::TailCall => {
                    let list = &mut func.value_lists[node.args[1] as usize];
                    for arg in list.iter_mut() {
                        let nv = resolve(*arg);
                        if nv != *arg {
                            *arg = nv;
                            changed = true;
                        }
                    }
                }
                Opcode::TargetIntrinsic => {
                    let list = &mut func.value_lists[node.args[0] as usize];
                    for arg in list.iter_mut() {
                        let nv = resolve(*arg);
                        if nv != *arg {
                            *arg = nv;
                            changed = true;
                        }
                    }
                }
                Opcode::CallUnwind => {
                    let u = &mut func.call_unwinds[node.args[1] as usize];
                    if let Some(ref mut ptr) = u.callee_ptr {
                        let nv = resolve(*ptr);
                        if nv != *ptr {
                            *ptr = nv;
                            changed = true;
                        }
                    }
                    for arg in u
                        .args
                        .iter_mut()
                        .chain(u.normal_args.iter_mut())
                        .chain(u.unwind_args.iter_mut())
                    {
                        let nv = resolve(*arg);
                        if nv != *arg {
                            *arg = nv;
                            changed = true;
                        }
                    }
                }
                Opcode::InlineAsm => {
                    let asm = &mut func.inline_asms[node.args[0] as usize];
                    for op in &mut asm.operands {
                        match op {
                            obsidian_ir::AsmOperand::In { val, .. } => {
                                let nv = resolve(*val);
                                if nv != *val {
                                    *val = nv;
                                    changed = true;
                                }
                            }
                            obsidian_ir::AsmOperand::InOut { in_val, .. } => {
                                let nv = resolve(*in_val);
                                if nv != *in_val {
                                    *in_val = nv;
                                    changed = true;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                Opcode::CallIndirect | Opcode::TailCallIndirect => {
                    let n0 = resolve(Value(node.args[0]));
                    if n0.0 != node.args[0] {
                        node.args[0] = n0.0;
                        node_changed = true;
                    }
                    let list = &mut func.value_lists[node.args[1] as usize];
                    for arg in list.iter_mut() {
                        let nv = resolve(*arg);
                        if nv != *arg {
                            *arg = nv;
                            changed = true;
                        }
                    }
                }
                Opcode::Br => {
                    let list = &mut func.value_lists[node.args[1] as usize];
                    for arg in list.iter_mut() {
                        let nv = resolve(*arg);
                        if nv != *arg {
                            *arg = nv;
                            changed = true;
                        }
                    }
                }
                Opcode::BrIf => {
                    let n0 = resolve(Value(node.args[0]));
                    if n0.0 != node.args[0] {
                        node.args[0] = n0.0;
                        node_changed = true;
                    }
                    let targets = &mut func.br_if_targets[node.args[1] as usize];
                    for arg in targets.then_args.iter_mut() {
                        let nv = resolve(*arg);
                        if nv != *arg {
                            *arg = nv;
                            changed = true;
                        }
                    }
                    for arg in targets.else_args.iter_mut() {
                        let nv = resolve(*arg);
                        if nv != *arg {
                            *arg = nv;
                            changed = true;
                        }
                    }
                }
                Opcode::BrTable => {
                    let n0 = resolve(Value(node.args[0]));
                    if n0.0 != node.args[0] {
                        node.args[0] = n0.0;
                        node_changed = true;
                    }
                }
                Opcode::Ret => {
                    let list = &mut func.value_lists[node.args[0] as usize];
                    for v in list.iter_mut() {
                        let nv = resolve(*v);
                        if nv != *v {
                            *v = nv;
                            changed = true;
                        }
                    }
                }
                _ => {
                    let n0 = resolve(Value(node.args[0]));
                    if n0.0 != node.args[0] {
                        node.args[0] = n0.0;
                        node_changed = true;
                    }
                    if !node.has_inline_imm1() {
                        let n1 = resolve(Value(node.args[1]));
                        if n1.0 != node.args[1] {
                            node.args[1] = n1.0;
                            node_changed = true;
                        }
                    }
                }
            }
            if node_changed {
                func.insts[idx] = node;
                changed = true;
            }
        }
    }
    changed
}

/// Recomputes exact `use_count` on every `InstNode` in `func` from live basic blocks.
pub fn recompute_use_counts(func: &mut Function) {
    let n = func.insts.len();
    let mut counts = vec![0u16; n];
    for block in &func.blocks {
        for &inst_val in &block.insts {
            let node = func.insts[inst_val.index()];
            if node.op == Opcode::Tombstone {
                continue;
            }
            visit_operands(func, &node, |v| {
                if let Some(slot) = counts.get_mut(v.index()) {
                    *slot = slot.saturating_add(1);
                }
            });
        }
    }
    for (node, cnt) in func.insts.iter_mut().zip(counts.into_iter()) {
        node.use_count = cnt;
    }
}

/// Rewrites `func.insts[val.index()]` in place into an `Opcode::Const` of type `ty` and bit pattern `bits`.
pub fn rewrite_as_const(func: &mut Function, val: Value, ty: Type, bits: u64) {
    if matches!(ty, Type::F32 | Type::F16 | Type::Bf16) {
        func.insts[val.index()] = InstNode {
            op: Opcode::Const,
            ty,
            subop: 0,
            flags: 0,
            use_count: func.insts[val.index()].use_count,
            aux16: 0,
            args: [bits as u32, 0],
        };
        return;
    }
    let signed = bits as i64;
    if signed >= (i32::MIN as i64) && signed <= (i32::MAX as i64) {
        func.insts[val.index()] = InstNode {
            op: Opcode::Const,
            ty,
            subop: 0,
            flags: 0,
            use_count: func.insts[val.index()].use_count,
            aux16: 0,
            args: [(signed as i32) as u32, 0],
        };
    } else {
        let pool_idx = func.const_pool.len() as u32;
        func.const_pool.push(bits);
        func.insts[val.index()] = InstNode {
            op: Opcode::Const,
            ty,
            subop: 0,
            flags: InstFlags::CONST_POOL64,
            use_count: func.insts[val.index()].use_count,
            aux16: 0,
            args: [pool_idx, 0],
        };
    }
}

/// Allocates a new constant node inside `block` (inserted at the beginning of `block.insts`,
/// before any uses in `block` or dominated blocks). For `Type::V128`, materializes a 64-bit lane
/// constant splatted across both lanes via `v128.splat.i64x2`.
pub fn insert_const_in_block(func: &mut Function, block: Block, ty: Type, bits: u64) -> Value {
    if ty.is_vector() {
        let (elem_ty, lane) = match ty {
            Type::V32 => (Type::I16, obsidian_ir::SimdLane::I16x2),
            Type::V64 => (Type::I32, obsidian_ir::SimdLane::I32x2),
            _ => (Type::I64, obsidian_ir::SimdLane::I64x2),
        };
        let lane_val = insert_const_in_block(func, block, elem_ty, bits);
        let splat_val = Value(func.insts.len() as u32);
        func.insts.push(InstNode {
            op: Opcode::V128Splat,
            ty,
            subop: lane as u8,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [lane_val.0, 0],
        });
        if !func.locs.is_empty() {
            func.locs.resize(func.insts.len(), obsidian_ir::SourceLoc::NONE);
        }
        // `lane_val` was just inserted at index 0, so index 1 places `splat_val` right after it:
        func.blocks[block.index()].insts.insert(1, splat_val);
        return splat_val;
    }
    if ty == Type::I128 {
        return insert_i128_const_in_block(func, block, bits as i64 as i128 as u128);
    }
    let val = Value(func.insts.len() as u32);
    let node = if matches!(ty, Type::F32 | Type::F16) {
        InstNode {
            op: Opcode::Const,
            ty,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [bits as u32, 0],
        }
    } else {
        let signed = bits as i64;
        if signed >= (i32::MIN as i64) && signed <= (i32::MAX as i64) {
            InstNode {
                op: Opcode::Const,
                ty,
                subop: 0,
                flags: 0,
                use_count: 0,
                aux16: 0,
                args: [(signed as i32) as u32, 0],
            }
        } else {
            let pool_idx = func.const_pool.len() as u32;
            func.const_pool.push(bits);
            InstNode {
                op: Opcode::Const,
                ty,
                subop: 0,
                flags: InstFlags::CONST_POOL64,
                use_count: 0,
                aux16: 0,
                args: [pool_idx, 0],
            }
        }
    };
    func.insts.push(node);
    if !func.locs.is_empty() {
        func.locs.resize(func.insts.len(), obsidian_ir::SourceLoc::NONE);
    }
    func.blocks[block.index()].insts.insert(0, val);
    val
}

/// Allocates a 128-bit `Type::I128` constant at the beginning of `block`.
pub fn insert_i128_const_in_block(func: &mut Function, block: Block, bits: u128) -> Value {
    let signed = bits as i128;
    let val = Value(func.insts.len() as u32);
    let node = if signed >= (i32::MIN as i128) && signed <= (i32::MAX as i128) {
        InstNode {
            op: Opcode::Const,
            ty: Type::I128,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [(signed as i32) as u32, 0],
        }
    } else {
        let pool_idx = func.const_pool.len() as u32;
        func.const_pool.push(bits as u64);
        func.const_pool.push((bits >> 64) as u64);
        InstNode {
            op: Opcode::Const,
            ty: Type::I128,
            subop: 0,
            flags: InstFlags::CONST_POOL64,
            use_count: 0,
            aux16: 0,
            args: [pool_idx, 0],
        }
    };
    func.insts.push(node);
    if !func.locs.is_empty() {
        func.locs.resize(func.insts.len(), obsidian_ir::SourceLoc::NONE);
    }
    func.blocks[block.index()].insts.insert(0, val);
    val
}

/// Kills `inst_val` by turning it into a `Tombstone` (caller should also prune tombstones from `block.insts`).
#[inline]
pub fn kill_inst(func: &mut Function, inst_val: Value) {
    let idx = inst_val.index();
    let has_second = func.insts[idx].has_second_result();
    func.insts[idx].op = Opcode::Tombstone;
    func.insts[idx].use_count = 0;
    if has_second {
        let mut k = idx + 1;
        while k < func.insts.len()
            && func.insts[k].op == Opcode::ResultProj
            && func.insts[k].args[0] == inst_val.0
        {
            func.insts[k].op = Opcode::Tombstone;
            func.insts[k].use_count = 0;
            k += 1;
        }
    }
}

/// Removes all `Opcode::Tombstone` entries from every block's instruction list.
pub fn prune_tombstones(func: &mut Function) {
    for block in &mut func.blocks {
        block
            .insts
            .retain(|v| func.insts[v.index()].op != Opcode::Tombstone);
    }
}

