//! SROA — Scalar Replacement of Aggregates.
//!
//! Frontends frequently place structs, tuples, fat pointers, and enums in multi-byte `StackSlot`s
//! and access their fields via constant-offset `Load`/`Store`, constant-offset `PtrAdd`
//! projections, or constant-length `MemCopy`/`MemFill` operations.
//!
//! This pass:
//! 1. Scalarizes small constant-length `MemCopy` and `MemFill` instructions (`<= 128` bytes)
//!    touching non-escaping `StackSlot`s (`memops.rs`).
//! 2. Splits non-escaping aggregate `StackSlot`s with non-overlapping scalar fields (including
//!    16-byte `Type::I128` and `Type::V128`) into per-field scalar `StackSlot`s (`split.rs`).

mod memops;
mod split;

use alloc::vec;
use alloc::vec::Vec;
use obsidian_ir::{Function, Opcode, Type, Value};

/// A distinct scalar field `(offset, size, ty)` discovered within an aggregate `StackSlot`.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) struct FieldSlice {
    pub(super) offset: u32,
    pub(super) size: u32,
    pub(super) ty: Type,
}

/// Performs Scalar Replacement of Aggregates on `func` (including constant-length `MemCopy` /
/// `MemFill` scalarization on non-escaping stack aggregates).
/// Returns the number of aggregate `StackSlot`s split plus `MemCopy`/`MemFill` ops scalarized.
pub fn scalar_replace_aggregates(func: &mut Function) -> usize {
    if func.blocks.is_empty() || func.insts.is_empty() {
        return 0;
    }

    let scalarized_ops = memops::scalarize_stack_memops(func);
    let split_count = split::split_aggregate_slots(func);
    scalarized_ops + split_count
}

/// Collects candidate `StackSlot` metadata and propagates constant-offset `PtrAdd` chains to
/// `ptr_origin[v] = Some((root_slot_idx, byte_offset))`.
pub(super) fn collect_ptr_origins(
    func: &Function,
) -> (Vec<bool>, Vec<usize>, Vec<u32>, Vec<Option<(usize, i64)>>, bool) {
    let n_insts = func.insts.len();
    let n_blocks = func.blocks.len();

    let mut is_candidate = vec![false; n_insts];
    let mut slot_block = vec![usize::MAX; n_insts];
    let mut slot_size = vec![0u32; n_insts];
    let mut has_any = false;

    for b in 0..n_blocks {
        for &v in &func.blocks[b].insts {
            let node = func.insts[v.index()];
            if node.op == Opcode::StackSlot && node.args[0] > 0 {
                is_candidate[v.index()] = true;
                slot_block[v.index()] = b;
                slot_size[v.index()] = node.args[0];
                has_any = true;
            }
        }
    }

    let mut ptr_origin: Vec<Option<(usize, i64)>> = vec![None; n_insts];
    if !has_any {
        return (is_candidate, slot_block, slot_size, ptr_origin, false);
    }

    for idx in 0..n_insts {
        if is_candidate[idx] {
            ptr_origin[idx] = Some((idx, 0));
        }
    }

    let mut changed = true;
    while changed {
        changed = false;
        for b in 0..n_blocks {
            for &v in &func.blocks[b].insts {
                if ptr_origin[v.index()].is_some() {
                    continue;
                }
                let node = func.insts[v.index()];
                if node.op == Opcode::PtrAdd {
                    let base = Value(node.args[0]);
                    if let Some((root, base_off)) = ptr_origin.get(base.index()).copied().flatten()
                    {
                        let delta = if node.has_inline_imm1() {
                            Some(node.inline_imm1() as i64)
                        } else {
                            func.const_bits(Value(node.args[1])).map(|bits| bits as i64)
                        };
                        if let Some(d) = delta {
                            if let Some(total) = base_off.checked_add(d) {
                                ptr_origin[v.index()] = Some((root, total));
                                changed = true;
                            }
                        }
                    }
                }
            }
        }
    }

    (is_candidate, slot_block, slot_size, ptr_origin, true)
}

/// Inserts `slice` into `fields` if not already present, returning `Err(())` on a byte-range
/// overlap conflict with a different offset or type.
pub(super) fn try_insert_field(fields: &mut Vec<FieldSlice>, slice: FieldSlice) -> Result<bool, ()> {
    let a_start = slice.offset;
    let a_end = slice.offset + slice.size;
    for f in fields.iter() {
        if f.offset == slice.offset && f.ty == slice.ty {
            return Ok(false);
        }
        let f_start = f.offset;
        let f_end = f.offset + f.size;
        if a_start < f_end && f_start < a_end {
            return Err(());
        }
    }
    fields.push(slice);
    Ok(true)
}


#[inline]
pub(super) const fn is_promotable_scalar_ty(ty: Type) -> bool {
    matches!(
        ty,
        Type::I1
            | Type::I8
            | Type::I16
            | Type::I32
            | Type::I64
            | Type::I128
            | Type::F16
            | Type::Bf16
            | Type::F32
            | Type::F64
            | Type::V32
            | Type::V64
            | Type::V128
            | Type::Ptr
    )
}

#[inline]
pub(super) const fn scalar_byte_size(ty: Type) -> u32 {
    match ty {
        Type::I1 | Type::I8 => 1,
        Type::I16 | Type::F16 | Type::Bf16 => 2,
        Type::I32 | Type::F32 | Type::V32 => 4,
        Type::I64 | Type::F64 | Type::V64 | Type::Ptr => 8,
        Type::I128 | Type::V128 => 16,
        Type::Void | Type::Handle => 0,
    }
}
