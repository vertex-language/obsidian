//! Phase 2 of SROA: Splitting non-escaping aggregate `StackSlot`s into per-field scalar slots.

use alloc::vec;
use alloc::vec::Vec;
use obsidian_ir::{Function, InstFlags, InstNode, Opcode, SourceLoc, Type, Value};

use crate::{kill_inst, prune_tombstones, visit_operands};
use super::{
    collect_ptr_origins, is_promotable_scalar_ty, scalar_byte_size, try_insert_field, FieldSlice,
};

/// A single constant-offset field access (`Load` or `Store`) targeting a candidate `StackSlot`.
#[derive(Copy, Clone, Debug)]
struct FieldAccess {
    inst: Value,
    offset: u32,
    ty: Type,
}


/// Phase 2: Splits non-escaping aggregate `StackSlot`s with non-overlapping scalar `Load`/`Store`
/// accesses into individual per-field scalar `StackSlot`s.
pub(super) fn split_aggregate_slots(func: &mut Function) -> usize {
    let n_insts = func.insts.len();
    let n_blocks = func.blocks.len();
    let (mut is_candidate, slot_block, slot_size, ptr_origin, has_any) = collect_ptr_origins(func);
    if !has_any {
        return 0;
    }

    // Collect derived `PtrAdd` values per root slot so we can clean them up after rewriting:
    let mut derived_ptrs: Vec<Vec<Value>> = vec![Vec::new(); n_insts];
    for idx in 0..n_insts {
        if let Some((root, _)) = ptr_origin[idx] {
            if idx != root {
                derived_ptrs[root].push(Value(idx as u32));
            }
        }
    }

    // Inspect every instruction in the function to validate all uses of candidate slots & derived pointers:
    let mut accesses: Vec<Vec<FieldAccess>> = vec![Vec::new(); n_insts];
    let mut has_ptr_add_or_offset = vec![false; n_insts];

    for b in 0..n_blocks {
        for &inst_val in &func.blocks[b].insts {
            let node = func.insts[inst_val.index()];
            if node.op == Opcode::Tombstone {
                continue;
            }
            match node.op {
                Opcode::PtrAdd => {
                    let base = Value(node.args[0]);
                    if let Some((root, _)) = ptr_origin.get(base.index()).copied().flatten() {
                        if ptr_origin[inst_val.index()].is_none() {
                            is_candidate[root] = false;
                        } else {
                            has_ptr_add_or_offset[root] = true;
                        }
                    }
                    if !node.has_inline_imm1() {
                        if let Some((root, _)) =
                            ptr_origin.get(node.args[1] as usize).copied().flatten()
                        {
                            is_candidate[root] = false;
                        }
                    }
                }
                Opcode::Load => {
                    let ptr = Value(node.args[0]);
                    if let Some((root, base_off)) = ptr_origin.get(ptr.index()).copied().flatten() {
                        if !is_candidate[root] {
                            continue;
                        }
                        if node.is_volatile() || !is_promotable_scalar_ty(node.ty) {
                            is_candidate[root] = false;
                            continue;
                        }
                        let total_off = base_off + (node.aux16 as i64);
                        let sz = scalar_byte_size(node.ty);
                        if total_off < 0
                            || (total_off as u64) + (sz as u64) > (slot_size[root] as u64)
                        {
                            is_candidate[root] = false;
                            continue;
                        }
                        if total_off != 0 || ptr.index() != root {
                            has_ptr_add_or_offset[root] = true;
                        }
                        accesses[root].push(FieldAccess {
                            inst: inst_val,
                            offset: total_off as u32,
                            ty: node.ty,
                        });
                    }
                }
                Opcode::Store => {
                    if !node.has_inline_imm1() {
                        if let Some((root, _)) =
                            ptr_origin.get(node.args[1] as usize).copied().flatten()
                        {
                            is_candidate[root] = false;
                        }
                    }
                    let ptr = Value(node.args[0]);
                    if let Some((root, base_off)) = ptr_origin.get(ptr.index()).copied().flatten() {
                        if !is_candidate[root] {
                            continue;
                        }
                        if node.is_volatile() || node.has_inline_imm1() {
                            is_candidate[root] = false;
                            continue;
                        }
                        let val_ty = func.value_type(Value(node.args[1]));
                        let st_ty = if node.ty != Type::Void {
                            node.ty
                        } else {
                            val_ty
                        };
                        if val_ty != st_ty || !is_promotable_scalar_ty(st_ty) {
                            is_candidate[root] = false;
                            continue;
                        }
                        let total_off = base_off + (node.aux16 as i64);
                        let sz = scalar_byte_size(st_ty);
                        if total_off < 0
                            || (total_off as u64) + (sz as u64) > (slot_size[root] as u64)
                        {
                            is_candidate[root] = false;
                            continue;
                        }
                        if total_off != 0 || ptr.index() != root {
                            has_ptr_add_or_offset[root] = true;
                        }
                        accesses[root].push(FieldAccess {
                            inst: inst_val,
                            offset: total_off as u32,
                            ty: st_ty,
                        });
                    }
                }
                _ => {
                    visit_operands(func, &node, |op_v| {
                        if let Some((root, _)) = ptr_origin.get(op_v.index()).copied().flatten() {
                            is_candidate[root] = false;
                        }
                    });
                }
            }
        }
    }

    let mut split_count = 0usize;

    for root in 0..n_insts {
        if !is_candidate[root] || accesses[root].is_empty() {
            continue;
        }
        let mut fields: Vec<FieldSlice> = Vec::new();
        let mut overlap_conflict = false;

        for acc in &accesses[root] {
            let slice = FieldSlice {
                offset: acc.offset,
                size: scalar_byte_size(acc.ty),
                ty: acc.ty,
            };
            if try_insert_field(&mut fields, slice).is_err() {
                overlap_conflict = true;
                break;
            }
        }

        if overlap_conflict || fields.is_empty() {
            continue;
        }

        // Skip trivial single-field offset-0 scalar slots (<= 16 bytes) already eligible for `mem2reg`:
        if slot_size[root] <= 16 && fields.len() == 1 && !has_ptr_add_or_offset[root] {
            continue;
        }

        if func.insts.len() + fields.len() >= (u16::MAX as usize - 64) {
            continue;
        }

        fields.sort_by_key(|f| f.offset);

        let def_b = slot_block[root];
        let mut field_slots: Vec<Value> = Vec::with_capacity(fields.len());
        for f in &fields {
            let new_slot = Value(func.insts.len() as u32);
            func.insts.push(InstNode {
                op: Opcode::StackSlot,
                ty: Type::Ptr,
                subop: 0,
                flags: 0,
                use_count: 0,
                aux16: 0,
                args: [f.size, f.size.max(1)],
            });
            if !func.locs.is_empty() {
                let loc = func.locs.get(root).copied().unwrap_or(SourceLoc::NONE);
                func.locs.push(loc);
            }
            field_slots.push(new_slot);
        }

        let orig_val = Value(root as u32);
        if let Some(pos) = func.blocks[def_b].insts.iter().position(|&v| v == orig_val) {
            let tail = func.blocks[def_b].insts.split_off(pos + 1);
            func.blocks[def_b].insts.extend(field_slots.iter().copied());
            func.blocks[def_b].insts.extend(tail);
        }

        for acc in &accesses[root] {
            let field_idx = fields
                .iter()
                .position(|f| f.offset == acc.offset && f.ty == acc.ty)
                .unwrap();
            let target_slot = field_slots[field_idx];
            let node = &mut func.insts[acc.inst.index()];
            node.args[0] = target_slot.0;
            node.aux16 = 0;
            node.flags &= !InstFlags::INLINE_IMM1;
        }

        for &p in &derived_ptrs[root] {
            kill_inst(func, p);
        }
        kill_inst(func, orig_val);
        split_count += 1;
    }

    if split_count > 0 {
        prune_tombstones(func);
    }

    split_count
}

