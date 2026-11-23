//! Phase 1 of SROA: Constant-length `MemCopy` and `MemFill` scalarization on non-escaping `StackSlot`s.

mod rewrite;

use alloc::vec;
use alloc::vec::Vec;
use obsidian_ir::{Function, Opcode, Type, Value};

use crate::visit_operands;
use super::{
    collect_ptr_origins, is_promotable_scalar_ty, scalar_byte_size, try_insert_field, FieldSlice,
};

/// Maximum byte length of a constant `MemCopy` / `MemFill` that SROA will decompose into
/// field-by-field scalar loads and stores.
const MAX_SCALARIZE_MEMOP_BYTES: u32 = 128;

#[derive(Copy, Clone, Debug)]
enum MemOpKind {
    Copy {
        dst_ptr: Value,
        src_ptr: Value,
        dst_slot: Option<(usize, u32)>,
        src_slot: Option<(usize, u32)>,
        len: u32,
    },
    Fill {
        dst_slot: (usize, u32),
        byte_val: Value,
        const_byte: Option<u8>,
        len: u32,
    },
}

#[derive(Copy, Clone, Debug)]
struct PendingMemOp {
    block: usize,
    inst: Value,
    kind: MemOpKind,
}

/// Returns `true` if any field in `fields` partially straddles `[start, start + len)`.
fn has_boundary_straddle(fields: &[FieldSlice], start: u32, len: u32) -> bool {
    let end = start + len;
    for f in fields {
        let fs = f.offset;
        let fe = f.offset + f.size;
        let crosses_start = fs < start && fe > start;
        let crosses_end = fs < end && fe > end;
        if crosses_start || crosses_end {
            return true;
        }
    }
    false
}

/// Tiles any uncovered byte gaps in `[start, start + len)` with maximal non-overlapping integer
/// scalar fields (`I64`/`I32`/`I16`/`I8`, or `I8` only when `force_i8` is set).
fn tile_uncovered_range(fields: &mut Vec<FieldSlice>, start: u32, len: u32, force_i8: bool) {
    let end = start + len;
    let mut existing: Vec<FieldSlice> = fields
        .iter()
        .copied()
        .filter(|f| f.offset >= start && f.offset + f.size <= end)
        .collect();
    existing.sort_by_key(|f| f.offset);

    let mut cur = start;
    let emit_gap = |fields: &mut Vec<FieldSlice>, mut pos: u32, gap_end: u32| {
        while pos < gap_end {
            let rem = gap_end - pos;
            let (sz, ty) = if force_i8 {
                (1, Type::I8)
            } else if rem >= 8 {
                (8, Type::I64)
            } else if rem >= 4 {
                (4, Type::I32)
            } else if rem >= 2 {
                (2, Type::I16)
            } else {
                (1, Type::I8)
            };
            fields.push(FieldSlice {
                offset: pos,
                size: sz,
                ty,
            });
            pos += sz;
        }
    };

    for f in existing {
        if cur < f.offset {
            emit_gap(fields, cur, f.offset);
        }
        cur = cur.max(f.offset + f.size);
    }
    if cur < end {
        emit_gap(fields, cur, end);
    }
}

/// Phase 1: Decomposes constant-length `MemCopy` and `MemFill` instructions (`<= 128` bytes)
/// touching non-escaping `StackSlot`s into field-aligned scalar `Load`/`Store` sequences.
pub(super) fn scalarize_stack_memops(func: &mut Function) -> usize {
    let n_insts = func.insts.len();
    let n_blocks = func.blocks.len();
    let (mut is_candidate, _slot_block, slot_size, ptr_origin, has_any) = collect_ptr_origins(func);
    if !has_any {
        return 0;
    }

    let mut slot_fields: Vec<Vec<FieldSlice>> = vec![Vec::new(); n_insts];
    let mut pending_ops: Vec<PendingMemOp> = Vec::new();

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
                        let slice = FieldSlice {
                            offset: total_off as u32,
                            size: sz,
                            ty: node.ty,
                        };
                        if try_insert_field(&mut slot_fields[root], slice).is_err() {
                            is_candidate[root] = false;
                        }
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
                        let slice = FieldSlice {
                            offset: total_off as u32,
                            size: sz,
                            ty: st_ty,
                        };
                        if try_insert_field(&mut slot_fields[root], slice).is_err() {
                            is_candidate[root] = false;
                        }
                    }
                }
                Opcode::MemCopy => {
                    if !node.has_inline_imm1() {
                        let len_idx = (node.aux16 as u16) as usize;
                        if let Some((root, _)) = ptr_origin.get(len_idx).copied().flatten() {
                            is_candidate[root] = false;
                        }
                    }
                    let dst_ptr = Value(node.args[0]);
                    let src_ptr = Value(node.args[1]);
                    let d_orig = ptr_origin.get(dst_ptr.index()).copied().flatten();
                    let s_orig = ptr_origin.get(src_ptr.index()).copied().flatten();
                    if d_orig.is_none() && s_orig.is_none() {
                        continue;
                    }
                    let const_len = if node.has_inline_imm1() {
                        Some((node.aux16 as u16) as u64)
                    } else {
                        func.const_bits(Value(node.aux16 as u16 as u32))
                    };
                    let Some(len_u64) = const_len.filter(|&l| l <= MAX_SCALARIZE_MEMOP_BYTES as u64)
                    else {
                        if let Some((r, _)) = d_orig {
                            is_candidate[r] = false;
                        }
                        if let Some((r, _)) = s_orig {
                            is_candidate[r] = false;
                        }
                        continue;
                    };
                    if node.is_volatile() {
                        if let Some((r, _)) = d_orig {
                            is_candidate[r] = false;
                        }
                        if let Some((r, _)) = s_orig {
                            is_candidate[r] = false;
                        }
                        continue;
                    }
                    let len = len_u64 as u32;
                    let mut dst_slot = None;
                    if let Some((r, off)) = d_orig {
                        if off >= 0
                            && (off as u64) + (len as u64) <= (slot_size[r] as u64)
                            && (off as u64) + (len as u64) <= (i16::MAX as u64)
                        {
                            dst_slot = Some((r, off as u32));
                        } else {
                            is_candidate[r] = false;
                        }
                    }
                    let mut src_slot = None;
                    if let Some((r, off)) = s_orig {
                        if off >= 0
                            && (off as u64) + (len as u64) <= (slot_size[r] as u64)
                            && (off as u64) + (len as u64) <= (i16::MAX as u64)
                        {
                            src_slot = Some((r, off as u32));
                        } else {
                            is_candidate[r] = false;
                        }
                    }
                    if dst_slot.is_some() || src_slot.is_some() {
                        pending_ops.push(PendingMemOp {
                            block: b,
                            inst: inst_val,
                            kind: MemOpKind::Copy {
                                dst_ptr,
                                src_ptr,
                                dst_slot,
                                src_slot,
                                len,
                            },
                        });
                    }
                }
                Opcode::MemFill => {
                    if let Some((root, _)) =
                        ptr_origin.get(node.args[1] as usize).copied().flatten()
                    {
                        is_candidate[root] = false;
                    }
                    if !node.has_inline_imm1() {
                        let len_idx = (node.aux16 as u16) as usize;
                        if let Some((root, _)) = ptr_origin.get(len_idx).copied().flatten() {
                            is_candidate[root] = false;
                        }
                    }
                    let dst_ptr = Value(node.args[0]);
                    let byte_val = Value(node.args[1]);
                    let Some((r, off)) = ptr_origin.get(dst_ptr.index()).copied().flatten() else {
                        continue;
                    };
                    let const_len = if node.has_inline_imm1() {
                        Some((node.aux16 as u16) as u64)
                    } else {
                        func.const_bits(Value(node.aux16 as u16 as u32))
                    };
                    let Some(len_u64) = const_len.filter(|&l| l <= MAX_SCALARIZE_MEMOP_BYTES as u64)
                    else {
                        is_candidate[r] = false;
                        continue;
                    };
                    let len = len_u64 as u32;
                    if node.is_volatile()
                        || off < 0
                        || (off as u64) + (len as u64) > (slot_size[r] as u64)
                        || (off as u64) + (len as u64) > (i16::MAX as u64)
                    {
                        is_candidate[r] = false;
                        continue;
                    }
                    let const_byte = func.const_bits(byte_val).map(|bits| (bits & 0xFF) as u8);
                    pending_ops.push(PendingMemOp {
                        block: b,
                        inst: inst_val,
                        kind: MemOpKind::Fill {
                            dst_slot: (r, off as u32),
                            byte_val,
                            const_byte,
                            len,
                        },
                    });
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

    if pending_ops.is_empty() {
        return 0;
    }

    // Check boundary straddling and propagate field layouts across slot-to-slot `MemCopy` edges:
    let propagate_fields =
        |ops: &[PendingMemOp], is_cand: &mut [bool], fields: &mut [Vec<FieldSlice>]| {
            let mut changed = true;
            while changed {
                changed = false;
                for op in ops {
                    match op.kind {
                        MemOpKind::Copy {
                            dst_slot,
                            src_slot,
                            len,
                            ..
                        } => {
                            let d_ok = dst_slot.filter(|&(r, _)| is_cand[r]);
                            let s_ok = src_slot.filter(|&(r, _)| is_cand[r]);
                            if let Some((dr, doff)) = d_ok {
                                if has_boundary_straddle(&fields[dr], doff, len) {
                                    is_cand[dr] = false;
                                    changed = true;
                                    continue;
                                }
                            }
                            if let Some((sr, soff)) = s_ok {
                                if has_boundary_straddle(&fields[sr], soff, len) {
                                    is_cand[sr] = false;
                                    changed = true;
                                    continue;
                                }
                            }
                            if let (Some((dr, doff)), Some((sr, soff))) = (d_ok, s_ok) {
                                let src_snapshot: Vec<FieldSlice> = fields[sr]
                                    .iter()
                                    .copied()
                                    .filter(|f| f.offset >= soff && f.offset + f.size <= soff + len)
                                    .collect();
                                for f in src_snapshot {
                                    let proj = FieldSlice {
                                        offset: doff + (f.offset - soff),
                                        size: f.size,
                                        ty: f.ty,
                                    };
                                    match try_insert_field(&mut fields[dr], proj) {
                                        Ok(true) => changed = true,
                                        Ok(false) => {}
                                        Err(()) => {
                                            is_cand[dr] = false;
                                            is_cand[sr] = false;
                                            changed = true;
                                            break;
                                        }
                                    }
                                }
                                if !is_cand[dr] || !is_cand[sr] {
                                    continue;
                                }
                                let dst_snapshot: Vec<FieldSlice> = fields[dr]
                                    .iter()
                                    .copied()
                                    .filter(|f| f.offset >= doff && f.offset + f.size <= doff + len)
                                    .collect();
                                for f in dst_snapshot {
                                    let proj = FieldSlice {
                                        offset: soff + (f.offset - doff),
                                        size: f.size,
                                        ty: f.ty,
                                    };
                                    match try_insert_field(&mut fields[sr], proj) {
                                        Ok(true) => changed = true,
                                        Ok(false) => {}
                                        Err(()) => {
                                            is_cand[dr] = false;
                                            is_cand[sr] = false;
                                            changed = true;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        MemOpKind::Fill {
                            dst_slot: (dr, doff),
                            byte_val,
                            const_byte,
                            len,
                        } => {
                            if !is_cand[dr] {
                                continue;
                            }
                            if has_boundary_straddle(&fields[dr], doff, len) {
                                is_cand[dr] = false;
                                changed = true;
                                continue;
                            }
                            if let Some(b) = const_byte {
                                if b > 1
                                    && fields[dr].iter().any(|f| {
                                        f.offset >= doff
                                            && f.offset + f.size <= doff + len
                                            && f.ty == Type::I1
                                    })
                                {
                                    is_cand[dr] = false;
                                    changed = true;
                                }
                            } else {
                                // Dynamic byte fill: only scalarize when byte_val is I8 and covered
                                // fields are I8 or V128 (and small enough to tile as I8 if needed).
                                let ok_ty = func.value_type(byte_val) == Type::I8
                                    && len <= 16
                                    && fields[dr].iter().all(|f| {
                                        !(f.offset >= doff && f.offset + f.size <= doff + len)
                                            || matches!(f.ty, Type::I8 | Type::V128)
                                    });
                                if !ok_ty {
                                    is_cand[dr] = false;
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }
        };

    propagate_fields(&pending_ops, &mut is_candidate, &mut slot_fields);

    // Tile uncovered byte gaps within every surviving `MemCopy` / `MemFill` range:
    for op in &pending_ops {
        match op.kind {
            MemOpKind::Copy {
                dst_slot,
                src_slot,
                len,
                ..
            } => {
                let d_ok = dst_slot.filter(|&(r, _)| is_candidate[r]);
                let s_ok = src_slot.filter(|&(r, _)| is_candidate[r]);
                match (d_ok, s_ok) {
                    (Some((dr, doff)), Some((sr, soff))) => {
                        tile_uncovered_range(&mut slot_fields[sr], soff, len, false);
                        let src_tiles: Vec<FieldSlice> = slot_fields[sr]
                            .iter()
                            .copied()
                            .filter(|f| f.offset >= soff && f.offset + f.size <= soff + len)
                            .collect();
                        for f in src_tiles {
                            let proj = FieldSlice {
                                offset: doff + (f.offset - soff),
                                size: f.size,
                                ty: f.ty,
                            };
                            if try_insert_field(&mut slot_fields[dr], proj).is_err() {
                                is_candidate[dr] = false;
                                is_candidate[sr] = false;
                                break;
                            }
                        }
                    }
                    (Some((dr, doff)), None) => {
                        tile_uncovered_range(&mut slot_fields[dr], doff, len, false);
                    }
                    (None, Some((sr, soff))) => {
                        tile_uncovered_range(&mut slot_fields[sr], soff, len, false);
                    }
                    (None, None) => {}
                }
            }
            MemOpKind::Fill {
                dst_slot: (dr, doff),
                const_byte,
                len,
                ..
            } => {
                if is_candidate[dr] {
                    tile_uncovered_range(&mut slot_fields[dr], doff, len, const_byte.is_none());
                }
            }
        }
    }

    // Re-propagate once after tiling so chained copies stay 100% layout-consistent:
    propagate_fields(&pending_ops, &mut is_candidate, &mut slot_fields);

    // Collect surviving ops to rewrite:
    let active_ops: Vec<PendingMemOp> = pending_ops
        .into_iter()
        .filter(|op| match op.kind {
            MemOpKind::Copy {
                dst_slot, src_slot, ..
            } => {
                dst_slot.is_some_and(|(r, _)| is_candidate[r])
                    || src_slot.is_some_and(|(r, _)| is_candidate[r])
            }
            MemOpKind::Fill {
                dst_slot: (r, _), ..
            } => is_candidate[r],
        })
        .collect();

    if active_ops.is_empty() {
        return 0;
    }
    rewrite::rewrite_memops(func, &active_ops, &is_candidate, &slot_fields)
}
