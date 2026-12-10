//! Field-aligned scalar load/store emission and block rewriting for SROA stack memops.

use alloc::vec::Vec;
use obsidian_ir::{
    Function, InstFlags, InstNode, Opcode, SimdLane, SourceLoc, Type, Value,
};

use crate::{kill_inst, prune_tombstones};
use super::super::FieldSlice;
use super::{MemOpKind, PendingMemOp};

pub(super) fn rewrite_memops(
    func: &mut Function,
    active_ops: &[PendingMemOp],
    is_candidate: &[bool],
    slot_fields: &[Vec<FieldSlice>],
) -> usize {
    let n_blocks = func.blocks.len();
    // Guard against Value index overflow:
    let estimated_new = active_ops.len() * 48;
    if func.insts.len() + estimated_new >= (u16::MAX as usize - 128) {
        return 0;
    }

    // Build replacement instruction sequences keyed by original `inst: Value`:
    let mut replacements: Vec<(usize, Value, Vec<Value>)> = Vec::with_capacity(active_ops.len());
    let has_locs = !func.locs.is_empty();

    let push_inst = |func: &mut Function, node: InstNode, loc: SourceLoc| -> Value {
        let v = Value(func.insts.len() as u32);
        func.insts.push(node);
        if has_locs {
            func.locs.push(loc);
        }
        v
    };

    for op in active_ops {
        let loc = if has_locs {
            func.locs.get(op.inst.index()).copied().unwrap_or(SourceLoc::NONE)
        } else {
            SourceLoc::NONE
        };
        let mut seq: Vec<Value> = Vec::new();
        match op.kind {
            MemOpKind::Copy {
                dst_ptr,
                src_ptr,
                dst_slot,
                src_slot,
                len,
            } => {
                let d_ok = dst_slot.filter(|&(r, _)| is_candidate[r]);
                let s_ok = src_slot.filter(|&(r, _)| is_candidate[r]);
                let (ref_root, ref_off) = s_ok.or(d_ok).unwrap();
                let mut slices: Vec<(u32, Type)> = slot_fields[ref_root]
                    .iter()
                    .filter(|f| f.offset >= ref_off && f.offset + f.size <= ref_off + len)
                    .map(|f| (f.offset - ref_off, f.ty))
                    .collect();
                slices.sort_by_key(|&(rel, _)| rel);

                // Phase A: Load all slices first (overlap-safe even when dst & src alias same slot!):
                let mut loaded: Vec<(u32, Type, Value)> = Vec::with_capacity(slices.len());
                for &(rel, ty) in &slices {
                    let (base_ptr, off) = if let Some((sr, soff)) = s_ok {
                        (Value(sr as u32), (soff + rel) as i16)
                    } else {
                        (src_ptr, rel as i16)
                    };
                    let ld = push_inst(
                        func,
                        InstNode {
                            op: Opcode::Load,
                            ty,
                            subop: 0,
                            flags: 0,
                            use_count: 1,
                            aux16: off,
                            args: [base_ptr.0, 0],
                        },
                        loc,
                    );
                    seq.push(ld);
                    loaded.push((rel, ty, ld));
                }

                // Phase B: Store all loaded values to destination slices:
                for (rel, ty, val) in loaded {
                    let (base_ptr, off) = if let Some((dr, doff)) = d_ok {
                        (Value(dr as u32), (doff + rel) as i16)
                    } else {
                        (dst_ptr, rel as i16)
                    };
                    let st = push_inst(
                        func,
                        InstNode {
                            op: Opcode::Store,
                            ty,
                            subop: 0,
                            flags: 0,
                            use_count: 0,
                            aux16: off,
                            args: [base_ptr.0, val.0],
                        },
                        loc,
                    );
                    seq.push(st);
                }
            }
            MemOpKind::Fill {
                dst_slot: (dr, doff),
                byte_val,
                const_byte,
                len,
            } => {
                let mut slices: Vec<FieldSlice> = slot_fields[dr]
                    .iter()
                    .copied()
                    .filter(|f| f.offset >= doff && f.offset + f.size <= doff + len)
                    .collect();
                slices.sort_by_key(|f| f.offset);

                for f in slices {
                    let fill_val = if let Some(b) = const_byte {
                        emit_fill_const(func, &mut seq, f.ty, b, loc, has_locs)
                    } else if f.ty == Type::V128 {
                        let sp = push_inst(
                            func,
                            InstNode {
                                op: Opcode::V128Splat,
                                ty: Type::V128,
                                subop: SimdLane::I8x16 as u8,
                                flags: 0,
                                use_count: 1,
                                aux16: 0,
                                args: [byte_val.0, 0],
                            },
                            loc,
                        );
                        seq.push(sp);
                        sp
                    } else {
                        byte_val
                    };
                    let st = push_inst(
                        func,
                        InstNode {
                            op: Opcode::Store,
                            ty: f.ty,
                            subop: 0,
                            flags: 0,
                            use_count: 0,
                            aux16: f.offset as i16,
                            args: [dr as u32, fill_val.0],
                        },
                        loc,
                    );
                    seq.push(st);
                }
            }
        }
        kill_inst(func, op.inst);
        replacements.push((op.block, op.inst, seq));
    }

    // Splice replacement instruction sequences into each affected block in order:
    for b in 0..n_blocks {
        if !replacements.iter().any(|&(rb, _, _)| rb == b) {
            continue;
        }
        let old_insts = core::mem::take(&mut func.blocks[b].insts);
        let mut new_insts = Vec::with_capacity(old_insts.len() + 16);
        for v in old_insts {
            if let Some((_, _, seq)) = replacements.iter().find(|&&(rb, orig, _)| rb == b && orig == v)
            {
                new_insts.extend(seq.iter().copied());
            } else {
                new_insts.push(v);
            }
        }
        func.blocks[b].insts = new_insts;
    }

    prune_tombstones(func);
    replacements.len()
}

/// Emits a typed constant filling all bytes of `ty` with repeated byte `b`, appending the created
/// instruction(s) to `seq` and returning the resulting `Value`.
fn emit_fill_const(
    func: &mut Function,
    seq: &mut Vec<Value>,
    ty: Type,
    b: u8,
    loc: SourceLoc,
    has_locs: bool,
) -> Value {
    let push_node = |func: &mut Function, node: InstNode| -> Value {
        let v = Value(func.insts.len() as u32);
        func.insts.push(node);
        if has_locs {
            func.locs.push(loc);
        }
        v
    };

    if ty == Type::V128 {
        let byte_c = push_node(
            func,
            InstNode {
                op: Opcode::Const,
                ty: Type::I8,
                subop: 0,
                flags: 0,
                use_count: 1,
                aux16: 0,
                args: [(b as i8) as i32 as u32, 0],
            },
        );
        seq.push(byte_c);
        let splat = push_node(
            func,
            InstNode {
                op: Opcode::V128Splat,
                ty: Type::V128,
                subop: SimdLane::I8x16 as u8,
                flags: 0,
                use_count: 1,
                aux16: 0,
                args: [byte_c.0, 0],
            },
        );
        seq.push(splat);
        return splat;
    }

    if ty == Type::I128 {
        let bits = u128::from_le_bytes([b; 16]);
        let signed = bits as i128;
        let node = if signed >= (i32::MIN as i128) && signed <= (i32::MAX as i128) {
            InstNode {
                op: Opcode::Const,
                ty: Type::I128,
                subop: 0,
                flags: 0,
                use_count: 1,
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
                use_count: 1,
                aux16: 0,
                args: [pool_idx, 0],
            }
        };
        let v = push_node(func, node);
        seq.push(v);
        return v;
    }

    let bits: u64 = match ty {
        Type::I1 => u64::from(b != 0),
        Type::I8 => u64::from(b),
        Type::I16 | Type::F16 | Type::Bf16 => u64::from(u16::from_le_bytes([b; 2])),
        Type::I32 | Type::F32 | Type::V32 => u64::from(u32::from_le_bytes([b; 4])),
        Type::I64 | Type::F64 | Type::V64 | Type::Ptr => u64::from_le_bytes([b; 8]),
        Type::I128 | Type::V128 | Type::Void | Type::Handle => 0,
    };

    let node = if matches!(ty, Type::F32 | Type::F16 | Type::Bf16) {
        InstNode {
            op: Opcode::Const,
            ty,
            subop: 0,
            flags: 0,
            use_count: 1,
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
                use_count: 1,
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
                use_count: 1,
                aux16: 0,
                args: [pool_idx, 0],
            }
        }
    };
    let v = push_node(func, node);
    seq.push(v);
    v
}

