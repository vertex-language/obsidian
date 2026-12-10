//! Intra-block Memory Optimizations:
//! - **Store-to-Load Forwarding** (`store %p, %v, off` -> `load %p, off` replaced with `%v`)
//! - **Redundant Load Elimination (RLE)** (`load %p, off` -> duplicate `load %p, off` reused)
//! - **Dead Store Elimination (DSE)** (overwritten `store %p, %v1, off` killed before `store %p, %v2, off`)

use alloc::vec;
use alloc::vec::Vec;
use obsidian_ir::{Function, Opcode, Type, Value};

use crate::{apply_value_substitutions, kill_inst, prune_tombstones};

#[derive(Copy, Clone)]
struct MemEntry {
    base: Value,
    offset: i32,
    size: i32,
    ty: Type,
    val: Value,
    /// `Some(store_inst)` if this entry originated from a store not yet observed by any load.
    unobserved_store: Option<Value>,
    is_stack_slot: bool,
}

fn type_byte_size(ty: Type) -> i32 {
    match ty {
        Type::I1 | Type::I8 => 1,
        Type::I16 | Type::F16 | Type::Bf16 => 2,
        Type::I32 | Type::F32 | Type::V32 => 4,
        Type::I64 | Type::F64 | Type::V64 | Type::Ptr => 8,
        Type::I128 | Type::V128 => 16,
        Type::Void | Type::Handle => 0,
    }
}

/// Resolves constant-offset `PtrAdd` chains back to `(root_base, total_offset)`.
fn resolve_base_offset(func: &Function, mut ptr: Value, offset: i16) -> (Value, i32) {
    let mut total = offset as i32;
    let mut hops = 0u8;
    while hops < 8 && ptr.index() < func.insts.len() {
        let node = func.insts[ptr.index()];
        if node.op == Opcode::PtrAdd {
            let delta = if node.has_inline_imm1() {
                Some(node.inline_imm1())
            } else {
                func.const_bits(Value(node.args[1])).and_then(|b| {
                    let s = b as i64;
                    if s >= (i32::MIN as i64) && s <= (i32::MAX as i64) {
                        Some(s as i32)
                    } else {
                        None
                    }
                })
            };
            if let Some(d) = delta {
                if let Some(next_total) = total.checked_add(d) {
                    total = next_total;
                    ptr = Value(node.args[0]);
                    hops += 1;
                    continue;
                }
            }
        }
        break;
    }
    (ptr, total)
}

#[inline]
fn ranges_overlap(off1: i32, sz1: i32, off2: i32, sz2: i32) -> bool {
    off1 < off2.saturating_add(sz2) && off2 < off1.saturating_add(sz1)
}

/// Runs intra-block Store-to-Load Forwarding, Redundant Load Elimination, and Dead Store Elimination.
/// Returns the number of loads/stores eliminated.
pub fn optimize_memory_ops(func: &mut Function) -> usize {
    let num_insts = func.insts.len();
    if num_insts == 0 {
        return 0;
    }

    let mut subst: Vec<Option<Value>> = vec![None; num_insts];
    let mut eliminated = 0usize;
    let mut has_changes = false;

    for b in 0..func.blocks.len() {
        let insts = func.blocks[b].insts.clone();
        let mut known: Vec<MemEntry> = Vec::new();

        for inst_val in insts {
            let idx = inst_val.index();
            let node = func.insts[idx];
            match node.op {
                Opcode::Tombstone => {}

                Opcode::Store => {
                    if node.has_inline_imm1() {
                        known.clear();
                        continue;
                    }
                    let ptr = Value(node.args[0]);
                    let val = Value(node.args[1]);
                    let (base, eff_off) = resolve_base_offset(func, ptr, node.aux16);
                    let ty = func.value_type(val);
                    let size = type_byte_size(ty);
                    if size == 0 {
                        known.clear();
                        continue;
                    }
                    let is_slot = func.insts[base.index()].op == Opcode::StackSlot;

                    // Dead Store Elimination: if an identical `(base, eff_off, size)` store was
                    // never read before this overwrite, eliminate the earlier dead store!
                    if let Some(pos) = known.iter().position(|e| {
                        e.base == base
                            && e.offset == eff_off
                            && e.size == size
                            && e.unobserved_store.is_some()
                    }) {
                        if let Some(dead_store) = known[pos].unobserved_store {
                            kill_inst(func, dead_store);
                            eliminated += 1;
                            has_changes = true;
                        }
                        known.swap_remove(pos);
                    }

                    // Invalidate any potentially aliasing entries:
                    if is_slot {
                        // A StackSlot store can only alias entries on the SAME StackSlot
                        // or entries on unknown (non-StackSlot) pointers:
                        known.retain(|e| {
                            if e.is_stack_slot {
                                e.base != base || !ranges_overlap(e.offset, e.size, eff_off, size)
                            } else {
                                false
                            }
                        });
                    } else {
                        // Unknown pointer store may alias anything:
                        known.clear();
                    }

                    known.push(MemEntry {
                        base,
                        offset: eff_off,
                        size,
                        ty,
                        val,
                        unobserved_store: Some(inst_val),
                        is_stack_slot: is_slot,
                    });
                }

                Opcode::Load => {
                    let ptr = Value(node.args[0]);
                    let (base, eff_off) = resolve_base_offset(func, ptr, node.aux16);
                    let ty = node.ty;
                    let size = type_byte_size(ty);
                    if size == 0 {
                        continue;
                    }
                    let is_slot = func.insts[base.index()].op == Opcode::StackSlot;

                    // Store-to-Load Forwarding or Redundant Load Elimination:
                    if let Some(entry) = known
                        .iter()
                        .find(|e| e.base == base && e.offset == eff_off && e.ty == ty)
                    {
                        subst[idx] = Some(entry.val);
                        kill_inst(func, inst_val);
                        eliminated += 1;
                        has_changes = true;
                        continue;
                    }

                    // Mark any potentially aliasing unobserved stores as observed (not dead!):
                    for e in &mut known {
                        let may_alias = if is_slot && e.is_stack_slot {
                            e.base == base && ranges_overlap(e.offset, e.size, eff_off, size)
                        } else {
                            true
                        };
                        if may_alias {
                            e.unobserved_store = None;
                        }
                    }

                    known.push(MemEntry {
                        base,
                        offset: eff_off,
                        size,
                        ty,
                        val: inst_val,
                        unobserved_store: None,
                        is_stack_slot: is_slot,
                    });
                }

                Opcode::LoadExt => {
                    // Conservatively mark all unobserved stores as observed:
                    for e in &mut known {
                        e.unobserved_store = None;
                    }
                }

                Opcode::Call
                | Opcode::CallIndirect
                | Opcode::CallUnwind
                | Opcode::ResumeUnwind
                | Opcode::TailCall
                | Opcode::TailCallIndirect
                | Opcode::MemCopy
                | Opcode::MemFill
                | Opcode::AtomicLoad
                | Opcode::AtomicStore
                | Opcode::AtomicRmw
                | Opcode::AtomicCas
                | Opcode::MemFence
                | Opcode::Gpu
                | Opcode::TargetIntrinsic
                | Opcode::VaStart
                | Opcode::VaArg => {
                    known.clear();
                }

                _ => {}
            }
        }
    }

    if has_changes {
        apply_value_substitutions(func, &subst);
        prune_tombstones(func);
    }
    eliminated
}
