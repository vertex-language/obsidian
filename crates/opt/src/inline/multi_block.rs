//! Multi-block CFG callee inlining with caller basic-block splitting.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use obsidian_ir::{
    Block, BlockData, BrIfTarget, BrTableData, Function, InstNode, Opcode, SourceLoc, Type, Value,
};

use super::remap_non_terminator_node;

/// Splices `callee` in at the end of block `call_bb_idx`, whose instructions after the call are
/// `tail_insts`. Returns the values that replace the call's results, one per type in
/// `call_ret_tys` (the parameters of the continuation block).
#[allow(clippy::too_many_arguments)]
pub(super) fn inline_multi_block_callee(
    caller: &mut Function,
    call_bb_idx: usize,
    callee: &Function,
    call_args: &[Value],
    call_ret_tys: &[Type],
    tail_insts: Vec<Value>,
    hoisted_slots: &mut Vec<Value>,
    cont_counter: usize,
) -> Vec<Value> {
    // 1. Create the continuation block holding everything after the call site:
    let cont_bb = Block(caller.blocks.len() as u32);
    let cont_name = format!("{}_inl_cont_{}", caller.blocks[call_bb_idx].name, cont_counter);
    let mut cont_params = Vec::with_capacity(call_ret_tys.len());
    for (i, &ty) in call_ret_tys.iter().enumerate() {
        cont_params.push(Value(caller.insts.len() as u32));
        caller.insts.push(InstNode {
            op: Opcode::BlockParam,
            ty,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: i as i16,
            args: [cont_bb.0, i as u32],
        });
        if !caller.locs.is_empty() {
            caller.locs.push(SourceLoc::NONE);
        }
    }
    let cont_rets = cont_params.clone();
    caller.blocks.push(BlockData {
        name: cont_name,
        params: cont_params,
        insts: tail_insts,
        unroll_hint: 0,
    });

    // 2. Map callee blocks to caller blocks (`callee bb0 -> call_bb_idx`; `bb1.. -> fresh blocks`).
    //    An entry block the callee branches back to needs a block of its own, with parameters:
    let mut val_map: Vec<Value> = vec![Value::NONE; callee.insts.len()];
    let entry_is_target = branches_to_entry(callee);
    let mut bb_map: Vec<Block> = Vec::with_capacity(callee.blocks.len());
    if !entry_is_target {
        for (&param_val, &arg_val) in callee.blocks[0].params.iter().zip(call_args.iter()) {
            val_map[param_val.index()] = arg_val;
        }
        bb_map.push(Block(call_bb_idx as u32));
    }

    for cb in bb_map.len()..callee.blocks.len() {
        let new_bb = Block(caller.blocks.len() as u32);
        let c_block = &callee.blocks[cb];
        let mut new_params = Vec::with_capacity(c_block.params.len());
        for (p_idx, &old_p) in c_block.params.iter().enumerate() {
            let new_p = Value(caller.insts.len() as u32);
            let old_node = callee.insts[old_p.index()];
            caller.insts.push(InstNode {
                op: Opcode::BlockParam,
                ty: old_node.ty,
                subop: 0,
                flags: 0,
                use_count: 0,
                aux16: p_idx as i16,
                args: [new_bb.0, p_idx as u32],
            });
            if !caller.locs.is_empty() {
                caller.locs.push(SourceLoc::NONE);
            }
            val_map[old_p.index()] = new_p;
            new_params.push(new_p);
        }
        caller.blocks.push(BlockData {
            name: format!("{}_inl_{}_{}", callee.name, cont_counter, c_block.name),
            params: new_params,
            insts: Vec::with_capacity(c_block.insts.len()),
            unroll_hint: c_block.unroll_hint,
        });
        bb_map.push(new_bb);
    }
    if entry_is_target {
        let list_idx = caller.value_lists.len() as u32;
        caller.value_lists.push(call_args.to_vec());
        let br = Value(caller.insts.len() as u32);
        caller.insts.push(InstNode {
            op: Opcode::Br,
            ty: Type::Void,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [bb_map[0].0, list_idx],
        });
        if !caller.locs.is_empty() {
            caller.locs.push(SourceLoc::NONE);
        }
        caller.blocks[call_bb_idx].insts.push(br);
    }

    // 3. Pass 1: Pre-allocate Value IDs in `caller.insts` for every live callee instruction
    //    so forward/cross-block SSA references resolve in Pass 2 regardless of block order:
    for (cb, c_block) in callee.blocks.iter().enumerate() {
        let dst_bb = bb_map[cb].index();
        for &c_val in &c_block.insts {
            let c_node = callee.insts[c_val.index()];
            if c_node.op == Opcode::Tombstone || c_node.op == Opcode::ResultProj {
                continue;
            }
            let new_val = Value(caller.insts.len() as u32);
            caller.insts.push(InstNode::TOMBSTONE);
            if !caller.locs.is_empty() {
                let loc = callee.locs.get(c_val.index()).copied().unwrap_or(SourceLoc::NONE);
                caller.locs.push(loc);
            }
            val_map[c_val.index()] = new_val;

            for c_proj in callee.extra_result_values(c_val) {
                let proj_val = Value(caller.insts.len() as u32);
                caller.insts.push(InstNode::TOMBSTONE);
                if !caller.locs.is_empty() {
                    let loc = callee.locs.get(c_val.index()).copied().unwrap_or(SourceLoc::NONE);
                    caller.locs.push(loc);
                }
                val_map[c_proj.index()] = proj_val;
            }

            if c_node.op == Opcode::StackSlot {
                hoisted_slots.push(new_val);
            } else {
                caller.blocks[dst_bb].insts.push(new_val);
            }
        }
    }

    // 4. Pass 2: Populate every pre-allocated instruction with remapped operands, side-tables,
    //    block targets, and rewrite `Opcode::Ret` into `Opcode::Br cont_bb(ret_val?)`:
    let map_val = |v: Value, map: &[Value]| -> Value {
        let m = map[v.index()];
        if m == Value::NONE { v } else { m }
    };

    for c_block in &callee.blocks {
        for &c_val in &c_block.insts {
            let c_node = callee.insts[c_val.index()];
            if c_node.op == Opcode::Tombstone || c_node.op == Opcode::ResultProj {
                continue;
            }
            let new_val = val_map[c_val.index()];
            let mut node = c_node;
            node.use_count = 0;

            match node.op {
                Opcode::Ret => {
                    let old_ret_vals = &callee.value_lists[c_node.args[0] as usize];
                    let br_args: Vec<Value> = old_ret_vals
                        .iter()
                        .take(call_ret_tys.len())
                        .map(|&rv| map_val(rv, &val_map))
                        .collect();
                    let list_idx = caller.value_lists.len() as u32;
                    caller.value_lists.push(br_args);
                    node = InstNode {
                        op: Opcode::Br,
                        ty: Type::Void,
                        subop: 0,
                        flags: 0,
                        use_count: 0,
                        aux16: 0,
                        args: [cont_bb.0, list_idx],
                    };
                }
                Opcode::Br => {
                    let new_target = bb_map[c_node.args[0] as usize];
                    let remapped_args: Vec<Value> = callee.value_lists[c_node.args[1] as usize]
                        .iter()
                        .map(|&v| map_val(v, &val_map))
                        .collect();
                    let list_idx = caller.value_lists.len() as u32;
                    caller.value_lists.push(remapped_args);
                    node.args = [new_target.0, list_idx];
                }
                Opcode::BrIf => {
                    let old_t = &callee.br_if_targets[c_node.args[1] as usize];
                    let new_t = BrIfTarget {
                        then_bb: bb_map[old_t.then_bb.index()],
                        then_args: old_t.then_args.iter().map(|&v| map_val(v, &val_map)).collect(),
                        else_bb: bb_map[old_t.else_bb.index()],
                        else_args: old_t.else_args.iter().map(|&v| map_val(v, &val_map)).collect(),
                    };
                    let t_idx = caller.br_if_targets.len() as u32;
                    caller.br_if_targets.push(new_t);
                    node.args = [map_val(Value(c_node.args[0]), &val_map).0, t_idx];
                }
                Opcode::BrTable => {
                    let old_tbl = &callee.br_tables[c_node.args[1] as usize];
                    let new_tbl = BrTableData {
                        default_bb: bb_map[old_tbl.default_bb.index()],
                        cases: old_tbl
                            .cases
                            .iter()
                            .map(|&(k, bb)| (k, bb_map[bb.index()]))
                            .collect(),
                    };
                    let tbl_idx = caller.br_tables.len() as u32;
                    caller.br_tables.push(new_tbl);
                    node.args = [map_val(Value(c_node.args[0]), &val_map).0, tbl_idx];
                }
                _ => {
                    remap_non_terminator_node(caller, callee, &mut node, &val_map);
                }
            }

            caller.insts[new_val.index()] = node;
            for c_proj in callee.extra_result_values(c_val) {
                let orig_proj = callee.insts[c_proj.index()];
                caller.insts[val_map[c_proj.index()].index()] = InstNode {
                    op: Opcode::ResultProj,
                    ty: orig_proj.ty,
                    subop: orig_proj.subop,
                    flags: 0,
                    use_count: 0,
                    aux16: 0,
                    args: [new_val.0, orig_proj.args[1]],
                };
            }
        }
    }

    cont_rets
}

/// Whether any branch of `f` goes back to its entry block.
fn branches_to_entry(f: &Function) -> bool {
    (0..f.blocks.len()).any(|b| crate::cfg::block_successors(f, b).contains(&0))
}
