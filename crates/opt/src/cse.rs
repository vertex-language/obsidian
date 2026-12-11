//! Dominator-Tree-Scoped Common Subexpression Elimination (CSE / GVN).

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;
use obsidian_ir::{Function, IntCC, Opcode, Type, Value};

use crate::cfg::DomTree;
use crate::{apply_value_substitutions, has_side_effects, kill_inst, prune_tombstones};

#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd)]
struct ExprKey {
    op: u8,
    ty: u8,
    subop: u8,
    flags: u8,
    /// A third operand's value (after substitution), else the raw `aux16`.
    aux: u32,
    arg0: u32,
    arg1: u32,
}

/// Eliminates redundant pure computations dominated by an identical computation.
/// Returns the number of instructions eliminated.
pub fn eliminate_common_subexprs(func: &mut Function) -> usize {
    if func.blocks.is_empty() {
        return 0;
    }

    let dom = DomTree::compute(func);
    let mut table: BTreeMap<ExprKey, Value> = BTreeMap::new();
    let mut subst: Vec<Option<Value>> = vec![None; func.insts.len()];
    let mut eliminated = 0usize;

    visit_dom_block(func, 0, &dom, &mut table, &mut subst, &mut eliminated);

    if eliminated > 0 {
        apply_value_substitutions(func, &subst);
        prune_tombstones(func);
    }
    eliminated
}

fn visit_dom_block(
    func: &mut Function,
    b: usize,
    dom: &DomTree,
    table: &mut BTreeMap<ExprKey, Value>,
    subst: &mut [Option<Value>],
    eliminated: &mut usize,
) {
    let mut inserted_keys: Vec<ExprKey> = Vec::new();
    let insts: Vec<Value> = func.blocks[b].insts.clone();

    for inst_val in insts {
        let idx = inst_val.index();
        let node = func.insts[idx];
        if has_side_effects(node.op) || node.has_second_result() {
            continue;
        }
        // Don't deduplicate `Const` across blocks — constants rematerialize cheaply in codegen
        // and keeping them local avoids extending live ranges across calls!
        if node.op == Opcode::Const {
            continue;
        }

        let Some(key) = make_expr_key(func, &node, subst) else {
            continue;
        };

        if let Some(&existing) = table.get(&key) {
            subst[idx] = Some(existing);
            kill_inst(func, inst_val);
            *eliminated += 1;
        } else {
            table.insert(key, inst_val);
            inserted_keys.push(key);
        }
    }

    for &child in &dom.children[b] {
        visit_dom_block(func, child, dom, table, subst, eliminated);
    }

    for key in inserted_keys {
        table.remove(&key);
    }
}

fn resolve_subst(mut v: u32, subst: &[Option<Value>]) -> u32 {
    let mut hops = 0;
    while hops < 16 {
        if let Some(Some(next)) = subst.get(v as usize) {
            if next.0 == v {
                break;
            }
            v = next.0;
            hops += 1;
        } else {
            break;
        }
    }
    v
}

fn make_expr_key(func: &Function, node: &obsidian_ir::InstNode, subst: &[Option<Value>]) -> Option<ExprKey> {
    if node.ty == Type::Void {
        return None;
    }
    let mut arg0 = node.args[0];
    let mut arg1 = node.args[1];
    let aux = if node.has_aux_value() {
        resolve_subst(func.aux_value(node).0, subst)
    } else {
        node.aux16 as u16 as u32
    };

    match node.op {
        Opcode::PtrSym => {
            // `args[0]` is `Sym`, `args[1]` is offset — do not substitute as SSA Value!
        }
        Opcode::Select => {
            arg0 = resolve_subst(arg0, subst);
            arg1 = resolve_subst(arg1, subst);
        }
        Opcode::Neg
        | Opcode::Not
        | Opcode::Abs
        | Opcode::Clz
        | Opcode::Ctz
        | Opcode::Popcnt
        | Opcode::ByteSwap
        | Opcode::BitReverse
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
        | Opcode::FNearest => {
            arg0 = resolve_subst(arg0, subst);
            arg1 = 0;
        }
        _ => {
            arg0 = resolve_subst(arg0, subst);
            if !node.has_inline_imm1() {
                arg1 = resolve_subst(arg1, subst);
                let is_commutative = matches!(
                    node.op,
                    Opcode::Add
                        | Opcode::Mul
                        | Opcode::And
                        | Opcode::Or
                        | Opcode::Xor
                        | Opcode::FAdd
                        | Opcode::FMul
                        | Opcode::FMin
                        | Opcode::FMax
                ) || (node.op == Opcode::ICmp
                    && matches!(IntCC::from_raw(node.subop), Some(IntCC::Eq | IntCC::Ne)));
                if is_commutative && arg0 > arg1 {
                    core::mem::swap(&mut arg0, &mut arg1);
                }
            }
        }
    }

    Some(ExprKey {
        op: node.op as u8,
        ty: node.ty as u8,
        subop: node.subop,
        flags: node.flags,
        aux,
        arg0,
        arg1,
    })
}
