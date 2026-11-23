//! Per-opcode operand count, type legality, and side-table verification.

use super::*;

pub(super) fn check_instruction(
    func: &Function,
    module: Option<&Module>,
    bb: Block,
    inst_val: Value,
    node: &InstNode,
    errors: &mut Vec<VerifyError>,
) {
    let val_ty = |v: Value| -> Option<Type> { func.insts.get(v.index()).map(|n| n.ty) };

    match node.op {
        Opcode::Const => {
            if (node.flags & InstFlags::CONST_POOL64) != 0
                && (node.args[0] as usize) >= func.const_pool.len()
            {
                errors.push(VerifyError::func_err(
                    func,
                    Some(bb),
                    Some(inst_val),
                    format!(
                        "CONST_POOL64 index {} out of bounds (const_pool.len() == {})",
                        node.args[0],
                        func.const_pool.len()
                    ),
                ));
            }
        }
        Opcode::PtrSym => {
            if node.ty != Type::Ptr {
                errors.push(VerifyError::func_err(
                    func,
                    Some(bb),
                    Some(inst_val),
                    format!("PtrSym must have Type::Ptr, got {:?}", node.ty),
                ));
            }
            if let Some(m) = module {
                if (node.args[0] as usize) >= m.symbols.len() {
                    errors.push(VerifyError::func_err(
                        func,
                        Some(bb),
                        Some(inst_val),
                        format!(
                            "PtrSym references out-of-bounds Sym({}) (symbols.len() == {})",
                            node.args[0],
                            m.symbols.len()
                        ),
                    ));
                }
            }
        }
        Opcode::StackSlot => {
            if node.ty != Type::Ptr {
                errors.push(VerifyError::func_err(
                    func,
                    Some(bb),
                    Some(inst_val),
                    format!("StackSlot must have Type::Ptr, got {:?}", node.ty),
                ));
            }
        }
        Opcode::PtrAdd => {
            if node.ty != Type::Ptr {
                errors.push(VerifyError::func_err(
                    func,
                    Some(bb),
                    Some(inst_val),
                    format!("PtrAdd must have Type::Ptr, got {:?}", node.ty),
                ));
            }
            if let Some(t0) = val_ty(Value(node.args[0])) {
                if t0 != Type::Ptr {
                    errors.push(VerifyError::func_err(
                        func,
                        Some(bb),
                        Some(inst_val),
                        format!("PtrAdd base must be Type::Ptr, got {:?}", t0),
                    ));
                }
            }
        }
        Opcode::Load | Opcode::LoadExt | Opcode::AtomicLoad => {
            if let Some(t0) = val_ty(Value(node.args[0])) {
                if t0 != Type::Ptr {
                    errors.push(VerifyError::func_err(
                        func,
                        Some(bb),
                        Some(inst_val),
                        format!("{:?} address operand must be Type::Ptr, got {:?}", node.op, t0),
                    ));
                }
            }
        }
        Opcode::Store | Opcode::AtomicStore => {
            if let Some(t0) = val_ty(Value(node.args[0])) {
                if t0 != Type::Ptr {
                    errors.push(VerifyError::func_err(
                        func,
                        Some(bb),
                        Some(inst_val),
                        format!("{:?} address operand must be Type::Ptr, got {:?}", node.op, t0),
                    ));
                }
            }
        }
        Opcode::ICmp => {
            if node.ty != Type::I1 {
                errors.push(VerifyError::func_err(
                    func,
                    Some(bb),
                    Some(inst_val),
                    format!("ICmp result must be Type::I1, got {:?}", node.ty),
                ));
            }
            if !node.has_inline_imm1() {
                if let (Some(t0), Some(t1)) = (val_ty(Value(node.args[0])), val_ty(Value(node.args[1])))
                {
                    if t0 != t1 {
                        errors.push(VerifyError::func_err(
                            func,
                            Some(bb),
                            Some(inst_val),
                            format!("ICmp operand type mismatch: {:?} vs {:?}", t0, t1),
                        ));
                    }
                }
            }
        }
        Opcode::FCmp => {
            if node.ty != Type::I1 {
                errors.push(VerifyError::func_err(
                    func,
                    Some(bb),
                    Some(inst_val),
                    format!("FCmp result must be Type::I1, got {:?}", node.ty),
                ));
            }
            if let (Some(t0), Some(t1)) = (val_ty(Value(node.args[0])), val_ty(Value(node.args[1]))) {
                if !t0.is_float() || t0 != t1 {
                    errors.push(VerifyError::func_err(
                        func,
                        Some(bb),
                        Some(inst_val),
                        format!("FCmp requires matching float operands, got {:?} vs {:?}", t0, t1),
                    ));
                }
            }
        }
        Opcode::Select => {
            let cond = Value(node.aux16 as u16 as u32);
            if let Some(ct) = val_ty(cond) {
                if ct != Type::I1 {
                    errors.push(VerifyError::func_err(
                        func,
                        Some(bb),
                        Some(inst_val),
                        format!("Select condition must be Type::I1, got {:?}", ct),
                    ));
                }
            }
            if let (Some(t0), Some(t1)) = (val_ty(Value(node.args[0])), val_ty(Value(node.args[1]))) {
                if t0 != node.ty || t1 != node.ty {
                    errors.push(VerifyError::func_err(
                        func,
                        Some(bb),
                        Some(inst_val),
                        format!(
                            "Select arms ({:?}, {:?}) must match result type {:?}",
                            t0, t1, node.ty
                        ),
                    ));
                }
            }
        }
        Opcode::Call | Opcode::TailCall => {
            if (node.args[1] as usize) >= func.value_lists.len() {
                errors.push(VerifyError::func_err(
                    func,
                    Some(bb),
                    Some(inst_val),
                    format!(
                        "{:?} arg list index {} out of bounds (value_lists.len() == {})",
                        node.op,
                        node.args[1],
                        func.value_lists.len()
                    ),
                ));
            }
            if let Some(m) = module {
                let sym = Sym(node.args[0]);
                match m.symbols.get(sym.index()) {
                    None => {
                        errors.push(VerifyError::func_err(
                            func,
                            Some(bb),
                            Some(inst_val),
                            format!("{:?} targets out-of-bounds Sym({})", node.op, sym.0),
                        ));
                    }
                    Some((_, SymKind::Function(_) | SymKind::ExternFn(_))) => {}
                    Some((name, other)) => {
                        errors.push(VerifyError::func_err(
                            func,
                            Some(bb),
                            Some(inst_val),
                            format!(
                                "{:?} target @{} is {:?}, expected Function or ExternFn",
                                node.op, name, other
                            ),
                        ));
                    }
                }
            }
        }
        Opcode::CallIndirect | Opcode::TailCallIndirect => {
            if let Some(t0) = val_ty(Value(node.args[0])) {
                if t0 != Type::Ptr {
                    errors.push(VerifyError::func_err(
                        func,
                        Some(bb),
                        Some(inst_val),
                        format!("{:?} callee must be Type::Ptr, got {:?}", node.op, t0),
                    ));
                }
            }
            if (node.args[1] as usize) >= func.value_lists.len() {
                errors.push(VerifyError::func_err(
                    func,
                    Some(bb),
                    Some(inst_val),
                    format!(
                        "{:?} arg list index {} out of bounds (value_lists.len() == {})",
                        node.op,
                        node.args[1],
                        func.value_lists.len()
                    ),
                ));
            }
        }
        Opcode::Br => {
            let target = Block(node.args[0]);
            if let Some(args) = func.value_lists.get(node.args[1] as usize) {
                check_branch_edge(func, bb, inst_val, target, args, errors);
            } else {
                errors.push(VerifyError::func_err(
                    func,
                    Some(bb),
                    Some(inst_val),
                    format!(
                        "Br arg list index {} out of bounds (value_lists.len() == {})",
                        node.args[1],
                        func.value_lists.len()
                    ),
                ));
            }
        }
        Opcode::BrIf => {
            if let Some(ct) = val_ty(Value(node.args[0])) {
                if ct != Type::I1 {
                    errors.push(VerifyError::func_err(
                        func,
                        Some(bb),
                        Some(inst_val),
                        format!("BrIf condition must be Type::I1, got {:?}", ct),
                    ));
                }
            }
            if let Some(targets) = func.br_if_targets.get(node.args[1] as usize) {
                check_branch_edge(func, bb, inst_val, targets.then_bb, &targets.then_args, errors);
                check_branch_edge(func, bb, inst_val, targets.else_bb, &targets.else_args, errors);
            } else {
                errors.push(VerifyError::func_err(
                    func,
                    Some(bb),
                    Some(inst_val),
                    format!(
                        "BrIf target index {} out of bounds (br_if_targets.len() == {})",
                        node.args[1],
                        func.br_if_targets.len()
                    ),
                ));
            }
        }
        Opcode::BrTable => {
            if let Some(tbl) = func.br_tables.get(node.args[1] as usize) {
                check_branch_edge(func, bb, inst_val, tbl.default_bb, &[], errors);
                for &(_, case_bb) in &tbl.cases {
                    check_branch_edge(func, bb, inst_val, case_bb, &[], errors);
                }
            } else {
                errors.push(VerifyError::func_err(
                    func,
                    Some(bb),
                    Some(inst_val),
                    format!(
                        "BrTable index {} out of bounds (br_tables.len() == {})",
                        node.args[1],
                        func.br_tables.len()
                    ),
                ));
            }
        }
        Opcode::CallUnwind => {
            if let Some(u) = func.call_unwinds.get(node.args[1] as usize) {
                if let Some(ptr) = u.callee_ptr {
                    if let Some(t0) = val_ty(ptr) {
                        if t0 != Type::Ptr {
                            errors.push(VerifyError::func_err(
                                func,
                                Some(bb),
                                Some(inst_val),
                                format!("CallIndirectUnwind callee must be Type::Ptr, got {:?}", t0),
                            ));
                        }
                    }
                } else if let Some(m) = module {
                    match m.symbols.get(u.sym.index()) {
                        None => {
                            errors.push(VerifyError::func_err(
                                func,
                                Some(bb),
                                Some(inst_val),
                                format!("CallUnwind targets out-of-bounds Sym({})", u.sym.0),
                            ));
                        }
                        Some((_, SymKind::Function(_) | SymKind::ExternFn(_))) => {}
                        Some((name, other)) => {
                            errors.push(VerifyError::func_err(
                                func,
                                Some(bb),
                                Some(inst_val),
                                format!(
                                    "CallUnwind target @{} is {:?}, expected Function or ExternFn",
                                    name, other
                                ),
                            ));
                        }
                    }
                }
                check_branch_edge(func, bb, inst_val, u.normal_bb, &u.normal_args, errors);
                check_branch_edge(func, bb, inst_val, u.unwind_bb, &u.unwind_args, errors);
            } else {
                errors.push(VerifyError::func_err(
                    func,
                    Some(bb),
                    Some(inst_val),
                    format!(
                        "CallUnwind index {} out of bounds (call_unwinds.len() == {})",
                        node.args[1],
                        func.call_unwinds.len()
                    ),
                ));
            }
        }
        Opcode::InlineAsm => {
            if let Some(asm) = func.inline_asms.get(node.args[0] as usize) {
                for op in &asm.operands {
                    match *op {
                        crate::node::AsmOperand::Sym(sym) => {
                            if let Some(m) = module {
                                if sym.index() >= m.symbols.len() {
                                    errors.push(VerifyError::func_err(
                                        func,
                                        Some(bb),
                                        Some(inst_val),
                                        format!("InlineAsm sym operand Sym({}) out of bounds", sym.0),
                                    ));
                                }
                            }
                        }
                        crate::node::AsmOperand::Label(target_bb) => {
                            if target_bb.index() >= func.blocks.len() {
                                errors.push(VerifyError::func_err(
                                    func,
                                    Some(bb),
                                    Some(inst_val),
                                    format!(
                                        "InlineAsm label target bb{} out of bounds (blocks.len() == {})",
                                        target_bb.0,
                                        func.blocks.len()
                                    ),
                                ));
                            }
                        }
                        _ => {}
                    }
                }
            } else {
                errors.push(VerifyError::func_err(
                    func,
                    Some(bb),
                    Some(inst_val),
                    format!(
                        "InlineAsm index {} out of bounds (inline_asms.len() == {})",
                        node.args[0],
                        func.inline_asms.len()
                    ),
                ));
            }
        }
        Opcode::Ret => {
            if let Some(vals) = func.value_lists.get(node.args[0] as usize) {
                if vals.len() != func.return_types.len() {
                    errors.push(VerifyError::func_err(
                        func,
                        Some(bb),
                        Some(inst_val),
                        format!(
                            "Ret returns {} values, but function signature declares {} return_types",
                            vals.len(),
                            func.return_types.len()
                        ),
                    ));
                } else {
                    for (i, (&v, &expected_ty)) in vals.iter().zip(func.return_types.iter()).enumerate()
                    {
                        if let Some(actual_ty) = val_ty(v) {
                            if actual_ty != expected_ty {
                                errors.push(VerifyError::func_err(
                                    func,
                                    Some(bb),
                                    Some(inst_val),
                                    format!(
                                        "Ret value {i} (%v{}) has type {:?}, expected {:?}",
                                        v.0, actual_ty, expected_ty
                                    ),
                                ));
                            }
                        }
                    }
                }
            } else {
                errors.push(VerifyError::func_err(
                    func,
                    Some(bb),
                    Some(inst_val),
                    format!(
                        "Ret value list index {} out of bounds (value_lists.len() == {})",
                        node.args[0],
                        func.value_lists.len()
                    ),
                ));
            }
        }
        _ => {}
    }
}

