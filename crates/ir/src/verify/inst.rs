//! Per-opcode operand count, type legality, and side-table verification.

use crate::module::SymKind;
use crate::node::Sym;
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

    if node.has_aux_value() && func.try_aux_value(node).is_none() {
        errors.push(VerifyError::func_err(
            func,
            Some(bb),
            Some(inst_val),
            format!(
                "third operand names wide slot {}, but the function has {}",
                node.aux16 as u16 as u32 - InstNode::AUX_WIDE_BASE,
                func.wide_aux.len()
            ),
        ));
        return;
    }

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
            let cond = func.aux_value(node);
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
        Opcode::TargetIntrinsic => {
            let err = |msg: String, errors: &mut Vec<VerifyError>| {
                errors.push(VerifyError::func_err(func, Some(bb), Some(inst_val), msg));
            };
            if let Some(m) = module {
                if !m.target.arch.is_gpu() {
                    err(format!("target intrinsics need a GPU target, not {}", m.target.arch.as_str()), errors);
                }
            }
            let id = node.aux16 as u16;
            match crate::intrinsics::lookup_by_id(id) {
                None => err(format!("unknown target intrinsic id {id}"), errors),
                Some(desc) => {
                    if node.ty != desc.ret {
                        err(format!("{} produces {:?}, got {:?}", desc.name, desc.ret, node.ty), errors);
                    }
                    match func.value_lists.get(node.args[0] as usize) {
                        None => err(format!("{} value_list index {} out of bounds", desc.name, node.args[0]), errors),
                        Some(args) => {
                            if args.len() != desc.params.len() {
                                err(
                                    format!("{} expects {} operands, got {}", desc.name, desc.params.len(), args.len()),
                                    errors,
                                );
                            }
                            for (i, (&arg, &want)) in args.iter().zip(desc.params.iter()).enumerate() {
                                let got = val_ty(arg);
                                if got != Some(want) {
                                    err(
                                        format!("{} operand {i} must be {:?}, got {:?}", desc.name, want, got),
                                        errors,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        Opcode::Gpu => {
            let err = |msg: String, errors: &mut Vec<VerifyError>| {
                errors.push(VerifyError::func_err(func, Some(bb), Some(inst_val), msg));
            };
            if let Some(m) = module {
                if !m.target.arch.is_gpu() {
                    err(format!("gpu.* operations need a GPU target, not {}", m.target.arch.as_str()), errors);
                }
            }
            match crate::opcode::GpuOp::from_raw(node.subop) {
                None => err(format!("invalid GpuOp subop {}", node.subop), errors),
                Some(op) => {
                    use crate::opcode::GpuOp as G;
                    let want_ty = match op {
                        _ if op.is_query() => Some(Type::I32),
                        G::Barrier | G::SubgroupBarrier => Some(Type::Void),
                        G::Ballot | G::QuadBallot => Some(Type::I64),
                        G::Any | G::All | G::QuadAny | G::QuadAll | G::IsFirst => Some(Type::I1),
                        _ => None,
                    };
                    if let Some(t) = want_ty {
                        if node.ty != t {
                            err(format!("gpu.{} produces {:?}, got {:?}", op.as_str(), t, node.ty), errors);
                        }
                    } else if !matches!(node.ty, Type::I32 | Type::F32 | Type::F16 | Type::Bf16) {
                        err(format!("gpu.{} works on i32, f32, f16 or bf16 values, got {:?}", op.as_str(), node.ty), errors);
                    } else if node.ty == Type::I32 && matches!(op, G::ReduceMin | G::ReduceMax | G::QuadReduceMin | G::QuadReduceMax) {
                        err(format!("i32 gpu.{} needs a sign: use {}_s or {}_u", op.as_str(), op.as_str(), op.as_str()), errors);
                    } else if node.ty.is_float()
                        && matches!(
                            op,
                            G::ReduceMinS
                                | G::ReduceMinU
                                | G::ReduceMaxS
                                | G::ReduceMaxU
                                | G::QuadReduceMinS
                                | G::QuadReduceMinU
                                | G::QuadReduceMaxS
                                | G::QuadReduceMaxU
                        )
                    {
                        err(format!("gpu.{} is for i32; floats use reduce.min / reduce.max", op.as_str()), errors);
                    }
                    if op.is_barrier() && node.args[0] & !(G::MEM_DEVICE | G::MEM_GROUP) != 0 {
                        err(format!("gpu.barrier has unknown memory flags {:#x}", node.args[0]), errors);
                    }
                    let n = op.operand_count();
                    if n >= 1 {
                        let a = val_ty(Value(node.args[0]));
                        let want = match op {
                            G::Ballot | G::Any | G::All | G::QuadBallot | G::QuadAny | G::QuadAll => Some(Type::I1),
                            _ => Some(node.ty),
                        };
                        if a != want {
                            err(format!("gpu.{} operand 0 must be {:?}, got {:?}", op.as_str(), want, a), errors);
                        }
                    }
                    if n >= 2 && val_ty(Value(node.args[1])) != Some(Type::I32) {
                        err(format!("gpu.{} lane operand must be i32", op.as_str()), errors);
                    }
                }
            }
        }
        Opcode::V128Splat
        | Opcode::V128ExtractLane
        | Opcode::V128ReplaceLane
        | Opcode::V128Add
        | Opcode::V128Sub
        | Opcode::V128Mul
        | Opcode::V128Fma
        | Opcode::V128Bitselect
        | Opcode::V128Bitmask
        | Opcode::V128ReduceAdd
        | Opcode::V128ReduceMin
        | Opcode::V128ReduceMax
        | Opcode::V128Swizzle
        | Opcode::V128Shuffle => {
            let mut bad = |msg: String| errors.push(VerifyError::func_err(func, Some(bb), Some(inst_val), msg));
            let name = node.op.op_name();
            let Some(lane) = crate::types::SimdLane::from_raw(node.subop & 0x7f) else {
                bad(format!("v128.{name} has an unknown lane kind {}", node.subop));
                return;
            };
            let vty = if node.op == Opcode::V128Bitselect {
                if node.ty.is_vector() { node.ty } else { Type::V128 }
            } else {
                lane.vec_type()
            };
            let elem = lane.elem_type();
            let vec_arg = |v: u32| val_ty(Value(v)) == Some(vty);
            let (a, b, c) = (node.args[0], node.args[1], func.aux_value(node).0);
            let (want_ty, vec_args): (Type, &[u32]) = match node.op {
                Opcode::V128Splat => (vty, &[]),
                Opcode::V128ExtractLane => (elem, &[a]),
                Opcode::V128ReplaceLane => (vty, &[a]),
                Opcode::V128Fma => (vty, &[a, b, c]),
                Opcode::V128Bitselect => (vty, &[a, b, c]),
                Opcode::V128Bitmask => (Type::I32, &[a]),
                Opcode::V128ReduceAdd | Opcode::V128ReduceMin | Opcode::V128ReduceMax => (elem, &[a]),
                _ => (vty, &[a, b]),
            };
            let prefix = vty.as_str();
            if node.ty != want_ty {
                bad(format!("{prefix}.{name}.{} produces {want_ty:?}, got {:?}", lane.as_str(), node.ty));
            }
            if vec_args.iter().any(|&v| !vec_arg(v)) {
                bad(format!("{prefix}.{name} operands must be {prefix}"));
            }
            let scalar = match node.op {
                Opcode::V128Splat => Some(a),
                Opcode::V128ReplaceLane => Some(b),
                _ => None,
            };
            if let Some(s) = scalar {
                if val_ty(Value(s)) != Some(elem) {
                    bad(format!("{prefix}.{name}.{} takes a {elem:?} lane value, got {:?}", lane.as_str(), val_ty(Value(s))));
                }
            }
            if matches!(node.op, Opcode::V128ExtractLane | Opcode::V128ReplaceLane)
                && !(0..i16::from(lane.lane_count())).contains(&node.aux16)
            {
                bad(format!("{prefix}.{name} lane index {} is past {} lanes", node.aux16, lane.lane_count()));
            }
            if node.op == Opcode::V128Fma && !lane.is_float() {
                bad(format!("{prefix}.fma needs float lanes"));
            }
            if node.subop & 0x80 != 0
                && !(matches!(node.op, Opcode::V128ReduceMin | Opcode::V128ReduceMax) && !lane.is_float())
            {
                bad(format!("{prefix}.{name} takes no sign"));
            }
        }
        Opcode::FloatPromote | Opcode::FloatDemote => {
            let from = val_ty(Value(node.args[0]));
            let bits = |t: Type| t.fixed_bits().unwrap_or(0);
            let ok = match from {
                Some(f) if f.is_float() && node.ty.is_float() => {
                    if node.op == Opcode::FloatPromote { bits(node.ty) > bits(f) } else { bits(node.ty) < bits(f) }
                }
                _ => false,
            };
            if !ok {
                let what = if node.op == Opcode::FloatPromote { "promote widens" } else { "demote narrows" };
                errors.push(VerifyError::func_err(
                    func,
                    Some(bb),
                    Some(inst_val),
                    format!("{what} a float, not {:?} to {:?}", from, node.ty),
                ));
            }
        }
        Opcode::FMath => {
            if !node.ty.is_float() {
                errors.push(VerifyError::func_err(
                    func,
                    Some(bb),
                    Some(inst_val),
                    format!("math operations need f16, f32 or f64, got {:?}", node.ty),
                ));
            }
            match crate::opcode::MathOp::from_raw(node.subop) {
                None => errors.push(VerifyError::func_err(
                    func,
                    Some(bb),
                    Some(inst_val),
                    format!("invalid MathOp subop {:#x}", node.subop),
                )),
                Some(op) => {
                    for i in 0..op.arity() {
                        if val_ty(Value(node.args[i])) != Some(node.ty) {
                            errors.push(VerifyError::func_err(
                                func,
                                Some(bb),
                                Some(inst_val),
                                format!("{:?}.{} operand {i} must be {:?}", node.ty, op.as_str(), node.ty),
                            ));
                        }
                    }
                }
            }
            if let Some(m) = module {
                if !m.target.arch.is_gpu() {
                    errors.push(VerifyError::func_err(
                        func,
                        Some(bb),
                        Some(inst_val),
                        format!("{} has no lowering for math operations yet", m.target.arch.as_str()),
                    ));
                }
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

