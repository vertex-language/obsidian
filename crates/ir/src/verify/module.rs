//! Module-level verification and checked SSA operand traversal.

use alloc::format;
use alloc::vec::Vec;

use crate::func::Function;
use crate::module::{DataReloc, Module, SymKind};
use crate::node::{InstNode, Value};
use crate::opcode::Opcode;
use crate::types::Type;

use super::{verify_function_inner, VerifyError, VerifyOptions};

pub fn verify_module(module: &Module) -> Result<(), Vec<VerifyError>> {
    verify_module_with_options(module, VerifyOptions::default())
}

/// Verifies an entire [`Module`] using explicit [`VerifyOptions`].
pub fn verify_module_with_options(
    module: &Module,
    opts: VerifyOptions,
) -> Result<(), Vec<VerifyError>> {
    let mut errors = Vec::new();

    // 1. Validate symbol table targets:
    for (idx, (name, kind)) in module.symbols.iter().enumerate() {
        let valid = match *kind {
            SymKind::Const(i) => i < module.consts.len(),
            SymKind::Global(i) => i < module.globals.len(),
            SymKind::Tls(i) => i < module.tls_vars.len(),
            SymKind::ExternFn(i) => i < module.extern_fns.len(),
            SymKind::Function(i) => i < module.functions.len(),
        };
        if !valid {
            errors.push(VerifyError::module_err(format!(
                "symbol @{} (Sym({})) references out-of-bounds table entry {:?}",
                name, idx, kind
            )));
        }
    }

    // 2. Validate DataRelocs inside consts, globals, and TLS vars:
    let ptr_bytes = module.target.ptr_bytes() as usize;
    let check_relocs = |owner_kind: &str,
                        owner_name: &str,
                        buf_len: usize,
                        relocs: &[DataReloc],
                        errors: &mut Vec<VerifyError>| {
        for r in relocs {
            if r.sym.index() >= module.symbols.len() {
                errors.push(VerifyError::module_err(format!(
                    "{owner_kind} @{owner_name} has relocation targeting out-of-bounds Sym({})",
                    r.sym.0
                )));
            }
            if buf_len > 0 && (r.offset as usize).saturating_add(ptr_bytes) > buf_len {
                errors.push(VerifyError::module_err(format!(
                    "{owner_kind} @{owner_name} has relocation at offset {} exceeding buffer length {} (ptr size {})",
                    r.offset, buf_len, ptr_bytes
                )));
            }
        }
    };

    for c in &module.consts {
        check_relocs("const", &c.name, c.bytes.len(), &c.relocs, &mut errors);
    }
    for g in &module.globals {
        check_relocs("global", &g.name, g.bytes.len(), &g.relocs, &mut errors);
    }
    for t in &module.tls_vars {
        check_relocs("tls", &t.name, t.bytes.len(), &t.relocs, &mut errors);
    }

    // 3. GPU kernels and memory spaces:
    for func in &module.functions {
        if let Some(k) = &func.attrs.kernel {
            if !module.target.arch.is_gpu() {
                errors.push(VerifyError::module_err(format!(
                    "kernel @{} needs a GPU target, not {}",
                    func.name,
                    module.target.arch.as_str()
                )));
            }
            if k.params.len() != func.param_types.len() {
                errors.push(VerifyError::module_err(format!(
                    "kernel @{} describes {} params but has {}",
                    func.name,
                    k.params.len(),
                    func.param_types.len()
                )));
            }
            for (i, (p, &ty)) in k.params.iter().zip(&func.param_types).enumerate() {
                let ok = match p.kind {
                    crate::meta::KernelParamKind::Sampler => ty == Type::Ptr,
                    crate::meta::KernelParamKind::Texture2d => {
                        ty == Type::Ptr && !matches!(p.elem, Type::Void | Type::Ptr)
                    }
                    crate::meta::KernelParamKind::Buffer => ty == Type::Ptr && p.elem != Type::Void,
                    crate::meta::KernelParamKind::Scalar
                    | crate::meta::KernelParamKind::VertexInput
                    | crate::meta::KernelParamKind::StagePosition
                    | crate::meta::KernelParamKind::FragmentInput => {
                        ty == p.elem && !matches!(ty, Type::Void | Type::Ptr)
                    }
                };
                if !ok {
                    errors.push(VerifyError::module_err(format!(
                        "kernel @{} param {i}: {:?} does not match its binding ({}, {:?})",
                        func.name,
                        ty,
                        p.space.as_str(),
                        p.elem
                    )));
                }
            }
            if k.stage == crate::meta::ShaderStage::Compute {
                if !func.return_types.is_empty() {
                    errors.push(VerifyError::module_err(format!(
                        "kernel @{} must not return values",
                        func.name
                    )));
                }
            } else if k.outputs.len() != func.return_types.len() {
                errors.push(VerifyError::module_err(format!(
                    "{} shader @{} has {} return types, but {} stage outputs",
                    k.stage.as_str(),
                    func.name,
                    func.return_types.len(),
                    k.outputs.len()
                )));
            }
        }
    }
    for g in &module.globals {
        if g.attrs.space != crate::meta::MemSpace::Generic && !module.target.arch.is_gpu() {
            errors.push(VerifyError::module_err(format!(
                "global @{} has space({}) on a CPU target",
                g.name,
                g.attrs.space.as_str()
            )));
        }
    }

    // `v32`, `v64`, and `handle` values exist only on GPU targets. (`f16` and
    // `bf16` exist everywhere: CPU targets do them in software, `opt::soft_half`.)
    if !module.target.arch.is_gpu() {
        for func in &module.functions {
            for gpu_only in [Type::V32, Type::V64, Type::Handle] {
                let uses_ty = func.param_types.iter().chain(&func.return_types).any(|&t| t == gpu_only)
                    || func.insts.iter().any(|n| n.op != Opcode::Tombstone && n.ty == gpu_only);
                if uses_ty {
                    errors.push(VerifyError::module_err(format!(
                        "@{} uses {}, which needs a GPU target, not {}",
                        func.name,
                        gpu_only.as_str(),
                        module.target.arch.as_str()
                    )));
                }
            }
        }
    }

    // 4. Verify every function in the module:
    for func in &module.functions {
        verify_function_inner(func, Some(module), opts, &mut errors);
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

/// Visits every SSA `Value` operand read by `node` (if its side-table indices are in bounds).
pub(super) fn for_each_operand_checked(func: &Function, node: &InstNode, mut f: impl FnMut(Value)) {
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
        | Opcode::StackAllocDyn
        | Opcode::VaStart
        | Opcode::VaEnd
        | Opcode::VaArg
        | Opcode::MemPrefetch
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
                if let Some(v) = func.try_aux_value(node) {
                    f(v);
                }
            }
        }
        Opcode::Select
        | Opcode::AtomicCas
        | Opcode::FFma
        | Opcode::Fshl
        | Opcode::Fshr
        | Opcode::AddCarry
        | Opcode::SubBorrow
        | Opcode::V128Fma
        | Opcode::V128Bitselect => {
            f(Value(node.args[0]));
            f(Value(node.args[1]));
            if let Some(v) = func.try_aux_value(node) {
                    f(v);
                }
        }
        Opcode::Call | Opcode::TailCall => {
            if let Some(list) = func.value_lists.get(node.args[1] as usize) {
                for &arg in list {
                    f(arg);
                }
            }
        }
        Opcode::TargetIntrinsic => {
            if let Some(list) = func.value_lists.get(node.args[0] as usize) {
                for &arg in list {
                    f(arg);
                }
            }
        }
        Opcode::CallIndirect | Opcode::TailCallIndirect => {
            f(Value(node.args[0]));
            if let Some(list) = func.value_lists.get(node.args[1] as usize) {
                for &arg in list {
                    f(arg);
                }
            }
        }
        Opcode::Br => {
            if let Some(list) = func.value_lists.get(node.args[1] as usize) {
                for &arg in list {
                    f(arg);
                }
            }
        }
        Opcode::BrIf => {
            f(Value(node.args[0]));
            if let Some(targets) = func.br_if_targets.get(node.args[1] as usize) {
                for &arg in &targets.then_args {
                    f(arg);
                }
                for &arg in &targets.else_args {
                    f(arg);
                }
            }
        }
        Opcode::BrTable => {
            f(Value(node.args[0]));
        }
        Opcode::CallUnwind => {
            if let Some(u) = func.call_unwinds.get(node.args[1] as usize) {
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
        }
        Opcode::InlineAsm => {
            if let Some(asm) = func.inline_asms.get(node.args[0] as usize) {
                for op in &asm.operands {
                    match *op {
                        crate::node::AsmOperand::In { val, .. } => f(val),
                        crate::node::AsmOperand::InOut { in_val, .. } => f(in_val),
                        _ => {}
                    }
                }
            }
        }
        Opcode::Ret => {
            if let Some(list) = func.value_lists.get(node.args[0] as usize) {
                for &v in list {
                    f(v);
                }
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

