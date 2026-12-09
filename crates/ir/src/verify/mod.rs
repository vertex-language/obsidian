//! `#![no_std]` SSA & Structural Verifier for `.obs` Bedrock IR (`verify_function`, `verify_module`).
//!
//! Validates structural invariants, side-table bounds, type legality, control-flow block parameter
//! edges, and full SSA dominance (via a Cooper–Harvey–Kennedy dominator tree) before optimization
//! or lowering to native machine code.

mod dom;
mod inst;

use dom::DomTree;
use inst::check_instruction;

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::func::Function;
use crate::module::{DataReloc, Module, SymKind};
use crate::node::{Block, InstFlags, InstNode, Sym, Value};
use crate::opcode::Opcode;
use crate::types::Type;

/// Configuration options for [`verify_function_with_options`] and [`verify_module_with_options`].
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct VerifyOptions {
    /// When `true`, verifies that every live `InstNode::use_count` equals the exact saturating
    /// number of live operand references across all basic blocks.
    pub check_use_counts: bool,
}

impl VerifyOptions {
    /// Enables all strict checks including exact `use_count` verification.
    pub const STRICT: Self = Self {
        check_use_counts: true,
    };
}

/// A single structural, type, or SSA dominance violation detected in an [`ir::Module`] or [`ir::Function`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VerifyError {
    /// Function name (or `"<module>"` for module-level symbol/relocation errors).
    pub function: String,
    /// Optional basic block where the violation occurred.
    pub block: Option<Block>,
    /// Optional instruction `Value` where the violation occurred.
    pub inst: Option<Value>,
    /// Human-readable description of the violation.
    pub message: String,
}

impl VerifyError {
    fn module_err(message: String) -> Self {
        Self {
            function: String::from("<module>"),
            block: None,
            inst: None,
            message,
        }
    }

    fn func_err(func: &Function, block: Option<Block>, inst: Option<Value>, message: String) -> Self {
        Self {
            function: func.name.clone(),
            block,
            inst,
            message,
        }
    }
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "verify error in @{}", self.function)?;
        if let Some(bb) = self.block {
            write!(f, " bb{}", bb.0)?;
        }
        if let Some(v) = self.inst {
            write!(f, " %v{}", v.0)?;
        }
        write!(f, ": {}", self.message)
    }
}

/// Verifies a single [`Function`] using default [`VerifyOptions`].
pub fn verify_function(func: &Function) -> Result<(), Vec<VerifyError>> {
    verify_function_with_options(func, VerifyOptions::default())
}

/// Verifies a single [`Function`] using explicit [`VerifyOptions`].
pub fn verify_function_with_options(
    func: &Function,
    opts: VerifyOptions,
) -> Result<(), Vec<VerifyError>> {
    let mut errors = Vec::new();
    verify_function_inner(func, None, opts, &mut errors);
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

/// Verifies an entire [`Module`] (symbol tables, data relocations, and every function) using default options.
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
                let ok = if p.is_pointer() {
                    ty == Type::Ptr && !matches!(p.elem, Type::Void | Type::Ptr)
                } else {
                    ty == p.elem && !matches!(ty, Type::Void | Type::Ptr)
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
            if !func.return_types.is_empty() {
                errors.push(VerifyError::module_err(format!(
                    "kernel @{} must not return values",
                    func.name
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
fn for_each_operand_checked(func: &Function, node: &InstNode, mut f: impl FnMut(Value)) {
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
                f(Value(node.aux16 as u16 as u32));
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
            f(Value(node.aux16 as u16 as u32));
        }
        Opcode::Call | Opcode::TailCall => {
            if let Some(list) = func.value_lists.get(node.args[1] as usize) {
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

fn verify_function_inner(
    func: &Function,
    module: Option<&Module>,
    opts: VerifyOptions,
    errors: &mut Vec<VerifyError>,
) {
    if func.blocks.is_empty() {
        errors.push(VerifyError::func_err(
            func,
            None,
            None,
            String::from("function has zero basic blocks (missing entry block)"),
        ));
        return;
    }

    // Validate entry block parameters against function signature:
    let entry_params = &func.blocks[0].params;
    if entry_params.len() != func.param_types.len() {
        errors.push(VerifyError::func_err(
            func,
            Some(Block::ENTRY),
            None,
            format!(
                "entry block has {} params, but function signature declares {} param_types",
                entry_params.len(),
                func.param_types.len()
            ),
        ));
    } else {
        for (i, (&val, &expected_ty)) in entry_params.iter().zip(func.param_types.iter()).enumerate()
        {
            if let Some(node) = func.insts.get(val.index()) {
                if node.ty != expected_ty {
                    errors.push(VerifyError::func_err(
                        func,
                        Some(Block::ENTRY),
                        Some(val),
                        format!(
                            "entry param {i} has type {:?}, expected {:?}",
                            node.ty, expected_ty
                        ),
                    ));
                }
            }
        }
    }

    // Forward-declared bodyless function stub (blocks.len() == 1 && entry has no insts):
    if func.blocks.len() == 1 && func.blocks[0].insts.is_empty() {
        return;
    }

    let n_blocks = func.blocks.len();
    let n_insts = func.insts.len();

    if !func.locs.is_empty() && func.locs.len() != n_insts {
        errors.push(VerifyError::func_err(
            func,
            None,
            None,
            format!(
                "locs length ({}) does not match insts length ({})",
                func.locs.len(),
                n_insts
            ),
        ));
    }

    // Track where each Value is defined: `(block_idx, pos_in_block)`.
    // Block parameters get `pos = 0`; live instructions get `pos = 1..`.
    let mut def_loc: Vec<Option<(usize, usize)>> = vec![None; n_insts];

    // Pass 1: Validate block parameters, instruction list placement, terminators, and definitions.
    for (b_idx, block) in func.blocks.iter().enumerate() {
        let bb = Block(b_idx as u32);

        for (p_idx, &p_val) in block.params.iter().enumerate() {
            if p_val.index() >= n_insts {
                errors.push(VerifyError::func_err(
                    func,
                    Some(bb),
                    Some(p_val),
                    format!("block param {p_idx} index out of bounds (insts.len() == {n_insts})"),
                ));
                continue;
            }
            let node = func.insts[p_val.index()];
            if node.op != Opcode::BlockParam {
                errors.push(VerifyError::func_err(
                    func,
                    Some(bb),
                    Some(p_val),
                    format!("block param {p_idx} has opcode {:?}, expected BlockParam", node.op),
                ));
            }
            if node.args[0] != b_idx as u32 || node.args[1] != p_idx as u32 {
                errors.push(VerifyError::func_err(
                    func,
                    Some(bb),
                    Some(p_val),
                    format!(
                        "BlockParam args [{}, {}] do not match owning block {} param index {}",
                        node.args[0], node.args[1], b_idx, p_idx
                    ),
                ));
            }
            if def_loc[p_val.index()].is_some() {
                errors.push(VerifyError::func_err(
                    func,
                    Some(bb),
                    Some(p_val),
                    String::from("value is defined more than once"),
                ));
            } else {
                def_loc[p_val.index()] = Some((b_idx, 0));
            }
        }

        let mut last_live_idx: Option<usize> = None;
        let mut live_pos = 0usize;
        for (i, &inst_val) in block.insts.iter().enumerate() {
            if inst_val.index() >= n_insts {
                errors.push(VerifyError::func_err(
                    func,
                    Some(bb),
                    Some(inst_val),
                    format!("instruction index out of bounds (insts.len() == {n_insts})"),
                ));
                continue;
            }
            let node = func.insts[inst_val.index()];
            if node.op == Opcode::Tombstone {
                continue;
            }
            if node.op == Opcode::BlockParam {
                errors.push(VerifyError::func_err(
                    func,
                    Some(bb),
                    Some(inst_val),
                    String::from("BlockParam must not appear inside block.insts"),
                ));
            }
            live_pos += 1;
            if def_loc[inst_val.index()].is_some() {
                errors.push(VerifyError::func_err(
                    func,
                    Some(bb),
                    Some(inst_val),
                    String::from("instruction value appears in multiple block positions"),
                ));
            } else {
                def_loc[inst_val.index()] = Some((b_idx, live_pos));
            }

            if node.has_second_result() {
                let mut proj_idx = inst_val.index() + 1;
                if proj_idx >= n_insts {
                    errors.push(VerifyError::func_err(
                        func,
                        Some(bb),
                        Some(inst_val),
                        String::from("HAS_SECOND_RESULT set, but insts[v+1] is out of bounds"),
                    ));
                } else {
                    let proj = func.insts[proj_idx];
                    if proj.op != Opcode::ResultProj || proj.args[0] != inst_val.0 {
                        errors.push(VerifyError::func_err(
                            func,
                            Some(bb),
                            Some(inst_val),
                            format!(
                                "HAS_SECOND_RESULT set, but %v{} is {:?} (args[0]={})",
                                proj_idx, proj.op, proj.args[0]
                            ),
                        ));
                    } else {
                        while proj_idx < n_insts
                            && func.insts[proj_idx].op == Opcode::ResultProj
                            && func.insts[proj_idx].args[0] == inst_val.0
                        {
                            if def_loc[proj_idx].is_none() {
                                def_loc[proj_idx] = Some((b_idx, live_pos));
                            }
                            proj_idx += 1;
                        }
                    }
                }
            }

            // Check that no terminator precedes another live instruction:
            if let Some(prev_i) = last_live_idx {
                let prev_val = block.insts[prev_i];
                if prev_val.index() < n_insts && func.insts[prev_val.index()].op.is_terminator() {
                    errors.push(VerifyError::func_err(
                        func,
                        Some(bb),
                        Some(prev_val),
                        format!("terminator {:?} is followed by live instruction %v{}", func.insts[prev_val.index()].op, inst_val.0),
                    ));
                }
            }
            last_live_idx = Some(i);
        }

        match last_live_idx {
            None => {
                errors.push(VerifyError::func_err(
                    func,
                    Some(bb),
                    None,
                    String::from("basic block has no live instructions (missing terminator)"),
                ));
            }
            Some(last_i) => {
                let last_val = block.insts[last_i];
                if last_val.index() < n_insts && !func.insts[last_val.index()].op.is_terminator() {
                    errors.push(VerifyError::func_err(
                        func,
                        Some(bb),
                        Some(last_val),
                        format!(
                            "basic block does not end with a terminator (ends with {:?})",
                            func.insts[last_val.index()].op
                        ),
                    ));
                }
            }
        }
    }

    // Pass 2: Build CFG successors/predecessors and compute dominator tree on reachable blocks.
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n_blocks];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n_blocks];

    for (b_idx, block) in func.blocks.iter().enumerate() {
        let Some(&last_val) = block
            .insts
            .iter()
            .rev()
            .find(|v| v.index() < n_insts && func.insts[v.index()].op != Opcode::Tombstone)
        else {
            continue;
        };
        let term = func.insts[last_val.index()];
        let mut add_edge = |to: Block| {
            let ti = to.index();
            if ti < n_blocks {
                if !succs[b_idx].contains(&ti) {
                    succs[b_idx].push(ti);
                }
                if !preds[ti].contains(&b_idx) {
                    preds[ti].push(b_idx);
                }
            }
        };
        match term.op {
            Opcode::Br => add_edge(Block(term.args[0])),
            Opcode::BrIf => {
                if let Some(t) = func.br_if_targets.get(term.args[1] as usize) {
                    add_edge(t.then_bb);
                    add_edge(t.else_bb);
                }
            }
            Opcode::BrTable => {
                if let Some(tbl) = func.br_tables.get(term.args[1] as usize) {
                    add_edge(tbl.default_bb);
                    for &(_, bb) in &tbl.cases {
                        add_edge(bb);
                    }
                }
            }
            Opcode::CallUnwind => {
                if let Some(u) = func.call_unwinds.get(term.args[1] as usize) {
                    add_edge(u.normal_bb);
                    add_edge(u.unwind_bb);
                }
            }
            _ => {}
        }
    }

    let dom = DomTree::compute(n_blocks, &succs, &preds);

    // Pass 3: Per-instruction side-table bounds, type legality, symbol validity, edge arity/types,
    // SSA dominance, and optional exact use_count tally.
    let mut actual_uses = if opts.check_use_counts {
        vec![0u16; n_insts]
    } else {
        Vec::new()
    };

    for (b_idx, block) in func.blocks.iter().enumerate() {
        let bb = Block(b_idx as u32);
        let reachable = dom.is_reachable(b_idx);
        let mut live_pos = 0usize;

        for &inst_val in &block.insts {
            if inst_val.index() >= n_insts {
                continue;
            }
            let node = func.insts[inst_val.index()];
            if node.op == Opcode::Tombstone {
                continue;
            }
            live_pos += 1;

            // 3a. Side-table bounds, symbol references, edge & type checks:
            check_instruction(func, module, bb, inst_val, &node, errors);

            // 3b. Operand validity, SSA dominance (for reachable blocks), and use_count:
            for_each_operand_checked(func, &node, |op_val| {
                if op_val.index() >= n_insts {
                    errors.push(VerifyError::func_err(
                        func,
                        Some(bb),
                        Some(inst_val),
                        format!("operand %v{} out of bounds (insts.len() == {n_insts})", op_val.0),
                    ));
                    return;
                }
                let def_node = func.insts[op_val.index()];
                if def_node.op == Opcode::Tombstone {
                    errors.push(VerifyError::func_err(
                        func,
                        Some(bb),
                        Some(inst_val),
                        format!("operand %v{} references a Tombstone", op_val.0),
                    ));
                    return;
                }
                if opts.check_use_counts {
                    actual_uses[op_val.index()] = actual_uses[op_val.index()].saturating_add(1);
                }
                if reachable {
                    match def_loc[op_val.index()] {
                        None => {
                            errors.push(VerifyError::func_err(
                                func,
                                Some(bb),
                                Some(inst_val),
                                format!(
                                    "operand %v{} is not defined in any block or block parameter list",
                                    op_val.0
                                ),
                            ));
                        }
                        Some((def_b, def_pos)) => {
                            let ok = if def_b == b_idx {
                                def_pos < live_pos
                            } else {
                                dom.dominates(def_b, b_idx)
                            };
                            if !ok {
                                errors.push(VerifyError::func_err(
                                    func,
                                    Some(bb),
                                    Some(inst_val),
                                    format!(
                                        "operand %v{} (defined in bb{} pos {}) does not dominate use in bb{} pos {}",
                                        op_val.0, def_b, def_pos, b_idx, live_pos
                                    ),
                                ));
                            }
                        }
                    }
                }
            });
        }
    }

    if opts.check_use_counts {
        for (idx, &loc) in def_loc.iter().enumerate() {
            if loc.is_some() {
                let recorded = func.insts[idx].use_count;
                let actual = actual_uses[idx];
                if recorded != actual {
                    errors.push(VerifyError::func_err(
                        func,
                        loc.map(|(b, _)| Block(b as u32)),
                        Some(Value(idx as u32)),
                        format!("use_count mismatch: recorded {recorded}, actual {actual}"),
                    ));
                }
            }
        }
    }
}

fn check_branch_edge(
    func: &Function,
    src_bb: Block,
    inst_val: Value,
    target_bb: Block,
    args: &[Value],
    errors: &mut Vec<VerifyError>,
) {
    let Some(dst) = func.blocks.get(target_bb.index()) else {
        errors.push(VerifyError::func_err(
            func,
            Some(src_bb),
            Some(inst_val),
            format!(
                "branch target bb{} out of bounds (blocks.len() == {})",
                target_bb.0,
                func.blocks.len()
            ),
        ));
        return;
    };
    if args.len() != dst.params.len() {
        errors.push(VerifyError::func_err(
            func,
            Some(src_bb),
            Some(inst_val),
            format!(
                "branch to bb{} (`{}`) passes {} args, but target expects {} params",
                target_bb.0,
                dst.name,
                args.len(),
                dst.params.len()
            ),
        ));
        return;
    }
    for (i, (&arg, &param)) in args.iter().zip(dst.params.iter()).enumerate() {
        if let (Some(an), Some(pn)) = (func.insts.get(arg.index()), func.insts.get(param.index())) {
            if an.ty != pn.ty {
                errors.push(VerifyError::func_err(
                    func,
                    Some(src_bb),
                    Some(inst_val),
                    format!(
                        "branch arg {i} (%v{}) to bb{} has type {:?}, expected {:?}",
                        arg.0, target_bb.0, an.ty, pn.ty
                    ),
                ));
            }
        }
    }
}

