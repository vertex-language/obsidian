//! Interprocedural Sparse Conditional Constant Propagation (`interprocedural_sccp`).

use alloc::vec;
use alloc::vec::Vec;

use obsidian_ir::{AsmOperand, Block, Function, Linkage, Module, Opcode, OptAttr, SymKind, Type, Value};

use crate::{
    apply_value_substitutions, dce, insert_const_in_block, kill_inst, prune_tombstones,
    recompute_use_counts, sccp, simplify,
};

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum IpLattice {
    Unknown,
    Const(u64),
    Overdefined,
}

impl IpLattice {
    fn meet(self, other: Self) -> Self {
        match (self, other) {
            (Self::Unknown, x) | (x, Self::Unknown) => x,
            (Self::Const(a), Self::Const(b)) if a == b => Self::Const(a),
            _ => Self::Overdefined,
        }
    }
}

fn is_scalar_64_ty(ty: Type) -> bool {
    matches!(
        ty,
        Type::I1
            | Type::I8
            | Type::I16
            | Type::I32
            | Type::I64
            | Type::F16
            | Type::Bf16
            | Type::F32
            | Type::F64
            | Type::Ptr
    )
}

fn is_pure_function(func: &Function) -> bool {
    if func.blocks.is_empty() || func.attrs.no_prologue {
        return false;
    }
    for b in &func.blocks {
        for &v in &b.insts {
            let node = func.insts[v.index()];
            if matches!(
                node.op,
                Opcode::Store
                    | Opcode::MemCopy
                    | Opcode::MemFill
                    | Opcode::AtomicLoad
                    | Opcode::AtomicStore
                    | Opcode::AtomicRmw
                    | Opcode::AtomicCas
                    | Opcode::MemFence
                    | Opcode::Gpu
                    | Opcode::TargetIntrinsic
                    | Opcode::Call
                    | Opcode::CallIndirect
                    | Opcode::CallUnwind
                    | Opcode::ResumeUnwind
                    | Opcode::TailCall
                    | Opcode::TailCallIndirect
                    | Opcode::Trap
                    | Opcode::InlineAsm
                    | Opcode::VaStart
                    | Opcode::VaEnd
                    | Opcode::VaArg
            ) || node.is_volatile()
            {
                return false;
            }
        }
    }
    true
}

/// Runs Interprocedural Sparse Conditional Constant Propagation (IPSCCP) across `module`:
/// - Propagates constant call arguments into internal (`Linkage::Local`) non-address-taken callees.
/// - Propagates proven constant return values back across direct call sites (and removes dead calls
///   to pure functions).
/// Returns the total number of interprocedural parameter/return constant propagations applied.
pub fn interprocedural_sccp(module: &mut Module) -> usize {
    let n_syms = module.symbols.len();
    let n_funcs = module.functions.len();
    if n_funcs == 0 {
        return 0;
    }

    // Build `sym_idx -> func_idx` map and detect address-taken symbols:
    let mut sym_to_fn: Vec<Option<usize>> = vec![None; n_syms];
    let mut fn_to_sym: Vec<Option<usize>> = vec![None; n_funcs];
    for (s_idx, (_, kind)) in module.symbols.iter().enumerate() {
        if let SymKind::Function(f_idx) = *kind {
            sym_to_fn[s_idx] = Some(f_idx);
            fn_to_sym[f_idx] = Some(s_idx);
        }
    }

    let mut addr_taken = vec![false; n_syms];
    for c in &module.consts {
        for r in &c.relocs {
            if r.sym.index() < n_syms {
                addr_taken[r.sym.index()] = true;
            }
        }
    }
    for g in &module.globals {
        for r in &g.relocs {
            if r.sym.index() < n_syms {
                addr_taken[r.sym.index()] = true;
            }
        }
    }
    for t in &module.tls_vars {
        for r in &t.relocs {
            if r.sym.index() < n_syms {
                addr_taken[r.sym.index()] = true;
            }
        }
    }
    for func in &module.functions {
        for b in &func.blocks {
            for &v in &b.insts {
                let node = func.insts[v.index()];
                if node.op == Opcode::PtrSym && (node.args[0] as usize) < n_syms {
                    addr_taken[node.args[0] as usize] = true;
                } else if node.op == Opcode::InlineAsm {
                    let asm = &func.inline_asms[node.args[0] as usize];
                    for op in &asm.operands {
                        if let AsmOperand::Sym(s) = *op {
                            if s.index() < n_syms {
                                addr_taken[s.index()] = true;
                            }
                        }
                    }
                }
            }
        }
    }
    for asm in &module.global_asm {
        for (s_idx, (sname, _)) in module.symbols.iter().enumerate() {
            if asm.contains(sname.as_str()) {
                addr_taken[s_idx] = true;
            }
        }
    }

    let mut total_prop = 0usize;

    for _round in 0..4 {
        let mut round_changed = 0usize;

        // A. Meet argument constants at every direct call site across all functions:
        let mut param_lat: Vec<Vec<IpLattice>> = module
            .functions
            .iter()
            .map(|f| vec![IpLattice::Unknown; f.param_types.len()])
            .collect();
        let mut has_caller = vec![false; n_funcs];

        for func in &module.functions {
            for b in &func.blocks {
                for &v in &b.insts {
                    let node = func.insts[v.index()];
                    let call_info: Option<(usize, &[Value])> = match node.op {
                        Opcode::Call | Opcode::TailCall if (node.subop & 0x80) == 0 => {
                            let s_idx = node.args[0] as usize;
                            sym_to_fn
                                .get(s_idx)
                                .copied()
                                .flatten()
                                .map(|fi| (fi, func.value_lists[node.args[1] as usize].as_slice()))
                        }
                        Opcode::CallUnwind => {
                            let u = &func.call_unwinds[node.args[1] as usize];
                            if u.callee_ptr.is_none() {
                                sym_to_fn
                                    .get(u.sym.index())
                                    .copied()
                                    .flatten()
                                    .map(|fi| (fi, u.args.as_slice()))
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };
                    if let Some((callee_fi, args)) = call_info {
                        has_caller[callee_fi] = true;
                        let n = args.len().min(param_lat[callee_fi].len());
                        for p in 0..n {
                            let val_lat = match func.const_bits(args[p]) {
                                Some(bits) => IpLattice::Const(bits),
                                None => IpLattice::Overdefined,
                            };
                            param_lat[callee_fi][p] = param_lat[callee_fi][p].meet(val_lat);
                        }
                    }
                }
            }
        }

        // Propagate proven constant parameters into internal non-address-taken callees:
        for fi in 0..n_funcs {
            let Some(s_idx) = fn_to_sym[fi] else {
                continue;
            };
            let func = &mut module.functions[fi];
            if func.linkage != Linkage::Local
                || func.attrs.opt == OptAttr::None
                || func.attrs.variadic
                || func.blocks.is_empty()
                || addr_taken[s_idx]
                || !has_caller[fi]
            {
                continue;
            }
            let mut subst: Vec<Option<Value>> = vec![None; func.insts.len()];
            let mut any_sub = false;
            for p in 0..func.param_types.len() {
                let ty = func.param_types[p];
                if !is_scalar_64_ty(ty) {
                    continue;
                }
                if let IpLattice::Const(bits) = param_lat[fi][p] {
                    let param_v = func.blocks[0].params[p];
                    // Only substitute if the param still has uses!
                    if func.insts[param_v.index()].use_count > 0 {
                        let c_val = insert_const_in_block(func, Block::ENTRY, ty, bits);
                        if subst.len() <= param_v.index() {
                            subst.resize(func.insts.len(), None);
                        }
                        subst[param_v.index()] = Some(c_val);
                        any_sub = true;
                        round_changed += 1;
                    }
                }
            }
            if any_sub {
                if subst.len() < func.insts.len() {
                    subst.resize(func.insts.len(), None);
                }
                apply_value_substitutions(func, &subst);
                sccp::propagate_constants(func);
                simplify::simplify_instructions(func);
                dce::eliminate_dead_code(func);
                recompute_use_counts(func);
            }
        }

        // B. Discover functions whose every `Ret` returns the same compile-time scalar constant:
        let mut const_returns: Vec<Option<(Type, u64, bool)>> = vec![None; n_syms];
        for fi in 0..n_funcs {
            let Some(s_idx) = fn_to_sym[fi] else {
                continue;
            };
            let func = &module.functions[fi];
            if func.linkage == Linkage::Extern
                || func.attrs.opt == OptAttr::None
                || func.blocks.is_empty()
                || func.return_types.len() != 1
            {
                continue;
            }
            let ret_ty = func.return_types[0];
            if !is_scalar_64_ty(ret_ty) {
                continue;
            }
            let mut ret_lat = IpLattice::Unknown;
            let mut saw_ret = false;
            for b in &func.blocks {
                if let Some(&last_v) = b.insts.last() {
                    let term = func.insts[last_v.index()];
                    if term.op == Opcode::Ret {
                        saw_ret = true;
                        let rvals = &func.value_lists[term.args[0] as usize];
                        if rvals.len() != 1 {
                            ret_lat = IpLattice::Overdefined;
                            break;
                        }
                        let vlat = match func.const_bits(rvals[0]) {
                            Some(bits) => IpLattice::Const(bits),
                            None => IpLattice::Overdefined,
                        };
                        ret_lat = ret_lat.meet(vlat);
                    }
                }
            }
            if saw_ret {
                if let IpLattice::Const(bits) = ret_lat {
                    const_returns[s_idx] = Some((ret_ty, bits, is_pure_function(func)));
                }
            }
        }

        // Replace uses of constant-returning direct `Call`s across callers:
        for fi in 0..n_funcs {
            let func = &mut module.functions[fi];
            if func.blocks.is_empty() || func.attrs.opt == OptAttr::None {
                continue;
            }
            recompute_use_counts(func);
            let mut subst: Vec<Option<Value>> = vec![None; func.insts.len()];
            let mut any_sub = false;
            let mut to_kill: Vec<Value> = Vec::new();
            for b in 0..func.blocks.len() {
                let insts_snap = func.blocks[b].insts.clone();
                for v in insts_snap {
                    let node = func.insts[v.index()];
                    if node.op == Opcode::Call
                        && !node.has_second_result()
                        && (node.subop & 0x80) == 0
                    {
                        let s_idx = node.args[0] as usize;
                        if let Some((ret_ty, bits, is_pure)) =
                            const_returns.get(s_idx).copied().flatten()
                        {
                            if node.ty == ret_ty && node.use_count > 0 {
                                let c_val = insert_const_in_block(func, Block::ENTRY, ret_ty, bits);
                                if subst.len() <= v.index() {
                                    subst.resize(func.insts.len(), None);
                                }
                                subst[v.index()] = Some(c_val);
                                any_sub = true;
                                round_changed += 1;
                                if is_pure {
                                    to_kill.push(v);
                                }
                            } else if is_pure && node.use_count == 0 {
                                to_kill.push(v);
                                any_sub = true;
                                round_changed += 1;
                            }
                        }
                    }
                }
            }
            if any_sub {
                if subst.len() < func.insts.len() {
                    subst.resize(func.insts.len(), None);
                }
                apply_value_substitutions(func, &subst);
                for v in to_kill {
                    kill_inst(func, v);
                }
                prune_tombstones(func);
                sccp::propagate_constants(func);
                simplify::simplify_instructions(func);
                dce::eliminate_dead_code(func);
                recompute_use_counts(func);
            }
        }

        total_prop += round_changed;
        if round_changed == 0 {
            break;
        }
    }

    total_prop
}
