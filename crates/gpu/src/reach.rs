//! The kernels and the functions they reach.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use obsidian_ir::{Module, Opcode, Sym, SymKind};

use crate::GpuError;

/// The functions a GPU module is made of.
pub struct Reach {
    /// Indices into `Module::functions`: the kernels and everything they can reach (by call or
    /// by taking an address), in source order.
    pub funcs: Vec<usize>,
    /// Per function: is its address taken (`ptr.sym @f`), so it can be called indirectly?
    pub address_taken: Vec<bool>,
}

impl Reach {
    pub fn contains(&self, fi: usize) -> bool {
        self.funcs.binary_search(&fi).is_ok()
    }
}

/// Collects the kernels and every function reachable from them. Calls to `extern` functions are
/// errors: a GPU module is linked from nothing.
pub fn reachable(m: &Module) -> Result<Reach, GpuError> {
    let n = m.functions.len();
    let mut seen = vec![false; n];
    let mut address_taken = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();
    for (i, f) in m.functions.iter().enumerate() {
        if f.attrs.kernel.is_some() {
            seen[i] = true;
            stack.push(i);
        }
    }
    if stack.is_empty() {
        return Err(GpuError::new("the module has no kernels"));
    }
    while let Some(fi) = stack.pop() {
        let func = &m.functions[fi];
        for b in &func.blocks {
            for &v in &b.insts {
                let node = func.insts[v.index()];
                let (sym, by_address) = match node.op {
                    Opcode::Call | Opcode::TailCall => (Sym(node.args[0]), false),
                    Opcode::PtrSym => (Sym(node.args[0]), true),
                    _ => continue,
                };
                match m.symbols[sym.index()].1 {
                    SymKind::Function(ci) => {
                        if by_address {
                            address_taken[ci] = true;
                        }
                        if !seen[ci] {
                            seen[ci] = true;
                            stack.push(ci);
                        }
                    }
                    SymKind::ExternFn(_) => {
                        return Err(GpuError::in_func(
                            &func.name,
                            format!("@{} is extern; GPU modules link nothing", m.symbols[sym.index()].0),
                        ));
                    }
                    _ => {}
                }
            }
        }
    }
    Ok(Reach { funcs: (0..n).filter(|&i| seen[i]).collect(), address_taken })
}
