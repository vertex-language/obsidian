use obsidian_ir::{Function, Opcode};

pub(super) fn count_op(func: &Function, op: Opcode) -> usize {
    func.blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .filter(|v| func.insts[v.index()].op == op)
        .count()
}

mod inline_all;
mod inlining_size;
mod lto;
mod sroa_mem2reg;
mod ssa_passes;
