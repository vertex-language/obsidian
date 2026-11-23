//! Control-flow terminators: branches, switches, returns, traps, and unwind resume.

use super::*;

impl Function {
    /// Emits `br_table %idx, default=default_bb, [0: targets[0], 1: targets[1], ...]`.
    pub fn br_table(&mut self, idx: Value, default_bb: Block, targets: &[Block]) {
        let cases: Vec<(u64, Block)> = targets
            .iter()
            .enumerate()
            .map(|(i, &bb)| (i as u64, bb))
            .collect();
        self.switch_int(idx, default_bb, &cases);
    }

    /// Emits `br_table %discr, default=default_bb, [val0: bb0, val1: bb1, ...]`.
    pub fn switch_int(&mut self, discr: Value, default_bb: Block, cases: &[(u64, Block)]) {
        self.bump_use(discr);
        let table_idx = self.br_tables.len() as u32;
        self.br_tables.push(BrTableData {
            default_bb,
            cases: cases.to_vec(),
        });
        self.push_node(InstNode {
            op: Opcode::BrTable,
            ty: Type::Void,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [discr.0, table_idx],
        });
    }

    /// Emits `br target(args...)`.
    pub fn br(&mut self, target: Block, args: &[Value]) {
        let list_idx = self.alloc_value_list(args);
        self.push_node(InstNode {
            op: Opcode::Br,
            ty: Type::Void,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [target.0, list_idx],
        });
    }

    /// Emits `br_if[.likely|.unlikely] %cond, then_bb(then_args...), else_bb(else_args...)`.
    pub fn br_if_with_hint(
        &mut self,
        hint: BranchHint,
        cond: Value,
        then_bb: Block,
        then_args: &[Value],
        else_bb: Block,
        else_args: &[Value],
    ) {
        self.bump_use(cond);
        for &v in then_args {
            self.bump_use(v);
        }
        for &v in else_args {
            self.bump_use(v);
        }
        let target_idx = self.br_if_targets.len() as u32;
        self.br_if_targets.push(BrIfTarget {
            then_bb,
            then_args: then_args.to_vec(),
            else_bb,
            else_args: else_args.to_vec(),
        });
        self.push_node(InstNode {
            op: Opcode::BrIf,
            ty: Type::Void,
            subop: hint as u8,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [cond.0, target_idx],
        });
    }

    #[inline]
    pub fn br_if(
        &mut self,
        cond: Value,
        then_bb: Block,
        then_args: &[Value],
        else_bb: Block,
        else_args: &[Value],
    ) {
        self.br_if_with_hint(BranchHint::Neutral, cond, then_bb, then_args, else_bb, else_args);
    }

    #[inline]
    pub fn br_if_likely(
        &mut self,
        cond: Value,
        then_bb: Block,
        then_args: &[Value],
        else_bb: Block,
        else_args: &[Value],
    ) {
        self.br_if_with_hint(BranchHint::LikelyThen, cond, then_bb, then_args, else_bb, else_args);
    }

    #[inline]
    pub fn br_if_unlikely(
        &mut self,
        cond: Value,
        then_bb: Block,
        then_args: &[Value],
        else_bb: Block,
        else_args: &[Value],
    ) {
        self.br_if_with_hint(
            BranchHint::UnlikelyThen,
            cond,
            then_bb,
            then_args,
            else_bb,
            else_args,
        );
    }

    /// Emits `ret %v0, %v1, ...` (or `ret` when `vals` is empty).
    pub fn ret(&mut self, vals: &[Value]) {
        let list_idx = self.alloc_value_list(vals);
        self.push_node(InstNode {
            op: Opcode::Ret,
            ty: Type::Void,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [list_idx, vals.len() as u32],
        });
    }

    /// Emits `trap <reason>`.
    pub fn trap(&mut self, reason: TrapReason) {
        self.push_node(InstNode {
            op: Opcode::Trap,
            ty: Type::Void,
            subop: reason as u8,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [0, 0],
        });
    }

    /// Marks this function as a C-style variadic callee (`va.start`/`va.arg`/`va.end`).
    #[inline]

    /// Emits `resume.unwind %exn_ptr` — resumes stack unwinding via `_Unwind_Resume`.
    pub fn resume_unwind(&mut self, exn_ptr: Value) {
        self.bump_use(exn_ptr);
        self.push_node(InstNode {
            op: Opcode::ResumeUnwind,
            ty: Type::Void,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [exn_ptr.0, 0],
        });
    }
}
