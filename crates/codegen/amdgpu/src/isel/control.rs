//! Branches, block parameters and traps: the plan of [`crate::flow`] as instructions.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use obsidian_ir as ir;
use obsidian_ir::{Opcode, Type};
use obsidian_isa_amdgpu::{code, Operand};

use super::{Isel, Val};
use crate::flow::{Edge, Shape};
use crate::mir::{Class, Item, Opnd};
use crate::prepare::TrapIf;
use crate::AmdgpuError;

/// A structured branch being lowered.
pub(super) struct Region {
    pub branch: usize,
    pub shape: Shape,
    /// The start of the side laid out second, when both sides have code.
    pub else_entry: Option<usize>,
    pub saved: u32,
    pub l_else: u32,
    pub l_restore: u32,
}

impl Isel<'_> {
    /// Registers for block parameters, by divergence and type.
    pub(super) fn block_params(&mut self) -> Result<(), AmdgpuError> {
        for b in 1..self.func.blocks.len() {
            for &p in &self.func.blocks[b].params {
                let t = self.ty(p);
                let divergent = self.div.is_divergent(p);
                let x = if t == Type::I1 {
                    if divergent { Val::Mask(self.mask_reg()) } else { Self::whole(self.vr(Class::S, 1), 1) }
                } else {
                    let n = self.dwords_of(p)?;
                    let class = if divergent || t.is_float() { Class::V } else { Class::S };
                    Self::whole(self.vr(class, n), n)
                };
                self.vals[p.index()] = Some(x);
            }
        }
        Ok(())
    }

    // ---- block boundaries ---------------------------------------------------------------

    /// What comes before block `b`'s own code: EXEC restored for the structured branches whose
    /// sides end here (innermost first), the start of an `else` side, the lanes taken from the
    /// block's entry mask.
    pub(super) fn enter_block(&mut self, b: usize) {
        self.cur = b;
        let pos = self.flow.pos[b];
        while self.regions.last().is_some_and(|r| r.shape.end == pos) {
            let r = self.regions.pop().unwrap();
            self.f.place(r.l_restore);
            // A block that only ends the kernel does not need its lanes back.
            if !(r.shape.join == b && self.only_returns(b) && !self.flow.masked[r.branch]) {
                let (exec, or) = (self.exec(), self.b("s_or"));
                self.f.emit(&or, &[exec], &[exec, self.m(r.saved)]);
            }
            self.go(r.branch, r.shape.join, Some(b));
        }
        if let Some(r) = self.regions.last().filter(|r| r.else_entry == Some(b)) {
            let (l_else, l_restore, saved) = (r.l_else, r.l_restore, r.saved);
            self.f.place(l_else);
            let (exec, andn2) = (self.exec(), self.b("s_and_not1"));
            self.f.emit(&andn2, &[exec], &[self.m(saved), exec]);
            self.f.branch("s_cbranch_execz", l_restore);
        }
        if let Some(h) = self.flow.heads[b] {
            self.f.place(self.head_labels[b]);
            let enter = self.enter_mask(b);
            let (exec, mov) = (self.exec(), self.b("s_mov"));
            self.f.emit(&mov, &[exec], &[enter]);
            if h.clear {
                self.f.emit(&mov, &[enter], &[Opnd::Phys(Operand::int(0))]);
            }
            if h.may_be_empty {
                let l = self.next_label(b);
                self.f.branch("s_cbranch_execz", l);
            }
        }
        self.f.place(self.labels[b]);
        for &p in &self.func.blocks[b].params {
            if b > 0 {
                self.shadow(p);
            }
        }
    }

    /// The end of the kernel for lanes that stopped on the way, and the code traps jump to.
    pub(super) fn epilogue(&mut self) {
        if core::mem::take(&mut self.end_used) {
            self.f.place(self.l_end);
            self.f.emit("s_endpgm", &[], &[]);
        }
        if self.trap_used {
            self.f.place(self.l_trap);
            self.trap_code();
        }
    }

    /// The mask of lanes waiting to enter block `b`.
    fn enter_mask(&mut self, b: usize) -> Opnd {
        let r = match self.enter[b] {
            Some(r) => r,
            None => {
                let r = self.mask_reg();
                self.enter[b] = Some(r);
                r
            }
        };
        self.m(r)
    }

    /// Block `b` is just `ret`.
    fn only_returns(&self, b: usize) -> bool {
        let insts = &self.func.blocks[b].insts;
        insts.len() == 1 && self.func.insts[insts[0].index()].op == Opcode::Ret
    }

    /// Where a wave goes on after block `from` has sent its lanes off.
    fn next_label(&mut self, from: usize) -> u32 {
        match self.flow.next[from] {
            Some(h) => self.head_labels[h],
            None => {
                self.end_used = true;
                self.l_end
            }
        }
    }

    /// Where a branch from `from` to `to` that takes every active lane along goes: out of a
    /// structured branch's `then` side to its `else` side, out of either side to the restore.
    fn target(&self, from: usize, to: usize) -> u32 {
        if let Some(r) = self.regions.iter().rev().find(|r| r.shape.join == to && (r.shape.then_blocks[from] || r.shape.else_blocks[from])) {
            return if r.shape.then_blocks[from] && r.else_entry.is_some() { r.l_else } else { r.l_restore };
        }
        self.labels[to]
    }

    /// Whether the lanes `from` sends to `to` wait in `to`'s entry mask.
    fn sends(&self, from: usize, to: usize) -> bool {
        self.flow.masked[from] && self.flow.edge(&self.div.cfg, from, to) == Edge::Send
    }

    /// Takes the active lanes from `from` to `to`; `next` is laid out right behind.
    fn go(&mut self, from: usize, to: usize, next: Option<usize>) {
        let l = if self.sends(from, to) {
            let (enter, exec, or) = (self.enter_mask(to), self.exec(), self.b("s_or"));
            self.f.emit(&or, &[enter], &[enter, exec]);
            self.next_label(from)
        } else {
            self.target(from, to)
        };
        self.jump(l, next);
    }

    fn jump(&mut self, l: u32, next: Option<usize>) {
        if !self.falls_into(l, next) {
            self.f.branch("s_branch", l);
        }
    }

    /// Whether `l` is the first label [`Self::enter_block`] places for `next`.
    fn falls_into(&self, l: u32, next: Option<usize>) -> bool {
        let Some(b) = next else { return l == self.l_end };
        let first = match self.regions.last() {
            Some(r) if r.shape.end == self.flow.pos[b] => r.l_restore,
            Some(r) if r.else_entry == Some(b) => r.l_else,
            _ if self.flow.heads[b].is_some() => self.head_labels[b],
            _ => self.labels[b],
        };
        first == l
    }

    // ---- block arguments ----------------------------------------------------------------

    /// Copies `args` into block `to`'s parameters, through temporaries when a source is one
    /// of those parameters' registers (a loop passing its own parameters around).
    fn copies(&mut self, to: usize, args: &[ir::Value]) -> Result<(), AmdgpuError> {
        self.copies_where(to, args, |_, _| true)
    }

    /// The same for the parameters `pick` chooses.
    fn copies_where(&mut self, to: usize, args: &[ir::Value], pick: impl Fn(&Self, Val) -> bool) -> Result<(), AmdgpuError> {
        let mut moves: Vec<(Val, Val)> = Vec::new();
        for (&p, &a) in self.func.blocks[to].params.iter().zip(args) {
            let d = self.vals[p.index()].expect("parameters have registers");
            if pick(self, d) {
                let s = self.val(a)?;
                moves.push((d, if self.ty(p) == Type::I1 { self.bool_for(d, s) } else { s }));
            }
        }
        let reg = |x: Val| match x {
            Val::R { r, .. } | Val::Mask(r) => Some(r),
            Val::Imm(_) => None,
        };
        let dsts: Vec<Option<u32>> = moves.iter().map(|m| reg(m.0)).collect();
        let overlap = moves.iter().any(|&(d, s)| reg(s).is_some() && reg(s) != reg(d) && dsts.contains(&reg(s)));
        if overlap {
            for (_, s) in moves.iter_mut().filter(|(_, s)| reg(*s).is_some()) {
                let n = self.width(*s);
                let class = self.class(*s).unwrap();
                let t = self.vr(class, n);
                self.mov(Self::whole(t, n), *s);
                *s = if let Val::Mask(_) = *s { Val::Mask(t) } else { Self::whole(t, n) };
            }
        }
        for (d, s) in moves {
            if d != s {
                self.mov(d, s);
            }
        }
        Ok(())
    }

    /// The `i1` `s` as the kind of boolean `d` is.
    fn bool_for(&mut self, d: Val, s: Val) -> Val {
        match (d, s) {
            (Val::Mask(_), _) => s,
            (_, Val::Imm(b)) => Val::Imm(b & 1),
            (_, Val::Mask(_)) => {
                self.set_scc(s);
                self.scc_to_bool()
            }
            _ => s,
        }
    }

    /// 0 or 1 in an SGPR, from SCC.
    pub(super) fn scc_to_bool(&mut self) -> Val {
        let r = self.vr(Class::S, 1);
        self.f.emit("s_cselect_b32", &[Self::dst(r, 1)], &[Opnd::Phys(Operand::int(1)), Opnd::Phys(Operand::int(0))]);
        Self::whole(r, 1)
    }

    /// `d = s`, both of `d`'s width; `d` decides the unit.
    pub(super) fn mov(&mut self, d: Val, s: Val) {
        if let Val::Mask(_) = d {
            // Only the active lanes' bits: d = (d & ~exec) | (s & exec).
            let s = self.lane_mask(s);
            let t = self.mask_reg();
            let (andn2, and, or) = (self.b("s_and_not1"), self.b("s_and"), self.b("s_or"));
            self.f.emit(&andn2, &[self.o(d)], &[self.o(d), self.exec()]);
            self.f.emit(&and, &[self.m(t)], &[self.o(s), self.exec()]);
            self.f.emit(&or, &[self.o(d)], &[self.o(d), self.m(t)]);
            return;
        }
        let n = self.width(d);
        let dv = self.is_v(d);
        for i in 0..n {
            let (di, si) = (Self::part(d, i), Self::part(s, i));
            let op = match (dv, self.is_v(si)) {
                (true, _) => "v_mov_b32",
                (false, true) => "v_readfirstlane_b32",
                (false, false) => "s_mov_b32",
            };
            self.f.emit(op, &[self.o(di)], &[self.o(si)]);
        }
    }

    // ---- terminators --------------------------------------------------------------------

    /// What a block does before its terminator: traps, then the entry masks that start here.
    pub(super) fn before_branch(&mut self, b: usize) -> Result<(), AmdgpuError> {
        for t in self.traps.get(b).cloned().unwrap_or_default() {
            self.trap_if(t)?;
        }
        for h in self.flow.init[b].clone() {
            let (enter, mov) = (self.enter_mask(h), self.b("s_mov"));
            self.f.emit(&mov, &[enter], &[Opnd::Phys(Operand::int(0))]);
        }
        Ok(())
    }

    pub(super) fn br(&mut self, b: usize, node: &ir::InstNode, next: Option<usize>) -> Result<(), AmdgpuError> {
        let to = node.args[0] as usize;
        let args = self.func.value_lists[node.args[1] as usize].clone();
        self.copies(to, &args)?;
        self.go(b, to, next);
        Ok(())
    }

    pub(super) fn ret(&mut self, b: usize, next: Option<usize>) {
        if self.flow.masked[b] && self.div.cfg.succs[b].is_empty() {
            // Other lanes may still be waiting.
            let l = self.next_label(b);
            self.jump(l, next);
        } else {
            self.f.emit("s_endpgm", &[], &[]);
        }
    }

    pub(super) fn br_if(&mut self, b: usize, node: &ir::InstNode, next: Option<usize>) -> Result<(), AmdgpuError> {
        let cond = ir::Value(node.args[0]);
        let t = self.func.br_if_targets[node.args[1] as usize].clone();
        match self.flow.shapes[b].clone() {
            Some(s) => self.structured_br_if(cond, &t, b, s),
            None if self.div.branch[b] => self.masked_br_if(cond, &t, b, next),
            None => self.uniform_br_if(cond, &t, b, next),
        }
    }

    fn structured_br_if(&mut self, cond: ir::Value, tg: &ir::BrIfTarget, b: usize, shape: Shape) -> Result<(), AmdgpuError> {
        // Copies first, for every lane, then EXEC narrows.
        let c = self.val(cond)?;
        self.copies(tg.then_bb.index(), &tg.then_args)?;
        self.copies(tg.else_bb.index(), &tg.else_args)?;
        let m = self.lane_mask(c);
        let mask = if shape.then_entry.is_none() {
            // Only the else side has code: its lanes are those where the condition fails.
            let inv = self.mask_reg();
            let op = self.b("s_and_not1");
            self.f.emit(&op, &[self.m(inv)], &[self.exec(), self.o(m)]);
            self.m(inv)
        } else {
            self.o(m)
        };
        let saved = self.mask_reg();
        let no_copies = tg.then_args.is_empty() && tg.else_args.is_empty();
        if let Some((cmpx, x, y)) = self.fusable_cmp(m, cond).filter(|_| no_copies && shape.then_entry.is_some()) {
            // `s_mov saved, exec` + `v_cmpx`: the compare writes EXEC directly.
            self.f.items.pop();
            let op = self.b("s_mov");
            self.f.emit(&op, &[self.m(saved)], &[self.exec()]);
            self.f.emit(&cmpx, &[], &[x, y]);
        } else {
            let op = self.b("s_and_saveexec");
            self.f.emit(&op, &[self.m(saved)], &[mask]);
        }
        let (l_else, l_restore) = (self.f.label(), self.f.label());
        let else_entry = shape.then_entry.and(shape.else_entry);
        self.f.branch("s_cbranch_execz", if else_entry.is_some() { l_else } else { l_restore });
        // The first side is laid out next: this falls through into it.
        self.regions.push(Region { branch: b, shape, else_entry, saved, l_else, l_restore });
        Ok(())
    }

    fn uniform_br_if(&mut self, cond: ir::Value, tg: &ir::BrIfTarget, b: usize, next: Option<usize>) -> Result<(), AmdgpuError> {
        let (tb, eb) = (tg.then_bb.index(), tg.else_bb.index());
        if self.scc_cond != Some(cond) {
            let c = self.val(cond)?;
            self.set_scc(c);
        }
        self.scc_cond = None;
        // The label of an edge that is a jump and nothing else.
        let plain = |me: &Self, to: usize, args: &[ir::Value]| (args.is_empty() && !me.sends(b, to)).then(|| me.target(b, to));
        let (pt, pe) = (plain(self, tb, &tg.then_args), plain(self, eb, &tg.else_args));
        match (pt, pe) {
            (Some(lt), Some(le)) if self.falls_into(lt, next) => self.f.branch("s_cbranch_scc0", le),
            (Some(lt), _) => {
                self.f.branch("s_cbranch_scc1", lt);
                self.copies(eb, &tg.else_args)?;
                self.go(b, eb, next);
            }
            (None, Some(le)) => {
                self.f.branch("s_cbranch_scc0", le);
                self.copies(tb, &tg.then_args)?;
                self.go(b, tb, next);
            }
            (None, None) => {
                let l = self.f.label();
                self.f.branch("s_cbranch_scc0", l);
                self.copies(tb, &tg.then_args)?;
                self.go(b, tb, None);
                self.f.place(l);
                self.copies(eb, &tg.else_args)?;
                self.go(b, eb, next);
            }
        }
        Ok(())
    }

    fn masked_br_if(&mut self, cond: ir::Value, tg: &ir::BrIfTarget, b: usize, next: Option<usize>) -> Result<(), AmdgpuError> {
        let c = self.val(cond)?;
        let m = self.lane_mask(c);
        let m = self.o(m);
        let exec = self.exec();
        let (and, andn2, or) = (self.b("s_and"), self.b("s_and_not1"), self.b("s_or"));
        let lanes = |when: bool| if when { and.as_str() } else { andn2.as_str() };
        let arms = [(tg.then_bb.index(), &tg.then_args, true), (tg.else_bb.index(), &tg.else_args, false)];
        let scalar = |me: &Self, d: Val| !me.is_v(d) && !matches!(d, Val::Mask(_));
        let mut along = None;
        for (to, args, when) in arms {
            if !self.sends(b, to) {
                along = Some((to, args, when));
                continue;
            }
            // No active lane holds a value in `to`'s parameters yet, so the lanes going the
            // other way may write theirs too. A scalar one is for all who wait there: it must
            // change only if a lane goes.
            self.copies_where(to, args, |me, d| !scalar(me, d))?;
            let (enter, t) = (self.enter_mask(to), self.mask_reg());
            self.f.emit(lanes(when), &[self.m(t)], &[exec, m]);
            if self.func.blocks[to].params.iter().any(|&p| scalar(self, self.vals[p.index()].unwrap())) {
                let skip = self.f.label();
                self.f.branch("s_cbranch_scc0", skip);
                self.copies_where(to, args, scalar)?;
                self.f.place(skip);
            }
            self.f.emit(&or, &[enter], &[enter, self.m(t)]);
        }
        let rest = self.next_label(b);
        // The lanes of the other edge, if there is one, stay active.
        let Some((to, args, when)) = along else {
            self.jump(rest, next);
            return Ok(());
        };
        self.f.emit(lanes(when), &[exec], &[exec, m]);
        let l = self.labels[to];
        if args.is_empty() && !self.falls_into(l, next) {
            self.f.branch("s_cbranch_execnz", l);
            self.jump(rest, next);
        } else {
            self.f.branch("s_cbranch_execz", rest);
            self.copies(to, args)?;
            self.jump(l, next);
        }
        Ok(())
    }

    /// When `m` (the lane mask of `cond`) was made by the last instruction emitted, a
    /// `v_cmp` read by nothing else: the `v_cmpx` form and its two sources.
    fn fusable_cmp(&self, m: Val, cond: ir::Value) -> Option<(String, Opnd, Opnd)> {
        let Val::Mask(r) = m else { return None };
        if self.func.insts[cond.index()].use_count != 1 {
            return None;
        }
        let Some(Item::Inst(last)) = self.f.items.last() else { return None };
        let name = last.op.name();
        if !name.starts_with("v_cmp_") || last.ops[0].virt() != Some(r) {
            return None;
        }
        let cmpx = format!("v_cmpx_{}", &name[6..]);
        obsidian_isa_amdgpu::Op::from_name(&cmpx)?;
        Some((cmpx, last.ops[1], last.ops[2]))
    }

    /// `v` is read only by the next instruction, its block's uniform `br_if`, so that its
    /// compare can leave the result in SCC.
    pub(super) fn feeds_branch(&self, v: ir::Value) -> bool {
        let insts = &self.func.blocks[self.cur].insts;
        let &[.., cmp, last] = insts.as_slice() else { return false };
        let node = &self.func.insts[last.index()];
        self.func.insts[v.index()].use_count == 1 && cmp == v && node.op == Opcode::BrIf && node.args[0] == v.0 && !self.div.branch[self.cur]
    }

    // ---- traps --------------------------------------------------------------------------

    fn trap_if(&mut self, t: TrapIf) -> Result<(), AmdgpuError> {
        let c = self.val(t.cond)?;
        self.trap_used = true;
        match c {
            Val::Imm(b) => {
                if (b & 1 != 0) == t.when {
                    self.f.branch("s_branch", self.l_trap);
                }
            }
            Val::Mask(_) => {
                let op = if t.when { self.b("s_and") } else { self.b("s_and_not1") };
                let r = self.mask_reg();
                self.f.emit(&op, &[self.m(r)], &[self.exec(), self.o(c)]);
                self.f.branch("s_cbranch_scc1", self.l_trap);
            }
            _ => {
                self.set_scc(c);
                self.f.branch(if t.when { "s_cbranch_scc1" } else { "s_cbranch_scc0" }, self.l_trap);
            }
        }
        Ok(())
    }

    pub(super) fn trap(&mut self) {
        self.trap_used = true;
        self.f.branch("s_branch", self.l_trap);
    }

    /// What LLVM emits for `llvm.trap` on GFX11: the trap, which a trap handler turns into an
    /// error on the queue; without a handler it does nothing, so the wave then reports itself
    /// to the queue's doorbell and halts.
    fn trap_code(&mut self) {
        let phys = |c: u16| Opnd::Phys(Operand::special(c));
        let (m0, ttmp2) = (phys(code::M0), phys(code::TTMP0 + 2));
        self.f.emit("s_trap", &[], &[]).m.simm = 2;
        if self.gfx12() || self.gfx942() {
            // (Only reached where no trap handler is installed.)
            self.f.emit("s_endpgm", &[], &[]);
            return;
        }
        // GFX11 ignores the trap in privileged mode: do what its handler would.
        let r = self.vr(Class::S, 1);
        let r = Self::dst(r, 1);
        // Message 128: MSG_RTN_GET_DOORBELL.
        self.f.emit("s_sendmsg_rtn_b32", &[r], &[Opnd::Phys(Operand::Const(128))]);
        self.f.emit("s_mov_b32", &[ttmp2], &[m0]);
        self.f.emit("s_and_b32", &[r], &[r, Opnd::Phys(Operand::Lit(0x3ff))]);
        self.f.emit("s_bitset1_b32", &[r], &[Opnd::Phys(Operand::int(10))]);
        self.f.emit("s_mov_b32", &[m0], &[r]);
        // Message 1: MSG_INTERRUPT.
        self.f.emit("s_sendmsg", &[], &[]).m.simm = 1;
        self.f.emit("s_mov_b32", &[m0], &[ttmp2]);
        let halt = self.f.label();
        self.f.place(halt);
        self.f.emit("s_sethalt", &[], &[]).m.simm = 5;
        self.f.branch("s_branch", halt);
    }
}
