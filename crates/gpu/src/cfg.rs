//! Control-flow facts for code that runs many threads in lockstep: dominators, natural loops,
//! and for every branch the block where its threads have all gathered again.

use alloc::vec;
use alloc::vec::Vec;

use obsidian_ir::{Function, Opcode};

/// No block: the dominator of an unreachable block.
const NONE: usize = usize::MAX;

/// A natural loop. Loops with the same header are one loop.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Loop {
    pub header: usize,
    /// The blocks that branch back to the header.
    pub latches: Vec<usize>,
    /// Per block: is it in the loop?
    pub blocks: Vec<bool>,
    /// The innermost loop around this one.
    pub parent: Option<usize>,
}

/// The control-flow graph of one function. Blocks are named by their index.
#[derive(Clone, Debug)]
pub struct Cfg {
    /// Successors in order (then before else), each once.
    pub succs: Vec<Vec<usize>>,
    /// Predecessors among the reachable blocks, each once.
    pub preds: Vec<Vec<usize>>,
    /// The reachable blocks in a reverse post-order.
    pub rpo: Vec<usize>,
    pub loops: Vec<Loop>,
    /// Per block: the innermost loop it is in.
    pub innermost: Vec<Option<usize>>,
    /// Every cycle is entered only through its header.
    pub reducible: bool,
    idom: Vec<usize>,
    /// Per block with two or more successors: see [`Cfg::join`].
    join: Vec<Option<usize>>,
}

impl Cfg {
    pub fn new(func: &Function) -> Self {
        let n = func.blocks.len();
        let succs: Vec<Vec<usize>> = (0..n)
            .map(|b| {
                let mut out = Vec::new();
                for s in successors(func, b) {
                    if !out.contains(&s) {
                        out.push(s);
                    }
                }
                out
            })
            .collect();
        Self::from_succs(succs)
    }

    pub fn from_succs(succs: Vec<Vec<usize>>) -> Self {
        let n = succs.len();
        let rpo = reverse_post_order(&succs, 0);
        let mut pos = vec![NONE; n];
        for (i, &b) in rpo.iter().enumerate() {
            pos[b] = i;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &rpo {
            for &s in &succs[b] {
                preds[s].push(b);
            }
        }
        let idom = dominators(&rpo, &pos, &preds);
        let mut me = Self { succs, preds, rpo, loops: Vec::new(), innermost: vec![None; n], reducible: true, idom, join: vec![None; n] };
        me.find_loops(&pos);
        me.find_joins();
        me
    }

    pub fn reachable(&self, b: usize) -> bool {
        self.idom[b] != NONE
    }

    /// The immediate dominator of `b` (none for the entry block).
    pub fn idom(&self, b: usize) -> Option<usize> {
        if b == 0 || self.idom[b] == NONE { None } else { Some(self.idom[b]) }
    }

    /// Every path from the entry to `b` passes through `a` (a block dominates itself).
    pub fn dominates(&self, a: usize, mut b: usize) -> bool {
        loop {
            if a == b {
                return true;
            }
            match self.idom(b) {
                Some(d) => b = d,
                None => return false,
            }
        }
    }

    /// Where every thread that took the branch ending `b` has arrived again, running in
    /// lockstep: the nearest post-dominator, unless threads may still be going around a loop
    /// when others reach it, in which case the next one that is free of that. `None` when
    /// there is no such block, as some path never gets there.
    pub fn join(&self, b: usize) -> Option<usize> {
        self.join[b]
    }

    /// The blocks threads can be in between the branch ending `b` and its join.
    pub fn region(&self, b: usize) -> Vec<bool> {
        self.reach(&self.succs[b], self.join[b])
    }

    /// The blocks reachable from `from` (included) without passing `stop` (excluded).
    pub fn reach(&self, from: &[usize], stop: Option<usize>) -> Vec<bool> {
        let mut seen = vec![false; self.succs.len()];
        let mut stack = from.to_vec();
        while let Some(x) = stack.pop() {
            if Some(x) != stop && !seen[x] {
                seen[x] = true;
                stack.extend(self.succs[x].iter().copied());
            }
        }
        seen
    }

    /// The loops `b` is in, innermost first.
    pub fn loops_of(&self, b: usize) -> impl Iterator<Item = usize> + '_ {
        core::iter::successors(self.innermost[b], |&l| self.loops[l].parent)
    }

    /// `to` is inside every loop `from` is in.
    pub fn stays_in_loops(&self, from: usize, to: usize) -> bool {
        self.innermost[from].is_none_or(|l| self.loops[l].blocks[to])
    }

    /// The edge `from -> to` goes back to the header of a loop.
    pub fn is_back_edge(&self, from: usize, to: usize) -> bool {
        self.dominates(to, from)
    }

    fn find_loops(&mut self, pos: &[usize]) {
        let n = self.succs.len();
        let mut headers: Vec<(usize, Vec<usize>)> = Vec::new();
        for &b in &self.rpo {
            let latches: Vec<usize> = self.preds[b].iter().copied().filter(|&p| self.dominates(b, p)).collect();
            // An edge backwards in the order to a block that does not dominate its source
            // enters a cycle somewhere else than at its top.
            if self.preds[b].iter().any(|&p| pos[p] >= pos[b] && !self.dominates(b, p)) {
                self.reducible = false;
            }
            if !latches.is_empty() {
                headers.push((b, latches));
            }
        }
        for (header, latches) in headers {
            let mut blocks = vec![false; n];
            blocks[header] = true;
            let mut stack = latches.clone();
            while let Some(x) = stack.pop() {
                if !blocks[x] {
                    blocks[x] = true;
                    stack.extend(self.preds[x].iter().copied());
                }
            }
            self.loops.push(Loop { header, latches, blocks, parent: None });
        }
        // Headers come in reverse post-order, so a loop follows the loops around it: the last
        // earlier one holding its header is the innermost.
        for l in 0..self.loops.len() {
            let h = self.loops[l].header;
            self.loops[l].parent = (0..l).rev().find(|&o| self.loops[o].blocks[h]);
            for b in 0..n {
                if self.loops[l].blocks[b] {
                    self.innermost[b] = Some(l);
                }
            }
        }
    }

    fn find_joins(&mut self) {
        let ipdom = self.post_dominators();
        for b in 0..self.succs.len() {
            if self.succs[b].len() < 2 || !self.reachable(b) {
                continue;
            }
            let mut j = ipdom[b];
            while let Some(x) = j {
                let region = self.reach(&self.succs[b], j);
                // A loop with `x` in its body and its header before `x`: threads that went
                // back to the header arrive at `x` a trip later than the others.
                if !self.loops_of(x).any(|l| self.loops[l].header != x && region[self.loops[l].header]) {
                    break;
                }
                j = ipdom[x];
            }
            self.join[b] = j;
        }
    }

    /// Per block: its immediate post-dominator, if one exists. Every block that ends the
    /// function, and every block that cannot reach such a one, leads to a common exit.
    fn post_dominators(&self) -> Vec<Option<usize>> {
        let n = self.succs.len();
        // The reversed graph, with the common exit as block `n`.
        let mut back: Vec<Vec<usize>> = self.preds.clone();
        let ends: Vec<usize> = (0..n).filter(|&b| self.reachable(b) && self.succs[b].is_empty()).collect();
        back.push(ends);
        let mut order = reverse_post_order(&back, n);
        let mut seen = vec![false; n + 1];
        order.iter().for_each(|&b| seen[b] = true);
        let stuck: Vec<usize> = (0..n).filter(|&b| self.reachable(b) && !seen[b]).collect();
        if !stuck.is_empty() {
            back[n].extend(stuck);
            order = reverse_post_order(&back, n);
        }
        let mut pos = vec![NONE; n + 1];
        for (i, &b) in order.iter().enumerate() {
            pos[b] = i;
        }
        let mut fwd = self.succs.clone();
        fwd.push(Vec::new());
        for &b in &back[n] {
            fwd[b].push(n);
        }
        let mut idom = dominators(&order, &pos, &fwd);
        idom.truncate(n);
        idom.into_iter().map(|d| if d == NONE || d == n { None } else { Some(d) }).collect()
    }
}

/// Successor blocks of `b`'s terminator, in order (then before else).
pub fn successors(func: &Function, b: usize) -> Vec<usize> {
    let Some(&last) = func.blocks[b].insts.last() else { return Vec::new() };
    let node = func.insts[last.index()];
    match node.op {
        Opcode::Br => vec![node.args[0] as usize],
        Opcode::BrIf => {
            let t = &func.br_if_targets[node.args[1] as usize];
            vec![t.then_bb.index(), t.else_bb.index()]
        }
        Opcode::BrTable => {
            let t = &func.br_tables[node.args[1] as usize];
            let mut v = vec![t.default_bb.index()];
            v.extend(t.cases.iter().map(|c| c.1.index()));
            v
        }
        _ => Vec::new(),
    }
}

fn reverse_post_order(succs: &[Vec<usize>], root: usize) -> Vec<usize> {
    let mut seen = vec![false; succs.len()];
    let mut post = Vec::new();
    if root >= succs.len() {
        return post;
    }
    let mut stack = vec![(root, 0usize)];
    seen[root] = true;
    while let Some((b, k)) = stack.last_mut() {
        if let Some(&s) = succs[*b].get(*k) {
            *k += 1;
            if !seen[s] {
                seen[s] = true;
                stack.push((s, 0));
            }
        } else {
            post.push(*b);
            stack.pop();
        }
    }
    post.reverse();
    post
}

/// Immediate dominators (Cooper, Harvey and Kennedy's iteration); the root's is itself.
fn dominators(rpo: &[usize], pos: &[usize], preds: &[Vec<usize>]) -> Vec<usize> {
    let mut idom = vec![NONE; preds.len()];
    let Some(&root) = rpo.first() else { return idom };
    idom[root] = root;
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &rpo[1..] {
            let mut new = NONE;
            for &p in &preds[b] {
                if idom[p] == NONE {
                    continue;
                }
                if new == NONE {
                    new = p;
                    continue;
                }
                let mut q = p;
                while q != new {
                    while pos[q] > pos[new] {
                        q = idom[q];
                    }
                    while pos[new] > pos[q] {
                        new = idom[new];
                    }
                }
            }
            if idom[b] != new {
                idom[b] = new;
                changed = true;
            }
        }
    }
    idom
}
