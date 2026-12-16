//! How a kernel's control flow runs on one wave whose lanes may disagree.
//!
//! Blocks are laid out in topological order with every loop contiguous, so straight-line
//! execution visits a block after everything that leads to it. A branch on a uniform value is
//! a real branch. A divergent one is one of two things:
//!
//! - **Structured**: a nested if/else with both sides laid out right behind the branch. It
//!   saves EXEC, narrows it to the lanes of one side, then of the other, and restores it.
//! - **Masked**: everything else (loops left on different trips, `break`, `continue`, early
//!   exits, shared tails). Between the branch and the block where all its lanes have gathered
//!   ([`Cfg::join`]), every block reached from more than the one before it has an *entry
//!   mask*. A masked terminator adds its lanes to the masks of its targets and moves on to the
//!   next block with a mask, which takes its lanes from there, or is skipped when there are
//!   none. Nothing is missed, as targets lie ahead in the layout; the one exception is the
//!   way back to a loop's header. A loop has one latch, its last block, so whoever gets there
//!   is all that is left in the loop and goes around together.
//!
//! The invariant behind both: a block never runs with EXEC empty, and whenever it runs, all
//! the lanes that will reach it on this trip are there.

use alloc::vec;
use alloc::vec::Vec;

use obsidian_gpu::{Cfg, Divergence};

/// A structured divergent branch.
#[derive(Clone, Debug)]
pub struct Shape {
    /// The first block of each side; none when that side goes straight to the join.
    pub then_entry: Option<usize>,
    pub else_entry: Option<usize>,
    pub then_blocks: Vec<bool>,
    pub else_blocks: Vec<bool>,
    pub join: usize,
    /// The layout position after both sides, where EXEC is restored.
    pub end: usize,
}

/// A block with an entry mask.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Head {
    /// It may have no lanes: go on to the next block with a mask then.
    pub may_be_empty: bool,
    /// It runs again without its mask being initialized again, so it clears it itself.
    pub clear: bool,
}

#[derive(Clone, Debug)]
pub struct Flow {
    /// Reachable blocks in layout order, and each block's position in it.
    pub order: Vec<usize>,
    pub pos: Vec<usize>,
    /// Per block: its structured divergent branch.
    pub shapes: Vec<Option<Shape>>,
    /// Per block: only some of the wave's lanes may be there, with others waiting in masks; or
    /// its branch makes it so.
    pub masked: Vec<bool>,
    pub heads: Vec<Option<Head>>,
    /// Per masked block: the next block with a mask its lanes may be in. None: no lane is left.
    pub next: Vec<Option<usize>>,
    /// Per block: the blocks whose entry masks it sets to 0 before it branches.
    pub init: Vec<Vec<usize>>,
}

/// How the lanes of a masked terminator get to a target.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Edge {
    /// They wait in its entry mask.
    Send,
    /// It is laid out next and reached from nowhere else.
    Fall,
    /// Back to the header of the loop this is the latch of.
    Back,
}

impl Flow {
    pub fn new(div: &Divergence) -> Self {
        let cfg = &div.cfg;
        let n = cfg.succs.len();
        let order = layout(cfg);
        let mut pos = vec![usize::MAX; n];
        for (i, &b) in order.iter().enumerate() {
            pos[b] = i;
        }
        let mut me = Self {
            order,
            pos,
            shapes: vec![None; n],
            masked: vec![false; n],
            heads: vec![None; n],
            next: vec![None; n],
            init: vec![Vec::new(); n],
        };
        me.find_shapes(div);
        me.mask_the_rest(div);
        me
    }

    /// The kind of the edge `from -> to` out of a masked block.
    pub fn edge(&self, cfg: &Cfg, from: usize, to: usize) -> Edge {
        if cfg.is_back_edge(from, to) {
            return Edge::Back;
        }
        // The last block laid out before `to` that leads there: `from`, or the structured
        // region it starts.
        let (end, inside): (usize, &dyn Fn(usize) -> bool) = match &self.shapes[from] {
            Some(s) => (s.end, &|p| p == from || s.then_blocks[p] || s.else_blocks[p]),
            None => (self.pos[from] + 1, &|p| p == from),
        };
        let alone = cfg.preds[to].iter().all(|&p| inside(p) || cfg.is_back_edge(p, to));
        // Lanes leaving a loop wait for the ones still in it.
        if self.pos[to] == end && alone && cfg.stays_in_loops(from, to) { Edge::Fall } else { Edge::Send }
    }

    fn find_shapes(&mut self, div: &Divergence) {
        let cfg = &div.cfg;
        let divergent: Vec<usize> = self.order.iter().copied().filter(|&b| div.branch[b]).collect();
        for &b in &divergent {
            self.shapes[b] = self.shape(cfg, b);
        }
        // A side must hold every masked region that starts in it: such a region's lanes gather
        // at its join, before EXEC is restored.
        loop {
            let bad = divergent.iter().copied().find(|&b| {
                self.shapes[b].as_ref().is_some_and(|s| {
                    divergent.iter().any(|&g| {
                        self.shapes[g].is_none()
                            && [&s.then_blocks, &s.else_blocks].iter().any(|side| side[g] && cfg.join(g).is_none_or(|j| !side[j]))
                    })
                })
            });
            match bad {
                Some(b) => self.shapes[b] = None,
                None => break,
            }
        }
    }

    fn shape(&self, cfg: &Cfg, b: usize) -> Option<Shape> {
        let join = cfg.join(b)?;
        if !cfg.stays_in_loops(b, join) {
            return None;
        }
        let &[t, e] = cfg.succs[b].as_slice() else { return None };
        let then_blocks = cfg.reach(&[t], Some(join));
        let else_blocks = cfg.reach(&[e], Some(join));
        let count = |s: &[bool]| s.iter().filter(|&&x| x).count();
        let start = self.pos[b] + 1;
        let mid = start + count(&then_blocks);
        let end = mid + count(&else_blocks);
        // The sides are disjoint and laid out as [b][then][else], and entered only from `b`.
        let placed = (start..end).all(|i| {
            self.order.get(i).is_some_and(|&x| {
                let side = if i < mid { &then_blocks } else { &else_blocks };
                let entry = if i < mid { t } else { e };
                side[x] && cfg.preds[x].iter().all(|&p| side[p] || p == b && x == entry)
            })
        });
        let entry = |x: usize| if x == join { None } else { Some(x) };
        (placed && self.pos[join] >= end).then(|| Shape { then_entry: entry(t), else_entry: entry(e), then_blocks, else_blocks, join, end })
    }

    fn mask_the_rest(&mut self, div: &Divergence) {
        let cfg = &div.cfg;
        let n = cfg.succs.len();
        // The blocks between a masked branch and its join, leaving out the sides of structured
        // branches in between, which run as a unit. Regions that touch form a group.
        let mut interior = vec![false; n];
        let mut group: Vec<usize> = (0..n).collect();
        fn find(g: &[usize], mut x: usize) -> usize {
            while g[x] != x {
                x = g[x];
            }
            x
        }
        for b in 0..n {
            if !div.branch[b] || self.shapes[b].is_some() {
                continue;
            }
            let mut region = cfg.region(b);
            for s in self.shapes.iter().flatten() {
                if !s.then_blocks[b] && !s.else_blocks[b] {
                    for x in 0..n {
                        region[x] &= !s.then_blocks[x] && !s.else_blocks[x];
                    }
                }
            }
            self.masked[b] = true;
            for x in (0..n).filter(|&x| region[x]) {
                interior[x] = true;
            }
            for x in (0..n).filter(|&x| region[x] || cfg.join(b) == Some(x)) {
                let (g, h) = (find(&group, x), find(&group, b));
                group[g] = h;
            }
        }
        for b in 0..n {
            self.masked[b] |= interior[b];
        }
        // Who waits in a mask.
        for b in (0..n).filter(|&b| self.masked[b]) {
            let targets = match &self.shapes[b] {
                Some(s) => vec![s.join],
                None => cfg.succs[b].clone(),
            };
            for t in targets {
                if self.edge(cfg, b, t) == Edge::Send {
                    self.heads[t] = Some(Head { may_be_empty: interior[t], clear: false });
                }
            }
        }
        for (i, &b) in self.order.iter().enumerate() {
            if self.masked[b] {
                let g = find(&group, b);
                self.next[b] = self.order[i + 1..].iter().copied().find(|&h| self.heads[h].is_some() && find(&group, h) == g);
            }
        }
        // A mask starts at 0 where all the lanes are last together before anything is sent to
        // it or looks at it: at the nearest block outside every region that dominates it and
        // every block ahead of it in its group, as a uniform branch may enter a region anywhere.
        for t in 0..n {
            let Some(head) = &mut self.heads[t] else { continue };
            let g = find(&group, t);
            let ahead: Vec<usize> =
                (0..n).filter(|&x| self.masked[x] && self.pos[x] < self.pos[t] && find(&group, x) == g).collect();
            let mut d = cfg.idom(t).expect("the entry block has no mask");
            while interior[d] || ahead.iter().any(|&x| !cfg.dominates(d, x)) {
                d = cfg.idom(d).expect("the entry block is outside every region");
            }
            head.clear = !cfg.stays_in_loops(t, d);
            self.init[d].push(t);
        }
    }
}

/// Topological order with loops contiguous and, where nothing decides otherwise, `then` before
/// `else` before the join: a reverse post-order of a depth-first search that looks first at
/// what has to come last.
fn layout(cfg: &Cfg) -> Vec<usize> {
    let n = cfg.succs.len();
    let successors = |b: usize| -> Vec<usize> {
        // Taken from the end.
        let mut v = cfg.succs[b].clone();
        v.extend(cfg.join(b));
        for l in &cfg.loops {
            if l.header == b {
                for x in (0..n).filter(|&x| l.blocks[x]) {
                    v.extend(cfg.succs[x].iter().copied().filter(|&s| !l.blocks[s]));
                }
            }
        }
        v
    };
    let mut seen = vec![false; n];
    let mut post = Vec::new();
    let mut stack = vec![(0, successors(0))];
    seen[0] = true;
    while let Some((b, succ)) = stack.last_mut() {
        if let Some(s) = succ.pop() {
            if !seen[s] {
                seen[s] = true;
                stack.push((s, successors(s)));
            }
        } else {
            post.push(*b);
            stack.pop();
        }
    }
    post.reverse();
    post
}
