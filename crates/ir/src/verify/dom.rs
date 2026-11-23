//! Cooper-Harvey-Kennedy iterative dominator tree for SSA dominance verification.

use super::*;

/// Cooper–Harvey–Kennedy dominator tree for SSA dominance verification.
pub(super) struct DomTree {
    idom: Vec<Option<usize>>,
    rpo_pos: Vec<Option<usize>>,
}

impl DomTree {
    pub(super) fn compute(n_blocks: usize, succs: &[Vec<usize>], preds: &[Vec<usize>]) -> Self {
        // Compute RPO from entry block 0:
        let mut visited = vec![false; n_blocks];
        let mut postorder = Vec::with_capacity(n_blocks);
        let mut stack: Vec<(usize, usize)> = Vec::new();
        if n_blocks > 0 {
            visited[0] = true;
            stack.push((0, 0));
            while let Some((b, si)) = stack.last_mut() {
                let b_val = *b;
                if *si < succs[b_val].len() {
                    let next = succs[b_val][*si];
                    *si += 1;
                    if !visited[next] {
                        visited[next] = true;
                        stack.push((next, 0));
                    }
                } else {
                    postorder.push(b_val);
                    stack.pop();
                }
            }
        }
        postorder.reverse();
        let rpo = postorder;

        let mut rpo_pos = vec![None; n_blocks];
        for (pos, &b) in rpo.iter().enumerate() {
            rpo_pos[b] = Some(pos);
        }

        let mut idom = vec![None; n_blocks];
        if !rpo.is_empty() {
            idom[0] = Some(0);
        }

        let intersect = |mut a: usize, mut b: usize, idom: &[Option<usize>], rpo_pos: &[Option<usize>]| -> usize {
            while a != b {
                while rpo_pos[a].unwrap() > rpo_pos[b].unwrap() {
                    a = idom[a].unwrap();
                }
                while rpo_pos[b].unwrap() > rpo_pos[a].unwrap() {
                    b = idom[b].unwrap();
                }
            }
            a
        };

        let mut changed = true;
        while changed {
            changed = false;
            for &b in rpo.iter().skip(1) {
                let mut new_idom: Option<usize> = None;
                for &p in &preds[b] {
                    if idom[p].is_some() {
                        new_idom = Some(match new_idom {
                            None => p,
                            Some(cur) => intersect(p, cur, &idom, &rpo_pos),
                        });
                    }
                }
                if idom[b] != new_idom {
                    idom[b] = new_idom;
                    changed = true;
                }
            }
        }

        Self { idom, rpo_pos }
    }

    #[inline]
    pub(super) fn is_reachable(&self, b: usize) -> bool {
        self.rpo_pos.get(b).copied().flatten().is_some()
    }

    #[inline]
    pub(super) fn dominates(&self, a: usize, mut b: usize) -> bool {
        if !self.is_reachable(a) || !self.is_reachable(b) {
            return false;
        }
        while b != a {
            match self.idom[b] {
                Some(parent) if parent != b => b = parent,
                _ => return false,
            }
        }
        true
    }
}
