//! A static checker for finished kernels (proposal 8, level 4).
//!
//! It re-checks, over the final instruction text and apart from the passes that produced it,
//! the rules nothing else checks:
//!
//! - **waits:** no register is read or overwritten while a memory result may still be on its
//!   way into it, on any path (a forward dataflow over the control-flow graph, formulated
//!   differently from the inserter: per register, the fewest vector loads issued after its
//!   load on any path);
//! - **the constant bus:** a VALU instruction reads at most two scalar values (SGPRs, VCC,
//!   EXEC, literals; one on GFX942), with at most one literal; a SALU instruction has at most
//!   one literal;
//! - **register bounds:** every register is below the counts in the descriptor and the
//!   metadata;
//! - **tuple alignment:** SGPR pairs start at even registers, quads at multiples of four;
//!   GFX942's VGPR tuples at even registers;
//! - **EXEC:** lanes come back into EXEC only from a register that holds, on every path, an
//!   EXEC saved earlier or an entry mask (lanes collected with `s_or` since it was set to 0);
//! - **GFX11 hazards:** a vector instruction reads a transcendental's result only after five vector
//!   instructions, or a second transcendental, or an `s_waitcnt_depctr`. The other GFX11 wave32
//!   hazards LLVM works around cannot arise from the instructions emitted (no VOPD or permlane
//!   instructions; the mask-write and partial-forwarding hazards are wave64 only), so the check
//!   is that none of those appear;
//! - **the GFX12 hazard:** after a vector instruction has read an SGPR (or the other of its
//!   pair) and something writes it, the next instruction to read it comes after an
//!   `s_wait_alu` for that kind of write, unless it is a scalar one and the write was not.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use obsidian_hsaco::{KernelDescriptor, KernelMeta};

use obsidian_isa_amdgpu::Arch;

use super::sim::{Program, SInst, Tok};

/// Registers as indices: SGPRs 0..106, VCC_LO 106, EXEC_LO 107, M0 108, VGPRs from 256.
fn regs(t: &Tok) -> Vec<usize> {
    match *t {
        Tok::S(r, n) => (r..r + n).collect(),
        Tok::V(r, n) => (256 + r..256 + r + n).collect(),
        Tok::VccLo | Tok::Vcc => vec![106],
        Tok::ExecLo | Tok::Exec => vec![107],
        Tok::M0 => vec![108],
        _ => Vec::new(),
    }
}

/// The family and the rest of the name of a vector memory instruction.
fn memory_op(op: &str) -> Option<(&str, &str)> {
    op.split_once('_').filter(|f| matches!(f.0, "global" | "flat" | "scratch" | "ds"))
}

/// Whether `op` runs on the unit for transcendental functions.
pub fn is_trans(op: &str) -> bool {
    ["v_exp_", "v_log_", "v_rcp_", "v_rsq_", "v_sqrt_", "v_sin_", "v_cos_"].iter().any(|t| op.starts_with(t))
}

fn is_valu(op: &str) -> bool {
    op.starts_with("v_")
}

/// How many leading operands an instruction writes.
pub fn ndefs(i: &SInst) -> usize {
    let op = i.op.as_str();
    if op.starts_with("v_cmpx_") {
        // (GFX942's write an SGPR pair too.)
        return usize::from(i.ops.len() == 3);
    }
    if op.starts_with("s_wait") || op.starts_with("s_barrier") || op.starts_with("s_cmp") || op.starts_with("s_cbranch") || op == "s_branch" || op == "s_endpgm" {
        return 0;
    }
    if let Some((_, rest)) = memory_op(op) {
        return usize::from(rest.starts_with("load") || rest.contains("_rtn_") || rest.starts_with("bpermute") || i.glc);
    }
    if op.starts_with("v_cmp_") {
        return usize::from(i.ops.len() == 3);
    }
    if matches!(op, "v_add_co_u32" | "v_sub_co_u32" | "v_mad_u64_u32" | "v_mad_i64_i32" | "v_div_scale_f32" | "v_div_scale_f64") {
        return 2;
    }
    if (op == "v_add_co_ci_u32" || op == "v_sub_co_ci_u32") && i.ops.len() == 5 {
        return 2;
    }
    usize::from(!i.ops.is_empty())
}

/// Registers an instruction writes implicitly.
fn implicit_defs(i: &SInst) -> Vec<usize> {
    let op = i.op.as_str();
    let mut d = Vec::new();
    if op.starts_with("v_cmpx_") || op.contains("_saveexec") {
        d.push(107);
    }
    if op.starts_with("v_cmp_") && i.ops.len() == 2 {
        d.push(106);
    }
    d
}

/// Registers an instruction reads implicitly.
fn implicit_uses(i: &SInst) -> Vec<usize> {
    let op = i.op.as_str();
    let mut u = Vec::new();
    if is_valu(op) || op.contains("_saveexec") || memory_op(op).is_some() || op == "s_cbranch_execnz" || op == "s_cbranch_execz" {
        u.push(107);
    }
    if op.starts_with("v_div_fmas_") || (op == "v_cndmask_b32" && i.ops.len() == 3) || ((op == "v_add_co_ci_u32" || op == "v_sub_co_ci_u32") && i.ops.len() == 4) {
        u.push(106);
    }
    u
}

fn is_inline_int(x: i64) -> bool {
    (-16..=64).contains(&x)
}

fn is_inline_float(x: f64) -> bool {
    [0.0, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0].contains(&x) || (x - 0.15915494309189535).abs() < 1e-9
}

/// The successors of instruction `k`.
fn succs(p: &Program, k: usize) -> Vec<usize> {
    let i = &p.insts[k];
    let op = i.op.as_str();
    match op {
        // (The code after a trap only halts.)
        "s_endpgm" | "s_trap" => Vec::new(),
        "s_branch" => vec![i.target.unwrap()],
        _ if op.starts_with("s_cbranch") => vec![k + 1, i.target.unwrap()],
        _ => vec![k + 1],
    }
}

#[derive(Clone, PartialEq, Debug)]
struct State {
    /// Per register: `Some(k)` while a vector load into it may be outstanding, `k` the fewest
    /// vector loads issued after it on any path here.
    vm: Vec<Option<u32>>,
    /// Per register: a scalar load into it may be outstanding.
    km: Vec<bool>,
    /// ... a group memory load.
    ds: Vec<bool>,
    /// GFX12, per SGPR and VCC: read by a vector instruction before; since then written by a
    /// scalar, by a vector instruction, with nothing that waits for it.
    copied: Vec<bool>,
    stale: [Vec<bool>; 2],
    /// Per register a transcendental wrote lately: the fewest vector, and transcendental,
    /// instructions since on any path.
    young: Vec<Option<(u32, u32)>>,
    /// Per register: what it holds on every path.
    holds: Vec<Holds>,
    /// The same for lanes of VGPRs that SGPRs are spilled to, by VGPR and lane.
    lanes: alloc::collections::BTreeMap<(usize, i64), Holds>,
}

#[derive(Copy, Clone, PartialEq, Debug)]
enum Holds {
    Other,
    /// EXEC as it was.
    Saved,
    /// Lanes that wait to enter a block.
    Entry,
}

impl State {
    fn new() -> Self {
        Self { vm: vec![None; 512], km: vec![false; 512], ds: vec![false; 512], copied: vec![false; 108], stale: [vec![false; 108], vec![false; 108]], young: vec![None; 512], holds: vec![Holds::Other; 512], lanes: Default::default() }
    }

    fn join(&mut self, o: &State) {
        for (a, b) in self.vm.iter_mut().zip(&o.vm) {
            *a = match (*a, *b) {
                (Some(x), Some(y)) => Some(x.min(y)),
                (x, None) | (None, x) => x,
            };
        }
        let flags = |s: &State| [&s.km, &s.ds, &s.copied, &s.stale[0], &s.stale[1]].map(|v| v.clone());
        let theirs = flags(o);
        let [s0, s1] = &mut self.stale;
        for (mine, theirs) in [&mut self.km, &mut self.ds, &mut self.copied, s0, s1].into_iter().zip(&theirs) {
            mine.iter_mut().zip(theirs).for_each(|(a, b)| *a |= *b);
        }
        for (a, b) in self.young.iter_mut().zip(&o.young) {
            *a = match (*a, *b) {
                (Some(x), Some(y)) => Some((x.0.min(y.0), x.1.min(y.1))),
                (x, None) | (None, x) => x,
            };
        }
        for (a, b) in self.holds.iter_mut().zip(&o.holds) {
            if a != b {
                *a = Holds::Other;
            }
        }
        self.lanes.retain(|k, a| o.lanes.get(k) == Some(a));
    }
}

impl State {
    /// The GFX12 hazard at `i`, which writes `defs`; takes the instruction in.
    fn sgpr_hazard(&mut self, i: &SInst, defs: &[usize]) -> Option<String> {
        let op = i.op.as_str();
        let valu = is_valu(op);
        if op.starts_with("s_load") {
            // Scalar memory instructions go through a path that waits for all of it.
            self.stale.iter_mut().for_each(|s| s.iter_mut().for_each(|r| *r = false));
            return None;
        }
        if !valu && memory_op(op).is_some() {
            return None;
        }
        let d = ndefs(i).min(i.ops.len());
        let scalar = |r: &usize| *r <= 106;
        let uses: Vec<usize> = i.ops[d..].iter().flat_map(regs).chain(implicit_uses(i)).filter(scalar).collect();
        // (The scalar unit knows of the vector unit's writes, and waits for them all.)
        if !valu {
            for &r in &uses {
                if self.copied[r] {
                    (0..107).filter(|&x| (x == 106) == (r == 106)).for_each(|x| self.stale[1][x] = false);
                }
            }
        }
        let bad = uses.iter().find(|&&r| self.stale[0][r] || self.stale[1][r]);
        let msg = bad.map(|&r| format!("{}: {} may be read before it is written (GFX12 hazard)", i.text, name(r)));
        for r in defs.iter().copied().filter(scalar) {
            self.stale[0][r] = !valu && self.copied[r];
            self.stale[1][r] = valu && self.copied[r];
        }
        if valu {
            for &r in &uses {
                // Copies are kept by pairs.
                self.copied[r] = true;
                self.copied[r ^ 1] = true;
            }
            // What this very instruction both reads and writes it has a copy of.
            defs.iter().copied().filter(|r| scalar(r) && self.copied[*r]).for_each(|r| self.stale[1][r] = true);
        }
        msg
    }
}

/// Checks one kernel; every problem found, as text.
pub fn check(p: &Program, kd: &KernelDescriptor, meta: &KernelMeta) -> Vec<String> {
    let mut errs = Vec::new();
    let n = p.insts.len();
    let gfx942 = p.arch == Arch::Gfx942;
    // GFX942: the VGPRs before the accumulation registers.
    let vgpr_limit = if gfx942 { ((kd.compute_pgm_rsrc3 & 0x3f) as usize + 1) * 4 } else { ((kd.compute_pgm_rsrc1 & 0x3f) as usize + 1) * 8 };
    let sgpr_end = if gfx942 { 102 } else { 106 };
    let mut max_v = 0usize;
    let mut max_s = 0usize;
    let mut vcc_used = false;

    // ---- per instruction
    for i in &p.insts {
        let op = i.op.as_str();
        for t in &i.ops {
            match *t {
                Tok::S(r, c) => {
                    max_s = max_s.max(r + c);
                    if (c == 2 && r % 2 != 0) || (c >= 4 && r % 4 != 0) {
                        errs.push(format!("{}: misaligned SGPR tuple s[{r}:{}]", i.text, r + c - 1));
                    }
                    if r + c > sgpr_end {
                        errs.push(format!("{}: SGPR past s{}", i.text, sgpr_end - 1));
                    }
                }
                Tok::V(r, c) => {
                    // `v_mad_u64_u32`'s addend reads a pair whose high dword may be garbage,
                    // but it still must be an allocated register.
                    max_v = max_v.max(r + c);
                    if gfx942 && c >= 2 && r % 2 != 0 {
                        errs.push(format!("{}: misaligned VGPR tuple v[{r}:{}]", i.text, r + c - 1));
                    }
                }
                Tok::VccLo | Tok::Vcc => vcc_used = true,
                _ => {}
            }
        }
        if op.starts_with("v_cmp_") && i.ops.len() == 2 || op == "v_cndmask_b32" && i.ops.len() == 3 {
            vcc_used = true;
        }
        let d = ndefs(i);
        let srcs = &i.ops[d.min(i.ops.len())..];
        let mut lits: Vec<String> = Vec::new();
        let mut scalars: Vec<usize> = Vec::new();
        for t in srcs {
            match *t {
                Tok::Int(x) if !is_inline_int(x) => {
                    let s = format!("{x}");
                    if !lits.contains(&s) {
                        lits.push(s);
                    }
                }
                Tok::Float(x) if !is_inline_float(x) => {
                    let s = format!("{x}");
                    if !lits.contains(&s) {
                        lits.push(s);
                    }
                }
                Tok::S(r, _) => {
                    if !scalars.contains(&r) {
                        scalars.push(r);
                    }
                }
                Tok::VccLo | Tok::Vcc | Tok::ExecLo | Tok::Exec | Tok::M0 => {
                    let r = regs(t)[0];
                    if !scalars.contains(&r) {
                        scalars.push(r);
                    }
                }
                _ => {}
            }
        }
        for r in implicit_uses(i) {
            if r == 106 && !scalars.contains(&r) {
                scalars.push(r);
            }
        }
        if lits.len() > 1 {
            errs.push(format!("{}: {} literals", i.text, lits.len()));
        }
        // (Both of `v_writelane_b32`'s scalar operands are exempt.)
        if is_valu(op) && !matches!(op, "v_readfirstlane_b32" | "v_readlane_b32" | "v_writelane_b32") && scalars.len() + lits.len() > if gfx942 { 1 } else { 2 } {
            errs.push(format!("{}: {} scalar values on the constant bus", i.text, scalars.len() + lits.len()));
        }
        if ["v_permlane", "v_dual_"].iter().any(|t| op.starts_with(t)) {
            errs.push(format!("{}: an instruction with GFX11 hazards the backend does not handle yet", i.text));
        }
    }
    if max_v > vgpr_limit {
        errs.push(format!("v{} used; the descriptor allows {vgpr_limit} VGPRs", max_v - 1));
    }
    if max_v as u32 > meta.vgpr_count {
        errs.push(format!("v{} used; the metadata says {} VGPRs", max_v - 1, meta.vgpr_count));
    }
    let s_need = max_s as u32 + if gfx942 { 6 } else if vcc_used { 2 } else { 0 };
    if s_need > meta.sgpr_count {
        errs.push(format!("{s_need} SGPRs used (with VCC); the metadata says {}", meta.sgpr_count));
    }

    // ---- dataflow: waits and EXEC masks
    let mut at: Vec<Option<State>> = vec![None; n + 1];
    at[0] = Some(State::new());
    let mut work: Vec<usize> = vec![0];
    let mut reported = vec![false; n];
    while let Some(k) = work.pop() {
        if k >= n {
            continue;
        }
        let mut st = at[k].clone().unwrap();
        let i = &p.insts[k];
        let op = i.op.as_str();
        let d = ndefs(i).min(i.ops.len());
        let mut msgs = Vec::new();
        if op == "s_wait_alu" {
            let [sa, va, va_vcc] = i.wait_alu;
            for r in 0..108 {
                st.stale[0][r] &= !sa;
                st.stale[1][r] &= !(if r == 106 { va_vcc } else { va });
            }
        } else if op == "s_waitcnt_depctr" {
            st.young.iter_mut().for_each(|r| *r = None);
        } else if op == "s_waitcnt" {
            if let Some(c) = i.vmcnt {
                for r in st.vm.iter_mut() {
                    if r.is_some_and(|x| x >= c) {
                        *r = None;
                    }
                }
            }
            if i.kmcnt {
                st.km.iter_mut().for_each(|r| *r = false);
            }
            if i.dscnt {
                st.ds.iter_mut().for_each(|r| *r = false);
            }
        } else {
            let mut touched: Vec<usize> = i.ops.iter().flat_map(regs).collect();
            touched.extend(implicit_uses(i));
            touched.extend(implicit_defs(i));
            // The addend's high dword of `v_mad_u64_u32` is not read for the result used.
            if op == "v_mad_u64_u32"
                && let Some(Tok::V(r, 2)) = i.ops.get(4)
            {
                touched.retain(|&x| x != 256 + r + 1);
            }
            for r in touched {
                if st.vm[r].is_some() || st.km[r] || st.ds[r] {
                    msgs.push(format!("{}: {} touched while a memory result may still be arriving", i.text, name(r)));
                }
            }
            // Results.
            let defs: Vec<usize> = i.ops[..d].iter().flat_map(regs).chain(implicit_defs(i)).collect();
            let family = memory_op(op).map_or("", |f| f.0);
            let vmem_load = matches!(family, "global" | "flat" | "scratch") && d == 1;
            let ds_load = matches!(family, "ds" | "flat") && d == 1;
            // (GFX942 counts its stores, atomics and cache operations there too.)
            let vmem_other = gfx942 && (matches!(family, "global" | "flat" | "scratch") || matches!(op, "buffer_inv" | "buffer_wbl2"));
            if vmem_load || vmem_other {
                for r in st.vm.iter_mut().flatten() {
                    *r += 1;
                }
            }
            for &r in &defs {
                if vmem_load {
                    st.vm[r] = Some(0);
                }
                st.km[r] |= op.starts_with("s_load");
                st.ds[r] |= ds_load;
            }
            if p.arch == Arch::Gfx12 {
                msgs.extend(st.sgpr_hazard(i, &defs));
            }
            if is_valu(op) && p.arch == Arch::Gfx11 {
                if let Some(r) = i.ops[d..].iter().flat_map(regs).find(|&r| st.young[r].is_some()) {
                    msgs.push(format!("{}: {} read while a transcendental may still compute it", i.text, name(r)));
                }
                let trans = is_trans(op);
                for r in st.young.iter_mut() {
                    *r = r.map(|y| (y.0 + 1, y.1 + u32::from(trans))).filter(|y| y.0 <= 5 && y.1 <= 1);
                }
                if trans {
                    defs.iter().for_each(|&r| st.young[r] = Some((0, 0)));
                }
            }
            let is_exec = |k: usize| i.ops.get(k).is_some_and(|t| matches!(t, Tok::ExecLo | Tok::Exec));
            let sgpr = |k: usize| if let Some(Tok::S(r, 1 | 2)) = i.ops.get(k) { Some(*r) } else { None };
            let held = |k: usize| sgpr(k).map_or(Holds::Other, |r| st.holds[r]);
            if is_exec(0) {
                let ok = match op.trim_end_matches("_b32").trim_end_matches("_b64") {
                    "s_or" => is_exec(1) && held(2) == Holds::Saved,
                    // The other side's lanes, or fewer of the active ones.
                    "s_and_not1" | "s_andn2" => is_exec(1) || is_exec(2) && held(1) == Holds::Saved,
                    "s_and" => is_exec(1) || is_exec(2),
                    "s_mov" => held(1) != Holds::Other,
                    _ => false,
                };
                if !ok {
                    msgs.push(format!("{}: takes EXEC from a register that does not hold a saved mask", i.text));
                }
            }
            let lane = match (i.ops.first(), i.ops.get(1), i.ops.get(2)) {
                (Some(Tok::V(v, 1)), _, Some(Tok::Int(l))) if op == "v_writelane_b32" => Some((*v, *l)),
                (_, Some(Tok::V(v, 1)), Some(Tok::Int(l))) if op == "v_readlane_b32" => Some((*v, *l)),
                _ => None,
            };
            if op == "v_writelane_b32" {
                match lane {
                    Some(k) => st.lanes.insert(k, held(1)),
                    None => None,
                };
            } else if let Some(Tok::V(v, n)) = i.ops.first() {
                st.lanes.retain(|k, _| !(*v..*v + *n).contains(&k.0));
            }
            let now = match (op.trim_end_matches("_b32").trim_end_matches("_b64"), sgpr(0)) {
                ("v_readlane", _) => lane.and_then(|k| st.lanes.get(&k).copied()).unwrap_or(Holds::Other),
                ("s_and_saveexec" | "s_or_saveexec", _) => Holds::Saved,
                ("s_mov", _) if is_exec(1) => Holds::Saved,
                ("s_mov", _) if i.ops.get(1) == Some(&Tok::Int(0)) => Holds::Entry,
                ("s_or", Some(d)) if sgpr(1) == Some(d) && st.holds[d] == Holds::Entry => Holds::Entry,
                _ => Holds::Other,
            };
            for &r in &defs {
                st.holds[r] = now;
            }
            // Before a backward branch nothing may be outstanding; nor at the end.
            let back = i.target.is_some_and(|t| t <= k);
            if back && (st.vm.iter().any(|r| r.is_some()) || st.km.iter().chain(&st.ds).any(|&r| r)) {
                msgs.push(format!("{}: a memory result may be outstanding at a backward branch", i.text));
            }
        }
        if !msgs.is_empty() && !reported[k] {
            reported[k] = true;
            errs.extend(msgs);
        }
        for s in succs(p, k) {
            match &mut at[s] {
                None => {
                    at[s] = Some(st.clone());
                    work.push(s);
                }
                Some(old) => {
                    let before = old.clone();
                    old.join(&st);
                    if *old != before {
                        work.push(s);
                    }
                }
            }
        }
    }
    errs
}

fn name(r: usize) -> String {
    match r {
        106 => String::from("vcc"),
        107 => String::from("exec"),
        108 => String::from("m0"),
        r if r >= 256 => format!("v{}", r - 256),
        r => format!("s{r}"),
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::*;

    fn kernels() -> Vec<String> {
        let mut v = super::super::control::sources();
        v.push(String::from(super::super::kernels::VECTOR_ADD));
        v.extend(super::super::suite::sources());
        v
    }

    /// Every test kernel passes, read from LLVM's disassembly when `OBSIDIAN_LLVM_BIN` is
    /// set and from our listing otherwise.
    #[test]
    fn every_kernel_passes_the_checker() {
        each_cpu(|_| check_every_kernel());
    }

    fn check_every_kernel() {
        for src in kernels() {
            let l = lower(&src);
            let k = &l.object.kernels[0];
            let p = super::super::sim::program(&l, &k.meta.name).unwrap();
            let errs = check(&p, &k.descriptor, &k.meta);
            assert!(errs.is_empty(), "{}\n{}", errs.join("\n"), l.asm);
        }
    }

    /// The checker finds what it is for: a dropped wait, an EXEC restore from the wrong
    /// mask, too many scalar operands, a misaligned pair, a register past the counts.
    #[test]
    fn the_checker_finds_broken_code() {
        if std::env::var("OBSIDIAN_AMDGPU_CPU").is_ok_and(|c| c != "gfx1100") {
            return;
        }
        let l = lower(super::super::kernels::VECTOR_ADD);
        let k = &l.object.kernels[0];
        let base = super::super::sim::Program::from_asm(Arch::Gfx11, &l.asm, "vector_add").unwrap();
        let broken = |edit: &dyn Fn(&mut Vec<String>)| -> Vec<String> {
            let mut lines: Vec<String> = l.asm.lines().map(String::from).collect();
            edit(&mut lines);
            let p = super::super::sim::Program::from_asm(Arch::Gfx11, &lines.join("\n"), "vector_add").unwrap();
            check(&p, &k.descriptor, &k.meta)
        };
        assert!(check(&base, &k.descriptor, &k.meta).is_empty());
        let has = |errs: Vec<String>, what: &str| assert!(errs.iter().any(|e| e.contains(what)), "expected `{what}` in {errs:?}");
        has(broken(&|ls| ls.retain(|x| !x.contains("vmcnt"))), "may still be arriving");
        has(broken(&|ls| ls.retain(|x| !x.contains("lgkmcnt"))), "may still be arriving");
        has(
            broken(&|ls| {
                let i = ls.iter().position(|x| x.contains("v_add_f32")).unwrap();
                ls[i] = String::from("\tv_fma_f32 v2, s0, s1, s4");
            }),
            "constant bus",
        );
        has(
            broken(&|ls| {
                let i = ls.iter().position(|x| x.contains("s_load_b128")).unwrap();
                ls[i] = ls[i].replace("s[4:7]", "s[5:8]");
            }),
            "misaligned",
        );
        has(
            broken(&|ls| {
                let i = ls.iter().position(|x| x.contains("v_add_f32")).unwrap();
                ls[i] = String::from("\tv_add_f32_e32 v2, v2, v40");
            }),
            "VGPRs",
        );
        has(
            broken(&|ls| {
                let i = ls.iter().position(|x| x.contains("s_endpgm")).unwrap();
                ls.insert(i, String::from("\ts_or_b32 exec_lo, exec_lo, s9"));
            }),
            "does not hold a saved mask",
        );
    }

    /// And the same for GFX12: each of its waits is needed somewhere, and missed when gone.
    #[test]
    fn the_checker_finds_missing_gfx12_waits() {
        each_cpu(|cpu| {
            if cpu == "gfx1201" {
                drop_each_wait();
            }
        });
    }

    fn drop_each_wait() {
        for wait in ["s_wait_loadcnt ", "s_wait_dscnt", "s_wait_kmcnt", "s_wait_alu"] {
            let mut missed = 0;
            for src in kernels() {
                let l = lower(&src);
                let k = &l.object.kernels[0];
                let less: Vec<&str> = l.asm.lines().filter(|x| !x.contains(wait)).collect();
                let p = super::super::sim::Program::from_asm(Arch::Gfx12, &less.join("\n"), &k.meta.name).unwrap();
                missed += usize::from(!check(&p, &k.descriptor, &k.meta).is_empty());
            }
            assert!(missed > 0, "no kernel needs {wait}");
        }
    }
}
