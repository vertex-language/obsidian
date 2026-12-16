//! GFX942 (CDNA 3): instruction selection writes GFX11 instructions, and [`translate`] makes
//! them GFX942's before register allocation, where some need registers GFX11 does without;
//! [`insert_nops`] adds, after allocation, the wait states GFX9 does not keep by itself.
//!
//! What differs, besides names (`global_load_b32` is `global_load_dword`, `v_add_nc_u32` is
//! `v_add_u32`):
//!
//! - There is no `null` register: a carry or `v_mad_u64_u32`'s unused SGPR result gets one.
//! - `v_cmpx_*` writes its result to an SGPR pair as well as EXEC.
//! - `ds_cmpst_*` takes the value to compare with before the new one.
//! - Waits: one `s_waitcnt` with GFX9's fields; stores count in `vmcnt` (there is no
//!   `vscnt`), in order with the loads.
//! - The constant bus takes one value, and VOP3 no literal: [`crate::mir::legalize`].
//! - VGPR tuples start at an even register: [`crate::regalloc`].

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use obsidian_isa_amdgpu::{code, Arch, Fmt, Inst, Op, Operand};

use crate::emit::PItem;
use crate::mir::{Class, Item, MFunc, Opnd};

/// GFX11's `s_waitcnt` immediate (`expcnt` 2:0, `lgkmcnt` 9:4, `vmcnt` 15:10) as GFX9's
/// (`vmcnt` 3:0 and 15:14, `expcnt` 6:4, `lgkmcnt` 11:8).
pub fn waitcnt(gfx11: u16) -> u16 {
    let (exp, lgkm, vm) = (gfx11 & 7, (gfx11 >> 4 & 63).min(15), gfx11 >> 10 & 63);
    vm & 15 | (vm >> 4) << 14 | exp << 4 | lgkm << 8
}

/// GFX9's `s_waitcnt` immediate: at most `vm` vector memory accesses and `lgkm` LDS, scalar
/// memory and message results left.
pub fn waitcnt9(vm: u16, lgkm: u16) -> u16 {
    let vm = vm.min(63);
    vm & 15 | (vm >> 4) << 14 | 7 << 4 | lgkm.min(15) << 8
}

/// The counts a GFX9 `s_waitcnt` immediate leaves: `vmcnt`, `lgkmcnt`.
pub fn waitcnt9_counts(simm: u16) -> (u16, u16) {
    (simm & 15 | (simm >> 14 & 3) << 4, simm >> 8 & 15)
}

/// Makes every instruction of `f` GFX942's.
pub fn translate(f: &mut MFunc) -> Result<(), String> {
    let items = core::mem::take(&mut f.items);
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Item::Inst(mut i) = item else {
            out.push(item);
            continue;
        };
        match i.op.arch() {
            Arch::Gfx942 => {}
            Arch::Gfx12 => return Err(format!("{} is a GFX12 instruction (internal error)", i.op.name())),
            Arch::Gfx11 => {
                let name = i.op.name();
                match name {
                    "s_waitcnt" => i.m.simm = waitcnt(i.m.simm),
                    "s_waitcnt_vscnt" => {
                        i.ops[0] = Opnd::None;
                        i.ndefs = 0;
                        i.m.simm = waitcnt9(0, 15);
                    }
                    _ => {}
                }
                let new = match name {
                    "s_waitcnt_vscnt" | "s_waitcnt" => Op::on(Arch::Gfx942, "s_waitcnt"),
                    _ => i.op.to_gfx942(),
                };
                let new = new.ok_or_else(|| format!("{name} has no GFX942 equivalent yet"))?;
                if name.starts_with("v_cmpx_") {
                    // The result goes to an SGPR pair too.
                    let r = f.vreg(Class::S, 2);
                    let n = i.ops.len();
                    i.ops.copy_within(0..n - 1, 1);
                    i.ops[0] = Opnd::Virt { r, lo: 0, n: 2 };
                    i.ndefs = 1;
                }
                if name.starts_with("ds_cmpstore") {
                    // `[dst,] addr, new, cmp` is `[dst,] addr, cmp, new`.
                    let d = i.ndefs as usize + 1;
                    i.ops.swap(d, d + 1);
                }
                i.op = new;
            }
        }
        // A result nothing reads.
        for k in 0..i.ndefs as usize {
            if i.ops[k] == Opnd::Phys(Operand::special(code::NULL)) {
                let w = if k == 0 && i.op.name().starts_with("s_") { 1 } else { 2 };
                i.ops[k] = Opnd::Virt { r: f.vreg(Class::S, w), lo: 0, n: w };
            }
        }
        if i.ops.contains(&Opnd::Phys(Operand::special(code::NULL))) {
            return Err(format!("{} reads `null`, which GFX9 does not have (internal error)", i.op.name()));
        }
        out.push(Item::Inst(i));
    }
    f.items = out;
    Ok(())
}

// ---- hazards ----------------------------------------------------------------------------

/// What a recent instruction did that a later one may depend on too soon.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum Kind {
    /// A VALU instruction wrote these SGPRs (VCC, EXEC included).
    ValuSgpr,
    /// A VALU instruction wrote these VGPRs.
    ValuVgpr,
    /// A transcendental instruction wrote these VGPRs.
    Trans,
    /// A VALU instruction wrote part of these VGPRs (`op_sel` destination, `v_fma_mixlo`).
    DstSel,
    /// A flat store of more than 64 bits reads these VGPRs.
    WideStore,
    /// A SALU instruction wrote M0.
    SaluM0,
}

/// One such event, `age` wait states ago (0: the instruction before).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct Event {
    kind: Kind,
    lo: u16,
    hi: u16,
    age: u8,
}

/// The longest wait any rule asks for.
const WINDOW: u8 = 5;

/// A run of memory instructions of one kind (LLVM's soft clause): with XNACK on, the hardware
/// may replay any of them, so none may write a register that one of them reads.
#[derive(Clone, Default, Eq, PartialEq)]
struct Clause {
    smem: bool,
    vmem: bool,
    defs: Vec<u16>,
    uses: Vec<u16>,
}

#[derive(Clone, Default, Eq, PartialEq)]
struct State {
    events: Vec<Event>,
    clause: Clause,
}

impl State {
    fn merge(&mut self, o: &State) {
        for e in &o.events {
            match self.events.iter_mut().find(|x| (x.kind, x.lo, x.hi) == (e.kind, e.lo, e.hi)) {
                Some(x) => x.age = x.age.min(e.age),
                None => self.events.push(*e),
            }
        }
        self.clause.smem |= o.clause.smem;
        self.clause.vmem |= o.clause.vmem;
        for r in &o.clause.defs {
            if !self.clause.defs.contains(r) {
                self.clause.defs.push(*r);
            }
        }
        for r in &o.clause.uses {
            if !self.clause.uses.contains(r) {
                self.clause.uses.push(*r);
            }
        }
    }

    /// `n` wait states pass.
    fn age(&mut self, n: u8) {
        for e in &mut self.events {
            e.age = e.age.saturating_add(n);
        }
        self.events.retain(|e| e.age < WINDOW);
    }

    /// Wait states still needed before something reads `regs` that a `kind` event wrote within
    /// `limit`.
    fn need(&self, kind: Kind, regs: &core::ops::Range<usize>, limit: u8) -> u8 {
        self.events
            .iter()
            .filter(|e| e.kind == kind && usize::from(e.lo) < regs.end && regs.start < usize::from(e.hi))
            .map(|e| limit.saturating_sub(e.age))
            .max()
            .unwrap_or(0)
    }
}

fn is_trans(name: &str) -> bool {
    ["v_exp_", "v_log_", "v_rcp_", "v_rsq_", "v_sqrt_", "v_sin_", "v_cos_"].iter().any(|p| name.starts_with(p))
}

fn is_vmem(fmt: Fmt) -> bool {
    matches!(fmt, Fmt::Flat | Fmt::Global | Fmt::Scratch | Fmt::Mubuf)
}

/// The SGPR codes (VCC and EXEC too, M0 aside) in `r`.
fn sgprs(r: &core::ops::Range<usize>) -> bool {
    r.start < 128 && r.start != usize::from(code::M0)
}

const VCC: core::ops::Range<usize> = code::VCC_LO as usize..code::VCC_LO as usize + 2;
const EXEC: core::ops::Range<usize> = code::EXEC_LO as usize..code::EXEC_LO as usize + 2;
const M0: core::ops::Range<usize> = code::M0 as usize..code::M0 as usize + 1;

/// The wait states `inst` needs after what `st` holds, and the clause break.
fn wait_states(st: &State, inst: &Inst) -> u8 {
    let name = inst.op.name();
    let fmt = inst.op.fmt();
    let (defs, uses) = crate::emit::defs_uses(inst);
    let regs = |ops: &[Operand]| ops.iter().map(|&o| crate::emit::regs_of(o)).filter(|r| !r.is_empty()).collect::<Vec<_>>();
    let (defs, uses) = (regs(&defs), regs(&uses));
    let mut need = 0u8;
    if is_valu(inst) {
        for u in &uses {
            if sgprs(u) {
                need = need.max(st.need(Kind::ValuSgpr, u, 2));
            } else if !is_trans(name) {
                need = need.max(st.need(Kind::Trans, u, 1));
            }
        }
        for r in uses.iter().chain(&defs) {
            need = need.max(st.need(Kind::DstSel, r, 1));
        }
        for d in defs.iter().filter(|d| !sgprs(d)) {
            need = need.max(st.need(Kind::WideStore, d, 2));
        }
        if name.starts_with("v_div_fmas") {
            need = need.max(st.need(Kind::ValuSgpr, &VCC, 4));
        }
        if matches!(name, "v_readlane_b32" | "v_readfirstlane_b32" | "v_writelane_b32") {
            need = need.max(st.need(Kind::ValuSgpr, &EXEC, 4));
            if name != "v_writelane_b32"
                && let Some(src) = uses.first()
            {
                need = need.max(st.need(Kind::ValuVgpr, src, 1));
            }
            // The lane select.
            if name != "v_readfirstlane_b32"
                && let Some(sel) = uses.iter().skip(1).find(|r| sgprs(r))
            {
                need = need.max(st.need(Kind::ValuSgpr, sel, 4));
            }
        }
    }
    if is_vmem(fmt) {
        for u in uses.iter().filter(|u| sgprs(u)).chain([&EXEC]) {
            need = need.max(st.need(Kind::ValuSgpr, u, 5));
        }
    }
    if matches!(name, "s_sendmsg" | "s_sendmsghalt" | "s_ttracedata") {
        need = need.max(st.need(Kind::SaluM0, &M0, 1));
    }
    // A soft clause this would join, and could not.
    let smem = fmt == Fmt::Smem;
    let vmem = is_vmem(fmt);
    let c = &st.clause;
    if (smem && c.smem || vmem && c.vmem) && !c.defs.is_empty() {
        // (A store, an atomic or a cache operation: LLVM starts a new clause at each.)
        let store = !name.contains("_load");
        let flat = |rs: &[core::ops::Range<usize>]| rs.iter().flat_map(|r| r.clone()).map(|r| r as u16).collect::<Vec<_>>();
        let (d, u) = (flat(&defs), flat(&uses));
        let all_defs: Vec<u16> = c.defs.iter().chain(&d).copied().collect();
        let all_uses: Vec<u16> = c.uses.iter().chain(&u).copied().collect();
        if store || all_defs.iter().any(|r| all_uses.contains(r)) {
            need = need.max(1);
        }
    }
    need
}

/// `st` after `inst`, which `nops` wait states went before.
fn step(st: &mut State, inst: &Inst, nops: u8) {
    if nops > 0 {
        st.age(nops);
        st.clause = Clause::default();
    }
    let name = inst.op.name();
    let fmt = inst.op.fmt();
    let (defs, uses) = crate::emit::defs_uses(inst);
    let regs = |ops: &[Operand]| ops.iter().map(|&o| crate::emit::regs_of(o)).filter(|r| !r.is_empty()).collect::<Vec<_>>();
    let (mut defs, uses) = (regs(&defs), regs(&uses));
    // Clauses: memory instructions of one kind in a row.
    let smem = fmt == Fmt::Smem;
    let vmem = is_vmem(fmt);
    if (smem && st.clause.smem) || (vmem && st.clause.vmem) {
    } else {
        st.clause = Clause { smem, vmem, ..Clause::default() };
    }
    if smem || vmem {
        for r in defs.iter().flat_map(|r| r.clone()) {
            st.clause.defs.push(r as u16);
        }
        for r in uses.iter().flat_map(|r| r.clone()) {
            st.clause.uses.push(r as u16);
        }
    }
    // The instruction's own wait state (`s_nop n` is n + 1).
    let states = if name == "s_nop" { (inst.m.simm & 15) as u8 + 1 } else { 1 };
    st.age(states);
    let mut add = |kind: Kind, r: &core::ops::Range<usize>| st.events.push(Event { kind, lo: r.start as u16, hi: r.end as u16, age: 0 });
    if is_valu(inst) {
        if name.starts_with("v_cmpx_") {
            defs.push(EXEC);
        }
        for d in &defs {
            if sgprs(d) {
                add(Kind::ValuSgpr, d);
            } else {
                add(Kind::ValuVgpr, d);
                if is_trans(name) {
                    add(Kind::Trans, d);
                }
                let dst_hi = inst.m.op_sel & 8 != 0 && fmt != Fmt::Vop3p;
                if dst_hi || name.starts_with("v_fma_mixlo") || name.starts_with("v_fma_mixhi") {
                    add(Kind::DstSel, d);
                }
            }
        }
    } else if matches!(fmt, Fmt::Sop1 | Fmt::Sop2 | Fmt::Sopk) && defs.iter().any(|d| d.start == usize::from(code::M0)) {
        add(Kind::SaluM0, &M0);
    }
    if matches!(fmt, Fmt::Flat | Fmt::Global | Fmt::Scratch) && defs.is_empty() {
        for u in uses.iter().filter(|u| u.start >= 256 && u.len() > 2) {
            add(Kind::WideStore, u);
        }
    }
}

/// Inserts the `s_nop`s that GFX942 needs between dependent instructions it does not
/// interlock (LLVM's `GCNHazardRecognizer` for GFX940): see [`Kind`] and [`Clause`].
pub fn insert_nops(items: Vec<PItem>) -> Vec<PItem> {
    let labels = items.iter().filter_map(|i| if let PItem::Label(l) = i { Some(*l as usize + 1) } else { None }).max().unwrap_or(0);
    let targets = items.iter().filter_map(|i| if let PItem::Inst { target: Some(t), .. } = i { Some(*t as usize + 1) } else { None }).max().unwrap_or(0);
    let mut at = alloc::vec![State::default(); labels.max(targets)];
    let mut pass = |emit: &mut dyn FnMut(&PItem, u8)| -> bool {
        let mut changed = false;
        let mut st = State::default();
        for item in &items {
            let mut nops = 0;
            match item {
                PItem::Label(l) => {
                    let old = at[*l as usize].clone();
                    at[*l as usize].merge(&st);
                    changed |= at[*l as usize] != old;
                    st = at[*l as usize].clone();
                }
                PItem::Inst { inst, target, .. } => {
                    nops = wait_states(&st, inst);
                    step(&mut st, inst, nops);
                    if let Some(t) = target {
                        let old = at[*t as usize].clone();
                        at[*t as usize].merge(&st);
                        changed |= at[*t as usize] != old;
                    }
                    if matches!(inst.op.name(), "s_branch" | "s_endpgm" | "s_setpc_b64") {
                        st = State::default();
                    }
                }
            }
            emit(item, nops);
        }
        changed
    };
    while pass(&mut |_, _| {}) {}
    let mut out = Vec::with_capacity(items.len());
    pass(&mut |item, nops| {
        if nops > 0 {
            out.push(nop(nops));
        }
        out.push(item.clone());
    });
    out
}

fn nop(states: u8) -> PItem {
    let mut inst = Inst::new(Op::on(Arch::Gfx942, "s_nop").expect("s_nop"), &[]);
    inst.m.simm = u16::from(states) - 1;
    PItem::Inst { inst, target: None, reloc: None }
}

fn is_valu(i: &Inst) -> bool {
    matches!(i.op.fmt(), Fmt::Vop1 | Fmt::Vop2 | Fmt::Vopc | Fmt::Vop3 | Fmt::Vop3b | Fmt::Vop3p)
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use obsidian_isa_amdgpu::{parse_inst_for, Arch};

    use super::insert_nops;
    use crate::emit::PItem;

    /// The `s_nop`s the pass puts into `code`, as (index of the instruction they precede, wait
    /// states).
    fn nops(code: &[&str]) -> Vec<(usize, u16)> {
        let items: Vec<PItem> = code
            .iter()
            .map(|l| PItem::Inst { inst: parse_inst_for(Arch::Gfx942, l).unwrap_or_else(|e| panic!("{l}: {e:?}")), target: None, reloc: None })
            .collect();
        let mut out = Vec::new();
        let mut k = 0;
        for item in insert_nops(items) {
            let PItem::Inst { inst, .. } = item else { continue };
            if inst.op.name() == "s_nop" && !code[k].starts_with("s_nop") {
                out.push((k, inst.m.simm + 1));
            } else {
                k += 1;
            }
        }
        out
    }

    #[test]
    fn valu_sgpr_write_then_read() {
        // A compare's mask to a select: 2 wait states; one instruction between leaves 1.
        assert_eq!(nops(&["v_cmp_gt_u32_e64 s[0:1], v1, v2", "v_cndmask_b32_e64 v3, v4, v5, s[0:1]"]), [(1, 2)]);
        assert_eq!(nops(&["v_cmp_gt_u32_e64 s[0:1], v1, v2", "v_mov_b32_e32 v6, v7", "v_cndmask_b32_e64 v3, v4, v5, s[0:1]"]), [(2, 1)]);
        // A carry.
        assert_eq!(nops(&["v_add_co_u32_e32 v0, vcc, v1, v2", "v_addc_co_u32_e32 v3, vcc, v4, v5, vcc"]), [(1, 2)]);
        // An SGPR written by the scalar unit is no hazard.
        assert_eq!(nops(&["s_mov_b32 s0, 1", "v_add_u32_e32 v0, s0, v1"]), []);
    }

    #[test]
    fn exec_and_sgprs_to_memory() {
        assert_eq!(nops(&["v_cmpx_gt_u32_e32 vcc, v1, v2", "global_load_dword v3, v[4:5], off"]), [(1, 5)]);
        assert_eq!(nops(&["v_readfirstlane_b32 s2, v0", "global_load_dword v3, v1, s[2:3]"]), [(1, 5)]);
        assert_eq!(nops(&["v_cmpx_gt_u32_e32 vcc, v1, v2", "v_readfirstlane_b32 s0, v3"]), [(1, 4)]);
    }

    #[test]
    fn lanes_trans_and_fmas() {
        assert_eq!(nops(&["v_add_u32_e32 v0, v1, v2", "v_readfirstlane_b32 s0, v0"]), [(1, 1)]);
        assert_eq!(nops(&["v_add_u32_e32 v0, v1, v2", "v_readfirstlane_b32 s0, v3"]), []);
        assert_eq!(nops(&["v_rcp_f32_e32 v0, v1", "v_mul_f32_e32 v2, v0, v3"]), [(1, 1)]);
        assert_eq!(nops(&["v_rcp_f32_e32 v0, v1", "v_rsq_f32_e32 v2, v0"]), []);
        assert_eq!(nops(&["v_div_scale_f32 v0, vcc, v1, v2, v1", "v_div_fmas_f32 v3, v0, v4, v5"]), [(1, 4)]);
        assert_eq!(nops(&["v_readfirstlane_b32 s4, v0", "v_readlane_b32 s5, v1, s4"]), [(1, 4)]);
    }

    #[test]
    fn soft_clauses() {
        // The second load overwrites the first one's address.
        assert_eq!(nops(&["global_load_dword v2, v[0:1], off", "global_load_dword v0, v[4:5], off"]), [(1, 1)]);
        assert_eq!(nops(&["global_load_dword v2, v[0:1], off", "global_load_dword v3, v[4:5], off"]), []);
        // A store after a load.
        assert_eq!(nops(&["global_load_dword v2, v[0:1], off", "global_store_dword v[4:5], v6, off"]), [(1, 1)]);
        assert_eq!(nops(&["s_load_dwordx2 s[2:3], s[0:1], 0x0", "s_load_dword s0, s[0:1], 0x8"]), [(1, 1)]);
        assert_eq!(nops(&["s_load_dwordx2 s[2:3], s[0:1], 0x0", "s_load_dword s4, s[0:1], 0x8"]), []);
        // A load writing its own address is no hazard alone.
        assert_eq!(nops(&["s_load_dwordx2 s[0:1], s[0:1], 0x0"]), []);
    }

    #[test]
    fn wide_store_data() {
        assert_eq!(nops(&["global_store_dwordx4 v[0:1], v[2:5], off", "v_mov_b32_e32 v3, 0"]), [(1, 2)]);
        assert_eq!(nops(&["global_store_dwordx2 v[0:1], v[2:3], off", "v_mov_b32_e32 v3, 0"]), []);
    }
}
