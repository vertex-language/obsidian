//! After allocation: physical instructions, VALU encoding choice, wait insertion, branch
//! offsets, bytes and assembly text.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt::Write;

use obsidian_isa_amdgpu::{code, encode, Arch, Fmt, Inst, Op, Operand};

use obsidian_hsaco::Fixup;

use crate::mir::{Item, MFunc, Reloc};
use crate::regalloc::{resolve, Assignment};
use crate::AmdgpuError;

/// One instruction or label of the final stream.
#[derive(Clone, Debug)]
pub enum PItem {
    Label(u32),
    Inst { inst: Inst, target: Option<u32>, reloc: Option<Reloc> },
}


/// Physical instructions of `arch`, each VALU one in its shortest encoding.
pub fn lower(f: &MFunc, a: &Assignment, arch: Arch) -> Vec<PItem> {
    let mut out = Vec::new();
    for item in &f.items {
        match item {
            Item::Label(l) => out.push(PItem::Label(*l)),
            Item::Inst(i) => {
                let ops: Vec<Operand> = i.ops.iter().map(|&o| resolve(o, a)).collect();
                let n = ops.iter().rposition(|o| !o.is_none()).map_or(0, |k| k + 1);
                let op = match i.op.arch() {
                    Arch::Gfx11 if arch == Arch::Gfx12 => i.op.to_gfx12().expect("an instruction GFX12 has"),
                    // (Copies made after translation.)
                    Arch::Gfx11 if arch == Arch::Gfx942 => i.op.to_gfx942().expect("an instruction GFX942 has"),
                    _ => i.op,
                };
                let mut inst = Inst::new(op, &ops[..n]).with(i.m);
                if op.fmt().has_e64() {
                    inst = inst.e64().shrink();
                }
                // A copy to itself does nothing.
                if matches!(i.op.name(), "v_mov_b32" | "s_mov_b32" | "s_mov_b64") && inst.ops[0] == inst.ops[1] {
                    continue;
                }
                out.push(PItem::Inst { inst, target: i.target, reloc: i.reloc });
            }
        }
    }
    out
}

// ---- waits ----------------------------------------------------------------------------

/// The vector memory load that fills a register.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
enum Vmem {
    #[default]
    No,
    /// By issue number (they return in order).
    At(u32),
    /// Issued on a path that is not the only way here: wait for all.
    Any,
}

/// The loads that may still write a register. GFX11 has one counter, `lgkmcnt`, for the first
/// two kinds, GFX12 one each.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
struct Pend {
    /// A scalar memory result or a message's (`kmcnt`; may return out of order).
    km: bool,
    /// A group memory load (`dscnt`).
    ds: bool,
    /// A vector memory load (`vmcnt`, `loadcnt`). A flat load is of both kinds.
    vm: Vmem,
}

/// What to wait for: at most this many vector loads left, and all results of the others.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
struct Need {
    km: bool,
    ds: bool,
    vm: Option<u32>,
}

#[derive(Clone)]
struct WaitState {
    /// Per register code (SGPRs, VCC, then VGPRs at 256..).
    regs: Vec<Pend>,
    /// Vector loads issued so far on this path.
    vm_issued: u32,
    /// A flat load may be outstanding. It counts on both counters, and may come back from
    /// group memory before older loads do: the vector loads are not in order then.
    flat: bool,
}

impl WaitState {
    fn new() -> Self {
        Self { regs: vec![Pend::default(); 512], vm_issued: 0, flat: false }
    }

    fn merge(&mut self, o: &WaitState) {
        for (a, b) in self.regs.iter_mut().zip(&o.regs) {
            let vm = if a.vm == Vmem::No && b.vm == Vmem::No { Vmem::No } else { Vmem::Any };
            *a = Pend { km: a.km | b.km, ds: a.ds | b.ds, vm };
        }
        self.vm_issued = self.vm_issued.max(o.vm_issued);
        self.flat |= o.flat;
    }

    /// What is left to come after waiting for `n`.
    fn retire(&mut self, n: Need) {
        let issued = self.vm_issued;
        for r in self.regs.iter_mut() {
            r.km &= !n.km;
            r.ds &= !n.ds;
            r.vm = match (r.vm, n.vm) {
                (Vmem::Any, Some(0)) => Vmem::No,
                (Vmem::At(k), Some(n)) if issued - k > n => Vmem::No,
                (x, _) => x,
            };
        }
        self.flat &= n.vm != Some(0);
    }

    /// The wait that lets every load still under way finish.
    fn all(&self) -> Need {
        let any = |f: fn(&Pend) -> bool| self.regs.iter().any(f);
        Need { km: any(|r| r.km), ds: any(|r| r.ds), vm: any(|r| r.vm != Vmem::No).then_some(0) }
    }
}

/// Registers an operand covers, as indices into [`WaitState::regs`].
pub(crate) fn regs_of(o: Operand) -> core::ops::Range<usize> {
    match o {
        Operand::Reg { code, count } if !(128..code::VGPR0).contains(&code) => {
            let c = if code >= code::VGPR0 { 256 + (code - code::VGPR0) as usize } else { code as usize };
            c..c + count as usize
        }
        _ => 0..0,
    }
}

/// The registers an instruction writes, with a load's memory result separate.
pub(crate) fn defs_uses(inst: &Inst) -> (Vec<Operand>, Vec<Operand>) {
    let name = inst.op.name();
    let n = inst.num_ops();
    let nd = match inst.op.fmt() {
        Fmt::Sop1 | Fmt::Sop2 | Fmt::Sopk => usize::from(!name.starts_with("s_cmp")).min(n),
        Fmt::Smem => usize::from(name.starts_with("s_load") || name.starts_with("s_buffer_load")),
        Fmt::Flat | Fmt::Global | Fmt::Scratch => usize::from(name.contains("_load") || name.contains("atomic") && (inst.m.glc || inst.m.th & 1 != 0)),
        // (GFX9 says `ds_read` for a load.)
        Fmt::Ds => usize::from(name.contains("load") || name.starts_with("ds_read") || name.contains("_rtn_") || name.contains("permute")),
        _ => inst.num_dsts(),
    };
    let ops: Vec<Operand> = inst.ops[..n].to_vec();
    let (d, u) = ops.split_at(nd.min(n));
    let mut u = u.to_vec();
    u.retain(|o| !o.is_none());
    (d.to_vec(), u)
}

/// The instructions that wait for `n`.
fn wait_for(n: Need, arch: Arch) -> Vec<PItem> {
    let one = |name: &str, simm: u16| {
        let mut inst = Inst::new(Op::on(arch, name).expect("a wait"), &[]);
        inst.m.simm = simm;
        PItem::Inst { inst, target: None, reloc: None }
    };
    let mut out = Vec::new();
    if arch == Arch::Gfx942 {
        if n != Need::default() {
            out.push(one("s_waitcnt", crate::gfx9::waitcnt9(n.vm.unwrap_or(63) as u16, if n.km || n.ds { 0 } else { 15 })));
        }
        return out;
    }
    if arch == Arch::Gfx11 {
        // expcnt 2:0, lgkmcnt 9:4, vmcnt 15:10.
        let lgkm = if n.km || n.ds { 0 } else { 63 };
        if n != Need::default() {
            out.push(one("s_waitcnt", (n.vm.unwrap_or(63).min(63) as u16) << 10 | lgkm << 4 | 7));
        }
        return out;
    }
    match n.vm {
        Some(0) if n.ds => out.push(one("s_wait_loadcnt_dscnt", 0)),
        vm => {
            out.extend(vm.map(|k| one("s_wait_loadcnt", k.min(63) as u16)));
            out.extend(n.ds.then(|| one("s_wait_dscnt", 0)));
        }
    }
    out.extend(n.km.then(|| one("s_wait_kmcnt", 0)));
    out
}

/// What a wait that instruction selection wrote waits for, if `inst` is one for loads.
fn waits_for(inst: &Inst) -> Option<Need> {
    let m = inst.m.simm;
    let count = |n: u16| (n < 63).then_some(u32::from(n));
    Some(match inst.op.name() {
        "s_waitcnt" if inst.op.arch() == Arch::Gfx942 => {
            let (vm, lgkm) = crate::gfx9::waitcnt9_counts(m);
            Need { km: lgkm == 0, ds: lgkm == 0, vm: count(vm) }
        }
        "s_waitcnt" => Need { km: m >> 4 & 63 == 0, ds: m >> 4 & 63 == 0, vm: count(m >> 10) },
        "s_wait_loadcnt" => Need { vm: count(m), ..Need::default() },
        "s_wait_dscnt" => Need { ds: m == 0, ..Need::default() },
        "s_wait_loadcnt_dscnt" => Need { ds: m & 63 == 0, vm: count(m >> 8 & 63), ..Need::default() },
        _ => return None,
    })
}

/// Inserts a wait before every instruction that reads or overwrites a register whose
/// memory result may not have arrived, and before each backward branch for every pending
/// result (so a loop header never inherits a count that depends on the trip).
pub fn insert_waits(items: Vec<PItem>, labels: u32, arch: Arch) -> Vec<PItem> {
    // Which labels are reached by a forward branch (their states merge).
    let mut at_label: Vec<Option<WaitState>> = vec![None; labels as usize];
    let mut out = Vec::with_capacity(items.len());
    let mut st = WaitState::new();
    let mut seen_label = vec![false; labels as usize];
    let mut reachable = true;
    for item in items {
        match item {
            PItem::Label(l) => {
                seen_label[l as usize] = true;
                if let Some(o) = at_label[l as usize].take() {
                    if reachable {
                        st.merge(&o);
                    } else {
                        st = o;
                    }
                    // Another path joins: vector counts are no longer exact.
                    for r in st.regs.iter_mut() {
                        if let Vmem::At(_) = r.vm {
                            r.vm = Vmem::Any;
                        }
                    }
                }
                reachable = true;
                out.push(PItem::Label(l));
            }
            // A wait that orders memory.
            PItem::Inst { inst, target, reloc } if waits_for(&inst).is_some() => {
                st.retire(waits_for(&inst).unwrap_or_default());
                out.push(PItem::Inst { inst, target, reloc });
            }
            PItem::Inst { inst, target, reloc } => {
                let (defs, uses) = defs_uses(&inst);
                let mut need = Need::default();
                for o in uses.iter().chain(&defs) {
                    for r in regs_of(*o) {
                        let p = st.regs[r];
                        need.km |= p.km;
                        need.ds |= p.ds;
                        let vm = match p.vm {
                            Vmem::No => None,
                            Vmem::At(k) => Some(st.vm_issued - k - 1),
                            Vmem::Any => Some(0),
                        };
                        need.vm = need.vm.into_iter().chain(vm).min();
                    }
                }
                if target.is_some_and(|t| seen_label[t as usize]) {
                    need = st.all();
                }
                // A load still under way must not fill a cache after it was invalidated. (LLVM is
                // not sure that this is needed, and does it. On GFX12 the invalidate is in order
                // with the loads, and counted as one. GFX942's write-back is not an invalidate.)
                if inst.op.fmt() == Fmt::Mubuf && inst.op.name() != "buffer_wbl2" && st.all().vm.is_some() {
                    need.vm = Some(0);
                }
                if st.flat {
                    need.vm = need.vm.map(|_| 0);
                }
                if need != Need::default() {
                    out.extend(wait_for(need, arch));
                    st.retire(need);
                }
                let name = inst.op.name();
                let fmt = inst.op.fmt();
                let is_load = !defs.is_empty()
                    && (matches!(fmt, Fmt::Smem | Fmt::Flat | Fmt::Global | Fmt::Scratch | Fmt::Ds) || name.starts_with("s_sendmsg_rtn"));
                for o in &defs {
                    for r in regs_of(*o) {
                        st.regs[r] = Pend::default();
                    }
                }
                if is_load {
                    let p = match fmt {
                        Fmt::Smem | Fmt::Sop1 => Pend { km: true, ..Pend::default() },
                        Fmt::Ds => Pend { ds: true, ..Pend::default() },
                        _ => {
                            st.vm_issued += 1;
                            st.flat |= fmt == Fmt::Flat;
                            Pend { km: false, ds: fmt == Fmt::Flat, vm: Vmem::At(st.vm_issued - 1) }
                        }
                    };
                    for o in &defs {
                        for r in regs_of(*o) {
                            st.regs[r] = p;
                        }
                    }
                } else if name == "global_inv" {
                    st.vm_issued += 1;
                } else if arch == Arch::Gfx942 && matches!(fmt, Fmt::Flat | Fmt::Global | Fmt::Scratch | Fmt::Mubuf) {
                    // GFX9 counts stores, atomics without a result and cache operations in
                    // `vmcnt`, in order with the loads. A flat one counts in `lgkmcnt` too.
                    st.vm_issued += 1;
                    st.flat |= fmt == Fmt::Flat;
                }
                if let Some(t) = target
                    && !seen_label[t as usize]
                {
                    let slot = &mut at_label[t as usize];
                    match slot {
                        Some(s) => s.merge(&st),
                        None => *slot = Some(st.clone()),
                    }
                }
                if name == "s_branch" || name == "s_endpgm" || name == "s_setpc_b64" {
                    reachable = false;
                    st = WaitState::new();
                }
                out.push(PItem::Inst { inst, target, reloc });
            }
        }
    }
    out
}

// ---- hazards ----------------------------------------------------------------------------

/// Whether `op` runs on the unit for transcendental functions.
fn is_trans(name: &str) -> bool {
    ["v_exp_", "v_log_", "v_rcp_", "v_rsq_", "v_sqrt_", "v_sin_", "v_cos_"].iter().any(|p| name.starts_with(p))
}

/// GFX11 does not make a vector instruction wait for a transcendental result that one of the
/// six vector instructions, or two transcendental ones, before it computes (LLVM's
/// "VALU trans use hazard"): `s_waitcnt_depctr` with `va_vdst` 0 does. A result still that
/// young where control flow splits or meets is waited for there.
pub fn insert_trans_waits(items: Vec<PItem>) -> Vec<PItem> {
    /// The VGPRs a recent transcendental wrote, and the vector and transcendental
    /// instructions since.
    struct Young {
        regs: core::ops::Range<usize>,
        valu: u32,
        trans: u32,
    }
    let wait = || {
        let mut i = Inst::new(Op::named("s_waitcnt_depctr"), &[]);
        i.m.simm = 0x0fff;
        PItem::Inst { inst: i, target: None, reloc: None }
    };
    let mut out = Vec::with_capacity(items.len());
    let mut young: Vec<Young> = Vec::new();
    for item in items {
        let PItem::Inst { inst, target, .. } = &item else {
            if !young.is_empty() {
                out.push(wait());
                young.clear();
            }
            out.push(item);
            continue;
        };
        let name = inst.op.name();
        let valu = name.starts_with("v_");
        let (defs, uses) = defs_uses(inst);
        let reads = |y: &Young| uses.iter().any(|&o| {
            let r = regs_of(o);
            r.start < y.regs.end && y.regs.start < r.end
        });
        if target.is_some() && !young.is_empty() || valu && young.iter().any(reads) {
            out.push(wait());
            young.clear();
        }
        if valu {
            let trans = is_trans(name);
            for y in &mut young {
                y.valu += 1;
                y.trans += u32::from(trans);
            }
            young.retain(|y| y.valu <= 5 && y.trans <= 1);
            if trans {
                young.push(Young { regs: regs_of(defs[0]), valu: 0, trans: 0 });
            }
        }
        out.push(item);
    }
    out
}

/// The SGPRs (and VCC) a GFX12 wave may read too early: the vector unit keeps a copy of an
/// SGPR it has read, and a later write does not reach that copy in time (LLVM's
/// `AMDGPUWaitSGPRHazards`).
#[derive(Copy, Clone, Default, Eq, PartialEq)]
struct Stale {
    /// Pairs of SGPRs a vector instruction has read.
    read: u64,
    /// Such SGPRs written since by a scalar or a vector instruction, VCC aside.
    salu: u128,
    valu: u128,
    vcc_salu: bool,
    vcc_valu: bool,
}

impl Stale {
    /// `s_wait_alu` fields that wait when 0.
    const SA_SDST: u16 = 1 << 0;
    const VA_VCC: u16 = 1 << 1;
    const VA_SDST: u16 = 7 << 9;
    /// No wait (bits 5 and 6 are unused).
    const NONE: u16 = 0xff9f;

    fn merge(&mut self, o: &Self) {
        self.read |= o.read;
        self.salu |= o.salu;
        self.valu |= o.valu;
        self.vcc_salu |= o.vcc_salu;
        self.vcc_valu |= o.vcc_valu;
    }

    /// Takes in `inst`; returns the `s_wait_alu` immediate it needs before it.
    fn step(&mut self, inst: &Inst) -> u16 {
        let name = inst.op.name();
        let valu = name.starts_with("v_");
        if inst.op.fmt() == Fmt::Smem {
            *self = Self { read: self.read, ..Self::default() };
            return Self::NONE;
        }
        if !valu && !matches!(inst.op.fmt(), Fmt::Sop1 | Fmt::Sop2 | Fmt::Sopc | Fmt::Sopk | Fmt::Sopp) {
            return Self::NONE;
        }
        // (Not NULL, M0 and EXEC.)
        let sgprs = |ops: &[Operand]| ops.iter().flat_map(|&o| regs_of(o)).filter(|&r| r < usize::from(code::NULL)).collect::<Vec<_>>();
        let is_vcc = |r: usize| (usize::from(code::VCC_LO)..=usize::from(code::VCC_HI)).contains(&r);
        let (defs, uses) = defs_uses(inst);
        let (defs, mut uses) = (sgprs(&defs), sgprs(&uses));
        if name.starts_with("v_div_fmas") {
            uses.push(usize::from(code::VCC_LO));
        }
        let mut wait = Self::NONE;
        // A register none of these read before has no copy yet.
        let before = self.read;
        let copied = |r: usize| before >> (r / 2) & 1 != 0;
        for &r in uses.iter().filter(|&&r| copied(r)) {
            if !valu {
                // The scalar unit waits for the vector unit by itself.
                if is_vcc(r) {
                    self.vcc_valu = false;
                } else {
                    self.valu = 0;
                }
            }
            if self.salu >> r & 1 != 0 || (is_vcc(r) && self.vcc_salu) {
                wait &= !Self::SA_SDST;
            }
            if valu && self.valu >> r & 1 != 0 {
                wait &= !Self::VA_SDST;
            }
            if is_vcc(r) && self.vcc_valu {
                wait &= !Self::VA_VCC;
            }
        }
        if wait & Self::SA_SDST == 0 {
            self.salu = 0;
            self.vcc_salu = false;
        }
        if wait & Self::VA_SDST == 0 {
            self.valu = 0;
        }
        self.vcc_valu &= wait & Self::VA_VCC != 0;
        if valu {
            uses.iter().for_each(|r| self.read |= 1 << (r / 2));
        }
        for r in defs {
            if self.read >> (r / 2) & 1 == 0 {
                continue;
            }
            if is_vcc(r) {
                (self.vcc_salu, self.vcc_valu) = (!valu, valu);
            } else if valu {
                self.valu |= 1 << r;
            } else {
                self.salu |= 1 << r;
            }
        }
        wait
    }
}

/// Inserts the `s_wait_alu` GFX12 needs where an instruction may read an SGPR too early.
pub fn insert_sgpr_waits(items: Vec<PItem>, labels: u32) -> Vec<PItem> {
    let mut at = vec![Stale::default(); labels as usize];
    // Follows every path until the states at the labels are complete; calls `emit` with each
    // item and its wait.
    let mut pass = |emit: &mut dyn FnMut(&PItem, u16)| -> bool {
        let mut changed = false;
        let mut join = |at: &mut Stale, st: &Stale| {
            let old = *at;
            at.merge(st);
            changed |= *at != old;
        };
        let mut st = Stale::default();
        for item in &items {
            let mut wait = Stale::NONE;
            match item {
                PItem::Label(l) => {
                    join(&mut at[*l as usize], &st);
                    st = at[*l as usize];
                }
                PItem::Inst { inst, target, .. } => {
                    wait = st.step(inst);
                    if let Some(t) = target {
                        join(&mut at[*t as usize], &st);
                    }
                    if matches!(inst.op.name(), "s_branch" | "s_endpgm") {
                        st = Stale::default();
                    }
                }
            }
            emit(item, wait);
        }
        changed
    };
    while pass(&mut |_, _| {}) {}
    let mut out = Vec::with_capacity(items.len());
    pass(&mut |item, wait| {
        if wait != Stale::NONE {
            let mut inst = Inst::new(Op::on(Arch::Gfx12, "s_wait_alu").expect("a GFX12 wait"), &[]);
            inst.m.simm = wait;
            out.push(PItem::Inst { inst, target: None, reloc: None });
        }
        out.push(item.clone());
    });
    out
}

// ---- bytes and text -------------------------------------------------------------------

/// Encodes the stream; branch offsets come from the label positions. The fixups are relative to
/// its start.
pub fn assemble(items: &[PItem], func_name: &str) -> Result<(Vec<u8>, Vec<Fixup>), AmdgpuError> {
    let mut sizes = Vec::with_capacity(items.len());
    let mut buf = Vec::new();
    for item in items {
        sizes.push(match item {
            PItem::Label(_) => 0,
            // Branches are 4 bytes; their offsets are filled in below.
            PItem::Inst { target: Some(_), .. } => 4,
            PItem::Inst { inst, .. } => {
                buf.clear();
                encode(inst, &mut buf).map_err(|e| AmdgpuError::in_func(func_name, format!("encoding `{inst}`: {e:?}")))?;
                buf.len()
            }
        });
    }
    let mut label_at = Vec::new();
    let mut pos = 0usize;
    for (item, &s) in items.iter().zip(&sizes) {
        if let PItem::Label(l) = item {
            if label_at.len() <= *l as usize {
                label_at.resize(*l as usize + 1, 0);
            }
            label_at[*l as usize] = pos;
        }
        pos += s;
    }
    let mut out = Vec::with_capacity(pos);
    let mut fixups = Vec::new();
    // Right behind the last `s_getpc_b64`.
    let mut pc = 0;
    for item in items {
        if let PItem::Inst { inst, target, reloc } = item {
            let mut inst = *inst;
            if let Some(t) = target {
                let here = out.len() + 4;
                let delta = (label_at[*t as usize] as i64 - here as i64) / 4;
                if !(-32768..=32767).contains(&delta) {
                    return Err(AmdgpuError::in_func(func_name, "a branch farther than 32767 instructions"));
                }
                inst.m.simm = delta as i16 as u16;
            }
            if let Some(r) = reloc {
                // The instruction, then its literal.
                let at = out.len() as u32 + 4;
                fixups.push(Fixup { at, pc, data: r.data, hi: r.hi });
            }
            encode(&inst, &mut out).map_err(|e| AmdgpuError::in_func(func_name, format!("encoding `{inst}`: {e:?}")))?;
            if inst.op.name() == "s_getpc_b64" {
                pc = out.len() as u32;
            }
        }
    }
    Ok((out, fixups))
}

/// The stream as LLVM-syntax assembly, labels as `.LBB<k>_<n>`.
/// `symbols` names the constant variables referred to.
pub fn text(items: &[PItem], k: usize, name: &str, symbols: &[(String, obsidian_ir::SymKind)]) -> String {
    let mut used = vec![false; 0];
    for item in items {
        if let PItem::Inst { target: Some(t), .. } = item {
            if used.len() <= *t as usize {
                used.resize(*t as usize + 1, false);
            }
            used[*t as usize] = true;
        }
    }
    let mut s = String::new();
    let _ = writeln!(s, "{name}:");
    // Bytes since the last `s_getpc_b64`, which is where an address is relative to.
    let mut since = 0;
    for item in items {
        let at = since;
        if let PItem::Inst { inst, .. } = item {
            let mut b = Vec::new();
            let _ = encode(inst, &mut b);
            since = if inst.op.name() == "s_getpc_b64" { 0 } else { since + b.len() };
        }
        match item {
            PItem::Label(l) => {
                if used.get(*l as usize).copied().unwrap_or(false) {
                    let _ = writeln!(s, ".LBB{k}_{l}:");
                }
            }
            PItem::Inst { inst, target: Some(t), .. } => {
                let _ = writeln!(s, "\t{} .LBB{k}_{t}", inst.op.name());
            }
            PItem::Inst { inst, reloc: Some(r), .. } => {
                let (what, add) = (if r.hi { "hi" } else { "lo" }, at + 4);
                // (Always an SGPR.)
                let Operand::Reg { code: d, .. } = inst.ops[0] else { unreachable!() };
                let sym = &symbols[r.sym as usize].0;
                let _ = writeln!(s, "\t{} s{d}, s{d}, {sym}@rel32@{what}+{add}", inst.op.name());
            }
            PItem::Inst { inst, .. } => {
                let _ = writeln!(s, "\t{inst}");
            }
        }
    }
    s
}
