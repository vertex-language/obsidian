//! Machine instructions on virtual registers, between instruction selection and register
//! allocation.

use alloc::vec::Vec;

use obsidian_isa_amdgpu::{Arch, Mods, Op, Operand, MAX_OPS};

/// Register file.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Class {
    S,
    V,
}

/// One virtual register: `width` consecutive dwords of one file.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct VReg {
    pub class: Class,
    pub width: u8,
    /// A register the hardware fills before the kernel starts (operand code of its first
    /// dword); live from the first instruction.
    pub fixed: Option<u16>,
    /// Must not share a register with any source of the instruction that writes it
    /// (`v_mad_u64_u32` on GFX11, LLVM's `MADIntraFwdBug`).
    pub early_clobber: bool,
    /// A 2-dword register whose high dword is never read through the value it holds (the
    /// unused half of a `v_mad_u64_u32`): a zero extension may write 0 there in place.
    pub hi_free: bool,
}

/// An operand.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Opnd {
    None,
    /// Dwords `lo..lo + n` of virtual register `r`.
    Virt { r: u32, lo: u8, n: u8 },
    /// `r`'s register and the next one, read as a 64-bit source whose high half does not
    /// matter (`v_mad_u64_u32`'s addend).
    Wide(u32),
    /// A physical register, constant, literal, `off` or `null`.
    Phys(Operand),
}

impl Opnd {
    pub fn virt(&self) -> Option<u32> {
        match *self {
            Opnd::Virt { r, .. } | Opnd::Wide(r) => Some(r),
            _ => None,
        }
    }
}

/// One instruction. Operands are in assembly order; the first `ndefs` are written.
#[derive(Clone, Debug)]
pub struct MInst {
    pub op: Op,
    pub ops: [Opnd; MAX_OPS],
    pub m: Mods,
    pub ndefs: u8,
    /// Branches: the label jumped to.
    pub target: Option<u32>,
    /// The literal operand stands for half of an address in the constant data.
    pub reloc: Option<Reloc>,
}

/// Half of the distance from the instruction after the last `s_getpc_b64` to a constant
/// variable: the literal of an `s_add_u32` or of the `s_addc_u32` after it.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Reloc {
    /// The variable's symbol.
    pub sym: u32,
    /// Its offset in the module's constant data.
    pub data: u32,
    pub hi: bool,
}

/// The instruction stream: instructions and the labels between them.
#[derive(Clone, Debug)]
pub enum Item {
    Label(u32),
    Inst(MInst),
}

/// A function's machine code before allocation.
#[derive(Clone, Debug, Default)]
pub struct MFunc {
    pub vregs: Vec<VReg>,
    pub items: Vec<Item>,
    pub labels: u32,
    /// Some code writes registers of lanes that are not active (with EXEC all ones).
    pub whole_wave: bool,
}

impl MFunc {
    pub fn vreg(&mut self, class: Class, width: u8) -> u32 {
        self.vregs.push(VReg { class, width, fixed: None, early_clobber: false, hi_free: false });
        self.vregs.len() as u32 - 1
    }

    pub fn fixed(&mut self, class: Class, width: u8, code: u16) -> u32 {
        self.vregs.push(VReg { class, width, fixed: Some(code), early_clobber: false, hi_free: false });
        self.vregs.len() as u32 - 1
    }

    pub fn label(&mut self) -> u32 {
        self.labels += 1;
        self.labels - 1
    }

    pub fn place(&mut self, l: u32) {
        self.items.push(Item::Label(l));
    }

    /// Emits `op` with `defs` written and `uses` read, in that order. `op` is the GFX11
    /// name, which [`crate::emit::lower`] translates, or that of an instruction only GFX12 has.
    pub fn emit(&mut self, op: &str, defs: &[Opnd], uses: &[Opnd]) -> &mut MInst {
        let mut ops = [Opnd::None; MAX_OPS];
        for (i, o) in defs.iter().chain(uses).enumerate() {
            ops[i] = *o;
        }
        self.items.push(Item::Inst(MInst { op: Op::on(Arch::Gfx12, op).filter(|_| Op::from_name(op).is_none()).unwrap_or_else(|| Op::named(op)), ops, m: Mods::default(), ndefs: defs.len() as u8, target: None, reloc: None }));
        match self.items.last_mut() {
            Some(Item::Inst(i)) => i,
            _ => unreachable!(),
        }
    }

    pub fn branch(&mut self, op: &str, target: u32) {
        self.emit(op, &[], &[]).target = Some(target);
    }
}

/// Removes vector instructions whose results nothing reads (halves of wide results, mostly).
pub fn remove_dead(f: &mut MFunc) {
    let mut uses = alloc::vec![0u32; f.vregs.len()];
    let reads = |i: &MInst| -> Vec<u32> { i.ops[i.ndefs as usize..].iter().filter_map(|o| o.virt()).collect() };
    for item in &f.items {
        if let Item::Inst(i) = item {
            reads(i).into_iter().for_each(|r| uses[r as usize] += 1);
        }
    }
    // Backwards, a chain of them goes in one pass: only loops could need more.
    let mut keep = alloc::vec![true; f.items.len()];
    for (k, item) in f.items.iter().enumerate().rev() {
        let Item::Inst(i) = item else { continue };
        let name = i.op.name();
        let defs = &i.ops[..i.ndefs as usize];
        let unread = |o: &Opnd| match o {
            Opnd::Virt { r, .. } => uses[*r as usize] == 0 && f.vregs[*r as usize].fixed.is_none(),
            Opnd::Phys(Operand::Reg { code, .. }) => *code == obsidian_isa_amdgpu::code::NULL,
            _ => false,
        };
        if name.starts_with("v_") && !defs.is_empty() && defs.iter().all(unread) {
            keep[k] = false;
            reads(i).into_iter().for_each(|r| uses[r as usize] -= 1);
        }
    }
    let mut k = 0;
    f.items.retain(|_| {
        k += 1;
        keep[k - 1]
    });
}

/// Whether source `k` of instruction `name` is an `f64`.
fn f64_source(name: &str, k: usize) -> bool {
    name.ends_with("_f64") && !name.starts_with("v_cvt_f64_") && !(k == 1 && (name.starts_with("v_ldexp") || name.starts_with("v_cmp_class")))
}

/// Applies the operand limits instruction selection does not track: a VALU instruction
/// reads at most two scalar values (SGPRs and literals, the constant bus on GFX10 and later)
/// and one literal; a SALU instruction has at most one literal. Extra ones are copied into
/// registers first.
#[allow(clippy::needless_range_loop)] // operands are replaced in place
pub fn legalize(f: &mut MFunc) {
    use obsidian_isa_amdgpu::{code, Fmt};
    let items = core::mem::take(&mut f.items);
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Item::Inst(mut inst) = item else {
            out.push(item);
            continue;
        };
        let fmt = inst.op.fmt();
        let name = inst.op.name();
        let valu = matches!(fmt, Fmt::Vop1 | Fmt::Vop2 | Fmt::Vopc | Fmt::Vop3 | Fmt::Vop3b | Fmt::Vop3p);
        let salu = matches!(fmt, Fmt::Sop1 | Fmt::Sop2 | Fmt::Sopc);
        if !valu && !salu {
            out.push(Item::Inst(inst));
            continue;
        }
        let first = inst.ndefs as usize;
        let last = inst.ops.iter().rposition(|o| *o != Opnd::None).map_or(0, |k| k + 1);
        // The mask or carry input must stay scalar.
        let fixed_last = name.starts_with("v_cndmask") || name.contains("_co_ci_");
        let mut scalars: Vec<(u32, u8)> = Vec::new();
        let mut phys_scalars: Vec<u16> = Vec::new();
        let mut lits: Vec<u32> = Vec::new();
        // That one first: the others make room for it.
        let order = fixed_last.then(|| last - 1).into_iter().chain(first..last - usize::from(fixed_last));
        for k in order {
            let o = inst.ops[k];
            let movable = !(fixed_last && k + 1 == last);
            let over = |s: &Vec<(u32, u8)>, p: &Vec<u16>, l: &Vec<u32>, extra_lit: bool| {
                let bus = s.len() + p.len() + l.len();
                if valu { bus > 2 || l.len() > 1 || (extra_lit && l.len() > 1) } else { l.len() > 1 }
            };
            match o {
                Opnd::Virt { r, lo, n } if valu && f.vregs[r as usize].class == Class::S => {
                    if scalars.contains(&(r, lo)) {
                        continue;
                    }
                    scalars.push((r, lo));
                    if over(&scalars, &phys_scalars, &lits, false) && movable {
                        scalars.pop();
                        let t = f.vreg(Class::V, n);
                        for i in 0..n {
                            let mut ops = [Opnd::None; MAX_OPS];
                            ops[0] = Opnd::Virt { r: t, lo: i, n: 1 };
                            ops[1] = Opnd::Virt { r, lo: lo + i, n: 1 };
                            out.push(Item::Inst(MInst { op: Op::named("v_mov_b32"), ops, m: Mods::default(), ndefs: 1, target: None, reloc: None }));
                        }
                        inst.ops[k] = Opnd::Virt { r: t, lo: 0, n };
                    }
                }
                Opnd::Phys(Operand::Reg { code: c, .. }) if valu && c < 128 && c != code::NULL => {
                    if !phys_scalars.contains(&c) {
                        phys_scalars.push(c);
                    }
                }
                Opnd::Phys(Operand::Lit(x)) => {
                    if lits.contains(&x) {
                        continue;
                    }
                    lits.push(x);
                    // A small high half would read as the integer.
                    let small = f64_source(name, k - first) && x <= 64;
                    if small || (over(&scalars, &phys_scalars, &lits, true) && movable) {
                        lits.pop();
                        let (class, mov) = if valu { (Class::V, "v_mov_b32") } else { (Class::S, "s_mov_b32") };
                        // The literal of an `f64` is its high half, above zeros.
                        let n = if f64_source(name, k - first) { 2 } else { 1 };
                        let t = f.vreg(class, n);
                        for i in 0..n {
                            let mut ops = [Opnd::None; MAX_OPS];
                            ops[0] = Opnd::Virt { r: t, lo: i, n: 1 };
                            ops[1] = Opnd::Phys(Operand::int(if i + 1 == n { i64::from(x as i32) } else { 0 }));
                            out.push(Item::Inst(MInst { op: Op::named(mov), ops, m: Mods::default(), ndefs: 1, target: None, reloc: None }));
                        }
                        inst.ops[k] = Opnd::Virt { r: t, lo: 0, n };
                    }
                }
                _ => {}
            }
        }
        out.push(Item::Inst(inst));
    }
    f.items = out;
}
