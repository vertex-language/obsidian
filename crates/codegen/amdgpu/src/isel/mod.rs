//! Instruction selection: one kernel's IR to machine instructions on virtual SGPRs and
//! VGPRs, with divergent control flow already turned into EXEC masking.
//!
//! - **Placement.** A value is computed by the scalar unit into an SGPR when it is uniform
//!   and a scalar instruction exists for it (integer arithmetic, comparisons, kernel
//!   arguments, IDs); otherwise by the vector unit into a VGPR. A uniform value may still sit
//!   in a VGPR (a loaded or floating-point value); a scalar instruction that needs it reads
//!   it with `v_readfirstlane_b32`.
//! - **Booleans.** A uniform `i1` is 0 or 1 in an SGPR; a divergent one is a lane mask (one
//!   SGPR in wave32, two in wave64) with a bit per lane.
//!   Bits of lanes that are not active mean nothing.
//! - **Control flow** ([`control`]) follows the plan of [`crate::flow`]: uniform branches stay
//!   branches on SCC, divergent ones narrow EXEC.
//! - **Values that leave a loop.** When lanes leave a loop on different trips, each needs the
//!   value of its own last trip, but the loop goes on and writes the scalar register again. Such
//!   a value gets a *shadow*, a per-lane copy made with the instruction, which is what code
//!   after the loop reads. A VGPR needs none: writes do not reach lanes that have left.

mod arith;
mod control;
mod float;
mod inputs;
mod ints;
mod memory;
mod simd;
mod waves;

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use obsidian_gpu::{Divergence, Spaces};
use obsidian_ir as ir;
use obsidian_ir::{FloatCC, IntCC, MathOp, MemSpace, Opcode, Type};
use obsidian_isa_amdgpu::{code, Operand};

use crate::flow::Flow;
use crate::kernel::Layout;
use crate::prepare::TrapIf;
use crate::data::ConstData;
use crate::mir::{Class, MFunc, Opnd, Reloc};
use crate::AmdgpuError;

use control::Region;

/// A value's machine form.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Val {
    /// Dwords `lo..lo + n` of a virtual register.
    R { r: u32, lo: u8, n: u8 },
    /// A constant (bits, zero-extended).
    Imm(u128),
    /// A divergent `i1`: a lane mask.
    Mask(u32),
}

pub struct Isel<'a> {
    pub f: MFunc,
    func: &'a ir::Function,
    div: Divergence,
    spaces: &'a Spaces,
    fi: usize,
    wave64: bool,
    layout: &'a Layout,
    vals: Vec<Option<Val>>,
    labels: Vec<u32>,
    flow: Flow,
    /// Per block: the threads that trap there.
    traps: &'a [Vec<TrapIf>],
    /// The block being lowered.
    cur: usize,
    /// The structured branches whose sides are being lowered, outermost first.
    regions: Vec<Region>,
    /// Per block with an entry mask: the label where it is read, and the mask.
    head_labels: Vec<u32>,
    enter: Vec<Option<u32>>,
    /// The `s_endpgm` after the last block, and the trap code.
    l_end: u32,
    end_used: bool,
    l_trap: u32,
    trap_used: bool,
    /// Values read after a loop that lanes leave on different trips, and their copies.
    escaping: Vec<bool>,
    shadows: Vec<Option<Val>>,
    kernarg: Option<u32>,
    wg: [Option<u32>; 3],
    lid: [Option<Val>; 3],
    hidden: [Option<Val>; 6],
    /// Per kernel parameter: the block whose top loads it.
    param_home: Vec<Option<usize>>,
    extracts: Vec<(&'static str, u32, u32, Operand)>,
    /// A uniform compare whose result is only in SCC, for the `br_if` right after it.
    scc_cond: Option<ir::Value>,
    /// The instruction being lowered.
    now: ir::Value,
    /// Approximate `f32` division and square root.
    fast_math: bool,
    consts: &'a ConstData,
}

fn err(func: &ir::Function, msg: impl Into<String>) -> AmdgpuError {
    AmdgpuError::in_func(&func.name, msg)
}

fn lane_bits(wave64: bool) -> u8 {
    if wave64 { 2 } else { 1 }
}

/// The comparison with its operands swapped.
fn mirror(cc: &'static str) -> &'static str {
    match cc {
        "lt" => "gt",
        "gt" => "lt",
        "le" => "ge",
        "ge" => "le",
        x => x,
    }
}

/// The 32 bits of `bits` as an operand: an inline constant when one encodes them.
pub fn imm32(bits: u32) -> Operand {
    let i = bits as i32 as i64;
    if (-16..=64).contains(&i) {
        return Operand::int(i);
    }
    match Operand::f32(f32::from_bits(bits)) {
        Operand::Const(c) => Operand::Const(c),
        _ => Operand::Lit(bits),
    }
}

impl<'a> Isel<'a> {
    pub fn new(
        func: &'a ir::Function,
        fi: usize,
        div: Divergence,
        traps: &'a [Vec<TrapIf>],
        spaces: &'a Spaces,
        wave64: bool,
        layout: &'a Layout,
        consts: &'a ConstData,
        fast_math: bool,
    ) -> Self {
        let n = func.blocks.len();
        let mut escaping = vec![false; func.insts.len()];
        for (b, block) in func.blocks.iter().enumerate() {
            let mut used = |o: ir::Value| {
                if div.escapes(o, b) {
                    escaping[o.index()] = true;
                }
            };
            for &v in &block.insts {
                obsidian_opt::visit_operands(func, &func.insts[v.index()], &mut used);
            }
            traps.get(b).into_iter().flatten().for_each(|t| used(t.cond));
        }
        let mut f = MFunc::default();
        let labels = (0..n).map(|_| f.label()).collect();
        let head_labels = (0..n).map(|_| f.label()).collect();
        let (l_end, l_trap) = (f.label(), f.label());
        Self {
            f,
            func,
            flow: Flow::new(&div),
            div,
            traps,
            spaces,
            fi,
            wave64,
            layout,
            vals: vec![None; func.insts.len()],
            labels,
            cur: 0,
            regions: Vec::new(),
            head_labels,
            enter: vec![None; n],
            l_end,
            end_used: false,
            l_trap,
            trap_used: false,
            escaping,
            shadows: vec![None; func.insts.len()],
            kernarg: None,
            wg: [None; 3],
            lid: [None; 3],
            hidden: [None; 6],
            param_home: Vec::new(),
            extracts: Vec::new(),
            scc_cond: None,
            now: ir::Value(0),
            fast_math,
            consts,
        }
    }

    fn err(&self, msg: impl Into<String>) -> AmdgpuError {
        err(self.func, msg)
    }

    fn vr(&mut self, class: Class, width: u8) -> u32 {
        self.f.vreg(class, width)
    }

    /// A register for a lane mask.
    fn mask_reg(&mut self) -> u32 {
        self.vr(Class::S, lane_bits(self.wave64))
    }

    /// The lane mask register `r` as an operand.
    fn m(&self, r: u32) -> Opnd {
        Self::dst(r, lane_bits(self.wave64))
    }

    fn def(&mut self, v: ir::Value, val: Val) {
        // A narrow constant is sign extended, as `iconst` has it, whatever computed it.
        let val = match (val, self.func.insts[v.index()].ty) {
            (Val::Imm(b), Type::I8) => Val::Imm(b as i8 as u128),
            (Val::Imm(b), Type::I16) => Val::Imm(b as i16 as u128),
            _ => val,
        };
        self.vals[v.index()] = Some(val);
        self.shadow(v);
    }

    /// Copies `v`, just written, into its shadow, if it needs one.
    fn shadow(&mut self, v: ir::Value) {
        if !self.escaping[v.index()] {
            return;
        }
        let Some(x) = self.vals[v.index()] else { return };
        // A divergent `i1` parameter keeps the bits of other lanes itself.
        let merged = matches!(x, Val::Mask(_)) && self.func.insts[v.index()].op == Opcode::BlockParam;
        if merged || self.is_v(x) || matches!(x, Val::Imm(_)) {
            return;
        }
        let d = match self.shadows[v.index()] {
            Some(d) => d,
            None => {
                let d = if self.ty(v) == Type::I1 {
                    Val::Mask(self.mask_reg())
                } else {
                    let n = self.width(x);
                    Self::whole(self.vr(Class::V, n), n)
                };
                self.shadows[v.index()] = Some(d);
                d
            }
        };
        self.mov(d, x);
    }

    fn val(&self, v: ir::Value) -> Result<Val, AmdgpuError> {
        if let Some(bits) = self.const_val(v) {
            return Ok(Val::Imm(bits));
        }
        if let Some(x) = self.shadows[v.index()]
            && self.div.escapes(v, self.cur)
        {
            return Ok(x);
        }
        self.vals.get(v.index()).copied().flatten().ok_or_else(|| self.err(format!("%v{} used before it is defined", v.0)))
    }

    /// The bits of constant `v`.
    fn const_val(&self, v: ir::Value) -> Option<u128> {
        let node = &self.func.insts[v.index()];
        if node.op != Opcode::Const {
            return None;
        }
        match node.ty {
            Type::I128 => self.func.const_bits_i128(v),
            // (A narrow integer keeps its sign extension.)
            _ => self.func.const_bits(v).map(|b| b as i64 as i128 as u128),
        }
    }

    fn ty(&self, v: ir::Value) -> Type {
        self.func.insts[v.index()].ty
    }

    fn class(&self, x: Val) -> Option<Class> {
        match x {
            Val::R { r, .. } => Some(self.f.vregs[r as usize].class),
            Val::Mask(_) => Some(Class::S),
            Val::Imm(_) => None,
        }
    }

    fn is_v(&self, x: Val) -> bool {
        self.class(x) == Some(Class::V)
    }

    fn whole(r: u32, n: u8) -> Val {
        Val::R { r, lo: 0, n }
    }

    fn part(x: Val, i: u8) -> Val {
        match x {
            Val::R { r, lo, .. } => Val::R { r, lo: lo + i, n: 1 },
            Val::Imm(b) => Val::Imm((b >> (32 * u32::from(i))) & 0xffff_ffff),
            Val::Mask(r) => Val::R { r, lo: i, n: 1 },
        }
    }

    fn width(&self, x: Val) -> u8 {
        match x {
            Val::R { n, .. } => n,
            Val::Imm(_) => 1,
            Val::Mask(_) => lane_bits(self.wave64),
        }
    }

    /// The operand for one dword of `x` (an immediate is its low 32 bits).
    fn o(&self, x: Val) -> Opnd {
        match x {
            Val::R { r, lo, n } => Opnd::Virt { r, lo, n },
            Val::Imm(b) => Opnd::Phys(imm32(b as u32)),
            Val::Mask(r) => Opnd::Virt { r, lo: 0, n: lane_bits(self.wave64) },
        }
    }

    fn dst(r: u32, n: u8) -> Opnd {
        Opnd::Virt { r, lo: 0, n }
    }

    fn exec(&self) -> Opnd {
        Opnd::Phys(Operand::exec(self.wave64))
    }

    fn vcc(&self) -> Opnd {
        Opnd::Phys(Operand::vcc(self.wave64))
    }

    fn null() -> Opnd {
        Opnd::Phys(Operand::special(code::NULL))
    }

    fn b(&self, base: &str) -> String {
        format!("{base}_{}", if self.wave64 { "b64" } else { "b32" })
    }

    /// `x` in VGPRs (`n` dwords).
    fn in_vgprs(&mut self, x: Val, n: u8) -> Val {
        if self.is_v(x) {
            return x;
        }
        let r = self.vr(Class::V, n);
        for i in 0..n {
            let src = self.o(Self::part(x, i));
            self.f.emit("v_mov_b32", &[Opnd::Virt { r, lo: i, n: 1 }], &[src]).ops[0] = Opnd::Virt { r, lo: i, n: 1 };
        }
        Self::whole(r, n)
    }

    /// `x` in SGPRs (`n` dwords): VGPRs are read from the first active lane.
    fn in_sgprs(&mut self, x: Val, n: u8) -> Val {
        match x {
            Val::R { r, .. } if self.f.vregs[r as usize].class == Class::S => x,
            Val::Mask(_) => x,
            _ => {
                let r = self.vr(Class::S, n);
                for i in 0..n {
                    let src = self.o(Self::part(x, i));
                    let op = if self.is_v(x) { "v_readfirstlane_b32" } else { "s_mov_b32" };
                    self.f.emit(op, &[Opnd::Virt { r, lo: i, n: 1 }], &[src]);
                }
                Self::whole(r, n)
            }
        }
    }

    /// A lane mask for the `i1` `x`.
    fn lane_mask(&mut self, x: Val) -> Val {
        match x {
            Val::Mask(_) => x,
            Val::Imm(b) => {
                let r = self.vr(Class::S, lane_bits(self.wave64));
                let src = if b & 1 != 0 { self.exec() } else { Opnd::Phys(Operand::int(0)) };
                let op = self.b("s_mov");
                self.f.emit(&op, &[Self::dst(r, lane_bits(self.wave64))], &[src]);
                Val::Mask(r)
            }
            _ => {
                let s = self.in_sgprs(x, 1);
                self.f.emit("s_cmp_lg_u32", &[], &[self.o(s), Opnd::Phys(Operand::int(0))]);
                let r = self.vr(Class::S, lane_bits(self.wave64));
                let op = self.b("s_cselect");
                self.f.emit(&op, &[Self::dst(r, lane_bits(self.wave64))], &[self.exec(), Opnd::Phys(Operand::int(0))]);
                Val::Mask(r)
            }
        }
    }

    /// Sets SCC to the `i1` `x` (for a uniform branch or select).
    fn set_scc(&mut self, x: Val) {
        match x {
            Val::Mask(_) => {
                let (op, t) = (self.b("s_and"), self.mask_reg());
                self.f.emit(&op, &[self.m(t)], &[self.o(x), self.exec()]);
            }
            _ => {
                let s = self.in_sgprs(x, 1);
                self.f.emit("s_cmp_lg_u32", &[], &[self.o(s), Opnd::Phys(Operand::int(0))]);
            }
        }
    }

    pub fn run(mut self) -> Result<MFunc, AmdgpuError> {
        self.prologue()?;
        self.block_params()?;
        let order = self.flow.order.clone();
        for (i, &b) in order.iter().enumerate() {
            self.enter_block(b);
            self.load_params(b);
            self.flush_extracts();
            let insts = &self.func.blocks[b].insts;
            for (k, &v) in insts.iter().enumerate() {
                if k + 1 == insts.len() {
                    self.before_branch(b)?;
                }
                self.inst(b, v, order.get(i + 1).copied())?;
            }
        }
        self.epilogue();
        Ok(self.f)
    }

    fn dwords(&self, t: Type) -> Result<u8, AmdgpuError> {
        Ok(match t {
            Type::I1 | Type::I8 | Type::I16 | Type::I32 | Type::F32 | Type::F16 | Type::Bf16 | Type::V32 => 1,
            Type::I64 | Type::F64 | Type::Ptr | Type::V64 => 2,
            Type::I128 | Type::V128 => 4,
            _ => return Err(self.err(format!("{t:?} values are not supported on amdgpu"))),
        })
    }

    fn inst(&mut self, b: usize, v: ir::Value, next: Option<usize>) -> Result<(), AmdgpuError> {
        use Opcode as O;
        let node = self.func.insts[v.index()];
        let a0 = ir::Value(node.args[0]);
        let a1 = ir::Value(node.args[1]);
        let t = node.ty;
        self.now = v;
        match node.op {
            O::Tombstone | O::BlockParam | O::Const | O::MemPrefetch => {}
            O::Add | O::Sub | O::Mul | O::And | O::Or | O::Xor | O::Shl | O::ShrU | O::ShrS | O::MinS | O::MinU | O::MaxS | O::MaxU => {
                let x = self.val(a0)?;
                let y = if node.has_inline_imm1() { Val::Imm(node.inline_imm1() as i128 as u128) } else { self.val(a1)? };
                let r = self.int_binop(v, node.op, t, x, y)?;
                self.def(v, r);
            }
            O::Neg | O::Not | O::Abs => {
                let x = self.val(a0)?;
                let r = if t.is_float() {
                    self.fsign(node.op, t, x)?
                } else {
                    match node.op {
                        O::Neg => self.int_binop(v, O::Sub, t, Val::Imm(0), x)?,
                        O::Not => self.int_binop(v, O::Xor, t, x, Val::Imm(u128::MAX))?,
                        _ => {
                            let n = self.int_binop(v, O::Sub, t, Val::Imm(0), x)?;
                            self.int_binop(v, O::MaxS, t, x, n)?
                        }
                    }
                };
                self.def(v, r);
            }
            O::ICmp => {
                let cc = IntCC::from_raw(node.subop).ok_or_else(|| self.err("bad IntCC"))?;
                let r = self.icmp(v, cc, a0, a1, &node)?;
                self.def(v, r);
            }
            O::FCmp => {
                let cc = FloatCC::from_raw(node.subop).ok_or_else(|| self.err("bad FloatCC"))?;
                let (x, y) = (self.val(a0)?, self.val(a1)?);
                let r = self.fcmp(cc, self.ty(a0), x, y);
                self.def(v, r);
            }
            O::Select => {
                let c = self.val(self.func.aux_value(&node))?;
                let (x, y) = (self.val(a0)?, self.val(a1)?);
                let r = self.select(v, t, c, x, y)?;
                self.def(v, r);
            }
            O::ExtU | O::ExtS | O::Trunc | O::Bitcast | O::PtrToInt | O::PtrFromInt => {
                let x = self.data(a0)?;
                let r = self.cast(v, node.op, self.ty(a0), t, x)?;
                self.def(v, r);
            }
            O::FloatFromIntS | O::FloatFromIntU => {
                let x = self.val(a0)?;
                let r = self.int_to_float(x, self.ty(a0), t, node.op == O::FloatFromIntS)?;
                self.def(v, r);
            }
            O::FromFloatTruncS | O::FromFloatTruncU | O::FromFloatSatS | O::FromFloatSatU => {
                let x = self.val(a0)?;
                let signed = matches!(node.op, O::FromFloatTruncS | O::FromFloatSatS);
                let sat = matches!(node.op, O::FromFloatSatS | O::FromFloatSatU);
                let r = self.float_to_int(x, self.ty(a0), t, signed, sat)?;
                self.def(v, r);
            }
            O::FloatPromote | O::FloatDemote => {
                let x = self.val(a0)?;
                let r = self.fconvert(x, self.ty(a0), t);
                self.def(v, r);
            }
            O::FAdd | O::FSub | O::FMul | O::FMin | O::FMax | O::FDiv => {
                let (x, y) = (self.val(a0)?, self.val(a1)?);
                let r = self.fbin(node.op, t, x, y);
                self.def(v, r);
            }
            O::FCopysign => {
                let (x, y) = (self.val(a0)?, self.val(a1)?);
                let r = self.copysign(t, x, y);
                self.def(v, r);
            }
            O::FSqrt => {
                let x = self.val(a0)?;
                let r = self.fsqrt(t, x);
                self.def(v, r);
            }
            O::FFma => {
                let (x, y, z) = (self.val(a0)?, self.val(a1)?, self.val(self.func.aux_value(&node))?);
                let r = self.ffma(t, x, y, z)?;
                self.def(v, r);
            }
            O::FFloor | O::FCeil | O::FTrunc | O::FNearest => {
                let x = self.val(a0)?;
                let r = self.fround(node.op, t, x);
                self.def(v, r);
            }
            O::FMath => {
                let op = MathOp::from_raw(node.subop).ok_or_else(|| self.err("bad MathOp"))?;
                let x = self.val(a0)?;
                let y = if op.arity() > 1 { Some(self.val(a1)?) } else { None };
                let r = self.fast(op, t, x, y)?;
                self.def(v, r);
            }
            O::PtrAdd => self.ptr_add(v, &node)?,
            O::PtrDiff => self.ptr_diff(v, &node)?,
            O::StackSlot => {
                let at = self.layout.slots.iter().find(|s| s.0 == v).expect("every slot has a place").1;
                self.def_offset(v, at, MemSpace::Private);
            }
            O::PtrSym => match self.layout.group.iter().find(|g| g.0 == node.args[0]) {
                Some(&(_, at)) => self.def_offset(v, at.wrapping_add(node.args[1]), MemSpace::Group),
                None => {
                    let r = self.const_address(node.args[0], node.args[1] as i32)?;
                    self.def(v, r);
                }
            },
            O::Load | O::LoadExt => self.load(v, &node)?,
            O::Store => self.store(&node)?,
            O::Gpu => self.gpu(v, &node)?,
            O::AtomicLoad | O::AtomicStore | O::AtomicRmw | O::AtomicCas => self.atomic(v, &node)?,
            O::MemFence => self.fence(node.subop),
            O::Br => self.br(b, &node, next)?,
            O::BrIf => self.br_if(b, &node, next)?,
            O::Trap => self.trap(),
            O::Ret => self.ret(b, next),
            _ => {
                if !self.vec_inst(v, &node)? && !self.int_inst(v, &node)? {
                    return Err(self.err(format!("{:?} on {t:?} is not supported on amdgpu yet", node.op)));
                }
            }
        }
        Ok(())
    }

    fn gfx12(&self) -> bool {
        self.layout.arch == obsidian_isa_amdgpu::Arch::Gfx12
    }

    fn gfx942(&self) -> bool {
        self.layout.arch == obsidian_isa_amdgpu::Arch::Gfx942
    }

    /// The address of `offset` bytes into constant variable `sym`: the distance from the code,
    /// which is known when the code object is written, added to the program counter.
    fn const_address(&mut self, sym: u32, offset: i32) -> Result<Val, AmdgpuError> {
        let Some(at) = self.consts.find(sym) else {
            return Err(self.err("device variables are not supported on amdgpu yet"));
        };
        let r = self.vr(Class::S, 2);
        self.f.emit("s_getpc_b64", &[Self::dst(r, 2)], &[]);
        if self.gfx12() {
            // It leaves the upper bits of a 48-bit address zero there.
            let hi = Opnd::Virt { r, lo: 1, n: 1 };
            self.f.emit("s_sext_i32_i16", &[hi], &[hi]);
        }
        for (i, op) in ["s_add_u32", "s_addc_u32"].into_iter().enumerate() {
            let d = Opnd::Virt { r, lo: i as u8, n: 1 };
            self.f.emit(op, &[d], &[d, Opnd::Phys(Operand::Lit(0))]).reloc = Some(Reloc { sym, data: at, hi: i == 1 });
        }
        if offset == 0 {
            return Ok(Self::whole(r, 2));
        }
        self.bin(Opcode::Add, Type::I64, Self::whole(r, 2), Val::Imm(offset as i128 as u128))
    }
}
