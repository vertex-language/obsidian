//! Obsidian IR → the AIR model (`obsidian_llvm_bc::Module`).
//!
//! The bridges, from `proposed_obsidian_gpu.md` §5:
//!
//! - **Typed pointers.** Every pointer is `i8 addrspace(N)*`; `ptr.add` is an `i8` GEP; each
//!   load and store bitcasts to the accessed type. Kernel buffers are declared with their
//!   element type (the descriptor needs it) and cast to `i8` once, at entry.
//! - **Block parameters → `phi`.** Edges that would give one predecessor two incoming values
//!   for the same block are split.
//! - **Builtins.** `gpu.thread_id.x` and the other queries become tagged kernel arguments,
//!   threaded into the device functions that use them as extra parameters.
//! - **Scalars** are passed as `constant T&` buffer references and loaded at entry.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use obsidian_ir as ir;
use obsidian_ir::{AtomicRmwOp, FloatCC, GpuOp, IntCC, LoadExtKind, MathOp, MemOrder, Opcode, SymKind};
use obsidian_llvm_bc::{self as bc, Attr, BlockId, FuncId, GlobalId, Inst, InstId, Op, Pred, TypeId, Value};

use crate::spaces::{self, Spaces, CONSTANT, DEVICE, GROUP, THREAD};
use crate::{AirError, AirOptions};

// ---- intrinsic attribute sets, as xcrun gives them -----------------------------------

const PURE: &[Attr] = &[Attr::MustProgress, Attr::NoFree, Attr::NoSync, Attr::NoUnwind, Attr::ReadNone, Attr::WillReturn];
const CONVERGENT: &[Attr] = &[Attr::Convergent, Attr::MustProgress, Attr::NoUnwind, Attr::WillReturn];
const ATOMIC: &[Attr] = &[Attr::MustProgress, Attr::NoUnwind, Attr::WillReturn];
const MEMCPY: &[Attr] = &[Attr::ArgMemOnly, Attr::MustProgress, Attr::NoFree, Attr::NoUnwind, Attr::WillReturn];
const MEMSET: &[Attr] = &[Attr::ArgMemOnly, Attr::NoFree, Attr::NoUnwind, Attr::WillReturn, Attr::WriteOnly];

// ---- builtins ---------------------------------------------------------------------

/// A kernel argument the GPU fills in: what the `gpu.*` index and size queries read.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum Builtin {
    PosInGrid,
    PosInGroup,
    GroupPosInGrid,
    ThreadsPerGroup,
    GroupsPerGrid,
    IndexInGroup,
    IndexInSimd,
    SimdIndexInGroup,
    SimdsPerGroup,
    ThreadsPerSimd,
}

pub const BUILTINS: [Builtin; 10] = [
    Builtin::PosInGrid,
    Builtin::PosInGroup,
    Builtin::GroupPosInGrid,
    Builtin::ThreadsPerGroup,
    Builtin::GroupsPerGrid,
    Builtin::IndexInGroup,
    Builtin::IndexInSimd,
    Builtin::SimdIndexInGroup,
    Builtin::SimdsPerGroup,
    Builtin::ThreadsPerSimd,
];

impl Builtin {
    /// The descriptor's name.
    pub fn air_name(self) -> &'static str {
        match self {
            Self::PosInGrid => "air.thread_position_in_grid",
            Self::PosInGroup => "air.thread_position_in_threadgroup",
            Self::GroupPosInGrid => "air.threadgroup_position_in_grid",
            Self::ThreadsPerGroup => "air.threads_per_threadgroup",
            Self::GroupsPerGrid => "air.threadgroups_per_grid",
            Self::IndexInGroup => "air.thread_index_in_threadgroup",
            Self::IndexInSimd => "air.thread_index_in_simdgroup",
            Self::SimdIndexInGroup => "air.simdgroup_index_in_threadgroup",
            Self::SimdsPerGroup => "air.simdgroups_per_threadgroup",
            Self::ThreadsPerSimd => "air.threads_per_simdgroup",
        }
    }

    /// The argument's name in `.ll`.
    pub fn arg_name(self) -> &'static str {
        &self.air_name()[4..]
    }

    fn bit(self) -> u16 {
        1 << (self as u16)
    }

    /// The builtin a query reads, and which component.
    pub fn of(op: GpuOp) -> Option<(Self, u32)> {
        use GpuOp as G;
        Some(match op {
            G::ThreadIdX => (Self::PosInGrid, 0),
            G::ThreadIdY => (Self::PosInGrid, 1),
            G::ThreadIdZ => (Self::PosInGrid, 2),
            G::GroupIdX => (Self::GroupPosInGrid, 0),
            G::GroupIdY => (Self::GroupPosInGrid, 1),
            G::GroupIdZ => (Self::GroupPosInGrid, 2),
            G::GroupSizeX => (Self::ThreadsPerGroup, 0),
            G::GroupSizeY => (Self::ThreadsPerGroup, 1),
            G::GroupSizeZ => (Self::ThreadsPerGroup, 2),
            G::GridGroupsX => (Self::GroupsPerGrid, 0),
            G::GridGroupsY => (Self::GroupsPerGrid, 1),
            G::GridGroupsZ => (Self::GroupsPerGrid, 2),
            G::LocalIdX => (Self::PosInGroup, 0),
            G::LocalIdY => (Self::PosInGroup, 1),
            G::LocalIdZ => (Self::PosInGroup, 2),
            G::LocalIndex => (Self::IndexInGroup, 0),
            G::LaneId => (Self::IndexInSimd, 0),
            G::SubgroupId => (Self::SimdIndexInGroup, 0),
            G::SubgroupSize => (Self::ThreadsPerSimd, 0),
            G::Subgroups => (Self::SimdsPerGroup, 0),
            _ => return None,
        })
    }
}

/// Which builtins each function needs (directly or through its callees), and which are read
/// as vectors anywhere (`.y`/`.z`), so are passed as `uint3` everywhere.
pub struct BuiltinUse {
    pub per_fn: Vec<u16>,
    pub vector: u16,
}

impl BuiltinUse {
    pub fn list(&self, fi: usize) -> impl Iterator<Item = Builtin> + '_ {
        let mask = self.per_fn[fi];
        BUILTINS.into_iter().filter(move |b| mask & b.bit() != 0)
    }

    pub fn is_vector(&self, b: Builtin) -> bool {
        self.vector & b.bit() != 0
    }
}

pub fn builtin_use(m: &ir::Module, reach: &[usize]) -> BuiltinUse {
    let mut per_fn = vec![0u16; m.functions.len()];
    let mut vector = 0u16;
    let mut calls: Vec<Vec<usize>> = vec![Vec::new(); m.functions.len()];
    for &fi in reach {
        let func = &m.functions[fi];
        for b in &func.blocks {
            for &v in &b.insts {
                let node = func.insts[v.index()];
                match node.op {
                    Opcode::Gpu => {
                        if let Some((bi, comp)) = GpuOp::from_raw(node.subop).and_then(Builtin::of) {
                            per_fn[fi] |= bi.bit();
                            if comp != 0 {
                                vector |= bi.bit();
                            }
                        }
                    }
                    Opcode::Call => {
                        if let SymKind::Function(ci) = m.symbols[node.args[0] as usize].1 {
                            calls[fi].push(ci);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for &fi in reach {
            for &ci in &calls[fi] {
                let add = per_fn[ci] & !per_fn[fi];
                if add != 0 {
                    per_fn[fi] |= add;
                    changed = true;
                }
            }
        }
    }
    BuiltinUse { per_fn, vector }
}

// ---- the module-wide context ------------------------------------------------------

pub struct Ctx<'a> {
    pub ir: &'a ir::Module,
    pub m: bc::Module,
    pub spaces: Spaces,
    pub opts: &'a AirOptions,
    pub builtins: BuiltinUse,
    /// IR function index → AIR function.
    pub funcs: Vec<Option<FuncId>>,
    /// IR symbol index → AIR global.
    pub globals: BTreeMap<usize, GlobalId>,
    pub air: (u16, u16),
}

impl Ctx<'_> {
    /// The AIR type of an IR value type; pointers are `i8 addrspace(space)*`.
    pub fn scalar(&mut self, ty: ir::Type, space: u32, func: &str) -> Result<TypeId, AirError> {
        Ok(match ty {
            ir::Type::Void => self.m.void(),
            ir::Type::I1 => self.m.int(1),
            ir::Type::I8 => self.m.int(8),
            ir::Type::I16 => self.m.int(16),
            ir::Type::I32 => self.m.int(32),
            ir::Type::I64 => self.m.int(64),
            ir::Type::F32 => self.m.float(),
            ir::Type::Ptr => {
                let i8t = self.m.int(8);
                self.m.ptr(i8t, space)
            }
            ir::Type::F64 => return Err(AirError::in_func(func, "Apple GPUs have no f64")),
            ir::Type::I128 => return Err(AirError::in_func(func, "AIR lowering does not support i128")),
            ir::Type::V128 => return Err(AirError::in_func(func, "AIR lowering does not support v128 yet")),
        })
    }

    /// The AIR global for an IR data symbol, made on first use.
    pub fn global(&mut self, sym: usize) -> Result<GlobalId, String> {
        if let Some(&g) = self.globals.get(&sym) {
            return Ok(g);
        }
        let space = spaces::sym_space(self.ir, ir::Sym(sym as u32))?;
        let (name, kind) = &self.ir.symbols[sym];
        let i8t = self.m.int(8);
        let (bytes, align, relocs) = match *kind {
            SymKind::Const(i) => {
                let c = &self.ir.consts[i];
                (c.bytes.clone(), c.attrs.align, !c.relocs.is_empty())
            }
            SymKind::Global(i) => {
                let g = &self.ir.globals[i];
                // Scalar globals keep their value in `init_bits`.
                let bytes = if g.bytes.is_empty() && g.ty != ir::Type::Ptr {
                    let n = usize::from(g.ty.fixed_bits().unwrap_or(0).div_ceil(8));
                    g.init_bits.to_le_bytes()[..n.min(8)].to_vec()
                } else {
                    g.bytes.clone()
                };
                (bytes, g.attrs.align, !g.relocs.is_empty())
            }
            _ => unreachable!("sym_space accepts only data"),
        };
        if relocs {
            return Err(format!("@{name} holds pointers; AIR constants cannot hold addresses"));
        }
        let arr = self.m.array(i8t, bytes.len() as u64);
        let init = if space == GROUP {
            let bc::Value::Const(c) = self.m.undef(arr) else { unreachable!() };
            c
        } else {
            let elems: Vec<bc::ConstId> = bytes
                .iter()
                .map(|&b| {
                    let bc::Value::Const(c) = self.m.const_int(i8t, i64::from(b)) else { unreachable!() };
                    c
                })
                .collect();
            self.m.aggregate(arr, elems)
        };
        let g = self.m.add_global(bc::Global {
            name: name.clone(),
            elem: arr,
            space,
            init: Some(init),
            constant: space == CONSTANT,
            internal: true,
            align: align.max(1),
        });
        self.globals.insert(sym, g);
        Ok(g)
    }

    /// Declares the AIR signature of IR function `fi` (a kernel or a device function).
    pub fn declare(&mut self, fi: usize) -> Result<FuncId, AirError> {
        let func = &self.ir.functions[fi];
        let mut params = Vec::new();
        if let Some(k) = &func.attrs.kernel {
            for (i, p) in k.params.iter().enumerate() {
                let ty = if p.is_pointer() {
                    let elem = self.scalar(p.elem, THREAD, &func.name)?;
                    let elem = if p.elem == ir::Type::I1 { self.m.int(8) } else { elem };
                    self.m.ptr(elem, spaces::air_space(p.space))
                } else {
                    let elem = if p.elem == ir::Type::I1 { self.m.int(8) } else { self.scalar(p.elem, THREAD, &func.name)? };
                    self.m.ptr(elem, CONSTANT)
                };
                params.push(bc::Param { ty, name: Some(format!("arg{i}")) });
            }
        } else {
            for (i, &t) in func.param_types.iter().enumerate() {
                let space = self.spaces.of(fi, func.blocks[0].params[i]);
                let ty = self.scalar(t, space, &func.name)?;
                params.push(bc::Param { ty, name: None });
            }
        }
        let bl: Vec<Builtin> = self.builtins.list(fi).collect();
        for b in bl {
            let i32t = self.m.int(32);
            let ty = if self.builtins.is_vector(b) { self.m.vector(i32t, 3) } else { i32t };
            params.push(bc::Param { ty, name: Some(String::from(b.arg_name())) });
        }
        let ret = match func.return_types.as_slice() {
            [] => self.m.void(),
            [t] => {
                let space = self.spaces.ret[fi].unwrap_or(DEVICE);
                self.scalar(*t, space, &func.name)?
            }
            _ => return Err(AirError::in_func(&func.name, "AIR functions return at most one value")),
        };
        Ok(self.m.add_function(bc::Function {
            name: func.name.clone(),
            ret,
            params,
            blocks: Vec::new(),
            insts: Vec::new(),
            attrs: Vec::new(),
        }))
    }
}

// ---- one function -------------------------------------------------------------------

struct Fx<'c, 'a> {
    cx: &'c mut Ctx<'a>,
    fi: usize,
    func: &'a ir::Function,
    f: bc::Function,
    cur: BlockId,
    vals: Vec<Option<Value>>,
    blocks: Vec<Option<BlockId>>,
    phis: Vec<Vec<InstId>>,
    incoming: Vec<(usize, usize, ir::Value, BlockId)>,
    /// Where the next entry-block alloca goes.
    entry_top: usize,
    builtin_vals: BTreeMap<Builtin, Value>,
    kernel: bool,
}

pub fn lower_function(cx: &mut Ctx<'_>, fi: usize) -> Result<(), AirError> {
    let ir_mod = cx.ir;
    let func = &ir_mod.functions[fi];
    let fid = cx.funcs[fi].expect("function not declared");
    let shell = cx.m.func(fid).clone();
    let mut fx = Fx {
        cx,
        fi,
        func,
        f: shell,
        cur: BlockId(0),
        vals: vec![None; func.insts.len()],
        blocks: vec![None; func.blocks.len()],
        phis: vec![Vec::new(); func.blocks.len()],
        incoming: Vec::new(),
        entry_top: 0,
        builtin_vals: BTreeMap::new(),
        kernel: func.attrs.kernel.is_some(),
    };
    fx.run()?;
    let f = fx.f;
    *cx.m.func_mut(fid) = f;
    Ok(())
}

fn successors(func: &ir::Function, b: usize) -> Vec<usize> {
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

/// Reverse postorder from the entry: every block after the blocks that dominate it.
fn rpo(func: &ir::Function) -> Vec<usize> {
    let n = func.blocks.len();
    let mut seen = vec![false; n];
    let mut post = Vec::with_capacity(n);
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
    seen[0] = true;
    while let Some(&mut (b, ref mut i)) = stack.last_mut() {
        let succ = successors(func, b);
        if *i < succ.len() {
            let s = succ[*i];
            *i += 1;
            if s < n && !seen[s] {
                seen[s] = true;
                stack.push((s, 0));
            }
        } else {
            post.push(b);
            stack.pop();
        }
    }
    post.reverse();
    post
}

fn sanitize(name: &str) -> String {
    let mut s: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '$' | '-') { c } else { '_' })
        .collect();
    if s.is_empty() || s.as_bytes()[0].is_ascii_digit() {
        s.insert(0, '_');
    }
    s
}

impl Fx<'_, '_> {
    fn err(&self, msg: impl Into<String>) -> AirError {
        AirError::in_func(&self.func.name, msg)
    }

    fn void(&mut self) -> TypeId {
        self.cx.m.void()
    }

    fn int(&mut self, bits: u32) -> TypeId {
        self.cx.m.int(bits)
    }

    fn push(&mut self, inst: Inst) -> Value {
        self.f.push(self.cur, inst)
    }

    /// The AIR type of `v`.
    fn vty(&mut self, v: Value) -> TypeId {
        match v {
            Value::Param(i) => self.f.params[i as usize].ty,
            Value::Inst(id) => self.f.inst(id).ty,
            other => self.cx.m.value_type(None, other),
        }
    }

    fn space(&self, v: ir::Value) -> u32 {
        self.cx.spaces.of(self.fi, v)
    }

    fn ty(&mut self, t: ir::Type, space: u32) -> Result<TypeId, AirError> {
        let name = self.func.name.clone();
        self.cx.scalar(t, space, &name)
    }

    fn node_ty(&mut self, v: ir::Value) -> Result<TypeId, AirError> {
        let t = self.func.insts[v.index()].ty;
        let s = if t == ir::Type::Ptr { self.space(v) } else { DEVICE };
        self.ty(t, s)
    }

    fn val(&self, v: ir::Value) -> Result<Value, AirError> {
        self.vals.get(v.index()).copied().flatten().ok_or_else(|| self.err(format!("%v{} is used before it is defined", v.0)))
    }

    fn int_const(&mut self, t: ir::Type, v: i64) -> Result<Value, AirError> {
        let ty = self.ty(t, DEVICE)?;
        Ok(self.cx.m.const_int(ty, v))
    }

    fn i32c(&mut self, v: i64) -> Value {
        self.cx.m.const_i32(v)
    }

    /// The second operand of a binary node: a value, or the inline immediate.
    fn rhs(&mut self, node: &ir::InstNode) -> Result<Value, AirError> {
        if node.has_inline_imm1() {
            self.int_const(node.ty, i64::from(node.inline_imm1()))
        } else {
            self.val(ir::Value(node.args[1]))
        }
    }

    fn bin(&mut self, op: Op, ty: TypeId, a: Value, b: Value) -> Value {
        let mut i = Inst::new(op, ty, vec![a, b]);
        i.fast = self.cx.opts.fast_math && matches!(op, Op::FAdd | Op::FSub | Op::FMul | Op::FDiv | Op::FRem);
        self.push(i)
    }

    fn cast(&mut self, op: Op, to: TypeId, v: Value) -> Value {
        self.push(Inst::new(op, to, vec![v]))
    }

    fn icmp(&mut self, pred: Pred, a: Value, b: Value) -> Value {
        let i1 = self.int(1);
        let mut i = Inst::new(Op::ICmp, i1, vec![a, b]);
        i.pred = Some(pred);
        self.push(i)
    }

    fn fcmp(&mut self, pred: Pred, a: Value, b: Value) -> Value {
        let i1 = self.int(1);
        let mut i = Inst::new(Op::FCmp, i1, vec![a, b]);
        i.pred = Some(pred);
        self.push(i)
    }

    fn select(&mut self, c: Value, t: Value, e: Value) -> Value {
        let ty = self.vty(t);
        self.push(Inst::new(Op::Select, ty, vec![c, t, e]))
    }

    /// Calls an intrinsic, declaring it with its arguments' types on first use.
    fn call(&mut self, name: &str, ret: TypeId, args: Vec<Value>, attrs: &[Attr]) -> Value {
        let params: Vec<TypeId> = args.iter().map(|&a| self.vty(a)).collect();
        let callee = self.cx.m.declare(name, ret, &params, attrs);
        let mut i = Inst::new(Op::Call, ret, args);
        i.callee = Some(callee);
        self.push(i)
    }

    /// `i8 addrspace(s)*` → `elem addrspace(s)*`.
    fn typed_ptr(&mut self, p: Value, elem: TypeId) -> Value {
        let pt = self.vty(p);
        let (old_elem, space) = match self.cx.m.type_of(pt) {
            bc::Type::Ptr { elem, space } => (*elem, *space),
            _ => unreachable!("typed_ptr of a non-pointer"),
        };
        if old_elem == elem {
            return p;
        }
        let to = self.cx.m.ptr(elem, space);
        self.cast(Op::Bitcast, to, p)
    }

    /// `p + off` bytes, as an `i8` GEP.
    fn gep_i8(&mut self, p: Value, off: Value) -> Value {
        let pt = self.vty(p);
        let i8t = self.int(8);
        let mut i = Inst::new(Op::Gep, pt, vec![p, off]);
        i.elem = Some(i8t);
        self.push(i)
    }

    fn offset_ptr(&mut self, p: Value, off: i16) -> Value {
        if off == 0 {
            return p;
        }
        let i64t = self.int(64);
        let c = self.cx.m.const_int(i64t, i64::from(off));
        self.gep_i8(p, c)
    }

    fn load(&mut self, p: Value, ty: TypeId) -> Value {
        let tp = self.typed_ptr(p, ty);
        let mut i = Inst::new(Op::Load, ty, vec![tp]);
        i.align = self.cx.m.align_of(ty) as u32;
        self.push(i)
    }

    fn store(&mut self, p: Value, v: Value) {
        let ty = self.vty(v);
        let tp = self.typed_ptr(p, ty);
        let void = self.void();
        let mut i = Inst::new(Op::Store, void, vec![v, tp]);
        i.align = self.cx.m.align_of(ty) as u32;
        self.push(i);
    }

    fn widen_to_i64(&mut self, v: Value) -> Value {
        let t = self.vty(v);
        let i64t = self.int(64);
        match self.cx.m.type_of(t) {
            bc::Type::Int(64) => v,
            bc::Type::Int(_) => self.cast(Op::SExt, i64t, v),
            _ => v,
        }
    }

    fn type_suffix(&mut self, t: TypeId) -> Result<&'static str, AirError> {
        Ok(match self.cx.m.type_of(t) {
            bc::Type::Int(8) => "i8",
            bc::Type::Int(16) => "i16",
            bc::Type::Int(32) => "i32",
            bc::Type::Int(64) => "i64",
            bc::Type::Float => "f32",
            bc::Type::Half => "f16",
            _ => return Err(self.err("an AIR intrinsic of an unsupported type")),
        })
    }

    // ---- structure ------------------------------------------------------------------

    fn run(&mut self) -> Result<(), AirError> {
        let order = rpo(self.func);
        let mut reachable = vec![false; self.func.blocks.len()];
        for &b in &order {
            reachable[b] = true;
        }
        // Blocks in their original order, with unique names.
        let mut used: BTreeMap<String, u32> = BTreeMap::new();
        for (bi, b) in self.func.blocks.iter().enumerate() {
            if !reachable[bi] {
                continue;
            }
            let base = sanitize(if b.name.is_empty() { "bb" } else { &b.name });
            let n = used.entry(base.clone()).or_insert(0);
            let name = if *n == 0 { base.clone() } else { format!("{base}{n}") };
            *n += 1;
            self.blocks[bi] = Some(self.f.add_block(&name));
        }
        for &b in &order {
            if b != 0 && successors(self.func, b).contains(&0) {
                return Err(self.err("a branch to the entry block; AIR's entry block has no predecessors"));
            }
        }

        // Parameters.
        self.cur = self.blocks[0].unwrap();
        self.params()?;

        // Block parameters become phis, made first so forward uses resolve.
        for (bi, b) in self.func.blocks.iter().enumerate() {
            if bi == 0 || !reachable[bi] {
                continue;
            }
            let lb = self.blocks[bi].unwrap();
            for (pi, &p) in b.params.iter().enumerate() {
                let ty = self.node_ty(p)?;
                let v = self.f.insert(lb, pi, Inst::new(Op::Phi, ty, Vec::new()));
                let Value::Inst(id) = v else { unreachable!() };
                self.phis[bi].push(id);
                self.vals[p.index()] = Some(v);
            }
        }

        for &bi in &order {
            self.cur = self.blocks[bi].unwrap();
            for &v in &self.func.blocks[bi].insts {
                let node = self.func.insts[v.index()];
                self.inst(v, &node)?;
            }
        }

        for (bi, pi, irv, pred) in core::mem::take(&mut self.incoming) {
            let v = self.val(irv)?;
            let id = self.phis[bi][pi];
            let inst = self.f.inst_mut(id);
            inst.ops.push(v);
            inst.blocks.push(pred);
        }

        Ok(())
    }

    fn params(&mut self) -> Result<(), AirError> {
        let entry_params = self.func.blocks[0].params.clone();
        if let Some(k) = self.func.attrs.kernel.clone() {
            for (i, p) in k.params.iter().enumerate() {
                let arg = Value::Param(i as u32);
                let v = if p.is_pointer() {
                    let i8t = self.int(8);
                    self.typed_ptr(arg, i8t)
                } else {
                    let ty = self.ty(p.elem, THREAD)?;
                    if p.elem == ir::Type::I1 {
                        let i8t = self.int(8);
                        let b = self.load(arg, i8t);
                        let zero = self.cx.m.const_int(i8t, 0);
                        self.icmp(Pred::Ne, b, zero)
                    } else {
                        self.load(arg, ty)
                    }
                };
                self.vals[entry_params[i].index()] = Some(v);
            }
        } else {
            for (i, &p) in entry_params.iter().enumerate() {
                self.vals[p.index()] = Some(Value::Param(i as u32));
            }
        }
        let first = entry_params.len() as u32;
        let list: Vec<Builtin> = self.cx.builtins.list(self.fi).collect();
        for (k, b) in list.into_iter().enumerate() {
            self.builtin_vals.insert(b, Value::Param(first + k as u32));
        }
        Ok(())
    }

    /// Records the edge `self.cur → target(args)` for the target's phis.
    fn edge(&mut self, target: usize, args: &[ir::Value], seen: &mut Vec<usize>) -> Result<BlockId, AirError> {
        let lt = self.blocks[target].ok_or_else(|| self.err("a branch to an unreachable block"))?;
        if args.len() != self.func.blocks[target].params.len() {
            return Err(self.err("a branch passes the wrong number of block arguments"));
        }
        let mut dest = lt;
        let mut pred = self.cur;
        if !args.is_empty() && seen.contains(&target) {
            // A second edge from this block to the same target: give it its own block.
            let name = format!("{}.edge{}", self.f.blocks[lt.0 as usize].name, self.f.blocks.len());
            let split = self.f.add_block(&name);
            let void = self.void();
            let mut br = Inst::new(Op::Br, void, Vec::new());
            br.blocks = vec![lt];
            self.f.push(split, br);
            dest = split;
            pred = split;
        }
        seen.push(target);
        for (i, &a) in args.iter().enumerate() {
            self.incoming.push((target, i, a, pred));
        }
        Ok(dest)
    }

    // ---- instructions ---------------------------------------------------------------

    fn def(&mut self, v: ir::Value, x: Value) {
        self.vals[v.index()] = Some(x);
    }

    fn inst(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), AirError> {
        use Opcode as O;
        let two_results = matches!(node.op, O::AtomicCas | O::MulWideS | O::MulWideU | O::AddOvfS | O::AddOvfU | O::SubOvfS | O::SubOvfU | O::MulOvfS | O::MulOvfU | O::DivRemS | O::DivRemU);
        if node.has_second_result() && !two_results {
            return Err(self.err(format!("`{}` (two results) is not supported on AIR yet", node.op.op_name())));
        }
        let a0 = ir::Value(node.args[0]);
        match node.op {
            O::Tombstone | O::BlockParam | O::ResultProj => {}
            O::Const => {
                let bits = self.func.const_bits(v).unwrap_or(0);
                let x = match node.ty {
                    ir::Type::F32 => {
                        let f = self.cx.m.float();
                        self.cx.m.const_float_bits(f, bits & 0xFFFF_FFFF)
                    }
                    t => self.int_const(t, bits as i64)?,
                };
                self.def(v, x);
            }
            O::PtrSym => {
                let g = self.cx.global(node.args[0] as usize).map_err(|e| self.err(e))?;
                let (elem, space) = {
                    let gl = &self.cx.m.globals[g.0 as usize];
                    (gl.elem, gl.space)
                };
                let i8t = self.int(8);
                let i64t = self.int(64);
                let pt = self.cx.m.ptr(i8t, space);
                let zero = self.cx.m.const_int(i64t, 0);
                let off = self.cx.m.const_int(i64t, i64::from(node.args[1] as i32));
                let mut i = Inst::new(Op::Gep, pt, vec![Value::Global(g), zero, off]);
                i.inbounds = true;
                i.elem = Some(elem);
                let x = self.push(i);
                self.def(v, x);
            }
            O::PtrAdd => {
                let p = self.val(a0)?;
                let off = if node.has_inline_imm1() {
                    let i64t = self.int(64);
                    self.cx.m.const_int(i64t, i64::from(node.inline_imm1()))
                } else {
                    let o = self.val(ir::Value(node.args[1]))?;
                    self.widen_to_i64(o)
                };
                let x = self.gep_i8(p, off);
                self.def(v, x);
            }
            O::PtrDiff => {
                let i64t = self.int(64);
                let a = self.val(a0)?;
                let b = self.val(ir::Value(node.args[1]))?;
                let ai = self.cast(Op::PtrToInt, i64t, a);
                let bi = self.cast(Op::PtrToInt, i64t, b);
                let d = self.bin(Op::Sub, i64t, ai, bi);
                let rt = self.ty(node.ty, DEVICE)?;
                let x = if rt == i64t { d } else { self.cast(Op::Trunc, rt, d) };
                self.def(v, x);
            }
            O::PtrToInt => {
                let rt = self.ty(node.ty, DEVICE)?;
                let p = self.val(a0)?;
                let x = self.cast(Op::PtrToInt, rt, p);
                self.def(v, x);
            }
            O::StackSlot => {
                // `alloca [N x i8]` and its `i8*` view, both at the top of the entry block.
                let i8t = self.int(8);
                let i64t = self.int(64);
                let arr = self.cx.m.array(i8t, u64::from(node.args[0]));
                let pa = self.cx.m.ptr(arr, THREAD);
                let mut a = Inst::new(Op::Alloca, pa, Vec::new());
                a.elem = Some(arr);
                a.align = node.args[1].max(1);
                let aid = self.entry_inst(a);
                let zero = self.cx.m.const_int(i64t, 0);
                let pt = self.cx.m.ptr(i8t, THREAD);
                let mut g = Inst::new(Op::Gep, pt, vec![Value::Inst(aid), zero, zero]);
                g.inbounds = true;
                g.elem = Some(arr);
                let gid = self.entry_inst(g);
                self.def(v, Value::Inst(gid));
            }
            O::Add | O::Sub | O::Mul | O::And | O::Or | O::Xor | O::DivS | O::DivU | O::RemS | O::RemU => {
                let ty = self.ty(node.ty, DEVICE)?;
                let a = self.val(a0)?;
                let b = self.rhs(node)?;
                let op = match node.op {
                    O::Add => Op::Add,
                    O::Sub => Op::Sub,
                    O::Mul => Op::Mul,
                    O::And => Op::And,
                    O::Or => Op::Or,
                    O::Xor => Op::Xor,
                    O::DivS => Op::SDiv,
                    O::DivU => Op::UDiv,
                    O::RemS => Op::SRem,
                    _ => Op::URem,
                };
                let x = self.bin(op, ty, a, b);
                self.def(v, x);
            }
            O::Shl | O::ShrU | O::ShrS | O::Rotl | O::Rotr => {
                // Shift amounts are taken modulo the width, as on every CPU target.
                let ty = self.ty(node.ty, DEVICE)?;
                let bits = i64::from(node.ty.fixed_bits().unwrap_or(32));
                let a = self.val(a0)?;
                let mask = self.int_const(node.ty, bits - 1)?;
                let amt_const = if node.has_inline_imm1() {
                    Some(i64::from(node.inline_imm1()))
                } else {
                    self.func.const_bits(ir::Value(node.args[1])).map(|b| b as i64)
                };
                let n = match amt_const {
                    Some(c) => self.int_const(node.ty, c & (bits - 1))?,
                    None => {
                        let amt = self.rhs(node)?;
                        self.bin(Op::And, ty, amt, mask)
                    }
                };
                let x = match node.op {
                    O::Shl => self.bin(Op::Shl, ty, a, n),
                    O::ShrU => self.bin(Op::LShr, ty, a, n),
                    O::ShrS => self.bin(Op::AShr, ty, a, n),
                    _ => {
                        let zero = self.int_const(node.ty, 0)?;
                        let neg = self.bin(Op::Sub, ty, zero, n);
                        let m = self.bin(Op::And, ty, neg, mask);
                        let (l, r) = if node.op == O::Rotl { (n, m) } else { (m, n) };
                        let hi = self.bin(Op::Shl, ty, a, l);
                        let lo = self.bin(Op::LShr, ty, a, r);
                        self.bin(Op::Or, ty, hi, lo)
                    }
                };
                self.def(v, x);
            }
            O::Not | O::AndNot | O::OrNot | O::XorNot => {
                let ty = self.ty(node.ty, DEVICE)?;
                let ones = self.int_const(node.ty, -1)?;
                let a = self.val(a0)?;
                let x = match node.op {
                    O::Not => self.bin(Op::Xor, ty, a, ones),
                    O::AndNot | O::OrNot => {
                        let b = self.rhs(node)?;
                        let nb = self.bin(Op::Xor, ty, b, ones);
                        self.bin(if node.op == O::AndNot { Op::And } else { Op::Or }, ty, a, nb)
                    }
                    _ => {
                        let b = self.rhs(node)?;
                        let x = self.bin(Op::Xor, ty, a, b);
                        self.bin(Op::Xor, ty, x, ones)
                    }
                };
                self.def(v, x);
            }
            O::MulWideS | O::MulWideU | O::AddOvfS | O::AddOvfU | O::SubOvfS | O::SubOvfU | O::MulOvfS | O::MulOvfU | O::DivRemS | O::DivRemU => self.two_results(v, node)?,
            O::ByteSwap => {
                // No AIR intrinsic: move each byte into place.
                let ty = self.ty(node.ty, DEVICE)?;
                let bytes = i64::from(node.ty.fixed_bits().unwrap_or(32)) / 8;
                let a = self.val(a0)?;
                let mut x = a;
                if bytes > 1 {
                    let ff = self.int_const(node.ty, 0xff)?;
                    let mut acc = None;
                    for k in 0..bytes {
                        let sh = if k == 0 {
                            a
                        } else {
                            let c = self.int_const(node.ty, 8 * k)?;
                            self.bin(Op::LShr, ty, a, c)
                        };
                        let byte = self.bin(Op::And, ty, sh, ff);
                        let dst = bytes - 1 - k;
                        let moved = if dst == 0 {
                            byte
                        } else {
                            let c = self.int_const(node.ty, 8 * dst)?;
                            self.bin(Op::Shl, ty, byte, c)
                        };
                        acc = Some(match acc {
                            None => moved,
                            Some(p) => self.bin(Op::Or, ty, p, moved),
                        });
                    }
                    x = acc.unwrap();
                }
                self.def(v, x);
            }
            O::Neg => {
                let ty = self.ty(node.ty, DEVICE)?;
                let a = self.val(a0)?;
                let x = if node.ty.is_float() {
                    let mut i = Inst::new(Op::FNeg, ty, vec![a]);
                    i.fast = self.cx.opts.fast_math;
                    self.push(i)
                } else {
                    let zero = self.int_const(node.ty, 0)?;
                    self.bin(Op::Sub, ty, zero, a)
                };
                self.def(v, x);
            }
            O::Abs => {
                let ty = self.ty(node.ty, DEVICE)?;
                let a = self.val(a0)?;
                let x = if node.ty.is_float() {
                    self.call("air.fabs.f32", ty, vec![a], PURE)
                } else {
                    let zero = self.int_const(node.ty, 0)?;
                    let neg = self.bin(Op::Sub, ty, zero, a);
                    let lt = self.icmp(Pred::Slt, a, zero);
                    self.select(lt, neg, a)
                };
                self.def(v, x);
            }
            O::Clz | O::Ctz | O::Popcnt | O::BitReverse => {
                let ty = self.ty(node.ty, DEVICE)?;
                let suf = self.type_suffix(ty)?;
                let a = self.val(a0)?;
                let x = match node.op {
                    O::Clz | O::Ctz => {
                        let f = self.cx.m.const_bool(false);
                        let n = if node.op == O::Clz { "clz" } else { "ctz" };
                        self.call(&format!("air.{n}.{suf}"), ty, vec![a, f], PURE)
                    }
                    O::Popcnt => self.call(&format!("air.popcount.{suf}"), ty, vec![a], PURE),
                    _ => self.call(&format!("air.reverse_bits.{suf}"), ty, vec![a], PURE),
                };
                self.def(v, x);
            }
            O::MinS | O::MinU | O::MaxS | O::MaxU | O::AddSatS | O::AddSatU | O::SubSatS | O::SubSatU => {
                let ty = self.ty(node.ty, DEVICE)?;
                let suf = self.type_suffix(ty)?;
                let (name, sign) = match node.op {
                    O::MinS => ("min", "s"),
                    O::MinU => ("min", "u"),
                    O::MaxS => ("max", "s"),
                    O::MaxU => ("max", "u"),
                    O::AddSatS => ("add_sat", "s"),
                    O::AddSatU => ("add_sat", "u"),
                    O::SubSatS => ("sub_sat", "s"),
                    _ => ("sub_sat", "u"),
                };
                let a = self.val(a0)?;
                let b = self.rhs(node)?;
                let x = self.call(&format!("air.{name}.{sign}.{suf}"), ty, vec![a, b], PURE);
                self.def(v, x);
            }
            O::ICmp => {
                let a = self.val(a0)?;
                let b = if node.has_inline_imm1() {
                    let t = self.func.insts[a0.index()].ty;
                    self.int_const(t, i64::from(node.inline_imm1()))?
                } else {
                    self.val(ir::Value(node.args[1]))?
                };
                let pred = match IntCC::from_raw(node.subop).ok_or_else(|| self.err("bad IntCC"))? {
                    IntCC::Eq => Pred::Eq,
                    IntCC::Ne => Pred::Ne,
                    IntCC::Slt => Pred::Slt,
                    IntCC::Sle => Pred::Sle,
                    IntCC::Sgt => Pred::Sgt,
                    IntCC::Sge => Pred::Sge,
                    IntCC::Ult => Pred::Ult,
                    IntCC::Ule => Pred::Ule,
                    IntCC::Ugt => Pred::Ugt,
                    IntCC::Uge => Pred::Uge,
                };
                let x = self.icmp(pred, a, b);
                self.def(v, x);
            }
            O::FromFloatSatS | O::FromFloatSatU => {
                // fptosi / fptoui with the out-of-range and NaN cases selected away.
                let signed = node.op == O::FromFloatSatS;
                let t = node.ty;
                let bits = i32::from(t.fixed_bits().unwrap_or(32));
                if !t.is_int() || t == ir::Type::I1 || bits > 64 {
                    return Err(self.err(format!("from_float.sat to {t:?}")));
                }
                let to = self.ty(t, DEVICE)?;
                let x = self.val(a0)?;
                let f = self.cx.m.float();
                // The limits as powers of two, exact in f32.
                let pow2 = |e: i32| f32::from_bits(((e + 127) as u32) << 23);
                let (lo, hi) = if signed { (-pow2(bits - 1), pow2(bits - 1)) } else { (0.0, pow2(bits)) };
                let (min, max) = if signed {
                    (i64::MIN >> (64 - bits), i64::MAX >> (64 - bits))
                } else {
                    (0, if bits == 64 { -1 } else { (1i64 << bits) - 1 })
                };
                let lo_c = self.cx.m.const_float_bits(f, u64::from(lo.to_bits()));
                let hi_c = self.cx.m.const_float_bits(f, u64::from(hi.to_bits()));
                let raw = self.cast(if signed { Op::FPToSI } else { Op::FPToUI }, to, x);
                let (min_c, max_c, zero) = (self.int_const(t, min)?, self.int_const(t, max)?, self.int_const(t, 0)?);
                let too_big = self.fcmp(Pred::FOge, x, hi_c);
                let too_small = self.fcmp(Pred::FOlt, x, lo_c);
                let nan = self.fcmp(Pred::FUno, x, x);
                let r = self.select(too_big, max_c, raw);
                let r = self.select(too_small, min_c, r);
                let r = self.select(nan, zero, r);
                self.def(v, r);
            }
            O::FCmp => {
                let a = self.val(a0)?;
                let b = self.val(ir::Value(node.args[1]))?;
                let pred = match FloatCC::from_raw(node.subop).ok_or_else(|| self.err("bad FloatCC"))? {
                    FloatCC::Eq => Pred::FOeq,
                    FloatCC::Ne => Pred::FUne,
                    FloatCC::Lt => Pred::FOlt,
                    FloatCC::Le => Pred::FOle,
                    FloatCC::Gt => Pred::FOgt,
                    FloatCC::Ge => Pred::FOge,
                    FloatCC::Ord => Pred::FOrd,
                    FloatCC::Uno => Pred::FUno,
                };
                let i1 = self.int(1);
                let mut i = Inst::new(Op::FCmp, i1, vec![a, b]);
                i.pred = Some(pred);
                i.fast = self.cx.opts.fast_math;
                let x = self.push(i);
                self.def(v, x);
            }
            O::Select => {
                let c = self.val(ir::Value(node.aux16 as u16 as u32))?;
                let t = self.val(a0)?;
                let e = self.val(ir::Value(node.args[1]))?;
                let x = self.select(c, t, e);
                self.def(v, x);
            }
            O::ExtU | O::ExtS | O::Trunc | O::Bitcast | O::FloatFromIntS | O::FloatFromIntU | O::FromFloatTruncS
            | O::FromFloatTruncU => {
                let to = self.ty(node.ty, DEVICE)?;
                let a = self.val(a0)?;
                let src = self.func.insts[a0.index()].ty;
                let op = match node.op {
                    O::ExtU => Op::ZExt,
                    O::ExtS => Op::SExt,
                    O::Trunc if node.ty.is_float() => {
                        let x = self.call("air.trunc.f32", to, vec![a], PURE);
                        self.def(v, x);
                        return Ok(());
                    }
                    O::Trunc => Op::Trunc,
                    O::Bitcast => {
                        if src == ir::Type::Ptr || node.ty == ir::Type::Ptr {
                            return Err(self.err("bitcasts to and from pointers are not supported on AIR"));
                        }
                        Op::Bitcast
                    }
                    O::FloatFromIntS => Op::SIToFP,
                    O::FloatFromIntU => Op::UIToFP,
                    O::FromFloatTruncS => Op::FPToSI,
                    _ => Op::FPToUI,
                };
                let x = if src == node.ty { a } else { self.cast(op, to, a) };
                self.def(v, x);
            }
            O::FAdd | O::FSub | O::FMul | O::FDiv => {
                let ty = self.ty(node.ty, DEVICE)?;
                let a = self.val(a0)?;
                let b = self.val(ir::Value(node.args[1]))?;
                let op = match node.op {
                    O::FAdd => Op::FAdd,
                    O::FSub => Op::FSub,
                    O::FMul => Op::FMul,
                    _ => Op::FDiv,
                };
                let x = self.bin(op, ty, a, b);
                self.def(v, x);
            }
            O::FSqrt | O::FFloor | O::FCeil | O::FTrunc | O::FNearest => {
                let ty = self.ty(node.ty, DEVICE)?;
                let a = self.val(a0)?;
                let name = match node.op {
                    O::FSqrt => if self.cx.opts.fast_math { "air.fast_sqrt.f32" } else { "air.sqrt.f32" },
                    O::FFloor => "air.floor.f32",
                    O::FCeil => "air.ceil.f32",
                    O::FTrunc => "air.trunc.f32",
                    _ => "air.rint.f32",
                };
                let x = self.call(name, ty, vec![a], PURE);
                self.def(v, x);
            }
            O::FMin | O::FMax => {
                let ty = self.ty(node.ty, DEVICE)?;
                let a = self.val(a0)?;
                let b = self.val(ir::Value(node.args[1]))?;
                let name = if node.op == O::FMin { "air.fmin.f32" } else { "air.fmax.f32" };
                let x = self.call(name, ty, vec![a, b], PURE);
                self.def(v, x);
            }
            O::FFma => {
                let ty = self.ty(node.ty, DEVICE)?;
                let a = self.val(a0)?;
                let b = self.val(ir::Value(node.args[1]))?;
                let c = self.val(ir::Value(node.aux16 as u16 as u32))?;
                let x = self.call("air.fma.f32", ty, vec![a, b, c], PURE);
                self.def(v, x);
            }
            O::FMath => {
                let op = MathOp::from_raw(node.subop).ok_or_else(|| self.err("bad MathOp"))?;
                let fast = node.subop & MathOp::FAST != 0 || self.cx.opts.fast_math;
                let ty = self.ty(node.ty, DEVICE)?;
                let mut args = vec![self.val(a0)?];
                if op.arity() == 2 {
                    args.push(self.val(ir::Value(node.args[1]))?);
                }
                let name = format!("air.{}{}.f32", if fast { "fast_" } else { "" }, op.as_str());
                let x = self.call(&name, ty, args, PURE);
                self.def(v, x);
            }
            O::Load | O::LoadExt => {
                let p = self.val(a0)?;
                let p = self.offset_ptr(p, node.aux16);
                let x = if node.op == O::LoadExt {
                    let kind = match node.subop {
                        0 => LoadExtKind::U8,
                        1 => LoadExtKind::S8,
                        2 => LoadExtKind::U16,
                        3 => LoadExtKind::S16,
                        4 => LoadExtKind::U32,
                        _ => LoadExtKind::S32,
                    };
                    let (bits, signed) = match kind {
                        LoadExtKind::U8 => (8, false),
                        LoadExtKind::S8 => (8, true),
                        LoadExtKind::U16 => (16, false),
                        LoadExtKind::S16 => (16, true),
                        LoadExtKind::U32 => (32, false),
                        LoadExtKind::S32 => (32, true),
                    };
                    let nt = self.int(bits);
                    let n = self.load(p, nt);
                    let to = self.ty(node.ty, DEVICE)?;
                    if nt == to { n } else { self.cast(if signed { Op::SExt } else { Op::ZExt }, to, n) }
                } else if node.ty == ir::Type::I1 {
                    let i8t = self.int(8);
                    let b = self.load(p, i8t);
                    let i1 = self.int(1);
                    self.cast(Op::Trunc, i1, b)
                } else if node.ty == ir::Type::Ptr {
                    return Err(self.err("loading a pointer from memory is not supported on AIR"));
                } else {
                    let ty = self.ty(node.ty, DEVICE)?;
                    self.load(p, ty)
                };
                self.def(v, x);
            }
            O::Store => {
                let p = self.val(a0)?;
                let p = self.offset_ptr(p, node.aux16);
                let mut x = self.rhs(node)?;
                if node.ty == ir::Type::Ptr {
                    return Err(self.err("storing a pointer to memory is not supported on AIR"));
                }
                if node.ty == ir::Type::I1 {
                    let i8t = self.int(8);
                    x = self.cast(Op::ZExt, i8t, x);
                }
                self.store(p, x);
            }
            O::MemCopy | O::MemFill => {
                let dst = self.val(a0)?;
                let len = if node.has_inline_imm1() {
                    let i64t = self.int(64);
                    self.cx.m.const_int(i64t, i64::from(node.aux16 as u16))
                } else {
                    let l = self.val(ir::Value(node.aux16 as u16 as u32))?;
                    let i64t = self.int(64);
                    let lt = self.vty(l);
                    if lt == i64t { l } else { self.cast(Op::ZExt, i64t, l) }
                };
                let no = self.cx.m.const_bool(false);
                let void = self.void();
                let ds = self.space(a0);
                if node.op == O::MemCopy {
                    let src = self.val(ir::Value(node.args[1]))?;
                    let ss = self.space(ir::Value(node.args[1]));
                    let kind = if node.subop == 1 { "memmove" } else { "memcpy" };
                    let name = format!("llvm.{kind}.p{ds}i8.p{ss}i8.i64");
                    self.call(&name, void, vec![dst, src, len, no], MEMCPY);
                } else {
                    let b = self.val(ir::Value(node.args[1]))?;
                    let i8t = self.int(8);
                    let bt = self.vty(b);
                    let b = if bt == i8t { b } else { self.cast(Op::Trunc, i8t, b) };
                    let name = format!("llvm.memset.p{ds}i8.i64");
                    self.call(&name, void, vec![dst, b, len, no], MEMSET);
                }
            }
            O::AtomicLoad | O::AtomicStore | O::AtomicRmw | O::AtomicCas => self.atomic(v, node)?,
            O::MemFence => {
                // `atomic_thread_fence` exists from MSL 3.2 (macOS 15, AIR 2.7).
                if self.cx.air < (2, 7) {
                    return Err(self.err("mem.fence needs macOS 15 or later on AIR (atomic_thread_fence is MSL 3.2)"));
                }
                let order = if node.subop == MemOrder::Relaxed as u8 { 0 } else { 5 };
                let (f, o, s) = (self.i32c(3), self.i32c(order), self.i32c(2));
                let void = self.void();
                self.call("air.atomic.fence", void, vec![f, o, s], ATOMIC);
            }
            O::Call => {
                let sym = node.args[0] as usize;
                let SymKind::Function(ci) = self.cx.ir.symbols[sym].1 else {
                    return Err(self.err(format!("call to @{}, which has no body; AIR links nothing", self.cx.ir.symbols[sym].0)));
                };
                if self.cx.ir.functions[ci].attrs.kernel.is_some() {
                    return Err(self.err("a kernel cannot be called"));
                }
                let callee = self.cx.funcs[ci].ok_or_else(|| self.err("callee not lowered"))?;
                let mut args = Vec::new();
                for &a in &self.func.value_lists[node.args[1] as usize] {
                    args.push(self.val(a)?);
                }
                let bl: Vec<Builtin> = self.cx.builtins.list(ci).collect();
                for b in bl {
                    let bv = *self.builtin_vals.get(&b).ok_or_else(|| self.err("a callee's builtin is missing"))?;
                    args.push(bv);
                }
                let ret = self.cx.m.func(callee).ret;
                let mut i = Inst::new(Op::Call, ret, args);
                i.callee = Some(callee);
                let x = self.push(i);
                if node.ty != ir::Type::Void {
                    self.def(v, x);
                }
            }
            O::Br => {
                let target = node.args[0] as usize;
                let args = self.func.value_lists[node.args[1] as usize].clone();
                let dest = self.edge(target, &args, &mut Vec::new())?;
                let void = self.void();
                let mut br = Inst::new(Op::Br, void, Vec::new());
                br.blocks = vec![dest];
                self.push(br);
            }
            O::BrIf => {
                let c = self.val(a0)?;
                let t = self.func.br_if_targets[node.args[1] as usize].clone();
                let mut seen = Vec::new();
                let td = self.edge(t.then_bb.index(), &t.then_args, &mut seen)?;
                let ed = self.edge(t.else_bb.index(), &t.else_args, &mut seen)?;
                let void = self.void();
                let mut br = Inst::new(Op::CondBr, void, vec![c]);
                br.blocks = vec![td, ed];
                self.push(br);
            }
            O::BrTable => {
                let x = self.val(a0)?;
                let t = self.func.br_tables[node.args[1] as usize].clone();
                let xt = self.vty(x);
                let mut ops = vec![x];
                let mut blocks = vec![self.edge(t.default_bb.index(), &[], &mut Vec::new())?];
                for &(val, bb) in &t.cases {
                    ops.push(self.cx.m.const_int(xt, val as i64));
                    blocks.push(self.edge(bb.index(), &[], &mut Vec::new())?);
                }
                let void = self.void();
                let mut sw = Inst::new(Op::Switch, void, ops);
                sw.blocks = blocks;
                self.push(sw);
            }
            O::Ret => {
                let vals = self.func.value_lists[node.args[0] as usize].clone();
                let void = self.void();
                let ops = match vals.as_slice() {
                    [] => Vec::new(),
                    [r] => vec![self.val(*r)?],
                    _ => return Err(self.err("AIR functions return at most one value")),
                };
                self.push(Inst::new(Op::Ret, void, ops));
            }
            O::Trap => {
                // A GPU cannot trap. In a kernel, a trap ends the thread; elsewhere it is unreachable.
                let void = self.void();
                if self.kernel {
                    self.push(Inst::new(Op::Ret, void, Vec::new()));
                } else {
                    self.push(Inst::new(Op::Unreachable, void, Vec::new()));
                }
            }
            O::Gpu => self.gpu(v, node)?,
            other => return Err(self.err(format!("`{}` is not supported on AIR yet", other.op_name()))),
        }
        Ok(())
    }

    /// Adds `inst` to the entry block, after the allocas already there and before the code.
    fn entry_inst(&mut self, inst: Inst) -> InstId {
        let entry = self.blocks[0].unwrap();
        let at = self.entry_top;
        self.entry_top += 1;
        let Value::Inst(id) = self.f.insert(entry, at, inst) else { unreachable!() };
        id
    }

    /// Integer operations with two results: the second goes to `v + 1`.
    fn two_results(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), AirError> {
        use Opcode as O;
        let t = node.ty;
        let bits = u32::from(t.fixed_bits().unwrap_or(32));
        if t == ir::Type::I1 || !t.is_int() {
            return Err(self.err(format!("`{}` on {t:?}", node.op.op_name())));
        }
        let ty = self.ty(t, DEVICE)?;
        let a = self.val(ir::Value(node.args[0]))?;
        let b = self.rhs(node)?;
        let (x, y) = match node.op {
            O::DivRemS => (self.bin(Op::SDiv, ty, a, b), self.bin(Op::SRem, ty, a, b)),
            O::DivRemU => (self.bin(Op::UDiv, ty, a, b), self.bin(Op::URem, ty, a, b)),
            O::AddOvfU => {
                let s = self.bin(Op::Add, ty, a, b);
                (s, self.icmp(Pred::Ult, s, a))
            }
            O::SubOvfU => {
                let s = self.bin(Op::Sub, ty, a, b);
                (s, self.icmp(Pred::Ult, a, b))
            }
            O::AddOvfS | O::SubOvfS => {
                // Overflow iff the sign of the result is wrong: ((a ^ s) & (b ^ s)) < 0 for
                // add, ((a ^ b) & (a ^ s)) < 0 for sub.
                let add = node.op == O::AddOvfS;
                let s = self.bin(if add { Op::Add } else { Op::Sub }, ty, a, b);
                let (p, q) = if add {
                    (self.bin(Op::Xor, ty, a, s), self.bin(Op::Xor, ty, b, s))
                } else {
                    (self.bin(Op::Xor, ty, a, b), self.bin(Op::Xor, ty, a, s))
                };
                let z = self.bin(Op::And, ty, p, q);
                let zero = self.int_const(t, 0)?;
                (s, self.icmp(Pred::Slt, z, zero))
            }
            _ => {
                // Multiply in twice the width.
                let wide_t = match bits {
                    8 => ir::Type::I16,
                    16 => ir::Type::I32,
                    32 => ir::Type::I64,
                    _ => return Err(self.err(format!("`{}` on {t:?} is not supported on AIR yet", node.op.op_name()))),
                };
                let signed = matches!(node.op, O::MulWideS | O::MulOvfS);
                let wide = self.ty(wide_t, DEVICE)?;
                let ext = if signed { Op::SExt } else { Op::ZExt };
                let (wa, wb) = (self.cast(ext, wide, a), self.cast(ext, wide, b));
                let p = self.bin(Op::Mul, wide, wa, wb);
                let lo = self.cast(Op::Trunc, ty, p);
                let sh = self.int_const(wide_t, i64::from(bits))?;
                let hi_w = self.bin(if signed { Op::AShr } else { Op::LShr }, wide, p, sh);
                let hi = self.cast(Op::Trunc, ty, hi_w);
                match node.op {
                    O::MulWideS | O::MulWideU => (lo, hi),
                    // Overflow iff the low half, extended back, is not the full product.
                    _ => {
                        let back = self.cast(ext, wide, lo);
                        (lo, self.icmp(Pred::Ne, back, p))
                    }
                }
            }
        };
        self.def(v, x);
        self.def(ir::Value(v.0 + 1), y);
        Ok(())
    }

    fn atomic(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), AirError> {
        let pv = ir::Value(node.args[0]);
        let (space_name, scope) = match self.space(pv) {
            DEVICE => ("global", 2),
            GROUP => ("local", 1),
            s => return Err(self.err(format!("atomics on {} memory; AIR atomics are on device or group memory", spaces::space_name(s)))),
        };
        let ty = self.ty(node.ty, DEVICE)?;
        let i32t = self.int(32);
        let f32t = self.cx.m.float();
        if ty != i32t && !(ty == f32t && node.op != Opcode::AtomicCas) {
            return Err(self.err("AIR atomics are on i32 (and f32 for load, store, xchg, add, sub)"));
        }
        let suf = self.type_suffix(ty)?;
        let p = self.val(pv)?;
        let p = self.typed_ptr(p, ty);
        let (zero, sc, vol) = (self.i32c(0), self.i32c(scope), self.cx.m.const_bool(true));
        match node.op {
            Opcode::AtomicLoad => {
                let x = self.call(&format!("air.atomic.{space_name}.load.{suf}"), ty, vec![p, zero, sc, vol], ATOMIC);
                self.def(v, x);
            }
            Opcode::AtomicStore => {
                let x = self.rhs(node)?;
                let void = self.void();
                self.call(&format!("air.atomic.{space_name}.store.{suf}"), void, vec![p, x, zero, sc, vol], ATOMIC);
            }
            Opcode::AtomicRmw => {
                let x = self.val(ir::Value(node.args[1]))?;
                let op = match node.subop & 0x0F {
                    0 => AtomicRmwOp::Add,
                    1 => AtomicRmwOp::Sub,
                    2 => AtomicRmwOp::And,
                    3 => AtomicRmwOp::Or,
                    4 => AtomicRmwOp::Xor,
                    5 => AtomicRmwOp::Nand,
                    6 => AtomicRmwOp::Xchg,
                    7 => AtomicRmwOp::MaxS,
                    8 => AtomicRmwOp::MinS,
                    9 => AtomicRmwOp::MaxU,
                    _ => AtomicRmwOp::MinU,
                };
                let name = match (op, ty == f32t) {
                    (AtomicRmwOp::Xchg, _) => format!("air.atomic.{space_name}.xchg.{suf}"),
                    (AtomicRmwOp::Add, true) => format!("air.atomic.{space_name}.add.f32"),
                    (AtomicRmwOp::Sub, true) => format!("air.atomic.{space_name}.sub.f32"),
                    (_, true) => return Err(self.err("f32 atomics have add, sub and xchg")),
                    (AtomicRmwOp::Nand, _) => return Err(self.err("AIR has no atomic nand")),
                    (op, false) => {
                        let (n, s) = match op {
                            AtomicRmwOp::Add => ("add", "s"),
                            AtomicRmwOp::Sub => ("sub", "s"),
                            AtomicRmwOp::And => ("and", "s"),
                            AtomicRmwOp::Or => ("or", "s"),
                            AtomicRmwOp::Xor => ("xor", "s"),
                            AtomicRmwOp::MaxS => ("max", "s"),
                            AtomicRmwOp::MinS => ("min", "s"),
                            AtomicRmwOp::MaxU => ("max", "u"),
                            _ => ("min", "u"),
                        };
                        format!("air.atomic.{space_name}.{n}.{s}.{suf}")
                    }
                };
                let x = self.call(&name, ty, vec![p, x, zero, sc, vol], ATOMIC);
                self.def(v, x);
            }
            _ => {
                // compare-exchange: `expected` goes through thread memory.
                let expected = self.val(ir::Value(node.args[1]))?;
                let desired = self.val(ir::Value(node.aux16 as u16 as u32))?;
                let pt = self.cx.m.ptr(i32t, THREAD);
                let mut a = Inst::new(Op::Alloca, pt, Vec::new());
                a.elem = Some(i32t);
                a.align = 4;
                let slot = Value::Inst(self.entry_inst(a));
                let void = self.void();
                let mut st = Inst::new(Op::Store, void, vec![expected, slot]);
                st.align = 4;
                self.push(st);
                let old = self.call(
                    &format!("air.atomic.{space_name}.cmpxchg.weak.{suf}"),
                    ty,
                    vec![p, slot, desired, zero, zero, sc, vol],
                    ATOMIC,
                );
                let ok = self.icmp(Pred::Eq, old, expected);
                self.def(v, old);
                self.def(ir::Value(v.0 + 1), ok);
            }
        }
        Ok(())
    }

    fn gpu(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), AirError> {
        let op = GpuOp::from_raw(node.subop).ok_or_else(|| self.err("bad GpuOp"))?;
        if let Some((b, comp)) = Builtin::of(op) {
            let bv = *self.builtin_vals.get(&b).ok_or_else(|| self.err("builtin not threaded"))?;
            let x = if self.cx.builtins.is_vector(b) {
                let i32t = self.int(32);
                let c = self.i32c(i64::from(comp));
                self.push(Inst::new(Op::ExtractElement, i32t, vec![bv, c]))
            } else {
                bv
            };
            self.def(v, x);
            return Ok(());
        }
        let void = self.void();
        match op {
            GpuOp::Barrier => {
                let (f, one) = (self.i32c(i64::from(node.args[0])), self.i32c(1));
                self.call("air.wg.barrier", void, vec![f, one], CONVERGENT);
            }
            GpuOp::IsFirst => {
                let i1 = self.int(1);
                let x = self.call("air.simd_is_first", i1, Vec::new(), CONVERGENT);
                self.def(v, x);
            }
            GpuOp::Ballot | GpuOp::Any | GpuOp::All => {
                let c = self.val(ir::Value(node.args[0]))?;
                let (name, ret) = match op {
                    GpuOp::Ballot => ("air.simd_ballot.i64", self.int(64)),
                    GpuOp::Any => ("air.simd_any", self.int(1)),
                    _ => ("air.simd_all", self.int(1)),
                };
                let x = self.call(name, ret, vec![c], CONVERGENT);
                self.def(v, x);
            }
            _ => {
                use GpuOp as G;
                let ty = self.ty(node.ty, DEVICE)?;
                let is_int = !node.ty.is_float();
                let (name, sign) = match op {
                    G::Shuffle => ("shuffle", "s"),
                    G::ShuffleXor => ("shuffle_xor", "s"),
                    G::ShuffleUp => ("shuffle_up", "s"),
                    G::ShuffleDown => ("shuffle_down", "s"),
                    G::Broadcast => ("broadcast", "s"),
                    G::BroadcastFirst => ("broadcast_first", "s"),
                    G::ReduceAdd => ("sum", "s"),
                    G::ReduceMin | G::ReduceMinS => ("min", "s"),
                    G::ReduceMax | G::ReduceMaxS => ("max", "s"),
                    G::ReduceMinU => ("min", "u"),
                    G::ReduceMaxU => ("max", "u"),
                    G::ScanInclAdd => ("prefix_inclusive_sum", "s"),
                    _ => ("prefix_exclusive_sum", "s"),
                };
                if is_int && matches!(op, G::ReduceMin | G::ReduceMax) {
                    return Err(self.err("integer gpu.reduce.min/max need a sign: reduce.min_s, reduce.min_u"));
                }
                let suf = self.type_suffix(ty)?;
                let full = if is_int { format!("air.simd_{name}.{sign}.{suf}") } else { format!("air.simd_{name}.{suf}") };
                let mut args = vec![self.val(ir::Value(node.args[0]))?];
                if op.operand_count() == 2 {
                    // The shuffles take their lane as a ushort.
                    let lane = self.val(ir::Value(node.args[1]))?;
                    let i16t = self.int(16);
                    args.push(self.cast(Op::Trunc, i16t, lane));
                }
                let x = self.call(&full, ty, args, CONVERGENT);
                self.def(v, x);
            }
        }
        Ok(())
    }
}
