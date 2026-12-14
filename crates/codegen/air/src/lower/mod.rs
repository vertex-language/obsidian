//! Obsidian IR → the AIR model (`obsidian_llvm_bc::Module`).
//!
//! Split into focused submodules:
//! - `builtins`: GPU builtin queries and call-graph propagation
//! - `ctx`: module-wide context, globals, function constants, and declarations
//! - `inst`: scalar, bitwise, float, comparison, and conversion lowering
//! - `mem_ctl`: memory, atomics, calls, control flow, and multi-result ops
//! - `v128`: `v32` / `v64` / `v128` SIMD vector lowering
//! - `gpu`: barriers, subgroup/quad ops, and `air.*` target intrinsics

mod builtins;
mod ctx;
mod gpu;
mod inst;
mod mem_ctl;
mod v128;

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use obsidian_ir as ir;
use obsidian_ir::Opcode;
use obsidian_llvm_bc::{self as bc, Attr, BlockId, Inst, InstId, Op, Pred, TypeId, Value};

use crate::spaces::{DEVICE, THREAD};
use crate::AirError;

use self::builtins::Builtin;
pub use self::builtins::builtin_use;
pub use self::ctx::Ctx;

// ---- intrinsic attribute sets, as xcrun gives them -----------------------------------

pub(super) const PURE: &[Attr] = &[Attr::MustProgress, Attr::NoFree, Attr::NoSync, Attr::NoUnwind, Attr::ReadNone, Attr::WillReturn];
pub(super) const CONVERGENT: &[Attr] = &[Attr::Convergent, Attr::MustProgress, Attr::NoUnwind, Attr::WillReturn];
pub(super) const ATOMIC: &[Attr] = &[Attr::MustProgress, Attr::NoUnwind, Attr::WillReturn];
pub(super) const MEMCPY: &[Attr] = &[Attr::ArgMemOnly, Attr::MustProgress, Attr::NoFree, Attr::NoUnwind, Attr::WillReturn];
pub(super) const MEMSET: &[Attr] = &[Attr::ArgMemOnly, Attr::NoFree, Attr::NoUnwind, Attr::WillReturn, Attr::WriteOnly];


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
    /// Concrete LLVM type for each `ir::Type::Handle` value (e.g. `<64 x float>` or `<64 x half>`).
    handle_tys: Vec<Option<TypeId>>,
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
        handle_tys: vec![None; func.insts.len()],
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
        if t == ir::Type::Handle {
            return self.handle_tys[v.index()]
                .ok_or_else(|| self.err(format!("cannot infer concrete AIR type for handle %v{}", v.0)));
        }
        let s = if t == ir::Type::Ptr { self.space(v) } else { DEVICE };
        self.ty(t, s)
    }

    /// Infers the concrete AIR vector type (`<64 x float>` / `<64 x half>`) of every `Type::Handle` value.
    fn infer_handle_tys(&mut self) -> Result<(), AirError> {
        use obsidian_ir::intrinsics::air::AirIntrinsic as A;
        let f32t = self.cx.m.float();
        let f16t = self.cx.m.half();
        let mat_f32 = self.cx.m.vector(f32t, 64);
        let mat_f16 = self.cx.m.vector(f16t, 64);
        for (i, node) in self.func.insts.iter().enumerate() {
            if node.op == Opcode::TargetIntrinsic && node.ty == ir::Type::Handle {
                let ty = match A::from_id(node.aux16 as u16) {
                    Some(
                        A::SimdgroupMatrix8x8LoadF32
                        | A::SimdgroupMatrix8x8MmaF32
                        | A::SimdgroupMatrix8x8ZeroF32
                        | A::SimdgroupMatrix8x8MmaF16F32,
                    ) => Some(mat_f32),
                    Some(A::SimdgroupMatrix8x8LoadF16 | A::SimdgroupMatrix8x8MmaF16 | A::SimdgroupMatrix8x8ZeroF16) => {
                        Some(mat_f16)
                    }
                    _ => None,
                };
                self.handle_tys[i] = ty;
            }
        }
        let mut changed = true;
        while changed {
            changed = false;
            for b in &self.func.blocks {
                for &v in &b.insts {
                    let node = self.func.insts[v.index()];
                    match node.op {
                        Opcode::Select if node.ty == ir::Type::Handle => {
                            let t = self.handle_tys[node.args[0] as usize].or(self.handle_tys[node.args[1] as usize]);
                            if let Some(t) = t {
                                if self.handle_tys[v.index()].is_none() {
                                    self.handle_tys[v.index()] = Some(t);
                                    changed = true;
                                }
                            }
                        }
                        Opcode::Store if !node.has_inline_imm1() => {
                            let ptr_i = node.args[0] as usize;
                            let val_i = node.args[1] as usize;
                            if self.func.insts[val_i].ty == ir::Type::Handle
                                && self.func.insts[ptr_i].op == Opcode::StackSlot
                            {
                                if let Some(t) = self.handle_tys[val_i] {
                                    if self.handle_tys[ptr_i].is_none() {
                                        self.handle_tys[ptr_i] = Some(t);
                                        changed = true;
                                    }
                                }
                            }
                        }
                        Opcode::Load if node.ty == ir::Type::Handle => {
                            let ptr_i = node.args[0] as usize;
                            if let Some(t) = self.handle_tys[ptr_i] {
                                if self.handle_tys[v.index()].is_none() {
                                    self.handle_tys[v.index()] = Some(t);
                                    changed = true;
                                }
                            }
                        }
                        Opcode::MemCopy => {
                            let dst_i = node.args[0] as usize;
                            let src_i = node.args[1] as usize;
                            if self.func.insts[dst_i].op == Opcode::StackSlot
                                && self.func.insts[src_i].op == Opcode::StackSlot
                            {
                                let t = self.handle_tys[dst_i].or(self.handle_tys[src_i]);
                                if let Some(t) = t {
                                    if self.handle_tys[dst_i].is_none() {
                                        self.handle_tys[dst_i] = Some(t);
                                        changed = true;
                                    }
                                    if self.handle_tys[src_i].is_none() {
                                        self.handle_tys[src_i] = Some(t);
                                        changed = true;
                                    }
                                }
                            }
                        }
                        Opcode::Br => {
                            let dst = node.args[0] as usize;
                            let args = &self.func.value_lists[node.args[1] as usize];
                            for (pi, &a) in args.iter().enumerate() {
                                if let Some(&p) = self.func.blocks[dst].params.get(pi) {
                                    if self.func.insts[p.index()].ty == ir::Type::Handle {
                                        if let Some(t) = self.handle_tys[a.index()] {
                                            if self.handle_tys[p.index()].is_none() {
                                                self.handle_tys[p.index()] = Some(t);
                                                changed = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        Opcode::BrIf => {
                            let tr = &self.func.br_if_targets[node.args[1] as usize];
                            for (dst, args) in [(tr.then_bb.index(), &tr.then_args), (tr.else_bb.index(), &tr.else_args)] {
                                for (pi, &a) in args.iter().enumerate() {
                                    if let Some(&p) = self.func.blocks[dst].params.get(pi) {
                                        if self.func.insts[p.index()].ty == ir::Type::Handle {
                                            if let Some(t) = self.handle_tys[a.index()] {
                                                if self.handle_tys[p.index()].is_none() {
                                                    self.handle_tys[p.index()] = Some(t);
                                                    changed = true;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        Ok(())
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

    /// `i8 addrspace(s)*` → `elem addrspace(s)*` (no-op for opaque pointers).
    fn typed_ptr(&mut self, p: Value, elem: TypeId) -> Value {
        let pt = self.vty(p);
        let (old_elem, space) = match self.cx.m.type_of(pt) {
            bc::Type::OpaquePtr(_) => return p,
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
        self.load_aligned(p, ty, None)
    }

    fn load_aligned(&mut self, p: Value, ty: TypeId, explicit_align: Option<u32>) -> Value {
        let tp = self.typed_ptr(p, ty);
        let mut i = Inst::new(Op::Load, ty, vec![tp]);
        i.align = explicit_align.unwrap_or_else(|| self.mem_align(ty));
        self.push(i)
    }

    fn store_aligned(&mut self, p: Value, v: Value, explicit_align: Option<u32>) {
        let ty = self.vty(v);
        let tp = self.typed_ptr(p, ty);
        let void = self.void();
        let mut i = Inst::new(Op::Store, void, vec![v, tp]);
        i.align = explicit_align.unwrap_or_else(|| self.mem_align(ty));
        self.push(i);
    }

    /// The alignment a load or store of `ty` may assume. IR loads carry no alignment, so a
    /// `v128` assumes only its 4-byte lanes' (Metal's `packed_float4`), not 16.
    fn mem_align(&mut self, ty: TypeId) -> u32 {
        match self.cx.m.type_of(ty) {
            bc::Type::Vector { elem, .. } => {
                let elem = *elem;
                self.cx.m.size_of(elem) as u32
            }
            _ => self.cx.m.align_of(ty) as u32,
        }
    }


    fn fit_int(&mut self, v: Value, to: TypeId) -> Value {
        let from = self.vty(v);
        if from == to {
            return v;
        }
        let (fb, tb) = (self.cx.m.size_of(from), self.cx.m.size_of(to));
        let from_i1 = matches!(self.cx.m.type_of(from), bc::Type::Int(1));
        if from_i1 || fb < tb { self.cast(Op::ZExt, to, v) } else { self.cast(Op::Trunc, to, v) }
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
        self.infer_handle_tys()?;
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
                let v = match p.kind {
                    ir::KernelParamKind::VertexInput
                    | ir::KernelParamKind::StagePosition
                    | ir::KernelParamKind::FragmentInput => {
                        let want = self.ty(p.elem, THREAD)?;
                        if self.vty(arg) == want { arg } else { self.cast(Op::Bitcast, want, arg) }
                    }
                    ir::KernelParamKind::Texture2d | ir::KernelParamKind::Sampler => arg,
                    ir::KernelParamKind::Buffer => {
                        let i8t = self.int(8);
                        self.typed_ptr(arg, i8t)
                    }
                    ir::KernelParamKind::Scalar => {
                        let ty = self.ty(p.elem, THREAD)?;
                        if p.elem == ir::Type::I1 {
                            let i8t = self.int(8);
                            let b = self.load(arg, i8t);
                            let zero = self.cx.m.const_int(i8t, 0);
                            self.icmp(Pred::Ne, b, zero)
                        } else {
                            self.load(arg, ty)
                        }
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


    fn entry_inst(&mut self, inst: Inst) -> InstId {
        let entry = self.blocks[0].unwrap();
        let at = self.entry_top;
        self.entry_top += 1;
        let Value::Inst(id) = self.f.insert(entry, at, inst) else { unreachable!() };
        id
    }
}

/// The AIR intrinsic suffix of a float type: `f16` or `f32`.
pub(super) fn fsuf(t: ir::Type) -> &'static str {
    if t == ir::Type::F16 { "f16" } else { "f32" }
}
