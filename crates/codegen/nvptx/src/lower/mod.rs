//! Obsidian IR → PTX text lowering, split into focused submodules.

mod arith;
mod asm;
mod half;
mod inst;
mod mem_call;
mod module;
mod regs;
mod simd;

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::fmt::Write;

use obsidian_ir as ir;
use obsidian_ir::{MemSpace, Opcode, Type};

use crate::PtxError;

use self::module::DYN_SMEM;
pub use self::module::{lower, Ctx};
pub use self::regs::{bits, bty, f, fty, is_half, is_vec, rc_of, sty, uty, Rc, Reg};

// ---- one function -----------------------------------------------------------------------

pub struct Fx<'c, 'a> {
    pub cx: &'c mut Ctx<'a>,
    pub fi: usize,
    pub func: &'a ir::Function,
    pub name: String,
    pub kernel: bool,
    regs: [u32; 5],
    pub vals: Vec<Option<Reg>>,
    pub body: Vec<String>,
    locals: Vec<String>,
    labels: u32,
    block_labels: Vec<String>,
    reachable: Vec<bool>,
    /// Types that differ from the node's: a direct call's result has its callee's type.
    pub(super) ty_over: BTreeMap<u32, Type>,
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

fn rpo(func: &ir::Function) -> Vec<usize> {
    let n = func.blocks.len();
    if n == 0 {
        return Vec::new();
    }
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

impl<'c, 'a> Fx<'c, 'a> {
    pub(super) fn new(cx: &'c mut Ctx<'a>, fi: usize) -> Result<Self, PtxError> {
        let func = &cx.ir.functions[fi];
        let name = cx.fn_names[fi].clone();
        Ok(Self {
            fi,
            func,
            name,
            kernel: func.attrs.kernel.is_some(),
            regs: [0; 5],
            vals: vec![None; func.insts.len() + 1],
            body: Vec::new(),
            locals: Vec::new(),
            labels: 0,
            block_labels: (0..func.blocks.len()).map(|b| format!("$L__BB{b}")).collect(),
            reachable: vec![false; func.blocks.len()],
            ty_over: BTreeMap::new(),
            cx,
        })
    }

    pub fn err(&self, msg: impl Into<String>) -> PtxError {
        PtxError::in_func(&self.func.name, msg)
    }

    /// Whether this function's own arithmetic may be approximate.
    pub fn fast(&self) -> bool {
        self.cx.opts.fast_math && !obsidian_gpu::math::is_math_function(self.func)
    }

    pub fn reg(&mut self, c: Rc) -> Reg {
        let i = c.pool();
        if c.words() > 0 {
            // Vectors take consecutive words of the `%rq` pool, numbered from 0.
            let n = self.regs[i];
            self.regs[i] += c.words();
            return Reg { c, n };
        }
        self.regs[i] += 1;
        Reg { c, n: self.regs[i] }
    }

    pub fn reg_for(&mut self, t: Type) -> Result<Reg, PtxError> {
        let c = rc_of(t).ok_or_else(|| self.err(format!("{t:?} values are not supported on nvptx yet")))?;
        Ok(self.reg(c))
    }

    /// Emits one instruction (the `;` is added).
    pub fn op(&mut self, s: impl AsRef<str>) {
        self.body.push(format!("\t{};", s.as_ref()));
    }

    /// Emits a line as is.
    pub fn raw(&mut self, s: &str) {
        self.body.push(format!("\t{s}"));
    }

    pub fn label(&mut self, l: &str) {
        self.body.push(format!("{l}:"));
    }

    pub fn new_label(&mut self) -> String {
        self.labels += 1;
        format!("$L__{}_{}", self.fi, self.labels)
    }

    pub fn val(&self, v: ir::Value) -> Result<Reg, PtxError> {
        self.vals.get(v.index()).copied().flatten().ok_or_else(|| self.err(format!("%v{} is used before it is defined", v.0)))
    }

    pub fn ty_of(&self, v: ir::Value) -> Type {
        self.ty_over.get(&v.0).copied().unwrap_or(self.func.insts[v.index()].ty)
    }

    pub fn def(&mut self, v: ir::Value, r: Reg) {
        if v.index() >= self.vals.len() {
            self.vals.resize(v.index() + 1, None);
        }
        self.vals[v.index()] = Some(r);
    }

    /// A fresh register for `v`, recorded as its value.
    pub fn defnew(&mut self, v: ir::Value) -> Result<Reg, PtxError> {
        let r = self.reg_for(self.ty_of(v))?;
        self.def(v, r);
        Ok(r)
    }

    /// The inferred space of pointer `v` (generic when unconstrained).
    pub fn space(&self, v: ir::Value) -> MemSpace {
        self.cx.spaces.get(self.fi, v).unwrap_or(MemSpace::Generic)
    }

    /// The state-space qualifier for loads and stores through a `space` pointer.
    pub fn ss(space: MemSpace) -> &'static str {
        match space {
            MemSpace::Device | MemSpace::Const => ".global",
            MemSpace::Group => ".shared",
            MemSpace::Private => ".local",
            MemSpace::Generic => "",
        }
    }

    /// `r`, an address in `from`'s own form, as an address in `to`'s form.
    pub fn convert_ptr(&mut self, r: Reg, from: MemSpace, to: MemSpace) -> Reg {
        if from == to || (matches!(from, MemSpace::Device | MemSpace::Const) && matches!(to, MemSpace::Device | MemSpace::Const)) {
            return r;
        }
        let out = self.reg(Rc::B64);
        let qual = |s: MemSpace| match s {
            MemSpace::Group => "shared",
            MemSpace::Private => "local",
            _ => "global",
        };
        if to == MemSpace::Generic {
            self.op(format!("cvta.{}.u64 {out}, {r}", qual(from)));
        } else if from == MemSpace::Generic {
            self.op(format!("cvta.to.{}.u64 {out}, {r}", qual(to)));
        } else {
            let g = self.reg(Rc::B64);
            self.op(format!("cvta.{}.u64 {g}, {r}", qual(from)));
            self.op(format!("cvta.to.{}.u64 {out}, {g}", qual(to)));
        }
        out
    }

    /// Pointer `v` as a generic address.
    pub fn generic(&mut self, v: ir::Value) -> Result<Reg, PtxError> {
        let r = self.val(v)?;
        let s = self.space(v);
        Ok(self.convert_ptr(r, s, MemSpace::Generic))
    }

    /// An integer immediate of type `t`, printed as PTX wants it.
    pub fn imm(t: Type, v: i64) -> String {
        match t {
            Type::I8 => (v as i8 as i16).to_string(),
            Type::I16 => (v as i16).to_string(),
            Type::I32 => (v as i32).to_string(),
            _ => v.to_string(),
        }
    }

    /// The second operand of a binary node: a register, or the inline immediate.
    pub fn rhs(&self, node: &ir::InstNode) -> Result<String, PtxError> {
        if node.has_inline_imm1() {
            Ok(Self::imm(node.ty, i64::from(node.inline_imm1())))
        } else {
            Ok(self.val(ir::Value(node.args[1]))?.to_string())
        }
    }

    /// Integer operand `v` (of type `t`) with an `i8`'s upper byte made clean: sign- or
    /// zero-extended within its 16-bit register.
    pub fn clean(&mut self, r: String, t: Type, signed: bool) -> String {
        if t != Type::I8 {
            return r;
        }
        if let Ok(v) = r.parse::<i64>() {
            return if signed { (v as i8).to_string() } else { (v as u8).to_string() };
        }
        let o = self.reg(Rc::B16);
        if signed {
            self.op(format!("cvt.s16.s8 {o}, {r}"));
        } else {
            self.op(format!("and.b16 {o}, {r}, 255"));
        }
        o.to_string()
    }

    pub fn clean_val(&mut self, v: ir::Value, signed: bool) -> Result<String, PtxError> {
        let r = self.val(v)?.to_string();
        let t = self.ty_of(v);
        Ok(self.clean(r, t, signed))
    }

    pub fn clean_rhs(&mut self, node: &ir::InstNode, signed: bool) -> Result<String, PtxError> {
        let r = self.rhs(node)?;
        Ok(self.clean(r, node.ty, signed))
    }

    /// A predicate as an integer register of class `c`: 1 / 0 (or -1 / 0 when `signed`).
    pub fn pred_to_int(&mut self, p: Reg, c: Rc, signed: bool) -> Reg {
        let o = self.reg(c);
        let t = match c {
            Rc::B16 => "b16",
            Rc::B64 => "b64",
            _ => "b32",
        };
        let one = if signed { "-1" } else { "1" };
        self.op(format!("selp.{t} {o}, {one}, 0, {p}"));
        o
    }

    /// Integer register `r` (class `c`) as a predicate: `r != 0`.
    pub fn int_to_pred(&mut self, r: &str, c: Rc) -> Reg {
        let p = self.reg(Rc::Pred);
        let t = match c {
            Rc::B16 => "b16",
            Rc::B64 => "b64",
            _ => "b32",
        };
        self.op(format!("setp.ne.{t} {p}, {r}, 0"));
        p
    }

    /// An integer register as a `.u32` register (shift amounts, lanes).
    pub fn to_u32(&mut self, r: &str, t: Type) -> String {
        if r.parse::<i64>().is_ok() {
            return String::from(r);
        }
        match t {
            Type::I32 => String::from(r),
            Type::I8 | Type::I16 => {
                let o = self.reg(Rc::B32);
                self.op(format!("cvt.u32.u16 {o}, {r}"));
                o.to_string()
            }
            _ => {
                let o = self.reg(Rc::B32);
                self.op(format!("cvt.u32.u64 {o}, {r}"));
                o.to_string()
            }
        }
    }

    // ---- structure --------------------------------------------------------------------

    pub(super) fn run(&mut self) -> Result<(), PtxError> {
        let order = rpo(self.func);
        for &b in &order {
            self.reachable[b] = true;
        }
        for &b in &order {
            if b != 0 && successors(self.func, b).contains(&0) {
                return Err(self.err("a branch to the entry block; give the loop its own header block"));
            }
        }
        self.params()?;
        // Block parameters get their registers up front: edges assign them.
        for (bi, b) in self.func.blocks.iter().enumerate() {
            if bi == 0 || !self.reachable[bi] {
                continue;
            }
            for &p in &b.params {
                self.defnew(p)?;
            }
        }
        for &bi in &order {
            if bi != 0 {
                let l = self.block_labels[bi].clone();
                self.label(&l);
            }
            for &v in &self.func.blocks[bi].insts {
                let node = self.func.insts[v.index()];
                self.inst(v, &node)?;
            }
        }
        Ok(())
    }

    /// The `.param` type of a device-function parameter or result (scalars).
    pub(super) fn abi_ty(t: Type) -> &'static str {
        match t {
            Type::I64 | Type::F64 | Type::Ptr => "b64",
            _ => "b32",
        }
    }

    /// A `.param` declaration of type `t` named `name`, without `.param`: `.b32 x`, or a
    /// byte array for `v64` / `v128`, as CUDA passes `float2` / `float4`.
    pub(super) fn abi_decl(t: Type, name: &str) -> String {
        match t {
            Type::V64 => format!(".align 8 .b8 {name}[8]"),
            Type::V128 => format!(".align 16 .b8 {name}[16]"),
            _ => format!(".{} {name}", Self::abi_ty(t)),
        }
    }

    /// Where each of several results goes in a function's one return
    /// `.param` (a byte array, as LLVM returns a struct): their offsets,
    /// and the array's size and alignment. Each value takes its `.param`
    /// size (`abi_ty`, or 8 / 16 for vectors), aligned to it.
    pub(super) fn ret_layout(tys: &[Type]) -> (Vec<u32>, u32, u32) {
        let (mut offsets, mut end, mut align) = (Vec::new(), 0u32, 4u32);
        for &t in tys {
            let size = match t {
                Type::V128 => 16,
                Type::V64 => 8,
                t if Self::abi_ty(t) == "b64" => 8,
                _ => 4,
            };
            end = end.div_ceil(size) * size;
            offsets.push(end);
            end += size;
            align = align.max(size);
        }
        (offsets, end.div_ceil(align) * align, align)
    }

    /// The return `.param` declaration for `tys`, without `.param`: one
    /// value as `abi_decl`, several as a byte array (`ret_layout`).
    pub(super) fn ret_decl(tys: &[Type], name: &str) -> String {
        match tys {
            [t] => Self::abi_decl(*t, name),
            _ => {
                let (_, size, align) = Self::ret_layout(tys);
                format!(".align {align} .b8 {name}[{size}]")
            }
        }
    }

    /// `st.param` of `x` (type `t`) into `name`: `i1`, `i8`, `i16` and 16-bit floats widen to 32
    /// bits, as CUDA promotes them.
    pub(super) fn abi_store(&mut self, name: &str, t: Type, x: Reg) {
        match t {
            Type::I1 => {
                let w = self.pred_to_int(x, Rc::B32, false);
                self.op(format!("st.param.b32 [{name}], {w}"));
            }
            Type::I8 | Type::I16 | Type::F16 | Type::Bf16 => {
                let w = self.reg(Rc::B32);
                self.op(format!("cvt.u32.u16 {w}, {x}"));
                self.op(format!("st.param.b32 [{name}], {w}"));
            }
            Type::V64 | Type::V128 => self.op(format!("st.param.v{}.b32 [{name}], {x}", x.c.words())),
            _ => self.op(format!("st.param.{} [{name}], {x}", Self::abi_ty(t))),
        }
    }

    /// `ld.param` of a value of type `t` from `name`, into a new register.
    pub(super) fn abi_load(&mut self, name: &str, t: Type) -> Result<Reg, PtxError> {
        Ok(match t {
            Type::I1 => {
                let b = self.reg(Rc::B32);
                self.op(format!("ld.param.b32 {b}, [{name}]"));
                self.int_to_pred(&b.to_string(), Rc::B32)
            }
            Type::I8 | Type::I16 | Type::F16 | Type::Bf16 => {
                let b = self.reg(Rc::B32);
                self.op(format!("ld.param.b32 {b}, [{name}]"));
                let r = self.reg(Rc::B16);
                self.op(format!("cvt.u16.u32 {r}, {b}"));
                r
            }
            Type::V64 | Type::V128 => {
                let r = self.reg_for(t)?;
                self.op(format!("ld.param.v{}.b32 {r}, [{name}]", r.c.words()));
                r
            }
            _ => {
                let r = self.reg_for(t)?;
                self.op(format!("ld.param.{} {r}, [{name}]", Self::abi_ty(t)));
                r
            }
        })
    }

    fn params(&mut self) -> Result<(), PtxError> {
        let entry = self.func.blocks[0].params.clone();
        if let Some(k) = self.func.attrs.kernel.clone() {
            let mut group_params = 0;
            for (i, p) in k.params.iter().enumerate() {
                let v = entry[i];
                let pname = format!("{}_param_{i}", self.name);
                let r = match p.space {
                    MemSpace::Generic => {
                        let r = self.defnew(v)?;
                        match p.elem {
                            Type::I1 => {
                                let b = self.reg(Rc::B16);
                                self.op(format!("ld.param.u8 {b}, [{pname}]"));
                                let pr = self.int_to_pred(&b.to_string(), Rc::B16);
                                self.def(v, pr);
                                continue;
                            }
                            Type::I8 => self.op(format!("ld.param.u8 {r}, [{pname}]")),
                            Type::V64 | Type::V128 => self.op(format!("ld.param.v{}.b32 {r}, [{pname}]", r.c.words())),
                            Type::V32 => self.op(format!("ld.param.b32 {r}, [{pname}]")),
                            t => self.op(format!("ld.param.{} {r}, [{pname}]", bty(t))),
                        }
                        r
                    }
                    MemSpace::Group => {
                        group_params += 1;
                        if group_params > 1 {
                            return Err(self.err("nvptx kernels take at most one ptr(group) parameter (CUDA has one dynamic shared buffer)"));
                        }
                        self.cx.dyn_smem = true;
                        let raw = self.reg(Rc::B64);
                        self.op(format!("mov.u64 {raw}, {DYN_SMEM}"));
                        let to = self.space(v);
                        self.convert_ptr(raw, MemSpace::Group, to)
                    }
                    _ => {
                        // Buffers arrive as generic device addresses.
                        let raw = self.reg(Rc::B64);
                        self.op(format!("ld.param.u64 {raw}, [{pname}]"));
                        let to = self.space(v);
                        self.convert_ptr(raw, MemSpace::Generic, to)
                    }
                };
                self.def(v, r);
            }
        } else {
            for (i, &t) in self.func.param_types.iter().enumerate() {
                let v = entry[i];
                let pname = format!("{}_param_{i}", self.name);
                let r = self.abi_load(&pname, t)?;
                self.def(v, r);
            }
        }
        Ok(())
    }

    /// The function's header (`.visible .entry k(...)` / `.func (...) f(...)`) and full text.
    pub(super) fn finish(self) -> (String, String) {
        let mut head = String::new();
        if let Some(k) = &self.func.attrs.kernel {
            let _ = write!(head, ".visible .entry {}(", self.name);
            let mut first = true;
            for (i, p) in k.params.iter().enumerate() {
                let decl = match p.space {
                    MemSpace::Group => continue,
                    MemSpace::Generic => match p.elem {
                        Type::I1 | Type::I8 => String::from(".u8"),
                        Type::I16 => String::from(".u16"),
                        Type::F16 | Type::Bf16 => String::from(".b16"),
                        Type::I32 => String::from(".u32"),
                        Type::V32 => String::from(".b32"),
                        Type::I64 => String::from(".u64"),
                        Type::F32 => String::from(".f32"),
                        Type::F64 => String::from(".f64"),
                        Type::V64 | Type::V128 => String::new(),
                        _ => String::from(".u64"),
                    },
                    _ => {
                        let align = (bits(p.elem).max(8) / 8).clamp(1, 16);
                        format!(".u64 .ptr .global .align {align}")
                    }
                };
                head.push_str(if first { "\n" } else { ",\n" });
                first = false;
                let pname = format!("{}_param_{i}", self.name);
                if decl.is_empty() {
                    // float2 / float4 by value: a byte array aligned like the vector.
                    let _ = write!(head, "\t.param {}", Self::abi_decl(p.elem, &pname));
                } else {
                    let _ = write!(head, "\t.param {decl} {pname}");
                }
            }
            head.push_str(if first { ")" } else { "\n)" });
        } else {
            head.push_str(".func ");
            if !self.func.return_types.is_empty() {
                let _ = write!(head, "(.param {}) ", Self::ret_decl(&self.func.return_types, "func_retval0"));
            }
            let _ = write!(head, "{}(", self.name);
            for (i, &t) in self.func.param_types.iter().enumerate() {
                head.push_str(if i == 0 { "\n" } else { ",\n" });
                let _ = write!(head, "\t.param {}", Self::abi_decl(t, &format!("{}_param_{i}", self.name)));
            }
            head.push_str(if self.func.param_types.is_empty() { ")" } else { "\n)" });
        }
        let mut text = head.clone();
        if let Some(k) = &self.func.attrs.kernel {
            if k.max_threads > 0 {
                let _ = write!(text, "\n.maxntid {}, 1, 1", k.max_threads);
            }
        }
        text.push_str("\n{\n");
        for l in &self.locals {
            let _ = writeln!(text, "\t{l}");
        }
        for (c, prefix) in [(Rc::Pred, ".pred \t%p"), (Rc::B16, ".b16 \t%rs"), (Rc::B32, ".b32 \t%r"), (Rc::B64, ".b64 \t%rd")] {
            let n = self.regs[c.pool()];
            if n > 0 {
                let _ = writeln!(text, "\t.reg {prefix}<{}>;", n + 1);
            }
        }
        if self.regs[Rc::V4.pool()] > 0 {
            let _ = writeln!(text, "\t.reg .b32 \t%rq<{}>;", self.regs[Rc::V4.pool()]);
        }
        text.push('\n');
        for l in &self.body {
            text.push_str(l);
            text.push('\n');
        }
        text.push_str("}\n");
        (head, text)
    }

    /// Assigns block `target`'s parameters from `args` (a parallel copy).
    pub(super) fn copies(&mut self, target: usize, args: &[ir::Value]) -> Result<(), PtxError> {
        let params = self.func.blocks[target].params.clone();
        if params.len() != args.len() {
            return Err(self.err("a branch passes the wrong number of block arguments"));
        }
        let dsts: Vec<Reg> = params.iter().map(|&p| self.val(p)).collect::<Result<_, _>>()?;
        let srcs: Vec<Reg> = args.iter().map(|&a| self.val(a)).collect::<Result<_, _>>()?;
        let overlap = srcs.iter().enumerate().any(|(i, s)| dsts.iter().enumerate().any(|(j, d)| i != j && s == d));
        let srcs = if overlap {
            let mut tmp = Vec::new();
            for &s in &srcs {
                let t = self.reg(s.c);
                self.mov(t, s);
                tmp.push(t);
            }
            tmp
        } else {
            srcs
        };
        for (d, s) in dsts.into_iter().zip(srcs) {
            if d != s {
                self.mov(d, s);
            }
        }
        Ok(())
    }

    pub fn mov(&mut self, d: Reg, s: Reg) {
        let t = match d.c {
            Rc::Pred => "pred",
            Rc::B16 => "b16",
            Rc::B32 => "b32",
            Rc::B64 => "b64",
            Rc::V1 | Rc::V2 | Rc::V4 => {
                for i in 0..d.c.words() {
                    self.op(format!("mov.b32 {}, {}", d.word(i), s.word(i)));
                }
                return;
            }
        };
        self.op(format!("mov.{t} {d}, {s}"));
    }

    pub(super) fn block_label(&self, b: usize) -> Result<String, PtxError> {
        if b < self.reachable.len() && self.reachable[b] {
            Ok(self.block_labels[b].clone())
        } else {
            Err(self.err("a branch to an unreachable block"))
        }
    }

    // ---- instructions -----------------------------------------------------------------

}
