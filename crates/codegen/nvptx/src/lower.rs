//! Obsidian IR → PTX text.
//!
//! - Every SSA value gets its own virtual register; `ptxas` allocates. `i1` is `.pred`,
//!   `i8`/`i16` are `.b16` (PTX has no 8-bit registers), `i32`/`f32` are `.b32`, and
//!   `i64`/`f64`/`ptr` are `.b64`.
//! - An `i8` lives in a 16-bit register whose upper byte is not kept clean; operations that
//!   read the upper byte (comparisons, division, right shifts, extensions…) first extend it.
//! - Block parameters are registers assigned by copies on each edge, so PTX's own
//!   unstructured branches are enough: no `phi`, no structurizer.
//! - A pointer keeps the address form of its inferred space (global, shared, local) and is
//!   converted with `cvta` only where it is created: everything connected to it shares its space.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use core::fmt::Write as _;

use obsidian_gpu::{Conflict, Reach, Spaces, SymSpace};
use obsidian_ir as ir;
use obsidian_ir::{FloatCC, IntCC, MemSpace, Opcode, SymKind, Type};

use crate::target::{sm_min_ptx, Feature};
use crate::{PtxError, PtxOptions};

// ---- registers --------------------------------------------------------------------

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Rc {
    Pred,
    B16,
    B32,
    B64,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Reg {
    pub c: Rc,
    pub n: u32,
}

impl fmt::Display for Reg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let p = match self.c {
            Rc::Pred => "%p",
            Rc::B16 => "%rs",
            Rc::B32 => "%r",
            Rc::B64 => "%rd",
        };
        write!(f, "{p}{}", self.n)
    }
}

pub fn rc_of(t: Type) -> Option<Rc> {
    Some(match t {
        Type::I1 => Rc::Pred,
        Type::I8 | Type::I16 => Rc::B16,
        Type::I32 | Type::F32 => Rc::B32,
        Type::I64 | Type::F64 | Type::Ptr => Rc::B64,
        _ => return None,
    })
}

pub fn bits(t: Type) -> u32 {
    match t {
        Type::I1 => 1,
        Type::I8 => 8,
        Type::I16 => 16,
        Type::I32 | Type::F32 => 32,
        _ => 64,
    }
}

/// `s16` / `s32` / `s64` (an `i8` computes in 16 bits).
pub fn sty(t: Type) -> &'static str {
    match t {
        Type::I8 | Type::I16 => "s16",
        Type::I32 => "s32",
        _ => "s64",
    }
}

pub fn uty(t: Type) -> &'static str {
    match t {
        Type::I8 | Type::I16 => "u16",
        Type::I32 => "u32",
        _ => "u64",
    }
}

pub fn bty(t: Type) -> &'static str {
    match t {
        Type::I1 | Type::I8 | Type::I16 => "b16",
        Type::I32 | Type::F32 => "b32",
        _ => "b64",
    }
}

pub fn fty(t: Type) -> &'static str {
    if t == Type::F64 { "f64" } else { "f32" }
}

/// An `f64` immediate.
pub fn d(x: f64) -> String {
    format!("0d{:016X}", x.to_bits())
}

/// An `f32` immediate.
pub fn f(x: f32) -> String {
    format!("0f{:08X}", x.to_bits())
}

/// A PTX identifier for `name`, or `None` if it has characters PTX does not allow.
fn ptx_ident(name: &str) -> Option<String> {
    let ok = !name.is_empty()
        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$')
        && !name.as_bytes()[0].is_ascii_digit();
    ok.then(|| String::from(name))
}

fn sanitize(name: &str) -> String {
    let mut s: String = name.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '$' { c } else { '_' }).collect();
    if s.is_empty() || s.as_bytes()[0].is_ascii_digit() {
        s.insert(0, '_');
    }
    s
}

// ---- the module --------------------------------------------------------------------

pub struct Ctx<'a> {
    pub ir: &'a ir::Module,
    pub opts: &'a PtxOptions,
    pub sm: u16,
    pub reach: Reach,
    pub spaces: Spaces,
    /// PTX name per IR function index (reached functions only).
    pub fn_names: Vec<String>,
    /// PTX name per data symbol index, filled as symbols are used.
    pub data_names: BTreeMap<usize, String>,
    used_names: BTreeMap<String, ()>,
    pub ptx: (u8, u8),
    pub dyn_smem: bool,
    /// The 2/π table for reducing huge `sin`/`cos`/`tan` arguments is used.
    pub need_two_over_pi: bool,
}

impl Ctx<'_> {
    pub fn need(&mut self, f: Feature) {
        self.ptx = self.ptx.max(f.min_ptx());
    }

    fn unique(&mut self, base: String) -> String {
        let mut name = base.clone();
        let mut i = 1;
        while self.used_names.contains_key(&name) {
            name = format!("{base}_{i}");
            i += 1;
        }
        self.used_names.insert(name.clone(), ());
        name
    }

    /// The PTX name of data symbol `sym`, declaring it on first use.
    pub fn data_name(&mut self, sym: usize) -> String {
        if let Some(n) = self.data_names.get(&sym) {
            return n.clone();
        }
        let n = self.unique(sanitize(&self.ir.symbols[sym].0));
        self.data_names.insert(sym, n.clone());
        n
    }
}

/// Lowers the module; returns the text and the `.version` it declares.
pub fn lower(m: &ir::Module, sm: u16, opts: &PtxOptions) -> Result<(String, (u8, u8)), PtxError> {
    let reach = obsidian_gpu::reachable(m)?;
    let spaces = obsidian_gpu::infer_spaces(m, &reach, Conflict::Generic)?;
    let mut cx = Ctx {
        ir: m,
        opts,
        sm,
        reach,
        spaces,
        fn_names: vec![String::new(); m.functions.len()],
        data_names: BTreeMap::new(),
        used_names: BTreeMap::new(),
        ptx: sm_min_ptx(sm),
        dyn_smem: false,
        need_two_over_pi: false,
    };
    cx.used_names.insert(String::from(DYN_SMEM), ());
    cx.used_names.insert(String::from(crate::math::TWO_OVER_PI_SYM), ());
    let funcs = cx.reach.funcs.clone();
    // Kernels keep their names: the host looks them up by name.
    for &fi in &funcs {
        let func = &m.functions[fi];
        if func.attrs.kernel.is_some() {
            let n = ptx_ident(&func.name).ok_or_else(|| {
                PtxError::in_func(&func.name, "a kernel's name must be a PTX identifier ([A-Za-z_$][A-Za-z0-9_$]*)")
            })?;
            if cx.used_names.contains_key(&n) {
                return Err(PtxError::in_func(&func.name, "two kernels have the same name"));
            }
            cx.used_names.insert(n.clone(), ());
            cx.fn_names[fi] = n;
        }
    }
    for &fi in &funcs {
        if cx.fn_names[fi].is_empty() {
            cx.fn_names[fi] = cx.unique(sanitize(&m.functions[fi].name));
        }
    }

    let mut bodies = String::new();
    let mut protos = String::new();
    for &fi in &funcs {
        let mut fx = Fx::new(&mut cx, fi)?;
        fx.run()?;
        let (head, text) = fx.finish();
        if m.functions[fi].attrs.kernel.is_none() {
            protos.push_str(&head);
            protos.push_str(";\n\n");
        }
        bodies.push_str(&text);
        bodies.push('\n');
    }

    let mut out = String::new();
    let (maj, min) = cx.ptx;
    let _ = write!(
        out,
        "//\n// Generated by obsidian\n//\n\n.version {maj}.{min}\n.target sm_{sm}\n.address_size 64\n\n"
    );
    if cx.dyn_smem {
        let _ = writeln!(out, ".extern .shared .align 16 .b8 {DYN_SMEM}[];\n");
    }
    let data: Vec<(usize, String)> = cx.data_names.iter().map(|(&k, v)| (k, v.clone())).collect();
    for (sym, name) in &data {
        out.push_str(&data_decl(m, *sym, name)?);
    }
    if cx.need_two_over_pi {
        let words: Vec<String> = crate::math::TWO_OVER_PI.iter().map(|w| format!("{w:#010X}")).collect();
        let _ = writeln!(out, ".global .align 4 .u32 {}[8] = {{{}}};", crate::math::TWO_OVER_PI_SYM, words.join(", "));
    }
    if !data.is_empty() || cx.need_two_over_pi {
        out.push('\n');
    }
    out.push_str(&protos);
    out.push_str(&bodies);
    Ok((out, cx.ptx))
}

/// The dynamic shared memory every `ptr(group)` kernel parameter points to.
pub const DYN_SMEM: &str = "__obs_dyn_smem";

fn data_decl(m: &ir::Module, sym: usize, name: &str) -> Result<String, PtxError> {
    let sym_name = &m.symbols[sym].0;
    let (bytes, align, relocs, space) = match m.symbols[sym].1 {
        SymKind::Const(i) => {
            let c = &m.consts[i];
            (c.bytes.clone(), c.attrs.align, !c.relocs.is_empty(), MemSpace::Const)
        }
        SymKind::Global(i) => {
            let g = &m.globals[i];
            let bytes = if g.bytes.is_empty() && g.ty != Type::Ptr {
                let n = usize::from(g.ty.fixed_bits().unwrap_or(0).div_ceil(8));
                g.init_bits.to_le_bytes()[..n.min(8)].to_vec()
            } else {
                g.bytes.clone()
            };
            let space = match obsidian_gpu::sym_space(m, ir::Sym(sym as u32)) {
                SymSpace::Data(s) => s,
                _ => MemSpace::Device,
            };
            (bytes, g.attrs.align, !g.relocs.is_empty(), space)
        }
        _ => return Err(PtxError::new(format!("@{sym_name} is not data"))),
    };
    if relocs {
        return Err(PtxError::new(format!("@{sym_name} holds addresses; nvptx data cannot hold relocations yet")));
    }
    if space == MemSpace::Private {
        return Err(PtxError::new(format!("@{sym_name} is private-space data; nvptx has no per-thread globals")));
    }
    let align = align.max(1);
    let n = bytes.len().max(1);
    let mut s = String::new();
    if space == MemSpace::Group {
        let _ = writeln!(s, ".shared .align {align} .b8 {name}[{n}];");
    } else {
        // Constant data lives in global memory too, read through the non-coherent cache: a
        // kernel's `ptr(const)` parameter and a constant global then share one address form.
        let _ = write!(s, ".global .align {align} .b8 {name}[{n}]");
        if bytes.iter().any(|&b| b != 0) {
            s.push_str(" = {");
            for (i, b) in bytes.iter().enumerate() {
                if i > 0 {
                    s.push_str(", ");
                }
                let _ = write!(s, "{b}");
            }
            s.push('}');
        }
        s.push_str(";\n");
    }
    Ok(s)
}

// ---- one function -----------------------------------------------------------------------

pub struct Fx<'c, 'a> {
    pub cx: &'c mut Ctx<'a>,
    pub fi: usize,
    pub func: &'a ir::Function,
    pub name: String,
    pub kernel: bool,
    regs: [u32; 4],
    pub vals: Vec<Option<Reg>>,
    pub body: Vec<String>,
    locals: Vec<String>,
    labels: u32,
    block_labels: Vec<String>,
    reachable: Vec<bool>,
    /// Types that differ from the node's: a direct call's result has its callee's type.
    ty_over: BTreeMap<u32, Type>,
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
    fn new(cx: &'c mut Ctx<'a>, fi: usize) -> Result<Self, PtxError> {
        let func = &cx.ir.functions[fi];
        let name = cx.fn_names[fi].clone();
        Ok(Self {
            fi,
            func,
            name,
            kernel: func.attrs.kernel.is_some(),
            regs: [0; 4],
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

    pub fn reg(&mut self, c: Rc) -> Reg {
        let i = c as usize;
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

    fn run(&mut self) -> Result<(), PtxError> {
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

    /// The `.param` type of a device-function parameter or result.
    fn abi_ty(t: Type) -> &'static str {
        match t {
            Type::I64 | Type::F64 | Type::Ptr => "b64",
            _ => "b32",
        }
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
                let abi = Self::abi_ty(t);
                match t {
                    Type::I1 => {
                        let b = self.reg(Rc::B32);
                        self.op(format!("ld.param.b32 {b}, [{pname}]"));
                        let p = self.int_to_pred(&b.to_string(), Rc::B32);
                        self.def(v, p);
                    }
                    Type::I8 | Type::I16 => {
                        let b = self.reg(Rc::B32);
                        self.op(format!("ld.param.b32 {b}, [{pname}]"));
                        let r = self.defnew(v)?;
                        self.op(format!("cvt.u16.u32 {r}, {b}"));
                    }
                    _ => {
                        let r = self.defnew(v)?;
                        self.op(format!("ld.param.{abi} {r}, [{pname}]"));
                    }
                }
            }
        }
        Ok(())
    }

    /// The function's header (`.visible .entry k(...)` / `.func (...) f(...)`) and full text.
    fn finish(self) -> (String, String) {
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
                        Type::I32 => String::from(".u32"),
                        Type::I64 => String::from(".u64"),
                        Type::F32 => String::from(".f32"),
                        Type::F64 => String::from(".f64"),
                        _ => String::from(".u64"),
                    },
                    _ => {
                        let align = (bits(p.elem).max(8) / 8).max(1);
                        format!(".u64 .ptr .global .align {align}")
                    }
                };
                head.push_str(if first { "\n" } else { ",\n" });
                first = false;
                let _ = write!(head, "\t.param {decl} {}_param_{i}", self.name);
            }
            head.push_str(if first { ")" } else { "\n)" });
        } else {
            head.push_str(".func ");
            if let Some(&t) = self.func.return_types.first() {
                let _ = write!(head, "(.param .{} func_retval0) ", Self::abi_ty(t));
            }
            let _ = write!(head, "{}(", self.name);
            for (i, &t) in self.func.param_types.iter().enumerate() {
                head.push_str(if i == 0 { "\n" } else { ",\n" });
                let _ = write!(head, "\t.param .{} {}_param_{i}", Self::abi_ty(t), self.name);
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
            let n = self.regs[c as usize];
            if n > 0 {
                let _ = writeln!(text, "\t.reg {prefix}<{}>;", n + 1);
            }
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
    fn copies(&mut self, target: usize, args: &[ir::Value]) -> Result<(), PtxError> {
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
        };
        self.op(format!("mov.{t} {d}, {s}"));
    }

    fn block_label(&self, b: usize) -> Result<String, PtxError> {
        if b < self.reachable.len() && self.reachable[b] {
            Ok(self.block_labels[b].clone())
        } else {
            Err(self.err("a branch to an unreachable block"))
        }
    }

    // ---- instructions -----------------------------------------------------------------

    fn inst(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), PtxError> {
        use Opcode as O;
        let a0 = ir::Value(node.args[0]);
        let a1 = ir::Value(node.args[1]);
        let t = node.ty;
        match node.op {
            O::Tombstone | O::BlockParam | O::ResultProj | O::MemPrefetch => {}
            O::Const => {
                let bits = self.func.const_bits(v).unwrap_or(0);
                let r = self.defnew(v)?;
                match t {
                    Type::I1 => self.op(format!("mov.pred {r}, {}", if bits & 1 != 0 { -1 } else { 0 })),
                    Type::F32 => self.op(format!("mov.b32 {r}, 0f{:08X}", bits as u32)),
                    Type::F64 => self.op(format!("mov.b64 {r}, 0d{bits:016X}")),
                    _ => self.op(format!("mov.{} {r}, {}", bty(t), Self::imm(t, bits as i64))),
                }
            }
            O::PtrSym => self.ptr_sym(v, node)?,
            O::PtrAdd => {
                let base = self.val(a0)?;
                let off = if node.has_inline_imm1() {
                    i64::from(node.inline_imm1()).to_string()
                } else {
                    let o = self.val(a1)?;
                    self.widen64(o, self.ty_of(a1), true).to_string()
                };
                let r = self.defnew(v)?;
                self.op(format!("add.s64 {r}, {base}, {off}"));
            }
            O::PtrDiff => {
                let (a, b) = if self.space(a0) == self.space(a1) {
                    (self.val(a0)?, self.val(a1)?)
                } else {
                    (self.generic(a0)?, self.generic(a1)?)
                };
                let dfr = self.reg(Rc::B64);
                self.op(format!("sub.s64 {dfr}, {a}, {b}"));
                let r = self.defnew(v)?;
                self.narrow_from64(r, dfr, t);
            }
            O::PtrToInt => {
                let g = self.generic(a0)?;
                let r = self.defnew(v)?;
                self.narrow_from64(r, g, t);
            }
            O::PtrFromInt => {
                let x = self.val(a0)?;
                let w = self.widen64(x, self.ty_of(a0), false);
                let r = self.defnew(v)?;
                let s = self.space(v);
                let c = self.convert_ptr(w, MemSpace::Generic, s);
                self.mov(r, c);
            }
            O::StackSlot => {
                let n = self.locals.len();
                let name = format!("__local_{}_{n}", self.fi);
                let size = node.args[0].max(1);
                let align = node.args[1].max(1);
                self.locals.push(format!(".local .align {align} .b8 {name}[{size}];"));
                let raw = self.reg(Rc::B64);
                self.op(format!("mov.u64 {raw}, {name}"));
                let s = self.space(v);
                let c = self.convert_ptr(raw, MemSpace::Private, s);
                self.def(v, c);
            }
            O::StackAllocDyn => {
                self.cx.need(Feature::Alloca);
                let n = self.val(a0)?;
                let n64 = self.widen64(n, self.ty_of(a0), false);
                let align = (node.aux16 as u16).max(8);
                let raw = self.reg(Rc::B64);
                self.op(format!("alloca.u64 {raw}, {n64}, {align}"));
                let s = self.space(v);
                let c = self.convert_ptr(raw, MemSpace::Private, s);
                self.def(v, c);
            }
            O::Add | O::Sub | O::Mul | O::And | O::Or | O::Xor => self.int_binop(v, node)?,
            O::DivS | O::DivU | O::RemS | O::RemU => {
                let signed = matches!(node.op, O::DivS | O::RemS);
                if t == Type::I1 {
                    return Err(self.err("i1 division"));
                }
                let a = self.clean_val(a0, signed)?;
                let b = self.clean_rhs(node, signed)?;
                let r = self.defnew(v)?;
                let op = if matches!(node.op, O::DivS | O::DivU) { "div" } else { "rem" };
                let ty = if signed { sty(t) } else { uty(t) };
                self.op(format!("{op}.{ty} {r}, {a}, {b}"));
            }
            O::DivRemS | O::DivRemU => {
                let signed = node.op == O::DivRemS;
                let a = self.clean_val(a0, signed)?;
                let b = self.clean_rhs(node, signed)?;
                let ty = if signed { sty(t) } else { uty(t) };
                let q = self.defnew(v)?;
                let rm = self.reg_for(t)?;
                self.def(ir::Value(v.0 + 1), rm);
                self.op(format!("div.{ty} {q}, {a}, {b}"));
                self.op(format!("rem.{ty} {rm}, {a}, {b}"));
            }
            O::MulWideS | O::MulWideU => {
                let signed = node.op == O::MulWideS;
                let lo = self.defnew(v)?;
                let hi = self.reg_for(t)?;
                self.def(ir::Value(v.0 + 1), hi);
                if t == Type::I8 {
                    let a = self.clean_val(a0, signed)?;
                    let b = self.clean_rhs(node, signed)?;
                    self.op(format!("mul.lo.s16 {lo}, {a}, {b}"));
                    let sh = if signed { "shr.s16" } else { "shr.u16" };
                    self.op(format!("{sh} {hi}, {lo}, 8"));
                } else {
                    let a = self.val(a0)?;
                    let b = self.rhs(node)?;
                    let ty = if signed { sty(t) } else { uty(t) };
                    self.op(format!("mul.lo.{ty} {lo}, {a}, {b}"));
                    self.op(format!("mul.hi.{ty} {hi}, {a}, {b}"));
                }
            }
            O::AddOvfS | O::AddOvfU | O::SubOvfS | O::SubOvfU | O::MulOvfS | O::MulOvfU => self.overflow(v, node)?,
            O::AddCarry | O::SubBorrow => self.carry(v, node)?,
            O::Neg => {
                let a = self.val(a0)?;
                let r = self.defnew(v)?;
                match t {
                    Type::F32 | Type::F64 => self.op(format!("neg.{} {r}, {a}", fty(t))),
                    Type::I1 => self.mov(r, a),
                    _ => self.op(format!("neg.{} {r}, {a}", sty(t))),
                }
            }
            O::Abs => {
                let r = self.defnew(v)?;
                match t {
                    Type::F32 | Type::F64 => {
                        let a = self.val(a0)?;
                        self.op(format!("abs.{} {r}, {a}", fty(t)));
                    }
                    Type::I1 => {
                        let a = self.val(a0)?;
                        self.mov(r, a);
                    }
                    _ => {
                        let a = self.clean_val(a0, true)?;
                        self.op(format!("abs.{} {r}, {a}", sty(t)));
                    }
                }
            }
            O::Not => {
                let a = self.val(a0)?;
                let r = self.defnew(v)?;
                if t == Type::I1 {
                    self.op(format!("not.pred {r}, {a}"));
                } else {
                    self.op(format!("not.{} {r}, {a}", bty(t)));
                }
            }
            O::AndNot | O::OrNot | O::XorNot => {
                let a = self.val(a0)?;
                let b = self.rhs(node)?;
                let (bt, nt) = if t == Type::I1 { ("pred", Rc::Pred) } else { (bty(t), rc_of(t).unwrap()) };
                let nb = self.reg(nt);
                let r = self.defnew(v)?;
                match node.op {
                    O::XorNot => {
                        self.op(format!("xor.{bt} {nb}, {a}, {b}"));
                        self.op(format!("not.{bt} {r}, {nb}"));
                    }
                    op => {
                        self.op(format!("not.{bt} {nb}, {b}"));
                        let o = if op == O::AndNot { "and" } else { "or" };
                        self.op(format!("{o}.{bt} {r}, {a}, {nb}"));
                    }
                }
            }
            O::Shl | O::ShrU | O::ShrS | O::Rotl | O::Rotr => self.shift(v, node)?,
            O::Fshl | O::Fshr => self.funnel(v, node)?,
            O::Clz | O::Ctz | O::Popcnt | O::BitReverse | O::ByteSwap => self.bitcount(v, node)?,
            O::MinS | O::MinU | O::MaxS | O::MaxU => {
                let signed = matches!(node.op, O::MinS | O::MaxS);
                let a = self.clean_val(a0, signed)?;
                let b = self.clean_rhs(node, signed)?;
                let r = self.defnew(v)?;
                let op = if matches!(node.op, O::MinS | O::MinU) { "min" } else { "max" };
                let ty = if signed { sty(t) } else { uty(t) };
                self.op(format!("{op}.{ty} {r}, {a}, {b}"));
            }
            O::AddSatS | O::AddSatU | O::SubSatS | O::SubSatU => self.saturating(v, node)?,
            O::ICmp => self.icmp(v, node)?,
            O::FCmp => {
                let a = self.val(a0)?;
                let b = self.val(a1)?;
                let cc = match FloatCC::from_raw(node.subop).ok_or_else(|| self.err("bad FloatCC"))? {
                    FloatCC::Eq => "eq",
                    FloatCC::Ne => "neu",
                    FloatCC::Lt => "lt",
                    FloatCC::Le => "le",
                    FloatCC::Gt => "gt",
                    FloatCC::Ge => "ge",
                    FloatCC::Ord => "num",
                    FloatCC::Uno => "nan",
                };
                let ft = fty(self.ty_of(a0));
                let r = self.defnew(v)?;
                self.op(format!("setp.{cc}.{ft} {r}, {a}, {b}"));
            }
            O::Select => {
                let c = self.val(ir::Value(node.aux16 as u16 as u32))?;
                let x = self.val(a0)?;
                let y = self.val(a1)?;
                let r = self.defnew(v)?;
                if t == Type::I1 {
                    let (p1, nc, p2) = (self.reg(Rc::Pred), self.reg(Rc::Pred), self.reg(Rc::Pred));
                    self.op(format!("and.pred {p1}, {c}, {x}"));
                    self.op(format!("not.pred {nc}, {c}"));
                    self.op(format!("and.pred {p2}, {nc}, {y}"));
                    self.op(format!("or.pred {r}, {p1}, {p2}"));
                } else {
                    self.op(format!("selp.{} {r}, {x}, {y}, {c}", bty(t)));
                }
            }
            O::ExtU | O::ExtS | O::Trunc => self.int_cast(v, node)?,
            O::Bitcast => {
                let src = self.ty_of(a0);
                let r = self.defnew(v)?;
                if src == Type::Ptr {
                    let g = self.generic(a0)?;
                    self.mov(r, g);
                } else if t == Type::Ptr {
                    let x = self.val(a0)?;
                    let s = self.space(v);
                    let c = self.convert_ptr(x, MemSpace::Generic, s);
                    self.mov(r, c);
                } else {
                    let x = self.val(a0)?;
                    self.op(format!("mov.{} {r}, {x}", bty(t)));
                }
            }
            O::FloatFromIntS | O::FloatFromIntU => {
                let signed = node.op == O::FloatFromIntS;
                let st = self.ty_of(a0);
                let (x, it) = if st == Type::I1 {
                    let p = self.val(a0)?;
                    (self.pred_to_int(p, Rc::B32, signed).to_string(), if signed { "s32" } else { "u32" })
                } else {
                    let x = self.clean_val(a0, signed)?;
                    (x, if signed { sty(st) } else { uty(st) })
                };
                let r = self.defnew(v)?;
                self.op(format!("cvt.rn.{}.{it} {r}, {x}", fty(t)));
            }
            O::FromFloatSatS | O::FromFloatSatU | O::FromFloatTruncS | O::FromFloatTruncU => {
                let signed = matches!(node.op, O::FromFloatSatS | O::FromFloatTruncS);
                let x = self.val(a0)?;
                let ft = fty(self.ty_of(a0));
                let r = self.defnew(v)?;
                match t {
                    Type::I32 | Type::I64 => {
                        let it = if signed { sty(t) } else { uty(t) };
                        // cvt.rzi saturates, and maps NaN to 0.
                        self.op(format!("cvt.rzi.{it}.{ft} {r}, {x}"));
                    }
                    Type::I8 | Type::I16 => {
                        let w = self.reg(Rc::B32);
                        let it = if signed { "s32" } else { "u32" };
                        self.op(format!("cvt.rzi.{it}.{ft} {w}, {x}"));
                        let (lo, hi) = match (t, signed) {
                            (Type::I8, true) => (-128, 127),
                            (Type::I8, false) => (0, 255),
                            (_, true) => (-32768, 32767),
                            _ => (0, 65535),
                        };
                        let c = self.reg(Rc::B32);
                        self.op(format!("max.{it} {c}, {w}, {lo}"));
                        self.op(format!("min.{it} {c}, {c}, {hi}"));
                        self.op(format!("cvt.u16.u32 {r}, {c}"));
                    }
                    _ => return Err(self.err("float to i1 conversion")),
                }
            }
            O::FloatPromote => {
                let x = self.val(a0)?;
                let r = self.defnew(v)?;
                self.op(format!("cvt.f64.f32 {r}, {x}"));
            }
            O::FloatDemote => {
                let x = self.val(a0)?;
                let r = self.defnew(v)?;
                self.op(format!("cvt.rn.f32.f64 {r}, {x}"));
            }
            O::FAdd | O::FSub | O::FMul | O::FDiv => {
                let a = self.val(a0)?;
                let b = self.val(a1)?;
                let r = self.defnew(v)?;
                let ft = fty(t);
                let fast = self.cx.opts.fast_math;
                let s = match (node.op, fast, t) {
                    (O::FDiv, true, Type::F32) => format!("div.full.f32 {r}, {a}, {b}"),
                    (O::FDiv, _, _) => format!("div.rn.{ft} {r}, {a}, {b}"),
                    (op, true, _) => {
                        let n = match op {
                            O::FAdd => "add",
                            O::FSub => "sub",
                            _ => "mul",
                        };
                        format!("{n}.{ft} {r}, {a}, {b}")
                    }
                    (op, false, _) => {
                        let n = match op {
                            O::FAdd => "add",
                            O::FSub => "sub",
                            _ => "mul",
                        };
                        format!("{n}.rn.{ft} {r}, {a}, {b}")
                    }
                };
                self.op(s);
            }
            O::FSqrt => {
                let a = self.val(a0)?;
                let r = self.defnew(v)?;
                if self.cx.opts.fast_math && t == Type::F32 {
                    self.op(format!("sqrt.approx.f32 {r}, {a}"));
                } else {
                    self.op(format!("sqrt.rn.{} {r}, {a}", fty(t)));
                }
            }
            O::FFma => {
                let a = self.val(a0)?;
                let b = self.val(a1)?;
                let c = self.val(ir::Value(node.aux16 as u16 as u32))?;
                let r = self.defnew(v)?;
                self.op(format!("fma.rn.{} {r}, {a}, {b}, {c}", fty(t)));
            }
            O::FCopysign => {
                // PTX: `copysign d, a, b` is b's magnitude with a's sign.
                let mag = self.val(a0)?;
                let sign = self.val(a1)?;
                let r = self.defnew(v)?;
                self.op(format!("copysign.{} {r}, {sign}, {mag}", fty(t)));
            }
            O::FFloor | O::FCeil | O::FTrunc | O::FNearest => {
                let a = self.val(a0)?;
                let r = self.defnew(v)?;
                let m = match node.op {
                    O::FFloor => "rmi",
                    O::FCeil => "rpi",
                    O::FTrunc => "rzi",
                    _ => "rni",
                };
                let ft = fty(t);
                self.op(format!("cvt.{m}.{ft}.{ft} {r}, {a}"));
            }
            O::FMin | O::FMax => {
                let a = self.val(a0)?;
                let b = self.val(a1)?;
                let r = self.defnew(v)?;
                let op = if node.op == O::FMin { "min" } else { "max" };
                self.op(format!("{op}.{} {r}, {a}, {b}", fty(t)));
            }
            O::FMath => self.fmath(v, node)?,
            O::Load | O::LoadExt => self.load(v, node)?,
            O::Store => self.store(node)?,
            O::MemCopy | O::MemFill => self.bulk(node)?,
            O::AtomicLoad | O::AtomicStore | O::AtomicRmw | O::AtomicCas => self.atomic(v, node)?,
            O::MemFence => match node.subop {
                0 => {}
                4 => self.op("fence.sc.gpu"),
                _ => self.op("fence.acq_rel.gpu"),
            },
            O::Call | O::TailCall => self.call(v, node, false)?,
            O::CallIndirect | O::TailCallIndirect => self.call(v, node, true)?,
            O::Br => {
                let target = node.args[0] as usize;
                let args = self.func.value_lists[node.args[1] as usize].clone();
                self.copies(target, &args)?;
                let l = self.block_label(target)?;
                self.op(format!("bra {l}"));
            }
            O::BrIf => {
                let c = self.val(a0)?;
                let tg = self.func.br_if_targets[node.args[1] as usize].clone();
                let (tl, el) = (self.block_label(tg.then_bb.index())?, self.block_label(tg.else_bb.index())?);
                if tg.then_args.is_empty() && tg.else_args.is_empty() {
                    self.op(format!("@{c} bra {tl}"));
                    self.op(format!("bra {el}"));
                } else {
                    let skip = self.new_label();
                    self.op(format!("@!{c} bra {skip}"));
                    self.copies(tg.then_bb.index(), &tg.then_args)?;
                    self.op(format!("bra {tl}"));
                    self.label(&skip);
                    self.copies(tg.else_bb.index(), &tg.else_args)?;
                    self.op(format!("bra {el}"));
                }
            }
            O::BrTable => {
                let tb = self.func.br_tables[node.args[1] as usize].clone();
                let xt = self.ty_of(a0);
                let x = self.clean_val(a0, false)?;
                for &(val, bb) in &tb.cases {
                    let l = self.block_label(bb.index())?;
                    let p = self.reg(Rc::Pred);
                    let mask = if bits(xt) >= 64 { u64::MAX } else { (1u64 << bits(xt)) - 1 };
                    self.op(format!("setp.eq.{} {p}, {x}, {}", uty(xt), val & mask));
                    self.op(format!("@{p} bra {l}"));
                }
                let l = self.block_label(tb.default_bb.index())?;
                self.op(format!("bra {l}"));
            }
            O::Ret => {
                let vals = self.func.value_lists[node.args[0] as usize].clone();
                match vals.as_slice() {
                    [] => {}
                    [r] => {
                        let rt = self.ty_of(*r);
                        let x = self.val(*r)?;
                        let s = match rt {
                            Type::I1 => self.pred_to_int(x, Rc::B32, false).to_string(),
                            Type::I8 | Type::I16 => {
                                let w = self.reg(Rc::B32);
                                self.op(format!("cvt.u32.u16 {w}, {x}"));
                                w.to_string()
                            }
                            _ => x.to_string(),
                        };
                        self.op(format!("st.param.{} [func_retval0], {s}", Self::abi_ty(rt)));
                    }
                    _ => return Err(self.err("nvptx functions return at most one value")),
                }
                self.op("ret");
            }
            O::Trap => {
                self.op("trap");
                self.op("exit");
            }
            O::Gpu => self.gpu(v, node)?,
            other => return Err(self.err(format!("`{}` is not supported on nvptx yet", other.op_name()))),
        }
        Ok(())
    }

    /// An integer register widened to `.b64` (sign- or zero-extended).
    pub fn widen64(&mut self, r: Reg, t: Type, signed: bool) -> Reg {
        match t {
            Type::I64 | Type::Ptr => r,
            Type::I1 => self.pred_to_int(r, Rc::B64, false),
            Type::I32 => {
                let o = self.reg(Rc::B64);
                self.op(format!("cvt.{0}64.{0}32 {o}, {r}", if signed { "s" } else { "u" }));
                o
            }
            _ => {
                let c = self.clean(r.to_string(), t, signed);
                let o = self.reg(Rc::B64);
                self.op(format!("cvt.{0}64.{0}16 {o}, {c}", if signed { "s" } else { "u" }));
                o
            }
        }
    }

    /// Writes the low bits of `.b64` register `x` into `r` (of type `t`).
    fn narrow_from64(&mut self, r: Reg, x: Reg, t: Type) {
        match t {
            Type::I64 | Type::Ptr => self.mov(r, x),
            Type::I32 => self.op(format!("cvt.u32.u64 {r}, {x}")),
            Type::I8 | Type::I16 => self.op(format!("cvt.u16.u64 {r}, {x}")),
            _ => {
                let o = self.reg(Rc::B64);
                self.op(format!("and.b64 {o}, {x}, 1"));
                self.op(format!("setp.ne.b64 {r}, {o}, 0"));
            }
        }
    }

    fn ptr_sym(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), PtxError> {
        let sym = node.args[0] as usize;
        let off = node.args[1] as i32;
        let raw = self.reg(Rc::B64);
        let from = match obsidian_gpu::sym_space(self.cx.ir, ir::Sym(sym as u32)) {
            SymSpace::Data(s) => {
                let name = self.cx.data_name(sym);
                self.op(format!("mov.u64 {raw}, {name}"));
                s
            }
            SymSpace::Function => {
                let SymKind::Function(fi) = self.cx.ir.symbols[sym].1 else {
                    return Err(self.err("address of an extern function"));
                };
                let name = self.cx.fn_names[fi].clone();
                self.op(format!("mov.u64 {raw}, {name}"));
                MemSpace::Generic
            }
            SymSpace::Tls => return Err(self.err("thread-local data on a GPU")),
        };
        let p = if off != 0 {
            let o = self.reg(Rc::B64);
            self.op(format!("add.s64 {o}, {raw}, {off}"));
            o
        } else {
            raw
        };
        let to = self.space(v);
        let c = self.convert_ptr(p, from, to);
        self.def(v, c);
        Ok(())
    }

    fn int_binop(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), PtxError> {
        use Opcode as O;
        let t = node.ty;
        let a = self.val(ir::Value(node.args[0]))?;
        let b = self.rhs(node)?;
        let r = self.defnew(v)?;
        if t == Type::I1 {
            let b = if node.has_inline_imm1() {
                let p = self.reg(Rc::Pred);
                self.op(format!("mov.pred {p}, {}", -(node.inline_imm1() & 1)));
                p.to_string()
            } else {
                b
            };
            let op = match node.op {
                O::And | O::Mul => "and",
                O::Or => "or",
                _ => "xor", // add and sub are xor mod 2
            };
            self.op(format!("{op}.pred {r}, {a}, {b}"));
            return Ok(());
        }
        let s = match node.op {
            O::Add => format!("add.{} {r}, {a}, {b}", sty(t)),
            O::Sub => format!("sub.{} {r}, {a}, {b}", sty(t)),
            O::Mul => format!("mul.lo.{} {r}, {a}, {b}", sty(t)),
            O::And => format!("and.{} {r}, {a}, {b}", bty(t)),
            O::Or => format!("or.{} {r}, {a}, {b}", bty(t)),
            _ => format!("xor.{} {r}, {a}, {b}", bty(t)),
        };
        self.op(s);
        Ok(())
    }

    fn icmp(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), PtxError> {
        let a0 = ir::Value(node.args[0]);
        let t = self.ty_of(a0);
        let cc = IntCC::from_raw(node.subop).ok_or_else(|| self.err("bad IntCC"))?;
        let signed = matches!(cc, IntCC::Slt | IntCC::Sle | IntCC::Sgt | IntCC::Sge);
        let (op, ty) = match cc {
            IntCC::Eq => ("eq", "b"),
            IntCC::Ne => ("ne", "b"),
            IntCC::Slt => ("lt", "s"),
            IntCC::Sle => ("le", "s"),
            IntCC::Sgt => ("gt", "s"),
            IntCC::Sge => ("ge", "s"),
            IntCC::Ult => ("lt", "u"),
            IntCC::Ule => ("le", "u"),
            IntCC::Ugt => ("gt", "u"),
            IntCC::Uge => ("ge", "u"),
        };
        let rhs_imm = node.has_inline_imm1().then(|| i64::from(node.inline_imm1()));
        let r = self.defnew(v)?;
        match t {
            Type::I1 => {
                let a = self.val(a0)?;
                let ai = self.pred_to_int(a, Rc::B32, signed);
                let bi = match rhs_imm {
                    Some(i) => (if signed { -(i & 1) } else { i & 1 }).to_string(),
                    None => {
                        let b = self.val(ir::Value(node.args[1]))?;
                        self.pred_to_int(b, Rc::B32, signed).to_string()
                    }
                };
                self.op(format!("setp.{op}.{}32 {r}, {ai}, {bi}", if ty == "b" { "b" } else { ty }));
            }
            Type::Ptr => {
                let a1 = ir::Value(node.args[1]);
                let (a, b) = match rhs_imm {
                    Some(i) => (self.generic(a0)?.to_string(), i.to_string()),
                    None if self.space(a0) == self.space(a1) => (self.val(a0)?.to_string(), self.val(a1)?.to_string()),
                    None => (self.generic(a0)?.to_string(), self.generic(a1)?.to_string()),
                };
                self.op(format!("setp.{op}.{}64 {r}, {a}, {b}", if ty == "b" { "b" } else { ty }));
            }
            _ => {
                let a = self.clean_val(a0, signed)?;
                let b = match rhs_imm {
                    Some(i) => {
                        let s = Self::imm(t, i);
                        self.clean(s, t, signed)
                    }
                    None => self.clean_val(ir::Value(node.args[1]), signed)?,
                };
                let w = if t == Type::I8 { 16 } else { bits(t) };
                self.op(format!("setp.{op}.{ty}{w} {r}, {a}, {b}"));
            }
        }
        Ok(())
    }

    fn int_cast(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), PtxError> {
        use Opcode as O;
        let a0 = ir::Value(node.args[0]);
        let src = self.ty_of(a0);
        let t = node.ty;
        let x = self.val(a0)?;
        let r = self.defnew(v)?;
        if node.op == O::Trunc {
            if t.is_float() {
                // `f32.trunc` spelled as Trunc on a float type: round toward zero.
                let ft = fty(t);
                self.op(format!("cvt.rzi.{ft}.{ft} {r}, {x}"));
                return Ok(());
            }
            match t {
                Type::I1 => {
                    let one = self.reg(rc_of(src).unwrap());
                    self.op(format!("and.{} {one}, {x}, 1", bty(src)));
                    self.op(format!("setp.ne.{} {r}, {one}, 0", bty(src)));
                }
                _ if rc_of(t) == rc_of(src) => self.mov(r, x),
                Type::I8 | Type::I16 => self.op(format!("cvt.u16.{} {r}, {x}", uty(src))),
                _ => self.op(format!("cvt.u32.u64 {r}, {x}")),
            }
            return Ok(());
        }
        let signed = node.op == O::ExtS;
        if src == Type::I1 {
            let one = if signed { "-1" } else { "1" };
            self.op(format!("selp.{} {r}, {one}, 0, {x}", bty(t)));
            return Ok(());
        }
        let c = self.clean(x.to_string(), src, signed);
        let k = if signed { "s" } else { "u" };
        let sw = if src == Type::I8 { 16 } else { bits(src) };
        if rc_of(t) == rc_of(src) {
            self.op(format!("mov.{} {r}, {c}", bty(t)));
        } else {
            self.op(format!("cvt.{k}{}.{k}{sw} {r}, {c}", bits(t)));
        }
        Ok(())
    }

    fn shift(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), PtxError> {
        use Opcode as O;
        let t = node.ty;
        if t == Type::I1 {
            // Every shift amount is 0 modulo 1.
            let a = self.val(ir::Value(node.args[0]))?;
            let r = self.defnew(v)?;
            self.mov(r, a);
            return Ok(());
        }
        let w = i64::from(bits(t));
        // The amount, taken modulo the width, as a .u32 operand.
        let amt = if node.has_inline_imm1() {
            (i64::from(node.inline_imm1()) & (w - 1)).to_string()
        } else {
            let av = ir::Value(node.args[1]);
            match self.func.const_bits(av) {
                Some(c) => ((c as i64) & (w - 1)).to_string(),
                None => {
                    let a = self.val(av)?.to_string();
                    let a32 = self.to_u32(&a, self.ty_of(av));
                    let m = self.reg(Rc::B32);
                    self.op(format!("and.b32 {m}, {a32}, {}", w - 1));
                    m.to_string()
                }
            }
        };
        let a = self.val(ir::Value(node.args[0]))?;
        let bt = bty(t);
        match node.op {
            O::Shl => {
                let r = self.defnew(v)?;
                self.op(format!("shl.{bt} {r}, {a}, {amt}"));
            }
            O::ShrU => {
                let c = self.clean(a.to_string(), t, false);
                let r = self.defnew(v)?;
                self.op(format!("shr.{} {r}, {c}, {amt}", uty(t)));
            }
            O::ShrS => {
                let c = self.clean(a.to_string(), t, true);
                let r = self.defnew(v)?;
                self.op(format!("shr.{} {r}, {c}, {amt}", sty(t)));
            }
            _ => {
                let left = node.op == O::Rotl;
                let r = self.defnew(v)?;
                if t == Type::I32 {
                    let dir = if left { "l" } else { "r" };
                    self.op(format!("shf.{dir}.wrap.b32 {r}, {a}, {a}, {amt}"));
                } else {
                    // (a << n) | (a >> (w - n)), with both amounts modulo w.
                    let c = self.clean(a.to_string(), t, false);
                    let inv = match amt.parse::<i64>() {
                        Ok(n) => ((w - n) & (w - 1)).to_string(),
                        Err(_) => {
                            let inv = self.reg(Rc::B32);
                            self.op(format!("sub.s32 {inv}, {w}, {amt}"));
                            self.op(format!("and.b32 {inv}, {inv}, {}", w - 1));
                            inv.to_string()
                        }
                    };
                    let (l, rr) = if left { (amt.clone(), inv) } else { (inv, amt.clone()) };
                    let hi = self.reg(rc_of(t).unwrap());
                    let lo = self.reg(rc_of(t).unwrap());
                    self.op(format!("shl.{bt} {hi}, {c}, {l}"));
                    self.op(format!("shr.{} {lo}, {c}, {rr}", uty(t)));
                    self.op(format!("or.{bt} {r}, {hi}, {lo}"));
                }
            }
        }
        Ok(())
    }

    fn funnel(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), PtxError> {
        let t = node.ty;
        let hi = self.val(ir::Value(node.args[0]))?;
        let lo = self.val(ir::Value(node.args[1]))?;
        let av = ir::Value(node.aux16 as u16 as u32);
        let w = i64::from(bits(t));
        let a = self.val(av)?.to_string();
        let a32 = self.to_u32(&a, self.ty_of(av));
        let n = self.reg(Rc::B32);
        self.op(format!("and.b32 {n}, {a32}, {}", w - 1));
        let left = node.op == Opcode::Fshl;
        let r = self.defnew(v)?;
        if t == Type::I32 {
            // shf.{l,r} d, lo, hi, n: the high (l) or low (r) word of {hi:lo} shifted by n.
            let dir = if left { "l" } else { "r" };
            self.op(format!("shf.{dir}.wrap.b32 {r}, {lo}, {hi}, {n}"));
            return Ok(());
        }
        if t == Type::I1 {
            self.mov(r, if left { hi } else { lo });
            return Ok(());
        }
        // fshl = n == 0 ? hi : (hi << n) | (lo >> (w - n)); fshr = n == 0 ? lo : (lo >> n) | (hi << (w - n)).
        let bt = bty(t);
        let c_lo = self.clean(lo.to_string(), t, false);
        let c_hi = self.clean(hi.to_string(), t, false);
        let inv = self.reg(Rc::B32);
        self.op(format!("sub.s32 {inv}, {w}, {n}"));
        let x = self.reg(rc_of(t).unwrap());
        let y = self.reg(rc_of(t).unwrap());
        let o = self.reg(rc_of(t).unwrap());
        if left {
            self.op(format!("shl.{bt} {x}, {c_hi}, {n}"));
            self.op(format!("shr.{} {y}, {c_lo}, {inv}", uty(t)));
        } else {
            self.op(format!("shr.{} {x}, {c_lo}, {n}", uty(t)));
            self.op(format!("shl.{bt} {y}, {c_hi}, {inv}"));
        }
        self.op(format!("or.{bt} {o}, {x}, {y}"));
        let z = self.reg(Rc::Pred);
        self.op(format!("setp.eq.u32 {z}, {n}, 0"));
        let keep = if left { c_hi } else { c_lo };
        self.op(format!("selp.{bt} {r}, {keep}, {o}, {z}"));
        Ok(())
    }

    fn bitcount(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), PtxError> {
        use Opcode as O;
        let t = node.ty;
        let a0 = ir::Value(node.args[0]);
        let r = self.defnew(v)?;
        if t == Type::I1 {
            let a = self.val(a0)?;
            match node.op {
                O::Clz | O::Ctz => self.op(format!("not.pred {r}, {a}")),
                _ => self.mov(r, a),
            }
            return Ok(());
        }
        let w = bits(t);
        // Work in 32 or 64 bits.
        let (x, ww) = if w < 32 {
            let c = self.clean_val(a0, false)?;
            let x = self.reg(Rc::B32);
            self.op(format!("cvt.u32.u16 {x}, {c}"));
            (x, 32)
        } else {
            (self.val(a0)?, w)
        };
        let bt = if ww == 64 { "b64" } else { "b32" };
        let wide = if ww == 64 { Rc::B64 } else { Rc::B32 };
        let count = |fx: &mut Self, c: Reg| -> Reg {
            // `clz`/`popc` give a .u32 count; return it in the result's width.
            match t {
                Type::I64 => {
                    let o = fx.reg(Rc::B64);
                    fx.op(format!("cvt.u64.u32 {o}, {c}"));
                    o
                }
                Type::I8 | Type::I16 => {
                    let o = fx.reg(Rc::B16);
                    fx.op(format!("cvt.u16.u32 {o}, {c}"));
                    o
                }
                _ => c,
            }
        };
        match node.op {
            O::Clz => {
                let c = self.reg(Rc::B32);
                self.op(format!("clz.{bt} {c}, {x}"));
                if w < 32 {
                    self.op(format!("sub.s32 {c}, {c}, {}", 32 - w));
                }
                let o = count(self, c);
                self.mov(r, o);
            }
            O::Ctz => {
                // ctz(x) = clz(brev(x)); a narrow x gets bit w set so ctz(0) = w.
                let y = if w < 32 {
                    let y = self.reg(Rc::B32);
                    self.op(format!("or.b32 {y}, {x}, {}", 1u32 << w));
                    y
                } else {
                    x
                };
                let b = self.reg(wide);
                self.op(format!("brev.{bt} {b}, {y}"));
                let c = self.reg(Rc::B32);
                self.op(format!("clz.{bt} {c}, {b}"));
                let o = count(self, c);
                self.mov(r, o);
            }
            O::Popcnt => {
                let c = self.reg(Rc::B32);
                self.op(format!("popc.{bt} {c}, {x}"));
                let o = count(self, c);
                self.mov(r, o);
            }
            O::BitReverse => {
                let b = self.reg(wide);
                self.op(format!("brev.{bt} {b}, {x}"));
                if w < 32 {
                    let s = self.reg(Rc::B32);
                    self.op(format!("shr.u32 {s}, {b}, {}", 32 - w));
                    self.op(format!("cvt.u16.u32 {r}, {s}"));
                } else {
                    self.mov(r, b);
                }
            }
            _ => match w {
                8 => self.mov(r, self.val(a0)?),
                16 => {
                    let s = self.reg(Rc::B32);
                    // bytes [1, 0] of x
                    self.op(format!("prmt.b32 {s}, {x}, 0, 0x01U"));
                    self.op(format!("cvt.u16.u32 {r}, {s}"));
                }
                32 => self.op(format!("prmt.b32 {r}, {x}, 0, 0x123U")),
                _ => {
                    let (lo, hi) = (self.reg(Rc::B32), self.reg(Rc::B32));
                    self.op(format!("mov.b64 {{{lo}, {hi}}}, {x}"));
                    let (nlo, nhi) = (self.reg(Rc::B32), self.reg(Rc::B32));
                    self.op(format!("prmt.b32 {nlo}, {hi}, 0, 0x123U"));
                    self.op(format!("prmt.b32 {nhi}, {lo}, 0, 0x123U"));
                    self.op(format!("mov.b64 {r}, {{{nlo}, {nhi}}}"));
                }
            },
        }
        Ok(())
    }

    fn saturating(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), PtxError> {
        use Opcode as O;
        let t = node.ty;
        let add = matches!(node.op, O::AddSatS | O::AddSatU);
        let signed = matches!(node.op, O::AddSatS | O::SubSatS);
        if t == Type::I32 && add && signed {
            let a = self.val(ir::Value(node.args[0]))?;
            let b = self.rhs(node)?;
            let r = self.defnew(v)?;
            self.op(format!("add.sat.s32 {r}, {a}, {b}"));
            return Ok(());
        }
        if t == Type::I1 {
            return Err(self.err("saturating i1 arithmetic"));
        }
        let a = self.clean_val(ir::Value(node.args[0]), signed)?;
        let b = self.clean_rhs(node, signed)?;
        let r = self.defnew(v)?;
        let w = bits(t);
        let c = rc_of(t).unwrap();
        let bt = bty(t);
        if w == 8 {
            // Exact in 16 bits, then clamp.
            let s = self.reg(Rc::B16);
            self.op(format!("{}.s16 {s}, {a}, {b}", if add { "add" } else { "sub" }));
            let (lo, hi) = if signed { (-128, 127) } else { (0, 255) };
            self.op(format!("max.s16 {s}, {s}, {lo}"));
            self.op(format!("min.s16 {r}, {s}, {hi}"));
            return Ok(());
        }
        let s = self.reg(c);
        self.op(format!("{}.{} {s}, {a}, {b}", if add { "add" } else { "sub" }, sty(t)));
        if !signed {
            // Unsigned: overflow if the sum wrapped below a, or the difference above a.
            let p = self.reg(Rc::Pred);
            let cmp = if add { "lt" } else { "gt" };
            self.op(format!("setp.{cmp}.{} {p}, {s}, {a}", uty(t)));
            let lim = if add { "-1" } else { "0" };
            self.op(format!("selp.{bt} {r}, {lim}, {s}, {p}"));
            return Ok(());
        }
        // Signed: overflow if ((a ^ s) & (b ^ s)) < 0 for add, ((a ^ b) & (a ^ s)) < 0 for sub;
        // then the result is MAX when a >= 0, MIN when a < 0.
        let (x, y, z) = (self.reg(c), self.reg(c), self.reg(c));
        if add {
            self.op(format!("xor.{bt} {x}, {a}, {s}"));
            self.op(format!("xor.{bt} {y}, {b}, {s}"));
        } else {
            self.op(format!("xor.{bt} {x}, {a}, {b}"));
            self.op(format!("xor.{bt} {y}, {a}, {s}"));
        }
        self.op(format!("and.{bt} {z}, {x}, {y}"));
        let ov = self.reg(Rc::Pred);
        self.op(format!("setp.lt.{} {ov}, {z}, 0", sty(t)));
        let neg = self.reg(Rc::Pred);
        self.op(format!("setp.lt.{} {neg}, {a}, 0", sty(t)));
        let (min, max) = match w {
            16 => ("-32768", "32767"),
            32 => ("-2147483648", "2147483647"),
            _ => ("-9223372036854775808", "9223372036854775807"),
        };
        let lim = self.reg(c);
        self.op(format!("selp.{bt} {lim}, {min}, {max}, {neg}"));
        self.op(format!("selp.{bt} {r}, {lim}, {s}, {ov}"));
        Ok(())
    }

    fn overflow(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), PtxError> {
        use Opcode as O;
        let t = node.ty;
        if t == Type::I1 {
            return Err(self.err("overflow-checked i1 arithmetic"));
        }
        let signed = matches!(node.op, O::AddOvfS | O::SubOvfS | O::MulOvfS);
        let a = self.clean_val(ir::Value(node.args[0]), signed)?;
        let b = self.clean_rhs(node, signed)?;
        let r = self.defnew(v)?;
        let ov = self.reg(Rc::Pred);
        self.def(ir::Value(v.0 + 1), ov);
        let c = rc_of(t).unwrap();
        let bt = bty(t);
        let w = bits(t);
        match node.op {
            O::AddOvfU | O::SubOvfU if w == 8 => {
                let s = self.reg(Rc::B16);
                self.op(format!("{}.s16 {s}, {a}, {b}", if node.op == O::AddOvfU { "add" } else { "sub" }));
                self.mov(r, s);
                let hi = self.reg(Rc::B16);
                self.op(format!("and.b16 {hi}, {s}, 0xFF00"));
                self.op(format!("setp.ne.b16 {ov}, {hi}, 0"));
            }
            O::AddOvfU => {
                self.op(format!("add.{} {r}, {a}, {b}", uty(t)));
                self.op(format!("setp.lt.{} {ov}, {r}, {a}", uty(t)));
            }
            O::SubOvfU => {
                self.op(format!("sub.{} {r}, {a}, {b}", uty(t)));
                self.op(format!("setp.lt.{} {ov}, {a}, {b}", uty(t)));
            }
            O::AddOvfS | O::SubOvfS => {
                let add = node.op == O::AddOvfS;
                self.op(format!("{}.{} {r}, {a}, {b}", if add { "add" } else { "sub" }, sty(t)));
                let s = self.clean(r.to_string(), t, true);
                let (x, y, z) = (self.reg(c), self.reg(c), self.reg(c));
                if add {
                    self.op(format!("xor.{bt} {x}, {a}, {s}"));
                    self.op(format!("xor.{bt} {y}, {b}, {s}"));
                } else {
                    self.op(format!("xor.{bt} {x}, {a}, {b}"));
                    self.op(format!("xor.{bt} {y}, {a}, {s}"));
                }
                self.op(format!("and.{bt} {z}, {x}, {y}"));
                let zc = self.clean(z.to_string(), t, true);
                self.op(format!("setp.lt.{} {ov}, {zc}, 0", sty(t)));
            }
            _ if w == 8 => {
                let p = self.reg(Rc::B16);
                self.op(format!("mul.lo.s16 {p}, {a}, {b}"));
                self.mov(r, p);
                let back = self.clean(p.to_string(), Type::I8, signed);
                self.op(format!("setp.ne.b16 {ov}, {back}, {p}"));
            }
            O::MulOvfU => {
                let hi = self.reg(c);
                self.op(format!("mul.lo.{} {r}, {a}, {b}", uty(t)));
                self.op(format!("mul.hi.{} {hi}, {a}, {b}", uty(t)));
                self.op(format!("setp.ne.{bt} {ov}, {hi}, 0"));
            }
            _ => {
                let (hi, sign) = (self.reg(c), self.reg(c));
                self.op(format!("mul.lo.{} {r}, {a}, {b}", sty(t)));
                self.op(format!("mul.hi.{} {hi}, {a}, {b}", sty(t)));
                self.op(format!("shr.{} {sign}, {r}, {}", sty(t), w - 1));
                self.op(format!("setp.ne.{bt} {ov}, {hi}, {sign}"));
            }
        }
        Ok(())
    }

    fn carry(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), PtxError> {
        let t = node.ty;
        if matches!(t, Type::I1 | Type::I8) {
            return Err(self.err("add.carry / sub.borrow on i1 or i8 is not supported on nvptx yet"));
        }
        let add = node.op == Opcode::AddCarry;
        let a = self.val(ir::Value(node.args[0]))?;
        let b = self.val(ir::Value(node.args[1]))?;
        let cv = ir::Value(node.aux16 as u16 as u32);
        let c = rc_of(t).unwrap();
        let cin = if self.ty_of(cv) == Type::I1 {
            let p = self.val(cv)?;
            self.pred_to_int(p, c, false)
        } else {
            let x = self.val(cv)?;
            let x = match (rc_of(self.ty_of(cv)), c) {
                (Some(sc), dc) if sc == dc => x,
                _ => {
                    let w = self.widen64(x, self.ty_of(cv), false);
                    let o = self.reg(c);
                    self.narrow_from64(o, w, t);
                    o
                }
            };
            let o = self.reg(c);
            self.op(format!("and.{} {o}, {x}, 1", bty(t)));
            o
        };
        let r = self.defnew(v)?;
        let co = self.reg(Rc::Pred);
        self.def(ir::Value(v.0 + 1), co);
        let s1 = self.reg(c);
        let (p1, p2) = (self.reg(Rc::Pred), self.reg(Rc::Pred));
        let u = uty(t);
        if add {
            self.op(format!("add.{u} {s1}, {a}, {b}"));
            self.op(format!("setp.lt.{u} {p1}, {s1}, {a}"));
            self.op(format!("add.{u} {r}, {s1}, {cin}"));
            self.op(format!("setp.lt.{u} {p2}, {r}, {s1}"));
        } else {
            self.op(format!("sub.{u} {s1}, {a}, {b}"));
            self.op(format!("setp.lt.{u} {p1}, {a}, {b}"));
            self.op(format!("sub.{u} {r}, {s1}, {cin}"));
            self.op(format!("setp.lt.{u} {p2}, {s1}, {cin}"));
        }
        self.op(format!("or.pred {co}, {p1}, {p2}"));
        Ok(())
    }

    // ---- memory -----------------------------------------------------------------------

    /// `[reg+off]`.
    fn addr(r: Reg, off: i64) -> String {
        if off == 0 { format!("[{r}]") } else { format!("[{r}+{off}]") }
    }

    fn load(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), PtxError> {
        let pv = ir::Value(node.args[0]);
        let p = self.val(pv)?;
        let space = self.space(pv);
        let vol = node.is_volatile();
        let qual = format!(
            "{}{}{}",
            if vol { ".volatile" } else { "" },
            Self::ss(space),
            if space == MemSpace::Const && !vol { ".nc" } else { "" }
        );
        let a = Self::addr(p, i64::from(node.aux16));
        let t = node.ty;
        if node.op == Opcode::LoadExt {
            let ty = match node.subop {
                0 => "u8",
                1 => "s8",
                2 => "u16",
                3 => "s16",
                4 => "u32",
                _ => "s32",
            };
            let r = self.defnew(v)?;
            self.op(format!("ld{qual}.{ty} {r}, {a}"));
            return Ok(());
        }
        match t {
            Type::I1 => {
                let b = self.reg(Rc::B16);
                self.op(format!("ld{qual}.u8 {b}, {a}"));
                let pr = self.int_to_pred(&b.to_string(), Rc::B16);
                self.def(v, pr);
            }
            Type::I8 => {
                let r = self.defnew(v)?;
                self.op(format!("ld{qual}.u8 {r}, {a}"));
            }
            Type::Ptr => {
                // A pointer in memory is a generic address.
                let raw = self.reg(Rc::B64);
                self.op(format!("ld{qual}.u64 {raw}, {a}"));
                let to = self.space(v);
                let c = self.convert_ptr(raw, MemSpace::Generic, to);
                self.def(v, c);
            }
            _ => {
                let r = self.defnew(v)?;
                self.op(format!("ld{qual}.{} {r}, {a}", bty(t)));
            }
        }
        Ok(())
    }

    fn store(&mut self, node: &ir::InstNode) -> Result<(), PtxError> {
        let pv = ir::Value(node.args[0]);
        let p = self.val(pv)?;
        let space = self.space(pv);
        let qual = format!("{}{}", if node.is_volatile() { ".volatile" } else { "" }, Self::ss(space));
        let a = Self::addr(p, i64::from(node.aux16));
        let t = node.ty;
        let vv = ir::Value(node.args[1]);
        match t {
            Type::I1 => {
                let x = if node.has_inline_imm1() {
                    (node.inline_imm1() & 1).to_string()
                } else {
                    let pr = self.val(vv)?;
                    self.pred_to_int(pr, Rc::B16, false).to_string()
                };
                self.op(format!("st{qual}.u8 {a}, {x}"));
            }
            Type::I8 => {
                let x = self.rhs(node)?;
                self.op(format!("st{qual}.u8 {a}, {x}"));
            }
            Type::Ptr => {
                let g = if node.has_inline_imm1() { node.inline_imm1().to_string() } else { self.generic(vv)?.to_string() };
                self.op(format!("st{qual}.u64 {a}, {g}"));
            }
            _ => {
                let x = self.rhs(node)?;
                self.op(format!("st{qual}.{} {a}, {x}", bty(t)));
            }
        }
        Ok(())
    }

    /// `mem.copy` / `mem.move` / `mem.fill`: unrolled when small and constant, else a loop.
    fn bulk(&mut self, node: &ir::InstNode) -> Result<(), PtxError> {
        let dv = ir::Value(node.args[0]);
        let dst = self.val(dv)?;
        let dss = Self::ss(self.space(dv));
        let fill = node.op == Opcode::MemFill;
        let (src, sss) = if fill {
            (None, "")
        } else {
            let sv = ir::Value(node.args[1]);
            (Some(self.val(sv)?), Self::ss(self.space(sv)))
        };
        let byte = if fill {
            let bv = ir::Value(node.args[1]);
            let b = self.val(bv)?;
            let bt = self.ty_of(bv);
            Some(match bt {
                Type::I8 | Type::I16 => b,
                _ => {
                    let w = self.widen64(b, bt, false);
                    let o = self.reg(Rc::B16);
                    self.op(format!("cvt.u16.u64 {o}, {w}"));
                    o
                }
            })
        } else {
            None
        };
        let const_len = if node.has_inline_imm1() {
            Some(u64::from(node.aux16 as u16))
        } else {
            self.func.const_bits(ir::Value(node.aux16 as u16 as u32))
        };
        let tmp = self.reg(Rc::B16);
        if let Some(n) = const_len.filter(|&n| n <= 64) {
            for i in 0..n as i64 {
                if let Some(s) = src {
                    self.op(format!("ld{sss}.u8 {tmp}, {}", Self::addr(s, i)));
                    self.op(format!("st{dss}.u8 {}, {tmp}", Self::addr(dst, i)));
                } else {
                    self.op(format!("st{dss}.u8 {}, {}", Self::addr(dst, i), byte.unwrap()));
                }
            }
            return Ok(());
        }
        let len = match const_len {
            Some(n) => {
                let r = self.reg(Rc::B64);
                self.op(format!("mov.u64 {r}, {n}"));
                r
            }
            None => {
                let lv = ir::Value(node.aux16 as u16 as u32);
                let l = self.val(lv)?;
                self.widen64(l, self.ty_of(lv), false)
            }
        };
        let (i, pd, ps, p) = (self.reg(Rc::B64), self.reg(Rc::B64), self.reg(Rc::B64), self.reg(Rc::Pred));
        let (top, done) = (self.new_label(), self.new_label());
        let backward = !fill && node.subop == 1;
        if backward {
            // memmove: copy downwards when the destination is above the source.
            let (gd, gs) = (self.generic(dv)?, self.generic(ir::Value(node.args[1]))?);
            let fwd = self.new_label();
            let back = self.reg(Rc::Pred);
            self.op(format!("setp.gt.u64 {back}, {gd}, {gs}"));
            self.op(format!("@!{back} bra {fwd}"));
            let (bi, btop) = (self.reg(Rc::B64), self.new_label());
            self.op(format!("mov.u64 {bi}, {len}"));
            self.label(&btop);
            self.op(format!("setp.eq.u64 {p}, {bi}, 0"));
            self.op(format!("@{p} bra {done}"));
            self.op(format!("sub.s64 {bi}, {bi}, 1"));
            self.op(format!("add.s64 {ps}, {}, {bi}", src.unwrap()));
            self.op(format!("ld{sss}.u8 {tmp}, [{ps}]"));
            self.op(format!("add.s64 {pd}, {dst}, {bi}"));
            self.op(format!("st{dss}.u8 [{pd}], {tmp}"));
            self.op(format!("bra {btop}"));
            self.label(&fwd);
        }
        self.op(format!("mov.u64 {i}, 0"));
        self.label(&top);
        self.op(format!("setp.ge.u64 {p}, {i}, {len}"));
        self.op(format!("@{p} bra {done}"));
        self.op(format!("add.s64 {pd}, {dst}, {i}"));
        if let Some(s) = src {
            self.op(format!("add.s64 {ps}, {s}, {i}"));
            self.op(format!("ld{sss}.u8 {tmp}, [{ps}]"));
            self.op(format!("st{dss}.u8 [{pd}], {tmp}"));
        } else {
            self.op(format!("st{dss}.u8 [{pd}], {}", byte.unwrap()));
        }
        self.op(format!("add.s64 {i}, {i}, 1"));
        self.op(format!("bra {top}"));
        self.label(&done);
        Ok(())
    }

    // ---- calls ------------------------------------------------------------------------

    fn call(&mut self, v: ir::Value, node: &ir::InstNode, indirect: bool) -> Result<(), PtxError> {
        if node.has_second_result() {
            return Err(self.err("calls with two results are not supported on nvptx yet"));
        }
        let tail = matches!(node.op, Opcode::TailCall | Opcode::TailCallIndirect);
        let args = self.func.value_lists[node.args[1] as usize].clone();
        let (target, param_tys, ret_ty) = if indirect {
            let f = self.val(ir::Value(node.args[0]))?;
            let tys: Vec<Type> = args.iter().map(|&a| self.ty_of(a)).collect();
            (f.to_string(), tys, (node.ty != Type::Void).then_some(node.ty))
        } else {
            let sym = node.args[0] as usize;
            let SymKind::Function(ci) = self.cx.ir.symbols[sym].1 else {
                return Err(self.err(format!("call to extern @{}; GPU modules link nothing", self.cx.ir.symbols[sym].0)));
            };
            let callee = &self.cx.ir.functions[ci];
            if callee.attrs.kernel.is_some() {
                return Err(self.err("a kernel cannot be called"));
            }
            (self.cx.fn_names[ci].clone(), callee.param_types.clone(), callee.return_types.first().copied())
        };
        self.raw("{");
        let mut names = Vec::new();
        for (i, &a) in args.iter().enumerate() {
            let pt = param_tys.get(i).copied().unwrap_or(Type::I32);
            let abi = Self::abi_ty(pt);
            let x = self.val(a)?;
            let s = match pt {
                Type::I1 => self.pred_to_int(x, Rc::B32, false).to_string(),
                Type::I8 | Type::I16 => {
                    let w = self.reg(Rc::B32);
                    self.op(format!("cvt.u32.u16 {w}, {x}"));
                    w.to_string()
                }
                _ => x.to_string(),
            };
            self.op(format!(".param .{abi} param{i}"));
            self.op(format!("st.param.{abi} [param{i}], {s}"));
            names.push(format!("param{i}"));
        }
        if let Some(rt) = ret_ty {
            self.op(format!(".param .{} retval0", Self::abi_ty(rt)));
        }
        let ret = if ret_ty.is_some() { "(retval0), " } else { "" };
        let list = names.join(", ");
        if indirect {
            let proto = format!("prototype_{}_{}", self.fi, v.0);
            let mut s = format!("{proto} : .callprototype ");
            if let Some(rt) = ret_ty {
                let _ = write!(s, "(.param .{} _) ", Self::abi_ty(rt));
            }
            s.push_str("_ (");
            for (i, &pt) in param_tys.iter().enumerate() {
                if i > 0 {
                    s.push_str(", ");
                }
                let _ = write!(s, ".param .{} _", Self::abi_ty(pt));
            }
            s.push(')');
            self.op(s);
            self.op(format!("call {ret}{target}, ({list}), {proto}"));
        } else {
            self.op(format!("call {ret}{target}, ({list})"));
        }
        if let Some(rt) = ret_ty {
            self.ty_over.insert(v.0, rt);
            match rt {
                Type::I1 => {
                    let b = self.reg(Rc::B32);
                    self.op(format!("ld.param.b32 {b}, [retval0]"));
                    let p = self.int_to_pred(&b.to_string(), Rc::B32);
                    self.def(v, p);
                }
                Type::I8 | Type::I16 => {
                    let b = self.reg(Rc::B32);
                    self.op(format!("ld.param.b32 {b}, [retval0]"));
                    let r = self.defnew(v)?;
                    self.op(format!("cvt.u16.u32 {r}, {b}"));
                }
                _ => {
                    let r = self.defnew(v)?;
                    self.op(format!("ld.param.{} {r}, [retval0]", Self::abi_ty(rt)));
                }
            }
        }
        self.raw("}");
        if tail {
            if let (Some(_), false) = (ret_ty, self.kernel) {
                let r = self.val(v)?;
                let rt = ret_ty.unwrap();
                let s = match rt {
                    Type::I1 => self.pred_to_int(r, Rc::B32, false).to_string(),
                    Type::I8 | Type::I16 => {
                        let w = self.reg(Rc::B32);
                        self.op(format!("cvt.u32.u16 {w}, {r}"));
                        w.to_string()
                    }
                    _ => r.to_string(),
                };
                self.op(format!("st.param.{} [func_retval0], {s}", Self::abi_ty(rt)));
            }
            self.op("ret");
        }
        Ok(())
    }
}
