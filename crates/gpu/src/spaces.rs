//! Memory-space inference.
//!
//! Obsidian has one `ptr`. GPU targets want to know which memory each pointer points into:
//! AIR has a pointer type per address space and no generic space; PTX has generic pointers but
//! space-specific loads and stores are faster, and its spaces have their own address forms.
//!
//! The space of every pointer is found from where it came from:
//!
//! - roots: kernel parameters (their binding), data symbols (`space(group)` globals are group
//!   memory, constants and read-only globals constant memory, other globals device memory),
//!   stack slots (private memory);
//! - carried both ways through `ptr.add`, `select`, block parameters, calls and returns, so
//!   every value connected to another by them has the same space.
//!
//! When two spaces meet, the [`Conflict`] policy decides: an error (AIR), or the pointer and
//! everything connected to it become [`MemSpace::Generic`] (PTX).
//!
//! A value left `None` was never constrained; each backend picks its default.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use obsidian_ir::{Function, MemSpace, Module, Opcode, Sym, SymKind, Type, Value};

use crate::{GpuError, Reach};

/// What happens when a pointer could point into two spaces.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Conflict {
    /// It is an error (targets without generic pointers).
    Error,
    /// The pointer becomes generic (targets with generic pointers).
    Generic,
}

/// The inferred space of every pointer: per function (indexed like `Module::functions`), per
/// value.
pub struct Spaces {
    pub values: Vec<Vec<Option<MemSpace>>>,
    /// The space of each function's returned pointer.
    pub ret: Vec<Option<MemSpace>>,
}

impl Spaces {
    /// The space of `v` in function `f`, if anything constrained it.
    pub fn get(&self, f: usize, v: Value) -> Option<MemSpace> {
        self.values[f].get(v.index()).copied().flatten()
    }
}

/// What a symbol's address is.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum SymSpace {
    /// Data in this space.
    Data(MemSpace),
    /// A function: its address is a code pointer.
    Function,
    /// Thread-local storage, which no GPU has.
    Tls,
}

/// The space a symbol's address points into.
pub fn sym_space(m: &Module, sym: Sym) -> SymSpace {
    match m.symbols[sym.index()].1 {
        SymKind::Const(_) => SymSpace::Data(MemSpace::Const),
        SymKind::Global(i) => {
            let g = &m.globals[i];
            SymSpace::Data(match g.attrs.space {
                MemSpace::Generic if g.is_readonly => MemSpace::Const,
                MemSpace::Generic => MemSpace::Device,
                s => s,
            })
        }
        SymKind::Function(_) | SymKind::ExternFn(_) => SymSpace::Function,
        SymKind::Tls(_) => SymSpace::Tls,
    }
}

/// The values passed to each block parameter: `[block][param] -> [values]`.
pub fn incoming(func: &Function) -> Vec<Vec<Vec<Value>>> {
    let mut inc: Vec<Vec<Vec<Value>>> = func.blocks.iter().map(|b| vec![Vec::new(); b.params.len()]).collect();
    let mut add = |bb: usize, args: &[Value]| {
        for (i, &a) in args.iter().enumerate() {
            if let Some(slot) = inc.get_mut(bb).and_then(|p| p.get_mut(i)) {
                slot.push(a);
            }
        }
    };
    for b in &func.blocks {
        let Some(&last) = b.insts.last() else { continue };
        let node = func.insts[last.index()];
        match node.op {
            Opcode::Br => add(node.args[0] as usize, &func.value_lists[node.args[1] as usize]),
            Opcode::BrIf => {
                let t = &func.br_if_targets[node.args[1] as usize];
                add(t.then_bb.index(), &t.then_args);
                add(t.else_bb.index(), &t.else_args);
            }
            _ => {}
        }
    }
    inc
}

fn name(s: MemSpace) -> &'static str {
    match s {
        MemSpace::Generic => "generic",
        MemSpace::Device => "device",
        MemSpace::Const => "constant",
        MemSpace::Group => "group",
        MemSpace::Private => "private",
    }
}

struct State<'a> {
    m: &'a Module,
    policy: Conflict,
    values: Vec<Vec<Option<MemSpace>>>,
    ret: Vec<Option<MemSpace>>,
    changed: bool,
}

impl State<'_> {
    /// The join of two spaces, or a conflict.
    fn meet(&self, func: &str, what: &str, a: MemSpace, b: MemSpace) -> Result<MemSpace, GpuError> {
        if a == b {
            return Ok(a);
        }
        match self.policy {
            Conflict::Generic => Ok(MemSpace::Generic),
            Conflict::Error => Err(GpuError::in_func(
                func,
                format!("{what} may point into {} or {} memory, and this target has no generic pointers", name(a), name(b)),
            )),
        }
    }

    fn join(&mut self, f: usize, v: Value, s: Option<MemSpace>) -> Result<(), GpuError> {
        let Some(s) = s else { return Ok(()) };
        let old = self.values[f][v.index()];
        let new = match old {
            None => s,
            Some(o) => {
                let func = &self.m.functions[f].name;
                self.meet(func, &format!("%v{}", v.0), o, s)?
            }
        };
        if old != Some(new) {
            self.values[f][v.index()] = Some(new);
            self.changed = true;
        }
        Ok(())
    }

    fn join_ret(&mut self, f: usize, s: Option<MemSpace>) -> Result<(), GpuError> {
        let Some(s) = s else { return Ok(()) };
        let old = self.ret[f];
        let new = match old {
            None => s,
            Some(o) => {
                let func = &self.m.functions[f].name;
                self.meet(func, "the returned pointer", o, s)?
            }
        };
        if old != Some(new) {
            self.ret[f] = Some(new);
            self.changed = true;
        }
        Ok(())
    }

    fn get(&self, f: usize, v: Value) -> Option<MemSpace> {
        self.values[f].get(v.index()).copied().flatten()
    }

    /// Makes `a` and `b` (in functions `fa` and `fb`) the same space.
    fn tie(&mut self, fa: usize, a: Value, fb: usize, b: Value) -> Result<(), GpuError> {
        let s = self.get(fa, a);
        self.join(fb, b, s)?;
        let s = self.get(fb, b);
        self.join(fa, a, s)
    }
}

/// Infers the space of every pointer in the functions of `reach`.
pub fn infer_spaces(m: &Module, reach: &Reach, policy: Conflict) -> Result<Spaces, GpuError> {
    let mut st = State {
        m,
        policy,
        values: m.functions.iter().map(|f| vec![None; f.insts.len()]).collect(),
        ret: vec![None; m.functions.len()],
        changed: true,
    };
    let incomings: Vec<Vec<Vec<Vec<Value>>>> =
        m.functions.iter().enumerate().map(|(i, f)| if reach.contains(i) { incoming(f) } else { Vec::new() }).collect();
    let fn_index = |sym: Sym| match m.symbols[sym.index()].1 {
        SymKind::Function(i) => Some(i),
        _ => None,
    };
    let generic = if policy == Conflict::Generic { Some(MemSpace::Generic) } else { None };

    // Roots that depend on nothing else.
    for &fi in &reach.funcs {
        let func = &m.functions[fi];
        if let Some(k) = &func.attrs.kernel {
            for (i, p) in k.params.iter().enumerate() {
                if p.is_pointer() {
                    st.join(fi, func.blocks[0].params[i], Some(p.space))?;
                }
            }
        } else if reach.address_taken[fi] {
            // Indirect callers pass and expect generic pointers.
            for (i, &t) in func.param_types.iter().enumerate() {
                if t == Type::Ptr {
                    st.join(fi, func.blocks[0].params[i], generic)?;
                }
            }
            if func.return_types.contains(&Type::Ptr) {
                st.join_ret(fi, generic)?;
            }
        }
    }

    while st.changed {
        st.changed = false;
        for &fi in &reach.funcs {
            let func = &m.functions[fi];
            for (bi, b) in func.blocks.iter().enumerate() {
                if bi > 0 {
                    for (pi, &p) in b.params.iter().enumerate() {
                        if func.insts[p.index()].ty != Type::Ptr {
                            continue;
                        }
                        for &a in &incomings[fi][bi][pi] {
                            st.tie(fi, a, fi, p)?;
                        }
                    }
                }
                for &v in &b.insts {
                    let node = func.insts[v.index()];
                    match node.op {
                        Opcode::PtrSym => match sym_space(m, Sym(node.args[0])) {
                            SymSpace::Data(s) => st.join(fi, v, Some(s))?,
                            SymSpace::Function => st.join(fi, v, generic)?,
                            SymSpace::Tls => {
                                return Err(GpuError::in_func(
                                    &func.name,
                                    format!("@{} is thread-local; GPUs have no TLS", m.symbols[node.args[0] as usize].0),
                                ));
                            }
                        },
                        Opcode::StackSlot | Opcode::StackAllocDyn => st.join(fi, v, Some(MemSpace::Private))?,
                        Opcode::PtrAdd => st.tie(fi, Value(node.args[0]), fi, v)?,
                        Opcode::Select if node.ty == Type::Ptr => {
                            st.tie(fi, Value(node.args[0]), fi, v)?;
                            st.tie(fi, Value(node.args[1]), fi, v)?;
                        }
                        // Pointers that come from memory or from integers are generic addresses.
                        Opcode::Load | Opcode::PtrFromInt | Opcode::AtomicLoad if node.ty == Type::Ptr => {
                            st.join(fi, v, generic)?;
                        }
                        Opcode::Call | Opcode::TailCall => {
                            let Some(ci) = fn_index(Sym(node.args[0])) else { continue };
                            let callee = &m.functions[ci];
                            if callee.attrs.kernel.is_some() {
                                continue;
                            }
                            let args = &func.value_lists[node.args[1] as usize];
                            for (i, &a) in args.iter().enumerate() {
                                if callee.param_types.get(i) == Some(&Type::Ptr) {
                                    st.tie(fi, a, ci, callee.blocks[0].params[i])?;
                                }
                            }
                            if node.op == Opcode::Call && node.ty == Type::Ptr {
                                let s = st.ret[ci];
                                st.join(fi, v, s)?;
                                let s = st.get(fi, v);
                                st.join_ret(ci, s)?;
                            }
                        }
                        Opcode::CallIndirect | Opcode::TailCallIndirect => {
                            for &a in &func.value_lists[node.args[1] as usize] {
                                if func.insts[a.index()].ty == Type::Ptr {
                                    st.join(fi, a, generic)?;
                                }
                            }
                            if node.ty == Type::Ptr {
                                st.join(fi, v, generic)?;
                            }
                        }
                        Opcode::Ret => {
                            for &r in &func.value_lists[node.args[0] as usize] {
                                if func.insts[r.index()].ty != Type::Ptr {
                                    continue;
                                }
                                let s = st.get(fi, r);
                                st.join_ret(fi, s)?;
                                let s = st.ret[fi];
                                st.join(fi, r, s)?;
                            }
                        }
                        Opcode::TargetIntrinsic => {
                            if node.ty == Type::Ptr
                                && (node.aux16 as u16) == obsidian_ir::intrinsics::air::AirIntrinsic::GetReadSampler as u16
                            {
                                st.join(fi, v, Some(MemSpace::Const))?;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    Ok(Spaces { values: st.values, ret: st.ret })
}

