//! `Module` container, type/constant interning, layout queries, and single-entry extraction.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

use super::*;

/// A typed-pointer (or opaque-pointer) LLVM module.
#[derive(Clone, Debug, Default)]
pub struct Module {
    pub triple: String,
    pub datalayout: String,
    /// The identification block's producer string.
    pub producer: String,
    /// When `true`, pointers are emitted as opaque `ptr` / `ptr addrspace(N)` (LLVM 15+ / Xcode 27).
    pub opaque_pointers: bool,
    pub types: Vec<Type>,
    pub consts: Vec<Const>,
    /// Named struct types, in the order they are declared in `.ll`.
    pub structs: Vec<TypeId>,
    pub globals: Vec<Global>,
    pub funcs: Vec<Function>,
    pub named_md: Vec<NamedMd>,
    type_ids: BTreeMap<Type, TypeId>,
    const_ids: BTreeMap<Const, ConstId>,
}

impl Module {
    pub fn new(triple: &str, datalayout: &str) -> Self {
        Self {
            triple: String::from(triple),
            datalayout: String::from(datalayout),
            producer: String::from("obsidian"),
            ..Self::default()
        }
    }

    // ---- types ---------------------------------------------------------------------

    /// Interns `t`.
    pub fn ty(&mut self, t: Type) -> TypeId {
        if let Some(&id) = self.type_ids.get(&t) {
            return id;
        }
        let id = TypeId(self.types.len() as u32);
        self.types.push(t.clone());
        self.type_ids.insert(t, id);
        id
    }

    pub fn void(&mut self) -> TypeId {
        self.ty(Type::Void)
    }

    pub fn int(&mut self, bits: u32) -> TypeId {
        self.ty(Type::Int(bits))
    }

    pub fn float(&mut self) -> TypeId {
        self.ty(Type::Float)
    }

    pub fn half(&mut self) -> TypeId {
        self.ty(Type::Half)
    }

    pub fn bfloat(&mut self) -> TypeId {
        self.ty(Type::BFloat)
    }

    pub fn struct_type(&mut self, name: Option<String>, fields: Vec<TypeId>, opaque: bool) -> TypeId {
        self.struct_type_packed(name, fields, opaque, false)
    }

    pub fn struct_type_packed(&mut self, name: Option<String>, fields: Vec<TypeId>, opaque: bool, packed: bool) -> TypeId {
        let id = self.ty(Type::Struct { name: name.clone(), fields, opaque, packed });
        if name.is_some() && !self.structs.contains(&id) {
            self.structs.push(id);
        }
        id
    }

    pub fn ptr(&mut self, elem: TypeId, space: u32) -> TypeId {
        if self.opaque_pointers {
            self.ty(Type::OpaquePtr(space))
        } else {
            self.ty(Type::Ptr { elem, space })
        }
    }

    pub fn array(&mut self, elem: TypeId, n: u64) -> TypeId {
        self.ty(Type::Array { n, elem })
    }

    pub fn vector(&mut self, elem: TypeId, n: u32) -> TypeId {
        self.ty(Type::Vector { n, elem })
    }

    pub fn func_type(&mut self, ret: TypeId, params: Vec<TypeId>) -> TypeId {
        self.ty(Type::Func { ret, params })
    }

    pub fn type_of(&self, id: TypeId) -> &Type {
        &self.types[id.0 as usize]
    }

    /// The element type of a pointer, vector or array type.
    pub fn elem_of(&self, id: TypeId) -> Option<TypeId> {
        match *self.type_of(id) {
            Type::Ptr { elem, .. } | Type::Vector { elem, .. } | Type::Array { elem, .. } => Some(elem),
            _ => None,
        }
    }

    pub fn is_void(&self, id: TypeId) -> bool {
        matches!(self.type_of(id), Type::Void)
    }

    /// Store size in bytes, from AIR's (and DXIL's) data layout: naturally aligned scalars,
    /// vectors padded to a power of two, C struct layout.
    pub fn size_of(&self, id: TypeId) -> u64 {
        match self.type_of(id) {
            Type::Void | Type::Func { .. } => 0,
            Type::Int(1) => 1,
            Type::Int(b) => u64::from(*b).div_ceil(8),
            Type::Half | Type::BFloat => 2,
            Type::Float => 4,
            Type::Double => 8,
            Type::Ptr { .. } | Type::OpaquePtr(_) => 8,
            Type::Vector { .. } => self.align_of(id),
            Type::Array { n, elem } => n * self.size_of(*elem),
            Type::Struct { fields, packed, .. } => {
                if *packed {
                    return fields.iter().map(|&f| self.size_of(f)).sum();
                }
                let (mut off, mut max) = (0u64, 1u64);
                for &f in fields {
                    let a = self.align_of(f);
                    off = off.div_ceil(a) * a + self.size_of(f);
                    max = max.max(a);
                }
                off.div_ceil(max) * max
            }
        }
    }

    /// ABI alignment in bytes.
    pub fn align_of(&self, id: TypeId) -> u64 {
        match self.type_of(id) {
            Type::Vector { n, elem } => (u64::from(*n) * self.size_of(*elem)).next_power_of_two(),
            Type::Array { elem, .. } => self.align_of(*elem),
            Type::Struct { fields, packed, .. } => {
                if *packed { 1 } else { fields.iter().map(|&f| self.align_of(f)).max().unwrap_or(1) }
            }
            _ => self.size_of(id).max(1),
        }
    }

    // ---- constants -----------------------------------------------------------------

    /// Interns a constant.
    pub fn constant(&mut self, c: Const) -> ConstId {
        if let Some(&id) = self.const_ids.get(&c) {
            return id;
        }
        let id = ConstId(self.consts.len() as u32);
        self.consts.push(c.clone());
        self.const_ids.insert(c, id);
        id
    }

    /// An integer constant of type `ty` (an `Int`), truncated to its width.
    pub fn const_int(&mut self, ty: TypeId, v: i64) -> Value {
        let bits = match self.type_of(ty) {
            Type::Int(b) => *b,
            t => panic!("const_int of {t:?}"),
        };
        let v = if bits >= 64 { v as u64 } else { (v as u64) & ((1u64 << bits) - 1) };
        Value::Const(self.constant(Const { ty, kind: ConstKind::Int(v) }))
    }

    pub fn const_i32(&mut self, v: i64) -> Value {
        let t = self.int(32);
        self.const_int(t, v)
    }

    pub fn const_bool(&mut self, v: bool) -> Value {
        let t = self.int(1);
        self.const_int(t, i64::from(v))
    }

    /// A float constant given as IEEE bits in `ty`'s own width.
    pub fn const_float_bits(&mut self, ty: TypeId, bits: u64) -> Value {
        Value::Const(self.constant(Const { ty, kind: ConstKind::Float(bits) }))
    }

    pub fn undef(&mut self, ty: TypeId) -> Value {
        Value::Const(self.constant(Const { ty, kind: ConstKind::Undef }))
    }

    pub fn zero(&mut self, ty: TypeId) -> Value {
        Value::Const(self.constant(Const { ty, kind: ConstKind::Zero }))
    }

    pub fn aggregate(&mut self, ty: TypeId, elems: Vec<ConstId>) -> ConstId {
        self.constant(Const { ty, kind: ConstKind::Aggregate(elems) })
    }

    pub fn const_of(&self, id: ConstId) -> &Const {
        &self.consts[id.0 as usize]
    }

    /// An integer constant's value, sign-extended from its width.
    pub fn const_signed(&self, id: ConstId) -> i64 {
        let c = self.const_of(id);
        let ConstKind::Int(v) = c.kind else { return 0 };
        match self.type_of(c.ty) {
            Type::Int(b) if *b < 64 => {
                let shift = 64 - b;
                ((v << shift) as i64) >> shift
            }
            _ => v as i64,
        }
    }

    // ---- globals and functions -----------------------------------------------------

    pub fn add_global(&mut self, g: Global) -> GlobalId {
        self.globals.push(g);
        GlobalId(self.globals.len() as u32 - 1)
    }

    pub fn add_function(&mut self, f: Function) -> FuncId {
        self.funcs.push(f);
        FuncId(self.funcs.len() as u32 - 1)
    }

    /// A declaration named `name`, made once: an intrinsic.
    pub fn declare(&mut self, name: &str, ret: TypeId, params: &[TypeId], attrs: &[Attr]) -> FuncId {
        if let Some(i) = self.funcs.iter().position(|f| f.name == name) {
            return FuncId(i as u32);
        }
        self.add_function(Function {
            name: String::from(name),
            ret,
            params: params.iter().map(|&ty| Param { ty, name: None }).collect(),
            blocks: Vec::new(),
            insts: Vec::new(),
            attrs: attrs.to_vec(),
        })
    }

    pub fn func(&self, id: FuncId) -> &Function {
        &self.funcs[id.0 as usize]
    }

    pub fn func_mut(&mut self, id: FuncId) -> &mut Function {
        &mut self.funcs[id.0 as usize]
    }

    /// The signature type of `f`.
    pub fn sig(&mut self, f: FuncId) -> TypeId {
        let func = &self.funcs[f.0 as usize];
        let (ret, params) = (func.ret, func.params.iter().map(|p| p.ty).collect());
        self.func_type(ret, params)
    }

    /// The type of `v` as used in function `f`.
    pub fn value_type(&mut self, f: Option<FuncId>, v: Value) -> TypeId {
        match v {
            Value::Global(g) => {
                let (elem, space) = (self.globals[g.0 as usize].elem, self.globals[g.0 as usize].space);
                self.ptr(elem, space)
            }
            Value::Func(id) => {
                let s = self.sig(id);
                self.ptr(s, 0)
            }
            Value::Const(c) => self.consts[c.0 as usize].ty,
            Value::Param(i) => self.funcs[f.expect("a parameter outside a function").0 as usize].params[i as usize].ty,
            Value::Inst(i) => self.funcs[f.expect("an instruction outside a function").0 as usize].insts[i.0 as usize].ty,
        }
    }

    /// The module for one root function: it, the functions it reaches through calls
    /// (declarations included), and the globals they use, in this module's order.
    pub fn extract(&self, root: FuncId) -> Module {
        let mut keep_f = alloc::vec![false; self.funcs.len()];
        let mut keep_g = alloc::vec![false; self.globals.len()];
        let mut stack = alloc::vec![root];
        let mut gstack: Vec<GlobalId> = Vec::new();
        let mark_const = |c: ConstId, keep_g: &mut [bool], gstack: &mut Vec<GlobalId>, stack: &mut Vec<FuncId>| {
            let mut cstack = alloc::vec![c];
            while let Some(cid) = cstack.pop() {
                match &self.consts[cid.0 as usize].kind {
                    ConstKind::Aggregate(es) => cstack.extend(es.iter().copied()),
                    ConstKind::GlobalAddr { global, .. } => {
                        if !core::mem::replace(&mut keep_g[global.0 as usize], true) {
                            gstack.push(*global);
                        }
                    }
                    ConstKind::FuncAddr(fid) => stack.push(*fid),
                    _ => {}
                }
            }
        };
        while !stack.is_empty() || !gstack.is_empty() {
            while let Some(f) = stack.pop() {
                if core::mem::replace(&mut keep_f[f.0 as usize], true) {
                    continue;
                }
                for inst in &self.funcs[f.0 as usize].insts {
                    if let Some(c) = inst.callee {
                        stack.push(c);
                    }
                    for op in &inst.ops {
                        match *op {
                            Value::Global(g) => {
                                if !core::mem::replace(&mut keep_g[g.0 as usize], true) {
                                    gstack.push(g);
                                }
                            }
                            Value::Func(c) => stack.push(c),
                            Value::Const(c) => mark_const(c, &mut keep_g, &mut gstack, &mut stack),
                            _ => {}
                        }
                    }
                }
            }
            while let Some(g) = gstack.pop() {
                if let Some(init) = self.globals[g.0 as usize].init {
                    mark_const(init, &mut keep_g, &mut gstack, &mut stack);
                }
            }
        }
        let mut fmap = alloc::vec![None; self.funcs.len()];
        let mut gmap = alloc::vec![None; self.globals.len()];
        let mut out = Module {
            triple: self.triple.clone(),
            datalayout: self.datalayout.clone(),
            producer: self.producer.clone(),
            opaque_pointers: self.opaque_pointers,
            types: self.types.clone(),
            consts: self.consts.clone(),
            structs: self.structs.clone(),
            type_ids: self.type_ids.clone(),
            const_ids: self.const_ids.clone(),
            ..Module::default()
        };
        for (i, g) in self.globals.iter().enumerate() {
            if keep_g[i] {
                gmap[i] = Some(GlobalId(out.globals.len() as u32));
                out.globals.push(g.clone());
            }
        }
        for (i, f) in self.funcs.iter().enumerate() {
            if keep_f[i] {
                fmap[i] = Some(FuncId(out.funcs.len() as u32));
                out.funcs.push(f.clone());
            }
        }
        for c in &mut out.consts {
            match &mut c.kind {
                ConstKind::GlobalAddr { global, .. } => {
                    if let Some(ng) = gmap[global.0 as usize] {
                        *global = ng;
                    }
                }
                ConstKind::FuncAddr(fid) => {
                    if let Some(nf) = fmap[fid.0 as usize] {
                        *fid = nf;
                    }
                }
                _ => {}
            }
        }
        let remap = |v: &mut Value| match v {
            Value::Global(g) => *g = gmap[g.0 as usize].unwrap(),
            Value::Func(f) => *f = fmap[f.0 as usize].unwrap(),
            _ => {}
        };
        for f in &mut out.funcs {
            for inst in &mut f.insts {
                inst.ops.iter_mut().for_each(remap);
                if let Some(c) = inst.callee.as_mut() {
                    *c = fmap[c.0 as usize].unwrap();
                }
            }
        }
        // Metadata naming a function or global that did not survive is dropped with
        // its top-level node (an `!air.kernel` entry for another kernel).
        for nm in &self.named_md {
            let mut nodes = Vec::new();
            for n in &nm.nodes {
                if let Some(n) = remap_md(n, &fmap, &gmap) {
                    nodes.push(n);
                }
            }
            if !nodes.is_empty() || nm.nodes.is_empty() {
                out.named_md.push(NamedMd { name: nm.name.clone(), nodes });
            }
        }
        out
    }
}

fn remap_md(n: &MdNode, fmap: &[Option<FuncId>], gmap: &[Option<GlobalId>]) -> Option<MdNode> {
    let mut ops = Vec::with_capacity(n.ops.len());
    for op in &n.ops {
        ops.push(match op {
            Md::Str(s) => Md::Str(s.clone()),
            Md::Val(Value::Func(f)) => Md::Val(Value::Func(fmap[f.0 as usize]?)),
            Md::Val(Value::Global(g)) => Md::Val(Value::Global(gmap[g.0 as usize]?)),
            Md::Val(v) => Md::Val(*v),
            Md::Node(c) => Md::Node(remap_md(c, fmap, gmap)?),
        });
    }
    Some(MdNode { ops })
}
