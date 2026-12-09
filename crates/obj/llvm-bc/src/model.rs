//! The in-memory typed-pointer LLVM module.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

/// A type's index in [`Module::types`]. Types are interned: equal types share an id.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct TypeId(pub u32);

/// A constant's index in [`Module::consts`]. Constants are interned.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct ConstId(pub u32);

/// A global's index in [`Module::globals`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct GlobalId(pub u32);

/// A function's index in [`Module::funcs`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct FuncId(pub u32);

/// An instruction's index in its function's [`Function::insts`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct InstId(pub u32);

/// A block's index in its function's [`Function::blocks`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct BlockId(pub u32);

/// An LLVM type, from before opaque pointers.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum Type {
    Void,
    Int(u32),
    Half,
    BFloat,
    Float,
    Double,
    /// `elem addrspace(space)*` (`elem*` in space 0).
    Ptr { elem: TypeId, space: u32 },
    /// `<n x elem>`.
    Vector { n: u32, elem: TypeId },
    /// `[n x elem]`.
    Array { n: u64, elem: TypeId },
    /// A named struct (`%struct.Args`, `name` without the `%`) or, with no name, a literal one.
    Struct { name: Option<String>, fields: Vec<TypeId>, opaque: bool },
    /// A function signature. Never variadic.
    Func { ret: TypeId, params: Vec<TypeId> },
}

/// What a [`Const`] holds.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum ConstKind {
    /// An integer, as its width's bits.
    Int(u64),
    /// A float, as IEEE bits in its own width (16 for half and bfloat, 32 for float, 64 for double).
    Float(u64),
    Undef,
    /// `0`, `0.0`, `null` or `zeroinitializer`.
    Zero,
    /// An array, vector or struct of constants.
    Aggregate(Vec<ConstId>),
}

/// A constant of type `ty`.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct Const {
    pub ty: TypeId,
    pub kind: ConstKind,
}

/// An instruction operand.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum Value {
    /// A global's address.
    Global(GlobalId),
    /// A function's address.
    Func(FuncId),
    Const(ConstId),
    /// A parameter of the function the value is used in.
    Param(u32),
    /// An instruction of the function the value is used in.
    Inst(InstId),
}

/// A module-level variable. As a value it is its address: `elem addrspace(space)*`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Global {
    pub name: String,
    pub elem: TypeId,
    pub space: u32,
    pub init: Option<ConstId>,
    /// Written `constant`, not `global`.
    pub constant: bool,
    /// `internal` linkage (else external).
    pub internal: bool,
    pub align: u32,
}

/// A function attribute, by its LLVM name.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum Attr {
    NoUnwind,
    ReadNone,
    ReadOnly,
    Convergent,
    ArgMemOnly,
    WriteOnly,
    Speculatable,
    WillReturn,
    NoFree,
    NoSync,
    MustProgress,
}

impl Attr {
    /// LLVM's `AttributeKindCodes`.
    pub const fn code(self) -> u64 {
        match self {
            Self::NoUnwind => 18,
            Self::ReadNone => 20,
            Self::ReadOnly => 21,
            Self::Convergent => 43,
            Self::ArgMemOnly => 45,
            Self::WriteOnly => 52,
            Self::Speculatable => 53,
            Self::WillReturn => 61,
            Self::NoFree => 62,
            Self::NoSync => 63,
            Self::MustProgress => 70,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::NoUnwind => "nounwind",
            Self::ReadNone => "readnone",
            Self::ReadOnly => "readonly",
            Self::Convergent => "convergent",
            Self::ArgMemOnly => "argmemonly",
            Self::WriteOnly => "writeonly",
            Self::Speculatable => "speculatable",
            Self::WillReturn => "willreturn",
            Self::NoFree => "nofree",
            Self::NoSync => "nosync",
            Self::MustProgress => "mustprogress",
        }
    }
}

/// An instruction's operation.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum Op {
    Add, Sub, Mul, SDiv, UDiv, SRem, URem, Shl, LShr, AShr, And, Or, Xor,
    FAdd, FSub, FMul, FDiv, FRem,
    FNeg,
    ICmp, FCmp, Select,
    ZExt, SExt, Trunc, FPExt, FPTrunc, SIToFP, UIToFP, FPToSI, FPToUI, Bitcast, PtrToInt, IntToPtr,
    AddrSpaceCast,
    Alloca, Load, Store, Gep,
    ExtractElement, InsertElement, ShuffleVector, ExtractValue, InsertValue,
    Call, Phi, Br, CondBr, Switch, Ret, Unreachable,
}

impl Op {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Add => "add", Self::Sub => "sub", Self::Mul => "mul", Self::SDiv => "sdiv",
            Self::UDiv => "udiv", Self::SRem => "srem", Self::URem => "urem", Self::Shl => "shl",
            Self::LShr => "lshr", Self::AShr => "ashr", Self::And => "and", Self::Or => "or",
            Self::Xor => "xor", Self::FAdd => "fadd", Self::FSub => "fsub", Self::FMul => "fmul",
            Self::FDiv => "fdiv", Self::FRem => "frem", Self::FNeg => "fneg", Self::ICmp => "icmp",
            Self::FCmp => "fcmp", Self::Select => "select", Self::ZExt => "zext", Self::SExt => "sext",
            Self::Trunc => "trunc", Self::FPExt => "fpext", Self::FPTrunc => "fptrunc",
            Self::SIToFP => "sitofp", Self::UIToFP => "uitofp", Self::FPToSI => "fptosi",
            Self::FPToUI => "fptoui", Self::Bitcast => "bitcast", Self::PtrToInt => "ptrtoint",
            Self::IntToPtr => "inttoptr", Self::AddrSpaceCast => "addrspacecast",
            Self::Alloca => "alloca", Self::Load => "load", Self::Store => "store",
            Self::Gep => "getelementptr", Self::ExtractElement => "extractelement",
            Self::InsertElement => "insertelement", Self::ShuffleVector => "shufflevector",
            Self::ExtractValue => "extractvalue", Self::InsertValue => "insertvalue",
            Self::Call => "call", Self::Phi => "phi", Self::Br | Self::CondBr => "br",
            Self::Switch => "switch", Self::Ret => "ret", Self::Unreachable => "unreachable",
        }
    }

    /// The two-operand arithmetic operations.
    pub const fn is_binary(self) -> bool {
        matches!(
            self,
            Self::Add | Self::Sub | Self::Mul | Self::SDiv | Self::UDiv | Self::SRem | Self::URem
                | Self::Shl | Self::LShr | Self::AShr | Self::And | Self::Or | Self::Xor
                | Self::FAdd | Self::FSub | Self::FMul | Self::FDiv | Self::FRem
        )
    }

    /// The conversions.
    pub const fn is_cast(self) -> bool {
        matches!(
            self,
            Self::ZExt | Self::SExt | Self::Trunc | Self::FPExt | Self::FPTrunc | Self::SIToFP
                | Self::UIToFP | Self::FPToSI | Self::FPToUI | Self::Bitcast | Self::PtrToInt
                | Self::IntToPtr | Self::AddrSpaceCast
        )
    }

    pub const fn is_terminator(self) -> bool {
        matches!(self, Self::Br | Self::CondBr | Self::Switch | Self::Ret | Self::Unreachable)
    }

    /// Bitcode `BINOP` code.
    pub(crate) const fn binop_code(self) -> u64 {
        match self {
            Self::Add | Self::FAdd => 0,
            Self::Sub | Self::FSub => 1,
            Self::Mul | Self::FMul => 2,
            Self::UDiv => 3,
            Self::SDiv | Self::FDiv => 4,
            Self::URem => 5,
            Self::SRem | Self::FRem => 6,
            Self::Shl => 7,
            Self::LShr => 8,
            Self::AShr => 9,
            Self::And => 10,
            Self::Or => 11,
            Self::Xor => 12,
            _ => 0,
        }
    }

    /// Bitcode `CAST` code.
    pub(crate) const fn cast_code(self) -> u64 {
        match self {
            Self::Trunc => 0,
            Self::ZExt => 1,
            Self::SExt => 2,
            Self::FPToUI => 3,
            Self::FPToSI => 4,
            Self::UIToFP => 5,
            Self::SIToFP => 6,
            Self::FPTrunc => 7,
            Self::FPExt => 8,
            Self::PtrToInt => 9,
            Self::IntToPtr => 10,
            Self::Bitcast => 11,
            Self::AddrSpaceCast => 12,
            _ => 0,
        }
    }
}

/// A comparison predicate, with LLVM's values.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[repr(u8)]
pub enum Pred {
    FFalse = 0, FOeq = 1, FOgt = 2, FOge = 3, FOlt = 4, FOle = 5, FOne = 6, FOrd = 7,
    FUno = 8, FUeq = 9, FUgt = 10, FUge = 11, FUlt = 12, FUle = 13, FUne = 14, FTrue = 15,
    Eq = 32, Ne = 33, Ugt = 34, Uge = 35, Ult = 36, Ule = 37, Sgt = 38, Sge = 39, Slt = 40, Sle = 41,
}

impl Pred {
    pub const fn name(self) -> &'static str {
        match self {
            Self::FFalse => "false", Self::FOeq => "oeq", Self::FOgt => "ogt", Self::FOge => "oge",
            Self::FOlt => "olt", Self::FOle => "ole", Self::FOne => "one", Self::FOrd => "ord",
            Self::FUno => "uno", Self::FUeq => "ueq", Self::FUgt => "ugt", Self::FUge => "uge",
            Self::FUlt => "ult", Self::FUle => "ule", Self::FUne => "une", Self::FTrue => "true",
            Self::Eq => "eq", Self::Ne => "ne", Self::Ugt => "ugt", Self::Uge => "uge",
            Self::Ult => "ult", Self::Ule => "ule", Self::Sgt => "sgt", Self::Sge => "sge",
            Self::Slt => "slt", Self::Sle => "sle",
        }
    }
}

/// An instruction. Its value, where it has one, is its result.
#[derive(Clone, Debug)]
pub struct Inst {
    pub op: Op,
    /// The result type (`void` for none).
    pub ty: TypeId,
    pub ops: Vec<Value>,
    /// A branch's targets, a switch's default then its cases', a phi's incoming blocks.
    pub blocks: Vec<BlockId>,
    pub pred: Option<Pred>,
    /// The fast-math flags (all of them).
    pub fast: bool,
    pub inbounds: bool,
    /// A load's, store's or alloca's alignment in bytes.
    pub align: u32,
    /// The type an alloca allocates, a load reads, or a GEP steps over.
    pub elem: Option<TypeId>,
    /// extractvalue/insertvalue indices, or a shufflevector mask (`-1` is undef).
    pub indices: Vec<i32>,
    pub callee: Option<FuncId>,
    /// `None`: numbered in order.
    pub name: Option<String>,
}

impl Inst {
    /// An instruction with no extras: set the fields a given op needs.
    pub fn new(op: Op, ty: TypeId, ops: Vec<Value>) -> Self {
        Self {
            op,
            ty,
            ops,
            blocks: Vec::new(),
            pred: None,
            fast: false,
            inbounds: false,
            align: 0,
            elem: None,
            indices: Vec::new(),
            callee: None,
            name: None,
        }
    }
}

/// A function parameter.
#[derive(Clone, Debug)]
pub struct Param {
    pub ty: TypeId,
    pub name: Option<String>,
}

/// A basic block.
#[derive(Clone, Debug)]
pub struct Block {
    pub name: String,
    pub insts: Vec<InstId>,
}

/// A function: defined, or a declaration (no blocks).
#[derive(Clone, Debug)]
pub struct Function {
    pub name: String,
    pub ret: TypeId,
    pub params: Vec<Param>,
    pub blocks: Vec<Block>,
    pub insts: Vec<Inst>,
    pub attrs: Vec<Attr>,
}

impl Function {
    pub fn is_declaration(&self) -> bool {
        self.blocks.is_empty()
    }

    pub fn add_block(&mut self, name: &str) -> BlockId {
        self.blocks.push(Block { name: String::from(name), insts: Vec::new() });
        BlockId(self.blocks.len() as u32 - 1)
    }

    /// Appends `inst` to `block` and returns its value.
    pub fn push(&mut self, block: BlockId, inst: Inst) -> Value {
        let id = InstId(self.insts.len() as u32);
        self.insts.push(inst);
        self.blocks[block.0 as usize].insts.push(id);
        Value::Inst(id)
    }

    /// Inserts `inst` at position `at` of `block` and returns its value.
    pub fn insert(&mut self, block: BlockId, at: usize, inst: Inst) -> Value {
        let id = InstId(self.insts.len() as u32);
        self.insts.push(inst);
        self.blocks[block.0 as usize].insts.insert(at, id);
        Value::Inst(id)
    }

    pub fn inst(&self, id: InstId) -> &Inst {
        &self.insts[id.0 as usize]
    }

    pub fn inst_mut(&mut self, id: InstId) -> &mut Inst {
        &mut self.insts[id.0 as usize]
    }
}

/// A metadata operand.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum Md {
    /// `!"text"`.
    Str(String),
    /// A module-level value (a constant, global or function) as metadata: `i32 7`.
    Val(Value),
    /// `!{…}`.
    Node(MdNode),
}

/// `!{…}`. Structurally equal nodes are one node, as LLVM uniques them.
#[derive(Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct MdNode {
    pub ops: Vec<Md>,
}

/// `!name = !{…}`.
#[derive(Clone, Debug)]
pub struct NamedMd {
    pub name: String,
    pub nodes: Vec<MdNode>,
}

/// A typed-pointer LLVM module.
#[derive(Clone, Debug, Default)]
pub struct Module {
    pub triple: String,
    pub datalayout: String,
    /// The identification block's producer string.
    pub producer: String,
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

    pub fn ptr(&mut self, elem: TypeId, space: u32) -> TypeId {
        self.ty(Type::Ptr { elem, space })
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
            Type::Ptr { .. } => 8,
            Type::Vector { .. } => self.align_of(id),
            Type::Array { n, elem } => n * self.size_of(*elem),
            Type::Struct { fields, .. } => {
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
            Type::Struct { fields, .. } => fields.iter().map(|&f| self.align_of(f)).max().unwrap_or(1),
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
                        Value::Global(g) => keep_g[g.0 as usize] = true,
                        Value::Func(c) => stack.push(c),
                        _ => {}
                    }
                }
            }
        }
        let mut fmap = alloc::vec![None; self.funcs.len()];
        let mut gmap = alloc::vec![None; self.globals.len()];
        let mut out = Module {
            triple: self.triple.clone(),
            datalayout: self.datalayout.clone(),
            producer: self.producer.clone(),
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
