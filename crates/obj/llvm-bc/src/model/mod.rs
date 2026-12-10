//! The in-memory typed-pointer (and opaque-pointer) LLVM module model.

mod module;

pub use self::module::Module;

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
    /// Opaque pointer: `ptr` (space 0) or `ptr addrspace(space)`.
    OpaquePtr(u32),
    /// `<n x elem>`.
    Vector { n: u32, elem: TypeId },
    /// `[n x elem]`.
    Array { n: u64, elem: TypeId },
    /// A named struct (`%struct.Args`, `name` without the `%`) or, with no name, a literal one.
    Struct { name: Option<String>, fields: Vec<TypeId>, opaque: bool, packed: bool },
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
    /// Byte address of `global + offset`: `getelementptr inbounds ([N x i8], [N x i8] addrspace(S)* @g, i64 0, i64 offset)`.
    GlobalAddr { global: GlobalId, offset: i64 },
    /// Bitcast of a function's address to `i8*` (or `ptr`).
    FuncAddr(FuncId),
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

