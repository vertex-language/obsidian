#![no_std]
#![doc = include_str!("../README.md")]

extern crate alloc;

pub mod bitcode;
pub mod fmt;
pub mod func;
pub mod intrinsics;
pub mod meta;
pub mod module;
pub mod node;
pub mod opcode;
pub mod parse;
pub mod target;
pub mod types;
pub mod verify;

pub use crate::bitcode::{
    decode_bitcode, encode_bitcode, BitcodeError, BITCODE_MAGIC, BITCODE_VERSION,
};
pub use crate::func::Function;
pub use crate::meta::{
    Access, ArgExt, BranchHint, FnAttrs, InlineAttr, InterpMode, KernelAttrs, KernelParam,
    KernelParamKind, MemSpace, OptAttr, ParamAttr, ShaderStage, SourceLoc, StageOutput,
    StageOutputKind, SymAttrs,
};
pub use crate::module::{ConstDef, DataReloc, ExternFn, GlobalDef, Module, SymKind, TlsDef};
pub use crate::node::{
    AsmOperand, AsmOptions, AsmRegSpec, Block, BlockData, BrIfTarget, BrTableData,
    CallUnwindTarget, InlineAsmData, InstFlags, InstNode, Sym, Value,
};
pub use crate::opcode::{
    AtomicRmwOp, FloatCC, GpuOp, IntCC, LoadExtKind, MathOp, MemOrder, Opcode, TrapReason,
};
pub use crate::parse::{
    parse_air_triple, parse_amdgpu_triple, parse_module, parse_nvptx_triple, ParseError,
};
pub use crate::target::{
    AArch64Features, Abi, AmdGpuFamily, AmdGpuFeatures, AmdGpuProc, Arch, Endian, ObjFormat, Os,
    AMDGPU_PROCS,
    Target, TlsModel, X86Features,
};
pub use crate::types::{
    bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits, CallConv, Linkage,
    SimdLane, Type, Visibility,
};
pub use crate::verify::{
    verify_function, verify_function_with_options, verify_module, verify_module_with_options,
    VerifyError, VerifyOptions,
};

/// Namespace alias `obsidian_ir::ir` so callers can write `use obsidian_ir::ir;`
/// (`ir::Module`, `ir::Function`, `ir::Block`, `ir::Value`, `ir::Type`, `ir::Opcode`).
pub mod ir {
    pub use crate::{
        decode_bitcode, encode_bitcode, parse_module, verify_function,
        verify_function_with_options, verify_module, verify_module_with_options, Abi, Access, Arch,
        GpuOp, InterpMode, KernelAttrs, KernelParam, KernelParamKind, MathOp, MemSpace, ShaderStage,
        StageOutput, StageOutputKind,
        ArgExt, AsmOperand, AsmOptions, AsmRegSpec, AtomicRmwOp, BitcodeError, Block, BlockData,
        BranchHint, BrIfTarget, BrTableData, CallConv, ConstDef, DataReloc, Endian, ExternFn,
        FloatCC, FnAttrs, Function, GlobalDef, InlineAsmData, InlineAttr, InstFlags, InstNode,
        IntCC, Linkage, LoadExtKind, MemOrder, Module, ObjFormat, Opcode, OptAttr, Os, ParamAttr,
        ParseError, SimdLane, SourceLoc, Sym, SymAttrs, SymKind, Target, TlsDef, TlsModel,
        TrapReason, Type, Value, VerifyError, VerifyOptions, Visibility, BITCODE_MAGIC,
        BITCODE_VERSION,
    };
}

#[cfg(test)]
mod tests;
