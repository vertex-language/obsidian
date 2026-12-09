#![no_std]

//! Obsidian `#![no_std]` LLVM bitcode writer (`obsidian-llvm-bc`).
//!
//! GPU drivers that take LLVM IR read the *old* format: typed pointers
//! (`float addrspace(1)*`), as LLVM wrote it before opaque pointers. Apple's AIR is one;
//! DirectX's DXIL is another. This crate holds what those backends share and nothing
//! vendor-specific:
//!
//! - [`Module`]: an in-memory typed-pointer LLVM module (types, constants, globals,
//!   functions, attributes, named metadata), built by a backend's lowering.
//! - [`write_bitcode`]: the module as LLVM bitcode, module format version 2 (names in a
//!   string table), using only the two abbreviations the format requires, so the same
//!   module always gives the same bytes. [`wrap_darwin`] adds Apple's wrapper header.
//! - [`write_text`]: the module as `.ll`, for reading and golden tests.
//!
//! Ported from the Go `air` package (`bitcode/`, `text/`), whose output was checked against
//! Apple's toolchain.

extern crate alloc;

mod bitstream;
mod model;
mod text;
mod write;

pub use crate::model::{
    Attr, Block, BlockId, Const, ConstId, ConstKind, FuncId, Function, Global, GlobalId, Inst,
    InstId, Md, MdNode, Module, NamedMd, Op, Param, Pred, Type, TypeId, Value,
};
pub use crate::text::{format_float, write_text};
pub use crate::write::{wrap_darwin, write_bitcode};

#[cfg(test)]
mod tests;
