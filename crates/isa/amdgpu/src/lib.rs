#![no_std]
#![doc = include_str!("../README.md")]

extern crate alloc;

pub mod encode;
mod gfx11_ops;
mod gfx12_ops;
mod gfx942_ops;
pub mod inst;
pub mod op;
pub mod operand;
pub mod parse;
pub mod print;

pub use encode::{encode, EncodeError};
pub use inst::{Inst, Mods, MAX_OPS};
pub use op::{Arch, Fmt, Op, OpDesc};
pub use operand::{code, Operand};
pub use parse::{parse_inst, parse_inst_for, ParseError};

#[cfg(test)]
mod tests;
