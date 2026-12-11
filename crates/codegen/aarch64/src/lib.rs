#![no_std]
#![doc = include_str!("../README.md")]

extern crate alloc;
#[cfg(feature = "parallel")]
extern crate std;

pub mod lower;

pub use crate::lower::{compile_function, compile_module, CompiledFunction};

#[cfg(test)]
mod tests;
