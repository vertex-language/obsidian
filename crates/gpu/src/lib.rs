//! Analyses shared by Obsidian's GPU backends (`codegen-air`, `codegen-nvptx`).
//!
//! Everything here reads IR and knows no target: no address-space numbers, no file
//! formats. A backend turns the results into its own spelling.
//!
//! - [`reachable`]: the kernels and every function they can reach.
//! - [`infer_spaces`]: the memory space of every pointer.
//! - [`reflect`]: what a host needs to launch each kernel.

#![no_std]

extern crate alloc;

mod reach;
mod reflect;
mod spaces;

#[cfg(test)]
mod tests;

use alloc::string::String;
use core::fmt;

pub use crate::reach::{data_relocs, reachable, Reach};
pub use crate::reflect::{reflect, KernelReflection, ParamKind, ParamReflection};
pub use crate::spaces::{incoming, infer_spaces, sym_space, Conflict, Spaces, SymSpace};

/// An analysis found something the GPU targets cannot express.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GpuError {
    /// The function it was found in, if any.
    pub func: Option<String>,
    pub msg: String,
}

impl GpuError {
    pub fn new(msg: impl Into<String>) -> Self {
        Self { func: None, msg: msg.into() }
    }

    pub fn in_func(func: &str, msg: impl Into<String>) -> Self {
        Self { func: Some(String::from(func)), msg: msg.into() }
    }
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.func {
            Some(func) => write!(f, "in @{func}: {}", self.msg),
            None => f.write_str(&self.msg),
        }
    }
}
