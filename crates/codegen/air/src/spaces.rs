//! AIR's address spaces, over the shared inference in `obsidian-gpu`.
//!
//! AIR has no generic pointers, so inference runs with [`Conflict::Error`]: a pointer that may
//! point into two spaces is an error. A pointer nothing constrains is a device pointer.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use obsidian_gpu::{Conflict, Reach, SymSpace};
use obsidian_ir::{MemSpace, Module, Sym, Value};

use crate::AirError;

pub const THREAD: u32 = 0;
pub const DEVICE: u32 = 1;
pub const CONSTANT: u32 = 2;
pub const GROUP: u32 = 3;

/// AIR's number for an IR memory space.
pub fn air_space(s: MemSpace) -> u32 {
    match s {
        MemSpace::Generic | MemSpace::Device => DEVICE,
        MemSpace::Const => CONSTANT,
        MemSpace::Group => GROUP,
        MemSpace::Private => THREAD,
    }
}

pub fn space_name(s: u32) -> &'static str {
    match s {
        THREAD => "thread",
        DEVICE => "device",
        CONSTANT => "constant",
        GROUP => "group",
        _ => "?",
    }
}

/// The AIR space of every pointer.
pub struct Spaces {
    inner: obsidian_gpu::Spaces,
    pub ret: Vec<Option<u32>>,
}

impl Spaces {
    /// The space of pointer `v` in function `f` (device if nothing constrained it).
    pub fn of(&self, f: usize, v: Value) -> u32 {
        self.inner.get(f, v).map(air_space).unwrap_or(DEVICE)
    }
}

pub fn infer(m: &Module, reach: &Reach) -> Result<Spaces, AirError> {
    let inner = obsidian_gpu::infer_spaces(m, reach, Conflict::Error).map_err(AirError::from)?;
    let ret = inner.ret.iter().map(|s| s.map(air_space)).collect();
    Ok(Spaces { inner, ret })
}

/// The space a symbol's address lives in, for the symbols AIR code can reach.
pub fn sym_space(m: &Module, sym: Sym) -> Result<u32, String> {
    let name = &m.symbols[sym.index()].0;
    match obsidian_gpu::sym_space(m, sym) {
        SymSpace::Data(MemSpace::Device) => Err(format!(
            "@{name} is a mutable global; AIR code can reach only `space(group)` globals and constants"
        )),
        SymSpace::Data(s) => Ok(air_space(s)),
        SymSpace::Function => Err(format!("@{name} is a function; AIR has no function pointers")),
        SymSpace::Tls => Err(format!("@{name} is thread-local; GPU code has no TLS")),
    }
}
