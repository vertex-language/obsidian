//! Target-specific intrinsic catalogs for [`Opcode::TargetIntrinsic`](crate::Opcode::TargetIntrinsic).
//!
//! Each backend defines its own namespace (e.g. `air.*`) in a submodule, registered in the
//! global static table below so text parsing, formatting, verification, and bitcode encoding
//! are target-aware without adding one-off core opcodes.

pub mod air;
pub mod nvptx;

use crate::types::Type;

/// Static metadata for a single target-specific intrinsic.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct IntrinsicDesc {
    /// Stable numeric ID stored in `InstNode::aux16`.
    pub id: u16,
    /// Fully qualified `.obs` name (e.g. `"air.read_texture_2d.f32"`).
    pub name: &'static str,
    /// Expected operand types, in order.
    pub params: &'static [Type],
    /// Return type (`Type::Void` for void intrinsics).
    pub ret: Type,
    /// Whether the intrinsic may read/write external state or synchronize threads.
    pub has_side_effects: bool,
}

/// Looks up a target intrinsic by its stable `u16` ID.
pub fn lookup_by_id(id: u16) -> Option<&'static IntrinsicDesc> {
    air::CATALOG
        .iter()
        .chain(nvptx::CATALOG.iter())
        .find(|d| d.id == id)
}

/// Looks up a target intrinsic by its `.obs` name (e.g. `"air.read_texture_2d.f32"`).
pub fn lookup_by_name(name: &str) -> Option<&'static IntrinsicDesc> {
    air::CATALOG
        .iter()
        .chain(nvptx::CATALOG.iter())
        .find(|d| d.name == name)
}
