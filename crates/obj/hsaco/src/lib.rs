#![no_std]

//! Obsidian `#![no_std]` AMD GPU code object writer (`obsidian-hsaco`).
//!
//! A code object (`.hsaco`) is what `hipModuleLoadData` loads: an ELF64 shared object for
//! `EM_AMDGPU` holding the kernels' machine code in `.text`, a 64-byte [kernel
//! descriptor](descriptor::KernelDescriptor) per kernel in `.rodata` (symbol `name.kd`), and
//! an `NT_AMDGPU_METADATA` note in MessagePack that tells the runtime each kernel's
//! arguments and resource use.
//!
//! `llc` writes a relocatable object and `ld.lld -shared` links it; [`write()`] produces the
//! linked file directly, in `lld`'s layout. The text is
//! already position independent: code reaches its constant data with `s_getpc_b64`, and the
//! distances are known here ([`Fixup`]), so no dynamic relocations are needed.

extern crate alloc;

pub mod descriptor;
mod elf;
pub mod metadata;
pub mod msgpack;

#[cfg(test)]
mod tests;

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use obsidian_ir::{AmdGpuFeatures, AmdGpuProc, Arch, Target};

pub use crate::descriptor::{KernelConfig, KernelDescriptor, UserSgprs, code_end_padding, init16_user_sgpr_count};
pub use crate::metadata::{AddressSpace, HiddenArgs, KernelArg, KernelMeta, ValueKind, hidden_args, target_id};

/// One kernel: where its code starts in [`CodeObject::text`], its descriptor and its
/// metadata. The symbols are `meta.name` (the entry) and `meta.name.kd` (the descriptor).
#[derive(Clone, Debug)]
pub struct Kernel {
    /// Offset of the first instruction in `text`; a multiple of 256.
    pub entry: u32,
    /// Bytes of code from `entry`, for the symbol's size.
    pub code_size: u32,
    /// The descriptor; its entry offset is filled in by [`write()`].
    pub descriptor: KernelDescriptor,
    pub meta: KernelMeta,
}

/// Everything [`write()`] needs.
#[derive(Clone, Debug)]
pub struct CodeObject {
    /// An `amdgpu` target; its processor, features and code object version go in the header
    /// and the note.
    pub target: Target,
    /// All the machine code, kernels at their `entry` offsets. [`write()`] appends the
    /// end-of-code padding LLVM appends.
    pub text: Vec<u8>,
    pub kernels: Vec<Kernel>,
    /// Constant data, placed in `.rodata` after the descriptors at an address that is a
    /// multiple of 64.
    pub data: Vec<u8>,
    /// Where `text` refers to `data`.
    pub fixups: Vec<Fixup>,
}

/// A 32-bit literal in the text that holds half of the distance from the instruction after an
/// `s_getpc_b64` to a byte of [`CodeObject::data`]: what `symbol@rel32@lo+4` and
/// `symbol@rel32@hi+12` are on the `s_add_u32` and `s_addc_u32` behind one.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Fixup {
    /// Offset of the literal in `text`.
    pub at: u32,
    /// Offset in `text` of the address `s_getpc_b64` gives.
    pub pc: u32,
    /// Offset in `data` of the byte referred to.
    pub data: u32,
    /// The high half of the distance, not the low one.
    pub hi: bool,
}

/// Why a code object could not be written.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Error {
    /// The target is not `amdgpu`, or names no known processor.
    NotAmdGpu,
    /// Code object v5 and v6 only.
    CodeObjectVersion(u8),
    /// A kernel's entry is not 256-byte aligned, or its code runs past `text`.
    BadEntry(String),
    /// A fixup outside `text`, or to a place past the end of `data`.
    BadFixup(u32),
    DuplicateSymbol(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::NotAmdGpu => f.write_str("not an amdgpu target with a known processor"),
            Error::CodeObjectVersion(v) => write!(f, "code object version {v} is not supported (5 or 6)"),
            Error::BadEntry(k) => write!(f, "kernel `{k}`: entry not 256-byte aligned or past the end of .text"),
            Error::BadFixup(at) => write!(f, "fixup at {at:#x} is outside .text or refers past the end of the data"),
            Error::DuplicateSymbol(s) => write!(f, "symbol `{s}` defined twice"),
        }
    }
}

/// `e_flags`: the processor's `EF_AMDGPU_MACH`, the xnack and sramecc settings (`any`
/// unless the target fixes them, absent when the processor lacks them), and for generic
/// processors the generic version in bits 24–31.
pub fn e_flags(proc: AmdGpuProc, features: u64) -> u32 {
    let mut f = proc.mach as u32;
    if proc.has(AmdGpuProc::XNACK) {
        f |= if features & AmdGpuFeatures::XNACK_ON != 0 {
            0x300
        } else if features & AmdGpuFeatures::XNACK_OFF != 0 {
            0x200
        } else {
            0x100
        };
    }
    if proc.has(AmdGpuProc::SRAMECC) {
        f |= if features & AmdGpuFeatures::SRAMECC_ON != 0 {
            0xc00
        } else if features & AmdGpuFeatures::SRAMECC_OFF != 0 {
            0x800
        } else {
            0x400
        };
    }
    f | (proc.generic_version() as u32) << 24
}

/// The `.note` section: one `NT_AMDGPU_METADATA` note, owner `AMDGPU`.
pub fn metadata_note(target: Target, proc: AmdGpuProc, kernels: &[KernelMeta]) -> Vec<u8> {
    let mut desc = Vec::new();
    metadata::document(target, proc, kernels).encode(&mut desc);
    let mut out = Vec::with_capacity(20 + desc.len() + 3);
    out.extend_from_slice(&7u32.to_le_bytes());
    out.extend_from_slice(&(desc.len() as u32).to_le_bytes());
    out.extend_from_slice(&elf::NT_AMDGPU_METADATA.to_le_bytes());
    out.extend_from_slice(b"AMDGPU\0\0");
    out.extend_from_slice(&desc);
    out.resize(out.len().next_multiple_of(4), 0);
    out
}

/// Writes the loadable code object.
pub fn write(obj: &CodeObject) -> Result<Vec<u8>, Error> {
    let t = obj.target;
    if t.arch != Arch::AmdGpu {
        return Err(Error::NotAmdGpu);
    }
    let proc = t.amdgpu_proc().ok_or(Error::NotAmdGpu)?;
    let co = t.os_version.0;
    if !(5..=6).contains(&co) {
        return Err(Error::CodeObjectVersion(co));
    }
    for k in &obj.kernels {
        if k.entry % 256 != 0 || k.entry as usize + k.code_size as usize > obj.text.len() {
            return Err(Error::BadEntry(k.meta.name.clone()));
        }
    }
    if let Some(x) = obj.fixups.iter().find(|x| x.at as usize + 4 > obj.text.len() || x.pc as usize > obj.text.len() || x.data as usize > obj.data.len()) {
        return Err(Error::BadFixup(x.at));
    }
    let metas: Vec<KernelMeta> = obj.kernels.iter().map(|k| k.meta.clone()).collect();
    let note = metadata_note(t, proc, &metas);
    let mut text = obj.text.clone();
    if !obj.kernels.is_empty() {
        text.extend_from_slice(&code_end_padding(proc.family, text.len()));
    }
    let abi_version = if co >= 6 { 4 } else { 3 };
    elf::write(obj, &note, &text, e_flags(proc, t.features), abi_version)
}
