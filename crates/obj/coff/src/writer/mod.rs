//! From-scratch Windows/UEFI COFF relocatable object (`.obj`) and PE32+ executable (`.exe`) serializer.

use alloc::vec;
use alloc::vec::Vec;
use obsidian_ir::Linkage;
use obsidian_obj::{Artifact, SectionId, SymbolKind};
use crate::defs::*;

mod dll;
mod executable;
mod object;

pub use dll::emit_dll_pe;
pub use executable::{emit_dynamic_executable_pe, emit_executable_pe};
pub use object::{emit_relocatable_coff, read_relocatable_coff};

#[allow(clippy::too_many_arguments)]
fn write_coff_shdr(
    out: &mut Vec<u8>,
    name: &str,
    virtual_size: u32,
    virtual_addr: u32,
    raw_data_size: u32,
    ptr_raw_data: u32,
    ptr_relocs: u32,
    num_relocs: u16,
    characteristics: u32,
) {
    let mut name8 = [0u8; 8];
    let bytes = name.as_bytes();
    let len = bytes.len().min(8);
    name8[..len].copy_from_slice(&bytes[..len]);
    out.extend_from_slice(&name8);
    push_u32(out, virtual_size);
    push_u32(out, virtual_addr);
    push_u32(out, raw_data_size);
    push_u32(out, ptr_raw_data);
    push_u32(out, ptr_relocs);
    push_u32(out, 0); // PointerToLinenumbers
    push_u16(out, num_relocs);
    push_u16(out, 0); // NumberOfLinenumbers
    push_u32(out, characteristics);
}

#[inline]
fn push_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn align_vec(buf: &mut Vec<u8>, align: usize) {
    let rem = buf.len() % align;
    if rem != 0 {
        buf.resize(buf.len() + (align - rem), 0);
    }
}

const fn align_up_u32(val: u32, align: u32) -> u32 {
    if align <= 1 {
        val
    } else {
        (val + align - 1) & !(align - 1)
    }
}
