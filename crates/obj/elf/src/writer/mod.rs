//! From-scratch ELF64 relocatable object (`.o` `ET_REL`) and standalone executable (`ET_EXEC`) serializer.

use alloc::vec;
use alloc::vec::Vec;
use obsidian_ir::Linkage;
use obsidian_obj::{Artifact, SectionId, SymbolKind};
use crate::defs::*;

/// Helper byte-buffer writer that respects target endianness (`Little` vs `Big`).
struct EndianBuf {
    buf: Vec<u8>,
    big_endian: bool,
}

impl EndianBuf {
    fn new(capacity: usize, big_endian: bool) -> Self {
        Self {
            buf: Vec::with_capacity(capacity),
            big_endian,
        }
    }

    #[inline]
    fn push_u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    #[inline]
    fn push_u16(&mut self, v: u16) {
        let b = if self.big_endian { v.to_be_bytes() } else { v.to_le_bytes() };
        self.buf.extend_from_slice(&b);
    }

    #[inline]
    fn push_u32(&mut self, v: u32) {
        let b = if self.big_endian { v.to_be_bytes() } else { v.to_le_bytes() };
        self.buf.extend_from_slice(&b);
    }

    #[inline]
    fn push_u64(&mut self, v: u64) {
        let b = if self.big_endian { v.to_be_bytes() } else { v.to_le_bytes() };
        self.buf.extend_from_slice(&b);
    }

    #[inline]
    fn push_bytes(&mut self, slice: &[u8]) {
        self.buf.extend_from_slice(slice);
    }

    #[inline]
    fn align_to(&mut self, align: usize) {
        if align > 1 {
            let rem = self.buf.len() % align;
            if rem != 0 {
                self.buf.resize(self.buf.len() + (align - rem), 0);
            }
        }
    }
}

mod executable;
mod object;
mod shared;

pub use executable::{
    emit_dynamic_executable_elf, emit_dynamic_executable_elf_with_rpaths, emit_executable_elf,
};
pub use object::{emit_relocatable_elf, read_relocatable_elf};
pub use shared::{
    emit_pie_executable_elf, emit_pie_executable_elf_with_rpaths, emit_shared_elf,
    emit_shared_elf_with_rpaths,
};

#[allow(clippy::too_many_arguments)]
fn write_shdr64(
    out: &mut EndianBuf,
    sh_name: u32,
    sh_type: u32,
    sh_flags: u64,
    sh_addr: u64,
    sh_offset: u64,
    sh_size: u64,
    sh_link: u32,
    sh_info: u32,
    sh_addralign: u64,
    sh_entsize: u64,
) {
    out.push_u32(sh_name);
    out.push_u32(sh_type);
    out.push_u64(sh_flags);
    out.push_u64(sh_addr);
    out.push_u64(sh_offset);
    out.push_u64(sh_size);
    out.push_u32(sh_link);
    out.push_u32(sh_info);
    out.push_u64(sh_addralign);
    out.push_u64(sh_entsize);
}

#[allow(clippy::too_many_arguments)]
fn write_phdr64(
    out: &mut EndianBuf,
    p_type: u32,
    p_flags: u32,
    p_offset: u64,
    p_vaddr: u64,
    p_paddr: u64,
    p_filesz: u64,
    p_memsz: u64,
    p_align: u64,
) {
    out.push_u32(p_type);
    out.push_u32(p_flags);
    out.push_u64(p_offset);
    out.push_u64(p_vaddr);
    out.push_u64(p_paddr);
    out.push_u64(p_filesz);
    out.push_u64(p_memsz);
    out.push_u64(p_align);
}

fn push_cstr(strtab: &mut Vec<u8>, s: &str) -> u32 {
    let off = strtab.len() as u32;
    strtab.extend_from_slice(s.as_bytes());
    strtab.push(0);
    off
}

const fn map_sym_type(kind: SymbolKind) -> u8 {
    match kind {
        SymbolKind::Function => STT_FUNC,
        SymbolKind::Data     => STT_OBJECT,
        SymbolKind::Tls      => STT_TLS,
        SymbolKind::Extern   => STT_NOTYPE,
    }
}

const fn align_up_u64(val: u64, align: u64) -> u64 {
    if align <= 1 {
        val
    } else {
        (val + align - 1) & !(align - 1)
    }
}
