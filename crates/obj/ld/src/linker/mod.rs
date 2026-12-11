//! Multi-artifact section merging, cross-module symbol resolution, GC/stripping, and linking.

mod emit;
mod gc_strip;
mod merge;

use alloc::string::String;
use alloc::vec::Vec;
use obsidian_coff::{emit_relocatable_coff, read_relocatable_coff};
use obsidian_elf::{emit_relocatable_elf, read_relocatable_elf};
use obsidian_ir::ObjFormat;
use obsidian_macho::{emit_relocatable_macho, read_relocatable_macho};
use obsidian_obj::Artifact;
use obsidian_wasm_bin::emit_relocatable_wasm;

pub use self::emit::{
    link_dynamic_executable, link_dynamic_executable_with_rpaths, link_executable,
    link_pie_executable, link_pie_executable_with_rpaths, link_shared_library,
    link_shared_library_with_rpaths,
};
pub use self::gc_strip::{gc_unused_symbols, strip_artifact, StripMode};
pub use self::merge::{link_with_archives, merge_artifacts};

///
/// - `name`: Shared library path or soname (e.g., `"/usr/lib/libSystem.B.dylib"`, `"libc.so.6"`, `"kernel32.dll"`).
/// - `symbols`: Explicit symbol names imported from this library. If empty, this library acts as a
///   wildcard fallback for any remaining unresolved `Extern` symbols.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DynamicLib {
    pub name: String,
    pub symbols: Vec<String>,
}

impl DynamicLib {
    /// Creates a shared library entry with an explicit list of imported symbol names.
    pub fn with_symbols(name: &str, symbols: &[&str]) -> Self {
        Self {
            name: String::from(name),
            symbols: symbols.iter().map(|&s| String::from(s)).collect(),
        }
    }

    /// Creates a wildcard shared library entry that resolves any otherwise-unclaimed `Extern` symbols.
    pub fn wildcard(name: &str) -> Self {
        Self {
            name: String::from(name),
            symbols: Vec::new(),
        }
    }
}

/// Errors returned by [`merge_artifacts`] and [`link_executable`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LinkError {
    /// No input artifacts were provided.
    EmptyArtifacts,
    /// Input artifacts have mismatched target architectures or endianness.
    TargetMismatch,
    /// Two artifacts exported a global symbol with the same name.
    DuplicateSymbol(String),
    /// An imported `Extern` symbol was not defined by any input artifact.
    UndefinedSymbol(String),
    /// The requested entry point symbol (e.g., `"_start"` or `"main"`) was not found in `.text`.
    MissingEntryPoint(String),
    /// A relocation displacement exceeded the hardware bitfield range.
    RelocationOverflow,
    /// A reference to this symbol doesn't fit its instruction's field.
    Overflow(String),
    /// Something the image writer doesn't do yet.
    Unsupported(String),
}

/// Links `artifacts` into a Mach-O executable as `opts` describes: merges
/// them, then writes the image with [`obsidian_macho::emit_macho_image`].
/// Symbols left undefined after merging are imports from `opts.dylibs`.
pub fn link_macho_executable(
    artifacts: &[Artifact],
    opts: &obsidian_macho::ImageOptions<'_>,
) -> Result<Vec<u8>, LinkError> {
    let merged;
    let art = if artifacts.len() == 1 {
        &artifacts[0]
    } else {
        merged = merge_artifacts(artifacts, false)?;
        &merged
    };
    obsidian_macho::emit_macho_image(art, opts).map_err(|e| match e {
        obsidian_macho::ImageError::Undefined(s) => LinkError::UndefinedSymbol(s),
        obsidian_macho::ImageError::NoEntry(s) => LinkError::MissingEntryPoint(s),
        obsidian_macho::ImageError::Overflow(s) => LinkError::Overflow(s),
        obsidian_macho::ImageError::Unsupported(s) => LinkError::Unsupported(s),
    })
}

/// Emits a relocatable object file (`.o` / `.obj`) for `art` by dispatching to
/// `obsidian-elf`, `obsidian-macho`, or `obsidian-coff` according to `art.target.obj_format`.
pub fn emit_relocatable_object(art: &Artifact) -> Vec<u8> {
    match art.target.obj_format {
        ObjFormat::MachO => emit_relocatable_macho(art),
        ObjFormat::Coff  => emit_relocatable_coff(art),
        ObjFormat::Wasm  => emit_relocatable_wasm(art),
        _                => emit_relocatable_elf(art),
    }
}

/// Parses a serialized relocatable object file (`.o` or `.obj`) back into an [`Artifact`]
/// by inspecting its format magic (`ELF64`, `Mach-O 64`, or `COFF`).
pub fn read_relocatable_object(bytes: &[u8]) -> Option<Artifact> {
    if bytes.len() >= 4 && &bytes[0..4] == b"\x7FELF" {
        read_relocatable_elf(bytes)
    } else if bytes.len() >= 4
        && u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) == 0xFEED_FACF
    {
        read_relocatable_macho(bytes)
    } else if bytes.len() >= 20 {
        let machine = u16::from_le_bytes([bytes[0], bytes[1]]);
        if machine == 0x8664 || machine == 0xAA64 {
            read_relocatable_coff(bytes)
        } else {
            None
        }
    } else {
        None
    }
}

pub(super) fn align_vec(buf: &mut Vec<u8>, align: usize, pad_byte: u8) {
    if align > 1 {
        let rem = buf.len() % align;
        if rem != 0 {
            buf.resize(buf.len() + (align - rem), pad_byte);
        }
    }
}
