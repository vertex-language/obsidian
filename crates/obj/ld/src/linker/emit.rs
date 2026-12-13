//! Static, dynamic, PIE, and shared-library final executable emission across ELF, Mach-O, and PE.

use alloc::string::String;
use alloc::vec::Vec;
use obsidian_coff::{emit_dll_pe, emit_dynamic_executable_pe, emit_executable_pe};
use obsidian_elf::{
    emit_dynamic_executable_elf_with_rpaths, emit_executable_elf,
    emit_pie_executable_elf_with_rpaths, emit_shared_elf_with_rpaths,
};
use obsidian_ir::ObjFormat;
use obsidian_macho::{
    emit_chained_executable_macho_with_rpaths, emit_dylib_macho_with_rpaths,
    emit_dynamic_executable_macho_with_rpaths, emit_executable_macho,
};
use obsidian_obj::{Artifact, SectionId};

use super::{merge_artifacts, DynamicLib, LinkError};

/// Merges `artifacts`, resolves all cross-module symbols and relocations, and emits a
/// standalone executable binary (`ELF` `ET_EXEC` or Windows `PE32+` `.exe`) with entry point `entry_sym_name`.
pub fn link_executable(
    artifacts: &[Artifact],
    entry_sym_name: &str,
) -> Result<Vec<u8>, LinkError> {
    let merged = merge_artifacts(artifacts, true)?;

    // Verify entry point exists in `.text`:
    if !merged
        .symbols
        .iter()
        .any(|s| s.name == entry_sym_name && s.section == Some(SectionId::Text))
    {
        return Err(LinkError::MissingEntryPoint(String::from(entry_sym_name)));
    }

    match merged.target.obj_format {
        ObjFormat::Coff => {
            emit_executable_pe(&merged, entry_sym_name).ok_or(LinkError::RelocationOverflow)
        }
        ObjFormat::MachO => {
            emit_executable_macho(&merged, entry_sym_name).ok_or(LinkError::RelocationOverflow)
        }
        _ => emit_executable_elf(&merged, entry_sym_name).ok_or(LinkError::RelocationOverflow),
    }
}

/// Merges `artifacts`, resolves cross-module symbols internally, and emits a dynamically linked
/// standalone executable (`ELF` with `PT_INTERP`+`PT_DYNAMIC`+`.plt`/`.got`, `Mach-O` with
/// `__stubs`+`__got`+`LC_DYLD_INFO_ONLY` bind opcodes, or Windows `PE32+` with `.idata` IAT/ILT)
/// binding remaining external imports against `libs`.
pub fn link_dynamic_executable(
    artifacts: &[Artifact],
    entry_sym_name: &str,
    libs: &[DynamicLib],
) -> Result<Vec<u8>, LinkError> {
    link_dynamic_executable_with_rpaths(artifacts, entry_sym_name, libs, &[])
}

/// Same as [`link_dynamic_executable`], additionally embedding runtime library search paths
/// (`DT_RUNPATH` on ELF, `LC_RPATH` on Mach-O) when `rpaths` is non-empty.
pub fn link_dynamic_executable_with_rpaths(
    artifacts: &[Artifact],
    entry_sym_name: &str,
    libs: &[DynamicLib],
    rpaths: &[&str],
) -> Result<Vec<u8>, LinkError> {
    let merged = merge_artifacts(artifacts, false)?;

    // Verify entry point exists in `.text`:
    if !merged
        .symbols
        .iter()
        .any(|s| s.name == entry_sym_name && s.section == Some(SectionId::Text))
    {
        return Err(LinkError::MissingEntryPoint(String::from(entry_sym_name)));
    }

    // Verify every referenced external symbol is covered by at least one `DynamicLib`:
    for rel in &merged.relocs {
        let sym = &merged.symbols[rel.sym.index()];
        // On Windows the image writer defines `_tls_index` itself.
        let linker_defined = merged.target.obj_format == ObjFormat::Coff && sym.name == "_tls_index";
        if sym.section.is_none() && !linker_defined {
            let covered = libs
                .iter()
                .any(|lib| lib.symbols.is_empty() || lib.symbols.iter().any(|s| s == &sym.name));
            if !covered {
                return Err(LinkError::UndefinedSymbol(sym.name.clone()));
            }
        }
    }

    let sym_slices: Vec<Vec<&str>> = libs
        .iter()
        .map(|l| l.symbols.iter().map(|s| s.as_str()).collect())
        .collect();
    let names = load_names(libs, merged.target.obj_format, rpaths);
    let lib_specs: Vec<(&str, &[&str])> = names
        .iter()
        .zip(sym_slices.iter())
        .map(|(n, syms)| (n.as_str(), syms.as_slice()))
        .collect();

    match merged.target.obj_format {
        ObjFormat::Coff => emit_dynamic_executable_pe(&merged, entry_sym_name, &lib_specs)
            .ok_or(LinkError::RelocationOverflow),
        ObjFormat::MachO => {
            emit_dynamic_executable_macho_with_rpaths(&merged, entry_sym_name, &lib_specs, rpaths)
                .ok_or(LinkError::RelocationOverflow)
        }
        _ => emit_dynamic_executable_elf_with_rpaths(&merged, entry_sym_name, &lib_specs, rpaths)
            .ok_or(LinkError::RelocationOverflow),
    }
}

/// Merges `artifacts`, resolves cross-module symbols internally, and emits a shared library:
/// - **ELF**: `.so` (`ET_DYN`, `DT_SONAME`, `.dynsym`/`.dynstr`/`.hash` exports, `.rela.dyn` `GLOB_DAT`+`RELATIVE`)
/// - **Mach-O**: `.dylib` (`MH_DYLIB`, `LC_ID_DYLIB`, Export Trie, `__stubs`/`__got`, `LC_DYLD_INFO_ONLY`)
/// - **COFF/PE32+**: `.dll` (`IMAGE_FILE_DLL`, `.edata` Export Directory Table, optional `.idata`)
///
/// `lib_name` sets the library's identity (`DT_SONAME` on ELF, `LC_ID_DYLIB` install name on Mach-O,
/// or `IMAGE_EXPORT_DIRECTORY.Name` on Windows DLL).
pub fn link_shared_library(
    artifacts: &[Artifact],
    lib_name: &str,
    libs: &[DynamicLib],
) -> Result<Vec<u8>, LinkError> {
    link_shared_library_with_rpaths(artifacts, lib_name, libs, &[])
}

/// Same as [`link_shared_library`], additionally embedding runtime library search paths
/// (`DT_RUNPATH` on ELF, `LC_RPATH` on Mach-O) when `rpaths` is non-empty.
pub fn link_shared_library_with_rpaths(
    artifacts: &[Artifact],
    lib_name: &str,
    libs: &[DynamicLib],
    rpaths: &[&str],
) -> Result<Vec<u8>, LinkError> {
    let merged = merge_artifacts(artifacts, false)?;

    for rel in &merged.relocs {
        let sym = &merged.symbols[rel.sym.index()];
        // On Windows the image writer defines `_tls_index` itself.
        let linker_defined = merged.target.obj_format == ObjFormat::Coff && sym.name == "_tls_index";
        if sym.section.is_none() && !linker_defined {
            let covered = libs
                .iter()
                .any(|lib| lib.symbols.is_empty() || lib.symbols.iter().any(|s| s == &sym.name));
            if !covered {
                return Err(LinkError::UndefinedSymbol(sym.name.clone()));
            }
        }
    }

    let sym_slices: Vec<Vec<&str>> = libs
        .iter()
        .map(|l| l.symbols.iter().map(|s| s.as_str()).collect())
        .collect();
    let names = load_names(libs, merged.target.obj_format, rpaths);
    let lib_specs: Vec<(&str, &[&str])> = names
        .iter()
        .zip(sym_slices.iter())
        .map(|(n, syms)| (n.as_str(), syms.as_slice()))
        .collect();

    match merged.target.obj_format {
        ObjFormat::Coff => {
            emit_dll_pe(&merged, lib_name, &lib_specs).ok_or(LinkError::RelocationOverflow)
        }
        ObjFormat::MachO => {
            emit_dylib_macho_with_rpaths(&merged, lib_name, &lib_specs, rpaths)
                .ok_or(LinkError::RelocationOverflow)
        }
        _ => emit_shared_elf_with_rpaths(&merged, lib_name, &lib_specs, rpaths)
            .ok_or(LinkError::RelocationOverflow),
    }
}

/// Merges `artifacts`, resolves cross-module symbols internally, and emits a Position-Independent
/// Executable (PIE):
/// - **ELF**: `ET_DYN` with `PT_INTERP`, `e_entry`, and `DT_FLAGS_1 = DF_1_PIE`
/// - **Mach-O**: `MH_EXECUTE | MH_PIE` using modern `LC_DYLD_CHAINED_FIXUPS` + `LC_DYLD_EXPORTS_TRIE`
/// - **COFF/PE32+**: PE32+ `.exe` with `DYNAMIC_BASE | HIGH_ENTROPY_VA` ASLR flags
pub fn link_pie_executable(
    artifacts: &[Artifact],
    entry_sym_name: &str,
    libs: &[DynamicLib],
) -> Result<Vec<u8>, LinkError> {
    link_pie_executable_with_rpaths(artifacts, entry_sym_name, libs, &[])
}

/// Same as [`link_pie_executable`], additionally embedding runtime library search paths
/// (`DT_RUNPATH` on ELF, `LC_RPATH` on Mach-O) when `rpaths` is non-empty.
pub fn link_pie_executable_with_rpaths(
    artifacts: &[Artifact],
    entry_sym_name: &str,
    libs: &[DynamicLib],
    rpaths: &[&str],
) -> Result<Vec<u8>, LinkError> {
    let merged = merge_artifacts(artifacts, false)?;

    if !merged
        .symbols
        .iter()
        .any(|s| s.name == entry_sym_name && s.section == Some(SectionId::Text))
    {
        return Err(LinkError::MissingEntryPoint(String::from(entry_sym_name)));
    }

    for rel in &merged.relocs {
        let sym = &merged.symbols[rel.sym.index()];
        // On Windows the image writer defines `_tls_index` itself.
        let linker_defined = merged.target.obj_format == ObjFormat::Coff && sym.name == "_tls_index";
        if sym.section.is_none() && !linker_defined {
            let covered = libs
                .iter()
                .any(|lib| lib.symbols.is_empty() || lib.symbols.iter().any(|s| s == &sym.name));
            if !covered {
                return Err(LinkError::UndefinedSymbol(sym.name.clone()));
            }
        }
    }

    let sym_slices: Vec<Vec<&str>> = libs
        .iter()
        .map(|l| l.symbols.iter().map(|s| s.as_str()).collect())
        .collect();
    let names = load_names(libs, merged.target.obj_format, rpaths);
    let lib_specs: Vec<(&str, &[&str])> = names
        .iter()
        .zip(sym_slices.iter())
        .map(|(n, syms)| (n.as_str(), syms.as_slice()))
        .collect();

    match merged.target.obj_format {
        ObjFormat::Coff => emit_dynamic_executable_pe(&merged, entry_sym_name, &lib_specs)
            .ok_or(LinkError::RelocationOverflow),
        ObjFormat::MachO => {
            emit_chained_executable_macho_with_rpaths(&merged, entry_sym_name, &lib_specs, rpaths)
                .ok_or(LinkError::RelocationOverflow)
        }
        _ => emit_pie_executable_elf_with_rpaths(&merged, entry_sym_name, &lib_specs, rpaths)
            .ok_or(LinkError::RelocationOverflow),
    }
}

/// The names to record for `libs`. dyld searches `LC_RPATH` only for names
/// that start with `@rpath/`, while ELF searches `DT_RUNPATH` for any bare
/// `DT_NEEDED` name: so when there are rpaths, a bare name (no `/`) becomes
/// `@rpath/<name>` on Mach-O, and both formats find the library the same way.
fn load_names(libs: &[DynamicLib], format: ObjFormat, rpaths: &[&str]) -> Vec<String> {
    libs.iter()
        .map(|l| {
            if format == ObjFormat::MachO && !rpaths.is_empty() && !l.name.contains('/') {
                alloc::format!("@rpath/{}", l.name)
            } else {
                l.name.clone()
            }
        })
        .collect()
}
