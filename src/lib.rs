#![no_std]
#![doc = include_str!("../README.md")]

//! Top-level `obsidian` compiler crate re-exporting `.obs` Bedrock SSA IR (`ir`),
//! calling conventions (`abi`), register allocation (`regalloc`), per-CPU code generators
//! (`codegen_x86`, `codegen_aarch64`), binary object writers (`obj`, `elf`, `macho`, `coff`, `ld`),
//! and 1:1 hardware ISA specifications (`isa`).

extern crate alloc;

pub mod asm_emit;

use alloc::vec::Vec;

pub use crate::asm_emit::{
    compile_module_to_asm, compile_module_to_asm_with_syntax, emit_assembly, AsmSyntax,
};

pub use obsidian_abi as abi;
pub use obsidian_ar as ar;
pub use obsidian_codegen_aarch64 as codegen_aarch64;
pub use obsidian_codegen_air as codegen_air;
pub use obsidian_codegen_nvptx as codegen_nvptx;
pub use obsidian_codegen_amdgpu as codegen_amdgpu;
pub use obsidian_codegen_m68k as codegen_m68k;
pub use obsidian_codegen_systemz as codegen_systemz;
pub use obsidian_codegen_x86 as codegen_x86;
pub use obsidian_coff as coff;
pub use obsidian_dwarf as dwarf;
pub use obsidian_elf as elf;
pub use obsidian_ir as ir;
#[cfg(feature = "jit")]
pub use obsidian_jit as jit;
pub use obsidian_ld as ld;
pub use obsidian_llvm_bc as llvm_bc;
pub use obsidian_macho as macho;
pub use obsidian_metallib as metallib;
pub use obsidian_hsaco as hsaco;
pub use obsidian_obj as obj;
pub use obsidian_opt as opt;
pub use obsidian_regalloc as regalloc;
#[cfg(feature = "sysroot")]
pub use obsidian_sysroot as sysroot;
pub use obsidian_wasm_bin as wasm_bin;

/// Hardware 1:1 Silicon ISA specifications.
pub mod isa {
    pub use obsidian_isa_aarch64 as aarch64;
    pub use obsidian_isa_amdgpu as amdgpu;
    pub use obsidian_isa_m68k as m68k;
    pub use obsidian_isa_systemz as systemz;
    pub use obsidian_isa_x86 as x86;
}

/// Compiles an [`ir::Module`] into a format-agnostic [`obj::Artifact`] by dispatching on `module.target.arch`.
/// Automatically attaches DWARF `.debug_line` bytes when the module carries [`ir::SourceLoc`] metadata.
///
/// # Panics
/// On GPU targets, which produce no object files: use [`compile_module_to_metallib`],
/// [`compile_module_to_ptx`] or [`compile_module_to_hsaco`].
pub fn compile_module_to_artifact(module: &ir::Module) -> obj::Artifact {
    // The CPU backends have no half floats: do them in software.
    let softened;
    let module = if !module.target.arch.is_gpu() && opt::soft_half::module_has_half(module) {
        let mut m = module.clone();
        opt::soft_half::soften_module(&mut m);
        softened = m;
        &softened
    } else {
        module
    };
    let mut art = match module.target.arch {
        a if a.is_gpu() => panic!(
            "{} is a GPU target: compile it with compile_module_to_metallib (air64), compile_module_to_ptx (nvptx64) or compile_module_to_hsaco (amdgpu)",
            a.as_str()
        ),
        ir::Arch::X86_64 => codegen_x86::compile_module(module),
        ir::Arch::AArch64 => codegen_aarch64::compile_module(module),
        ir::Arch::SystemZ => codegen_systemz::compile_module(module),
        ir::Arch::M68k => codegen_m68k::compile_module(module),
        _ => codegen_aarch64::compile_module(module),
    };
    if !art.line_records.is_empty() {
        art.debug_line = dwarf::emit_debug_line(&art);
    }
    art
}

/// Compiles an [`ir::Module`] into an [`obj::Artifact`] with both DWARF `.debug_line` and
/// native unwind tables (`.eh_frame` on ELF/Mach-O, `.pdata`/`.xdata` on Windows COFF) attached.
pub fn compile_module_to_artifact_with_unwind(module: &ir::Module) -> obj::Artifact {
    let mut art = compile_module_to_artifact(module);
    dwarf::attach_debug_and_unwind(&mut art);
    art
}

/// Serializes a compiled [`obj::Artifact`] into relocatable object file bytes (`.o` / `.obj` / `.wasm`)
/// by dispatching on `artifact.target.obj_format` (`Elf`, `MachO`, `Coff`, or `Wasm`).
pub fn emit_object_bytes(artifact: &obj::Artifact) -> Vec<u8> {
    match artifact.target.obj_format {
        ir::ObjFormat::Elf => elf::emit_relocatable_elf(artifact),
        ir::ObjFormat::MachO => macho::emit_relocatable_macho(artifact),
        ir::ObjFormat::Coff => coff::emit_relocatable_coff(artifact),
        ir::ObjFormat::Wasm => wasm_bin::emit_relocatable_wasm(artifact),
        _ => elf::emit_relocatable_elf(artifact),
    }
}

/// Compiles an [`ir::Module`] and emits native relocatable object file bytes (`.o` / `.obj`)
/// for the module's target (`{Linux, macOS, Windows} x {x86_64, arm64}`).
pub fn compile_module_to_object(module: &ir::Module) -> Vec<u8> {
    let artifact = compile_module_to_artifact(module);
    emit_object_bytes(&artifact)
}

/// Optimizes an [`ir::Module`] in-place at `level` using `obsidian-opt`, compiles it,
/// and emits native relocatable object file bytes (`.o` / `.obj`).
pub fn compile_module_to_object_opt(module: &mut ir::Module, level: opt::OptLevel) -> Vec<u8> {
    opt::optimize_module(module, level);
    compile_module_to_object(module)
}

/// Compiles a slice of `(member_name, &ir::Module)` pairs and packs them into a native
/// static library archive (`.a` on Linux/macOS or `.lib` on Windows) with a symbol index.
pub fn compile_modules_to_archive(modules: &[(&str, &ir::Module)]) -> Vec<u8> {
    let Some((_, first)) = modules.first() else {
        return ar::emit_archive(ar::ArchiveKind::Gnu, &[]);
    };
    let kind = ar::ArchiveKind::for_target(first.target);
    let mut compiled: Vec<(&str, Vec<u8>, Vec<alloc::string::String>)> =
        Vec::with_capacity(modules.len());
    for &(name, module) in modules {
        let artifact = compile_module_to_artifact(module);
        let obj_bytes = emit_object_bytes(&artifact);
        let syms = ar::exported_symbols_for_artifact(&artifact);
        compiled.push((name, obj_bytes, syms));
    }
    let members: Vec<ar::ArchiveMember<'_>> = compiled
        .iter()
        .map(|(name, bytes, syms)| ar::ArchiveMember {
            name,
            bytes: bytes.as_slice(),
            exported_symbols: syms.clone(),
        })
        .collect();
    ar::emit_archive(kind, &members)
}

/// Compiles an `air64` [`ir::Module`]'s kernels into a `.metallib` (Apple GPUs), one AIR
/// bitcode module per kernel, for `module.target.os_version` (macOS 13 when unset).
pub fn compile_module_to_metallib(
    module: &ir::Module,
    options: &codegen_air::AirOptions,
) -> Result<Vec<u8>, codegen_air::AirError> {
    codegen_air::compile_metallib(module, options)
}

/// Optimizes an `air64` [`ir::Module`] in place at `level`, then compiles it to a `.metallib`.
pub fn compile_module_to_metallib_opt(
    module: &mut ir::Module,
    level: opt::OptLevel,
    options: &codegen_air::AirOptions,
) -> Result<Vec<u8>, codegen_air::AirError> {
    opt::optimize_module(module, level);
    compile_module_to_metallib(module, options)
}

/// Compiles an `nvptx64` [`ir::Module`]'s kernels to PTX text (NVIDIA GPUs) for
/// `module.target.gpu` (`sm_75` when unset). Load it with `cuModuleLoadData`.
pub fn compile_module_to_ptx(
    module: &ir::Module,
    options: &codegen_nvptx::PtxOptions,
) -> Result<alloc::string::String, codegen_nvptx::PtxError> {
    codegen_nvptx::compile_ptx(module, options)
}

/// Optimizes an `nvptx64` [`ir::Module`] in place at `level`, then compiles it to PTX.
pub fn compile_module_to_ptx_opt(
    module: &mut ir::Module,
    level: opt::OptLevel,
    options: &codegen_nvptx::PtxOptions,
) -> Result<alloc::string::String, codegen_nvptx::PtxError> {
    opt::optimize_module(module, level);
    compile_module_to_ptx(module, options)
}

/// Compiles an `amdgpu` [`ir::Module`]'s kernels to a code object (AMD GPUs) for the processor
/// in `module.target.gpu`. Its `bytes` are the `.hsaco` file that `hipModuleLoadData` loads,
/// its `asm` is the same code in LLVM's syntax.
pub fn compile_module_to_hsaco(
    module: &ir::Module,
    options: &codegen_amdgpu::AmdgpuOptions,
) -> Result<codegen_amdgpu::CodeObject, codegen_amdgpu::AmdgpuError> {
    codegen_amdgpu::compile(module, options)
}

/// Optimizes an `amdgpu` [`ir::Module`] in place at `level`, then compiles it to a code object.
pub fn compile_module_to_hsaco_opt(
    module: &mut ir::Module,
    level: opt::OptLevel,
    options: &codegen_amdgpu::AmdgpuOptions,
) -> Result<codegen_amdgpu::CodeObject, codegen_amdgpu::AmdgpuError> {
    opt::optimize_module(module, level);
    compile_module_to_hsaco(module, options)
}

#[cfg(test)]
mod tests;
