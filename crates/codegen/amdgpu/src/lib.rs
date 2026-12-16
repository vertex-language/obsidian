#![doc = include_str!("../README.md")]
#![no_std]

extern crate alloc;

pub mod data;
pub mod emit;
pub mod flow;
pub mod gfx9;
pub mod isel;
pub mod kernel;
pub mod mir;
pub mod prepare;
pub mod regalloc;

#[cfg(test)]
extern crate std;
#[cfg(test)]
mod tests;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use obsidian_ir as ir;
use obsidian_isa_amdgpu::Arch;

pub use obsidian_gpu::{KernelReflection, ParamKind, ParamReflection};

/// Compile options.
#[derive(Clone, Debug, Default)]
pub struct AmdgpuOptions {
    /// Use approximate instructions for every `f32`, `f16` and `bf16` division, square root and
    /// math operation, as if each were written `.fast`.
    pub fast_math: bool,
}

/// Why a module could not be compiled.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AmdgpuError {
    pub func: Option<String>,
    pub msg: String,
}

impl AmdgpuError {
    pub fn new(msg: impl Into<String>) -> Self {
        Self { func: None, msg: msg.into() }
    }

    pub fn in_func(func: &str, msg: impl Into<String>) -> Self {
        Self { func: Some(String::from(func)), msg: msg.into() }
    }
}

impl From<obsidian_gpu::GpuError> for AmdgpuError {
    fn from(e: obsidian_gpu::GpuError) -> Self {
        Self { func: e.func, msg: e.msg }
    }
}

impl fmt::Display for AmdgpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.func {
            Some(func) => write!(f, "amdgpu: in @{func}: {}", self.msg),
            None => write!(f, "amdgpu: {}", self.msg),
        }
    }
}

/// A compiled module.
#[derive(Clone, Debug)]
pub struct CodeObject {
    /// The `.hsaco` file, as `hipModuleLoadData` takes it.
    pub bytes: Vec<u8>,
    /// The kernels' code as LLVM-syntax assembly (what `llvm-mc` assembles).
    pub asm: String,
    /// The processor, `gfx1100`.
    pub proc: &'static str,
    /// What a host needs to launch each kernel, in source order.
    pub kernels: Vec<KernelReflection>,
}

/// Compiles `m` (target `amdgpu`) to a code object.
pub fn compile(m: &ir::Module, opts: &AmdgpuOptions) -> Result<CodeObject, AmdgpuError> {
    let l = lower_module(m, opts)?;
    let bytes = obsidian_hsaco::write(&l.object).map_err(|e| AmdgpuError::new(format!("writing the code object: {e:?}")))?;
    Ok(CodeObject { bytes, asm: l.asm, proc: l.proc, kernels: l.kernels })
}

/// A compiled module before it is written out: the code, descriptors and metadata.
#[derive(Clone, Debug)]
pub struct Lowered {
    pub object: obsidian_hsaco::CodeObject,
    pub asm: String,
    pub proc: &'static str,
    pub kernels: Vec<KernelReflection>,
}

/// Compiles `m` (target `amdgpu`) without writing the ELF file.
pub fn lower_module(m: &ir::Module, opts: &AmdgpuOptions) -> Result<Lowered, AmdgpuError> {
    let target = m.target;
    let Some(proc) = target.amdgpu_proc() else {
        return Err(AmdgpuError::new(format!("target arch is {}, not amdgpu", target.arch.as_str())));
    };
    let gfx12 = proc.family == ir::AmdGpuFamily::Gfx12;
    let gfx942 = proc.family == ir::AmdGpuFamily::Gfx94;
    if proc.family != ir::AmdGpuFamily::Gfx11 && !gfx12 && !gfx942 {
        return Err(AmdgpuError::new(format!("{} is not supported yet (GFX11, GFX12 and GFX94 only)", proc.name)));
    }
    let wave64 = target.features & ir::AmdGpuFeatures::WAVE64 != 0 || proc.family.wave64_only();
    if wave64 && !gfx942 {
        return Err(AmdgpuError::new("wave64 is not supported yet on GFX11 and GFX12"));
    }
    // Kernels with everything they call inlined.
    let prepared = prepare::prepare(m, opts.fast_math)?;
    let m = &prepared.module;
    let reach = obsidian_gpu::reachable(m)?;
    let spaces = obsidian_gpu::infer_spaces(m, &reach, obsidian_gpu::Conflict::Generic)?;
    let refl = obsidian_gpu::reflect(m);
    let consts = data::ConstData::new(m)?;
    let mut text = Vec::new();
    let mut fixups = Vec::new();
    let mut asm = String::new();
    let mut kernels = Vec::new();
    let mut k = 0usize;
    for (fi, func) in m.functions.iter().enumerate() {
        if func.attrs.kernel.is_none() {
            continue;
        }
        let r = refl.iter().find(|r| r.name == func.name).expect("reflected kernel");
        let lay = kernel::Layout::new(m, func, r, proc, wave64)?;
        let div = obsidian_gpu::divergence(func, |p| {
            matches!(spaces.get(fi, p), None | Some(ir::MemSpace::Private | ir::MemSpace::Generic))
        });
        let mut mf = isel::Isel::new(func, fi, div, &prepared.traps[fi], &spaces, wave64, &lay, &consts, opts.fast_math).run()?;
        mir::remove_dead(&mut mf);
        if gfx942 {
            gfx9::translate(&mut mf).map_err(|e| AmdgpuError::in_func(&func.name, e))?;
        }
        mir::legalize(&mut mf, lay.arch);
        let assign = regalloc::allocate(&mut mf, 128, lay.arch, &func.name)?;
        let items = emit::lower(&mf, &assign, lay.arch);
        let items = emit::insert_waits(items, mf.labels, lay.arch);
        let items = match lay.arch {
            Arch::Gfx12 => emit::insert_sgpr_waits(items, mf.labels),
            Arch::Gfx11 => emit::insert_trans_waits(items),
            Arch::Gfx942 => gfx9::insert_nops(items),
        };
        let (code, mut refs) = emit::assemble(&items, &func.name)?;
        if !asm.is_empty() {
            asm.push('\n');
        }
        asm.push_str(&emit::text(&items, k, &func.name, &m.symbols));
        // Kernels start on 256-byte boundaries, as LLVM aligns them, after `s_code_end` (`s_nop`
        // on GFX9, which has no `s_code_end`).
        let pad: u32 = if gfx942 { 0xbf80_0000 } else { 0xbf9f_0000 };
        while text.len() % 256 != 0 {
            text.extend_from_slice(&pad.to_le_bytes());
        }
        let entry = text.len() as u32;
        text.extend_from_slice(&code);
        for x in &mut refs {
            x.at += entry;
            x.pc += entry;
        }
        fixups.append(&mut refs);
        let (config, meta) = kernel::finish(&func.name, r, &lay, proc, target.features, assign.usage, code.len() as u32)?;
        kernels.push(obsidian_hsaco::Kernel { entry, code_size: code.len() as u32, descriptor: config.descriptor(proc), meta });
        k += 1;
    }
    if kernels.is_empty() {
        return Err(AmdgpuError::new("the module has no kernels"));
    }
    let object = obsidian_hsaco::CodeObject { target, text, kernels, data: consts.bytes, fixups };
    Ok(Lowered { object, asm, proc: proc.name, kernels: refl })
}
