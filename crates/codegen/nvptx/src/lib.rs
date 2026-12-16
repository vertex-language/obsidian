//! Obsidian's NVIDIA GPU backend: `.obs` kernels → PTX text.
//!
//! PTX is a virtual ISA with unlimited typed registers; the CUDA driver compiles it when a
//! module loads (`cuModuleLoadData` takes the text). So this backend has no register
//! allocator, no object format and no bitcode: it prints PTX.
//!
//! - **Kernels** are the functions with a `kernel` header; the device functions they reach
//!   are lowered with them and everything else is left out.
//! - **Kernel parameters** are `.param`s in source order, filled by `cuLaunchKernel` from its
//!   `void**` array: scalars by value, buffers as 64-bit device addresses. A `ptr(group)`
//!   parameter has no `.param`: it is the launch's dynamic shared memory (`sharedMemBytes`),
//!   and a kernel may have one. [`PtxModule::kernels`] says which is which.
//! - **Pointers** keep the address form of the space `obsidian-gpu` infers for them
//!   (`ld.global`, `ld.shared`…), and are generic where two spaces meet.
//! - **Precise math** (`f32.exp`, `f64.sin`…) is calls to the functions of
//!   [`obsidian_gpu::math`], since PTX has only approximate instructions; `.fast` math uses
//!   those instructions.
//! - **`f16` and `bf16`** live in 16-bit registers: `f16` add/sub/mul/fma are native, the rest
//!   is computed in `f32` and rounded once (bf16 conversions on `sm_75` and older are integer
//!   round-to-nearest-even). **`v32`/`v64`/`v128`** are one, two or four `%rq` words; `f16`
//!   lanes use `f16x2`, shuffles and swizzles `prmt`.
//! - **Inline PTX** (`asm`, `global_asm`) is printed as written, `{N}` replaced by the
//!   operand's register, constant, symbol or label.

#![no_std]

extern crate alloc;

mod gpu;
mod lower;
mod math;
mod target;

#[cfg(test)]
mod tests;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use obsidian_ir as ir;

pub use crate::target::{sm_min_ptx, Feature, MIN_SM};
pub use obsidian_gpu::{KernelReflection, ParamKind, ParamReflection};

/// Compile options.
#[derive(Clone, Debug, Default)]
pub struct PtxOptions {
    /// Use approximate instructions for math and division, and let `ptxas` contract
    /// multiply-adds (`--use_fast_math`).
    pub fast_math: bool,
}

/// Why a module could not be lowered.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PtxError {
    pub func: Option<String>,
    pub msg: String,
}

impl PtxError {
    pub fn new(msg: impl Into<String>) -> Self {
        Self { func: None, msg: msg.into() }
    }

    pub fn in_func(func: &str, msg: impl Into<String>) -> Self {
        Self { func: Some(String::from(func)), msg: msg.into() }
    }
}

impl From<obsidian_gpu::GpuError> for PtxError {
    fn from(e: obsidian_gpu::GpuError) -> Self {
        Self { func: e.func, msg: e.msg }
    }
}

impl fmt::Display for PtxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.func {
            Some(func) => write!(f, "nvptx: in @{func}: {}", self.msg),
            None => write!(f, "nvptx: {}", self.msg),
        }
    }
}

/// A lowered module.
#[derive(Clone, Debug)]
pub struct PtxModule {
    /// The PTX text.
    pub text: String,
    /// `sm_NN`.
    pub sm: u16,
    /// The `.version` written.
    pub ptx: (u8, u8),
    /// What a host needs to launch each kernel, in source order.
    pub kernels: Vec<KernelReflection>,
}

impl PtxModule {
    /// The text as `cuModuleLoadData` wants it: NUL-terminated.
    pub fn c_string(&self) -> Vec<u8> {
        let mut v = self.text.clone().into_bytes();
        v.push(0);
        v
    }
}

/// Lowers `m` (target `nvptx64`) to PTX.
pub fn lower_module(m: &ir::Module, opts: &PtxOptions) -> Result<PtxModule, PtxError> {
    if m.target.arch != ir::Arch::NvPtx64 {
        return Err(PtxError::new(format!("target arch is {}, not nvptx64", m.target.arch.as_str())));
    }
    let sm = if m.target.gpu == 0 { 75 } else { m.target.gpu };
    if sm < MIN_SM {
        return Err(PtxError::new(format!("sm_{sm} is older than the oldest supported target, sm_{MIN_SM}")));
    }
    let expanded = obsidian_gpu::math::expand_math(m, opts.fast_math);
    let m = expanded.as_ref().unwrap_or(m);
    let (text, ptx) = lower::lower(m, sm, opts)?;
    if m.target.os_version != (0, 0) && ptx > m.target.os_version {
        let (a, b) = m.target.os_version;
        return Err(PtxError::new(format!(
            "the module needs PTX {}.{}, above the target's ptx={a}.{b}",
            ptx.0, ptx.1
        )));
    }
    let kernels = obsidian_gpu::reflect(m);
    Ok(PtxModule { text, sm, ptx, kernels })
}

/// PTX text for `m`.
pub fn compile_ptx(m: &ir::Module, opts: &PtxOptions) -> Result<String, PtxError> {
    Ok(lower_module(m, opts)?.text)
}
