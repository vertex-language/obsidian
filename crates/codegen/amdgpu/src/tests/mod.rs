//! Tests: kernels compiled and checked against what LLVM's tools make of them.

pub(super) use alloc::format;
pub(super) use alloc::string::String;
pub(super) use alloc::vec::Vec;

pub(super) use obsidian_ir::{parse_module, Module};

extern crate std;

use crate::{compile, AmdgpuOptions, CodeObject};

// (Arguments and results to the last digit, some near π/2 and π/4.)
#[allow(clippy::approx_constant)]
mod arith;
mod bulk;
mod chains;
mod check;
mod control;
mod fuzz;
mod jobs;
mod kernels;
mod llvm;
mod orders;
mod suite;
mod table;
pub(super) mod sim;
mod simfloat;

std::thread_local! {
    /// The processor [`module`] compiles for.
    static CPU: core::cell::Cell<&'static str> = const { core::cell::Cell::new("gfx1100") };
}

/// Runs `f` for a GFX11 and a GFX12 processor (or for the one `OBSIDIAN_AMDGPU_CPU` names,
/// which may also be `gfx942`).
pub(super) fn each_cpu<T>(mut f: impl FnMut(&'static str) -> T) -> Vec<T> {
    let only = std::env::var("OBSIDIAN_AMDGPU_CPU").ok();
    let cpus = ["gfx1100", "gfx1201", "gfx942"]
        .into_iter()
        .filter(|c| only.as_deref().map_or(*c != "gfx942", |o| o == *c));
    let out: Vec<T> = cpus
        .map(|cpu| {
            let before = CPU.replace(cpu);
            let x = f(cpu);
            CPU.set(before);
            x
        })
        .collect();
    assert!(!out.is_empty(), "OBSIDIAN_AMDGPU_CPU is not gfx1100, gfx1201 or gfx942");
    out
}

/// The lanes of a wave: 64 when the tests run for `gfx942` (which runs alone), else 32.
pub(super) fn lanes() -> usize {
    if std::env::var("OBSIDIAN_AMDGPU_CPU").as_deref() == Ok("gfx942") { 64 } else { 32 }
}

/// With `OBSIDIAN_AMDGPU_GENERIC` set, [`module`] compiles for the generic target of the
/// processor's family (`gfx11-generic`, `gfx12-generic`), as Vertex ships kernels, while
/// everything else still goes by the processor.
fn generic() -> bool {
    std::env::var_os("OBSIDIAN_AMDGPU_GENERIC").is_some()
}

pub(super) fn module(body: &str) -> Module {
    let target = match (CPU.get(), generic()) {
        ("gfx1100", true) => "gpu=gfx11-generic, co=6",
        ("gfx1201", true) => "gpu=gfx12-generic, co=6",
        ("gfx942", true) => "gpu=gfx9-4-generic, co=6",
        (cpu, _) => &format!("gpu={cpu}, co=5"),
    };
    let text = format!("module @k\ntarget arch=amdgpu, os=amdhsa, abi=none, {target}\n\n{body}");
    let m = parse_module(&text).unwrap_or_else(|e| panic!("parse: {e:?}\n{text}"));
    obsidian_ir::verify_module(&m).unwrap_or_else(|e| panic!("verify: {e:?}\n{text}"));
    m
}

pub(super) fn build(body: &str) -> CodeObject {
    compile(&module(body), &AmdgpuOptions::default()).unwrap_or_else(|e| panic!("{e}"))
}

/// The instruction lines of an assembly listing, without labels and comments.
pub(super) fn insts(asm: &str) -> alloc::vec::Vec<String> {
    asm.lines()
        .map(|l| l.split(';').next().unwrap().trim())
        .filter(|l| !l.is_empty() && !l.ends_with(':'))
        .map(String::from)
        .collect()
}

pub(super) fn lower(body: &str) -> crate::Lowered {
    lower_with(body, false)
}

pub(super) fn lower_with(body: &str, fast_math: bool) -> crate::Lowered {
    crate::lower_module(&module(body), &AmdgpuOptions { fast_math }).unwrap_or_else(|e| panic!("{e}"))
}

pub(super) fn f32s(xs: &[f32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub(super) fn u32s(xs: &[u32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub(super) fn read_f32s(b: &[u8]) -> Vec<f32> {
    b.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

pub(super) fn read_u32s(b: &[u8]) -> Vec<u32> {
    b.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}
