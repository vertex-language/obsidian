//! Cross-Module IR Merger & Whole-Program Link-Time Optimization (LTO) Pipeline.
//!
//! Provides `#![no_std]` multi-module IR linking and whole-program optimization over
//! [`obsidian_ir::Module`]:
//! - [`merge_ir_modules`] (`merge.rs`)
//! - [`devirtualize_vtable_calls`] (`devirt.rs`)
//! - [`interprocedural_sccp`] (`ipsccp.rs`)
//! - [`prune_dead_symbols`] (`prune.rs`)
//! - [`optimize_lto`] (full orchestrator)

mod devirt;
mod ipsccp;
mod merge;
mod prune;

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use obsidian_ir::{Linkage, Module, Target};

use crate::{optimize_module, OptLevel, OptStats};

pub use self::devirt::devirtualize_vtable_calls;
pub use self::ipsccp::interprocedural_sccp;
pub use self::merge::merge_ir_modules;
pub use self::prune::prune_dead_symbols;

/// Errors returned by [`merge_ir_modules`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LtoError {
    /// No input modules were supplied to `merge_ir_modules`.
    EmptyInput,
    /// Two input modules have incompatible [`Target`] architectures, OSes, ABIs, or object formats.
    IncompatibleTarget {
        module_index: usize,
        expected: Target,
        found: Target,
    },
    /// Two input modules both define a strong `Linkage::Export` symbol with the same name.
    DuplicateSymbol(String),
}

impl fmt::Display for LtoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput => f.write_str("LTO merge requires at least one input module"),
            Self::IncompatibleTarget {
                module_index,
                expected,
                found,
            } => write!(
                f,
                "module {module_index} target ({:?}/{:?}/{:?}) is incompatible with base target ({:?}/{:?}/{:?})",
                found.arch, found.os, found.abi, expected.arch, expected.os, expected.abi
            ),
            Self::DuplicateSymbol(name) => {
                write!(f, "duplicate strong exported symbol `@{name}` across LTO modules")
            }
        }
    }
}

/// Configuration for [`optimize_lto`].
#[derive(Clone, Debug)]
pub struct LtoConfig {
    /// Optimization level passed to [`optimize_module`].
    pub opt_level: OptLevel,
    /// External symbol names that must remain exported roots (e.g. `["main"]` for an executable).
    /// When empty, all `Linkage::Export` and `Linkage::Weak` symbols are treated as roots.
    pub exported_roots: Vec<String>,
    /// When `true` and `exported_roots` is non-empty, demotes non-root `Export` functions and
    /// globals to `Linkage::Local` before LTO passes so they can be specialized and dead-stripped.
    pub internalize: bool,
}

impl Default for LtoConfig {
    fn default() -> Self {
        Self {
            opt_level: OptLevel::Default,
            exported_roots: Vec::new(),
            internalize: true,
        }
    }
}

/// Summary metrics returned by [`optimize_lto`].
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct LtoStats {
    pub symbols_internalized: usize,
    pub calls_devirtualized: usize,
    pub ipsccp_propagated: usize,
    pub symbols_pruned: usize,
    pub opt: OptStats,
}


/// Runs the full Link-Time Optimization pipeline on a (merged) [`Module`]:
/// 1. Optional internalization of non-root `Export` symbols (`config.internalize`).
/// 2. Vtable devirtualization (`devirtualize_vtable_calls`).
/// 3. Interprocedural SCCP (`interprocedural_sccp`).
/// 4. Module-level SSA optimization + cross-module inlining (`optimize_module`).
/// 5. Second round of devirtualization + IPSCCP + optimization if inlining exposed new opportunities.
/// 6. Whole-program dead function, global, const, and TLS pruning (`prune_dead_symbols`).
pub fn optimize_lto(module: &mut Module, config: &LtoConfig) -> LtoStats {
    let mut stats = LtoStats::default();

    // 1. Internalize non-root exported symbols when `exported_roots` is explicitly provided:
    if config.internalize && !config.exported_roots.is_empty() {
        for func in &mut module.functions {
            let has_body = !func.blocks.is_empty() && !func.blocks[0].insts.is_empty();
            if has_body
                && func.linkage == Linkage::Export
                && !config.exported_roots.iter().any(|r| r == &func.name)
                && !module.global_asm.iter().any(|asm| asm.contains(func.name.as_str()))
            {
                func.linkage = Linkage::Local;
                stats.symbols_internalized += 1;
            }
        }
        for g in &mut module.globals {
            if g.linkage == Linkage::Export
                && !g.attrs.used
                && !config.exported_roots.iter().any(|r| r == &g.name)
                && !module.global_asm.iter().any(|asm| asm.contains(g.name.as_str()))
            {
                g.linkage = Linkage::Local;
                stats.symbols_internalized += 1;
            }
        }
    }

    // 2. Initial devirtualization + IPSCCP before cross-module inlining:
    stats.calls_devirtualized += devirtualize_vtable_calls(module);
    stats.ipsccp_propagated += interprocedural_sccp(module);

    // 3. Cross-module SSA optimization & inlining:
    let opt1 = optimize_module(module, config.opt_level);
    merge_opt_stats(&mut stats.opt, opt1);

    // 4. Second round: inlining may have exposed constant vtable pointers or constant call args!
    let devirt2 = devirtualize_vtable_calls(module);
    let ipsccp2 = interprocedural_sccp(module);
    stats.calls_devirtualized += devirt2;
    stats.ipsccp_propagated += ipsccp2;
    if devirt2 > 0 || ipsccp2 > 0 {
        let opt2 = optimize_module(module, config.opt_level);
        merge_opt_stats(&mut stats.opt, opt2);
    }

    // 5. Dead function, global, constant, and TLS pruning:
    stats.symbols_pruned += prune_dead_symbols(module, &config.exported_roots);

    stats
}

fn merge_opt_stats(dst: &mut OptStats, src: OptStats) {
    dst.slots_sroa_split += src.slots_sroa_split;
    dst.slots_promoted += src.slots_promoted;
    dst.insts_simplified += src.insts_simplified;
    dst.insts_sccp_folded += src.insts_sccp_folded;
    dst.insts_cse_eliminated += src.insts_cse_eliminated;
    dst.insts_licm_hoisted += src.insts_licm_hoisted;
    dst.mem_ops_eliminated += src.mem_ops_eliminated;
    dst.tail_calls_optimized += src.tail_calls_optimized;
    dst.insts_dce_removed += src.insts_dce_removed;
    dst.blocks_removed += src.blocks_removed;
    dst.calls_inlined += src.calls_inlined;
    dst.cold_blocks_outlined += src.cold_blocks_outlined;
}
