#![no_std]

//! Obsidian `#![no_std]` SSA Optimization & LTO Pipeline (`obsidian-opt`).
//!
//! Optimizes [`obsidian_ir::Module`] and [`obsidian_ir::Function`] in place before register
//! allocation and instruction selection:
//!
//! - **`simplify_cfg`** — Constant branch folding, empty-block jump threading, linear block
//!   merging, unreachable block pruning, and Reverse Postorder (RPO) / hot-cold block layout.
//! - **`sroa`** — Scalar Replacement of Aggregates + constant-length stack `MemCopy`/`MemFill`
//!   scalarization.
//! - **`mem2reg`** — Non-escaping scalar `StackSlot` promotion (up to 16 bytes, including
//!   `Type::I128` and `Type::V128`) with `BrTable` critical-edge splitting.
//! - **`simplify`**, **`sccp`**, **`cse`**, **`licm`**, **`memopt`**, **`tco`**, **`dce`** —
//!   Iterative SSA fixpoint optimization passes.
//! - **`inline`** — Per-function-attribute-aware single/multi-block inlining and `-Oz` cold
//!   block outlining.
//! - **`lto`** — Multi-module IR linking (`merge_ir_modules`), vtable devirtualization,
//!   interprocedural SCCP, cross-module inlining, and whole-program dead-symbol pruning.

extern crate alloc;

pub mod cfg;
pub mod cse;
pub mod dce;
pub mod inline;
pub mod licm;
pub mod lto;
pub mod mem2reg;
pub mod memopt;
pub mod sccp;
pub mod simplify;
pub mod soft_half;
pub mod sroa;
pub mod tco;

use obsidian_ir::{Function, Module, OptAttr};

pub use crate::lto::{
    devirtualize_vtable_calls, interprocedural_sccp, merge_ir_modules, optimize_lto,
    prune_dead_symbols, LtoConfig, LtoError, LtoStats,
};

/// Optimization level for the Obsidian SSA pass pipeline.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum OptLevel {
    /// `-O0`: No optimization passes (only preserves IR as emitted).
    #[default]
    None,
    /// `-O1`: Fast cleanup (`simplify_cfg` -> `sroa` -> `mem2reg` -> `simplify` -> `dce`).
    Basic,
    /// `-Os`: Optimize for balanced code size (tight inlining budget, no loop alignment padding).
    Size,
    /// `-Oz`: Optimize aggressively for minimum code size (minimal inlining, cold outlining, no alignment padding).
    SizeMin,
    /// `-O2`: Full iterative fixpoint pipeline + small-function inlining.
    Default,
    /// `-O3`: Aggressive fixpoint pipeline with higher inlining threshold.
    Aggressive,
}

impl OptLevel {
    /// Returns `true` if this optimization level prioritizes code size (`-Os` / `-Oz`).
    #[inline]
    pub const fn is_size(self) -> bool {
        matches!(self, Self::Size | Self::SizeMin)
    }

    /// Returns `true` if this level runs the full mid-end pass suite (`memopt`, `sccp`, `cse`, `licm`, `tco`).
    #[inline]
    pub const fn runs_full_pipeline(self) -> bool {
        matches!(
            self,
            Self::Size | Self::SizeMin | Self::Default | Self::Aggressive
        )
    }

    /// Returns the small-function inlining instruction budget for this optimization level.
    #[inline]
    pub const fn inline_threshold(self) -> usize {
        match self {
            Self::None | Self::Basic => 0,
            Self::SizeMin => 6,
            Self::Size => 12,
            Self::Default => 48,
            Self::Aggressive => 96,
        }
    }
}

/// Resolves the effective [`OptLevel`] for `func` by combining its per-function [`OptAttr`]
/// (`opt(none)`, `opt(size)`, `opt(minsize)`, `opt(speed)`) with the module-wide `module_level`.
#[inline]
pub const fn effective_opt_level(func: &Function, module_level: OptLevel) -> OptLevel {
    match func.attrs.opt {
        OptAttr::Default => module_level,
        OptAttr::None => OptLevel::None,
        OptAttr::Size => OptLevel::Size,
        OptAttr::MinSize => OptLevel::SizeMin,
        OptAttr::Speed => OptLevel::Aggressive,
    }
}

/// Summary metrics collected during an optimization run (useful for tests and diagnostics).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct OptStats {
    pub slots_sroa_split: usize,
    pub slots_promoted: usize,
    pub insts_simplified: usize,
    pub insts_sccp_folded: usize,
    pub insts_cse_eliminated: usize,
    pub insts_licm_hoisted: usize,
    pub mem_ops_eliminated: usize,
    pub tail_calls_optimized: usize,
    pub insts_dce_removed: usize,
    pub blocks_removed: usize,
    pub calls_inlined: usize,
    pub cold_blocks_outlined: usize,
}

/// Runs the configured optimization pipeline on every defined function in `module`,
/// respecting per-function [`OptAttr`] overrides (`opt(none)`, `opt(size)`, `opt(minsize)`, `opt(speed)`).
pub fn optimize_module(module: &mut Module, level: OptLevel) -> OptStats {
    let mut stats = OptStats::default();

    // Stamp module-level `-Os` / `-Oz` onto `OptAttr::Default` functions so downstream codegen
    // automatically suppresses loop-header / function alignment padding:
    if level == OptLevel::Size || level == OptLevel::SizeMin {
        let stamped = if level == OptLevel::SizeMin {
            OptAttr::MinSize
        } else {
            OptAttr::Size
        };
        for func in &mut module.functions {
            if func.attrs.opt == OptAttr::Default {
                func.attrs.opt = stamped;
            }
        }
    }

    let any_active = module
        .functions
        .iter()
        .any(|f| effective_opt_level(f, level) != OptLevel::None);
    if !any_active {
        return stats;
    }

    // Initial per-function cleanup before module-level inlining so small helpers shrink first:
    for func in &mut module.functions {
        if !func.blocks.is_empty()
            && !func.blocks[0].insts.is_empty()
            && effective_opt_level(func, level) != OptLevel::None
        {
            let s = optimize_function_with_effective(func, OptLevel::Basic);
            merge_stats(&mut stats, s);
        }
    }

    // Module-level small-function inlining honoring per-function `OptAttr` budgets.
    // Run up to 2 rounds at `-O2`/`-O3` so leaf helpers inline into mid-level wrappers
    // before those wrappers inline into hot callers:
    let any_inline = module
        .functions
        .iter()
        .any(|f| effective_opt_level(f, level).inline_threshold() > 0);
    if any_inline {
        let inline_rounds = if level.runs_full_pipeline() && !level.is_size() {
            2
        } else {
            1
        };
        for round in 0..inline_rounds {
            let inlined = inline::inline_small_functions_with_level(module, level);
            stats.calls_inlined += inlined;
            if inlined == 0 || round + 1 >= inline_rounds {
                break;
            }
            for func in &mut module.functions {
                if !func.blocks.is_empty()
                    && !func.blocks[0].insts.is_empty()
                    && effective_opt_level(func, level) != OptLevel::None
                {
                    let s = optimize_function_with_effective(func, OptLevel::Basic);
                    merge_stats(&mut stats, s);
                }
            }
        }
    }

    // Full per-function optimization at each function's effective OptLevel:
    for func in &mut module.functions {
        if !func.blocks.is_empty() && !func.blocks[0].insts.is_empty() {
            let eff = effective_opt_level(func, level);
            if eff.runs_full_pipeline() {
                let s = optimize_function_with_effective(func, eff);
                merge_stats(&mut stats, s);
            }
        }
    }

    // Cold block outlining for `-Oz` / `opt(minsize)` functions:
    if module
        .functions
        .iter()
        .any(|f| f.attrs.opt == OptAttr::MinSize)
    {
        stats.cold_blocks_outlined += inline::outline_cold_blocks(module);
    }

    // Final module-aware hot/cold block layout using `FnAttrs::cold` / `noreturn` + `BranchHint`:
    let cold_syms: alloc::vec::Vec<bool> = module
        .symbols
        .iter()
        .map(|(_, kind)| match *kind {
            obsidian_ir::SymKind::Function(idx) => {
                let f = &module.functions[idx];
                f.attrs.cold || f.attrs.noreturn
            }
            _ => false,
        })
        .collect();
    for func in &mut module.functions {
        if func.blocks.len() > 1 && effective_opt_level(func, level) != OptLevel::None {
            cfg::layout_blocks_hot_cold(func, &cold_syms);
        }
    }

    stats
}

/// Runs the configured optimization pipeline on a single [`Function`], honoring `func.attrs.opt`.
pub fn optimize_function(func: &mut Function, level: OptLevel) -> OptStats {
    let eff = effective_opt_level(func, level);
    optimize_function_with_effective(func, eff)
}

fn optimize_function_with_effective(func: &mut Function, eff: OptLevel) -> OptStats {
    let mut stats = OptStats::default();
    if eff == OptLevel::None || func.blocks.is_empty() {
        return stats;
    }

    let max_rounds = match eff {
        OptLevel::None => 0,
        OptLevel::Basic => 2,
        OptLevel::Size | OptLevel::SizeMin => 4,
        OptLevel::Default => 4,
        OptLevel::Aggressive => 6,
    };

    for _round in 0..max_rounds {
        let mut changed = false;

        let removed_blocks = cfg::simplify_cfg(func);
        stats.blocks_removed += removed_blocks;
        changed |= removed_blocks > 0;

        let sroa_split = sroa::scalar_replace_aggregates(func);
        stats.slots_sroa_split += sroa_split;
        changed |= sroa_split > 0;

        let promoted = mem2reg::promote_stack_slots(func);
        stats.slots_promoted += promoted;
        changed |= promoted > 0;

        let simplified = simplify::simplify_instructions(func);
        stats.insts_simplified += simplified;
        changed |= simplified > 0;

        if eff.runs_full_pipeline() {
            let mem_cnt = memopt::optimize_memory_ops(func);
            stats.mem_ops_eliminated += mem_cnt;
            changed |= mem_cnt > 0;

            let sccp_cnt = sccp::propagate_constants(func);
            stats.insts_sccp_folded += sccp_cnt;
            changed |= sccp_cnt > 0;

            let cse_cnt = cse::eliminate_common_subexprs(func);
            stats.insts_cse_eliminated += cse_cnt;
            changed |= cse_cnt > 0;

            if eff != OptLevel::SizeMin {
                let licm_cnt = licm::hoist_loop_invariants(func);
                stats.insts_licm_hoisted += licm_cnt;
                changed |= licm_cnt > 0;
            }
        }

        let dce_cnt = dce::eliminate_dead_code(func);
        stats.insts_dce_removed += dce_cnt;
        changed |= dce_cnt > 0;

        if !changed {
            break;
        }
    }

    // Automatic tail-call optimization after inlining/DCE/CFG cleanup at `-Os` / `-Oz` / `-O2` / `-O3`:
    if eff.runs_full_pipeline() {
        recompute_use_counts(func);
        stats.tail_calls_optimized += tco::optimize_tail_calls(func);
    }

    // Final CFG RPO cleanup + exact `use_count` refresh so regalloc & codegen invariants always hold:
    stats.blocks_removed += cfg::simplify_cfg(func);
    recompute_use_counts(func);
    stats
}

fn merge_stats(dst: &mut OptStats, src: OptStats) {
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

mod util;
pub use util::*;

#[cfg(test)]
mod tests;
