//! x86-64 instruction selection, SIB address-mode fusion, `LEA` packing, and byte emission.

mod alu;
mod asm;
mod bitops;
mod ctl;
mod fp_simd;
mod helpers;
mod i128;
mod mem;
mod module;

pub use module::compile_module;

use helpers::*;
use i128::*;

use alloc::vec;
use alloc::vec::Vec;
use obsidian_abi::AbiSig;
use obsidian_ir as ir;
use obsidian_isa_x86::{
    addr::{MemoryOperand, Scale},
    cond::CondCode,
    encode::{self, EncodedInst},
    regs::{Gpr, SimdReg},
};
use obsidian_obj::{CallSiteUnwind, LineRecord, Reloc, RelocKind, SectionId};
use obsidian_regalloc::{allocate_registers_with_folds, RegAllocResult};

/// Output of compiling a single [`ir::Function`] to x86-64 machine code.
#[derive(Clone, Debug)]
pub struct CompiledFunction {
    /// Raw x86-64 machine bytes.
    pub code: Vec<u8>,
    /// Relocations referencing module symbols, with `offset` relative to the start of `code`.
    pub relocs: Vec<Reloc>,
    /// Register allocation and stack frame layout used for this function.
    pub regalloc: RegAllocResult,
    /// Per-instruction code-offset-to-source-line records (offsets relative to `code`).
    pub line_records: Vec<LineRecord>,
    /// Byte length of the emitted function prologue.
    pub prologue_size: u16,
    /// Total stack frame bytes allocated by the prologue (including saved callee-saved pushes).
    pub total_stack_alloc: u32,
    /// `true` if `RBP` was pushed as a frame register.
    pub uses_fp: bool,
    /// Callee-saved DWARF registers and CFA-relative offsets `(dwarf_reg, cfa_off)`.
    pub saved_regs: Vec<(u8, i32)>,
    /// Unwinding call-site landing pad descriptors emitted by `CallUnwind`.
    pub call_sites: Vec<CallSiteUnwind>,
}

/// Unresolved intra-function branch patch record.
struct BranchPatch {
    /// Offset in `code` where the 4-byte `rel32` displacement starts.
    disp32_offset: usize,
    /// Offset in `code` of the instruction immediately following this branch (`P + 4`).
    next_ip_offset: usize,
    /// Target basic block ID.
    target_block: ir::Block,
}

/// Compiles a single [`ir::Function`] into x86-64 machine code bytes and relocations.
pub fn compile_function(target: ir::Target, func: &ir::Function) -> CompiledFunction {
    compile_function_with_info(target, func, &[], &[], None, None, None)
}

/// Compiles a single [`ir::Function`] into x86-64 machine code bytes and relocations,
/// using RIP-relative GOT loads for any symbol index marked `true` in `sym_uses_got`.
pub fn compile_function_with_got(
    target: ir::Target,
    func: &ir::Function,
    sym_uses_got: &[bool],
) -> CompiledFunction {
    compile_function_with_info(target, func, sym_uses_got, &[], None, None, None)
}

fn compile_function_with_info(
    target: ir::Target,
    func: &ir::Function,
    sym_uses_got: &[bool],
    sym_is_tls: &[bool],
    tls_index_sym: Option<ir::Sym>,
    unwind_resume_sym: Option<ir::Sym>,
    emutls_get_addr_sym: Option<ir::Sym>,
) -> CompiledFunction {
    // Determine which instructions are folded directly into downstream addressing modes or compares
    // so we don't emit redundant standalone instructions for them. The allocator needs to know:
    // a folded `PtrAdd`'s operands are read by the loads and stores it folds into.
    let folded = compute_folded_nodes(func);
    let ra = allocate_registers_with_folds(target, func, sym_is_tls, &folded);
    let mut code = Vec::with_capacity(func.insts.len() * 4 + 16);
    let mut relocs = Vec::new();
    let mut block_offsets = vec![0usize; func.blocks.len()];
    let mut patches: Vec<BranchPatch> = Vec::new();
    let mut pending_call_sites: Vec<(u32, u32, ir::Block)> = Vec::new();
    let mut jump_table_patches: Vec<(usize, usize, ir::Block)> = Vec::new();
    // On Win64, `XMM6..XMM15` are callee-saved while `XMM4..XMM5` are volatile scratch registers.
    let (fp_scratch0, fp_scratch1) = if target.os == ir::Os::Windows {
        (SimdReg::V4, SimdReg::V5)
    } else {
        (SimdReg::V14, SimdReg::V15)
    };

    // Collect callee-saved GPRs modified by this function in deterministic order:
    let mut saved_gprs: Vec<Gpr> = Vec::new();
    for reg in Gpr::ALL {
        if (ra.dirty_callee_saved_mask & (1u32 << (reg as u8))) != 0 {
            saved_gprs.push(reg);
        }
    }
    // Collect callee-saved FP/SIMD registers modified by this function (`XMM6..XMM15` on Win64):
    let mut saved_vecs: Vec<SimdReg> = Vec::new();
    for hw in 0..16u8 {
        if (ra.dirty_callee_saved_vec_mask & (1u32 << hw)) != 0 {
            if let Some(xmm) = obsidian_abi::ArgLoc::float_vec(hw).as_x86_simd() {
                saved_vecs.push(xmm);
            }
        }
    }

    let has_dyn_alloc = func.insts.iter().any(|n| n.op == ir::Opcode::StackAllocDyn);
    // A function with a dynamic allocation keeps RBP as its frame pointer (the allocator reserves
    // it). RBP is pushed first and then pointed at that frame record (`push rbp; mov rbp, rsp`),
    // so `[rbp]` is the caller's RBP and `[rbp + 8]` the return address, as stack walkers expect.
    if has_dyn_alloc {
        if let Some(i) = saved_gprs.iter().position(|&r| r == Gpr::Rbp) {
            let rbp = saved_gprs.remove(i);
            saved_gprs.insert(0, rbp);
        }
    }

    // =========================================================================
    // 1. Function Prologue
    // =========================================================================
    let mut unwind_saved_regs: Vec<(u8, i32)> = Vec::new();
    let mut total_stack_alloc: u32 = 0;
    let mut uses_fp = false;

    if !func.attrs.no_prologue {
        for &reg in &saved_gprs {
            emit(&mut code, encode::push64_r(reg));
            total_stack_alloc += 8;
            if reg == Gpr::Rbp && has_dyn_alloc {
                emit(&mut code, encode::mov64_rr(Gpr::Rbp, Gpr::Rsp));
                uses_fp = true;
            }
            let dwarf_reg: u8 = match reg {
                Gpr::Rax => 0,
                Gpr::Rdx => 1,
                Gpr::Rcx => 2,
                Gpr::Rbx => 3,
                Gpr::Rsi => 4,
                Gpr::Rdi => 5,
                Gpr::Rbp => 6,
                Gpr::Rsp => 7,
                other => other as u8, // R8..R15 == 8..15
            };
            // On x86-64 initial CFA is RSP_entry + 8 (above pushed return addr):
            unwind_saved_regs.push((dwarf_reg, -8 - (total_stack_alloc as i32)));
        }
        if ra.frame.sp_sub_bytes > 0 {
            if target.os == ir::Os::Windows && ra.frame.sp_sub_bytes >= WIN_PAGE {
                emit_windows_stack_probes(&mut code, ra.frame.sp_sub_bytes);
            } else {
                emit(&mut code, encode::sub64_ri(Gpr::Rsp, ra.frame.sp_sub_bytes as i32));
            }
            total_stack_alloc += ra.frame.sp_sub_bytes;
        }
        for (vi, &xmm) in saved_vecs.iter().enumerate() {
            let sp_off = ra.sp_offset_for_local(ra.vec_save_local_offset + (vi as u32) * 16);
            emit(&mut code, encode::movdqu_mr(MemoryOperand::base_disp(Gpr::Rsp, sp_off), xmm));
        }
        // Win64 variadic callees spill RCX/RDX/R8/R9 into the caller-allocated 32-byte home space
        // so `va.start` produces a single contiguous stack pointer across both register and stack varargs!
        if func.attrs.variadic && target.os == ir::Os::Windows {
            const HOME_REGS: [Gpr; 4] = [Gpr::Rcx, Gpr::Rdx, Gpr::R8, Gpr::R9];
            for (slot_i, &reg) in HOME_REGS.iter().enumerate() {
                if slot_i >= func.param_types.len() {
                    let off = ra.incoming_arg_sp_offset((slot_i as i32) * 8);
                    emit(&mut code, encode::mov64_mr(MemoryOperand::base_disp(Gpr::Rsp, off), reg));
                }
            }
        }
        // System V variadic callees save every argument register, so `va.arg` can read the
        // variadic ones in order: the six GPRs, then XMM0..XMM7.
        if let Some(base) = ra.va_save_local_offset {
            const GP_ARGS: [Gpr; 6] = [Gpr::Rdi, Gpr::Rsi, Gpr::Rdx, Gpr::Rcx, Gpr::R8, Gpr::R9];
            const XMM_ARGS: [SimdReg; 8] = [
                SimdReg::XMM0, SimdReg::XMM1, SimdReg::XMM2, SimdReg::XMM3,
                SimdReg::XMM4, SimdReg::XMM5, SimdReg::XMM6, SimdReg::XMM7,
            ];
            for (i, &reg) in GP_ARGS.iter().enumerate() {
                let off = ra.sp_offset_for_local(base + (i as u32) * 8);
                emit(&mut code, encode::mov64_mr(MemoryOperand::base_disp(Gpr::Rsp, off), reg));
            }
            for (i, &xmm) in XMM_ARGS.iter().enumerate() {
                let off = ra.sp_offset_for_local(base + 48 + (i as u32) * 16);
                emit(&mut code, encode::movdqu_mr(MemoryOperand::base_disp(Gpr::Rsp, off), xmm));
            }
        }
    }
    let prologue_size = code.len().min(u16::MAX as usize) as u16;

    // If any entry parameter was promoted to a callee-saved register or spilled across a call, move it now:
    for (i, &param_val) in func.blocks[0].params.iter().enumerate() {
        let p_ty = func.insts[param_val.index()].ty;
        let p_ext = func.param_attr(i).ext;
        if let Some(abi_reg) = ra.abi.params[i].as_x86_gpr() {
            if p_ty == ir::Type::I128 {
                // Win64 `CallConv::C` indirect `i128` parameter: `abi_reg` points to the 16-byte value!
                emit(&mut code, encode::mov64_rm(Gpr::R10, MemoryOperand::base_disp(abi_reg, 0)));
                emit(&mut code, encode::mov64_rm(Gpr::R11, MemoryOperand::base_disp(abi_reg, 8)));
                commit_i128_pair(&mut code, &ra, param_val, Gpr::R10, Gpr::R11);
            } else if let Some(assigned) = ra.loc(param_val).as_x86_gpr() {
                if assigned != abi_reg {
                    emit(&mut code, encode::mov64_rr(assigned, abi_reg));
                }
                if p_ext != ir::ArgExt::None && matches!(p_ty, ir::Type::I1 | ir::Type::I8 | ir::Type::I16) {
                    let _ = normalize_subword_x86(
                        &mut code,
                        assigned,
                        assigned,
                        p_ty,
                        p_ext == ir::ArgExt::Sext,
                    );
                }
            } else {
                if p_ext != ir::ArgExt::None && matches!(p_ty, ir::Type::I1 | ir::Type::I8 | ir::Type::I16) {
                    let _ = normalize_subword_x86(
                        &mut code,
                        abi_reg,
                        abi_reg,
                        p_ty,
                        p_ext == ir::ArgExt::Sext,
                    );
                }
                commit_dst_gpr(&mut code, &ra, param_val, abi_reg);
            }
        } else if let obsidian_abi::ArgLoc::RegPair {
            bank: obsidian_abi::RegBank::Gpr,
            lo_reg,
            hi_reg,
        } = ra.abi.params[i]
        {
            if let (Some(abi_lo), Some(abi_hi)) = (Gpr::from_hw_id(lo_reg), Gpr::from_hw_id(hi_reg))
            {
                commit_i128_pair(&mut code, &ra, param_val, abi_lo, abi_hi);
            }
        } else if let Some(abi_xmm) = ra.abi.params[i].as_x86_simd() {
            if let Some(assigned) = ra.loc(param_val).as_x86_simd() {
                if assigned != abi_xmm {
                    emit(&mut code, encode::movaps_rr(assigned, abi_xmm));
                }
            } else {
                commit_dst_xmm(&mut code, func, &ra, param_val, abi_xmm);
            }
        }
    }

    // =========================================================================
    // 2. Basic Block & Instruction Emission
    // =========================================================================
    let is_loop_header = compute_loop_headers(func);
    let mut line_records: Vec<LineRecord> = Vec::new();
    let mut last_loc = ir::SourceLoc::NONE;

    for (b_idx, block) in func.blocks.iter().enumerate() {
        // Align loop-header basic blocks to a 32-byte uop-cache (DSB) boundary using canonical multi-byte NOPs
        // unless optimizing for size (`-Os` / `-Oz` / `opt(size)` / `opt(minsize)`):
        if !func.attrs.opt.is_size() && !func.attrs.no_prologue && is_loop_header[b_idx] {
            let rem = code.len() & 31;
            if rem != 0 {
                emit_x86_nop_pad(&mut code, 32 - rem);
            }
        }
        block_offsets[b_idx] = code.len();

        for &inst_val in &block.insts {
            let idx = inst_val.index();
            if folded[idx] {
                continue;
            }
            if let Some(&loc) = func.locs.get(idx) {
                if loc.is_present() && loc != last_loc {
                    line_records.push(LineRecord {
                        code_offset: code.len() as u32,
                        file_id: loc.file_id,
                        line: loc.line,
                        col: loc.col,
                    });
                    last_loc = loc;
                }
            }
            let node = func.insts[idx];

            if is_i128_op(func, &node) {
                emit_i128_inst(&mut code, func, &ra, inst_val, &node);
                continue;
            }

            let ctx = LowerCtx {
                target,
                func,
                sym_uses_got,
                sym_is_tls,
                tls_index_sym,
                unwind_resume_sym,
                emutls_get_addr_sym,
                ra: &ra,
                folded: &folded,
                saved_gprs: &saved_gprs,
                saved_vecs: &saved_vecs,
                has_dyn_alloc,
                fp_scratch0,
                fp_scratch1,
                b_idx,
                code: &mut code,
                relocs: &mut relocs,
                patches: &mut patches,
                pending_call_sites: &mut pending_call_sites,
                jump_table_patches: &mut jump_table_patches,
            };
            match node.op {
                ir::Opcode::Tombstone | ir::Opcode::BlockParam | ir::Opcode::ResultProj => {}
                ir::Opcode::Const
                | ir::Opcode::PtrAdd
                | ir::Opcode::Add
                | ir::Opcode::Sub
                | ir::Opcode::PtrDiff
                | ir::Opcode::Mul
                | ir::Opcode::Neg
                | ir::Opcode::Abs
                | ir::Opcode::DivS
                | ir::Opcode::DivU
                | ir::Opcode::RemS
                | ir::Opcode::RemU
                | ir::Opcode::DivRemS
                | ir::Opcode::DivRemU
                | ir::Opcode::AddOvfS
                | ir::Opcode::AddOvfU
                | ir::Opcode::SubOvfS
                | ir::Opcode::SubOvfU
                | ir::Opcode::MulOvfS
                | ir::Opcode::MulOvfU
                | ir::Opcode::MulWideS
                | ir::Opcode::MulWideU
                | ir::Opcode::AddSatS
                | ir::Opcode::AddSatU
                | ir::Opcode::SubSatS
                | ir::Opcode::SubSatU
                | ir::Opcode::AddCarry
                | ir::Opcode::SubBorrow => alu::lower_alu(ctx, inst_val, node),
                ir::Opcode::And
                | ir::Opcode::Or
                | ir::Opcode::Xor
                | ir::Opcode::Shl
                | ir::Opcode::ShrU
                | ir::Opcode::ShrS
                | ir::Opcode::Not
                | ir::Opcode::ExtU
                | ir::Opcode::ExtS
                | ir::Opcode::Trunc
                | ir::Opcode::PtrToInt
                | ir::Opcode::PtrFromInt
                | ir::Opcode::Bitcast
                | ir::Opcode::AndNot
                | ir::Opcode::OrNot
                | ir::Opcode::XorNot
                | ir::Opcode::MinS
                | ir::Opcode::MinU
                | ir::Opcode::MaxS
                | ir::Opcode::MaxU
                | ir::Opcode::Fshl
                | ir::Opcode::Fshr
                | ir::Opcode::Rotl
                | ir::Opcode::Rotr
                | ir::Opcode::Clz
                | ir::Opcode::Ctz
                | ir::Opcode::Popcnt
                | ir::Opcode::ByteSwap
                | ir::Opcode::BitReverse
                | ir::Opcode::ICmp
                | ir::Opcode::Select
                | ir::Opcode::Clmul => bitops::lower_bitops(ctx, inst_val, node),
                ir::Opcode::FAdd
                | ir::Opcode::FSub
                | ir::Opcode::FMul
                | ir::Opcode::FDiv
                | ir::Opcode::FMin
                | ir::Opcode::FMax
                | ir::Opcode::FSqrt
                | ir::Opcode::FFloor
                | ir::Opcode::FCeil
                | ir::Opcode::FTrunc
                | ir::Opcode::FNearest
                | ir::Opcode::FloatPromote
                | ir::Opcode::FloatDemote
                | ir::Opcode::FloatFromIntS
                | ir::Opcode::FloatFromIntU
                | ir::Opcode::FromFloatTruncS
                | ir::Opcode::FromFloatSatS
                | ir::Opcode::FromFloatTruncU
                | ir::Opcode::FromFloatSatU
                | ir::Opcode::FCmp
                | ir::Opcode::FFma
                | ir::Opcode::FCopysign
                | ir::Opcode::V128Splat
                | ir::Opcode::V128ExtractLane
                | ir::Opcode::V128ReplaceLane
                | ir::Opcode::V128Add
                | ir::Opcode::V128Sub
                | ir::Opcode::V128Mul
                | ir::Opcode::V128Fma
                | ir::Opcode::V128Bitselect
                | ir::Opcode::V128Bitmask
                | ir::Opcode::V128ReduceAdd
                | ir::Opcode::V128Swizzle
                | ir::Opcode::V128Shuffle
                | ir::Opcode::V128ReduceMin
                | ir::Opcode::V128ReduceMax => fp_simd::lower_fp_simd(ctx, inst_val, node),
                ir::Opcode::PtrSym
                | ir::Opcode::StackSlot
                | ir::Opcode::MemCopy
                | ir::Opcode::MemFill
                | ir::Opcode::MemFence
                | ir::Opcode::SpinHint
                | ir::Opcode::MemPrefetch
                | ir::Opcode::FrameAddr
                | ir::Opcode::ReturnAddr
                | ir::Opcode::AtomicLoad
                | ir::Opcode::AtomicStore
                | ir::Opcode::AtomicCas
                | ir::Opcode::AtomicRmw
                | ir::Opcode::Load
                | ir::Opcode::LoadExt
                | ir::Opcode::Store
                | ir::Opcode::StackAllocDyn => mem::lower_mem(ctx, inst_val, node),
                ir::Opcode::Call
                | ir::Opcode::CallIndirect
                | ir::Opcode::BrTable
                | ir::Opcode::Br
                | ir::Opcode::BrIf
                | ir::Opcode::Ret
                | ir::Opcode::Trap
                | ir::Opcode::TailCall
                | ir::Opcode::TailCallIndirect
                | ir::Opcode::VaStart
                | ir::Opcode::VaArg
                | ir::Opcode::VaEnd
                | ir::Opcode::CallUnwind
                | ir::Opcode::ResumeUnwind => ctl::lower_ctl(ctx, inst_val, node),
                ir::Opcode::InlineAsm => asm::lower_inline_asm(ctx, inst_val, node),
                ir::Opcode::Gpu | ir::Opcode::FMath | ir::Opcode::TargetIntrinsic => panic!(
                    "`{}` is a GPU operation; verify_module rejects it on CPU targets",
                    node.op.op_name()
                ),
            }
        }
    }

    // =========================================================================
    // 3. Patch Intra-Function Branch Displacements
    // =========================================================================
    for patch in patches {
        let target_off = block_offsets[patch.target_block.index()] as i32;
        let next_ip = patch.next_ip_offset as i32;
        let rel32 = target_off - next_ip;
        code[patch.disp32_offset..patch.disp32_offset + 4].copy_from_slice(&rel32.to_le_bytes());
    }
    for (entry_off, table_base, target_bb) in jump_table_patches {
        let rel32 = (block_offsets[target_bb.index()] as i32) - (table_base as i32);
        code[entry_off..entry_off + 4].copy_from_slice(&rel32.to_le_bytes());
    }

    let call_sites: Vec<CallSiteUnwind> = pending_call_sites
        .into_iter()
        .map(|(call_offset, call_len, lp_bb)| CallSiteUnwind {
            call_offset,
            call_len,
            landing_pad_offset: block_offsets[lp_bb.index()] as u32,
        })
        .collect();

    CompiledFunction {
        code,
        relocs,
        regalloc: ra,
        line_records,
        prologue_size,
        total_stack_alloc,
        uses_fp,
        saved_regs: unwind_saved_regs,
        call_sites,
    }
}


struct LowerCtx<'a> {
    target: ir::Target,
    func: &'a ir::Function,
    sym_uses_got: &'a [bool],
    sym_is_tls: &'a [bool],
    tls_index_sym: Option<ir::Sym>,
    unwind_resume_sym: Option<ir::Sym>,
    emutls_get_addr_sym: Option<ir::Sym>,
    ra: &'a RegAllocResult,
    folded: &'a [bool],
    saved_gprs: &'a [Gpr],
    saved_vecs: &'a [SimdReg],
    has_dyn_alloc: bool,
    fp_scratch0: SimdReg,
    fp_scratch1: SimdReg,
    b_idx: usize,
    code: &'a mut Vec<u8>,
    relocs: &'a mut Vec<Reloc>,
    patches: &'a mut Vec<BranchPatch>,
    pending_call_sites: &'a mut Vec<(u32, u32, ir::Block)>,
    jump_table_patches: &'a mut Vec<(usize, usize, ir::Block)>,
}

/// Identifies loop-header basic blocks (`b > 0` targeted by a backedge from some block `src >= b`).
fn compute_loop_headers(func: &ir::Function) -> Vec<bool> {
    let n = func.blocks.len();
    let mut headers = vec![false; n];
    for (src, block) in func.blocks.iter().enumerate() {
        let Some(&last_val) = block.insts.last() else {
            continue;
        };
        let term = func.insts[last_val.index()];
        match term.op {
            ir::Opcode::Br => {
                let dst = term.args[0] as usize;
                if dst > 0 && dst <= src && dst < n {
                    headers[dst] = true;
                }
            }
            ir::Opcode::BrIf => {
                let t = &func.br_if_targets[term.args[1] as usize];
                for dst in [t.then_bb.index(), t.else_bb.index()] {
                    if dst > 0 && dst <= src && dst < n {
                        headers[dst] = true;
                    }
                }
            }
            ir::Opcode::BrTable => {
                let tbl = &func.br_tables[term.args[1] as usize];
                if tbl.default_bb.index() > 0 && tbl.default_bb.index() <= src && tbl.default_bb.index() < n {
                    headers[tbl.default_bb.index()] = true;
                }
                for &(_, bb) in &tbl.cases {
                    let dst = bb.index();
                    if dst > 0 && dst <= src && dst < n {
                        headers[dst] = true;
                    }
                }
            }
            ir::Opcode::CallUnwind => {
                let u = &func.call_unwinds[term.args[1] as usize];
                for dst in [u.normal_bb.index(), u.unwind_bb.index()] {
                    if dst > 0 && dst <= src && dst < n {
                        headers[dst] = true;
                    }
                }
            }
            _ => {}
        }
    }
    headers
}

/// Emits `len` bytes of Intel/AMD recommended canonical multi-byte NOP encodings (`1..=9` bytes per NOP).
fn emit_x86_nop_pad(code: &mut Vec<u8>, mut len: usize) {
    const NOPS: [&[u8]; 10] = [
        &[],
        &[0x90],
        &[0x66, 0x90],
        &[0x0F, 0x1F, 0x00],
        &[0x0F, 0x1F, 0x40, 0x00],
        &[0x0F, 0x1F, 0x44, 0x00, 0x00],
        &[0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00],
        &[0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00],
        &[0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
        &[0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
    ];
    while len > 0 {
        let chunk = len.min(9);
        code.extend_from_slice(NOPS[chunk]);
        len -= chunk;
    }
}

/// Windows commits a thread's stack one page at a time, through a guard page
/// just below the committed part. A frame of a page or more must touch each
/// page on the way down, or its first access may skip past the guard page.
const WIN_PAGE: u32 = 4096;

/// `sub rsp, bytes`, touching every page it crosses (what `__chkstk` does):
/// a few pages unrolled, more in a loop counted in R11, which the Win64
/// convention leaves free on entry.
fn emit_windows_stack_probes(code: &mut Vec<u8>, bytes: u32) {
    // `test qword ptr [rsp], rsp`: reads the page, writes nothing.
    const TOUCH: [u8; 4] = [0x48, 0x85, 0x24, 0x24];
    let pages = bytes / WIN_PAGE;
    let rest = bytes % WIN_PAGE;
    if pages <= 4 {
        for _ in 0..pages {
            emit(code, encode::sub64_ri(Gpr::Rsp, WIN_PAGE as i32));
            code.extend_from_slice(&TOUCH);
        }
    } else {
        // mov r11d, pages
        code.extend_from_slice(&[0x41, 0xBB]);
        code.extend_from_slice(&pages.to_le_bytes());
        let top = code.len();
        emit(code, encode::sub64_ri(Gpr::Rsp, WIN_PAGE as i32));
        code.extend_from_slice(&TOUCH);
        // dec r11; jnz top
        code.extend_from_slice(&[0x49, 0xFF, 0xCB]);
        let back = top as i64 - (code.len() as i64 + 2);
        code.extend_from_slice(&[0x75, back as i8 as u8]);
    }
    if rest > 0 {
        emit(code, encode::sub64_ri(Gpr::Rsp, rest as i32));
    }
}

/// Restores RSP to its value at the end of the prologue in a function with a frame pointer,
/// wherever a dynamic allocation left it: RBP points at the frame record, and the other
/// callee-saved pushes and the fixed frame lie below it.
pub(super) fn restore_sp_from_fp(code: &mut Vec<u8>, ra: &RegAllocResult) {
    emit(code, encode::lea64(Gpr::Rsp, MemoryOperand::base_disp(Gpr::Rbp, -fp_to_sp_bytes(ra))));
}
