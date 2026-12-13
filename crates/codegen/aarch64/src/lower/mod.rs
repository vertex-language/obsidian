//! AArch64 (`A64`) instruction selection, inline barrel-shifter fusion, `LDP`/`STP` 128-bit pairing,
//! `LogicalImm` bitmask encoding, `CBZ`/`CBNZ` flagless branching, and 32-bit word emission.

mod alu;
mod asm;
mod bitops;
mod ctl;
mod fp_simd;
mod helpers;
mod i128;
mod mem;
mod module;
pub(crate) mod par;

pub use module::compile_module;

use helpers::*;
use i128::*;

use alloc::vec;
use alloc::vec::Vec;
use obsidian_abi::AbiSig;
use obsidian_ir as ir;
use obsidian_isa_aarch64::{
    addr::{LogicalImm, PairOffset7, Shift},
    cond::CondCode,
    encode::{self, EncodedInst},
    regs::{Gpr, GprOrSp, GprOrXzr, VecReg},
    uarch,
};
use obsidian_obj::{CallSiteUnwind, LineRecord, Reloc, RelocKind, SectionId};
use obsidian_regalloc::{allocate_registers_with_tls, RegAllocResult};

/// Output of compiling a single [`ir::Function`] to AArch64 (`A64`) machine code.
#[derive(Clone, Debug)]
pub struct CompiledFunction {
    /// Raw Little-Endian `A64` machine bytes (always a multiple of 4 bytes).
    pub code: Vec<u8>,
    /// Relocations referencing module symbols, with `offset` relative to the start of `code`.
    pub relocs: Vec<Reloc>,
    /// Register allocation and stack frame layout used for this function.
    pub regalloc: RegAllocResult,
    /// Per-instruction code-offset-to-source-line records (offsets relative to `code`).
    pub line_records: Vec<LineRecord>,
    /// Byte length of the emitted function prologue.
    pub prologue_size: u16,
    /// Total stack frame bytes allocated by the prologue (including saved FP/LR and callee-saved pairs).
    pub total_stack_alloc: u32,
    /// `true` if FP/LR were saved in the prologue.
    pub uses_fp: bool,
    /// Callee-saved DWARF registers and CFA-relative offsets `(dwarf_reg, cfa_off)`.
    pub saved_regs: Vec<(u8, i32)>,
    /// Unwinding call-site landing pad descriptors emitted by `CallUnwind`.
    pub call_sites: Vec<CallSiteUnwind>,
}

#[derive(Copy, Clone)]
enum BranchPatchKind {
    /// 26-bit unconditional branch `B` (`bits 0..26`).
    B26,
    /// 19-bit conditional branch `B.cond` (`bits 5..24`, preserving cond in `0..4`).
    BCond19,
    /// 19-bit compare-and-branch `CBZ` / `CBNZ` (`bits 5..24`, preserving Rt in `0..5`).
    Cbz19,
}

struct BranchPatch {
    /// Byte offset of the 4-byte branch instruction in `code`.
    inst_offset: usize,
    kind: BranchPatchKind,
    target_block: ir::Block,
}

/// Compiles a single [`ir::Function`] into 32-bit Little-Endian `A64` machine code.
pub fn compile_function(target: ir::Target, func: &ir::Function) -> CompiledFunction {
    compile_function_with_info(target, func, &[], &[], None, None, None)
}

/// Compiles a single [`ir::Function`] into 32-bit Little-Endian `A64` machine code,
/// emitting GOT-indirect loads for any symbol index marked `true` in `sym_uses_got`.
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
    let ra = allocate_registers_with_tls(target, func, sym_is_tls);
    let mut pending_call_sites: Vec<(u32, u32, ir::Block)> = Vec::new();
    let mut jump_table_patches: Vec<(usize, usize, ir::Block)> = Vec::new();
    let mut code = Vec::with_capacity(func.insts.len() * 4 + 16);
    let mut relocs = Vec::new();
    let mut block_offsets = vec![0usize; func.blocks.len()];
    let mut patches: Vec<BranchPatch> = Vec::new();

    let folded = compute_folded_nodes(func);

    // Collect callee-saved GPRs modified by this function:
    let mut saved_gprs: Vec<Gpr> = Vec::new();
    for reg in Gpr::ALL {
        if (ra.dirty_callee_saved_mask & (1u32 << (reg as u8))) != 0 {
            saved_gprs.push(reg);
        }
    }
    // Collect callee-saved FP/SIMD registers (`D8..D15`) modified by this function:
    let mut saved_vecs: Vec<VecReg> = Vec::new();
    for hw in 0..32u8 {
        if (ra.dirty_callee_saved_vec_mask & (1u32 << hw)) != 0 {
            if let Some(vreg) = obsidian_abi::ArgLoc::float_vec(hw).as_aarch64_vec() {
                saved_vecs.push(vreg);
            }
        }
    }

    let has_dyn_alloc = func.insts.iter().any(|n| n.op == ir::Opcode::StackAllocDyn);
    let needs_fp_lr_save =
        !func.attrs.no_prologue && (!ra.is_leaf || !saved_gprs.is_empty() || has_dyn_alloc);

    // =========================================================================
    // 1. Function Prologue
    // =========================================================================
    let mut unwind_saved_regs: Vec<(u8, i32)> = Vec::new();
    let mut total_stack_alloc: u32 = 0;

    if !func.attrs.no_prologue {
        if needs_fp_lr_save {
            // Save FP (X29) and LR (X30) via `stp x29, x30, [sp, #-16]!`
            let neg16 = PairOffset7::try_new_64(-16).unwrap();
            emit(&mut code, encode::stp64_pre(
                GprOrXzr::Gpr(Gpr::FP),
                GprOrXzr::Gpr(Gpr::LR),
                GprOrSp::Sp,
                neg16,
            ));
            total_stack_alloc += 16;
            unwind_saved_regs.push((29, -16));
            unwind_saved_regs.push((30, -8));
            // `mov x29, sp`: x29 points at the frame record (the saved x29
            // and x30), so debuggers and crash reports can walk the stack.
            emit(&mut code, encode::mov_gpr_sp(Gpr::FP));
        }
        let neg16 = PairOffset7::try_new_64(-16).unwrap();
        for pair in saved_gprs.chunks(2) {
            let r0 = pair[0];
            let r1 = pair.get(1).copied();
            emit(&mut code, encode::stp64_pre(
                GprOrXzr::Gpr(r0),
                r1.map_or(GprOrXzr::Xzr, GprOrXzr::Gpr),
                GprOrSp::Sp,
                neg16,
            ));
            total_stack_alloc += 16;
            unwind_saved_regs.push((r0 as u8, -(total_stack_alloc as i32)));
            if let Some(r1) = r1 {
                unwind_saved_regs.push((r1 as u8, -(total_stack_alloc as i32) + 8));
            }
        }
        if ra.frame.sp_sub_bytes > 0 {
            if target.os == ir::Os::Windows && ra.frame.sp_sub_bytes >= WIN_PAGE {
                emit_windows_stack_probes(&mut code, ra.frame.sp_sub_bytes);
            } else {
                emit_sp_adjust(&mut code, true, ra.frame.sp_sub_bytes);
            }
            total_stack_alloc += ra.frame.sp_sub_bytes;
        }
        for (vi, &vreg) in saved_vecs.iter().enumerate() {
            let sp_off = ra.sp_offset_for_local(ra.vec_save_local_offset + (vi as u32) * 8);
            emit_aarch64_fp_store(&mut code, vreg, GprOrSp::Sp, sp_off, ir::Type::F64);
        }
    }
    let prologue_size = code.len().min(u16::MAX as usize) as u16;

    // Move any call-spanning entry parameters into their promoted callee-saved registers or spill slots:
    for (i, &param_val) in func.blocks[0].params.iter().enumerate() {
        let p_ty = func.insts[param_val.index()].ty;
        let p_ext = func.param_attr(i).ext;
        if let Some(abi_reg) = ra.abi.params[i].as_aarch64_gpr() {
            if let Some(assigned) = ra.loc(param_val).as_aarch64_gpr() {
                if assigned != abi_reg {
                    emit(&mut code, encode::mov64_rr(assigned, abi_reg));
                }
                if p_ext != ir::ArgExt::None && matches!(p_ty, ir::Type::I1 | ir::Type::I8 | ir::Type::I16) {
                    let _ = normalize_subword_aarch64(
                        &mut code,
                        assigned,
                        assigned,
                        p_ty,
                        p_ext == ir::ArgExt::Sext,
                    );
                }
            } else {
                if p_ext != ir::ArgExt::None && matches!(p_ty, ir::Type::I1 | ir::Type::I8 | ir::Type::I16) {
                    let _ = normalize_subword_aarch64(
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
        } else if let Some(abi_vec) = ra.abi.params[i].as_aarch64_vec() {
            if let Some(assigned) = ra.loc(param_val).as_aarch64_vec() {
                if assigned != abi_vec {
                    if func.insts[param_val.index()].ty == ir::Type::V128 {
                        emit(&mut code, encode::orr_16b(assigned, abi_vec, abi_vec));
                    } else {
                        emit(&mut code, encode::fmov_f64_rr(assigned, abi_vec));
                    }
                }
            } else {
                commit_dst_vec(&mut code, func, &ra, param_val, abi_vec);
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
        // Align loop-header basic blocks to a 16-byte (4-instruction fetch bundle) boundary
        // unless optimizing for size (`-Os` / `-Oz` / `opt(size)` / `opt(minsize)`):
        if !func.attrs.opt.is_size() && !func.attrs.no_prologue && is_loop_header[b_idx] {
            while (code.len() & 15) != 0 {
                emit(&mut code, encode::nop());
            }
        }
        block_offsets[b_idx] = code.len();
        let inst_list = &block.insts;
        let mut i = 0usize;

        while i < inst_list.len() {
            let inst_val = inst_list[i];
            let idx = inst_val.index();
            if folded[idx] {
                i += 1;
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

            // --- Adjacent 64-Bit Load Pair (`LDP`) Fusion Check ---
            if node.op == ir::Opcode::Load
                && matches!(node.ty, ir::Type::I64 | ir::Type::Ptr)
                && i + 1 < inst_list.len()
            {
                let next_val = inst_list[i + 1];
                let next_node = func.insts[next_val.index()];
                if !folded[next_val.index()]
                    && next_node.op == ir::Opcode::Load
                    && matches!(next_node.ty, ir::Type::I64 | ir::Type::Ptr)
                    && node.args[0] == next_node.args[0]
                    && ra.loc(inst_val).as_aarch64_gpr().is_some()
                    && ra.loc(next_val).as_aarch64_gpr().is_some()
                {
                    let rt1 = gpr_of(&ra, inst_val);
                    let rt2 = gpr_of(&ra, next_val);
                    let (base_reg, base_off) =
                        resolve_base_and_offset(&mut code, func, &ra, &folded, ir::Value(node.args[0]), 0);
                    // Full `i32` offsets: stack slots in frames over 32 KiB must not wrap.
                    let off1 = base_off + (node.aux16 as i32);
                    let off2 = base_off + (next_node.aux16 as i32);
                    if let Some(pair_off) = uarch::can_fuse_into_ldp64(
                        rt1,
                        rt2,
                        base_reg,
                        off1,
                        off2,
                        false,
                    ) {
                        emit(
                            &mut code,
                            encode::ldp64_offset(
                                GprOrXzr::Gpr(rt1),
                                GprOrXzr::Gpr(rt2),
                                base_reg,
                                pair_off,
                            ),
                        );
                        i += 2; // Consumed both loads in 1 128-bit `LDP` instruction!
                        continue;
                    }
                }
            }

            // --- Adjacent 64-Bit Store Pair (`STP`) Fusion Check ---
            if node.op == ir::Opcode::Store && i + 1 < inst_list.len() {
                let next_val = inst_list[i + 1];
                let next_node = func.insts[next_val.index()];
                let v1 = ir::Value(node.args[1]);
                let v2 = ir::Value(next_node.args[1]);
                let ty1 = if node.ty != ir::Type::Void { node.ty } else { func.insts[v1.index()].ty };
                let ty2 = if next_node.ty != ir::Type::Void { next_node.ty } else { func.insts[v2.index()].ty };
                if next_node.op == ir::Opcode::Store
                    && node.args[0] == next_node.args[0]
                    && matches!(ty1, ir::Type::I64 | ir::Type::Ptr)
                    && matches!(ty2, ir::Type::I64 | ir::Type::Ptr)
                    && ra.loc(v1).as_aarch64_gpr().is_some()
                    && ra.loc(v2).as_aarch64_gpr().is_some()
                {
                    let (base_reg, base_off) =
                        resolve_base_and_offset(&mut code, func, &ra, &folded, ir::Value(node.args[0]), 0);
                    // Full `i32` offsets: stack slots in frames over 32 KiB must not wrap.
                    let off1 = base_off + (node.aux16 as i32);
                    let off2 = base_off + (next_node.aux16 as i32);
                    if let Some(pair_off) = uarch::can_fuse_into_stp64(off1, off2) {
                        let rt1 = GprOrXzr::Gpr(gpr_of(&ra, v1));
                        let rt2 = GprOrXzr::Gpr(gpr_of(&ra, v2));
                        emit(&mut code, encode::stp64_offset(rt1, rt2, base_reg, pair_off));
                        i += 2; // Consumed both stores in 1 128-bit `STP` instruction!
                        continue;
                    }
                }
            }

            if is_i128_op(func, &node) {
                emit_i128_inst(&mut code, func, &ra, inst_val, &node);
                i += 1;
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
                needs_fp_lr_save,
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
                | ir::Opcode::DivU
                | ir::Opcode::DivS
                | ir::Opcode::RemU
                | ir::Opcode::RemS
                | ir::Opcode::DivRemU
                | ir::Opcode::DivRemS
                | ir::Opcode::Neg
                | ir::Opcode::Abs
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
                | ir::Opcode::BitReverse
                | ir::Opcode::ByteSwap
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

            i += 1;
        }
    }

    // =========================================================================
    // 3. Patch Intra-Function Branch Displacements (in 4-Byte Words)
    // =========================================================================
    for patch in patches {
        let target_byte_off = block_offsets[patch.target_block.index()] as i32;
        let inst_byte_off = patch.inst_offset as i32;
        let delta_words = (target_byte_off - inst_byte_off) / 4;
        let mut word = u32::from_le_bytes([
            code[patch.inst_offset],
            code[patch.inst_offset + 1],
            code[patch.inst_offset + 2],
            code[patch.inst_offset + 3],
        ]);
        match patch.kind {
            BranchPatchKind::B26 => {
                word = (word & 0xFC00_0000) | ((delta_words as u32) & 0x03FF_FFFF);
            }
            BranchPatchKind::BCond19 | BranchPatchKind::Cbz19 => {
                word = (word & 0xFF00_001F) | (((delta_words as u32) & 0x7_FFFF) << 5);
            }
        }
        code[patch.inst_offset..patch.inst_offset + 4].copy_from_slice(&word.to_le_bytes());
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
        uses_fp: needs_fp_lr_save,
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
    saved_vecs: &'a [VecReg],
    has_dyn_alloc: bool,
    needs_fp_lr_save: bool,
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

/// Windows commits a thread's stack one page at a time, through a guard page
/// just below the committed part. A frame of a page or more must touch each
/// page on the way down, or its first access may skip past the guard page.
const WIN_PAGE: u32 = 4096;

/// `sub sp, sp, bytes`, storing to every page it crosses (what `__chkstk`
/// does): a few pages unrolled, more in a loop counted in X16, which calls
/// leave free on entry.
fn emit_windows_stack_probes(code: &mut Vec<u8>, bytes: u32) {
    // sub sp, sp, #1, lsl #12
    const SUB_PAGE: u32 = 0xD140_07FF;
    // str xzr, [sp]
    const TOUCH: u32 = 0xF900_03FF;
    let word = |code: &mut Vec<u8>, w: u32| code.extend_from_slice(&w.to_le_bytes());
    let pages = bytes / WIN_PAGE;
    let rest = bytes % WIN_PAGE;
    if pages <= 4 {
        for _ in 0..pages {
            word(code, SUB_PAGE);
            word(code, TOUCH);
        }
    } else {
        // movz x16, #pages (a frame under 256 MiB)
        word(code, 0xD280_0010 | ((pages & 0xFFFF) << 5));
        let top = code.len();
        word(code, SUB_PAGE);
        word(code, TOUCH);
        // subs x16, x16, #1
        word(code, 0xF100_0610);
        // b.ne top
        let back = ((top as i64 - code.len() as i64) / 4) as i32;
        word(code, 0x5400_0001 | (((back as u32) & 0x7FFFF) << 5));
    }
    if rest > 0 {
        emit_sp_adjust(code, true, rest);
    }
}
