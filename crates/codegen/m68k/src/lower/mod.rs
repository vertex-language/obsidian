//! Motorola 680x0 (`M68k` Big-Endian, split `D0..D7` / `A0..A7`) `.obs` IR instruction lowering.

mod helpers;
mod module;

pub use module::compile_module;

use helpers::*;

use alloc::vec;
use alloc::vec::Vec;

use obsidian_abi::{compute_abi_sig, ArgLoc, RegBank};
use obsidian_ir as ir;
use obsidian_isa_m68k::addr::EffAddr;
use obsidian_isa_m68k::cond::CondCode;
use obsidian_isa_m68k::encode::{self, EncodedInst};
use obsidian_isa_m68k::regs::{AddrReg, DataReg, OpSize, RegListMask};
use obsidian_obj::{LineRecord, Reloc, RelocKind, SectionId};
use obsidian_regalloc::{allocate_registers, RegAllocResult};

const SCRATCH_D: DataReg = DataReg::D7;
const SCRATCH_A: AddrReg = AddrReg::A5;
const FP: AddrReg = AddrReg::A6;
const SP: AddrReg = AddrReg::A7;

/// Compiled Motorola 680x0 (`M68k`) function bytes, relocations, and unwind/line metadata.
#[derive(Clone, Debug)]
pub struct CompiledFunction {
    pub code: Vec<u8>,
    pub relocs: Vec<Reloc>,
    pub line_records: Vec<LineRecord>,
    pub prologue_size: u16,
    pub total_stack_alloc: u32,
    pub uses_fp: bool,
    pub saved_regs: Vec<(u8, i32)>,
}

struct BranchPatch {
    /// Byte offset of the 4-byte `bcc.w` instruction (its 2-byte BE rel16 starts at `+2`).
    inst_offset: usize,
    target_block: ir::Block,
}

#[inline]
/// Compiles a single [`ir::Function`] into Big-Endian Motorola 680x0 (`M68k`) machine code.
pub fn compile_function(target: ir::Target, func: &ir::Function) -> CompiledFunction {
    let ra = allocate_registers(target, func);
    let mut code = Vec::with_capacity(func.insts.len() * 4 + 32);
    let mut relocs = Vec::new();
    let mut line_records = Vec::new();
    let mut branch_patches: Vec<BranchPatch> = Vec::new();
    let mut block_offsets = vec![0usize; func.blocks.len()];

    let raw_dirty = (ra.dirty_callee_saved_mask & 0x3CFC) as u16;
    let has_locals_or_calls = !ra.is_leaf || ra.liveness.static_slot_bytes > 0 || ra.frame.sp_sub_bytes > 0;
    let has_stack_params = ra.abi.params.iter().any(|p| matches!(p, ArgLoc::Stack { .. }));
    let uses_scratch = func.insts.iter().any(|n| {
        matches!(
            n.op,
            ir::Opcode::DivS
                | ir::Opcode::RemS
                | ir::Opcode::DivU
                | ir::Opcode::RemU
                | ir::Opcode::ICmp
                | ir::Opcode::Select
                | ir::Opcode::PtrSym
                | ir::Opcode::Call
                | ir::Opcode::CallIndirect
                | ir::Opcode::BrIf
                | ir::Opcode::BrTable
        )
    });
    let save_mask_bits: u16 = if func.attrs.no_prologue {
        0
    } else if has_locals_or_calls || raw_dirty != 0 || uses_scratch {
        raw_dirty | (1 << 7) | (1 << 13) // D7 + A5
    } else {
        0
    };
    let save_mask = RegListMask(save_mask_bits);
    let needs_link = !func.attrs.no_prologue && (has_locals_or_calls || has_stack_params || save_mask_bits != 0);
    let local_bytes = (ra.frame.sp_sub_bytes + 3) & !3;

    // --- Prologue ---
    let mut saved_regs = Vec::new();
    if needs_link {
        emit(&mut code, encode::link_w(FP, -(local_bytes as i16)));
        if save_mask_bits != 0 {
            emit(&mut code, encode::movem_to_mem(true, save_mask, EffAddr::AddrPreDec(SP)));
            let mut off = -(local_bytes as i32) - 4;
            for r in 0..16u8 {
                if (save_mask_bits & (1 << r)) != 0 {
                    saved_regs.push((r, off));
                    off -= 4;
                }
            }
        }
    }
    let prologue_size = code.len() as u16;

    for (pi, &param_val) in func.blocks[0].params.iter().enumerate() {
        let abi_loc = ra.abi.params[pi];
        let alloc_loc = ra.loc(param_val);
        if abi_loc != alloc_loc {
            match abi_loc {
                ArgLoc::Reg { bank: RegBank::Gpr, hw_reg } => {
                    store_dreg(&mut code, &ra, param_val, dreg(hw_reg));
                }
                ArgLoc::Reg { bank: RegBank::Addr, hw_reg } => {
                    store_areg(&mut code, &ra, param_val, areg(hw_reg));
                }
                ArgLoc::Stack { offset, .. } => {
                    let arg_ea = EffAddr::AddrDisp16(FP, (offset + 4) as i16);
                    if matches!(alloc_loc, ArgLoc::Reg { bank: RegBank::Addr, .. }) {
                        let dst = dst_areg(&ra, param_val, SCRATCH_A);
                        emit(&mut code, encode::movea(OpSize::Long, arg_ea, dst));
                        store_areg(&mut code, &ra, param_val, dst);
                    } else {
                        let dst = dst_dreg(&ra, param_val, SCRATCH_D);
                        emit(&mut code, encode::move_ea_ea(OpSize::Long, arg_ea, EffAddr::DataDirect(dst)));
                        store_dreg(&mut code, &ra, param_val, dst);
                    }
                }
                _ => {}
            }
        }
    }

    let emit_epilogue = |code: &mut Vec<u8>| {
        if needs_link {
            if save_mask_bits != 0 {
                emit(code, encode::movem_from_mem(true, EffAddr::AddrPostInc(SP), save_mask));
            }
            emit(code, encode::unlk(FP));
        }
        emit(code, encode::rts());
    };

    // --- Lower Basic Blocks ---
    for (b_idx, block) in func.blocks.iter().enumerate() {
        block_offsets[b_idx] = code.len();
        for &val in &block.insts {
            let node = func.insts[val.index()];
            if let Some(&loc) = func.locs.get(val.index()) {
                if loc.file_id != 0 {
                    line_records.push(LineRecord {
                        code_offset: code.len() as u32,
                        file_id: loc.file_id,
                        line: loc.line,
                        col: loc.col,
                    });
                }
            }

            match node.op {
                ir::Opcode::Tombstone
                | ir::Opcode::BlockParam
                | ir::Opcode::ResultProj
                | ir::Opcode::MemFence => {}

                ir::Opcode::Const => {
                    let v = func.const_bits(val).unwrap_or(0) as i32;
                    if matches!(ra.loc(val), ArgLoc::Reg { bank: RegBank::Addr, .. }) {
                        let dst = dst_areg(&ra, val, SCRATCH_A);
                        emit(&mut code, encode::movea(OpSize::Long, EffAddr::Immediate(v as u32), dst));
                        store_areg(&mut code, &ra, val, dst);
                    } else {
                        let dst = dst_dreg(&ra, val, SCRATCH_D);
                        emit_const_dreg(&mut code, dst, v);
                        store_dreg(&mut code, &ra, val, dst);
                    }
                }

                ir::Opcode::Bitcast | ir::Opcode::PtrToInt | ir::Opcode::PtrFromInt => {
                    if matches!(ra.loc(val), ArgLoc::Reg { bank: RegBank::Addr, .. }) {
                        let a = load_areg(&mut code, &ra, ir::Value(node.args[0]), SCRATCH_A);
                        store_areg(&mut code, &ra, val, a);
                    } else {
                        let d = load_dreg(&mut code, &ra, ir::Value(node.args[0]), SCRATCH_D);
                        store_dreg(&mut code, &ra, val, d);
                    }
                }

                ir::Opcode::StackSlot => {
                    let rel_off = ra.liveness.slot_offsets[val.index()] as i32;
                    let dst = dst_areg(&ra, val, SCRATCH_A);
                    emit(&mut code, encode::lea(fp_slot_ea(rel_off), dst));
                    store_areg(&mut code, &ra, val, dst);
                }

                ir::Opcode::PtrSym => {
                    let sym = ir::Sym(node.args[0]);
                    let addend = node.args[1] as i32 as i64;
                    let dst = dst_areg(&ra, val, SCRATCH_A);
                    let inst_off = code.len() as u32;
                    emit(&mut code, encode::movea(OpSize::Long, EffAddr::Immediate(0), dst));
                    relocs.push(Reloc {
                        section: SectionId::Text,
                        offset: inst_off + 2,
                        sym,
                        kind: RelocKind::Abs32,
                        addend,
                    });
                    store_areg(&mut code, &ra, val, dst);
                }

                ir::Opcode::PtrAdd => {
                    let base = load_areg(&mut code, &ra, ir::Value(node.args[0]), SCRATCH_A);
                    let dst = dst_areg(&ra, val, SCRATCH_A);
                    if dst != base {
                        emit(&mut code, encode::movea(OpSize::Long, EffAddr::AddrDirect(base), dst));
                    }
                    if node.has_inline_imm1() {
                        emit(&mut code, encode::adda(true, EffAddr::Immediate(node.inline_imm1() as u32), dst));
                    } else {
                        let off = load_dreg(&mut code, &ra, ir::Value(node.args[1]), SCRATCH_D);
                        emit(&mut code, encode::adda(true, EffAddr::DataDirect(off), dst));
                    }
                    store_areg(&mut code, &ra, val, dst);
                }

                ir::Opcode::PtrDiff => {
                    let base = load_areg(&mut code, &ra, ir::Value(node.args[0]), SCRATCH_A);
                    let other = load_areg(&mut code, &ra, ir::Value(node.args[1]), SCRATCH_A);
                    let dst = dst_dreg(&ra, val, SCRATCH_D);
                    emit(&mut code, encode::move_ea_ea(OpSize::Long, EffAddr::AddrDirect(base), EffAddr::DataDirect(dst)));
                    emit(&mut code, encode::sub_ea_dn(OpSize::Long, EffAddr::AddrDirect(other), dst));
                    store_dreg(&mut code, &ra, val, dst);
                }

                ir::Opcode::Add => {
                    let lhs = load_dreg(&mut code, &ra, ir::Value(node.args[0]), SCRATCH_D);
                    let dst = dst_dreg(&ra, val, SCRATCH_D);
                    if node.has_inline_imm1() {
                        let imm = node.inline_imm1();
                        if dst != lhs {
                            emit(&mut code, encode::move_ea_ea(OpSize::Long, EffAddr::DataDirect(lhs), EffAddr::DataDirect(dst)));
                        }
                        if (1..=8).contains(&imm) {
                            emit(&mut code, encode::addq(OpSize::Long, imm as u8, EffAddr::DataDirect(dst)));
                        } else if (-8..=-1).contains(&imm) {
                            emit(&mut code, encode::subq(OpSize::Long, (-imm) as u8, EffAddr::DataDirect(dst)));
                        } else if imm != 0 {
                            emit(&mut code, encode::add_ea_dn(OpSize::Long, EffAddr::Immediate(imm as u32), dst));
                        }
                    } else {
                        let rhs_val = ir::Value(node.args[1]);
                        if dst == lhs {
                            let rhs = load_dreg(&mut code, &ra, rhs_val, SCRATCH_D);
                            emit(&mut code, encode::add_ea_dn(OpSize::Long, EffAddr::DataDirect(rhs), dst));
                        } else if matches!(ra.loc(rhs_val), ArgLoc::Reg { bank: RegBank::Gpr, hw_reg } if dreg(hw_reg) == dst) {
                            emit(&mut code, encode::add_ea_dn(OpSize::Long, EffAddr::DataDirect(lhs), dst));
                        } else {
                            emit(&mut code, encode::move_ea_ea(OpSize::Long, EffAddr::DataDirect(lhs), EffAddr::DataDirect(dst)));
                            let rhs = load_dreg(&mut code, &ra, rhs_val, SCRATCH_D);
                            emit(&mut code, encode::add_ea_dn(OpSize::Long, EffAddr::DataDirect(rhs), dst));
                        }
                    }
                    store_dreg(&mut code, &ra, val, dst);
                }

                ir::Opcode::Sub => {
                    let lhs = load_dreg(&mut code, &ra, ir::Value(node.args[0]), SCRATCH_D);
                    let dst = dst_dreg(&ra, val, SCRATCH_D);
                    if node.has_inline_imm1() {
                        let imm = node.inline_imm1();
                        if dst != lhs {
                            emit(&mut code, encode::move_ea_ea(OpSize::Long, EffAddr::DataDirect(lhs), EffAddr::DataDirect(dst)));
                        }
                        if (1..=8).contains(&imm) {
                            emit(&mut code, encode::subq(OpSize::Long, imm as u8, EffAddr::DataDirect(dst)));
                        } else if imm != 0 {
                            emit(&mut code, encode::sub_ea_dn(OpSize::Long, EffAddr::Immediate(imm as u32), dst));
                        }
                    } else {
                        let rhs_val = ir::Value(node.args[1]);
                        let rhs_clobbered = matches!(ra.loc(rhs_val), ArgLoc::Reg { bank: RegBank::Gpr, hw_reg } if dreg(hw_reg) == dst) && dst != lhs;
                        if rhs_clobbered {
                            let rhs = dreg(match ra.loc(rhs_val) { ArgLoc::Reg { hw_reg, .. } => hw_reg, _ => 0 });
                            emit(&mut code, encode::move_ea_ea(OpSize::Long, EffAddr::DataDirect(rhs), EffAddr::DataDirect(SCRATCH_D)));
                            emit(&mut code, encode::move_ea_ea(OpSize::Long, EffAddr::DataDirect(lhs), EffAddr::DataDirect(dst)));
                            emit(&mut code, encode::sub_ea_dn(OpSize::Long, EffAddr::DataDirect(SCRATCH_D), dst));
                        } else {
                            if dst != lhs {
                                emit(&mut code, encode::move_ea_ea(OpSize::Long, EffAddr::DataDirect(lhs), EffAddr::DataDirect(dst)));
                            }
                            let rhs = load_dreg(&mut code, &ra, rhs_val, SCRATCH_D);
                            emit(&mut code, encode::sub_ea_dn(OpSize::Long, EffAddr::DataDirect(rhs), dst));
                        }
                    }
                    store_dreg(&mut code, &ra, val, dst);
                }

                ir::Opcode::Mul => {
                    let lhs = load_dreg(&mut code, &ra, ir::Value(node.args[0]), SCRATCH_D);
                    let dst = dst_dreg(&ra, val, SCRATCH_D);
                    if dst != lhs {
                        emit(&mut code, encode::move_ea_ea(OpSize::Long, EffAddr::DataDirect(lhs), EffAddr::DataDirect(dst)));
                    }
                    if node.has_inline_imm1() {
                        emit(&mut code, encode::muls_l(EffAddr::Immediate(node.inline_imm1() as u32), dst));
                    } else {
                        let rhs = load_dreg(&mut code, &ra, ir::Value(node.args[1]), SCRATCH_D);
                        emit(&mut code, encode::muls_l(EffAddr::DataDirect(rhs), dst));
                    }
                    store_dreg(&mut code, &ra, val, dst);
                }

                ir::Opcode::DivS | ir::Opcode::RemS | ir::Opcode::DivU | ir::Opcode::RemU => {
                    let is_signed = matches!(node.op, ir::Opcode::DivS | ir::Opcode::RemS);
                    let want_rem = matches!(node.op, ir::Opcode::RemS | ir::Opcode::RemU);
                    let lhs = load_dreg(&mut code, &ra, ir::Value(node.args[0]), SCRATCH_D);
                    let dst = dst_dreg(&ra, val, SCRATCH_D);
                    if dst != lhs {
                        emit(&mut code, encode::move_ea_ea(OpSize::Long, EffAddr::DataDirect(lhs), EffAddr::DataDirect(dst)));
                    }
                    let rhs_ea = if node.has_inline_imm1() {
                        EffAddr::Immediate(node.inline_imm1() as u32)
                    } else {
                        match ra.loc(ir::Value(node.args[1])) {
                            ArgLoc::Reg { bank: RegBank::Gpr, hw_reg } => EffAddr::DataDirect(dreg(hw_reg)),
                            ArgLoc::Stack { offset, .. } => fp_slot_ea(offset),
                            _ => EffAddr::Immediate(1),
                        }
                    };
                    if is_signed {
                        emit(&mut code, encode::divs_l(rhs_ea, SCRATCH_D, dst));
                    } else {
                        emit(&mut code, encode::divu_l(rhs_ea, SCRATCH_D, dst));
                    }
                    let res = if want_rem { SCRATCH_D } else { dst };
                    store_dreg(&mut code, &ra, val, res);
                }

                ir::Opcode::Neg => {
                    let src = load_dreg(&mut code, &ra, ir::Value(node.args[0]), SCRATCH_D);
                    let dst = dst_dreg(&ra, val, SCRATCH_D);
                    if dst != src {
                        emit(&mut code, encode::move_ea_ea(OpSize::Long, EffAddr::DataDirect(src), EffAddr::DataDirect(dst)));
                    }
                    emit(&mut code, encode::neg(OpSize::Long, EffAddr::DataDirect(dst)));
                    store_dreg(&mut code, &ra, val, dst);
                }

                ir::Opcode::And | ir::Opcode::Or | ir::Opcode::Xor => {
                    let lhs = load_dreg(&mut code, &ra, ir::Value(node.args[0]), SCRATCH_D);
                    let dst = dst_dreg(&ra, val, SCRATCH_D);
                    if dst != lhs {
                        emit(&mut code, encode::move_ea_ea(OpSize::Long, EffAddr::DataDirect(lhs), EffAddr::DataDirect(dst)));
                    }
                    if node.has_inline_imm1() {
                        let imm = EffAddr::Immediate(node.inline_imm1() as u32);
                        match node.op {
                            ir::Opcode::And => emit(&mut code, encode::and_ea_dn(OpSize::Long, imm, dst)),
                            ir::Opcode::Or => emit(&mut code, encode::or_ea_dn(OpSize::Long, imm, dst)),
                            _ => {
                                emit_const_dreg(&mut code, SCRATCH_D, node.inline_imm1());
                                emit(&mut code, encode::eor_dn_ea(OpSize::Long, SCRATCH_D, EffAddr::DataDirect(dst)));
                            }
                        }
                    } else {
                        let rhs = load_dreg(&mut code, &ra, ir::Value(node.args[1]), SCRATCH_D);
                        match node.op {
                            ir::Opcode::And => emit(&mut code, encode::and_ea_dn(OpSize::Long, EffAddr::DataDirect(rhs), dst)),
                            ir::Opcode::Or => emit(&mut code, encode::or_ea_dn(OpSize::Long, EffAddr::DataDirect(rhs), dst)),
                            _ => emit(&mut code, encode::eor_dn_ea(OpSize::Long, rhs, EffAddr::DataDirect(dst))),
                        }
                    }
                    store_dreg(&mut code, &ra, val, dst);
                }

                ir::Opcode::Not => {
                    let src = load_dreg(&mut code, &ra, ir::Value(node.args[0]), SCRATCH_D);
                    let dst = dst_dreg(&ra, val, SCRATCH_D);
                    if dst != src {
                        emit(&mut code, encode::move_ea_ea(OpSize::Long, EffAddr::DataDirect(src), EffAddr::DataDirect(dst)));
                    }
                    emit(&mut code, encode::not(OpSize::Long, EffAddr::DataDirect(dst)));
                    store_dreg(&mut code, &ra, val, dst);
                }

                ir::Opcode::Shl | ir::Opcode::ShrU | ir::Opcode::ShrS => {
                    let lhs = load_dreg(&mut code, &ra, ir::Value(node.args[0]), SCRATCH_D);
                    let dst = dst_dreg(&ra, val, SCRATCH_D);
                    if dst != lhs {
                        emit(&mut code, encode::move_ea_ea(OpSize::Long, EffAddr::DataDirect(lhs), EffAddr::DataDirect(dst)));
                    }
                    if node.has_inline_imm1() {
                        let mut rem = (node.inline_imm1() & 31) as u8;
                        while rem > 0 {
                            let step = rem.min(8);
                            match node.op {
                                ir::Opcode::Shl => emit(&mut code, encode::lsl_imm(OpSize::Long, step, dst)),
                                ir::Opcode::ShrU => emit(&mut code, encode::lsr_imm(OpSize::Long, step, dst)),
                                _ => emit(&mut code, encode::asr_imm(OpSize::Long, step, dst)),
                            }
                            rem -= step;
                        }
                    } else {
                        let cnt = load_dreg(&mut code, &ra, ir::Value(node.args[1]), SCRATCH_D);
                        match node.op {
                            ir::Opcode::Shl => emit(&mut code, encode::lsl_dn(OpSize::Long, cnt, dst)),
                            ir::Opcode::ShrU => emit(&mut code, encode::lsr_dn(OpSize::Long, cnt, dst)),
                            _ => emit(&mut code, encode::asr_dn(OpSize::Long, cnt, dst)),
                        }
                    }
                    store_dreg(&mut code, &ra, val, dst);
                }

                ir::Opcode::ExtS => {
                    let src_val = ir::Value(node.args[0]);
                    let src_ty = func.insts[src_val.index()].ty;
                    let src = load_dreg(&mut code, &ra, src_val, SCRATCH_D);
                    let dst = dst_dreg(&ra, val, SCRATCH_D);
                    if dst != src {
                        emit(&mut code, encode::move_ea_ea(OpSize::Long, EffAddr::DataDirect(src), EffAddr::DataDirect(dst)));
                    }
                    match src_ty {
                        ir::Type::I8 => emit(&mut code, encode::extb_l(dst)),
                        ir::Type::I16 => emit(&mut code, encode::ext_l(dst)),
                        _ => {}
                    }
                    store_dreg(&mut code, &ra, val, dst);
                }

                ir::Opcode::ExtU | ir::Opcode::Trunc => {
                    let src_val = ir::Value(node.args[0]);
                    let mask_ty = if node.op == ir::Opcode::ExtU {
                        func.insts[src_val.index()].ty
                    } else {
                        node.ty
                    };
                    let src = load_dreg(&mut code, &ra, src_val, SCRATCH_D);
                    let dst = dst_dreg(&ra, val, SCRATCH_D);
                    if dst != src {
                        emit(&mut code, encode::move_ea_ea(OpSize::Long, EffAddr::DataDirect(src), EffAddr::DataDirect(dst)));
                    }
                    match mask_ty {
                        ir::Type::I1 => emit(&mut code, encode::and_ea_dn(OpSize::Long, EffAddr::Immediate(1), dst)),
                        ir::Type::I8 => emit(&mut code, encode::and_ea_dn(OpSize::Long, EffAddr::Immediate(0xFF), dst)),
                        ir::Type::I16 => emit(&mut code, encode::and_ea_dn(OpSize::Long, EffAddr::Immediate(0xFFFF), dst)),
                        _ => {}
                    }
                    store_dreg(&mut code, &ra, val, dst);
                }

                ir::Opcode::Load | ir::Opcode::LoadExt => {
                    let ptr_a = load_areg(&mut code, &ra, ir::Value(node.args[0]), SCRATCH_A);
                    let disp = node.aux16 as i32;
                    let ea = mem_ea(ptr_a, disp);
                    if node.ty == ir::Type::Ptr {
                        let dst = dst_areg(&ra, val, SCRATCH_A);
                        emit(&mut code, encode::movea(OpSize::Long, ea, dst));
                        store_areg(&mut code, &ra, val, dst);
                    } else {
                        let dst = dst_dreg(&ra, val, SCRATCH_D);
                        let (sz, sign_ext) = if node.op == ir::Opcode::LoadExt {
                            match node.subop {
                                1 => (OpSize::Byte, true),
                                0 => (OpSize::Byte, false),
                                3 => (OpSize::Word, true),
                                2 => (OpSize::Word, false),
                                _ => (OpSize::Long, false),
                            }
                        } else {
                            (op_size_of(node.ty), false)
                        };
                        if sz != OpSize::Long {
                            emit(&mut code, encode::moveq(dst, 0));
                        }
                        emit(&mut code, encode::move_ea_ea(sz, ea, EffAddr::DataDirect(dst)));
                        if sign_ext {
                            match sz {
                                OpSize::Byte => emit(&mut code, encode::extb_l(dst)),
                                OpSize::Word => emit(&mut code, encode::ext_l(dst)),
                                OpSize::Long => {}
                            }
                        }
                        store_dreg(&mut code, &ra, val, dst);
                    }
                }

                ir::Opcode::Store => {
                    let ptr_a = load_areg(&mut code, &ra, ir::Value(node.args[0]), SCRATCH_A);
                    let val_v = ir::Value(node.args[1]);
                    let disp = node.aux16 as i32;
                    let ea = mem_ea(ptr_a, disp);
                    let val_ty = func.insts[val_v.index()].ty;
                    if val_ty == ir::Type::Ptr {
                        match ra.loc(val_v) {
                            ArgLoc::Reg { bank: RegBank::Addr, hw_reg } => {
                                emit(&mut code, encode::move_ea_ea(OpSize::Long, EffAddr::AddrDirect(areg(hw_reg)), ea));
                            }
                            _ => {
                                let d = load_dreg(&mut code, &ra, val_v, SCRATCH_D);
                                emit(&mut code, encode::move_ea_ea(OpSize::Long, EffAddr::DataDirect(d), ea));
                            }
                        }
                    } else {
                        let d = load_dreg(&mut code, &ra, val_v, SCRATCH_D);
                        emit(&mut code, encode::move_ea_ea(op_size_of(val_ty), EffAddr::DataDirect(d), ea));
                    }
                }

                ir::Opcode::ICmp => {
                    let cc = cond_for_cc(ir::IntCC::from_raw(node.subop).unwrap_or(ir::IntCC::Eq));
                    let lhs_v = ir::Value(node.args[0]);
                    if func.insts[lhs_v.index()].ty == ir::Type::Ptr {
                        let la = load_areg(&mut code, &ra, lhs_v, SCRATCH_A);
                        let rd_ea = if node.has_inline_imm1() {
                            EffAddr::Immediate(node.inline_imm1() as u32)
                        } else {
                            let rd = load_dreg(&mut code, &ra, ir::Value(node.args[1]), SCRATCH_D);
                            EffAddr::DataDirect(rd)
                        };
                        emit(&mut code, encode::cmpa_l(rd_ea, la));
                    } else {
                        let ld = load_dreg(&mut code, &ra, lhs_v, SCRATCH_D);
                        let rd = if node.has_inline_imm1() {
                            EffAddr::Immediate(node.inline_imm1() as u32)
                        } else {
                            let rhs_v = ir::Value(node.args[1]);
                            match ra.loc(rhs_v) {
                                ArgLoc::Reg { bank: RegBank::Gpr, hw_reg } => EffAddr::DataDirect(dreg(hw_reg)),
                                ArgLoc::Stack { offset, .. } => fp_slot_ea(offset),
                                _ => EffAddr::DataDirect(load_dreg(&mut code, &ra, rhs_v, SCRATCH_D)),
                            }
                        };
                        emit(&mut code, encode::cmp_ea_dn(OpSize::Long, rd, ld));
                    }
                    let dst = dst_dreg(&ra, val, SCRATCH_D);
                    emit(&mut code, encode::scc(cc, EffAddr::DataDirect(dst)));
                    emit(&mut code, encode::and_ea_dn(OpSize::Long, EffAddr::Immediate(1), dst));
                    store_dreg(&mut code, &ra, val, dst);
                }

                ir::Opcode::Select => {
                    let cond = load_dreg(&mut code, &ra, ir::Value(node.aux16 as u32), SCRATCH_D);
                    let dst = dst_dreg(&ra, val, SCRATCH_D);
                    let f_d = load_dreg(&mut code, &ra, ir::Value(node.args[1]), SCRATCH_D);
                    if dst != f_d {
                        emit(&mut code, encode::move_ea_ea(OpSize::Long, EffAddr::DataDirect(f_d), EffAddr::DataDirect(dst)));
                    }
                    emit(&mut code, encode::tst(OpSize::Long, EffAddr::DataDirect(cond)));
                    let skip_off = code.len();
                    emit(&mut code, encode::bcc_rel16(CondCode::EQ, 0));
                    let t_d = load_dreg(&mut code, &ra, ir::Value(node.args[0]), SCRATCH_D);
                    if dst != t_d {
                        emit(&mut code, encode::move_ea_ea(OpSize::Long, EffAddr::DataDirect(t_d), EffAddr::DataDirect(dst)));
                    }
                    let after = code.len();
                    let rel16 = (after as i32 - (skip_off as i32 + 2)) as i16;
                    code[skip_off + 2..skip_off + 4].copy_from_slice(&rel16.to_be_bytes());
                    store_dreg(&mut code, &ra, val, dst);
                }

                ir::Opcode::Call | ir::Opcode::CallIndirect => {
                    let is_indirect = node.op == ir::Opcode::CallIndirect;
                    let arg_list = &func.value_lists[node.args[1] as usize];
                    let arg_types: Vec<ir::Type> = arg_list.iter().map(|&v| func.insts[v.index()].ty).collect();
                    let ret_types: Vec<ir::Type> = if node.ty == ir::Type::Void {
                        Vec::new()
                    } else {
                        vec![node.ty]
                    };
                    let call_abi = compute_abi_sig(target, ir::CallConv::Fast, &arg_types, &ret_types);

                    let mut pushed_bytes: u32 = 0;
                    for (ai, &arg_v) in arg_list.iter().enumerate().rev() {
                        if matches!(call_abi.params[ai], ArgLoc::Stack { .. }) {
                            let d = load_dreg(&mut code, &ra, arg_v, SCRATCH_D);
                            emit(&mut code, encode::move_ea_ea(OpSize::Long, EffAddr::DataDirect(d), EffAddr::AddrPreDec(SP)));
                            pushed_bytes += 4;
                        }
                    }
                    for (ai, &arg_v) in arg_list.iter().enumerate() {
                        match call_abi.params[ai] {
                            ArgLoc::Reg { bank: RegBank::Gpr, hw_reg } => {
                                let dst = dreg(hw_reg);
                                let s = load_dreg(&mut code, &ra, arg_v, dst);
                                if s != dst {
                                    emit(&mut code, encode::move_ea_ea(OpSize::Long, EffAddr::DataDirect(s), EffAddr::DataDirect(dst)));
                                }
                            }
                            ArgLoc::Reg { bank: RegBank::Addr, hw_reg } => {
                                let dst = areg(hw_reg);
                                let s = load_areg(&mut code, &ra, arg_v, dst);
                                if s != dst {
                                    emit(&mut code, encode::movea(OpSize::Long, EffAddr::AddrDirect(s), dst));
                                }
                            }
                            _ => {}
                        }
                    }

                    if is_indirect {
                        let callee = load_areg(&mut code, &ra, ir::Value(node.args[0]), SCRATCH_A);
                        emit(&mut code, encode::jsr(EffAddr::AddrIndirect(callee)));
                    } else {
                        let sym = ir::Sym(node.args[0]);
                        let inst_off = code.len() as u32;
                        emit(&mut code, encode::bsr_l(0));
                        relocs.push(Reloc {
                            section: SectionId::Text,
                            offset: inst_off + 2,
                            sym,
                            kind: RelocKind::PcRel32,
                            addend: 0,
                        });
                    }

                    if pushed_bytes > 0 {
                        if pushed_bytes <= 8 {
                            emit(&mut code, encode::addq(OpSize::Long, pushed_bytes as u8, EffAddr::AddrDirect(SP)));
                        } else {
                            emit(&mut code, encode::adda(true, EffAddr::Immediate(pushed_bytes), SP));
                        }
                    }

                    if node.ty != ir::Type::Void {
                        if node.ty == ir::Type::Ptr {
                            store_areg(&mut code, &ra, val, AddrReg::A0);
                        } else {
                            store_dreg(&mut code, &ra, val, DataReg::D0);
                        }
                    }
                }

                ir::Opcode::Br => {
                    let target_bb = ir::Block(node.args[0]);
                    let args = if node.args[1] != u32::MAX {
                        func.value_lists[node.args[1] as usize].as_slice()
                    } else {
                        &[]
                    };
                    emit_block_param_moves(&mut code, &ra, &func.blocks[target_bb.index()].params, args);
                    if target_bb.index() != b_idx + 1 {
                        let inst_off = code.len();
                        emit(&mut code, encode::bcc_rel16(CondCode::T, 0));
                        branch_patches.push(BranchPatch {
                            inst_offset: inst_off,
                            target_block: target_bb,
                        });
                    }
                }

                ir::Opcode::BrIf => {
                    let cond = load_dreg(&mut code, &ra, ir::Value(node.args[0]), SCRATCH_D);
                    let info = &func.br_if_targets[node.args[1] as usize];
                    let then_bb = info.then_bb;
                    let else_bb = info.else_bb;

                    emit(&mut code, encode::tst(OpSize::Long, EffAddr::DataDirect(cond)));
                    if info.then_args.is_empty() && info.else_args.is_empty() {
                        let inst_off = code.len();
                        emit(&mut code, encode::bcc_rel16(CondCode::NE, 0));
                        branch_patches.push(BranchPatch {
                            inst_offset: inst_off,
                            target_block: then_bb,
                        });
                        if else_bb.index() != b_idx + 1 {
                            let inst_off2 = code.len();
                            emit(&mut code, encode::bcc_rel16(CondCode::T, 0));
                            branch_patches.push(BranchPatch {
                                inst_offset: inst_off2,
                                target_block: else_bb,
                            });
                        }
                    } else {
                        let skip_off = code.len();
                        emit(&mut code, encode::bcc_rel16(CondCode::EQ, 0));
                        emit_block_param_moves(&mut code, &ra, &func.blocks[then_bb.index()].params, &info.then_args);
                        let jmp_then = code.len();
                        emit(&mut code, encode::bcc_rel16(CondCode::T, 0));
                        branch_patches.push(BranchPatch {
                            inst_offset: jmp_then,
                            target_block: then_bb,
                        });
                        let else_start = code.len();
                        let rel16 = (else_start as i32 - (skip_off as i32 + 2)) as i16;
                        code[skip_off + 2..skip_off + 4].copy_from_slice(&rel16.to_be_bytes());
                        emit_block_param_moves(&mut code, &ra, &func.blocks[else_bb.index()].params, &info.else_args);
                        if else_bb.index() != b_idx + 1 {
                            let jmp_else = code.len();
                            emit(&mut code, encode::bcc_rel16(CondCode::T, 0));
                            branch_patches.push(BranchPatch {
                                inst_offset: jmp_else,
                                target_block: else_bb,
                            });
                        }
                    }
                }

                ir::Opcode::BrTable => {
                    let idx_d = load_dreg(&mut code, &ra, ir::Value(node.args[0]), SCRATCH_D);
                    let tbl = &func.br_tables[node.args[1] as usize];
                    for &(case_val, target_bb) in &tbl.cases {
                        emit(&mut code, encode::cmp_ea_dn(OpSize::Long, EffAddr::Immediate(case_val as u32), idx_d));
                        let inst_off = code.len();
                        emit(&mut code, encode::bcc_rel16(CondCode::EQ, 0));
                        branch_patches.push(BranchPatch {
                            inst_offset: inst_off,
                            target_block: target_bb,
                        });
                    }
                    let def_off = code.len();
                    emit(&mut code, encode::bcc_rel16(CondCode::T, 0));
                    branch_patches.push(BranchPatch {
                        inst_offset: def_off,
                        target_block: tbl.default_bb,
                    });
                }

                ir::Opcode::Ret => {
                    if node.args[0] != u32::MAX {
                        let rets = &func.value_lists[node.args[0] as usize];
                        for (ri, &rv) in rets.iter().enumerate() {
                            if let Some(&ret_loc) = ra.abi.returns.get(ri) {
                                match ret_loc {
                                    ArgLoc::Reg { bank: RegBank::Addr, hw_reg } => {
                                        let dst = areg(hw_reg);
                                        let s = load_areg(&mut code, &ra, rv, dst);
                                        if s != dst {
                                            emit(&mut code, encode::movea(OpSize::Long, EffAddr::AddrDirect(s), dst));
                                        }
                                    }
                                    ArgLoc::Reg { bank: RegBank::Gpr, hw_reg } => {
                                        let dst = dreg(hw_reg);
                                        let s = load_dreg(&mut code, &ra, rv, dst);
                                        if s != dst {
                                            emit(&mut code, encode::move_ea_ea(OpSize::Long, EffAddr::DataDirect(s), EffAddr::DataDirect(dst)));
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    emit_epilogue(&mut code);
                }

                ir::Opcode::Trap => {
                    emit(&mut code, encode::trap(0));
                }

                _ => {
                    emit(&mut code, encode::nop());
                }
            }
        }
    }

    for patch in branch_patches {
        let target_off = block_offsets[patch.target_block.index()] as i32;
        let rel16 = (target_off - (patch.inst_offset as i32 + 2)) as i16;
        code[patch.inst_offset + 2..patch.inst_offset + 4].copy_from_slice(&rel16.to_be_bytes());
    }

    CompiledFunction {
        code,
        relocs,
        line_records,
        prologue_size,
        total_stack_alloc: local_bytes,
        uses_fp: needs_link,
        saved_regs,
    }
}

