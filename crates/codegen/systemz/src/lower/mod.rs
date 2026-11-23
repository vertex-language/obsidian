//! IBM SystemZ (`s390x` Big-Endian) `.obs` IR -> z/Architecture instruction lowering.

mod helpers;
mod module;

pub use module::compile_module;

use helpers::*;

use alloc::vec;
use alloc::vec::Vec;

use obsidian_abi::{compute_abi_sig, ArgLoc};
use obsidian_ir as ir;
use obsidian_isa_systemz::addr::{Disp20, MemBx};
use obsidian_isa_systemz::cond::CondMask;
use obsidian_isa_systemz::encode::{self, EncodedInst};
use obsidian_isa_systemz::regs::{Gpr, GprPair};
use obsidian_obj::{LineRecord, Reloc, RelocKind, SectionId};
use obsidian_regalloc::{allocate_registers, RegAllocResult};

/// Scratch GPRs reserved by `obsidian-regalloc` on SystemZ (`R0` cannot be base/index; `R1` is base-safe).
const SCRATCH0: Gpr = Gpr::R0;
const SCRATCH1: Gpr = Gpr::R1;
const SP: Gpr = Gpr::R15;
const LR: Gpr = Gpr::R14;

/// Compiled IBM SystemZ (`s390x`) function bytes, relocations, and unwind/line metadata.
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
    /// Byte offset of the 6-byte `brcl` instruction (its 4-byte BE rel32_halfwords starts at `+2`).
    inst_offset: usize,
    target_block: ir::Block,
}

#[inline]
/// Compiles a single [`ir::Function`] into Big-Endian IBM SystemZ (`s390x`) machine code.
pub fn compile_function(target: ir::Target, func: &ir::Function) -> CompiledFunction {
    let ra = allocate_registers(target, func);
    let mut code = Vec::with_capacity(func.insts.len() * 6 + 64);
    let mut relocs = Vec::new();
    let mut line_records = Vec::new();
    let mut branch_patches: Vec<BranchPatch> = Vec::new();
    let mut block_offsets = vec![0usize; func.blocks.len()];

    let needs_frame = !func.attrs.no_prologue
        && (!ra.is_leaf
            || ra.dirty_callee_saved_mask != 0
            || ra.liveness.static_slot_bytes > 0
            || ra.frame.sp_sub_bytes > 0);
    let local_bytes = (ra.frame.sp_sub_bytes + 7) & !7;
    let total_frame: u32 = if needs_frame {
        ((160 + local_bytes) + 7) & !7
    } else {
        0
    };
    let frame_base_off: i32 = 160;
    let mut saved_regs = Vec::new();

    // --- Prologue ---
    if needs_frame {
        emit(
            &mut code,
            encode::stmg(Gpr::R6, Gpr::R15, SP, Disp20::try_new(48).unwrap()),
        );
        emit(&mut code, encode::aghi(SP, -(total_frame as i16)));
        for r in 6..=15u8 {
            saved_regs.push((r, 48 + ((r - 6) as i32) * 8));
        }
    }
    let prologue_size = code.len() as u16;

    for (pi, &param_val) in func.blocks[0].params.iter().enumerate() {
        let abi_loc = ra.abi.params[pi];
        let alloc_loc = ra.loc(param_val);
        if abi_loc != alloc_loc {
            match abi_loc {
                ArgLoc::Reg { hw_reg, .. } => {
                    store_gpr(&mut code, &ra, param_val, gpr_from_id(hw_reg), frame_base_off);
                }
                ArgLoc::Stack { offset, .. } => {
                    let off = (total_frame as i32) + offset;
                    let dst = dst_gpr(&ra, param_val, SCRATCH0);
                    emit(&mut code, encode::lg(dst, mem_sp(off)));
                    store_gpr(&mut code, &ra, param_val, dst, frame_base_off);
                }
                ArgLoc::RegPair { lo_reg, .. } => {
                    store_gpr(&mut code, &ra, param_val, gpr_from_id(lo_reg), frame_base_off);
                }
            }
        }
    }

    let emit_epilogue = |code: &mut Vec<u8>| {
        if needs_frame {
            emit(
                code,
                encode::lmg(
                    Gpr::R6,
                    Gpr::R15,
                    SP,
                    Disp20::try_new((total_frame as i32) + 48).unwrap(),
                ),
            );
        }
        emit(code, encode::ret_br_r14());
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
                    let v = func.const_bits(val).unwrap_or(0) as i64;
                    let dst = dst_gpr(&ra, val, SCRATCH0);
                    emit_const_i64(&mut code, dst, v);
                    store_gpr(&mut code, &ra, val, dst, frame_base_off);
                }

                ir::Opcode::Bitcast | ir::Opcode::PtrToInt | ir::Opcode::PtrFromInt => {
                    let src = load_gpr(&mut code, &ra, ir::Value(node.args[0]), SCRATCH0, frame_base_off);
                    store_gpr(&mut code, &ra, val, src, frame_base_off);
                }

                ir::Opcode::StackSlot => {
                    let rel_off = ra.liveness.slot_offsets[val.index()] as i32;
                    let dst = dst_gpr(&ra, val, SCRATCH0);
                    emit(&mut code, encode::lay(dst, mem_sp(frame_base_off + rel_off)));
                    store_gpr(&mut code, &ra, val, dst, frame_base_off);
                }

                ir::Opcode::PtrSym => {
                    let sym = ir::Sym(node.args[0]);
                    let addend = node.args[1] as i32 as i64;
                    let dst = dst_gpr(&ra, val, SCRATCH1);
                    let inst_off = code.len() as u32;
                    emit(&mut code, encode::larl(dst, 0));
                    relocs.push(Reloc {
                        section: SectionId::Text,
                        offset: inst_off + 2,
                        sym,
                        kind: RelocKind::S390PcRel32Dbl,
                        addend: 2 + addend,
                    });
                    store_gpr(&mut code, &ra, val, dst, frame_base_off);
                }

                ir::Opcode::PtrAdd | ir::Opcode::Add => {
                    let lhs = load_gpr(&mut code, &ra, ir::Value(node.args[0]), SCRATCH0, frame_base_off);
                    let dst = dst_gpr(&ra, val, SCRATCH0);
                    if node.has_inline_imm1() {
                        let imm = node.inline_imm1();
                        if let Ok(imm16) = i16::try_from(imm) {
                            if dst != lhs {
                                emit(&mut code, encode::lgr(dst, lhs));
                            }
                            emit(&mut code, encode::aghi(dst, imm16));
                        } else {
                            emit(&mut code, encode::lgfi(SCRATCH1, imm));
                            emit(&mut code, encode::agrk(dst, lhs, SCRATCH1));
                        }
                    } else {
                        let rhs = load_gpr(&mut code, &ra, ir::Value(node.args[1]), SCRATCH1, frame_base_off);
                        emit(&mut code, encode::agrk(dst, lhs, rhs));
                    }
                    store_gpr(&mut code, &ra, val, dst, frame_base_off);
                }

                ir::Opcode::PtrDiff | ir::Opcode::Sub => {
                    let lhs = load_gpr(&mut code, &ra, ir::Value(node.args[0]), SCRATCH0, frame_base_off);
                    let dst = dst_gpr(&ra, val, SCRATCH0);
                    if node.has_inline_imm1() {
                        let imm = node.inline_imm1();
                        emit(&mut code, encode::lgfi(SCRATCH1, imm));
                        emit(&mut code, encode::sgrk(dst, lhs, SCRATCH1));
                    } else {
                        let rhs = load_gpr(&mut code, &ra, ir::Value(node.args[1]), SCRATCH1, frame_base_off);
                        emit(&mut code, encode::sgrk(dst, lhs, rhs));
                    }
                    store_gpr(&mut code, &ra, val, dst, frame_base_off);
                }

                ir::Opcode::Mul => {
                    let lhs = load_gpr(&mut code, &ra, ir::Value(node.args[0]), SCRATCH0, frame_base_off);
                    let rhs = if node.has_inline_imm1() {
                        emit(&mut code, encode::lgfi(SCRATCH1, node.inline_imm1()));
                        SCRATCH1
                    } else {
                        load_gpr(&mut code, &ra, ir::Value(node.args[1]), SCRATCH1, frame_base_off)
                    };
                    let dst = dst_gpr(&ra, val, SCRATCH0);
                    if dst == rhs && dst != lhs {
                        emit(&mut code, encode::msgr(dst, lhs));
                    } else {
                        if dst != lhs {
                            emit(&mut code, encode::lgr(dst, lhs));
                        }
                        emit(&mut code, encode::msgr(dst, rhs));
                    }
                    store_gpr(&mut code, &ra, val, dst, frame_base_off);
                }

                ir::Opcode::Neg => {
                    let src = load_gpr(&mut code, &ra, ir::Value(node.args[0]), SCRATCH0, frame_base_off);
                    let dst = dst_gpr(&ra, val, SCRATCH0);
                    emit(&mut code, encode::lcgr(dst, src));
                    store_gpr(&mut code, &ra, val, dst, frame_base_off);
                }

                ir::Opcode::DivS | ir::Opcode::RemS | ir::Opcode::DivU | ir::Opcode::RemU => {
                    let is_signed = matches!(node.op, ir::Opcode::DivS | ir::Opcode::RemS);
                    let want_rem = matches!(node.op, ir::Opcode::RemS | ir::Opcode::RemU);
                    let lhs = load_gpr(&mut code, &ra, ir::Value(node.args[0]), SCRATCH1, frame_base_off);
                    if lhs != Gpr::R1 {
                        emit(&mut code, encode::lgr(Gpr::R1, lhs));
                    }
                    if !is_signed {
                        emit(&mut code, encode::lghi(Gpr::R0, 0));
                    }
                    match ra.loc(ir::Value(node.args[1])) {
                        ArgLoc::Reg { hw_reg, .. } => {
                            let rhs = gpr_from_id(hw_reg);
                            if is_signed {
                                emit(&mut code, encode::dsgr(GprPair::R0R1, rhs));
                            } else {
                                emit(&mut code, encode::dlgr(GprPair::R0R1, rhs));
                            }
                        }
                        ArgLoc::Stack { offset, .. } => {
                            let op2 = if is_signed { 0x0D } else { 0x87 };
                            emit(
                                &mut code,
                                encode::encode_rxy(
                                    0xE3,
                                    GprPair::R0R1.hw_id(),
                                    mem_sp(frame_base_off + offset),
                                    op2,
                                ),
                            );
                        }
                        ArgLoc::RegPair { lo_reg, .. } => {
                            let rhs = gpr_from_id(lo_reg);
                            if is_signed {
                                emit(&mut code, encode::dsgr(GprPair::R0R1, rhs));
                            } else {
                                emit(&mut code, encode::dlgr(GprPair::R0R1, rhs));
                            }
                        }
                    }
                    let res = if want_rem { Gpr::R0 } else { Gpr::R1 };
                    store_gpr(&mut code, &ra, val, res, frame_base_off);
                }

                ir::Opcode::And | ir::Opcode::Or | ir::Opcode::Xor => {
                    let lhs = load_gpr(&mut code, &ra, ir::Value(node.args[0]), SCRATCH0, frame_base_off);
                    let rhs = if node.has_inline_imm1() {
                        emit(&mut code, encode::lgfi(SCRATCH1, node.inline_imm1()));
                        SCRATCH1
                    } else {
                        load_gpr(&mut code, &ra, ir::Value(node.args[1]), SCRATCH1, frame_base_off)
                    };
                    let dst = dst_gpr(&ra, val, SCRATCH0);
                    let inst = match node.op {
                        ir::Opcode::And => encode::ngrk(dst, lhs, rhs),
                        ir::Opcode::Or => encode::ogrk(dst, lhs, rhs),
                        _ => encode::xgrk(dst, lhs, rhs),
                    };
                    emit(&mut code, inst);
                    store_gpr(&mut code, &ra, val, dst, frame_base_off);
                }

                ir::Opcode::Not => {
                    let src = load_gpr(&mut code, &ra, ir::Value(node.args[0]), SCRATCH0, frame_base_off);
                    let dst = dst_gpr(&ra, val, SCRATCH0);
                    emit(&mut code, encode::lghi(SCRATCH1, -1));
                    emit(&mut code, encode::xgrk(dst, src, SCRATCH1));
                    store_gpr(&mut code, &ra, val, dst, frame_base_off);
                }

                ir::Opcode::Shl | ir::Opcode::ShrU | ir::Opcode::ShrS => {
                    let lhs = load_gpr(&mut code, &ra, ir::Value(node.args[0]), SCRATCH0, frame_base_off);
                    let dst = dst_gpr(&ra, val, SCRATCH0);
                    let (shift_base, shift_imm) = if node.has_inline_imm1() {
                        (None, Disp20::try_new(node.inline_imm1() & 63).unwrap())
                    } else {
                        (
                            Some(load_base_gpr(&mut code, &ra, ir::Value(node.args[1]), frame_base_off)),
                            Disp20::ZERO,
                        )
                    };
                    let inst = match node.op {
                        ir::Opcode::Shl => encode::sllg(dst, lhs, shift_base, shift_imm),
                        ir::Opcode::ShrU => encode::srlg(dst, lhs, shift_base, shift_imm),
                        _ => encode::srag(dst, lhs, shift_base, shift_imm),
                    };
                    emit(&mut code, inst);
                    store_gpr(&mut code, &ra, val, dst, frame_base_off);
                }

                ir::Opcode::ByteSwap => {
                    let src = load_gpr(&mut code, &ra, ir::Value(node.args[0]), SCRATCH0, frame_base_off);
                    let dst = dst_gpr(&ra, val, SCRATCH0);
                    emit(&mut code, encode::lrvgr(dst, src));
                    store_gpr(&mut code, &ra, val, dst, frame_base_off);
                }

                ir::Opcode::Clz => {
                    let src = load_gpr(&mut code, &ra, ir::Value(node.args[0]), SCRATCH1, frame_base_off);
                    emit(&mut code, encode::flogr(GprPair::R0R1, src));
                    store_gpr(&mut code, &ra, val, Gpr::R0, frame_base_off);
                }

                ir::Opcode::Popcnt => {
                    let src = load_gpr(&mut code, &ra, ir::Value(node.args[0]), SCRATCH0, frame_base_off);
                    let dst = dst_gpr(&ra, val, SCRATCH0);
                    emit(&mut code, encode::popcnt(dst, src));
                    store_gpr(&mut code, &ra, val, dst, frame_base_off);
                }

                ir::Opcode::ExtS => {
                    let src_val = ir::Value(node.args[0]);
                    let src_ty = func.insts[src_val.index()].ty;
                    let src = load_gpr(&mut code, &ra, src_val, SCRATCH0, frame_base_off);
                    let dst = dst_gpr(&ra, val, SCRATCH0);
                    match src_ty {
                        ir::Type::I8 => emit(&mut code, encode::lgbr(dst, src)),
                        ir::Type::I16 => emit(&mut code, encode::lghr(dst, src)),
                        ir::Type::I32 => emit(&mut code, encode::lgfr(dst, src)),
                        _ => {
                            if dst != src {
                                emit(&mut code, encode::lgr(dst, src));
                            }
                        }
                    }
                    store_gpr(&mut code, &ra, val, dst, frame_base_off);
                }

                ir::Opcode::ExtU => {
                    let src_val = ir::Value(node.args[0]);
                    let src_ty = func.insts[src_val.index()].ty;
                    let src = load_gpr(&mut code, &ra, src_val, SCRATCH0, frame_base_off);
                    let dst = dst_gpr(&ra, val, SCRATCH0);
                    match src_ty {
                        ir::Type::I1 => emit(&mut code, encode::risbgn(dst, src, 63, 63, 0, true)),
                        ir::Type::I8 => emit(&mut code, encode::llgcr(dst, src)),
                        ir::Type::I16 => emit(&mut code, encode::llghr(dst, src)),
                        ir::Type::I32 => emit(&mut code, encode::llgfr(dst, src)),
                        _ => {
                            if dst != src {
                                emit(&mut code, encode::lgr(dst, src));
                            }
                        }
                    }
                    store_gpr(&mut code, &ra, val, dst, frame_base_off);
                }

                ir::Opcode::Trunc => {
                    let src = load_gpr(&mut code, &ra, ir::Value(node.args[0]), SCRATCH0, frame_base_off);
                    let dst = dst_gpr(&ra, val, SCRATCH0);
                    match node.ty {
                        ir::Type::I1 => emit(&mut code, encode::risbgn(dst, src, 63, 63, 0, true)),
                        ir::Type::I8 => emit(&mut code, encode::llgcr(dst, src)),
                        ir::Type::I16 => emit(&mut code, encode::llghr(dst, src)),
                        ir::Type::I32 => emit(&mut code, encode::llgfr(dst, src)),
                        _ => {
                            if dst != src {
                                emit(&mut code, encode::lgr(dst, src));
                            }
                        }
                    }
                    store_gpr(&mut code, &ra, val, dst, frame_base_off);
                }

                ir::Opcode::Load | ir::Opcode::LoadExt => {
                    let ptr_r = load_base_gpr(&mut code, &ra, ir::Value(node.args[0]), frame_base_off);
                    let disp = node.aux16 as i32;
                    let dst = dst_gpr(&ra, val, SCRATCH0);
                    let mem = mem_base(ptr_r, disp);
                    let inst = if node.op == ir::Opcode::LoadExt {
                        match node.subop {
                            1 => encode::lgb(dst, mem),
                            0 => encode::llgc(dst, mem),
                            3 => encode::lgh(dst, mem),
                            2 => encode::llgh(dst, mem),
                            5 => encode::lgf(dst, mem),
                            _ => encode::llgf(dst, mem),
                        }
                    } else {
                        match node.ty {
                            ir::Type::I1 | ir::Type::I8 => encode::llgc(dst, mem),
                            ir::Type::I16 => encode::llgh(dst, mem),
                            ir::Type::I32 | ir::Type::F32 => encode::llgf(dst, mem),
                            _ => encode::lg(dst, mem),
                        }
                    };
                    emit(&mut code, inst);
                    store_gpr(&mut code, &ra, val, dst, frame_base_off);
                }

                ir::Opcode::Store => {
                    let ptr_r = load_base_gpr(&mut code, &ra, ir::Value(node.args[0]), frame_base_off);
                    let val_v = ir::Value(node.args[1]);
                    let val_r = load_gpr(&mut code, &ra, val_v, SCRATCH0, frame_base_off);
                    let disp = node.aux16 as i32;
                    let mem = mem_base(ptr_r, disp);
                    let inst = match func.insts[val_v.index()].ty {
                        ir::Type::I1 | ir::Type::I8 => encode::stcy(val_r, mem),
                        ir::Type::I16 => encode::sthy(val_r, mem),
                        ir::Type::I32 | ir::Type::F32 => encode::sty(val_r, mem),
                        _ => encode::stg(val_r, mem),
                    };
                    emit(&mut code, inst);
                }

                ir::Opcode::ICmp => {
                    let cc = ir::IntCC::from_raw(node.subop).unwrap_or(ir::IntCC::Eq);
                    let (mask, is_unsigned) = cond_mask_for_cc(cc);
                    let lhs = load_gpr(&mut code, &ra, ir::Value(node.args[0]), SCRATCH0, frame_base_off);
                    let rhs = if node.has_inline_imm1() {
                        emit(&mut code, encode::lgfi(SCRATCH1, node.inline_imm1()));
                        SCRATCH1
                    } else {
                        load_gpr(&mut code, &ra, ir::Value(node.args[1]), SCRATCH1, frame_base_off)
                    };
                    let dst = dst_gpr(&ra, val, SCRATCH0);
                    if is_unsigned {
                        emit(&mut code, encode::clgr(lhs, rhs));
                    } else {
                        emit(&mut code, encode::cgr(lhs, rhs));
                    }
                    emit(&mut code, encode::lghi(dst, 0));
                    emit(&mut code, encode::lghi(SCRATCH1, 1));
                    emit(&mut code, encode::locgr(dst, SCRATCH1, mask));
                    store_gpr(&mut code, &ra, val, dst, frame_base_off);
                }

                ir::Opcode::Select => {
                    let cond = load_gpr(&mut code, &ra, ir::Value(node.aux16 as u32), SCRATCH0, frame_base_off);
                    let t_r = load_gpr(&mut code, &ra, ir::Value(node.args[0]), SCRATCH1, frame_base_off);
                    let dst = dst_gpr(&ra, val, SCRATCH0);
                    emit(&mut code, encode::cghi(cond, 0));
                    let f_r = load_gpr(&mut code, &ra, ir::Value(node.args[1]), SCRATCH0, frame_base_off);
                    if dst != f_r {
                        emit(&mut code, encode::lgr(dst, f_r));
                    }
                    emit(&mut code, encode::locgr(dst, t_r, CondMask::NE_CMP));
                    store_gpr(&mut code, &ra, val, dst, frame_base_off);
                }

                ir::Opcode::Call | ir::Opcode::CallIndirect => {
                    let is_indirect = node.op == ir::Opcode::CallIndirect;
                    let arg_list = &func.value_lists[node.args[1] as usize];
                    let arg_types: Vec<ir::Type> = arg_list
                        .iter()
                        .map(|&v| func.insts[v.index()].ty)
                        .collect();
                    let ret_types: Vec<ir::Type> = if node.ty == ir::Type::Void {
                        Vec::new()
                    } else {
                        vec![node.ty]
                    };
                    let call_abi = compute_abi_sig(target, ir::CallConv::C, &arg_types, &ret_types);

                    for (ai, &arg_v) in arg_list.iter().enumerate() {
                        match call_abi.params[ai] {
                            ArgLoc::Reg { hw_reg, .. } => {
                                let target_r = gpr_from_id(hw_reg);
                                let src_r = load_gpr(&mut code, &ra, arg_v, target_r, frame_base_off);
                                if src_r != target_r {
                                    emit(&mut code, encode::lgr(target_r, src_r));
                                }
                            }
                            ArgLoc::Stack { offset, .. } => {
                                let src_r = load_gpr(&mut code, &ra, arg_v, SCRATCH0, frame_base_off);
                                emit(&mut code, encode::stg(src_r, mem_sp(offset)));
                            }
                            ArgLoc::RegPair { lo_reg, .. } => {
                                let target_r = gpr_from_id(lo_reg);
                                let src_r = load_gpr(&mut code, &ra, arg_v, target_r, frame_base_off);
                                if src_r != target_r {
                                    emit(&mut code, encode::lgr(target_r, src_r));
                                }
                            }
                        }
                    }

                    if is_indirect {
                        let callee_r = load_base_gpr(&mut code, &ra, ir::Value(node.args[0]), frame_base_off);
                        emit(&mut code, encode::basr(LR, callee_r));
                    } else {
                        let sym = ir::Sym(node.args[0]);
                        let inst_off = code.len() as u32;
                        emit(&mut code, encode::brasl(LR, 0));
                        relocs.push(Reloc {
                            section: SectionId::Text,
                            offset: inst_off + 2,
                            sym,
                            kind: RelocKind::S390PcRel32Dbl,
                            addend: 2,
                        });
                    }

                    if node.ty != ir::Type::Void {
                        store_gpr(&mut code, &ra, val, Gpr::R2, frame_base_off);
                    }
                }

                ir::Opcode::Br => {
                    let target_bb = ir::Block(node.args[0]);
                    let args = if node.args[1] != u32::MAX {
                        func.value_lists[node.args[1] as usize].as_slice()
                    } else {
                        &[]
                    };
                    emit_block_param_moves(
                        &mut code,
                        &ra,
                        &func.blocks[target_bb.index()].params,
                        args,
                        frame_base_off,
                    );
                    if target_bb.index() != b_idx + 1 {
                        let inst_off = code.len();
                        emit(&mut code, encode::brcl(CondMask::ALWAYS, 0));
                        branch_patches.push(BranchPatch {
                            inst_offset: inst_off,
                            target_block: target_bb,
                        });
                    }
                }

                ir::Opcode::BrIf => {
                    let cond = load_gpr(&mut code, &ra, ir::Value(node.args[0]), SCRATCH0, frame_base_off);
                    let info = &func.br_if_targets[node.args[1] as usize];
                    let then_bb = info.then_bb;
                    let else_bb = info.else_bb;

                    emit(&mut code, encode::cghi(cond, 0));
                    if info.then_args.is_empty() && info.else_args.is_empty() {
                        let inst_off = code.len();
                        emit(&mut code, encode::brcl(CondMask::NE_CMP, 0));
                        branch_patches.push(BranchPatch {
                            inst_offset: inst_off,
                            target_block: then_bb,
                        });
                        if else_bb.index() != b_idx + 1 {
                            let inst_off2 = code.len();
                            emit(&mut code, encode::brcl(CondMask::ALWAYS, 0));
                            branch_patches.push(BranchPatch {
                                inst_offset: inst_off2,
                                target_block: else_bb,
                            });
                        }
                    } else {
                        let skip_then_off = code.len();
                        emit(&mut code, encode::brcl(CondMask::E, 0));
                        emit_block_param_moves(
                            &mut code,
                            &ra,
                            &func.blocks[then_bb.index()].params,
                            &info.then_args,
                            frame_base_off,
                        );
                        let jmp_then_off = code.len();
                        emit(&mut code, encode::brcl(CondMask::ALWAYS, 0));
                        branch_patches.push(BranchPatch {
                            inst_offset: jmp_then_off,
                            target_block: then_bb,
                        });
                        let else_start = code.len();
                        let skip_hw = ((else_start as i64 - skip_then_off as i64) / 2) as i32;
                        code[skip_then_off + 2..skip_then_off + 6]
                            .copy_from_slice(&skip_hw.to_be_bytes());
                        emit_block_param_moves(
                            &mut code,
                            &ra,
                            &func.blocks[else_bb.index()].params,
                            &info.else_args,
                            frame_base_off,
                        );
                        if else_bb.index() != b_idx + 1 {
                            let jmp_else_off = code.len();
                            emit(&mut code, encode::brcl(CondMask::ALWAYS, 0));
                            branch_patches.push(BranchPatch {
                                inst_offset: jmp_else_off,
                                target_block: else_bb,
                            });
                        }
                    }
                }

                ir::Opcode::BrTable => {
                    let idx_r = load_gpr(&mut code, &ra, ir::Value(node.args[0]), SCRATCH0, frame_base_off);
                    let tbl = &func.br_tables[node.args[1] as usize];
                    for &(case_val, target_bb) in &tbl.cases {
                        emit(&mut code, encode::cghi(idx_r, case_val as i16));
                        let inst_off = code.len();
                        emit(&mut code, encode::brcl(CondMask::E, 0));
                        branch_patches.push(BranchPatch {
                            inst_offset: inst_off,
                            target_block: target_bb,
                        });
                    }
                    let def_off = code.len();
                    emit(&mut code, encode::brcl(CondMask::ALWAYS, 0));
                    branch_patches.push(BranchPatch {
                        inst_offset: def_off,
                        target_block: tbl.default_bb,
                    });
                }

                ir::Opcode::Ret => {
                    if node.args[0] != u32::MAX {
                        let rets = &func.value_lists[node.args[0] as usize];
                        for (ri, &rv) in rets.iter().enumerate() {
                            if let Some(ArgLoc::Reg { hw_reg, .. }) = ra.abi.returns.get(ri) {
                                let dst = gpr_from_id(*hw_reg);
                                let src = load_gpr(&mut code, &ra, rv, dst, frame_base_off);
                                if src != dst {
                                    emit(&mut code, encode::lgr(dst, src));
                                }
                            }
                        }
                    }
                    emit_epilogue(&mut code);
                }

                ir::Opcode::Trap => {
                    emit(&mut code, EncodedInst::from_2(0x00, 0x01));
                }

                _ => {
                    emit(&mut code, encode::nopr());
                }
            }
        }
    }

    for patch in branch_patches {
        let target_off = block_offsets[patch.target_block.index()] as i64;
        let inst_off = patch.inst_offset as i64;
        let rel_hw = ((target_off - inst_off) / 2) as i32;
        code[patch.inst_offset + 2..patch.inst_offset + 6]
            .copy_from_slice(&rel_hw.to_be_bytes());
    }

    CompiledFunction {
        code,
        relocs,
        line_records,
        prologue_size,
        total_stack_alloc: total_frame,
        uses_fp: false,
        saved_regs,
    }
}

