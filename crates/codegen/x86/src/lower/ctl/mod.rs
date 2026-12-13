//! Calls, variadics (`va.*`), branches, jump tables, returns, traps, and unwind resume.

mod calls;

use crate::lower::*;

pub(in crate::lower) fn lower_ctl(ctx: LowerCtx<'_>, inst_val: ir::Value, node: ir::InstNode) {
    match node.op {
        ir::Opcode::Call
        | ir::Opcode::CallIndirect
        | ir::Opcode::CallUnwind
        | ir::Opcode::TailCall
        | ir::Opcode::TailCallIndirect => return calls::lower_call(ctx, inst_val, node),
        _ => {}
    }
    #[allow(unused_variables)]
    let idx = inst_val.index();
    #[allow(unused_variables, unused_mut)]
    let LowerCtx {
        target,
        func,
        sym_uses_got,
        sym_is_tls,
        tls_index_sym,
        unwind_resume_sym,
        emutls_get_addr_sym,
        ra,
        folded,
        saved_gprs,
        saved_vecs,
        has_dyn_alloc,
        fp_scratch0,
        fp_scratch1,
        b_idx,
        code,
        relocs,
        patches,
        pending_call_sites,
        jump_table_patches,
    } = ctx;
    match node.op {
        ir::Opcode::BrTable => {
            let idx_val = ir::Value(node.args[0]);
            let table = &func.br_tables[node.args[1] as usize];
            let idx_ty = func.value_type(idx_val);
            let idx_reg = load_val_gpr(code, func, ra, idx_val, Gpr::R10);

            // Emit an O(1) inline RIP-relative jump table when dense (`>= 4` cases, span <= 256):
            let dense_jtab = if table.cases.len() >= 4 {
                let min_k = table.cases.iter().map(|&(k, _)| k).min().unwrap();
                let max_k = table.cases.iter().map(|&(k, _)| k).max().unwrap();
                let span_u64 = max_k.saturating_sub(min_k).saturating_add(1);
                if min_k <= (i32::MAX as u64)
                    && span_u64 <= 256
                    && (table.cases.len() as u64) * 2 >= span_u64
                {
                    Some((min_k, span_u64 as usize))
                } else {
                    None
                }
            } else {
                None
            };

            if let Some((min_k, span)) = dense_jtab {
                match idx_ty {
                    ir::Type::I8 => emit(code, encode::movzx32_r8(Gpr::R10, idx_reg)),
                    ir::Type::I16 => emit(code, encode::movzx32_r16(Gpr::R10, idx_reg)),
                    ir::Type::I32 => emit(code, encode::mov32_rr(Gpr::R10, idx_reg)),
                    _ => {
                        if idx_reg != Gpr::R10 {
                            emit(code, encode::mov64_rr(Gpr::R10, idx_reg));
                        }
                    }
                }
                if min_k != 0 {
                    emit(code, encode::sub64_ri(Gpr::R10, min_k as i32));
                }
                emit(code, encode::cmp64_ri(Gpr::R10, span as i32));
                emit(code, encode::jcc_rel32(CondCode::AE, 0));
                patches.push(BranchPatch {
                    disp32_offset: code.len() - 4,
                    next_ip_offset: code.len(),
                    target_block: table.default_bb,
                });
                emit(code, encode::lea64(Gpr::R11, MemoryOperand::rip_rel(0)));
                let lea_disp_off = code.len() - 4;
                let lea_next_ip = code.len();
                emit(
                    code,
                    encode::movsxd64_rm32(
                        Gpr::R10,
                        MemoryOperand::base_index_disp(Gpr::R11, Gpr::R10, Scale::S4, 0),
                    ),
                );
                emit(code, encode::add64_rr(Gpr::R10, Gpr::R11));
                emit(code, encode::jmp64_r(Gpr::R10));

                let table_base = code.len();
                let lea_rel = (table_base as i32) - (lea_next_ip as i32);
                code[lea_disp_off..lea_disp_off + 4].copy_from_slice(&lea_rel.to_le_bytes());

                let mut slots = vec![table.default_bb; span];
                for &(k, bb) in &table.cases {
                    slots[(k - min_k) as usize] = bb;
                }
                for target_bb in slots {
                    let entry_off = code.len();
                    code.extend_from_slice(&0i32.to_le_bytes());
                    jump_table_patches.push((entry_off, table_base, target_bb));
                }
            } else {
                for &(case_bits, target_bb) in &table.cases {
                    if idx_ty == ir::Type::I32 {
                        emit(code, encode::cmp32_ri(idx_reg, case_bits as u32 as i32));
                    } else if (case_bits as i64) >= (i32::MIN as i64)
                        && (case_bits as i64) <= (i32::MAX as i64)
                    {
                        emit(code, encode::cmp64_ri(idx_reg, case_bits as i32));
                    } else {
                        emit_materialize_const(code, Gpr::R11, case_bits as i64);
                        emit(code, encode::cmp64_rr(idx_reg, Gpr::R11));
                    }
                    emit(code, encode::jcc_rel32(CondCode::E, 0));
                    patches.push(BranchPatch {
                        disp32_offset: code.len() - 4,
                        next_ip_offset: code.len(),
                        target_block: target_bb,
                    });
                }

                if table.default_bb.index() != b_idx + 1 {
                    emit(code, encode::jmp_rel32(0));
                    patches.push(BranchPatch {
                        disp32_offset: code.len() - 4,
                        next_ip_offset: code.len(),
                        target_block: table.default_bb,
                    });
                }
            }
        }

        ir::Opcode::Br => {
            let target_bb = ir::Block(node.args[0]);
            let args = &func.value_lists[node.args[1] as usize];
            emit_block_arg_moves(code, func, ra, target_bb, args, fp_scratch0);

            // Omit jump if `target_bb` is the immediately following block in layout order:
            if target_bb.index() != b_idx + 1 {
                emit(code, encode::jmp_rel32(0));
                patches.push(BranchPatch {
                    disp32_offset: code.len() - 4,
                    next_ip_offset: code.len(),
                    target_block: target_bb,
                });
            }
        }

        ir::Opcode::BrIf => {
            let cond_val = ir::Value(node.args[0]);
            let targets = &func.br_if_targets[node.args[1] as usize];
            let cond_node = func.insts[cond_val.index()];

            // Emit the comparison right before `Jcc` so Intel/AMD frontends macro-fuse them!
            let cc = if folded[cond_val.index()] && cond_node.op == ir::Opcode::ICmp {
                emit_icmp_flags(code, func, ra, &cond_node)
            } else {
                let cond_reg = load_val_gpr(code, func, ra, cond_val, Gpr::R10);
                emit(code, encode::test32_rr(cond_reg, cond_reg));
                CondCode::NE
            };

            if targets.then_args.is_empty() && targets.else_bb.index() == b_idx + 1 {
                // Fast path: `jcc then_bb` + fallthrough to `else_bb`!
                emit(code, encode::jcc_rel32(cc, 0));
                patches.push(BranchPatch {
                    disp32_offset: code.len() - 4,
                    next_ip_offset: code.len(),
                    target_block: targets.then_bb,
                });
                emit_block_arg_moves(code, func, ra, targets.else_bb, &targets.else_args, fp_scratch0);
            } else if targets.else_args.is_empty() && targets.then_bb.index() == b_idx + 1 {
                // Fast path: `j!cc else_bb` + fallthrough to `then_bb`!
                emit(code, encode::jcc_rel32(cc.invert(), 0));
                patches.push(BranchPatch {
                    disp32_offset: code.len() - 4,
                    next_ip_offset: code.len(),
                    target_block: targets.else_bb,
                });
                emit_block_arg_moves(code, func, ra, targets.then_bb, &targets.then_args, fp_scratch0);
            } else if targets.then_args.is_empty() {
                emit(code, encode::jcc_rel32(cc, 0));
                patches.push(BranchPatch {
                    disp32_offset: code.len() - 4,
                    next_ip_offset: code.len(),
                    target_block: targets.then_bb,
                });
                emit_block_arg_moves(code, func, ra, targets.else_bb, &targets.else_args, fp_scratch0);
                if targets.else_bb.index() != b_idx + 1 {
                    emit(code, encode::jmp_rel32(0));
                    patches.push(BranchPatch {
                        disp32_offset: code.len() - 4,
                        next_ip_offset: code.len(),
                        target_block: targets.else_bb,
                    });
                }
            } else {
                // Guard `then_args` moves so they only execute when `cc` holds:
                emit(code, encode::jcc_rel32(cc.invert(), 0));
                let skip_disp_off = code.len() - 4;
                let skip_next_ip = code.len();
                emit_block_arg_moves(code, func, ra, targets.then_bb, &targets.then_args, fp_scratch0);
                emit(code, encode::jmp_rel32(0));
                patches.push(BranchPatch {
                    disp32_offset: code.len() - 4,
                    next_ip_offset: code.len(),
                    target_block: targets.then_bb,
                });
                let else_rel = (code.len() as i32) - (skip_next_ip as i32);
                code[skip_disp_off..skip_disp_off + 4].copy_from_slice(&else_rel.to_le_bytes());
                emit_block_arg_moves(code, func, ra, targets.else_bb, &targets.else_args, fp_scratch0);
                if targets.else_bb.index() != b_idx + 1 {
                    emit(code, encode::jmp_rel32(0));
                    patches.push(BranchPatch {
                        disp32_offset: code.len() - 4,
                        next_ip_offset: code.len(),
                        target_block: targets.else_bb,
                    });
                }
            }
        }

        ir::Opcode::Ret => {
            let vals = &func.value_lists[node.args[0] as usize];
            if vals.len() == 2
                && ra.loc(vals[1]).as_x86_gpr().is_some()
                && ra.loc(vals[1]).as_x86_gpr()
                    == ra.abi.returns.first().and_then(|l| l.as_x86_gpr())
            {
                let r0 = ra.abi.returns[0].as_x86_gpr().unwrap_or(Gpr::Rax);
                let r1 = ra.abi.returns[1].as_x86_gpr().unwrap_or(Gpr::Rdx);
                emit(code, encode::mov64_rr(Gpr::R11, r0));
                let src0 = load_val_gpr(code, func, ra, vals[0], r0);
                if src0 != r0 {
                    emit(code, encode::mov64_rr(r0, src0));
                }
                emit(code, encode::mov64_rr(r1, Gpr::R11));
            } else if vals.len() == 2
                && ra.loc(vals[1]).as_x86_simd().is_some()
                && ra.loc(vals[1]).as_x86_simd()
                    == ra.abi.returns.first().and_then(|l| l.as_x86_simd())
            {
                let x0 = ra.abi.returns[0].as_x86_simd().unwrap_or(SimdReg::V0);
                let x1 = ra.abi.returns[1].as_x86_simd().unwrap_or(SimdReg::V1);
                emit(code, encode::movaps_rr(fp_scratch0, x0));
                let src0 = load_val_xmm(code, func, ra, vals[0], x0, Gpr::R10);
                if src0 != x0 {
                    emit(code, encode::movaps_rr(x0, src0));
                }
                emit(code, encode::movaps_rr(x1, fp_scratch0));
            } else if vals.len() >= 3 {
                // 3- or 4-value `Ret`: schedule register-to-register moves first, then load constants/spills:
                let mut xmm_pending: Vec<(SimdReg, SimdReg)> = Vec::new();
                let mut gpr_pending: Vec<(Gpr, Gpr)> = Vec::new();
                for (ret_i, &v) in vals.iter().enumerate() {
                    if let (Some(ret_x), Some(src_x)) = (
                        ra.abi.returns.get(ret_i).and_then(|l| l.as_x86_simd()),
                        ra.loc(v).as_x86_simd(),
                    ) {
                        if ret_x != src_x {
                            xmm_pending.push((ret_x, src_x));
                        }
                    } else if let (Some(ret_g), Some(src_g)) = (
                        ra.abi.returns.get(ret_i).and_then(|l| l.as_x86_gpr()),
                        ra.loc(v).as_x86_gpr(),
                    ) {
                        if ret_g != src_g {
                            gpr_pending.push((ret_g, src_g));
                        }
                    }
                }
                while let Some(pos) = (0..xmm_pending.len()).find(|&i| {
                    let dst = xmm_pending[i].0;
                    !(0..xmm_pending.len()).any(|j| j != i && xmm_pending[j].1 == dst)
                }) {
                    let (dst, src) = xmm_pending.swap_remove(pos);
                    emit(code, encode::movaps_rr(dst, src));
                }
                if !xmm_pending.is_empty() {
                    for &(_, src) in &xmm_pending {
                        emit(code, encode::movq_r64_xmm(Gpr::R10, src));
                        emit(code, encode::push64_r(Gpr::R10));
                    }
                    for &(dst, _) in xmm_pending.iter().rev() {
                        emit(code, encode::pop64_r(Gpr::R10));
                        emit(code, encode::movq_xmm_r64(dst, Gpr::R10));
                    }
                }
                while let Some(pos) = (0..gpr_pending.len()).find(|&i| {
                    let dst = gpr_pending[i].0;
                    !(0..gpr_pending.len()).any(|j| j != i && gpr_pending[j].1 == dst)
                }) {
                    let (dst, src) = gpr_pending.swap_remove(pos);
                    emit(code, encode::mov64_rr(dst, src));
                }
                if !gpr_pending.is_empty() {
                    for &(_, src) in &gpr_pending {
                        emit(code, encode::push64_r(src));
                    }
                    for &(dst, _) in gpr_pending.iter().rev() {
                        emit(code, encode::pop64_r(dst));
                    }
                }
                for (ret_i, &v) in vals.iter().enumerate() {
                    if let Some(ret_x) = ra.abi.returns.get(ret_i).and_then(|l| l.as_x86_simd()) {
                        if ra.loc(v).as_x86_simd().is_none() {
                            let src_x = load_val_xmm(code, func, ra, v, ret_x, Gpr::R10);
                            if src_x != ret_x {
                                emit(code, encode::movaps_rr(ret_x, src_x));
                            }
                        }
                    } else if let Some(ret_g) = ra.abi.returns.get(ret_i).and_then(|l| l.as_x86_gpr()) {
                        if ra.loc(v).as_x86_gpr().is_none() {
                            let src_g = load_val_gpr(code, func, ra, v, ret_g);
                            if src_g != ret_g {
                                emit(code, encode::mov64_rr(ret_g, src_g));
                            }
                        }
                    }
                }
            } else {
                for (ret_i, &v) in vals.iter().enumerate() {
                    if let Some(ret_reg) =
                        ra.abi.returns.get(ret_i).and_then(|l| l.as_x86_gpr())
                    {
                        let v_node = func.insts[v.index()];
                        if v_node.op == ir::Opcode::Const && folded[v.index()] {
                            let bits = func.const_bits(v).unwrap_or(0) as i64;
                            emit_materialize_const(code, ret_reg, bits);
                        } else {
                            let src_reg = load_val_gpr(code, func, ra, v, ret_reg);
                            if src_reg != ret_reg {
                                emit(code, encode::mov64_rr(ret_reg, src_reg));
                            }
                        }
                        if ret_i == 0
                            && func.attrs.ret_ext != ir::ArgExt::None
                            && matches!(v_node.ty, ir::Type::I1 | ir::Type::I8 | ir::Type::I16)
                        {
                            let _ = normalize_subword_x86(
                                code,
                                ret_reg,
                                ret_reg,
                                v_node.ty,
                                func.attrs.ret_ext == ir::ArgExt::Sext,
                            );
                        }
                    } else if let Some(obsidian_abi::ArgLoc::RegPair {
                        bank: obsidian_abi::RegBank::Gpr,
                        lo_reg,
                        hi_reg,
                    }) = ra.abi.returns.get(ret_i).copied()
                    {
                        if let (Some(r_lo), Some(r_hi)) =
                            (Gpr::from_hw_id(lo_reg), Gpr::from_hw_id(hi_reg))
                        {
                            let sl = load_i128_half(code, func, ra, v, false, Gpr::R10);
                            let sh = load_i128_half(code, func, ra, v, true, Gpr::R11);
                            if sh == r_lo {
                                emit(code, encode::mov64_rr(Gpr::R11, sh));
                                if sl != r_lo {
                                    emit(code, encode::mov64_rr(r_lo, sl));
                                }
                                emit(code, encode::mov64_rr(r_hi, Gpr::R11));
                            } else {
                                if sl != r_lo {
                                    emit(code, encode::mov64_rr(r_lo, sl));
                                }
                                if sh != r_hi {
                                    emit(code, encode::mov64_rr(r_hi, sh));
                                }
                            }
                        }
                    } else if let Some(ret_xmm) =
                        ra.abi.returns.get(ret_i).and_then(|l| l.as_x86_simd())
                    {
                        if func.value_type(v) == ir::Type::I128 {
                            // Win64 `CallConv::C` returns 128-bit values in `XMM0`:
                            let sl = load_i128_half(code, func, ra, v, false, Gpr::R10);
                            let sh = load_i128_half(code, func, ra, v, true, Gpr::R11);
                            emit(code, encode::movq_xmm_r64(ret_xmm, sl));
                            emit(code, encode::movq_xmm_r64(fp_scratch0, sh));
                            emit(code, encode::punpcklqdq_rr(ret_xmm, fp_scratch0));
                        } else {
                            let src_xmm =
                                load_val_xmm(code, func, ra, v, ret_xmm, Gpr::R10);
                            if src_xmm != ret_xmm {
                                emit(code, encode::movaps_rr(ret_xmm, src_xmm));
                            }
                        }
                    }
                }
            }

            // Epilogue: restore `RSP`, pop callee-saved registers in reverse, and `ret`!
            if !func.attrs.no_prologue {
                if has_dyn_alloc {
                    restore_sp_from_fp(code, ra);
                }
                for (vi, &xmm) in saved_vecs.iter().enumerate() {
                    let sp_off =
                        ra.sp_offset_for_local(ra.vec_save_local_offset + (vi as u32) * 16);
                    emit(
                        code,
                        encode::movdqu_rm(xmm, MemoryOperand::base_disp(Gpr::Rsp, sp_off)),
                    );
                }
                if ra.frame.sp_sub_bytes > 0 {
                    emit(code, encode::add64_ri(Gpr::Rsp, ra.frame.sp_sub_bytes as i32));
                }
                for &reg in saved_gprs.iter().rev() {
                    emit(code, encode::pop64_r(reg));
                }
            }
            emit(code, encode::ret());
        }

        ir::Opcode::Trap => {
            emit(code, encode::ud2());
        }


        ir::Opcode::VaStart if ra.va_save_local_offset.is_some() => {
            // System V `va_list`: { u32 gp_offset, u32 fp_offset, ptr overflow_arg_area, ptr reg_save_area }.
            let (mut gp, mut fp) = (0i32, 0i32);
            for loc in &ra.abi.params {
                match *loc {
                    obsidian_abi::ArgLoc::Reg { bank: obsidian_abi::RegBank::Gpr, .. } => gp += 1,
                    obsidian_abi::ArgLoc::RegPair { bank: obsidian_abi::RegBank::Gpr, .. } => gp += 2,
                    obsidian_abi::ArgLoc::Reg { .. } | obsidian_abi::ArgLoc::RegPair { .. } => fp += 1,
                    obsidian_abi::ArgLoc::Stack { .. } => {}
                }
            }
            let ap_ptr = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R11);
            emit(code, encode::mov32_ri(Gpr::R10, gp.min(6) * 8));
            emit(code, encode::mov32_mr(MemoryOperand::base_disp(ap_ptr, 0), Gpr::R10));
            emit(code, encode::mov32_ri(Gpr::R10, 48 + fp.min(8) * 16));
            emit(code, encode::mov32_mr(MemoryOperand::base_disp(ap_ptr, 4), Gpr::R10));
            let overflow = ra.incoming_arg_sp_offset(ra.abi.stack_arg_bytes as i32);
            emit(code, encode::lea64(Gpr::R10, frame_mem(ra, overflow, 0)));
            emit(code, encode::mov64_mr(MemoryOperand::base_disp(ap_ptr, 8), Gpr::R10));
            let save = ra.sp_offset_for_local(ra.va_save_local_offset.unwrap_or(0));
            emit(code, encode::lea64(Gpr::R10, frame_mem(ra, save, 0)));
            emit(code, encode::mov64_mr(MemoryOperand::base_disp(ap_ptr, 16), Gpr::R10));
        }

        ir::Opcode::VaArg if ra.va_save_local_offset.is_some() => {
            let ap = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R11);
            // Leaves the argument's address in R10.
            match node.ty {
                ir::Type::F32 | ir::Type::F64 => sysv_va_arg_addr(code, ap, 4, 160, 16, 8, false),
                ir::Type::V128 => sysv_va_arg_addr(code, ap, 4, 160, 16, 16, true),
                ir::Type::I128 => sysv_va_arg_addr(code, ap, 0, 32, 16, 16, true),
                _ => sysv_va_arg_addr(code, ap, 0, 40, 8, 8, false),
            }
            let mem = MemoryOperand::base_disp(Gpr::R10, 0);
            match node.ty {
                ir::Type::F32 | ir::Type::F64 | ir::Type::V128 => {
                    let dst = dst_xmm(ra, inst_val, fp_scratch0);
                    match node.ty {
                        ir::Type::F32 => emit(code, encode::movss_rm(dst, mem)),
                        ir::Type::V128 => emit(code, encode::movdqu_rm(dst, mem)),
                        _ => emit(code, encode::movsd_rm(dst, mem)),
                    }
                    commit_dst_xmm(code, func, ra, inst_val, dst);
                }
                ir::Type::I128 => {
                    emit(code, encode::mov64_rm(Gpr::R11, MemoryOperand::base_disp(Gpr::R10, 8)));
                    emit(code, encode::mov64_rm(Gpr::R10, mem));
                    commit_i128_pair(code, ra, inst_val, Gpr::R10, Gpr::R11);
                }
                _ => {
                    let dst = dst_gpr(ra, inst_val, Gpr::R10);
                    emit(code, encode::mov64_rm(dst, mem));
                    commit_dst_gpr(code, ra, inst_val, dst);
                }
            }
        }

        ir::Opcode::VaStart => {
            let ap_ptr = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R11);
            let caller_off = if target.os == ir::Os::Windows {
                (func.param_types.len() as i32) * 8
            } else {
                ra.abi.stack_arg_bytes as i32
            };
            let var_sp_off = ra.incoming_arg_sp_offset(caller_off);
            emit(code, encode::lea64(Gpr::R10, frame_mem(ra, var_sp_off, 0)));
            emit(code, encode::mov64_mr(MemoryOperand::base_disp(ap_ptr, 0), Gpr::R10));
        }

        ir::Opcode::VaArg => {
            let ap_ptr = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R11);
            emit(code, encode::mov64_rm(Gpr::R10, MemoryOperand::base_disp(ap_ptr, 0)));
            let step = if matches!(node.ty, ir::Type::I128 | ir::Type::V128) { 16 } else { 8 };
            if matches!(node.ty, ir::Type::F32 | ir::Type::F64 | ir::Type::V128) {
                let dst = dst_xmm(ra, inst_val, fp_scratch0);
                let mem = MemoryOperand::base_disp(Gpr::R10, 0);
                match node.ty {
                    ir::Type::F32 => emit(code, encode::movss_rm(dst, mem)),
                    ir::Type::V128 => emit(code, encode::movdqu_rm(dst, mem)),
                    _ => emit(code, encode::movsd_rm(dst, mem)),
                }
                commit_dst_xmm(code, func, ra, inst_val, dst);
            } else if node.ty == ir::Type::I128 {
                emit(code, encode::mov64_rm(Gpr::R11, MemoryOperand::base_disp(Gpr::R10, 8)));
                emit(code, encode::mov64_rm(Gpr::R10, MemoryOperand::base_disp(Gpr::R10, 0)));
                commit_i128_pair(code, ra, inst_val, Gpr::R10, Gpr::R11);
            } else {
                let dst = dst_gpr(ra, inst_val, Gpr::R10);
                emit(code, encode::mov64_rm(dst, MemoryOperand::base_disp(Gpr::R10, 0)));
                commit_dst_gpr(code, ra, inst_val, dst);
            }
            let ap2 = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::R11);
            emit(code, encode::mov64_rm(Gpr::R10, MemoryOperand::base_disp(ap2, 0)));
            emit(code, encode::add64_ri(Gpr::R10, step));
            emit(code, encode::mov64_mr(MemoryOperand::base_disp(ap2, 0), Gpr::R10));
        }

        ir::Opcode::VaEnd => {
            // No-op on x86-64.
        }

        ir::Opcode::ResumeUnwind => {
            let arg0_reg = if target.os == ir::Os::Windows { Gpr::Rcx } else { Gpr::Rdi };
            let exn = load_val_gpr(code, func, ra, ir::Value(node.args[0]), arg0_reg);
            if exn != arg0_reg {
                emit(code, encode::mov64_rr(arg0_reg, exn));
            }
            if let Some(resume_sym) = unwind_resume_sym {
                emit(code, encode::call_rel32(0));
                let disp_off = (code.len() - 4) as u32;
                relocs.push(Reloc {
                    section: SectionId::Text,
                    offset: disp_off,
                    sym: resume_sym,
                    kind: RelocKind::PcRel32,
                    addend: -4,
                });
            }
            emit(code, encode::ud2());
        }
        _ => unreachable!("unexpected opcode in lower_ctl"),

    }
}

/// System V `va_arg`: computes the next argument's address into R10 and advances the `va_list`
/// at `[ap]`. The argument comes from the register save area while the offset field at
/// `[ap + field]` is at most `last` (it then grows by `reg_step`), else from the overflow area
/// (which grows by `stack_step`, after rounding up to 16 if `align16`).
fn sysv_va_arg_addr(code: &mut Vec<u8>, ap: Gpr, field: i32, last: i32, reg_step: i32, stack_step: i32, align16: bool) {
    emit(code, encode::mov32_rm(Gpr::R10, MemoryOperand::base_disp(ap, field)));
    emit(code, encode::cmp32_ri(Gpr::R10, last));
    let ja_pos = code.len();
    emit(code, encode::jcc_rel8(CondCode::A, 0));
    // From the register save area:
    emit(code, encode::add64_ri(Gpr::R10, reg_step));
    emit(code, encode::mov32_mr(MemoryOperand::base_disp(ap, field), Gpr::R10));
    emit(code, encode::sub64_ri(Gpr::R10, reg_step));
    emit(code, encode::add64_rm(Gpr::R10, MemoryOperand::base_disp(ap, 16)));
    let jmp_pos = code.len();
    emit(code, encode::jmp_rel8(0));
    // From the overflow area on the stack:
    code[ja_pos + 1] = (code.len() - (ja_pos + 2)) as u8;
    emit(code, encode::mov64_rm(Gpr::R10, MemoryOperand::base_disp(ap, 8)));
    if align16 {
        emit(code, encode::add64_ri(Gpr::R10, 15));
        emit(code, encode::and64_ri(Gpr::R10, -16));
    }
    emit(code, encode::add64_ri(Gpr::R10, stack_step));
    emit(code, encode::mov64_mr(MemoryOperand::base_disp(ap, 8), Gpr::R10));
    emit(code, encode::sub64_ri(Gpr::R10, stack_step));
    code[jmp_pos + 1] = (code.len() - (jmp_pos + 2)) as u8;
}
