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
        needs_fp_lr_save,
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
            let idx_reg = load_val_gpr(code, func, ra, idx_val, Gpr::X16);

            // Emit an O(1) inline PC-relative jump table when dense (`>= 4` cases, span <= 256):
            let dense_jtab = if table.cases.len() >= 4 {
                let min_k = table.cases.iter().map(|&(k, _)| k).min().unwrap();
                let max_k = table.cases.iter().map(|&(k, _)| k).max().unwrap();
                let span_u64 = max_k.saturating_sub(min_k).saturating_add(1);
                if span_u64 <= 256 && (table.cases.len() as u64) * 2 >= span_u64 {
                    Some((min_k, span_u64 as usize))
                } else {
                    None
                }
            } else {
                None
            };

            if let Some((min_k, span)) = dense_jtab {
                match idx_ty {
                    ir::Type::I8 => emit(code, encode::uxtb(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(idx_reg))),
                    ir::Type::I16 => emit(code, encode::uxth(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(idx_reg))),
                    ir::Type::I32 => emit(code, encode::mov32_rr(Gpr::X16, idx_reg)),
                    _ => {
                        if idx_reg != Gpr::X16 {
                            emit(code, encode::mov64_rr(Gpr::X16, idx_reg));
                        }
                    }
                }
                if min_k != 0 {
                    if min_k <= 0xFFF {
                        emit(code, encode::sub64_imm(GprOrSp::Gpr(Gpr::X16), GprOrSp::Gpr(Gpr::X16), min_k as u16, false));
                    } else {
                        emit_materialize_const(code, Gpr::X17, min_k);
                        emit(code, encode::sub64_shifted(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17), Shift::NONE));
                    }
                }
                emit(code, encode::cmp64_imm(GprOrSp::Gpr(Gpr::X16), span as u16, false));
                let b_def_off = code.len();
                emit(code, encode::b_cond_rel19(CondCode::CS, 0));
                patches.push(BranchPatch {
                    inst_offset: b_def_off,
                    kind: BranchPatchKind::BCond19,
                    target_block: table.default_bb,
                });
                // PC-relative inline i32 offset table starts +16 bytes after `adr`:
                emit(code, encode::adr(GprOrXzr::Gpr(Gpr::X17), 16));
                emit(code, encode::ldrsw64_reg_lsl2(GprOrXzr::Gpr(Gpr::X16), Gpr::X17, Gpr::X16));
                emit(code, encode::add64_shifted(GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X16), Shift::NONE));
                emit(code, encode::br_reg(Gpr::X17));

                let table_base = code.len();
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
                    if case_bits <= 0xFFF {
                        emit(
                            code,
                            encode::cmp64_imm(GprOrSp::Gpr(idx_reg), case_bits as u16, false),
                        );
                    } else {
                        emit_materialize_const(code, Gpr::X17, case_bits);
                        emit(
                            code,
                            encode::cmp64_shifted(
                                GprOrXzr::Gpr(idx_reg),
                                GprOrXzr::Gpr(Gpr::X17),
                                Shift::NONE,
                            ),
                        );
                    }
                    let inst_offset = code.len();
                    emit(code, encode::b_cond_rel19(CondCode::EQ, 0));
                    patches.push(BranchPatch {
                        inst_offset,
                        kind: BranchPatchKind::BCond19,
                        target_block: target_bb,
                    });
                }

                if table.default_bb.index() != b_idx + 1 {
                    let b_offset = code.len();
                    emit(code, encode::b_rel26(0));
                    patches.push(BranchPatch {
                        inst_offset: b_offset,
                        kind: BranchPatchKind::B26,
                        target_block: table.default_bb,
                    });
                }
            }
        }

        ir::Opcode::Br => {
            let target_bb = ir::Block(node.args[0]);
            let args = &func.value_lists[node.args[1] as usize];
            emit_block_arg_moves(code, func, ra, target_bb, args);
            if target_bb.index() != b_idx + 1 {
                let inst_offset = code.len();
                emit(code, encode::b_rel26(0));
                patches.push(BranchPatch {
                    inst_offset,
                    kind: BranchPatchKind::B26,
                    target_block: target_bb,
                });
            }
        }

        ir::Opcode::BrIf => {
            let cond_val = ir::Value(node.args[0]);
            let targets = &func.br_if_targets[node.args[1] as usize];
            let cond_node = func.insts[cond_val.index()];

            // Check if we can emit a single flagless `CBZ` / `CBNZ` (comparing against 0):
            if folded[cond_val.index()]
                && cond_node.op == ir::Opcode::ICmp
                && cond_node.has_inline_imm1()
                && cond_node.inline_imm1() == 0
                && matches!(
                    ir::IntCC::from_raw(cond_node.subop),
                    Some(ir::IntCC::Eq | ir::IntCC::Ne)
                )
                && targets.then_args.is_empty()
                && targets.else_args.is_empty()
                && (targets.else_bb.index() == b_idx + 1 || targets.then_bb.index() == b_idx + 1)
            {
                let rt_reg =
                    load_val_gpr(code, func, ra, ir::Value(cond_node.args[0]), Gpr::X16);
                let rt = GprOrXzr::Gpr(rt_reg);
                let inst_offset = code.len();
                let is_eq = ir::IntCC::from_raw(cond_node.subop) == Some(ir::IntCC::Eq);
                let (branch_on_zero, target_block) = if targets.else_bb.index() == b_idx + 1 {
                    (is_eq, targets.then_bb)
                } else {
                    (!is_eq, targets.else_bb)
                };
                if branch_on_zero {
                    emit(code, encode::cbz64_rel19(rt, 0));
                } else {
                    emit(code, encode::cbnz64_rel19(rt, 0));
                }
                patches.push(BranchPatch {
                    inst_offset,
                    kind: BranchPatchKind::Cbz19,
                    target_block,
                });
                return;
            }

            let cc = if folded[cond_val.index()] && cond_node.op == ir::Opcode::ICmp {
                emit_icmp_flags(code, func, ra, &cond_node)
            } else if folded[cond_val.index()] && cond_node.op == ir::Opcode::FCmp {
                emit_fcmp_flags(code, func, ra, &cond_node)
            } else {
                let cond_reg = load_val_gpr(code, func, ra, cond_val, Gpr::X16);
                emit(code, encode::cmp64_imm(GprOrSp::Gpr(cond_reg), 0, false));
                CondCode::NE
            };

            if targets.then_args.is_empty() && targets.else_bb.index() == b_idx + 1 {
                let inst_offset = code.len();
                emit(code, encode::b_cond_rel19(cc, 0));
                patches.push(BranchPatch {
                    inst_offset,
                    kind: BranchPatchKind::BCond19,
                    target_block: targets.then_bb,
                });
                emit_block_arg_moves(code, func, ra, targets.else_bb, &targets.else_args);
            } else if targets.else_args.is_empty() && targets.then_bb.index() == b_idx + 1 {
                // Hot-fallthrough fast path (`br_if.likely`): branch on inverted condition to `else_bb`,
                // fall straight into `then_bb` with zero unconditional jump!
                let inst_offset = code.len();
                emit(code, encode::b_cond_rel19(cc.invert(), 0));
                patches.push(BranchPatch {
                    inst_offset,
                    kind: BranchPatchKind::BCond19,
                    target_block: targets.else_bb,
                });
                emit_block_arg_moves(code, func, ra, targets.then_bb, &targets.then_args);
            } else if targets.then_args.is_empty() {
                let inst_offset = code.len();
                emit(code, encode::b_cond_rel19(cc, 0));
                patches.push(BranchPatch {
                    inst_offset,
                    kind: BranchPatchKind::BCond19,
                    target_block: targets.then_bb,
                });
                emit_block_arg_moves(code, func, ra, targets.else_bb, &targets.else_args);
                if targets.else_bb.index() != b_idx + 1 {
                    let b_offset = code.len();
                    emit(code, encode::b_rel26(0));
                    patches.push(BranchPatch {
                        inst_offset: b_offset,
                        kind: BranchPatchKind::B26,
                        target_block: targets.else_bb,
                    });
                }
            } else {
                // Guard `then_args` moves so they only execute when `cc` holds:
                let skip_offset = code.len();
                emit(code, encode::b_cond_rel19(cc.invert(), 0));
                emit_block_arg_moves(code, func, ra, targets.then_bb, &targets.then_args);
                let then_b_offset = code.len();
                emit(code, encode::b_rel26(0));
                patches.push(BranchPatch {
                    inst_offset: then_b_offset,
                    kind: BranchPatchKind::B26,
                    target_block: targets.then_bb,
                });
                let skip_words = ((code.len() as isize) - (skip_offset as isize)) as i32 / 4;
                let patched_skip = encode::b_cond_rel19(cc.invert(), skip_words);
                code[skip_offset..skip_offset + 4].copy_from_slice(&patched_skip.to_le_bytes());
                emit_block_arg_moves(code, func, ra, targets.else_bb, &targets.else_args);
                if targets.else_bb.index() != b_idx + 1 {
                    let b_offset = code.len();
                    emit(code, encode::b_rel26(0));
                    patches.push(BranchPatch {
                        inst_offset: b_offset,
                        kind: BranchPatchKind::B26,
                        target_block: targets.else_bb,
                    });
                }
            }
        }

        ir::Opcode::Ret => {
            let vals = &func.value_lists[node.args[0] as usize];
            if vals.len() == 2
                && ra.loc(vals[1]).as_aarch64_gpr().is_some()
                && ra.loc(vals[1]).as_aarch64_gpr()
                    == ra.abi.returns.first().and_then(|l| l.as_aarch64_gpr())
            {
                let r0 = ra.abi.returns[0].as_aarch64_gpr().unwrap_or(Gpr::X0);
                let r1 = ra.abi.returns[1].as_aarch64_gpr().unwrap_or(Gpr::X1);
                emit(code, encode::mov64_rr(Gpr::X17, r0));
                let src0 = load_val_gpr(code, func, ra, vals[0], r0);
                if src0 != r0 {
                    emit(code, encode::mov64_rr(r0, src0));
                }
                emit(code, encode::mov64_rr(r1, Gpr::X17));
            } else if vals.len() == 2
                && ra.loc(vals[1]).as_aarch64_vec().is_some()
                && ra.loc(vals[1]).as_aarch64_vec()
                    == ra.abi.returns.first().and_then(|l| l.as_aarch64_vec())
            {
                let v0 = ra.abi.returns[0].as_aarch64_vec().unwrap_or(VecReg::V0);
                let v1 = ra.abi.returns[1].as_aarch64_vec().unwrap_or(VecReg::V1);
                emit(code, encode::orr_16b(VecReg::V17, v0, v0));
                let src0 = load_val_vec(code, func, ra, vals[0], v0, Gpr::X16);
                if src0 != v0 {
                    if func.value_type(vals[0]) == ir::Type::F32 {
                        emit(code, encode::fmov_f32_rr(v0, src0));
                    } else {
                        emit(code, encode::fmov_f64_rr(v0, src0));
                    }
                }
                if func.value_type(vals[1]) == ir::Type::F32 {
                    emit(code, encode::fmov_f32_rr(v1, VecReg::V17));
                } else {
                    emit(code, encode::fmov_f64_rr(v1, VecReg::V17));
                }
            } else if vals.len() >= 3 {
                // 3- or 4-element HFA/HVA or multi-register `Ret`: schedule register moves first, then load constants/spills:
                let mut vec_pending: Vec<(VecReg, VecReg)> = Vec::new();
                let mut gpr_pending: Vec<(Gpr, Gpr)> = Vec::new();
                for (ret_i, &v) in vals.iter().enumerate() {
                    if let (Some(ret_v), Some(src_v)) = (
                        ra.abi.returns.get(ret_i).and_then(|l| l.as_aarch64_vec()),
                        ra.loc(v).as_aarch64_vec(),
                    ) {
                        if ret_v != src_v {
                            vec_pending.push((ret_v, src_v));
                        }
                    } else if let (Some(ret_g), Some(src_g)) = (
                        ra.abi.returns.get(ret_i).and_then(|l| l.as_aarch64_gpr()),
                        ra.loc(v).as_aarch64_gpr(),
                    ) {
                        if ret_g != src_g {
                            gpr_pending.push((ret_g, src_g));
                        }
                    }
                }
                while let Some(pos) = (0..vec_pending.len()).find(|&i| {
                    let dst = vec_pending[i].0;
                    !(0..vec_pending.len()).any(|j| j != i && vec_pending[j].1 == dst)
                }) {
                    let (dst, src) = vec_pending.swap_remove(pos);
                    emit(code, encode::orr_16b(dst, src, src));
                }
                if !vec_pending.is_empty() {
                    let neg16 = PairOffset7::try_new_64(-16).unwrap();
                    let pos16 = PairOffset7::try_new_64(16).unwrap();
                    for &(_, src) in &vec_pending {
                        emit(code, encode::fmov_x64_f64(GprOrXzr::Gpr(Gpr::X16), src));
                        emit(code, encode::stp64_pre(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Xzr, GprOrSp::Sp, neg16));
                    }
                    for &(dst, _) in vec_pending.iter().rev() {
                        emit(code, encode::ldp64_post(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Xzr, GprOrSp::Sp, pos16));
                        emit(code, encode::fmov_f64_x64(dst, GprOrXzr::Gpr(Gpr::X16)));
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
                    let neg16 = PairOffset7::try_new_64(-16).unwrap();
                    let pos16 = PairOffset7::try_new_64(16).unwrap();
                    for &(_, src) in &gpr_pending {
                        emit(code, encode::stp64_pre(GprOrXzr::Gpr(src), GprOrXzr::Xzr, GprOrSp::Sp, neg16));
                    }
                    for &(dst, _) in gpr_pending.iter().rev() {
                        emit(code, encode::ldp64_post(GprOrXzr::Gpr(dst), GprOrXzr::Xzr, GprOrSp::Sp, pos16));
                    }
                }
                for (ret_i, &v) in vals.iter().enumerate() {
                    if let Some(ret_v) = ra.abi.returns.get(ret_i).and_then(|l| l.as_aarch64_vec()) {
                        if ra.loc(v).as_aarch64_vec().is_none() {
                            let src_v = load_val_vec(code, func, ra, v, ret_v, Gpr::X16);
                            if src_v != ret_v {
                                emit(code, encode::orr_16b(ret_v, src_v, src_v));
                            }
                        }
                    } else if let Some(ret_g) = ra.abi.returns.get(ret_i).and_then(|l| l.as_aarch64_gpr()) {
                        if ra.loc(v).as_aarch64_gpr().is_none() {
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
                        ra.abi.returns.get(ret_i).and_then(|l| l.as_aarch64_gpr())
                    {
                        let src_reg = load_val_gpr(code, func, ra, v, ret_reg);
                        if src_reg != ret_reg {
                            emit(code, encode::mov64_rr(ret_reg, src_reg));
                        }
                        let v_ty = func.value_type(v);
                        if ret_i == 0
                            && func.attrs.ret_ext != ir::ArgExt::None
                            && matches!(v_ty, ir::Type::I1 | ir::Type::I8 | ir::Type::I16)
                        {
                            let _ = normalize_subword_aarch64(
                                code,
                                ret_reg,
                                ret_reg,
                                v_ty,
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
                            let sl = load_i128_half(code, func, ra, v, false, Gpr::X16);
                            let sh = load_i128_half(code, func, ra, v, true, Gpr::X17);
                            if sh == r_lo {
                                emit(code, encode::mov64_rr(Gpr::X17, sh));
                                if sl != r_lo {
                                    emit(code, encode::mov64_rr(r_lo, sl));
                                }
                                emit(code, encode::mov64_rr(r_hi, Gpr::X17));
                            } else {
                                if sl != r_lo {
                                    emit(code, encode::mov64_rr(r_lo, sl));
                                }
                                if sh != r_hi {
                                    emit(code, encode::mov64_rr(r_hi, sh));
                                }
                            }
                        }
                    } else if let Some(ret_vec) =
                        ra.abi.returns.get(ret_i).and_then(|l| l.as_aarch64_vec())
                    {
                        let src_vec =
                            load_val_vec(code, func, ra, v, ret_vec, Gpr::X16);
                        if src_vec != ret_vec {
                            if func.value_type(v) == ir::Type::F32 {
                                emit(code, encode::fmov_f32_rr(ret_vec, src_vec));
                            } else {
                                emit(code, encode::fmov_f64_rr(ret_vec, src_vec));
                            }
                        }
                    }
                }
            }

            if !func.attrs.no_prologue {
                if has_dyn_alloc {
                    // SP was below the frame by the saved pairs and locals.
                    let below = 16 * saved_gprs.chunks(2).count() as u32 + ra.frame.sp_sub_bytes;
                    emit_sp_from_fp(code, below);
                }
                for (vi, &vreg) in saved_vecs.iter().enumerate() {
                    let sp_off =
                        ra.sp_offset_for_local(ra.vec_save_local_offset + (vi as u32) * 8);
                    if sp_off >= 0 && (sp_off % 8) == 0 && (sp_off / 8) <= 4095 {
                        emit(
                            code,
                            encode::ldr_f64_uimm(vreg, GprOrSp::Sp, (sp_off / 8) as u16),
                        );
                    } else {
                        emit_base_plus_offset(code, Gpr::X17, GprOrSp::Sp, sp_off);
                        emit(
                            code,
                            encode::ldr_f64_uimm(vreg, GprOrSp::Gpr(Gpr::X17), 0),
                        );
                    }
                }
                if ra.frame.sp_sub_bytes > 0 {
                    emit_sp_adjust(code, false, ra.frame.sp_sub_bytes);
                }
                let pos16 = PairOffset7::try_new_64(16).unwrap();
                for pair in saved_gprs.chunks(2).rev() {
                    let r0 = pair[0];
                    let r1 = pair.get(1).copied();
                    emit(code, encode::ldp64_post(
                        GprOrXzr::Gpr(r0),
                        r1.map_or(GprOrXzr::Xzr, GprOrXzr::Gpr),
                        GprOrSp::Sp,
                        pos16,
                    ));
                }
                if needs_fp_lr_save {
                    emit(code, encode::ldp64_post(
                        GprOrXzr::Gpr(Gpr::FP),
                        GprOrXzr::Gpr(Gpr::LR),
                        GprOrSp::Sp,
                        pos16,
                    ));
                }
            }
            emit(code, encode::ret_lr());
        }

        ir::Opcode::Trap => {
            emit(code, encode::brk(1));
        }


        ir::Opcode::VaStart => {
            // Darwin ARM64 / Windows ARM64: variadic arguments start at `[SP_entry + fixed_stack_bytes]`
            // stored as a pointer inside `[ap_ptr]`.
            let ap_ptr = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::X17);
            let var_sp_off = ra.incoming_arg_sp_offset(ra.abi.stack_arg_bytes as i32);
            emit_base_plus_offset(code, Gpr::X16, frame_reg(ra), frame_off(ra, var_sp_off, 0));
            emit_aarch64_store(code, Gpr::X16, GprOrSp::Gpr(ap_ptr), 0, ir::Type::Ptr);
        }

        ir::Opcode::VaArg => {
            // Load `cur = [ap_ptr]`, read `<ty>` from `[cur]`, advance `[ap_ptr] = cur + 8`:
            let ap_ptr = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::X17);
            emit_aarch64_load(code, Gpr::X16, GprOrSp::Gpr(ap_ptr), 0, ir::Type::Ptr, None);
            if matches!(node.ty, ir::Type::F32 | ir::Type::F64 | ir::Type::V128) {
                let dst = dst_vec(ra, inst_val, VecReg::V16);
                emit_aarch64_fp_load(code, dst, GprOrSp::Gpr(Gpr::X16), 0, node.ty);
                commit_dst_vec(code, func, ra, inst_val, dst);
            } else if node.ty == ir::Type::I128 {
                let lo = Gpr::X16;
                emit_aarch64_store(code, ap_ptr, GprOrSp::Sp, -16, ir::Type::Ptr);
                emit_aarch64_load(code, Gpr::X17, GprOrSp::Gpr(lo), 8, ir::Type::I64, None);
                emit_aarch64_load(code, Gpr::X16, GprOrSp::Gpr(lo), 0, ir::Type::I64, None);
                commit_i128_pair(code, ra, inst_val, Gpr::X16, Gpr::X17);
                let ap2 = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::X17);
                emit_aarch64_load(code, Gpr::X16, GprOrSp::Gpr(ap2), 0, ir::Type::Ptr, None);
                emit(code, encode::add64_imm(GprOrSp::Gpr(Gpr::X16), GprOrSp::Gpr(Gpr::X16), 16, false));
                emit_aarch64_store(code, Gpr::X16, GprOrSp::Gpr(ap2), 0, ir::Type::Ptr);
                return;
            } else {
                let dst = dst_gpr(ra, inst_val, Gpr::X16);
                let ap_save = if dst == ap_ptr {
                    emit(code, encode::mov64_rr(Gpr::X17, ap_ptr));
                    Gpr::X17
                } else {
                    ap_ptr
                };
                let cur_ptr = if dst == Gpr::X16 {
                    emit(code, encode::mov64_rr(Gpr::X17, Gpr::X16));
                    // Reload ap_ptr later from stack/reg cleanly:
                    emit_aarch64_load(code, dst, GprOrSp::Gpr(Gpr::X17), 0, node.ty, None);
                    commit_dst_gpr(code, ra, inst_val, dst);
                    let ap2 = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::X17);
                    emit_aarch64_load(code, Gpr::X16, GprOrSp::Gpr(ap2), 0, ir::Type::Ptr, None);
                    emit(code, encode::add64_imm(GprOrSp::Gpr(Gpr::X16), GprOrSp::Gpr(Gpr::X16), 8, false));
                    emit_aarch64_store(code, Gpr::X16, GprOrSp::Gpr(ap2), 0, ir::Type::Ptr);
                    return;
                } else {
                    Gpr::X16
                };
                emit_aarch64_load(code, dst, GprOrSp::Gpr(cur_ptr), 0, node.ty, None);
                commit_dst_gpr(code, ra, inst_val, dst);
                let _ = ap_save;
            }
            // Reload ap_ptr in case `dst` overwrote it or scratch was reused, and advance by 8:
            let ap2 = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::X17);
            emit_aarch64_load(code, Gpr::X16, GprOrSp::Gpr(ap2), 0, ir::Type::Ptr, None);
            emit(code, encode::add64_imm(GprOrSp::Gpr(Gpr::X16), GprOrSp::Gpr(Gpr::X16), 8, false));
            emit_aarch64_store(code, Gpr::X16, GprOrSp::Gpr(ap2), 0, ir::Type::Ptr);
        }

        ir::Opcode::VaEnd => {
            // No-op on AArch64.
        }

        ir::Opcode::ResumeUnwind => {
            let exn = load_val_gpr(code, func, ra, ir::Value(node.args[0]), Gpr::X0);
            if exn != Gpr::X0 {
                emit(code, encode::mov64_rr(Gpr::X0, exn));
            }
            if let Some(resume_sym) = unwind_resume_sym {
                let bl_off = code.len() as u32;
                emit(code, encode::bl_rel26(0));
                relocs.push(Reloc {
                    section: SectionId::Text,
                    offset: bl_off,
                    sym: resume_sym,
                    kind: RelocKind::AArch64Call26,
                    addend: 0,
                });
            }
            emit(code, encode::brk(1));
        }
        _ => unreachable!("unexpected opcode in lower_ctl"),

    }
}
