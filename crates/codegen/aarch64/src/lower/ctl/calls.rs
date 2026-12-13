//! Direct, indirect, unwinding, and tail-call ABI lowering (`Call*`, `TailCall*`).

use crate::lower::*;

pub(super) fn lower_call(ctx: LowerCtx<'_>, inst_val: ir::Value, node: ir::InstNode) {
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
        ir::Opcode::Call | ir::Opcode::CallIndirect | ir::Opcode::CallUnwind => {
            let is_variadic = (node.subop & 0x80) != 0;
            let is_darwin_variadic =
                is_variadic && matches!(target.os, ir::Os::MacOs | ir::Os::Ios);
            let call_args: &[ir::Value] = if node.op == ir::Opcode::CallUnwind {
                &func.call_unwinds[node.args[1] as usize].args
            } else {
                &func.value_lists[node.args[1] as usize]
            };
            let indirect_callee: Option<ir::Value> = if node.op == ir::Opcode::CallIndirect {
                Some(ir::Value(node.args[0]))
            } else if node.op == ir::Opcode::CallUnwind {
                func.call_unwinds[node.args[1] as usize].callee_ptr
            } else {
                None
            };
            let fixed_count = if is_darwin_variadic {
                ((node.subop & 0x7F) as usize).min(call_args.len())
            } else {
                call_args.len()
            };
            let arg_types: Vec<ir::Type> = call_args.iter().map(|&v| func.value_type(v)).collect();
            let extra_results = func.extra_result_values(inst_val);
            let ret_types: Vec<ir::Type> = if node.ty == ir::Type::Void {
                Vec::new()
            } else {
                let mut rts = Vec::with_capacity(1 + extra_results.len());
                rts.push(node.ty);
                for &rv in &extra_results {
                    rts.push(func.insts[rv.index()].ty);
                }
                rts
            };
            let call_attrs = func.call_param_attrs(inst_val);
            let fixed_attrs = if call_attrs.len() > fixed_count {
                &call_attrs[..fixed_count]
            } else {
                call_attrs
            };
            let call_abi = AbiSig::compute_with_attrs(
                target,
                ir::CallConv::C,
                &arg_types[..fixed_count],
                fixed_attrs,
                &ret_types,
            );

            // `byval` arguments over 16 bytes go as pointers to copies, which live just
            // above the outgoing stack arguments (the frame reserves the room).
            let mut byval_copies: Vec<Option<i32>> = vec![None; fixed_count];
            {
                let var_bytes = if is_darwin_variadic { ((call_args.len() - fixed_count) * 8) as u32 } else { 0 };
                let mut off = ((call_abi.stack_arg_bytes + var_bytes + 15) & !15) as i32;
                for (i, a) in fixed_attrs.iter().enumerate().take(fixed_count) {
                    if a.is_byval() && a.byval_size > 16 {
                        byval_copies[i] = Some(off);
                        off += ((a.byval_size + 15) & !15) as i32;
                    }
                }
            }

            // 1. Store any outgoing stack arguments (`ArgLoc::Stack`) and `byval(size, align)` aggregates at `[SP + offset]`:
            for (arg_i, &arg_val) in call_args[..fixed_count].iter().enumerate() {
                if let Some(copy_off) = byval_copies[arg_i] {
                    let src_ptr = load_val_gpr(code, func, ra, arg_val, Gpr::X16);
                    copy_to_sp(code, src_ptr, copy_off, fixed_attrs[arg_i].byval_size);
                    if let obsidian_abi::ArgLoc::Stack { offset, .. } = call_abi.params[arg_i] {
                        emit_base_plus_offset(code, Gpr::X17, GprOrSp::Sp, copy_off);
                        emit_aarch64_store(code, Gpr::X17, GprOrSp::Sp, offset, ir::Type::Ptr);
                    }
                    continue;
                }
                if let obsidian_abi::ArgLoc::Stack { offset, size, .. } = call_abi.params[arg_i] {
                    if size == 0 {
                        let byval_size = fixed_attrs.get(arg_i).map(|a| a.byval_size).unwrap_or(8);
                        let src_ptr = load_val_gpr(code, func, ra, arg_val, Gpr::X16);
                        copy_to_sp(code, src_ptr, offset, byval_size);
                        continue;
                    }
                    if arg_types[arg_i] == ir::Type::I128 {
                        let lo = load_i128_half(code, func, ra, arg_val, false, Gpr::X16);
                        emit_aarch64_store(code, lo, GprOrSp::Sp, offset, ir::Type::I64);
                        let hi = load_i128_half(code, func, ra, arg_val, true, Gpr::X16);
                        emit_aarch64_store(code, hi, GprOrSp::Sp, offset + 8, ir::Type::I64);
                    } else if matches!(arg_types[arg_i], ir::Type::F32 | ir::Type::F64) {
                        let src_vec = load_val_vec(
                            code,
                            func,
                            ra,
                            arg_val,
                            VecReg::V16,
                            Gpr::X16,
                        );
                        emit_aarch64_fp_store(
                            code,
                            src_vec,
                            GprOrSp::Sp,
                            offset,
                            arg_types[arg_i],
                        );
                    } else {
                        let src_reg = load_val_gpr(code, func, ra, arg_val, Gpr::X16);
                        emit_aarch64_store(
                            code,
                            src_reg,
                            GprOrSp::Sp,
                            offset,
                            arg_types[arg_i],
                        );
                    }
                }
            }

            // 1b. Darwin ARM64 ABI: ALL variadic arguments (`arg_i >= fixed_count`) are passed
            // on the stack in 8-byte slots starting after any fixed stack arguments:
            if is_darwin_variadic {
                let base_var_off = call_abi.stack_arg_bytes as i32;
                for (var_idx, &arg_val) in call_args[fixed_count..].iter().enumerate() {
                    let arg_i = fixed_count + var_idx;
                    let slot_off = base_var_off + (var_idx as i32) * 8;
                    if matches!(arg_types[arg_i], ir::Type::F32 | ir::Type::F64) {
                        let src_vec = load_val_vec(
                            code,
                            func,
                            ra,
                            arg_val,
                            VecReg::V16,
                            Gpr::X16,
                        );
                        emit_aarch64_fp_store(
                            code,
                            src_vec,
                            GprOrSp::Sp,
                            slot_off,
                            arg_types[arg_i],
                        );
                    } else {
                        let src_reg = load_val_gpr(code, func, ra, arg_val, Gpr::X16);
                        emit_aarch64_store(
                            code,
                            src_reg,
                            GprOrSp::Sp,
                            slot_off,
                            arg_types[arg_i],
                        );
                    }
                }
            }

            // 2. Marshal floating-point vector register arguments (`V0..V7`) without clobbering live args:
            let mut vec_moves: Vec<(VecReg, VecReg, ir::Type)> = Vec::new();
            for (arg_i, &arg_val) in call_args[..fixed_count].iter().enumerate() {
                if let Some(dst_vec) = call_abi.params[arg_i].as_aarch64_vec() {
                    if let Some(src_vec) = ra.loc(arg_val).as_aarch64_vec() {
                        if src_vec != dst_vec {
                            vec_moves.push((dst_vec, src_vec, arg_types[arg_i]));
                        }
                    }
                }
            }
            let vec_conflict = vec_moves.iter().enumerate().any(|(i, &(dst, _, _))| {
                vec_moves[i + 1..].iter().any(|&(_, later_src, _)| later_src == dst)
            });
            if vec_conflict {
                let neg16 = PairOffset7::try_new_64(-16).unwrap();
                let pos16 = PairOffset7::try_new_64(16).unwrap();
                for &(_, src_vec, _) in &vec_moves {
                    emit(code, encode::fmov_x64_f64(GprOrXzr::Gpr(Gpr::X16), src_vec));
                    emit(
                        code,
                        encode::stp64_pre(
                            GprOrXzr::Gpr(Gpr::X16),
                            GprOrXzr::Xzr,
                            GprOrSp::Sp,
                            neg16,
                        ),
                    );
                }
                for &(dst_vec, _, _) in vec_moves.iter().rev() {
                    emit(
                        code,
                        encode::ldp64_post(
                            GprOrXzr::Gpr(Gpr::X16),
                            GprOrXzr::Xzr,
                            GprOrSp::Sp,
                            pos16,
                        ),
                    );
                    emit(code, encode::fmov_f64_x64(dst_vec, GprOrXzr::Gpr(Gpr::X16)));
                }
            } else {
                for &(dst_vec, src_vec, ty) in &vec_moves {
                    if ty == ir::Type::F32 {
                        emit(code, encode::fmov_f32_rr(dst_vec, src_vec));
                    } else {
                        emit(code, encode::fmov_f64_rr(dst_vec, src_vec));
                    }
                }
            }
            for (arg_i, &arg_val) in call_args[..fixed_count].iter().enumerate() {
                if let Some(dst_vec) = call_abi.params[arg_i].as_aarch64_vec() {
                    if ra.loc(arg_val).as_aarch64_vec().is_none() {
                        let src_vec =
                            load_val_vec(code, func, ra, arg_val, dst_vec, Gpr::X16);
                        if src_vec != dst_vec {
                            if arg_types[arg_i] == ir::Type::F32 {
                                emit(code, encode::fmov_f32_rr(dst_vec, src_vec));
                            } else {
                                emit(code, encode::fmov_f64_rr(dst_vec, src_vec));
                            }
                        }
                    }
                }
            }

            // 3. If indirect (`CallIndirect` or indirect `CallUnwind`), load the callee pointer into `X17` before marshaling `X0..X7`:
            if let Some(callee_val) = indirect_callee {
                let callee_reg = load_val_gpr(code, func, ra, callee_val, Gpr::X17);
                if callee_reg != Gpr::X17 {
                    emit(code, encode::mov64_rr(Gpr::X17, callee_reg));
                }
            }

            // 4. Marshal register arguments without clobbering live GPR arguments:
            let mut gpr_moves: Vec<(Gpr, Gpr)> = Vec::new();
            for (arg_i, &arg_val) in call_args[..fixed_count].iter().enumerate() {
                if let Some(dst_reg) = call_abi.params[arg_i].as_aarch64_gpr() {
                    if let Some(src_reg) = ra.loc(arg_val).as_aarch64_gpr() {
                        if src_reg != dst_reg {
                            gpr_moves.push((dst_reg, src_reg));
                        }
                    }
                } else if let obsidian_abi::ArgLoc::RegPair {
                    bank: obsidian_abi::RegBank::Gpr,
                    lo_reg,
                    hi_reg,
                } = call_abi.params[arg_i]
                {
                    if let obsidian_abi::ArgLoc::RegPair {
                        bank: obsidian_abi::RegBank::Gpr,
                        lo_reg: slo,
                        hi_reg: shi,
                    } = ra.loc(arg_val)
                    {
                        if let (Some(dl), Some(dh), Some(sl), Some(sh)) = (
                            Gpr::from_hw_id(lo_reg),
                            Gpr::from_hw_id(hi_reg),
                            Gpr::from_hw_id(slo),
                            Gpr::from_hw_id(shi),
                        ) {
                            if sl != dl {
                                gpr_moves.push((dl, sl));
                            }
                            if sh != dh {
                                gpr_moves.push((dh, sh));
                            }
                        }
                    }
                }
            }
            // Resolve parallel register moves in-register using scratch `X16` (zero stack ops,
            // preserving `X17` which may hold the indirect callee pointer):
            let mut pending = gpr_moves;
            while !pending.is_empty() {
                if let Some(pos) = pending.iter().enumerate().position(|(i, &(dst, _))| {
                    pending
                        .iter()
                        .enumerate()
                        .all(|(j, &(_, src))| i == j || src != dst)
                }) {
                    let (dst_reg, src_reg) = pending.remove(pos);
                    if dst_reg != src_reg {
                        emit(code, encode::mov64_rr(dst_reg, src_reg));
                    }
                } else {
                    // Break cycle by saving one cycle member's source into `X16`:
                    let (_, cycle_src) = pending[0];
                    emit(code, encode::mov64_rr(Gpr::X16, cycle_src));
                    for &mut (_, ref mut s) in &mut pending {
                        if *s == cycle_src {
                            *s = Gpr::X16;
                        }
                    }
                }
            }
            for (arg_i, &arg_val) in call_args[..fixed_count].iter().enumerate() {
                if let Some(dst_reg) = call_abi.params[arg_i].as_aarch64_gpr() {
                    if ra.loc(arg_val).as_aarch64_gpr().is_none() {
                        let src_reg = load_val_gpr(code, func, ra, arg_val, dst_reg);
                        if src_reg != dst_reg {
                            emit(code, encode::mov64_rr(dst_reg, src_reg));
                        }
                    }
                    let ext = fixed_attrs
                        .get(arg_i)
                        .map(|a| a.ext)
                        .unwrap_or(ir::ArgExt::None);
                    if ext != ir::ArgExt::None
                        && matches!(arg_types[arg_i], ir::Type::I1 | ir::Type::I8 | ir::Type::I16)
                    {
                        let _ = normalize_subword_aarch64(
                            code,
                            dst_reg,
                            dst_reg,
                            arg_types[arg_i],
                            ext == ir::ArgExt::Sext,
                        );
                    }
                } else if let obsidian_abi::ArgLoc::RegPair {
                    bank: obsidian_abi::RegBank::Gpr,
                    lo_reg,
                    hi_reg,
                } = call_abi.params[arg_i]
                {
                    if !matches!(ra.loc(arg_val), obsidian_abi::ArgLoc::RegPair { .. }) {
                        if let (Some(dl), Some(dh)) =
                            (Gpr::from_hw_id(lo_reg), Gpr::from_hw_id(hi_reg))
                        {
                            let sl = load_i128_half(code, func, ra, arg_val, false, dl);
                            if sl != dl {
                                emit(code, encode::mov64_rr(dl, sl));
                            }
                            let sh = load_i128_half(code, func, ra, arg_val, true, dh);
                            if sh != dh {
                                emit(code, encode::mov64_rr(dh, sh));
                            }
                        }
                    }
                }
            }

            // 4b. Point the registers of large `byval` arguments at their copies:
            for (arg_i, copy) in byval_copies.iter().enumerate() {
                if let (Some(copy_off), Some(r)) = (*copy, call_abi.params[arg_i].as_aarch64_gpr()) {
                    emit_base_plus_offset(code, r, GprOrSp::Sp, copy_off);
                }
            }

            // 5. Emit direct (`BL`) or indirect (`BLR X17`) call:
            let call_start = code.len() as u32;
            if indirect_callee.is_some() {
                emit(code, encode::blr(Gpr::X17));
            } else {
                let sym = if node.op == ir::Opcode::CallUnwind {
                    func.call_unwinds[node.args[1] as usize].sym
                } else {
                    ir::Sym(node.args[0])
                };
                emit(code, encode::bl_rel26(0));
                relocs.push(Reloc {
                    section: SectionId::Text,
                    offset: call_start,
                    sym,
                    kind: RelocKind::AArch64Call26,
                    addend: 0,
                });
            }
            if node.op == ir::Opcode::CallUnwind {
                let u = &func.call_unwinds[node.args[1] as usize];
                pending_call_sites.push((call_start, 4, u.unwind_bb));
            }

            // 6. Commit single (`X0` / `V0`), 2-register pair, or 3-/4-register HFA/HVA (`S0..S3` / `D0..D3` / `V0..V3`) return values:
            if node.ty != ir::Type::Void {
                if node.ty == ir::Type::I128 {
                    commit_i128_pair(code, ra, inst_val, Gpr::X0, Gpr::X1);
                } else if node.has_second_result() && extra_results.len() >= 2 {
                    let mut all_vals = Vec::with_capacity(1 + extra_results.len());
                    all_vals.push(inst_val);
                    all_vals.extend_from_slice(&extra_results);

                    // First, store any spilled return values directly from their physical return registers:
                    for (ri, &val) in all_vals.iter().enumerate() {
                        if let Some(&ret_loc) = call_abi.returns.get(ri) {
                            if let Some(src_vec) = ret_loc.as_aarch64_vec() {
                                if ra.loc(val).as_aarch64_vec().is_none() {
                                    commit_dst_vec(code, func, ra, val, src_vec);
                                }
                            } else if let Some(src_gpr) = ret_loc.as_aarch64_gpr() {
                                if ra.loc(val).as_aarch64_gpr().is_none() {
                                    commit_dst_gpr(code, ra, val, src_gpr);
                                }
                            }
                        }
                    }

                    // Second, resolve register-to-register return moves (acyclic first, then break cycles via V16/X16):
                    let mut vec_pending: Vec<(VecReg, VecReg)> = Vec::new();
                    let mut gpr_pending: Vec<(Gpr, Gpr)> = Vec::new();
                    for (ri, &val) in all_vals.iter().enumerate() {
                        if let Some(&ret_loc) = call_abi.returns.get(ri) {
                            if let (Some(dst_v), Some(src_v)) =
                                (ra.loc(val).as_aarch64_vec(), ret_loc.as_aarch64_vec())
                            {
                                if dst_v != src_v {
                                    vec_pending.push((dst_v, src_v));
                                }
                            } else if let (Some(dst_g), Some(src_g)) =
                                (ra.loc(val).as_aarch64_gpr(), ret_loc.as_aarch64_gpr())
                            {
                                if dst_g != src_g {
                                    gpr_pending.push((dst_g, src_g));
                                }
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
                } else if node.has_second_result() {
                    let res2_val = ir::Value(inst_val.0 + 1);
                    let ret_loc0 = call_abi
                        .returns
                        .first()
                        .copied()
                        .unwrap_or_else(|| obsidian_abi::ArgLoc::gpr(Gpr::X0.hw_id5()));
                    let ret_loc1 = call_abi
                        .returns
                        .get(1)
                        .copied()
                        .unwrap_or_else(|| obsidian_abi::ArgLoc::gpr(Gpr::X1.hw_id5()));

                    // Save any spilled GPR results directly from physical return registers `r0`/`r1`
                    // first (so `emit_aarch64_store` can freely use `X16` for large stack offsets
                    // without clobbering the other return value), then move register-resident results
                    // via `X16`/`X17` to avoid clobbering each other.
                    let mut saved0_spilled = false;
                    let mut saved1_spilled = false;
                    if let Some(r0) = ret_loc0.as_aarch64_gpr() {
                        if let Some(sp_off0) = ra.spill_sp_offset(inst_val) {
                            emit_aarch64_store(code, r0, frame_reg(ra), frame_off(ra, sp_off0, 0), node.ty);
                            saved0_spilled = true;
                        }
                    }
                    if let Some(r1) = ret_loc1.as_aarch64_gpr() {
                        if let Some(sp_off1) = ra.spill_sp_offset(res2_val) {
                            let ty2 = func.insts[res2_val.index()].ty;
                            emit_aarch64_store(code, r1, frame_reg(ra), frame_off(ra, sp_off1, 0), ty2);
                            saved1_spilled = true;
                        }
                    }

                    if let Some(v0) = ret_loc0.as_aarch64_vec() {
                        emit(code, encode::orr_16b(VecReg::V16, v0, v0));
                    } else if !saved0_spilled {
                        if let Some(r0) = ret_loc0.as_aarch64_gpr() {
                            emit(code, encode::mov64_rr(Gpr::X16, r0));
                        }
                    }
                    if let Some(v1) = ret_loc1.as_aarch64_vec() {
                        emit(code, encode::orr_16b(VecReg::V17, v1, v1));
                    } else if !saved1_spilled {
                        if let Some(r1) = ret_loc1.as_aarch64_gpr() {
                            emit(code, encode::mov64_rr(Gpr::X17, r1));
                        }
                    }

                    if ret_loc0.as_aarch64_vec().is_some() {
                        let dst0 = dst_vec(ra, inst_val, VecReg::V16);
                        if dst0 != VecReg::V16 {
                            if node.ty == ir::Type::V128 {
                                emit(code, encode::orr_16b(dst0, VecReg::V16, VecReg::V16));
                            } else if node.ty == ir::Type::F32 {
                                emit(code, encode::fmov_f32_rr(dst0, VecReg::V16));
                            } else {
                                emit(code, encode::fmov_f64_rr(dst0, VecReg::V16));
                            }
                        }
                        commit_dst_vec(code, func, ra, inst_val, dst0);
                    } else if !saved0_spilled {
                        let dst0 = dst_gpr(ra, inst_val, Gpr::X16);
                        if dst0 != Gpr::X16 {
                            emit(code, encode::mov64_rr(dst0, Gpr::X16));
                        }
                        commit_dst_gpr(code, ra, inst_val, dst0);
                    }

                    if ret_loc1.as_aarch64_vec().is_some() {
                        let ty2 = func.insts[res2_val.index()].ty;
                        let dst1 = dst_vec(ra, res2_val, VecReg::V17);
                        if dst1 != VecReg::V17 {
                            if ty2 == ir::Type::V128 {
                                emit(code, encode::orr_16b(dst1, VecReg::V17, VecReg::V17));
                            } else if ty2 == ir::Type::F32 {
                                emit(code, encode::fmov_f32_rr(dst1, VecReg::V17));
                            } else {
                                emit(code, encode::fmov_f64_rr(dst1, VecReg::V17));
                            }
                        }
                        commit_dst_vec(code, func, ra, res2_val, dst1);
                    } else if !saved1_spilled {
                        let dst1 = dst_gpr(ra, res2_val, Gpr::X17);
                        if dst1 != Gpr::X17 {
                            emit(code, encode::mov64_rr(dst1, Gpr::X17));
                        }
                        commit_dst_gpr(code, ra, res2_val, dst1);
                    }
                } else if matches!(node.ty, ir::Type::F32 | ir::Type::F64 | ir::Type::V128) {
                    let dst = dst_vec(ra, inst_val, VecReg::V0);
                    if dst != VecReg::V0 {
                        if node.ty == ir::Type::V128 {
                            emit(code, encode::orr_16b(dst, VecReg::V0, VecReg::V0));
                        } else if node.ty == ir::Type::F32 {
                            emit(code, encode::fmov_f32_rr(dst, VecReg::V0));
                        } else {
                            emit(code, encode::fmov_f64_rr(dst, VecReg::V0));
                        }
                    }
                    commit_dst_vec(code, func, ra, inst_val, dst);
                } else {
                    let dst = dst_gpr(ra, inst_val, Gpr::X0);
                    if dst != Gpr::X0 {
                        emit(code, encode::mov64_rr(dst, Gpr::X0));
                    }
                    commit_dst_gpr(code, ra, inst_val, dst);
                }
            }

            if node.op == ir::Opcode::CallUnwind {
                let u = &func.call_unwinds[node.args[1] as usize];
                emit_block_arg_moves(code, func, ra, u.normal_bb, &u.normal_args);
                if u.normal_bb.index() != b_idx + 1 {
                    patches.push(BranchPatch {
                        inst_offset: code.len(),
                        kind: BranchPatchKind::B26,
                        target_block: u.normal_bb,
                    });
                    emit(code, encode::b_rel26(0));
                }
            }
        }


        ir::Opcode::TailCall | ir::Opcode::TailCallIndirect => {
            let call_args = &func.value_lists[node.args[1] as usize];
            let arg_types: Vec<ir::Type> = call_args.iter().map(|&v| func.value_type(v)).collect();
            let call_abi = AbiSig::compute(target, ir::CallConv::C, &arg_types, &func.return_types);

            // Save indirect callee pointer into X16 before marshaling args (or push if needed):
            let indirect_val = if node.op == ir::Opcode::TailCallIndirect {
                Some(ir::Value(node.args[0]))
            } else {
                None
            };

            // Marshal GPR and FP/Vec arguments into ABI argument registers (cycle-safe via stack push):
            let mut gpr_moves: Vec<(Gpr, ir::Value)> = Vec::new();
            let mut fp_moves: Vec<(VecReg, ir::Value, ir::Type)> = Vec::new();
            for (arg_i, &arg_val) in call_args.iter().enumerate() {
                if let Some(dst_gpr_arg) = call_abi.params[arg_i].as_aarch64_gpr() {
                    gpr_moves.push((dst_gpr_arg, arg_val));
                } else if let Some(dst_vec_arg) = call_abi.params[arg_i].as_aarch64_vec() {
                    fp_moves.push((dst_vec_arg, arg_val, arg_types[arg_i]));
                }
            }
            // Push all GPR arg values + optional indirect ptr onto stack, then pop into target regs (100% cycle-safe!):
            let neg16 = PairOffset7::try_new_64(-16).unwrap();
            let pos16 = PairOffset7::try_new_64(16).unwrap();
            let mut total_pushed_bytes = 0i32;
            for &(_, arg_val) in &gpr_moves {
                let r = if let Some(reg) = ra.loc(arg_val).as_aarch64_gpr() {
                    reg
                } else if func.insts[arg_val.index()].op == ir::Opcode::Const {
                    emit_materialize_const(code, Gpr::X16, func.const_bits(arg_val).unwrap_or(0));
                    Gpr::X16
                } else if let Some(sp_off) = ra.spill_sp_offset(arg_val) {
                    emit_aarch64_load(code, Gpr::X16, frame_reg(ra), frame_off(ra, sp_off, total_pushed_bytes), ir::Type::I64, None);
                    Gpr::X16
                } else if let Some(slot_off) = ra.stack_slot_sp_offset(arg_val) {
                    emit_base_plus_offset(code, Gpr::X16, frame_reg(ra), frame_off(ra, slot_off, total_pushed_bytes));
                    Gpr::X16
                } else {
                    emit_materialize_const(code, Gpr::X16, 0);
                    Gpr::X16
                };
                emit(code, encode::stp64_pre(GprOrXzr::Gpr(r), GprOrXzr::Xzr, GprOrSp::Sp, neg16));
                total_pushed_bytes += 16;
            }
            if let Some(callee_val) = indirect_val {
                let r = if let Some(reg) = ra.loc(callee_val).as_aarch64_gpr() {
                    reg
                } else if let Some(sp_off) = ra.spill_sp_offset(callee_val) {
                    emit_aarch64_load(code, Gpr::X16, frame_reg(ra), frame_off(ra, sp_off, total_pushed_bytes), ir::Type::Ptr, None);
                    Gpr::X16
                } else {
                    emit_materialize_const(code, Gpr::X16, 0);
                    Gpr::X16
                };
                emit(code, encode::stp64_pre(GprOrXzr::Gpr(r), GprOrXzr::Xzr, GprOrSp::Sp, neg16));
                total_pushed_bytes += 16;
            }
            // Marshal FP/Vec args while SP is shifted by `total_pushed_bytes`:
            for &(dst_v, arg_val, ty) in &fp_moves {
                let src_v = if let Some(v) = ra.loc(arg_val).as_aarch64_vec() {
                    v
                } else if let Some(sp_off) = ra.spill_sp_offset(arg_val) {
                    emit_aarch64_fp_load(code, VecReg::V16, frame_reg(ra), frame_off(ra, sp_off, total_pushed_bytes), ty);
                    VecReg::V16
                } else {
                    load_val_vec(code, func, ra, arg_val, VecReg::V16, Gpr::X16)
                };
                if dst_v != src_v {
                    emit(code, encode::mov_v16b(dst_v, src_v));
                }
            }
            if indirect_val.is_some() {
                emit(code, encode::ldp64_post(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Xzr, GprOrSp::Sp, pos16));
            }
            for &(dst_r, _) in gpr_moves.iter().rev() {
                emit(code, encode::ldp64_post(GprOrXzr::Gpr(dst_r), GprOrXzr::Xzr, GprOrSp::Sp, pos16));
            }

            // Tear down caller's frame (preserving X0..X7, V0..V7, and X16!):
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

            if node.op == ir::Opcode::TailCall {
                let b_off = code.len() as u32;
                emit(code, encode::b_rel26(0));
                relocs.push(Reloc {
                    section: SectionId::Text,
                    offset: b_off,
                    sym: ir::Sym(node.args[0]),
                    kind: RelocKind::AArch64Call26,
                    addend: 0,
                });
            } else {
                emit(code, encode::br_reg(Gpr::X16));
            }
        }


        _ => unreachable!(),
    }
}

/// Copies `size` bytes from `[src_ptr]` to `[SP + offset]` through `X17`.
fn copy_to_sp(code: &mut Vec<u8>, src_ptr: Gpr, offset: i32, size: u32) {
    let mut copied = 0u32;
    for (step, ty) in [(8u32, ir::Type::I64), (4, ir::Type::I32), (2, ir::Type::I16), (1, ir::Type::I8)] {
        while copied + step <= size && (step == 8 || size - copied < 2 * step) {
            emit_aarch64_load(code, Gpr::X17, GprOrSp::Gpr(src_ptr), copied as i32, ty, None);
            emit_aarch64_store(code, Gpr::X17, GprOrSp::Sp, offset + copied as i32, ty);
            copied += step;
        }
    }
}
