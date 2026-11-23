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
        ir::Opcode::Call | ir::Opcode::CallIndirect | ir::Opcode::CallUnwind => {
            let is_variadic = (node.subop & 0x80) != 0;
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
            let arg_types: Vec<ir::Type> = call_args
                .iter()
                .map(|&v| func.value_type(v))
                .collect();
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
            let call_abi = AbiSig::compute_with_attrs(
                target,
                ir::CallConv::C,
                &arg_types,
                call_attrs,
                &ret_types,
            );

            // 1. Store any outgoing stack arguments (`ArgLoc::Stack`), `byval(size, align)` aggregates,
            //    and Win64 `CallConv::C` indirect `i128` temporary copies at `[RSP + offset]`:
            let mut win64_indirect_i128_k = 0i32;
            let mut win64_indirect_i128_offs: Vec<Option<i32>> = vec![None; call_args.len()];
            for (i, &arg_val) in call_args.iter().enumerate() {
                if arg_types[i] == ir::Type::I128 && call_abi.params[i].as_x86_gpr().is_some() {
                    let copy_off = (call_abi.stack_arg_bytes as i32) - ((win64_indirect_i128_k + 1) * 16);
                    win64_indirect_i128_k += 1;
                    win64_indirect_i128_offs[i] = Some(copy_off);
                    let lo = load_i128_half(code, func, ra, arg_val, false, Gpr::R10);
                    emit(code, encode::mov64_mr(MemoryOperand::base_disp(Gpr::Rsp, copy_off), lo));
                    let hi = load_i128_half(code, func, ra, arg_val, true, Gpr::R10);
                    emit(code, encode::mov64_mr(MemoryOperand::base_disp(Gpr::Rsp, copy_off + 8), hi));
                    continue;
                }
                if let obsidian_abi::ArgLoc::Stack { offset, size, .. } = call_abi.params[i] {
                    if size == 0 {
                        // `byval(size, align)` aggregate: copy `byval_size` bytes from `[arg_val]` into `[RSP + offset]`:
                        let byval_size = call_attrs.get(i).map(|a| a.byval_size).unwrap_or(8);
                        let src_ptr = load_val_gpr(code, func, ra, arg_val, Gpr::R10);
                        let mut copied = 0u32;
                        while copied + 8 <= byval_size {
                            emit(
                                code,
                                encode::mov64_rm(
                                    Gpr::R11,
                                    MemoryOperand::base_disp(src_ptr, copied as i32),
                                ),
                            );
                            emit(
                                code,
                                encode::mov64_mr(
                                    MemoryOperand::base_disp(Gpr::Rsp, offset + (copied as i32)),
                                    Gpr::R11,
                                ),
                            );
                            copied += 8;
                        }
                        if copied + 4 <= byval_size {
                            emit(
                                code,
                                encode::mov32_rm(
                                    Gpr::R11,
                                    MemoryOperand::base_disp(src_ptr, copied as i32),
                                ),
                            );
                            emit(
                                code,
                                encode::mov32_mr(
                                    MemoryOperand::base_disp(Gpr::Rsp, offset + (copied as i32)),
                                    Gpr::R11,
                                ),
                            );
                            copied += 4;
                        }
                        if copied + 2 <= byval_size {
                            emit(
                                code,
                                encode::movzx32_rm16(
                                    Gpr::R11,
                                    MemoryOperand::base_disp(src_ptr, copied as i32),
                                ),
                            );
                            emit(
                                code,
                                encode::mov16_mr(
                                    MemoryOperand::base_disp(Gpr::Rsp, offset + (copied as i32)),
                                    Gpr::R11,
                                ),
                            );
                            copied += 2;
                        }
                        if copied < byval_size {
                            emit(
                                code,
                                encode::movzx32_rm8(
                                    Gpr::R11,
                                    MemoryOperand::base_disp(src_ptr, copied as i32),
                                ),
                            );
                            emit(
                                code,
                                encode::mov8_mr(
                                    MemoryOperand::base_disp(Gpr::Rsp, offset + (copied as i32)),
                                    Gpr::R11,
                                ),
                            );
                        }
                        continue;
                    }
                    let mem = MemoryOperand::base_disp(Gpr::Rsp, offset);
                    if arg_types[i] == ir::Type::I128 {
                        let lo = load_i128_half(code, func, ra, arg_val, false, Gpr::R10);
                        emit(code, encode::mov64_mr(mem, lo));
                        let hi = load_i128_half(code, func, ra, arg_val, true, Gpr::R10);
                        emit(code, encode::mov64_mr(MemoryOperand::base_disp(Gpr::Rsp, offset + 8), hi));
                    } else if matches!(arg_types[i], ir::Type::F32 | ir::Type::F64) {
                        let src_xmm = load_val_xmm(
                            code,
                            func,
                            ra,
                            arg_val,
                            fp_scratch0,
                            Gpr::R10,
                        );
                        if arg_types[i] == ir::Type::F32 {
                            emit(code, encode::movss_mr(mem, src_xmm));
                        } else {
                            emit(code, encode::movsd_mr(mem, src_xmm));
                        }
                    } else {
                        let src_reg = load_val_gpr(code, func, ra, arg_val, Gpr::R10);
                        emit(code, encode::mov64_mr(mem, src_reg));
                    }
                }
            }

            // 2. Marshal XMM floating-point register arguments without clobbering live XMM arguments:
            let mut xmm_moves: Vec<(SimdReg, SimdReg)> = Vec::new();
            for (i, &arg_val) in call_args.iter().enumerate() {
                if let Some(dst_xmm) = call_abi.params[i].as_x86_simd() {
                    if let Some(src_xmm) = ra.loc(arg_val).as_x86_simd() {
                        if src_xmm != dst_xmm {
                            xmm_moves.push((dst_xmm, src_xmm));
                        }
                    }
                }
            }
            let xmm_conflict = xmm_moves.iter().enumerate().any(|(i, &(dst, _))| {
                xmm_moves[i + 1..].iter().any(|&(_, later_src)| later_src == dst)
            });
            if xmm_conflict {
                for &(_, src_xmm) in &xmm_moves {
                    emit(code, encode::movq_r64_xmm(Gpr::R10, src_xmm));
                    emit(code, encode::push64_r(Gpr::R10));
                }
                for &(dst_xmm, _) in xmm_moves.iter().rev() {
                    emit(code, encode::pop64_r(Gpr::R10));
                    emit(code, encode::movq_xmm_r64(dst_xmm, Gpr::R10));
                }
            } else {
                for &(dst_xmm, src_xmm) in &xmm_moves {
                    emit(code, encode::movaps_rr(dst_xmm, src_xmm));
                }
            }
            for (i, &arg_val) in call_args.iter().enumerate() {
                if let Some(dst_xmm) = call_abi.params[i].as_x86_simd() {
                    if ra.loc(arg_val).as_x86_simd().is_none() {
                        let src_xmm =
                            load_val_xmm(code, func, ra, arg_val, dst_xmm, Gpr::R10);
                        if src_xmm != dst_xmm {
                            emit(code, encode::movaps_rr(dst_xmm, src_xmm));
                        }
                    }
                }
            }

            // 3. If indirect (`CallIndirect` or indirect `CallUnwind`), load the callee pointer into `R11` before marshaling GPR arguments:
            if let Some(callee_val) = indirect_callee {
                let callee_reg = load_val_gpr(code, func, ra, callee_val, Gpr::R11);
                if callee_reg != Gpr::R11 {
                    emit(code, encode::mov64_rr(Gpr::R11, callee_reg));
                }
            }

            // 4. Marshal register arguments without clobbering live GPR arguments:
            let mut gpr_moves: Vec<(Gpr, Gpr)> = Vec::new();
            for (i, &arg_val) in call_args.iter().enumerate() {
                if let Some(dst_reg) = call_abi.params[i].as_x86_gpr() {
                    if let Some(src_reg) = ra.loc(arg_val).as_x86_gpr() {
                        if src_reg != dst_reg {
                            gpr_moves.push((dst_reg, src_reg));
                        }
                    }
                } else if let obsidian_abi::ArgLoc::RegPair {
                    bank: obsidian_abi::RegBank::Gpr,
                    lo_reg,
                    hi_reg,
                } = call_abi.params[i]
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
            let has_conflict = gpr_moves.iter().enumerate().any(|(i, &(dst, _))| {
                gpr_moves[i + 1..].iter().any(|&(_, later_src)| later_src == dst)
            });
            if has_conflict {
                for &(_, src_reg) in &gpr_moves {
                    emit(code, encode::push64_r(src_reg));
                }
                for &(dst_reg, _) in gpr_moves.iter().rev() {
                    emit(code, encode::pop64_r(dst_reg));
                }
            } else {
                for &(dst_reg, src_reg) in &gpr_moves {
                    emit(code, encode::mov64_rr(dst_reg, src_reg));
                }
            }
            for (i, &arg_val) in call_args.iter().enumerate() {
                if let Some(dst_reg) = call_abi.params[i].as_x86_gpr() {
                    if let Some(copy_off) = win64_indirect_i128_offs[i] {
                        emit(
                            code,
                            encode::lea64(dst_reg, MemoryOperand::base_disp(Gpr::Rsp, copy_off)),
                        );
                    } else if ra.loc(arg_val).as_x86_gpr().is_none() {
                        let src_reg = load_val_gpr(code, func, ra, arg_val, dst_reg);
                        if src_reg != dst_reg {
                            emit(code, encode::mov64_rr(dst_reg, src_reg));
                        }
                    }
                    let ext = call_attrs
                        .get(i)
                        .map(|a| a.ext)
                        .unwrap_or(ir::ArgExt::None);
                    if ext != ir::ArgExt::None
                        && matches!(arg_types[i], ir::Type::I1 | ir::Type::I8 | ir::Type::I16)
                    {
                        let _ = normalize_subword_x86(
                            code,
                            dst_reg,
                            dst_reg,
                            arg_types[i],
                            ext == ir::ArgExt::Sext,
                        );
                    }
                } else if let obsidian_abi::ArgLoc::RegPair {
                    bank: obsidian_abi::RegBank::Gpr,
                    lo_reg,
                    hi_reg,
                } = call_abi.params[i]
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

            // 4b. Variadic ABI requirements:
            // - Win64: mirror any floating-point argument in slots 0..4 (`XMM0..XMM3`) into `RCX/RDX/R8/R9`.
            // - SysV64: set `AL` (`RAX`) to the number of vector registers (`0..=8`) holding FP arguments.
            if is_variadic {
                if target.os == ir::Os::Windows {
                    const WIN64_GPRS: [Gpr; 4] = [Gpr::Rcx, Gpr::Rdx, Gpr::R8, Gpr::R9];
                    for (i, loc) in call_abi.params.iter().enumerate().take(4) {
                        if let Some(dst_xmm) = loc.as_x86_simd() {
                            emit(code, encode::movq_r64_xmm(WIN64_GPRS[i], dst_xmm));
                        }
                    }
                } else {
                    let xmm_count = call_abi
                        .params
                        .iter()
                        .filter(|loc| loc.as_x86_simd().is_some())
                        .count()
                        .min(8);
                    if xmm_count == 0 {
                        emit(code, encode::xor32_rr(Gpr::Rax, Gpr::Rax));
                    } else {
                        emit(code, encode::mov32_ri(Gpr::Rax, xmm_count as i32));
                    }
                }
            }

            // 5. Emit direct or indirect call:
            let call_start = code.len() as u32;
            if indirect_callee.is_some() {
                emit(code, encode::call64_r(Gpr::R11));
            } else {
                let sym = if node.op == ir::Opcode::CallUnwind {
                    func.call_unwinds[node.args[1] as usize].sym
                } else {
                    ir::Sym(node.args[0])
                };
                emit(code, encode::call_rel32(0));
                let disp_off = (code.len() - 4) as u32;
                relocs.push(Reloc {
                    section: SectionId::Text,
                    offset: disp_off,
                    sym,
                    kind: RelocKind::PcRel32,
                    addend: -4,
                });
            }
            if node.op == ir::Opcode::CallUnwind {
                let u = &func.call_unwinds[node.args[1] as usize];
                pending_call_sites.push((call_start, (code.len() as u32) - call_start, u.unwind_bb));
            }

            // 6. Commit single (`RAX` / `XMM0`), 2-register pair, or 3-/4-register HFA/HVA return values:
            if node.ty != ir::Type::Void {
                if node.ty == ir::Type::I128 {
                    if let Some(ret_xmm) = call_abi.returns.first().and_then(|l| l.as_x86_simd()) {
                        // Win64 `CallConv::C` returns 128-bit values in `XMM0`:
                        emit(code, encode::movq_r64_xmm(Gpr::R10, ret_xmm));
                        emit(code, encode::pshufd_rri(fp_scratch0, ret_xmm, 0xEE));
                        emit(code, encode::movq_r64_xmm(Gpr::R11, fp_scratch0));
                        commit_i128_pair(code, ra, inst_val, Gpr::R10, Gpr::R11);
                    } else {
                        commit_i128_pair(code, ra, inst_val, Gpr::Rax, Gpr::Rdx);
                    }
                } else if node.has_second_result() && extra_results.len() >= 2 {
                    // 3- or 4-element multi-register return (`XMM0..XMM3` or `RAX, RDX, RCX, R8`):
                    let mut all_vals = Vec::with_capacity(1 + extra_results.len());
                    all_vals.push(inst_val);
                    all_vals.extend_from_slice(&extra_results);

                    // First, store any spilled return values directly from their physical return registers:
                    for (ri, &val) in all_vals.iter().enumerate() {
                        if let Some(&ret_loc) = call_abi.returns.get(ri) {
                            if let Some(src_xmm) = ret_loc.as_x86_simd() {
                                if ra.loc(val).as_x86_simd().is_none() {
                                    commit_dst_xmm(code, func, ra, val, src_xmm);
                                }
                            } else if let Some(src_gpr) = ret_loc.as_x86_gpr() {
                                if ra.loc(val).as_x86_gpr().is_none() {
                                    commit_dst_gpr(code, ra, val, src_gpr);
                                }
                            }
                        }
                    }

                    // Second, resolve register-to-register return moves (acyclic first, then break cycles via scratch):
                    let mut xmm_pending: Vec<(SimdReg, SimdReg)> = Vec::new();
                    let mut gpr_pending: Vec<(Gpr, Gpr)> = Vec::new();
                    for (ri, &val) in all_vals.iter().enumerate() {
                        if let Some(&ret_loc) = call_abi.returns.get(ri) {
                            if let (Some(dst_x), Some(src_x)) =
                                (ra.loc(val).as_x86_simd(), ret_loc.as_x86_simd())
                            {
                                if dst_x != src_x {
                                    xmm_pending.push((dst_x, src_x));
                                }
                            } else if let (Some(dst_g), Some(src_g)) =
                                (ra.loc(val).as_x86_gpr(), ret_loc.as_x86_gpr())
                            {
                                if dst_g != src_g {
                                    gpr_pending.push((dst_g, src_g));
                                }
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
                } else if node.has_second_result() {
                    let res2_val = ir::Value(inst_val.0 + 1);
                    let ret_loc0 = call_abi
                        .returns
                        .first()
                        .copied()
                        .unwrap_or_else(|| obsidian_abi::ArgLoc::gpr(Gpr::Rax.hw_id()));
                    let ret_loc1 = call_abi
                        .returns
                        .get(1)
                        .copied()
                        .unwrap_or_else(|| obsidian_abi::ArgLoc::gpr(Gpr::Rdx.hw_id()));

                    // Copy both physical return registers into scratch registers before committing
                    // so writing `inst_val` never clobbers the physical return register for `res2_val`.
                    if let Some(x0) = ret_loc0.as_x86_simd() {
                        emit(code, encode::movaps_rr(fp_scratch0, x0));
                    } else if let Some(r0) = ret_loc0.as_x86_gpr() {
                        emit(code, encode::mov64_rr(Gpr::R10, r0));
                    }
                    if let Some(x1) = ret_loc1.as_x86_simd() {
                        emit(code, encode::movaps_rr(fp_scratch1, x1));
                    } else if let Some(r1) = ret_loc1.as_x86_gpr() {
                        emit(code, encode::mov64_rr(Gpr::R11, r1));
                    }

                    if ret_loc0.as_x86_simd().is_some() {
                        let dst0 = dst_xmm(ra, inst_val, fp_scratch0);
                        if dst0 != fp_scratch0 {
                            emit(code, encode::movaps_rr(dst0, fp_scratch0));
                        }
                        commit_dst_xmm(code, func, ra, inst_val, dst0);
                    } else {
                        let dst0 = dst_gpr(ra, inst_val, Gpr::R10);
                        if dst0 != Gpr::R10 {
                            emit(code, encode::mov64_rr(dst0, Gpr::R10));
                        }
                        commit_dst_gpr(code, ra, inst_val, dst0);
                    }

                    if ret_loc1.as_x86_simd().is_some() {
                        let dst1 = dst_xmm(ra, res2_val, fp_scratch1);
                        if dst1 != fp_scratch1 {
                            emit(code, encode::movaps_rr(dst1, fp_scratch1));
                        }
                        commit_dst_xmm(code, func, ra, res2_val, dst1);
                    } else {
                        let dst1 = dst_gpr(ra, res2_val, Gpr::R11);
                        if dst1 != Gpr::R11 {
                            emit(code, encode::mov64_rr(dst1, Gpr::R11));
                        }
                        commit_dst_gpr(code, ra, res2_val, dst1);
                    }
                } else if matches!(node.ty, ir::Type::F32 | ir::Type::F64 | ir::Type::V128) {
                    let dst = dst_xmm(ra, inst_val, SimdReg::V0);
                    if dst != SimdReg::V0 {
                        emit(code, encode::movaps_rr(dst, SimdReg::V0));
                    }
                    commit_dst_xmm(code, func, ra, inst_val, dst);
                } else {
                    let dst = dst_gpr(ra, inst_val, Gpr::Rax);
                    if dst != Gpr::Rax {
                        emit(code, encode::mov64_rr(dst, Gpr::Rax));
                    }
                    commit_dst_gpr(code, ra, inst_val, dst);
                }
            }

            if node.op == ir::Opcode::CallUnwind {
                let u = &func.call_unwinds[node.args[1] as usize];
                emit_block_arg_moves(code, func, ra, u.normal_bb, &u.normal_args, fp_scratch0);
                if u.normal_bb.index() != b_idx + 1 {
                    emit(code, encode::jmp_rel32(0));
                    patches.push(BranchPatch {
                        disp32_offset: code.len() - 4,
                        next_ip_offset: code.len(),
                        target_block: u.normal_bb,
                    });
                }
            }
        }


        ir::Opcode::TailCall | ir::Opcode::TailCallIndirect => {
            let call_args = &func.value_lists[node.args[1] as usize];
            let arg_types: Vec<ir::Type> = call_args.iter().map(|&v| func.value_type(v)).collect();
            let call_abi = AbiSig::compute(target, ir::CallConv::C, &arg_types, &func.return_types);
            let indirect_val = if node.op == ir::Opcode::TailCallIndirect {
                Some(ir::Value(node.args[0]))
            } else {
                None
            };

            let mut gpr_moves: Vec<(Gpr, ir::Value)> = Vec::new();
            let mut fp_moves: Vec<(SimdReg, ir::Value, ir::Type)> = Vec::new();
            for (arg_i, &arg_val) in call_args.iter().enumerate() {
                if let Some(dst_g) = call_abi.params[arg_i].as_x86_gpr() {
                    gpr_moves.push((dst_g, arg_val));
                } else if let Some(dst_x) = call_abi.params[arg_i].as_x86_simd() {
                    fp_moves.push((dst_x, arg_val, arg_types[arg_i]));
                }
            }
            let mut pushed = 0i32;
            for &(_, arg_val) in &gpr_moves {
                let r = if let Some(reg) = ra.loc(arg_val).as_x86_gpr() {
                    reg
                } else if func.insts[arg_val.index()].op == ir::Opcode::Const {
                    emit_materialize_const(code, Gpr::R10, func.const_bits(arg_val).unwrap_or(0) as i64);
                    Gpr::R10
                } else if let Some(sp_off) = ra.spill_sp_offset(arg_val) {
                    emit(code, encode::mov64_rm(Gpr::R10, MemoryOperand::base_disp(Gpr::Rsp, sp_off + pushed)));
                    Gpr::R10
                } else if let Some(slot_off) = ra.stack_slot_sp_offset(arg_val) {
                    emit(code, encode::lea64(Gpr::R10, MemoryOperand::base_disp(Gpr::Rsp, slot_off + pushed)));
                    Gpr::R10
                } else {
                    emit_materialize_const(code, Gpr::R10, 0);
                    Gpr::R10
                };
                emit(code, encode::push64_r(r));
                pushed += 8;
            }
            if let Some(callee_val) = indirect_val {
                let r = if let Some(reg) = ra.loc(callee_val).as_x86_gpr() {
                    reg
                } else if let Some(sp_off) = ra.spill_sp_offset(callee_val) {
                    emit(code, encode::mov64_rm(Gpr::R10, MemoryOperand::base_disp(Gpr::Rsp, sp_off + pushed)));
                    Gpr::R10
                } else {
                    emit_materialize_const(code, Gpr::R10, 0);
                    Gpr::R10
                };
                emit(code, encode::push64_r(r));
                pushed += 8;
            }
            for &(dst_x, arg_val, ty) in &fp_moves {
                let src_x = if let Some(x) = ra.loc(arg_val).as_x86_simd() {
                    x
                } else if let Some(sp_off) = ra.spill_sp_offset(arg_val) {
                    let mem = MemoryOperand::base_disp(Gpr::Rsp, sp_off + pushed);
                    match ty {
                        ir::Type::F32 => emit(code, encode::movss_rm(fp_scratch0, mem)),
                        ir::Type::V128 => emit(code, encode::movdqu_rm(fp_scratch0, mem)),
                        _ => emit(code, encode::movsd_rm(fp_scratch0, mem)),
                    }
                    fp_scratch0
                } else {
                    load_val_xmm(code, func, ra, arg_val, fp_scratch0, Gpr::R10)
                };
                if dst_x != src_x {
                    emit(code, encode::movaps_rr(dst_x, src_x));
                }
            }
            if indirect_val.is_some() {
                emit(code, encode::pop64_r(Gpr::R10));
            }
            for &(dst_g, _) in gpr_moves.iter().rev() {
                emit(code, encode::pop64_r(dst_g));
            }

            if !func.attrs.no_prologue {
                if has_dyn_alloc {
                    emit(code, encode::mov64_rr(Gpr::Rsp, Gpr::Rbp));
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

            if node.op == ir::Opcode::TailCall {
                emit(code, encode::jmp_rel32(0));
                let disp_off = (code.len() - 4) as u32;
                relocs.push(Reloc {
                    section: SectionId::Text,
                    offset: disp_off,
                    sym: ir::Sym(node.args[0]),
                    kind: RelocKind::PcRel32,
                    addend: -4,
                });
            } else {
                emit(code, encode::jmp64_r(Gpr::R10));
            }
        }


        _ => unreachable!(),
    }
}
