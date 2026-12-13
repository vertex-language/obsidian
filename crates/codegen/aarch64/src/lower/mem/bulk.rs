//! Bulk memory operations (`Opcode::MemCopy`, `Opcode::MemFill`) with bounded unrolling.

use crate::lower::*;

pub(super) fn lower_bulk_mem(ctx: LowerCtx<'_>, inst_val: ir::Value, node: ir::InstNode) {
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
        ir::Opcode::MemCopy => {
            const MAX_UNROLLED_MEMOP_BYTES: usize = 128;
            let dst_val = ir::Value(node.args[0]);
            let src_val = ir::Value(node.args[1]);
            let len_val = func.aux_value(&node);
            let allow_overlap = node.subop != 0;
            let const_len = if allow_overlap {
                None
            } else if node.has_inline_imm1() {
                Some((node.aux16 as u16) as usize)
            } else {
                func.const_bits(len_val).map(|b| b as usize)
            };
            if let Some(0) = const_len {
                // Zero-byte copy is a no-op.
            } else if let Some(len) = const_len.filter(|&l| l <= MAX_UNROLLED_MEMOP_BYTES) {
                let mut cur = 0usize;
                while cur + 8 <= len {
                    let (s_base, s_off) = resolve_base_and_offset(code, func, ra, folded, src_val, cur as i32);
                    emit_aarch64_load(code, Gpr::X17, s_base, s_off, ir::Type::I64, None);
                    let (d_base, d_off) = resolve_base_and_offset(code, func, ra, folded, dst_val, cur as i32);
                    emit_aarch64_store(code, Gpr::X17, d_base, d_off, ir::Type::I64);
                    cur += 8;
                }
                if cur + 4 <= len {
                    let (s_base, s_off) = resolve_base_and_offset(code, func, ra, folded, src_val, cur as i32);
                    emit_aarch64_load(code, Gpr::X17, s_base, s_off, ir::Type::I32, None);
                    let (d_base, d_off) = resolve_base_and_offset(code, func, ra, folded, dst_val, cur as i32);
                    emit_aarch64_store(code, Gpr::X17, d_base, d_off, ir::Type::I32);
                    cur += 4;
                }
                if cur + 2 <= len {
                    let (s_base, s_off) = resolve_base_and_offset(code, func, ra, folded, src_val, cur as i32);
                    emit_aarch64_load(code, Gpr::X17, s_base, s_off, ir::Type::I16, None);
                    let (d_base, d_off) = resolve_base_and_offset(code, func, ra, folded, dst_val, cur as i32);
                    emit_aarch64_store(code, Gpr::X17, d_base, d_off, ir::Type::I16);
                    cur += 2;
                }
                if cur < len {
                    let (s_base, s_off) = resolve_base_and_offset(code, func, ra, folded, src_val, cur as i32);
                    emit_aarch64_load(code, Gpr::X17, s_base, s_off, ir::Type::I8, None);
                    let (d_base, d_off) = resolve_base_and_offset(code, func, ra, folded, dst_val, cur as i32);
                    emit_aarch64_store(code, Gpr::X17, d_base, d_off, ir::Type::I8);
                }
            } else if let Some(len) = const_len {
                // Bounded unrolling: for large constant non-overlapping copies (> 128 bytes),
                // emit a compact 16-byte `ldp`/`stp` post-indexed loop + inline <16-byte tail.
                let dst_reg = load_val_gpr(code, func, ra, dst_val, Gpr::X16);
                if dst_reg != Gpr::X16 {
                    emit(code, encode::mov64_rr(Gpr::X16, dst_reg));
                }
                let src_reg = load_val_gpr(code, func, ra, src_val, Gpr::X17);
                if src_reg != Gpr::X17 {
                    emit(code, encode::mov64_rr(Gpr::X17, src_reg));
                }
                let neg16 = PairOffset7::try_new_64(-16).unwrap();
                let pos16 = PairOffset7::try_new_64(16).unwrap();
                emit(
                    code,
                    encode::stp64_pre(
                        GprOrXzr::Gpr(Gpr::X0),
                        GprOrXzr::Gpr(Gpr::X1),
                        GprOrSp::Sp,
                        neg16,
                    ),
                );
                emit(
                    code,
                    encode::stp64_pre(
                        GprOrXzr::Gpr(Gpr::X2),
                        GprOrXzr::Xzr,
                        GprOrSp::Sp,
                        neg16,
                    ),
                );
                let chunks16 = (len / 16) as u64;
                emit_materialize_const(code, Gpr::X0, chunks16);
                // 4-instruction 16-byte loop:
                emit(
                    code,
                    encode::ldp64_post(
                        GprOrXzr::Gpr(Gpr::X1),
                        GprOrXzr::Gpr(Gpr::X2),
                        GprOrSp::Gpr(Gpr::X17),
                        pos16,
                    ),
                );
                emit(
                    code,
                    encode::stp64_post(
                        GprOrXzr::Gpr(Gpr::X1),
                        GprOrXzr::Gpr(Gpr::X2),
                        GprOrSp::Gpr(Gpr::X16),
                        pos16,
                    ),
                );
                emit(code, encode::sub64_imm(GprOrSp::Gpr(Gpr::X0), GprOrSp::Gpr(Gpr::X0), 1, false));
                emit(code, encode::cbnz64_rel19(GprOrXzr::Gpr(Gpr::X0), -3));
                // Inline tail (0..15 bytes):
                let rem = len % 16;
                let mut cur = 0i32;
                if rem >= 8 {
                    emit_aarch64_load(code, Gpr::X1, GprOrSp::Gpr(Gpr::X17), cur, ir::Type::I64, None);
                    emit_aarch64_store(code, Gpr::X1, GprOrSp::Gpr(Gpr::X16), cur, ir::Type::I64);
                    cur += 8;
                }
                if (rem as i32) - cur >= 4 {
                    emit_aarch64_load(code, Gpr::X1, GprOrSp::Gpr(Gpr::X17), cur, ir::Type::I32, None);
                    emit_aarch64_store(code, Gpr::X1, GprOrSp::Gpr(Gpr::X16), cur, ir::Type::I32);
                    cur += 4;
                }
                if (rem as i32) - cur >= 2 {
                    emit_aarch64_load(code, Gpr::X1, GprOrSp::Gpr(Gpr::X17), cur, ir::Type::I16, None);
                    emit_aarch64_store(code, Gpr::X1, GprOrSp::Gpr(Gpr::X16), cur, ir::Type::I16);
                    cur += 2;
                }
                if (rem as i32) - cur >= 1 {
                    emit_aarch64_load(code, Gpr::X1, GprOrSp::Gpr(Gpr::X17), cur, ir::Type::I8, None);
                    emit_aarch64_store(code, Gpr::X1, GprOrSp::Gpr(Gpr::X16), cur, ir::Type::I8);
                }
                emit(
                    code,
                    encode::ldp64_post(
                        GprOrXzr::Gpr(Gpr::X2),
                        GprOrXzr::Xzr,
                        GprOrSp::Sp,
                        pos16,
                    ),
                );
                emit(
                    code,
                    encode::ldp64_post(
                        GprOrXzr::Gpr(Gpr::X0),
                        GprOrXzr::Gpr(Gpr::X1),
                        GprOrSp::Sp,
                        pos16,
                    ),
                );
            } else {
                // Overlap-safe (`memmove`) byte copy loop preserving `X0` and `X1`.
                let dst_reg = load_val_gpr(code, func, ra, dst_val, Gpr::X16);
                if dst_reg != Gpr::X16 {
                    emit(code, encode::mov64_rr(Gpr::X16, dst_reg));
                }
                let src_reg = load_val_gpr(code, func, ra, src_val, Gpr::X17);
                if src_reg != Gpr::X17 {
                    emit(code, encode::mov64_rr(Gpr::X17, src_reg));
                }
                let neg16 = PairOffset7::try_new_64(-16).unwrap();
                let pos16 = PairOffset7::try_new_64(16).unwrap();
                emit(
                    code,
                    encode::stp64_pre(
                        GprOrXzr::Gpr(Gpr::X0),
                        GprOrXzr::Gpr(Gpr::X1),
                        GprOrSp::Sp,
                        neg16,
                    ),
                );
                if node.has_inline_imm1() {
                    emit_materialize_const(code, Gpr::X0, (node.aux16 as u16) as u64);
                } else if let Some(bits) = func.const_bits(len_val) {
                    emit_materialize_const(code, Gpr::X0, bits);
                } else if let Some(r) = ra.loc(len_val).as_aarch64_gpr() {
                    if r != Gpr::X0 {
                        emit(code, encode::mov64_rr(Gpr::X0, r));
                    }
                } else if let Some(sp_off) = ra.spill_sp_offset(len_val) {
                    emit_aarch64_load(
                        code,
                        Gpr::X0,
                        frame_reg(ra),
                        frame_off(ra, sp_off, 16),
                        ir::Type::I64,
                        None,
                    );
                }
                // Word 0: `cbz x0, +18` -> Word 18 (`ldp`)
                emit(code, encode::cbz64_rel19(GprOrXzr::Gpr(Gpr::X0), 18));
                // Word 1..2: if `dst <= src` (`X16 <= X17`), jump to forward loop (+10 -> Word 12)
                emit(code, encode::cmp64_shifted(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X17), Shift::NONE));
                emit(code, encode::b_cond_rel19(CondCode::LS, 10));
                // Word 3..11: backward copy loop (`dst > src`)
                emit(code, encode::add64_shifted(GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X17), GprOrXzr::Gpr(Gpr::X0), Shift::NONE));
                emit(code, encode::add64_shifted(GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X16), GprOrXzr::Gpr(Gpr::X0), Shift::NONE));
                emit(code, encode::sub64_imm(GprOrSp::Gpr(Gpr::X17), GprOrSp::Gpr(Gpr::X17), 1, false));
                emit(code, encode::sub64_imm(GprOrSp::Gpr(Gpr::X16), GprOrSp::Gpr(Gpr::X16), 1, false));
                emit(code, encode::ldrb_uimm(GprOrXzr::Gpr(Gpr::X1), GprOrSp::Gpr(Gpr::X17), 0));
                emit(code, encode::strb_uimm(GprOrXzr::Gpr(Gpr::X1), GprOrSp::Gpr(Gpr::X16), 0));
                emit(code, encode::sub64_imm(GprOrSp::Gpr(Gpr::X0), GprOrSp::Gpr(Gpr::X0), 1, false));
                emit(code, encode::cbnz64_rel19(GprOrXzr::Gpr(Gpr::X0), -5));
                emit(code, encode::b_rel26(7));
                // Word 12..17: forward copy loop (`dst <= src`)
                emit(code, encode::ldrb_uimm(GprOrXzr::Gpr(Gpr::X1), GprOrSp::Gpr(Gpr::X17), 0));
                emit(code, encode::strb_uimm(GprOrXzr::Gpr(Gpr::X1), GprOrSp::Gpr(Gpr::X16), 0));
                emit(code, encode::add64_imm(GprOrSp::Gpr(Gpr::X17), GprOrSp::Gpr(Gpr::X17), 1, false));
                emit(code, encode::add64_imm(GprOrSp::Gpr(Gpr::X16), GprOrSp::Gpr(Gpr::X16), 1, false));
                emit(code, encode::sub64_imm(GprOrSp::Gpr(Gpr::X0), GprOrSp::Gpr(Gpr::X0), 1, false));
                emit(code, encode::cbnz64_rel19(GprOrXzr::Gpr(Gpr::X0), -5));
                // Word 18: restore `X0`, `X1`
                emit(
                    code,
                    encode::ldp64_post(
                        GprOrXzr::Gpr(Gpr::X0),
                        GprOrXzr::Gpr(Gpr::X1),
                        GprOrSp::Sp,
                        pos16,
                    ),
                );
            }
        }

        ir::Opcode::MemFill => {
            const MAX_UNROLLED_MEMOP_BYTES: usize = 128;
            let dst_val = ir::Value(node.args[0]);
            let byte_val = ir::Value(node.args[1]);
            let len_val = func.aux_value(&node);
            let const_len = if node.has_inline_imm1() {
                Some((node.aux16 as u16) as usize)
            } else {
                func.const_bits(len_val).map(|b| b as usize)
            };
            if let Some(0) = const_len {
                // Zero-byte fill is a no-op.
            } else if let Some(len) = const_len {
                // Broadcast fill byte into 8-byte pattern in `X17` (or use `Xzr` when zero):
                let const_byte = func.const_bits(byte_val).map(|b| (b & 0xFF) as u8);
                let fill_rt = if const_byte == Some(0) {
                    if (len % 16) != 0 {
                        emit_materialize_const(code, Gpr::X17, 0);
                    }
                    GprOrXzr::Xzr
                } else if let Some(b) = const_byte {
                    let pat = u64::from_le_bytes([b; 8]);
                    emit_materialize_const(code, Gpr::X17, pat);
                    GprOrXzr::Gpr(Gpr::X17)
                } else {
                    let br = load_val_gpr(code, func, ra, byte_val, Gpr::X17);
                    if br != Gpr::X17 {
                        emit(code, encode::mov64_rr(Gpr::X17, br));
                    }
                    if len >= 2 {
                        emit_materialize_const(code, Gpr::X16, 0xFF);
                        emit(
                            code,
                            encode::and64_shifted(
                                GprOrXzr::Gpr(Gpr::X17),
                                GprOrXzr::Gpr(Gpr::X17),
                                GprOrXzr::Gpr(Gpr::X16),
                                Shift::NONE,
                            ),
                        );
                        emit_materialize_const(code, Gpr::X16, 0x0101_0101_0101_0101u64);
                        emit(
                            code,
                            encode::mul64(
                                GprOrXzr::Gpr(Gpr::X17),
                                GprOrXzr::Gpr(Gpr::X17),
                                GprOrXzr::Gpr(Gpr::X16),
                            ),
                        );
                    }
                    GprOrXzr::Gpr(Gpr::X17)
                };

                let dst_reg = load_val_gpr(code, func, ra, dst_val, Gpr::X16);
                if dst_reg != Gpr::X16 {
                    emit(code, encode::mov64_rr(Gpr::X16, dst_reg));
                }

                if len <= MAX_UNROLLED_MEMOP_BYTES {
                    let mut cur = 0usize;
                    while cur + 16 <= len {
                        let po = PairOffset7::try_new_64(cur as i16).unwrap();
                        emit(code, encode::stp64_offset(fill_rt, fill_rt, GprOrSp::Gpr(Gpr::X16), po));
                        cur += 16;
                    }
                    if cur + 8 <= len {
                        emit_aarch64_store(code, Gpr::X17, GprOrSp::Gpr(Gpr::X16), cur as i32, ir::Type::I64);
                        cur += 8;
                    }
                    if cur + 4 <= len {
                        emit_aarch64_store(code, Gpr::X17, GprOrSp::Gpr(Gpr::X16), cur as i32, ir::Type::I32);
                        cur += 4;
                    }
                    if cur + 2 <= len {
                        emit_aarch64_store(code, Gpr::X17, GprOrSp::Gpr(Gpr::X16), cur as i32, ir::Type::I16);
                        cur += 2;
                    }
                    if cur < len {
                        emit_aarch64_store(code, Gpr::X17, GprOrSp::Gpr(Gpr::X16), cur as i32, ir::Type::I8);
                    }
                } else {
                    // Compact 16-byte `stp` post-indexed loop + inline <16-byte tail:
                    let neg16 = PairOffset7::try_new_64(-16).unwrap();
                    let pos16 = PairOffset7::try_new_64(16).unwrap();
                    emit(
                        code,
                        encode::stp64_pre(
                            GprOrXzr::Gpr(Gpr::X0),
                            GprOrXzr::Xzr,
                            GprOrSp::Sp,
                            neg16,
                        ),
                    );
                    emit_materialize_const(code, Gpr::X0, (len / 16) as u64);
                    emit(code, encode::stp64_post(fill_rt, fill_rt, GprOrSp::Gpr(Gpr::X16), pos16));
                    emit(code, encode::sub64_imm(GprOrSp::Gpr(Gpr::X0), GprOrSp::Gpr(Gpr::X0), 1, false));
                    emit(code, encode::cbnz64_rel19(GprOrXzr::Gpr(Gpr::X0), -2));
                    let rem = len % 16;
                    let mut cur = 0i32;
                    if rem >= 8 {
                        emit_aarch64_store(code, Gpr::X17, GprOrSp::Gpr(Gpr::X16), cur, ir::Type::I64);
                        cur += 8;
                    }
                    if (rem as i32) - cur >= 4 {
                        emit_aarch64_store(code, Gpr::X17, GprOrSp::Gpr(Gpr::X16), cur, ir::Type::I32);
                        cur += 4;
                    }
                    if (rem as i32) - cur >= 2 {
                        emit_aarch64_store(code, Gpr::X17, GprOrSp::Gpr(Gpr::X16), cur, ir::Type::I16);
                        cur += 2;
                    }
                    if (rem as i32) - cur >= 1 {
                        emit_aarch64_store(code, Gpr::X17, GprOrSp::Gpr(Gpr::X16), cur, ir::Type::I8);
                    }
                    emit(
                        code,
                        encode::ldp64_post(
                            GprOrXzr::Gpr(Gpr::X0),
                            GprOrXzr::Xzr,
                            GprOrSp::Sp,
                            pos16,
                        ),
                    );
                }
            } else {
                let dst_reg = load_val_gpr(code, func, ra, dst_val, Gpr::X16);
                if dst_reg != Gpr::X16 {
                    emit(code, encode::mov64_rr(Gpr::X16, dst_reg));
                }
                let byte_reg = load_val_gpr(code, func, ra, byte_val, Gpr::X17);
                if byte_reg != Gpr::X17 {
                    emit(code, encode::mov64_rr(Gpr::X17, byte_reg));
                }
                let neg16 = PairOffset7::try_new_64(-16).unwrap();
                let pos16 = PairOffset7::try_new_64(16).unwrap();
                emit(
                    code,
                    encode::stp64_pre(
                        GprOrXzr::Gpr(Gpr::X0),
                        GprOrXzr::Xzr,
                        GprOrSp::Sp,
                        neg16,
                    ),
                );
                if node.has_inline_imm1() {
                    emit_materialize_const(code, Gpr::X0, (node.aux16 as u16) as u64);
                } else if let Some(bits) = func.const_bits(len_val) {
                    emit_materialize_const(code, Gpr::X0, bits);
                } else if let Some(r) = ra.loc(len_val).as_aarch64_gpr() {
                    if r != Gpr::X0 {
                        emit(code, encode::mov64_rr(Gpr::X0, r));
                    }
                } else if let Some(sp_off) = ra.spill_sp_offset(len_val) {
                    emit_aarch64_load(
                        code,
                        Gpr::X0,
                        frame_reg(ra),
                        frame_off(ra, sp_off, 16),
                        ir::Type::I64,
                        None,
                    );
                }
                emit(code, encode::cbz64_rel19(GprOrXzr::Gpr(Gpr::X0), 5));
                emit(code, encode::strb_uimm(GprOrXzr::Gpr(Gpr::X17), GprOrSp::Gpr(Gpr::X16), 0));
                emit(code, encode::add64_imm(GprOrSp::Gpr(Gpr::X16), GprOrSp::Gpr(Gpr::X16), 1, false));
                emit(code, encode::sub64_imm(GprOrSp::Gpr(Gpr::X0), GprOrSp::Gpr(Gpr::X0), 1, false));
                emit(code, encode::cbnz64_rel19(GprOrXzr::Gpr(Gpr::X0), -3));
                emit(
                    code,
                    encode::ldp64_post(
                        GprOrXzr::Gpr(Gpr::X0),
                        GprOrXzr::Xzr,
                        GprOrSp::Sp,
                        pos16,
                    ),
                );
            }
        }


        _ => unreachable!(),
    }
}
