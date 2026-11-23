//! Symbol addressing, GOT loads, native TLS, and Emulated TLS (`Opcode::PtrSym`).

use crate::lower::*;

pub(super) fn lower_ptr_sym(ctx: LowerCtx<'_>, inst_val: ir::Value, node: ir::InstNode) {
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
        ir::Opcode::PtrSym => {
            let dst_reg = dst_gpr(ra, inst_val, Gpr::X16);
            let dst = GprOrXzr::Gpr(dst_reg);
            let sym = ir::Sym(node.args[0]);
            let offset = node.args[1] as i64;

            if sym_is_tls.get(sym.index()).copied().unwrap_or(false) {
                if target.tls_model == ir::TlsModel::Emulated {
                    let adrp_off = code.len() as u32;
                    emit(code, encode::adrp(GprOrXzr::Gpr(Gpr::X0), 0));
                    if sym_uses_got.get(sym.index()).copied().unwrap_or(false) {
                        relocs.push(Reloc {
                            section: SectionId::Text,
                            offset: adrp_off,
                            sym,
                            kind: RelocKind::AArch64GotPage21,
                            addend: 0,
                        });
                        let ldr_off = code.len() as u32;
                        emit(
                            code,
                            encode::ldr64_uimm(GprOrXzr::Gpr(Gpr::X0), GprOrSp::Gpr(Gpr::X0), 0),
                        );
                        relocs.push(Reloc {
                            section: SectionId::Text,
                            offset: ldr_off,
                            sym,
                            kind: RelocKind::AArch64GotPageOff12Ldr64,
                            addend: 0,
                        });
                    } else {
                        relocs.push(Reloc {
                            section: SectionId::Text,
                            offset: adrp_off,
                            sym,
                            kind: RelocKind::AArch64AdrpPage21,
                            addend: 0,
                        });
                        let add_off = code.len() as u32;
                        emit(
                            code,
                            encode::add64_imm(
                                GprOrSp::Gpr(Gpr::X0),
                                GprOrSp::Gpr(Gpr::X0),
                                0,
                                false,
                            ),
                        );
                        relocs.push(Reloc {
                            section: SectionId::Text,
                            offset: add_off,
                            sym,
                            kind: RelocKind::AArch64PageOff12Add,
                            addend: 0,
                        });
                    }
                    let get_sym = emutls_get_addr_sym.unwrap_or(sym);
                    let bl_off = code.len() as u32;
                    emit(code, encode::bl_rel26(0));
                    relocs.push(Reloc {
                        section: SectionId::Text,
                        offset: bl_off,
                        sym: get_sym,
                        kind: RelocKind::AArch64Call26,
                        addend: 0,
                    });
                    if dst_reg != Gpr::X0 {
                        emit(code, encode::mov64_rr(dst_reg, Gpr::X0));
                    }
                    if offset != 0 {
                        emit_base_plus_offset(
                            code,
                            dst_reg,
                            GprOrSp::Gpr(dst_reg),
                            offset as i32,
                        );
                    }
                } else {
                match target.os {
                    ir::Os::MacOs | ir::Os::Ios => {
                        // Darwin TLV sequence:
                        //   adrp x0, _sym@TLVPPAGE
                        //   ldr  x0, [x0, _sym@TLVPPAGEOFF]
                        //   ldr  x16, [x0]
                        //   blr  x16
                        let adrp_off = code.len() as u32;
                        emit(code, encode::adrp(GprOrXzr::Gpr(Gpr::X0), 0));
                        relocs.push(Reloc {
                            section: SectionId::Text,
                            offset: adrp_off,
                            sym,
                            kind: RelocKind::AArch64TlvpPage21,
                            addend: 0,
                        });
                        let ldr_off = code.len() as u32;
                        emit(
                            code,
                            encode::ldr64_uimm(GprOrXzr::Gpr(Gpr::X0), GprOrSp::Gpr(Gpr::X0), 0),
                        );
                        relocs.push(Reloc {
                            section: SectionId::Text,
                            offset: ldr_off,
                            sym,
                            kind: RelocKind::AArch64TlvpPageOff12Ldr64,
                            addend: 0,
                        });
                        emit(
                            code,
                            encode::ldr64_uimm(GprOrXzr::Gpr(Gpr::X16), GprOrSp::Gpr(Gpr::X0), 0),
                        );
                        emit(code, encode::blr(Gpr::X16));
                        if dst_reg != Gpr::X0 {
                            emit(code, encode::mov64_rr(dst_reg, Gpr::X0));
                        }
                        if offset != 0 {
                            emit_base_plus_offset(
                                code,
                                dst_reg,
                                GprOrSp::Gpr(dst_reg),
                                offset as i32,
                            );
                        }
                    }
                    ir::Os::Windows => {
                        // Windows ARM64 implicit TLS (`X18` = TEB):
                        //   ldr  x16, [x18, #0x58]            ; ThreadLocalStoragePointer
                        //   adrp x17, _tls_index
                        //   ldr  w17, [x17, #_tls_index@lo12]
                        //   ldr  x16, [x16, x17, lsl #3]
                        //   add  x16, x16, #sym@SECREL_HI12, lsl #12
                        //   add  dst, x16, #sym@SECREL_LO12
                        emit(
                            code,
                            encode::ldr64_uimm(GprOrXzr::Gpr(Gpr::X16), GprOrSp::Gpr(Gpr::X18), 0x58 / 8),
                        );
                        let idx_sym = tls_index_sym.unwrap_or(sym);
                        let adrp_off = code.len() as u32;
                        emit(code, encode::adrp(GprOrXzr::Gpr(Gpr::X17), 0));
                        relocs.push(Reloc {
                            section: SectionId::Text,
                            offset: adrp_off,
                            sym: idx_sym,
                            kind: RelocKind::AArch64AdrpPage21,
                            addend: 0,
                        });
                        let ldr_off = code.len() as u32;
                        emit(
                            code,
                            encode::ldr32_uimm(GprOrXzr::Gpr(Gpr::X17), GprOrSp::Gpr(Gpr::X17), 0),
                        );
                        relocs.push(Reloc {
                            section: SectionId::Text,
                            offset: ldr_off,
                            sym: idx_sym,
                            kind: RelocKind::AArch64PageOff12Ldr64,
                            addend: 0,
                        });
                        // `ldr x16, [x16, x17, lsl #3]`:
                        let ldr_idx_word = 0xF860_7800u32
                            | ((Gpr::X17 as u32) << 16)
                            | ((Gpr::X16 as u32) << 5)
                            | (Gpr::X16 as u32);
                        code.extend_from_slice(&ldr_idx_word.to_le_bytes());

                        let hi_off = code.len() as u32;
                        emit(
                            code,
                            encode::add64_imm(
                                GprOrSp::Gpr(Gpr::X16),
                                GprOrSp::Gpr(Gpr::X16),
                                0,
                                true,
                            ),
                        );
                        relocs.push(Reloc {
                            section: SectionId::Text,
                            offset: hi_off,
                            sym,
                            kind: RelocKind::AArch64CoffSecrelHi12,
                            addend: 0,
                        });
                        let lo_off = code.len() as u32;
                        emit(
                            code,
                            encode::add64_imm(
                                GprOrSp::Gpr(dst_reg),
                                GprOrSp::Gpr(Gpr::X16),
                                0,
                                false,
                            ),
                        );
                        relocs.push(Reloc {
                            section: SectionId::Text,
                            offset: lo_off,
                            sym,
                            kind: RelocKind::AArch64CoffSecrelLo12,
                            addend: 0,
                        });
                        if offset != 0 {
                            emit_base_plus_offset(
                                code,
                                dst_reg,
                                GprOrSp::Gpr(dst_reg),
                                offset as i32,
                            );
                        }
                    }
                    _ => {
                        // ELF AArch64 Initial-Exec TLS:
                        //   mrs  x16, TPIDR_EL0
                        //   adrp x17, :gottprel:sym
                        //   ldr  x17, [x17, :gottprel_lo12:sym]
                        //   add  dst, x16, x17
                        let mrs_tpidr_x16: u32 = 0xD53B_D040 | (Gpr::X16 as u32);
                        code.extend_from_slice(&mrs_tpidr_x16.to_le_bytes());
                        let adrp_off = code.len() as u32;
                        emit(code, encode::adrp(GprOrXzr::Gpr(Gpr::X17), 0));
                        relocs.push(Reloc {
                            section: SectionId::Text,
                            offset: adrp_off,
                            sym,
                            kind: RelocKind::AArch64TlsIeGotTprelPage21,
                            addend: 0,
                        });
                        let ldr_off = code.len() as u32;
                        emit(
                            code,
                            encode::ldr64_uimm(GprOrXzr::Gpr(Gpr::X17), GprOrSp::Gpr(Gpr::X17), 0),
                        );
                        relocs.push(Reloc {
                            section: SectionId::Text,
                            offset: ldr_off,
                            sym,
                            kind: RelocKind::AArch64TlsIeGotTprelLo12,
                            addend: 0,
                        });
                        emit(
                            code,
                            encode::add64_shifted(
                                dst,
                                GprOrXzr::Gpr(Gpr::X16),
                                GprOrXzr::Gpr(Gpr::X17),
                                Shift::lsl(0),
                            ),
                        );
                        if offset != 0 {
                            emit_base_plus_offset(
                                code,
                                dst_reg,
                                GprOrSp::Gpr(dst_reg),
                                offset as i32,
                            );
                        }
                    }
                }
                }
            } else if sym_uses_got.get(sym.index()).copied().unwrap_or(false) {
                // Load external data symbol's address from GOT via `adrp + ldr`:
                let adrp_off = code.len() as u32;
                emit(code, encode::adrp(dst, 0));
                relocs.push(Reloc {
                    section: SectionId::Text,
                    offset: adrp_off,
                    sym,
                    kind: RelocKind::AArch64GotPage21,
                    addend: 0,
                });

                let ldr_off = code.len() as u32;
                emit(code, encode::ldr64_uimm(dst, GprOrSp::Gpr(dst_reg), 0));
                relocs.push(Reloc {
                    section: SectionId::Text,
                    offset: ldr_off,
                    sym,
                    kind: RelocKind::AArch64GotPageOff12Ldr64,
                    addend: 0,
                });
                if offset != 0 {
                    emit_base_plus_offset(code, dst_reg, GprOrSp::Gpr(dst_reg), offset as i32);
                }
            } else {
                let adrp_off = code.len() as u32;
                emit(code, encode::adrp(dst, 0));
                relocs.push(Reloc {
                    section: SectionId::Text,
                    offset: adrp_off,
                    sym,
                    kind: RelocKind::AArch64AdrpPage21,
                    addend: offset,
                });

                let add_off = code.len() as u32;
                let dst_sp = GprOrSp::Gpr(dst_reg);
                emit(code, encode::add64_imm(dst_sp, dst_sp, 0, false));
                relocs.push(Reloc {
                    section: SectionId::Text,
                    offset: add_off,
                    sym,
                    kind: RelocKind::AArch64PageOff12Add,
                    addend: offset,
                });
            }
            commit_dst_gpr(code, ra, inst_val, dst_reg);
        }


        _ => unreachable!(),
    }
}
