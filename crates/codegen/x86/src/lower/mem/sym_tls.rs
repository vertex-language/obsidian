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
        ir::Opcode::PtrSym => {
            let dst = dst_gpr(ra, inst_val, Gpr::R10);
            let sym = ir::Sym(node.args[0]);
            let offset = node.args[1] as i32;
            if sym_is_tls.get(sym.index()).copied().unwrap_or(false) {
                if target.tls_model == ir::TlsModel::Emulated {
                    let arg0 = if target.os == ir::Os::Windows {
                        Gpr::Rcx
                    } else {
                        Gpr::Rdi
                    };
                    if sym_uses_got.get(sym.index()).copied().unwrap_or(false) {
                        emit(code, encode::mov64_rm(arg0, MemoryOperand::rip_rel(0)));
                        let disp_off = (code.len() - 4) as u32;
                        relocs.push(Reloc {
                            section: SectionId::Text,
                            offset: disp_off,
                            sym,
                            kind: RelocKind::GotPcRel32,
                            addend: -4,
                        });
                    } else {
                        emit(code, encode::lea64(arg0, MemoryOperand::rip_rel(0)));
                        let disp_off = (code.len() - 4) as u32;
                        relocs.push(Reloc {
                            section: SectionId::Text,
                            offset: disp_off,
                            sym,
                            kind: RelocKind::PcRel32,
                            addend: -4,
                        });
                    }
                    let get_sym = emutls_get_addr_sym.unwrap_or(sym);
                    emit(code, encode::call_rel32(0));
                    let call_disp = (code.len() - 4) as u32;
                    relocs.push(Reloc {
                        section: SectionId::Text,
                        offset: call_disp,
                        sym: get_sym,
                        kind: RelocKind::PcRel32,
                        addend: -4,
                    });
                    if dst != Gpr::Rax {
                        emit(code, encode::mov64_rr(dst, Gpr::Rax));
                    }
                    if offset != 0 {
                        emit(code, encode::add64_ri(dst, offset));
                    }
                } else {
                match target.os {
                    ir::Os::MacOs | ir::Os::Ios => {
                        // Darwin x86-64 TLV sequence:
                        //   mov rdi, qword ptr [rip + _sym@TLVP]  ; X86_64_RELOC_TLV
                        //   call qword ptr [rdi]                  ; FF 17 -> returns ptr in RAX
                        emit(code, encode::mov64_rm(Gpr::Rdi, MemoryOperand::rip_rel(0)));
                        let disp_off = (code.len() - 4) as u32;
                        relocs.push(Reloc {
                            section: SectionId::Text,
                            offset: disp_off,
                            sym,
                            kind: RelocKind::X86TlvPcRel32,
                            addend: -4,
                        });
                        code.extend_from_slice(&[0xFF, 0x17]); // call qword ptr [rdi]
                        if dst != Gpr::Rax {
                            emit(code, encode::mov64_rr(dst, Gpr::Rax));
                        }
                        if offset != 0 {
                            emit(code, encode::add64_ri(dst, offset));
                        }
                    }
                    ir::Os::Windows => {
                        // Windows x86-64 implicit TLS:
                        //   mov r10d, dword ptr [rip + _tls_index] ; IMAGE_REL_AMD64_REL32
                        //   mov r11, qword ptr gs:[0x58]           ; TEB->ThreadLocalStoragePointer
                        //   mov dst, qword ptr [r11 + r10*8]       ; thread's .tls$ base
                        //   add dst, imm32(sym@SECREL + offset)    ; IMAGE_REL_AMD64_SECREL
                        let idx_sym = tls_index_sym.unwrap_or(sym);
                        emit(code, encode::mov32_rm(Gpr::R10, MemoryOperand::rip_rel(0)));
                        let idx_disp_off = (code.len() - 4) as u32;
                        relocs.push(Reloc {
                            section: SectionId::Text,
                            offset: idx_disp_off,
                            sym: idx_sym,
                            kind: RelocKind::PcRel32,
                            addend: -4,
                        });
                        // `65 4C 8B 1C 25 58 00 00 00`: mov r11, qword ptr gs:[0x58]
                        code.extend_from_slice(&[
                            0x65, 0x4C, 0x8B, 0x1C, 0x25, 0x58, 0x00, 0x00, 0x00,
                        ]);
                        emit(
                            code,
                            encode::mov64_rm(
                                dst,
                                MemoryOperand::BaseIndex {
                                    base: Some(Gpr::R11),
                                    index: Some((Gpr::R10, Scale::S8)),
                                    disp: obsidian_isa_x86::addr::Disp::ZERO,
                                },
                            ),
                        );
                        // `REX.W(B) 81 /0 imm32`: add dst, sym@SECREL + offset
                        let rex = 0x48u8 | if (dst as u8) >= 8 { 0x01 } else { 0 };
                        let modrm = 0xC0u8 | ((dst as u8) & 7);
                        code.push(rex);
                        code.push(0x81);
                        code.push(modrm);
                        let secrel_off = code.len() as u32;
                        code.extend_from_slice(&offset.to_le_bytes());
                        relocs.push(Reloc {
                            section: SectionId::Text,
                            offset: secrel_off,
                            sym,
                            kind: RelocKind::CoffSecrel32,
                            addend: 0,
                        });
                    }
                    _ => {
                        // Linux ELF x86-64 Initial-Exec TLS:
                        //   mov dst, qword ptr fs:[0]
                        //   add dst, qword ptr [rip + sym@GOTTPOFF]
                        let rex_r = 0x48u8 | if (dst as u8) >= 8 { 0x04 } else { 0 };
                        let modrm_sib = (((dst as u8) & 7) << 3) | 0b100;
                        code.extend_from_slice(&[
                            0x64, rex_r, 0x8B, modrm_sib, 0x25, 0x00, 0x00, 0x00, 0x00,
                        ]);
                        // `REX.W(R) 03 ModRM(00, dst, 101) disp32`: add dst, [rip + sym@GOTTPOFF]
                        let modrm_rip = (((dst as u8) & 7) << 3) | 0b101;
                        code.extend_from_slice(&[rex_r, 0x03, modrm_rip]);
                        let disp_off = code.len() as u32;
                        code.extend_from_slice(&0i32.to_le_bytes());
                        relocs.push(Reloc {
                            section: SectionId::Text,
                            offset: disp_off,
                            sym,
                            kind: RelocKind::X86GotTpoff32,
                            addend: -4,
                        });
                        if offset != 0 {
                            emit(code, encode::add64_ri(dst, offset));
                        }
                    }
                }
                }
            } else if sym_uses_got.get(sym.index()).copied().unwrap_or(false) {
                // Load external data symbol address through the GOT: `mov dst, [rip + disp32]`
                emit(code, encode::mov64_rm(dst, MemoryOperand::rip_rel(0)));
                let disp_off = (code.len() - 4) as u32;
                relocs.push(Reloc {
                    section: SectionId::Text,
                    offset: disp_off,
                    sym,
                    kind: RelocKind::GotPcRel32,
                    addend: -4,
                });
                if offset != 0 {
                    emit(code, encode::add64_ri(dst, offset));
                }
            } else {
                // `lea dst, [rip + disp32]` -> 7 bytes (`48 8D 05 xx xx xx xx`), disp32 at `len - 4`:
                emit(code, encode::lea64(dst, MemoryOperand::rip_rel(offset)));
                let disp_off = (code.len() - 4) as u32;
                relocs.push(Reloc {
                    section: SectionId::Text,
                    offset: disp_off,
                    sym,
                    kind: RelocKind::PcRel32,
                    addend: (offset as i64) - 4,
                });
            }
            commit_dst_gpr(code, ra, inst_val, dst);
        }


        _ => unreachable!(),
    }
}
