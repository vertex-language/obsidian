//! x86-64 lowering for `Opcode::InlineAsm` and `Module::global_asm`.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use obsidian_obj::Artifact;

use super::*;
use obsidian_isa_x86::asm as isa_asm;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum AssignedReg {
    Gpr(Gpr, ir::Type),
    Xmm(SimdReg, ir::Type),
    None,
}

fn parse_explicit_x86(name: &str, ty: ir::Type) -> Option<AssignedReg> {
    let s = name.trim().trim_start_matches('%').to_ascii_lowercase();
    let gpr = match s.as_str() {
        "rax" | "eax" | "ax" | "al" => Some(Gpr::Rax),
        "rcx" | "ecx" | "cx" | "cl" => Some(Gpr::Rcx),
        "rdx" | "edx" | "dx" | "dl" => Some(Gpr::Rdx),
        "rbx" | "ebx" | "bx" | "bl" => Some(Gpr::Rbx),
        "rsp" | "esp" | "sp" | "spl" => Some(Gpr::Rsp),
        "rbp" | "ebp" | "bp" | "bpl" => Some(Gpr::Rbp),
        "rsi" | "esi" | "si" | "sil" => Some(Gpr::Rsi),
        "rdi" | "edi" | "di" | "dil" => Some(Gpr::Rdi),
        "r8" | "r8d" | "r8w" | "r8b" => Some(Gpr::R8),
        "r9" | "r9d" | "r9w" | "r9b" => Some(Gpr::R9),
        "r10" | "r10d" | "r10w" | "r10b" => Some(Gpr::R10),
        "r11" | "r11d" | "r11w" | "r11b" => Some(Gpr::R11),
        "r12" | "r12d" | "r12w" | "r12b" => Some(Gpr::R12),
        "r13" | "r13d" | "r13w" | "r13b" => Some(Gpr::R13),
        "r14" | "r14d" | "r14w" | "r14b" => Some(Gpr::R14),
        "r15" | "r15d" | "r15w" | "r15b" => Some(Gpr::R15),
        _ => None,
    };
    if let Some(g) = gpr {
        return Some(AssignedReg::Gpr(g, ty));
    }
    if let Some(rest) = s.strip_prefix("xmm") {
        let n: u8 = rest.parse().ok()?;
        return obsidian_abi::ArgLoc::float_vec(n)
            .as_x86_simd()
            .map(|x| AssignedReg::Xmm(x, ty));
    }
    None
}

fn gpr_name(g: Gpr, is32: bool) -> &'static str {
    const R64: [&str; 16] = [
        "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12",
        "r13", "r14", "r15",
    ];
    const R32: [&str; 16] = [
        "eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi", "r8d", "r9d", "r10d", "r11d",
        "r12d", "r13d", "r14d", "r15d",
    ];
    if is32 {
        R32[g.hw_id() as usize]
    } else {
        R64[g.hw_id() as usize]
    }
}

fn fmt_reg_for_template(reg: AssignedReg, modifier: Option<&str>, att: bool) -> String {
    let pref = if att { "%" } else { "" };
    match reg {
        AssignedReg::Gpr(g, ty) => {
            let is32 = match modifier {
                Some("e") => true,
                Some("r") => false,
                _ => matches!(ty, ir::Type::I1 | ir::Type::I8 | ir::Type::I16 | ir::Type::I32),
            };
            format!("{pref}{}", gpr_name(g, is32))
        }
        AssignedReg::Xmm(x, _) => format!("{pref}xmm{}", x as u8),
        AssignedReg::None => String::new(),
    }
}

fn substitute_template(
    template: &str,
    operands: &[ir::AsmOperand],
    assigned: &[AssignedReg],
    att: bool,
    raw: bool,
) -> String {
    if raw {
        return String::from(template);
    }
    let bytes = template.as_bytes();
    let mut out = String::with_capacity(template.len() + 16);
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'{' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'{' {
                out.push('{');
                i += 2;
                continue;
            }
            if let Some(end_rel) = template[i + 1..].find('}') {
                let inner = &template[i + 1..i + 1 + end_rel];
                let (idx_s, mod_opt) = match inner.split_once(':') {
                    Some((a, b)) => (a.trim(), Some(b.trim())),
                    None => (inner.trim(), None),
                };
                if let Ok(op_idx) = idx_s.parse::<usize>() {
                    if let Some(op) = operands.get(op_idx) {
                        match *op {
                            ir::AsmOperand::Const(imm) => out.push_str(&imm.to_string()),
                            ir::AsmOperand::Sym(sym) => out.push_str(&format!("__obs_sym_{}", sym.0)),
                            ir::AsmOperand::Label(bb) => out.push_str(&format!("__obs_bb_{}", bb.0)),
                            _ => out.push_str(&fmt_reg_for_template(assigned[op_idx], mod_opt, att)),
                        }
                        i += end_rel + 2;
                        continue;
                    }
                }
            }
        } else if bytes[i] == b'}' && i + 1 < bytes.len() && bytes[i + 1] == b'}' {
            out.push('}');
            i += 2;
            continue;
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

pub(super) fn lower_inline_asm(ctx: LowerCtx<'_>, inst_val: ir::Value, node: ir::InstNode) {
    let LowerCtx {
        func,
        ra,
        code,
        relocs,
        patches,
        ..
    } = ctx;

    let asm = &func.inline_asms[node.args[0] as usize];
    let att_syntax = (asm.options & ir::AsmOptions::ATT_SYNTAX) != 0;
    let extra_results = func.extra_result_values(inst_val);
    let mut out_vals: Vec<ir::Value> = Vec::new();
    if node.ty != ir::Type::Void {
        out_vals.push(inst_val);
        out_vals.extend_from_slice(&extra_results);
    }

    const GPR_POOL: [Gpr; 9] = [
        Gpr::Rax, Gpr::Rcx, Gpr::Rdx, Gpr::Rsi, Gpr::Rdi, Gpr::R8, Gpr::R9, Gpr::R10, Gpr::R11,
    ];
    const XMM_POOL: [SimdReg; 8] = [
        SimdReg::V0, SimdReg::V1, SimdReg::V2, SimdReg::V3, SimdReg::V4, SimdReg::V5, SimdReg::V6,
        SimdReg::V7,
    ];

    let mut assigned = vec![AssignedReg::None; asm.operands.len()];
    let mut in_gpr_mask = 0u32;
    let mut in_xmm_mask = 0u32;
    let mut out_gpr_mask = 0u32;
    let mut out_xmm_mask = 0u32;
    let mut out_cursor = 0usize;
    let mut op_out_val: Vec<Option<ir::Value>> = vec![None; asm.operands.len()];

    for (oi, op) in asm.operands.iter().enumerate() {
        match op {
            ir::AsmOperand::In { reg, val } => {
                if let ir::AsmRegSpec::Explicit(name) = reg {
                    if let Some(ar) = parse_explicit_x86(name, func.value_type(*val)) {
                        assigned[oi] = ar;
                        match ar {
                            AssignedReg::Gpr(g, _) => in_gpr_mask |= 1u32 << g.hw_id(),
                            AssignedReg::Xmm(x, _) => in_xmm_mask |= 1u32 << (x as u8),
                            AssignedReg::None => {}
                        }
                    }
                }
            }
            ir::AsmOperand::Out { reg, ty, .. } => {
                op_out_val[oi] = out_vals.get(out_cursor).copied();
                out_cursor += 1;
                if let ir::AsmRegSpec::Explicit(name) = reg {
                    if let Some(ar) = parse_explicit_x86(name, *ty) {
                        assigned[oi] = ar;
                        match ar {
                            AssignedReg::Gpr(g, _) => out_gpr_mask |= 1u32 << g.hw_id(),
                            AssignedReg::Xmm(x, _) => out_xmm_mask |= 1u32 << (x as u8),
                            AssignedReg::None => {}
                        }
                    }
                }
            }
            ir::AsmOperand::InOut { reg, ty, .. } => {
                op_out_val[oi] = out_vals.get(out_cursor).copied();
                out_cursor += 1;
                if let ir::AsmRegSpec::Explicit(name) = reg {
                    if let Some(ar) = parse_explicit_x86(name, *ty) {
                        assigned[oi] = ar;
                        match ar {
                            AssignedReg::Gpr(g, _) => {
                                in_gpr_mask |= 1u32 << g.hw_id();
                                out_gpr_mask |= 1u32 << g.hw_id();
                            }
                            AssignedReg::Xmm(x, _) => {
                                in_xmm_mask |= 1u32 << (x as u8);
                                out_xmm_mask |= 1u32 << (x as u8);
                            }
                            AssignedReg::None => {}
                        }
                    }
                }
            }
            _ => {}
        }
    }

    for (oi, op) in asm.operands.iter().enumerate() {
        if assigned[oi] != AssignedReg::None {
            continue;
        }
        match op {
            ir::AsmOperand::In { reg, val } => {
                let ty = func.value_type(*val);
                if matches!(reg, ir::AsmRegSpec::VecReg) {
                    let chosen = ra
                        .loc(*val)
                        .as_x86_simd()
                        .filter(|x| ((in_xmm_mask | out_xmm_mask) & (1u32 << (*x as u8))) == 0)
                        .or_else(|| {
                            XMM_POOL
                                .iter()
                                .copied()
                                .find(|x| ((in_xmm_mask | out_xmm_mask) & (1u32 << (*x as u8))) == 0)
                        })
                        .unwrap_or(SimdReg::V0);
                    in_xmm_mask |= 1u32 << (chosen as u8);
                    assigned[oi] = AssignedReg::Xmm(chosen, ty);
                } else {
                    let chosen = ra
                        .loc(*val)
                        .as_x86_gpr()
                        .filter(|g| ((in_gpr_mask | out_gpr_mask) & (1u32 << g.hw_id())) == 0)
                        .or_else(|| {
                            GPR_POOL
                                .iter()
                                .copied()
                                .find(|g| ((in_gpr_mask | out_gpr_mask) & (1u32 << g.hw_id())) == 0)
                        })
                        .unwrap_or(Gpr::Rax);
                    in_gpr_mask |= 1u32 << chosen.hw_id();
                    assigned[oi] = AssignedReg::Gpr(chosen, ty);
                }
            }
            ir::AsmOperand::InOut { reg, in_val, ty, .. } => {
                if matches!(reg, ir::AsmRegSpec::VecReg) {
                    let chosen = ra
                        .loc(*in_val)
                        .as_x86_simd()
                        .filter(|x| ((in_xmm_mask | out_xmm_mask) & (1u32 << (*x as u8))) == 0)
                        .or_else(|| {
                            XMM_POOL
                                .iter()
                                .copied()
                                .find(|x| ((in_xmm_mask | out_xmm_mask) & (1u32 << (*x as u8))) == 0)
                        })
                        .unwrap_or(SimdReg::V0);
                    in_xmm_mask |= 1u32 << (chosen as u8);
                    out_xmm_mask |= 1u32 << (chosen as u8);
                    assigned[oi] = AssignedReg::Xmm(chosen, *ty);
                } else {
                    let chosen = op_out_val[oi]
                        .and_then(|ov| ra.loc(ov).as_x86_gpr())
                        .filter(|g| ((in_gpr_mask | out_gpr_mask) & (1u32 << g.hw_id())) == 0)
                        .or_else(|| {
                            ra.loc(*in_val)
                                .as_x86_gpr()
                                .filter(|g| ((in_gpr_mask | out_gpr_mask) & (1u32 << g.hw_id())) == 0)
                        })
                        .or_else(|| {
                            GPR_POOL
                                .iter()
                                .copied()
                                .find(|g| ((in_gpr_mask | out_gpr_mask) & (1u32 << g.hw_id())) == 0)
                        })
                        .unwrap_or(Gpr::Rax);
                    in_gpr_mask |= 1u32 << chosen.hw_id();
                    out_gpr_mask |= 1u32 << chosen.hw_id();
                    assigned[oi] = AssignedReg::Gpr(chosen, *ty);
                }
            }
            _ => {}
        }
    }

    for (oi, op) in asm.operands.iter().enumerate() {
        if assigned[oi] != AssignedReg::None {
            continue;
        }
        if let ir::AsmOperand::Out { reg, ty, late } = op {
            let avoid_gpr = if *late { out_gpr_mask } else { in_gpr_mask | out_gpr_mask };
            let avoid_xmm = if *late { out_xmm_mask } else { in_xmm_mask | out_xmm_mask };
            if matches!(reg, ir::AsmRegSpec::VecReg) {
                let chosen = op_out_val[oi]
                    .and_then(|ov| ra.loc(ov).as_x86_simd())
                    .filter(|x| (avoid_xmm & (1u32 << (*x as u8))) == 0)
                    .or_else(|| {
                        XMM_POOL
                            .iter()
                            .copied()
                            .find(|x| (avoid_xmm & (1u32 << (*x as u8))) == 0)
                    })
                    .unwrap_or(SimdReg::V0);
                out_xmm_mask |= 1u32 << (chosen as u8);
                assigned[oi] = AssignedReg::Xmm(chosen, *ty);
            } else {
                let chosen = op_out_val[oi]
                    .and_then(|ov| ra.loc(ov).as_x86_gpr())
                    .filter(|g| (avoid_gpr & (1u32 << g.hw_id())) == 0)
                    .or_else(|| {
                        GPR_POOL
                            .iter()
                            .copied()
                            .find(|g| (avoid_gpr & (1u32 << g.hw_id())) == 0)
                    })
                    .unwrap_or(Gpr::Rax);
                out_gpr_mask |= 1u32 << chosen.hw_id();
                assigned[oi] = AssignedReg::Gpr(chosen, *ty);
            }
        }
    }

    let mut out_dst_gpr_mask = 0u32;
    for &ov in &out_vals {
        if let Some(g) = ra.loc(ov).as_x86_gpr() {
            out_dst_gpr_mask |= 1u32 << g.hw_id();
        }
    }
    let mut save_gprs: Vec<Gpr> = Vec::new();
    let allow_stack = !func.attrs.no_prologue && (asm.options & ir::AsmOptions::NOSTACK) == 0;
    if allow_stack {
        let touched = in_gpr_mask | out_gpr_mask;
        for g in Gpr::ALL {
            if g == Gpr::Rsp {
                continue;
            }
            let bit = 1u32 << g.hw_id();
            if (touched & bit) != 0 && (out_dst_gpr_mask & bit) == 0 {
                save_gprs.push(g);
            }
        }
    }

    let mut sp_shift: i32 = 0;
    let mut save_slots: Vec<(Gpr, i32)> = Vec::new();
    for &g in &save_gprs {
        emit(code, encode::push64_r(g));
        sp_shift += 8;
        save_slots.push((g, -sp_shift));
    }
    for (_, off) in &mut save_slots {
        *off += sp_shift;
    }

    for (oi, op) in asm.operands.iter().enumerate() {
        let val_opt = match *op {
            ir::AsmOperand::In { val, .. } => Some(val),
            ir::AsmOperand::InOut { in_val, .. } => Some(in_val),
            _ => None,
        };
        let Some(val) = val_opt else {
            continue;
        };
        match assigned[oi] {
            AssignedReg::Gpr(dst, _) => {
                if let Some(bits) = func.const_bits(val) {
                    emit_materialize_const(code, dst, bits as i64);
                } else if let Some(src_g) = ra.loc(val).as_x86_gpr() {
                    if let Some(&(_, slot_off)) = save_slots.iter().find(|&&(g, _)| g == src_g) {
                        emit(code, encode::mov64_rm(dst, MemoryOperand::base_disp(Gpr::Rsp, slot_off)));
                    } else if src_g != dst {
                        emit(code, encode::mov64_rr(dst, src_g));
                    }
                } else if let Some(sp_off) = ra.spill_sp_offset(val) {
                    emit(code, encode::mov64_rm(dst, MemoryOperand::base_disp(Gpr::Rsp, sp_off + sp_shift)));
                } else if let Some(slot_off) = ra.stack_slot_sp_offset(val) {
                    emit(code, encode::lea64(dst, MemoryOperand::base_disp(Gpr::Rsp, slot_off + sp_shift)));
                }
            }
            AssignedReg::Xmm(dst_x, _) => {
                let x = load_val_xmm(code, func, ra, val, dst_x, Gpr::R10);
                if x != dst_x {
                    emit(code, encode::movaps_rr(dst_x, x));
                }
            }
            AssignedReg::None => {}
        }
    }

    let expanded = substitute_template(
        &asm.template,
        &asm.operands,
        &assigned,
        att_syntax,
        (asm.options & ir::AsmOptions::RAW) != 0,
    );
    let asm_out = isa_asm::assemble_with_syntax(&expanded, att_syntax)
        .unwrap_or_else(|e| panic!("inline asm error on line {}: {}", e.line, e.message));
    let base_off = code.len();
    code.extend_from_slice(&asm_out.bytes);
    for r in asm_out.relocs {
        if let Some(bb_s) = r.symbol.strip_prefix("__obs_bb_") {
            if let Ok(bb_id) = bb_s.parse::<u32>() {
                patches.push(BranchPatch {
                    disp32_offset: base_off + r.offset as usize,
                    next_ip_offset: base_off + (r.offset as usize) + 4,
                    target_block: ir::Block(bb_id),
                });
                continue;
            }
        }
        if let Some(sym_s) = r.symbol.strip_prefix("__obs_sym_") {
            if let Ok(sym_id) = sym_s.parse::<u32>() {
                relocs.push(Reloc {
                    section: SectionId::Text,
                    offset: (base_off as u32) + r.offset,
                    sym: ir::Sym(sym_id),
                    kind: RelocKind::PcRel32,
                    addend: r.addend,
                });
            }
        }
    }

    let mut gpr_moves: Vec<(Gpr, Gpr)> = Vec::new();
    for (oi, ov_opt) in op_out_val.iter().enumerate() {
        let Some(ov) = *ov_opt else {
            continue;
        };
        match assigned[oi] {
            AssignedReg::Gpr(src_g, _) => {
                if let Some(dst_g) = ra.loc(ov).as_x86_gpr() {
                    if dst_g != src_g {
                        gpr_moves.push((dst_g, src_g));
                    }
                } else if let Some(sp_off) = ra.spill_sp_offset(ov) {
                    emit(code, encode::mov64_mr(MemoryOperand::base_disp(Gpr::Rsp, sp_off + sp_shift), src_g));
                }
            }
            AssignedReg::Xmm(src_x, ty) => {
                if let Some(dst_x) = ra.loc(ov).as_x86_simd() {
                    if dst_x != src_x {
                        emit(code, encode::movaps_rr(dst_x, src_x));
                    }
                } else if let Some(sp_off) = ra.spill_sp_offset(ov) {
                    let mem = MemoryOperand::base_disp(Gpr::Rsp, sp_off + sp_shift);
                    if ty == ir::Type::F32 {
                        emit(code, encode::movss_mr(mem, src_x));
                    } else {
                        emit(code, encode::movsd_mr(mem, src_x));
                    }
                }
            }
            AssignedReg::None => {}
        }
    }
    while let Some(pos) = (0..gpr_moves.len()).find(|&i| {
        let dst = gpr_moves[i].0;
        !(0..gpr_moves.len()).any(|j| j != i && gpr_moves[j].1 == dst)
    }) {
        let (dst, src) = gpr_moves.swap_remove(pos);
        emit(code, encode::mov64_rr(dst, src));
    }
    if !gpr_moves.is_empty() {
        for &(_, src) in &gpr_moves {
            emit(code, encode::push64_r(src));
        }
        for &(dst, _) in gpr_moves.iter().rev() {
            emit(code, encode::pop64_r(dst));
        }
    }

    for &g in save_gprs.iter().rev() {
        emit(code, encode::pop64_r(g));
    }
}

/// Assembles all `Module::global_asm` blocks directly into `art.text` and registers symbols/relocations.
pub(super) fn emit_global_asm(art: &mut Artifact, module: &ir::Module) {
    for asm_src in &module.global_asm {
        let out = isa_asm::assemble(asm_src)
            .unwrap_or_else(|e| panic!("global_asm error on line {}: {}", e.line, e.message));
        while (art.text.len() % 16) != 0 {
            art.text.push(0x90);
        }
        let base_off = art.text.len() as u32;
        art.text.extend_from_slice(&out.bytes);
        for def in &out.symbols {
            let linkage = if def.is_global {
                ir::Linkage::Export
            } else {
                ir::Linkage::Local
            };
            if let Some(existing) = art.symbols.iter_mut().find(|s| s.name == def.name && s.section.is_none()) {
                existing.section = Some(SectionId::Text);
                existing.offset = base_off + def.offset;
                existing.size = out.bytes.len().saturating_sub(def.offset as usize) as u32;
                existing.linkage = linkage;
                existing.kind = obsidian_obj::SymbolKind::Function;
            } else {
                art.symbols.push(obsidian_obj::SymbolRecord {
                    name: def.name.clone(),
                    section: Some(SectionId::Text),
                    custom_section: None,
                    offset: base_off + def.offset,
                    size: out.bytes.len().saturating_sub(def.offset as usize) as u32,
                    align: 16,
                    linkage,
                    visibility: ir::Visibility::Default,
                    kind: obsidian_obj::SymbolKind::Function,
                    used: false,
                });
            }
        }
        for r in out.relocs {
            let sym = if let Some(pos) = art.symbols.iter().position(|s| s.name == r.symbol) {
                ir::Sym(pos as u32)
            } else {
                art.declare_import(&r.symbol)
            };
            art.add_reloc(Reloc {
                section: SectionId::Text,
                offset: base_off + r.offset,
                sym,
                kind: RelocKind::PcRel32,
                addend: r.addend,
            });
        }
    }
}
