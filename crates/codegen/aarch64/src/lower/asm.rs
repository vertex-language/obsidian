//! AArch64 lowering for `Opcode::InlineAsm` and `Module::global_asm`.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use obsidian_obj::Artifact;

use super::*;
use obsidian_isa_aarch64::asm::{self as isa_asm, AsmRelocKind};

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum AssignedReg {
    Gpr(Gpr, ir::Type),
    Vec(VecReg, ir::Type),
    None,
}

fn vec_from_hw(n: u8) -> Option<VecReg> {
    obsidian_abi::ArgLoc::float_vec(n).as_aarch64_vec()
}

fn parse_explicit_aarch64(name: &str, ty: ir::Type) -> Option<AssignedReg> {
    let s = name.trim().to_ascii_lowercase();
    if s == "fp" {
        return Some(AssignedReg::Gpr(Gpr::FP, ty));
    }
    if s == "lr" {
        return Some(AssignedReg::Gpr(Gpr::LR, ty));
    }
    if let Some(rest) = s.strip_prefix('x').or_else(|| s.strip_prefix('w')) {
        let n: u8 = rest.parse().ok()?;
        return Gpr::from_hw_id(n).map(|g| AssignedReg::Gpr(g, ty));
    }
    if let Some(rest) = s
        .strip_prefix('v')
        .or_else(|| s.strip_prefix('d'))
        .or_else(|| s.strip_prefix('s'))
        .or_else(|| s.strip_prefix('q'))
    {
        let n: u8 = rest.parse().ok()?;
        return vec_from_hw(n).map(|v| AssignedReg::Vec(v, ty));
    }
    None
}

fn fmt_reg_for_template(reg: AssignedReg, modifier: Option<&str>) -> String {
    match reg {
        AssignedReg::Gpr(g, ty) => {
            let id = g.hw_id5();
            let use_w = match modifier {
                Some("w") => true,
                Some("x") => false,
                _ => matches!(ty, ir::Type::I1 | ir::Type::I8 | ir::Type::I16 | ir::Type::I32),
            };
            if use_w {
                format!("w{id}")
            } else {
                format!("x{id}")
            }
        }
        AssignedReg::Vec(v, ty) => {
            let id = v.hw_id5();
            let pref = match modifier {
                Some("s") => 's',
                Some("d") => 'd',
                Some("q") => 'q',
                Some("v") => 'v',
                _ => match ty {
                    ir::Type::F32 => 's',
                    ir::Type::V128 => 'q',
                    _ => 'd',
                },
            };
            format!("{pref}{id}")
        }
        AssignedReg::None => String::new(),
    }
}

fn substitute_template(
    template: &str,
    operands: &[ir::AsmOperand],
    assigned: &[AssignedReg],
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
                            ir::AsmOperand::Const(imm) => {
                                out.push_str(&imm.to_string());
                            }
                            ir::AsmOperand::Sym(sym) => {
                                out.push_str(&format!("__obs_sym_{}", sym.0));
                            }
                            ir::AsmOperand::Label(bb) => {
                                out.push_str(&format!("__obs_bb_{}", bb.0));
                            }
                            _ => {
                                out.push_str(&fmt_reg_for_template(assigned[op_idx], mod_opt));
                            }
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
    let extra_results = func.extra_result_values(inst_val);
    let mut out_vals: Vec<ir::Value> = Vec::new();
    if node.ty != ir::Type::Void {
        out_vals.push(inst_val);
        out_vals.extend_from_slice(&extra_results);
    }

    const GPR_POOL: [Gpr; 15] = [
        Gpr::X9, Gpr::X10, Gpr::X11, Gpr::X12, Gpr::X13, Gpr::X14, Gpr::X15, Gpr::X0, Gpr::X1,
        Gpr::X2, Gpr::X3, Gpr::X4, Gpr::X5, Gpr::X6, Gpr::X7,
    ];
    const VEC_POOL: [VecReg; 16] = [
        VecReg::V0, VecReg::V1, VecReg::V2, VecReg::V3, VecReg::V4, VecReg::V5, VecReg::V6,
        VecReg::V7, VecReg::V16, VecReg::V17, VecReg::V18, VecReg::V19, VecReg::V20, VecReg::V21,
        VecReg::V22, VecReg::V23,
    ];

    let mut assigned = vec![AssignedReg::None; asm.operands.len()];
    let mut in_gpr_mask = 0u32;
    let mut in_vec_mask = 0u32;
    let mut out_gpr_mask = 0u32;
    let mut out_vec_mask = 0u32;

    // Pass 1: Honor explicit physical register constraints first:
    let mut out_cursor = 0usize;
    let mut op_out_val: Vec<Option<ir::Value>> = vec![None; asm.operands.len()];
    for (oi, op) in asm.operands.iter().enumerate() {
        match op {
            ir::AsmOperand::In { reg, val } => {
                if let ir::AsmRegSpec::Explicit(name) = reg {
                    if let Some(ar) = parse_explicit_aarch64(name, func.value_type(*val)) {
                        assigned[oi] = ar;
                        match ar {
                            AssignedReg::Gpr(g, _) => in_gpr_mask |= 1u32 << g.hw_id5(),
                            AssignedReg::Vec(v, _) => in_vec_mask |= 1u32 << v.hw_id5(),
                            AssignedReg::None => {}
                        }
                    }
                }
            }
            ir::AsmOperand::Out { reg, ty, .. } => {
                let ov = out_vals.get(out_cursor).copied();
                op_out_val[oi] = ov;
                out_cursor += 1;
                if let ir::AsmRegSpec::Explicit(name) = reg {
                    if let Some(ar) = parse_explicit_aarch64(name, *ty) {
                        assigned[oi] = ar;
                        match ar {
                            AssignedReg::Gpr(g, _) => out_gpr_mask |= 1u32 << g.hw_id5(),
                            AssignedReg::Vec(v, _) => out_vec_mask |= 1u32 << v.hw_id5(),
                            AssignedReg::None => {}
                        }
                    }
                }
            }
            ir::AsmOperand::InOut { reg, ty, .. } => {
                let ov = out_vals.get(out_cursor).copied();
                op_out_val[oi] = ov;
                out_cursor += 1;
                if let ir::AsmRegSpec::Explicit(name) = reg {
                    if let Some(ar) = parse_explicit_aarch64(name, *ty) {
                        assigned[oi] = ar;
                        match ar {
                            AssignedReg::Gpr(g, _) => {
                                in_gpr_mask |= 1u32 << g.hw_id5();
                                out_gpr_mask |= 1u32 << g.hw_id5();
                            }
                            AssignedReg::Vec(v, _) => {
                                in_vec_mask |= 1u32 << v.hw_id5();
                                out_vec_mask |= 1u32 << v.hw_id5();
                            }
                            AssignedReg::None => {}
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // Pass 2: Assign allocatable `In` / `InOut` registers:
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
                        .as_aarch64_vec()
                        .filter(|v| ((in_vec_mask | out_vec_mask) & (1u32 << v.hw_id5())) == 0)
                        .or_else(|| {
                            VEC_POOL
                                .iter()
                                .copied()
                                .find(|v| ((in_vec_mask | out_vec_mask) & (1u32 << v.hw_id5())) == 0)
                        })
                        .unwrap_or(VecReg::V0);
                    in_vec_mask |= 1u32 << chosen.hw_id5();
                    assigned[oi] = AssignedReg::Vec(chosen, ty);
                } else {
                    let chosen = ra
                        .loc(*val)
                        .as_aarch64_gpr()
                        .filter(|g| ((in_gpr_mask | out_gpr_mask) & (1u32 << g.hw_id5())) == 0)
                        .or_else(|| {
                            GPR_POOL
                                .iter()
                                .copied()
                                .find(|g| ((in_gpr_mask | out_gpr_mask) & (1u32 << g.hw_id5())) == 0)
                        })
                        .unwrap_or(Gpr::X9);
                    in_gpr_mask |= 1u32 << chosen.hw_id5();
                    assigned[oi] = AssignedReg::Gpr(chosen, ty);
                }
            }
            ir::AsmOperand::InOut { reg, in_val, ty, .. } => {
                if matches!(reg, ir::AsmRegSpec::VecReg) {
                    let chosen = ra
                        .loc(*in_val)
                        .as_aarch64_vec()
                        .filter(|v| ((in_vec_mask | out_vec_mask) & (1u32 << v.hw_id5())) == 0)
                        .or_else(|| {
                            VEC_POOL
                                .iter()
                                .copied()
                                .find(|v| ((in_vec_mask | out_vec_mask) & (1u32 << v.hw_id5())) == 0)
                        })
                        .unwrap_or(VecReg::V0);
                    in_vec_mask |= 1u32 << chosen.hw_id5();
                    out_vec_mask |= 1u32 << chosen.hw_id5();
                    assigned[oi] = AssignedReg::Vec(chosen, *ty);
                } else {
                    let chosen = op_out_val[oi]
                        .and_then(|ov| ra.loc(ov).as_aarch64_gpr())
                        .filter(|g| ((in_gpr_mask | out_gpr_mask) & (1u32 << g.hw_id5())) == 0)
                        .or_else(|| {
                            ra.loc(*in_val)
                                .as_aarch64_gpr()
                                .filter(|g| ((in_gpr_mask | out_gpr_mask) & (1u32 << g.hw_id5())) == 0)
                        })
                        .or_else(|| {
                            GPR_POOL
                                .iter()
                                .copied()
                                .find(|g| ((in_gpr_mask | out_gpr_mask) & (1u32 << g.hw_id5())) == 0)
                        })
                        .unwrap_or(Gpr::X9);
                    in_gpr_mask |= 1u32 << chosen.hw_id5();
                    out_gpr_mask |= 1u32 << chosen.hw_id5();
                    assigned[oi] = AssignedReg::Gpr(chosen, *ty);
                }
            }
            _ => {}
        }
    }

    // Pass 3: Assign allocatable `Out` / `lateout` registers (early-clobber avoids `in_gpr_mask`!):
    for (oi, op) in asm.operands.iter().enumerate() {
        if assigned[oi] != AssignedReg::None {
            continue;
        }
        if let ir::AsmOperand::Out { reg, ty, late } = op {
            let avoid_gpr = if *late { out_gpr_mask } else { in_gpr_mask | out_gpr_mask };
            let avoid_vec = if *late { out_vec_mask } else { in_vec_mask | out_vec_mask };
            if matches!(reg, ir::AsmRegSpec::VecReg) {
                let chosen = op_out_val[oi]
                    .and_then(|ov| ra.loc(ov).as_aarch64_vec())
                    .filter(|v| (avoid_vec & (1u32 << v.hw_id5())) == 0)
                    .or_else(|| {
                        VEC_POOL
                            .iter()
                            .copied()
                            .find(|v| (avoid_vec & (1u32 << v.hw_id5())) == 0)
                    })
                    .unwrap_or(VecReg::V0);
                out_vec_mask |= 1u32 << chosen.hw_id5();
                assigned[oi] = AssignedReg::Vec(chosen, *ty);
            } else {
                let chosen = op_out_val[oi]
                    .and_then(|ov| ra.loc(ov).as_aarch64_gpr())
                    .filter(|g| (avoid_gpr & (1u32 << g.hw_id5())) == 0)
                    .or_else(|| {
                        GPR_POOL
                            .iter()
                            .copied()
                            .find(|g| (avoid_gpr & (1u32 << g.hw_id5())) == 0)
                    })
                    .unwrap_or(Gpr::X9);
                out_gpr_mask |= 1u32 << chosen.hw_id5();
                assigned[oi] = AssignedReg::Gpr(chosen, *ty);
            }
        }
    }

    // Determine which GPRs must be preserved around the inline asm block (excluding output destinations):
    let mut out_dst_gpr_mask = 0u32;
    for &ov in &out_vals {
        if let Some(g) = ra.loc(ov).as_aarch64_gpr() {
            out_dst_gpr_mask |= 1u32 << g.hw_id5();
        }
    }
    let mut save_gprs: Vec<Gpr> = Vec::new();
    let allow_stack = !func.attrs.no_prologue && (asm.options & ir::AsmOptions::NOSTACK) == 0;
    if allow_stack {
        let touched = in_gpr_mask | out_gpr_mask;
        for g in Gpr::ALL {
            let bit = 1u32 << g.hw_id5();
            if (touched & bit) != 0 && (out_dst_gpr_mask & bit) == 0 {
                save_gprs.push(g);
            }
        }
    }

    // Push `save_gprs` in 16-byte pairs:
    let neg16 = PairOffset7::try_new_64(-16).unwrap();
    let pos16 = PairOffset7::try_new_64(16).unwrap();
    let mut sp_shift: i32 = 0;
    let mut save_slots: Vec<(Gpr, i32)> = Vec::new();
    let mut si = 0usize;
    while si < save_gprs.len() {
        let r0 = save_gprs[si];
        let r1 = save_gprs.get(si + 1).copied();
        emit(
            code,
            encode::stp64_pre(
                GprOrXzr::Gpr(r0),
                r1.map_or(GprOrXzr::Xzr, GprOrXzr::Gpr),
                GprOrSp::Sp,
                neg16,
            ),
        );
        sp_shift += 16;
        // Record offsets relative to final SP after all pushes (adjusted below):
        save_slots.push((r0, -sp_shift));
        if let Some(g1) = r1 {
            save_slots.push((g1, -sp_shift + 8));
        }
        si += 2;
    }
    for (_, off) in &mut save_slots {
        *off += sp_shift;
    }

    // Load `In` and `InOut` values into their assigned physical registers:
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
                    emit_materialize_const(code, dst, bits);
                } else if let Some(src_g) = ra.loc(val).as_aarch64_gpr() {
                    if let Some(&(_, slot_off)) = save_slots.iter().find(|&&(g, _)| g == src_g) {
                        emit_aarch64_load(code, dst, GprOrSp::Sp, slot_off, ir::Type::I64, None);
                    } else if src_g != dst {
                        emit(code, encode::mov64_rr(dst, src_g));
                    }
                } else if let Some(sp_off) = ra.spill_sp_offset(val) {
                    emit_aarch64_load(code, dst, frame_reg(ra), frame_off(ra, sp_off, sp_shift), ir::Type::I64, None);
                } else if let Some(slot_off) = ra.stack_slot_sp_offset(val) {
                    emit_base_plus_offset(code, dst, frame_reg(ra), frame_off(ra, slot_off, sp_shift));
                }
            }
            AssignedReg::Vec(dst_v, ty) => {
                let v = load_val_vec(code, func, ra, val, dst_v, Gpr::X16);
                if v != dst_v {
                    if ty == ir::Type::F32 {
                        emit(code, encode::fmov_f32_rr(dst_v, v));
                    } else {
                        emit(code, encode::fmov_f64_rr(dst_v, v));
                    }
                }
            }
            AssignedReg::None => {}
        }
    }

    // Substitute placeholders and assemble directly into `code`:
    let expanded = substitute_template(
        &asm.template,
        &asm.operands,
        &assigned,
        (asm.options & ir::AsmOptions::RAW) != 0,
    );
    let asm_out = isa_asm::assemble(&expanded)
        .unwrap_or_else(|e| panic!("inline asm error on line {}: {}", e.line, e.message));
    let base_off = code.len();
    code.extend_from_slice(&asm_out.bytes);
    for r in asm_out.relocs {
        if let Some(bb_s) = r.symbol.strip_prefix("__obs_bb_") {
            if let Ok(bb_id) = bb_s.parse::<u32>() {
                patches.push(BranchPatch {
                    inst_offset: base_off + r.offset as usize,
                    kind: BranchPatchKind::B26,
                    target_block: ir::Block(bb_id),
                });
                continue;
            }
        }
        if let Some(sym_s) = r.symbol.strip_prefix("__obs_sym_") {
            if let Ok(sym_id) = sym_s.parse::<u32>() {
                let kind = match r.kind {
                    AsmRelocKind::Call26 | AsmRelocKind::Branch26 => RelocKind::AArch64Call26,
                    AsmRelocKind::AdrpPage21 => RelocKind::AArch64AdrpPage21,
                    AsmRelocKind::PageOff12Add => RelocKind::AArch64PageOff12Add,
                    AsmRelocKind::PageOff12Ldr64 => RelocKind::AArch64PageOff12Ldr64,
                };
                relocs.push(Reloc {
                    section: SectionId::Text,
                    offset: (base_off as u32) + r.offset,
                    sym: ir::Sym(sym_id),
                    kind,
                    addend: r.addend,
                });
            }
        }
    }

    // Commit `Out` / `InOut` results into their allocated destinations (handling register swaps safely):
    let mut gpr_moves: Vec<(Gpr, Gpr)> = Vec::new();
    for (oi, ov_opt) in op_out_val.iter().enumerate() {
        let Some(ov) = *ov_opt else {
            continue;
        };
        match assigned[oi] {
            AssignedReg::Gpr(src_g, _) => {
                if let Some(dst_g) = ra.loc(ov).as_aarch64_gpr() {
                    if dst_g != src_g {
                        gpr_moves.push((dst_g, src_g));
                    }
                } else if let Some(sp_off) = ra.spill_sp_offset(ov) {
                    emit_aarch64_store(code, src_g, frame_reg(ra), frame_off(ra, sp_off, sp_shift), ir::Type::I64);
                }
            }
            AssignedReg::Vec(src_v, ty) => {
                if let Some(dst_v) = ra.loc(ov).as_aarch64_vec() {
                    if dst_v != src_v {
                        if ty == ir::Type::F32 {
                            emit(code, encode::fmov_f32_rr(dst_v, src_v));
                        } else {
                            emit(code, encode::fmov_f64_rr(dst_v, src_v));
                        }
                    }
                } else if let Some(sp_off) = ra.spill_sp_offset(ov) {
                    emit_aarch64_fp_store(code, src_v, frame_reg(ra), frame_off(ra, sp_off, sp_shift), ty);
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
            emit(code, encode::stp64_pre(GprOrXzr::Gpr(src), GprOrXzr::Xzr, GprOrSp::Sp, neg16));
        }
        for &(dst, _) in gpr_moves.iter().rev() {
            emit(code, encode::ldp64_post(GprOrXzr::Gpr(dst), GprOrXzr::Xzr, GprOrSp::Sp, pos16));
        }
    }

    // Pop `save_gprs` in reverse pair order:
    let mut rev_idx = save_gprs.len();
    while rev_idx > 0 {
        let pair_start = (rev_idx - 1) & !1;
        let r0 = save_gprs[pair_start];
        let r1 = save_gprs.get(pair_start + 1).copied();
        emit(
            code,
            encode::ldp64_post(
                GprOrXzr::Gpr(r0),
                r1.map_or(GprOrXzr::Xzr, GprOrXzr::Gpr),
                GprOrSp::Sp,
                pos16,
            ),
        );
        rev_idx = pair_start;
    }
}

/// Assembles all `Module::global_asm` blocks directly into `art.text` and registers symbols/relocations.
pub(super) fn emit_global_asm(art: &mut Artifact, module: &ir::Module) {
    let nop_bytes = encode::nop().to_le_bytes();
    for asm_src in &module.global_asm {
        let out = isa_asm::assemble(asm_src)
            .unwrap_or_else(|e| panic!("global_asm error on line {}: {}", e.line, e.message));
        while (art.text.len() % 4) != 0 {
            art.text.push(nop_bytes[0]);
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
                let sym = ir::Sym(art.symbols.len() as u32);
                art.symbols.push(obsidian_obj::SymbolRecord {
                    name: def.name.clone(),
                    section: Some(SectionId::Text),
                    custom_section: None,
                    offset: base_off + def.offset,
                    size: out.bytes.len().saturating_sub(def.offset as usize) as u32,
                    align: 4,
                    linkage,
                    visibility: ir::Visibility::Default,
                    kind: obsidian_obj::SymbolKind::Function,
                    used: false,
                });
                let _ = sym;
            }
        }
        for r in out.relocs {
            let sym = if let Some(pos) = art.symbols.iter().position(|s| s.name == r.symbol) {
                ir::Sym(pos as u32)
            } else {
                art.declare_import(&r.symbol)
            };
            let kind = match r.kind {
                AsmRelocKind::Call26 | AsmRelocKind::Branch26 => RelocKind::AArch64Call26,
                AsmRelocKind::AdrpPage21 => RelocKind::AArch64AdrpPage21,
                AsmRelocKind::PageOff12Add => RelocKind::AArch64PageOff12Add,
                AsmRelocKind::PageOff12Ldr64 => RelocKind::AArch64PageOff12Ldr64,
            };
            art.add_reloc(Reloc {
                section: SectionId::Text,
                offset: base_off + r.offset,
                sym,
                kind,
                addend: r.addend,
            });
        }
    }
}
