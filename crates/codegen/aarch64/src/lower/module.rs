//! Module-level AArch64 artifact assembly (functions, globals, relocations, unwind/debug tables).

use alloc::vec::Vec;
use obsidian_ir as ir;
use obsidian_isa_aarch64::encode;
use obsidian_obj::{Artifact, FunctionUnwindInfo, Reloc, RelocKind, SectionId};

use super::{
    CompiledFunction, asm, attach_module_call_attrs, compile_function_with_info,
    compute_loop_headers,
};

/// Compiles an entire [`ir::Module`] into an [`obsidian_obj::Artifact`] for AArch64.
pub fn compile_module(module: &ir::Module) -> Artifact {
    let mut art = Artifact::new(&module.name, module.target);
    let nop_bytes = encode::nop().to_le_bytes();
    let mut deferred_cold_fns: Vec<(ir::Sym, usize, CompiledFunction, u32)> = Vec::new();
    let use_emutls = module.target.tls_model == ir::TlsModel::Emulated;
    let sym_uses_got: Vec<bool> = module
        .symbols
        .iter()
        .map(|(_, kind)| {
            module.target.os != ir::Os::Windows
                && match *kind {
                    ir::SymKind::Global(g_idx) => {
                        module.globals[g_idx].linkage == ir::Linkage::Extern
                    }
                    ir::SymKind::Tls(t_idx) if use_emutls => {
                        module.tls_vars[t_idx].linkage == ir::Linkage::Extern
                    }
                    _ => false,
                }
        })
        .collect();

    let sym_is_tls: Vec<bool> = module
        .symbols
        .iter()
        .map(|(_, kind)| matches!(*kind, ir::SymKind::Tls(_)))
        .collect();
    let has_any_tls = sym_is_tls.iter().any(|&b| b);
    let existing_tls_index = module
        .symbols
        .iter()
        .position(|(n, _)| n == "_tls_index")
        .map(|i| ir::Sym(i as u32));
    let tls_index_sym = if module.target.os == ir::Os::Windows && has_any_tls && !use_emutls {
        Some(existing_tls_index.unwrap_or(ir::Sym(module.symbols.len() as u32)))
    } else {
        None
    };
    let has_any_resume_unwind = module.functions.iter().any(|f| {
        f.insts.iter().any(|n| n.op == ir::Opcode::ResumeUnwind)
    });
    let existing_unwind_resume = module
        .symbols
        .iter()
        .position(|(n, _)| n == "_Unwind_Resume")
        .map(|i| ir::Sym(i as u32));
    let mut next_synth_sym = module.symbols.len() as u32 + u32::from(tls_index_sym.is_some() && existing_tls_index.is_none());
    let unwind_resume_sym = if has_any_resume_unwind {
        if let Some(s) = existing_unwind_resume {
            Some(s)
        } else {
            let s = ir::Sym(next_synth_sym);
            next_synth_sym += 1;
            Some(s)
        }
    } else {
        None
    };
    let existing_emutls_get = module
        .symbols
        .iter()
        .position(|(n, _)| n == "__emutls_get_address")
        .map(|i| ir::Sym(i as u32));
    let emutls_get_addr_sym = if use_emutls && has_any_tls {
        if let Some(s) = existing_emutls_get {
            Some(s)
        } else {
            let s = ir::Sym(next_synth_sym);
            next_synth_sym += 1;
            Some(s)
        }
    } else {
        None
    };
    let _ = next_synth_sym;
    // Compile every function the module defines up front: they're
    // independent, so with the `parallel` feature this runs on several
    // threads. The loop below places them in symbol order as before.
    let defined: Vec<usize> = module
        .symbols
        .iter()
        .filter_map(|(_, kind)| match *kind {
            ir::SymKind::Function(idx) => {
                let func = &module.functions[idx];
                let defines = func.linkage != ir::Linkage::Extern
                    && !func.blocks.is_empty()
                    && !func.blocks[0].insts.is_empty();
                defines.then_some(idx)
            }
            _ => None,
        })
        .collect();
    // Calls take the callee's parameter attributes from the module; that
    // reads `Module`, which isn't `Sync`, so it happens here first.
    let patched: Vec<Option<ir::Function>> =
        defined.iter().map(|&idx| attach_module_call_attrs(module, &module.functions[idx])).collect();
    let functions = &module.functions;
    let target = module.target;
    let (sym_uses_got, sym_is_tls) = (&sym_uses_got, &sym_is_tls);
    let compile_one = |k: usize| {
        let func = patched[k].as_ref().unwrap_or(&functions[defined[k]]);
        compile_function_with_info(
            target,
            func,
            sym_uses_got,
            sym_is_tls,
            tls_index_sym,
            unwind_resume_sym,
            emutls_get_addr_sym,
        )
    };
    let order: Vec<usize> = (0..defined.len()).collect();
    let mut precompiled: Vec<Option<CompiledFunction>> = (0..functions.len()).map(|_| None).collect();
    for (k, compiled) in crate::lower::par::map(&order, |&k| compile_one(k), |&k| functions[defined[k]].insts.len()) {
        precompiled[defined[k]] = Some(compiled);
    }

    let mut deferred_emutls_templates: Vec<(ir::Sym, alloc::string::String, u32, Vec<u8>, Vec<ir::DataReloc>)> =
        Vec::new();

    for (name, kind) in &module.symbols {
        match *kind {
            ir::SymKind::Const(idx) => {
                let c = &module.consts[idx];
                let mut bytes = c.bytes.clone();
                for r in &c.relocs {
                    let off = r.offset as usize;
                    if off + 8 <= bytes.len() {
                        bytes[off..off + 8].copy_from_slice(&(r.addend as u64).to_le_bytes());
                    }
                }
                let (sym, custom_sec) = if let Some(ref sec_name) = c.attrs.section {
                    let (s, ci) = art.define_in_custom_section(
                        name,
                        ir::Linkage::Local,
                        obsidian_obj::SymbolKind::Data,
                        sec_name,
                        false,
                        false,
                        c.attrs.used,
                        c.attrs.align,
                        0,
                        &bytes,
                    );
                    (s, Some(ci))
                } else if c.relocs.is_empty() {
                    let s = art.define_rodata(name, ir::Linkage::Local, c.attrs.align, &bytes);
                    art.symbols[s.index()].used = c.attrs.used;
                    (s, None)
                } else {
                    // Pointers need load-time fixups, which Mach-O forbids in
                    // `__TEXT` and PIE ELF forbids in `.rodata`: keep them in data
                    // (LLVM's `__DATA,__const` / `.data.rel.ro`).
                    let s = art.define_data_non_bss(name, ir::Linkage::Local, c.attrs.align, &bytes);
                    art.symbols[s.index()].used = c.attrs.used;
                    (s, None)
                };
                art.symbols[sym.index()].visibility = c.attrs.visibility;
                let base_off = art.symbols[sym.index()].offset;
                let const_sec = if c.attrs.section.is_none() && !c.relocs.is_empty() {
                    SectionId::Data
                } else {
                    SectionId::Rodata
                };
                for r in &c.relocs {
                    let rel = Reloc {
                        section: const_sec,
                        offset: base_off + r.offset,
                        sym: r.sym,
                        kind: RelocKind::Abs64,
                        addend: r.addend,
                    };
                    if let Some(ci) = custom_sec {
                        art.add_custom_reloc(ci, rel);
                    } else {
                        art.add_reloc(rel);
                    }
                }
            }
            ir::SymKind::Global(idx) => {
                let g = &module.globals[idx];
                if g.linkage == ir::Linkage::Extern {
                    art.declare_import(name);
                } else {
                    let mut bytes = if g.bytes.is_empty() {
                        g.init_bits.to_le_bytes().to_vec()
                    } else {
                        g.bytes.clone()
                    };
                    for r in &g.relocs {
                        let off = r.offset as usize;
                        if off + 8 <= bytes.len() {
                            bytes[off..off + 8].copy_from_slice(&(r.addend as u64).to_le_bytes());
                        }
                    }
                    let (sym, sec, custom_sec) = if let Some(ref sec_name) = g.attrs.section {
                        let (s, ci) = art.define_in_custom_section(
                            name,
                            g.linkage,
                            obsidian_obj::SymbolKind::Data,
                            sec_name,
                            false,
                            !g.is_readonly,
                            g.attrs.used,
                            g.attrs.align,
                            0,
                            &bytes,
                        );
                        (
                            s,
                            if g.is_readonly {
                                SectionId::Rodata
                            } else {
                                SectionId::Data
                            },
                            Some(ci),
                        )
                    } else if g.is_readonly && g.relocs.is_empty() {
                        let s = art.define_rodata(name, g.linkage, g.attrs.align, &bytes);
                        art.symbols[s.index()].used = g.attrs.used;
                        (s, SectionId::Rodata, None)
                    } else if g.relocs.is_empty() {
                        let s = art.define_data(name, g.linkage, g.attrs.align, &bytes);
                        art.symbols[s.index()].used = g.attrs.used;
                        (s, SectionId::Data, None)
                    } else {
                        let s = art.define_data_non_bss(name, g.linkage, g.attrs.align, &bytes);
                        art.symbols[s.index()].used = g.attrs.used;
                        (s, SectionId::Data, None)
                    };
                    art.symbols[sym.index()].visibility = g.attrs.visibility;
                    let base_off = art.symbols[sym.index()].offset;
                    for r in &g.relocs {
                        let rel = Reloc {
                            section: sec,
                            offset: base_off + r.offset,
                            sym: r.sym,
                            kind: RelocKind::Abs64,
                            addend: r.addend,
                        };
                        if let Some(ci) = custom_sec {
                            art.add_custom_reloc(ci, rel);
                        } else {
                            art.add_reloc(rel);
                        }
                    }
                }
            }
            ir::SymKind::Tls(idx) => {
                let t = &module.tls_vars[idx];
                if use_emutls {
                    let v_name = alloc::format!("__emutls_v.{name}");
                    if t.linkage == ir::Linkage::Extern {
                        art.declare_import(&v_name);
                    } else {
                        let mut bytes = if t.bytes.is_empty() {
                            (t.init_bits as u32).to_le_bytes().to_vec()
                        } else {
                            t.bytes.clone()
                        };
                        for r in &t.relocs {
                            let off = r.offset as usize;
                            if off + 8 <= bytes.len() {
                                bytes[off..off + 8].copy_from_slice(&(r.addend as u64).to_le_bytes());
                            }
                        }
                        let size = bytes.len().max(1) as u64;
                        let align = t.attrs.align.max(1) as u64;
                        let mut v_bytes = [0u8; 32];
                        v_bytes[0..8].copy_from_slice(&size.to_le_bytes());
                        v_bytes[8..16].copy_from_slice(&align.to_le_bytes());
                        let v_sym = art.define_data_non_bss(&v_name, t.linkage, 8, &v_bytes);
                        art.symbols[v_sym.index()].visibility = t.attrs.visibility;
                        art.symbols[v_sym.index()].used = t.attrs.used;
                        if !t.relocs.is_empty() || bytes.iter().any(|&b| b != 0) {
                            deferred_emutls_templates.push((
                                v_sym,
                                alloc::format!("__emutls_t.{name}"),
                                t.attrs.align.max(1),
                                bytes,
                                t.relocs.clone(),
                            ));
                        }
                    }
                } else if t.linkage == ir::Linkage::Extern {
                    art.declare_import(name);
                } else {
                    let mut bytes = if t.bytes.is_empty() {
                        (t.init_bits as u32).to_le_bytes().to_vec()
                    } else {
                        t.bytes.clone()
                    };
                    for r in &t.relocs {
                        let off = r.offset as usize;
                        if off + 8 <= bytes.len() {
                            bytes[off..off + 8].copy_from_slice(&(r.addend as u64).to_le_bytes());
                        }
                    }
                    let sym = if t.relocs.is_empty() {
                        art.define_tls_data(name, t.linkage, t.attrs.align, &bytes)
                    } else {
                        art.define_tls_data_non_bss(name, t.linkage, t.attrs.align, &bytes)
                    };
                    art.symbols[sym.index()].visibility = t.attrs.visibility;
                    art.symbols[sym.index()].used = t.attrs.used;
                    let base_off = art.symbols[sym.index()].offset;
                    for r in &t.relocs {
                        art.add_reloc(Reloc {
                            section: SectionId::Tdata,
                            offset: base_off + r.offset,
                            sym: r.sym,
                            kind: RelocKind::Abs64,
                            addend: r.addend,
                        });
                    }
                }
            }
            ir::SymKind::ExternFn(_) => {
                art.declare_import(name);
            }
            ir::SymKind::Function(idx) => {
                let func = &module.functions[idx];
                if func.linkage == ir::Linkage::Extern
                    || func.blocks.is_empty()
                    || func.blocks[0].insts.is_empty()
                {
                    art.declare_import(name);
                } else {
                    let compiled = precompiled[idx].take().unwrap_or_else(|| {
                        let patched_fn = attach_module_call_attrs(module, func);
                        compile_function_with_info(
                            module.target,
                            patched_fn.as_ref().unwrap_or(func),
                            sym_uses_got,
                            sym_is_tls,
                            tls_index_sym,
                            unwind_resume_sym,
                            emutls_get_addr_sym,
                        )
                    });
                    let opt_size = func.attrs.opt.is_size();
                    let has_loop = compute_loop_headers(func).iter().any(|&h| h);
                    let default_align = if !opt_size && has_loop && !func.attrs.no_prologue { 16 } else { 4 };
                    let align = if func.attrs.align > 0 {
                        (func.attrs.align as u32).max(default_align)
                    } else {
                        default_align
                    };
                    if let Some(ref sec_name) = func.attrs.section {
                        let (sym, ci) = art.define_in_custom_section(
                            name,
                            func.linkage,
                            obsidian_obj::SymbolKind::Function,
                            sec_name,
                            true,
                            false,
                            false,
                            align,
                            nop_bytes[0],
                            &compiled.code,
                        );
                        art.symbols[sym.index()].visibility = func.attrs.visibility;
                        let fn_base_off = art.symbols[sym.index()].offset;
                        for mut rel in compiled.relocs {
                            rel.offset += fn_base_off;
                            art.add_custom_reloc(ci, rel);
                        }
                    } else if func.attrs.cold {
                        // Segregate cold functions to the tail of `.text` so hot functions stay compact in i-cache!
                        let sym = art.reserve_function(name, func.linkage, align);
                        art.symbols[sym.index()].visibility = func.attrs.visibility;
                        deferred_cold_fns.push((sym, idx, compiled, align));
                    } else {
                        let sym = art.define_function(name, func.linkage, align, nop_bytes[0], &compiled.code);
                        art.symbols[sym.index()].visibility = func.attrs.visibility;
                        let fn_base_off = art.symbols[sym.index()].offset;
                        let first_line = compiled.line_records.first().copied();
                        for mut rel in compiled.relocs {
                            rel.offset += fn_base_off;
                            art.add_reloc(rel);
                        }
                        for mut lr in compiled.line_records {
                            lr.code_offset += fn_base_off;
                            art.line_records.push(lr);
                        }
                        art.debug_functions.push(obsidian_obj::DebugFunctionInfo::from_ir_function(
                            module.target,
                            func,
                            fn_base_off,
                            compiled.code.len() as u32,
                            first_line,
                        ));
                        art.unwind_records.push(FunctionUnwindInfo {
                            func_sym: sym,
                            code_offset: fn_base_off,
                            code_size: compiled.code.len() as u32,
                            prologue_size: compiled.prologue_size,
                            stack_alloc: compiled.total_stack_alloc,
                            uses_fp: compiled.uses_fp,
                            saved_regs: compiled.saved_regs,
                            call_sites: compiled.call_sites,
                        });
                    }
                }
            }
        }
    }

    // Place deferred `FnAttrs::cold` functions at the tail of `.text`:
    for (sym, fn_idx, compiled, align) in deferred_cold_fns {
        let fn_base_off = art.place_reserved_function(sym, align, nop_bytes[0], &compiled.code);
        let first_line = compiled.line_records.first().copied();
        for mut rel in compiled.relocs {
            rel.offset += fn_base_off;
            art.add_reloc(rel);
        }
        for mut lr in compiled.line_records {
            lr.code_offset += fn_base_off;
            art.line_records.push(lr);
        }
        art.debug_functions.push(obsidian_obj::DebugFunctionInfo::from_ir_function(
            module.target,
            &module.functions[fn_idx],
            fn_base_off,
            compiled.code.len() as u32,
            first_line,
        ));
        art.unwind_records.push(FunctionUnwindInfo {
            func_sym: sym,
            code_offset: fn_base_off,
            code_size: compiled.code.len() as u32,
            prologue_size: compiled.prologue_size,
            stack_alloc: compiled.total_stack_alloc,
            uses_fp: compiled.uses_fp,
            saved_regs: compiled.saved_regs,
            call_sites: compiled.call_sites,
        });
    }

    art.source_files = module.source_files.clone();

    if tls_index_sym.is_some() && existing_tls_index.is_none() {
        let idx = art.declare_import("_tls_index");
        debug_assert_eq!(Some(idx), tls_index_sym);
    }
    if unwind_resume_sym.is_some() && existing_unwind_resume.is_none() {
        let idx = art.declare_import("_Unwind_Resume");
        debug_assert_eq!(Some(idx), unwind_resume_sym);
    }
    if emutls_get_addr_sym.is_some() && existing_emutls_get.is_none() {
        let idx = art.declare_import("__emutls_get_address");
        debug_assert_eq!(Some(idx), emutls_get_addr_sym);
    }
    for (v_sym, t_name, t_align, t_bytes, t_relocs) in deferred_emutls_templates {
        let t_sym = art.define_rodata(&t_name, ir::Linkage::Local, t_align, &t_bytes);
        let t_base_off = art.symbols[t_sym.index()].offset;
        for r in &t_relocs {
            art.add_reloc(Reloc {
                section: SectionId::Rodata,
                offset: t_base_off + r.offset,
                sym: r.sym,
                kind: RelocKind::Abs64,
                addend: r.addend,
            });
        }
        let v_base_off = art.symbols[v_sym.index()].offset;
        art.add_reloc(Reloc {
            section: SectionId::Data,
            offset: v_base_off + 24,
            sym: t_sym,
            kind: RelocKind::Abs64,
            addend: 0,
        });
    }
    asm::emit_global_asm(&mut art, module);

    art
}

