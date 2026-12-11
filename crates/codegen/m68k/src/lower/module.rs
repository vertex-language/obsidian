//! Module-level Motorola 68000 ELF artifact assembly.

use alloc::vec::Vec;
use obsidian_ir as ir;
use obsidian_obj::{Artifact, DebugFunctionInfo, FunctionUnwindInfo, Reloc, RelocKind, SectionId};

use super::compile_function;

/// Compiles an entire [`ir::Module`] into a Motorola 680x0 (`M68k` Big-Endian ELF) [`Artifact`].
pub fn compile_module(module: &ir::Module) -> Artifact {
    let mut art = Artifact::new(&module.name, module.target);

    for (name, kind) in &module.symbols {
        match *kind {
            ir::SymKind::Const(idx) => {
                let c = &module.consts[idx];
                if c.relocs.is_empty() {
                    art.define_rodata(name, ir::Linkage::Local, c.attrs.align, &c.bytes);
                } else {
                    // Pointers need load-time fixups, which PIE ELF forbids in
                    // `.rodata`: keep them in data, with their relocations.
                    let sym = art.define_data_non_bss(name, ir::Linkage::Local, c.attrs.align, &c.bytes);
                    let base_off = art.symbols[sym.index()].offset;
                    for r in &c.relocs {
                        art.add_reloc(Reloc {
                            section: SectionId::Data,
                            offset: base_off + r.offset,
                            sym: r.sym,
                            kind: RelocKind::Abs32,
                            addend: r.addend,
                        });
                    }
                }
            }
            ir::SymKind::Global(idx) => {
                let g = &module.globals[idx];
                if g.linkage == ir::Linkage::Extern {
                    art.declare_import(name);
                } else {
                    let bytes = if g.bytes.is_empty() {
                        (g.init_bits as u32).to_be_bytes().to_vec()
                    } else {
                        g.bytes.clone()
                    };
                    let (sym, sec) = if g.is_readonly && g.relocs.is_empty() {
                        (art.define_rodata(name, g.linkage, g.attrs.align, &bytes), SectionId::Rodata)
                    } else if g.relocs.is_empty() {
                        (art.define_data(name, g.linkage, g.attrs.align, &bytes), SectionId::Data)
                    } else {
                        (art.define_data_non_bss(name, g.linkage, g.attrs.align, &bytes), SectionId::Data)
                    };
                    let base_off = art.symbols[sym.index()].offset;
                    for r in &g.relocs {
                        art.add_reloc(Reloc {
                            section: sec,
                            offset: base_off + r.offset,
                            sym: r.sym,
                            kind: RelocKind::Abs32,
                            addend: r.addend,
                        });
                    }
                }
            }
            ir::SymKind::Tls(idx) => {
                let t = &module.tls_vars[idx];
                if t.linkage == ir::Linkage::Extern {
                    art.declare_import(name);
                } else {
                    let bytes = if t.bytes.is_empty() {
                        (t.init_bits as u32).to_be_bytes().to_vec()
                    } else {
                        t.bytes.clone()
                    };
                    art.define_tls_data(name, t.linkage, t.attrs.align, &bytes);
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
                    let compiled = compile_function(module.target, func);
                    let sym = art.define_function(name, func.linkage, 2, 0x4E, &compiled.code);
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
                    art.debug_functions.push(DebugFunctionInfo::from_ir_function(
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
                        call_sites: Vec::new(),
                    });
                }
            }
        }
    }

    art.source_files = module.source_files.clone();
    art
}
