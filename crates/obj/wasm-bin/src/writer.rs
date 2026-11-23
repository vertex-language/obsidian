//! Binary `.wasm` section serializer (`WasmModule::encode`) and `Artifact -> .wasm`
//! relocatable object file writer (`emit_relocatable_wasm`).

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use obsidian_ir::{Arch, Linkage};
use obsidian_obj::{Artifact, SectionId, SymbolKind};

use crate::defs::*;
use crate::leb::*;
use crate::module::*;

fn push_limits(out: &mut Vec<u8>, lim: Limits) {
    match (lim.memory64, lim.max) {
        (false, None) => {
            out.push(LIMITS_MIN_ONLY);
            push_uleb128_u32(out, lim.min as u32);
        }
        (false, Some(max)) => {
            out.push(LIMITS_MIN_MAX);
            push_uleb128_u32(out, lim.min as u32);
            push_uleb128_u32(out, max as u32);
        }
        (true, None) => {
            out.push(LIMITS_MEM64_MIN_ONLY);
            push_uleb128_u64(out, lim.min);
        }
        (true, Some(max)) => {
            out.push(LIMITS_MEM64_MIN_MAX);
            push_uleb128_u64(out, lim.min);
            push_uleb128_u64(out, max);
        }
    }
}

fn push_const_expr(out: &mut Vec<u8>, expr: ConstExpr) {
    match expr {
        ConstExpr::I32Const(v) => {
            out.push(OP_I32_CONST);
            push_sleb128_i32(out, v);
        }
        ConstExpr::I64Const(v) => {
            out.push(OP_I64_CONST);
            push_sleb128_i64(out, v);
        }
        ConstExpr::F32Const(v) => {
            out.push(OP_F32_CONST);
            out.extend_from_slice(&v.to_le_bytes());
        }
        ConstExpr::F64Const(v) => {
            out.push(OP_F64_CONST);
            out.extend_from_slice(&v.to_le_bytes());
        }
        ConstExpr::GlobalGet(idx) => {
            out.push(OP_GLOBAL_GET);
            push_uleb128_u32(out, idx);
        }
    }
    out.push(OP_END);
}

fn encode_func_body(body: &FuncBody) -> Vec<u8> {
    if body.raw_encoded {
        return body.instructions.clone();
    }
    let mut b = Vec::with_capacity(body.instructions.len() + 8);
    push_uleb128_u32(&mut b, body.locals.len() as u32);
    for &(count, ty) in &body.locals {
        push_uleb128_u32(&mut b, count);
        b.push(ty as u8);
    }
    b.extend_from_slice(&body.instructions);
    b.push(OP_END);
    b
}

fn encode_linking_section(linking: &LinkingSection) -> Vec<u8> {
    let mut out = Vec::with_capacity(64);
    push_uleb128_u32(&mut out, LINKING_VERSION);

    // 1. WASM_SEGMENT_INFO (5):
    if !linking.segments.is_empty() {
        let mut sub = Vec::new();
        push_uleb128_u32(&mut sub, linking.segments.len() as u32);
        for seg in &linking.segments {
            push_name(&mut sub, &seg.name);
            push_uleb128_u32(&mut sub, seg.p2align);
            push_uleb128_u32(&mut sub, seg.flags);
        }
        out.push(WASM_SEGMENT_INFO);
        push_uleb128_u32(&mut out, sub.len() as u32);
        out.extend_from_slice(&sub);
    }

    // 2. WASM_INIT_FUNCS (6):
    if !linking.init_funcs.is_empty() {
        let mut sub = Vec::new();
        push_uleb128_u32(&mut sub, linking.init_funcs.len() as u32);
        for &(priority, sym_idx) in &linking.init_funcs {
            push_uleb128_u32(&mut sub, priority);
            push_uleb128_u32(&mut sub, sym_idx);
        }
        out.push(WASM_INIT_FUNCS);
        push_uleb128_u32(&mut out, sub.len() as u32);
        out.extend_from_slice(&sub);
    }

    // 3. WASM_COMDAT_INFO (7):
    if !linking.comdats.is_empty() {
        let mut sub = Vec::new();
        push_uleb128_u32(&mut sub, linking.comdats.len() as u32);
        for c in &linking.comdats {
            push_name(&mut sub, &c.name);
            push_uleb128_u32(&mut sub, c.flags);
            push_uleb128_u32(&mut sub, c.members.len() as u32);
            for &(kind, idx) in &c.members {
                sub.push(kind);
                push_uleb128_u32(&mut sub, idx);
            }
        }
        out.push(WASM_COMDAT_INFO);
        push_uleb128_u32(&mut out, sub.len() as u32);
        out.extend_from_slice(&sub);
    }

    // 4. WASM_SYMBOL_TABLE (8):
    if !linking.symbols.is_empty() {
        let mut sub = Vec::new();
        push_uleb128_u32(&mut sub, linking.symbols.len() as u32);
        for sym in &linking.symbols {
            match sym {
                WasmSymbol::Function { flags, index, name } => {
                    sub.push(SYMTAB_FUNCTION);
                    push_uleb128_u32(&mut sub, *flags);
                    push_uleb128_u32(&mut sub, *index);
                    let need_name =
                        (*flags & WASM_SYM_UNDEFINED) == 0 || (*flags & WASM_SYM_EXPLICIT_NAME) != 0;
                    if need_name {
                        push_name(&mut sub, name.as_deref().unwrap_or(""));
                    }
                }
                WasmSymbol::Data {
                    flags,
                    name,
                    defined,
                } => {
                    sub.push(SYMTAB_DATA);
                    push_uleb128_u32(&mut sub, *flags);
                    push_name(&mut sub, name);
                    if let Some((seg_idx, offset, size)) = defined {
                        if (*flags & WASM_SYM_UNDEFINED) == 0 {
                            push_uleb128_u32(&mut sub, *seg_idx);
                            push_uleb128_u32(&mut sub, *offset);
                            push_uleb128_u32(&mut sub, *size);
                        }
                    }
                }
                WasmSymbol::Global { flags, index, name } => {
                    sub.push(SYMTAB_GLOBAL);
                    push_uleb128_u32(&mut sub, *flags);
                    push_uleb128_u32(&mut sub, *index);
                    let need_name =
                        (*flags & WASM_SYM_UNDEFINED) == 0 || (*flags & WASM_SYM_EXPLICIT_NAME) != 0;
                    if need_name {
                        push_name(&mut sub, name.as_deref().unwrap_or(""));
                    }
                }
                WasmSymbol::Section {
                    flags,
                    section_index,
                } => {
                    sub.push(SYMTAB_SECTION);
                    push_uleb128_u32(&mut sub, *flags);
                    push_uleb128_u32(&mut sub, *section_index);
                }
                WasmSymbol::Table { flags, index, name } => {
                    sub.push(SYMTAB_TABLE);
                    push_uleb128_u32(&mut sub, *flags);
                    push_uleb128_u32(&mut sub, *index);
                    let need_name =
                        (*flags & WASM_SYM_UNDEFINED) == 0 || (*flags & WASM_SYM_EXPLICIT_NAME) != 0;
                    if need_name {
                        push_name(&mut sub, name.as_deref().unwrap_or(""));
                    }
                }
            }
        }
        out.push(WASM_SYMBOL_TABLE);
        push_uleb128_u32(&mut out, sub.len() as u32);
        out.extend_from_slice(&sub);
    }

    out
}

fn encode_reloc_section(target_section_index: u32, relocs: &[WasmReloc]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + relocs.len() * 12);
    push_uleb128_u32(&mut out, target_section_index);
    push_uleb128_u32(&mut out, relocs.len() as u32);
    for rel in relocs {
        out.push(rel.kind as u8);
        push_uleb128_u32(&mut out, rel.offset);
        push_uleb128_u32(&mut out, rel.index);
        if rel.kind.has_addend() {
            push_sleb128_i32(&mut out, rel.addend);
        }
    }
    out
}

impl WasmModule {
    /// Serializes this [`WasmModule`] into valid WebAssembly binary bytes (`.wasm`).
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(256);
        out.extend_from_slice(&WASM_MAGIC);
        out.extend_from_slice(&WASM_VERSION);

        let mut section_count: u32 = 0;
        let mut code_sec_idx: Option<u32> = None;
        let mut data_sec_idx: Option<u32> = None;

        // 1. Type Section (id = 1):
        if !self.types.is_empty() {
            let mut p = Vec::new();
            push_uleb128_u32(&mut p, self.types.len() as u32);
            for ft in &self.types {
                p.push(TYPE_FUNC);
                push_uleb128_u32(&mut p, ft.params.len() as u32);
                for &ty in &ft.params {
                    p.push(ty as u8);
                }
                push_uleb128_u32(&mut p, ft.results.len() as u32);
                for &ty in &ft.results {
                    p.push(ty as u8);
                }
            }
            push_section(&mut out, SEC_TYPE, &p);
            section_count += 1;
        }

        // 2. Import Section (id = 2):
        if !self.imports.is_empty() {
            let mut p = Vec::new();
            push_uleb128_u32(&mut p, self.imports.len() as u32);
            for imp in &self.imports {
                push_name(&mut p, &imp.module);
                push_name(&mut p, &imp.name);
                match imp.desc {
                    ImportDesc::Function(type_idx) => {
                        p.push(ExportKind::Function as u8);
                        push_uleb128_u32(&mut p, type_idx);
                    }
                    ImportDesc::Table(t) => {
                        p.push(ExportKind::Table as u8);
                        p.push(t.elem_type as u8);
                        push_limits(&mut p, t.limits);
                    }
                    ImportDesc::Memory(lim) => {
                        p.push(ExportKind::Memory as u8);
                        push_limits(&mut p, lim);
                    }
                    ImportDesc::Global(g) => {
                        p.push(ExportKind::Global as u8);
                        p.push(g.val_type as u8);
                        p.push(u8::from(g.mutable));
                    }
                }
            }
            push_section(&mut out, SEC_IMPORT, &p);
            section_count += 1;
        }

        // 3. Function Section (id = 3):
        if !self.functions.is_empty() {
            let mut p = Vec::new();
            push_uleb128_u32(&mut p, self.functions.len() as u32);
            for &type_idx in &self.functions {
                push_uleb128_u32(&mut p, type_idx);
            }
            push_section(&mut out, SEC_FUNCTION, &p);
            section_count += 1;
        }

        // 4. Table Section (id = 4):
        if !self.tables.is_empty() {
            let mut p = Vec::new();
            push_uleb128_u32(&mut p, self.tables.len() as u32);
            for t in &self.tables {
                p.push(t.elem_type as u8);
                push_limits(&mut p, t.limits);
            }
            push_section(&mut out, SEC_TABLE, &p);
            section_count += 1;
        }

        // 5. Memory Section (id = 5):
        if !self.memories.is_empty() {
            let mut p = Vec::new();
            push_uleb128_u32(&mut p, self.memories.len() as u32);
            for &lim in &self.memories {
                push_limits(&mut p, lim);
            }
            push_section(&mut out, SEC_MEMORY, &p);
            section_count += 1;
        }

        // 6. Global Section (id = 6):
        if !self.globals.is_empty() {
            let mut p = Vec::new();
            push_uleb128_u32(&mut p, self.globals.len() as u32);
            for g in &self.globals {
                p.push(g.ty.val_type as u8);
                p.push(u8::from(g.ty.mutable));
                push_const_expr(&mut p, g.init);
            }
            push_section(&mut out, SEC_GLOBAL, &p);
            section_count += 1;
        }

        // 7. Export Section (id = 7):
        if !self.exports.is_empty() {
            let mut p = Vec::new();
            push_uleb128_u32(&mut p, self.exports.len() as u32);
            for exp in &self.exports {
                push_name(&mut p, &exp.name);
                p.push(exp.kind as u8);
                push_uleb128_u32(&mut p, exp.index);
            }
            push_section(&mut out, SEC_EXPORT, &p);
            section_count += 1;
        }

        // 8. Start Section (id = 8):
        if let Some(start_fn) = self.start {
            let mut p = Vec::new();
            push_uleb128_u32(&mut p, start_fn);
            push_section(&mut out, SEC_START, &p);
            section_count += 1;
        }

        // 9. Element Section (id = 9):
        if !self.elements.is_empty() {
            let mut p = Vec::new();
            push_uleb128_u32(&mut p, self.elements.len() as u32);
            for elem in &self.elements {
                if elem.table_idx == 0 {
                    p.push(0x00); // active table 0, funcidx vec
                    push_const_expr(&mut p, elem.offset);
                    push_uleb128_u32(&mut p, elem.func_indices.len() as u32);
                    for &fidx in &elem.func_indices {
                        push_uleb128_u32(&mut p, fidx);
                    }
                } else {
                    p.push(0x02); // active explicit tableidx, elemkind 0x00, funcidx vec
                    push_uleb128_u32(&mut p, elem.table_idx);
                    push_const_expr(&mut p, elem.offset);
                    p.push(0x00);
                    push_uleb128_u32(&mut p, elem.func_indices.len() as u32);
                    for &fidx in &elem.func_indices {
                        push_uleb128_u32(&mut p, fidx);
                    }
                }
            }
            push_section(&mut out, SEC_ELEMENT, &p);
            section_count += 1;
        }

        // 12. DataCount Section (id = 12, MUST precede Code section when present):
        let has_passive_data = self.data_segments.iter().any(|s| s.active.is_none());
        if self.emit_data_count || has_passive_data {
            let mut p = Vec::new();
            push_uleb128_u32(&mut p, self.data_segments.len() as u32);
            push_section(&mut out, SEC_DATA_COUNT, &p);
            section_count += 1;
        }

        // 10. Code Section (id = 10):
        if !self.codes.is_empty() {
            let mut p = Vec::new();
            push_uleb128_u32(&mut p, self.codes.len() as u32);
            for body in &self.codes {
                let encoded = encode_func_body(body);
                push_uleb128_u32(&mut p, encoded.len() as u32);
                p.extend_from_slice(&encoded);
            }
            code_sec_idx = Some(section_count);
            push_section(&mut out, SEC_CODE, &p);
            section_count += 1;
        }

        // 11. Data Section (id = 11):
        if !self.data_segments.is_empty() {
            let mut p = Vec::new();
            push_uleb128_u32(&mut p, self.data_segments.len() as u32);
            for seg in &self.data_segments {
                match seg.active {
                    Some((0, offset)) => {
                        p.push(0x00);
                        push_const_expr(&mut p, offset);
                    }
                    Some((mem_idx, offset)) => {
                        p.push(0x02);
                        push_uleb128_u32(&mut p, mem_idx);
                        push_const_expr(&mut p, offset);
                    }
                    None => {
                        p.push(0x01);
                    }
                }
                push_uleb128_u32(&mut p, seg.bytes.len() as u32);
                p.extend_from_slice(&seg.bytes);
            }
            data_sec_idx = Some(section_count);
            push_section(&mut out, SEC_DATA, &p);
            let _ = section_count;
        }

        // Custom Section: `"linking"` (version 2):
        if let Some(ref linking) = self.linking {
            let payload = encode_linking_section(linking);
            push_custom_section(&mut out, "linking", &payload);
        }

        // Custom Section: `"reloc.CODE"`:
        if !self.code_relocs.is_empty() {
            if let Some(cidx) = code_sec_idx {
                let payload = encode_reloc_section(cidx, &self.code_relocs);
                push_custom_section(&mut out, "reloc.CODE", &payload);
            }
        }

        // Custom Section: `"reloc.DATA"`:
        if !self.data_relocs.is_empty() {
            if let Some(didx) = data_sec_idx {
                let payload = encode_reloc_section(didx, &self.data_relocs);
                push_custom_section(&mut out, "reloc.DATA", &payload);
            }
        }

        // Extra user custom sections:
        for (name, payload) in &self.custom_sections {
            push_custom_section(&mut out, name, payload);
        }

        out
    }
}

/// Converts a compiled Obsidian [`Artifact`] into a relocatable WebAssembly Object File
/// (`.wasm` / `.o` with `linking` v2 `WASM_SEGMENT_INFO` + `WASM_SYMBOL_TABLE`, plus
/// `reloc.CODE` / `reloc.DATA` custom sections).
pub fn emit_relocatable_wasm(art: &Artifact) -> Vec<u8> {
    let is_wasm64 = art.target.arch == Arch::Wasm64 || art.target.ptr_bits == 64;
    let mut m = WasmModule::new();
    let mut linking = LinkingSection::default();

    // Standard LLVM WebAssembly object file imports linear memory `("env", "__linear_memory")`:
    let mem_limits = if is_wasm64 {
        Limits::memory64(0, None)
    } else {
        Limits::new(0, None)
    };
    m.add_import_memory("env", "__linear_memory", mem_limits);

    let default_ty = m.add_type(FuncType::new(&[], &[]));

    // Map `art.symbols` index -> Wasm `linking` symbol table index:
    let mut art_sym_to_wasm_sym: Vec<Option<u32>> = vec![None; art.symbols.len()];

    // 1. Register imported external functions first (indices 0..num_imports):
    for (sidx, sym) in art.symbols.iter().enumerate() {
        if sym.kind == SymbolKind::Extern {
            let fidx = m.add_import_function("env", &sym.name, default_ty);
            let wsym_idx = linking.symbols.len() as u32;
            linking.symbols.push(WasmSymbol::Function {
                flags: WASM_SYM_UNDEFINED,
                index: fidx,
                name: None,
            });
            art_sym_to_wasm_sym[sidx] = Some(wsym_idx);
        }
    }

    // 2. Register locally defined functions from `.text` and track each function body's
    //    starting byte offset inside the serialized `Code` section payload for `reloc.CODE`:
    let mut defined_fn_sidxs: Vec<usize> = Vec::new();
    let mut fn_body_payload_starts: Vec<(u32, u32, u32)> = Vec::new(); // (art_text_off, art_text_len, code_payload_off)

    for (sidx, sym) in art.symbols.iter().enumerate() {
        if sym.kind == SymbolKind::Function && sym.section == Some(SectionId::Text) {
            defined_fn_sidxs.push(sidx);
        }
    }
    defined_fn_sidxs.sort_by_key(|&i| art.symbols[i].offset);

    // Pre-encode bodies to compute exact `Code` section payload offsets (past vec count + each body's size LEB):
    let mut code_count_buf = Vec::new();
    push_uleb128_u32(&mut code_count_buf, defined_fn_sidxs.len() as u32);
    let mut code_payload_cursor = code_count_buf.len() as u32;

    for &sidx in &defined_fn_sidxs {
        let sym = &art.symbols[sidx];
        let start = sym.offset as usize;
        let end = ((sym.offset + sym.size) as usize).min(art.text.len());
        let slice = if start <= end && start < art.text.len() {
            &art.text[start..end]
        } else {
            &[]
        };

        let body = if slice.is_empty() {
            FuncBody::new(&[], &[])
        } else if slice.last() == Some(&OP_END) {
            // Check whether `slice` is already a full Wasm body (`locals_count || ... || 0x0B`)
            // or raw instruction bytes ending in `0x0B`; wrap cleanly as 0-locals body if raw.
            FuncBody::raw(slice.to_vec())
        } else {
            FuncBody::new(&[], slice)
        };
        let encoded = encode_func_body(&body);
        let mut size_leb = Vec::new();
        push_uleb128_u32(&mut size_leb, encoded.len() as u32);
        let body_start_in_code = code_payload_cursor + (size_leb.len() as u32);
        let raw_prefix = if body.raw_encoded { 0 } else { 1 }; // 1 byte for `0x00` locals count
        fn_body_payload_starts.push((sym.offset, sym.size, body_start_in_code + raw_prefix));
        code_payload_cursor = body_start_in_code + (encoded.len() as u32);

        let fidx = m.add_function(default_ty, body);
        let mut flags: u32 = 0;
        if sym.linkage == Linkage::Local {
            flags |= WASM_SYM_BINDING_LOCAL;
        } else if sym.linkage == Linkage::Export {
            flags |= WASM_SYM_EXPORTED;
        }
        if sym.used {
            flags |= WASM_SYM_NO_STRIP;
        }
        let wsym_idx = linking.symbols.len() as u32;
        linking.symbols.push(WasmSymbol::Function {
            flags,
            index: fidx,
            name: Some(sym.name.clone()),
        });
        art_sym_to_wasm_sym[sidx] = Some(wsym_idx);
    }

    // 3. Emit `.rodata`, `.data`, and `.bss` as active `Data` segments + `WASM_SEGMENT_INFO`:
    let mut data_count: u32 = 0;
    if !art.rodata.is_empty() {
        data_count += 1;
    }
    if !art.data.is_empty() {
        data_count += 1;
    }
    if art.bss_size > 0 {
        data_count += 1;
    }
    let mut data_count_buf = Vec::new();
    push_uleb128_u32(&mut data_count_buf, data_count);
    let mut data_payload_cursor = data_count_buf.len() as u32;

    let mut rodata_seg_idx: Option<(u32, u32)> = None; // (seg_idx, data_bytes_off_in_payload)
    let mut data_seg_idx: Option<(u32, u32)> = None;
    let mut bss_seg_idx: Option<(u32, u32)> = None;
    let mut mem_cursor: i64 = 0;

    let make_data_seg = |offset: i64, bytes: Vec<u8>| {
        if is_wasm64 {
            DataSegment::active_mem0_i64(offset, bytes)
        } else {
            DataSegment::active_mem0(offset as i32, bytes)
        }
    };

    if !art.rodata.is_empty() {
        let seg = make_data_seg(mem_cursor, art.rodata.clone());
        let header_len = active_data_seg_header_len(&seg);
        let bytes_off = data_payload_cursor + header_len;
        data_payload_cursor = bytes_off + (art.rodata.len() as u32);
        let idx = m.add_data_segment(seg);
        linking.segments.push(WasmSegmentInfo {
            name: String::from(".rodata"),
            p2align: 3,
            flags: 0,
        });
        rodata_seg_idx = Some((idx, bytes_off));
        mem_cursor = ((mem_cursor + art.rodata.len() as i64) + 7) & !7;
    }

    if !art.data.is_empty() {
        let seg = make_data_seg(mem_cursor, art.data.clone());
        let header_len = active_data_seg_header_len(&seg);
        let bytes_off = data_payload_cursor + header_len;
        data_payload_cursor = bytes_off + (art.data.len() as u32);
        let idx = m.add_data_segment(seg);
        linking.segments.push(WasmSegmentInfo {
            name: String::from(".data"),
            p2align: 3,
            flags: 0,
        });
        data_seg_idx = Some((idx, bytes_off));
        mem_cursor = ((mem_cursor + art.data.len() as i64) + 7) & !7;
    }

    if art.bss_size > 0 {
        let bss_bytes = vec![0u8; art.bss_size as usize];
        let seg = make_data_seg(mem_cursor, bss_bytes);
        let header_len = active_data_seg_header_len(&seg);
        let bytes_off = data_payload_cursor + header_len;
        let _ = bytes_off + (art.bss_size as u32);
        let idx = m.add_data_segment(seg);
        linking.segments.push(WasmSegmentInfo {
            name: String::from(".bss"),
            p2align: 3,
            flags: 0,
        });
        bss_seg_idx = Some((idx, bytes_off));
    }

    // 4. Register defined data symbols in `WASM_SYMBOL_TABLE`:
    for (sidx, sym) in art.symbols.iter().enumerate() {
        if sym.kind == SymbolKind::Data {
            let seg_opt = match sym.section {
                Some(SectionId::Rodata) => rodata_seg_idx.map(|(i, _)| i),
                Some(SectionId::Data) => data_seg_idx.map(|(i, _)| i),
                Some(SectionId::Bss) => bss_seg_idx.map(|(i, _)| i),
                _ => None,
            };
            if let Some(seg_idx) = seg_opt {
                let mut flags: u32 = 0;
                if sym.linkage == Linkage::Local {
                    flags |= WASM_SYM_BINDING_LOCAL;
                } else if sym.linkage == Linkage::Export {
                    flags |= WASM_SYM_EXPORTED;
                }
                if sym.used {
                    flags |= WASM_SYM_NO_STRIP;
                }
                let wsym_idx = linking.symbols.len() as u32;
                linking.symbols.push(WasmSymbol::Data {
                    flags,
                    name: sym.name.clone(),
                    defined: Some((seg_idx, sym.offset, sym.size)),
                });
                art_sym_to_wasm_sym[sidx] = Some(wsym_idx);
            }
        }
    }

    // 5. Translate `art.relocs` into `reloc.CODE` and `reloc.DATA`:
    for rel in &art.relocs {
        let Some(wsym_idx) = art_sym_to_wasm_sym[rel.sym.index()] else {
            continue;
        };
        let target_is_fn = matches!(
            art.symbols[rel.sym.index()].kind,
            SymbolKind::Function | SymbolKind::Extern
        );
        let in_code = rel.section == SectionId::Text;
        let wkind = match (in_code, target_is_fn, is_wasm64) {
            (true, true, _) => WasmRelocType::FunctionIndexLeb,
            (true, false, true) => WasmRelocType::MemoryAddrSleb64,
            (true, false, false) => WasmRelocType::MemoryAddrSleb,
            (false, true, _) => WasmRelocType::TableIndexI32,
            (false, false, true) => WasmRelocType::MemoryAddrI64,
            (false, false, false) => WasmRelocType::MemoryAddrI32,
        };
        match rel.section {
            SectionId::Text => {
                if let Some(&(fn_off, _, payload_start)) = fn_body_payload_starts
                    .iter()
                    .find(|&&(off, sz, _)| rel.offset >= off && rel.offset < off + sz.max(1))
                {
                    let code_off = payload_start + (rel.offset - fn_off);
                    m.code_relocs.push(WasmReloc {
                        kind: wkind,
                        offset: code_off,
                        index: wsym_idx,
                        addend: rel.addend as i32,
                    });
                }
            }
            SectionId::Rodata => {
                if let Some((_, bytes_off)) = rodata_seg_idx {
                    m.data_relocs.push(WasmReloc {
                        kind: wkind,
                        offset: bytes_off + rel.offset,
                        index: wsym_idx,
                        addend: rel.addend as i32,
                    });
                }
            }
            SectionId::Data => {
                if let Some((_, bytes_off)) = data_seg_idx {
                    m.data_relocs.push(WasmReloc {
                        kind: wkind,
                        offset: bytes_off + rel.offset,
                        index: wsym_idx,
                        addend: rel.addend as i32,
                    });
                }
            }
            SectionId::Bss => {
                if let Some((_, bytes_off)) = bss_seg_idx {
                    m.data_relocs.push(WasmReloc {
                        kind: wkind,
                        offset: bytes_off + rel.offset,
                        index: wsym_idx,
                        addend: rel.addend as i32,
                    });
                }
            }
            _ => {}
        }
    }

    if !linking.symbols.is_empty() || !linking.segments.is_empty() {
        m.linking = Some(linking);
    }

    m.encode()
}

fn active_data_seg_header_len(seg: &DataSegment) -> u32 {
    let mut hdr = Vec::new();
    match seg.active {
        Some((0, offset)) => {
            hdr.push(0x00);
            push_const_expr(&mut hdr, offset);
        }
        Some((mem_idx, offset)) => {
            hdr.push(0x02);
            push_uleb128_u32(&mut hdr, mem_idx);
            push_const_expr(&mut hdr, offset);
        }
        None => {
            hdr.push(0x01);
        }
    }
    push_uleb128_u32(&mut hdr, seg.bytes.len() as u32);
    hdr.len() as u32
}
