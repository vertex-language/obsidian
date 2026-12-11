//! Binary `.obsbc` bitcode encoder (`encode_bitcode`).

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

use crate::bitcode::{BITCODE_MAGIC, BITCODE_VERSION};
use crate::func::Function;
use crate::meta::{ParamAttr, SourceLoc, SymAttrs};
use crate::module::{DataReloc, Module, SymKind};
use crate::node::{AsmOperand, AsmRegSpec, Value};
use crate::types::Type;

struct Writer {
    buf: Vec<u8>,
    strings: Vec<String>,
    str_map: BTreeMap<String, u32>,
}

impl Writer {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(1024),
            strings: Vec::new(),
            str_map: BTreeMap::new(),
        }
    }

    fn intern(&mut self, s: &str) -> u32 {
        if let Some(&id) = self.str_map.get(s) {
            return id;
        }
        let id = self.strings.len() as u32;
        let owned = String::from(s);
        self.str_map.insert(owned.clone(), id);
        self.strings.push(owned);
        id
    }

    #[inline]
    fn write_u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    #[inline]
    fn write_u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn write_u64_le(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn write_uvarint(&mut self, mut v: u64) {
        loop {
            let mut byte = (v & 0x7F) as u8;
            v >>= 7;
            if v != 0 {
                byte |= 0x80;
            }
            self.buf.push(byte);
            if v == 0 {
                break;
            }
        }
    }

    #[inline]
    fn write_svarint(&mut self, v: i64) {
        let zigzag = ((v << 1) ^ (v >> 63)) as u64;
        self.write_uvarint(zigzag);
    }

    fn write_str(&mut self, s: &str) {
        let id = self.intern(s);
        self.write_uvarint(id as u64);
    }

    fn write_opt_str(&mut self, s: Option<&str>) {
        match s {
            None => self.write_u8(0),
            Some(text) => {
                self.write_u8(1);
                self.write_str(text);
            }
        }
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        self.write_uvarint(bytes.len() as u64);
        self.buf.extend_from_slice(bytes);
    }

    fn write_relocs(&mut self, relocs: &[DataReloc]) {
        self.write_uvarint(relocs.len() as u64);
        for r in relocs {
            self.write_uvarint(r.offset as u64);
            self.write_uvarint(r.sym.0 as u64);
            self.write_svarint(r.addend);
        }
    }

    fn write_sym_attrs(&mut self, attrs: &SymAttrs) {
        self.write_uvarint(attrs.align as u64);
        self.write_u8(attrs.visibility as u8);
        self.write_u8(u8::from(attrs.used));
        self.write_opt_str(attrs.section.as_deref());
        self.write_u8(attrs.space as u8);
        match attrs.fn_const {
            None => self.write_u8(0),
            Some((idx, ty)) => {
                self.write_u8(1);
                self.write_uvarint(u64::from(idx));
                self.write_u8(ty as u8);
            }
        }
    }

    fn write_param_attrs(&mut self, attrs: &[ParamAttr]) {
        self.write_uvarint(attrs.len() as u64);
        for a in attrs {
            self.write_u8(a.ext as u8);
            self.write_uvarint(a.byval_size as u64);
            self.write_uvarint(a.byval_align as u64);
        }
    }

    fn write_types(&mut self, tys: &[Type]) {
        self.write_uvarint(tys.len() as u64);
        for &t in tys {
            self.write_u8(t as u8);
        }
    }

    fn write_values(&mut self, vals: &[Value]) {
        self.write_uvarint(vals.len() as u64);
        for &v in vals {
            self.write_uvarint(v.0 as u64);
        }
    }

    fn write_asm_reg(&mut self, spec: &AsmRegSpec) {
        match spec {
            AsmRegSpec::Reg => self.write_u8(0),
            AsmRegSpec::VecReg => self.write_u8(1),
            AsmRegSpec::Explicit(name) => {
                self.write_u8(2);
                self.write_str(name);
            }
        }
    }

    fn finish(self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.buf.len() + self.strings.len() * 16 + 16);
        out.extend_from_slice(&BITCODE_MAGIC);
        out.extend_from_slice(&BITCODE_VERSION.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // flags

        // Emit string table header + payload:
        let mut st_hdr = Writer::new();
        st_hdr.write_uvarint(self.strings.len() as u64);
        for s in &self.strings {
            st_hdr.write_bytes(s.as_bytes());
        }
        out.extend_from_slice(&st_hdr.buf);
        out.extend_from_slice(&self.buf);
        out
    }
}

/// Encodes an [`ir::Module`](Module) into compact `#![no_std]` binary `.obsbc` bitcode.
pub fn encode_bitcode(module: &Module) -> Vec<u8> {
    let mut w = Writer::new();

    // 1. Module name & Target:
    w.write_str(&module.name);
    w.write_u8(module.target.arch as u8);
    w.write_u8(module.target.os as u8);
    w.write_u8(module.target.abi as u8);
    w.write_u8(module.target.endian as u8);
    w.write_u8(module.target.ptr_bits);
    w.write_u8(module.target.obj_format as u8);
    w.write_uvarint(module.target.features);
    w.write_u8(module.target.tls_model as u8);
    w.write_u8(module.target.os_version.0);
    w.write_u8(module.target.os_version.1);
    w.write_uvarint(u64::from(module.target.gpu));

    // 2. Source files & module-level global_asm:
    w.write_uvarint(module.source_files.len() as u64);
    for f in &module.source_files {
        w.write_str(f);
    }
    w.write_uvarint(module.global_asm.len() as u64);
    for asm in &module.global_asm {
        w.write_str(asm);
    }

    // 3. Consts:
    w.write_uvarint(module.consts.len() as u64);
    for c in &module.consts {
        w.write_str(&c.name);
        w.write_bytes(&c.bytes);
        w.write_relocs(&c.relocs);
        w.write_sym_attrs(&c.attrs);
    }

    // 4. Globals:
    w.write_uvarint(module.globals.len() as u64);
    for g in &module.globals {
        w.write_str(&g.name);
        w.write_u8(g.ty as u8);
        w.write_uvarint(g.init_bits);
        w.write_bytes(&g.bytes);
        w.write_relocs(&g.relocs);
        w.write_u8(g.linkage as u8);
        w.write_u8(u8::from(g.is_readonly));
        w.write_sym_attrs(&g.attrs);
    }

    // 5. TLS vars:
    w.write_uvarint(module.tls_vars.len() as u64);
    for t in &module.tls_vars {
        w.write_str(&t.name);
        w.write_u8(t.ty as u8);
        w.write_uvarint(t.init_bits);
        w.write_bytes(&t.bytes);
        w.write_relocs(&t.relocs);
        w.write_u8(t.linkage as u8);
        w.write_sym_attrs(&t.attrs);
    }

    // 6. Extern functions:
    w.write_uvarint(module.extern_fns.len() as u64);
    for ef in &module.extern_fns {
        w.write_str(&ef.name);
        w.write_u8(ef.call_conv as u8);
        w.write_types(&ef.params);
        w.write_types(&ef.returns);
        w.write_u8(u8::from(ef.is_variadic));
        w.write_param_attrs(&ef.param_attrs);
        w.write_u8(ef.ret_ext as u8);
    }

    // 7. Functions:
    w.write_uvarint(module.functions.len() as u64);
    for func in &module.functions {
        encode_function(&mut w, func);
    }

    // 8. Symbol table:
    w.write_uvarint(module.symbols.len() as u64);
    for (name, kind) in &module.symbols {
        w.write_str(name);
        match *kind {
            SymKind::Const(i) => {
                w.write_u8(0);
                w.write_uvarint(i as u64);
            }
            SymKind::Global(i) => {
                w.write_u8(1);
                w.write_uvarint(i as u64);
            }
            SymKind::Tls(i) => {
                w.write_u8(2);
                w.write_uvarint(i as u64);
            }
            SymKind::ExternFn(i) => {
                w.write_u8(3);
                w.write_uvarint(i as u64);
            }
            SymKind::Function(i) => {
                w.write_u8(4);
                w.write_uvarint(i as u64);
            }
        }
    }

    w.finish()
}

fn encode_function(w: &mut Writer, func: &Function) {
    w.write_str(&func.name);
    w.write_u8(func.linkage as u8);
    w.write_u8(func.call_conv as u8);

    // FnAttrs:
    w.write_u8(func.attrs.inline as u8);
    w.write_u8(func.attrs.opt as u8);
    w.write_u8(func.attrs.visibility as u8);
    let bool_bits: u8 = u8::from(func.attrs.cold)
        | (u8::from(func.attrs.noreturn) << 1)
        | (u8::from(func.attrs.no_prologue) << 2)
        | (u8::from(func.attrs.variadic) << 3)
        | (u8::from(func.attrs.visible) << 4);
    w.write_u8(bool_bits);
    w.write_u16(func.attrs.align);
    w.write_opt_str(func.attrs.section.as_deref());
    w.write_param_attrs(&func.attrs.param_attrs);
    w.write_u8(func.attrs.ret_ext as u8);
    match &func.attrs.kernel {
        None => w.write_u8(0),
        Some(k) => {
            w.write_u8(1);
            w.write_u8(k.stage as u8);
            w.write_uvarint(k.max_threads as u64);
            w.write_uvarint(k.params.len() as u64);
            for p in &k.params {
                w.write_u8((p.space as u8) | ((p.kind as u8) << 4));
                w.write_u8(p.elem as u8);
                w.write_u8((p.access as u8) | ((p.interp as u8) << 4));
                w.write_u16(p.loc);
            }
            w.write_uvarint(k.outputs.len() as u64);
            for o in &k.outputs {
                w.write_u8(o.kind as u8);
                w.write_u16(o.loc);
                w.write_u8(o.ty as u8);
            }
        }
    }

    w.write_types(&func.param_types);
    w.write_types(&func.return_types);

    // Instructions (compact presence-bitmask per InstNode):
    w.write_uvarint(func.insts.len() as u64);
    for node in &func.insts {
        w.write_u8(node.op as u8);
        w.write_u8(node.ty as u8);
        let mut mask = 0u8;
        if node.subop != 0 {
            mask |= 1 << 0;
        }
        if node.flags != 0 {
            mask |= 1 << 1;
        }
        if node.use_count != 0 {
            mask |= 1 << 2;
        }
        if node.aux16 != 0 {
            mask |= 1 << 3;
        }
        if node.args[0] != 0 {
            mask |= 1 << 4;
        }
        if node.args[1] != 0 {
            mask |= 1 << 5;
        }
        w.write_u8(mask);
        if node.subop != 0 {
            w.write_u8(node.subop);
        }
        if node.flags != 0 {
            w.write_u8(node.flags);
        }
        if node.use_count != 0 {
            w.write_uvarint(node.use_count as u64);
        }
        if node.aux16 != 0 {
            w.write_svarint(node.aux16 as i64);
        }
        if node.args[0] != 0 {
            w.write_uvarint(node.args[0] as u64);
        }
        if node.args[1] != 0 {
            w.write_uvarint(node.args[1] as u64);
        }
    }

    // Blocks:
    w.write_uvarint(func.blocks.len() as u64);
    for bb in &func.blocks {
        w.write_str(&bb.name);
        w.write_values(&bb.params);
        w.write_values(&bb.insts);
        w.write_u8(bb.unroll_hint);
    }
    w.write_uvarint(func.current_block.0 as u64);

    // Const pool:
    w.write_uvarint(func.const_pool.len() as u64);
    for &bits in &func.const_pool {
        w.write_u64_le(bits);
    }

    // Value lists:
    w.write_uvarint(func.value_lists.len() as u64);
    for list in &func.value_lists {
        w.write_values(list);
    }

    // BrIf targets:
    w.write_uvarint(func.br_if_targets.len() as u64);
    for t in &func.br_if_targets {
        w.write_uvarint(t.then_bb.0 as u64);
        w.write_values(&t.then_args);
        w.write_uvarint(t.else_bb.0 as u64);
        w.write_values(&t.else_args);
    }

    // BrTables:
    w.write_uvarint(func.br_tables.len() as u64);
    for tbl in &func.br_tables {
        w.write_uvarint(tbl.default_bb.0 as u64);
        w.write_uvarint(tbl.cases.len() as u64);
        for &(val, bb) in &tbl.cases {
            w.write_uvarint(val);
            w.write_uvarint(bb.0 as u64);
        }
    }

    // CallUnwinds:
    w.write_uvarint(func.call_unwinds.len() as u64);
    for u in &func.call_unwinds {
        w.write_uvarint(u.sym.0 as u64);
        match u.callee_ptr {
            None => w.write_u8(0),
            Some(ptr) => {
                w.write_u8(1);
                w.write_uvarint(ptr.0 as u64);
            }
        }
        w.write_values(&u.args);
        w.write_uvarint(u.normal_bb.0 as u64);
        w.write_values(&u.normal_args);
        w.write_uvarint(u.unwind_bb.0 as u64);
        w.write_values(&u.unwind_args);
    }

    // InlineAsms:
    w.write_uvarint(func.inline_asms.len() as u64);
    for asm in &func.inline_asms {
        w.write_str(&asm.template);
        w.write_uvarint(asm.operands.len() as u64);
        for op in &asm.operands {
            match op {
                AsmOperand::In { reg, val } => {
                    w.write_u8(0);
                    w.write_asm_reg(reg);
                    w.write_uvarint(val.0 as u64);
                }
                AsmOperand::Out { reg, ty, late } => {
                    w.write_u8(1);
                    w.write_asm_reg(reg);
                    w.write_u8(*ty as u8);
                    w.write_u8(u8::from(*late));
                }
                AsmOperand::InOut {
                    reg,
                    in_val,
                    ty,
                    late,
                } => {
                    w.write_u8(2);
                    w.write_asm_reg(reg);
                    w.write_uvarint(in_val.0 as u64);
                    w.write_u8(*ty as u8);
                    w.write_u8(u8::from(*late));
                }
                AsmOperand::Const(imm) => {
                    w.write_u8(3);
                    w.write_svarint(*imm);
                }
                AsmOperand::Sym(sym) => {
                    w.write_u8(4);
                    w.write_uvarint(sym.0 as u64);
                }
                AsmOperand::Label(bb) => {
                    w.write_u8(5);
                    w.write_uvarint(bb.0 as u64);
                }
            }
        }
        w.write_uvarint(asm.clobbers.len() as u64);
        for c in &asm.clobbers {
            w.write_str(c);
        }
        match asm.clobber_abi {
            None => w.write_u8(0),
            Some(cc) => {
                w.write_u8(1);
                w.write_u8(cc as u8);
            }
        }
        w.write_u16(asm.options);
    }

    // Source locations (delta-encoded):
    w.write_uvarint(func.locs.len() as u64);
    let mut prev = SourceLoc::NONE;
    for &loc in &func.locs {
        if loc == prev {
            w.write_u8(0);
        } else {
            w.write_u8(1);
            w.write_uvarint(loc.file_id as u64);
            w.write_uvarint(loc.line as u64);
            w.write_uvarint(loc.col as u64);
            prev = loc;
        }
    }
    w.write_uvarint(func.active_loc.file_id as u64);
    w.write_uvarint(func.active_loc.line as u64);
    w.write_uvarint(func.active_loc.col as u64);

    // Per-call-site ParamAttrs:
    w.write_uvarint(func.call_param_attrs.len() as u64);
    for (call_val, pattrs) in &func.call_param_attrs {
        w.write_uvarint(call_val.0 as u64);
        w.write_param_attrs(pattrs);
    }

    // Third operands past `aux16`'s inline range (v5):
    w.write_uvarint(func.wide_aux.len() as u64);
    for &v in &func.wide_aux {
        w.write_uvarint(v as u64);
    }
}

