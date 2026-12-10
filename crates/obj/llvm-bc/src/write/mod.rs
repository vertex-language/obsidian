//! The bitcode writer: module format version 2, split into collection, module blocks, and function encoding.

mod blocks;
mod func;

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use self::func::sorted_attrs;
use crate::bitstream::{chars, AbbrevOp, Writer};
use crate::model::*;

pub(super) const WRAPPER_MAGIC: u32 = 0x0B17_C0DE;

// Block IDs.
pub(super) const MODULE_BLOCK: u64 = 8;
pub(super) const PARAMATTR_BLOCK: u64 = 9;
pub(super) const PARAMATTR_GROUP_BLOCK: u64 = 10;
pub(super) const CONSTANTS_BLOCK: u64 = 11;
pub(super) const FUNCTION_BLOCK: u64 = 12;
pub(super) const IDENTIFICATION_BLOCK: u64 = 13;
pub(super) const VALUE_SYMTAB_BLOCK: u64 = 14;
pub(super) const METADATA_BLOCK: u64 = 15;
pub(super) const TYPE_BLOCK: u64 = 17;
pub(super) const OPERAND_BUNDLE_TAGS_BLOCK: u64 = 21;
pub(super) const METADATA_KIND_BLOCK: u64 = 22;
pub(super) const STRTAB_BLOCK: u64 = 23;
pub(super) const SYNC_SCOPE_NAMES_BLOCK: u64 = 26;

// Record codes.
pub(super) const IDENT_STRING: u64 = 1;
pub(super) const IDENT_EPOCH: u64 = 2;
pub(super) const MOD_VERSION: u64 = 1;
pub(super) const MOD_TRIPLE: u64 = 2;
pub(super) const MOD_DATALAYOUT: u64 = 3;
pub(super) const MOD_GLOBALVAR: u64 = 7;
pub(super) const MOD_FUNCTION: u64 = 8;
pub(super) const MOD_VSTOFFSET: u64 = 13;
pub(super) const PARAMATTR_ENTRY: u64 = 2;
pub(super) const PARAMATTR_GRP_ENTRY: u64 = 3;
pub(super) const TYPE_NUMENTRY: u64 = 1;
pub(super) const TYPE_VOID: u64 = 2;
pub(super) const TYPE_FLOAT: u64 = 3;
pub(super) const TYPE_DOUBLE: u64 = 4;
pub(super) const TYPE_OPAQUE: u64 = 6;
pub(super) const TYPE_INTEGER: u64 = 7;
pub(super) const TYPE_POINTER: u64 = 8;
pub(super) const TYPE_HALF: u64 = 10;
pub(super) const TYPE_ARRAY: u64 = 11;
pub(super) const TYPE_VECTOR: u64 = 12;
pub(super) const TYPE_STRUCT_ANON: u64 = 18;
pub(super) const TYPE_STRUCT_NAME: u64 = 19;
pub(super) const TYPE_STRUCT_NAMED: u64 = 20;
pub(super) const TYPE_FUNCTION: u64 = 21;
pub(super) const TYPE_BFLOAT: u64 = 23;
pub(super) const TYPE_OPAQUE_POINTER: u64 = 25;
pub(super) const CST_SETTYPE: u64 = 1;
pub(super) const CST_NULL: u64 = 2;
pub(super) const CST_UNDEF: u64 = 3;
pub(super) const CST_INTEGER: u64 = 4;
pub(super) const CST_FLOAT: u64 = 6;
pub(super) const CST_AGGREGATE: u64 = 7;
pub(super) const CST_CE_CAST: u64 = 11;
pub(super) const CST_CE_INBOUNDS_GEP: u64 = 20;
pub(super) const MD_STRING_OLD: u64 = 1;
pub(super) const MD_VALUE: u64 = 2;
pub(super) const MD_NODE: u64 = 3;
pub(super) const MD_NAME: u64 = 4;
pub(super) const MD_NAMED_NODE: u64 = 10;
pub(super) const MD_KIND: u64 = 6;
pub(super) const FN_DECLAREBLOCKS: u64 = 1;
pub(super) const FN_BINOP: u64 = 2;
pub(super) const FN_CAST: u64 = 3;
pub(super) const FN_EXTRACTELT: u64 = 6;
pub(super) const FN_INSERTELT: u64 = 7;
pub(super) const FN_SHUFFLEVEC: u64 = 8;
pub(super) const FN_RET: u64 = 10;
pub(super) const FN_BR: u64 = 11;
pub(super) const FN_SWITCH: u64 = 12;
pub(super) const FN_UNREACHABLE: u64 = 15;
pub(super) const FN_PHI: u64 = 16;
pub(super) const FN_ALLOCA: u64 = 19;
pub(super) const FN_LOAD: u64 = 20;
pub(super) const FN_EXTRACTVAL: u64 = 26;
pub(super) const FN_INSERTVAL: u64 = 27;
pub(super) const FN_CMP2: u64 = 28;
pub(super) const FN_VSELECT: u64 = 29;
pub(super) const FN_CALL: u64 = 34;
pub(super) const FN_GEP: u64 = 43;
pub(super) const FN_STORE: u64 = 44;
pub(super) const FN_UNOP: u64 = 56;
pub(super) const VST_ENTRY: u64 = 1;
pub(super) const VST_BBENTRY: u64 = 2;
pub(super) const VST_FNENTRY: u64 = 3;
pub(super) const STRTAB_BLOB: u64 = 1;
pub(super) const BUNDLE_TAG: u64 = 1;
pub(super) const SYNC_SCOPE_NAME: u64 = 1;

/// The tables LLVM writes into every module, as Apple's toolchain writes them.
pub(super) const METADATA_KINDS: &[&str] = &[
    "dbg", "tbaa", "prof", "fpmath", "range", "tbaa.struct", "invariant.load", "alias.scope",
    "noalias", "nontemporal", "llvm.mem.parallel_loop_access", "nonnull", "dereferenceable",
    "dereferenceable_or_null", "make.implicit", "unpredictable", "invariant.group", "align",
    "llvm.loop", "type", "section_prefix", "absolute_symbol", "associated", "callees", "irr_loop",
    "llvm.access.group", "callback", "llvm.preserve.access.index", "vcall_visibility", "noundef",
    "annotation",
];
pub(super) const BUNDLE_TAGS: &[&str] = &[
    "deopt", "funclet", "gc-transition", "cfguardtarget", "preallocated", "gc-live",
    "clang.arc.attachedcall", "ptrauth",
];
pub(super) const SYNC_SCOPES: &[&str] = &["singlethread", ""];

/// All of the fast-math flags: reassoc, nnan, ninf, nsz, arcp, contract, afn.
pub(super) const FAST_FLAGS: u64 = 0xFE;

/// `bitcode` in Apple's wrapper: magic, version 0, offset 20, size, CPU type -1, then zeros
/// to a multiple of 16 bytes, as LLVM's Darwin writer pads it (`air-validate` refuses an
/// unpadded file). The size is the bitcode's, without the padding.
pub fn wrap_darwin(bitcode: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(20 + bitcode.len() + 15);
    out.extend_from_slice(&WRAPPER_MAGIC.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&20u32.to_le_bytes());
    out.extend_from_slice(&(bitcode.len() as u32).to_le_bytes());
    out.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    out.extend_from_slice(bitcode);
    while out.len() % 16 != 0 {
        out.push(0);
    }
    out
}

/// `module` as bitcode (no wrapper).
pub fn write_bitcode(module: &Module) -> Vec<u8> {
    let mut e = Encoder::new(module.clone());
    e.collect();
    e.encode()
}

pub(super) fn log2_align(a: u32) -> u64 {
    if a == 0 {
        return 0;
    }
    u64::from(a.next_power_of_two().trailing_zeros()) + 1
}

pub(super) struct Encoder {
    pub(super) m: Module,
    pub(super) w: Writer,
    /// Bitcode type IDs, in collection order.
    pub(super) types: Vec<TypeId>,
    pub(super) type_ids: BTreeMap<TypeId, u64>,
    /// Constants in collection order, and their value IDs once numbered.
    pub(super) consts: Vec<ConstId>,
    pub(super) const_ids: BTreeMap<ConstId, u64>,
    pub(super) n_module: u64,
    pub(super) strtab: Vec<u8>,
    pub(super) attr_sets: Vec<Vec<Attr>>,
}

impl Encoder {
    fn new(m: Module) -> Self {
        Self {
            m,
            w: Writer::new(2),
            types: Vec::new(),
            type_ids: BTreeMap::new(),
            consts: Vec::new(),
            const_ids: BTreeMap::new(),
            n_module: 0,
            strtab: Vec::new(),
            attr_sets: Vec::new(),
        }
    }

    // ---- collection: types, values and constants, in their ID order ----------------

    fn add_type(&mut self, t: TypeId) {
        if self.type_ids.contains_key(&t) {
            return;
        }
        match self.m.type_of(t).clone() {
            Type::Struct { name: Some(_), fields, .. } => {
                // A named struct takes its ID first, so that it can refer to itself
                // through a pointer; its fields may come after it.
                self.type_ids.insert(t, self.types.len() as u64);
                self.types.push(t);
                for f in fields {
                    self.add_type(f);
                }
                return;
            }
            Type::Struct { name: None, fields, .. } => fields.into_iter().for_each(|f| self.add_type(f)),
            Type::Ptr { elem, .. } | Type::Vector { elem, .. } | Type::Array { elem, .. } => self.add_type(elem),
            Type::Func { ret, params } => {
                self.add_type(ret);
                params.into_iter().for_each(|p| self.add_type(p));
            }
            _ => {}
        }
        if !self.type_ids.contains_key(&t) {
            self.type_ids.insert(t, self.types.len() as u64);
            self.types.push(t);
        }
    }

    fn add_const(&mut self, c: ConstId) {
        if self.const_ids.contains_key(&c) {
            return;
        }
        let k = self.m.const_of(c).clone();
        self.add_type(k.ty);
        match &k.kind {
            ConstKind::Aggregate(elems) => {
                for &el in elems {
                    self.add_const(el);
                }
            }
            ConstKind::GlobalAddr { global, offset } => {
                let g = self.m.globals[global.0 as usize].clone();
                self.add_type(g.elem);
                let pt = self.m.ptr(g.elem, g.space);
                self.add_type(pt);
                let i64t = self.m.int(64);
                let z = self.m.const_int(i64t, 0);
                let o = self.m.const_int(i64t, *offset);
                self.add_value(None, z);
                self.add_value(None, o);
            }
            ConstKind::FuncAddr(fid) => {
                let sig = self.m.sig(*fid);
                self.add_type(sig);
                let psig = self.m.ptr(sig, 0);
                self.add_type(psig);
            }
            _ => {}
        }
        self.const_ids.insert(c, u64::MAX); // numbered below, once globals and functions are counted
        self.consts.push(c);
    }

    fn add_value(&mut self, f: Option<FuncId>, v: Value) {
        let t = self.m.value_type(f, v);
        self.add_type(t);
        if let Value::Const(c) = v {
            self.add_const(c);
        }
    }

    fn collect(&mut self) {
        for s in self.m.structs.clone() {
            self.add_type(s);
        }
        for gi in 0..self.m.globals.len() {
            let g = self.m.globals[gi].clone();
            self.add_type(g.elem);
            let pt = self.m.ptr(g.elem, g.space);
            self.add_type(pt);
            if let Some(init) = g.init {
                self.add_const(init);
            }
        }
        for fi in 0..self.m.funcs.len() {
            let fid = FuncId(fi as u32);
            let sig = self.m.sig(fid);
            self.add_type(sig);
            let psig = self.m.ptr(sig, 0);
            self.add_type(psig);
            let order: Vec<InstId> = self.m.funcs[fi].blocks.iter().flat_map(|b| b.insts.clone()).collect();
            for id in order {
                let inst = self.m.funcs[fi].insts[id.0 as usize].clone();
                self.add_type(inst.ty);
                if let Some(e) = inst.elem {
                    self.add_type(e);
                }
                for &op in &inst.ops {
                    self.add_value(Some(fid), op);
                }
                match inst.op {
                    Op::Alloca => {
                        let one = self.m.const_i32(1);
                        self.add_value(None, one);
                    }
                    Op::ShuffleVector => {
                        let mask = self.shuffle_mask(&inst.indices);
                        self.add_const(mask);
                    }
                    Op::Call => {
                        let s = match inst.callee {
                            Some(callee) => self.m.sig(callee),
                            None => inst.elem.expect("indirect call without signature type"),
                        };
                        self.add_type(s);
                    }
                    _ => {}
                }
            }
            let attrs = sorted_attrs(&self.m.funcs[fi].attrs);
            if !attrs.is_empty() && !self.attr_sets.contains(&attrs) {
                self.attr_sets.push(attrs);
            }
        }
        for nm in self.m.named_md.clone() {
            for n in &nm.nodes {
                self.collect_md(n);
            }
        }

        let mut id = 0u64;
        id += self.m.globals.len() as u64;
        id += self.m.funcs.len() as u64;
        for &c in &self.consts {
            self.const_ids.insert(c, id);
            id += 1;
        }
        self.n_module = id;
    }

    fn collect_md(&mut self, n: &MdNode) {
        for op in &n.ops {
            match op {
                Md::Val(v) => self.add_value(None, *v),
                Md::Node(c) => self.collect_md(c),
                Md::Str(_) => {}
            }
        }
    }

    pub(super) fn shuffle_mask(&mut self, mask: &[i32]) -> ConstId {
        let i32t = self.m.int(32);
        let elems: Vec<ConstId> = mask
            .iter()
            .map(|&i| {
                let v = if i < 0 { self.m.undef(i32t) } else { self.m.const_int(i32t, i64::from(i)) };
                let Value::Const(c) = v else { unreachable!() };
                c
            })
            .collect();
        let vt = self.m.vector(i32t, mask.len() as u32);
        self.m.aggregate(vt, elems)
    }

    pub(super) fn type_id(&self, t: TypeId) -> u64 {
        *self.type_ids.get(&t).unwrap_or_else(|| panic!("bitcode: type {:?} was not collected", self.m.type_of(t)))
    }

    pub(super) fn const_id(&self, c: ConstId) -> u64 {
        self.const_ids[&c]
    }

    pub(super) fn module_value_id(&self, v: Value) -> Option<u64> {
        match v {
            Value::Global(g) => Some(u64::from(g.0)),
            Value::Func(f) => Some(self.m.globals.len() as u64 + u64::from(f.0)),
            Value::Const(c) => Some(self.const_id(c)),
            _ => None,
        }
    }

    pub(super) fn name(&mut self, s: &str) -> (u64, u64) {
        let off = self.strtab.len() as u64;
        self.strtab.extend_from_slice(s.as_bytes());
        (off, s.len() as u64)
    }

    // ---- writing ---------------------------------------------------------------------

    fn encode(mut self) -> Vec<u8> {
        for b in [b'B', b'C'] {
            self.w.emit(u64::from(b), 8);
        }
        for n in [0x0, 0xC, 0xE, 0xD] {
            self.w.emit(n, 4);
        }
        // Offsets into the stream count 32-bit words from one word before the identification
        // block, where the magic starts: LLVM's reader subtracts one.
        let ident_start = self.w.bit_pos() - 32;

        self.w.enter(IDENTIFICATION_BLOCK, 5);
        let producer: Vec<u64> = chars(&self.m.producer).collect();
        self.w.record(IDENT_STRING, &producer);
        self.w.record(IDENT_EPOCH, &[0]);
        self.w.exit();

        self.w.enter(MODULE_BLOCK, 3);
        self.w.record(MOD_VERSION, &[2]);
        self.attributes();
        self.type_table();
        let triple: Vec<u64> = chars(&self.m.triple).collect();
        self.w.record(MOD_TRIPLE, &triple);
        let dl: Vec<u64> = chars(&self.m.datalayout).collect();
        self.w.record(MOD_DATALAYOUT, &dl);
        self.globals();
        self.function_records();
        let vst_abbrev = self.w.define(&[AbbrevOp::Literal(MOD_VSTOFFSET), AbbrevOp::Fixed(32)]);
        let vst_patch = self.w.fixed_record(vst_abbrev, &[0]);
        self.constants();
        self.fixed_table(METADATA_KIND_BLOCK, MD_KIND, METADATA_KINDS, true);
        self.metadata();
        self.fixed_table(OPERAND_BUNDLE_TAGS_BLOCK, BUNDLE_TAG, BUNDLE_TAGS, false);
        self.fixed_table(SYNC_SCOPE_NAMES_BLOCK, SYNC_SCOPE_NAME, SYNC_SCOPES, false);

        let mut offsets = Vec::new();
        for fi in 0..self.m.funcs.len() {
            if self.m.funcs[fi].is_declaration() {
                continue;
            }
            offsets.push((fi, (self.w.bit_pos() - ident_start) / 32));
            self.function(FuncId(fi as u32));
        }

        let here = ((self.w.bit_pos() - ident_start) / 32) as u32;
        self.w.patch32(vst_patch, here);
        self.w.enter(VALUE_SYMTAB_BLOCK, 4);
        for (fi, off) in offsets {
            let id = self.module_value_id(Value::Func(FuncId(fi as u32))).unwrap();
            self.w.record(VST_FNENTRY, &[id, off]);
        }
        self.w.exit();
        self.w.exit(); // module

        self.w.enter(STRTAB_BLOCK, 3);
        let blob = self.w.define(&[AbbrevOp::Literal(STRTAB_BLOB), AbbrevOp::Blob]);
        let strtab = core::mem::take(&mut self.strtab);
        self.w.blob_record(blob, &strtab);
        self.w.exit();
        self.w.finish()
    }

}
