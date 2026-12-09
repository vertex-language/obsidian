//! The bitcode writer: module format version 2, no abbreviations beyond the two the format
//! requires, records laid out as LLVM's own writer lays them out.

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use crate::bitstream::{chars, signed, AbbrevOp, Writer};
use crate::model::*;

const WRAPPER_MAGIC: u32 = 0x0B17_C0DE;

// Block IDs.
const MODULE_BLOCK: u64 = 8;
const PARAMATTR_BLOCK: u64 = 9;
const PARAMATTR_GROUP_BLOCK: u64 = 10;
const CONSTANTS_BLOCK: u64 = 11;
const FUNCTION_BLOCK: u64 = 12;
const IDENTIFICATION_BLOCK: u64 = 13;
const VALUE_SYMTAB_BLOCK: u64 = 14;
const METADATA_BLOCK: u64 = 15;
const TYPE_BLOCK: u64 = 17;
const OPERAND_BUNDLE_TAGS_BLOCK: u64 = 21;
const METADATA_KIND_BLOCK: u64 = 22;
const STRTAB_BLOCK: u64 = 23;
const SYNC_SCOPE_NAMES_BLOCK: u64 = 26;

// Record codes.
const IDENT_STRING: u64 = 1;
const IDENT_EPOCH: u64 = 2;
const MOD_VERSION: u64 = 1;
const MOD_TRIPLE: u64 = 2;
const MOD_DATALAYOUT: u64 = 3;
const MOD_GLOBALVAR: u64 = 7;
const MOD_FUNCTION: u64 = 8;
const MOD_VSTOFFSET: u64 = 13;
const PARAMATTR_ENTRY: u64 = 2;
const PARAMATTR_GRP_ENTRY: u64 = 3;
const TYPE_NUMENTRY: u64 = 1;
const TYPE_VOID: u64 = 2;
const TYPE_FLOAT: u64 = 3;
const TYPE_DOUBLE: u64 = 4;
const TYPE_OPAQUE: u64 = 6;
const TYPE_INTEGER: u64 = 7;
const TYPE_POINTER: u64 = 8;
const TYPE_HALF: u64 = 10;
const TYPE_ARRAY: u64 = 11;
const TYPE_VECTOR: u64 = 12;
const TYPE_STRUCT_ANON: u64 = 18;
const TYPE_STRUCT_NAME: u64 = 19;
const TYPE_STRUCT_NAMED: u64 = 20;
const TYPE_FUNCTION: u64 = 21;
const TYPE_BFLOAT: u64 = 23;
const CST_SETTYPE: u64 = 1;
const CST_NULL: u64 = 2;
const CST_UNDEF: u64 = 3;
const CST_INTEGER: u64 = 4;
const CST_FLOAT: u64 = 6;
const CST_AGGREGATE: u64 = 7;
const MD_STRING_OLD: u64 = 1;
const MD_VALUE: u64 = 2;
const MD_NODE: u64 = 3;
const MD_NAME: u64 = 4;
const MD_NAMED_NODE: u64 = 10;
const MD_KIND: u64 = 6;
const FN_DECLAREBLOCKS: u64 = 1;
const FN_BINOP: u64 = 2;
const FN_CAST: u64 = 3;
const FN_EXTRACTELT: u64 = 6;
const FN_INSERTELT: u64 = 7;
const FN_SHUFFLEVEC: u64 = 8;
const FN_RET: u64 = 10;
const FN_BR: u64 = 11;
const FN_SWITCH: u64 = 12;
const FN_UNREACHABLE: u64 = 15;
const FN_PHI: u64 = 16;
const FN_ALLOCA: u64 = 19;
const FN_LOAD: u64 = 20;
const FN_EXTRACTVAL: u64 = 26;
const FN_INSERTVAL: u64 = 27;
const FN_CMP2: u64 = 28;
const FN_VSELECT: u64 = 29;
const FN_CALL: u64 = 34;
const FN_GEP: u64 = 43;
const FN_STORE: u64 = 44;
const FN_UNOP: u64 = 56;
const VST_ENTRY: u64 = 1;
const VST_BBENTRY: u64 = 2;
const VST_FNENTRY: u64 = 3;
const STRTAB_BLOB: u64 = 1;
const BUNDLE_TAG: u64 = 1;
const SYNC_SCOPE_NAME: u64 = 1;

/// The tables LLVM writes into every module, as Apple's toolchain writes them.
const METADATA_KINDS: &[&str] = &[
    "dbg", "tbaa", "prof", "fpmath", "range", "tbaa.struct", "invariant.load", "alias.scope",
    "noalias", "nontemporal", "llvm.mem.parallel_loop_access", "nonnull", "dereferenceable",
    "dereferenceable_or_null", "make.implicit", "unpredictable", "invariant.group", "align",
    "llvm.loop", "type", "section_prefix", "absolute_symbol", "associated", "callees", "irr_loop",
    "llvm.access.group", "callback", "llvm.preserve.access.index", "vcall_visibility", "noundef",
    "annotation",
];
const BUNDLE_TAGS: &[&str] = &[
    "deopt", "funclet", "gc-transition", "cfguardtarget", "preallocated", "gc-live",
    "clang.arc.attachedcall", "ptrauth",
];
const SYNC_SCOPES: &[&str] = &["singlethread", ""];

/// All of the fast-math flags: reassoc, nnan, ninf, nsz, arcp, contract, afn.
const FAST_FLAGS: u64 = 0xFE;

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

fn log2_align(a: u32) -> u64 {
    if a == 0 {
        return 0;
    }
    u64::from(a.next_power_of_two().trailing_zeros()) + 1
}

struct Encoder {
    m: Module,
    w: Writer,
    /// Bitcode type IDs, in collection order.
    types: Vec<TypeId>,
    type_ids: BTreeMap<TypeId, u64>,
    /// Constants in collection order, and their value IDs once numbered.
    consts: Vec<ConstId>,
    const_ids: BTreeMap<ConstId, u64>,
    n_module: u64,
    strtab: Vec<u8>,
    attr_sets: Vec<Vec<Attr>>,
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
        if let ConstKind::Aggregate(elems) = &k.kind {
            for &el in elems {
                self.add_const(el);
            }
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
                        let s = self.m.sig(inst.callee.expect("call without a callee"));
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

    fn shuffle_mask(&mut self, mask: &[i32]) -> ConstId {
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

    fn type_id(&self, t: TypeId) -> u64 {
        *self.type_ids.get(&t).unwrap_or_else(|| panic!("bitcode: type {:?} was not collected", self.m.type_of(t)))
    }

    fn const_id(&self, c: ConstId) -> u64 {
        self.const_ids[&c]
    }

    fn module_value_id(&self, v: Value) -> Option<u64> {
        match v {
            Value::Global(g) => Some(u64::from(g.0)),
            Value::Func(f) => Some(self.m.globals.len() as u64 + u64::from(f.0)),
            Value::Const(c) => Some(self.const_id(c)),
            _ => None,
        }
    }

    fn name(&mut self, s: &str) -> (u64, u64) {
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

    fn fixed_table(&mut self, block: u64, code: u64, names: &[&str], numbered: bool) {
        self.w.enter(block, 3);
        for (i, n) in names.iter().enumerate() {
            let mut ops: Vec<u64> = Vec::new();
            if numbered {
                ops.push(i as u64);
            }
            ops.extend(chars(n));
            self.w.record(code, &ops);
        }
        self.w.exit();
    }

    fn attributes(&mut self) {
        if self.attr_sets.is_empty() {
            return;
        }
        self.w.enter(PARAMATTR_GROUP_BLOCK, 3);
        for (i, set) in self.attr_sets.clone().iter().enumerate() {
            let mut ops = vec![i as u64 + 1, 0xFFFF_FFFF];
            for a in set {
                ops.push(0);
                ops.push(a.code());
            }
            self.w.record(PARAMATTR_GRP_ENTRY, &ops);
        }
        self.w.exit();
        self.w.enter(PARAMATTR_BLOCK, 3);
        for i in 0..self.attr_sets.len() {
            self.w.record(PARAMATTR_ENTRY, &[i as u64 + 1]);
        }
        self.w.exit();
    }

    fn type_table(&mut self) {
        self.w.enter(TYPE_BLOCK, 4);
        self.w.record(TYPE_NUMENTRY, &[self.types.len() as u64]);
        for t in self.types.clone() {
            match self.m.type_of(t).clone() {
                Type::Void => self.w.record(TYPE_VOID, &[]),
                Type::Int(b) => self.w.record(TYPE_INTEGER, &[u64::from(b)]),
                Type::Half => self.w.record(TYPE_HALF, &[]),
                Type::BFloat => self.w.record(TYPE_BFLOAT, &[]),
                Type::Float => self.w.record(TYPE_FLOAT, &[]),
                Type::Double => self.w.record(TYPE_DOUBLE, &[]),
                Type::Ptr { elem, space } => {
                    let e = self.type_id(elem);
                    self.w.record(TYPE_POINTER, &[e, u64::from(space)]);
                }
                Type::Vector { n, elem } => {
                    let e = self.type_id(elem);
                    self.w.record(TYPE_VECTOR, &[u64::from(n), e]);
                }
                Type::Array { n, elem } => {
                    let e = self.type_id(elem);
                    self.w.record(TYPE_ARRAY, &[n, e]);
                }
                Type::Struct { name, fields, opaque } => {
                    let mut ops = vec![0]; // not packed
                    ops.extend(fields.iter().map(|&f| self.type_id(f)));
                    match name {
                        None => self.w.record(TYPE_STRUCT_ANON, &ops),
                        Some(name) => {
                            let n: Vec<u64> = chars(&name).collect();
                            self.w.record(TYPE_STRUCT_NAME, &n);
                            if opaque {
                                self.w.record(TYPE_OPAQUE, &[0]);
                            } else {
                                self.w.record(TYPE_STRUCT_NAMED, &ops);
                            }
                        }
                    }
                }
                Type::Func { ret, params } => {
                    let mut ops = vec![0, self.type_id(ret)]; // not vararg
                    ops.extend(params.iter().map(|&p| self.type_id(p)));
                    self.w.record(TYPE_FUNCTION, &ops);
                }
            }
        }
        self.w.exit();
    }

    fn globals(&mut self) {
        for g in self.m.globals.clone() {
            let (off, size) = self.name(&g.name);
            let mut flags = (1u64 << 1) | (u64::from(g.space) << 2); // explicit type, address space
            if g.constant {
                flags |= 1;
            }
            let init = g.init.map_or(0, |c| self.const_id(c) + 1);
            let linkage = if g.internal { 3 } else { 0 };
            let elem = self.type_id(g.elem);
            self.w.record(MOD_GLOBALVAR, &[off, size, elem, flags, init, linkage, log2_align(g.align), 0]);
        }
    }

    fn function_records(&mut self) {
        for fi in 0..self.m.funcs.len() {
            let name = self.m.funcs[fi].name.clone();
            let (off, size) = self.name(&name);
            let proto = u64::from(self.m.funcs[fi].is_declaration());
            let attrs = sorted_attrs(&self.m.funcs[fi].attrs);
            let attr_index = if attrs.is_empty() {
                0
            } else {
                self.attr_sets.iter().position(|s| *s == attrs).unwrap() as u64 + 1
            };
            let sig = self.m.sig(FuncId(fi as u32));
            let sig = self.type_id(sig);
            // [strtab offset, size, type, cc, isproto, linkage, paramattrs, alignment, section,
            //  visibility, gc, unnamed_addr, prologue, dllstorage, comdat, prefix, personality, dso_local]
            self.w.record(
                MOD_FUNCTION,
                &[off, size, sig, 0, proto, 0, attr_index, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            );
        }
    }

    fn constants(&mut self) {
        if self.consts.is_empty() {
            return;
        }
        self.w.enter(CONSTANTS_BLOCK, 4);
        let mut cur = u64::MAX;
        for c in self.consts.clone() {
            let k = self.m.const_of(c).clone();
            let t = self.type_id(k.ty);
            if t != cur {
                self.w.record(CST_SETTYPE, &[t]);
                cur = t;
            }
            match k.kind {
                ConstKind::Undef => self.w.record(CST_UNDEF, &[]),
                ConstKind::Zero => self.w.record(CST_NULL, &[]),
                ConstKind::Int(_) => {
                    let v = self.m.const_signed(c);
                    self.w.record(CST_INTEGER, &[signed(v)]);
                }
                ConstKind::Float(bits) => self.w.record(CST_FLOAT, &[bits]),
                ConstKind::Aggregate(elems) => {
                    let ids: Vec<u64> = elems.iter().map(|&e| self.const_id(e)).collect();
                    self.w.record(CST_AGGREGATE, &ids);
                }
            }
        }
        self.w.exit();
    }

    /// Strings first, then values, then nodes after their operands, then the named metadata.
    /// A node's operands are its operands' IDs plus one.
    fn metadata(&mut self) {
        let named = self.m.named_md.clone();
        let mut strs: Vec<&str> = Vec::new();
        let mut str_id: BTreeMap<&str, u64> = BTreeMap::new();
        let mut vals: Vec<Value> = Vec::new();
        let mut val_id: BTreeMap<(TypeId, u64), u64> = BTreeMap::new();
        let mut order: Vec<&MdNode> = Vec::new();
        let mut seen: BTreeMap<&MdNode, ()> = BTreeMap::new();

        fn walk<'a>(
            e: &mut Encoder,
            n: &'a MdNode,
            strs: &mut Vec<&'a str>,
            str_id: &mut BTreeMap<&'a str, u64>,
            vals: &mut Vec<Value>,
            val_id: &mut BTreeMap<(TypeId, u64), u64>,
            order: &mut Vec<&'a MdNode>,
            seen: &mut BTreeMap<&'a MdNode, ()>,
        ) {
            if seen.insert(n, ()).is_some() {
                return;
            }
            for op in &n.ops {
                match op {
                    Md::Str(s) => {
                        if !str_id.contains_key(s.as_str()) {
                            str_id.insert(s.as_str(), strs.len() as u64);
                            strs.push(s.as_str());
                        }
                    }
                    Md::Val(v) => {
                        let k = (e.m.value_type(None, *v), e.module_value_id(*v).expect("metadata names a local value"));
                        if !val_id.contains_key(&k) {
                            val_id.insert(k, vals.len() as u64);
                            vals.push(*v);
                        }
                    }
                    Md::Node(c) => walk(e, c, strs, str_id, vals, val_id, order, seen),
                }
            }
            order.push(n);
        }
        for nm in &named {
            for n in &nm.nodes {
                walk(self, n, &mut strs, &mut str_id, &mut vals, &mut val_id, &mut order, &mut seen);
            }
        }
        let base = (strs.len() + vals.len()) as u64;
        let node_id: BTreeMap<&MdNode, u64> = order.iter().enumerate().map(|(k, n)| (*n, base + k as u64)).collect();

        self.w.enter(METADATA_BLOCK, 4);
        for s in &strs {
            let c: Vec<u64> = chars(s).collect();
            self.w.record(MD_STRING_OLD, &c);
        }
        for &v in &vals {
            let t = self.m.value_type(None, v);
            let t = self.type_id(t);
            let id = self.module_value_id(v).unwrap();
            self.w.record(MD_VALUE, &[t, id]);
        }
        for n in &order {
            let mut ops = Vec::with_capacity(n.ops.len());
            for op in &n.ops {
                ops.push(match op {
                    Md::Str(s) => str_id[s.as_str()] + 1,
                    Md::Val(v) => {
                        let k = (self.m.value_type(None, *v), self.module_value_id(*v).unwrap());
                        strs.len() as u64 + val_id[&k] + 1
                    }
                    Md::Node(c) => node_id[c] + 1,
                });
            }
            self.w.record(MD_NODE, &ops);
        }
        for nm in &named {
            let name: Vec<u64> = chars(&nm.name).collect();
            self.w.record(MD_NAME, &name);
            let ids: Vec<u64> = nm.nodes.iter().map(|n| node_id[n]).collect();
            self.w.record(MD_NAMED_NODE, &ids);
        }
        self.w.exit();
    }

    // ---- function bodies -----------------------------------------------------------

    fn function(&mut self, fid: FuncId) {
        let f = self.m.funcs[fid.0 as usize].clone();
        let mut ids: BTreeMap<Value, u64> = BTreeMap::new();
        let mut n = self.n_module;
        for i in 0..f.params.len() {
            ids.insert(Value::Param(i as u32), n);
            n += 1;
        }
        for b in &f.blocks {
            for &id in &b.insts {
                if !self.m.is_void(f.insts[id.0 as usize].ty) {
                    ids.insert(Value::Inst(id), n);
                    n += 1;
                }
            }
        }
        let mut s = FnState { ids, next: self.n_module + f.params.len() as u64, fid };

        self.w.enter(FUNCTION_BLOCK, 4);
        self.w.record(FN_DECLAREBLOCKS, &[f.blocks.len() as u64]);
        for b in &f.blocks {
            for &id in &b.insts {
                let inst = &f.insts[id.0 as usize];
                self.inst(&mut s, inst);
                if !self.m.is_void(inst.ty) {
                    s.next += 1;
                }
            }
        }

        // Local names: parameters, named instructions, blocks.
        self.w.enter(VALUE_SYMTAB_BLOCK, 4);
        for (i, p) in f.params.iter().enumerate() {
            if let Some(name) = &p.name {
                let mut ops = vec![s.ids[&Value::Param(i as u32)]];
                ops.extend(chars(name));
                self.w.record(VST_ENTRY, &ops);
            }
        }
        for b in &f.blocks {
            for &id in &b.insts {
                if let Some(name) = &f.insts[id.0 as usize].name {
                    let mut ops = vec![s.ids[&Value::Inst(id)]];
                    ops.extend(chars(name));
                    self.w.record(VST_ENTRY, &ops);
                }
            }
        }
        for (i, b) in f.blocks.iter().enumerate() {
            let mut ops = vec![i as u64];
            ops.extend(chars(&b.name));
            self.w.record(VST_BBENTRY, &ops);
        }
        self.w.exit();
        self.w.exit();
    }

    fn id(&self, s: &FnState, v: Value) -> u64 {
        if let Some(id) = self.module_value_id(v) {
            return id;
        }
        *s.ids.get(&v).unwrap_or_else(|| panic!("bitcode: {v:?} is not in the function"))
    }

    /// An operand as the distance back from the current instruction, wrapping for forward
    /// references as LLVM's 32-bit arithmetic does.
    fn rel(&self, s: &FnState, v: Value) -> u64 {
        u64::from((s.next as u32).wrapping_sub(self.id(s, v) as u32))
    }

    /// `rel`, followed by the type for a forward reference.
    fn rel_type(&mut self, s: &FnState, v: Value, out: &mut Vec<u64>) {
        out.push(self.rel(s, v));
        if self.id(s, v) >= s.next {
            let t = self.m.value_type(Some(s.fid), v);
            out.push(self.type_id(t));
        }
    }

    fn inst(&mut self, s: &mut FnState, inst: &Inst) {
        let mut ops: Vec<u64> = Vec::new();
        let flags = if inst.fast { FAST_FLAGS } else { 0 };
        let op = inst.op;
        if op.is_binary() {
            self.rel_type(s, inst.ops[0], &mut ops);
            ops.push(self.rel(s, inst.ops[1]));
            ops.push(op.binop_code());
            if flags != 0 {
                ops.push(flags);
            }
            self.w.record(FN_BINOP, &ops);
            return;
        }
        if op.is_cast() {
            self.rel_type(s, inst.ops[0], &mut ops);
            ops.push(self.type_id(inst.ty));
            ops.push(op.cast_code());
            self.w.record(FN_CAST, &ops);
            return;
        }
        match op {
            Op::FNeg => {
                self.rel_type(s, inst.ops[0], &mut ops);
                ops.push(0);
                if flags != 0 {
                    ops.push(flags);
                }
                self.w.record(FN_UNOP, &ops);
            }
            Op::ICmp | Op::FCmp => {
                self.rel_type(s, inst.ops[0], &mut ops);
                ops.push(self.rel(s, inst.ops[1]));
                ops.push(inst.pred.expect("compare without a predicate") as u64);
                if flags != 0 {
                    ops.push(flags);
                }
                self.w.record(FN_CMP2, &ops);
            }
            Op::Select => {
                self.rel_type(s, inst.ops[1], &mut ops);
                ops.push(self.rel(s, inst.ops[2]));
                self.rel_type(s, inst.ops[0], &mut ops);
                self.w.record(FN_VSELECT, &ops);
            }
            Op::Alloca => {
                let i32t = self.m.int(32);
                let Value::Const(one) = self.m.const_i32(1) else { unreachable!() };
                let rec = [
                    self.type_id(inst.elem.expect("alloca without a type")),
                    self.type_id(i32t),
                    self.const_id(one),
                    log2_align(inst.align) | (1 << 6),
                ];
                self.w.record(FN_ALLOCA, &rec);
            }
            Op::Load => {
                self.rel_type(s, inst.ops[0], &mut ops);
                ops.push(self.type_id(inst.ty));
                ops.push(log2_align(inst.align));
                ops.push(0);
                self.w.record(FN_LOAD, &ops);
            }
            Op::Store => {
                // ops: [value, pointer]; the record wants the pointer first.
                self.rel_type(s, inst.ops[1], &mut ops);
                self.rel_type(s, inst.ops[0], &mut ops);
                ops.push(log2_align(inst.align));
                ops.push(0);
                self.w.record(FN_STORE, &ops);
            }
            Op::Gep => {
                ops.push(u64::from(inst.inbounds));
                ops.push(self.type_id(inst.elem.expect("getelementptr without a type")));
                for &v in &inst.ops {
                    self.rel_type(s, v, &mut ops);
                }
                self.w.record(FN_GEP, &ops);
            }
            Op::ExtractElement => {
                self.rel_type(s, inst.ops[0], &mut ops);
                self.rel_type(s, inst.ops[1], &mut ops);
                self.w.record(FN_EXTRACTELT, &ops);
            }
            Op::InsertElement => {
                self.rel_type(s, inst.ops[0], &mut ops);
                ops.push(self.rel(s, inst.ops[1]));
                self.rel_type(s, inst.ops[2], &mut ops);
                self.w.record(FN_INSERTELT, &ops);
            }
            Op::ShuffleVector => {
                self.rel_type(s, inst.ops[0], &mut ops);
                ops.push(self.rel(s, inst.ops[1]));
                let mask = self.shuffle_mask(&inst.indices);
                ops.push(self.rel(s, Value::Const(mask)));
                self.w.record(FN_SHUFFLEVEC, &ops);
            }
            Op::ExtractValue => {
                self.rel_type(s, inst.ops[0], &mut ops);
                ops.extend(inst.indices.iter().map(|&i| i as u64));
                self.w.record(FN_EXTRACTVAL, &ops);
            }
            Op::InsertValue => {
                self.rel_type(s, inst.ops[0], &mut ops);
                self.rel_type(s, inst.ops[1], &mut ops);
                ops.extend(inst.indices.iter().map(|&i| i as u64));
                self.w.record(FN_INSERTVAL, &ops);
            }
            Op::Call => {
                let callee = inst.callee.expect("call without a callee");
                let mut cc = 1u64 << 15; // explicit function type
                if flags != 0 {
                    cc |= 1 << 17;
                }
                ops.push(0);
                ops.push(cc);
                if flags != 0 {
                    ops.push(flags);
                }
                let sig = self.m.sig(callee);
                ops.push(self.type_id(sig));
                ops.push(self.rel(s, Value::Func(callee)));
                for &a in &inst.ops {
                    ops.push(self.rel(s, a));
                }
                self.w.record(FN_CALL, &ops);
            }
            Op::Phi => {
                ops.push(self.type_id(inst.ty));
                for (i, &v) in inst.ops.iter().enumerate() {
                    let d = s.next as i64 - self.id(s, v) as i64;
                    ops.push(signed(d));
                    ops.push(u64::from(inst.blocks[i].0));
                }
                self.w.record(FN_PHI, &ops);
            }
            Op::Br => self.w.record(FN_BR, &[u64::from(inst.blocks[0].0)]),
            Op::CondBr => {
                let c = self.rel(s, inst.ops[0]);
                self.w.record(FN_BR, &[u64::from(inst.blocks[0].0), u64::from(inst.blocks[1].0), c]);
            }
            Op::Switch => {
                let t = self.m.value_type(Some(s.fid), inst.ops[0]);
                ops.push(self.type_id(t));
                ops.push(self.rel(s, inst.ops[0]));
                ops.push(u64::from(inst.blocks[0].0));
                for (i, &c) in inst.ops[1..].iter().enumerate() {
                    ops.push(self.id(s, c));
                    ops.push(u64::from(inst.blocks[i + 1].0));
                }
                self.w.record(FN_SWITCH, &ops);
            }
            Op::Ret => {
                if let Some(&v) = inst.ops.first() {
                    self.rel_type(s, v, &mut ops);
                }
                self.w.record(FN_RET, &ops);
            }
            Op::Unreachable => self.w.record(FN_UNREACHABLE, &[]),
            _ => unreachable!("binary and cast ops are handled above"),
        }
    }
}

struct FnState {
    ids: BTreeMap<Value, u64>,
    next: u64,
    fid: FuncId,
}

fn sorted_attrs(attrs: &[Attr]) -> Vec<Attr> {
    let mut v = attrs.to_vec();
    v.sort_by_key(|a| a.code());
    v.dedup();
    v
}
