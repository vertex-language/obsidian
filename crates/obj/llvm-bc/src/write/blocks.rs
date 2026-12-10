//! Module-level bitcode blocks: attributes, type table, globals, constants, and metadata.

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use crate::bitstream::{chars, signed};
use crate::model::*;
use super::func::sorted_attrs;
use super::*;

impl Encoder {
    pub(super) fn fixed_table(&mut self, block: u64, code: u64, names: &[&str], numbered: bool) {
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

    pub(super) fn attributes(&mut self) {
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

    pub(super) fn type_table(&mut self) {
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
                Type::OpaquePtr(space) => {
                    self.w.record(TYPE_OPAQUE_POINTER, &[u64::from(space)]);
                }
                Type::Vector { n, elem } => {
                    let e = self.type_id(elem);
                    self.w.record(TYPE_VECTOR, &[u64::from(n), e]);
                }
                Type::Array { n, elem } => {
                    let e = self.type_id(elem);
                    self.w.record(TYPE_ARRAY, &[n, e]);
                }
                Type::Struct { name, fields, opaque, packed } => {
                    let mut ops = vec![u64::from(packed)];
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

    pub(super) fn globals(&mut self) {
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

    pub(super) fn function_records(&mut self) {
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

    pub(super) fn constants(&mut self) {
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
                ConstKind::GlobalAddr { global, offset } => {
                    let g = self.m.globals[global.0 as usize].clone();
                    let pt = self.m.ptr(g.elem, g.space);
                    let i64t = self.m.int(64);
                    let Value::Const(zc) = self.m.const_int(i64t, 0) else { unreachable!() };
                    let Value::Const(oc) = self.m.const_int(i64t, offset) else { unreachable!() };
                    let rec = [
                        self.type_id(g.elem),
                        self.type_id(pt),
                        u64::from(global.0),
                        self.type_id(i64t),
                        self.const_id(zc),
                        self.type_id(i64t),
                        self.const_id(oc),
                    ];
                    self.w.record(CST_CE_INBOUNDS_GEP, &rec);
                }
                ConstKind::FuncAddr(fid) => {
                    let sig = self.m.sig(fid);
                    let psig = self.m.ptr(sig, 0);
                    let fval = self.module_value_id(Value::Func(fid)).unwrap();
                    self.w.record(CST_CE_CAST, &[Op::Bitcast.cast_code(), self.type_id(psig), fval]);
                }
            }
        }
        self.w.exit();
    }

    /// Strings first, then values, then nodes after their operands, then the named metadata.
    /// A node's operands are its operands' IDs plus one.
    pub(super) fn metadata(&mut self) {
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

}
