//! Function body bitcode encoding (`FUNCTION_BLOCK` and instruction records).

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use crate::bitstream::{chars, signed};
use crate::model::*;
use super::*;

impl Encoder {
    pub(super) fn function(&mut self, fid: FuncId) {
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
                let mut cc = 1u64 << 15; // explicit function type
                if flags != 0 {
                    cc |= 1 << 17;
                }
                ops.push(0);
                ops.push(cc);
                if flags != 0 {
                    ops.push(flags);
                }
                if let Some(callee) = inst.callee {
                    let sig = self.m.sig(callee);
                    ops.push(self.type_id(sig));
                    ops.push(self.rel(s, Value::Func(callee)));
                    for &a in &inst.ops {
                        ops.push(self.rel(s, a));
                    }
                } else {
                    let sig = inst.elem.expect("indirect call without signature type");
                    ops.push(self.type_id(sig));
                    ops.push(self.rel(s, inst.ops[0]));
                    for &a in &inst.ops[1..] {
                        ops.push(self.rel(s, a));
                    }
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

pub(super) fn sorted_attrs(attrs: &[Attr]) -> Vec<Attr> {
    let mut v = attrs.to_vec();
    v.sort_by_key(|a| a.code());
    v.dedup();
    v
}
