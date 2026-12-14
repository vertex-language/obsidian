//! Memory, atomic, call, control-flow, and multi-result instruction lowering for AIR.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use obsidian_ir as ir;
use obsidian_ir::{AtomicRmwOp, LoadExtKind, MemOrder, Opcode, SymKind};
use obsidian_llvm_bc::{self as bc, Inst, Op, Pred, Value};

use crate::spaces::{self, DEVICE, GROUP, THREAD};
use crate::AirError;
use super::builtins::Builtin;
use super::{Fx, ATOMIC, MEMCPY, MEMSET};

impl Fx<'_, '_> {
    pub(super) fn inst_mem_ctl(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), AirError> {
        use Opcode as O;
        let a0 = ir::Value(node.args[0]);
        match node.op {
            O::Load | O::LoadExt => {
                let p = self.val(a0)?;
                let p = self.offset_ptr(p, node.aux16);
                let align = node.explicit_align();
                let x = if node.op == O::LoadExt {
                    let kind = match node.subop {
                        0 => LoadExtKind::U8,
                        1 => LoadExtKind::S8,
                        2 => LoadExtKind::U16,
                        3 => LoadExtKind::S16,
                        4 => LoadExtKind::U32,
                        _ => LoadExtKind::S32,
                    };
                    let (bits, signed) = match kind {
                        LoadExtKind::U8 => (8, false),
                        LoadExtKind::S8 => (8, true),
                        LoadExtKind::U16 => (16, false),
                        LoadExtKind::S16 => (16, true),
                        LoadExtKind::U32 => (32, false),
                        LoadExtKind::S32 => (32, true),
                    };
                    let nt = self.int(bits);
                    let n = self.load_aligned(p, nt, align);
                    let to = self.ty(node.ty, DEVICE)?;
                    if nt == to { n } else { self.cast(if signed { Op::SExt } else { Op::ZExt }, to, n) }
                } else if node.ty == ir::Type::I1 {
                    let i8t = self.int(8);
                    let b = self.load_aligned(p, i8t, align);
                    let i1 = self.int(1);
                    self.cast(Op::Trunc, i1, b)
                } else if node.ty == ir::Type::Ptr {
                    let s = self.space(v);
                    let ty = self.ty(ir::Type::Ptr, s)?;
                    self.load_aligned(p, ty, align)
                } else if node.ty == ir::Type::Handle {
                    let ty = self.node_ty(v)?;
                    self.load_aligned(p, ty, align)
                } else {
                    let ty = self.ty(node.ty, DEVICE)?;
                    self.load_aligned(p, ty, align)
                };
                self.def(v, x);
            }
            O::Store => {
                let p = self.val(a0)?;
                let p = self.offset_ptr(p, node.aux16);
                let align = node.explicit_align();
                let mut x = self.rhs(node)?;
                if node.ty == ir::Type::I1 {
                    let i8t = self.int(8);
                    x = self.cast(Op::ZExt, i8t, x);
                }
                self.store_aligned(p, x, align);
            }
            O::MemCopy | O::MemFill => {
                let dst = self.val(a0)?;
                let len = if node.has_inline_imm1() {
                    let i64t = self.int(64);
                    self.cx.m.const_int(i64t, i64::from(node.aux16 as u16))
                } else {
                    let l = self.val(self.func.aux_value(&node))?;
                    let i64t = self.int(64);
                    let lt = self.vty(l);
                    if lt == i64t { l } else { self.cast(Op::ZExt, i64t, l) }
                };
                let no = self.cx.m.const_bool(false);
                let void = self.void();
                let ds = self.space(a0);
                if node.op == O::MemCopy {
                    if let Some(mat_ty) = self.handle_tys[a0.index()].or(self.handle_tys[node.args[1] as usize]) {
                        let src = self.val(ir::Value(node.args[1]))?;
                        let loaded = self.load_aligned(src, mat_ty, Some(4));
                        self.store_aligned(dst, loaded, Some(4));
                        return Ok(());
                    }
                    let src = self.val(ir::Value(node.args[1]))?;
                    let ss = self.space(ir::Value(node.args[1]));
                    let kind = if node.subop == 1 { "memmove" } else { "memcpy" };
                    let name = format!("llvm.{kind}.p{ds}i8.p{ss}i8.i64");
                    self.call(&name, void, vec![dst, src, len, no], MEMCPY);
                } else {
                    let b = self.val(ir::Value(node.args[1]))?;
                    let i8t = self.int(8);
                    let bt = self.vty(b);
                    let b = if bt == i8t { b } else { self.cast(Op::Trunc, i8t, b) };
                    let name = format!("llvm.memset.p{ds}i8.i64");
                    self.call(&name, void, vec![dst, b, len, no], MEMSET);
                }
            }
            O::AtomicLoad | O::AtomicStore | O::AtomicRmw | O::AtomicCas => self.atomic(v, node)?,
            O::MemFence => {
                // `atomic_thread_fence` exists from MSL 3.2 (macOS 15, AIR 2.7).
                if self.cx.air < (2, 7) {
                    return Err(self.err("mem.fence needs macOS 15 or later on AIR (atomic_thread_fence is MSL 3.2)"));
                }
                let order = if node.subop == MemOrder::Relaxed as u8 { 0 } else { 5 };
                let (f, o, s) = (self.i32c(3), self.i32c(order), self.i32c(2));
                let void = self.void();
                self.call("air.atomic.fence", void, vec![f, o, s], ATOMIC);
            }
            O::Call => {
                let sym = node.args[0] as usize;
                let (callee, nret, extra_builtins) = match self.cx.ir.symbols[sym].1 {
                    SymKind::Function(ci) => {
                        if self.cx.ir.functions[ci].attrs.kernel.is_some() {
                            return Err(self.err("a kernel cannot be called"));
                        }
                        let c = self.cx.funcs[ci].ok_or_else(|| self.err("callee not lowered"))?;
                        let bl: Vec<Builtin> = self.cx.builtins.list(ci).collect();
                        (c, self.cx.ir.functions[ci].return_types.len(), bl)
                    }
                    SymKind::ExternFn(ei) => {
                        let caller = self.func.name.clone();
                        let c = self.cx.declare_extern(ei, &caller)?;
                        (c, self.cx.ir.extern_fns[ei].returns.len(), Vec::new())
                    }
                    _ => {
                        return Err(self.err(format!("call to @{}, which is not a function", self.cx.ir.symbols[sym].0)));
                    }
                };
                let mut args = Vec::new();
                for &a in &self.func.value_lists[node.args[1] as usize] {
                    args.push(self.val(a)?);
                }
                for b in extra_builtins {
                    let bv = *self.builtin_vals.get(&b).ok_or_else(|| self.err("a callee's builtin is missing"))?;
                    args.push(bv);
                }
                let ret = self.cx.m.func(callee).ret;
                let mut i = Inst::new(Op::Call, ret, args);
                i.callee = Some(callee);
                let x = self.push(i);
                if nret > 1 {
                    let fields = match self.cx.m.type_of(ret).clone() {
                        bc::Type::Struct { fields, .. } => fields,
                        _ => unreachable!("multi-value callee must return a struct"),
                    };
                    for (k, fty) in fields.into_iter().enumerate() {
                        let mut ev = Inst::new(Op::ExtractValue, fty, vec![x]);
                        ev.indices = vec![k as i32];
                        let part = self.push(ev);
                        self.def(ir::Value(v.0 + k as u32), part);
                    }
                } else if node.ty != ir::Type::Void {
                    self.def(v, x);
                }
            }
            O::TailCall => {
                // A GPU has no stack frames to reuse: an ordinary call, then return its value.
                let sym = node.args[0] as usize;
                let (callee, extra_builtins) = match self.cx.ir.symbols[sym].1 {
                    SymKind::Function(ci) => {
                        if self.cx.ir.functions[ci].attrs.kernel.is_some() {
                            return Err(self.err("a kernel cannot be called"));
                        }
                        let c = self.cx.funcs[ci].ok_or_else(|| self.err("callee not lowered"))?;
                        let bl: Vec<Builtin> = self.cx.builtins.list(ci).collect();
                        (c, bl)
                    }
                    SymKind::ExternFn(ei) => {
                        let caller = self.func.name.clone();
                        let c = self.cx.declare_extern(ei, &caller)?;
                        (c, Vec::new())
                    }
                    _ => {
                        return Err(self.err(format!("tail call to @{}, which is not a function", self.cx.ir.symbols[sym].0)));
                    }
                };
                let mut args = Vec::new();
                for &a in &self.func.value_lists[node.args[1] as usize] {
                    args.push(self.val(a)?);
                }
                for b in extra_builtins {
                    let bv = *self.builtin_vals.get(&b).ok_or_else(|| self.err("a callee's builtin is missing"))?;
                    args.push(bv);
                }
                let ret = self.cx.m.func(callee).ret;
                let mut i = Inst::new(Op::Call, ret, args);
                i.callee = Some(callee);
                let x = self.push(i);
                let void = self.void();
                let ops = if ret == void { Vec::new() } else { vec![x] };
                self.push(Inst::new(Op::Ret, void, ops));
            }
            O::CallIndirect | O::TailCallIndirect => {
                let raw_callee = self.val(a0)?;
                let ir_args = self.func.value_lists[node.args[1] as usize].clone();
                let mut args = Vec::with_capacity(ir_args.len());
                let mut arg_tys = Vec::with_capacity(ir_args.len());
                for a in ir_args {
                    let av = self.val(a)?;
                    arg_tys.push(self.vty(av));
                    args.push(av);
                }
                // Count ResultProj nodes following this CallIndirect for multi-value returns.
                let mut ret_tys = Vec::new();
                if node.op == O::TailCallIndirect {
                    // Tail call shares the enclosing function's return type.
                } else if node.ty != ir::Type::Void {
                    ret_tys.push(self.node_ty(v)?);
                    let mut idx = v.index() + 1;
                    while idx < self.func.insts.len()
                        && self.func.insts[idx].op == Opcode::ResultProj
                        && self.func.insts[idx].args[0] == v.0
                    {
                        ret_tys.push(self.node_ty(ir::Value(idx as u32))?);
                        idx += 1;
                    }
                }
                let ret = if node.op == O::TailCallIndirect {
                    self.f.ret
                } else {
                    match ret_tys.as_slice() {
                        [] => self.void(),
                        [t] => *t,
                        many => self.cx.m.struct_type(None, many.to_vec(), false),
                    }
                };
                let sig = self.cx.m.func_type(ret, arg_tys);
                let callee_ptr = if self.cx.m.opaque_pointers {
                    raw_callee
                } else {
                    let fn_ptr_ty = self.cx.m.ptr(sig, THREAD);
                    if self.vty(raw_callee) == fn_ptr_ty {
                        raw_callee
                    } else {
                        self.cast(Op::Bitcast, fn_ptr_ty, raw_callee)
                    }
                };
                let mut ops = Vec::with_capacity(1 + args.len());
                ops.push(callee_ptr);
                ops.extend(args);
                let mut i = Inst::new(Op::Call, ret, ops);
                i.elem = Some(sig);
                let x = self.push(i);
                if node.op == O::TailCallIndirect {
                    let void = self.void();
                    let rops = if ret == void { Vec::new() } else { vec![x] };
                    self.push(Inst::new(Op::Ret, void, rops));
                } else if ret_tys.len() > 1 {
                    for (k, fty) in ret_tys.into_iter().enumerate() {
                        let mut ev = Inst::new(Op::ExtractValue, fty, vec![x]);
                        ev.indices = vec![k as i32];
                        let part = self.push(ev);
                        self.def(ir::Value(v.0 + k as u32), part);
                    }
                } else if node.ty != ir::Type::Void {
                    self.def(v, x);
                }
            }
            O::Br => {
                let target = node.args[0] as usize;
                let args = self.func.value_lists[node.args[1] as usize].clone();
                let dest = self.edge(target, &args, &mut Vec::new())?;
                let void = self.void();
                let mut br = Inst::new(Op::Br, void, Vec::new());
                br.blocks = vec![dest];
                self.push(br);
            }
            O::BrIf => {
                let c = self.val(a0)?;
                let t = self.func.br_if_targets[node.args[1] as usize].clone();
                let mut seen = Vec::new();
                let td = self.edge(t.then_bb.index(), &t.then_args, &mut seen)?;
                let ed = self.edge(t.else_bb.index(), &t.else_args, &mut seen)?;
                let void = self.void();
                let mut br = Inst::new(Op::CondBr, void, vec![c]);
                br.blocks = vec![td, ed];
                self.push(br);
            }
            O::BrTable => {
                let x = self.val(a0)?;
                let t = self.func.br_tables[node.args[1] as usize].clone();
                let xt = self.vty(x);
                let mut ops = vec![x];
                let mut blocks = vec![self.edge(t.default_bb.index(), &[], &mut Vec::new())?];
                for &(val, bb) in &t.cases {
                    ops.push(self.cx.m.const_int(xt, val as i64));
                    blocks.push(self.edge(bb.index(), &[], &mut Vec::new())?);
                }
                let void = self.void();
                let mut sw = Inst::new(Op::Switch, void, ops);
                sw.blocks = blocks;
                self.push(sw);
            }
            O::Ret => {
                let vals = self.func.value_lists[node.args[0] as usize].clone();
                let void = self.void();
                let ret_ty = self.f.ret;
                let ops = match vals.as_slice() {
                    [] => Vec::new(),
                    [r] => {
                        let rv = self.val(*r)?;
                        let rv = if self.vty(rv) == ret_ty { rv } else { self.cast(Op::Bitcast, ret_ty, rv) };
                        vec![rv]
                    }
                    many => {
                        let fields = match self.cx.m.type_of(ret_ty).clone() {
                            bc::Type::Struct { fields, .. } => fields,
                            _ => Vec::new(),
                        };
                        let mut agg = self.cx.m.undef(ret_ty);
                        for (k, &r) in many.iter().enumerate() {
                            let mut rv = self.val(r)?;
                            if let Some(&fty) = fields.get(k) {
                                if self.vty(rv) != fty {
                                    rv = self.cast(Op::Bitcast, fty, rv);
                                }
                            }
                            let mut iv = Inst::new(Op::InsertValue, ret_ty, vec![agg, rv]);
                            iv.indices = vec![k as i32];
                            agg = self.push(iv);
                        }
                        vec![agg]
                    }
                };
                self.push(Inst::new(Op::Ret, void, ops));
            }
            O::Trap => {
                // A GPU cannot trap. In a kernel/shader (or an explicit thread exit), return
                // cleanly so preceding stores to an error record aren't treated as UB; elsewhere
                // it is unreachable.
                let void = self.void();
                if self.kernel || node.subop == obsidian_ir::TrapReason::ThreadExit as u8 {
                    let rt = self.f.ret;
                    let rops = if rt == void { Vec::new() } else { vec![self.cx.m.zero(rt)] };
                    self.push(Inst::new(Op::Ret, void, rops));
                } else {
                    self.push(Inst::new(Op::Unreachable, void, Vec::new()));
                }
            }
            O::Gpu => self.gpu(v, node)?,
            O::TargetIntrinsic => self.target_intrinsic(v, node)?,
            other => return Err(self.err(format!("`{}` is not supported on AIR yet", other.op_name()))),
        }
        Ok(())
    }

    /// Adds `inst` to the entry block, after the allocas already there and before the code.

    pub(super) fn two_results(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), AirError> {
        use Opcode as O;
        let t = node.ty;
        let bits = u32::from(t.fixed_bits().unwrap_or(32));
        if t == ir::Type::I1 || !t.is_int() {
            return Err(self.err(format!("`{}` on {t:?}", node.op.op_name())));
        }
        let ty = self.ty(t, DEVICE)?;
        let a = self.val(ir::Value(node.args[0]))?;
        let b = self.rhs(node)?;
        let (x, y) = match node.op {
            O::AddCarry | O::SubBorrow => {
                // The carry (borrow) out of either step: a ± b, then ± (carry_in & 1).
                let cin = self.val(self.func.aux_value(&node))?;
                let cin = self.fit_int(cin, ty);
                let one = self.int_const(t, 1)?;
                let cin = self.bin(Op::And, ty, cin, one);
                if node.op == O::AddCarry {
                    let s1 = self.bin(Op::Add, ty, a, b);
                    let c1 = self.icmp(Pred::Ult, s1, a);
                    let s = self.bin(Op::Add, ty, s1, cin);
                    let c2 = self.icmp(Pred::Ult, s, s1);
                    let i1 = self.int(1);
                    (s, self.bin(Op::Or, i1, c1, c2))
                } else {
                    let d1 = self.bin(Op::Sub, ty, a, b);
                    let b1 = self.icmp(Pred::Ult, a, b);
                    let d = self.bin(Op::Sub, ty, d1, cin);
                    let b2 = self.icmp(Pred::Ult, d1, cin);
                    let i1 = self.int(1);
                    (d, self.bin(Op::Or, i1, b1, b2))
                }
            }
            O::DivRemS => (self.bin(Op::SDiv, ty, a, b), self.bin(Op::SRem, ty, a, b)),
            O::DivRemU => (self.bin(Op::UDiv, ty, a, b), self.bin(Op::URem, ty, a, b)),
            O::AddOvfU => {
                let s = self.bin(Op::Add, ty, a, b);
                (s, self.icmp(Pred::Ult, s, a))
            }
            O::SubOvfU => {
                let s = self.bin(Op::Sub, ty, a, b);
                (s, self.icmp(Pred::Ult, a, b))
            }
            O::AddOvfS | O::SubOvfS => {
                // Overflow iff the sign of the result is wrong: ((a ^ s) & (b ^ s)) < 0 for
                // add, ((a ^ b) & (a ^ s)) < 0 for sub.
                let add = node.op == O::AddOvfS;
                let s = self.bin(if add { Op::Add } else { Op::Sub }, ty, a, b);
                let (p, q) = if add {
                    (self.bin(Op::Xor, ty, a, s), self.bin(Op::Xor, ty, b, s))
                } else {
                    (self.bin(Op::Xor, ty, a, b), self.bin(Op::Xor, ty, a, s))
                };
                let z = self.bin(Op::And, ty, p, q);
                let zero = self.int_const(t, 0)?;
                (s, self.icmp(Pred::Slt, z, zero))
            }
            _ if bits == 64 => {
                // No 128-bit type: the high half from 32-bit halves,
                // a = ah·2³² + al, b = bh·2³² + bl (Hacker's Delight 8-2).
                let signed = matches!(node.op, O::MulWideS | O::MulOvfS);
                let mask = self.int_const(t, 0xFFFF_FFFF)?;
                let k32 = self.int_const(t, 32)?;
                let (al, ah) = (self.bin(Op::And, ty, a, mask), self.bin(Op::LShr, ty, a, k32));
                let (bl, bh) = (self.bin(Op::And, ty, b, mask), self.bin(Op::LShr, ty, b, k32));
                let t0 = self.bin(Op::Mul, ty, al, bl);
                let k0 = self.bin(Op::LShr, ty, t0, k32);
                let t1 = self.bin(Op::Mul, ty, ah, bl);
                let t1 = self.bin(Op::Add, ty, t1, k0);
                let w1 = self.bin(Op::And, ty, t1, mask);
                let w2 = self.bin(Op::LShr, ty, t1, k32);
                let t2 = self.bin(Op::Mul, ty, al, bh);
                let t2 = self.bin(Op::Add, ty, t2, w1);
                let k2 = self.bin(Op::LShr, ty, t2, k32);
                let hh = self.bin(Op::Mul, ty, ah, bh);
                let hi = self.bin(Op::Add, ty, hh, w2);
                let mut hi = self.bin(Op::Add, ty, hi, k2);
                let lo = self.bin(Op::Mul, ty, a, b);
                let k63 = self.int_const(t, 63)?;
                if signed {
                    // The signed high half: subtract b where a < 0, and a where b < 0.
                    let sa = self.bin(Op::AShr, ty, a, k63);
                    let sb = self.bin(Op::AShr, ty, b, k63);
                    let ca = self.bin(Op::And, ty, sa, b);
                    let cb = self.bin(Op::And, ty, sb, a);
                    hi = self.bin(Op::Sub, ty, hi, ca);
                    hi = self.bin(Op::Sub, ty, hi, cb);
                }
                match node.op {
                    O::MulWideS | O::MulWideU => (lo, hi),
                    // Overflow iff the high half isn't the low half's sign (zero, unsigned).
                    _ => {
                        let want = if signed { self.bin(Op::AShr, ty, lo, k63) } else { self.int_const(t, 0)? };
                        (lo, self.icmp(Pred::Ne, hi, want))
                    }
                }
            }
            _ => {
                // Multiply in twice the width.
                let wide_t = match bits {
                    8 => ir::Type::I16,
                    16 => ir::Type::I32,
                    32 => ir::Type::I64,
                    _ => return Err(self.err(format!("`{}` on {t:?} is not supported on AIR yet", node.op.op_name()))),
                };
                let signed = matches!(node.op, O::MulWideS | O::MulOvfS);
                let wide = self.ty(wide_t, DEVICE)?;
                let ext = if signed { Op::SExt } else { Op::ZExt };
                let (wa, wb) = (self.cast(ext, wide, a), self.cast(ext, wide, b));
                let p = self.bin(Op::Mul, wide, wa, wb);
                let lo = self.cast(Op::Trunc, ty, p);
                let sh = self.int_const(wide_t, i64::from(bits))?;
                let hi_w = self.bin(if signed { Op::AShr } else { Op::LShr }, wide, p, sh);
                let hi = self.cast(Op::Trunc, ty, hi_w);
                match node.op {
                    O::MulWideS | O::MulWideU => (lo, hi),
                    // Overflow iff the low half, extended back, is not the full product.
                    _ => {
                        let back = self.cast(ext, wide, lo);
                        (lo, self.icmp(Pred::Ne, back, p))
                    }
                }
            }
        };
        self.def(v, x);
        self.def(ir::Value(v.0 + 1), y);
        Ok(())
    }

    fn atomic(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), AirError> {
        let pv = ir::Value(node.args[0]);
        let (space_name, scope) = match self.space(pv) {
            DEVICE => ("global", 2),
            GROUP => ("local", 1),
            s => return Err(self.err(format!("atomics on {} memory; AIR atomics are on device or group memory", spaces::space_name(s)))),
        };
        let ty = self.ty(node.ty, DEVICE)?;
        let i32t = self.int(32);
        let i64t = self.int(64);
        let f32t = self.cx.m.float();
        let is_i64_minmax = ty == i64t
            && node.op == Opcode::AtomicRmw
            && self.space(pv) == DEVICE
            && matches!(node.subop & 0x0F, 9 | 10); // MaxU | MinU
        if is_i64_minmax {
            if self.cx.air < (2, 6) {
                return Err(self.err("64-bit atomic min/max needs macOS 14 / MSL 3.1 or later (AIR 2.6+, Apple9+)"));
            }
            let x = self.val(ir::Value(node.args[1]))?;
            let p = self.val(pv)?;
            let p = self.typed_ptr(p, i64t);
            let (zero, sc, vol) = (self.i32c(0), self.i32c(2), self.cx.m.const_bool(true));
            let op_name = if (node.subop & 0x0F) == 9 { "max" } else { "min" };
            let void = self.void();
            self.call(&format!("air.atomic.global.{op_name}.u.i64"), void, vec![p, x, zero, sc, vol], ATOMIC);
            // Metal's 64-bit atomic min/max returns void (no fetch); yield 0 for the IR result.
            let z = self.cx.m.const_int(i64t, 0);
            self.def(v, z);
            return Ok(());
        }
        if ty != i32t && !(ty == f32t && node.op != Opcode::AtomicCas) {
            return Err(self.err("AIR atomics are on i32 (and f32 for load, store, xchg, add, sub; i64 min_u/max_u on device memory)"));
        }
        let suf = self.type_suffix(ty)?;
        let p = self.val(pv)?;
        let p = self.typed_ptr(p, ty);
        let (zero, sc, vol) = (self.i32c(0), self.i32c(scope), self.cx.m.const_bool(true));
        match node.op {
            Opcode::AtomicLoad => {
                let x = self.call(&format!("air.atomic.{space_name}.load.{suf}"), ty, vec![p, zero, sc, vol], ATOMIC);
                self.def(v, x);
            }
            Opcode::AtomicStore => {
                let x = self.rhs(node)?;
                let void = self.void();
                self.call(&format!("air.atomic.{space_name}.store.{suf}"), void, vec![p, x, zero, sc, vol], ATOMIC);
            }
            Opcode::AtomicRmw => {
                let x = self.val(ir::Value(node.args[1]))?;
                let op = match node.subop & 0x0F {
                    0 => AtomicRmwOp::Add,
                    1 => AtomicRmwOp::Sub,
                    2 => AtomicRmwOp::And,
                    3 => AtomicRmwOp::Or,
                    4 => AtomicRmwOp::Xor,
                    5 => AtomicRmwOp::Nand,
                    6 => AtomicRmwOp::Xchg,
                    7 => AtomicRmwOp::MaxS,
                    8 => AtomicRmwOp::MinS,
                    9 => AtomicRmwOp::MaxU,
                    _ => AtomicRmwOp::MinU,
                };
                let name = match (op, ty == f32t) {
                    (AtomicRmwOp::Xchg, _) => format!("air.atomic.{space_name}.xchg.{suf}"),
                    (AtomicRmwOp::Add, true) => format!("air.atomic.{space_name}.add.f32"),
                    (AtomicRmwOp::Sub, true) => format!("air.atomic.{space_name}.sub.f32"),
                    (_, true) => return Err(self.err("f32 atomics have add, sub and xchg")),
                    (AtomicRmwOp::Nand, _) => return Err(self.err("AIR has no atomic nand")),
                    (op, false) => {
                        let (n, s) = match op {
                            AtomicRmwOp::Add => ("add", "s"),
                            AtomicRmwOp::Sub => ("sub", "s"),
                            AtomicRmwOp::And => ("and", "s"),
                            AtomicRmwOp::Or => ("or", "s"),
                            AtomicRmwOp::Xor => ("xor", "s"),
                            AtomicRmwOp::MaxS => ("max", "s"),
                            AtomicRmwOp::MinS => ("min", "s"),
                            AtomicRmwOp::MaxU => ("max", "u"),
                            _ => ("min", "u"),
                        };
                        format!("air.atomic.{space_name}.{n}.{s}.{suf}")
                    }
                };
                let x = self.call(&name, ty, vec![p, x, zero, sc, vol], ATOMIC);
                self.def(v, x);
            }
            _ => {
                // compare-exchange: `expected` goes through thread memory.
                let expected = self.val(ir::Value(node.args[1]))?;
                let desired = self.val(self.func.aux_value(&node))?;
                let pt = self.cx.m.ptr(i32t, THREAD);
                let mut a = Inst::new(Op::Alloca, pt, Vec::new());
                a.elem = Some(i32t);
                a.align = 4;
                let slot = Value::Inst(self.entry_inst(a));
                let void = self.void();
                let mut st = Inst::new(Op::Store, void, vec![expected, slot]);
                st.align = 4;
                self.push(st);
                let old = self.call(
                    &format!("air.atomic.{space_name}.cmpxchg.weak.{suf}"),
                    ty,
                    vec![p, slot, desired, zero, zero, sc, vol],
                    ATOMIC,
                );
                let ok = self.icmp(Pred::Eq, old, expected);
                self.def(v, old);
                self.def(ir::Value(v.0 + 1), ok);
            }
        }
        Ok(())
    }

}
