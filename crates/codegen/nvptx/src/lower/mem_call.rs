//! Memory loads/stores, bulk memory ops, and function calls for PTX.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::Write;

use obsidian_ir as ir;
use obsidian_ir::{MemSpace, Opcode, SymKind, Type};

use crate::PtxError;
use super::{bty, Fx, Rc, Reg};

impl Fx<'_, '_> {
    pub(super) fn addr(r: Reg, off: i64) -> String {
        if off == 0 { format!("[{r}]") } else { format!("[{r}+{off}]") }
    }

    pub(super) fn load(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), PtxError> {
        let pv = ir::Value(node.args[0]);
        let p = self.val(pv)?;
        let space = self.space(pv);
        let vol = node.is_volatile();
        let qual = format!(
            "{}{}{}",
            if vol { ".volatile" } else { "" },
            Self::ss(space),
            if space == MemSpace::Const && !vol { ".nc" } else { "" }
        );
        let a = Self::addr(p, i64::from(node.aux16));
        let t = node.ty;
        if node.op == Opcode::LoadExt {
            let ty = match node.subop {
                0 => "u8",
                1 => "s8",
                2 => "u16",
                3 => "s16",
                4 => "u32",
                _ => "s32",
            };
            let r = self.defnew(v)?;
            self.op(format!("ld{qual}.{ty} {r}, {a}"));
            return Ok(());
        }
        match t {
            Type::I1 => {
                let b = self.reg(Rc::B16);
                self.op(format!("ld{qual}.u8 {b}, {a}"));
                let pr = self.int_to_pred(&b.to_string(), Rc::B16);
                self.def(v, pr);
            }
            Type::I8 => {
                let r = self.defnew(v)?;
                self.op(format!("ld{qual}.u8 {r}, {a}"));
            }
            Type::Ptr => {
                // A pointer in memory is a generic address.
                let raw = self.reg(Rc::B64);
                self.op(format!("ld{qual}.u64 {raw}, {a}"));
                let to = self.space(v);
                let c = self.convert_ptr(raw, MemSpace::Generic, to);
                self.def(v, c);
            }
            _ => {
                let r = self.defnew(v)?;
                self.op(format!("ld{qual}.{} {r}, {a}", bty(t)));
            }
        }
        Ok(())
    }

    pub(super) fn store(&mut self, node: &ir::InstNode) -> Result<(), PtxError> {
        let pv = ir::Value(node.args[0]);
        let p = self.val(pv)?;
        let space = self.space(pv);
        let qual = format!("{}{}", if node.is_volatile() { ".volatile" } else { "" }, Self::ss(space));
        let a = Self::addr(p, i64::from(node.aux16));
        let t = node.ty;
        let vv = ir::Value(node.args[1]);
        match t {
            Type::I1 => {
                let x = if node.has_inline_imm1() {
                    (node.inline_imm1() & 1).to_string()
                } else {
                    let pr = self.val(vv)?;
                    self.pred_to_int(pr, Rc::B16, false).to_string()
                };
                self.op(format!("st{qual}.u8 {a}, {x}"));
            }
            Type::I8 => {
                let x = self.rhs(node)?;
                self.op(format!("st{qual}.u8 {a}, {x}"));
            }
            Type::Ptr => {
                let g = if node.has_inline_imm1() { node.inline_imm1().to_string() } else { self.generic(vv)?.to_string() };
                self.op(format!("st{qual}.u64 {a}, {g}"));
            }
            _ => {
                let x = self.rhs(node)?;
                self.op(format!("st{qual}.{} {a}, {x}", bty(t)));
            }
        }
        Ok(())
    }

    /// `mem.copy` / `mem.move` / `mem.fill`: unrolled when small and constant, else a loop.
    pub(super) fn bulk(&mut self, node: &ir::InstNode) -> Result<(), PtxError> {
        let dv = ir::Value(node.args[0]);
        let dst = self.val(dv)?;
        let dss = Self::ss(self.space(dv));
        let fill = node.op == Opcode::MemFill;
        let (src, sss) = if fill {
            (None, "")
        } else {
            let sv = ir::Value(node.args[1]);
            (Some(self.val(sv)?), Self::ss(self.space(sv)))
        };
        let byte = if fill {
            let bv = ir::Value(node.args[1]);
            let b = self.val(bv)?;
            let bt = self.ty_of(bv);
            Some(match bt {
                Type::I8 | Type::I16 => b,
                _ => {
                    let w = self.widen64(b, bt, false);
                    let o = self.reg(Rc::B16);
                    self.op(format!("cvt.u16.u64 {o}, {w}"));
                    o
                }
            })
        } else {
            None
        };
        let const_len = if node.has_inline_imm1() {
            Some(u64::from(node.aux16 as u16))
        } else {
            self.func.const_bits(ir::Value(node.aux16 as u16 as u32))
        };
        let tmp = self.reg(Rc::B16);
        if let Some(n) = const_len.filter(|&n| n <= 64) {
            for i in 0..n as i64 {
                if let Some(s) = src {
                    self.op(format!("ld{sss}.u8 {tmp}, {}", Self::addr(s, i)));
                    self.op(format!("st{dss}.u8 {}, {tmp}", Self::addr(dst, i)));
                } else {
                    self.op(format!("st{dss}.u8 {}, {}", Self::addr(dst, i), byte.unwrap()));
                }
            }
            return Ok(());
        }
        let len = match const_len {
            Some(n) => {
                let r = self.reg(Rc::B64);
                self.op(format!("mov.u64 {r}, {n}"));
                r
            }
            None => {
                let lv = ir::Value(node.aux16 as u16 as u32);
                let l = self.val(lv)?;
                self.widen64(l, self.ty_of(lv), false)
            }
        };
        let (i, pd, ps, p) = (self.reg(Rc::B64), self.reg(Rc::B64), self.reg(Rc::B64), self.reg(Rc::Pred));
        let (top, done) = (self.new_label(), self.new_label());
        let backward = !fill && node.subop == 1;
        if backward {
            // memmove: copy downwards when the destination is above the source.
            let (gd, gs) = (self.generic(dv)?, self.generic(ir::Value(node.args[1]))?);
            let fwd = self.new_label();
            let back = self.reg(Rc::Pred);
            self.op(format!("setp.gt.u64 {back}, {gd}, {gs}"));
            self.op(format!("@!{back} bra {fwd}"));
            let (bi, btop) = (self.reg(Rc::B64), self.new_label());
            self.op(format!("mov.u64 {bi}, {len}"));
            self.label(&btop);
            self.op(format!("setp.eq.u64 {p}, {bi}, 0"));
            self.op(format!("@{p} bra {done}"));
            self.op(format!("sub.s64 {bi}, {bi}, 1"));
            self.op(format!("add.s64 {ps}, {}, {bi}", src.unwrap()));
            self.op(format!("ld{sss}.u8 {tmp}, [{ps}]"));
            self.op(format!("add.s64 {pd}, {dst}, {bi}"));
            self.op(format!("st{dss}.u8 [{pd}], {tmp}"));
            self.op(format!("bra {btop}"));
            self.label(&fwd);
        }
        self.op(format!("mov.u64 {i}, 0"));
        self.label(&top);
        self.op(format!("setp.ge.u64 {p}, {i}, {len}"));
        self.op(format!("@{p} bra {done}"));
        self.op(format!("add.s64 {pd}, {dst}, {i}"));
        if let Some(s) = src {
            self.op(format!("add.s64 {ps}, {s}, {i}"));
            self.op(format!("ld{sss}.u8 {tmp}, [{ps}]"));
            self.op(format!("st{dss}.u8 [{pd}], {tmp}"));
        } else {
            self.op(format!("st{dss}.u8 [{pd}], {}", byte.unwrap()));
        }
        self.op(format!("add.s64 {i}, {i}, 1"));
        self.op(format!("bra {top}"));
        self.label(&done);
        Ok(())
    }

    // ---- calls ------------------------------------------------------------------------

    pub(super) fn call(&mut self, v: ir::Value, node: &ir::InstNode, indirect: bool) -> Result<(), PtxError> {
        if node.has_second_result() {
            return Err(self.err("calls with two results are not supported on nvptx yet"));
        }
        let tail = matches!(node.op, Opcode::TailCall | Opcode::TailCallIndirect);
        let args = self.func.value_lists[node.args[1] as usize].clone();
        let (target, param_tys, ret_ty) = if indirect {
            let f = self.val(ir::Value(node.args[0]))?;
            let tys: Vec<Type> = args.iter().map(|&a| self.ty_of(a)).collect();
            (f.to_string(), tys, (node.ty != Type::Void).then_some(node.ty))
        } else {
            let sym = node.args[0] as usize;
            let SymKind::Function(ci) = self.cx.ir.symbols[sym].1 else {
                return Err(self.err(format!("call to extern @{}; GPU modules link nothing", self.cx.ir.symbols[sym].0)));
            };
            let callee = &self.cx.ir.functions[ci];
            if callee.attrs.kernel.is_some() {
                return Err(self.err("a kernel cannot be called"));
            }
            (self.cx.fn_names[ci].clone(), callee.param_types.clone(), callee.return_types.first().copied())
        };
        self.raw("{");
        let mut names = Vec::new();
        for (i, &a) in args.iter().enumerate() {
            let pt = param_tys.get(i).copied().unwrap_or(Type::I32);
            let abi = Self::abi_ty(pt);
            let x = self.val(a)?;
            let s = match pt {
                Type::I1 => self.pred_to_int(x, Rc::B32, false).to_string(),
                Type::I8 | Type::I16 => {
                    let w = self.reg(Rc::B32);
                    self.op(format!("cvt.u32.u16 {w}, {x}"));
                    w.to_string()
                }
                _ => x.to_string(),
            };
            self.op(format!(".param .{abi} param{i}"));
            self.op(format!("st.param.{abi} [param{i}], {s}"));
            names.push(format!("param{i}"));
        }
        if let Some(rt) = ret_ty {
            self.op(format!(".param .{} retval0", Self::abi_ty(rt)));
        }
        let ret = if ret_ty.is_some() { "(retval0), " } else { "" };
        let list = names.join(", ");
        if indirect {
            let proto = format!("prototype_{}_{}", self.fi, v.0);
            let mut s = format!("{proto} : .callprototype ");
            if let Some(rt) = ret_ty {
                let _ = write!(s, "(.param .{} _) ", Self::abi_ty(rt));
            }
            s.push_str("_ (");
            for (i, &pt) in param_tys.iter().enumerate() {
                if i > 0 {
                    s.push_str(", ");
                }
                let _ = write!(s, ".param .{} _", Self::abi_ty(pt));
            }
            s.push(')');
            self.op(s);
            self.op(format!("call {ret}{target}, ({list}), {proto}"));
        } else {
            self.op(format!("call {ret}{target}, ({list})"));
        }
        if let Some(rt) = ret_ty {
            self.ty_over.insert(v.0, rt);
            match rt {
                Type::I1 => {
                    let b = self.reg(Rc::B32);
                    self.op(format!("ld.param.b32 {b}, [retval0]"));
                    let p = self.int_to_pred(&b.to_string(), Rc::B32);
                    self.def(v, p);
                }
                Type::I8 | Type::I16 => {
                    let b = self.reg(Rc::B32);
                    self.op(format!("ld.param.b32 {b}, [retval0]"));
                    let r = self.defnew(v)?;
                    self.op(format!("cvt.u16.u32 {r}, {b}"));
                }
                _ => {
                    let r = self.defnew(v)?;
                    self.op(format!("ld.param.{} {r}, [retval0]", Self::abi_ty(rt)));
                }
            }
        }
        self.raw("}");
        if tail {
            if let (Some(_), false) = (ret_ty, self.kernel) {
                let r = self.val(v)?;
                let rt = ret_ty.unwrap();
                let s = match rt {
                    Type::I1 => self.pred_to_int(r, Rc::B32, false).to_string(),
                    Type::I8 | Type::I16 => {
                        let w = self.reg(Rc::B32);
                        self.op(format!("cvt.u32.u16 {w}, {r}"));
                        w.to_string()
                    }
                    _ => r.to_string(),
                };
                self.op(format!("st.param.{} [func_retval0], {s}", Self::abi_ty(rt)));
            }
            self.op("ret");
        }
        Ok(())
    }
}
