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

    /// `mem.copy` / `mem.move` / `mem.fill`: unrolled when small and constant, else a loop of
    /// 8-byte moves when both addresses are 8-byte aligned, and of bytes for the rest.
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
            self.func.const_bits(self.func.aux_value(&node))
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
                let lv = self.func.aux_value(&node);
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
        // 8 bytes at a time while the addresses are 8-byte aligned, then the tail by bytes.
        let (al, t, w) = (self.reg(Rc::B64), self.reg(Rc::B64), self.reg(Rc::B64));
        match src {
            Some(s) => self.op(format!("or.b64 {al}, {dst}, {s}")),
            None => {
                self.op(format!("mov.b64 {al}, {dst}"));
                self.op(format!("cvt.u64.u16 {w}, {}", byte.unwrap()));
                self.op(format!("and.b64 {w}, {w}, 255"));
                self.op(format!("mul.lo.u64 {w}, {w}, 72340172838076673"));
            }
        }
        self.op(format!("and.b64 {al}, {al}, 7"));
        self.op(format!("setp.ne.u64 {p}, {al}, 0"));
        self.op(format!("@{p} bra {top}"));
        let wide = self.new_label();
        self.label(&wide);
        self.op(format!("add.s64 {t}, {i}, 8"));
        self.op(format!("setp.gt.u64 {p}, {t}, {len}"));
        self.op(format!("@{p} bra {top}"));
        self.op(format!("add.s64 {pd}, {dst}, {i}"));
        if let Some(s) = src {
            self.op(format!("add.s64 {ps}, {s}, {i}"));
            self.op(format!("ld{sss}.u64 {w}, [{ps}]"));
        }
        self.op(format!("st{dss}.u64 [{pd}], {w}"));
        self.op(format!("mov.u64 {i}, {t}"));
        self.op(format!("bra {wide}"));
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
        let tail = matches!(node.op, Opcode::TailCall | Opcode::TailCallIndirect);
        let args = self.func.value_lists[node.args[1] as usize].clone();
        // The results: the node's own, then its second (two results come
        // back in one byte array, `ret_layout`).
        let second = node.has_second_result().then(|| self.ty_of(ir::Value(v.0 + 1)));
        let (target, param_tys, ret_tys) = if indirect {
            let f = self.val(ir::Value(node.args[0]))?;
            let tys: Vec<Type> = args.iter().map(|&a| self.ty_of(a)).collect();
            let rets: Vec<Type> = (node.ty != Type::Void).then_some(node.ty).into_iter().chain(second).collect();
            (f.to_string(), tys, rets)
        } else {
            let sym = node.args[0] as usize;
            let SymKind::Function(ci) = self.cx.ir.symbols[sym].1 else {
                return Err(self.err(format!("call to extern @{}; GPU modules link nothing", self.cx.ir.symbols[sym].0)));
            };
            let callee = &self.cx.ir.functions[ci];
            if callee.attrs.kernel.is_some() {
                return Err(self.err("a kernel cannot be called"));
            }
            (self.cx.fn_names[ci].clone(), callee.param_types.clone(), callee.return_types.clone())
        };
        if ret_tys.len() > 2 || (second.is_some() && ret_tys.len() != 2) {
            return Err(self.err("a call's results don't match its callee's"));
        }
        self.raw("{");
        let mut names = Vec::new();
        for (i, &a) in args.iter().enumerate() {
            let pt = param_tys.get(i).copied().unwrap_or(Type::I32);
            let x = self.val(a)?;
            let name = format!("param{i}");
            self.op(format!(".param {}", Self::abi_decl(pt, &name)));
            self.abi_store(&name, pt, x);
            names.push(name);
        }
        if !ret_tys.is_empty() {
            self.op(format!(".param {}", Self::ret_decl(&ret_tys, "retval0")));
        }
        let ret = if ret_tys.is_empty() { "" } else { "(retval0), " };
        let list = names.join(", ");
        if indirect {
            let proto = format!("prototype_{}_{}", self.fi, v.0);
            let mut s = format!("{proto} : .callprototype ");
            if !ret_tys.is_empty() {
                let _ = write!(s, "(.param {}) ", Self::ret_decl(&ret_tys, "_"));
            }
            s.push_str("_ (");
            for (i, &pt) in param_tys.iter().enumerate() {
                if i > 0 {
                    s.push_str(", ");
                }
                let _ = write!(s, ".param {}", Self::abi_decl(pt, "_"));
            }
            s.push(')');
            self.op(s);
            self.op(format!("call {ret}{target}, ({list}), {proto}"));
        } else {
            self.op(format!("call {ret}{target}, ({list})"));
        }
        let (offsets, _, _) = Self::ret_layout(&ret_tys);
        for (i, (&rt, &off)) in ret_tys.iter().zip(&offsets).enumerate() {
            let rv = ir::Value(v.0 + i as u32);
            self.ty_over.insert(rv.0, rt);
            let at = if ret_tys.len() == 1 { "retval0".to_string() } else { format!("retval0+{off}") };
            let r = self.abi_load(&at, rt)?;
            self.def(rv, r);
        }
        self.raw("}");
        if tail {
            if !self.kernel {
                for (i, (&rt, &off)) in ret_tys.iter().zip(&offsets).enumerate() {
                    let r = self.val(ir::Value(v.0 + i as u32))?;
                    let at = if ret_tys.len() == 1 { "func_retval0".to_string() } else { format!("func_retval0+{off}") };
                    self.abi_store(&at, rt, r);
                }
            }
            self.op("ret");
        }
        Ok(())
    }
}
