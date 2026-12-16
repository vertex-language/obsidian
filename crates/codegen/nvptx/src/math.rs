//! Fast `f32` math: PTX's approximate instructions (`ex2.approx`, `lg2.approx`, `sin.approx`,
//! `cos.approx`, `rsqrt.approx`), a few ulp near zero and worse for large `sin`/`cos` arguments.
//!
//! Precise math never gets here: [`obsidian_gpu::math`] has replaced it by calls.

use alloc::format;

use obsidian_ir as ir;
use obsidian_ir::{MathOp, Type};

use crate::lower::{f, Fx, Rc, Reg};
use crate::PtxError;

impl Fx<'_, '_> {
    /// An `FMath` left for the backend: `.fast` on `f32`.
    pub fn fmath(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), PtxError> {
        let op = MathOp::from_raw(node.subop).ok_or_else(|| self.err("bad MathOp"))?;
        if node.ty != Type::F32 {
            return Err(self.err(format!("{:?}.{} is not supported on nvptx", node.ty, op.as_str())));
        }
        let x = self.val(ir::Value(node.args[0]))?;
        let y = if op.arity() == 2 { Some(self.val(ir::Value(node.args[1]))?) } else { None };
        let r = self.fast_math(op, x, y);
        self.def(v, r);
        Ok(())
    }

    pub(crate) fn fast_math(&mut self, op: MathOp, x: Reg, y: Option<Reg>) -> Reg {
        let r = self.reg(Rc::B32);
        let log2e = f(core::f32::consts::LOG2_E);
        let ln2 = f(core::f32::consts::LN_2);
        match op {
            MathOp::Exp => {
                let t = self.reg(Rc::B32);
                self.op(format!("mul.f32 {t}, {x}, {log2e}"));
                self.op(format!("ex2.approx.f32 {r}, {t}"));
            }
            MathOp::Exp2 => self.op(format!("ex2.approx.f32 {r}, {x}")),
            MathOp::Log => {
                let t = self.reg(Rc::B32);
                self.op(format!("lg2.approx.f32 {t}, {x}"));
                self.op(format!("mul.f32 {r}, {t}, {ln2}"));
            }
            MathOp::Log2 => self.op(format!("lg2.approx.f32 {r}, {x}")),
            MathOp::Sin => self.op(format!("sin.approx.f32 {r}, {x}")),
            MathOp::Cos => self.op(format!("cos.approx.f32 {r}, {x}")),
            MathOp::Tan => {
                let (s, c) = (self.reg(Rc::B32), self.reg(Rc::B32));
                self.op(format!("sin.approx.f32 {s}, {x}"));
                self.op(format!("cos.approx.f32 {c}, {x}"));
                self.op(format!("div.approx.f32 {r}, {s}, {c}"));
            }
            MathOp::Pow => {
                let (l, t) = (self.reg(Rc::B32), self.reg(Rc::B32));
                self.op(format!("lg2.approx.f32 {l}, {x}"));
                self.op(format!("mul.f32 {t}, {}, {l}", y.unwrap()));
                self.op(format!("ex2.approx.f32 {r}, {t}"));
            }
            MathOp::Rsqrt => self.op(format!("rsqrt.approx.f32 {r}, {x}")),
        }
        r
    }
}
