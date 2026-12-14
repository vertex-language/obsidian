//! Inline PTX (`asm "..."`), as CUDA's `asm()` statement does it: every operand is a PTX
//! virtual register, so the template is printed into the function with `{N}` replaced.
//!
//! - `in(reg) %v` is `%v`'s register; the template must not write it.
//! - `out(reg): T` is a fresh register of `T`, defining the next result of the `asm`.
//! - `inout(reg) %v: T` is a fresh register holding `%v`, and defines the next result.
//! - `const N` is the integer `N`; `sym @s` is the symbol's PTX name; `label bb` is the
//!   block's label (a block without parameters).
//! - PTX has no physical registers, so explicit ones (`in("r1")`) are errors. Clobbers mean
//!   nothing either: every operand already has its own register.
//! - `{N:mod}` modifiers are ignored; `{{` and `}}` are braces, as PTX vector operands need.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use obsidian_ir as ir;
use obsidian_ir::{AsmOperand, AsmRegSpec, SymKind};

use super::Fx;
use crate::PtxError;

impl Fx<'_, '_> {
    pub(super) fn inline_asm(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<(), PtxError> {
        let asm = self.func.inline_asms[node.args[0] as usize].clone();
        let mut outs = Vec::new();
        if node.ty != ir::Type::Void {
            outs.push(v);
            outs.extend(self.func.extra_result_values(v));
        }
        let mut outs = outs.into_iter();
        let mut text: Vec<String> = Vec::new();
        for op in &asm.operands {
            if let AsmOperand::In { reg: AsmRegSpec::Explicit(r), .. }
            | AsmOperand::Out { reg: AsmRegSpec::Explicit(r), .. }
            | AsmOperand::InOut { reg: AsmRegSpec::Explicit(r), .. } = op
            {
                return Err(self.err(format!("asm operand in \"{r}\": PTX has no physical registers; use reg")));
            }
            let s = match *op {
                AsmOperand::In { val, .. } => self.val(val)?.to_string(),
                AsmOperand::Out { ty, .. } => {
                    let r = self.reg_for(ty)?;
                    if let Some(o) = outs.next() {
                        self.def(o, r);
                    }
                    r.to_string()
                }
                AsmOperand::InOut { in_val, ty, .. } => {
                    let r = self.reg_for(ty)?;
                    let x = self.val(in_val)?;
                    self.mov(r, x);
                    if let Some(o) = outs.next() {
                        self.def(o, r);
                    }
                    r.to_string()
                }
                AsmOperand::Const(n) => n.to_string(),
                AsmOperand::Sym(s) => {
                    let sym = s.0 as usize;
                    match self.cx.ir.symbols[sym].1 {
                        SymKind::Function(fi) => self.cx.fn_names[fi].clone(),
                        SymKind::Const(_) | SymKind::Global(_) => self.cx.data_name(sym),
                        _ => return Err(self.err(format!("asm sym @{}: not a function or data in this module", self.cx.ir.symbols[sym].0))),
                    }
                }
                AsmOperand::Label(bb) => {
                    if !self.func.blocks[bb.index()].params.is_empty() {
                        return Err(self.err("asm label to a block with parameters"));
                    }
                    self.block_label(bb.index())?
                }
            };
            text.push(s);
        }
        let body = substitute(&asm.template, &text).map_err(|e| self.err(format!("asm template: {e}")))?;
        if body.contains("mma.sync.aligned.m16n8k16") || body.contains("cp.async") {
            self.cx.need(crate::target::Feature::CpAsync);
        } else if body.contains("mma.sync") || body.contains("ldmatrix") {
            self.cx.need(crate::target::Feature::Mma);
        }
        for line in body.lines() {
            let line = line.trim();
            if !line.is_empty() {
                self.raw(line);
            }
        }
        Ok(())
    }
}

/// `template` with `{N}` / `{N:mod}` replaced by `ops[N]`, and `{{` / `}}` by braces.
fn substitute(template: &str, ops: &[String]) -> Result<String, String> {
    let mut out = String::new();
    let mut it = template.chars().peekable();
    while let Some(c) = it.next() {
        match c {
            '{' if it.peek() == Some(&'{') => {
                it.next();
                out.push('{');
            }
            '}' if it.peek() == Some(&'}') => {
                it.next();
                out.push('}');
            }
            '{' => {
                let mut spec = String::new();
                loop {
                    match it.next() {
                        Some('}') => break,
                        Some(ch) => spec.push(ch),
                        None => return Err(String::from("unclosed `{`")),
                    }
                }
                let idx = spec.split(':').next().unwrap_or("");
                let n: usize = idx.trim().parse().map_err(|_| format!("bad operand `{{{spec}}}`"))?;
                out.push_str(ops.get(n).ok_or_else(|| format!("operand {n} does not exist"))?);
            }
            '}' => return Err(String::from("unmatched `}`")),
            _ => out.push(c),
        }
    }
    Ok(out)
}
