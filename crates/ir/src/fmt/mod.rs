//! Human-readable `.obs` text formatter (`core::fmt::Display` for [`Function`] and [`Module`]).

mod inst;
mod module;

use core::fmt::{self, Write};
use crate::func::Function;
use crate::module::Module;
use crate::node::Value;
use crate::opcode::Opcode;
use crate::types::Type;

pub(super) fn fmt_return_types(f: &mut fmt::Formatter<'_>, returns: &[Type]) -> fmt::Result {
    match returns.len() {
        0 => Ok(()),
        1 => write!(f, " -> {}", returns[0].as_str()),
        _ => {
            f.write_str(" -> (")?;
            for (i, ty) in returns.iter().enumerate() {
                if i > 0 {
                    f.write_str(", ")?;
                }
                f.write_str(ty.as_str())?;
            }
            f.write_char(')')
        }
    }
}

/// ` byval(size, align)`, ` sext`, ` zext`: a parameter's ABI attributes, if any.
pub(super) fn fmt_param_attr(f: &mut fmt::Formatter<'_>, a: crate::meta::ParamAttr) -> fmt::Result {
    if a.byval_size > 0 {
        write!(f, " byval({}, {})", a.byval_size, a.byval_align)?;
    }
    fmt_ext(f, a.ext)
}

/// ` sext` or ` zext`.
pub(super) fn fmt_ext(f: &mut fmt::Formatter<'_>, ext: crate::meta::ArgExt) -> fmt::Result {
    match ext {
        crate::meta::ArgExt::None => Ok(()),
        crate::meta::ArgExt::Sext => f.write_str(" sext"),
        crate::meta::ArgExt::Zext => f.write_str(" zext"),
    }
}

pub(super) fn fmt_escaped_str(f: &mut fmt::Formatter<'_>, s: &str) -> fmt::Result {
    for ch in s.chars() {
        match ch {
            '\\' => f.write_str("\\\\")?,
            '"' => f.write_str("\\\"")?,
            '\n' => f.write_str("\\n")?,
            '\t' => f.write_str("\\t")?,
            '\r' => f.write_str("\\r")?,
            c => f.write_char(c)?,
        }
    }
    Ok(())
}

pub(super) fn fmt_asm_reg(f: &mut fmt::Formatter<'_>, reg: &crate::node::AsmRegSpec) -> fmt::Result {
    match reg {
        crate::node::AsmRegSpec::Reg => f.write_str("reg"),
        crate::node::AsmRegSpec::VecReg => f.write_str("vreg"),
        crate::node::AsmRegSpec::Explicit(name) => write!(f, "\"{name}\""),
    }
}

pub(super) fn fmt_mem_order(raw: u8) -> &'static str {
    match raw {
        0 => "relaxed",
        1 => "acquire",
        2 => "release",
        3 => "acqrel",
        _ => "seqcst",
    }
}

pub(super) fn fmt_atomic_rmw_op(raw: u8) -> &'static str {
    match raw {
        0 => "add",
        1 => "sub",
        2 => "and",
        3 => "or",
        4 => "xor",
        5 => "nand",
        6 => "xchg",
        7 => "max_s",
        8 => "min_s",
        9 => "max_u",
        _ => "min_u",
    }
}

pub(super) fn fmt_block_args(f: &mut fmt::Formatter<'_>, args: &[Value]) -> fmt::Result {
    if args.is_empty() {
        return Ok(());
    }
    f.write_char('(')?;
    for (i, v) in args.iter().enumerate() {
        if i > 0 {
            f.write_str(", ")?;
        }
        write!(f, "%v{}", v.0)?;
    }
    f.write_char(')')
}

impl Function {
    /// Formats this function into `.obs` text, optionally resolving `@symbol` names via `module`.
    pub fn fmt_with_module(&self, f: &mut fmt::Formatter<'_>, module: Option<&Module>) -> fmt::Result {
        f.write_str(self.linkage.as_str())?;
        if let Some(vis) = self.attrs.visibility.as_obs_str() {
            write!(f, " {vis}")?;
        }
        if let Some(cc) = self.call_conv.as_obs_str() {
            write!(f, " {cc}")?;
        }
        if let Some(inl) = self.attrs.inline.as_obs_str() {
            write!(f, " {inl}")?;
        }
        if let Some(opt_s) = self.attrs.opt.as_obs_str() {
            write!(f, " {opt_s}")?;
        }
        if self.attrs.cold {
            f.write_str(" cold")?;
        }
        if self.attrs.noreturn {
            f.write_str(" noreturn")?;
        }
        if self.attrs.no_prologue {
            f.write_str(" no_prologue")?;
        }
        if self.attrs.variadic {
            f.write_str(" variadic")?;
        }
        if let Some(sec) = &self.attrs.section {
            f.write_str(" section(\"")?;
            fmt_escaped_str(f, sec)?;
            f.write_str("\")")?;
        }
        if self.attrs.align > 0 {
            write!(f, " align({})", self.attrs.align)?;
        }
        if let Some(k) = &self.attrs.kernel {
            write!(f, " {}", k.stage.as_str())?;
            if k.max_threads > 0 {
                write!(f, " max_threads({})", k.max_threads)?;
            }
        }
        if self.attrs.visible {
            f.write_str(" visible")?;
        }
        write!(f, " fn @{}(", self.name)?;
        let entry_params = &self.blocks[0].params;
        for (i, (&val, &ty)) in entry_params.iter().zip(self.param_types.iter()).enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            let binding = self.attrs.kernel.as_ref().and_then(|k| k.params.get(i));
            match binding {
                Some(p) if p.kind == crate::meta::KernelParamKind::Texture2d => {
                    write!(f, "%v{}: texture2d({}, {})", val.0, p.elem.as_str(), p.access.as_str())?;
                }
                Some(p) if p.kind == crate::meta::KernelParamKind::Sampler => {
                    write!(f, "%v{}: sampler", val.0)?;
                }
                Some(p) if p.kind == crate::meta::KernelParamKind::Buffer => {
                    write!(f, "%v{}: ptr({}, {}", val.0, p.space.as_str(), p.elem.as_str())?;
                    if p.access == crate::meta::Access::Read {
                        f.write_str(", read")?;
                    }
                    f.write_char(')')?;
                }
                Some(p) if p.kind == crate::meta::KernelParamKind::VertexInput => {
                    write!(f, "%v{}: attr({}, {})", val.0, p.loc, p.elem.as_str())?;
                }
                Some(p) if p.kind == crate::meta::KernelParamKind::StagePosition => {
                    write!(f, "%v{}: position", val.0)?;
                }
                Some(p) if p.kind == crate::meta::KernelParamKind::FragmentInput => {
                    write!(f, "%v{}: in({}, {}, {})", val.0, p.loc, p.elem.as_str(), p.interp.as_str())?;
                }
                _ => {
                    write!(f, "%v{}: {}", val.0, ty.as_str())?;
                    fmt_param_attr(f, self.param_attr(i))?;
                }
            }
        }
        f.write_char(')')?;
        if let Some(k) = self.attrs.kernel.as_ref().filter(|k| !k.outputs.is_empty()) {
            let fmt_out = |f: &mut fmt::Formatter<'_>, o: &crate::meta::StageOutput| match o.kind {
                crate::meta::StageOutputKind::Position => write!(f, "position: {}", o.ty.as_str()),
                crate::meta::StageOutputKind::VertexOut => write!(f, "out({}): {}", o.loc, o.ty.as_str()),
                crate::meta::StageOutputKind::RenderTarget => write!(f, "color({}): {}", o.loc, o.ty.as_str()),
            };
            if k.outputs.len() == 1 {
                f.write_str(" -> ")?;
                fmt_out(f, &k.outputs[0])?;
            } else {
                f.write_str(" -> (")?;
                for (i, o) in k.outputs.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    fmt_out(f, o)?;
                }
                f.write_char(')')?;
            }
        } else {
            fmt_return_types(f, &self.return_types)?;
            fmt_ext(f, self.attrs.ret_ext)?;
        }
        f.write_str(" {\n")?;

        for (b_idx, block) in self.blocks.iter().enumerate() {
            if b_idx > 0 {
                f.write_char('\n')?;
            }
            f.write_str(&block.name)?;
            if b_idx > 0 && !block.params.is_empty() {
                f.write_char('(')?;
                for (i, &p) in block.params.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    let ty = self.insts[p.index()].ty;
                    write!(f, "%v{}: {}", p.0, ty.as_str())?;
                }
                f.write_char(')')?;
            }
            f.write_str(":\n")?;

            for &inst_val in &block.insts {
                let node = self.insts[inst_val.index()];
                if node.op == Opcode::Tombstone || node.op == Opcode::ResultProj {
                    continue;
                }
                f.write_str("    ")?;

                // Left-hand side assignment (`%vN = ` or `%vN, %vM, ... = `):
                if node.ty != Type::Void && !matches!(node.op, Opcode::Store | Opcode::AtomicStore) {
                    if node.has_second_result() {
                        write!(f, "%v{}", inst_val.0)?;
                        for extra in self.extra_result_values(inst_val) {
                            write!(f, ", %v{}", extra.0)?;
                        }
                        f.write_str(" = ")?;
                    } else {
                        write!(f, "%v{} = ", inst_val.0)?;
                    }
                }

                self.fmt_inst(f, module, inst_val, &node)?;
                f.write_char('\n')?;
            }
        }
        f.write_str("}\n")
    }
}

impl fmt::Display for Function {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_with_module(f, None)
    }
}

