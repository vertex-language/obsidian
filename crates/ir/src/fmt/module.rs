//! Module-level `.obs` text formatting (`Display for Module`).

use core::fmt::{self, Write};
use crate::module::Module;
use crate::types::Type;

use super::{fmt_escaped_str, fmt_return_types};

impl fmt::Display for Module {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "module @{}", self.name)?;
        write!(
            f,
            "target arch={}, os={}, abi={}",
            self.target.arch.as_str(),
            self.target.os.as_str(),
            self.target.abi.as_str()
        )?;
        if self.target.tls_model == crate::target::TlsModel::Emulated {
            f.write_str(", tls=emulated")?;
        }
        if self.target.gpu != 0 && self.target.arch == crate::target::Arch::NvPtx64 {
            write!(f, ", gpu=sm_{}", self.target.gpu)?;
            if self.target.os_version != (0, 0) {
                write!(f, ", ptx={}.{}", self.target.os_version.0, self.target.os_version.1)?;
            }
        } else if self.target.os_version != (0, 0) {
            write!(f, ", os_version={}.{}", self.target.os_version.0, self.target.os_version.1)?;
        }
        f.write_char('\n')?;

        if !self.consts.is_empty() || !self.globals.is_empty() || !self.tls_vars.is_empty() || !self.extern_fns.is_empty() {
            f.write_char('\n')?;
        }

        for g in &self.global_asm {
            f.write_str("global_asm \"")?;
            fmt_escaped_str(f, g)?;
            f.write_str("\"\n")?;
        }
        for c in &self.consts {
            write!(
                f,
                "const @{}: [{} x i8], align={}",
                c.name,
                c.bytes.len(),
                c.attrs.align
            )?;
            if let Some((idx, ty)) = c.attrs.fn_const {
                write!(f, ", fn_const({idx}, {})", ty.as_str())?;
            }
            f.write_char('\n')?;
        }
        for g in &self.globals {
            if g.attrs.space != crate::meta::MemSpace::Generic {
                writeln!(
                    f,
                    "global @{}: [{} x i8], align={}, space({})",
                    g.name,
                    g.bytes.len(),
                    g.attrs.align,
                    g.attrs.space.as_str()
                )?;
                continue;
            }
            writeln!(
                f,
                "global @{}: {} = {}, align={}",
                g.name,
                g.ty.as_str(),
                g.init_bits as i64,
                g.attrs.align
            )?;
        }
        for t in &self.tls_vars {
            if t.ty == Type::I8 && !t.bytes.is_empty() {
                writeln!(
                    f,
                    "tls @{}: [{} x i8], align={}",
                    t.name,
                    t.bytes.len(),
                    t.attrs.align
                )?;
            } else {
                writeln!(
                    f,
                    "tls @{}: {} = {}, align={}",
                    t.name,
                    t.ty.as_str(),
                    t.init_bits as i64,
                    t.attrs.align
                )?;
            }
        }
        for ext in &self.extern_fns {
            f.write_str("extern")?;
            if let Some(cc) = ext.call_conv.as_obs_str() {
                write!(f, " {cc}")?;
            }
            write!(f, " fn @{}(", ext.name)?;
            for (i, ty) in ext.params.iter().enumerate() {
                if i > 0 {
                    f.write_str(", ")?;
                }
                write!(f, "%p{i}: {}", ty.as_str())?;
            }
            if ext.is_variadic {
                if !ext.params.is_empty() {
                    f.write_str(", ")?;
                }
                f.write_str("...")?;
            }
            f.write_char(')')?;
            fmt_return_types(f, &ext.returns)?;
            f.write_char('\n')?;
        }

        for func in &self.functions {
            f.write_char('\n')?;
            func.fmt_with_module(f, Some(self))?;
        }
        Ok(())
    }
}
