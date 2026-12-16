//! Module-level `.obs` text formatting (`Display for Module`).

use core::fmt::{self, Write};
use crate::meta::SymAttrs;
use crate::module::{DataReloc, Module};
use crate::types::{Linkage, Type};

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
        if let Some(proc) = self.target.amdgpu_proc() {
            write!(f, ", gpu={}, co={}", proc.name, self.target.os_version.0)?;
            if self.target.wave_size() == 64 && !proc.family.wave64_only() {
                f.write_str(", wave=64")?;
            }
            let feats = crate::target::AmdGpuFeatures::spelling(self.target.features);
            if !feats.is_empty() {
                write!(f, ", features=\"{feats}\"")?;
            }
        } else if self.target.gpu != 0 && self.target.arch == crate::target::Arch::NvPtx64 {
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
            write!(f, "const @{}: [{} x i8]", c.name, c.bytes.len())?;
            fmt_data_init(f, &c.bytes)?;
            write!(f, ", align={}", c.attrs.align)?;
            fmt_data_attrs(f, self, &c.relocs, &c.attrs)?;
            f.write_char('\n')?;
        }
        for g in &self.globals {
            f.write_str("global")?;
            let default_linkage = if g.attrs.space == crate::meta::MemSpace::Generic { Linkage::Export } else { Linkage::Local };
            if g.linkage != default_linkage {
                write!(f, " {}", g.linkage.as_str())?;
            }
            if g.is_readonly {
                f.write_str(" readonly")?;
            }
            if g.ty == Type::Ptr || !g.bytes.is_empty() || g.attrs.space != crate::meta::MemSpace::Generic {
                write!(f, " @{}: [{} x i8]", g.name, g.bytes.len())?;
                if g.attrs.space == crate::meta::MemSpace::Generic {
                    fmt_data_init(f, &g.bytes)?;
                }
            } else {
                write!(f, " @{}: {} = {}", g.name, g.ty.as_str(), scalar_init(g.ty, g.init_bits))?;
            }
            write!(f, ", align={}", g.attrs.align)?;
            fmt_data_attrs(f, self, &g.relocs, &g.attrs)?;
            f.write_char('\n')?;
        }
        for t in &self.tls_vars {
            f.write_str("tls")?;
            if t.linkage != Linkage::Local {
                write!(f, " {}", t.linkage.as_str())?;
            }
            if t.ty == Type::I8 {
                write!(f, " @{}: [{} x i8]", t.name, t.bytes.len())?;
                fmt_data_init(f, &t.bytes)?;
            } else {
                write!(f, " @{}: {} = {}", t.name, t.ty.as_str(), scalar_init(t.ty, t.init_bits))?;
            }
            write!(f, ", align={}", t.attrs.align)?;
            fmt_data_attrs(f, self, &t.relocs, &t.attrs)?;
            f.write_char('\n')?;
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
                super::fmt_param_attr(f, ext.param_attrs.get(i).copied().unwrap_or(crate::meta::ParamAttr::NONE))?;
            }
            if ext.is_variadic {
                if !ext.params.is_empty() {
                    f.write_str(", ")?;
                }
                f.write_str("...")?;
            }
            f.write_char(')')?;
            fmt_return_types(f, &ext.returns)?;
            super::fmt_ext(f, ext.ret_ext)?;
            f.write_char('\n')?;
        }

        for func in &self.functions {
            f.write_char('\n')?;
            func.fmt_with_module(f, Some(self))?;
        }
        Ok(())
    }
}

/// ` = <bytes>` when any byte is non-zero: a string if the bytes read as text, else hex.
fn fmt_data_init(f: &mut fmt::Formatter<'_>, bytes: &[u8]) -> fmt::Result {
    if bytes.iter().all(|&b| b == 0) {
        return Ok(());
    }
    let body = bytes.strip_suffix(&[0]).unwrap_or(bytes);
    let texty = body.iter().all(|&b| (0x20..0x7f).contains(&b) || matches!(b, b'\n' | b'\t' | b'\r'));
    if texty {
        f.write_str(" = \"")?;
        for &b in bytes {
            match b {
                b'\\' => f.write_str("\\\\")?,
                b'"' => f.write_str("\\\"")?,
                b'\n' => f.write_str("\\n")?,
                b'\t' => f.write_str("\\t")?,
                b'\r' => f.write_str("\\r")?,
                0 => f.write_str("\\0")?,
                b => f.write_char(b as char)?,
            }
        }
        f.write_char('"')
    } else {
        f.write_str(" = x\"")?;
        for &b in bytes {
            write!(f, "{b:02x}")?;
        }
        f.write_char('"')
    }
}

/// A scalar initializer as a signed integer of the type's width.
fn scalar_init(ty: Type, bits: u64) -> i64 {
    match ty.fixed_bits() {
        Some(8) => bits as u8 as i8 as i64,
        Some(16) => bits as u16 as i16 as i64,
        Some(32) => bits as u32 as i32 as i64,
        _ => bits as i64,
    }
}

/// The attributes after `align=`: relocations, section, used, visibility, Metal and GPU details.
fn fmt_data_attrs(f: &mut fmt::Formatter<'_>, m: &Module, relocs: &[DataReloc], attrs: &SymAttrs) -> fmt::Result {
    for r in relocs {
        write!(f, ", reloc({}, @{}", r.offset, m.symbol_name(r.sym))?;
        if r.addend != 0 {
            write!(f, ", {}", r.addend)?;
        }
        f.write_char(')')?;
    }
    if let Some(sec) = &attrs.section {
        f.write_str(", section(\"")?;
        fmt_escaped_str(f, sec)?;
        f.write_str("\")")?;
    }
    if attrs.used {
        f.write_str(", used")?;
    }
    if let Some(vis) = attrs.visibility.as_obs_str() {
        write!(f, ", {vis}")?;
    }
    if let Some((idx, ty)) = attrs.fn_const {
        write!(f, ", fn_const({idx}, {})", ty.as_str())?;
    }
    if attrs.space != crate::meta::MemSpace::Generic {
        write!(f, ", space({})", attrs.space.as_str())?;
    }
    Ok(())
}
