//! Human-readable `.obs` text formatter (`core::fmt::Display` for [`Function`] and [`Module`]).

use core::fmt::{self, Write};
use crate::func::Function;
use crate::meta::BranchHint;
use crate::module::Module;
use crate::node::{Sym, Value};
use crate::opcode::{IntCC, LoadExtKind, Opcode, TrapReason};
use crate::types::Type;

fn fmt_return_types(f: &mut fmt::Formatter<'_>, returns: &[Type]) -> fmt::Result {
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

fn fmt_escaped_str(f: &mut fmt::Formatter<'_>, s: &str) -> fmt::Result {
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

fn fmt_asm_reg(f: &mut fmt::Formatter<'_>, reg: &crate::node::AsmRegSpec) -> fmt::Result {
    match reg {
        crate::node::AsmRegSpec::Reg => f.write_str("reg"),
        crate::node::AsmRegSpec::VecReg => f.write_str("vreg"),
        crate::node::AsmRegSpec::Explicit(name) => write!(f, "\"{name}\""),
    }
}

fn fmt_mem_order(raw: u8) -> &'static str {
    match raw {
        0 => "relaxed",
        1 => "acquire",
        2 => "release",
        3 => "acqrel",
        _ => "seqcst",
    }
}

fn fmt_atomic_rmw_op(raw: u8) -> &'static str {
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

fn fmt_block_args(f: &mut fmt::Formatter<'_>, args: &[Value]) -> fmt::Result {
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
        if self.attrs.align > 0 {
            write!(f, " align({})", self.attrs.align)?;
        }
        if let Some(k) = &self.attrs.kernel {
            f.write_str(" kernel")?;
            if k.max_threads > 0 {
                write!(f, " max_threads({})", k.max_threads)?;
            }
        }
        write!(f, " fn @{}(", self.name)?;
        let entry_params = &self.blocks[0].params;
        for (i, (&val, &ty)) in entry_params.iter().zip(self.param_types.iter()).enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            let binding = self.attrs.kernel.as_ref().and_then(|k| k.params.get(i)).filter(|p| p.is_pointer());
            if let Some(p) = binding {
                write!(f, "%v{}: ptr({}, {}", val.0, p.space.as_str(), p.elem.as_str())?;
                if p.access == crate::meta::Access::Read {
                    f.write_str(", read")?;
                }
                f.write_char(')')?;
            } else {
                write!(f, "%v{}: {}", val.0, ty.as_str())?;
            }
        }
        f.write_char(')')?;
        fmt_return_types(f, &self.return_types)?;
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

                match node.op {
                    Opcode::Const => {
                        if node.ty == Type::I128 {
                            let bits = self.const_bits_i128(inst_val).unwrap_or(0);
                            write!(f, "i128.const {}", bits as i128)?;
                        } else {
                            let bits = self.const_bits(inst_val).unwrap_or(0);
                            write!(f, "{}.const {}", node.ty.as_str(), bits as i64)?;
                        }
                    }
                    Opcode::PtrSym => {
                        let sym = Sym(node.args[0]);
                        let offset = node.args[1] as i32;
                        if let Some(m) = module {
                            write!(f, "ptr.sym @{}", m.symbol_name(sym))?;
                        } else {
                            write!(f, "ptr.sym @sym{}", sym.0)?;
                        }
                        if offset != 0 {
                            write!(f, ", offset={offset}")?;
                        }
                    }
                    Opcode::PtrAdd => {
                        if node.has_inline_imm1() {
                            write!(f, "ptr.add %v{}, {}", node.args[0], node.inline_imm1())?;
                        } else {
                            write!(f, "ptr.add %v{}, %v{}", node.args[0], node.args[1])?;
                        }
                    }
                    Opcode::StackSlot => {
                        write!(f, "stack.slot size={}, align={}", node.args[0], node.args[1])?;
                    }
                    Opcode::ICmp => {
                        let cc = IntCC::from_raw(node.subop).unwrap_or(IntCC::Eq);
                        let lhs_ty = self.insts[node.args[0] as usize].ty;
                        if node.has_inline_imm1() {
                            write!(
                                f,
                                "{}.cmp.{} %v{}, {}",
                                lhs_ty.as_str(),
                                cc.as_str(),
                                node.args[0],
                                node.inline_imm1()
                            )?;
                        } else {
                            write!(
                                f,
                                "{}.cmp.{} %v{}, %v{}",
                                lhs_ty.as_str(),
                                cc.as_str(),
                                node.args[0],
                                node.args[1]
                            )?;
                        }
                    }
                    Opcode::Select => {
                        write!(
                            f,
                            "{}.select %v{}, %v{}, %v{}",
                            node.ty.as_str(),
                            node.aux16 as u16,
                            node.args[0],
                            node.args[1]
                        )?;
                    }
                    Opcode::Load => {
                        write!(f, "{}.load %v{}", node.ty.as_str(), node.args[0])?;
                        if node.aux16 != 0 {
                            write!(f, ", offset={}", node.aux16)?;
                        }
                    }
                    Opcode::LoadExt => {
                        let ext = match node.subop {
                            0 => LoadExtKind::U8,
                            1 => LoadExtKind::S8,
                            2 => LoadExtKind::U16,
                            3 => LoadExtKind::S16,
                            4 => LoadExtKind::U32,
                            _ => LoadExtKind::S32,
                        };
                        write!(
                            f,
                            "{}.load.{} %v{}",
                            node.ty.as_str(),
                            ext.as_str(),
                            node.args[0]
                        )?;
                        if node.aux16 != 0 {
                            write!(f, ", offset={}", node.aux16)?;
                        }
                    }
                    Opcode::Store => {
                        let val_ty = self.insts[node.args[1] as usize].ty;
                        write!(
                            f,
                            "{}.store %v{}, %v{}",
                            val_ty.as_str(),
                            node.args[0],
                            node.args[1]
                        )?;
                        if node.aux16 != 0 {
                            write!(f, ", offset={}", node.aux16)?;
                        }
                    }
                    Opcode::AtomicLoad => {
                        let order = fmt_mem_order(node.subop);
                        write!(f, "{}.atomic.load.{} %v{}", node.ty.as_str(), order, node.args[0])?;
                    }
                    Opcode::AtomicStore => {
                        let order = fmt_mem_order(node.subop);
                        let val_ty = if node.ty != Type::Void {
                            node.ty
                        } else {
                            self.insts[node.args[1] as usize].ty
                        };
                        write!(
                            f,
                            "{}.atomic.store.{} %v{}, %v{}",
                            val_ty.as_str(),
                            order,
                            node.args[0],
                            node.args[1]
                        )?;
                    }
                    Opcode::AtomicCas => {
                        let order = fmt_mem_order(node.subop);
                        write!(
                            f,
                            "{}.atomic.cas.{} %v{}, %v{}, %v{}",
                            node.ty.as_str(),
                            order,
                            node.args[0],
                            node.args[1],
                            node.aux16 as u16
                        )?;
                    }
                    Opcode::AtomicRmw => {
                        let order = fmt_mem_order(node.subop >> 4);
                        let rmw = fmt_atomic_rmw_op(node.subop & 0x0F);
                        write!(
                            f,
                            "{}.atomic.rmw.{}.{} %v{}, %v{}",
                            node.ty.as_str(),
                            rmw,
                            order,
                            node.args[0],
                            node.args[1]
                        )?;
                    }
                    Opcode::MemFence => {
                        write!(f, "mem.fence.{}", fmt_mem_order(node.subop))?;
                    }
                    Opcode::Gpu => {
                        let op = crate::opcode::GpuOp::from_raw(node.subop);
                        let name = op.map_or("invalid", |op| op.as_str());
                        if op.is_some_and(|op| op.is_typed()) {
                            write!(f, "{}.gpu.{name}", node.ty.as_str())?;
                        } else {
                            write!(f, "gpu.{name}")?;
                        }
                        if op == Some(crate::opcode::GpuOp::Barrier) {
                            let mut sep = " ";
                            if node.args[0] & crate::opcode::GpuOp::MEM_DEVICE != 0 {
                                write!(f, "{sep}device")?;
                                sep = ", ";
                            }
                            if node.args[0] & crate::opcode::GpuOp::MEM_GROUP != 0 {
                                write!(f, "{sep}group")?;
                            }
                        }
                        for i in 0..node.gpu_operand_count() {
                            write!(f, "{}%v{}", if i == 0 { " " } else { ", " }, node.args[i])?;
                        }
                    }
                    Opcode::FMath => {
                        let name = crate::opcode::MathOp::from_raw(node.subop).map_or("invalid", |op| op.as_str());
                        let fast = if node.subop & crate::opcode::MathOp::FAST != 0 { ".fast" } else { "" };
                        write!(f, "{}.{name}{fast}", node.ty.as_str())?;
                        for i in 0..node.gpu_operand_count() {
                            write!(f, "{}%v{}", if i == 0 { " " } else { ", " }, node.args[i])?;
                        }
                    }
                    Opcode::Call => {
                        let sym = Sym(node.args[0]);
                        let args = &self.value_lists[node.args[1] as usize];
                        if let Some(m) = module {
                            write!(f, "call @{}", m.symbol_name(sym))?;
                        } else {
                            write!(f, "call @sym{}", sym.0)?;
                        }
                        fmt_block_args(f, args)?;
                        if node.has_second_result() {
                            let mut rts = alloc::vec![node.ty];
                            for extra in self.extra_result_values(inst_val) {
                                rts.push(self.insts[extra.index()].ty);
                            }
                            fmt_return_types(f, &rts)?;
                        }
                    }
                    Opcode::CallIndirect => {
                        let args = &self.value_lists[node.args[1] as usize];
                        write!(f, "call.indirect %v{}", node.args[0])?;
                        fmt_block_args(f, args)?;
                        if node.has_second_result() {
                            let mut rts = alloc::vec![node.ty];
                            for extra in self.extra_result_values(inst_val) {
                                rts.push(self.insts[extra.index()].ty);
                            }
                            fmt_return_types(f, &rts)?;
                        }
                    }
                    Opcode::CallUnwind => {
                        let u = &self.call_unwinds[node.args[1] as usize];
                        if let Some(ptr) = u.callee_ptr {
                            write!(f, "call.indirect.unwind %v{}", ptr.0)?;
                        } else if let Some(m) = module {
                            write!(f, "call.unwind @{}", m.symbol_name(u.sym))?;
                        } else {
                            write!(f, "call.unwind @sym{}", u.sym.0)?;
                        }
                        fmt_block_args(f, &u.args)?;
                        if node.has_second_result() {
                            f.write_str(" : (")?;
                            write!(f, "{}", node.ty.as_str())?;
                            for extra in self.extra_result_values(inst_val) {
                                write!(f, ", {}", self.insts[extra.index()].ty.as_str())?;
                            }
                            f.write_char(')')?;
                        } else if node.ty != Type::Void && node.ty != Type::I64 {
                            write!(f, " : {}", node.ty.as_str())?;
                        }
                        write!(f, " -> {}", self.blocks[u.normal_bb.index()].name)?;
                        fmt_block_args(f, &u.normal_args)?;
                        write!(f, ", unwind {}", self.blocks[u.unwind_bb.index()].name)?;
                        fmt_block_args(f, &u.unwind_args)?;
                    }
                    Opcode::ResumeUnwind => {
                        write!(f, "resume.unwind %v{}", node.args[0])?;
                    }
                    Opcode::VaStart => {
                        write!(f, "va.start %v{}", node.args[0])?;
                    }
                    Opcode::VaEnd => {
                        write!(f, "va.end %v{}", node.args[0])?;
                    }
                    Opcode::VaArg => {
                        write!(f, "{}.va.arg %v{}", node.ty.as_str(), node.args[0])?;
                    }
                    Opcode::MemCopy => {
                        if node.has_inline_imm1() {
                            write!(
                                f,
                                "mem.copy %v{}, %v{}, {}",
                                node.args[0],
                                node.args[1],
                                node.aux16 as u16
                            )?;
                        } else {
                            write!(
                                f,
                                "mem.copy %v{}, %v{}, %v{}",
                                node.args[0],
                                node.args[1],
                                node.aux16 as u16
                            )?;
                        }
                    }
                    Opcode::MemFill => {
                        write!(
                            f,
                            "mem.fill %v{}, %v{}, %v{}",
                            node.args[0],
                            node.args[1],
                            node.aux16 as u16
                        )?;
                    }
                    Opcode::Br => {
                        let target_bb = &self.blocks[node.args[0] as usize];
                        let args = &self.value_lists[node.args[1] as usize];
                        write!(f, "br {}", target_bb.name)?;
                        fmt_block_args(f, args)?;
                    }
                    Opcode::BrIf => {
                        let hint = BranchHint::from_raw(node.subop);
                        let targets = &self.br_if_targets[node.args[1] as usize];
                        let then_name = &self.blocks[targets.then_bb.index()].name;
                        let else_name = &self.blocks[targets.else_bb.index()].name;
                        write!(f, "br_if{} %v{}, {}", hint.suffix_str(), node.args[0], then_name)?;
                        fmt_block_args(f, &targets.then_args)?;
                        write!(f, ", {else_name}")?;
                        fmt_block_args(f, &targets.else_args)?;
                    }
                    Opcode::BrTable => {
                        let tbl = &self.br_tables[node.args[1] as usize];
                        let def_name = &self.blocks[tbl.default_bb.index()].name;
                        write!(f, "br_table %v{}, default={def_name}, [", node.args[0])?;
                        for (i, &(val, bb)) in tbl.cases.iter().enumerate() {
                            if i > 0 {
                                f.write_str(", ")?;
                            }
                            write!(f, "{val}: {}", self.blocks[bb.index()].name)?;
                        }
                        f.write_char(']')?;
                    }
                    Opcode::Ret => {
                        let vals = &self.value_lists[node.args[0] as usize];
                        f.write_str("ret")?;
                        for (i, v) in vals.iter().enumerate() {
                            if i == 0 {
                                write!(f, " %v{}", v.0)?;
                            } else {
                                write!(f, ", %v{}", v.0)?;
                            }
                        }
                    }
                    Opcode::InlineAsm => {
                        let asm = &self.inline_asms[node.args[0] as usize];
                        f.write_str("asm \"")?;
                        fmt_escaped_str(f, &asm.template)?;
                        f.write_char('"')?;
                        for op in &asm.operands {
                            f.write_str(", ")?;
                            match op {
                                crate::node::AsmOperand::In { reg, val } => {
                                    f.write_str("in(")?;
                                    fmt_asm_reg(f, reg)?;
                                    write!(f, ") %v{}", val.0)?;
                                }
                                crate::node::AsmOperand::Out { reg, ty, late } => {
                                    f.write_str(if *late { "lateout(" } else { "out(" })?;
                                    fmt_asm_reg(f, reg)?;
                                    write!(f, "):{}", ty.as_str())?;
                                }
                                crate::node::AsmOperand::InOut { reg, in_val, ty, late } => {
                                    f.write_str(if *late { "inlateout(" } else { "inout(" })?;
                                    fmt_asm_reg(f, reg)?;
                                    write!(f, ") %v{}:{}", in_val.0, ty.as_str())?;
                                }
                                crate::node::AsmOperand::Const(imm) => {
                                    write!(f, "const {imm}")?;
                                }
                                crate::node::AsmOperand::Sym(sym) => {
                                    if let Some(m) = module {
                                        write!(f, "sym @{}", m.symbol_name(*sym))?;
                                    } else {
                                        write!(f, "sym @sym{}", sym.0)?;
                                    }
                                }
                                crate::node::AsmOperand::Label(bb) => {
                                    write!(f, "label {}", self.blocks[bb.index()].name)?;
                                }
                            }
                        }
                        for c in &asm.clobbers {
                            write!(f, ", clobber(\"{c}\")")?;
                        }
                        if let Some(cc) = asm.clobber_abi {
                            let cc_s = match cc {
                                crate::types::CallConv::C => "c",
                                crate::types::CallConv::Cold => "cold",
                                crate::types::CallConv::Preserve => "preserve",
                                crate::types::CallConv::Fast => "fast",
                            };
                            write!(f, ", clobber_abi(\"{cc_s}\")")?;
                        }
                        if asm.options != 0 {
                            write!(f, ", options(0x{:x})", asm.options)?;
                        }
                    }
                    Opcode::Trap => {
                        let reason = match node.subop {
                            0 => TrapReason::Unreachable,
                            1 => TrapReason::BoundsCheck,
                            2 => TrapReason::IntOverflow,
                            3 => TrapReason::DivByZero,
                            _ => TrapReason::Abort,
                        };
                        write!(f, "trap {}", reason.as_str())?;
                    }
                    Opcode::Clz
                    | Opcode::Ctz
                    | Opcode::Popcnt
                    | Opcode::ByteSwap
                    | Opcode::BitReverse
                    | Opcode::Neg
                    | Opcode::Not
                    | Opcode::ExtU
                    | Opcode::ExtS
                    | Opcode::Trunc
                    | Opcode::Bitcast
                    | Opcode::PtrToInt
                    | Opcode::PtrFromInt => {
                        write!(f, "{}.{} %v{}", node.ty.as_str(), node.op.op_name(), node.args[0])?;
                    }
                    _ => {
                        if node.has_inline_imm1() {
                            write!(
                                f,
                                "{}.{} %v{}, {}",
                                node.ty.as_str(),
                                node.op.op_name(),
                                node.args[0],
                                node.inline_imm1()
                            )?;
                        } else {
                            write!(
                                f,
                                "{}.{} %v{}, %v{}",
                                node.ty.as_str(),
                                node.op.op_name(),
                                node.args[0],
                                node.args[1]
                            )?;
                        }
                    }
                }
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
            writeln!(
                f,
                "const @{}: [{} x i8], align={}",
                c.name,
                c.bytes.len(),
                c.attrs.align
            )?;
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
