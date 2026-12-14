//! Per-instruction `.obs` text formatting (`Function::fmt_inst`).

use core::fmt::{self, Write};
use crate::func::Function;
use crate::meta::BranchHint;
use crate::module::Module;
use crate::node::{InstNode, Sym, Value};
use crate::opcode::{IntCC, LoadExtKind, Opcode, TrapReason};
use crate::types::Type;

use super::{
    fmt_asm_reg, fmt_atomic_rmw_op, fmt_block_args, fmt_escaped_str, fmt_mem_order,
    fmt_return_types,
};

impl Function {
    /// `aux16` as printed: a third operand's value number, else the raw field.
    fn aux_shown(&self, node: &InstNode) -> u32 {
        if node.has_aux_value() { self.aux_value(node).0 } else { node.aux16 as u16 as u32 }
    }

    /// `(%v1, %v2 byval(16, 8), %v3 sext)`: the arguments, with any per-call ABI attributes.
    /// A variadic call marks where its fixed arguments end: `(%v1, ..., %v2)`.
    fn fmt_call_args(&self, f: &mut fmt::Formatter<'_>, call: Value, args: &[Value]) -> fmt::Result {
        let attrs = self.call_param_attrs(call);
        let node = self.insts[call.index()];
        let fixed = (matches!(node.op, Opcode::Call | Opcode::CallIndirect) && node.subop & 0x80 != 0)
            .then_some((node.subop & 0x7f) as usize);
        if args.is_empty() && attrs.is_empty() && fixed.is_none() {
            return Ok(());
        }
        f.write_char('(')?;
        for (i, v) in args.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            if fixed == Some(i) {
                f.write_str("..., ")?;
            }
            write!(f, "%v{}", v.0)?;
            super::fmt_param_attr(f, attrs.get(i).copied().unwrap_or(crate::meta::ParamAttr::NONE))?;
        }
        if fixed.is_some_and(|n| n >= args.len()) {
            f.write_str(if args.is_empty() { "..." } else { ", ..." })?;
        }
        f.write_char(')')
    }

    /// ` -> ty` or ` -> (ty, ty)` for a call with results.
    fn fmt_call_results(&self, f: &mut fmt::Formatter<'_>, call: Value, node: &InstNode) -> fmt::Result {
        if node.ty == Type::Void {
            return Ok(());
        }
        let mut rts = alloc::vec![node.ty];
        for extra in self.extra_result_values(call) {
            rts.push(self.insts[extra.index()].ty);
        }
        fmt_return_types(f, &rts)
    }

    pub(super) fn fmt_inst(
        &self,
        f: &mut fmt::Formatter<'_>,
        module: Option<&Module>,
        inst_val: Value,
        node: &InstNode,
    ) -> fmt::Result {
                match node.op {
                    Opcode::Const => {
                        if node.ty == Type::I128 {
                            let bits = self.const_bits_i128(inst_val).unwrap_or(0);
                            write!(f, "i128.const {}", bits as i128)?;
                        } else if node.ty.is_float() {
                            // Finite values print as decimal literals that parse back to the
                            // same bits; infinities and NaNs print as their bit pattern.
                            let bits = self.const_bits(inst_val).unwrap_or(0);
                            let ty = node.ty.as_str();
                            let (finite, value) = match node.ty {
                                Type::F16 => {
                                    let v = crate::types::f16_bits_to_f32(bits as u16);
                                    (v.is_finite(), alloc::format!("{v:?}"))
                                }
                                Type::Bf16 => {
                                    let v = crate::types::bf16_bits_to_f32(bits as u16);
                                    (v.is_finite(), alloc::format!("{v:?}"))
                                }
                                Type::F32 => {
                                    let v = f32::from_bits(bits as u32);
                                    (v.is_finite(), alloc::format!("{v:?}"))
                                }
                                _ => {
                                    let v = f64::from_bits(bits);
                                    (v.is_finite(), alloc::format!("{v:?}"))
                                }
                            };
                            if finite {
                                write!(f, "{ty}.const {value}")?;
                            } else {
                                write!(f, "{ty}.const 0x{bits:x}")?;
                            }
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
                    Opcode::FCmp => {
                        let cc = crate::opcode::FloatCC::from_raw(node.subop).unwrap_or(crate::opcode::FloatCC::Eq);
                        let lhs_ty = self.insts[node.args[0] as usize].ty;
                        write!(f, "{}.cmp.{} %v{}, %v{}", lhs_ty.as_str(), cc.as_str(), node.args[0], node.args[1])?;
                    }
                    Opcode::V128Splat
                    | Opcode::V128ExtractLane
                    | Opcode::V128ReplaceLane
                    | Opcode::V128Add
                    | Opcode::V128Sub
                    | Opcode::V128Mul
                    | Opcode::V128Fma
                    | Opcode::V128Bitselect
                    | Opcode::V128Bitmask
                    | Opcode::V128ReduceAdd
                    | Opcode::V128ReduceMin
                    | Opcode::V128ReduceMax
                    | Opcode::V128Swizzle
                    | Opcode::V128Shuffle => {
                        let lane_opt = crate::types::SimdLane::from_raw(node.subop & 0x7f);
                        let lane = lane_opt.map_or("?", crate::types::SimdLane::as_str);
                        let is_float = lane_opt.is_some_and(crate::types::SimdLane::is_float);
                        let vty = match node.op {
                            Opcode::V128Bitselect | Opcode::V128Swizzle | Opcode::V128Shuffle => node.ty.as_str(),
                            _ => lane_opt.map_or("v128", |l| l.vec_type().as_str()),
                        };
                        let (a, b) = (node.args[0], node.args[1]);
                        let c = self.aux_shown(node);
                        match node.op {
                            Opcode::V128Splat | Opcode::V128Bitmask | Opcode::V128ReduceAdd => {
                                write!(f, "{vty}.{}.{lane} %v{a}", node.op.op_name())?;
                            }
                            Opcode::V128ReduceMin | Opcode::V128ReduceMax => {
                                let sign = match (is_float, node.subop & 0x80 != 0) {
                                    (true, _) => "",
                                    (false, true) => ".s",
                                    (false, false) => ".u",
                                };
                                write!(f, "{vty}.{}.{lane}{sign} %v{a}", node.op.op_name())?;
                            }
                            Opcode::V128ExtractLane => write!(f, "{vty}.extract_lane.{lane} %v{a}, {c}")?,
                            Opcode::V128ReplaceLane => write!(f, "{vty}.replace_lane.{lane} %v{a}, %v{b}, {c}")?,
                            Opcode::V128Fma => write!(f, "{vty}.fma.{lane} %v{a}, %v{b}, %v{c}")?,
                            Opcode::V128Bitselect => write!(f, "{vty}.bitselect %v{c}, %v{a}, %v{b}")?,
                            Opcode::V128Swizzle => write!(f, "{vty}.swizzle %v{a}, %v{b}")?,
                            Opcode::V128Shuffle => {
                                let at = c as usize;
                                let lo = self.const_pool.get(at).copied().unwrap_or(0).to_le_bytes();
                                let hi = self.const_pool.get(at + 1).copied().unwrap_or(0).to_le_bytes();
                                let n = match node.ty {
                                    Type::V32 => 4,
                                    Type::V64 => 8,
                                    _ => 16,
                                };
                                write!(f, "{vty}.shuffle %v{a}, %v{b}, [")?;
                                for (i, byte) in lo.iter().chain(&hi).take(n).enumerate() {
                                    if i > 0 {
                                        f.write_str(", ")?;
                                    }
                                    write!(f, "{byte}")?;
                                }
                                f.write_str("]")?;
                            }
                            _ => write!(f, "{vty}.{}.{lane} %v{a}, %v{b}", node.op.op_name())?,
                        }
                    }
                    Opcode::AddCarry | Opcode::SubBorrow | Opcode::Fshl | Opcode::Fshr => {
                        write!(
                            f,
                            "{}.{} %v{}, %v{}, %v{}",
                            node.ty.as_str(),
                            node.op.op_name(),
                            node.args[0],
                            node.args[1],
                            self.aux_shown(node)
                        )?;
                    }
                    Opcode::FFma => {
                        write!(
                            f,
                            "{}.fma %v{}, %v{}, %v{}",
                            node.ty.as_str(),
                            node.args[0],
                            node.args[1],
                            self.aux_shown(node)
                        )?;
                    }
                    Opcode::Select => {
                        write!(
                            f,
                            "{}.select %v{}, %v{}, %v{}",
                            node.ty.as_str(),
                            self.aux_shown(node),
                            node.args[0],
                            node.args[1]
                        )?;
                    }
                    Opcode::Load => {
                        write!(f, "{}.load %v{}", node.ty.as_str(), node.args[0])?;
                        if node.aux16 != 0 {
                            write!(f, ", offset={}", node.aux16)?;
                        }
                        if let Some(a) = node.explicit_align() {
                            write!(f, ", align={a}")?;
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
                        if let Some(a) = node.explicit_align() {
                            write!(f, ", align={a}")?;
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
                        if let Some(a) = node.explicit_align() {
                            write!(f, ", align={a}")?;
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
                            self.aux_shown(node)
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
                        if op.is_some_and(crate::opcode::GpuOp::is_barrier) {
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
                    Opcode::TargetIntrinsic => {
                        let id = node.aux16 as u16; // catalog id
                        let name = crate::intrinsics::lookup_by_id(id).map_or("intrinsic.invalid", |d| d.name);
                        f.write_str(name)?;
                        let args = &self.value_lists[node.args[0] as usize];
                        for (i, a) in args.iter().enumerate() {
                            write!(f, "{}%v{}", if i == 0 { " " } else { ", " }, a.0)?;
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
                        self.fmt_call_args(f, inst_val, args)?;
                        self.fmt_call_results(f, inst_val, node)?;
                    }
                    Opcode::MemPrefetch => write!(f, "mem.prefetch %v{}", node.args[0])?,
                    Opcode::FrameAddr => f.write_str("frame.addr")?,
                    Opcode::ReturnAddr => f.write_str("frame.return_addr")?,
                    Opcode::StackAllocDyn => write!(f, "stack.alloc_dyn %v{}, align={}", node.args[0], node.args[1])?,
                    Opcode::SpinHint => f.write_str("cpu.spin_hint")?,
                    Opcode::TailCall => {
                        let sym = Sym(node.args[0]);
                        if let Some(m) = module {
                            write!(f, "tailcall @{}", m.symbol_name(sym))?;
                        } else {
                            write!(f, "tailcall @sym{}", sym.0)?;
                        }
                        self.fmt_call_args(f, inst_val, &self.value_lists[node.args[1] as usize])?;
                    }
                    Opcode::TailCallIndirect => {
                        write!(f, "tailcall.indirect %v{}", node.args[0])?;
                        self.fmt_call_args(f, inst_val, &self.value_lists[node.args[1] as usize])?;
                    }
                    Opcode::CallIndirect => {
                        let args = &self.value_lists[node.args[1] as usize];
                        write!(f, "call.indirect %v{}", node.args[0])?;
                        self.fmt_call_args(f, inst_val, args)?;
                        self.fmt_call_results(f, inst_val, node)?;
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
                        self.fmt_call_args(f, inst_val, &u.args)?;
                        if node.has_second_result() {
                            f.write_str(" : (")?;
                            write!(f, "{}", node.ty.as_str())?;
                            for extra in self.extra_result_values(inst_val) {
                                write!(f, ", {}", self.insts[extra.index()].ty.as_str())?;
                            }
                            f.write_char(')')?;
                        } else if node.ty != Type::Void {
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
                    Opcode::MemCopy | Opcode::MemFill => {
                        let name = match (node.op, node.subop) {
                            (Opcode::MemFill, _) => "mem.fill",
                            (_, 0) => "mem.copy",
                            _ => "mem.move",
                        };
                        let len = self.aux_shown(node);
                        if node.has_inline_imm1() {
                            write!(f, "{name} %v{}, %v{}, {}", node.args[0], node.args[1], len as u16)?;
                        } else {
                            write!(f, "{name} %v{}, %v{}, %v{len}", node.args[0], node.args[1])?;
                        }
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
                            5 => TrapReason::ThreadExit,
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
        Ok(())
    }
}
