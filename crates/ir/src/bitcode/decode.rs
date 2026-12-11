//! Binary `.obsbc` bitcode decoder (`decode_bitcode`).

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::bitcode::tags::*;
use crate::bitcode::{BitcodeError, BITCODE_MAGIC, BITCODE_VERSION};
use crate::func::Function;
use crate::meta::{
    Access, FnAttrs, InterpMode, KernelAttrs, KernelParam, KernelParamKind, MemSpace, ParamAttr,
    ShaderStage, SourceLoc, StageOutput, StageOutputKind, SymAttrs,
};
use crate::module::{ConstDef, DataReloc, ExternFn, GlobalDef, Module, SymKind, TlsDef};
use crate::node::{
    AsmOperand, AsmRegSpec, Block, BlockData, BrIfTarget, BrTableData, CallUnwindTarget,
    InlineAsmData, InstNode, Sym, Value,
};
use crate::opcode::Opcode;
use crate::target::Target;
use crate::types::Type;

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
    strings: Vec<String>,
    /// Format version of the stream being read (v1 lacks the GPU fields).
    version: u16,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            pos: 0,
            strings: Vec::new(),
            version: BITCODE_VERSION,
        }
    }

    fn err(&self, msg: impl Into<String>) -> BitcodeError {
        BitcodeError::new(self.pos, msg)
    }

    fn read_u8(&mut self) -> Result<u8, BitcodeError> {
        if self.pos >= self.bytes.len() {
            return Err(self.err("unexpected EOF reading u8"));
        }
        let b = self.bytes[self.pos];
        self.pos += 1;
        Ok(b)
    }

    fn read_u16(&mut self) -> Result<u16, BitcodeError> {
        if self.pos + 2 > self.bytes.len() {
            return Err(self.err("unexpected EOF reading u16"));
        }
        let v = u16::from_le_bytes([self.bytes[self.pos], self.bytes[self.pos + 1]]);
        self.pos += 2;
        Ok(v)
    }

    fn read_u64_le(&mut self) -> Result<u64, BitcodeError> {
        if self.pos + 8 > self.bytes.len() {
            return Err(self.err("unexpected EOF reading u64"));
        }
        let mut arr = [0u8; 8];
        arr.copy_from_slice(&self.bytes[self.pos..self.pos + 8]);
        self.pos += 8;
        Ok(u64::from_le_bytes(arr))
    }

    fn read_uvarint(&mut self) -> Result<u64, BitcodeError> {
        let mut out = 0u64;
        let mut shift = 0u32;
        for _ in 0..10 {
            let b = self.read_u8()?;
            out |= ((b & 0x7F) as u64) << shift;
            if (b & 0x80) == 0 {
                return Ok(out);
            }
            shift += 7;
        }
        Err(self.err("varint overflow"))
    }

    #[inline]
    fn read_svarint(&mut self) -> Result<i64, BitcodeError> {
        let z = self.read_uvarint()?;
        Ok(((z >> 1) as i64) ^ -((z & 1) as i64))
    }

    fn read_usize(&mut self) -> Result<usize, BitcodeError> {
        let v = self.read_uvarint()?;
        usize::try_from(v).map_err(|_| self.err("length exceeds usize"))
    }

    fn read_bytes(&mut self) -> Result<Vec<u8>, BitcodeError> {
        let len = self.read_usize()?;
        if self.pos.checked_add(len).is_none_or(|end| end > self.bytes.len()) {
            return Err(self.err("unexpected EOF reading byte slice"));
        }
        let out = self.bytes[self.pos..self.pos + len].to_vec();
        self.pos += len;
        Ok(out)
    }

    fn read_str(&mut self) -> Result<String, BitcodeError> {
        let id = self.read_usize()?;
        self.strings
            .get(id)
            .cloned()
            .ok_or_else(|| self.err(format!("string table index {id} out of bounds")))
    }

    fn read_opt_str(&mut self) -> Result<Option<String>, BitcodeError> {
        match self.read_u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.read_str()?)),
            b => Err(self.err(format!("invalid optional string tag {b}"))),
        }
    }

    fn read_bool(&mut self) -> Result<bool, BitcodeError> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            b => Err(self.err(format!("invalid bool tag {b}"))),
        }
    }

    fn read_relocs(&mut self) -> Result<Vec<DataReloc>, BitcodeError> {
        let n = self.read_usize()?;
        let mut out = Vec::with_capacity(n.min(4096));
        for _ in 0..n {
            let offset = self.read_uvarint()? as u32;
            let sym = Sym(self.read_uvarint()? as u32);
            let addend = self.read_svarint()?;
            out.push(DataReloc {
                offset,
                sym,
                addend,
            });
        }
        Ok(out)
    }

    fn read_sym_attrs(&mut self) -> Result<SymAttrs, BitcodeError> {
        let align = self.read_uvarint()? as u32;
        let visibility = decode_visibility(self.read_u8()?, self.pos)?;
        let used = self.read_bool()?;
        let section = self.read_opt_str()?;
        let space = if self.version >= 2 {
            let raw = self.read_u8()?;
            MemSpace::from_raw(raw).ok_or_else(|| self.err(format!("invalid MemSpace tag {raw}")))?
        } else {
            MemSpace::Generic
        };
        let fn_const = if self.version >= 4 && self.read_bool()? {
            let idx = self.read_uvarint()? as u32;
            let ty = decode_type(self.read_u8()?, self.pos)?;
            Some((idx, ty))
        } else {
            None
        };
        Ok(SymAttrs {
            align,
            visibility,
            section,
            used,
            space,
            fn_const,
        })
    }

    fn read_param_attrs(&mut self) -> Result<Vec<ParamAttr>, BitcodeError> {
        let n = self.read_usize()?;
        let mut out = Vec::with_capacity(n.min(256));
        for _ in 0..n {
            let ext = decode_arg_ext(self.read_u8()?, self.pos)?;
            let byval_size = self.read_uvarint()? as u32;
            let byval_align = self.read_uvarint()? as u16;
            out.push(ParamAttr {
                ext,
                byval_size,
                byval_align,
            });
        }
        Ok(out)
    }

    fn read_types(&mut self) -> Result<Vec<Type>, BitcodeError> {
        let n = self.read_usize()?;
        let mut out = Vec::with_capacity(n.min(256));
        for _ in 0..n {
            out.push(decode_type(self.read_u8()?, self.pos)?);
        }
        Ok(out)
    }

    fn read_values(&mut self) -> Result<Vec<Value>, BitcodeError> {
        let n = self.read_usize()?;
        let mut out = Vec::with_capacity(n.min(4096));
        for _ in 0..n {
            out.push(Value(self.read_uvarint()? as u32));
        }
        Ok(out)
    }

    fn read_asm_reg(&mut self) -> Result<AsmRegSpec, BitcodeError> {
        match self.read_u8()? {
            0 => Ok(AsmRegSpec::Reg),
            1 => Ok(AsmRegSpec::VecReg),
            2 => Ok(AsmRegSpec::Explicit(self.read_str()?)),
            b => Err(self.err(format!("invalid AsmRegSpec tag {b}"))),
        }
    }
}

/// Decodes a binary `.obsbc` byte buffer back into an [`ir::Module`](Module).
pub fn decode_bitcode(bytes: &[u8]) -> Result<Module, BitcodeError> {
    if bytes.len() < 8 {
        return Err(BitcodeError::new(0, "bitcode buffer shorter than 8-byte header"));
    }
    if bytes[0..4] != BITCODE_MAGIC {
        return Err(BitcodeError::new(0, "invalid .obsbc magic (expected \"OBSB\")"));
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version == 0 || version > BITCODE_VERSION {
        return Err(BitcodeError::new(
            4,
            format!("unsupported .obsbc version {version} (expected 1..={BITCODE_VERSION})"),
        ));
    }

    let mut r = Reader::new(bytes);
    r.version = version;
    r.pos = 8;

    // String table:
    let str_count = r.read_usize()?;
    let mut strings = Vec::with_capacity(str_count.min(4096));
    for _ in 0..str_count {
        let raw = r.read_bytes()?;
        let s = String::from_utf8(raw).map_err(|_| r.err("invalid UTF-8 in string table"))?;
        strings.push(s);
    }
    r.strings = strings;

    // 1. Module name & Target:
    let name = r.read_str()?;
    let arch = decode_arch(r.read_u8()?, r.pos)?;
    let os = decode_os(r.read_u8()?, r.pos)?;
    let abi = decode_abi(r.read_u8()?, r.pos)?;
    let endian = decode_endian(r.read_u8()?, r.pos)?;
    let ptr_bits = r.read_u8()?;
    let obj_format = decode_obj_format(r.read_u8()?, r.pos)?;
    let features = r.read_uvarint()?;
    let tls_model = decode_tls_model(r.read_u8()?, r.pos)?;
    let os_version = if r.version >= 2 {
        (r.read_u8()?, r.read_u8()?)
    } else {
        (0, 0)
    };
    let gpu = if r.version >= 3 { r.read_uvarint()? as u16 } else { 0 };
    let target = Target {
        arch,
        os,
        abi,
        endian,
        ptr_bits,
        obj_format,
        features,
        tls_model,
        os_version,
        gpu,
    };

    // 2. Source files & global_asm:
    let n_files = r.read_usize()?;
    let mut source_files = Vec::with_capacity(n_files.min(1024));
    for _ in 0..n_files {
        source_files.push(r.read_str()?);
    }
    let n_gasm = r.read_usize()?;
    let mut global_asm = Vec::with_capacity(n_gasm.min(256));
    for _ in 0..n_gasm {
        global_asm.push(r.read_str()?);
    }

    // 3. Consts:
    let n_consts = r.read_usize()?;
    let mut consts = Vec::with_capacity(n_consts.min(4096));
    for _ in 0..n_consts {
        consts.push(ConstDef {
            name: r.read_str()?,
            bytes: r.read_bytes()?,
            relocs: r.read_relocs()?,
            attrs: r.read_sym_attrs()?,
        });
    }

    // 4. Globals:
    let n_globals = r.read_usize()?;
    let mut globals = Vec::with_capacity(n_globals.min(4096));
    for _ in 0..n_globals {
        globals.push(GlobalDef {
            name: r.read_str()?,
            ty: decode_type(r.read_u8()?, r.pos)?,
            init_bits: r.read_uvarint()?,
            bytes: r.read_bytes()?,
            relocs: r.read_relocs()?,
            linkage: decode_linkage(r.read_u8()?, r.pos)?,
            is_readonly: r.read_bool()?,
            attrs: r.read_sym_attrs()?,
        });
    }

    // 5. TLS vars:
    let n_tls = r.read_usize()?;
    let mut tls_vars = Vec::with_capacity(n_tls.min(1024));
    for _ in 0..n_tls {
        tls_vars.push(TlsDef {
            name: r.read_str()?,
            ty: decode_type(r.read_u8()?, r.pos)?,
            init_bits: r.read_uvarint()?,
            bytes: r.read_bytes()?,
            relocs: r.read_relocs()?,
            linkage: decode_linkage(r.read_u8()?, r.pos)?,
            attrs: r.read_sym_attrs()?,
        });
    }

    // 6. Extern functions:
    let n_ext = r.read_usize()?;
    let mut extern_fns = Vec::with_capacity(n_ext.min(4096));
    for _ in 0..n_ext {
        extern_fns.push(ExternFn {
            name: r.read_str()?,
            call_conv: decode_call_conv(r.read_u8()?, r.pos)?,
            params: r.read_types()?,
            returns: r.read_types()?,
            is_variadic: r.read_bool()?,
            param_attrs: r.read_param_attrs()?,
            ret_ext: decode_arg_ext(r.read_u8()?, r.pos)?,
        });
    }

    // 7. Functions:
    let n_fns = r.read_usize()?;
    let mut functions = Vec::with_capacity(n_fns.min(4096));
    for _ in 0..n_fns {
        functions.push(decode_function(&mut r)?);
    }

    // 8. Symbol table:
    let n_syms = r.read_usize()?;
    let mut symbols = Vec::with_capacity(n_syms.min(4096));
    for _ in 0..n_syms {
        let sname = r.read_str()?;
        let kind = match r.read_u8()? {
            0 => SymKind::Const(r.read_usize()?),
            1 => SymKind::Global(r.read_usize()?),
            2 => SymKind::Tls(r.read_usize()?),
            3 => SymKind::ExternFn(r.read_usize()?),
            4 => SymKind::Function(r.read_usize()?),
            tag => return Err(r.err(format!("invalid SymKind tag {tag}"))),
        };
        symbols.push((sname, kind));
    }

    Ok(Module {
        name,
        target,
        source_files,
        consts,
        globals,
        tls_vars,
        extern_fns,
        functions,
        symbols,
        global_asm,
        symbol_index: Default::default(),
    })
}

fn decode_function(r: &mut Reader<'_>) -> Result<Function, BitcodeError> {
    let name = r.read_str()?;
    let linkage = decode_linkage(r.read_u8()?, r.pos)?;
    let call_conv = decode_call_conv(r.read_u8()?, r.pos)?;

    let inline = decode_inline_attr(r.read_u8()?, r.pos)?;
    let opt = decode_opt_attr(r.read_u8()?, r.pos)?;
    let visibility = decode_visibility(r.read_u8()?, r.pos)?;
    let bool_bits = r.read_u8()?;
    let align = r.read_u16()?;
    let section = r.read_opt_str()?;
    let param_attrs = r.read_param_attrs()?;
    let ret_ext = decode_arg_ext(r.read_u8()?, r.pos)?;
    let kernel = if r.version >= 2 && r.read_bool()? {
        let stage = if r.version >= 4 {
            let sr = r.read_u8()?;
            ShaderStage::from_raw(sr).ok_or_else(|| r.err(format!("invalid ShaderStage tag {sr}")))?
        } else {
            ShaderStage::Compute
        };
        let max_threads = r.read_uvarint()? as u32;
        let n = r.read_usize()?;
        let mut params = Vec::with_capacity(n.min(256));
        for _ in 0..n {
            let raw = r.read_u8()?;
            let space = MemSpace::from_raw(raw & 0x0f).ok_or_else(|| r.err(format!("invalid MemSpace tag {raw}")))?;
            let kind_raw = raw >> 4;
            let kind = if kind_raw == 0 && !matches!(space, MemSpace::Generic) {
                KernelParamKind::Buffer
            } else {
                KernelParamKind::from_raw(kind_raw).ok_or_else(|| r.err(format!("invalid KernelParamKind tag {kind_raw}")))?
            };
            let elem = decode_type(r.read_u8()?, r.pos)?;
            let acc_raw = r.read_u8()?;
            let access = Access::from_raw(acc_raw & 0x0f)
                .ok_or_else(|| r.err(format!("invalid Access tag {acc_raw}")))?;
            let interp = InterpMode::from_raw(acc_raw >> 4)
                .ok_or_else(|| r.err(format!("invalid InterpMode tag {}", acc_raw >> 4)))?;
            let loc = if r.version >= 4 { r.read_u16()? } else { 0 };
            params.push(KernelParam { kind, space, elem, access, loc, interp });
        }
        let mut outputs = Vec::new();
        if r.version >= 4 {
            let no = r.read_usize()?;
            outputs.reserve(no.min(64));
            for _ in 0..no {
                let kr = r.read_u8()?;
                let kind = StageOutputKind::from_raw(kr)
                    .ok_or_else(|| r.err(format!("invalid StageOutputKind tag {kr}")))?;
                let loc = r.read_u16()?;
                let ty = decode_type(r.read_u8()?, r.pos)?;
                outputs.push(StageOutput { kind, loc, ty });
            }
        }
        Some(KernelAttrs { stage, params, outputs, max_threads })
    } else {
        None
    };

    let attrs = FnAttrs {
        inline,
        opt,
        visibility,
        cold: (bool_bits & (1 << 0)) != 0,
        noreturn: (bool_bits & (1 << 1)) != 0,
        no_prologue: (bool_bits & (1 << 2)) != 0,
        variadic: (bool_bits & (1 << 3)) != 0,
        align,
        section,
        param_attrs,
        ret_ext,
        kernel,
        visible: (bool_bits & (1 << 4)) != 0,
    };

    let param_types = r.read_types()?;
    let return_types = r.read_types()?;

    let n_insts = r.read_usize()?;
    let mut insts = Vec::with_capacity(n_insts.min(8192));
    for _ in 0..n_insts {
        let op_raw = r.read_u8()?;
        let op = Opcode::from_u8(op_raw)
            .ok_or_else(|| r.err(format!("invalid Opcode tag {op_raw}")))?;
        let ty = decode_type(r.read_u8()?, r.pos)?;
        let mask = r.read_u8()?;
        let subop = if (mask & (1 << 0)) != 0 { r.read_u8()? } else { 0 };
        let flags = if (mask & (1 << 1)) != 0 { r.read_u8()? } else { 0 };
        let use_count = if (mask & (1 << 2)) != 0 {
            r.read_uvarint()? as u16
        } else {
            0
        };
        let aux16 = if (mask & (1 << 3)) != 0 {
            r.read_svarint()? as i16
        } else {
            0
        };
        let a0 = if (mask & (1 << 4)) != 0 {
            r.read_uvarint()? as u32
        } else {
            0
        };
        let a1 = if (mask & (1 << 5)) != 0 {
            r.read_uvarint()? as u32
        } else {
            0
        };
        insts.push(InstNode {
            op,
            ty,
            subop,
            flags,
            use_count,
            aux16,
            args: [a0, a1],
        });
    }

    let n_blocks = r.read_usize()?;
    let mut blocks = Vec::with_capacity(n_blocks.min(4096));
    for _ in 0..n_blocks {
        blocks.push(BlockData {
            name: r.read_str()?,
            params: r.read_values()?,
            insts: r.read_values()?,
            unroll_hint: r.read_u8()?,
        });
    }
    let current_block = Block(r.read_uvarint()? as u32);

    let n_cp = r.read_usize()?;
    let mut const_pool = Vec::with_capacity(n_cp.min(4096));
    for _ in 0..n_cp {
        const_pool.push(r.read_u64_le()?);
    }

    let n_vl = r.read_usize()?;
    let mut value_lists = Vec::with_capacity(n_vl.min(4096));
    for _ in 0..n_vl {
        value_lists.push(r.read_values()?);
    }

    let n_bi = r.read_usize()?;
    let mut br_if_targets = Vec::with_capacity(n_bi.min(4096));
    for _ in 0..n_bi {
        br_if_targets.push(BrIfTarget {
            then_bb: Block(r.read_uvarint()? as u32),
            then_args: r.read_values()?,
            else_bb: Block(r.read_uvarint()? as u32),
            else_args: r.read_values()?,
        });
    }

    let n_bt = r.read_usize()?;
    let mut br_tables = Vec::with_capacity(n_bt.min(1024));
    for _ in 0..n_bt {
        let default_bb = Block(r.read_uvarint()? as u32);
        let n_cases = r.read_usize()?;
        let mut cases = Vec::with_capacity(n_cases.min(4096));
        for _ in 0..n_cases {
            let val = r.read_uvarint()?;
            let bb = Block(r.read_uvarint()? as u32);
            cases.push((val, bb));
        }
        br_tables.push(BrTableData { default_bb, cases });
    }

    let n_cu = r.read_usize()?;
    let mut call_unwinds = Vec::with_capacity(n_cu.min(1024));
    for _ in 0..n_cu {
        let sym = Sym(r.read_uvarint()? as u32);
        let callee_ptr = match r.read_u8()? {
            0 => None,
            1 => Some(Value(r.read_uvarint()? as u32)),
            b => return Err(r.err(format!("invalid callee_ptr tag {b}"))),
        };
        call_unwinds.push(CallUnwindTarget {
            sym,
            callee_ptr,
            args: r.read_values()?,
            normal_bb: Block(r.read_uvarint()? as u32),
            normal_args: r.read_values()?,
            unwind_bb: Block(r.read_uvarint()? as u32),
            unwind_args: r.read_values()?,
        });
    }

    let n_asm = r.read_usize()?;
    let mut inline_asms = Vec::with_capacity(n_asm.min(1024));
    for _ in 0..n_asm {
        let template = r.read_str()?;
        let n_ops = r.read_usize()?;
        let mut operands = Vec::with_capacity(n_ops.min(256));
        for _ in 0..n_ops {
            let op = match r.read_u8()? {
                0 => AsmOperand::In {
                    reg: r.read_asm_reg()?,
                    val: Value(r.read_uvarint()? as u32),
                },
                1 => AsmOperand::Out {
                    reg: r.read_asm_reg()?,
                    ty: decode_type(r.read_u8()?, r.pos)?,
                    late: r.read_bool()?,
                },
                2 => AsmOperand::InOut {
                    reg: r.read_asm_reg()?,
                    in_val: Value(r.read_uvarint()? as u32),
                    ty: decode_type(r.read_u8()?, r.pos)?,
                    late: r.read_bool()?,
                },
                3 => AsmOperand::Const(r.read_svarint()?),
                4 => AsmOperand::Sym(Sym(r.read_uvarint()? as u32)),
                5 => AsmOperand::Label(Block(r.read_uvarint()? as u32)),
                tag => return Err(r.err(format!("invalid AsmOperand tag {tag}"))),
            };
            operands.push(op);
        }
        let n_clob = r.read_usize()?;
        let mut clobbers = Vec::with_capacity(n_clob.min(256));
        for _ in 0..n_clob {
            clobbers.push(r.read_str()?);
        }
        let clobber_abi = match r.read_u8()? {
            0 => None,
            1 => Some(decode_call_conv(r.read_u8()?, r.pos)?),
            b => return Err(r.err(format!("invalid clobber_abi tag {b}"))),
        };
        let options = r.read_u16()?;
        inline_asms.push(InlineAsmData {
            template,
            operands,
            clobbers,
            clobber_abi,
            options,
        });
    }

    let n_locs = r.read_usize()?;
    let mut locs = Vec::with_capacity(n_locs.min(8192));
    let mut prev = SourceLoc::NONE;
    for _ in 0..n_locs {
        match r.read_u8()? {
            0 => locs.push(prev),
            1 => {
                let loc = SourceLoc {
                    file_id: r.read_uvarint()? as u16,
                    line: r.read_uvarint()? as u32,
                    col: r.read_uvarint()? as u16,
                };
                prev = loc;
                locs.push(loc);
            }
            b => return Err(r.err(format!("invalid SourceLoc tag {b}"))),
        }
    }
    let active_loc = SourceLoc {
        file_id: r.read_uvarint()? as u16,
        line: r.read_uvarint()? as u32,
        col: r.read_uvarint()? as u16,
    };

    let n_cpa = r.read_usize()?;
    let mut call_param_attrs = Vec::with_capacity(n_cpa.min(1024));
    for _ in 0..n_cpa {
        let v = Value(r.read_uvarint()? as u32);
        let pa = r.read_param_attrs()?;
        call_param_attrs.push((v, pa));
    }

    let mut wide_aux = Vec::new();
    let mut wide_aux_slots = alloc::collections::BTreeMap::new();
    if r.version >= 5 {
        let n = r.read_usize()?;
        if n > crate::node::InstNode::AUX_WIDE_BASE as usize {
            return Err(r.err(format!("{n} wide third operands; at most 32768 fit")));
        }
        for slot in 0..n {
            let v = r.read_uvarint()? as u32;
            wide_aux.push(v);
            wide_aux_slots.entry(v).or_insert(slot as u16);
        }
    }

    Ok(Function {
        name,
        linkage,
        call_conv,
        attrs,
        param_types,
        return_types,
        insts,
        blocks,
        current_block,
        const_pool,
        value_lists,
        br_if_targets,
        br_tables,
        call_unwinds,
        inline_asms,
        locs,
        active_loc,
        call_param_attrs,
        wide_aux,
        wide_aux_slots,
    })
}

