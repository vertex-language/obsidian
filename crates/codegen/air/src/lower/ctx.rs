//! Module-wide AIR lowering context: type mapping, globals, function constants, and declarations.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use obsidian_ir as ir;
use obsidian_ir::SymKind;
use obsidian_llvm_bc::{self as bc, FuncId, GlobalId, TypeId};

use crate::spaces::{self, Spaces, CONSTANT, DEVICE, GROUP, THREAD};
use crate::{AirError, AirOptions};
use super::builtins::{Builtin, BuiltinUse};

pub struct Ctx<'a> {
    pub ir: &'a ir::Module,
    pub m: bc::Module,
    pub spaces: Spaces,
    pub opts: &'a AirOptions,
    pub builtins: BuiltinUse,
    /// IR function index → AIR function.
    pub funcs: Vec<Option<FuncId>>,
    /// IR extern function index → AIR declaration.
    pub externs: BTreeMap<usize, FuncId>,
    /// IR symbol index → AIR global.
    pub globals: BTreeMap<usize, GlobalId>,
    /// Function constants to emit in `!air.function_constants`: `(global, index, ir_ty, name)`.
    pub fn_consts: Vec<(GlobalId, u32, ir::Type, String)>,
    /// Constexpr read sampler global (`@__air_sampler_state`), created on first `air.get_read_sampler`.
    pub sampler_state: Option<GlobalId>,
    pub air: (u16, u16),
    pub msl: (u16, u16),
}

impl Ctx<'_> {
    pub fn tex2d_type(&mut self) -> TypeId {
        self.m.struct_type(Some(String::from("struct._texture_2d_t")), Vec::new(), true)
    }

    pub fn sampler_type(&mut self) -> TypeId {
        self.m.struct_type(Some(String::from("struct._sampler_t")), Vec::new(), true)
    }

    pub fn get_sampler_state(&mut self) -> GlobalId {
        if let Some(g) = self.sampler_state {
            return g;
        }
        let i64t = self.m.int(64);
        // Nearest filter, clamp-to-edge, normalized coordinates (matches `constexpr sampler(filter::nearest, address::clamp_to_edge)`).
        let bc::Value::Const(init) = self.m.const_int(i64t, -9188470239253755319i64) else { unreachable!() };
        let g = self.m.add_global(bc::Global {
            name: String::from("__air_sampler_state"),
            elem: i64t,
            space: CONSTANT,
            init: Some(init),
            constant: true,
            internal: true,
            align: 8,
        });
        self.sampler_state = Some(g);
        g
    }
    /// The AIR type of an IR value type; pointers are `i8 addrspace(space)*`.
    pub fn scalar(&mut self, ty: ir::Type, space: u32, func: &str) -> Result<TypeId, AirError> {
        Ok(match ty {
            ir::Type::Void => self.m.void(),
            ir::Type::I1 => self.m.int(1),
            ir::Type::I8 => self.m.int(8),
            ir::Type::I16 => self.m.int(16),
            ir::Type::I32 => self.m.int(32),
            ir::Type::I64 => self.m.int(64),
            ir::Type::F16 => self.m.half(),
            ir::Type::Bf16 => {
                if self.air < (2, 6) {
                    return Err(AirError::in_func(
                        func,
                        "bf16 needs macOS 14 / MSL 3.1 or later (AIR 2.6+)",
                    ));
                }
                self.m.bfloat()
            }
            ir::Type::F32 => self.m.float(),
            ir::Type::Ptr => {
                let i8t = self.m.int(8);
                self.m.ptr(i8t, space)
            }
            ir::Type::F64 => return Err(AirError::in_func(func, "Apple GPUs have no f64")),
            ir::Type::I128 => return Err(AirError::in_func(func, "AIR lowering does not support i128")),
            // Canonical carrier shape per vector width; each op bitcasts to its lanes' shape.
            ir::Type::V32 => {
                let i16t = self.m.int(16);
                self.m.vector(i16t, 2)
            }
            ir::Type::V64 => {
                let i32t = self.m.int(32);
                self.m.vector(i32t, 2)
            }
            ir::Type::V128 => {
                let i32t = self.m.int(32);
                self.m.vector(i32t, 4)
            }
            ir::Type::Handle => {
                return Err(AirError::in_func(
                    func,
                    "handle type is only valid inside functions via target intrinsics",
                ));
            }
        })
    }

    /// Declares an IR `extern fn` as an external AIR function declaration.
    pub fn declare_extern(&mut self, ei: usize, caller: &str) -> Result<FuncId, AirError> {
        if let Some(&fid) = self.externs.get(&ei) {
            return Ok(fid);
        }
        let ext = &self.ir.extern_fns[ei];
        let mut params = Vec::with_capacity(ext.params.len());
        for &t in &ext.params {
            let ty = self.scalar(t, DEVICE, caller)?;
            params.push(bc::Param { ty, name: None });
        }
        let ret = match ext.returns.as_slice() {
            [] => self.m.void(),
            [t] => self.scalar(*t, DEVICE, caller)?,
            many => {
                let mut fields = Vec::with_capacity(many.len());
                for &t in many {
                    fields.push(self.scalar(t, DEVICE, caller)?);
                }
                self.m.struct_type(None, fields, false)
            }
        };
        let fid = self.m.add_function(bc::Function {
            name: ext.name.clone(),
            ret,
            params,
            blocks: Vec::new(),
            insts: Vec::new(),
            attrs: Vec::new(),
        });
        self.externs.insert(ei, fid);
        Ok(fid)
    }

    /// The AIR global for an IR data symbol, made on first use.
    pub fn global(&mut self, sym: usize) -> Result<GlobalId, String> {
        if let Some(&g) = self.globals.get(&sym) {
            return Ok(g);
        }
        let space = spaces::sym_space(self.ir, ir::Sym(sym as u32))?;
        let (name, kind) = self.ir.symbols[sym].clone();
        let i8t = self.m.int(8);
        if let SymKind::Const(i) = kind {
            if let Some((fc_idx, fc_ty)) = self.ir.consts[i].attrs.fn_const {
                let elem_ty = self
                    .scalar(if fc_ty == ir::Type::I1 { ir::Type::I8 } else { fc_ty }, THREAD, &name)
                    .map_err(|e| e.msg)?;
                let bc::Value::Const(undef) = self.m.undef(elem_ty) else { unreachable!() };
                let align = self.ir.consts[i].attrs.align.max(self.m.align_of(elem_ty) as u32);
                let g = self.m.add_global(bc::Global {
                    name: name.clone(),
                    elem: elem_ty,
                    space: CONSTANT,
                    init: Some(undef),
                    constant: true,
                    internal: true,
                    align,
                });
                self.globals.insert(sym, g);
                self.fn_consts.push((g, fc_idx, fc_ty, name));
                return Ok(g);
            }
        }
        let (bytes, align, relocs) = match kind {
            SymKind::Const(i) => {
                let c = &self.ir.consts[i];
                (c.bytes.clone(), c.attrs.align, c.relocs.clone())
            }
            SymKind::Global(i) => {
                let g = &self.ir.globals[i];
                // Scalar globals keep their value in `init_bits`.
                let bytes = if g.bytes.is_empty() && g.ty != ir::Type::Ptr {
                    let n = usize::from(g.ty.fixed_bits().unwrap_or(0).div_ceil(8));
                    g.init_bits.to_le_bytes()[..n.min(8)].to_vec()
                } else {
                    g.bytes.clone()
                };
                (bytes, g.attrs.align, g.relocs.clone())
            }
            _ => unreachable!("sym_space accepts only data"),
        };
        if !relocs.is_empty() {
            // Build a packed struct constant interleaving raw byte slices and address constants.
            let mut sorted = relocs;
            sorted.sort_by_key(|r| r.offset);
            let mut field_tys = Vec::new();
            let mut field_vals = Vec::new();
            let mut pos = 0usize;
            for r in sorted {
                let off = r.offset as usize;
                if off > pos {
                    let slice = &bytes[pos..off.min(bytes.len())];
                    let arr = self.m.array(i8t, slice.len() as u64);
                    let elems: Vec<bc::ConstId> = slice
                        .iter()
                        .map(|&b| {
                            let bc::Value::Const(c) = self.m.const_int(i8t, i64::from(b)) else { unreachable!() };
                            c
                        })
                        .collect();
                    field_tys.push(arr);
                    field_vals.push(self.m.aggregate(arr, elems));
                }
                let target_sym = r.sym.index();
                let (pty, cid) = match self.ir.symbols[target_sym].1 {
                    SymKind::Function(fi) => {
                        let fid = self.funcs[fi].ok_or_else(|| format!("reloc to unlowered function @{}", self.ir.symbols[target_sym].0))?;
                        let pt = self.m.ptr(i8t, THREAD);
                        let c = self.m.constant(bc::Const { ty: pt, kind: bc::ConstKind::FuncAddr(fid) });
                        (pt, c)
                    }
                    SymKind::ExternFn(ei) => {
                        let fid = self.declare_extern(ei, &name).map_err(|e| e.msg)?;
                        let pt = self.m.ptr(i8t, THREAD);
                        let c = self.m.constant(bc::Const { ty: pt, kind: bc::ConstKind::FuncAddr(fid) });
                        (pt, c)
                    }
                    _ => {
                        let tg = self.global(target_sym)?;
                        let tspace = self.m.globals[tg.0 as usize].space;
                        let pt = self.m.ptr(i8t, tspace);
                        let c = self.m.constant(bc::Const {
                            ty: pt,
                            kind: bc::ConstKind::GlobalAddr { global: tg, offset: r.addend },
                        });
                        (pt, c)
                    }
                };
                field_tys.push(pty);
                field_vals.push(cid);
                pos = off + 8;
            }
            if pos < bytes.len() {
                let slice = &bytes[pos..];
                let arr = self.m.array(i8t, slice.len() as u64);
                let elems: Vec<bc::ConstId> = slice
                    .iter()
                    .map(|&b| {
                        let bc::Value::Const(c) = self.m.const_int(i8t, i64::from(b)) else { unreachable!() };
                        c
                    })
                    .collect();
                field_tys.push(arr);
                field_vals.push(self.m.aggregate(arr, elems));
            }
            let sty = self.m.struct_type_packed(None, field_tys, false, true);
            let init = self.m.aggregate(sty, field_vals);
            let g = self.m.add_global(bc::Global {
                name,
                elem: sty,
                space,
                init: Some(init),
                constant: space == CONSTANT,
                internal: true,
                align: align.max(8),
            });
            self.globals.insert(sym, g);
            return Ok(g);
        }
        let arr = self.m.array(i8t, bytes.len() as u64);
        let init = if space == GROUP {
            let bc::Value::Const(c) = self.m.undef(arr) else { unreachable!() };
            c
        } else {
            let elems: Vec<bc::ConstId> = bytes
                .iter()
                .map(|&b| {
                    let bc::Value::Const(c) = self.m.const_int(i8t, i64::from(b)) else { unreachable!() };
                    c
                })
                .collect();
            self.m.aggregate(arr, elems)
        };
        let g = self.m.add_global(bc::Global {
            name,
            elem: arr,
            space,
            init: Some(init),
            constant: space == CONSTANT,
            internal: true,
            align: align.max(1),
        });
        self.globals.insert(sym, g);
        Ok(g)
    }

    /// Stage I/O LLVM type (`v128` -> `<4 x float>`, `v64` -> `<2 x float>`, `v32` -> `<2 x half>`).
    pub fn stage_ty(&mut self, ty: ir::Type, func: &str) -> Result<TypeId, AirError> {
        match ty {
            ir::Type::V128 => {
                let f = self.m.float();
                Ok(self.m.vector(f, 4))
            }
            ir::Type::V64 => {
                let f = self.m.float();
                Ok(self.m.vector(f, 2))
            }
            ir::Type::V32 => {
                let h = self.m.half();
                Ok(self.m.vector(h, 2))
            }
            other => self.scalar(other, THREAD, func),
        }
    }

    /// Declares the AIR signature of IR function `fi` (a kernel, shader, or device function).
    pub fn declare(&mut self, fi: usize) -> Result<FuncId, AirError> {
        let func = &self.ir.functions[fi];
        let mut params = Vec::new();
        if let Some(k) = &func.attrs.kernel {
            for (i, p) in k.params.iter().enumerate() {
                let ty = match p.kind {
                    ir::KernelParamKind::VertexInput
                    | ir::KernelParamKind::StagePosition
                    | ir::KernelParamKind::FragmentInput => self.stage_ty(p.elem, &func.name)?,
                    ir::KernelParamKind::Texture2d => {
                        let t2d = self.tex2d_type();
                        self.m.ptr(t2d, DEVICE)
                    }
                    ir::KernelParamKind::Sampler => {
                        let st = self.sampler_type();
                        self.m.ptr(st, CONSTANT)
                    }
                    ir::KernelParamKind::Buffer => {
                        let elem = self.scalar(p.elem, THREAD, &func.name)?;
                        let elem = if p.elem == ir::Type::I1 { self.m.int(8) } else { elem };
                        self.m.ptr(elem, spaces::air_space(p.space))
                    }
                    ir::KernelParamKind::Scalar => {
                        let elem = if p.elem == ir::Type::I1 {
                            self.m.int(8)
                        } else {
                            self.scalar(p.elem, THREAD, &func.name)?
                        };
                        self.m.ptr(elem, CONSTANT)
                    }
                };
                params.push(bc::Param { ty, name: Some(format!("arg{i}")) });
            }
        } else {
            for (i, &t) in func.param_types.iter().enumerate() {
                let space = self.spaces.of(fi, func.blocks[0].params[i]);
                let ty = self.scalar(t, space, &func.name)?;
                params.push(bc::Param { ty, name: None });
            }
        }
        let bl: Vec<Builtin> = self.builtins.list(fi).collect();
        for b in bl {
            let i32t = self.m.int(32);
            let ty = if self.builtins.is_vector(b) { self.m.vector(i32t, 3) } else { i32t };
            params.push(bc::Param { ty, name: Some(String::from(b.arg_name())) });
        }
        let is_shader = func
            .attrs
            .kernel
            .as_ref()
            .is_some_and(|k| k.stage != ir::ShaderStage::Compute);
        let ret = if is_shader {
            match func.return_types.as_slice() {
                [] => self.m.void(),
                [t] => self.stage_ty(*t, &func.name)?,
                many => {
                    let mut fields = Vec::with_capacity(many.len());
                    for &t in many {
                        fields.push(self.stage_ty(t, &func.name)?);
                    }
                    self.m.struct_type_packed(None, fields, false, true)
                }
            }
        } else {
            match func.return_types.as_slice() {
                [] => self.m.void(),
                [t] => {
                    let space = self.spaces.ret[fi].unwrap_or(DEVICE);
                    self.scalar(*t, space, &func.name)?
                }
                many => {
                    let space = self.spaces.ret[fi].unwrap_or(DEVICE);
                    let mut fields = Vec::with_capacity(many.len());
                    for &t in many {
                        fields.push(self.scalar(t, space, &func.name)?);
                    }
                    self.m.struct_type(None, fields, false)
                }
            }
        };
        Ok(self.m.add_function(bc::Function {
            name: func.name.clone(),
            ret,
            params,
            blocks: Vec::new(),
            insts: Vec::new(),
            attrs: Vec::new(),
        }))
    }
}

