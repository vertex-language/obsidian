//! Top-level `.obs` compilation unit (`ir::Module`) holding `Target`, constants, globals, TLS, externs, and functions.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;
use crate::func::Function;
use crate::meta::{ArgExt, ParamAttr, SymAttrs};
use crate::node::Sym;
use crate::target::Target;
use crate::types::{CallConv, Linkage, Type};

/// A pointer relocation embedded inside a [`ConstDef`] or [`GlobalDef`] initializer buffer.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct DataReloc {
    /// Byte offset inside the constant/global byte buffer where the 64-bit pointer is stored.
    pub offset: u32,
    /// Target symbol (`Sym`) pointed to by this slot.
    pub sym: Sym,
    /// Signed byte addend added to the target symbol's address (`S + addend`).
    pub addend: i64,
}

/// Read-only constant data declaration (`const @NAME: [N x i8] = ..., align=M`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ConstDef {
    pub name: String,
    pub bytes: Vec<u8>,
    pub relocs: Vec<DataReloc>,
    pub attrs: SymAttrs,
}

/// Mutable or read-only global/static variable declaration (`global @NAME: <ty> = <init>, align=M`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GlobalDef {
    pub name: String,
    pub ty: Type,
    pub init_bits: u64,
    pub bytes: Vec<u8>,
    pub relocs: Vec<DataReloc>,
    pub linkage: Linkage,
    pub is_readonly: bool,
    pub attrs: SymAttrs,
}

/// Thread-local storage variable declaration (`tls @NAME: <ty> = <init>, align=M`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TlsDef {
    pub name: String,
    pub ty: Type,
    pub init_bits: u64,
    pub bytes: Vec<u8>,
    pub relocs: Vec<DataReloc>,
    pub linkage: Linkage,
    pub attrs: SymAttrs,
}

/// External function import declaration (`extern cc(c) fn @name(...) -> ...`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExternFn {
    pub name: String,
    pub call_conv: CallConv,
    pub params: Vec<Type>,
    pub returns: Vec<Type>,
    pub is_variadic: bool,
    pub param_attrs: Vec<ParamAttr>,
    pub ret_ext: ArgExt,
}

/// Discriminates which module table a [`Sym`] handle refers to.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SymKind {
    Const(usize),
    Global(usize),
    Tls(usize),
    ExternFn(usize),
    Function(usize),
}

/// Top-level `.obs` module (`module @name` + `target ...` + declarations + functions).
#[derive(Clone, Debug, PartialEq)]
pub struct Module {
    pub name: String,
    pub target: Target,
    pub source_files: Vec<String>,
    pub consts: Vec<ConstDef>,
    pub globals: Vec<GlobalDef>,
    pub tls_vars: Vec<TlsDef>,
    pub extern_fns: Vec<ExternFn>,
    pub functions: Vec<Function>,
    pub symbols: Vec<(String, SymKind)>,
    /// Module-level raw assembly blocks (`global_asm!`) assembled into the module's `.text` / sections.
    pub global_asm: Vec<String>,
    /// Finds symbols by name for [`Module::find_symbol`]; not part of the module's value.
    pub symbol_index: SymbolIndex,
}

/// A name-to-[`Sym`] index over [`Module::symbols`], so declaring a symbol
/// doesn't search every symbol declared before it.
///
/// `symbols` is a public `Vec` that code outside this file appends to, so
/// the index catches up lazily: each lookup first adds the symbols pushed
/// since the last one. The first symbol of a name wins, as a front-to-back
/// search would find.
#[derive(Clone, Debug, Default)]
pub struct SymbolIndex {
    inner: RefCell<SymbolIndexInner>,
}

#[derive(Clone, Debug, Default)]
struct SymbolIndexInner {
    by_name: BTreeMap<String, u32>,
    /// How many of `symbols` are in `by_name`.
    synced: usize,
}

impl SymbolIndex {
    fn find(&self, symbols: &[(String, SymKind)], name: &str) -> Option<Sym> {
        let mut inner = self.inner.borrow_mut();
        if inner.synced > symbols.len() {
            // Symbols were removed: start over.
            *inner = SymbolIndexInner::default();
        }
        for i in inner.synced..symbols.len() {
            inner.by_name.entry(symbols[i].0.clone()).or_insert(i as u32);
        }
        inner.synced = symbols.len();
        inner.by_name.get(name).map(|&i| Sym(i))
    }
}

impl PartialEq for SymbolIndex {
    /// A cache: two modules with the same symbols are equal whatever it holds.
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Module {
    /// Creates a new `.obs` module targeting `target`.
    pub fn new(name: &str, target: Target) -> Self {
        Self {
            name: String::from(name),
            target,
            source_files: Vec::new(),
            consts: Vec::new(),
            globals: Vec::new(),
            tls_vars: Vec::new(),
            extern_fns: Vec::new(),
            functions: Vec::new(),
            symbols: Vec::new(),
            global_asm: Vec::new(),
            symbol_index: SymbolIndex::default(),
        }
    }

    /// Appends a module-level assembly block (`global_asm`) to be assembled directly into the compiled artifact.
    pub fn add_global_asm(&mut self, asm: &str) {
        self.global_asm.push(String::from(asm));
    }

    /// Registers a source file path for DWARF debug info and returns its 1-based `file_id`
    /// (for use with [`crate::SourceLoc::new`]). Deduplicates identical paths.
    pub fn add_source_file(&mut self, path: &str) -> u16 {
        if let Some(pos) = self.source_files.iter().position(|p| p == path) {
            return (pos + 1) as u16;
        }
        self.source_files.push(String::from(path));
        self.source_files.len() as u16
    }

    /// Declares a read-only byte array constant (`const @name: [N x i8] = ...`) and returns its [`Sym`].
    pub fn add_const(&mut self, name: &str, bytes: &[u8], align: u32) -> Sym {
        self.add_const_with_relocs(name, bytes, align, &[])
    }

    /// Declares a read-only byte array constant with embedded pointer relocations (e.g., vtables, fat string slices).
    pub fn add_const_with_relocs(
        &mut self,
        name: &str,
        bytes: &[u8],
        align: u32,
        relocs: &[DataReloc],
    ) -> Sym {
        let idx = self.consts.len();
        self.consts.push(ConstDef {
            name: String::from(name),
            bytes: bytes.to_vec(),
            relocs: relocs.to_vec(),
            attrs: SymAttrs {
                align,
                ..SymAttrs::default()
            },
        });
        let sym = Sym(self.symbols.len() as u32);
        self.symbols.push((String::from(name), SymKind::Const(idx)));
        sym
    }

    /// Appends a pointer relocation (`[offset..offset+8] -> target_sym + addend`) to an existing [`ConstDef`].
    pub fn add_const_reloc(&mut self, const_sym: Sym, offset: u32, target_sym: Sym, addend: i64) {
        if let SymKind::Const(idx) = self.symbols[const_sym.index()].1 {
            self.consts[idx].relocs.push(DataReloc {
                offset,
                sym: target_sym,
                addend,
            });
        }
    }

    /// Declares a mutable 64-bit integer global variable (`global @name: i64 = init`).
    pub fn add_global_i64(&mut self, name: &str, init: i64, align: u32) -> Sym {
        let idx = self.globals.len();
        self.globals.push(GlobalDef {
            name: String::from(name),
            ty: Type::I64,
            init_bits: init as u64,
            bytes: Vec::new(),
            relocs: Vec::new(),
            linkage: Linkage::Export,
            is_readonly: false,
            attrs: SymAttrs {
                align,
                ..SymAttrs::default()
            },
        });
        let sym = Sym(self.symbols.len() as u32);
        self.symbols.push((String::from(name), SymKind::Global(idx)));
        sym
    }

    /// Declares a mutable byte-buffer global variable with optional embedded pointer relocations.
    pub fn add_global_bytes(
        &mut self,
        name: &str,
        bytes: &[u8],
        align: u32,
        relocs: &[DataReloc],
    ) -> Sym {
        self.add_global_bytes_with_linkage(name, bytes, align, relocs, Linkage::Export, false)
    }

    /// Declares a byte-buffer global/static variable with explicit linkage, read-only placement, and optional pointer relocations.
    pub fn add_global_bytes_with_linkage(
        &mut self,
        name: &str,
        bytes: &[u8],
        align: u32,
        relocs: &[DataReloc],
        linkage: Linkage,
        is_readonly: bool,
    ) -> Sym {
        let idx = self.globals.len();
        self.globals.push(GlobalDef {
            name: String::from(name),
            ty: Type::Ptr,
            init_bits: 0,
            bytes: bytes.to_vec(),
            relocs: relocs.to_vec(),
            linkage,
            is_readonly,
            attrs: SymAttrs {
                align,
                ..SymAttrs::default()
            },
        });
        let sym = Sym(self.symbols.len() as u32);
        self.symbols.push((String::from(name), SymKind::Global(idx)));
        sym
    }

    /// Declares `size` bytes of GPU memory shared by one workgroup (`global @name: [N x i8], space(group)`).
    ///
    /// Group memory has no initializer: each workgroup starts with undefined contents.
    pub fn add_group_buffer(&mut self, name: &str, size: u32, align: u32) -> Sym {
        let sym = self.add_global_bytes_with_linkage(name, &alloc::vec![0u8; size as usize], align, &[], Linkage::Local, false);
        if let SymKind::Global(idx) = self.symbols[sym.index()].1 {
            self.globals[idx].attrs.space = crate::meta::MemSpace::Group;
        }
        sym
    }

    /// Forward-declares an external or to-be-defined static variable (`Linkage::Extern`) and returns its [`Sym`].
    /// If a symbol with `name` already exists, returns its existing [`Sym`].
    pub fn declare_static(&mut self, name: &str, align: u32) -> Sym {
        if let Some(existing) = self.find_symbol(name) {
            return existing;
        }
        self.add_global_bytes_with_linkage(name, &[], align, &[], Linkage::Extern, false)
    }

    /// Populates the initializer bytes, relocations, linkage, and mutability of a previously declared static [`Sym`].
    pub fn define_static(
        &mut self,
        sym: Sym,
        bytes: &[u8],
        align: u32,
        relocs: &[DataReloc],
        linkage: Linkage,
        is_readonly: bool,
    ) {
        if let SymKind::Global(idx) = self.symbols[sym.index()].1 {
            let g = &mut self.globals[idx];
            g.bytes = bytes.to_vec();
            g.relocs = relocs.to_vec();
            g.linkage = linkage;
            g.is_readonly = is_readonly;
            g.attrs.align = align;
        }
    }

    /// Appends a pointer relocation (`[offset..offset+8] -> target_sym + addend`) to an existing [`GlobalDef`].
    pub fn add_global_reloc(&mut self, global_sym: Sym, offset: u32, target_sym: Sym, addend: i64) {
        if let SymKind::Global(idx) = self.symbols[global_sym.index()].1 {
            self.globals[idx].relocs.push(DataReloc {
                offset,
                sym: target_sym,
                addend,
            });
        }
    }

    /// Declares a thread-local 32-bit integer variable (`tls @name: i32 = init`).
    pub fn add_tls_i32(&mut self, name: &str, init: i32, align: u32) -> Sym {
        let idx = self.tls_vars.len();
        self.tls_vars.push(TlsDef {
            name: String::from(name),
            ty: Type::I32,
            init_bits: (init as u32) as u64,
            bytes: init.to_le_bytes().to_vec(),
            relocs: Vec::new(),
            linkage: Linkage::Local,
            attrs: SymAttrs {
                align,
                ..SymAttrs::default()
            },
        });
        let sym = Sym(self.symbols.len() as u32);
        self.symbols.push((String::from(name), SymKind::Tls(idx)));
        sym
    }

    /// Declares a byte-initialized thread-local variable with explicit linkage and relocations.
    pub fn add_tls_bytes_with_linkage(
        &mut self,
        name: &str,
        bytes: &[u8],
        align: u32,
        relocs: &[DataReloc],
        linkage: Linkage,
    ) -> Sym {
        let idx = self.tls_vars.len();
        self.tls_vars.push(TlsDef {
            name: String::from(name),
            ty: Type::I8,
            init_bits: 0,
            bytes: bytes.to_vec(),
            relocs: relocs.to_vec(),
            linkage,
            attrs: SymAttrs {
                align,
                ..SymAttrs::default()
            },
        });
        let sym = Sym(self.symbols.len() as u32);
        self.symbols.push((String::from(name), SymKind::Tls(idx)));
        sym
    }

    /// Forward-declares an external or to-be-defined thread-local variable (`Linkage::Extern`).
    pub fn declare_tls(&mut self, name: &str, align: u32) -> Sym {
        if let Some(existing) = self.find_symbol(name) {
            return existing;
        }
        self.add_tls_bytes_with_linkage(name, &[], align, &[], Linkage::Extern)
    }

    /// Populates the initializer bytes, alignment, relocations, and linkage of a declared TLS [`Sym`].
    pub fn define_tls(
        &mut self,
        sym: Sym,
        bytes: &[u8],
        align: u32,
        relocs: &[DataReloc],
        linkage: Linkage,
    ) {
        if let SymKind::Tls(idx) = self.symbols[sym.index()].1 {
            let t = &mut self.tls_vars[idx];
            t.bytes = bytes.to_vec();
            t.relocs = relocs.to_vec();
            t.linkage = linkage;
            t.attrs.align = align;
        }
    }

    /// Declares an external function import (`extern fn @name(...)`) and returns its [`Sym`].
    pub fn add_extern_fn(
        &mut self,
        name: &str,
        call_conv: CallConv,
        params: &[Type],
        returns: &[Type],
        is_variadic: bool,
    ) -> Sym {
        if let Some(existing) = self.find_symbol(name) {
            return existing;
        }
        let idx = self.extern_fns.len();
        self.extern_fns.push(ExternFn {
            name: String::from(name),
            call_conv,
            params: params.to_vec(),
            returns: returns.to_vec(),
            is_variadic,
            param_attrs: Vec::new(),
            ret_ext: ArgExt::None,
        });
        let sym = Sym(self.symbols.len() as u32);
        self.symbols
            .push((String::from(name), SymKind::ExternFn(idx)));
        sym
    }

    /// Forward-declares a function signature so callers or static relocations can reference its [`Sym`]
    /// before its body is lowered. If a function without a body stays `Linkage::Extern` (or empty),
    /// codegen automatically emits it as an external symbol import.
    pub fn declare_function(
        &mut self,
        name: &str,
        linkage: Linkage,
        call_conv: CallConv,
        params: &[Type],
        returns: &[Type],
    ) -> Sym {
        if let Some(existing) = self.find_symbol(name) {
            return existing;
        }
        let mut stub = Function::new(name, linkage, params, returns);
        stub.call_conv = call_conv;
        self.add_function(stub)
    }

    /// Replaces the [`Function`] definition for a previously declared function [`Sym`].
    pub fn define_function_body(&mut self, sym: Sym, func: Function) {
        if let SymKind::Function(idx) = self.symbols[sym.index()].1 {
            self.functions[idx] = func;
        }
    }

    /// Adds a defined [`Function`] to the module and returns its [`Sym`].
    pub fn add_function(&mut self, func: Function) -> Sym {
        let name = func.name.clone();
        let idx = self.functions.len();
        self.functions.push(func);
        let sym = Sym(self.symbols.len() as u32);
        self.symbols.push((name, SymKind::Function(idx)));
        sym
    }

    /// Looks up a symbol by name (`without @`) and returns its [`Sym`] if already declared.
    pub fn find_symbol(&self, name: &str) -> Option<Sym> {
        self.symbol_index.find(&self.symbols, name)
    }

    /// Returns the symbol name (`without @`) for `sym`.
    #[inline]
    pub fn symbol_name(&self, sym: Sym) -> &str {
        &self.symbols[sym.index()].0
    }

    /// Marks parameter `param_idx` of an external or module function `sym` as `byval(size, align)`.
    pub fn set_symbol_param_byval(&mut self, sym: Sym, param_idx: usize, size: u32, align: u16) {
        match self.symbols.get(sym.index()).map(|(_, k)| k.clone()) {
            Some(SymKind::ExternFn(idx)) => {
                let ef = &mut self.extern_fns[idx];
                if ef.param_attrs.len() <= param_idx {
                    ef.param_attrs.resize(param_idx + 1, ParamAttr::NONE);
                }
                ef.param_attrs[param_idx].byval_size = size;
                ef.param_attrs[param_idx].byval_align = align;
            }
            Some(SymKind::Function(idx)) => {
                self.functions[idx].set_param_byval(param_idx, size, align);
            }
            _ => {}
        }
    }

    /// Sets the narrow integer sign/zero extension attribute (`ArgExt`) on parameter `param_idx` of `sym`.
    pub fn set_symbol_param_ext(&mut self, sym: Sym, param_idx: usize, ext: ArgExt) {
        match self.symbols.get(sym.index()).map(|(_, k)| k.clone()) {
            Some(SymKind::ExternFn(idx)) => {
                let ef = &mut self.extern_fns[idx];
                if ef.param_attrs.len() <= param_idx {
                    ef.param_attrs.resize(param_idx + 1, ParamAttr::NONE);
                }
                ef.param_attrs[param_idx].ext = ext;
            }
            Some(SymKind::Function(idx)) => {
                self.functions[idx].set_param_ext(param_idx, ext);
            }
            _ => {}
        }
    }

    /// Sets the narrow integer return sign/zero extension attribute (`ArgExt`) on `sym`.
    pub fn set_symbol_ret_ext(&mut self, sym: Sym, ext: ArgExt) {
        match self.symbols.get(sym.index()).map(|(_, k)| k.clone()) {
            Some(SymKind::ExternFn(idx)) => {
                self.extern_fns[idx].ret_ext = ext;
            }
            Some(SymKind::Function(idx)) => {
                self.functions[idx].set_ret_ext(ext);
            }
            _ => {}
        }
    }

    /// Returns the per-parameter [`ParamAttr`] slice for a function or extern function symbol `sym`.
    pub fn symbol_param_attrs(&self, sym: Sym) -> &[ParamAttr] {
        match self.symbols.get(sym.index()).map(|(_, k)| k) {
            Some(SymKind::ExternFn(idx)) => &self.extern_fns[*idx].param_attrs,
            Some(SymKind::Function(idx)) => &self.functions[*idx].attrs.param_attrs,
            _ => &[],
        }
    }
}
