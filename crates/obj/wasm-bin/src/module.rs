//! Typed WebAssembly module builder (`WasmModule`) covering all core Wasm 2.0 sections
//! (`Type`, `Import`, `Function`, `Table`, `Memory`, `Global`, `Export`, `Start`, `Element`,
//! `DataCount`, `Code`, `Data`) and relocatable `linking` v2 + `reloc.*` custom sections.

use alloc::string::String;
use alloc::vec::Vec;

use crate::defs::{ExportKind, ValType, WasmRelocType};

/// WebAssembly function signature (`(params) -> (results)`).
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct FuncType {
    pub params: Vec<ValType>,
    pub results: Vec<ValType>,
}

impl FuncType {
    pub fn new(params: &[ValType], results: &[ValType]) -> Self {
        Self {
            params: params.to_vec(),
            results: results.to_vec(),
        }
    }
}

/// WebAssembly `limits` descriptor for tables and memories (supports `wasm32` and `memory64`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct Limits {
    pub min: u64,
    pub max: Option<u64>,
    pub memory64: bool,
}

impl Limits {
    #[inline]
    pub const fn new(min: u64, max: Option<u64>) -> Self {
        Self {
            min,
            max,
            memory64: false,
        }
    }

    #[inline]
    pub const fn memory64(min: u64, max: Option<u64>) -> Self {
        Self {
            min,
            max,
            memory64: true,
        }
    }
}

/// Descriptor for a WebAssembly `Table` (`elemtype` + `limits`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct TableType {
    pub elem_type: ValType,
    pub limits: Limits,
}

/// Descriptor for a WebAssembly `Global` (`valtype` + mutability).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct GlobalType {
    pub val_type: ValType,
    pub mutable: bool,
}

/// Constant initializer expression used by `Global`, `Element`, and active `Data` segments.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum ConstExpr {
    I32Const(i32),
    I64Const(i64),
    F32Const(f32),
    F64Const(f64),
    GlobalGet(u32),
}

/// Kind of entity imported in the `Import` section.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum ImportDesc {
    Function(u32),
    Table(TableType),
    Memory(Limits),
    Global(GlobalType),
}

/// An entry in the WebAssembly `Import` section (`(module, name, desc)`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Import {
    pub module: String,
    pub name: String,
    pub desc: ImportDesc,
}

/// A locally defined WebAssembly `Global` (`type` + `init` constant expression).
#[derive(Clone, Debug, PartialEq)]
pub struct GlobalDef {
    pub ty: GlobalType,
    pub init: ConstExpr,
}

/// An entry in the WebAssembly `Export` section.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Export {
    pub name: String,
    pub kind: ExportKind,
    pub index: u32,
}

/// An active `Element` segment populating a function table at `offset`.
#[derive(Clone, Debug, PartialEq)]
pub struct ElementSegment {
    pub table_idx: u32,
    pub offset: ConstExpr,
    pub func_indices: Vec<u32>,
}

/// A compiled function body in the `Code` section.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FuncBody {
    /// Local variable declarations grouped as `(count, ValType)`.
    pub locals: Vec<(u32, ValType)>,
    /// Raw WebAssembly instruction bytes (excluding the final `0x0B` `end` opcode, unless `raw_encoded` is `true`).
    pub instructions: Vec<u8>,
    /// When `true`, `instructions` already contains the complete encoded body (`locals_vec || expr || 0x0B`).
    pub raw_encoded: bool,
}

impl FuncBody {
    /// Creates a structured function body from `(count, ValType)` locals and instruction bytes
    /// (the writer automatically appends the terminating `0x0B` `end` opcode).
    pub fn new(locals: &[(u32, ValType)], instructions: &[u8]) -> Self {
        Self {
            locals: locals.to_vec(),
            instructions: instructions.to_vec(),
            raw_encoded: false,
        }
    }

    /// Creates a function body from already-encoded body bytes (`locals_vec || expr || 0x0B`).
    pub fn raw(encoded_body: Vec<u8>) -> Self {
        Self {
            locals: Vec::new(),
            instructions: encoded_body,
            raw_encoded: true,
        }
    }
}

/// A WebAssembly linear-memory `Data` segment (active at an offset expression, or passive).
#[derive(Clone, Debug, PartialEq)]
pub struct DataSegment {
    /// `Some((memory_idx, offset_expr))` for an active segment; `None` for a passive segment.
    pub active: Option<(u32, ConstExpr)>,
    pub bytes: Vec<u8>,
}

impl DataSegment {
    /// Creates an active data segment initialized in memory 0 at byte offset `offset`.
    pub fn active_mem0(offset: i32, bytes: Vec<u8>) -> Self {
        Self {
            active: Some((0, ConstExpr::I32Const(offset))),
            bytes,
        }
    }

    /// Creates an active data segment for `memory64` (memory 0 at `i64` byte offset).
    pub fn active_mem0_i64(offset: i64, bytes: Vec<u8>) -> Self {
        Self {
            active: Some((0, ConstExpr::I64Const(offset))),
            bytes,
        }
    }

    /// Creates a passive data segment (requires `DataCount` section).
    pub fn passive(bytes: Vec<u8>) -> Self {
        Self {
            active: None,
            bytes,
        }
    }
}

/// Segment metadata entry in the `linking` v2 `WASM_SEGMENT_INFO` subsection.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WasmSegmentInfo {
    pub name: String,
    /// Power-of-two alignment (`log2(align)`, e.g., `3` for 8-byte alignment).
    pub p2align: u32,
    /// `0` = normal, `WASM_SEG_FLAG_STRINGS` (`1`), or `WASM_SEG_FLAG_TLS` (`2`).
    pub flags: u32,
}

/// Symbol entry in the `linking` v2 `WASM_SYMBOL_TABLE` subsection.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum WasmSymbol {
    Function {
        flags: u32,
        index: u32,
        /// Present when defined or `WASM_SYM_EXPLICIT_NAME` is set.
        name: Option<String>,
    },
    Data {
        flags: u32,
        name: String,
        /// `Some((segment_idx, offset_in_segment, size))` when defined; `None` when `WASM_SYM_UNDEFINED`.
        defined: Option<(u32, u32, u32)>,
    },
    Global {
        flags: u32,
        index: u32,
        name: Option<String>,
    },
    Section {
        flags: u32,
        section_index: u32,
    },
    Table {
        flags: u32,
        index: u32,
        name: Option<String>,
    },
}

/// COMDAT group entry in the `linking` v2 `WASM_COMDAT_INFO` subsection.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WasmComdat {
    pub name: String,
    pub flags: u32,
    /// `(comdat_kind, index)` pairs (`0=data, 1=function`).
    pub members: Vec<(u8, u32)>,
}

/// Relocatable WebAssembly Object File `"linking"` custom section (version 2).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct LinkingSection {
    pub segments: Vec<WasmSegmentInfo>,
    /// `(priority, symbol_index)` entries for `WASM_INIT_FUNCS`.
    pub init_funcs: Vec<(u32, u32)>,
    pub comdats: Vec<WasmComdat>,
    pub symbols: Vec<WasmSymbol>,
}

/// A single relocation record inside a `"reloc.CODE"` or `"reloc.DATA"` custom section.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct WasmReloc {
    pub kind: WasmRelocType,
    /// Byte offset from the start of the target section's payload (after section ID + size).
    pub offset: u32,
    /// Symbol index in `LinkingSection::symbols` (or type index for `TypeIndexLeb`).
    pub index: u32,
    /// Signed addend (encoded only when `kind.has_addend()` is `true`).
    pub addend: i32,
}

/// Complete WebAssembly binary module builder supporting both standalone executable/library
/// `.wasm` modules and relocatable `.o` WebAssembly object files (`linking` v2 + `reloc.*`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WasmModule {
    pub types: Vec<FuncType>,
    pub imports: Vec<Import>,
    /// Type index for each locally defined function (1:1 with `codes`).
    pub functions: Vec<u32>,
    pub tables: Vec<TableType>,
    pub memories: Vec<Limits>,
    pub globals: Vec<GlobalDef>,
    pub exports: Vec<Export>,
    pub start: Option<u32>,
    pub elements: Vec<ElementSegment>,
    /// Force emission of `DataCount` section (auto-emitted if any passive `DataSegment` exists).
    pub emit_data_count: bool,
    pub codes: Vec<FuncBody>,
    pub data_segments: Vec<DataSegment>,
    /// Optional relocatable `"linking"` v2 custom section.
    pub linking: Option<LinkingSection>,
    /// Optional relocations targeting the `Code` section (`"reloc.CODE"`).
    pub code_relocs: Vec<WasmReloc>,
    /// Optional relocations targeting the `Data` section (`"reloc.DATA"`).
    pub data_relocs: Vec<WasmReloc>,
    /// Additional user custom sections `(name, payload)`.
    pub custom_sections: Vec<(String, Vec<u8>)>,
}

impl WasmModule {
    /// Creates an empty [`WasmModule`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Interns `func_type` in the `Type` section and returns its 0-based `type_idx`.
    pub fn add_type(&mut self, func_type: FuncType) -> u32 {
        if let Some(pos) = self.types.iter().position(|t| t == &func_type) {
            return pos as u32;
        }
        let idx = self.types.len() as u32;
        self.types.push(func_type);
        idx
    }

    /// Number of imported functions currently registered.
    pub fn num_imported_functions(&self) -> u32 {
        self.imports
            .iter()
            .filter(|i| matches!(i.desc, ImportDesc::Function(_)))
            .count() as u32
    }

    /// Number of imported tables currently registered.
    pub fn num_imported_tables(&self) -> u32 {
        self.imports
            .iter()
            .filter(|i| matches!(i.desc, ImportDesc::Table(_)))
            .count() as u32
    }

    /// Number of imported memories currently registered.
    pub fn num_imported_memories(&self) -> u32 {
        self.imports
            .iter()
            .filter(|i| matches!(i.desc, ImportDesc::Memory(_)))
            .count() as u32
    }

    /// Number of imported globals currently registered.
    pub fn num_imported_globals(&self) -> u32 {
        self.imports
            .iter()
            .filter(|i| matches!(i.desc, ImportDesc::Global(_)))
            .count() as u32
    }

    /// Adds a function import and returns its 0-based function index.
    /// Note: all function imports should be added before locally defined functions so
    /// function indices stay stable.
    pub fn add_import_function(&mut self, module: &str, name: &str, type_idx: u32) -> u32 {
        let idx = self.num_imported_functions();
        self.imports.push(Import {
            module: String::from(module),
            name: String::from(name),
            desc: ImportDesc::Function(type_idx),
        });
        idx
    }

    /// Adds a memory import and returns its 0-based memory index.
    pub fn add_import_memory(&mut self, module: &str, name: &str, limits: Limits) -> u32 {
        let idx = self.num_imported_memories();
        self.imports.push(Import {
            module: String::from(module),
            name: String::from(name),
            desc: ImportDesc::Memory(limits),
        });
        idx
    }

    /// Adds a global import and returns its 0-based global index.
    pub fn add_import_global(&mut self, module: &str, name: &str, ty: GlobalType) -> u32 {
        let idx = self.num_imported_globals();
        self.imports.push(Import {
            module: String::from(module),
            name: String::from(name),
            desc: ImportDesc::Global(ty),
        });
        idx
    }

    /// Adds a table import and returns its 0-based table index.
    pub fn add_import_table(&mut self, module: &str, name: &str, ty: TableType) -> u32 {
        let idx = self.num_imported_tables();
        self.imports.push(Import {
            module: String::from(module),
            name: String::from(name),
            desc: ImportDesc::Table(ty),
        });
        idx
    }

    /// Adds a locally defined function (in `Function` + `Code`) and returns its 0-based function index.
    pub fn add_function(&mut self, type_idx: u32, body: FuncBody) -> u32 {
        let idx = self.num_imported_functions() + (self.functions.len() as u32);
        self.functions.push(type_idx);
        self.codes.push(body);
        idx
    }

    /// Adds a locally defined table and returns its 0-based table index.
    pub fn add_table(&mut self, ty: TableType) -> u32 {
        let idx = self.num_imported_tables() + (self.tables.len() as u32);
        self.tables.push(ty);
        idx
    }

    /// Adds a locally defined linear memory and returns its 0-based memory index.
    pub fn add_memory(&mut self, limits: Limits) -> u32 {
        let idx = self.num_imported_memories() + (self.memories.len() as u32);
        self.memories.push(limits);
        idx
    }

    /// Adds a locally defined global and returns its 0-based global index.
    pub fn add_global(&mut self, ty: GlobalType, init: ConstExpr) -> u32 {
        let idx = self.num_imported_globals() + (self.globals.len() as u32);
        self.globals.push(GlobalDef { ty, init });
        idx
    }

    /// Exports an entity (`Function`, `Table`, `Memory`, or `Global`) by index.
    pub fn add_export(&mut self, name: &str, kind: ExportKind, index: u32) {
        self.exports.push(Export {
            name: String::from(name),
            kind,
            index,
        });
    }

    /// Adds a `Data` segment and returns its 0-based data segment index.
    pub fn add_data_segment(&mut self, seg: DataSegment) -> u32 {
        let idx = self.data_segments.len() as u32;
        self.data_segments.push(seg);
        idx
    }

    /// Adds an extra custom section `(name, payload)`.
    pub fn add_custom_section(&mut self, name: &str, payload: Vec<u8>) {
        self.custom_sections.push((String::from(name), payload));
    }
}
