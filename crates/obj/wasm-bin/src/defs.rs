//! WebAssembly Core Specification 2.0 binary format constants and LLVM/Wasm
//! Tool-Conventions `linking` v2 + `reloc.*` object file constants.

use obsidian_ir::Type;

/// WebAssembly binary magic (`"\0asm"`).
pub const WASM_MAGIC: [u8; 4] = [0x00, 0x61, 0x73, 0x6D];

/// WebAssembly binary format version 1 (`[0x01, 0x00, 0x00, 0x00]`).
pub const WASM_VERSION: [u8; 4] = [0x01, 0x00, 0x00, 0x00];

// --- Standard WebAssembly Section IDs ---
pub const SEC_CUSTOM: u8     = 0;
pub const SEC_TYPE: u8       = 1;
pub const SEC_IMPORT: u8     = 2;
pub const SEC_FUNCTION: u8   = 3;
pub const SEC_TABLE: u8      = 4;
pub const SEC_MEMORY: u8     = 5;
pub const SEC_GLOBAL: u8     = 6;
pub const SEC_EXPORT: u8     = 7;
pub const SEC_START: u8      = 8;
pub const SEC_ELEMENT: u8    = 9;
pub const SEC_CODE: u8       = 10;
pub const SEC_DATA: u8       = 11;
pub const SEC_DATA_COUNT: u8 = 12;

/// Function type constructor byte (`func`).
pub const TYPE_FUNC: u8 = 0x60;

/// Instruction block / expression terminator (`end`).
pub const OP_END: u8 = 0x0B;

/// Constant expression opcodes used in `Global`, `Element`, and `Data` initializers.
pub const OP_I32_CONST: u8  = 0x41;
pub const OP_I64_CONST: u8  = 0x42;
pub const OP_F32_CONST: u8  = 0x43;
pub const OP_F64_CONST: u8  = 0x44;
pub const OP_GLOBAL_GET: u8 = 0x23;

/// Limits flag encodings (`min` only vs `min..=max`, 32-bit vs memory64).
pub const LIMITS_MIN_ONLY: u8       = 0x00;
pub const LIMITS_MIN_MAX: u8        = 0x01;
pub const LIMITS_MEM64_MIN_ONLY: u8 = 0x04;
pub const LIMITS_MEM64_MIN_MAX: u8  = 0x05;

/// WebAssembly value types (`valtype`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum ValType {
    I32       = 0x7F,
    I64       = 0x7E,
    F32       = 0x7D,
    F64       = 0x7C,
    V128      = 0x7B,
    FuncRef   = 0x70,
    ExternRef = 0x6F,
}

impl ValType {
    /// Maps an Obsidian IR [`Type`] to its WebAssembly [`ValType`] (`None` for `Void`).
    #[inline]
    pub const fn from_ir_type(ty: Type, ptr_bits: u8) -> Option<Self> {
        match ty {
            Type::Void => None,
            Type::I1 | Type::I8 | Type::I16 | Type::I32 => Some(Self::I32),
            // The verifier keeps f16/bf16/v32/v64 off CPU targets; carried as their bit pattern.
            Type::F16 | Type::Bf16 | Type::V32 => Some(Self::I32),
            Type::I64 | Type::I128 | Type::V64 => Some(Self::I64),
            Type::F32 => Some(Self::F32),
            Type::F64 => Some(Self::F64),
            Type::V128 => Some(Self::V128),
            Type::Ptr | Type::Handle => {
                if ptr_bits == 64 {
                    Some(Self::I64)
                } else {
                    Some(Self::I32)
                }
            }
        }
    }
}

/// WebAssembly import / export descriptor kind (`0=func, 1=table, 2=memory, 3=global`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum ExportKind {
    Function = 0x00,
    Table    = 0x01,
    Memory   = 0x02,
    Global   = 0x03,
}

// --- WebAssembly Relocatable Object File (`linking` v2) Constants ---

/// Current WebAssembly relocatable linking metadata format version.
pub const LINKING_VERSION: u32 = 2;

/// Subsection IDs inside the `"linking"` custom section.
pub const WASM_SEGMENT_INFO: u8 = 5;
pub const WASM_INIT_FUNCS: u8   = 6;
pub const WASM_COMDAT_INFO: u8  = 7;
pub const WASM_SYMBOL_TABLE: u8 = 8;

/// Data segment flags inside `WASM_SEGMENT_INFO`.
pub const WASM_SEG_FLAG_STRINGS: u32 = 0x01;
pub const WASM_SEG_FLAG_TLS: u32     = 0x02;

/// Symbol table entry kinds inside `WASM_SYMBOL_TABLE`.
pub const SYMTAB_FUNCTION: u8 = 0;
pub const SYMTAB_DATA: u8     = 1;
pub const SYMTAB_GLOBAL: u8   = 2;
pub const SYMTAB_SECTION: u8  = 3;
pub const SYMTAB_EVENT: u8    = 4;
pub const SYMTAB_TABLE: u8    = 5;

/// Symbol table entry flags (`WASM_SYM_*`).
pub const WASM_SYM_BINDING_WEAK: u32      = 0x01;
pub const WASM_SYM_BINDING_LOCAL: u32     = 0x02;
pub const WASM_SYM_VISIBILITY_HIDDEN: u32 = 0x04;
pub const WASM_SYM_UNDEFINED: u32         = 0x10;
pub const WASM_SYM_EXPORTED: u32          = 0x20;
pub const WASM_SYM_EXPLICIT_NAME: u32     = 0x40;
pub const WASM_SYM_NO_STRIP: u32          = 0x80;

/// WebAssembly object-file relocation types (`reloc.CODE` / `reloc.DATA`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum WasmRelocType {
    FunctionIndexLeb   = 0,
    TableIndexSleb     = 1,
    TableIndexI32      = 2,
    MemoryAddrLeb      = 3,
    MemoryAddrSleb     = 4,
    MemoryAddrI32      = 5,
    TypeIndexLeb       = 6,
    GlobalIndexLeb     = 7,
    FunctionOffsetI32  = 8,
    SectionOffsetI32   = 9,
    MemoryAddrLeb64    = 14,
    MemoryAddrSleb64   = 15,
    MemoryAddrI64      = 16,
}

impl WasmRelocType {
    /// Returns `true` if this relocation type carries a signed LEB128 `addend` field
    /// in the `reloc.*` custom section binary format.
    #[inline]
    pub const fn has_addend(self) -> bool {
        matches!(
            self,
            Self::MemoryAddrLeb
                | Self::MemoryAddrSleb
                | Self::MemoryAddrI32
                | Self::FunctionOffsetI32
                | Self::SectionOffsetI32
                | Self::MemoryAddrLeb64
                | Self::MemoryAddrSleb64
                | Self::MemoryAddrI64
        )
    }
}
