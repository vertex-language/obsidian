# `obsidian-wasm-bin`

Zero-dependency, `#![no_std]` WebAssembly (`.wasm`) binary emitter supporting:
- Core WebAssembly 2.0 sections: `Type`, `Import`, `Function`, `Table`, `Memory`, `Global`, `Export`, `Start`, `Element`, `DataCount`, `Code`, and `Data` (both `wasm32` and `wasm64` memory64 limits).
- Relocatable WebAssembly Object File Format (`linking` v2 custom section with `WASM_SEGMENT_INFO`, `WASM_INIT_FUNCS`, `WASM_COMDAT_INFO`, `WASM_SYMBOL_TABLE`, plus `reloc.CODE` / `reloc.DATA` custom sections with automatic target section indexing).
- Direct `emit_relocatable_wasm(&Artifact)` integration with `obsidian-obj` and `obsidian-ld`.

## Quick Example

```rust
use obsidian_wasm_bin::{ExportKind, FuncBody, FuncType, ValType, WasmModule};

let mut m = WasmModule::new();
let ty = m.add_type(FuncType::new(&[ValType::I32, ValType::I32], &[ValType::I32]));
// local.get 0; local.get 1; i32.add
let fn_idx = m.add_function(ty, FuncBody::new(&[], &[0x20, 0x00, 0x20, 0x01, 0x6A]));
m.add_export("add", ExportKind::Function, fn_idx);

let bytes = m.encode();
assert_eq!(&bytes[0..8], b"\0asm\x01\x00\x00\x00");
```
