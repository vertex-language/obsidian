# `obsidian-codegen-m68k`

Zero-dependency, `#![no_std]` Motorola 680x0 (`M68k` Big-Endian) code generator lowering `.obs` Bedrock SSA IR (`obsidian-ir`) with hardware-accurate split Data (`D0..D7`) and Address (`A0..A7`) register allocation into native M68k machine code and ELF `Artifact`s.

## Quick Example

```rust
use obsidian_codegen_m68k::compile_module;
use obsidian_ir as ir;

let mut m = ir::Module::new("m68k_demo", ir::Target::m68k_bare());
let mut f = ir::Function::export("load_at", &[ir::Type::Ptr], &[ir::Type::I32]);
let [p] = f.params();
let v = f.i32_load(p, 4);
f.ret(&[v]);
m.add_function(f);

let art = compile_module(&m);
assert!(!art.text.is_empty());
```
