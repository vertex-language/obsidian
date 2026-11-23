# `obsidian-codegen-systemz`

Zero-dependency, `#![no_std]` IBM SystemZ (`s390x` Big-Endian z/Architecture) code generator lowering `.obs` Bedrock SSA IR (`obsidian-ir`) through `obsidian-abi` and `obsidian-regalloc` into native `s390x` machine code and ELF64 `Artifact`s.

## Quick Example

```rust
use obsidian_codegen_systemz::compile_module;
use obsidian_ir as ir;

let mut m = ir::Module::new("s390x_demo", ir::Target::systemz_linux());
let mut f = ir::Function::export("add_two", &[ir::Type::I64, ir::Type::I64], &[ir::Type::I64]);
let [a, b] = f.params();
let sum = f.i64_add(a, b);
f.ret(&[sum]);
m.add_function(f);

let art = compile_module(&m);
assert!(!art.text.is_empty());
```
