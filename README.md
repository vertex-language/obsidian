# Obsidian

**Obsidian** is a zero-dependency, `#![no_std]`-first native compiler backend suite written in Rust (Edition 2024). It provides everything from an SSA intermediate representation (`.obs` text & `.obsbc` binary bitcode) and optimizing mid-end/LTO pipeline through calling-convention lowering, register allocation, hardware-accurate instruction encoding, native object/executable emission, static/dynamic linking, DWARF/unwind metadata, and an in-memory `W^X` JIT — with **zero external crates** and no LLVM or system-linker requirement.

## Pipeline Overview

```text
  .obs text / .obsbc bitcode / Rust Builder API
                      │
                      ▼
               obsidian-ir          16-byte SSA InstNode arena, verifier, parser & bitcode
                      │
                      ▼
               obsidian-opt         SROA, mem2reg, simplify, SCCP, CSE, LICM, memopt, TCO,
                      │             DCE, inlining, cold outlining, and whole-program LTO
                      ▼
         obsidian-abi + regalloc    Target calling conventions & hardware-aware linear scan
                      │
                      ▼
           obsidian-codegen-*       x86-64, AArch64, SystemZ (s390x), M68k ISel & asm emit
                      │             (backed by 1:1 silicon encoders in obsidian-isa-*)
                      ▼
       obsidian-obj + obsidian-dwarf Format-agnostic Artifact, DWARF .debug_line, .eh_frame/.pdata
                      │
          ┌───────────┼──────────────┬──────────────┐
          ▼           ▼              ▼              ▼
    obsidian-elf  obsidian-macho  obsidian-coff  obsidian-jit
    obsidian-ar   obsidian-ld     obsidian-wasm-bin
    (.o/.a/.so/   (.o/.dylib/     (.obj/.exe/    (In-memory W^X
     ELF exe)      Mach-O/fat)     PE/DLL/.wasm)  execution)
```

## Features

- **Zero external dependencies**: Core compiler, optimizer, register allocator, ISA encoders, object writers, and linker depend only on `core` + `alloc` (`#![no_std]`). Only `obsidian-jit` and `obsidian-cli` use `std`.
- **Compact `.obs` Bedrock SSA IR** (`obsidian-ir`):
  - Flat 16-byte `InstNode` arena with block-parameter SSA (no phi-node fragility), multi-value returns, `i1`–`i128`, `f32`/`f64`, `ptr`, and portable 128-bit SIMD (`v128`).
  - Atomics & memory fences, thread-local storage (native & emulated TLS), C variadics, `call.unwind` / `resume.unwind`, and inline/global assembly.
  - Lossless `.obs` text parser/formatter, `.obsbc` binary bitcode codec, and strict dominance/type verifier.
- **SSA Optimizer & LTO** (`obsidian-opt`):
  - Six optimization levels: `-O0` (`None`), `-O1` (`Basic`), `-Os` (`Size`), `-Oz` (`SizeMin`), `-O2` (`Default`), and `-O3` (`Aggressive`), plus per-function `opt(none|size|minsize|speed)` and `inline(...)` / `cold` attributes.
  - Passes: `simplify_cfg` (with RPO & hot/cold block layout), `sroa` (including constant-length stack `memcopy`/`memfill` scalarization), `mem2reg` (including `i128`/`v128` & `br_table` critical-edge splitting), `simplify`, `sccp`, `cse`, `licm`, `memopt` (store-to-load forwarding & DSE), `tco`, `dce`, single/multi-block `inline`, `-Oz` cold outlining, and multi-module `lto` (IR merging, vtable devirtualization, IPSCCP, dead-symbol pruning).
- **1:1 Silicon ISAs & Backends**:
  - **x86-64** (`obsidian-isa-x86`, `obsidian-codegen-x86`): SIB/LEA addressing fusion, macro-fusion awareness, SSE2–AVX2/BMI/FMA/PCLMUL subtarget dispatch, Intel & AT&T assembly emission.
  - **AArch64** (`obsidian-isa-aarch64`, `obsidian-codegen-aarch64`): barrel-shifter fusion, `LDP`/`STP` pairing, `LogicalImm` bitmask encoding, `CBZ`/`CBNZ` flagless branches, NEON `v128`, GAS assembly emission.
  - **IBM SystemZ / s390x** (`obsidian-isa-systemz`, `obsidian-codegen-systemz`): big-endian 64-bit z/Architecture instruction encoder & ELF64 backend.
  - **Motorola 68000** (`obsidian-isa-m68k`, `obsidian-codegen-m68k`): big-endian 32-bit split address/data-register (`A0`–`A7` / `D0`–`D7`) backend.
- **From-Scratch Object Formats, Linker, Debug Info & JIT**:
  - **ELF64** (`obsidian-elf`): relocatable `.o` read/write, static/dynamic/PIE executables, shared libraries (`.so`).
  - **Mach-O 64** (`obsidian-macho`): relocatable `.o` read/write, executables, `MH_DYLIB` shared libraries (export trie, `LC_DYLD_CHAINED_FIXUPS`, ad-hoc code signing), and Universal Fat binaries.
  - **PE/COFF** (`obsidian-coff`): relocatable `.obj` read/write, PE32+ executables & DLLs, `.pdata`/`.xdata` SEH unwind tables.
  - **WebAssembly** (`obsidian-wasm-bin`): relocatable `.wasm` object writer.
  - **Archives & Linking** (`obsidian-ar`, `obsidian-ld`): GNU/BSD/COFF static archives (`.a`/`.lib`), multi-object merging, dead-symbol GC, stripping, static/dynamic/PIE executable and shared library linking.
  - **Debug & Unwind** (`obsidian-dwarf`): DWARF `.debug_line`, `.eh_frame` CFI, and Windows SEH unwind records.
  - **In-Memory JIT** (`obsidian-jit`, behind the optional `jit` Cargo feature): `W^X` executable page allocation (`MAP_JIT` on macOS, `mmap`/`mprotect` on Unix, `VirtualAlloc`/`VirtualProtect` on Windows) with host-symbol trampolines.

## Supported Targets

| Target Triple / Flag | Architecture | OS | ABI | Object Format |
| :--- | :--- | :--- | :--- | :--- |
| `x86_64-linux` | `x86_64` | Linux | SysV | ELF64 |
| `x86_64-macos` | `x86_64` | macOS | SysV | Mach-O 64 |
| `x86_64-windows` | `x86_64` | Windows | Win64 | PE/COFF |
| `aarch64-linux` | `aarch64` | Linux | AAPCS64 | ELF64 |
| `aarch64-macos` | `aarch64` | macOS | Darwin AAPCS64 | Mach-O 64 |
| `aarch64-windows` | `aarch64` | Windows | AAPCS64 | PE/COFF |
| `systemz-linux` (`s390x-linux`) | `systemz` | Linux | s390x SysV | ELF64 (BE) |
| `m68k-bare` | `m68k` | Bare-metal | M68k | ELF32 (BE) |

## Workspace Layout

The workspace contains 23 crates (the top-level `obsidian` facade crate plus 22 subcrates under `crates/`). Subcrate directories use short paths while keeping `obsidian-*` Cargo package names to avoid dependency-graph collisions:

| Layer | Directory | Packages |
| :--- | :--- | :--- |
| **Facade** | `.` (`src/`) | `obsidian` — unified re-exports and high-level compile/emit/archive APIs |
| **Core Mid-End** | `crates/{ir,opt,abi,regalloc}` | `obsidian-ir`, `obsidian-opt`, `obsidian-abi`, `obsidian-regalloc` |
| **Hardware ISAs** | `crates/isa/{x86,aarch64,systemz,m68k}` | `obsidian-isa-x86`, `obsidian-isa-aarch64`, `obsidian-isa-systemz`, `obsidian-isa-m68k` |
| **Code Generators** | `crates/codegen/{x86,aarch64,systemz,m68k}` | `obsidian-codegen-x86`, `obsidian-codegen-aarch64`, `obsidian-codegen-systemz`, `obsidian-codegen-m68k` |
| **Object, Linker & JIT** | `crates/obj/{obj,elf,macho,coff,wasm-bin,ar,dwarf,ld,jit}` | `obsidian-obj`, `obsidian-elf`, `obsidian-macho`, `obsidian-coff`, `obsidian-wasm-bin`, `obsidian-ar`, `obsidian-dwarf`, `obsidian-ld`, `obsidian-jit` |
| **CLI Tool** | `crates/cli` | `obsidian-cli` (`obsidian` binary) |

## Quick Start (Library API)

Build an IR module in Rust, verify it, optimize at `-O2`, and emit a native object file:

```rust
use obsidian::ir::{self, Function, Module, Target, Type};
use obsidian::opt::OptLevel;

let mut module = Module::new("demo", Target::aarch64_macos());

let mut func = Function::export("add_one", &[Type::I64], &[Type::I64]);
let [x] = func.params();
let one = func.i64_const(1);
let sum = func.add(Type::I64, x, one);
func.ret(&[sum]);

module.add_function(func);
ir::verify_module(&module).expect("valid Obsidian IR");

let obj_bytes = obsidian::compile_module_to_object_opt(&mut module, OptLevel::Default);
assert!(obj_bytes.starts_with(&[0xCF, 0xFA, 0xED, 0xFE])); // 64-bit Mach-O magic
```

To emit human-readable assembly instead of object bytes:

```rust
use obsidian::ir::{Function, Module, Target, Type};

let mut module = Module::new("demo", Target::x86_64_linux());
let mut func = Function::export("id", &[Type::I64], &[Type::I64]);
let [x] = func.params();
func.ret(&[x]);
module.add_function(func);

let asm = obsidian::compile_module_to_asm(&module);
assert!(asm.contains("ret"));
```

## CLI Usage (`obsidian-cli`)

```bash
# Verify an .obs IR file
cargo run -p obsidian-cli -- verify program.obs --strict

# Optimize IR and print / write the result
cargo run -p obsidian-cli -- opt program.obs -O2 -o program.opt.obs

# Compile IR to a native relocatable object file (.o / .obj)
cargo run -p obsidian-cli -- compile program.obs --target=aarch64-macos -O2 -o program.o

# Compile and link one or more .obs files into a native executable or shared library
cargo run -p obsidian-cli -- build program.obs --target=aarch64-macos -O2 --dynamic -o program

# Optimize and execute directly in-memory via the W^X JIT
cargo run -p obsidian-cli -- run program.obs -O2 --fn=main
```

## Building & Testing

```bash
# Type-check all crates and tests
cargo check --workspace --tests

# Run all unit, integration, macOS end-to-end, and doc tests
cargo test --workspace

# Build with the optional JIT feature enabled on the facade crate
cargo check --features jit
```

## Documentation

- [docs/ir.md](docs/ir.md) — `.obs` Bedrock SSA IR specification, type system, opcodes, and text/bitcode formats
- [docs/instruct_table.md](docs/instruct_table.md) — Hardware instruction reference tables across supported ISAs

## License

Dual-licensed under **Apache-2.0 OR MIT**.
