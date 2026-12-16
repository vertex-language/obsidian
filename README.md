<p align="center">
  <img src="docs/assets/banner.png" alt="The backend for Vertex. Optimizes code and builds multi-platform programs and libraries. From IR to executable, with nothing else to install." width="100%">
</p>

**Obsidian** is the compiler backend for [Vertex](https://github.com/vertex-language/vertex-language).
It takes SSA IR, optimizes it, and turns it into native objects, executables and
libraries for macOS, Linux and Windows. It brings its own instruction encoders,
object writers and linker, so there's nothing else to install.
It's written in Rust with no external dependencies, and any frontend can use it.

> [!NOTE]
> Obsidian is the backend behind `vsc`, the Vertex compiler. To build Vertex
> programs, start with [vertex-language/vertex](https://github.com/vertex-language/vertex).

### Core concepts

1. [**IR**](crates/ir): SSA with block parameters, written as `.obs` text or `.obsbc` bitcode
1. [**Optimizer**](crates/opt): six optimization levels, inlining and whole-program LTO
1. [**Code generation**](crates/codegen): instruction selection and encoding for x86-64, AArch64, SystemZ, M68k, Apple GPU (AIR), NVIDIA GPU (PTX) and AMD GPU
1. [**Calling conventions and registers**](crates/abi): every target's ABI, and a register allocator that knows the hardware
1. [**Objects and linking**](crates/obj): ELF, Mach-O, PE/COFF, WebAssembly, LLVM bitcode, Metal `.metallib` and AMD `.hsaco` containers, archives, and a linker for executables and shared libraries
1. [**Debug info**](crates/obj/dwarf): DWARF line tables, `.eh_frame` unwind info and Windows SEH
1. [**JIT**](crates/obj/jit): run IR in memory, behind the optional `jit` feature

The core crates depend only on `core` and `alloc` (`#![no_std]`). Only the JIT
and the command-line tool use `std`.

## Quickstart

### Build Obsidian

Install Rust 1.85 or newer with [rustup](https://rustup.rs), then run the
following:

```bash
git clone https://github.com/vertex-language/obsidian
cd obsidian
cargo build --release -p obsidian-cli
```

The command-line tool is written to `target/release/obsidian`.

### Build your first program

Create a file called `main.obs`. This one targets Apple Silicon Macs and prints
a line with `puts` from the C library:

```text
module @hello
target aarch64-macos

const @MSG: [17 x i8] = "Hello, Obsidian!\0", align=1
extern cc(c) fn @puts(%p0: ptr) -> i32

export fn @main() -> i32 {
entry:
    %v0 = ptr.sym @MSG
    %v1 = call @puts(%v0) -> i32
    %v2 = i32.const 0
    ret %v2
}
```

Then build and run it. `--dynamic` links against the system's C library:

```bash
obsidian build main.obs -O2 --dynamic -o app
./app
```

## Use the command line

| | |
| :--- | :--- |
| `obsidian verify main.obs --strict` | Check that the IR is well formed |
| `obsidian opt main.obs -O2 -o main.opt.obs` | Optimize IR and write the result |
| `obsidian compile main.obs -O2 -o main.o` | Compile IR to an object file |
| `obsidian build a.obs b.obs -O2 -o app` | Compile and link one or more files into a program |
| `obsidian run main.obs -O2 --fn=main` | Optimize and run IR in memory |

`build` also takes `--target=<target>`, `--dynamic`, `--pie`, `--shared`,
`--lib=<path>` and `--entry=<name>`.

## Use the library

Build a module in Rust, check it, optimize it at `-O2`, and emit a native object
file:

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

let object = obsidian::compile_module_to_object_opt(&mut module, OptLevel::Default);
```

To get assembly instead of object bytes, call
`obsidian::compile_module_to_asm(&module)`.

## Optimize code

| Level | Use it for |
| :--- | :--- |
| `-O0` | The fastest builds, with no optimization |
| `-O1` | Quick, basic cleanup |
| `-O2` | The default for release builds |
| `-O3` | The fastest code |
| `-Os`, `-Oz` | Smaller code, and the smallest code |

Functions can override their level with `opt(none|size|minsize|speed)`, and take
`inline(...)` and `cold` hints. The optimizer runs SROA, mem2reg, SCCP, CSE,
LICM, store-to-load forwarding, tail calls, dead-code elimination, inlining and
cold-code outlining, and LTO merges modules to devirtualize calls and drop
unused symbols.

## Supported targets

| Target | Architecture | ABI | Output |
| :--- | :--- | :--- | :--- |
| `aarch64-macos` | AArch64 | Darwin AAPCS64 | Mach-O |
| `x86_64-macos` | x86-64 | System V | Mach-O |
| `x86_64-linux` | x86-64 | System V | ELF |
| `aarch64-linux` | AArch64 | AAPCS64 | ELF |
| `x86_64-windows` | x86-64 | Win64 | PE/COFF |
| `aarch64-windows` | AArch64 | AAPCS64 | PE/COFF |
| `systemz-linux` | SystemZ (s390x) | s390x System V | ELF, big-endian |
| `m68k-bare` | Motorola 68000 | M68k | ELF32, big-endian |
| `air64-macos13`..`26`, `air64-ios16`..`26`, `air64-visionos1`..`26` | Apple GPU (AIR 2.5–2.8) | Metal | `.metallib` / `.air` |
| `nvptx64-sm70`..`120` | NVIDIA GPU (PTX) | CUDA | `.ptx` |
| `amdgpu-gfx1100`..`1153`, `amdgpu-gfx1200`, `1201`, `amdgpu-gfx11-generic`, `amdgpu-gfx12-generic` | AMD GPU (RDNA3, RDNA4) | HIP | `.hsaco` |

## How it works

```text
.obs text · .obsbc bitcode · Rust builder API
        │
        ▼
  ir         SSA IR, verifier, parser and bitcode
  opt        optimization passes and LTO
  abi        calling conventions
  regalloc   register allocation
  codegen    instruction selection, per target
  isa        instruction encoding, per target
  obj        ELF · Mach-O · PE/COFF · Wasm · LLVM BC · MetalLib · HSACO · archives · DWARF
        │
        ▼
  ld         executables and shared libraries     jit   in-memory execution
```

Each stage is its own crate under [`crates/`](crates), and the top-level
`obsidian` crate re-exports them with one API for compiling, emitting and
archiving.

## Contributing

Share bug reports and feature requests through
[GitHub issues](https://github.com/vertex-language/obsidian/issues). The
[roadmap](TODO.md) lists what's planned next.

### Run the tests

```bash
cargo check --workspace --tests
cargo test --workspace
cargo check --features jit
```

The integration tests are written once and built for every supported target;
each runs on whatever this machine can run (the JIT on the host, linked
executables through the host C compiler, other targets through qemu if installed):

- `tests/filetests/`: `.obs` files with `; run:` lines, checked at several
  optimization levels on all targets (`tests/filetests.rs` documents the directives;
  `FILETEST=<substring>` filters, `FILETEST_TIMEOUT=<secs>` sets the per-file limit).
- `tests/jit.rs`, `link.rs`, `debug.rs`, `codegen.rs`, `gpu.rs`: checks that need Rust
  on the other side (ABI calls, linking, debug info, instruction selection, GPU).

See [`tests/README.md`](tests/README.md) for the layout and how to add a test.

## Docs

- [**IR reference**](docs/ir.md): the `.obs` IR, its types, opcodes, and text and bitcode formats
- [**Instruction tables**](docs/instruct_table.md): the instructions each target encodes
- [**Roadmap**](TODO.md): targets and features still to come

## Repositories

| | |
| :--- | :--- |
| [`vertex-language`](https://github.com/vertex-language/vertex-language) | The language: tour, examples and home page |
| [`vertex`](https://github.com/vertex-language/vertex) | The compiler, `vsc`, and the core library |
| [`obsidian`](https://github.com/vertex-language/obsidian) | The native backend: code generation and linking |
| [`vscode-vertex`](https://github.com/vertex-language/vscode-vertex) | Editor support |
| [`website`](https://github.com/vertex-language/website) | The website |

## License

Obsidian is dual-licensed under the MIT license and the Apache License
(Version 2.0), at your option. See [LICENSE-APACHE](LICENSE-APACHE),
[LICENSE-MIT](LICENSE-MIT) and [COPYRIGHT](COPYRIGHT) for details.
