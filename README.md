<p align="center">
  <img src="docs/assets/banner.png" alt="The backend for Vertex. Optimizes code and builds multi-platform programs and libraries. From IR to executable, with nothing else to install." width="100%">
</p>

**Obsidian** is the compiler backend for [Vertex](https://github.com/vertex-language/vertex-language).
It takes SSA IR and optimizes it. It turns it into programs and libraries for macOS, Linux and
Windows, and into kernels for Apple, NVIDIA and AMD GPUs. It has its own instruction encoders,
object writers and linker, so there's nothing else to install. It's written in Rust with no
external dependencies, and any frontend can use it.

> [!NOTE]
> Obsidian is the backend behind `vsc`, the Vertex compiler. To build Vertex programs, start
> with [vertex-language/vertex](https://github.com/vertex-language/vertex).

## Highlights

- **One IR, every target.** SSA with block parameters, written as `.obs` text, `.obsbc`
  bitcode, or built from Rust.
- **CPUs.** x86-64, AArch64, SystemZ and M68k, each with its own instruction selector and
  encoder.
- **GPUs.** Apple (AIR to `.metallib`), NVIDIA (PTX) and AMD (machine code in `.hsaco`, for
  RDNA3, RDNA4 and CDNA3), from the same kernels.
- **Optimizer.** Six levels, inlining, cold-code outlining and whole-program LTO.
- **Objects and linking.** ELF, Mach-O and PE/COFF objects, archives, and a linker for
  executables (static, dynamic, PIE) and shared libraries.
- **Debug info.** DWARF line tables, `.eh_frame` unwind info, CodeView and Windows SEH.
- **JIT.** Run IR in memory, behind the `jit` feature.
- **`no_std`.** The core crates need only `core` and `alloc`. The JIT, the system-library
  lookup and the command-line tool use `std`.

## Quickstart

### Build Obsidian

Install a current stable Rust with [rustup](https://rustup.rs), then run:

```bash
git clone https://github.com/vertex-language/obsidian
cd obsidian
cargo build --release -p obsidian-cli
```

The command-line tool is written to `target/release/obsidian`.

### Build a program

Save this as `main.obs`. It targets Apple silicon Macs and prints a line with `puts` from the C
library:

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

Build and run it. `--dynamic` links against the system's C library:

```bash
obsidian build main.obs -O2 --dynamic -o app
./app
```

### Compile a GPU kernel

A kernel is a function marked `kernel`. Save this as `add.obs`:

```text
module @add

export kernel fn @vector_add(%a: ptr(device, f32, read), %b: ptr(device, f32, read), %c: ptr(device, f32), %n: i32) {
entry:
    %i = gpu.thread_id.x
    %ok = i32.cmp.ult %i, %n
    br_if %ok, body, done
body:
    %i64 = i64.ext.u %i
    %four = i64.const 4
    %off = i64.mul %i64, %four
    %pa = ptr.add %a, %off
    %x = f32.load %pa
    %pb = ptr.add %b, %off
    %y = f32.load %pb
    %s = f32.add %x, %y
    %pc = ptr.add %c, %off
    f32.store %pc, %s
    br done
done:
    ret
}
```

Then compile it for each GPU you want. Each file loads with that platform's own API:

```bash
obsidian compile add.obs --target=air64-macos14 -O2 -o add.metallib    # Metal: newLibraryWithData
obsidian compile add.obs --target=nvptx64-sm80 -O2 -o add.ptx          # CUDA: cuModuleLoadData
obsidian compile add.obs --target=amdgpu-gfx1100 -O2 -o add.hsaco      # HIP: hipModuleLoadData
```

## Targets

### CPUs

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

LLVM-style triples such as `x86_64-unknown-linux-gnu` work too.

### GPUs

| GPU | Targets | Output | Run on |
| :--- | :--- | :--- | :--- |
| Apple | `air64-macos13`..`26`, `air64-ios16`..`26`, `air64-visionos1`..`26` | `.metallib` (AIR 2.5–2.8) | Apple silicon Macs |
| NVIDIA | `nvptx64` (sm_75), `nvptx64-sm80`, `nvptx64-sm90`... | `.ptx` | Tesla T4 (sm_75) |
| AMD RDNA3 | `amdgpu-gfx1100`..`1103`, `amdgpu-gfx1150`..`1153`, `amdgpu-gfx11-generic` | `.hsaco`, wave32 | Radeon RX 7900 XTX |
| AMD RDNA4 | `amdgpu-gfx1200`, `amdgpu-gfx1201`, `amdgpu-gfx12-generic` | `.hsaco`, wave32 | Radeon RX 9070 XT |
| AMD CDNA3 | `amdgpu-gfx942`, `amdgpu-gfx9-4-generic` | `.hsaco`, wave64 | Instinct MI325X |

The last column is the hardware each backend's test suite has run on. PTX is written in the
lowest ISA version the code needs; a suffix such as `-ptx7.8` sets the highest one allowed. The GPU backends share
their analyses: memory spaces, divergence, and precise math written in plain IR. They support
`f16`, `bf16`, vectors, atomics, subgroup operations and barriers. The AMD backend also has a
simulator that runs its whole test suite without a GPU. See each backend's README for details
and limits, for example the [AMD backend](crates/codegen/amdgpu/README.md).

## Use the command line

| Command | What it does |
| :--- | :--- |
| `obsidian verify main.obs --strict` | Check that the IR is well formed |
| `obsidian opt main.obs -O2 -o main.opt.obs` | Optimize IR and write the result |
| `obsidian compile main.obs -O2 -o main.o` | Compile to an object file, or a GPU kernel file |
| `obsidian build a.obs b.obs -O2 -o app` | Compile and link one or more files into a program |
| `obsidian run sum.obs -O2 --fn=main` | Optimize and run a function in memory, through the JIT |

| Option | Commands | What it does |
| :--- | :--- | :--- |
| `-O0`..`-O3`, `-Os`, `-Oz` | all but `verify` | Optimization level |
| `--target=<target>` | all | Overrides the module's `target` line |
| `--emit=<kind>` | `compile` | GPU output: `metallib`, `air`, `air-ll`, `ptx`, `hsaco` or `asm` |
| `--fast-math` | `compile` | Approximate GPU math instructions for `f32` and halves |
| `--dynamic`, `--pie`, `--shared` | `build` | A dynamic executable, a position-independent one, or a shared library |
| `--lib=<path[:sym,...]>` | `build` | Link against a shared library |
| `--soname=<name>`, `--entry=<name>`, `--no-sign` | `build` | Library name, entry point, and skipping the macOS ad-hoc signature |
| `--features=<spec>` | all | Target features to turn on or off, such as `+lse` or `+fma,-avx2` |

## Use the library

Build a module in Rust, check it, optimize it at `-O2`, and emit a native object file:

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

Modules can also come from text with `ir::parse_module`. These functions cover the other outputs:

| Function | Output |
| :--- | :--- |
| `compile_module_to_asm` | Assembly text |
| `compile_modules_to_archive` | A static library (`.a` or `.lib`) |
| `compile_module_to_metallib` | An Apple GPU `.metallib` |
| `compile_module_to_ptx` | NVIDIA PTX text |
| `compile_module_to_hsaco` | An AMD GPU code object, with its assembly |

Each GPU function has an `_opt` form that optimizes first. Linking is in `obsidian::ld`, and the
JIT in `obsidian::jit`.

### Features

| Feature | What it adds |
| :--- | :--- |
| `jit` | Run IR in memory |
| `sysroot` | Find system libraries to link against: macOS SDK stubs, and the export tables of Windows DLLs, so Windows programs link without Visual Studio |
| `parallel` | Compile a module's functions on several threads |

## Optimize code

| Level | Use it for |
| :--- | :--- |
| `-O0` | The fastest builds, with no optimization |
| `-O1` | Quick, basic cleanup |
| `-O2` | The default for release builds |
| `-O3` | The fastest code |
| `-Os`, `-Oz` | Smaller code, and the smallest code |

A function can override its level with `opt(none|size|minsize|speed)` and take `inline(...)`
and `cold` hints. The passes are SROA, mem2reg, SCCP, CSE, LICM, store-to-load forwarding, tail
calls, CFG simplification, dead-code elimination, inlining and cold-code outlining. LTO merges
modules, propagates constants across them, devirtualizes calls and drops unused symbols.

## How it works

```text
.obs text · .obsbc bitcode · Rust builder API
        │
        ▼
  ir         SSA IR: verifier, parser, printer and bitcode
  opt        optimization passes and LTO
        │
        ├──────────────────────────────┐
        ▼                              ▼
  CPUs                           GPUs
  abi        calling conventions     gpu        shared analyses and math
  regalloc   register allocation     codegen    AIR · PTX · AMD
  codegen    instruction selection   isa        AMD encoding
  isa        instruction encoding    obj        metallib · hsaco
  obj        ELF · Mach-O · COFF
        │
        ▼
  ld         executables and shared libraries        jit   in-memory execution
```

Each stage is its own crate under [`crates/`](crates), and the top-level `obsidian` crate
re-exports them with one API:

| Area | Crates |
| :--- | :--- |
| IR and optimizer | [`ir`](crates/ir), [`opt`](crates/opt) |
| CPU code generation | [`abi`](crates/abi), [`regalloc`](crates/regalloc), [`codegen/x86`](crates/codegen/x86), [`aarch64`](crates/codegen/aarch64), [`systemz`](crates/codegen/systemz), [`m68k`](crates/codegen/m68k), and their encoders in [`isa/`](crates/isa) |
| GPU code generation | [`gpu`](crates/gpu), [`codegen/air`](crates/codegen/air), [`nvptx`](crates/codegen/nvptx), [`amdgpu`](crates/codegen/amdgpu), [`isa/amdgpu`](crates/isa/amdgpu) |
| Objects | [`obj`](crates/obj/obj), [`elf`](crates/obj/elf), [`macho`](crates/obj/macho), [`coff`](crates/obj/coff), [`wasm-bin`](crates/obj/wasm-bin), [`ar`](crates/obj/ar), [`dwarf`](crates/obj/dwarf), [`llvm-bc`](crates/obj/llvm-bc), [`metallib`](crates/obj/metallib), [`hsaco`](crates/obj/hsaco) |
| Linking and running | [`ld`](crates/obj/ld), [`sysroot`](crates/obj/sysroot), [`jit`](crates/obj/jit) |
| Tool | [`cli`](crates/cli) |

## Contributing

Share bug reports and feature requests through
[GitHub issues](https://github.com/vertex-language/obsidian/issues). The [roadmap](TODO.md) lists
what's planned next.

### Run the tests

```bash
cargo test --workspace
cargo check --features jit
```

Each integration test is written once and built for every CPU target. It runs wherever this
machine can run it: through the JIT on the host, as an executable linked with the host C
compiler, or under an emulator (qemu, Rosetta) if one is installed. Targets it can't run are
still compiled, emitted and read back.

- `tests/filetests/`: `.obs` programs with `; run:` lines, checked at several optimization
  levels. `FILETEST=<text>` picks files, `FILETEST_TIMEOUT=<secs>` sets the limit per file.
- `tests/jit.rs`, `link.rs`, `debug.rs`, `codegen.rs`, `gpu.rs`: what a `.obs` file can't
  express, such as calls into Rust, linking, debug info, instruction choice, and GPU kernels.

See [`tests/README.md`](tests/README.md) for the layout and how to add a test. Each GPU backend
also has its own tests, including runs on the hardware listed under [Targets](#gpus).

## Docs

- [**IR reference**](docs/ir.md): the `.obs` IR, its types and opcodes, and the text and
  bitcode formats
- [**Instruction tables**](docs/instruct_table.md): the instructions each CPU target encodes
- [**Tests**](tests/README.md): how the integration tests are laid out and run
- [**Roadmap**](TODO.md): targets and features still to come

## Repositories

| Repository | What's there |
| :--- | :--- |
| [`vertex-language`](https://github.com/vertex-language/vertex-language) | The language: tour, examples and home page |
| [`vertex`](https://github.com/vertex-language/vertex) | The compiler, `vsc`, and the core library |
| [`obsidian`](https://github.com/vertex-language/obsidian) | The backend: optimization, code generation and linking |
| [`vscode-vertex`](https://github.com/vertex-language/vscode-vertex) | Editor support |
| [`website`](https://github.com/vertex-language/website) | The website |

## License

Obsidian is dual-licensed under the MIT license and the Apache License (Version 2.0), at your
option. See [LICENSE-APACHE](LICENSE-APACHE), [LICENSE-MIT](LICENSE-MIT) and
[COPYRIGHT](COPYRIGHT) for details.
