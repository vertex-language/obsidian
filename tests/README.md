# obsidian's integration tests

Each test is written once and compiled for every CPU target obsidian
supports. No test is written for one host. What a test can also *run*
depends on the machine it's on, and the harness works that out:

- code for this machine's own target runs in-process through the JIT, and
  as an executable linked by the system C compiler;
- code for other targets runs as an executable when an emulator and a C
  toolchain for that target are installed (qemu-user and a cross `gcc` on
  Linux, Rosetta on Apple Silicon);
- everything else is still compiled, emitted and read back, so a change
  that breaks a target shows up on any machine.

The CPU targets are aarch64-macos, x86_64-macos, x86_64-linux,
aarch64-linux, x86_64-windows, aarch64-windows, systemz-linux and m68k-bare.

## Layout

```text
tests/
├── common/mod.rs   the harness: targets, what this machine can run, compile/emit/link helpers
├── filetests.rs    runs every .obs file under filetests/ and every case under built/
├── filetests/      .obs programs, one folder per area
│   ├── core/       arithmetic, control flow, switches, tail calls, register pressure
│   ├── memory/     stack slots, globals, atomics, mem.fill / mem.copy / mem.move
│   ├── abi/        argument passing, pair and float returns, i128, varargs, byval
│   ├── unwind/     calls with landing pads
│   ├── float/      scalar float operations and conversions
│   ├── simd/       v128 operations
│   ├── isa/        target-specific code (inline asm), under isa/<arch>/
│   ├── tls/        thread locals
│   └── opt/        optimizer passes, checked by result and by the optimized IR
├── built/          cases made with the Rust API instead of text (big or generated modules)
├── jit.rs          the JIT on this machine, with Rust on the other side of the call
├── link.rs         objects, archives, shared libraries, obsidian-ld, LTO
├── debug.rs        DWARF, CodeView and unwind tables in every object format
├── codegen.rs      which instructions come out: target features, jump tables, register choice
└── gpu.rs          the same kernels lowered to Metal (AIR), CUDA (PTX) and HIP (AMD)
```

Rule of thumb for where a new test goes: if it's about what a program
computes, it's a filetest. A Rust test file is for what a `.obs` file can't
express: calling into Rust, inspecting machine code or object files, linking,
or tools outside obsidian.

## Running them

```bash
cargo test --workspace
```

Only one file, or one test:

```bash
cargo test --test filetests
cargo test --test codegen jump_tables
```

Environment variables for `filetests`:

| Variable | Effect |
| --- | --- |
| `FILETEST` | Only run files (and built cases) whose path contains this text, e.g. `FILETEST=memory/atomics` |
| `FILETEST_TIMEOUT` | Seconds before a file is reported as hung (default 120) |

For `gpu.rs`, set `PTXAS` if `ptxas` isn't on `PATH`, and `OBSIDIAN_LLVM_BIN` to the folder of
LLVM's tools to have them read the AMD code.

Each `.obs` file is checked in a child process, several at a time, so a
crash or hang in generated code fails that file and names the last step it
reached, e.g. `opt/licm_loop.obs [aarch64-linux O2]`, and the rest keep
going. All failures are printed together at the end, with a summary of which
targets this machine could run.

## Filetests

A filetest is an ordinary `.obs` module without a `target` line; the runner
sets the target. Directives go in `;` comments at the top:

```text
; Sums 0..n with block parameters.
; run: @sum_to_n(100) == 4950
; run: @sum_to_n(0) == 0
module @sum

export fn @sum_to_n(%p0: i64) -> i64 {
  ...
}
```

| Directive | Meaning |
| --- | --- |
| `; run: @f(args) == expected` | Call `@f` and compare the result. Integers only; hex and `_` separators are allowed. Without `== expected`, the call just mustn't crash. |
| `; targets: x86_64-linux aarch64-linux` | Only these targets. Default: all of them. |
| `; opt: O0 O2` | Optimization levels to build at: `O0` to `O3`, `Os`, `Oz`. Default: `O0 O2`. |
| `; after O2 lacks: stack.slot, .load` | After optimizing at that level, the printed module contains none of these. |
| `; after O2 has: tailcall @f` | After optimizing at that level, the printed module contains each of these. |
| `; features: aarch64 +lse,+pmull` | Also build with these target features, on targets whose name starts with `aarch64`. |

An `after` directive adds its level to `opt:` by itself. Any other comment
lines at the top describe the test; say what it covers and how the expected
values come about.

For each file, on each target and level, the runner:

1. parses and verifies the module, and checks it round-trips through text
   and through bitcode;
2. optimizes, verifies again, and applies the `after` checks;
3. compiles, emits an object and reads it back;
4. runs the `run:` lines through the JIT, if the target is this machine's;
5. links an executable whose generated `main` makes each call and checks
   it, if this machine can run the target, and runs it.

Functions under test take and return integers or pointers, and results are
compared at the width of the return type. Floats, vectors and aggregates are
tested inside the module, which returns an integer: bits of a float, a sum
of lanes, or a code saying which check failed.

### Adding a filetest

1. Pick the folder for its area, or `isa/<arch>/` for target-specific code
   (then add a `targets:` line).
2. Write the module and its `run:` lines. Work out the expected values
   independently of obsidian: by hand, or from the same computation in Rust.
3. Run `FILETEST=<your file> cargo test --test filetests`.

### Built cases

`built/` holds cases made with the Rust API: modules too big or too regular
to keep as text (`wide.rs`), and generated ones (`fuzz.rs`, random ALU
programs whose O0 results are the expected values at O2 and O3). Each case
is a `Built { name, module, runs, opts }` listed in `built/mod.rs`, and the
`built_cases` test puts it through the same checks as a file.
