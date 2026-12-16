# Obsidian `.obs` Bedrock SSA IR Specification

`.obs` is Obsidian's target-aware, `#![no_std]`-first **Bedrock SSA Intermediate Representation** implemented in [`crates/ir`](../crates/ir). It sits between language frontends (or human-written `.obs` text) and Obsidian's SSA optimizer, linear-scan register allocator, and native machine code generators.

For the exhaustive 130-opcode catalog, see [Instruction Reference Table](instruct_table.md).

---

## 1. Design Principles

1. **Flat 16-byte SSA Arena:** Every instruction is a fixed `16`-byte `#[repr(C, align(16))]` `InstNode` stored in `Function::insts: Vec<InstNode>` (4 instructions per 64-byte L1 cache line). A `Value(i)` is literally an index into `Function::insts[i]`.
2. **Basic Block Parameters (No `phi` Nodes):** Control-flow joins pass SSA values explicitly on branch edges (`br loop(%i_next, %acc_next)`), matching Cranelift/MLIR/SIL style. Every block parameter is itself a `Value` defined by an `Opcode::BlockParam` node.
3. **Signless Integers, Explicit Operations:** Integer types (`i8`, `i16`, `i32`, `i64`, `i128`) carry no signedness; signed vs. unsigned semantics live on the opcode (`div.s` vs. `div.u`, `shr.s` vs. `shr.u`, `cmp.slt` vs. `cmp.ult`, `ext.s` vs. `ext.u`).
4. **No Aggregate Types in SSA:** Structs, arrays, and unions live in memory (`StackSlot`, `ConstDef`, `GlobalDef`, `TlsDef`) accessed via `ptr` + byte offsets. `obsidian-opt`'s `sroa` and `mem2reg` passes automatically decompose non-escaping stack aggregates into pure SSA registers.
5. **Zero-Allocation Hot Paths & `#![no_std]`:** All IR structures, formatting, parsing, and verification require only `core` + `alloc` with zero external crate dependencies.

---

## 2. Type System

`.obs` defines **10 primitive Bedrock value types** plus `void` for side-effect-only instructions:

| `.obs` Type | Rust `ir::Type` | Width | Notes |
| :--- | :--- | :--- | :--- |
| `void` | `Type::Void` | 0 | No SSA value (`store`, `br`, `br_if`, `ret`, `trap`, `mem.fence`, etc.) |
| `i1` | `Type::I1` | 1 bit | Boolean predicate produced by `ICmp`, `FCmp`, `*Ovf*`, `AddCarry`, `SubBorrow`, `AtomicCas` |
| `i8` | `Type::I8` | 8 bits | Signless 8-bit integer |
| `i16` | `Type::I16` | 16 bits | Signless 16-bit integer |
| `i32` | `Type::I32` | 32 bits | Signless 32-bit integer |
| `i64` | `Type::I64` | 64 bits | Signless 64-bit integer |
| `i128` | `Type::I128` | 128 bits | Signless 128-bit integer (lowered as 2-GPR `RegPair` with 16-byte spill fallback) |
| `f32` | `Type::F32` | 32 bits | IEEE-754 binary32 single-precision float |
| `f64` | `Type::F64` | 64 bits | IEEE-754 binary64 double-precision float |
| `ptr` | `Type::Ptr` | Target width (`ptr_bits`) | Opaque target-sized memory address (`64`-bit on `x86_64`/`AArch64`) |
| `v128` | `Type::V128` | 128 bits | Portable 128-bit SIMD vector (lane interpretation via `SimdLane`: `i8x16`, `i16x8`, `i32x4`, `i64x2`, `f32x4`, `f64x2`) |

---

## 3. Data Model & Memory Layout

### Module Structure (`ir::Module`)
A `Module` owns a target specification (`Target`) and five symbol-indexed declaration tables unified by `Sym(u32)`:

- **`consts: Vec<ConstDef>`** — Read-only byte buffers (`.rodata` / `__TEXT,__const` / `.rdata`) with optional `DataReloc`s, `Linkage`, and `SymAttrs`.
- **`globals: Vec<GlobalDef>`** — Mutable or read-only static storage (`.data` / `.bss`) with byte initializers or scalar `init_bits`, optional `DataReloc`s, `Linkage`, and `SymAttrs`.
- **`tls_vars: Vec<TlsDef>`** — Thread-local storage (`.tdata` / `.tbss`, Darwin `__thread_vars`/`__thread_data`/`__thread_bss`, Windows `.tls$`).
- **`extern_fns: Vec<ExternFn>`** — External function signatures (with `CallConv` and `is_variadic`).
- **`functions: Vec<Function>`** — Defined functions (or forward-declared stubs populated via `define_function_body`).
- **`source_files: Vec<String>`** — Source file table referenced by 8-byte `SourceLoc { file_id, line, col }` records for DWARF `.debug_line`.

Embedded pointers inside static data (vtables, jump/dispatch tables, static references) are represented via:
```rust
DataReloc { offset: u32, sym: Sym, addend: i64 }
```

### Function Arena & Side Tables (`ir::Function`)
To keep `InstNode` strictly **16 bytes**, variable-length payloads live in compact per-function side tables indexed from `InstNode::args`:

| Side Table | Indexed By | Used For |
| :--- | :--- | :--- |
| `insts: Vec<InstNode>` | `Value(i)` | Flat array of all SSA nodes (`BlockParam`, instructions, `ResultProj`, `Tombstone`) |
| `blocks: Vec<BlockData>` | `Block(b)` | Basic blocks (`Block(0)` is always `entry`); holds `name`, `params: Vec<Value>`, `insts: Vec<Value>`, `unroll_hint` |
| `const_pool: Vec<u64>` | `Const` / `V128Shuffle` | 64-bit constants (1 slot), `i128` constants (2 slots `[lo, hi]`), and 16-byte shuffle masks (2 slots) |
| `value_lists: Vec<Vec<Value>>` | `Call`, `CallIndirect`, `TailCall`, `TailCallIndirect`, `Br`, `Ret` | Variable-length call/branch/return argument lists |
| `br_if_targets: Vec<BrIfTarget>` | `BrIf` | `(then_bb, then_args, else_bb, else_args)` |
| `br_tables: Vec<BrTableData>` | `BrTable` | `(default_bb, Vec<(u64, Block)>)` |
| `call_unwinds: Vec<CallUnwindTarget>` | `CallUnwind` | `(sym, args, normal_bb, normal_args, unwind_bb, unwind_args)` |
| `locs: Vec<SourceLoc>` | `Value(i)` (parallel) | Optional 8-byte debug locations adding 0 bytes to `InstNode` |

### Linkages, Calling Conventions & Attributes
- **`Linkage`:** `local` (internal), `export` (global public), `extern` (imported), `weak` (`STB_WEAK` / `N_WEAK_DEF`).
- **`CallConv`:** `Fast` (default, omitted in text), `cc(c)`, `cc(cold)`, `cc(preserve)`.
- **`FnAttrs`:** `inline(hint | always | never)`, `cold`, `noreturn`, `no_prologue`, `variadic`, `align(N)`, `section("...")`.
- **`SymAttrs`:** `align = N`, `section = Some("...")`, `used = true` (`S_ATTR_NO_DEAD_STRIP` / `N_NO_DEAD_STRIP`).

---

## 4. SSA Semantics & Control Flow

### Basic Block Parameters (Entry & Join Edges)
- **`Block(0)` (`entry`)** receives the function's parameters in `blocks[0].params`.
- **Non-entry blocks (`Block(1+)`)** declare typed parameters in their header, e.g. `loop(%v4: i64, %v5: i64):`.
- Every incoming `br`, `br_if`, or `call.unwind` edge must pass the exact number and types of SSA `Value`s expected by the destination block.
- On backedges and cyclic parameter swaps (e.g. `br loop(%b, %a)`), register allocation and lowering resolve parallel copies safely without clobbering live values, and `obsidian-regalloc` actively coalesces loop backedge updates into their header `BlockParam` register.

### Two-Result Instructions (`HAS_SECOND_RESULT` + `ResultProj`)
Instructions returning two values (`DivRemS/U`, `AddOvfS/U`, `SubOvfS/U`, `MulOvfS/U`, `AddCarry`, `SubBorrow`, `MulWideS/U`, `AtomicCas`, and 2-register `Pair` calls) set `InstFlags::HAS_SECOND_RESULT` on node `Value(k)` and immediately allocate an `Opcode::ResultProj` node at `Value(k + 1)` carrying the secondary type. In `.obs` text they print and parse as:

```text
%v3, %v4 = i64.add.ovf_s %v0, %v1
```

### Multi-Way Switches & Unwinding
- `br_table` transfers control to a matching case block or `default_bb` (case target blocks take zero block parameters).
- `call.unwind` is a block terminator with two successor edges: `normal_bb` (reached on normal return, where the `CallUnwind` value is live) and `unwind_bb` (an exception landing pad registered in the Itanium ABI `.gcc_except_table` LSDA).

---

## 5. `.obs` Textual Grammar

`.obs` text is human-readable and round-trips through `Display` (`crates/ir/src/fmt/`) and the `#![no_std]` parser (`crates/ir/src/parse/mod.rs`). Comments begin with `;` or `//` outside string literals and extend to end of line.

```ebnf
module        ::= module_hdr? target_hdr? top_decl* ;

module_hdr    ::= "module" "@" ident ;
target_hdr    ::= "target" ( target_triple | target_kv ("," target_kv)* ) ;
target_triple ::= "x86_64-linux" | "x86_64-unknown-linux-gnu"
                | "x86_64-macos" | "x86_64-apple-darwin"
                | "x86_64-windows" | "x86_64-pc-windows-msvc"
                | "x86_64-android" | "x86_64-linux-android"
                | "aarch64-linux" | "aarch64-unknown-linux-gnu"
                | "aarch64-macos" | "aarch64-apple-darwin" | "arm64-macos" | "arm64-apple-darwin"
                | "aarch64-windows" | "aarch64-pc-windows-msvc"
                | "aarch64-android" | "aarch64-linux-android"
                | "systemz-linux" | "s390x-linux" | "s390x-unknown-linux-gnu"
                | "m68k-bare" | "m68k-none" | "m68k-unknown-none-elf"
                | "riscv64-linux" | "riscv64gc-unknown-linux-gnu"
                | "wasm32-wasi" | "wasm32-wasip1"
                | nvptx64_triple | air64_triple | amdgpu_triple ;
target_kv     ::= "arch" "=" arch_name | "os" "=" ident | "abi" "=" ident
                | "tls" "=" "emulated" | "gpu" "=" ( "sm_" uint | gfx_name )
                | "co" "=" ( "5" | "6" ) | "wave" "=" ( "32" | "64" )      (* amdgpu *)
                | ("os_version" | "ptx") "=" uint "." uint ;
arch_name     ::= any `Arch::as_str` name (`x86_64`, `x86`, `aarch64`, `systemz`, `m68k`, `riscv64`, `wasm32`, …)
                | "x86_32" | "arm64" | "s390x" ;            (* aliases *)

top_decl      ::= global_asm | const_decl | global_decl | tls_decl | extern_fn | func_def ;

global_asm    ::= "global_asm" string_lit ;
const_decl    ::= "const" "@" ident ":" "[" uint "x" "i8" "]" data_init? data_attrs ;
global_decl   ::= "global" linkage? "readonly"? "@" ident ":"
                  ( "[" uint "x" "i8" "]" data_init? | type "=" int_lit ) data_attrs ;
tls_decl      ::= "tls" linkage? "@" ident ":"
                  ( "[" uint "x" "i8" "]" data_init? | type "=" int_lit ) data_attrs ;
data_init     ::= "=" ( string_lit | "x" '"' hex_byte* '"' ) ;    (* omitted when all bytes are zero *)
data_attrs    ::= ("," "align" "=" uint)? ("," data_attr)* ;
data_attr     ::= "reloc(" uint "," "@" ident ("," int_lit)? ")"   (* pointer to a symbol at a byte offset *)
                | "section(" string_lit ")" | "used" | "hidden" | "protected"
                | "fn_const(" uint "," type ")" | "space(" ident ")" ;

extern_fn     ::= "extern" call_conv? "fn" "@" ident "(" ext_params? ")" ret_spec? arg_ext? ;
ext_params    ::= param ("," param)* ("," "...")? | "..." ;

func_def      ::= linkage fn_attr* "fn" "@" ident "(" fn_params? ")" ret_spec? arg_ext? "{" block+ "}" ;
linkage       ::= "local" | "export" | "extern" | "weak" ;
call_conv     ::= "cc(c)" | "cc(cold)" | "cc(preserve)" ;
fn_attr       ::= call_conv | "inline(hint)" | "inline(always)" | "inline(never)"
                | "opt(none)" | "opt(size)" | "opt(minsize)" | "opt(speed)"
                | "cold" | "noreturn" | "no_prologue" | "variadic" | "align(" uint ")" ;
fn_params     ::= param ("," param)* ;
param         ::= "%" ident ":" type param_attr* ;
param_attr    ::= "byval(" uint "," uint ")"   (* a `ptr` to an aggregate of (size, align) passed by value *)
                | arg_ext ;
arg_ext       ::= "sext" | "zext" ;           (* narrow integers widened by the caller (or callee, for returns) *)
ret_spec      ::= "->" ( type | "(" type ("," type)* ")" ) ;

block         ::= ident ( "(" block_params ")" )? ":" inst* ;
block_params  ::= "%" ident ":" type ("," "%" ident ":" type)* ;

inst          ::= ( lhs "=" )? op_expr ;
lhs           ::= "%" ident ( "," "%" ident )? ;

type          ::= "void" | "i1" | "i8" | "i16" | "i32" | "i64" | "i128"
                | "f32" | "f64" | "ptr" | "v128" ;
```

A few instruction forms worth spelling out:

| Form | Meaning |
|---|---|
| `%r = call @f(%a, %b) -> i64` | Arguments take their `byval`/`sext`/`zext` attributes from `@f`'s declaration. |
| `%c = f64.cmp.<cc> %a, %b` | Float compare; `<cc>` is `eq`, `ne`, `lt`, `le`, `gt`, `ge` (ordered), `ord` or `uno`. |
| `mem.copy %dst, %src, %len` / `mem.move %dst, %src, %len` | `mem.move` allows the two ranges to overlap; `mem.copy` does not. |
| `va.start %ap` / `%x = i64.va.arg %ap` / `va.end %ap` | Variable arguments in a `variadic` function; `%ap` points at a `va_list`-sized slot. |

**ABI notes.**
- `byval(size, align)` follows each target's C ABI.
  - On x86-64 SysV, the caller copies the aggregate into its stack argument area.
  - On AArch64 (AAPCS64, Apple, Windows), an aggregate over 16 bytes goes as a pointer to a copy the caller makes. Smaller ones are copied into the stack argument area.
- The JIT has no loader for native thread-local storage. Code it runs must use `tls=emulated`, and the JIT provides `__emutls_get_address` itself. `obsidian run` sets this automatically.

### Complete `.obs` Example

```text
module @demo
target arch=aarch64, os=macos, abi=darwin

export fn @sum_to(%v0: i64) -> i64 {
entry:
    %v1 = i64.const 0
    br loop(%v1, %v1)

loop(%v2: i64, %v3: i64):
    %v4 = i64.cmp.slt %v2, %v0
    br_if %v4, body, exit

body:
    %v5 = i64.add %v3, %v2
    %v6 = i64.add %v2, 1
    br loop(%v6, %v5)

exit:
    ret %v3
}
```

You can verify, optimize, compile, or JIT-execute any `.obs` file directly with `obsidian-cli`:

```bash
cargo run -p obsidian-cli -- verify demo.obs --strict
cargo run -p obsidian-cli -- opt -O2 demo.obs
cargo run -p obsidian-cli -- compile -O2 demo.obs -o demo.o
cargo run -p obsidian-cli -- run -O2 demo.obs --fn=main
```

---

## 6. Verifier Invariants (`verify_function` / `verify_module`)

Before optimization or codegen, `ir::verify_module_with_options(&module, VerifyOptions::STRICT)` enforces:

1. **Module Integrity:** Every `Sym` points to an in-bounds declaration; every `DataReloc` references a valid `Sym` and fits within its section buffer.
2. **Block & Terminator Structure:** Non-empty `blocks` with `Block(0)` matching `param_types`; every block ends with exactly one `is_terminator()` instruction and contains no mid-block terminators.
3. **Side-Table Bounds:** All `const_pool`, `value_lists`, `br_if_targets`, `br_tables`, `call_unwinds`, `Block`, `Sym`, and `Value` indices are in range and never reference `Tombstone` nodes.
4. **Type Legality:** Operand and result types match opcode requirements (width checks on `Ext*`/`Trunc`/`Bitcast`, `i1` conditions on `BrIf`/`Select`, matching `Ret` arity/types, matching edge argument arity/types on every `Br`/`BrIf`/`CallUnwind` target).
5. **Strict SSA Dominance:** Using a Cooper–Harvey–Kennedy dominator tree, every operand `Value` used by an instruction in reachable block `B` must be defined in a block strictly dominating `B`, or earlier within `B` itself.
6. **Exact `use_count` Consistency (`VerifyOptions::STRICT`):** Every live `InstNode::use_count` matches the exact saturating count of live downstream references across all reachable blocks.

---

## 7. Compilation & Optimization Flow

```mermaid
flowchart TD
    A["Frontend AST / MIR or .obs Text (parse_module)"] --> B["ir::Module (16-byte InstNode SSA Arena)"]
    B --> C["ir::verify_module_with_options (STRICT)"]
    C --> D["obsidian-opt (11-Pass SSA Pipeline: -O1 / -O2 / -O3)"]
    D --> D1["simplify_cfg -> sroa -> mem2reg -> memopt -> simplify -> sccp -> cse -> licm -> dce -> inline -> tco"]
    D1 --> E["obsidian-regalloc (Liveness, Linear Scan, Coalescing, Poletto-Sarkar Eviction)"]
    E --> F1["obsidian-codegen-x86 (x86_64: SysV64 / Win64 / Darwin)"]
    E --> F2["obsidian-codegen-aarch64 (AArch64: AAPCS64 / Darwin / Win64)"]
    F1 --> G["obsidian-obj::Artifact + obsidian-dwarf (.debug_line, .eh_frame, LSDA, .pdata/.xdata)"]
    F2 --> G
    G --> H1["Relocatable Objects (.o / .obj): obsidian-elf / obsidian-macho / obsidian-coff"]
    G --> H2["Static Archives (.a / .lib): obsidian-ar"]
    G --> H3["Static & Dynamic Executables: obsidian-ld (ELF / Mach-O / PE32+)"]
    G --> H4["In-Memory W^X Execution: obsidian-jit"]
```

### Stage Responsibilities
1. **IR Construction & Strict Verification (`obsidian-ir`):** Frontends emit SSA via `Function` builders or parse `.obs` text, then validate structural/dominance/type invariants.
2. **SSA Optimization (`obsidian-opt`):** Runs iterative fixpoint rounds according to `OptLevel::{None, Basic, Default, Aggressive}`—folding constants/CFG, scalarizing and promoting stack frames (`sroa` → `mem2reg` → `memopt`), removing redundancy (`simplify`, `sccp`, `cse`, `licm`, `dce`), inlining small callees (`inline`), and converting tail recursion to constant-stack jumps (`tco`).
3. **ABI & Register Allocation (`obsidian-abi`, `obsidian-regalloc`):** Computes live intervals, folds `StackSlot` addresses directly to `[SP + off]`, allocates GPRs, `RegPair`s (`i128`), and FP/SIMD registers (`XMM`/`V`), promotes call-spanning values into callee-saved registers, coalesces loop `BlockParam`s, and evicts furthest-use intervals under pressure.
4. **Target Instruction Selection (`obsidian-codegen-x86`, `obsidian-codegen-aarch64`):** Lowers all 130 opcodes onto Layer-0 `obsidian-isa-*` encoders with hardware-specific idioms (SIB/`LEA`, barrel-shift & `LDP`/`STP` fusion, O(1) inline PC-relative jump tables, native TLS, and unwind call-site metadata).
5. **Packaging, Linking & Execution (`obsidian-obj`, `obsidian-dwarf`, `obsidian-elf`, `obsidian-macho`, `obsidian-coff`, `obsidian-ar`, `obsidian-ld`, `obsidian-jit`):** Emits relocatable objects, static libraries, static or dynamically linked standalone executables, or maps executable pages directly into memory for JIT execution.
