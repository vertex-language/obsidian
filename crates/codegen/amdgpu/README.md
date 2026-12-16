# obsidian-codegen-amdgpu

`#![no_std]` AMD GPU backend: Obsidian kernels to GFX11 (RDNA3) or GFX12 (RDNA4) machine
code in wave32, or GFX942 (CDNA3: MI300A, MI300X, MI325X) in wave64, in a `.hsaco` code object
that `hipModuleLoadData` loads.

```sh
obsidian compile k.obs --target=amdgpu-gfx1100 -O2 -o k.hsaco    # or gfx11-generic, gfx1201, gfx12-generic, gfx942, gfx9-4-generic...
obsidian compile k.obs --target=amdgpu-gfx1100 -O2 --emit=asm -o -
```

From Rust: `obsidian::compile_module_to_hsaco` (`_opt` to optimize first).

- `prepare`: every call inlined, traps turned into conditions on a block, one latch per loop.
  Block copies and fills (`mem.copy`, `mem.move`, `mem.fill`) become loads and stores first,
  by `obsidian_gpu::bulk`: up to 128 bytes in place, longer or unknown lengths as a loop of
  16-byte moves. The addresses may have any alignment: LLVM allows unaligned accesses in
  every memory space on these families, given the unaligned mode the HSA ABI has the driver
  set. The simulator follows the same rule, and so do both cards.
- `flow`: how the control flow runs on a wave whose lanes disagree. A uniform branch is a
  branch. A divergent one that is a nested `if`/`else` saves, narrows and restores EXEC. Any
  other (loops left on different trips, `break`, early returns, shared tails) sends its lanes
  to the entry masks of the blocks they go to, and the wave visits those blocks in order.
  There is no structurizer: the IR's blocks stay as they are.
  Precise math functions, `f64` math and `i128` division become plain IR here, with the
  expansions of `obsidian_gpu::math` and `obsidian_gpu::wide` that NVPTX uses too.
- `data`: constant tables, placed behind the kernel descriptors.
- `isel`: instruction selection on virtual SGPRs and VGPRs, using `obsidian_gpu::divergence`.
  A uniform value the scalar unit can compute goes in an SGPR, the rest in VGPRs.
  - `inputs`: kernel arguments, loaded with scalar loads in the block that uses them.
  - `control`: the plan of `flow` as instructions, block parameters, traps.
  - `memory`: each address space's instructions, atomics, fences and barriers.
  - `arith`, `ints`: scalar and vector integer code at every width from `i1` to `i128`.
  - `float`, `simd`: `f32`, `f64`, the 16-bit floats, conversions and vectors.
  - `waves`: IDs, votes, shuffles, and reductions, which run with every lane enabled.
- `mir`: the machine instructions, and the constant-bus and literal limits (GFX942: one
  scalar value per VALU instruction, and a literal only in a 32-bit encoding).
- `gfx9`: GFX942 from the GFX11 instructions `isel` writes, before registers are allocated:
  GFX9 names (`v_add_u32`, `global_load_dword`, `ds_write_b32`...), its `s_waitcnt` layout
  (stores count in `vmcnt`), an SGPR pair for what GFX11 sends to `null` and for `v_cmpx`.
  After `emit` it inserts the `s_nop`s GFX942's hazards need, as LLVM's
  `GCNHazardRecognizer` does: a VALU's SGPR or VCC write before a VALU read, EXEC or an SGPR
  before memory, lane selects, `v_div_fmas`, transcendentals, `op_sel` destinations, the
  data of wide stores, M0 before `s_sendmsg`, and the soft clauses of memory instructions.
- `regalloc`: linear scan over the laid-out code. What lanes that left a loop still need is
  kept for as long as others go around. SGPR tuples are aligned (and GFX942's VGPR tuples), and
  GFX11's `v_mad_u64_u32` gets a destination apart from its sources. Out of SGPRs, the value
  needed furthest ahead moves to lanes of a VGPR kept for that, and allocation starts again: the
  entry masks of masked control flow can fill GFX942's 102.
- `emit`: VALU encoding choice, the waits for memory and for hazards, branch offsets, bytes
  and assembly text. Until here an instruction that GFX12 only renamed goes by its GFX11 name;
  what works differently there (waits, cache invalidates, barriers, work-group IDs) `isel` and
  this pass write for each.
- GFX942's memory model is LLVM's for `gfx940`: an agent-scope atomic load or store has `sc1`
  and a returning read-modify-write `sc0`; a release is `buffer_wbl2 sc1` and a wait, an
  acquire a wait and `buffer_inv sc1`. A group's waves share one L1 cache that keeps their
  accesses in order, so group scope waits for group memory only.
- `kernel`: the kernarg layout, the registers the hardware fills, the descriptor and the
  metadata.

What is not supported yet fails with an error that names it:
- variables in device memory, constants that hold addresses, and initialized variables in
  group memory;
- `.fast` math functions on types other than `f32`, and conversions between `i128` and
  floats;
- atomics on a thread's own stack;
- recursion, calls through pointers, and loops entered at more than one block;
- more than one `ptr(group)` parameter (HIP gives a launch one dynamic size);
- wave64 on GFX11 and GFX12, and families other than GFX11, GFX12 and GFX942 (GFX90A,
  GFX950, and GFX9 before it); GFX942's matrix instructions and AGPRs;
- spilling VGPRs: a kernel that needs more VGPRs than there are. (SGPRs spill to lanes of a VGPR.)

## On hardware

GFX11 code runs on a Radeon RX 7900 XTX (`gfx1100`) and GFX12 code on an RX 9070 XT
(`gfx1201`), both with ROCm 7.2.1. Every kernel of the tests below does there what it does in the
simulator, up to the last digits of approximate functions and the signs of NaNs. The generic code
objects (`gfx11-generic` on the RX 7900 XTX, `gfx12-generic` on the RX 9070 XT) do exactly what
the processor-specific ones do.

GFX942 code runs on an Instinct MI325X (`gfx942`, wave64, ROCm 7 under PyTorch's ROCm image),
and the `gfx9-4-generic` code objects there too. All the tests pass on the buffers the card
left. Where its bytes differ from the simulator's, it is in the signs and payloads of NaNs, in
the last digits of approximate functions, and in group memory a test reads without writing.
40,000 random kernels (20,000 each of random control flow and random arithmetic) gave exactly
the simulator's bytes.

Kernels run with IEEE mode off. With it on, which is LLVM's default, GFX11's `v_min` and `v_max`
return a signaling NaN instead of the other operand. GFX12 has no such mode.

The cards also settled what AMD's manual leaves open about division. They agree bit for bit, and
the simulator now does what they do:
- `v_rcp` rounds correctly for a divisor whose fraction is all ones;
- `v_div_scale` scales the divisor down when both its reciprocal and the quotient are subnormal
  (the manual says up, which overflows), and judges by exponents alone: a quotient is small from
  an exponent difference of -768 (`f64`) or -96 (`f32`) down;
- `v_div_fmas` rounds a subnormal quotient once.

Traps are not reported on the Radeon cards. Both machines ran under WSL2, where no trap handler is
installed: on GFX12 the wave ends and HIP reports success, with stores missing; on GFX11 it halts
and the program waits for it forever, as it does with the code LLVM writes for `llvm.trap`.
On the MI325X, which runs native Linux, a trap is reported: the runtime aborts the queue with
`HSA_STATUS_ERROR_EXCEPTION`, naming the kernel.

To run the tests' kernels on a GPU, which can be in another machine:

```sh
export OBSIDIAN_AMDGPU_CPU=gfx1201
OBSIDIAN_AMDGPU_JOBS=/tmp/jobs.bin cargo test --release -p obsidian-codegen-amdgpu --lib
python3 tests_data/run_hip.py /tmp/jobs.bin --save /tmp/results.bin   # there; needs only ROCm's libamdhip64
OBSIDIAN_AMDGPU_RESULTS=/tmp/results.bin cargo test --release -p obsidian-codegen-amdgpu --lib
```

The first line writes every kernel the simulator runs to a file (it appends: remove an old one
first). The last runs the tests again on the buffers the GPU left.

Add `OBSIDIAN_AMDGPU_GENERIC=1` to the second and fourth lines to compile the kernels for the
family's generic target instead (`gfx11-generic`, `gfx12-generic`, `gfx9-4-generic`, code
object v6), as Vertex ships them. `OBSIDIAN_AMDGPU_CPU` still names the card: it picks the family and what the
simulator does.

## Tests

`cargo test -p obsidian-codegen-amdgpu` runs every test kernel, compiled for `gfx1100` and
for `gfx1201`, in a wave simulator (`src/tests/sim.rs`) and compares the results with the same computation in Rust.
With `OBSIDIAN_AMDGPU_CPU=gfx942` it runs them for `gfx942` alone, in wave64.

- **The shared suite** (`src/tests/suite.rs`): the kernels the NVPTX and AIR backends run on
  hardware, with the same expected results, plus every wave operation, atomic and order.
- **The simulator** runs a group's waves in turns. It builds the initial registers from our
  descriptor and the kernarg segment from our metadata.
  - It treats a memory result as poison until an `s_waitcnt` retires it.
  - Stores stay in a buffer until they are waited for, and loads may come from a stale cache
    until it is invalidated, so missing synchronization gives wrong results. On GFX942 the
    buffer and the cache are the group's, as its L1 is.
  - It is an error to touch a register past the descriptor's count, or memory outside every
    buffer.
- **Random control flow** (`src/tests/fuzz.rs`): kernels with any reducible flow graph,
  compared with an interpreter that runs one thread at a time.
  `OBSIDIAN_AMDGPU_FUZZ=200000` (with `--release`) runs more than the default 500, and
  `OBSIDIAN_AMDGPU_SEED=<n>` just one.
- **Tables** (`src/tests/table.rs`): every arithmetic operation on every type and vector shape,
  with operands that vary by thread, are uniform, or are constant, compared bit for bit with
  Rust. The 16-bit floats run on all 65,536 values.
- **Random arithmetic** (`src/tests/chains.rs`): the operations of the tables, each on results
  of others. It takes the same two variables.
- **Orders** (`src/tests/orders.rs`): the waits and cache invalidates around every atomic,
  fence and barrier are `llc`'s (`tests_data/orders.s`, `orders_gfx12.s` and `orders_gfx942.s`,
  from `gen_orders.py`).
- **The static checker** (`src/tests/check.rs`) re-checks the finished code, separately from
  the passes that produced it:
  - waits on every path;
  - the constant bus;
  - register bounds and tuple alignment;
  - on GFX942, one scalar value per VALU instruction;
  - that lanes come back into EXEC only from a mask saved or collected earlier;
  - on GFX11 the wait after a transcendental instruction, and that no other hazard-prone ones
    appear; on GFX12 the wait before a rewritten SGPR is read.
- **`vector_add`** is compared with what `llc` 23 writes for the same kernel
  (`tests_data/llc_gfx1100.txt`, from `gen_llc.py`). The instructions are the same apart from
  register numbers and one scheduling choice, and the descriptor and register counts are
  byte for byte the same.

With LLVM's tools installed:

```sh
OBSIDIAN_LLVM_BIN=/opt/homebrew/opt/llvm/bin cargo test -p obsidian-codegen-amdgpu
```

This adds three things:
- The simulator and the checker read `llvm-objdump`'s disassembly of our code object instead
  of our own listing.
- Every kernel goes round trip through LLVM: `llvm-objdump` decodes our bytes to our text, and
  `llvm-mc` assembles our text to our bytes.
- `llvm-readobj` and `llvm-objdump` read the container and each descriptor.

To regenerate the `llc` references:

```sh
python3 tests_data/gen_llc.py /opt/homebrew/opt/llvm/bin
python3 tests_data/gen_orders.py /opt/homebrew/opt/llvm/bin
```
