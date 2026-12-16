# Obsidian Roadmap & TODO

Prioritized roadmap of remaining features and hardware targets for the Obsidian compiler infrastructure (ordered from highest-priority correctness, ABI, and linker tasks to lower-priority optimization, debugging, and long-tail architecture targets).

Everything already implemented—131/131 `.obs` opcodes (including `inline_asm`, `global_asm`, `no_prologue`, and 128-bit atomics) on `x86_64` & `AArch64`, compact binary `.obsbc` bitcode (`encode_bitcode` / `decode_bitcode`), native `#![no_std]` assemblers & textual `.s` disassembly (`compile_module_to_asm`), Emulated TLS (`TlsModel::Emulated`), `SystemZ` & `M68k` backends, Apple GPU AIR backend (`obsidian-codegen-air`, `obsidian-llvm-bc`, `obsidian-metallib` supporting macOS 13–26 / iOS 16–26 / visionOS 1–26, compute + vertex + fragment shaders, textures/samplers, 8×8 SIMD-group matrix unit, `f16`/`bf16`, vectors, and opaque pointers), NVIDIA GPU PTX backend (`obsidian-codegen-nvptx`, `obsidian-gpu`), 12-pass `obsidian-opt` with `-Os`/`-Oz` size modes, per-function `OptAttr`, cold block outlining, and whole-program LTO (`merge_ir_modules`, `optimize_lto`), `obsidian-ar`, `obsidian-dwarf` (DWARF v4/v5 & CodeView), `obsidian-wasm-bin`, `obsidian-jit`, `obsidian-cli`, and static/dynamic/PIE/shared-library linking in `obsidian-ld`—is documented in [README.md](README.md), [docs/ir.md](docs/ir.md), and [docs/instruct_table.md](docs/instruct_table.md).

---

## 1. Source-Level Debug Metadata for Locals & Composite Types (`obsidian-ir`, `obsidian-dwarf`, `obsidian-obj`)

- [ ] **IR Debug Variable & Type Descriptors (`ir::DebugVar`, `ir::DebugType`):**
  - [ ] Allow frontends to attach user variable names, parameter names, declaration locations, and composite type layouts (structs, tagged & niche enums, fat-pointer slices, arrays, function pointers) to `StackSlot`s and SSA `Value`s instead of synthesizing `"p0"` / `"local_0"` placeholder DIEs.
- [ ] **Composite DWARF DIEs, CodeView `.debug$T` Records & Mach-O `N_OSO` Stabs:**
  - [ ] Emit `DW_TAG_structure_type`, `DW_TAG_member`, `DW_TAG_enumeration_type`, `DW_TAG_variant_part`, `DW_TAG_array_type`, and `DW_TAG_pointer_type` in `obsidian-dwarf` (plus `LF_STRUCTURE` / `LF_ENUM` in CodeView and `N_OSO`/`N_FUN` stabs in `obsidian-macho`) for full `lldb`/`gdb`/`windbg` source debugging.

---

## 2. Frontend Integrations & Additional Hardware Targets

- [ ] **Frontend Integrations:**
- [ ] **High-Priority Hardware Targets:**
  - [ ] `obsidian-isa-riscv` + codegen (`Riscv64` / `Riscv32` + `RVC` / `Zba` / `Zbb`)
  - [ ] `obsidian-isa-wasm` + codegen (`Wasm32` / `Wasm64` instruction selector targeting `obsidian-wasm-bin`)
  - [ ] `obsidian-codegen-x86` 32-bit `X86_32` (`i686`) mode + `Arm64EC` ABI support
  - [ ] `obsidian-isa-arm` + codegen (`ARM32` / `Thumb-2`)
  - [ ] `obsidian-isa-loongarch` + codegen (`LoongArch64` / `LoongArch32`)
  - [ ] `obsidian-isa-bpf` + codegen (`eBPF` LE/BE)
- [ ] **Other RISC / CISC CPUs:**
  - [ ] `obsidian-isa-powerpc` (`Ppc64Le` / `Ppc64` / `Ppc32`)
  - [ ] `obsidian-isa-mips` (`Mips64` / `Mips32`)
  - [ ] `obsidian-isa-sparc` (`SparcV9` / `SparcV8`)
  - [ ] `obsidian-isa-lanai`, `obsidian-isa-arc`, `obsidian-isa-csky`
- [ ] **GPU / Compute / Vector Targets:**
  - [x] `obsidian-codegen-air` (Apple GPU AIR 2.5–2.8 / `.metallib`: macOS, iOS, visionOS)
  - [x] `obsidian-codegen-nvptx` (NVIDIA PTX 64-bit)
  - [ ] `obsidian-isa-spirv` (Khronos SPIR-V)
  - [x] `obsidian-codegen-amdgpu` (AMD RDNA3 and RDNA4, wave32 / `.hsaco`)
  - [ ] `obsidian-codegen-amdgpu`: CDNA (`gfx942`), wave64
  - [ ] `obsidian-isa-directx` (DXIL)
  - [ ] `obsidian-isa-ve` (NEC SX-Aurora)
- [ ] **Embedded / MCU / DSP Targets:**
  - [ ] `obsidian-isa-avr` (8-bit AVR)
  - [ ] `obsidian-isa-msp430` (16-bit MSP430)
  - [ ] `obsidian-isa-xtensa` (ESP32)
  - [ ] `obsidian-isa-hexagon` (VLIW DSP)
  - [ ] `obsidian-isa-xcore`
