# obsidian-isa-amdgpu

The AMD GPU instruction set, family by family: operands, opcode tables, a stateless encoder,
and a printer and parser for LLVM's assembly syntax (what `llvm-mc` assembles and
`llvm-objdump` prints). `#![no_std]`, with `alloc`.

GFX11 (RDNA3, `gfx1100`–`gfx1153`) and GFX12 (RDNA4, `gfx1200`, `gfx1201`) are in so far. An `Op`
belongs to one of them; `to_gfx12` and `to_gfx11` find its counterpart, which may have a new name.

- `Inst` is one machine instruction: an `Op`, its operands in assembly order, and modifiers.
  `encode` turns it into bytes; `Display` prints it the way LLVM does.
- `parse_inst` (`parse_inst_for` for GFX12) reads LLVM syntax. The tests use it to check the encoder against LLVM's own
  tests, and codegen tests can use it to write expected code as text.
- `src/gfx11_ops.rs` and `gfx12_ops.rs` (opcode tables), and `tests_data/gfx11_goldens.txt` and
  `gfx12_goldens.txt` (test encodings), are generated from LLVM's `test/MC/AMDGPU/gfx1*_asm_*.s`
  by `tests_data/gen_ops.py <llvm-project>`.
