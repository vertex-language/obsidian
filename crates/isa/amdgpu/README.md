# obsidian-isa-amdgpu

The AMD GPU instruction set, family by family: operands, opcode tables, a stateless encoder,
and a printer and parser for LLVM's assembly syntax (what `llvm-mc` assembles and
`llvm-objdump` prints). `#![no_std]`, with `alloc`.

GFX11 (RDNA3, `gfx1100`–`gfx1153`), GFX12 (RDNA4, `gfx1200`, `gfx1201`) and GFX942 (CDNA3,
MI300 and MI325X) are in so far. An `Op` belongs to one of them; `to_gfx12`, `to_gfx11` and
`to_gfx942` find its counterpart, which may have a new name (GFX942 has the GFX9 ones:
`v_add_u32`, `s_andn2_b32`, `global_load_dword`, `ds_write_b32`...).

- `Inst` is one machine instruction: an `Op`, its operands in assembly order, and modifiers.
  `encode` turns it into bytes; `Display` prints it the way LLVM does.
- `parse_inst` (`parse_inst_for` for GFX12 and GFX942) reads LLVM syntax. The tests use it to check the encoder against LLVM's own
  tests, and codegen tests can use it to write expected code as text.
- `src/gfx11_ops.rs` and `gfx12_ops.rs` (opcode tables), and `tests_data/gfx11_goldens.txt` and
  `gfx12_goldens.txt` (test encodings), are generated from LLVM's `test/MC/AMDGPU/gfx1*_asm_*.s`
  by `tests_data/gen_ops.py <llvm-project>`; `src/gfx942_ops.rs` and
  `tests_data/gfx942_goldens.txt` from `test/MC/AMDGPU/gfx9_asm_*.s` and `gfx942_asm_features.s` by
  `tests_data/gen_gfx942.py <llvm-project> <llvm-mc>`, keeping the goldens whose LLVM text
  assembles back to the same bytes.
