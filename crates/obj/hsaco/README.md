# obsidian-hsaco

`#![no_std]` writer for AMD GPU code objects (`.hsaco`), the ELF shared objects that
`hipModuleLoadData` loads:

- `descriptor`: the 64-byte kernel descriptor (`name.kd`), packed from a `KernelConfig`
  with LLVM's defaults and register granules.
- `metadata` and `msgpack`: the `NT_AMDGPU_METADATA` note, written key for key and byte for
  byte as `llc` writes it.
- `write`: the linked `ET_DYN` file, in the layout `ld.lld -shared` gives `llc`'s object.

## Tests

`cargo test -p obsidian-hsaco` compares the note, descriptor and padded text of two kernels
with what `llc` 23 wrote for them (`tests_data/llc_gfx1100.txt`, from `gen_llc.py`). With
LLVM's tools installed:

```
OBSIDIAN_LLVM_BIN=/opt/homebrew/opt/llvm/bin cargo test -p obsidian-hsaco
```

also has `llvm-readobj` and `llvm-objdump` read the code object. When `ld.lld` is found
(`OBSIDIAN_LLD`, beside `llc`, or on `PATH`: `brew install lld`), it links `llc`'s object
for code object v5 and v6 and checks that the ELF header, program headers and every loaded
byte are the same as ours.
