#![no_std]
#![doc = include_str!("../README.md")]

extern crate alloc;

pub mod lower;

pub use crate::lower::{compile_function, compile_module, CompiledFunction};

#[cfg(test)]
mod tests {
    use crate::{compile_function, compile_module};
    use obsidian_elf::{defs::*, emit_relocatable_elf};
    use obsidian_ir as ir;
    use obsidian_obj::RelocKind;

    #[test]
    fn test_m68k_split_addr_data_leaf_load_and_rts() {
        let mut f = ir::Function::export(
            "ptr_offset_load",
            &[ir::Type::Ptr, ir::Type::I32],
            &[ir::Type::I32],
        );
        let [v_ptr, v_off] = f.params();
        let p2 = f.ptr_add(v_ptr, v_off);
        let val = f.i32_load(p2, 4);
        f.ret(&[val]);

        let c = compile_function(ir::Target::m68k_bare(), &f);
        assert_eq!(c.prologue_size, 0, "leaf M68k function needs 0-byte prologue");
        // Every M68k instruction is 2-byte aligned:
        assert_eq!(c.code.len() % 2, 0);
        // Must end with `rts` (`4E 75`):
        assert_eq!(&c.code[c.code.len() - 2..], &[0x4E, 0x75]);
    }

    #[test]
    fn test_m68k_loop_calls_relocs_and_big_endian_elf() {
        let mut m = ir::Module::new("m68k_mod", ir::Target::m68k_bare());
        let msg = m.add_const("BANNER", b"Amiga!\0", 2);
        let ext = m.add_extern_fn("puts", ir::CallConv::Fast, &[ir::Type::Ptr], &[ir::Type::I32], false);

        let mut f = ir::Function::export("sum_and_print", &[ir::Type::I32], &[ir::Type::I32]);
        let [v_n] = f.params();
        let loop_bb = f.new_block("loop", &[ir::Type::I32, ir::Type::I32]);
        let exit_bb = f.new_block("exit", &[ir::Type::I32]);

        let zero = f.i32_const(0);
        f.br(loop_bb, &[zero, zero]);

        let [v_i, v_sum] = f.switch_to(loop_bb);
        let next_sum = f.i32_add(v_sum, v_i);
        let next_i = f.add_imm(ir::Type::I32, v_i, 1);
        let cont = f.icmp(ir::Type::I32, ir::IntCC::Ult, next_i, v_n);
        f.br_if(cont, loop_bb, &[next_i, next_sum], exit_bb, &[next_sum]);

        let [final_sum] = f.switch_to(exit_bb);
        let p_msg = f.ptr_sym(msg, 0);
        let _ = f.call(ext, &[p_msg], ir::Type::I32);
        f.ret(&[final_sum]);
        m.add_function(f);

        let art = compile_module(&m);
        // `PtrSym` emits `Abs32` (`R_68K_32`) and `Call` emits `PcRel32` (`R_68K_PC32`):
        assert!(art.relocs.iter().any(|r| r.kind == RelocKind::Abs32));
        assert!(art.relocs.iter().any(|r| r.kind == RelocKind::PcRel32));

        // Must contain `link.w a6` (`4E 56`), `unlk a6` (`4E 5E`), `bsr.l` (`61 FF`), and `rts` (`4E 75`):
        assert!(art.text.windows(2).any(|w| w == [0x4E, 0x56]));
        assert!(art.text.windows(2).any(|w| w == [0x4E, 0x5E]));
        assert!(art.text.windows(2).any(|w| w == [0x61, 0xFF]));
        assert!(art.text.windows(2).any(|w| w == [0x4E, 0x75]));

        // Emit Big-Endian ELF with `EM_68K = 4`:
        let elf = emit_relocatable_elf(&art);
        assert_eq!(&elf[0..4], &ELF_MAGIC);
        assert_eq!(elf[5], ELFDATA2MSB);
        assert_eq!(u16::from_be_bytes([elf[18], elf[19]]), 4); // EM_68K
    }

    #[test]
    fn test_m68k_stack_slot_div_mul_and_movem() {
        let mut f = ir::Function::export("math_slot", &[ir::Type::I32, ir::Type::I32], &[ir::Type::I32]);
        let [a, b] = f.params();
        let slot = f.stack_slot(4, 4);
        let m = f.mul(ir::Type::I32, a, b);
        let q = f.div_s(ir::Type::I32, m, b);
        f.i32_store(slot, q, 0);
        let v = f.i32_load(slot, 0);
        f.ret(&[v]);

        let c = compile_function(ir::Target::m68k_bare(), &f);
        assert!(c.uses_fp);
        assert!(c.total_stack_alloc >= 4);
        // Must contain `movem.l ..., -(sp)` (`48 E7`) and `movem.l (sp)+, ...` (`4C DF`):
        assert!(c.code.windows(2).any(|w| w == [0x48, 0xE7]));
        assert!(c.code.windows(2).any(|w| w == [0x4C, 0xDF]));
    }

    #[test]
    fn test_m68k_const_holding_pointer_goes_in_data_with_its_reloc() {
        let mut m = ir::Module::new("m68k_const_reloc", ir::Target::m68k_bare());
        let s = m.add_const("STR", b"abc", 1);
        m.add_const_with_relocs(
            "TABLE",
            &[0u8; 4],
            4,
            &[ir::DataReloc { offset: 0, sym: s, addend: 1 }],
        );
        let art = compile_module(&m);
        assert_eq!(art.relocs.len(), 1, "the const's pointer must be relocated");
        assert_eq!(art.relocs[0].section, obsidian_obj::SectionId::Data);
        assert_eq!(art.relocs[0].kind, RelocKind::Abs32);
        assert_eq!(art.relocs[0].addend, 1);
    }
}
