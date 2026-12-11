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
    fn test_systemz_leaf_arithmetic_and_ret_br_r14() {
        let mut f = ir::Function::export("add_mul", &[ir::Type::I64, ir::Type::I64], &[ir::Type::I64]);
        let [a, b] = f.params();
        let s = f.i64_add(a, b);
        let p = f.i64_mul(s, b);
        f.ret(&[p]);

        let c = compile_function(ir::Target::systemz_linux(), &f);
        assert_eq!(c.prologue_size, 0, "leaf function should use 0-byte frame");
        assert!(c.code.len() >= 10);
        // Must end with `br %r14` (`07 FE`):
        assert_eq!(&c.code[c.code.len() - 2..], &[0x07, 0xFE]);
        // Must contain 3-operand `agrk` (`B9 E8`):
        assert!(c.code.windows(2).any(|w| w == [0xB9, 0xE8]));
        // Must contain `msgr` (`B9 0C`):
        assert!(c.code.windows(2).any(|w| w == [0xB9, 0x0C]));
    }

    #[test]
    fn test_systemz_loop_calls_larl_and_big_endian_elf64() {
        let mut m = ir::Module::new("s390x_mod", ir::Target::systemz_linux());
        let msg = m.add_const("MSG", b"hello z!\0", 8);
        let ext = m.add_extern_fn("puts", ir::CallConv::C, &[ir::Type::Ptr], &[ir::Type::I32], false);

        // Sum 0..n in a loop, call `puts(@MSG)`, return sum:
        let mut f = ir::Function::export("sum_and_print", &[ir::Type::I64], &[ir::Type::I64]);
        let [v_n] = f.params();
        let loop_bb = f.new_block("loop", &[ir::Type::I64, ir::Type::I64]);
        let exit_bb = f.new_block("exit", &[ir::Type::I64]);

        let zero = f.i64_const(0);
        f.br(loop_bb, &[zero, zero]);

        let [v_i, v_sum] = f.switch_to(loop_bb);
        let next_sum = f.i64_add(v_sum, v_i);
        let next_i = f.i64_add_imm(v_i, 1);
        let cont = f.i64_cmp(ir::IntCC::Ult, next_i, v_n);
        f.br_if(cont, loop_bb, &[next_i, next_sum], exit_bb, &[next_sum]);

        let [final_sum] = f.switch_to(exit_bb);
        let p_msg = f.ptr_sym(msg, 0);
        let _ = f.call(ext, &[p_msg], ir::Type::I32);
        f.ret(&[final_sum]);
        m.add_function(f);

        let art = compile_module(&m);
        // Should emit two `S390PcRel32Dbl` relocations (`larl` for MSG, `brasl` for puts):
        let pcrel_dbl = art
            .relocs
            .iter()
            .filter(|r| r.kind == RelocKind::S390PcRel32Dbl)
            .count();
        assert_eq!(pcrel_dbl, 2);

        // Serialize to Big-Endian ELF64 (`EM_S390 = 22`, `ELFDATA2MSB = 2`):
        let elf = emit_relocatable_elf(&art);
        assert_eq!(&elf[0..4], &ELF_MAGIC);
        assert_eq!(elf[4], ELFCLASS64);
        assert_eq!(elf[5], ELFDATA2MSB);
        assert_eq!(u16::from_be_bytes([elf[16], elf[17]]), ET_REL);
        assert_eq!(u16::from_be_bytes([elf[18], elf[19]]), 22); // EM_S390
    }

    #[test]
    fn test_systemz_div_rem_stack_slot_and_clz() {
        let mut f = ir::Function::export("div_and_slot", &[ir::Type::I64, ir::Type::I64], &[ir::Type::I64]);
        let [a, b] = f.params();
        let slot = f.stack_slot(8, 8);
        let q = f.div_s(ir::Type::I64, a, b);
        let r = f.rem_u(ir::Type::I64, a, b);
        let c = f.i64_clz(a);
        f.i64_store(slot, q, 0);
        let q2 = f.i64_load(slot, 0);
        let t1 = f.i64_add(q2, r);
        let t2 = f.i64_add(t1, c);
        f.ret(&[t2]);

        let c = compile_function(ir::Target::systemz_linux(), &f);
        // Must emit `stmg` (`EB .. 24`), `dsgr` (`B9 0D`), `dlgr` (`B9 87`), `flogr` (`B9 83`):
        assert!(c.code.windows(2).any(|w| w == [0xB9, 0x0D]));
        assert!(c.code.windows(2).any(|w| w == [0xB9, 0x87]));
        assert!(c.code.windows(2).any(|w| w == [0xB9, 0x83]));
        assert!(c.total_stack_alloc >= 168);
    }

    #[test]
    fn test_systemz_const_holding_pointer_goes_in_data_with_its_reloc() {
        let mut m = ir::Module::new("systemz_const_reloc", ir::Target::systemz_linux());
        let s = m.add_const("STR", b"abc", 1);
        m.add_const_with_relocs(
            "TABLE",
            &[0u8; 8],
            8,
            &[ir::DataReloc { offset: 0, sym: s, addend: 1 }],
        );
        let art = compile_module(&m);
        assert_eq!(art.relocs.len(), 1, "the const's pointer must be relocated");
        assert_eq!(art.relocs[0].section, obsidian_obj::SectionId::Data);
        assert_eq!(art.relocs[0].kind, RelocKind::Abs64);
        assert_eq!(art.relocs[0].addend, 1);
    }
}
