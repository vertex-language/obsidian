//! Relocatable ELF64 object file (`ET_REL`) writer.

use super::*;

/// Serializes an [`Artifact`] into a complete ELF64 relocatable object file (`.o`, `ET_REL`).
///
/// ### Emitted Section Table Layout
/// - `[0]` `NULL`
/// - `[1]` `.text` (`SHT_PROGBITS`, `SHF_ALLOC | SHF_EXECINSTR`)
/// - `[2]` `.rodata` (`SHT_PROGBITS`, `SHF_ALLOC`)
/// - `[3]` `.data` (`SHT_PROGBITS`, `SHF_ALLOC | SHF_WRITE`)
/// - `[4]` `.bss` (`SHT_NOBITS`, `SHF_ALLOC | SHF_WRITE`)
/// - `[5]` `.rela.text` (`SHT_RELA`, `sh_link = 6 (.symtab)`, `sh_info = 1 (.text)`)
/// - `[6]` `.symtab` (`SHT_SYMTAB`, `sh_link = 7 (.strtab)`, `sh_info = first_global_sym_idx`)
/// - `[7]` `.strtab` (`SHT_STRTAB`)
/// - `[8]` `.shstrtab` (`SHT_STRTAB`)
pub fn emit_relocatable_elf(art: &Artifact) -> Vec<u8> {
    let is_be = art.target.is_big_endian();
    let machine = elf_machine(art.target.arch);

    // 1. Build `.shstrtab` with fixed offsets:
    let mut shstrtab = Vec::with_capacity(128);
    shstrtab.push(0); // [0] = ""
    let sh_name_text = push_cstr(&mut shstrtab, ".text");
    let sh_name_rodata = push_cstr(&mut shstrtab, ".rodata");
    let sh_name_data = push_cstr(&mut shstrtab, ".data");
    let sh_name_bss = push_cstr(&mut shstrtab, ".bss");
    let sh_name_rela_text = push_cstr(&mut shstrtab, ".rela.text");
    let sh_name_symtab = push_cstr(&mut shstrtab, ".symtab");
    let sh_name_strtab = push_cstr(&mut shstrtab, ".strtab");
    let sh_name_shstrtab = push_cstr(&mut shstrtab, ".shstrtab");
    let sh_name_rela_rodata = push_cstr(&mut shstrtab, ".rela.rodata");
    let sh_name_rela_data = push_cstr(&mut shstrtab, ".rela.data");
    let sh_name_tdata = push_cstr(&mut shstrtab, ".tdata");
    let sh_name_tbss = push_cstr(&mut shstrtab, ".tbss");
    let sh_name_rela_tdata = push_cstr(&mut shstrtab, ".rela.tdata");
    let sh_name_eh_frame = push_cstr(&mut shstrtab, ".eh_frame");
    let sh_name_rela_eh_frame = push_cstr(&mut shstrtab, ".rela.eh_frame");
    let sh_name_debug_line = push_cstr(&mut shstrtab, ".debug_line");
    let sh_name_debug_info = push_cstr(&mut shstrtab, ".debug_info");
    let sh_name_debug_abbrev = push_cstr(&mut shstrtab, ".debug_abbrev");
    let sh_name_note_gnu_stack = push_cstr(&mut shstrtab, ".note.GNU-stack");
    let mut sh_name_custom: Vec<u32> = Vec::with_capacity(art.custom_sections.len());
    let mut sh_name_rela_custom: Vec<u32> = Vec::with_capacity(art.custom_sections.len());
    for csec in &art.custom_sections {
        sh_name_custom.push(push_cstr(&mut shstrtab, &csec.name));
        let mut rname = alloc::string::String::from(".rela");
        rname.push_str(&csec.name);
        sh_name_rela_custom.push(push_cstr(&mut shstrtab, &rname));
    }

    // Precompute dynamic section indices for optional sections emitted after [8] (.shstrtab):
    let has_rela_rodata = art.relocs.iter().any(|r| r.section == SectionId::Rodata);
    let has_rela_data = art.relocs.iter().any(|r| r.section == SectionId::Data);
    let has_tdata = !art.tdata.is_empty()
        || art.symbols.iter().any(|s| s.section == Some(SectionId::Tdata));
    let has_tbss = art.tbss_size > 0
        || art.symbols.iter().any(|s| s.section == Some(SectionId::Tbss));
    let has_rela_tdata = art.relocs.iter().any(|r| r.section == SectionId::Tdata);
    let has_eh_frame = !art.eh_frame.is_empty();
    let has_debug_line = !art.debug_line.is_empty();
    let has_debug_info = !art.debug_info.is_empty();
    let has_debug_abbrev = !art.debug_abbrev.is_empty();

    let mut next_shndx: u16 = 9;
    if has_rela_rodata {
        next_shndx += 1;
    }
    if has_rela_data {
        next_shndx += 1;
    }
    let shndx_tdata = if has_tdata {
        let idx = next_shndx;
        next_shndx += 1;
        idx
    } else {
        SHN_UNDEF
    };
    let shndx_tbss = if has_tbss {
        let idx = next_shndx;
        next_shndx += 1;
        idx
    } else {
        SHN_UNDEF
    };
    if has_rela_tdata && has_tdata {
        next_shndx += 1;
    }
    // Each FDE's `pc_begin` is relocated against `.text` (`obsidian_dwarf::emit_eh_frame`
    // writes the function's offset there; it becomes the addend).
    let (eh_frame, rela_eh_frame) = relocate_eh_frame(art, is_be);
    let shndx_eh_frame = next_shndx;
    if has_eh_frame {
        next_shndx += 1;
        if !rela_eh_frame.buf.is_empty() {
            next_shndx += 1;
        }
    }
    if has_debug_line {
        next_shndx += 1;
    }
    if has_debug_info {
        next_shndx += 1;
    }
    if has_debug_abbrev {
        next_shndx += 1;
    }
    let mut shndx_custom: Vec<u16> = Vec::with_capacity(art.custom_sections.len());
    for ci in 0..art.custom_sections.len() {
        shndx_custom.push(next_shndx);
        next_shndx += 1;
        if art.custom_relocs.iter().any(|&(cidx, _)| cidx as usize == ci) {
            next_shndx += 1;
        }
    }
    let map_sec = |sym: &obsidian_obj::SymbolRecord| -> u16 {
        if let Some(ci) = sym.custom_section {
            return shndx_custom[ci as usize];
        }
        match sym.section {
            Some(SectionId::Text)   => 1,
            Some(SectionId::Rodata) => 2,
            Some(SectionId::Data)   => 3,
            Some(SectionId::Bss)    => 4,
            Some(SectionId::Tdata)  => shndx_tdata,
            Some(SectionId::Tbss)   => shndx_tbss,
            None                    => SHN_UNDEF,
        }
    };

    // 2. Partition `art.symbols` so all `STB_LOCAL` symbols precede all `STB_GLOBAL` symbols
    //    (a strict requirement of the System V ELF specification for `.symtab`!):
    let mut strtab = Vec::with_capacity(128);
    strtab.push(0); // [0] = ""

    let mut sym_remap = vec![0u32; art.symbols.len()];
    let mut ordered_syms: Vec<(usize, u32, u8, u16)> = Vec::with_capacity(art.symbols.len());

    // Pass 1: Local symbols (`Linkage::Local`)
    for (orig_idx, sym) in art.symbols.iter().enumerate() {
        if sym.linkage == Linkage::Local {
            let elf_sym_idx = (ordered_syms.len() + 2) as u32; // after [0] NULL and [1] `.text`
            sym_remap[orig_idx] = elf_sym_idx;
            let name_off = push_cstr(&mut strtab, &sym.name);
            let st_info = (STB_LOCAL << 4) | map_sym_type(sym.kind);
            let shndx = map_sec(sym);
            ordered_syms.push((orig_idx, name_off, st_info, shndx));
        }
    }
    let first_global_sym_idx = (ordered_syms.len() + 2) as u32;

    // An undefined thread-local (another object's, such as another codegen
    // unit's) is imported like any symbol, but ELF linkers require it typed
    // `STT_TLS`: it's the one a TLS relocation refers to.
    let mut tls_import = vec![false; art.symbols.len()];
    for rel in art.relocs.iter().chain(art.custom_relocs.iter().map(|(_, r)| r)) {
        if is_tls_reloc(rel.kind) && art.symbols[rel.sym.index()].kind == SymbolKind::Extern {
            tls_import[rel.sym.index()] = true;
        }
    }

    // Pass 2: Global / Weak / Extern symbols (`Linkage::Export` | `Linkage::Weak` | `Linkage::Extern`)
    for (orig_idx, sym) in art.symbols.iter().enumerate() {
        if sym.linkage != Linkage::Local {
            let elf_sym_idx = (ordered_syms.len() + 2) as u32;
            sym_remap[orig_idx] = elf_sym_idx;
            let name_off = push_cstr(&mut strtab, &sym.name);
            let bind = if sym.linkage == Linkage::Weak { 2u8 } else { STB_GLOBAL }; // STB_WEAK = 2
            let kind = if tls_import[orig_idx] { SymbolKind::Tls } else { sym.kind };
            let st_info = (bind << 4) | map_sym_type(kind);
            let shndx = map_sec(sym);
            ordered_syms.push((orig_idx, name_off, st_info, shndx));
        }
    }

    // 3. Serialize `.symtab` (`24 bytes` per Elf64_Sym):
    let mut symtab_buf = EndianBuf::new((ordered_syms.len() + 2) * 24, is_be);
    // Symbol [0]: STN_UNDEF (24 zero bytes)
    for _ in 0..24 {
        symtab_buf.push_u8(0);
    }
    // Symbol [1]: the `.text` section symbol (`STB_LOCAL`, `STT_SECTION`), what `.rela.eh_frame`
    // refers to:
    symtab_buf.push_u32(0);
    symtab_buf.push_u8((STB_LOCAL << 4) | STT_SECTION);
    symtab_buf.push_u8(STV_DEFAULT);
    symtab_buf.push_u16(1);
    symtab_buf.push_u64(0);
    symtab_buf.push_u64(0);
    for &(orig_idx, name_off, st_info, shndx) in &ordered_syms {
        let sym = &art.symbols[orig_idx];
        let st_other = match sym.visibility {
            obsidian_ir::Visibility::Default   => STV_DEFAULT,
            obsidian_ir::Visibility::Hidden    => STV_HIDDEN,
            obsidian_ir::Visibility::Protected => STV_PROTECTED,
        };
        symtab_buf.push_u32(name_off);
        symtab_buf.push_u8(st_info);
        symtab_buf.push_u8(st_other);
        symtab_buf.push_u16(shndx);
        symtab_buf.push_u64(sym.offset as u64);
        symtab_buf.push_u64(sym.size as u64);
    }

    // 4. Serialize `.rela.text`, `.rela.rodata`, `.rela.data`, and `.rela.tdata` (`24 bytes` per Elf64_Rela):
    let mut rela_buf = EndianBuf::new(art.relocs.len() * 24, is_be);
    let mut rela_rodata_buf = EndianBuf::new(0, is_be);
    let mut rela_data_buf = EndianBuf::new(0, is_be);
    let mut rela_tdata_buf = EndianBuf::new(0, is_be);
    for rel in &art.relocs {
        let target_buf = match rel.section {
            SectionId::Text   => &mut rela_buf,
            SectionId::Rodata => &mut rela_rodata_buf,
            SectionId::Data   => &mut rela_data_buf,
            SectionId::Tdata  => &mut rela_tdata_buf,
            _                 => continue,
        };
        let elf_sym_idx = sym_remap[rel.sym.index()] as u64;
        let r_type = if is_x86_64_branch(art, rel) {
            R_X86_64_PLT32
        } else {
            elf_reloc_type(art.target.arch, rel.kind) as u64
        };
        let r_info = (elf_sym_idx << 32) | r_type;
        target_buf.push_u64(rel.offset as u64);
        target_buf.push_u64(r_info);
        target_buf.push_u64(rel.addend as u64);
    }

    // 5. Assemble the complete ELF64 file:
    let mut out = EndianBuf::new(512 + art.text.len() + art.rodata.len() + art.tdata.len(), is_be);

    // Reserve 64-byte Elf64_Ehdr placeholder (we'll fill `e_shoff` once sections are written):
    out.buf.resize(64, 0);

    out.align_to(16);
    let off_text = out.buf.len() as u64;
    out.push_bytes(&art.text);

    out.align_to(8);
    let off_rodata = out.buf.len() as u64;
    out.push_bytes(&art.rodata);

    out.align_to(8);
    let off_data = out.buf.len() as u64;
    out.push_bytes(&art.data);

    let off_bss = out.buf.len() as u64;

    out.align_to(8);
    let off_tdata = out.buf.len() as u64;
    out.push_bytes(&art.tdata);

    let off_tbss = out.buf.len() as u64;

    out.align_to(8);
    let off_rela = out.buf.len() as u64;
    out.push_bytes(&rela_buf.buf);

    out.align_to(8);
    let off_rela_rodata = out.buf.len() as u64;
    out.push_bytes(&rela_rodata_buf.buf);

    out.align_to(8);
    let off_rela_data = out.buf.len() as u64;
    out.push_bytes(&rela_data_buf.buf);

    out.align_to(8);
    let off_rela_tdata = out.buf.len() as u64;
    out.push_bytes(&rela_tdata_buf.buf);

    out.align_to(8);
    let off_symtab = out.buf.len() as u64;
    out.push_bytes(&symtab_buf.buf);

    let off_strtab = out.buf.len() as u64;
    out.push_bytes(&strtab);

    let off_shstrtab = out.buf.len() as u64;
    out.push_bytes(&shstrtab);

    out.align_to(8);
    let off_eh_frame = out.buf.len() as u64;
    if has_eh_frame {
        out.push_bytes(&eh_frame);
    }
    out.align_to(8);
    let off_rela_eh_frame = out.buf.len() as u64;
    if has_eh_frame {
        out.push_bytes(&rela_eh_frame.buf);
    }

    let off_debug_line = out.buf.len() as u64;
    if has_debug_line {
        out.push_bytes(&art.debug_line);
    }

    let off_debug_info = out.buf.len() as u64;
    if has_debug_info {
        out.push_bytes(&art.debug_info);
    }

    let off_debug_abbrev = out.buf.len() as u64;
    if has_debug_abbrev {
        out.push_bytes(&art.debug_abbrev);
    }

    let mut custom_offs: Vec<u64> = Vec::with_capacity(art.custom_sections.len());
    let mut custom_rela_offs: Vec<(u64, u64)> = Vec::with_capacity(art.custom_sections.len());
    for (ci, csec) in art.custom_sections.iter().enumerate() {
        out.align_to((csec.align as usize).max(1));
        custom_offs.push(out.buf.len() as u64);
        out.push_bytes(&csec.bytes);

        let mut crela = EndianBuf::new(0, is_be);
        for &(cidx, ref rel) in &art.custom_relocs {
            if cidx as usize == ci {
                let elf_sym_idx = sym_remap[rel.sym.index()] as u64;
                let r_type = elf_reloc_type(art.target.arch, rel.kind) as u64;
                let r_info = (elf_sym_idx << 32) | r_type;
                crela.push_u64(rel.offset as u64);
                crela.push_u64(r_info);
                crela.push_u64(rel.addend as u64);
            }
        }
        if !crela.buf.is_empty() {
            out.align_to(8);
            let off = out.buf.len() as u64;
            let len = crela.buf.len() as u64;
            out.push_bytes(&crela.buf);
            custom_rela_offs.push((off, len));
        } else {
            custom_rela_offs.push((0, 0));
        }
    }

    out.align_to(8);
    let shoff = out.buf.len() as u64;

    // 6. Write the Section Headers (`64 bytes` per Elf64_Shdr):
    let mut shnum = 9u16;
    // [0] SHT_NULL
    write_shdr64(&mut out, 0, SHT_NULL, 0, 0, 0, 0, 0, 0, 0, 0);
    // [1] .text
    write_shdr64(&mut out, sh_name_text, SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 0, off_text, art.text.len() as u64, 0, 0, 16, 0);
    // [2] .rodata
    write_shdr64(&mut out, sh_name_rodata, SHT_PROGBITS, SHF_ALLOC, 0, off_rodata, art.rodata.len() as u64, 0, 0, 8, 0);
    // [3] .data
    write_shdr64(&mut out, sh_name_data, SHT_PROGBITS, SHF_ALLOC | SHF_WRITE, 0, off_data, art.data.len() as u64, 0, 0, 8, 0);
    // [4] .bss
    write_shdr64(&mut out, sh_name_bss, SHT_NOBITS, SHF_ALLOC | SHF_WRITE, 0, off_bss, art.bss_size, 0, 0, 8, 0);
    // [5] .rela.text (sh_link = 6 [.symtab], sh_info = 1 [.text], entsize = 24)
    write_shdr64(&mut out, sh_name_rela_text, SHT_RELA, SHF_INFO_LINK, 0, off_rela, rela_buf.buf.len() as u64, 6, 1, 8, 24);
    // [6] .symtab (sh_link = 7 [.strtab], sh_info = first_global_sym_idx, entsize = 24)
    write_shdr64(&mut out, sh_name_symtab, SHT_SYMTAB, 0, 0, off_symtab, symtab_buf.buf.len() as u64, 7, first_global_sym_idx, 8, 24);
    // [7] .strtab
    write_shdr64(&mut out, sh_name_strtab, SHT_STRTAB, 0, 0, off_strtab, strtab.len() as u64, 0, 0, 1, 0);
    // [8] .shstrtab
    write_shdr64(&mut out, sh_name_shstrtab, SHT_STRTAB, 0, 0, off_shstrtab, shstrtab.len() as u64, 0, 0, 1, 0);
    if !rela_rodata_buf.buf.is_empty() {
        write_shdr64(&mut out, sh_name_rela_rodata, SHT_RELA, SHF_INFO_LINK, 0, off_rela_rodata, rela_rodata_buf.buf.len() as u64, 6, 2, 8, 24);
        shnum += 1;
    }
    if !rela_data_buf.buf.is_empty() {
        write_shdr64(&mut out, sh_name_rela_data, SHT_RELA, SHF_INFO_LINK, 0, off_rela_data, rela_data_buf.buf.len() as u64, 6, 3, 8, 24);
        shnum += 1;
    }
    if has_tdata {
        write_shdr64(&mut out, sh_name_tdata, SHT_PROGBITS, SHF_ALLOC | SHF_WRITE | SHF_TLS, 0, off_tdata, art.tdata.len() as u64, 0, 0, 8, 0);
        shnum += 1;
    }
    if has_tbss {
        write_shdr64(&mut out, sh_name_tbss, SHT_NOBITS, SHF_ALLOC | SHF_WRITE | SHF_TLS, 0, off_tbss, art.tbss_size, 0, 0, 8, 0);
        shnum += 1;
    }
    if !rela_tdata_buf.buf.is_empty() && has_tdata {
        write_shdr64(&mut out, sh_name_rela_tdata, SHT_RELA, SHF_INFO_LINK, 0, off_rela_tdata, rela_tdata_buf.buf.len() as u64, 6, shndx_tdata as u32, 8, 24);
        shnum += 1;
    }
    if has_eh_frame {
        write_shdr64(&mut out, sh_name_eh_frame, SHT_PROGBITS, SHF_ALLOC, 0, off_eh_frame, eh_frame.len() as u64, 0, 0, 8, 0);
        shnum += 1;
        if !rela_eh_frame.buf.is_empty() {
            write_shdr64(&mut out, sh_name_rela_eh_frame, SHT_RELA, SHF_INFO_LINK, 0, off_rela_eh_frame, rela_eh_frame.buf.len() as u64, 6, shndx_eh_frame as u32, 8, 24);
            shnum += 1;
        }
    }
    if has_debug_line {
        write_shdr64(&mut out, sh_name_debug_line, SHT_PROGBITS, 0, 0, off_debug_line, art.debug_line.len() as u64, 0, 0, 1, 0);
        shnum += 1;
    }
    if has_debug_info {
        write_shdr64(&mut out, sh_name_debug_info, SHT_PROGBITS, 0, 0, off_debug_info, art.debug_info.len() as u64, 0, 0, 1, 0);
        shnum += 1;
    }
    if has_debug_abbrev {
        write_shdr64(&mut out, sh_name_debug_abbrev, SHT_PROGBITS, 0, 0, off_debug_abbrev, art.debug_abbrev.len() as u64, 0, 0, 1, 0);
        shnum += 1;
    }
    for (ci, csec) in art.custom_sections.iter().enumerate() {
        let mut flags = SHF_ALLOC;
        if csec.is_exec {
            flags |= SHF_EXECINSTR;
        }
        if csec.is_writable {
            flags |= SHF_WRITE;
        }
        write_shdr64(
            &mut out,
            sh_name_custom[ci],
            SHT_PROGBITS,
            flags,
            0,
            custom_offs[ci],
            csec.bytes.len() as u64,
            0,
            0,
            (csec.align as u64).max(1),
            0,
        );
        shnum += 1;
        let (roff, rlen) = custom_rela_offs[ci];
        if rlen > 0 {
            write_shdr64(
                &mut out,
                sh_name_rela_custom[ci],
                SHT_RELA,
                SHF_INFO_LINK,
                0,
                roff,
                rlen,
                6,
                shndx_custom[ci] as u32,
                8,
                24,
            );
            shnum += 1;
        }
    }

    // An empty `.note.GNU-stack` says the code doesn't need an executable
    // stack: without it, GNU ld makes the program's stack executable (and
    // warns that this will become an error).
    write_shdr64(&mut out, sh_name_note_gnu_stack, SHT_PROGBITS, 0, 0, off_shstrtab, 0, 0, 0, 1, 0);
    shnum += 1;

    // 7. Populate the 64-byte Elf64_Ehdr at the start of `out.buf`:
    let mut ehdr = EndianBuf::new(64, is_be);
    ehdr.push_bytes(&ELF_MAGIC);
    ehdr.push_u8(ELFCLASS64);
    ehdr.push_u8(if is_be { ELFDATA2MSB } else { ELFDATA2LSB });
    ehdr.push_u8(EV_CURRENT);
    ehdr.push_u8(ELFOSABI_NONE);
    ehdr.push_u64(0); // e_ident[8..16] padding
    ehdr.push_u16(ET_REL);
    ehdr.push_u16(machine);
    ehdr.push_u32(EV_CURRENT as u32);
    ehdr.push_u64(0);     // e_entry
    ehdr.push_u64(0);     // e_phoff
    ehdr.push_u64(shoff); // e_shoff
    ehdr.push_u32(0);     // e_flags
    ehdr.push_u16(64);    // e_ehsize
    ehdr.push_u16(0);     // e_phentsize
    ehdr.push_u16(0);     // e_phnum
    ehdr.push_u16(64);    // e_shentsize
    ehdr.push_u16(shnum); // e_shnum
    ehdr.push_u16(8);     // e_shstrndx = [8] (.shstrtab)

    out.buf[0..64].copy_from_slice(&ehdr.buf);
    out.buf
}

/// Whether `kind` addresses a thread-local through the TLS block.
const fn is_tls_reloc(kind: obsidian_obj::RelocKind) -> bool {
    use obsidian_obj::RelocKind;
    matches!(
        kind,
        RelocKind::X86GotTpoff32 | RelocKind::AArch64TlsIeGotTprelPage21 | RelocKind::AArch64TlsIeGotTprelLo12
    )
}

/// `R_X86_64_PLT32`: a branch's PC-relative operand.
const R_X86_64_PLT32: u64 = 4;

/// Whether `rel` is the operand of an x86-64 `call`, `jmp` or `jcc` with a
/// 32-bit displacement. GNU as writes those as `R_X86_64_PLT32`, not
/// `R_X86_64_PC32`: the linker then sends calls to a shared library's
/// functions through the PLT, which a PIE (the default on most Linux
/// distributions) needs, and resolves calls to anything else directly.
fn is_x86_64_branch(art: &Artifact, rel: &obsidian_obj::Reloc) -> bool {
    if art.target.arch != obsidian_ir::Arch::X86_64
        || rel.kind != obsidian_obj::RelocKind::PcRel32
        || rel.section != SectionId::Text
    {
        return false;
    }
    let at = rel.offset as usize;
    let byte = |back: usize| at.checked_sub(back).and_then(|i| art.text.get(i)).copied();
    match (byte(2), byte(1)) {
        (_, Some(0xE8 | 0xE9)) => true,          // call rel32, jmp rel32
        (Some(0x0F), Some(0x80..=0x8F)) => true, // jcc rel32
        _ => false,
    }
}

#[derive(Clone, Copy)]
enum MappedElfSec {
    Std(SectionId),
    Custom(u16),
}

/// Parses a 64-bit relocatable ELF object file (`.o`, `ET_REL`) back into an [`Artifact`].
pub fn read_relocatable_elf(bytes: &[u8]) -> Option<Artifact> {
    use alloc::string::String;
    use obsidian_ir::{Abi, Arch, Endian, ObjFormat, Os, Sym, Target, Visibility};
    use obsidian_obj::{CustomSection, Reloc, SymbolRecord};

    if bytes.len() < 64 || bytes[0..4] != ELF_MAGIC || bytes[4] != ELFCLASS64 {
        return None;
    }
    let is_be = match bytes[5] {
        ELFDATA2LSB => false,
        ELFDATA2MSB => true,
        _ => return None,
    };

    let rd_u16 = |off: usize| -> Option<u16> {
        let b: [u8; 2] = bytes.get(off..off + 2)?.try_into().ok()?;
        Some(if is_be { u16::from_be_bytes(b) } else { u16::from_le_bytes(b) })
    };
    let rd_u32 = |off: usize| -> Option<u32> {
        let b: [u8; 4] = bytes.get(off..off + 4)?.try_into().ok()?;
        Some(if is_be { u32::from_be_bytes(b) } else { u32::from_le_bytes(b) })
    };
    let rd_u64 = |off: usize| -> Option<u64> {
        let b: [u8; 8] = bytes.get(off..off + 8)?.try_into().ok()?;
        Some(if is_be { u64::from_be_bytes(b) } else { u64::from_le_bytes(b) })
    };

    if rd_u16(16)? != ET_REL {
        return None;
    }
    let machine = rd_u16(18)?;
    let arch = arch_from_elf_machine(machine)?;
    let mut target = Target::new(
        arch,
        Os::Linux,
        if arch == Arch::X86_64 {
            Abi::SysV64
        } else {
            Abi::Gnu
        },
        ObjFormat::Elf,
    );
    target.endian = if is_be { Endian::Big } else { Endian::Little };

    let shoff = rd_u64(40)? as usize;
    let shentsize = rd_u16(58)? as usize;
    let shnum = rd_u16(60)? as usize;
    let shstrndx = rd_u16(62)? as usize;
    if shentsize < 64 || shnum == 0 || shstrndx >= shnum {
        return None;
    }
    let sh_table_end = shoff.checked_add(shnum.checked_mul(shentsize)?)?;
    if sh_table_end > bytes.len() {
        return None;
    }

    // Read `.shstrtab`:
    let shstr_hdr = shoff + shstrndx * shentsize;
    let shstr_off = rd_u64(shstr_hdr + 24)? as usize;
    let shstr_size = rd_u64(shstr_hdr + 32)? as usize;
    let shstrtab = bytes.get(shstr_off..shstr_off.checked_add(shstr_size)?)?;

    fn read_cstr(tab: &[u8], off: usize) -> Option<&str> {
        let rest = tab.get(off..)?;
        let nul = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
        core::str::from_utf8(&rest[..nul]).ok()
    }

    let mut art = Artifact::new("elf_object", target);
    let mut sec_map: Vec<Option<MappedElfSec>> = vec![None; shnum];
    let mut symtab_shndx: Option<usize> = None;
    let mut rela_shndxs: Vec<usize> = Vec::new();
    let mut eh_frame_shndx: Option<usize> = None;

    for i in 1..shnum {
        let sh = shoff + i * shentsize;
        let sh_name_off = rd_u32(sh)? as usize;
        let sh_type = rd_u32(sh + 4)?;
        let sh_flags = rd_u64(sh + 8)?;
        let sh_offset = rd_u64(sh + 24)? as usize;
        let sh_size = rd_u64(sh + 32)? as usize;
        let sh_addralign = rd_u64(sh + 48)?;
        let sec_name = read_cstr(shstrtab, sh_name_off)?;

        match sh_type {
            SHT_SYMTAB => {
                symtab_shndx = Some(i);
            }
            SHT_RELA => {
                rela_shndxs.push(i);
            }
            SHT_NOBITS => match sec_name {
                ".bss" => {
                    art.bss_size = sh_size as u64;
                    sec_map[i] = Some(MappedElfSec::Std(SectionId::Bss));
                }
                ".tbss" => {
                    art.tbss_size = sh_size as u64;
                    sec_map[i] = Some(MappedElfSec::Std(SectionId::Tbss));
                }
                _ => {}
            },
            SHT_PROGBITS => {
                let data = bytes.get(sh_offset..sh_offset.checked_add(sh_size)?)?;
                match sec_name {
                    ".text" => {
                        art.text = data.to_vec();
                        sec_map[i] = Some(MappedElfSec::Std(SectionId::Text));
                    }
                    ".rodata" => {
                        art.rodata = data.to_vec();
                        sec_map[i] = Some(MappedElfSec::Std(SectionId::Rodata));
                    }
                    ".data" => {
                        art.data = data.to_vec();
                        sec_map[i] = Some(MappedElfSec::Std(SectionId::Data));
                    }
                    ".tdata" => {
                        art.tdata = data.to_vec();
                        sec_map[i] = Some(MappedElfSec::Std(SectionId::Tdata));
                    }
                    ".eh_frame" => {
                        art.eh_frame = data.to_vec();
                        eh_frame_shndx = Some(i);
                    }
                    ".debug_line" => {
                        art.debug_line = data.to_vec();
                    }
                    ".debug_info" => {
                        art.debug_info = data.to_vec();
                    }
                    ".debug_abbrev" => {
                        art.debug_abbrev = data.to_vec();
                    }
                    _ if !sec_name.starts_with(".note") && !sec_name.starts_with(".comment") => {
                        let cidx = art.custom_sections.len() as u16;
                        art.custom_sections.push(CustomSection {
                            name: String::from(sec_name),
                            is_exec: (sh_flags & SHF_EXECINSTR) != 0,
                            is_writable: (sh_flags & SHF_WRITE) != 0,
                            no_dead_strip: false,
                            align: (sh_addralign as u32).max(1),
                            bytes: data.to_vec(),
                        });
                        sec_map[i] = Some(MappedElfSec::Custom(cidx));
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    // Parse `.symtab`:
    let mut elf_to_art_sym: Vec<Option<Sym>> = Vec::new();
    if let Some(sym_sh_idx) = symtab_shndx {
        let sym_sh = shoff + sym_sh_idx * shentsize;
        let sym_off = rd_u64(sym_sh + 24)? as usize;
        let sym_size = rd_u64(sym_sh + 32)? as usize;
        let str_sh_idx = rd_u32(sym_sh + 40)? as usize;
        if str_sh_idx >= shnum {
            return None;
        }
        let str_sh = shoff + str_sh_idx * shentsize;
        let str_off = rd_u64(str_sh + 24)? as usize;
        let str_size = rd_u64(str_sh + 32)? as usize;
        let strtab = bytes.get(str_off..str_off.checked_add(str_size)?)?;

        let nsyms = sym_size / 24;
        elf_to_art_sym.resize(nsyms, None);
        for s_idx in 1..nsyms {
            let entry = sym_off + s_idx * 24;
            if entry + 24 > bytes.len() {
                return None;
            }
            let st_name = rd_u32(entry)? as usize;
            let st_info = bytes[entry + 4];
            let st_other = bytes[entry + 5];
            let st_shndx = rd_u16(entry + 6)?;
            let st_value = rd_u64(entry + 8)? as u32;
            let st_size = rd_u64(entry + 16)? as u32;

            let bind = st_info >> 4;
            let stype = st_info & 0xF;
            if stype == STT_SECTION {
                continue;
            }
            let name = read_cstr(strtab, st_name)?;
            if name.is_empty() {
                continue;
            }
            let visibility = match st_other & 0x3 {
                STV_HIDDEN => Visibility::Hidden,
                STV_PROTECTED => Visibility::Protected,
                _ => Visibility::Default,
            };

            if st_shndx == SHN_UNDEF {
                let sym_id = Sym(art.symbols.len() as u32);
                art.symbols.push(SymbolRecord {
                    name: String::from(name),
                    kind: SymbolKind::Extern,
                    linkage: Linkage::Extern,
                    visibility,
                    section: None,
                    offset: 0,
                    size: 0,
                    align: 1,
                    custom_section: None,
                    used: false,
                });
                elf_to_art_sym[s_idx] = Some(sym_id);
            } else {
                let mapped = sec_map.get(st_shndx as usize).copied().flatten();
                let (section, custom_section) = match mapped {
                    Some(MappedElfSec::Std(s)) => (Some(s), None),
                    Some(MappedElfSec::Custom(c)) => {
                        let cs = &art.custom_sections[c as usize];
                        let sec = if cs.is_exec {
                            SectionId::Text
                        } else if cs.is_writable {
                            SectionId::Data
                        } else {
                            SectionId::Rodata
                        };
                        (Some(sec), Some(c))
                    }
                    None => continue,
                };
                let linkage = match bind {
                    STB_LOCAL => Linkage::Local,
                    STB_WEAK => Linkage::Weak,
                    _ => Linkage::Export,
                };
                let kind = match stype {
                    STT_FUNC => SymbolKind::Function,
                    STT_TLS => SymbolKind::Tls,
                    STT_OBJECT => SymbolKind::Data,
                    _ => {
                        if section == Some(SectionId::Text) && custom_section.is_none() {
                            SymbolKind::Function
                        } else if matches!(section, Some(SectionId::Tdata | SectionId::Tbss)) {
                            SymbolKind::Tls
                        } else {
                            SymbolKind::Data
                        }
                    }
                };
                let align = if kind == SymbolKind::Function { 16 } else { 8 };
                let sym_id = Sym(art.symbols.len() as u32);
                art.symbols.push(SymbolRecord {
                    name: String::from(name),
                    kind,
                    linkage,
                    visibility,
                    section,
                    offset: st_value,
                    size: st_size,
                    align,
                    custom_section,
                    used: false,
                });
                elf_to_art_sym[s_idx] = Some(sym_id);
            }
        }
    }

    // Parse `.rela.*` sections:
    for r_sh_idx in rela_shndxs {
        let r_sh = shoff + r_sh_idx * shentsize;
        let r_off = rd_u64(r_sh + 24)? as usize;
        let r_size = rd_u64(r_sh + 32)? as usize;
        let target_shndx = rd_u32(r_sh + 44)? as usize;
        if Some(target_shndx) == eh_frame_shndx {
            // Each FDE's `pc_begin` goes back to its function's `.text` offset, the addend.
            for ri in 0..r_size / 24 {
                let entry = r_off + ri * 24;
                let at = rd_u64(entry)? as usize;
                let addend = rd_u64(entry + 16)? as i64 as i32;
                if let Some(field) = art.eh_frame.get_mut(at..at + 4) {
                    field.copy_from_slice(&addend.to_le_bytes());
                }
            }
            continue;
        }
        let Some(target_sec) = sec_map.get(target_shndx).copied().flatten() else {
            continue;
        };
        let nrelas = r_size / 24;
        for ri in 0..nrelas {
            let entry = r_off + ri * 24;
            if entry + 24 > bytes.len() {
                return None;
            }
            let rel_offset = rd_u64(entry)? as u32;
            let r_info = rd_u64(entry + 8)?;
            let r_addend = rd_u64(entry + 16)? as i64;
            let elf_sym_idx = (r_info >> 32) as usize;
            let r_type = (r_info & 0xFFFF_FFFF) as u32;
            let sym = elf_to_art_sym.get(elf_sym_idx).copied().flatten()?;
            let kind = reloc_kind_from_elf_type(arch, r_type)?;

            match target_sec {
                MappedElfSec::Std(sec_id) => {
                    art.add_reloc(Reloc {
                        section: sec_id,
                        offset: rel_offset,
                        sym,
                        kind,
                        addend: r_addend,
                    });
                }
                MappedElfSec::Custom(cidx) => {
                    art.add_custom_reloc(
                        cidx,
                        Reloc {
                            section: SectionId::Data,
                            offset: rel_offset,
                            sym,
                            kind,
                            addend: r_addend,
                        },
                    );
                }
            }
        }
    }

    Some(art)
}


/// `art.eh_frame` with each FDE's `pc_begin` zeroed, and the `.rela.eh_frame` entries that put
/// them back: a PC-relative 32-bit relocation against the `.text` section symbol (`[1]`) with
/// the function's offset as the addend. (`emit_eh_frame` writes `pc_begin` little-endian.)
fn relocate_eh_frame(art: &Artifact, is_be: bool) -> (Vec<u8>, EndianBuf) {
    let mut eh_frame = art.eh_frame.clone();
    let mut rela = EndianBuf::new(0, is_be);
    let r_type = elf_reloc_type(art.target.arch, obsidian_obj::RelocKind::PcRel32) as u64;
    if r_type == 0 {
        return (eh_frame, rela);
    }
    let mut at = 0usize;
    while at + 12 <= eh_frame.len() {
        let len = u32::from_le_bytes(eh_frame[at..at + 4].try_into().unwrap()) as usize;
        if len == 0 || len == 0xFFFF_FFFF {
            break;
        }
        let cie_pointer = u32::from_le_bytes(eh_frame[at + 4..at + 8].try_into().unwrap());
        if cie_pointer != 0 {
            let field = at + 8;
            let func = i32::from_le_bytes(eh_frame[field..field + 4].try_into().unwrap());
            eh_frame[field..field + 4].copy_from_slice(&[0; 4]);
            rela.push_u64(field as u64);
            rela.push_u64((1u64 << 32) | r_type);
            rela.push_u64(func as i64 as u64);
        }
        at += 4 + len;
    }
    (eh_frame, rela)
}
