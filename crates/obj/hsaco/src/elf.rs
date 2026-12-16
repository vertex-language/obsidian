//! The loadable code object: an `ET_DYN` ELF64 file laid out as `ld.lld -shared` lays out
//! `llc`'s object for the same kernels.
//!
//! Sections, in file order: `.note`, `.dynsym`, `.gnu.hash`, `.hash`, `.dynstr`, `.rodata`
//! (the kernel descriptors, then constant data) in the first, read-only `PT_LOAD`; `.text` in the second;
//! `.dynamic` and `.relro_padding` in the third; then `.symtab`, `.shstrtab` and `.strtab`.
//! Each new segment starts on a fresh 4 KiB page at the same offset within the page as the
//! file offset, as `lld` places them, so the file has no padding pages.

use alloc::string::String;
use alloc::vec::Vec;

use crate::{CodeObject, Error};

const PAGE: u64 = 0x1000;
const EHDR: u64 = 64;
const PHDR: u64 = 56;
const NUM_PHDRS: u64 = 8;

const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_HASH: u32 = 5;
const SHT_DYNAMIC: u32 = 6;
const SHT_NOTE: u32 = 7;
const SHT_NOBITS: u32 = 8;
const SHT_DYNSYM: u32 = 11;
const SHT_GNU_HASH: u32 = 0x6fff_fff6;
const SHF_WRITE: u64 = 1;
const SHF_ALLOC: u64 = 2;
const SHF_EXECINSTR: u64 = 4;

const PT_LOAD: u32 = 1;
const PT_DYNAMIC: u32 = 2;
const PT_NOTE: u32 = 4;
const PT_PHDR: u32 = 6;
const PT_GNU_STACK: u32 = 0x6474_e551;
const PT_GNU_RELRO: u32 = 0x6474_e552;
const PF_X: u32 = 1;
const PF_W: u32 = 2;
const PF_R: u32 = 4;

const DT_NULL: u64 = 0;
const DT_HASH: u64 = 4;
const DT_STRTAB: u64 = 5;
const DT_SYMTAB: u64 = 6;
const DT_STRSZ: u64 = 10;
const DT_SYMENT: u64 = 11;
const DT_GNU_HASH: u64 = 0x6fff_fef5;

const STB_LOCAL: u8 = 0;
const STB_GLOBAL: u8 = 1;
const STT_NOTYPE: u8 = 0;
const STT_OBJECT: u8 = 1;
const STT_FUNC: u8 = 2;
const STV_DEFAULT: u8 = 0;
const STV_HIDDEN: u8 = 2;
const STV_PROTECTED: u8 = 3;

pub(crate) const EM_AMDGPU: u16 = 0xe0;
pub(crate) const ELFOSABI_AMDGPU_HSA: u8 = 0x40;
pub(crate) const NT_AMDGPU_METADATA: u32 = 32;

/// Section indices, fixed by the layout.
mod idx {
    pub const NOTE: u16 = 1;
    pub const DYNSYM: u16 = 2;
    pub const GNU_HASH: u16 = 3;
    pub const HASH: u16 = 4;
    pub const DYNSTR: u16 = 5;
    pub const RODATA: u16 = 6;
    pub const TEXT: u16 = 7;
    pub const DYNAMIC: u16 = 8;
    pub const RELRO_PADDING: u16 = 9;
    pub const SYMTAB: u16 = 10;
    pub const SHSTRTAB: u16 = 11;
    pub const STRTAB: u16 = 12;
    pub const COUNT: u16 = 13;
}

struct Sym {
    name: String,
    info: u8,
    other: u8,
    shndx: u16,
    /// Offset within its section; the address is added once the layout is known.
    offset: u64,
    size: u64,
}

struct Section {
    name: &'static str,
    ty: u32,
    flags: u64,
    align: u64,
    entsize: u64,
    link: u16,
    info: u32,
    data: Vec<u8>,
    /// For `SHT_NOBITS`.
    size: u64,
    addr: u64,
    offset: u64,
}

impl Section {
    fn new(name: &'static str, ty: u32, flags: u64, align: u64) -> Self {
        Self { name, ty, flags, align, entsize: 0, link: 0, info: 0, data: Vec::new(), size: 0, addr: 0, offset: 0 }
    }

    fn len(&self) -> u64 {
        if self.ty == SHT_NOBITS { self.size } else { self.data.len() as u64 }
    }
}

pub(crate) fn write(obj: &CodeObject, note: &[u8], text: &[u8], e_flags: u32, abi_version: u8) -> Result<Vec<u8>, Error> {
    // Exported symbols, in byte order of name as `llc` writes them; `lld` keeps that order
    // in `.dynstr`, and in `.dynsym` sorts by GNU hash bucket, then `.dynstr` offset.
    let mut globals: Vec<Sym> = Vec::new();
    for (i, k) in obj.kernels.iter().enumerate() {
        globals.push(Sym {
            name: k.meta.name.clone(),
            info: STB_GLOBAL << 4 | STT_FUNC,
            other: STV_PROTECTED,
            shndx: idx::TEXT,
            offset: k.entry as u64,
            size: k.code_size as u64,
        });
        globals.push(Sym {
            name: alloc::format!("{}.kd", k.meta.name),
            info: STB_GLOBAL << 4 | STT_OBJECT,
            other: STV_DEFAULT,
            shndx: idx::RODATA,
            offset: 64 * i as u64,
            size: 64,
        });
    }
    globals.sort_by(|a, b| a.name.as_bytes().cmp(b.name.as_bytes()));
    for w in globals.windows(2) {
        if w[0].name == w[1].name {
            return Err(Error::DuplicateSymbol(w[0].name.clone()));
        }
    }

    let mut dynstr = alloc::vec![0u8];
    let mut name_off: Vec<u32> = Vec::new();
    for s in &globals {
        name_off.push(dynstr.len() as u32);
        dynstr.extend_from_slice(s.name.as_bytes());
        dynstr.push(0);
    }
    let nbuckets = (globals.len() / 4).max(1) as u32;
    let mut order: Vec<usize> = (0..globals.len()).collect();
    order.sort_by_key(|&i| (gnu_hash(globals[i].name.as_bytes()) % nbuckets, name_off[i]));

    let mut s: Vec<Section> = Vec::new();
    s.push(Section::new("", 0, 0, 0));
    let mut sec = Section::new(".note", SHT_NOTE, SHF_ALLOC, 4);
    sec.data = note.to_vec();
    s.push(sec);
    let mut sec = Section::new(".dynsym", SHT_DYNSYM, SHF_ALLOC, 8);
    sec.entsize = 24;
    sec.link = idx::DYNSTR;
    sec.info = 1;
    s.push(sec);
    let mut sec = Section::new(".gnu.hash", SHT_GNU_HASH, SHF_ALLOC, 8);
    sec.link = idx::DYNSYM;
    sec.data = gnu_hash_table(&globals, &order, nbuckets);
    s.push(sec);
    let mut sec = Section::new(".hash", SHT_HASH, SHF_ALLOC, 4);
    sec.entsize = 4;
    sec.link = idx::DYNSYM;
    sec.data = sysv_hash_table(&globals, &order);
    s.push(sec);
    let mut sec = Section::new(".dynstr", SHT_STRTAB, SHF_ALLOC, 1);
    sec.data = dynstr.clone();
    s.push(sec);
    let mut sec = Section::new(".rodata", SHT_PROGBITS, SHF_ALLOC, 64);
    sec.data = Vec::with_capacity(64 * obj.kernels.len());
    s.push(sec);
    let mut sec = Section::new(".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 256);
    sec.data = text.to_vec();
    s.push(sec);
    let mut sec = Section::new(".dynamic", SHT_DYNAMIC, SHF_ALLOC | SHF_WRITE, 8);
    sec.entsize = 16;
    sec.link = idx::DYNSTR;
    sec.data = alloc::vec![0; 16 * 7];
    s.push(sec);
    s.push(Section::new(".relro_padding", SHT_NOBITS, SHF_ALLOC | SHF_WRITE, 1));
    let mut sec = Section::new(".symtab", SHT_SYMTAB, 0, 8);
    sec.entsize = 24;
    sec.link = idx::STRTAB;
    sec.info = 2;
    s.push(sec);
    s.push(Section::new(".shstrtab", SHT_STRTAB, 0, 1));
    s.push(Section::new(".strtab", SHT_STRTAB, 0, 1));
    debug_assert_eq!(s.len(), idx::COUNT as usize);
    s[idx::DYNSYM as usize].data = alloc::vec![0; 24 * (globals.len() + 1)];
    // (The descriptors are 64 bytes each, so the data behind them is aligned to 64.)
    s[idx::RODATA as usize].data = alloc::vec![0; 64 * obj.kernels.len() + obj.data.len()];

    // Layout. The first segment holds the headers, so its addresses are its offsets.
    let mut off = EHDR + PHDR * NUM_PHDRS;
    for i in idx::NOTE..=idx::RODATA {
        let sec = &mut s[i as usize];
        off = off.next_multiple_of(sec.align);
        sec.offset = off;
        sec.addr = off;
        off += sec.len();
    }
    let mut dot = off;
    for (i, first) in [(idx::TEXT, true), (idx::DYNAMIC, true), (idx::RELRO_PADDING, false)] {
        let sec = &mut s[i as usize];
        if first {
            let addr = (dot.next_multiple_of(PAGE) + dot % PAGE).next_multiple_of(sec.align);
            sec.addr = addr;
            sec.offset = align_skew(off, PAGE, addr);
        } else {
            sec.addr = dot;
            sec.offset = off;
        }
        dot = sec.addr + sec.len();
        if sec.ty != SHT_NOBITS {
            off = sec.offset + sec.len();
        }
        if i == idx::DYNAMIC {
            // `.relro_padding` runs the read-only-after-relocation region to the page end.
            let pad = dot.next_multiple_of(PAGE) - dot;
            s[idx::RELRO_PADDING as usize].size = pad;
        }
    }

    let text_addr = s[idx::TEXT as usize].addr;
    let rodata_addr = s[idx::RODATA as usize].addr;
    let dynamic_addr = s[idx::DYNAMIC as usize].addr;
    let sec_addr = |shndx: u16| if shndx == idx::TEXT { text_addr } else { rodata_addr };

    // Descriptors, now that the distance from each to its entry is known.
    let mut rodata = Vec::with_capacity(64 * obj.kernels.len());
    for (i, k) in obj.kernels.iter().enumerate() {
        let mut d = k.descriptor;
        d.kernel_code_entry_byte_offset = (text_addr + k.entry as u64) as i64 - (rodata_addr + 64 * i as u64) as i64;
        rodata.extend_from_slice(&d.to_bytes());
    }
    let data_addr = rodata_addr + rodata.len() as u64;
    rodata.extend_from_slice(&obj.data);
    s[idx::RODATA as usize].data = rodata;
    for x in &obj.fixups {
        let d = (data_addr + u64::from(x.data)).wrapping_sub(text_addr + u64::from(x.pc));
        let half = if x.hi { (d >> 32) as u32 } else { d as u32 };
        let at = x.at as usize;
        s[idx::TEXT as usize].data[at..at + 4].copy_from_slice(&half.to_le_bytes());
    }

    let mut dynsym = alloc::vec![0u8; 24];
    for &i in &order {
        let g = &globals[i];
        put_sym(&mut dynsym, name_off[i], g.info, g.other, g.shndx, sec_addr(g.shndx) + g.offset, g.size);
    }
    s[idx::DYNSYM as usize].data = dynsym;

    let mut dynamic = Vec::new();
    for (tag, val) in [
        (DT_SYMTAB, s[idx::DYNSYM as usize].addr),
        (DT_SYMENT, 24),
        (DT_STRTAB, s[idx::DYNSTR as usize].addr),
        (DT_STRSZ, dynstr.len() as u64),
        (DT_GNU_HASH, s[idx::GNU_HASH as usize].addr),
        (DT_HASH, s[idx::HASH as usize].addr),
        (DT_NULL, 0),
    ] {
        dynamic.extend_from_slice(&tag.to_le_bytes());
        dynamic.extend_from_slice(&val.to_le_bytes());
    }
    s[idx::DYNAMIC as usize].data = dynamic;

    // `.symtab`: `lld`'s hidden `_DYNAMIC`, made local, then the exports in `.dynstr` order.
    let mut strtab = alloc::vec![0u8];
    let mut symtab = alloc::vec![0u8; 24];
    put_sym(&mut symtab, push_str(&mut strtab, "_DYNAMIC"), STB_LOCAL << 4 | STT_NOTYPE, STV_HIDDEN, idx::DYNAMIC, dynamic_addr, 0);
    if !obj.data.is_empty() {
        // So that a disassembler does not take the data for part of the last descriptor.
        let n = push_str(&mut strtab, ".L.constants");
        put_sym(&mut symtab, n, STB_LOCAL << 4 | STT_OBJECT, STV_DEFAULT, idx::RODATA, data_addr, obj.data.len() as u64);
        s[idx::SYMTAB as usize].info = 3;
    }
    for g in &globals {
        let n = push_str(&mut strtab, &g.name);
        put_sym(&mut symtab, n, g.info, g.other, g.shndx, sec_addr(g.shndx) + g.offset, g.size);
    }
    s[idx::SYMTAB as usize].data = symtab;
    s[idx::STRTAB as usize].data = strtab;
    let mut shstrtab = alloc::vec![0u8];
    let mut sh_name = Vec::new();
    for sec in &s {
        sh_name.push(if sec.name.is_empty() { 0 } else { push_str(&mut shstrtab, sec.name) });
    }
    s[idx::SHSTRTAB as usize].data = shstrtab;
    for i in idx::SYMTAB..idx::COUNT {
        let sec = &mut s[i as usize];
        off = off.next_multiple_of(sec.align);
        sec.offset = off;
        off += sec.len();
    }
    let shoff = off.next_multiple_of(8);

    // Program headers.
    let r_end = s[idx::RODATA as usize].offset + s[idx::RODATA as usize].len();
    let t = &s[idx::TEXT as usize];
    let d = &s[idx::DYNAMIC as usize];
    let rw_mem = d.len() + s[idx::RELRO_PADDING as usize].size;
    let n = &s[idx::NOTE as usize];
    let phdrs: [(u32, u32, u64, u64, u64, u64, u64); NUM_PHDRS as usize] = [
        (PT_PHDR, PF_R, EHDR, EHDR, PHDR * NUM_PHDRS, PHDR * NUM_PHDRS, 8),
        (PT_LOAD, PF_R, 0, 0, r_end, r_end, PAGE),
        (PT_LOAD, PF_R | PF_X, t.offset, t.addr, t.len(), t.len(), PAGE),
        (PT_LOAD, PF_R | PF_W, d.offset, d.addr, d.len(), rw_mem, PAGE),
        (PT_DYNAMIC, PF_R | PF_W, d.offset, d.addr, d.len(), d.len(), 8),
        (PT_GNU_RELRO, PF_R, d.offset, d.addr, d.len(), rw_mem, 1),
        (PT_GNU_STACK, PF_R | PF_W, 0, 0, 0, 0, 0),
        (PT_NOTE, PF_R, n.offset, n.addr, n.len(), n.len(), 4),
    ];

    let mut out = Vec::with_capacity((shoff + 64 * idx::COUNT as u64) as usize);
    out.extend_from_slice(&[0x7f, b'E', b'L', b'F', 2, 1, 1, ELFOSABI_AMDGPU_HSA, abi_version, 0, 0, 0, 0, 0, 0, 0]);
    out.extend_from_slice(&3u16.to_le_bytes()); // ET_DYN
    out.extend_from_slice(&EM_AMDGPU.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes()); // e_entry
    out.extend_from_slice(&EHDR.to_le_bytes()); // e_phoff
    out.extend_from_slice(&shoff.to_le_bytes());
    out.extend_from_slice(&e_flags.to_le_bytes());
    for v in [EHDR as u16, PHDR as u16, NUM_PHDRS as u16, 64, idx::COUNT, idx::SHSTRTAB] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for (ty, flags, offset, addr, filesz, memsz, align) in phdrs {
        out.extend_from_slice(&ty.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        for v in [offset, addr, addr, filesz, memsz, align] {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    for sec in &s[1..] {
        if sec.ty == SHT_NOBITS {
            continue;
        }
        out.resize(sec.offset as usize, 0);
        out.extend_from_slice(&sec.data);
    }
    out.resize(shoff as usize, 0);
    for (sec, &name) in s.iter().zip(&sh_name) {
        out.extend_from_slice(&name.to_le_bytes());
        out.extend_from_slice(&sec.ty.to_le_bytes());
        for v in [sec.flags, sec.addr, sec.offset, sec.len()] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&(sec.link as u32).to_le_bytes());
        out.extend_from_slice(&sec.info.to_le_bytes());
        out.extend_from_slice(&sec.align.to_le_bytes());
        out.extend_from_slice(&sec.entsize.to_le_bytes());
    }
    Ok(out)
}

/// The smallest value at or after `off` that is `skew` modulo `align`.
fn align_skew(off: u64, align: u64, skew: u64) -> u64 {
    let skew = skew % align;
    off.saturating_sub(skew).next_multiple_of(align) + skew
}

fn push_str(tab: &mut Vec<u8>, s: &str) -> u32 {
    let off = tab.len() as u32;
    tab.extend_from_slice(s.as_bytes());
    tab.push(0);
    off
}

fn put_sym(out: &mut Vec<u8>, name: u32, info: u8, other: u8, shndx: u16, value: u64, size: u64) {
    out.extend_from_slice(&name.to_le_bytes());
    out.push(info);
    out.push(other);
    out.extend_from_slice(&shndx.to_le_bytes());
    out.extend_from_slice(&value.to_le_bytes());
    out.extend_from_slice(&size.to_le_bytes());
}

fn gnu_hash(name: &[u8]) -> u32 {
    name.iter().fold(5381u32, |h, &c| h.wrapping_mul(33).wrapping_add(c as u32))
}

fn sysv_hash(name: &[u8]) -> u32 {
    let mut h: u32 = 0;
    for &c in name {
        h = (h << 4).wrapping_add(c as u32);
        let g = h & 0xf000_0000;
        h ^= g >> 24;
        h &= !g;
    }
    h
}

/// `.gnu.hash` as `lld` writes it: 64-bit bloom words (two bits per symbol, shift 26), one
/// bucket per four symbols, and every exported symbol hashed.
fn gnu_hash_table(globals: &[Sym], order: &[usize], nbuckets: u32) -> Vec<u8> {
    const SHIFT2: u32 = 26;
    let n = order.len();
    let mask_words = if n == 0 { 1 } else { (((n * 12) / 64) + 1).next_power_of_two() };
    let mut out = Vec::new();
    for v in [nbuckets, 1, mask_words as u32, SHIFT2] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    let mut bloom = alloc::vec![0u64; mask_words];
    let hashes: Vec<u32> = order.iter().map(|&i| gnu_hash(globals[i].name.as_bytes())).collect();
    for &h in &hashes {
        let w = (h as usize / 64) & (mask_words - 1);
        bloom[w] |= 1 << (h % 64);
        bloom[w] |= 1 << ((h >> SHIFT2) % 64);
    }
    for w in bloom {
        out.extend_from_slice(&w.to_le_bytes());
    }
    let mut buckets = alloc::vec![0u32; nbuckets as usize];
    for (pos, &h) in hashes.iter().enumerate().rev() {
        buckets[(h % nbuckets) as usize] = pos as u32 + 1;
    }
    for b in buckets {
        out.extend_from_slice(&b.to_le_bytes());
    }
    for (pos, &h) in hashes.iter().enumerate() {
        let last = pos + 1 == n || hashes[pos + 1] % nbuckets != h % nbuckets;
        let v = if last { h | 1 } else { h & !1 };
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// `.hash`: as many buckets as symbols, the null symbol included.
fn sysv_hash_table(globals: &[Sym], order: &[usize]) -> Vec<u8> {
    let n = order.len() + 1;
    let mut buckets = alloc::vec![0u32; n];
    let mut chains = alloc::vec![0u32; n];
    for (pos, &i) in order.iter().enumerate() {
        let sym = pos + 1;
        let b = (sysv_hash(globals[i].name.as_bytes()) as usize) % n;
        chains[sym] = buckets[b];
        buckets[b] = sym as u32;
    }
    let mut out = Vec::new();
    for v in [n as u32, n as u32].into_iter().chain(buckets).chain(chains) {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}
