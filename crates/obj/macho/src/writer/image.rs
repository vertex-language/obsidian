//! Linked Mach-O executables, as `obsidian-ld` writes them from one merged
//! [`Artifact`].
//!
//! The layout follows what Apple's `ld` produces for a modern (macOS 11+)
//! position-independent executable:
//!
//! - `__TEXT`: the header and load commands, `__text`, `__stubs`, read-only
//!   data that holds no pointers (`__const`), and on arm64 the unwind
//!   information (`__unwind_info`, `__eh_frame`; see [`super::unwind`]).
//! - `__DATA_CONST`: `__got` (pointer slots), and read-only data that holds
//!   pointers, which dyld fixes up and then makes read-only.
//! - `__DATA`: `__data`, the thread-local descriptors (`__thread_vars`), their
//!   initial values (`__thread_data`, `__thread_bss`), and `__bss`.
//! - `__LINKEDIT`: chained fixups, the export trie, the symbol table and an
//!   ad-hoc code signature.
//!
//! Every pointer stored in the image is a chained fixup: a *rebase* for one to
//! something in the image (it moves with ASLR's slide), a *bind* for one to a
//! symbol in a dylib.
//!
//! How references are resolved:
//! - A GOT load (`AArch64GotPage21`, `GotPcRel32`, …) loads from a pointer
//!   slot in `__got`, bound or rebased to its target.
//! - A thread-local variable's access (`AArch64TlvpPage21`, `X86TlvPcRel32`, …)
//!   loads its descriptor's address from a `__got` slot. The descriptor's first
//!   word is bound to `__tlv_bootstrap`.
//! - A call or address of a dylib function goes through a stub in `__stubs`.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use obsidian_ir::{Arch, Linkage, Os, Visibility};
use obsidian_obj::{Artifact, RelocKind, SectionId, SymbolKind};

use super::object::parse_macho_seg_sect;
use super::unwind::Unwind;
use super::*;

/// A dylib an image imports from.
#[derive(Clone, Copy, Debug)]
pub struct ImageDylib<'a> {
    /// Its install name, as `LC_LOAD_DYLIB` records it (`/usr/lib/libSystem.B.dylib`).
    pub install_name: &'a str,
    /// The symbols it exports, Darwin-spelled (`_malloc`) and sorted; `None`
    /// to take any symbol no other dylib in the list exports.
    pub exports: Option<&'a [String]>,
}

/// What [`emit_macho_image`] writes.
#[derive(Clone, Copy, Debug)]
pub struct ImageOptions<'a> {
    /// The function `LC_MAIN` names (`main`, as the artifact spells it).
    pub entry: &'a str,
    /// The dylibs to load, in `LC_LOAD_DYLIB` order (their ordinals are 1, 2, …).
    pub dylibs: &'a [ImageDylib<'a>],
    /// `LC_RPATH` entries.
    pub rpaths: &'a [&'a str],
    /// The minimum OS version, `xxxx.yy.zz` nibble-encoded (`0x000B_0000` is 11.0).
    pub min_os: u32,
    /// The SDK version, encoded the same way.
    pub sdk: u32,
    /// The code signature's identifier, usually the output's file name.
    pub ident: &'a str,
}

/// Why an image couldn't be written.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ImageError {
    /// No dylib exports this symbol (artifact spelling, without the `_`).
    Undefined(String),
    /// The entry function isn't defined in `__text`.
    NoEntry(String),
    /// A reference to this symbol doesn't fit its instruction's field.
    Overflow(String),
    /// Something this writer doesn't do yet.
    Unsupported(String),
}

const SG_READ_ONLY: u32 = 0x10;
const S_NON_LAZY_SYMBOL_POINTERS: u32 = 0x6;
const S_SYMBOL_STUBS: u32 = 0x8;
/// `__eh_frame`'s flags, as Apple's `ld` writes them: coalesced, no TOC,
/// strip static symbols, live support.
const EH_FRAME_FLAGS: u32 = 0x6800_000B;
const MH_HAS_TLV_DESCRIPTORS: u32 = 0x0080_0000;
const INDIRECT_SYMBOL_LOCAL: u32 = 0x8000_0000;
const REFERENCED_DYNAMICALLY: u16 = 0x0010;
const LC_FUNCTION_STARTS: u32 = 0x26;
const DYLD_CHAINED_PTR_64_OFFSET: u16 = 6;
const DYLD_CHAINED_PTR_START_NONE: u16 = 0xFFFF;
const DYLD_CHAINED_IMPORT: u32 = 1;

const SEG_TEXT: usize = 0;
const SEG_DATA_CONST: usize = 1;
const SEG_DATA: usize = 2;
const SEG_NAMES: [&str; 3] = ["__TEXT", "__DATA_CONST", "__DATA"];

struct Sect {
    seg: usize,
    name: String,
    flags: u32,
    align_log2: u32,
    bytes: Vec<u8>,
    /// For a zero-fill section, its size (`bytes` is empty).
    zerofill: Option<u64>,
    reserved1: u32,
    reserved2: u32,
    addr: u64,
    offset: u32,
}

impl Sect {
    fn new(seg: usize, name: &str, flags: u32, align_log2: u32, bytes: Vec<u8>) -> Self {
        Sect {
            seg,
            name: String::from(name),
            flags,
            align_log2,
            bytes,
            zerofill: None,
            reserved1: 0,
            reserved2: 0,
            addr: 0,
            offset: 0,
        }
    }

    fn size(&self) -> u64 {
        self.zerofill.unwrap_or(self.bytes.len() as u64)
    }
}

/// A pointer slot in `__got`: what it points at.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Slot {
    /// The symbol itself (bound, if it's imported).
    Sym(usize),
    /// A thread-local variable's descriptor.
    Tlv(usize),
}

/// A chained fixup: a pointer the loader writes.
#[derive(Clone, Copy)]
struct Fixup {
    sect: usize,
    offset: u64,
    target: FixupTarget,
}

#[derive(Clone, Copy)]
enum FixupTarget {
    /// The image's address `base + vm_offset`.
    Rebase(u64),
    /// An import, plus an addend.
    Bind(u32, u8),
}

fn darwin_name(name: &str) -> String {
    format!("_{name}")
}

/// Writes a linked, ad-hoc signed `MH_EXECUTE` image for `art`, a merged
/// artifact whose undefined symbols are imports from `opts.dylibs`.
pub fn emit_macho_image(art: &Artifact, opts: &ImageOptions<'_>) -> Result<Vec<u8>, ImageError> {
    let is_arm64 = art.target.arch == Arch::AArch64;
    if !is_arm64 && art.target.arch != Arch::X86_64 {
        return Err(ImageError::Unsupported(format!("Mach-O images for {:?}", art.target.arch)));
    }
    let page: u64 = if is_arm64 { 0x4000 } else { 0x1000 };
    let base: u64 = 0x1_0000_0000;
    let nsyms = art.symbols.len();

    let is_import = |i: usize| {
        let s = &art.symbols[i];
        s.section.is_none() && s.custom_section.is_none()
    };

    // 1. What the relocations need: imports, pointer slots, stubs, and
    //    whether read-only data holds pointers.
    let all_relocs = || {
        art.relocs
            .iter()
            .map(|r| (None, r))
            .chain(art.custom_relocs.iter().map(|(ci, r)| (Some(*ci), r)))
    };
    let mut imports: Vec<usize> = Vec::new(); // symbol index, by import index
    let mut import_of: Vec<Option<u32>> = vec![None; nsyms];
    let mut slots: BTreeMap<Slot, u32> = BTreeMap::new();
    let mut slot_list: Vec<Slot> = Vec::new();
    let mut stub_of: Vec<Option<u32>> = vec![None; nsyms];
    let mut stub_list: Vec<usize> = Vec::new();
    let mut tlv_of: Vec<Option<u32>> = vec![None; nsyms];
    let mut tlv_list: Vec<usize> = Vec::new();
    let mut rodata_has_pointers = false;
    let mut custom_has_pointers = vec![false; art.custom_sections.len()];

    let add_import = |i: usize, imports: &mut Vec<usize>, import_of: &mut Vec<Option<u32>>| {
        if import_of[i].is_none() {
            import_of[i] = Some(imports.len() as u32);
            imports.push(i);
        }
    };
    let add_slot = |slot: Slot, slots: &mut BTreeMap<Slot, u32>, slot_list: &mut Vec<Slot>| {
        let n = slot_list.len() as u32;
        if let alloc::collections::btree_map::Entry::Vacant(e) = slots.entry(slot) {
            e.insert(n);
            slot_list.push(slot);
        }
    };

    for (custom, rel) in all_relocs() {
        let i = rel.sym.index();
        let sym = &art.symbols[i];
        match rel.kind {
            RelocKind::AArch64GotPage21 | RelocKind::AArch64GotPageOff12Ldr64 | RelocKind::GotPcRel32 => {
                if is_import(i) {
                    add_import(i, &mut imports, &mut import_of);
                }
                add_slot(Slot::Sym(i), &mut slots, &mut slot_list);
            }
            RelocKind::AArch64TlvpPage21 | RelocKind::AArch64TlvpPageOff12Ldr64 | RelocKind::X86TlvPcRel32 => {
                if !matches!(sym.section, Some(SectionId::Tdata | SectionId::Tbss)) {
                    return Err(ImageError::Unsupported(format!(
                        "thread-local variable `{}` from a dylib",
                        sym.name
                    )));
                }
                if tlv_of[i].is_none() {
                    tlv_of[i] = Some(tlv_list.len() as u32);
                    tlv_list.push(i);
                }
                add_slot(Slot::Tlv(i), &mut slots, &mut slot_list);
            }
            RelocKind::Abs64 => {
                if is_import(i) {
                    add_import(i, &mut imports, &mut import_of);
                }
                match custom {
                    Some(ci) => custom_has_pointers[ci as usize] = true,
                    None => {
                        if rel.section == SectionId::Rodata {
                            rodata_has_pointers = true;
                        }
                    }
                }
            }
            _ => {
                if is_import(i) {
                    add_import(i, &mut imports, &mut import_of);
                    if stub_of[i].is_none() {
                        stub_of[i] = Some(stub_list.len() as u32);
                        stub_list.push(i);
                        add_slot(Slot::Sym(i), &mut slots, &mut slot_list);
                    }
                }
            }
        }
    }
    let tlv_bootstrap = if tlv_list.is_empty() {
        None
    } else {
        // `__tlv_bootstrap` in Darwin spelling: the artifact's `_tlv_bootstrap`.
        let n = imports.len() as u32;
        imports.push(usize::MAX);
        Some(n)
    };
    let import_name = |k: usize| -> String {
        let i = imports[k];
        if i == usize::MAX {
            String::from("__tlv_bootstrap")
        } else {
            darwin_name(&art.symbols[i].name)
        }
    };

    // Each import's dylib ordinal: the first dylib that exports it, else the
    // first that takes any symbol.
    let mut ordinals: Vec<u32> = Vec::with_capacity(imports.len());
    let mut fallback = None;
    for (n, d) in opts.dylibs.iter().enumerate() {
        if d.exports.is_none() && fallback.is_none() {
            fallback = Some(n as u32 + 1);
        }
    }
    for k in 0..imports.len() {
        let name = import_name(k);
        let found = opts.dylibs.iter().position(|d| {
            d.exports.is_some_and(|e| e.binary_search_by(|x| x.as_str().cmp(name.as_str())).is_ok())
        });
        match found.map(|n| n as u32 + 1).or(fallback) {
            Some(ord) => ordinals.push(ord),
            None => return Err(ImageError::Undefined(String::from(&name[1..]))),
        }
    }

    // 2. Sections.
    let mut sects: Vec<Sect> = Vec::new();
    let mut std_sect: [Option<usize>; 6] = [None; 6];
    let push = |sects: &mut Vec<Sect>, s: Sect| -> usize {
        sects.push(s);
        sects.len() - 1
    };
    std_sect[SectionId::Text as usize] = Some(push(
        &mut sects,
        Sect::new(SEG_TEXT, "__text", S_REGULAR | S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS, 4, art.text.clone()),
    ));
    let stub_size: u64 = if is_arm64 { 12 } else { 6 };
    let stubs_sect = if stub_list.is_empty() {
        None
    } else {
        let mut s = Sect::new(
            SEG_TEXT,
            "__stubs",
            S_SYMBOL_STUBS | S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS,
            2,
            vec![0; stub_list.len() * stub_size as usize],
        );
        s.reserved2 = stub_size as u32;
        Some(push(&mut sects, s))
    };
    let mut custom_sect: Vec<usize> = Vec::with_capacity(art.custom_sections.len());
    let custom_place = |ci: usize| -> Result<(usize, String), ImageError> {
        let cs = &art.custom_sections[ci];
        let (seg, sect) = parse_macho_seg_sect(&cs.name, cs.is_exec, cs.is_writable);
        let seg = match seg {
            "__TEXT" if !custom_has_pointers[ci] => SEG_TEXT,
            "__TEXT" | "__DATA_CONST" => SEG_DATA_CONST,
            "__DATA" => SEG_DATA,
            other => return Err(ImageError::Unsupported(format!("section `{other},{sect}`"))),
        };
        Ok((seg, String::from(sect)))
    };
    let custom_in = |seg_wanted: usize, sects: &mut Vec<Sect>, custom_sect: &mut Vec<usize>| -> Result<(), ImageError> {
        for ci in 0..art.custom_sections.len() {
            let (seg, name) = custom_place(ci)?;
            if seg == seg_wanted {
                let cs = &art.custom_sections[ci];
                let flags = if cs.is_exec {
                    S_REGULAR | S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS
                } else {
                    S_REGULAR
                } | if cs.no_dead_strip { S_ATTR_NO_DEAD_STRIP } else { 0 };
                let align = cs.align.max(1).trailing_zeros();
                if custom_sect.len() <= ci {
                    custom_sect.resize(art.custom_sections.len(), usize::MAX);
                }
                custom_sect[ci] = sects.len();
                sects.push(Sect::new(seg, &name, flags, align, cs.bytes.clone()));
            }
        }
        Ok(())
    };
    custom_sect.resize(art.custom_sections.len(), usize::MAX);
    custom_in(SEG_TEXT, &mut sects, &mut custom_sect)?;
    if !art.rodata.is_empty() && !rodata_has_pointers {
        std_sect[SectionId::Rodata as usize] =
            Some(push(&mut sects, Sect::new(SEG_TEXT, "__const", S_REGULAR, 4, art.rodata.clone())));
    }
    // Unwind information, sized now and written once addresses are known.
    let unwind = if is_arm64 { Unwind::plan(art) } else { None };
    let unwind_sects = unwind.as_ref().map(|u| {
        let info = push(&mut sects, Sect::new(SEG_TEXT, "__unwind_info", S_REGULAR, 2, vec![0; u.unwind_info_size()]));
        let eh = (u.eh_frame_size() > 0)
            .then(|| push(&mut sects, Sect::new(SEG_TEXT, "__eh_frame", EH_FRAME_FLAGS, 3, vec![0; u.eh_frame_size()])));
        (info, eh)
    });
    let got_sect = if slot_list.is_empty() {
        None
    } else {
        Some(push(
            &mut sects,
            Sect::new(SEG_DATA_CONST, "__got", S_NON_LAZY_SYMBOL_POINTERS, 3, vec![0; slot_list.len() * 8]),
        ))
    };
    if !art.rodata.is_empty() && rodata_has_pointers {
        std_sect[SectionId::Rodata as usize] =
            Some(push(&mut sects, Sect::new(SEG_DATA_CONST, "__const", S_REGULAR, 4, art.rodata.clone())));
    }
    custom_in(SEG_DATA_CONST, &mut sects, &mut custom_sect)?;
    if !art.data.is_empty() {
        std_sect[SectionId::Data as usize] =
            Some(push(&mut sects, Sect::new(SEG_DATA, "__data", S_REGULAR, 4, art.data.clone())));
    }
    custom_in(SEG_DATA, &mut sects, &mut custom_sect)?;
    let tvars_sect = if tlv_list.is_empty() {
        None
    } else {
        Some(push(
            &mut sects,
            Sect::new(SEG_DATA, "__thread_vars", S_THREAD_LOCAL_VARIABLES, 3, vec![0; tlv_list.len() * 24]),
        ))
    };
    // The thread-local template is `__thread_data` then `__thread_bss`, with
    // no gap: dyld sizes each thread's copy as the sum of the two, so a gap
    // would put the last variables past its end. (8-byte alignment, as
    // Apple's `ld` gives them; the artifact pads `tdata` to 8.)
    if !art.tdata.is_empty() {
        std_sect[SectionId::Tdata as usize] = Some(push(
            &mut sects,
            Sect::new(SEG_DATA, "__thread_data", S_THREAD_LOCAL_REGULAR, 3, art.tdata.clone()),
        ));
    }
    if art.tbss_size > 0 {
        let mut s = Sect::new(SEG_DATA, "__thread_bss", S_THREAD_LOCAL_ZEROFILL, 3, Vec::new());
        s.zerofill = Some(art.tbss_size);
        std_sect[SectionId::Tbss as usize] = Some(push(&mut sects, s));
    }
    if art.bss_size > 0 {
        let mut s = Sect::new(SEG_DATA, "__bss", S_ZEROFILL, 4, Vec::new());
        s.zerofill = Some(art.bss_size);
        std_sect[SectionId::Bss as usize] = Some(push(&mut sects, s));
    }
    let seg_used: [bool; 3] = core::array::from_fn(|g| sects.iter().any(|s| s.seg == g));

    // 3. Load command sizes, which fix where `__text` starts.
    let ndylibs = opts.dylibs.len();
    let dylib_cmd_size = |p: &str| align_up_u64(24 + p.len() as u64 + 1, 8) as u32;
    let rpath_cmd_size = |p: &str| align_up_u64(12 + p.len() as u64 + 1, 8) as u32;
    let mut sizeofcmds: u32 = 72 + 72; // __PAGEZERO, __LINKEDIT
    let mut ncmds: u32 = 2;
    for g in 0..3 {
        if seg_used[g] {
            sizeofcmds += 72 + 80 * sects.iter().filter(|s| s.seg == g).count() as u32;
            ncmds += 1;
        }
    }
    // chained fixups, exports trie, symtab, dysymtab, dylinker, uuid,
    // build version, main, function starts, code signature
    sizeofcmds += 16 + 16 + 24 + 80 + 32 + 24 + 24 + 24 + 16 + 16;
    ncmds += 10;
    for d in opts.dylibs {
        sizeofcmds += dylib_cmd_size(d.install_name);
    }
    for r in opts.rpaths {
        sizeofcmds += rpath_cmd_size(r);
    }
    ncmds += (ndylibs + opts.rpaths.len()) as u32;
    let header_size = 32 + sizeofcmds as u64;

    // 4. Addresses. File offsets equal VM offsets, except that zero-fill
    //    sections take no file space (they come last in `__DATA`).
    let mut seg_vm: [u64; 3] = [0; 3];
    let mut seg_vmsize: [u64; 3] = [0; 3];
    let mut seg_filesize: [u64; 3] = [0; 3];
    let mut cursor: u64 = 0; // offset from `base`
    for g in 0..3 {
        if !seg_used[g] {
            continue;
        }
        seg_vm[g] = cursor;
        let mut at = if g == SEG_TEXT { header_size } else { cursor };
        let mut file_end = at;
        for s in sects.iter_mut().filter(|s| s.seg == g) {
            at = align_up_u64(at, 1 << s.align_log2);
            s.addr = base + at;
            if s.zerofill.is_none() {
                s.offset = at as u32;
                file_end = at + s.size();
            }
            at += s.size();
        }
        seg_filesize[g] = align_up_u64(file_end - cursor, page);
        seg_vmsize[g] = align_up_u64((at - cursor).max(1), page);
        cursor += seg_vmsize[g];
    }
    let linkedit_vm = cursor;
    let addrs: Vec<u64> = sects.iter().map(|s| s.addr).collect();
    if let (Some(u), Some((info, eh))) = (unwind, unwind_sects) {
        let text = (addrs[std_sect[SectionId::Text as usize].unwrap()] - base) as u32;
        let eh_at = eh.map_or(0, |e| (addrs[e] - base) as u32);
        let (info_bytes, eh_bytes) = u.finish(text, eh_at);
        sects[info].bytes = info_bytes;
        if let Some(e) = eh {
            sects[e].bytes = eh_bytes;
        }
    }
    let sect_seg: Vec<usize> = sects.iter().map(|s| s.seg).collect();

    let sym_addr = |i: usize| -> Option<u64> {
        let s = &art.symbols[i];
        let sect = match (s.section, s.custom_section) {
            (_, Some(ci)) => custom_sect[ci as usize],
            (Some(sec), None) => std_sect[sec as usize]?,
            (None, None) => return None,
        };
        Some(addrs[sect] + s.offset as u64)
    };
    let slot_addr = |slot: Slot| addrs[got_sect.unwrap()] + 8 * slots[&slot] as u64;
    let stub_addr = |i: usize| addrs[stubs_sect.unwrap()] + stub_size * stub_of[i].unwrap() as u64;
    let tls_start = std_sect[SectionId::Tdata as usize]
        .or(std_sect[SectionId::Tbss as usize])
        .map(|s| addrs[s]);

    // 5. Relocations.
    let mut fixups: Vec<Fixup> = Vec::new();
    for (custom, rel) in all_relocs() {
        let i = rel.sym.index();
        let sect = match custom {
            Some(ci) => custom_sect[ci as usize],
            None => match std_sect[rel.section as usize] {
                Some(s) => s,
                None => return Err(ImageError::Unsupported(format!("a relocation in {:?}", rel.section))),
            },
        };
        let place = sects[sect].addr + rel.offset as u64;
        let target = match rel.kind {
            RelocKind::Abs64 => {
                if sects[sect].seg == SEG_TEXT {
                    return Err(ImageError::Unsupported(format!(
                        "a pointer to `{}` in read-only section `{}`",
                        art.symbols[i].name, sects[sect].name
                    )));
                }
                let target = match import_of[i] {
                    Some(k) => {
                        let addend = u8::try_from(rel.addend)
                            .map_err(|_| ImageError::Unsupported(format!("pointer to `{}` + {}", art.symbols[i].name, rel.addend)))?;
                        FixupTarget::Bind(k, addend)
                    }
                    None => {
                        let a = sym_addr(i).ok_or_else(|| ImageError::Undefined(art.symbols[i].name.clone()))?;
                        FixupTarget::Rebase((a as i64 + rel.addend) as u64 - base)
                    }
                };
                fixups.push(Fixup { sect, offset: rel.offset as u64, target });
                continue;
            }
            RelocKind::AArch64GotPage21 | RelocKind::AArch64GotPageOff12Ldr64 | RelocKind::GotPcRel32 => {
                slot_addr(Slot::Sym(i))
            }
            RelocKind::AArch64TlvpPage21 | RelocKind::AArch64TlvpPageOff12Ldr64 | RelocKind::X86TlvPcRel32 => {
                slot_addr(Slot::Tlv(i))
            }
            RelocKind::Abs32 => {
                return Err(ImageError::Unsupported(format!("a 32-bit absolute reference to `{}`", art.symbols[i].name)));
            }
            _ => match import_of[i] {
                Some(_) => stub_addr(i),
                None => sym_addr(i).ok_or_else(|| ImageError::Undefined(art.symbols[i].name.clone()))?,
            },
        };
        let buf = &mut sects[sect].bytes;
        if !rel.kind.apply_in_place(buf, rel.offset as usize, place, target, rel.addend, false) {
            return Err(ImageError::Overflow(art.symbols[i].name.clone()));
        }
    }

    // Pointer slots, thread-local descriptors and stubs.
    if let Some(gs) = got_sect {
        for (n, slot) in slot_list.iter().enumerate() {
            let target = match *slot {
                Slot::Sym(i) => match import_of[i] {
                    Some(k) => FixupTarget::Bind(k, 0),
                    None => FixupTarget::Rebase(
                        sym_addr(i).ok_or_else(|| ImageError::Undefined(art.symbols[i].name.clone()))? - base,
                    ),
                },
                Slot::Tlv(i) => FixupTarget::Rebase(
                    sects[tvars_sect.unwrap()].addr + 24 * tlv_of[i].unwrap() as u64 - base,
                ),
            };
            fixups.push(Fixup { sect: gs, offset: 8 * n as u64, target });
        }
    }
    if let Some(ts) = tvars_sect {
        for (n, &i) in tlv_list.iter().enumerate() {
            let off = sym_addr(i).unwrap() - tls_start.unwrap();
            let d = 24 * n;
            sects[ts].bytes[d + 16..d + 24].copy_from_slice(&off.to_le_bytes());
            fixups.push(Fixup { sect: ts, offset: d as u64, target: FixupTarget::Bind(tlv_bootstrap.unwrap(), 0) });
        }
    }
    if let Some(ss) = stubs_sect {
        let stubs_vm = sects[ss].addr;
        let got_vm = sects[got_sect.unwrap()].addr;
        let mut code = Vec::with_capacity(sects[ss].bytes.len());
        for (n, &i) in stub_list.iter().enumerate() {
            let stub = stubs_vm + stub_size * n as u64;
            let slot = got_vm + 8 * slots[&Slot::Sym(i)] as u64;
            if is_arm64 {
                let pages = ((slot & !0xFFF) as i64 - (stub & !0xFFF) as i64) >> 12;
                let adrp = 0x9000_0010 | ((pages as u32 & 3) << 29) | (((pages as u32 >> 2) & 0x7_FFFF) << 5);
                let ldr = 0xF940_0210 | ((((slot & 0xFFF) >> 3) as u32) << 10);
                code.extend_from_slice(&(adrp as u32).to_le_bytes());
                code.extend_from_slice(&ldr.to_le_bytes());
                code.extend_from_slice(&0xD61F_0200u32.to_le_bytes()); // br x16
            } else {
                let disp = (slot as i64 - (stub as i64 + 6)) as i32;
                code.extend_from_slice(&[0xFF, 0x25]); // jmp *disp(%rip)
                code.extend_from_slice(&disp.to_le_bytes());
            }
        }
        sects[ss].bytes = code;
    }

    // 6. Chained fixups: each page's fixups form a chain, linked by their
    //    distance in 4-byte strides.
    let fixup_vm = |f: &Fixup| addrs[f.sect] - base + f.offset;
    fixups.sort_by_key(|f| fixup_vm(f));
    //    Only the file-backed pages are listed: dyld maps each listed page
    //    from the file, so listing a zero-fill page would map whatever
    //    follows the segment in the file (`__LINKEDIT`) over `__bss`.
    let mut page_starts: [Vec<u16>; 3] = Default::default();
    for g in 0..3 {
        if seg_used[g] && g != SEG_TEXT {
            page_starts[g] = vec![DYLD_CHAINED_PTR_START_NONE; (seg_filesize[g] / page) as usize];
        }
    }
    for n in 0..fixups.len() {
        let f = fixups[n];
        let vm = fixup_vm(&f);
        if vm % 4 != 0 {
            return Err(ImageError::Unsupported(String::from("a misaligned pointer")));
        }
        let g = sect_seg[f.sect];
        let page_index = ((vm - seg_vm[g]) / page) as usize;
        let in_page = (vm - seg_vm[g]) % page;
        if page_starts[g][page_index] == DYLD_CHAINED_PTR_START_NONE {
            page_starts[g][page_index] = in_page as u16;
        }
        let next = match fixups.get(n + 1) {
            Some(nf) if sect_seg[nf.sect] == g && (fixup_vm(nf) - seg_vm[g]) / page == page_index as u64 => {
                (fixup_vm(nf) - vm) / 4
            }
            _ => 0,
        };
        let word = match f.target {
            FixupTarget::Rebase(target) => {
                if target >= 1 << 36 {
                    return Err(ImageError::Unsupported(String::from("an image over 64 GiB")));
                }
                target | (next << 51)
            }
            FixupTarget::Bind(ord, addend) => (1u64 << 63) | (next << 51) | ((addend as u64) << 24) | ord as u64,
        };
        let o = f.offset as usize;
        sects[f.sect].bytes[o..o + 8].copy_from_slice(&word.to_le_bytes());
    }
    let seg_count = 2 + seg_used.iter().filter(|u| **u).count(); // + __PAGEZERO, __LINKEDIT
    let mut chained = Vec::new();
    {
        let mut starts = Vec::new();
        push_u32(&mut starts, seg_count as u32);
        let table = starts.len();
        starts.resize(table + 4 * seg_count, 0);
        let mut seg_index = 1; // __PAGEZERO is 0
        for g in 0..3 {
            if !seg_used[g] {
                continue;
            }
            if g != SEG_TEXT && page_starts[g].iter().any(|p| *p != DYLD_CHAINED_PTR_START_NONE) {
                align_vec(&mut starts, 8);
                let at = starts.len() as u32;
                starts[table + 4 * seg_index..table + 4 * seg_index + 4].copy_from_slice(&at.to_le_bytes());
                push_u32(&mut starts, 22 + 2 * page_starts[g].len() as u32);
                starts.extend_from_slice(&(page as u16).to_le_bytes());
                starts.extend_from_slice(&DYLD_CHAINED_PTR_64_OFFSET.to_le_bytes());
                push_u64(&mut starts, seg_vm[g]);
                push_u32(&mut starts, 0); // max_valid_pointer
                starts.extend_from_slice(&(page_starts[g].len() as u16).to_le_bytes());
                for p in &page_starts[g] {
                    starts.extend_from_slice(&p.to_le_bytes());
                }
            }
            seg_index += 1;
        }
        align_vec(&mut starts, 4);
        let mut names: Vec<u8> = vec![0];
        let mut entries: Vec<u32> = Vec::with_capacity(imports.len());
        for k in 0..imports.len() {
            let off = names.len() as u32;
            if off >= 1 << 23 {
                return Err(ImageError::Unsupported(String::from("too many imported names")));
            }
            names.extend_from_slice(import_name(k).as_bytes());
            names.push(0);
            entries.push((ordinals[k] & 0xFF) | (off << 9));
        }
        let starts_offset = 32u32;
        let imports_offset = starts_offset + starts.len() as u32;
        let symbols_offset = imports_offset + 4 * entries.len() as u32;
        push_u32(&mut chained, 0); // fixups_version
        push_u32(&mut chained, starts_offset);
        push_u32(&mut chained, imports_offset);
        push_u32(&mut chained, symbols_offset);
        push_u32(&mut chained, entries.len() as u32);
        push_u32(&mut chained, DYLD_CHAINED_IMPORT);
        push_u32(&mut chained, 0); // symbols_format: uncompressed
        push_u32(&mut chained, 0);
        chained.extend_from_slice(&starts);
        for e in entries {
            push_u32(&mut chained, e);
        }
        chained.extend_from_slice(&names);
        align_vec(&mut chained, 8);
    }

    // 7. Symbols. Locals (hidden ones included), then the defined externals,
    //    then the imports.
    let entry_sym = (0..nsyms)
        .find(|&i| art.symbols[i].name == opts.entry && art.symbols[i].section == Some(SectionId::Text))
        .ok_or_else(|| ImageError::NoEntry(String::from(opts.entry)))?;
    let entry_addr = sym_addr(entry_sym).unwrap();
    let sect_number = |i: usize| -> u8 {
        let s = &art.symbols[i];
        let n = match (s.section, s.custom_section) {
            (_, Some(ci)) => custom_sect[ci as usize],
            (Some(sec), None) => std_sect[sec as usize].unwrap_or(0),
            _ => 0,
        };
        (n + 1) as u8
    };
    let mut strtab: Vec<u8> = vec![b' ', 0];
    let mut nlists: Vec<(u32, u8, u8, u16, u64)> = Vec::new();
    let is_ext = |i: usize| {
        let s = &art.symbols[i];
        s.linkage != Linkage::Local && s.visibility != Visibility::Hidden
    };
    for pass_ext in [false, true] {
        if pass_ext {
            let strx = push_darwin_sym(&mut strtab, "_mh_execute_header");
            nlists.push((strx, N_SECT | N_EXT, 1, REFERENCED_DYNAMICALLY, base));
        }
        for i in 0..nsyms {
            let s = &art.symbols[i];
            if s.kind == SymbolKind::Extern || s.name.is_empty() || is_ext(i) != pass_ext {
                continue;
            }
            let Some(addr) = sym_addr(i) else { continue };
            let strx = push_darwin_sym(&mut strtab, &s.name);
            nlists.push((strx, if pass_ext { N_SECT | N_EXT } else { N_SECT }, sect_number(i), 0, addr));
        }
    }
    let nlocalsym = nlists.iter().filter(|n| n.1 & N_EXT == 0).count() as u32;
    let nextdefsym = nlists.len() as u32 - nlocalsym;
    let iundefsym = nlists.len() as u32;
    for k in 0..imports.len() {
        let name = import_name(k);
        let strx = strtab.len() as u32;
        strtab.extend_from_slice(name.as_bytes());
        strtab.push(0);
        nlists.push((strx, N_UNDF | N_EXT, 0, ((ordinals[k] as u16) & 0xFF) << 8, 0));
    }
    align_vec(&mut strtab, 8);
    let mut indirect: Vec<u32> = Vec::new();
    if let Some(ss) = stubs_sect {
        sects[ss].reserved1 = indirect.len() as u32;
        for &i in &stub_list {
            indirect.push(iundefsym + import_of[i].unwrap());
        }
    }
    if let Some(gs) = got_sect {
        sects[gs].reserved1 = indirect.len() as u32;
        for slot in &slot_list {
            indirect.push(match *slot {
                Slot::Sym(i) => import_of[i].map_or(INDIRECT_SYMBOL_LOCAL, |k| iundefsym + k),
                Slot::Tlv(_) => INDIRECT_SYMBOL_LOCAL,
            });
        }
    }
    let exports = encode_export_trie(&[
        (String::from("__mh_execute_header"), 0),
        (darwin_name(opts.entry), entry_addr - base),
    ]);
    // Function starts: ULEB128 deltas between the functions in `__text`.
    let mut function_starts = Vec::new();
    {
        let text_addr = sects[std_sect[0].unwrap()].addr;
        let mut starts: Vec<u64> = (0..nsyms)
            .filter(|&i| art.symbols[i].kind == SymbolKind::Function && art.symbols[i].section == Some(SectionId::Text))
            .map(|i| text_addr + art.symbols[i].offset as u64)
            .collect();
        starts.sort_unstable();
        starts.dedup();
        let mut prev = base;
        for s in starts {
            push_uleb128(&mut function_starts, s - prev);
            prev = s;
        }
        function_starts.push(0);
        align_vec(&mut function_starts, 8);
    }

    // 8. `__LINKEDIT`.
    let linkedit_off = seg_used
        .iter()
        .enumerate()
        .filter(|(_, u)| **u)
        .map(|(g, _)| seg_vm[g] + seg_filesize[g])
        .max()
        .unwrap();
    let chained_off = linkedit_off;
    let exports_off = chained_off + chained.len() as u64;
    let fstarts_off = align_up_u64(exports_off + exports.len() as u64, 8);
    let symoff = fstarts_off + function_starts.len() as u64;
    let indirect_off = symoff + 16 * nlists.len() as u64;
    let stroff = indirect_off + 4 * indirect.len() as u64;
    let sig_off = align_up_u64(stroff + strtab.len() as u64, 16);
    let sig_size = adhoc_code_signature_size(sig_off, opts.ident) as u64;
    let file_end = sig_off + sig_size;
    let linkedit_filesize = file_end - linkedit_off;

    // 9. The file.
    let mut out: Vec<u8> = Vec::with_capacity(file_end as usize);
    let (cputype, cpusubtype) = macho_cpu_type(art.target.arch);
    let mut flags = MH_NOUNDEFS | MH_DYLDLINK | MH_TWOLEVEL | MH_PIE;
    if !tlv_list.is_empty() {
        flags |= MH_HAS_TLV_DESCRIPTORS;
    }
    push_u32(&mut out, MH_MAGIC_64);
    push_u32(&mut out, cputype);
    push_u32(&mut out, cpusubtype);
    push_u32(&mut out, MH_EXECUTE);
    push_u32(&mut out, ncmds);
    push_u32(&mut out, sizeofcmds);
    push_u32(&mut out, flags);
    push_u32(&mut out, 0);

    let segment = |out: &mut Vec<u8>, name: &str, vm: u64, vmsize: u64, fileoff: u64, filesize: u64, prot: u32, nsects: u32, flags: u32| {
        push_u32(out, LC_SEGMENT_64);
        push_u32(out, 72 + 80 * nsects);
        push_fixed_str16(out, name);
        push_u64(out, vm);
        push_u64(out, vmsize);
        push_u64(out, fileoff);
        push_u64(out, filesize);
        push_u32(out, prot);
        push_u32(out, prot);
        push_u32(out, nsects);
        push_u32(out, flags);
    };
    segment(&mut out, "__PAGEZERO", 0, base, 0, 0, 0, 0, 0);
    for g in 0..3 {
        if !seg_used[g] {
            continue;
        }
        let in_seg: Vec<usize> = (0..sects.len()).filter(|&s| sects[s].seg == g).collect();
        let (prot, sflags) = match g {
            SEG_TEXT => (VM_PROT_READ | VM_PROT_EXECUTE, 0),
            SEG_DATA_CONST => (VM_PROT_READ | VM_PROT_WRITE, SG_READ_ONLY),
            _ => (VM_PROT_READ | VM_PROT_WRITE, 0),
        };
        segment(
            &mut out,
            SEG_NAMES[g],
            base + seg_vm[g],
            seg_vmsize[g],
            seg_vm[g],
            seg_filesize[g],
            prot,
            in_seg.len() as u32,
            sflags,
        );
        for s in in_seg {
            let s = &sects[s];
            write_sect64_reserved(
                &mut out,
                &s.name,
                SEG_NAMES[g],
                s.addr,
                s.size(),
                s.offset,
                s.align_log2,
                0,
                0,
                s.flags,
                s.reserved1,
                s.reserved2,
            );
        }
    }
    segment(
        &mut out,
        "__LINKEDIT",
        base + linkedit_vm,
        align_up_u64(linkedit_filesize, page),
        linkedit_off,
        linkedit_filesize,
        VM_PROT_READ,
        0,
        0,
    );
    let linkedit_cmd = |out: &mut Vec<u8>, cmd: u32, off: u64, size: usize| {
        push_u32(out, cmd);
        push_u32(out, 16);
        push_u32(out, if size == 0 { 0 } else { off as u32 });
        push_u32(out, size as u32);
    };
    linkedit_cmd(&mut out, LC_DYLD_CHAINED_FIXUPS, chained_off, chained.len());
    linkedit_cmd(&mut out, LC_DYLD_EXPORTS_TRIE, exports_off, exports.len());
    push_u32(&mut out, LC_SYMTAB);
    push_u32(&mut out, 24);
    push_u32(&mut out, symoff as u32);
    push_u32(&mut out, nlists.len() as u32);
    push_u32(&mut out, stroff as u32);
    push_u32(&mut out, strtab.len() as u32);
    push_u32(&mut out, LC_DYSYMTAB);
    push_u32(&mut out, 80);
    push_u32(&mut out, 0);
    push_u32(&mut out, nlocalsym);
    push_u32(&mut out, nlocalsym);
    push_u32(&mut out, nextdefsym);
    push_u32(&mut out, iundefsym);
    push_u32(&mut out, imports.len() as u32);
    for _ in 0..6 {
        push_u32(&mut out, 0); // tocoff, ntoc, modtaboff, nmodtab, extrefsymoff, nextrefsyms
    }
    push_u32(&mut out, if indirect.is_empty() { 0 } else { indirect_off as u32 });
    push_u32(&mut out, indirect.len() as u32);
    for _ in 0..4 {
        push_u32(&mut out, 0); // extreloff, nextrel, locreloff, nlocrel
    }
    push_u32(&mut out, LC_LOAD_DYLINKER);
    push_u32(&mut out, 32);
    push_u32(&mut out, 12);
    out.extend_from_slice(b"/usr/lib/dyld\0");
    out.resize(out.len() + 6, 0);
    push_u32(&mut out, LC_UUID);
    push_u32(&mut out, 24);
    out.extend_from_slice(&compute_macho_uuid(opts.ident, &art.text, &art.rodata, &art.data));
    push_u32(&mut out, LC_BUILD_VERSION);
    push_u32(&mut out, 24);
    push_u32(&mut out, if art.target.os == Os::Ios { PLATFORM_IOS } else { PLATFORM_MACOS });
    push_u32(&mut out, opts.min_os);
    push_u32(&mut out, opts.sdk);
    push_u32(&mut out, 0); // ntools
    push_u32(&mut out, LC_MAIN);
    push_u32(&mut out, 24);
    push_u64(&mut out, entry_addr - base);
    push_u64(&mut out, 0); // stack size: the default
    for d in opts.dylibs {
        let size = dylib_cmd_size(d.install_name);
        push_u32(&mut out, LC_LOAD_DYLIB);
        push_u32(&mut out, size);
        push_u32(&mut out, 24);
        push_u32(&mut out, 2); // timestamp
        push_u32(&mut out, 0x0001_0000); // current version 1.0.0
        push_u32(&mut out, 0x0001_0000); // compatibility version 1.0.0
        let start = out.len();
        out.extend_from_slice(d.install_name.as_bytes());
        out.resize(start + size as usize - 24, 0);
    }
    for r in opts.rpaths {
        let size = rpath_cmd_size(r);
        push_u32(&mut out, LC_RPATH);
        push_u32(&mut out, size);
        push_u32(&mut out, 12);
        let start = out.len();
        out.extend_from_slice(r.as_bytes());
        out.resize(start + size as usize - 12, 0);
    }
    linkedit_cmd(&mut out, LC_FUNCTION_STARTS, fstarts_off, function_starts.len());
    push_u32(&mut out, LC_CODE_SIGNATURE);
    push_u32(&mut out, 16);
    push_u32(&mut out, sig_off as u32);
    push_u32(&mut out, sig_size as u32);
    debug_assert_eq!(out.len() as u64, header_size);

    for s in &sects {
        if s.zerofill.is_none() && !s.bytes.is_empty() {
            out.resize(s.offset as usize, 0);
            out.extend_from_slice(&s.bytes);
        }
    }
    out.resize(linkedit_off as usize, 0);
    out.extend_from_slice(&chained);
    out.extend_from_slice(&exports);
    out.resize(fstarts_off as usize, 0);
    out.extend_from_slice(&function_starts);
    for &(strx, n_type, n_sect, n_desc, n_value) in &nlists {
        push_u32(&mut out, strx);
        out.push(n_type);
        out.push(n_sect);
        out.extend_from_slice(&n_desc.to_le_bytes());
        push_u64(&mut out, n_value);
    }
    for i in &indirect {
        push_u32(&mut out, *i);
    }
    out.extend_from_slice(&strtab);
    out.resize(sig_off as usize, 0);
    let sig = build_adhoc_code_signature(&out, opts.ident, seg_filesize[SEG_TEXT], true);
    debug_assert_eq!(sig.len() as u64, sig_size);
    out.extend_from_slice(&sig);
    Ok(out)
}
