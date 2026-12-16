extern crate std;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use std::process::Command;

use obsidian_ir::{AmdGpuProc, Target};
use obsidian_isa_amdgpu::{encode, parse_inst};

use super::*;
use crate::msgpack::Node;

const LLC: &str = include_str!("../tests_data/llc_gfx1100.txt");

/// The `.note`, `.rodata` and `.text` bytes `llc` wrote for `kernel`.
fn llc(kernel: &str) -> [Vec<u8>; 3] {
    let mut lines = LLC.lines().skip_while(|l| *l != format!("kernel {kernel}")).skip(1);
    core::array::from_fn(|_| {
        let hex = lines.next().unwrap().split(' ').nth(1).unwrap();
        (0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap()).collect()
    })
}

fn gfx1100() -> (Target, AmdGpuProc) {
    let proc = AmdGpuProc::from_name("gfx1100").unwrap();
    (Target::amdgpu(proc, 0, 5), proc)
}

fn assemble(listing: &str) -> Vec<u8> {
    let mut out = Vec::new();
    for line in listing.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let inst = parse_inst(line).unwrap_or_else(|e| panic!("{line}: {e:?}"));
        encode(&inst, &mut out).unwrap_or_else(|e| panic!("{line}: {e:?}"));
    }
    out
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// The descriptor settings `llc` 23 chose for both kernels on gfx1100: work-group IDs X, Y
/// and Z (it enables Y and Z unless told there are no cluster IDs either), and the user
/// SGPRs padded to 13 for the init16 bug.
fn llc_config(proc: AmdGpuProc, kernarg_ptr: bool) -> KernelConfig {
    let mut c = KernelConfig::new(proc, false, false);
    c.user_sgprs.kernarg_segment_ptr = kernarg_ptr;
    c.workgroup_id = [true; 3];
    c.user_sgpr_count = init16_user_sgpr_count(proc, false, c.user_sgprs.count(), 3);
    c
}

fn meta(name: &str, args: Vec<KernelArg>, kernarg_size: u32, align: u32, sgprs: u32, vgprs: u32) -> KernelMeta {
    KernelMeta {
        name: String::from(name),
        args,
        kernarg_segment_size: kernarg_size,
        kernarg_segment_align: align,
        group_segment_fixed_size: 0,
        private_segment_fixed_size: 0,
        sgpr_count: sgprs,
        vgpr_count: vgprs,
        agpr_count: None,
        sgpr_spill_count: 0,
        vgpr_spill_count: 0,
        max_flat_workgroup_size: 1024,
        wavefront_size: 32,
        workgroup_processor_mode: Some(true),
        uniform_work_group_size: true,
        uses_dynamic_stack: false,
    }
}

fn empty_kernel() -> CodeObject {
    let (target, proc) = gfx1100();
    let text = assemble("s_endpgm");
    let mut config = llc_config(proc, false);
    config.code_size = text.len() as u32;
    CodeObject {
        target,
        kernels: alloc::vec![Kernel {
            entry: 0,
            code_size: text.len() as u32,
            descriptor: config.descriptor(proc),
            meta: meta("empty", Vec::new(), 0, 4, 0, 0),
        }],
        text,
        data: Vec::new(),
        fixups: Vec::new(),
    }
}

/// `vector_add` as `llc` wrote it (`s_delay_alu` with its raw immediate).
const VECTOR_ADD: &str = "
    s_clause 0x1
    s_load_b32 s2, s[0:1], 0x2c
    s_load_b32 s3, s[0:1], 0x18
    s_waitcnt lgkmcnt(0)
    s_and_b32 s2, s2, 0xffff
    s_delay_alu 0x9
    v_mad_u64_u32 v[1:2], null, s13, s2, v[0:1]
    s_mov_b32 s2, exec_lo
    v_cmpx_gt_u32_e32 s3, v1
    s_cbranch_execz 31
    s_load_b128 s[4:7], s[0:1], 0x0
    v_mov_b32_e32 v2, 0
    s_load_b64 s[0:1], s[0:1], 0x10
    s_delay_alu 0xa1
    v_lshlrev_b64 v[0:1], 2, v[1:2]
    s_waitcnt lgkmcnt(0)
    v_add_co_u32 v2, vcc_lo, s4, v0
    s_delay_alu 0xa1
    v_add_co_ci_u32_e64 v3, null, s5, v1, vcc_lo
    v_add_co_u32 v4, vcc_lo, s6, v0
    v_add_co_ci_u32_e64 v5, null, s7, v1, vcc_lo
    global_load_b32 v2, v[2:3], off
    global_load_b32 v3, v[4:5], off
    v_add_co_u32 v0, vcc_lo, s0, v0
    s_delay_alu 0x1
    v_add_co_ci_u32_e64 v1, null, s1, v1, vcc_lo
    s_waitcnt vmcnt(0)
    v_add_f32_e32 v2, v2, v3
    global_store_b32 v[0:1], v2, off
    s_endpgm";

fn vector_add() -> CodeObject {
    let (target, proc) = gfx1100();
    let text = assemble(VECTOR_ADD);
    let mut args = alloc::vec![
        KernelArg::global_buffer("a", 0),
        KernelArg::global_buffer("b", 8),
        KernelArg::global_buffer("c", 16),
        KernelArg::new(Some("n"), 24, 4, ValueKind::ByValue),
    ];
    let (hidden, kernarg_size) = hidden_args(28, HiddenArgs::LLVM_DEFAULT);
    args.extend(hidden);
    let mut config = llc_config(proc, true);
    config.kernarg_size = kernarg_size;
    config.vgprs = 6;
    config.sgprs = 16;
    config.code_size = text.len() as u32;
    CodeObject {
        target,
        kernels: alloc::vec![Kernel {
            entry: 0,
            code_size: text.len() as u32,
            descriptor: config.descriptor(proc),
            meta: meta("vector_add", args, kernarg_size, 8, 16, 6),
        }],
        text,
        data: Vec::new(),
        fixups: Vec::new(),
    }
}

fn check_against_llc(obj: &CodeObject, kernel: &str) {
    let [note, rodata, text] = llc(kernel);
    let (target, proc) = gfx1100();
    let metas: Vec<KernelMeta> = obj.kernels.iter().map(|k| k.meta.clone()).collect();
    let ours = metadata_note(target, proc, &metas);
    if ours != note {
        let theirs = Node::decode(&note[20..]).unwrap().0;
        let mine = Node::decode(&ours[20..]).unwrap().0;
        panic!("{kernel}: note differs\nllc:  {theirs:?}\nours: {mine:?}");
    }
    // `llc`'s entry offset is 0 plus a relocation; ours is filled in by `write`.
    assert_eq!(hex(&obj.kernels[0].descriptor.to_bytes()), hex(&rodata), "{kernel}: descriptor");
    let mut padded = obj.text.clone();
    padded.extend_from_slice(&code_end_padding(proc.family, padded.len()));
    assert_eq!(hex(&padded), hex(&text), "{kernel}: text");
}

#[test]
fn empty_kernel_matches_llc() {
    check_against_llc(&empty_kernel(), "empty");
}

#[test]
fn vector_add_matches_llc() {
    check_against_llc(&vector_add(), "vector_add");
}

#[test]
fn msgpack_reencodes_llc_notes() {
    for kernel in ["empty", "vector_add"] {
        let [note, ..] = llc(kernel);
        let len = u32::from_le_bytes(note[4..8].try_into().unwrap()) as usize;
        let desc = &note[20..20 + len];
        let (node, rest) = Node::decode(desc).unwrap();
        assert!(rest.is_empty());
        let mut again = Vec::new();
        node.encode(&mut again);
        assert_eq!(hex(&again), hex(desc), "{kernel}");
    }
}

#[test]
fn descriptor_fields() {
    let (_, proc) = gfx1100();
    let mut c = llc_config(proc, true);
    c.vgprs = 9;
    let d = c.descriptor(proc);
    assert_eq!(d.compute_pgm_rsrc1 & 0x3f, 1, "9 VGPRs in wave32 is two blocks of 8");
    assert_eq!(KernelDescriptor::from_bytes(&d.to_bytes()), d);
    c.wave64 = true;
    assert_eq!(c.descriptor(proc).compute_pgm_rsrc1 & 0x3f, 2, "three blocks of 4 in wave64");
    assert_eq!(c.descriptor(proc).kernel_code_properties & 1 << 10, 0);
    // gfx90a: arch VGPRs rounded to 4 plus AGPRs, in blocks of 8; ACCUM_OFFSET in rsrc3.
    let p = AmdGpuProc::from_name("gfx90a").unwrap();
    let mut c = KernelConfig::new(p, true, false);
    c.vgprs = 5;
    c.agprs = 4;
    let d = c.descriptor(p);
    assert_eq!(d.compute_pgm_rsrc1 & 0x3f, 1);
    assert_eq!(d.compute_pgm_rsrc3 & 0x3f, 1);
    assert_eq!(d.compute_pgm_rsrc1 >> 29, 0, "no WGP bits before GFX10");
    assert_eq!(e_flags(p, 0), 0x53f, "gfx90a with xnack and sramecc `any`, as llc writes");
    let g = AmdGpuProc::from_name("gfx11-generic").unwrap();
    assert_eq!(e_flags(g, 0), 0x0100_0054);
    assert_eq!(init16_user_sgpr_count(AmdGpuProc::from_name("gfx1101").unwrap(), false, 2, 1), 2);
    assert_eq!(init16_user_sgpr_count(proc, true, 2, 1), 2, "wave64 has no init16 bug");
}

struct Shdr {
    name: String,
    ty: u32,
    flags: u64,
    addr: u64,
    offset: u64,
    size: u64,
    link: u32,
    info: u32,
    align: u64,
    entsize: u64,
}

fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes(b[i..i + 2].try_into().unwrap())
}
fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}
fn u64_at(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}
fn cstr(b: &[u8], i: usize) -> String {
    let end = b[i..].iter().position(|&c| c == 0).unwrap();
    String::from(core::str::from_utf8(&b[i..i + end]).unwrap())
}

fn sections(elf: &[u8]) -> Vec<Shdr> {
    let (shoff, shnum, shstrndx) = (u64_at(elf, 40) as usize, u16_at(elf, 60) as usize, u16_at(elf, 62) as usize);
    let raw = |i: usize| &elf[shoff + 64 * i..shoff + 64 * (i + 1)];
    let strtab = u64_at(raw(shstrndx), 24) as usize;
    (0..shnum)
        .map(|i| {
            let h = raw(i);
            Shdr {
                name: cstr(elf, strtab + u32_at(h, 0) as usize),
                ty: u32_at(h, 4),
                flags: u64_at(h, 8),
                addr: u64_at(h, 16),
                offset: u64_at(h, 24),
                size: u64_at(h, 32),
                link: u32_at(h, 40),
                info: u32_at(h, 44),
                align: u64_at(h, 48),
                entsize: u64_at(h, 56),
            }
        })
        .collect()
}

/// (type, flags, offset, vaddr, filesz, memsz, align)
fn phdrs(elf: &[u8]) -> Vec<[u64; 7]> {
    let (phoff, phnum) = (u64_at(elf, 32) as usize, u16_at(elf, 56) as usize);
    (0..phnum)
        .map(|i| {
            let p = &elf[phoff + 56 * i..];
            [u32_at(p, 0) as u64, u32_at(p, 4) as u64, u64_at(p, 8), u64_at(p, 16), u64_at(p, 32), u64_at(p, 40), u64_at(p, 48)]
        })
        .collect()
}

#[test]
fn code_object_is_consistent() {
    let obj = vector_add();
    let elf = write(&obj).unwrap();
    assert_eq!(&elf[..4], b"\x7fELF");
    assert_eq!((elf[7], elf[8]), (0x40, 3), "AMDGPU_HSA, ABI version 3 for code object v5");
    assert_eq!(u16_at(&elf, 16), 3);
    assert_eq!(u16_at(&elf, 18), 0xe0);
    assert_eq!(u32_at(&elf, 48), 0x41, "gfx1100");

    let secs = sections(&elf);
    let find = |n: &str| secs.iter().find(|s| s.name == n).unwrap();
    let names: Vec<&str> = secs.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(
        names,
        ["", ".note", ".dynsym", ".gnu.hash", ".hash", ".dynstr", ".rodata", ".text", ".dynamic", ".relro_padding", ".symtab", ".shstrtab", ".strtab"]
    );
    for s in &secs[1..] {
        if s.align > 1 {
            assert_eq!(s.addr % s.align, 0, "{} address", s.name);
            assert_eq!(s.offset % s.align, 0, "{} offset", s.name);
        }
    }
    let (text, rodata, note) = (find(".text"), find(".rodata"), find(".note"));
    assert_eq!(text.size, 640, "184 bytes of code, padded as llc pads it: to 256, then 3 lines of 128");
    assert_eq!(&elf[text.offset as usize..][..obj.text.len()], &obj.text[..]);
    assert_eq!(elf[note.offset as usize..][..note.size as usize], metadata_note(obj.target, gfx1100().1, &[obj.kernels[0].meta.clone()])[..]);

    // Every PT_LOAD maps its file bytes at an address congruent modulo its alignment.
    let ph = phdrs(&elf);
    let loads: Vec<&[u64; 7]> = ph.iter().filter(|p| p[0] == 1).collect();
    assert_eq!(loads.len(), 3);
    for p in &loads {
        assert_eq!(p[2] % p[6], p[3] % p[6]);
    }
    assert_eq!((loads[1][3], loads[1][4], loads[1][1]), (text.addr, text.size, 5), "text is R+X");
    let note_ph = ph.iter().find(|p| p[0] == 4).unwrap();
    assert_eq!((note_ph[2], note_ph[4]), (note.offset, note.size));

    // The runtime finds `vector_add.kd` in `.dynsym`, and from it the entry.
    let (dynsym, dynstr) = (find(".dynsym"), find(".dynstr"));
    let mut kd_addr = None;
    for i in 1..(dynsym.size / 24) as usize {
        let e = &elf[dynsym.offset as usize + 24 * i..];
        if cstr(&elf, dynstr.offset as usize + u32_at(e, 0) as usize) == "vector_add.kd" {
            kd_addr = Some(u64_at(e, 8));
            assert_eq!(e[4], 0x11, "GLOBAL OBJECT");
        }
    }
    let kd_addr = kd_addr.unwrap();
    assert_eq!(kd_addr, rodata.addr);
    let kd: [u8; 64] = elf[rodata.offset as usize..][..64].try_into().unwrap();
    let d = KernelDescriptor::from_bytes(&kd);
    assert_eq!((kd_addr as i64 + d.kernel_code_entry_byte_offset) as u64, text.addr);
    assert_eq!(KernelDescriptor { kernel_code_entry_byte_offset: 0, ..d }, obj.kernels[0].descriptor);
}

#[test]
fn rejects_bad_input() {
    let mut obj = empty_kernel();
    obj.kernels[0].entry = 4;
    assert!(matches!(write(&obj), Err(Error::BadEntry(_))));
    let mut obj = empty_kernel();
    obj.target = Target::x86_64_linux();
    assert_eq!(write(&obj).unwrap_err(), Error::NotAmdGpu);
    // A fixup past the text, and one to a place past the data.
    let mut obj = vector_add();
    let end = obj.text.len() as u32;
    obj.data = alloc::vec![1, 2, 3, 4];
    obj.fixups = alloc::vec![Fixup { at: end - 3, pc: 0, data: 0, hi: false }];
    assert_eq!(write(&obj).unwrap_err(), Error::BadFixup(end - 3));
    obj.fixups = alloc::vec![Fixup { at: 4, pc: 0, data: 5, hi: false }];
    assert_eq!(write(&obj).unwrap_err(), Error::BadFixup(4));
}

/// The constant data sits in `.rodata` behind the descriptors, and the two fixups hold the
/// distance from the program counter to the place in it.
#[test]
fn fixups_reach_the_data() {
    let mut obj = vector_add();
    obj.data = (0..40).collect();
    let (pc, at) = (12u32, [16u32, 24]);
    obj.fixups = alloc::vec![Fixup { at: at[0], pc, data: 24, hi: false }, Fixup { at: at[1], pc, data: 24, hi: true }];
    let elf = write(&obj).unwrap();
    let secs = sections(&elf);
    let find = |n: &str| secs.iter().find(|s| s.name == n).unwrap();
    let (text, rodata) = (find(".text"), find(".rodata"));
    assert_eq!(rodata.size, 64 + 40);
    assert_eq!(elf[rodata.offset as usize + 64..][..40], obj.data[..]);
    let half = |i: usize| u64::from(u32_at(&elf, text.offset as usize + at[i] as usize));
    let to = (text.addr + u64::from(pc)).wrapping_add(half(0) | half(1) << 32);
    assert_eq!(to, rodata.addr + 64 + 24);
}

/// With `OBSIDIAN_LLVM_BIN` set, LLVM's tools read our code object: `llvm-readobj` parses
/// the headers and the note, and `llvm-objdump` decodes the descriptor and the code. When
/// `ld.lld` is found too (`OBSIDIAN_LLD`, beside `llc`, or on `PATH`), `llc` + `ld.lld` link the
/// same kernel and every allocated section and program header is compared field by field.
#[test]
fn llvm_reads_code_object() {
    let Ok(bin) = std::env::var("OBSIDIAN_LLVM_BIN") else { return };
    let dir = std::env::temp_dir().join(format!("obsidian-hsaco-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let ours = dir.join("vector_add.hsaco");
    if let Ok(keep) = std::env::var("OBSIDIAN_HSACO_KEEP") {
        std::fs::write(&keep, write(&vector_add()).unwrap()).unwrap();
    }
    std::fs::write(&ours, write(&vector_add()).unwrap()).unwrap();
    let run = |tool: &str, args: &[&str]| -> String {
        let out = Command::new(format!("{bin}/{tool}")).args(args).output().unwrap();
        assert!(out.status.success(), "{tool}: {}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8_lossy(&out.stdout).into_owned()
    };
    let path = ours.to_str().unwrap();
    let ro = run("llvm-readobj", &["-h", "-l", "--dyn-syms", "--notes", "-d", path]);
    for want in ["Type: SharedObject", "EF_AMDGPU_MACH_AMDGCN_GFX1100", "Name: vector_add.kd", "amdhsa.target:   amdgcn-amd-amdhsa-unknown-gfx1100", ".kernarg_segment_size: 288", "GNU_HASH"] {
        assert!(ro.contains(want), "llvm-readobj lacks `{want}`:\n{ro}");
    }
    let kd = run("llvm-objdump", &["-d", "-j", ".rodata", "--mcpu=gfx1100", path]);
    for want in [".amdhsa_kernarg_size 288", ".amdhsa_next_free_vgpr 8", ".amdhsa_user_sgpr_kernarg_segment_ptr 1", ".amdhsa_wavefront_size32 1", ".amdhsa_inst_pref_size 2"] {
        assert!(kd.contains(want), "descriptor lacks `{want}`:\n{kd}");
    }
    let code = run("llvm-objdump", &["-d", "-j", ".text", "--mcpu=gfx1100", path]);
    assert!(!code.contains("<unknown>"), "{code}");
    assert!(code.contains("v_mad_u64_u32 v[1:2], null, s13, s2, v[0:1]"), "{code}");

    // `OBSIDIAN_LLD`, else `ld.lld` beside `llc`, else on `PATH` (Homebrew's `lld` formula).
    let lld = std::env::var("OBSIDIAN_LLD").ok().unwrap_or_else(|| {
        let path = std::env::var("PATH").unwrap_or_default();
        core::iter::once(String::from(bin.as_str()))
            .chain(path.split(':').map(String::from))
            .map(|d| format!("{d}/ld.lld"))
            .find(|p| std::path::Path::new(p).exists())
            .unwrap_or_default()
    });
    if !std::path::Path::new(&lld).exists() {
        std::eprintln!("ld.lld not found: skipping the layout comparison");
        return;
    }
    // `llc` 23 defaults to code object v6; check both versions.
    let ll = concat!(env!("CARGO_MANIFEST_DIR"), "/tests_data/vector_add.ll");
    for co in [5u8, 6] {
        let mut obj = vector_add();
        obj.target = obj.target.with_os_version(co, 0);
        let mine = write(&obj).unwrap();
        let o = dir.join(format!("vector_add.co{co}.o"));
        let so = dir.join(format!("vector_add.co{co}.so"));
        let version = format!("--amdhsa-code-object-version={co}");
        run("llc", &["-mtriple=amdgcn-amd-amdhsa", "-mcpu=gfx1100", &version, "-filetype=obj", ll, "-o", o.to_str().unwrap()]);
        let out = Command::new(&lld).args(["-shared", o.to_str().unwrap(), "-o", so.to_str().unwrap()]).output().unwrap();
        assert!(out.status.success(), "ld.lld: {}", String::from_utf8_lossy(&out.stderr));
        let theirs = std::fs::read(&so).unwrap();
        // The ELF header up to e_shoff (identification, type, machine, entry, e_phoff), then
        // e_flags and the program header table's shape. Only the section header table's
        // place and size may differ: `lld` keeps two more non-loaded sections.
        assert_eq!(hex(&mine[..40]), hex(&theirs[..40]), "co{co}: ELF header");
        assert_eq!(hex(&mine[48..58]), hex(&theirs[48..58]), "co{co}: e_flags, e_ehsize, e_phentsize, e_phnum");
        assert_eq!(phdrs(&mine), phdrs(&theirs), "co{co}: program headers");
        let (a, b) = (sections(&mine), sections(&theirs));
        for s in b.iter().filter(|s| s.flags & 2 != 0) {
            let m = a.iter().find(|x| x.name == s.name).unwrap_or_else(|| panic!("co{co}: no {}", s.name));
            let fields = |s: &Shdr| (s.ty, s.flags, s.addr, s.offset, s.size, s.align, s.entsize, s.link, s.info);
            assert_eq!(fields(m), fields(s), "co{co}: {}", s.name);
        }
        // Everything the loader maps, byte for byte: the file up to the end of `.dynamic`.
        let end = b.iter().find(|s| s.name == ".dynamic").map(|s| (s.offset + s.size) as usize).unwrap();
        assert_eq!(hex(&mine[64..end]), hex(&theirs[64..end]), "co{co}: loaded bytes");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
