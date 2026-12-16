//! A wave simulator for testing (proposal 8, level 5).
//!
//! It runs one dispatch of a kernel on a model of GFX11 or GFX12 in wave32, or of GFX942 in
//! wave64: per wave, EXEC, VCC, SCC, 106 SGPRs and 256 VGPRs of 32 (64) lanes; global memory, group memory (LDS) and scratch, with
//! their apertures in the flat address space; the kernarg segment. The initial registers come
//! from **our** kernel descriptor, the kernarg layout from **our** metadata. The waves of a
//! group take turns, a few instructions each, and meet at `s_barrier`.
//!
//! It reads assembly text: `llvm-objdump`'s disassembly of our code object when
//! `OBSIDIAN_LLVM_BIN` is set (so what runs is what LLVM decodes from our bytes), otherwise
//! our own listing. Its operand parser and instruction semantics are written here, apart
//! from the encoder's tables (but for GFX12's and GFX942's names of GFX11 instructions, which
//! become the GFX11 ones again; their waits and cache bits become the GFX11 waits and bits they
//! stand for).
//!
//! GFX942 differs in what it counts and caches: its stores count in `vmcnt` (the wait that
//! puts them in memory is `vmcnt(0)`), and the waves of a group share one cache, and with it
//! the stores on their way, which keeps their accesses in order for each other; an acquire
//! empties it with `buffer_inv sc1`.
//!
//! A memory result stays *pending* until an `s_waitcnt` retires it (vector loads in order,
//! scalar loads at `lgkmcnt(0)`); reading or overwriting a pending register is an error, so
//! a missing wait fails the test rather than racing. Memory is as weak as the hardware may
//! make it: a wave's stores stay in its own buffer until `s_waitcnt_vscnt` (or for long
//! enough), and what it has loaded stays in its own L0 cache until `buffer_gl0_inv`, so that a
//! missing release or acquire reads old data. An `s_barrier` with a group memory access still
//! under way is an error, and so is a trap. Touching a register past the
//! descriptor's VGPR count, or memory outside every buffer, is an error too.

use alloc::collections::{BTreeMap, VecDeque};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use obsidian_hsaco::{KernelDescriptor, KernelMeta, ValueKind};
use obsidian_isa_amdgpu::{Arch, Op};

use super::simfloat::*;

/// Lanes of storage: a wave32 wave uses the first 32.
const LANES: usize = 64;
const NUM_SGPRS: usize = 106;
const NUM_VGPRS: usize = 256;

// ---- text -------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub enum Tok {
    /// `s` or `v`, first register, count.
    S(usize, usize),
    V(usize, usize),
    VccLo,
    Vcc,
    ExecLo,
    Exec,
    Null,
    Off,
    Scc,
    M0,
    /// A trap register: GFX12 has the work-group IDs in some.
    Ttmp(usize),
    /// The group and private memory apertures.
    SharedBase,
    PrivateBase,
    /// An integer (inline constant or literal), as written.
    Int(i64),
    /// A float constant, as written (`1.0`, `-0.5`).
    Float(f64),
}

#[derive(Clone, Debug)]
pub struct SInst {
    pub op: String,
    pub ops: Vec<Tok>,
    /// Per operand: negated (`-v1`), absolute (`|v1|`).
    pub neg: Vec<bool>,
    pub abs: Vec<bool>,
    /// Packed instructions: per operand, which half goes to the low and the high result, and
    /// which of the two are negated.
    pub op_sel: Vec<u8>,
    pub op_sel_hi: Vec<u8>,
    pub neg_lo: Vec<u8>,
    pub neg_hi: Vec<u8>,
    /// `s_getpc_b64`: the address of the next instruction.
    pub next: u64,
    pub offset: i64,
    pub glc: bool,
    /// Waits: at most this many vector loads left; all scalar, all group memory results
    /// (one counter, `lgkmcnt`, on GFX11).
    pub vmcnt: Option<u32>,
    pub kmcnt: bool,
    pub dscnt: bool,
    /// `s_wait_alu`: scalar writes of SGPRs, vector ones, vector ones of VCC.
    pub wait_alu: [bool; 3],
    /// Branches: index of the target instruction.
    pub target: Option<usize>,
    pub text: String,
}

/// A kernel's code: instructions in order.
pub struct Program {
    pub arch: Arch,
    pub insts: Vec<SInst>,
    /// The code object's constant data, and where it is.
    pub data: Option<(u64, Vec<u8>)>,
}

/// Stands for a literal the listing gives as a symbol.
const RELOCATED: i64 = 0x7eed_da7a;

fn parse_tok(t: &str) -> Result<Tok, String> {
    let t = &*super::llvm::plain(t.trim());
    if t.contains("@rel32@") {
        return Ok(Tok::Int(RELOCATED)); // put in by `program`
    }
    let reg = |rest: &str| -> Result<(usize, usize), String> {
        if let Some(r) = rest.strip_prefix('[') {
            let r = r.strip_suffix(']').ok_or("bad range")?;
            let (a, b) = r.split_once(':').ok_or("bad range")?;
            let (a, b): (usize, usize) = (a.parse().map_err(|_| "bad reg")?, b.parse().map_err(|_| "bad reg")?);
            Ok((a, b - a + 1))
        } else {
            Ok((rest.parse().map_err(|_| format!("bad register `{t}`"))?, 1))
        }
    };
    Ok(match t {
        "vcc_lo" => Tok::VccLo,
        "vcc" => Tok::Vcc,
        "exec_lo" => Tok::ExecLo,
        "exec" => Tok::Exec,
        "null" => Tok::Null,
        "off" => Tok::Off,
        "scc" => Tok::Scc,
        "m0" => Tok::M0,
        "src_shared_base" => Tok::SharedBase,
        "src_private_base" => Tok::PrivateBase,
        _ if t.starts_with("ttmp") => Tok::Ttmp(reg(&t[4..])?.0),
        _ if t.starts_with('s') && t[1..].starts_with(|c: char| c.is_ascii_digit() || c == '[') => {
            let (a, n) = reg(&t[1..])?;
            Tok::S(a, n)
        }
        _ if t.starts_with('v') && t[1..].starts_with(|c: char| c.is_ascii_digit() || c == '[') => {
            let (a, n) = reg(&t[1..])?;
            Tok::V(a, n)
        }
        _ => {
            let (neg, body) = match t.strip_prefix('-') {
                Some(b) => (true, b),
                None => (false, t),
            };
            if let Some(h) = body.strip_prefix("0x") {
                let v = i64::from_str_radix(h, 16).map_err(|_| format!("bad number `{t}`"))?;
                Tok::Int(if neg { -v } else { v })
            } else if body.contains('.') {
                let v: f64 = body.parse().map_err(|_| format!("bad float `{t}`"))?;
                Tok::Float(if neg { -v } else { v })
            } else {
                let v: i64 = body.parse().map_err(|_| format!("bad operand `{t}`"))?;
                Tok::Int(if neg { -v } else { v })
            }
        }
    })
}

/// One instruction line (`mnemonic operands modifiers`), without comments.
fn parse_line(arch: Arch, line: &str) -> Result<SInst, String> {
    let line = line.trim();
    let (op, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
    let op = op.trim_end_matches("_e32").trim_end_matches("_e64");
    let gfx12 = arch == Arch::Gfx12;
    let gfx942 = arch == Arch::Gfx942;
    let op = match op {
        "buffer_inv" | "buffer_wbl2" | "s_nop" | "s_waitcnt" if gfx942 => op,
        _ if gfx942 => gfx942_to_gfx11(op),
        _ if !gfx12 => op,
        "s_wait_loadcnt" | "s_wait_dscnt" | "s_wait_loadcnt_dscnt" | "s_wait_kmcnt" => "s_waitcnt",
        "s_wait_storecnt" => "s_waitcnt_vscnt",
        "global_inv" => "buffer_gl0_inv",
        "s_wait_alu" => op,
        _ => Op::on(arch, op).and_then(Op::to_gfx11).map_or(op, |o| o.name()),
    };
    let mut inst = SInst {
        op: String::from(op),
        ops: Vec::new(),
        neg: Vec::new(),
        abs: Vec::new(),
        op_sel: Vec::new(),
        op_sel_hi: Vec::new(),
        neg_lo: Vec::new(),
        neg_hi: Vec::new(),
        next: 0,
        offset: 0,
        glc: false,
        vmcnt: None,
        kmcnt: false,
        dscnt: false,
        wait_alu: [false; 3],
        target: None,
        text: String::from(line),
    };
    if op == "s_wait_alu" {
        for part in rest.split_whitespace() {
            let k = ["depctr_sa_sdst(0)", "depctr_va_sdst(0)", "depctr_va_vcc(0)"].iter().position(|p| *p == part);
            inst.wait_alu[k.ok_or_else(|| format!("unknown wait in `{line}`"))?] = true;
        }
        return Ok(inst);
    }
    if op == "s_waitcnt" && gfx12 {
        let Tok::Int(n) = parse_tok(rest)? else { return Err(format!("bad wait `{line}`")) };
        match line.split_whitespace().next().unwrap() {
            "s_wait_loadcnt" => inst.vmcnt = Some(n as u32),
            "s_wait_loadcnt_dscnt" => {
                inst.vmcnt = Some(n as u32 >> 8 & 63);
                inst.dscnt = n & 63 == 0;
            }
            "s_wait_dscnt" => inst.dscnt = n == 0,
            _ => inst.kmcnt = n == 0,
        }
        return Ok(inst);
    }
    if op == "s_waitcnt" {
        for part in rest.split(|c: char| c.is_whitespace() || c == '&').filter(|p| !p.is_empty()) {
            let num = |p: &str| -> u32 { p.split_once('(').unwrap().1.trim_end_matches(')').parse().unwrap() };
            if part.starts_with("vmcnt(") {
                inst.vmcnt = Some(num(part));
            } else if part.starts_with("lgkmcnt(") {
                (inst.kmcnt, inst.dscnt) = (num(part) == 0, num(part) == 0);
            } else if part.starts_with("expcnt(") {
            } else {
                let v = parse_tok(part)?;
                let Tok::Int(simm) = v else { return Err(format!("bad s_waitcnt `{line}`")) };
                let (vm, lgkm) = ((simm >> 10) & 63, (simm >> 4) & 63);
                if vm != 63 {
                    inst.vmcnt = Some(vm as u32);
                }
                (inst.kmcnt, inst.dscnt) = (lgkm == 0, lgkm == 0);
            }
        }
        return Ok(inst);
    }
    // Nothing runs past the `s_trap` before these, so their operands do not matter.
    if op.starts_with("s_sendmsg") || (rest.contains("ttmp") && !gfx12) {
        return Ok(inst);
    }
    // `op_sel:[0,1]` and its like.
    let mut rest = String::from(rest);
    for key in ["op_sel_hi", "op_sel", "neg_lo", "neg_hi"] {
        if let Some((before, after)) = rest.split_once(&format!(" {key}:[")) {
            let (list, after) = after.split_once(']').ok_or("bad modifier")?;
            let bits = list.split(',').map(|b| b.trim().parse().map_err(|_| format!("bad modifier in `{line}`"))).collect::<Result<Vec<u8>, _>>()?;
            match key {
                "op_sel" => inst.op_sel = bits,
                "op_sel_hi" => inst.op_sel_hi = bits,
                "neg_lo" => inst.neg_lo = bits,
                _ => inst.neg_hi = bits,
            }
            rest = format!("{before}{after}");
        }
    }
    // Operands are comma-separated; modifiers (`offset:16`, `glc`) follow the last one after
    // a space.
    let mut parts: Vec<&str> = rest.split(',').map(str::trim).filter(|p| !p.is_empty()).collect();
    if op == "buffer_gl0_inv" || op == "buffer_inv" || op == "buffer_wbl2" {
        let mods: Vec<&str> = rest.split_whitespace().collect();
        if op != "buffer_gl0_inv" {
            // An invalidate at agent scope: the GFX11 one of the cache the group shares.
            inst.glc = mods.contains(&"sc1");
            if op == "buffer_inv" && mods.iter().any(|m| !matches!(*m, "sc0" | "sc1")) {
                return Err(format!("unknown modifier in `{line}`"));
            }
        }
        parts.clear();
    }
    if let Some(last) = parts.pop() {
        let mut words = last.split_whitespace();
        if let Some(first) = words.next() {
            parts.push(first);
        }
        for m in words {
            if let Some(o) = m.strip_prefix("offset:") {
                let Tok::Int(v) = parse_tok(o)? else { return Err(format!("bad offset in `{line}`")) };
                inst.offset = v;
            } else if m == "glc" || m == "th:TH_ATOMIC_RETURN" {
                inst.glc = true;
            } else if gfx942 && m == "sc0" {
                // A value returned (it bypasses the cache of a load too, as GFX11's `glc`).
                inst.glc = true;
            } else if gfx942 && m == "sc1" {
                // Agent scope: a load from beyond the cache the group shares.
                inst.glc |= op.contains("_load_");
            } else if gfx942 && m == "nt" {
            } else if m == "scope:SCOPE_DEV" {
                // A load from beyond the L0 cache. Any store, or atomic, goes there anyway.
                inst.glc |= op.contains("_load_");
            } else if !matches!(m, "slc" | "dlc") {
                return Err(format!("unknown modifier `{m}` in `{line}`"));
            }
        }
    }
    let parts = if gfx942 && op.starts_with("ds_cmpstore") && parts.len() >= 3 {
        // `ds_cmpst` has the value to compare with first.
        let mut p = parts;
        let n = p.len();
        p.swap(n - 1, n - 2);
        p
    } else {
        parts
    };
    for p in parts {
        if let Some(o) = p.strip_prefix("offset:") {
            let Tok::Int(v) = parse_tok(o)? else { return Err(format!("bad offset in `{line}`")) };
            inst.offset = v;
            continue;
        }
        let (abs, p) = match p.strip_prefix('|').and_then(|x| x.strip_suffix('|')) {
            Some(x) => (true, x),
            None => (false, p),
        };
        let (neg, p) = match p.strip_prefix("neg(").and_then(|x| x.strip_suffix(')')) {
            Some(x) => (true, x),
            None => (false, p),
        };
        let (neg, p) = match p.strip_prefix('-') {
            Some(x) if x.starts_with(|c: char| c.is_ascii_alphabetic() || c == '|') => (true, x),
            _ => (neg, p),
        };
        let (abs, p) = match p.strip_prefix('|').and_then(|x| x.strip_suffix('|')) {
            Some(x) => (true, x),
            None => (abs, p),
        };
        inst.ops.push(parse_tok(p)?);
        inst.neg.push(neg);
        inst.abs.push(abs);
    }
    Ok(inst)
}

/// The GFX11 name of GFX942 instruction `name` (the name itself where they are the same, or
/// for what GFX11 lacks, which then fails as not modelled).
fn gfx942_to_gfx11(name: &str) -> &str {
    static MAP: std::sync::OnceLock<BTreeMap<&'static str, &'static str>> = std::sync::OnceLock::new();
    let map = MAP.get_or_init(|| Arch::Gfx11.all().filter_map(|o| Some((o.to_gfx942()?.name(), o.name()))).collect());
    map.get(name).copied().unwrap_or(name)
}

impl Program {
    /// From `llvm-objdump -d` output for the kernel `name`: branch targets from the byte
    /// addresses in the comments.
    pub fn from_objdump(arch: Arch, dump: &str, name: &str) -> Result<Self, String> {
        let header = format!("<{name}>:");
        let mut lines = dump.lines().skip_while(|l| !l.ends_with(&header)).skip(1);
        let mut insts = Vec::new();
        let mut addrs = Vec::new();
        let mut targets = Vec::new();
        for l in lines.by_ref() {
            let l = l.trim();
            if l.is_empty() || l.ends_with(">:") {
                break;
            }
            let (code, comment) = l.split_once("//").ok_or_else(|| format!("no address: `{l}`"))?;
            let addr = u64::from_str_radix(comment.trim().split(':').next().unwrap(), 16).map_err(|_| format!("bad address `{l}`"))?;
            let code = code.trim();
            if code == "s_code_end" {
                break;
            }
            let mut inst = parse_line(arch, code)?;
            if inst.op.starts_with("s_cbranch") || inst.op == "s_branch" {
                let Some(Tok::Int(simm)) = inst.ops.first().cloned() else { return Err(format!("bad branch `{code}`")) };
                // Printed as the raw 16-bit field: sign-extend it.
                let simm = simm as u16 as i16 as i64;
                targets.push((insts.len(), (addr as i64 + 4 + 4 * simm) as u64));
                inst.ops.clear();
            }
            addrs.push(addr);
            insts.push(inst);
        }
        for (i, t) in targets {
            let k = addrs.iter().position(|&a| a == t).ok_or_else(|| format!("branch to {t:#x}, not an instruction"))?;
            insts[i].target = Some(k);
        }
        Ok(Self { arch, insts, data: None })
    }

    /// From our own listing: branch targets from the labels.
    pub fn from_asm(arch: Arch, asm: &str, name: &str) -> Result<Self, String> {
        let header = format!("{name}:");
        let body: Vec<&str> = asm.lines().skip_while(|l| l.trim() != header).skip(1).take_while(|l| !l.trim().is_empty() && !(l.ends_with(':') && !l.starts_with(".L"))).collect();
        let mut labels = Vec::new();
        let mut insts = Vec::new();
        let mut targets = Vec::new();
        for l in body {
            let l = l.split(';').next().unwrap().trim();
            if let Some(lab) = l.strip_suffix(':') {
                labels.push((String::from(lab), insts.len()));
                continue;
            }
            let mnemonic = l.split_whitespace().next().unwrap_or("");
            let inst = if mnemonic.starts_with("s_cbranch") || mnemonic == "s_branch" {
                let t = l.split_whitespace().nth(1).ok_or("branch without target")?;
                targets.push((insts.len(), String::from(t)));
                parse_line(arch, mnemonic)?
            } else {
                parse_line(arch, l)?
            };
            insts.push(inst);
        }
        for (i, t) in targets {
            let k = labels.iter().find(|(n, _)| *n == t).ok_or_else(|| format!("no label {t}"))?.1;
            insts[i].target = Some(k);
        }
        Ok(Self { arch, insts, data: None })
    }
}

// ---- machine ----------------------------------------------------------------------------

/// Global memory: buffers at fixed addresses.
pub struct Memory {
    bufs: Vec<(u64, Vec<u8>)>,
    next: u64,
}

impl Default for Memory {
    fn default() -> Self {
        Self::new()
    }
}

impl Memory {
    pub fn new() -> Self {
        Self { bufs: Vec::new(), next: 0x1_0000_0000 }
    }

    /// A new buffer holding `bytes`; its address.
    pub fn alloc(&mut self, bytes: Vec<u8>) -> u64 {
        let a = self.next;
        self.next += (bytes.len() as u64).div_ceil(256) * 256 + 256;
        self.bufs.push((a, bytes));
        a
    }

    pub fn get(&self, addr: u64) -> &[u8] {
        &self.bufs.iter().find(|(a, _)| *a == addr).unwrap().1
    }

    pub fn put(&mut self, addr: u64, bytes: &[u8]) {
        let b = self.bufs.iter_mut().find(|b| b.0 == addr).expect("a buffer");
        b.1.copy_from_slice(bytes);
    }

    fn slot(&mut self, addr: u64, n: usize) -> Result<&mut [u8], String> {
        for (a, b) in self.bufs.iter_mut() {
            if addr >= *a && addr + n as u64 <= *a + b.len() as u64 {
                let o = (addr - *a) as usize;
                return Ok(&mut b[o..o + n]);
            }
        }
        Err(format!("memory access of {n} bytes at {addr:#x} is outside every buffer"))
    }

    fn read(&mut self, addr: u64, n: usize) -> Result<u64, String> {
        let s = self.slot(addr, n)?;
        let mut v = 0u64;
        for (i, b) in s.iter().enumerate() {
            v |= (*b as u64) << (8 * i);
        }
        Ok(v)
    }

    fn write(&mut self, addr: u64, n: usize, v: u64) -> Result<(), String> {
        let s = self.slot(addr, n)?;
        for (i, b) in s.iter_mut().enumerate() {
            *b = (v >> (8 * i)) as u8;
        }
        Ok(())
    }
}

/// A kernel argument value.
#[derive(Copy, Clone, Debug)]
pub enum Arg {
    Buffer(u64),
    U32(u32),
    U16(u16),
    U64(u64),
    U128(u128),
    /// Bytes of group memory for a `ptr(group)` parameter.
    Group(u32),
}

/// The high halves of the flat addresses of group and private memory.
const SHARED_HI: u32 = 0x0001_0000;
const PRIVATE_HI: u32 = 0x0002_0000;

/// What the waves of a group share, and the stack and cache of the one running.
struct Env<'a> {
    arch: Arch,
    mem: &'a mut Memory,
    lds: &'a mut Vec<u8>,
}

fn bytes_at<'m>(m: &'m mut [u8], what: &str, at: u64, n: usize) -> Result<&'m mut [u8], String> {
    let len = m.len();
    usize::try_from(at).ok().and_then(|a| m.get_mut(a..a.checked_add(n)?)).ok_or_else(|| format!("{n} bytes at {at:#x} of {what} memory, which has {len}"))
}

fn get_bytes(b: &[u8]) -> u128 {
    b.iter().enumerate().fold(0, |v, (i, &x)| v | u128::from(x) << (8 * i))
}

fn put_bytes(b: &mut [u8], v: u128) {
    b.iter_mut().enumerate().for_each(|(i, x)| *x = (v >> (8 * i)) as u8);
}

struct Wave {
    /// 32 or 64.
    lanes: usize,
    /// GFX942: stores count in `vmcnt`, and the cache in [`Wave::l0`] is the group's.
    gfx942: bool,
    s: [u32; NUM_SGPRS],
    v: Vec<[u32; LANES]>,
    vcc: u64,
    exec: u64,
    scc: bool,
    m0: u32,
    ttmp: [u32; 16],
    /// Pending scalar loads: register indices (SGPRs).
    s_pending: Vec<bool>,
    /// Pending vector loads, oldest first: VGPRs each fills (none for a GFX942 store).
    v_queue: VecDeque<Vec<usize>>,
    v_pending: Vec<u32>,
    /// VGPRs a group memory, `bpermute` or flat result may still be on its way into.
    v_ds: Vec<bool>,
    /// Group memory accesses may be under way.
    lds_busy: bool,
    /// GFX12: past `s_barrier_signal`.
    signaled: bool,
    /// Stores not yet in memory, oldest first.
    stores: Vec<(u64, u8)>,
    /// Bytes loaded before, which later loads may read again (on GFX942 this and
    /// [`Wave::stores`] are the group's, swapped in while the wave runs).
    l0: BTreeMap<u64, u8>,
    /// Per lane; none if the descriptor does not ask for it.
    scratch: Option<Vec<Vec<u8>>>,
    /// Per VGPR a transcendental wrote lately: the vector, and transcendental, instructions since.
    young: Vec<(usize, u32, u32)>,
    max_vgpr: usize,
    pc: usize,
    steps: u32,
    state: Run,
}

#[derive(Copy, Clone, PartialEq)]
enum Run {
    Ready,
    Barrier,
    Done,
}

#[derive(Copy, Clone, PartialEq)]
enum Ty {
    B32,
    F32,
    B64,
    F64,
}

impl Wave {
    fn err(&self, inst: &SInst, msg: impl Into<String>) -> String {
        format!("{}: {}", inst.text, msg.into())
    }

    fn check_s(&self, inst: &SInst, r: usize, n: usize) -> Result<(), String> {
        if r + n > NUM_SGPRS {
            return Err(self.err(inst, "SGPR out of range"));
        }
        if (r..r + n).any(|i| self.s_pending[i]) {
            return Err(self.err(inst, format!("s{r} is used before its scalar load was waited for")));
        }
        Ok(())
    }

    fn check_v(&self, inst: &SInst, r: usize, n: usize) -> Result<(), String> {
        if r + n > self.max_vgpr {
            return Err(self.err(inst, format!("v{} is past the descriptor's {} VGPRs", r + n - 1, self.max_vgpr)));
        }
        if (r..r + n).any(|i| self.v_ds[i]) {
            return Err(self.err(inst, format!("v{r} is used before its group memory result was waited for")));
        }
        if (r..r + n).any(|i| self.v_pending[i] > 0) {
            return Err(self.err(inst, format!("v{r} is used before its vector load was waited for")));
        }
        Ok(())
    }

    /// A uniform (scalar) source, `dwords` wide; `ty` decides how constants read.
    fn sread(&self, inst: &SInst, t: &Tok, ty: Ty) -> Result<u64, String> {
        Ok(match *t {
            Tok::S(r, n) => {
                self.check_s(inst, r, n)?;
                let lo = self.s[r] as u64;
                if n >= 2 { lo | (self.s[r + 1] as u64) << 32 } else { lo }
            }
            Tok::VccLo => self.vcc & 0xffff_ffff,
            Tok::Vcc => self.vcc,
            Tok::ExecLo => self.exec & 0xffff_ffff,
            Tok::Exec => self.exec,
            Tok::Null => 0,
            Tok::Scc => self.scc as u64,
            Tok::M0 => self.m0 as u64,
            Tok::Ttmp(n) => self.ttmp[n] as u64,
            Tok::SharedBase => u64::from(SHARED_HI) << 32,
            Tok::PrivateBase => u64::from(PRIVATE_HI) << 32,
            Tok::Int(i) => match ty {
                // A literal is the high half of an `f64`.
                Ty::F64 if !(-16..=64).contains(&i) => (i as u64) << 32,
                Ty::B64 | Ty::F64 => i as u64,
                _ => i as u32 as u64,
            },
            Tok::Float(x) => match ty {
                Ty::F64 => x.to_bits(),
                Ty::B64 => x.to_bits(),
                _ => (x as f32).to_bits() as u64,
            },
            _ => return Err(self.err(inst, "bad scalar operand")),
        })
    }

    /// A per-lane source.
    fn vread(&self, inst: &SInst, k: usize, ty: Ty) -> Result<[u64; LANES], String> {
        let t = &inst.ops[k];
        let mut out = [0u64; LANES];
        match *t {
            Tok::V(r, n) => {
                self.check_v(inst, r, n.min(if matches!(ty, Ty::B64 | Ty::F64) { 2 } else { 1 }))?;
                for (l, o) in out.iter_mut().enumerate() {
                    let lo = self.v[r][l] as u64;
                    *o = if matches!(ty, Ty::B64 | Ty::F64) { lo | (self.v[r + 1][l] as u64) << 32 } else { lo };
                }
            }
            _ => {
                let x = self.sread(inst, t, ty)?;
                out = [x; LANES];
            }
        }
        let neg = inst.neg.get(k).copied().unwrap_or(false);
        let abs = inst.abs.get(k).copied().unwrap_or(false);
        if neg || abs {
            for o in out.iter_mut() {
                match ty {
                    Ty::F32 => {
                        let mut b = *o as u32;
                        if abs {
                            b &= 0x7fff_ffff;
                        }
                        if neg {
                            b ^= 0x8000_0000;
                        }
                        *o = b as u64;
                    }
                    Ty::F64 => {
                        if abs {
                            *o &= !(1 << 63);
                        }
                        if neg {
                            *o ^= 1 << 63;
                        }
                    }
                    _ => return Err(self.err(inst, "a modifier on an integer operand")),
                }
            }
        }
        Ok(out)
    }

    fn swrite(&mut self, inst: &SInst, t: &Tok, v: u64) -> Result<(), String> {
        match *t {
            Tok::S(r, n) => {
                self.check_s(inst, r, n)?;
                self.s[r] = v as u32;
                if n >= 2 {
                    self.s[r + 1] = (v >> 32) as u32;
                }
            }
            Tok::VccLo => self.vcc = self.vcc & !0xffff_ffff | v & 0xffff_ffff,
            Tok::Vcc => self.vcc = v,
            Tok::ExecLo => self.exec = self.exec & !0xffff_ffff | v & 0xffff_ffff,
            Tok::Exec => self.exec = v,
            Tok::Null => {}
            Tok::M0 => self.m0 = v as u32,
            _ => return Err(self.err(inst, "bad scalar destination")),
        }
        Ok(())
    }

    /// Writes the active lanes of a VGPR destination.
    fn vwrite(&mut self, inst: &SInst, t: &Tok, vals: &[u64; LANES], wide: bool) -> Result<(), String> {
        let Tok::V(r, _) = *t else { return Err(self.err(inst, "bad vector destination")) };
        self.check_v(inst, r, if wide { 2 } else { 1 })?;
        for l in 0..LANES {
            if self.exec >> l & 1 != 0 {
                self.v[r][l] = vals[l] as u32;
                if wide {
                    self.v[r + 1][l] = (vals[l] >> 32) as u32;
                }
            }
        }
        Ok(())
    }

    /// A lane mask result: active lanes' bits, inactive ones 0.
    fn mask(&self, mut f: impl FnMut(usize) -> bool) -> u64 {
        let mut m = 0u64;
        for l in 0..self.lanes {
            if self.exec >> l & 1 != 0 && f(l) {
                m |= 1 << l;
            }
        }
        m
    }

    /// VCC and EXEC as the operands that name them whole.
    fn vcc_tok(&self) -> Tok {
        if self.lanes == 64 { Tok::Vcc } else { Tok::VccLo }
    }

    fn exec_tok(&self) -> Tok {
        if self.lanes == 64 { Tok::Exec } else { Tok::ExecLo }
    }
}

impl Wave {
    /// All stores reach memory.
    fn flush(&mut self, mem: &mut Memory) -> Result<(), String> {
        for (a, b) in core::mem::take(&mut self.stores) {
            mem.write(a, 1, u64::from(b))?;
        }
        Ok(())
    }

    fn load_global(&mut self, mem: &mut Memory, at: u64, n: usize, glc: bool) -> Result<u128, String> {
        mem.slot(at, n)?;
        let mut v = 0;
        for k in 0..n as u64 {
            let a = at + k;
            let b = match self.l0.get(&a) {
                Some(&b) if !glc => b,
                _ => match self.stores.iter().rev().find(|s| s.0 == a) {
                    Some(s) => s.1,
                    None => mem.read(a, 1)? as u8,
                },
            };
            self.l0.insert(a, b);
            v |= u128::from(b) << (8 * k);
        }
        Ok(v)
    }

    fn store_global(&mut self, mem: &mut Memory, at: u64, n: usize, v: u128) -> Result<(), String> {
        mem.slot(at, n)?;
        for k in 0..n as u64 {
            let b = (v >> (8 * k)) as u8;
            self.stores.push((at + k, b));
            if let Some(x) = self.l0.get_mut(&(at + k)) {
                *x = b;
            }
        }
        Ok(())
    }

    fn scratch(&mut self, lane: usize) -> Result<&mut [u8], String> {
        match &mut self.scratch {
            Some(s) => Ok(&mut s[lane]),
            None => Err(String::from("private memory, which the descriptor does not ask for")),
        }
    }
}

/// `old <op> x` of a read-modify-write instruction (`add_u32`, `swap_b64`).
fn rmw(name: &str, old: u64, x: u64) -> Option<u64> {
    let (verb, ty) = name.split_once('_')?;
    let wide = ty.ends_with("64");
    if ty == "f32" {
        return (verb == "add").then(|| u64::from((f32of(old) + f32of(x)).to_bits()));
    }
    let signed = ty.starts_with('i');
    let less = int_cmp("lt", old, x, signed, wide)?;
    let r = match verb {
        "add" => old.wrapping_add(x),
        "sub" => old.wrapping_sub(x),
        "and" => old & x,
        "or" => old | x,
        "xor" => old ^ x,
        "swap" | "storexchg" => x,
        "min" => if less { old } else { x },
        "max" => if less { x } else { old },
        _ => return None,
    };
    Some(if wide { r } else { r & 0xffff_ffff })
}

fn f32of(b: u64) -> f32 {
    f32::from_bits(b as u32)
}

fn f64of(b: u64) -> f64 {
    f64::from_bits(b)
}

fn int_cmp(cc: &str, a: u64, b: u64, signed: bool, wide: bool) -> Option<bool> {
    let (a, b) = if wide { (a, b) } else { (a & 0xffff_ffff, b & 0xffff_ffff) };
    let (sa, sb) = if wide { (a as i64, b as i64) } else { (a as u32 as i32 as i64, b as u32 as i32 as i64) };
    Some(match cc {
        "eq" => a == b,
        "ne" | "lg" => a != b,
        "lt" => if signed { sa < sb } else { a < b },
        "le" => if signed { sa <= sb } else { a <= b },
        "gt" => if signed { sa > sb } else { a > b },
        "ge" => if signed { sa >= sb } else { a >= b },
        _ => return None,
    })
}

fn float_cmp(cc: &str, a: f64, b: f64) -> Option<bool> {
    Some(match cc {
        "eq" => a == b,
        "neq" => !(a == b),
        "lt" => a < b,
        "le" => a <= b,
        "gt" => a > b,
        "ge" => a >= b,
        "lg" => !a.is_nan() && !b.is_nan() && a != b,
        "o" => !a.is_nan() && !b.is_nan(),
        "u" => a.is_nan() || b.is_nan(),
        _ => return None,
    })
}

/// One dispatch: `groups` work-groups of `size` threads (X, Y, Z).
pub struct Dispatch<'a> {
    pub prog: &'a Program,
    pub kd: KernelDescriptor,
    pub meta: &'a KernelMeta,
    pub args: &'a [Arg],
    pub groups: [u32; 3],
    pub size: [u32; 3],
}

impl Dispatch<'_> {
    /// The kernarg segment, laid out from the metadata.
    fn kernarg(&self) -> Result<Vec<u8>, String> {
        let mut seg = vec![0u8; self.meta.kernarg_segment_size as usize];
        let mut explicit = self.args.iter().filter(|a| !matches!(a, Arg::Group(_)));
        let mut put = |off: u32, size: u32, v: u128| {
            for i in 0..size as usize {
                seg[off as usize + i] = (v >> (8 * i)) as u8;
            }
        };
        for a in &self.meta.args {
            let v = match a.value_kind {
                ValueKind::GlobalBuffer | ValueKind::ByValue => match explicit.next().ok_or("too few kernel arguments")? {
                    Arg::Buffer(x) | Arg::U64(x) => u128::from(*x),
                    Arg::U16(x) => u128::from(*x),
                    Arg::U32(x) => u128::from(*x),
                    Arg::U128(x) => *x,
                    Arg::Group(_) => unreachable!(),
                },
                ValueKind::HiddenBlockCountX => self.groups[0].into(),
                ValueKind::HiddenBlockCountY => self.groups[1].into(),
                ValueKind::HiddenBlockCountZ => self.groups[2].into(),
                ValueKind::HiddenGroupSizeX => self.size[0].into(),
                ValueKind::HiddenGroupSizeY => self.size[1].into(),
                ValueKind::HiddenGroupSizeZ => self.size[2].into(),
                ValueKind::HiddenGridDims => 3,
                _ => 0,
            };
            put(a.offset, a.size, v);
        }
        if explicit.next().is_some() {
            return Err(String::from("too many kernel arguments"));
        }
        Ok(seg)
    }

    pub fn run(&self, mem: &mut Memory) -> Result<(), String> {
        let gfx12 = self.prog.arch == Arch::Gfx12;
        let gfx942 = self.prog.arch == Arch::Gfx942;
        let kd = &self.kd;
        let props = kd.kernel_code_properties;
        if props & !(1 << 3 | 1 << 10) != 0 {
            return Err(format!("user SGPRs other than the kernarg pointer: {props:#x}"));
        }
        // GFX9 runs wave64 only, and has no wave32 bit.
        if props & (1 << 10) == 0 && !gfx942 {
            return Err(String::from("the simulator runs GFX11 and GFX12 in wave32 only"));
        }
        let lanes = if gfx942 { 64 } else { 32 };
        let rsrc1 = kd.compute_pgm_rsrc1;
        if !gfx12 && rsrc1 >> 23 & 1 != 0 {
            return Err(String::from("IEEE mode is on: `v_min` and `v_max` would return signaling NaNs"));
        }
        let rsrc2 = kd.compute_pgm_rsrc2;
        // GFX942: the VGPRs before the accumulation registers.
        let max_vgpr = if gfx942 { ((kd.compute_pgm_rsrc3 & 0x3f) as usize + 1) * 4 } else { ((rsrc1 & 0x3f) as usize + 1) * 8 };
        let user_count = ((rsrc2 >> 1) & 0x1f) as usize;
        let wg_enabled = [rsrc2 >> 7 & 1 != 0, rsrc2 >> 8 & 1 != 0, rsrc2 >> 9 & 1 != 0];
        let tid_dims = ((rsrc2 >> 11) & 3) as usize + 1;
        if rsrc2 >> 10 & 1 != 0 {
            return Err(String::from("work-group info requested (not modelled)"));
        }
        let private = kd.private_segment_fixed_size as usize;
        if private > 0 && rsrc2 & 1 == 0 {
            return Err(String::from("a private segment size, but no private segment"));
        }
        let dynamic: u32 = self.args.iter().map(|a| if let Arg::Group(n) = a { *n } else { 0 }).sum();
        let lds_size = (kd.group_segment_fixed_size + dynamic) as usize;
        let ka = mem.alloc(self.kernarg()?);
        let threads = (self.size[0] * self.size[1] * self.size[2]) as usize;
        for gz in 0..self.groups[2] {
            for gy in 0..self.groups[1] {
                for gx in 0..self.groups[0] {
                    let mut waves = Vec::new();
                    for w in 0..threads.div_ceil(lanes) {
                        let mut wave = Wave {
                            lanes,
                            gfx942,
                            s: [0; NUM_SGPRS],
                            v: vec![[0xdead_beef; LANES]; NUM_VGPRS],
                            vcc: 0,
                            exec: 0,
                            scc: false,
                            m0: 0,
                            ttmp: [0xbad1_0000; 16],
                            s_pending: vec![false; NUM_SGPRS],
                            v_queue: VecDeque::new(),
                            v_pending: vec![0; NUM_VGPRS],
                            v_ds: vec![false; NUM_VGPRS],
                            lds_busy: false,
                            signaled: false,
                            stores: Vec::new(),
                            l0: BTreeMap::new(),
                            scratch: (rsrc2 & 1 != 0).then(|| vec![vec![0xcd; private]; LANES]),
                            young: Vec::new(),
                            max_vgpr,
                            pc: 0,
                            steps: 0,
                            state: Run::Ready,
                        };
                        // Garbage in every SGPR the kernel was not given.
                        for (i, s) in wave.s.iter_mut().enumerate() {
                            *s = 0xbad0_0000 | i as u32;
                        }
                        if props & (1 << 3) != 0 {
                            wave.s[0] = ka as u32;
                            wave.s[1] = (ka >> 32) as u32;
                        }
                        if gfx12 {
                            wave.ttmp[9] = gx;
                            wave.ttmp[7] = gy | gz << 16;
                        }
                        let mut k = user_count;
                        for (d, id) in [gx, gy, gz].into_iter().enumerate() {
                            if wg_enabled[d] && !gfx12 {
                                wave.s[k] = id;
                                k += 1;
                            }
                        }
                        for l in 0..lanes {
                            let flat = (w * lanes + l) as u32;
                            if (flat as usize) < threads {
                                wave.exec |= 1 << l;
                            }
                            let x = flat % self.size[0];
                            let y = flat / self.size[0] % self.size[1];
                            let z = flat / (self.size[0] * self.size[1]);
                            let mut v0 = x;
                            if tid_dims >= 2 {
                                v0 |= y << 10;
                            }
                            if tid_dims >= 3 {
                                v0 |= z << 20;
                            }
                            wave.v[0][l] = v0;
                        }
                        waves.push(wave);
                    }
                    self.run_group(&mut waves, mem, &mut vec![0xab; lds_size])?;
                }
            }
        }
        Ok(())
    }

    fn run_group(&self, waves: &mut [Wave], mem: &mut Memory, lds: &mut Vec<u8>) -> Result<(), String> {
        let mut turn = 0usize;
        // GFX942: the cache of the compute unit the group runs on, and the stores on their way
        // through it.
        let shared = self.prog.arch == Arch::Gfx942;
        let (mut group_l0, mut group_stores) = (BTreeMap::new(), Vec::new());
        while waves.iter().any(|w| w.state != Run::Done) {
            if waves.iter().all(|w| w.state != Run::Ready) {
                waves.iter_mut().filter(|w| w.state == Run::Barrier).for_each(|w| w.state = Run::Ready);
            }
            for w in waves.iter_mut().filter(|w| w.state == Run::Ready) {
                // Turns of different lengths, so that waves meet in many ways.
                turn += 1;
                if shared {
                    core::mem::swap(&mut w.l0, &mut group_l0);
                    core::mem::swap(&mut w.stores, &mut group_stores);
                }
                for _ in 0..3 + turn * 7 % 11 {
                    self.step(w, &mut Env { arch: self.prog.arch, mem, lds })?;
                    if w.state != Run::Ready {
                        break;
                    }
                }
                // Stores do arrive at some point without being waited for.
                if turn.is_multiple_of(61) {
                    w.flush(mem)?;
                }
                if shared {
                    core::mem::swap(&mut w.l0, &mut group_l0);
                    core::mem::swap(&mut w.stores, &mut group_stores);
                }
            }
        }
        Ok(())
    }

    fn step(&self, w: &mut Wave, env: &mut Env) -> Result<(), String> {
        w.steps += 1;
        if w.steps > 1_000_000 {
            return Err(String::from("more than a million instructions in one wave"));
        }
        let inst = self.prog.insts.get(w.pc).ok_or("ran off the end of the code")?;
        w.pc += 1;
        match exec_inst(w, inst, env).map_err(|e| if e.starts_with(&inst.text) { e } else { format!("{}: {e}", inst.text) })? {
            Some(Flow::End) => {
                w.flush(env.mem)?;
                w.state = Run::Done;
            }
            Some(Flow::Jump) => w.pc = inst.target.ok_or("branch without target")?,
            Some(Flow::Barrier) => {
                if w.lds_busy {
                    return Err(String::from("s_barrier with group memory accesses under way"));
                }
                w.state = Run::Barrier;
            }
            None => {}
        }
        Ok(())
    }
}

enum Flow {
    End,
    Jump,
    Barrier,
}

fn exec_inst(w: &mut Wave, i: &SInst, env: &mut Env) -> Result<Option<Flow>, String> {
    let op = i.op.as_str();
    let o = &i.ops;
    // ---- program control
    match op {
        "s_endpgm" => return Ok(Some(Flow::End)),
        "s_barrier" => return Ok(Some(Flow::Barrier)),
        // (Each wave waits right after.)
        "s_barrier_wait" if w.signaled => {
            w.signaled = false;
            return Ok(Some(Flow::Barrier));
        }
        "s_barrier_signal" => {
            w.signaled = true;
            return Ok(None);
        }
        "s_trap" => return Err(String::from("the wave trapped")),
        "s_waitcnt_vscnt" => {
            w.flush(env.mem)?;
            return Ok(None);
        }
        "buffer_gl0_inv" => {
            w.l0.clear();
            return Ok(None);
        }
        "buffer_inv" => {
            if !i.glc {
                return Err(w.err(i, "an invalidate not at agent scope"));
            }
            w.l0.clear();
            w.v_queue.push_back(Vec::new());
            return Ok(None);
        }
        // The stores are written back where `vmcnt(0)` finds them.
        "buffer_wbl2" => {
            w.v_queue.push_back(Vec::new());
            return Ok(None);
        }
        "s_waitcnt_depctr" => {
            if o != &[Tok::Int(0xfff)] {
                return Err(w.err(i, "only va_vdst is modelled"));
            }
            w.young.clear();
            return Ok(None);
        }
        "s_wait_alu" | "s_nop" | "buffer_gl1_inv" | "s_delay_alu" | "s_clause" => return Ok(None),
        "s_waitcnt" => {
            if let Some(n) = i.vmcnt {
                while w.v_queue.len() > n as usize {
                    for r in w.v_queue.pop_front().unwrap() {
                        w.v_pending[r] -= 1;
                    }
                }
                // GFX942 counts its stores here.
                if w.gfx942 && n == 0 {
                    w.flush(env.mem)?;
                }
            }
            if i.kmcnt {
                w.s_pending.iter_mut().for_each(|p| *p = false);
            }
            if i.dscnt {
                w.v_ds.iter_mut().for_each(|p| *p = false);
                w.lds_busy = false;
            }
            return Ok(None);
        }
        "s_branch" => return Ok(Some(Flow::Jump)),
        "s_cbranch_scc0" => return Ok((!w.scc).then_some(Flow::Jump)),
        "s_cbranch_scc1" => return Ok(w.scc.then_some(Flow::Jump)),
        "s_cbranch_execz" => return Ok((w.exec == 0).then_some(Flow::Jump)),
        "s_cbranch_execnz" => return Ok((w.exec != 0).then_some(Flow::Jump)),
        "s_cbranch_vccz" => return Ok((w.vcc == 0).then_some(Flow::Jump)),
        "s_cbranch_vccnz" => return Ok((w.vcc != 0).then_some(Flow::Jump)),
        _ => {}
    }
    // ---- scalar memory
    if let Some(sz) = op.strip_prefix("s_load_b") {
        let n: usize = sz.parse::<usize>().map_err(|_| w.err(i, "bad load"))? / 32;
        let base = w.sread(i, &o[1], Ty::B64)?;
        let off = match o.get(2) {
            Some(Tok::Int(x)) => *x as u64,
            Some(Tok::Null) | None => 0,
            Some(t) => w.sread(i, t, Ty::B32)?,
        };
        let Tok::S(d, cnt) = o[0] else { return Err(w.err(i, "bad destination")) };
        if cnt != n || (n >= 2 && d % 2 != 0) || (n >= 4 && d % 4 != 0) {
            return Err(w.err(i, "misaligned or mis-sized scalar destination"));
        }
        w.check_s(i, d, n)?;
        let addr = (base + off) & !3;
        for k in 0..n {
            w.s[d + k] = env.mem.read(addr + 4 * k as u64, 4)? as u32;
            w.s_pending[d + k] = true;
        }
        return Ok(None);
    }
    // ---- vector memory
    if op == "ds_bpermute_b32" {
        let (a, x) = (w.vread(i, 1, Ty::B32)?, w.vread(i, 2, Ty::B32)?);
        let r: [u64; LANES] = core::array::from_fn(|l| {
            let from = ((a[l] as u32).wrapping_add(i.offset as u32) / 4) as usize % w.lanes;
            if w.exec >> from & 1 != 0 { x[from] } else { 0 }
        });
        w.vwrite(i, &o[0].clone(), &r, false)?;
        let Tok::V(d, _) = o[0] else { unreachable!() };
        w.v_ds[d] = true;
        return Ok(None);
    }
    if let Some((family, rest)) = op.split_once('_').filter(|f| matches!(f.0, "global" | "flat" | "ds" | "scratch")) {
        return vector_memory(w, i, env, family, rest).map(|_| None);
    }
    // ---- scalar ALU
    if op.starts_with("s_") {
        return salu(w, i).map(|_| None);
    }
    if op.starts_with("v_") {
        // GFX11 reads the old value of a register that a transcendental is still computing.
        for t in &o[super::check::ndefs(i).min(o.len())..] {
            if env.arch == Arch::Gfx11
                && let Tok::V(r, n) = *t
                && w.young.iter().any(|y| (r..r + n).contains(&y.0))
            {
                return Err(w.err(i, "reads a transcendental result too early (GFX11 hazard)"));
            }
        }
        valu(w, i)?;
        let trans = super::check::is_trans(op);
        w.young.iter_mut().for_each(|y| *y = (y.0, y.1 + 1, y.2 + u32::from(trans)));
        w.young.retain(|y| y.1 <= 5 && y.2 <= 1);
        if trans && let Tok::V(r, n) = o[0] {
            w.young.extend((r..r + n).map(|r| (r, 0, 0)));
        }
        return Ok(None);
    }
    Err(w.err(i, "instruction not modelled"))
}

/// Loads, stores and atomics: `[dst,] address, data..[, off]`.
fn vector_memory(w: &mut Wave, i: &SInst, env: &mut Env, family: &str, rest: &str) -> Result<(), String> {
    let mut ops = i.ops.clone();
    if matches!(family, "global" | "scratch") && ops.pop() != Some(Tok::Off) {
        return Err(w.err(i, "saddr forms are not modelled"));
    }
    // What it does, to how many bytes, and whether a register gets the old value.
    enum Do<'a> {
        Load { sext: bool },
        Store,
        Rmw(&'a str),
        Cas,
    }
    let (what, bytes, returns) = if let Some(kind) = rest.strip_prefix("load_") {
        let bytes = match kind {
            "u8" | "i8" => 1,
            "u16" | "i16" => 2,
            "b32" => 4,
            "b64" => 8,
            "b128" => 16,
            _ => return Err(w.err(i, "unknown load")),
        };
        (Do::Load { sext: kind.starts_with('i') }, bytes, true)
    } else if let Some(kind) = rest.strip_prefix("store_b") {
        (Do::Store, kind.parse::<usize>().map_err(|_| w.err(i, "unknown store"))? / 8, false)
    } else {
        let bytes = if rest.ends_with("64") { 8 } else { 4 };
        let (name, returns) = match rest.strip_prefix("atomic_") {
            Some(r) => (String::from(r), i.glc),
            None => (rest.replacen("_rtn_", "_", 1), rest.contains("_rtn_")),
        };
        let what = if name.starts_with("cmpswap") || name.starts_with("cmpstore") {
            Do::Cas
        } else {
            let verb = name.split('_').next().unwrap_or("");
            let known = ["add", "sub", "and", "or", "xor", "swap", "storexchg", "min", "max"];
            Do::Rmw(known.contains(&verb).then(|| rest.strip_prefix("atomic_").unwrap_or(rest)).ok_or_else(|| w.err(i, "unknown memory instruction"))?)
        };
        (what, bytes, returns)
    };
    let dst = if returns {
        let Tok::V(d, _) = ops.remove(0) else { return Err(w.err(i, "bad destination")) };
        Some(d)
    } else {
        None
    };
    // Addresses, and the registers that hold the data.
    let wide = matches!(family, "global" | "flat");
    let addr: [u64; LANES] = match ops.remove(0) {
        Tok::Off if family == "scratch" => [i.offset as u64; LANES],
        Tok::V(a, n) if n == if wide { 2 } else { 1 } => {
            w.check_v(i, a, n)?;
            core::array::from_fn(|l| {
                let x = u64::from(w.v[a][l]) | if wide { u64::from(w.v[a + 1][l]) << 32 } else { 0 };
                match family {
                    "scratch" => u64::from((x as u32).wrapping_add(i.offset as u32)),
                    _ => x.wrapping_add(i.offset as u64),
                }
            })
        }
        _ => return Err(w.err(i, "bad address")),
    };
    let dwords = bytes.div_ceil(4);
    let mut data = Vec::new();
    for t in &ops {
        let Tok::V(r, n) = *t else { return Err(w.err(i, "bad data")) };
        w.check_v(i, r, n)?;
        data.extend(r..r + n);
    }
    let want = match what {
        Do::Load { .. } => 0,
        Do::Cas => 2 * dwords,
        _ => dwords,
    };
    if data.len() != want {
        return Err(w.err(i, "data of the wrong size"));
    }
    if let Some(d) = dst {
        w.check_v(i, d, dwords)?;
    }
    let mut out = [0u128; LANES];
    for l in (0..LANES).filter(|&l| w.exec >> l & 1 != 0).collect::<Vec<_>>() {
        let reg = |w: &Wave, k: usize| (0..dwords).fold(0u128, |v, j| v | u128::from(w.v[data[k * dwords + j]][l]) << (32 * j));
        let hi = (addr[l] >> 32) as u32;
        let place = match family {
            "flat" if hi == SHARED_HI => "ds",
            "flat" if hi == PRIVATE_HI => "scratch",
            "flat" => "global",
            f => f,
        };
        let at = if place == "global" { addr[l] } else { u64::from(addr[l] as u32) };
        if family == "ds" && addr[l] > u64::from(u32::MAX) {
            return Err(w.err(i, "a group memory address that wraps"));
        }
        let atomic = matches!(what, Do::Rmw(_) | Do::Cas);
        // The HSA ABI has the hardware allow unaligned loads and stores. Only vectors may be.
        if bytes > 1 && !at.is_multiple_of(bytes as u64) && (atomic || i.glc || bytes < 8) {
            return Err(w.err(i, format!("misaligned address {at:#x}")));
        }
        let old = match place {
            _ if matches!(what, Do::Store) => 0,
            "global" if atomic => {
                w.flush(env.mem)?;
                (at..at + bytes as u64).for_each(|a| {
                    w.l0.remove(&a);
                });
                u128::from(env.mem.read(at, bytes)?)
            }
            "global" => w.load_global(env.mem, at, bytes, i.glc)?,
            "ds" => get_bytes(bytes_at(env.lds, "group", at, bytes)?),
            _ => get_bytes(bytes_at(w.scratch(l)?, "private", at, bytes)?),
        };
        let new = match what {
            Do::Load { sext } => {
                let sh = 128 - 8 * bytes as u32;
                out[l] = if sext { u128::from(((old << sh) as i128 >> sh) as u32) } else { old };
                continue;
            }
            Do::Store => reg(w, 0),
            Do::Rmw(name) => {
                let name = name.replacen("_rtn_", "_", 1);
                u128::from(rmw(&name, old as u64, reg(w, 0) as u64).ok_or_else(|| w.err(i, "unknown atomic"))?)
            }
            // The new value comes first.
            Do::Cas => if old == reg(w, 1) { reg(w, 0) } else { old },
        };
        out[l] = old;
        match place {
            "global" if atomic => env.mem.write(at, bytes, new as u64)?,
            "global" => w.store_global(env.mem, at, bytes, new)?,
            "ds" => put_bytes(bytes_at(env.lds, "group", at, bytes)?, new),
            _ => put_bytes(bytes_at(w.scratch(l)?, "private", at, bytes)?, new),
        }
    }
    w.lds_busy |= matches!(family, "ds" | "flat");
    let Some(d) = dst else {
        if w.gfx942 && family != "ds" {
            w.v_queue.push_back(Vec::new());
        }
        return Ok(());
    };
    for l in (0..LANES).filter(|&l| w.exec >> l & 1 != 0) {
        for k in 0..dwords {
            w.v[d + k][l] = (out[l] >> (32 * k)) as u32;
        }
    }
    let regs: Vec<usize> = (d..d + dwords).collect();
    for &r in &regs {
        w.v_ds[r] |= matches!(family, "ds" | "flat");
        w.v_pending[r] += u32::from(family != "ds");
    }
    if family != "ds" {
        w.v_queue.push_back(regs);
    }
    Ok(())
}

fn salu(w: &mut Wave, i: &SInst) -> Result<(), String> {
    let op = i.op.as_str();
    let o = &i.ops;
    let wide = op.ends_with("_b64") || op.ends_with("_u64") || op.ends_with("_i64");
    let ty = if wide { Ty::B64 } else { Ty::B32 };
    // Compares.
    if let Some(rest) = op.strip_prefix("s_cmp_") {
        let (cc, sz) = rest.split_once('_').ok_or_else(|| w.err(i, "bad compare"))?;
        let (a, b) = (w.sread(i, &o[0], ty)?, w.sread(i, &o[1], ty)?);
        w.scc = int_cmp(cc, a, b, sz.starts_with('i'), wide).ok_or_else(|| w.err(i, "bad condition"))?;
        return Ok(());
    }
    let src = |w: &Wave, k: usize, t: Ty| w.sread(i, &o[k], t);
    let mask = if wide { u64::MAX } else { 0xffff_ffff };
    let (res, scc): (u64, Option<bool>) = match op {
        "s_sext_i32_i16" => (src(w, 1, ty)? as i16 as u32 as u64, None),
        "s_mov_b32" | "s_mov_b64" => (src(w, 1, ty)?, None),
        "s_getpc_b64" => (i.next, None),
        "s_mul_hi_i32" => {
            let (a, b) = (src(w, 1, ty)? as i32, src(w, 2, ty)? as i32);
            (((i64::from(a) * i64::from(b)) >> 32) as u32 as u64, None)
        }
        "s_cselect_b32" | "s_cselect_b64" => (if w.scc { src(w, 1, ty)? } else { src(w, 2, ty)? }, None),
        "s_and_b32" | "s_and_b64" => {
            let r = src(w, 1, ty)? & src(w, 2, ty)?;
            (r, Some(r & mask != 0))
        }
        "s_or_b32" | "s_or_b64" => {
            let r = src(w, 1, ty)? | src(w, 2, ty)?;
            (r, Some(r & mask != 0))
        }
        "s_xor_b32" | "s_xor_b64" => {
            let r = src(w, 1, ty)? ^ src(w, 2, ty)?;
            (r, Some(r & mask != 0))
        }
        "s_andn2_b32" | "s_andn2_b64" | "s_and_not1_b32" | "s_and_not1_b64" => {
            let r = src(w, 1, ty)? & !src(w, 2, ty)?;
            (r & mask, Some(r & mask != 0))
        }
        "s_and_saveexec_b32" | "s_and_saveexec_b64" => {
            let s0 = src(w, 1, ty)?;
            let old = w.exec;
            w.exec = s0 & old & mask;
            (old, Some(w.exec != 0))
        }
        "s_or_saveexec_b32" | "s_or_saveexec_b64" => {
            let (s0, old) = (src(w, 1, ty)?, w.exec);
            w.exec = (s0 | old) & mask;
            (old, Some(w.exec != 0))
        }
        "s_and_not1_saveexec_b32" | "s_and_not1_saveexec_b64" => {
            let (s0, old) = (src(w, 1, ty)?, w.exec);
            w.exec = s0 & !old & mask;
            (old, Some(w.exec != 0))
        }
        "s_ctz_i32_b32" | "s_ctz_i32_b64" => {
            let x = src(w, 1, ty)? & mask;
            (if x == 0 { 0xffff_ffff } else { u64::from(x.trailing_zeros()) }, None)
        }
        "s_add_u32" => {
            let r = src(w, 1, ty)? + src(w, 2, ty)?;
            (r, Some(r >> 32 != 0))
        }
        "s_addc_u32" => {
            let r = src(w, 1, ty)? + src(w, 2, ty)? + w.scc as u64;
            (r, Some(r >> 32 != 0))
        }
        "s_sub_u32" => {
            let (a, b) = (src(w, 1, ty)?, src(w, 2, ty)?);
            (a.wrapping_sub(b), Some(b > a))
        }
        "s_subb_u32" => {
            let (a, b) = (src(w, 1, ty)?, src(w, 2, ty)? + w.scc as u64);
            (a.wrapping_sub(b), Some(b > a))
        }
        "s_add_i32" => (src(w, 1, ty)?.wrapping_add(src(w, 2, ty)?), None),
        "s_mul_i32" => (src(w, 1, ty)?.wrapping_mul(src(w, 2, ty)?), None),
        "s_mul_hi_u32" => ((src(w, 1, ty)? * src(w, 2, ty)?) >> 32, None),
        "s_lshl_b32" => {
            let r = (src(w, 1, ty)? << (src(w, 2, Ty::B32)? & 31)) & mask;
            (r, Some(r != 0))
        }
        "s_lshr_b32" => {
            let r = src(w, 1, ty)? >> (src(w, 2, Ty::B32)? & 31);
            (r, Some(r != 0))
        }
        "s_ashr_i32" => {
            let r = (src(w, 1, ty)? as u32 as i32 >> (src(w, 2, Ty::B32)? & 31)) as u32 as u64;
            (r, Some(r != 0))
        }
        "s_lshl_b64" => {
            let r = src(w, 1, ty)? << (src(w, 2, Ty::B32)? & 63);
            (r, Some(r != 0))
        }
        "s_lshr_b64" => {
            let r = src(w, 1, ty)? >> (src(w, 2, Ty::B32)? & 63);
            (r, Some(r != 0))
        }
        "s_ashr_i64" => {
            let r = (src(w, 1, ty)? as i64 >> (src(w, 2, Ty::B32)? & 63)) as u64;
            (r, Some(r != 0))
        }
        "s_min_i32" | "s_max_i32" | "s_min_u32" | "s_max_u32" => {
            let (a, b) = (src(w, 1, ty)?, src(w, 2, ty)?);
            let lt = if op.ends_with("i32") { (a as u32 as i32) < (b as u32 as i32) } else { a < b };
            let pick_a = if op.starts_with("s_min") { lt } else { !lt && a != b || a == b };
            (if pick_a { a } else { b }, Some(pick_a))
        }
        "s_bfe_u32" | "s_bfe_i32" => {
            let a = src(w, 1, ty)? as u32;
            let ctl = src(w, 2, ty)? as u32;
            let (off, width) = (ctl & 31, (ctl >> 16) & 0x7f);
            let r = if width == 0 {
                0
            } else if op.ends_with("u32") {
                (a >> off) & if width >= 32 { u32::MAX } else { (1 << width) - 1 }
            } else {
                let sh = 32 - width.min(32);
                (((a >> off) << sh) as i32 >> sh) as u32
            };
            (r as u64, Some(r != 0))
        }
        _ => return Err(w.err(i, "scalar instruction not modelled")),
    };
    w.swrite(i, &o[0].clone(), res & mask)?;
    if let Some(s) = scc {
        w.scc = s;
    }
    Ok(())
}

fn valu(w: &mut Wave, i: &SInst) -> Result<(), String> {
    let op = i.op.as_str();
    let o = &i.ops;
    // Compares: into a mask SGPR (or VCC), or into EXEC for `v_cmpx`.
    if let Some(rest) = op.strip_prefix("v_cmp_").or_else(|| op.strip_prefix("v_cmpx_")) {
        let x = op.starts_with("v_cmpx_");
        let (cc, sz) = rest.rsplit_once('_').ok_or_else(|| w.err(i, "bad compare"))?;
        let (first, ty) = match sz {
            "f32" => (usize::from(!x), Ty::F32),
            "f64" => (usize::from(!x), Ty::F64),
            "u64" | "i64" => (usize::from(!x), Ty::B64),
            _ => (usize::from(!x), Ty::B32),
        };
        // The 32-bit form writes VCC implicitly. GFX942's `v_cmpx` writes an SGPR pair (VCC in
        // the 32-bit form) as well as EXEC.
        let also = (x && o.len() == 3).then(|| o[0].clone());
        let first = if also.is_some() { 1 } else { first };
        let (first, dst) = if !x && o.len() == 2 { (0, w.vcc_tok()) } else if x { (first, w.exec_tok()) } else { (first, o[0].clone()) };
        let a = w.vread(i, first, ty)?;
        let b = w.vread(i, first + 1, if cc == "class" { Ty::B32 } else { ty })?;
        let mut bad = false;
        let m = w.mask(|l| {
            let r = match ty {
                Ty::F32 if cc == "class" => {
                    let x = f32of(a[l]);
                    Some(class(b[l] as u32, x.is_nan(), a[l] >> 22 & 1 != 0, x.is_sign_negative(), x == 0.0, x.is_infinite(), x.is_subnormal()))
                }
                Ty::F64 if cc == "class" => {
                    let x = f64of(a[l]);
                    Some(class(b[l] as u32, x.is_nan(), a[l] >> 51 & 1 != 0, x.is_sign_negative(), x == 0.0, x.is_infinite(), x.is_subnormal()))
                }
                Ty::F32 => float_cmp(cc, f32of(a[l]) as f64, f32of(b[l]) as f64),
                Ty::F64 => float_cmp(cc, f64of(a[l]), f64of(b[l])),
                _ => int_cmp(cc, a[l], b[l], sz.starts_with('i'), ty == Ty::B64),
            };
            bad |= r.is_none();
            r.unwrap_or(false)
        });
        if bad {
            return Err(w.err(i, "bad condition"));
        }
        if let Some(d) = also {
            w.swrite(i, &d, m)?;
        }
        return w.swrite(i, &dst, m);
    }
    match op {
        "v_readfirstlane_b32" => {
            let a = w.vread(i, 1, Ty::B32)?;
            let l = if w.exec == 0 { 0 } else { w.exec.trailing_zeros() as usize };
            return w.swrite(i, &o[0].clone(), a[l] & 0xffff_ffff);
        }
        "v_readlane_b32" => {
            let Tok::V(r, 1) = o[1] else { return Err(w.err(i, "bad source")) };
            w.check_v(i, r, 1)?;
            let l = w.sread(i, &o[2], Ty::B32)? as usize % w.lanes;
            return w.swrite(i, &o[0].clone(), u64::from(w.v[r][l]));
        }
        // One lane, whatever EXEC is.
        "v_writelane_b32" => {
            let Tok::V(r, 1) = o[0] else { return Err(w.err(i, "bad destination")) };
            w.check_v(i, r, 1)?;
            let x = w.sread(i, &o[1], Ty::B32)?;
            let l = w.sread(i, &o[2], Ty::B32)? as usize % w.lanes;
            w.v[r][l] = x as u32;
            return Ok(());
        }
        "v_add_co_u32" | "v_sub_co_u32" | "v_add_co_ci_u32" | "v_sub_co_ci_u32" => {
            // d, carry-out (or vcc in the 32-bit form), a, b[, carry-in]
            let ci = op.contains("_ci_");
            let short = (ci && o.len() == 4) || (!ci && o.len() == 3);
            let (dst, cdst, base) = if short { (o[0].clone(), w.vcc_tok(), 1) } else { (o[0].clone(), o[1].clone(), 2) };
            let a = w.vread(i, base, Ty::B32)?;
            let b = w.vread(i, base + 1, Ty::B32)?;
            let cin = if ci { if short { w.vcc } else { w.sread(i, &o[base + 2], Ty::B32)? } } else { 0 };
            let mut res = [0u64; LANES];
            let mut carry = [false; LANES];
            for l in 0..LANES {
                let c = cin >> l & 1;
                let (a, b) = (a[l] & 0xffff_ffff, b[l] & 0xffff_ffff);
                if op.starts_with("v_add") {
                    let r = a + b + c;
                    res[l] = r & 0xffff_ffff;
                    carry[l] = r >> 32 != 0;
                } else {
                    res[l] = a.wrapping_sub(b).wrapping_sub(c) & 0xffff_ffff;
                    carry[l] = b + c > a;
                }
            }
            let m = w.mask(|l| carry[l]);
            w.vwrite(i, &dst, &res, false)?;
            return w.swrite(i, &cdst, m);
        }
        "v_cndmask_b32" => {
            // d, false, true[, mask] (vcc in the 32-bit form)
            let a = w.vread(i, 1, Ty::B32)?;
            let b = w.vread(i, 2, Ty::B32)?;
            let m = if o.len() > 3 { w.sread(i, &o[3], Ty::B32)? } else { w.vcc };
            let r: [u64; LANES] = core::array::from_fn(|l| if m >> l & 1 != 0 { b[l] } else { a[l] });
            return w.vwrite(i, &o[0].clone(), &r, false);
        }
        "v_mad_u64_u32" | "v_mad_i64_i32" => {
            let (Tok::V(d, 2), _) = (o[0].clone(), ()) else { return Err(w.err(i, "bad destination")) };
            // GFX11: the destination may not overlap a source (MADIntraFwdBug). The addend's
            // high dword only reaches the high half of the result, so as `llc` does, that
            // one may overlap when the high half is not used.
            for (k, t) in o[2..].iter().enumerate() {
                if let Tok::V(r, n) = *t
                    && r < d + 2
                    && d < r + if k == 2 { 1 } else { n }
                {
                    return Err(w.err(i, "destination overlaps a source (GFX11 forwarding bug)"));
                }
            }
            let a = w.vread(i, 2, Ty::B32)?;
            let b = w.vread(i, 3, Ty::B32)?;
            // The addend's high dword need not be initialised: read it raw.
            let c: [u64; LANES] = match o[4] {
                Tok::V(r, _) => {
                    w.check_v(i, r, 1)?;
                    core::array::from_fn(|l| w.v[r][l] as u64 | (w.v[r + 1][l] as u64) << 32)
                }
                ref t => [w.sread(i, t, Ty::B64)?; LANES],
            };
            let r: [u64; LANES] = core::array::from_fn(|l| {
                if op == "v_mad_u64_u32" {
                    (a[l] & 0xffff_ffff).wrapping_mul(b[l] & 0xffff_ffff).wrapping_add(c[l])
                } else {
                    ((a[l] as u32 as i32 as i64).wrapping_mul(b[l] as u32 as i32 as i64) as u64).wrapping_add(c[l])
                }
            });
            w.vwrite(i, &o[0].clone(), &r, true)?;
            return w.swrite(i, &o[1].clone(), 0);
        }
        "v_div_scale_f32" | "v_div_scale_f64" => {
            let ty = if op.ends_with("f64") { Ty::F64 } else { Ty::F32 };
            let (x, b, a) = (w.vread(i, 2, ty)?, w.vread(i, 3, ty)?, w.vread(i, 4, ty)?);
            let mut vcc = [false; LANES];
            let r: [u64; LANES] = core::array::from_fn(|l| {
                if ty == Ty::F64 {
                    let (r, v) = div_scale64(f64of(x[l]), f64of(b[l]), f64of(a[l]));
                    vcc[l] = v;
                    r.to_bits()
                } else {
                    let (r, v) = div_scale32(f32of(x[l]), f32of(b[l]), f32of(a[l]));
                    vcc[l] = v;
                    r.to_bits().into()
                }
            });
            let m = w.mask(|l| vcc[l]);
            w.vwrite(i, &o[0].clone(), &r, ty == Ty::F64)?;
            return w.swrite(i, &o[1].clone(), m);
        }
        _ if op.starts_with("v_pk_") => {
            let mut s = [[0u64; LANES]; 3];
            for (k, t) in o[1..].iter().enumerate() {
                if matches!(t, Tok::Int(_) | Tok::Float(_)) {
                    return Err(w.err(i, "a constant in a packed instruction is not modelled"));
                }
                s[k] = w.vread(i, k + 1, Ty::B32)?;
            }
            let mut r = [0u64; LANES];
            for (l, r) in r.iter_mut().enumerate() {
                *r = packed(i, [s[0][l] as u32, s[1][l] as u32, s[2][l] as u32]).ok_or_else(|| w.err(i, "packed instruction not modelled"))?.into();
            }
            return w.vwrite(i, &o[0].clone(), &r, false);
        }
        "v_fma_mixlo_f16" => {
            let Tok::V(d, 1) = o[0] else { return Err(w.err(i, "bad destination")) };
            let (a, b, c) = (w.vread(i, 1, Ty::F32)?, w.vread(i, 2, Ty::F32)?, w.vread(i, 3, Ty::F32)?);
            // The high half stays.
            let r: [u64; LANES] = core::array::from_fn(|l| u64::from(w.v[d][l] & 0xffff_0000 | u32::from(mixlo(i, [a[l] as u32, b[l] as u32, c[l] as u32]))));
            return w.vwrite(i, &o[0].clone(), &r, false);
        }
        _ => {}
    }
    // Plain operations: d, sources...
    let named = |t: &str| match t {
        "f32" => Ty::F32,
        "f64" => Ty::F64,
        "b64" | "i64" | "u64" => Ty::B64,
        _ => Ty::B32,
    };
    let ty = named(op.rsplit('_').next().unwrap_or(""));
    let to = match op.strip_prefix("v_cvt_") {
        Some(t) => named(t.split('_').next().unwrap_or("")),
        None => ty,
    };
    let wide = matches!(to, Ty::B64 | Ty::F64);
    let n = o.len() - 1;
    let mut srcs = Vec::new();
    for k in 0..n {
        // 64-bit shifts take a 32-bit amount first, and `v_ldexp` one second.
        let int = k == 0 && (op.contains("lshlrev") || op.contains("lshrrev") || op.contains("ashrrev")) || k == 1 && op.contains("ldexp");
        srcs.push(w.vread(i, k + 1, if int { Ty::B32 } else { ty })?);
    }
    let s = |k: usize, l: usize| srcs[k][l];
    let mut r = [0u64; LANES];
    for (l, out) in r.iter_mut().enumerate() {
        let a32 = || s(0, l) as u32;
        let b32 = || s(1, l) as u32;
        *out = match op {
            "v_mov_b32" => s(0, l),
            "v_add_nc_u32" => a32().wrapping_add(b32()) as u64,
            "v_sub_nc_u32" => a32().wrapping_sub(b32()) as u64,
            "v_subrev_nc_u32" => b32().wrapping_sub(a32()) as u64,
            "v_mul_lo_u32" => a32().wrapping_mul(b32()) as u64,
            "v_mul_hi_i32" => ((i64::from(a32() as i32) * i64::from(b32() as i32)) >> 32) as u32 as u64,
            "v_alignbit_b32" => (((s(0, l) & 0xffff_ffff) << 32 | s(1, l) & 0xffff_ffff) >> (s(2, l) & 31)) as u32 as u64,
            "v_perm_b32" => perm(a32(), b32(), s(2, l) as u32) as u64,
            "v_bfrev_b32" => a32().reverse_bits() as u64,
            "v_bcnt_u32_b32" => (a32().count_ones() + b32()) as u64,
            "v_clz_i32_u32" => if a32() == 0 { 0xffff_ffff } else { a32().leading_zeros() as u64 },
            "v_ctz_i32_b32" => if a32() == 0 { 0xffff_ffff } else { a32().trailing_zeros() as u64 },
            "v_ldexp_f32" => ((f64::from(f32of(s(0, l))) * pow2((b32() as i32).clamp(-400, 400))) as f32).to_bits() as u64,
            "v_ldexp_f64" => ldexp64(f64of(s(0, l)), b32() as i32).to_bits(),
            "v_div_fmas_f32" => div_fmas32(f32of(s(0, l)), f32of(s(1, l)), f32of(s(2, l)), w.vcc >> l & 1 != 0).to_bits() as u64,
            "v_div_fmas_f64" => div_fmas64(f64of(s(0, l)), f64of(s(1, l)), f64of(s(2, l)), w.vcc >> l & 1 != 0).to_bits(),
            "v_div_fixup_f32" => (div_fixup(f32of(s(0, l)).into(), f32of(s(1, l)).into(), f32of(s(2, l)).into()) as f32).to_bits() as u64,
            "v_div_fixup_f64" => div_fixup(f64of(s(0, l)), f64of(s(1, l)), f64of(s(2, l))).to_bits(),
            "v_cvt_f32_f16" => (f16_val(a32() as u16) as f32).to_bits() as u64,
            "v_cvt_f32_f64" => (f64of(s(0, l)) as f32).to_bits() as u64,
            "v_cvt_f64_f32" => f64::from(f32of(s(0, l))).to_bits(),
            "v_cvt_f64_u32" => f64::from(a32()).to_bits(),
            "v_cvt_f64_i32" => f64::from(a32() as i32).to_bits(),
            "v_cvt_u32_f64" => (f64of(s(0, l)) as u32) as u64,
            "v_cvt_i32_f64" => (f64of(s(0, l)) as i32) as u32 as u64,
            "v_mul_hi_u32" => ((a32() as u64 * b32() as u64) >> 32) & 0xffff_ffff,
            "v_and_b32" => (a32() & b32()) as u64,
            "v_or_b32" => (a32() | b32()) as u64,
            "v_xor_b32" => (a32() ^ b32()) as u64,
            "v_bfi_b32" => ((a32() & b32()) | (!a32() & s(2, l) as u32)) as u64,
            "v_not_b32" => !a32() as u64,
            "v_lshlrev_b32" => (b32() << (a32() & 31)) as u64,
            "v_lshrrev_b32" => (b32() >> (a32() & 31)) as u64,
            "v_ashrrev_i32" => (b32() as i32 >> (a32() & 31)) as u32 as u64,
            "v_lshlrev_b64" => s(1, l) << (a32() & 63),
            "v_lshrrev_b64" => s(1, l) >> (a32() & 63),
            "v_ashrrev_i64" => (s(1, l) as i64 >> (a32() & 63)) as u64,
            "v_min_i32" => (a32() as i32).min(b32() as i32) as u32 as u64,
            "v_max_i32" => (a32() as i32).max(b32() as i32) as u32 as u64,
            "v_min_u32" => a32().min(b32()) as u64,
            "v_max_u32" => a32().max(b32()) as u64,
            "v_add3_u32" => a32().wrapping_add(b32()).wrapping_add(s(2, l) as u32) as u64,
            "v_mad_u32_u24" => ((a32() & 0xff_ffff) * (b32() & 0xff_ffff)).wrapping_add(s(2, l) as u32) as u64,
            "v_bfe_u32" | "v_bfe_i32" => {
                let (off, width) = (b32() & 31, s(2, l) as u32 & 31);
                if width == 0 {
                    0
                } else if op == "v_bfe_u32" {
                    ((a32() >> off) & ((1u32 << width) - 1)) as u64
                } else {
                    let sh = 32 - width;
                    ((((a32() >> off) << sh) as i32) >> sh) as u32 as u64
                }
            }
            "v_mbcnt_lo_u32_b32" => ((a32() & ((1u64 << l) - 1) as u32).count_ones() + b32()) as u64,
            "v_mbcnt_hi_u32_b32" => ((a32() & ((1u64 << l.saturating_sub(32)) - 1) as u32 & if l >= 32 { u32::MAX } else { 0 }).count_ones() + b32()) as u64,
            "v_add_f32" => (f32of(s(0, l)) + f32of(s(1, l))).to_bits() as u64,
            "v_sub_f32" => (f32of(s(0, l)) - f32of(s(1, l))).to_bits() as u64,
            "v_subrev_f32" => (f32of(s(1, l)) - f32of(s(0, l))).to_bits() as u64,
            "v_mul_f32" => (f32of(s(0, l)) * f32of(s(1, l))).to_bits() as u64,
            "v_min_f32" | "v_max_f32" => (minmax(op == "v_max_f32", f32of(s(0, l)).into(), f32of(s(1, l)).into()) as f32).to_bits() as u64,
            "v_fma_f32" => f32of(s(0, l)).mul_add(f32of(s(1, l)), f32of(s(2, l))).to_bits() as u64,
            "v_add_f64" => (f64of(s(0, l)) + f64of(s(1, l))).to_bits(),
            "v_mul_f64" => (f64of(s(0, l)) * f64of(s(1, l))).to_bits(),
            "v_fma_f64" => f64of(s(0, l)).mul_add(f64of(s(1, l)), f64of(s(2, l))).to_bits(),
            "v_min_f64" | "v_max_f64" => minmax(op == "v_max_f64", f64of(s(0, l)), f64of(s(1, l))).to_bits(),
            "v_cvt_f32_u32" => (a32() as f32).to_bits() as u64,
            "v_cvt_f32_i32" => (a32() as i32 as f32).to_bits() as u64,
            "v_cvt_u32_f32" => (f32of(s(0, l)) as u32) as u64,
            "v_cvt_i32_f32" => (f32of(s(0, l)) as i32) as u32 as u64,
            _ if ty == Ty::F64 => unary64(op, f64of(s(0, l))).ok_or_else(|| w.err(i, "vector instruction not modelled"))?.to_bits(),
            _ => unary32(op, f32of(s(0, l))).ok_or_else(|| w.err(i, "vector instruction not modelled"))?.to_bits() as u64,
        };
    }
    w.vwrite(i, &o[0].clone(), &r, wide)
}

/// Runs kernel `name` of a compiled module over `groups` groups of `size` threads.
pub fn run(l: &crate::Lowered, name: &str, args: &[Arg], groups: [u32; 3], size: [u32; 3], mem: &mut Memory) -> Result<(), String> {
    let k = l.object.kernels.iter().find(|k| k.meta.name == name).ok_or("no such kernel")?;
    let prog = program(l, name)?;
    if let Some(d) = &prog.data
        && !mem.bufs.iter().any(|b| b.0 == d.0)
    {
        mem.bufs.push(d.clone());
    }
    let job = super::jobs::before(l, name, args, groups, size, mem);
    Dispatch { prog: &prog, kd: k.descriptor, meta: &k.meta, args, groups, size }.run(mem)?;
    super::jobs::after(job, args, mem)
}

/// Where a code object is loaded.
const LOADED: u64 = 0x7f00_0000_0000;

/// Address and bytes of section `name` of an ELF file.
fn section<'e>(elf: &'e [u8], name: &str) -> Option<(u64, &'e [u8])> {
    let int = |at: usize, n: usize| get_bytes(&elf[at..at + n]) as u64;
    let (shoff, count, strings) = (int(40, 8) as usize, int(60, 2) as usize, int(62, 2) as usize);
    let header = |k: usize| shoff + 64 * k;
    let names = int(header(strings) + 24, 8) as usize;
    (0..count).map(header).find_map(|h| {
        let at = names + int(h, 4) as usize;
        let found = elf[at..].strip_prefix(name.as_bytes())?.first() == Some(&0);
        let (addr, offset, size) = (int(h + 16, 8), int(h + 24, 8) as usize, int(h + 32, 8) as usize);
        found.then(|| (addr, &elf[offset..offset + size]))
    })
}

/// The generation a module is compiled for.
pub fn arch_of(l: &crate::Lowered) -> Arch {
    if l.proc.starts_with("gfx12") {
        Arch::Gfx12
    } else if l.proc.starts_with("gfx9") {
        Arch::Gfx942
    } else {
        Arch::Gfx11
    }
}

/// The kernel's code as the simulator reads it: LLVM's disassembly of our code object when
/// `OBSIDIAN_LLVM_BIN` is set, otherwise our listing. The constant data, and the distances to
/// it from the code, are those in the finished file.
pub fn program(l: &crate::Lowered, name: &str) -> Result<Program, String> {
    let bytes = obsidian_hsaco::write(&l.object).map_err(|e| format!("{e:?}"))?;
    let mut prog = if let Ok(bin) = std::env::var("OBSIDIAN_LLVM_BIN") {
        static NEXT: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
        let k = NEXT.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("obsidian-amdgpu-sim-{}-{k}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("k.hsaco");
        std::fs::write(&path, &bytes).unwrap();
        let out = std::process::Command::new(format!("{bin}/llvm-objdump"))
            .args(["-d", &format!("--mcpu={}", l.proc), "-j", ".text"])
            .arg(&path)
            .output()
            .map_err(|e| e.to_string())?;
        std::fs::remove_dir_all(&dir).unwrap();
        if !out.status.success() {
            return Err(String::from_utf8_lossy(&out.stderr).into_owned());
        }
        Program::from_objdump(arch_of(l), &String::from_utf8_lossy(&out.stdout), name)?
    } else {
        Program::from_asm(arch_of(l), &l.asm, name)?
    };
    if l.object.data.is_empty() {
        return Ok(prog);
    }
    let (rodata, constants) = section(&bytes, ".rodata").ok_or("no .rodata")?;
    let first = 64 * l.object.kernels.len();
    prog.data = Some((LOADED + rodata + first as u64, constants[first..].to_vec()));
    let (text, code) = section(&bytes, ".text").ok_or("no .text")?;
    let k = l.object.kernels.iter().find(|k| k.meta.name == name).ok_or("no such kernel")?;
    // Each `s_getpc_b64` has two: the low half of a distance, and the high one.
    let fixups: Vec<_> = l.object.fixups.iter().filter(|x| (k.entry..k.entry + k.code_size).contains(&x.at)).collect();
    let mut pairs = fixups.chunks(2);
    let mut halves = [].iter();
    for i in prog.insts.iter_mut() {
        if i.op == "s_getpc_b64" {
            let pair = pairs.next().ok_or("a program counter nothing is added to")?;
            i.next = LOADED + text + u64::from(pair[0].pc);
            halves = pair.iter();
        }
        // (In LLVM's disassembly the literals are there already.)
        for t in i.ops.iter_mut().filter(|t| **t == Tok::Int(RELOCATED)) {
            let at = halves.next().ok_or("a symbol without a fixup")?.at as usize;
            *t = Tok::Int(get_bytes(&code[at..at + 4]) as i64);
        }
    }
    Ok(prog)
}
