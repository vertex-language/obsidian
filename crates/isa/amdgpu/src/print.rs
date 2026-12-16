//! LLVM assembly syntax for [`Inst`]: what `llvm-objdump -d` prints and `llvm-mc` reads.

use core::fmt::{self, Write};

use crate::inst::{is_mix, Inst};
use crate::op::{Arch, Fmt, OpDesc};
use crate::operand::{code, Operand};

/// GFX12 scopes by number; the first is not printed.
pub(crate) const SCOPES: &[&str] = &["SCOPE_CU", "SCOPE_SE", "SCOPE_DEV", "SCOPE_SYS"];
/// GFX12 temporal hints by number, after `TH_LOAD_`, `TH_STORE_` and `TH_ATOMIC_`. 0 is not
/// printed, and 3 is `BYPASS` in loads and stores of system scope.
pub(crate) const LOAD_HINTS: &[&str] = &["RT", "NT", "HT", "LU", "NT_RT", "RT_NT", "NT_HT"];
pub(crate) const STORE_HINTS: &[&str] = &["RT", "NT", "HT", "RT_WB", "NT_RT", "RT_NT", "NT_HT", "NT_WB"];
pub(crate) const ATOMIC_HINTS: &[&str] = &["RT", "RETURN", "NT", "NT_RETURN", "CASCADE_RT", "CASCADE_RT", "CASCADE_NT", "CASCADE_NT"];
/// The fields of `s_wait_alu`'s immediate: name, first bit, width.
pub(crate) const WAIT_ALU_FIELDS: &[(&str, u32, u32)] =
    &[("hold_cnt", 7, 1), ("sa_sdst", 0, 1), ("va_vdst", 12, 4), ("va_sdst", 9, 3), ("va_ssrc", 8, 1), ("va_vcc", 1, 1), ("vm_vsrc", 2, 3)];

impl fmt::Display for Inst {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let d = self.op.desc();
        let m = &self.m;
        f.write_str(d.name)?;
        if d.fmt.has_e64() {
            match self.e64 {
                true if !d.has(OpDesc::NOSUF64) => f.write_str("_e64")?,
                false if !d.has(OpDesc::NOSUF) => f.write_str("_e32")?,
                _ => {}
            }
        }
        let wide = d.name.contains("f64");
        let arch = self.op.arch();
        let n = self.num_ops();
        let ndst = self.num_dsts();
        // Source modifiers print on the operand in VOP3 forms; VOP3P has neg_lo / neg_hi.
        // `v_fma_mix*` print theirs on the operand too, with `abs` in the `neg_hi` field.
        let mix = is_mix(d.name);
        let src_mods = matches!(d.fmt, Fmt::Vop3 | Fmt::Vop3b) || (d.fmt.has_e64() && self.e64) || mix;
        for (i, op) in self.ops[..n].iter().enumerate() {
            f.write_str(if i == 0 { " " } else { ", " })?;
            let s = i.wrapping_sub(ndst);
            let abs_bits = if mix { m.neg_hi } else { m.abs };
            let (neg, abs) = if src_mods && i >= ndst && s < 3 {
                (m.neg >> s & 1 != 0, abs_bits >> s & 1 != 0)
            } else {
                (false, false)
            };
            // A bare `-` would read as part of a constant.
            let call = neg && !abs && matches!(*op, Operand::Lit(_) | Operand::Const(128..=248));
            if call {
                f.write_str("neg(")?;
            } else if neg {
                f.write_char('-')?;
            }
            if abs {
                f.write_char('|')?;
            }
            match *op {
                Operand::Const(c) if i == 1 && d.name.starts_with("s_sendmsg_rtn") => fmt_message(f, c, RTN_MESSAGES)?,
                _ => fmt_operand_for(f, *op, wide, arch)?,
            }
            if abs {
                f.write_char('|')?;
            }
            if call {
                f.write_char(')')?;
            }
        }
        match d.fmt {
            Fmt::Sopp | Fmt::Sopk => {
                if d.name == "s_waitcnt" && arch.is_gfx9() {
                    return fmt_waitcnt_gfx9(f, m.simm);
                }
                if d.name == "s_waitcnt" {
                    return fmt_waitcnt(f, m.simm);
                }
                if d.name == "s_wait_alu" {
                    return fmt_wait_alu(f, m.simm);
                }
                if d.name.starts_with("s_sendmsg") {
                    f.write_char(' ')?;
                    return fmt_message(f, m.simm, MESSAGES);
                }
                let has_imm = d.fmt == Fmt::Sopk || !(no_imm(d.name) || (d.name == "s_endpgm" && m.simm == 0));
                if has_imm {
                    f.write_str(if n > 0 { ", " } else { " " })?;
                    // As LLVM prints them: small ones in decimal, for most instructions.
                    let count = d.name.starts_with("s_wait_") && d.name.contains("cnt");
                    if count || d.has(OpDesc::HEXIMM) && (m.simm > 64 || d.has(OpDesc::HEX0) || d.fmt == Fmt::Sopk || d.name == "s_wait_event" && m.simm != 0) {
                        write!(f, "0x{:x}", m.simm)?;
                    } else if d.name == "s_barrier_wait" {
                        write!(f, "{}", m.simm as i16)?;
                    } else if d.name.starts_with("s_branch") || d.name.starts_with("s_cbranch") {
                        write!(f, "{}", m.simm as i16 as i32 & 0xffff)?;
                    } else {
                        write!(f, "{}", m.simm)?;
                    }
                }
            }
            Fmt::Smem => {
                if n == 2 && arch.is_gfx9() && m.offset < 0 {
                    write!(f, ", -0x{:x}", -m.offset)?;
                } else if n == 2 {
                    write!(f, ", 0x{:x}", m.offset)?;
                } else if m.offset != 0 || (n == 3 && self.op.arch() == Arch::Gfx12) {
                    write!(f, " offset:0x{:x}", m.offset)?;
                }
                fmt_cache(f, self)?;
            }
            Fmt::Vop1 | Fmt::Vop2 | Fmt::Vopc | Fmt::Vop3 | Fmt::Vop3b => {
                if m.op_sel != 0 && d.name.starts_with("v_permlane") {
                    // `op_sel:[fi, bound_ctrl]` in source bits 0 and 1.
                    write!(f, " op_sel:[{},{}]", m.op_sel & 1, m.op_sel >> 1 & 1)?;
                } else if m.op_sel != 0 {
                    let k = (n - ndst).min(3);
                    f.write_str(" op_sel:[")?;
                    for i in 0..k {
                        write!(f, "{}{}", if i > 0 { "," } else { "" }, m.op_sel >> i & 1)?;
                    }
                    write!(f, ",{}]", m.op_sel >> 3 & 1)?;
                }
                if m.clamp {
                    f.write_str(" clamp")?;
                }
                match m.omod {
                    1 => f.write_str(" mul:2")?,
                    2 => f.write_str(" mul:4")?,
                    3 => f.write_str(" div:2")?,
                    _ => {}
                }
            }
            Fmt::Vop3p => {
                let k = (n - 1).min(3);
                let default_hi = if is_mix(d.name) { 0 } else { 7 };
                let hi = m.op_sel_hi.unwrap_or(default_hi);
                let mask = (1u8 << k) - 1;
                fmt_bits(f, "op_sel", m.op_sel, k, m.op_sel & mask != 0)?;
                fmt_bits(f, "op_sel_hi", hi, k, hi & mask != default_hi & mask)?;
                fmt_bits(f, "neg_lo", m.neg, k, !mix && m.neg & mask != 0)?;
                fmt_bits(f, "neg_hi", m.neg_hi, k, !mix && m.neg_hi & mask != 0)?;
                if m.clamp {
                    f.write_str(" clamp")?;
                }
            }
            Fmt::Ds => {
                let two = if arch.is_gfx9() { d.name.contains("read2") || d.name.contains("write2") || d.name.contains("xchg2") } else { d.name.contains("2addr") };
                if two {
                    if m.offset != 0 {
                        write!(f, " offset0:{}", m.offset)?;
                    }
                    if m.offset1 != 0 {
                        write!(f, " offset1:{}", m.offset1)?;
                    }
                } else if m.offset != 0 {
                    write!(f, " offset:{}", m.offset)?;
                }
                if m.gds {
                    f.write_str(" gds")?;
                }
            }
            Fmt::Flat | Fmt::Global | Fmt::Scratch => {
                if m.offset != 0 {
                    write!(f, " offset:{}", m.offset)?;
                }
                fmt_cache(f, self)?;
            }
            Fmt::Mubuf if arch.is_gfx9() => fmt_cache(f, self)?,
            Fmt::Sop1 | Fmt::Sop2 | Fmt::Sopc | Fmt::Mubuf => {}
        }
        Ok(())
    }
}

/// SOPP instructions that never print an immediate.
fn no_imm(name: &str) -> bool {
    matches!(name, "s_barrier" | "s_barrier_leave" | "s_code_end" | "s_icache_inv" | "s_wakeup" | "s_ttracedata" | "s_endpgm_saved"
        | "s_endpgm_ordered_ps_done" | "s_wait_idle")
}

/// GFX11 message names, by number.
const MESSAGES: &[(u16, &str)] = &[(1, "MSG_INTERRUPT"), (2, "MSG_HS_TESSFACTOR"), (3, "MSG_DEALLOC_VGPRS")];
const RTN_MESSAGES: &[(u16, &str)] = &[
    (128, "MSG_RTN_GET_DOORBELL"),
    (129, "MSG_RTN_GET_DDID"),
    (130, "MSG_RTN_GET_TMA"),
    (131, "MSG_RTN_GET_REALTIME"),
    (132, "MSG_RTN_SAVE_WAVE"),
    (133, "MSG_RTN_GET_TBA"),
];

fn fmt_message(f: &mut fmt::Formatter<'_>, n: u16, names: &[(u16, &str)]) -> fmt::Result {
    match names.iter().find(|x| x.0 == n) {
        Some((_, name)) => write!(f, "sendmsg({name})"),
        None if n < 256 => write!(f, "sendmsg({n}, 0, 0)"),
        None => write!(f, "{n}"),
    }
}

fn fmt_cache(f: &mut fmt::Formatter<'_>, inst: &Inst) -> fmt::Result {
    let m = &inst.m;
    if inst.op.arch() == Arch::Gfx12 {
        let name = inst.op.name();
        let (kind, hints) = if name.contains("_atomic_") {
            ("ATOMIC", ATOMIC_HINTS)
        } else if name.contains("_store_") {
            ("STORE", STORE_HINTS)
        } else {
            ("LOAD", LOAD_HINTS)
        };
        let th = match m.th {
            3 if m.scope == 3 && kind != "ATOMIC" => Some(&"BYPASS"),
            n => hints.get(usize::from(n)),
        };
        match th {
            _ if m.th == 0 => {}
            Some(th) => write!(f, " th:TH_{kind}_{th}")?,
            None => write!(f, " th:0x{:x}", m.th)?,
        }
        if m.scope != 0 {
            write!(f, " scope:{}", SCOPES[usize::from(m.scope & 3)])?;
        }
        return Ok(());
    }
    if inst.op.arch().is_gfx9() && inst.op.fmt() != Fmt::Smem {
        // `sc0`, `nt` and `sc1` are kept in `glc`, `slc` and `dlc`.
        for (on, name) in [(m.glc, " sc0"), (m.slc, " nt"), (m.dlc, " sc1")] {
            if on {
                f.write_str(name)?;
            }
        }
        return Ok(());
    }
    if m.glc {
        f.write_str(" glc")?;
    }
    if m.slc {
        f.write_str(" slc")?;
    }
    if m.dlc {
        f.write_str(" dlc")?;
    }
    Ok(())
}

fn fmt_bits(f: &mut fmt::Formatter<'_>, name: &str, bits: u8, k: usize, show: bool) -> fmt::Result {
    if !show {
        return Ok(());
    }
    write!(f, " {name}:[")?;
    for i in 0..k {
        write!(f, "{}{}", if i > 0 { "," } else { "" }, bits >> i & 1)?;
    }
    f.write_char(']')
}

/// GFX11 `s_waitcnt`: `expcnt` bits 2:0, `lgkmcnt` 9:4, `vmcnt` 15:10. Counters at their
/// maximum (no wait) are left out.
fn fmt_waitcnt(f: &mut fmt::Formatter<'_>, simm: u16) -> fmt::Result {
    let (vm, exp, lgkm) = (simm >> 10 & 0x3f, simm & 7, simm >> 4 & 0x3f);
    let mut sep = " ";
    for (name, v, max) in [("vmcnt", vm, 0x3f), ("expcnt", exp, 7), ("lgkmcnt", lgkm, 0x3f)] {
        if v != max {
            write!(f, "{sep}{name}({v})")?;
            sep = " ";
        }
    }
    Ok(())
}

/// GFX9 `s_waitcnt`: `vmcnt` bits 3:0 and 15:14, `expcnt` 6:4, `lgkmcnt` 11:8. Counters at
/// their maximum are left out, unless all are.
fn fmt_waitcnt_gfx9(f: &mut fmt::Formatter<'_>, simm: u16) -> fmt::Result {
    let (vm, exp, lgkm) = (simm & 0xf | (simm >> 14 & 3) << 4, simm >> 4 & 7, simm >> 8 & 0xf);
    let all = vm == 0x3f && exp == 7 && lgkm == 0xf;
    for (name, v, max) in [("vmcnt", vm, 0x3f), ("expcnt", exp, 7), ("lgkmcnt", lgkm, 0xf)] {
        if v != max || all {
            write!(f, " {name}({v})")?;
        }
    }
    Ok(())
}

/// GFX12 `s_wait_alu`, as LLVM prints it: the fields that wait, or a number when the unused
/// bits are set.
fn fmt_wait_alu(f: &mut fmt::Formatter<'_>, simm: u16) -> fmt::Result {
    let all = WAIT_ALU_FIELDS.iter().fold(0u16, |v, x| v | ((1 << x.2) - 1) << x.1);
    if simm & !all != 0 {
        return write!(f, " 0x{simm:x}");
    }
    for &(name, at, width) in WAIT_ALU_FIELDS {
        let max = (1 << width) - 1;
        if simm >> at & max != max || simm == all {
            write!(f, " depctr_{name}({})", simm >> at & max)?;
        }
    }
    Ok(())
}

/// One operand, without source modifiers. `wide`: the instruction works on `f64`, which
/// spells 1/(2π) with more digits.
pub fn fmt_operand(f: &mut impl Write, op: Operand, wide: bool) -> fmt::Result {
    fmt_operand_for(f, op, wide, Arch::Gfx11)
}

/// [`fmt_operand`] with the register names of `arch`.
pub fn fmt_operand_for(f: &mut impl Write, op: Operand, wide: bool, arch: Arch) -> fmt::Result {
    match op {
        Operand::None => Ok(()),
        Operand::Off => f.write_str("off"),
        Operand::Lit(v) => write!(f, "0x{v:x}"),
        Operand::Const(c) => match c {
            128..=192 => write!(f, "{}", c - 128),
            193..=208 => write!(f, "-{}", c - 192),
            240..=247 => f.write_str(["0.5", "-0.5", "1.0", "-1.0", "2.0", "-2.0", "4.0", "-4.0"][usize::from(c - 240)]),
            code::INV_2PI => f.write_str(if wide { "0.15915494309189532" } else { "0.15915494" }),
            _ => write!(f, "<const {c}>"),
        },
        Operand::Reg { code: c, count } if arch.is_gfx9() => fmt_reg_gfx9(f, c, count),
        Operand::Reg { code: c, count } => fmt_reg(f, c, count),
    }
}

/// GFX9 calls codes 102–105 `flat_scratch` and `xnack_mask`, and 251 and 252 `src_vccz` and
/// `src_execz`.
fn fmt_reg_gfx9(f: &mut impl Write, c: u16, count: u8) -> fmt::Result {
    let pair = |f: &mut dyn Write, name: &str, half: &str| {
        if count == 2 { f.write_str(name) } else { write!(f, "{name}_{half}") }
    };
    match c {
        102 => pair(f, "flat_scratch", "lo"),
        103 => f.write_str("flat_scratch_hi"),
        104 => pair(f, "xnack_mask", "lo"),
        105 => f.write_str("xnack_mask_hi"),
        251 => f.write_str("src_vccz"),
        252 => f.write_str("src_execz"),
        _ => fmt_reg(f, c, count),
    }
}

fn fmt_reg(f: &mut impl Write, c: u16, count: u8) -> fmt::Result {
    let range = |f: &mut dyn Write, p: &str, n: u16| {
        if count <= 1 { write!(f, "{p}{n}") } else { write!(f, "{p}[{n}:{}]", n + u16::from(count) - 1) }
    };
    match c {
        0..=code::SGPR_MAX => range(f, "s", c),
        code::VCC_LO => f.write_str(if count == 2 { "vcc" } else { "vcc_lo" }),
        code::VCC_HI => f.write_str("vcc_hi"),
        code::TTMP0..=code::TTMP15 => range(f, "ttmp", c - code::TTMP0),
        code::NULL => f.write_str("null"),
        code::M0 => f.write_str("m0"),
        code::EXEC_LO => f.write_str(if count == 2 { "exec" } else { "exec_lo" }),
        code::EXEC_HI => f.write_str("exec_hi"),
        code::SHARED_BASE => f.write_str("src_shared_base"),
        code::SHARED_LIMIT => f.write_str("src_shared_limit"),
        code::PRIVATE_BASE => f.write_str("src_private_base"),
        code::PRIVATE_LIMIT => f.write_str("src_private_limit"),
        code::POPS_EXITING_WAVE_ID => f.write_str("src_pops_exiting_wave_id"),
        code::SCC => f.write_str("src_scc"),
        code::LDS_DIRECT => f.write_str("src_lds_direct"),
        code::VGPR0.. => range(f, "v", c - code::VGPR0),
        _ => write!(f, "<reg {c}>"),
    }
}
