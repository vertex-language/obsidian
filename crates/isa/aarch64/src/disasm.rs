//! `#![no_std]` AArch64 (`A64`) textual disassembler (`disassemble_word`).
//!
//! Decodes 32-bit Little-Endian `A64` instruction words into human-readable GAS assembly syntax
//! for `.s` textual output (`compile_module_to_asm`).

use alloc::format;
use alloc::string::{String, ToString};

fn reg_x(id: u32) -> &'static str {
    const X: [&str; 32] = [
        "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13",
        "x14", "x15", "x16", "x17", "x18", "x19", "x20", "x21", "x22", "x23", "x24", "x25", "x26",
        "x27", "x28", "x29", "x30", "xzr",
    ];
    X[(id & 31) as usize]
}

fn reg_x_sp(id: u32) -> &'static str {
    if (id & 31) == 31 {
        "sp"
    } else {
        reg_x(id)
    }
}

fn reg_w(id: u32) -> &'static str {
    const W: [&str; 32] = [
        "w0", "w1", "w2", "w3", "w4", "w5", "w6", "w7", "w8", "w9", "w10", "w11", "w12", "w13",
        "w14", "w15", "w16", "w17", "w18", "w19", "w20", "w21", "w22", "w23", "w24", "w25", "w26",
        "w27", "w28", "w29", "w30", "wzr",
    ];
    W[(id & 31) as usize]
}

fn reg_w_sp(id: u32) -> &'static str {
    if (id & 31) == 31 {
        "wsp"
    } else {
        reg_w(id)
    }
}

fn reg_g(sf: u32, id: u32) -> &'static str {
    if sf != 0 {
        reg_x(id)
    } else {
        reg_w(id)
    }
}

fn reg_g_sp(sf: u32, id: u32) -> &'static str {
    if sf != 0 {
        reg_x_sp(id)
    } else {
        reg_w_sp(id)
    }
}

fn cond_name(c: u32) -> &'static str {
    const CC: [&str; 16] = [
        "eq", "ne", "cs", "cc", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le", "al",
        "nv",
    ];
    CC[(c & 15) as usize]
}

fn sign_ext(val: u32, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((val as i64) << shift) >> shift
}

/// Disassembles a single 32-bit Little-Endian `A64` word at byte address `pc`.
/// If `reloc_sym` is `Some(name)`, branch / `adrp` / `add :lo12:` operands display `name`.
pub fn disassemble_word(w: u32, pc: u32, reloc_sym: Option<&str>) -> String {
    // Exact fixed encodings:
    match w {
        0xD503_201F => return String::from("nop"),
        0xD503_203F => return String::from("yield"),
        0xD503_3F5F => return String::from("clrex"),
        0xD503_3BBF => return String::from("dmb ish"),
        0xD503_39BF => return String::from("dmb ishld"),
        0xD503_3FDF => return String::from("isb"),
        0xD503_3F9F => return String::from("dsb sy"),
        0xD65F_03C0 => return String::from("ret"),
        _ => {}
    }

    let rd = w & 31;
    let rn = (w >> 5) & 31;
    let rm = (w >> 16) & 31;
    let sf = (w >> 31) & 1;

    // RET / BR / BLR:
    if (w & 0xFFFF_FC1F) == 0xD65F_0000 {
        return format!("ret {}", reg_x(rn));
    }
    if (w & 0xFFFF_FC1F) == 0xD61F_0000 {
        return format!("br {}", reg_x(rn));
    }
    if (w & 0xFFFF_FC1F) == 0xD63F_0000 {
        return format!("blr {}", reg_x(rn));
    }
    // SVC / BRK:
    if (w & 0xFFE0_001F) == 0xD400_0001 {
        return format!("svc #{}", (w >> 5) & 0xFFFF);
    }
    if (w & 0xFFE0_001F) == 0xD420_0000 {
        return format!("brk #{}", (w >> 5) & 0xFFFF);
    }
    // MRS / MSR common sysregs:
    if (w & 0xFFFF_FFE0) == 0xD53B_D040 {
        return format!("mrs {}, tpidr_el0", reg_x(rd));
    }
    if (w & 0xFFFF_FFE0) == 0xD53B_E040 {
        return format!("mrs {}, cntvct_el0", reg_x(rd));
    }
    if (w & 0xFFFF_FFE0) == 0xD53B_E000 {
        return format!("mrs {}, cntfrq_el0", reg_x(rd));
    }

    // B / BL:
    if (w & 0xFC00_0000) == 0x1400_0000 {
        if let Some(sym) = reloc_sym {
            return format!("b {sym}");
        }
        let target = (pc as i64) + sign_ext(w & 0x03FF_FFFF, 26) * 4;
        return format!("b 0x{:x}", target as u64);
    }
    if (w & 0xFC00_0000) == 0x9400_0000 {
        if let Some(sym) = reloc_sym {
            return format!("bl {sym}");
        }
        let target = (pc as i64) + sign_ext(w & 0x03FF_FFFF, 26) * 4;
        return format!("bl 0x{:x}", target as u64);
    }
    // B.cond:
    if (w & 0xFF00_0010) == 0x5400_0000 {
        let cc = cond_name(w & 0xF);
        let target = (pc as i64) + sign_ext((w >> 5) & 0x7_FFFF, 19) * 4;
        return format!("b.{cc} 0x{:x}", target as u64);
    }
    // CBZ / CBNZ:
    if (w & 0x7E00_0000) == 0x3400_0000 {
        let op = if ((w >> 24) & 1) != 0 { "cbnz" } else { "cbz" };
        let target = (pc as i64) + sign_ext((w >> 5) & 0x7_FFFF, 19) * 4;
        return format!("{op} {}, 0x{:x}", reg_g(sf, rd), target as u64);
    }
    // ADRP:
    if (w & 0x9F00_0000) == 0x9000_0000 {
        if let Some(sym) = reloc_sym {
            return format!("adrp {}, {sym}", reg_x(rd));
        }
        let immlo = (w >> 29) & 3;
        let immhi = (w >> 5) & 0x7_FFFF;
        let imm = sign_ext((immhi << 2) | immlo, 21) << 12;
        return format!("adrp {}, #{}", reg_x(rd), imm);
    }
    // MOVZ / MOVK / MOVN:
    if (w & 0x1F80_0000) == 0x1280_0000 {
        let opc = (w >> 29) & 3;
        let hw = (w >> 21) & 3;
        let imm16 = (w >> 5) & 0xFFFF;
        let mnem = match opc {
            0 => "movn",
            2 => "movz",
            3 => "movk",
            _ => return format!(".inst 0x{w:08x}"),
        };
        if hw == 0 {
            return format!("{mnem} {}, #0x{:x}", reg_g(sf, rd), imm16);
        }
        return format!("{mnem} {}, #0x{:x}, lsl #{}", reg_g(sf, rd), imm16, hw * 16);
    }
    // ADD / ADDS / SUB / SUBS (immediate):
    if (w & 0x1F00_0000) == 0x1100_0000 {
        let is_sub = ((w >> 30) & 1) != 0;
        let sets_flags = ((w >> 29) & 1) != 0;
        let sh = ((w >> 22) & 1) != 0;
        let imm12 = (w >> 10) & 0xFFF;
        if let Some(sym) = reloc_sym {
            if !is_sub && !sets_flags {
                return format!("add {}, {}, :lo12:{sym}", reg_g_sp(sf, rd), reg_g_sp(sf, rn));
            }
        }
        if sets_flags && rd == 31 {
            let mnem = if is_sub { "cmp" } else { "cmn" };
            return if sh {
                format!("{mnem} {}, #{imm12}, lsl #12", reg_g_sp(sf, rn))
            } else {
                format!("{mnem} {}, #{imm12}", reg_g_sp(sf, rn))
            };
        }
        let mnem = match (is_sub, sets_flags) {
            (false, false) => "add",
            (false, true) => "adds",
            (true, false) => "sub",
            (true, true) => "subs",
        };
        let d = if sets_flags { reg_g(sf, rd) } else { reg_g_sp(sf, rd) };
        let n = reg_g_sp(sf, rn);
        return if sh {
            format!("{mnem} {d}, {n}, #{imm12}, lsl #12")
        } else {
            format!("{mnem} {d}, {n}, #{imm12}")
        };
    }
    // ADD / ADDS / SUB / SUBS (shifted register):
    if (w & 0x1F20_0000) == 0x0B00_0000 {
        let is_sub = ((w >> 30) & 1) != 0;
        let sets_flags = ((w >> 29) & 1) != 0;
        let shift_ty = (w >> 22) & 3;
        let imm6 = (w >> 10) & 0x3F;
        let sh_str = if imm6 == 0 {
            String::new()
        } else {
            let sn = match shift_ty {
                0 => "lsl",
                1 => "lsr",
                _ => "asr",
            };
            format!(", {sn} #{imm6}")
        };
        if sets_flags && rd == 31 {
            let mnem = if is_sub { "cmp" } else { "cmn" };
            return format!("{mnem} {}, {}{sh_str}", reg_g(sf, rn), reg_g(sf, rm));
        }
        let mnem = match (is_sub, sets_flags) {
            (false, false) => "add",
            (false, true) => "adds",
            (true, false) => "sub",
            (true, true) => "subs",
        };
        return format!("{mnem} {}, {}, {}{sh_str}", reg_g(sf, rd), reg_g(sf, rn), reg_g(sf, rm));
    }
    // Logical shifted register (AND, BIC, ORR/MOV, ORN/MVN, EOR, EON, ANDS/TST):
    if (w & 0x1F00_0000) == 0x0A00_0000 {
        let opc = (w >> 29) & 3;
        let n_inv = (w >> 21) & 1;
        let imm6 = (w >> 10) & 0x3F;
        if opc == 1 && n_inv == 0 && rn == 31 && imm6 == 0 {
            return format!("mov {}, {}", reg_g(sf, rd), reg_g(sf, rm));
        }
        if opc == 1 && n_inv == 1 && rn == 31 && imm6 == 0 {
            return format!("mvn {}, {}", reg_g(sf, rd), reg_g(sf, rm));
        }
        let mnem = match (opc, n_inv) {
            (0, 0) => "and",
            (0, 1) => "bic",
            (1, 0) => "orr",
            (1, 1) => "orn",
            (2, 0) => "eor",
            (2, 1) => "eon",
            (3, 0) => "ands",
            _ => "bics",
        };
        return format!("{mnem} {}, {}, {}", reg_g(sf, rd), reg_g(sf, rn), reg_g(sf, rm));
    }
    // ADC / ADCS / SBC / SBCS:
    if (w & 0x1FE0_FC00) == 0x1A00_0000 {
        let op = (w >> 30) & 1;
        let s = (w >> 29) & 1;
        let mnem = match (op, s) {
            (0, 0) => "adc",
            (0, 1) => "adcs",
            (1, 0) => "sbc",
            _ => "sbcs",
        };
        return format!("{mnem} {}, {}, {}", reg_g(sf, rd), reg_g(sf, rn), reg_g(sf, rm));
    }
    // MADD / MUL / MSUB:
    if (w & 0x7FE0_0000) == 0x1B00_0000 {
        let o0 = (w >> 15) & 1;
        let ra = (w >> 10) & 31;
        if o0 == 0 && ra == 31 {
            return format!("mul {}, {}, {}", reg_g(sf, rd), reg_g(sf, rn), reg_g(sf, rm));
        }
        let mnem = if o0 == 0 { "madd" } else { "msub" };
        return format!(
            "{mnem} {}, {}, {}, {}",
            reg_g(sf, rd),
            reg_g(sf, rn),
            reg_g(sf, rm),
            reg_g(sf, ra)
        );
    }
    // SDIV / UDIV / LSLV / LSRV / ASRV / RORV:
    if (w & 0x7FE0_F000) == 0x1AC0_0000 || (w & 0x7FE0_F000) == 0x1AC0_2000 {
        let op2 = (w >> 10) & 0x3F;
        let mnem = match op2 {
            0x02 => "udiv",
            0x03 => "sdiv",
            0x08 => "lsl",
            0x09 => "lsr",
            0x0A => "asr",
            0x0B => "ror",
            _ => return format!(".inst 0x{w:08x}"),
        };
        return format!("{mnem} {}, {}, {}", reg_g(sf, rd), reg_g(sf, rn), reg_g(sf, rm));
    }
    // CSEL / CSINC (CSET):
    if (w & 0x7FE0_0C00) == 0x1A80_0000 {
        let cc = (w >> 12) & 0xF;
        let op2 = (w >> 10) & 3;
        if op2 == 0 {
            return format!("csel {}, {}, {}, {}", reg_g(sf, rd), reg_g(sf, rn), reg_g(sf, rm), cond_name(cc));
        }
        if op2 == 1 && rn == 31 && rm == 31 {
            return format!("cset {}, {}", reg_g(sf, rd), cond_name(cc ^ 1));
        }
    }
    // LDP / STP 64-bit (offset, pre-index, post-index):
    if (w & 0xFF80_0000) == 0xA900_0000
        || (w & 0xFF80_0000) == 0xA980_0000
        || (w & 0xFF80_0000) == 0xA880_0000
    {
        let is_load = ((w >> 22) & 1) != 0;
        let mode = (w >> 23) & 3;
        let imm7 = sign_ext((w >> 15) & 0x7F, 7) * 8;
        let rt2 = (w >> 10) & 31;
        let mnem = if is_load { "ldp" } else { "stp" };
        return match mode {
            1 => format!("{mnem} {}, {}, [{}], #{imm7}", reg_x(rd), reg_x(rt2), reg_x_sp(rn)),
            3 => format!("{mnem} {}, {}, [{}, #{imm7}]!", reg_x(rd), reg_x(rt2), reg_x_sp(rn)),
            _ if imm7 == 0 => format!("{mnem} {}, {}, [{}]", reg_x(rd), reg_x(rt2), reg_x_sp(rn)),
            _ => format!("{mnem} {}, {}, [{}, #{imm7}]", reg_x(rd), reg_x(rt2), reg_x_sp(rn)),
        };
    }
    // LDR / STR unsigned immediate (64/32/16/8-bit):
    if (w & 0x3F80_0000) == 0x3900_0000 {
        let size = (w >> 30) & 3;
        let opc = (w >> 22) & 3;
        let imm12 = ((w >> 10) & 0xFFF) << size;
        let mnem = match (size, opc) {
            (0, 0) => "strb",
            (0, 1) => "ldrb",
            (1, 0) => "strh",
            (1, 1) => "ldrh",
            (2, 0) | (3, 0) => "str",
            (2, 1) | (3, 1) => "ldr",
            _ => return format!(".inst 0x{w:08x}"),
        };
        let rt = if size == 3 { reg_x(rd) } else { reg_w(rd) };
        if let Some(sym) = reloc_sym {
            return format!("{mnem} {rt}, [{}, :lo12:{sym}]", reg_x_sp(rn));
        }
        return if imm12 == 0 {
            format!("{mnem} {rt}, [{}]", reg_x_sp(rn))
        } else {
            format!("{mnem} {rt}, [{}, #{imm12}]", reg_x_sp(rn))
        };
    }
    // LDAXP / STLXP / CASPAL (128-bit atomics):
    if (w & 0xFFFF_8000) == 0xC87F_8000 {
        let rt2 = (w >> 10) & 31;
        return format!("ldaxp {}, {}, [{}]", reg_x(rd), reg_x(rt2), reg_x_sp(rn));
    }
    if (w & 0xFFE0_8000) == 0xC820_8000 {
        let rt2 = (w >> 10) & 31;
        return format!("stlxp {}, {}, {}, [{}]", reg_w(rm), reg_x(rd), reg_x(rt2), reg_x_sp(rn));
    }
    if (w & 0xFFE0_FC00) == 0x4860_FC00 {
        return format!(
            "caspal {}, {}, {}, {}, [{}]",
            reg_x(rm),
            reg_x(rm + 1),
            reg_x(rd),
            reg_x(rd + 1),
            reg_x_sp(rn)
        );
    }
    // LDAR / STLR / LDAXR / STLXR:
    if (w & 0x3FFF_FC00) == 0x08DF_FC00 {
        let size = (w >> 30) & 3;
        let mnem = match size {
            0 => "ldarb",
            1 => "ldarh",
            _ => "ldar",
        };
        return format!("{mnem} {}, [{}]", if size == 3 { reg_x(rd) } else { reg_w(rd) }, reg_x_sp(rn));
    }
    if (w & 0x3FFF_FC00) == 0x089F_FC00 {
        let size = (w >> 30) & 3;
        let mnem = match size {
            0 => "stlrb",
            1 => "stlrh",
            _ => "stlr",
        };
        return format!("{mnem} {}, [{}]", if size == 3 { reg_x(rd) } else { reg_w(rd) }, reg_x_sp(rn));
    }
    // Scalar FP binary ops (`fadd`/`fsub`/`fmul`/`fdiv` for `s`/`d`):
    if (w & 0xFF20_0C00) == 0x1E20_0800 {
        let is_f64 = ((w >> 22) & 1) != 0;
        let p = if is_f64 { 'd' } else { 's' };
        let op = (w >> 12) & 0xF;
        let mnem = match op {
            0x2 => "fadd",
            0x3 => "fsub",
            0x0 => "fmul",
            0x1 => "fdiv",
            _ => return format!(".inst 0x{w:08x}"),
        };
        return format!("{mnem} {p}{rd}, {p}{rn}, {p}{rm}");
    }

    format!(".inst 0x{w:08x}").to_string()
}
