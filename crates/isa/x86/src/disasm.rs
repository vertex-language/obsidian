//! `#![no_std]` x86-64 textual disassembler (`disassemble_inst`, `Syntax`).
//!
//! Decodes x86-64 machine code bytes into Intel or AT&T syntax for `.s` emission
//! (`compile_module_to_asm`).

use alloc::format;
use alloc::string::{String, ToString};

/// Assembly dialect for x86-64 textual output.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum Syntax {
    /// Intel syntax (`mov rax, rdi`, `.intel_syntax noprefix`).
    #[default]
    Intel,
    /// AT&T / GAS syntax (`movq %rdi, %rax`).
    Att,
}

fn reg64(id: u8) -> &'static str {
    const R: [&str; 16] = [
        "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12",
        "r13", "r14", "r15",
    ];
    R[(id & 15) as usize]
}

fn reg32(id: u8) -> &'static str {
    const R: [&str; 16] = [
        "eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi", "r8d", "r9d", "r10d", "r11d",
        "r12d", "r13d", "r14d", "r15d",
    ];
    R[(id & 15) as usize]
}

fn reg8(id: u8) -> &'static str {
    const R: [&str; 16] = [
        "al", "cl", "dl", "bl", "spl", "bpl", "sil", "dil", "r8b", "r9b", "r10b", "r11b", "r12b",
        "r13b", "r14b", "r15b",
    ];
    R[(id & 15) as usize]
}

fn fmt_reg(id: u8, is64: bool, syntax: Syntax) -> String {
    let r = if is64 { reg64(id) } else { reg32(id) };
    if syntax == Syntax::Att {
        format!("%{r}")
    } else {
        String::from(r)
    }
}

fn fmt_imm(val: i64, syntax: Syntax) -> String {
    if syntax == Syntax::Att {
        format!("${val}")
    } else {
        format!("{val}")
    }
}

fn cc_name(cc: u8) -> &'static str {
    const CC: [&str; 16] = [
        "o", "no", "b", "ae", "e", "ne", "be", "a", "s", "ns", "p", "np", "l", "ge", "le", "g",
    ];
    CC[(cc & 15) as usize]
}

fn decode_modrm_rm(
    bytes: &[u8],
    pos: &mut usize,
    modrm: u8,
    rex_x: u8,
    rex_b: u8,
    is64: bool,
    syntax: Syntax,
    reloc_sym: Option<&str>,
) -> Option<String> {
    let md = modrm >> 6;
    let rm = (modrm & 7) | (rex_b << 3);
    if md == 3 {
        return Some(fmt_reg(rm, is64, syntax));
    }
    if md == 0 && (modrm & 7) == 5 {
        if *pos + 4 > bytes.len() {
            return None;
        }
        let disp = i32::from_le_bytes(bytes[*pos..*pos + 4].try_into().ok()?);
        *pos += 4;
        if let Some(sym) = reloc_sym {
            return Some(if syntax == Syntax::Att {
                format!("{sym}(%rip)")
            } else {
                format!("[rip + {sym}]")
            });
        }
        return Some(if syntax == Syntax::Att {
            format!("{disp}(%rip)")
        } else if disp >= 0 {
            format!("[rip + {disp}]")
        } else {
            format!("[rip - {}]", -disp)
        });
    }
    let (base_id, idx_scale): (Option<u8>, Option<(u8, u8)>) = if (modrm & 7) == 4 {
        if *pos >= bytes.len() {
            return None;
        }
        let sib = bytes[*pos];
        *pos += 1;
        let scale = 1u8 << (sib >> 6);
        let idx = ((sib >> 3) & 7) | (rex_x << 3);
        let base = (sib & 7) | (rex_b << 3);
        let idx_opt = if idx == 4 { None } else { Some((idx, scale)) };
        let base_opt = if md == 0 && (sib & 7) == 5 { None } else { Some(base) };
        (base_opt, idx_opt)
    } else {
        (Some(rm), None)
    };
    let disp: i32 = match md {
        1 => {
            if *pos >= bytes.len() {
                return None;
            }
            let d = bytes[*pos] as i8 as i32;
            *pos += 1;
            d
        }
        2 => {
            if *pos + 4 > bytes.len() {
                return None;
            }
            let d = i32::from_le_bytes(bytes[*pos..*pos + 4].try_into().ok()?);
            *pos += 4;
            d
        }
        0 if base_id.is_none() => {
            if *pos + 4 > bytes.len() {
                return None;
            }
            let d = i32::from_le_bytes(bytes[*pos..*pos + 4].try_into().ok()?);
            *pos += 4;
            d
        }
        _ => 0,
    };

    if syntax == Syntax::Att {
        let b_str = base_id.map(|b| format!("%{}", reg64(b))).unwrap_or_default();
        let inner = match idx_scale {
            Some((idx, sc)) => format!("{b_str}, %{}, {sc}", reg64(idx)),
            None => b_str,
        };
        if disp != 0 {
            Some(format!("{disp}({inner})"))
        } else {
            Some(format!("({inner})"))
        }
    } else {
        let mut s = String::from("[");
        let mut first = true;
        if let Some(b) = base_id {
            s.push_str(reg64(b));
            first = false;
        }
        if let Some((idx, sc)) = idx_scale {
            if !first {
                s.push_str(" + ");
            }
            s.push_str(reg64(idx));
            if sc > 1 {
                s.push_str(&format!("*{sc}"));
            }
            first = false;
        }
        if disp != 0 || first {
            if first {
                s.push_str(&format!("{disp}"));
            } else if disp > 0 {
                s.push_str(&format!(" + {disp}"));
            } else {
                s.push_str(&format!(" - {}", -(disp as i64)));
            }
        }
        s.push(']');
        Some(s)
    }
}

fn fmt_bin(mnem: &str, is64: bool, dst: &str, src: &str, syntax: Syntax) -> String {
    if syntax == Syntax::Att {
        let suf = if is64 { "q" } else { "l" };
        format!("{mnem}{suf} {src}, {dst}")
    } else {
        format!("{mnem} {dst}, {src}")
    }
}

/// Disassembles one x86-64 instruction starting at `bytes[0]` (address `pc`),
/// returning `(formatted_instruction, bytes_consumed)`.
pub fn disassemble_inst(
    bytes: &[u8],
    pc: u32,
    syntax: Syntax,
    reloc_sym: Option<&str>,
) -> (String, usize) {
    if bytes.is_empty() {
        return (String::new(), 0);
    }
    let mut pos = 0usize;
    let mut lock = false;
    let mut p66 = false;
    let mut pf2 = false;
    let mut pf3 = false;
    let mut rex: Option<u8> = None;

    while pos < bytes.len() {
        match bytes[pos] {
            0xF0 => {
                lock = true;
                pos += 1;
            }
            0x66 => {
                p66 = true;
                pos += 1;
            }
            0xF2 => {
                pf2 = true;
                pos += 1;
            }
            0xF3 => {
                pf3 = true;
                pos += 1;
            }
            b if (0x40..=0x4F).contains(&b) => {
                rex = Some(b);
                pos += 1;
                break;
            }
            _ => break,
        }
    }
    if pos >= bytes.len() {
        return (format!(".byte 0x{:02x}", bytes[0]), 1);
    }

    let r = rex.unwrap_or(0);
    let rex_w = (r & 0x08) != 0;
    let rex_r = (r >> 2) & 1;
    let rex_x = (r >> 1) & 1;
    let rex_b = r & 1;
    let op = bytes[pos];
    pos += 1;

    let lock_pref = if lock { "lock " } else { "" };

    // Simple 1-byte opcodes:
    match op {
        0x90 => return (if pf3 { String::from("pause") } else { String::from("nop") }, pos),
        0xA4 => return (if pf3 { String::from("rep movsb") } else { String::from("movsb") }, pos),
        0xAA => return (if pf3 { String::from("rep stosb") } else { String::from("stosb") }, pos),
        0xC3 => return (String::from(if syntax == Syntax::Att { "retq" } else { "ret" }), pos),
        0x99 => return (String::from(if rex_w { "cqo" } else { "cdq" }), pos),
        0xCC => return (String::from("int3"), pos),
        0x50..=0x57 => {
            let reg = fmt_reg((op - 0x50) | (rex_b << 3), true, syntax);
            let mnem = if syntax == Syntax::Att { "pushq" } else { "push" };
            return (format!("{mnem} {reg}"), pos);
        }
        0x58..=0x5F => {
            let reg = fmt_reg((op - 0x58) | (rex_b << 3), true, syntax);
            let mnem = if syntax == Syntax::Att { "popq" } else { "pop" };
            return (format!("{mnem} {reg}"), pos);
        }
        0xB8..=0xBF => {
            let reg_id = (op - 0xB8) | (rex_b << 3);
            if rex_w && pos + 8 <= bytes.len() {
                let imm = i64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap());
                pos += 8;
                let mnem = if syntax == Syntax::Att { "movabsq" } else { "movabs" };
                let d = fmt_reg(reg_id, true, syntax);
                let s = fmt_imm(imm, syntax);
                return (
                    if syntax == Syntax::Att {
                        format!("{mnem} {s}, {d}")
                    } else {
                        format!("{mnem} {d}, {s}")
                    },
                    pos,
                );
            } else if !rex_w && pos + 4 <= bytes.len() {
                let imm = i32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as i64;
                pos += 4;
                return (
                    fmt_bin("mov", false, &fmt_reg(reg_id, false, syntax), &fmt_imm(imm, syntax), syntax),
                    pos,
                );
            }
        }
        0xE8 | 0xE9 if pos + 4 <= bytes.len() => {
            let rel = i32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
            pos += 4;
            let mnem = if op == 0xE8 {
                if syntax == Syntax::Att { "callq" } else { "call" }
            } else {
                "jmp"
            };
            if let Some(sym) = reloc_sym {
                return (format!("{mnem} {sym}"), pos);
            }
            let target = (pc as i64) + (pos as i64) + (rel as i64);
            return (format!("{mnem} 0x{:x}", target as u64), pos);
        }
        0xEB if pos < bytes.len() => {
            let rel = bytes[pos] as i8 as i64;
            pos += 1;
            let target = (pc as i64) + (pos as i64) + rel;
            return (format!("jmp 0x{:x}", target as u64), pos);
        }
        0x70..=0x7F if pos < bytes.len() => {
            let rel = bytes[pos] as i8 as i64;
            pos += 1;
            let target = (pc as i64) + (pos as i64) + rel;
            return (format!("j{} 0x{:x}", cc_name(op - 0x70), target as u64), pos);
        }
        // Standard ALU r/m, r and r, r/m + MOV + LEA:
        0x01 | 0x03 | 0x09 | 0x0B | 0x11 | 0x19 | 0x21 | 0x23 | 0x29 | 0x2B | 0x31 | 0x33
        | 0x39 | 0x3B | 0x85 | 0x87 | 0x89 | 0x8B | 0x8D if pos < bytes.len() => {
            let modrm = bytes[pos];
            pos += 1;
            let reg_id = ((modrm >> 3) & 7) | (rex_r << 3);
            let is64 = rex_w || op == 0x8D;
            if let Some(rm_s) = decode_modrm_rm(bytes, &mut pos, modrm, rex_x, rex_b, is64, syntax, reloc_sym) {
                let r_s = fmt_reg(reg_id, is64, syntax);
                let (mnem, rm_is_dst) = match op {
                    0x01 => ("add", true),
                    0x03 => ("add", false),
                    0x09 => ("or", true),
                    0x0B => ("or", false),
                    0x11 => ("adc", true),
                    0x19 => ("sbb", true),
                    0x21 => ("and", true),
                    0x23 => ("and", false),
                    0x29 => ("sub", true),
                    0x2B => ("sub", false),
                    0x31 => ("xor", true),
                    0x33 => ("xor", false),
                    0x39 => ("cmp", true),
                    0x3B => ("cmp", false),
                    0x85 => ("test", true),
                    0x87 => ("xchg", true),
                    0x89 => ("mov", true),
                    0x8B => ("mov", false),
                    _ => ("lea", false),
                };
                let (dst, src) = if rm_is_dst { (&rm_s, &r_s) } else { (&r_s, &rm_s) };
                return (format!("{lock_pref}{}", fmt_bin(mnem, is64, dst, src, syntax)), pos);
            }
        }
        // ALU r/m, imm8 (0x83) or imm32 (0x81) or MOV r/m, imm32 (0xC7):
        0x81 | 0x83 | 0xC7 if pos < bytes.len() => {
            let modrm = bytes[pos];
            pos += 1;
            let digit = (modrm >> 3) & 7;
            if let Some(rm_s) = decode_modrm_rm(bytes, &mut pos, modrm, rex_x, rex_b, rex_w, syntax, reloc_sym) {
                let imm_opt = if op == 0x83 && pos < bytes.len() {
                    let v = bytes[pos] as i8 as i64;
                    pos += 1;
                    Some(v)
                } else if op != 0x83 && pos + 4 <= bytes.len() {
                    let v = i32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as i64;
                    pos += 4;
                    Some(v)
                } else {
                    None
                };
                if let Some(imm) = imm_opt {
                    let mnem = if op == 0xC7 {
                        "mov"
                    } else {
                        match digit {
                            0 => "add",
                            1 => "or",
                            4 => "and",
                            5 => "sub",
                            6 => "xor",
                            7 => "cmp",
                            _ => "alu",
                        }
                    };
                    return (
                        fmt_bin(mnem, rex_w, &rm_s, &fmt_imm(imm, syntax), syntax),
                        pos,
                    );
                }
            }
        }
        // Group F7 (`not`/`neg`/`mul`/`imul`/`div`/`idiv`):
        0xF7 if pos < bytes.len() => {
            let modrm = bytes[pos];
            pos += 1;
            let digit = (modrm >> 3) & 7;
            if let Some(rm_s) = decode_modrm_rm(bytes, &mut pos, modrm, rex_x, rex_b, rex_w, syntax, reloc_sym) {
                let mnem = match digit {
                    2 => "not",
                    3 => "neg",
                    4 => "mul",
                    5 => "imul",
                    6 => "div",
                    7 => "idiv",
                    _ => "grp3",
                };
                let suf = if syntax == Syntax::Att { if rex_w { "q" } else { "l" } } else { "" };
                return (format!("{mnem}{suf} {rm_s}"), pos);
            }
        }
        // Group FF (`call r/m`, `jmp r/m`):
        0xFF if pos < bytes.len() => {
            let modrm = bytes[pos];
            pos += 1;
            let digit = (modrm >> 3) & 7;
            if let Some(rm_s) = decode_modrm_rm(bytes, &mut pos, modrm, rex_x, rex_b, true, syntax, reloc_sym) {
                if digit == 2 {
                    return (
                        if syntax == Syntax::Att {
                            format!("callq *{rm_s}")
                        } else {
                            format!("call {rm_s}")
                        },
                        pos,
                    );
                } else if digit == 4 {
                    return (
                        if syntax == Syntax::Att {
                            format!("jmpq *{rm_s}")
                        } else {
                            format!("jmp {rm_s}")
                        },
                        pos,
                    );
                }
            }
        }
        // Two-byte `0F ...` opcodes:
        0x0F if pos < bytes.len() => {
            let op2 = bytes[pos];
            pos += 1;
            match op2 {
                0x05 => return (String::from("syscall"), pos),
                0x0B => return (String::from("ud2"), pos),
                0x31 => return (String::from("rdtsc"), pos),
                0xA2 => return (String::from("cpuid"), pos),
                0xAE if pos < bytes.len() && bytes[pos] == 0xF0 => {
                    return (String::from("mfence"), pos + 1);
                }
                0x80..=0x8F if pos + 4 <= bytes.len() => {
                    let rel = i32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
                    pos += 4;
                    let target = (pc as i64) + (pos as i64) + (rel as i64);
                    return (format!("j{} 0x{:x}", cc_name(op2 - 0x80), target as u64), pos);
                }
                0x40..=0x4F if pos < bytes.len() => {
                    let modrm = bytes[pos];
                    pos += 1;
                    let reg_id = ((modrm >> 3) & 7) | (rex_r << 3);
                    if let Some(rm_s) = decode_modrm_rm(bytes, &mut pos, modrm, rex_x, rex_b, rex_w, syntax, reloc_sym) {
                        let d = fmt_reg(reg_id, rex_w, syntax);
                        return (fmt_bin(&format!("cmov{}", cc_name(op2 - 0x40)), rex_w, &d, &rm_s, syntax), pos);
                    }
                }
                0x90..=0x9F if pos < bytes.len() => {
                    let modrm = bytes[pos];
                    pos += 1;
                    let rm_id = (modrm & 7) | (rex_b << 3);
                    let r8 = if syntax == Syntax::Att {
                        format!("%{}", reg8(rm_id))
                    } else {
                        String::from(reg8(rm_id))
                    };
                    return (format!("set{} {r8}", cc_name(op2 - 0x90)), pos);
                }
                0xAF if pos < bytes.len() => {
                    let modrm = bytes[pos];
                    pos += 1;
                    let reg_id = ((modrm >> 3) & 7) | (rex_r << 3);
                    if let Some(rm_s) = decode_modrm_rm(bytes, &mut pos, modrm, rex_x, rex_b, rex_w, syntax, reloc_sym) {
                        let d = fmt_reg(reg_id, rex_w, syntax);
                        return (fmt_bin("imul", rex_w, &d, &rm_s, syntax), pos);
                    }
                }
                0xC7 if pos < bytes.len() => {
                    let modrm = bytes[pos];
                    pos += 1;
                    let digit = (modrm >> 3) & 7;
                    if digit == 1 && rex_w {
                        if let Some(rm_s) = decode_modrm_rm(bytes, &mut pos, modrm, rex_x, rex_b, true, syntax, reloc_sym) {
                            return (format!("{lock_pref}cmpxchg16b {rm_s}"), pos);
                        }
                    }
                }
                0xB1 | 0xC1 if pos < bytes.len() => {
                    let modrm = bytes[pos];
                    pos += 1;
                    let reg_id = ((modrm >> 3) & 7) | (rex_r << 3);
                    if let Some(rm_s) = decode_modrm_rm(bytes, &mut pos, modrm, rex_x, rex_b, rex_w, syntax, reloc_sym) {
                        let r_s = fmt_reg(reg_id, rex_w, syntax);
                        let mnem = if op2 == 0xB1 { "cmpxchg" } else { "xadd" };
                        return (format!("{lock_pref}{}", fmt_bin(mnem, rex_w, &rm_s, &r_s, syntax)), pos);
                    }
                }
                0x10 | 0x11 | 0x28 | 0x58 | 0x59 | 0x5C | 0x5E if pos < bytes.len() => {
                    let modrm = bytes[pos];
                    pos += 1;
                    let reg_id = ((modrm >> 3) & 7) | (rex_r << 3);
                    let rm_id = (modrm & 7) | (rex_b << 3);
                    let xmm = |id: u8| {
                        if syntax == Syntax::Att {
                            format!("%xmm{id}")
                        } else {
                            format!("xmm{id}")
                        }
                    };
                    if (modrm >> 6) == 3 {
                        let suf = if pf2 { "sd" } else if pf3 { "ss" } else if p66 { "pd" } else { "ps" };
                        let mnem = match op2 {
                            0x10 | 0x11 => if pf2 { "movsd" } else if pf3 { "movss" } else { "movaps" },
                            0x28 => "movaps",
                            0x58 => if pf2 { "addsd" } else if pf3 { "addss" } else { "addps" },
                            0x59 => if pf2 { "mulsd" } else if pf3 { "mulss" } else { "mulps" },
                            0x5C => if pf2 { "subsd" } else if pf3 { "subss" } else { "subps" },
                            _ => if pf2 { "divsd" } else if pf3 { "divss" } else { "divps" },
                        };
                        let _ = suf;
                        let d = xmm(reg_id);
                        let s = xmm(rm_id);
                        return (
                            if syntax == Syntax::Att {
                                format!("{mnem} {s}, {d}")
                            } else {
                                format!("{mnem} {d}, {s}")
                            },
                            pos,
                        );
                    }
                }
                _ => {}
            }
        }
        _ => {}
    }

    (format!(".byte 0x{:02x}", bytes[0]).to_string(), 1)
}
