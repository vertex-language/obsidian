//! The encoder, printer and parser against LLVM's MC tests (`tests_data/gfx<N>_goldens.txt`).

use alloc::format;
use alloc::string::{String, ToString};

use alloc::vec::Vec;

use crate::*;

const GFX11: &str = include_str!("../tests_data/gfx11_goldens.txt");
const GFX12: &str = include_str!("../tests_data/gfx12_goldens.txt");
const GFX942: &str = include_str!("../tests_data/gfx942_goldens.txt");

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

struct Golden<'a> {
    wave: &'a str,
    printed: &'a str,
    bytes: &'a str,
}

fn goldens(arch: Arch) -> impl Iterator<Item = Golden<'static>> {
    let text = match arch {
        Arch::Gfx11 => GFX11,
        Arch::Gfx12 => GFX12,
        Arch::Gfx942 => GFX942,
    };
    text.lines().filter(|l| !l.starts_with('#') && !l.is_empty()).map(|l| {
        let mut f = l.split('\t');
        Golden { wave: f.next().unwrap(), printed: f.next().unwrap(), bytes: f.next().unwrap() }
    })
}

/// Checks every golden of `arch`: how many pass, how many the parser can't read, and the
/// opcodes none of them checked.
fn check_goldens(arch: Arch) -> (usize, usize, Vec<&'static str>, String) {
    let mut passed = 0usize;
    let mut skipped = Vec::new();
    let mut failures = Vec::new();
    let mut covered = alloc::collections::BTreeSet::new();
    for g in goldens(arch) {
        let inst = match parse_inst_for(arch, g.printed) {
            Ok(i) => i,
            Err(ParseError::Unsupported(why)) => {
                skipped.push(format!("{}  [{why}]", g.printed));
                continue;
            }
            Err(e) => {
                failures.push(format!("parse  {}: {e:?}", g.printed));
                continue;
            }
        };
        let mut out = Vec::new();
        match encode(&inst, &mut out) {
            Ok(()) if hex(&out) == g.bytes => {}
            Ok(()) => {
                failures.push(format!("encode {}: got {} want {}", g.printed, hex(&out), g.bytes));
                continue;
            }
            Err(e) => {
                failures.push(format!("encode {}: {e:?}", g.printed));
                continue;
            }
        }
        let text = inst.to_string();
        if text != g.printed {
            failures.push(format!("print  {}: got `{text}`", g.printed));
            continue;
        }
        covered.insert(inst.op);
        passed += 1;
    }
    let uncovered: Vec<&str> = Op::all(arch).filter(|o| !covered.contains(o)).map(|o| o.name()).collect();
    let report = format!(
        "{passed} passed, {} skipped, {} failed, {} of {} opcodes never checked\nfailures:\n{}\nskipped (first 40):\n{}\nunchecked:\n{}",
        skipped.len(),
        failures.len(),
        uncovered.len(),
        Op::all(arch).count(),
        failures.iter().take(if arch == Arch::Gfx942 { 4000 } else { 60 }).cloned().collect::<Vec<_>>().join("\n"),
        skipped.iter().take(40).cloned().collect::<Vec<_>>().join("\n"),
        uncovered.join(" "),
    );
    assert!(failures.is_empty(), "{report}");
    (passed, skipped.len(), uncovered, report)
}

#[test]
fn gfx12_goldens_encode_print_and_parse() {
    let (passed, skipped, uncovered, report) = check_goldens(Arch::Gfx12);
    assert_eq!(uncovered, ["s_sendmsg_rtn_b32", "s_sendmsg_rtn_b64", "s_setreg_b32", "s_setreg_imm32_b32"], "{report}");
    assert!(passed >= 9000 && skipped <= 80, "{report}");
}

#[test]
fn gfx942_goldens_encode_print_and_parse() {
    let (passed, skipped, uncovered, report) = check_goldens(Arch::Gfx942);
    let _ = &report;
    assert!(passed >= 8500 && skipped <= 100 && uncovered.len() <= 10, "{report}");
}

#[test]
fn gfx11_goldens_encode_print_and_parse() {
    let (passed, skipped, uncovered, report) = check_goldens(Arch::Gfx11);
    // What is left unchecked is the symbolic operand syntax the parser doesn't read yet.
    assert_eq!(
        uncovered,
        ["s_getreg_b32", "s_sendmsg_rtn_b32", "s_sendmsg_rtn_b64", "s_setreg_b32", "s_setreg_imm32_b32"],
        "{report}"
    );
    assert!(passed >= 7500 && skipped <= 60, "{report}");
}

#[test]
fn builds_and_encodes_without_text() {
    // `vector_add`'s compare-and-mask from `llc` for gfx1100.
    let cmpx = Inst::new(Op::named("v_cmpx_gt_u32"), &[Operand::s(3), Operand::v(1)]).e32();
    let mut out = Vec::new();
    encode(&cmpx, &mut out).unwrap();
    assert_eq!(cmpx.to_string(), "v_cmpx_gt_u32_e32 s3, v1");
    assert_eq!(parse_inst("v_cmpx_gt_u32 s3, v1").unwrap(), cmpx);
    let end = Inst::new(Op::named("s_endpgm"), &[]);
    encode(&end, &mut out).unwrap();
    assert_eq!(end.to_string(), "s_endpgm");
    assert_eq!(out.len(), 8);
    assert!(Op::from_name("v_banana").is_none());
    assert_eq!(parse_inst("v_add_f32 v5, v1, v2").unwrap().to_string(), "v_add_f32_e32 v5, v1, v2");
    assert_eq!(parse_inst("v_add_f32 v5, v1, s2").unwrap().to_string(), "v_add_f32_e64 v5, v1, s2");
    assert_eq!(parse_inst("s_load_b64 s[0:1], s[2:3], 0x10").unwrap().to_string(), "s_load_b64 s[0:1], s[2:3], 0x10");
    let wait = Inst::new(Op::named("s_waitcnt"), &[]).with(Mods { simm: 0xfc07 & !(0x3f << 4), ..Mods::default() });
    assert_eq!(wait.to_string(), "s_waitcnt lgkmcnt(0)");
    assert_eq!(parse_inst("s_waitcnt lgkmcnt(0)").unwrap(), wait);
}

/// `vector_add` as `llc` 23 writes it for gfx1100 (`s_delay_alu` / `s_clause` hints removed,
/// the branch label resolved), with the bytes `llvm-mc -show-encoding` gives for each line.
const VECTOR_ADD: &str = "\
s_load_b32 s2, s[0:1], 0x2c            8000 00f4 2c00 00f8
s_load_b32 s3, s[0:1], 0x18            c000 00f4 1800 00f8
s_waitcnt lgkmcnt(0)                   07fc 89bf
s_and_b32 s2, s2, 0xffff               02ff 028b ffff 0000
v_mad_u64_u32 v[1:2], null, s13, s2, v[0:1]  017c fed6 0d04 0004
s_mov_b32 s2, exec_lo                  7e00 82be
v_cmpx_gt_u32_e32 s3, v1               0302 987d
s_cbranch_execz 28                     1c00 a5bf
s_load_b128 s[4:7], s[0:1], 0x0        0001 08f4 0000 00f8
v_mov_b32_e32 v2, 0                    8002 047e
s_load_b64 s[0:1], s[0:1], 0x10        0000 04f4 1000 00f8
v_lshlrev_b64 v[0:1], 2, v[1:2]        0000 3cd7 8202 0202
s_waitcnt lgkmcnt(0)                   07fc 89bf
v_add_co_u32 v2, vcc_lo, s4, v0        026a 00d7 0400 0202
v_add_co_ci_u32_e64 v3, null, s5, v1, vcc_lo  037c 20d5 0502 aa01
v_add_co_u32 v4, vcc_lo, s6, v0        046a 00d7 0600 0202
v_add_co_ci_u32_e64 v5, null, s7, v1, vcc_lo  057c 20d5 0702 aa01
global_load_b32 v2, v[2:3], off        0000 52dc 0200 7c02
global_load_b32 v3, v[4:5], off        0000 52dc 0400 7c03
v_add_co_u32 v0, vcc_lo, s0, v0        006a 00d7 0000 0202
v_add_co_ci_u32_e64 v1, null, s1, v1, vcc_lo  017c 20d5 0102 aa01
s_waitcnt vmcnt(0)                     f703 89bf
v_add_f32_e32 v2, v2, v3               0207 0406
global_store_b32 v[0:1], v2, off       0000 6adc 0002 7c00
s_endpgm                               0000 b0bf";

#[test]
fn vector_add_matches_llc() {
    let mut words = 0usize;
    for line in VECTOR_ADD.lines() {
        let split = line.find("  ").unwrap();
        let (text, want) = (line[..split].trim(), line[split..].replace(' ', ""));
        let inst = parse_inst(text).unwrap_or_else(|e| panic!("{text}: {e:?}"));
        let mut out = Vec::new();
        encode(&inst, &mut out).unwrap();
        assert_eq!(hex(&out), want, "{text}");
        assert_eq!(inst.to_string(), text);
        words += out.len() / 4;
    }
    // 12 dwords up to the branch, the 28 it skips, then `s_endpgm`.
    assert_eq!(words, 41);
}

/// With `OBSIDIAN_LLVM_BIN` pointing at LLVM's `bin` directory, checks the printer and the
/// encoder against the installed `llvm-mc` in both directions: our text assembles to our
/// bytes, and our bytes disassemble to our text.
#[test]
fn llvm_mc_round_trip() {
    round_trip(Arch::Gfx11, "-mcpu=gfx1100");
    round_trip(Arch::Gfx12, "-mcpu=gfx1201");
}

fn round_trip(arch: Arch, cpu: &str) {
    extern crate std;
    use std::process::Command;
    let Ok(bin) = std::env::var("OBSIDIAN_LLVM_BIN") else {
        return;
    };
    let dir = std::env::temp_dir().join(format!("obsidian-amdgpu-{arch:?}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut asm = String::new();
    let mut bytes = Vec::new();
    let mut texts = Vec::new();
    for g in goldens(arch) {
        // The CPU assembles in wave32 by default; wave64-only lines don't.
        if g.wave == "64" {
            continue;
        }
        let Ok(inst) = parse_inst_for(arch, g.printed) else { continue };
        // `s_getreg_b32`'s register and `s_call_b64`'s distance are numbers in the goldens, and
        // print as `hwreg(..)` and in decimal.
        if arch == Arch::Gfx12 && matches!(inst.op.name(), "s_getreg_b32" | "s_call_b64") {
            continue;
        }
        // LLVM 23 spells out this one's float constants on GFX12; newer ones (the goldens) don't.
        if arch == Arch::Gfx12 && inst.op.name() == "v_pk_fmac_f16" {
            continue;
        }
        let mut out = Vec::new();
        encode(&inst, &mut out).unwrap();
        asm.push_str(&inst.to_string());
        asm.push('\n');
        texts.push(inst.to_string());
        bytes.push(out);
    }
    let s = dir.join("in.s");
    std::fs::write(&s, &asm).unwrap();
    let out = Command::new(format!("{bin}/llvm-mc"))
        .args(["-triple=amdgcn-amd-amdhsa", cpu, "-mattr=-real-true16", "-show-encoding"])
        .arg(&s)
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    let encs: Vec<String> = text
        .lines()
        .filter_map(|l| l.split("encoding: [").nth(1))
        .map(|e| e.trim_end_matches(']').split(',').map(|b| b.trim_start_matches("0x")).map(|b| format!("{:0>2}", b)).collect())
        .collect();
    assert_eq!(encs.len(), bytes.len(), "llvm-mc: {}", String::from_utf8_lossy(&out.stderr));
    for ((e, b), t) in encs.iter().zip(&bytes).zip(&texts) {
        assert_eq!(e, &hex(b), "{t}");
    }
    // And back: our bytes through the disassembler print our text.
    let all: Vec<String> = bytes.iter().map(|b| b.iter().map(|x| format!("0x{x:02x}")).collect::<Vec<_>>().join(" ")).collect();
    let d = dir.join("in.txt");
    std::fs::write(&d, all.join("\n")).unwrap();
    let out = Command::new(format!("{bin}/llvm-mc"))
        .args(["-triple=amdgcn-amd-amdhsa", cpu, "-mattr=-real-true16", "--disassemble"])
        .arg(&d)
        .output()
        .unwrap();
    let dis: Vec<String> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|l| l.split(';').next().unwrap().split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|l| !l.is_empty() && !l.starts_with('.'))
        .collect();
    assert_eq!(dis.len(), texts.len(), "llvm-mc --disassemble: {}", String::from_utf8_lossy(&out.stderr));
    // Spellings that encode the same and so disassemble one way: `null` and `off` for a
    // missing address register (field 0x7c), an SMEM offset of 0x0 and a `null` soffset,
    // true16 `.l` halves (32-bit registers here), and the `_e64` of an operand-less VOP1,
    // which the disassembler leaves off.
    let same = |t: &str| {
        let t = t.replace(", null", ", off").replace(".l", "").replace(", 0x0", ", off");
        if t.contains(' ') { t } else { t.trim_end_matches("_e64").to_string() }
    };
    let mut differ = Vec::new();
    for (got, want) in dis.iter().zip(&texts) {
        if same(got) != same(want) {
            differ.push(format!("{want}  vs llvm-mc: {got}"));
        }
    }
    assert!(differ.is_empty(), "{} differ:\n{}", differ.len(), differ[..differ.len().min(40)].join("\n"));
    let _ = std::fs::remove_dir_all(&dir);
}
