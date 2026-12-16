//! Levels 2 and 3 of the proposal's testing plan, with `OBSIDIAN_LLVM_BIN` set to LLVM's
//! `bin` directory: every test kernel's code object is read back by LLVM's tools.
//!
//! - `llvm-objdump -d` decodes our `.text` to exactly our listing (no `<unknown>`);
//! - `llvm-mc` assembles our listing to exactly our bytes;
//! - `llvm-readobj` parses the ELF file and the metadata note, and `llvm-objdump` decodes
//!   each kernel descriptor, with the register counts and kernarg size we computed.

extern crate std;

use std::process::Command;

use super::*;

fn tool(bin: &str, name: &str, args: &[&str]) -> String {
    let out = Command::new(format!("{bin}/{name}")).args(args).output().unwrap_or_else(|e| panic!("{name}: {e}"));
    assert!(out.status.success(), "{name} {args:?}: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// An operand without what recent versions of LLVM add: `v1.l` for a 16-bit value in the low half
/// of a register (where all of ours are), `lit(..)` for a literal an inline constant would fit.
pub(super) fn plain(operand: &str) -> String {
    let (body, comma) = operand.strip_suffix(',').map_or((operand, ""), |b| (b, ","));
    let body = body.strip_suffix(".l").unwrap_or(body);
    let body = body.strip_prefix("lit(").and_then(|b| b.strip_suffix(')')).unwrap_or(body);
    format!("{body}{comma}")
}

/// A listing line as `llvm-objdump` prints it: branch offsets and SMEM's zero offset are
/// spelt differently but encode the same.
fn normal(line: &str) -> String {
    let line = line.trim();
    let mnemonic = line.split_whitespace().next().unwrap_or("");
    if mnemonic.starts_with("s_cbranch") || mnemonic == "s_branch" {
        return String::from(mnemonic);
    }
    let line = if mnemonic.starts_with("s_load") { line.replace(", null", ", 0x0") } else { String::from(line) };
    line.split_whitespace().map(plain).collect::<Vec<_>>().join(" ")
}

#[test]
fn llvm_tools_read_every_kernel() {
    each_cpu(read_every_kernel);
}

fn read_every_kernel(cpu: &str) {
    let mcpu = &*format!("-mcpu={cpu}");
    let Ok(bin) = std::env::var("OBSIDIAN_LLVM_BIN") else { return };
    let dir = std::env::temp_dir().join(format!("obsidian-amdgpu-llvm-{cpu}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut srcs = control::sources();
    srcs.push(String::from(kernels::VECTOR_ADD));
    srcs.extend(suite::sources());
    srcs.extend(fuzz::sources());
    for (n, src) in srcs.iter().enumerate() {
        let l = lower(src);
        let k = &l.object.kernels[0];
        let name = k.meta.name.as_str();
        let code = &l.object.text[k.entry as usize..(k.entry + k.code_size) as usize];
        let hsaco = dir.join(format!("{n}.hsaco"));
        std::fs::write(&hsaco, obsidian_hsaco::write(&l.object).unwrap()).unwrap();
        let path = hsaco.to_str().unwrap();

        // Level 2: our bytes decode to our text.
        let dump = tool(&bin, "llvm-objdump", &["-d", &format!("-{mcpu}"), "-j", ".text", path]);
        assert!(!dump.contains("<unknown>"), "{dump}");
        let header = format!("<{name}>:");
        let start = dump.lines().find(|x| x.ends_with(&header)).and_then(|x| u64::from_str_radix(x.split_whitespace().next()?, 16).ok()).unwrap_or(0);
        let theirs: Vec<String> = dump
            .lines()
            .skip_while(|x| !x.ends_with(&header))
            .skip(1)
            // (Up to the kernel's end: what follows pads.)
            .take_while(|x| {
                let at = x.split("//").nth(1).and_then(|c| c.trim().split(':').next()).and_then(|h| u64::from_str_radix(h.trim(), 16).ok());
                at.is_some_and(|a| a < start + u64::from(k.code_size))
            })
            .map(|x| x.split("//").next().unwrap().trim())
            .take_while(|x| !x.is_empty() && *x != "s_code_end")
            .map(normal)
            .collect();
        let ours: Vec<String> = insts(&l.asm).iter().map(|x| normal(x)).collect();
        // (An address in constant data is a symbol in our listing, and a distance in the file.)
        let same = |k: usize| match (theirs.get(k), ours.get(k)) {
            (Some(t), Some(o)) if o.contains("@rel32") => match (t.rsplit_once(", "), o.rsplit_once(", ")) {
                (Some((a, distance)), Some((b, _))) => a == b && distance.starts_with(|c: char| c.is_ascii_digit() || c == '-'),
                _ => false,
            },
            (t, o) => t == o,
        };
        if let Some(k) = (0..theirs.len().max(ours.len())).find(|&k| !same(k)) {
            panic!("kernel {n}: llvm-objdump's text differs from ours at {k}:\n{:?}\n{:?}\n{}", theirs.get(k), ours.get(k), l.asm);
        }

        // ... and our text assembles to our bytes.
        let s = dir.join(format!("{n}.s"));
        std::fs::write(&s, &l.asm).unwrap();
        let obj = dir.join(format!("{n}.o"));
        let bin_out = dir.join(format!("{n}.bin"));
        let mattr = if cpu == "gfx942" { "-mattr=+xnack" } else { "-mattr=-real-true16" };
        tool(&bin, "llvm-mc", &["-triple=amdgcn-amd-amdhsa", mcpu, mattr, "-filetype=obj", s.to_str().unwrap(), "-o", obj.to_str().unwrap()]);
        tool(&bin, "llvm-objcopy", &["-O", "binary", "--only-section=.text", obj.to_str().unwrap(), bin_out.to_str().unwrap()]);
        let assembled = std::fs::read(&bin_out).unwrap();
        assert_eq!(assembled, code, "kernel {n}: llvm-mc's bytes differ from ours\n{}", l.asm);

        // Level 3: the container and the descriptor.
        let ro = tool(&bin, "llvm-readobj", &["-h", "--dyn-syms", "--notes", path]);
        for want in [
            format!("Name: {name}.kd"),
            format!(".sgpr_count:     {}", k.meta.sgpr_count),
            format!(".vgpr_count:     {}", k.meta.vgpr_count),
            format!(".kernarg_segment_size: {}", k.meta.kernarg_segment_size),
            format!("amdhsa.target:   amdgcn-amd-amdhsa-unknown-{}", l.proc),
        ] {
            assert!(ro.contains(&want), "kernel {n}: llvm-readobj lacks `{want}`:\n{ro}");
        }
        let kd = tool(&bin, "llvm-objdump", &["-d", &format!("-{mcpu}"), "-j", ".rodata", path]);
        let gfx942 = cpu == "gfx942";
        let granule = k.meta.vgpr_count.max(1).div_ceil(8) * 8;
        let wants = if gfx942 {
            // The unified register file: accumulation registers after the VGPRs, rounded to 4.
            [
                format!(".amdhsa_accum_offset {}", k.meta.vgpr_count.max(1).div_ceil(4) * 4),
                format!(".amdhsa_kernarg_size {}", k.meta.kernarg_segment_size),
                format!(".amdhsa_next_free_sgpr {}", k.meta.sgpr_count.div_ceil(8) * 8),
            ]
        } else {
            [
                format!(".amdhsa_next_free_vgpr {granule}"),
                format!(".amdhsa_kernarg_size {}", k.meta.kernarg_segment_size),
                String::from(".amdhsa_wavefront_size32 1"),
            ]
        };
        for want in wants {
            assert!(kd.contains(&want), "kernel {n}: the descriptor lacks `{want}`:\n{kd}");
        }
    }
}
