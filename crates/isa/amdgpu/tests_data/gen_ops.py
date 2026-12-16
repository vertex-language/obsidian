#!/usr/bin/env python3
"""Builds the opcode tables and encoding goldens from LLVM's MC tests.

    python3 gen_ops.py ~/Desktop/llvm-project

Reads llvm/test/MC/AMDGPU/gfx<N>_asm_<fmt>.s (from the checkout, or from its git objects
where the checkout is sparse), where each test is an input line and a `// GFX11:` /
`// W32:` / `// W64:` check holding the printed form and its bytes. Writes for gfx11 and gfx12:

- src/gfx<N>_ops.rs: every mnemonic seen, its format and its opcode, decoded from the
  bytes. A mnemonic whose goldens disagree on format or opcode stops the script.
- tests_data/gfx<N>_goldens.txt: up to PER_NAME goldens per mnemonic and encoding, spread
  evenly over the file, as `wave<TAB>printed<TAB>hex` lines. The printed form is the
  canonical one (new names, explicit `_e32` / `_e64`), so the tests parse and print that.

Skipped: true16 operands (`v1.l`), DPP, VOPD, and formats and instructions the backend does not emit.
"""
import os, re, subprocess, sys
from collections import OrderedDict, defaultdict

FILES = {
    11: ["sop1", "sop2", "sopc", "sopk", "sopp", "smem", "vop1", "vop2", "vopc", "vopcx",
         "vop3", "vop3_from_vop1", "vop3_from_vop2", "vop3_from_vopc", "vop3_from_vopcx",
         "vop3p", "ds", "flat", "mubuf"],
    12: ["sop1", "sop2", "sopc", "sopk", "sopp", "smem", "vop1-fake16", "vop2-fake16",
         "vopc-fake16", "vopcx-fake16", "vop3-fake16", "vop3_from_vop1-fake16",
         "vop3_from_vop2-fake16", "vop3c-fake16", "vop3cx-fake16", "vop3p", "ds", "vflat"],
}
PER_NAME = 8
# Native VOP3 instructions with a scalar destination (the VOP3B layout).
VOP3B = {"v_add_co_u32", "v_sub_co_u32", "v_subrev_co_u32", "v_mad_u64_u32", "v_mad_i64_i32", "v_mad_co_u64_u32", "v_mad_co_i64_i32",
         "v_div_scale_f32", "v_div_scale_f64", "v_add_co_ci_u32", "v_sub_co_ci_u32",
         "v_subrev_co_ci_u32"}
# GFX12 instructions with a layout of their own, which the backend does not emit.
SKIP_NAMES = re.compile(r"s_prefetch_|s_buffer_prefetch_|s_fma[am]k_|v_s_\w+_f16|ds_bvh_stack_push")
SKIP = re.compile(r"\bv\d+\.[lh]\b|\bv\[\d+:\d+\]\.[lh]|dpp|quad_perm|row_|::|\bfi:|bound_ctrl")

def classify(b, gen):
    """(format, opcode) from an encoding's bytes, or None for formats we skip."""
    d = int.from_bytes(bytes(b[:4]), "little")
    if d >> 23 == 0b101111101: return "Sop1", (d >> 8) & 0xff
    if d >> 23 == 0b101111110: return "Sopc", (d >> 16) & 0x7f
    if d >> 23 == 0b101111111: return "Sopp", (d >> 16) & 0x7f
    if d >> 28 == 0b1011: return "Sopk", (d >> 23) & 0x1f
    if d >> 30 == 0b10: return "Sop2", (d >> 23) & 0x7f
    if d >> 26 == 0b111101: return "Smem", (d >> 18) & 0xff if gen == 11 else (d >> 13) & 0x3f
    if d >> 26 == 0b110101:
        op = (d >> 16) & 0x3ff
        if op < 0x100: return "Vopc", op
        if op < 0x180: return "Vop2", op - 0x100
        if op < 0x200: return "Vop1", op - 0x180
        return "Vop3", op
    if d >> 24 == 0xcc: return "Vop3p", (d >> 16) & 0x7f
    if d >> 26 == 0b110110: return "Ds", (d >> 18) & 0xff
    if gen == 12 and d >> 26 == 0b111011:
        return ["Flat", "Scratch", "Global", None][(d >> 24) & 3], (d >> 14) & 0x7f
    if gen == 11 and d >> 26 == 0b110111:
        seg = (d >> 16) & 3
        return ["Flat", "Scratch", "Global", None][seg], (d >> 18) & 0x7f
    if gen == 11 and d >> 26 == 0b111000:
        # The cache invalidates, which have no operands. Buffer accesses are not emitted.
        return ("Mubuf", (d >> 18) & 0xff) if d & 0x3ffff == 0 and not any(b[4:]) else None
    if d >> 25 == 0b0111111: return "Vop1", (d >> 9) & 0xff
    if d >> 25 == 0b0111110: return "Vopc", (d >> 17) & 0xff
    if d >> 31 == 0: return "Vop2", (d >> 25) & 0x3f
    return None

SPECIAL = {"vcc_lo": 106, "vcc_hi": 107, "vcc": 106, "null": 124, "m0": 125, "exec_lo": 126,
           "exec_hi": 127, "exec": 126, "src_scc": 253}

def operands(printed):
    """The comma-separated operands of a printed instruction, without trailing modifiers."""
    rest = printed.split(None, 1)[1] if " " in printed else ""
    parts = [p.strip() for p in rest.split(",")] if rest else []
    if parts:
        parts[-1] = parts[-1].split(" ")[0]
    return parts

def code(tok):
    """The 9-bit operand code of a register token, or None."""
    m = re.fullmatch(r"([svt]|ttmp)(?:(\d+)|\[(\d+):\d+\])", tok)
    if m:
        n = int(m.group(2) or m.group(3))
        return {"s": n, "v": 256 + n, "ttmp": 108 + n}.get(m.group(1))
    return SPECIAL.get(tok)

# OpDesc flag bits, mirrored in src/op.rs.
E32, NOSUF, HEXIMM, DST_ONLY, SRC_ONLY, NO_OPS = 1, 2, 4, 8, 16, 32
DS_VDST, DS_ADDR, DS_DATA0, DS_DATA1, HEX0, NOSUF64 = 64, 128, 256, 512, 1024, 2048

def flags_of(fmt, printed, b):
    d = int.from_bytes(bytes(b[:4]), "little")
    ops = operands(printed)
    f = 0
    suffix = printed.split()[0]
    if fmt in ("Vop1", "Vop2", "Vopc"):
        vop3 = d >> 26 == 0b110101
        f |= 0 if vop3 else E32
        if not suffix.endswith(("_e32", "_e64")):
            f |= NOSUF64 if vop3 else NOSUF
    if fmt in ("Sopp", "Sopk") and ops and ops[-1].startswith("0x"):
        f |= HEXIMM | (HEX0 if ops[-1] == "0x0" else 0)
    if fmt == "Sop1":
        if not ops:
            f |= NO_OPS
        elif len(ops) == 1 and code(ops[0]) is not None:
            c = code(ops[0])
            dst, src = (d >> 16) & 0x7f == c, d & 0xff == c
            # (`s0` could be either field: another test tells.)
            f |= 0 if dst and src else DST_ONLY if dst else SRC_ONLY
        elif len(ops) == 1:
            f |= SRC_ONLY
    if fmt == "Ds":
        regs = [code(o) for o in ops]
        if all(r is not None and r >= 256 for r in regs) and len(set(regs)) == len(regs):
            fields = [(b[7], DS_VDST), (b[4], DS_ADDR), (b[5], DS_DATA0), (b[6], DS_DATA1)]
            hits = [[bit for byte, bit in fields if byte == r - 256] for r in regs]
            if all(len(h) == 1 for h in hits):
                for h in hits:
                    f |= h[0]
    return f

def base_name(asm):
    m = asm.split()[0]
    for suf in ("_e32", "_e64"):
        if m.endswith(suf): return m[: -len(suf)]
    return m

def source(llvm, name):
    rel = f"llvm/test/MC/AMDGPU/{name}"
    if os.path.exists(os.path.join(llvm, rel)):
        return open(os.path.join(llvm, rel)).read()
    return subprocess.run(["git", "-C", llvm, "show", f"HEAD:{rel}"], capture_output=True, text=True, check=True).stdout

def tests(text, gen):
    """Yields (wave, input, printed, bytes) for each check with an encoding."""
    last_input = None
    for line in text.splitlines():
        line = line.rstrip("\n")
        s = line.strip()
        if not s or s.startswith("//") and "encoding:" not in s:
            continue
        if not s.startswith("//"):
            last_input = s
            continue
        m = re.match(r"//\s*(GFX|GFX11|GFX12|GFX1200|W32|W64):\s*(.*?)\s*;?\s*encoding:\s*\[([^\]]*)\]", s)
        if not m or last_input is None:
            continue
        wave = {"W32": "32", "W64": "64"}.get(m.group(1), "*")
        printed = m.group(2).rstrip("; ").strip() or last_input
        printed = re.sub(r"\s+", " ", printed)
        yield wave, re.sub(r"\s+", " ", last_input), printed, [int(x, 16) for x in m.group(3).split(",")]

def generate(llvm, gen):
    here = os.path.dirname(os.path.abspath(__file__))
    ops = OrderedDict()            # name -> (fmt, op)
    flags = defaultdict(int)       # name -> OpDesc flags
    ds_seen = set()
    goldens = defaultdict(list)    # (name, suffix) -> [line]
    for f in FILES[gen]:
        for wave, inp, printed, b in tests(source(llvm, f"gfx{gen}_asm_{f}.s"), gen):
            if SKIP.search(printed) or SKIP.search(inp):
                continue
            c = classify(b, gen)
            if c is None or c[0] is None:
                continue
            fmt, op = c
            name = base_name(printed)
            if SKIP_NAMES.match(name):
                continue
            if fmt == "Vop3" and name in VOP3B:
                fmt = "Vop3b"
            prev = ops.setdefault(name, (fmt, op))
            if prev != (fmt, op):
                sys.exit(f"{name}: {prev} and {(fmt, op)} in {f}")
            fl = flags_of(fmt, printed, b)
            if fmt == "Ds":
                # Take the layout from the first golden whose registers are all distinct.
                if name not in ds_seen and fl & (DS_VDST | DS_ADDR | DS_DATA0 | DS_DATA1):
                    ds_seen.add(name)
                    flags[name] |= fl
            elif fmt == "Sop1" and flags[name] & (DST_ONLY | SRC_ONLY | NO_OPS):
                pass
            else:
                flags[name] |= fl
            suffix = printed.split()[0][len(name):]
            goldens[(name, suffix)].append(f"{wave}\t{printed}\t{bytes(b).hex()}")
    with open(os.path.join(here, f"../src/gfx{gen}_ops.rs"), "w") as out:
        out.write(f"// Generated by tests_data/gen_ops.py from LLVM's llvm/test/MC/AMDGPU/gfx{gen}_asm_*.s.\n")
        out.write("// Do not edit: rerun the script.\n\n")
        out.write("use crate::op::{Fmt, OpDesc};\n\n")
        out.write(f"/// Every GFX{gen} instruction the encoder knows: name, format, opcode.\n")
        out.write(f"pub(crate) const GFX{gen}_OPS: &[OpDesc] = &[\n")
        for name, (fmt, op) in sorted(ops.items()):
            fl = f".f(0x{flags[name]:x})" if flags[name] else ""
            out.write(f"    OpDesc::new(\"{name}\", Fmt::{fmt}, 0x{op:x}){fl},\n")
        out.write("];\n")
    n = 0
    with open(os.path.join(here, f"gfx{gen}_goldens.txt"), "w") as out:
        out.write(f"# GFX{gen} encodings from LLVM's llvm/test/MC/AMDGPU/gfx{gen}_asm_*.s (Apache-2.0 WITH\n")
        out.write("# LLVM-exception), via gen_ops.py. wave<TAB>printed<TAB>bytes, where wave is 32, 64\n")
        out.write("# or * for both.\n")
        for key in sorted(goldens):
            lines = list(OrderedDict.fromkeys(goldens[key]))
            k = min(PER_NAME, len(lines))
            for i in range(k):
                out.write(lines[i * len(lines) // k] + "\n")
                n += 1
    print(f"gfx{gen}: {len(ops)} opcodes, {n} goldens", file=sys.stderr)

for gen in FILES:
    generate(sys.argv[1], gen)
