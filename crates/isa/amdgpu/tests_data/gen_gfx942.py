#!/usr/bin/env python3
"""Builds the GFX942 (CDNA 3) opcode table and encoding goldens.

    python3 gen_gfx942.py ~/Desktop/llvm-project /opt/homebrew/opt/llvm/bin/llvm-mc

LLVM has no gfx942 copy of its big per-format MC tests, only gfx9 ones (gfx900 syntax). This
takes the instruction lines of llvm/test/MC/AMDGPU/gfx9_asm_<fmt>.s and gfx942_asm_features.s
(from the checkout, or from its git objects where the checkout is sparse), rewrites what
gfx942 spells differently, and assembles them with `llvm-mc -mcpu=gfx942`:

- `glc` and `slc` are `sc0` and `nt`;
- a VGPR tuple must start at an even register, so `v[1:2]` becomes `v[0:1]`.

Lines gfx942 rejects (instructions it doesn't have, literals in VOP3) are dropped. What the
assembler prints and encodes becomes:

- src/gfx942_ops.rs: every mnemonic seen, its format and its opcode, decoded from the bytes.
- tests_data/gfx942_goldens.txt: up to PER_NAME goldens per mnemonic and encoding, as
  `*<TAB>printed<TAB>hex` lines.

Skipped: SDWA, DPP, accumulation registers (`a0`), MFMA, and formats the backend doesn't emit.
"""
import os, re, subprocess, sys
from collections import OrderedDict, defaultdict

FILES = ["gfx9_asm_sop1", "gfx9_asm_sop2", "gfx9_asm_sopc", "gfx9_asm_sopk", "gfx9_asm_sopp",
         "gfx9_asm_smem", "gfx9_asm_vop1", "gfx9_asm_vop2", "gfx9_asm_vopc", "gfx9_asm_vop3",
         "gfx9_asm_vop3_e64", "gfx9_asm_vop3p", "gfx9_asm_ds", "gfx9_asm_flat", "gfx9_asm_mubuf",
         "gfx90a_asm_features", "gfx942_asm_features"]
PER_NAME = 8
# GFX9.4 instructions that gfx900, and so the gfx9 tests, don't have.
EXTRA = """
v_fma_mix_f32 v1, v2, v3, v4
v_fma_mix_f32 v1, -v2, |v3|, v4 op_sel:[1,0,0] op_sel_hi:[1,0,1]
v_fma_mixlo_f16 v1, v2, v3, v4
v_fma_mixlo_f16 v1, v2, s3, 1.0 op_sel_hi:[1,1,0] clamp
v_fma_mixhi_f16 v1, v2, v3, v4
v_fma_mixhi_f16 v1, v2, v3, v4 op_sel:[0,1,0] op_sel_hi:[1,1,1]
v_fmac_f32 v1, v2, v3
v_fmac_f32 v1, s2, v3
v_fmac_f32 v1, 0x12345, v3
v_fmac_f32_e64 v1, v2, s3
v_fmac_f64 v[2:3], v[4:5], v[6:7]
v_fmac_f64_e64 v[2:3], s[4:5], v[6:7]
v_pk_fma_f32 v[2:3], v[4:5], v[6:7], v[8:9]
v_pk_mul_f32 v[2:3], v[4:5], v[6:7]
v_pk_add_f32 v[2:3], v[4:5], v[6:7]
v_pk_mov_b32 v[2:3], v[4:5], v[6:7] op_sel:[1,0]
v_mov_b64 v[2:3], v[4:5]
v_mov_b64 v[2:3], s[4:5]
v_mov_b64 v[2:3], 1
v_lshl_add_u64 v[2:3], v[4:5], 3, v[6:7]
v_cvt_pkrtz_f16_f32 v1, v2, v3
v_xnor_b32 v1, v2, v3
v_mul_hi_u32 v1, s2, v3
v_mad_u64_u32 v[2:3], vcc, v4, v5, v[6:7]
v_mad_u64_u32 v[2:3], s[8:9], v4, s5, 0
v_mad_i64_i32 v[2:3], s[8:9], v4, v5, v[6:7]
buffer_inv
buffer_inv sc0
buffer_inv sc1
buffer_inv sc0 sc1
buffer_wbl2
buffer_wbl2 sc1
buffer_wbl2 sc0 sc1
buffer_wbinvl1_vol
global_load_dword v1, v[2:3], off sc0 sc1
global_store_dword v[2:3], v1, off sc0 sc1 nt
global_atomic_add v1, v[2:3], v4, off sc0
global_atomic_add v[2:3], v4, off sc1
global_atomic_add_f32 v1, v[2:3], v4, off sc0
global_atomic_add_f64 v[2:3], v[4:5], v[6:7], off sc0
global_atomic_max_f64 v[2:3], v[4:5], v[6:7], off sc0
flat_atomic_add_f32 v1, v[2:3], v4 sc0
ds_add_rtn_f64 v[2:3], v1, v[4:5]
ds_add_f64 v1, v[2:3]
scratch_load_dword v1, v2, off
scratch_load_dword v1, off, s3 offset:16
scratch_load_dword v1, off, off offset:16
scratch_load_dwordx4 v[4:7], v2, off offset:-32
scratch_store_dword v2, v1, off
scratch_store_dword off, v1, s3
scratch_store_dwordx4 off, v[4:7], off offset:32
s_waitcnt vmcnt(63) expcnt(7) lgkmcnt(15)
s_waitcnt vmcnt(17)
"""
# VOP3 instructions with a scalar destination (the VOP3B layout), and VOP2 ones that write a
# carry: their VOP3 form is VOP3B too.
VOP3B = {"v_add_co_u32", "v_sub_co_u32", "v_subrev_co_u32", "v_addc_co_u32", "v_subb_co_u32",
         "v_subbrev_co_u32", "v_mad_u64_u32", "v_mad_i64_i32", "v_div_scale_f32", "v_div_scale_f64"}
SKIP = re.compile(r"sdwa|dst_sel|src0_sel|src1_sel|dst_unused|quad_perm|row_|wave_|bound_ctrl|"
                  r"bank_mask|\ba\d+\b|\ba\[\d+:\d+\]|\bacc\b|cbsz|abid|blgp|\blds\b|\bidxen\b|"
                  r"\boffen\b|\baddr64\b|hwreg|sendmsg\(|\bneg_lo\b.*\bneg_lo\b")
SKIP_NAMES = re.compile(r"v_mfma|v_smfmac|v_accvgpr|buffer_(load|store|atomic)|s_buffer_|"
                        r"s_scratch_|s_atc_|s_dcache_|s_memrealtime|s_memtime|s_get_waveid|"
                        r"s_cbranch_join|s_setvskip|s_set_gpr_idx|v_interp|v_movrel|s_movrel|"
                        r"v_dot\d|v_pk_fmac|s_rfe|s_cbranch_g_fork|s_call_b64|global_load_lds|"
                        r"scratch_load_lds|flat_load_lds|v_cvt_scale|v_permlane|v_cvt_sr_|v_cvt_pk_fp8|v_cvt_pk_bf8|"
                        r"v_cvt_f32_fp8|v_cvt_f32_bf8|v_cvt_pk_f32_fp8|v_cvt_pk_f32_bf8")

def classify(b):
    """(format, opcode) from a GFX9 encoding's bytes, or None for formats we skip."""
    d = int.from_bytes(bytes(b[:4]), "little")
    if d >> 23 == 0b101111101: return "Sop1", (d >> 8) & 0xff
    if d >> 23 == 0b101111110: return "Sopc", (d >> 16) & 0x7f
    if d >> 23 == 0b101111111: return "Sopp", (d >> 16) & 0x7f
    if d >> 28 == 0b1011: return "Sopk", (d >> 23) & 0x1f
    if d >> 30 == 0b10: return "Sop2", (d >> 23) & 0x7f
    if d >> 26 == 0b110000: return "Smem", (d >> 18) & 0xff
    if d >> 23 == 0b110100111: return "Vop3p", (d >> 16) & 0x7f
    if d >> 26 == 0b110100:
        op = (d >> 16) & 0x3ff
        if op < 0x100: return "Vopc", op
        if op < 0x140: return "Vop2", op - 0x100
        if op < 0x1c0: return "Vop1", op - 0x140
        return "Vop3", op
    if d >> 26 == 0b110110: return "Ds", (d >> 17) & 0xff
    if d >> 26 == 0b110111:
        return ["Flat", "Scratch", "Global", None][(d >> 14) & 3], (d >> 18) & 0x7f
    if d >> 26 == 0b111000:
        # The cache writebacks and invalidates, which have no operands.
        return ("Mubuf", (d >> 18) & 0x7f) if d & 0x3fff == 0 and not any(b[4:]) else None
    if d >> 25 == 0b0111111: return "Vop1", (d >> 9) & 0xff
    if d >> 25 == 0b0111110: return "Vopc", (d >> 17) & 0xff
    if d >> 31 == 0: return "Vop2", (d >> 25) & 0x3f
    return None

SPECIAL = {"vcc_lo": 106, "vcc_hi": 107, "vcc": 106, "m0": 124, "exec_lo": 126, "exec_hi": 127,
           "exec": 126, "src_scc": 253, "flat_scratch": 102, "flat_scratch_lo": 102,
           "flat_scratch_hi": 103, "xnack_mask": 104}

def operands(printed):
    rest = printed.split(None, 1)[1] if " " in printed else ""
    parts = [p.strip() for p in rest.split(",")] if rest else []
    if parts:
        parts[-1] = parts[-1].split(" ")[0]
    return parts

def code(tok):
    m = re.fullmatch(r"([svt]|ttmp)(?:(\d+)|\[(\d+):\d+\])", tok)
    if m:
        n = int(m.group(2) or m.group(3))
        return {"s": n, "v": 256 + n, "ttmp": 108 + n}.get(m.group(1))
    return SPECIAL.get(tok)

E32, NOSUF, HEXIMM, DST_ONLY, SRC_ONLY, NO_OPS = 1, 2, 4, 8, 16, 32
DS_VDST, DS_ADDR, DS_DATA0, DS_DATA1, HEX0, NOSUF64 = 64, 128, 256, 512, 1024, 2048

def flags_of(fmt, printed, b):
    d = int.from_bytes(bytes(b[:4]), "little")
    ops = operands(printed)
    f = 0
    suffix = printed.split()[0]
    if fmt in ("Vop1", "Vop2", "Vopc"):
        vop3 = d >> 26 == 0b110100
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
    rel = f"llvm/test/MC/AMDGPU/{name}.s"
    if os.path.exists(os.path.join(llvm, rel)):
        return open(os.path.join(llvm, rel)).read()
    return subprocess.run(["git", "-C", llvm, "show", f"HEAD:{rel}"], capture_output=True, text=True, check=True).stdout

def even_tuple(m):
    lo, hi = int(m.group(1)), int(m.group(2))
    if hi > lo and lo % 2:
        lo, hi = lo - 1, hi - 1
    return f"v[{lo}:{hi}]"

def gfx942_input(line):
    """A gfx900 test line in gfx942 spelling."""
    line = line.split("//")[0].strip()
    line = re.sub(r"\bv\[(\d+):(\d+)\]", even_tuple, line)
    line = re.sub(r"\bglc\b", "sc0", line)
    line = re.sub(r"\bslc\b", "nt", line)
    return line

def assembled(mc, lines):
    """(printed, bytes) for each line llvm-mc accepts, in order."""
    out = subprocess.run([mc, "-triple=amdgcn-amd-amdhsa", "-mcpu=gfx942", "-show-encoding"],
                         input="\n".join(lines) + "\n", capture_output=True, text=True).stdout
    for l in out.splitlines():
        m = re.match(r"\s*(.*?)\s*;\s*encoding:\s*\[([^\]]*)\]", l)
        if m:
            yield re.sub(r"\s+", " ", m.group(1)), [int(x, 16) for x in m.group(2).split(",")]

def assembled_pairs(mc, lines):
    """(line, hex) for each line, one llvm-mc run per line batch, matched by order."""
    out = []
    for l in lines:
        pass
    res = subprocess.run([mc, "-triple=amdgcn-amd-amdhsa", "-mcpu=gfx942", "-show-encoding"],
                         input="\n".join(lines) + "\n", capture_output=True, text=True)
    enc = [re.match(r"\s*(.*?)\s*;\s*encoding:\s*\[([^\]]*)\]", l) for l in res.stdout.splitlines()]
    enc = [m for m in enc if m]
    printed = [re.sub(r"\s+", " ", m.group(1)) for m in enc]
    hexes = [bytes(int(x, 16) for x in m.group(2).split(",")).hex() for m in enc]
    # Every line here was printed by llvm-mc, so each assembles: the outputs are in order.
    if len(hexes) != len(lines):
        sys.exit(f"reassembly: {len(lines)} lines, {len(hexes)} encodings")
    return zip(lines, hexes)

def generate(llvm, mc):
    here = os.path.dirname(os.path.abspath(__file__))
    ops = OrderedDict()
    flags = defaultdict(int)
    ds_seen = set()
    goldens = defaultdict(list)
    for f in FILES + ["extra"]:
        lines = []
        text = EXTRA if f == "extra" else source(llvm, f)
        for l in text.splitlines():
            s = l.strip()
            if not s or s.startswith(("//", ";", ".")) or SKIP.search(s):
                continue
            lines.append(gfx942_input(s))
        lines = list(OrderedDict.fromkeys(lines))
        for printed, b in assembled(mc, lines):
            if SKIP.search(printed):
                continue
            c = classify(b)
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
                # A VOP2 carry instruction seen first in its VOP3B form.
                if prev[0] == "Vop3b" and fmt == "Vop2":
                    ops[name] = (fmt, op)
                elif not (prev[0] == "Vop2" and fmt == "Vop3b"):
                    sys.exit(f"{name}: {prev} and {(fmt, op)} in {f}")
            fl = flags_of(ops[name][0], printed, b)
            if fmt == "Ds":
                if name not in ds_seen and fl & (DS_VDST | DS_ADDR | DS_DATA0 | DS_DATA1):
                    ds_seen.add(name)
                    flags[name] |= fl
            elif fmt == "Sop1" and flags[name] & (DST_ONLY | SRC_ONLY | NO_OPS):
                pass
            else:
                flags[name] |= fl
            suffix = printed.split()[0][len(name):]
            goldens[(name, suffix)].append(f"*\t{printed}\t{bytes(b).hex()}")
    with open(os.path.join(here, "../src/gfx942_ops.rs"), "w") as out:
        out.write("// Generated by tests_data/gen_gfx942.py from LLVM's llvm/test/MC/AMDGPU/gfx9_asm_*.s,\n")
        out.write("// assembled for gfx942. Do not edit: rerun the script.\n\n")
        out.write("use crate::op::{Fmt, OpDesc};\n\n")
        out.write("/// Every GFX942 instruction the encoder knows: name, format, opcode.\n")
        out.write("pub(crate) const GFX942_OPS: &[OpDesc] = &[\n")
        for name, (fmt, op) in sorted(ops.items()):
            fl = f".f(0x{flags[name]:x})" if flags[name] else ""
            out.write(f"    OpDesc::new(\"{name}\", Fmt::{fmt}, 0x{op:x}){fl},\n")
        out.write("];\n")
    # Only goldens whose printed form assembles to the same bytes: a printed form can lose what
    # the input said (`v_nop_e64` prints as `v_nop`; unused bits of `s_waitcnt`).
    printed_all = sorted({l.split("\t")[1] for ls in goldens.values() for l in ls})
    again = dict(assembled_pairs(mc, printed_all))
    for key in goldens:
        goldens[key] = [l for l in goldens[key] if again.get(l.split("\t")[1]) == l.split("\t")[2]]
    n = 0
    with open(os.path.join(here, "gfx942_goldens.txt"), "w") as out:
        out.write("# GFX942 encodings: LLVM's llvm/test/MC/AMDGPU/gfx9_asm_*.s (Apache-2.0 WITH\n")
        out.write("# LLVM-exception) as llvm-mc -mcpu=gfx942 assembles them, via gen_gfx942.py.\n")
        out.write("# wave<TAB>printed<TAB>bytes.\n")
        for key in sorted(goldens):
            lines = list(OrderedDict.fromkeys(goldens[key]))
            k = min(PER_NAME, len(lines))
            for i in range(k):
                out.write(lines[i * len(lines) // k] + "\n")
                n += 1
    print(f"gfx942: {len(ops)} opcodes, {n} goldens", file=sys.stderr)

generate(sys.argv[1], sys.argv[2])
