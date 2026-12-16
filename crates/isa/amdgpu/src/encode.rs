//! Stateless GFX11, GFX12 and GFX942 instruction encoding: one [`Inst`] to 4, 8, 12 or 16 bytes,
//! little-endian.

use alloc::vec::Vec;

use crate::inst::{is_carry, is_carry_out, is_cmpx, is_cndmask, is_madak, is_madmk, is_mix, Inst};
use crate::op::{Arch, Fmt, OpDesc};
use crate::operand::{code, Operand};

/// Why an instruction can't be encoded.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum EncodeError {
    /// Operand `pos` (in assembly order) has the wrong kind for its field.
    Operand { pos: usize, why: &'static str },
    /// Two different literals: an instruction has one literal dword.
    TwoLiterals,
    /// `e64` is false for an instruction with no 32-bit form, or a 32-bit form was asked for
    /// with modifiers or operands only VOP3 can encode.
    NoE32,
    /// A memory offset out of range for its field.
    Offset,
    /// A literal in a VOP3 or VOP3P instruction, which GFX9 can't encode.
    LiteralInVop3,
}

/// Appends the encoding of `inst` to `out`.
pub fn encode(inst: &Inst, out: &mut Vec<u8>) -> Result<(), EncodeError> {
    let mut e = Enc { inst, lit: None };
    let words = e.words()?;
    for w in words.iter().flatten() {
        out.extend_from_slice(&w.to_le_bytes());
    }
    if let Some(l) = e.lit {
        out.extend_from_slice(&l.to_le_bytes());
    }
    Ok(())
}

struct Enc<'a> {
    inst: &'a Inst,
    lit: Option<u32>,
}

impl Enc<'_> {
    fn op(&self, pos: usize) -> Operand {
        self.inst.ops[pos]
    }

    /// The register code of the instruction's generation: GFX9 numbers `m0` 124 and has no
    /// `null`.
    fn hw(&self, pos: usize, c: u16) -> Result<u16, EncodeError> {
        if !self.inst.op.arch().is_gfx9() {
            return Ok(c);
        }
        match c {
            code::M0 => Ok(124),
            code::NULL => Err(EncodeError::Operand { pos, why: "GFX9 has no `null`" }),
            _ => Ok(c),
        }
    }

    /// A 9-bit source field; records a literal.
    fn src9(&mut self, pos: usize) -> Result<u32, EncodeError> {
        let o = self.op(pos);
        if let Operand::Lit(v) = o {
            match self.lit {
                Some(l) if l != v => return Err(EncodeError::TwoLiterals),
                _ => self.lit = Some(v),
            }
        }
        if o == Operand::Off {
            return Err(EncodeError::Operand { pos, why: "`off` is not a source" });
        }
        Ok(u32::from(self.hw(pos, o.src_code())?))
    }

    /// An 8-bit scalar source field (SOP*): no VGPRs.
    fn ssrc8(&mut self, pos: usize) -> Result<u32, EncodeError> {
        if self.op(pos).is_vgpr() {
            return Err(EncodeError::Operand { pos, why: "a VGPR in a scalar source" });
        }
        self.src9(pos)
    }

    /// A 7-bit scalar destination field (SOP*, SMEM, VOP3B `sdst`).
    fn sdst7(&self, pos: usize) -> Result<u32, EncodeError> {
        match self.op(pos) {
            Operand::Reg { code: c, .. } if c < 128 => Ok(u32::from(self.hw(pos, c)?)),
            Operand::None => Ok(0),
            _ => Err(EncodeError::Operand { pos, why: "expected an SGPR destination" }),
        }
    }

    /// An 8-bit VGPR field (`vsrc1`, DS and FLAT registers).
    fn vgpr8(&self, pos: usize) -> Result<u32, EncodeError> {
        match self.op(pos) {
            Operand::Reg { code: c, .. } if c >= code::VGPR0 => Ok(u32::from(c - code::VGPR0)),
            Operand::None => Ok(0),
            _ => Err(EncodeError::Operand { pos, why: "expected a VGPR" }),
        }
    }

    /// An 8-bit vector destination field, which some instructions point at an SGPR
    /// (`v_readfirstlane_b32`, `v_readlane_b32`, VOPC `_e64`).
    fn vdst8(&self, pos: usize) -> Result<u32, EncodeError> {
        match self.op(pos) {
            Operand::Reg { code: c, .. } if c >= code::VGPR0 => Ok(u32::from(c - code::VGPR0)),
            Operand::Reg { code: c, .. } if c < 128 => Ok(u32::from(self.hw(pos, c)?)),
            Operand::None => Ok(0),
            _ => Err(EncodeError::Operand { pos, why: "expected a register destination" }),
        }
    }

    /// Checks that an implicit operand of a 32-bit form is VCC.
    fn implicit_vcc(&self, pos: usize) -> Result<(), EncodeError> {
        match self.op(pos) {
            Operand::Reg { code: code::VCC_LO, .. } | Operand::None => Ok(()),
            _ => Err(EncodeError::NoE32),
        }
    }

    fn words(&mut self) -> Result<[Option<u32>; 3], EncodeError> {
        let inst = self.inst;
        let d = inst.op.desc();
        let name = d.name;
        let m = &inst.m;
        let op = u32::from(d.code);
        let gfx12 = inst.op.arch() == Arch::Gfx12;
        if inst.op.arch().is_gfx9() && !matches!(d.fmt, Fmt::Sop1 | Fmt::Sop2 | Fmt::Sopc | Fmt::Sopk | Fmt::Sopp) {
            return self.words_gfx9();
        }
        let one = |w: u32| Ok([Some(w), None, None]);
        let two = |w0: u32, w1: u32| Ok([Some(w0), Some(w1), None]);
        // SMEM's opcode and cache policy.
        let smem = if gfx12 {
            0b11_1101 << 26 | op << 13 | u32::from(m.scope & 3) << 21 | u32::from(m.th & 3) << 23
        } else {
            0b11_1101 << 26 | op << 18 | u32::from(m.glc) << 14 | u32::from(m.dlc) << 13
        };
        match d.fmt {
            Fmt::Sop2 => {
                let (s1, s0, dst) = (self.ssrc8(2)?, self.ssrc8(1)?, self.sdst7(0)?);
                one(0b10 << 30 | op << 23 | dst << 16 | s1 << 8 | s0)
            }
            Fmt::Sop1 => {
                let (dst, src) = if d.has(OpDesc::DST_ONLY) {
                    (self.sdst7(0)?, 0)
                } else if d.has(OpDesc::SRC_ONLY) {
                    (0, self.ssrc8(0)?)
                } else if d.has(OpDesc::NO_OPS) {
                    (0, 0)
                } else {
                    (self.sdst7(0)?, self.ssrc8(1)?)
                };
                one(0b1_0111_1101 << 23 | dst << 16 | op << 8 | src)
            }
            Fmt::Sopc => {
                let (s1, s0) = (self.ssrc8(1)?, self.ssrc8(0)?);
                one(0b1_0111_1110 << 23 | op << 16 | s1 << 8 | s0)
            }
            Fmt::Sopk => {
                let dst = if inst.num_ops() > 0 { self.sdst7(0)? } else { 0 };
                one(0b1011 << 28 | op << 23 | dst << 16 | u32::from(m.simm))
            }
            Fmt::Sopp => one(0b1_0111_1111 << 23 | op << 16 | u32::from(m.simm)),
            Fmt::Smem if inst.num_ops() == 0 => {
                // Cache invalidates: `s_dcache_inv`, `s_gl1_inv`.
                two(smem, 0)
            }
            Fmt::Smem => {
                // `s_atc_probe` puts a 7-bit immediate where the data register goes.
                let sdata = match self.op(0) {
                    Operand::Const(c @ 128..=192) => u32::from(c - 128),
                    _ => self.sdst7(0)?,
                };
                let sbase = match self.op(1) {
                    Operand::Reg { code: c, .. } if c < 128 && c % 2 == 0 => u32::from(c) / 2,
                    _ => return Err(EncodeError::Operand { pos: 1, why: "expected an aligned SGPR pair" }),
                };
                let soffset = match self.op(2) {
                    Operand::None => u32::from(code::NULL),
                    _ => self.sdst7(2)?,
                };
                let bits = if gfx12 { 24 } else { 21 };
                if !(-(1 << (bits - 1))..1 << (bits - 1)).contains(&m.offset) {
                    return Err(EncodeError::Offset);
                }
                two(smem | sdata << 6 | sbase, soffset << 25 | (m.offset as u32 & ((1 << bits) - 1)))
            }
            Fmt::Vop1 | Fmt::Vop2 | Fmt::Vopc if !inst.e64 => {
                if !d.has(OpDesc::E32) || m.abs | m.neg | m.op_sel != 0 || m.clamp || m.omod != 0 {
                    return Err(EncodeError::NoE32);
                }
                match d.fmt {
                    Fmt::Vop1 => {
                        let (src0, vdst) = if inst.num_ops() == 0 { (0, 0) } else { (self.src9(1)?, self.vdst8(0)?) };
                        one(0b011_1111 << 25 | vdst << 17 | op << 9 | src0)
                    }
                    Fmt::Vop2 => {
                        // vdst, then src0 / vsrc1 at name-specific positions.
                        let (s0, s1) = if is_carry(name) {
                            self.implicit_vcc(1)?;
                            self.implicit_vcc(4)?;
                            (2, 3)
                        } else if is_madmk(name) {
                            self.src9(2)?;
                            (1, 3)
                        } else if is_madak(name) {
                            self.src9(3)?;
                            (1, 2)
                        } else {
                            if is_cndmask(name) {
                                self.implicit_vcc(3)?;
                            }
                            (1, 2)
                        };
                        let (src0, vsrc1, vdst) = (self.src9(s0)?, self.vgpr8(s1)?, self.vgpr8(0)?);
                        one(op << 25 | vdst << 17 | vsrc1 << 9 | src0)
                    }
                    _ => {
                        let first = if is_cmpx(name) { 0 } else {
                            self.implicit_vcc(0)?;
                            1
                        };
                        let (src0, vsrc1) = (self.src9(first)?, self.vgpr8(first + 1)?);
                        one(0b011_1110 << 25 | op << 17 | vsrc1 << 9 | src0)
                    }
                }
            }
            Fmt::Vop1 | Fmt::Vop2 | Fmt::Vopc | Fmt::Vop3 | Fmt::Vop3b => {
                let vop3_op = match d.fmt {
                    Fmt::Vopc => op,
                    Fmt::Vop2 => 0x100 + op,
                    Fmt::Vop1 => 0x180 + op,
                    _ => op,
                };
                let sdst = d.fmt == Fmt::Vop3b || (d.fmt == Fmt::Vop2 && is_carry(name));
                let ndst = inst.num_dsts();
                let vdst = if d.fmt == Fmt::Vopc && is_cmpx(name) {
                    u32::from(code::EXEC_LO)
                } else if ndst == 0 {
                    0
                } else {
                    self.vdst8(0)?
                };
                let mut src = [u32::from(code::ZERO); 3];
                for (i, s) in src.iter_mut().enumerate() {
                    let pos = ndst + i;
                    if pos < inst.ops.len() && !self.op(pos).is_none() {
                        *s = self.src9(pos)?;
                    }
                }
                let mid = if sdst {
                    self.sdst7(1)? << 8
                } else {
                    u32::from(m.op_sel & 0xf) << 11 | u32::from(m.abs & 7) << 8
                };
                two(
                    0b11_0101 << 26 | vop3_op << 16 | u32::from(m.clamp) << 15 | mid | vdst,
                    u32::from(m.neg & 7) << 29 | u32::from(m.omod & 3) << 27 | src[2] << 18 | src[1] << 9 | src[0],
                )
            }
            Fmt::Vop3p => {
                let vdst = self.vdst8(0)?;
                let mut src = [u32::from(code::ZERO); 3];
                for (i, s) in src.iter_mut().enumerate() {
                    if !self.op(1 + i).is_none() {
                        *s = self.src9(1 + i)?;
                    }
                }
                let hi = u32::from(m.op_sel_hi.unwrap_or(if is_mix(name) { 0 } else { 7 }));
                two(
                    0xcc << 24 | op << 16 | u32::from(m.clamp) << 15 | (hi >> 2 & 1) << 14 | u32::from(m.op_sel & 7) << 11
                        | u32::from(m.neg_hi & 7) << 8 | vdst,
                    u32::from(m.neg & 7) << 29 | (hi & 3) << 27 | src[2] << 18 | src[1] << 9 | src[0],
                )
            }
            Fmt::Ds => {
                let mut f = [0u32; 4]; // vdst, addr, data0, data1
                let mut pos = 0;
                for (i, bit) in [OpDesc::DS_VDST, OpDesc::DS_ADDR, OpDesc::DS_DATA0, OpDesc::DS_DATA1].into_iter().enumerate() {
                    if d.has(bit) {
                        f[i] = self.vgpr8(pos)?;
                        pos += 1;
                    }
                }
                let offset = if name.contains("2addr") {
                    if !(0..256).contains(&m.offset) {
                        return Err(EncodeError::Offset);
                    }
                    u32::from(m.offset1) << 8 | m.offset as u32
                } else {
                    if !(0..65536).contains(&m.offset) {
                        return Err(EncodeError::Offset);
                    }
                    m.offset as u32
                };
                two(
                    0b11_0110 << 26 | op << 18 | u32::from(m.gds) << 17 | offset,
                    f[0] << 24 | f[3] << 16 | f[2] << 8 | f[1],
                )
            }
            Fmt::Mubuf => two(0b11_1000 << 26 | op << 18, 0),
            Fmt::Global if inst.num_ops() == 0 => {
                // `global_inv`, `global_wb`, `global_wbinv`.
                let w0 = 0b11_1011 << 26 | 2 << 24 | op << 14 | u32::from(code::NULL);
                Ok([Some(w0), Some(u32::from(m.scope & 3) << 18 | u32::from(m.th & 7) << 20), Some(0)])
            }
            Fmt::Flat | Fmt::Global | Fmt::Scratch => {
                let seg = match d.fmt {
                    Fmt::Flat => 0,
                    Fmt::Scratch => 1,
                    _ => 2,
                };
                let has_saddr = d.fmt != Fmt::Flat;
                let n = inst.num_ops();
                let load = name.contains("_load_");
                // `global_load_addtid_b32 vdst, saddr`: the address is the lane ID.
                let addtid = name.contains("addtid");
                let base = if has_saddr { 3 } else { 2 } - usize::from(addtid);
                let has_vdst = load || n > base;
                let mut pos = 0;
                let vdst = if has_vdst {
                    pos += 1;
                    self.vgpr8(0)?
                } else {
                    0
                };
                let (addr, sve) = match self.op(pos) {
                    _ if addtid => (0, 0),
                    Operand::Off => (0, 0),
                    _ => (self.vgpr8(pos)?, 1),
                };
                pos += usize::from(!addtid);
                let data = if load {
                    0
                } else {
                    pos += 1;
                    self.vgpr8(pos - 1)?
                };
                let saddr = if has_saddr {
                    match self.op(pos) {
                        Operand::Off | Operand::None => u32::from(code::NULL),
                        _ => self.sdst7(pos)?,
                    }
                } else {
                    u32::from(code::NULL)
                };
                let range = match d.fmt {
                    _ if gfx12 => -(1 << 23)..1 << 23,
                    Fmt::Flat => 0..4096,
                    _ => -4096..4096,
                };
                if !range.contains(&m.offset) {
                    return Err(EncodeError::Offset);
                }
                let sve = if d.fmt == Fmt::Scratch { sve } else { 0 };
                if gfx12 {
                    return Ok([
                        Some(0b11_1011 << 26 | seg << 24 | op << 14 | saddr),
                        Some(data << 23 | u32::from(m.th & 7) << 20 | u32::from(m.scope & 3) << 18 | sve << 17 | vdst),
                        Some((m.offset as u32) << 8 | addr),
                    ]);
                }
                two(
                    0b11_0111 << 26 | op << 18 | seg << 16 | u32::from(m.slc) << 15 | u32::from(m.glc) << 14
                        | u32::from(m.dlc) << 13 | (m.offset as u32 & 0x1fff),
                    vdst << 24 | sve << 23 | saddr << 16 | data << 8 | addr,
                )
            }
        }
    }

    /// The GFX9 encodings of everything but the scalar ALU formats, which are GFX11's. On
    /// GFX942 the cache bits are `sc0` (in `glc`'s place), `nt` (`slc`'s) and `sc1` (kept in
    /// [`Mods::dlc`](crate::Mods)).
    fn words_gfx9(&mut self) -> Result<[Option<u32>; 3], EncodeError> {
        let inst = self.inst;
        let d = inst.op.desc();
        let name = d.name;
        let m = &inst.m;
        let op = u32::from(d.code);
        let one = |w: u32| Ok([Some(w), None, None]);
        let two = |w0: u32, w1: u32| Ok([Some(w0), Some(w1), None]);
        let (sc0, nt, sc1) = (u32::from(m.glc), u32::from(m.slc), u32::from(m.dlc));
        match d.fmt {
            Fmt::Smem => {
                let sdata = self.sdst7(0)?;
                let sbase = match self.op(1) {
                    Operand::Reg { code: c, .. } if c < 128 && c % 2 == 0 => u32::from(c) / 2,
                    _ => return Err(EncodeError::Operand { pos: 1, why: "expected an aligned SGPR pair" }),
                };
                if !(-(1 << 20)..1 << 20).contains(&m.offset) {
                    return Err(EncodeError::Offset);
                }
                let offset = m.offset as u32 & 0x1f_ffff;
                // An SGPR offset alone goes where the immediate would; with an immediate too,
                // in the high bits (`soe`).
                let (imm, soe, w1) = match self.op(2) {
                    Operand::None => (1, 0, offset),
                    _ if m.offset == 0 => (0, 0, self.sdst7(2)?),
                    _ => (1, 1, self.sdst7(2)? << 25 | offset),
                };
                two(0b11_0000 << 26 | op << 18 | imm << 17 | sc0 << 16 | soe << 14 | sdata << 6 | sbase, w1)
            }
            Fmt::Vop1 | Fmt::Vop2 | Fmt::Vopc if !inst.e64 => {
                if !d.has(OpDesc::E32) || m.abs | m.neg | m.op_sel != 0 || m.clamp || m.omod != 0 {
                    return Err(EncodeError::NoE32);
                }
                match d.fmt {
                    Fmt::Vop1 => {
                        let (src0, vdst) = if inst.num_ops() == 0 { (0, 0) } else { (self.src9(1)?, self.vdst8(0)?) };
                        one(0b011_1111 << 25 | vdst << 17 | op << 9 | src0)
                    }
                    Fmt::Vop2 => {
                        let (s0, s1) = if is_carry(name) {
                            self.implicit_vcc(1)?;
                            self.implicit_vcc(4)?;
                            (2, 3)
                        } else if is_carry_out(name) {
                            self.implicit_vcc(1)?;
                            (2, 3)
                        } else if is_madmk(name) {
                            self.src9(2)?;
                            (1, 3)
                        } else if is_madak(name) {
                            self.src9(3)?;
                            (1, 2)
                        } else {
                            if is_cndmask(name) {
                                self.implicit_vcc(3)?;
                            }
                            (1, 2)
                        };
                        let (src0, vsrc1, vdst) = (self.src9(s0)?, self.vgpr8(s1)?, self.vgpr8(0)?);
                        one(op << 25 | vdst << 17 | vsrc1 << 9 | src0)
                    }
                    _ => {
                        self.implicit_vcc(0)?;
                        let (src0, vsrc1) = (self.src9(1)?, self.vgpr8(2)?);
                        one(0b011_1110 << 25 | op << 17 | vsrc1 << 9 | src0)
                    }
                }
            }
            Fmt::Vop1 | Fmt::Vop2 | Fmt::Vopc | Fmt::Vop3 | Fmt::Vop3b => {
                let vop3_op = match d.fmt {
                    Fmt::Vop2 => 0x100 + op,
                    Fmt::Vop1 => 0x140 + op,
                    _ => op,
                };
                let sdst = d.fmt == Fmt::Vop3b || (d.fmt == Fmt::Vop2 && (is_carry(name) || is_carry_out(name)));
                let ndst = inst.num_dsts();
                let vdst = if ndst == 0 { 0 } else { self.vdst8(0)? };
                // Unused sources are 0 (`s0`), where GFX11 writes inline 0.
                let mut src = [0u32; 3];
                for (i, s) in src.iter_mut().enumerate() {
                    let pos = ndst + i;
                    if pos < inst.ops.len() && !self.op(pos).is_none() {
                        *s = self.src9(pos)?;
                    }
                }
                if self.lit.is_some() {
                    return Err(EncodeError::LiteralInVop3);
                }
                let mid = if sdst {
                    self.sdst7(1)? << 8
                } else {
                    u32::from(m.op_sel & 0xf) << 11 | u32::from(m.abs & 7) << 8
                };
                two(
                    0b11_0100 << 26 | vop3_op << 16 | u32::from(m.clamp) << 15 | mid | vdst,
                    u32::from(m.neg & 7) << 29 | u32::from(m.omod & 3) << 27 | src[2] << 18 | src[1] << 9 | src[0],
                )
            }
            Fmt::Vop3p => {
                let vdst = self.vdst8(0)?;
                let mut src = [0u32; 3];
                for (i, s) in src.iter_mut().enumerate() {
                    if !self.op(1 + i).is_none() {
                        *s = self.src9(1 + i)?;
                    }
                }
                if self.lit.is_some() {
                    return Err(EncodeError::LiteralInVop3);
                }
                let hi = u32::from(m.op_sel_hi.unwrap_or(if is_mix(name) { 0 } else { 7 }));
                two(
                    0b1_1010_0111 << 23 | op << 16 | u32::from(m.clamp) << 15 | (hi >> 2 & 1) << 14 | u32::from(m.op_sel & 7) << 11
                        | u32::from(m.neg_hi & 7) << 8 | vdst,
                    u32::from(m.neg & 7) << 29 | (hi & 3) << 27 | src[2] << 18 | src[1] << 9 | src[0],
                )
            }
            Fmt::Ds => {
                let mut f = [0u32; 4];
                let mut pos = 0;
                for (i, bit) in [OpDesc::DS_VDST, OpDesc::DS_ADDR, OpDesc::DS_DATA0, OpDesc::DS_DATA1].into_iter().enumerate() {
                    if d.has(bit) {
                        f[i] = self.vgpr8(pos)?;
                        pos += 1;
                    }
                }
                let offset = if name.contains("read2") || name.contains("write2") || name.contains("xchg2") {
                    if !(0..256).contains(&m.offset) {
                        return Err(EncodeError::Offset);
                    }
                    u32::from(m.offset1) << 8 | m.offset as u32
                } else {
                    if !(0..65536).contains(&m.offset) {
                        return Err(EncodeError::Offset);
                    }
                    m.offset as u32
                };
                two(0b11_0110 << 26 | op << 17 | u32::from(m.gds) << 16 | offset, f[0] << 24 | f[3] << 16 | f[2] << 8 | f[1])
            }
            Fmt::Mubuf => two(0b11_1000 << 26 | op << 18 | nt << 17 | sc1 << 15 | sc0 << 14, 0),
            Fmt::Flat | Fmt::Global | Fmt::Scratch => {
                let seg = match d.fmt {
                    Fmt::Flat => 0,
                    Fmt::Scratch => 1,
                    _ => 2,
                };
                let has_saddr = d.fmt != Fmt::Flat;
                let n = inst.num_ops();
                let load = name.contains("_load_");
                let base = if has_saddr { 3 } else { 2 };
                let has_vdst = load || n > base;
                let mut pos = 0;
                let vdst = if has_vdst {
                    pos += 1;
                    self.vgpr8(0)?
                } else {
                    0
                };
                let (addr, sve) = match self.op(pos) {
                    Operand::Off => (0, 0),
                    _ => (self.vgpr8(pos)?, 1),
                };
                pos += 1;
                let data = if load {
                    0
                } else {
                    pos += 1;
                    self.vgpr8(pos - 1)?
                };
                // `off` is 0x7f; flat has no field.
                let saddr = match (has_saddr, self.op(pos)) {
                    (false, _) => 0,
                    (true, Operand::Off | Operand::None) => 0x7f,
                    (true, _) => self.sdst7(pos)?,
                };
                let range = if d.fmt == Fmt::Flat { 0..4096 } else { -4096..4096 };
                if !range.contains(&m.offset) {
                    return Err(EncodeError::Offset);
                }
                let sve = if d.fmt == Fmt::Scratch { sve } else { 0 };
                two(
                    0b11_0111 << 26 | sc1 << 25 | op << 18 | nt << 17 | sc0 << 16 | seg << 14 | sve << 13 | (m.offset as u32 & 0x1fff),
                    vdst << 24 | saddr << 16 | data << 8 | addr,
                )
            }
            Fmt::Sop1 | Fmt::Sop2 | Fmt::Sopc | Fmt::Sopk | Fmt::Sopp => unreachable!("encoded as on GFX11"),
        }
    }

}
