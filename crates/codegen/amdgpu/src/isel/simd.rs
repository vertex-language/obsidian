//! Portable SIMD (`v32`, `v64`, `v128`). The hardware has no vector registers within a
//! thread: a vector is one, two or four dwords, and lane operations work on those.
//!
//! - 32- and 64-bit lanes are dwords and pairs of them.
//! - `f16` and `i16` lanes add, subtract, multiply (and `f16` fuses) two at a time, in the
//!   packed instructions. `bf16` goes through `f32`, like scalar `bf16`.
//! - `i8` lanes add and subtract four at a time, with the carries between bytes masked off.
//! - Bytes are moved with `v_perm_b32`, whose selector picks each byte of the result from
//!   eight: 0-3 are the second operand's, 4-7 the first one's, and 0x0c is a zero.
//! - Reductions run from lane 0 upwards, as on the other GPU targets.

use alloc::vec::Vec;

use obsidian_ir as ir;
use obsidian_ir::{Opcode, SimdLane, Type};

use super::{imm32, Isel, Val};
use crate::mir::{Class, Opnd};
use crate::AmdgpuError;

/// The width of one lane in bits.
fn lane_width(lane: SimdLane) -> u32 {
    lane.elem_type().fixed_bits().map_or(32, u32::from)
}

fn k(x: u32) -> Val {
    Val::Imm(x.into())
}

/// The scalar operation a lane-wise one does on every lane.
fn scalar_op(op: Opcode, float: bool) -> Opcode {
    match (op, float) {
        (Opcode::V128Add | Opcode::V128ReduceAdd, false) => Opcode::Add,
        (Opcode::V128Sub, false) => Opcode::Sub,
        (_, false) => Opcode::Mul,
        (Opcode::V128Add | Opcode::V128ReduceAdd, true) => Opcode::FAdd,
        (Opcode::V128Sub, true) => Opcode::FSub,
        (_, true) => Opcode::FMul,
    }
}

impl Isel<'_> {
    fn lane_of(&self, node: &ir::InstNode) -> Result<SimdLane, AmdgpuError> {
        SimdLane::from_raw(node.subop & 0x7f).ok_or_else(|| self.err("bad SimdLane"))
    }

    /// Four bytes picked from `hi` (4-7) and `lo` (0-3).
    fn perm(&mut self, hi: Val, lo: Val, sel: u32) -> Val {
        if let (Val::Imm(h), Val::Imm(l)) = (hi, lo) {
            let bytes = (h as u32 as u64) << 32 | l as u32 as u64;
            let pick = |s: u32| if s < 8 { (bytes >> (8 * s)) as u32 & 0xff } else { 0 };
            return k((0..4).fold(0, |r, i| r | pick(sel >> (8 * i) & 0xff) << (8 * i)));
        }
        if sel == 0x0302_0100 {
            return lo;
        }
        if sel == 0x0706_0504 {
            return hi;
        }
        self.valu("v_perm_b32", &[self.o(hi), self.o(lo), Opnd::Phys(imm32(sel))])
    }

    /// Lane `i` of `x`; what is above a narrow one means nothing.
    fn lane_get(&mut self, x: Val, lane: SimdLane, i: u32) -> Result<Val, AmdgpuError> {
        Ok(match lane_width(lane) {
            64 => Self::sub(x, 2 * i as u8, 2),
            32 => Self::part(x, i as u8),
            w => {
                let word = Self::part(x, (i * w / 32) as u8);
                self.bin(Opcode::ShrU, Type::I32, word, k(i * w % 32))?
            }
        })
    }

    /// The vector of lanes `vals`.
    fn lanes_pack(&mut self, lane: SimdLane, vals: &[Val]) -> Val {
        let words: Vec<Val> = match lane_width(lane) {
            64 => vals.iter().flat_map(|&x| [Self::part(x, 0), Self::part(x, 1)]).collect(),
            32 => vals.to_vec(),
            16 => vals.chunks(2).map(|p| self.perm(p[1], p[0], 0x0504_0100)).collect(),
            _ => vals
                .chunks(4)
                .map(|q| {
                    let (lo, hi) = (self.perm(q[1], q[0], 0x0c0c_0400), self.perm(q[3], q[2], 0x0c0c_0400));
                    self.perm(hi, lo, 0x0504_0100)
                })
                .collect(),
        };
        self.pack(&words)
    }

    /// The packed instruction `name` on one dword of each operand.
    fn packed(&mut self, name: &str, x: Val, y: Val) -> Val {
        let uses = [x, y].map(|x| {
            // (An inline constant would be in the low half only.)
            let x = if let Val::Imm(_) = x { self.in_vgprs(x, 1) } else { x };
            self.o(x)
        });
        self.valu(name, &uses)
    }

    /// `x op y` on four bytes: without their top bits no carry leaves a byte, and those are
    /// then put right.
    fn bytes_addsub(&mut self, add: bool, x: Val, y: Val) -> Result<Val, AmdgpuError> {
        use Opcode as O;
        const T: Type = Type::I32;
        const TOP: u32 = 0x8080_8080;
        let low = self.bin(O::And, T, y, k(!TOP))?;
        let (r, top) = if add {
            let a = self.bin(O::And, T, x, k(!TOP))?;
            (self.bin(O::Add, T, a, low)?, self.bin(O::Xor, T, x, y)?)
        } else {
            let a = self.bin(O::Or, T, x, k(TOP))?;
            let r = self.bin(O::Sub, T, a, low)?;
            let t = self.bin(O::Xor, T, x, y)?;
            (r, self.bin(O::Xor, T, t, k(TOP))?)
        };
        let top = self.bin(O::And, T, top, k(TOP))?;
        self.bin(O::Xor, T, r, top)
    }

    /// One lane of a reduction's `min` or `max`.
    fn lane_minmax(&mut self, max: bool, t: Type, signed: bool, x: Val, y: Val) -> Result<Val, AmdgpuError> {
        use Opcode as O;
        if t.is_float() {
            return Ok(self.fbin(if max { O::FMax } else { O::FMin }, t, x, y));
        }
        let op = match (max, signed) {
            (true, true) => O::MaxS,
            (true, false) => O::MaxU,
            (false, true) => O::MinS,
            (false, false) => O::MinU,
        };
        self.bin(op, t, x, y)
    }

    /// Each byte of the one dword `ix` as a `v_perm_b32` selector: itself below `limit` (4 or
    /// 8), else the one for a zero.
    fn selector(&mut self, ix: Val, limit: u32) -> Result<Val, AmdgpuError> {
        use Opcode as O;
        const T: Type = Type::I32;
        // The top bit of each byte with a bit at or above `limit`:
        let over = self.bin(O::And, T, ix, k((0x100 - limit) * 0x0101_0101))?;
        let t = self.bin(O::And, T, over, k(0x7f7f_7f7f))?;
        let t = self.bin(O::Add, T, t, k(0x7f7f_7f7f))?;
        let t = self.bin(O::Or, T, t, over)?;
        let t = self.bin(O::And, T, t, k(0x8080_8080))?;
        // ... as a mask of the whole byte.
        let up = self.bin(O::Shl, T, t, k(1))?;
        let down = self.bin(O::ShrU, T, t, k(7))?;
        let mask = self.bin(O::Sub, T, up, down)?;
        Ok(self.valu("v_bfi_b32", &[self.o(mask), Opnd::Phys(imm32(0x0c0c_0c0c)), self.o(ix)]))
    }

    /// Lowers `node` if it is a vector operation; `false` if not.
    pub(super) fn vec_inst(&mut self, v: ir::Value, node: &ir::InstNode) -> Result<bool, AmdgpuError> {
        use Opcode as O;
        let (a0, a1) = (ir::Value(node.args[0]), ir::Value(node.args[1]));
        let r = match node.op {
            O::V128Splat => {
                let lane = self.lane_of(node)?;
                let x = self.val(a0)?;
                let n = self.dwords(lane.vec_type())?;
                let word = match lane_width(lane) {
                    16 => self.perm(x, x, 0x0100_0100),
                    8 => self.perm(x, x, 0),
                    _ => x,
                };
                if lane_width(lane) == 64 {
                    let pair = [Self::part(word, 0), Self::part(word, 1)];
                    let dw: Vec<Val> = (0..usize::from(n)).map(|i| pair[i % 2]).collect();
                    self.pack(&dw)
                } else {
                    let dw: Vec<Val> = (0..n).map(|_| Self::part(word, 0)).collect();
                    self.pack(&dw)
                }
            }
            O::V128ExtractLane => {
                let lane = self.lane_of(node)?;
                let x = self.val(a0)?;
                self.lane_get(x, lane, node.aux16 as u32)?
            }
            O::V128ReplaceLane => {
                let lane = self.lane_of(node)?;
                let (x, y) = (self.val(a0)?, self.val(a1)?);
                let (i, w) = (node.aux16 as u32, lane_width(lane));
                let mut dw: Vec<Val> = (0..self.dwords(lane.vec_type())?).map(|i| Self::part(x, i)).collect();
                let at = (i * w / 32) as usize;
                match w {
                    64 => (dw[at], dw[at + 1]) = (Self::part(y, 0), Self::part(y, 1)),
                    32 => dw[at] = Self::part(y, 0),
                    _ => {
                        let (first, n) = (i * w % 32 / 8, w / 8);
                        let sel = (0..4).fold(0, |s, b| s | if (first..first + n).contains(&b) { 4 + b - first } else { b } << (8 * b));
                        dw[at] = self.perm(y, dw[at], sel);
                    }
                }
                self.pack(&dw)
            }
            O::V128Add | O::V128Sub | O::V128Mul | O::V128Fma => {
                let lane = self.lane_of(node)?;
                let t = lane.elem_type();
                let (x, y) = (self.val(a0)?, self.val(a1)?);
                let z = if node.op == O::V128Fma { Some(self.val(self.func.aux_value(node))?) } else { None };
                let n = self.dwords(lane.vec_type())?;
                let op = scalar_op(node.op, t.is_float());
                let mut out = Vec::new();
                if matches!(t, Type::F16 | Type::I16) || t == Type::I8 && op != O::Mul {
                    for i in 0..n {
                        let (a, b) = (Self::part(x, i), Self::part(y, i));
                        out.push(match (t, z) {
                            (Type::F16, Some(z)) => self.ffma(t, a, b, Self::part(z, i))?,
                            (Type::F16, _) => self.packed_f16(op, a, b),
                            (Type::I8, _) => self.bytes_addsub(op == O::Add, a, b)?,
                            _ => {
                                let name = match op {
                                    O::Add => "v_pk_add_u16",
                                    O::Sub => "v_pk_sub_u16",
                                    _ => "v_pk_mul_lo_u16",
                                };
                                self.packed(name, a, b)
                            }
                        });
                    }
                    self.pack(&out)
                } else {
                    for i in 0..u32::from(lane.lane_count()) {
                        let (a, b) = (self.lane_get(x, lane, i)?, self.lane_get(y, lane, i)?);
                        out.push(match z {
                            Some(z) => {
                                let c = self.lane_get(z, lane, i)?;
                                self.ffma(t, a, b, c)?
                            }
                            None if t.is_float() => self.fbin(op, t, a, b),
                            None => self.bin(op, t, a, b)?,
                        });
                    }
                    self.lanes_pack(lane, &out)
                }
            }
            O::V128Bitselect => {
                let (x, y) = (self.val(a0)?, self.val(a1)?);
                let m = self.val(self.func.aux_value(node))?;
                let n = self.dwords(node.ty)?;
                let r = self.vr(Class::V, n);
                for i in 0..n {
                    let uses = [self.o(Self::part(m, i)), self.o(Self::part(x, i)), self.o(Self::part(y, i))];
                    self.f.emit("v_bfi_b32", &[Opnd::Virt { r, lo: i, n: 1 }], &uses);
                }
                Self::whole(r, n)
            }
            O::V128Bitmask => {
                let lane = self.lane_of(node)?;
                let x = self.val(a0)?;
                let w = lane_width(lane);
                let mut sum = k(0);
                let t = Type::I32;
                for i in 0..self.dwords(lane.vec_type())? {
                    let word = Self::part(x, i);
                    let (bits, per) = match w {
                        64 if i % 2 == 0 => continue,
                        64 => (self.bin(O::ShrU, t, word, k(31))?, u32::from(i / 2)),
                        32 => (self.bin(O::ShrU, t, word, k(31))?, u32::from(i)),
                        16 => {
                            let b = self.bin(O::ShrU, t, word, k(15))?;
                            let b = self.bin(O::And, t, b, k(0x1_0001))?;
                            let h = self.bin(O::ShrU, t, b, k(15))?;
                            let b = self.bin(O::Or, t, b, h)?;
                            (self.bin(O::And, t, b, k(3))?, 2 * u32::from(i))
                        }
                        _ => {
                            let b = self.bin(O::ShrU, t, word, k(7))?;
                            let b = self.bin(O::And, t, b, k(0x0101_0101))?;
                            // Gathers the four bits in the top byte.
                            let b = self.bin(O::Mul, t, b, k(0x0102_0408))?;
                            (self.bin(O::ShrU, t, b, k(24))?, 4 * u32::from(i))
                        }
                    };
                    let bits = self.bin(O::Shl, t, bits, k(per))?;
                    sum = self.bin(O::Or, t, bits, sum)?;
                }
                sum
            }
            O::V128ReduceAdd | O::V128ReduceMin | O::V128ReduceMax => {
                let lane = self.lane_of(node)?;
                let t = lane.elem_type();
                let signed = node.subop & 0x80 != 0;
                let x = self.val(a0)?;
                let mut acc = self.lane_get(x, lane, 0)?;
                for i in 1..u32::from(lane.lane_count()) {
                    let e = self.lane_get(x, lane, i)?;
                    acc = match node.op {
                        O::V128ReduceAdd if t.is_float() => self.fbin(O::FAdd, t, acc, e),
                        O::V128ReduceAdd => self.bin(O::Add, t, acc, e)?,
                        op => self.lane_minmax(op == O::V128ReduceMax, t, signed, acc, e)?,
                    };
                }
                acc
            }
            O::V128Shuffle => {
                let (x, y) = (self.val(a0)?, self.val(a1)?);
                let n = self.dwords(node.ty)?;
                let count = 4 * usize::from(n);
                let at = node.aux16 as u16 as usize;
                let pool = |i: usize| self.func.const_pool.get(at + i).copied().unwrap_or(0).to_le_bytes();
                let from: Vec<u32> = pool(0).into_iter().chain(pool(1)).take(count).map(|i| u32::from(i) % (2 * count as u32)).collect();
                // Dword `s` of x ++ y.
                let src = |s: u32| if s < u32::from(n) { Self::part(x, s as u8) } else { Self::part(y, s as u8 - n) };
                let mut dw = Vec::new();
                for bytes in from.chunks(4) {
                    let mut words: Vec<u32> = Vec::new();
                    for i in bytes {
                        if !words.contains(&(i / 4)) {
                            words.push(i / 4);
                        }
                    }
                    // Two source dwords at first, then each further one merged in.
                    let second = words.get(1).copied();
                    let sel = bytes.iter().enumerate().fold(0, |s, (b, &i)| {
                        let pick = match i / 4 {
                            w if w == words[0] => i % 4,
                            w if Some(w) == second => 4 + i % 4,
                            _ => 0x0c,
                        };
                        s | pick << (8 * b)
                    });
                    let mut r = self.perm(src(second.unwrap_or(words[0])), src(words[0]), sel);
                    for &w in words.iter().skip(2) {
                        let sel = bytes.iter().enumerate().fold(0, |s, (b, &i)| s | if i / 4 == w { 4 + i % 4 } else { b as u32 } << (8 * b));
                        r = self.perm(src(w), r, sel);
                    }
                    dw.push(r);
                }
                self.pack(&dw)
            }
            O::V128Swizzle => {
                let (table, ix) = (self.val(a0)?, self.val(a1)?);
                let n = self.dwords(node.ty)?;
                let mut dw = Vec::new();
                for i in 0..n {
                    let ix = Self::part(ix, i);
                    let ix = self.in_vgprs(ix, 1);
                    let limit = if n == 1 { 4 } else { 8 };
                    let sel = self.selector(ix, limit)?;
                    let hi = if n == 1 { 0 } else { 1 };
                    let uses = [self.o(Self::part(table, hi)), self.o(Self::part(table, 0)), self.o(sel)];
                    let mut r = self.valu("v_perm_b32", &uses);
                    if n == 4 {
                        // Indices 8 to 15: the other half of the table.
                        let ix = self.bin(O::Xor, Type::I32, ix, k(0x0808_0808))?;
                        let sel = self.selector(ix, limit)?;
                        let uses = [self.o(Self::part(table, 3)), self.o(Self::part(table, 2)), self.o(sel)];
                        let up = self.valu("v_perm_b32", &uses);
                        r = self.bin(O::Or, Type::I32, r, up)?;
                    }
                    dw.push(r);
                }
                self.pack(&dw)
            }
            _ => return Ok(false),
        };
        self.def(v, r);
        Ok(true)
    }
}
