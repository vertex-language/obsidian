//! What the kernel starts with: kernel arguments, hidden arguments and IDs.

use alloc::vec;
use alloc::vec::Vec;

use obsidian_ir as ir;
use obsidian_ir::{MemSpace, Type};
use obsidian_isa_amdgpu::{code, Operand};

use super::{imm32, Isel, Val};
use crate::mir::{Class, Opnd};
use crate::AmdgpuError;

impl Isel<'_> {
    pub(super) fn kernarg_ptr(&mut self) -> Opnd {
        let r = *self.kernarg.get_or_insert_with(|| self.f.fixed(Class::S, 2, 0));
        Self::dst(r, 2)
    }

    /// A scalar load of `size` bytes (1, 2, 4, 8 or 16) at `off` in the kernarg segment.
    pub(super) fn kernarg_load(&mut self, off: u32, size: u32, signed: bool) -> Val {
        let base = self.kernarg_ptr();
        if size >= 8 {
            let (op, w) = if size == 16 { ("s_load_b128", 4) } else { ("s_load_b64", 2) };
            let r = self.vr(Class::S, w);
            self.f.emit(op, &[Self::dst(r, w)], &[base]).m.offset = off as i32;
            return Self::whole(r, w);
        }
        let word = off & !3;
        let r = self.vr(Class::S, 1);
        self.f.emit("s_load_b32", &[Self::dst(r, 1)], &[base]).m.offset = word as i32;
        if size == 4 {
            return Self::whole(r, 1);
        }
        let shift = (off - word) * 8;
        let out = self.vr(Class::S, 1);
        let (op, imm) = if shift == 0 && !signed {
            ("s_and_b32", imm32((1u32 << (size * 8)) - 1))
        } else {
            (if signed { "s_bfe_i32" } else { "s_bfe_u32" }, Operand::Lit(shift | (size * 8) << 16))
        };
        // Emitted by `flush_extracts`, after the other loads of the batch, so that one wait
        // covers them all.
        self.extracts.push((op, out, r, imm));
        Self::whole(out, 1)
    }

    /// The field extractions of the narrow kernel arguments loaded so far.
    pub(super) fn flush_extracts(&mut self) {
        for (op, out, r, imm) in core::mem::take(&mut self.extracts) {
            self.f.emit(op, &[Self::dst(out, 1)], &[Self::dst(r, 1), Opnd::Phys(imm)]);
        }
    }

    /// Sets up the registers the hardware fills, and loads the kernel arguments and hidden
    /// arguments used, at the top of the kernel.
    pub(super) fn prologue(&mut self) -> Result<(), AmdgpuError> {
        let lay = self.layout;
        let mut sys = lay.user_sgpr_count as u16;
        if self.gfx12() {
            // X in `ttmp9`, Y and Z in the halves of `ttmp7`.
            let ttmp = |n: u16| Opnd::Phys(Operand::special(code::TTMP0 + n));
            let get = [
                ("s_mov_b32", ttmp(9), Opnd::None),
                ("s_and_b32", ttmp(7), Opnd::Phys(Operand::Lit(0xffff))),
                ("s_lshr_b32", ttmp(7), Opnd::Phys(Operand::int(16))),
            ];
            for (d, (op, x, y)) in get.into_iter().enumerate() {
                if lay.wg_read[d] {
                    let r = self.vr(Class::S, 1);
                    self.f.emit(op, &[Self::dst(r, 1)], &[x, y]);
                    self.wg[d] = Some(r);
                }
            }
        }
        for d in 0..3 {
            if lay.wg[d] && !self.gfx12() {
                self.wg[d] = Some(self.f.fixed(Class::S, 1, sys));
                sys += 1;
            }
        }
        if lay.lid_dims > 0 {
            if lay.packed_tid {
                let v0 = self.f.fixed(Class::V, 1, code::VGPR0);
                if lay.lid_dims == 1 {
                    self.lid[0] = Some(Self::whole(v0, 1));
                } else {
                    for d in 0..lay.lid_dims as usize {
                        let r = self.vr(Class::V, 1);
                        let off = Opnd::Phys(Operand::int(10 * d as i64));
                        self.f.emit("v_bfe_u32", &[Self::dst(r, 1)], &[Self::dst(v0, 1), off, Opnd::Phys(Operand::int(10))]);
                        self.lid[d] = Some(Self::whole(r, 1));
                    }
                }
            } else {
                for d in 0..lay.lid_dims as usize {
                    let v = self.f.fixed(Class::V, 1, code::VGPR0 + d as u16);
                    self.lid[d] = Some(Self::whole(v, 1));
                }
            }
        }
        // Hidden arguments: block counts at +0, +4, +8, group sizes (u16) at +12, +14, +16.
        for (k, used) in lay.hidden_used.iter().enumerate() {
            if !used {
                continue;
            }
            let (off, size) = if k < 3 { (4 * k as u32, 4) } else { (12 + 2 * (k as u32 - 3), 2) };
            let x = self.kernarg_load(lay.hidden_base + off, size, false);
            self.hidden[k] = Some(x);
        }
        // Each kernel argument is loaded in the one block that reads it (outside loops), or
        // at the top of the kernel.
        let n = self.func.blocks.len();
        let params = self.func.blocks[0].params.clone();
        let mut home: Vec<Option<usize>> = vec![None; params.len()];
        let mut multi = vec![false; params.len()];
        let mut used = |o: ir::Value, b: usize| {
            if let Some(i) = params.iter().position(|&p| p == o) {
                match home[i] {
                    None => home[i] = Some(b),
                    Some(h) if h != b => multi[i] = true,
                    _ => {}
                }
            }
        };
        for b in 0..n {
            for &v in &self.func.blocks[b].insts {
                let node = &self.func.insts[v.index()];
                obsidian_opt::visit_operands(self.func, node, |o| used(o, b));
            }
            self.traps.get(b).into_iter().flatten().for_each(|t| used(t.cond, b));
        }
        self.param_home = (0..params.len())
            .map(|i| match home[i] {
                None => None,
                Some(b) if multi[i] || self.div.cfg.loops_of(b).next().is_some() => Some(0),
                Some(b) => Some(b),
            })
            .collect();
        Ok(())
    }

    /// Loads the kernel arguments whose home is block `b`, merging neighbours into one
    /// wider load (two 8-byte arguments at a 16-byte boundary into `s_load_b128`, two
    /// 4-byte ones at an 8-byte boundary into `s_load_b64`).
    pub(super) fn load_params(&mut self, b: usize) {
        let lay = self.layout;
        let mut list: Vec<usize> = (0..self.param_home.len()).filter(|&i| self.param_home[i] == Some(b)).collect();
        list.sort_by_key(|&i| lay.args[i].0);
        let params = self.func.blocks[0].params.clone();
        let mut k = 0;
        while k < list.len() {
            let i = list[k];
            let (off, size) = lay.args[i];
            if size == 0 {
                // Group memory the launch sizes: behind the fixed part.
                self.def_offset(params[i], lay.group_size, MemSpace::Group);
                k += 1;
                continue;
            }
            let next = list.get(k + 1).map(|&j| (j, lay.args[j]));
            let pair = |w: u32| next.filter(|&(_, (o2, s2))| size == w && s2 == w && o2 == off + w && off % (2 * w) == 0);
            if let Some((j, _)) = pair(8).or_else(|| pair(4)) {
                let w = (size / 4) as u8; // dwords per argument
                let r = self.vr(Class::S, 2 * w);
                let op = if w == 2 { "s_load_b128" } else { "s_load_b64" };
                let base = self.kernarg_ptr();
                self.f.emit(op, &[Self::dst(r, 2 * w)], &[base]).m.offset = off as i32;
                self.def(params[i], Val::R { r, lo: 0, n: w });
                self.def(params[j], Val::R { r, lo: w, n: w });
                k += 2;
                continue;
            }
            let t = self.func.param_types[i];
            let x = self.kernarg_load(off, size, matches!(t, Type::I8 | Type::I16));
            let x = match (t, x) {
                (Type::I1, Val::R { r: src, .. }) => {
                    let r = self.vr(Class::S, 1);
                    self.extracts.push(("s_and_b32", r, src, Operand::int(1)));
                    Self::whole(r, 1)
                }
                _ => x,
            };
            self.def(params[i], x);
            k += 1;
        }
    }
}
