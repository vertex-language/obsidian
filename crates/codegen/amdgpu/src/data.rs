//! The module's constant variables: their bytes one after the other, as they go into the code
//! object's `.rodata`.

use alloc::format;
use alloc::vec::Vec;

use obsidian_gpu::SymSpace;
use obsidian_ir as ir;
use obsidian_ir::{MemSpace, Opcode, SymKind};

use crate::AmdgpuError;

/// Where `.rodata` puts this data is a multiple of 64.
const MAX_ALIGN: u32 = 64;

/// The constant variables the kernels use.
#[derive(Clone, Debug, Default)]
pub struct ConstData {
    pub bytes: Vec<u8>,
    /// By symbol: the offset in `bytes`.
    at: Vec<(u32, u32)>,
}

impl ConstData {
    /// Those that the kernels of `m` (every call in them inlined) refer to.
    pub fn new(m: &ir::Module) -> Result<Self, AmdgpuError> {
        let mut data = Self::default();
        for f in m.functions.iter().filter(|f| f.attrs.kernel.is_some()) {
            for &v in f.blocks.iter().flat_map(|b| &b.insts) {
                let node = &f.insts[v.index()];
                if node.op == Opcode::PtrSym {
                    data.add(m, node.args[0])?;
                }
            }
        }
        Ok(data)
    }

    pub fn find(&self, sym: u32) -> Option<u32> {
        self.at.iter().find(|x| x.0 == sym).map(|x| x.1)
    }

    fn add(&mut self, m: &ir::Module, sym: u32) -> Result<(), AmdgpuError> {
        if self.find(sym).is_some() || obsidian_gpu::sym_space(m, ir::Sym(sym)) != SymSpace::Data(MemSpace::Const) {
            return Ok(());
        }
        let (name, kind) = &m.symbols[sym as usize];
        let (bytes, align, relocs) = match *kind {
            SymKind::Const(i) => (m.consts[i].bytes.clone(), m.consts[i].attrs.align, &m.consts[i].relocs),
            SymKind::Global(i) => {
                let g = &m.globals[i];
                let scalar = usize::from(g.ty.fixed_bits().unwrap_or(0).div_ceil(8)).min(8);
                (if g.bytes.is_empty() { g.init_bits.to_le_bytes()[..scalar].to_vec() } else { g.bytes.clone() }, g.attrs.align, &g.relocs)
            }
            _ => return Ok(()),
        };
        if !relocs.is_empty() {
            return Err(AmdgpuError::new(format!("@{name} holds addresses, which is not supported on amdgpu yet")));
        }
        let align = align.max(1);
        if align > MAX_ALIGN {
            return Err(AmdgpuError::new(format!("@{name}: constant data aligned to more than {MAX_ALIGN} bytes is not supported on amdgpu")));
        }
        while !self.bytes.len().is_multiple_of(align as usize) {
            self.bytes.push(0);
        }
        self.at.push((sym, self.bytes.len() as u32));
        self.bytes.extend_from_slice(&bytes);
        Ok(())
    }
}
