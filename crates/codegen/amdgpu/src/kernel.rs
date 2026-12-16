//! What a kernel receives from the hardware and the runtime, and the descriptor and metadata
//! that tell the runtime how to start it.
//!
//! - **Kernel arguments** sit in the kernarg segment at their natural alignment, as LLVM lays
//!   them out; a buffer is an 8-byte address. The hidden arguments of code object v5 follow at
//!   8-byte alignment when the kernel reads one (group sizes, group counts), with the
//!   always-present ones only ([`HiddenArgs::NONE`]).
//! - **Registers at launch.** The kernarg segment address is in `s[0:1]` (the only user SGPR
//!   used). The work-group IDs follow the user SGPRs, which processors with the init16 bug pad
//!   so that the IDs end at `s15`; GFX12 has them in trap registers instead (X in `ttmp9`, Y
//!   and Z in the halves of `ttmp7`). The local IDs are in `v0`, packed as 10:10:10.
//! - **Group memory** (LDS) holds the `space(group)` globals the kernel uses, each at a fixed
//!   offset, then, 16-byte aligned, the memory of a `ptr(group)` parameter: the launch asks for
//!   that much more than the fixed size. There is room for one such parameter only, as a kernel
//!   is not told their sizes.
//! - **Private memory** (scratch) holds the stack slots, at fixed offsets.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use obsidian_gpu::{KernelReflection, ParamKind};
use obsidian_hsaco::{hidden_args, init16_user_sgpr_count, HiddenArgs, KernelArg, KernelConfig, KernelMeta, ValueKind};
use obsidian_ir as ir;
use obsidian_ir::{AmdGpuProc, GpuOp, MemSpace, Opcode, SymKind};

use obsidian_isa_amdgpu::Arch;

use crate::AmdgpuError;

/// The inputs a kernel uses and where they are.
#[derive(Clone, Debug)]
pub struct Layout {
    /// The generation to generate code for.
    pub arch: Arch,
    pub user_sgpr_count: u8,
    pub kernarg_ptr: bool,
    /// Work-group IDs enabled, X, Y, Z.
    pub wg: [bool; 3],
    /// Those the kernel reads.
    pub wg_read: [bool; 3],
    /// How many local ID dimensions are enabled (0 to 3).
    pub lid_dims: u8,
    /// The local IDs come packed in `v0`.
    pub packed_tid: bool,
    /// Per parameter: kernarg offset and size (0 for group memory).
    pub args: Vec<(u32, u32)>,
    /// Where the hidden arguments start.
    pub hidden_base: u32,
    /// Hidden arguments read: block counts X, Y, Z, then group sizes X, Y, Z.
    pub hidden_used: [bool; 6],
    pub kernarg_size: u32,
    pub kernarg_align: u32,
    /// The group memory offset of each `space(group)` global used, by symbol.
    pub group: Vec<(u32, u32)>,
    /// Fixed group memory, in bytes.
    pub group_size: u32,
    /// The stack offset of each `stack.slot`.
    pub slots: Vec<(ir::Value, u32)>,
    pub private_size: u32,
}

/// Places `size` bytes at `align` after `end`; returns where.
fn place(end: &mut u32, size: u32, align: u32) -> Option<u32> {
    let at = end.checked_next_multiple_of(align.max(1))?;
    *end = at.checked_add(size)?;
    Some(at)
}

impl Layout {
    /// The layout of kernel `func` of `m`, every call in it inlined.
    pub fn new(m: &ir::Module, func: &ir::Function, refl: &KernelReflection, proc: AmdGpuProc, wave64: bool) -> Result<Self, AmdgpuError> {
        let mut args = Vec::new();
        let mut end = 0u32;
        let mut align = 1u32;
        for p in &refl.params {
            if let ParamKind::GroupMemory { .. } = p.kind {
                args.push((end, 0));
                continue;
            }
            // LLVM's layout: a vector is aligned to its 16 bytes, an `i128` to 8.
            let most = if matches!(p.kind, ParamKind::Scalar(ir::Type::I128)) { 8 } else { 16 };
            let a = p.size.clamp(1, most);
            end = end.div_ceil(a) * a;
            args.push((end, p.size));
            end += p.size;
            align = align.max(a);
        }
        let mut wg = [false; 3];
        let mut lid = [false; 3];
        let mut hidden_used = [false; 6];
        use GpuOp as G;
        for node in &func.insts {
            if node.op != Opcode::Gpu {
                continue;
            }
            let Some(op) = GpuOp::from_raw(node.subop) else { continue };
            let d = |first: GpuOp| (op as u8 - first as u8) as usize;
            match op {
                G::ThreadIdX | G::ThreadIdY | G::ThreadIdZ => {
                    let i = d(G::ThreadIdX);
                    wg[i] = true;
                    lid[i] = true;
                    hidden_used[3 + i] = true;
                }
                G::GroupIdX | G::GroupIdY | G::GroupIdZ => wg[d(G::GroupIdX)] = true,
                G::LocalIdX | G::LocalIdY | G::LocalIdZ => lid[d(G::LocalIdX)] = true,
                G::GroupSizeX | G::GroupSizeY | G::GroupSizeZ => hidden_used[3 + d(G::GroupSizeX)] = true,
                G::GridGroupsX | G::GridGroupsY | G::GridGroupsZ => hidden_used[d(G::GridGroupsX)] = true,
                G::GridSizeX | G::GridSizeY | G::GridSizeZ => {
                    let i = d(G::GridSizeX);
                    hidden_used[i] = true;
                    hidden_used[3 + i] = true;
                }
                G::Subgroups => {
                    hidden_used[3..].fill(true);
                }
                G::LocalIndex | G::SubgroupId => {
                    lid = [true; 3];
                    hidden_used[3] = true;
                    hidden_used[4] = true;
                }
                _ => {}
            }
        }
        // The hardware always delivers work-group ID X (LLVM always enables it).
        let wg_read = wg;
        wg[0] = true;
        let lid_dims = lid.iter().rposition(|&x| x).map_or(0, |i| i as u8 + 1);
        let any_hidden = hidden_used.iter().any(|&x| x);
        let hidden_base = end.div_ceil(8) * 8;
        let kernarg_size = if any_hidden {
            align = align.max(8);
            hidden_args(end, HiddenArgs::NONE).1
        } else {
            end
        };
        let kernarg_ptr = kernarg_size > 0;
        let user = if kernarg_ptr { 2 } else { 0 };
        let system = wg.iter().filter(|&&x| x).count() as u8;
        let user_sgpr_count = init16_user_sgpr_count(proc, wave64, user, system);
        let packed_tid = matches!(proc.family, ir::AmdGpuFamily::Gfx11 | ir::AmdGpuFamily::Gfx12 | ir::AmdGpuFamily::Gfx90a | ir::AmdGpuFamily::Gfx94);
        if !kernarg_ptr && func.blocks[0].params.iter().any(|p| func.insts[p.index()].use_count > 0) {
            return Err(AmdgpuError::in_func(&func.name, "a kernel parameter without a kernarg slot"));
        }
        let err = |msg: String| AmdgpuError::in_func(&func.name, msg);
        let (mut group, mut group_size) = (Vec::new(), 0u32);
        let (mut slots, mut private_size) = (Vec::new(), 0u32);
        for &v in func.blocks.iter().flat_map(|b| &b.insts) {
            let node = &func.insts[v.index()];
            match node.op {
                Opcode::StackSlot => {
                    let at = place(&mut private_size, node.args[0], node.args[1]);
                    slots.push((v, at.ok_or_else(|| err(String::from("the stack slots do not fit in 4 GiB")))?));
                }
                Opcode::PtrSym if !group.iter().any(|&(s, _)| s == node.args[0]) => {
                    let (name, SymKind::Global(g)) = &m.symbols[node.args[0] as usize] else { continue };
                    let g = &m.globals[*g];
                    if g.attrs.space != MemSpace::Group {
                        continue;
                    }
                    if g.init_bits != 0 || g.bytes.iter().any(|&b| b != 0) || !g.relocs.is_empty() {
                        return Err(err(format!("@{name} is in group memory, which cannot be initialized")));
                    }
                    let size = if g.bytes.is_empty() { g.ty.fixed_bits().unwrap_or(0).div_ceil(8) as usize } else { g.bytes.len() };
                    let at = u32::try_from(size).ok().and_then(|n| place(&mut group_size, n, g.attrs.align.max(4)));
                    group.push((node.args[0], at.ok_or_else(|| err(String::from("the group memory does not fit in 4 GiB")))?));
                }
                _ => {}
            }
        }
        let dynamic = refl.params.iter().filter(|p| matches!(p.kind, ParamKind::GroupMemory { .. })).count();
        if dynamic > 1 {
            return Err(err(String::from("more than one ptr(group) kernel parameter is not supported on amdgpu")));
        }
        if dynamic == 1 {
            group_size = group_size.next_multiple_of(16);
        }
        if group_size > 65536 {
            return Err(err(format!("{group_size} bytes of group memory; amdgpu has 65536")));
        }
        Ok(Self {
            arch: match proc.family {
                ir::AmdGpuFamily::Gfx12 => Arch::Gfx12,
                ir::AmdGpuFamily::Gfx94 => Arch::Gfx942,
                _ => Arch::Gfx11,
            },
            wg_read,
            user_sgpr_count,
            kernarg_ptr,
            wg,
            lid_dims,
            packed_tid,
            args,
            hidden_base,
            hidden_used,
            kernarg_size,
            kernarg_align: align.max(4),
            group,
            group_size,
            slots,
            private_size: private_size.next_multiple_of(4),
        })
    }

    /// The kernel's metadata arguments: the explicit ones, then the hidden ones if any.
    pub fn meta_args(&self, refl: &KernelReflection) -> Vec<KernelArg> {
        let mut out = Vec::new();
        for (p, &(off, size)) in refl.params.iter().zip(&self.args) {
            match p.kind {
                ParamKind::Scalar(_) => out.push(KernelArg::new(Some(&p.name), off, size, ValueKind::ByValue)),
                ParamKind::Buffer { space, access, .. } => {
                    let mut a = KernelArg::global_buffer(&p.name, off);
                    a.is_const = space == MemSpace::Const || access == ir::Access::Read;
                    out.push(a);
                }
                ParamKind::GroupMemory { .. } => {}
            }
        }
        if self.hidden_used.iter().any(|&x| x) {
            let end = self.args.iter().map(|&(o, s)| o + s).max().unwrap_or(0);
            out.extend(hidden_args(end, HiddenArgs::NONE).0);
        }
        out
    }
}

/// Registers and sizes counted from the allocated code.
#[derive(Copy, Clone, Debug, Default)]
pub struct Usage {
    /// SGPRs in `s0`.. used, plus 2 when VCC is.
    pub sgprs: u32,
    pub vgprs: u32,
    /// SGPR dwords spilled to VGPR lanes.
    pub sgpr_spills: u32,
}

/// The descriptor settings and metadata for one kernel.
pub fn finish(
    name: &str,
    refl: &KernelReflection,
    lay: &Layout,
    proc: AmdGpuProc,
    features: u64,
    usage: Usage,
    code_size: u32,
) -> Result<(KernelConfig, KernelMeta), AmdgpuError> {
    let wave64 = features & ir::AmdGpuFeatures::WAVE64 != 0 || proc.family.wave64_only();
    let cumode = features & ir::AmdGpuFeatures::CUMODE != 0;
    let mut c = KernelConfig::new(proc, wave64, cumode);
    // In IEEE mode GFX11's (and GFX9's) `v_min` and `v_max` return a signaling NaN (quieted)
    // instead of the other operand, and ours must return the number. GFX12 has no such mode.
    c.ieee_mode = false;
    c.user_sgprs.kernarg_segment_ptr = lay.kernarg_ptr;
    c.user_sgpr_count = lay.user_sgpr_count;
    c.workgroup_id = lay.wg;
    c.workitem_id = lay.lid_dims.saturating_sub(1);
    c.kernarg_size = lay.kernarg_size;
    c.vgprs = usage.vgprs;
    c.sgprs = usage.sgprs;
    c.code_size = code_size;
    c.group_segment_fixed_size = lay.group_size;
    c.private_segment_fixed_size = lay.private_size;
    c.private_segment = lay.private_size > 0;
    let max_threads = if refl.max_threads == 0 { 1024 } else { refl.max_threads };
    if max_threads > 1024 {
        return Err(AmdgpuError::in_func(name, format!("max_threads({max_threads}) is above 1024")));
    }
    let meta = KernelMeta {
        name: String::from(name),
        args: lay.meta_args(refl),
        kernarg_segment_size: lay.kernarg_size,
        kernarg_segment_align: lay.kernarg_align,
        group_segment_fixed_size: lay.group_size,
        private_segment_fixed_size: lay.private_size,
        sgpr_count: usage.sgprs,
        vgpr_count: usage.vgprs,
        agpr_count: matches!(proc.family, ir::AmdGpuFamily::Gfx90a | ir::AmdGpuFamily::Gfx94).then_some(0),
        sgpr_spill_count: usage.sgpr_spills,
        vgpr_spill_count: 0,
        max_flat_workgroup_size: max_threads,
        wavefront_size: if wave64 { 64 } else { 32 },
        workgroup_processor_mode: matches!(proc.family, ir::AmdGpuFamily::Gfx10_3 | ir::AmdGpuFamily::Gfx11 | ir::AmdGpuFamily::Gfx12).then_some(!cumode),
        uniform_work_group_size: true,
        uses_dynamic_stack: false,
    };
    Ok((c, meta))
}
