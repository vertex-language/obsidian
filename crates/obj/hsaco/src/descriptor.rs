//! The 64-byte kernel descriptor (`name.kd`) the command processor reads to launch a kernel,
//! as `llvm/Support/AMDHSAKernelDescriptor.h` lays it out.

use obsidian_ir::{AmdGpuFamily, AmdGpuProc};

/// The descriptor's fields, already packed. [`KernelConfig::descriptor`] builds one from
/// what the kernel uses.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct KernelDescriptor {
    pub group_segment_fixed_size: u32,
    pub private_segment_fixed_size: u32,
    pub kernarg_size: u32,
    /// From the descriptor to the kernel's first instruction, in bytes. The writer fills it in.
    pub kernel_code_entry_byte_offset: i64,
    pub compute_pgm_rsrc3: u32,
    pub compute_pgm_rsrc1: u32,
    pub compute_pgm_rsrc2: u32,
    pub kernel_code_properties: u16,
    pub kernarg_preload: u16,
}

impl KernelDescriptor {
    /// The descriptor as it sits in `.rodata`.
    pub fn to_bytes(&self) -> [u8; 64] {
        let mut b = [0u8; 64];
        b[0..4].copy_from_slice(&self.group_segment_fixed_size.to_le_bytes());
        b[4..8].copy_from_slice(&self.private_segment_fixed_size.to_le_bytes());
        b[8..12].copy_from_slice(&self.kernarg_size.to_le_bytes());
        b[16..24].copy_from_slice(&self.kernel_code_entry_byte_offset.to_le_bytes());
        b[44..48].copy_from_slice(&self.compute_pgm_rsrc3.to_le_bytes());
        b[48..52].copy_from_slice(&self.compute_pgm_rsrc1.to_le_bytes());
        b[52..56].copy_from_slice(&self.compute_pgm_rsrc2.to_le_bytes());
        b[56..58].copy_from_slice(&self.kernel_code_properties.to_le_bytes());
        b[58..60].copy_from_slice(&self.kernarg_preload.to_le_bytes());
        b
    }

    /// Reads a descriptor back; reserved bytes are ignored.
    pub fn from_bytes(b: &[u8; 64]) -> Self {
        let u32_at = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
        let u16_at = |i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
        let mut off = [0u8; 8];
        off.copy_from_slice(&b[16..24]);
        Self {
            group_segment_fixed_size: u32_at(0),
            private_segment_fixed_size: u32_at(4),
            kernarg_size: u32_at(8),
            kernel_code_entry_byte_offset: i64::from_le_bytes(off),
            compute_pgm_rsrc3: u32_at(44),
            compute_pgm_rsrc1: u32_at(48),
            compute_pgm_rsrc2: u32_at(52),
            kernel_code_properties: u16_at(56),
            kernarg_preload: u16_at(58),
        }
    }
}

/// Which user SGPRs the hardware fills before the kernel starts, in this order from `s0`
/// (`kernel_code_properties` bits 0–6).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct UserSgprs {
    /// 4 SGPRs; GFX9 without architected flat scratch only.
    pub private_segment_buffer: bool,
    /// 2 SGPRs: the HSA dispatch packet.
    pub dispatch_ptr: bool,
    /// 2 SGPRs: the HSA queue.
    pub queue_ptr: bool,
    /// 2 SGPRs: the kernarg segment.
    pub kernarg_segment_ptr: bool,
    /// 2 SGPRs.
    pub dispatch_id: bool,
    /// 2 SGPRs; GFX9 without architected flat scratch only.
    pub flat_scratch_init: bool,
    /// 1 SGPR.
    pub private_segment_size: bool,
}

impl UserSgprs {
    /// The `kernel_code_properties` bits.
    pub fn bits(self) -> u16 {
        (self.private_segment_buffer as u16)
            | (self.dispatch_ptr as u16) << 1
            | (self.queue_ptr as u16) << 2
            | (self.kernarg_segment_ptr as u16) << 3
            | (self.dispatch_id as u16) << 4
            | (self.flat_scratch_init as u16) << 5
            | (self.private_segment_size as u16) << 6
    }

    /// How many SGPRs they take, before any padding.
    pub fn count(self) -> u8 {
        4 * self.private_segment_buffer as u8
            + 2 * (self.dispatch_ptr as u8
                + self.queue_ptr as u8
                + self.kernarg_segment_ptr as u8
                + self.dispatch_id as u8
                + self.flat_scratch_init as u8)
            + self.private_segment_size as u8
    }
}

/// What a kernel uses, from which [`KernelConfig::descriptor`] packs the descriptor. The
/// defaults from [`KernelConfig::new`] are LLVM's for a kernel with no attributes.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct KernelConfig {
    pub group_segment_fixed_size: u32,
    pub private_segment_fixed_size: u32,
    pub kernarg_size: u32,
    /// VGPRs used: the highest VGPR written or read, plus one.
    pub vgprs: u32,
    /// AGPRs used (GFX90A and later), likewise. On those families the descriptor counts
    /// VGPRs rounded up to 4, plus AGPRs.
    pub agprs: u32,
    /// SGPRs used, including VCC, FLAT_SCRATCH and the XNACK mask on GFX9. GFX10 and later
    /// ignore it.
    pub sgprs: u32,
    pub user_sgprs: UserSgprs,
    /// SGPRs the hardware writes before the system SGPRs: [`UserSgprs::count`], or more when
    /// padded (see [`init16_user_sgpr_count`]).
    pub user_sgpr_count: u8,
    /// The work-group ID SGPRs, after the user SGPRs.
    pub workgroup_id: [bool; 3],
    pub workgroup_info: bool,
    /// The work-item ID VGPRs: 0 for `v0` = x only, 1 for x and y, 2 for x, y and z. With
    /// packed IDs (GFX90A, GFX11) they share `v0` in 10-bit fields.
    pub workitem_id: u8,
    /// The private segment wave offset SGPR (GFX9 scratch).
    pub private_segment: bool,
    pub float_round_mode_32: u8,
    pub float_round_mode_16_64: u8,
    /// 3 keeps denormals; 0 flushes them.
    pub float_denorm_mode_32: u8,
    pub float_denorm_mode_16_64: u8,
    pub dx10_clamp: bool,
    pub ieee_mode: bool,
    pub fp16_overflow: bool,
    pub wave64: bool,
    /// Work-group processor mode (GFX10 and later): the opposite of `cumode`.
    pub wgp_mode: bool,
    pub mem_ordered: bool,
    pub fwd_progress: bool,
    pub uses_dynamic_stack: bool,
    /// Bytes from the entry to the end of the kernel, for GFX11's instruction prefetch size.
    pub code_size: u32,
}

impl KernelConfig {
    /// LLVM's defaults for `proc`, with only the kernarg pointer and work-group ID X in SGPRs
    /// and nothing used yet.
    pub fn new(proc: AmdGpuProc, wave64: bool, cumode: bool) -> Self {
        let user_sgprs = UserSgprs { kernarg_segment_ptr: true, ..UserSgprs::default() };
        let gfx10_plus = is_gfx10_plus(proc.family);
        let gfx12 = proc.family == AmdGpuFamily::Gfx12;
        Self {
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            kernarg_size: 0,
            vgprs: 0,
            agprs: 0,
            sgprs: 0,
            user_sgprs,
            user_sgpr_count: user_sgprs.count(),
            workgroup_id: [true, false, false],
            workgroup_info: false,
            workitem_id: 0,
            private_segment: false,
            float_round_mode_32: 0,
            float_round_mode_16_64: 0,
            float_denorm_mode_32: 3,
            float_denorm_mode_16_64: 3,
            dx10_clamp: !gfx12,
            ieee_mode: !gfx12,
            fp16_overflow: false,
            wave64: wave64 || proc.family.wave64_only(),
            wgp_mode: gfx10_plus && !cumode,
            mem_ordered: gfx10_plus,
            fwd_progress: gfx10_plus,
            uses_dynamic_stack: false,
            code_size: 0,
        }
    }

    /// Packs the descriptor. Its entry offset is left 0 for the writer.
    pub fn descriptor(&self, proc: AmdGpuProc) -> KernelDescriptor {
        let fam = proc.family;
        let gfx90a = matches!(fam, AmdGpuFamily::Gfx90a | AmdGpuFamily::Gfx94);
        let gfx10_plus = is_gfx10_plus(fam);

        // VGPR blocks, minus one. GFX90A counts arch VGPRs (rounded to 4) and AGPRs together.
        let (vgprs, granule) = if gfx90a {
            (self.vgprs.div_ceil(4) * 4 + self.agprs, 8)
        } else {
            (self.vgprs, if self.wave64 { 4 } else { 8 })
        };
        let vgpr_blocks = vgprs.max(1).div_ceil(granule) - 1;
        let sgpr_blocks = if gfx10_plus { 0 } else { self.sgprs.max(1).div_ceil(8) - 1 };

        let b = |v: bool, shift: u32| (v as u32) << shift;
        let mut rsrc1 = vgpr_blocks
            | sgpr_blocks << 6
            | (self.float_round_mode_32 as u32) << 12
            | (self.float_round_mode_16_64 as u32) << 14
            | (self.float_denorm_mode_32 as u32) << 16
            | (self.float_denorm_mode_16_64 as u32) << 18
            | b(self.dx10_clamp, 21)
            | b(self.ieee_mode, 23)
            | b(self.fp16_overflow, 26);
        if gfx10_plus {
            rsrc1 |= b(self.wgp_mode, 29) | b(self.mem_ordered, 30) | b(self.fwd_progress, 31);
        }

        let rsrc2 = b(self.private_segment, 0)
            | (self.user_sgpr_count as u32 & 31) << 1
            | b(self.workgroup_id[0], 7)
            | b(self.workgroup_id[1], 8)
            | b(self.workgroup_id[2], 9)
            | b(self.workgroup_info, 10)
            | (self.workitem_id as u32 & 3) << 11;

        let rsrc3 = match fam {
            AmdGpuFamily::Gfx90a | AmdGpuFamily::Gfx94 => self.vgprs.max(1).div_ceil(4) - 1,
            AmdGpuFamily::Gfx11 => self.code_size.div_ceil(128).min(63) << 4,
            AmdGpuFamily::Gfx12 => self.code_size.div_ceil(128).min(255) << 4,
            _ => 0,
        };

        let props = self.user_sgprs.bits() | ((!self.wave64 && gfx10_plus) as u16) << 10 | (self.uses_dynamic_stack as u16) << 11;

        KernelDescriptor {
            group_segment_fixed_size: self.group_segment_fixed_size,
            private_segment_fixed_size: self.private_segment_fixed_size,
            kernarg_size: self.kernarg_size,
            kernel_code_entry_byte_offset: 0,
            compute_pgm_rsrc3: rsrc3,
            compute_pgm_rsrc1: rsrc1,
            compute_pgm_rsrc2: rsrc2,
            kernel_code_properties: props,
            kernarg_preload: 0,
        }
    }
}

/// The user SGPR count on processors with the init16 bug (gfx1100, gfx1102, gfx11-generic in
/// wave32): user SGPRs are padded so that they and the system SGPRs (work-group IDs and
/// info, not the private segment offset) fill `s0`–`s15`, as LLVM's `allocateSystemSGPRs`
/// does. Other processors get `user` unchanged.
pub fn init16_user_sgpr_count(proc: AmdGpuProc, wave64: bool, user: u8, system: u8) -> u8 {
    if proc.has(AmdGpuProc::INIT16_BUG) && !wave64 && user + system < 16 { 16 - system } else { user }
}

fn is_gfx10_plus(fam: AmdGpuFamily) -> bool {
    matches!(fam, AmdGpuFamily::Gfx10_3 | AmdGpuFamily::Gfx11 | AmdGpuFamily::Gfx12)
}

/// What LLVM's `EmitCodeEnd` appends to `.text` after the last kernel, so the instruction
/// prefetcher never runs off the end: the text is padded to an instruction cache line, then
/// three more lines (sixteen on GFX90A and GFX94), all `s_code_end` (`s_nop` on GFX90A and
/// GFX94). GFX9 before GFX90A gets nothing.
pub fn code_end_padding(fam: AmdGpuFamily, text_len: usize) -> alloc::vec::Vec<u8> {
    const S_CODE_END: u32 = 0xbf9f_0000;
    const S_NOP: u32 = 0xbf80_0000;
    let (line, lines, word) = match fam {
        AmdGpuFamily::Gfx11 | AmdGpuFamily::Gfx12 => (128, 3, S_CODE_END),
        AmdGpuFamily::Gfx10_3 => (64, 3, S_CODE_END),
        AmdGpuFamily::Gfx90a | AmdGpuFamily::Gfx94 => (64, 16, S_NOP),
        AmdGpuFamily::Gfx9 => return alloc::vec::Vec::new(),
    };
    let n = (text_len.div_ceil(line) * line - text_len) + lines * line;
    word.to_le_bytes().iter().copied().cycle().take(n).collect()
}
