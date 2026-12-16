//! The `NT_AMDGPU_METADATA` note: the code object's version and target, and per kernel its
//! arguments and resource use, in the keys and order LLVM's `AMDGPUHSAMetadataStreamer`
//! writes for code object v5 and v6.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use obsidian_ir::{AmdGpuFeatures, AmdGpuProc, Target};

use crate::msgpack::Node;

/// What an argument slot holds (`.value_kind`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ValueKind {
    ByValue,
    GlobalBuffer,
    DynamicSharedPointer,
    HiddenBlockCountX,
    HiddenBlockCountY,
    HiddenBlockCountZ,
    HiddenGroupSizeX,
    HiddenGroupSizeY,
    HiddenGroupSizeZ,
    HiddenRemainderX,
    HiddenRemainderY,
    HiddenRemainderZ,
    HiddenGlobalOffsetX,
    HiddenGlobalOffsetY,
    HiddenGlobalOffsetZ,
    HiddenGridDims,
    HiddenPrintfBuffer,
    HiddenHostcallBuffer,
    HiddenMultigridSyncArg,
    HiddenHeapV1,
    HiddenDefaultQueue,
    HiddenCompletionAction,
    HiddenDynamicLdsSize,
    HiddenPrivateBase,
    HiddenSharedBase,
    HiddenQueuePtr,
}

impl ValueKind {
    /// The spelling in the note.
    pub fn name(self) -> &'static str {
        use ValueKind::*;
        match self {
            ByValue => "by_value",
            GlobalBuffer => "global_buffer",
            DynamicSharedPointer => "dynamic_shared_pointer",
            HiddenBlockCountX => "hidden_block_count_x",
            HiddenBlockCountY => "hidden_block_count_y",
            HiddenBlockCountZ => "hidden_block_count_z",
            HiddenGroupSizeX => "hidden_group_size_x",
            HiddenGroupSizeY => "hidden_group_size_y",
            HiddenGroupSizeZ => "hidden_group_size_z",
            HiddenRemainderX => "hidden_remainder_x",
            HiddenRemainderY => "hidden_remainder_y",
            HiddenRemainderZ => "hidden_remainder_z",
            HiddenGlobalOffsetX => "hidden_global_offset_x",
            HiddenGlobalOffsetY => "hidden_global_offset_y",
            HiddenGlobalOffsetZ => "hidden_global_offset_z",
            HiddenGridDims => "hidden_grid_dims",
            HiddenPrintfBuffer => "hidden_printf_buffer",
            HiddenHostcallBuffer => "hidden_hostcall_buffer",
            HiddenMultigridSyncArg => "hidden_multigrid_sync_arg",
            HiddenHeapV1 => "hidden_heap_v1",
            HiddenDefaultQueue => "hidden_default_queue",
            HiddenCompletionAction => "hidden_completion_action",
            HiddenDynamicLdsSize => "hidden_dynamic_lds_size",
            HiddenPrivateBase => "hidden_private_base",
            HiddenSharedBase => "hidden_shared_base",
            HiddenQueuePtr => "hidden_queue_ptr",
        }
    }
}

/// Where a pointer argument points (`.address_space`), written for global buffers and
/// dynamic shared pointers only.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum AddressSpace {
    Generic,
    Global,
    Constant,
    Local,
    Private,
    Region,
}

impl AddressSpace {
    pub fn name(self) -> &'static str {
        match self {
            AddressSpace::Generic => "generic",
            AddressSpace::Global => "global",
            AddressSpace::Constant => "constant",
            AddressSpace::Local => "local",
            AddressSpace::Private => "private",
            AddressSpace::Region => "region",
        }
    }
}

/// One slot of the kernarg segment.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KernelArg {
    pub name: Option<String>,
    pub offset: u32,
    pub size: u32,
    pub value_kind: ValueKind,
    pub address_space: Option<AddressSpace>,
    pub is_const: bool,
    pub is_restrict: bool,
    pub is_volatile: bool,
}

impl KernelArg {
    pub fn new(name: Option<&str>, offset: u32, size: u32, value_kind: ValueKind) -> Self {
        Self {
            name: name.map(String::from),
            offset,
            size,
            value_kind,
            address_space: None,
            is_const: false,
            is_restrict: false,
            is_volatile: false,
        }
    }

    /// A pointer to global memory (`global_buffer`, 8 bytes).
    pub fn global_buffer(name: &str, offset: u32) -> Self {
        Self { address_space: Some(AddressSpace::Global), ..Self::new(Some(name), offset, 8, ValueKind::GlobalBuffer) }
    }

    fn node(&self) -> Node {
        let mut m = Vec::new();
        if let Some(n) = &self.name {
            m.push((String::from(".name"), Node::str(n)));
        }
        m.push((String::from(".size"), Node::UInt(self.size as u64)));
        m.push((String::from(".offset"), Node::UInt(self.offset as u64)));
        m.push((String::from(".value_kind"), Node::str(self.value_kind.name())));
        if let Some(a) = self.address_space
            && matches!(self.value_kind, ValueKind::GlobalBuffer | ValueKind::DynamicSharedPointer)
        {
            m.push((String::from(".address_space"), Node::str(a.name())));
        }
        for (on, key) in [(self.is_const, ".is_const"), (self.is_restrict, ".is_restrict"), (self.is_volatile, ".is_volatile")] {
            if on {
                m.push((String::from(key), Node::Bool(true)));
            }
        }
        Node::Map(m)
    }
}

/// Which optional hidden arguments a kernel keeps. LLVM leaves one out when the kernel is
/// known not to need it (`amdgpu-no-hostcall-ptr` and the like); its slot stays reserved.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct HiddenArgs {
    pub printf_buffer: bool,
    pub hostcall_buffer: bool,
    pub multigrid_sync_arg: bool,
    pub heap_v1: bool,
    pub default_queue: bool,
    pub completion_action: bool,
    pub dynamic_lds_size: bool,
    /// `hidden_private_base` and `hidden_shared_base`: processors without aperture
    /// registers only, which none in the processor table is.
    pub apertures: bool,
    pub queue_ptr: bool,
}

impl HiddenArgs {
    /// What LLVM writes for a kernel with no attributes.
    pub const LLVM_DEFAULT: Self = Self {
        printf_buffer: false,
        hostcall_buffer: true,
        multigrid_sync_arg: true,
        heap_v1: true,
        default_queue: true,
        completion_action: true,
        dynamic_lds_size: false,
        apertures: false,
        queue_ptr: false,
    };

    /// Only the always-present ones (block counts, group sizes, remainders, global offsets,
    /// grid dims).
    pub const NONE: Self = Self {
        printf_buffer: false,
        hostcall_buffer: false,
        multigrid_sync_arg: false,
        heap_v1: false,
        default_queue: false,
        completion_action: false,
        dynamic_lds_size: false,
        apertures: false,
        queue_ptr: false,
    };
}

/// The code object v5 hidden arguments, from `explicit_end` (the end of the explicit ones),
/// in LLVM's fixed layout: they start 8-aligned and fill 256 bytes. Returns them and the
/// kernarg segment size.
pub fn hidden_args(explicit_end: u32, which: HiddenArgs) -> (Vec<KernelArg>, u32) {
    use ValueKind::*;
    let base = explicit_end.div_ceil(8) * 8;
    let mut out = Vec::new();
    let mut add = |off: u32, size: u32, kind: ValueKind, keep: bool| {
        if keep {
            out.push(KernelArg::new(None, base + off, size, kind));
        }
    };
    for (i, k) in [HiddenBlockCountX, HiddenBlockCountY, HiddenBlockCountZ].into_iter().enumerate() {
        add(4 * i as u32, 4, k, true);
    }
    let halves = [HiddenGroupSizeX, HiddenGroupSizeY, HiddenGroupSizeZ, HiddenRemainderX, HiddenRemainderY, HiddenRemainderZ];
    for (i, k) in halves.into_iter().enumerate() {
        add(12 + 2 * i as u32, 2, k, true);
    }
    // 24..40: tool correlation ID and a reserved word.
    for (i, k) in [HiddenGlobalOffsetX, HiddenGlobalOffsetY, HiddenGlobalOffsetZ].into_iter().enumerate() {
        add(40 + 8 * i as u32, 8, k, true);
    }
    add(64, 2, HiddenGridDims, true);
    let ptrs = [
        (HiddenPrintfBuffer, which.printf_buffer),
        (HiddenHostcallBuffer, which.hostcall_buffer),
        (HiddenMultigridSyncArg, which.multigrid_sync_arg),
        (HiddenHeapV1, which.heap_v1),
        (HiddenDefaultQueue, which.default_queue),
        (HiddenCompletionAction, which.completion_action),
    ];
    for (i, (k, keep)) in ptrs.into_iter().enumerate() {
        add(72 + 8 * i as u32, 8, k, keep);
    }
    add(120, 4, HiddenDynamicLdsSize, which.dynamic_lds_size);
    add(192, 4, HiddenPrivateBase, which.apertures);
    add(196, 4, HiddenSharedBase, which.apertures);
    add(200, 8, HiddenQueuePtr, which.queue_ptr);
    (out, base + 256)
}

/// One kernel's entry in `amdhsa.kernels`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KernelMeta {
    pub name: String,
    pub args: Vec<KernelArg>,
    pub kernarg_segment_size: u32,
    /// At least 4.
    pub kernarg_segment_align: u32,
    pub group_segment_fixed_size: u32,
    pub private_segment_fixed_size: u32,
    pub sgpr_count: u32,
    pub vgpr_count: u32,
    /// Written for processors with matrix (MFMA) instructions only.
    pub agpr_count: Option<u32>,
    pub sgpr_spill_count: u32,
    pub vgpr_spill_count: u32,
    pub max_flat_workgroup_size: u32,
    pub wavefront_size: u32,
    /// Written on GFX10 and later.
    pub workgroup_processor_mode: Option<bool>,
    pub uniform_work_group_size: bool,
    pub uses_dynamic_stack: bool,
}

impl KernelMeta {
    fn node(&self) -> Node {
        let s = String::from;
        let u = |v: u32| Node::UInt(v as u64);
        let mut m = vec![
            (s(".args"), Node::Array(self.args.iter().map(KernelArg::node).collect())),
            (s(".group_segment_fixed_size"), u(self.group_segment_fixed_size)),
            (s(".kernarg_segment_align"), u(self.kernarg_segment_align.max(4))),
            (s(".kernarg_segment_size"), u(self.kernarg_segment_size)),
            (s(".max_flat_workgroup_size"), u(self.max_flat_workgroup_size)),
            (s(".name"), Node::str(&self.name)),
            (s(".private_segment_fixed_size"), u(self.private_segment_fixed_size)),
            (s(".sgpr_count"), u(self.sgpr_count)),
            (s(".sgpr_spill_count"), u(self.sgpr_spill_count)),
            (s(".symbol"), Node::Str(alloc::format!("{}.kd", self.name))),
            (s(".uses_dynamic_stack"), Node::Bool(self.uses_dynamic_stack)),
            (s(".vgpr_count"), u(self.vgpr_count)),
            (s(".vgpr_spill_count"), u(self.vgpr_spill_count)),
            (s(".wavefront_size"), u(self.wavefront_size)),
        ];
        if let Some(a) = self.agpr_count {
            m.push((s(".agpr_count"), u(a)));
        }
        if let Some(w) = self.workgroup_processor_mode {
            m.push((s(".workgroup_processor_mode"), u(w as u32)));
        }
        if self.uniform_work_group_size {
            m.push((s(".uniform_work_group_size"), u(1)));
        }
        Node::Map(m)
    }
}

/// The target ID as the note spells it: `amdgcn-amd-amdhsa-unknown-gfx90a:sramecc+:xnack-`.
/// A feature is named only when the processor supports it and the target fixes it on or off.
pub fn target_id(proc: AmdGpuProc, features: u64) -> String {
    let mut s = alloc::format!("amdgcn-amd-amdhsa-unknown-{}", proc.name);
    if proc.has(AmdGpuProc::SRAMECC) {
        if features & AmdGpuFeatures::SRAMECC_ON != 0 {
            s.push_str(":sramecc+");
        } else if features & AmdGpuFeatures::SRAMECC_OFF != 0 {
            s.push_str(":sramecc-");
        }
    }
    if proc.has(AmdGpuProc::XNACK) {
        if features & AmdGpuFeatures::XNACK_ON != 0 {
            s.push_str(":xnack+");
        } else if features & AmdGpuFeatures::XNACK_OFF != 0 {
            s.push_str(":xnack-");
        }
    }
    s
}

/// The whole metadata document for `target`.
pub fn document(target: Target, proc: AmdGpuProc, kernels: &[KernelMeta]) -> Node {
    // `llc` 23 writes 1.2 for code object v5 and v6 alike.
    let minor = 2;
    Node::Map(vec![
        (String::from("amdhsa.kernels"), Node::Array(kernels.iter().map(KernelMeta::node).collect())),
        (String::from("amdhsa.target"), Node::Str(target_id(proc, target.features))),
        (String::from("amdhsa.version"), Node::Array(vec![Node::UInt(1), Node::UInt(minor)])),
    ])
}
