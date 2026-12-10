//! Zero-heap function, symbol, branch, and source-location metadata (`ir::FnAttrs`, `ir::SymAttrs`, `ir::SourceLoc`).

use alloc::string::String;
use alloc::vec::Vec;
use crate::types::{Type, Visibility};

/// Sub-32-bit integer parameter/return sign- or zero-extension ABI attribute (`zext` / `sext`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum ArgExt {
    #[default]
    None = 0,
    /// `zext`: Zero-extend sub-32-bit integer (`i1`, `i8`, `i16`) to 32 bits across the call boundary.
    Zext = 1,
    /// `sext`: Sign-extend sub-32-bit integer (`i1`, `i8`, `i16`) to 32 bits across the call boundary.
    Sext = 2,
}

/// Per-parameter ABI attribute (`zext`, `sext`, or `byval(size, align)` for on-stack aggregate passing).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub struct ParamAttr {
    /// Sign/zero extension requirement for narrow integer parameters (`i1`, `i8`, `i16`).
    pub ext: ArgExt,
    /// If `byval_size > 0`, this `Type::Ptr` parameter points to a `byval_size`-byte aggregate
    /// passed by value on the call stack with alignment `byval_align.max(8)`.
    pub byval_size: u32,
    pub byval_align: u16,
}

impl ParamAttr {
    pub const NONE: Self = Self {
        ext: ArgExt::None,
        byval_size: 0,
        byval_align: 0,
    };

    #[inline]
    pub const fn byval(size: u32, align: u16) -> Self {
        Self {
            ext: ArgExt::None,
            byval_size: size,
            byval_align: align,
        }
    }

    #[inline]
    pub const fn with_ext(ext: ArgExt) -> Self {
        Self {
            ext,
            byval_size: 0,
            byval_align: 0,
        }
    }

    #[inline]
    pub const fn is_byval(self) -> bool {
        self.byval_size > 0
    }
}

/// Function inlining directive (`inline(hint)`, `inline(always)`, `inline(never)`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum InlineAttr {
    #[default]
    Auto   = 0,
    Hint   = 1,
    Always = 2,
    Never  = 3,
}

impl InlineAttr {
    pub const fn as_obs_str(self) -> Option<&'static str> {
        match self {
            Self::Auto   => None,
            Self::Hint   => Some("inline(hint)"),
            Self::Always => Some("inline(always)"),
            Self::Never  => Some("inline(never)"),
        }
    }
}

/// Per-function optimization directive (`opt(none)`, `opt(size)`, `opt(minsize)`, `opt(speed)`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum OptAttr {
    /// Inherit the module-wide `OptLevel`.
    #[default]
    Default = 0,
    /// `opt(none)`: Disable all optimization passes and inlining for this function.
    None    = 1,
    /// `opt(size)` (`-Os`): Optimize for balanced code size (tight inlining, no loop alignment padding).
    Size    = 2,
    /// `opt(minsize)` (`-Oz`): Aggressively optimize for minimum code size (minimal inlining, cold outlining, no alignment padding).
    MinSize = 3,
    /// `opt(speed)` (`-O3`): Optimize aggressively for speed even in size-optimized builds.
    Speed   = 4,
}

impl OptAttr {
    #[inline]
    pub const fn is_size(self) -> bool {
        matches!(self, Self::Size | Self::MinSize)
    }

    pub const fn as_obs_str(self) -> Option<&'static str> {
        match self {
            Self::Default => None,
            Self::None    => Some("opt(none)"),
            Self::Size    => Some("opt(size)"),
            Self::MinSize => Some("opt(minsize)"),
            Self::Speed   => Some("opt(speed)"),
        }
    }
}

/// Branch prediction and block-layout hint stored in `InstNode::subop` of `Opcode::BrIf`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum BranchHint {
    #[default]
    Neutral      = 0,
    /// `br_if.likely`: `<then_bb>` is the hot path.
    LikelyThen   = 1,
    /// `br_if.unlikely`: `<else_bb>` is the hot fallthrough path.
    UnlikelyThen = 2,
}

impl BranchHint {
    #[inline]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            1 => Self::LikelyThen,
            2 => Self::UnlikelyThen,
            _ => Self::Neutral,
        }
    }

    pub const fn suffix_str(self) -> &'static str {
        match self {
            Self::Neutral      => "",
            Self::LikelyThen   => ".likely",
            Self::UnlikelyThen => ".unlikely",
        }
    }
}

/// Compact attributes attached directly to an [`ir::Function`](crate::Function).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct FnAttrs {
    pub inline: InlineAttr,
    pub opt: OptAttr,
    pub visibility: Visibility,
    pub cold: bool,
    pub noreturn: bool,
    pub no_prologue: bool,
    /// `true` if this function accepts C-style variadic arguments (`va.start`/`va.arg`/`va.end`).
    pub variadic: bool,
    /// Required function entry alignment in bytes (`0` = default target alignment).
    pub align: u16,
    /// Optional custom linker section name (e.g. `".text.boot"`).
    pub section: Option<String>,
    /// Optional per-parameter ABI attributes (`byval(size, align)`, `zext`, `sext`).
    pub param_attrs: Vec<ParamAttr>,
    /// Optional narrow integer return sign/zero extension attribute (`zext`, `sext`).
    pub ret_ext: ArgExt,
    /// `Some` for a GPU kernel (`kernel fn @name(...)`): how each parameter is bound.
    pub kernel: Option<KernelAttrs>,
    /// `true` for a Metal `[[visible]]` function (`visible fn @name(...)`) callable via function pointers.
    pub visible: bool,
}

/// GPU memory space of a pointer (`ptr(device, ...)`, `space(group)`).
///
/// The IR names spaces; each GPU backend numbers them. On CPU targets every space is plain memory.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum MemSpace {
    /// No space given: plain `ptr`. GPU backends infer the space from where the pointer came from.
    #[default]
    Generic = 0,
    /// Device (global) memory: buffers.
    Device  = 1,
    /// Read-only constant memory.
    Const   = 2,
    /// Memory shared by one workgroup (threadgroup / shared / LDS).
    Group   = 3,
    /// Per-thread memory: stack slots.
    Private = 4,
}

impl MemSpace {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Generic => "generic",
            Self::Device  => "device",
            Self::Const   => "const",
            Self::Group   => "group",
            Self::Private => "private",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "generic" => Some(Self::Generic),
            "device"  => Some(Self::Device),
            "const"   => Some(Self::Const),
            "group"   => Some(Self::Group),
            "private" => Some(Self::Private),
            _ => None,
        }
    }

    pub const fn from_raw(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Generic),
            1 => Some(Self::Device),
            2 => Some(Self::Const),
            3 => Some(Self::Group),
            4 => Some(Self::Private),
            _ => None,
        }
    }
}

/// How a kernel uses the memory or texture behind a parameter.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum Access {
    #[default]
    ReadWrite = 0,
    Read      = 1,
    Write     = 2,
    Sample    = 3,
}

impl Access {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ReadWrite => "read_write",
            Self::Read      => "read",
            Self::Write     => "write",
            Self::Sample    => "sample",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "read_write" => Some(Self::ReadWrite),
            "read"       => Some(Self::Read),
            "write"      => Some(Self::Write),
            "sample"     => Some(Self::Sample),
            _ => None,
        }
    }

    pub const fn from_raw(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::ReadWrite),
            1 => Some(Self::Read),
            2 => Some(Self::Write),
            3 => Some(Self::Sample),
            _ => None,
        }
    }
}

/// Pipeline stage of a GPU shader entry function (`kernel`, `vertex`, `fragment`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum ShaderStage {
    #[default]
    Compute  = 0,
    Vertex   = 1,
    Fragment = 2,
}

impl ShaderStage {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Compute  => "kernel",
            Self::Vertex   => "vertex",
            Self::Fragment => "fragment",
        }
    }

    pub const fn from_raw(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Compute),
            1 => Some(Self::Vertex),
            2 => Some(Self::Fragment),
            _ => None,
        }
    }
}

/// Interpolation mode for a fragment stage input (`perspective`, `flat`, `no_perspective`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum InterpMode {
    #[default]
    Perspective   = 0,
    Flat          = 1,
    NoPerspective = 2,
}

impl InterpMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Perspective   => "perspective",
            Self::Flat          => "flat",
            Self::NoPerspective => "no_perspective",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "perspective"    => Some(Self::Perspective),
            "flat"           => Some(Self::Flat),
            "no_perspective" => Some(Self::NoPerspective),
            _ => None,
        }
    }

    pub const fn from_raw(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Perspective),
            1 => Some(Self::Flat),
            2 => Some(Self::NoPerspective),
            _ => None,
        }
    }
}

/// Kind of a GPU kernel/shader parameter binding.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum KernelParamKind {
    #[default]
    Scalar        = 0,
    Buffer        = 1,
    Texture2d     = 2,
    Sampler       = 3,
    VertexInput   = 4,
    StagePosition = 5,
    FragmentInput = 6,
}

impl KernelParamKind {
    pub const fn from_raw(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Scalar),
            1 => Some(Self::Buffer),
            2 => Some(Self::Texture2d),
            3 => Some(Self::Sampler),
            4 => Some(Self::VertexInput),
            5 => Some(Self::StagePosition),
            6 => Some(Self::FragmentInput),
            _ => None,
        }
    }
}

/// How one kernel or shader parameter is bound.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct KernelParam {
    pub kind: KernelParamKind,
    pub space: MemSpace,
    pub elem: Type,
    pub access: Access,
    /// Location index for `VertexInput` (`attr(loc, ty)`) and `FragmentInput` (`in(loc, ty, interp)`).
    pub loc: u16,
    /// Interpolation mode for `FragmentInput`.
    pub interp: InterpMode,
}

impl KernelParam {
    /// A scalar parameter of type `ty`.
    #[inline]
    pub const fn scalar(ty: Type) -> Self {
        Self { kind: KernelParamKind::Scalar, space: MemSpace::Generic, elem: ty, access: Access::Read, loc: 0, interp: InterpMode::Perspective }
    }

    /// A pointer parameter into `space`, to elements of `elem`.
    #[inline]
    pub const fn buffer(space: MemSpace, elem: Type, access: Access) -> Self {
        Self { kind: KernelParamKind::Buffer, space, elem, access, loc: 0, interp: InterpMode::Perspective }
    }

    /// A 2D texture parameter with channel type `elem` and access mode `access`.
    #[inline]
    pub const fn texture2d(elem: Type, access: Access) -> Self {
        Self { kind: KernelParamKind::Texture2d, space: MemSpace::Device, elem, access, loc: 0, interp: InterpMode::Perspective }
    }

    /// A texture sampler parameter (`addrspace(2)` on AIR).
    #[inline]
    pub const fn sampler() -> Self {
        Self { kind: KernelParamKind::Sampler, space: MemSpace::Const, elem: Type::Void, access: Access::Read, loc: 0, interp: InterpMode::Perspective }
    }

    /// A vertex shader attribute input (`attr(loc, ty)`).
    #[inline]
    pub const fn vertex_input(loc: u16, ty: Type) -> Self {
        Self { kind: KernelParamKind::VertexInput, space: MemSpace::Generic, elem: ty, access: Access::Read, loc, interp: InterpMode::Perspective }
    }

    /// A fragment shader position input (`position`, type `v128` / `float4`).
    #[inline]
    pub const fn stage_position() -> Self {
        Self { kind: KernelParamKind::StagePosition, space: MemSpace::Generic, elem: Type::V128, access: Access::Read, loc: 0, interp: InterpMode::NoPerspective }
    }

    /// A fragment shader stage input (`in(loc, ty, interp)`).
    #[inline]
    pub const fn fragment_input(loc: u16, ty: Type, interp: InterpMode) -> Self {
        Self { kind: KernelParamKind::FragmentInput, space: MemSpace::Generic, elem: ty, access: Access::Read, loc, interp }
    }

    #[inline]
    pub const fn is_pointer(self) -> bool {
        matches!(self.kind, KernelParamKind::Buffer | KernelParamKind::Texture2d | KernelParamKind::Sampler)
    }
}

/// Kind of a vertex or fragment shader return value.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum StageOutputKind {
    /// Clip-space position (`air.position`).
    Position     = 0,
    /// Inter-stage vertex output (`air.vertex_output`, `"user(locnN)"`).
    VertexOut    = 1,
    /// Fragment color render target (`air.render_target`, color attachment `N`).
    RenderTarget = 2,
}

impl StageOutputKind {
    pub const fn from_raw(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Position),
            1 => Some(Self::VertexOut),
            2 => Some(Self::RenderTarget),
            _ => None,
        }
    }
}

/// Output binding for a vertex or fragment shader return slot.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct StageOutput {
    pub kind: StageOutputKind,
    pub loc: u16,
    pub ty: Type,
}

impl StageOutput {
    pub const fn position() -> Self {
        Self { kind: StageOutputKind::Position, loc: 0, ty: Type::V128 }
    }

    pub const fn vertex_out(loc: u16, ty: Type) -> Self {
        Self { kind: StageOutputKind::VertexOut, loc, ty }
    }

    pub const fn render_target(loc: u16, ty: Type) -> Self {
        Self { kind: StageOutputKind::RenderTarget, loc, ty }
    }
}

/// Attributes of a GPU entry function (`kernel fn`, `vertex fn`, `fragment fn`).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct KernelAttrs {
    /// Pipeline stage (`Compute`, `Vertex`, or `Fragment`).
    pub stage: ShaderStage,
    /// One entry per parameter, in order.
    pub params: Vec<KernelParam>,
    /// Stage outputs (empty for compute kernels; one per return value for vertex/fragment).
    pub outputs: Vec<StageOutput>,
    /// `threads(max=N)`: the largest workgroup the kernel is dispatched with, or `0`.
    pub max_threads: u32,
}

/// Compact attributes attached to module-level globals and constants (`ConstDef`, `GlobalDef`, `TlsDef`).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SymAttrs {
    /// Required byte alignment (power of two; `1` = unaligned).
    pub align: u32,
    /// Dynamic symbol visibility (`Default`, `Hidden`, `Protected`).
    pub visibility: Visibility,
    /// Optional custom linker section name (e.g. `".boot.rodata"`).
    pub section: Option<String>,
    /// Prevents the linker from garbage-collecting this symbol (`#[used]`).
    pub used: bool,
    /// GPU memory space (`space(group)`); `Generic` for ordinary data.
    pub space: MemSpace,
    /// Optional Metal function constant specialization `(index, type)` (`fn_const(N, T)`).
    pub fn_const: Option<(u32, Type)>,
}

/// Compact 8-byte source location (`@loc(file_id, line, col)`).
///
/// Stored in an optional parallel `Vec<SourceLoc>` on [`ir::Function`](crate::Function)
/// indexed by `Value(i)`, adding zero bytes to `InstNode`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub struct SourceLoc {
    pub line: u32,
    pub file_id: u16,
    pub col: u16,
}

impl SourceLoc {
    pub const NONE: Self = Self {
        line: 0,
        file_id: 0,
        col: 0,
    };

    #[inline]
    pub const fn new(file_id: u16, line: u32, col: u16) -> Self {
        Self { line, file_id, col }
    }

    #[inline]
    pub const fn is_present(self) -> bool {
        self.line != 0
    }
}
