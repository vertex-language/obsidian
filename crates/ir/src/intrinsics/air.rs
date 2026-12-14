//! Apple GPU (`air64`) target intrinsic catalog: 2D textures, samplers, texture atomics,
//! and 8×8 SIMD-group matrix unit (`f32` and `f16`).

use crate::intrinsics::IntrinsicDesc;
use crate::types::Type;

/// Stable IDs for `air.*` target intrinsics (`InstNode::aux16`).
#[repr(u16)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum AirIntrinsic {
    /// `air.read_texture_2d.f32 %tex, %coord_v64 -> v128` (`<2 x i32>` coord -> `<4 x float>`).
    ReadTexture2dF32 = 0,
    /// `air.read_texture_2d.u32 %tex, %coord_v64 -> v128` (`<2 x i32>` coord -> `<4 x i32>`).
    ReadTexture2dU32 = 1,
    /// `air.write_texture_2d.f32 %tex, %coord_v64, %val_v128` (void).
    WriteTexture2dF32 = 2,
    /// `air.write_texture_2d.u32 %tex, %coord_v64, %val_v128` (void).
    WriteTexture2dU32 = 3,
    /// `air.sample_texture_2d.f32 %tex, %sampler, %uv_v64 -> v128` (`<2 x float>` uv -> `<4 x float>`).
    SampleTexture2dF32 = 4,
    /// `air.get_read_sampler -> ptr` (constexpr nearest/clamp-to-edge sampler in `addrspace(2)`).
    GetReadSampler = 5,
    /// `air.atomic_fetch_add_texture_2d.u32 %tex, %coord_v64, %val_v128 -> v128`.
    AtomicFetchAddTexture2dU32 = 6,
    /// `air.atomic_fetch_min_texture_2d.u32 %tex, %coord_v64, %val_v128 -> v128`.
    AtomicFetchMinTexture2dU32 = 7,
    /// `air.atomic_fetch_max_texture_2d.u32 %tex, %coord_v64, %val_v128 -> v128`.
    AtomicFetchMaxTexture2dU32 = 8,
    /// `air.atomic_fetch_xchg_texture_2d.u32 %tex, %coord_v64, %val_v128 -> v128`.
    AtomicFetchXchgTexture2dU32 = 9,
    /// `air.simdgroup_matrix_8x8_load.f32 %ptr, %stride_i64 -> handle` (`<64 x float>`).
    SimdgroupMatrix8x8LoadF32 = 10,
    /// `air.simdgroup_matrix_8x8_mma.f32 %a, %b, %c -> handle` (`<64 x float>`).
    SimdgroupMatrix8x8MmaF32 = 11,
    /// `air.simdgroup_matrix_8x8_store.f32 %mat, %ptr, %stride_i64` (void).
    SimdgroupMatrix8x8StoreF32 = 12,
    /// `air.simdgroup_matrix_8x8_load.f16 %ptr, %stride_i64 -> handle` (`<64 x half>`).
    SimdgroupMatrix8x8LoadF16 = 13,
    /// `air.simdgroup_matrix_8x8_mma.f16 %a, %b, %c -> handle` (`<64 x half>`).
    SimdgroupMatrix8x8MmaF16 = 14,
    /// `air.simdgroup_matrix_8x8_store.f16 %mat, %ptr, %stride_i64` (void).
    SimdgroupMatrix8x8StoreF16 = 15,
    /// `air.simdgroup_matrix_8x8_zero.f32 -> handle` (zero-initialized `<64 x float>`).
    SimdgroupMatrix8x8ZeroF32 = 16,
    /// `air.simdgroup_matrix_8x8_zero.f16 -> handle` (zero-initialized `<64 x half>`).
    SimdgroupMatrix8x8ZeroF16 = 17,
    /// `air.simdgroup_matrix_8x8_mma.f16_f32 %a_f16, %b_f16, %c_f32 -> handle` (`<64 x float>`).
    SimdgroupMatrix8x8MmaF16F32 = 18,
}

impl AirIntrinsic {
    pub const fn from_id(id: u16) -> Option<Self> {
        match id {
            0 => Some(Self::ReadTexture2dF32),
            1 => Some(Self::ReadTexture2dU32),
            2 => Some(Self::WriteTexture2dF32),
            3 => Some(Self::WriteTexture2dU32),
            4 => Some(Self::SampleTexture2dF32),
            5 => Some(Self::GetReadSampler),
            6 => Some(Self::AtomicFetchAddTexture2dU32),
            7 => Some(Self::AtomicFetchMinTexture2dU32),
            8 => Some(Self::AtomicFetchMaxTexture2dU32),
            9 => Some(Self::AtomicFetchXchgTexture2dU32),
            10 => Some(Self::SimdgroupMatrix8x8LoadF32),
            11 => Some(Self::SimdgroupMatrix8x8MmaF32),
            12 => Some(Self::SimdgroupMatrix8x8StoreF32),
            13 => Some(Self::SimdgroupMatrix8x8LoadF16),
            14 => Some(Self::SimdgroupMatrix8x8MmaF16),
            15 => Some(Self::SimdgroupMatrix8x8StoreF16),
            16 => Some(Self::SimdgroupMatrix8x8ZeroF32),
            17 => Some(Self::SimdgroupMatrix8x8ZeroF16),
            18 => Some(Self::SimdgroupMatrix8x8MmaF16F32),
            _ => None,
        }
    }

    pub const fn id(self) -> u16 {
        self as u16
    }

    pub const fn desc(self) -> &'static IntrinsicDesc {
        &CATALOG[self as usize]
    }
}

pub const CATALOG: &[IntrinsicDesc] = &[
    IntrinsicDesc {
        id: AirIntrinsic::ReadTexture2dF32 as u16,
        name: "air.read_texture_2d.f32",
        params: &[Type::Ptr, Type::V64],
        ret: Type::V128,
        has_side_effects: true,
    },
    IntrinsicDesc {
        id: AirIntrinsic::ReadTexture2dU32 as u16,
        name: "air.read_texture_2d.u32",
        params: &[Type::Ptr, Type::V64],
        ret: Type::V128,
        has_side_effects: true,
    },
    IntrinsicDesc {
        id: AirIntrinsic::WriteTexture2dF32 as u16,
        name: "air.write_texture_2d.f32",
        params: &[Type::Ptr, Type::V64, Type::V128],
        ret: Type::Void,
        has_side_effects: true,
    },
    IntrinsicDesc {
        id: AirIntrinsic::WriteTexture2dU32 as u16,
        name: "air.write_texture_2d.u32",
        params: &[Type::Ptr, Type::V64, Type::V128],
        ret: Type::Void,
        has_side_effects: true,
    },
    IntrinsicDesc {
        id: AirIntrinsic::SampleTexture2dF32 as u16,
        name: "air.sample_texture_2d.f32",
        params: &[Type::Ptr, Type::Ptr, Type::V64],
        ret: Type::V128,
        has_side_effects: true,
    },
    IntrinsicDesc {
        id: AirIntrinsic::GetReadSampler as u16,
        name: "air.get_read_sampler",
        params: &[],
        ret: Type::Ptr,
        has_side_effects: false,
    },
    IntrinsicDesc {
        id: AirIntrinsic::AtomicFetchAddTexture2dU32 as u16,
        name: "air.atomic_fetch_add_texture_2d.u32",
        params: &[Type::Ptr, Type::V64, Type::V128],
        ret: Type::V128,
        has_side_effects: true,
    },
    IntrinsicDesc {
        id: AirIntrinsic::AtomicFetchMinTexture2dU32 as u16,
        name: "air.atomic_fetch_min_texture_2d.u32",
        params: &[Type::Ptr, Type::V64, Type::V128],
        ret: Type::V128,
        has_side_effects: true,
    },
    IntrinsicDesc {
        id: AirIntrinsic::AtomicFetchMaxTexture2dU32 as u16,
        name: "air.atomic_fetch_max_texture_2d.u32",
        params: &[Type::Ptr, Type::V64, Type::V128],
        ret: Type::V128,
        has_side_effects: true,
    },
    IntrinsicDesc {
        id: AirIntrinsic::AtomicFetchXchgTexture2dU32 as u16,
        name: "air.atomic_fetch_xchg_texture_2d.u32",
        params: &[Type::Ptr, Type::V64, Type::V128],
        ret: Type::V128,
        has_side_effects: true,
    },
    IntrinsicDesc {
        id: AirIntrinsic::SimdgroupMatrix8x8LoadF32 as u16,
        name: "air.simdgroup_matrix_8x8_load.f32",
        params: &[Type::Ptr, Type::I64],
        ret: Type::Handle,
        has_side_effects: true,
    },
    IntrinsicDesc {
        id: AirIntrinsic::SimdgroupMatrix8x8MmaF32 as u16,
        name: "air.simdgroup_matrix_8x8_mma.f32",
        params: &[Type::Handle, Type::Handle, Type::Handle],
        ret: Type::Handle,
        has_side_effects: false,
    },
    IntrinsicDesc {
        id: AirIntrinsic::SimdgroupMatrix8x8StoreF32 as u16,
        name: "air.simdgroup_matrix_8x8_store.f32",
        params: &[Type::Handle, Type::Ptr, Type::I64],
        ret: Type::Void,
        has_side_effects: true,
    },
    IntrinsicDesc {
        id: AirIntrinsic::SimdgroupMatrix8x8LoadF16 as u16,
        name: "air.simdgroup_matrix_8x8_load.f16",
        params: &[Type::Ptr, Type::I64],
        ret: Type::Handle,
        has_side_effects: true,
    },
    IntrinsicDesc {
        id: AirIntrinsic::SimdgroupMatrix8x8MmaF16 as u16,
        name: "air.simdgroup_matrix_8x8_mma.f16",
        params: &[Type::Handle, Type::Handle, Type::Handle],
        ret: Type::Handle,
        has_side_effects: false,
    },
    IntrinsicDesc {
        id: AirIntrinsic::SimdgroupMatrix8x8StoreF16 as u16,
        name: "air.simdgroup_matrix_8x8_store.f16",
        params: &[Type::Handle, Type::Ptr, Type::I64],
        ret: Type::Void,
        has_side_effects: true,
    },
    IntrinsicDesc {
        id: AirIntrinsic::SimdgroupMatrix8x8ZeroF32 as u16,
        name: "air.simdgroup_matrix_8x8_zero.f32",
        params: &[],
        ret: Type::Handle,
        has_side_effects: false,
    },
    IntrinsicDesc {
        id: AirIntrinsic::SimdgroupMatrix8x8ZeroF16 as u16,
        name: "air.simdgroup_matrix_8x8_zero.f16",
        params: &[],
        ret: Type::Handle,
        has_side_effects: false,
    },
    IntrinsicDesc {
        id: AirIntrinsic::SimdgroupMatrix8x8MmaF16F32 as u16,
        name: "air.simdgroup_matrix_8x8_mma.f16_f32",
        params: &[Type::Handle, Type::Handle, Type::Handle],
        ret: Type::Handle,
        has_side_effects: false,
    },
];
