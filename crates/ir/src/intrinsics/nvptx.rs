//! NVIDIA PTX (`nvptx64`) target intrinsic catalog: Tensor Core MMA (`mma.sync`),
//! shared-memory matrix loads (`ldmatrix`), and async global-to-shared copies (`cp.async`).

use crate::intrinsics::IntrinsicDesc;
use crate::types::Type;

/// First ID reserved for `nvptx.*` target intrinsics (disjoint from `air.*` `0..255`).
pub const ID_BASE: u16 = 256;

/// Stable IDs for `nvptx.*` target intrinsics (`InstNode::aux16`).
#[repr(u16)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum NvptxIntrinsic {
    /// `nvptx.mma_m16n8k8.f32.f16 %a_v64, %b_i32, %c_v128 -> v128` (`sm_75`+, PTX 6.5+).
    MmaM16n8k8F32F16 = 256,
    /// `nvptx.mma_m16n8k8.f16.f16 %a_v64, %b_i32, %c_v64 -> v64` (`sm_75`+, PTX 6.5+).
    MmaM16n8k8F16F16 = 257,
    /// `nvptx.mma_m16n8k16.f32.f16 %a_v128, %b_v64, %c_v128 -> v128` (`sm_80`+, PTX 7.0+).
    MmaM16n8k16F32F16 = 258,
    /// `nvptx.ldmatrix.x1 %smem_ptr -> i32` (`sm_75`+, PTX 6.5+).
    LdMatrixX1 = 259,
    /// `nvptx.ldmatrix.x1.trans %smem_ptr -> i32` (`sm_75`+, PTX 6.5+).
    LdMatrixX1Trans = 260,
    /// `nvptx.ldmatrix.x2 %smem_ptr -> v64` (`sm_75`+, PTX 6.5+).
    LdMatrixX2 = 261,
    /// `nvptx.ldmatrix.x2.trans %smem_ptr -> v64` (`sm_75`+, PTX 6.5+).
    LdMatrixX2Trans = 262,
    /// `nvptx.ldmatrix.x4 %smem_ptr -> v128` (`sm_75`+, PTX 6.5+).
    LdMatrixX4 = 263,
    /// `nvptx.ldmatrix.x4.trans %smem_ptr -> v128` (`sm_75`+, PTX 6.5+).
    LdMatrixX4Trans = 264,
    /// `nvptx.cp_async.ca.16 %smem_ptr, %gmem_ptr` (void; `sm_80`+, PTX 7.0+).
    CpAsyncCa16 = 265,
    /// `nvptx.cp_async.cg.16 %smem_ptr, %gmem_ptr` (void; `sm_80`+, PTX 7.0+).
    CpAsyncCg16 = 266,
    /// `nvptx.cp_async.commit` (void; `sm_80`+, PTX 7.0+).
    CpAsyncCommit = 267,
    /// `nvptx.cp_async.wait_all` (void; `sm_80`+, PTX 7.0+).
    CpAsyncWaitAll = 268,
    /// `nvptx.cp_async.wait_0` (void; `sm_80`+, PTX 7.0+).
    CpAsyncWait0 = 269,
    /// `nvptx.cp_async.wait_1` (void; `sm_80`+, PTX 7.0+).
    CpAsyncWait1 = 270,
    /// `nvptx.mma_m16n8k16.f32.bf16 %a_v128, %b_v64, %c_v128 -> v128` (`sm_80`+, PTX 7.0+).
    MmaM16n8k16F32Bf16 = 271,
}

impl NvptxIntrinsic {
    pub const fn from_id(id: u16) -> Option<Self> {
        match id {
            256 => Some(Self::MmaM16n8k8F32F16),
            257 => Some(Self::MmaM16n8k8F16F16),
            258 => Some(Self::MmaM16n8k16F32F16),
            259 => Some(Self::LdMatrixX1),
            260 => Some(Self::LdMatrixX1Trans),
            261 => Some(Self::LdMatrixX2),
            262 => Some(Self::LdMatrixX2Trans),
            263 => Some(Self::LdMatrixX4),
            264 => Some(Self::LdMatrixX4Trans),
            265 => Some(Self::CpAsyncCa16),
            266 => Some(Self::CpAsyncCg16),
            267 => Some(Self::CpAsyncCommit),
            268 => Some(Self::CpAsyncWaitAll),
            269 => Some(Self::CpAsyncWait0),
            270 => Some(Self::CpAsyncWait1),
            271 => Some(Self::MmaM16n8k16F32Bf16),
            _ => None,
        }
    }

    pub const fn id(self) -> u16 {
        self as u16
    }

    pub const fn desc(self) -> &'static IntrinsicDesc {
        &CATALOG[(self as u16 - ID_BASE) as usize]
    }
}

pub const CATALOG: &[IntrinsicDesc] = &[
    IntrinsicDesc {
        id: NvptxIntrinsic::MmaM16n8k8F32F16 as u16,
        name: "nvptx.mma_m16n8k8.f32.f16",
        params: &[Type::V64, Type::I32, Type::V128],
        ret: Type::V128,
        has_side_effects: false,
    },
    IntrinsicDesc {
        id: NvptxIntrinsic::MmaM16n8k8F16F16 as u16,
        name: "nvptx.mma_m16n8k8.f16.f16",
        params: &[Type::V64, Type::I32, Type::V64],
        ret: Type::V64,
        has_side_effects: false,
    },
    IntrinsicDesc {
        id: NvptxIntrinsic::MmaM16n8k16F32F16 as u16,
        name: "nvptx.mma_m16n8k16.f32.f16",
        params: &[Type::V128, Type::V64, Type::V128],
        ret: Type::V128,
        has_side_effects: false,
    },
    IntrinsicDesc {
        id: NvptxIntrinsic::LdMatrixX1 as u16,
        name: "nvptx.ldmatrix.x1",
        params: &[Type::Ptr],
        ret: Type::I32,
        has_side_effects: true,
    },
    IntrinsicDesc {
        id: NvptxIntrinsic::LdMatrixX1Trans as u16,
        name: "nvptx.ldmatrix.x1.trans",
        params: &[Type::Ptr],
        ret: Type::I32,
        has_side_effects: true,
    },
    IntrinsicDesc {
        id: NvptxIntrinsic::LdMatrixX2 as u16,
        name: "nvptx.ldmatrix.x2",
        params: &[Type::Ptr],
        ret: Type::V64,
        has_side_effects: true,
    },
    IntrinsicDesc {
        id: NvptxIntrinsic::LdMatrixX2Trans as u16,
        name: "nvptx.ldmatrix.x2.trans",
        params: &[Type::Ptr],
        ret: Type::V64,
        has_side_effects: true,
    },
    IntrinsicDesc {
        id: NvptxIntrinsic::LdMatrixX4 as u16,
        name: "nvptx.ldmatrix.x4",
        params: &[Type::Ptr],
        ret: Type::V128,
        has_side_effects: true,
    },
    IntrinsicDesc {
        id: NvptxIntrinsic::LdMatrixX4Trans as u16,
        name: "nvptx.ldmatrix.x4.trans",
        params: &[Type::Ptr],
        ret: Type::V128,
        has_side_effects: true,
    },
    IntrinsicDesc {
        id: NvptxIntrinsic::CpAsyncCa16 as u16,
        name: "nvptx.cp_async.ca.16",
        params: &[Type::Ptr, Type::Ptr],
        ret: Type::Void,
        has_side_effects: true,
    },
    IntrinsicDesc {
        id: NvptxIntrinsic::CpAsyncCg16 as u16,
        name: "nvptx.cp_async.cg.16",
        params: &[Type::Ptr, Type::Ptr],
        ret: Type::Void,
        has_side_effects: true,
    },
    IntrinsicDesc {
        id: NvptxIntrinsic::CpAsyncCommit as u16,
        name: "nvptx.cp_async.commit",
        params: &[],
        ret: Type::Void,
        has_side_effects: true,
    },
    IntrinsicDesc {
        id: NvptxIntrinsic::CpAsyncWaitAll as u16,
        name: "nvptx.cp_async.wait_all",
        params: &[],
        ret: Type::Void,
        has_side_effects: true,
    },
    IntrinsicDesc {
        id: NvptxIntrinsic::CpAsyncWait0 as u16,
        name: "nvptx.cp_async.wait_0",
        params: &[],
        ret: Type::Void,
        has_side_effects: true,
    },
    IntrinsicDesc {
        id: NvptxIntrinsic::CpAsyncWait1 as u16,
        name: "nvptx.cp_async.wait_1",
        params: &[],
        ret: Type::Void,
        has_side_effects: true,
    },
    IntrinsicDesc {
        id: NvptxIntrinsic::MmaM16n8k16F32Bf16 as u16,
        name: "nvptx.mma_m16n8k16.f32.bf16",
        params: &[Type::V128, Type::V64, Type::V128],
        ret: Type::V128,
        has_side_effects: false,
    },
];
