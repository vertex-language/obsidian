//! Checked `#[repr(u8)]` enum decoders for `.obsbc` binary bitcode (zero `unsafe`).

use alloc::format;

use crate::bitcode::BitcodeError;
use crate::meta::{ArgExt, InlineAttr, OptAttr};
use crate::target::{Abi, Arch, Endian, ObjFormat, Os, TlsModel};
use crate::types::{CallConv, Linkage, Type, Visibility};

pub(super) fn decode_type(raw: u8, pos: usize) -> Result<Type, BitcodeError> {
    match raw {
        0 => Ok(Type::Void),
        1 => Ok(Type::I1),
        2 => Ok(Type::I8),
        3 => Ok(Type::I16),
        4 => Ok(Type::I32),
        5 => Ok(Type::I64),
        6 => Ok(Type::I128),
        7 => Ok(Type::F32),
        8 => Ok(Type::F64),
        9 => Ok(Type::Ptr),
        10 => Ok(Type::V128),
        11 => Ok(Type::F16),
        12 => Ok(Type::Bf16),
        13 => Ok(Type::V64),
        14 => Ok(Type::V32),
        15 => Ok(Type::Handle),
        _ => Err(BitcodeError::new(pos, format!("invalid Type tag {raw}"))),
    }
}

pub(super) fn decode_linkage(raw: u8, pos: usize) -> Result<Linkage, BitcodeError> {
    match raw {
        0 => Ok(Linkage::Local),
        1 => Ok(Linkage::Export),
        2 => Ok(Linkage::Extern),
        3 => Ok(Linkage::Weak),
        _ => Err(BitcodeError::new(pos, format!("invalid Linkage tag {raw}"))),
    }
}

pub(super) fn decode_visibility(raw: u8, pos: usize) -> Result<Visibility, BitcodeError> {
    match raw {
        0 => Ok(Visibility::Default),
        1 => Ok(Visibility::Hidden),
        2 => Ok(Visibility::Protected),
        _ => Err(BitcodeError::new(pos, format!("invalid Visibility tag {raw}"))),
    }
}

pub(super) fn decode_call_conv(raw: u8, pos: usize) -> Result<CallConv, BitcodeError> {
    match raw {
        0 => Ok(CallConv::Fast),
        1 => Ok(CallConv::C),
        2 => Ok(CallConv::Cold),
        3 => Ok(CallConv::Preserve),
        _ => Err(BitcodeError::new(pos, format!("invalid CallConv tag {raw}"))),
    }
}

pub(super) fn decode_inline_attr(raw: u8, pos: usize) -> Result<InlineAttr, BitcodeError> {
    match raw {
        0 => Ok(InlineAttr::Auto),
        1 => Ok(InlineAttr::Hint),
        2 => Ok(InlineAttr::Always),
        3 => Ok(InlineAttr::Never),
        _ => Err(BitcodeError::new(pos, format!("invalid InlineAttr tag {raw}"))),
    }
}

pub(super) fn decode_opt_attr(raw: u8, pos: usize) -> Result<OptAttr, BitcodeError> {
    match raw {
        0 => Ok(OptAttr::Default),
        1 => Ok(OptAttr::None),
        2 => Ok(OptAttr::Size),
        3 => Ok(OptAttr::MinSize),
        4 => Ok(OptAttr::Speed),
        _ => Err(BitcodeError::new(pos, format!("invalid OptAttr tag {raw}"))),
    }
}

pub(super) fn decode_arg_ext(raw: u8, pos: usize) -> Result<ArgExt, BitcodeError> {
    match raw {
        0 => Ok(ArgExt::None),
        1 => Ok(ArgExt::Zext),
        2 => Ok(ArgExt::Sext),
        _ => Err(BitcodeError::new(pos, format!("invalid ArgExt tag {raw}"))),
    }
}

pub(super) fn decode_arch(raw: u8, pos: usize) -> Result<Arch, BitcodeError> {
    const ALL: &[Arch] = &[
        Arch::X86_64,
        Arch::X86_32,
        Arch::AArch64,
        Arch::SystemZ,
        Arch::M68k,
        Arch::Arm,
        Arch::Thumb2,
        Arch::PowerPC64,
        Arch::Sparc64,
        Arch::Riscv64,
        Arch::Riscv32,
        Arch::LoongArch64,
        Arch::Mips64,
        Arch::Lanai,
        Arch::Arc,
        Arch::CSky,
        Arch::AmdGpu,
        Arch::NvPtx64,
        Arch::SpirV,
        Arch::DirectX,
        Arch::Ve,
        Arch::Wasm32,
        Arch::Wasm64,
        Arch::Bpf,
        Arch::Hexagon,
        Arch::Avr,
        Arch::Msp430,
        Arch::XCore,
        Arch::Xtensa,
        Arch::Air64,
    ];
    ALL.get(raw as usize)
        .copied()
        .ok_or_else(|| BitcodeError::new(pos, format!("invalid Arch tag {raw}")))
}

pub(super) fn decode_os(raw: u8, pos: usize) -> Result<Os, BitcodeError> {
    match raw {
        0 => Ok(Os::None),
        1 => Ok(Os::Linux),
        2 => Ok(Os::MacOs),
        3 => Ok(Os::Windows),
        4 => Ok(Os::FreeBsd),
        5 => Ok(Os::Ios),
        6 => Ok(Os::Android),
        7 => Ok(Os::Wasi),
        8 => Ok(Os::Cuda),
        9 => Ok(Os::VisionOs),
        10 => Ok(Os::AmdHsa),
        _ => Err(BitcodeError::new(pos, format!("invalid Os tag {raw}"))),
    }
}

pub(super) fn decode_abi(raw: u8, pos: usize) -> Result<Abi, BitcodeError> {
    match raw {
        0 => Ok(Abi::None),
        1 => Ok(Abi::SysV64),
        2 => Ok(Abi::Darwin),
        3 => Ok(Abi::Msvc),
        4 => Ok(Abi::Gnu),
        5 => Ok(Abi::Musl),
        6 => Ok(Abi::Eabi),
        _ => Err(BitcodeError::new(pos, format!("invalid Abi tag {raw}"))),
    }
}

pub(super) fn decode_endian(raw: u8, pos: usize) -> Result<Endian, BitcodeError> {
    match raw {
        0 => Ok(Endian::Little),
        1 => Ok(Endian::Big),
        _ => Err(BitcodeError::new(pos, format!("invalid Endian tag {raw}"))),
    }
}

pub(super) fn decode_obj_format(raw: u8, pos: usize) -> Result<ObjFormat, BitcodeError> {
    match raw {
        0 => Ok(ObjFormat::Elf),
        1 => Ok(ObjFormat::MachO),
        2 => Ok(ObjFormat::Coff),
        3 => Ok(ObjFormat::Wasm),
        4 => Ok(ObjFormat::Raw),
        5 => Ok(ObjFormat::MetalLib),
        6 => Ok(ObjFormat::Ptx),
        7 => Ok(ObjFormat::Hsaco),
        _ => Err(BitcodeError::new(pos, format!("invalid ObjFormat tag {raw}"))),
    }
}

pub(super) fn decode_tls_model(raw: u8, pos: usize) -> Result<TlsModel, BitcodeError> {
    match raw {
        0 => Ok(TlsModel::Native),
        1 => Ok(TlsModel::Emulated),
        _ => Err(BitcodeError::new(pos, format!("invalid TlsModel tag {raw}"))),
    }
}
