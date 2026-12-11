//! Compact `#![no_std]` binary `.obsbc` bitcode serialization and deserialization (`encode_bitcode` / `decode_bitcode`).
//!
//! Designed for fast incremental compilation caches, embedded bitcode sections in static archives,
//! and Link-Time Optimization (LTO) without any external serialization dependencies.
//!
//! ## Wire Format (`.obsbc` v1)
//! - 4-byte magic: `b"OBSB"`
//! - 2-byte little-endian format version (`BITCODE_VERSION = 3`; v1 and v2 are still read)
//! - 2-byte flags (`0`)
//! - Deduplicated UTF-8 string table (`count: uvarint`, then `(len: uvarint, utf8 bytes)` entries)
//! - Module header (`name: str_id`, `Target`, `source_files: [str_id]`, `global_asm: [str_id]`)
//! - Tables: `consts`, `globals`, `tls_vars`, `extern_fns`, `functions`, and `symbols`
//! - Unsigned LEB128 (`uvarint`) and ZigZag signed LEB128 (`svarint`) for compact integer/index packing

mod decode;
mod encode;
mod tags;

use alloc::string::String;
use core::fmt;

pub use crate::bitcode::decode::decode_bitcode;
pub use crate::bitcode::encode::encode_bitcode;

/// 4-byte `.obsbc` binary bitcode magic header (`"OBSB"`).
pub const BITCODE_MAGIC: [u8; 4] = *b"OBSB";

/// Current `.obsbc` binary bitcode format version.
/// v2 adds `Target::os_version`, `FnAttrs::kernel` and `SymAttrs::space`; v3 adds `Target::gpu`;
/// v5 adds each function's `wide_aux` table. Older streams still decode.
pub const BITCODE_VERSION: u16 = 5;

/// Error returned when decoding malformed or unsupported `.obsbc` binary bitcode.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BitcodeError {
    pub offset: usize,
    pub message: String,
}

impl BitcodeError {
    #[inline]
    pub(super) fn new(offset: usize, msg: impl Into<String>) -> Self {
        Self {
            offset,
            message: msg.into(),
        }
    }
}

impl fmt::Display for BitcodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "obsbc decode error at byte {}: {}", self.offset, self.message)
    }
}
