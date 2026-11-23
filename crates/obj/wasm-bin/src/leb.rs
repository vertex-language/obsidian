//! LEB128 / SLEB128 variable-length and fixed-width relocatable integer encoders,
//! plus WebAssembly UTF-8 name and section framing helpers.

use alloc::vec::Vec;

/// Appends an unsigned LEB128 (`u32`) to `out`.
#[inline]
pub fn push_uleb128_u32(out: &mut Vec<u8>, mut val: u32) {
    loop {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

/// Appends an unsigned LEB128 (`u64`) to `out`.
#[inline]
pub fn push_uleb128_u64(out: &mut Vec<u8>, mut val: u64) {
    loop {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

/// Appends a signed LEB128 (`i32`) to `out`.
#[inline]
pub fn push_sleb128_i32(out: &mut Vec<u8>, mut val: i32) {
    loop {
        let byte = (val & 0x7F) as u8;
        val >>= 7;
        let done = (val == 0 && (byte & 0x40) == 0) || (val == -1 && (byte & 0x40) != 0);
        if done {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

/// Appends a signed LEB128 (`i64`) to `out`.
#[inline]
pub fn push_sleb128_i64(out: &mut Vec<u8>, mut val: i64) {
    loop {
        let byte = (val & 0x7F) as u8;
        val >>= 7;
        let done = (val == 0 && (byte & 0x40) == 0) || (val == -1 && (byte & 0x40) != 0);
        if done {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

/// Appends a 5-byte padded unsigned LEB128 (`u32`) suitable for in-place Wasm linker relocations
/// (e.g., `R_WASM_FUNCTION_INDEX_LEB`, `R_WASM_MEMORY_ADDR_LEB`).
#[inline]
pub fn push_uleb128_u32_fixed5(out: &mut Vec<u8>, mut val: u32) {
    for i in 0..5 {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if i < 4 {
            byte |= 0x80;
        }
        out.push(byte);
    }
}

/// Appends a 5-byte padded signed LEB128 (`i32`) suitable for in-place Wasm linker relocations
/// (e.g., `R_WASM_MEMORY_ADDR_SLEB`, `R_WASM_TABLE_INDEX_SLEB`).
#[inline]
pub fn push_sleb128_i32_fixed5(out: &mut Vec<u8>, mut val: i32) {
    for i in 0..5 {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if i < 4 {
            byte |= 0x80;
        } else {
            // Preserve sign-extension bits in the 5th byte (bits 4..6 match bit 3):
            byte &= 0x7F;
        }
        out.push(byte);
    }
}

/// Appends a WebAssembly length-prefixed UTF-8 `name` (`uleb128(len) || utf8_bytes`).
#[inline]
pub fn push_name(out: &mut Vec<u8>, s: &str) {
    push_uleb128_u32(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

/// Wraps `payload` in a standard WebAssembly section envelope (`section_id || uleb128(len) || payload`).
pub fn push_section(out: &mut Vec<u8>, section_id: u8, payload: &[u8]) {
    out.push(section_id);
    push_uleb128_u32(out, payload.len() as u32);
    out.extend_from_slice(payload);
}

/// Wraps `name` + `data` in a WebAssembly Custom Section (`id = 0`).
pub fn push_custom_section(out: &mut Vec<u8>, name: &str, data: &[u8]) {
    let mut payload = Vec::with_capacity(name.len() + 5 + data.len());
    push_name(&mut payload, name);
    payload.extend_from_slice(data);
    push_section(out, crate::defs::SEC_CUSTOM, &payload);
}
