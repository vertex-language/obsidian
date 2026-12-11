//! From-scratch Mach-O 64 relocatable object (`.o` `MH_OBJECT`) and Universal Fat Binary (`FAT_MAGIC`) serializer.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use obsidian_ir::{Linkage, Os};
use obsidian_obj::{Artifact, SectionId, SymbolKind};
use crate::defs::*;

mod dyld_info;
mod dylib;
mod executable;
mod image;
mod object;
mod read_object;
mod unwind;

pub use dyld_info::{chained_ptr_64_bind, encode_chained_fixups, encode_export_trie};
pub use dylib::{emit_dylib_macho, emit_dylib_macho_with_rpaths};
pub use executable::{
    emit_chained_executable_macho, emit_chained_executable_macho_with_rpaths,
    emit_dynamic_executable_macho, emit_dynamic_executable_macho_with_rpaths,
    emit_executable_macho, emit_universal_macho,
};
pub use image::{emit_macho_image, ImageDylib, ImageError, ImageOptions};
pub use object::emit_relocatable_macho;
pub use read_object::read_relocatable_macho;

#[allow(clippy::too_many_arguments)]
fn write_sect64(
    out: &mut Vec<u8>,
    sectname: &str,
    segname: &str,
    addr: u64,
    size: u64,
    offset: u32,
    align_log2: u32,
    reloff: u32,
    nreloc: u32,
    flags: u32,
) {
    write_sect64_reserved(
        out, sectname, segname, addr, size, offset, align_log2, reloff, nreloc, flags, 0, 0,
    );
}

#[allow(clippy::too_many_arguments)]
fn write_sect64_reserved(
    out: &mut Vec<u8>,
    sectname: &str,
    segname: &str,
    addr: u64,
    size: u64,
    offset: u32,
    align_log2: u32,
    reloff: u32,
    nreloc: u32,
    flags: u32,
    reserved1: u32,
    reserved2: u32,
) {
    push_fixed_str16(out, sectname);
    push_fixed_str16(out, segname);
    push_u64(out, addr);
    push_u64(out, size);
    push_u32(out, offset);
    push_u32(out, align_log2);
    push_u32(out, reloff);
    push_u32(out, nreloc);
    push_u32(out, flags);
    push_u32(out, reserved1);
    push_u32(out, reserved2);
    push_u32(out, 0); // reserved3 (64-bit padding)
}

fn push_uleb128(out: &mut Vec<u8>, mut val: u64) {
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

/// Pushes a Darwin C symbol name with leading `'_'` prefix to `strtab`.
fn push_darwin_sym(strtab: &mut Vec<u8>, name: &str) -> u32 {
    let off = strtab.len() as u32;
    strtab.push(b'_');
    strtab.extend_from_slice(name.as_bytes());
    strtab.push(0);
    off
}

fn push_fixed_str16(out: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    let len = bytes.len().min(16);
    out.extend_from_slice(&bytes[..len]);
    for _ in len..16 {
        out.push(0);
    }
}

#[inline]
fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn align_vec(buf: &mut Vec<u8>, align: usize) {
    let rem = buf.len() % align;
    if rem != 0 {
        buf.resize(buf.len() + (align - rem), 0);
    }
}

const fn align_up_u64(val: u64, align: u64) -> u64 {
    (val + align - 1) & !(align - 1)
}

const fn align_up_usize(val: usize, align: usize) -> usize {
    (val + align - 1) & !(align - 1)
}

/// Computes a deterministic RFC 4122 v4-formatted 16-byte UUID for `LC_UUID`.
fn compute_macho_uuid(tag: &str, text: &[u8], rodata: &[u8], data: &[u8]) -> [u8; 16] {
    // Two multiply-xorshift lanes over 8-byte words: not cryptographic, only
    // distinct for distinct images, and fast over megabytes of code.
    let mut h1: u64 = 0xCBF2_9CE4_8422_2325;
    let mut h2: u64 = 0x8422_2325_CBF2_9CE4;
    for slice in [tag.as_bytes(), text, rodata, data] {
        let mut words = slice.chunks_exact(8);
        for w in &mut words {
            let v = u64::from_le_bytes(w.try_into().unwrap());
            h1 = (h1 ^ v).wrapping_mul(0x0000_0100_0000_01B3).rotate_left(29);
            h2 = (h2 ^ v.rotate_left(32)).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(31);
        }
        for &b in words.remainder() {
            h1 = (h1 ^ b as u64).wrapping_mul(0x0000_0100_0000_01B3);
            h2 = (h2 ^ b as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
        h1 ^= slice.len() as u64;
        h2 = h2.wrapping_add(slice.len() as u64);
    }
    let mut uuid = [0u8; 16];
    uuid[0..8].copy_from_slice(&h1.to_le_bytes());
    uuid[8..16].copy_from_slice(&h2.to_le_bytes());
    uuid[6] = (uuid[6] & 0x0F) | 0x40; // version 4
    uuid[8] = (uuid[8] & 0x3F) | 0x80; // variant RFC 4122
    uuid
}

/// Computes the standard FIPS 180-4 SHA-256 digest of `data` in `#![no_std]`.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];

    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];

    let compress = |h: &mut [u32; 8], block: &[u8; 64]| {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    };

    #[cfg(all(target_arch = "aarch64", any(target_feature = "sha2", target_vendor = "apple")))]
    let mut chunks = {
        let whole = data.len() / 64 * 64;
        // SAFETY: every Apple Silicon CPU (and any target compiled with
        // `sha2`) has the SHA-256 instructions.
        unsafe { sha256_blocks_arm(&mut h, &data[..whole], &K) };
        data[whole..].chunks_exact(64)
    };
    #[cfg(not(all(target_arch = "aarch64", any(target_feature = "sha2", target_vendor = "apple"))))]
    let mut chunks = data.chunks_exact(64);
    for chunk in &mut chunks {
        let block: &[u8; 64] = chunk.try_into().unwrap();
        compress(&mut h, block);
    }

    let rem = chunks.remainder();
    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let bit_len = (data.len() as u64) * 8;
    if rem.len() < 56 {
        tail[56..64].copy_from_slice(&bit_len.to_be_bytes());
        compress(&mut h, tail[0..64].try_into().unwrap());
    } else {
        tail[120..128].copy_from_slice(&bit_len.to_be_bytes());
        compress(&mut h, tail[0..64].try_into().unwrap());
        compress(&mut h, tail[64..128].try_into().unwrap());
    }

    let mut out = [0u8; 32];
    for (i, &word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// SHA-256's compression of whole 64-byte blocks with the ARMv8 SHA-256
/// instructions: about ten times faster than the portable rounds.
#[cfg(all(target_arch = "aarch64", any(target_feature = "sha2", target_vendor = "apple")))]
#[target_feature(enable = "sha2")]
unsafe fn sha256_blocks_arm(h: &mut [u32; 8], blocks: &[u8], k: &[u32; 64]) {
    use core::arch::aarch64::*;
    unsafe {
        let mut state0 = vld1q_u32(h.as_ptr());
        let mut state1 = vld1q_u32(h.as_ptr().add(4));
        for block in blocks.chunks_exact(64) {
            let (abcd, efgh) = (state0, state1);
            let p = block.as_ptr();
            let mut m = [
                vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p))),
                vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p.add(16)))),
                vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p.add(32)))),
                vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p.add(48)))),
            ];
            for r in 0..16 {
                let wk = vaddq_u32(m[r % 4], vld1q_u32(k.as_ptr().add(4 * r)));
                if r < 12 {
                    m[r % 4] = vsha256su1q_u32(vsha256su0q_u32(m[r % 4], m[(r + 1) % 4]), m[(r + 2) % 4], m[(r + 3) % 4]);
                }
                let t = state0;
                state0 = vsha256hq_u32(state0, state1, wk);
                state1 = vsha256h2q_u32(state1, t, wk);
            }
            state0 = vaddq_u32(state0, abcd);
            state1 = vaddq_u32(state1, efgh);
        }
        vst1q_u32(h.as_mut_ptr(), state0);
        vst1q_u32(h.as_mut_ptr().add(4), state1);
    }
}

/// Computes the exact byte length of the `LC_CODE_SIGNATURE` `CS_SuperBlob` for `code_limit`
/// and identifier `ident`.
pub fn adhoc_code_signature_size(code_limit: u64, ident: &str) -> u32 {
    let id = ident
        .rsplit('/')
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or("obsidian_out");
    let n_code_slots = ((code_limit + 4095) / 4096) as u32;
    let ident_offset: u32 = 88;
    let hash_offset = align_up_u64((ident_offset as u64) + (id.len() as u64) + 1, 8) as u32;
    let cd_len = hash_offset + n_code_slots * 32;
    20 + cd_len
}

/// Builds an Apple Silicon / macOS ad-hoc `LC_CODE_SIGNATURE` payload (`CS_SuperBlob`
/// `0xFADE0CC0` + `CS_CodeDirectory` `0xFADE0C02` v2.4.0 with 4096-byte SHA-256 page hashes
/// over `macho_prefix`).
pub fn build_adhoc_code_signature(
    macho_prefix: &[u8],
    ident: &str,
    text_seg_size: u64,
    is_main_binary: bool,
) -> Vec<u8> {
    const CSMAGIC_EMBEDDED_SIGNATURE: u32 = 0xFADE_0CC0;
    const CSMAGIC_CODEDIRECTORY: u32 = 0xFADE_0C02;
    const CSSLOT_CODEDIRECTORY: u32 = 0;
    const CS_SUPPORTSEXECSEG: u32 = 0x0002_0400;
    const CS_ADHOC_LINKER_SIGNED: u32 = 0x0002_0002; // CS_ADHOC (0x2) | CS_LINKER_SIGNED (0x20000)
    const CS_HASHTYPE_SHA256: u8 = 2;
    const CS_EXECSEG_MAIN_BINARY: u64 = 1;

    let code_limit = macho_prefix.len() as u32;
    let id = ident
        .rsplit('/')
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or("obsidian_out");
    let n_code_slots = (((code_limit as u64) + 4095) / 4096) as u32;
    let ident_offset: u32 = 88;
    let hash_offset = align_up_u64((ident_offset as u64) + (id.len() as u64) + 1, 8) as u32;
    let cd_len = hash_offset + n_code_slots * 32;
    let superblob_len = 20 + cd_len;

    let mut blob = Vec::with_capacity(superblob_len as usize);

    // 1. CS_SuperBlob (20 bytes, Big-Endian):
    blob.extend_from_slice(&CSMAGIC_EMBEDDED_SIGNATURE.to_be_bytes());
    blob.extend_from_slice(&superblob_len.to_be_bytes());
    blob.extend_from_slice(&1u32.to_be_bytes()); // count = 1
    blob.extend_from_slice(&CSSLOT_CODEDIRECTORY.to_be_bytes());
    blob.extend_from_slice(&20u32.to_be_bytes()); // offset to CodeDirectory

    // 2. CS_CodeDirectory v0x20400 header (88 bytes, Big-Endian):
    blob.extend_from_slice(&CSMAGIC_CODEDIRECTORY.to_be_bytes());
    blob.extend_from_slice(&cd_len.to_be_bytes());
    blob.extend_from_slice(&CS_SUPPORTSEXECSEG.to_be_bytes());
    blob.extend_from_slice(&CS_ADHOC_LINKER_SIGNED.to_be_bytes());
    blob.extend_from_slice(&hash_offset.to_be_bytes());
    blob.extend_from_slice(&ident_offset.to_be_bytes());
    blob.extend_from_slice(&0u32.to_be_bytes()); // nSpecialSlots = 0
    blob.extend_from_slice(&n_code_slots.to_be_bytes());
    blob.extend_from_slice(&code_limit.to_be_bytes());
    blob.push(32); // hashSize = 32 (SHA-256)
    blob.push(CS_HASHTYPE_SHA256);
    blob.push(0);  // platform = 0
    blob.push(12); // pageSize = 2^12 = 4096 bytes
    blob.extend_from_slice(&0u32.to_be_bytes()); // spare2
    blob.extend_from_slice(&0u32.to_be_bytes()); // scatterOffset
    blob.extend_from_slice(&0u32.to_be_bytes()); // teamOffset
    blob.extend_from_slice(&0u32.to_be_bytes()); // spare3
    blob.extend_from_slice(&0u64.to_be_bytes()); // codeLimit64
    blob.extend_from_slice(&0u64.to_be_bytes()); // execSegBase = 0
    blob.extend_from_slice(&text_seg_size.to_be_bytes()); // execSegLimit
    let exec_flags = if is_main_binary { CS_EXECSEG_MAIN_BINARY } else { 0 };
    blob.extend_from_slice(&exec_flags.to_be_bytes());

    // 3. Identifier string + NUL + alignment padding to `20 + hash_offset`:
    blob.extend_from_slice(id.as_bytes());
    blob.push(0);
    blob.resize(20 + (hash_offset as usize), 0);

    // 4. SHA-256 page hashes (32 bytes per 4096-byte page in `0..code_limit`):
    for slot in 0..(n_code_slots as usize) {
        let start = slot * 4096;
        let end = ((slot + 1) * 4096).min(macho_prefix.len());
        let digest = sha256(&macho_prefix[start..end]);
        blob.extend_from_slice(&digest);
    }

    debug_assert_eq!(blob.len(), superblob_len as usize);
    blob
}
