#![no_std]

//! Obsidian `#![no_std]` `.metallib` reader and writer (`obsidian-metallib`).
//!
//! A library is an 88-byte `MTLB` header, a function list, and three sections the list points
//! into: public metadata, private metadata, and bitcode, one module per function. Each
//! function's entry is a run of tagged fields (`NAME`, `TYPE`, `HASH` (the SHA-256 of its
//! bitcode), `MDSZ` (the bitcode's size), `OFFT` (its offsets into the three sections),
//! `VERS` (its AIR and MSL versions)) ending in `ENDT`. [`write`] recomputes `HASH`, `MDSZ`
//! and `OFFT` from the sections; a library [`read`] and written unchanged comes out byte for
//! byte the same.
//!
//! Ported from the Go `air` package's `metallib/`.

extern crate alloc;

mod sha256;

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

pub use crate::sha256::sha256;

const HEADER_SIZE: usize = 88;

/// What `TYPE` says a function is.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum FunctionType {
    Vertex = 0,
    Fragment = 1,
    Kernel = 2,
    Visible = 4,
}

/// One tagged field: four letters and its data.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Tag {
    pub name: [u8; 4],
    pub data: Vec<u8>,
}

impl Tag {
    pub fn new(name: &[u8; 4], data: Vec<u8>) -> Self {
        Self { name: *name, data }
    }
}

/// A `.metallib`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Library {
    /// `0x8001`: macOS.
    pub platform: u16,
    pub file_major: u16,
    pub file_minor: u16,
    /// `0`: an executable library.
    pub file_type: u8,
    /// `0x81`: macOS.
    pub target_os: u8,
    pub os_major: u16,
    pub os_minor: u16,
    pub functions: Vec<Function>,
    /// The tag list after the function list: empty (just `ENDT`) in xcrun's libraries.
    pub extension: Vec<Tag>,
}

/// One function of a library.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Function {
    pub name: String,
    pub ty: u8,
    /// The entry's tags in order. `HASH`, `MDSZ` and `OFFT` are recomputed by [`write`].
    pub tags: Vec<Tag>,
    pub bitcode: Vec<u8>,
    pub public_metadata: Vec<Tag>,
    pub private_metadata: Vec<Tag>,
}

impl Function {
    /// A function entry of `ty` as xcrun writes one: `NAME TYPE HASH MDSZ OFFT VERS`.
    pub fn entry(name: &str, ty: FunctionType, air: (u16, u16), msl: (u16, u16), bitcode: Vec<u8>) -> Self {
        let mut nm = Vec::from(name.as_bytes());
        nm.push(0);
        let mut vers = Vec::with_capacity(8);
        for v in [air.0, air.1, msl.0, msl.1] {
            vers.extend_from_slice(&v.to_le_bytes());
        }
        Self {
            name: String::from(name),
            ty: ty as u8,
            tags: alloc::vec![
                Tag::new(b"NAME", nm),
                Tag::new(b"TYPE", alloc::vec![ty as u8]),
                Tag::new(b"HASH", Vec::new()),
                Tag::new(b"MDSZ", Vec::new()),
                Tag::new(b"OFFT", Vec::new()),
                Tag::new(b"VERS", vers),
            ],
            bitcode,
            public_metadata: Vec::new(),
            private_metadata: Vec::new(),
        }
    }

    /// A kernel entry as xcrun writes one: `NAME TYPE HASH MDSZ OFFT VERS`.
    pub fn kernel(name: &str, air: (u16, u16), msl: (u16, u16), bitcode: Vec<u8>) -> Self {
        Self::entry(name, FunctionType::Kernel, air, msl, bitcode)
    }
}

/// The library format xcrun's `metallib` writes for a macOS deployment target: 2.7 for
/// macOS 13 and 14, 2.8 for 15, 2.9 for 26.
pub fn file_version(os_major: u16) -> (u16, u16) {
    match os_major {
        26.. => (2, 9),
        15.. => (2, 8),
        _ => (2, 7),
    }
}

/// Why a library could not be read.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReadError(pub String);

impl fmt::Display for ReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "metallib: {}", self.0)
    }
}

fn err<T>(msg: &str) -> Result<T, ReadError> {
    Err(ReadError(String::from(msg)))
}

fn u16_at(d: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([d[at], d[at + 1]])
}

fn u32_at(d: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(d[at..at + 4].try_into().unwrap())
}

fn u64_at(d: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(d[at..at + 8].try_into().unwrap())
}

/// Parses a `.metallib`.
pub fn read(data: &[u8]) -> Result<Library, ReadError> {
    if data.len() < HEADER_SIZE || &data[..4] != b"MTLB" {
        return err("no MTLB header");
    }
    let mut lib = Library {
        platform: u16_at(data, 4),
        file_major: u16_at(data, 6),
        file_minor: u16_at(data, 8),
        file_type: data[10],
        target_os: data[11],
        os_major: u16_at(data, 12),
        os_minor: u16_at(data, 14),
        functions: Vec::new(),
        extension: Vec::new(),
    };
    if u64_at(data, 16) != data.len() as u64 {
        return err("the header's size is not the data's");
    }
    let sect = |at: usize| -> Result<(usize, usize), ReadError> {
        let (off, n) = (u64_at(data, at), u64_at(data, at + 8));
        if off.checked_add(n).is_none_or(|end| end > data.len() as u64) {
            return err("a section runs past the end");
        }
        Ok((off as usize, n as usize))
    };
    let (list_off, list_len) = sect(24)?;
    let (pub_off, pub_len) = sect(40)?;
    let (priv_off, priv_len) = sect(56)?;
    let (code_off, code_len) = sect(72)?;
    let (public, private, code) =
        (&data[pub_off..pub_off + pub_len], &data[priv_off..priv_off + priv_len], &data[code_off..code_off + code_len]);

    // The list's size counts its entries, after the function count before them; what
    // follows, up to the public metadata, is the extension.
    if list_off + 4 + list_len > pub_off {
        return err("the function list runs into the metadata");
    }
    let count = u32_at(data, list_off);
    let mut entries = &data[list_off + 4..list_off + 4 + list_len];
    lib.extension = tag_list(&data[list_off + 4 + list_len..pub_off])?;

    for _ in 0..count {
        if entries.len() < 4 {
            return err("the function list is short");
        }
        let n = u32_at(entries, 0) as usize;
        if n < 4 || n > entries.len() {
            return err("a function entry has a bad size");
        }
        let tags = tag_list(&entries[4..n])?;
        entries = &entries[n..];
        let mut f = Function {
            name: String::new(),
            ty: 0,
            tags: Vec::new(),
            bitcode: Vec::new(),
            public_metadata: Vec::new(),
            private_metadata: Vec::new(),
        };
        let (mut mdsz, mut offt) = (0usize, [0usize; 3]);
        for t in &tags {
            match &t.name {
                b"NAME" => {
                    let end = t.data.iter().position(|&c| c == 0).unwrap_or(t.data.len());
                    f.name = String::from_utf8_lossy(&t.data[..end]).into_owned();
                }
                b"TYPE" => f.ty = t.data.first().copied().unwrap_or(0),
                b"MDSZ" if t.data.len() >= 8 => mdsz = u64_at(&t.data, 0) as usize,
                b"OFFT" if t.data.len() >= 24 => {
                    offt = [u64_at(&t.data, 0) as usize, u64_at(&t.data, 8) as usize, u64_at(&t.data, 16) as usize]
                }
                _ => {}
            }
        }
        f.tags = tags;
        if offt[2] + mdsz > code.len() {
            return err("a function's bitcode runs past the bitcode section");
        }
        f.bitcode = code[offt[2]..offt[2] + mdsz].to_vec();
        f.public_metadata = sized_tags(public, offt[0])?;
        f.private_metadata = sized_tags(private, offt[1])?;
        lib.functions.push(f);
    }
    Ok(lib)
}

/// A run of tags ending in `ENDT`, which has no length.
fn tag_list(mut b: &[u8]) -> Result<Vec<Tag>, ReadError> {
    let mut tags = Vec::new();
    loop {
        if b.len() < 4 {
            return err("tags end without ENDT");
        }
        let name: [u8; 4] = b[..4].try_into().unwrap();
        if &name == b"ENDT" {
            if b.len() != 4 {
                return err("bytes after ENDT");
            }
            return Ok(tags);
        }
        if b.len() < 6 {
            return err("a tag has no length");
        }
        let n = usize::from(u16_at(b, 4));
        if 6 + n > b.len() {
            return err("a tag runs past its list");
        }
        tags.push(Tag { name, data: b[6..6 + n].to_vec() });
        b = &b[6 + n..];
    }
}

/// A metadata entry: a 32-bit size, then that many bytes of tags.
fn sized_tags(section: &[u8], off: usize) -> Result<Vec<Tag>, ReadError> {
    if off + 4 > section.len() {
        return err("metadata past its section");
    }
    let n = u32_at(section, off) as usize;
    if off + 4 + n > section.len() {
        return err("metadata runs past its section");
    }
    tag_list(&section[off + 4..off + 4 + n])
}

fn append_tags(b: &mut Vec<u8>, tags: &[Tag]) {
    for t in tags {
        b.extend_from_slice(&t.name);
        b.extend_from_slice(&(t.data.len() as u16).to_le_bytes());
        b.extend_from_slice(&t.data);
    }
    b.extend_from_slice(b"ENDT");
}

/// Serializes a library. Each function's `HASH`, `MDSZ` and `OFFT` are computed from its
/// sections, in place of whatever its tags held.
pub fn write(lib: &Library) -> Vec<u8> {
    let (mut entries, mut public, mut private, mut code) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for f in &lib.functions {
        let (pub_off, priv_off, code_off) = (public.len() as u64, private.len() as u64, code.len() as u64);
        let mut tags = Vec::new();
        append_tags(&mut tags, &f.public_metadata);
        public.extend_from_slice(&(tags.len() as u32).to_le_bytes());
        public.extend_from_slice(&tags);
        tags.clear();
        append_tags(&mut tags, &f.private_metadata);
        private.extend_from_slice(&(tags.len() as u32).to_le_bytes());
        private.extend_from_slice(&tags);
        code.extend_from_slice(&f.bitcode);

        let mut offt = Vec::with_capacity(24);
        for o in [pub_off, priv_off, code_off] {
            offt.extend_from_slice(&o.to_le_bytes());
        }
        let fixed: Vec<Tag> = f
            .tags
            .iter()
            .map(|t| match &t.name {
                b"HASH" => Tag::new(b"HASH", sha256(&f.bitcode).to_vec()),
                b"MDSZ" => Tag::new(b"MDSZ", (f.bitcode.len() as u64).to_le_bytes().to_vec()),
                b"OFFT" => Tag::new(b"OFFT", offt.clone()),
                _ => t.clone(),
            })
            .collect();
        let mut entry = Vec::new();
        append_tags(&mut entry, &fixed);
        entries.extend_from_slice(&(4 + entry.len() as u32).to_le_bytes());
        entries.extend_from_slice(&entry);
    }
    let mut ext = Vec::new();
    append_tags(&mut ext, &lib.extension);

    let list_off = HEADER_SIZE as u64;
    let public_off = list_off + 4 + entries.len() as u64 + ext.len() as u64;
    let private_off = public_off + public.len() as u64;
    let code_off = private_off + private.len() as u64;
    let total = code_off + code.len() as u64;

    let mut out = Vec::with_capacity(total as usize);
    out.extend_from_slice(b"MTLB");
    out.extend_from_slice(&lib.platform.to_le_bytes());
    out.extend_from_slice(&lib.file_major.to_le_bytes());
    out.extend_from_slice(&lib.file_minor.to_le_bytes());
    out.push(lib.file_type);
    out.push(lib.target_os);
    out.extend_from_slice(&lib.os_major.to_le_bytes());
    out.extend_from_slice(&lib.os_minor.to_le_bytes());
    for v in [
        total,
        list_off,
        entries.len() as u64,
        public_off,
        public.len() as u64,
        private_off,
        private.len() as u64,
        code_off,
        code.len() as u64,
    ] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    debug_assert_eq!(out.len(), HEADER_SIZE);
    out.extend_from_slice(&(lib.functions.len() as u32).to_le_bytes());
    out.extend_from_slice(&entries);
    out.extend_from_slice(&ext);
    out.extend_from_slice(&public);
    out.extend_from_slice(&private);
    out.extend_from_slice(&code);
    out
}

/// A library for any Apple platform (`platform`, `target_os`, `file_major.file_minor`) holding
/// typed entries `(name, FunctionType, wrapped bitcode)`.
pub fn build_platform(
    platform: u16,
    target_os: u8,
    file_ver: (u16, u16),
    os: (u16, u16),
    air: (u16, u16),
    msl: (u16, u16),
    entries: Vec<(String, FunctionType, Vec<u8>)>,
) -> Vec<u8> {
    let lib = Library {
        platform,
        file_major: file_ver.0,
        file_minor: file_ver.1,
        file_type: 0,
        target_os,
        os_major: os.0,
        os_minor: os.1,
        functions: entries
            .into_iter()
            .map(|(name, ty, bc)| Function::entry(&name, ty, air, msl, bc))
            .collect(),
        extension: Vec::new(),
    };
    write(&lib)
}

/// A macOS library of `kernels`: `(name, wrapped bitcode)` pairs, one module each.
pub fn build_macos(os: (u16, u16), air: (u16, u16), msl: (u16, u16), kernels: Vec<(String, Vec<u8>)>) -> Vec<u8> {
    let fv = file_version(os.0);
    build_platform(
        0x8001,
        0x81,
        fv,
        os,
        air,
        msl,
        kernels.into_iter().map(|(n, bc)| (n, FunctionType::Kernel, bc)).collect(),
    )
}

#[cfg(test)]
mod tests;
