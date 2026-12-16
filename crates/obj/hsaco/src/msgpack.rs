//! The part of MessagePack the AMDGPU metadata note uses: maps with string keys, arrays,
//! strings, unsigned integers and booleans.
//!
//! [`Node::encode`] writes what LLVM's `msgpack::Document` writes: map keys in byte order, and
//! every value in its shortest form. So the same tree gives the same bytes as `llc`.

use alloc::string::String;
use alloc::vec::Vec;

/// One MessagePack value.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Node {
    Map(Vec<(String, Node)>),
    Array(Vec<Node>),
    Str(String),
    UInt(u64),
    Bool(bool),
}

impl Node {
    /// A string node.
    pub fn str(s: &str) -> Self {
        Node::Str(String::from(s))
    }

    /// The value under `key`, for a map.
    pub fn get(&self, key: &str) -> Option<&Node> {
        match self {
            Node::Map(m) => m.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// Appends the encoding of `self` to `out`, map keys sorted.
    pub fn encode(&self, out: &mut Vec<u8>) {
        match self {
            Node::Map(m) => {
                head(out, m.len(), 0x80, 0xde);
                let mut sorted: Vec<&(String, Node)> = m.iter().collect();
                sorted.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
                for (k, v) in sorted {
                    str(out, k);
                    v.encode(out);
                }
            }
            Node::Array(a) => {
                head(out, a.len(), 0x90, 0xdc);
                for v in a {
                    v.encode(out);
                }
            }
            Node::Str(s) => str(out, s),
            Node::UInt(v) => uint(out, *v),
            Node::Bool(b) => out.push(if *b { 0xc3 } else { 0xc2 }),
        }
    }

    /// Reads one value from the front of `bytes`, returning it and the bytes after it.
    pub fn decode(bytes: &[u8]) -> Option<(Node, &[u8])> {
        let (&b, rest) = bytes.split_first()?;
        let take = |rest: &[u8], n: usize| -> Option<(u64, usize)> {
            let v = rest.get(..n)?.iter().fold(0u64, |a, &x| (a << 8) | x as u64);
            Some((v, n))
        };
        let (kind, len, rest): (u8, u64, &[u8]) = match b {
            0x00..=0x7f => return Some((Node::UInt(b as u64), rest)),
            0x80..=0x8f => (b'm', (b & 15) as u64, rest),
            0x90..=0x9f => (b'a', (b & 15) as u64, rest),
            0xa0..=0xbf => (b's', (b & 31) as u64, rest),
            0xc2 | 0xc3 => return Some((Node::Bool(b == 0xc3), rest)),
            0xcc..=0xcf => {
                let (v, n) = take(rest, 1 << (b - 0xcc))?;
                return Some((Node::UInt(v), &rest[n..]));
            }
            0xd9..=0xdb => {
                let (v, n) = take(rest, 1 << (b - 0xd9))?;
                (b's', v, &rest[n..])
            }
            0xdc | 0xdd => {
                let (v, n) = take(rest, 2 << (b - 0xdc))?;
                (b'a', v, &rest[n..])
            }
            0xde | 0xdf => {
                let (v, n) = take(rest, 2 << (b - 0xde))?;
                (b'm', v, &rest[n..])
            }
            _ => return None,
        };
        let mut rest = rest;
        match kind {
            b's' => {
                let s = rest.get(..len as usize)?;
                Some((Node::Str(String::from(core::str::from_utf8(s).ok()?)), &rest[len as usize..]))
            }
            b'a' => {
                let mut items = Vec::new();
                for _ in 0..len {
                    let (v, r) = Node::decode(rest)?;
                    items.push(v);
                    rest = r;
                }
                Some((Node::Array(items), rest))
            }
            _ => {
                let mut items = Vec::new();
                for _ in 0..len {
                    let (Node::Str(k), r) = Node::decode(rest)? else { return None };
                    let (v, r) = Node::decode(r)?;
                    items.push((k, v));
                    rest = r;
                }
                Some((Node::Map(items), rest))
            }
        }
    }
}

fn head(out: &mut Vec<u8>, len: usize, fix: u8, wide: u8) {
    if len < 16 {
        out.push(fix | len as u8);
    } else if len <= 0xffff {
        out.push(wide);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        out.push(wide + 1);
        out.extend_from_slice(&(len as u32).to_be_bytes());
    }
}

fn str(out: &mut Vec<u8>, s: &str) {
    let n = s.len();
    if n < 32 {
        out.push(0xa0 | n as u8);
    } else if n <= 0xff {
        out.extend_from_slice(&[0xd9, n as u8]);
    } else if n <= 0xffff {
        out.push(0xda);
        out.extend_from_slice(&(n as u16).to_be_bytes());
    } else {
        out.push(0xdb);
        out.extend_from_slice(&(n as u32).to_be_bytes());
    }
    out.extend_from_slice(s.as_bytes());
}

fn uint(out: &mut Vec<u8>, v: u64) {
    if v < 0x80 {
        out.push(v as u8);
    } else if v <= 0xff {
        out.extend_from_slice(&[0xcc, v as u8]);
    } else if v <= 0xffff {
        out.push(0xcd);
        out.extend_from_slice(&(v as u16).to_be_bytes());
    } else if v <= 0xffff_ffff {
        out.push(0xce);
        out.extend_from_slice(&(v as u32).to_be_bytes());
    } else {
        out.push(0xcf);
        out.extend_from_slice(&v.to_be_bytes());
    }
}
