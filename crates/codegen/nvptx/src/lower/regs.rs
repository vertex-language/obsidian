//! PTX virtual registers, register classes, and type/immediate formatting helpers.

use alloc::format;
use alloc::string::String;
use core::fmt;

use obsidian_ir::Type;

// ---- registers --------------------------------------------------------------------

/// A register class. `V1`, `V2` and `V4` are vectors (`v32`, `v64`, `v128`): one, two or four
/// consecutive `.b32` registers from the `%rq` pool, so `ld.v4` / `st.v4` take them as a list.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Rc {
    Pred,
    B16,
    B32,
    B64,
    V1,
    V2,
    V4,
}

impl Rc {
    /// The number of `.b32` words of a vector class (0 for scalars).
    pub const fn words(self) -> u32 {
        match self {
            Self::V1 => 1,
            Self::V2 => 2,
            Self::V4 => 4,
            _ => 0,
        }
    }

    /// The index of this class's counter: vectors share the `%rq` pool.
    pub const fn pool(self) -> usize {
        match self {
            Self::Pred => 0,
            Self::B16 => 1,
            Self::B32 => 2,
            Self::B64 => 3,
            _ => 4,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Reg {
    pub c: Rc,
    pub n: u32,
}

impl Reg {
    /// Word `i` of a vector register: `%rqN`.
    pub fn word(self, i: u32) -> String {
        format!("%rq{}", self.n + i)
    }
}

impl fmt::Display for Reg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let p = match self.c {
            Rc::Pred => "%p",
            Rc::B16 => "%rs",
            Rc::B32 => "%r",
            Rc::B64 => "%rd",
            Rc::V1 => "%rq",
            Rc::V2 | Rc::V4 => {
                write!(f, "{{")?;
                for i in 0..self.c.words() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "%rq{}", self.n + i)?;
                }
                return write!(f, "}}");
            }
        };
        write!(f, "{p}{}", self.n)
    }
}

pub fn rc_of(t: Type) -> Option<Rc> {
    Some(match t {
        Type::I1 => Rc::Pred,
        Type::I8 | Type::I16 | Type::F16 | Type::Bf16 => Rc::B16,
        Type::I32 | Type::F32 => Rc::B32,
        Type::I64 | Type::F64 | Type::Ptr => Rc::B64,
        Type::V32 => Rc::V1,
        Type::V64 => Rc::V2,
        Type::V128 => Rc::V4,
        _ => return None,
    })
}

pub fn bits(t: Type) -> u32 {
    match t {
        Type::I1 => 1,
        Type::I8 => 8,
        Type::I16 | Type::F16 | Type::Bf16 => 16,
        Type::I32 | Type::F32 | Type::V32 => 32,
        Type::V128 => 128,
        _ => 64,
    }
}

/// `s16` / `s32` / `s64` (an `i8` computes in 16 bits).
pub fn sty(t: Type) -> &'static str {
    match t {
        Type::I8 | Type::I16 => "s16",
        Type::I32 => "s32",
        _ => "s64",
    }
}

pub fn uty(t: Type) -> &'static str {
    match t {
        Type::I8 | Type::I16 => "u16",
        Type::I32 => "u32",
        _ => "u64",
    }
}

pub fn bty(t: Type) -> &'static str {
    match t {
        Type::I1 | Type::I8 | Type::I16 | Type::F16 | Type::Bf16 => "b16",
        Type::I32 | Type::F32 | Type::V32 => "b32",
        _ => "b64",
    }
}

/// `f16` or `bf16`: 16-bit floats, kept in `.b16` registers and computed through `f32`.
pub fn is_half(t: Type) -> bool {
    matches!(t, Type::F16 | Type::Bf16)
}

/// `v32`, `v64` or `v128`.
pub fn is_vec(t: Type) -> bool {
    matches!(t, Type::V32 | Type::V64 | Type::V128)
}

pub fn fty(t: Type) -> &'static str {
    if t == Type::F64 { "f64" } else { "f32" }
}

/// An `f64` immediate.
pub fn d(x: f64) -> String {
    format!("0d{:016X}", x.to_bits())
}

/// An `f32` immediate.
pub fn f(x: f32) -> String {
    format!("0f{:08X}", x.to_bits())
}

/// A PTX identifier for `name`, or `None` if it has characters PTX does not allow.
pub(super) fn ptx_ident(name: &str) -> Option<String> {
    let ok = !name.is_empty()
        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$')
        && !name.as_bytes()[0].is_ascii_digit();
    ok.then(|| String::from(name))
}

pub(super) fn sanitize(name: &str) -> String {
    let mut s: String = name.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '$' { c } else { '_' }).collect();
    if s.is_empty() || s.as_bytes()[0].is_ascii_digit() {
        s.insert(0, '_');
    }
    s
}

