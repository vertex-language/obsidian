//! The 16-byte cache-aligned `InstNode` arena and `Value`, `Block`, and `Sym` handles.

use alloc::string::String;
use alloc::vec::Vec;
use crate::opcode::Opcode;
use crate::types::Type;

/// A 32-bit SSA value handle.
///
/// **Invariant:** `Value(i)` is always defined by `Function::insts[i as usize]`.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct Value(pub u32);

impl Value {
    pub const NONE: Self = Self(u32::MAX);

    #[inline(always)]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// A 32-bit basic block handle (`Function::blocks[id as usize]`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct Block(pub u32);

impl Block {
    pub const ENTRY: Self = Self(0);

    #[inline(always)]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// A 32-bit module symbol handle (`Module::symbols[id as usize]`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct Sym(pub u32);

impl Sym {
    #[inline(always)]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Bitflags packed into `InstNode::flags`.
pub struct InstFlags;

impl InstFlags {
    /// `args[1]` holds an inline signed 32-bit immediate (`i32 as u32`) rather than a `Value`.
    pub const INLINE_IMM1: u8 = 1 << 0;
    /// Memory access is `volatile` (MMIO / hardware register; must not be elided or reordered).
    pub const VOLATILE: u8 = 1 << 1;
    /// `args[0]` holds an index into `Function::const_pool` (`u64`) rather than an inline `i32`.
    pub const CONST_POOL64: u8 = 1 << 2;
    /// Instruction produces a secondary `Opcode::ResultProj` output at `Value(self_idx + 1)`.
    pub const HAS_SECOND_RESULT: u8 = 1 << 3;
}

/// Exactly 16 bytes (`#[repr(C, align(16))]` — 4 instructions per 64-byte L1 cache line).
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct InstNode {
    /// 1-byte Bedrock opcode (`Add`, `Load`, `ICmp`, `BrIf`, etc.).
    pub op: Opcode,
    /// 1-byte output `Type` (`I64`, `Ptr`, `I1`, `Void`, etc.).
    pub ty: Type,
    /// 1-byte modifier (`IntCC`, `FloatCC`, `BranchHint`, `MemOrder`, `LoadExtKind`, or `SimdLane`).
    pub subop: u8,
    /// 1-byte flags (`InstFlags::INLINE_IMM1`, `VOLATILE`, `CONST_POOL64`, `HAS_SECOND_RESULT`, plus `align_log2 << 4`).
    pub flags: u8,
    /// 2-byte saturating reference count of downstream instructions reading this `Value`.
    pub use_count: u16,
    /// 2-byte auxiliary field (signed 16-bit memory byte offset `offset=-32768..=32767` or 3rd `Value` / pool index).
    pub aux16: i16,
    /// Two 32-bit operand slots (`Value`, `Block`, `Sym`, inline `i32`, or side-table index).
    pub args: [u32; 2],
}

const _: () = assert!(core::mem::size_of::<InstNode>() == 16);

impl InstNode {
    /// `v` as a third operand in `aux16` (read back as `aux16 as u16`).
    /// Only `Value`s up to 65,535 fit; a larger one would wrap and name
    /// another value, so this stops instead. Lifting the limit needs a side
    /// table for large indices.
    #[track_caller]
    #[inline]
    pub fn aux_value(v: Value) -> i16 {
        assert!(
            v.0 <= u16::MAX as u32,
            "obsidian: value %{} is a third operand, but only values up to %65535 fit there; split the function",
            v.0
        );
        v.0 as u16 as i16
    }

    pub const TOMBSTONE: Self = Self {
        op: Opcode::Tombstone,
        ty: Type::Void,
        subop: 0,
        flags: 0,
        use_count: 0,
        aux16: 0,
        args: [0, 0],
    };

    /// For `Opcode::Gpu` and `Opcode::FMath`: how many of `args` hold `Value` operands
    /// (the rest hold immediates such as `gpu.barrier` flags). `0` for any other opcode.
    #[inline]
    pub const fn gpu_operand_count(self) -> usize {
        match self.op {
            Opcode::Gpu => match crate::opcode::GpuOp::from_raw(self.subop) {
                Some(op) => op.operand_count(),
                None => 0,
            },
            Opcode::FMath => match crate::opcode::MathOp::from_raw(self.subop) {
                Some(op) => op.arity(),
                None => 0,
            },
            _ => 0,
        }
    }

    #[inline]
    pub const fn has_inline_imm1(self) -> bool {
        (self.flags & InstFlags::INLINE_IMM1) != 0
    }

    #[inline]
    pub const fn inline_imm1(self) -> i32 {
        self.args[1] as i32
    }

    #[inline]
    pub const fn is_volatile(self) -> bool {
        (self.flags & InstFlags::VOLATILE) != 0
    }

    #[inline]
    pub const fn has_second_result(self) -> bool {
        (self.flags & InstFlags::HAS_SECOND_RESULT) != 0
    }

    /// Returns the alignment in bytes if an explicit alignment was encoded in `flags[7:4]`.
    #[inline]
    pub const fn explicit_align(self) -> Option<u32> {
        let log2_plus1 = self.flags >> 4;
        if log2_plus1 == 0 {
            None
        } else {
            Some(1u32 << (log2_plus1 - 1))
        }
    }

    /// Encodes a power-of-two byte alignment (`1..=16384`) into `flags[7:4]`.
    #[inline]
    pub const fn encode_align(align: u32) -> Option<u8> {
        if align == 0 || !align.is_power_of_two() {
            return None;
        }
        let log2 = align.trailing_zeros();
        if log2 > 14 {
            return None;
        }
        Some(((log2 + 1) as u8) << 4)
    }
}

/// Side-table record for a conditional branch (`br_if %cond, then_bb(args...), else_bb(args...)`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BrIfTarget {
    pub then_bb: Block,
    pub then_args: Vec<Value>,
    pub else_bb: Block,
    pub else_args: Vec<Value>,
}

/// Side-table record for a jump table / integer switch (`br_table %discr, default=def_bb, [val0: bb0, ...]`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BrTableData {
    pub default_bb: Block,
    pub cases: Vec<(u64, Block)>,
}

/// Side-table record for an unwinding call (`call.unwind @sym(args...) -> normal_bb(...), unwind unwind_bb(...)`
/// or `call.indirect.unwind %callee_ptr(args...) -> normal_bb(...), unwind unwind_bb(...)`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CallUnwindTarget {
    pub sym: Sym,
    /// When `Some(ptr)`, this is an indirect unwinding call through function pointer `ptr`.
    pub callee_ptr: Option<Value>,
    pub args: Vec<Value>,
    pub normal_bb: Block,
    pub normal_args: Vec<Value>,
    pub unwind_bb: Block,
    pub unwind_args: Vec<Value>,
}

/// Option bitflags for [`InlineAsmData::options`].
pub struct AsmOptions;

impl AsmOptions {
    pub const NONE: u16 = 0;
    pub const PURE: u16 = 1 << 0;
    pub const NOMEM: u16 = 1 << 1;
    pub const READONLY: u16 = 1 << 2;
    pub const PRESERVES_FLAGS: u16 = 1 << 3;
    pub const NORETURN: u16 = 1 << 4;
    pub const NOSTACK: u16 = 1 << 5;
    pub const ATT_SYNTAX: u16 = 1 << 6;
    pub const RAW: u16 = 1 << 7;
    pub const MAY_UNWIND: u16 = 1 << 8;
}

/// Register constraint class or explicit physical register name for an [`AsmOperand`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AsmRegSpec {
    /// Allocatable general-purpose register (`reg`).
    Reg,
    /// Allocatable floating-point / SIMD vector register (`vreg` / `xmm_reg`).
    VecReg,
    /// Explicit physical register name (e.g. `"rax"`, `"rdi"`, `"x0"`, `"v0"`).
    Explicit(String),
}

/// A single operand passed to an [`Opcode::InlineAsm`] instruction.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AsmOperand {
    /// Input value (`in(reg) %val`).
    In { reg: AsmRegSpec, val: Value },
    /// Output value (`out(reg)` or `lateout(reg)` — produces a result `Value` of `ty`).
    Out { reg: AsmRegSpec, ty: Type, late: bool },
    /// Tied read-modify-write operand (`inout(reg) %val` or `inlateout(reg) %val`).
    InOut {
        reg: AsmRegSpec,
        in_val: Value,
        ty: Type,
        late: bool,
    },
    /// Compile-time integer constant substituted into the template (`const <imm>`).
    Const(i64),
    /// Module symbol reference substituted into the template (`sym @name`).
    Sym(Sym),
    /// Intra-function basic block label target (`label bbN`).
    Label(Block),
}

/// Side-table payload for [`Opcode::InlineAsm`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InlineAsmData {
    /// Assembly template string (supports `{0}`, `{1}`, `{0:w}`, `{0:x}`, `{0:e}`, `{0:r}`, `{{`, `}}`).
    pub template: String,
    /// Ordered operand list (`{0}`, `{1}`, ...).
    pub operands: Vec<AsmOperand>,
    /// Extra physical register names clobbered by the template (e.g. `"rcx"`, `"x9"`, `"memory"`, `"cc"`).
    pub clobbers: Vec<String>,
    /// Optional calling convention whose caller-saved registers are all clobbered (`clobber_abi("C")`).
    pub clobber_abi: Option<crate::types::CallConv>,
    /// Bitmask of [`AsmOptions`].
    pub options: u16,
}

/// Basic block descriptor inside [`ir::Function`](crate::Function).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BlockData {
    /// Human-readable label (`"entry"`, `"loop"`, `"in_bounds"`).
    pub name: String,
    /// Block parameter `Value`s (`%i: i64, %sum: i64`).
    pub params: Vec<Value>,
    /// Ordered list of instruction indices (`Value(i)`) inside this basic block.
    pub insts: Vec<Value>,
    /// Optional loop unroll hint (`[unroll(N)]`).
    pub unroll_hint: u8,
}

#[cfg(test)]
mod aux_value_tests {
    use super::*;

    #[test]
    fn values_up_to_65535_round_trip() {
        for v in [0u32, 1, 32_767, 32_768, 65_535] {
            assert_eq!(InstNode::aux_value(Value(v)) as u16 as u32, v);
        }
    }

    #[test]
    #[should_panic(expected = "only values up to %65535 fit")]
    fn a_larger_value_stops_instead_of_wrapping() {
        InstNode::aux_value(Value(65_536));
    }
}
