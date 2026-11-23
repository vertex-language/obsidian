//! Real x86-64 silicon opcodes (`Opcode`) and static hardware descriptors (`InstDesc`).
//!
//! **Strict Rule:** Zero compiler pseudo-instructions exist in this module.
//! Every variant in [`Opcode`] is a real hardware instruction decoded by x86-64 silicon.


mod desc;
use crate::cond::FlagSet;
use crate::regs::GprMask;

/// Hardware macro-fusion classification for an ALU/compare instruction when immediately
/// followed by a conditional jump (`Jcc`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum MacroFusionGroup {
    /// Cannot macro-fuse with a following `Jcc`.
    None = 0,
    /// `CMP` and `TEST`: macro-fuses with ALL 16 conditional jumps (`Jcc`) on modern Intel/AMD cores
    /// (unless it is a `CMP [base + index], imm` which un-laminates!).
    CmpOrTest = 1,
    /// `ADD` and `SUB`: macro-fuses with unsigned (`JB`/`JAE`/`JBE`/`JA`), equality (`JE`/`JNE`),
    /// and signed (`JL`/`JGE`/`JLE`/`JG`) jumps.
    AddOrSub = 2,
    /// `AND`: macro-fuses with equality (`JE`/`JNE`), sign (`JS`/`JNS`), and parity (`JP`/`JNP`).
    And = 3,
    /// `INC` and `DEC`: macro-fuses only with equality (`JE`/`JNE`) and signed (`JL`/`JGE`/`JLE`/`JG`)
    /// jumps because `INC`/`DEC` do NOT update `CF`.
    IncOrDec = 4,
}

/// Static hardware instruction descriptor from the Intel SDM / AMD64 manuals.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct InstDesc {
    /// Standard assembly mnemonic (`"add"`, `"lea"`, `"tzcnt"`, `"vfmadd213pd"`, etc.).
    pub mnemonic: &'static str,
    /// `true` if `dst` is destructively tied to `src0` in hardware (`dst = dst op src1`).
    pub tied_dst_src0: bool,
    /// `true` if the operation is commutative across its primary inputs (`a + b == b + a`).
    pub is_commutative: bool,
    /// `EFLAGS` status bits read by this instruction.
    pub flags_read: FlagSet,
    /// `EFLAGS` status bits written or clobbered by this instruction.
    pub flags_written: FlagSet,
    /// Fixed physical GPRs implicitly read by silicon (e.g., `RCX` for variable shifts, `RAX` for `MUL`/`DIV`).
    pub fixed_uses: GprMask,
    /// Fixed physical GPRs implicitly written by silicon (e.g., `RAX` and `RDX` for `MUL`/`DIV`/`CQO`).
    pub fixed_defs: GprMask,
    /// Number of internal RISC micro-operations ($\mu\text{ops}$) emitted into the CPU's DSB ($\mu\text{op}$ cache).
    pub uops: u8,
    /// `true` if the instruction carries a false hardware read dependency on its destination register
    /// (`TZCNT`, `LZCNT`, `POPCNT`, `SQRTSD`, `SQRTSS`, `CVTSI2SD`, `CVTSI2SS`).
    pub has_false_dep: bool,
    /// `true` if a reg-to-reg execution can be eliminated in 0 cycles in the CPU's Register Alias Table (RAT).
    pub rat_move_elim: bool,
    /// Hardware macro-fusion eligibility when paired with an adjacent `Jcc`.
    pub macro_fusion: MacroFusionGroup,
}

/// Real x86-64 silicon instructions.
///
/// Naming suffixes follow hardware operand shapes:
/// - `rr`: register, register
/// - `rm`: register, `[memory]`
/// - `mr`: `[memory]`, register
/// - `ri`: register, immediate
/// - `mi`: `[memory]`, immediate
#[repr(u16)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum Opcode {
    // =========================================================================
    // 1. Data Movement, Zero/Sign Extension & Conditional Moves
    // =========================================================================
    Mov64rr,
    Mov32rr,
    Mov64rm,
    Mov32rm,
    Mov16rm,
    Mov8rm,
    Mov64mr,
    Mov32mr,
    Mov16mr,
    Mov8mr,
    /// `mov r64, imm32` (sign-extended 32-bit immediate, `C7 /0`, 7 bytes, 1 DSB slot)
    Mov64ri32,
    /// `movabs r64, imm64` (full 64-bit immediate, `REX.W + B8+rd`, 10 bytes, consumes 2 DSB slots!)
    Movabs64ri64,
    /// `mov r32, imm32` (`B8+rd`, 5–6 bytes, implicitly zeroes bits `32..64`)
    Mov32ri,
    Movzx64r8,
    Movzx64r16,
    Movzx32r8,
    Movzx32r16,
    Movsx64r8,
    Movsx64r16,
    /// `movsxd r64, r/m32` (`REX.W + 63 /r`)
    Movsxd64r32,
    Cmovcc64rr,
    Cmovcc32rr,
    Cmovcc64rm,
    Xchg64rr,
    Bswap64,
    Bswap32,
    Push64r,
    Pop64r,

    // =========================================================================
    // 2. Non-Destructive 3-Way Address Math (`LEA`)
    // =========================================================================
    /// `lea r64, [base + index * scale + disp]` (non-destructive, 0 flag clobbers, 1 cycle)
    Lea64,
    /// `lea r32, [base + index * scale + disp]` (32-bit result zero-extended to 64 bits)
    Lea32,

    // =========================================================================
    // 3. Binary Integer ALU (64-bit & 32-bit)
    // =========================================================================
    Add64rr, Add32rr, Add64rm, Add32rm, Add64mr, Add64ri, Add32ri,
    Sub64rr, Sub32rr, Sub64rm, Sub32rm, Sub64mr, Sub64ri, Sub32ri,
    Adc64rr, Sbb64rr,
    And64rr, And32rr, And64rm, And32rm, And64ri, And32ri,
    Or64rr,  Or32rr,  Or64rm,  Or32rm,  Or64ri,  Or32ri,
    Xor64rr, Xor32rr, Xor64rm, Xor32rm, Xor64ri, Xor32ri,
    Cmp64rr, Cmp32rr, Cmp8rr, Cmp64rm, Cmp32rm, Cmp8rm, Cmp64mr, Cmp32mr, Cmp8mr, Cmp64ri, Cmp32ri, Cmp8ri, Cmp64mi, Cmp32mi, Cmp8mi,
    Test64rr, Test32rr, Test8rr, Test64mr, Test32mr, Test8mr, Test64ri, Test32ri, Test8ri, Test64mi, Test32mi, Test8mi,

    // =========================================================================
    // 4. Unary Integer ALU, Multiply & Divide
    // =========================================================================
    Inc64r, Dec64r, Neg64r, Neg32r, Not64r, Not32r,
    Imul64rr, Imul32rr, Imul64rri, Imul32rri,
    /// Unsigned `mul r64`: computes `RDX:RAX = RAX * r64`
    Mul64r,
    /// Signed 1-operand `imul r64`: computes `RDX:RAX = RAX * r64`
    Imul1Op64r,
    /// Unsigned `div r64`: divides `RDX:RAX` by `r64` -> quotient `RAX`, remainder `RDX`
    Div64r,
    /// Signed `idiv r64`: divides `RDX:RAX` by `r64` -> quotient `RAX`, remainder `RDX`
    Idiv64r,
    /// `cqo` (`cqto`): sign-extends `RAX` into `RDX:RAX`
    Cqo,
    /// `cdq`: sign-extends `EAX` into `EDX:EAX`
    Cdq,

    // =========================================================================
    // 5. Shifts & Rotates
    // =========================================================================
    Shl64ri, Shl32ri, Shl64rcl, Shl32rcl,
    Shr64ri, Shr32ri, Shr64rcl, Shr32rcl,
    Sar64ri, Sar32ri, Sar64rcl, Sar32rcl,
    Rol64ri, Ror64ri,

    // =========================================================================
    // 6. Bit Manipulation (`ABM`, `BMI1`, `BMI2`)
    // =========================================================================
    /// `popcnt r64, r/m64` (carries false destination dependency on many Intel cores!)
    Popcnt64rr,
    Popcnt32rr,
    /// `tzcnt r64, r/m64` (carries false destination dependency prior to Zen4 / Cannon Lake!)
    Tzcnt64rr,
    Tzcnt32rr,
    /// `lzcnt r64, r/m64` (carries false destination dependency!)
    Lzcnt64rr,
    Lzcnt32rr,
    Bsf64rr,
    Bsr64rr,
    Bt64rr,
    Bt64ri,
    Bts64rr,
    Btr64rr,
    Btc64rr,
    /// BMI1 `andn r64, src1, src2`: non-destructive `dst = !src1 & src2` (VEX-encoded)
    Andn64rrr,
    Andn32rrr,
    /// BMI1 `blsi r64, src`: extract lowest set bit (`dst = src & -src`, VEX-encoded)
    Blsi64rr,
    /// BMI1 `blsmsk r64, src`: mask up to lowest set bit (`dst = src ^ (src - 1)`, VEX-encoded)
    Blsmsk64rr,
    /// BMI1 `blsr r64, src`: reset lowest set bit (`dst = src & (src - 1)`, VEX-encoded)
    Blsr64rr,
    /// BMI2 `bzhi r64, src, idx`: zero high bits starting at bit `idx` (VEX-encoded, 0 CF/OF clobber)
    Bzhi64rrr,
    /// BMI2 `pdep r64, src, mask`: parallel bit deposit (VEX-encoded)
    Pdep64rrr,
    /// BMI2 `pext r64, src, mask`: parallel bit extract (VEX-encoded)
    Pext64rrr,
    /// BMI2 `rorx r64, src, imm8`: flagless non-destructive rotate right (VEX-encoded!)
    Rorx64rri,
    /// BMI2 `shlx r64, src, cnt`: flagless non-destructive shift left (VEX-encoded, no `RCX` tie!)
    Shlx64rrr,
    /// BMI2 `shrx r64, src, cnt`: flagless non-destructive logical shift right (VEX-encoded)
    Shrx64rrr,
    /// BMI2 `sarx r64, src, cnt`: flagless non-destructive arithmetic shift right (VEX-encoded)
    Sarx64rrr,
    /// BMI2 `mulx hi, lo, src`: flagless unsigned multiply with explicit `RDX` source (VEX-encoded)
    Mulx64rrr,

    // =========================================================================
    // 7. Control Flow, Flag Materialization & System Instructions
    // =========================================================================
    JmpRel8,
    JmpRel32,
    Jmp64r,
    Jmp64m,
    JccRel8,
    JccRel32,
    Setcc8r,
    CallRel32,
    Call64r,
    Call64m,
    Ret,
    Ud2,
    Nop,
    Int3,
    Syscall,
    Pause,
    Mfence,
    Lfence,
    Sfence,

    // =========================================================================
    // 8. SSE / AVX / FMA Scalar & Vector Operations (`XMM` / `YMM`)
    // =========================================================================
    MovapsRr, MovupsRr, MovapdRr, MovupdRr, MovdqaRr, MovdquRr,
    MovssRr, MovsdRr,
    MovqXmmGpr, MovqGprXmm,
    AddpsRr, AddpdRr, AddssRr, AddsdRr,
    SubpsRr, SubpdRr, SubssRr, SubsdRr,
    MulpsRr, MulpdRr, MulssRr, MulsdRr,
    DivpsRr, DivpdRr, DivssRr, DivsdRr,
    /// Scalar single-precision square root (`sqrtss xmm1, xmm2` — false dependency on `xmm1`!)
    SqrtssRr,
    /// Scalar double-precision square root (`sqrtsd xmm1, xmm2` — false dependency on `xmm1`!)
    SqrtsdRr,
    XorpsRr, XorpdRr, PxorRr,
    PadddRr, PaddqRr, PsubdRr, PsubqRr, PcmpeqbRr, PmovmskbGprXmm,
    UcomissRr, UcomisdRr,
    /// Convert 64-bit integer to scalar double (`cvtsi2sd xmm1, r64` — false dependency on high bits of `xmm1`!)
    Cvtsi2sd64Rr,
    Cvtsd2si64Rr,
    /// AVX non-destructive 3-operand instructions (VEX-encoded)
    VaddpsRrr, VaddpdRrr, VmulpsRrr, VmulpdRrr, VxorpsRrr, VpxorRrr,
    /// FMA3 fused multiply-add: `dst = (dst * src1) + src2` (VEX-encoded)
    Vfmadd213psRrr, Vfmadd213pdRrr, Vfmadd213ssRrr, Vfmadd213sdRrr,
}

