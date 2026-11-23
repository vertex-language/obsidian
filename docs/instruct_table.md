# Obsidian `.obs` Instruction Reference Table (130 / 130 Opcodes)

This document is the ground-truth reference for every `Opcode` implemented in [`crates/ir/src/opcode.rs`](../crates/ir/src/opcode.rs). All **130 opcodes** are exhaustively lowered by both `obsidian-codegen-x86` (`x86_64`) and `obsidian-codegen-aarch64` (`AArch64`) with zero wildcard fallbacks.

Every instruction lives in a flat 16-byte `InstNode`:

```text
InstNode (16 bytes, #[repr(C, align(16))]):
  op:        Opcode   (1 byte)  — discriminant (0..=129)
  ty:        Type     (1 byte)  — primary result type (or Void)
  subop:     u8       (1 byte)  — predicate, ordering, lane kind, hint, or variadic flag
  flags:     u8       (1 byte)  — InstFlags bits [3:0] + explicit align_log2+1 in [7:4]
  use_count: u16      (2 bytes) — saturating count of live downstream uses
  aux16:     i16      (2 bytes) — byte offset, 3rd Value index, lane index, or pool index
  args:      [u32; 2] (8 bytes) — Value, Block, Sym, inline i32, or side-table index
```

---

## Legend & Conventions

- **Type prefix `<T>`**: `i1`, `i8`, `i16`, `i32`, `i64`, `i128`, `f32`, `f64`, `ptr`, `v128` (`I` = integer types `i1..i128`, `F` = `f32`/`f64`).
- **Inline immediates**: When `InstFlags::INLINE_IMM1` (`0x01`) is set, `args[1]` holds a sign-extended `i32` immediate rather than a `Value`.
- **Two-result instructions**: Marked **2-res**. They set `InstFlags::HAS_SECOND_RESULT` (`0x08`) and immediately follow with an `Opcode::ResultProj` node at `Value(self + 1)` holding the secondary output (`%r0, %r1 = ...`).
- **Terminators**: Marked **Term**. Every basic block must end with exactly one terminator (`Opcode::is_terminator() == true`), and no terminator may appear mid-block.

---

## 0. Structural SSA Slots (3)

| # | `Opcode` | `.obs` Syntax | `InstNode` Encoding (`args` / `aux16` / `subop`) | Result | Semantics |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 0 | `Tombstone` | *(omitted)* | `ty=Void`, unused | `void` | Dead or fused instruction slot skipped by codegen and pruned by `prune_tombstones`. |
| 1 | `BlockParam` | `bb(%vN: <T>, ...)` | `args=[block_id, param_idx]` | `<T>` | Incoming function parameter (in `bb0`) or basic-block parameter (in `bb1+`). Replaces SSA `phi` nodes. |
| 2 | `ResultProj` | `%v0, %v1 = ...` | `args=[primary_val, result_idx]` | `<T2>` | Secondary output of a **2-res** instruction (`DivRem*`, `*Ovf*`, `AddCarry`, `SubBorrow`, `MulWide*`, `AtomicCas`, `Call`/`CallIndirect` pair). Always allocated at `primary + 1`. |

---

## 1. Constants, Symbols, Pointers, Stack & Variadics (13)

| # | `Opcode` | `.obs` Syntax | `InstNode` Encoding | Result | Semantics |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 3 | `Const` | `<T>.const <imm>` | Inline `i32` in `args[0]`, or `CONST_POOL64` (`args[0]` = index in `const_pool`; `i128` uses 2 consecutive `u64` entries `[lo, hi]`) | `<T>` | Materializes an integer, float (bit pattern), boolean, pointer, or `i128` constant. |
| 4 | `PtrSym` | `ptr.sym @sym[, offset=N]` | `args=[sym_id, offset_i32]` | `ptr` | Address of a module symbol (`const`, `global`, `tls`, `fn`, or `extern fn`) plus signed byte offset. Lowers via RIP-rel / `ADRP+ADD`, GOT, or native TLS. |
| 5 | `PtrAdd` | `ptr.add %base, %off \| <imm>` | `args=[base, off]` (or `INLINE_IMM1`) | `ptr` | Byte-granular pointer arithmetic `base + off`. |
| 6 | `PtrDiff` | `ptr.diff %p1, %p2` | `args=[p1, p2]` | `i64` / `i32` | Signed byte distance `p1 - p2` (pointer-width integer). |
| 7 | `PtrToInt` | `<I>.to_int %p` | `args=[ptr, 0]` | `<I>` | Reinterprets a pointer as an integer (zero-extended or truncated to target width). |
| 8 | `PtrFromInt` | `ptr.from_int %x` | `args=[int, 0]` | `ptr` | Converts an integer address into a `ptr`. |
| 9 | `StackSlot` | `stack.slot size=N, align=M` | `args=[size_bytes, align_bytes]` | `ptr` | Allocates a fixed-size local stack frame slot. Eligible for `sroa` + `mem2reg` promotion and direct `[SP + off]` folding. |
| 10 | `StackAllocDyn` | `stack.alloc_dyn %bytes, align=M` | `args=[bytes_val, align_bytes]` | `ptr` | Dynamic 16-byte-aligned runtime stack allocation (`alloca`). Forces frame-pointer anchoring (`RBP`/`X29`). |
| 11 | `FrameAddr` | `frame.addr` | `args=[0, 0]` | `ptr` | Returns the current function's frame pointer (`RBP` / `X29`). |
| 12 | `ReturnAddr` | `frame.return_addr` | `args=[0, 0]` | `ptr` | Returns the caller's return address from the frame record. |
| 13 | `VaStart` | `va.start %ap_ptr` | `args=[ap_ptr, 0]` | `void` | Initializes a `va_list` buffer at `ap_ptr` inside a variadic callee (`FnAttrs::variadic`). |
| 14 | `VaEnd` | `va.end %ap_ptr` | `args=[ap_ptr, 0]` | `void` | Finalizes variadic traversal for `ap_ptr`. |
| 15 | `VaArg` | `<T>.va.arg %ap_ptr` | `args=[ap_ptr, 0]` | `<T>` | Reads the next variadic argument of type `<T>` from `ap_ptr` and advances it per target ABI (SysV64 reg-save area, Win64 stack cursor, AAPCS64/Darwin stack cursor). |

---

## 2. Integer Arithmetic (25)

All standard arithmetic wraps modulo `2^W` (two's complement) with no undefined behavior on overflow.

| # | `Opcode` | `.obs` Syntax | `InstNode` Encoding | Result | Semantics |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 16 | `Add` | `<I>.add %a, %b \| <imm>` | `args=[a, b]` (`INLINE_IMM1` opt) | `<I>` | Wrapping addition `a + b` (supports `i8..i128`). |
| 17 | `Sub` | `<I>.sub %a, %b \| <imm>` | `args=[a, b]` (`INLINE_IMM1` opt) | `<I>` | Wrapping subtraction `a - b` (supports `i8..i128`). |
| 18 | `Mul` | `<I>.mul %a, %b \| <imm>` | `args=[a, b]` (`INLINE_IMM1` opt) | `<I>` | Wrapping low-bits multiplication `a * b` (supports `i8..i128`). |
| 19 | `Neg` | `<T>.neg %a` | `args=[a, 0]` | `<I \| F>` | Two's-complement negation `-a` (integers `i8..i128`) or IEEE-754 sign flip (`f32`/`f64`). |
| 20 | `Abs` | `<T>.abs %a` | `args=[a, 0]` | `<I \| F>` | Signed integer absolute value (wrapping at `MIN`) or IEEE-754 `fabs` (`f32`/`f64`). |
| 21 | `DivS` | `<I>.div.s %a, %b` | `args=[a, b]` | `<I>` | Signed truncating division `a / b`. Traps on `b == 0` or `MIN / -1` if unchecked. |
| 22 | `DivU` | `<I>.div.u %a, %b` | `args=[a, b]` | `<I>` | Unsigned division `a / b`. Power-of-2 constants strength-reduce to `ShrU`. |
| 23 | `RemS` | `<I>.rem.s %a, %b` | `args=[a, b]` | `<I>` | Signed remainder `a % b` (sign matches dividend `a`). |
| 24 | `RemU` | `<I>.rem.u %a, %b` | `args=[a, b]` | `<I>` | Unsigned remainder `a % b`. Power-of-2 constants strength-reduce to `And`. |
| 25 | `DivRemS` | `<I>.divrem.s %a, %b` | `args=[a, b]`, `HAS_SECOND_RESULT` | `(<I>, <I>)` **2-res** | Signed `(quotient, remainder)` in a single hardware division sequence. |
| 26 | `DivRemU` | `<I>.divrem.u %a, %b` | `args=[a, b]`, `HAS_SECOND_RESULT` | `(<I>, <I>)` **2-res** | Unsigned `(quotient, remainder)`. |
| 27 | `AddOvfS` | `<I>.add.ovf_s %a, %b` | `args=[a, b]`, `HAS_SECOND_RESULT` | `(<I>, i1)` **2-res** | Signed wrapping sum + `i1` overflow flag. |
| 28 | `AddOvfU` | `<I>.add.ovf_u %a, %b` | `args=[a, b]`, `HAS_SECOND_RESULT` | `(<I>, i1)` **2-res** | Unsigned wrapping sum + `i1` carry-out flag. |
| 29 | `SubOvfS` | `<I>.sub.ovf_s %a, %b` | `args=[a, b]`, `HAS_SECOND_RESULT` | `(<I>, i1)` **2-res** | Signed wrapping difference + `i1` overflow flag. |
| 30 | `SubOvfU` | `<I>.sub.ovf_u %a, %b` | `args=[a, b]`, `HAS_SECOND_RESULT` | `(<I>, i1)` **2-res** | Unsigned wrapping difference + `i1` borrow-out flag. |
| 31 | `MulOvfS` | `<I>.mul.ovf_s %a, %b` | `args=[a, b]`, `HAS_SECOND_RESULT` | `(<I>, i1)` **2-res** | Signed wrapping product + `i1` overflow flag. |
| 32 | `MulOvfU` | `<I>.mul.ovf_u %a, %b` | `args=[a, b]`, `HAS_SECOND_RESULT` | `(<I>, i1)` **2-res** | Unsigned wrapping product + `i1` overflow flag. |
| 33 | `AddSatS` | `<I>.add.sat_s %a, %b` | `args=[a, b]` | `<I>` | Signed saturating addition (clamped to `[INT_MIN, INT_MAX]`). |
| 34 | `AddSatU` | `<I>.add.sat_u %a, %b` | `args=[a, b]` | `<I>` | Unsigned saturating addition (clamped to `[0, UINT_MAX]`). |
| 35 | `SubSatS` | `<I>.sub.sat_s %a, %b` | `args=[a, b]` | `<I>` | Signed saturating subtraction (clamped to `[INT_MIN, INT_MAX]`). |
| 36 | `SubSatU` | `<I>.sub.sat_u %a, %b` | `args=[a, b]` | `<I>` | Unsigned saturating subtraction (clamped at `0`). |
| 37 | `AddCarry` | `<I>.add.carry %a, %b, %cin` | `args=[a, b]`, `aux16=cin`, `HAS_SECOND_RESULT` | `(<I>, i1)` **2-res** | Multi-precision add-with-carry: `(a + b + (cin & 1), carry_out)`. |
| 38 | `SubBorrow` | `<I>.sub.borrow %a, %b, %bin` | `args=[a, b]`, `aux16=bin`, `HAS_SECOND_RESULT` | `(<I>, i1)` **2-res** | Multi-precision subtract-with-borrow: `(a - b - (bin & 1), borrow_out)`. |
| 39 | `MulWideS` | `<I>.mul.wide_s %a, %b` | `args=[a, b]`, `HAS_SECOND_RESULT` | `(<I>, <I>)` **2-res** | Signed full-width multiply returning `(low_half, high_half)`. |
| 40 | `MulWideU` | `<I>.mul.wide_u %a, %b` | `args=[a, b]`, `HAS_SECOND_RESULT` | `(<I>, <I>)` **2-res** | Unsigned full-width multiply returning `(low_half, high_half)`. |

---

## 3. Bitwise, Shifts & Bit Manipulation (20)

Shift and rotate amounts are masked modulo the operand bit-width (`amt & (W - 1)`), including branchless `0..127` masking for `i128`.

| # | `Opcode` | `.obs` Syntax | `InstNode` Encoding | Result | Semantics |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 41 | `And` | `<I>.and %a, %b \| <imm>` | `args=[a, b]` (`INLINE_IMM1` opt) | `<I>` | Bitwise AND `a & b` (`i1..i128`). |
| 42 | `Or` | `<I>.or %a, %b \| <imm>` | `args=[a, b]` (`INLINE_IMM1` opt) | `<I>` | Bitwise OR `a \| b` (`i1..i128`). |
| 43 | `Xor` | `<I>.xor %a, %b \| <imm>` | `args=[a, b]` (`INLINE_IMM1` opt) | `<I>` | Bitwise XOR `a ^ b` (`i1..i128`). |
| 44 | `Not` | `<I>.not %a` | `args=[a, 0]` | `<I>` | Bitwise complement `!a` (`i1..i128`). |
| 45 | `AndNot` | `<I>.and_not %a, %b` | `args=[a, b]` | `<I>` | `a & !b` (maps to AArch64 `BIC`). |
| 46 | `OrNot` | `<I>.or_not %a, %b` | `args=[a, b]` | `<I>` | `a \| !b` (maps to AArch64 `ORN`). |
| 47 | `XorNot` | `<I>.xor_not %a, %b` | `args=[a, b]` | `<I>` | `!(a ^ b)` (maps to AArch64 `EON`). |
| 48 | `Shl` | `<I>.shl %a, %amt \| <imm>` | `args=[a, amt]` (`INLINE_IMM1` opt) | `<I>` | Logical left shift `a << (amt & (W-1))` (`i8..i128`). |
| 49 | `ShrU` | `<I>.shr.u %a, %amt \| <imm>` | `args=[a, amt]` (`INLINE_IMM1` opt) | `<I>` | Logical (unsigned) right shift (`i8..i128`). |
| 50 | `ShrS` | `<I>.shr.s %a, %amt \| <imm>` | `args=[a, amt]` (`INLINE_IMM1` opt) | `<I>` | Arithmetic (sign-preserving) right shift (`i8..i128`). |
| 51 | `Rotl` | `<I>.rotl %a, %amt` | `args=[a, amt]` | `<I>` | Bitwise rotate left. |
| 52 | `Rotr` | `<I>.rotr %a, %amt` | `args=[a, amt]` | `<I>` | Bitwise rotate right. |
| 53 | `Fshl` | `<I>.fshl %hi, %lo, %amt` | `args=[hi, lo]`, `aux16=amt` | `<I>` | Funnel shift left: high `W` bits of `(hi:lo) << (amt % W)`. |
| 54 | `Fshr` | `<I>.fshr %hi, %lo, %amt` | `args=[hi, lo]`, `aux16=amt` | `<I>` | Funnel shift right: low `W` bits of `(hi:lo) >> (amt % W)`. |
| 55 | `Clz` | `<I>.clz %a` | `args=[a, 0]` | `<I>` | Count leading zero bits (`W` if `a == 0`). |
| 56 | `Ctz` | `<I>.ctz %a` | `args=[a, 0]` | `<I>` | Count trailing zero bits (`W` if `a == 0`). |
| 57 | `Popcnt` | `<I>.popcnt %a` | `args=[a, 0]` | `<I>` | Population count (number of set `1` bits). |
| 58 | `ByteSwap` | `<I>.byte_swap %a` | `args=[a, 0]` | `<I>` | Reverses byte order (`bswap` / `rev`). |
| 59 | `BitReverse` | `<I>.bit_reverse %a` | `args=[a, 0]` | `<I>` | Reverses all `W` bits (`rbit` on AArch64; parallel bit-swap on x86-64). |
| 60 | `Clmul` | `<I>.clmul %a, %b` | `args=[a, b]` | `<I>` | Carry-less polynomial multiplication over GF(2) (low `W` bits). |

---

## 4. Comparisons & Branchless Selection (7)

| # | `Opcode` | `.obs` Syntax | `InstNode` Encoding | Result | Semantics |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 61 | `ICmp` | `<I\|ptr>.cmp.<IntCC> %a, %b \| <imm>` | `args=[a, b]` (`INLINE_IMM1` opt), `subop=IntCC` | `i1` | Integer or pointer comparison (`i1..i128`, `ptr`). Fused with `BrIf`/`Select` during codegen. |
| 62 | `FCmp` | `<F>.cmp.<FloatCC> %a, %b` | `args=[a, b]`, `subop=FloatCC` | `i1` | IEEE-754 floating-point comparison with NaN-safe `ord`/`uno` predicates. |
| 63 | `Select` | `<T>.select %cond, %t, %f` | `args=[t, f]`, `aux16=cond_i1` | `<T>` | Branchless conditional select (`cond != 0 ? t : f`). Supports all integer, `i128`, `ptr`, and float types. |
| 64 | `MinS` | `<I>.min.s %a, %b` | `args=[a, b]` | `<I>` | Branchless signed integer minimum. |
| 65 | `MinU` | `<I>.min.u %a, %b` | `args=[a, b]` | `<I>` | Branchless unsigned integer minimum. |
| 66 | `MaxS` | `<I>.max.s %a, %b` | `args=[a, b]` | `<I>` | Branchless signed integer maximum. |
| 67 | `MaxU` | `<I>.max.u %a, %b` | `args=[a, b]` | `<I>` | Branchless unsigned integer maximum. |

---

## 5. Width Conversions, Casts & Bitcasts (12)

| # | `Opcode` | `.obs` Syntax | `InstNode` Encoding | Result | Semantics |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 68 | `ExtU` | `<DstI>.ext.u %a` | `args=[a, 0]` | `<DstI>` | Zero-extend narrower integer (`i1..i64`) to wider integer (`i8..i128`). |
| 69 | `ExtS` | `<DstI>.ext.s %a` | `args=[a, 0]` | `<DstI>` | Sign-extend narrower integer (`i1..i64`) to wider integer (`i8..i128`). |
| 70 | `Trunc` | `<DstI>.trunc %a` | `args=[a, 0]` | `<DstI>` | Truncate wider integer (`i8..i128`) to narrower integer (`i1..i64`). |
| 71 | `Bitcast` | `<Dst>.bitcast %a` | `args=[a, 0]` | `<Dst>` | Same-width raw bit reinterpretation (`i32 <-> f32`, `i64 <-> f64`, `ptr <-> i64`, `v128 <-> i128`). |
| 72 | `FromFloatSatS` | `<I>.from_float.sat_s %f` | `args=[f, 0]` | `<I>` | Saturating float-to-signed-int conversion (`NaN -> 0`, out-of-range clamped to `[INT_MIN, INT_MAX]`). |
| 73 | `FromFloatSatU` | `<I>.from_float.sat_u %f` | `args=[f, 0]` | `<I>` | Saturating float-to-unsigned-int conversion (`NaN / <0 -> 0`, `>MAX -> UINT_MAX`). |
| 74 | `FromFloatTruncS` | `<I>.from_float.trunc_s %f` | `args=[f, 0]` | `<I>` | Truncating (toward zero) float-to-signed-int conversion (`cvttss2si` / `fcvtzs`). |
| 75 | `FromFloatTruncU` | `<I>.from_float.trunc_u %f` | `args=[f, 0]` | `<I>` | Truncating (toward zero) float-to-unsigned-int conversion (`fcvtzu`). |
| 76 | `FloatFromIntS` | `<F>.from_int.s %a` | `args=[a, 0]` | `<F>` | Signed integer to IEEE-754 float (`f32`/`f64`). |
| 77 | `FloatFromIntU` | `<F>.from_int.u %a` | `args=[a, 0]` | `<F>` | Unsigned integer to IEEE-754 float (`f32`/`f64`). |
| 78 | `FloatPromote` | `f64.promote %f32` | `args=[f32, 0]` | `f64` | Lossless IEEE-754 `f32 -> f64` widening (`cvtss2sd` / `fcvt`). |
| 79 | `FloatDemote` | `f32.demote %f64` | `args=[f64, 0]` | `f32` | Round-to-nearest-even `f64 -> f32` narrowing (`cvtsd2ss` / `fcvt`). |

---

## 6. Scalar Floating-Point Math (`f32`, `f64`) (13)

*(Note: `Neg` and `Abs` in Category 2 also accept `f32` and `f64`.)*

| # | `Opcode` | `.obs` Syntax | `InstNode` Encoding | Result | Semantics |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 80 | `FAdd` | `<F>.add %a, %b` | `args=[a, b]` | `<F>` | IEEE-754 addition. |
| 81 | `FSub` | `<F>.sub %a, %b` | `args=[a, b]` | `<F>` | IEEE-754 subtraction. |
| 82 | `FMul` | `<F>.mul %a, %b` | `args=[a, b]` | `<F>` | IEEE-754 multiplication. |
| 83 | `FDiv` | `<F>.div %a, %b` | `args=[a, b]` | `<F>` | IEEE-754 division. |
| 84 | `FSqrt` | `<F>.sqrt %a` | `args=[a, 0]` | `<F>` | IEEE-754 square root. |
| 85 | `FFma` | `<F>.fma %a, %b, %c` | `args=[a, b]`, `aux16=c` | `<F>` | Fused multiply-add `a * b + c` (`fmadd` on AArch64; mul+add / FMA on x86-64). |
| 86 | `FCopysign` | `<F>.copysign %mag, %sign` | `args=[mag, sign]` | `<F>` | Magnitude of `mag` with sign bit of `sign`. |
| 87 | `FFloor` | `<F>.floor %a` | `args=[a, 0]` | `<F>` | Round toward `-infinity`. |
| 88 | `FCeil` | `<F>.ceil %a` | `args=[a, 0]` | `<F>` | Round toward `+infinity`. |
| 89 | `FTrunc` | `<F>.trunc %a` | `args=[a, 0]` | `<F>` | Round toward zero. |
| 90 | `FNearest` | `<F>.nearest %a` | `args=[a, 0]` | `<F>` | Round to nearest, ties to even. |
| 91 | `FMin` | `<F>.min %a, %b` | `args=[a, b]` | `<F>` | Floating-point minimum. |
| 92 | `FMax` | `<F>.max %a, %b` | `args=[a, b]` | `<F>` | Floating-point maximum. |

---

## 7. Memory, Bulk Memory, Prefetch & Atomics (12)

`Load`, `LoadExt`, and `Store` support signed 16-bit byte offsets (`aux16 = -32768..=32767`), `InstFlags::VOLATILE`, and explicit power-of-2 alignment packed in `flags[7:4]`.

| # | `Opcode` | `.obs` Syntax | `InstNode` Encoding | Result | Semantics |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 93 | `Load` | `<T>.load %ptr[, offset=N]` | `args=[ptr, 0]`, `aux16=offset` | `<T>` | Loads a value of any type (`i1..i128`, `f32`, `f64`, `ptr`, `v128`) from `ptr + offset`. |
| 94 | `LoadExt` | `<DstI>.load.<LoadExtKind> %ptr[, offset=N]` | `args=[ptr, 0]`, `aux16=offset`, `subop=LoadExtKind` | `<DstI>` | Sub-word load (`u8`/`s8`/`u16`/`s16`/`u32`/`s32`) zero- or sign-extended into `<DstI>`. |
| 95 | `Store` | `<T>.store %ptr, %val[, offset=N]` | `args=[ptr, val]`, `aux16=offset` | `void` | Stores `val` of any type (`i1..i128`, `f32`, `f64`, `ptr`, `v128`) to `ptr + offset`. |
| 96 | `MemCopy` | `mem.copy %dst, %src, %len \| <u16>` | `args=[dst, src]`, `aux16=len`, `subop=0 (memcpy) \| 1 (memmove)` | `void` | Bulk byte copy (`subop=1` guarantees overlap-safe `memmove` semantics). `INLINE_IMM1` means `aux16 as u16` is a constant byte count. |
| 97 | `MemFill` | `mem.fill %dst, %byte, %len \| <u16>` | `args=[dst, byte_i8]`, `aux16=len` (`INLINE_IMM1` opt) | `void` | Bulk byte fill (`memset`). |
| 98 | `MemPrefetch` | `mem.prefetch %ptr` | `args=[ptr, 0]` | `void` | Hardware L1 read prefetch hint (`prefetcht0` / `prfm pldl1keep`). |
| 99 | `AtomicLoad` | `<I>.atomic.load.<MemOrder> %ptr` | `args=[ptr, 0]`, `subop=MemOrder` | `<I>` | Atomic load with specified memory ordering (`i8`..`i64`, `ptr`). |
| 100 | `AtomicStore` | `<I>.atomic.store.<MemOrder> %ptr, %val` | `args=[ptr, val]`, `subop=MemOrder` | `void` | Atomic store with specified memory ordering. |
| 101 | `AtomicRmw` | `<I>.atomic.rmw.<Op>.<Order> %ptr, %val` | `args=[ptr, val]`, `subop=(Order<<4)\|AtomicRmwOp` | `<I>` | Atomic read-modify-write returning the previous value (`add`, `sub`, `and`, `or`, `xor`, `nand`, `xchg`, `max_s`, `min_s`, `max_u`, `min_u`). |
| 102 | `AtomicCas` | `<I>.atomic.cas.<Order> %ptr, %exp, %des` | `args=[ptr, exp]`, `aux16=des`, `subop=MemOrder`, `HAS_SECOND_RESULT` | `(<I>, i1)` **2-res** | Strong atomic compare-and-swap returning `(observed_old_val, succeeded_i1)`. |
| 103 | `MemFence` | `mem.fence.<MemOrder>` | `args=[0, 0]`, `subop=MemOrder` | `void` | Hardware memory barrier (`mfence` on x86-64; `dmb ish` / `dmb ishld` on AArch64). |
| 104 | `SpinHint` | `cpu.spin_hint` | `args=[0, 0]` | `void` | Spin-loop CPU backoff hint (`pause` on x86-64; `yield` on AArch64). |

---

## 8. Calls, Control Flow & Terminators (11)

| # | `Opcode` | `.obs` Syntax | `InstNode` Encoding | Result | Semantics |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 105 | `Call` | `call @sym(args...)` | `args=[sym_id, value_list_idx]`, `subop=0x80\|fixed_n` if variadic, `HAS_SECOND_RESULT` for Pair return | `void \| <T> \| (<T0>, <T1>)` | Direct ABI call. Supports normal, variadic C ABI (`subop & 0x80 != 0`), `i128`, and 2-register `Pair` returns. |
| 106 | `CallIndirect` | `call.indirect %fn_ptr(args...)` | `args=[fn_ptr, value_list_idx]`, `subop` & `HAS_SECOND_RESULT` as `Call` | `void \| <T> \| (<T0>, <T1>)` | Indirect function-pointer call with full variadic and `Pair` return support. |
| 107 | `CallUnwind` | `call.unwind @sym(args...) -> ok_bb(...), unwind lp_bb(...)` | `args=[sym_id, call_unwind_idx]` | `<T>` **Term** | Invoking call terminator. Branches to `normal_bb` on normal return; registers an Itanium ABI LSDA call-site landing pad at `unwind_bb`. |
| 108 | `ResumeUnwind` | `resume.unwind %exn_ptr` | `args=[exn_ptr, 0]` | `void` **Term** | Resumes stack unwinding by forwarding `exn_ptr` to `_Unwind_Resume`. |
| 109 | `TailCall` | `tailcall @sym(args...)` | `args=[sym_id, value_list_idx]` | `void` **Term** | Constant-stack sibling tail call (`jmp` / `b` after tearing down caller frame). Also synthesized automatically by `obsidian-opt::tco`. |
| 110 | `TailCallIndirect` | `tailcall.indirect %fn_ptr(args...)` | `args=[fn_ptr, value_list_idx]` | `void` **Term** | Constant-stack indirect sibling tail call (`jmp reg` / `br reg`). |
| 111 | `Br` | `br bb(args...)` | `args=[target_bb, value_list_idx]` | `void` **Term** | Unconditional branch passing SSA values to `target_bb`'s block parameters. |
| 112 | `BrIf` | `br_if[.likely\|.unlikely] %cond, bbT(...), bbF(...)` | `args=[cond_i1, br_if_idx]`, `subop=BranchHint` | `void` **Term** | Conditional branch with optional branch-prediction hint and per-edge block arguments. |
| 113 | `BrTable` | `br_table %discr, default=bbD, [k0: bb0, ...]` | `args=[discr, br_table_idx]` | `void` **Term** | Multi-way integer switch. Dense tables (`>= 4` cases, `span <= 256`, `>= 50%` density) lower to O(1) inline PC-relative jump tables (`adr+ldrsw+add+br` / `lea+movsxd+add+jmp`); sparse tables lower to compare-branch chains. |
| 114 | `Ret` | `ret [%v0[, %v1]]` | `args=[value_list_idx, count]` | `void` **Term** | Returns 0, 1, or 2 (`Pair`) values per function ABI and tears down the stack frame. |
| 115 | `Trap` | `trap <TrapReason>` | `args=[0, 0]`, `subop=TrapReason` | `void` **Term** | Intentional hardware trap (`ud2` on x86-64; `brk #imm` on AArch64). |

---

## 9. Portable 128-Bit SIMD (`v128`) (14)

All lane-typed SIMD operations encode `SimdLane` (`i8x16`, `i16x8`, `i32x4`, `i64x2`, `f32x4`, `f64x2`) in `subop[2:0]`. Vector loads and stores use standard `v128.load` (`Opcode::Load`) and `v128.store` (`Opcode::Store`).

| # | `Opcode` | `.obs` Syntax | `InstNode` Encoding | Result | Semantics |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 116 | `V128Splat` | `v128.splat.<lane> %scalar` | `args=[scalar, 0]`, `subop=SimdLane` | `v128` | Broadcasts scalar into every lane of a 128-bit vector. |
| 117 | `V128ExtractLane` | `v128.extract_lane.<lane> %vec, lane` | `args=[vec, 0]`, `aux16=lane_idx`, `subop=SimdLane` | `<elem>` | Extracts a single scalar lane (`lane_idx < lane.lane_count()`). |
| 118 | `V128ReplaceLane` | `v128.replace_lane.<lane> %vec, %val, lane` | `args=[vec, val]`, `aux16=lane_idx`, `subop=SimdLane` | `v128` | Returns `vec` with lane `lane_idx` replaced by `val`. |
| 119 | `V128Shuffle` | `v128.shuffle %a, %b, [16 lanes]` | `args=[a, b]`, `aux16=pool_idx`, `flags=CONST_POOL64` (2 `u64` entries = 16 byte indices `0..32`) | `v128` | Static 16-byte shuffle selecting bytes from `a` (`0..16`) and `b` (`16..32`). |
| 120 | `V128Swizzle` | `v128.swizzle %table, %indices` | `args=[table, indices]`, `subop=I8x16` | `v128` | Dynamic 16-byte table lookup; indices `>= 16` yield `0` (`tbl` on AArch64; `pshufb` on x86-64). |
| 121 | `V128Add` | `v128.add.<lane> %a, %b` | `args=[a, b]`, `subop=SimdLane` | `v128` | Lane-wise addition (wrapping for integers, IEEE-754 for floats). |
| 122 | `V128Sub` | `v128.sub.<lane> %a, %b` | `args=[a, b]`, `subop=SimdLane` | `v128` | Lane-wise subtraction. |
| 123 | `V128Mul` | `v128.mul.<lane> %a, %b` | `args=[a, b]`, `subop=SimdLane` | `v128` | Lane-wise multiplication. |
| 124 | `V128Fma` | `v128.fma.<lane> %a, %b, %c` | `args=[a, b]`, `aux16=c`, `subop=SimdLane` | `v128` | Lane-wise fused multiply-add `a * b + c` (`f32x4`, `f64x2`). |
| 125 | `V128Bitselect` | `v128.bitselect %mask, %a, %b` | `args=[a, b]`, `aux16=mask` | `v128` | Bitwise ternary select `(a & mask) \| (b & !mask)` (`bsl` on AArch64). |
| 126 | `V128Bitmask` | `v128.bitmask.<lane> %vec` | `args=[vec, 0]`, `subop=SimdLane` | `i32` | Packs the sign bit (MSB) of each lane into the low `N` bits of an `i32`. |
| 127 | `V128ReduceAdd` | `v128.reduce_add.<lane> %vec` | `args=[vec, 0]`, `subop=SimdLane` | `<elem>` | Horizontal sum across all lanes. |
| 128 | `V128ReduceMin` | `v128.reduce_min.<lane> %vec` | `args=[vec, 0]`, `subop=SimdLane \| (signed ? 0x80 : 0)` | `<elem>` | Horizontal minimum across all lanes (bit 7 selects signed vs unsigned for integer lanes). |
| 129 | `V128ReduceMax` | `v128.reduce_max.<lane> %vec` | `args=[vec, 0]`, `subop=SimdLane \| (signed ? 0x80 : 0)` | `<elem>` | Horizontal maximum across all lanes (bit 7 selects signed vs unsigned for integer lanes). |

---

## Modifier & Flag Encodings (`subop` & `flags`)

### `IntCC` (`ICmp.subop`)
`0=eq`, `1=ne`, `2=slt`, `3=sle`, `4=sgt`, `5=sge`, `6=ult`, `7=ule`, `8=ugt`, `9=uge`.

### `FloatCC` (`FCmp.subop`)
`0=eq`, `1=ne`, `2=lt`, `3=le`, `4=gt`, `5=ge`, `6=ord` (neither NaN), `7=uno` (either NaN).

### `MemOrder` (`Atomic*.subop`, `MemFence.subop`)
`0=relaxed`, `1=acquire`, `2=release`, `3=acqrel`, `4=seqcst`.

### `AtomicRmwOp` (`AtomicRmw.subop[3:0]`)
`0=add`, `1=sub`, `2=and`, `3=or`, `4=xor`, `5=nand`, `6=xchg`, `7=max_s`, `8=min_s`, `9=max_u`, `10=min_u`.

### `LoadExtKind` (`LoadExt.subop`)
`0=ext_u8`, `1=ext_s8`, `2=ext_u16`, `3=ext_s16`, `4=ext_u32`, `5=ext_s32`.

### `TrapReason` (`Trap.subop`)
`0=unreachable`, `1=bounds_check`, `2=int_overflow`, `3=div_by_zero`, `4=abort`.

### `SimdLane` (`V128*.subop[2:0]`)
`0=i8x16` (16×`i8`), `1=i16x8` (8×`i16`), `2=i32x4` (4×`i32`), `3=i64x2` (2×`i64`), `4=f32x4` (4×`f32`), `5=f64x2` (2×`f64`).

### `BranchHint` (`BrIf.subop`)
`0=Neutral`, `1=LikelyThen` (`.likely`), `2=UnlikelyThen` (`.unlikely`).

### `InstFlags` (`InstNode.flags`)
- Bit `0` (`0x01`): `INLINE_IMM1` — `args[1]` (or `aux16` for `MemCopy`/`MemFill`) is an inline immediate.
- Bit `1` (`0x02`): `VOLATILE` — memory access must not be elided, merged, or reordered.
- Bit `2` (`0x04`): `CONST_POOL64` — `args[0]` (or `aux16` for `V128Shuffle`) indexes `Function::const_pool`.
- Bit `3` (`0x08`): `HAS_SECOND_RESULT` — secondary output exists at `Value(self + 1)` (`Opcode::ResultProj`).
- Bits `7:4`: Explicit memory alignment encoded as `log2(align) + 1` (`0` = natural alignment).
