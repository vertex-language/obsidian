//! Software `f16` / `bf16` for CPU targets.
//!
//! The GPU backends have native half floats. The CPU backends don't, so
//! before CPU codegen this pass rewrites every `f16` / `bf16` value as its
//! 16-bit pattern (`i16`) and every half-float operation as integer code:
//! each operand is widened to `f32` (exact), the operation runs in `f32`, and
//! the result is rounded back to nearest-even. `f32` has more than twice the
//! bits of either half format plus two, so add, sub, mul, div and sqrt are
//! still correctly rounded.
//!
//! What the pass doesn't do:
//! - `f64 → f16` goes through `f32`, so it can round twice;
//! - an `extern` C function taking or returning a half float is called with
//!   its bits in an integer register, not a float one;
//! - `v128` lanes of half floats are left alone.

use alloc::vec;
use alloc::vec::Vec;
use obsidian_ir::{FloatCC, Function, InstNode, IntCC, MathOp, Module, Opcode, Type, Value};

use crate::util::{apply_value_substitutions, recompute_use_counts};

/// The two half formats.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Half {
    F16,
    Bf16,
}

fn half_of(t: Type) -> Option<Half> {
    match t {
        Type::F16 => Some(Half::F16),
        Type::Bf16 => Some(Half::Bf16),
        _ => None,
    }
}

fn is_half(t: Type) -> bool {
    half_of(t).is_some()
}

fn soft(t: Type) -> Type {
    if is_half(t) { Type::I16 } else { t }
}

/// Whether anything in `module` has a half-float type.
pub fn module_has_half(module: &Module) -> bool {
    module.functions.iter().any(function_has_half)
        || module.extern_fns.iter().any(|e| e.params.iter().chain(&e.returns).any(|&t| is_half(t)))
        || module.globals.iter().any(|g| is_half(g.ty))
}

fn function_has_half(f: &Function) -> bool {
    f.param_types.iter().chain(&f.return_types).any(|&t| is_half(t)) || f.insts.iter().any(|n| is_half(n.ty))
}

/// Rewrites every half float in `module` as integer code. Returns whether
/// anything changed.
pub fn soften_module(module: &mut Module) -> bool {
    let mut changed = false;
    for e in &mut module.extern_fns {
        for t in e.params.iter_mut().chain(e.returns.iter_mut()) {
            changed |= is_half(*t);
            *t = soft(*t);
        }
    }
    for g in &mut module.globals {
        changed |= is_half(g.ty);
        g.ty = soft(g.ty);
    }
    for f in &mut module.functions {
        changed |= soften_function(f);
    }
    changed
}

/// Rewrites one function. Returns whether anything changed.
pub fn soften_function(f: &mut Function) -> bool {
    if !function_has_half(f) {
        return false;
    }
    // The original type of each value, before retyping.
    let orig: Vec<Type> = f.insts.iter().map(|n| n.ty).collect();

    // 1. Every half-typed value becomes its bits.
    for t in f.param_types.iter_mut().chain(f.return_types.iter_mut()) {
        *t = soft(*t);
    }
    for n in &mut f.insts {
        if !is_half(n.ty) {
            continue;
        }
        if n.op == Opcode::Const {
            // `i16` constants are stored sign-extended.
            n.args[0] = (n.args[0] as u16 as i16 as i32) as u32;
        }
        n.ty = Type::I16;
    }

    // 2. Each half-float operation becomes a sequence in a scratch block,
    //    spliced in where the operation was.
    let saved_block = f.current_block;
    let scratch = f.new_block("soft_half", &[]);
    let mut subst: Vec<Option<Value>> = vec![None; f.insts.len()];
    let mut dead = Vec::new();
    for b in 0..scratch.index() {
        let old = core::mem::take(&mut f.blocks[b].insts);
        let mut new = Vec::with_capacity(old.len());
        for v in old {
            f.current_block = scratch;
            f.blocks[scratch.index()].insts.clear();
            match rewrite(f, &orig, v) {
                Some(r) => {
                    new.extend(f.blocks[scratch.index()].insts.drain(..));
                    subst[v.index()] = Some(r);
                    dead.push(v);
                }
                None => {
                    // A plain move of bits (load, store, call, select, ...):
                    // the retyping was all it needed.
                    new.push(v);
                }
            }
        }
        f.blocks[b].insts = new;
    }
    f.blocks.pop();
    f.current_block = saved_block;

    subst.resize(f.insts.len(), None);
    apply_value_substitutions(f, &subst);
    for v in dead {
        f.insts[v.index()].op = Opcode::Tombstone;
    }
    recompute_use_counts(f);
    true
}

/// The replacement for `v`, if it's a half-float operation.
fn rewrite(f: &mut Function, orig: &[Type], v: Value) -> Option<Value> {
    let n: InstNode = f.insts[v.index()];
    let ty = orig[v.index()];
    let a = Value(n.args[0]);
    let b = Value(n.args[1]);
    let arg_half = |x: Value| orig.get(x.index()).copied().and_then(half_of);
    use Opcode as O;
    match n.op {
        O::FAdd | O::FSub | O::FMul | O::FDiv | O::FMin | O::FMax | O::FCopysign => {
            let h = half_of(ty)?;
            let (x, y) = (widen(f, a, h), widen(f, b, h));
            let r = f.binop(n.op, Type::F32, x, y);
            Some(narrow(f, r, h))
        }
        O::FSqrt | O::FFloor | O::FCeil | O::FTrunc | O::FNearest => {
            let h = half_of(ty)?;
            let x = widen(f, a, h);
            let r = f.unop(n.op, Type::F32, x);
            Some(narrow(f, r, h))
        }
        // Sign-bit operations need no arithmetic.
        O::Neg if is_half(ty) => {
            let m = f.iconst(Type::I16, -0x8000);
            Some(f.binop(O::Xor, Type::I16, a, m))
        }
        O::Abs if is_half(ty) => {
            let m = f.iconst(Type::I16, 0x7FFF);
            Some(f.binop(O::And, Type::I16, a, m))
        }
        O::FFma => {
            let h = half_of(ty)?;
            let c = f.aux_value(&n);
            let (x, y, z) = (widen(f, a, h), widen(f, b, h), widen(f, c, h));
            let r = f.ffma(Type::F32, x, y, z);
            Some(narrow(f, r, h))
        }
        O::FMath => {
            let h = half_of(ty)?;
            let op = MathOp::from_raw(n.subop & !MathOp::FAST)?;
            let fast = n.subop & MathOp::FAST != 0;
            let x = widen(f, a, h);
            let y = (op.arity() == 2).then(|| widen(f, b, h));
            let r = f.fmath(op, fast, Type::F32, x, y);
            Some(narrow(f, r, h))
        }
        O::FCmp => {
            let h = arg_half(a)?;
            let (x, y) = (widen(f, a, h), widen(f, b, h));
            Some(f.fcmp(FloatCC::from_raw(n.subop)?, x, y))
        }
        O::FloatPromote => {
            let h = arg_half(a)?;
            let x = widen(f, a, h);
            Some(if ty == Type::F64 { f.float_promote_to(Type::F64, x) } else { x })
        }
        O::FloatDemote => {
            let to = half_of(ty)?;
            let x = match orig[a.index()] {
                Type::F32 => a,
                Type::F64 => f.float_demote_to(Type::F32, a),
                t => widen(f, a, half_of(t)?),
            };
            Some(narrow(f, x, to))
        }
        O::FloatFromIntS | O::FloatFromIntU => {
            let h = half_of(ty)?;
            let x = f.unop(n.op, Type::F32, a);
            Some(narrow(f, x, h))
        }
        O::FromFloatSatS | O::FromFloatSatU | O::FromFloatTruncS | O::FromFloatTruncU => {
            let h = arg_half(a)?;
            let x = widen(f, a, h);
            Some(f.unop(n.op, ty, x))
        }
        // `f16 ↔ i16` bit casts are now the value itself.
        O::Bitcast if is_half(ty) || arg_half(a).is_some() => {
            if f.value_type(a) == soft(ty) {
                Some(a)
            } else {
                Some(f.bitcast(soft(ty), a))
            }
        }
        _ => None,
    }
}

/// The `f32` holding half-float bits `x` (exact).
fn widen(f: &mut Function, x: Value, h: Half) -> Value {
    let w = f.ext_u(Type::I32, x);
    match h {
        // bfloat16 is the top half of an f32.
        Half::Bf16 => {
            let bits = f.binop_imm(Opcode::Shl, Type::I32, w, 16);
            f.bitcast(Type::F32, bits)
        }
        // binary16: move exponent and mantissa into place, rebias, then fix
        // up infinities/NaNs (exponent all ones) and subnormals (zero).
        Half::F16 => {
            let em = f.binop_imm(Opcode::And, Type::I32, w, 0x7FFF);
            let o = f.binop_imm(Opcode::Shl, Type::I32, em, 13);
            let exp = f.binop_imm(Opcode::And, Type::I32, o, 0x0F80_0000);
            let normal = f.binop_imm(Opcode::Add, Type::I32, o, (127 - 15) << 23);
            // Inf / NaN: rebias once more so the exponent is all ones.
            let special = f.binop_imm(Opcode::Add, Type::I32, normal, (128 - 16) << 23);
            // Subnormal: renormalize by letting the FPU subtract the implicit one.
            let sub_bits = f.binop_imm(Opcode::Add, Type::I32, normal, 1 << 23);
            let sub_f = f.bitcast(Type::F32, sub_bits);
            let magic = f.f32_const(f32::from_bits(113 << 23));
            let sub_r = f.fsub(Type::F32, sub_f, magic);
            let sub = f.bitcast(Type::I32, sub_r);
            let is_special = f.icmp_imm(Type::I32, IntCC::Eq, exp, 0x0F80_0000);
            let is_sub = f.icmp_imm(Type::I32, IntCC::Eq, exp, 0);
            let t = f.select(Type::I32, is_sub, sub, normal);
            let mag = f.select(Type::I32, is_special, special, t);
            let sign = f.binop_imm(Opcode::And, Type::I32, w, 0x8000);
            let sign = f.binop_imm(Opcode::Shl, Type::I32, sign, 16);
            let bits = f.binop(Opcode::Or, Type::I32, mag, sign);
            f.bitcast(Type::F32, bits)
        }
    }
}

/// The half-float bits nearest `x: f32`, ties to even.
fn narrow(f: &mut Function, x: Value, h: Half) -> Value {
    let bits = f.bitcast(Type::I32, x);
    match h {
        Half::Bf16 => {
            // Round to nearest even on the dropped 16 bits; keep NaNs quiet.
            let hi = f.binop_imm(Opcode::ShrU, Type::I32, bits, 16);
            let lsb = f.binop_imm(Opcode::And, Type::I32, hi, 1);
            let bias = f.binop_imm(Opcode::Add, Type::I32, lsb, 0x7FFF);
            let sum = f.binop(Opcode::Add, Type::I32, bits, bias);
            let rounded = f.binop_imm(Opcode::ShrU, Type::I32, sum, 16);
            let quiet = f.binop_imm(Opcode::Or, Type::I32, hi, 0x40);
            let nan = f.fcmp(FloatCC::Uno, x, x);
            let r = f.select(Type::I32, nan, quiet, rounded);
            f.trunc(Type::I16, r)
        }
        Half::F16 => {
            let sign = f.binop_imm(Opcode::And, Type::I32, bits, i32::MIN);
            let abs = f.binop(Opcode::Xor, Type::I32, bits, sign);
            // Too big for f16 (|x| ≥ 65520 rounds to inf): inf, or a quiet
            // NaN keeping the top of the payload, as hardware conversions do.
            let is_nan = f.icmp_imm(Type::I32, IntCC::Ugt, abs, 0x7F80_0000);
            let payload = f.binop_imm(Opcode::ShrU, Type::I32, abs, 13);
            let payload = f.binop_imm(Opcode::And, Type::I32, payload, 0x3FF);
            let qnan = f.binop_imm(Opcode::Or, Type::I32, payload, 0x7E00);
            let inf = f.iconst(Type::I32, 0x7C00);
            let big_r = f.select(Type::I32, is_nan, qnan, inf);
            let is_big = f.icmp_imm(Type::I32, IntCC::Uge, abs, (127 + 16) << 23);
            // Subnormal result: add a magic number so the FPU rounds the
            // mantissa into place, then take it back out.
            let denorm_magic = ((127 - 15) + (23 - 10) + 1) << 23;
            let abs_f = f.bitcast(Type::F32, abs);
            let magic_f = f.f32_const(f32::from_bits(denorm_magic as u32));
            let sum = f.fadd(Type::F32, abs_f, magic_f);
            let sum_bits = f.bitcast(Type::I32, sum);
            let sub_r = f.binop_imm(Opcode::Sub, Type::I32, sum_bits, denorm_magic);
            let is_sub = f.icmp_imm(Type::I32, IntCC::Ult, abs, 113 << 23);
            // Normal: rebias, round to nearest even on the dropped 13 bits.
            let odd = f.binop_imm(Opcode::ShrU, Type::I32, abs, 13);
            let odd = f.binop_imm(Opcode::And, Type::I32, odd, 1);
            let rebias = f.binop_imm(Opcode::Add, Type::I32, abs, ((15 - 127) << 23) + 0xFFF);
            let rounded = f.binop(Opcode::Add, Type::I32, rebias, odd);
            let norm_r = f.binop_imm(Opcode::ShrU, Type::I32, rounded, 13);
            let small = f.select(Type::I32, is_sub, sub_r, norm_r);
            let mag = f.select(Type::I32, is_big, big_r, small);
            let sign16 = f.binop_imm(Opcode::ShrU, Type::I32, sign, 16);
            let r = f.binop(Opcode::Or, Type::I32, mag, sign16);
            f.trunc(Type::I16, r)
        }
    }
}
