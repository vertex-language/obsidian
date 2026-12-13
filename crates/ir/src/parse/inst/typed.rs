//! Typed `<ty>.<op>` instruction parsing (constants, ALU, memory, atomics, SIMD, casts).

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::func::Function;
use crate::node::{Sym, Value};
use crate::opcode::{FloatCC, IntCC, LoadExtKind};
use crate::types::Type;

use super::super::{ParseError, parse_type};
use super::{
    extract_mem_attrs, parse_atomic_rmw_op, parse_mem_order, resolve_sym, resolve_val,
    split_top_level_commas,
};

pub(super) fn parse_typed_inst(
    ln: usize,
    rhs: &str,
    head: &str,
    rest: &str,
    func: &mut Function,
    val_map: &BTreeMap<String, Value>,
    sym_map: &BTreeMap<String, Sym>,
) -> Result<Vec<Value>, ParseError> {
    // --- Typed `<ty>.<op>` instructions ---
    let (ty_s, op_s) = head
        .split_once('.')
        .ok_or_else(|| ParseError::new(ln, format!("expected `<ty>.<op>`, got `{head}`")))?;
    let ty = parse_type(ln, ty_s)?;
    let parts = split_top_level_commas(rest);

    if let Some(name) = op_s.strip_prefix("gpu.") {
        let op = crate::opcode::GpuOp::from_name(name)
            .filter(|op| op.is_typed())
            .ok_or_else(|| ParseError::new(ln, format!("unknown typed GPU operation `{head}`")))?;
        let a = resolve_val(ln, parts.first().copied().unwrap_or(""), val_map)?;
        return Ok(alloc::vec![if op.operand_count() == 2 {
            let lane = resolve_val(ln, parts.get(1).copied().unwrap_or(""), val_map)?;
            func.gpu_lane(op, ty, a, lane)
        } else {
            func.gpu_unary(op, ty, a)
        }]);
    }
    const V128_OPS: [&str; 14] = [
        "splat", "extract_lane", "replace_lane", "add", "sub", "mul", "fma", "bitselect", "bitmask",
        "reduce_add", "reduce_min", "reduce_max", "swizzle", "shuffle",
    ];
    if ty.is_vector() && V128_OPS.contains(&op_s.split('.').next().unwrap_or("")) {
        return parse_vec(ln, ty, head, op_s, &parts, func, val_map);
    }
    {
        let (name, fast) = match op_s.strip_suffix(".fast") {
            Some(n) => (n, true),
            None => (op_s, false),
        };
        if let Some(op) = crate::opcode::MathOp::from_name(name).filter(|_| ty.is_float()) {
            if parts.len() != op.arity() {
                return Err(ParseError::new(ln, format!("`{head}` takes {} operands", op.arity())));
            }
            let a = resolve_val(ln, parts[0], val_map)?;
            let b = match op.arity() {
                2 => Some(resolve_val(ln, parts[1], val_map)?),
                _ => None,
            };
            return Ok(alloc::vec![func.fmath(op, fast, ty, a, b)]);
        }
    }

    match op_s {
        "const" => {
            let val_s = parts[0];
            if ty == Type::I128 {
                let v = val_s
                    .parse::<i128>()
                    .or_else(|_| val_s.parse::<u128>().map(|u| u as i128))
                    .map_err(|_| ParseError::new(ln, format!("invalid i128 const `{val_s}`")))?;
                return Ok(alloc::vec![func.i128_const(v)]);
            } else if ty == Type::F16 {
                let bits = if let Some(hex) = val_s.strip_prefix("0x") {
                    u16::from_str_radix(hex, 16).map_err(|_| ParseError::new(ln, format!("invalid f16 const `{val_s}`")))?
                } else {
                    let v = val_s.parse::<f32>().map_err(|_| ParseError::new(ln, format!("invalid f16 const `{val_s}`")))?;
                    crate::types::f32_to_f16_bits(v)
                };
                return Ok(alloc::vec![func.f16_const_bits(bits)]);
            } else if ty == Type::Bf16 {
                let bits = if let Some(hex) = val_s.strip_prefix("0x") {
                    u16::from_str_radix(hex, 16).map_err(|_| ParseError::new(ln, format!("invalid bf16 const `{val_s}`")))?
                } else {
                    let v = val_s.parse::<f32>().map_err(|_| ParseError::new(ln, format!("invalid bf16 const `{val_s}`")))?;
                    crate::types::f32_to_bf16_bits(v)
                };
                return Ok(alloc::vec![func.bf16_const_bits(bits)]);
            } else if ty == Type::F32 {
                let bits = if let Some(hex) = val_s.strip_prefix("0x") {
                    u32::from_str_radix(hex, 16).map_err(|_| ParseError::new(ln, format!("invalid f32 const `{val_s}`")))?
                } else if let Ok(v) = val_s.parse::<f32>() {
                    v.to_bits()
                } else {
                    val_s.parse::<i64>().map_err(|_| ParseError::new(ln, format!("invalid f32 const `{val_s}`")))? as u32
                };
                return Ok(alloc::vec![func.f32_const(f32::from_bits(bits))]);
            }
            if ty == Type::F64 {
                let bits = if let Some(hex) = val_s.strip_prefix("0x") {
                    u64::from_str_radix(hex, 16).map_err(|_| ParseError::new(ln, format!("invalid f64 const `{val_s}`")))?
                } else if let Ok(v) = val_s.parse::<f64>() {
                    if val_s.contains('.') || val_s.contains('e') || val_s.contains('E') {
                        v.to_bits()
                    } else {
                        val_s.parse::<i64>().unwrap_or(v.to_bits() as i64) as u64
                    }
                } else {
                    val_s.parse::<i64>().map_err(|_| ParseError::new(ln, format!("invalid f64 const `{val_s}`")))? as u64
                };
                return Ok(alloc::vec![func.f64_const(f64::from_bits(bits))]);
            }
            let imm = val_s
                .parse::<i64>()
                .map_err(|_| ParseError::new(ln, format!("invalid integer const `{val_s}`")))?;
            return Ok(alloc::vec![func.iconst(ty, imm)]);
        }
        "sym" => {
            let sym = resolve_sym(ln, parts[0], sym_map)?;
            let off = parts
                .get(1)
                .and_then(|s| s.strip_prefix("offset="))
                .and_then(|v| v.trim().parse::<i32>().ok())
                .unwrap_or(0);
            return Ok(alloc::vec![func.ptr_sym(sym, off)]);
        }
        "load" => {
            let ptr = resolve_val(ln, parts[0], val_map)?;
            let (off, align) = extract_mem_attrs(ln, parts.get(1..).unwrap_or(&[]))?;
            return Ok(alloc::vec![func.load_aligned(ty, ptr, off, align)]);
        }
        s if s.starts_with("load.ext_") => {
            let ext = match &s[9..] {
                "u8" => LoadExtKind::U8,
                "s8" => LoadExtKind::S8,
                "u16" => LoadExtKind::U16,
                "s16" => LoadExtKind::S16,
                "u32" => LoadExtKind::U32,
                _ => LoadExtKind::S32,
            };
            let ptr = resolve_val(ln, parts[0], val_map)?;
            let (off, align) = extract_mem_attrs(ln, parts.get(1..).unwrap_or(&[]))?;
            return Ok(alloc::vec![func.load_ext_aligned(ty, ext, ptr, off, align)]);
        }
        "store" => {
            let ptr = resolve_val(ln, parts[0], val_map)?;
            let val = resolve_val(ln, parts[1], val_map)?;
            let (off, align) = extract_mem_attrs(ln, parts.get(2..).unwrap_or(&[]))?;
            func.store_aligned(ty, ptr, val, off, align);
            return Ok(Vec::new());
        }
        s if s.starts_with("atomic.load.") => {
            let order = parse_mem_order(ln, &s[12..])?;
            let ptr = resolve_val(ln, parts[0], val_map)?;
            return Ok(alloc::vec![func.atomic_load(ty, order, ptr)]);
        }
        s if s.starts_with("atomic.store.") => {
            let order = parse_mem_order(ln, &s[13..])?;
            let ptr = resolve_val(ln, parts[0], val_map)?;
            let val = resolve_val(ln, parts[1], val_map)?;
            func.atomic_store(ty, order, ptr, val);
            return Ok(Vec::new());
        }
        s if s.starts_with("atomic.cas.") => {
            let order = parse_mem_order(ln, &s[11..])?;
            let ptr = resolve_val(ln, parts[0], val_map)?;
            let exp = resolve_val(ln, parts[1], val_map)?;
            let des = resolve_val(ln, parts[2], val_map)?;
            let (old, ok) = func.atomic_cas(ty, order, ptr, exp, des);
            return Ok(alloc::vec![old, ok]);
        }
        s if s.starts_with("atomic.rmw.") => {
            let rem = &s[11..];
            let (op_s, ord_s) = rem
                .split_once('.')
                .ok_or_else(|| ParseError::new(ln, format!("invalid atomic.rmw `{s}`")))?;
            let rmw_op = parse_atomic_rmw_op(ln, op_s)?;
            let order = parse_mem_order(ln, ord_s)?;
            let ptr = resolve_val(ln, parts[0], val_map)?;
            let val = resolve_val(ln, parts[1], val_map)?;
            return Ok(alloc::vec![func.atomic_rmw(ty, rmw_op, order, ptr, val)]);
        }
        "add.carry" | "sub.borrow" | "fshl" | "fshr" => {
            if parts.len() != 3 {
                return Err(ParseError::new(ln, format!("`{head}` takes 3 operands")));
            }
            let a = resolve_val(ln, parts[0], val_map)?;
            let b = resolve_val(ln, parts[1], val_map)?;
            let c = resolve_val(ln, parts[2], val_map)?;
            return Ok(match op_s {
                "add.carry" => {
                    let (r, carry) = func.add_carry(ty, a, b, c);
                    alloc::vec![r, carry]
                }
                "sub.borrow" => {
                    let (r, borrow) = func.sub_borrow(ty, a, b, c);
                    alloc::vec![r, borrow]
                }
                "fshl" => alloc::vec![func.fshl(ty, a, b, c)],
                _ => alloc::vec![func.fshr(ty, a, b, c)],
            });
        }
        "fma" => {
            let a = resolve_val(ln, parts[0], val_map)?;
            let b = resolve_val(ln, parts[1], val_map)?;
            let c = resolve_val(ln, parts[2], val_map)?;
            return Ok(alloc::vec![func.ffma(ty, a, b, c)]);
        }
        "va.arg" => {
            let ap = resolve_val(ln, parts.first().copied().unwrap_or(""), val_map)?;
            return Ok(alloc::vec![func.va_arg(ty, ap)]);
        }
        "select" => {
            let c = resolve_val(ln, parts[0], val_map)?;
            let t = resolve_val(ln, parts[1], val_map)?;
            let f = resolve_val(ln, parts[2], val_map)?;
            return Ok(alloc::vec![func.select(ty, c, t, f)]);
        }
        s if s.starts_with("cmp.") => {
            let cc_s = &s[4..];
            let a = resolve_val(ln, parts[0], val_map)?;
            if ty.is_float() {
                let b = resolve_val(ln, parts[1], val_map)?;
                let cc = match cc_s {
                    "eq" => FloatCC::Eq,
                    "ne" => FloatCC::Ne,
                    "lt" => FloatCC::Lt,
                    "le" => FloatCC::Le,
                    "gt" => FloatCC::Gt,
                    "ge" => FloatCC::Ge,
                    "ord" => FloatCC::Ord,
                    "uno" => FloatCC::Uno,
                    _ => return Err(ParseError::new(ln, format!("unknown FloatCC `{cc_s}`"))),
                };
                return Ok(alloc::vec![func.fcmp(cc, a, b)]);
            } else {
                let cc = match cc_s {
                    "eq" => IntCC::Eq,
                    "ne" => IntCC::Ne,
                    "slt" => IntCC::Slt,
                    "sle" => IntCC::Sle,
                    "sgt" => IntCC::Sgt,
                    "sge" => IntCC::Sge,
                    "ult" => IntCC::Ult,
                    "ule" => IntCC::Ule,
                    "ugt" => IntCC::Ugt,
                    "uge" => IntCC::Uge,
                    _ => return Err(ParseError::new(ln, format!("unknown IntCC `{cc_s}`"))),
                };
                if parts[1].starts_with('%') {
                    let b = resolve_val(ln, parts[1], val_map)?;
                    return Ok(alloc::vec![func.icmp(ty, cc, a, b)]);
                } else {
                    let imm = parts[1].parse::<i32>().map_err(|_| ParseError::new(ln, "invalid cmp imm"))?;
                    return Ok(alloc::vec![func.icmp_imm(ty, cc, a, imm)]);
                }
            }
        }
        // Unary ops:
        "neg" => {
            let a = resolve_val(ln, parts[0], val_map)?;
            return Ok(alloc::vec![if ty.is_float() { func.fneg(ty, a) } else { func.neg(ty, a) }]);
        }
        "not" => return Ok(alloc::vec![func.not(ty, resolve_val(ln, parts[0], val_map)?)]),
        "abs" => return Ok(alloc::vec![func.abs(ty, resolve_val(ln, parts[0], val_map)?)]),
        "clz" => return Ok(alloc::vec![func.clz(ty, resolve_val(ln, parts[0], val_map)?)]),
        "ctz" => return Ok(alloc::vec![func.ctz(ty, resolve_val(ln, parts[0], val_map)?)]),
        "popcnt" => return Ok(alloc::vec![func.popcnt(ty, resolve_val(ln, parts[0], val_map)?)]),
        "byte_swap" => return Ok(alloc::vec![func.byte_swap(ty, resolve_val(ln, parts[0], val_map)?)]),
        "bit_reverse" => return Ok(alloc::vec![func.bit_reverse(ty, resolve_val(ln, parts[0], val_map)?)]),
        "ext.u" => return Ok(alloc::vec![func.ext_u(ty, resolve_val(ln, parts[0], val_map)?)]),
        "ext.s" => return Ok(alloc::vec![func.ext_s(ty, resolve_val(ln, parts[0], val_map)?)]),
        "trunc" => {
            let a = resolve_val(ln, parts[0], val_map)?;
            return Ok(alloc::vec![if ty.is_float() { func.ftrunc(ty, a) } else { func.trunc(ty, a) }]);
        }
        "bitcast" => return Ok(alloc::vec![func.bitcast(ty, resolve_val(ln, parts[0], val_map)?)]),
        "to_int" => return Ok(alloc::vec![func.ptr_to_int(ty, resolve_val(ln, parts[0], val_map)?)]),
        "from_int" => return Ok(alloc::vec![func.ptr_from_int(resolve_val(ln, parts[0], val_map)?)]),
        "sqrt" => return Ok(alloc::vec![func.fsqrt(ty, resolve_val(ln, parts[0], val_map)?)]),
        "floor" => return Ok(alloc::vec![func.ffloor(ty, resolve_val(ln, parts[0], val_map)?)]),
        "ceil" => return Ok(alloc::vec![func.fceil(ty, resolve_val(ln, parts[0], val_map)?)]),
        "nearest" => return Ok(alloc::vec![func.fnearest(ty, resolve_val(ln, parts[0], val_map)?)]),
        "promote" => return Ok(alloc::vec![func.float_promote_to(ty, resolve_val(ln, parts[0], val_map)?)]),
        "demote" => return Ok(alloc::vec![func.float_demote_to(ty, resolve_val(ln, parts[0], val_map)?)]),
        "from_int.s" => return Ok(alloc::vec![func.float_from_int_s(ty, resolve_val(ln, parts[0], val_map)?)]),
        "from_int.u" => return Ok(alloc::vec![func.float_from_int_u(ty, resolve_val(ln, parts[0], val_map)?)]),
        "from_float.trunc_s" => return Ok(alloc::vec![func.from_float_trunc_s(ty, resolve_val(ln, parts[0], val_map)?)]),
        "from_float.trunc_u" => return Ok(alloc::vec![func.from_float_trunc_u(ty, resolve_val(ln, parts[0], val_map)?)]),
        "from_float.sat_s" => return Ok(alloc::vec![func.from_float_sat_s(ty, resolve_val(ln, parts[0], val_map)?)]),
        "from_float.sat_u" => return Ok(alloc::vec![func.from_float_sat_u(ty, resolve_val(ln, parts[0], val_map)?)]),
        // Binary ops:
        "add" => {
            let a = resolve_val(ln, parts[0], val_map)?;
            if ty == Type::Ptr {
                if parts[1].starts_with('%') {
                    return Ok(alloc::vec![func.ptr_add(a, resolve_val(ln, parts[1], val_map)?)]);
                } else {
                    let imm = parts[1].parse::<i32>().map_err(|_| ParseError::new(ln, "invalid ptr.add imm"))?;
                    return Ok(alloc::vec![func.ptr_add_imm(a, imm)]);
                }
            }
            if ty.is_float() {
                return Ok(alloc::vec![func.fadd(ty, a, resolve_val(ln, parts[1], val_map)?)]);
            }
            if parts[1].starts_with('%') {
                return Ok(alloc::vec![func.add(ty, a, resolve_val(ln, parts[1], val_map)?)]);
            }
            let imm = parts[1].parse::<i32>().map_err(|_| ParseError::new(ln, "invalid add imm"))?;
            return Ok(alloc::vec![func.add_imm(ty, a, imm)]);
        }
        "sub" => {
            let a = resolve_val(ln, parts[0], val_map)?;
            if ty.is_float() {
                return Ok(alloc::vec![func.fsub(ty, a, resolve_val(ln, parts[1], val_map)?)]);
            }
            if parts[1].starts_with('%') {
                return Ok(alloc::vec![func.sub(ty, a, resolve_val(ln, parts[1], val_map)?)]);
            }
            let imm = parts[1].parse::<i32>().map_err(|_| ParseError::new(ln, "invalid sub imm"))?;
            return Ok(alloc::vec![func.sub_imm(ty, a, imm)]);
        }
        "mul" => {
            let a = resolve_val(ln, parts[0], val_map)?;
            let b = resolve_val(ln, parts[1], val_map)?;
            return Ok(alloc::vec![if ty.is_float() { func.fmul(ty, a, b) } else { func.mul(ty, a, b) }]);
        }
        "div" => {
            let a = resolve_val(ln, parts[0], val_map)?;
            let b = resolve_val(ln, parts[1], val_map)?;
            return Ok(alloc::vec![func.fdiv(ty, a, b)]);
        }
        "div.s" => return Ok(alloc::vec![func.div_s(ty, resolve_val(ln, parts[0], val_map)?, resolve_val(ln, parts[1], val_map)?)]),
        "div.u" => return Ok(alloc::vec![func.div_u(ty, resolve_val(ln, parts[0], val_map)?, resolve_val(ln, parts[1], val_map)?)]),
        "rem.s" => return Ok(alloc::vec![func.rem_s(ty, resolve_val(ln, parts[0], val_map)?, resolve_val(ln, parts[1], val_map)?)]),
        "rem.u" => return Ok(alloc::vec![func.rem_u(ty, resolve_val(ln, parts[0], val_map)?, resolve_val(ln, parts[1], val_map)?)]),
        "and" => {
            let a = resolve_val(ln, parts[0], val_map)?;
            if parts[1].starts_with('%') {
                return Ok(alloc::vec![func.and(ty, a, resolve_val(ln, parts[1], val_map)?)]);
            }
            let imm = parts[1].parse::<i32>().map_err(|_| ParseError::new(ln, "invalid and imm"))?;
            return Ok(alloc::vec![func.and_imm(ty, a, imm)]);
        }
        "or" => return Ok(alloc::vec![func.or(ty, resolve_val(ln, parts[0], val_map)?, resolve_val(ln, parts[1], val_map)?)]),
        "xor" => return Ok(alloc::vec![func.xor(ty, resolve_val(ln, parts[0], val_map)?, resolve_val(ln, parts[1], val_map)?)]),
        "and_not" => return Ok(alloc::vec![func.and_not(ty, resolve_val(ln, parts[0], val_map)?, resolve_val(ln, parts[1], val_map)?)]),
        "or_not" => return Ok(alloc::vec![func.or_not(ty, resolve_val(ln, parts[0], val_map)?, resolve_val(ln, parts[1], val_map)?)]),
        "xor_not" => return Ok(alloc::vec![func.xor_not(ty, resolve_val(ln, parts[0], val_map)?, resolve_val(ln, parts[1], val_map)?)]),
        "shl" => {
            let a = resolve_val(ln, parts[0], val_map)?;
            if parts[1].starts_with('%') {
                return Ok(alloc::vec![func.shl(ty, a, resolve_val(ln, parts[1], val_map)?)]);
            }
            let imm = parts[1].parse::<i32>().map_err(|_| ParseError::new(ln, "invalid shl imm"))?;
            return Ok(alloc::vec![func.shl_imm(ty, a, imm)]);
        }
        "shr.u" => {
            let a = resolve_val(ln, parts[0], val_map)?;
            if parts[1].starts_with('%') {
                return Ok(alloc::vec![func.shr_u(ty, a, resolve_val(ln, parts[1], val_map)?)]);
            }
            let imm = parts[1].parse::<i32>().map_err(|_| ParseError::new(ln, "invalid shr.u imm"))?;
            return Ok(alloc::vec![func.shr_u_imm(ty, a, imm)]);
        }
        "shr.s" => {
            let a = resolve_val(ln, parts[0], val_map)?;
            if parts[1].starts_with('%') {
                return Ok(alloc::vec![func.shr_s(ty, a, resolve_val(ln, parts[1], val_map)?)]);
            }
            let imm = parts[1].parse::<i32>().map_err(|_| ParseError::new(ln, "invalid shr.s imm"))?;
            return Ok(alloc::vec![func.shr_s_imm(ty, a, imm)]);
        }
        "rotl" => return Ok(alloc::vec![func.rotl(ty, resolve_val(ln, parts[0], val_map)?, resolve_val(ln, parts[1], val_map)?)]),
        "rotr" => return Ok(alloc::vec![func.rotr(ty, resolve_val(ln, parts[0], val_map)?, resolve_val(ln, parts[1], val_map)?)]),
        "min.s" => return Ok(alloc::vec![func.min_s(ty, resolve_val(ln, parts[0], val_map)?, resolve_val(ln, parts[1], val_map)?)]),
        "min.u" => return Ok(alloc::vec![func.min_u(ty, resolve_val(ln, parts[0], val_map)?, resolve_val(ln, parts[1], val_map)?)]),
        "max.s" => return Ok(alloc::vec![func.max_s(ty, resolve_val(ln, parts[0], val_map)?, resolve_val(ln, parts[1], val_map)?)]),
        "max.u" => return Ok(alloc::vec![func.max_u(ty, resolve_val(ln, parts[0], val_map)?, resolve_val(ln, parts[1], val_map)?)]),
        "min" => return Ok(alloc::vec![func.fmin(ty, resolve_val(ln, parts[0], val_map)?, resolve_val(ln, parts[1], val_map)?)]),
        "max" => return Ok(alloc::vec![func.fmax(ty, resolve_val(ln, parts[0], val_map)?, resolve_val(ln, parts[1], val_map)?)]),
        "copysign" => return Ok(alloc::vec![func.fcopysign(ty, resolve_val(ln, parts[0], val_map)?, resolve_val(ln, parts[1], val_map)?)]),
        "add.sat_s" => return Ok(alloc::vec![func.add_sat_s(ty, resolve_val(ln, parts[0], val_map)?, resolve_val(ln, parts[1], val_map)?)]),
        "add.sat_u" => return Ok(alloc::vec![func.add_sat_u(ty, resolve_val(ln, parts[0], val_map)?, resolve_val(ln, parts[1], val_map)?)]),
        "sub.sat_s" => return Ok(alloc::vec![func.sub_sat_s(ty, resolve_val(ln, parts[0], val_map)?, resolve_val(ln, parts[1], val_map)?)]),
        "sub.sat_u" => return Ok(alloc::vec![func.sub_sat_u(ty, resolve_val(ln, parts[0], val_map)?, resolve_val(ln, parts[1], val_map)?)]),
        "clmul" => return Ok(alloc::vec![func.clmul(ty, resolve_val(ln, parts[0], val_map)?, resolve_val(ln, parts[1], val_map)?)]),
        "add.ovf_s" => {
            let (v0, v1) = func.add_ovf_s(ty, resolve_val(ln, parts[0], val_map)?, resolve_val(ln, parts[1], val_map)?);
            return Ok(alloc::vec![v0, v1]);
        }
        "add.ovf_u" => {
            let (v0, v1) = func.add_ovf_u(ty, resolve_val(ln, parts[0], val_map)?, resolve_val(ln, parts[1], val_map)?);
            return Ok(alloc::vec![v0, v1]);
        }
        "sub.ovf_s" => {
            let (v0, v1) = func.sub_ovf_s(ty, resolve_val(ln, parts[0], val_map)?, resolve_val(ln, parts[1], val_map)?);
            return Ok(alloc::vec![v0, v1]);
        }
        "sub.ovf_u" => {
            let (v0, v1) = func.sub_ovf_u(ty, resolve_val(ln, parts[0], val_map)?, resolve_val(ln, parts[1], val_map)?);
            return Ok(alloc::vec![v0, v1]);
        }
        "mul.ovf_s" => {
            let (v0, v1) = func.mul_ovf_s(ty, resolve_val(ln, parts[0], val_map)?, resolve_val(ln, parts[1], val_map)?);
            return Ok(alloc::vec![v0, v1]);
        }
        "mul.ovf_u" => {
            let (v0, v1) = func.mul_ovf_u(ty, resolve_val(ln, parts[0], val_map)?, resolve_val(ln, parts[1], val_map)?);
            return Ok(alloc::vec![v0, v1]);
        }
        "mul.wide_s" => {
            let (v0, v1) = func.mul_wide_s(ty, resolve_val(ln, parts[0], val_map)?, resolve_val(ln, parts[1], val_map)?);
            return Ok(alloc::vec![v0, v1]);
        }
        "mul.wide_u" => {
            let (v0, v1) = func.mul_wide_u(ty, resolve_val(ln, parts[0], val_map)?, resolve_val(ln, parts[1], val_map)?);
            return Ok(alloc::vec![v0, v1]);
        }
        "divrem.s" => {
            let (v0, v1) = func.divrem_s(ty, resolve_val(ln, parts[0], val_map)?, resolve_val(ln, parts[1], val_map)?);
            return Ok(alloc::vec![v0, v1]);
        }
        "divrem.u" => {
            let (v0, v1) = func.divrem_u(ty, resolve_val(ln, parts[0], val_map)?, resolve_val(ln, parts[1], val_map)?);
            return Ok(alloc::vec![v0, v1]);
        }
        "diff" => {
            return Ok(alloc::vec![func.ptr_diff(resolve_val(ln, parts[0], val_map)?, resolve_val(ln, parts[1], val_map)?)]);
        }
        _ => {}
    }

    Err(ParseError::new(ln, format!("unsupported instruction `{rhs}`")))
}


/// `<v32|v64|v128>.<op>[.<lane>[.s|.u]] operands`.
fn parse_vec(
    ln: usize,
    vty: Type,
    head: &str,
    op_s: &str,
    parts: &[&str],
    func: &mut Function,
    val_map: &BTreeMap<String, Value>,
) -> Result<Vec<Value>, ParseError> {
    use crate::types::SimdLane;
    let mut it = op_s.split('.');
    let name = it.next().unwrap_or("");
    let lane_s = it.next();
    let sign = it.next();
    let bad = |msg: &str| ParseError::new(ln, format!("`{head}`: {msg}"));
    let lane = match lane_s {
        Some(l) => {
            let parsed = SimdLane::from_name(l).ok_or_else(|| bad("unknown lane kind"))?;
            if parsed.vec_type() != vty {
                return Err(bad(&format!("lane `{l}` belongs to {}, not {}", parsed.vec_type().as_str(), vty.as_str())));
            }
            Some(parsed)
        }
        None => None,
    };
    let need_lane = || lane.ok_or_else(|| bad("needs a lane kind, like `v128.add.i32x4`"));
    let arity = match name {
        "splat" | "bitmask" | "reduce_add" | "reduce_min" | "reduce_max" => 1,
        "add" | "sub" | "mul" | "swizzle" | "extract_lane" => 2,
        "replace_lane" | "fma" | "bitselect" | "shuffle" => 3,
        _ => return Err(bad("unknown vector operation")),
    };
    if parts.len() != arity {
        return Err(bad(&format!("takes {arity} operands")));
    }
    let lane_takes_sign = matches!(name, "reduce_min" | "reduce_max");
    if sign.is_some() && !lane_takes_sign || it.next().is_some() {
        return Err(bad("unexpected suffix"));
    }
    if matches!(name, "bitselect" | "swizzle" | "shuffle") && lane.is_some() {
        return Err(bad("works on bytes and takes no lane kind"));
    }
    let v = |i: usize| resolve_val(ln, parts[i], val_map);
    let lane_index = |s: &str, l: SimdLane| -> Result<u8, ParseError> {
        let i: u8 = s.trim().parse().map_err(|_| bad("lane index must be a number"))?;
        if i >= l.lane_count() {
            return Err(bad(&format!("lane index {i} is past {} lanes", l.lane_count())));
        }
        Ok(i)
    };
    let r = match name {
        "splat" => func.v128_splat(need_lane()?, v(0)?),
        "extract_lane" => {
            let l = need_lane()?;
            let i = lane_index(parts[1], l)?;
            func.v128_extract_lane(l, v(0)?, i)
        }
        "replace_lane" => {
            let l = need_lane()?;
            let i = lane_index(parts[2], l)?;
            func.v128_replace_lane(l, v(0)?, v(1)?, i)
        }
        "add" => func.v128_add(need_lane()?, v(0)?, v(1)?),
        "sub" => func.v128_sub(need_lane()?, v(0)?, v(1)?),
        "mul" => func.v128_mul(need_lane()?, v(0)?, v(1)?),
        "fma" => func.v128_fma(need_lane()?, v(0)?, v(1)?, v(2)?),
        "bitselect" => func.vec_bitselect(vty, v(0)?, v(1)?, v(2)?),
        "bitmask" => func.v128_bitmask(need_lane()?, v(0)?),
        "reduce_add" => func.v128_reduce_add(need_lane()?, v(0)?),
        "reduce_min" | "reduce_max" => {
            let l = need_lane()?;
            let signed = match (l.is_float(), sign) {
                (true, None) => false,
                (false, Some("s")) => true,
                (false, Some("u")) => false,
                (true, Some(_)) => return Err(bad("float lanes take no sign")),
                (false, _) => return Err(bad("integer lanes need a sign: `.s` or `.u`")),
            };
            if name == "reduce_min" { func.v128_reduce_min(l, v(0)?, signed) } else { func.v128_reduce_max(l, v(0)?, signed) }
        }
        "swizzle" => func.vec_swizzle(vty, v(0)?, v(1)?),
        _ => {
            let list = parts[2]
                .trim()
                .strip_prefix('[')
                .and_then(|s| s.strip_suffix(']'))
                .ok_or_else(|| bad("shuffle lanes go in `[...]`"))?;
            let want_bytes: usize = match vty {
                Type::V32 => 4,
                Type::V64 => 8,
                _ => 16,
            };
            let max_idx = (want_bytes * 2) as u8;
            let items: Vec<&str> = list.split(',').map(str::trim).collect();
            if items.len() != want_bytes {
                return Err(bad(&format!("shuffle takes {want_bytes} byte indices")));
            }
            let mut lanes = Vec::with_capacity(want_bytes);
            for s in items {
                let b = s.parse::<u8>().ok().filter(|&b| b < max_idx).ok_or_else(|| bad(&format!("shuffle indices are 0..{max_idx}")))?;
                lanes.push(b);
            }
            func.vec_shuffle(vty, v(0)?, v(1)?, &lanes)
        }
    };
    Ok(alloc::vec![r])
}
