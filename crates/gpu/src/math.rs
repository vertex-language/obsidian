//! Precise math for the GPU backends: `exp`, `exp2`, `log`, `log2`, `sin`, `cos`, `tan`, `pow`
//! and `rsqrt` on `f32` (here) and `f64` (`double`), as functions in plain IR.
//!
//! [`expand_math`] replaces each `FMath` instruction by a call to the function that computes
//! it, and adds the functions used to the module. They need `f64` arithmetic with `fma`,
//! division and square root, and 64-bit integers; no vendor library is involved.
//!
//! - **`f32`**: the argument is widened to `f64` and run through fdlibm's algorithms
//!   (`e_exp.c`, `e_log.c`, and `k_sinf.c` / `k_cosf.c` / `k_tanf.c` with `__rem_pio2f`), then
//!   rounded once to `f32`: within 0.5 ulp for `exp`, `exp2`, `log`, `log2`, `sin`, `cos` and
//!   `pow`, and 0.8 ulp for `tan`, across the whole `f32` range (`sin`/`cos`/`tan` of huge
//!   arguments use a table of 2/π). The cost is `f64` arithmetic, slow on consumer GPUs: use
//!   `.fast` where speed matters more than the last bits.
//! - **`f16`, `bf16`**: in `f32`, and rounded again.
//! - **`.fast`** on these types stays an `FMath` instruction: the backends have approximate
//!   instructions for it. `f64` has none worth the error, so it is always precise.

// The constants are spelled as fdlibm and musl publish them.
#![allow(clippy::excessive_precision, clippy::approx_constant)]

mod double;

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use obsidian_ir::{Block, FloatCC, Function, InstNode, IntCC, MathOp, Module, Opcode, SourceLoc, Sym, Type, Value};

/// Every function this adds to a module has a name that starts with this.
const PREFIX: &str = "__obs_math_";

/// The first 256 bits of 2/π's fraction, as `u32`s from the highest down.
pub const TWO_OVER_PI: [u32; 8] =
    [0xA2F9836E, 0x4E441529, 0xFC2757D1, 0xF534DDC0, 0xDB629599, 0x3C439041, 0xFE5163AB, 0xDEBBC561];
/// The constant that holds [`TWO_OVER_PI`] in an expanded module.
pub const TWO_OVER_PI_SYM: &str = "__obs_two_over_pi";
pub use double::{TWO_OVER_PI64, TWO_OVER_PI64_SYM};

/// Whether `func` is one of the functions [`expand_math`] adds. Their operations must be
/// rounded as written, whatever fast math allows elsewhere.
pub fn is_math_function(func: &Function) -> bool {
    func.name.starts_with(PREFIX)
}

/// `m` with its precise math as calls to functions in plain IR, or `None` if it has none.
/// `fast` treats every `f32`, `f16` and `bf16` operation as `.fast`.
pub fn expand_math(m: &Module, fast: bool) -> Option<Module> {
    let precise = |n: &InstNode| {
        n.op == Opcode::FMath && MathOp::from_raw(n.subop).is_some() && (n.ty == Type::F64 || !(fast || n.subop & MathOp::FAST != 0))
    };
    let found = |f: &Function| f.blocks.iter().flat_map(|b| &b.insts).any(|v| precise(&f.insts[v.index()]));
    if !m.functions.iter().any(found) {
        return None;
    }
    let mut m = m.clone();
    let mut lib = Library::default();
    for fi in 0..m.functions.len() {
        if !found(&m.functions[fi]) {
            continue;
        }
        for b in 0..m.functions[fi].blocks.len() {
            let old = core::mem::take(&mut m.functions[fi].blocks[b].insts);
            let mut new = Vec::with_capacity(old.len());
            for v in old {
                let node = m.functions[fi].insts[v.index()];
                if !precise(&node) {
                    new.push(v);
                    continue;
                }
                let op = MathOp::from_raw(node.subop).expect("checked above");
                let half = !matches!(node.ty, Type::F32 | Type::F64);
                let t = if half { Type::F32 } else { node.ty };
                let sym = lib.function(&mut m, op, t);
                let f = &mut m.functions[fi];
                let mut args: Vec<Value> = node.args[..op.arity()].iter().map(|&a| Value(a)).collect();
                if half {
                    for a in &mut args {
                        *a = insert(f, &mut new, InstNode { op: Opcode::FloatPromote, ty: t, args: [a.0, 0], ..InstNode::TOMBSTONE });
                    }
                }
                let list = f.value_lists.len() as u32;
                f.value_lists.push(args);
                let call = InstNode { op: Opcode::Call, ty: t, use_count: node.use_count, args: [sym.0, list], ..InstNode::TOMBSTONE };
                if half {
                    let r = insert(f, &mut new, InstNode { use_count: 1, ..call });
                    f.insts[v.index()] = InstNode { op: Opcode::FloatDemote, args: [r.0, 0], subop: 0, ..node };
                } else {
                    f.insts[v.index()] = call;
                }
                new.push(v);
            }
            m.functions[fi].blocks[b].insts = new;
        }
    }
    Some(m)
}

/// Adds `node` to the arena and to the end of `block`.
pub(crate) fn insert(f: &mut Function, block: &mut Vec<Value>, node: InstNode) -> Value {
    let v = Value(f.insts.len() as u32);
    f.insts.push(node);
    if !f.locs.is_empty() {
        f.locs.resize(f.insts.len(), SourceLoc::NONE);
    }
    block.push(v);
    v
}

/// The functions and tables added to a module so far.
#[derive(Default)]
struct Library {
    functions: Vec<(MathOp, Type, Sym)>,
    table: Option<Sym>,
    table64: Option<Sym>,
}

impl Library {
    fn function(&mut self, m: &mut Module, op: MathOp, t: Type) -> Sym {
        if let Some(x) = self.functions.iter().find(|x| x.0 == op && x.1 == t) {
            return x.2;
        }
        let trig = matches!(op, MathOp::Sin | MathOp::Cos | MathOp::Tan);
        let table = match t {
            Type::F64 if trig => Some(*self.table64.get_or_insert_with(|| {
                let bytes: Vec<u8> = core::iter::once(0).chain(TWO_OVER_PI64).flat_map(u64::to_le_bytes).collect();
                m.add_const(&free_name(m, TWO_OVER_PI64_SYM), &bytes, 8)
            })),
            _ if trig => Some(*self.table.get_or_insert_with(|| {
                let bytes: Vec<u8> = TWO_OVER_PI.iter().flat_map(|w| w.to_le_bytes()).collect();
                m.add_const(&free_name(m, TWO_OVER_PI_SYM), &bytes, 4)
            })),
            _ => None,
        };
        let name = free_name(m, &alloc::format!("{PREFIX}{}_{}", op.as_str(), t.as_str()));
        let sym = m.add_function(math_function(&name, op, t, table));
        self.functions.push((op, t, sym));
        sym
    }
}

pub(crate) fn free_name(m: &Module, base: &str) -> String {
    let mut name = String::from(base);
    let mut k = 1;
    while m.find_symbol(&name).is_some() {
        name = alloc::format!("{base}_{k}");
        k += 1;
    }
    name
}

/// The function computing `op` on `t` (`f32` or `f64`); `table` is 2/π for `t`.
fn math_function(name: &str, op: MathOp, t: Type, table: Option<Sym>) -> Function {
    let params = vec![t; op.arity()];
    let mut b = B { f: Function::local(name, &params, &[t]), table };
    let x = b.f.block_param_slice(Block::ENTRY)[0];
    let y = b.f.block_param_slice(Block::ENTRY).get(1).copied();
    let r = if t == Type::F64 { b.math_f64(op, x, y) } else { b.math_f32(op, x, y) };
    b.f.ret(&[r]);
    b.f
}

// ---- constants ----------------------------------------------------------------------------

// fdlibm e_exp.c
const LN2HI: f64 = 6.93147180369123816490e-01;
const LN2LO: f64 = 1.90821492927058770002e-10;
const INVLN2: f64 = 1.44269504088896338700e+00;
const P: [f64; 5] = [
    1.66666666666666019037e-01,
    -2.77777777770155933842e-03,
    6.61375632143793436117e-05,
    -1.65339022054652515390e-06,
    4.13813679705723846039e-08,
];
// fdlibm e_log.c (which splits ln 2 as e_exp.c does)
const LG: [f64; 7] = [
    6.666666666666735130e-01,
    3.999999999940941908e-01,
    2.857142874366239149e-01,
    2.222219843214978396e-01,
    1.818357216161805012e-01,
    1.531383769920937332e-01,
    1.479819860511658591e-01,
];
// k_sinf.c, k_cosf.c, k_tanf.c
const S: [f64; 4] = [-0.166666666416265235595, 0.0083333293858894631756, -0.000198393348360966317347, 0.0000027183114939898219064];
const C: [f64; 4] = [-0.499999997251031003120, 0.0416666233237390631894, -0.00138867637746099294692, 0.0000243904487962774090654];
const T: [f64; 6] = [
    0.333331395030791399758,
    0.133392002712976742718,
    0.0533812378445670393523,
    0.0245283181166547278873,
    0.00297435743359967304927,
    0.00946564784943673166728,
];
// e_rem_pio2f.c
const INVPIO2: f64 = 6.36619772367581382433e-01;
const PIO2_1: f64 = 1.57079631090164184570e+00;
const PIO2_1T: f64 = 1.58932547735281966916e-08;
const PIO2: f64 = core::f64::consts::FRAC_PI_2;
/// 2^-64.
const TWO_M64: f64 = f64::from_bits(0x3BF0_0000_0000_0000);

// ---- building -----------------------------------------------------------------------------

/// Builds one function. The short names are `f64` operations.
struct B {
    f: Function,
    table: Option<Sym>,
}

impl B {
    fn d(&mut self, x: f64) -> Value {
        self.f.f64_const(x)
    }
    fn s(&mut self, x: f32) -> Value {
        self.f.f32_const(x)
    }
    fn i(&mut self, x: i64) -> Value {
        self.f.iconst(Type::I32, x)
    }
    fn l(&mut self, x: i64) -> Value {
        self.f.iconst(Type::I64, x)
    }
    fn add(&mut self, a: Value, b: Value) -> Value {
        self.f.fadd(Type::F64, a, b)
    }
    fn sub(&mut self, a: Value, b: Value) -> Value {
        self.f.fsub(Type::F64, a, b)
    }
    fn mul(&mut self, a: Value, b: Value) -> Value {
        self.f.fmul(Type::F64, a, b)
    }
    fn div(&mut self, a: Value, b: Value) -> Value {
        self.f.fdiv(Type::F64, a, b)
    }
    fn neg(&mut self, a: Value) -> Value {
        self.f.fneg(Type::F64, a)
    }
    /// `a*b + c`, rounded once.
    fn fma(&mut self, a: Value, b: Value, c: Value) -> Value {
        self.f.ffma(Type::F64, a, b, c)
    }
    /// `a * k`.
    fn mulk(&mut self, a: Value, k: f64) -> Value {
        let k = self.d(k);
        self.mul(a, k)
    }
    /// `a - k`.
    fn subk(&mut self, a: Value, k: f64) -> Value {
        let k = self.d(k);
        self.sub(a, k)
    }
    /// `k - a`.
    fn ksub(&mut self, k: f64, a: Value) -> Value {
        let k = self.d(k);
        self.sub(k, a)
    }
    /// `a + k`.
    fn addk(&mut self, a: Value, k: f64) -> Value {
        let k = self.d(k);
        self.add(a, k)
    }
    /// `x*a + b` for constants `a` and `b`.
    fn line(&mut self, x: Value, a: f64, b: f64) -> Value {
        let (a, b) = (self.d(a), self.d(b));
        self.fma(x, a, b)
    }
    /// `c[0] + x*(c[1] + x*(... c[n-1]))`.
    fn horner(&mut self, x: Value, c: &[f64]) -> Value {
        let n = c.len();
        let mut acc = self.d(c[n - 1]);
        for &k in c[..n - 1].iter().rev() {
            let k = self.d(k);
            acc = self.fma(acc, x, k);
        }
        acc
    }
    fn sel(&mut self, c: Value, a: Value, b: Value) -> Value {
        let t = self.f.value_type(a);
        self.f.select(t, c, a, b)
    }
    fn and(&mut self, a: Value, b: Value) -> Value {
        self.f.and(Type::I1, a, b)
    }
    fn or(&mut self, a: Value, b: Value) -> Value {
        self.f.or(Type::I1, a, b)
    }
    fn fcmp(&mut self, cc: FloatCC, a: Value, b: Value) -> Value {
        self.f.fcmp(cc, a, b)
    }
    fn is_nan(&mut self, a: Value) -> Value {
        self.f.fcmp(FloatCC::Uno, a, a)
    }
    /// Integer compare with a constant.
    fn icmp(&mut self, cc: IntCC, a: Value, k: i32) -> Value {
        let t = self.f.value_type(a);
        self.f.icmp_imm(t, cc, a, k)
    }
    /// Integer operation with a constant.
    fn ik(&mut self, op: Opcode, a: Value, k: i32) -> Value {
        let t = self.f.value_type(a);
        self.f.binop_imm(op, t, a, k)
    }
    /// The nearest integer to `t` (ties to even), as `f64` and `i32`.
    fn nearest(&mut self, t: Value) -> (Value, Value) {
        let r = self.f.fnearest(Type::F64, t);
        let i = self.f.from_float_sat_s(Type::I32, r);
        (r, i)
    }
    /// 2^k for an `i32` k in -1022..=1023.
    fn pow2(&mut self, k: Value) -> Value {
        let e = self.ik(Opcode::Add, k, 1023);
        let e = self.f.ext_u(Type::I64, e);
        let bits = self.ik(Opcode::Shl, e, 52);
        self.f.bitcast(Type::F64, bits)
    }
    fn demote(&mut self, x: Value) -> Value {
        self.f.float_demote_to(Type::F32, x)
    }
    fn promote(&mut self, x: Value) -> Value {
        self.f.float_promote_to(Type::F64, x)
    }
    fn load(&mut self, t: Type, p: Value, offset: i16) -> Value {
        self.f.load(t, p, offset)
    }
    /// The address of entry `k` (an `i32`) of the table, whose entries are `size` bytes.
    fn table_at(&mut self, k: Value, size: i32) -> Value {
        let base = self.f.ptr_sym(self.table.expect("a table for sin, cos and tan"), 0);
        let k = self.f.ext_u(Type::I64, k);
        let off = self.ik(Opcode::Mul, k, size);
        self.f.ptr_add(base, off)
    }
}

// ---- f32 ----------------------------------------------------------------------------------

impl B {
    /// e^x for an `f64` x (NaN is handled by the caller), clamped to where an `f32` result is
    /// zero or infinite at the ends.
    fn exp64(&mut self, x: Value) -> Value {
        let (lo, hi) = (self.d(-110.0), self.d(100.0));
        let xc = self.f.fmax(Type::F64, x, lo);
        let xc = self.f.fmin(Type::F64, xc, hi);
        let t = self.mulk(xc, INVLN2);
        let (kf, k) = self.nearest(t);
        let khi = self.mulk(kf, LN2HI);
        let hi = self.sub(xc, khi);
        let lo = self.mulk(kf, LN2LO);
        let y = self.exp_tail(hi, lo);
        let scale = self.pow2(k);
        self.mul(y, scale)
    }

    /// e^(hi - lo) for a reduced argument: fdlibm's rational approximation.
    fn exp_tail(&mut self, hi: Value, lo: Value) -> Value {
        let r = self.sub(hi, lo);
        let t2 = self.mul(r, r);
        let poly = self.horner(t2, &P);
        let tp = self.mul(t2, poly);
        let c = self.sub(r, tp);
        let rc = self.mul(r, c);
        let two_c = self.ksub(2.0, c);
        let q = self.div(rc, two_c);
        let a = self.sub(lo, q);
        let b = self.sub(a, hi);
        self.ksub(1.0, b)
    }

    /// ln x for a positive, finite, normal `f64` x.
    fn log64(&mut self, x: Value) -> Value {
        let bits = self.f.bitcast(Type::I64, x);
        let hx = self.ik(Opcode::ShrU, bits, 32);
        let hx = self.f.trunc(Type::I32, hx);
        let hx = self.ik(Opcode::Add, hx, 0x3ff00000 - 0x3fe6a09e);
        let k = self.ik(Opcode::ShrS, hx, 20);
        let k = self.ik(Opcode::Sub, k, 1023);
        let hx = self.ik(Opcode::And, hx, 0xfffff);
        let hx = self.ik(Opcode::Add, hx, 0x3fe6a09e);
        let xn = self.with_high(bits, hx);
        let fr = self.subk(xn, 1.0);
        let ff = self.mul(fr, fr);
        let hfsq = self.mulk(ff, 0.5);
        let den = self.addk(fr, 2.0);
        let s = self.div(fr, den);
        let z = self.mul(s, s);
        let w = self.mul(z, z);
        let even = self.horner(w, &[LG[1], LG[3], LG[5]]);
        let t1 = self.mul(w, even);
        let odd = self.horner(w, &[LG[0], LG[2], LG[4], LG[6]]);
        let t2 = self.mul(z, odd);
        let rr = self.add(t2, t1);
        let dk = self.f.float_from_int_s(Type::F64, k);
        let hr = self.add(hfsq, rr);
        let a = self.mul(s, hr);
        let klo = self.mulk(dk, LN2LO);
        let a = self.add(a, klo);
        let a = self.sub(a, hfsq);
        let a = self.add(a, fr);
        let khi = self.mulk(dk, LN2HI);
        self.add(a, khi)
    }

    /// The `f64` with the low word of `bits` and the high word `hi` (an `i32`).
    fn with_high(&mut self, bits: Value, hi: Value) -> Value {
        let h = self.f.ext_u(Type::I64, hi);
        let h = self.ik(Opcode::Shl, h, 32);
        let lo = self.f.trunc(Type::I32, bits);
        let lo = self.f.ext_u(Type::I64, lo);
        let x = self.f.or(Type::I64, lo, h);
        self.f.bitcast(Type::F64, x)
    }

    /// `(n, y)`: the quadrant (`i32`) and y = x - n·π/2 (`f64`, |y| ≤ π/4) for an `f32` x.
    /// Continues in a new block.
    fn rem_pio2(&mut self, x: Value) -> (Value, Value) {
        let bits = self.f.bitcast(Type::I32, x);
        let abs = self.ik(Opcode::And, bits, 0x7fff_ffff);
        // |x| >= 2^27: the table reduction.
        let big = self.icmp(IntCC::Uge, abs, 0x4d00_0000);
        let medium = self.f.new_block("medium", &[]);
        let large = self.f.new_block("large", &[]);
        let done = self.f.new_block("reduced", &[Type::I32, Type::F64]);
        self.f.br_if(big, large, &[], medium, &[]);
        // fdlibm's medium reduction.
        self.f.switch_to_block(medium);
        let xd = self.promote(x);
        let t = self.mulk(xd, INVPIO2);
        let (nf, n) = self.nearest(t);
        let a = self.mulk(nf, PIO2_1);
        let a = self.sub(xd, a);
        let b = self.mulk(nf, PIO2_1T);
        let y = self.sub(a, b);
        self.f.br(done, &[n, y]);
        // x = m·2^e with m the 24-bit significand; the bits of 2/π from e-1 on, times m,
        // give x·2/π mod 4 as a 2.62 fixed-point number.
        self.f.switch_to_block(large);
        let ex = self.ik(Opcode::ShrU, abs, 23);
        let m = self.ik(Opcode::And, abs, 0x7f_ffff);
        let m = self.ik(Opcode::Or, m, 0x80_0000);
        let m = self.f.ext_u(Type::I64, m);
        let o = self.ik(Opcode::Sub, ex, 152);
        let q = self.ik(Opcode::ShrU, o, 5);
        // (Infinity and NaN are given their result later; keep their load in the table.)
        let q = self.ik(Opcode::And, q, 3);
        let pt = self.table_at(q, 4);
        let words: [Value; 4] = core::array::from_fn(|i| self.load(Type::I32, pt, 4 * i as i16));
        let p: [Value; 3] = core::array::from_fn(|k| {
            let w = self.f.fshl(Type::I32, words[k], words[k + 1], o);
            let w = self.f.ext_u(Type::I64, w);
            self.f.mul(Type::I64, m, w)
        });
        // (p0 << 32) + p1 + (p2 >> 32), wrapping.
        let hi = self.ik(Opcode::Shl, p[0], 32);
        let hi = self.f.add(Type::I64, hi, p[1]);
        let p2h = self.ik(Opcode::ShrU, p[2], 32);
        let hi = self.f.add(Type::I64, hi, p2h);
        // Round to the nearest quadrant; the rest is a signed fraction of a quadrant.
        let half = self.l(1 << 61);
        let nn = self.f.add(Type::I64, hi, half);
        let nn = self.ik(Opcode::ShrU, nn, 62);
        let n = self.f.trunc(Type::I32, nn);
        let fs = self.ik(Opcode::Shl, hi, 2);
        let fd = self.f.float_from_int_s(Type::F64, fs);
        let y = self.mulk(fd, PIO2 * TWO_M64);
        let neg = self.icmp(IntCC::Slt, bits, 0);
        let ny = self.neg(y);
        let y = self.sel(neg, ny, y);
        let zero = self.i(0);
        let nn = self.f.sub(Type::I32, zero, n);
        let n = self.sel(neg, nn, n);
        self.f.br(done, &[n, y]);
        let [n, y] = self.f.switch_to(done);
        (n, y)
    }

    fn sin_poly(&mut self, y: Value) -> Value {
        let z = self.mul(y, y);
        let w = self.mul(z, z);
        let r = self.line(z, S[3], S[2]);
        let s = self.mul(z, y);
        let a = self.line(z, S[1], S[0]);
        let a = self.fma(s, a, y);
        let sw = self.mul(s, w);
        self.fma(sw, r, a)
    }

    fn cos_poly(&mut self, y: Value) -> Value {
        let z = self.mul(y, y);
        let w = self.mul(z, z);
        let r = self.line(z, C[3], C[2]);
        let a = self.line(z, C[0], 1.0);
        let c1 = self.d(C[1]);
        let a = self.fma(w, c1, a);
        let wz = self.mul(w, z);
        self.fma(wz, r, a)
    }

    /// tan(y), or -1/tan(y) when `odd`.
    fn tan_poly(&mut self, y: Value, odd: Value) -> Value {
        let z = self.mul(y, y);
        let r = self.line(z, T[5], T[4]);
        let t = self.line(z, T[3], T[2]);
        let w = self.mul(z, z);
        let s = self.mul(z, y);
        let u = self.line(z, T[1], T[0]);
        let wr = self.fma(w, r, t);
        let a = self.fma(s, u, y);
        let sw = self.mul(s, w);
        let res = self.fma(sw, wr, a);
        let one = self.d(1.0);
        let inv = self.div(one, res);
        let inv = self.neg(inv);
        self.sel(odd, inv, res)
    }

    /// `demote(e^xd)`, or `x` if it is NaN.
    fn exp_f32(&mut self, xd: Value, x: Value) -> Value {
        let e = self.exp64(xd);
        let r = self.demote(e);
        let nan = self.is_nan(x);
        self.sel(nan, x, r)
    }

    /// ln |x| in f64 for an `f32` x, with the special cases left to the caller.
    fn log_core(&mut self, x: Value) -> Value {
        let ax = self.f.abs(Type::F32, x);
        // Keep the core away from 0 and infinity; the caller patches those results.
        let (lo, hi) = (self.s(f32::from_bits(1)), self.s(f32::MAX));
        let safe = self.f.fmax(Type::F32, ax, lo);
        let safe = self.f.fmin(Type::F32, safe, hi);
        let xd = self.promote(safe);
        self.log64(xd)
    }

    fn log_fix(&mut self, x: Value, r: Value) -> Value {
        let zero = self.s(0.0);
        let inf = self.s(f32::INFINITY);
        let (nan, ninf) = (self.s(f32::NAN), self.s(f32::NEG_INFINITY));
        let c = self.fcmp(FloatCC::Lt, x, zero);
        let r = self.sel(c, nan, r);
        let c = self.fcmp(FloatCC::Eq, x, zero);
        let r = self.sel(c, ninf, r);
        let c = self.fcmp(FloatCC::Eq, x, inf);
        let r = self.sel(c, inf, r);
        let c = self.is_nan(x);
        self.sel(c, x, r)
    }

    fn trig(&mut self, op: MathOp, x: Value) -> Value {
        let (n, y) = self.rem_pio2(x);
        let out = if op == MathOp::Tan {
            let odd = self.f.trunc(Type::I1, n);
            self.tan_poly(y, odd)
        } else {
            let s = self.sin_poly(y);
            let c = self.cos_poly(y);
            // sin: quadrants s, c, -s, -c; cos: c, -s, -c, s.
            let q = if op == MathOp::Cos { self.ik(Opcode::Add, n, 1) } else { n };
            let odd = self.f.trunc(Type::I1, q);
            let b1 = self.ik(Opcode::And, q, 2);
            let lower = self.icmp(IntCC::Ne, b1, 0);
            let v = self.sel(odd, c, s);
            let nv = self.neg(v);
            self.sel(lower, nv, v)
        };
        let r = self.demote(out);
        // sin, cos, tan of infinity or NaN are NaN.
        let ax = self.f.abs(Type::F32, x);
        let max = self.s(f32::MAX);
        let fin = self.fcmp(FloatCC::Le, ax, max);
        let nan = self.f.fsub(Type::F32, x, x);
        self.sel(fin, r, nan)
    }

    fn pow_f32(&mut self, x: Value, y: Value) -> Value {
        let l = self.log_core(x);
        let ax = self.f.abs(Type::F32, x);
        let (zero, one, inf) = (self.s(0.0), self.s(1.0), self.s(f32::INFINITY));
        let nan = self.s(f32::NAN);
        // log|x| is -inf at 0 and +inf at infinity.
        let z = self.fcmp(FloatCC::Eq, ax, zero);
        let (nd, pd) = (self.d(f64::NEG_INFINITY), self.d(f64::INFINITY));
        let l = self.sel(z, nd, l);
        let i = self.fcmp(FloatCC::Eq, ax, inf);
        let l = self.sel(i, pd, l);
        let yd = self.promote(y);
        let t = self.mul(yd, l);
        let e = self.exp64(t);
        let r = self.demote(e);
        // Signs and special cases, as C's powf.
        let yr = self.f.fnearest(Type::F32, y);
        let is_int = self.fcmp(FloatCC::Eq, yr, y);
        let half = self.s(0.5);
        let h = self.f.fmul(Type::F32, y, half);
        let hr = self.f.fnearest(Type::F32, h);
        let half_frac = self.fcmp(FloatCC::Ne, hr, h);
        let odd = self.and(is_int, half_frac);
        let xb = self.f.bitcast(Type::I32, x);
        let xneg = self.icmp(IntCC::Slt, xb, 0);
        let flip = self.and(odd, xneg);
        let nr = self.f.fneg(Type::F32, r);
        let r = self.sel(flip, nr, r);
        // x < 0 (finite) and y not an integer: NaN.
        let lt0 = self.fcmp(FloatCC::Lt, x, zero);
        let fin = self.fcmp(FloatCC::Ne, ax, inf);
        let dom = self.and(lt0, fin);
        let notint = self.f.not(Type::I1, is_int);
        let dom = self.and(dom, notint);
        let r = self.sel(dom, nan, r);
        let anynan = self.fcmp(FloatCC::Uno, x, y);
        let r = self.sel(anynan, nan, r);
        // |x| == 1 and y infinite, x == 1, y == 0: 1.
        let a1 = self.fcmp(FloatCC::Eq, ax, one);
        let ay = self.f.abs(Type::F32, y);
        let yinf = self.fcmp(FloatCC::Eq, ay, inf);
        let p1 = self.and(a1, yinf);
        let x1 = self.fcmp(FloatCC::Eq, x, one);
        let p1 = self.or(p1, x1);
        let y0 = self.fcmp(FloatCC::Eq, y, zero);
        let p1 = self.or(p1, y0);
        self.sel(p1, one, r)
    }

    fn math_f32(&mut self, op: MathOp, x: Value, y: Option<Value>) -> Value {
        match op {
            MathOp::Exp => {
                let xd = self.promote(x);
                self.exp_f32(xd, x)
            }
            MathOp::Exp2 => {
                let xd = self.promote(x);
                let t = self.mulk(xd, core::f64::consts::LN_2);
                self.exp_f32(t, x)
            }
            MathOp::Log | MathOp::Log2 => {
                let mut l = self.log_core(x);
                if op == MathOp::Log2 {
                    l = self.mulk(l, core::f64::consts::LOG2_E);
                }
                let r = self.demote(l);
                self.log_fix(x, r)
            }
            MathOp::Sin | MathOp::Cos | MathOp::Tan => self.trig(op, x),
            MathOp::Pow => self.pow_f32(x, y.expect("pow takes two operands")),
            MathOp::Rsqrt => {
                let xd = self.promote(x);
                let r = self.recip_sqrt(xd);
                self.demote(r)
            }
        }
    }

    fn recip_sqrt(&mut self, x: Value) -> Value {
        let s = self.f.fsqrt(Type::F64, x);
        let one = self.d(1.0);
        self.div(one, s)
    }
}

