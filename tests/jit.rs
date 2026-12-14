//! The JIT, on this machine's own target: what needs Rust on the other side
//! of the call. Host functions resolved into JIT code, data and globals,
//! calls in both directions in the platform's C ABI (Rust's `extern "C"` is
//! the reference), frame records, and emulated TLS.
//!
//! Every test builds its module for `common::host_target()` and does
//! nothing on a machine that isn't one of the supported targets.

mod common;

use obsidian::ir::{self, CallConv, Function, IntCC, Linkage, Module, Type};

/// The host target, or `None` (and the test passes vacuously) elsewhere.
fn host() -> Option<ir::Target> {
    common::host_target().map(|t| t.target)
}

fn load(m: &Module, extra: &[(&str, *const u8)]) -> obsidian_jit::JitModule {
    ir::verify_module(m).expect("verifies");
    let art = common::compile_for_jit(m).expect("compiles");
    common::jit_load(&art, extra).expect("loads")
}

// ---------------------------------------------------------------------------
// Host functions, data and globals
// ---------------------------------------------------------------------------

extern "C" fn host_triple_plus_one(x: i64) -> i64 {
    x * 3 + 1
}

/// `step(x)` reads a constant, bumps a global, calls a local multi-block
/// helper and a host function, before and after optimization (which
/// inlines the helper and promotes its slots).
#[test]
fn host_callback_constant_and_global() {
    let Some(target) = host() else { return };
    for level in [obsidian::opt::OptLevel::None, obsidian::opt::OptLevel::Default] {
        let mut m = Module::new("jit_demo", target);
        let base = m.add_const("BASE_VAL", &5i64.to_le_bytes(), 8);
        let counter = m.add_global_i64("HIT_COUNT", 0, 8);
        let host_fn = m.add_extern_fn("host_triple_plus_one", CallConv::C, &[Type::I64], &[Type::I64], false);

        let mut clamp = Function::local("clamp_nonneg", &[Type::I64], &[Type::I64]);
        let [x] = clamp.params();
        let slot = clamp.stack_slot(16, 8);
        clamp.i64_store(slot, x, 0);
        let zero = clamp.i64_const(0);
        clamp.i64_store(slot, zero, 8);
        let v = clamp.i64_load(slot, 0);
        let neg = clamp.i64_cmp(IntCC::Slt, v, zero);
        let neg_bb = clamp.new_block("neg", &[]);
        let pos_bb = clamp.new_block("pos", &[]);
        clamp.br_if(neg, neg_bb, &[], pos_bb, &[]);
        let [] = clamp.switch_to(neg_bb);
        let z = clamp.i64_load(slot, 8);
        clamp.ret(&[z]);
        let [] = clamp.switch_to(pos_bb);
        let v = clamp.i64_load(slot, 0);
        clamp.ret(&[v]);
        let clamp = m.add_function(clamp);

        let mut f = Function::export("step", &[Type::I64], &[Type::I64]);
        let [x] = f.params();
        let clamped = f.call(clamp, &[x], Type::I64);
        let pb = f.ptr_sym(base, 0);
        let b = f.i64_load(pb, 0);
        let arg = f.i64_add(clamped, b);
        let scaled = f.call(host_fn, &[arg], Type::I64);
        let pc = f.ptr_sym(counter, 0);
        let old = f.i64_load(pc, 0);
        let new = f.i64_add_imm(old, 1);
        f.i64_store(pc, new, 0);
        let total = f.i64_add(scaled, new);
        f.ret(&[total]);
        m.add_function(f);
        obsidian::opt::optimize_module(&mut m, level);

        let jit = load(&m, &[("host_triple_plus_one", host_triple_plus_one as *const u8)]);
        let step: extern "C" fn(i64) -> i64 = unsafe { jit.get_fn("step") }.unwrap();
        assert_eq!(step(7), 38, "{level:?}: 3 * (7 + 5) + 1 + 1");
        assert_eq!(step(-10), 18, "{level:?}: 3 * (0 + 5) + 1 + 2");
        let count = jit.get_symbol_ptr("HIT_COUNT").expect("HIT_COUNT is exported");
        assert_eq!(unsafe { *(count as *const i64) }, 2, "{level:?}: the global is visible to the host");
    }
}

// ---------------------------------------------------------------------------
// Calls from Rust into JIT code, in the C ABI
// ---------------------------------------------------------------------------

/// i128 arguments and return values, checked against Rust's own arithmetic.
#[test]
fn rust_calls_i128_functions() {
    let Some(target) = host() else { return };
    let mut m = Module::new("i128_abi", target);
    let mut f = Function::export("i128_arith", &[Type::I128, Type::I128], &[Type::I128]);
    let [a, b] = f.params();
    let sum = f.i128_add(a, b);
    let three = f.i128_const(3);
    let prod = f.i128_mul(sum, three);
    let x = f.i128_xor(a, b);
    let r = f.i128_sub(prod, x);
    f.ret(&[r]);
    m.add_function(f);
    for (name, op) in [("shl", 0), ("shr_u", 1), ("shr_s", 2)] {
        let mut f = Function::export(&format!("i128_{name}"), &[Type::I128, Type::I64], &[Type::I128]);
        let [v, s] = f.params();
        let r = match op {
            0 => f.i128_shl(v, s),
            1 => f.i128_shr_u(v, s),
            _ => f.i128_shr_s(v, s),
        };
        f.ret(&[r]);
        m.add_function(f);
    }
    let jit = load(&m, &[]);
    unsafe {
        let arith: extern "C" fn(i128, i128) -> i128 = jit.get_fn("i128_arith").unwrap();
        let a: i128 = 0x0123_4567_89AB_CDEF_FEDC_BA98_7654_3210;
        let b: i128 = 0x0000_0001_0000_0002_0000_0003_0000_0004;
        assert_eq!(arith(a, b), a.wrapping_add(b).wrapping_mul(3).wrapping_sub(a ^ b));
        let shl: extern "C" fn(i128, i64) -> i128 = jit.get_fn("i128_shl").unwrap();
        let shr_u: extern "C" fn(u128, i64) -> u128 = jit.get_fn("i128_shr_u").unwrap();
        let shr_s: extern "C" fn(i128, i64) -> i128 = jit.get_fn("i128_shr_s").unwrap();
        let u: u128 = 0xF123_4567_89AB_CDEF_1122_3344_5566_7788;
        for sh in [0i64, 1, 7, 37, 63, 64, 65, 100, 127] {
            assert_eq!(shl(u as i128, sh), (u as i128).wrapping_shl(sh as u32), "shl {sh}");
            assert_eq!(shr_u(u, sh), u.wrapping_shr(sh as u32), "shr_u {sh}");
            assert_eq!(shr_s(u as i128, sh), (u as i128).wrapping_shr(sh as u32), "shr_s {sh}");
        }
    }
}

/// Mixed f64, f32 and integer arguments, and float results.
#[test]
fn rust_calls_float_functions() {
    let Some(target) = host() else { return };
    let mut m = Module::new("float_abi", target);
    let mut f = Function::export("fp_pipeline", &[Type::F64, Type::F64, Type::I64, Type::F32], &[Type::F64]);
    let [a, b, i, bias] = f.params();
    let root = f.f64_sqrt(a);
    let i_f = f.float_from_int_s(Type::F64, i);
    let prod = f.f64_mul(b, i_f);
    let sum = f.f64_add(root, prod);
    let bias64 = f.float_promote(bias);
    let r = f.f64_add(sum, bias64);
    f.ret(&[r]);
    m.add_function(f);
    let mut f = Function::export("f32_scale", &[Type::F32, Type::I32], &[Type::F32]);
    let [x, n] = f.params();
    let nf = f.float_from_int_s(Type::F32, n);
    let r = f.f32_mul(x, nf);
    f.ret(&[r]);
    m.add_function(f);
    let jit = load(&m, &[]);
    unsafe {
        let pipeline: extern "C" fn(f64, f64, i64, f32) -> f64 = jit.get_fn("fp_pipeline").unwrap();
        assert_eq!(pipeline(144.0, 2.5, 4, 1.5), 23.5);
        let scale: extern "C" fn(f32, i32) -> f32 = jit.get_fn("f32_scale").unwrap();
        assert_eq!(scale(1.25, -4), -5.0);
    }
}

/// Two-f64 returns are a `{ double, double }` struct in C: in xmm0/xmm1 on
/// x86-64 SysV and d0/d1 on AArch64. (Win64 returns it through memory, so
/// this doesn't apply there.)
#[cfg(not(windows))]
#[test]
fn rust_receives_float_pair() {
    #[repr(C)]
    #[derive(Debug, PartialEq)]
    struct F2 {
        a: f64,
        b: f64,
    }
    let Some(target) = host() else { return };
    let mut m = Module::new("pair_abi", target);
    let mut f = Function::export("swap_scale", &[Type::F64, Type::F64], &[Type::F64, Type::F64]);
    let [a, b] = f.params();
    let two = f.f64_const(2.0);
    let b2 = f.f64_mul(b, two);
    f.ret(&[b2, a]);
    m.add_function(f);
    let jit = load(&m, &[]);
    let swap: extern "C" fn(f64, f64) -> F2 = unsafe { jit.get_fn("swap_scale") }.unwrap();
    assert_eq!(swap(1.5, 4.25), F2 { a: 8.5, b: 1.5 });
}

/// A four-f64 return is a homogeneous float aggregate on AArch64: d0-d3.
#[cfg(target_arch = "aarch64")]
#[test]
fn rust_receives_hfa4() {
    #[repr(C)]
    #[derive(Debug, PartialEq)]
    struct F4([f64; 4]);
    let Some(target) = host() else { return };
    let mut m = Module::new("hfa_abi", target);
    let mut f = Function::export("rotate_hfa4", &[Type::F64; 4], &[Type::F64; 4]);
    let [a, b, c, d] = f.params();
    f.ret(&[b, c, d, a]);
    m.add_function(f);
    let jit = load(&m, &[]);
    let rot: extern "C" fn(f64, f64, f64, f64) -> F4 = unsafe { jit.get_fn("rotate_hfa4") }.unwrap();
    assert_eq!(rot(1.5, 2.5, 3.5, 4.5), F4([2.5, 3.5, 4.5, 1.5]));
}

/// A 24-byte struct passed by value (on the stack on x86-64 SysV, as a
/// pointer to a caller-made copy on AArch64) and a sign-extended i8.
#[test]
fn rust_passes_struct_by_value_and_narrow_int() {
    #[repr(C)]
    struct V3 {
        x: i64,
        y: i64,
        z: i64,
    }
    let Some(target) = host() else { return };
    let mut m = Module::new("byval_abi", target);
    let mut f = Function::export("consume_vec3", &[Type::Ptr, Type::I8], &[Type::I64]);
    f.set_param_byval(0, 24, 8);
    f.set_param_ext(1, ir::ArgExt::Sext);
    let [p, d] = f.params();
    let x = f.i64_load(p, 0);
    let y = f.i64_load(p, 8);
    let z = f.i64_load(p, 16);
    let clobber = f.i64_const(999_999);
    f.i64_store(p, clobber, 0);
    let d = f.ext_s(Type::I64, d);
    let s = f.i64_add(x, y);
    let s = f.i64_add(s, z);
    let s = f.i64_add(s, d);
    f.ret(&[s]);
    m.add_function(f);
    let jit = load(&m, &[]);
    let consume: extern "C" fn(V3, i8) -> i64 = unsafe { jit.get_fn("consume_vec3") }.unwrap();
    let v = V3 { x: 10, y: 20, z: 30 };
    assert_eq!(consume(V3 { ..v }, -5), 55);
    assert_eq!(v.x, 10, "the callee wrote to its own copy");
}

/// A variadic JIT function called from Rust as a C variadic function, with
/// arguments in registers and on the stack.
#[test]
fn rust_calls_variadic_function() {
    let Some(target) = host() else { return };
    let mut m = Module::new("va_abi", target);
    let mut f = Function::export("va_sum", &[Type::I64], &[Type::I64]);
    f.set_variadic(true);
    let [count] = f.params();
    let ap = f.stack_slot(32, 8);
    f.va_start(ap);
    let lp = f.new_block("loop", &[Type::I64, Type::I64]);
    let body = f.new_block("body", &[]);
    let done = f.new_block("done", &[]);
    let z = f.i64_const(0);
    f.br(lp, &[z, z]);
    let [i, acc] = f.switch_to(lp);
    let more = f.i64_cmp(IntCC::Slt, i, count);
    f.br_if(more, body, &[], done, &[]);
    let [] = f.switch_to(body);
    let x = f.va_arg(Type::I64, ap);
    let acc2 = f.i64_add(acc, x);
    let i2 = f.i64_add_imm(i, 1);
    f.br(lp, &[i2, acc2]);
    let [] = f.switch_to(done);
    f.va_end(ap);
    f.ret(&[acc]);
    m.add_function(f);
    let jit = load(&m, &[]);
    let va_sum: unsafe extern "C" fn(i64, ...) -> i64 = unsafe { jit.get_fn("va_sum") }.unwrap();
    unsafe {
        assert_eq!(va_sum(3, 10i64, 20i64, 30i64), 60, "three in registers");
        assert_eq!(va_sum(10, 10i64, 20i64, 30i64, 40i64, 50i64, 60i64, 70i64, 80i64, 90i64, 100i64), 550, "ten, some on the stack");
    }
}

// ---------------------------------------------------------------------------
// Calls from JIT code into C
// ---------------------------------------------------------------------------

/// JIT code calls libc's `snprintf` with integer, float and pointer
/// variadic arguments (on x86-64 the caller must also set %al), then `strlen`.
#[cfg(unix)]
#[test]
fn jit_calls_c_variadic_function() {
    let Some(target) = host() else { return };
    let mut m = Module::new("calls_snprintf", target);
    let fmt = m.add_const("FMT", b"n=%d f=%.1f s=%s\0", 1);
    let tag = m.add_const("TAG", b"ok\0", 1);
    let snprintf = m.add_extern_fn("snprintf", CallConv::C, &[Type::Ptr, Type::I64, Type::Ptr], &[Type::I32], true);
    let mut f = Function::export("format_into", &[Type::Ptr], &[Type::I32]);
    let [buf] = f.params();
    let cap = f.i64_const(64);
    let pfmt = f.ptr_sym(fmt, 0);
    let n = f.i32_const(42);
    let x = f.f64_const(3.5);
    let s = f.ptr_sym(tag, 0);
    let written = f.call_variadic(snprintf, 3, &[buf, cap, pfmt, n, x, s], Type::I32);
    f.ret(&[written]);
    m.add_function(f);
    let jit = load(&m, &[]);
    let format_into: extern "C" fn(*mut u8) -> i32 = unsafe { jit.get_fn("format_into") }.unwrap();
    let mut buf = [0u8; 64];
    let written = format_into(buf.as_mut_ptr());
    let text = std::ffi::CStr::from_bytes_until_nul(&buf).unwrap().to_str().unwrap();
    assert_eq!(text, "n=42 f=3.5 s=ok");
    assert_eq!(written, 15);
}

// ---------------------------------------------------------------------------
// Frame records
// ---------------------------------------------------------------------------

/// Returns its caller's frame pointer (x29 or rbp), which it doesn't touch.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[unsafe(naked)]
extern "C" fn caller_frame_pointer() -> usize {
    #[cfg(target_arch = "x86_64")]
    core::arch::naked_asm!("mov rax, rbp", "ret");
    #[cfg(target_arch = "aarch64")]
    core::arch::naked_asm!("mov x0, x29", "ret");
}

/// A JIT function with a frame points its frame pointer at a frame record
/// whose return address leads back into its caller, even while it has
/// moved the stack pointer with `stack.alloc_dyn`, and still returns
/// cleanly from there.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn frame_pointer_chain() {
    let Some(target) = host() else { return };
    let mut m = Module::new("frames", target);
    let mut f = Function::export("calls_back", &[Type::Ptr, Type::I64], &[Type::I64]);
    let [cb, n] = f.params();
    let size = f.i64_const(64);
    let buf = f.stack_alloc_dyn(size, 16);
    f.i64_store(buf, n, 0);
    let fp = f.call_indirect(cb, &[], Type::I64);
    let back = f.i64_load(buf, 0);
    let ok = f.i64_cmp(IntCC::Eq, back, n);
    let ok = f.ext_u(Type::I64, ok);
    // Returns the frame pointer with bit 0 set if `n` survived the call.
    let r = f.i64_or(fp, ok);
    f.ret(&[r]);
    m.add_function(f);
    let jit = load(&m, &[]);
    let calls_back: extern "C" fn(extern "C" fn() -> usize, i64) -> usize = unsafe { jit.get_fn("calls_back") }.unwrap();
    let here = frame_pointer_chain as fn() as usize;
    let r = calls_back(caller_frame_pointer, 1234);
    assert_eq!(r & 1, 1, "the value stored below the dynamic allocation survived the call");
    let fp = r & !1;
    let stack_mark = &r as *const usize as usize;
    assert!(fp < stack_mark && stack_mark - fp < 1 << 20, "the frame pointer {fp:#x} isn't in this thread's stack");
    let return_address = unsafe { *((fp + 8) as *const usize) };
    assert!(
        return_address.abs_diff(here) < 1 << 16,
        "the frame record's return address {return_address:#x} isn't in the calling test ({here:#x})"
    );
}

// ---------------------------------------------------------------------------
// Emulated TLS
// ---------------------------------------------------------------------------

#[repr(C)]
struct EmutlsControl {
    size: usize,
    align: usize,
    offset: usize,
    templ: *const u8,
}

static EMUTLS_STORAGE: std::sync::Mutex<([u8; 64], usize)> = std::sync::Mutex::new(([0; 64], 0));

/// A minimal single-thread `__emutls_get_address`: hands out slots from one
/// buffer, initialized from the variable's template.
unsafe extern "C" fn host_emutls_get_address(ctrl: *mut EmutlsControl) -> *mut u8 {
    let mut storage = EMUTLS_STORAGE.lock().unwrap();
    let (buf, next) = &mut *storage;
    let c = unsafe { &mut *ctrl };
    if c.offset == 0 {
        let off = *next;
        *next += c.size.max(8);
        c.offset = off + 1;
        let dst = &mut buf[off..off + c.size];
        if c.templ.is_null() {
            dst.fill(0);
        } else {
            dst.copy_from_slice(unsafe { std::slice::from_raw_parts(c.templ, c.size) });
        }
    }
    unsafe { buf.as_mut_ptr().add(c.offset - 1) }
}

/// Thread-locals in the emulated model go through `__emutls_get_address`,
/// which the host provides; initial values come from the templates.
#[test]
fn emulated_tls() {
    let Some(target) = host() else { return };
    let mut m = Module::new("emutls", target.with_tls_model(ir::TlsModel::Emulated));
    let init = m.add_tls_bytes_with_linkage("EMU_COUNTER", &1000i64.to_le_bytes(), 8, &[], Linkage::Export);
    let zero = m.add_tls_bytes_with_linkage("EMU_ZERO", &0i64.to_le_bytes(), 8, &[], Linkage::Local);
    let mut f = Function::export("bump", &[Type::I64], &[Type::I64]);
    let [delta] = f.params();
    let pi = f.ptr_sym(init, 0);
    let pz = f.ptr_sym(zero, 0);
    let c = f.i64_load(pi, 0);
    let c = f.i64_add(c, delta);
    f.i64_store(pi, c, 0);
    let z = f.i64_load(pz, 0);
    let z = f.i64_add_imm(z, 1);
    f.i64_store(pz, z, 0);
    let r = f.i64_add(c, z);
    f.ret(&[r]);
    m.add_function(f);
    let jit = load(&m, &[("__emutls_get_address", host_emutls_get_address as *const u8)]);
    let bump: extern "C" fn(i64) -> i64 = unsafe { jit.get_fn("bump") }.unwrap();
    assert_eq!(bump(5), 1006, "1000 from the template + 5, plus 1");
    assert_eq!(bump(10), 1017, "1005 + 10, plus 2");
}

/// The module [`emulated_tls`] loads, with the target's default (native) TLS model.
fn tls_counter_module(target: ir::Target) -> Module {
    let mut m = Module::new("tls_counter", target);
    let counter = m.add_tls_bytes_with_linkage("TL_COUNT", &1000i64.to_le_bytes(), 8, &[], Linkage::Export);
    let mut f = Function::export("bump", &[Type::I64], &[Type::I64]);
    let [delta] = f.params();
    let p = f.ptr_sym(counter, 0);
    let c = f.i64_load(p, 0);
    let c = f.i64_add(c, delta);
    f.i64_store(p, c, 0);
    f.ret(&[c]);
    m.add_function(f);
    m
}

/// With no host `__emutls_get_address`, the JIT's own keeps one copy of each
/// thread-local per thread, starting from the template.
#[test]
fn builtin_emulated_tls_is_per_thread() {
    let Some(target) = host() else { return };
    let jit = load(&tls_counter_module(target), &[]);
    let bump: extern "C" fn(i64) -> i64 = unsafe { jit.get_fn("bump") }.unwrap();
    assert_eq!(bump(5), 1005);
    assert_eq!(bump(5), 1010);
    let other = std::thread::spawn(move || (bump(1), bump(1))).join().unwrap();
    assert_eq!(other, (1001, 1002), "a new thread starts from the template");
    assert_eq!(bump(0), 1010, "this thread's copy is untouched");
}

/// Native thread-locals need a loader's TLS block: the JIT refuses them with an error.
#[test]
fn native_tls_is_refused() {
    let Some(target) = host() else { return };
    let m = tls_counter_module(target.with_tls_model(ir::TlsModel::Native));
    let art = common::compile(&m).expect("compiles");
    match common::jit_load(&art, &[]) {
        Err(e) => assert!(e.contains("native TLS"), "{e}"),
        Ok(_) => panic!("native TLS loaded into the JIT"),
    }
}

// ---------------------------------------------------------------------------
// Half floats in software
// ---------------------------------------------------------------------------

/// The CPU backends have no `f16`/`bf16`: `opt::soft_half` does them as
/// integer code. Every bit pattern widens exactly; narrowing rounds to
/// nearest even; arithmetic is correctly rounded. Half floats cross the C
/// ABI as their bits (`u16`).
#[test]
fn half_floats_in_software() {
    use ir::{FloatCC, bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits};
    let Some(target) = host() else { return };
    let mut m = Module::new("soft_half", target);
    for (h, name) in [(Type::F16, "f16"), (Type::Bf16, "bf16")] {
        let mut f = Function::export(&format!("{name}_widen"), &[h], &[Type::F32]);
        let [x] = f.params();
        let r = f.float_promote_to(Type::F32, x);
        f.ret(&[r]);
        m.add_function(f);
        let mut f = Function::export(&format!("{name}_narrow"), &[Type::F32], &[h]);
        let [x] = f.params();
        let r = f.float_demote_to(h, x);
        f.ret(&[r]);
        m.add_function(f);
        // (a + b) * a / b + 0.5, sqrt(a) and a < b, stored to `out`.
        let mut f = Function::export(&format!("{name}_math"), &[h, h, Type::Ptr], &[]);
        let [a, b, out] = f.params();
        let s = f.fadd(h, a, b);
        let p = f.fmul(h, s, a);
        let q = f.fdiv(h, p, b);
        let half = if h == Type::F16 { f.f16_const(0.5) } else { f.bf16_const(0.5) };
        let q = f.fadd(h, q, half);
        let r = f.fsqrt(h, a);
        let lt = f.fcmp(FloatCC::Lt, a, b);
        let lt = f.ext_u(Type::I16, lt);
        f.store(h, out, q, 0);
        f.store(h, out, r, 2);
        f.store(Type::I16, out, lt, 4);
        f.ret(&[]);
        m.add_function(f);
    }
    // Every CPU backend takes the softened code.
    for t in common::cpu_targets() {
        let art = common::compile(&common::retarget(&m, t.target)).unwrap_or_else(|e| panic!("{}: {e}", t.name));
        common::emit(&art).unwrap_or_else(|e| panic!("{}: {e}", t.name));
    }
    // The optimizer runs on half-float IR first, as in a real build.
    obsidian::opt::optimize_module(&mut m, obsidian::opt::OptLevel::Default);
    let jit = load(&m, &[]);

    let same = |a: f32, b: f32| (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits();
    let samples: Vec<f32> = {
        let mut v = vec![0.0, -0.0, 1.0, -1.0, 65504.0, 65519.99, 65520.0, 1e-8, 5.96e-8, 6.1e-5, 3.0e38, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
        let mut s = 0x1234_5678u32;
        for _ in 0..200_000 {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            v.push(f32::from_bits(s));
        }
        v
    };
    type Ref = (fn(u16) -> f32, fn(f32) -> u16);
    let refs: [(&str, Ref); 2] = [("f16", (f16_bits_to_f32, f32_to_f16_bits)), ("bf16", (bf16_bits_to_f32, f32_to_bf16_bits))];
    unsafe {
        for (name, (to_f32, from_f32)) in refs {
            let widen: extern "C" fn(u16) -> f32 = jit.get_fn(&format!("{name}_widen")).unwrap();
            let narrow: extern "C" fn(f32) -> u16 = jit.get_fn(&format!("{name}_narrow")).unwrap();
            for h in 0..=u16::MAX {
                assert!(same(widen(h), to_f32(h)), "{name} widen {h:#06x}: {} vs {}", widen(h), to_f32(h));
            }
            for &x in &samples {
                let (got, want) = (narrow(x), from_f32(x));
                assert!(got == want || (x.is_nan() && to_f32(got).is_nan()), "{name} narrow {x:e} ({:#x}): {got:#06x} vs {want:#06x}", x.to_bits());
            }
            let math: extern "C" fn(u16, u16, *mut [u16; 3]) = jit.get_fn(&format!("{name}_math")).unwrap();
            for (a, b) in [(1.5f32, 2.25f32), (3.0, -0.1), (100.0, 7.0), (0.001, 0.003), (2.0, 2.0)] {
                let (ha, hb) = (from_f32(a), from_f32(b));
                let (fa, fb) = (to_f32(ha), to_f32(hb));
                let r = |x: f32| to_f32(from_f32(x));
                let q = r(r(r(r(fa + fb) * fa) / fb) + 0.5);
                let mut got = [0u16; 3];
                math(ha, hb, &mut got);
                assert!(same(to_f32(got[0]), q), "{name} ({a} + {b}) * a / b + 0.5: {} vs {q}", to_f32(got[0]));
                assert!(same(to_f32(got[1]), r(fa.sqrt())), "{name} sqrt {a}: {}", to_f32(got[1]));
                assert_eq!(got[2] == 1, fa < fb, "{name} {a} < {b}");
            }
        }
    }
}
