use crate::{lower_module, PtxOptions};
use super::*;

#[test]
fn vector_add_lowers_to_ptx() {
    let p = lower(VECTOR_ADD);
    assert_eq!((p.sm, p.ptx), (75, (6, 3)));
    assert_has(
        &p.text,
        &[
            ".version 6.3\n.target sm_75\n.address_size 64\n",
            ".visible .entry vector_add(\n\t.param .u64 .ptr .global .align 4 vector_add_param_0,",
            "\t.param .u32 vector_add_param_3\n)",
            "ld.param.u64 %rd",
            "%tid.x;",
            "mad.lo.s32 %r",
            "setp.lt.u32 %p",
            "ld.global.b32 %r",
            "add.rn.f32 %r",
            "st.global.b32 [%rd",
            "ret;",
        ],
    );
    assert_eq!(p.kernels.len(), 1);
    assert_eq!(p.kernels[0].params.len(), 4);
    assert_eq!(p.c_string().last(), Some(&0));
}

#[test]
fn device_calls_loops_and_stack_slots() {
    let p = lower(include_str!("../../tests_data/sum.obs"));
    assert_has(
        &p.text,
        &[
            ".func (.param .b32 func_retval0) index()",
            ".func scale(\n\t.param .b64 scale_param_0,\n\t.param .b32 scale_param_1\n);",
            ".local .align 4 .b8 __local_",
            "st.local.b32 [%rd",
            "ld.local.b32 %r",
            "call (retval0), index, ();",
            "call scale, (param0, param1);",
            "cvt.rn.f32.s32 %r",
            "bra $L__BB",
        ],
    );
}

#[test]
fn group_memory_barriers_warp_ops_and_math() {
    let p = lower(
        r#"
global @tile: [1024 x i8], align=4, space(group)

export kernel max_threads(256) fn @reduce(%a: ptr(device, f32, read), %out: ptr(device, f32), %n: i32) {
entry:
    %tid = gpu.thread_id.x
    %lid = gpu.local_id.x
    %four = i32.const 4
    %off = i32.mul %tid, %four
    %off64 = i64.ext.u %off
    %p = ptr.add %a, %off64
    %x = f32.load %p
    %e = f32.exp.fast %x
    %l = f32.log %e
    %loff = i32.mul %lid, %four
    %loff64 = i64.ext.u %loff
    %t = ptr.sym @tile
    %tp = ptr.add %t, %loff64
    f32.store %tp, %l
    gpu.barrier group
    %v = f32.load %tp
    %s = f32.gpu.reduce.add %v
    %lane = i32.const 1
    %y = f32.gpu.shuffle.xor %s, %lane
    %w = f32.pow %y, %x
    %sn = f32.sin %w
    %first = gpu.is_first
    br_if %first, write, done
write:
    f32.store %out, %sn
    br done
done:
    ret
}
"#,
    );
    assert_has(
        &p.text,
        &[
            ".shared .align 4 .b8 tile[1024];",
            ".maxntid 256, 1, 1",
            "ex2.approx.f32",
            "mov.u64 %rd",
            "st.shared.b32 [%rd",
            "bar.sync 0;",
            "ld.shared.b32 %r",
            "activemask.b32 %r",
            "shfl.sync.bfly.b32 %r",
            "shfl.sync.idx.b32 %r",
            "brev.b32",
            "setp.eq.u32 %p",
            // precise log / pow / sin run in f64
            "cvt.f64.f32 %rd",
            "div.rn.f64",
            "ld.global.nc.u32",
            ".global .align 4 .u32 __obs_two_over_pi[8] = {0xA2F9836E,",
        ],
    );
    assert_eq!(p.ptx, (6, 3));
}

#[test]
fn atomics_and_integer_ops() {
    let p = lower(
        r#"
global @counts: [64 x i8], align=4, space(group)

export kernel fn @hist(%data: ptr(device, i32, read), %bins: ptr(device, i32), %wide: ptr(device, i64)) {
entry:
    %i = gpu.thread_id.x
    %four = i32.const 4
    %off = i32.mul %i, %four
    %off64 = i64.ext.u %off
    %p = ptr.add %data, %off64
    %v = i32.load %p
    %sh = i32.const 28
    %b = i32.shr.u %v, %sh
    %m = i32.min.u %b, %sh
    %c = i32.popcnt %m
    %boff = i32.mul %c, %four
    %boff64 = i64.ext.u %boff
    %bp = ptr.add %bins, %boff64
    %one = i32.const 1
    %old = i32.atomic.rmw.add.relaxed %bp, %one
    %o2 = i32.atomic.rmw.max_s.seqcst %bp, %v
    %o3 = i32.atomic.rmw.nand.acqrel %bp, %v
    %got = i32.atomic.load.acquire %bp
    i32.atomic.store.release %bp, %got
    %zero = i32.const 0
    %prev, %ok = i32.atomic.cas.relaxed %bp, %zero, %one
    %w64 = i64.ext.u %v
    %o4 = i64.atomic.rmw.sub.relaxed %wide, %w64
    %g = ptr.sym @counts
    %o5 = i32.atomic.rmw.xchg.relaxed %g, %v
    mem.fence seqcst
    ret
}
"#,
    );
    assert_has(
        &p.text,
        &[
            "shr.u32 %r",
            "min.u32 %r",
            "popc.b32 %r",
            "atom.relaxed.gpu.global.add.u32 %r",
            "fence.sc.gpu;\n\tatom.acq_rel.gpu.global.max.s32 %r",
            "atom.acq_rel.gpu.global.cas.b32 %r",
            "ld.acquire.gpu.global.b32 %r",
            "st.release.gpu.global.b32 [%rd",
            "atom.relaxed.gpu.global.cas.b32 %r",
            "neg.s64 %rd",
            "atom.relaxed.gpu.global.add.u64 %rd",
            "atom.relaxed.cta.shared.exch.b32 %r",
        ],
    );
}

#[test]
fn spaces_meet_as_generic_pointers() {
    // @pick reads through a device pointer and a group pointer: on PTX that is a generic
    // pointer, converted where each is made.
    let p = lower(
        r#"
fn @pick(%p: ptr) -> f32 {
entry:
    %v = f32.load %p
    ret %v
}

global @tile: [64 x i8], align=4, space(group)
const @lut: [4 x i8] = "ABCD", align=4

export kernel fn @k(%out: ptr(device, f32), %src: ptr(const, i8)) {
entry:
    %a = call @pick(%out)
    %t = ptr.sym @tile
    %b = call @pick(%t)
    %s = f32.add %a, %b
    f32.store %out, %s
    %l = ptr.sym @lut
    %c = i32.load.ext_u8 %l, offset=2
    %d = i32.load.ext_u8 %src
    %e = i32.add %c, %d
    %f = f32.from_int.u %e
    f32.store %out, %f, offset=4
    ret
}
"#,
    );
    assert_has(
        &p.text,
        &[
            "cvta.shared.u64 %rd",
            "ld.b32 %r",
            "st.b32 [%rd",
            ".global .align 4 .b8 lut[4] = {65, 66, 67, 68};",
            "ld.global.nc.u8 %r",
        ],
    );
}

#[test]
fn versions_follow_the_sm_and_features() {
    let body = r#"
export kernel fn @r(%out: ptr(device, i32)) {
entry:
    %i = gpu.lane_id
    %s = i32.gpu.reduce.add %i
    i32.store %out, %s
    ret
}
"#;
    let p75 = lower_sm(body, 75);
    assert!(!p75.text.contains("redux.sync"), "{}", p75.text);
    assert_has(&p75.text, &["shfl.sync.bfly.b32", "add.s32"]);
    let p80 = lower_sm(body, 80);
    assert_eq!(p80.ptx, (7, 0));
    assert_has(&p80.text, &[".version 7.0\n.target sm_80", "redux.sync.add.s32 %r"]);
    let p70 = lower_sm(body, 70);
    // activemask raises sm_70's 6.0 to 6.2.
    assert_eq!(p70.ptx, (6, 2));
    assert_eq!(sm_min_ptx(90), (7, 8));
    assert_eq!(sm_min_ptx(120), (8, 7));

    // A ptx= ceiling below what the module needs is an error.
    let text = format!("module @k\ntarget arch=nvptx64, os=cuda, abi=none, gpu=sm_75, ptx=6.0\n{body}");
    let m = parse_module(&text).unwrap();
    let e = lower_module(&m, &PtxOptions::default()).err().expect("ceiling ignored");
    assert!(e.msg.contains("6.3") && e.msg.contains("6.0"), "{e}");

    let text = format!("module @k\ntarget arch=nvptx64, os=cuda, abi=none, gpu=sm_60\n{body}");
    let m = parse_module(&text).unwrap();
    assert!(lower_module(&m, &PtxOptions::default()).is_err());
}

#[test]
fn unsupported_programs_are_errors() {
    let m = module_sm(
        r#"
export kernel fn @k(%a: ptr(group, f32), %b: ptr(group, f32)) {
entry:
    ret
}
"#,
        75,
    );
    let e = lower_module(&m, &PtxOptions::default()).err().expect("two group params accepted");
    assert!(e.msg.contains("ptr(group)"), "{e}");

    let m = module_sm(
        r#"
export kernel fn @k(%a: ptr(device, f16)) {
entry:
    %one = f16.const 1.0
    %o = f16.atomic.rmw.add.relaxed %a, %one
    ret
}
"#,
        75,
    );
    let e = lower_module(&m, &PtxOptions::default()).err().expect("f16 atomic accepted");
    assert!(e.msg.contains("atomics"), "{e}");

    let mut m = module_sm(VECTOR_ADD, 75);
    m.target.arch = obsidian_ir::Arch::Air64;
    assert!(lower_module(&m, &PtxOptions::default()).is_err());
}

#[test]
fn fast_math_uses_approximate_instructions() {
    let body = r#"
export kernel fn @m(%out: ptr(device, f32), %x: f32) {
entry:
    %a = f32.sin %x
    %b = f32.div %a, %x
    %c = f32.rsqrt %b
    f32.store %out, %c
    ret
}
"#;
    let m = module_sm(body, 75);
    let fast = lower_module(&m, &PtxOptions { fast_math: true }).unwrap();
    ptxas_check(&fast);
    assert_has(&fast.text, &["sin.approx.f32", "div.full.f32", "rsqrt.approx.f32"]);
    let precise = lower_module(&m, &PtxOptions::default()).unwrap();
    assert_has(&precise.text, &["div.rn.f32", "sqrt.rn.f64", "rcp.rn.f64"]);
    assert!(!precise.text.contains(".approx"), "{}", precise.text);
}

// ---- on the GPU -------------------------------------------------------------------------


#[test]
fn quad_ops_and_subgroup_barrier_lower_to_ptx() {
    let body = r#"
export kernel fn @q(%a: ptr(device, i32, read), %out: ptr(device, i32)) {
entry:
    %i = gpu.thread_id.x
    %four = i32.const 4
    %off = i32.mul %i, %four
    %off64 = i64.ext.u %off
    %pa = ptr.add %a, %off64
    %x = i32.load %pa
    gpu.subgroup_barrier group
    %one = i32.const 1
    %s0 = i32.gpu.quad.shuffle %x, %one
    %s1 = i32.gpu.quad.shuffle.xor %s0, %one
    %s2 = i32.gpu.quad.shuffle.up %s1, %one
    %s3 = i32.gpu.quad.shuffle.down %s2, %one
    %s4 = i32.gpu.quad.broadcast %s3, %one
    %zero = i32.const 0
    %p = i32.cmp.sgt %s4, %zero
    %b = gpu.quad.ballot %p
    %b32 = i32.trunc %b
    %any = gpu.quad.any %p
    %all = gpu.quad.all %p
    %sum = i32.gpu.quad.reduce.add %b32
    %po = ptr.add %out, %off64
    i32.store %po, %sum
    ret
}
"#;
    let ptx = lower(body);
    assert_has(
        &ptx.text,
        &[
            "bar.warp.sync",
            "shfl.sync.idx.b32",
            "shfl.sync.bfly.b32",
            "shfl.sync.up.b32",
            "shfl.sync.down.b32",
            "7171",
            "7168",
            "vote.sync.ballot.b32",
        ],
    );
}

/// A device function with two results (a Rust `Option<i32>` or slice comes back as a pair)
/// returns them in one byte array, as LLVM returns a struct, each at its own alignment.
pub(super) const PAIRS_SRC: &str = r#"
module @pairs
target arch=nvptx64, os=cuda, abi=none

fn @split(%x: i32) -> (i8, i32) {
entry:
    %t = i8.trunc %x
    %one = i32.const 1
    %y = i32.add %x, %one
    ret %t, %y
}

fn @wide(%x: i32) -> (i32, i64) {
entry:
    %w = i64.ext.s %x
    %a, %b = call @split(%x) -> (i8, i32)
    ret %b, %w
}

export kernel fn @pairs(%out: ptr(device, i64)) {
entry:
    %tid = gpu.thread_id.x
    %a, %b = call @wide(%tid) -> (i32, i64)
    %c = i64.ext.s %a
    %s = i64.add %c, %b
    %eight = i64.const 8
    %t64 = i64.ext.u %tid
    %off = i64.mul %t64, %eight
    %p = ptr.add %out, %off
    i64.store %p, %s
    ret
}
"#;

#[test]
fn two_results_return_in_one_byte_array() {
    let p = lower(PAIRS_SRC);
    assert_has(
        &p.text,
        &[
            ".func (.param .align 4 .b8 func_retval0[8]) split(",
            "st.param.b32 [func_retval0+0], %r",
            "st.param.b32 [func_retval0+4], %r",
            ".func (.param .align 8 .b8 func_retval0[16]) wide(",
            ".param .align 4 .b8 retval0[8];",
            "ld.param.b32 %r",
            ", [retval0+4];",
            "st.param.b64 [func_retval0+8], %rd",
            ".param .align 8 .b8 retval0[16];",
            ", [retval0+8];",
        ],
    );
}

#[test]
fn nvptx_mma_ldmatrix_and_cp_async() {
    let sm75_body = r#"
global @smem: [512 x i8], align=16, space(group)

export kernel fn @mma_turing(%out: ptr(device, f32)) {
entry:
    %s = ptr.sym @smem
    %a = nvptx.ldmatrix.x2 %s
    %b = nvptx.ldmatrix.x1.trans %s
    %z = f32.const 0.0
    %c0 = v128.splat.f32x4 %z
    %d = nvptx.mma_m16n8k8.f32.f16 %a, %b, %c0
    v128.store %out, %d
    ret
}
"#;
    let p75 = lower_sm(sm75_body, 75);
    assert_eq!(p75.ptx, (6, 5));
    assert_has(
        &p75.text,
        &[
            ".version 6.5",
            ".target sm_75",
            "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {",
            "ldmatrix.sync.aligned.m8n8.x1.trans.shared.b16 {",
            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {",
        ],
    );

    let sm80_body = r#"
global @smem: [512 x i8], align=16, space(group)

export kernel fn @mma_ampere(%src: ptr(device, f16, read), %out: ptr(device, f32)) {
entry:
    %s = ptr.sym @smem
    nvptx.cp_async.ca.16 %s, %src
    nvptx.cp_async.commit
    nvptx.cp_async.wait_0
    %a = nvptx.ldmatrix.x4 %s
    %b = nvptx.ldmatrix.x2.trans %s
    %z = f32.const 0.0
    %c0 = v128.splat.f32x4 %z
    %d = nvptx.mma_m16n8k16.f32.f16 %a, %b, %c0
    v128.store %out, %d
    ret
}
"#;
    let p80 = lower_sm(sm80_body, 80);
    assert_eq!(p80.ptx, (7, 0));
    assert_has(
        &p80.text,
        &[
            ".version 7.0",
            ".target sm_80",
            "cp.async.ca.shared.global [",
            "cp.async.commit_group;",
            "cp.async.wait_group 0;",
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {",
            "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {",
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {",
        ],
    );

    // sm_75 rejects sm_80-only cp.async / m16n8k16 cleanly.
    let m_bad = module_sm(sm80_body, 75);
    assert!(lower_module(&m_bad, &PtxOptions::default()).is_err());
}
