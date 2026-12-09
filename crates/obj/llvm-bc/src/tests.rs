//! The writers against the Go `air` package's golden text, and LLVM's own tools on the bitcode.

extern crate std;

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::*;

const AIR_DATALAYOUT: &str = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32";

fn md_int(m: &mut Module, v: i64) -> Md {
    Md::Val(m.const_i32(v))
}

fn s(v: &str) -> Md {
    Md::Str(String::from(v))
}

fn node(ops: Vec<Md>) -> Md {
    Md::Node(MdNode { ops })
}

/// The `air` package's `VectorAdd` kernel, built through this crate's model.
fn vector_add() -> Module {
    let mut m = Module::new("air64_v25-apple-macosx13.0.0", AIR_DATALAYOUT);
    let (void, f32t, i32t, i64t) = (m.void(), m.float(), m.int(32), m.int(64));
    let pf = m.ptr(f32t, 1);
    let pn = m.ptr(i32t, 2);
    let i1t = m.int(1);
    let params = vec![
        Param { ty: pf, name: Some("a".into()) },
        Param { ty: pf, name: Some("b".into()) },
        Param { ty: pf, name: Some("c".into()) },
        Param { ty: pn, name: Some("n".into()) },
        Param { ty: i32t, name: Some("gid".into()) },
    ];
    let mut f = Function { name: "vector_add".into(), ret: void, params, blocks: vec![], insts: vec![], attrs: vec![] };
    let (entry, body, done) = (f.add_block("entry"), f.add_block("body"), f.add_block("done"));

    let load = |f: &mut Function, b: BlockId, ty: TypeId, p: Value| {
        let mut i = Inst::new(Op::Load, ty, vec![p]);
        i.align = 4;
        f.push(b, i)
    };
    let count = load(&mut f, entry, i32t, Value::Param(3));
    let mut cmp = Inst::new(Op::ICmp, i1t, vec![Value::Param(4), count]);
    cmp.pred = Some(Pred::Uge);
    let c = f.push(entry, cmp);
    let mut br = Inst::new(Op::CondBr, void, vec![c]);
    br.blocks = vec![done, body];
    f.push(entry, br);

    let i = f.push(body, Inst::new(Op::ZExt, i64t, vec![Value::Param(4)]));
    let gep = |f: &mut Function, p: Value| {
        let mut g = Inst::new(Op::Gep, pf, vec![p, i]);
        g.inbounds = true;
        g.elem = Some(f32t);
        f.push(body, g)
    };
    let pa = gep(&mut f, Value::Param(0));
    let x = load(&mut f, body, f32t, pa);
    let pb = gep(&mut f, Value::Param(1));
    let y = load(&mut f, body, f32t, pb);
    let sum = f.push(body, Inst::new(Op::FAdd, f32t, vec![x, y]));
    let pc = gep(&mut f, Value::Param(2));
    let mut st = Inst::new(Op::Store, void, vec![sum, pc]);
    st.align = 4;
    f.push(body, st);
    let mut b = Inst::new(Op::Br, void, vec![]);
    b.blocks = vec![done];
    f.push(body, b);
    f.push(done, Inst::new(Op::Ret, void, vec![]));
    let k = m.add_function(f);

    let mut flags = Vec::new();
    for (name, v) in [
        ("air.max_device_buffers", 31),
        ("air.max_constant_buffers", 31),
        ("air.max_threadgroup_buffers", 31),
        ("air.max_textures", 128),
        ("air.max_read_write_textures", 8),
        ("air.max_samplers", 16),
    ] {
        let seven = md_int(&mut m, 7);
        let v = md_int(&mut m, v);
        flags.push(MdNode { ops: vec![seven, s(name), v] });
    }
    let buf = |m: &mut Module, idx: i64, access: &str, space: i64, ty: &str, name: &str, size: Option<i64>| {
        let mut ops = vec![md_int(m, idx), s("air.buffer")];
        if let Some(sz) = size {
            ops.push(s("air.buffer_size"));
            ops.push(md_int(m, sz));
        }
        ops.extend([s("air.location_index"), md_int(m, idx), md_int(m, 1), s(access), s("air.address_space"), md_int(m, space)]);
        ops.extend([s("air.arg_type_size"), md_int(m, 4), s("air.arg_type_align_size"), md_int(m, 4)]);
        ops.extend([s("air.arg_type_name"), s(ty), s("air.arg_name"), s(name)]);
        node(ops)
    };
    let args = vec![
        buf(&mut m, 0, "air.read", 1, "float", "a", None),
        buf(&mut m, 1, "air.read", 1, "float", "b", None),
        buf(&mut m, 2, "air.read_write", 1, "float", "c", None),
        buf(&mut m, 3, "air.read", 2, "uint", "n", Some(4)),
        {
            let i4 = md_int(&mut m, 4);
            node(vec![i4, s("air.thread_position_in_grid"), s("air.arg_type_name"), s("uint"), s("air.arg_name"), s("gid")])
        },
    ];
    let kernel = MdNode { ops: vec![Md::Val(Value::Func(k)), node(vec![]), node(args)] };
    let (i2, i5, i0, i3) = (md_int(&mut m, 2), md_int(&mut m, 5), md_int(&mut m, 0), md_int(&mut m, 3));
    m.named_md = vec![
        NamedMd { name: "llvm.module.flags".into(), nodes: flags },
        NamedMd { name: "air.kernel".into(), nodes: vec![kernel] },
        NamedMd {
            name: "air.compile_options".into(),
            nodes: vec![
                MdNode { ops: vec![s("air.compile.denorms_disable")] },
                MdNode { ops: vec![s("air.compile.fast_math_disable")] },
                MdNode { ops: vec![s("air.compile.framebuffer_fetch_enable")] },
            ],
        },
        NamedMd { name: "air.version".into(), nodes: vec![MdNode { ops: vec![i2, i5, i0.clone()] }] },
        NamedMd { name: "air.language_version".into(), nodes: vec![MdNode { ops: vec![s("Metal"), i3, i0.clone(), i0] }] },
    ];
    m
}

#[test]
fn text_matches_the_air_golden() {
    let golden = include_str!("../tests_data/vector_add.ll");
    let text = write_text(&vector_add(), "; Generated by vertex: AIR 2.5, MSL 3.0, macOS 13.0");
    assert_eq!(text, golden);
}

#[test]
fn floats_print_as_llvm_does() {
    assert_eq!(format_float(1.0), "1.000000e+00");
    assert_eq!(format_float(-0.5), "-5.000000e-01");
    assert_eq!(format_float(1e-10), "1.000000e-10");
    assert_eq!(format_float(f64::from(0.1f32)), "0x3FB99999A0000000");
}

#[test]
fn bitcode_is_wrapped_and_deterministic() {
    let m = vector_add();
    let a = wrap_darwin(&write_bitcode(&m));
    let b = wrap_darwin(&write_bitcode(&m));
    assert_eq!(a, b);
    assert_eq!(&a[0..4], &0x0B17_C0DEu32.to_le_bytes());
    assert_eq!(a.len() % 16, 0);
    assert_eq!(&a[20..24], b"BC\xC0\xDE");
}

/// `llvm-bcanalyzer` and `llvm-dis` read the bitcode, when LLVM is installed.
#[test]
fn llvm_reads_the_bitcode() {
    let Some(bin) = llvm_bin() else {
        std::eprintln!("skipping: no LLVM tools (set LLVM_BIN or install llvm)");
        return;
    };
    let bc = write_bitcode(&vector_add());
    let dir = std::env::temp_dir().join(std::format!("obsidian-llvm-bc-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("vector_add.bc");
    std::fs::write(&path, &bc).unwrap();

    let out = std::process::Command::new(bin.join("llvm-bcanalyzer")).arg(&path).output().unwrap();
    assert!(out.status.success(), "llvm-bcanalyzer: {}", String::from_utf8_lossy(&out.stderr));

    let out = std::process::Command::new(bin.join("llvm-dis")).arg(&path).arg("-o").arg("-").output().unwrap();
    assert!(out.status.success(), "llvm-dis: {}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8_lossy(&out.stdout);
    for needle in [
        "target triple = \"air64_v25-apple-macosx13.0.0\"",
        "define void @vector_add(",
        "fadd float",
        "icmp uge i32 %gid",
        "!air.kernel = !{",
        "!\"air.thread_position_in_grid\"",
        "!{i32 2, i32 5, i32 0}",
    ] {
        assert!(text.contains(needle), "missing `{needle}` in llvm-dis output:\n{text}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

pub(crate) fn llvm_bin() -> Option<std::path::PathBuf> {
    let candidates = [
        std::env::var("LLVM_BIN").ok(),
        Some(String::from("/opt/homebrew/opt/llvm/bin")),
        Some(String::from("/usr/local/opt/llvm/bin")),
    ];
    candidates.into_iter().flatten().map(std::path::PathBuf::from).find(|p| p.join("llvm-dis").exists())
}
