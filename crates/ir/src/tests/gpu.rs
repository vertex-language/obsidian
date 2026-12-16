//! GPU IR: kernels, memory spaces, `gpu.*` operations and math, in text and `.obsbc`.

use alloc::format;
use alloc::string::ToString;

use crate::*;

const KERNEL: &str = r#"module @k
target arch=air64, os=macos, abi=none, os_version=13.0

global @tile: [1024 x i8], align=4, space(group)

export kernel max_threads(256) fn @reduce(%a: ptr(device, f32, read), %out: ptr(device, f32), %n: i32) {
entry:
    %tid = gpu.thread_id.x
    %lid = gpu.local_id.x
    %ok = i32.cmp.ult %tid, %n
    br_if %ok, body, done
body:
    %four = i32.const 4
    %off = i32.mul %tid, %four
    %off64 = i64.ext.u %off
    %p = ptr.add %a, %off64
    %x = f32.load %p
    %e = f32.exp.fast %x
    %s = f32.gpu.reduce.add %e
    %lane = i32.const 1
    %y = f32.gpu.shuffle.xor %s, %lane
    %w = f32.pow %y, %x
    %first = gpu.is_first
    gpu.barrier group
    f32.store %out, %w
    br done
done:
    ret
}
"#;

#[test]
fn air_target_parses_and_round_trips() {
    let m = parse_module(KERNEL).unwrap();
    assert_eq!(m.target.arch, Arch::Air64);
    assert_eq!(m.target.obj_format, ObjFormat::MetalLib);
    assert_eq!(m.target.os_version, (13, 0));
    verify_module(&m).unwrap();

    let f = &m.functions[0];
    let k = f.attrs.kernel.as_ref().unwrap();
    assert_eq!(k.max_threads, 256);
    assert_eq!(k.params[0], KernelParam::buffer(MemSpace::Device, Type::F32, Access::Read));
    assert_eq!(k.params[1], KernelParam::buffer(MemSpace::Device, Type::F32, Access::ReadWrite));
    assert_eq!(k.params[2], KernelParam::scalar(Type::I32));
    assert_eq!(m.globals[0].attrs.space, MemSpace::Group);
    assert_eq!(m.globals[0].bytes.len(), 1024);

    let text = m.to_string();
    for needle in [
        "os_version=13.0",
        "space(group)",
        "export kernel max_threads(256) fn @reduce(",
        "ptr(device, f32, read)",
        "gpu.thread_id.x",
        "f32.exp.fast",
        "f32.gpu.reduce.add",
        "f32.gpu.shuffle.xor",
        "f32.pow",
        "gpu.is_first",
        "gpu.barrier group",
    ] {
        assert!(text.contains(needle), "missing `{needle}` in:\n{text}");
    }
    let again = parse_module(&text).unwrap();
    assert_eq!(again.to_string(), text);

    let bc = encode_bitcode(&m);
    let back = decode_bitcode(&bc).unwrap();
    assert_eq!(back.to_string(), text);
    assert_eq!(back.target.os_version, (13, 0));
}

#[test]
fn air_triple_shorthands() {
    for t in ["air64-macos13", "air64-apple-macosx13.0.0", "air64_v25-apple-macosx13.0.0"] {
        let m = parse_module(&format!("target {t}\n")).unwrap();
        assert_eq!(m.target.arch, Arch::Air64, "{t}");
        assert_eq!(m.target.os_version, (13, 0), "{t}");
    }
    let m = parse_module("target air64-macos14.2\n").unwrap();
    assert_eq!(m.target.os_version, (14, 2));
}

#[test]
fn verifier_rejects_gpu_ops_on_cpu_targets() {
    let src = KERNEL.replace("target arch=air64, os=macos, abi=none, os_version=13.0", "target arch=aarch64, os=macos, abi=darwin");
    let m = parse_module(&src).unwrap();
    let errs = verify_module(&m).unwrap_err();
    let all: alloc::vec::Vec<_> = errs.iter().map(|e| format!("{e:?}")).collect();
    let joined = all.join("\n");
    assert!(joined.contains("needs a GPU target"), "{joined}");
    assert!(joined.contains("space(group) on a CPU target"), "{joined}");
}

#[test]
fn verifier_checks_kernel_bindings_and_gpu_types() {
    let mut m = Module::new("k", Target::air64_macos(13, 0));
    let mut f = Function::new("k", Linkage::Export, &[Type::Ptr, Type::I32], &[]);
    f.set_kernel(KernelAttrs {
        params: alloc::vec![KernelParam::scalar(Type::I32), KernelParam::scalar(Type::I32)],
        ..Default::default()
    });
    let c = f.i32_const(1);
    f.gpu_lane(GpuOp::Shuffle, Type::I64, c, c);
    f.gpu_unary(GpuOp::ReduceMin, Type::I32, c);
    let x = f.f32_const(1.0);
    f.gpu_unary(GpuOp::ReduceMaxU, Type::F32, x);
    f.ret(&[]);
    m.add_function(f);
    let errs = verify_module(&m).unwrap_err();
    let joined: alloc::vec::Vec<_> = errs.iter().map(|e| format!("{e:?}")).collect();
    let joined = joined.join("\n");
    assert!(joined.contains("param 0"), "{joined}");
    assert!(joined.contains("works on i32, f32, f16 or bf16"), "{joined}");
    assert!(joined.contains("needs a sign"), "{joined}");
    assert!(joined.contains("floats use reduce.min"), "{joined}");
}

#[test]
fn nvptx_target_parses_and_round_trips() {
    let src = r#"module @k
target arch=nvptx64, os=cuda, abi=none, gpu=sm_80, ptx=7.8

export kernel fn @k(%out: ptr(device, f32), %n: i32) {
entry:
    %tid = gpu.thread_id.x
    %x = f32.from_int.u %tid
    %e = f32.exp %x
    f32.store %out, %e
    ret
}
"#;
    let m = parse_module(src).unwrap();
    assert_eq!(m.target.arch, Arch::NvPtx64);
    assert_eq!(m.target.os, Os::Cuda);
    assert_eq!(m.target.obj_format, ObjFormat::Ptx);
    assert_eq!(m.target.gpu, 80);
    assert_eq!(m.target.os_version, (7, 8));
    verify_module(&m).unwrap();

    let text = m.to_string();
    assert!(text.contains("target arch=nvptx64, os=cuda, abi=none, gpu=sm_80, ptx=7.8"), "{text}");
    assert_eq!(parse_module(&text).unwrap().to_string(), text);
    let back = decode_bitcode(&encode_bitcode(&m)).unwrap();
    assert_eq!(back.target, m.target);

    for (triple, sm, ptx) in [
        ("nvptx64", 75, (0, 0)),
        ("nvptx64-nvidia-cuda", 75, (0, 0)),
        ("nvptx64-sm80", 80, (0, 0)),
        ("nvptx64-sm_90a", 90, (0, 0)),
        ("nvptx64-sm86-ptx7.1", 86, (7, 1)),
    ] {
        let t = parse_nvptx_triple(triple).unwrap_or_else(|| panic!("{triple}"));
        assert_eq!((t.gpu, t.os_version), (sm, ptx), "{triple}");
        assert_eq!(t.obj_format, ObjFormat::Ptx);
    }
    assert!(parse_nvptx_triple("nvptx64-banana").is_none());
    let m = parse_module("module @k\ntarget nvptx64-sm86\n").unwrap();
    assert_eq!(m.target.gpu, 86);
    let m = parse_module("module @k\ntarget arch=nvptx64, os=cuda, abi=none\n").unwrap();
    assert_eq!(m.target.gpu, 75);
}

#[test]
fn amdgpu_target_parses_and_round_trips() {
    let src = r#"module @k
target arch=amdgpu, os=amdhsa, abi=none, gpu=gfx1100, co=5

export kernel fn @k(%out: ptr(device, f32), %n: i32) {
entry:
    %tid = gpu.thread_id.x
    %x = f32.from_int.u %tid
    f32.store %out, %x
    ret
}
"#;
    let m = parse_module(src).unwrap();
    assert_eq!((m.target.arch, m.target.os, m.target.obj_format), (Arch::AmdGpu, Os::AmdHsa, ObjFormat::Hsaco));
    assert_eq!(m.target.gpu, 0x41);
    assert_eq!(m.target.os_version, (5, 0));
    assert_eq!(m.target.wave_size(), 32);
    let proc = m.target.amdgpu_proc().unwrap();
    assert_eq!((proc.name, proc.family), ("gfx1100", AmdGpuFamily::Gfx11));
    assert!(proc.has(AmdGpuProc::INIT16_BUG | AmdGpuProc::PACKED_TID));
    verify_module(&m).unwrap();

    let text = m.to_string();
    assert!(text.contains("target arch=amdgpu, os=amdhsa, abi=none, gpu=gfx1100, co=5\n"), "{text}");
    assert_eq!(parse_module(&text).unwrap().to_string(), text);
    assert_eq!(decode_bitcode(&encode_bitcode(&m)).unwrap().target, m.target);

    // Non-default wave size and features print, and survive text and bitcode.
    let m = parse_module(
        "module @k\ntarget arch=amdgpu, os=amdhsa, abi=none, gpu=gfx1101, co=6, wave=64, features=\"+cumode\"\n",
    )
    .unwrap();
    assert_eq!(m.target.wave_size(), 64);
    let text = m.to_string();
    assert!(text.contains("gpu=gfx1101, co=6, wave=64, features=\"+cumode\""), "{text}");
    assert_eq!(parse_module(&text).unwrap().target, m.target);
    assert_eq!(decode_bitcode(&encode_bitcode(&m)).unwrap().target, m.target);

    // CDNA is wave64 without saying so, and never prints `wave=`.
    let m = parse_module("module @k\ntarget arch=amdgpu, os=amdhsa, abi=none, gpu=gfx942, features=\"-xnack,+sramecc\"\n").unwrap();
    assert_eq!((m.target.wave_size(), m.target.os_version.0), (64, 5));
    let text = m.to_string();
    assert!(text.contains("gpu=gfx942, co=5, features=\"-xnack,+sramecc\"\n"), "{text}");
    assert_eq!(parse_module(&text).unwrap().target, m.target);

    // Generic targets default to, and need, code object v6.
    let m = parse_module("module @k\ntarget arch=amdgpu, os=amdhsa, abi=none, gpu=gfx11-generic\n").unwrap();
    assert_eq!((m.target.gpu, m.target.os_version.0), (0x54, 6));

    for bad in [
        "target arch=amdgpu, os=amdhsa, abi=none",
        "target arch=amdgpu, os=amdhsa, abi=none, gpu=gfx9999",
        "target arch=amdgpu, os=amdhsa, abi=none, gpu=gfx11-generic, co=5",
        "target arch=amdgpu, os=amdhsa, abi=none, gpu=gfx942, wave=32",
        "target arch=amdgpu, os=amdhsa, abi=none, gpu=gfx1100, co=4",
        "target arch=amdgpu, os=linux, abi=none, gpu=gfx1100",
        "target arch=amdgpu, os=amdhsa, abi=none, gpu=gfx1100, features=\"+avx2\"",
    ] {
        assert!(parse_module(&format!("module @k\n{bad}\n")).is_err(), "{bad}");
    }

    let feat = |t: &Target| t.features;
    for (triple, mach, co, wave, features) in [
        ("amdgpu-gfx1100", 0x41, 5, 32, 0),
        ("amdgpu-gfx1100-wave64", 0x41, 5, 64, AmdGpuFeatures::WAVE64),
        ("amdgpu-gfx1100-co6", 0x41, 6, 32, 0),
        ("amdgpu-gfx11-generic", 0x54, 6, 32, 0),
        ("amdgpu-gfx1200", 0x48, 5, 32, 0),
        ("amdgcn-amd-amdhsa--gfx1100", 0x41, 5, 32, 0),
        ("amdgcn-amd-amdhsa-unknown-gfx942", 0x4c, 5, 64, AmdGpuFeatures::WAVE64),
        (
            "amdgcn-amd-amdhsa--gfx90a:sramecc+:xnack-",
            0x3f,
            5,
            64,
            AmdGpuFeatures::WAVE64 | AmdGpuFeatures::SRAMECC_ON | AmdGpuFeatures::XNACK_OFF,
        ),
        ("amdgpu-gfx942:xnack+-co6", 0x4c, 6, 64, AmdGpuFeatures::WAVE64 | AmdGpuFeatures::XNACK_ON),
    ] {
        let t = parse_amdgpu_triple(triple).unwrap_or_else(|| panic!("{triple}"));
        assert_eq!((t.gpu, t.os_version.0, t.wave_size(), feat(&t)), (mach, co, wave, features), "{triple}");
        assert_eq!(t.obj_format, ObjFormat::Hsaco);
    }
    for bad in ["amdgpu", "amdgpu-gfx9999", "amdgpu-gfx11-generic-co5", "amdgpu-gfx942-wave32", "amdgpu-gfx1100:xnack", "amdgpu-gfx1100-banana"] {
        assert!(parse_amdgpu_triple(bad).is_none(), "{bad}");
    }
    let m = parse_module("module @k\ntarget amdgpu-gfx1100\n").unwrap();
    assert_eq!(m.target, Target::amdgpu(AmdGpuProc::from_name("gfx1100").unwrap(), 0, 5));
}

#[test]
fn amdgpu_processor_table_is_consistent() {
    for (i, p) in AMDGPU_PROCS.iter().enumerate() {
        for q in &AMDGPU_PROCS[i + 1..] {
            assert!(p.name != q.name && p.mach != q.mach, "{} / {}", p.name, q.name);
        }
        assert_eq!(AmdGpuProc::from_mach(u16::from(p.mach)), Some(*p));
        assert_eq!(p.is_generic(), p.name.ends_with("-generic"), "{}", p.name);
        if p.family.wave64_only() {
            assert!(!p.has(AmdGpuProc::INIT16_BUG), "{}", p.name);
        }
    }
}
