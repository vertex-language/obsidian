use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::{lower_module, AirOptions};
use super::*;

#[test]
fn gpu_opaque_pointers() {
    // AIR 2.8 (macOS 26.0 / Metal 4) loads opaque-pointer bitcode natively on the GPU;
    // older AIR versions use typed pointers (which AIR's bitcode upgrader expects).
    let header = "target arch=air64, os=macos, abi=none, os_version=26.0\n";
    let m = module_for(header, VECTOR_ADD);
    let air = lower_module(&m, &AirOptions { fast_math: false, opaque_pointers: true })
        .unwrap_or_else(|e| panic!("opaque 26.0: {e}"));
    assert_has(&air.text(), &["ptr addrspace(1)", "ptr addrspace(2)"]);
    assert!(!air.text().contains("bitcast float addrspace(1)*"), "{}", air.text());
    llvm_check("opaque-26.0", &air);
    if let Some(out) = gpu_run(
        &air,
        "vector_add",
        4,
        4,
        &["buf:f32:1,2,3,4", "buf:f32:10,20,30,40", "zero:f32:4", "val:i32:4"],
    ) {
        assert_eq!(out[2], "arg2: 11.0,22.0,33.0,44.0", "opaque macOS 26.0");
    }
}

#[test]
fn gpu_pointers_in_memory_bitcasts_and_from_int() {
    let body = r#"
export kernel fn @ptr_mem(%src: ptr(device, f32, read), %dst: ptr(device, f32)) {
entry:
    %slot = stack.slot size=8, align=8
    ptr.store %slot, %src
    %loaded = ptr.load %slot
    %addr = i64.to_int %loaded
    %back = ptr.from_int %addr
    %bits = i64.bitcast %back
    %again = ptr.bitcast %bits
    %x = f32.load %again
    f32.store %dst, %x
    ret
}
"#;
    let air = lower(body);
    assert_has(&air.text(), &["ptrtoint", "inttoptr", "store i8 addrspace(1)*"]);
    llvm_check("ptr_mem", &air);
    if let Some(out) = gpu_run(&air, "ptr_mem", 1, 1, &["buf:f32:42.5", "zero:f32:1"]) {
        assert_eq!(values::<f32>(&out[1]), [42.5]);
    }
}

#[test]
fn function_constants_visible_extern_and_address_globals() {
    // 1. Function constants + mutable private global + visible function + indirect call.
    let body = r#"
const @SCALE: [4 x i8], align=4, fn_const(0, i32)
global @scratch: [4 x i8], align=4, space(private)

export visible fn @add_one(%x: i32) -> i32 {
entry:
    %one = i32.const 1
    %r = i32.add %x, %one
    ret %r
}

export kernel fn @fc_vis(%out: ptr(device, i32)) {
entry:
    %tid = gpu.thread_id.x
    %fcp = ptr.sym @SCALE
    %sc = i32.load %fcp
    %fp = ptr.sym @add_one
    %inc = call.indirect %fp(%tid) -> i32
    %p = i32.mul %inc, %sc
    %gp = ptr.sym @scratch
    i32.store %gp, %p
    %mv = i32.load %gp
    %four = i32.const 4
    %off = i32.mul %tid, %four
    %off64 = i64.ext.u %off
    %dst = ptr.add %out, %off64
    i32.store %dst, %mv
    ret
}
"#;
    let m = module_for("target arch=air64, os=macos, abi=none, os_version=14.0\n", body);
    let text = std::format!("{m}");
    assert!(text.contains("fn_const(0, i32)"), "{text}");
    assert!(text.contains("visible fn @add_one"), "{text}");
    assert_eq!(std::format!("{}", obsidian_ir::parse_module(&text).unwrap()), text);
    let bc = obsidian_ir::encode_bitcode(&m);
    assert_eq!(std::format!("{}", obsidian_ir::decode_bitcode(&bc).unwrap()), text);

    let air = lower_module(&m, &AirOptions::default()).unwrap();
    assert_has(
        &air.text(),
        &[
            "!air.function_constants",
            "!air.visible",
            "!\"air.visible_output\"",
            "!\"air.visible_input\"",
            "@scratch = internal global [4 x i8]",
        ],
    );
    llvm_check("fc_vis", &air);
    let lib = obsidian_metallib::read(&air.metallib()).unwrap();
    assert_eq!(lib.functions.len(), 2);
    assert_eq!(lib.functions[0].name, "add_one");
    assert_eq!(lib.functions[0].ty, obsidian_metallib::FunctionType::Visible as u8);
    assert_eq!(lib.functions[1].name, "fc_vis");
    assert_eq!(lib.functions[1].ty, obsidian_metallib::FunctionType::Kernel as u8);

    // 2. Constants holding addresses (DataReloc) and extern fn call.
    let mut rm = obsidian_ir::Module::new("reloc_mod", obsidian_ir::Target::air64_macos(14, 0));
    let data_sym = rm.add_const("data", &42i32.to_le_bytes(), 4);
    let tbl_sym = rm.add_const_with_relocs(
        "tbl",
        &[0u8; 8],
        8,
        &[obsidian_ir::DataReloc { offset: 0, sym: data_sym, addend: 0 }],
    );
    let ext_sym = rm.add_extern_fn("ext_helper", obsidian_ir::CallConv::Fast, &[obsidian_ir::Type::I32], &[obsidian_ir::Type::I32], false);
    let mut kf = obsidian_ir::Function::new("k_reloc", obsidian_ir::Linkage::Export, &[obsidian_ir::Type::Ptr], &[]);
    kf.set_kernel(obsidian_ir::KernelAttrs {
        params: vec![obsidian_ir::KernelParam::buffer(obsidian_ir::MemSpace::Device, obsidian_ir::Type::I32, obsidian_ir::Access::ReadWrite)],
        ..Default::default()
    });
    let out_p = kf.blocks[0].params[0];
    let tp = kf.ptr_sym(tbl_sym, 0);
    let dp = kf.load(obsidian_ir::Type::Ptr, tp, 0);
    // Load from the relocated constant (in constant address space via ptr.load)
    let _ = dp;
    let val = kf.iconst(obsidian_ir::Type::I32, 7);
    let res = kf.call(ext_sym, &[val], obsidian_ir::Type::I32);
    kf.store(obsidian_ir::Type::I32, out_p, res, 0);
    kf.ret(&[]);
    rm.add_function(kf);
    let r_air = lower_module(&rm, &AirOptions::default()).unwrap();
    assert_has(&r_air.text(), &["getelementptr inbounds ([4 x i8]", "declare i32 @ext_helper(i32)"]);
}

#[test]
fn opaque_pointers_require_air_2_8() {
    let m = module_for(
        "target arch=air64, os=macos, abi=none, os_version=14.0\n",
        "export kernel fn @k(%out: ptr(device, i32)) {\nentry:\n    %z = i32.const 0\n    i32.store %out, %z\n    ret\n}\n",
    );
    let err = lower_module(&m, &AirOptions { opaque_pointers: true, ..Default::default() })
        .err()
        .expect("opaque pointers must be gated at AIR 2.8+");
    assert!(err.msg.contains("AIR 2.8"), "unexpected error: {}", err.msg);
}

#[test]
fn gpu_textures_samplers_and_texture_atomics() {
    let body = r#"
export kernel fn @tex_ops(%t_in: texture2d(f32, read), %t_out: texture2d(f32, write), %t_samp: texture2d(f32, sample), %s: sampler, %t_atom: texture2d(i32, read_write)) {
entry:
    %tid = gpu.thread_id.x
    %c1 = i32.const 1
    %x = i32.and %tid, %c1
    %y_raw = i32.shr.u %tid, %c1
    %y = i32.and %y_raw, %c1
    %z0 = i32.const 0
    %c0 = v64.splat.i32x2 %z0
    %c1v = v64.replace_lane.i32x2 %c0, %x, 0
    %coord = v64.replace_lane.i32x2 %c1v, %y, 1

    ; Read from t_in at (x, y)
    %r = air.read_texture_2d.f32 %t_in, %coord

    ; Sample t_samp at (0.25, 0.25) with passed sampler AND with air.get_read_sampler
    %u = f32.const 0.25
    %uv = v64.splat.f32x2 %u
    %s1 = air.sample_texture_2d.f32 %t_samp, %s, %uv
    %rs = air.get_read_sampler
    %s2 = air.sample_texture_2d.f32 %t_samp, %rs, %uv

    ; Write r + s1 + s2 to t_out at (x, y) for first 4 threads
    %sum1 = v128.add.f32x4 %r, %s1
    %sum2 = v128.add.f32x4 %sum1, %s2
    %four = i32.const 4
    %in_img = i32.cmp.ult %tid, %four
    br_if %in_img, bb_write, bb_atom

bb_write:
    air.write_texture_2d.f32 %t_out, %coord, %sum2
    br bb_atom

bb_atom:
    ; All 8 threads atomically add 3 to pixel (x, 0) in t_atom (4 threads per pixel -> +12 each)
    %ac0 = v64.splat.i32x2 %z0
    %acoord = v64.replace_lane.i32x2 %ac0, %x, 0
    %three = i32.const 3
    %aval = v128.splat.i32x4 %three
    %old = air.atomic_fetch_add_texture_2d.u32 %t_atom, %acoord, %aval
    ret
}
"#;
    let m = module_for("target arch=air64, os=macos, abi=none, os_version=14.0\n", body);
    let text = std::format!("{m}");
    assert_eq!(std::format!("{}", obsidian_ir::parse_module(&text).unwrap()), text);
    let bc = obsidian_ir::encode_bitcode(&m);
    assert_eq!(std::format!("{}", obsidian_ir::decode_bitcode(&bc).unwrap()), text);

    let air = lower_module(&m, &AirOptions::default()).unwrap();
    assert_has(
        &air.text(),
        &[
            "%struct._texture_2d_t = type opaque",
            "%struct._sampler_t = type opaque",
            "@air.read_texture_2d.v4f32",
            "@air.write_texture_2d.v4f32",
            "@air.sample_texture_2d.v4f32",
            "@air.atomic_fetch_add_explicit_texture_2d.u.v4i32",
            "!air.sampler_states",
            "!\"air.texture\"",
            "!\"air.sampler\"",
        ],
    );
    llvm_check("tex_ops", &air);

    // Run on real Metal GPU!
    // t_in (2x2 RGBA32F): pixels (1,2,3,4), (5,6,7,8), (9,10,11,12), (13,14,15,16)
    // t_samp (2x2 RGBA32F): pixel (0,0) = (10,20,30,40), rest zeros -> uv (0.25,0.25) samples (10,20,30,40) twice = (20,40,60,80)
    // t_out expected: t_in + (20,40,60,80)
    // t_atom (2x1 R32Uint): starts [100, 200], 4 threads add 3 to x=0 and 4 threads add 3 to x=1 -> [112, 212]
    let Some(lines) = gpu_run(
        &air,
        "tex_ops",
        8,
        8,
        &[
            "tex2d_f32:2x2:1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16",
            "tex2d_f32:2x2:zero",
            "tex2d_f32:2x2:10,20,30,40,0,0,0,0,0,0,0,0,0,0,0,0",
            "sampler:nearest",
            "tex2d_u32:2x1:100,200",
        ],
    ) else {
        return;
    };
    let mut got_out = Vec::new();
    let mut got_atom = Vec::new();
    for line in &lines {
        if let Some(rest) = line.strip_prefix("tex1: ") {
            got_out = rest.split(',').map(|s| s.parse::<f32>().unwrap()).collect();
        }
        if let Some(rest) = line.strip_prefix("tex3: ") {
            got_atom = rest.split(',').map(|s| s.parse::<u32>().unwrap()).collect();
        }
    }
    let want_out = [
        21.0, 42.0, 63.0, 84.0,
        25.0, 46.0, 67.0, 88.0,
        29.0, 50.0, 71.0, 92.0,
        33.0, 54.0, 75.0, 96.0,
    ];
    assert_eq!(got_out, want_out, "texture read/sample/write mismatch:\n{lines:?}");
    assert_eq!(got_atom, vec![112, 212], "texture atomic mismatch:\n{lines:?}");
}

#[test]
fn gpu_simdgroup_matrix_8x8_f32_and_f16() {
    // Multiply two 8x8 matrices A * B with a 2-step loop (K = 16 -> two 8x8 tiles) carrying a `handle` accumulator!
    let body = r#"
export kernel fn @mma_f32(%a: ptr(device, f32, read), %b: ptr(device, f32, read), %c: ptr(device, f32)) {
entry:
    %stride = i64.const 8
    %acc0 = air.simdgroup_matrix_8x8_zero.f32
    %k0 = i32.const 0
    br bb_loop(%k0, %acc0)

bb_loop(%k: i32, %acc: handle):
    %ma = air.simdgroup_matrix_8x8_load.f32 %a, %stride
    %mb = air.simdgroup_matrix_8x8_load.f32 %b, %stride
    %acc1 = air.simdgroup_matrix_8x8_mma.f32 %ma, %mb, %acc
    %one = i32.const 1
    %kn = i32.add %k, %one
    %two = i32.const 2
    %more = i32.cmp.ult %kn, %two
    br_if %more, bb_loop(%kn, %acc1), bb_done(%acc1)

bb_done(%final: handle):
    air.simdgroup_matrix_8x8_store.f32 %final, %c, %stride
    ret
}

export kernel fn @mma_f16(%a: ptr(device, f16, read), %b: ptr(device, f16, read), %c: ptr(device, f16)) {
entry:
    %stride = i64.const 8
    %z = air.simdgroup_matrix_8x8_zero.f16
    %ma = air.simdgroup_matrix_8x8_load.f16 %a, %stride
    %mb = air.simdgroup_matrix_8x8_load.f16 %b, %stride
    %mc = air.simdgroup_matrix_8x8_mma.f16 %ma, %mb, %z
    air.simdgroup_matrix_8x8_store.f16 %mc, %c, %stride
    ret
}
"#;
    let m = module_for("target arch=air64, os=macos, abi=none, os_version=14.0\n", body);
    let text = std::format!("{m}");
    assert_eq!(std::format!("{}", obsidian_ir::parse_module(&text).unwrap()), text);
    let bc = obsidian_ir::encode_bitcode(&m);
    assert_eq!(std::format!("{}", obsidian_ir::decode_bitcode(&bc).unwrap()), text);

    let air = lower_module(&m, &AirOptions::default()).unwrap();
    assert_has(
        &air.text(),
        &[
            "@air.simdgroup_matrix_8x8_load.v64f32.p1f32",
            "@air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32",
            "@air.simdgroup_matrix_8x8_store.v64f32.p1f32",
            "@air.simdgroup_matrix_8x8_load.v64f16.p1f16",
            "@air.simdgroup_matrix_8x8_multiply_accumulate.v64f16.v64f16.v64f16.v64f16",
            "@air.simdgroup_matrix_8x8_store.v64f16.p1f16",
        ],
    );
    llvm_check("mma8x8", &air);

    // A = row r filled with (r + 1), B = identity matrix -> A * I = A; 2 iterations -> 2 * A.
    let mut a_vals = Vec::with_capacity(64);
    let mut b_vals = Vec::with_capacity(64);
    for r in 0..8 {
        for c in 0..8 {
            a_vals.push((r + 1) as f32);
            b_vals.push(if r == c { 1.0f32 } else { 0.0f32 });
        }
    }
    let a_str: Vec<String> = a_vals.iter().map(|v| format!("{v}")).collect();
    let b_str: Vec<String> = b_vals.iter().map(|v| format!("{v}")).collect();
    let a_arg_f32 = format!("buf:f32:{}", a_str.join(","));
    let b_arg_f32 = format!("buf:f32:{}", b_str.join(","));
    let Some(lines_f32) = gpu_run(&air, "mma_f32", 32, 32, &[&a_arg_f32, &b_arg_f32, "zero:f32:64"]) else {
        return;
    };
    let got_f32: Vec<f32> = lines_f32[2]
        .strip_prefix("arg2: ")
        .unwrap()
        .split(',')
        .map(|s| s.parse::<f32>().unwrap())
        .collect();
    let want_f32: Vec<f32> = a_vals.iter().map(|v| v * 2.0).collect();
    assert_eq!(got_f32, want_f32, "8x8 f32 MMA mismatch");

    let a_arg_f16 = format!("buf:f16:{}", a_str.join(","));
    let b_arg_f16 = format!("buf:f16:{}", b_str.join(","));
    let Some(lines_f16) = gpu_run(&air, "mma_f16", 32, 32, &[&a_arg_f16, &b_arg_f16, "zero:f16:64"]) else {
        return;
    };
    let got_f16: Vec<f32> = lines_f16[2]
        .strip_prefix("arg2: ")
        .unwrap()
        .split(',')
        .map(|s| s.parse::<f32>().unwrap())
        .collect();
    assert_eq!(got_f16, a_vals, "8x8 f16 MMA mismatch");
}

#[test]
fn gpu_simdgroup_matrix_8x8_stack_slot_and_f16_f32() {
    // Accumulate 8x8 f16 * f16 -> f32 with the handle stored in a StackSlot across a loop,
    // verifying both unoptimized (alloca <64 x float>) and mem2reg-promoted AIR on Metal.
    let body = r#"
export kernel fn @mma_f16_f32(%a: ptr(device, f16, read), %b: ptr(device, f16, read), %c: ptr(device, f32)) {
entry:
    %stride = i64.const 8
    %slot = stack.slot 8, 8
    %z = air.simdgroup_matrix_8x8_zero.f32
    handle.store %slot, %z
    %k0 = i32.const 0
    br bb_loop(%k0)

bb_loop(%k: i32):
    %acc = handle.load %slot
    %ma = air.simdgroup_matrix_8x8_load.f16 %a, %stride
    %mb = air.simdgroup_matrix_8x8_load.f16 %b, %stride
    %acc1 = air.simdgroup_matrix_8x8_mma.f16_f32 %ma, %mb, %acc
    handle.store %slot, %acc1
    %one = i32.const 1
    %kn = i32.add %k, %one
    %two = i32.const 2
    %more = i32.cmp.ult %kn, %two
    br_if %more, bb_loop(%kn), bb_done

bb_done:
    %final = handle.load %slot
    air.simdgroup_matrix_8x8_store.f32 %final, %c, %stride
    ret
}
"#;
    let m = module_for("target arch=air64, os=macos, abi=none, os_version=14.0\n", body);
    let air_unopt = lower_module(&m, &AirOptions::default()).unwrap();
    assert_has(
        &air_unopt.text(),
        &[
            "alloca <64 x float>",
            "@air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32",
        ],
    );
    llvm_check("mma_f16_f32_unopt", &air_unopt);

    let mut m_opt = m.clone();
    obsidian_opt::mem2reg::promote_stack_slots(&mut m_opt.functions[0]);
    let air_opt = lower_module(&m_opt, &AirOptions::default()).unwrap();
    assert!(!air_opt.text().contains("alloca <64 x float>"), "{}", air_opt.text());
    llvm_check("mma_f16_f32_opt", &air_opt);

    let mut a_vals = Vec::with_capacity(64);
    let mut b_vals = Vec::with_capacity(64);
    for r in 0..8 {
        for c in 0..8 {
            a_vals.push((r + 1) as f32);
            b_vals.push(if r == c { 1.0f32 } else { 0.0f32 });
        }
    }
    let a_str: Vec<String> = a_vals.iter().map(|v| format!("{v}")).collect();
    let b_str: Vec<String> = b_vals.iter().map(|v| format!("{v}")).collect();
    let a_arg = format!("buf:f16:{}", a_str.join(","));
    let b_arg = format!("buf:f16:{}", b_str.join(","));
    let want: Vec<f32> = a_vals.iter().map(|v| v * 2.0).collect();
    for (label, air) in [("unopt", &air_unopt), ("opt", &air_opt)] {
        let Some(lines) = gpu_run(air, "mma_f16_f32", 32, 32, &[&a_arg, &b_arg, "zero:f32:64"]) else {
            return;
        };
        let got: Vec<f32> = lines[2]
            .strip_prefix("arg2: ")
            .unwrap()
            .split(',')
            .map(|s| s.parse::<f32>().unwrap())
            .collect();
        assert_eq!(got, want, "8x8 f16->f32 MMA mismatch ({label})");
    }
}

#[test]
fn ios_and_visionos_targets() {
    let cases = [
        ("air64-ios16", "air64_v25-apple-ios16.0.0", (2, 5), (3, 0), (2, 7), 0x0001u16, 0x82u8),
        ("air64-ios17", "air64_v26-apple-ios17.0.0", (2, 6), (3, 1), (2, 7), 0x0001, 0x82),
        ("air64-ios18", "air64_v27-apple-ios18.0.0", (2, 7), (3, 2), (2, 8), 0x0001, 0x82),
        ("air64-ios26", "air64_v28-apple-ios26.0.0", (2, 8), (4, 0), (2, 9), 0x0001, 0x82),
        ("air64-visionos1", "air64_v26-apple-xros1.0.0", (2, 6), (3, 1), (2, 7), 0x0001, 0x8b),
        ("air64-visionos2", "air64_v27-apple-xros2.0.0", (2, 7), (3, 2), (2, 8), 0x0001, 0x8b),
        ("air64-xros26", "air64_v28-apple-xros26.0.0", (2, 8), (4, 0), (2, 9), 0x0001, 0x8b),
    ];
    for (triple_in, want_triple, want_air, want_msl, want_fv, want_plat, want_tos) in cases {
        let src = format!(
            "module @m\ntarget {triple_in}\n\nexport kernel fn @k(%out: ptr(device, i32)) {{\nentry:\n    %t = gpu.thread_id.x\n    i32.store %out, %t\n    ret\n}}\n"
        );
        let m = obsidian_ir::parse_module(&src).unwrap();
        obsidian_ir::verify_module(&m).unwrap();
        let air = lower_module(&m, &AirOptions::default()).unwrap();
        assert_eq!(air.module.triple, want_triple, "triple for {triple_in}");
        assert_eq!(air.air, want_air, "air version for {triple_in}");
        assert_eq!(air.msl, want_msl, "msl version for {triple_in}");
        let lib = obsidian_metallib::read(&air.metallib()).unwrap();
        assert_eq!(lib.platform, want_plat, "platform for {triple_in}");
        assert_eq!(lib.target_os, want_tos, "target_os for {triple_in}");
        assert_eq!((lib.file_major, lib.file_minor), want_fv, "file version for {triple_in}");
        llvm_check(triple_in, &air);
    }
}

#[test]
fn gpu_vertex_and_fragment_shaders() {
    let body = r#"
export vertex fn @vs_main() -> (position: v128, out(0): v128) {
entry:
    %vid = gpu.vertex_id
    %c0 = i32.const 0
    %c1 = i32.const 1
    %is0 = i32.cmp.eq %vid, %c0
    %is1 = i32.cmp.eq %vid, %c1
    %m1 = f32.const -1.0
    %p3 = f32.const 3.0
    %z0 = f32.const 0.0
    %p1 = f32.const 1.0
    ; Full-screen triangle: v0=(-1,-1), v1=(3,-1), v2=(-1,3)
    %x = f32.select %is1, %p3, %m1
    %not_v2 = i1.or %is0, %is1
    %y = f32.select %not_v2, %m1, %p3
    %p_base = v128.splat.f32x4 %z0
    %p_x = v128.replace_lane.f32x4 %p_base, %x, 0
    %p_xy = v128.replace_lane.f32x4 %p_x, %y, 1
    %pos = v128.replace_lane.f32x4 %p_xy, %p1, 3

    %r = f32.const 0.25
    %g = f32.const 0.5
    %b = f32.const 0.75
    %c_base = v128.splat.f32x4 %p1
    %c_r = v128.replace_lane.f32x4 %c_base, %r, 0
    %c_rg = v128.replace_lane.f32x4 %c_r, %g, 1
    %col = v128.replace_lane.f32x4 %c_rg, %b, 2
    ret %pos, %col
}

export fragment fn @fs_main(%pos: position, %col: in(0, v128, perspective)) -> color(0): v128 {
entry:
    ret %col
}
"#;
    let m = module_for("target arch=air64, os=macos, abi=none, os_version=14.0\n", body);
    let text = std::format!("{m}");
    assert!(text.contains("vertex fn @vs_main() -> (position: v128, out(0): v128)"), "{text}");
    assert!(text.contains("fragment fn @fs_main(%v0: position, %v1: in(0, v128, perspective)) -> color(0): v128"), "{text}");
    assert_eq!(std::format!("{}", obsidian_ir::parse_module(&text).unwrap()), text);
    let bc = obsidian_ir::encode_bitcode(&m);
    assert_eq!(std::format!("{}", obsidian_ir::decode_bitcode(&bc).unwrap()), text);

    let air = lower_module(&m, &AirOptions::default()).unwrap();
    assert_has(
        &air.text(),
        &[
            "define <{ <4 x float>, <4 x float> }> @vs_main",
            "define <4 x float> @fs_main(<4 x float> %arg0, <4 x float> %arg1)",
            "!air.vertex",
            "!air.fragment",
            "!\"air.position\"",
            "!\"air.vertex_output\"",
            "!\"air.vertex_id\"",
            "!\"air.render_target\"",
            "!\"air.fragment_input\"",
            "!\"air.perspective\"",
        ],
    );
    llvm_check("vs_fs", &air);

    let lib = obsidian_metallib::read(&air.metallib()).unwrap();
    assert_eq!(lib.functions.len(), 2);
    assert_eq!(lib.functions[0].ty, obsidian_metallib::FunctionType::Vertex as u8);
    assert_eq!(lib.functions[1].ty, obsidian_metallib::FunctionType::Fragment as u8);

    // Render on the real Metal GPU into a 4x4 RGBA32F render target!
    let Some(exe) = harness() else { return };
    let dir = std::env::temp_dir().join(std::format!("obsidian-air-render-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let lib_path = dir.join("shaders.metallib");
    std::fs::write(&lib_path, air.metallib()).unwrap();
    let out = std::process::Command::new(exe)
        .args(["--render", lib_path.to_str().unwrap(), "vs_main", "fs_main", "4", "4"])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    if stderr.contains("no Metal device") {
        return;
    }
    assert!(out.status.success(), "render failed: {stderr}\n{}", air.text());
    let stdout = String::from_utf8(out.stdout).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let pixels: Vec<f32> = stdout
        .trim()
        .strip_prefix("pixels: ")
        .unwrap()
        .split(',')
        .map(|s| s.parse::<f32>().unwrap())
        .collect();
    assert_eq!(pixels.len(), 4 * 4 * 4);
    for px in pixels.chunks_exact(4) {
        assert!((px[0] - 0.25).abs() < 1e-4 && (px[1] - 0.5).abs() < 1e-4 && (px[2] - 0.75).abs() < 1e-4 && (px[3] - 1.0).abs() < 1e-4, "bad pixel {px:?}");
    }
}

#[test]
fn golden_10_kernels_verify_and_run_on_gpu() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests_data/kernels");
    let names = [
        "01_vector_add",
        "02_saxpy",
        "03_reduce_sum",
        "04_prefix_scan",
        "05_dot_product",
        "06_histogram",
        "07_matmul_naive",
        "08_transpose_tiled",
        "09_softmax_subgroup",
        "10_half_vec4_scale",
    ];
    for name in names {
        let obs_path = dir.join(format!("{name}.obs"));
        let src = std::fs::read_to_string(&obs_path).unwrap_or_else(|e| panic!("read {}: {e}", obs_path.display()));
        let m = obsidian_ir::parse_module(&src).unwrap_or_else(|e| panic!("parse {name}: {e}"));
        obsidian_ir::verify_module(&m).unwrap_or_else(|e| panic!("verify {name}: {e:?}"));

        // Text + bitcode round-trip
        let printed = std::format!("{m}");
        assert_eq!(std::format!("{}", obsidian_ir::parse_module(&printed).unwrap()), printed, "text roundtrip {name}");
        let bc = obsidian_ir::encode_bitcode(&m);
        assert_eq!(std::format!("{}", obsidian_ir::decode_bitcode(&bc).unwrap()), printed, "bitcode roundtrip {name}");

        let air = lower_module(&m, &AirOptions::default()).unwrap_or_else(|e| panic!("lower {name}: {e}"));
        llvm_check(name, &air);

        // Deterministic golden check against `.ll` (checked in alongside `.obs`)
        let ll_path = dir.join(format!("{name}.ll"));
        let got_ll = air.text();
        if std::env::var_os("UPDATE_GOLDENS").is_some() || !ll_path.exists() {
            std::fs::write(&ll_path, &got_ll).unwrap();
        } else {
            let want_ll = std::fs::read_to_string(&ll_path).unwrap();
            assert_eq!(got_ll, want_ll, "golden mismatch for {name} (run with UPDATE_GOLDENS=1 to refresh)");
        }
    }

    // Spot-check real GPU execution of several golden kernels!
    let saxpy_m = obsidian_ir::parse_module(&std::fs::read_to_string(dir.join("02_saxpy.obs")).unwrap()).unwrap();
    let saxpy_air = lower_module(&saxpy_m, &AirOptions::default()).unwrap();
    if let Some(lines) = gpu_run(&saxpy_air, "saxpy", 4, 4, &["buf:f32:1,2,3,4", "buf:f32:10,20,30,40", "val:f32:3.0", "val:i32:4"]) {
        assert_eq!(lines[1], "arg1: 13.0,26.0,39.0,52.0");
    }

    let scan_m = obsidian_ir::parse_module(&std::fs::read_to_string(dir.join("04_prefix_scan.obs")).unwrap()).unwrap();
    let scan_air = lower_module(&scan_m, &AirOptions::default()).unwrap();
    if let Some(lines) = gpu_run(&scan_air, "prefix_scan", 8, 8, &["buf:i32:1,2,3,4,5,6,7,8", "zero:i32:8", "zero:i32:8"]) {
        assert_eq!(lines[1], "arg1: 1,3,6,10,15,21,28,36");
        assert_eq!(lines[2], "arg2: 0,1,3,6,10,15,21,28");
    }

    let hist_m = obsidian_ir::parse_module(&std::fs::read_to_string(dir.join("06_histogram.obs")).unwrap()).unwrap();
    let hist_air = lower_module(&hist_m, &AirOptions::default()).unwrap();
    if let Some(lines) = gpu_run(&hist_air, "histogram", 8, 8, &["buf:i32:0,1,1,2,2,2,7,7", "zero:i32:8", "val:i32:8"]) {
        assert_eq!(lines[1], "arg1: 1,2,3,0,0,0,0,2");
    }
}
