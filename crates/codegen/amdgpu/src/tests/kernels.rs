//! The shared GPU kernels.

use super::sim::{run, Arg, Memory};
use super::*;

/// `vector_add` from the shared suite (as in the NVPTX tests).
pub(crate) const VECTOR_ADD: &str = r#"
export kernel fn @vector_add(%a: ptr(device, f32, read), %b: ptr(device, f32, read), %c: ptr(device, f32), %n: i32) {
entry:
    %gid = gpu.thread_id.x
    %ok = i32.cmp.ult %gid, %n
    br_if %ok, body, done
body:
    %four = i32.const 4
    %off = i32.mul %gid, %four
    %off64 = i64.ext.u %off
    %pa = ptr.add %a, %off64
    %x = f32.load %pa
    %pb = ptr.add %b, %off64
    %y = f32.load %pb
    %s = f32.add %x, %y
    %pc = ptr.add %c, %off64
    f32.store %pc, %s
    br done
done:
    ret
}
"#;

#[test]
fn vector_add_compiles() {
    let co = build(VECTOR_ADD);
    if let Ok(p) = std::env::var("OBSIDIAN_AMDGPU_KEEP") {
        std::fs::write(p, &co.bytes).unwrap();
    }
    assert!(co.asm.contains("v_cmpx_gt_u32_e32"), "{}", co.asm);
}

/// `vector_add` as `tests_data/vector_add.ll` writes it: the index is extended to 64 bits
/// before it is scaled, and the addresses are formed in the order `llc` schedules them.
const VECTOR_ADD_LL: &str = r#"
export kernel fn @vector_add(%a: ptr(device, f32, read), %b: ptr(device, f32, read), %c: ptr(device, f32), %n: i32) {
entry:
    %gid = gpu.thread_id.x
    %ok = i32.cmp.ult %gid, %n
    br_if %ok, body, done
body:
    %i64 = i64.ext.u %gid
    %four = i64.const 4
    %off = i64.mul %i64, %four
    %pa = ptr.add %a, %off
    %pb = ptr.add %b, %off
    %x = f32.load %pa
    %y = f32.load %pb
    %pc = ptr.add %c, %off
    %s = f32.add %x, %y
    f32.store %pc, %s
    br done
done:
    ret
}
"#;

const LLC: &str = include_str!("../../tests_data/llc_gfx1100.txt");

/// What `gen_llc.py` recorded for `kernel`: descriptor bytes, SGPR and VGPR counts, code.
fn llc(kernel: &str) -> (Vec<u8>, u32, u32, Vec<String>) {
    let mut lines = LLC.lines().skip_while(|l| *l != format!("kernel {kernel}")).skip(1);
    let field = |l: Option<&str>| String::from(l.unwrap().split(' ').nth(1).unwrap());
    let hex = field(lines.next());
    let kd = (0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap()).collect();
    let sgprs = field(lines.next()).parse().unwrap();
    let vgprs = field(lines.next()).parse().unwrap();
    let code = lines.take_while(|l| l.starts_with("  ")).map(|l| String::from(l.trim())).filter(|l| !l.ends_with(':')).collect();
    (kd, sgprs, vgprs, code)
}

/// An instruction with its register numbers and branch targets blanked out.
fn shape(line: &str) -> String {
    let mut out = String::new();
    let mut chars = line.chars().peekable();
    let mut prev_alnum = false;
    while let Some(c) = chars.next() {
        if (c == 's' || c == 'v') && !prev_alnum && chars.peek().is_some_and(|d| d.is_ascii_digit() || *d == '[') {
            out.push(c);
            out.push('#');
            if chars.peek() == Some(&'[') {
                for d in chars.by_ref() {
                    if d == ']' {
                        break;
                    }
                }
            } else {
                while chars.peek().is_some_and(|d| d.is_ascii_digit()) {
                    chars.next();
                }
            }
            prev_alnum = true;
            continue;
        }
        if c == '.' && line.contains("branch") {
            break;
        }
        prev_alnum = c.is_ascii_alphanumeric() || c == '_';
        out.push(c);
    }
    String::from(out.trim())
}

/// `vector_add` against `llc` 23 (proposal 4.7): the same instructions, apart from register
/// numbers and one place where `llc`'s scheduler moved a `v_mov_b32` between two loads, and
/// the same descriptor and register counts.
#[test]
fn vector_add_matches_llc() {
    let l = crate::lower_module(&module(VECTOR_ADD_LL), &AmdgpuOptions::default()).unwrap();
    let (kd, sgprs, vgprs, code) = llc("vector_add");
    let ours = insts(&l.asm);
    let mut a: Vec<String> = ours.iter().map(|s| shape(s)).collect();
    let mut b: Vec<String> = code.iter().map(|s| shape(s)).collect();
    std::eprintln!("{}", l.asm);
    assert_eq!(a.len(), b.len(), "instruction count\nours:\n{}\nllc:\n{}", ours.join("\n"), code.join("\n"));
    a.sort();
    b.sort();
    assert_eq!(a, b, "\nours:\n{}\nllc:\n{}", ours.join("\n"), code.join("\n"));
    let k = &l.object.kernels[0];
    assert_eq!(k.meta.sgpr_count, sgprs, "sgpr_count");
    assert_eq!(k.meta.vgpr_count, vgprs, "vgpr_count");
    let mut ours_kd = k.descriptor.to_bytes().to_vec();
    // The entry offset is filled in by the writer (and by a relocation in `llc`'s object).
    ours_kd[16..24].fill(0);
    assert_eq!(ours_kd, kd, "descriptor");
}

/// Both `vector_add`s in the simulator: 200 elements over four groups of 64, so the last
/// group's tail is masked off by the `if`.
#[test]
fn vector_add_runs() {
    each_cpu(|_| run_vector_add());
}

fn run_vector_add() {
    for src in [VECTOR_ADD, VECTOR_ADD_LL] {
        let l = lower(src);
        let n = 200usize;
        let a: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let b: Vec<f32> = (0..n).map(|i| 1000.0 + 2.0 * i as f32).collect();
        let mut mem = Memory::new();
        let (pa, pb) = (mem.alloc(f32s(&a)), mem.alloc(f32s(&b)));
        let pc = mem.alloc(f32s(&[-1.0; 256]));
        run(&l, "vector_add", &[Arg::Buffer(pa), Arg::Buffer(pb), Arg::Buffer(pc), Arg::U32(n as u32)], [4, 1, 1], [64, 1, 1], &mut mem)
            .unwrap_or_else(|e| panic!("{e}\n{}", l.asm));
        let c = read_f32s(mem.get(pc));
        for i in 0..256 {
            let want = if i < n { a[i] + b[i] } else { -1.0 };
            assert_eq!(c[i], want, "c[{i}]");
        }
    }
}

/// What the backend does not lower yet is an error naming it, not wrong code.
#[test]
fn unsupported_features_are_errors() {
    let cases = [
        (
            "
fn @f(%n: i32) -> i32 {
entry:
    %r = call @f(%n) -> i32
    ret %r
}

export kernel fn @k(%n: i32) {
entry:
    %r = call @f(%n) -> i32
    ret
}
",
            "recursive",
        ),
        (
            "
export kernel fn @k(%out: ptr(device, i32), %a: ptr(group, i32), %b: ptr(group, i32)) {
entry:
    %x = i32.load %a
    i32.store %b, %x
    ret
}
",
            "more than one ptr(group)",
        ),
        (
            "
export kernel fn @k(%out: ptr(device, i32), %n: i32) {
entry:
    %s = stack.slot size=4, align=4
    %x = i32.atomic.rmw.add.relaxed %s, %n
    i32.store %out, %x
    ret
}
",
            "stack",
        ),
        (
            "
export kernel fn @k(%out: ptr(device, i32), %n: i32) {
entry:
    %zero = i32.const 0
    %c = i32.cmp.eq %n, %zero
    br_if %c, a, b
a:
    i32.store %out, %n
    br b
b:
    %one = i32.atomic.rmw.add.relaxed %out, %n
    %d = i32.cmp.eq %one, %n
    br_if %d, a, done
done:
    ret
}
",
            "more than one block",
        ),
        (
            "
export kernel fn @k(%out: ptr(device, f64), %n: i128) {
entry:
    %x = f64.from_int.s %n
    f64.store %out, %x
    ret
}
",
            "not supported",
        ),
    ];
    for (src, want) in cases {
        let e = crate::lower_module(&module(src), &AmdgpuOptions::default()).expect_err(want);
        assert!(format!("{e}").contains(want), "`{e}` lacks `{want}`");
    }
}
