use obsidian_ir::{parse_module, MemSpace, Module, Opcode, Type, Value};

use crate::*;

fn module(body: &str) -> Module {
    let text = alloc::format!("module @k\ntarget arch=air64, os=macos, abi=none, os_version=13.0\n\n{body}");
    parse_module(&text).unwrap_or_else(|e| panic!("{e:?}"))
}

/// The first value made by `op` in function `f`.
fn first(m: &Module, f: usize, op: Opcode) -> Value {
    let func = &m.functions[f];
    func.blocks
        .iter()
        .flat_map(|b| b.insts.iter().copied())
        .find(|v| func.insts[v.index()].op == op)
        .unwrap_or_else(|| panic!("no {op:?}"))
}

fn param(m: &Module, f: usize, i: usize) -> Value {
    m.functions[f].blocks[0].params[i]
}

const TWO_SPACES: &str = r#"
global @tile: [64 x i8], align=4, space(group)

fn @pick(%p: ptr) -> f32 {
entry:
    %v = f32.load %p
    ret %v
}

export kernel fn @k(%out: ptr(device, f32)) {
entry:
    %a = call @pick(%out)
    %t = ptr.sym @tile
    %four = i64.const 4
    %t4 = ptr.add %t, %four
    %b = call @pick(%t4)
    ret
}
"#;

#[test]
fn spaces_follow_roots_and_calls() {
    let m = module(
        r#"
global @tile: [64 x i8], align=4, space(group)

fn @scale(%p: ptr) {
entry:
    %v = f32.load %p
    f32.store %p, %v
    ret
}

export kernel fn @k(%out: ptr(device, f32)) {
entry:
    %slot = stack.slot 4, 4
    %t = ptr.sym @tile
    %four = i64.const 4
    %t4 = ptr.add %t, %four
    call @scale(%out)
    ret
}
"#,
    );
    let r = reachable(&m).unwrap();
    assert_eq!(r.funcs, [0, 1]);
    let s = infer_spaces(&m, &r, Conflict::Error).unwrap();
    assert_eq!(s.get(1, first(&m, 1, Opcode::StackSlot)), Some(MemSpace::Private));
    assert_eq!(s.get(1, first(&m, 1, Opcode::PtrAdd)), Some(MemSpace::Group));
    assert_eq!(s.get(0, param(&m, 0, 0)), Some(MemSpace::Device));
}

#[test]
fn conflicts_are_errors_or_generic() {
    let m = module(TWO_SPACES);
    let r = reachable(&m).unwrap();
    let e = infer_spaces(&m, &r, Conflict::Error).err().expect("conflict accepted");
    assert!(e.msg.contains("device") && e.msg.contains("group"), "{e}");

    let s = infer_spaces(&m, &r, Conflict::Generic).unwrap();
    assert_eq!(s.get(0, param(&m, 0, 0)), Some(MemSpace::Generic));
    // Everything tied to the callee's parameter becomes generic too, back to the roots.
    assert_eq!(s.get(1, first(&m, 1, Opcode::PtrAdd)), Some(MemSpace::Generic));
    assert_eq!(s.get(1, first(&m, 1, Opcode::PtrSym)), Some(MemSpace::Generic));
    assert_eq!(s.get(1, param(&m, 1, 0)), Some(MemSpace::Generic));
}

#[test]
fn reachability_and_reflection() {
    let m = module(
        r#"
fn @unused() {
entry:
    ret
}

export kernel max_threads(128) fn @k(%a: ptr(device, f32, read), %n: i32) {
entry:
    ret
}
"#,
    );
    let r = reachable(&m).unwrap();
    assert_eq!(r.funcs, [1]);
    let k = &reflect(&m)[0];
    assert_eq!(k.name, "k");
    assert_eq!(k.max_threads, 128);
    assert_eq!(k.params[0].size, 8);
    assert!(matches!(k.params[0].kind, ParamKind::Buffer { space: MemSpace::Device, elem: Type::F32, .. }));
    assert_eq!(k.params[1].kind, ParamKind::Scalar(Type::I32));
    assert_eq!(k.params[1].size, 4);
}
