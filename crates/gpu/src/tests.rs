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

/// The `i`th instruction of block `b` in the first function.
fn at(m: &Module, b: usize, i: usize) -> Value {
    m.functions[0].blocks[b].insts[i]
}

#[test]
fn divergence_follows_ids_data_and_joins() {
    let m = module(
        r#"
export kernel fn @k(%a: ptr(device, i32), %n: i32) {
entry:
    %lid = gpu.local_id.x
    %gid = gpu.group_id.x
    %u = i32.add %gid, %n
    %d = i32.add %lid, %u
    %c = i32.cmp.ult %d, %n
    %cu = i32.cmp.ult %u, %n
    br_if %cu, uni, join(%u)
uni:
    %x = i32.load %a
    br_if %c, then, join(%x)
then:
    br join(%u)
join(%j: i32):
    %first = i32.gpu.broadcast_first %d
    ret
}
"#,
    );
    let f = &m.functions[0];
    let d = divergence(f, |_| false);
    let dv = |v: Value| d.is_divergent(v);
    let (lid, gid, u, dd, c, cu) = (at(&m, 0, 0), at(&m, 0, 1), at(&m, 0, 2), at(&m, 0, 3), at(&m, 0, 4), at(&m, 0, 5));
    assert_eq!(f.insts[lid.index()].op, Opcode::Gpu);
    assert!(dv(lid) && dv(dd) && dv(c));
    assert!(!dv(gid) && !dv(u) && !dv(cu) && !dv(at(&m, 1, 0)), "uniform ids, arguments and loads");
    assert!(!dv(at(&m, 3, 0)), "broadcast_first is the same in every thread");
    // `join` is where the paths from the divergent branch in `uni` meet.
    assert!(dv(f.blocks[3].params[0]), "sync dependence");
    assert!(d.branch[1] && !d.branch[0]);
}

#[test]
fn uniform_join_stays_uniform() {
    let m = module(
        r#"
export kernel fn @k(%n: i32) {
entry:
    %gid = gpu.group_id.x
    %c = i32.cmp.ult %gid, %n
    br_if %c, a, b
a:
    br join(%gid)
b:
    br join(%n)
join(%j: i32):
    ret
}
"#,
    );
    let d = divergence(&m.functions[0], |_| false);
    assert!(!d.is_divergent(m.functions[0].blocks[3].params[0]));
    assert!(d.branch.iter().all(|&b| !b));
}

/// A loop threads leave on different trips: its counter is uniform inside and divergent after.
#[test]
fn values_leaving_a_divergent_loop() {
    let m = module(
        r#"
export kernel fn @k(%out: ptr(device, i32), %n: i32) {
entry:
    %lid = gpu.local_id.x
    %zero = i32.const 0
    br head(%zero)
head(%i: i32):
    %sq = i32.mul %i, %i
    %go = i32.cmp.ult %i, %lid
    br_if %go, body, after
body:
    %one = i32.const 1
    %next = i32.add %i, %one
    br head(%next)
after:
    %r = i32.add %sq, %n
    %s = i32.add %n, %n
    ret
}
"#,
    );
    let f = &m.functions[0];
    let d = divergence(f, |_| false);
    let (i, sq) = (f.blocks[1].params[0], at(&m, 1, 0));
    assert!(!d.is_divergent(i) && !d.is_divergent(sq), "every thread in the loop is on the same trip");
    assert!(d.branch[1] && d.divergent_loop == [true]);
    assert!(d.escapes(sq, 3) && !d.escapes(sq, 2) && d.is_divergent_in(i, 3));
    assert!(d.is_divergent(at(&m, 3, 0)) && !d.is_divergent(at(&m, 3, 1)));
}

/// Graphs given as successor lists: joins, loops, reducibility.
#[test]
fn joins_and_loops() {
    let cfg = |s: &[&[usize]]| Cfg::from_succs(s.iter().map(|x| x.to_vec()).collect());
    // if/else, then a one-sided if.
    let c = cfg(&[&[1, 2], &[3], &[3], &[4, 5], &[5], &[]]);
    assert_eq!((c.join(0), c.join(3)), (Some(3), Some(5)));
    assert!(c.loops.is_empty() && c.reducible);
    // A loop with a break: 1 is the header, 2 may break to 4, 3 is the latch.
    let c = cfg(&[&[1], &[2, 4], &[3, 4], &[1], &[]]);
    assert_eq!((c.join(1), c.join(2)), (Some(4), Some(4)));
    assert_eq!(c.loops.len(), 1);
    assert_eq!((c.loops[0].header, c.loops[0].latches.as_slice()), (1, &[3][..]));
    assert!(c.region(2)[1] && !c.region(2)[4]);
    // 2 is the nearest post-dominator of 1's branch, but threads going back to 1 reach it on
    // a later trip than the others, which may leave the loop from there.
    let c = cfg(&[&[1], &[1, 2], &[1, 3], &[]]);
    assert_eq!(c.join(1), Some(3));
    // One side ends the function elsewhere; one never ends.
    let c = cfg(&[&[1, 2], &[], &[3, 4], &[3], &[]]);
    assert_eq!((c.join(0), c.join(2)), (None, None));
    // Two ways into a cycle.
    assert!(!cfg(&[&[1, 2], &[2], &[1, 3], &[]]).reducible);
}
