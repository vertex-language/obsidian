//! Inlining every call under a function (`inline_all_calls`), and callees whose entry block is
//! a loop header.

use super::count_op;
use crate::*;
use alloc::format;
use obsidian_ir::{parse_module, verify_module, Module, Opcode};

fn module(body: &str) -> Module {
    let m = parse_module(&format!("module @t\ntarget arch=aarch64, os=macos, abi=darwin\n\n{body}")).unwrap();
    verify_module(&m).unwrap_or_else(|e| panic!("{e:?}"));
    m
}

fn flat(body: &str, f: &str) -> Module {
    let mut m = module(body);
    let i = m.functions.iter().position(|x| x.name == f).unwrap();
    m.functions[i] = inline::inline_all_calls(&m, i).unwrap();
    verify_module(&m).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(count_op(&m.functions[i], Opcode::Call), 0);
    m.functions.swap(0, i);
    m
}

const COUNTDOWN: &str = "
local fn @countdown(%n: i32, %acc: i32) -> i32 {
entry:
    %one = i32.const 1
    %n2 = i32.sub %n, %one
    %acc2 = i32.add %acc, %n
    %zero = i32.const 0
    %more = i32.cmp.ne %n2, %zero
    br_if %more, entry(%n2, %acc2), done
done:
    ret %acc2
}
";

#[test]
fn nested_calls_several_results_and_tail_calls() {
    let m = flat(
        "
local fn @divmod(%a: i32, %b: i32) -> (i32, i32) {
entry:
    %q = i32.div.u %a, %b
    %p = i32.mul %q, %b
    %r = i32.sub %a, %p
    ret %q, %r
}
local fn @pick(%a: i32, %b: i32) -> (i32, i32) {
entry:
    %c = i32.cmp.ult %a, %b
    br_if %c, x, y
x:
    ret %a, %b
y:
    tailcall @divmod(%a, %b)
}
export fn @f(%a: i32, %b: i32) -> i32 {
entry:
    %q, %r = call @pick(%a, %b) -> (i32, i32)
    %s, %t = call @pick(%r, %q) -> (i32, i32)
    %u = i32.xor %s, %t
    ret %u
}
",
        "f",
    );
    // Both calls of @pick, each with its own copy of @divmod.
    assert_eq!(count_op(&m.functions[0], Opcode::DivU), 2);
}

#[test]
fn a_callee_that_loops_to_its_entry_keeps_its_loop() {
    let body = format!(
        "{COUNTDOWN}
export fn @f(%a: i32, %b: i32) -> i32 {{
entry:
    %k = i32.mul %a, %b
    %r = call @countdown(%k, %a) -> i32
    ret %r
}}
"
    );
    let m = flat(&body, "f");
    let f = &m.functions[0];
    // The multiplication runs once, outside the loop.
    let block_of = |op| f.blocks.iter().position(|b| b.insts.iter().any(|v| f.insts[v.index()].op == op)).unwrap();
    assert_ne!(block_of(Opcode::Mul), block_of(Opcode::Sub));
    assert!(!cfg::block_successors(f, block_of(Opcode::Sub)).contains(&block_of(Opcode::Mul)));

    // The budgeted inliner shares the splicing code.
    let mut m = module(&body);
    assert_eq!(inline::inline_small_functions(&mut m, 100), 1);
    verify_module(&m).unwrap_or_else(|e| panic!("{e:?}"));
    let f = m.functions.iter().find(|f| f.name == "f").unwrap();
    let block_of = |op| f.blocks.iter().position(|b| b.insts.iter().any(|v| f.insts[v.index()].op == op)).unwrap();
    assert_ne!(block_of(Opcode::Mul), block_of(Opcode::Sub));
}

#[test]
fn long_chains_of_identity_calls() {
    let mut body = alloc::string::String::from("local fn @id(%x: i32) -> i32 {\nentry:\n    ret %x\n}\nexport fn @f(%v0: i32) -> i32 {\nentry:\n");
    for i in 0..60 {
        body += &format!("    %v{} = call @id(%v{i}) -> i32\n", i + 1);
    }
    body += "    ret %v60\n}\n";
    let m = flat(&body, "f");
    assert_eq!(m.functions[0].blocks[0].insts.len(), 1);
}

#[test]
fn what_cannot_be_inlined_is_an_error() {
    for (body, want) in [
        ("local fn @g(%x: i32) -> i32 {\nentry:\n    %r = call @h(%x) -> i32\n    ret %r\n}\nlocal fn @h(%x: i32) -> i32 {\nentry:\n    %r = call @g(%x) -> i32\n    ret %r\n}\nexport fn @f(%x: i32) -> i32 {\nentry:\n    %r = call @g(%x) -> i32\n    ret %r\n}\n", "recursive"),
        ("extern fn @puts(ptr) -> i32\nexport fn @f(%x: ptr) -> i32 {\nentry:\n    %r = call @puts(%x) -> i32\n    ret %r\n}\n", "no body"),
        ("export fn @f(%p: ptr, %x: i32) -> i32 {\nentry:\n    %r = call.indirect %p(%x) -> i32\n    ret %r\n}\n", "pointer"),
    ] {
        let m = module(body);
        let i = m.functions.iter().position(|x| x.name == "f").unwrap();
        let e = inline::inline_all_calls(&m, i).unwrap_err();
        assert!(e.contains(want), "`{e}` lacks `{want}`");
    }
}
