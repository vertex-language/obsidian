//! A module big enough for the `parallel` feature to compile its functions
//! on several threads still comes out as each function compiled alone, in
//! symbol order.

use alloc::format;
use alloc::vec::Vec;
use obsidian_ir as ir;

/// `count` functions, each `f_i(x) = x * i + ... ` over `ops` adds, calling
/// the previous one so there are relocations to place.
fn big_module(count: usize, ops: usize) -> ir::Module {
    let target = ir::Target::aarch64_macos();
    let mut m = ir::Module::new("par", target);
    let mut prev: Option<ir::Sym> = None;
    for i in 0..count {
        let mut f = ir::Function::export(&format!("f{i}"), &[ir::Type::I64], &[ir::Type::I64]);
        let [x] = f.params();
        let mut acc = x;
        for k in 0..ops {
            let c = f.i64_const((i * 31 + k) as i64);
            acc = if k % 3 == 0 { f.i64_mul(acc, c) } else { f.i64_add(acc, c) };
        }
        if let Some(p) = prev {
            acc = f.call(p, &[acc], ir::Type::I64);
        }
        f.ret(&[acc]);
        prev = Some(m.add_function(f));
    }
    m
}

#[test]
fn module_matches_functions_compiled_one_by_one() {
    let m = big_module(300, 120);
    let total: usize = m.functions.iter().map(|f| f.insts.len()).sum();
    assert!(total > 20_000, "too small to take the threaded path: {total}");
    let art = crate::compile_module(&m);
    let again = crate::compile_module(&m);
    assert_eq!(art.text, again.text, "two compiles differ");
    // Each function's bytes sit at its symbol's offset, unchanged.
    for (i, f) in m.functions.iter().enumerate() {
        let alone = crate::compile_function(m.target, f);
        let sym = art.symbols.iter().find(|s| s.name == format!("f{i}")).expect("symbol");
        let at = sym.offset as usize;
        assert_eq!(&art.text[at..at + alone.code.len()], alone.code.as_slice(), "f{i} moved or changed");
    }
    let calls: Vec<_> = art.relocs.iter().collect();
    assert_eq!(calls.len(), 299);
}

#[cfg(feature = "parallel")]
#[test]
fn par_map_keeps_order_on_threads() {
    let items: Vec<usize> = (0..1000).collect();
    let out = crate::lower::par::map(&items, |&i| i * 2, |_| 100);
    assert_eq!(out.len(), 1000);
    for (k, (i, doubled)) in out.into_iter().enumerate() {
        assert_eq!((i, doubled), (k, k * 2));
    }
}
