//! `mem.copy`, `mem.move` and `mem.fill` as plain loads, stores and loops, for GPU backends
//! without an instruction for them.
//!
//! - A constant length up to [`UNROLL`] bytes becomes loads and stores where it stands. Every
//!   load comes before the first store, so overlapping ranges need nothing more.
//! - Any other length is a call to a function added to the module, which moves 16 bytes at a
//!   time. The bytes left over are covered by 16 that overlap the others, taken from the source
//!   before the loop writes anything.
//!
//! The addresses may have any alignment, so this is for hardware that allows unaligned accesses
//! of 8 and 16 bytes. Anything shorter goes by bytes.

use alloc::vec::Vec;

use obsidian_ir::{Block, Function, InstNode, IntCC, Module, Opcode, SimdLane, Sym, Type, Value};

use crate::math::free_name;

/// The longest constant length that is not a loop, in bytes.
const UNROLL: u64 = 128;
const CHUNK: i32 = 16;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum Kind {
    Copy,
    Move,
    Fill,
}

/// `m` without bulk memory instructions, or `None` if it has none.
pub fn expand_bulk_memory(m: &Module) -> Option<Module> {
    let bulk = |n: &InstNode| matches!(n.op, Opcode::MemCopy | Opcode::MemFill);
    let found = |f: &Function| f.blocks.iter().flat_map(|b| &b.insts).any(|v| bulk(&f.insts[v.index()]));
    if !m.functions.iter().any(found) {
        return None;
    }
    let mut m = m.clone();
    let mut lib: [Option<Sym>; 3] = [None; 3];
    for fi in 0..m.functions.len() {
        if !found(&m.functions[fi]) {
            continue;
        }
        for b in 0..m.functions[fi].blocks.len() {
            let old = core::mem::take(&mut m.functions[fi].blocks[b].insts);
            m.functions[fi].switch_to_block(Block(b as u32));
            for v in old {
                let node = m.functions[fi].insts[v.index()];
                if !bulk(&node) {
                    m.functions[fi].blocks[b].insts.push(v);
                    continue;
                }
                let kind = match (node.op, node.subop) {
                    (Opcode::MemFill, _) => Kind::Fill,
                    (_, 1) => Kind::Move,
                    _ => Kind::Copy,
                };
                let f = &mut m.functions[fi];
                let (dst, x) = (Value(node.args[0]), Value(node.args[1]));
                let len = if node.has_inline_imm1() {
                    Err(u64::from(node.aux16 as u16))
                } else {
                    let len = f.aux_value(&node);
                    f.const_bits(len).map_or(Ok(len), Err)
                };
                f.insts[v.index()] = InstNode::TOMBSTONE;
                if len == Err(0) {
                    continue;
                }
                let x = if kind == Kind::Fill { splat(f, x) } else { x };
                let len = match len {
                    Err(n) if n <= UNROLL => {
                        unrolled(f, kind, dst, x, n as i16);
                        continue;
                    }
                    Err(n) => f.iconst(Type::I64, n as i64),
                    Ok(len) if f.value_type(len) == Type::I64 => len,
                    Ok(len) => f.ext_u(Type::I64, len),
                };
                let sym = *lib[kind as usize].get_or_insert_with(|| {
                    let name = free_name(&m, match kind {
                        Kind::Copy => "__obs_mem_copy",
                        Kind::Move => "__obs_mem_move",
                        Kind::Fill => "__obs_mem_fill",
                    });
                    m.add_function(looped(&name, kind))
                });
                m.functions[fi].call(sym, &[dst, x, len], Type::Void);
            }
        }
    }
    Some(m)
}

/// 16 copies of the byte `x`.
fn splat(f: &mut Function, x: Value) -> Value {
    let x = if f.value_type(x) == Type::I8 { x } else { f.trunc(Type::I8, x) };
    f.v128_splat(SimdLane::I8x16, x)
}

fn load(f: &mut Function, t: Type, p: Value, at: i16) -> Value {
    f.load_aligned(t, p, at, Some(1))
}

fn store(f: &mut Function, t: Type, p: Value, x: Value, at: i16) {
    f.store_aligned(t, p, x, at, Some(1));
}

/// `n` bytes, 1 to [`UNROLL`] of them.
fn unrolled(f: &mut Function, kind: Kind, dst: Value, x: Value, n: i16) {
    let (t, step) = match n {
        16.. => (Type::V128, 16),
        8.. => (Type::I64, 8),
        _ => (Type::I8, 1),
    };
    // Whole pieces from the start, then one that ends where the range does.
    let mut at: Vec<i16> = (0..n / step).map(|i| i * step).collect();
    if n % step != 0 {
        at.push(n - step);
    }
    let x: Vec<Value> = match (kind, t) {
        (Kind::Fill, Type::V128) => at.iter().map(|_| x).collect(),
        (Kind::Fill, _) => {
            let lane = if t == Type::I64 { SimdLane::I64x2 } else { SimdLane::I8x16 };
            let part = f.v128_extract_lane(lane, x, 0);
            at.iter().map(|_| part).collect()
        }
        _ => at.iter().map(|&i| load(f, t, x, i)).collect(),
    };
    for (&i, x) in at.iter().zip(x) {
        store(f, t, dst, x, i);
    }
}

/// The function that does `kind` for any length.
fn looped(name: &str, kind: Kind) -> Function {
    use Type::{I64, I8, V128};
    let from = if kind == Kind::Fill { V128 } else { Type::Ptr };
    let mut func = Function::local(name, &[Type::Ptr, from, I64], &[]);
    let f = &mut func;
    let [dst, x, n] = f.block_params(Block::ENTRY);
    // A move to a higher address starts at the end.
    let down = if kind == Kind::Move {
        let (d, s) = (f.ptr_to_int(I64, dst), f.ptr_to_int(I64, x));
        Some(f.icmp(I64, IntCC::Ugt, d, s))
    } else {
        None
    };
    let (wide, narrow, done) = (f.new_block("wide", &[]), f.new_block("narrow", &[]), f.new_block("done", &[]));
    let short = f.icmp_imm(I64, IntCC::Ult, n, CHUNK);
    f.br_if(short, narrow, &[], wide, &[]);

    f.switch_to_block(wide);
    let end = f.binop_imm(Opcode::Sub, I64, n, CHUNK);
    let up = match down {
        None => wide,
        Some(down) => {
            let (up, back) = (f.new_block("up", &[]), f.new_block("down", &[]));
            f.br_if(down, back, &[], up, &[]);
            // From the last 16 bytes down to, and not including, the first 16.
            f.switch_to_block(back);
            let first = load(f, V128, x, 0);
            let (top, body, last) = (f.new_block("down_top", &[I64]), f.new_block("down_body", &[]), f.new_block("down_last", &[]));
            let zero = f.iconst(I64, 0);
            f.br(top, &[end]);
            let [i] = f.switch_to(top);
            let more = f.icmp_imm(I64, IntCC::Ne, i, 0);
            f.br_if(more, body, &[], last, &[]);
            f.switch_to_block(body);
            chunk(f, V128, dst, x, i);
            let less = f.binop_imm(Opcode::Sub, I64, i, CHUNK);
            let far = f.icmp_imm(I64, IntCC::Ugt, i, CHUNK);
            let next = f.select(I64, far, less, zero);
            f.br(top, &[next]);
            f.switch_to_block(last);
            store(f, V128, dst, first, 0);
            f.br(done, &[]);
            up
        }
    };
    // From the start up to the last 16 bytes.
    f.switch_to_block(up);
    let rest = if kind == Kind::Fill {
        x
    } else {
        let p = f.ptr_add(x, end);
        load(f, V128, p, 0)
    };
    let (top, body, last) = (f.new_block("up_top", &[I64]), f.new_block("up_body", &[]), f.new_block("up_last", &[]));
    let zero = f.iconst(I64, 0);
    f.br(top, &[zero]);
    let [i] = f.switch_to(top);
    let more = f.icmp(I64, IntCC::Ult, i, end);
    f.br_if(more, body, &[], last, &[]);
    f.switch_to_block(body);
    if kind == Kind::Fill {
        let p = f.ptr_add(dst, i);
        store(f, V128, p, x, 0);
    } else {
        chunk(f, V128, dst, x, i);
    }
    let next = f.binop_imm(Opcode::Add, I64, i, CHUNK);
    f.br(top, &[next]);
    f.switch_to_block(last);
    let p = f.ptr_add(dst, end);
    store(f, V128, p, rest, 0);
    f.br(done, &[]);

    // Up to 15 bytes, one at a time.
    f.switch_to_block(narrow);
    let byte = (kind == Kind::Fill).then(|| f.v128_extract_lane(SimdLane::I8x16, x, 0));
    let (top, body) = (f.new_block("byte_top", &[I64]), f.new_block("byte_body", &[]));
    let zero = f.iconst(I64, 0);
    f.br(top, &[zero]);
    let [i] = f.switch_to(top);
    let more = f.icmp(I64, IntCC::Ult, i, n);
    f.br_if(more, body, &[], done, &[]);
    f.switch_to_block(body);
    let at = match down {
        Some(down) => {
            let left = f.sub(I64, n, i);
            let back = f.binop_imm(Opcode::Sub, I64, left, 1);
            f.select(I64, down, back, i)
        }
        None => i,
    };
    match byte {
        Some(byte) => {
            let p = f.ptr_add(dst, at);
            store(f, I8, p, byte, 0);
        }
        None => chunk(f, I8, dst, x, at),
    }
    let next = f.binop_imm(Opcode::Add, I64, i, 1);
    f.br(top, &[next]);

    f.switch_to_block(done);
    f.ret(&[]);
    func
}

/// One `t` from `src + i` to `dst + i`.
fn chunk(f: &mut Function, t: Type, dst: Value, src: Value, i: Value) {
    let p = f.ptr_add(src, i);
    let x = load(f, t, p, 0);
    let p = f.ptr_add(dst, i);
    store(f, t, p, x, 0);
}
