//! 128-bit division for the GPU backends, as functions in plain IR.

use alloc::vec::Vec;

use obsidian_ir::{Block, Function, InstNode, IntCC, Module, Opcode, Sym, Type, Value};

use crate::math::{free_name, insert};

const T: Type = Type::I128;

/// `m` with its `i128` divisions and remainders as calls to functions added to it, or `None`
/// if it has none. The functions divide a bit at a time; dividing by zero gives some value.
pub fn expand_i128_division(m: &Module) -> Option<Module> {
    let divides = |n: &InstNode| {
        n.ty == T && matches!(n.op, Opcode::DivS | Opcode::DivU | Opcode::RemS | Opcode::RemU | Opcode::DivRemS | Opcode::DivRemU)
    };
    let found = |f: &Function| f.blocks.iter().flat_map(|b| &b.insts).any(|v| divides(&f.insts[v.index()]));
    if !m.functions.iter().any(found) {
        return None;
    }
    let mut m = m.clone();
    // By signedness, and quotient or remainder.
    let mut lib: [[Option<Sym>; 2]; 2] = [[None; 2]; 2];
    for fi in 0..m.functions.len() {
        if !found(&m.functions[fi]) {
            continue;
        }
        for b in 0..m.functions[fi].blocks.len() {
            let old = core::mem::take(&mut m.functions[fi].blocks[b].insts);
            let mut new = Vec::with_capacity(old.len());
            for v in old {
                let node = m.functions[fi].insts[v.index()];
                if !divides(&node) {
                    new.push(v);
                    continue;
                }
                let signed = matches!(node.op, Opcode::DivS | Opcode::RemS | Opcode::DivRemS);
                let both = matches!(node.op, Opcode::DivRemS | Opcode::DivRemU);
                let rem = matches!(node.op, Opcode::RemS | Opcode::RemU);
                let mut y = Value(node.args[1]);
                if node.has_inline_imm1() {
                    let k = InstNode { op: Opcode::Const, ty: T, args: [node.args[1], 0], use_count: 1, ..InstNode::TOMBSTONE };
                    y = insert(&mut m.functions[fi], &mut new, k);
                }
                // A `div_rem`'s remainder is the value right after it.
                for (at, rem) in [(v, rem), (Value(v.0 + 1), true)].into_iter().take(if both { 2 } else { 1 }) {
                    let slot = &mut lib[usize::from(signed)][usize::from(rem)];
                    let sym = match *slot {
                        Some(s) => s,
                        None => {
                            let name = alloc::format!("__obs_{}_{}128", if rem { "rem" } else { "div" }, if signed { "i" } else { "u" });
                            let name = free_name(&m, &name);
                            let s = m.add_function(division(&name, signed, rem));
                            *slot = Some(s);
                            s
                        }
                    };
                    let f = &mut m.functions[fi];
                    let list = f.value_lists.len() as u32;
                    f.value_lists.push(alloc::vec![Value(node.args[0]), y]);
                    let use_count = f.insts[at.index()].use_count;
                    f.insts[at.index()] = InstNode { op: Opcode::Call, ty: T, use_count, args: [sym.0, list], ..InstNode::TOMBSTONE };
                    new.push(at);
                }
            }
            m.functions[fi].blocks[b].insts = new;
        }
    }
    Some(m)
}

/// The function that returns the quotient or the remainder of its arguments.
fn division(name: &str, signed: bool, rem: bool) -> Function {
    let mut f = Function::local(name, &[T, T], &[T]);
    let [x, y] = f.block_params(Block::ENTRY);
    // The magnitudes, and the sign of the result: all ones or 0.
    let (n, d, sign) = if signed {
        let (sx, sy) = (f.binop_imm(Opcode::ShrS, T, x, 127), f.binop_imm(Opcode::ShrS, T, y, 127));
        let (n, d) = (flip(&mut f, x, sx), flip(&mut f, y, sy));
        (n, d, Some(if rem { sx } else { f.xor(T, sx, sy) }))
    } else {
        (x, y, None)
    };
    let (zero, count) = (f.iconst(T, 0), f.iconst(Type::I32, 128));
    let body = f.new_block("bit", &[Type::I32, T, T]);
    let done = f.new_block("done", &[T]);
    f.br(body, &[count, n, zero]);
    // The dividend moves out of `q` from the top, into `r`, as the quotient comes in from below.
    let [i, q, r] = f.switch_to(body);
    let top = f.binop_imm(Opcode::ShrU, T, q, 127);
    let out = f.binop_imm(Opcode::ShrU, T, r, 127);
    let r = f.binop_imm(Opcode::Shl, T, r, 1);
    let r = f.or(T, r, top);
    let q = f.binop_imm(Opcode::Shl, T, q, 1);
    let carry = f.icmp_imm(T, IntCC::Ne, out, 0);
    let fits = f.icmp(T, IntCC::Uge, r, d);
    let take = f.or(Type::I1, carry, fits);
    let q1 = f.binop_imm(Opcode::Or, T, q, 1);
    let r1 = f.sub(T, r, d);
    let q = f.select(T, take, q1, q);
    let r = f.select(T, take, r1, r);
    let i = f.binop_imm(Opcode::Sub, Type::I32, i, 1);
    let more = f.icmp_imm(Type::I32, IntCC::Ne, i, 0);
    f.br_if(more, body, &[i, q, r], done, &[if rem { r } else { q }]);
    let [z] = f.switch_to(done);
    let z = match sign {
        Some(s) => flip(&mut f, z, s),
        None => z,
    };
    f.ret(&[z]);
    f
}

/// `x`, negated if `s` is all ones.
fn flip(f: &mut Function, x: Value, s: Value) -> Value {
    let t = f.xor(T, x, s);
    f.sub(T, t, s)
}
