//! The `.ll` printer. The output is a function of the module alone: unnamed values are
//! numbered in order, metadata is numbered as LLVM numbers it (identical nodes merged,
//! preorder), and floats are written as LLVM's AsmWriter writes them.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write;

use crate::model::*;

/// `module` as `.ll`, after `header` (comment lines, each starting with `;`, or empty).
pub fn write_text(module: &Module, header: &str) -> String {
    let mut p = Printer { m: module.clone(), out: String::new(), slots: BTreeMap::new(), groups: Vec::new() };
    p.module(header);
    p.out
}

struct Printer {
    m: Module,
    out: String,
    slots: BTreeMap<Value, u32>,
    groups: Vec<String>,
}

/// A name as `.ll` writes it after `%` or `@`: bare when it can be, quoted otherwise.
fn quote(s: &str) -> String {
    if s.bytes().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'.' | b'$' | b'-')) {
        String::from(s)
    } else {
        let mut q = String::from("\"");
        for c in s.chars() {
            match c {
                '"' => q.push_str("\\\""),
                '\\' => q.push_str("\\\\"),
                c => q.push(c),
            }
        }
        q.push('"');
        q
    }
}

/// A metadata string: printable ASCII as is; anything else, and `"` and `\`, as `\XX`.
fn md_string(s: &str) -> String {
    let mut b = String::from("\"");
    for c in s.bytes() {
        if c < 0x20 || c >= 0x7f || c == b'"' || c == b'\\' {
            let _ = write!(b, "\\{c:02X}");
        } else {
            b.push(c as char);
        }
    }
    b.push('"');
    b
}

/// A float or double as LLVM's AsmWriter writes it: `%e` form with six digits when that reads
/// back to the same value, otherwise the hex of its value as a double.
pub fn format_float(v: f64) -> String {
    if v.is_finite() {
        let s = format!("{v:.6e}");
        if s.parse::<f64>().ok() == Some(v) {
            // Rust writes `1.000000e0`; C writes `1.000000e+00`.
            let (mant, exp) = s.split_once('e').unwrap();
            let (sign, digits) = match exp.strip_prefix('-') {
                Some(d) => ('-', d),
                None => ('+', exp),
            };
            return format!("{mant}e{sign}{digits:0>2}");
        }
    }
    format!("0x{:016X}", v.to_bits())
}

impl Printer {
    fn module(&mut self, header: &str) {
        for line in header.lines() {
            self.out.push_str(line);
            self.out.push('\n');
        }
        let _ = writeln!(self.out, "target datalayout = \"{}\"", self.m.datalayout);
        let _ = writeln!(self.out, "target triple = \"{}\"", self.m.triple);

        if !self.m.structs.is_empty() {
            self.out.push('\n');
            for s in self.m.structs.clone() {
                if let Type::Struct { name: Some(name), fields, opaque, packed } = self.m.type_of(s).clone() {
                    if opaque {
                        let _ = writeln!(self.out, "%{} = type opaque", quote(&name));
                    } else {
                        let body = self.struct_body(&fields, packed);
                        let _ = writeln!(self.out, "%{} = type {body}", quote(&name));
                    }
                }
            }
        }
        if !self.m.globals.is_empty() {
            self.out.push('\n');
            for g in self.m.globals.clone() {
                self.global(&g);
            }
        }
        for fi in 0..self.m.funcs.len() {
            self.out.push('\n');
            self.function(FuncId(fi as u32));
        }
        if !self.groups.is_empty() {
            self.out.push('\n');
            for (i, g) in self.groups.clone().iter().enumerate() {
                let _ = writeln!(self.out, "attributes #{i} = {{ {g} }}");
            }
        }
        self.metadata();
    }

    fn ty(&self, t: TypeId) -> String {
        match self.m.type_of(t) {
            Type::Void => String::from("void"),
            Type::Int(b) => format!("i{b}"),
            Type::Half => String::from("half"),
            Type::BFloat => String::from("bfloat"),
            Type::Float => String::from("float"),
            Type::Double => String::from("double"),
            Type::Ptr { elem, space: 0 } => format!("{}*", self.ty(*elem)),
            Type::Ptr { elem, space } => format!("{} addrspace({space})*", self.ty(*elem)),
            Type::OpaquePtr(0) => String::from("ptr"),
            Type::OpaquePtr(space) => format!("ptr addrspace({space})"),
            Type::Vector { n, elem } => format!("<{n} x {}>", self.ty(*elem)),
            Type::Array { n, elem } => format!("[{n} x {}]", self.ty(*elem)),
            Type::Struct { name: Some(name), .. } => format!("%{}", quote(name)),
            Type::Struct { name: None, fields, packed, .. } => self.struct_body(fields, *packed),
            Type::Func { ret, params } => {
                let ps: Vec<String> = params.iter().map(|&p| self.ty(p)).collect();
                format!("{} ({})", self.ty(*ret), ps.join(", "))
            }
        }
    }

    fn struct_body(&self, fields: &[TypeId], packed: bool) -> String {
        let inner = if fields.is_empty() {
            String::from("{}")
        } else {
            let fs: Vec<String> = fields.iter().map(|&f| self.ty(f)).collect();
            format!("{{ {} }}", fs.join(", "))
        };
        if packed { format!("<{inner}>") } else { inner }
    }

    fn global(&mut self, g: &Global) {
        let link = if g.internal { "internal " } else { "" };
        let space = if g.space != 0 { format!("addrspace({}) ", g.space) } else { String::new() };
        let kind = if g.constant { "constant" } else { "global" };
        let init = g.init.map_or(String::new(), |c| format!(" {}", self.constant(c)));
        let _ = writeln!(self.out, "@{} = {link}{space}{kind} {}{init}, align {}", quote(&g.name), self.ty(g.elem), g.align);
    }

    fn attr_group(&mut self, f: &Function) -> String {
        if f.attrs.is_empty() {
            return String::new();
        }
        let mut parts: Vec<&str> = f.attrs.iter().map(|a| a.name()).collect();
        parts.sort_unstable(); // LLVM writes attributes in order of kind, which is by name
        parts.dedup();
        let key = parts.join(" ");
        let n = match self.groups.iter().position(|g| *g == key) {
            Some(n) => n,
            None => {
                self.groups.push(key);
                self.groups.len() - 1
            }
        };
        format!(" #{n}")
    }

    fn function(&mut self, fid: FuncId) {
        let f = self.m.func(fid).clone();
        self.number(&f);
        let params: Vec<String> = f
            .params
            .iter()
            .enumerate()
            .map(|(i, p)| {
                if f.is_declaration() {
                    self.ty(p.ty)
                } else {
                    format!("{} {}", self.ty(p.ty), self.local_ref(&f, Value::Param(i as u32)))
                }
            })
            .collect();
        let attrs = self.attr_group(&f);
        let head = format!("{} @{}({}){attrs}", self.ty(f.ret), quote(&f.name), params.join(", "));
        if f.is_declaration() {
            let _ = writeln!(self.out, "declare {head}");
            return;
        }
        let _ = writeln!(self.out, "define {head} {{");
        for (i, b) in f.blocks.iter().enumerate() {
            if i > 0 {
                self.out.push('\n');
            }
            let _ = writeln!(self.out, "{}:", quote(&b.name));
            for &id in &b.insts {
                let s = self.inst(fid, &f, id);
                let _ = writeln!(self.out, "  {s}");
            }
        }
        self.out.push_str("}\n");
    }

    /// Numbers `f`'s unnamed parameters and results in order, as LLVM numbers them.
    fn number(&mut self, f: &Function) {
        self.slots.clear();
        let mut n = 0;
        for (i, p) in f.params.iter().enumerate() {
            if p.name.is_none() {
                self.slots.insert(Value::Param(i as u32), n);
                n += 1;
            }
        }
        for b in &f.blocks {
            for &id in &b.insts {
                let inst = f.inst(id);
                if inst.name.is_none() && !self.m.is_void(inst.ty) {
                    self.slots.insert(Value::Inst(id), n);
                    n += 1;
                }
            }
        }
    }

    fn local_ref(&self, f: &Function, v: Value) -> String {
        let name = match v {
            Value::Param(i) => f.params[i as usize].name.as_deref(),
            Value::Inst(id) => f.inst(id).name.as_deref(),
            _ => None,
        };
        match name {
            Some(n) => format!("%{}", quote(n)),
            None => format!("%{}", self.slots.get(&v).copied().unwrap_or(u32::MAX)),
        }
    }

    /// A value as an operand, without its type: `%x`, `%3`, `@g`, `42`.
    fn val(&self, f: Option<&Function>, v: Value) -> String {
        match v {
            Value::Global(g) => format!("@{}", quote(&self.m.globals[g.0 as usize].name)),
            Value::Func(id) => format!("@{}", quote(&self.m.func(id).name)),
            Value::Const(c) => self.constant(c),
            Value::Param(_) | Value::Inst(_) => self.local_ref(f.expect("a local value outside a function"), v),
        }
    }

    fn typed(&mut self, fid: Option<FuncId>, f: Option<&Function>, v: Value) -> String {
        let t = self.m.value_type(fid, v);
        format!("{} {}", self.ty(t), self.val(f, v))
    }

    fn inst(&mut self, fid: FuncId, f: &Function, id: InstId) -> String {
        let inst = f.inst(id).clone();
        let fo = Some(f);
        let fi = Some(fid);
        let res = if self.m.is_void(inst.ty) { String::new() } else { format!("{} = ", self.local_ref(f, Value::Inst(id))) };
        let fast = if inst.fast { "fast " } else { "" };
        let op = inst.op;
        if op.is_binary() {
            let t = self.m.value_type(fi, inst.ops[0]);
            return format!("{res}{} {fast}{} {}, {}", op.name(), self.ty(t), self.val(fo, inst.ops[0]), self.val(fo, inst.ops[1]));
        }
        if op.is_cast() {
            return format!("{res}{} {} to {}", op.name(), self.typed(fi, fo, inst.ops[0]), self.ty(inst.ty));
        }
        match op {
            Op::FNeg => format!("{res}fneg {fast}{}", self.typed(fi, fo, inst.ops[0])),
            Op::ICmp => format!(
                "{res}icmp {} {}, {}",
                inst.pred.map_or("?", |p| p.name()),
                self.typed(fi, fo, inst.ops[0]),
                self.val(fo, inst.ops[1])
            ),
            Op::FCmp => format!(
                "{res}fcmp {fast}{} {}, {}",
                inst.pred.map_or("?", |p| p.name()),
                self.typed(fi, fo, inst.ops[0]),
                self.val(fo, inst.ops[1])
            ),
            Op::Select => format!(
                "{res}select {}, {}, {}",
                self.typed(fi, fo, inst.ops[0]),
                self.typed(fi, fo, inst.ops[1]),
                self.typed(fi, fo, inst.ops[2])
            ),
            Op::Alloca => format!("{res}alloca {}, align {}", self.ty(inst.elem.unwrap()), inst.align),
            Op::Load => format!("{res}load {}, {}, align {}", self.ty(inst.ty), self.typed(fi, fo, inst.ops[0]), inst.align),
            Op::Store => format!("store {}, {}, align {}", self.typed(fi, fo, inst.ops[0]), self.typed(fi, fo, inst.ops[1]), inst.align),
            Op::Gep => {
                let mut parts = alloc::vec![self.ty(inst.elem.unwrap())];
                for &v in &inst.ops {
                    parts.push(self.typed(fi, fo, v));
                }
                let inb = if inst.inbounds { "inbounds " } else { "" };
                format!("{res}getelementptr {inb}{}", parts.join(", "))
            }
            Op::ExtractElement => format!("{res}extractelement {}, {}", self.typed(fi, fo, inst.ops[0]), self.typed(fi, fo, inst.ops[1])),
            Op::InsertElement => format!(
                "{res}insertelement {}, {}, {}",
                self.typed(fi, fo, inst.ops[0]),
                self.typed(fi, fo, inst.ops[1]),
                self.typed(fi, fo, inst.ops[2])
            ),
            Op::ShuffleVector => {
                let mask: Vec<String> = inst
                    .indices
                    .iter()
                    .map(|&m| if m < 0 { String::from("i32 undef") } else { format!("i32 {m}") })
                    .collect();
                format!(
                    "{res}shufflevector {}, {}, <{} x i32> <{}>",
                    self.typed(fi, fo, inst.ops[0]),
                    self.typed(fi, fo, inst.ops[1]),
                    mask.len(),
                    mask.join(", ")
                )
            }
            Op::ExtractValue => format!("{res}extractvalue {}, {}", self.typed(fi, fo, inst.ops[0]), ints(&inst.indices)),
            Op::InsertValue => format!(
                "{res}insertvalue {}, {}, {}",
                self.typed(fi, fo, inst.ops[0]),
                self.typed(fi, fo, inst.ops[1]),
                ints(&inst.indices)
            ),
            Op::Call => {
                if let Some(callee) = inst.callee {
                    let args: Vec<String> = inst.ops.iter().map(|&a| self.typed(fi, fo, a)).collect();
                    let ret = self.m.func(callee).ret;
                    format!("{res}call {fast}{} @{}({})", self.ty(ret), quote(&self.m.func(callee).name), args.join(", "))
                } else {
                    let callee_val = self.val(fo, inst.ops[0]);
                    let args: Vec<String> = inst.ops[1..].iter().map(|&a| self.typed(fi, fo, a)).collect();
                    let ret = inst.ty;
                    format!("{res}call {fast}{} {callee_val}({})", self.ty(ret), args.join(", "))
                }
            }
            Op::Phi => {
                let inc: Vec<String> = inst
                    .ops
                    .iter()
                    .zip(&inst.blocks)
                    .map(|(&v, b)| format!("[ {}, %{} ]", self.val(fo, v), quote(&f.blocks[b.0 as usize].name)))
                    .collect();
                format!("{res}phi {} {}", self.ty(inst.ty), inc.join(", "))
            }
            Op::Br => format!("br label %{}", quote(&f.blocks[inst.blocks[0].0 as usize].name)),
            Op::CondBr => format!(
                "br {}, label %{}, label %{}",
                self.typed(fi, fo, inst.ops[0]),
                quote(&f.blocks[inst.blocks[0].0 as usize].name),
                quote(&f.blocks[inst.blocks[1].0 as usize].name)
            ),
            Op::Switch => {
                let mut cases = String::new();
                for (i, &c) in inst.ops[1..].iter().enumerate() {
                    let _ = write!(
                        cases,
                        "\n    {}, label %{}",
                        self.typed(fi, fo, c),
                        quote(&f.blocks[inst.blocks[i + 1].0 as usize].name)
                    );
                }
                format!(
                    "switch {}, label %{} [{cases}\n  ]",
                    self.typed(fi, fo, inst.ops[0]),
                    quote(&f.blocks[inst.blocks[0].0 as usize].name)
                )
            }
            Op::Ret => match inst.ops.first() {
                None => String::from("ret void"),
                Some(&v) => format!("ret {}", self.typed(fi, fo, v)),
            },
            Op::Unreachable => String::from("unreachable"),
            _ => String::from("; ?"),
        }
    }

    fn constant(&self, c: ConstId) -> String {
        let k = self.m.const_of(c);
        match &k.kind {
            ConstKind::Undef => String::from("undef"),
            ConstKind::Zero => match self.m.type_of(k.ty) {
                Type::Int(_) => String::from("0"),
                Type::Half => String::from("0xH0000"),
                Type::BFloat => String::from("0xR0000"),
                Type::Float | Type::Double => format_float(0.0),
                Type::Ptr { .. } | Type::OpaquePtr(_) => String::from("null"),
                _ => String::from("zeroinitializer"),
            },
            ConstKind::Int(v) => {
                if matches!(self.m.type_of(k.ty), Type::Int(1)) {
                    String::from(if *v != 0 { "true" } else { "false" })
                } else {
                    format!("{}", self.m.const_signed(c))
                }
            }
            ConstKind::Float(bits) => match self.m.type_of(k.ty) {
                Type::Half => format!("0xH{bits:04X}"),
                Type::BFloat => format!("0xR{bits:04X}"),
                Type::Float => format_float(f64::from(f32::from_bits(*bits as u32))),
                _ => format_float(f64::from_bits(*bits)),
            },
            ConstKind::Aggregate(elems) => {
                let es: Vec<String> = elems
                    .iter()
                    .map(|&e| format!("{} {}", self.ty(self.m.const_of(e).ty), self.constant(e)))
                    .collect();
                match self.m.type_of(k.ty) {
                    Type::Vector { .. } => format!("<{}>", es.join(", ")),
                    Type::Struct { packed: true, .. } => format!("<{{ {} }}>", es.join(", ")),
                    Type::Struct { .. } => format!("{{ {} }}", es.join(", ")),
                    _ => format!("[{}]", es.join(", ")),
                }
            }
            ConstKind::GlobalAddr { global, offset } => {
                let g = &self.m.globals[global.0 as usize];
                let elem_s = self.ty(g.elem);
                let ptr_s = if self.m.opaque_pointers {
                    if g.space == 0 { String::from("ptr") } else { format!("ptr addrspace({})", g.space) }
                } else if g.space == 0 {
                    format!("{elem_s}*")
                } else {
                    format!("{elem_s} addrspace({})*", g.space)
                };
                format!("getelementptr inbounds ({elem_s}, {ptr_s} @{}, i64 0, i64 {offset})", quote(&g.name))
            }
            ConstKind::FuncAddr(fid) => {
                let f = &self.m.funcs[fid.0 as usize];
                if self.m.opaque_pointers {
                    format!("@{}", quote(&f.name))
                } else {
                    let ps: Vec<String> = f.params.iter().map(|p| self.ty(p.ty)).collect();
                    let sig = format!("{} ({})*", self.ty(f.ret), ps.join(", "));
                    format!("bitcast ({sig} @{} to {})", quote(&f.name), self.ty(k.ty))
                }
            }
        }
    }

    fn metadata(&mut self) {
        let named = self.m.named_md.clone();
        // Preorder numbering with structural uniquing, as LLVM numbers it.
        let mut nodes: Vec<&MdNode> = Vec::new();
        let mut num: BTreeMap<&MdNode, usize> = BTreeMap::new();
        fn visit<'a>(n: &'a MdNode, nodes: &mut Vec<&'a MdNode>, num: &mut BTreeMap<&'a MdNode, usize>) {
            if num.contains_key(n) {
                return;
            }
            num.insert(n, nodes.len());
            nodes.push(n);
            for op in &n.ops {
                if let Md::Node(c) = op {
                    visit(c, nodes, num);
                }
            }
        }
        for nm in &named {
            for n in &nm.nodes {
                visit(n, &mut nodes, &mut num);
            }
        }
        self.out.push('\n');
        for nm in &named {
            let refs: Vec<String> = nm.nodes.iter().map(|n| format!("!{}", num[n])).collect();
            let _ = writeln!(self.out, "!{} = !{{{}}}", nm.name, refs.join(", "));
        }
        self.out.push('\n');
        for (i, n) in nodes.iter().enumerate() {
            let ops: Vec<String> = n
                .ops
                .iter()
                .map(|op| match op {
                    Md::Str(s) => format!("!{}", md_string(s)),
                    Md::Val(v) => self.typed(None, None, *v),
                    Md::Node(c) => format!("!{}", num[c]),
                })
                .collect();
            let _ = writeln!(self.out, "!{i} = !{{{}}}", ops.join(", "));
        }
    }
}

fn ints(v: &[i32]) -> String {
    let parts: Vec<String> = v.iter().map(|x| format!("{x}")).collect();
    parts.join(", ")
}
