//! The `ir::Function` SSA arena container and instruction emission API.

use alloc::string::String;
use alloc::vec::Vec;
use crate::meta::{ArgExt, BranchHint, FnAttrs, InlineAttr, OptAttr, ParamAttr, SourceLoc};
use crate::node::{
    AsmOperand, Block, BlockData, BrIfTarget, BrTableData, CallUnwindTarget, InlineAsmData,
    InstFlags, InstNode, Sym, Value,
};
use crate::opcode::{AtomicRmwOp, IntCC, LoadExtKind, MemOrder, Opcode, TrapReason};
use crate::types::{CallConv, Linkage, SimdLane, Type};

/// An SSA function in `obsidian-ir` (`export fn @name(...)` or `local fn @name(...)`).
#[derive(Clone, Debug, PartialEq)]
pub struct Function {
    /// Function symbol name (without `@`).
    pub name: String,
    /// Symbol linkage (`Export` or `Local`).
    pub linkage: Linkage,
    /// Calling convention (`Fast`, `C`, `Cold`, `Preserve`).
    pub call_conv: CallConv,
    /// Function-level attributes (`inline(...)`, `cold`, `noreturn`, `align`, `section`).
    pub attrs: FnAttrs,
    /// Parameter types (`%p0: ty0, %p1: ty1, ...`).
    pub param_types: Vec<Type>,
    /// Return types (`-> ty0` or `-> (ty0, ty1)`).
    pub return_types: Vec<Type>,
    /// Flat array of 16-byte instruction nodes (`Value(i)` indexes `insts[i]`).
    pub insts: Vec<InstNode>,
    /// Basic blocks (`Block(0)` is always `entry`).
    pub blocks: Vec<BlockData>,
    /// Currently selected basic block for appending instructions.
    pub current_block: Block,
    /// 64-bit constant pool (for constants that do not fit in a signed 32-bit inline immediate).
    pub const_pool: Vec<u64>,
    /// Variable-length `Value` argument lists (used by `br`, `ret`, and `call`).
    pub value_lists: Vec<Vec<Value>>,
    /// Conditional branch target records (indexed by `BrIf` `args[1]`).
    pub br_if_targets: Vec<BrIfTarget>,
    /// Multi-way jump/switch tables (indexed by `BrTable` `args[1]`).
    pub br_tables: Vec<BrTableData>,
    /// Unwinding call target records (indexed by `CallUnwind` `args[1]`).
    pub call_unwinds: Vec<CallUnwindTarget>,
    /// Inline assembly payloads (indexed by `InlineAsm` `args[0]`).
    pub inline_asms: Vec<InlineAsmData>,
    /// Optional parallel array of debug source locations (`locs[i]` corresponds to `insts[i]`).
    pub locs: Vec<SourceLoc>,
    /// Active source location automatically attached to newly emitted instructions when set.
    pub active_loc: SourceLoc,
    /// Optional per-call-site parameter ABI attributes (`(call_inst_val, param_attrs)`).
    pub call_param_attrs: Vec<(Value, Vec<ParamAttr>)>,
    /// Third operands too large for `aux16` (`InstNode::AUX_WIDE_BASE` and
    /// up), each once: `aux16 = 0x8000 + slot`.
    pub wide_aux: Vec<u32>,
    /// `wide_aux` by value, to reuse a slot.
    pub wide_aux_slots: alloc::collections::BTreeMap<u32, u16>,
}

impl Function {
    /// Creates a new function with the given `linkage`, parameter types, and return types.
    ///
    /// Automatically creates and selects the `entry` block (`Block(0)`) and populates
    /// its incoming parameter `Value`s (`0..param_types.len()`).
    pub fn new(
        name: &str,
        linkage: Linkage,
        params: &[Type],
        returns: &[Type],
    ) -> Self {
        let mut func = Self {
            name: String::from(name),
            linkage,
            call_conv: CallConv::Fast,
            attrs: FnAttrs::default(),
            param_types: params.to_vec(),
            return_types: returns.to_vec(),
            insts: Vec::with_capacity(32),
            blocks: Vec::with_capacity(4),
            current_block: Block::ENTRY,
            const_pool: Vec::new(),
            value_lists: Vec::new(),
            br_if_targets: Vec::new(),
            br_tables: Vec::new(),
            call_unwinds: Vec::new(),
            inline_asms: Vec::new(),
            locs: Vec::new(),
            active_loc: SourceLoc::NONE,
            call_param_attrs: Vec::new(),
            wide_aux: Vec::new(),
            wide_aux_slots: alloc::collections::BTreeMap::new(),
        };

        let entry = func.new_block("entry", params);
        debug_assert_eq!(entry, Block::ENTRY);
        func.current_block = Block::ENTRY;
        func
    }

    /// The third operand `node` (an instruction of this function) keeps in
    /// `aux16`. For a node without one (`InstNode::has_aux_value` is false,
    /// such as a constant-length `mem.copy`) this is just the raw field.
    #[inline]
    pub fn aux_value(&self, node: &InstNode) -> Value {
        let raw = node.aux16 as u16 as u32;
        if raw < InstNode::AUX_WIDE_BASE || !node.has_aux_value() {
            Value(raw)
        } else {
            Value(self.wide_aux[(raw - InstNode::AUX_WIDE_BASE) as usize])
        }
    }

    /// `aux_value`, or `None` if `aux16` names a `wide_aux` slot that
    /// doesn't exist (for the verifier).
    pub fn try_aux_value(&self, node: &InstNode) -> Option<Value> {
        let raw = node.aux16 as u16 as u32;
        if raw < InstNode::AUX_WIDE_BASE || !node.has_aux_value() {
            Some(Value(raw))
        } else {
            self.wide_aux.get((raw - InstNode::AUX_WIDE_BASE) as usize).map(|&v| Value(v))
        }
    }

    /// `v` encoded for an `aux16` third operand in this function: the value
    /// itself below `0x8000`, else a `wide_aux` slot (shared by every use of
    /// `v`, so equal `aux16`s still mean equal values).
    #[track_caller]
    pub fn encode_aux(&mut self, v: Value) -> i16 {
        if v.0 < InstNode::AUX_WIDE_BASE {
            return v.0 as u16 as i16;
        }
        let slot = match self.wide_aux_slots.get(&v.0) {
            Some(&slot) => slot,
            None => {
                let slot = self.wide_aux.len();
                assert!(
                    slot < InstNode::AUX_WIDE_BASE as usize,
                    "obsidian: `{}` uses more than 32768 distinct values past %32767 as third operands",
                    self.name
                );
                self.wide_aux.push(v.0);
                self.wide_aux_slots.insert(v.0, slot as u16);
                slot as u16
            }
        };
        (InstNode::AUX_WIDE_BASE as u16 + slot) as i16
    }

    /// Creates an `export fn @name(params...) -> returns...` function.
    #[inline]
    pub fn export(name: &str, params: &[Type], returns: &[Type]) -> Self {
        Self::new(name, Linkage::Export, params, returns)
    }

    /// Creates a `local fn @name(params...) -> returns...` function.
    #[inline]
    pub fn local(name: &str, params: &[Type], returns: &[Type]) -> Self {
        Self::new(name, Linkage::Local, params, returns)
    }

    /// Returns the `entry` basic block (`Block(0)`).
    #[inline]
    pub const fn entry_block(&self) -> Block {
        Block::ENTRY
    }

    /// Returns the function's entry parameter `Value`s as a fixed-size array for ergonomic destructuring:
    /// `let [v_self, v_offset] = f.params();`
    #[inline]
    pub fn params<const N: usize>(&self) -> [Value; N] {
        self.block_params(Block::ENTRY)
    }

    /// Returns the slice of parameter `Value`s for `block`.
    #[inline]
    pub fn block_param_slice(&self, block: Block) -> &[Value] {
        &self.blocks[block.index()].params
    }

    /// Returns the parameter `Value`s of `block` as a fixed-size array `[Value; N]`.
    #[inline]
    pub fn block_params<const N: usize>(&self, block: Block) -> [Value; N] {
        let slice = &self.blocks[block.index()].params;
        assert_eq!(
            slice.len(),
            N,
            "block `{}` has {} parameters, but {} were requested",
            self.blocks[block.index()].name,
            slice.len(),
            N
        );
        let mut out = [Value::NONE; N];
        let mut i = 0;
        while i < N {
            out[i] = slice[i];
            i += 1;
        }
        out
    }

    /// Creates a new basic block with the given label and parameter types.
    pub fn new_block(&mut self, name: &str, param_types: &[Type]) -> Block {
        let block_id = Block(self.blocks.len() as u32);
        let mut params = Vec::with_capacity(param_types.len());
        for (idx, &ty) in param_types.iter().enumerate() {
            let val = Value(self.insts.len() as u32);
            self.insts.push(InstNode {
                op: Opcode::BlockParam,
                ty,
                subop: 0,
                flags: 0,
                use_count: 0,
                aux16: idx as i16,
                args: [block_id.0, idx as u32],
            });
            if !self.locs.is_empty() || self.active_loc.is_present() {
                self.locs.resize(self.insts.len(), SourceLoc::NONE);
            }
            params.push(val);
        }
        self.blocks.push(BlockData {
            name: String::from(name),
            params,
            insts: Vec::new(),
            unroll_hint: 0,
        });
        block_id
    }

    /// Switches the active insertion point to `block` and returns its `[Value; N]` block parameters:
    /// `let [v_i, v_sum] = f.switch_to(loop_bb);`
    #[inline]
    pub fn switch_to<const N: usize>(&mut self, block: Block) -> [Value; N] {
        self.current_block = block;
        self.block_params(block)
    }

    /// Switches the active insertion point to a parameterless `block`.
    #[inline]
    pub fn switch_to_block(&mut self, block: Block) {
        self.current_block = block;
    }

    // =========================================================================
    // Metadata & Attribute Setters
    // =========================================================================

    #[inline]
    pub fn set_call_conv(&mut self, cc: CallConv) {
        self.call_conv = cc;
    }

    #[inline]
    pub fn set_inline(&mut self, inline: InlineAttr) {
        self.attrs.inline = inline;
    }

    #[inline]
    pub fn set_opt_attr(&mut self, opt: OptAttr) {
        self.attrs.opt = opt;
    }

    #[inline]
    pub fn set_visibility(&mut self, visibility: crate::types::Visibility) {
        self.attrs.visibility = visibility;
    }

    #[inline]
    pub fn set_cold(&mut self, cold: bool) {
        self.attrs.cold = cold;
    }

    #[inline]
    pub fn set_noreturn(&mut self, noreturn: bool) {
        self.attrs.noreturn = noreturn;
    }

    #[inline]
    pub fn set_no_prologue(&mut self, no_prologue: bool) {
        self.attrs.no_prologue = no_prologue;
    }

    #[inline]
    pub fn set_align(&mut self, align_bytes: u16) {
        self.attrs.align = align_bytes;
    }

    #[inline]
    pub fn set_section(&mut self, section: &str) {
        self.attrs.section = Some(String::from(section));
    }

    #[inline]
    pub fn set_source_loc(&mut self, loc: SourceLoc) {
        self.active_loc = loc;
    }

    /// Marks parameter `param_idx` as passed by value on the call stack (`byval(size, align)`).
    pub fn set_param_byval(&mut self, param_idx: usize, size: u32, align: u16) {
        if self.attrs.param_attrs.len() <= param_idx {
            self.attrs.param_attrs.resize(param_idx + 1, ParamAttr::NONE);
        }
        self.attrs.param_attrs[param_idx].byval_size = size;
        self.attrs.param_attrs[param_idx].byval_align = align;
    }

    /// Sets the narrow integer sign/zero extension attribute (`ArgExt`) on parameter `param_idx`.
    pub fn set_param_ext(&mut self, param_idx: usize, ext: ArgExt) {
        if self.attrs.param_attrs.len() <= param_idx {
            self.attrs.param_attrs.resize(param_idx + 1, ParamAttr::NONE);
        }
        self.attrs.param_attrs[param_idx].ext = ext;
    }

    /// Sets the narrow integer return sign/zero extension attribute (`ArgExt`) on this function.
    #[inline]
    pub fn set_ret_ext(&mut self, ext: ArgExt) {
        self.attrs.ret_ext = ext;
    }

    /// Returns the [`ParamAttr`] for parameter `param_idx` (`ParamAttr::NONE` if unset).
    #[inline]
    pub fn param_attr(&self, param_idx: usize) -> ParamAttr {
        self.attrs
            .param_attrs
            .get(param_idx)
            .copied()
            .unwrap_or(ParamAttr::NONE)
    }

    /// Attaches per-parameter ABI attributes (`byval(size, align)`, `zext`, `sext`) to a `Call` or `CallIndirect` instruction.
    pub fn set_call_param_attrs(&mut self, call_val: Value, attrs: &[ParamAttr]) {
        if let Some((_, existing)) = self
            .call_param_attrs
            .iter_mut()
            .find(|(v, _)| *v == call_val)
        {
            *existing = attrs.to_vec();
        } else {
            self.call_param_attrs.push((call_val, attrs.to_vec()));
        }
    }

    /// Returns the per-parameter ABI attributes attached to a `Call` or `CallIndirect` instruction (`&[]` if none).
    #[inline]
    pub fn call_param_attrs(&self, call_val: Value) -> &[ParamAttr] {
        self.call_param_attrs
            .iter()
            .find(|(v, _)| *v == call_val)
            .map(|(_, a)| a.as_slice())
            .unwrap_or(&[])
    }

    /// Returns all secondary `Opcode::ResultProj` values produced by `inst_val` (`1..N`).
    pub fn extra_result_values(&self, inst_val: Value) -> Vec<Value> {
        let idx = inst_val.index();
        let Some(node) = self.insts.get(idx) else {
            return Vec::new();
        };
        if !node.has_second_result() {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut k = idx + 1;
        while k < self.insts.len()
            && self.insts[k].op == Opcode::ResultProj
            && self.insts[k].args[0] == inst_val.0
        {
            out.push(Value(k as u32));
            k += 1;
        }
        out
    }

    // =========================================================================
    // Value Inspection & Internal Arena Helpers
    // =========================================================================

    #[inline]
    pub fn value_type(&self, val: Value) -> Type {
        self.insts[val.index()].ty
    }

    #[inline]
    pub fn value_opcode(&self, val: Value) -> Opcode {
        self.insts[val.index()].op
    }

    #[inline]
    pub fn use_count(&self, val: Value) -> u16 {
        self.insts[val.index()].use_count
    }

    /// If `val` is a `Const` instruction, returns its 64-bit constant bit-pattern.
    #[inline]
    pub fn const_bits(&self, val: Value) -> Option<u64> {
        let node = self.insts.get(val.index())?;
        if node.op != Opcode::Const {
            return None;
        }
        if (node.flags & InstFlags::CONST_POOL64) != 0 {
            self.const_pool.get(node.args[0] as usize).copied()
        } else if matches!(node.ty, Type::F32 | Type::F16) {
            Some(node.args[0] as u64)
        } else {
            Some((node.args[0] as i32 as i64) as u64)
        }
    }

    /// Decodes a 128-bit constant bit-pattern (`Type::I128`) if `val` is an `Opcode::Const`.
    pub fn const_bits_i128(&self, val: Value) -> Option<u128> {
        let node = self.insts.get(val.index())?;
        if node.op != Opcode::Const {
            return None;
        }
        if node.ty == Type::I128 {
            if (node.flags & InstFlags::CONST_POOL64) != 0 {
                let idx = node.args[0] as usize;
                let lo = *self.const_pool.get(idx)? as u128;
                let hi = *self.const_pool.get(idx + 1)? as u128;
                Some(lo | (hi << 64))
            } else {
                Some((node.args[0] as i32 as i128) as u128)
            }
        } else {
            self.const_bits(val).map(|b| b as u128)
        }
    }

    #[inline]
    fn bump_use(&mut self, val: Value) {
        if let Some(node) = self.insts.get_mut(val.index()) {
            node.use_count = node.use_count.saturating_add(1);
        }
    }

    fn push_node(&mut self, node: InstNode) -> Value {
        let val = Value(self.insts.len() as u32);
        self.insts.push(node);
        if !self.locs.is_empty() || self.active_loc.is_present() {
            self.locs.resize(self.insts.len() - 1, SourceLoc::NONE);
            self.locs.push(self.active_loc);
        }
        self.blocks[self.current_block.index()].insts.push(val);
        val
    }

    fn push_two_result_node(&mut self, mut primary: InstNode, second_ty: Type) -> (Value, Value) {
        primary.flags |= InstFlags::HAS_SECOND_RESULT;
        let v0 = self.push_node(primary);
        // Secondary `ResultProj` lives at `Value(v0.0 + 1)` in `insts` (not pushed separately to block.insts
        // because printing/lowering `v0` handles both results together).
        let v1 = Value(self.insts.len() as u32);
        self.insts.push(InstNode {
            op: Opcode::ResultProj,
            ty: second_ty,
            subop: 1,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [v0.0, 1],
        });
        if !self.locs.is_empty() {
            self.locs.push(self.active_loc);
        }
        (v0, v1)
    }

    fn push_multi_result_node(&mut self, mut primary: InstNode, extra_tys: &[Type]) -> Vec<Value> {
        if !extra_tys.is_empty() {
            primary.flags |= InstFlags::HAS_SECOND_RESULT;
        }
        let v0 = self.push_node(primary);
        let mut out = Vec::with_capacity(1 + extra_tys.len());
        out.push(v0);
        for (i, &ty) in extra_tys.iter().enumerate() {
            let k = (i + 1) as u32;
            let vk = Value(self.insts.len() as u32);
            self.insts.push(InstNode {
                op: Opcode::ResultProj,
                ty,
                subop: k as u8,
                flags: 0,
                use_count: 0,
                aux16: 0,
                args: [v0.0, k],
            });
            if !self.locs.is_empty() {
                self.locs.push(self.active_loc);
            }
            out.push(vk);
        }
        out
    }

    fn alloc_value_list(&mut self, vals: &[Value]) -> u32 {
        for &v in vals {
            self.bump_use(v);
        }
        let idx = self.value_lists.len() as u32;
        self.value_lists.push(vals.to_vec());
        idx
    }

    // =========================================================================
    // 1. Constants, Symbols, Pointers & Stack Slots
    // =========================================================================

    /// Emits `<ty>.const <bits>` (using an inline 32-bit immediate when possible).
    pub fn iconst(&mut self, ty: Type, val: i64) -> Value {
        if val >= (i32::MIN as i64) && val <= (i32::MAX as i64) {
            self.push_node(InstNode {
                op: Opcode::Const,
                ty,
                subop: 0,
                flags: 0,
                use_count: 0,
                aux16: 0,
                args: [(val as i32) as u32, 0],
            })
        } else {
            let pool_idx = self.const_pool.len() as u32;
            self.const_pool.push(val as u64);
            self.push_node(InstNode {
                op: Opcode::Const,
                ty,
                subop: 0,
                flags: InstFlags::CONST_POOL64,
                use_count: 0,
                aux16: 0,
                args: [pool_idx, 0],
            })
        }
    }

    #[inline]
    pub fn i1_const(&mut self, val: bool) -> Value {
        self.iconst(Type::I1, i64::from(val))
    }

    #[inline]
    pub fn i8_const(&mut self, val: i8) -> Value {
        self.iconst(Type::I8, val as i64)
    }

    #[inline]
    pub fn i16_const(&mut self, val: i16) -> Value {
        self.iconst(Type::I16, val as i64)
    }

    #[inline]
    pub fn i32_const(&mut self, val: i32) -> Value {
        self.iconst(Type::I32, val as i64)
    }

    #[inline]
    pub fn i64_const(&mut self, val: i64) -> Value {
        self.iconst(Type::I64, val)
    }

    /// Emits `i128.const <val>` (inline signed 32-bit when possible, else 2x`u64` in `const_pool`).
    pub fn i128_const(&mut self, val: i128) -> Value {
        if val >= (i32::MIN as i128) && val <= (i32::MAX as i128) {
            self.push_node(InstNode {
                op: Opcode::Const,
                ty: Type::I128,
                subop: 0,
                flags: 0,
                use_count: 0,
                aux16: 0,
                args: [(val as i32) as u32, 0],
            })
        } else {
            let bits = val as u128;
            let pool_idx = self.const_pool.len() as u32;
            self.const_pool.push(bits as u64);
            self.const_pool.push((bits >> 64) as u64);
            self.push_node(InstNode {
                op: Opcode::Const,
                ty: Type::I128,
                subop: 0,
                flags: InstFlags::CONST_POOL64,
                use_count: 0,
                aux16: 0,
                args: [pool_idx, 0],
            })
        }
    }

    #[inline]
    pub fn i128_add(&mut self, a: Value, b: Value) -> Value {
        self.add(Type::I128, a, b)
    }

    #[inline]
    pub fn i128_sub(&mut self, a: Value, b: Value) -> Value {
        self.sub(Type::I128, a, b)
    }

    #[inline]
    pub fn i128_mul(&mut self, a: Value, b: Value) -> Value {
        self.mul(Type::I128, a, b)
    }

    #[inline]
    pub fn i128_and(&mut self, a: Value, b: Value) -> Value {
        self.and(Type::I128, a, b)
    }

    #[inline]
    pub fn i128_or(&mut self, a: Value, b: Value) -> Value {
        self.or(Type::I128, a, b)
    }

    #[inline]
    pub fn i128_xor(&mut self, a: Value, b: Value) -> Value {
        self.xor(Type::I128, a, b)
    }

    #[inline]
    pub fn i128_shl(&mut self, a: Value, b: Value) -> Value {
        self.shl(Type::I128, a, b)
    }

    #[inline]
    pub fn i128_shr_u(&mut self, a: Value, b: Value) -> Value {
        self.shr_u(Type::I128, a, b)
    }

    #[inline]
    pub fn i128_shr_s(&mut self, a: Value, b: Value) -> Value {
        self.shr_s(Type::I128, a, b)
    }

    #[inline]
    pub fn i128_cmp(&mut self, cc: IntCC, a: Value, b: Value) -> Value {
        self.icmp(Type::I128, cc, a, b)
    }

    #[inline]
    pub fn i128_load(&mut self, ptr: Value, offset: i16) -> Value {
        self.load(Type::I128, ptr, offset)
    }

    #[inline]
    pub fn i128_store(&mut self, ptr: Value, val: Value, offset: i16) {
        self.store(Type::I128, ptr, val, offset)
    }

    #[inline]
    pub fn i128_select(&mut self, cond: Value, then_val: Value, else_val: Value) -> Value {
        self.select(Type::I128, cond, then_val, else_val)
    }

    #[inline]
    pub fn ptr_const(&mut self, addr: u64) -> Value {
        self.iconst(Type::Ptr, addr as i64)
    }

    #[inline]
    pub fn f32_const(&mut self, val: f32) -> Value {
        self.push_node(InstNode {
            op: Opcode::Const,
            ty: Type::F32,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [val.to_bits(), 0],
        })
    }

    /// Emits an `f16.const` from its IEEE-754 binary16 bit pattern.
    #[inline]
    pub fn f16_const_bits(&mut self, bits: u16) -> Value {
        self.push_node(InstNode {
            op: Opcode::Const,
            ty: Type::F16,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [u32::from(bits), 0],
        })
    }

    /// Emits an `f16.const`, rounding `val` to the nearest `f16`.
    #[inline]
    pub fn f16_const(&mut self, val: f32) -> Value {
        self.f16_const_bits(crate::types::f32_to_f16_bits(val))
    }

    /// Emits a `bf16.const` from its bfloat16 bit pattern.
    #[inline]
    pub fn bf16_const_bits(&mut self, bits: u16) -> Value {
        self.push_node(InstNode {
            op: Opcode::Const,
            ty: Type::Bf16,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [u32::from(bits), 0],
        })
    }

    /// Emits a `bf16.const`, rounding `val` to the nearest `bf16`.
    #[inline]
    pub fn bf16_const(&mut self, val: f32) -> Value {
        self.bf16_const_bits(crate::types::f32_to_bf16_bits(val))
    }

    #[inline]
    pub fn f64_const(&mut self, val: f64) -> Value {
        let pool_idx = self.const_pool.len() as u32;
        self.const_pool.push(val.to_bits());
        self.push_node(InstNode {
            op: Opcode::Const,
            ty: Type::F64,
            subop: 0,
            flags: InstFlags::CONST_POOL64,
            use_count: 0,
            aux16: 0,
            args: [pool_idx, 0],
        })
    }

    /// Emits `ptr.sym @sym [, offset]`.
    pub fn ptr_sym(&mut self, sym: Sym, offset: i32) -> Value {
        self.push_node(InstNode {
            op: Opcode::PtrSym,
            ty: Type::Ptr,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [sym.0, offset as u32],
        })
    }

    /// Emits `ptr.add %base, %offset` (with $O(1)$ identity folding if `%offset == 0`).
    pub fn ptr_add(&mut self, base: Value, byte_offset: Value) -> Value {
        if self.const_bits(byte_offset) == Some(0) {
            return base;
        }
        self.bump_use(base);
        self.bump_use(byte_offset);
        self.push_node(InstNode {
            op: Opcode::PtrAdd,
            ty: Type::Ptr,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [base.0, byte_offset.0],
        })
    }

    /// Emits `ptr.add %base, imm32` with an inline byte offset.
    pub fn ptr_add_imm(&mut self, base: Value, imm: i32) -> Value {
        if imm == 0 {
            return base;
        }
        self.bump_use(base);
        self.push_node(InstNode {
            op: Opcode::PtrAdd,
            ty: Type::Ptr,
            subop: 0,
            flags: InstFlags::INLINE_IMM1,
            use_count: 0,
            aux16: 0,
            args: [base.0, imm as u32],
        })
    }

    /// Emits `ptr.diff %p1, %p2 -> i64`.
    pub fn ptr_diff(&mut self, p1: Value, p2: Value) -> Value {
        self.bump_use(p1);
        self.bump_use(p2);
        self.push_node(InstNode {
            op: Opcode::PtrDiff,
            ty: Type::I64,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [p1.0, p2.0],
        })
    }

    /// Emits `ptr.to_int %ptr -> dst_ty`.
    pub fn ptr_to_int(&mut self, dst_ty: Type, ptr: Value) -> Value {
        self.unop(Opcode::PtrToInt, dst_ty, ptr)
    }

    /// Emits `ptr.from_int %int_val -> ptr`.
    pub fn ptr_from_int(&mut self, int_val: Value) -> Value {
        self.unop(Opcode::PtrFromInt, Type::Ptr, int_val)
    }

    /// Emits `stack.slot size=N, align=M`.
    pub fn stack_slot(&mut self, size: u32, align: u32) -> Value {
        self.push_node(InstNode {
            op: Opcode::StackSlot,
            ty: Type::Ptr,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [size, align],
        })
    }
}

mod arith;
mod typed_cmp;
mod mem_ops;
mod calls;
mod ctl;
mod simd;
mod gpu;
