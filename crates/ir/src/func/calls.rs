//! Direct, indirect, variadic, multi-return, tail, unwind calls, varargs, and inline assembly.

use super::*;

impl Function {
    /// Emits terminator `tailcall @callee(args...)` (sibling tail call).
    pub fn tail_call(&mut self, callee: Sym, args: &[Value]) {
        let list_idx = self.alloc_value_list(args);
        self.push_node(InstNode {
            op: Opcode::TailCall,
            ty: Type::Void,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [callee.0, list_idx],
        });
    }

    /// Emits terminator `tailcall.indirect %callee_ptr(args...)` (indirect sibling tail call).
    pub fn tail_call_indirect(&mut self, callee_ptr: Value, args: &[Value]) {
        self.bump_use(callee_ptr);
        let list_idx = self.alloc_value_list(args);
        self.push_node(InstNode {
            op: Opcode::TailCallIndirect,
            ty: Type::Void,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [callee_ptr.0, list_idx],
        });
    }

    // =========================================================================
    // 5. Calls & Control-Flow Terminators
    // =========================================================================

    /// Emits `%res = call @callee(args...) -> ty`.
    pub fn call(&mut self, callee: Sym, args: &[Value], ret_ty: Type) -> Value {
        let list_idx = self.alloc_value_list(args);
        self.push_node(InstNode {
            op: Opcode::Call,
            ty: ret_ty,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [callee.0, list_idx],
        })
    }

    /// Emits a variadic C ABI call `%res = call @callee(fixed..., ...) -> ty`
    /// where `fixed_count` is the number of non-variadic leading parameters.
    pub fn call_variadic(
        &mut self,
        callee: Sym,
        fixed_count: u8,
        args: &[Value],
        ret_ty: Type,
    ) -> Value {
        let list_idx = self.alloc_value_list(args);
        self.push_node(InstNode {
            op: Opcode::Call,
            ty: ret_ty,
            subop: 0x80 | (fixed_count & 0x7F),
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [callee.0, list_idx],
        })
    }

    /// Emits `%r0, %r1 = call @callee(args...) -> (ret_ty0, ret_ty1)` (two-register `Pair` return).
    pub fn call_pair(
        &mut self,
        callee: Sym,
        args: &[Value],
        ret_ty0: Type,
        ret_ty1: Type,
    ) -> (Value, Value) {
        let list_idx = self.alloc_value_list(args);
        self.push_two_result_node(
            InstNode {
                op: Opcode::Call,
                ty: ret_ty0,
                subop: 0,
                flags: 0,
                use_count: 0,
                aux16: 0,
                args: [callee.0, list_idx],
            },
            ret_ty1,
        )
    }

    /// Emits `%res = call.indirect %callee_ptr(args...) -> ty`.
    pub fn call_indirect(&mut self, callee_ptr: Value, args: &[Value], ret_ty: Type) -> Value {
        self.bump_use(callee_ptr);
        let list_idx = self.alloc_value_list(args);
        self.push_node(InstNode {
            op: Opcode::CallIndirect,
            ty: ret_ty,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [callee_ptr.0, list_idx],
        })
    }

    /// Emits a variadic indirect C ABI call `%res = call.indirect %callee_ptr(fixed..., ...) -> ty`.
    pub fn call_indirect_variadic(
        &mut self,
        callee_ptr: Value,
        fixed_count: u8,
        args: &[Value],
        ret_ty: Type,
    ) -> Value {
        self.bump_use(callee_ptr);
        let list_idx = self.alloc_value_list(args);
        self.push_node(InstNode {
            op: Opcode::CallIndirect,
            ty: ret_ty,
            subop: 0x80 | (fixed_count & 0x7F),
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [callee_ptr.0, list_idx],
        })
    }

    /// Emits `%r0, %r1 = call.indirect %callee_ptr(args...) -> (ret_ty0, ret_ty1)`.
    pub fn call_indirect_pair(
        &mut self,
        callee_ptr: Value,
        args: &[Value],
        ret_ty0: Type,
        ret_ty1: Type,
    ) -> (Value, Value) {
        self.bump_use(callee_ptr);
        let list_idx = self.alloc_value_list(args);
        self.push_two_result_node(
            InstNode {
                op: Opcode::CallIndirect,
                ty: ret_ty0,
                subop: 0,
                flags: 0,
                use_count: 0,
                aux16: 0,
                args: [callee_ptr.0, list_idx],
            },
            ret_ty1,
        )
    }

    /// Emits a multi-return call `%r0, %r1, ... = call @callee(args...) -> (ret_tys...)`
    /// supporting up to 4 register return values (e.g. AArch64 3- and 4-element HFA/HVA in `V0..V3`).
    pub fn call_multi(&mut self, callee: Sym, args: &[Value], ret_tys: &[Type]) -> Vec<Value> {
        let list_idx = self.alloc_value_list(args);
        let Some((&first_ty, extra_tys)) = ret_tys.split_first() else {
            let _ = self.push_node(InstNode {
                op: Opcode::Call,
                ty: Type::Void,
                subop: 0,
                flags: 0,
                use_count: 0,
                aux16: 0,
                args: [callee.0, list_idx],
            });
            return Vec::new();
        };
        self.push_multi_result_node(
            InstNode {
                op: Opcode::Call,
                ty: first_ty,
                subop: 0,
                flags: 0,
                use_count: 0,
                aux16: 0,
                args: [callee.0, list_idx],
            },
            extra_tys,
        )
    }

    /// Emits a multi-return indirect call `%r0, %r1, ... = call.indirect %callee_ptr(args...) -> (ret_tys...)`
    /// supporting up to 4 register return values (e.g. AArch64 3- and 4-element HFA/HVA in `V0..V3`).
    pub fn call_indirect_multi(
        &mut self,
        callee_ptr: Value,
        args: &[Value],
        ret_tys: &[Type],
    ) -> Vec<Value> {
        self.bump_use(callee_ptr);
        let list_idx = self.alloc_value_list(args);
        let Some((&first_ty, extra_tys)) = ret_tys.split_first() else {
            let _ = self.push_node(InstNode {
                op: Opcode::CallIndirect,
                ty: Type::Void,
                subop: 0,
                flags: 0,
                use_count: 0,
                aux16: 0,
                args: [callee_ptr.0, list_idx],
            });
            return Vec::new();
        };
        self.push_multi_result_node(
            InstNode {
                op: Opcode::CallIndirect,
                ty: first_ty,
                subop: 0,
                flags: 0,
                use_count: 0,
                aux16: 0,
                args: [callee_ptr.0, list_idx],
            },
            extra_tys,
        )
    }

    /// Marks whether this function accepts C-style variadic arguments (`...`).
    pub fn set_variadic(&mut self, variadic: bool) {
        self.attrs.variadic = variadic;
    }

    /// Emits `va.start %ap_ptr` — initializes a `va_list` buffer pointed to by `ap_ptr`.
    pub fn va_start(&mut self, ap_ptr: Value) {
        self.bump_use(ap_ptr);
        self.push_node(InstNode {
            op: Opcode::VaStart,
            ty: Type::Void,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [ap_ptr.0, 0],
        });
    }

    /// Emits `<ty>.va.arg %ap_ptr` — reads the next variadic argument of type `ty` and advances `va_list`.
    pub fn va_arg(&mut self, ty: Type, ap_ptr: Value) -> Value {
        self.bump_use(ap_ptr);
        self.push_node(InstNode {
            op: Opcode::VaArg,
            ty,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [ap_ptr.0, 0],
        })
    }

    /// Emits `va.end %ap_ptr` — finishes variadic argument traversal.
    pub fn va_end(&mut self, ap_ptr: Value) {
        self.bump_use(ap_ptr);
        self.push_node(InstNode {
            op: Opcode::VaEnd,
            ty: Type::Void,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [ap_ptr.0, 0],
        });
    }

    /// Emits an unwinding call terminator:
    /// `call.unwind @sym(args...) -> normal_bb(normal_args...), unwind unwind_bb(unwind_args...)`.
    #[allow(clippy::too_many_arguments)]
    pub fn call_unwind(
        &mut self,
        sym: Sym,
        args: &[Value],
        ret_ty: Type,
        normal_bb: Block,
        normal_args: &[Value],
        unwind_bb: Block,
        unwind_args: &[Value],
    ) -> Value {
        for &v in args {
            self.bump_use(v);
        }
        for &v in normal_args {
            self.bump_use(v);
        }
        for &v in unwind_args {
            self.bump_use(v);
        }
        let target_idx = self.call_unwinds.len() as u32;
        self.call_unwinds.push(CallUnwindTarget {
            sym,
            callee_ptr: None,
            args: args.to_vec(),
            normal_bb,
            normal_args: normal_args.to_vec(),
            unwind_bb,
            unwind_args: unwind_args.to_vec(),
        });
        self.push_node(InstNode {
            op: Opcode::CallUnwind,
            ty: ret_ty,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [sym.0, target_idx],
        })
    }

    /// Emits a 2-register `Pair`-returning unwinding call terminator:
    /// `%r0, %r1 = call.unwind @sym(args...) : (ret_ty0, ret_ty1) -> normal_bb(...), unwind unwind_bb(...)`.
    #[allow(clippy::too_many_arguments)]
    pub fn call_unwind_pair(
        &mut self,
        sym: Sym,
        args: &[Value],
        ret_ty0: Type,
        ret_ty1: Type,
        normal_bb: Block,
        normal_args: &[Value],
        unwind_bb: Block,
        unwind_args: &[Value],
    ) -> (Value, Value) {
        for &v in args {
            self.bump_use(v);
        }
        for &v in normal_args {
            self.bump_use(v);
        }
        for &v in unwind_args {
            self.bump_use(v);
        }
        let target_idx = self.call_unwinds.len() as u32;
        self.call_unwinds.push(CallUnwindTarget {
            sym,
            callee_ptr: None,
            args: args.to_vec(),
            normal_bb,
            normal_args: normal_args.to_vec(),
            unwind_bb,
            unwind_args: unwind_args.to_vec(),
        });
        self.push_two_result_node(
            InstNode {
                op: Opcode::CallUnwind,
                ty: ret_ty0,
                subop: 0,
                flags: 0,
                use_count: 0,
                aux16: 0,
                args: [sym.0, target_idx],
            },
            ret_ty1,
        )
    }

    /// Emits a multi-return unwinding call terminator supporting up to 4 register return values:
    /// `%r0, %r1, ... = call.unwind @sym(args...) : (ret_tys...) -> normal_bb(...), unwind unwind_bb(...)`.
    #[allow(clippy::too_many_arguments)]
    pub fn call_unwind_multi(
        &mut self,
        sym: Sym,
        args: &[Value],
        ret_tys: &[Type],
        normal_bb: Block,
        normal_args: &[Value],
        unwind_bb: Block,
        unwind_args: &[Value],
    ) -> Vec<Value> {
        let Some((&first_ty, extra_tys)) = ret_tys.split_first() else {
            let _ = self.call_unwind(
                sym,
                args,
                Type::Void,
                normal_bb,
                normal_args,
                unwind_bb,
                unwind_args,
            );
            return Vec::new();
        };
        for &v in args {
            self.bump_use(v);
        }
        for &v in normal_args {
            self.bump_use(v);
        }
        for &v in unwind_args {
            self.bump_use(v);
        }
        let target_idx = self.call_unwinds.len() as u32;
        self.call_unwinds.push(CallUnwindTarget {
            sym,
            callee_ptr: None,
            args: args.to_vec(),
            normal_bb,
            normal_args: normal_args.to_vec(),
            unwind_bb,
            unwind_args: unwind_args.to_vec(),
        });
        self.push_multi_result_node(
            InstNode {
                op: Opcode::CallUnwind,
                ty: first_ty,
                subop: 0,
                flags: 0,
                use_count: 0,
                aux16: 0,
                args: [sym.0, target_idx],
            },
            extra_tys,
        )
    }

    /// Emits an indirect unwinding call terminator through function pointer `callee_ptr`:
    /// `%res = call.indirect.unwind %callee_ptr(args...) -> normal_bb(...), unwind unwind_bb(...)`.
    #[allow(clippy::too_many_arguments)]
    pub fn call_indirect_unwind(
        &mut self,
        callee_ptr: Value,
        args: &[Value],
        ret_ty: Type,
        normal_bb: Block,
        normal_args: &[Value],
        unwind_bb: Block,
        unwind_args: &[Value],
    ) -> Value {
        self.bump_use(callee_ptr);
        for &v in args {
            self.bump_use(v);
        }
        for &v in normal_args {
            self.bump_use(v);
        }
        for &v in unwind_args {
            self.bump_use(v);
        }
        let target_idx = self.call_unwinds.len() as u32;
        self.call_unwinds.push(CallUnwindTarget {
            sym: Sym(0),
            callee_ptr: Some(callee_ptr),
            args: args.to_vec(),
            normal_bb,
            normal_args: normal_args.to_vec(),
            unwind_bb,
            unwind_args: unwind_args.to_vec(),
        });
        self.push_node(InstNode {
            op: Opcode::CallUnwind,
            ty: ret_ty,
            subop: 1,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [callee_ptr.0, target_idx],
        })
    }

    /// Emits a 2-register `Pair`-returning indirect unwinding call terminator:
    /// `%r0, %r1 = call.indirect.unwind %callee_ptr(args...) : (ret_ty0, ret_ty1) -> normal_bb(...), unwind unwind_bb(...)`.
    #[allow(clippy::too_many_arguments)]
    pub fn call_indirect_unwind_pair(
        &mut self,
        callee_ptr: Value,
        args: &[Value],
        ret_ty0: Type,
        ret_ty1: Type,
        normal_bb: Block,
        normal_args: &[Value],
        unwind_bb: Block,
        unwind_args: &[Value],
    ) -> (Value, Value) {
        self.bump_use(callee_ptr);
        for &v in args {
            self.bump_use(v);
        }
        for &v in normal_args {
            self.bump_use(v);
        }
        for &v in unwind_args {
            self.bump_use(v);
        }
        let target_idx = self.call_unwinds.len() as u32;
        self.call_unwinds.push(CallUnwindTarget {
            sym: Sym(0),
            callee_ptr: Some(callee_ptr),
            args: args.to_vec(),
            normal_bb,
            normal_args: normal_args.to_vec(),
            unwind_bb,
            unwind_args: unwind_args.to_vec(),
        });
        self.push_two_result_node(
            InstNode {
                op: Opcode::CallUnwind,
                ty: ret_ty0,
                subop: 1,
                flags: 0,
                use_count: 0,
                aux16: 0,
                args: [callee_ptr.0, target_idx],
            },
            ret_ty1,
        )
    }

    /// Emits a multi-return indirect unwinding call terminator supporting up to 4 register return values:
    /// `%r0, %r1, ... = call.indirect.unwind %callee_ptr(args...) : (ret_tys...) -> normal_bb(...), unwind unwind_bb(...)`.
    #[allow(clippy::too_many_arguments)]
    pub fn call_indirect_unwind_multi(
        &mut self,
        callee_ptr: Value,
        args: &[Value],
        ret_tys: &[Type],
        normal_bb: Block,
        normal_args: &[Value],
        unwind_bb: Block,
        unwind_args: &[Value],
    ) -> Vec<Value> {
        let Some((&first_ty, extra_tys)) = ret_tys.split_first() else {
            let _ = self.call_indirect_unwind(
                callee_ptr,
                args,
                Type::Void,
                normal_bb,
                normal_args,
                unwind_bb,
                unwind_args,
            );
            return Vec::new();
        };
        self.bump_use(callee_ptr);
        for &v in args {
            self.bump_use(v);
        }
        for &v in normal_args {
            self.bump_use(v);
        }
        for &v in unwind_args {
            self.bump_use(v);
        }
        let target_idx = self.call_unwinds.len() as u32;
        self.call_unwinds.push(CallUnwindTarget {
            sym: Sym(0),
            callee_ptr: Some(callee_ptr),
            args: args.to_vec(),
            normal_bb,
            normal_args: normal_args.to_vec(),
            unwind_bb,
            unwind_args: unwind_args.to_vec(),
        });
        self.push_multi_result_node(
            InstNode {
                op: Opcode::CallUnwind,
                ty: first_ty,
                subop: 1,
                flags: 0,
                use_count: 0,
                aux16: 0,
                args: [callee_ptr.0, target_idx],
            },
            extra_tys,
        )
    }

    /// Emits an inline assembly instruction (`Opcode::InlineAsm`) and returns its output `Value`s
    /// (one per `AsmOperand::Out` / `AsmOperand::InOut`, in operand order).
    pub fn inline_asm(&mut self, data: InlineAsmData) -> Vec<Value> {
        let mut out_tys = Vec::new();
        for op in &data.operands {
            match *op {
                AsmOperand::In { val, .. } => self.bump_use(val),
                AsmOperand::Out { ty, .. } => out_tys.push(ty),
                AsmOperand::InOut { in_val, ty, .. } => {
                    self.bump_use(in_val);
                    out_tys.push(ty);
                }
                AsmOperand::Const(_) | AsmOperand::Sym(_) | AsmOperand::Label(_) => {}
            }
        }
        let asm_idx = self.inline_asms.len() as u32;
        let opts = data.options as i16;
        self.inline_asms.push(data);
        let Some((&first_ty, extra_tys)) = out_tys.split_first() else {
            self.push_node(InstNode {
                op: Opcode::InlineAsm,
                ty: Type::Void,
                subop: 0,
                flags: 0,
                use_count: 0,
                aux16: opts,
                args: [asm_idx, 0],
            });
            return Vec::new();
        };
        self.push_multi_result_node(
            InstNode {
                op: Opcode::InlineAsm,
                ty: first_ty,
                subop: 0,
                flags: 0,
                use_count: 0,
                aux16: opts,
                args: [asm_idx, 0],
            },
            extra_tys,
        )
    }
}
