//! GPU builders: `kernel fn` attributes, `gpu.*` operations and transcendental math.

use crate::func::Function;
use crate::meta::KernelAttrs;
use crate::node::{InstNode, Value};
use crate::opcode::{GpuOp, MathOp, Opcode};
use crate::types::Type;

impl Function {
    /// Marks this function as a GPU kernel with the given parameter bindings.
    #[inline]
    pub fn set_kernel(&mut self, kernel: KernelAttrs) {
        self.attrs.kernel = Some(kernel);
    }

    /// Emits an index or size query (`gpu.thread_id.x`, `gpu.lane_id`, ...), producing `i32`.
    ///
    /// # Panics
    /// If `op` is not a query ([`GpuOp::is_query`]).
    pub fn gpu_query(&mut self, op: GpuOp) -> Value {
        assert!(op.is_query(), "gpu.{} is not an index or size query", op.as_str());
        self.push_gpu(op, Type::I32, [0, 0])
    }

    /// Emits `gpu.barrier`: every thread of the group waits here. `mem` is a mask of
    /// [`GpuOp::MEM_DEVICE`] and [`GpuOp::MEM_GROUP`] naming the memory ordered across it.
    pub fn gpu_barrier(&mut self, mem: u32) {
        self.push_gpu(GpuOp::Barrier, Type::Void, [mem, 0]);
    }

    /// Emits `gpu.subgroup_barrier`: every thread of the subgroup (SIMD-group) waits here.
    /// `mem` is as for [`Function::gpu_barrier`].
    pub fn gpu_subgroup_barrier(&mut self, mem: u32) {
        self.push_gpu(GpuOp::SubgroupBarrier, Type::Void, [mem, 0]);
    }

    /// Emits `gpu.is_first`: `i1` true in the lowest active lane of the subgroup.
    pub fn gpu_is_first(&mut self) -> Value {
        self.push_gpu(GpuOp::IsFirst, Type::I1, [0, 0])
    }

    /// Emits `gpu.[quad.]ballot %cond` (`i64` lane mask), `gpu.[quad.]any %cond` or `gpu.[quad.]all %cond` (`i1`).
    pub fn gpu_vote(&mut self, op: GpuOp, cond: Value) -> Value {
        let ty = match op {
            GpuOp::Ballot | GpuOp::QuadBallot => Type::I64,
            GpuOp::Any | GpuOp::All | GpuOp::QuadAny | GpuOp::QuadAll => Type::I1,
            _ => panic!("gpu.{} is not a vote", op.as_str()),
        };
        self.bump_use(cond);
        self.push_gpu(op, ty, [cond.0, 0])
    }

    /// Emits a one-operand subgroup operation on `ty` (`i32.gpu.reduce.add %v`, `f32.gpu.broadcast_first %v`).
    pub fn gpu_unary(&mut self, op: GpuOp, ty: Type, a: Value) -> Value {
        assert!(op.is_typed() && op.operand_count() == 1, "gpu.{} does not take one value", op.as_str());
        self.bump_use(a);
        self.push_gpu(op, ty, [a.0, 0])
    }

    /// Emits a shuffle or broadcast on `ty` with an `i32` lane operand (`f32.gpu.shuffle.xor %v, %mask`).
    pub fn gpu_lane(&mut self, op: GpuOp, ty: Type, a: Value, lane: Value) -> Value {
        assert!(op.operand_count() == 2, "gpu.{} does not take a lane", op.as_str());
        self.bump_use(a);
        self.bump_use(lane);
        self.push_gpu(op, ty, [a.0, lane.0])
    }

    fn push_gpu(&mut self, op: GpuOp, ty: Type, args: [u32; 2]) -> Value {
        self.push_node(InstNode {
            op: Opcode::Gpu,
            ty,
            subop: op as u8,
            flags: 0,
            use_count: 0,
            aux16: 0,
            args,
        })
    }

    /// Emits `<ty>.<op>[.fast] %a` (or `%a, %b` for `pow`): `f32.exp`, `f32.sin.fast`, ...
    pub fn fmath(&mut self, op: MathOp, fast: bool, ty: Type, a: Value, b: Option<Value>) -> Value {
        assert_eq!(op.arity() == 2, b.is_some(), "{}.{} takes {} operands", ty.as_str(), op.as_str(), op.arity());
        self.bump_use(a);
        let b = match b {
            Some(b) => {
                self.bump_use(b);
                b.0
            }
            None => 0,
        };
        self.push_node(InstNode {
            op: Opcode::FMath,
            ty,
            subop: op as u8 | if fast { MathOp::FAST } else { 0 },
            flags: 0,
            use_count: 0,
            aux16: 0,
            args: [a.0, b],
        })
    }

    /// Emits a target-specific intrinsic (`Opcode::TargetIntrinsic`) from [`crate::intrinsics`].
    pub fn target_intrinsic(&mut self, id: u16, args: &[Value]) -> Value {
        let desc = crate::intrinsics::lookup_by_id(id)
            .expect("unknown target intrinsic id");
        assert_eq!(args.len(), desc.params.len(), "{} expects {} args", desc.name, desc.params.len());
        for &a in args {
            self.bump_use(a);
        }
        let list_idx = self.alloc_value_list(args);
        self.push_node(InstNode {
            op: Opcode::TargetIntrinsic,
            ty: desc.ret,
            subop: 0,
            flags: 0,
            use_count: 0,
            aux16: id as i16,
            args: [list_idx, 0],
        })
    }
}
