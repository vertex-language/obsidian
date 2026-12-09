//! Kernel reflection: what a host needs to launch each kernel.

use alloc::string::String;
use alloc::vec::Vec;

use obsidian_ir::{Access, MemSpace, Module, Type};

/// How one kernel parameter is passed.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ParamKind {
    /// A value, passed as is.
    Scalar(Type),
    /// A buffer of `elem` in device or constant memory.
    Buffer { space: MemSpace, elem: Type, access: Access },
    /// Group memory whose size the launch sets.
    GroupMemory { elem: Type },
}

/// One kernel parameter.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParamReflection {
    pub name: String,
    pub kind: ParamKind,
    /// The bytes the host passes for it (8 for buffers: a device address; 0 for group memory).
    pub size: u32,
}

/// One kernel.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KernelReflection {
    pub name: String,
    pub params: Vec<ParamReflection>,
    /// `max_threads(N)`, or 0.
    pub max_threads: u32,
}

/// The kernels of `m`, in source order.
pub fn reflect(m: &Module) -> Vec<KernelReflection> {
    m.functions
        .iter()
        .filter_map(|f| {
            let k = f.attrs.kernel.as_ref()?;
            let params = k
                .params
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let (kind, size) = match p.space {
                        MemSpace::Generic => (ParamKind::Scalar(p.elem), u32::from(p.elem.fixed_bits().unwrap_or(64).div_ceil(8))),
                        MemSpace::Group => (ParamKind::GroupMemory { elem: p.elem }, 0),
                        space => (ParamKind::Buffer { space, elem: p.elem, access: p.access }, 8),
                    };
                    ParamReflection { name: alloc::format!("arg{i}"), kind, size }
                })
                .collect();
            Some(KernelReflection { name: f.name.clone(), params, max_threads: k.max_threads })
        })
        .collect()
}
