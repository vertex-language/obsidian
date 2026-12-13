//! End-to-End macOS (`arm64`) Execution Tests for Obsidian:
//! 1. `.obs` IR -> `obsidian-codegen-aarch64` -> `obsidian-macho` (`.o`) -> Native macOS Executable (`stdout` + exit code).
//! 2. `.obs` IR -> `obsidian-codegen-aarch64` -> In-Memory `MAP_JIT` execution of `@max_pair_at` (`LDP` + barrel shift + `CSEL`).
//! 3. `.obs` IR -> `obsidian-codegen-aarch64` -> In-Memory `MAP_JIT` execution of `@sum_to_n` (Basic Block Parameter loop).

// These tests run arm64 code in-process (MAP_JIT, x29 reads) and launch
// Mach-O executables, so they build only on Apple Silicon macOS.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use std::process::Command;
use obsidian::{codegen_aarch64, ir, macho};


mod jit_basics;
mod jit_atomics_mem;
mod jit_abi_calls;
mod jit_unwind_atomics128;
mod jit_inline_asm_emutls;
mod jit_fp_scalar;
mod jit_simd_v128;
mod jit_opt_ssa;
mod jit_opt_sroa_lto;
mod jit_opt_fuzz;
mod link_native_exec;
mod link_archives_dylibs;
mod debug_dwarf_codeview;
mod gpu_air;

pub(crate) struct JitBuffer {
    pub(crate) ptr: *mut u8,
    size: usize,
}

unsafe extern "C" {
    fn mmap(
        addr: *mut core::ffi::c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut core::ffi::c_void;
    fn munmap(addr: *mut core::ffi::c_void, len: usize) -> i32;
    fn pthread_jit_write_protect_np(enabled: i32);
    fn sys_icache_invalidate(start: *const core::ffi::c_void, len: usize);
}

impl JitBuffer {
    pub(crate) unsafe fn new(code: &[u8]) -> Self {
        const PROT_READ: i32 = 0x01;
        const PROT_WRITE: i32 = 0x02;
        const PROT_EXEC: i32 = 0x04;
        const MAP_PRIVATE: i32 = 0x0002;
        const MAP_ANON: i32 = 0x1000;
        const MAP_JIT: i32 = 0x0800;

        // Whole 16 KiB macOS ARM64 pages, enough for `code`.
        let size = code.len().max(1).div_ceil(16384) * 16384;
        let ptr = unsafe {
            mmap(
                core::ptr::null_mut(),
                size,
                PROT_READ | PROT_WRITE | PROT_EXEC,
                MAP_PRIVATE | MAP_ANON | MAP_JIT,
                -1,
                0,
            ) as *mut u8
        };
        assert!(!ptr.is_null() && (ptr as usize) != usize::MAX, "mmap MAP_JIT failed");

        unsafe {
            pthread_jit_write_protect_np(0); // Enable writing to MAP_JIT page
            core::ptr::copy_nonoverlapping(code.as_ptr(), ptr, code.len());
            pthread_jit_write_protect_np(1); // Switch MAP_JIT page back to R-X
            sys_icache_invalidate(ptr as *const core::ffi::c_void, code.len());
        }

        Self { ptr, size }
    }
}

impl Drop for JitBuffer {
    fn drop(&mut self) {
        unsafe {
            munmap(self.ptr as *mut core::ffi::c_void, self.size);
        }
    }
}
