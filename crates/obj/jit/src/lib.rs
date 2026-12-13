//! Obsidian In-Memory `W^X` JIT Engine (`obsidian-jit`).
//!
//! Loads one or more compiled [`obsidian_obj::Artifact`]s directly into page-aligned executable
//! memory (`MAP_JIT` + `sys_icache_invalidate` on macOS, `mmap`+`mprotect` on Linux/Unix,
//! `VirtualAlloc`+`VirtualProtect` on Windows), synthesizes trampolines & GOT entries for
//! external host symbols, patches all relocations in place, and exposes callable function pointers.

use std::collections::BTreeMap;
use std::fmt;
use std::ptr;

use obsidian_ir::Arch;
use obsidian_obj::{Artifact, RelocKind, SectionId, SymbolKind};

/// Errors returned while loading or linking an [`Artifact`] into a [`JitModule`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum JitError {
    /// Target architecture of the artifact does not match the host CPU.
    ArchMismatch { expected: Arch, actual: Arch },
    /// An external symbol could not be resolved by the host resolver.
    UnresolvedSymbol(String),
    /// A hardware relocation displacement exceeded its bitfield range.
    RelocationOverflow { symbol: String, kind: RelocKind },
    /// Operating system failed to allocate or protect JIT memory pages.
    MemoryAllocationFailed,
    /// The artifact uses native thread-local storage (a `.tdata`/`.tbss` symbol or a TLS
    /// relocation), which needs a loader's TLS block. Compile for the JIT with
    /// `TlsModel::Emulated`; the JIT provides `__emutls_get_address`.
    NativeTls(String),
}

impl fmt::Display for JitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ArchMismatch { expected, actual } => {
                write!(f, "JIT target mismatch: host is {expected:?}, artifact is {actual:?}")
            }
            Self::UnresolvedSymbol(s) => write!(f, "unresolved external JIT symbol `{s}`"),
            Self::RelocationOverflow { symbol, kind } => {
                write!(f, "relocation overflow ({kind:?}) targeting `{symbol}`")
            }
            Self::MemoryAllocationFailed => write!(f, "OS failed to allocate/protect JIT memory"),
            Self::NativeTls(s) => write!(
                f,
                "thread-local `{s}` uses native TLS, which the JIT can't load; compile with emulated TLS (`tls=emulated`)"
            ),
        }
    }
}

impl std::error::Error for JitError {}

/// Live, executable in-memory JIT image backed by OS `W^X` virtual memory pages.
///
/// Memory pages are automatically unmapped when `JitModule` is dropped. Any function pointer
/// obtained via [`Self::get_symbol_ptr`] must not outlive `self`.
pub struct JitModule {
    code_ptr: *mut u8,
    code_len: usize,
    data_ptr: *mut u8,
    data_len: usize,
    separate_data_mapping: bool,
    symbols: BTreeMap<String, usize>,
}

// SAFETY: The mapped JIT pages are immutable (RX) for code/rodata and owned exclusively by `JitModule`.
unsafe impl Send for JitModule {}
unsafe impl Sync for JitModule {}

impl JitModule {
    /// Loads `artifact` into executable `W^X` memory with no external host symbols.
    pub fn from_artifact(artifact: &Artifact) -> Result<Self, JitError> {
        Self::from_artifact_with_resolver(artifact, |_| None)
    }

    /// Loads `artifact` into executable `W^X` memory, resolving external imports via `resolver`.
    ///
    /// External function calls automatically receive nearby PLT-style trampolines in `.text`
    /// so host pointers anywhere in the 64-bit address space work without range overflow.
    pub fn from_artifact_with_resolver<F>(
        artifact: &Artifact,
        mut resolver: F,
    ) -> Result<Self, JitError>
    where
        F: FnMut(&str) -> Option<*const u8>,
    {
        let host_arch = host_arch();
        if artifact.target.arch != host_arch {
            return Err(JitError::ArchMismatch {
                expected: host_arch,
                actual: artifact.target.arch,
            });
        }

        // Native TLS needs a loader-built TLS block and thread pointer offsets; refuse it
        // rather than run code that would read through a bogus thread pointer offset.
        for rel in &artifact.relocs {
            let sym_rec = &artifact.symbols[rel.sym.index()];
            if is_native_tls_reloc(rel.kind) || sym_rec.section.is_some_and(|s| s.is_tls()) {
                return Err(JitError::NativeTls(sym_rec.name.clone()));
            }
        }

        // 1. Resolve all external symbols referenced by relocations and plan trampolines / GOT entries:
        let mut ext_addrs: Vec<Option<u64>> = vec![None; artifact.symbols.len()];
        let mut need_trampoline = vec![false; artifact.symbols.len()];
        let mut need_got = vec![false; artifact.symbols.len()];

        for rel in &artifact.relocs {
            let sym_idx = rel.sym.index();
            let sym_rec = &artifact.symbols[sym_idx];
            let is_got = matches!(
                rel.kind,
                RelocKind::GotPcRel32
                    | RelocKind::AArch64GotPage21
                    | RelocKind::AArch64GotPageOff12Ldr64
            );
            if is_got {
                need_got[sym_idx] = true;
            }
            if sym_rec.section.is_none() || sym_rec.kind == SymbolKind::Extern {
                if ext_addrs[sym_idx].is_none() {
                    let addr = resolver(&sym_rec.name)
                        .or_else(|| builtin_symbol(&sym_rec.name))
                        .ok_or_else(|| JitError::UnresolvedSymbol(sym_rec.name.clone()))?;
                    ext_addrs[sym_idx] = Some(addr as usize as u64);
                }
                if matches!(rel.kind, RelocKind::AArch64Call26 | RelocKind::PcRel32) {
                    need_trampoline[sym_idx] = true;
                }
            }
        }

        // 2. Build local copies of `.text` (+ trampolines), `.rodata` (+ GOT), and `.data` + `.bss`:
        let mut text_buf = artifact.text.clone();
        // Align trampolines to 16 bytes inside `.text`:
        let pad_byte = if host_arch == Arch::X86_64 { 0x90 } else { 0x00 };
        align_vec(&mut text_buf, 16, pad_byte);

        let mut trampoline_offsets: Vec<Option<usize>> = vec![None; artifact.symbols.len()];
        for (sym_idx, &needs) in need_trampoline.iter().enumerate() {
            if needs {
                let target_addr = ext_addrs[sym_idx].unwrap();
                let off = text_buf.len();
                trampoline_offsets[sym_idx] = Some(off);
                emit_trampoline(&mut text_buf, host_arch, target_addr);
                align_vec(&mut text_buf, 16, pad_byte);
            }
        }

        let mut rodata_buf = artifact.rodata.clone();
        align_vec(&mut rodata_buf, 8, 0);
        let mut got_offsets: Vec<Option<usize>> = vec![None; artifact.symbols.len()];
        for (sym_idx, &needs) in need_got.iter().enumerate() {
            if needs {
                let off = rodata_buf.len();
                got_offsets[sym_idx] = Some(off);
                rodata_buf.extend_from_slice(&0u64.to_le_bytes());
            }
        }

        let mut data_buf = artifact.data.clone();
        align_vec(&mut data_buf, 8, 0);
        let bss_offset = data_buf.len();
        let bss_size = artifact.bss_size as usize;
        if bss_size > 0 {
            data_buf.resize(bss_offset + bss_size, 0);
        }

        // 3. Allocate page-aligned OS memory:
        //    Layout:
        //    - RX region: `[.text + trampolines | aligned(.rodata + GOT)]`
        //    - RW region (if `.data`/`.bss` non-empty): `[.data + .bss]`
        let page_size = os_page_size();
        let text_len_aligned = align_up(text_buf.len().max(1), 16);
        let rodata_offset_in_code = align_up(text_len_aligned, 16);
        let rx_total = align_up((rodata_offset_in_code + rodata_buf.len()).max(1), page_size);
        let rw_total = if data_buf.is_empty() {
            0
        } else {
            align_up(data_buf.len(), page_size)
        };

        let (code_ptr, data_ptr, separate_data_mapping) = allocate_jit_regions(rx_total, rw_total)?;

        let text_vaddr = code_ptr as usize as u64;
        let rodata_vaddr = text_vaddr + (rodata_offset_in_code as u64);
        let data_vaddr = if rw_total > 0 {
            data_ptr as usize as u64
        } else {
            rodata_vaddr
        };
        let bss_vaddr = data_vaddr + (bss_offset as u64);

        let section_vaddrs: [u64; 6] = [
            text_vaddr,
            rodata_vaddr,
            data_vaddr,
            bss_vaddr,
            data_vaddr, // tdata placeholder
            bss_vaddr,  // tbss placeholder
        ];

        // 4. Populate GOT entries with final resolved symbol addresses:
        for (sym_idx, &got_off) in got_offsets.iter().enumerate() {
            let Some(off) = got_off else { continue };
            let sym_rec = &artifact.symbols[sym_idx];
            let resolved_addr = if let Some(sec) = sym_rec.section {
                section_vaddrs[sec as usize] + (sym_rec.offset as u64)
            } else {
                ext_addrs[sym_idx].unwrap()
            };
            rodata_buf[off..off + 8].copy_from_slice(&resolved_addr.to_le_bytes());
        }

        // 5. Apply every relocation into `text_buf`, `rodata_buf`, and `data_buf`:
        let is_be = artifact.target.is_big_endian();
        for rel in &artifact.relocs {
            let sym_idx = rel.sym.index();
            let sym_rec = &artifact.symbols[sym_idx];
            let is_got = matches!(
                rel.kind,
                RelocKind::GotPcRel32
                    | RelocKind::AArch64GotPage21
                    | RelocKind::AArch64GotPageOff12Ldr64
            );

            let (target_vaddr, eff_addend) = if is_got {
                let got_off = got_offsets[sym_idx].unwrap() as u64;
                (rodata_vaddr + got_off, rel.addend)
            } else if let Some(sec) = sym_rec.section {
                (section_vaddrs[sec as usize] + (sym_rec.offset as u64), rel.addend)
            } else if let Some(tramp_off) = trampoline_offsets[sym_idx] {
                if matches!(rel.kind, RelocKind::AArch64Call26 | RelocKind::PcRel32) {
                    (text_vaddr + (tramp_off as u64), rel.addend)
                } else {
                    (ext_addrs[sym_idx].unwrap(), rel.addend)
                }
            } else {
                (ext_addrs[sym_idx].unwrap(), rel.addend)
            };

            let patch_vaddr = section_vaddrs[rel.section as usize] + (rel.offset as u64);
            let target_buf: Option<&mut [u8]> = match rel.section {
                SectionId::Text => Some(&mut text_buf),
                SectionId::Rodata => Some(&mut rodata_buf),
                SectionId::Data => Some(&mut data_buf),
                _ => None,
            };

            if let Some(buf) = target_buf {
                if !rel.kind.apply_in_place(
                    buf,
                    rel.offset as usize,
                    patch_vaddr,
                    target_vaddr,
                    eff_addend,
                    is_be,
                ) {
                    unsafe {
                        free_jit_regions(code_ptr, rx_total, data_ptr, rw_total, separate_data_mapping);
                    }
                    return Err(JitError::RelocationOverflow {
                        symbol: sym_rec.name.clone(),
                        kind: rel.kind,
                    });
                }
            }
        }

        // 6. Copy patched bytes into the mapped OS pages and transition code pages to RX:
        unsafe {
            write_and_protect_regions(
                code_ptr,
                rx_total,
                &text_buf,
                rodata_offset_in_code,
                &rodata_buf,
                data_ptr,
                &data_buf,
            )?;
        }

        // 7. Build exported/defined symbol lookup table:
        let mut symbols = BTreeMap::new();
        for sym in &artifact.symbols {
            if let Some(sec) = sym.section {
                let addr = (section_vaddrs[sec as usize] + (sym.offset as u64)) as usize;
                symbols.insert(sym.name.clone(), addr);
            }
        }

        Ok(Self {
            code_ptr,
            code_len: rx_total,
            data_ptr,
            data_len: rw_total,
            separate_data_mapping,
            symbols,
        })
    }

    /// Returns the raw address of a compiled function or data symbol by name (without `@` or `_`).
    #[inline]
    pub fn get_symbol_ptr(&self, name: &str) -> Option<*const u8> {
        self.symbols.get(name).map(|&addr| addr as *const u8)
    }

    /// Returns a typed function pointer for `name`.
    ///
    /// # Safety
    /// The caller must ensure `F` matches the exact C ABI signature of the compiled symbol
    /// and that the returned function pointer is not invoked after `self` is dropped.
    #[inline]
    pub unsafe fn get_fn<F: Copy>(&self, name: &str) -> Option<F> {
        let ptr = self.get_symbol_ptr(name)?;
        debug_assert_eq!(core::mem::size_of::<F>(), core::mem::size_of::<*const u8>());
        Some(unsafe { core::mem::transmute_copy::<*const u8, F>(&ptr) })
    }
}

impl Drop for JitModule {
    fn drop(&mut self) {
        unsafe {
            free_jit_regions(
                self.code_ptr,
                self.code_len,
                self.data_ptr,
                self.data_len,
                self.separate_data_mapping,
            );
        }
    }
}

fn emit_trampoline(buf: &mut Vec<u8>, arch: Arch, target_addr: u64) {
    match arch {
        Arch::AArch64 => {
            // `LDR X16, #8` (0x58000050)
            // `BR X16`      (0xD61F0200)
            // `.quad target_addr`
            buf.extend_from_slice(&0x5800_0050u32.to_le_bytes());
            buf.extend_from_slice(&0xD61F_0200u32.to_le_bytes());
            buf.extend_from_slice(&target_addr.to_le_bytes());
        }
        Arch::X86_64 => {
            // `JMP QWORD PTR [RIP + 0]` (FF 25 00 00 00 00)
            // `.quad target_addr`
            buf.extend_from_slice(&[0xFF, 0x25, 0x00, 0x00, 0x00, 0x00]);
            buf.extend_from_slice(&target_addr.to_le_bytes());
        }
        _ => {}
    }
}

const fn host_arch() -> Arch {
    #[cfg(target_arch = "aarch64")]
    {
        Arch::AArch64
    }
    #[cfg(target_arch = "x86_64")]
    {
        Arch::X86_64
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        Arch::X86_64
    }
}

#[inline]
fn align_up(v: usize, align: usize) -> usize {
    if align <= 1 {
        v
    } else {
        (v + align - 1) & !(align - 1)
    }
}

fn align_vec(buf: &mut Vec<u8>, align: usize, pad: u8) {
    if align > 1 {
        let rem = buf.len() % align;
        if rem != 0 {
            buf.resize(buf.len() + (align - rem), pad);
        }
    }
}

// =============================================================================
// Platform Virtual Memory & W^X Backends
// =============================================================================

#[cfg(target_os = "macos")]
fn os_page_size() -> usize {
    16384
}

#[cfg(not(target_os = "macos"))]
fn os_page_size() -> usize {
    4096
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
    fn munmap(addr: *mut u8, len: usize) -> i32;
    fn pthread_jit_write_protect_np(enabled: i32);
    fn sys_icache_invalidate(start: *const u8, len: usize);
}

#[cfg(target_os = "macos")]
fn allocate_jit_regions(rx_len: usize, rw_len: usize) -> Result<(*mut u8, *mut u8, bool), JitError> {
    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;
    const PROT_EXEC: i32 = 4;
    const MAP_PRIVATE: i32 = 0x0002;
    const MAP_ANON: i32 = 0x1000;
    const MAP_JIT: i32 = 0x0800;
    const MAP_FAILED: *mut u8 = (!0usize) as *mut u8;

    let code_ptr = unsafe {
        mmap(
            ptr::null_mut(),
            rx_len,
            PROT_READ | PROT_WRITE | PROT_EXEC,
            MAP_PRIVATE | MAP_ANON | MAP_JIT,
            -1,
            0,
        )
    };
    if code_ptr == MAP_FAILED || code_ptr.is_null() {
        return Err(JitError::MemoryAllocationFailed);
    }

    if rw_len == 0 {
        return Ok((code_ptr, ptr::null_mut(), false));
    }

    // Hint right after `code_ptr` so ADRP (±4GiB) reaches `.data`/`.bss` cleanly:
    let hint = unsafe { code_ptr.add(rx_len) };
    let data_ptr = unsafe {
        mmap(
            hint,
            rw_len,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANON,
            -1,
            0,
        )
    };
    if data_ptr == MAP_FAILED || data_ptr.is_null() {
        unsafe {
            munmap(code_ptr, rx_len);
        }
        return Err(JitError::MemoryAllocationFailed);
    }
    Ok((code_ptr, data_ptr, true))
}

#[cfg(target_os = "macos")]
unsafe fn write_and_protect_regions(
    code_ptr: *mut u8,
    rx_len: usize,
    text: &[u8],
    rodata_off: usize,
    rodata: &[u8],
    data_ptr: *mut u8,
    data: &[u8],
) -> Result<(), JitError> {
    unsafe {
        pthread_jit_write_protect_np(0);
        ptr::copy_nonoverlapping(text.as_ptr(), code_ptr, text.len());
        if !rodata.is_empty() {
            ptr::copy_nonoverlapping(rodata.as_ptr(), code_ptr.add(rodata_off), rodata.len());
        }
        pthread_jit_write_protect_np(1);
        sys_icache_invalidate(code_ptr, rx_len);
        if !data.is_empty() && !data_ptr.is_null() {
            ptr::copy_nonoverlapping(data.as_ptr(), data_ptr, data.len());
        }
    }
    Ok(())
}

#[cfg(target_os = "macos")]
unsafe fn free_jit_regions(
    code_ptr: *mut u8,
    rx_len: usize,
    data_ptr: *mut u8,
    rw_len: usize,
    separate_data: bool,
) {
    unsafe {
        if !code_ptr.is_null() && rx_len > 0 {
            munmap(code_ptr, rx_len);
        }
        if separate_data && !data_ptr.is_null() && rw_len > 0 {
            munmap(data_ptr, rw_len);
        }
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
unsafe extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
    fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
    fn munmap(addr: *mut u8, len: usize) -> i32;
}

#[cfg(all(unix, not(target_os = "macos")))]
fn allocate_jit_regions(rx_len: usize, rw_len: usize) -> Result<(*mut u8, *mut u8, bool), JitError> {
    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;
    const MAP_PRIVATE: i32 = 0x02;
    const MAP_ANON: i32 = 0x20;
    const MAP_FAILED: *mut u8 = (!0usize) as *mut u8;

    let total = rx_len + rw_len;
    let base = unsafe {
        mmap(
            ptr::null_mut(),
            total,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANON,
            -1,
            0,
        )
    };
    if base == MAP_FAILED || base.is_null() {
        return Err(JitError::MemoryAllocationFailed);
    }
    let data_ptr = if rw_len > 0 {
        unsafe { base.add(rx_len) }
    } else {
        ptr::null_mut()
    };
    Ok((base, data_ptr, false))
}

#[cfg(all(unix, not(target_os = "macos")))]
unsafe fn write_and_protect_regions(
    code_ptr: *mut u8,
    rx_len: usize,
    text: &[u8],
    rodata_off: usize,
    rodata: &[u8],
    data_ptr: *mut u8,
    data: &[u8],
) -> Result<(), JitError> {
    const PROT_READ: i32 = 1;
    const PROT_EXEC: i32 = 4;
    unsafe {
        ptr::copy_nonoverlapping(text.as_ptr(), code_ptr, text.len());
        if !rodata.is_empty() {
            ptr::copy_nonoverlapping(rodata.as_ptr(), code_ptr.add(rodata_off), rodata.len());
        }
        if !data.is_empty() && !data_ptr.is_null() {
            ptr::copy_nonoverlapping(data.as_ptr(), data_ptr, data.len());
        }
        if mprotect(code_ptr, rx_len, PROT_READ | PROT_EXEC) != 0 {
            return Err(JitError::MemoryAllocationFailed);
        }
    }
    Ok(())
}

#[cfg(all(unix, not(target_os = "macos")))]
unsafe fn free_jit_regions(
    code_ptr: *mut u8,
    rx_len: usize,
    _data_ptr: *mut u8,
    rw_len: usize,
    _separate_data: bool,
) {
    unsafe {
        if !code_ptr.is_null() && (rx_len + rw_len) > 0 {
            munmap(code_ptr, rx_len + rw_len);
        }
    }
}

#[cfg(windows)]
unsafe extern "system" {
    fn VirtualAlloc(addr: *mut u8, size: usize, alloc_type: u32, protect: u32) -> *mut u8;
    fn VirtualProtect(addr: *mut u8, size: usize, new_protect: u32, old_protect: *mut u32) -> i32;
    fn VirtualFree(addr: *mut u8, size: usize, free_type: u32) -> i32;
}

#[cfg(windows)]
fn allocate_jit_regions(rx_len: usize, rw_len: usize) -> Result<(*mut u8, *mut u8, bool), JitError> {
    const MEM_COMMIT_RESERVE: u32 = 0x3000;
    const PAGE_READWRITE: u32 = 0x04;
    let total = rx_len + rw_len;
    let base = unsafe { VirtualAlloc(ptr::null_mut(), total, MEM_COMMIT_RESERVE, PAGE_READWRITE) };
    if base.is_null() {
        return Err(JitError::MemoryAllocationFailed);
    }
    let data_ptr = if rw_len > 0 {
        unsafe { base.add(rx_len) }
    } else {
        ptr::null_mut()
    };
    Ok((base, data_ptr, false))
}

#[cfg(windows)]
unsafe fn write_and_protect_regions(
    code_ptr: *mut u8,
    rx_len: usize,
    text: &[u8],
    rodata_off: usize,
    rodata: &[u8],
    data_ptr: *mut u8,
    data: &[u8],
) -> Result<(), JitError> {
    const PAGE_EXECUTE_READ: u32 = 0x20;
    let mut old = 0u32;
    unsafe {
        ptr::copy_nonoverlapping(text.as_ptr(), code_ptr, text.len());
        if !rodata.is_empty() {
            ptr::copy_nonoverlapping(rodata.as_ptr(), code_ptr.add(rodata_off), rodata.len());
        }
        if !data.is_empty() && !data_ptr.is_null() {
            ptr::copy_nonoverlapping(data.as_ptr(), data_ptr, data.len());
        }
        if VirtualProtect(code_ptr, rx_len, PAGE_EXECUTE_READ, &mut old) == 0 {
            return Err(JitError::MemoryAllocationFailed);
        }
    }
    Ok(())
}

#[cfg(windows)]
unsafe fn free_jit_regions(
    code_ptr: *mut u8,
    _rx_len: usize,
    _data_ptr: *mut u8,
    _rw_len: usize,
    _separate_data: bool,
) {
    const MEM_RELEASE: u32 = 0x8000;
    unsafe {
        if !code_ptr.is_null() {
            VirtualFree(code_ptr, 0, MEM_RELEASE);
        }
    }
}

/// Whether `kind` is a relocation only a loader with a TLS block can honor.
const fn is_native_tls_reloc(kind: RelocKind) -> bool {
    matches!(
        kind,
        RelocKind::X86TlvPcRel32
            | RelocKind::X86GotTpoff32
            | RelocKind::AArch64TlvpPage21
            | RelocKind::AArch64TlvpPageOff12Ldr64
            | RelocKind::AArch64TlsIeGotTprelPage21
            | RelocKind::AArch64TlsIeGotTprelLo12
    )
}

/// Runtime functions the JIT supplies itself when the resolver has none.
fn builtin_symbol(name: &str) -> Option<*const u8> {
    match name {
        "__emutls_get_address" => Some(emutls::get_address as *const u8),
        _ => None,
    }
}

/// Emulated thread-locals for JIT code: `__emutls_get_address`, as libgcc and compiler-rt
/// define it. Each variable has a control block `{ size, align, index, template }`; the first
/// call from any thread gives the variable an index (never reused), and each thread keeps one
/// block per index, allocated on first use and initialized from the template (or zeroed).
mod emutls {
    use std::alloc::{alloc_zeroed, dealloc, handle_alloc_error, Layout};
    use std::cell::RefCell;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[repr(C)]
    pub(super) struct Control {
        size: usize,
        align: usize,
        index: AtomicUsize,
        template: *const u8,
    }

    static NEXT_INDEX: AtomicUsize = AtomicUsize::new(1);

    /// This thread's blocks, by index - 1; freed when the thread exits.
    struct Blocks(Vec<Option<(*mut u8, Layout)>>);

    impl Drop for Blocks {
        fn drop(&mut self) {
            for &(ptr, layout) in self.0.iter().flatten() {
                unsafe { dealloc(ptr, layout) };
            }
        }
    }

    thread_local! {
        static BLOCKS: RefCell<Blocks> = const { RefCell::new(Blocks(Vec::new())) };
    }

    pub(super) unsafe extern "C" fn get_address(control: *mut Control) -> *mut u8 {
        let control = unsafe { &*control };
        let mut index = control.index.load(Ordering::Acquire);
        if index == 0 {
            let fresh = NEXT_INDEX.fetch_add(1, Ordering::Relaxed);
            index = match control.index.compare_exchange(0, fresh, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => fresh,
                Err(winner) => winner,
            };
        }
        BLOCKS.with(|blocks| {
            let mut blocks = blocks.borrow_mut();
            if blocks.0.len() < index {
                blocks.0.resize(index, None);
            }
            let slot = &mut blocks.0[index - 1];
            if let Some((ptr, _)) = *slot {
                return ptr;
            }
            let align = control.align.max(1).next_power_of_two();
            let layout = Layout::from_size_align(control.size.max(1), align).unwrap_or_else(|_| Layout::new::<u64>());
            let ptr = unsafe { alloc_zeroed(layout) };
            if ptr.is_null() {
                handle_alloc_error(layout);
            }
            if !control.template.is_null() {
                unsafe { std::ptr::copy_nonoverlapping(control.template, ptr, control.size) };
            }
            *slot = Some((ptr, layout));
            ptr
        })
    }
}
