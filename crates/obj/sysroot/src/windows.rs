//! Windows: DLLs and what they export.
//!
//! A Windows program imports each function from a named DLL. The linker
//! reads the DLLs themselves, from the link's search directories and then
//! the system directory (`%SystemRoot%\System32`), instead of import
//! libraries (`.lib`) from an SDK, so nothing has to be installed.

use std::fs;
use std::path::{Path, PathBuf};

/// What a link needs to know about a DLL.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dll {
    /// Its file name, for the import directory (`kernel32.dll`).
    pub name: String,
    /// The names it exports, sorted. Exports by ordinal only are left out.
    pub exports: Vec<String>,
}

/// The system directory: `%SystemRoot%\System32`, or the folder in
/// `OBSIDIAN_WINDOWS_SYSTEM_DIR` (a copy of one, to link Windows programs on
/// another OS).
pub fn system_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("OBSIDIAN_WINDOWS_SYSTEM_DIR") {
        return Some(PathBuf::from(dir));
    }
    if cfg!(windows) {
        let root = std::env::var_os("SystemRoot").unwrap_or_else(|| "C:\\Windows".into());
        let dir = PathBuf::from(root).join("System32");
        if dir.is_dir() {
            return Some(dir);
        }
    }
    None
}

/// `name`'s file name: `kernel32` and `kernel32.dll` are both `kernel32.dll`.
pub fn file_name(name: &str) -> String {
    let lower = name.to_ascii_lowercase();
    if lower.ends_with(".dll") || lower.ends_with(".exe") || lower.ends_with(".drv") || lower.ends_with(".sys") {
        name.to_string()
    } else {
        format!("{name}.dll")
    }
}

/// Finds the DLL `name` in `search`, then in the system directory.
pub fn find(name: &str, search: &[PathBuf]) -> Option<PathBuf> {
    let file = file_name(name);
    let mut dirs: Vec<PathBuf> = search.to_vec();
    dirs.extend(system_dir());
    dirs.into_iter().map(|d| d.join(&file)).find(|p| p.is_file())
}

/// Reads the DLL at `path`.
pub fn load(path: &Path) -> Result<Dll, String> {
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    Ok(Dll { name, exports: read_exports(&bytes)? })
}

fn u16_at(b: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(b.get(at..at + 2)?.try_into().ok()?))
}

fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

/// The names in a PE image's export table (PE32 or PE32+), sorted.
pub fn read_exports(b: &[u8]) -> Result<Vec<String>, String> {
    let bad = || "not a PE image".to_string();
    if b.get(0..2) != Some(b"MZ") {
        return Err(bad());
    }
    let pe = u32_at(b, 0x3C).ok_or_else(bad)? as usize;
    if b.get(pe..pe + 4) != Some(b"PE\0\0") {
        return Err(bad());
    }
    let coff = pe + 4;
    let num_sections = u16_at(b, coff + 2).ok_or_else(bad)? as usize;
    let opt_size = u16_at(b, coff + 16).ok_or_else(bad)? as usize;
    let opt = coff + 20;
    let dirs = match u16_at(b, opt).ok_or_else(bad)? {
        0x20B => opt + 112,
        0x10B => opt + 96,
        _ => return Err(bad()),
    };
    let export_rva = u32_at(b, dirs).ok_or_else(bad)?;
    if export_rva == 0 {
        return Ok(Vec::new());
    }
    // RVA to file offset, through the section table.
    let sections = opt + opt_size;
    let to_off = |rva: u32| -> Option<usize> {
        (0..num_sections).find_map(|i| {
            let sh = sections + i * 40;
            let vsize = u32_at(b, sh + 8)?;
            let va = u32_at(b, sh + 12)?;
            let raw_size = u32_at(b, sh + 16)?;
            let raw_ptr = u32_at(b, sh + 20)?;
            let size = vsize.max(raw_size);
            (rva >= va && rva < va + size).then(|| (raw_ptr + (rva - va)) as usize)
        })
    };
    let dir = to_off(export_rva).ok_or_else(bad)?;
    let count = u32_at(b, dir + 24).ok_or_else(bad)? as usize;
    let names = to_off(u32_at(b, dir + 32).ok_or_else(bad)?).ok_or_else(bad)?;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let Some(name_off) = u32_at(b, names + i * 4).and_then(to_off) else { continue };
        let end = b[name_off..].iter().position(|&c| c == 0).map_or(b.len(), |n| name_off + n);
        if let Ok(s) = std::str::from_utf8(&b[name_off..end]) {
            out.push(s.to_string());
        }
    }
    out.sort();
    out.dedup();
    Ok(out)
}
