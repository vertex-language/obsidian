//! macOS: libraries and frameworks in an SDK.

use std::collections::BTreeSet;
use std::fs;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};

use obsidian_ir::Arch;
use obsidian_macho::{parse_tbd, TbdLibrary};

/// What a link needs to know about a dylib.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dylib {
    /// Its install name, for `LC_LOAD_DYLIB`.
    pub install_name: String,
    /// What it exports, its re-exported libraries' symbols included,
    /// Darwin-spelled and sorted.
    pub exports: Vec<String>,
}

/// How a library is named.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LibKind {
    /// `-lname`: `libname.tbd` (or `.dylib`).
    Dylib,
    /// `-framework Name`: `Name.framework/Name.tbd`.
    Framework,
}

/// An SDK: the root its stubs are under.
#[derive(Clone, Debug)]
pub struct Sdk {
    pub root: PathBuf,
}

impl Sdk {
    /// Finds `name`'s stub: in `search` (the link's `-L`/`-F` directories),
    /// then in the SDK's `usr/lib` or `System/Library/Frameworks`.
    pub fn find(&self, name: &str, kind: LibKind, search: &[PathBuf]) -> Option<PathBuf> {
        let candidates: Vec<PathBuf> = match kind {
            LibKind::Dylib => {
                let mut dirs: Vec<PathBuf> = search.to_vec();
                dirs.push(self.root.join("usr/lib"));
                dirs.iter().map(|d| d.join(format!("lib{name}.tbd"))).collect()
            }
            LibKind::Framework => {
                let mut dirs: Vec<PathBuf> = search.to_vec();
                dirs.push(self.root.join("System/Library/Frameworks"));
                dirs.iter().map(|d| d.join(format!("{name}.framework/{name}.tbd"))).collect()
            }
        };
        candidates.into_iter().find(|p| p.is_file())
    }

    /// Reads the library whose stub is `tbd`, with the exports of the
    /// libraries it re-exports, keeping those in `wanted` (a link needs only
    /// its imports; Foundation alone exports some 100,000 symbols). Cached
    /// in `cache_dir`, whole and sorted, by the stub's path, size and
    /// modification time.
    pub fn load(&self, tbd: &Path, arch: Arch, cache_dir: &Path, wanted: &[&str]) -> Result<Dylib, String> {
        let meta = fs::metadata(tbd).map_err(|e| format!("{}: {e}", tbd.display()))?;
        let mut h = DefaultHasher::new();
        (tbd, meta.len(), meta.modified().ok(), arch as u8, 1u8).hash(&mut h);
        let cache = cache_dir.join(format!("{:016x}.exports", h.finish()));
        if let Ok(text) = fs::read_to_string(&cache)
            && let Some((install_name, rest)) = text.split_once('\n')
        {
            let mut exports: Vec<String> =
                wanted.iter().filter(|w| sorted_lines_contain(rest, w)).map(|w| w.to_string()).collect();
            exports.sort();
            exports.dedup();
            return Ok(Dylib { install_name: install_name.to_string(), exports });
        }
        let mut dylib = self.load_uncached(tbd, arch)?;
        let _ = fs::create_dir_all(cache_dir);
        let mut text = String::with_capacity(dylib.exports.len() * 32);
        text.push_str(&dylib.install_name);
        text.push('\n');
        for e in &dylib.exports {
            text.push_str(e);
            text.push('\n');
        }
        // Written whole and renamed, so a concurrent link never reads half.
        let tmp = cache.with_extension(format!("tmp{}", std::process::id()));
        if fs::write(&tmp, text).is_ok() {
            let _ = fs::rename(&tmp, &cache);
        }
        let all = std::mem::take(&mut dylib.exports);
        dylib.exports = wanted.iter().filter(|w| all.binary_search_by(|e| e.as_str().cmp(w)).is_ok()).map(|w| w.to_string()).collect();
        dylib.exports.sort();
        dylib.exports.dedup();
        Ok(dylib)
    }

    fn load_uncached(&self, tbd: &Path, arch: Arch) -> Result<Dylib, String> {
        let text = fs::read_to_string(tbd).map_err(|e| format!("{}: {e}", tbd.display()))?;
        let docs = parse_tbd(&text, arch);
        let Some(main) = docs.first() else {
            return Err(format!("{}: no library in the stub", tbd.display()));
        };
        let mut exports: BTreeSet<String> = BTreeSet::new();
        let mut seen: BTreeSet<String> = BTreeSet::new();
        self.collect(main, &docs, arch, &mut exports, &mut seen);
        Ok(Dylib { install_name: main.install_name.clone(), exports: exports.into_iter().collect() })
    }

    /// Adds `lib`'s exports and, recursively, those of the libraries it
    /// re-exports: described in the same stub, or in their own stub at their
    /// install name under the SDK.
    fn collect(&self, lib: &TbdLibrary, docs: &[TbdLibrary], arch: Arch, out: &mut BTreeSet<String>, seen: &mut BTreeSet<String>) {
        if !seen.insert(lib.install_name.clone()) {
            return;
        }
        out.extend(lib.exports.iter().cloned());
        for re in &lib.reexported_libraries {
            if let Some(doc) = docs.iter().find(|d| &d.install_name == re) {
                self.collect(doc, docs, arch, out, seen);
                continue;
            }
            let stub = self.root.join(re.trim_start_matches('/')).with_extension("tbd");
            let stub = if stub.is_file() {
                stub
            } else {
                // `libfoo.A.dylib` → `libfoo.A.tbd` is `with_extension`'s;
                // a framework binary has no extension: `Foo` → `Foo.tbd`.
                PathBuf::from(format!("{}.tbd", self.root.join(re.trim_start_matches('/')).display()))
            };
            if let Ok(text) = fs::read_to_string(&stub) {
                let sub = parse_tbd(&text, arch);
                if let Some(first) = sub.first() {
                    self.collect(first, &sub, arch, out, seen);
                }
            }
        }
    }
}

/// Whether `text`, lines in byte order each ending in `\n`, has the line
/// `key`: a binary search on byte offsets, so a lookup reads a few lines.
fn sorted_lines_contain(text: &str, key: &str) -> bool {
    let b = text.as_bytes();
    // Invariant: every line starting before `lo` is < key; every line
    // starting at or after `hi` is > key. Both are line starts.
    let (mut lo, mut hi) = (0usize, b.len());
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        // The line containing `mid`.
        let start = b[..mid].iter().rposition(|&c| c == b'\n').map_or(0, |i| i + 1).max(lo);
        let end = b[start..].iter().position(|&c| c == b'\n').map_or(b.len(), |i| start + i);
        match text[start..end].cmp(key) {
            std::cmp::Ordering::Equal => return true,
            std::cmp::Ordering::Less => lo = end + 1,
            std::cmp::Ordering::Greater => hi = start,
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::sorted_lines_contain;

    #[test]
    fn binary_search_finds_every_line_and_nothing_else() {
        let lines = ["_a", "_ab", "_b", "_objc_msgSend", "_printf", "_zz"];
        let text: String = lines.iter().map(|l| format!("{l}\n")).collect();
        for l in lines {
            assert!(sorted_lines_contain(&text, l), "{l}");
        }
        for l in ["", "_", "_aa", "_c", "_printf2", "_zzz", "a"] {
            assert!(!sorted_lines_contain(&text, l), "{l}");
        }
        assert!(!sorted_lines_contain("", "_a"));
        assert!(sorted_lines_contain("_only", "_only"));
    }
}
