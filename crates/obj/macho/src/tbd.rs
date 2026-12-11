//! Reading text-based dylib stubs (`.tbd`, TAPI version 4), which the macOS
//! SDK ships in place of its libraries: a library's install name, what it
//! exports, and what it re-exports.
//!
//! Only the YAML subset Apple's stubs use is read: one `--- !tapi-tbd`
//! document per library (a stub can hold several, for the libraries its main
//! one re-exports), with top-level keys and flow sequences (`[ a, b ]`) that
//! may span lines.

use alloc::string::String;
use alloc::vec::Vec;

use obsidian_ir::Arch;

/// One library described in a `.tbd` file.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TbdLibrary {
    /// Its install name (`/usr/lib/libobjc.A.dylib`).
    pub install_name: String,
    /// The symbols it exports for the architecture asked for, Darwin-spelled
    /// (`_objc_msgSend`, `_OBJC_CLASS_$_NSObject`), sorted.
    pub exports: Vec<String>,
    /// The install names of the libraries it re-exports.
    pub reexported_libraries: Vec<String>,
}

/// Whether a TAPI target (`arm64e-macos`, `x86_64-macos`) covers `arch` on
/// macOS. As Apple's `ld` does, an `arm64` link takes the `arm64e` entries.
fn target_matches(target: &str, arch: Arch) -> bool {
    let Some((cpu, platform)) = target.split_once('-') else { return false };
    platform == "macos"
        && match arch {
            Arch::AArch64 => cpu.starts_with("arm64"),
            Arch::X86_64 => cpu == "x86_64" || cpu == "x86_64h",
            _ => false,
        }
}

/// The items of a flow sequence, unquoted.
fn flow_items(seq: &str) -> impl Iterator<Item = &str> {
    seq.split(',').map(|s| s.trim().trim_matches('\'').trim_matches('"')).filter(|s| !s.is_empty())
}

/// Reads every library a `.tbd` file describes, keeping what applies to
/// `arch` on macOS.
pub fn parse_tbd(text: &str, arch: Arch) -> Vec<TbdLibrary> {
    let mut libs = Vec::new();
    let mut lines = text.lines().peekable();
    let mut cur: Option<TbdLibrary> = None;
    // The list being read (`exports`, `reexports`, `reexported-libraries`)
    // and whether its current entry's targets include ours.
    let mut section = "";
    let mut entry_applies = false;
    while let Some(line) = lines.next() {
        if line.starts_with("--- ") {
            if let Some(lib) = cur.take() {
                libs.push(lib);
            }
            cur = Some(TbdLibrary::default());
            section = "";
            continue;
        }
        if line.starts_with("...") {
            continue;
        }
        let Some(lib) = cur.as_mut() else { continue };
        let indent = line.len() - line.trim_start().len();
        let trimmed = line.trim_start().trim_start_matches("- ");
        let Some((key, rest)) = trimmed.split_once(':') else { continue };
        let key = key.trim();
        let mut value = String::from(rest.trim());
        // A flow sequence continues until its `]`.
        if value.starts_with('[') {
            while !value.ends_with(']') {
                match lines.next() {
                    Some(more) => {
                        value.push(' ');
                        value.push_str(more.trim());
                    }
                    None => break,
                }
            }
            value = String::from(value.trim_start_matches('[').trim_end_matches(']'));
        }
        if indent == 0 {
            section = match key {
                "exports" => "exports",
                "reexports" => "reexports",
                "reexported-libraries" => "reexported-libraries",
                _ => "",
            };
            if key == "install-name" {
                lib.install_name = String::from(value.trim_matches('\'').trim_matches('"'));
            }
            continue;
        }
        if section.is_empty() {
            continue;
        }
        match key {
            "targets" => entry_applies = flow_items(&value).any(|t| target_matches(t, arch)),
            _ if !entry_applies => {}
            "libraries" if section == "reexported-libraries" => {
                lib.reexported_libraries.extend(flow_items(&value).map(String::from));
            }
            "symbols" | "weak-symbols" | "thread-local-symbols" => {
                for s in flow_items(&value) {
                    if !s.starts_with("$ld$") {
                        lib.exports.push(String::from(s));
                    }
                }
            }
            "objc-classes" => {
                for c in flow_items(&value) {
                    lib.exports.push(alloc::format!("_OBJC_CLASS_$_{c}"));
                    lib.exports.push(alloc::format!("_OBJC_METACLASS_$_{c}"));
                }
            }
            "objc-eh-types" => {
                for c in flow_items(&value) {
                    lib.exports.push(alloc::format!("_OBJC_EHTYPE_$_{c}"));
                }
            }
            "objc-ivars" => {
                for c in flow_items(&value) {
                    lib.exports.push(alloc::format!("_OBJC_IVAR_$_{c}"));
                }
            }
            _ => {}
        }
    }
    if let Some(lib) = cur.take() {
        libs.push(lib);
    }
    for lib in &mut libs {
        lib.exports.sort_unstable();
        lib.exports.dedup();
    }
    libs
}

#[cfg(test)]
mod tests {
    use super::*;

    const STUB: &str = "--- !tapi-tbd
tbd-version:     4
targets:         [ x86_64-macos, arm64e-macos ]
install-name:    '/usr/lib/libdemo.dylib'
current-version: 1
reexported-libraries:
  - targets:         [ x86_64-macos, arm64e-macos ]
    libraries:       [ '/usr/lib/system/libdemo_sub.dylib' ]
exports:
  - targets:         [ x86_64-macos ]
    symbols:         [ _only_intel ]
  - targets:         [ x86_64-macos, arm64e-macos ]
    symbols:         [ _demo_a, '$ld$hide$os10.4$_demo_old',
                       _demo_b ]
    objc-classes:    [ DemoThing ]
    weak-symbols:    [ _demo_weak ]
...
--- !tapi-tbd
tbd-version:     4
targets:         [ arm64e-macos ]
install-name:    '/usr/lib/system/libdemo_sub.dylib'
exports:
  - targets:         [ arm64e-macos ]
    symbols:         [ _sub_fn ]
...
";

    #[test]
    fn reads_exports_for_the_architecture() {
        let libs = parse_tbd(STUB, Arch::AArch64);
        assert_eq!(libs.len(), 2);
        assert_eq!(libs[0].install_name, "/usr/lib/libdemo.dylib");
        assert_eq!(
            libs[0].exports,
            ["_OBJC_CLASS_$_DemoThing", "_OBJC_METACLASS_$_DemoThing", "_demo_a", "_demo_b", "_demo_weak"]
        );
        assert_eq!(libs[0].reexported_libraries, ["/usr/lib/system/libdemo_sub.dylib"]);
        assert_eq!(libs[1].exports, ["_sub_fn"]);
        let intel = parse_tbd(STUB, Arch::X86_64);
        assert!(intel[0].exports.iter().any(|s| s == "_only_intel"));
        assert!(intel[1].exports.is_empty());
    }
}
