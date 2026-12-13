//! Finding the system libraries a link imports from.
//!
//! `obsidian-ld` itself never touches the filesystem; this crate does, for
//! the linker's callers. On macOS it finds a library's stub (`.tbd`) in the
//! SDK, follows the libraries it re-exports, and caches the result, since
//! some stubs (Foundation's) are megabytes of YAML. On Windows it reads the
//! export tables of the DLLs themselves.

pub mod darwin;
pub mod windows;
