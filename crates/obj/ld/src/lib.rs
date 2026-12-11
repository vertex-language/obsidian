#![no_std]
#![doc = include_str!("../README.md")]

extern crate alloc;

pub mod linker;

pub use crate::linker::{
    emit_relocatable_object, gc_unused_symbols, link_dynamic_executable,
    link_dynamic_executable_with_rpaths, link_executable, link_macho_executable, link_pie_executable,
    link_pie_executable_with_rpaths, link_shared_library, link_shared_library_with_rpaths,
    link_with_archives, merge_artifacts, read_relocatable_object, strip_artifact, DynamicLib,
    LinkError, StripMode,
};

#[cfg(test)]
mod tests;
