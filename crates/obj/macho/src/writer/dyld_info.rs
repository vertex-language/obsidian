//! Apple Mach-O dyld export trie (`LC_DYLD_INFO_ONLY` / `LC_DYLD_EXPORTS_TRIE`) and
//! modern `LC_DYLD_CHAINED_FIXUPS` payload encoders.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::*;

/// Node in a Mach-O dyld export prefix trie.
struct ExportNode {
    /// If `Some(offset)`, this node terminates an exported symbol at `offset` from `__TEXT` base.
    export_offset: Option<u64>,
    /// Outgoing `(edge_bytes, child_node_idx)` sorted lexicographically.
    children: Vec<(Vec<u8>, usize)>,
}

/// Encodes a Mach-O dyld export trie (`LC_DYLD_INFO_ONLY::export_off` / `LC_DYLD_EXPORTS_TRIE`)
/// for `(darwin_symbol_name, offset_from_image_base)` pairs (e.g., `("_add_two", 0x400)`).
pub fn encode_export_trie(exports: &[(String, u64)]) -> Vec<u8> {
    if exports.is_empty() {
        return Vec::new();
    }
    let mut nodes: Vec<ExportNode> = vec![ExportNode {
        export_offset: None,
        children: Vec::new(),
    }];

    // Insert every exported symbol into the prefix trie (1-byte steps, then compact single-child chains):
    for (name, offset) in exports {
        let mut cur = 0usize;
        for &b in name.as_bytes() {
            let next = if let Some(&(_, child_idx)) =
                nodes[cur].children.iter().find(|(edge, _)| edge.len() == 1 && edge[0] == b)
            {
                child_idx
            } else {
                let new_idx = nodes.len();
                nodes.push(ExportNode {
                    export_offset: None,
                    children: Vec::new(),
                });
                nodes[cur].children.push((vec![b], new_idx));
                new_idx
            };
            cur = next;
        }
        nodes[cur].export_offset = Some(*offset);
    }

    // Sort children lexicographically at every node (required by dyld binary/linear trie walk):
    for n in &mut nodes {
        n.children.sort_by(|a, b| a.0.cmp(&b.0));
    }

    // Compact non-terminal single-child chains into multi-byte radix edges:
    let mut stack = vec![0usize];
    while let Some(u) = stack.pop() {
        let num_c = nodes[u].children.len();
        for ci in 0..num_c {
            loop {
                let child = nodes[u].children[ci].1;
                if nodes[child].export_offset.is_none() && nodes[child].children.len() == 1 {
                    let (grand_edge, grand_idx) = nodes[child].children[0].clone();
                    nodes[u].children[ci].0.extend_from_slice(&grand_edge);
                    nodes[u].children[ci].1 = grand_idx;
                } else {
                    break;
                }
            }
            stack.push(nodes[u].children[ci].1);
        }
    }

    // Collect reachable nodes in BFS/DFS order starting from root 0:
    let mut order: Vec<usize> = Vec::new();
    let mut visited = vec![false; nodes.len()];
    let mut dfs = vec![0usize];
    while let Some(u) = dfs.pop() {
        if visited[u] {
            continue;
        }
        visited[u] = true;
        order.push(u);
        for &(_, c) in nodes[u].children.iter().rev() {
            dfs.push(c);
        }
    }

    // Fixpoint offset calculation for ULEB128 child offsets:
    let mut node_off = vec![0u64; nodes.len()];
    let mut serialized = Vec::new();
    for _ in 0..8 {
        let mut changed = false;
        let mut cur_off = 0u64;
        serialized.clear();
        for &u in &order {
            if node_off[u] != cur_off {
                node_off[u] = cur_off;
                changed = true;
            }
            let start_len = serialized.len();
            if let Some(sym_off) = nodes[u].export_offset {
                let mut payload = Vec::new();
                push_uleb128(&mut payload, 0); // EXPORT_SYMBOL_FLAGS_KIND_REGULAR
                push_uleb128(&mut payload, sym_off);
                push_uleb128(&mut serialized, payload.len() as u64);
                serialized.extend_from_slice(&payload);
            } else {
                serialized.push(0); // terminal_size = 0
            }
            serialized.push(nodes[u].children.len() as u8);
            for (edge, child_idx) in &nodes[u].children {
                serialized.extend_from_slice(edge);
                serialized.push(0); // NUL-terminated edge label
                push_uleb128(&mut serialized, node_off[*child_idx]);
            }
            cur_off += (serialized.len() - start_len) as u64;
        }
        if !changed {
            break;
        }
    }
    align_vec(&mut serialized, 8);
    serialized
}

/// Encodes a modern Apple `LC_DYLD_CHAINED_FIXUPS` payload (`dyld_chained_fixups_header` +
/// `dyld_chained_starts_in_image` + `dyld_chained_starts_in_segment` using `DYLD_CHAINED_PTR_64_OFFSET`
/// + `dyld_chained_import` table + NUL-terminated symbol names) for GOT slots starting at offset 0 of `__DATA`.
pub fn encode_chained_fixups(
    imports: &[(String, u32)],
    num_segments: u32,
    data_seg_index: usize,
    data_seg_fileoff: u64,
    page_size: u16,
) -> Vec<u8> {
    const DYLD_CHAINED_IMPORT: u32 = 1;
    const DYLD_CHAINED_PTR_64_OFFSET: u16 = 6;

    // 1. Build `dyld_chained_starts_in_segment` for `__DATA` (when imports is non-empty):
    let mut seg_starts = Vec::new();
    if !imports.is_empty() {
        let size: u32 = 24; // 22-byte header + 1 u16 page_start[0]
        push_u32(&mut seg_starts, size);
        seg_starts.extend_from_slice(&page_size.to_le_bytes());
        seg_starts.extend_from_slice(&DYLD_CHAINED_PTR_64_OFFSET.to_le_bytes());
        push_u64(&mut seg_starts, data_seg_fileoff);
        push_u32(&mut seg_starts, 0); // max_valid_pointer (0 on 64-bit)
        seg_starts.extend_from_slice(&1u16.to_le_bytes()); // page_count = 1
        seg_starts.extend_from_slice(&0u16.to_le_bytes()); // page_start[0] = 0 (first GOT slot)
    }

    // 2. Build `dyld_chained_starts_in_image`:
    let starts_in_img_hdr_size = 4 + num_segments * 4;
    let seg_starts_rel_off = align_up_u64(starts_in_img_hdr_size as u64, 4) as u32;
    let mut starts_blob = Vec::new();
    push_u32(&mut starts_blob, num_segments);
    for si in 0..(num_segments as usize) {
        if si == data_seg_index && !seg_starts.is_empty() {
            push_u32(&mut starts_blob, seg_starts_rel_off);
        } else {
            push_u32(&mut starts_blob, 0);
        }
    }
    align_vec(&mut starts_blob, 4);
    starts_blob.extend_from_slice(&seg_starts);
    align_vec(&mut starts_blob, 4);

    // 3. Build `dyld_chained_import` array (4 bytes each) + symbol strings:
    let mut sym_strings: Vec<u8> = vec![0];
    let mut import_entries: Vec<u32> = Vec::with_capacity(imports.len());
    for (name, dylib_ord) in imports {
        let name_off = sym_strings.len() as u32;
        sym_strings.extend_from_slice(name.as_bytes());
        sym_strings.push(0);
        // bit 0..8 = lib_ordinal, bit 8 = weak_import (0), bit 9..32 = name_offset
        let entry = (dylib_ord & 0xFF) | ((name_off & 0x007F_FFFF) << 9);
        import_entries.push(entry);
    }
    align_vec(&mut sym_strings, 8);

    // 4. Assemble `dyld_chained_fixups_header` (28 bytes, aligned to 32):
    let starts_offset: u32 = 32;
    let imports_offset: u32 = starts_offset + (starts_blob.len() as u32);
    let symbols_offset: u32 = imports_offset + ((import_entries.len() as u32) * 4);

    let mut out = Vec::with_capacity((symbols_offset as usize) + sym_strings.len());
    push_u32(&mut out, 0); // fixups_version = 0
    push_u32(&mut out, starts_offset);
    push_u32(&mut out, imports_offset);
    push_u32(&mut out, symbols_offset);
    push_u32(&mut out, import_entries.len() as u32);
    push_u32(&mut out, DYLD_CHAINED_IMPORT);
    push_u32(&mut out, 0); // symbols_format = 0 (uncompressed)
    push_u32(&mut out, 0); // pad to 32 bytes
    out.extend_from_slice(&starts_blob);
    for entry in import_entries {
        push_u32(&mut out, entry);
    }
    out.extend_from_slice(&sym_strings);
    align_vec(&mut out, 8);
    out
}

/// Encodes a single `DYLD_CHAINED_PTR_64_BIND` GOT slot word (`bind = 1`, `ordinal`, `next` stride in 4-byte units).
#[inline]
pub const fn chained_ptr_64_bind(ordinal: u32, next_stride_4b: u16) -> u64 {
    (1u64 << 63)
        | (((next_stride_4b as u64) & 0xFFF) << 51)
        | ((ordinal as u64) & 0x00FF_FFFF)
}
