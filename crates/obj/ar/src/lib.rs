#![no_std]

//! Obsidian `#![no_std]` Static Library Archive Writer (`obsidian-ar`).
//!
//! Packs relocatable object files (`.o` / `.obj`) and their exported symbol indexes into
//! standard static archives with zero external dependencies:
//! - **`ArchiveKind::Gnu`** (Linux / ELF `.a`): SVR4/GNU format with `/` big-endian symbol table and `//` long-name table.
//! - **`ArchiveKind::Bsd`** (macOS / Darwin `.a`): BSD format with `__.SYMDEF SORTED` `ranlib` table and `#1/<len>` extended names.
//! - **`ArchiveKind::Coff`** (Windows `.lib`): MSVC/COFF format with both 1st (`/`) and 2nd (`/`) linker members and `//` long-name table.

extern crate alloc;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use obsidian_ir::{Linkage, ObjFormat, Os, Target};
use obsidian_obj::{Artifact, SymbolKind};

const AR_MAGIC: &[u8; 8] = b"!<arch>\n";
const HEADER_SIZE: usize = 60;

/// Target static archive flavor.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum ArchiveKind {
    /// GNU / SVR4 Unix `.a` (Linux, ELF toolchains).
    Gnu,
    /// BSD / Darwin `.a` (macOS, iOS, Mach-O toolchains).
    Bsd,
    /// Windows COFF `.lib` (MSVC `link.exe`, `lld-link`).
    Coff,
}

impl ArchiveKind {
    /// Selects the native static archive flavor for an [`obsidian_ir::Target`].
    #[inline]
    pub const fn for_target(target: Target) -> Self {
        match target.obj_format {
            ObjFormat::MachO => Self::Bsd,
            ObjFormat::Coff => Self::Coff,
            _ => match target.os {
                Os::MacOs | Os::FreeBsd => Self::Bsd,
                Os::Windows => Self::Coff,
                _ => Self::Gnu,
            },
        }
    }
}

/// A single object file member to pack into a static archive.
#[derive(Clone, Debug)]
pub struct ArchiveMember<'a> {
    /// Member file name (e.g., `"math.o"` or `"math.obj"`).
    pub name: &'a str,
    /// Raw relocatable object bytes (`.o` / `.obj`).
    pub bytes: &'a [u8],
    /// Exported symbol names defined in this member (exact linker symbol names,
    /// e.g., with leading `_` on Darwin Mach-O — see [`exported_symbols_for_artifact`]).
    pub exported_symbols: Vec<String>,
}

/// A parsed archive member extracted from a `.a` or `.lib` archive by [`read_archive`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParsedArchiveMember {
    /// Original member filename (e.g., `"math.o"` or `"math.obj"`).
    pub name: String,
    /// Raw relocatable object file payload (`.o` or `.obj`).
    pub bytes: Vec<u8>,
    /// Exported symbol names indexed for this member in the archive's symbol directory.
    pub exported_symbols: Vec<String>,
}

/// Extracts the list of exported symbol names from an [`Artifact`], automatically applying
/// Darwin's leading `_` symbol prefix when targeting Mach-O / macOS.
pub fn exported_symbols_for_artifact(art: &Artifact) -> Vec<String> {
    let darwin_prefix = art.target.obj_format == ObjFormat::MachO || art.target.os == Os::MacOs;
    let mut syms = Vec::new();
    for s in &art.symbols {
        if s.kind == SymbolKind::Extern || s.section.is_none() {
            continue;
        }
        if matches!(s.linkage, Linkage::Export | Linkage::Weak) {
            if darwin_prefix {
                syms.push(format!("_{}", s.name));
            } else {
                syms.push(s.name.clone());
            }
        }
    }
    syms
}

/// Emits a complete static archive (`.a` or `.lib`) containing `members` and a linker symbol index.
pub fn emit_archive(kind: ArchiveKind, members: &[ArchiveMember<'_>]) -> Vec<u8> {
    match kind {
        ArchiveKind::Gnu => emit_gnu_archive(members),
        ArchiveKind::Bsd => emit_bsd_archive(members),
        ArchiveKind::Coff => emit_coff_archive(members),
    }
}

/// Writes a standard 60-byte `ar` member header into `out`.
fn write_ar_header(out: &mut Vec<u8>, name_field: &[u8; 16], size: usize) {
    out.extend_from_slice(name_field);
    // mtime (12 bytes), uid (6 bytes), gid (6 bytes), mode (8 bytes), size (10 bytes), fmag (2 bytes):
    out.extend_from_slice(b"0           "); // mtime = 0 (deterministic)
    out.extend_from_slice(b"0     ");       // uid = 0
    out.extend_from_slice(b"0     ");       // gid = 0
    out.extend_from_slice(b"100644  ");     // mode = 0644
    let mut size_buf = [b' '; 10];
    let size_str = format!("{size}");
    let sb = size_str.as_bytes();
    let copy_len = sb.len().min(10);
    size_buf[..copy_len].copy_from_slice(&sb[..copy_len]);
    out.extend_from_slice(&size_buf);
    out.extend_from_slice(b"`\n");
}

fn pad_name_16(s: &str) -> [u8; 16] {
    let mut buf = [b' '; 16];
    let b = s.as_bytes();
    let n = b.len().min(16);
    buf[..n].copy_from_slice(&b[..n]);
    buf
}

fn align_even(out: &mut Vec<u8>) {
    if (out.len() & 1) != 0 {
        out.push(b'\n');
    }
}

/// Builds a GNU/COFF long-name table (`//`) and returns `(long_names_bytes, per_member_name_fields)`.
fn build_svr4_names(members: &[ArchiveMember<'_>], use_slash_terminator: bool) -> (Vec<u8>, Vec<[u8; 16]>) {
    let mut long_table = Vec::new();
    let mut fields = Vec::with_capacity(members.len());

    for m in members {
        let max_inline = if use_slash_terminator { 15 } else { 16 };
        if m.name.len() <= max_inline {
            let mut f = [b' '; 16];
            let nb = m.name.as_bytes();
            f[..nb.len()].copy_from_slice(nb);
            if use_slash_terminator {
                f[nb.len()] = b'/';
            }
            fields.push(f);
        } else {
            let off = long_table.len();
            long_table.extend_from_slice(m.name.as_bytes());
            if use_slash_terminator {
                long_table.extend_from_slice(b"/\n");
            } else {
                long_table.push(0);
            }
            fields.push(pad_name_16(&format!("/{off}")));
        }
    }
    (long_table, fields)
}

/// Emits a GNU / SVR4 `.a` archive (`/` symbol index + optional `//` long names + members).
fn emit_gnu_archive(members: &[ArchiveMember<'_>]) -> Vec<u8> {
    let (long_table, name_fields) = build_svr4_names(members, true);

    // Collect `(member_idx, symbol_name)`:
    let mut entries: Vec<(usize, &str)> = Vec::new();
    for (idx, m) in members.iter().enumerate() {
        for sym in &m.exported_symbols {
            entries.push((idx, sym.as_str()));
        }
    }

    // Compute exact symbol table payload size so we know every member's file offset up front:
    let symtab_payload_size = if entries.is_empty() {
        0
    } else {
        let str_bytes: usize = entries.iter().map(|(_, s)| s.len() + 1).sum();
        4 + entries.len() * 4 + str_bytes
    };

    let mut cur_off = AR_MAGIC.len();
    if symtab_payload_size > 0 {
        cur_off += HEADER_SIZE + symtab_payload_size;
        if (cur_off & 1) != 0 {
            cur_off += 1;
        }
    }
    if !long_table.is_empty() {
        cur_off += HEADER_SIZE + long_table.len();
        if (cur_off & 1) != 0 {
            cur_off += 1;
        }
    }

    let mut member_offsets = Vec::with_capacity(members.len());
    for m in members {
        member_offsets.push(cur_off as u32);
        cur_off += HEADER_SIZE + m.bytes.len();
        if (cur_off & 1) != 0 {
            cur_off += 1;
        }
    }

    let mut out = Vec::with_capacity(cur_off);
    out.extend_from_slice(AR_MAGIC);

    // 1. GNU symbol table member `/`:
    if symtab_payload_size > 0 {
        write_ar_header(&mut out, &pad_name_16("/"), symtab_payload_size);
        out.extend_from_slice(&(entries.len() as u32).to_be_bytes());
        for &(m_idx, _) in &entries {
            out.extend_from_slice(&member_offsets[m_idx].to_be_bytes());
        }
        for &(_, sym) in &entries {
            out.extend_from_slice(sym.as_bytes());
            out.push(0);
        }
        align_even(&mut out);
    }

    // 2. Optional GNU long-filename table `//`:
    if !long_table.is_empty() {
        write_ar_header(&mut out, &pad_name_16("//"), long_table.len());
        out.extend_from_slice(&long_table);
        align_even(&mut out);
    }

    // 3. Regular object members:
    for (idx, m) in members.iter().enumerate() {
        debug_assert_eq!(out.len(), member_offsets[idx] as usize);
        write_ar_header(&mut out, &name_fields[idx], m.bytes.len());
        out.extend_from_slice(m.bytes);
        align_even(&mut out);
    }

    out
}

/// Emits a BSD / Darwin `.a` archive (`__.SYMDEF SORTED` + `#1/<len>` extended names + members).
fn emit_bsd_archive(members: &[ArchiveMember<'_>]) -> Vec<u8> {
    struct BsdMemberInfo {
        header_name: [u8; 16],
        ext_name: Vec<u8>,
    }

    // Collect and lexicographically sort `(symbol_name, member_idx)` for `__.SYMDEF SORTED`:
    let mut entries: Vec<(&str, usize)> = Vec::new();
    for (idx, m) in members.iter().enumerate() {
        for sym in &m.exported_symbols {
            entries.push((sym.as_str(), idx));
        }
    }
    entries.sort_by(|a, b| a.0.cmp(b.0).then(a.1.cmp(&b.1)));

    // Build BSD string table (`strtab`) and compute `ran_strx` offsets:
    let mut strtab = Vec::new();
    let mut ran_strx = Vec::with_capacity(entries.len());
    for &(sym, _) in &entries {
        ran_strx.push(strtab.len() as u32);
        strtab.extend_from_slice(sym.as_bytes());
        strtab.push(0);
    }
    while (strtab.len() % 4) != 0 {
        strtab.push(0);
    }

    // BSD `__.SYMDEF SORTED` extended name:
    let symdef_ext: &[u8] = b"__.SYMDEF SORTED\0\0\0\0"; // 20 bytes (4-byte aligned)
    let symtab_bytes_len = (entries.len() * 8) as u32;
    let symdef_payload_size = symdef_ext.len() + 4 + (symtab_bytes_len as usize) + 4 + strtab.len();

    let mut cur_off = AR_MAGIC.len();
    cur_off += HEADER_SIZE + symdef_payload_size;
    if (cur_off & 1) != 0 {
        cur_off += 1;
    }

    // Compute exact member offsets and pad each member's `#1/<len>` extended name so the
    // Mach-O payload (`cur_off + HEADER_SIZE + ext.len()`) starts on an 8-byte boundary
    // (required by Apple `ld64` / `ld-prime` for 64-bit Mach-O archives):
    let mut infos = Vec::with_capacity(members.len());
    let mut member_offsets = Vec::with_capacity(members.len());
    for m in members {
        member_offsets.push(cur_off as u32);
        let mut ext = m.name.as_bytes().to_vec();
        ext.push(0);
        while (cur_off + HEADER_SIZE + ext.len()) % 8 != 0 {
            ext.push(0);
        }
        let header_name = pad_name_16(&format!("#1/{}", ext.len()));
        let payload_len = ext.len() + m.bytes.len();
        infos.push(BsdMemberInfo {
            header_name,
            ext_name: ext,
        });
        cur_off += HEADER_SIZE + payload_len;
        if (cur_off & 1) != 0 {
            cur_off += 1;
        }
    }

    let mut out = Vec::with_capacity(cur_off);
    out.extend_from_slice(AR_MAGIC);

    // 1. `__.SYMDEF SORTED` symbol table member:
    write_ar_header(
        &mut out,
        &pad_name_16(&format!("#1/{}", symdef_ext.len())),
        symdef_payload_size,
    );
    out.extend_from_slice(symdef_ext);
    out.extend_from_slice(&symtab_bytes_len.to_le_bytes());
    for (i, &(_, m_idx)) in entries.iter().enumerate() {
        out.extend_from_slice(&ran_strx[i].to_le_bytes());
        out.extend_from_slice(&member_offsets[m_idx].to_le_bytes());
    }
    out.extend_from_slice(&(strtab.len() as u32).to_le_bytes());
    out.extend_from_slice(&strtab);
    align_even(&mut out);

    // 2. Object members:
    for (idx, m) in members.iter().enumerate() {
        debug_assert_eq!(out.len(), member_offsets[idx] as usize);
        let payload_len = infos[idx].ext_name.len() + m.bytes.len();
        write_ar_header(&mut out, &infos[idx].header_name, payload_len);
        out.extend_from_slice(&infos[idx].ext_name);
        out.extend_from_slice(m.bytes);
        align_even(&mut out);
    }

    out
}

/// Emits a Windows COFF `.lib` archive (1st linker member `/`, 2nd linker member `/`,
/// optional `//` long names, and COFF `.obj` members).
fn emit_coff_archive(members: &[ArchiveMember<'_>]) -> Vec<u8> {
    let (long_table, name_fields) = build_svr4_names(members, true);

    // Collect `(symbol_name, member_idx)` sorted lexicographically (required by COFF 2nd linker member):
    let mut entries: Vec<(&str, usize)> = Vec::new();
    for (idx, m) in members.iter().enumerate() {
        for sym in &m.exported_symbols {
            entries.push((sym.as_str(), idx));
        }
    }
    entries.sort_by(|a, b| a.0.cmp(b.0).then(a.1.cmp(&b.1)));

    let str_bytes: usize = entries.iter().map(|(s, _)| s.len() + 1).sum();
    let first_linker_size = 4 + entries.len() * 4 + str_bytes;
    let second_linker_size = 4 + members.len() * 4 + 4 + entries.len() * 2 + str_bytes;

    let mut cur_off = AR_MAGIC.len();
    cur_off += HEADER_SIZE + first_linker_size;
    if (cur_off & 1) != 0 {
        cur_off += 1;
    }
    cur_off += HEADER_SIZE + second_linker_size;
    if (cur_off & 1) != 0 {
        cur_off += 1;
    }
    if !long_table.is_empty() {
        cur_off += HEADER_SIZE + long_table.len();
        if (cur_off & 1) != 0 {
            cur_off += 1;
        }
    }

    let mut member_offsets = Vec::with_capacity(members.len());
    for m in members {
        member_offsets.push(cur_off as u32);
        cur_off += HEADER_SIZE + m.bytes.len();
        if (cur_off & 1) != 0 {
            cur_off += 1;
        }
    }

    let mut out = Vec::with_capacity(cur_off);
    out.extend_from_slice(AR_MAGIC);

    // 1. First linker member `/` (big-endian offsets):
    write_ar_header(&mut out, &pad_name_16("/"), first_linker_size);
    out.extend_from_slice(&(entries.len() as u32).to_be_bytes());
    for &(_, m_idx) in &entries {
        out.extend_from_slice(&member_offsets[m_idx].to_be_bytes());
    }
    for &(sym, _) in &entries {
        out.extend_from_slice(sym.as_bytes());
        out.push(0);
    }
    align_even(&mut out);

    // 2. Second linker member `/` (little-endian member table + 1-based sorted indices):
    write_ar_header(&mut out, &pad_name_16("/"), second_linker_size);
    out.extend_from_slice(&(members.len() as u32).to_le_bytes());
    for &off in &member_offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for &(_, m_idx) in &entries {
        out.extend_from_slice(&((m_idx + 1) as u16).to_le_bytes());
    }
    for &(sym, _) in &entries {
        out.extend_from_slice(sym.as_bytes());
        out.push(0);
    }
    align_even(&mut out);

    // 3. Optional long-names member `//`:
    if !long_table.is_empty() {
        write_ar_header(&mut out, &pad_name_16("//"), long_table.len());
        out.extend_from_slice(&long_table);
        align_even(&mut out);
    }

    // 4. COFF `.obj` members:
    for (idx, m) in members.iter().enumerate() {
        debug_assert_eq!(out.len(), member_offsets[idx] as usize);
        write_ar_header(&mut out, &name_fields[idx], m.bytes.len());
        out.extend_from_slice(m.bytes);
        align_even(&mut out);
    }

    out
}

/// Parses a GNU (`.a`), BSD/Darwin (`.a`), or Windows COFF (`.lib`) static archive,
/// returning its detected [`ArchiveKind`] along with all object members and their
/// symbol-directory exports.
pub fn read_archive(bytes: &[u8]) -> Option<(ArchiveKind, Vec<ParsedArchiveMember>)> {
    if bytes.len() < AR_MAGIC.len() || &bytes[..AR_MAGIC.len()] != AR_MAGIC {
        return None;
    }

    // Raw header entry: `(header_file_offset, raw_name_str, bsd_resolved_name, actual_payload)`
    let mut raw_entries: Vec<(usize, &str, Option<String>, &[u8])> = Vec::new();
    let mut cursor = AR_MAGIC.len();

    while cursor + HEADER_SIZE <= bytes.len() {
        let hdr_off = cursor;
        let hdr = &bytes[hdr_off..hdr_off + HEADER_SIZE];
        if &hdr[58..60] != b"`\n" {
            return None;
        }
        let raw_name = core::str::from_utf8(&hdr[0..16]).ok()?.trim_end_matches(' ');
        let size_str = core::str::from_utf8(&hdr[48..58]).ok()?.trim();
        let size = size_str.parse::<usize>().ok()?;
        let payload_start = hdr_off + HEADER_SIZE;
        let payload_end = payload_start.checked_add(size)?;
        if payload_end > bytes.len() {
            return None;
        }
        let payload = &bytes[payload_start..payload_end];

        if let Some(ext_len_str) = raw_name.strip_prefix("#1/") {
            let ext_len = ext_len_str.trim().parse::<usize>().ok()?;
            if ext_len > payload.len() {
                return None;
            }
            let name_bytes = &payload[..ext_len];
            let trimmed_name = match name_bytes.iter().position(|&b| b == 0) {
                Some(nul) => &name_bytes[..nul],
                None => name_bytes,
            };
            let ext_name = String::from(core::str::from_utf8(trimmed_name).ok()?);
            raw_entries.push((hdr_off, raw_name, Some(ext_name), &payload[ext_len..]));
        } else {
            raw_entries.push((hdr_off, raw_name, None, payload));
        }

        cursor = payload_end + (payload_end & 1);
    }

    // Check if this is a BSD archive (first entry is `__.SYMDEF` or `__.SYMDEF SORTED`):
    let is_bsd = raw_entries.first().is_some_and(|(_, raw_name, bsd_name, _)| {
        let n = bsd_name.as_deref().unwrap_or(*raw_name);
        n == "__.SYMDEF SORTED" || n == "__.SYMDEF"
    });

    if is_bsd {
        let mut sym_map: Vec<(usize, String)> = Vec::new();
        let (_, _, _, symdef_payload) = raw_entries[0];
        if symdef_payload.len() >= 8 {
            let ranlib_bytes_len =
                u32::from_le_bytes(symdef_payload[0..4].try_into().ok()?) as usize;
            if 4 + ranlib_bytes_len + 4 <= symdef_payload.len() && (ranlib_bytes_len % 8) == 0 {
                let strtab_off = 4 + ranlib_bytes_len + 4;
                let strtab_len = u32::from_le_bytes(
                    symdef_payload[4 + ranlib_bytes_len..strtab_off].try_into().ok()?,
                ) as usize;
                if strtab_off + strtab_len <= symdef_payload.len() {
                    let strtab = &symdef_payload[strtab_off..strtab_off + strtab_len];
                    let num_ranlibs = ranlib_bytes_len / 8;
                    for i in 0..num_ranlibs {
                        let base = 4 + i * 8;
                        let strx =
                            u32::from_le_bytes(symdef_payload[base..base + 4].try_into().ok()?)
                                as usize;
                        let member_off =
                            u32::from_le_bytes(symdef_payload[base + 4..base + 8].try_into().ok()?)
                                as usize;
                        if strx < strtab.len() {
                            let rest = &strtab[strx..];
                            let nul = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
                            if let Ok(s) = core::str::from_utf8(&rest[..nul]) {
                                sym_map.push((member_off, String::from(s)));
                            }
                        }
                    }
                }
            }
        }

        let mut members = Vec::with_capacity(raw_entries.len().saturating_sub(1));
        for (hdr_off, raw_name, bsd_name, payload) in raw_entries.into_iter().skip(1) {
            let name = bsd_name.unwrap_or_else(|| String::from(raw_name));
            let exported_symbols = sym_map
                .iter()
                .filter(|(off, _)| *off == hdr_off)
                .map(|(_, s)| s.clone())
                .collect();
            members.push(ParsedArchiveMember {
                name,
                bytes: payload.to_vec(),
                exported_symbols,
            });
        }
        return Some((ArchiveKind::Bsd, members));
    }

    // Distinguish COFF (two consecutive `/` linker members) from GNU (single `/` linker member):
    let has_first_slash = raw_entries.first().is_some_and(|(_, r, _, _)| *r == "/");
    let has_second_slash = raw_entries.get(1).is_some_and(|(_, r, _, _)| *r == "/");
    let kind = if has_first_slash && has_second_slash {
        ArchiveKind::Coff
    } else {
        ArchiveKind::Gnu
    };

    // Parse the first `/` symbol directory (big-endian count + big-endian member offsets + NUL strings):
    let mut sym_map: Vec<(usize, String)> = Vec::new();
    if has_first_slash {
        let (_, _, _, sym_payload) = raw_entries[0];
        if sym_payload.len() >= 4 {
            let num_syms = u32::from_be_bytes(sym_payload[0..4].try_into().ok()?) as usize;
            let offs_end = 4usize.checked_add(num_syms.checked_mul(4)?)?;
            if offs_end <= sym_payload.len() {
                let mut str_cursor = offs_end;
                for i in 0..num_syms {
                    let off_base = 4 + i * 4;
                    let member_off =
                        u32::from_be_bytes(sym_payload[off_base..off_base + 4].try_into().ok()?)
                            as usize;
                    if str_cursor < sym_payload.len() {
                        let rest = &sym_payload[str_cursor..];
                        let nul = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
                        if let Ok(s) = core::str::from_utf8(&rest[..nul]) {
                            sym_map.push((member_off, String::from(s)));
                        }
                        str_cursor += nul + 1;
                    }
                }
            }
        }
    }

    // Locate optional `//` long filename table:
    let mut long_table: &[u8] = &[];
    for &(_, raw_name, _, payload) in &raw_entries {
        if raw_name == "//" {
            long_table = payload;
            break;
        }
    }

    let skip_count = (has_first_slash as usize) + (has_second_slash as usize);
    let mut members = Vec::new();
    for (hdr_off, raw_name, _, payload) in raw_entries.into_iter().skip(skip_count) {
        if raw_name == "//" {
            continue;
        }
        let name = if let Some(off_str) = raw_name.strip_prefix('/') {
            let off = off_str.trim().parse::<usize>().ok()?;
            if off >= long_table.len() {
                return None;
            }
            let rest = &long_table[off..];
            let end = rest
                .iter()
                .position(|&b| b == b'/' || b == b'\n' || b == 0)
                .unwrap_or(rest.len());
            String::from(core::str::from_utf8(&rest[..end]).ok()?)
        } else {
            String::from(raw_name.strip_suffix('/').unwrap_or(raw_name))
        };

        let exported_symbols = sym_map
            .iter()
            .filter(|(off, _)| *off == hdr_off)
            .map(|(_, s)| s.clone())
            .collect();
        members.push(ParsedArchiveMember {
            name,
            bytes: payload.to_vec(),
            exported_symbols,
        });
    }

    Some((kind, members))
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn test_gnu_bsd_coff_archive_headers_and_symbol_tables() {
        let members = [
            ArchiveMember {
                name: "alpha.o",
                bytes: b"\x7fELFdummy_alpha",
                exported_symbols: vec![String::from("fn_alpha"), String::from("fn_shared")],
            },
            ArchiveMember {
                name: "very_long_member_name_exceeding_16_chars.o",
                bytes: b"\x7fELFdummy_beta!",
                exported_symbols: vec![String::from("fn_beta")],
            },
        ];

        // GNU archive round-trip:
        let gnu = emit_archive(ArchiveKind::Gnu, &members);
        assert_eq!(&gnu[..8], b"!<arch>\n");
        let (gnu_kind, gnu_parsed) = read_archive(&gnu).expect("read GNU archive");
        assert_eq!(gnu_kind, ArchiveKind::Gnu);
        assert_eq!(gnu_parsed.len(), 2);
        assert_eq!(gnu_parsed[0].name, "alpha.o");
        assert_eq!(gnu_parsed[0].bytes, b"\x7fELFdummy_alpha");
        assert_eq!(gnu_parsed[0].exported_symbols, vec!["fn_alpha", "fn_shared"]);
        assert_eq!(gnu_parsed[1].name, "very_long_member_name_exceeding_16_chars.o");
        assert_eq!(gnu_parsed[1].bytes, b"\x7fELFdummy_beta!");
        assert_eq!(gnu_parsed[1].exported_symbols, vec!["fn_beta"]);

        // BSD archive round-trip:
        let bsd = emit_archive(ArchiveKind::Bsd, &members);
        assert_eq!(&bsd[..8], b"!<arch>\n");
        assert!(bsd.windows(16).any(|w| w == b"__.SYMDEF SORTED"));
        let (bsd_kind, bsd_parsed) = read_archive(&bsd).expect("read BSD archive");
        assert_eq!(bsd_kind, ArchiveKind::Bsd);
        assert_eq!(bsd_parsed.len(), 2);
        assert_eq!(bsd_parsed[0].name, "alpha.o");
        assert_eq!(bsd_parsed[0].bytes, b"\x7fELFdummy_alpha");
        assert_eq!(bsd_parsed[0].exported_symbols, vec!["fn_alpha", "fn_shared"]);
        assert_eq!(bsd_parsed[1].name, "very_long_member_name_exceeding_16_chars.o");
        assert_eq!(bsd_parsed[1].bytes, b"\x7fELFdummy_beta!");
        assert_eq!(bsd_parsed[1].exported_symbols, vec!["fn_beta"]);

        // COFF archive round-trip:
        let coff = emit_archive(ArchiveKind::Coff, &members);
        assert_eq!(&coff[..8], b"!<arch>\n");
        let (coff_kind, coff_parsed) = read_archive(&coff).expect("read COFF archive");
        assert_eq!(coff_kind, ArchiveKind::Coff);
        assert_eq!(coff_parsed.len(), 2);
        assert_eq!(coff_parsed[0].name, "alpha.o");
        assert_eq!(coff_parsed[0].bytes, b"\x7fELFdummy_alpha");
        assert_eq!(coff_parsed[0].exported_symbols, vec!["fn_alpha", "fn_shared"]);
        assert_eq!(coff_parsed[1].name, "very_long_member_name_exceeding_16_chars.o");
        assert_eq!(coff_parsed[1].bytes, b"\x7fELFdummy_beta!");
        assert_eq!(coff_parsed[1].exported_symbols, vec!["fn_beta"]);
    }
}
