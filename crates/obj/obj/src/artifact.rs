//! Compiled binary artifact container (`Artifact`, `SymbolRecord`, `SymbolKind`).

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use obsidian_ir::{Arch, Function, Linkage, Opcode, Os, Sym, Target, Type, Visibility};
use crate::reloc::{Reloc, SectionId};

/// Classification of a symbol inside an [`Artifact`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum SymbolKind {
    /// Executable function in `.text`.
    Function = 0,
    /// Read-only or mutable data object in `.rodata`, `.data`, or `.bss`.
    Data     = 1,
    /// Thread-local storage object in `.tdata` or `.tbss`.
    Tls      = 2,
    /// Undefined external symbol imported from another object file or shared library.
    Extern   = 3,
}

/// A defined or imported symbol inside an [`Artifact`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SymbolRecord {
    /// Unprefixed symbol name (e.g., `"max_pair_at"`, `"write"`).
    /// Note: Mach-O writers automatically prepend `'_'` (`"_max_pair_at"`) per Darwin ABI rules.
    pub name: String,
    pub kind: SymbolKind,
    pub linkage: Linkage,
    pub visibility: Visibility,
    /// Section where this symbol is defined (`None` for `SymbolKind::Extern`).
    pub section: Option<SectionId>,
    /// Byte offset from the start of `section` (`0` for `Extern`).
    pub offset: u32,
    /// Size in bytes of the function or data object (`0` for `Extern`).
    pub size: u32,
    /// Required byte alignment of the symbol (`1`, `4`, `8`, `16`, etc.).
    pub align: u32,
    /// Optional index into [`Artifact::custom_sections`] when placed in a custom linker section
    /// (`FnAttrs::section` / `SymAttrs::section`). `None` for standard sections.
    pub custom_section: Option<u16>,
    /// `true` if marked `#[used]` (`SymAttrs::used`), preventing linker dead-stripping.
    pub used: bool,
}

/// A user-defined custom linker section (`FnAttrs::section` / `SymAttrs::section`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CustomSection {
    /// Section name (e.g., `".init_array"`, `".my_sec"`, or `"__DATA,__my_sec"` on Mach-O).
    pub name: String,
    /// `true` for executable code sections (`SHF_EXECINSTR` / `S_ATTR_PURE_INSTRUCTIONS`).
    pub is_exec: bool,
    /// `true` for writable data sections (`SHF_WRITE` / `IMAGE_SCN_MEM_WRITE`).
    pub is_writable: bool,
    /// `true` if any symbol in this section is marked `used` (`S_ATTR_NO_DEAD_STRIP` on Mach-O).
    pub no_dead_strip: bool,
    /// Maximum alignment across all symbols placed into this section.
    pub align: u32,
    /// Raw serialized section contents.
    pub bytes: Vec<u8>,
}

/// Maps a machine-code byte offset inside `.text` to a source location (`file_id`, `line`, `col`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct LineRecord {
    /// Byte offset from the start of `.text`.
    pub code_offset: u32,
    /// 1-based file index into [`Artifact::source_files`].
    pub file_id: u16,
    /// 1-based source line number.
    pub line: u32,
    /// 1-based source column number (`0` = unspecified).
    pub col: u16,
}

/// Maps an unwinding call site inside a function to its landing-pad offset (for LSDA `.gcc_except_table`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct CallSiteUnwind {
    /// Byte offset of the `call`/`bl` instruction from the start of the function.
    pub call_offset: u32,
    /// Byte length of the `call`/`bl` instruction (`5` on x86-64, `4` on AArch64).
    pub call_len: u32,
    /// Byte offset of the unwind landing pad from the start of the function (`0` = no landing pad).
    pub landing_pad_offset: u32,
}

/// Architecture-neutral frame unwind record for a single compiled function in `.text`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FunctionUnwindInfo {
    /// Symbol handle of the compiled function in [`Artifact::symbols`].
    pub func_sym: Sym,
    /// Start byte offset of the function inside `.text`.
    pub code_offset: u32,
    /// Total byte length of the function's machine code.
    pub code_size: u32,
    /// Byte length of the function prologue.
    pub prologue_size: u16,
    /// Total stack bytes subtracted from `SP`/`RSP` in the prologue.
    pub stack_alloc: u32,
    /// `true` if a frame pointer (`FP`/`RBP`) was established in the prologue.
    pub uses_fp: bool,
    /// Callee-saved DWARF register numbers and their CFA-relative byte offsets `(dwarf_reg, cfa_off)`.
    pub saved_regs: Vec<(u8, i32)>,
    /// Unwinding call-site landing pad records (`CallUnwind`) inside this function.
    pub call_sites: Vec<CallSiteUnwind>,
}

/// Hardware/stack storage location of a debug parameter or local variable.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum DebugVarLocation {
    /// Byte offset relative to the function's Canonical Frame Address / Frame Pointer (`DW_OP_fbreg` / `S_DEFRANGE_FRAMEPOINTER_REL`).
    FrameOffset(i32),
    /// Hardware DWARF register number (`DW_OP_regN` / `S_DEFRANGE_REGISTER`).
    Register(u8),
}

/// Format-agnostic debug metadata for a single function parameter or local variable.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DebugVarInfo {
    /// Variable or parameter name (e.g., `"x"`, `"slot_0"`).
    pub name: String,
    /// Obsidian IR scalar/pointer/vector type.
    pub ty: Type,
    /// `true` for a formal parameter (`DW_TAG_formal_parameter`), `false` for a local (`DW_TAG_variable`).
    pub is_param: bool,
    /// 1-based file index into [`Artifact::source_files`] (`0` = unknown).
    pub decl_file: u16,
    /// 1-based declaration line number (`0` = unknown).
    pub decl_line: u32,
    /// Runtime register or frame-relative offset location.
    pub location: DebugVarLocation,
}

/// Format-agnostic debug metadata for a single compiled function (for DWARF `.debug_info` & Windows CodeView `.debug$S`/`.debug$T`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DebugFunctionInfo {
    /// Function name (e.g., `"compute_sum"`).
    pub name: String,
    /// `true` for externally visible (`Export` / `Weak`) functions.
    pub is_external: bool,
    /// Start byte offset in `.text`.
    pub code_offset: u32,
    /// Byte size of the function in `.text`.
    pub code_size: u32,
    /// 1-based file index into [`Artifact::source_files`] (`0` = unknown).
    pub decl_file: u16,
    /// 1-based declaration line number (`0` = unknown).
    pub decl_line: u32,
    /// Primary return type (`Type::Void` if none).
    pub ret_type: Type,
    /// Parameters and local variables in declaration order.
    pub vars: Vec<DebugVarInfo>,
}

impl DebugFunctionInfo {
    /// Builds a [`DebugFunctionInfo`] from an Obsidian IR [`Function`], mapping incoming
    /// parameters to their ABI argument registers/stack offsets and recording `StackSlot` locals.
    pub fn from_ir_function(
        target: Target,
        func: &Function,
        code_offset: u32,
        code_size: u32,
        first_line: Option<LineRecord>,
    ) -> Self {
        let (decl_file, decl_line) = first_line
            .map(|lr| (lr.file_id, lr.line))
            .unwrap_or((0, 0));
        let mut vars = Vec::new();

        // Map incoming parameters to ABI DWARF register numbers / stack slots:
        let is_arm64 = target.arch == Arch::AArch64;
        let is_win = target.os == Os::Windows;
        let x86_int_regs: &[u8] = if is_win {
            &[2, 1, 8, 9] // RCX, RDX, R8, R9
        } else {
            &[5, 4, 1, 2, 8, 9] // RDI, RSI, RDX, RCX, R8, R9
        };
        let mut gp_i = 0usize;
        let mut fp_i = 0usize;
        let mut stack_arg_off = 16i32;

        for (pi, &ty) in func.param_types.iter().enumerate() {
            let is_fp = matches!(ty, Type::F32 | Type::F64 | Type::V128);
            let loc = if is_arm64 {
                if is_fp && fp_i < 8 {
                    let r = 64 + (fp_i as u8); // v0..v7
                    fp_i += 1;
                    DebugVarLocation::Register(r)
                } else if !is_fp && gp_i < 8 {
                    let r = gp_i as u8; // x0..x7
                    gp_i += 1;
                    DebugVarLocation::Register(r)
                } else {
                    let off = stack_arg_off;
                    stack_arg_off += 8;
                    DebugVarLocation::FrameOffset(off)
                }
            } else if is_win {
                let slot = pi;
                if slot < 4 {
                    if is_fp {
                        DebugVarLocation::Register(17 + (slot as u8)) // xmm0..xmm3
                    } else {
                        DebugVarLocation::Register(x86_int_regs[slot])
                    }
                } else {
                    let off = 48 + ((slot - 4) as i32) * 8;
                    DebugVarLocation::FrameOffset(off)
                }
            } else if is_fp && fp_i < 8 {
                let r = 17 + (fp_i as u8); // xmm0..xmm7
                fp_i += 1;
                DebugVarLocation::Register(r)
            } else if !is_fp && gp_i < x86_int_regs.len() {
                let r = x86_int_regs[gp_i];
                gp_i += 1;
                DebugVarLocation::Register(r)
            } else {
                let off = stack_arg_off;
                stack_arg_off += 8;
                DebugVarLocation::FrameOffset(off)
            };

            vars.push(DebugVarInfo {
                name: format!("p{pi}"),
                ty,
                is_param: true,
                decl_file,
                decl_line,
                location: loc,
            });
        }

        // Record local `StackSlot` allocations as local variable DIEs:
        let mut local_off = -8i32;
        let mut slot_idx = 0usize;
        for (ii, node) in func.insts.iter().enumerate() {
            if node.op == Opcode::StackSlot {
                let sz = (node.args[0].max(1) as i32 + 7) & !7;
                local_off -= sz;
                let (vf, vl) = func
                    .locs
                    .get(ii)
                    .filter(|l| l.file_id != 0)
                    .map(|l| (l.file_id, l.line))
                    .unwrap_or((decl_file, decl_line));
                vars.push(DebugVarInfo {
                    name: format!("local_{slot_idx}"),
                    ty: Type::Ptr,
                    is_param: false,
                    decl_file: vf,
                    decl_line: vl,
                    location: DebugVarLocation::FrameOffset(local_off),
                });
                slot_idx += 1;
            }
        }

        Self {
            name: func.name.clone(),
            is_external: func.linkage != Linkage::Local,
            code_offset,
            code_size,
            decl_file,
            decl_line,
            ret_type: func.return_types.first().copied().unwrap_or(Type::Void),
            vars,
        }
    }
}

/// Format-agnostic compiled module artifact produced by `obsidian-codegen-*` and consumed by
/// `obsidian-elf`, `obsidian-macho`, `obsidian-coff`, `obsidian-dwarf`, `obsidian-ar`, `obsidian-ld`, and `obsidian-jit`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Artifact {
    /// Module name (`"buffer_mod"`).
    pub name: String,
    /// Target architecture, OS, ABI, endianness, and object format.
    pub target: Target,
    /// Executable machine code bytes (`.text` / `__TEXT,__text`).
    pub text: Vec<u8>,
    /// Read-only constant bytes (`.rodata` / `__TEXT,__const` / `.rdata`).
    pub rodata: Vec<u8>,
    /// Initialized mutable global bytes (`.data` / `__DATA,__data`).
    pub data: Vec<u8>,
    /// Total byte size of zero-initialized globals (`.bss` / `__DATA,__bss`).
    pub bss_size: u64,
    /// Initialized thread-local storage bytes (`.tdata`).
    pub tdata: Vec<u8>,
    /// Total byte size of zero-initialized thread-local storage (`.tbss`).
    pub tbss_size: u64,
    /// Symbol table indexed by [`Sym`].
    pub symbols: Vec<SymbolRecord>,
    /// Relocations to be emitted to `.o` or resolved by `obsidian-ld` / `obsidian-jit`.
    pub relocs: Vec<Reloc>,
    /// Source file paths referenced by [`LineRecord::file_id`] (1-based).
    pub source_files: Vec<String>,
    /// Instruction-level code-offset-to-source-line mappings for DWARF `.debug_line` / CodeView `DEBUG_S_LINES`.
    pub line_records: Vec<LineRecord>,
    /// Per-function debug metadata (subprograms, parameters, local variables) for DWARF `.debug_info` / CodeView.
    pub debug_functions: Vec<DebugFunctionInfo>,
    /// Per-function prologue/frame metadata for `.eh_frame` / `.pdata`/`.xdata`.
    pub unwind_records: Vec<FunctionUnwindInfo>,
    /// Optional serialized DWARF `.debug_line` section bytes (populated by `obsidian-dwarf`).
    pub debug_line: Vec<u8>,
    /// Optional serialized DWARF `.debug_info` section bytes (populated by `obsidian-dwarf`).
    pub debug_info: Vec<u8>,
    /// Optional serialized DWARF `.debug_abbrev` section bytes (populated by `obsidian-dwarf`).
    pub debug_abbrev: Vec<u8>,
    /// Optional serialized DWARF CFI `.eh_frame` section bytes (populated by `obsidian-dwarf`).
    pub eh_frame: Vec<u8>,
    /// Optional Windows x64 `.pdata` (`RUNTIME_FUNCTION` array) bytes (populated by `obsidian-dwarf`).
    pub pdata: Vec<u8>,
    /// Optional Windows x64 `.xdata` (`UNWIND_INFO` records) bytes (populated by `obsidian-dwarf`).
    pub xdata: Vec<u8>,
    /// Optional Windows CodeView `.debug$S` (symbols + line tables) bytes (populated by `obsidian-dwarf`).
    pub debug_s: Vec<u8>,
    /// Optional Windows CodeView `.debug$T` (type records) bytes (populated by `obsidian-dwarf`).
    pub debug_t: Vec<u8>,
    /// User-defined custom linker sections (`FnAttrs::section` / `SymAttrs::section`).
    pub custom_sections: Vec<CustomSection>,
    /// Relocations belonging to custom linker sections (`(custom_section_idx, reloc)`).
    pub custom_relocs: Vec<(u16, Reloc)>,
}

impl Artifact {
    /// Creates an empty [`Artifact`] for `target`.
    pub fn new(name: &str, target: Target) -> Self {
        Self {
            name: String::from(name),
            target,
            text: Vec::new(),
            rodata: Vec::new(),
            data: Vec::new(),
            bss_size: 0,
            tdata: Vec::new(),
            tbss_size: 0,
            symbols: Vec::new(),
            relocs: Vec::new(),
            source_files: Vec::new(),
            line_records: Vec::new(),
            debug_functions: Vec::new(),
            unwind_records: Vec::new(),
            debug_line: Vec::new(),
            debug_info: Vec::new(),
            debug_abbrev: Vec::new(),
            eh_frame: Vec::new(),
            pdata: Vec::new(),
            xdata: Vec::new(),
            debug_s: Vec::new(),
            debug_t: Vec::new(),
            custom_sections: Vec::new(),
            custom_relocs: Vec::new(),
        }
    }

    /// Appends a compiled function's machine bytes to `.text` (aligned to `align` using `pad_byte`)
    /// and registers its [`SymbolRecord`].
    pub fn define_function(
        &mut self,
        name: &str,
        linkage: Linkage,
        align: u32,
        pad_byte: u8,
        code_bytes: &[u8],
    ) -> Sym {
        let align = align.max(1);
        align_vec(&mut self.text, align as usize, pad_byte);
        let offset = self.text.len() as u32;
        self.text.extend_from_slice(code_bytes);
        let sym = Sym(self.symbols.len() as u32);
        self.symbols.push(SymbolRecord {
            name: String::from(name),
            kind: SymbolKind::Function,
            linkage,
            visibility: Visibility::Default,
            section: Some(SectionId::Text),
            offset,
            size: code_bytes.len() as u32,
            align,
            custom_section: None,
            used: false,
        });
        sym
    }

    /// Reserves a function [`Sym`] slot in `symbols` without appending its bytes to `.text` yet.
    /// Used to segregate `FnAttrs::cold` functions to the tail of `.text` while preserving 1:1 `Sym` indices.
    pub fn reserve_function(&mut self, name: &str, linkage: Linkage, align: u32) -> Sym {
        let sym = Sym(self.symbols.len() as u32);
        self.symbols.push(SymbolRecord {
            name: String::from(name),
            kind: SymbolKind::Function,
            linkage,
            visibility: Visibility::Default,
            section: Some(SectionId::Text),
            offset: 0,
            size: 0,
            align: align.max(1),
            custom_section: None,
            used: false,
        });
        sym
    }

    /// Places a previously reserved function symbol's machine code into `.text` and returns its base offset.
    pub fn place_reserved_function(
        &mut self,
        sym: Sym,
        align: u32,
        pad_byte: u8,
        code_bytes: &[u8],
    ) -> u32 {
        let align = align.max(1);
        align_vec(&mut self.text, align as usize, pad_byte);
        let offset = self.text.len() as u32;
        self.text.extend_from_slice(code_bytes);
        let rec = &mut self.symbols[sym.index()];
        rec.offset = offset;
        rec.size = code_bytes.len() as u32;
        rec.align = align;
        offset
    }

    /// Appends read-only constant bytes to `.rodata` and registers its [`SymbolRecord`].
    pub fn define_rodata(
        &mut self,
        name: &str,
        linkage: Linkage,
        align: u32,
        bytes: &[u8],
    ) -> Sym {
        let align = align.max(1);
        align_vec(&mut self.rodata, align as usize, 0);
        let offset = self.rodata.len() as u32;
        self.rodata.extend_from_slice(bytes);
        let sym = Sym(self.symbols.len() as u32);
        self.symbols.push(SymbolRecord {
            name: String::from(name),
            kind: SymbolKind::Data,
            linkage,
            visibility: Visibility::Default,
            section: Some(SectionId::Rodata),
            offset,
            size: bytes.len() as u32,
            align,
            custom_section: None,
            used: false,
        });
        sym
    }

    /// Appends initialized mutable global bytes to `.data` (or reserves `.bss` if all zeros)
    /// and registers its [`SymbolRecord`].
    pub fn define_data(
        &mut self,
        name: &str,
        linkage: Linkage,
        align: u32,
        bytes: &[u8],
    ) -> Sym {
        let align = align.max(1);
        if bytes.iter().all(|&b| b == 0) {
            return self.define_bss(name, linkage, align, bytes.len() as u32);
        }
        self.define_data_non_bss(name, linkage, align, bytes)
    }

    /// Appends initialized mutable global bytes directly to `.data` (even if initial bytes are zero,
    /// e.g. when relocation records patch pointers into this symbol).
    pub fn define_data_non_bss(
        &mut self,
        name: &str,
        linkage: Linkage,
        align: u32,
        bytes: &[u8],
    ) -> Sym {
        let align = align.max(1);
        align_vec(&mut self.data, align as usize, 0);
        let offset = self.data.len() as u32;
        self.data.extend_from_slice(bytes);
        let sym = Sym(self.symbols.len() as u32);
        self.symbols.push(SymbolRecord {
            name: String::from(name),
            kind: SymbolKind::Data,
            linkage,
            visibility: Visibility::Default,
            section: Some(SectionId::Data),
            offset,
            size: bytes.len() as u32,
            align,
            custom_section: None,
            used: false,
        });
        sym
    }

    /// Reserves `size` zero-initialized bytes in `.bss` and registers its [`SymbolRecord`].
    pub fn define_bss(
        &mut self,
        name: &str,
        linkage: Linkage,
        align: u32,
        size: u32,
    ) -> Sym {
        let align_u64 = (align.max(1)) as u64;
        self.bss_size = (self.bss_size + align_u64 - 1) & !(align_u64 - 1);
        let offset = self.bss_size as u32;
        self.bss_size += size as u64;
        let sym = Sym(self.symbols.len() as u32);
        self.symbols.push(SymbolRecord {
            name: String::from(name),
            kind: SymbolKind::Data,
            linkage,
            visibility: Visibility::Default,
            section: Some(SectionId::Bss),
            offset,
            size,
            align: align.max(1),
            custom_section: None,
            used: false,
        });
        sym
    }

    /// Appends thread-local data to `.tdata` (or `.tbss` if all bytes are zero) and registers its [`SymbolRecord`].
    pub fn define_tls_data(
        &mut self,
        name: &str,
        linkage: Linkage,
        align: u32,
        bytes: &[u8],
    ) -> Sym {
        if !bytes.is_empty() && bytes.iter().all(|&b| b == 0) {
            return self.define_tls_bss(name, linkage, align, bytes.len() as u32);
        }
        self.define_tls_data_non_bss(name, linkage, align, bytes)
    }

    /// Appends thread-local data unconditionally to `.tdata` (even if zero-filled, e.g. when relocations target it).
    pub fn define_tls_data_non_bss(
        &mut self,
        name: &str,
        linkage: Linkage,
        align: u32,
        bytes: &[u8],
    ) -> Sym {
        let align = align.max(1);
        align_vec(&mut self.tdata, align as usize, 0);
        let offset = self.tdata.len() as u32;
        self.tdata.extend_from_slice(bytes);
        let sym = Sym(self.symbols.len() as u32);
        self.symbols.push(SymbolRecord {
            name: String::from(name),
            kind: SymbolKind::Tls,
            linkage,
            visibility: Visibility::Default,
            section: Some(SectionId::Tdata),
            offset,
            size: bytes.len() as u32,
            align,
            custom_section: None,
            used: false,
        });
        sym
    }

    /// Reserves `size` zero-initialized bytes in `.tbss` and registers its [`SymbolRecord`].
    pub fn define_tls_bss(
        &mut self,
        name: &str,
        linkage: Linkage,
        align: u32,
        size: u32,
    ) -> Sym {
        let align_u64 = (align.max(1)) as u64;
        self.tbss_size = (self.tbss_size + align_u64 - 1) & !(align_u64 - 1);
        let offset = self.tbss_size as u32;
        self.tbss_size += size as u64;
        let sym = Sym(self.symbols.len() as u32);
        self.symbols.push(SymbolRecord {
            name: String::from(name),
            kind: SymbolKind::Tls,
            linkage,
            visibility: Visibility::Default,
            section: Some(SectionId::Tbss),
            offset,
            size,
            align: align.max(1),
            custom_section: None,
            used: false,
        });
        sym
    }

    /// Declares an undefined external symbol (`SymbolKind::Extern`, `Linkage::Extern`).
    pub fn declare_import(&mut self, name: &str) -> Sym {
        let sym = Sym(self.symbols.len() as u32);
        self.symbols.push(SymbolRecord {
            name: String::from(name),
            kind: SymbolKind::Extern,
            linkage: Linkage::Extern,
            visibility: Visibility::Default,
            section: None,
            offset: 0,
            size: 0,
            align: 1,
            custom_section: None,
            used: false,
        });
        sym
    }

    /// Appends a function or data symbol into a named custom linker section (creating the section
    /// if it does not yet exist) and returns `(sym, custom_section_idx)`.
    #[allow(clippy::too_many_arguments)]
    pub fn define_in_custom_section(
        &mut self,
        name: &str,
        linkage: Linkage,
        kind: SymbolKind,
        sec_name: &str,
        is_exec: bool,
        is_writable: bool,
        used: bool,
        align: u32,
        pad_byte: u8,
        bytes: &[u8],
    ) -> (Sym, u16) {
        let align = align.max(1);
        let csec_idx = if let Some(idx) = self
            .custom_sections
            .iter()
            .position(|s| s.name == sec_name)
        {
            let sec = &mut self.custom_sections[idx];
            sec.is_exec |= is_exec;
            sec.is_writable |= is_writable;
            sec.no_dead_strip |= used;
            sec.align = sec.align.max(align);
            idx as u16
        } else {
            let idx = self.custom_sections.len() as u16;
            self.custom_sections.push(CustomSection {
                name: String::from(sec_name),
                is_exec,
                is_writable,
                no_dead_strip: used,
                align,
                bytes: Vec::new(),
            });
            idx
        };

        let sec = &mut self.custom_sections[csec_idx as usize];
        align_vec(&mut sec.bytes, align as usize, pad_byte);
        let offset = sec.bytes.len() as u32;
        sec.bytes.extend_from_slice(bytes);

        let fallback_sec = if is_exec {
            SectionId::Text
        } else if is_writable {
            SectionId::Data
        } else {
            SectionId::Rodata
        };

        let sym = Sym(self.symbols.len() as u32);
        self.symbols.push(SymbolRecord {
            name: String::from(name),
            kind,
            linkage,
            visibility: Visibility::Default,
            section: Some(fallback_sec),
            offset,
            size: bytes.len() as u32,
            align,
            custom_section: Some(csec_idx),
            used,
        });
        (sym, csec_idx)
    }

    /// Records a relocation belonging to `custom_sections[custom_sec_idx]`.
    #[inline]
    pub fn add_custom_reloc(&mut self, custom_sec_idx: u16, reloc: Reloc) {
        self.custom_relocs.push((custom_sec_idx, reloc));
    }

    /// Records a relocation (`Reloc`) inside this artifact.
    #[inline]
    pub fn add_reloc(&mut self, reloc: Reloc) {
        self.relocs.push(reloc);
    }

    /// Returns the byte slice of `sec` (`&[]` for `Bss` / `Tbss`).
    #[inline]
    pub fn section_bytes(&self, sec: SectionId) -> &[u8] {
        match sec {
            SectionId::Text   => &self.text,
            SectionId::Rodata => &self.rodata,
            SectionId::Data   => &self.data,
            SectionId::Tdata  => &self.tdata,
            SectionId::Bss | SectionId::Tbss => &[],
        }
    }

    /// Returns a mutable byte slice for `sec` (`None` for zero-backed `Bss` / `Tbss`).
    #[inline]
    pub fn section_bytes_mut(&mut self, sec: SectionId) -> Option<&mut [u8]> {
        match sec {
            SectionId::Text   => Some(&mut self.text),
            SectionId::Rodata => Some(&mut self.rodata),
            SectionId::Data   => Some(&mut self.data),
            SectionId::Tdata  => Some(&mut self.tdata),
            SectionId::Bss | SectionId::Tbss => None,
        }
    }

    /// Resolves all internal (same-artifact defined) relocations given the base virtual address
    /// assigned to each section (`section_vaddrs[sec as usize]`).
    ///
    /// Used by `obsidian-ld` and `obsidian-jit` to link and patch code in place.
    pub fn resolve_internal_relocs(&mut self, section_vaddrs: &[u64; 6]) -> bool {
        let is_be = self.target.is_big_endian();
        for i in 0..self.relocs.len() {
            let rel = self.relocs[i];
            let sym_rec = &self.symbols[rel.sym.index()];
            let Some(target_sec) = sym_rec.section else {
                continue; // External symbol; resolved by dynamic/external linker
            };
            let target_vaddr = section_vaddrs[target_sec as usize] + (sym_rec.offset as u64);
            let patch_vaddr = section_vaddrs[rel.section as usize] + (rel.offset as u64);
            if let Some(buf) = self.section_bytes_mut(rel.section) {
                if !rel.kind.apply_in_place(
                    buf,
                    rel.offset as usize,
                    patch_vaddr,
                    target_vaddr,
                    rel.addend,
                    is_be,
                ) {
                    return false;
                }
            }
        }
        true
    }
}

fn align_vec(buf: &mut Vec<u8>, align: usize, pad_byte: u8) {
    if align > 1 {
        let rem = buf.len() % align;
        if rem != 0 {
            buf.resize(buf.len() + (align - rem), pad_byte);
        }
    }
}
