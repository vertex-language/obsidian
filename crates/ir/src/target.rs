//! Target architecture, OS, ABI, endianness, object format, and subtarget features (`ir::Target`).

pub mod amdgpu;

pub use amdgpu::{AmdGpuFamily, AmdGpuFeatures, AmdGpuProc, AMDGPU_PROCS};

/// All hardware target families in the Obsidian compiler suite.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum Arch {
    X86_64 = 0,
    X86_32,
    AArch64,
    SystemZ,
    M68k,
    Arm,
    Thumb2,
    PowerPC64,
    Sparc64,
    Riscv64,
    Riscv32,
    LoongArch64,
    Mips64,
    Lanai,
    Arc,
    CSky,
    AmdGpu,
    NvPtx64,
    SpirV,
    DirectX,
    Ve,
    Wasm32,
    Wasm64,
    Bpf,
    Hexagon,
    Avr,
    Msp430,
    XCore,
    Xtensa,
    /// Apple GPUs: AIR, the LLVM-bitcode dialect Metal's driver compiles (`air64`).
    Air64,
}

impl Arch {
    /// Returns the canonical `.obs` target architecture name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::X86_64      => "x86_64",
            Self::X86_32      => "x86",
            Self::AArch64     => "aarch64",
            Self::SystemZ     => "systemz",
            Self::M68k        => "m68k",
            Self::Arm         => "arm",
            Self::Thumb2      => "thumb2",
            Self::PowerPC64   => "powerpc64",
            Self::Sparc64     => "sparc64",
            Self::Riscv64     => "riscv64",
            Self::Riscv32     => "riscv32",
            Self::LoongArch64 => "loongarch64",
            Self::Mips64      => "mips64",
            Self::Lanai       => "lanai",
            Self::Arc         => "arc",
            Self::CSky        => "csky",
            Self::AmdGpu      => "amdgpu",
            Self::NvPtx64     => "nvptx64",
            Self::SpirV       => "spirv",
            Self::DirectX     => "dxil",
            Self::Ve          => "ve",
            Self::Wasm32      => "wasm32",
            Self::Wasm64      => "wasm64",
            Self::Bpf         => "bpf",
            Self::Hexagon     => "hexagon",
            Self::Avr         => "avr",
            Self::Msp430      => "msp430",
            Self::XCore       => "xcore",
            Self::Xtensa      => "xtensa",
            Self::Air64       => "air64",
        }
    }

    /// Returns `true` for GPU targets, whose modules hold kernels and `gpu.*` operations.
    #[inline]
    pub const fn is_gpu(self) -> bool {
        matches!(self, Self::Air64 | Self::AmdGpu | Self::NvPtx64 | Self::SpirV | Self::DirectX)
    }

    /// Returns the hardware pointer width in bits (`16`, `32`, or `64`).
    #[inline]
    pub const fn default_ptr_bits(self) -> u8 {
        match self {
            Self::Avr | Self::Msp430 => 16,
            Self::X86_32
            | Self::M68k
            | Self::Arm
            | Self::Thumb2
            | Self::Riscv32
            | Self::Lanai
            | Self::Arc
            | Self::CSky
            | Self::DirectX
            | Self::Wasm32
            | Self::Hexagon
            | Self::XCore
            | Self::Xtensa => 32,
            _ => 64,
        }
    }

    /// Returns the native hardware endianness of this architecture.
    #[inline]
    pub const fn default_endian(self) -> Endian {
        match self {
            Self::SystemZ | Self::M68k | Self::Sparc64 | Self::Lanai => Endian::Big,
            _ => Endian::Little,
        }
    }
}

/// Target byte order (`little` or `big`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum Endian {
    Little = 0,
    Big    = 1,
}

impl Endian {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Little => "little",
            Self::Big    => "big",
        }
    }
}

/// Target operating system.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum Os {
    None    = 0,
    Linux   = 1,
    MacOs   = 2,
    Windows = 3,
    FreeBsd = 4,
    Ios     = 5,
    Android = 6,
    Wasi    = 7,
    /// NVIDIA's CUDA driver (`nvptx64`).
    Cuda    = 8,
    /// Apple visionOS (`xros`).
    VisionOs = 9,
    /// AMD's HSA runtime (ROCm, HIP) for `amdgpu`.
    AmdHsa = 10,
}

impl Os {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None    => "none",
            Self::Linux   => "linux",
            Self::MacOs   => "macos",
            Self::Windows => "windows",
            Self::FreeBsd => "freebsd",
            Self::Ios     => "ios",
            Self::Android => "android",
            Self::Wasi    => "wasi",
            Self::Cuda    => "cuda",
            Self::VisionOs => "visionos",
            Self::AmdHsa => "amdhsa",
        }
    }
}

/// Target ABI / environment.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum Abi {
    None   = 0,
    SysV64 = 1,
    Darwin = 2,
    Msvc   = 3,
    Gnu    = 4,
    Musl   = 5,
    Eabi   = 6,
}

impl Abi {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None   => "none",
            Self::SysV64 => "sysv64",
            Self::Darwin => "darwin",
            Self::Msvc   => "msvc",
            Self::Gnu    => "gnu",
            Self::Musl   => "musl",
            Self::Eabi   => "eabi",
        }
    }
}

/// Binary container / object format produced for the target.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum ObjFormat {
    Elf   = 0,
    MachO = 1,
    Coff  = 2,
    Wasm  = 3,
    Raw   = 4,
    /// Apple `.metallib` library (one AIR bitcode module per kernel).
    MetalLib = 5,
    /// NVIDIA PTX assembly text (`.ptx`), which the CUDA driver compiles at load.
    Ptx = 6,
    /// AMD HSA code object (`.hsaco`): machine code in an ELF shared object.
    Hsaco = 7,
}

impl ObjFormat {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Elf   => "elf",
            Self::MachO => "macho",
            Self::Coff  => "coff",
            Self::Wasm  => "wasm",
            Self::Raw   => "raw",
            Self::MetalLib => "metallib",
            Self::Ptx => "ptx",
            Self::Hsaco => "hsaco",
        }
    }
}

/// Thread-local storage lowering model (`native` vs GCC/LLVM `emulated` `__emutls_get_address`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum TlsModel {
    /// Target-native ELF (`%fs`/`TPIDR_EL0`), Mach-O (`_tlv_get_addr`), or COFF (`_tls_index`).
    #[default]
    Native = 0,
    /// Emulated TLS via `__emutls_get_address(&__emutls_v.<sym>)` and `__emutls_t.<sym>` templates.
    Emulated = 1,
}

impl TlsModel {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::Emulated => "emulated",
        }
    }
}

/// Complete target specification attached to an [`ir::Module`](crate::Module).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct Target {
    pub arch: Arch,
    pub os: Os,
    pub abi: Abi,
    pub endian: Endian,
    pub ptr_bits: u8,
    pub obj_format: ObjFormat,
    /// Architecture-specific subtarget feature bitmask (`+avx2`, `+bmi2`, `+lse`, `+sve2`, etc.).
    pub features: u64,
    /// Thread-local storage lowering model (`Native` or `Emulated`).
    pub tls_model: TlsModel,
    /// Minimum deployment OS version `(major, minor)`, or `(0, 0)` when unset.
    ///
    /// For `air64` it picks the AIR version, the triple and the `.metallib` file version. For
    /// `nvptx64` it is the highest PTX ISA version the output may use (`ptx=8.0` is `(8, 0)`).
    /// For `amdgpu` the first number is the code object version (`co=5` is `(5, 0)`).
    pub os_version: (u8, u8),
    /// The GPU model, or 0: for `nvptx64` the SM number (`75` for `sm_75`); for `amdgpu` the
    /// processor's `EF_AMDGPU_MACH_*` value (`0x41` for `gfx1100`, see [`AmdGpuProc`]).
    pub gpu: u16,
}

impl Target {
    #[inline]
    pub const fn new(arch: Arch, os: Os, abi: Abi, obj_format: ObjFormat) -> Self {
        let tls_model = match os {
            Os::Android => TlsModel::Emulated,
            _ => TlsModel::Native,
        };
        Self {
            arch,
            os,
            abi,
            endian: arch.default_endian(),
            ptr_bits: arch.default_ptr_bits(),
            obj_format,
            features: 0,
            tls_model,
            os_version: (0, 0),
            gpu: 0,
        }
    }

    /// `target arch=x86_64, os=linux, abi=sysv64` (ELF64 Little-Endian).
    #[inline]
    pub const fn x86_64_linux() -> Self {
        Self::new(Arch::X86_64, Os::Linux, Abi::SysV64, ObjFormat::Elf)
    }

    /// `target arch=x86_64, os=macos, abi=darwin` (Mach-O 64 Little-Endian).
    #[inline]
    pub const fn x86_64_macos() -> Self {
        Self::new(Arch::X86_64, Os::MacOs, Abi::Darwin, ObjFormat::MachO)
    }

    /// `target arch=x86_64, os=windows, abi=msvc` (PE32+/COFF Little-Endian).
    #[inline]
    pub const fn x86_64_windows() -> Self {
        Self::new(Arch::X86_64, Os::Windows, Abi::Msvc, ObjFormat::Coff)
    }

    /// `target arch=aarch64, os=macos, abi=darwin` (Mach-O 64 ARM64).
    #[inline]
    pub const fn aarch64_macos() -> Self {
        Self::new(Arch::AArch64, Os::MacOs, Abi::Darwin, ObjFormat::MachO)
    }

    /// `target arch=aarch64, os=linux, abi=gnu` (ELF64 ARM64).
    #[inline]
    pub const fn aarch64_linux() -> Self {
        Self::new(Arch::AArch64, Os::Linux, Abi::Gnu, ObjFormat::Elf)
    }

    /// `target arch=aarch64, os=windows, abi=msvc` (PE32+/COFF ARM64).
    #[inline]
    pub const fn aarch64_windows() -> Self {
        Self::new(Arch::AArch64, Os::Windows, Abi::Msvc, ObjFormat::Coff)
    }

    /// `target arch=aarch64, os=android, abi=gnu, tls=emulated` (ELF64 Android ARM64).
    #[inline]
    pub const fn aarch64_android() -> Self {
        Self::new(Arch::AArch64, Os::Android, Abi::Gnu, ObjFormat::Elf)
    }

    /// `target arch=x86_64, os=android, abi=sysv64, tls=emulated` (ELF64 Android x86-64).
    #[inline]
    pub const fn x86_64_android() -> Self {
        Self::new(Arch::X86_64, Os::Android, Abi::SysV64, ObjFormat::Elf)
    }

    /// `target arch=systemz, os=linux, abi=gnu` (ELF64 Big-Endian `s390x`).
    #[inline]
    pub const fn systemz_linux() -> Self {
        Self::new(Arch::SystemZ, Os::Linux, Abi::Gnu, ObjFormat::Elf)
    }

    /// `target arch=m68k, os=none, abi=eabi` (ELF32 Big-Endian Motorola 680x0).
    #[inline]
    pub const fn m68k_bare() -> Self {
        Self::new(Arch::M68k, Os::None, Abi::Eabi, ObjFormat::Elf)
    }

    /// `target arch=riscv64, os=linux, abi=gnu` (ELF64 Little-Endian `riscv64`).
    #[inline]
    pub const fn riscv64_linux() -> Self {
        Self::new(Arch::Riscv64, Os::Linux, Abi::Gnu, ObjFormat::Elf)
    }

    /// `target arch=wasm32, os=wasi, abi=none` (WebAssembly `.wasm`).
    #[inline]
    pub const fn wasm32_wasi() -> Self {
        Self::new(Arch::Wasm32, Os::Wasi, Abi::None, ObjFormat::Wasm)
    }

    /// `target arch=air64, os=macos, os_version=MAJOR.MINOR` (Apple GPU, `.metallib`).
    #[inline]
    pub const fn air64_macos(major: u8, minor: u8) -> Self {
        Self::new(Arch::Air64, Os::MacOs, Abi::None, ObjFormat::MetalLib).with_os_version(major, minor)
    }

    /// `target arch=air64, os=ios, os_version=MAJOR.MINOR` (Apple GPU for iOS, `.metallib`).
    #[inline]
    pub const fn air64_ios(major: u8, minor: u8) -> Self {
        Self::new(Arch::Air64, Os::Ios, Abi::None, ObjFormat::MetalLib).with_os_version(major, minor)
    }

    /// `target arch=air64, os=visionos, os_version=MAJOR.MINOR` (Apple GPU for visionOS/xros, `.metallib`).
    #[inline]
    pub const fn air64_visionos(major: u8, minor: u8) -> Self {
        Self::new(Arch::Air64, Os::VisionOs, Abi::None, ObjFormat::MetalLib).with_os_version(major, minor)
    }

    /// `target arch=nvptx64, os=cuda, gpu=sm_SM[, ptx=MAJOR.MINOR]` (NVIDIA GPU, `.ptx`). A
    /// `ptx` of `(0, 0)` sets no ceiling on the PTX ISA version.
    #[inline]
    pub const fn nvptx64_cuda(sm: u16, ptx: (u8, u8)) -> Self {
        Self::new(Arch::NvPtx64, Os::Cuda, Abi::None, ObjFormat::Ptx).with_gpu(sm).with_os_version(ptx.0, ptx.1)
    }

    /// `target arch=amdgpu, os=amdhsa, gpu=PROC, co=CO` (AMD GPU, `.hsaco`). GCN and CDNA
    /// processors always get [`AmdGpuFeatures::WAVE64`]; RDNA ones get it only from `features`.
    #[inline]
    pub const fn amdgpu(proc: AmdGpuProc, features: u64, co: u8) -> Self {
        let features = if proc.family.wave64_only() { features | AmdGpuFeatures::WAVE64 } else { features };
        Self::new(Arch::AmdGpu, Os::AmdHsa, Abi::None, ObjFormat::Hsaco)
            .with_gpu(proc.mach as u16)
            .with_features(features)
            .with_os_version(co, 0)
    }

    /// The AMD processor named by `gpu`, for `amdgpu` targets.
    #[inline]
    pub fn amdgpu_proc(self) -> Option<AmdGpuProc> {
        if self.arch == Arch::AmdGpu { AmdGpuProc::from_mach(self.gpu) } else { None }
    }

    /// The hardware wave (subgroup) size: 32 or 64 on `amdgpu`, 32 on the other GPU targets.
    #[inline]
    pub const fn wave_size(self) -> u32 {
        if matches!(self.arch, Arch::AmdGpu) && self.features & AmdGpuFeatures::WAVE64 != 0 { 64 } else { 32 }
    }

    /// Returns a copy of `self` with the GPU model set (`75` for `sm_75`).
    #[inline]
    pub const fn with_gpu(mut self, gpu: u16) -> Self {
        self.gpu = gpu;
        self
    }

    /// Returns a copy of `self` with the minimum deployment OS version set.
    #[inline]
    pub const fn with_os_version(mut self, major: u8, minor: u8) -> Self {
        self.os_version = (major, minor);
        self
    }

    /// Returns a copy of `self` with the given hardware feature bitmask enabled.
    #[inline]
    pub const fn with_features(mut self, features: u64) -> Self {
        self.features |= features;
        self
    }

    /// Returns a copy of `self` using the specified [`TlsModel`] (`Native` or `Emulated`).
    #[inline]
    pub const fn with_tls_model(mut self, tls_model: TlsModel) -> Self {
        self.tls_model = tls_model;
        self
    }

    /// Returns `true` if all bits in `feature_mask` are enabled on this target.
    #[inline]
    pub const fn has_feature(self, feature_mask: u64) -> bool {
        (self.features & feature_mask) == feature_mask
    }

    /// Returns the pointer size in bytes (`2`, `4`, or `8`).
    #[inline]
    pub const fn ptr_bytes(self) -> u8 {
        self.ptr_bits / 8
    }

    /// Returns `true` if the target uses Big-Endian byte ordering.
    #[inline]
    pub const fn is_big_endian(self) -> bool {
        matches!(self.endian, Endian::Big)
    }

    /// Parses comma-separated subtarget feature flags (e.g. `"+lse,+pmull"` or `"+fma,+bmi1,+bmi2,-avx2"`)
    /// and updates `self.features`. Returns `false` if any feature name is unrecognized for `self.arch`.
    pub fn apply_feature_flags(&mut self, spec: &str) -> bool {
        for raw in spec.split(',') {
            let tok = raw.trim();
            if tok.is_empty() {
                continue;
            }
            let (enable, name) = if let Some(rest) = tok.strip_prefix('+') {
                (true, rest)
            } else if let Some(rest) = tok.strip_prefix('-') {
                (false, rest)
            } else {
                (true, tok)
            };
            if self.arch == Arch::AmdGpu {
                if !AmdGpuFeatures::apply(&mut self.features, name, enable) {
                    return false;
                }
                continue;
            }
            let bit = match self.arch {
                Arch::X86_64 | Arch::X86_32 => X86Features::from_name(name),
                Arch::AArch64 => AArch64Features::from_name(name),
                _ => None,
            };
            let Some(mask) = bit else {
                return false;
            };
            if enable {
                self.features |= mask;
            } else {
                self.features &= !mask;
            }
        }
        true
    }
}

/// Subtarget CPU feature bitflags for `x86_64` / `x86` (`Target::features`).
pub struct X86Features;

impl X86Features {
    pub const SSE4_1: u64 = 1 << 0;
    pub const SSE4_2: u64 = 1 << 1;
    pub const POPCNT: u64 = 1 << 2;
    pub const LZCNT: u64  = 1 << 3;
    pub const BMI1: u64   = 1 << 4;
    pub const BMI2: u64   = 1 << 5;
    pub const AVX: u64    = 1 << 6;
    pub const AVX2: u64   = 1 << 7;
    pub const FMA: u64    = 1 << 8;
    pub const PCLMUL: u64 = 1 << 9;

    /// `x86-64-v3` baseline (Haswell / Zen 1+): SSE4.1, SSE4.2, POPCNT, LZCNT, BMI1, BMI2, AVX, AVX2, FMA.
    pub const V3: u64 = Self::SSE4_1
        | Self::SSE4_2
        | Self::POPCNT
        | Self::LZCNT
        | Self::BMI1
        | Self::BMI2
        | Self::AVX
        | Self::AVX2
        | Self::FMA;

    /// Maps a feature name (`"avx2"`, `"fma"`, `"bmi1"`, `"bmi2"`, `"popcnt"`, `"lzcnt"`, `"pclmul"`, `"v3"`) to its bitmask.
    pub fn from_name(name: &str) -> Option<u64> {
        match name {
            "sse4.1" | "sse4_1" => Some(Self::SSE4_1),
            "sse4.2" | "sse4_2" => Some(Self::SSE4_2),
            "popcnt"            => Some(Self::POPCNT),
            "lzcnt"             => Some(Self::LZCNT),
            "bmi1" | "bmi"      => Some(Self::BMI1),
            "bmi2"              => Some(Self::BMI2),
            "avx"               => Some(Self::AVX),
            "avx2"              => Some(Self::AVX2),
            "fma"               => Some(Self::FMA),
            "pclmul" | "pclmulqdq" => Some(Self::PCLMUL),
            "v3" | "x86-64-v3"  => Some(Self::V3),
            _ => None,
        }
    }
}

/// Subtarget CPU feature bitflags for `AArch64` (`Target::features`).
pub struct AArch64Features;

impl AArch64Features {
    /// ARMv8.1 Large System Extensions (single-instruction atomics: `LDADDAL`, `SWPAL`, `CASAL`, etc.).
    pub const LSE: u64     = 1 << 0;
    /// ARMv8 Crypto 64×64→128-bit polynomial carry-less multiply (`PMULL`).
    pub const PMULL: u64   = 1 << 1;
    /// ARMv8.2 Dot Product (`UDOT` / `SDOT`).
    pub const DOTPROD: u64 = 1 << 2;
    /// ARMv8.3 Pointer Authentication (`PAC`).
    pub const PAUTH: u64   = 1 << 3;
    /// ARMv9 Scalable Vector Extension 2 (`SVE2`).
    pub const SVE2: u64    = 1 << 4;

    /// Apple Silicon (M1+) baseline: `LSE | PMULL | DOTPROD`.
    pub const APPLE_M1: u64 = Self::LSE | Self::PMULL | Self::DOTPROD;

    /// Maps a feature name (`"lse"`, `"pmull"`, `"dotprod"`, `"pauth"`, `"sve2"`, `"apple-m1"`) to its bitmask.
    pub fn from_name(name: &str) -> Option<u64> {
        match name {
            "lse"                    => Some(Self::LSE),
            "pmull" | "crypto"       => Some(Self::PMULL),
            "dotprod"                => Some(Self::DOTPROD),
            "pauth" | "pac"          => Some(Self::PAUTH),
            "sve2"                   => Some(Self::SVE2),
            "apple-m1" | "apple_m1"  => Some(Self::APPLE_M1),
            _ => None,
        }
    }
}
