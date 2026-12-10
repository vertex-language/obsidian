//! Deployment target → AIR version, triple, language version, and metallib platform.

use alloc::format;
use alloc::string::String;
use obsidian_ir::Os;

use crate::AirError;

/// AIR's data layout, the same for every target.
pub const DATALAYOUT: &str = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32";

/// The oldest macOS this backend writes for.
pub const MIN_MACOS: (u8, u8) = (13, 0);
/// The oldest iOS this backend writes for.
pub const MIN_IOS: (u8, u8) = (16, 0);
/// The oldest visionOS (`xros`) this backend writes for.
pub const MIN_VISIONOS: (u8, u8) = (1, 0);

/// Measured with Xcode 27.2 `xcrun metal` + `xcrun metallib`:
/// `(min_os_version, air_version, msl_version, metallib_file_version)`.
const MACOS_VERSIONS: &[((u8, u8), (u16, u16), (u16, u16), (u16, u16))] = &[
    ((13, 0), (2, 5), (3, 0), (2, 7)),
    ((14, 0), (2, 6), (3, 1), (2, 7)),
    ((15, 0), (2, 7), (3, 2), (2, 8)),
    ((26, 0), (2, 8), (4, 0), (2, 9)),
];

const IOS_VERSIONS: &[((u8, u8), (u16, u16), (u16, u16), (u16, u16))] = &[
    ((16, 0), (2, 5), (3, 0), (2, 7)),
    ((17, 0), (2, 6), (3, 1), (2, 7)),
    ((18, 0), (2, 7), (3, 2), (2, 8)),
    ((26, 0), (2, 8), (4, 0), (2, 9)),
];

const VISIONOS_VERSIONS: &[((u8, u8), (u16, u16), (u16, u16), (u16, u16))] = &[
    ((1, 0), (2, 6), (3, 1), (2, 7)),
    ((2, 0), (2, 7), (3, 2), (2, 8)),
    ((26, 0), (2, 8), (4, 0), (2, 9)),
];

fn lookup(table: &[((u8, u8), (u16, u16), (u16, u16), (u16, u16))], ver: (u8, u8)) -> ((u16, u16), (u16, u16), (u16, u16)) {
    let mut row = (table[0].1, table[0].2, table[0].3);
    for &(min, air, msl, fv) in table {
        if ver >= min {
            row = (air, msl, fv);
        }
    }
    row
}

/// Resolves `(os_version, air_version, msl_version, metallib_file_version, platform, target_os)` for `os`.
pub fn resolve_target(
    os: Os,
    ver: (u8, u8),
) -> Result<((u8, u8), (u16, u16), (u16, u16), (u16, u16), u16, u8), AirError> {
    match os {
        Os::MacOs => {
            let v = if ver == (0, 0) { MIN_MACOS } else { ver };
            if v < MIN_MACOS {
                return Err(AirError::new(format!("macOS {}.{} is older than the oldest AIR target, 13.0", v.0, v.1)));
            }
            let (air, msl, fv) = lookup(MACOS_VERSIONS, v);
            Ok((v, air, msl, fv, 0x8001, 0x81))
        }
        Os::Ios => {
            let v = if ver == (0, 0) { MIN_IOS } else { ver };
            if v < MIN_IOS {
                return Err(AirError::new(format!("iOS {}.{} is older than the oldest AIR target, 16.0", v.0, v.1)));
            }
            let (air, msl, fv) = lookup(IOS_VERSIONS, v);
            Ok((v, air, msl, fv, 0x0001, 0x82))
        }
        Os::VisionOs => {
            let v = if ver == (0, 0) { MIN_VISIONOS } else { ver };
            if v < MIN_VISIONOS {
                return Err(AirError::new(format!("visionOS {}.{} is older than the oldest AIR target, 1.0", v.0, v.1)));
            }
            let (air, msl, fv) = lookup(VISIONOS_VERSIONS, v);
            Ok((v, air, msl, fv, 0x0001, 0x8b))
        }
        other => Err(AirError::new(format!("AIR target OS `{}` is not supported (use macos, ios, or visionos)", other.as_str()))),
    }
}

/// The AIR version for a macOS deployment target.
pub fn air_version(os: (u8, u8)) -> (u16, u16) {
    lookup(MACOS_VERSIONS, os).0
}

/// The MSL language version for a macOS deployment target.
pub fn msl_version(os: (u8, u8)) -> (u16, u16) {
    lookup(MACOS_VERSIONS, os).1
}

/// `air64_v25-apple-macosx13.0.0`.
pub fn triple(os: (u8, u8)) -> String {
    triple_for(Os::MacOs, os, air_version(os))
}

/// Target triple for macOS, iOS, or visionOS (`xros`).
pub fn triple_for(os: Os, ver: (u8, u8), air: (u16, u16)) -> String {
    let os_tag = match os {
        Os::Ios => "ios",
        Os::VisionOs => "xros",
        _ => "macosx",
    };
    format!("air64_v{}{}-apple-{os_tag}{}.{}.0", air.0, air.1, ver.0, ver.1)
}
