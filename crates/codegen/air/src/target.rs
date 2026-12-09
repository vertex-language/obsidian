//! Deployment target → AIR version, triple and language version.

use alloc::format;
use alloc::string::String;

/// AIR's data layout, the same for every target.
pub const DATALAYOUT: &str = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32";

/// The oldest macOS this backend writes for.
pub const MIN_MACOS: (u8, u8) = (13, 0);

/// Which AIR each macOS deployment target is written in, measured with
/// `xcrun metal -target air64-apple-macosN`: the AIR version follows the OS, not the MSL
/// version. A target between two rows takes the older one; one after the last takes the last.
const AIR_VERSIONS: &[((u8, u8), (u16, u16))] =
    &[((13, 0), (2, 5)), ((14, 0), (2, 6)), ((15, 0), (2, 7)), ((26, 0), (2, 8))];

/// The AIR version for a macOS deployment target.
pub fn air_version(os: (u8, u8)) -> (u16, u16) {
    let mut v = AIR_VERSIONS[0].1;
    for &(row, air) in AIR_VERSIONS {
        if os >= row {
            v = air;
        }
    }
    v
}

/// `air64_v25-apple-macosx13.0.0`.
pub fn triple(os: (u8, u8)) -> String {
    let (major, minor) = air_version(os);
    format!("air64_v{major}{minor}-apple-macosx{}.{}.0", os.0, os.1)
}
