//! Cases built with the Rust API instead of read from `.obs` files: modules
//! too big to keep as text, and generated ones. `filetests.rs` runs them
//! through the same checks as the files.

mod fuzz;
mod wide;

use super::Built;

pub fn cases() -> Vec<Built> {
    let mut v = wide::cases();
    v.extend(fuzz::cases());
    v
}
