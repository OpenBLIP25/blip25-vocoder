//! Marks this build as the `no_std` guard mount of `src/engine/`.
//!
//! The engine's `golden` and `stack` modules are `#[cfg(test)]` host harnesses
//! that use `std` for file and process I/O. When cargo compiles a test harness
//! over this crate — which `cargo build --all-targets` does regardless of
//! `test = false` — `cfg(test)` becomes true and those modules would be pulled
//! into a `#![no_std]` crate root, where they cannot compile. The engine gates
//! them on `not(no_std_guard)` so this mount never sees them.

fn main() {
    println!("cargo::rustc-check-cfg=cfg(no_std_guard)");
    println!("cargo::rustc-cfg=no_std_guard");
    println!("cargo::rerun-if-changed=build.rs");
}
