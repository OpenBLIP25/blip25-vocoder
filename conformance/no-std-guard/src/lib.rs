//! Compile-time proof that the codec core stays `no_std`.
//!
//! `blip25-vocoder` is a `std` crate, so nothing in its own build stops the
//! codec core from reaching for `std` or for an allocator. This crate mounts
//! `src/engine/mod.rs` as the root module of a `#![no_std]` crate instead: if any
//! `std::` path or `alloc` use appears in the engine, this fails to compile.
//!
//! CI builds it for a bare-metal target (`thumbv7em-none-eabi`), where `std`
//! does not exist at all and the guard cannot be satisfied by accident.
//!
//! There is no panic handler here because a `--lib` build does not need one.

#![no_std]
#![forbid(unsafe_code)]
#![allow(dead_code)]
// Nothing here consumes the engine — the whole point is that it *compiles*.
#![allow(unused_imports)]

#[path = "../../../src/engine/mod.rs"]
mod engine;
