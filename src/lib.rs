//! # blip25-vocoder
//!
//! The P25 voice codec: four wire rates across two codecs — full rate
//! (P25 Phase 1 FDMA, `FullRate7200x4400` on air and `FullRate4400x4400`
//! info-only) and half rate (P25 Phase 2 TDMA, `HalfRate3600x2450` on air and
//! `HalfRate2450x2450` info-only) — plus parametric conversion between them.
//! Encode and decode route through a private codec core, bit-exact with the
//! reference software vocoder, wrapped here in the P25 wire formats.
//!
//! ## The two layers
//!
//! ```text
//!   PCM  <->  [ codec core ]  <->  payload bits  <->  [ wire layers ]  <->  wire bytes
//!             analysis/synthesis   49 or 88           FEC, interleave,
//!             (bit-exact)                             priority, packing
//! ```
//!
//! The codec core performs no error correction. Its one channel-quality input
//! is a [`vocoder::FrameStatus`] per frame, which drives its concealment and
//! which the wire layers derive from their FEC decode. Everything between the
//! payload bits and the air interface is the rest of the crate: framing, FEC,
//! de-interleaving, bit prioritization, erasure marking, and parameter-domain
//! rate conversion.
//!
//! The core is a private module: it is not published separately, is not a
//! dependency, and is not part of the public API. The only thing it contributes
//! to the public surface is the re-exported [`vocoder::FrameStatus`].
//!
//! The core is **patent-encumbered** and derived from the reference software
//! vocoder by reverse engineering; the wire layers are spec-derived from
//! TIA-102.BABA / BABA-A. See [`PATENT_NOTICE.md`] and [`ATTRIBUTION.md`]
//! before use.
//!
//! ## Quick start
//!
//! Most consumers want the [`vocoder::Vocoder`] façade: one handle per
//! channel, the same calls at every rate.
//!
//! ```rust
//! use blip25_vocoder::vocoder::{Rate, Vocoder};
//!
//! // A P25 Phase 1 full-rate channel: 160 samples in, 18 bytes out.
//! let mut tx = Vocoder::new(Rate::FullRate7200x4400);
//! let pcm = [0i16; 160];
//! let bits = tx.encode_pcm(&pcm)?;
//! assert_eq!(bits.len(), 18);
//!
//! // Decoding is a separate channel with its own state.
//! let mut rx = Vocoder::new(Rate::FullRate7200x4400);
//! let out = rx.decode_bits(&bits)?;
//! assert_eq!(out.len(), 160);
//! # Ok::<(), blip25_vocoder::vocoder::VocoderError>(())
//! ```
//!
//! Around that per-frame primitive:
//!
//! - **Caller-supplied buffers.** [`vocoder::Vocoder::encode_into`],
//!   [`vocoder::Vocoder::decode_into`] and the other `_into` methods do the
//!   same work without allocating; the methods above are wrappers over them.
//! - **Chunked input.** [`vocoder::LiveEncoder`] and [`vocoder::LiveDecoder`]
//!   take audio-callback or socket-sized pieces and emit whole frames.
//! - **Whole buffers.** [`vocoder::Vocoder::encode_stream`] and
//!   [`vocoder::Vocoder::decode_stream`] iterate a slice frame by frame.
//! - **Rate bridging.** [`vocoder::Transcoder`] converts wire frames between
//!   rates without going through audio.
//! - **Post-processing.** [`vocoder::VocoderBuilder`] configures the optional
//!   [`enhancement`] chain on decoded audio.
//!
//! [`INTEGRATION.md`] describes the layer boundaries a consumer is expected
//! to own.
//!
//! ## Module organization
//!
//! [`DESIGN.md`] at the repository root gives the architectural model. In
//! brief, the public API is a façade over three independent layers that meet
//! at one parameter type:
//!
//! - [`vocoder`] — the per-channel façade. **The recommended entry point.**
//! - [`mbe_params`] — the MBE model parameters, the interchange type between
//!   the wire and rate-conversion layers.
//! - [`fullrate`] (P25 Phase 1, 144-bit frames) and [`halfrate`] (P25
//!   Phase 2, 72-bit frames) — the wire formats, one module per rate. DMR and
//!   NXDN carry the same half-rate codec frame under a different interleave
//!   and enter through [`halfrate::frame`].
//! - [`rate_conversion`] — parameter-domain conversion between the two
//!   codecs' frames.
//!
//! [`fec`] holds the FEC primitives the wire formats share, and
//! [`enhancement`] the optional post-decode filter chain. `src/generated/` is
//! not a module: it holds the Annex tables (E–T), transcribed from the
//! standard and `include!`d by the wire layers that index them.
//!
//! ## Cargo features
//!
//! - `runtime-avx2` (on by default) — on x86-64, use AVX2 for the FFT and
//!   filter-bank loops when the processor has it, checked at run time. Output
//!   is identical with or without it. It is the crate's only use of `unsafe`:
//!   one call into the AVX2 copy of a loop, made after the CPU check. With the
//!   feature off the crate is compiled under `#![forbid(unsafe_code)]`.
//! - `serde` (off by default) — derive `Serialize` / `Deserialize` on
//!   the diagnostic types in [`vocoder`] ([`vocoder::Rate`],
//!   [`vocoder::FrameStats`], [`vocoder::AnalysisStats`],
//!   [`vocoder::FrameDisposition`], [`vocoder::DecodeStats`]) plus
//!   [`mbe_params::MbeParams`]. Useful for shipping stats / params over an
//!   RPC layer (gRPC / protobuf / WS) without hand-rolled converters.
//!
//! `serde` is the only optional dependency and the only thing that pulls
//! anything in; with it off, this crate has no runtime dependencies at all.
//!
//! `encode` and `decode` are accepted for compatibility and have no effect:
//! the whole API is always built, and a consumer that only decodes pays
//! nothing for the encoder it never calls.
//!
//! [`DESIGN.md`]: https://github.com/openBLIP25/blip25-vocoder/blob/main/DESIGN.md
//! [`INTEGRATION.md`]: https://github.com/openBLIP25/blip25-vocoder/blob/main/INTEGRATION.md
//! [`PATENT_NOTICE.md`]: https://github.com/openBLIP25/blip25-vocoder/blob/main/PATENT_NOTICE.md
//! [`ATTRIBUTION.md`]: https://github.com/openBLIP25/blip25-vocoder/blob/main/ATTRIBUTION.md

// Unsafe code is forbidden outright unless `runtime-avx2` is on. With it on,
// the one call that needs `unsafe` (see `avx2_dispatched!` in the engine)
// opts out of a crate-wide `deny`.
#![cfg_attr(not(feature = "runtime-avx2"), forbid(unsafe_code))]
#![cfg_attr(feature = "runtime-avx2", deny(unsafe_code))]
#![warn(missing_docs)]
#![warn(rust_2018_idioms)]
// Doc comments cross-reference crate-internal (`pub(crate)`) helpers by name;
// those links are intentional and resolve within the source. The valuable
// `broken_intra_doc_links` lint stays on to catch genuinely dead links.
#![allow(rustdoc::private_intra_doc_links)]
// The codec core. Private: the supported entry point is [`vocoder::Vocoder`],
// and the only thing from here that reaches the public API is the re-exported
// `FrameStatus`. See `src/engine/mod.rs` for why it stays `no_std`-clean.
mod engine;

mod bits;
pub mod fec;

pub mod mbe_params;

pub mod fullrate;
pub mod halfrate;

pub mod rate_conversion;

pub mod enhancement;
pub mod vocoder;
