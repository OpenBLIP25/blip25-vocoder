//! The per-channel façade: [`Vocoder`], and the wrappers built on it.
//!
//! One [`Vocoder`] is one channel. It owns the codec state and offers the same
//! encode, decode and reset operations at every [`Rate`], so calling code does
//! not branch on the wire format. The [crate documentation](crate) draws the
//! layers underneath it.
//!
//! | Type | Use it for |
//! |---|---|
//! | [`Vocoder`] | One frame at a time: PCM ↔ wire bytes, info vectors or LLRs. |
//! | [`LiveEncoder`], [`LiveDecoder`] | Input that arrives in chunks of any size. |
//! | [`Transcoder`] | Wire frames at one rate → wire frames at another. |
//!
//! ## Allocation
//!
//! Every per-frame operation has an `_into` form that writes to a buffer the
//! caller supplies and performs no heap allocation — [`Vocoder::encode_into`],
//! [`Vocoder::decode_into`], [`Transcoder::transcode_into`] and their
//! siblings — and the live wrappers have callback forms
//! ([`LiveEncoder::push_with`], [`LiveDecoder::push_with`]) that do the same
//! for chunked input. The forms that return a `Vec` are conveniences over
//! them. [`MAX_FRAME_BYTES`] and [`FRAME_SAMPLES`] size a buffer that fits any
//! rate.
//!
//! Two qualifications. The wire layers build their transform tables on first
//! use, once per process, so the first frame through a codec allocates and no
//! later one does. And [`Vocoder::decode_soft_into`] is the exception to the
//! rule: the soft-decision FEC decoder underneath it allocates per frame.
//!
//! ```rust
//! use blip25_vocoder::vocoder::{Rate, Vocoder, FRAME_SAMPLES, MAX_FRAME_BYTES};
//!
//! let mut tx = Vocoder::new(Rate::FullRate7200x4400);
//! let mut rx = Vocoder::new(Rate::FullRate7200x4400);
//! let mut frame = [0u8; MAX_FRAME_BYTES];
//! let mut pcm = [0i16; FRAME_SAMPLES];
//!
//! for _ in 0..10 {
//!     let microphone = [0i16; FRAME_SAMPLES];
//!     let n = tx.encode_into(&microphone, &mut frame)?;
//!     rx.decode_into(&frame[..n], &mut pcm)?;
//! }
//! # Ok::<(), blip25_vocoder::vocoder::VocoderError>(())
//! ```
//!
//! ## The rate is fixed for a handle's lifetime
//!
//! [`Rate`] is chosen at construction and cannot be changed; build a new
//! handle to switch. The codec's state — predictor history, the previous
//! frame held for concealment, the enhancement filters — lives on the grid of
//! the rate that produced it, and one rate's history means nothing on
//! another's grid.
//!
//! A bridge between rates wants a [`Transcoder`], not two handles: it converts
//! in the parameter domain and keeps the source and destination state apart
//! for exactly this reason.

mod error;
mod error_rate;
mod handle;
mod live;
mod rate;
mod stats;
mod stream;
mod transcoder;
mod wire;

#[cfg(test)]
mod tests;

/// How badly the transport's FEC layer had to work on a frame, handed to the
/// codec so it can conceal errors it would otherwise be blind to.
///
/// The fields are the two words of the reference decoder's control block that
/// change its output: an error severity, and the bits that force a frame to be
/// treated as lost or muted. [`Vocoder::decode_bits`] fills one in from this
/// crate's own FEC. Supply one yourself — to
/// [`Vocoder::decode_bits_with_status`] or [`Vocoder::decode_info`] — when
/// your FEC layer, not this crate's, is what measured the channel.
pub use crate::engine::FrameStatus;

pub use error::VocoderError;
pub use handle::{Vocoder, VocoderBuilder};
pub use live::{LiveDecoder, LiveEncoder};
pub use rate::{Rate, FRAME_SAMPLES, MAX_FRAME_BYTES, MAX_INFO_VECTORS};
pub use stats::{AnalysisStats, DecodeStats, FrameDisposition, FrameStats};
pub use stream::{DecodeSoftStream, DecodeStream, EncodeStream};
pub use transcoder::{full_rate_fec_to_info_bytes, TranscodeDirection, Transcoder};
