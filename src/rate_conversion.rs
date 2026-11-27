//! Parametric rate conversion — bits to bits, by way of the model parameters.
//!
//! ```text
//!   bits @ rate A  →  parse  →  MbeParams  →  requantize  →  pack  →  bits @ rate B
//! ```
//!
//! Nothing is synthesised to PCM and analysed again. A frame makes one trip
//! through the parameter domain — with one measured exception, the half → full
//! tone arm, whose Eq. 206–209 magnitudes are zero on all but one or two
//! harmonics and cannot survive a log-domain quantizer. That arm measures the
//! tone's envelope through the engine's own amplitude stage instead (the
//! `tone_reanalysis` module).
//!
//! Converting this way is what keeps speech intelligible across a bridge
//! between MBE-family systems: the alternative, tandeming — decoding to PCM
//! and encoding again — stacks a second analysis error on the first, and costs
//! the most where the channel is already noisy.
//!
//! The technique is that of US7634399 (voice transcoder, expired 2025-11-07),
//! continued in US7957963.
//!
//! - [`converter`] — [`FullToHalfConverter`] and [`HalfToFullConverter`], one
//!   direction each.
//! - [`predictor`] — the cross-rate magnitude predictor both use, and the
//!   choice of mix ([`CrossRateBlend`]).
//! - [`repeater`] — the same-rate case, for regenerating a frame with its
//!   channel errors corrected.
//!
//! [`Transcoder`](crate::vocoder::Transcoder) wraps the converters behind the
//! façade's packed wire frames; the types here work in dibit symbols.

pub mod converter;
pub mod predictor;
pub mod repeater;
pub(crate) mod tone_reanalysis;

pub use converter::{ConvertError, FullToHalfConverter, HalfToFullConverter};
pub use predictor::{CrossRateBlend, CrossRatePredictorState, RHO_CROSS_RATE};
pub use repeater::{FullRateRepeater, HalfRateRepeater};
