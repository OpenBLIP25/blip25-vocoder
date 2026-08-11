//! Conformance-side helpers for reading the reference vocoder's own vector
//! files.
//!
//! Nothing here is part of the shipped codec. [`reference_soft_decision`]
//! implements the reference's soft-decision *host packet* — the format its
//! silicon accepts channel bits in — which the conformance harness needs to
//! read `*_sd.bit` vectors, and which a chip-emulation layer would need to
//! speak the serial protocol. Neither is a concern of `blip25-vocoder`, whose
//! soft entry points ([`blip25_vocoder::vocoder::Vocoder::decode_soft`] and the
//! per-wire `decode_frame_soft`) take native `i8` LLRs directly.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod reference_soft_decision;
