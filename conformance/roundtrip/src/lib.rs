//! Shared code for the conformance tools in `examples/`.
//!
//! Nothing here is part of the shipped codec. The tools measure the codec
//! against the reference vocoder's test vectors, which are not redistributable,
//! and against the repository's own corpus in `tests/golden_corpus.bin`.
//!
//! * [`corpus`] finds the reference vectors and reads the repository corpus.
//! * [`io`] reads raw PCM and WAV files and writes WAV and CSV.
//! * [`dibits`] converts between wire bytes and the dibit arrays the wire
//!   layers take.
//! * [`codec`] runs whole buffers through the `Vocoder` and `Transcoder`.
//! * [`metrics`] holds the spectral-distance measures and a summary
//!   accumulator.
//! * [`reference_soft_decision`] reads the reference's soft-decision host
//!   packets (`*_sd.bit`). The shipped soft entry points take `i8` LLRs
//!   directly and do not need it.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

// The integration tests' helpers, so tools and tests share one fixture reader
// and one dibit packer. Only the parts that make sense outside `tests/` are
// re-exported below.
#[path = "../../../tests/common/mod.rs"]
mod testkit;

pub mod codec;
pub mod corpus;
pub mod io;
pub mod metrics;
pub mod reference_soft_decision;

/// Wire bytes to dibits and back, most significant bit first.
pub mod dibits {
    pub use crate::testkit::{pack_dibits as pack, unpack_dibits as unpack};
}
