//! [`VocoderError`]: everything a façade call can reject.

use core::fmt;

use super::Rate;

/// Errors from [`Vocoder`](super::Vocoder) and
/// [`Transcoder`](super::Transcoder) calls.
///
/// Every variant but [`Self::Quantize`] and [`Self::UnsupportedTranscode`]
/// reports a slice of the wrong length, and is returned before any codec state
/// has moved: a call that fails this way has not consumed a frame.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum VocoderError {
    /// The PCM slice was not one frame long.
    WrongPcmLength {
        /// Samples in a frame: [`FRAME_SAMPLES`](super::FRAME_SAMPLES).
        expected: usize,
        /// Samples the caller passed.
        got: usize,
    },
    /// The wire-frame slice was not one frame long.
    WrongBitsLength {
        /// Bytes in a frame: [`Rate::frame_bytes`].
        expected: usize,
        /// Bytes the caller passed.
        got: usize,
    },
    /// The info-vector slice was not one frame long.
    WrongInfoLength {
        /// Vectors in a frame: [`Rate::info_vector_count`].
        expected: usize,
        /// Vectors the caller passed.
        got: usize,
    },
    /// A transcode could not requantize the frame: the destination rate's grid
    /// rejected the parameters, or the source frame could not be dequantized.
    Quantize(String),
    /// No converter exists for the requested pair of rates.
    UnsupportedTranscode {
        /// Rate of the input frames.
        from: Rate,
        /// Rate of the output frames.
        to: Rate,
    },
    /// Soft-decision decode was requested at a rate with no FEC layer to
    /// soft-decode.
    SoftUnsupported {
        /// The info-only rate.
        rate: Rate,
    },
    /// The LLR slice was not one frame long.
    WrongSoftLength {
        /// LLRs in a frame: [`Rate::soft_frame_bits`].
        expected: usize,
        /// LLRs the caller passed.
        got: usize,
    },
    /// The output buffer handed to an `_into` call cannot hold one frame.
    OutputTooSmall {
        /// Elements one frame of output needs.
        expected: usize,
        /// Length of the buffer the caller passed.
        got: usize,
    },
}

impl fmt::Display for VocoderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WrongPcmLength { expected, got } => {
                write!(f, "expected {expected} PCM samples per frame, got {got}")
            }
            Self::WrongBitsLength { expected, got } => {
                write!(f, "expected {expected} wire bytes per frame, got {got}")
            }
            Self::WrongInfoLength { expected, got } => {
                write!(f, "expected {expected} info vectors per frame, got {got}")
            }
            Self::Quantize(msg) => write!(f, "quantize error: {msg}"),
            Self::UnsupportedTranscode { from, to } => {
                write!(f, "unsupported transcode direction: {from:?} -> {to:?}")
            }
            Self::SoftUnsupported { rate } => write!(
                f,
                "soft-decision decode not supported for {rate:?} (no FEC layer to soft-decode)"
            ),
            Self::WrongSoftLength { expected, got } => {
                write!(f, "expected {expected} soft LLRs per frame, got {got}")
            }
            Self::OutputTooSmall { expected, got } => write!(
                f,
                "output buffer holds {got} elements, one frame needs {expected}"
            ),
        }
    }
}

impl std::error::Error for VocoderError {}

/// The first `expected` elements of an output buffer, or
/// [`VocoderError::OutputTooSmall`] if it is shorter than that.
pub(super) fn front<T>(out: &mut [T], expected: usize) -> Result<&mut [T], VocoderError> {
    let got = out.len();
    out.get_mut(..expected)
        .ok_or(VocoderError::OutputTooSmall { expected, got })
}
