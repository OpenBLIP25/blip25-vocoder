//! [`Transcoder`]: wire frames at one rate to wire frames at another.

use core::fmt;

use super::error::front;
use super::wire;
use super::{Rate, VocoderError};
use crate::rate_conversion::{ConvertError, FullToHalfConverter, HalfToFullConverter};

/// A `(from, to)` rate pair for a [`Transcoder`]. Not every pair has a
/// converter; [`Transcoder::new`] lists the ones that do.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TranscodeDirection {
    /// Rate of the input wire frames.
    pub from: Rate,
    /// Rate of the output wire frames.
    pub to: Rate,
}

impl TranscodeDirection {
    /// Pair up a source and a destination rate.
    #[inline]
    #[must_use]
    pub const fn new(from: Rate, to: Rate) -> Self {
        Self { from, to }
    }

    /// Bytes per input wire frame.
    #[inline]
    #[must_use]
    pub const fn input_frame_bytes(self) -> usize {
        self.from.frame_bytes()
    }

    /// Bytes per output wire frame.
    #[inline]
    #[must_use]
    pub const fn output_frame_bytes(self) -> usize {
        self.to.frame_bytes()
    }
}

/// Converts wire frames from one rate to another without going through audio.
///
/// Between the two codecs it runs the parameter-domain converter of
/// [`crate::rate_conversion`]: dequantize the source frame to model
/// parameters, requantize them on the destination rate's grid. No PCM is
/// synthesised and re-analysed on the way, so the result does not pay for a
/// second analysis pass. Between the FEC-bearing and info-only rates of one
/// codec it only changes the wire layer, and the info bits pass through
/// untouched.
///
/// The direction is fixed at construction. A cross-codec transcoder carries
/// state from frame to frame — both rates' quantizer predictors — so feed it
/// every frame of a stream, in order.
///
/// ```rust
/// use blip25_vocoder::vocoder::{Rate, Transcoder};
///
/// let mut tx = Transcoder::new(Rate::FullRate7200x4400, Rate::HalfRate3600x2450).unwrap();
/// let phase1_bits: [u8; 18] = [0; 18];
/// let phase2_bits = tx.transcode(&phase1_bits).unwrap();
/// assert_eq!(phase2_bits.len(), 9);
/// ```
pub struct Transcoder {
    direction: TranscodeDirection,
    path: Path,
}

/// How a transcoder gets from its source rate to its destination.
// The converters are a few kilobytes of predictor state and `Rewrap` is
// nothing; boxing them would add an allocation to save moving a `Transcoder`
// that is built once and then stays put.
#[allow(clippy::large_enum_variant)]
enum Path {
    /// Full-rate IMBE to half-rate AMBE+2, in the parameter domain.
    FullToHalf(FullToHalfConverter),
    /// Half-rate AMBE+2 to full-rate IMBE, in the parameter domain.
    HalfToFull(HalfToFullConverter),
    /// One codec, FEC added or stripped. Stateless.
    Rewrap,
}

impl Path {
    fn between(from: Rate, to: Rate) -> Option<Self> {
        use Rate::{FullRate4400x4400, FullRate7200x4400, HalfRate2450x2450, HalfRate3600x2450};
        match (from, to) {
            (FullRate7200x4400, HalfRate3600x2450) => {
                Some(Self::FullToHalf(FullToHalfConverter::new()))
            }
            (HalfRate3600x2450, FullRate7200x4400) => {
                Some(Self::HalfToFull(HalfToFullConverter::new()))
            }
            (FullRate7200x4400, FullRate4400x4400)
            | (FullRate4400x4400, FullRate7200x4400)
            | (HalfRate3600x2450, HalfRate2450x2450)
            | (HalfRate2450x2450, HalfRate3600x2450) => Some(Self::Rewrap),
            _ => None,
        }
    }
}

impl Transcoder {
    /// Open a transcoder for the `(from, to)` rate pair.
    ///
    /// Across codecs, through the parameter-domain converter:
    /// - [`Rate::FullRate7200x4400`] → [`Rate::HalfRate3600x2450`]
    /// - [`Rate::HalfRate3600x2450`] → [`Rate::FullRate7200x4400`]
    ///
    /// Within one codec, adding or stripping the FEC layer:
    /// - [`Rate::FullRate7200x4400`] ↔ [`Rate::FullRate4400x4400`]
    /// - [`Rate::HalfRate3600x2450`] ↔ [`Rate::HalfRate2450x2450`]
    ///
    /// # Errors
    ///
    /// [`VocoderError::UnsupportedTranscode`] for any other pair, including a
    /// rate paired with itself and a cross-codec pair with an info-only end.
    pub fn new(from: Rate, to: Rate) -> Result<Self, VocoderError> {
        let path =
            Path::between(from, to).ok_or(VocoderError::UnsupportedTranscode { from, to })?;
        Ok(Self {
            direction: TranscodeDirection { from, to },
            path,
        })
    }

    /// The direction this transcoder was opened in.
    #[inline]
    #[must_use]
    pub fn direction(&self) -> TranscodeDirection {
        self.direction
    }

    /// Transcode one wire frame into the front of `out`, without allocating.
    ///
    /// `frame` must be exactly [`TranscodeDirection::input_frame_bytes`]
    /// long. Returns the [`TranscodeDirection::output_frame_bytes`] written;
    /// a buffer of [`MAX_FRAME_BYTES`](super::MAX_FRAME_BYTES) fits any
    /// direction.
    ///
    /// ```rust
    /// use blip25_vocoder::vocoder::{Rate, Transcoder, MAX_FRAME_BYTES};
    ///
    /// let mut bridge = Transcoder::new(Rate::HalfRate3600x2450, Rate::FullRate7200x4400)?;
    /// let mut out = [0u8; MAX_FRAME_BYTES];
    /// let n = bridge.transcode_into(&[0u8; 9], &mut out)?;
    /// assert_eq!(n, 18);
    /// # Ok::<(), blip25_vocoder::vocoder::VocoderError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`VocoderError::WrongBitsLength`] or [`VocoderError::OutputTooSmall`]
    /// for a slice of the wrong size, before any state has moved.
    /// [`VocoderError::Quantize`] if a cross-codec conversion could not carry
    /// the frame — its message is the underlying
    /// [`ConvertError`]'s; the
    /// converter's source-side state has by then consumed the frame.
    pub fn transcode_into(&mut self, frame: &[u8], out: &mut [u8]) -> Result<usize, VocoderError> {
        let TranscodeDirection { from, to } = self.direction;
        if frame.len() != from.frame_bytes() {
            return Err(VocoderError::WrongBitsLength {
                expected: from.frame_bytes(),
                got: frame.len(),
            });
        }
        let n = to.frame_bytes();
        let out = front(out, n)?;
        match &mut self.path {
            Path::FullToHalf(converter) => {
                let dibits = converter
                    .convert(&crate::bits::unpack_dibits(frame))
                    .map_err(quantize_error)?;
                crate::bits::pack_dibits(&dibits, out);
            }
            Path::HalfToFull(converter) => {
                let dibits = converter
                    .convert(&crate::bits::unpack_dibits(frame))
                    .map_err(quantize_error)?;
                crate::bits::pack_dibits(&dibits, out);
            }
            Path::Rewrap => wire::pack(&wire::unpack(from, frame).info, to.has_fec(), out),
        }
        Ok(n)
    }

    /// Transcode one wire frame into a freshly allocated output frame.
    ///
    /// The allocating form of [`Self::transcode_into`]: `bits` must be exactly
    /// [`TranscodeDirection::input_frame_bytes`] long and the result is
    /// [`TranscodeDirection::output_frame_bytes`] long.
    ///
    /// # Errors
    ///
    /// As [`Self::transcode_into`].
    pub fn transcode(&mut self, bits: &[u8]) -> Result<Vec<u8>, VocoderError> {
        let mut out = vec![0; self.direction.output_frame_bytes()];
        self.transcode_into(bits, &mut out)?;
        Ok(out)
    }

    /// Return the transcoder to the state [`Self::new`] left it in.
    pub fn reset(&mut self) {
        match &mut self.path {
            Path::FullToHalf(converter) => *converter = FullToHalfConverter::new(),
            Path::HalfToFull(converter) => *converter = HalfToFullConverter::new(),
            Path::Rewrap => {}
        }
    }
}

impl fmt::Debug for Transcoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Transcoder")
            .field("from", &self.direction.from)
            .field("to", &self.direction.to)
            .finish_non_exhaustive()
    }
}

fn quantize_error(error: ConvertError) -> VocoderError {
    VocoderError::Quantize(error.to_string())
}

/// Strip the FEC layer from an 18-byte full-rate frame, giving the 11-byte
/// info-only frame of [`Rate::FullRate4400x4400`].
///
/// The FEC is decoded on the way, so correctable channel errors are corrected.
/// No codec state is involved. This is what a
/// [`Transcoder`] from [`Rate::FullRate7200x4400`] to
/// [`Rate::FullRate4400x4400`] does, as a plain function on fixed-size frames.
#[must_use]
pub fn full_rate_fec_to_info_bytes(fec_bytes: &[u8; 18]) -> [u8; 11] {
    let mut info_bytes = [0; 11];
    wire::pack(
        &wire::unpack(Rate::FullRate7200x4400, fec_bytes).info,
        false,
        &mut info_bytes,
    );
    info_bytes
}
