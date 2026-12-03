//! Per-frame diagnostics: what the codec made of the last frame each way.

use crate::mbe_params::MbeParams;

/// Statistics from the most recent frame in each direction, read through
/// [`Vocoder::last_stats`](super::Vocoder::last_stats).
///
/// Encoding fills only `analysis` and decoding only `decode`; each is `None`
/// until the channel has processed a frame in that direction.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct FrameStats {
    /// Stats from the last encoded frame.
    pub analysis: Option<AnalysisStats>,
    /// Stats from the last decoded frame.
    pub decode: Option<DecodeStats>,
}

/// Encode-side per-frame stats.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct AnalysisStats {
    /// What the engine reported about the frame it analysed.
    pub disposition: FrameDisposition,
    /// The MBE parameters the emitted frame carries, recovered by running the
    /// rate's dequantizer over its info vectors. `None` when the frame carries
    /// no parameter set the dequantizer accepts: an erasure or tone frame, or
    /// a payload the grid rejects.
    pub params: Option<MbeParams>,
}

/// Decode-side per-frame stats.
// Not `Copy`, though every field is: a type that gains `Copy` changes how
// closures capture it, which cargo-semver-checks counts as a breaking change.
#[derive(Clone, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct DecodeStats {
    /// Errors this crate's FEC corrected in the leading code vector `c̃₀`, or
    /// `u8::MAX` if the half-rate wire found it uncorrectable. Always 0 at
    /// the info-only rates and on the info-vector entry points, where no FEC
    /// ran here.
    pub epsilon_0: u8,
    /// Errors this crate's FEC corrected across every code vector of the
    /// frame, saturated to a byte. Always 0 where `epsilon_0` is.
    pub epsilon_t: u8,
    /// What the engine reported about this frame, including whether it was
    /// concealed rather than decoded.
    pub disposition: FrameDisposition,
    /// The frame was muted: the §7.8 / §14.7 error-rate estimate `ε_R` was
    /// above the rate's threshold, or a caller-supplied status asked for a
    /// mute. A concealed frame that is not muted was repeated (§7.7 / §14.6,
    /// an invalid `b̂₀`, or the engine's own repeat sequence, including the
    /// silence it fades to after consecutive repeats).
    pub muted: bool,
}

/// What the engine reported about a frame, on either side.
///
/// This is a **bit word**, not an enumeration: several flags can be set at
/// once (a tone frame reports `0x8002`, tone *and* speech). [`Self::raw`]
/// exposes the whole word and the predicates below test the flags this crate
/// has identified; bits it has not are preserved, not discarded.
///
/// The flag meanings are the reference's own classification, confirmed
/// against it: [`Self::is_speech`] is set on every frame of the conformance
/// speech corpus, and [`Self::is_concealed`] is what an in-band erasure marker
/// ([`Rate::erasure_frame`](super::Rate::erasure_frame)) produces.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FrameDisposition(i16);

impl FrameDisposition {
    /// Set when the frame carries speech, or is a background frame whose noise
    /// floor moved. In practice this is set on essentially every frame of real
    /// audio, on both sides — it is not a voiced/unvoiced discriminator.
    pub const SPEECH: i16 = 0x0002;
    /// Decode side: the payload was rejected as unusable and the previous
    /// frame was held instead, fading to silence over the following frames.
    pub const CONCEALED: i16 = 0x0020;
    /// Encode side: the activity timer was re-armed on this frame.
    pub const ACTIVITY: i16 = 0x0400;
    /// The frame is an in-band signalling tone rather than voice. The word's
    /// top bit, `0x8000`.
    pub const TONE: i16 = i16::MIN;

    /// Wrap a raw disposition word.
    #[inline]
    #[must_use]
    pub const fn from_raw(word: i16) -> Self {
        Self(word)
    }

    /// The raw disposition word, including any bits this crate does not name.
    #[inline]
    #[must_use]
    pub const fn raw(self) -> i16 {
        self.0
    }

    /// Whether any bit of `flag` is set.
    #[inline]
    #[must_use]
    pub const fn has(self, flag: i16) -> bool {
        self.0 & flag != 0
    }

    /// [`Self::SPEECH`] — speech, or a background frame whose noise floor moved.
    #[inline]
    #[must_use]
    pub const fn is_speech(self) -> bool {
        self.has(Self::SPEECH)
    }

    /// [`Self::TONE`] — an in-band signalling tone frame.
    #[inline]
    #[must_use]
    pub const fn is_tone(self) -> bool {
        self.has(Self::TONE)
    }

    /// [`Self::CONCEALED`] — the payload was unusable, so this frame's audio is
    /// a held or faded copy of the previous one, not a decode of its own bits.
    #[inline]
    #[must_use]
    pub const fn is_concealed(self) -> bool {
        self.has(Self::CONCEALED)
    }

    /// [`Self::ACTIVITY`] — the encoder re-armed its activity timer.
    #[inline]
    #[must_use]
    pub const fn activity_rearmed(self) -> bool {
        self.has(Self::ACTIVITY)
    }

    /// Whether this frame's audio came from its own payload rather than from
    /// concealment. The inverse of [`Self::is_concealed`].
    #[inline]
    #[must_use]
    pub const fn is_decoded(self) -> bool {
        !self.is_concealed()
    }

    /// The disposition the engine reported, as its raw word. The engine's own
    /// `Frame` enum sorts that word into a single class, which loses the flags
    /// that overlap — a tone frame is tone *and* speech.
    pub(super) fn of(frame: crate::engine::Frame) -> Self {
        Self(frame.code())
    }
}
