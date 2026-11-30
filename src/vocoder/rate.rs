//! [`Rate`]: the four wire formats a channel can speak.

use core::fmt;

use super::error::front;
use super::wire::{self, Codec};
use super::VocoderError;

/// PCM samples per 20 ms frame at 8 kHz. The same at every rate.
pub const FRAME_SAMPLES: usize = crate::mbe_params::SAMPLES_PER_FRAME as usize;

// The engine and the parameter model each state the frame length; they have to
// agree for a `[i16; FRAME_SAMPLES]` to be a frame to both.
const _: () = assert!(FRAME_SAMPLES == crate::engine::FRAME_SAMPLES);

/// Bytes in the longest wire frame of any rate. A buffer this long takes the
/// output of [`Vocoder::encode_into`](super::Vocoder::encode_into) or
/// [`Transcoder::transcode_into`](super::Transcoder::transcode_into) whatever
/// the rate.
pub const MAX_FRAME_BYTES: usize = 18;

/// The largest [`Rate::info_vector_count`] of any rate.
pub const MAX_INFO_VECTORS: usize = 8;

/// Wire format of one channel. Selects both the codec (full or half rate) and
/// the wire layer wrapped around its payload bits.
///
/// These four are the whole P25 rate space, so the enum is deliberately not
/// `#[non_exhaustive]`: match it exhaustively. A carrier whose framing differs
/// — DMR, NXDN — does not become a fifth variant; it reaches the half-rate
/// codec through the wire layer directly (see [`crate::halfrate::frame`]).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Rate {
    /// P25 Phase 1 FDMA full rate — the vocoder TIA-102.BABA-A titles "IMBE".
    /// 18-byte FEC frame (72 dibits).
    /// 7 200 bps total / 4 400 bps voice + 2 800 bps FEC.
    FullRate7200x4400,
    /// Full-rate info-only — the same codec as [`Self::FullRate7200x4400`]
    /// with the Annex H Golay/Hamming/PN FEC layer stripped. 11-byte wire
    /// frame: the 88 prioritized info bits packed MSB-first. 4 400 bps total
    /// (= voice). The byte layout matches JMBE, OP25 and the reference's
    /// `p25_nofec` convention bit for bit.
    ///
    /// Use this for storage when you specifically need an info-only IMBE
    /// archive; otherwise prefer the FEC-bearing [`Self::FullRate7200x4400`] —
    /// see `docs/wire_formats_and_storage.md`.
    FullRate4400x4400,
    /// P25 Phase 2 TDMA half rate — BABA-A's "Half-Rate Vocoder", the
    /// reference's rate 33. 9-byte FEC frame (36 dibits).
    /// 3 600 bps total / 2 450 bps voice + 1 150 bps FEC. The same codec frame
    /// carries DMR Tier II/III and NXDN voice, which differ only in interleave
    /// and burst framing.
    HalfRate3600x2450,
    /// Half-rate info-only — the same 49 info bits as
    /// [`Self::HalfRate3600x2450`] with the Golay/PN FEC layer stripped.
    /// 7-byte wire frame: the 49 info bits in **natural ("AMBE_d") order**
    /// plus 7 trailing pad bits. 2 450 bps total (= voice).
    ///
    /// The byte layout is `û₀(12)‖û₁(12)‖û₂(11)‖û₃(14)` laid down
    /// sequentially, MSB-first, by [`crate::halfrate::frame::pack_natural`].
    /// This is the 7-octet payload P25 encrypts (TIA-102.AAAD-B §1.2 —
    /// encryption sits between the vocoder and the burst, so a receiver strips
    /// FEC to reach it), and the layout mbelib, DSD, MMDVM and an IDAS/NXDN
    /// over-the-air wire use.
    ///
    /// For storage the FEC-bearing [`Self::HalfRate3600x2450`] is
    /// recommended — see `docs/wire_formats_and_storage.md`.
    HalfRate2450x2450,
}

impl Rate {
    /// Every rate, FEC-bearing before info-only within each codec.
    pub const ALL: [Rate; 4] = [
        Rate::FullRate7200x4400,
        Rate::FullRate4400x4400,
        Rate::HalfRate3600x2450,
        Rate::HalfRate2450x2450,
    ];

    /// The codec this rate frames: the two full rates share one, the two half
    /// rates the other.
    pub(super) const fn codec(self) -> Codec {
        match self {
            Rate::FullRate7200x4400 | Rate::FullRate4400x4400 => Codec::Imbe,
            Rate::HalfRate3600x2450 | Rate::HalfRate2450x2450 => Codec::AmbePlus2,
        }
    }

    /// Whether this rate's wire frame carries the FEC layer. `false` for the
    /// info-only rates, whose frame is the packed info bits and nothing else.
    #[inline]
    #[must_use]
    pub const fn has_fec(self) -> bool {
        match self {
            Rate::FullRate7200x4400 | Rate::HalfRate3600x2450 => true,
            Rate::FullRate4400x4400 | Rate::HalfRate2450x2450 => false,
        }
    }

    /// Bytes in one wire frame at this rate: 18, 11, 9 or 7.
    #[inline]
    #[must_use]
    pub const fn frame_bytes(self) -> usize {
        match self {
            Rate::FullRate7200x4400 => 18,
            Rate::FullRate4400x4400 => 11,
            Rate::HalfRate3600x2450 => 9,
            Rate::HalfRate2450x2450 => 7,
        }
    }

    /// Bytes in one wire frame at this rate.
    ///
    /// The same as [`Self::frame_bytes`], which is the better name: despite
    /// this one's, the count covers the info-only rates too, whose frames
    /// carry no FEC.
    #[inline]
    #[must_use]
    #[deprecated(since = "1.1.0", note = "renamed to `frame_bytes`")]
    pub const fn fec_frame_bytes(self) -> usize {
        self.frame_bytes()
    }

    /// Soft-decision channel bits in one frame — the number of LLRs
    /// [`Vocoder::decode_soft`](super::Vocoder::decode_soft) expects, one per
    /// FEC channel bit. `None` for the info-only rates, which have no FEC
    /// layer to soft-decode.
    #[must_use]
    pub const fn soft_frame_bits(self) -> Option<usize> {
        match self {
            Rate::FullRate7200x4400 => Some(crate::fullrate::fec::SOFT_BITS),
            Rate::HalfRate3600x2450 => Some(crate::halfrate::frame::SOFT_BITS),
            Rate::FullRate4400x4400 | Rate::HalfRate2450x2450 => None,
        }
    }

    /// PCM samples per frame: always [`FRAME_SAMPLES`].
    #[inline]
    #[must_use]
    pub const fn frame_samples(self) -> usize {
        FRAME_SAMPLES
    }

    /// Info vectors in one frame at this rate — the length
    /// [`Vocoder::decode_info`](super::Vocoder::decode_info) expects. 8 for
    /// full-rate IMBE (`û₀..û₇`), 4 for the half-rate AMBE+2 codec
    /// (`û₀..û₃`), whether or not the rate carries FEC.
    #[inline]
    #[must_use]
    pub const fn info_vector_count(self) -> usize {
        self.codec().info_vector_count()
    }

    /// One wire frame, [`Self::frame_bytes`] long, marked as an **erasure**.
    ///
    /// Feed this to [`Vocoder::decode_bits`](super::Vocoder::decode_bits) in
    /// place of a frame the transport lost. The codec holds the previous good
    /// frame and fades it out over successive erasures
    /// ([`FrameDisposition::is_concealed`](super::FrameDisposition::is_concealed))
    /// — the concealment a radio applies when the channel drops frames.
    ///
    /// Both codecs mark an erasure in-band, with a pitch index outside the
    /// valid range: `b₀ ∈ [120, 127]` on the half-rate wire, `b₀ > 207` on the
    /// full-rate one. The frame carries the highest index its wire can
    /// express, so no single bit error turns it back into a decodable pitch.
    /// Every other field is zero.
    ///
    /// [`Self::erasure_frame_into`] writes the same frame without allocating.
    #[must_use]
    pub fn erasure_frame(self) -> Vec<u8> {
        let mut frame = vec![0; self.frame_bytes()];
        wire::pack(
            &wire::erasure_info(self.codec()),
            self.has_fec(),
            &mut frame,
        );
        frame
    }

    /// Write [`Self::erasure_frame`] into the front of `out`, returning the
    /// [`Self::frame_bytes`] written. A buffer of [`MAX_FRAME_BYTES`] is long
    /// enough at every rate.
    ///
    /// # Errors
    ///
    /// [`VocoderError::OutputTooSmall`] if `out` is shorter than one frame.
    pub fn erasure_frame_into(self, out: &mut [u8]) -> Result<usize, VocoderError> {
        let n = self.frame_bytes();
        let frame = front(out, n)?;
        wire::pack(&wire::erasure_info(self.codec()), self.has_fec(), frame);
        Ok(n)
    }
}

impl fmt::Display for Rate {
    /// A short label: the codec, the gross bit rate, and whether the frame
    /// carries FEC — `full rate 7200 bps (FEC)`. Width and alignment flags
    /// are honoured.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(match self {
            Rate::FullRate7200x4400 => "full rate 7200 bps (FEC)",
            Rate::FullRate4400x4400 => "full rate 4400 bps (no FEC)",
            Rate::HalfRate3600x2450 => "half rate 3600 bps (FEC)",
            Rate::HalfRate2450x2450 => "half rate 2450 bps (no FEC)",
        })
    }
}
