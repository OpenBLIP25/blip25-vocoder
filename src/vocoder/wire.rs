//! The seam between the engine's payload bits and a rate's wire bytes.
//!
//! The engine speaks payload bits: 49 for AMBE+2, 88 for IMBE, one bit per
//! array slot, first transmitted bit first. Those bits are the info vectors
//! `û` laid end to end at the codec's field widths, so getting from one to the
//! other is a width-driven regrouping. [`pack`] and [`unpack`] then put the
//! rate's wire layer — FEC and interleave, or plain packing — around the
//! vectors.
//!
//! Nothing here allocates.

use super::{Rate, VocoderError};
use crate::engine::Mode;
use crate::{fullrate, halfrate};

/// The two codecs behind the four rates.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Codec {
    /// Full rate: 88 payload bits in eight info vectors.
    Imbe,
    /// Half rate: 49 payload bits in four info vectors.
    AmbePlus2,
}

impl Codec {
    /// The engine mode that runs this codec.
    pub(super) const fn mode(self) -> Mode {
        match self {
            Codec::Imbe => Mode::FullRate,
            Codec::AmbePlus2 => Mode::HalfRate,
        }
    }

    /// Info vectors per frame.
    pub(super) const fn info_vector_count(self) -> usize {
        match self {
            Codec::Imbe => IMBE_WIDTHS.len(),
            Codec::AmbePlus2 => AMBE_WIDTHS.len(),
        }
    }
}

/// Widths of the IMBE info vectors `û₀..û₇`, in payload-bit order.
const IMBE_WIDTHS: [u8; 8] = fullrate::frame::INFO_WIDTHS;
/// Widths of the AMBE+2 info vectors `û₀..û₃`, in payload-bit order.
const AMBE_WIDTHS: [u8; 4] = halfrate::frame::INFO_WIDTHS;

/// Payload bits in the larger of the two codecs' frames.
pub(super) const MAX_PAYLOAD_BITS: usize = Mode::FullRate.payload_bits();

/// One frame of engine payload: a bit per slot, sized for either codec.
pub(super) type Payload = [i16; MAX_PAYLOAD_BITS];

/// One frame's info vectors, at the width their codec defines.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Info {
    /// `û₀..û₇`.
    Imbe([u16; 8]),
    /// `û₀..û₃`.
    AmbePlus2([u16; 4]),
}

impl Info {
    /// Gather the engine's payload bits into info vectors.
    pub(super) fn from_payload(codec: Codec, payload: &Payload) -> Self {
        let bits = payload.iter().map(|&bit| bit & 1 != 0);
        match codec {
            Codec::Imbe => Info::Imbe(fields_from_bits(bits, &IMBE_WIDTHS)),
            Codec::AmbePlus2 => Info::AmbePlus2(fields_from_bits(bits, &AMBE_WIDTHS)),
        }
    }

    /// Adopt info vectors a caller recovered. `None` when the slice does not
    /// hold exactly the codec's vector count.
    pub(super) fn from_slice(codec: Codec, vectors: &[u16]) -> Option<Self> {
        match codec {
            Codec::Imbe => vectors.try_into().ok().map(Info::Imbe),
            Codec::AmbePlus2 => vectors.try_into().ok().map(Info::AmbePlus2),
        }
    }

    /// The vectors in order.
    pub(super) fn as_slice(&self) -> &[u16] {
        match self {
            Info::Imbe(u) => u,
            Info::AmbePlus2(u) => u,
        }
    }

    /// Spread the vectors into engine payload bits, returning how many the
    /// codec uses.
    pub(super) fn write_payload(&self, payload: &mut Payload) -> usize {
        let (vectors, widths): (&[u16], &[u8]) = match self {
            Info::Imbe(u) => (u, &IMBE_WIDTHS),
            Info::AmbePlus2(u) => (u, &AMBE_WIDTHS),
        };
        let mut used = 0;
        for (slot, bit) in payload.iter_mut().zip(field_bits(vectors, widths)) {
            *slot = i16::from(bit);
            used += 1;
        }
        used
    }
}

/// What a wire frame held, and how hard the FEC had to work to read it.
pub(super) struct Unpacked {
    pub(super) info: Info,
    /// Errors corrected in the leading code vector; `u8::MAX` if it was beyond
    /// repair. Zero at the rates that carry no FEC.
    pub(super) epsilon_0: u8,
    /// Errors corrected across the whole frame, saturated to a byte.
    pub(super) epsilon_t: u8,
}

/// Strip `rate`'s wire layer from one frame.
///
/// `frame` must already be [`Rate::frame_bytes`] long.
pub(super) fn unpack(rate: Rate, frame: &[u8]) -> Unpacked {
    match rate {
        Rate::FullRate7200x4400 => {
            let decoded = fullrate::frame::decode_frame(&unpack_dibits(frame));
            Unpacked {
                info: Info::Imbe(decoded.info),
                epsilon_0: decoded.errors[0],
                epsilon_t: saturate(decoded.error_total()),
            }
        }
        Rate::HalfRate3600x2450 => {
            let decoded = halfrate::frame::decode_frame(&unpack_dibits(frame));
            Unpacked {
                info: Info::AmbePlus2(decoded.info),
                epsilon_0: decoded.errors[0],
                epsilon_t: saturate(decoded.error_total()),
            }
        }
        Rate::FullRate4400x4400 => Unpacked {
            info: Info::Imbe(fields_from_bits(byte_bits(frame), &IMBE_WIDTHS)),
            epsilon_0: 0,
            epsilon_t: 0,
        },
        Rate::HalfRate2450x2450 => Unpacked {
            info: Info::AmbePlus2(halfrate::frame::unpack_natural(frame)),
            epsilon_0: 0,
            epsilon_t: 0,
        },
    }
}

/// Soft-decode the FEC of one frame of LLRs to info vectors.
///
/// Rejects the rates that carry no FEC, then a slice that is not
/// [`Rate::soft_frame_bits`] long.
pub(super) fn unpack_soft(rate: Rate, llrs: &[i8]) -> Result<Info, VocoderError> {
    let wrong_length = |expected| VocoderError::WrongSoftLength {
        expected,
        got: llrs.len(),
    };
    match rate {
        Rate::FullRate7200x4400 => {
            let soft = llrs
                .try_into()
                .map_err(|_| wrong_length(fullrate::fec::SOFT_BITS))?;
            Ok(Info::Imbe(fullrate::frame::decode_frame_soft(soft).info))
        }
        Rate::HalfRate3600x2450 => {
            let soft = llrs
                .try_into()
                .map_err(|_| wrong_length(halfrate::frame::SOFT_BITS))?;
            Ok(Info::AmbePlus2(
                halfrate::frame::decode_frame_soft(soft).info,
            ))
        }
        Rate::FullRate4400x4400 | Rate::HalfRate2450x2450 => {
            Err(VocoderError::SoftUnsupported { rate })
        }
    }
}

/// Wrap info vectors in a wire layer: the codec's FEC and interleave when
/// `fec` is set, plain MSB-first packing otherwise.
///
/// `out` must be exactly the frame length of the rate being written; every
/// byte of it is overwritten.
pub(super) fn pack(info: &Info, fec: bool, out: &mut [u8]) {
    match (info, fec) {
        (Info::Imbe(u), true) => pack_dibits(&fullrate::frame::encode_frame(u), out),
        (Info::Imbe(u), false) => pack_bits(field_bits(u, &IMBE_WIDTHS), out),
        (Info::AmbePlus2(u), true) => pack_dibits(&halfrate::frame::encode_frame(u), out),
        (Info::AmbePlus2(u), false) => out.copy_from_slice(&halfrate::frame::pack_natural(u)),
    }
}

/// The info vectors of a frame that marks an erasure in-band.
///
/// Both codecs do it by placing the pitch index outside its valid range, and
/// both get the top of that range here, so no single bit error turns the
/// marker back into a decodable pitch: 127 of `[120, 127]` for AMBE+2, and a
/// `û₀` of all ones for IMBE, whose pitch index then reads 252 against a
/// valid `[0, 207]`. Every other field is zero; nothing downstream of the
/// erasure test reads them.
pub(super) fn erasure_info(codec: Codec) -> Info {
    match codec {
        Codec::Imbe => Info::Imbe([0xFFF, 0, 0, 0, 0, 0, 0, 0]),
        Codec::AmbePlus2 => {
            let mut b = [0u16; halfrate::priority::PARAM_COUNT];
            b[0] = 127;
            Info::AmbePlus2(halfrate::priority::prioritize(&b))
        }
    }
}

/// Clamp a frame's total FEC error count into a byte. A vector that decoded as
/// uncorrectable already counts `u8::MAX`, so the sum can exceed one.
fn saturate(total: u16) -> u8 {
    u8::try_from(total).unwrap_or(u8::MAX)
}

// ---------------------------------------------------------------------------
// Bit plumbing
//
// Every regrouping in this module — payload bits, packed info vectors, packed
// dibits — is one of these four functions applied to another. `crate::bits` is
// the natural home for them, and the wire layers carry private copies of the
// same loops (`halfrate::frame::pack_natural`, for one); they stay here until
// those can be folded together.
// ---------------------------------------------------------------------------

/// The bits of `fields` in order, field `i` contributing its low `widths[i]`
/// bits, most significant first.
fn field_bits<'a, T>(fields: &'a [T], widths: &'a [u8]) -> impl Iterator<Item = bool> + 'a
where
    T: Copy + Into<u16>,
{
    fields.iter().zip(widths).flat_map(|(&field, &width)| {
        let field: u16 = field.into();
        (0..width).rev().map(move |k| (field >> k) & 1 != 0)
    })
}

/// Regroup a bit stream into fields of the given widths. Inverse of
/// [`field_bits`]; a stream that runs out leaves the remaining bits zero.
fn fields_from_bits<const N: usize>(
    mut bits: impl Iterator<Item = bool>,
    widths: &[u8; N],
) -> [u16; N] {
    widths.map(|width| {
        (0..width).fold(0, |field, _| {
            (field << 1) | u16::from(bits.next().unwrap_or(false))
        })
    })
}

/// The bits of `bytes`, most significant bit of each byte first.
fn byte_bits(bytes: &[u8]) -> impl Iterator<Item = bool> + '_ {
    bytes
        .iter()
        .flat_map(|&byte| (0..8).rev().map(move |k| (byte >> k) & 1 != 0))
}

/// Pack a bit stream into `out`, most significant bit of each byte first.
/// Bits of `out` past the end of the stream are cleared.
fn pack_bits(bits: impl Iterator<Item = bool>, out: &mut [u8]) {
    out.fill(0);
    for (i, bit) in bits.enumerate() {
        out[i / 8] |= u8::from(bit) << (7 - i % 8);
    }
}

/// Unpack `N` dibit symbols from `N / 4` bytes, first symbol in the top two
/// bits of the first byte.
pub(super) fn unpack_dibits<const N: usize>(bytes: &[u8]) -> [u8; N] {
    // A dibit is two bits wide, so the narrowing below cannot lose anything.
    fields_from_bits(byte_bits(bytes), &[2; N]).map(|dibit| dibit as u8)
}

/// Pack dibit symbols four to a byte. Inverse of [`unpack_dibits`].
pub(super) fn pack_dibits<const N: usize>(dibits: &[u8; N], out: &mut [u8]) {
    pack_bits(field_bits(dibits, &[2; N]), out);
}
