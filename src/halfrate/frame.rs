//! Half-rate AMBE+2 frame — 72 bits carrying 49 parameter bits at 3,600 bps.
//!
//! Per TIA-102.BABA-A §2.4–§2.6 (originally the BABA-1 addendum,
//! consolidated into BABA-A). The half-rate vocoder is AMBE+2 in
//! everything but name; BABA-A renames it "Half-Rate Vocoder" to dodge
//! the reference's trademark. Composes the generic Golay primitives from
//! [`crate::fec`] into the half-rate wire layout:
//!
//! ```text
//! c₀ : [24, 12] extended Golay, 24 bits   (from û₀ = 12 info bits)
//! c₁ : [23, 12] Golay,          23 bits   (from û₁ = 12 info bits)
//! c₂ : uncoded,                 11 bits   (= û₂)
//! c₃ : uncoded,                 14 bits   (= û₃)
//!                                -------
//! total                          72 bits
//! ```
//!
//! PN modulation (§2.5, 24-value LCG) masks `c₁` only — `c₀` must be
//! demodulation-free so the decoder can recover `û₀` first, and `c₂`,
//! `c₃` are uncoded so PN would have nothing meaningful to scramble.
//!
//! Annex S interleaves the 72 bits into 36 dibit symbols; the table is
//! frozen in `src/generated/annex_s.rs`.
//!
//! Bit-ordering convention matches the full-rate module: element `k`
//! at u32 bit `k`, with the highest-indexed bit being the first-
//! transmitted bit of the codeword (consistent with Annex S's
//! `c0[23]` → first dibit MSB and with the full-rate PN alignment
//! verified against the reference).

use crate::bits::{low_bits, mask_to_widths, total_width};
use crate::fec::{
    golay_23_12_decode, golay_23_12_decode_soft, golay_23_12_encode, golay_24_12_decode,
    golay_24_12_decode_soft, golay_24_12_encode, hard_decisions, place_soft, DibitMap,
};

// ---------------------------------------------------------------------------
// Half-rate codebook tables (Annex L / M / N / O / P / Q / R)
// ---------------------------------------------------------------------------

/// One row of the half-rate pitch quantization table (Annex L):
/// a `(L̃, ω̃₀)` pair selected by the 7-bit `b̂₀` index.
#[derive(Clone, Copy, Debug)]
pub struct PitchEntry {
    /// Number of harmonics for this pitch index.
    pub l: u8,
    /// Fundamental frequency in radians/sample.
    pub omega_0: f32,
}

include!("../generated/annex_l_pitch.rs");
include!("../generated/annex_m_vuv.rs");
include!("../generated/annex_n_blocks.rs");
include!("../generated/annex_o_gain.rs");
include!("../generated/annex_p_prba24.rs");
include!("../generated/annex_q_prba58.rs");
include!("../generated/annex_r_hoc.rs");

/// One row of the Annex T tone-frame parameter table (§2.10.3).
/// Carries the fundamental frequency and the two harmonic indices
/// that make up a tone (`l1 == l2` for single-frequency tones).
#[derive(Clone, Copy, Debug)]
pub struct ToneParams {
    /// Fundamental frequency in Hz.
    pub f0: f32,
    /// Harmonic index of the first tone component.
    pub l1: u8,
    /// Harmonic index of the second tone component (equal to `l1`
    /// for single-frequency tones).
    pub l2: u8,
}

include!("../generated/annex_t_tones.rs");

// ---------------------------------------------------------------------------
// Widths and constants
// ---------------------------------------------------------------------------

/// Width in bits of each half-rate info vector `û₀..û₃`.
///
/// The spec's §2.3 table lists these as 12/12/12/13, which contradicts the
/// §16.7 bit map; 12/12/11/14 is what the map actually covers, so do not
/// "correct" them back to §2.3.
pub const INFO_WIDTHS: [u8; 4] = [12, 12, 11, 14];

/// Width in bits of each half-rate code vector `c₀..c₃`. BABA-A §2.4.
/// `c₀` is `[24, 12]` extended Golay, `c₁` is `[23, 12]` Golay, and
/// `c₂`, `c₃` are uncoded pass-through of `û₂`, `û₃`.
pub const CODE_WIDTHS: [u8; 4] = [24, 23, 11, 14];

/// Sum of the info widths.
pub const INFO_BITS_TOTAL: u16 = 49;

const _: () = assert!(total_width(&INFO_WIDTHS) == INFO_BITS_TOTAL as usize);
const _: () = assert!(total_width(&CODE_WIDTHS) == SOFT_BITS);

/// Zero pad bits that round the 49 info bits up to seven octets.
const NATURAL_PAD_BITS: u16 = 7 * 8 - INFO_BITS_TOTAL;

/// Pack the four info vectors `û₀..û₃` into a 7-byte **natural-order**
/// (AMBE_d) no-FEC frame: `û₀(12)‖û₁(12)‖û₂(11)‖û₃(14)` laid down
/// sequentially, MSB-first, with bits 49..55 as zero pad.
///
/// This is the 7-octet half-rate payload every consumer of FEC-free AMBE+2
/// bits works in: the P25 encryption boundary of TIA-102.AAAD-B §1.2 (49 bits
/// per frame, 7 octets × 18 frames = 126 octets per 360 ms), an IDAS / NXDN
/// over-the-air wire, and mbelib / DSD / MMDVM in both their DMR and NXDN
/// paths.
///
/// Inverse of [`unpack_natural`].
pub fn pack_natural(info: &[u16; 4]) -> [u8; 7] {
    let mut bits = 0u64;
    for (&w, &v) in INFO_WIDTHS.iter().zip(info) {
        bits = (bits << w) | u64::from(v & low_bits(w));
    }
    let [_, octets @ ..] = (bits << NATURAL_PAD_BITS).to_be_bytes();
    octets
}

/// Recover `û₀..û₃` from a 7-byte **natural-order** (AMBE_d) no-FEC frame.
/// Bits 49..55 (byte padding) are ignored.
///
/// Together with [`decode_code_vectors`] this is the entry point for a
/// half-rate source whose FEC has already been stripped upstream — a P25
/// receiver that removed FEC to reach the encryption boundary, an FNE or
/// dispatch console handed scrubbed info bits, or a capture in mbelib / DSD
/// `.amb` order.
///
/// Inverse of [`pack_natural`].
pub fn unpack_natural(bytes: &[u8]) -> [u16; 4] {
    let mut octets = [0u8; 8];
    octets[1..].copy_from_slice(&bytes[..7]);
    let bits = u64::from_be_bytes(octets) >> NATURAL_PAD_BITS;

    let mut info = [0u16; 4];
    let mut remaining = INFO_BITS_TOTAL;
    for (u, &w) in info.iter_mut().zip(&INFO_WIDTHS) {
        remaining -= u16::from(w);
        *u = (bits >> remaining) as u16 & low_bits(w);
    }
    info
}

/// Extract the nine deprioritized half-rate parameters `[b̂₀..b̂₈]` from a
/// 7-byte **natural-order** (AMBE_d) no-FEC frame — the MSB-first
/// `û₀(12)‖û₁(12)‖û₂(11)‖û₃(14)` layout produced by blip25's
/// [`crate::vocoder::Vocoder`] / `LiveEncoder` at `Rate::HalfRate2450x2450`,
/// and used by mbelib and the Icom VE-PG4 canonical. Bits 49..55 (byte
/// padding) are ignored.
///
/// The returned fields are `b̂₀` = pitch, `b̂₁` = V/UV, `b̂₂` = differential
/// gain, and `b̂₃..b̂₈` = PRBA + HOC spectral. This is the apples-to-apples
/// representation for per-field encoder comparison: flat-slicing the raw
/// 49-bit *prioritized* info vector instead mixes multiple parameters per
/// slice and yields misleading per-field statistics.
pub fn fields_from_natural(bytes: &[u8]) -> [u16; super::priority::PARAM_COUNT] {
    super::priority::deprioritize(&unpack_natural(bytes))
}

/// Extract the nine deprioritized half-rate parameters `[b̂₀..b̂₈]` from a
/// 9-byte FEC half-rate frame — the 72-bit Annex-S-interleaved P25 wire.
/// Runs the full FEC decode ([`decode_frame`]: deinterleave, PN demod,
/// Golay correction) before deprioritizing. See [`fields_from_natural`]
/// for field meanings.
pub fn fields_from_fec(bytes: &[u8]) -> [u16; super::priority::PARAM_COUNT] {
    // Four dibits per octet, first-sent in the top two bits.
    let dibits: [u8; DIBITS_PER_FRAME] =
        core::array::from_fn(|i| (bytes[i / 4] >> (6 - 2 * (i % 4))) & 3);
    super::priority::deprioritize(&decode_frame(&dibits).info)
}

/// Length of the half-rate PN sequence: `p_r(0)` seed plus
/// `p_r(1..=23)` for the 23-bit `m̂₁` mask.
pub const PN_SEQ_LEN: usize = 24;

/// Number of dibit symbols per half-rate frame (72 bits / 2 bits per
/// symbol).
pub const DIBITS_PER_FRAME: usize = 36;

// ---------------------------------------------------------------------------
// Annex S interleave
// ---------------------------------------------------------------------------

include!("../generated/annex_s.rs");

/// Deinterleave a 72-bit half-rate frame (36 dibits) into the 4 code
/// vectors `c₀..c₃`.
pub fn deinterleave(dibits: &[u8; DIBITS_PER_FRAME]) -> [u32; 4] {
    crate::fec::deinterleave(&ANNEX_S, dibits)
}

/// Interleave 4 code vectors `c₀..c₃` into 72 bits (36 dibits) per
/// Annex S. Inverse of [`deinterleave`].
pub fn interleave(codewords: &[u32; 4]) -> [u8; DIBITS_PER_FRAME] {
    crate::fec::interleave(&ANNEX_S, codewords)
}

/// Total soft-bit count for a half-rate AMBE+2 frame (36 dibits × 2).
pub const SOFT_BITS: usize = 72;

/// Soft-deinterleaved code vectors for a half-rate AMBE+2 frame.
/// `c̃₀` is 24-bit extended Golay, `c̃₁` is 23-bit Golay, `c̃₂`/`c̃₃`
/// are uncoded (11 and 14 bits). All MSB-first.
#[derive(Clone, Copy, Debug, Default)]
pub struct SoftCodeVectors {
    /// `c̃₀` — soft extended Golay(24,12) codeword, MSB at index 0.
    pub c0: [i8; 24],
    /// `c̃₁` — soft Golay(23,12) codeword, MSB at index 0.
    pub c1: [i8; 23],
    /// `c̃₂` — 11-bit uncoded, MSB at index 0.
    pub c2: [i8; 11],
    /// `c̃₃` — 14-bit uncoded, MSB at index 0.
    pub c3: [i8; 14],
}

/// Soft-deinterleave a 72-bit soft stream into the 4 MSB-first soft
/// code vectors per Annex S.
///
/// Input layout: `soft[2*sym]` = high bit of dibit `sym`,
/// `soft[2*sym + 1]` = low bit. Output vectors are MSB-first so they
/// can be fed directly into the soft FEC decoders.
pub fn soft_deinterleave(soft: &[i8; SOFT_BITS]) -> SoftCodeVectors {
    let mut out = SoftCodeVectors::default();
    crate::fec::soft_deinterleave(&ANNEX_S, soft, |vec_idx, idx, s| {
        let vector: &mut [i8] = match vec_idx {
            0 => &mut out.c0,
            1 => &mut out.c1,
            2 => &mut out.c2,
            _ => &mut out.c3,
        };
        place_soft(vector, idx, s);
    });
    out
}

pub use crate::fec::soft_demodulate_vector;

// ---------------------------------------------------------------------------
// PN modulation (§2.5)
// ---------------------------------------------------------------------------

/// Generate the half-rate PN sequence `p_r(0..=23)`.
///
/// Same LCG as full-rate (§1.6 Eq. 84–85), but with only 24 values.
/// Seed is `16 · û₀` using the 12-bit info word that emerges from the
/// `[24, 12]` decode of `c₀`.
pub fn pn_sequence(u0: u16) -> [u16; PN_SEQ_LEN] {
    crate::fec::pn_sequence(u0)
}

/// Compute the 4 PN modulation masks `m̂₀..m̂₃` for half-rate.
///
/// * `m̂₀ = 0` (24 bits) — `c₀` must be decodable before PN is seeded.
/// * `m̂₁` — 23 bits from `p_r(1..=23)`; first PN at the highest bit
///   (bit 22), last PN at bit 0. Aligns first PN with first-
///   transmitted bit per the Annex H convention, consistent with the
///   full-rate layout verified against the reference.
/// * `m̂₂ = 0` (11 bits) — `c₂` is uncoded; no PN.
/// * `m̂₃ = 0` (14 bits) — `c₃` is uncoded; no PN.
pub fn modulation_masks(u0: u16) -> [u32; 4] {
    let pr = pn_sequence(u0);
    [0, crate::fec::pn_mask(&pr[1..]), 0, 0]
}

/// Demodulate a half-rate frame's 4 code vectors to recover
/// `v̂₀..v̂₃`. Same shape as the full-rate version: caller Golay-
/// decodes `c̃₀ → û₀` first to seed the PN generator, then XORs the
/// masks.
pub fn demodulate(codewords: [u32; 4], u0: u16) -> [u32; 4] {
    let masks = modulation_masks(u0);
    core::array::from_fn(|i| codewords[i] ^ masks[i])
}

// ---------------------------------------------------------------------------
// Frame-level encode / decode
// ---------------------------------------------------------------------------

/// Decoded 49-bit information layer of a half-rate (rate-33) frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Frame {
    /// Decoded info vectors `û₀..û₃`, LSB-aligned. Widths per
    /// [`INFO_WIDTHS`].
    pub info: [u16; 4],
    /// Per-vector FEC error count. `errors[0]` is 0–3 (or `u8::MAX`
    /// for an uncorrectable extended-Golay frame); `errors[1]` is
    /// 0–3 (perfect `(23, 12)` Golay never reports uncorrectable).
    /// `errors[2]` and `errors[3]` are always 0 (uncoded).
    pub errors: [u8; 4],
}

impl Frame {
    /// Total error count across all vectors.
    pub fn error_total(&self) -> u16 {
        self.errors.iter().map(|&e| u16::from(e)).sum()
    }
}

/// Decode the four code vectors `c̃₀..c̃₃` of a half-rate AMBE+2 frame
/// into the 49-bit info layer. This is the **protocol-agnostic codec
/// FEC core** — Golay(24,12)/Golay(23,12) + û₀-seeded PN + uncoded
/// passthrough — and carries no interleave. It is the natural reuse
/// boundary for any half-rate AMBE+2 protocol (P25 Phase 2, DMR, NXDN):
/// each protocol's own deinterleave lands the OTA bits in these four
/// vectors, then calls here. See [`decode_frame`] for the P25-Phase-2
/// adapter that prepends the Annex-S deinterleave.
///
/// 1. `[24, 12]` extended-Golay-decode `c̃₀` → `û₀`.
/// 2. Generate PN masks from `û₀`; XOR into `c̃₁`.
/// 3. `[23, 12]` Golay-decode the result → `û₁`.
/// 4. Uncoded passthrough: `û₂ = c̃₂`, `û₃ = c̃₃`.
pub fn decode_code_vectors(c: [u32; 4]) -> Frame {
    let d0 = golay_24_12_decode(c[0]);
    let u0 = d0.info;
    let masks = modulation_masks(u0);
    let d1 = golay_23_12_decode(c[1] ^ masks[1]);
    let u2 = (c[2] & 0x7FF) as u16; // 11 bits
    let u3 = (c[3] & 0x3FFF) as u16; // 14 bits

    Frame {
        info: [d0.info, d1.info, u2, u3],
        errors: [d0.errors, d1.errors, 0, 0],
    }
}

/// Decode a half-rate frame from 36 P25-Phase-2 dibits → [`Frame`].
///
/// Thin Annex-S adapter over [`decode_code_vectors`]:
/// 1. Deinterleave 36 dibits → `c̃₀..c̃₃` (Annex S — P25-Phase-2-specific).
/// 2. Run the shared codec FEC core ([`decode_code_vectors`]).
pub fn decode_frame(dibits: &[u8; DIBITS_PER_FRAME]) -> Frame {
    decode_code_vectors(deinterleave(dibits))
}

/// Soft-decision decode of the four code vectors of a half-rate AMBE+2
/// frame → 49-bit info layer. The **protocol-agnostic soft codec FEC
/// core**, mirroring [`decode_code_vectors`] in the soft domain and
/// carrying no interleave. Reuse boundary for DMR/NXDN soft decode:
/// land the OTA soft bits in a [`SoftCodeVectors`] via the protocol's
/// own soft-deinterleave, then call here.
///
/// 1. Soft-Golay-24 decode `c̃₀` (no PN) → `û₀`.
/// 2. Hard-demodulate `c̃₁` by flipping soft signs per the PN mask.
/// 3. Soft-Golay-23 decode `c̃₁` → `û₁`.
/// 4. Project `c̃₂` / `c̃₃` to hard bits for `û₂` / `û₃` (uncoded).
pub fn decode_code_vectors_soft(mut c: SoftCodeVectors) -> Frame {
    let d0 = golay_24_12_decode_soft(&c.c0);
    let u0 = d0.info;

    let masks = modulation_masks(u0);
    soft_demodulate_vector(&mut c.c1, masks[1]);
    let d1 = golay_23_12_decode_soft(&c.c1);

    let u2 = hard_decisions(&c.c2) as u16;
    let u3 = hard_decisions(&c.c3) as u16;

    Frame {
        info: [d0.info, d1.info, u2, u3],
        errors: [d0.errors, d1.errors, 0, 0],
    }
}

/// Soft-decision decode of a half-rate AMBE+2 frame from 72 P25-Phase-2
/// soft bits.
///
/// Input convention matches the full-rate soft entry point:
/// `[hi_dibit_0, lo_dibit_0, …]`, sign = hard decision, magnitude =
/// confidence. Thin Annex-S adapter over [`decode_code_vectors_soft`]:
/// 1. Soft-deinterleave 72 bits → `c̃₀..c̃₃` (Annex S — P25-Phase-2-specific).
/// 2. Run the shared soft codec FEC core ([`decode_code_vectors_soft`]).
pub fn decode_frame_soft(soft: &[i8; SOFT_BITS]) -> Frame {
    decode_code_vectors_soft(soft_deinterleave(soft))
}

/// Encode the 49-bit info layer into the four half-rate code vectors
/// `c₀..c₃`. The **protocol-agnostic codec FEC core** on the transmit side,
/// mirroring [`decode_code_vectors`] and carrying no interleave.
///
/// This is the seam a subscriber radio transmits through when it has to
/// generate the FEC itself. P25 Phase 2, DMR Tier II/III and NXDN all carry
/// exactly these code vectors and differ only in how they lay them onto the
/// air, so each protocol appends its own interleave and burst framing here.
/// [`encode_frame`] is the P25 adapter.
///
/// Each input is masked to its declared [`INFO_WIDTHS`] width first, so stray
/// high bits cannot silently corrupt the frame.
///
/// 1. `[24, 12]` extended-Golay-encode `û₀` → `c₀`.
/// 2. `[23, 12]` Golay-encode `û₁`, then XOR the `û₀`-seeded PN mask → `c₁`.
/// 3. Uncoded passthrough: `c₂ = û₂`, `c₃ = û₃`.
pub fn encode_code_vectors(info: &[u16; 4]) -> [u32; 4] {
    let u = mask_to_widths(info, &INFO_WIDTHS);

    let masks = modulation_masks(u[0]);
    [
        golay_24_12_encode(u[0]),
        golay_23_12_encode(u[1]) ^ masks[1],
        u32::from(u[2]),
        u32::from(u[3]),
    ]
}

/// Encode 4 info vectors into 72 half-rate air-interface bits
/// (36 dibits). Inverse of [`decode_frame`].
///
/// Thin Annex-S adapter over [`encode_code_vectors`]: run the shared codec
/// FEC core, then interleave the code vectors into P25 Phase 2 dibits.
pub fn encode_frame(info: &[u16; 4]) -> [u8; DIBITS_PER_FRAME] {
    interleave(&encode_code_vectors(info))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::testutil::{dibits_to_soft, sample_words, Lcg};

    fn valid_mask(i: usize) -> u32 {
        (1u32 << CODE_WIDTHS[i]) - 1
    }

    fn sample_info(seed: u32) -> [u16; 4] {
        sample_words(seed, &INFO_WIDTHS)
    }

    #[test]
    fn code_vector_core_roundtrips_without_interleave() {
        // The transmit and receive cores must be inverses on their own, with
        // no P25 interleave in the path — that is what a DMR or NXDN adapter
        // relies on when it substitutes its own.
        for seed in [1u32, 0xDEADBEEF, 0xCAFEBABE, 42] {
            let info = sample_info(seed);
            let c = encode_code_vectors(&info);
            for (i, &v) in c.iter().enumerate() {
                assert_eq!(v & !valid_mask(i), 0, "c{i} exceeds its width");
            }
            assert_eq!(
                decode_code_vectors(c).info,
                info,
                "core roundtrip failed for {info:?}"
            );
        }
    }

    #[test]
    fn natural_pack_unpack_roundtrip() {
        for seed in [0u16, 1, 0x555, 0xAAA, 0x1FFF, 0x3FFF] {
            let info = [
                seed & 0x0FFF,
                seed.rotate_left(3) & 0x0FFF,
                seed.rotate_left(5) & 0x07FF,
                seed.rotate_left(7) & 0x3FFF,
            ];
            let bytes = pack_natural(&info);
            assert_eq!(
                bytes[6] & 0x7F,
                0,
                "trailing pad bits not zero for {info:?}"
            );
            assert_eq!(
                unpack_natural(&bytes),
                info,
                "roundtrip failed for {info:?}"
            );
        }
    }

    #[test]
    fn natural_layout_is_sequential() {
        // Natural order lays û₀‖û₁‖û₂‖û₃ down in field order, so the first
        // byte is simply û₀'s top 8 bits and a lone û₁ MSB lands at bit 12.
        // This pins the layout against any re-interleaving of the payload:
        // a consumer handed a permuted frame silently mis-reads every
        // parameter rather than failing.
        let info = [0xABCu16, 0x800, 0, 0];
        let nat = pack_natural(&info);
        assert_eq!(nat[0], 0xAB);
        assert_eq!(nat[1] >> 4, 0x0C); // û₀'s low nibble
        assert_eq!(nat[1] & 0x0F, 0x08); // û₁ MSB at natural bit 12
        assert_eq!(unpack_natural(&nat), info);
    }

    #[test]
    fn fields_from_extractors_recover_deprioritized_params() {
        use super::super::priority::{prioritize, PARAM_WIDTHS};

        for seed in [1u32, 0xDEADBEEF, 0xCAFEBABE, 0xA5A5A5A5, 42] {
            // A valid b̂₀..b̂₈, each within its field's width.
            let b = sample_words(seed, &PARAM_WIDTHS);
            let info = prioritize(&b);

            // Natural-order path (blip25 no-FEC wire / mbelib / VE-PG4).
            assert_eq!(
                fields_from_natural(&pack_natural(&info)),
                b,
                "natural seed {seed:#x}"
            );
            // 9-byte FEC path (Annex-S interleaved): pack dibits MSB-first.
            let dibits = encode_frame(&info);
            let mut fec9 = [0u8; 9];
            for (i, &d) in dibits.iter().enumerate() {
                fec9[(2 * i) / 8] |= (d >> 1) << (7 - ((2 * i) % 8));
                fec9[(2 * i + 1) / 8] |= (d & 1) << (7 - ((2 * i + 1) % 8));
            }
            assert_eq!(fields_from_fec(&fec9), b, "fec seed {seed:#x}");
            // The FEC and no-FEC wires carry the same 49 info bits → same
            // fields, which is what makes the FEC-strip transcode lossless.
            assert_eq!(
                fields_from_fec(&fec9),
                fields_from_natural(&pack_natural(&info)),
                "layouts disagree seed {seed:#x}"
            );
        }
    }

    #[test]
    fn interleave_covers_every_codeword_bit_exactly_once() {
        let mut seen = [[false; 24]; 4];
        for entry in ANNEX_S.iter() {
            for (v, i) in [
                (entry.bit1_vec, entry.bit1_idx),
                (entry.bit0_vec, entry.bit0_idx),
            ] {
                assert!(i < CODE_WIDTHS[v as usize]);
                assert!(!seen[v as usize][i as usize]);
                seen[v as usize][i as usize] = true;
            }
        }
        for (v, row) in seen.iter().enumerate() {
            for (i, &b) in row.iter().enumerate().take(CODE_WIDTHS[v] as usize) {
                assert!(b, "({v}, {i}) never covered");
            }
        }
    }

    #[test]
    fn interleave_deinterleave_roundtrip() {
        let mut lcg = Lcg(0xFEEDFACE);
        let cw: [u32; 4] = core::array::from_fn(|i| lcg.next() & valid_mask(i));
        let dibits = interleave(&cw);
        for d in dibits.iter() {
            assert!(*d < 4);
        }
        let back = deinterleave(&dibits);
        assert_eq!(back, cw);
    }

    #[test]
    fn single_bit_propagates_to_one_dibit_position() {
        for (v, &width) in CODE_WIDTHS.iter().enumerate() {
            for idx in 0..width {
                let mut cw = [0u32; 4];
                cw[v] = 1u32 << idx;
                let dibits = interleave(&cw);
                let ones: u32 = dibits.iter().map(|d| u32::from(*d).count_ones()).sum();
                assert_eq!(ones, 1, "(v={v}, idx={idx})");
                assert_eq!(deinterleave(&dibits), cw);
            }
        }
    }

    #[test]
    fn pn_seed_ambe_plus2_matches_formula() {
        for u0 in [0u16, 1, 42, 4095] {
            assert_eq!(pn_sequence(u0)[0], u0 * 16);
        }
        // (173·16 + 13849) mod 65536 = 16617
        assert_eq!(pn_sequence(1)[..2], [16, 16617]);
    }

    #[test]
    fn modulation_masks_m0_m2_m3_always_zero() {
        for u0 in [0u16, 1, 123, 4095] {
            let masks = modulation_masks(u0);
            assert_eq!(masks[0], 0);
            assert_eq!(masks[2], 0);
            assert_eq!(masks[3], 0);
        }
    }

    #[test]
    fn modulation_masks_m1_fits_within_23_bits() {
        for u0 in [0u16, 1, 123, 4095] {
            let masks = modulation_masks(u0);
            assert!(masks[1] < (1 << 23));
        }
    }

    #[test]
    fn demodulate_is_self_inverse() {
        let u0 = 0xA5Cu16;
        let masks = modulation_masks(u0);
        let v: [u32; 4] = [0x123456, 0x654321, 0x7A5, 0x2F2F];
        let c: [u32; 4] = core::array::from_fn(|i| v[i] ^ masks[i]);
        let v2 = demodulate(c, u0);
        assert_eq!(v2, v);
    }

    // ---- Frame-level roundtrip ------------------------------------------

    #[test]
    fn frame_roundtrip_zero_and_sampled() {
        for seed in [0u32, 1, 0xDEADBEEF, 0xCAFEBABE, 0x12345678] {
            let u = if seed == 0 {
                [0u16; 4]
            } else {
                sample_info(seed)
            };
            let dibits = encode_frame(&u);
            for (s, d) in dibits.iter().enumerate() {
                assert!(*d < 4, "symbol {s} not a dibit (seed {seed:08x})");
            }
            let back = decode_frame(&dibits);
            assert_eq!(back.info, u, "seed 0x{seed:08x}");
            assert_eq!(back.errors, [0u8; 4], "seed 0x{seed:08x}");
        }
    }

    #[test]
    fn single_bit_flip_in_c0_is_corrected() {
        // c₀ is [24,12] extended Golay → corrects any single bit error.
        let u = sample_info(0xA5A5A5A5);
        let clean = encode_frame(&u);
        for bit in 0..24 {
            let c = deinterleave(&clean);
            let mut c_flipped = c;
            c_flipped[0] ^= 1u32 << bit;
            let dibits = interleave(&c_flipped);
            let out = decode_frame(&dibits);
            assert_eq!(out.info, u, "c̃₀ bit {bit}");
            assert_eq!(out.errors[0], 1);
        }
    }

    #[test]
    fn single_bit_flip_in_c1_is_corrected() {
        let u = sample_info(0x5A5A5A5A);
        let clean = encode_frame(&u);
        for bit in 0..23 {
            let c = deinterleave(&clean);
            let mut c_flipped = c;
            c_flipped[1] ^= 1u32 << bit;
            let dibits = interleave(&c_flipped);
            let out = decode_frame(&dibits);
            assert_eq!(out.info, u, "c̃₁ bit {bit}");
            assert_eq!(out.errors[1], 1);
        }
    }

    #[test]
    fn uncoded_vectors_have_no_error_correction() {
        let u = sample_info(0xFACEFEED);
        let clean = encode_frame(&u);
        let c = deinterleave(&clean);
        // Flip bit in c₂ — passes through to û₂.
        let mut c_flip2 = c;
        c_flip2[2] ^= 1u32 << 5;
        let out2 = decode_frame(&interleave(&c_flip2));
        assert_eq!(out2.info[2], u[2] ^ 0b10_0000);
        assert_eq!(out2.errors[2], 0);
        // Flip bit in c₃ — passes through to û₃.
        let mut c_flip3 = c;
        c_flip3[3] ^= 1u32 << 11;
        let out3 = decode_frame(&interleave(&c_flip3));
        assert_eq!(out3.info[3], u[3] ^ (1 << 11));
        assert_eq!(out3.errors[3], 0);
    }

    // ---- Annex L / M / N / O / P / Q / R spot checks ---------------------

    #[test]
    fn annex_l_spot_values_match_spec() {
        // The spec prints Annex L in cycles/sample; the table holds
        // rad/sample (× 2π) so it is in the same units as MbeParams.
        // b₀=0 → (L=9, 0.049971 c/s → 0.313977 rad/s); b₀=119 →
        // (L=56, 0.008125 c/s → 0.051051 rad/s). See impl-spec §12.8 +
        // analysis §13.
        use core::f32::consts::PI;
        let p0 = AMBE_PITCH_TABLE[0];
        assert_eq!(p0.l, 9);
        assert!((p0.omega_0 - 0.049971 * 2.0 * PI).abs() < 1e-5);
        let p_last = AMBE_PITCH_TABLE[119];
        assert_eq!(p_last.l, 56);
        assert!((p_last.omega_0 - 0.008125 * 2.0 * PI).abs() < 1e-5);
    }

    #[test]
    fn annex_l_omega_strictly_decreasing() {
        for w in AMBE_PITCH_TABLE.windows(2) {
            assert!(w[0].omega_0 > w[1].omega_0);
        }
    }

    #[test]
    fn annex_m_all_voiced_and_all_unvoiced_endpoints() {
        // b₁ = 0 → all 8 voiced (impl-spec §12.9 spot value).
        for &v in &AMBE_VUV_CODEBOOK[0] {
            assert!(v);
        }
        // b₁ = 16 → all 8 unvoiced.
        for &v in &AMBE_VUV_CODEBOOK[16] {
            assert!(!v);
        }
    }

    #[test]
    fn annex_n_block_lengths_sum_to_l() {
        for (l_idx, row) in AMBE_BLOCK_LENGTHS.iter().enumerate() {
            let l = (l_idx + 9) as u32;
            let sum: u32 = row.iter().map(|&x| x as u32).sum();
            assert_eq!(sum, l, "L={l}");
        }
    }

    #[test]
    fn annex_o_spot_values_and_monotone() {
        assert!((AMBE_GAIN_LEVELS[0] - (-2.0)).abs() < 1e-6);
        assert!((AMBE_GAIN_LEVELS[31] - 6.874496).abs() < 1e-6);
        for w in AMBE_GAIN_LEVELS.windows(2) {
            assert!(w[0] < w[1]);
        }
    }

    #[test]
    fn annex_p_first_entry_matches_spec() {
        // Impl-spec §12.12: b₃=0 → G₂=0.526055, G₃=−0.328567, G₄=−0.304727.
        let e = AMBE_PRBA24[0];
        assert!((e[0] - 0.526055).abs() < 1e-6);
        assert!((e[1] - (-0.328567)).abs() < 1e-6);
        assert!((e[2] - (-0.304727)).abs() < 1e-6);
    }

    #[test]
    fn annex_q_first_entry_matches_spec() {
        // Impl-spec §12.13: b₄=0 → G₅=−0.103660, G₆=0.094597, G₇=−0.013149, G₈=0.081501.
        let e = AMBE_PRBA58[0];
        assert!((e[0] - (-0.103660)).abs() < 1e-6);
        assert!((e[1] - 0.094597).abs() < 1e-6);
        assert!((e[2] - (-0.013149)).abs() < 1e-6);
        assert!((e[3] - 0.081501).abs() < 1e-6);
    }

    #[test]
    fn annex_r_hoc_spot_value() {
        // Impl-spec §12.14: b₅=0 → H₁,₁=0.264108, H₁,₂=0.045976,
        // H₁,₃=−0.200999, H₁,₄=−0.122344.
        let e = AMBE_HOC_B5[0];
        assert!((e[0] - 0.264108).abs() < 1e-6);
        assert!((e[1] - 0.045976).abs() < 1e-6);
        assert!((e[2] - (-0.200999)).abs() < 1e-6);
        assert!((e[3] - (-0.122344)).abs() < 1e-6);
    }

    #[test]
    fn width_masking_strips_stray_high_bits() {
        let back = decode_frame(&encode_frame(&[0xFFFF; 4]));
        assert_eq!(back.info, INFO_WIDTHS.map(low_bits));
    }

    // ---- Soft-decision path ----------------------------------------------

    #[test]
    fn soft_decode_matches_hard_on_clean_input() {
        for seed in [0u32, 1, 0xDEADBEEF, 0xCAFEBABE, 0x12345678] {
            let u = if seed == 0 {
                [0u16; 4]
            } else {
                sample_info(seed)
            };
            let dibits = encode_frame(&u);
            let soft = dibits_to_soft(&dibits, 120);
            let soft_frame = decode_frame_soft(&soft);
            let hard_frame = decode_frame(&dibits);
            assert_eq!(soft_frame.info, hard_frame.info, "seed 0x{seed:08x}");
            assert_eq!(soft_frame.info, u, "seed 0x{seed:08x}");
            assert_eq!(soft_frame.errors, [0u8; 4]);
        }
    }

    #[test]
    fn soft_decode_recovers_weak_bit_error_on_c0() {
        // Extended Golay(24,12) only corrects 1 error. Flipping 2 bits
        // leaves hard decode to miscorrect or flag uncorrectable; soft
        // with low confidence on both should recover via Chase-II
        // flipping over the least-reliable positions.
        let u = sample_info(0xA5A5A5A5);
        let dibits = encode_frame(&u);
        let mut soft = dibits_to_soft(&dibits, 120);
        // Weaken and flip 2 positions inside c₀ (MSB-first 0 and 5).
        let targets = [(0u8, 0u8), (0, 5)]; // (vec_idx, msb_pos)
        for (vi, msb_pos) in targets {
            let lsb_pos = CODE_WIDTHS[vi as usize] - 1 - msb_pos;
            let soft_idx = crate::fec::soft_index(&ANNEX_S, vi, lsb_pos);
            soft[soft_idx] = -soft[soft_idx].signum() * 4;
        }
        let frame = decode_frame_soft(&soft);
        assert_eq!(frame.info, u, "soft recovered 2-error c̃₀");
    }

    /// Every Annex T single-tone row sits on the reference's 31.25 Hz raster:
    /// `l₁ · f₀ == I_D · 31.25`. The reference decoder synthesizes exactly that
    /// frequency for each `I_D` — it derives `l₁ = ceil(I_D / 12.8)` and the
    /// fundamental as `I_D · 31.25 / l₁`, so a row whose product misses the
    /// raster describes a tone the reference never emits.
    ///
    /// The tolerance absorbs the table's own rounding of a non-terminating `f₀`.
    /// The binding row is I_D 102 (`l₁ = 8`, `f₀ = 398.4426`), which misses the
    /// raster by 0.0408 Hz — 82% of the 0.05 Hz budget, so the headroom is ~18%,
    /// not orders of magnitude. Tightening `f₀` to more decimals, or correcting
    /// the `l₁ = 8` run, is what would need this raised. It stays far below the
    /// tens of Hz that could move a grid decision: `params_to_tone` rejects a
    /// row only when the error exceeds half the harmonic spacing.
    #[test]
    fn annex_t_single_tone_raster() {
        for (id, row) in ANNEX_T.iter().enumerate().take(123).skip(5) {
            let Some(row) = row else {
                panic!("I_D {id} is a single-tone row and must be present");
            };
            assert_eq!(row.l1, row.l2, "I_D {id} is single-tone: l₁ must equal l₂");
            // The reference's own harmonic count for this code.
            let want_l1 = (f64::from(id as u32) / 12.8).ceil() as u8;
            assert_eq!(
                row.l1, want_l1,
                "I_D {id}: l₁ off the reference's ceil(I_D/12.8)"
            );
            let got = f64::from(row.f0) * f64::from(row.l1);
            let want = f64::from(id as u32) * 31.25;
            assert!(
                (got - want).abs() <= 0.05,
                "I_D {id}: l₁·f₀ = {got} Hz, raster wants {want} Hz (f₀ = {})",
                row.f0
            );
        }
    }

    /// The dual-tone rows are a separate population: `l₁ != l₂` is allowed and
    /// the raster does not apply, so the single-tone invariant must not be
    /// extended over them by a later edit.
    #[test]
    fn annex_t_dual_tone_rows_are_distinct_from_single_tone() {
        assert!(
            (123..128).all(|id| ANNEX_T[id].is_none()),
            "I_D 123..127 are reserved"
        );
        let dual = (128..255).filter_map(|id| ANNEX_T[id]).count();
        assert!(dual > 0, "the dual-tone block must be populated");
        assert!(
            (128..255)
                .filter_map(|id| ANNEX_T[id])
                .any(|row| row.l1 != row.l2),
            "dual-tone rows carry two different harmonic indices"
        );
    }
}
