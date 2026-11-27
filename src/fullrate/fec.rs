//! IMBE-specific FEC layout — which bits are covered by which code,
//! how PN modulation is composed on top, and how vectors are assembled
//! into a 144-bit frame.
//!
//! Per TIA-102.BABA-A. This module composes the generic Golay/Hamming
//! primitives in [`crate::fec`] into the full-rate wire layout and
//! carries the Annex H interleaving table (frozen in
//! `src/generated/annex_h.rs`).
//!
//! ## Bit-ordering convention (frame-wide)
//!
//! Each code vector is carried in a `u32` with **element `k` at bit `k`**
//! (LSB-first element ordering). For the 23-bit Golay codewords this
//! means bit 22 is the first-sent bit (the codeword's MSB). For the
//! 15-bit Hamming codewords, bit 14 is the MSB; for the 7-bit uncoded
//! vector, bit 6 is the MSB. Annex H uses matching index numbering
//! (`c0[22]` refers to `u32` bit 22 of `c0`), as does the PN mask
//! generator below.
//!
//! ## PN modulation (§1.6)
//!
//! After FEC encoding, every code vector except `v̂₀` and `v̂₇` is XORed
//! with a pseudo-noise mask derived from the 12-bit Golay info word `û₀`.
//! The decoder therefore Golay-decodes `c̃₀` first (since `m̂₀ = 0`),
//! recovers `û₀`, generates masks, then demodulates `c̃₁..c̃₆`. `c̃₇` is
//! passed through untouched because `m̂₇ = 0` (and `v̂₇` is uncoded).
//!
//! The seed uses **all 12 bits of `û₀`** (pitch `b₀` plus the spectral
//! MSBs that share the Golay vector), not only the 8-bit `b₀` pitch
//! value — see §1.6 correction note.

use super::frame::CODE_WIDTHS;
use crate::fec::DibitMap;

/// Length of the full-rate PN sequence: `p_r(0)` seed plus `p_r(1..=114)`
/// for the six non-zero masks (23 + 23 + 23 + 15 + 15 + 15 = 114 bits).
pub const PN_SEQ_LEN: usize = 115;

/// Generate the full-rate PN sequence `p_r(0..=114)`.
///
/// Per BABA-A §1.6 Eqs. 84–85:
///
/// ```text
/// p_r(0) = 16 · û₀                              û₀ ∈ [0, 4095]
/// p_r(n) = (173 · p_r(n-1) + 13849) mod 65536   1 ≤ n ≤ 114
/// ```
///
/// Each element is a 16-bit unsigned integer. The mask bit for position
/// `n` is the MSB of `p_r(n)` (bit 15).
///
/// Over-width `u0` is masked to the 12-bit domain (never panics).
pub fn pn_sequence(u0: u16) -> [u16; PN_SEQ_LEN] {
    crate::fec::pn_sequence(u0)
}

/// Compute the 8 PN modulation masks `m̂₀..m̂₇` for full-rate IMBE.
///
/// Returns one `u32` per vector with mask bits packed at positions
/// `0..CODE_WIDTHS[i]`. The first PN value `p_r(start)` lands at
/// the highest used bit (`len-1`); the last PN value `p_r(start+len-1)`
/// lands at bit 0.
///
/// **PN-to-codeword alignment.** In this crate's codeword storage
/// convention, `u32` bit `(len-1)` is the first-transmitted (MSB) bit of
/// the codeword (per the Annex H deinterleaver: row 0 routes
/// `c0[22]` — the first dibit's high bit — to `u32` bit 22). Aligning
/// the first PN value with the first-transmitted bit means the PN
/// advances *with* transmission order, which is what the reference's encoder
/// produces: every mask recovered from the reference `tv-std/tv/p25/`
/// reference vectors matches this packing.
///
/// Note: the spec's §1.6 C code documents `MASK_RANGE` with element-k-
/// at-bit-k packing, which is self-consistent but differs from the
/// codeword bit ordering at the wire boundary. The disagreement is
/// invisible in encode→decode roundtrips that share both ends.
///
/// * `m̂₀` and `m̂₇` are always zero (Eqs. 86, 93).
/// * `m̂₁..m̂₃` each consume 23 PN indices at offsets 1, 24, 47.
/// * `m̂₄..m̂₆` each consume 15 PN indices at offsets 70, 85, 100.
///
/// Total PN indices consumed: 114, matching the sum of the six modulated
/// vector lengths.
pub fn modulation_masks(u0: u16) -> [u32; 8] {
    let pr = pn_sequence(u0);
    let mut masks = [0u32; 8];
    let mut start = 1;
    for (mask, &len) in masks.iter_mut().zip(&CODE_WIDTHS).skip(1).take(6) {
        let end = start + usize::from(len);
        *mask = crate::fec::pn_mask(&pr[start..end]);
        start = end;
    }
    debug_assert_eq!(start, PN_SEQ_LEN);
    masks
}

/// Demodulate a full-rate frame's 8 encoded vectors `c̃₀..c̃₇` to recover
/// `v̂₀..v̂₇`.
///
/// The caller must first obtain `û₀` by Golay-decoding `c̃₀` (since
/// `m̂₀ = 0`, `c̃₀` is identical to `v̂₀` and can be decoded directly by
/// [`crate::fec::golay_23_12_decode`]). This function then XORs `c̃₁..c̃₆`
/// with their masks and returns `v̂₀..v̂₇` (with `v̂₀ = c̃₀` and
/// `v̂₇ = c̃₇` passed through).
pub fn demodulate(codewords: [u32; 8], u0: u16) -> [u32; 8] {
    let masks = modulation_masks(u0);
    core::array::from_fn(|i| codewords[i] ^ masks[i])
}

// ---------------------------------------------------------------------------
// Annex H — full-rate interleaving
// ---------------------------------------------------------------------------

include!("../generated/annex_h.rs");

/// Deinterleave a 144-bit IMBE frame (72 dibit symbols) into the 8
/// code vectors `c₀..c₇` per BABA-A Annex H.
///
/// Each input byte is a dibit in `0..=3`: bit 1 is the high (first-sent)
/// bit, bit 0 is the low bit. Output vector lengths are 23, 23, 23, 23,
/// 15, 15, 15, 7 bits respectively, packed LSB-first per the module-level
/// convention (element `k` at bit `k`).
pub fn deinterleave(dibits: &[u8; 72]) -> [u32; 8] {
    crate::fec::deinterleave(&ANNEX_H, dibits)
}

/// Interleave 8 code vectors `c₀..c₇` into a 144-bit IMBE frame
/// (72 dibit symbols) per BABA-A Annex H.
///
/// Inverse of [`deinterleave`]. Useful for encode paths and
/// roundtrip tests.
pub fn interleave(codewords: &[u32; 8]) -> [u8; 72] {
    crate::fec::interleave(&ANNEX_H, codewords)
}

/// Total soft-bit count for a full-rate IMBE frame (72 dibits × 2).
pub const SOFT_BITS: usize = 144;

/// Soft-deinterleave a 144-bit soft stream into 8 MSB-first soft code
/// vectors sized per [`CODE_WIDTHS`]: four 23-bit, three 15-bit,
/// one 7-bit.
///
/// Input layout: `soft[2*sym]` is the high bit of dibit `sym`,
/// `soft[2*sym + 1]` is the low bit. This matches the `hi,lo` pairing
/// produced by the hard [`deinterleave`] + the common C4FM dibit
/// convention.
///
/// Each output vector is MSB-first so it can be fed directly into the
/// soft FEC decoders ([`crate::fec::golay_23_12_decode_soft`] /
/// [`crate::fec::hamming_15_11_decode_soft`]) without further
/// re-ordering.
///
/// Returns three arrays sized for the three wire-format regimes
/// (Golay-23, Hamming-15, uncoded) rather than a ragged `[[i8; W]; 8]`
/// so the caller can pass each vector directly to the appropriately-
/// typed soft decoder without slicing.
pub fn soft_deinterleave(soft: &[i8; SOFT_BITS]) -> SoftCodeVectors {
    let mut out = SoftCodeVectors::default();
    crate::fec::soft_deinterleave(&ANNEX_H, soft, |vec_idx, idx, s| {
        let vector: &mut [i8] = match vec_idx {
            0..=3 => &mut out.golay[vec_idx],
            4..=6 => &mut out.hamming[vec_idx - 4],
            _ => &mut out.uncoded,
        };
        crate::fec::place_soft(vector, idx, s);
    });
    out
}

/// Soft-deinterleaved code vectors for a full-rate IMBE frame. Four
/// 23-bit Golay-coded vectors (`c̃₀..c̃₃`), three 15-bit Hamming-coded
/// vectors (`c̃₄..c̃₆`), and one 7-bit uncoded vector (`c̃₇`). All
/// vectors are MSB-first.
#[derive(Clone, Copy, Debug, Default)]
pub struct SoftCodeVectors {
    /// `c̃₀..c̃₃` — soft Golay-23 codewords, MSB at index 0.
    pub golay: [[i8; 23]; 4],
    /// `c̃₄..c̃₆` — soft Hamming-15 codewords, MSB at index 0.
    pub hamming: [[i8; 15]; 3],
    /// `c̃₇` — 7-bit uncoded, MSB at index 0.
    pub uncoded: [i8; 7],
}

pub use crate::fec::soft_demodulate_vector;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::testutil::Lcg;

    /// Mask that keeps only the valid bits of code vector `i`.
    fn valid_mask(i: usize) -> u32 {
        (1u32 << CODE_WIDTHS[i]) - 1
    }

    #[test]
    fn pn_sequence_follows_the_recurrence() {
        // Worked by hand from Eqs. 84–85: 173·0 + 13849, then
        // 174·13849 mod 65536; and from seed 16, 173·16 + 13849 = 16617,
        // then (173·16617 + 13849) mod 65536.
        assert_eq!(pn_sequence(0)[..3], [0, 13849, 50430]);
        assert_eq!(pn_sequence(1)[..3], [16, 16617, 5006]);
        for u0 in [0u16, 1, 7, 255, 4095] {
            assert_eq!(pn_sequence(u0)[0], u0 * 16);
        }
    }

    #[test]
    fn masks_zero_and_seven_are_zero() {
        for u0 in [0u16, 1, 42, 4095] {
            let m = modulation_masks(u0);
            assert_eq!(m[0], 0, "m̂₀ must be zero (Eq. 86), u0={u0}");
            assert_eq!(m[7], 0, "m̂₇ must be zero (Eq. 93), u0={u0}");
        }
    }

    #[test]
    fn masks_fit_within_vector_lengths() {
        for u0 in [0u16, 1, 42, 4095] {
            for (i, &m) in modulation_masks(u0).iter().enumerate() {
                assert_eq!(
                    m & !valid_mask(i),
                    0,
                    "mask {i} has a bit beyond its vector (u0={u0}, m=0x{m:x})"
                );
            }
        }
    }

    #[test]
    fn modulation_is_self_inverse() {
        // v̂ ⊕ m̂ = c̃, c̃ ⊕ m̂ = v̂.
        let u0 = 0xABC;
        let masks = modulation_masks(u0);
        let v: [u32; 8] = [0x123, 0x456, 0x789, 0xABC, 0x111, 0x222, 0x333, 0x44];
        let c: [u32; 8] = std::array::from_fn(|i| v[i] ^ masks[i]);
        assert_eq!(demodulate(c, u0), v);
    }

    #[test]
    fn different_u0_produce_different_masks() {
        let m1 = modulation_masks(1);
        let m2 = modulation_masks(2);
        assert!((1..=6).any(|i| m1[i] != m2[i]), "masks should depend on u0");
    }

    // ---- Annex H interleaving ---------------------------------------------

    #[test]
    fn interleave_table_covers_every_codeword_bit_exactly_once() {
        // 144 dibit bits should map 1:1 onto (vector, bit_index) across
        // the 8 vectors' 23+23+23+23+15+15+15+7 = 144 positions.
        let mut seen = [[false; 23]; 8];
        for entry in ANNEX_H.iter() {
            for (v, i) in [
                (entry.bit1_vec, entry.bit1_idx),
                (entry.bit0_vec, entry.bit0_idx),
            ] {
                assert!(i < CODE_WIDTHS[v as usize]);
                assert!(
                    !seen[v as usize][i as usize],
                    "double coverage at ({v}, {i})"
                );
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
        let mut lcg = Lcg(0xCAFEBABE);
        let cw: [u32; 8] = std::array::from_fn(|i| lcg.next() & valid_mask(i));
        let dibits = interleave(&cw);
        for (s, d) in dibits.iter().enumerate() {
            assert!(*d < 4, "symbol {s} produced {d} (not a dibit)");
        }
        assert_eq!(deinterleave(&dibits), cw);
    }

    #[test]
    fn deinterleave_interleave_roundtrip() {
        // Other direction: arbitrary 72-dibit stream → 8 codewords →
        // re-interleave → same stream.
        let mut lcg = Lcg(0xDEADBEEF);
        // Top two bits: the low bits of an LCG are its weakest.
        let dibits: [u8; 72] = std::array::from_fn(|_| (lcg.next() >> 30) as u8);
        let cw = deinterleave(&dibits);
        for (i, c) in cw.iter().enumerate() {
            assert_eq!(c & !valid_mask(i), 0, "c[{i}] has bits beyond its width");
        }
        assert_eq!(interleave(&cw), dibits);
    }

    #[test]
    fn single_bit_propagates_to_one_dibit_position() {
        // Setting exactly one bit in one codeword should produce a
        // frame with exactly one '1' dibit-bit set.
        for (v, &width) in CODE_WIDTHS.iter().enumerate() {
            for idx in 0..width {
                let mut cw = [0u32; 8];
                cw[v] = 1u32 << idx;
                let dibits = interleave(&cw);
                let ones: u32 = dibits.iter().map(|d| u32::from(*d).count_ones()).sum();
                assert_eq!(
                    ones, 1,
                    "single bit at (v={v}, idx={idx}) produced {ones} dibit-bits"
                );
                assert_eq!(deinterleave(&dibits), cw);
            }
        }
    }
}
