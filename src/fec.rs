//! Forward-error-correction primitives shared across wire formats.
//!
//! The P25 IMBE wire uses Golay(23,12) and Hamming(15,11) per
//! TIA-102.BABA-A §§1.5.1–1.5.2. This module implements both codes from
//! the systematic generator matrices given in that spec and exposes
//! `encode`/`decode` functions callable by the wire-format modules.
//!
//! Wire-format-specific FEC layout (which bits are covered by which code,
//! how they are interleaved, how PN demodulation fits in) lives in the
//! wire module — for IMBE, see [`crate::fullrate::fec`].
//!
//! Both codes are perfect (every 11-bit syndrome for Golay, every 4-bit
//! syndrome for Hamming maps to a unique minimum-weight error pattern),
//! so both decoders always produce a result. The returned `errors` field
//! counts how many bits were flipped to reach a valid codeword — that
//! equals the real number of channel errors only up to the code's
//! correction capacity (3 for Golay, 1 for Hamming). A received word
//! with more errors than that will miscorrect to the nearest codeword,
//! which is the accepted behaviour of bounded-distance decoding on a
//! perfect code.

/// Decoded result of a systematic FEC codeword.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FecDecoded {
    /// Information bits, LSB-aligned in a `u16`.
    pub info: u16,
    /// Number of bit errors corrected, or [`u8::MAX`] if uncorrectable.
    pub errors: u8,
}

/// Every XOR combination of up to six parity rows: `table[x]` is the XOR of
/// the `rows[i]` selected by the bits of `x`, MSB-first (`rows[0]` is selected
/// by bit `rows.len() - 1`, matching the generator matrices below).
///
/// Splitting an information word into two halves and looking each up here
/// replaces the bit-serial parity sum with two table reads.
const fn xor_combinations(rows: &[u16]) -> [u16; 64] {
    assert!(rows.len() <= 6);
    let mut table = [0u16; 64];
    let mut x = 0;
    while x < 1 << rows.len() {
        let mut i = 0;
        while i < rows.len() {
            if (x >> (rows.len() - 1 - i)) & 1 == 1 {
                table[x] ^= rows[i];
            }
            i += 1;
        }
        x += 1;
    }
    table
}

// ---------------------------------------------------------------------------
// Golay (23, 12), d = 7
// ---------------------------------------------------------------------------

/// Generator matrix for the [23, 12] Golay code in systematic form `[I₁₂ | P]`.
///
/// Source: TIA-102.BABA-A §1.5.1 (Section 7.3, Equation 81).
/// Generator polynomial `g(x) = x¹¹ + x⁹ + x⁷ + x⁶ + x⁵ + x + 1` (octal 6265).
///
/// Bit layout within each 23-bit row:
/// * bits 22..11 — identity portion, row `i` has a 1 at bit `22 - i`
/// * bits 10..0  — parity portion, bit 10 = x⁰ coefficient, bit 0 = x¹⁰
// digit grouping is the 12|11 systematic [I12 | P] split, not nibbles
#[allow(clippy::unusual_byte_groupings)]
const GOLAY_23_12_GEN: [u32; 12] = [
    0b100000000000_11000111010,
    0b010000000000_01100011101,
    0b001000000000_11110110100,
    0b000100000000_01111011010,
    0b000010000000_00111101101,
    0b000001000000_11011001100,
    0b000000100000_01101100110,
    0b000000010000_00110110011,
    0b000000001000_11011100011,
    0b000000000100_10101001011,
    0b000000000010_10010011111,
    0b000000000001_10001110101,
];

/// Parity contributed by the upper six information bits (`.0`, indexed by
/// `info >> 6`) and by the lower six (`.1`, indexed by `info & 0x3F`).
const GOLAY_PARITY: ([u16; 64], [u16; 64]) = {
    let mut rows = [0u16; 12];
    let mut i = 0;
    while i < 12 {
        rows[i] = (GOLAY_23_12_GEN[i] & 0x7FF) as u16;
        i += 1;
    }
    let (upper, lower) = rows.split_at(6);
    (xor_combinations(upper), xor_combinations(lower))
};

/// The 11 parity bits of a 12-bit information word.
const fn golay_parity(info: u32) -> u32 {
    (GOLAY_PARITY.0[(info >> 6) as usize & 0x3F] ^ GOLAY_PARITY.1[info as usize & 0x3F]) as u32
}

/// Encode 12 information bits into a 23-bit Golay codeword.
///
/// `info` is interpreted as a 12-bit value (bits 11..0 used, higher bits
/// ignored). The most significant information bit is `info[11]` and maps
/// to codeword bit 22.
pub fn golay_23_12_encode(info: u16) -> u32 {
    let info = u32::from(info) & 0xFFF;
    (info << 11) | golay_parity(info)
}

/// Compute the 11-bit syndrome of a 23-bit Golay codeword.
///
/// The parity-check matrix `H = [Pᵀ | I₁₁]` is derived from the generator
/// above, so the syndrome is the received parity XORed with the parity
/// recomputed from the received information bits.
const fn golay_23_12_syndrome(codeword: u32) -> usize {
    ((codeword & 0x7FF) ^ golay_parity((codeword >> 11) & 0xFFF)) as usize
}

/// Syndrome-to-error-pattern table for Golay [23, 12].
///
/// The code is perfect: the 2¹¹ = 2048 syndromes are in bijection with
/// the 2¹¹ error patterns of weight ≤ 3 (1 + 23 + 253 + 1771), so recording
/// each such pattern under its own syndrome fills every entry exactly once.
/// Syndrome 0 maps to the zero-error pattern.
static GOLAY_ERROR_PATTERN: [u32; 2048] = {
    let mut table = [0u32; 2048];
    let mut a = 0;
    while a < 23 {
        let one = 1u32 << a;
        table[golay_23_12_syndrome(one)] = one;
        let mut b = a + 1;
        while b < 23 {
            let two = one | (1u32 << b);
            table[golay_23_12_syndrome(two)] = two;
            let mut c = b + 1;
            while c < 23 {
                let three = two | (1u32 << c);
                table[golay_23_12_syndrome(three)] = three;
                c += 1;
            }
            b += 1;
        }
        a += 1;
    }
    table
};

/// Move a received 23-bit word to the nearest codeword. Returns the decoded
/// result and the codeword itself.
fn golay_23_12_correct(received: u32) -> (FecDecoded, u32) {
    let received = received & 0x7F_FFFF;
    let pattern = GOLAY_ERROR_PATTERN[golay_23_12_syndrome(received)];
    let codeword = received ^ pattern;
    let decoded = FecDecoded {
        info: (codeword >> 11) as u16,
        errors: pattern.count_ones() as u8,
    };
    (decoded, codeword)
}

/// Decode a 23-bit Golay codeword, correcting up to 3 bit errors.
///
/// The [23, 12] Golay code is perfect, so every syndrome has a unique
/// weight-≤3 error pattern, looked up in a precomputed table. Against a
/// received word with more than 3 bit errors the decoder produces a wrong
/// but deterministic result — a property of any bounded-distance decoder on
/// a perfect code.
pub fn golay_23_12_decode(codeword: u32) -> FecDecoded {
    golay_23_12_correct(codeword).0
}

// ---------------------------------------------------------------------------
// Extended Golay (24, 12), d = 8
// ---------------------------------------------------------------------------

/// Append the overall parity bit that extends a 23-bit Golay codeword to 24.
fn golay_extend(cw23: u32) -> u32 {
    (cw23 << 1) | (cw23.count_ones() & 1)
}

/// Encode 12 information bits into a 24-bit extended Golay codeword.
///
/// The [24, 12] code is the [23, 12] Golay with one overall parity bit
/// appended as the LSB (`bit 0`); the 23-bit Golay codeword occupies
/// bits 23..1.
pub fn golay_24_12_encode(info: u16) -> u32 {
    golay_extend(golay_23_12_encode(info))
}

/// Move a received 24-bit word to the codeword the inner [23, 12] decoder
/// settles on. Returns the decoded result and that 24-bit codeword.
///
/// The inner code always corrects to a pattern of weight ≤ 3. Comparing the
/// corrected word's overall parity with the received parity bit then says
/// whether the total error weight was even or odd: a mismatch means one more
/// error than the inner decoder saw, and a mismatch on top of three inner
/// errors means four — detected but not correctable.
fn golay_24_12_correct(received: u32) -> (FecDecoded, u32) {
    let received = received & 0xFF_FFFF;
    let (inner, cw23) = golay_23_12_correct(received >> 1);
    let codeword = golay_extend(cw23);
    let parity_matches = (codeword ^ received) & 1 == 0;
    let errors = match (parity_matches, inner.errors) {
        (true, n) => n,
        (false, 3) => u8::MAX,
        (false, n) => n + 1,
    };
    let decoded = FecDecoded {
        info: inner.info,
        errors,
    };
    (decoded, codeword)
}

/// Decode a 24-bit extended Golay codeword. Corrects up to 3 errors
/// and detects 4; when 4 errors are detected, [`FecDecoded::errors`]
/// is [`u8::MAX`] (sentinel) and `info` holds the best-effort guess
/// from the underlying [23, 12] decoder.
pub fn golay_24_12_decode(codeword: u32) -> FecDecoded {
    golay_24_12_correct(codeword).0
}

// ---------------------------------------------------------------------------
// Hamming (15, 11), d = 3
// ---------------------------------------------------------------------------

/// Parity rows for the [15, 11] Hamming code in systematic form `[I₁₁ | P]`.
///
/// Entry `i` is the 4-bit parity column contributed by information bit `i`,
/// MSB-first over the 11 info bits: the 11 nonzero 4-bit syndromes that are not
/// unit vectors, in descending order.
///
/// **The order is load-bearing and is not free to choose.** Reversing these rows
/// yields another perfectly good [15, 11] Hamming code that round-trips against
/// itself and corrects single errors — it is simply not the code P25 uses, so it
/// reports a spurious error on almost every frame off the air and "corrects" a
/// bit that was never wrong. `hamming_parity_columns_are_in_the_p25_order` below
/// holds the order in place and records the off-air measurement behind it.
const HAMMING_15_11_PARITY: [u16; 11] = [
    0b1111, 0b1110, 0b1101, 0b1100, 0b1011, 0b1010, 0b1001, 0b0111, 0b0110, 0b0101, 0b0011,
];

/// Parity contributed by the upper five information bits (`.0`, indexed by
/// `info >> 6`) and by the lower six (`.1`, indexed by `info & 0x3F`).
const HAMMING_PARITY: ([u16; 64], [u16; 64]) = {
    let (upper, lower) = HAMMING_15_11_PARITY.split_at(5);
    (xor_combinations(upper), xor_combinations(lower))
};

/// The information bit each syndrome says to flip: the bit whose parity
/// column equals the syndrome. Zero for the zero syndrome (no error) and for
/// the four unit-vector syndromes (the error is in a parity bit).
const HAMMING_INFO_FLIP: [u16; 16] = {
    let mut table = [0u16; 16];
    let mut i = 0;
    while i < 11 {
        table[HAMMING_15_11_PARITY[i] as usize] = 1 << (10 - i);
        i += 1;
    }
    table
};

/// The 4 parity bits of an 11-bit information word.
fn hamming_parity(info: u16) -> u16 {
    HAMMING_PARITY.0[usize::from(info >> 6) & 0x1F] ^ HAMMING_PARITY.1[usize::from(info) & 0x3F]
}

/// Encode 11 information bits into a 15-bit Hamming codeword.
///
/// `info` is interpreted as an 11-bit value. The most significant
/// information bit is `info[10]` and maps to codeword bit 14. The 4
/// parity bits occupy codeword bits 3..0 (MSB = p₀).
pub fn hamming_15_11_encode(info: u16) -> u16 {
    let info = info & 0x7FF;
    (info << 4) | hamming_parity(info)
}

/// Decode a 15-bit Hamming codeword, correcting up to 1 bit error.
///
/// The 4-bit syndrome locates the error:
/// * zero syndrome → no error, `errors = 0`
/// * syndrome equals one of the 11 parity rows → that info bit is flipped
///   and `errors = 1`
/// * syndrome is a unit vector (`0001`, `0010`, `0100`, `1000`) → the
///   corresponding parity bit is in error; no info bit is changed and
///   `errors = 1`
///
/// These 16 cases exhaust the syndrome space — [15, 11] Hamming is a
/// perfect code.
pub fn hamming_15_11_decode(codeword: u16) -> FecDecoded {
    let info = (codeword >> 4) & 0x7FF;
    let syndrome = (codeword & 0xF) ^ hamming_parity(info);
    FecDecoded {
        info: info ^ HAMMING_INFO_FLIP[usize::from(syndrome)],
        errors: u8::from(syndrome != 0),
    }
}

// ---------------------------------------------------------------------------
// Soft-decision variants (Chase-II decoding over least-reliable positions)
// ---------------------------------------------------------------------------
//
// Each soft bit is an `i8`: sign gives the hard decision (>0 → 1, ≤0 → 0),
// magnitude gives the confidence / LLR. Bit order within each array is
// MSB-first to match the hard-decoder conventions (so `soft[0]` is the
// most significant codeword bit — bit 22 for Golay-23, bit 23 for
// Golay-24, bit 14 for Hamming-15).
//
// The returned `FecDecoded::errors` is the Chase-winner's hard error
// count — i.e. the `errors` produced by the inner hard decode of the
// best candidate, not a soft metric. A codeword accepted with zero
// flips reports `errors = 0` even if the soft magnitudes were weak.

const CHASE_GOLAY_DEPTH: usize = 6;
const CHASE_HAMMING_DEPTH: usize = 3;

/// Soft-decision Golay(23, 12) decoder. Chase-II over the
/// `CHASE_GOLAY_DEPTH` least-reliable positions.
///
/// Flips every subset of weight ≤ 3 among those positions, hard-decodes
/// each candidate, and returns the result with minimum soft distance
/// to the received vector.
pub fn golay_23_12_decode_soft(soft: &[i8; 23]) -> FecDecoded {
    chase_decode::<23, CHASE_GOLAY_DEPTH>(soft, 3, golay_23_12_correct)
}

/// Soft-decision extended Golay(24, 12) decoder. Chase-II over the
/// `CHASE_GOLAY_DEPTH` least-reliable positions.
///
/// Extended Golay corrects up to 3 errors and detects 4 (d_min = 8);
/// the soft search flips weight-≤3 subsets. A candidate the hard decoder
/// flags uncorrectable is still ranked by the codeword it settled on; if it
/// wins, the sentinel [`u8::MAX`] propagates in [`FecDecoded::errors`].
pub fn golay_24_12_decode_soft(soft: &[i8; 24]) -> FecDecoded {
    chase_decode::<24, CHASE_GOLAY_DEPTH>(soft, 3, golay_24_12_correct)
}

/// Soft-decision Hamming(15, 11) decoder. Tries the hard decision
/// plus single-bit flips of each of the `CHASE_HAMMING_DEPTH`
/// least-reliable positions; returns the result with minimum soft
/// distance.
///
/// Hamming(15, 11) only corrects weight-1 errors on its own, so a
/// narrow search (single-bit flips) already covers the code's
/// bounded-distance envelope; deeper flips cannot improve hard
/// decodability and only risk miscorrection.
pub fn hamming_15_11_decode_soft(soft: &[i8; 15]) -> FecDecoded {
    chase_decode::<15, CHASE_HAMMING_DEPTH>(soft, 1, |received| {
        let decoded = hamming_15_11_decode(received as u16);
        (decoded, u32::from(hamming_15_11_encode(decoded.info)))
    })
}

/// The `DEPTH` positions in `soft` with the smallest `|soft[i]|`, least
/// reliable first. The index *is* the bit position (MSB-first within the
/// codeword).
fn least_reliable_positions<const N: usize, const DEPTH: usize>(soft: &[i8; N]) -> [usize; DEPTH] {
    let mut ranked: [(usize, u8); N] = core::array::from_fn(|i| (i, soft[i].unsigned_abs()));
    ranked.sort_unstable_by_key(|&(_, confidence)| confidence);
    core::array::from_fn(|i| ranked[i].0)
}

/// Indices of the set bits of `word`, lowest first.
fn set_bits(mut word: u32) -> impl Iterator<Item = usize> {
    core::iter::from_fn(move || {
        (word != 0).then(|| {
            let bit = word.trailing_zeros() as usize;
            word &= word - 1;
            bit
        })
    })
}

/// Chase-II core. Flips every subset of at most `max_flips` of the `DEPTH`
/// least-reliable positions (including the empty subset), runs `correct` on
/// each candidate, and returns the decode whose codeword is closest to
/// `soft`. Ties keep the earlier candidate.
///
/// `correct` maps a received word to its decoded result and the codeword the
/// hard decoder settled on. The soft distance of a codeword is the summed
/// magnitude of the positions where it disagrees with the hard decisions, so
/// only the differing bits are visited.
fn chase_decode<const N: usize, const DEPTH: usize>(
    soft: &[i8; N],
    max_flips: u32,
    correct: impl Fn(u32) -> (FecDecoded, u32),
) -> FecDecoded {
    let hard = hard_decisions(soft);
    // `soft[i]` lines up with codeword bit `N - 1 - i`.
    let weak = least_reliable_positions::<N, DEPTH>(soft).map(|pos| 1u32 << (N - 1 - pos));

    let score = |candidate: u32| {
        let (decoded, codeword) = correct(candidate);
        let distance: u32 = set_bits(codeword ^ hard)
            .map(|bit| u32::from(soft[N - 1 - bit].unsigned_abs()))
            .sum();
        (distance, decoded)
    };

    let mut best = score(hard);
    for subset in (1u32..1 << DEPTH).filter(|subset| subset.count_ones() <= max_flips) {
        let flips = set_bits(subset).fold(0, |flips, i| flips ^ weak[i]);
        let scored = score(hard ^ flips);
        if scored.0 < best.0 {
            best = scored;
        }
    }
    best.1
}

// ---------------------------------------------------------------------------
// Framing shared by the full-rate and half-rate wire layouts
// ---------------------------------------------------------------------------

/// One row of an interleaving table (BABA-A Annex H for full rate, Annex S
/// for half rate). Each dibit symbol carries two bits; this records which
/// code vector and which bit index within that vector each of them belongs
/// to. `bit1_*` is the dibit's high bit (sent first), `bit0_*` the low bit.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DibitMap {
    pub bit1_vec: u8,
    pub bit1_idx: u8,
    pub bit0_vec: u8,
    pub bit0_idx: u8,
}

/// Route each dibit's two bits into the `V` code vectors `table` assigns
/// them to. Vectors are LSB-first: element `k` at bit `k`.
#[inline]
pub(crate) fn deinterleave<const V: usize>(table: &[DibitMap], dibits: &[u8]) -> [u32; V] {
    let mut c = [0u32; V];
    for (entry, d) in table.iter().zip(dibits) {
        c[entry.bit1_vec as usize] |= u32::from((d >> 1) & 1) << entry.bit1_idx;
        c[entry.bit0_vec as usize] |= u32::from(d & 1) << entry.bit0_idx;
    }
    c
}

/// Inverse of [`deinterleave`]: collect one dibit per table row.
#[inline]
pub(crate) fn interleave<const S: usize, const V: usize>(
    table: &[DibitMap; S],
    codewords: &[u32; V],
) -> [u8; S] {
    let mut dibits = [0u8; S];
    for (dibit, entry) in dibits.iter_mut().zip(table) {
        let hi = ((codewords[entry.bit1_vec as usize] >> entry.bit1_idx) & 1) as u8;
        let lo = ((codewords[entry.bit0_vec as usize] >> entry.bit0_idx) & 1) as u8;
        *dibit = (hi << 1) | lo;
    }
    dibits
}

/// Soft counterpart of [`deinterleave`]. `soft[2 * sym]` is the high bit of
/// dibit `sym` and `soft[2 * sym + 1]` the low bit; `place(vec, idx, s)` is
/// called once per soft bit with the vector and LSB-first index it belongs to.
#[inline]
pub(crate) fn soft_deinterleave(
    table: &[DibitMap],
    soft: &[i8],
    mut place: impl FnMut(usize, usize, i8),
) {
    for (entry, pair) in table.iter().zip(soft.chunks_exact(2)) {
        place(entry.bit1_vec as usize, entry.bit1_idx as usize, pair[0]);
        place(entry.bit0_vec as usize, entry.bit0_idx as usize, pair[1]);
    }
}

/// Store `s` at LSB-first index `idx` of an MSB-first soft vector.
pub(crate) fn place_soft(vector: &mut [i8], idx: usize, s: i8) {
    vector[vector.len() - 1 - idx] = s;
}

/// Hard decisions of an MSB-first soft vector, packed with `soft[0]` as the
/// most significant bit.
pub(crate) fn hard_decisions(soft: &[i8]) -> u32 {
    soft.iter()
        .fold(0, |word, &s| (word << 1) | u32::from(s > 0))
}

/// The PN sequence of BABA-A §1.6 Eqs. 84–85, shared by both rates:
///
/// ```text
/// p_r(0) = 16 · û₀                              û₀ ∈ [0, 4095]
/// p_r(n) = (173 · p_r(n-1) + 13849) mod 65536   1 ≤ n < N
/// ```
///
/// `u0` is reduced to its 12-bit domain first.
#[inline]
pub(crate) fn pn_sequence<const N: usize>(u0: u16) -> [u16; N] {
    let mut pr = [0u16; N];
    pr[0] = (u0 & 0x0FFF) * 16;
    for n in 1..N {
        pr[n] = pr[n - 1].wrapping_mul(173).wrapping_add(13849);
    }
    pr
}

/// Pack the mask bits of a run of PN values, `⌊p_r(n) / 32768⌋` each
/// (Eqs. 86–93), with the first value at the highest bit — the
/// first-transmitted bit of the code vector it masks.
#[inline]
pub(crate) fn pn_mask(pr: &[u16]) -> u32 {
    pr.iter()
        .fold(0, |mask, &p| (mask << 1) | u32::from(p >> 15))
}

/// XOR a hard PN mask into a soft codeword vector, preserving magnitudes.
/// Each mask bit that is 1 flips the sign of the corresponding soft bit;
/// 0 leaves it alone.
///
/// `mask` is LSB-first (element `k` at bit `k`), as the hard modulation
/// masks are. `soft` is MSB-first of width `W`: position 0 of `soft`
/// corresponds to bit `W - 1` of `mask`.
pub fn soft_demodulate_vector<const W: usize>(soft: &mut [i8; W], mask: u32) {
    for (i, s) in soft.iter_mut().enumerate() {
        if (mask >> (W - 1 - i)) & 1 == 1 {
            *s = s.saturating_neg();
        }
    }
}

/// Position in a soft-bit stream of the bit that `table` routes to index
/// `idx` of code vector `vec`.
#[cfg(test)]
pub(crate) fn soft_index(table: &[DibitMap], vec: u8, idx: u8) -> usize {
    table
        .iter()
        .enumerate()
        .find_map(|(sym, e)| {
            if (e.bit1_vec, e.bit1_idx) == (vec, idx) {
                Some(2 * sym)
            } else if (e.bit0_vec, e.bit0_idx) == (vec, idx) {
                Some(2 * sym + 1)
            } else {
                None
            }
        })
        .expect("the interleave table covers every (vec, idx)")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn golay_roundtrip_all_info_words() {
        for info in 0u16..(1 << 12) {
            let cw = golay_23_12_encode(info);
            assert!(cw >> 23 == 0, "encoded word must fit in 23 bits");
            let d = golay_23_12_decode(cw);
            assert_eq!(d.info, info);
            assert_eq!(d.errors, 0);
        }
    }

    #[test]
    fn golay_minimum_distance_is_seven() {
        // Every nonzero codeword must have weight at least 7.
        for info in 1u16..(1 << 12) {
            let cw = golay_23_12_encode(info);
            assert!(
                cw.count_ones() >= 7,
                "codeword for info 0x{:03x} has weight {}",
                info,
                cw.count_ones()
            );
        }
    }

    #[test]
    fn golay_corrects_up_to_three_errors() {
        // Sample a handful of info words and systematically flip up to 3 bits.
        for info in [0x000u16, 0x001, 0x555, 0xAAA, 0xFFF] {
            let cw = golay_23_12_encode(info);
            for a in 0..23 {
                for b in a..23 {
                    for c in b..23 {
                        let mut err = 1u32 << a;
                        if b != a {
                            err |= 1u32 << b;
                        }
                        if c != b {
                            err |= 1u32 << c;
                        }
                        let received = cw ^ err;
                        let d = golay_23_12_decode(received);
                        assert_eq!(d.info, info, "info={info:03x} err={err:07x}");
                        assert_eq!(d.errors, err.count_ones() as u8);
                    }
                }
            }
        }
    }

    #[test]
    fn hamming_roundtrip_all_info_words() {
        for info in 0u16..(1 << 11) {
            let cw = hamming_15_11_encode(info);
            assert!(cw >> 15 == 0);
            let d = hamming_15_11_decode(cw);
            assert_eq!(d.info, info);
            assert_eq!(d.errors, 0);
        }
    }

    #[test]
    fn hamming_minimum_distance_is_three() {
        for info in 1u16..(1 << 11) {
            let cw = hamming_15_11_encode(info);
            assert!(cw.count_ones() >= 3);
        }
    }

    #[test]
    fn hamming_corrects_any_single_error() {
        for info in [0x000u16, 0x001, 0x555, 0x2AA, 0x7FF] {
            let cw = hamming_15_11_encode(info);
            for bit in 0..15 {
                let received = cw ^ (1u16 << bit);
                let d = hamming_15_11_decode(received);
                assert_eq!(d.info, info, "info={info:03x} bit={bit}");
                assert_eq!(d.errors, 1);
            }
        }
    }

    #[test]
    fn golay_24_12_roundtrip_all_info_words() {
        for info in 0u16..(1 << 12) {
            let cw = golay_24_12_encode(info);
            assert!(cw >> 24 == 0, "encoded word must fit in 24 bits");
            let d = golay_24_12_decode(cw);
            assert_eq!(d.info, info);
            assert_eq!(d.errors, 0);
        }
    }

    #[test]
    fn golay_24_12_minimum_distance_is_eight() {
        for info in 1u16..(1 << 12) {
            let cw = golay_24_12_encode(info);
            assert!(
                cw.count_ones() >= 8,
                "info 0x{info:03x}: weight {}",
                cw.count_ones()
            );
        }
    }

    #[test]
    fn golay_24_12_corrects_single_and_triple_errors() {
        let info = 0x555u16;
        let cw = golay_24_12_encode(info);
        // Exhaustive single-bit flips: must correct, err = 1.
        for bit in 0..24 {
            let d = golay_24_12_decode(cw ^ (1 << bit));
            assert_eq!(d.info, info, "single bit {bit}");
            assert_eq!(d.errors, 1);
        }
        // A known weight-3 pattern must correct with errors = 3.
        let e3 = (1u32 << 0) | (1u32 << 5) | (1u32 << 18);
        let d = golay_24_12_decode(cw ^ e3);
        assert_eq!(d.info, info);
        assert_eq!(d.errors, 3);
    }

    #[test]
    fn golay_24_12_detects_some_four_error_patterns() {
        // The extended Golay's raison d'être: d_min = 8 gives
        // error-detection capability up to weight 4. Flipping four
        // arbitrarily-chosen bits must trigger the parity-mismatch
        // path at least some of the time (sentinel = u8::MAX).
        let info = 0xABCu16;
        let cw = golay_24_12_encode(info);
        let mut detected = 0usize;
        let mut total = 0usize;
        for a in 0..24 {
            for b in (a + 1)..24 {
                for c in (b + 1)..24 {
                    for d_bit in (c + 1)..24 {
                        let err = (1u32 << a) | (1u32 << b) | (1u32 << c) | (1u32 << d_bit);
                        let res = golay_24_12_decode(cw ^ err);
                        total += 1;
                        if res.errors == u8::MAX {
                            detected += 1;
                        }
                    }
                }
            }
        }
        // Not all 4-error patterns are caught (the inner [23,12]
        // sometimes happens to decode to the correct info word),
        // but most should be. Expect >half.
        assert!(
            detected * 2 > total,
            "detected only {detected}/{total} four-error patterns"
        );
    }

    #[test]
    fn golay_decodes_every_syndrome() {
        // Perfect-code property: every 11-bit syndrome has a weight-≤3
        // preimage. Verify by decoding every possible received word with
        // zero info bits — each syndrome must resolve to some pattern.
        let zero_cw = golay_23_12_encode(0);
        for syndrome_bits in 0u32..(1 << 11) {
            let received = zero_cw ^ syndrome_bits;
            let d = golay_23_12_decode(received);
            assert!(d.errors <= 3);
        }
    }

    // -----------------------------------------------------------------
    // Soft-decision variants
    // -----------------------------------------------------------------

    /// Render a codeword as a soft vector of uniform confidence (MSB-first).
    fn codeword_to_soft<const N: usize>(cw: u32, confidence: i8) -> [i8; N] {
        core::array::from_fn(|i| {
            if (cw >> (N - 1 - i)) & 1 == 1 {
                confidence
            } else {
                -confidence
            }
        })
    }

    #[test]
    fn soft_golay_23_roundtrip_high_confidence() {
        for info in 0u16..(1 << 12) {
            let cw = golay_23_12_encode(info);
            let soft: [i8; 23] = codeword_to_soft(cw, 120);
            let d = golay_23_12_decode_soft(&soft);
            assert_eq!(d.info, info);
            assert_eq!(d.errors, 0);
        }
    }

    #[test]
    fn soft_golay_23_corrects_weak_errors_beyond_hard_capacity() {
        // Flip 4 bits but make them all weak. Hard decode miscorrects;
        // soft decode should still recover the original info word by
        // exploring flips over the weakest positions.
        let info = 0b110011001100u16;
        let cw = golay_23_12_encode(info);
        let mut soft: [i8; 23] = codeword_to_soft(cw, 120);
        for pos in [0, 5, 10, 15] {
            soft[pos] = -soft[pos].signum() * 4;
        }
        let d = golay_23_12_decode_soft(&soft);
        assert_eq!(d.info, info);
    }

    #[test]
    fn soft_golay_23_matches_hard_on_strong_input() {
        let info = 0b101101010010u16;
        let cw = golay_23_12_encode(info);
        let soft: [i8; 23] = codeword_to_soft(cw, 127);
        let soft_d = golay_23_12_decode_soft(&soft);
        let hard_d = golay_23_12_decode(cw);
        assert_eq!(soft_d.info, hard_d.info);
        assert_eq!(soft_d.errors, 0);
    }

    #[test]
    fn soft_golay_24_roundtrip_high_confidence() {
        for info in [0x000u16, 0x001, 0x555, 0xAAA, 0xFFF, 0xABC] {
            let cw = golay_24_12_encode(info);
            let soft: [i8; 24] = codeword_to_soft(cw, 120);
            let d = golay_24_12_decode_soft(&soft);
            assert_eq!(d.info, info);
            assert_eq!(d.errors, 0);
        }
    }

    #[test]
    fn soft_hamming_15_roundtrip_high_confidence() {
        for info in 0u16..(1 << 11) {
            let cw = hamming_15_11_encode(info);
            let soft: [i8; 15] = codeword_to_soft(u32::from(cw), 120);
            let d = hamming_15_11_decode_soft(&soft);
            assert_eq!(d.info, info);
            assert_eq!(d.errors, 0);
        }
    }

    #[test]
    fn soft_hamming_15_corrects_single_error() {
        let info = 0x2AAu16;
        let cw = hamming_15_11_encode(info);
        for bit in 0..15 {
            let mut soft: [i8; 15] = codeword_to_soft(u32::from(cw), 120);
            soft[bit] = -soft[bit];
            let d = hamming_15_11_decode_soft(&soft);
            assert_eq!(d.info, info, "bit {bit}");
            assert_eq!(d.errors, 1);
        }
    }

    #[test]
    fn soft_hamming_15_prefers_weak_flip_over_miscorrection() {
        // Construct a vector where the hard-decision path miscorrects
        // a strong bit but the soft path finds a cheaper weak-bit flip
        // that lands on the same codeword. Flip info bit 0 (cw bit 4)
        // at low confidence; all other bits at high confidence.
        let info = 0x555u16;
        let cw = hamming_15_11_encode(info);
        let mut soft: [i8; 15] = codeword_to_soft(u32::from(cw), 127);
        // Position 10 is info bit 0 (cw bit 4 is position 10 MSB-first:
        // N=15, bit index 4 corresponds to soft[15-1-4] = soft[10]).
        soft[10] = -soft[10].signum() * 3;
        let d = hamming_15_11_decode_soft(&soft);
        assert_eq!(d.info, info);
        assert_eq!(d.errors, 1);
    }

    /// Pin the Hamming parity column order.
    ///
    /// Reversing these rows produces a different-but-valid [15, 11] Hamming
    /// code, so every round-trip test in this file passes under the reversal
    /// too. A shared-table defect is invisible to any check that encodes and
    /// decodes through the same table; the only things that catch this one are
    /// this constant and real traffic. Measured over 612 real off-air IMBE
    /// frames, the reversed order flags an error on 98.7 % of frames while the
    /// Golay vectors of the same frames flag 2.9 %; with this order both rates
    /// are 2.9 %, on the same 18 RF-damaged frames.
    ///
    /// That capture is not committed: it is real public-safety voice traffic,
    /// and 612 IMBE frames reconstruct to audible speech.
    #[test]
    fn hamming_parity_columns_are_in_the_p25_order() {
        assert_eq!(
            HAMMING_15_11_PARITY,
            [0xF, 0xE, 0xD, 0xC, 0xB, 0xA, 0x9, 0x7, 0x6, 0x5, 0x3]
        );
        // Descending, and exactly the nonzero non-unit nibbles: the property
        // the order has to satisfy, stated independently of the literal above.
        let mut seen = HAMMING_15_11_PARITY.to_vec();
        assert!(seen.windows(2).all(|w| w[0] > w[1]), "must be descending");
        seen.sort_unstable();
        let expect: Vec<u16> = (1u16..16).filter(|n| n.count_ones() > 1).collect();
        assert_eq!(seen, expect);
    }
}
