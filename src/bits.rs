//! Bit-packing and bit-slicing primitives shared across wire formats.
//!
//! Wire formats in this crate pack fields at non-byte-aligned boundaries
//! and use specific bit orderings defined by their respective specs.
//! This module hosts the spec-traceable primitives that wire layers
//! compose.

/// Single entry in a bit-prioritization table: one quantized parameter
/// bit `(src_param, src_bit)` is transmitted at `(dst_vec, dst_bit)`
/// within the info-vector bundle.
///
/// Used by both [`crate::fullrate::priority`] (BABA-A §10) and
/// [`crate::halfrate::priority`] (BABA-A §16.7). The bit-priority tables in
/// `src/generated/` are `BitMap { ... }` literals, so this type must be in
/// scope at each `include!` site.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BitMap {
    pub src_param: u8,
    pub src_bit: u8,
    pub dst_vec: u8,
    pub dst_bit: u8,
}

/// Scatter the parameter bits of `b` into `V` info vectors as `map` directs.
/// All bit positions are LSB-first (bit 0 = LSB).
pub(crate) fn prioritize<const P: usize, const V: usize>(map: &[BitMap], b: &[u16; P]) -> [u16; V] {
    let mut u = [0u16; V];
    for m in map {
        let bit = (b[m.src_param as usize] >> m.src_bit) & 1;
        u[m.dst_vec as usize] |= bit << m.dst_bit;
    }
    u
}

/// Gather the info-vector bits of `u` back into `P` parameters as `map`
/// directs. Inverse of [`prioritize`]; parameters the map does not mention
/// stay zero.
pub(crate) fn deprioritize<const V: usize, const P: usize>(
    map: &[BitMap],
    u: &[u16; V],
) -> [u16; P] {
    let mut b = [0u16; P];
    for m in map {
        let bit = (u[m.dst_vec as usize] >> m.dst_bit) & 1;
        b[m.src_param as usize] |= bit << m.src_bit;
    }
    b
}

/// Mask with the low `width` bits set, for `width ≤ 16`.
pub(crate) const fn low_bits(width: u8) -> u16 {
    ((1u32 << width) - 1) as u16
}

/// Clear the bits of each word above its declared width.
pub(crate) fn mask_to_widths<const V: usize>(words: &[u16; V], widths: &[u8; V]) -> [u16; V] {
    core::array::from_fn(|i| words[i] & low_bits(widths[i]))
}

/// Sum of a width table, for compile-time checks on the frame layouts.
pub(crate) const fn total_width(widths: &[u8]) -> usize {
    let mut total = 0;
    let mut i = 0;
    while i < widths.len() {
        total += widths[i] as usize;
        i += 1;
    }
    total
}

/// Deterministic inputs shared by the wire-layer unit tests.
#[cfg(test)]
pub(crate) mod testutil {
    use super::low_bits;

    /// The Numerical Recipes 32-bit linear congruential generator.
    pub(crate) struct Lcg(pub u32);

    impl Lcg {
        pub(crate) fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
            self.0
        }
    }

    /// Pseudo-random words, each confined to its declared width.
    pub(crate) fn sample_words<const N: usize>(seed: u32, widths: &[u8; N]) -> [u16; N] {
        let mut lcg = Lcg(seed);
        core::array::from_fn(|i| (lcg.next() as u16) & low_bits(widths[i]))
    }

    /// Inflate a hard dibit stream into soft bits of uniform confidence,
    /// high bit of each dibit first.
    pub(crate) fn dibits_to_soft<const BITS: usize>(dibits: &[u8], confidence: i8) -> [i8; BITS] {
        assert_eq!(dibits.len() * 2, BITS);
        core::array::from_fn(|i| {
            let bit = (dibits[i / 2] >> (1 - i % 2)) & 1;
            if bit == 1 {
                confidence
            } else {
                -confidence
            }
        })
    }
}
