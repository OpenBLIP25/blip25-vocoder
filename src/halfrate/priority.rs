//! Bit prioritization — the layer between the AMBE+2 info vectors
//! `û_i` and the quantized voice parameters `b̂_l`.
//!
//! Per BABA-A §16.7, Tables 15–18. The mapping is fixed (L-independent)
//! because the half-rate pitch index encodes the `(L, ω₀)` pair via
//! Annex L rather than occupying variable-width coefficient fields.
//!
//! The table is frozen into `src/generated/ambe_bit_priority.rs` — normative
//! TIA-102 Annex data. Do not hand-edit it; the tests below enforce its
//! coverage invariants.

use crate::bits::{total_width, BitMap};

include!("../generated/ambe_bit_priority.rs");

/// Number of half-rate parameters: `b̂₀..b̂₈`.
pub const PARAM_COUNT: usize = 9;

/// Half-rate parameter widths in bits, indexed by `src_param`.
/// Source: BABA-A §16.7:
/// `b̂₀=7, b̂₁=5, b̂₂=5, b̂₃=9, b̂₄=7, b̂₅=5, b̂₆=4, b̂₇=4, b̂₈=3`; sum = 49.
pub const PARAM_WIDTHS: [u8; PARAM_COUNT] = [7, 5, 5, 9, 7, 5, 4, 4, 3];

/// Half-rate info vector widths: the same table as
/// [`super::frame::INFO_WIDTHS`], under the name this module has always
/// exported.
pub use super::frame::INFO_WIDTHS as VECTOR_WIDTHS;

const _: () = assert!(total_width(&PARAM_WIDTHS) == total_width(&VECTOR_WIDTHS));

/// Prioritize a quantized half-rate parameter array `b̂₀..b̂₈`
/// into the 4 info vectors `û₀..û₃`.
pub fn prioritize(b: &[u16; PARAM_COUNT]) -> [u16; 4] {
    crate::bits::prioritize(&AMBE_BIT_MAP, b)
}

/// Deprioritize 4 info vectors `û₀..û₃` into a quantized parameter
/// array `b̂₀..b̂₈`.
pub fn deprioritize(u: &[u16; 4]) -> [u16; PARAM_COUNT] {
    crate::bits::deprioritize(&AMBE_BIT_MAP, u)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::low_bits;
    use crate::bits::testutil::sample_words;

    fn sample_b(seed: u32) -> [u16; PARAM_COUNT] {
        sample_words(seed, &PARAM_WIDTHS)
    }

    #[test]
    fn roundtrip_sampled() {
        for seed in [1u32, 0xDEADBEEF, 0xCAFEBABE, 0xA5A5A5A5, 42] {
            let b = sample_b(seed);
            let u = prioritize(&b);
            for (i, &w) in VECTOR_WIDTHS.iter().enumerate() {
                assert_eq!(
                    u[i] & !low_bits(w),
                    0,
                    "seed 0x{seed:08x}: û{i} has bits beyond width {w}"
                );
            }
            let b2 = deprioritize(&u);
            assert_eq!(b2, b, "seed 0x{seed:08x}");
        }
    }

    #[test]
    fn zero_prioritizes_to_zero() {
        let u = prioritize(&[0u16; PARAM_COUNT]);
        assert_eq!(u, [0u16; 4]);
    }

    #[test]
    fn single_bit_propagation() {
        for m in AMBE_BIT_MAP.iter() {
            let mut b = [0u16; PARAM_COUNT];
            b[m.src_param as usize] = 1 << m.src_bit;
            let u = prioritize(&b);
            let ones: u32 = u.iter().map(|x| x.count_ones()).sum();
            assert_eq!(ones, 1);
            let b2 = deprioritize(&u);
            assert_eq!(b2, b);
        }
    }
}
