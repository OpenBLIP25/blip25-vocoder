//! Fixed-point primitives shared by the whole codec core.
//!
//! The reference vocoder is x86 code, and these are the handful of arithmetic
//! idioms its compiler emitted everywhere: shifts whose count is a signed
//! exponent, 16-bit halves of a 32-bit accumulator, and the 64-bit shift
//! helpers of its runtime library. Each is written once here, with the edge
//! behaviour the original has, because the codec's bit-exactness depends on
//! those edges.

/// Shift a 32-bit accumulator by a signed exponent.
///
/// A non-negative count shifts left, wrapping, with the count taken modulo 32
/// as x86 does. A negative count shifts right arithmetically, and anything
/// below −30 is a full sign fill. Callers pass unclamped exponent differences,
/// so every one of those cases is reached.
#[inline]
pub fn shift32(v: i32, count: i16) -> i32 {
    if count >= 0 {
        v.wrapping_shl(count as u32)
    } else if count < -30 {
        v >> 31
    } else {
        v >> -count
    }
}

/// The high word of a 32-bit accumulator: a Q31 value truncated to Q15.
#[inline]
pub fn high16(v: i32) -> i16 {
    (v >> 16) as i16
}

/// Promote a 16-bit value to the high word of a 32-bit accumulator.
#[inline]
pub fn up16(x: i16) -> i32 {
    (x as i32) << 16
}

/// 64-bit left shift with the semantics of the reference's runtime helper
/// (`__allshl`): a count of 64 or more clears the value.
#[inline]
pub fn shl64(v: i64, count: u8) -> i64 {
    if count >= 64 {
        0
    } else {
        ((v as u64) << count) as i64
    }
}

/// 64-bit arithmetic right shift with the semantics of the reference's runtime
/// helper (`__allshr`): a count of 64 or more leaves only the sign.
#[inline]
pub fn sar64(v: i64, count: u8) -> i64 {
    v >> count.min(63)
}

/// Read a 32-bit value stored little-endian across two 16-bit words.
///
/// Codec state is a flat array of 16-bit words, as in the reference; its
/// 32-bit fields occupy two consecutive words, low half first.
#[inline]
pub fn read_i32(words: &[i16], at: usize) -> i32 {
    (words[at] as u16 as i32) | ((words[at + 1] as i32) << 16)
}

/// Store a 32-bit value across two 16-bit words, low half first.
#[inline]
pub fn write_i32(words: &mut [i16], at: usize, v: i32) {
    words[at] = v as i16;
    words[at + 1] = (v >> 16) as i16;
}

/// 16-bit left shift with an x86 count: the count is taken modulo 32, so
/// 16..=31 shift the whole word out and give zero.
#[inline]
pub fn shl16(v: u16, count: u32) -> u16 {
    ((v as u32).wrapping_shl(count)) as u16
}

/// Scale a 32-bit accumulator by a Q15 factor without a 64-bit product.
///
/// The accumulator is split into halves, as the reference does: the low half
/// contributes `(lo * c) >> 15` and the high half `hi * c * 2`. For a factor
/// that fits 16 bits this is the 64-bit product shifted down by 15, less the
/// rounding the split loses; the split is kept because that loss is part of the
/// codec's arithmetic.
#[inline]
pub fn mul_q15(v: i32, c: i32) -> i32 {
    let low = (v as u16 as i32).wrapping_mul(c) >> 15;
    let high = (high16(v) as i32).wrapping_mul(c).wrapping_mul(2);
    low.wrapping_add(high)
}

// ---------------------------------------------------------------------------
// Normalisation shifts
// ---------------------------------------------------------------------------
//
// "How far left must this accumulator move to put its top significant bit at
// bit 30?" — the count of redundant sign bits. Every non-degenerate input has
// one answer. The two inputs with no significant bit at all, 0 and −1, do not,
// and the reference answers them differently depending on which instruction
// sequence its compiler happened to emit at that site: a `bsr` whose
// destination was preloaded with zero, or a guarded scan loop that never runs.
// Some sites also test for zero first. All four combinations occur and callers
// depend on which one they got, so each has its own function.

/// The magnitude a normalisation scans: `x` itself, or its one's complement
/// when negative, so that the top set bit is the top significant bit.
#[inline]
fn significant_bits(x: i32) -> u32 {
    (if x < 0 { !x } else { x }) as u32
}

/// Normalisation shift, `bsr` form: 0 and −1 both give **30**.
#[inline]
pub fn norm_bsr(x: i32) -> i32 {
    match significant_bits(x) {
        0 => 30,
        m => m.leading_zeros() as i32 - 1,
    }
}

/// Normalisation shift, scan-loop form: 0 and −1 both give **−1**.
#[inline]
pub fn norm_scan(x: i32) -> i32 {
    match significant_bits(x) {
        0 => -1,
        m => m.leading_zeros() as i32 - 1,
    }
}

/// [`norm_bsr`] behind a zero test: 0 gives 0, −1 gives 30.
#[inline]
pub fn norm_bsr_or_zero(x: i32) -> i32 {
    if x == 0 {
        0
    } else {
        norm_bsr(x)
    }
}

/// [`norm_scan`] behind a zero test: 0 gives 0, −1 gives −1.
#[inline]
pub fn norm_scan_or_zero(x: i32) -> i32 {
    if x == 0 {
        0
    } else {
        norm_scan(x)
    }
}

/// Zero-tested normalisation by plain leading-zero count: 0 gives 0, and −1 —
/// whose magnitude has no set bit at all — gives **31**.
#[inline]
pub fn norm_clz_or_zero(x: i32) -> i32 {
    if x == 0 {
        0
    } else {
        significant_bits(x).leading_zeros() as i32 - 1
    }
}
