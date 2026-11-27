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
