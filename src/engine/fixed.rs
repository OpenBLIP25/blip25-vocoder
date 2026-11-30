//! Fixed-point primitives shared by the whole codec core.
//!
//! The reference vocoder is x86 code, and these are the handful of arithmetic
//! idioms its compiler emitted everywhere: shifts whose count is a signed
//! exponent, 16-bit halves of a 32-bit accumulator, and the 64-bit shift
//! helpers of its runtime library. Each is written once here, with the edge
//! behaviour the reference has, because the codec's bit-exactness depends on
//! those edges.

/// Shift a 32-bit accumulator by a signed exponent.
///
/// A non-negative count shifts left, wrapping, with the count taken modulo 32
/// as x86 does. A negative count shifts right arithmetically, and anything
/// below −30 is a full sign fill. Callers pass unclamped exponent differences,
/// so none of those cases can be assumed away.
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
/// The accumulator is split into halves, as the reference does: the unsigned
/// low half contributes `(lo * c) >> 15` and the signed high half
/// `hi * c * 2`. For a factor in the `i16` range the split loses nothing: the
/// result is exactly `(v * c) >> 15` taken in 64 bits and truncated to 32. A
/// wider factor overflows the low-half product, which wraps.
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
// Some sites also test for zero first, and one zero-tested site counts leading
// zeros outright. Callers depend on which one they got, so each has its own
// function:
//
//                         0      -1
//   norm_bsr             30      30
//   norm_scan            -1      -1
//   norm_bsr_or_zero      0      30
//   norm_scan_or_zero     0      -1
//   norm_clz_or_zero      0      31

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

/// Shift a 32-bit accumulator by a signed exponent, saturating on the left.
///
/// A negative count shifts right exactly as [`shift32`] does. A left shift
/// first tests whether any significant bit would be lost — the bits under the
/// mask `-1 << (31 - s)` must all equal the sign — and if so returns
/// `i32::MAX` for a positive input or `i32::MIN` for a negative one instead of
/// wrapping. Only the low five bits of a left count are used, so a count of
/// 32 or more behaves as that count modulo 32.
///
/// Reference routine: `0x103101b0`.
pub(crate) fn shl_sat(x: i32, s: i16) -> i32 {
    if s < 0 {
        return if s < -0x1e {
            x >> 31
        } else {
            x >> ((-s) as u8 as u32 & 0x1f)
        };
    }
    let b = s as u8;
    let mask = (0xffff_ffffu32 << ((0x1fu32.wrapping_sub(b as u32)) & 0x1f)) as i32;
    let mut kept = mask & x;
    if x < 0 {
        kept = kept.wrapping_sub(mask);
    }
    if kept != 0 {
        return (0x7fffffffu32).wrapping_add((x < 0) as u32) as i32;
    }
    ((x as u32) << (b as u32 & 0x1f)) as i32
}

/// The right-shift half of [`shift32`]: arithmetic shift right by `-n` for a
/// *negative* count `n`, with anything below −30 a full sign fill. The count
/// `-n` is masked to five bits as x86 does, so `n >= 0` is not a left shift
/// here; the three call sites, all in `bfp`, test the sign first and pass only
/// negative `n`.
#[inline(never)]
pub(crate) fn shr_neg(x: i32, n: i16) -> i32 {
    if n < -0x1e {
        x >> 31
    } else {
        x >> (n.wrapping_neg() as u32 & 0x1f)
    }
}

/// [`shift32`] with a 32-bit count.
///
/// The arithmetic is identical — left shifts wrap with the count modulo 32,
/// right shifts below −30 are a sign fill — but the count is compared at its
/// full width instead of being truncated to `i16` first. The voicing-bit
/// extraction in `detect_tone_frame` forms its count as `-4 * t` in 32 bits,
/// and a count outside the `i16` range must still reach the sign-fill branch.
#[inline]
pub(crate) fn shift32_wide(v: i32, s: i32) -> i32 {
    if s < 0 {
        if s < -0x1e {
            v >> 31
        } else {
            v >> ((-s) as u32 & 0x1f)
        }
    } else {
        ((v as u32) << (s as u32 & 0x1f)) as i32
    }
}

/// Shift a 64-bit value by a signed count whose magnitude is taken modulo 64.
///
/// A non-negative count shifts left, a negative one shifts right
/// arithmetically, and in both directions the count is `|s| & 63`. That is the
/// difference from [`shift64_signed`], where a count of 64..=255 clears the
/// value or leaves only its sign: here such a count wraps round, and the
/// `>= 64` arms can never be taken. The one caller passes a [`norm64`] count
/// and keeps only the low 32 bits of the result.
pub(crate) fn shift64_masked(v: i64, s: i16) -> i64 {
    let c = (s as i32).unsigned_abs() & 0x3f;
    if s < 0 {
        if c >= 64 {
            v >> 63
        } else {
            v >> c
        }
    } else if c >= 64 {
        0
    } else {
        ((v as u64) << c) as i64
    }
}

/// Shift a 64-bit value by a signed count with the runtime helpers' range
/// behaviour.
///
/// A non-negative count goes to [`shl64`]; a negative one is negated and goes
/// to [`sar64`]. Only the low byte of the (negated) count is significant, and
/// within that byte a count of 64 or more clears the value on the left and
/// leaves only the sign on the right — unlike [`shift64_masked`], which wraps
/// the count modulo 64.
#[inline]
pub(crate) fn shift64_signed(v: i64, c: i16) -> i64 {
    if c < 0 {
        sar64(v, c.wrapping_neg() as u8)
    } else {
        shl64(v, c as u8)
    }
}

/// Add a 32-bit term, sign-extended, to a 64-bit accumulator held as separate
/// `lo` and `hi` halves. `x` is the term's bit pattern; the carry out of the
/// low half propagates into the high half, which wraps.
pub(crate) fn acc64(lo: &mut u32, hi: &mut i32, x: u32) {
    let carry = ((*lo as u64) + (x as u64)) >> 32;
    *lo = lo.wrapping_add(x);
    *hi = hi.wrapping_add((x as i32) >> 31).wrapping_add(carry as i32);
}

/// Clamp a 64-bit accumulator to the `i32` range.
pub(crate) fn sat64(v: i64) -> i32 {
    if v > i32::MAX as i64 {
        i32::MAX
    } else if v < i32::MIN as i64 {
        i32::MIN
    } else {
        v as i32
    }
}

/// Symmetric Q15 clamp to `[-0x7fff, 0x7fff]` — `-0x8000` is not representable
/// here.
#[inline]
pub(crate) fn sat15(v: i32) -> i16 {
    v.clamp(-0x7fff, 0x7fff) as i16
}

/// Q15 × Q15 fractional multiply rounded to nearest: `(2ab + 0x8000) >> 16`.
/// Nothing saturates, so `-0x8000 * -0x8000` wraps and gives `-0x8000`.
#[inline]
pub(crate) fn mul_round(a: i16, b: i16) -> i16 {
    (((a as i32).wrapping_mul(b as i32).wrapping_mul(2)).wrapping_add(0x8000) >> 16) as i16
}

/// Shift `x` by `sh - 15` and truncate it towards zero to 16-bit precision.
///
/// The shift is [`shift32`]. The low 16 bits of the result's *magnitude* are
/// then cleared and the sign put back, so a negative value rounds towards
/// zero rather than down. A shifted value of `0x80000000` takes `0x7fffffff`
/// as its magnitude and so returns `-0x7fff0000`. The return is the signed
/// result as a bit pattern, with the 16-bit value in its high word. (The
/// `0x7fffffff` return inside the negative arm cannot be reached: the
/// magnitude there never has bit 31 set. It is the reference's.)
///
/// Reference routine: `0x1030b3d0`.
pub(crate) fn shift_trunc_mag16(x: i32, sh: i16) -> u32 {
    let s = sh - 0xf;
    let mut u = shift32(x, s) as u32;
    if (u as i32) < 0 {
        if u == 0x8000_0000 {
            u = 0x7fff_ffff;
        } else {
            u = u.wrapping_neg();
        }
        if (u & 0xffff_0000) == 0x8000_0000 {
            return 0x7fff_ffff;
        }
        return (u & 0xffff_0000).wrapping_neg();
    }
    u & 0xffff_0000
}

/// [`shift32`] followed by round-to-nearest into the high word: `+ 0x8000`
/// (wrapping), then `>> 16`. The sign-extended 32-bit value is returned;
/// callers generally keep only its low word.
#[inline(never)]
pub(crate) fn shift_round16(v: i32, sh: i16) -> i32 {
    shift32(v, sh).wrapping_add(0x8000) >> 16
}

/// One conditional-subtract step of a restoring division.
///
/// Computes `acc - (divisor << 15)`; on a non-negative result the accumulator
/// takes that difference shifted left with a 1 shifted in, otherwise it keeps
/// its old value shifted left with a 0. Sixteen steps leave a 16-bit quotient
/// in the low half.
///
/// Reference routine: `0x10310220`.
pub(crate) fn subc(divisor: i16, acc: &mut i32) {
    let diff = acc.wrapping_sub((divisor as i32) << 15);
    *acc = if diff < 0 {
        acc.wrapping_mul(2)
    } else {
        diff.wrapping_mul(2).wrapping_add(1)
    };
}

/// Normalisation shift count of a 64-bit value `{hi:lo}`.
///
/// Returns the left shift that puts the top significant bit at bit 30 of the
/// low word: 0 when it is already there, negative (down to −9, a right shift)
/// when it is higher. The magnitude scanned is the value itself, or its one's
/// complement when negative. Only the low 40 bits are examined — the reference
/// scans a mask down from bit 39 — so anything above bit 39 is ignored, and a
/// magnitude with none of the low 40 set returns 31. `{0:0}` returns 0.
///
/// Reference routine: `0x10310150`.
pub(crate) fn norm64(lo: u32, hi: u32) -> i32 {
    let value = (((hi as u64) << 32) | lo as u64) as i64;
    if value == 0 {
        return 0;
    }
    let magnitude = if value < 0 { !value } else { value };
    let low40 = magnitude as u64 & 0xff_ffff_ffff;
    if low40 == 0 {
        31
    } else {
        low40.leading_zeros() as i32 - 33
    }
}

/// Normalise a 64-bit accumulator `{hi:lo}` into its low word.
///
/// [`norm64`] gives the shift and the value is moved by it, left when positive
/// and right when negative, which puts the top significant bit at bit 30 of
/// the **low** word. Returns `(shift, low_word)`; [`norm_shift_mant`] is the
/// same step returning `(high half of that word, shift)`.
pub(crate) fn norm64_align(lo: u32, hi: u32) -> (i16, i32) {
    let s = norm64(lo, hi) as i16;
    let v = ((hi as u64) << 32 | lo as u64) as i64;
    let r = if s < 0 {
        sar64(v, s.wrapping_neg() as u8)
    } else {
        shl64(v, s as u8)
    };
    (s, r as i32)
}

/// Normalise a 64-bit accumulator to a Q15 mantissa.
///
/// The accumulator is shifted by its [`norm64`] count, keeping only the low
/// 32 bits. Returns `(mantissa, shift)`, the mantissa being the high word of
/// that low half — note the order, the reverse of [`norm64_align`].
#[inline]
pub(crate) fn norm_shift_mant(acc: i64) -> (i16, i16) {
    let s = norm64(acc as u32, (acc >> 32) as u32) as i16;
    let r = if s < 0 {
        sar64(acc, ((s as i32).wrapping_neg() as u32 & 0xff) as u8)
    } else {
        shl64(acc, (s as u32 & 0xff) as u8)
    };
    (high16(r as i32), s)
}

/// Normalise a 32-bit accumulator to a Q15 mantissa and its exponent.
///
/// Returns `(mantissa, exponent)`, where the exponent is the *negated*
/// normalisation shift, so callers add it. Zero gives `(0, 0)` without being
/// scanned; the shift otherwise comes from [`norm_bsr`], so −1 is shifted by
/// 30 and gives `(-0x4000, -30)`.
#[inline]
pub(crate) fn norm_pair(x: i32) -> (i16, i16) {
    let n = if x == 0 { 0 } else { norm_bsr(x) as u16 };
    let m = (((x as u32) << (n as u32 & 0x1f)) as i32 >> 16) as i16;
    (m, (n as i16).wrapping_neg())
}

/// Normalisation shift of a non-zero magnitude: 30 minus the index of its top
/// set bit, i.e. the left shift that brings that bit to bit 30 (`0xffff`, −1,
/// when bit 31 is set).
///
/// The callers test for zero themselves and pass values that are already
/// absolute, so neither degenerate input of the signed normalisations (0 or
/// −1) can arise here.
#[inline]
pub(crate) fn norm_shift_abs(x: u32) -> u16 {
    debug_assert!(x != 0);
    let bsr = 31 - x.leading_zeros();
    (0x1eu32.wrapping_sub(bsr)) as u16
}

/// Population count of the low `n` bits of a 32-bit word.
///
/// The word is shifted arithmetically at its full 32-bit width, so bits
/// 0..=31 are all counted and, for `n` above 32, bit 31 keeps contributing
/// once per extra step. `n` is read as signed: a non-positive count returns
/// 0. Contrast [`popcount_bits`], which looks only at the low 16-bit word.
///
/// Reference routine: `0x1031ecc0`.
pub(crate) fn popcount_low(x: u32, n: u16) -> i32 {
    let mut acc = 0i32;
    if (n as i16) > 0 {
        let mut x = x as i32;
        for _ in 0..n {
            acc += x & 1;
            x >>= 1;
        }
    }
    acc
}

/// Population count of the low `n` bits of a 16-bit word.
///
/// Only the low word of `x` takes part: it is shifted arithmetically as a
/// signed 16-bit value, so bits 16..=31 of `x` are never counted and, for `n`
/// above 16, bit 15 keeps contributing once per extra step. `n` is read as
/// signed: a non-positive count returns 0. Contrast [`popcount_low`], which
/// shifts the whole 32-bit word.
///
/// Reference routine: `0x1031d640`.
pub(crate) fn popcount_bits(mut x: u32, n: u16) -> i32 {
    let mut count: i32 = 0;
    if (n as i16) > 0 {
        let mut u = x as u16;
        for _ in 0..n {
            u = ((u as i16) >> 1) as u16;
            count += (x & 1) as i32;
            x = u as u32;
        }
    }
    count
}

/// Advance a 16-bit LCG in place.
///
/// Multiplier 0xAD, increment 0x3619, wrapping at 16 bits. The decoder steps
/// it to fill its noise buffer, at reset and during noise synthesis, so decoded
/// noise is a fixed sequence rather than random.
///
/// Reference routine: `0x1030b2b0`.
#[inline(never)]
pub(crate) fn rand_step(seed: &mut i16) {
    *seed = seed.wrapping_mul(0xADu16 as i16).wrapping_add(0x3619);
}

#[cfg(test)]
mod norm64_tests {
    use super::norm64;

    /// The reference's bit-serial scan, transcribed literally.
    fn norm64_bitserial(lo: u32, hi: u32) -> i32 {
        if lo == 0 && hi == 0 {
            return 0;
        }
        let mut lo_m = lo;
        let mut hi_m = hi;
        if (hi_m as i32) < 0 {
            lo_m = !lo_m;
            hi_m = !hi_m;
        }
        let mut u2: u32 = 0;
        let mut u1: u32 = 0x80;
        let mut i: i32 = 0;
        loop {
            if (u2 & lo_m) != 0 || (u1 & hi_m) != 0 {
                break;
            }
            u2 = (u2 >> 1) | (u1 << 0x1f);
            i += 1;
            u1 = ((u1 as i32) >> 1) as u32;
            if (i as i16) >= 0x28 {
                break;
            }
        }
        i - 9
    }

    #[test]
    fn closed_form_matches_the_original_scan() {
        let check = |v: u64| {
            let (lo, hi) = (v as u32, (v >> 32) as u32);
            assert_eq!(norm64(lo, hi), norm64_bitserial(lo, hi), "{v:#x}");
        };
        // Every power of two and its neighbours, plain, complemented and negated.
        for bit in 0..64 {
            for delta in 0..4u64 {
                let v = (1u64 << bit).wrapping_add(delta);
                check(v);
                check(!v);
                check(v.wrapping_sub(1));
                check(v.wrapping_neg());
            }
        }
        // Then a xorshift sweep at every magnitude and both signs.
        let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
        for _ in 0..4_000_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            check(x);
            check(x >> (x & 63));
            check(((x as i64) >> (x & 63)) as u64);
        }
    }
}
