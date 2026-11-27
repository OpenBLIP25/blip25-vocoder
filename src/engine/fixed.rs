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

/// Saturating variable shift.
///
/// Right shifts (negative count) behave like [`shift32`]. Left shifts first
/// test whether any significant bit would be shifted out — the mask
/// `-1 << (31 - s)` must be all-zero for a positive input, or all-ones for a
/// negative one — and return ±INT_MAX/MIN instead of wrapping. This is the
/// C5x `SFTS`-with-saturation.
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

/// Variable arithmetic right shift with the x86 5-bit count mask, given a
/// *negative* nominal shift `n`; counts past -30 collapse to a sign fill.
#[inline(never)]
pub(crate) fn shr_neg(x: i32, n: i16) -> i32 {
    if n < -0x1e {
        x >> 31
    } else {
        x >> (n.wrapping_neg() as u32 & 0x1f)
    }
}

/// As [`shift32`] but the count is compared as a full 32-bit quantity. The
/// voicing-bit extraction in [`detect_tone_frame`] forms its count as
/// `-4 * t` in a 32-bit register and tests `cmp ecx, -31`, so a count outside
/// `i16` range must still reach the sign-fill branch.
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

/// MSVC's `__allshl` / `__allshr` pair (`0x10305930` / `0x10320530`) as the
/// callers here use them: a 64-bit value shifted by a small signed count, of
/// which only the low 32 bits are ever consumed.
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

/// 64-bit variable shift as the reference spells it: a non-negative count goes
/// to `__allshl`, a negative one is negated and goes to `__allshr`. Both take
/// the count in `cl`, so only its low byte is significant.
#[inline]
pub(crate) fn shift64_signed(v: i64, c: i16) -> i64 {
    if c < 0 {
        sar64(v, c.wrapping_neg() as u8)
    } else {
        shl64(v, c as u8)
    }
}

/// 64-bit accumulate of a signed 32-bit term, in the `add`/`adc` form the
/// decompiler renders as an explicit carry.
pub(crate) fn acc64(lo: &mut u32, hi: &mut i32, x: u32) {
    let carry = ((*lo as u64) + (x as u64)) >> 32;
    *lo = lo.wrapping_add(x);
    *hi = hi.wrapping_add((x as i32) >> 31).wrapping_add(carry as i32);
}

/// Clamp a 64-bit accumulator into `i32`, the operation the decompiler renders
/// as a thicket of `SCARRY4`/`SBORROW4` tests. See SPEC §4.2.
pub(crate) fn sat64(v: i64) -> i32 {
    if v > i32::MAX as i64 {
        i32::MAX
    } else if v < i32::MIN as i64 {
        i32::MIN
    } else {
        v as i32
    }
}

/// Symmetric Q15 clamp — `-0x8000` is not representable here.
#[inline]
pub(crate) fn sat15(v: i32) -> i16 {
    v.clamp(-0x7fff, 0x7fff) as i16
}

#[inline]
pub(crate) fn mul_round(a: i16, b: i16) -> i16 {
    (((a as i32).wrapping_mul(b as i32).wrapping_mul(2)).wrapping_add(0x8000) >> 16) as i16
}

/// Shift `x` to a Q15-ish scale (by `sh - 15`) and round to a
/// 16-bit magnitude, preserving sign and saturating.
///
/// Positive net shift is a left shift; negative is arithmetic-right (full sign
/// fill below -30). The result keeps only the top 16 bits (`& 0xffff0000`),
/// with `0x80000000` saturating to `0x7fffffff`.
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

/// `shift32` followed by the library's round-to-`i16` tail
/// (`+ 0x8000`, then `>> 16`). The reference leaves the result in `eax`, so the
/// full 32-bit value is returned; callers generally keep only `ax`.
#[inline(never)]
pub(crate) fn shift_round16(v: i32, sh: i16) -> i32 {
    shift32(v, sh).wrapping_add(0x8000) >> 16
}

/// One conditional-subtract division step (`SUBC`).
///
/// Computes `acc - (divisor << 15)`; on a non-negative result the accumulator
/// takes that difference shifted left with a 1 shifted in, otherwise it is
/// restored and shifted left with a 0. Sixteen iterations produce a 16-bit
/// quotient in the low half.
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
/// Returns how far the 64-bit number must be shifted to normalise it: the
/// leading-zero count of its magnitude (one's complement for a negative
/// value), biased so that a value with bit 30 on top returns 0. Only the low
/// 40 bits are examined — the reference scans a mask down from bit 39 — so
/// anything larger reports as if those bits were clear, and a value with none
/// of the low 40 set returns 31. `{0:0}` returns 0.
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

/// The library's standard "normalise a 64-bit accumulator" sequence:
/// [`norm64`] gives a shift, the pair is shifted by it (left or right), and the
/// caller reads the mantissa out of the **low** word — `norm64`'s −9 bias is
/// chosen so the msb lands at bit 30 of the low word.
///
/// Returns `(shift, low_word)`.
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

/// The SPEC §4.4 normalise-and-shift idiom: normalise a 64-bit accumulator,
/// shift it there keeping only the low 32 bits, and report both the mantissa
/// (`high16` of that word) and the shift.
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

/// Normalise a 32-bit accumulator to a Q15 mantissa and the exponent the
/// original stores alongside it — the *negated* shift, so callers add it.
/// A zero accumulator normalises to `(0, 0)` rather than being scanned.
#[inline]
pub(crate) fn norm_pair(x: i32) -> (i16, i16) {
    let n = if x == 0 { 0 } else { norm_bsr(x) as u16 };
    let m = (((x as u32) << (n as u32 & 0x1f)) as i32 >> 16) as i16;
    (m, (n as i16).wrapping_neg())
}

/// Block exponent of a non-zero magnitude: `0x1e - bsr(x)`, i.e. the left shift
/// that normalises `x` to Q30. Zero is handled by the callers, which
/// short-circuit the `bsr` — see the note on the `-1` trap in SPEC §4.1: every
/// use here is on an already-absolute value, so the trap is not reachable.
#[inline]
pub(crate) fn norm_shift_abs(x: u32) -> u16 {
    debug_assert!(x != 0);
    let bsr = 31 - x.leading_zeros();
    (0x1eu32.wrapping_sub(bsr)) as u16
}

/// Population count over the low `n` bits of a word.
///
/// The word is shifted arithmetically, so for a negative `x` and an `n` past
/// bit 31 the sign bit keeps contributing. A non-positive `n` counts nothing.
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

/// Population count of the low `n` bits of a 16-bit value.
///
/// Counts set bits while repeatedly arithmetic-shifting the value as a signed
/// 16-bit word (the sign bit is replicated, but only `n` low bits are ever
/// examined). `n <= 0` returns 0.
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
/// Multiplier 0xAD, increment 0x3619, wrapping at 16 bits. Used to drive the
/// unvoiced (noise) branch of synthesis, which is why decoded noise is
/// reproducible frame-to-frame rather than truly random.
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
