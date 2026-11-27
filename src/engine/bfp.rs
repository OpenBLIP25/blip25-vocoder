//! Block-floating-point arithmetic.
//!
//! A block-floating-point number is a 16-bit (sometimes 32-bit) mantissa with
//! a separate exponent word. The routines here add, subtract, divide, compare
//! and take square roots of such numbers, renormalising as they go, and form
//! the normalised sums and ratios the rest of the codec is built from.

use crate::engine::fixed::{
    high16, norm64, norm_bsr_or_zero, norm_scan, sar64, shift32, shift_round16, shl64, shr_neg,
    up16,
};
use crate::engine::vector::sum_i16;

/// Add two block-floating-point values, returning the mantissa
/// and writing the exponent.
///
/// If either operand is zero, or the exponents differ by 32 or more (one term
/// is entirely below the other's LSB), the dominant operand is passed through
/// untouched. Otherwise both are aligned to `max(exp) + 1` — the extra bit is
/// the guard against the sum overflowing — added, and renormalised. A sum whose
/// mantissa rounds to zero returns exponent 0.
///
/// Reference routine: `0x1030a310`.
pub(crate) fn add_norm(a: i16, a_exp: i16, b: i16, b_exp: i16, out_exp: &mut i16) -> i16 {
    addsub_norm(a, a_exp, b, b_exp, out_exp, false)
}

/// Subtract two mantissa/exponent numbers and renormalise:
/// `(m2@e2) - (m1@e1)`.
///
/// Both operands are shifted into a common exponent one above the larger of the
/// two (the guard bit that makes the subtraction overflow-free), the difference
/// is renormalised, and the resulting exponent is written to `exp`. Shortcuts:
/// if `m1` is zero or is more than 31 binary points below `m2`, the answer is
/// `m2` unchanged; if `m2` is negligible instead, the answer is `-m1`
/// (saturated at `0x7fff`); an exactly cancelling difference returns mantissa
/// and exponent both zero.
///
/// Reference routine: `0x1030b490`.
pub(crate) fn sub_norm(m1: i16, e1: i16, m2: i16, e2: i16, exp: &mut i16) -> i16 {
    addsub_norm(m1, e1, m2, e2, exp, true)
}

/// The body shared by [`add_norm`] and [`sub_norm`].
///
/// The two differ only in the sign with which the aligned first operand enters
/// the sum, and in the pass-through case, where the subtract negates (with the
/// `i16::MIN` saturation the reference has). Everything else — the two guards,
/// the alignment to `max(exp) + 1`, the renormalise and the zero-mantissa
/// tail — is common. The alignment shift is spelled `shift32` here;
/// `sub_norm` used `shift32`, which is the same function.
fn addsub_norm(a: i16, a_exp: i16, b: i16, b_exp: i16, out_exp: &mut i16, sub: bool) -> i16 {
    if a != 0 && (b_exp as i32) - (a_exp as i32) < 0x20 {
        if b == 0 || (a_exp as i32) - (b_exp as i32) > 0x1f {
            *out_exp = a_exp;
            return if !sub {
                a
            } else if a == i16::MIN {
                0x7fff
            } else {
                -a
            };
        }
        let m = (if a_exp <= b_exp { b_exp } else { a_exp }).wrapping_add(1);
        let va = shift32((a as i32).wrapping_mul(0x10000), a_exp.wrapping_sub(m)) as u32;
        let vb = shift32((b as i32).wrapping_mul(0x10000), b_exp.wrapping_sub(m)) as u32;
        let sum = if sub {
            vb.wrapping_sub(va)
        } else {
            vb.wrapping_add(va)
        };
        let nrm = if sum == 0 {
            0i16
        } else {
            norm_scan(sum as i32) as i16
        };
        let r = ((sum << (nrm as u32 & 0x1f)) >> 16) as i16;
        if r == 0 {
            *out_exp = 0;
            return 0;
        }
        *out_exp = m.wrapping_sub(nrm);
        return r;
    }
    if b == 0 {
        *out_exp = 0;
        return 0;
    }
    *out_exp = b_exp;
    b
}

/// Divide and renormalise: returns the Q15 mantissa of
/// `num / den` and writes its exponent to `out_exp`.
///
/// The numerator's exponent `num_exp` is carried in; if the quotient would
/// overflow 16 bits (`|den| << 16 <= |num|`) the numerator is pre-shifted right
/// and the exponent bumped. `exp_bias` is subtracted from the result exponent,
/// letting the caller fold in a fixed Q-point change. A zero mantissa forces
/// the exponent to 0. **A zero divisor faults.**
///
/// Reference routine: `0x1030a660`.
pub(crate) fn div_norm(num: i32, num_exp: i16, den: i16, exp_bias: i16, out_exp: &mut i16) -> i16 {
    let sign = (den as i32) ^ num;
    let mut n = if num < 0 {
        if num == i32::MIN {
            i32::MAX
        } else {
            -num
        }
    } else {
        num
    };
    let d = if den < 0 {
        if den == i16::MIN {
            i16::MAX
        } else {
            -den
        }
    } else {
        den
    } as i32;

    let mut e = num_exp;
    if d.wrapping_mul(0x10000) <= n {
        n >>= 1;
        e = e.wrapping_add(1);
    }
    let mut q = ((n / d) >> 1) as i16;
    if sign < 0 {
        q = q.wrapping_neg();
    }

    let v = (q as i32).wrapping_mul(0x10000);
    let nrm = if v == 0 { 0i16 } else { norm_scan(v) as i16 };
    let m = high16(((v as u32) << (nrm as u32 & 0x1f)) as i32);
    if m == 0 {
        *out_exp = 0;
        return 0;
    }
    *out_exp = e.wrapping_sub(nrm).wrapping_sub(exp_bias);
    m
}

/// Signed 32/16 division, magnitude-first.
///
/// Both operands are made positive (with −2^31 / −2^15 clamped to the positive
/// maximum rather than overflowing), divided as C truncating division, then the
/// sign is reapplied from the XOR of the originals. `|num| < |den|` short-cuts
/// to 0 rather than trusting the divide. **A zero divisor faults**; the caller
/// is responsible.
///
/// Reference routine: `0x1030b430`.
pub(crate) fn div32(num: i32, den: i16) -> i32 {
    div32_common(num, den, 0)
}

/// As [`div32`] but the quotient is halved (arithmetic shift
/// right by one) before the sign is applied, giving a Q14-ish result one bit
/// below the plain quotient.
///
/// Reference routine: `0x1030a600`.
pub(crate) fn div32_half(num: i32, den: i16) -> i32 {
    div32_common(num, den, 1)
}

/// The body shared by [`div32`] and [`div32_half`]: `q_shift` is the extra
/// right shift applied to the magnitude quotient before the sign goes back on.
fn div32_common(num: i32, den: i16, q_shift: u32) -> i32 {
    let sign = (den as i32) ^ num;
    let n = if num < 0 {
        if num == i32::MIN {
            i32::MAX
        } else {
            -num
        }
    } else {
        num
    };
    let d = if den < 0 {
        if den == i16::MIN {
            i16::MAX
        } else {
            -den
        }
    } else {
        den
    } as i32;
    let q = if n < d { 0 } else { (n / d) >> q_shift };
    if sign < 0 {
        -q
    } else {
        q
    }
}

/// As [`div32_half`] but clamped to ±0x7fff.
///
/// The clamp is expressed as a range test on the operands: if `|num| >> 16` is
/// already at or above `|den|` the quotient cannot fit in 15 bits, so 0x7fff is
/// returned without dividing. This is the routine used where the result feeds a
/// 16-bit word directly.
///
/// Reference routine: `0x1030a730`.
pub(crate) fn div32_sat15(num: i32, den: i16) -> i32 {
    let sign = (den as i32) ^ num;
    let n = if num < 0 {
        if num == i32::MIN {
            i32::MAX
        } else {
            -num
        }
    } else {
        num
    };
    let d = if den < 0 {
        if den == i16::MIN {
            i16::MAX
        } else {
            -den
        }
    } else {
        den
    } as i32;
    let q = if n < d {
        0
    } else if (n >> 16) < d {
        (n / d) >> 1
    } else {
        0x7fff
    };
    if sign < 0 {
        -q
    } else {
        q
    }
}

/// Square root of a block-floating-point value, in place on the
/// exponent.
///
/// The mantissa is normalised so bit 30 is set, giving `m` in [0.5, 1) as Q15,
/// then a two-term polynomial `((c1*m + c0)*m + k)` approximates `sqrt(m)`. An
/// odd exponent is absorbed by an extra multiply by 0xb504 (= 46340/65536 =
/// 1/sqrt(2)) and the exponent becomes `(e + 1) >> 1`. Result is returned in
/// the high half with the low 16 bits cleared; `x == 0` returns 0 and leaves
/// the exponent alone.
///
/// Reference routine: `0x1030b2d0`.
pub(crate) fn sqrt_norm(x: i32, exp: &mut i16) -> i32 {
    if x == 0 {
        return 0;
    }
    let n = norm_scan(x);
    let e = (*exp).wrapping_sub(n as i16) as u16;
    let m = high16(((x as u32) << (n as u32 & 0x1f)) as i32) as i32;

    let t = high16(
        m.wrapping_mul(-0x198a)
            .wrapping_add(0x38a5_8000u32 as i32)
            .wrapping_mul(2)
            .wrapping_add(0x8000),
    ) as i32;
    let mut acc = (t
        .wrapping_mul(m)
        .wrapping_add(0x141f_8000)
        .wrapping_mul(2)
        .wrapping_add(0x8000) as u32
        & 0xffff_0000) as i32;
    if e & 1 != 0 {
        acc = (high16(acc) as i32).wrapping_mul(0xb504);
    }
    acc = (acc.wrapping_add(0x8000) as u32 & 0xffff_0000) as i32;
    *exp = ((((e as i16) as i32) + 1) >> 1) as i16;
    acc
}

/// Square root of a block-floating-point value, rescaled to a
/// caller-chosen exponent and rounded to 16 bits.
///
/// Wraps the layer-0 [`sqrt_norm`]: takes its mantissa/exponent result, shifts
/// it by `exp_out - target` and rounds with `+0x8000 >> 16`. The exponent is
/// passed to `sqrt_norm` through a stack slot that the callee only writes 16
/// bits of, so only the low half of `exp` is ever significant.
///
/// Reference routine: `0x1030b380`.
pub(crate) fn sqrt_to_exp(x: i32, exp: i16, target: i16) -> i32 {
    let mut e = exp;
    let m = sqrt_norm(x, &mut e);
    let s = e.wrapping_sub(target);
    shift32(m, s).wrapping_add(0x8000) >> 16
}

/// Compare two mantissa/exponent numbers: is `m1@e1 > m2@e2`?
///
/// A zero mantissa borrows the other operand's exponent so that
/// `0@anything == 0@anything`, then the smaller-exponent operand is shifted
/// down to meet the larger. Past a 30-bit difference the shifted operand
/// collapses to its sign (the reference spells this as `m / 0x8001 + (m >> 31)`,
/// which is 0 for a positive mantissa and -1 for a negative one).
///
/// The `d > -1` test inside the first arm is dead in the reference too: `d` has
/// just been negated from a strictly positive value. It is kept so the two arms
/// stay visibly symmetric.
///
/// Reference routine: `0x1030a440`.
pub(crate) fn mant_exp_gt(m1: i16, e1: i16, m2: i16, e2: i16) -> bool {
    let a = (m1 as i32) << 16;
    let b = (m2 as i32) << 16;
    let ea = if a != 0 { e1 } else { e2 };
    let eb = if b != 0 { e2 } else { ea };
    let mut d = eb.wrapping_sub(ea);
    if d > 0 {
        d = -d;
        if d > -0x21 {
            if d > -1 {
                return b < a.wrapping_shl(d as u32 & 0x1f);
            }
            if d > -0x1f {
                return b < a >> ((d as i32).wrapping_neg() as u32 & 0x1f);
            }
        }
        return b < (m1 as i32) / 0x8001 + ((m1 as i32) >> 31);
    }
    if d > -0x21 {
        if d > -1 {
            return b.wrapping_shl(d as u32 & 0x1f) < a;
        }
        if d > -0x1f {
            return b >> ((d as i32).wrapping_neg() as u32 & 0x1f) < a;
        }
    }
    (m2 as i32) / 0x8001 + ((m2 as i32) >> 31) < a
}

/// Compare two block-floating values `m1·2^e1` and `m2·2^e2`.
///
/// Returns whether `m1·2^e1 < m2·2^e2`, aligning the two by their exponent
/// difference (with the usual TI shift clamps and a `/0x8001` fallback for
/// large gaps). Zero mantissas fold the exponent handling accordingly.
///
/// Reference routine: `0x1030a4f0`.
pub(crate) fn compare_scaled(m1: i16, e1: i16, m2: i16, e2: i16) -> bool {
    let a = m1 as i32;
    let a_hi = a.wrapping_mul(0x10000);
    let mut exp_a = e2;
    if a_hi != 0 {
        exp_a = e1;
    }
    let b = m2 as i32;
    let b_hi = b.wrapping_mul(0x10000);
    let mut d = e2;
    if b_hi == 0 {
        d = exp_a;
    }
    d = d.wrapping_sub(exp_a);
    if d > 0 {
        d = d.wrapping_neg();
        if d > -0x21 {
            if d > -1 {
                return a_hi.wrapping_shl(d as u32 & 0x1f) < b_hi;
            }
            if d > -0x1f {
                return (a_hi >> ((-(d as i32)) as u32 & 0x1f)) < b_hi;
            }
        }
        return (a / 0x8001 + (a >> 0x1f)) < b_hi;
    }
    if d > -0x21 {
        if d > -1 {
            return a_hi < b_hi.wrapping_shl(d as u32 & 0x1f);
        }
        if d > -0x1f {
            return a_hi < (b_hi >> ((-(d as i32)) as u32 & 0x1f));
        }
    }
    a_hi < (b / 0x8001 + (b >> 0x1f))
}

/// Scale `x` by `2^(exp - 15)` and round the result *up* to a
/// whole multiple of 65536, saturating.
///
/// Returned with the low 16 bits cleared, so the caller reads the high half as
/// an integer count: this is `ceil()` in the block-floating-point domain, used
/// where a length or harmonic count must not be under-estimated. Rounding up is
/// done by adding 0xffff before truncating; only that add is saturated, the
/// shift itself is not.
///
/// Reference routine: `0x1030aec0`.
pub(crate) fn scale_ceil16(x: i32, exp: i16) -> i32 {
    let s = exp.wrapping_sub(0xf);
    let v = shift32(x, s);
    let r = v.wrapping_add(0xffff);
    let r = if ((r ^ v) & r) < 0 {
        (0x7fffffffu32).wrapping_add((v < 0) as u32) as i32
    } else {
        r
    };
    (r as u32 & 0xffff_0000) as i32
}

/// Take the 16-bit mantissa of `x` at exponent `exp`, left in
/// the high half of the return value (the low 16 bits are zeroed).
///
/// The nominal shift is `exp - 15`; a shift below -30 collapses to a sign
/// fill. Ghidra's `uint` return is really a Q31 accumulator whose low word has
/// been discarded, so this is "round `x` down to 16-bit precision at exponent
/// `exp`".
///
/// Reference routine: `0x1030af10`.
fn hi16_at_exp(x: i32, exp: i16) -> i32 {
    let s = exp.wrapping_sub(0xf);
    let v = if s < 0 {
        shr_neg(x, s)
    } else {
        x.wrapping_shl(s as u32)
    };
    (v as u32 & 0xffff_0000) as i32
}

/// The residual of `x` below the 16-bit mantissa at exponent
/// `exp`, returned scaled by `exp`.
///
/// Takes the top 16 bits of `x` at exponent `exp`, truncating *towards zero*
/// (that is what the `+ 0x10000` on a negative product does), shifts that back
/// to `x`'s scale, subtracts it, and rescales the remainder by `exp`. Used to
/// split a wide accumulator into mantissa and residual for extended-precision
/// multiplies.
///
/// Reference routine: `0x1030b230`.
pub(crate) fn frac_at_exp(x: i32, exp: i16) -> i32 {
    let s = exp.wrapping_sub(0xf);
    let hi = if s < 0 {
        if s < -0x1e {
            (x >> 31) as i16
        } else {
            ((x >> (s.wrapping_neg() as u32 & 0x1f)) >> 16) as i16
        }
    } else {
        (x.wrapping_shl(s as u32) >> 16) as i16
    };

    let mut v = (hi as i32) << 16;
    if v < 0 {
        v = v.wrapping_add(0x10000);
    }
    let back = (0xfi16).wrapping_sub(exp);
    v = if back < 0 {
        shr_neg(v, back)
    } else {
        v.wrapping_shl(back as u32)
    };

    let rem = x.wrapping_sub(v);
    if exp < 0 {
        shr_neg(rem, exp)
    } else {
        rem.wrapping_shl(exp as u32)
    }
}

/// Split a value at an exponent into an integer part rounded up
/// and the (negated) fractional remainder.
///
/// `*out_int` is [`scale_ceil16`] of `x` at `exp`, i.e. `ceil(x * 2^(exp-15))`.
/// `*out_frac` is the difference between that integer and the un-rounded value,
/// scaled by 2^15 — a Q15 measure of how much the ceiling over-shot. Used where
/// a harmonic count must be an integer but the residual phase still matters.
///
/// Reference routine: `0x10319000`.
pub(crate) fn ceil_and_residual(out_int: &mut i16, out_frac: &mut i16, x: i16, exp: i16) {
    let v = (x as i32) << 16;
    let n = (scale_ceil16(v, exp) >> 16) as i16;
    *out_int = n;
    let s = exp.wrapping_sub(0xf);
    let shifted = shift32(v, s);
    *out_frac = ((((n as i32) << 16).wrapping_sub(shifted)).wrapping_shl(15) >> 16) as i16;
}

/// `a + 1/d`, split into an integer part and a Q15 remainder.
///
/// `d` is block-normalised, `0x40000000 @ exp 1` (i.e. 1.0) is divided by it
/// with [`div_norm`], the reciprocal is added to the block-floating value
/// `(a, a_exp)`, and the sum is then split: `int_out` is its integer part
/// (via [`hi16_at_exp`], which truncates towards −∞) and `frac_out` the
/// leftover fraction scaled to Q15. This is how a pitch period is turned into
/// an integer lag plus a fractional phase.
///
/// **A zero `d` faults inside the divide.**
///
/// Reference routine: `0x10319080`.
pub(crate) fn add_recip_split(int_out: &mut i16, frac_out: &mut i16, a: i16, a_exp: i16, d: i16) {
    let v = (d as i32) << 16;
    let n = norm_bsr_or_zero(v) as u16 as u32;
    let mut e1: i16 = 0;
    let q = div_norm(
        0x4000_0000,
        1,
        high16(((v as u32) << (n & 0x1f)) as i32),
        (-4i32 - n as i32) as i16,
        &mut e1,
    );
    let mut e2: i16 = 0;
    let m = add_norm(a, a_exp, q, e1, &mut e2);
    let acc = (m as i32) << 16;
    let hi = high16(hi16_at_exp(acc, e2));
    *int_out = hi;
    let shifted = shift32(acc, e2.wrapping_sub(0xf));
    *frac_out = high16(shifted.wrapping_sub((hi as i32) << 16).wrapping_shl(0xf));
}

/// The Q15 ratio `num / den`, both given as plain `i16`.
///
/// Both operands are normalised to Q30 with a -4 exponent bias, divided by
/// `div_norm`, and the quotient is brought back to Q15 by the
/// resulting exponent less 15, with round-to-nearest. **A zero `den` faults**
/// inside `div_norm`, exactly as in the reference.
///
/// Reference routine: `0x103196a0`.
#[inline(never)]
pub(crate) fn ratio_q15(num: i16, den: i16) -> i32 {
    let dv = (den as i32) << 16;
    let nd = if dv == 0 { 0u16 } else { norm_scan(dv) as u16 };
    let dm = ((dv.wrapping_shl(nd as u32 & 0x1f)) >> 16) as i16;
    let d_bias = (0u16.wrapping_sub(4).wrapping_sub(nd)) as i16;

    let nv = (num as i32) << 16;
    let nn = if nv == 0 { 0u16 } else { norm_scan(nv) as u16 };
    let n_exp = (0u16.wrapping_sub(4).wrapping_sub(nn)) as i16;

    let mut e: i16 = 0;
    let q = div_norm(nv.wrapping_shl(nn as u32 & 0x1f), n_exp, dm, d_bias, &mut e);
    shift_round16((q as i32) << 16, e.wrapping_sub(0xf))
}

/// The Q16 ratio `num / den`.
///
/// `den` is block-normalised first, the quotient is taken with
/// [`div32_half`] after a conditional pre-halving of the numerator (so the
/// 16-bit quotient never overflows), and the result is shifted back by the
/// accumulated exponent. Equal operands short-circuit to exactly `0x10000`
/// (1.0). **A zero `den` faults inside the divide.**
///
/// Reference routine: `0x103148e0`.
pub(crate) fn ratio_q16(num: i16, den: i16) -> i32 {
    if num == den {
        return 0x10000;
    }
    let d32 = (den as i32) << 16;
    let n = norm_bsr_or_zero(d32) as u16 as u32;
    let dn = ((d32 as u32) << (n & 0x1f)) as i32;
    let mut acc = (num as i32) << 16;
    let mut e = -4i32;
    if high16(dn) <= num {
        acc >>= 1;
        e = -3;
    }
    let q = div32_half(acc, high16(dn)) as i16;
    let v = (q as i32) << 16;
    let sh = (e - ((0u32.wrapping_sub(n).wrapping_sub(4) & 0xffff) as i32) - 0xf) as i16;
    shift32(v, sh)
}

/// `1 - num/den` in Q15, floored at zero.
///
/// Divides with [`div_norm`] and, provided the quotient's exponent is
/// non-positive (i.e. the ratio is below 1), brings it to Q15 and subtracts it
/// from `0x7fff`. A non-positive denominator short-circuits to `0x7fff` (ratio
/// zero) and a ratio at or above 1 to `0`. Only the low 16 bits of the return
/// are meaningful.
///
/// Reference routine: `0x1031c390`.
pub(crate) fn one_minus_ratio(num: i16, num_exp: i16, den: i16, den_exp: i16) -> u16 {
    if den < 1 {
        return 0x7fff;
    }
    let mut e: i16 = 0;
    let q = div_norm(up16(num), num_exp, den, den_exp, &mut e);
    if e > 0 {
        return 0;
    }
    let v = shift32(up16(q), e);
    if v == i32::MIN {
        return 0xfffe;
    }
    ((0x7fff_0000u32 as i32).wrapping_sub(v) >> 16) as u16
}

/// One minus a normalised ratio, in Q15.
///
/// The tail of `tail` starting at `off = (hint · 2^(hint_exp-16)) + 1` and
/// running to index 32 is summed (`sum_i16`, [`sum_i16`]); a non-positive sum
/// short-circuits to `0x7fff`. Otherwise `num@num_exp` is divided by that sum
/// with `div_norm` and the Q15 result is subtracted from
/// `0x7fff`. A quotient whose exponent is positive — i.e. a ratio of 1 or more
/// — returns 0. Used to turn "how much of the band energy is accounted for"
/// into a voicing measure.
///
/// The offset must land inside `tail`; the reference computes it as a raw
/// pointer and would read out of bounds for a wild `hint`.
///
/// Reference routine: `0x1031b180`.
pub(crate) fn unvoiced_ratio(
    num: i16,
    num_exp: i16,
    tail: &[i16],
    hint: i16,
    hint_exp: i16,
) -> u16 {
    let v = shift32((hint as i32) << 16, hint_exp.wrapping_sub(0x10));
    let off = (v.wrapping_add(0x10000) >> 16) as i16;
    let cnt = (0x20i32 - (off as u16 as i32)) as i16;
    let sum = sum_i16(&tail[off as usize..], cnt);
    if sum <= 0 {
        return 0x7fff;
    }
    let nrm = (0x1e - (31 - sum.leading_zeros() as i32)) as u16;
    let den = ((sum.wrapping_shl(nrm as u32 & 0x1f)) >> 16) as i16;
    let mut e: i16 = 0;
    let q = div_norm(
        (num as i32) << 16,
        num_exp,
        den,
        (0u16.wrapping_sub(nrm)) as i16,
        &mut e,
    );
    if e >= 1 {
        return 0;
    }
    let val = shift32((q as i32) << 16, e);
    if val == i32::MIN {
        return 0xfffe;
    }
    ((val.wrapping_neg().wrapping_add(0x7fff_0000) >> 16) as u32 & 0xffff) as u16
}

/// `a / (b - a)` as a percentage, capped at 100.
///
/// Both operands are normalised, divided with [`div_norm`], and the quotient is
/// accepted only if its exponent is below 8 — i.e. the ratio is under 256. At
/// exponent exactly 7 the mantissa is capped at `0x6400`, which with that
/// exponent is 100.0; every rejected case returns that same cap with exponent 7.
/// A negative (normalised) numerator yields 0 rather than a negative percentage.
/// The exponent is written to `exp`.
///
/// `a` is treated as a full 32-bit value, `b - a` likewise; `b <= a` takes the
/// capped path.
///
/// Reference routine: `0x1031b5c0`.
pub(crate) fn ratio_percent(a: u32, b: i32, exp: &mut i16) -> i16 {
    let d = (b as u32).wrapping_sub(a);
    let mut shifted = a;
    if (d as i32) > 0 {
        let na = norm_bsr_or_zero(a as i32) as u16;
        // The difference is known positive here, so the reference's magnitude
        // fold is skipped and the top-bit search runs on `d` directly.
        let mut i = 31i32;
        if d != 0 {
            while d >> i == 0 {
                i -= 1;
            }
        }
        let nd = (0x1eu32.wrapping_sub(i as u32) & 0xffff) as u16;
        shifted = a.wrapping_shl(na as u32 & 0x1f);
        let mut e: i16 = 0;
        let mut q = div_norm(
            shifted as i32,
            (na as i16).wrapping_neg(),
            high16(d.wrapping_shl(nd as u32 & 0x1f) as i32),
            (nd as i16).wrapping_neg(),
            &mut e,
        );
        if e < 8 {
            if e == 7 && (q as u16) > 0x63ff {
                q = 0x6400;
            }
            if (shifted as i32) < 0 {
                q = 0;
            }
            *exp = e;
            return q;
        }
    }
    *exp = 7;
    if (shifted as i32) < 0 {
        0
    } else {
        0x6400
    }
}

/// Sum `n` words into a 32-bit accumulator, normalise it, and
/// return the sum's block exponent.
///
/// `*out` receives the top 16 bits of the left-normalised sum and the return
/// value is the incoming exponent adjusted by the normalisation, plus 16 for
/// the mantissa's new radix point. `param_3` in the decompilation is the
/// incoming exponent (an `int`, not a `short`).
///
/// A sum of exactly -1 hits [`norm_shift_batch1`]'s degenerate case: the shift becomes
/// 0xffff, the mantissa is shifted by 31 and the exponent returned is 17 below
/// the input. That is the reference's behaviour, reproduced deliberately.
///
/// Reference routine: `0x10316350`.
pub(crate) fn sum_norm(out: &mut i16, v: &[i16], exp: i32, n: u16) -> i32 {
    let mut sum: u32 = 0;
    if (n as i16) > 0 {
        for &x in &v[..n as usize] {
            sum = sum.wrapping_add(x as i32 as u32);
        }
    }
    let sh: u32 = if sum == 0 {
        0
    } else {
        norm_scan(sum as i32) as u32 & 0xffff
    };
    *out = ((sum << (sh & 0x1f)) >> 16) as i16;
    exp.wrapping_sub(sh as i32).wrapping_add(0x10)
}

/// The 64-bit accumulate-then-normalise idiom shared by [`accumulate_exp`] and
/// [`sum_mant_exp`]: sign-extend and sum `n` 32-bit words into a 64-bit
/// accumulator, ask `norm64` how far it must move to normalise,
/// shift it there with `__allshl`/`__allshr`, and *subtract* the shift from the
/// caller's running exponent. Returns the low half of the shifted accumulator,
/// which is where both callers take their result from.
fn sum_norm64(x: &[i32], n: i16, exp: &mut i16) -> u32 {
    let mut acc: i64 = 0;
    if n > 0 {
        for &v in &x[..n as u16 as usize] {
            acc = acc.wrapping_add(v as i64);
        }
    }
    let s = norm64(acc as u32, (acc >> 32) as u32) as i16;
    let r = if s < 0 {
        sar64(acc, ((s as i32).wrapping_neg() as u32 & 0xff) as u8)
    } else {
        shl64(acc, (s as u32 & 0xff) as u8)
    };
    *exp = exp.wrapping_sub(s);
    r as u32
}

/// Accumulate an energy vector and renormalise the caller's
/// block exponent.
///
/// Sums `n` 32-bit words into a 64-bit accumulator, normalises it, and folds
/// the normalisation shift into `*exp` (`*exp -= shift`). The shifted
/// accumulator itself is written to a dead stack slot and dropped — the
/// original is a `void` function whose only visible effect is the exponent
/// update. The low half is still left in `eax`, so it is returned here for the
/// test to pin down.
///
/// Reference routine: `0x10317140`.
pub(crate) fn accumulate_exp(x: &[i32], n: i16, exp: &mut i16) -> u32 {
    sum_norm64(x, n, exp)
}

/// As [`accumulate_exp`], but returning the normalised sum as a
/// Q15 mantissa.
///
/// Same 64-bit accumulate / normalise / `*exp -= shift`, then the mantissa is
/// the high word of the shifted low half. This is the block-floating-point
/// "sum a vector of energies" primitive: `(mantissa, *exp)` is the sum.
///
/// Reference routine: `0x1031c310`.
pub(crate) fn sum_mant_exp(x: &[i32], n: i16, exp: &mut i16) -> i16 {
    ((sum_norm64(x, n, exp) as i32) >> 16) as i16
}

/// Sum 128 32-bit words into 64 bits, normalise with [`norm64`], and return the
/// low 32 bits of the shifted sum together with the shift. This is the shared
/// prologue of [`ratio_of_block_sums`] and [`log_mean_energy`]; the reference inlines a call to
/// `__allshl` / `__allshr` and then reads only `eax`.
pub(crate) fn norm_sum64(sum: i64) -> (u32, i16) {
    let sh = norm64(sum as u32, (sum >> 32) as u32) as i16;
    let shifted = if sh < 0 {
        sum >> ((-sh) as u32 & 0x3f)
    } else {
        ((sum as u64) << (sh as u32 & 0x3f)) as i64
    };
    (shifted as u32, sh)
}

/// Dot product of two Q15 vectors with a 64-bit accumulator,
/// returned as a normalised 32-bit mantissa.
///
/// Products are formed as `a*b*2` (wrapping at 32 bits, as the reference does)
/// and accumulated in 64 bits, so no dynamic range is lost across a long
/// vector. [`norm64`] then gives the shift that normalises the sum; the
/// negated shift is written to `out_exp` and the shifted low 32 bits are
/// returned. `n` is signed — a non-positive count yields `(0, 0)`.
///
/// Reference routine: `0x103170a0`.
pub(crate) fn dot_norm64(out_exp: &mut i16, b: &[i16], a: &[i16], n: u16) -> i32 {
    let mut acc: i64 = 0;
    if (n as i16) > 0 {
        for i in 0..n as usize {
            let p = (a[i] as i32).wrapping_mul(b[i] as i32).wrapping_mul(2);
            acc = acc.wrapping_add(p as i64);
        }
    }
    let sh = (norm64(acc as u32, (acc >> 32) as u32) as u16) as i16;
    let v = if sh >= 0 {
        shl64(acc, sh as u8)
    } else {
        sar64(acc, (-(sh as i32)) as u32 as u8)
    };
    *out_exp = sh.wrapping_neg();
    v as i32
}
