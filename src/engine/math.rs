//! Transcendental functions in fixed point: base-2 logarithm and exponential,
//! arctangent, and the interpolated cosine lookup.

use crate::engine::bfp::{add_norm, div_norm, mant_exp_gt, sub_norm};
use crate::engine::fixed::{
    high16, norm_bsr, norm_bsr_or_zero, norm_clz_or_zero, norm_scan, norm_scan_or_zero, read_i32,
    shift32, shift_round16, shl_sat, up16,
};
use crate::engine::tables;
use crate::engine::vector::{fill16, normalise_to_exp_inplace};

/// Base-2 logarithm of `x * 2^-exp`, as a Q16.15 result.
///
/// `x` is normalised to Q30, the mantissa is offset by `sqrt(2)/2` and fed to a
/// degree-4 minimax polynomial (coefficients in `.data`, see [`tables::LOG2_COEFFS`]); the
/// exponent `exp - norm` is returned in the high 16 bits and the fractional
/// part in the low 15. Both the polynomial's intermediate roundings
/// (`+ 0x8000`, then masking off the low bits) and its final arithmetic
/// `>> 15` are reproduced exactly.
///
/// Reference routine: `0x1030b100`.
pub(crate) fn log2_q(x: i16, exp: i16) -> i32 {
    let acc = (x as i32) << 16;
    let n = if acc == 0 {
        0
    } else {
        norm_clz_or_zero(acc) as i16
    };

    let d = ((acc
        .wrapping_shl(n as u32)
        .wrapping_sub((tables::LOG2_COEFFS[0] as i32) << 16))
        >> 16) as i16 as i32;

    let mut t = (tables::LOG2_COEFFS[1] as i32).wrapping_mul(d);
    t = (t.wrapping_mul(2).wrapping_add(0x8000) & 0xffff_0000u32 as i32)
        .wrapping_add((tables::LOG2_COEFFS[2] as i32) << 16);
    let mut t = ((t >> 16) as i16 as i32).wrapping_mul(d);
    t = (t.wrapping_mul(2).wrapping_add(0x8000) & 0xffff_0000u32 as i32)
        .wrapping_add((tables::LOG2_COEFFS[3] as i32) << 16);
    let mut t = ((t >> 16) as i16 as i32).wrapping_mul(d);
    t = ((t.wrapping_mul(2).wrapping_add(0x8000) >> 1) & 0xffff_8000u32 as i32)
        .wrapping_add((tables::LOG2_COEFFS[4] as i32) << 16);
    let t = ((t >> 16) as i16 as i32).wrapping_mul(d);
    let t = (t.wrapping_mul(8).wrapping_add(0x20000) & 0xfffc_0000u32 as i32)
        .wrapping_add((tables::LOG2_COEFFS[5] as i32) << 16);

    (t >> 15).wrapping_add((exp.wrapping_sub(n) as i32) << 16)
}

/// `log2(x · 2^-exp)` rendered at a caller-chosen Q point.
///
/// Wraps [`log2_q`] (whose result is Q16.15), shifts it by
/// `15 - q` with saturation, then rounds half-up into the high word. The result
/// is therefore the base-2 logarithm as a 16-bit value with `q` fractional
/// bits, saturated rather than wrapped at the ends.
///
/// Reference routine: `0x1030b1f0`.
pub(crate) fn log2_at_q(x: i16, exp: i16, q: i32) -> i32 {
    let l = log2_q(x, exp);
    let s = shl_sat(l, (0xf - q) as i16);
    s.saturating_add(0x8000) >> 16
}

/// `log2` of a half-scaled word, as a Q11 result.
///
/// The input is promoted as `x << 15` (half of the usual `<< 16`) and
/// normalised, so the logarithm is taken of `x/2`; the exponent handed to
/// [`log2_q`] is `5 - norm`, which folds in a further 2^10 scale. The final
/// `(r << 13) >> 17` keeps bits 4..19 of the Q16.15 logarithm, i.e. a Q11
/// signed result.
///
/// Reference routine: `0x10314ee0`.
pub(crate) fn log2_q11(x: i16) -> i32 {
    let v = (x as i32).wrapping_shl(15);
    let n = norm_bsr_or_zero(v) as u16;
    let l = log2_q(
        high16(v.wrapping_shl(n as u32 & 0x1f)),
        (5i32 - n as i32) as i16,
    );
    (l.wrapping_shl(0xd)) >> 0x11
}

/// Base-2 log-ish transform with a block exponent.
///
/// Normalises `x`, evaluates a 4th-order polynomial (a `log2`/gain-mapping
/// curve), renormalises the result, and folds the two exponents into `*exp`
/// (scaled by 1/4). `tbl` must be the 4 `i16` at `0x1037f970` (indices 1..3
/// are used). Returns the mantissa; `x == 0` returns 0 with `*exp = 0`.
///
/// Reference routine: `0x1030af60`.
fn log2_transform(x: u32, exp: &mut i16, tbl: &[i16]) -> u32 {
    if x == 0 {
        *exp = 0;
        return 0;
    }
    let mag = if (x as i32) < 0 { !x } else { x };
    // Top set bit of `mag`; the reference's guarded scan leaves 31 for zero.
    let top: i32 = 31 - (mag.leading_zeros() & 31) as i32;
    let m = ((x << ((0x1e - top) as u32 & 0x1f)) >> 0x10) as i16 as i32;

    let m1 = (m.wrapping_mul(-0x1f1a) as u32).wrapping_add(0x8000) & 0xffff_0000;
    let h1 = ((m1.wrapping_add(0x3f26_0000) >> 16) as u16 as i16) as i32;
    let m2 = (h1.wrapping_mul(m).wrapping_mul(2) as u32).wrapping_add(0x8000) & 0xffff_0000;
    let h2 = ((m2.wrapping_add(0x9292_0000) >> 16) as u16 as i16) as i32;
    let m3 = (h2.wrapping_mul(m).wrapping_mul(2) as u32).wrapping_add(0x8000) & 0xffff_0000;
    let h3 = ((m3.wrapping_add(0x7b83_0000) >> 16) as u16 as i16) as i32;
    let t = h3.wrapping_mul(m).wrapping_mul(2).wrapping_add(0x8000);
    let mut acc = (((t >> 1) as u32) & 0xffff_8000).wrapping_add(0x2128_8000);

    let norm: u32 = if acc == 0 {
        0
    } else {
        let u = if (acc as i32) < 0 { !acc } else { acc };
        let top2: i32 = 31 - (u.leading_zeros() & 31) as i32;
        (0x1eu32.wrapping_sub(top2 as u32)) & 0xffff
    };
    acc = acc.wrapping_shl(norm & 0x1f);

    let mut e = (((*exp).wrapping_sub((0x1e - top) as i16)) as u16 as u32)
        .wrapping_add(1u32.wrapping_sub(norm));
    let mut exp_sum = e as i16;
    e &= 3;
    if e != 0 {
        acc = ((tbl[e as usize] as i32)
            .wrapping_mul((acc >> 16) as i16 as i32)
            .wrapping_mul(2)
            .wrapping_add(0x8000) as u32)
            & 0xffff_0000;
        exp_sum += 1;
    }
    *exp = (exp_sum + 3) >> 2;
    acc
}

/// The four `i16` at `0x1037f970` — the 2^(k/4) fixup factors
/// `log2_transform` uses to fold a quarter-exponent back into the mantissa.
const LOG_FIXUP: [i16; 4] = [16977, 19484, 23170, 27554];

/// Log2 of a block-floating value, re-aligned to a caller-chosen
/// exponent and rounded to a 16-bit result.
///
/// Runs `log2_transform` on `x` with the incoming exponent
/// `exp`, then shifts the mantissa by `new_exp - target_exp` and rounds with
/// the usual `+ 0x8000, >> 16`. Only the low 16 bits of the exponent
/// difference matter — the reference tests `cx` and shifts by `cl`.
///
/// Reference routine: `0x1030b0b0`.
fn log2_at_exp(x: u32, exp: i16, target_exp: i16) -> i32 {
    let mut e = exp;
    let m = log2_transform(x, &mut e, &LOG_FIXUP) as i32;
    shift_round16(m, e.wrapping_sub(target_exp))
}

/// Take the base-2 logarithm of a 32-bit energy vector and
/// return it as Q15 words on one shared block exponent.
///
/// The whole vector arrives at a single block exponent `exp`. The output
/// exponent is chosen as `(exp + 3) >> 2` — a quarter of the input exponent,
/// rounded up — before any element is converted, so every `log2` result is
/// produced pre-aligned to it by [`log2_at_exp`] rather than
/// being rescaled afterwards. Once the vector is filled it is renormalised as a
/// block ([`normalise_to_exp`]) and the shift credited to that
/// exponent, which is returned.
///
/// The `>> 2` is not arbitrary: a log2 of a value spanning `2^exp` needs only
/// about `exp` units of range, so a quarter of the input exponent leaves the
/// log comfortably inside a Q15 word while keeping the *whole vector* on one
/// exponent — the block-floating-point discipline of SPEC §4.
///
/// Domain: `n >= 0`. The conversion loop is guarded (`0 < (short)n`)
/// but the renormalisation that follows is not, so a negative count runs the
/// original off the end of `dst`; no caller supplies one.
///
/// Reference routine: `0x10313d40`.
pub(crate) fn log2_vector(dst: &mut [i16], src: &[i16], exp: i16, n: i16) -> u16 {
    let mut target = (((exp as i32).wrapping_add(3)) >> 2) as i16;

    if n > 0 {
        for (i, slot) in dst[..n as u16 as usize].iter_mut().enumerate() {
            *slot = log2_at_exp(read_i32(src, 2 * i) as u32, exp, target) as i16;
        }
    }

    normalise_to_exp_inplace(dst, n as u16, &mut target);
    target as u16
}

/// `2^x`, split into an integer exponent and a Q31 mantissa.
///
/// The integer part of `x` (its high 16 bits) plus one is written to `exp`, and
/// the fractional part drives a degree-5 minimax polynomial whose coefficients
/// are the powers of `ln 2` in Q16: `0x58b9 = 22713 ≈ ln2 * 2^15`,
/// `0x3d7f ≈ (ln2)^2/2`, and so on. The result is `2^frac / 2` in Q31, hence
/// the `+ 0x40000000` and the exponent bias of one.
///
/// Every stage truncates its accumulator (`& 0xffffe000`, `& 0xffffc000`,
/// `& 0xffff8000`), shedding progressively fewer bits as the term shrinks; that
/// truncation is part of the result, not a rounding artefact.
///
/// Reference routine: `0x1030a7a0`.
pub(crate) fn pow2_frac(x: i32, exp: &mut i16) -> i32 {
    *exp = ((x >> 16) as i16).wrapping_add(1);
    let t = ((x as u32 & 0xffff) >> 1) as i32;

    let step = |acc: i32, mul: i32, sh: u32, mask: u32, add: i32| -> i16 {
        ((((acc.wrapping_mul(mul).wrapping_add(0x8000)) >> sh) & mask as i32).wrapping_add(add)
            >> 16) as i16
    };

    let r = step(t, 0xaec4, 3, 0xffff_e000, 0x4ecb_0000u32 as i32);
    let r = step(
        (r as i32).wrapping_mul(t).wrapping_mul(2),
        1,
        3,
        0xffff_e000,
        0x38d6_0000,
    );
    let r = step(
        (r as i32).wrapping_mul(t).wrapping_mul(2),
        1,
        2,
        0xffff_c000,
        0x3d7f_8000,
    );
    let r = step(
        (r as i32).wrapping_mul(t).wrapping_mul(2),
        1,
        1,
        0xffff_8000,
        0x58b9_0000,
    );
    ((((r as i32)
        .wrapping_mul(t)
        .wrapping_mul(2)
        .wrapping_add(0x8000))
        >> 1)
        & 0xffff_8000u32 as i32)
        .wrapping_add(0x4000_0000)
}

/// `2^(x · 2^(in_exp-15))`, requantised to `out_exp`.
///
/// `x` is promoted to Q31, aligned by `in_exp - 15`, fed to
/// [`pow2_frac`], and the resulting (mantissa, exponent) pair is shifted to the
/// caller's requested exponent and rounded with `+ 0x8000` before the final
/// `>> 16`. The whole thing is the library's scalar exponential.
///
/// Reference routine: `0x1030a890`.
pub(crate) fn pow2_scaled(x: i16, in_exp: i16, out_exp: i16) -> i32 {
    let v = shift32((x as i32) << 16, in_exp.wrapping_sub(0xf));
    let mut e: i16 = 0;
    let m = pow2_frac(v, &mut e);
    shift32(m, e.wrapping_sub(out_exp)).wrapping_add(0x8000) >> 16
}

/// `dst[i] = 2^(src[i] / 1024)`, all brought to one block
/// exponent.
///
/// Each input is scaled by `2^6` and fed to [`pow2_frac`], whose 16-bit
/// mantissa lands in `dst` and whose exponent goes to a scratch array. The
/// largest exponent becomes the block exponent, written to `*out_exp`, and
/// every mantissa is shifted down to it. This is the inverse of the library's
/// log-domain spectral representation.
///
/// Domain: `n` in `1 ..= 56` — the scratch exponent array is 56 words, and with
/// `n <= 0` the reference reads it uninitialised.
///
/// Reference routine: `0x103163b0`.
pub(crate) fn pow2_vector(dst: &mut [i16], out_exp: &mut i16, src: &[i16], n: u16) {
    fill16(dst, 0, n as i16);
    let mut exps = [0i16; 56];
    if (n as i16) > 0 {
        for i in 0..n as usize {
            dst[i] = high16(pow2_frac(((src[i] as i32) << 16) >> 10, &mut exps[i]));
        }
    }
    let mut mx = exps[0];
    if (n as i16) > 1 {
        for &e in exps.iter().take(n as usize).skip(1) {
            if mx < e {
                mx = e;
            }
        }
    }
    if (n as i16) > 0 {
        for i in 0..n as usize {
            // All three arms collapse to one shift: for `sh < -30` the
            // original's `dst[i] >> 15` is the sign fill, which is exactly the
            // high half of `x >> 31`.
            let x = ((dst[i] as u16 as u32) << 16) as i32;
            let sh = exps[i].wrapping_sub(mx);
            dst[i] = high16(shift32(x, sh));
        }
    }
    *out_exp = mx;
}

/// Clamp a level in dB to `[-60, +3]` and map it to a linear
/// Q15-ish gain word: `(clamped * 0x1542c00 + 0x6bca01ff) >> 16`, i.e. about
/// `340.17 * dB + 27594`.
///
/// A leaf reached only from the `init` closure, so it is reproduced privately
/// here; it is covered by the differential test of [`gain_for_rate`], its only
/// caller in scope.
///
/// Reference routine: `0x1030ce00`.
pub(crate) fn db_to_gain(db: i16) -> i16 {
    let v = if db > 3 {
        3i32
    } else if db < -0x3c {
        -0x3c
    } else {
        db as i32
    };
    (v.wrapping_mul(0x0154_2c00).wrapping_add(0x6bca_01ff) >> 16) as i16
}

/// Interpolated lookup into the 512-entry cosine table at
/// `0x1037f978`, indexed by a Q15 argument.
///
/// The argument is scaled by `2^10`, its magnitude taken, and the top bits
/// index the table while the low 16 bits linearly interpolate to the next
/// entry (wrapping mod 512). Returns the Q15 result in the low 16 bits of an
/// `i32`. Pass `table` = the 512 `i16` at `0x1037f978`.
///
/// Reference routine: `0x1030a5a0`.
pub(crate) fn cos_lookup(x: i16, table: &[i16]) -> i32 {
    let mut u = ((x as i32) << 16) >> 6;
    if u < 0 {
        if (u as u32) == 0x8000_0000 {
            u = 0x7fff_ffff;
        } else {
            u = u.wrapping_neg();
        }
    }
    let uu = u as u32;
    let idx0 = (uu >> 16) as i16 as usize;
    let idx1 = ((((u >> 16) as u32) & 0xffff).wrapping_add(1) & 0x1ff) as usize;
    let frac = (uu & 0xffff) as i32;
    (table[idx0] as i32 * (0x10000 - frac) + table[idx1] as i32 * frac) >> 16
}

/// Arctangent of a block-floating-point value.
///
/// Returns the Q15 mantissa of `atan(x * 2^-exp)` and writes its exponent to
/// `out_exp`. The argument is first folded into the first octant: above
/// `0x4d41@2` (≈ tan 67.5°) the reciprocal is taken and `pi/4` (`0x6488`)
/// is added at full weight; above `0x6a0a@-1` (≈ tan 22.5°) the identity
/// `atan(x) = pi/8 + atan((x-t)/(1+xt))` is used, adding `pi/4` at half
/// weight; below that the series is evaluated directly.
///
/// The core is a degree-4 odd polynomial in `z = x^2` evaluated by Horner in
/// block floating point — every stage renormalises and carries its own
/// exponent, which is why the shift bookkeeping dominates the code. The
/// coefficients appear as the unsigned Q16 immediates `0xe38e`, `0xb6db`,
/// `0x6666` and `0xaaab`.
///
/// The sign is stripped up front (with `-0x8000` clamped to `0x7fff`) and
/// re-applied to the mantissa at the end.
///
/// Reference routine: `0x1030a900`.
fn atan_bfp(x: i16, exp: i16, out_exp: &mut i16) -> i16 {
    let neg = x < 0;
    let mag: i16 = if x < 0 {
        if x == i16::MIN {
            0x7fff
        } else {
            x.wrapping_neg()
        }
    } else {
        x
    };

    let mut e = exp;
    let m: i16;
    let quad: i16;
    let oct: i16;

    if mant_exp_gt(mag, exp, 0x4d41, 2) {
        let mut ex = 0i16;
        let q = div_norm(0x4000_0000, 1, mag, exp, &mut ex);
        m = if q == i16::MIN { 0x7fff } else { -q };
        quad = 0x6488;
        oct = 1;
        e = ex;
    } else if !mant_exp_gt(mag, exp, 0x6a0a, -1) {
        m = mag;
        quad = 0;
        oct = 0;
    } else {
        let mut ea = 0i16;
        let mut es = 0i16;
        let den = add_norm(0x4000, 1, mag, exp, &mut ea);
        let d = sub_norm(0x4000, 1, mag, exp, &mut es);
        let n32 = (d as i32).wrapping_mul(0x10000);
        let mut ex = 0i16;
        if n32 < 0 {
            let p = if n32 == i32::MIN { i32::MAX } else { -n32 };
            let q = div_norm(p, es, den, ea, &mut ex);
            m = if q == i16::MIN { 0x7fff } else { -q };
        } else {
            m = div_norm(n32, es, den, ea, &mut ex);
        }
        quad = 0x6488;
        oct = 0;
        e = ex;
    }

    // z = m^2 in block floating point.
    let xm = m as i32;
    let zw = xm.wrapping_mul(xm).wrapping_mul(2);
    let n0 = norm_scan_or_zero(zw) as u16 as u32;
    let ez = ((e as i32).wrapping_mul(2).wrapping_sub(n0 as i32)) as u32 & 0xffff;
    let z = high16(((zw as u32) << (n0 & 0x1f)) as i32) as i32;

    // Horner: (((c0*z + c1)*z + c2)*z + c3)*z*x + x
    let t = shift32(z.wrapping_mul(0xe38e), (ez.wrapping_sub(1) as u16) as i16);
    let a1 = t.wrapping_add(0xb6db_0000u32 as i32);
    let n1 = norm_scan_or_zero(a1) as u16 as u32;
    let s1 = ez
        .wrapping_add(2)
        .wrapping_add(0u32.wrapping_sub(n1).wrapping_sub(2) & 0xffff) as i32;
    let t = shift32(
        (high16(((a1 as u32) << (n1 & 0x1f)) as i32) as i32)
            .wrapping_mul(z)
            .wrapping_mul(2),
        s1 as i16,
    );

    let a2 = t.wrapping_add(0x6666_0000);
    let n2 = norm_scan_or_zero(a2) as u16 as u32;
    let s2 = ez
        .wrapping_add(1)
        .wrapping_add(0u32.wrapping_sub(n2).wrapping_sub(2) & 0xffff) as i32;
    let t = shift32(
        (high16(((a2 as u32) << (n2 & 0x1f)) as i32) as i32)
            .wrapping_mul(z)
            .wrapping_mul(2),
        s2 as i16,
    );

    let a3 = t.wrapping_add(0xaaab_0000u32 as i32);
    let n3 = norm_scan_or_zero(a3) as u16 as u32;
    let p = (high16(((a3 as u32) << (n3 & 0x1f)) as i32) as i32)
        .wrapping_mul(z)
        .wrapping_mul(2);
    let n4 = norm_scan_or_zero(p) as u16 as u32;
    let s3 =
        (0u32.wrapping_sub(n3).wrapping_sub(1) & 0xffff).wrapping_add(ez.wrapping_sub(n4)) as i32;
    let r = shift32(
        (high16(((p as u32) << (n4 & 0x1f)) as i32) as i32)
            .wrapping_mul(xm)
            .wrapping_mul(2),
        s3 as i16,
    );
    let r = r.wrapping_add(xm.wrapping_mul(0x10000));
    let r = shift32(r, (e as i32).wrapping_sub(1) as i16);

    // Fold in the octant offset.
    let os = oct.wrapping_sub(1);
    let qterm = if os < 0 {
        if os < -0x1e {
            0
        } else {
            ((quad as i32) << 16) >> ((os as u8).wrapping_neg() & 0x1f) as u32
        }
    } else {
        ((((quad as i32) << 16) as u32) << ((os as u8) & 0x1f) as u32) as i32
    };

    let sum = r.wrapping_add(qterm);
    let sh = if sum == 0 {
        0i16
    } else {
        norm_scan(sum) as i16
    };
    let mant = high16(((sum as u32) << (sh as u32 & 0x1f)) as i32) as u16;
    if mant == 0 {
        *out_exp = 0;
        return 0;
    }
    *out_exp = 1i16.wrapping_sub(sh);
    if !neg {
        mant as i16
    } else if mant == 0x8000 {
        0x7fff
    } else {
        (mant as i16).wrapping_neg()
    }
}

/// Four-quadrant arctangent of `y/x`, block floating point.
///
/// `y` carries exponent `y_exp` and `x` carries `x_exp`; the result is returned
/// as a mantissa with `*out_exp` set, in the same units as the rest of the
/// phase machinery (`0x6488` is π/4 in Q15, so π/2 is `0x6488` at exponent 1
/// and π is `0x6488` at exponent 2).
///
/// Structure: classify the quadrant from the two signs, pick the additive
/// offset (0, +π or −π), normalise both operands, divide with [`div_norm`],
/// take the principal arctangent with [`atan_bfp`], align it to the offset's
/// exponent and add. The sum is then renormalised, which is the one place in
/// this function where the `−1` block-exponent trap of SPEC §4.1 bites: the sum
/// `atan + offset` really can be `-1`, and the reference's `bsr` then leaves a
/// shift of **30**.
///
/// Degenerate axes are answered directly and never reach the divide:
/// `x == 0` gives ±π/2 (or 0 for `y == 0` too), and `y == 0` with `x < 0`
/// gives π.
///
/// Returns the value left in `eax`; callers use the low 16 bits.
///
/// Reference routine: `0x1030ad30`.
pub(crate) fn atan2_bfp(y: i16, y_exp: i16, x: i16, x_exp: i16, out_exp: &mut i16) -> i32 {
    let mut quad = 0u32;
    if x < 0 {
        quad |= 2;
    }
    if y < 0 {
        quad |= 1;
    }

    if x == 0 {
        if quad & 1 != 0 {
            *out_exp = 1;
            return 0xffff9b78u32 as i32; // −π/2
        }
        if y != 0 {
            *out_exp = 1;
            return 0x6488; // +π/2
        }
        *out_exp = 0;
        return 0;
    }
    if y == 0 {
        if quad & 2 != 0 {
            *out_exp = 2;
            return 0x6488; // π
        }
        *out_exp = 0;
        return 0;
    }

    // Quadrant offset and the exponent it is expressed at.
    let (off, off_exp): (i16, i32) = match quad {
        2 => (0x6488, 2),
        3 => (-0x6488, 2),
        _ => (0, 0),
    };

    // Normalise the denominator; its shift is folded into x_exp.
    let xw = up16(x);
    let sh_x = (norm_bsr(xw) as u16) as u32;
    let x_exp = (x_exp as i32).wrapping_sub(sh_x as i32);
    let xm = high16(((xw as u32) << (sh_x & 0x1f)) as i32);

    // Normalise the numerator; its shift is folded into y_exp.
    let yw = up16(y);
    let sh_y = (norm_bsr(yw) as u16) as u32;
    let num = ((yw as u32) << (sh_y & 0x1f)) as i32;

    let mut e: i16 = 0;
    let q = div_norm(
        num,
        (y_exp as i32).wrapping_sub(sh_y as i32) as i16,
        xm,
        x_exp as i16,
        &mut e,
    );
    let a = atan_bfp(q, e, &mut e);

    // Align the arctangent to the offset's exponent (one extra bit of headroom
    // for the sum) and add.
    let cnt = e.wrapping_sub(off_exp as i16).wrapping_sub(1);
    let v = shift32(up16(a), cnt).wrapping_add(up16(off) >> 1);

    let sh = if v == 0 { 0i32 } else { norm_bsr(v) } as u16;
    *out_exp = ((off_exp as i16).wrapping_sub(sh as i16)).wrapping_add(1);
    (((v as u32) << (sh as u32 & 0x1f)) as i32 >> 16) as u16 as i32
}
