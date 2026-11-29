//! Transcendental functions in fixed point: base-2 logarithm and exponential,
//! fourth root, arctangent, and the interpolated cosine lookup.
//!
//! As in [`crate::engine::bfp`], `m@e` is a Q15 mantissa `m` at exponent `e`,
//! the value `m · 2^(e - 15)`.

use crate::engine::bfp::{add_norm, div_norm, mant_exp_gt, sub_norm};
use crate::engine::fixed::{
    high16, norm_bsr, norm_bsr_or_zero, norm_clz_or_zero, norm_scan, norm_scan_or_zero, read_i32,
    shift32, shift_round16, shl_sat, up16,
};
use crate::engine::tables;
use crate::engine::vector::{fill16, normalise_to_exp_inplace};

/// Base-2 logarithm of `x@exp`, i.e. of `x · 2^(exp - 15)`, with 16
/// fractional bits: the return value is `65536 · log2(x@exp)`.
///
/// `x` is normalised to a mantissa in [0.5, 1), which is offset by `sqrt(2)/2`
/// and fed to a degree-4 polynomial (coefficients [`tables::LOG2_COEFFS`]).
/// The integer part `exp - norm` goes in the high word and the polynomial's
/// value, the logarithm of the mantissa (between −1 and 0), is added below it.
/// The polynomial's intermediate roundings (`+ 0x8000`, then masking off the
/// low bits) and its final arithmetic `>> 15` are part of the result. A zero
/// `x` is not normalised and is evaluated as the mantissa 0.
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

/// `log2(x@exp)` as a 16-bit mantissa at exponent `q`.
///
/// Takes [`log2_q`]'s result (16 fractional bits), shifts it by `15 - q` with
/// saturation ([`shl_sat`]), then rounds half-up into the high word, also
/// saturating. The return value is therefore `log2(x@exp) · 2^(15 - q)` — the
/// logarithm with `15 - q` fractional bits — saturated rather than wrapped at
/// the ends.
///
/// Reference routine: `0x1030b1f0`.
pub(crate) fn log2_at_q(x: i16, exp: i16, q: i32) -> i32 {
    let l = log2_q(x, exp);
    let s = shl_sat(l, (0xf - q) as i16);
    s.saturating_add(0x8000) >> 16
}

/// `log2` of a Q11 word: returns `4096 · log2(x / 2048)` as a signed 16-bit
/// value.
///
/// The input is promoted as `x << 15` (half of the usual `<< 16`) and
/// normalised, and the exponent handed to [`log2_q`] is `5 - norm`; together
/// those make the argument `x · 2^-11`. The final `(l << 13) >> 17` keeps bits
/// 4..=18 of the logarithm, sign-extended from bit 18: twelve fractional bits
/// (equivalently `2 · log2` in Q11).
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

/// Fourth root of a block-floating-point value.
///
/// `x` is a 32-bit mantissa at exponent `*exp`. It is normalised to a
/// mantissa `m` in [0.5, 1), a quartic polynomial approximates `m^(1/4) / 2`
/// (the halving is paid back by one count of exponent), and the result is
/// renormalised. The exponent is then divided by four, rounding
/// up, and the remainder is paid for by multiplying the mantissa by one of the
/// factors `2^(-3/4)`, `2^(-1/2)`, `2^(-1/4)` taken from `tbl[1..=3]`. `tbl`
/// must be [`ROOT4_FIXUP`]. Returns the root's mantissa in the high word, with
/// its exponent in `*exp`; `x == 0` returns 0 with `*exp = 0`.
///
/// Reference routine: `0x1030af60`.
fn fourth_root_norm(x: u32, exp: &mut i16, tbl: &[i16]) -> u32 {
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

/// The four `i16` at `0x1037f970`. Entries 1..=3 are `2^(k/4 - 1)` in Q15,
/// the factors [`fourth_root_norm`] uses to fold the remainder of its exponent
/// division by four back into the mantissa; entry 0 is never read.
const ROOT4_FIXUP: [i16; 4] = [16977, 19484, 23170, 27554];

/// Fourth root of a block-floating value, re-aligned to a caller-chosen
/// exponent and rounded to a 16-bit result.
///
/// Runs [`fourth_root_norm`] on `x` with the incoming exponent `exp`, then
/// shifts the mantissa by the root's exponent less `target_exp` and rounds
/// with the usual `+ 0x8000`, `>> 16` ([`shift_round16`]).
///
/// Reference routine: `0x1030b0b0`.
fn fourth_root_at_exp(x: u32, exp: i16, target_exp: i16) -> i32 {
    let mut e = exp;
    let m = fourth_root_norm(x, &mut e, &ROOT4_FIXUP) as i32;
    shift_round16(m, e.wrapping_sub(target_exp))
}

/// Take the fourth root of a 32-bit energy vector and return it as Q15 words
/// on one shared block exponent: `x^(1/4)` is the square root of a magnitude
/// given its energy.
///
/// `src` holds `n` 32-bit values, each stored as two 16-bit words low half
/// first, all at the single block exponent `exp`. The output exponent is
/// chosen as `(exp + 3) >> 2` — a quarter of the input exponent, rounded up,
/// which is the exponent a fourth root of the largest representable input
/// needs — before any element is converted, so every root is produced
/// pre-aligned to it by [`fourth_root_at_exp`] rather than being rescaled
/// afterwards. Once the vector is filled it is renormalised as a block
/// ([`normalise_to_exp_inplace`]) and the shift credited to that exponent,
/// which is returned.
///
/// A non-positive `n` converts nothing and returns `(exp + 3) >> 2`. The one
/// caller passes 129.
///
/// Reference routine: `0x10313d40`.
pub(crate) fn fourth_root_vector(dst: &mut [i16], src: &[i16], exp: i16, n: i16) -> u16 {
    let mut target = (((exp as i32).wrapping_add(3)) >> 2) as i16;

    if n > 0 {
        for (i, slot) in dst[..n as u16 as usize].iter_mut().enumerate() {
            *slot = fourth_root_at_exp(read_i32(src, 2 * i) as u32, exp, target) as i16;
        }
    }

    normalise_to_exp_inplace(dst, n as u16, &mut target);
    target as u16
}

/// `2^x` for `x` with 16 fractional bits, split into an integer exponent and
/// a Q31 mantissa.
///
/// The integer part of `x` (its high 16 bits) plus one is written to `exp`, and
/// the fractional part drives a degree-5 polynomial, the series of
/// `2^f = e^(f ln 2)`, whose coefficients are the terms `(ln 2)^k / k!`, each
/// pre-scaled by a power of two that the stage's shift takes out again:
/// `0x58b9 = 22713 ≈ ln2 · 2^15`, `0x3d7f ≈ (ln2)^2/2 · 2^16`, and so on. The
/// result is `2^frac / 2` in Q31, hence the `+ 0x40000000` and the exponent
/// bias of one.
///
/// Every stage rounds its product to 16 bits before the next coefficient is
/// added: `+ 0x8000`, then a shift and mask (`>> 3 & 0xffffe000`,
/// `>> 2 & 0xffffc000`, `>> 1 & 0xffff8000`) that between them always clear
/// the product's low 16 bits. That rounding is part of the result.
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
/// `x` is promoted to the high word, aligned by `in_exp - 15` so that it has
/// 16 fractional bits, and fed to [`pow2_frac`]; the resulting mantissa is
/// shifted from its exponent to `out_exp` and rounded with `+ 0x8000` before
/// the final `>> 16`. This is the scalar exponential; [`pow2_vector`] is the
/// block form.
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
/// every mantissa is shifted down to it. This takes log-domain spectral
/// magnitudes back to linear ones.
///
/// Domain: `n` in `1 ..= 56` — the scratch exponent array is 56 words, and with
/// `n <= 0` the reference reads it uninitialised (here it reads as zero).
///
/// Reference routine: `0x103163b0`.
pub(crate) fn pow2_vector(dst: &mut [i16], out_exp: &mut i16, src: &[i16], n: u16) {
    fill16(dst, 0, n as i16);
    let mut exps = [0i16; 56];
    let len = if (n as i16) > 0 { n as usize } else { 0 };
    for ((d, &s), e) in dst[..len]
        .iter_mut()
        .zip(&src[..len])
        .zip(&mut exps[..len])
    {
        *d = high16(pow2_frac(((s as i32) << 16) >> 10, e));
    }
    let mut mx = exps[0];
    if (n as i16) > 1 {
        for &e in exps.iter().take(n as usize).skip(1) {
            if mx < e {
                mx = e;
            }
        }
    }
    for (d, &e) in dst[..len].iter_mut().zip(&exps[..len]) {
        // The reference has three arms here; they collapse to one shift.
        // For `sh < -30` it stores `dst[i] >> 15`, the sign fill, which is
        // exactly the high half of `x >> 31`.
        let x = ((*d as u16 as u32) << 16) as i32;
        let sh = e.wrapping_sub(mx);
        *d = high16(shift32(x, sh));
    }
    *out_exp = mx;
}

/// Clamp a level in dB to `[-60, +3]` and map it linearly to a 16-bit gain
/// word: `(clamped * 0x1542c00 + 0x6bca01ff) >> 16`, i.e. about
/// `340.17 * dB + 27594`. The mapping is affine in dB, so the word is a
/// log-domain gain, not a linear amplitude. Used by `tone_level`.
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

/// Interpolated lookup into the 512-entry cosine table: `cos(2π · x / 32768)`,
/// the argument being a fraction of a turn (the table holds one full period).
///
/// The magnitude of `x` is used (cosine is even). `|x| / 64` is the table
/// position: its integer part indexes the table and the remaining six bits,
/// as a 16-bit fraction, interpolate linearly to the next entry (whose index
/// wraps mod 512). Returns the Q15 result sign-extended to an `i32`. `table`
/// starts with the 512 `i16` at `0x1037f978` ([`tables::COS512`]). The one
/// input `x = -0x8000` has position 512 and reads the word after them, so the
/// slice must extend that far; the decoder, the only caller, passes the whole
/// blob ([`tables::BLOB`]).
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
/// Returns the Q15 mantissa of `atan(x@exp)`, in radians, and writes its
/// exponent to `out_exp`. The argument's magnitude is first reduced to
/// `|m| <= tan 22.5°`:
///
/// - above `0x4d41@2` (≈ tan 67.5°), `atan(x) = π/2 - atan(1/x)`: `m = -1/x`
///   and π/2 is added;
/// - above `0x6a0a@-1` (≈ tan 22.5°), `atan(x) = π/4 + atan((x-1)/(x+1))`:
///   `m = (x-1)/(x+1)` and π/4 is added;
/// - below that `m = x` and nothing is added.
///
/// The offset is the one constant `0x6488` (π/4 in Q15) taken at exponent 1
/// or 0.
///
/// The core is the odd series `m - m^3/3 + m^5/5 - m^7/7 + m^9/9`, written as
/// a degree-4 polynomial in `z = m^2` and evaluated by Horner in block
/// floating point — every stage renormalises and carries its own exponent,
/// which is why the shift bookkeeping dominates the code. The coefficients
/// 1/9, −1/7, 1/5 and −1/3 appear as the 16-bit immediates `0xe38e`,
/// `0xb6db`, `0x6666` and `0xaaab`.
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
/// as a mantissa with `*out_exp` set, in radians (`0x6488` is π/4 in Q15, so
/// π/2 is `0x6488` at exponent 1 and π is `0x6488` at exponent 2).
///
/// Structure: classify the quadrant from the two signs, pick the additive
/// offset (0, +π or −π), normalise both operands, divide with [`div_norm`],
/// take the principal arctangent with [`atan_bfp`], align it to the offset's
/// exponent and add. The sum is then renormalised with [`norm_bsr`] behind a
/// zero test, and the choice of that form matters: the sum `atan + offset`
/// really can be `-1`, for which the reference shifts by **30**.
///
/// Degenerate axes are answered directly and never reach the divide:
/// `x == 0` gives ±π/2 (or 0 for `y == 0` too), and `y == 0` gives π for
/// `x < 0` and 0 otherwise.
///
/// The mantissa is returned zero-extended from 16 bits, except for the −π/2
/// constant, which is sign-extended; callers use the low 16 bits.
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
