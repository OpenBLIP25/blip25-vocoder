//! Vector kernels: fill, copy, scale, block-exponent measurement and
//! alignment, simple statistics, and linear resampling.

use crate::engine::bfp::{div32, div32_half, div_norm, dot_norm64, sqrt_norm};
use crate::engine::fixed::{
    high16, norm_bsr_or_zero, norm_clz_or_zero, norm_scan, shift32, shl_sat, up16,
};

/// Fill `n` 16-bit words with `val`.
///
/// Returns the number of words written. The reference returns a pointer one
/// past the end and treats `n` as signed: a non-positive count writes nothing.
///
/// Reference routine: `0x1030b620`.
#[inline(never)]
pub(crate) fn fill16(dst: &mut [i16], val: i16, n: i16) -> usize {
    if n <= 0 {
        return 0;
    }
    let n = n as usize;
    dst[..n].fill(val);
    n
}

/// [`fill16`] at word offset `base` of `buf`, returning the advanced cursor
/// `base + n`.
///
/// The cursor moves by the signed count whether or not anything was written,
/// as the reference's returned pointer does: callers walk a cursor with the
/// return value, so a non-positive `n` writes nothing but still moves it
/// (backwards, for a negative `n`).
pub(crate) fn fill_at(buf: &mut [i16], base: isize, val: i16, n: i16) -> isize {
    if n > 0 {
        let a = base as usize;
        fill16(&mut buf[a..], val, n);
    }
    base + n as isize
}

/// Copy `n` words from `src` to `dst`. Returns the number copied (the
/// reference returns a pointer one past the end). `n` is signed: a
/// non-positive count copies nothing.
///
/// Reference routine: `0x1030b5e0`.
pub(crate) fn copy16(dst: &mut [i16], src: &[i16], n: i16) -> usize {
    if n <= 0 {
        return 0;
    }
    let n = n as usize;
    dst[..n].copy_from_slice(&src[..n]);
    n
}

/// Copy `n` words between two buffers in either direction.
///
/// `store == false` copies `src` into `dst`; `store == true` copies `dst` back
/// out into `src`. One routine serves both the load and the save of a state
/// vector. Returns the number of words moved (the reference returns the `dst`
/// cursor).
///
/// Reference routine: `0x10312f30`.
pub(crate) fn copy16_dir(dst: &mut [i16], src: &mut [i16], n: i16, store: bool) -> i16 {
    if n <= 0 {
        return 0;
    }
    let len = n as usize;
    if store {
        src[..len].copy_from_slice(&dst[..len]);
    } else {
        dst[..len].copy_from_slice(&src[..len]);
    }
    n
}

/// Snapshot a slice into caller-supplied stack storage and hand back a view of
/// exactly the copied length.
///
/// The reference aliases `dst == src` wherever this appears — a renormalise or
/// a scale done in place — so the source has to be read from a copy. Every
/// such buffer is bounded by the codec's fixed geometry (129 spectrum bins,
/// 56 harmonics, a 383-word analysis ring), so the copy is a stack array.
#[inline(always)]
pub(crate) fn snap<'a>(buf: &'a mut [i16], src: &[i16]) -> &'a [i16] {
    let n = src.len();
    buf[..n].copy_from_slice(src);
    &buf[..n]
}

/// [`snap`] for a 32-bit vector.
#[inline(always)]
pub(crate) fn snap32<'a>(buf: &'a mut [i32], src: &[i32]) -> &'a [i32] {
    let n = src.len();
    buf[..n].copy_from_slice(src);
    &buf[..n]
}

/// In-place saturating vector subtract, `a[i] -= b[i]`.
///
/// The difference is clamped to the symmetric range `[-0x7fff, 0x7fff]`, so
/// `-0x8000` is never produced. `n` is read as signed: `n <= 0` is a no-op.
///
/// Reference routine: `0x10311e00`.
pub(crate) fn vsub_sat(a: &mut [i16], b: &[i16], n: u16) {
    if (n as i16) > 0 {
        let n = n as usize;
        for (x, &y) in a[..n].iter_mut().zip(&b[..n]) {
            let mut v = *x as i32 - y as i32;
            if v >= 0x8000 {
                v = 0x7fff;
            } else if v < -0x7fff {
                v = -0x7fff;
            }
            *x = v as i16;
        }
    }
}

/// `dst[i] = src[i] + val`, wrapping at 16 bits.
///
/// A zero `val` is short-circuited to nothing at all — the reference does not
/// even copy — so `dst` keeps its previous contents in that case.
///
/// Reference routine: `0x1030ff10`.
pub(crate) fn vec_add_scalar(dst: &mut [i16], src: &[i16], val: i16, n: u16) {
    if val != 0 && (n as i16) > 0 {
        let n = n as usize;
        for (d, &s) in dst[..n].iter_mut().zip(&src[..n]) {
            *d = s.wrapping_add(val);
        }
    }
}

/// `a[i] = a[i] + b[i] + k`, saturating, clamped to the log-magnitude range.
///
/// Each term is promoted to the high word and pre-scaled by 1/4 so the
/// three-way sum cannot overflow, the sum is shifted back with saturation
/// ([`shl_sat`]), and its high word is clamped to `[-0x7800, 0x77ff]` — the
/// same envelope the rest of the log-magnitude path uses.
///
/// Reference routine: `0x10311e50`.
pub(crate) fn vec_add3_clamp(a: &mut [i16], b: &[i16], n: u16, k: i16) {
    if (n as i16) <= 0 {
        return;
    }
    let n = n as usize;
    for (x, &y) in a[..n].iter_mut().zip(&b[..n]) {
        let s = (((*x as i32) << 16) >> 2)
            .wrapping_add(((y as i32) << 16) >> 2)
            .wrapping_add(((k as i32) << 16) >> 2);
        let v = high16(shl_sat(s, 2));
        *x = if v >= 0x7800 {
            0x77ff
        } else if v < -0x7800 {
            -0x7800
        } else {
            v
        };
    }
}

/// `dst[i] = high16(src[i] * coef * 2)`, i.e. a Q15 scale of a
/// vector.
///
/// The doubling is the usual fractional-multiply correction (Q15 × Q15 → Q30,
/// shifted up one to Q31). It wraps rather than saturates, so the single input
/// pair (−32768, −32768) gives −32768 instead of +1.0, and the product is
/// truncated, not rounded. The reference also calls this with `dst == src`;
/// being element-wise, running it from a copy of the source ([`snap`]) is
/// equivalent.
///
/// Reference routine: `0x10317280`.
pub(crate) fn scale_vec(dst: &mut [i16], src: &[i16], n: i16, coef: i16) {
    if n > 0 {
        let n = n as usize;
        for (d, &s) in dst[..n].iter_mut().zip(&src[..n]) {
            let p = (s as i32).wrapping_mul(coef as i32).wrapping_mul(2);
            *d = high16(p);
        }
    }
}

/// Scale a vector by a Q15 coefficient and requantise it to a
/// new block exponent in one pass.
///
/// `dst[i] = shift32(src[i] * coef * 2, exp_in - exp_out) >> 16`. A right
/// shift deeper than 30 leaves the sign of the product, 0 or −1, rather than
/// always zero. The product wraps as in [`scale_vec`].
///
/// Reference routine: `0x10317200`.
#[inline(never)]
pub(crate) fn scale_vec_shift(
    dst: &mut [i16],
    src: &[i16],
    n: i16,
    coef: i16,
    exp_in: i16,
    exp_out: i16,
) {
    if n <= 0 {
        return;
    }
    let s = exp_in.wrapping_sub(exp_out);
    let n = n as usize;
    for (d, &x) in dst[..n].iter_mut().zip(&src[..n]) {
        let p = (x as i32).wrapping_mul(coef as i32).wrapping_mul(2);
        // The reference's deep-right arm stores `(p >> 31) as i16`, which is
        // 0 or -1 — the same two values `high16(p >> 31)` produces, so its
        // three arms are one `shift32`.
        *d = high16(shift32(p, s));
    }
}

/// Remove a mean from a vector and scale it, in place:
/// `v[i] = coef * (v[i] - q)` with `coef` in Q15 and `q = num / (1024 * n)`.
///
/// `q` is computed once by [`div32_half`] with the divisor `n << 9`. The bias
/// `-coef * q` is formed in Q30 (the negation of `0x80000000` folding to
/// `0x7fffffff`), each element's product is added to it at the same scale,
/// and the sum goes through `shl_sat(_, 1)` so the result saturates rather
/// than wrapping; the high word is stored. Both amplitude coders use it on
/// the resampled previous envelope, passing [`resample_lerp`]'s sum as `num`.
/// **`n == 0` faults in the divide.**
///
/// Reference routine: `0x10312400`.
pub(crate) fn scale_bias_vec(v: &mut [i16], num: i32, n: i16, coef: i16) {
    let den = ((n as i32) << 25) >> 16;
    let q = div32_half(num, den as i16);
    let p = (q as i16 as i32).wrapping_mul(coef as i32).wrapping_mul(2);
    let bias = (if p == i32::MIN {
        i32::MAX
    } else {
        p.wrapping_neg()
    }) >> 1;
    if n > 0 {
        for x in v[..n as u16 as usize].iter_mut() {
            let t = ((*x as i32).wrapping_mul(coef as i32).wrapping_mul(2) >> 1).wrapping_add(bias);
            *x = high16(shl_sat(t, 1));
        }
    }
}

/// Add two spectra into the first with saturation, clamp, and hold the last
/// value out to 56 entries.
///
/// The two words are halved in the high word of a 32-bit accumulator, added,
/// and doubled back with saturation ([`shl_sat`]). The halving is exact
/// there, so the result is the saturated *sum*
/// `a[i] + b[i]`, not an average; it is then clamped to `[-0x7800, 0x77ff]`,
/// the log-magnitude range. Entries `n..0x38` are filled with `a[n-1]`, the
/// usual "hold the last harmonic" extension.
///
/// `n` must be at least 1; the reference reads `a[n-1]` unconditionally.
///
/// Reference routine: `0x103111b0`.
pub(crate) fn sum_and_extend(a: &mut [i16], b: &[i16], n: u16) {
    if (n as i16) > 0 {
        let n = n as usize;
        for (x, &y) in a[..n].iter_mut().zip(&b[..n]) {
            let s = (((y as i32) << 16) >> 1).wrapping_add(((*x as i32) << 16) >> 1);
            let v = (shl_sat(s, 1) >> 16) as i16;
            *x = v.clamp(-0x7800, 0x77ff);
        }
    }
    let n = n as i16;
    let last = a[(n - 1) as usize];
    if n < 0x38 {
        a[n as usize..0x38].fill(last);
    }
}

/// Element-wise reciprocal of a vector at a chosen Q point.
///
/// `dst[i] = (0x8000 << shift) / src[i] / 2` ([`div32_half`]), with a zero
/// entry mapped to `0x7fff` instead of dividing. A negative `shift` moves the
/// numerator right, and below −30 makes it 0. Returns the exponent of the
/// result block, `(0x10 - shift) - exp_in`, so the caller can carry the block
/// scaling.
///
/// Reference routine: `0x10313c10`.
pub(crate) fn reciprocal_vec(dst: &mut [i16], src: &[i16], exp_in: i32, shift: i16, n: u16) -> i32 {
    let num = if shift < 0 {
        if shift < -0x1e {
            0
        } else {
            0x8000i32 >> ((shift as u8).wrapping_neg() & 0x1f) as u32
        }
    } else {
        ((0x8000u32) << ((shift as u8) & 0x1f) as u32) as i32
    };
    if (n as i16) > 0 {
        let n = n as usize;
        for (d, &s) in dst[..n].iter_mut().zip(&src[..n]) {
            *d = if s == 0 {
                0x7fff
            } else {
                div32_half(num, s) as i16
            };
        }
    }
    ((0x10i16.wrapping_sub(shift)) as u16) as i32 - exp_in
}

/// Block exponent of a 16-bit vector, from its peak magnitude.
///
/// Returns the *negated* normalisation shift of `max|v[i]| << 16`, so the
/// result is 0 for a vector already using the full range and -14 for one whose
/// peak is 1. `-0x8000` is folded to `0x7fff` before the maximum is taken, so
/// the peak is never itself an overflowing negation. An all-zero vector gives 0.
///
/// Reference routine: `0x10317520`.
fn norm_exp_absmax(v: &[i16], n: u16) -> i32 {
    let mut m = 0i16;
    if (n as i16) > 0 {
        for &x in &v[..n as usize] {
            let a = if x < 0 {
                if x == i16::MIN {
                    0x7fff
                } else {
                    -x
                }
            } else {
                x
            };
            if m < a {
                m = a;
            }
        }
    }
    let x = (m as i32) << 16;
    if x != 0 {
        -((norm_scan(x) as u32 & 0xffff) as i32)
    } else {
        0
    }
}

/// Block exponent of the largest value in `[from, to)` whose
/// tag matches.
///
/// Walks two parallel arrays; only entries where `tags[i] == tag` are
/// considered, and because the running maximum starts at zero only positive
/// values can win. Returns the negated normalisation shift of that maximum,
/// taken as `max << 16` — so 0 for a peak of `0x4000` or more, down to −14
/// for a peak of 1 — or 0 if nothing qualified. [`peak_exp_unflagged`] is the
/// same measurement over `0..n` selecting on a zero flag.
///
/// Reference routine: `0x10319f80`.
pub(crate) fn norm_exp_max_tagged(vals: &[i16], tags: &[i16], from: i16, to: i16, tag: i16) -> i32 {
    let mut best: u32 = 0;
    if from < to {
        let count = to.wrapping_sub(from) as u16 as usize;
        let span = (from as usize)..(from as usize + count);
        for (&v, &t) in vals[span.clone()].iter().zip(&tags[span]) {
            let scaled = ((v as i32) << 16) as u32;
            if t == tag && (best as i32) < (scaled as i32) {
                best = scaled;
            }
        }
    }
    if best != 0 {
        -((norm_scan(best as i32) as u32 & 0xffff) as i32)
    } else {
        0
    }
}

/// Block exponent of the largest unflagged entry of `vals`.
///
/// Scans the first `n` entries of `vals` for which `flags[i] == 0`, keeps the
/// largest as `vals[i] << 16`, and returns the *negated* normalisation shift
/// of that peak (0 if nothing qualified). A negative return is the exponent
/// the caller then applies to bring the block into range. Because the running
/// maximum starts at 0, negative values never win, so the result is always
/// `-(30 - msb)` of a positive peak.
///
/// Reference routine: `0x10318aa0`.
pub(crate) fn peak_exp_unflagged(vals: &[i16], flags: &[i16], n: i16) -> i32 {
    let mut best: i32 = 0;
    if n > 0 {
        let n = n as usize;
        for (&x, &flag) in vals[..n].iter().zip(&flags[..n]) {
            let v = (x as i32).wrapping_mul(0x10000);
            if flag == 0 && best < v {
                best = v;
            }
        }
    }
    if best == 0 {
        return 0;
    }
    (norm_scan(best) as u16 as i32).wrapping_neg()
}

/// Headroom of `n` interleaved complex points, from the largest squared
/// magnitude `re^2 + im^2`.
///
/// The return is the normalisation shift of that maximum less one, i.e. one
/// bit shy of full scale; it is −1 when the maximum already has bit 30 set.
/// The running maximum starts at `0x1000000` rather than 0, which caps the
/// result at 5 however quiet the block is. The sum of squares wraps, so the
/// one point `(-0x8000, -0x8000)` appears negative and never becomes the
/// maximum.
///
/// Reference routine: `0x1031a520`.
#[inline(always)]
pub(crate) fn cplx_block_exp(x: &[i16], n: i16) -> i32 {
    let mut max = 0x0100_0000i32;
    if n > 0 {
        for p in x[..2 * n as usize].chunks_exact(2) {
            let re = p[0] as i32;
            let im = p[1] as i32;
            let v = re.wrapping_mul(re).wrapping_add(im.wrapping_mul(im));
            max = max.max(v);
        }
    }
    if max == 0 {
        return -1;
    }
    (((norm_clz_or_zero(max) as i16) as u16) as i32) - 1
}

/// Block exponent of `n` 32-bit words: the negated
/// normalisation shift of the largest magnitude, or 0 for an all-zero block.
///
/// `abs(0x80000000)` saturates to `0x7fffffff`. The sign is flipped relative
/// to [`cplx_block_exp`] because callers add this to an exponent rather than
/// using it as a left shift.
///
/// Reference routine: `0x10317650`.
fn i32_block_exp(x: &[i32], n: i16) -> i32 {
    let mut max = 0i32;
    if n > 0 {
        for &v in &x[..n as usize] {
            max = max.max(v.saturating_abs());
        }
    }
    if max == 0 {
        return 0;
    }
    -(((norm_clz_or_zero(max) as i16) as u16) as i32)
}

/// Renormalise a 16-bit vector into `dst` and credit the shift
/// to a running block exponent.
///
/// Takes the vector's block exponent with [`norm_exp_absmax`], copies it out
/// through [`shift_copy16`] scaled by the *negated* exponent (so the peak ends
/// up filling the word), and adds the exponent, which is zero or negative, to
/// `*exp`. Both the shift and the addition are 16-bit and wrap.
///
/// Reference routine: `0x103175d0`.
pub(crate) fn normalise_to_exp(dst: &mut [i16], src: &[i16], n: u16, exp: &mut i16) {
    let e = norm_exp_absmax(src, n) as u16;
    shift_copy16(dst, src, n, e.wrapping_neg() as i16);
    *exp = exp.wrapping_add(e as i16);
}

/// [`normalise_to_exp`] with `dst == src`, which is how the reference calls it.
///
/// [`shift_copy16`] is an element-wise map, so applying the same shift over
/// one buffer is bit-identical to running it from a copy, and saves the copy.
/// The shift is the negated block exponent and so never negative; the
/// right-shift arm below is not reached.
#[inline]
pub(crate) fn normalise_to_exp_inplace(v: &mut [i16], n: u16, exp: &mut i16) {
    let e = norm_exp_absmax(v, n) as u16;
    let sh = e.wrapping_neg() as i16;
    if sh != 0 && (n as i16) > 0 {
        let b = if sh < 0 {
            if sh < -0x1e {
                0x1fu32
            } else {
                (sh.wrapping_neg() as u8) as u32 & 0x1f
            }
        } else {
            0
        };
        for x in v[..n as usize].iter_mut() {
            let w = (*x as i32) << 16;
            let w = if sh < 0 {
                w >> b
            } else {
                w.wrapping_shl(sh as u32 & 0x1f)
            };
            *x = (w >> 16) as i16;
        }
    }
    *exp = exp.wrapping_add(e as i16);
}

/// Normalise a 32-bit block to Q15 words and fold the shift into
/// a running exponent.
///
/// [`i32_block_exp`] gives the block's exponent (already negated, so it is what
/// the caller adds), [`round_block_i32`] shifts every word left by its
/// magnitude with saturation and round-half-up, and `exp` accumulates it. This
/// is the normalise-and-shift step applied to a whole vector rather than one
/// accumulator.
///
/// The block exponent is handed on **zero-extended** from 16 bits, as the
/// reference does; [`round_block_i32`] truncates its exponent difference back
/// to 16 bits, which recovers the sign.
///
/// Reference routine: `0x103173a0`.
pub(crate) fn block_normalise_to_q15(dst: &mut [i16], src: &[i32], n: i16, exp: &mut i16) {
    let be = i32_block_exp(src, n) as i16;
    round_block_i32(dst, (be as u16) as i32, src, 0, n as u16);
    *exp = exp.wrapping_add(be);
}

/// Convert a 32-bit accumulator vector to Q15 words at a
/// common exponent.
///
/// Each word is shifted by `exp_src - exp_dst` with saturation ([`shl_sat`]),
/// rounded with `+ 0x8000` (also saturating) and truncated to its high half.
/// Only the low 16 bits of the exponent difference are used. This is the
/// standard "collapse a block-floating-point accumulator to Q15" step.
///
/// Reference routine: `0x10317480`.
pub(crate) fn round_block_i32(dst: &mut [i16], exp_dst: i32, src: &[i32], exp_src: i32, n: u16) {
    if (n as i16) <= 0 {
        return;
    }
    let sh = (exp_src.wrapping_sub(exp_dst)) as i16;
    let n = n as usize;
    for (d, &x) in dst[..n].iter_mut().zip(&src[..n]) {
        let v = shl_sat(x, sh);
        let s = v.wrapping_add(0x8000);
        let s = if ((s ^ v) & s) < 0 {
            (0x7fff_ffffu32).wrapping_add((v < 0) as u32) as i32
        } else {
            s
        };
        *d = high16(s);
    }
}

/// Rescale a block of words from one block exponent to another.
///
/// `dst[i] = shl_sat(src[i] << 16, e_from - e_to) >> 16`, using the saturating
/// variable shift [`shl_sat`]; [`rebase_block_exp`] is the wrapping
/// counterpart. Only the low 16 bits of the exponent difference are used.
///
/// Reference routine: `0x10317310`.
pub(crate) fn scale_block_exp(dst: &mut [i16], src: &[i16], n: u16, e_from: i32, e_to: i32) {
    if (n as i16) > 0 {
        let s = e_from.wrapping_sub(e_to) as i16;
        let n = n as usize;
        for (d, &x) in dst[..n].iter_mut().zip(&src[..n]) {
            *d = (shl_sat((x as i32) << 16, s) >> 16) as i16;
        }
    }
}

/// Copy `n` words while rebasing them from block exponent
/// `exp_src` to `exp_dst`.
///
/// [`shift_copy16`] with the shift formed as `exp_src - exp_dst` (its low 16
/// bits). A left shift wraps — [`scale_block_exp`] is the saturating
/// counterpart — and equal exponents degenerate to a plain copy.
///
/// Reference routine: `0x103172f0`.
pub(crate) fn rebase_block_exp(dst: &mut [i16], src: &[i16], n: u16, exp_src: i32, exp_dst: i32) {
    shift_copy16(dst, src, n, exp_src.wrapping_sub(exp_dst) as i16);
}

/// Copy `n` words while rescaling each by `2^sh`.
///
/// Each word is promoted to the high half of a 32-bit accumulator, shifted
/// with [`shift32`] (left wrapping, right past −30 becoming a sign fill), and
/// the high half stored. A zero shift is a plain copy. As everywhere in this
/// library the count is read as signed, so a non-positive `n` writes nothing.
///
/// Reference routine: `0x103173e0`.
pub(crate) fn shift_copy16(dst: &mut [i16], src: &[i16], n: u16, sh: i16) {
    // The reference has separate arms for a zero, a negative and a positive
    // shift. They are one expression: `shift32` already turns a deep right
    // shift into a sign fill, and a zero shift leaves the high half equal to
    // the source word, which is the plain copy.
    if (n as i16) <= 0 {
        return;
    }
    let n = n as usize;
    for (d, &x) in dst[..n].iter_mut().zip(&src[..n]) {
        *d = high16(shift32((x as i32) << 16, sh));
    }
}

/// Align an array of 32-bit values to a common block exponent.
///
/// Finds the largest of the `n` exponents `exps` with [`vec_max`], then
/// writes each `src` value shifted by its own exponent minus that maximum
/// ([`shift32`]) to `dst`. The low 16 bits of the return are the maximum
/// exponent; the high 16 bits are the top word of the last shifted value,
/// left there by the reference, which is why the return type is `u32`.
/// [`align_block_exp`] is the 16-bit counterpart.
///
/// `n` must be at least 1: `vec_max` reads element 0 unconditionally.
///
/// Reference routine: `0x1031c8f0`.
pub(crate) fn align_to_max_exp(dst: &mut [i32], src: &[i32], exps: &[i16], n: u16) -> u32 {
    let mx = vec_max(exps, n as i16);
    let mut last = 0i32;
    if (n as i16) > 0 {
        let n = n as usize;
        for ((d, &x), &e) in dst[..n].iter_mut().zip(&src[..n]).zip(&exps[..n]) {
            let v = shift32(x, e.wrapping_sub(mx));
            *d = v;
            last = v;
        }
    }
    ((last as u32) & 0xffff_0000) | (mx as u16 as u32)
}

/// Bring a block-floating vector onto a single shared exponent.
///
/// The largest of the `n` per-element exponents is found with [`vec_max`];
/// every 16-bit mantissa is then shifted by `exps[i] - max` (never a left
/// shift, and a sign fill past −30) and written to `dst`, so all `n` values
/// end up expressed at the common exponent `max`. Returns that exponent,
/// which for `n < 1` is simply `exps[0]`.
///
/// Reference routine: `0x10314530`.
pub(crate) fn align_block_exp(dst: &mut [i16], src: &[i16], exps: &[i16], n: i16) -> i16 {
    let m = vec_max(exps, n);
    if n > 0 {
        let n = n as u16 as usize;
        for ((d, &x), &e) in dst[..n].iter_mut().zip(&src[..n]).zip(&exps[..n]) {
            let v = (x as i32) << 16;
            let sh = e.wrapping_sub(m);
            *d = if sh < 0 {
                if sh < -0x1e {
                    x >> 15
                } else {
                    high16(v >> ((-sh) as u32 & 0x1f))
                }
            } else {
                high16(v.wrapping_shl(sh as u32 & 0x1f))
            };
        }
    }
    m
}

/// Block-exponent aligned saturating add of two 32-bit vectors.
///
/// `dst[i] = sat(shift32(a[i], exp_a - max) + shift32(b[i], exp_b - max))`,
/// where `max = max(exp_a, exp_b)` (so neither shift is to the left), with a
/// 32-bit signed-saturating add. Returns `max`, the common exponent. `n` is
/// read as signed: `n <= 0` returns `max` without touching `dst`.
///
/// Reference routine: `0x1030f820`.
pub(crate) fn block_add_sat(
    dst: &mut [i32],
    a: &[i32],
    b: &[i32],
    exp_a: i16,
    exp_b: i16,
    n: u16,
) -> i16 {
    let max_exp = if exp_a <= exp_b { exp_b } else { exp_a };
    if (n as i16) > 0 {
        let sh_a = exp_a - max_exp;
        let sh_b = exp_b - max_exp;
        let n = n as usize;
        for ((d, &x), &y) in dst[..n].iter_mut().zip(&a[..n]).zip(&b[..n]) {
            let ua = shift32(x, sh_a) as u32;
            let ub = shift32(y, sh_b) as u32;
            let sum = ua.wrapping_add(ub);
            let res = if (((sum ^ ub) & (sum ^ ua)) as i32) < 0 {
                (((ua as i32) < 0) as u32).wrapping_add(0x7fff_ffff)
            } else {
                sum
            };
            *d = res as i32;
        }
    }
    max_exp
}

/// Accumulate one 32-bit vector into another after aligning
/// their block exponents.
///
/// `acc[i] += src[i] << (e_src - e_acc)`, with a negative difference becoming
/// an arithmetic right shift and anything past -30 a full sign fill. The add
/// wraps; there is no saturation here.
///
/// Reference routine: `0x1031b110`.
pub(crate) fn acc_add_shifted(src: &[i32], e_src: i16, acc: &mut [i32], e_acc: i16, n: u16) {
    if (n as i16) > 0 {
        let sh = e_src.wrapping_sub(e_acc);
        let n = n as usize;
        for (a, &x) in acc[..n].iter_mut().zip(&src[..n]) {
            *a = a.wrapping_add(shift32(x, sh));
        }
    }
}

/// Arithmetic mean of `n` words.
///
/// Sums into a 32-bit accumulator (no saturation) and divides by the count with
/// [`div32`], truncating towards zero. `n` is read as signed: a negative count
/// sums nothing and returns 0, and `n == 0` faults in the divide.
///
/// Reference routine: `0x103171d0`.
pub(crate) fn mean_i16(v: &[i16], n: u16) -> i32 {
    let mut acc = 0i32;
    if (n as i16) > 0 {
        for &x in &v[..n as usize] {
            acc = acc.wrapping_add(x as i32);
        }
    }
    div32(acc, n as i16)
}

/// Sum of `n` 16-bit words into a 32-bit accumulator.
///
/// `n` is signed: a non-positive count yields 0. No saturation.
///
/// Reference routine: `0x103172c0`.
pub(crate) fn sum_i16(x: &[i16], n: i16) -> i32 {
    let mut acc = 0i32;
    if n > 0 {
        for &v in &x[..n as usize] {
            acc = acc.wrapping_add(v as i32);
        }
    }
    acc
}

/// Sum a vector over half-step-wide bands spaced one `step` apart.
///
/// `step@step_exp` is brought to a 32-bit value with 16 fractional bits. The
/// first band starts at `0.75·step + 1` and each later one starts a whole
/// step further on; every band covers half a step, so band `k` is the words
/// from `(k + 0.75)·step + 1` up to `(k + 1.25)·step + 1` (positions
/// truncated to integers) — the half of each step centred one word above a
/// multiple of `step`; the other half is skipped. The walk ends when a band would
/// start at or beyond `count/2`, and a band running past `count/2` is cut off
/// there. Each band's words are summed with [`sum_i16`] and the band sums
/// accumulated, wrapping.
///
/// Domain: the scaled step must be positive or the walk never advances;
/// `count/2` must not exceed the vector length.
///
/// Reference routine: `0x10320130`.
pub(crate) fn sum_bands(v: &[i16], step: i16, step_exp: i16, count: i16) -> i32 {
    let half = count >> 1;
    let s = shift32(up16(step), step_exp.wrapping_sub(0xf));
    let mut acc = 0i32;
    let mut pos = s.wrapping_sub(s >> 2).wrapping_add(0x10000);
    while high16(pos) < half {
        let mut nxt = pos.wrapping_add(s >> 1);
        let hi = if half < high16(nxt) {
            half as u16 as u32
        } else {
            ((nxt as u32) >> 16) & 0xffff
        };
        nxt = nxt.wrapping_add(s >> 1);
        let start = high16(pos);
        let cnt = hi.wrapping_sub((pos as u32 >> 16) & 0xffff) as i16;
        acc = acc.wrapping_add(sum_i16(&v[start as usize..], cnt));
        pos = nxt;
    }
    acc
}

/// Maximum of `n` signed 16-bit words.
///
/// The first element is read unconditionally, so `n < 1` still returns `v[0]`
/// rather than a sentinel.
///
/// Reference routine: `0x103174e0`.
pub(crate) fn vec_max(v: &[i16], n: i16) -> i16 {
    let mut m = v[0];
    if n > 1 {
        for &x in &v[1..(n as u16) as usize] {
            if m < x {
                m = x;
            }
        }
    }
    m
}

/// Index of the maximum element in `a[0..n]`.
///
/// The comparison is strictly-greater, so ties keep the earliest index.
/// `a[0]` is read unconditionally and `n <= 1` yields 0.
///
/// Reference routine: `0x10317590`.
pub(crate) fn argmax(a: &[i16], n: i16) -> i16 {
    let mut max = a[0];
    let mut best: i16 = 0;
    for i in 1..n {
        let v = a[i as usize];
        if max < v {
            max = v;
            best = i;
        }
    }
    best
}

/// Index of the largest of `n` 32-bit words.
///
/// Strictly-greater comparison, so ties keep the earliest index. Fewer than
/// two elements gives 0 without reading anything.
///
/// Reference routine: `0x10317360`.
pub(crate) fn argmax_i32(x: &[i32], n: i16) -> i16 {
    let mut best = 0i16;
    if n > 1 {
        let mut cur = x[0];
        for i in 1..n {
            let v = x[i as usize];
            if cur < v {
                cur = v;
                best = i;
            }
        }
    }
    best
}

/// Reciprocal RMS amplitude of a `2n`-word vector, in block floating point:
/// `sqrt(n / sum(x^2))`, the gain that normalises the vector to unit power
/// per point.
///
/// The quotient is never formed in a fixed Q format. The sum of squares comes
/// back from [`dot_norm64`] as a normalised mantissa plus an exponent, `n`
/// itself is normalised to Q30, one extra halving of it guarantees the
/// quotient is a proper fraction, and [`div32_half`] then divides `n` by the
/// sum's mantissa, giving a 16-bit mantissa whose exponent is
/// `(15 − norm(n)) [+1] − exp(sum)`. [`sqrt_norm`] halves that exponent and
/// takes the root, which is written to `out_mant` / `out_exp`.
///
/// The vector length passed to the dot product is `2n`, so `n` counts *pairs*
/// — the buffer is complex and `n` is the number of points.
///
/// A sum whose mantissa is not positive (zero energy) yields `(0, 0)`.
/// Domain: `n > 0` and `vec` at least `2n` words.
///
/// Reference routine: `0x10318720`.
pub(crate) fn inv_rms(out_mant: &mut i16, out_exp: &mut i16, vec: &[i16], n: i16) {
    let mut sum_exp: i16 = 0;
    let sum = dot_norm64(&mut sum_exp, vec, vec, n.wrapping_mul(2) as u16);

    let m = high16(sum);
    if m <= 0 {
        *out_mant = 0;
        *out_exp = 0;
        return;
    }

    let v = up16(n);
    let nrm = norm_clz_or_zero(v) as u16;
    let mut den = ((v as u32) << (nrm as u32 & 0x1f)) as i32;
    let mut exp = (0x0fu32.wrapping_sub(nrm as u32) & 0xffff) as u16;
    if m <= high16(den) {
        den >>= 1;
        exp = exp.wrapping_add(1);
    }

    let q = div32_half(den, m) as i16;
    let mut e = (exp as i16).wrapping_sub(sum_exp);
    let r = sqrt_norm(((q as i32) as u32).wrapping_shl(16) as i32, &mut e);
    *out_mant = high16(r);
    *out_exp = e;
}

/// Squared magnitude of `n` interleaved complex words,
/// doubled: `dst[i] = 2 * (re^2 + im^2)`.
///
/// The doubling renormalises the Q15xQ15 products to Q31. Wraps rather than
/// saturates.
///
/// Reference routine: `0x10317610`.
pub(crate) fn cplx_mag_sq_x2(dst: &mut [i32], src: &[i16], n: i16) {
    if n <= 0 {
        return;
    }
    let n = n as usize;
    for (d, pair) in dst[..n].iter_mut().zip(src[..2 * n].chunks_exact(2)) {
        let re = pair[0] as i32;
        let im = pair[1] as i32;
        *d = re
            .wrapping_mul(re)
            .wrapping_add(im.wrapping_mul(im))
            .wrapping_mul(2);
    }
}

/// Resample a 56-entry envelope onto `n` output points by
/// linear interpolation, returning the summed output.
///
/// The step between outputs is `src_len / n`: both callers pass the source
/// envelope's harmonic count as `src_len`. It is formed as
/// `(0x40000/n) · (p << 9) / 2^11`, where `p` is the low seven bits of
/// `src_len` read as signed, and held with 16
/// fractional bits, so the high word of the running position is the table
/// index `i` and the low word the interpolation fraction; the first output is
/// taken one step in. Each output is `t[i-1]·(1-f) + t[i]·f`, formed in Q31
/// as `2·(t[i]·f + t[i-1]·2^15) - 2·f·t[i-1]` and stored as its high word;
/// the index saturates at `0x37` and an index of exactly zero passes `t[0]`
/// through. The return value is the sum of the Q31 outputs, each shifted down
/// by 6.
///
/// Domain: the position must stay non-negative — the reference zero-extends
/// a negative high word into the table index and reads out of bounds. `n`
/// is read as signed; a non-positive count returns 0, and `n == 0` faults in
/// the divide first.
///
/// Reference routine: `0x10311910`.
pub(crate) fn resample_lerp(out: &mut [i16], n: u16, table: &[i16], src_len: i16) -> i32 {
    let d = div32_half(0x8_0000, n as i16) as i16 as i32;
    let t = ((((src_len as i32) << 0x19) >> 0x10) as i16) as i32;
    let step = d.wrapping_mul(t).wrapping_mul(2) >> 0xc;
    if (n as i16) <= 0 {
        return 0;
    }

    let mut acc = 0i32;
    let mut ph = step;
    for slot in out.iter_mut().take(n as usize) {
        let hi = high16(ph);
        let v = if (0..0x37).contains(&hi) && hi == 0 {
            (table[0] as i32) << 16
        } else {
            let idx = if hi < 0x37 { hi as u16 as usize } else { 0x37 };
            let f = ((ph >> 1) as u32 & 0x7fff) as i32;
            let prod = f.wrapping_mul(table[idx - 1] as i32).wrapping_mul(2);
            let r = if prod == i32::MIN {
                i32::MAX
            } else {
                prod.wrapping_neg()
            };
            r.wrapping_add(
                (table[idx] as i32)
                    .wrapping_mul(f)
                    .wrapping_add((table[idx - 1] as i32) << 0xf)
                    .wrapping_mul(2),
            )
        };
        ph = ph.wrapping_add(step);
        *slot = high16(v);
        acc = acc.wrapping_add(v >> 6);
    }
    acc
}

/// Resample a `m+1`-point curve onto `n+1` points by linear
/// interpolation.
///
/// The step `m/n` is formed once with [`div_norm`] and brought to Q16, then
/// walked as a 32-bit accumulator: its high half indexes the source and bits
/// 1..15 are the interpolation fraction. Each output is
/// `high16(2·(src[i]·(0x8000 - f) + src[i+1]·f))`, i.e. a Q15 crossfade. The
/// endpoints are copied exactly rather than interpolated.
///
/// Domain: `n >= 1`; `n == 0` gives a zero divisor. `src` must hold `m + 1`
/// words: the step is truncated, never rounded up, so for positive `m` the
/// last interior point reads no further than `src[m]`, which the final copy
/// reads anyway.
///
/// Reference routine: `0x10318960`.
#[inline(never)]
pub(crate) fn resample_linear(out: &mut [i16], n: i16, src: &[i16], m: i16) {
    let vn = up16(n);
    let nn = if vn != 0 {
        norm_bsr_or_zero(vn) as u16
    } else {
        0
    };
    let vm = up16(m);
    let nm = norm_bsr_or_zero(vm) as u16;

    let mut e: i16 = 0;
    let q = div_norm(
        vm.wrapping_shl(nm as u32 & 0x1f),
        (nm as i16).wrapping_neg(),
        high16(vn.wrapping_shl(nn as u32 & 0x1f)),
        (nn as i16).wrapping_neg(),
        &mut e,
    );
    let step = shift32(up16(q), e.wrapping_sub(0xf));

    out[0] = src[0];
    if n > 1 {
        let mut acc = step;
        for slot in &mut out[1..n as usize] {
            let idx = high16(acc) as i32;
            let f = ((acc >> 1) as u16 & 0x7fff) as i16 as i32;
            let a = src[idx as usize] as i32;
            let b = src[(idx + 1) as usize] as i32;
            *slot = high16(
                b.wrapping_mul(f)
                    .wrapping_add(a.wrapping_mul(0x8000))
                    .wrapping_mul(2)
                    .wrapping_add(a.wrapping_mul(f).wrapping_mul(-2)),
            );
            acc = acc.wrapping_add(step);
        }
    }
    out[n as usize] = src[m as usize];
}
