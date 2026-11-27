//! The 40-band analysis filter bank: an MDCT-style fold and DCT-IV over 80
//! samples, run twice per half-frame by the front end.
use crate::engine::bfp::div_norm;
use crate::engine::fixed::{high16, norm_scan_or_zero, norm_shift_mant, shift32};
use crate::engine::vector::{normalise_to_exp, snap};

/// The encoder's critically sampled analysis filter bank: a
/// time-domain-aliasing fold followed by an `n`-point DCT-IV, block-floating
/// throughout.
///
/// `x` holds `2n` input samples at block exponent `exp` and is overwritten as
/// working storage. `window` holds the Q15 fold taps, of which the first `n`
/// are read. `tbl` is the 160-entry Q15 cosine table at `0x1037ff40`,
/// `T[m] = round(32767·cos(2π(m + ½)/160))`. The `n` sub-band amplitudes are
/// written to `out` on one common block exponent, which is returned.
///
/// **Stage 1 — fold.** The `2n` input words are renormalised, then folded to
/// `n` values:
///
/// ```text
/// x[i]     = (x[i]·w[i]       - x[n-1-i]·w[n-1-i]) >> 16
/// x[n-1-i] = (x[n+i]·w[n-1-i] + x[2n-1-i]·w[i])    >> 16      i = 0 .. n/2-1
/// ```
///
/// the standard MDCT window-and-fold butterfly. The doubled products are
/// combined in 64 bits and shifted right by 17. The `n` folded words are
/// renormalised again.
///
/// **Stage 2 — DCT-IV.** For each output bin `k`,
///
/// ```text
/// acc(k) = 2·Σ_j  s_a(k)·x[j]·T[a_k + j·(2k+1)]  +  s_d(k)·x[n-1-j]·T[a_k + 120 + j·(2k+1)]
/// ```
///
/// over `j = 0 .. n/2-1`, with `T` indexed modulo 160 and the start phase
/// `a_k = (20 + 41k) mod 160`. The `+120` offset is three quarters of the
/// table's period, which supplies the sine leg. The signs `(s_a, s_d)` rotate
/// with `k mod 4` as `(+,−), (+,+), (−,+), (−,−)`. The sum is exact in 64
/// bits. Each accumulator is normalised with [`norm_shift_mant`], its mantissa
/// multiplied by `1/n` (computed once with [`div_norm`]), and its own exponent
/// recorded.
///
/// **Stage 3 — common exponent.** The largest exponent among the *non-zero*
/// bins is found (strict `<`, so the first maximum is kept), every bin is
/// shifted to it, and the return value is the stage-1 exponent plus one, plus
/// the exponent of `1/n`, plus that maximum. If every bin is zero the routine
/// returns `-0x20` with `out` all zero.
///
/// Domain: `n == 40` and `window`/`x` of 80 words, which is the only size the
/// codec uses; the function asserts it, because stage 2 is driven by index
/// tables built for 40 bins ([`fb40_indices`]). The reference's loop is
/// general for even `n <= 40`.
///
/// Reference routine: `0x1031cb10`.
pub(crate) fn subband_filterbank(
    out: &mut [i16],
    x: &mut [i16],
    exp: i32,
    window: &[i16],
    n: i32,
    tbl: &[i16],
) -> i32 {
    let ns = n as i16;
    let halfn = (ns >> 1) as u16; // n/2 pairs in the fold and in each bin sum
    let mut e = exp as u16 as i16;

    // --- stage 1: renormalise, fold, renormalise ---------------------------
    {
        let mut sbuf = [0i16; 0x102];
        let src = snap(&mut sbuf, &x[..2 * n as usize]);
        normalise_to_exp(x, src, (n as u16).wrapping_mul(2), &mut e);
    }
    if (halfn as i16) > 0 {
        for i in 0..halfn as usize {
            let ni = ns as usize;
            let a = (x[i] as i64) * (window[i] as i64) * 2;
            let b = (x[ni - 1 - i] as i64) * (window[ni - 1 - i] as i64) * 2;
            let lo = ((a - b) >> 17) as i16;
            let c = (window[ni - 1 - i] as i64) * (x[ni + i] as i64) * 2;
            let d = (x[2 * ni - 1 - i] as i64) * (window[i] as i64) * 2;
            let hi = ((c + d) >> 17) as i16;
            x[i] = lo;
            x[ni - 1 - i] = hi;
        }
    }
    {
        let mut sbuf = [0i16; 0x102];
        let src = snap(&mut sbuf, &x[..n as usize]);
        normalise_to_exp(x, src, n as u16, &mut e);
    }

    // --- the 1/n scale factor --------------------------------------------
    let nn = (n as i16) as i32;
    let v = (nn as u32) << 16;
    let sh = norm_scan_or_zero(v as i32) as u16 as u32;
    let mut recip_exp: i16 = 0;
    let recip = div_norm(
        0x4000_0000,
        1,
        (((v << (sh & 0x1f)) as i32) >> 16) as i16,
        (0xfu32.wrapping_sub(sh)) as u16 as i16,
        &mut recip_exp,
    );

    // --- stage 2: DCT-IV --------------------------------------------------
    // The codec only ever runs this at 40 bins. At that size the reference's
    // phase walk through the cosine table depends on nothing but the bin
    // number, so its indices are tabulated (`FB40_ASC` / `FB40_DESC`) and each
    // bin is two 20-tap dot products: one over the ascending input, one over
    // the descending.
    assert_eq!(ns, 0x28, "subband_filterbank: only the 40-bin size exists");
    let mut bin_exp = [0i16; 64];
    let mut ascending = [0i32; 20];
    let mut descending = [0i32; 20];
    for j in 0..20 {
        ascending[j] = x[j] as i32;
        descending[j] = x[39 - j] as i32;
    }
    for bin in 0..40 {
        // An `i16 * i16` product fits `i32` and twenty of them fit `i64`, so
        // the sums are exact; the doubling and the per-bin sign pattern are
        // applied once at the end.
        let mut asc = 0i64;
        let mut desc = 0i64;
        for j in 0..20 {
            asc += (ascending[j] * tbl[FB40_ASC[bin][j] as usize] as i32) as i64;
            desc += (descending[j] * tbl[FB40_DESC[bin][j] as usize] as i32) as i64;
        }
        let acc = 2 * match bin & 3 {
            0 => asc - desc,
            1 => asc + desc,
            2 => desc - asc,
            _ => -(asc + desc),
        };
        let (mant, s) = norm_shift_mant(acc);
        out[bin] = high16((mant as i32).wrapping_mul(recip as i32).wrapping_mul(2));
        bin_exp[bin] = s.wrapping_neg();
    }

    // --- stage 3: bring every bin to the largest live exponent ------------
    let mut max_exp: u32 = 0xffff_ffe0;
    if ns > 0 {
        for i in 0..ns as u16 as usize {
            if out[i] != 0 && (max_exp as i16) < bin_exp[i] {
                max_exp = bin_exp[i] as u16 as u32;
            }
        }
        if (max_exp as i16) > -0x20 {
            for i in 0..ns as u16 as usize {
                let v = (out[i] as i32) << 16;
                let s = bin_exp[i].wrapping_sub(max_exp as u16 as i16);
                out[i] = high16(shift32(v, s));
            }
            return (e as i32)
                .wrapping_add(1)
                .wrapping_add(recip_exp as i32)
                .wrapping_add(max_exp as i32);
        }
    }
    -0x20
}

/// Cosine-table indices for [`subband_filterbank`]'s DCT-IV at 40 bins,
/// `[bin][tap]`: for the ascending-input taps when `desc` is false, for the
/// descending-input taps when it is true.
///
/// The reference steps two alternating phase registers modulo 160, each
/// wrapped by a single conditional subtraction. This runs the same recurrence
/// at compile time, so the table is the reference's own index sequence rather
/// than a closed formula for it.
const fn fb40_indices(desc: bool) -> [[u8; 20]; 40] {
    let mut t = [[0u8; 20]; 40];
    let mut inc: i16 = 0x29;
    let mut k: i16 = 0;
    let mut cur: i16 = 0x14;
    let mut bin = 0usize;
    while k < 0x28 {
        let mut pos = 0i16;
        while pos < 4 {
            let next = if cur + 0x29 > 0x9f {
                cur - 0x77
            } else {
                cur + 0x29
            };
            let step = inc + 2 * pos;
            let mut a = cur;
            let mut j = 0usize;
            while j < 20 {
                let a2 = if a + 0x78 > 0x9f { a - 0x28 } else { a + 0x78 };
                let nxt = if a2 + step > 0x9f {
                    a2 + step - 0xa0
                } else {
                    a2 + step
                };
                assert!(a >= 0 && a < 0xa0 && a2 >= 0 && a2 < 0xa0);
                t[bin][j] = if desc { a2 as u8 } else { a as u8 };
                a = nxt;
                j += 1;
            }
            bin += 1;
            cur = next;
            pos += 1;
        }
        inc += 8;
        k += 4;
    }
    t
}

/// [`fb40_indices`] for the ascending-input taps.
static FB40_ASC: [[u8; 20]; 40] = fb40_indices(false);

/// [`fb40_indices`] for the descending-input taps.
static FB40_DESC: [[u8; 20]; 40] = fb40_indices(true);
