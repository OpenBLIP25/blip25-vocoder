//! Spectral-envelope matching: build a minimum-phase reference spectrum from
//! the smoothed log magnitudes, align it in phase with the measured spectrum,
//! and score the match per band.

use crate::engine::bfp::{div_norm, dot_norm64, sqrt_norm};
use crate::engine::fft::{inverse_real_fft, rfft_forward};
use crate::engine::fixed::{
    acc64, high16, norm64, norm64_align, norm_bsr, norm_bsr_or_zero, read_i32, shift32,
    shift64_masked, shift64_signed, up16,
};
use crate::engine::math::{atan2_bfp, log2_at_q, log2_vector};
use crate::engine::vector::{
    align_block_exp, copy16, fill16, normalise_to_exp, reciprocal_vec, scale_vec, snap,
};

/// Build the frame's minimum-phase reference spectrum, align the
/// measured spectrum to it, score the eight voicing bands, and age the retained
/// band scores.
///
/// This is the encoder's spectral-envelope stage. `power` is the 129-bin
/// magnitude-squared spectrum at exponent `power_exp` (the reference adds
/// `0x1e` to the argument on entry) and `meas` is the same frame's interleaved
/// complex spectrum at `meas_exp` (`+0xf` on entry). What comes out is written
/// into the tracker block `st`.
///
/// **The history shift comes first**, before anything is computed. Five
/// parallel rows are advanced by one frame, oldest slot first so nothing is
/// clobbered:
///
/// | row | slots | meaning |
/// |---|---|---|
/// | `st[0], st[1], st[2]` | 1 word | linear phase offset |
/// | `st[3], st[4], st[5]` | 1 word | (written elsewhere) |
/// | `st[6], st[7], st[8]` | 1 word | (written elsewhere) |
/// | `st[0x0c..], st[0x14..], st[0x1c..]` | 8 words | per-band match scores |
/// | `st[0x24], st[0x25], st[0x26]` | 1 word | the band scores' shared exponent |
///
/// Slot 0 of each row is this frame; slots 1 and 2 are the two previous frames.
///
/// **The reference spectrum is minimum phase.** MBE compares the measured
/// spectrum against what a perfectly periodic excitation through the same
/// spectral envelope would have produced, and that reference has to be
/// *constructed*:
///
/// 1. [`log_spectrum_pairs`] turns the 129 power bins into
///    interleaved log-magnitude pairs.
/// 2. [`minimum_phase_phasor`] takes the 256-point transform of
///    that log spectrum and exponentiates it — the cepstral construction of a
///    minimum-phase signal from its magnitude alone.
/// 3. [`log2_vector`] separately produces the per-bin log
///    magnitudes, which become the analysis **weight**: the smallest non-zero
///    entry sets the normalisation shift `0xf - blockexp((min - 1) << 16)`, and
///    [`reciprocal_vec`] inverts the vector at that shift. So
///    quiet bins are weighted *up*, by the reciprocal of their own magnitude.
/// 4. Both the reference and the measured spectrum are then windowed by that
///    weight ([`window_complex_block`]) and multiplied by the
///    conjugate of themselves shifted one bin ([`cplx_mul_conj_norm`],
///    [`cplx_mul_conj_norm`]) — a one-bin autocorrelation of each spectrum, which is what
///    makes the subsequent comparison insensitive to absolute phase.
///
/// **The weight vector is then reused as the band mask.**
/// [`voiced_band_mask`] overwrites it with the eight-band
/// voiced/unvoiced expansion driven by `amp`/`lvl`, and the first twelve bins
/// are zeroed outright — below roughly 375 Hz nothing contributes to the
/// voicing comparison. [`align_phase_and_score_bands`] then
/// derives the single rotation that best aligns the two, writes the linear
/// phase to `st[0]` and the eight band scores to `st[0x0c..0x14]`, and returns
/// their shared exponent, which lands in `st[0x24]`. The slope constant it
/// carries is `0xae84` at exponent 6.
///
/// **The ageing loop is a per-band min-hold.** It runs only for a frame that
/// looks like a *voiced onset*: `st[1] > 0` (last frame's phase offset
/// positive), `st[0] < 0` (this frame's negative), and the two one-word rows
/// ordered `st[9] >= st[10]`, with `st[6] >= st[7]` breaking the tie. When it
/// runs, every band whose current score is *below* the retained one — compared
/// after both are shifted to the common exponent `max(cur_exp, prev_exp) + 1` —
/// has the retained score replaced by the current one, rescaled to the retained
/// exponent. So the record of each band's best match can only improve within an
/// utterance; it never decays here.
///
/// Domains: `st` at least `0x27` words, `meas` at least `0x102`, `power` at
/// least `0x81`, `amp`/`lvl` 8 each.
///
/// Reference routine: `0x10314070`.
pub(crate) fn spectral_envelope_frame(
    st: &mut [i16],
    meas: &mut [i16],
    meas_exp: i32,
    power: &[i16],
    power_exp: i32,
    amp: &[i16],
    lvl: &[i16],
    lvl_exp: i16,
    cos_tbl: &[i16],
) {
    let power_exp = power_exp.wrapping_add(0x1e);
    let meas_exp = meas_exp.wrapping_add(0xf);

    // -- history shift, oldest slot first -----------------------------------
    st[2] = st[1];
    st[5] = st[4];
    st[8] = st[7];
    let mut row = [0i16; 8];
    row.copy_from_slice(&st[0x14..0x1c]);
    copy16(&mut st[0x1c..], &row, 8);
    st[0x26] = st[0x25];

    st[1] = st[0];
    st[4] = st[3];
    st[7] = st[6];
    let mut row = [0i16; 8];
    row.copy_from_slice(&st[0x0c..0x14]);
    copy16(&mut st[0x14..], &row, 8);
    st[0x25] = st[0x24];

    // -- minimum-phase reference and the analysis weight ---------------------
    let mut phas = [0i16; 0x102];
    let mut win = [0i16; 0x102];
    let mut sbuf = [0i16; 0x102];

    let e = log_spectrum_pairs(&mut phas, power, power_exp, 0x81);
    let e = minimum_phase_phasor(&mut phas, e as u16 as i32, 8, 0x100, cos_tbl);
    let wexp = log2_vector(&mut win, power, power_exp as i16, 0x81);
    let src = snap(&mut sbuf, &phas);
    let ref_exp = window_complex_block(&mut phas, src, e as u16 as i32, &win, wexp as i32, 0x81);

    // The smallest non-zero log magnitude sets the reciprocal's shift.
    let mut min = 0x7fffi16;
    for &v in win[..0x81].iter() {
        if v != 0 && v < min {
            min = v;
        }
    }
    let shift = if min.wrapping_sub(1) == 0 {
        0u16
    } else {
        // `(min - 1) << 16` can never be 0 or -1 here, so the normalisation is
        // the plain `0x1e - bsr` form (SPEC §4.1 does not bite).
        let x = ((min.wrapping_sub(1) as i32) << 16) as u32;
        let mag = if (x as i32) < 0 { !x } else { x };
        let mut i = 31u32;
        while mag >> i == 0 {
            i -= 1;
        }
        (0x0fu16).wrapping_sub((0x1eu32.wrapping_sub(i)) as u16)
    };

    let src = snap(&mut sbuf, &win);
    let win_exp = reciprocal_vec(&mut win, src, wexp as i32, shift as i16, 0x81);

    let src = snap(&mut sbuf, &phas);
    let ref_exp = cplx_mul_conj_norm(&mut phas, src, ref_exp, &src[2..], ref_exp, 0x80);

    // -- the measured spectrum through the same two stages -------------------
    let src = snap(&mut sbuf, &meas[..0x102]);
    let m = window_complex_block(meas, src, meas_exp, &win, win_exp as u16 as i32, 0x81);
    let src = snap(&mut sbuf, &meas[..0x102]);
    let meas_exp2 = cplx_mul_conj_norm(meas, src, m, &src[2..], m, 0x80);

    // -- the weight buffer becomes the band mask -----------------------------
    voiced_band_mask(&mut win, amp, lvl, lvl_exp);
    fill16(&mut win, 0, 0xc);

    let cur_exp = align_phase_and_score_bands(
        &win,
        &phas,
        ref_exp,
        meas,
        meas_exp2,
        0xae84u16 as i16,
        6,
        st,
    );
    st[0x24] = cur_exp as i16;

    // -- per-band min-hold ---------------------------------------------------
    if st[1] > 0 && st[0] < 0 && st[9] >= st[10] && (st[9] != st[10] || st[6] >= st[7]) {
        let prev_exp = st[0x25];
        let top = if (cur_exp as i16) > prev_exp {
            cur_exp as i16 as i32
        } else {
            prev_exp as i32
        };
        // The common exponent both scores are brought to, one above the larger.
        let base = top.wrapping_add(1) as u16 as i32;
        let dc = (cur_exp as i32).wrapping_sub(base);
        let dp = (prev_exp as u16 as i32).wrapping_sub(base);
        let dd = (cur_exp as i32).wrapping_sub(prev_exp as u16 as i32);

        for k in 0..8usize {
            let cur = (st[0x0c + k] as i32) << 16;
            let a = shift32(cur, dc as i16);
            let b = shift32((st[0x14 + k] as i32) << 16, dp as i16);
            if a.wrapping_sub(b) < 0 {
                st[0x14 + k] = (shift32(cur, dd as i16) >> 16) as i16;
            }
        }
    }
}

/// Magnitude-squared spectrum to a log-magnitude complex vector.
///
/// Each 32-bit bin is individually normalised, its mantissa passed to
/// [`log2_at_q`] at Q5 with the exponent `exp - shift`, and the result written
/// as the **real** part of an interleaved (re, im) pair whose imaginary part is
/// zeroed. The output is therefore laid out ready for a complex transform of
/// the log spectrum.
///
/// A bin whose mantissa collapses to zero, or whose exponent falls below
/// `-0x1f`, is floored at `0x8000` (the most negative Q15 value) — the "log of
/// zero" sentinel, not a wrap.
///
/// `n` is signed: a non-positive count writes nothing. Returns a constant 4,
/// which is the block exponent the caller attaches to the Q5 logs.
///
/// Reference routine: `0x10313cb0`.
fn log_spectrum_pairs(dst: &mut [i16], src: &[i16], exp: i32, n: u16) -> u32 {
    if (n as i16) > 0 {
        for i in 0..n as usize {
            let v = read_i32(src, 2 * i);
            let sh = if v == 0 { 0 } else { norm_bsr(v) as u16 };
            let mant = (((v as u32) << (sh as u32 & 0x1f)) as i32 >> 16) as i16;
            let e = exp.wrapping_sub(sh as i32) as i16;
            dst[2 * i] = if mant == 0 || e <= -0x20 {
                0x8000u16 as i16
            } else {
                log2_at_q(mant, e, 5) as i16
            };
            dst[2 * i + 1] = 0;
        }
    }
    4
}

/// Turn a real log-magnitude spectrum into a unit phasor
/// spectrum by cepstral folding: the classic minimum-phase / Hilbert-transform
/// construction, done entirely in fixed point.
///
/// With `n = 0x100` and `half = 0x80` (the only call, from [`spectral_envelope_frame`]):
///
/// 1. **Inverse real FFT** ([`inverse_real_fft`], [`inverse_real_fft`], `log2n = 8`) of
///    the 129-point real log spectrum — this is the *cepstrum*.
/// 2. **Fold to a causal sequence**: halve `c[0]` and `c[half]`, then scale the
///    whole `half + 1` window by `0x70f7` (0.8826 Q15) and renormalise. Halving
///    the two self-conjugate taps is exactly the `2·u[n]` weighting of the
///    discrete Hilbert transform; the `0x70f7` factor is the fixed headroom the
///    subsequent forward transform needs.
/// 3. **Lifter**: zero everything from `half + 1` to `n - 1`, discarding the
///    anticausal half of the cepstrum.
/// 4. **Forward real FFT** ([`rfft_forward`]) — the imaginary
///    part of the result is the minimum-phase phase spectrum.
/// 5. **Phase → phasor** ([`cos_pairs`]): each odd word (the
///    phase) is replaced by the interleaved pair `(cos φ, sin φ)` read from the
///    512-entry table at `0x1037f978`.
///
/// `buf` therefore leaves as `half` interleaved unit `(cos, sin)` pairs — the
/// phase reference the encoder's spectral matcher uses to make a
/// magnitude-only spectrum comparable to a complex one.
///
/// The exponent bookkeeping is done in a 32-bit slot of which only the low 16
/// bits are written by the callees, so a `-2` that borrows leaves `0xffff` in
/// the high half; that word is what the forward transform receives, and it is
/// reproduced here rather than cleaned up.
///
/// Returns 0 unconditionally (the reference's `return 0`).
///
/// Reference routine: `0x10313db0`.
fn minimum_phase_phasor(buf: &mut [i16], exp_in: i32, log2n: i32, n: i16, cos_tbl: &[i16]) -> i32 {
    let half = ((n / 2) as u16) as i16; // (short)n / 2, kept as a 16-bit index
    let keep = (half as u16).wrapping_add(1); // half + 1 words survive the lifter

    let r = inverse_real_fft(buf, exp_in, log2n, 1);
    buf[0] >>= 1;
    let mut e32: u32 = r as u32 & 0xffff;
    buf[half as usize] >>= 1;

    let mut sbuf = [0i16; 0x102];
    let src = snap(&mut sbuf, &buf[..keep as usize]);
    scale_vec(buf, src, keep as i16, 0x70f7);

    e32 = e32.wrapping_sub(2);
    let mut e16 = e32 as u16 as i16;
    let src = snap(&mut sbuf, &buf[..keep as usize]);
    normalise_to_exp(buf, src, keep, &mut e16);
    e32 = (e32 & 0xffff_0000) | (e16 as u16 as u32);

    fill16(
        &mut buf[keep as i16 as usize..],
        0,
        (n as i32).wrapping_sub(keep as i32) as i16,
    );

    let f = rfft_forward(buf, e32 as i32, log2n as i16, 1) as u16 as i16;
    let mut pbuf = [0i16; 0x102];
    let phase = snap(&mut pbuf, &buf[1..1 + 2 * half as usize]);
    cos_pairs(buf, phase, f, half as u16, cos_tbl);
    0
}

/// Generate interpolated cosine pairs from a source spectrum.
///
/// For each of `n` input words, block-shifts it (masking to a Q-window via
/// `exp`), then produces two cosine-table samples 90° apart (`+0x1800000` in
/// phase) written as consecutive output pairs. Uses the 512-entry table at
/// `0x1037f978`. `src`/`out` must hold `2*n` words each.
///
/// Reference routine: `0x10314380`.
fn cos_pairs(out: &mut [i16], src: &[i16], exp: i16, n: u16, table: &[i16]) {
    let (win, mask): (i16, u32) = if exp < 0 {
        (0, 0x7fff_ffff)
    } else if exp != 0 {
        (
            exp,
            (1u32 << ((0x1f - (exp as i8 as i32)) as u32 & 0x1f)).wrapping_sub(1),
        )
    } else {
        (0, 0x7fff_ffff)
    };

    if (n as i16) > 0 {
        let sh = exp - win;
        let mut oi = 0usize;
        let mut si = 0usize;
        for _ in 0..n {
            let x = (src[si] as i32) << 16;
            let frac = (shift32(x, sh) as u32) & mask;

            let s3: i16 = if win < 0 {
                if win < -0x1e {
                    ((frac as i32) >> 0x1f) as i16
                } else {
                    (((frac as i32) >> ((-(win as i32)) as u32 & 0x1f)) as u32 >> 16) as i16
                }
            } else {
                (frac.wrapping_shl(win as u32 & 0x1f) >> 16) as i16
            };

            let mut u2 = ((s3 as i32) << 16) >> 6;
            let mag0 = if u2 < 0 {
                if (u2 as u32) == 0x8000_0000 {
                    0x7fff_ffff
                } else {
                    (u2 as u32).wrapping_neg()
                }
            } else {
                u2 as u32
            };
            let idx0 = (mag0 >> 16) as i16 as usize;
            let idx1 = ((((mag0 as i32) >> 16) as u32 & 0xffff).wrapping_add(1) & 0x1ff) as usize;
            out[oi] = ((table[idx0] as i32 * (0x10000 - (mag0 & 0xffff) as i32)
                + table[idx1] as i32 * (mag0 & 0xffff) as i32)
                >> 16) as i16;

            u2 = u2.wrapping_add(0x1800000);
            let mag1 = if u2 < 0 {
                if (u2 as u32) == 0x8000_0000 {
                    0x7fff_ffff
                } else {
                    (u2 as u32).wrapping_neg()
                }
            } else {
                u2 as u32
            };
            let idx2 = (((mag1 as i32) >> 16) as u32 & 0x1ff) as usize;
            out[oi + 1] = ((table[idx2] as i32 * (0x10000 - (mag1 & 0xffff) as i32)
                + table[(idx2 + 1) & 0x1ff] as i32 * (mag1 & 0xffff) as i32)
                >> 16) as i16;

            oi += 2;
            si += 2;
        }
    }
}

/// Multiply an interleaved (re, im) vector by a real window and
/// renormalise the block.
///
/// `src` holds `n` complex pairs; `win[i]` scales pair `i`'s real and imaginary
/// parts alike, as `hi16(x · w · 2)` — the standard Q15×Q15 product of
/// SPEC §4. The result is written to `dst` and then renormalised in place by
/// [`normalise_to_exp`] over `2·n` words, so the whole complex
/// block shares one exponent.
///
/// The incoming exponent is `(exp + exp_add) & 0xffff`; the return value is
/// that exponent after the renormalisation credit. The reference returns it in
/// `ax` only, leaving the high half of `eax` as whatever the callee left, so
/// only 16 bits are meaningful.
///
/// `n` is signed: a non-positive count skips the windowing but still
/// renormalises (over a count of `2n`, which is also non-positive, so nothing
/// moves and the exponent gains the empty-vector shift).
///
/// Reference routine: `0x10313ad0`.
fn window_complex_block(
    dst: &mut [i16],
    src: &[i16],
    exp: i32,
    win: &[i16],
    exp_add: i32,
    n: u16,
) -> i16 {
    let mut e = (exp_add.wrapping_add(exp) as u32 & 0xffff) as u16 as i16;

    if (n as i16) > 0 {
        for i in 0..n as usize {
            let w = win[i] as i32;
            dst[2 * i] = high16((src[2 * i] as i32).wrapping_mul(w).wrapping_mul(2));
            dst[2 * i + 1] = high16((src[2 * i + 1] as i32).wrapping_mul(w).wrapping_mul(2));
        }
    }

    // The reference normalises in place (dst and src are the same pointer).
    let mut sbuf = [0i16; 0x104];
    let scratch = snap(&mut sbuf, &dst[..2 * n as usize]);
    normalise_to_exp(dst, scratch, n.wrapping_mul(2), &mut e);
    e
}

/// Multiply one interleaved complex vector by the conjugate of
/// another, then renormalise the result to a block exponent.
///
/// For each of `n` bins, with `a = (re, im)` and `b = (re, im)` read as
/// consecutive Q15 word pairs:
///
/// ```text
/// dst.re = (a.re·b.re + a.im·b.im) >> 16
/// dst.im = (a.im·b.re - a.re·b.im) >> 16
/// ```
///
/// which is `a · conj(b)` — the cross-spectrum whose phase is the phase
/// difference between the two vectors. **The products are not doubled** before
/// the `>> 16` (contrast SPEC §4.1's usual `a·b·2 >> 16`), so the result is one
/// bit down from Q15; the exponent seeded below accounts for that with its
/// `+ 1`.
///
/// The block exponent starts at `exp_a + exp_b + 1` and [`normalise_to_exp`]
/// ([`normalise_to_exp`]) then rescales all `2n` words to fill the register and adds
/// its own shift. The final exponent is returned.
///
/// A non-positive `n` skips the multiply loop entirely but **still**
/// renormalises `2n` words — which for `n <= 0` is a no-op inside the callee —
/// and returns `exp_a + exp_b + 1` unchanged.
///
/// Reference routine: `0x10313b60`.
fn cplx_mul_conj_norm(
    dst: &mut [i16],
    a: &[i16],
    exp_a: i16,
    b: &[i16],
    exp_b: i16,
    n: i16,
) -> i16 {
    let mut exp = exp_b.wrapping_add(1).wrapping_add(exp_a);

    if n > 0 {
        for i in 0..(n as u16 as usize) {
            let b_re = b[2 * i] as i32;
            let b_im = b[2 * i + 1] as i32;
            let a_re = a[2 * i] as i32;
            let a_im = a[2 * i + 1] as i32;
            let re = a_re
                .wrapping_mul(b_re)
                .wrapping_add(a_im.wrapping_mul(b_im))
                >> 16;
            let im = a_im
                .wrapping_mul(b_re)
                .wrapping_sub(a_re.wrapping_mul(b_im))
                >> 16;
            dst[2 * i] = re as i16;
            dst[2 * i + 1] = im as i16;
        }
    }

    let count = (n as u16).wrapping_mul(2);
    let mut sbuf = [0i16; 0x102];
    let src = snap(&mut sbuf, &dst[..count as usize]);
    normalise_to_exp(dst, src, count, &mut exp);
    exp
}

/// Expand eight band voicing decisions into a 128-bin mask.
///
/// Band `k` is voiced (`0x4000`) when its amplitude `amp[k]` reaches `0x1999`
/// (0.2) *and* its level `lvl[k]` is representable at exponent `exp` — the
/// `exp - norm < -0x2a` test rejects a band more than 42 binary points below
/// scale, and a `lvl[k]` of 0 or -1 rejects outright (for -1 the normalisation
/// shift is the degenerate 31, which shifts the value to zero).
///
/// Bin boundaries are 0, 13, 29, 45, 61, 77, 93, 109, 128: the first band is 13
/// bins wide, the middle six are 16, and the last runs to the end of the
/// 128-bin half-spectrum.
///
/// Reference routine: `0x103145a0`.
fn voiced_band_mask(dst: &mut [i16], amp: &[i16], lvl: &[i16], exp: i16) {
    let mut lo: u32 = 0;
    let mut hi: u32 = 0xd;
    for k in 0..8usize {
        if k == 7 {
            hi = 0x80;
        }
        let v = up16(lvl[k]);
        let n = norm_bsr_or_zero(v) as i16;
        let silent =
            v.wrapping_shl(n as u32 & 0x1f) == 0 || exp.wrapping_sub(n) < -0x2a || amp[k] < 0x1999;
        let word = if silent { 0 } else { 0x4000 };
        fill16(
            &mut dst[(lo as i16) as usize..],
            word,
            hi.wrapping_sub(lo) as i16,
        );
        lo = hi & 0xffff;
        hi = hi.wrapping_add(0x10);
    }
}

/// Align the measured spectrum to the reference in phase, then
/// score the eight bands.
///
/// The MBE voicing decision compares a synthetic reference spectrum against the
/// measured one. That comparison is meaningless if the two are offset in phase,
/// so this derives the single complex rotation that best aligns them and
/// applies it before scoring.
///
/// 1. [`complex_correlate`] accumulates the windowed
///    cross-spectrum `Σ ref·conj(meas)` over 127 bins, returning it as a
///    complex `(re, im)` pair at one shared exponent.
/// 2. [`atan2_bfp`] turns that pair into an angle. Scaled by
///    `slope` and shifted by `slope_exp - 7`, it is written to `out[0]`: the
///    **linear phase term**, i.e. the sub-sample time offset between the two
///    spectra.
/// 3. The same pair, clamped to symmetric Q15 (`-0x7fff`), is then
///    normalised to unit magnitude: `|z|²` is accumulated in 64 bits,
///    normalised ([`norm64`]), square-rooted ([`sqrt_norm`],
///    [`sqrt_norm`]), and `0.5 / |z|` obtained by [`div_norm`].
///    Scaling both components by that gives the unit phasor. A non-positive
///    `|z|²` leaves the pair unscaled at exponent 0.
/// 4. [`rotate_spectrum_by_phasor`] rotates all 127 measured
///    bins by it, and [`band_spectral_match`] writes the eight
///    per-band error/energy ratios into `out`.
///
/// So `out[0]` carries the linear phase and `out[0x0c..0x14]` the band scores —
/// two different products of the same correlation.
///
/// Note that the reference reads the *third* word of `complex_correlate`'s
/// two-word output when assembling `atan2`'s first argument. That word is
/// uninitialised stack, but it lands only in the high half of a value whose
/// low half is all `atan2_bfp` uses, so it is not load-bearing.
///
/// Reference routine: `0x10313ec0`.
fn align_phase_and_score_bands(
    win: &[i16],
    meas: &[i16],
    meas_exp: i16,
    reference: &mut [i16],
    ref_exp: i16,
    slope: i16,
    slope_exp: i16,
    out: &mut [i16],
) -> u16 {
    let mut z = [0i16; 2];
    let corr_exp = complex_correlate(&mut z, win, meas, meas_exp, reference, ref_exp, 0x7f) as u16;

    let mut ang_exp = 0i16;
    let ang = atan2_bfp(z[1], corr_exp as i16, z[0], corr_exp as i16, &mut ang_exp);

    let scaled = (ang as i16 as i32)
        .wrapping_mul(slope as i32)
        .wrapping_mul(2);
    let sh = ang_exp.wrapping_add(slope_exp).wrapping_sub(7);
    out[0] = if sh < 0 {
        if sh < -0x1e {
            (scaled >> 31) as i16
        } else {
            high16(scaled >> (sh.wrapping_neg() as u16 as u32 & 0x1f))
        }
    } else {
        high16(((scaled as u32) << (sh as u16 as u32 & 0x1f)) as i32)
    };

    if z[0] < -0x7ffe {
        z[0] = -0x7fff;
    }
    if z[1] < -0x7ffe {
        z[1] = -0x7fff;
    }

    let x = z[0] as i32;
    let y = z[1] as i32;
    let acc = (y.wrapping_mul(y).wrapping_mul(2) as i64)
        .wrapping_add(x.wrapping_mul(x).wrapping_mul(2) as i64);
    let n = norm64(acc as u32, (acc >> 32) as u32) as u16;
    let shifted = shift64_masked(acc, n as i16) as i32;

    let phasor_exp = if shifted < 1 {
        0u32
    } else {
        let mut e = (corr_exp.wrapping_mul(2).wrapping_sub(n)) as i16;
        let root = sqrt_norm(shifted, &mut e);
        let mut de = 0i16;
        let inv = div_norm(0x4000_0000, 1, high16(root), e, &mut de);
        z[0] = high16((inv as i32).wrapping_mul(x).wrapping_mul(2));
        z[1] = high16((inv as i32).wrapping_mul(y).wrapping_mul(2));
        corr_exp.wrapping_add(de as u16) as u32
    };

    let rot = rotate_spectrum_by_phasor(reference, &z, phasor_exp as i32, ref_exp as i32, 0x7f);
    band_spectral_match(meas, meas_exp, reference, rot as i16, out)
}

/// Windowed complex correlation of two interleaved spectra.
///
/// `a` and `b` hold `n` interleaved `(re, im)` pairs and `w` a real window.
/// The window is applied to `a` first — `(a·w) << 2 >> 16`, truncated back to
/// 16 bits — and the product with `b` is then accumulated in **two 64-bit**
/// accumulators, one for `re·re + im·im` and one for `re·im − im·re`. Each
/// individual product is formed as a *wrapping 32-bit* `x·y·2` and only then
/// sign-extended to 64 bits, so a product that overflows `i32` wraps rather
/// than widening.
///
/// Each accumulator is normalised by [`norm64`], its exponent set to
/// `exp_a − shift + exp_b`, and both are then brought to the larger of the two
/// exponents. `out[0]` and `out[1]` receive the high words.
///
/// The return value's low half is the shared exponent; the high half is the
/// sign fill of `out[1]`, which is why it is returned as `u32`.
///
/// Reference routine: `0x10314660`.
fn complex_correlate(
    out: &mut [i16],
    w: &[i16],
    a: &[i16],
    exp_a: i16,
    b: &[i16],
    exp_b: i16,
    n: u16,
) -> u32 {
    let mut acc1: i64 = 0;
    let mut acc2: i64 = 0;

    if (n as i16) > 0 {
        for i in 0..n as usize {
            let (ar, ai) = (a[2 * i], a[2 * i + 1]);
            let (br, bi) = (b[2 * i], b[2 * i + 1]);
            let wi = w[i] as i32;

            let x = ((((ar as i32).wrapping_mul(wi)) << 2) >> 16) as i16 as i32;
            let y = ((((ai as i32).wrapping_mul(wi)) << 2) >> 16) as i16 as i32;

            let t1 = (bi as i32).wrapping_mul(y).wrapping_mul(2);
            let t2 = (br as i32).wrapping_mul(x).wrapping_mul(2);
            acc1 = acc1.wrapping_add((t1 as i64).wrapping_add(t2 as i64));

            let u1 = (br as i32).wrapping_mul(y).wrapping_mul(2);
            let u2 = (bi as i32).wrapping_mul(x).wrapping_mul(2);
            acc2 = acc2.wrapping_add((u1 as i64).wrapping_sub(u2 as i64));
        }
    }

    let s1 = norm64(acc1 as u32, (acc1 >> 32) as u32) as i16;
    let sh1 = shift64_signed(acc1, s1);
    let e1 = (exp_a as i32)
        .wrapping_sub(s1 as u16 as i32)
        .wrapping_add(exp_b as i32) as i16;

    let s2 = norm64(acc2 as u32, (acc2 >> 32) as u32) as i16;
    let sh2 = shift64_signed(acc2, s2);
    let e2 = (exp_a as i32)
        .wrapping_sub(s2 as u16 as i32)
        .wrapping_add(exp_b as i32) as i16;

    let mx = if e1 > e2 { e1 } else { e2 };
    let r1 = shift64_signed(sh1, e1.wrapping_sub(mx));
    let r2 = shift64_signed(sh2, e2.wrapping_sub(mx));

    out[0] = ((r1 as i32) >> 16) as i16;
    out[1] = ((r2 as i32) >> 16) as i16;
    ((((r2 as i32) >> 16) as u32) & 0xffff_0000) | (mx as u16 as u32)
}

/// Multiply an interleaved complex spectrum by one fixed
/// complex phasor, then renormalise it.
///
/// `buf` holds `n` interleaved `(re, im)` `i16` pairs at block exponent
/// `spec_exp`; `phasor` is a single `(re, im)` pair at exponent `phasor_exp`.
/// Each bin becomes
///
/// ```text
/// re' = (pr·re - pi·im) >> 16
/// im' = (re·pi + pr·im) >> 16
/// ```
///
/// Note the `>> 16`, not the usual doubled `>> 15`: the products are *not*
/// renormalised, which is why the output exponent gains the extra `+1` in
/// `spec_exp + phasor_exp + 1`. The whole `2n` words are then block-normalised
/// by [`normalise_to_exp`] and the final exponent returned.
///
/// The reference takes separate source and destination pointers but its only
/// caller ([`align_phase_and_score_bands`]) passes the same buffer for both, and the loop reads
/// each pair before writing it, so the in-place form here is exact.
///
/// In the encoder this applies the frame's global phase correction — the
/// phasor is built by [`align_phase_and_score_bands`] from an `atan2` of the accumulated
/// cross-spectrum — to the whole analysis spectrum before the band matcher
/// ([`band_spectral_match`]) scores it.
///
/// Reference routine: `0x103138e0`.
fn rotate_spectrum_by_phasor(
    buf: &mut [i16],
    phasor: &[i16],
    phasor_exp: i32,
    spec_exp: i32,
    n: i16,
) -> u16 {
    let mut exp = spec_exp.wrapping_add(phasor_exp).wrapping_add(1) as u16 as i16;
    let pr = phasor[0] as i32;
    let pi = phasor[1] as i32;
    if n > 0 {
        for i in 0..(n as u16 as usize) {
            let re = buf[2 * i] as i32;
            let im = buf[2 * i + 1] as i32;
            let a = pr.wrapping_mul(re).wrapping_sub(pi.wrapping_mul(im));
            let b = re.wrapping_mul(pi).wrapping_add(pr.wrapping_mul(im));
            buf[2 * i] = high16(a);
            buf[2 * i + 1] = high16(b);
        }
    }
    let count = (n as u16).wrapping_mul(2) as usize;
    let mut sbuf = [0i16; 0x102];
    let src = snap(&mut sbuf, &buf[..count]);
    normalise_to_exp(buf, src, count as u16, &mut exp);
    exp as u16
}

/// Per-band match between a reference spectrum and the measured
/// one.
///
/// Both spectra are complex, stored as interleaved `(re, im)` `i16` pairs, so
/// one bin is four bytes. The half-spectrum is cut into eight bands at bins
/// `0, 13, 29, 45, 61, 77, 93, 109, 127` — the first is 13 bins wide, the next
/// six 16 bins, and the last runs to bin 127. Per band:
///
/// * [`sq_diff_norm`] gives `Σ|ref − meas|²` as a block-floating value — the
///   match error;
/// * [`dot_norm64`] over the same `2·bins` words gives `Σ|meas|²` — the band
///   energy — whose exponent is offset by `2·meas_exp` because the dot product
///   squares the mantissas.
///
/// The eight errors and the eight energies are each brought onto one shared
/// exponent by [`align_block_exp`]. A three-tap moving sum (band `i−1`, `i`,
/// `i+1`, truncated at the ends) is then taken over both, and the ratio
/// `error / energy` is written to `out[0x0c + i]` with its own exponent; a band
/// whose smoothed energy normalises to zero yields `0x4000 @ 2^1` instead of
/// dividing. Those eight ratios are finally aligned onto one exponent, which is
/// the return value, and the energy exponent is left in `out[9]`.
///
/// The smoothing is what makes this a *voicing* measurement rather than a bare
/// residual: a band is judged against its neighbours, so a single mismatched
/// bin cannot declare a band unvoiced on its own.
///
/// Reference routine: `0x103136e0`.
fn band_spectral_match(
    meas: &[i16],
    meas_exp: i16,
    reference: &[i16],
    ref_exp: i16,
    out: &mut [i16],
) -> u16 {
    let mut err = [0i16; 8];
    let mut err_exp = [0i16; 8];
    let mut energy = [0i16; 8];
    let mut energy_exp = [0i16; 8];

    let mut lo: u32 = 0;
    let mut hi: u32 = 0xd;
    for i in 0..8usize {
        if i == 7 {
            hi = 0x7f;
        }
        let base = ((lo as i16) as i32 * 4) as usize; // byte offset
        let word = base / 2;
        let n = hi.wrapping_sub(lo) as i16;

        err[i] = sq_diff_norm(
            &mut err_exp[i],
            &reference[word..],
            ref_exp,
            &meas[word..],
            meas_exp,
            n,
        );

        let mut e: i16 = 0;
        let d = dot_norm64(
            &mut e,
            &meas[word..],
            &meas[word..],
            (n as u16).wrapping_mul(2),
        );
        energy_exp[i] = e.wrapping_add(meas_exp.wrapping_mul(2));
        energy[i] = high16(d);

        lo = hi & 0xffff;
        hi = hi.wrapping_add(0x10);
    }

    let src = err;
    let ec = align_block_exp(&mut err, &src, &err_exp, 8) as u16;
    let src = energy;
    let en = align_block_exp(&mut energy, &src, &energy_exp, 8) as u16;
    let (err_aligned, energy_aligned) = (err, energy);

    let mut ratio_exp = [0i16; 8];
    for i in 0..8usize {
        let mut se = err_aligned[i] as i32;
        let mut sn = energy_aligned[i] as i32;
        if i > 0 {
            se = se.wrapping_add(err_aligned[i - 1] as i32);
            sn = sn.wrapping_add(energy_aligned[i - 1] as i32);
        }
        if i < 7 {
            se = se.wrapping_add(err_aligned[i + 1] as i32);
            sn = sn.wrapping_add(energy_aligned[i + 1] as i32);
        }
        let ne = (norm_bsr_or_zero(se) as i16) as u16;
        let nn = (norm_bsr_or_zero(sn) as i16) as u16;
        let den = sn.wrapping_shl(nn as u32 & 0x1f);
        if den == 0 {
            out[0x0c + i] = 0x4000;
            ratio_exp[i] = 1;
        } else {
            let mut e: i16 = 0;
            out[0x0c + i] = div_norm(
                se.wrapping_shl(ne as u32 & 0x1f),
                ec.wrapping_sub(ne) as i16,
                high16(den),
                en.wrapping_sub(nn) as i16,
                &mut e,
            );
            ratio_exp[i] = e;
        }
    }

    let mut ratios = [0i16; 8];
    ratios.copy_from_slice(&out[0x0c..0x14]);
    let src = ratios;
    let r = align_block_exp(&mut ratios, &src, &ratio_exp, 8) as u16;
    out[0x0c..0x14].copy_from_slice(&ratios);
    out[9] = en as i16;
    r
}

/// Summed squared difference of two block-floating vectors.
///
/// The operand with the larger exponent is halved and the other is aligned to
/// one bit below it (`e_lo - e_hi - 1`), so the difference cannot overflow; the
/// squares are accumulated in 64 bits, normalised, and returned as a mantissa
/// with `*exp_out = 2·e_hi + 2 - shift`. The doubled exponent is because the
/// value is a *square*.
///
/// `n` counts complex points — the loop runs `2n` times. The operands are
/// swapped internally so the caller's order does not matter.
///
/// Reference routine: `0x103139a0`.
fn sq_diff_norm(exp_out: &mut i16, x: &[i16], x_exp: i16, y: &[i16], y_exp: i16, n: i16) -> i16 {
    let (a, b, e_lo, e_hi) = if x_exp < y_exp {
        (y, x, x_exp, y_exp)
    } else {
        (x, y, y_exp, x_exp)
    };

    let (mut lo, mut hi) = (0u32, 0i32);
    let cnt = (n as i32).wrapping_mul(2);
    if cnt > 0 {
        let sh = e_lo.wrapping_sub(e_hi).wrapping_sub(1);
        for i in 0..cnt as usize {
            let bv = shift32((b[i] as i32) << 16, sh);
            let d = high16((((a[i] as i32) << 16) >> 1).wrapping_sub(bv)) as i32;
            acc64(&mut lo, &mut hi, d.wrapping_mul(d).wrapping_mul(2) as u32);
        }
    }
    let (s, low) = norm64_align(lo, hi as u32);
    *exp_out = ((e_hi as i32) * 2 + 2 - s as i32) as i16;
    high16(low)
}
