//! Spectral-envelope matching: build a minimum-phase reference spectrum from
//! the half-frame's power spectrum, align the measured spectrum with it in
//! phase, and score the match per band.

use crate::engine::bfp::{div_norm, dot_norm64, sqrt_norm};
use crate::engine::fft::{inverse_real_fft, rfft_forward};
use crate::engine::fixed::{
    acc64, high16, norm64, norm64_align, norm_bsr, norm_bsr_or_zero, read_i32, shift32,
    shift64_masked, shift64_signed, up16,
};
use crate::engine::math::{atan2_bfp, fourth_root_vector, log2_at_q};
use crate::engine::vector::{
    align_block_exp, fill16, normalise_to_exp, reciprocal_vec, scale_vec, snap,
};

/// Word offsets inside the spectral-envelope tracker (`S_ENVELOPE`, state
/// `+0x6f8`), which [`spectral_envelope_frame`] is handed as `st`. Each doc
/// gives the byte offset from the start of the tracker. Every history here is
/// three half-frames deep, newest first.
mod env {
    /// Byte `+0x00` — the linear phase offset history.
    pub const PHASE: usize = 0x00;
    /// Byte `+0x12` — the shared exponent of this half-frame's band energies.
    pub const ENERGY_EXP: usize = 0x12 / 2;
    /// Byte `+0x18` — the band match scores: three rows of
    /// [`BAND_MATCH_ROW`] error-to-energy ratios.
    pub const BAND_MATCH: usize = 0x18 / 2;
    /// Words per [`BAND_MATCH`] row: one per band.
    pub const BAND_MATCH_ROW: usize = 8;
    /// Byte `+0x48` — the block exponent of each [`BAND_MATCH`] row.
    pub const BAND_MATCH_EXP: usize = 0x48 / 2;
}

/// Bin boundaries of the eight bands [`unvoiced_band_mask`] fills: the first
/// band is 13 bins wide, the middle six are 16, and the last runs to the end
/// of the 128-bin half-spectrum.
const MASK_BAND_EDGES: [usize; 9] = [0, 13, 29, 45, 61, 77, 93, 109, 128];

/// Bin boundaries of the eight bands [`band_spectral_match`] scores: as
/// [`MASK_BAND_EDGES`], but the last band stops at bin 127.
const MATCH_BAND_EDGES: [usize; 9] = [0, 13, 29, 45, 61, 77, 93, 109, 127];

/// Build the frame's minimum-phase reference spectrum, align the measured
/// spectrum with it, score the eight bands, and age the retained scores.
///
/// `power` is the 129-bin magnitude-squared spectrum (`i32` bins as word
/// pairs) at exponent `power_exp + 0x1e`, and `meas` the same half-frame's
/// interleaved complex spectrum at `meas_exp + 0xf`; `meas` is overwritten.
/// `measure`, `lvl` and `lvl_exp` drive the band mask, and `cos_tbl` is the
/// 512-entry cosine table. The results go into the tracker block `st`.
///
/// The front end calls this on every half-frame, so "previous" below means
/// the previous half-frame.
///
/// **The history shift comes first.** Five rows, each three deep, are
/// advanced by one place:
///
/// | row | width | contents |
/// |---|---|---|
/// | [`env::PHASE`] | 1 word | linear phase offset |
/// | `st[3], st[4], st[5]` | 1 word | never written in this port: stays zero |
/// | `st[6], st[7], st[8]` | 1 word | never written in this port: stays zero |
/// | [`env::BAND_MATCH`] | 8 words | per-band match scores |
/// | [`env::BAND_MATCH_EXP`] | 1 word | the band scores' shared exponent |
///
/// Slot 0 of each row is this half-frame; slots 1 and 2 are the two before
/// it.
///
/// **The reference spectrum** is what the power spectrum's envelope implies
/// if the signal were minimum phase:
///
/// 1. [`log_spectrum_pairs`] turns the 129 power bins into interleaved
///    log-magnitude pairs.
/// 2. [`minimum_phase_phasor`] converts that log spectrum into unit phasors
///    carrying the minimum-phase phase — the cepstral construction.
/// 3. [`fourth_root_vector`] separately produces the per-bin fourth roots of
///    the power spectrum (the square roots of the magnitudes) on one block
///    exponent, and [`window_complex_block`] scales the phasors by them. That
///    product is the reference.
/// 4. The same root vector is then inverted by [`reciprocal_vec`], at a shift
///    set by its smallest non-zero entry `min`: 0 when `min == 1`, otherwise
///    `0xf` minus the normalisation shift of `(min - 1) << 16`. The measured
///    spectrum is scaled by these reciprocals, which leaves it with the same
///    square-root magnitudes as the reference.
/// 5. Each of the two spectra is multiplied by the conjugate of itself
///    shifted one bin ([`cplx_mul_conj_norm`], 128 bins), which makes the
///    comparison that follows insensitive to absolute phase.
///
/// **The weight buffer is then reused as the band mask.**
/// [`unvoiced_band_mask`] overwrites it with `0x4000` for each band that is
/// not voiced and has energy, 0 for the others, from `measure`/`lvl`, and its
/// first twelve bins are zeroed outright, so nothing below about 375 Hz
/// contributes. [`align_phase_and_score_bands`] then
/// derives the rotation that best aligns the two spectra, writes the linear
/// phase to slot 0 of [`env::PHASE`], the eight band scores to row 0 of
/// [`env::BAND_MATCH`] and the band energy exponent to [`env::ENERGY_EXP`],
/// and returns the scores' shared exponent, which is stored in slot 0 of
/// [`env::BAND_MATCH_EXP`]. The slope constant passed to it is `0xae84` at
/// exponent 6.
///
/// **Finally a conditional per-band minimum.** It runs only when the previous
/// phase offset is positive, this one is negative and the band energy
/// exponent is at least `st[10]`, with `st[6] >= st[7]` also required when
/// the two are equal. Nothing in this port writes `st[10]` or `st[6]`, so
/// those two tests compare the band energy exponent with the reset value
/// `-30`, and zero with zero. When the minimum
/// runs, each band whose current score is below the previous one — compared
/// after both are shifted to one above the larger of the two exponents — has
/// the previous score (slot 1) replaced by the current one, rescaled to
/// slot 1's exponent.
///
/// Domain: `st` at least `0x27` words, `meas` at least `0x102`, `power` at
/// least `0x102` words (129 bins), `measure`/`lvl` 8 each.
///
/// Reference routine: `0x10314070`.
pub(crate) fn spectral_envelope_frame(
    st: &mut [i16],
    meas: &mut [i16],
    meas_exp: i32,
    power: &[i16],
    power_exp: i32,
    measure: &[i16],
    lvl: &[i16],
    lvl_exp: i16,
    cos_tbl: &[i16],
) {
    let power_exp = power_exp.wrapping_add(0x1e);
    let meas_exp = meas_exp.wrapping_add(0xf);

    // -- history shift: every row moves one slot older -----------------------
    st.copy_within(env::PHASE..env::PHASE + 2, env::PHASE + 1);
    st.copy_within(3..5, 4);
    st.copy_within(6..8, 7);
    st.copy_within(
        env::BAND_MATCH..env::BAND_MATCH + 2 * env::BAND_MATCH_ROW,
        env::BAND_MATCH + env::BAND_MATCH_ROW,
    );
    st.copy_within(
        env::BAND_MATCH_EXP..env::BAND_MATCH_EXP + 2,
        env::BAND_MATCH_EXP + 1,
    );

    // -- minimum-phase reference, scaled by the fourth root of the power -----
    let mut phas = [0i16; 0x102];
    let mut win = [0i16; 0x102];
    let mut sbuf = [0i16; 0x102];

    let e = log_spectrum_pairs(&mut phas, power, power_exp, 0x81);
    let e = minimum_phase_phasor(&mut phas, e as u16 as i32, 8, 0x100, cos_tbl);
    let wexp = fourth_root_vector(&mut win, power, power_exp as i16, 0x81);
    let src = snap(&mut sbuf, &phas);
    let ref_exp = window_complex_block(&mut phas, src, e as u16 as i32, &win, wexp as i32, 0x81);

    // The smallest non-zero root sets the reciprocal's shift.
    let mut min = 0x7fffi16;
    for &v in win[..0x81].iter() {
        if v != 0 && v < min {
            min = v;
        }
    }
    let shift = if min.wrapping_sub(1) == 0 {
        0u16
    } else {
        // `(min - 1) << 16` can never be 0 or -1 here, so its normalisation
        // shift is simply `0x1e` minus the index of the top magnitude bit.
        let x = ((min.wrapping_sub(1) as i32) << 16) as u32;
        let mag = if (x as i32) < 0 { !x } else { x };
        let top = 31 - mag.leading_zeros();
        (0x0fu16).wrapping_sub((0x1eu32.wrapping_sub(top)) as u16)
    };

    let src = snap(&mut sbuf, &win);
    let win_exp = reciprocal_vec(&mut win, src, wexp as i32, shift as i16, 0x81);

    let src = snap(&mut sbuf, &phas);
    let ref_exp = cplx_mul_conj_norm(&mut phas, src, ref_exp, &src[2..], ref_exp, 0x80);

    // -- the measured spectrum, scaled by the reciprocals --------------------
    let src = snap(&mut sbuf, &meas[..0x102]);
    let m = window_complex_block(meas, src, meas_exp, &win, win_exp as u16 as i32, 0x81);
    let src = snap(&mut sbuf, &meas[..0x102]);
    let meas_exp2 = cplx_mul_conj_norm(meas, src, m, &src[2..], m, 0x80);

    // -- the weight buffer becomes the band mask -----------------------------
    unvoiced_band_mask(&mut win, measure, lvl, lvl_exp);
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
    st[env::BAND_MATCH_EXP] = cur_exp as i16;

    // -- conditional per-band minimum into the previous frame's scores -------
    let energy_exp = st[env::ENERGY_EXP];
    if st[env::PHASE + 1] > 0
        && st[env::PHASE] < 0
        && energy_exp >= st[10]
        && (energy_exp != st[10] || st[6] >= st[7])
    {
        let prev_exp = st[env::BAND_MATCH_EXP + 1];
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

        let (cur_row, prev_row) = st[env::BAND_MATCH..env::BAND_MATCH + 2 * env::BAND_MATCH_ROW]
            .split_at_mut(env::BAND_MATCH_ROW);
        for (&c, p) in cur_row.iter().zip(prev_row) {
            let cur = (c as i32) << 16;
            let a = shift32(cur, dc as i16);
            let b = shift32((*p as i32) << 16, dp as i16);
            if a.wrapping_sub(b) < 0 {
                *p = (shift32(cur, dd as i16) >> 16) as i16;
            }
        }
    }
}

/// Magnitude-squared spectrum to a log-magnitude complex vector.
///
/// Each of the `n` 32-bit bins in `src` is normalised individually, its
/// mantissa passed to [`log2_at_q`] with the exponent `exp - shift`, and the
/// result — the base-2 logarithm of the power as a word at exponent 5, i.e.
/// with ten fractional bits — written as the **real** part of an interleaved
/// (re, im) pair whose imaginary part is zero. The output is thus laid out
/// ready for a complex transform of the log spectrum.
///
/// A bin whose mantissa is zero, or whose exponent is `-0x20` or lower, is
/// set to `0x8000`, the most negative word, standing for the log of zero.
///
/// `n` is treated as signed: a non-positive count writes nothing. Returns the
/// constant 4, the block exponent the caller attaches to the logs. That is
/// one below the 5 they were computed at, which halves them: the log of the
/// power read as the log of the magnitude.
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

/// Turn a real log-magnitude spectrum into the unit phasors of the matching
/// minimum-phase spectrum, by the cepstral (Hilbert-transform) construction.
///
/// With `n = 0x100`, so `half = 0x80` (the only call, from
/// [`spectral_envelope_frame`]):
///
/// 1. **Inverse real FFT** ([`inverse_real_fft`]) of the 129-point real log
///    spectrum: the cepstrum.
/// 2. **Fold to a causal sequence**: halve `c[0]` and `c[half]`, scale the
///    first `half + 1` words by `0x70f7` (0.8826 in Q15), subtract 2 from the
///    exponent and renormalise. Halving the two end taps relative to the rest
///    is the causal weighting of the discrete Hilbert transform. `0x70f7`
///    equals `4·ln 2 / π` to the precision of the constant, which is
///    consistent with it being, together with the exponent adjustment, the
///    conversion from base-2 log units to the phase units [`cos_pairs`] takes.
/// 3. **Lifter**: zero words `half + 1 .. n`, discarding the anticausal half
///    of the cepstrum.
/// 4. **Forward real FFT** ([`rfft_forward`]): the imaginary part of the
///    result is the minimum-phase phase spectrum.
/// 5. **Phase to phasor** ([`cos_pairs`]): the `half` imaginary words are
///    replaced by interleaved `(cos φ, sin φ)` pairs from `cos_tbl`, written
///    from the start of `buf`.
///
/// Words `2·half` and `2·half + 1` of `buf` are left as the forward transform
/// wrote them.
///
/// The exponent is carried in a 32-bit value of which only the low 16 bits
/// are replaced by the renormalisation, so when the `- 2` borrows, `0xffff`
/// stays in the high half. That word is what the forward transform receives
/// in the reference, and it is reproduced here rather than cleaned up.
///
/// Returns 0 unconditionally; the caller uses it as the phasors' exponent.
///
/// Reference routine: `0x10313db0`.
fn minimum_phase_phasor(buf: &mut [i16], exp_in: i32, log2n: i32, n: i16, cos_tbl: &[i16]) -> i32 {
    let half = ((n / 2) as u16) as i16; // kept as a 16-bit index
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

/// Convert `n` phase words into interleaved `(cos, sin)` pairs.
///
/// `src` is read at a stride of two words. Each word, at block exponent
/// `exp`, is a phase in turns: its integer part and sign bit are masked off
/// and the fraction is taken to 15 bits, so one turn spans `0 .. 0x8000`.
/// (For `exp <= 0` the word is first shifted by `exp` and only the sign bit
/// is masked.) The cosine is read from the 512-entry table at `0x1037f978`
/// with linear interpolation between adjacent entries, 64 phase steps per
/// entry. The second output is the same lookup three quarters of the table
/// further on (`+0x1800000`), wrapped modulo 512, which is the sine.
///
/// `src` must hold `2n - 1` words and `out` `2n`.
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
        let pairs = out.chunks_exact_mut(2).zip(src.iter().step_by(2));
        for (pair, &phase) in pairs.take(n as usize) {
            let x = (phase as i32) << 16;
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
            pair[0] = ((table[idx0] as i32 * (0x10000 - (mag0 & 0xffff) as i32)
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
            pair[1] = ((table[idx2] as i32 * (0x10000 - (mag1 & 0xffff) as i32)
                + table[(idx2 + 1) & 0x1ff] as i32 * (mag1 & 0xffff) as i32)
                >> 16) as i16;
        }
    }
}

/// Multiply an interleaved (re, im) vector by a real window and renormalise
/// the block.
///
/// `src` holds `n` complex pairs; `win[i]` scales both parts of pair `i` as
/// the high word of `x · w · 2`. The result is written to `dst` and then
/// renormalised by [`normalise_to_exp`] over `2n` words, so the whole complex
/// block shares one exponent.
///
/// The incoming exponent is the low 16 bits of `exp + exp_add`; the return
/// value is that exponent after the renormalisation.
///
/// `n` is treated as signed: a non-positive count skips the multiply, and
/// the renormalisation then runs over a count that is also non-positive.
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

    // Normalise `dst` in place, via a snapshot.
    let mut sbuf = [0i16; 0x104];
    let scratch = snap(&mut sbuf, &dst[..2 * n as usize]);
    normalise_to_exp(dst, scratch, n.wrapping_mul(2), &mut e);
    e
}

/// Multiply one interleaved complex vector by the conjugate of another, then
/// renormalise the result to a block exponent.
///
/// For each of `n` bins, with `a = (re, im)` and `b = (re, im)` read as
/// consecutive Q15 word pairs:
///
/// ```text
/// dst.re = (a.re·b.re + a.im·b.im) >> 16
/// dst.im = (a.im·b.re - a.re·b.im) >> 16
/// ```
///
/// which is `a · conj(b)`, whose phase is the phase difference between the
/// two. **The products are not doubled** before the `>> 16`, unlike the usual
/// Q15 multiply, so the result is one bit down from Q15; the `+ 1` in the
/// exponent accounts for that. The sums and differences wrap in 32 bits.
///
/// The block exponent starts at `exp_a + exp_b + 1`; [`normalise_to_exp`]
/// then rescales all `2n` words and adjusts it. The final exponent is
/// returned.
///
/// A non-positive `n` skips the multiply loop and renormalises a count of
/// `2n`, which does nothing for `n == 0`.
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

/// Expand eight per-band tests into a 128-bin mask of `0x4000` or 0: the
/// bands that are not voiced and carry energy.
///
/// `measure` is the newest slot's eight band voicing measures (small means
/// voiced) and `lvl` its eight band energies at block exponent `exp`. Band
/// `k` gets `0x4000` when `measure[k]` is at least `0x1999` (0.2 in Q15, the
/// level below which the voicing decision calls a band voiced) *and*
/// `lvl[k]` is significant: with `norm` the normalisation shift of
/// `lvl[k] << 16`, the band is cleared when `exp - norm < -0x2a`, or when
/// `lvl[k]` is 0.
///
/// The bin boundaries are [`MASK_BAND_EDGES`].
///
/// Reference routine: `0x103145a0`.
fn unvoiced_band_mask(dst: &mut [i16], measure: &[i16], lvl: &[i16], exp: i16) {
    for k in 0..8usize {
        let v = up16(lvl[k]);
        let n = norm_bsr_or_zero(v) as i16;
        let silent = v.wrapping_shl(n as u32 & 0x1f) == 0
            || exp.wrapping_sub(n) < -0x2a
            || measure[k] < 0x1999;
        let word = if silent { 0 } else { 0x4000 };
        dst[MASK_BAND_EDGES[k]..MASK_BAND_EDGES[k + 1]].fill(word);
    }
}

/// Align one spectrum with the other in phase, then score the eight bands.
///
/// Comparing two spectra bin by bin is meaningless if they are offset in
/// phase, so this derives the single complex rotation that best aligns them
/// and applies it before scoring. `reference` is the spectrum that gets
/// rotated (in place); `meas` is left alone.
///
/// Note the names are from this function's point of view and are the reverse
/// of its caller's: [`spectral_envelope_frame`] passes its constructed
/// minimum-phase spectrum as `meas` and the measured spectrum as `reference`.
///
/// 1. [`complex_correlate`] accumulates the windowed cross-spectrum
///    `Σ win·meas·conj(reference)` over 127 bins, returning it as a complex
///    `(re, im)` pair at one shared exponent.
/// 2. [`atan2_bfp`] turns that pair into an angle. Multiplied by `slope` and
///    shifted by the angle's exponent plus `slope_exp - 7`, it is written to
///    slot 0 of [`env::PHASE`]: the **linear phase term**. A right shift of
///    more than 30 leaves only the sign.
/// 3. The same pair, with `-0x8000` raised to `-0x7fff`, is normalised to
///    unit magnitude: `|z|²` is accumulated in 64 bits, normalised
///    ([`norm64`]), square-rooted ([`sqrt_norm`]) and its reciprocal taken
///    with [`div_norm`]; both components are scaled by that. If the
///    normalised `|z|²` is not positive the pair is left unscaled and its
///    exponent taken as 0.
/// 4. [`rotate_spectrum_by_phasor`] rotates the 127 bins of `reference` by
///    it, and [`band_spectral_match`] writes the eight per-band error/energy
///    ratios to row 0 of [`env::BAND_MATCH`] and the energy exponent to
///    [`env::ENERGY_EXP`].
///
/// Returns the band ratios' shared exponent.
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
    out[env::PHASE] = if sh < 0 {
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

/// Windowed complex correlation of two interleaved spectra: `Σ w·a·conj(b)`.
///
/// `a` and `b` hold `n` interleaved `(re, im)` pairs and `w` a real window.
/// The window is applied to `a` first — `(a·w) << 2 >> 16`, truncated back to
/// 16 bits — and the products with `b` are accumulated in two 64-bit
/// accumulators, `re·re + im·im` for the real part and `b.re·a.im − b.im·a.re`
/// for the imaginary part. Each individual product is formed as a *wrapping
/// 32-bit* `x·y·2` and only then sign-extended to 64 bits, so a product that
/// overflows `i32` wraps rather than widening.
///
/// Each accumulator is normalised by [`norm64`], its exponent set to
/// `exp_a − shift + exp_b`, and both are then brought to the larger of the
/// two exponents. `out[0]` and `out[1]` receive the high words of the real
/// and imaginary parts.
///
/// The low half of the return value is the shared exponent, which is all the
/// caller uses; the high half is the sign fill of `out[1]`, as in the
/// reference.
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

/// Multiply an interleaved complex spectrum by one fixed complex phasor, in
/// place, then renormalise it.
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
/// Note the `>> 16` of undoubled products rather than the usual Q15 multiply,
/// which is why the output exponent is `spec_exp + phasor_exp + 1`. The sums
/// wrap in 32 bits. The `2n` words are then block-normalised by
/// [`normalise_to_exp`] and the final exponent returned.
///
/// [`align_phase_and_score_bands`] uses this to apply the frame's phase
/// correction before [`band_spectral_match`] scores the bands.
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

/// Per-band mismatch between two complex spectra, relative to the energy of
/// the first.
///
/// Both spectra are interleaved `(re, im)` `i16` pairs. The half-spectrum is
/// cut into eight bands at the bins of [`MATCH_BAND_EDGES`]. Per band:
///
/// * [`sq_diff_norm`] gives `Σ|reference − meas|²` as a block-floating value,
///   the match error;
/// * [`dot_norm64`] over the same `2·bins` words gives `Σ|meas|²`, the band
///   energy, whose exponent is offset by `2·meas_exp` because the dot product
///   squares the mantissas.
///
/// The eight errors and the eight energies are each brought onto one shared
/// exponent by [`align_block_exp`]. A three-tap moving sum (band `i−1`, `i`,
/// `i+1`, truncated at the ends) is then taken over both, and the ratio
/// `error / energy` is written to band `i` of row 0 of [`env::BAND_MATCH`]
/// with its own exponent; a band whose summed energy is zero yields `0x4000`
/// at exponent 1 instead of dividing. Those eight ratios are finally aligned
/// onto one exponent, which is the return value, and the energies' shared
/// exponent is left in [`env::ENERGY_EXP`].
///
/// Because of the moving sum each band is judged together with its
/// neighbours, so one badly matched band does not stand alone.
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

    for i in 0..8usize {
        let (lo, hi) = (MATCH_BAND_EDGES[i], MATCH_BAND_EDGES[i + 1]);
        let word = 2 * lo; // two words per bin
        let n = (hi - lo) as i16;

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
            out[env::BAND_MATCH + i] = 0x4000;
            ratio_exp[i] = 1;
        } else {
            let mut e: i16 = 0;
            out[env::BAND_MATCH + i] = div_norm(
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
    let row = env::BAND_MATCH..env::BAND_MATCH + env::BAND_MATCH_ROW;
    ratios.copy_from_slice(&out[row.clone()]);
    let src = ratios;
    let r = align_block_exp(&mut ratios, &src, &ratio_exp, 8) as u16;
    out[row].copy_from_slice(&ratios);
    out[env::ENERGY_EXP] = en as i16;
    r
}

/// Summed squared difference of two block-floating vectors.
///
/// The operand with the larger exponent is halved and the other is aligned to
/// one bit below it (a shift of `e_lo - e_hi - 1`), so the difference cannot
/// overflow; the squares are accumulated in 64 bits, normalised, and returned
/// as a mantissa with `*exp_out = 2·e_hi + 2 - shift`. The exponent is
/// doubled because the value is a square.
///
/// `n` counts complex points, so `2n` words of each operand are read. The
/// operands are ordered by exponent internally, so the caller's order does
/// not matter.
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
