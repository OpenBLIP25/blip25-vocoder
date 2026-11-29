//! Fundamental (pitch) estimation: the per-frame tracker, the harmonic
//! least-squares refinement, the octave-error tests, and the packer's choice
//! among the per-slot candidates.

use crate::engine::bfp::{
    add_norm, div32, div32_sat15, div_norm, mant_exp_gt, one_minus_ratio, ratio_percent,
    sum_mant_exp, unvoiced_ratio,
};
use crate::engine::fixed::{
    acc64, high16, norm64_align, norm_bsr, norm_bsr_or_zero, norm_pair, norm_scan,
    norm_scan_or_zero, shift32, shl_sat, up16,
};
use crate::engine::vector::{argmax, sum_bands, sum_i16};

/// Word offsets inside the seven-word pitch-continuity tracker, which sits at
/// byte `+0x62c` of the encoder state. [`pitch_continuity_update`] owns it.
mod tracker {
    /// `+0x62c` — mantissa of the pitch trend, the frame-to-frame change.
    pub const TREND: usize = 0;
    /// `+0x62e` — exponent of the pitch trend.
    pub const TREND_EXP: usize = 1;
    /// `+0x630` — the smoothed pitch (`S_PITCH_TARGET`).
    pub const SMOOTHED: usize = 2;
    /// `+0x632` — the long-term pitch mean.
    pub const MEAN: usize = 3;
    /// `+0x634` — the prediction of the next frame's pitch.
    pub const PREDICTED: usize = 4;
    /// `+0x636` — confidence in the prediction: `0x7fff` when it was just
    /// re-based, decaying by 0.9 per frame after that.
    pub const CONFIDENCE: usize = 5;
    /// `+0x638` — count of consecutive frames whose pitch moved by less than
    /// 15 %.
    pub const STABLE_RUN: usize = 6;
}

/// Word offsets inside the ten-word pitch history at byte `+0x63a` of the
/// encoder state (`S_PITCH_CAND`, `sp::MID`): the pitch at five half-frame
/// slots followed by the voicing ratio (Q15, small means voiced) at the same
/// five. Slot 0 is the current frame, 1 the mid-frame, 2 the previous frame,
/// 3 the previous mid-frame and 4 two frames back.
pub(super) mod hist {
    /// Slots in each of the two histories.
    pub const SLOTS: usize = 5;
    /// `+0x63a` — the current frame's pitch, and the base of the pitch slots.
    pub const PITCH: usize = 0;
    /// `+0x63c` — the mid-frame pitch.
    pub const PITCH_MID: usize = 1;
    /// `+0x63e` — the previous frame's pitch.
    pub const PITCH_PREV: usize = 2;
    /// `+0x644` — the current frame's voicing ratio (`S_PITCH_ERR`), and the
    /// base of the ratio slots.
    pub const RATIO: usize = 5;
    /// `+0x646` — the mid-frame voicing ratio.
    pub const RATIO_MID: usize = 6;
    /// `+0x648` — the previous frame's voicing ratio.
    pub const RATIO_PREV: usize = 7;
}

/// Word offsets inside the ten-word scratch state of the harmonic
/// least-squares fit ([`refine_pitch_by_harmonics`], [`update_ratio_accum`]).
/// Each quantity is a mantissa followed by its exponent.
mod fit {
    /// The running estimate of the fundamental.
    pub const EST: usize = 0;
    pub const EST_EXP: usize = 1;
    /// The current harmonic's weight.
    pub const WEIGHT: usize = 2;
    pub const WEIGHT_EXP: usize = 3;
    /// The current harmonic's measured position.
    pub const POS: usize = 4;
    pub const POS_EXP: usize = 5;
    /// The numerator accumulator, `Σ k·w·p`.
    pub const NUM: usize = 6;
    pub const NUM_EXP: usize = 7;
    /// The denominator accumulator, `Σ k²·w`.
    pub const DEN: usize = 8;
    pub const DEN_EXP: usize = 9;
}

/// Word offsets inside the four bin edges [`band_edges`] writes.
mod edge {
    /// Lower edge of the whole harmonic band.
    pub const BAND_LO: usize = 0;
    /// Upper edge of the whole harmonic band.
    pub const BAND_HI: usize = 1;
    /// Lower edge of the band's central half.
    pub const CENTRE_LO: usize = 2;
    /// Upper edge of the band's central half.
    pub const CENTRE_HI: usize = 3;
}

/// One frame of fundamental tracking: find the fundamental, guard against an
/// octave error, update the continuity tracker, and publish the mid-frame
/// pitch/voicing pair.
///
/// Pitch values here are the fundamental in 1/512ths of a `corr` bin.
/// `track` is the seven-word continuity state that [`pitch_continuity_update`]
/// owns ([`tracker`] names its words); this routine reads the smoothed pitch,
/// the predicted pitch, the prediction confidence and the stable-run count,
/// and clears the stable-run count when `first` is zero. `par` is the
/// ten-word pitch history ([`hist`] names its words), holding two rows:
///
/// | slot | 0 | 1 | 2 | 3 | 4 |
/// |---|---|---|---|---|---|
/// | [`hist::PITCH`] | current | mid-frame | previous | previous mid-frame | two back |
/// | [`hist::RATIO`] | current | mid-frame | previous | previous mid-frame | two back |
///
/// The voicing words are unvoiced ratios in Q15: small means voiced.
///
/// Flow:
///
/// 1. Both histories shift down one frame (slot 4 from slot 2, 3 from 1 and
///    2 from 0), oldest first so nothing is clobbered.
/// 2. `first` is the previous frame's band-voicing bitmap; when it is zero the
///    stable-run count [`tracker::STABLE_RUN`] is cleared.
/// 3. The peak search of [`refine_pitch_by_harmonics`] starts at bin 4 by
///    default. Once the run count exceeds 2 it starts at bin 5 if the
///    smoothed pitch [`tracker::SMOOTHED`] and the previous pitch are both at
///    least `0x2000`, and at bin 6 if both are at least `0x2400`: a
///    fundamental that has been steadily high excludes the lowest bins, so a
///    sub-harmonic cannot be picked. The history has already shifted, so the
///    previous pitch is read at [`hist::PITCH_PREV`].
/// 4. The refined value is clamped to `[0x666, 0x3e00]`, the codec's pitch
///    range.
/// 5. [`pitch_halve_decision`] applies the octave-error guard, returning the
///    pitch for [`hist::PITCH`] and the frame's voicing ratio for
///    [`hist::RATIO`]. `*flag_out` is then cleared unconditionally.
/// 6. [`pitch_continuity_update`] advances the continuity tracker from the new
///    pitch and voicing and their previous values.
/// 7. The mid-frame outputs [`hist::PITCH_MID`] and [`hist::RATIO_MID`] are
///    chosen by a three-way rule on the current and previous voicing
///    (`0x3333` is 0.4, `0x199a` is 0.2):
///    * current above 0.4 and previous below it (the frame turned unvoiced):
///      take the previous frame's pitch and voicing;
///    * previous above 0.4 with the current at or below it, or previous above
///      0.2 and more than twice the current (the frame turned voiced): take
///      the current pitch and voicing;
///    * otherwise average the current and previous of each.
///
/// Returns the pitch chosen in step 5 in the low word. On the averaging path
/// the reference leaves the sign fill of the previous voicing in the high
/// word; that is reproduced, and callers use only the low word.
///
/// Domain: `corr` must cover the 32 bins the search and the band sums read,
/// and `spec` is the 129-bin magnitude-squared spectrum.
///
/// Reference routine: `0x1031bd30`.
pub(crate) fn pitch_track_frame(
    track: &mut [i16],
    par: &mut [i16],
    corr: &[i16],
    spec: &[i32],
    first: i16,
    flag_out: &mut i16,
) -> u32 {
    // Both histories shift down together, oldest slot first.
    for slot in (2..hist::SLOTS).rev() {
        par[hist::PITCH + slot] = par[hist::PITCH + slot - 2];
        par[hist::RATIO + slot] = par[hist::RATIO + slot - 2];
    }

    if first == 0 {
        track[tracker::STABLE_RUN] = 0;
    }

    let smoothed = track[tracker::SMOOTHED];
    let prev_pitch = par[hist::PITCH_PREV];
    let mut lo: i16 = 4;
    if track[tracker::STABLE_RUN] > 2 {
        if smoothed < 0x2400 || prev_pitch < 0x2400 {
            if smoothed > 0x1fff && prev_pitch > 0x1fff {
                lo = 5;
            }
        } else {
            lo = 6;
        }
    }

    let mut pitch = refine_pitch_by_harmonics(corr, lo, 0x20);
    if pitch < 0x3e01 {
        if pitch < 0x666 {
            pitch = 0x666;
        }
    } else {
        pitch = 0x3e00;
    }

    let alt = if track[tracker::STABLE_RUN] < 1 {
        smoothed
    } else {
        prev_pitch
    };

    let mut ratio = par[hist::RATIO];
    let ret = pitch_halve_decision(
        &mut ratio,
        pitch as i32,
        corr,
        spec,
        track[tracker::PREDICTED],
        track[tracker::CONFIDENCE],
        track[tracker::STABLE_RUN],
        smoothed,
        alt,
        prev_pitch,
        par[hist::RATIO_PREV],
        first,
    );
    par[hist::RATIO] = ratio;
    par[hist::PITCH] = ret as i16;
    *flag_out = 0;

    pitch_continuity_update(
        track,
        par[hist::PITCH],
        par[hist::RATIO],
        par[hist::PITCH_PREV],
        par[hist::RATIO_PREV],
    );

    let cur_v = par[hist::RATIO];
    let prev_v = par[hist::RATIO_PREV];
    if cur_v > 0x3333 && prev_v < 0x3333 {
        par[hist::RATIO_MID] = prev_v;
        par[hist::PITCH_MID] = par[hist::PITCH_PREV];
        return ret as u32;
    }
    if (prev_v < 0x3334 || cur_v > 0x3332) && (prev_v < 0x199b || (prev_v >> 1) <= cur_v) {
        par[hist::PITCH_MID] =
            ((par[hist::PITCH_PREV] as i32).wrapping_add(par[hist::PITCH] as i32) >> 1) as i16;
        par[hist::RATIO_MID] = ((cur_v as i32).wrapping_add(prev_v as i32) >> 1) as i16;
        // The reference leaves the sign fill of `prev_v` in the high word on
        // this path; no caller looks at it.
        return (((prev_v >> 15) as u16 as u32) << 16) | ret as u32;
    }
    par[hist::PITCH_MID] = par[hist::PITCH];
    par[hist::RATIO_MID] = cur_v;
    ret as u32
}

/// Update the seven-word pitch-continuity tracker.
///
/// `pitch` is the frame's pitch and `prev_pitch` the previous frame's;
/// `ratio` and `prev_ratio` are the current and previous voicing ratios (Q15,
/// small is voiced).
///
/// The state layout is given by [`tracker`]: the pitch trend as a mantissa
/// and exponent, the smoothed pitch, a long-term pitch mean, the published
/// prediction of the next pitch, the prediction's confidence, and the count
/// of consecutive stable frames (`|pitch - prev_pitch| < 0.15·pitch`).
///
/// * The smoothed pitch moves by `0.3·pitch + 0.7·old`, but only on a
///   strongly voiced frame (`ratio < 0x0ccd`, 0.1).
/// * When both frames are voiced (both ratios below `0x199a`, 0.2) and the
///   pitch is stable by the 15 % test, the tracker re-bases: the trend becomes
///   the normalised `pitch - prev_pitch`, the base becomes `pitch`, the
///   confidence is set to `0x7fff`, and the long-term mean moves by
///   `0.02·pitch + 0.98·old` with rounding. Otherwise the trend decays by 0.8,
///   the confidence by 0.9, and the base stays the previous prediction.
/// * The prediction is `0.9·base + 0.9·trend + 0.1·mean`, summed with
///   saturation and clamped to the pitch range `[0x666, 0x3e00]`.
///
/// The multiplier constants (`0x999a`, `0xcccc`, `0xe666`, `0xb334`, `0xa3d8`,
/// `0xfae2`) are *unsigned* Q16 fractions (0.6, 0.8, 0.9, 0.7, 0.64, 0.98),
/// not negative Q15 values; `0x999a` and `0xa3d8` are followed by right
/// shifts of 2 and 5, giving the 0.15 and 0.02 above. The absolute difference
/// maps `0x80000000` to `0x7fffffff`, and a trend exponent below −30 scales
/// the mantissa as `m / 0x8e3a + (m >> 31)`, as the reference does.
///
/// Reference routine: `0x1031c0c0`.
fn pitch_continuity_update(
    st: &mut [i16],
    pitch: i16,
    ratio: i16,
    prev_pitch: i16,
    prev_ratio: i16,
) {
    let mut smooth = st[tracker::SMOOTHED];
    let mut mean = st[tracker::MEAN];
    let mut base = st[tracker::PREDICTED];

    if ratio < 0xccd {
        smooth = ((((pitch as i32).wrapping_mul(0x4ccc))
            .wrapping_add((smooth as i32).wrapping_mul(0xb334)) as u32)
            >> 16) as i16;
    }

    let d = (pitch as i32)
        .wrapping_shl(16)
        .wrapping_sub((prev_pitch as i32).wrapping_shl(16));
    let mag = if d < 0 {
        if d as u32 == 0x8000_0000 {
            0x7fff_ffff
        } else {
            d.wrapping_neg()
        }
    } else {
        d
    };
    let thr = (pitch as i32).wrapping_mul(0x999a) >> 2;
    let run = if mag < thr {
        st[tracker::STABLE_RUN].wrapping_add(1)
    } else {
        0
    };

    let mant;
    let exp;
    let confidence;
    if ratio < 0x199a && prev_ratio < 0x199a && mag < thr {
        let sh: i16 = if d == 0 { 0 } else { norm_scan(d) as i16 };
        mant = (((d as u32) << (sh as u32 & 0x1f)) >> 16) as i16;
        exp = -sh;
        confidence = 0x7fff;
        mean = (((((pitch as i32).wrapping_mul(0xa3d8) >> 5)
            .wrapping_add((mean as i32).wrapping_mul(0xfae2)))
        .wrapping_add(0x8000) as u32)
            >> 16) as i16;
        base = pitch;
    } else {
        let u = (st[tracker::TREND] as i32).wrapping_mul(0xcccc);
        let sh: i16 = if u == 0 { 0 } else { norm_scan(u) as i16 };
        exp = st[tracker::TREND_EXP].wrapping_sub(sh);
        mant = (((u as u32) << (sh as u32 & 0x1f)) >> 16) as i16;
        confidence = (((st[tracker::CONFIDENCE] as i32).wrapping_mul(0xe666) as u32) >> 16) as i16;
    }

    let m = mant as i32;
    let scaled = if exp < 0 {
        if exp < -0x1e {
            m / 0x8e3a + (m >> 31)
        } else {
            m.wrapping_mul(0xe666) >> ((exp as i32).wrapping_neg() as u32 & 0x1f)
        }
    } else {
        m.wrapping_mul(0xe666).wrapping_shl(exp as u32 & 0x1f)
    };

    let acc = ((base as i32).wrapping_mul(0xe666)).saturating_add(scaled);
    let acc = ((mean as i32).wrapping_mul(0xcccc) >> 3).saturating_add(acc);

    let mut out = (acc >> 16) as i16;
    if out < 0x3e01 {
        if out < 0x666 {
            out = 0x666;
        }
    } else {
        out = 0x3e00;
    }

    st[tracker::PREDICTED] = out;
    st[tracker::CONFIDENCE] = confidence;
    st[tracker::TREND_EXP] = exp;
    st[tracker::SMOOTHED] = smooth;
    st[tracker::TREND] = mant;
    st[tracker::MEAN] = mean;
    st[tracker::STABLE_RUN] = run;
}

/// Estimate the fundamental from the peaks of `corr` by weighted least
/// squares over its harmonics.
///
/// The seed is the largest value of `corr[lo..n]` ([`argmax`]) refined to
/// sub-bin resolution by the three-point parabolic fit of [`parabolic_peak`];
/// normalising it gives the fundamental as `(mantissa, 15 - shift)`.
///
/// Harmonics `k = 1, 2, …` are then walked. [`band_edges`] projects the current
/// fundamental estimate to harmonic `k` and returns the two windows
/// `[lo0, hi0]` (the whole harmonic band) and `[lo1, hi1]` (its central
/// half); it reports 1, and the walk stops, once the band's upper edge
/// reaches bin `n` or the central window is empty. Inside the windows:
///
/// * from `k = 2` on, the local peak is re-found by [`argmax`] +
///   [`parabolic_peak`] over `corr[lo1..=hi1]`, so each harmonic contributes
///   its *own* measured position rather than the predicted one;
/// * [`sum_i16`] over `corr[lo1..=hi1]` and over `corr[lo0..=hi0]` feeds
///   [`ratio_percent`], giving a per-harmonic weight: the central energy
///   against the rest of the band, in percent;
/// * [`update_ratio_accum`] folds `(k, weight, measured position)` into a
///   running `Σ k·w·p / Σ k²·w` — the closed-form weighted least-squares
///   estimate of the fundamental — and writes the new estimate straight back
///   into the fit state's [`fit::EST`] pair, so the next harmonic is projected
///   from the refined value.
///
/// At most 15 harmonics are used. The result is the estimate requantised to
/// 1/512ths of a bin (the mantissa shifted by its exponent less 6).
///
/// Reference routine: `0x1031b7b0`.
fn refine_pitch_by_harmonics(corr: &[i16], lo: i16, n: i16) -> i16 {
    // `argmax` indexes from the start of its slice, so `lo` is added back.
    let peak = argmax(&corr[lo as usize..], n.wrapping_sub(lo)).wrapping_add(lo);
    let v = parabolic_peak(peak, corr, n);
    let s = norm_bsr_or_zero(v) as i16;

    // The fit state, laid out as `fit` names it. The seed is both the first
    // estimate and the first harmonic's measured position.
    let mut st = [0i16; 10];
    st[fit::EST] = high16(v.wrapping_shl(s as u32 & 0x1f));
    st[fit::EST_EXP] = 0xf - s;
    st[fit::POS] = st[fit::EST];
    st[fit::POS_EXP] = st[fit::EST_EXP];

    let mut edges = [0i16; 4];
    for k in 1..0x10i16 {
        // `band_edges` takes a 32-bit exponent but uses only its low word; the
        // reference passes whatever follows the exponent in the high word.
        let exp = ((st[fit::WEIGHT] as u16 as u32) << 16 | st[fit::EST_EXP] as u16 as u32) as i32;
        if band_edges(&mut edges, st[fit::EST], exp, k, n) == 1 {
            break;
        }
        let centre_lo = edges[edge::CENTRE_LO];
        let centre_width = edges[edge::CENTRE_HI]
            .wrapping_sub(centre_lo)
            .wrapping_add(1);
        if k > 1 {
            let p = argmax(&corr[centre_lo as usize..], centre_width).wrapping_add(centre_lo);
            let v = parabolic_peak(p, corr, n);
            let s = norm_bsr_or_zero(v) as i16;
            st[fit::POS_EXP] = 0xf - s;
            st[fit::POS] = high16(v.wrapping_shl(s as u32 & 0x1f));
        }
        let band_lo = edges[edge::BAND_LO];
        let band_width = edges[edge::BAND_HI].wrapping_sub(band_lo).wrapping_add(1);
        let s0 = sum_i16(&corr[band_lo as usize..], band_width);
        let s1 = sum_i16(&corr[centre_lo as usize..], centre_width);
        let mut e: i16 = 0;
        st[fit::WEIGHT] = ratio_percent(s1 as u32, s0, &mut e);
        st[fit::WEIGHT_EXP] = e;
        update_ratio_accum(k, &mut st);
    }

    high16(shift32(
        up16(st[fit::EST]),
        st[fit::EST_EXP].wrapping_sub(6),
    ))
}

/// Project a fundamental to one of its harmonics and return the bin windows
/// around it.
///
/// The fundamental is the mantissa `scale` at exponent `exp` (only the low
/// 16 bits of `exp` are used). With `f` the fundamental in bins and `h` the
/// harmonic number `harmonic`, the routine writes, in this order (the words
/// of `out` are named in [`edge`]):
///
/// * `BAND_HI = ⌊(h + 0.5)·f⌋`, the upper edge of the harmonic's band. If it
///   is at or beyond `limit` the routine returns 1 at once, leaving the other
///   three words untouched;
/// * `BAND_LO = ⌊(h - 0.5)·f⌋ + 1`, the band's lower edge;
/// * `CENTRE_LO = ⌊(h - 0.25)·f⌋ + 1` and `CENTRE_HI = ⌊(h + 0.25)·f⌋`, the
///   central half of the band.
///
/// The offsets are applied to the *normalised* harmonic number (`h + 0.5`
/// brought to bit 30) as `0x40000000` and `0x20000000` shifted down by its
/// normalisation exponent, and each edge is the product with `scale`
/// requantised by `exp`.
///
/// Returns 0 when the central window holds at least one bin
/// (`CENTRE_LO <= CENTRE_HI`) and 1 when the harmonic is not usable: past `limit`,
/// or an empty central window.
///
/// Reference routine: `0x1031b410`.
fn band_edges(out: &mut [i16], scale: i16, exp: i32, harmonic: i16, limit: i16) -> u32 {
    let v = (harmonic as i32).wrapping_mul(0x10000).wrapping_add(0x8000);
    let e = norm_scan_or_zero(v) as u16 as u32;
    let mut norm = ((v as u32) << (e & 0x1f)) as i32;
    let q = 0xfu32.wrapping_sub(e) & 0xffff;
    let sh = (exp.wrapping_sub(0xf).wrapping_add(q as i32)) as i16;
    let k = scale as i32;

    let centre = high16(shift32(
        (high16(norm) as i32).wrapping_mul(k).wrapping_mul(2),
        sh,
    ));
    out[edge::BAND_HI] = centre;
    if centre >= limit {
        return 1;
    }

    let step = q.wrapping_neg() as i16;

    norm = norm.wrapping_add(shift32(0x4000_0000, step).wrapping_mul(-2));
    out[edge::BAND_LO] = high16(shift32(
        (high16(norm) as i32).wrapping_mul(k).wrapping_mul(2),
        sh,
    ))
    .wrapping_add(1);

    norm = norm.wrapping_add(shift32(0x2000_0000, step));
    out[edge::CENTRE_LO] = high16(shift32(
        (high16(norm) as i32).wrapping_mul(k).wrapping_mul(2),
        sh,
    ))
    .wrapping_add(1);

    let top = shift32(0x4000_0000, step).wrapping_add(norm);
    let hi = high16(shift32(
        (high16(top) as i32).wrapping_mul(k).wrapping_mul(2),
        sh,
    ));
    out[edge::CENTRE_HI] = hi;
    if out[edge::CENTRE_LO] <= hi {
        return 0;
    }
    1
}

/// Refine a spectral peak to sub-bin resolution by fitting a
/// parabola to the peak bin and its two neighbours.
///
/// Returns the interpolated position in Q16 bins. A peak on either end of
/// the `n`-element array is moved one bin inward for the fit. If the fitted
/// parabola is not concave (the second difference is non-negative) the
/// original integer bin is returned; otherwise the offset from the fitted
/// bin is `(y[-1] - y[+1]) / (2·(y[-1] - 2·y[0] + y[+1]))` in Q15, clamped
/// to ±0x7fff by [`div32_sat15`] — which also covers a second difference too
/// small to be represented, since it returns the clamp without dividing.
///
/// Reference routine: `0x1031c040`.
fn parabolic_peak(peak: i16, y: &[i16], n: i16) -> i32 {
    let orig = peak as i32;
    let mut p = peak;
    if peak == 0 {
        p = 1;
    } else if orig == (n as i32) - 1 {
        p = peak - 1;
    }
    let i = p as i32;
    let ym = (y[(i - 1) as usize] as i32) << 16;
    let yp = (y[(i + 1) as usize] as i32) << 16;
    let d2 = (ym >> 1)
        .wrapping_add((y[i as usize] as i32).wrapping_mul(-0x10000))
        .wrapping_add(yp >> 1);
    if d2 < 0 {
        let q = div32_sat15((ym >> 2).wrapping_sub(yp >> 2), (d2 >> 16) as i16) as i16;
        return ((q as i32).wrapping_add(i.wrapping_mul(0x8000))).wrapping_mul(2);
    }
    orig << 16
}

/// One step of the weighted least-squares fit in
/// [`refine_pitch_by_harmonics`]: a running ratio of two block-floating-point
/// accumulators.
///
/// `st` is the ten-word state [`fit`] names: the ratio, this step's weight
/// and measured value, and the numerator and denominator accumulators, each
/// a mantissa and an exponent.
///
/// Each call folds harmonic number `x` in: `x·weight` is normalised, then
/// multiplied by the measured value and accumulated into the numerator, while
/// `x·weight·x` — the squared term — is accumulated into the denominator. The
/// ratio is only re-divided when the denominator mantissa is strictly
/// positive, which keeps a zero divisor away from [`div_norm`].
///
/// Reference routine: `0x1031b670`.
fn update_ratio_accum(x: i16, st: &mut [i16]) {
    let p = x as i32;

    let m1 = (st[fit::WEIGHT] as i32).wrapping_mul(p).wrapping_mul(2);
    let n1 = if m1 == 0 { 0u16 } else { norm_scan(m1) as u16 };
    let ex = st[fit::WEIGHT_EXP]
        .wrapping_sub(n1 as i16)
        .wrapping_add(0xf);
    let v = (((m1 as u32) << (n1 as u32 & 0x1f)) as i32 >> 16) as i16;

    let m2 = (st[fit::POS] as i32).wrapping_mul(v as i32).wrapping_mul(2);
    let n2 = if m2 == 0 { 0u16 } else { norm_scan(m2) as u16 };
    let e2 = st[fit::POS_EXP].wrapping_sub(n2 as i16).wrapping_add(ex);
    let mant2 = (((m2 as u32) << (n2 as u32 & 0x1f)) as i32 >> 16) as i16;
    let mut num_e = st[fit::NUM_EXP];
    let r = add_norm(st[fit::NUM], st[fit::NUM_EXP], mant2, e2, &mut num_e);
    st[fit::NUM_EXP] = num_e;
    st[fit::NUM] = r;

    let m3 = (v as i32).wrapping_mul(p).wrapping_mul(2);
    let n3 = if m3 == 0 { 0u16 } else { norm_scan(m3) as u16 };
    let e3 = (ex as u16 as i32).wrapping_sub(n3 as i32).wrapping_add(0xf) as i16;
    let mant3 = (((m3 as u32) << (n3 as u32 & 0x1f)) as i32 >> 16) as i16;
    let mut den_e = st[fit::DEN_EXP];
    let den = add_norm(st[fit::DEN], st[fit::DEN_EXP], mant3, e3, &mut den_e);
    st[fit::DEN_EXP] = den_e;
    st[fit::DEN] = den;

    if den > 0 {
        let mut est_e = st[fit::EST_EXP];
        let q = div_norm(
            (st[fit::NUM] as i32) << 16,
            st[fit::NUM_EXP],
            den,
            st[fit::DEN_EXP],
            &mut est_e,
        );
        st[fit::EST_EXP] = est_e;
        st[fit::EST] = q;
    }
}

/// Decide whether the fundamental estimate is an octave too high, and halve
/// it if so.
///
/// A harmonic comb at twice the true fundamental still lands on real
/// harmonics, so the estimate can lock an octave high. This routine compares
/// the energy [`sum_bands`] collects from `tail` at the candidate spacing
/// (`E_cand`, step exponent 6) with the energy at half that spacing
/// (`E_half`, exponent 5) and, weighing the pitch history, either keeps
/// `pitch` or returns `pitch / 2` rounded.
///
/// - `pitch` is the candidate, `tail` the 32-word vector the band sums are
///   taken over, and `spec` the magnitude-squared spectrum (used only by
///   [`pitch_gate_score`]).
/// - `prev_d` is the previous frame's pitch, `prev_b` the tracker's smoothed
///   pitch, `prev_a` its predicted pitch and `prev_c` whichever of the
///   smoothed and previous pitch the caller selected. `stable_run` is the
///   tracker's stable-run count, `confidence` its prediction confidence and
///   `prev_ratio` the previous frame's voicing ratio; a zero `enable` (the
///   caller passes the previous voicing bitmap) disables the `prev_ratio`
///   test.
/// - `*ratio` receives the voicing ratio (Q15, small is voiced) at whichever
///   spacing was chosen.
///
/// Flow:
///
/// 1. A candidate above `0x199a` that [`pitch_gate_score`] scores rather than
///    rejects is kept outright, with that score as the ratio.
/// 2. Otherwise the ratio at the candidate spacing comes from
///    [`unvoiced_ratio`], and a candidate at or below `0x0ccc` is kept
///    without further tests.
/// 3. The energy tests all have the shape `k·E_half > E_cand` with `k` an
///    unsigned Q16 fraction. They are evaluated on the normalised mantissas:
///    `m_half·k`, shifted with saturation by the exponent gap less one,
///    against half the candidate mantissa.
///    * **Strict test**, `k = 0x8a60` (0.54), tried only when `E_half`'s
///      exponent is at most `E_cand`'s plus one. If it passes, the candidate
///      is halved when it disagrees with the smoothed pitch
///      (`pitch < 0.85·prev_b` or `prev_b < 0.87·pitch`; `0xd99a`, `0xde9c`)
///      — unless `stable_run > 2` and the previous pitch lies within
///      `[0.909, 1.11]` of the candidate (`0xe8ba`, `0xe666`), which sends
///      the decision on to the main test.
///    * **Main test**, `k = 0xe8ba` (0.909). If it passes, one of three
///      follow-ups applies. When `enable` is set and `prev_ratio` is below
///      either the new ratio or `0x199a`: halve if `pitch / 2` is closer to
///      `prev_c` than `pitch` is. Otherwise, with `confidence` below
///      `0x0ccd`: halve if the test also passes at `k = 0xb6dc` (0.714).
///      Otherwise: halve if `E_half > (1.4 - 0.3·confidence)·E_cand` (the
///      `0x599a0000 - confidence·0x2666` term) and `pitch / 2` is closer to
///      `prev_a`.
///    * **Final test**, reached whenever nothing above halved: halve if
///      `stable_run >= 3`, `E_half >= E_cand`, and `pitch / 2` is closer to
///      `prev_c`.
/// 4. On halving, the ratio is re-evaluated at the half spacing and
///    `(pitch + 1) >> 1` is returned; otherwise `pitch` is returned
///    unchanged.
///
/// Reference routine: `0x1031b980`.
fn pitch_halve_decision(
    ratio: &mut i16,
    pitch: i32,
    tail: &[i16],
    spec: &[i32],
    prev_a: i16,
    confidence: i16,
    stable_run: i16,
    prev_b: i16,
    prev_c: i16,
    prev_d: i16,
    prev_ratio: i16,
    enable: i16,
) -> u16 {
    let sv = pitch as i16;

    if sv > 0x199a {
        let gate = pitch_gate_score(spec, sv, -3) as i16;
        if gate >= 0 {
            *ratio = gate;
            return pitch as u16;
        }
    }

    // Energy at the candidate spacing.
    let s1 = sum_bands(tail, sv, 6, 0x40);
    let sh1 = if s1 == 0 { 0u16 } else { norm_bsr(s1) as u16 };
    let v1 = ((s1 as u32) << (sh1 as u32 & 0x1f)) as i32;
    let u2 = sh1.wrapping_neg(); // zero-extended -shift
    let m1 = ((v1 >> 16) as u16) as i16;
    let score = unvoiced_ratio(m1, u2 as i16, tail, sv, 6) as i16;

    if sv <= 0xccc {
        *ratio = score;
        return pitch as u16;
    }

    // Energy at half the candidate spacing.
    let s2 = sum_bands(tail, sv, 5, 0x40);
    let sh2 = if s2 == 0 { 0u16 } else { norm_bsr(s2) as u16 };
    let v2 = ((s2 as u32) << (sh2 as u32 & 0x1f)) as i32;
    let u3 = sh2.wrapping_neg();
    let m2 = ((v2 >> 16) as u16) as i16;

    let exp_gap = (u3 as i32) - (u2 as i32) - 1;
    let half = ((m1 as i32) << 16) >> 1; // E_cand / 2

    // The result of the whole decision: `true` selects the halved pitch.
    let halve = 'decide: {
        // Strict first test. The two exponents are compared as signed 16-bit
        // words; comparing the zero-extended words instead would make this
        // branch unreachable.
        if ((u3 as i16) as i32) <= ((u2 as i16).wrapping_add(1) as i32)
            && shl_sat((m2 as i32).wrapping_mul(0x8a60), exp_gap as i16) > half
        {
            let mut fall_through = true;
            if stable_run > 2 {
                let c1 =
                    high16(((sv as i32) << 16).wrapping_sub((prev_d as i32).wrapping_mul(0xe666)));
                if c1 >= 0 {
                    let c2 = high16(
                        (sv as i32)
                            .wrapping_mul(0xe8ba)
                            .wrapping_sub((prev_d as i32) << 16),
                    );
                    if c2 <= 0 {
                        fall_through = false; // straight to the main test
                    }
                }
            }
            if fall_through {
                let d1 =
                    high16(((sv as i32) << 16).wrapping_sub((prev_b as i32).wrapping_mul(0xd99a)));
                if d1 < 0 {
                    break 'decide true;
                }
                let d2 = high16(
                    (sv as i32)
                        .wrapping_mul(0xde9c)
                        .wrapping_sub((prev_b as i32) << 16),
                );
                if d2 > 0 {
                    break 'decide true;
                }
            }
        }

        // Main test at 0.909. Every branch that does not accept falls through
        // to the final test below — none of them returns "keep" directly.
        if shl_sat((m2 as i32).wrapping_mul(0xe8ba), exp_gap as i16) > half {
            if (prev_ratio < score || prev_ratio < 0x199a) && enable != 0 {
                if closer_halved(sv, prev_c) {
                    break 'decide true;
                }
            } else if confidence < 0xccd {
                // Low `confidence`: a fixed factor of 0.714.
                if shl_sat((m2 as i32).wrapping_mul(0xb6dc), exp_gap as i16) > half {
                    break 'decide true;
                }
            } else {
                // Otherwise the factor falls as `confidence` rises.
                let t = shl_sat((m2 as i32) << 16, exp_gap as i16);
                let thr =
                    high16(0x599a_0000i32.wrapping_sub((confidence as i32).wrapping_mul(0x2666)))
                        as i32
                        * (m1 as i32)
                        * 2;
                if t > thr && closer_halved(sv, prev_a) {
                    break 'decide true;
                }
            }
        }

        // Final test at 1.0, only for a run of stable-pitch frames.
        if stable_run < 3 {
            break 'decide false;
        }
        if shl_sat((m2 as i32) << 16, exp_gap as i16) < half {
            break 'decide false;
        }
        closer_halved(sv, prev_c)
    };

    if halve {
        *ratio = unvoiced_ratio(m2, u3 as i16, tail, sv, 5) as i16;
        return (((((sv as i32) << 16) >> 1).wrapping_add(0x8000)) >> 16) as u16;
    }
    *ratio = score;
    pitch as u16
}

/// The pitch-consistency comparison [`pitch_halve_decision`] repeats: is the
/// *halved* candidate closer to `prev` than the candidate itself?
///
/// Both differences are formed at Q16 and taken through an absolute value
/// that maps `0x80000000` to `0x7fffffff`, as in the reference.
#[inline]
fn closer_halved(sv: i16, prev: i16) -> bool {
    let p = (prev as i32) << 16;
    let a = ((((sv as i32) << 16) >> 1).wrapping_sub(p)).saturating_abs();
    let b = (((sv as i32) << 16).wrapping_sub(p)).saturating_abs();
    a < b
}

/// Reject an implausible pitch candidate, or score it.
///
/// Two energy ratios have to hold before the candidate is scored at all:
///
/// 1. the energy collected by the harmonic-band walk at spacing `pitch`
///    ([`band_energy_walk`] with `num = 0x10000`, i.e. bands offset by
///    `0x10000/pitch` widths) must exceed `0.909` (`0xe8ba` in Q16) of the
///    plain spectral sum from the bin just below the first band
///    (`start − 0.375·width`, the `0x6000` Q15 constant taken at `sh − 7`) up to
///    bin `0x7f`;
/// 2. that same plain sum must exceed `0.1` (`0x1998` in Q16) of the sum taken
///    from half a harmonic spacing plus one bin up to `0x7f`.
///
/// Either failing returns `-1`. Otherwise the walk is repeated with
/// `num = pitch` (offset one whole width) and the result is turned into
/// `1 − ratio` against the second sum by [`one_minus_ratio`] — a Q15 measure of
/// how much of the band's energy is *not* explained by the harmonic comb, which
/// is the shape the voicing measures downstream consume.
///
/// Domain: `pitch` and `sh` have to keep the whole walk inside the 129-bin
/// spectrum — both derived bin indices in `0 ..= 0x7f` and the band width
/// positive. The reference indexes unguarded.
///
/// Reference routine: `0x1031b280`.
fn pitch_gate_score(spec: &[i32], pitch: i16, sh: i16) -> i32 {
    let mut e1: i16 = 0;
    let mut start: i32 = 0;
    let m1 = band_energy_walk(&mut e1, spec, 0x10000, pitch, sh, &mut start);

    // Bin just below the first band: 0.375 of a band width back from `start`.
    let back = shift32((pitch as i32).wrapping_mul(0x6000), sh.wrapping_sub(7));
    let idx1 = high16(start.wrapping_sub(back)) as u16;

    let mut e2: i16 = 0;
    let m2 = sum_mant_exp(
        &spec[(idx1 as i16) as usize..],
        (0x80i32 - idx1 as i32) as i16,
        &mut e2,
    );

    let lhs = shift32(up16(m1), e1.wrapping_sub(e2));
    if lhs.wrapping_sub((m2 as i32).wrapping_mul(0xe8ba)) <= 0 {
        return -1;
    }

    // Half a harmonic spacing, plus one bin.
    let idx2 = high16(shift32(up16(pitch), sh.wrapping_sub(8)).wrapping_add(0x10000)) as u16;
    let mut e3: i16 = 0;
    let m3 = sum_mant_exp(
        &spec[(idx2 as i16) as usize..],
        (0x80i32 - idx2 as i32) as i16,
        &mut e3,
    );

    let lhs2 = shift32(up16(m2), e2.wrapping_sub(e3));
    if lhs2.wrapping_sub((m3 as i32).wrapping_mul(0x1998)) <= 0 {
        return -1;
    }

    let mut e4: i16 = 0;
    let mut start2: i32 = 0;
    let m4 = band_energy_walk(&mut e4, spec, pitch as i32, pitch, sh, &mut start2);
    one_minus_ratio(m4, e4, m3, e3) as i32
}

/// Sum a 32-bit spectrum over successive harmonic bands.
///
/// The harmonic spacing is `width = (den << 9) · 2^sh` in Q16 bins. The walk
/// starts at `1.0 - width/4` plus `q = num/den` whole widths, and
/// `*start_out` records that Q16 position. From there it sums the bins of
/// one half-width, skips the next half-width, and repeats: each band is the
/// central half of a harmonic's band, moved up one bin. Once a band's upper
/// edge passes bin `0x80` the loop stops, and the bins from that band's
/// lower edge up to bin `0x80` are added in one final block. The 64-bit
/// total is normalised and returned as a mantissa with `*exp_out = -shift`.
///
/// Domain: the walk must start at a non-negative bin, so `den`, `sh` and `num`
/// have to keep the Q16 position positive; the reference indexes unguarded.
///
/// Reference routine: `0x1031bed0`.
fn band_energy_walk(
    exp_out: &mut i16,
    table: &[i32],
    num: i32,
    den: i16,
    sh: i16,
    start_out: &mut i32,
) -> i16 {
    let q = div32(num, den) as u16;
    let width = shift32((den as i32) << 9, sh);
    let half = width >> 1;
    let quarter = width >> 2;
    let mut acc32 = if quarter == i32::MIN {
        i32::MAX
    } else {
        quarter.wrapping_neg()
    }
    .wrapping_add(0x10000);
    if (q as i16) > 0 {
        acc32 = acc32.wrapping_add((q as i32).wrapping_mul(width));
    }

    let mut pos = high16(acc32) as u16;
    *start_out = acc32;
    acc32 = acc32.wrapping_add(half);
    let mut next = high16(acc32) as u16;
    let mut span = next.wrapping_sub(pos);

    let (mut lo, mut hi) = (0u32, 0i32);
    while (next as i16) <= 0x80 {
        if (span as i16) > 0 {
            let base = (pos as i16) as i32 as usize;
            for &bin in &table[base..base + span as usize] {
                acc64(&mut lo, &mut hi, bin as u32);
            }
        }
        let mid = acc32.wrapping_add(half);
        acc32 = mid.wrapping_add(half);
        pos = high16(mid) as u16;
        next = high16(acc32) as u16;
        span = next.wrapping_sub(pos);
    }
    if (pos as i16) < 0x80 {
        let cnt = 0x80u16.wrapping_sub(pos);
        if (cnt as i16) > 0 {
            let base = (pos as i16) as i32 as usize;
            for &bin in &table[base..base + cnt as usize] {
                acc64(&mut lo, &mut hi, bin as u32);
            }
        }
    }

    let (s, low) = norm64_align(lo, hi as u32);
    *exp_out = -s;
    high16(low)
}

/// Score a band's energy against a harmonic step and against half that step,
/// and return the better-scoring numerator and denominator.
///
/// Two candidate fundamentals are scored by the same ratio. For a candidate
/// the numerator is [`sum_bands`] — the energy captured by bands spaced at
/// the candidate's harmonic step — and the denominator is [`sum_i16`] over
/// the tail of the 32-word energy vector `v` from that candidate's start bin,
/// i.e. the total energy the bands are competing for. Both are normalised to
/// (mantissa, exponent) pairs.
///
/// Candidate 1 is `step` at band exponent 6, starting at bin `start1`.
/// Candidate 2 is the **same `step` at exponent 5** — half the band spacing,
/// therefore half the fundamental and twice the pitch period — starting at bin
/// `start2`. Candidate 2 is only considered at all when `step > 0x0ccd`; below
/// that the fundamental is already low enough that halving it is not a
/// plausible alternative.
///
/// The choice is a cross-multiplied ratio comparison,
/// `num2·den1 > num1·den2` via [`mant_exp_gt`], evaluated entirely in block
/// floating point: each product is doubled, normalised, and carries the sum of
/// its two operands' exponents less its own normalisation shift. The winner's
/// numerator and denominator are written out as mantissa/exponent pairs for the
/// caller to divide.
///
/// Domain: `start1`/`start2` in `0..=0x20`; `v` must hold at least 32 words.
///
/// Reference routine: `0x1031c420`.
pub(crate) fn pick_pitch_by_band_ratio(
    num: &mut i16,
    num_exp: &mut i16,
    den: &mut i16,
    den_exp: &mut i16,
    v: &[i16],
    step: i32,
    start1: i32,
    start2: i32,
) {
    let n1 = 0x20i32.wrapping_sub(start1) as i16;
    let (den1, den1_e) = norm_pair(sum_i16(&v[(start1 as i16) as usize..], n1));
    let (num1, num1_e) = norm_pair(sum_bands(v, step as i16, 6, 0x40));

    if (step as i16) > 0x0ccd {
        let n2 = 0x20i32.wrapping_sub(start2) as i16;
        let (den2, den2_e) = norm_pair(sum_i16(&v[start2 as usize..], n2));
        let (num2, num2_e) = norm_pair(sum_bands(v, step as i16, 5, 0x40));

        let p2 = (num2 as i32).wrapping_mul(den1 as i32).wrapping_mul(2);
        let p1 = (den2 as i32).wrapping_mul(num1 as i32).wrapping_mul(2);
        let s2 = if p2 == 0 { 0 } else { norm_bsr(p2) as u16 } as i16;
        let s1 = if p1 == 0 { 0 } else { norm_bsr(p1) as u16 } as i16;
        let m2 = (((p2 as u32) << (s2 as u32 & 0x1f)) as i32 >> 16) as i16;
        let m1 = (((p1 as u32) << (s1 as u32 & 0x1f)) as i32 >> 16) as i16;
        let e2 = num2_e.wrapping_sub(s2).wrapping_add(den1_e);
        let e1 = den2_e.wrapping_sub(s1).wrapping_add(num1_e);

        if mant_exp_gt(m2, e2, m1, e1) {
            *num = num2;
            *num_exp = num2_e;
            *den = den2;
            *den_exp = den2_e;
            return;
        }
    }

    *num = num1;
    *num_exp = num1_e;
    *den = den1;
    *den_exp = den1_e;
}

/// Pick one of five pitch candidates and return it doubled.
///
/// `cand` and `err` are the per-slot candidates and their errors, `idx` the
/// slot being coded, `alt` a fallback slot and `target` the pitch the choice
/// is steered towards. Three rules are tried in order:
///
/// 1. If `idx >= 1` and [`octave_pair_gate`] finds slot `idx` an octave below
///    a more reliable slot `idx - 1`, take `cand[idx]` doubled (wrapping in
///    16 bits), so the common tail returns four times the candidate.
/// 2. Otherwise, if `err[idx]` is at most `0x3333` (0.4), take `cand[idx]`.
/// 3. Otherwise try slot `alt`; if its error is `0x3333` or more, the slot
///    with the smallest error (the earliest on a tie); and if that error is
///    still `0x3333` or more, ignore the errors and take the candidate
///    closest in value to `target` (again the earliest on a tie).
///
/// The tail doubles the chosen value with saturation and returns it
/// sign-extended.
///
/// Domain: `idx` and `alt` in `0..5`, and `err` must be readable at
/// `idx + 1` when `idx >= 1`. The packer passes `idx` 1 or 2.
///
/// Reference routine: `0x10310540`.
pub(crate) fn pitch_select(cand: &[i16], err: &[i16], target: i16, idx: i16, alt: i16) -> i32 {
    let chosen: i16;
    'done: {
        if idx >= 1 {
            let i = idx as usize;
            if octave_pair_gate(err[i + 1], err[i], err[i - 1], cand[i], cand[i - 1]) != 0 {
                chosen = (((cand[i] as i32) << 17) >> 16) as i16;
                break 'done;
            }
        }
        let i = idx as usize;
        if err[i] > 0x3333 {
            let mut j = alt;
            if err[alt as usize] >= 0x3333 {
                j = 0;
                for k in 1..5i16 {
                    if err[k as usize] < err[j as usize] {
                        j = k;
                    }
                }
            }
            if err[j as usize] >= 0x3333 {
                let mut best = 0i16;
                for k in 1..5i16 {
                    let dk = (cand[k as usize] as i32).wrapping_sub(target as i32).abs();
                    let db = (cand[best as usize] as i32)
                        .wrapping_sub(target as i32)
                        .abs();
                    if dk < db {
                        best = k;
                    }
                }
                chosen = cand[best as usize];
            } else {
                chosen = cand[j as usize];
            }
        } else {
            chosen = cand[i];
        }
    }
    shl_sat((chosen as i32) << 16, 1) >> 16
}

/// Test whether a slot's pitch candidate is an octave below the previous
/// slot's and the previous slot is the more reliable. Returns 0 or 1.
///
/// The caller passes the errors of slots `idx + 1`, `idx` and `idx - 1` as
/// `err_hi`, `err_mid` and `err_lo`, and the candidates of slots `idx` and
/// `idx - 1` as `cand` and `cand_lo`. The gate is 1 when `err_lo` is below
/// `0x199a` (0.2) and below half of both `err_mid` and `err_hi`, and
/// `|cand - cand_lo/2| < cand_lo/8`. All comparisons are made in Q16, and the
/// absolute value maps `0x80000000` to `0x7fffffff`.
///
/// Reference routine: `0x10310680`.
fn octave_pair_gate(err_hi: i16, err_mid: i16, err_lo: i16, cand: i16, cand_lo: i16) -> u32 {
    if err_lo < 0x199a
        && (err_lo as i32).wrapping_mul(0x10000) < (((err_mid as i32) << 16) >> 1)
        && (err_lo as i32).wrapping_mul(0x10000) < (((err_hi as i32) << 16) >> 1)
    {
        let mut v = (cand as i32)
            .wrapping_mul(0x10000)
            .wrapping_sub(((cand_lo as i32) << 16) >> 1);
        if v < 0 {
            v = if v == i32::MIN {
                0x7fff_ffff
            } else {
                v.wrapping_neg()
            };
        }
        if v < (((cand_lo as i32) << 16) >> 3) {
            return 1;
        }
    }
    0
}
