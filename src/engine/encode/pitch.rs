//! Pitch estimation: tracking, harmonic least-squares refinement, and the
//! octave-error (halving / doubling) tests.

use crate::engine::bfp::{
    add_norm, div32, div32_sat15, div_norm, mant_exp_gt, one_minus_ratio, ratio_percent,
    sum_mant_exp, unvoiced_ratio,
};
use crate::engine::fixed::{
    acc64, high16, norm64_align, norm_bsr, norm_bsr_or_zero, norm_pair, norm_scan,
    norm_scan_or_zero, shift32, shl_sat, up16,
};
use crate::engine::vector::{argmax, sum_bands, sum_i16};

/// One frame of the pitch tracker: refine, guard against octave
/// errors, update the level tracker, and publish a smoothed pitch/voicing pair.
///
/// `track` is the seven-word level-tracker state that [`level_track_update`]
/// ([`level_track_update`]) owns; only words 2, 4, 5 and 6 are read here (`+0x04`,
/// `+0x08`, `+0x0a`, `+0x0c`). `par` is a ten-word parameter block holding two
/// three-deep histories:
///
/// | word | 0 | 1 | 2 | 3 | 4 |
/// |---|---|---|---|---|---|
/// | pitch | current | smoothed | previous | −2 | −3 |
///
/// | word | 5 | 6 | 7 | 8 | 9 |
/// |---|---|---|---|---|---|
/// | voicing | current | smoothed | previous | −2 | −3 |
///
/// Flow:
///
/// 1. Both histories shift down one frame (`[4]←[2]`, `[3]←[1]`, `[2]←[0]` and
///    `[9]←[7]`, `[8]←[6]`, `[7]←[5]`), oldest first so nothing is clobbered.
/// 2. `first` clearing the voiced-run counter (`track[6]`) is what makes the
///    search window widen at the start of an utterance: the lag search floor
///    handed to [`refine_pitch_by_harmonics`] is 4 by default,
///    5 once three voiced frames have accumulated and either the tracked or the
///    previous level is at least `0x2000`, and 6 when **both** are at least
///    `0x2400`. A steadier, louder talker is trusted to have a higher pitch, so
///    the low lags are excluded and octave-low errors become impossible. Note
///    the ordering: the history has already shifted, so the "previous level"
///    this reads at `par[2]` is the `par[0]` the caller passed in.
/// 3. The refined value is clamped to `[0x666, 0x3e00]` — the codec's pitch
///    range in its internal log-lag units.
/// 4. [`pitch_halve_decision`] applies the octave-error guard
///    and also returns the frame's voicing ratio in `par[5]`.
/// 5. [`level_track_update`] advances the level tracker from the
///    new pitch, voicing and their previous values.
/// 6. The smoothed outputs `par[1]` (pitch) and `par[6]` (voicing) are chosen
///    by a three-way rule on the current and previous voicing:
///    * current voicing above `0x3333` and previous below it → **jump**: adopt
///      the previous values outright, so the tracker re-locks on an onset;
///    * previous voicing high while the current is low, or a previous voicing
///      above `0x199a` that is more than twice the current → **hold**: keep the
///      new values;
///    * otherwise **average** the current and previous of each.
///
/// The return value is the low half of [`pitch_halve_decision`]'s; the average
/// path leaves the sign fill of the previous voicing in the high half, which is
/// a compiler artefact of the halving there and is never read by a caller.
///
/// Domain: `corr` must be long enough for the harmonic walk (the reference reads
/// past `n = 0x20`; 1024 words is ample) and `spec` is the 129-bin
/// magnitude-squared spectrum.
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
    for k in (5..=7).rev() {
        par[k - 3] = par[k - 5];
        par[k + 2] = par[k];
    }

    if first == 0 {
        track[6] = 0;
    }

    let mut lo: i16 = 4;
    if track[6] > 2 {
        if track[2] < 0x2400 || par[2] < 0x2400 {
            if track[2] > 0x1fff && par[2] > 0x1fff {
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

    let alt = if track[6] < 1 { track[2] } else { par[2] };

    let mut ratio = par[5];
    let ret = pitch_halve_decision(
        &mut ratio,
        pitch as i32,
        corr,
        spec,
        track[4],
        track[5],
        track[6],
        track[2],
        alt,
        par[2],
        par[7],
        first,
    );
    par[5] = ratio;
    par[0] = ret as i16;
    *flag_out = 0;

    level_track_update(track, par[0], par[5], par[2], par[7]);

    let cur_v = par[5];
    let prev_v = par[7];
    if cur_v > 0x3333 && prev_v < 0x3333 {
        par[6] = prev_v;
        par[1] = par[2];
        return ret as u32;
    }
    if (prev_v < 0x3334 || cur_v > 0x3332) && (prev_v < 0x199b || (prev_v >> 1) <= cur_v) {
        par[1] = ((par[2] as i32).wrapping_add(par[0] as i32) >> 1) as i16;
        par[6] = ((cur_v as i32).wrapping_add(prev_v as i32) >> 1) as i16;
        // The high half is the sign fill of `prev_v` that the compiler left in
        // `edx:eax` after the halving; no caller looks at it.
        return (((prev_v >> 15) as u16 as u32) << 16) | ret as u32;
    }
    par[1] = par[0];
    par[6] = cur_v;
    ret as u32
}

/// Update the seven-word adaptive background-level tracker.
///
/// State layout: `[0]` mantissa and `[1]` exponent of the tracked level, `[2]`
/// a slow 0.3/0.7 smoothing of the input, `[3]` a 0.02/0.98 leak, `[4]` the
/// published level, `[5]` a decayed copy of it, `[6]` a hangover counter of
/// consecutive frames in which the input stayed within 0.6 of `ref_level`.
///
/// When the frame looks quiet and stationary (`a` and `c` both below 0.2, and
/// the input within 0.6 of `ref_level`) the tracker latches onto the current
/// input; otherwise it decays the stored level by 0.8. The published value is
/// clamped to `[0x666, 0x3e00]`, i.e. roughly 0.05 to 0.49 of full scale.
///
/// The multiplier constants (`0x999a`, `0xcccc`, `0xe666`, `0xb334`, `0xa3d8`,
/// `0xfae2`) are *unsigned* Q16 fractions — 0.6, 0.8, 0.9, 0.7, 0.64, 0.98 —
/// not negative Q15 values.
///
/// Reference routine: `0x1031c0c0`.
fn level_track_update(st: &mut [i16], level: i16, a: i16, ref_level: i16, c: i16) {
    let mut smooth = st[2];
    let mut leak = st[3];
    let mut pub_level = st[4];

    if a < 0xccd {
        smooth = ((((level as i32).wrapping_mul(0x4ccc))
            .wrapping_add((smooth as i32).wrapping_mul(0xb334)) as u32)
            >> 16) as i16;
    }

    let d = (level as i32)
        .wrapping_shl(16)
        .wrapping_sub((ref_level as i32).wrapping_shl(16));
    let mag = if d < 0 {
        if d as u32 == 0x8000_0000 {
            0x7fff_ffff
        } else {
            d.wrapping_neg()
        }
    } else {
        d
    };
    let thr = (level as i32).wrapping_mul(0x999a) >> 2;
    let hang = if mag < thr { st[6].wrapping_add(1) } else { 0 };

    let mant;
    let exp;
    let decayed;
    if a < 0x199a && c < 0x199a && mag < thr {
        let sh: i16 = if d == 0 { 0 } else { norm_scan(d) as i16 };
        mant = (((d as u32) << (sh as u32 & 0x1f)) >> 16) as i16;
        exp = -sh;
        decayed = 0x7fff;
        leak = (((((level as i32).wrapping_mul(0xa3d8) >> 5)
            .wrapping_add((leak as i32).wrapping_mul(0xfae2)))
        .wrapping_add(0x8000) as u32)
            >> 16) as i16;
        pub_level = level;
    } else {
        let u = (st[0] as i32).wrapping_mul(0xcccc);
        let sh: i16 = if u == 0 { 0 } else { norm_scan(u) as i16 };
        exp = st[1].wrapping_sub(sh);
        mant = (((u as u32) << (sh as u32 & 0x1f)) >> 16) as i16;
        decayed = (((st[5] as i32).wrapping_mul(0xe666) as u32) >> 16) as i16;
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

    let acc = ((pub_level as i32).wrapping_mul(0xe666)).saturating_add(scaled);
    let acc = ((leak as i32).wrapping_mul(0xcccc) >> 3).saturating_add(acc);

    let mut out = (acc >> 16) as i16;
    if out < 0x3e01 {
        if out < 0x666 {
            out = 0x666;
        }
    } else {
        out = 0x3e00;
    }

    st[4] = out;
    st[5] = decayed;
    st[1] = exp;
    st[2] = smooth;
    st[0] = mant;
    st[3] = leak;
    st[6] = hang;
}

/// Refine a fundamental by weighted least squares over its
/// harmonics.
///
/// The seed is the largest value of `corr[lo..n]` ([`argmax`]) refined to
/// sub-bin resolution by the three-point parabolic fit of [`parabolic_peak`];
/// normalising it gives the fundamental as `(mantissa, 15 - shift)`.
///
/// Harmonics `k = 1, 2, …` are then walked. [`band_edges`] projects the current
/// fundamental estimate to harmonic `k` and returns a four-word window
/// `[lo0, hi0, lo1, hi1]`; it reports 1 — and the walk stops — once the
/// predicted harmonic runs past bin `n`. Inside the window:
///
/// * from `k = 2` on, the local peak is re-found by [`argmax`] +
///   [`parabolic_peak`] over `corr[lo1..=hi1]`, so each harmonic contributes
///   its *own* measured position rather than the predicted one;
/// * [`sum_i16`] over `corr[lo0..=hi0]` and over `corr[lo1..=hi1]` feeds
///   [`ratio_percent`], giving a per-harmonic confidence in percent;
/// * [`update_ratio_accum`] folds `(k, confidence, measured position)` into a
///   running `Σ k·w·p / Σ k²·w` — the closed-form weighted least-squares
///   estimate of the fundamental — and writes the new estimate straight back
///   into the accumulator's first two words, so the next harmonic is projected
///   from the refined value.
///
/// At most 15 harmonics are used. The answer is returned as the mantissa
/// requantised by the accumulated exponent less 6.
///
/// The exponent handed to [`band_edges`] is assembled from two adjacent stack
/// words and its high half is *uninitialised* on the first pass; [`band_edges`]
/// only ever reads the low 16 bits, so the value is harmless. Verified by
/// mutation: substituting the high half changes nothing.
///
/// Reference routine: `0x1031b7b0`.
fn refine_pitch_by_harmonics(corr: &[i16], lo: i16, n: i16) -> i16 {
    // `argmax` runs over `corr + 2*lo`, so its index is relative to `lo`.
    let peak = argmax(&corr[lo as usize..], n.wrapping_sub(lo)).wrapping_add(lo);
    let v = parabolic_peak(peak, corr, n);
    let s = norm_bsr_or_zero(v) as i16;

    // st[0..10]: fundamental mantissa/exponent, per-harmonic confidence pair,
    // per-harmonic position pair, and the two accumulators.
    let mut st = [0i16; 10];
    st[0] = high16(v.wrapping_shl(s as u32 & 0x1f));
    st[1] = 0xf - s;
    st[4] = st[0];
    st[5] = st[1];

    let mut edges = [0i16; 4];
    let mut k: i16 = 1;
    loop {
        let exp = ((st[2] as u16 as u32) << 16 | st[1] as u16 as u32) as i32;
        if band_edges(&mut edges, st[0], exp, k, n) == 1 {
            break;
        }
        let width1 = edges[3].wrapping_sub(edges[2]).wrapping_add(1);
        if k > 1 {
            let p = argmax(&corr[edges[2] as usize..], width1).wrapping_add(edges[2]);
            let v = parabolic_peak(p, corr, n);
            let s = norm_bsr_or_zero(v) as i16;
            st[5] = 0xf - s;
            st[4] = high16(v.wrapping_shl(s as u32 & 0x1f));
        }
        let width0 = edges[1].wrapping_sub(edges[0]).wrapping_add(1);
        let s0 = sum_i16(&corr[edges[0] as usize..], width0);
        let s1 = sum_i16(&corr[edges[2] as usize..], width1);
        let mut e: i16 = 0;
        st[2] = ratio_percent(s1 as u32, s0, &mut e);
        st[3] = e;
        update_ratio_accum(k, &mut st);

        k = k.wrapping_add(1);
        if k >= 0x10 {
            break;
        }
    }

    high16(shift32(up16(st[0]), st[1].wrapping_sub(6)))
}

/// Turn a normalised fundamental into the four band edges of a
/// harmonic group, reporting whether the group is usable.
///
/// `w0` (plus a half-LSB bias) is normalised, scaled by `scale` and requantised
/// to exponent `exp`; `out[1]` is the centre. If that centre is below
/// `floor`, the routine also emits `out[0]` (centre less one full step, +1),
/// `out[2]` (less half a step, +1) and `out[3]` (the upper edge), all derived
/// by nudging the *normalised* value by ±0x40000000 / 0x20000000 — that is, by
/// ±1 and ±1/2 in units of the current block exponent — and rescaling.
///
/// Returns 1 if the band is to be used, 0 if the derived edges collapsed
/// (`out[3] >= out[2]`, i.e. the interval is empty). Ghidra types the return
/// `undefined4`; it is a boolean.
///
/// Reference routine: `0x1031b410`.
fn band_edges(out: &mut [i16], scale: i16, exp: i32, w0: i16, floor: i16) -> u32 {
    let v = (w0 as i32).wrapping_mul(0x10000).wrapping_add(0x8000);
    let e = norm_scan_or_zero(v) as u16 as u32;
    let mut norm = ((v as u32) << (e & 0x1f)) as i32;
    let q = 0xfu32.wrapping_sub(e) & 0xffff;
    let sh = (exp.wrapping_sub(0xf).wrapping_add(q as i32)) as i16;
    let k = scale as i32;

    let centre = high16(shift32(
        (high16(norm) as i32).wrapping_mul(k).wrapping_mul(2),
        sh,
    ));
    out[1] = centre;
    if centre >= floor {
        return 1;
    }

    let step = (q as u32).wrapping_neg() as i16;

    norm = norm.wrapping_add(shift32(0x4000_0000, step).wrapping_mul(-2));
    out[0] = high16(shift32(
        (high16(norm) as i32).wrapping_mul(k).wrapping_mul(2),
        sh,
    ))
    .wrapping_add(1);

    norm = norm.wrapping_add(shift32(0x2000_0000, step));
    out[2] = high16(shift32(
        (high16(norm) as i32).wrapping_mul(k).wrapping_mul(2),
        sh,
    ))
    .wrapping_add(1);

    let top = shift32(0x4000_0000, step).wrapping_add(norm);
    let hi = high16(shift32(
        (high16(top) as i32).wrapping_mul(k).wrapping_mul(2),
        sh,
    ));
    out[3] = hi;
    if out[2] <= hi {
        return 0;
    }
    1
}

/// Refine a spectral peak to sub-bin resolution by fitting a
/// parabola to the peak bin and its two neighbours.
///
/// Returns the interpolated position as a Q15 fraction of a bin
/// (`(pos << 15) * 2`, i.e. Q16 in a 32-bit word). The peak is nudged inward
/// when it sits on either end of the array. If the fitted parabola is not
/// concave (the second difference is non-negative) the integer bin is
/// returned unchanged; otherwise the offset is `(y[-1] - y[+1]) / (2 * d2)`,
/// clamped to ±0x7fff by [`div32_sat15`] — which also covers the case of a
/// second difference too small to be represented, since it returns the clamp
/// without dividing.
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

/// One step of a running ratio of two block-floating-point
/// accumulators.
///
/// `st` is a ten-word state: `[0]`/`[1]` the ratio and its exponent, `[2]`/`[3]`
/// and `[4]`/`[5]` two input gains, `[6]`/`[7]` the numerator accumulator and
/// `[8]`/`[9]` the denominator accumulator.
///
/// Each call folds a new sample `x` in: `x·st[2]` is normalised, then scaled by
/// `st[4]` and accumulated into the numerator, while `x·st[2]·x` — the squared
/// term — is accumulated into the denominator. The ratio is only re-divided
/// when the denominator is strictly positive, which is the guard against
/// [`div_norm`]'s zero-divisor fault.
///
/// Reference routine: `0x1031b670`.
fn update_ratio_accum(x: i16, st: &mut [i16]) {
    let p = x as i32;

    let m1 = (st[2] as i32).wrapping_mul(p).wrapping_mul(2);
    let n1 = if m1 == 0 { 0u16 } else { norm_scan(m1) as u16 };
    let ex = st[3].wrapping_sub(n1 as i16).wrapping_add(0xf);
    let v = (((m1 as u32) << (n1 as u32 & 0x1f)) as i32 >> 16) as i16;

    let m2 = (st[4] as i32).wrapping_mul(v as i32).wrapping_mul(2);
    let n2 = if m2 == 0 { 0u16 } else { norm_scan(m2) as u16 };
    let e2 = st[5].wrapping_sub(n2 as i16).wrapping_add(ex);
    let mant2 = (((m2 as u32) << (n2 as u32 & 0x1f)) as i32 >> 16) as i16;
    let mut e7 = st[7];
    let r = add_norm(st[6], st[7], mant2, e2, &mut e7);
    st[7] = e7;
    st[6] = r;

    let m3 = (v as i32).wrapping_mul(p).wrapping_mul(2);
    let n3 = if m3 == 0 { 0u16 } else { norm_scan(m3) as u16 };
    let e3 = (ex as u16 as i32).wrapping_sub(n3 as i32).wrapping_add(0xf) as i16;
    let mant3 = (((m3 as u32) << (n3 as u32 & 0x1f)) as i32 >> 16) as i16;
    let mut e9 = st[9];
    let den = add_norm(st[8], st[9], mant3, e3, &mut e9);
    st[9] = e9;
    st[8] = den;

    if den > 0 {
        let mut e1 = st[1];
        let q = div_norm((st[6] as i32) << 16, st[7], den, st[9], &mut e1);
        st[1] = e1;
        st[0] = q;
    }
}

/// Decide whether the pitch estimate is an octave too high, and
/// halve it if so.
///
/// The classic MBE pitch-doubling error: a periodic waveform correlates just as
/// well at twice the true period, so the tracker can lock an octave high. This
/// function compares the harmonic energy collected at the candidate spacing
/// against the energy at *half* that spacing and, weighing several corroborating
/// signals, either keeps the candidate or returns `round(pitch/2)`.
///
/// - `pitch` is the candidate, `tail` the per-band energy vector the harmonic
///   sums are taken over, `spec` the magnitude-squared spectrum.
/// - `prev_a`, `prev_b`, `prev_c`, `prev_d` (`p5`, `p8`, `p9`, `p10`) are recent
///   pitch values the candidate is checked for consistency against;
///   `voiced_run` (`p7`) is the count of consecutive voiced frames, `p6` and
///   `p11` are level/confidence words, and `p12` enables the `p9` test.
/// - `*ratio` receives [`unvoiced_ratio`] evaluated at whichever
///   spacing was chosen — the voicing measure the caller goes on to use.
///
/// Flow:
///
/// 1. A confident candidate (`pitch > 0x199a`) that [`pitch_gate_score`]
///    ([`pitch_gate_score`]) does not reject is kept outright.
/// 2. [`sum_bands`] at exponent 6 gives the energy at the
///    candidate spacing, at exponent 5 the energy at half spacing. Both are
///    normalised; the comparison is always `E_half · k` against `E_cand/2`.
/// 3. `k = 0x8a60/0x8000 = 1.081` guards the first (strict) test, `0xe8ba`
///    (0.909) the main one, `0xb6dc` (0.714) the low-confidence one and `1.0`
///    the final one — so how much more energy the half-spacing must show
///    depends on how much the other evidence supports halving.
/// 4. The pitch-consistency tests all have the shape "is `pitch/2` closer to
///    the remembered pitch than `pitch` is", with the `0xe666` (0.9),
///    `0xe8ba` (0.909), `0xd99a` (0.85) and `0xde9c` (0.87) ratio windows
///    deciding whether the remembered value is close enough to be evidence.
/// 5. `0x599a0000 - p6·0x2666` is a level-dependent threshold: a louder `p6`
///    lowers the energy the half spacing must reach.
///
/// The returned value is only meaningful in its low 16 bits — the keep path
/// returns `pitch` zero-extended, the halve path a sign-extended `pitch/2`.
///
/// The reference stores its shift difference into the stack slot of `pitch`; per
/// SPEC §4.2 that is a reused slot, not a write to the caller's argument.
///
/// Reference routine: `0x1031b980`.
fn pitch_halve_decision(
    ratio: &mut i16,
    pitch: i32,
    tail: &[i16],
    spec: &[i32],
    prev_a: i16,
    level: i16,
    voiced_run: i16,
    prev_b: i16,
    prev_c: i16,
    prev_d: i16,
    conf: i16,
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
        // Strict first test. The comparison is `(i16)(-sh2) <= (i16)(-sh1) + 1`
        // — the `cwde` that sign-extends the left-hand side is easy to miss in
        // the disassembly, and reading it as the zero-extended word makes this
        // branch unreachable.
        if ((u3 as i16) as i32) <= ((u2 as i16).wrapping_add(1) as i32)
            && shl_sat((m2 as i32).wrapping_mul(0x8a60), exp_gap as i16) > half
        {
            let mut fall_through = true;
            if voiced_run > 2 {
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
            if (conf < score || conf < 0x199a) && enable != 0 {
                if closer_halved(sv, prev_c) {
                    break 'decide true;
                }
            } else if level < 0xccd {
                // Low confidence: 0.714 is the easiest threshold to clear.
                if shl_sat((m2 as i32).wrapping_mul(0xb6dc), exp_gap as i16) > half {
                    break 'decide true;
                }
            } else {
                // Loud frame: a level-dependent threshold on the raw ratio.
                let t = shl_sat((m2 as i32) << 16, exp_gap as i16);
                let thr = high16(0x599a_0000i32.wrapping_sub((level as i32).wrapping_mul(0x2666)))
                    as i32
                    * (m1 as i32)
                    * 2;
                if t > thr && closer_halved(sv, prev_a) {
                    break 'decide true;
                }
            }
        }

        // Final test at 1.0, only for a run of voiced frames.
        if voiced_run < 3 {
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

/// The pitch-consistency comparison this decision repeats four times: is the
/// *halved* candidate closer to `prev` than the candidate itself?
///
/// Both differences are formed at Q16 and taken through the reference's
/// explicit `0x80000000 → 0x7fffffff` absolute value.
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
/// The band width is `(den << 9) · 2^sh`; the first band centre is placed at
/// `1.0 - width/4` plus `q = num/den` whole widths, and `*start_out` records
/// that Q16 position. Bands then advance by half a width at a time, each
/// summing the bins between its two integer edges, until the position passes
/// bin `0x80`; whatever remains up to bin `0x80` is added in one final block.
/// The 64-bit total is normalised and returned as a mantissa with
/// `*exp_out = -shift`.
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
            for k in 0..span as usize {
                acc64(&mut lo, &mut hi, table[base + k] as u32);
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
            for k in 0..cnt as usize {
                acc64(&mut lo, &mut hi, table[base + k] as u32);
            }
        }
    }

    let (s, low) = norm64_align(lo, hi as u32);
    *exp_out = -s;
    high16(low)
}

/// The encoder's pitch-doubling test.
///
/// Two candidate fundamentals are scored by the same ratio and the better one
/// is returned. For a candidate the numerator is [`sum_bands`] — the energy
/// captured by bands spaced at the candidate's harmonic step — and the
/// denominator is [`sum_i16`] over the tail of the 32-word energy vector from
/// that candidate's start bin, i.e. the total energy the bands are competing
/// for. Both are normalised to (mantissa, exponent) pairs.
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
/// Three selection rules are tried in order:
///
/// 1. If `idx >= 1` and [`octave_pair_gate`] accepts the triple around `idx`, take
///    `cand[idx]` (doubled once here, and again by the common tail).
/// 2. Otherwise, if the error `err[idx]` is above `0x3333` the candidate is not
///    trusted: fall back to `alt`, or — if that is no better — to the index of
///    the smallest error among the five.
/// 3. If even that is above `0x3333`, ignore the errors entirely and take the
///    candidate closest in value to `target`.
///
/// The tail is `sat_shl(x << 16, 1) >> 16`, i.e. a saturating doubling.
///
/// Ghidra reports `param_4 = extraout_DX` after the [`octave_pair_gate`] call, implying
/// the index is clobbered. It is not: `octave_pair_gate` never writes `edx`, so the
/// index survives. Transcribing the artefact literally gives a garbage index.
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

/// A five-argument threshold test returning 0/1.
///
/// True when `err_lo` is small (< 0x199a) and below half of both `err_hi` and `err_mid`
/// (in Q16), and `|cand - cand_lo/2|` is under `cand_lo/8` (all in Q16). A voicing/pitch
/// consistency gate.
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
