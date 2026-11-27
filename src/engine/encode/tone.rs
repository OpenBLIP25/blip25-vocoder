//! Signalling-tone detection on the encode side: single tones, dual-tone
//! pairs, and the per-half-frame classification with hold.

use crate::engine::bfp::{accumulate_exp, mant_exp_gt};
use crate::engine::encode::state::trk;
use crate::engine::fixed::{high16, norm_scan, norm_scan_or_zero, norm_shift_abs, shift32};
use crate::engine::math::log2_at_q;
use crate::engine::vector::{argmax_i32, block_normalise_to_q15};

/// Column offsets into [`ToneTables`] for the two candidate groups.
#[derive(Clone, Copy)]
pub(crate) struct ToneTables<'a> {
    /// 16 words at `0x10381ba8` — the class matrix, indexed `(i + 4·j) & 0xf`.
    pub class: &'a [i16],
    /// `0x10381bc8` — low-group linear positions.
    pub lin_lo_a: &'a [i16],
    /// `0x10381bd0` — low-group bin offsets.
    pub bin_lo_a: &'a [i16],
    /// `0x10381bd8` — low-group companion linear positions.
    pub lin_lo_b: &'a [i16],
    /// `0x10381be0` — low-group companion bin offsets.
    pub bin_lo_b: &'a [i16],
    /// `0x10381be8` — high-group linear positions.
    pub lin_hi_a: &'a [i16],
    /// `0x10381bf0` — high-group bin offsets.
    pub bin_hi_a: &'a [i16],
    /// `0x10381bf8` — high-group companion linear positions.
    pub lin_hi_b: &'a [i16],
    /// `0x10381c00` — high-group companion bin offsets.
    pub bin_hi_b: &'a [i16],
}

/// The four candidate tone bands, as (first bin, last bin)
/// pairs: (10, 13), (13, 14), (14, 19) and (10, 16). At the 256-point FFT's
/// 31.25 Hz resolution those cover 312–406, 406–437, 437–594 and 312–500 Hz.
///
/// Reference data: `0x10381c08`.
pub(crate) const TONE_BANDS: [i16; 8] = [10, 13, 13, 14, 14, 19, 10, 16];

/// Decide whether this half-frame carries a signalling tone, and
/// keep the decision alive across a short dropout.
///
/// The classifier proper is [`classify_frame_tone`], which runs
/// the dual-tone, single-tone and band-tone detectors over the frame's
/// magnitude-squared spectrum in priority order and answers with a class or
/// `0xff` for "speech". This function is the **latch** around it, and the two
/// results per 20 ms frame — one per half — are what the packing hub later
/// turns into a tone frame.
///
/// * `flags & 0x1000` is the master enable. Cleared, the half is recorded as
///   speech (`0xff`) with a zero amplitude pair and *nothing else is touched* —
///   in particular the hold budget and the latched class survive, so disabling
///   detection mid-utterance does not reset the tracker.
/// * A detector that fires writes the class and its amplitude pair, latches the
///   class, and **recharges the hold budget to 2**.
/// * A detector that declines consults the latch. A latched class of `0x80` or
///   above (the dual-tone range) repeats, spends one unit of budget, and plants
///   the sentinel amplitude pair `0xb001, 0xb001`. Classes `0x13` and `0x3a` —
///   the two single-frequency call-progress tones — repeat the same way but
///   keep the amplitudes they already had.
/// * Anything else, or an exhausted budget, falls through to speech and clears
///   the latch.
///
/// So a tone survives at most two consecutive half-frames of non-detection
/// before the tracker gives up, and only for the classes the codec is willing
/// to extrapolate.
///
/// Domain: `half` is the half-frame index, 0 or 1; `trk` must be at least
/// `0x20` words (what the detectors' shared state block needs) and `energy` at
/// least `0x80` bins.
///
/// Reference routine: `0x1030f920`.
pub(crate) fn tone_class_half_frame(
    trk: &mut [i16],
    energy: &[i32],
    exp: i16,
    flags: u32,
    half: i16,
    enable: i16,
    dual: &ToneTables<'_>,
    bands: &[i16],
) {
    let i = half as i32 as usize;
    let cls_w = trk::CLASS + i;
    let amp_w = trk::AMPS + 2 * i;

    if flags & 0x1000 == 0 {
        trk[cls_w] = 0xff;
        trk[amp_w] = 0;
        trk[amp_w + 1] = 0;
        return;
    }

    // The reference reuses the `flags` argument slot as this two-word scratch,
    // seeding it from the tracker before the call and reading it back after
    // (SPEC §4.2, reused argument slots).
    //
    // The seeding is **not observable**: all three detectors write both words
    // whenever they set a class, and the caller only stores the pair back when
    // a class was set, so no input distinguishes this from starting at zero.
    // Confirmed by mutation. Kept because the reference does it, and because a
    // future detector path that declined to write would make it load-bearing.
    let mut amps = [trk[amp_w], trk[amp_w + 1]];
    let cls = classify_frame_tone(&mut amps, energy, exp, 0, trk, enable, dual, bands);

    if cls != 0xff {
        trk[cls_w] = cls as i16;
        trk[amp_w] = amps[0];
        trk[amp_w + 1] = amps[1];
        trk[trk::HOLD] = 2;
        trk[trk::LAST] = trk[cls_w];
        return;
    }

    let last = trk[trk::LAST];
    if last >= 0x80 && trk[trk::HOLD] > 0 {
        trk[cls_w] = last;
        trk[trk::HOLD] = trk[trk::HOLD].wrapping_sub(1);
        trk[amp_w] = 0xb001u16 as i16;
        trk[amp_w + 1] = 0xb001u16 as i16;
        trk[trk::LAST] = trk[cls_w];
        return;
    }
    if (last == 0x13 || last == 0x3a) && trk[trk::HOLD] > 0 {
        trk[cls_w] = last;
        trk[trk::HOLD] = trk[trk::HOLD].wrapping_sub(1);
        trk[trk::LAST] = trk[cls_w];
        return;
    }

    trk[cls_w] = 0xff;
    trk[amp_w] = 0;
    trk[amp_w + 1] = 0;
    trk[trk::LAST] = trk[cls_w];
}

/// Classify the frame as one of the signalling tones, or as
/// ordinary speech.
///
/// This is the gate that keeps the vocoder from trying to code in-band
/// signalling with a parametric speech model (SPEC §5, `0x1037fea8`). It runs
/// three detectors over the same magnitude-squared spectrum in strict priority
/// order and stops at the first that fires:
///
/// 1. [`detect_dual_tone`] — a *pair* of tones, one from each of
///    two frequency groups. Its hysteresis input is the previously latched
///    class held at `st[4]`.
/// 2. [`detect_signalling_tone`] — a single isolated spectral
///    peak.
/// 3. [`tone_detect`] — the four fixed-band tones.
///
/// Only the *first* of these is allowed to consume a frame: the later ones are
/// not consulted once one has claimed it, so a dual-tone reading always beats a
/// single-tone reading of the same spectrum.
///
/// **The common reference the three share** is computed once here.
/// [`accumulate_exp`] sums the first `0x80` bins into a
/// normalised (mantissa, exponent) pair; the mantissa's high word is the
/// frame's energy reference and the exponent replaces the caller's. Two
/// short-circuits follow: a zero mantissa (a silent frame) and an exponent
/// below `-0x1a` (an absurdly small total) both return `0xff`, the
/// "not a tone" code, without running any detector.
///
/// **The exponent is passed on zero-extended.** The reference reuses its own
/// `exp` argument slot as the out-parameter, having first written the argument
/// back into it through a `movzx`; the callee then writes only the low 16 bits.
/// The `i32` reference exponent the three detectors see is therefore
/// `exp as u16 as i32` — non-negative even when the exponent itself is
/// negative. This is not cosmetic: it is what the detectors' shift logic
/// actually receives (SPEC §4.2, reused argument slots).
///
/// Note the detectors get the caller's *original* `exp` as their spectral
/// exponent and the *updated* one only as the reference exponent — the two are
/// different arguments carrying different meanings.
///
/// Returns the tone class, or `0xff` for "speech".
///
/// Reference routine: `0x10315e20`.
fn classify_frame_tone(
    result: &mut [i16],
    energy: &[i32],
    exp: i16,
    offset: i16,
    st: &mut [i16],
    enable: i16,
    dual: &ToneTables<'_>,
    bands: &[i16],
) -> u16 {
    let mut e = exp;
    let acc = accumulate_exp(energy, 0x80, &mut e);
    let ref_level = (acc >> 16) as u16 as i16;
    if ref_level == 0 || e < -0x1a {
        return 0xff;
    }
    // The out-parameter slot was zero-extended before the call, so the caller's
    // sign never reaches the detectors.
    let ref_exp = e as u16 as i32;

    let mut cls: i16 = 0xff;
    if detect_dual_tone(
        &mut cls,
        result,
        st[4] as u16,
        energy,
        exp,
        offset,
        ref_level,
        ref_exp,
        dual,
    ) as u16
        != 1
        && detect_signalling_tone(
            &mut cls, result, st, energy, exp as u16, offset, ref_level, ref_exp, enable,
        ) as u16
            != 1
    {
        tone_detect(
            &mut cls, result, st, energy, exp, offset, ref_level, ref_exp, bands,
        );
    }
    cls as u16
}

/// Decide whether this frame is a single signalling tone, and if
/// so report which one.
///
/// This is the encoder's counterpart of the decoder's tone path (SPEC §7.1's
/// "signalling tone" frame class). It runs on the magnitude-squared spectrum
/// produced by [`analysis_fft`] and answers one question: *is essentially all
/// the energy in this frame concentrated in a single spectral peak?*
///
/// The algorithm, in order:
///
/// 1. **Gate on the previous frame's disposition.** `st[4]` (byte `+8`) is the
///    last frame's class code. `0xff` means "was a tone" and always proceeds;
///    otherwise only a speech-range code (`5 ..= 0x7a`) is considered, and
///    anything else returns 0 immediately.
/// 2. **Find the peak.** [`argmax_i32`] over bins `5 ..123` (`0x76` of them),
///    biased back by 5, gives the peak bin — the returned tone identity. Bins
///    below 5 are excluded, i.e. below roughly 156 Hz.
/// 3. **Peak level.** The five bins centred on the peak are summed and
///    normalised ([`accumulate_exp`]) and converted to a log
///    level with [`log2_at_q`] plus the caller's `offset`, clamped by
///    [`clamp_level`].
/// 4. **Floor level.** `ref_level << 16` (the caller's frame-energy reference)
///    minus the peak energy rescaled to `ref_exp` is the energy *not* in the
///    peak. Its absolute value is normalised and converted to a log level the
///    same way. So the two levels are "energy in the peak" and "everything
///    else".
/// 5. **Smoothing.** If the previous frame's peak bin was within one bin of
///    this one, both levels are blended with the retained values at `st[0xb]`
///    and `st[0xc]` by [`tone_smooth`] — one bin of tolerance, so a genuine
///    steady tone accumulates confidence over frames while a moving spectral
///    peak never does.
/// 6. **Threshold on the difference.** `delta = peak_level - floor_level`, in
///    the log domain, i.e. the peak-to-residual ratio in dB. It must clear
///    `0x1a93`; a peak at or below bin `0x12` must clear `0x2138` and one at or
///    below bin `0xa` must clear `0x2689` — low-frequency peaks are held to a
///    stricter test because speech has its own low-frequency concentration.
///    When `enable` is set, the previous frame was already a tone and the peak
///    is above bin `0x58`, the bar is raised to `0x2a85` instead: *leaving* a
///    high-frequency tone is made harder than entering one, which is
///    hysteresis in the wrong direction for entry and the right one for hold.
/// 7. **Shape test.** Finally the same five bins are renormalised
///    ([`block_normalise_to_q15`]) and put through
///    [`spread_test`], a second-moment-versus-mean-squared test
///    that rejects a five-bin window whose energy is spread rather than
///    concentrated. Only if that passes is the frame declared a tone.
///
/// On success `*peak_out` is the peak bin, `result[0]` is the marker
/// `0xb000` and `result[1]` the peak's clamped log amplitude, the two smoothed
/// levels are retained in `st`, and 1 is returned. Every rejection returns 0
/// and leaves `st` untouched.
///
/// Domain: `spec` at least 125 words; `st` at least 13 words (bytes `+8`,
/// `+0x16`, `+0x18`).
///
/// Reference routine: `0x10316bf0`.
fn detect_signalling_tone(
    peak_out: &mut i16,
    result: &mut [i16],
    st: &mut [i16],
    spec: &[i32],
    exp: u16,
    offset: i16,
    ref_level: i16,
    ref_exp: i32,
    enable: i16,
) -> i32 {
    let cls = st[4];
    if cls != 0x00ff && !(5..=0x7a).contains(&cls) {
        return 0;
    }

    // 2. peak bin
    let peak = argmax_i32(&spec[5..], 0x76).wrapping_add(5);
    let win = &spec[(peak as i32 - 2) as usize..][..5];

    // 3. peak level
    let mut pexp: i16 = exp as i16;
    let acc = accumulate_exp(win, 5, &mut pexp);
    let mant = ((acc as i32) >> 16) as i16;

    let mut lvl_peak: i16 = -0x1400;
    if pexp >= -0x3b && mant != 0 {
        let l = log2_at_q(mant, pexp.wrapping_add(0x1e), 5) as i16;
        lvl_peak = clamp_level(l.wrapping_add(offset));
    }

    // 4. floor level — the energy outside the peak
    let d = (pexp as u16 as i32).wrapping_sub(ref_exp);
    let scaled = shift32((mant as i32) << 16, d as i16);
    let mut diff = ((ref_level as i32).wrapping_shl(16)).wrapping_sub(scaled);

    let sh: u16 = if diff < 0 {
        if diff == i32::MIN {
            diff = 0x7fff_ffff;
            norm_shift_abs(0x7fff_ffff)
        } else {
            diff = diff.wrapping_neg();
            norm_shift_abs(diff as u32)
        }
    } else if diff == 0 {
        0
    } else {
        norm_shift_abs(diff as u32)
    };

    let fexp = ref_exp.wrapping_sub(sh as i32) as u16 as i16;
    let fmant = (((diff as u32) << (sh as u32 & 0x1f)) as i32 >> 16) as i16;

    let mut lvl_floor: i16 = -0x1400;
    if fexp >= -0x3b && fmant != 0 {
        let l = log2_at_q(fmant, fexp.wrapping_add(0x1e), 5) as i16;
        lvl_floor = clamp_level(l.wrapping_add(offset));
    }

    // 5. smooth against the retained levels when the peak has not moved
    let cls = st[4];
    let (mut lp, mut lf) = (lvl_peak, lvl_floor);
    if cls >= 5 {
        let dd = peak.wrapping_sub(cls);
        let near = if dd == -0x8000 {
            false
        } else {
            (dd as i32).abs() < 2
        };
        if near {
            lp = tone_smooth(st[0xb], lp);
            lf = tone_smooth(st[0xc], lf);
        }
    }

    // 6. peak-to-residual thresholds
    let delta = lp.wrapping_sub(lf);
    if enable != 0 && cls == 0x00ff && peak >= 0x58 && delta < 0x2a85 {
        return 0;
    }
    if delta < 0x1a93 {
        return 0;
    }
    if peak <= 0x12 && delta < 0x2138 {
        return 0;
    }
    if peak <= 0xa && delta < 0x2689 {
        return 0;
    }

    // 7. is the peak actually peaky?
    let mut shape = [0i16; 6];
    let mut sexp: i16 = exp as i16;
    block_normalise_to_q15(&mut shape, win, 5, &mut sexp);
    if !spread_test(mant, pexp as u16 as i32, &shape, sexp as u16 as i32, 5) {
        return 0;
    }

    *peak_out = peak;
    result[0] = 0xb000u16 as i16;
    result[1] = log_amp_clamped(mant, pexp as u16 as i32, offset) as i16;
    st[0xc] = lf;
    st[0xb] = lp;
    1
}

/// The `0.875·prev + 0.125·(x + 4)` one-pole used by the tone detector to
/// smooth its two levels across consecutive frames.
///
/// `0xdffe` is an **unsigned** Q16 fraction (57342 ≈ 0.875), and the
/// `+ 4` on the new sample is a half-LSB rounding offset for the `<< 13`
/// (= `0.125` in Q16) that follows it.
#[inline]
fn tone_smooth(prev: i16, x: i16) -> i16 {
    let a = (prev as i32).wrapping_mul(0xdffe);
    let b = ((x as i32).wrapping_add(4)).wrapping_shl(13);
    (a.wrapping_add(b) >> 16) as i16
}

/// Clamp a log-domain level into the transmission range `[-0x1400, 0x7800]`,
/// the same span [`log_amp_clamped`] uses.
#[inline]
fn clamp_level(v: i16) -> i16 {
    if v > 0x7800 {
        0x7800
    } else if v >= -0x1400 {
        v
    } else {
        -0x1400
    }
}

/// Decide whether the frame is one of the four signalling tones,
/// and if so report its identity and level.
///
/// The decoder's frame dispositions include a *signalling tone* class; this is
/// the encoder side that raises it. Returns 1 when a tone is accepted, 0 when
/// it is rejected — and on rejection nothing is written, not even the tracker.
///
/// The bands come from [`TONE_BANDS`]; the tone identity is `0xa0 + index`.
/// If the state already holds an identity in `0xa0..=0xa3` (word `state[4]`,
/// byte `+0x08`) that band is re-tested, giving hysteresis; otherwise
/// [`pick_best_band`] picks the strongest of the four.
///
/// Four independent rejection tests, in order:
///
/// 1. **Balance.** Three-bin energies at the band's first and last bin are
///    brought to a common exponent; each must be within a factor of four of the
///    other (`a/8 · 2^16 < b · 2^15`, i.e. `a/4 < b`). A tone is a *pair* of
///    partials of comparable size, so a single dominant peak is not one.
/// 2. **Level.** The whole band (from one bin below the first, for
///    `last - first + 5` bins) is accumulated and converted to a log amplitude
///    by [`log_amp_clamped`]. A second log amplitude measures
///    how far the band sits *below* the caller's reference level
///    `ref_level @ ref_exp` — the frame energy. The tone is rejected unless
///    `band_log - 0x23e0 >= deficit_log`, so it must stand out from the frame
///    by a fixed margin.
/// 3. **Continuity.** When the identity matches the one already latched, both
///    logs are smoothed as `0.875·previous + 0.125·(new + 4)` before that
///    comparison — an eight-frame one-pole, so a tone has to persist.
/// 4. **Spread.** For a narrow band (`last - first < 4`) the five bins centred
///    on `(first + last + 2)/2` are renormalised ([`block_normalise_to_q15`],
///    [`block_normalise_to_q15`]) and put through [`spread_test`]; a spectrum
///    that is not concentrated is rejected. Wide bands skip this.
///
/// On acceptance `*id` gets the identity, both words of `mag` get
/// `hi16((band_log << 16) - 0x3ff0001)` — the log level shifted into the
/// transmitted amplitude's origin — and the two smoothing memories at
/// `state[0xb]` / `state[0xc]` (bytes `+0x16` / `+0x18`) are updated.
///
/// `exp` and `ref_exp` are block exponents; `offset` is the log-domain origin
/// forwarded to [`log_amp_clamped`]. `energy` must be indexable to bin 21 (the
/// widest band plus `pick_best_band`'s three-bin overhang).
///
/// Reference routine: `0x10315650`.
fn tone_detect(
    id: &mut i16,
    mag: &mut [i16],
    state: &mut [i16],
    energy: &[i32],
    exp: i16,
    offset: i16,
    ref_level: i16,
    ref_exp: i32,
    tbl: &[i16],
) -> u16 {
    let latched = state[4];
    let band = if !(0xa0..0xa4).contains(&latched) {
        let mut best = 0i16;
        pick_best_band(&mut best, 4, energy, tbl, 3);
        best
    } else {
        latched.wrapping_sub(0xa0)
    };
    let ti = (band as usize & 0xffff) * 2;

    // --- 1. the two three-bin edge energies, at a common exponent ----------
    let e_in = exp as u16 as i32;
    let mut e_lo = e_in as i16;
    let mut e_hi = e_in as i16;
    let lo = tbl[ti] as i32;
    let hi = tbl[ti + 1] as i32;
    let a = accumulate_exp(&energy[lo as usize..], 3, &mut e_lo) as i32;
    let bb = accumulate_exp(&energy[hi as usize..], 3, &mut e_hi) as i32;

    let (ea, eb) = (e_lo as u16 as i32, e_hi as u16 as i32);
    let emax = if e_lo <= e_hi { eb } else { ea };
    let ma = (shift32(a, (ea - emax) as i16) >> 16) as i16 as i32;
    let mb = (shift32(bb, (eb - emax) as i16) >> 16) as i16 as i32;

    if ((ma << 16) >> 3) > (mb << 15) {
        return 0;
    }
    if ((mb << 16) >> 3) > (ma << 15) {
        return 0;
    }

    // --- 2. the band level and the deficit against the reference ----------
    let mut e_band = e_in as i16;
    let cnt = (tbl[ti + 1] as u16)
        .wrapping_sub(tbl[ti] as u16)
        .wrapping_add(5) as i16;
    let c = accumulate_exp(&energy[(lo - 1) as usize..], cnt, &mut e_band) as i32;
    let mant = ((c >> 16) as u16) as i16;

    let ident = (band as i32).wrapping_add(0xa0) as i16;
    let mut m1 = log_amp_clamped(mant, e_band as u16 as i32, offset) as i16;

    let sh = (e_band as u16 as i32).wrapping_sub(ref_exp);
    let scaled = shift32((mant as i32) << 16, sh as i16);
    let d = (((ref_level as i32) << 16).wrapping_sub(scaled)).saturating_abs();
    let n = if d == 0 {
        0u16
    } else {
        norm_scan_or_zero(d) as u16
    };
    let mut m2 = log_amp_clamped(
        (((d as u32) << (n as u32 & 0x1f)) as i32 >> 16) as i16,
        ref_exp.wrapping_sub(n as i32),
        offset,
    ) as i16;

    // --- 3. continuity smoothing (0xdffe / 0x2000 are unsigned Q16) -------
    if ident == state[4] {
        m1 = high16(
            (state[0xb] as i32)
                .wrapping_mul(0xdffe)
                .wrapping_add(((m1 as i32).wrapping_add(4)).wrapping_shl(13)),
        );
        m2 = high16(
            (state[0xc] as i32)
                .wrapping_mul(0xdffe)
                .wrapping_add(((m2 as i32).wrapping_add(4)).wrapping_shl(13)),
        );
    }
    if ((m1 as i32).wrapping_sub(0x23e0).wrapping_shl(16))
        .wrapping_sub((m2 as i32).wrapping_shl(16))
        < 0
    {
        return 0;
    }

    // --- 4. spread test, narrow bands only --------------------------------
    if hi - lo < 4 {
        let mut e_sp = e_in as i16;
        let mid = (((lo + 2 + hi) / 2) as i16) as i32;
        let mut buf = [0i16; 6];
        block_normalise_to_q15(&mut buf, &energy[(mid - 2) as usize..], 5, &mut e_sp);
        if spread_test(mant, e_band as u16 as i32, &buf, e_sp as u16 as i32, 5) {
            return 0;
        }
    }

    *id = ident;
    let v = high16(((m1 as i32).wrapping_shl(16)).wrapping_sub(0x03ff_0001));
    mag[0] = v;
    mag[1] = v;
    state[0xb] = m1;
    state[0xc] = m2;
    1
}

/// Pick the band index maximising a (difference of) energy sum.
///
/// For each of `count` candidate bands described by `pairs` (a start index and a
/// span), sums 64-bit energies from `energy`, optionally subtracting a second
/// span when the band exceeds `split`, and records the argmax. Writes the winning
/// band index to `out`. `energy` is 32-bit; indices come from `pairs` and
/// `split`, so callers keep them in range.
///
/// Reference routine: `0x10315cc0`.
fn pick_best_band(out: &mut i16, count: i16, energy: &[i32], pairs: &[i16], split: i16) {
    let mut best: u32 = 0xffff_ffff;
    let mut best_saved: u32 = 0xffff_ffff;
    let mut best_idx: i16 = 0;
    let mut idx: i16 = 0;
    let mut span: i16 = 0;
    if count > 0 {
        let split32 = split as i32;
        let mut pi = 0usize;
        loop {
            let start = pairs[pi] as i32;
            let mut sum_lo: u32 = 0;
            span = (((pairs[pi + 1] as i32)
                .wrapping_mul(0x10000)
                .wrapping_add(start.wrapping_mul(-0x10000)) as u32)
                >> 16) as i16;
            let mut len = split32 + span as i32;
            let mut cnt = ((len.wrapping_mul(0x10000) >> 16) as u32) & 0xffff;
            let mut sum_hi: i32 = 0;
            if (len as i16) > 0 {
                let mut k = start as usize;
                loop {
                    let val = energy[k] as u32;
                    k += 1;
                    let (s, carry) = sum_lo.overflowing_add(val);
                    sum_lo = s;
                    sum_hi = sum_hi
                        .wrapping_add(val as i32 >> 0x1f)
                        .wrapping_add(carry as i32);
                    cnt -= 1;
                    best = best_saved;
                    if cnt == 0 {
                        break;
                    }
                }
            }
            let mut acc = (sum_lo >> 3) | ((sum_hi as u32) << 0x1d);
            if split < span {
                len = (span as i32)
                    .wrapping_mul(0x10000)
                    .wrapping_add(split32.wrapping_mul(-0x10000));
                let mut cnt2 = ((len >> 16) as u32) & 0xffff;
                sum_lo = 0;
                sum_hi = 0;
                if (((len as u32) >> 16) as i16) > 0 {
                    let mut k = (split32 + start) as usize;
                    loop {
                        let val = energy[k] as u32;
                        k += 1;
                        let (s, carry) = sum_lo.overflowing_add(val);
                        sum_lo = s;
                        sum_hi = sum_hi
                            .wrapping_add(val as i32 >> 0x1f)
                            .wrapping_add(carry as i32);
                        cnt2 -= 1;
                        if cnt2 == 0 {
                            break;
                        }
                    }
                }
                acc = acc.wrapping_sub((sum_lo >> 3) | ((sum_hi as u32) << 0x1d));
                best = best_saved;
            }
            if (best as i32) <= (acc as i32) {
                best = acc;
                best_saved = acc;
                best_idx = idx;
            }
            idx += 1;
            pi += 2;
            span = best_idx;
            if idx >= count {
                break;
            }
        }
    }
    *out = span;
}

/// Decide whether a weighted spectrum is concentrated enough.
///
/// Forms two moments of `v[1..n]`, `S1 = sum 2*i*v[i]` and
/// `S2 = sum 2*i^2*v[i]`, normalises each to a 16-bit mantissa with its own
/// block exponent, and tests `S2*thr - S1^2` (both brought to a common
/// exponent) against `0.6 * thr^2` — a second-moment-versus-mean-squared test,
/// i.e. a spread/peakiness decision. `exp0` and `exp1` are the incoming block
/// exponents of the accumulator and of `v`.
///
/// Reference routine: `0x10315b00`.
fn spread_test(thr: i16, exp0: i32, v: &[i16], exp1: i32, n: i16) -> bool {
    let mut s1: u32 = 0;
    if n > 1 {
        let mut w = 1i32;
        for &x in &v[1..n as u16 as usize] {
            let term = (x as i32).wrapping_mul(w);
            w += 1;
            s1 = s1.wrapping_add(term.wrapping_mul(2) as u32);
        }
    }
    let sh1: u32 = if s1 == 0 {
        0
    } else {
        norm_scan(s1 as i32) as u32 & 0xffff
    };
    let m1 = ((s1 << (sh1 & 0x1f)) >> 16) as i16 as i32;
    let sq = m1.wrapping_mul(m1).wrapping_mul(2);

    let mut s2: u32 = 0;
    if n > 1 {
        let mut w: i16 = 1;
        loop {
            let i = w as usize;
            let ww = w.wrapping_mul(w);
            w = w.wrapping_add(1);
            s2 = s2.wrapping_add((ww as i32).wrapping_mul(v[i] as i32).wrapping_mul(2) as u32);
            if w >= n {
                break;
            }
        }
    }
    let sh2: u32 = if s2 == 0 {
        0
    } else {
        norm_scan(s2 as i32) as u32 & 0xffff
    };
    let m2 = ((s2 << (sh2 & 0x1f)) >> 16) as i16 as i32;

    let e2 = (exp1 as u32).wrapping_sub(sh2).wrapping_add(0xf) & 0xffff;
    let align = (((exp1 as u32).wrapping_sub(sh1).wrapping_add(0xf) & 0xffff).wrapping_mul(2))
        .wrapping_sub(e2)
        .wrapping_sub(exp0 as u32) as i32;
    let t = thr as i32;
    let lhs_sq = shift32(sq, align as i16);
    let rhs_exp = (exp0 as u32).wrapping_sub(e2) as i32;
    let rhs = shift32(
        (((t.wrapping_mul(0x999a)) as u32 >> 16) as i16 as i32)
            .wrapping_mul(t)
            .wrapping_mul(2),
        rhs_exp as i16,
    );
    m2.wrapping_mul(t).wrapping_mul(2).wrapping_sub(lhs_sq) < rhs
}

/// Detect a two-tone signalling pair in the energy spectrum.
///
/// The codec carries in-band signalling tones (SPEC §5, `0x1037fea8`) that must
/// be transmitted as *symbols*, not vocoded, because a parametric coder
/// destroys them. This is the detector, and it is a classic dual-tone receiver
/// built out of the same block-floating primitives as the rest of the encoder.
///
/// Two candidate groups are examined, distinguished only by their tables and by
/// the class offset they add:
///
/// | group | bin tables | class offset | peak threshold |
/// |---|---|---|---|
/// | low  | `0x10381bd0` / `0x10381be0` | `+0x80` | `0x51ec` |
/// | high | `0x10381bf0` / `0x10381c00` | `+0x90` | `0x4189` |
///
/// Per group:
///
/// 1. [`argmax_block_sum`] picks, out of four candidate bin
///    offsets in each of the group's two tables, the one whose five-bin energy
///    sum is largest. Ties take the **last** candidate.
/// 2. [`band_pair_at_common_exp`] re-sums those two winners onto
///    one shared exponent, giving the pair `(a, b)`.
/// 3. The class matrix at `0x10381ba8`, indexed `(i + 4·j) & 0xf` by the two
///    winning candidate indices, plus the group's offset, names the tone.
/// 4. [`dual_peak_gate`] requires *both* winners to look like
///    isolated spectral peaks. That test is **skipped** when the resulting class
///    already equals `expected` — hysteresis, so a tone already being tracked
///    survives a frame in which the peak shape degrades.
///
/// If both groups pass, the louder pair wins: the two sums are halved, each
/// normalised, and compared by [`mant_exp_gt`]. If only one
/// passes it is used; if neither, the frame is not a tone.
///
/// The surviving pair then has to clear two more tests before the detection is
/// reported:
///
/// * **balance** — neither component may exceed the other by more than 10×
///   (`x·0x1000 <= y·0xa000` both ways). A real signalling pair is transmitted
///   at equal levels, so a lopsided pair is speech.
/// * **absolute level** — the mean of the two, shifted to exponent
///   `exp - floor + 1`, must reach `threshold · 0xf810`.
///
/// On success `*class_out` receives the tone class and `amps[0..2]` the two log
/// amplitudes ([`log_amp_clamped`]), and 1 is returned.
///
/// Reference routine: `0x10315ef0`.
fn detect_dual_tone(
    class_out: &mut i16,
    amps: &mut [i16],
    expected: u16,
    energy: &[i32],
    exp: i16,
    amp_offset: i16,
    threshold: i16,
    floor: i32,
    t: &ToneTables<'_>,
) -> u32 {
    let mut lo_ok = false;
    let mut hi_ok = false;

    // -- low group ---------------------------------------------------------
    let mut best = 0u32;
    let mut i_lo = 0i16;
    let mut j_lo = 0i16;
    argmax_block_sum(&mut best, &mut i_lo, 4, energy, t.bin_lo_a, 5);
    argmax_block_sum(&mut best, &mut j_lo, 4, energy, t.bin_lo_b, 5);

    let mut a1 = 0i16;
    let mut b1 = 0i16;
    let e1 = band_pair_at_common_exp(
        &mut a1,
        &mut b1,
        energy,
        exp,
        t.bin_lo_a[i_lo as usize],
        t.bin_lo_b[j_lo as usize],
    );
    let c1 = (t.class[((i_lo as i32 + j_lo as i32 * 4) & 0xf) as usize] as u16).wrapping_add(0x80);
    if c1 == expected
        || dual_peak_gate(
            a1,
            b1,
            e1 as i16,
            energy,
            exp,
            t.bin_lo_a[i_lo as usize],
            t.lin_lo_a[i_lo as usize],
            t.bin_lo_b[j_lo as usize],
            t.lin_lo_b[j_lo as usize],
            0x51ec,
        ) as i16
            == 1
    {
        lo_ok = true;
    }

    // -- high group --------------------------------------------------------
    let mut i_hi = 0i16;
    let mut j_hi = 0i16;
    argmax_block_sum(&mut best, &mut i_hi, 4, energy, t.bin_hi_a, 5);
    argmax_block_sum(&mut best, &mut j_hi, 4, energy, t.bin_hi_b, 5);

    let mut a2 = 0i16;
    let mut b2 = 0i16;
    let e2 = band_pair_at_common_exp(
        &mut a2,
        &mut b2,
        energy,
        exp,
        t.bin_hi_a[i_hi as usize],
        t.bin_hi_b[j_hi as usize],
    );
    let c2 = (t.class[((i_hi as i32 + j_hi as i32 * 4) & 0xf) as usize] as u16).wrapping_add(0x90);
    if c2 == expected
        || dual_peak_gate(
            a2,
            b2,
            e2 as i16,
            energy,
            exp,
            t.bin_hi_a[i_hi as usize],
            t.lin_hi_a[i_hi as usize],
            t.bin_hi_b[j_hi as usize],
            t.lin_hi_b[j_hi as usize],
            0x4189,
        ) as i16
            == 1
    {
        hi_ok = true;
    }

    // -- pick the group ----------------------------------------------------
    let mut a = a1;
    let mut b = b1;
    let mut e = e1;
    let mut c = c1;
    let mut adopt_high = false;

    if !lo_ok {
        if !hi_ok {
            return 0;
        }
        adopt_high = true;
    } else if hi_ok {
        let s2 = (((a2 as i32) << 16) >> 1).wrapping_add(((b2 as i32) << 16) >> 1);
        let n2 = norm_scan_or_zero(s2) as u16;
        let x2 = shift32(s2, n2 as i16) >> 16;
        let e2m = e2.wrapping_sub(n2);

        let s1 = (((a1 as i32) << 16) >> 1).wrapping_add(((b1 as i32) << 16) >> 1);
        let n1 = norm_scan_or_zero(s1) as u16;
        let x1 = shift32(s1, n1 as i16) >> 16;

        if mant_exp_gt(x2 as i16, e2m as i16, x1 as i16, e1.wrapping_sub(n1) as i16) {
            adopt_high = true;
        }
    }

    if adopt_high {
        a = a2;
        b = b2;
        e = e2;
        c = c2;
    }

    // -- balance and level -------------------------------------------------
    let ia = (a as i32) << 16;
    let ib = (b as i32) << 16;
    if (ia >> 4) <= (b as i32).wrapping_mul(0xa000) && (ib >> 4) <= (a as i32).wrapping_mul(0xa000)
    {
        let sh = ((e as i32).wrapping_sub(floor)).wrapping_add(1);
        let mean = (ib >> 1).wrapping_add(ia >> 1);
        let level = shift32(mean, sh as i16);
        if (threshold as i32).wrapping_mul(0xf810) <= level {
            *class_out = c as i16;
            amps[0] = log_amp_clamped(a, e as i32, amp_offset) as i16;
            amps[1] = log_amp_clamped(b, e as i32, amp_offset) as i16;
            return 1;
        }
    }
    0
}

/// Run the weighted-slope peak test on two windows of the same
/// 32-bit table and report whether **both** pass.
///
/// Each window is five consecutive `i32` from `table`, taken at `idx_a` and
/// `idx_b`, brought to Q15 words by [`block_normalise_to_q15`]
/// with a common starting exponent `exp`, and handed to [`peak_test`]
/// ([`peak_test`]). Note that the window offset is also the seventh argument of
/// the test itself, so the *position* of the candidate participates in the
/// decision, not just the five samples around it.
///
/// The two windows are normalised independently — each gets its own exponent,
/// both seeded from `exp` — so the test compares each candidate against its own
/// local scale rather than a shared one.
///
/// Returns 1 only if both tests pass, 0 otherwise; the second test is skipped
/// when the first fails.
///
/// Domain: `idx_a` and `idx_b` must satisfy `0 <= idx <= table.len() - 5`.
///
/// Reference routine: `0x10315a40`.
fn dual_peak_gate(
    gate_a: i16,
    gate_b: i16,
    ref_exp: i16,
    table: &[i32],
    exp: i16,
    idx_a: i16,
    lin_a: i16,
    idx_b: i16,
    lin_b: i16,
    thresh: i16,
) -> u32 {
    let mut buf_a = [0i16; 6];
    let mut exp_a = exp;
    block_normalise_to_q15(&mut buf_a, &table[idx_a as usize..][..5], 5, &mut exp_a);

    let mut buf_b = [0i16; 6];
    let mut exp_b = exp;
    block_normalise_to_q15(&mut buf_b, &table[idx_b as usize..][..5], 5, &mut exp_b);

    if peak_test(&buf_a, exp_a, 5, gate_a, ref_exp, lin_a, idx_a, thresh)
        && peak_test(&buf_b, exp_b, 5, gate_b, ref_exp, lin_b, idx_b, thresh)
    {
        1
    } else {
        0
    }
}

/// Weighted-slope peak test over `a[1..n]`.
///
/// Forms `2 * sum(k * a[k])`, block-shifts it by `exp - ref_exp`, adds linear terms
/// in `gate`, and compares the magnitude against a `thresh`-scaled threshold.
/// Returns the boolean comparison (false when `gate <= 0`).
///
/// Reference routine: `0x10315970`.
fn peak_test(
    a: &[i16],
    exp: i16,
    n: i16,
    gate: i16,
    ref_exp: i16,
    lin: i16,
    centre: i16,
    thresh: i16,
) -> bool {
    let mut result = false;
    if gate > 0 {
        let mut acc: i32 = 0;
        if n > 1 {
            let mut mult: i32 = 1;
            let mut idx = 0usize;
            let mut cnt = (n - 1) as u16;
            loop {
                idx += 1;
                acc = acc.wrapping_add((a[idx] as i32).wrapping_mul(mult).wrapping_mul(2));
                mult += 1;
                cnt = cnt.wrapping_sub(1);
                if cnt == 0 {
                    break;
                }
            }
        }
        let shift = exp - ref_exp;
        if shift < 0 {
            if shift < -0x1e {
                acc >>= 0x1f;
            } else {
                acc >>= (-(shift as i32)) as u32 & 0x1f;
            }
        } else {
            acc = acc.wrapping_shl(shift as u32 & 0x1f);
        }
        let lin_term = (lin as i32).wrapping_mul(gate as i32).wrapping_mul(2);
        let lin_scaled = lin_term >> 9;
        acc = acc
            .wrapping_add((centre as i32).wrapping_mul(gate as i32).wrapping_mul(2))
            .wrapping_sub(lin_scaled);
        if acc < 0 {
            acc = if acc == i32::MIN { 0x7fff_ffff } else { -acc };
        }
        let t1 = (((lin_scaled as u32 & 0xffff) as i32).wrapping_mul(thresh as i32)) >> 0xf;
        let t2 = ((lin_term >> 0x19) as i16 as i32)
            .wrapping_mul(thresh as i32)
            .wrapping_mul(2);
        result = acc < (t1.wrapping_add(t2) >> 5);
    }
    result
}

/// Pick the candidate lag whose windowed energy sum is largest.
///
/// For each of `ncand` candidates it sums `win` consecutive 32-bit values
/// starting at `table[offs[k]]` in a 64-bit accumulator, scales by 1/8, and
/// keeps the largest. The comparison is `<=`, so ties resolve to the **last**
/// candidate. Writes the winning value and its index.
///
/// Reference routine: `0x10316510`.
fn argmax_block_sum(
    best: &mut u32,
    best_idx: &mut i16,
    ncand: i16,
    table: &[i32],
    offs: &[i16],
    win: u16,
) {
    let mut idx: i16 = 0;
    let mut top: u32 = 0;
    let mut out_idx: i16 = 0;
    let mut ret: u32 = 0;
    let mut k: i16 = 0;
    while k < ncand {
        let mut acc: i64 = 0;
        if (win as i16) > 0 {
            let base = offs[k as usize] as isize;
            for j in 0..win as isize {
                acc = acc.wrapping_add(table[(base + j) as usize] as i64);
                idx = out_idx;
            }
        }
        let v = ((acc as u64) >> 3) as u32;
        if (top as i32) <= (v as i32) {
            top = v;
            idx = k;
            out_idx = k;
        }
        k += 1;
        ret = top;
    }
    *best = ret;
    *best_idx = idx;
}

/// Sum two five-bin runs of an energy spectrum and return both
/// at one shared block exponent.
///
/// Each run is accumulated with [`accumulate_exp`], which sums
/// five `i32` in 64 bits, normalises, and folds the normalisation into a copy
/// of the caller's exponent `exp`. The two results generally land on different
/// exponents; the larger is chosen as the common one and both mantissas are
/// shifted to it, then rounded down to `i16` by taking the high half.
///
/// This is the band-pair comparison the voicing decision needs: a voicing test
/// only means anything when the two energies share a scale.
///
/// The exponent out-parameters alias 32-bit stack slots that the caller
/// pre-loads with the zero-extended `exp`, and the callee writes only their low
/// half — so the shift counts are differences of *zero-extended* `u16`
/// exponents, not sign-extended ones. The returned value is the
/// common exponent; the reference leaves stale high bits in `eax`, which the
/// caller masks off.
///
/// Reference routine: `0x10316290`.
fn band_pair_at_common_exp(
    out_a: &mut i16,
    out_b: &mut i16,
    energy: &[i32],
    exp: i16,
    idx_a: i16,
    idx_b: i16,
) -> u16 {
    let mut ea = exp;
    let va = accumulate_exp(&energy[idx_a as usize..], 5, &mut ea) as i32;
    let mut eb = exp;
    let vb = accumulate_exp(&energy[idx_b as usize..], 5, &mut eb) as i32;

    let ua = ea as u16 as i32;
    let ub = eb as u16 as i32;
    let common = if ea > eb { ua } else { ub };

    *out_a = (shift32(va, (ua - common) as i16) >> 16) as i16;
    *out_b = (shift32(vb, (ub - common) as i16) >> 16) as i16;
    common as u16
}

/// One block-floating-point magnitude to a clamped log amplitude.
///
/// The scalar counterpart of the per-band conversion inside
/// [`harmonic_log_mags`]: `log2_at_q(mant, exp + 0x1e, 5) + offset`, then
/// clamped to `[-0x1400, 0x7800]`. A zero mantissa or an exponent below `-0x3b`
/// short-circuits to the low clamp. The two limits are the log-domain dynamic
/// range the amplitude quantiser expects — a span of `0x8c00`.
///
/// Reference routine: `0x103164b0`.
fn log_amp_clamped(mant: i16, exp: i32, offset: i16) -> i32 {
    if (exp as i16) >= -0x3b && mant != 0 {
        let l = log2_at_q(mant, (exp as i16).wrapping_add(0x1e), 5) as i16;
        let v = l.wrapping_add(offset);
        if v > 0x7800 {
            return 0x7800;
        }
        if v >= -0x1400 {
            return v as i32;
        }
    }
    -0x1400
}
