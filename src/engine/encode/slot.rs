//! Per-slot analysis for the packer: band weights and levels for one
//! half-frame, and the harmonic log magnitudes the amplitude coder quantises.

use crate::engine::encode::pitch::pitch_select;
use crate::engine::encode::state::{SPEC_ROW_WORDS, S_SPEC, S_SPEC_EXP};
use crate::engine::fixed::{high16, mul_q15, norm64, read_i32, sar64, shl64, shl_sat, up16};
use crate::engine::math::{log2_at_q, log2_q};
use crate::engine::params::{P_CLASS, P_L, P_VOICE, P_W0};
use crate::engine::quant::harmonic_dct;
use crate::engine::vector::copy16;

/// Word 8 of a parameter block (byte `+0x10`) — the first of its harmonic
/// log magnitudes.
const P_MAGS: usize = 8;

/// Byte `+0x80` of the retained parameter block (`S_PREV_PARAMS`) — the
/// smoothed fundamental [`smooth_peak`] keeps from frame to frame.
const PREV_SMOOTHED_W0: usize = 0x80 / 2;

/// The views of the encoder state that [`slot_analysis`] reads. The reference
/// passes them as one block of pointers; each field's byte offset in that
/// block is given. It is built once per frame and shared by both half-frames.
pub(crate) struct SlotCtx<'a> {
    /// `+0x00` — the band voicing measures, eight words per slot (Q15, small
    /// means voiced).
    pub bands: &'a [i16],
    /// `+0x04` — the band energies that go with them, eight words per slot.
    pub mags: &'a [i16],
    /// `+0x08` — the pitch at each of the five slots: the candidates the
    /// packer picks from.
    pub pitch_cand: &'a [i16],
    /// `+0x0c` — the five matching voicing ratios, used as pitch errors.
    pub pitch_err: &'a [i16],
    /// `+0x10` — the pitch tracker's smoothed pitch.
    pub pitch_target: i16,
    /// `+0x28` — the envelope tracker's band match scores (error-to-energy
    /// ratios), eight words per half-frame. Only three rows exist.
    pub match_scores: &'a [i16],
    /// `+0x2c` — the block exponent of each row of scores.
    pub match_exp: &'a [i16],
    /// `+0x30` — the trackers' classification history, read as a 16-bit
    /// register: bit `slot + 2` is slot `slot`'s activity bit.
    pub active_mask: i32,
}

/// Analyse one slot for the packer: spectral weights, band levels and the
/// pitch choice.
///
/// `slot = (base + half) & 0xffff` selects the slot; `half` is the half-frame
/// index, so the two calls per frame walk consecutive slots of the analysis
/// history. The packer's `base` is always 1, so the slots are 1 and 2.
/// Three stages, in order:
///
/// 1. [`slot_band_weights`] turns the slot's band voicing measures into
///    eight Q15 weights in `weights` (large means voiced) and copies the
///    slot's band energies, floored at 1, into `clamped`. The neighbour
///    stride it is given is `1` for slot ≤ 1 and `2` above — the first slots
///    compare against their immediate neighbours and later ones skip one.
///    The spectral-tilt bit it also returns is not used here.
/// 2. [`log_band_levels`] maps the slot's eight band match scores, at that
///    row's own block exponent, to `levels` (large means a good match). The
///    tilt argument is a hard zero: the high-band offset is not used on this
///    path.
/// 3. [`pitch_select`] picks among the five pitch candidates, using `slot` as
///    the candidate index and `1 - half` as the fallback, and its result is
///    stored to `out[P_W0]`, the fundamental word of the parameter block.
///
/// Domain: `slot ± stride` must index `bands`; `slot` must be in `1..=3` for
/// `pitch_select` (it reads the error of slot `slot + 1`) and at most 2 for
/// the three rows of match scores.
///
/// Reference routine: `0x1030c3f0`.
pub(crate) fn slot_analysis(
    out: &mut [i16],
    weights: &mut [i16],
    clamped: &mut [i16],
    levels: &mut [i16],
    half: i32,
    base: i32,
    ctx: &SlotCtx<'_>,
    cos_tbl: &[i16],
) {
    let slot_u = (base.wrapping_add(half) as u32 & 0xffff) as i32;
    let slot = slot_u as i16;

    let mut tilt: u16 = 0;
    slot_band_weights(
        weights,
        clamped,
        ctx.bands,
        ctx.mags,
        ctx.active_mask,
        slot_u,
        i32::from(slot > 1) + 1,
        &mut tilt,
        cos_tbl,
    );

    let si = slot as usize;
    log_band_levels(levels, &ctx.match_scores[si * 8..], ctx.match_exp[si], 0);

    let p = pitch_select(
        ctx.pitch_cand,
        ctx.pitch_err,
        ctx.pitch_target,
        slot,
        (1i32.wrapping_sub(half)) as i16,
    );
    out[P_W0] = p as i16;
}

/// Map eight band match scores to Q15 levels on a log scale, with an
/// optional high-band offset.
///
/// `src` holds error-to-energy ratios at block exponent `exp`. For each band,
/// `log2_at_q(src[i], exp, 6)` gives `log2` of the ratio with nine fractional
/// bits; the level is `(-0x4a3 - log2) << 16`, an offset and a negation so
/// that a *smaller* ratio maps to a *larger* number. When `tilt` is non-zero
/// the four upper bands (index > 3) are pulled down by a further `0x200`.
/// Negative results clamp to zero, and the answer is finally scaled by 32
/// ([`shl_sat`] by 5) and taken as its high word.
///
/// `0x4a3 / 512` is 2.32, which is `-log2(0.2)`: the level is zero for a
/// ratio of 0.2 or more and reaches full scale two octaves below, at 0.05.
///
/// A zero ratio short-circuits to `0x7fff` rather than taking the logarithm
/// of zero.
///
/// Reference routine: `0x10310a80`.
fn log_band_levels(out: &mut [i16], src: &[i16], exp: i16, tilt: i16) {
    for i in 0..8usize {
        let x = src[i];
        if x == 0 {
            out[i] = 0x7fff;
            continue;
        }
        let l = log2_at_q(x, exp, 6) as i16;
        let mut acc = (-0x4a3i32).wrapping_sub(l as i32).wrapping_shl(16);
        if tilt != 0 && (i as i16) > 3 {
            acc = acc.wrapping_sub(0x0200_0000);
        }
        if acc < 0 {
            acc = 0;
        }
        out[i] = high16(shl_sat(acc, 5));
    }
}

/// Per-slot band voicing weights and a spectral-tilt bit.
///
/// One analysis slot's eight band voicing measures are turned into eight
/// Q15 weights in `out` (large for a voiced band), and its eight band
/// energies give a single bit in `flag` that says whether the slot's energy
/// leans towards the high bands.
///
/// `bands` (the measures) and `mags` (the energies) are eight-word-per-slot
/// matrices indexed by `slot`; `stride` is the neighbour distance, so
/// `slot ± stride` are the adjacent slots. `active_mask` carries one bit per
/// slot (bit `slot + 2`), and the weights and the flag are simply zeroed
/// when the current slot's bit is clear.
///
/// Data flow:
///
/// - `mags[slot]`, floored at 1, is copied to `clamped`. This happens
///   unconditionally, before the activity gate.
/// - The same eight energies go through the 8-point harmonic cosine
///   transform [`harmonic_dct`], keeping two coefficients. The flag is
///   `2·c1 + c0 < 0` — c0 is the slot's mean level and c1 its first cosine
///   moment, so the test is a spectral tilt with the tilt weighted twice.
/// - The eight per-band accumulators come from the measures in `bands`:
///   from [`band_min_of_max`] (`min(max(prev, next), cur)`) when the
///   previous neighbour is usable, or from [`voiced_scale8`] for slot 0 or
///   an inactive previous neighbour.
/// - [`log_weight8`] converts those to weights. Its per-band shift vector is
///   **four zeros followed by four copies of the tilt flag**, so a
///   high-leaning slot doubles the measures of the upper four bands first.
///
/// The activity mask is read as a 16-bit register: the shift count is masked
/// to 5 bits and a count of 16..31 yields the sign fill of the *low half*;
/// the high half of `active_mask` is never consulted.
///
/// Domain: `slot + stride` must be a valid slot index, and so must
/// `slot - stride` whenever the previous neighbour is active.
///
/// Reference routine: `0x10310c50`.
fn slot_band_weights(
    out: &mut [i16],
    clamped: &mut [i16],
    bands: &[i16],
    mags: &[i16],
    active_mask: i32,
    slot: i32,
    stride: i32,
    flag: &mut u16,
    cos_tbl: &[i16],
) {
    let s = slot as i16 as i32;
    let d = stride as i16 as i32;
    let m = &mags[(s as usize) * 8..][..8];

    for (c, &v) in clamped[..8].iter_mut().zip(m) {
        *c = if v < 1 { 1 } else { v };
    }

    let mask16 = active_mask as i16 as i32;
    let sh_cur = ((slot as u32).wrapping_add(2) as u8 & 0x1f) as u32;
    if (mask16 >> sh_cur) & 1 == 0 {
        out[..8].fill(0);
        *flag = 0;
        return;
    }

    copy16(out, m, 8);
    harmonic_dct(out, 8, 2, cos_tbl);

    let t = ((out[0] as i32) << 16) >> 1;
    let t = if t == i32::MIN {
        i32::MAX
    } else {
        t.wrapping_neg()
    };
    let f = u16::from(((out[1] as i32) << 16) < t);
    *flag = f;
    let shifts = [0i16, 0, 0, 0, f as i16, f as i16, f as i16, f as i16];

    let sh_prev = (((slot as u32).wrapping_sub(stride as u32) as u8).wrapping_add(2) & 0x1f) as u32;
    let has_prev = (slot as i16) != 0 && (mask16 >> sh_prev) & 1 != 0;

    let mut acc = [0i32; 8];
    let cur = &bands[(s as usize) * 8..];
    let next = &bands[((s + d) as usize) * 8..];
    if has_prev {
        let prev = &bands[((s - d) as usize) * 8..];
        band_min_of_max(
            &mut acc,
            cur,
            prev,
            next,
            active_mask as i16,
            stride as i8,
            slot as i8,
        );
    } else {
        voiced_scale8(
            &mut acc,
            cur,
            next,
            active_mask as i16,
            stride as i16,
            slot as i16,
        );
    }

    log_weight8(out, &acc, &shifts);
}

/// Eight-band `min(max(prev, next), cur)`, promoted to Q31.
///
/// `flags` is the per-slot activity mask, `a` the neighbour stride and `b`
/// the slot (signed bytes in the reference): bit `a + b + 2` gates `next`,
/// bit `b - a + 2` gates `prev`, and a clear bit substitutes `cur` for that
/// neighbour, making the corresponding term a no-op. The eight results are
/// stored as `value << 16`.
///
/// Reference routine: `0x10310b10`.
fn band_min_of_max(
    out: &mut [i32],
    cur: &[i16],
    prev: &[i16],
    next: &[i16],
    flags: i16,
    a: i8,
    b: i8,
) {
    let mut prev = prev;
    let mut next = next;
    if (flags as i32) >> ((a as i32 + b as i32 + 2) & 0x1f) & 1 == 0 {
        next = cur;
    }
    if (flags as i32) >> ((b as i32 - a as i32 + 2) & 0x1f) & 1 == 0 {
        prev = cur;
    }
    for i in 0..8 {
        let (x, y, c) = (prev[i], next[i], cur[i]);
        let m = if y < x {
            if c <= x {
                c
            } else {
                x
            }
        } else if c <= y {
            c
        } else {
            y
        };
        out[i] = (m as i32) << 16;
    }
}

/// Scale the current slot's eight band voicing measures by a gain taken from
/// the next slot's, producing Q31 accumulators.
///
/// `src` is this slot's measures and `aux` the next slot's. `vmask` is the
/// per-slot activity mask, `a` the neighbour stride and `b` the slot. If bit
/// `a + b + 2` (the next slot) and bit `b + 2` (this slot)
/// are both set, each `aux[i]` selects the gain applied to `src[i]`: below
/// `0x1127` a fixed `0xab86` (an unsigned Q16 constant, 43910 ≈ 0.67, not a
/// negative `i16`); from `0x1127` to `0x1999` the Q15 gain `aux[i] * 5`,
/// truncated to 16 bits; above that, unity. The gain is continuous: `aux * 5`
/// is 0.67 at `0x1127` and 1.0 at `0x1999` (0.2, the voiced threshold), so a
/// voiced next slot pulls this slot's measure down. Otherwise every value
/// passes through as `src[i] << 16`. The bit numbers are taken modulo 32 on a
/// sign-extended 16-bit mask, so numbers 16..31 select the sign bit.
///
/// Reference routine: `0x10310ba0`.
fn voiced_scale8(dst: &mut [i32], src: &[i16], aux: &[i16], vmask: i16, a: i16, b: i16) {
    let sh1 = (a.wrapping_add(2).wrapping_add(b) as u16 & 0x1f) as u32;
    let sh2 = (b.wrapping_add(2) as u16 & 0x1f) as u32;
    let m = vmask as i32;
    let gated = ((m >> sh1) & 1) != 0 && ((m >> sh2) & 1) != 0;

    for i in 0..8usize {
        let s = src[i] as i32;
        let v = if !gated {
            s << 16
        } else {
            let t = aux[i];
            if t < 0x1127 {
                s.wrapping_mul(0xab86)
            } else if t > 0x1999 {
                s << 16
            } else {
                (t.wrapping_mul(5) as i32).wrapping_mul(s).wrapping_mul(2)
            }
        };
        dst[i] = v;
    }
}

/// Turn eight Q31 voicing measures into eight Q15 weights on a log scale.
///
/// For each band: shift the 32-bit measure left by `shifts[i]` with
/// [`shl_sat`], take the high word `m`, and if that is zero emit `0x7fff`.
/// Otherwise `w = -log2(m)/2` with 16 fractional bits, less `0xa934`,
/// halved, and clamped to `[0, 0x7fff]`. `0xa934 / 65536` is 0.661, which is
/// `-log2(0.4)/2`: the weight is zero for a measure of 0.4 or more and
/// reaches full scale at 0.1. A small measure means voiced, so a large
/// weight does too.
///
/// Reference routine: `0x10310dd0`.
fn log_weight8(out: &mut [i16], src: &[i32], shifts: &[i16]) {
    for i in 0..8 {
        let hi = high16(shl_sat(src[i], shifts[i]));
        out[i] = if hi == 0 {
            0x7fff
        } else {
            let h = log2_q(hi, 0) >> 1;
            let neg = if h == i32::MIN {
                i32::MAX
            } else {
                h.wrapping_neg()
            };
            let d = neg.wrapping_sub(0xa934);
            if d < 0 {
                0
            } else if d <= 0xfffe {
                high16(d.wrapping_add(1).wrapping_shl(0xf))
            } else {
                0x7fff
            }
        };
    }
}

/// Fill in the harmonic amplitude vector of the parameter block to be
/// transmitted.
///
/// `par` is the parameter block, `slot` the half-frame index and `base` the
/// frame's slot base; their 16-bit sum is the absolute slot number that
/// selects the row of the spectrum matrix `spec` and its exponent in `exps`.
/// `state` is the retained parameter block, whose word [`PREV_SMOOTHED_W0`]
/// holds [`smooth_peak`]'s smoothed fundamental.
///
/// Only `slot == 0` does any work. The amplitude vector at `par[P_MAGS..]`,
/// `par[P_L]` words long, is produced in one of two ways:
///
/// * **class 2** (background level, `par[P_CLASS] == 2`) copies it wholesale
///   from `template[1..]`. No spectrum is consulted.
/// * otherwise [`slot_harmonic_levels`] integrates the slot's 129-bin
///   spectrum over the harmonic bands implied by the fundamental in
///   `par[P_W0]`, adds `level_bias`, biases and clamps the result, and — when
///   bit 0 of the voicing dibit map at `par[P_VOICE]`, the lowest band's
///   voiced bit, is set — runs [`smooth_peak`] over the lowest harmonics.
///
/// After this the reference can pass the block to an optional per-slot
/// callback, for either half-frame; nothing enables it, so this
/// implementation omits it.
///
/// Reference routine: `0x1030c480`.
pub(crate) fn slot_amplitudes(
    par: &mut [i16],
    state: &mut [i16],
    slot: i16,
    base: i16,
    level_bias: i16,
    template: &[i16],
    spec: &[i16],
    exps: &[i16],
) {
    let abs = (base as u16).wrapping_add(slot as u16);

    if slot == 0 {
        if par[P_CLASS] == 2 {
            let n = par[P_L];
            copy16(&mut par[P_MAGS..], &template[1..], n);
        } else {
            let flags = ((par[P_VOICE + 1] as u16 as u32) << 16) | par[P_VOICE] as u16 as u32;
            let (step, n) = (par[P_W0], par[P_L]);
            slot_harmonic_levels(
                &mut par[P_MAGS..],
                step,
                n,
                flags as i32,
                state,
                level_bias,
                spec,
                exps,
                abs as i16,
            );
        }
    }
}

/// Harmonic log magnitudes for one analysis slot, biased, with the lowest
/// harmonics optionally raised.
///
/// 1. [`harmonic_log_mags`] integrates that slot's 129-bin magnitude spectrum
///    — `spec` is a matrix of `0x204` bytes (129 `i32`) per slot — over the
///    harmonic bands implied by `step`, adds `offset`, and writes `n` log
///    magnitudes to `out`. The slot's own block exponent comes from `exps`.
/// 2. [`bias_clamp`] adds a fixed `+170` to every log magnitude with
///    saturation and clamps the result to `0x77ff`.
/// 3. When bit 0 of `flags` is set, [`smooth_peak`] limits how far the
///    lowest harmonics of `out` fall below their upper neighbours and updates
///    the smoothed fundamental held at `state[PREV_SMOOTHED_W0]`.
///
/// So the bias and clamp are unconditional while step 3 is not: the caller
/// turns it on when the lowest band is voiced.
///
/// Reference routine: `0x10310750`.
fn slot_harmonic_levels(
    out: &mut [i16],
    step: i16,
    n: i16,
    flags: i32,
    state: &mut [i16],
    offset: i16,
    spec: &[i16],
    exps: &[i16],
    slot: i16,
) {
    let si = slot as i32 as usize;
    harmonic_log_mags(
        out,
        step,
        n as u16,
        &spec[si * SPEC_ROW_WORDS..],
        exps[si],
        offset,
    );
    bias_clamp(out, n);
    if flags & 1 != 0 {
        smooth_peak(out, &mut state[PREV_SMOOTHED_W0], step);
    }
}

/// Integrate the magnitude-squared spectrum over harmonic bands and emit each
/// band's log magnitude.
///
/// This is the amplitude-estimation stage. `step` is the fundamental
/// expressed as a Q11 bin increment (`inc = step·32` in Q16), and the walk
/// starts half a step in, at bin `0.5 + step/2` in Q16. For each of `n`
/// harmonics:
///
/// * the band runs from the current Q16 position to the next, clamped at bin
///   `0x7f`;
/// * the two end bins are **partially** weighted — the first by `1 − frac`
///   via the 32×16 multiply [`mul_q15`], the last by `frac` — and every whole
///   bin between them is added at full weight;
/// * the total accumulates in 64 bits, is normalised by [`norm64`] and
///   shifted with [`shl64`] / [`sar64`], keeping only the low dword;
/// * the mantissa is `high16` of that dword and the exponent is
///   `spec_exp − shift`.
///
/// The log is taken by [`log2_at_q`] at exponent 5 — the base-2 logarithm of
/// the band's power with ten fractional bits, which is the logarithm of its
/// magnitude at Q11 — and biased by `offset`. A band that normalises to a
/// zero mantissa, or whose exponent has fallen below `−0x3b`, is floored at
/// `-0x7800` with no bias added.
///
/// Domain: `step > 0` and small enough that the walk stays inside the 129-bin
/// spectrum; `spec` is the raw state words of the row, so it must be
/// indexable to word `2 * 0x7f + 1`.
///
/// Reference routine: `0x103108c0`.
pub(crate) fn harmonic_log_mags(
    out: &mut [i16],
    step: i16,
    n: u16,
    spec: &[i16],
    spec_exp: i16,
    offset: i16,
) {
    let inc = ((step as i32) << 9) >> 4;
    let acc0 = (inc >> 1).wrapping_add(0x8000);
    if (n as i16) <= 0 {
        return;
    }

    let mut pos_hi = high16(acc0) as u16;
    let mut pos_lo = acc0 as u16;

    for level in &mut out[..n as usize] {
        // The reference keeps the Q16 position split across two registers;
        // rejoined, the update is simply `pos += inc`.
        let base = (up16(pos_hi as i16) as u32) | (pos_lo as u32);
        let acc = base.wrapping_add(inc as u32) as i32;

        let raw_hi = high16(acc) as u16;
        let next_hi = if 0x7f < (raw_hi as i16) { 0x7f } else { raw_hi };

        // Q15 fraction of the *previous* position: the first bin's share is
        // `1 − frac`, formed as `v - v·frac`.
        let w0 = ((pos_lo as u32) >> 1) as i32;
        let span = next_hi.wrapping_sub(pos_hi);
        let idx = (pos_hi as i16) as i32;

        let v0 = read_i32(spec, 2 * idx as usize);
        // The `i32::MIN` guard on the negation is unreachable: `w0` is a
        // 15-bit non-negative weight, so the product bottoms out at
        // `2·(-0x8000)·0x7fff = -0x7fff0000`, never at `-0x80000000`.
        let p0 = mul_q15(v0, w0);
        let p0 = if p0 == i32::MIN {
            i32::MAX
        } else {
            p0.wrapping_neg()
        };
        let first = p0.wrapping_add(v0);

        // Q15 fraction of the new position weights the last bin.
        let w1 = ((((acc as u32) >> 1) & 0x7fff) as i16) as i32;
        let v1 = read_i32(spec, 2 * (idx + (span as i16) as i32) as usize);
        let last = mul_q15(v1, w1);

        let mut acc64 = (first as i64).wrapping_add(last as i64);
        // The whole bins between the two ends.
        if (span as i16) > 1 {
            for k in 1..span as usize {
                acc64 = acc64.wrapping_add(read_i32(spec, 2 * (idx as usize + k)) as i64);
            }
        }

        let s = norm64(acc64 as u32, (acc64 >> 32) as u32) as i16;
        let shifted = if s < 0 {
            sar64(acc64, ((s as i32).wrapping_neg() as u32 & 0xff) as u8)
        } else {
            shl64(acc64, (s as u32 & 0xff) as u8)
        } as i32;

        let d = (spec_exp as u16).wrapping_sub(s as u16);
        let mant = high16(shifted);
        *level = if (d as i16) < -0x3b || mant == 0 {
            -0x7800
        } else {
            (log2_at_q(mant, d.wrapping_add(0x1e) as i16, 5) as i16).wrapping_add(offset)
        };

        pos_hi = next_hi;
        pos_lo = acc as u16;
    }
}

/// Limit how far the lowest harmonics fall below their upper neighbours, and
/// update the smoothed fundamental.
///
/// `arr` is the harmonic log magnitudes, `step` the fundamental and `*state`
/// its smoothed value from earlier frames. Starting at index `s` — 2 for
/// `step < 0x1112`, 1 for `step < 0x199b`, otherwise 0 — and working down
/// to index 0, `arr[s]` is raised to at least `arr[s + 1]` less
/// `step · 0x3c00 / 2^16` (added with saturation). The walk runs while the
/// high word of a running excess is at least 1: the excess starts at
/// `(s + 1)·step - 0.8·state` and each iteration replaces it by its high
/// word less `step`. `step >= 0x3334` skips the walk altogether.
///
/// `*state` then becomes `0.1·step + 0.9·state`. `arr` must hold at least 4
/// words.
///
/// Reference routine: `0x103107b0`.
fn smooth_peak(arr: &mut [i16], state: &mut i16, step: i16) {
    let s2 = *state;
    if step < 0x3334 {
        let mut s7: i16 = 0;
        if step < 0x199b {
            s7 = (step < 0x1112) as i16 + 1;
        }
        let mut excess: i32 = ((s7 as i32 + 1)
            .wrapping_mul(step as i32)
            .wrapping_mul(0x10000))
        .wrapping_add((s2 as i32).wrapping_mul(-0xcccc));
        loop {
            let s4 = ((excess as u32) >> 16) as i16;
            if s4 < 1 {
                break;
            }
            let nxt = (arr[s7 as usize + 1] as i32).wrapping_mul(0x10000) as u32;
            let prod = (step as i32).wrapping_mul(-0x3c00) as u32;
            let sum = prod.wrapping_add(nxt);
            let sat = if (((sum ^ prod) & (sum ^ nxt)) as i32) < 0 {
                (((nxt as i32) < 0) as u32).wrapping_add(0x7fff_ffff)
            } else {
                sum
            };
            let s3 = (sat >> 16) as i16;
            if arr[s7 as usize] < s3 {
                arr[s7 as usize] = s3;
            }
            s7 -= 1;
            excess = (s4 as i32)
                .wrapping_mul(0x10000)
                .wrapping_add((step as i32).wrapping_mul(-0x10000));
            if s7 < 0 {
                break;
            }
        }
    }
    *state = ((((step as i32).wrapping_mul(0xcccc) >> 3)
        .wrapping_add((s2 as i32).wrapping_mul(0xe666)) as u32)
        >> 16) as i16;
}

/// Add a fixed 170 to each of the first `n` words with saturation, then clamp
/// to `0x77ff`.
///
/// The add is done in the 32-bit domain (`x << 16` plus `170 << 16`) so that
/// it saturates as the reference's does; the effect is a saturating `+170` on
/// each 16-bit word followed by an upper clamp.
///
/// Reference routine: `0x103106f0`.
fn bias_clamp(v: &mut [i16], n: i16) {
    if n > 0 {
        for x in &mut v[..n as usize] {
            let a = (*x as i32).wrapping_mul(0x10000);
            let s = a.saturating_add(0x00aa_0000);
            let mut r = high16(s);
            if r > 0x77ff {
                r = 0x77ff;
            }
            *x = r;
        }
    }
}

/// Fixed-point exponent of the harmonic log-magnitude words the amplitude
/// stage produces and the spectral quantiser consumes: they are base-2
/// logarithms at Q11, so the linear magnitude is `2^(word / 2048)`.
///
/// Two independent places in the codec pin this:
///
/// * `expand_log_mags` turns the vector back
///   into linear magnitudes with `pow2_scaled(word, 4, _)`, which evaluates
///   `2^(word · 2^(4−15))` = `2^(word / 2048)`, and derives the shared block
///   exponent as `word >> 11`;
/// * the 6-bit gain codebook [`crate::engine::tables::GAIN64`], whose entries are added
///   straight onto this vector, is the published Annex E gain table times 2048.
pub const LOG_MAG_Q_SHIFT: i32 = 11;

/// The newest analysis spectrum's harmonic log magnitudes, biased exactly as
/// the packer's own amplitude stage biases them.
///
/// This is [`slot_harmonic_levels`] restricted to the newest spectrum row
/// (`slot = 0`) and to the two steps that are unconditional there: the band
/// integration of [`harmonic_log_mags`] over the 129-bin magnitude-squared
/// spectrum at `S+0x18` with its block exponent at `S+0x624`, then
/// [`bias_clamp`]'s `+170`. The optional [`smooth_peak`] step is *not*
/// applied — the packer enables it only when the lowest band is voiced, and
/// it carries a smoothed fundamental that only a full encode should advance.
///
/// `step` is the harmonic spacing as a Q11 bin increment over that 129-bin
/// spectrum: at a 256-point transform of 8 kHz audio one bin is 31.25 Hz, so a
/// fundamental of `ω₀` radians/sample is `ω₀ · 128/π` bins and
/// `step = round(ω₀ · 128/π · 2048)`. `offset` is the packer's log-magnitude
/// bias, zero on every path the P25 wrapper takes.
///
/// Domain: `out` at least `n` words, `n` in `1..=56`, and `step` positive and
/// small enough that `n` bands stay inside the spectrum.
pub(crate) fn spectrum_harmonic_log_mags(
    out: &mut [i16],
    st: &[i16],
    step: i16,
    n: i16,
    offset: i16,
) {
    harmonic_log_mags(out, step, n as u16, &st[S_SPEC..], st[S_SPEC_EXP], offset);
    bias_clamp(out, n);
}
