//! Per-slot analysis for the packer: band weights and levels for one
//! half-frame, and the harmonic log magnitudes the amplitude coder quantises.
use crate::engine::encode::pitch::pitch_select;
use crate::engine::encode::state::{EXP0, ROW_W, SPEC};
use crate::engine::fixed::{high16, mul_q15, norm64, read_i32, sar64, shl64, shl_sat, up16};
use crate::engine::math::{log2_at_q, log2_q};
use crate::engine::quant::harmonic_dft;
use crate::engine::vector::copy16_batch3;

/// The pointer block the slot driver at `0x1030c3f0` is handed. Byte offsets
/// into the original structure are given for traceability; the engine builds it
/// once per frame and walks the slots.
pub(crate) struct SlotCtx<'a> {
    /// `+0x00` — the sub-band history matrix, eight words per slot.
    pub bands: &'a [i16],
    /// `+0x04` — the per-slot sub-band magnitudes, eight words per slot.
    pub mags: &'a [i16],
    /// `+0x08` — the five pitch candidates.
    pub pitch_cand: &'a [i16],
    /// `+0x0c` — the five matching pitch errors.
    pub pitch_err: &'a [i16],
    /// `+0x10` — the pitch the previous frame settled on.
    pub pitch_target: i16,
    /// `+0x28` — per-slot band energies, eight words per slot.
    pub energies: &'a [i16],
    /// `+0x2c` — the block exponent of each slot's energies.
    pub energy_exp: &'a [i16],
    /// `+0x30` — one activity bit per slot, read as a 16-bit register.
    pub active_mask: i32,
}

/// `0x1030c3f0` — drive one analysis slot: spectral weights, band levels and
/// the pitch choice.
///
/// `slot = (base + half) & 0xffff` selects the slot; `half` is the half-frame
/// index, so consecutive calls walk the analysis history. Three stages, in
/// order:
///
/// 1. [`slot_band_weights`] (`0x10310c50`) turns the slot's magnitudes into
///    eight `-log2` weights in `weights`, floors the same magnitudes into
///    `clamped`, and produces a spectral-tilt bit. The neighbour stride it is
///    given is `1` for slot ≤ 1 and `2` above — i.e. the very first slots
///    compare against their immediate neighbour and later ones skip one.
/// 2. [`log_band_levels`] (`0x10310a80`) maps the slot's eight band energies,
///    at that slot's own block exponent, to `levels`. The tilt argument is a
///    hard zero here: the high-band de-emphasis is *not* used on this path.
/// 3. [`pitch_select`] (`0x10310540`) picks among the five pitch candidates,
///    using `slot` as the candidate index and `1 - half` as the fallback, and
///    the doubled result is stored to `out[6]` (byte `+0x0c` of the caller's
///    frame block).
///
/// The tilt bit `slot_band_weights` returns is written back into the *caller's
/// own argument slot* for `half` and then discarded — `pitch_select` still sees
/// the original `half`, because the compiler had already copied it to a
/// register. That is SPEC §4.2's "a reused stack slot rendered as a write to a
/// parameter"; it is not observable and this port does not model it.
///
/// The original passes a ninth argument to `0x10310c50` (the difference of two
/// state words at `+0x44`/`+0x46`) that the callee never reads. It is dropped.
///
/// Domain: `slot` in `0..` such that `slot ± stride` index `bands`, and
/// `slot` in `0..5` so `pitch_select`'s candidate index is in range.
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
    log_band_levels(levels, &ctx.energies[si * 8..], ctx.energy_exp[si], 0);

    let p = pitch_select(
        ctx.pitch_cand,
        ctx.pitch_err,
        ctx.pitch_target,
        slot,
        (1i32.wrapping_sub(half)) as i16,
    );
    out[6] = p as i16;
}

/// `0x10310a80` — map eight band energies to a log-domain level, with an
/// optional high-band tilt.
///
/// For each band, `log2_at_q(src[i], exp, 6)` gives `log2` of the energy at
/// Q6; the level is `(-0x4a3 - log2) · 2^16`, i.e. an offset and a negation so
/// that a *smaller* energy maps to a *larger* number. When `tilt` is non-zero
/// the four upper bands (index > 3) are pulled down by a further `0x200` at
/// Q16 — a fixed high-frequency de-emphasis. Negative results clamp to zero,
/// so the map is one-sided, and the answer is finally scaled by 32
/// ([`shl_sat`] by 5) and taken as its high word.
///
/// A zero energy short-circuits to `0x7fff` rather than taking the logarithm of
/// zero.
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

/// `0x10310c50` — per-slot spectral weights and a spectral-tilt bit.
///
/// One analysis slot's eight sub-band magnitudes are turned into eight
/// inverse-energy weights, plus a single flag that says whether the slot's
/// energy leans towards the high bands.
///
/// `slot` indexes an eight-word-per-slot matrix; `stride` is the neighbour
/// distance, so `slot ± stride` are the adjacent slots. `active_mask` carries
/// one bit per slot (bit `slot + 2`), and the whole computation is skipped —
/// weights and flag zeroed — when the current slot's bit is clear.
///
/// Data flow when the slot is active:
///
/// - `mags[slot]`, floored at 1, is copied to `clamped` (this happens
///   unconditionally, before the gate).
/// - The same eight words go through the 8-point harmonic cosine transform
///   [`harmonic_dft`], keeping two coefficients. The flag is
///   `2·c1 + c0 < 0` — c0 is the slot's mean level and c1 its first cosine
///   moment, so the test is a spectral tilt with the tilt weighted twice.
/// - The eight per-band accumulators come from the slot history `bands`: with a
///   neighbour available ([`band_min_of_max`], the `min(max(prev, next), cur)`
///   floor) or, for slot 0 or an inactive neighbour, from [`voiced_scale8`].
/// - [`log_weight8`] converts those to `-log2` weights. Its per-band shift
///   vector is **four zeros followed by four copies of the tilt flag**, built
///   on the stack as one zeroed `i64` and two copies of `flag | flag << 16`.
///   So a high-leaning slot pre-scales the upper four bands by 2.
///
/// The activity mask is read as a 16-bit register, so the shift count is masked
/// to 5 bits and a count of 16..31 is a full sign fill of the *low half*; the
/// caller's high half is never consulted (SPEC §4.2).
///
/// Domain: `slot - stride` and `slot + stride` must be valid slot indices.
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

    for j in 0..8 {
        let v = m[j];
        clamped[j] = if v < 1 { 1 } else { v };
    }

    let mask16 = active_mask as i16 as i32;
    let sh_cur = ((slot as u32).wrapping_add(2) as u8 & 0x1f) as u32;
    if (mask16 >> sh_cur) & 1 == 0 {
        out[..8].fill(0);
        *flag = 0;
        return;
    }

    copy16_batch3(out, m, 8);
    harmonic_dft(out, 8, 2, cos_tbl);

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

    log_weight8(out, &acc, 0, &shifts);
}

/// `0x10310b10` — eight-band `min(max(prev, next), cur)`, promoted to Q31.
///
/// `flags` is a bitmap of which neighbouring bands are usable: bit `a+b+2`
/// gates `next`, bit `b-a+2` gates `prev`, and a clear bit substitutes `cur`
/// for that neighbour (making the corresponding term a no-op). The eight
/// results are stored as `value << 16` in a 32-bit array. `a` and `b` are
/// signed byte band indices in the original.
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

/// `0x10310ba0` — scale eight spectral amplitudes according to two voicing
/// bits, producing Q31 accumulators.
///
/// For each of the 8 words: if bit `(a + 2 + b)` and bit `(b + 2)` of `vmask`
/// are both set, the corresponding `aux` value selects a gain — below `0x1127`
/// a fixed 0xab86 (an unsigned 43910, confirmed in the disassembly, not a
/// negative constant), between `0x1127` and `0x1999` the value `aux*5`
/// truncated to 16 bits, and above that no scaling. Otherwise the input passes
/// through as `src << 16`. Shift counts are taken modulo 32 on a 16-bit
/// register, so out-of-range bit numbers select the sign bit.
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

/// `0x10310dd0` — turn eight block-floating magnitudes into eight Q15 weights
/// on a log scale.
///
/// For each band: shift the 32-bit magnitude by its per-band exponent with
/// [`shl_sat`], take the high word, and if that is zero emit `0x7fff`.
/// Otherwise `w = -log2(m)/2`, offset by `0xa934` and rescaled by `2^15`,
/// clamped to `[0, 0x7fff]`. So a large magnitude gives a small weight — this
/// is an inverse-energy weighting, and the `0xa934` offset is the log of the
/// magnitude at which the weight reaches zero.
///
/// The original's third argument is never read; it is kept in the signature so
/// the call site still lines up.
fn log_weight8(out: &mut [i16], src: &[i32], _unused: u32, shifts: &[i16]) {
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

/// Everything `0x1030c480` reaches through its context pointer, which the
/// original addresses as raw byte offsets into a caller-owned struct.
pub(crate) struct SlotContext {
    /// `+0x1c`, `+0x20` — opaque pointers forwarded to the sink.
    pub sink_a: u32,
    pub sink_b: u32,
    /// `+0x30` — first (16-bit) argument of the sink.
    pub sink_arg0: u16,
    /// `+0x32` — non-zero enables the sink.
    pub sink_enable: i16,
    /// `+0x34`, `+0x38`, `+0x48` — further opaque sink arguments.
    pub sink_c: u32,
    pub sink_d: u32,
    pub sink_e: u32,
    /// `+0x40` — log-magnitude bias handed to `0x10310750`.
    pub level_bias: i16,
    /// `+0x42` — last (16-bit) argument of the sink.
    pub sink_arg9: u16,
}

/// The ten arguments `0x1030c480` pushes at its indirect sink call, in order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SinkCall {
    pub args: [u32; 10],
}

/// `0x1030c480` — finish one analysis slot's parameter block and hand it to the
/// registered sink.
///
/// `slot` is the sub-frame index and `base` the frame's slot base; their sum
/// (as a 16-bit value) is the absolute slot number used to index the spectrum
/// matrix and passed on to the sink.
///
/// On `slot == 0` — i.e. once per parameter block, not once per sub-frame — the
/// harmonic amplitude vector at `par[8..]` is produced, in one of two ways:
///
/// * **class 2** (repeat/silence) copies it wholesale from `template[1..]`,
///   `par[2] = L` words. No spectrum is consulted, which is what makes a repeat
///   frame cost nothing.
/// * otherwise [`slot_harmonic_levels`] (`0x10310750`) integrates the slot's
///   129-bin spectrum over the harmonic bands implied by the fundamental in
///   `par[6]`, biases and clamps it, and — because bit 0 of the voicing dibit
///   map at `par[4..6]` is the fundamental's own voicing bit — optionally
///   smears the peak.
///
/// The sink then runs for every class except 3 (tone), provided it is enabled.
/// It is a plain cdecl call of ten arguments, seven of them opaque context
/// words; the port returns them instead of calling, so a caller can dispatch
/// however it likes and a test can compare them word for word.
pub(crate) fn slot_amplitudes_and_dispatch(
    par: &mut [i16],
    state: &mut [i16],
    slot: i16,
    base: i16,
    ctx: &SlotContext,
    template: &[i16],
    spec: &[i16],
    exps: &[i16],
) -> Option<SinkCall> {
    let abs = (base as u16).wrapping_add(slot as u16);

    if slot == 0 {
        if par[0] == 2 {
            let n = par[2];
            copy16_batch3(&mut par[8..], &template[1..], n);
        } else {
            let flags = ((par[5] as u16 as u32) << 16) | par[4] as u16 as u32;
            let (step, n) = (par[6], par[2]);
            let (_, tail) = par.split_at_mut(8);
            slot_harmonic_levels(
                tail,
                step,
                n,
                flags as i32,
                state,
                ctx.level_bias,
                spec,
                exps,
                abs as i16,
            );
        }
    }

    if ctx.sink_enable != 0 && par[0] != 3 {
        return Some(SinkCall {
            args: [
                ctx.sink_arg0 as u32,
                ctx.sink_d,
                0, // filled in by the caller: the address of `par`
                ctx.sink_e,
                ctx.sink_c,
                ctx.sink_a,
                ctx.sink_b,
                slot as u16 as u32,
                abs as u32,
                ctx.sink_arg9 as u32,
            ],
        });
    }
    None
}

/// `0x10310750` — harmonic log magnitudes for one analysis slot, biased and
/// peak-smeared.
///
/// The amplitude-estimation stage seen from one slot up:
///
/// 1. [`harmonic_log_mags`] (`0x103108c0`) integrates that slot's 129-bin
///    magnitude spectrum — `spec` is a matrix of `0x204` bytes (129 `i32`) per
///    slot — over the harmonic bands implied by `step`, and writes `n` log
///    magnitudes to `out`. The slot's own block exponent comes from `exps`.
/// 2. [`bias_clamp`] (`0x103106f0`) adds a fixed `+170` to every log magnitude
///    with saturation and clamps the result to `0x77ff`.
/// 3. When bit 0 of `flags` is set, [`smooth_peak`] (`0x103107b0`) smears the
///    fundamental into the lowest bins of `out` and updates the leaky peak
///    tracker held at `state[0x40]` (byte `+0x80`).
///
/// So the peak smear is optional per call while the bias/clamp is not: the
/// caller turns it on only for the slot it is going to transmit.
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
    harmonic_log_mags(out, step, n as u16, &spec[si * ROW_W..], exps[si], offset);
    bias_clamp(out, n);
    if flags & 1 != 0 {
        smooth_peak(out, &mut state[0x40], step);
    }
}

/// `0x103108c0` — integrate the magnitude spectrum over harmonic bands and
/// emit each band's log magnitude.
///
/// This is the amplitude-estimation stage. `step` is the fundamental expressed
/// as a Q16 bin increment scaled by 32 (`inc = step·32`, i.e. `step` is Q11 in
/// bins), and the walk starts half a step in, at bin `0.5 + step/2` in Q16.
/// For each of `n` harmonics:
///
/// * the band runs from the current Q16 position to the next, clamped at bin
///   `0x7f`;
/// * the two end bins are **partially** weighted — the first by `1 − frac` via
///   the 32×16 multiply of [`mul32x16_bL2b1`], the last by `frac` — and every whole
///   bin between them is added at full weight;
/// * the total accumulates in 64 bits, is normalised by [`norm64`] and shifted
///   with `__allshl`/`__allshr`, keeping only the low word (SPEC §4.4);
/// * the mantissa is `high16` of that word and the exponent is
///   `spec_exp − shift`.
///
/// The log is taken by [`log2_at_q`] at Q5 and biased by `offset`. A band that
/// normalises to a zero mantissa, or whose exponent has fallen below `−0x3b`,
/// is floored at `-0x7800` — the same floor value that `0x103164b0` clamps to
/// and that `0x1031d6c0` uses as its log-domain origin.
///
/// Domain: `step > 0` and small enough that the walk stays inside the 129-bin
/// spectrum; `spec` is the raw state block words of the row, so it must be
/// indexable to word `2 * 0x7f + 1`.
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

    let mut count = n as u32;
    let mut pos_hi = high16(acc0) as u16;
    let mut pos_lo = acc0 as u16;
    let mut oi = 0usize;

    loop {
        // The original keeps the Q16 position split across two registers and
        // rejoins it here; per SPEC §4.2 this is an identity, `pos += inc`.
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
        if (span as i16) > 1 {
            let whole = span.wrapping_sub(1);
            for k in 0..whole as usize {
                acc64 = acc64.wrapping_add(read_i32(spec, 2 * (idx as usize + 1 + k)) as i64);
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
        out[oi] = if (d as i16) < -0x3b || mant == 0 {
            -0x7800
        } else {
            (log2_at_q(mant, d.wrapping_add(0x1e) as i16, 5) as i16).wrapping_add(offset)
        };

        oi += 1;
        count -= 1;
        if count == 0 {
            break;
        }
        pos_hi = next_hi;
        pos_lo = acc as u16;
    }
}

/// `0x103107b0` — spectral-envelope peak smear with leaky decay.
///
/// Spreads a scaled version of `p3` into up to three low bins of `arr`
/// (`arr[0..4]`), taking the running max, then updates the scalar `state` with
/// a leaky-integrator blend of `p3` and its previous value. `p3 >= 0x3334`
/// skips the spread. `arr` must be ≥4 words.
fn smooth_peak(arr: &mut [i16], state: &mut i16, p3: i16) {
    let s2 = *state;
    if p3 < 0x3334 {
        let mut s7: i16 = 0;
        if p3 < 0x199b {
            s7 = (p3 < 0x1112) as i16 + 1;
        }
        let mut iv: i32 = ((s7 as i32 + 1)
            .wrapping_mul(p3 as i32)
            .wrapping_mul(0x10000))
        .wrapping_add((s2 as i32).wrapping_mul(-0xcccc));
        loop {
            let s4 = ((iv as u32) >> 16) as i16;
            if s4 < 1 {
                break;
            }
            let nxt = (arr[s7 as usize + 1] as i32).wrapping_mul(0x10000) as u32;
            let prod = (p3 as i32).wrapping_mul(-0x3c00) as u32;
            let uv5 = prod.wrapping_add(nxt);
            let sat = if (((uv5 ^ prod) & (uv5 ^ nxt)) as i32) < 0 {
                (((nxt as i32) < 0) as u32).wrapping_add(0x7fff_ffff)
            } else {
                uv5
            };
            let s3 = (sat >> 16) as i16;
            if arr[s7 as usize] < s3 {
                arr[s7 as usize] = s3;
            }
            s7 -= 1;
            iv = (s4 as i32)
                .wrapping_mul(0x10000)
                .wrapping_add((p3 as i32).wrapping_mul(-0x10000));
            if s7 < 0 {
                break;
            }
        }
    }
    *state = ((((p3 as i32).wrapping_mul(0xcccc) >> 3)
        .wrapping_add((s2 as i32).wrapping_mul(0xe666)) as u32)
        >> 16) as i16;
}

/// `0x103106f0` — add a fixed 170 to each word with saturation, then clamp to
/// 0x77ff.
///
/// Works in the 32-bit domain (`x << 16` plus `170 << 16`) purely so the
/// saturating add is the same primitive used elsewhere; the effect is a
/// saturating `+170` on each 16-bit word followed by an upper clamp. This is a
/// noise-floor bias applied to a log-magnitude spectrum.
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
/// * `expand_log_mags` (`0x103176b0`) turns the vector back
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
/// [`bias_clamp`]'s `+170`. The optional peak smear is *not* applied — the
/// packer enables it only when the fundamental's own voicing bit is set, and it
/// carries a leaky tracker that only a full encode should advance.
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
    harmonic_log_mags(out, step, n as u16, &st[SPEC..], st[EXP0], offset);
    bias_clamp(out, n);
}
