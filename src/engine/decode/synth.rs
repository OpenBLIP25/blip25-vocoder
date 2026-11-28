//! One half-frame of synthesis: prepare the spectrum, run the voiced and
//! unvoiced synthesisers, and filter the sum into PCM.

use crate::engine::decode::enhance::{
    enhance_spectrum, envelope_phase_terms, expand_log_mags, refine_mags, track_w0_if_voiced,
    weight_harmonics_by_freq_sq,
};
use crate::engine::decode::noise::synthesise_noise_subframe;
use crate::engine::decode::state::{
    S_ALLOC, S_GIVEUP_PARAMS, S_HISTORY, S_HOLD_PARAMS, S_NOISE, S_PHASE_TERMS, S_RESON,
    S_SHAPE_EXP, S_SHAPE_MANT, S_TRACKED_W0, S_VOICED,
};
use crate::engine::decode::tone::{retune_tone_from_prev, tone_frame_fixup};
use crate::engine::decode::voiced::synthesise_voiced_subframe;
use crate::engine::decode::voicing::voicing_setup;
use crate::engine::fixed::{mul_q15, read_i32, write_i32};
use crate::engine::params::{copy_params_clear_40_41, TAG_WORDS};
use crate::engine::vector::{fill16, round_block_i32};

/// Synthesise one half-frame of PCM from a decoded parameter block.
///
/// This is the decoder's inner sequencer: it conditions the parameter block,
/// runs the unvoiced and voiced synthesisers into one accumulator, then
/// filters and rescales the result. In order:
///
/// 1. **Conditioning**, skipped entirely when bit 0 of [`S_HISTORY`] is set
///    (the frame was not decoded, so the block is a copy of the hold or
///    give-up block, which has already been through this step):
///    * frame class 1 writes the Hilbert transform of the log magnitudes
///      into the voiced state's per-harmonic phase terms at [`S_PHASE_TERMS`]
///      ([`envelope_phase_terms`]); every other class zeroes those 0x38 words;
///    * [`expand_log_mags`] turns the coded log magnitudes into linear
///      amplitudes with a common block exponent in word `0x42`;
///    * class 1 additionally runs [`enhance_spectrum`], which enhances the
///      amplitudes and updates the running energy estimate at
///      [`S_SHAPE_MANT`] / [`S_SHAPE_EXP`];
///    * a class-2 block is saved into [`S_GIVEUP_PARAMS`].
/// 2. **Voicing tags.** [`voicing_setup`] expands the block's voicing into a
///    0x38-word per-harmonic tag vector, a local here.
/// 3. **Parameter fixups**, three mutually exclusive cases:
///    * `params[1] == 0xff`, speech or silence: on `half == 0` the tracked
///      fundamental at [`S_TRACKED_W0`] is advanced by
///      [`track_w0_if_voiced`], then [`weight_harmonics_by_freq_sq`] rolls
///      off the harmonics below it and [`refine_mags`] boosts the top of the
///      band and renormalises the vector;
///    * otherwise word 1 is a tone code. When word 0 of the bit-allocation
///      descriptor ([`S_ALLOC`]) is 1, an AMBE stream, the tone's harmonic
///      is kept consistent with the hold block at [`S_HOLD_PARAMS`]
///      ([`retune_tone_from_prev`]); otherwise the block is forced to a pure
///      tone ([`tone_frame_fixup`]).
/// 4. **Synthesis** into an `n`-sample 32-bit accumulator: the unvoiced bands
///    via [`synthesise_noise_subframe`], then the voiced harmonics cross-faded
///    in by [`synthesise_voiced_subframe`], which reads the hold block as the
///    previous half-frame. Both are given the tracked fundamental.
/// 5. **Output**: the high-pass cascade [`resonator3`] runs over the
///    accumulator with its state at [`S_RESON`], and [`round_block_i32`]
///    takes it from block exponent `0x11` to `i16` at exponent `0xf`: a left
///    shift by two, rounding, and the high word, all saturating.
/// 6. The block becomes the hold block ([`copy_params_clear_40_41`] into
///    [`S_HOLD_PARAMS`]), which the next call treats as the previous
///    half-frame.
///
/// **Tag pointers.** The reference keeps a pointer to the tag vector in words
/// `0x40/0x41` of each block and reaches the tags through it; here the vector
/// is passed explicitly and those words are not used, except that the current
/// block's pair is zeroed before the copy in step 6, as the reference does.
/// The reference also expands the hold block's voicing into a second vector
/// that nothing reads; that call is omitted. It does, however, leave that
/// vector's stale address in the hold block's pair (`+0x4f0/+0x4f2`), so those
/// two words must be excluded when the state is compared with the
/// reference's.
///
/// `out` receives `n` PCM samples. `params` is the 0x44-word parameter block;
/// `half` is 0 for the first half-frame of a frame. `hilbert`, `cos_tbl` and
/// `sqrt_tbl` are the Hilbert-transformer taps, the blob that begins with the
/// cosine table, and the noise window table.
///
/// Domain: `1 <= n <= 84` — the accumulator holds 84 samples.
///
/// Reference routine: `0x1030c520`.
pub(crate) fn dec_synth_subframe(
    params: &mut [i16],
    out: &mut [i16],
    n: i16,
    half: i16,
    state: &mut [i16],
    hilbert: &[i16],
    cos_tbl: &[i16],
    sqrt_tbl: &[i16],
) {
    if state[S_HISTORY] as u16 & 1 == 0 {
        if params[0] == 1 {
            envelope_phase_terms(
                &mut state[S_PHASE_TERMS..],
                &params[8..],
                params[2],
                hilbert,
            );
        } else {
            fill16(&mut state[S_PHASE_TERMS..], 0, 0x38);
        }

        {
            let count = params[2] as u16;
            let (head, tail) = params.split_at_mut(0x42);
            expand_log_mags(&mut head[8..], &mut tail[0], count);
        }

        if params[0] == 1 {
            let omega = params[6];
            let count = params[2];
            let (phead, ptail) = params.split_at_mut(0x42);
            let (shead, stail) = state.split_at_mut(S_SHAPE_EXP);
            enhance_spectrum(
                &mut phead[8..],
                &mut ptail[0],
                &mut shead[S_SHAPE_MANT],
                &mut stail[0],
                omega,
                count,
                cos_tbl,
            );
        }

        if params[0] == 2 {
            copy_params_clear_40_41(&mut state[S_GIVEUP_PARAMS..], params);
        }
    }

    let mut tags = [0i16; TAG_WORDS];
    voicing_setup(params, &mut tags);
    // The reference also expands the hold block's voicing here; nothing reads
    // the result, so that call is omitted.

    if params[1] == 0xff {
        if half == 0 {
            let flags = read_i32(params, 4) as u32;
            state[S_TRACKED_W0] =
                track_w0_if_voiced(state[S_TRACKED_W0] as u16, params[6], flags) as i16;
        }
        weight_harmonics_by_freq_sq(params, state[S_TRACKED_W0]);
        refine_mags(params);
    } else if state[S_ALLOC] == 1 {
        let (hold_lo, hold) = state.split_at(S_HOLD_PARAMS);
        let _ = hold_lo;
        retune_tone_from_prev(params, &mut tags, hold);
    } else {
        tone_frame_fixup(params, cos_tbl);
    }

    // The accumulator starts at zero.
    let mut acc = [0i32; 84];
    let tracked_w0 = state[S_TRACKED_W0];

    synthesise_noise_subframe(
        &mut acc,
        n,
        &mut state[S_NOISE..],
        params,
        &tags,
        tracked_w0,
        sqrt_tbl,
    );

    {
        let (lo, hi) = state.split_at_mut(S_HOLD_PARAMS);
        synthesise_voiced_subframe(
            &mut acc,
            n,
            &mut lo[S_VOICED..],
            params,
            &tags,
            hi,
            tracked_w0,
            cos_tbl,
        );
    }

    // The reference filters in place; `resonator3` consumes `src[i]` before
    // writing `dst[i]`, so filtering from a snapshot is equivalent.
    let mut reson = [0i32; 6];
    for (k, r) in reson.iter_mut().enumerate() {
        *r = read_i32(state, S_RESON + 2 * k);
    }
    let src = acc;
    resonator3(&mut acc, &src, &mut reson, n);
    for (k, r) in reson.iter().enumerate() {
        write_i32(state, S_RESON + 2 * k, *r);
    }

    round_block_i32(out, 0xf, &acc, 0x11, n as u16);

    params[0x40] = 0;
    params[0x41] = 0;
    copy_params_clear_40_41(&mut state[S_HOLD_PARAMS..], params);
}

/// The output high-pass: a DC blocker followed by a second-order section,
/// over `n` 32-bit samples.
///
/// The first stage is `y1 = x - x' + 0x78ab·y1'` (a zero at DC, a pole at
/// about 0.943); the second adds a double zero at DC and the pole pair
/// `2·0x7c20·z⁻¹ − 0x78af·z⁻²` (Q15 coefficients, applied with [`mul_q15`]).
/// Both stages accumulate in 64 bits. Each stage's stored output saturates to
/// 32 bits, but the second stage continues from the first stage's
/// *unsaturated* sum.
///
/// `state` is six words: `[0]` the previous input, `[1]` and `[2]` the
/// previous first-stage output, `[4]` the one before it, `[3]` and `[5]` the
/// last two outputs.
///
/// Reference routine: `0x1030fca0`.
fn resonator3(dst: &mut [i32], src: &[i32], state: &mut [i32], n: i16) {
    if n <= 0 {
        return;
    }
    for i in 0..n as usize {
        let x = src[i];

        // A 64-bit accumulator with two saturating stores.
        let acc1 = (mul_q15(state[1], 0x78ab) as i64) - (state[0] as i64) + (x as i64);
        let sat1 = acc1.clamp(i32::MIN as i64, i32::MAX as i64) as i32;

        state[1] = sat1;
        let s2 = state[2];
        state[0] = x;
        let s4 = state[4];
        let s3 = state[3];
        state[2] = sat1;
        state[4] = s2;

        let acc2 = acc1 + (s4 as i64) - 2 * (s2 as i64) + 2 * (mul_q15(s3, 0x7c20) as i64);

        let s5 = state[5];
        state[5] = s3;
        let acc3 = acc2 - (mul_q15(s5, 0x78af) as i64);
        let out = acc3.clamp(i32::MIN as i64, i32::MAX as i64) as i32;

        state[3] = out;
        dst[i] = out;
    }
}
