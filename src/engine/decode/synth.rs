//! One half-frame of synthesis: prepare the spectrum, run the voiced and
//! unvoiced synthesisers, and filter the sum into PCM.
use crate::engine::decode::enhance::{
    expand_log_mags, refine_mags, shape_spectrum_by_voicing, smooth_level_if_voiced,
    spectral_slope, weight_harmonics_by_freq_sq,
};
use crate::engine::decode::noise::synthesise_noise_subframe;
use crate::engine::decode::state::{
    S_ALLOC, S_GIVEUP_PARAMS, S_HISTORY, S_HOLD_PARAMS, S_LEVEL, S_NOISE, S_RESON, S_SHAPE_EXP,
    S_SHAPE_MANT, S_SLOPE, S_VOICED,
};
use crate::engine::decode::tone::{retune_from_pitch_msg, tone_frame_fixup};
use crate::engine::decode::voiced::synthesise_voiced_subframe;
use crate::engine::decode::voicing::voicing_setup;
use crate::engine::fixed::{mul_q15, read_i32, write_i32};
use crate::engine::params::{copy_params_reset_phase, TAG_WORDS};
use crate::engine::vector::{fill16, round_block_i32};

/// `0x1030c520` — synthesise one 10 ms half-frame of PCM from a decoded
/// parameter block.
///
/// This is the decoder's inner sequencer: it conditions the parameter block,
/// builds the two harmonic banks, filters and rescales the result. In order:
///
/// 1. **Conditioning** (skipped entirely when the bypass bit `state[0x7ba].0`
///    is set — the "parameters were already conditioned" path used when a
///    frame is repeated):
///    * mode 1 writes the spectral slope of the harmonic vector into the
///      voiced state's phase-residual window ([`spectral_slope`],
///      `0x103178a0`); every other mode zeroes those 0x38 words. The slope
///      shares storage with the residual, so a mode-1 frame deliberately
///      re-seeds it;
///    * [`expand_log_mags`] (`0x103176b0`) turns the coded log magnitudes into
///      linear amplitudes with a common block exponent in word `0x42`;
///    * mode 1 additionally runs [`shape_spectrum_by_voicing`] (`0x10317aa0`),
///      which folds the voicing decision into the amplitudes and updates the
///      shaper's leaky level at `state[0x7c0]`;
///    * mode 2 (a signalling tone) snapshots the block into the tone slot at
///      byte `0x4f8`.
/// 2. **Voicing tags.** Each block's word-`0x40` pointer is aimed at a 0x38-word
///    stack vector and [`voicing_setup`] (`0x1030cc90`) fills it — once for the
///    current block, once for the previous. Those vectors are locals here.
/// 3. **Parameter fixups**, three mutually exclusive cases:
///    * `params[1] == 0xff` is ordinary speech: on `half == 0` the tracked
///      level is advanced by [`smooth_level_if_voiced`] (`0x10317780`), then
///      [`weight_harmonics_by_freq_sq`] (`0x1030cb40`) applies the `f²` tilt
///      and [`refine_mags`] (`0x1030c700`) renormalises the vector;
///    * otherwise word 1 is a signalling code. With `state[0x7a0] == 1` the
///      previous block is treated as a pitch message
///      ([`retune_from_pitch_msg`], `0x1030ca70`); otherwise the block is
///      forced to a pure tone ([`tone_frame_fixup`], `0x1030c970`).
/// 4. **Synthesis** into an `n`-sample Q31 accumulator: the unvoiced bands via
///    [`synthesise_noise_subframe`] (`0x103181f0`), then the voiced harmonics
///    cross-faded in by [`synthesise_voiced_subframe`] (`0x10318b00`). Both are
///    driven by the same tracked level.
/// 5. **Output**: the DC blocker / resonator cascade [`resonator3`]
///    (`0x1030fca0`) runs *in place* over the accumulator, and
///    [`round_block_i32`] (`0x10317480`) rounds Q31 exponent `0x11` down to
///    `i16` exponent `0xf` — the fixed 1/16384 conversion of SPEC §7.2.
/// 6. The current block is promoted to "previous frame"
///    ([`copy_params_reset_phase`], `0x1030c8b0`) after its own tag pointer is
///    cleared.
///
/// **The previous block's voicing tags are dead.** The second `voicing_setup`
/// in step 2 fills a stack vector that nothing in this call — or anywhere
/// downstream of it — ever reads: the voiced synthesiser takes the *current*
/// block's tags, and the vector's storage dies with the frame. Deleting the
/// call is bit-exactly indistinguishable (confirmed by mutation). It is kept
/// here because the original does it.
///
/// **The previous block's tag pointer is left dangling.** Step 2 stores a stack
/// address into `state[0x4f0/0x4f2]` and nothing ever clears it, so after the
/// call those two words hold a pointer into a dead frame. Only the *current*
/// block's pair is zeroed. The port cannot reproduce a stack address and
/// therefore leaves those two words untouched; they are the one part of the
/// state block a differential test must exclude.
///
/// `out` receives `n` PCM samples. `state` must be at least
/// [`DEC_STATE_WORDS`] long; `params` is the 0x44-word block.
///
/// Domain: `1 <= n <= 84` — the original's accumulator is a 336-byte stack
/// buffer, and a longer half-frame overruns it. SPEC §6 clamps the request to
/// `[76, 84]`.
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
            spectral_slope(&mut state[S_SLOPE..], &params[8..], params[2], hilbert);
        } else {
            fill16(&mut state[S_SLOPE..], 0, 0x38);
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
            shape_spectrum_by_voicing(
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
            copy_params_reset_phase(&mut state[S_GIVEUP_PARAMS..], params);
        }
    }

    // Each block's word 0x40/0x41 is aimed at one of these; the pointer itself
    // is not modelled (see the note above).
    let mut tags = [0i16; TAG_WORDS];
    voicing_setup(params, &mut tags);
    // The original also runs `voicing_setup` over the *previous* block into a
    // second stack vector. Nothing — here or downstream — ever reads it (see
    // the note above), so the call and its 0x38-word buffer are dropped.

    if params[1] == 0xff {
        if half == 0 {
            let flags = read_i32(params, 4) as u32;
            state[S_LEVEL] = smooth_level_if_voiced(state[S_LEVEL] as u16, params[6], flags) as i16;
        }
        weight_harmonics_by_freq_sq(params, state[S_LEVEL]);
        refine_mags(params);
    } else if state[S_ALLOC] == 1 {
        let (msg_lo, msg_hi) = state.split_at(S_HOLD_PARAMS);
        let _ = msg_lo;
        retune_from_pitch_msg(params, &mut tags, msg_hi);
    } else {
        tone_frame_fixup(params, cos_tbl);
    }

    // The original clears `2·n` words of a 336-byte stack buffer; a fresh
    // zeroed array is the same thing.
    let mut acc = [0i32; 84];
    let level = state[S_LEVEL];

    synthesise_noise_subframe(
        &mut acc,
        n,
        &mut state[S_NOISE..],
        params,
        &tags,
        level,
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
            level,
            cos_tbl,
        );
    }

    // `resonator3` is called with `dst == src`; it consumes `src[i]` before
    // writing `dst[i]`, so a snapshot is equivalent.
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
    copy_params_reset_phase(&mut state[S_HOLD_PARAMS..], params);
}

fn resonator3(dst: &mut [i32], src: &[i32], state: &mut [i32], n: i16) {
    if n <= 0 {
        return;
    }
    for i in 0..n as usize {
        let x = src[i];

        // The compiler inlines a 64-bit accumulator with two saturating
        // stores; reproduced here with i64 directly.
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
