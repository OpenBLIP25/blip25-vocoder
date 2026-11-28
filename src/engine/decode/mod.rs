//! The decoder: payload bits in, 8 kHz PCM out.
//!
//! [`dec_synth`] is the per-half-frame entry point. On the first half of a
//! frame it decodes the payload into a parameter block ([`frame`]), and on
//! both halves it renders 10 ms of audio from that block ([`synth`]).

pub(crate) mod conceal;
pub(crate) mod enhance;
pub(crate) mod frame;
pub(crate) mod noise;
pub(crate) mod state;
pub(crate) mod synth;
pub(crate) mod tone;
pub(crate) mod unpack;
pub(crate) mod voiced;
pub(crate) mod voicing;
use crate::engine::bitpack::init_bit_alloc_and_prev_params;
use crate::engine::decode::frame::{decode_frame_params, FrameTables};
use crate::engine::decode::state::{
    S_ALLOC, S_CTRL, S_FRAME_PARAMS, S_GIVEUP_PARAMS, S_HOLD_PARAMS, S_NOISE, S_NOMINAL_N,
    S_PREV_PARAMS, S_SHAPE_EXP, S_TONE_CODE, S_TONE_LEVEL, S_TRACKED_W0,
};
use crate::engine::decode::synth::dec_synth_subframe;
use crate::engine::fixed::rand_step;
use crate::engine::params::{frame_size_class, gain_for_rate, PARAM_WORDS};
use crate::engine::vector::{copy16, fill16};

/// Every constant table [`dec_synth`] forwards. `frame.blob` is the
/// `0x1037f978` region, which begins with the 512-entry cosine table the
/// synthesiser wants, so that table is not repeated here.
pub(crate) struct DecTables<'a> {
    /// The frame decoder's codebooks; see [`FrameTables`].
    pub frame: FrameTables<'a>,
    /// `0x10381c18` — the ten Hilbert-transformer taps, `18411 / (2k + 1)`.
    pub hilbert: &'a [i16],
    /// `0x10381c30` — `32767·sqrt(i/80)` for `i` in `0..=80`, the noise
    /// synthesis window.
    pub sqrt_tbl: &'a [i16],
}

/// `dec_init(state, mode)`: the decoder's power-on reset.
///
/// Offsets are byte offsets from the state base; `state.rs` names them.
///
/// 1. Zero the first `0x3f4` words (`0x7e8` bytes), the whole live state.
/// 2. Seed the two trackers: the spectral-energy estimate's exponent at
///    `+0x7c2` to −30 (its mantissa at `+0x7c0` stays zero) and the tracked
///    fundamental at `+0x7be` to `0x1c94`.
/// 3. Call [`frame_size_class`] on 0x20 and discard the result, as the
///    reference does. The call has no side effects.
/// 4. Cache the tone that flag `0x4000` replays: tone code `0x20` at
///    `+0x79c`, and at `+0x79e` its level, [`gain_for_rate`] at −10 dB.
/// 5. Initialise the hold and give-up parameter blocks at `+0x470` and `+0x4f8`
///    to a silence frame ([`init_param_block`]).
/// 6. Prime the 0x54-word noise ring at `+0x64a` by stepping the generator
///    whose seed is at `+0x648` ([`rand_step`]) 84 times. The seed word was
///    just zeroed, so the noise sequence is the same after every `dec_init`.
/// 7. Build the bit-allocation descriptor at `+0x7a0` for `mode` (0 = IMBE,
///    anything else AMBE half rate) and reset the previous-frame block at
///    `+0x580` ([`init_bit_alloc_and_prev_params`]).
///
/// `state` must be at least `0x3f4` words long.
///
/// Reference routine: `0x10309cd0`.
pub(crate) fn dec_init(state: &mut [i16], mode: i16) {
    fill16(state, 0, 0x3f4);
    state[S_SHAPE_EXP] = -0x1e;
    state[S_TRACKED_W0] = 0x1c94;
    let _ = frame_size_class(0x20);
    state[S_TONE_CODE] = 0x20;
    {
        let mut g: i16 = 0;
        let _ = gain_for_rate(&mut g, 0x20, -10);
        state[S_TONE_LEVEL] = g;
    }
    init_param_block(&mut state[S_HOLD_PARAMS..]);
    init_param_block(&mut state[S_GIVEUP_PARAMS..]);

    for i in 0..0x54usize {
        let mut seed = state[S_NOISE];
        rand_step(&mut seed);
        state[S_NOISE] = seed;
        state[S_NOISE + 1 + i] = seed;
    }

    let (lo, hi) = state.split_at_mut(S_ALLOC);
    let alloc: &mut [i16; 13] = (&mut hi[..13]).try_into().unwrap();
    let _ = init_bit_alloc_and_prev_params(mode, alloc, &mut lo[S_PREV_PARAMS..]);
}

/// Initialise a parameter block to the silence frame that the hold and give-up
/// blocks start out as.
///
/// Word 0 is 2, the silence class. The rest is tone code `0xff` (none),
/// `L = 14`, cleared voicing dibits, `w0 = 0x4000`, word 7 zero, all 56
/// magnitude words `0x6666`, words 0x40/0x41 cleared and word 0x42, the
/// magnitudes' block exponent, set to −18: the block is in the linear form
/// the synthesiser leaves behind, not the log form a decoder writes. Word 3
/// is not written.
///
/// Reference routine: `0x1030c920`.
#[inline(never)]
fn init_param_block(s: &mut [i16]) {
    s[0] = 2;
    s[6] = 0x4000;
    s[7] = 0;
    s[1] = 0x00ff;
    s[2] = 0x000e;
    s[0x40] = 0;
    s[0x41] = 0;
    s[4] = 0;
    s[5] = 0;
    fill16(&mut s[8..], 0x6666, 0x38);
    s[0x42] = -0x12;
}

/// `dec_ctrl(state, ctrl)`: latch the caller's 52-byte control block into the
/// decoder state at `+0x614` ([`S_CTRL`]).
///
/// The effect is a flat 26-word copy. The reference performs it in pieces (14
/// words, three single words, 7 words, two single words), and that shape is
/// kept.
///
/// Reference routine: `0x10309d80`.
pub(crate) fn dec_ctrl(state: &mut [i16], ctrl: &[i16]) {
    const D: usize = S_CTRL;
    copy16(&mut state[D..], &ctrl[..14], 14);
    state[D + 14] = ctrl[14];
    state[D + 15] = ctrl[15];
    state[D + 16] = ctrl[16];
    copy16(&mut state[D + 17..], &ctrl[17..24], 7);
    state[D + 24] = ctrl[24];
    state[D + 25] = ctrl[25];
}

/// Clamp a requested half-frame length to `[0x4c, 0x54]`, 76 to 84 samples.
/// The clamped value, not the request, is what the frame decoder and the
/// synthesiser see.
fn clamp_half_frame(n: i16) -> i16 {
    n.clamp(0x4c, 0x54)
}

/// `dec_synth(pcm, n, bits, rate, flags, half, state)`: synthesise one 10 ms
/// half-frame of PCM.
///
/// The decode entry point. A 20 ms frame is two calls, `half = 0` then
/// `half = 1`; the payload is consumed by the first and ignored by the second.
///
/// 1. Clamp `n` to `[76, 84]` and write 0x50 to `+0x170`.
/// 2. `half == 0`: zero a scratch parameter block and run
///    [`decode_frame_params`], which decodes the payload into the state's block
///    at `+0x3e8` and fills the scratch block with what this half-frame should
///    play — or puts the hold / give-up block in both when the frame is not
///    decoded. Then synthesise from the scratch block. The return value is
///    the **frame disposition**: 2 speech, 0 silence, `0x8002` signalling tone,
///    `0x20` repeat.
/// 3. `half != 0`: synthesise straight from the state's block and return 0.
///    Nothing is decoded, so a caller cannot learn a disposition from the
///    second half-frame.
///
/// `pcm` receives `n` samples (the clamped count). `bits` is the payload in
/// channel order, one bit per word; the decoder de-interleaves it in place.
/// `rate` selects the AMBE sub-mode (`0..=6`) and is ignored for IMBE. `flags`
/// is the forcing word — bit 2 repeat, bit 3 mute, bit 14 replay the cached
/// tone — which is OR-ed with the control block's own forcing word inside. `t`
/// supplies the constant tables. The crate's own wrapper always passes
/// `n = 80`, `rate = 0` and `flags = 0`.
///
/// `state` must be at least `DEC_STATE_WORDS` long and initialised by
/// [`dec_init`] before the first call.
///
/// Reference routine: `0x10309dd0`.
pub(crate) fn dec_synth(
    pcm: &mut [i16],
    n: i16,
    bits: &mut [i16],
    rate: i16,
    flags: u16,
    half: i16,
    state: &mut [i16],
    t: &DecTables<'_>,
) -> i16 {
    let n = clamp_half_frame(n);
    state[S_NOMINAL_N] = 0x50;

    // The state-resident block is copied out so that it can be passed
    // alongside `state` itself, and written back afterwards.
    let mut frame = [0i16; PARAM_WORDS];
    frame.copy_from_slice(&state[S_FRAME_PARAMS..S_FRAME_PARAMS + PARAM_WORDS]);

    if half == 0 {
        // The first half-frame's block starts out zeroed.
        let mut scratch = [0i16; PARAM_WORDS];
        let ret = decode_frame_params(
            bits,
            rate,
            flags,
            n,
            &mut frame,
            &mut scratch,
            state,
            &t.frame,
        );
        state[S_FRAME_PARAMS..S_FRAME_PARAMS + PARAM_WORDS].copy_from_slice(&frame);
        dec_synth_subframe(
            &mut scratch,
            pcm,
            n,
            0,
            state,
            t.hilbert,
            t.frame.blob,
            t.sqrt_tbl,
        );
        ret
    } else {
        dec_synth_subframe(
            &mut frame,
            pcm,
            n,
            half,
            state,
            t.hilbert,
            t.frame.blob,
            t.sqrt_tbl,
        );
        state[S_FRAME_PARAMS..S_FRAME_PARAMS + PARAM_WORDS].copy_from_slice(&frame);
        0
    }
}
