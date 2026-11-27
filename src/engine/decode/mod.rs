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
use crate::engine::bitpack::init_bit_alloc_and_agc;
use crate::engine::decode::frame::{decode_frame_params, FrameTables};
use crate::engine::decode::state::{
    S_ALLOC, S_CTRL, S_FRAME_PARAMS, S_GIVEUP_PARAMS, S_HOLD_PARAMS, S_LEVEL, S_NOISE, S_NOMINAL_N,
    S_PREV_PARAMS, S_SHAPE_EXP, S_TONE_LEVEL, S_TONE_RATE,
};
use crate::engine::decode::synth::dec_synth_subframe;
use crate::engine::fixed::rand_step;
use crate::engine::params::{frame_size_class, gain_for_rate, PARAM_WORDS};
use crate::engine::vector::{copy16, fill16};

/// Every constant table `dec_synth` has to forward. `frame.blob` is the
/// `0x1037f978` region, which doubles as the 512-entry cosine table the
/// synthesis hub wants, so it is not repeated.
pub(crate) struct DecTables<'a> {
    /// The frame decoder's codebooks; see [`FrameTables`].
    pub frame: FrameTables<'a>,
    /// `0x10381c18` — 10 Hilbert / differentiating taps.
    pub hilbert: &'a [i16],
    /// `0x10381c30` — 81 × `round(32767·sqrt(i/80))`.
    pub sqrt_tbl: &'a [i16],
}

/// `dec_init(state, mode)`: the decoder's power-on reset.
///
/// This is the public `dec_init` entry point of SPEC §2. Word indices below are
/// halved byte offsets from the state base; the state block is a little under
/// 2 KB.
///
/// 1. Zero the first `0x3f4` words (`0x7e8` bytes) — everything except the
///    trailing configuration tail.
/// 2. Seed two configuration words: `+0x7c2 = -30` and `+0x7be = 0x1c94`
///    (7316), the initial level/exponent pair the output AGC starts from.
/// 3. Call [`frame_size_class`] on 0x20 and **discard the
///    result** — the compiler kept the call for its (absent) side effects.
/// 4. Store the frame-type code `0x20` at `+0x79c` and derive its starting gain
///    into `+0x79e` with [`gain_for_rate`] at −10 dB.
/// 5. Reset the two adaptive-level trackers at `+0x470` and `+0x4f8`
///    ([`init_param_block`]).
/// 6. Prime the 0x54-word unvoiced-excitation ring at `+0x64a` by running the
///    LCG at `+0x648` ([`rand_step`]) 84 times. The seed word itself was just
///    zeroed, so the noise sequence is identical on every `dec_init` — that is
///    why a decode is reproducible.
/// 7. Build the bit-allocation vector at `+0x7a0` and the AGC defaults at
///    `+0x580` for `mode` ([`init_bit_alloc_and_agc`]).
///
/// `state` must be at least `0x3e2` words long (and rather more for the
/// callees; `0x400` words is the natural size).
///
/// Reference routine: `0x10309cd0`.
pub(crate) fn dec_init(state: &mut [i16], mode: i16) {
    fill16(state, 0, 0x3f4);
    state[S_SHAPE_EXP] = -0x1e;
    state[S_LEVEL] = 0x1c94;
    let _ = frame_size_class(0x20);
    state[S_TONE_RATE] = 0x20;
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
    let _ = init_bit_alloc_and_agc(mode, alloc, &mut lo[S_PREV_PARAMS..]);
}

/// Reset the 0x86-byte adaptive-level tracker to its power-on
/// state.
///
/// Word 0 is a mode/stage marker, words 1..2 a 32-bit counter seeded to
/// `0x000e00ff`, words 4..5 a cleared 32-bit accumulator, word 6 a Q15 level
/// of `0x4000`, words 8..0x3f a 56-entry history primed to `0x6666` (0.8),
/// words 0x40..0x41 a second cleared accumulator and word 0x42 an exponent of
/// -18.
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

/// `dec_ctrl`: latch the 52-byte control block into the decoder
/// state at byte offset `0x614`.
///
/// This is the public `dec_ctrl(state, ctrl)` entry point of FINDINGS §3. The
/// original copies the block in five pieces (14 words, a dword, a word, 7
/// words, two words) purely because the compiler unrolled a struct assignment;
/// the effect is a flat 26-word copy. `state` is indexed in words from the DSP
/// state base, so the destination is word `0x30a`.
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

/// The half-frame length is clamped to `[0x4c, 0x54]` = 76…84 samples
/// before anything else happens, and the clamped value — not the
/// requested one — is what both callees see.
fn clamp_half_frame(n: i16) -> i16 {
    n.clamp(0x4c, 0x54)
}

/// `dec_synth(pcm, n, bits, rate, flags, half, state)`:
/// synthesise one 10 ms half-frame of PCM.
///
/// The public decode entry point. A 20 ms frame is two calls, `half = 0` then
/// `half = 1`; the payload is consumed by the first and ignored by the second.
///
/// 1. Clamp `n` to `[76, 84]` and publish the nominal half-frame length 0x50
///    at `+0x170`.
/// 2. `half == 0`: zero a scratch parameter block, run
///    [`decode_frame_params`] — which decodes the payload into
///    the state's block at `+0x3e8` and mirrors it into the scratch copy, or
///    substitutes a hold / give-up template when the frame is unusable — then
///    synthesise from the scratch copy. The return value is that function's
///    **frame disposition**: speech, silence, signalling tone or repeat.
/// 3. `half != 0`: synthesise straight from the state's block, and return 0.
///    Nothing is decoded, so a caller cannot learn a disposition from the
///    second half-frame.
///
/// `pcm` receives `n` samples; `bits` is one payload bit per word, MSB first
///. `rate` is the channel-unit / sub-mode selector, `flags` the
/// forcing word — bit 2 repeat, bit 3 mute, bit 14 replay the cached tone —
/// which is OR-ed with the control block's own flags word inside.
///
/// `state` must be at least [`DEC_STATE_WORDS`] long and zero-initialised by
/// `dec_init` before the first call.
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

    // The state-resident block, lifted out so it can be passed alongside the
    // state itself (see the module note on aliasing).
    let mut frame = [0i16; PARAM_WORDS];
    frame.copy_from_slice(&state[S_FRAME_PARAMS..S_FRAME_PARAMS + PARAM_WORDS]);

    if half == 0 {
        // `fill16(local_88, 0, 0x44)`.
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
