//! Frame disposition: decode the payload, or decide what to synthesise
//! instead when it cannot be used (hold block, give-up block, signalling
//! tone).

use crate::engine::decode::state::{
    CTRL_WORDS, PREV_FRAME_COUNTER, S_ALLOC, S_CLEARED, S_CTRL, S_CTRL_FLAGS, S_GIVEUP_PARAMS,
    S_HISTORY, S_HOLD_PARAMS, S_PREV_PARAMS, S_SHAPE_EXP, S_SHAPE_MANT, S_TONE_CODE, S_TONE_LEVEL,
    S_TONE_SEQ,
};
use crate::engine::decode::unpack::{decode_frame_ambe, decode_frame_imbe};
use crate::engine::params::{
    band_count_for_mode, copy_params_reset_phase, frame_size_class, pitch_config_init,
    tone_seq_track,
};

/// Frame decoded; `cur` holds ordinary speech parameters.
const R_SPEECH: i16 = 2;

/// Frame decoded as silence.
const R_SILENCE: i16 = 0;

/// Frame is a **signalling tone**, not speech: a payload decoder produced a
/// tone, the signalling-sequence tracker substituted one, or flag `0x4000`
/// replayed the cached one. `0x8002` is [`R_SPEECH`] with the high bit set.
const R_TONE: i16 = 0x8002u16 as i16;

/// Frame was **not** decoded: `cur` was filled from the hold or the give-up
/// block and the failure was recorded in the frame-history register.
const R_REPEAT: i16 = 0x20;

/// Every constant table the two frame decoders use, gathered so that
/// [`decode_frame`] can forward whichever set the chosen codec needs.
///
/// The AMBE decoder uses `submode`, `voicing_patterns`, `gain32`, `block_lens`,
/// `prba9`, `prba7`, `coef_books` and `blob`; the IMBE decoder uses `nibbles`,
/// `gain64`, `hoc_weight`, `hoc_loading`, `codewords` and `blob`. Only `blob`
/// (the `0x1037f978` region: the cosine table and the tone tables above it)
/// is shared.
pub(crate) struct FrameTables<'a> {
    /// `0x1037fd78` — payload bit count for each of the seven AMBE `rate`
    /// values.
    pub submode: &'a [i16],
    /// `0x10381720` — pre-baked per-band voicing dibit patterns.
    pub voicing_patterns: &'a [u32],
    /// `0x10382160` — 32 × Q11 frame-gain codebook.
    pub gain32: &'a [i16],
    /// `0x103800d0` — per-block vector lengths.
    pub block_lens: &'a [i16],
    /// `0x10380130` — 9-bit PRBA codebook.
    pub prba9: &'a [i16],
    /// `0x10380d30` — 7-bit PRBA codebook.
    pub prba7: &'a [i16],
    /// `0x10381130` — higher-order-coefficient codebooks.
    pub coef_books: &'a [i16],
    /// `0x10381428` — packed per-harmonic quantiser bit allocation.
    pub nibbles: &'a [i16],
    /// `0x10381370` — 64 × Q11 block-gain codebook.
    pub gain64: &'a [i16],
    /// `0x103813fc` — higher-order-coefficient weights.
    pub hoc_weight: &'a [i16],
    /// `0x1038140e` — higher-order-coefficient loading factors.
    pub hoc_loading: &'a [i16],
    /// `0x10381a60` — the IMBE tone detector's codewords, indexed by tone
    /// code.
    pub codewords: &'a [u16],
    /// `0x1037f978` — cosine table and the tone tables above it.
    pub blob: &'a [i16],
}

/// Decode one 20 ms frame's parameters and decide what the frame *is*.
///
/// This is the decoder's frame sequencer. `dec_synth` calls it once per frame,
/// on `half = 0`. `cur` is the frame's parameter block — the one kept at
/// `+0x3e8` of the state, from which the second half-frame is synthesised —
/// and `synth` the zeroed block the first half-frame is synthesised from.
/// `voffs` is the clamped half-frame length. Everything else it needs — the
/// previous frame, the control block, the allocation descriptor, the energy
/// estimate and the tone tracker — lives at fixed offsets in `state`.
///
/// The body is four stages:
///
/// 1. **Flags.** `flags |= state[S_CTRL_FLAGS]`, so the control block can
///    force a disposition, and the frame-history register `state[S_HISTORY]`
///    is shifted up one place to make room for this frame's verdict.
///
/// 2. **Decode**, unless `flags & 0xc` asks for a forced repeat (`4`) or a
///    forced mute (`8`); then `cur` still holds the last frame's block.
///    [`decode_frame`] is given `cur`, `synth`, the previous block, the
///    payload and the allocation descriptor; a non-zero status splits on
///    **bit 3**: set is a hard failure that selects the give-up block, clear
///    only disqualifies the frame from the `cur[0]` disposition below. Only
///    the second occurs (see the notes).
///
/// 3. **Signalling sequence.** `cur[1]` — the tone code the decoder wrote,
///    `0xff` when the frame is not a tone — is pushed through
///    [`tone_seq_track`], which may *substitute* a scripted code while its
///    countdown runs. If `flags & 0x4000` is set the cached tone
///    (`S_TONE_CODE`, `S_TONE_LEVEL`) is used; otherwise, if the tracker
///    substituted, the substituted code is used at the mean of the two
///    magnitudes of `cur` that the code names. Either way the frame is
///    rebuilt as a tone: [`pitch_config_init`] lays the tone's parameters
///    into `cur`, and success — a return of **0** — makes this a tone frame,
///    reported as [`R_TONE`]. A code it rejects (return 4) falls through to
///    the ordinary disposition. This stage runs whatever stage 2 did.
///
/// 4. **Disposition.** With neither forced flag and neither failure raised,
///    `cur[0]` — the frame class the decoder wrote — selects the return:
///    1 speech, 2 silence, 3 tone. Class 1 is refined once more: on an
///    **IMBE** stream (`state[S_ALLOC] == 0`) a `cur[1]` other than `0xff`
///    means the frame is a tone after all, so it returns [`R_TONE`] rather
///    than [`R_SPEECH`]. Anything else — a forced flag, a failure, or an
///    unrecognised class — copies a stored block into `cur` and returns
///    [`R_REPEAT`]: the *give-up* block if the decoder raised bit 3, the
///    caller forced a mute, or the three frames before this one all went
///    undecoded (`history & 0xe == 0xe`), otherwise the *hold* block. `cur`
///    is copied on to `synth` and the failure is recorded as `history |= 1`.
///
/// Every exit advances the previous block's frame counter, which saturates at
/// 100; the decoded exits also clear `state[S_CLEARED]`.
///
/// Notes. Four details are reproduced from the reference although no input
/// distinguishes them:
///
/// * **The hard failure is unreachable.** Neither codec returns a status
///   other than 0 or 4 through [`decode_frame`], so bit 3 is never set and
///   the give-up block is never selected by *that* route. It is still reached
///   through `flags & 8` and through the run of three undecoded frames.
/// * **The `cur[1] != 0xff` refinement of class 1 has not been reached.**
///   Class 1 is only written by a decoder that also writes `cur[1] = 0xff`;
///   the one thing that could change it, the IMBE signalling-tone detector,
///   has not been seen to accept (see `decode_frame_imbe`).
/// * **`flags & 0x80` has no effect.** It is forwarded as [`decode_frame`]'s
///   `allow_high`, which changes nothing there.
/// * **The two slot lookups are the same lookup** in the reachable domain.
///   [`tone_seq_track`] only ever substitutes code 20 or 21, a single-tone
///   code, for which [`band_count_for_mode`] ignores its third argument — so
///   the mean is of a word with itself. The distinction would only appear for
///   a dual-tone code in `0x80..=0xa3`, which the tracker cannot produce.
///
/// `state` must be at least `0x3f4` words (`0x7e8` bytes).
///
/// Reference routine: `0x1030d5d0`.
pub(crate) fn decode_frame_params(
    bits: &mut [i16],
    rate: i16,
    flags: u16,
    voffs: i16,
    cur: &mut [i16],
    synth: &mut [i16],
    state: &mut [i16],
    t: &FrameTables<'_>,
) -> i16 {
    // 1. flags, and the frame-history register.
    let flags = flags | state[S_CTRL_FLAGS] as u16;
    state[S_HISTORY] = state[S_HISTORY].wrapping_mul(2);

    // 2. decode, unless a disposition was forced.
    // The decoder's status splits on bit 3: set is an immediate give-up,
    // clear only disqualifies the frame from the `cur[0]` disposition.
    let mut hard_fail = false;
    let mut soft_fail = false;
    if flags & 0xc == 0 {
        let mut alloc = [0i16; 13];
        alloc.copy_from_slice(&state[S_ALLOC..S_ALLOC + 13]);
        let mant = state[S_SHAPE_MANT];
        let exp = state[S_SHAPE_EXP];
        let status = {
            let (head, tail) = state.split_at_mut(S_CTRL);
            decode_frame(
                cur,
                synth,
                &mut head[S_PREV_PARAMS..],
                bits,
                rate,
                voffs,
                &tail[..CTRL_WORDS],
                &mut alloc,
                mant,
                exp,
                (flags & 0x80) as i16,
                t,
            ) as u16
        };
        state[S_ALLOC..S_ALLOC + 13].copy_from_slice(&alloc);
        if status != 0 {
            if status & 8 == 0 {
                soft_fail = true;
            } else {
                hard_fail = true;
            }
        }
    }

    // 3. signalling sequence. The tracker works on a copy of `cur[1]` and may
    // replace it with a scripted symbol.
    let mut sym = cur[1];
    let substituted = tone_seq_track(&mut sym, &mut state[S_TONE_SEQ..], 0);

    let tone_cfg: Option<(i16, i16)> = if flags & 0x4000 != 0 {
        Some((state[S_TONE_CODE], state[S_TONE_LEVEL]))
    } else if substituted != 0 {
        // A tone code names two harmonic slots (the same one twice for a
        // single tone); the tone takes the mean of `cur`'s levels there.
        let unit = sym;
        let cls = frame_size_class(unit) as i32;
        let hi = band_count_for_mode(cls, unit, 1, t.blob) as u16 as i16;
        let lo = band_count_for_mode(cls, unit, 0, t.blob) as u16 as i16;
        let a = cur[(8 + hi as i32) as usize] as i32;
        let b = cur[(8 + lo as i32) as usize] as i32;
        Some((unit, ((b + a) >> 1) as i16))
    } else {
        None
    };

    if let Some((unit, level)) = tone_cfg {
        if pitch_config_init(cur, unit, level, level, 0, t.blob) == 0 {
            copy_params_reset_phase(synth, cur);
            return finish_decoded(state, R_TONE);
        }
    }

    // 4. disposition.
    let template = if flags & 8 != 0 {
        S_GIVEUP_PARAMS
    } else {
        if flags & 4 == 0 {
            if hard_fail {
                state_copy(cur, synth, state, S_GIVEUP_PARAMS);
                return finish_undecoded(state);
            }
            if !soft_fail {
                match cur[0] {
                    1 => {
                        let r = if state[S_ALLOC] == 0 && cur[1] != 0xff {
                            R_TONE
                        } else {
                            R_SPEECH
                        };
                        return finish_decoded(state, r);
                    }
                    2 => return finish_decoded(state, R_SILENCE),
                    3 => return finish_decoded(state, R_TONE),
                    _ => {}
                }
            }
        }
        // The low byte of the frame-history register: three consecutive
        // undecoded frames.
        if state[S_HISTORY] as u16 as u8 & 0xe == 0xe {
            S_GIVEUP_PARAMS
        } else {
            S_HOLD_PARAMS
        }
    };

    state_copy(cur, synth, state, template);
    finish_undecoded(state)
}

/// Copy the parameter block at `state[at..]` into `cur`, hand `cur` on to
/// `synth`, and record the failure in the frame-history register.
fn state_copy(cur: &mut [i16], synth: &mut [i16], state: &mut [i16], at: usize) {
    copy_params_reset_phase(cur, &state[at..]);
    copy_params_reset_phase(synth, cur);
    state[S_HISTORY] |= 1;
}

/// Tail of the exits that produced usable parameters.
fn finish_decoded(state: &mut [i16], ret: i16) -> i16 {
    state[S_CLEARED] = 0;
    bump_frame_counter(&mut state[S_PREV_PARAMS..]);
    ret
}

/// Tail of the exits that filled `cur` from the hold or the give-up block.
fn finish_undecoded(state: &mut [i16]) -> i16 {
    bump_frame_counter(&mut state[S_PREV_PARAMS..]);
    R_REPEAT
}

/// Advance the previous block's frame counter, saturating at 100.
#[inline(never)]
fn bump_frame_counter(state: &mut [i16]) {
    let c = &mut state[PREV_FRAME_COUNTER];
    if *c < 100 {
        *c += 1;
    }
}

/// Decode one frame's payload with whichever codec the stream is configured
/// for.
///
/// The whole body is one branch on **`alloc[0]`**, word 0 of the 13-word
/// bit-allocation descriptor:
///
/// | `alloc[0]` | codec | decoder |
/// |---|---|---|
/// | 0 | IMBE, 88 payload bits | [`decode_frame_imbe`] |
/// | non-zero | AMBE half rate, 49 payload bits | [`decode_frame_ambe`] |
///
/// `imbe_bit_alloc` writes `0` into that word and `ambe_bit_alloc` writes
/// `1`, so the descriptor `dec_init` built is the codec selector, and it stays
/// that way because each decoder rebuilds the descriptor for its own codec on
/// every frame. The frame sequencer and the synthesiser read the same word for
/// their own tone handling.
///
/// The two decoders do not take the same arguments, and this function carries
/// the union: `rate` (the AMBE sub-mode index) is dropped on the IMBE path,
/// and `voffs`, `mant` and `exp` are dropped on the AMBE path. The reference
/// also passes the sizes of the `cur` and `synth` blocks, which neither
/// decoder reads; they are omitted here.
///
/// `allow_high`, which the caller derives as `flags & 0x80`, goes to the AMBE
/// decoder only, where it would lift the `w0 <= 0x6bca` clamp in
/// `fundamental_from_log2`. It has no effect through this path: the AMBE
/// pitch field is 7 bits in every sub-mode, and the largest fundamental a
/// 7-bit code produces is `0x6657` (code 0), below the clamp.
///
/// Returns the chosen decoder's status: 0 on success, 4 for a rejected frame
/// (the AMBE tone decoder's rejection is also 4).
///
/// Reference routine: `0x1030b870`.
fn decode_frame(
    cur: &mut [i16],
    synth: &mut [i16],
    prev: &mut [i16],
    bits: &mut [i16],
    rate: i16,
    voffs: i16,
    ctrl: &[i16],
    alloc: &mut [i16; 13],
    mant: i16,
    exp: i16,
    allow_high: i16,
    t: &FrameTables<'_>,
) -> i16 {
    if alloc[0] == 0 {
        decode_frame_imbe(
            cur,
            synth,
            prev,
            bits,
            voffs,
            ctrl,
            alloc,
            mant,
            exp,
            t.nibbles,
            t.gain64,
            t.hoc_weight,
            t.hoc_loading,
            t.codewords,
            t.blob,
        )
    } else {
        decode_frame_ambe(
            cur,
            synth,
            prev,
            bits,
            rate,
            ctrl,
            alloc,
            allow_high,
            t.submode,
            t.voicing_patterns,
            t.gain32,
            t.block_lens,
            t.prba9,
            t.prba7,
            t.coef_books,
            t.blob,
        )
    }
}
