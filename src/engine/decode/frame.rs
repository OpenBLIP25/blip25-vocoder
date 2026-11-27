//! Frame disposition: decode the payload, or decide what to synthesise
//! instead when it cannot be used (repeat, fade, mute, signalling tone).

use crate::engine::decode::state::{
    CTRL_WORDS, PREV_FRAME_COUNTER, S_ALLOC, S_CLEARED, S_CTRL, S_CTRL_FLAGS, S_GIVEUP_PARAMS,
    S_HISTORY, S_HOLD_PARAMS, S_PREV_PARAMS, S_SHAPE_EXP, S_SHAPE_MANT, S_TONE_LEVEL, S_TONE_RATE,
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

/// Frame is a **signalling tone**, not speech — either the tone decoder said
/// so or the signalling-sequence tracker rebuilt one. Returned as `0x8002`,
/// i.e. with the high bit set.
const R_TONE: i16 = 0x8002u16 as i16;

/// Frame was **not** decoded: `cur` was filled from one of the two templates
/// and the failure was recorded in the status shift register.
const R_REPEAT: i16 = 0x20;

/// Every constant table the two frame decoders reach as a global, gathered so
/// the selector can forward whichever set the chosen codec needs.
///
/// The AMBE decoder uses `submode`, `voicing_patterns`, `gain32`, `block_lens`,
/// `prba9`, `prba7`, `coef_books` and `blob`; the IMBE decoder uses `nibbles`,
/// `gain64`, `hoc_weight`, `hoc_loading`, `codewords` and `blob`. Only `blob`
/// (the `0x1037f978` region: the cosine table and the tone/config data above
/// it) is shared.
pub(crate) struct FrameTables<'a> {
    /// `0x1037fd78` — 7 × AMBE sub-mode selector.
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
    /// `0x10381a60` — voicing / tone codewords.
    pub codewords: &'a [u16],
    /// `0x1037f978` — cosine table and the tone/config blob above it.
    pub blob: &'a [i16],
}

/// Decode one 20 ms frame's parameters and decide what the
/// frame *is*.
///
/// This is the decoder's frame sequencer. `dec_synth` calls it once per frame,
/// on `half = 0`, with `cur` the fresh 68-byte parameter block and `synth` the
/// block at `state + 1000` that both half-frames are synthesised from
///. Everything else it needs — the previous frame, the control
/// block, the allocation vector, the level estimate and the tone tracker —
/// lives at fixed offsets in `state`, listed above.
///
/// The body is four stages:
///
/// 1. **Flags.** `flags |= state[S_CTRL_FLAGS]`, so the control block can
///    force a disposition, and the status shift register is shifted up one
///    place to make room for this frame's verdict.
///
/// 2. **Decode**, unless `flags & 0xc` asks for a forced repeat (`4`) or a
///    forced mute (`8`). [`decode_frame`] is given `cur`, `synth`, the
///    previous block, the payload and the allocation vector; a non-zero
///    status splits on **bit 3**: set is a hard failure that goes straight to
///    the give-up template, clear only disqualifies the frame from the
///    `cur[0]` disposition below. Only the second is reachable — see the
///    coverage notes.
///
/// 3. **Signalling sequence.** `cur[1]` — the tone symbol the decoder wrote,
///    `0xff` when the frame is not a tone — is pushed through
///    [`tone_seq_track`], which may *substitute* a scripted symbol while its
///    countdown runs. If it substituted (or if `flags & 0x4000` replays the
///    cached tone instead), the frame is rebuilt as a tone:
///    [`pitch_config_init`] lays the tone's band configuration into `cur` at
///    the mean of the two band levels the symbol names, and success — a return
///    of **0**, not a non-zero — is what makes this a tone frame, reported as
///    [`R_TONE`]. A rejected channel-unit length (return 4) simply falls
///    through to the ordinary disposition.
///
/// 4. **Disposition.** With neither forced flag and neither repeat nor mute
///    raised, `cur[0]` — the frame class the decoder wrote — selects the
///    return: 1 speech, 2 silence, 3 tone. Class 1 is refined once more: on an
///    **IMBE** stream (`alloc[0] == 0`) a `cur[1]` other than `0xff` means the
///    frame really is a tone after all, so it returns [`R_TONE`] rather than
///    [`R_SPEECH`]. Anything else — a forced flag, a raised repeat/mute, or an
///    unrecognised class — copies a template into `cur` and returns
///    [`R_REPEAT`]: the *give-up* template if the decoder raised bit 3, the
///    caller forced a mute, or the status register shows three consecutive
///    failures (`status & 0xe == 0xe`), otherwise the *hold* template. `cur` is
///    promoted into `synth` and the failure is recorded as `status |= 1`.
///
/// Both exits bump the previous block's frame counter; the decoded exits also
/// clear `state[S_CLEARED]`.
///
/// Coverage notes — every line is bit-exact against the reference, but four
/// details are transcribed rather than *distinguished* by any input, and two
/// of them are dead code in the reference:
///
/// * **`hard_fail` is unreachable.** [`decode_frame`] returns only 0 or 4 on
///   every path of both codecs, so bit 3 of its status is never set and the
///   give-up template is never selected by *that* route (it is still reached
///   through `flags & 8` and through the run-length test, both covered).
///   Swapping the template on this branch survives mutation.
/// * **The `cur[1] != 0xff` refinement of frame class 1 is unreachable.**
///   Class 1 is only ever written by a decoder that also writes `cur[1] =
///   0xff`; the one thing that could change it, the IMBE signalling-tone
///   detector, cannot be made to accept through the bit stream (see the
///   matching note on `decode_frame_imbe`). The conjunction is therefore
///   verified *false* on both codecs — dropping the `cur[1]` test is caught,
///   because it makes IMBE return [`R_TONE`] — but dropping the `alloc[0]`
///   test survives, and the [`R_TONE`] outcome of this branch is unverified.
/// * **`flags & 0x80` is dead.** It is forwarded as [`decode_frame`]'s
///   `allow_high`, which that function's own tests show no input makes
///   observable.
/// * **The two band-count lookups are the same lookup** in the reachable
///   domain. [`tone_seq_track`] only ever substitutes symbol 20 or 21, whose
///   frame-size class is 0, and [`band_count_for_mode`] ignores its third
///   argument for class 0 — so the `1` and the `0` select the same word and
///   the mean is of a word with itself. The two calls are kept because the
///   original makes them; the distinction would only appear for a symbol in
///   `0x80..=0xa3`, which the tracker cannot produce.
///
/// `state` must be at least `0x3f4` words (`0x7e8` bytes). `flags` is the
/// 16-bit value the caller pushes — the reference reads the argument slot as a
/// word and reuses the same slot for the return value.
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
    // 1. flags, and the status shift register.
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

    // 3. signalling sequence. The reference zero-extends `cur[1]` into a
    // 32-bit stack slot and passes its address; the tracker writes only the
    // low word back, so the value stays zero-extended.
    let mut sym = cur[1];
    let substituted = tone_seq_track(&mut sym, &mut state[S_TONE_SEQ..], 0);

    let tone_cfg: Option<(i16, i16)> = if flags & 0x4000 != 0 {
        Some((state[S_TONE_RATE], state[S_TONE_LEVEL]))
    } else if substituted != 0 {
        // Two band indices are named by the same symbol under two different
        // sub-selectors, and the tone is placed at the mean of their levels.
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
        // The low byte of the status register: three consecutive undecoded
        // frames.
        if state[S_HISTORY] as u16 as u8 & 0xe == 0xe {
            S_GIVEUP_PARAMS
        } else {
            S_HOLD_PARAMS
        }
    };

    state_copy(cur, synth, state, template);
    finish_undecoded(state)
}

/// Copy `state[at..]` into `cur`, promote `cur` into `synth`, and record the
/// failure in the status shift register.
fn state_copy(cur: &mut [i16], synth: &mut [i16], state: &mut [i16], at: usize) {
    copy_params_reset_phase(cur, &state[at..]);
    copy_params_reset_phase(synth, cur);
    state[S_HISTORY] |= 1;
}

/// Tail of the two exits that produced usable parameters.
fn finish_decoded(state: &mut [i16], ret: i16) -> i16 {
    state[S_CLEARED] = 0;
    bump_frame_counter(&mut state[S_PREV_PARAMS..]);
    ret
}

/// Tail of the exit that filled `cur` from a template.
fn finish_undecoded(state: &mut [i16]) -> i16 {
    bump_frame_counter(&mut state[S_PREV_PARAMS..]);
    R_REPEAT
}

#[inline(never)]
fn bump_frame_counter(state: &mut [i16]) {
    let c = &mut state[PREV_FRAME_COUNTER];
    if *c < 100 {
        *c += 1;
    }
}

/// Decode one frame's payload with whichever codec this stream
/// is configured for.
///
/// The whole body is one branch on **`alloc[0]`**, word 0 of the 13-word
/// bit-allocation descriptor of SPEC §3:
///
/// | `alloc[0]` | codec | decoder |
/// |---|---|---|
/// | 0 | IMBE, 88 payload bits | [`decode_frame_imbe`] |
/// | non-zero | AMBE half rate, 49 payload bits | [`decode_frame_ambe`] |
///
/// That word is not an incidental flag: [`imbe_bit_alloc`]
/// writes `0` into it and [`ambe_bit_alloc`] writes `1`, so the
/// descriptor the stream's `init` built *is* the mode selector, and it stays
/// consistent because each decoder rebuilds the descriptor for its own codec on
/// every frame. This is the only place in the decode path where the mode of
/// SPEC §1 is read.
///
/// The two decoders do not take the same arguments, and the selector simply
/// carries the union: `rate` (the AMBE sub-mode index) is dropped on the IMBE
/// path, and `voffs`, `mant` and `exp` are dropped on the AMBE path. Nothing is
/// translated or defaulted — a dead argument is never touched.
///
/// Two further arguments the caller passes are dead in *both* directions: the
/// second and fourth are the literal `0x44` byte size of the `cur` and `synth`
/// blocks (see [`PARAM_BLOCK_BYTES`]), pushed by [`decode_frame_params`] and never
/// forwarded. They are omitted here rather than modelled as ignored parameters;
/// the differential test passes garbage in those slots to show the omission is
/// sound.
///
/// `allow_high` is likewise forwarded to the AMBE decoder (where it gates
/// [`fundamental_from_lag`]'s high-fundamental range) and to the
/// IMBE decoder's last parameter, which its body never reads. The caller
/// derives it as `flags & 0x80`.
///
/// **`allow_high` is dead through this path**, and the port keeps it only
/// because the reference passes it. Its one consumer is the `w0 > 0x6bca` clamp
/// in [`fundamental_from_log2`], and the AMBE lag field is
/// `b1 = 7` bits in every sub-mode: the largest fundamental 128
/// lags can produce is `0x6657`, below the clamp. `selector_allow_high_is_dead`
/// proves both halves of that — the arithmetic over the whole lag domain, and
/// bit-exact agreement of real frames decoded under both values of the flag.
/// A mutation that replaces it with a constant therefore survives; the branch
/// is genuinely unreachable, not untested.
///
/// Returns the chosen decoder's status verbatim, zero-extended from 16 bits:
/// 0 on success, 4 for a rejected frame, or the tone decoder's own status.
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
