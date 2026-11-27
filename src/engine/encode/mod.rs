//! The encoder: 8 kHz PCM in, payload bits out.
//!
//! [`enc_frame`] is the per-half-frame entry point: [`front_end`] analyses
//! 10 ms of audio, and on the second half of a frame [`frame`] classifies the
//! frame and packs its parameters.

pub(crate) mod envelope;
pub(crate) mod filterbank;
pub(crate) mod frame;
pub(crate) mod front_end;
pub(crate) mod pack;
pub(crate) mod pitch;
pub(crate) mod slot;
pub(crate) mod state;
pub(crate) mod subband;
pub(crate) mod tone;
pub(crate) mod tracker;
pub(crate) mod voicing;
use crate::engine::bfp::div32_half;
use crate::engine::bitpack::init_bit_alloc_and_agc;
use crate::engine::encode::frame::{frame_tail, Bases};
use crate::engine::encode::front_end::{front_end, FrontEndTables};
use crate::engine::encode::pack::PackTables;
use crate::engine::encode::slot::SinkCall;
use crate::engine::encode::state::{
    trk, ENC_STATE_WORDS, S_AGC, S_PITCH_CAND, S_TONE_TRK, S_TRACKERS,
};
use crate::engine::fixed::{high16, write_i32};
use crate::engine::params::gain_for_rate;
use crate::engine::vector::fill16;

/// `0x10309ea0` — `enc_init(state, mode, reset)`: the encoder's power-on state.
///
/// The mirror of `dec_init` (`0x10309cd0`). `reset` guards everything except
/// the final call: with `reset == 0` only the bit allocation and AGC
/// configuration are (re)installed, so the analysis history is preserved and
/// the codec can be switched between AMBE and IMBE mid-stream. `mode` is the
/// usual 1 = AMBE half-rate / 0 = IMBE selector and is only read by
/// [`init_bit_alloc_and_agc`].
///
/// The reset path is a map of the encoder state block. Byte offsets, with the
/// word index in brackets:
///
/// | region | contents |
/// |---|---|
/// | `0x000 .. 0x16e0` | zeroed (`0xb70` words) — everything below is seeded on top |
/// | `0x1170` \[`0x8b8`\] | 7 words of `-15`, a set of block exponents |
/// | `0x630` \[`0x318`\] | `0x2aab, 0x147b, 0x147b` — a level tracker's initial value and two copies of its bound |
/// | `0x63a` \[`0x31d`\] | 5 words of `0x1000` (0.125 Q15) |
/// | `0x644` \[`0x322`\] | 5 words of `0x7fff` |
/// | `0x64e` \[`0x327`\] | five 8-word rows of `3` at a stride of 8 words |
/// | `0x69e` \[`0x34f`\] | five 8-word rows of `1`, same stride |
/// | `0x6ee` \[`0x377`\] | 5 exponents of `-30` (`0xffe2`), one per row |
/// | `0x70a` \[`0x385`\] | 3 exponents of `-30` |
/// | `0x710` \[`0x388`\] | three 8-word rows of `0x7fff`, stride 8 words |
/// | `0x978`.. | the pitch tracker's seeds (see below) |
/// | `0xa78` \[`0x53c`\] | 16 zeroed words with 16 exponents of `-30` at `0xa98` |
/// | `0x122e` \[`0x917`\] | `0x2000` |
/// | `0x1372` \[`0x9b9`\] | starting gain for frame class `0x20` at `-10` dB |
/// | `0x137e` \[`0x9bf`\] | 6 words of `0xb001` |
/// | `0x16a2` \[`0xb51`\] | the AGC parameter set ([`set_agc_defaults`]) |
///
/// The pitch/level tracker block at `0x978 ..0xa78` is the interesting part: a
/// descending ramp of candidate pitch words `0xa401, 0xa001, 0x9c01, 0x9801,
/// 0x9401, 0x9001` at `0x98a`, ten more at `0x8c01` from `0x996`, then four
/// 16-word histories — `5` (`0x9aa`), `0x7fff` (`0x9ca`), `5` (`0x9ea`) and
/// `300` (`0xa0a`). `300` recurs at `0x986` and `0x984+2`, and `20000` at
/// `0xa74`; these are the level-tracker's decay limits.
///
/// `0x1030cdb0` ([`frame_size_class`]) is called with `0x20` and
/// its result **discarded** — `eax` is reloaded with `0x20` on the next
/// instruction. It is a pure function, so the call is dead and is not
/// reproduced here.
///
/// `state` must be at least `0xb80` words (`0x1700` bytes).
pub(crate) fn enc_init(st: &mut [i16], mode: i16, reset: i16) {
    if reset != 0 {
        fill16(st, 0, 0xb70);
        fill16(&mut st[0x8b8..], -15, 7);

        write_i32(st, 0x318, 0x147b_2aab);
        st[0x31a] = 0x147b;

        for i in 0..5 {
            st[0x31d + i] = 0x1000;
            st[0x322 + i] = 0x7fff;
        }
        for i in 0..5 {
            fill16(&mut st[0x34f + 8 * i..], 1, 8);
            st[0x377 + i] = -30;
            fill16(&mut st[0x327 + 8 * i..], 3, 8);
        }
        for i in 0..3 {
            st[0x385 + i] = -30;
            fill16(&mut st[0x388 + 8 * i..], 0x7fff, 8);
        }

        write_i32(st, 0x4c5, 0xa001_a401u32 as i32);
        write_i32(st, 0x4c7, 0x9801_9c01u32 as i32);
        write_i32(st, 0x4c9, 0x9001_9401u32 as i32);
        fill16(&mut st[0x4cb..], 0x8c01u16 as i16, 10);
        fill16(&mut st[0x4d5..], 5, 0x10);
        fill16(&mut st[0x4e5..], 0x7fff, 0x10);
        fill16(&mut st[0x4f5..], 5, 0x10);
        fill16(&mut st[0x505..], 300, 0x10);

        write_i32(st, 0x4c3, 0xd301_012cu32 as i32);
        st[0x4c0] = 0xe201u16 as i16;
        st[0x53b] = -16;
        write_i32(st, 0x4bc, 0x000f_a000);
        write_i32(st, 0x539, 0x4e20_e200);
        fill16(&mut st[0x53c..], 0, 0x10);
        fill16(&mut st[0x54c..], -30, 0x10);
        write_i32(st, 0x55c, 0);
        write_i32(st, 0x4c2, 0x012c_0000);
        st[0x917] = 0x2000;

        st[S_TONE_TRK + trk::RATE] = 0x20;
        gain_for_rate(&mut st[S_TONE_TRK + trk::LEVEL], 0x20, -10);
        st[S_TONE_TRK] = 0;
        write_i32(st, S_TONE_TRK + trk::AMPS, 0xb001_b001u32 as i32);
        write_i32(st, S_TONE_TRK + trk::AMPS + 2, 0xb001_b001u32 as i32);
        write_i32(st, S_TONE_TRK + trk::AMPS + 4, 0xb001_b001u32 as i32);

        set_agc_defaults(st, -22, 20, -10);
    }

    // Unconditional: the bit-allocation vector at 0x138a and the AGC config
    // block at 0xabc.
    let (lo, hi) = st.split_at_mut(0x9c5);
    let alloc: &mut [i16; 13] = (&mut hi[..13]).try_into().unwrap();
    init_bit_alloc_and_agc(mode, alloc, &mut lo[0x55e..]);
}

/// `0x1030da60` — install the default adaptive-gain parameter set at
/// `state + 0x16a2`.
///
/// A thin wrapper over `0x1030daa0`, which stores eleven 16-bit
/// parameters: the first is duplicated into two slots, five of them are scaled
/// by 256 on the way in, and four are stored raw. The constants supplied here
/// are `-40, 0x4000, 0xccc, 0x333, 0xa3, 10, 0x19`.
///
/// `st` is the state block viewed as `i16`; the parameters land at word indices
/// `0xb51 ..= 0xb5b`.
fn set_agc_defaults(st: &mut [i16], a: i16, b: i16, c: i16) {
    set_agc_params(st, a, b, c, -0x28, 0x4000, 0xccc, 0x333, 0xa3, 10, 0x19);
}

/// `0x1030daa0` — the eleven-parameter store behind [`set_agc_defaults`].
///
/// Reproduced privately here rather than shared: it is a leaf of the AGC
/// initialization path and has no other caller in scope.
fn set_agc_params(
    st: &mut [i16],
    level: i16,
    q8_2: i16,
    q8_3: i16,
    q8_4: i16,
    raw_5: i16,
    raw_6: i16,
    raw_7: i16,
    raw_8: i16,
    q8_9: i16,
    q8_10: i16,
) {
    const W: usize = S_AGC;
    let v = level.wrapping_add(4).wrapping_mul(0x100);
    st[W] = v;
    st[W + 1] = v;
    st[W + 2] = q8_2.wrapping_mul(0x100);
    st[W + 3] = q8_3.wrapping_mul(0x100);
    st[W + 4] = q8_4.wrapping_mul(0x100);
    st[W + 5] = raw_5;
    st[W + 6] = raw_6;
    st[W + 7] = raw_7;
    st[W + 8] = raw_8;
    st[W + 9] = q8_9.wrapping_mul(0x100);
    st[W + 10] = q8_10.wrapping_mul(0x100);
}

/// The half-frame length window `enc_frame` forces its `nsamp` argument into.
const NSAMP_MIN: i16 = 0x4c;

/// See [`NSAMP_MIN`].
const NSAMP_MAX: i16 = 0x54;

/// `flags` bit that enables the AGC level follower. Clear in the shipped path.
const F_AGC_BIAS: u32 = 0x2000;

/// The Q16 factor the AGC follower's Q15-ish gain is scaled by before it
/// becomes the packer's log-magnitude bias: `0x1542c` = 87084 ≈ 1.3287.
///
/// It is a full 32-bit `imul` of the sign-extended `i16` follower output
/// followed by an arithmetic `>> 16`; the product can exceed `i32` for a
/// follower output near `0x7fff`, and the original wraps rather than
/// saturating, so the multiply is `wrapping_mul`.
const GAIN_SCALE: i32 = 0x1542c;

/// `0x1030a0f0` — encode one 10 ms half-frame.
///
/// Runs the analysis front end unconditionally, then — on odd half-frames only
/// — the AGC level follower and the frame tail, which is what emits the
/// payload. Returns the frame disposition (`0` on even half-frames) together
/// with the packer's two deferred sink calls, exactly as
/// [`frame_tail`] reports them.
///
/// `blk0`/`blk1` are the frame tail's two 136-byte parameter blocks. In the
/// original they are *raw stack* inside `0x1030ff60`; for a speech frame every
/// word anything reads is written before it is read, but the background-level
/// and signalling-tone classes promote a handful of never-written words
/// straight into the retained parameter block. They are arguments here for the
/// same reason they are arguments on [`frame_tail`]: so a caller
/// (and a differential test) decides what those words hold rather than
/// inheriting an unreproducible stack residue.
///
/// Domain: `st` at least [`ENC_STATE_WORDS`] words, brought up by
/// [`enc_init`]; `pcm` at least `clamp(nsamp)` words; `bits` at
/// least the payload width of the configured mode; `blk0`/`blk1` at least
/// `0x44` words.
pub(crate) fn enc_frame(
    bits: &mut [i16],
    rate: i16,
    pcm: &[i16],
    nsamp: i16,
    flags: u32,
    half: i16,
    unit: i16,
    st: &mut [i16],
    blk0: &mut [i16],
    blk1: &mut [i16],
    bases: Bases,
    fe: &FrontEndTables<'_>,
    tbl: &PackTables<'_>,
) -> (u16, [Option<SinkCall>; 2]) {
    debug_assert!(st.len() >= ENC_STATE_WORDS);

    // 1. the half-frame length window. `cmp ax,0x54 / jle` then
    //    `cmp ax,cx / cmovl` — both compares are 16-bit *signed*, so a
    //    negative request lands on the floor rather than the ceiling.
    //
    //    The original works in `eax` and only the in-range path preserves the
    //    caller's high half; the callee reads 16 bits, so an `i16` is exact.
    // Spelled out rather than `clamp`: the original tests the ceiling first
    // and the floor second, and only the second is a `cmov`.
    #[allow(clippy::manual_clamp)]
    let nsamp = if nsamp > NSAMP_MAX {
        NSAMP_MAX
    } else if nsamp < NSAMP_MIN {
        NSAMP_MIN
    } else {
        nsamp
    };

    // 2. analysis, on every half-frame.
    front_end(st, pcm, nsamp, flags, half, fe);

    // 3. `test BYTE PTR [half],1` — bit 0 of the low byte, nothing else.
    if half & 1 == 0 {
        return (0, [None, None]);
    }

    // 4. the AGC log-domain bias, gated by `flags & 0x2000`.
    let gain: i16 = if flags & F_AGC_BIAS == 0 {
        0
    } else {
        // Three disjoint windows of the one state block: the follower reads
        // the trackers at S+0x938 and one gate word out of S+0x63a, and
        // updates its own vector at S+0x16a2.
        let (head, tail) = st.split_at_mut(S_AGC);
        let g = level_follow_gain(&head[S_TRACKERS..], &head[S_PITCH_CAND..], tail) as i32;
        // `cwde ; imul eax,eax,0x1542c ; sar eax,0x10 ; movzx eax,ax`
        (g.wrapping_mul(GAIN_SCALE) >> 16) as i16
    };

    // 5. classify and pack.
    frame_tail(st, bits, rate, flags, unit, gain, blk0, blk1, bases, tbl)
}

/// `0x1030db40` — one step of the adaptive noise/level follower, returning the
/// suppression gain for the frame.
///
/// `p` is an 11-word tuning block: `p[0]` the tracked level, `p[4]` its floor,
/// `p[5..9]` four attack/release coefficients, `p[9]` the per-frame step
/// limit, `p[1..4]` the gain curve (offset, ceiling, floor) and `p[10]` the
/// knee width. `st[0x25]` is the frame's measured level and `st[0x28]` the
/// reference; `st[0x7b]` and `ctrl[5]` gate which coefficient is used.
///
/// The level moves toward the measurement by `coef * delta` (a Q15 one-pole),
/// with `delta` limited to ±`p[9]`; below `0x2001` of confidence the update is
/// skipped entirely. The gain is `p[1] - level` clamped into `[p[3], p[2]]`,
/// then faded to zero linearly over the knee when the level is within `p[10]`
/// of the reference.
///
/// Domain: `p[10] != 0` — the knee divide faults on a zero width.
fn level_follow_gain(st: &[i16], ctrl: &[i16], p: &mut [i16]) -> i16 {
    let lim = p[9];
    let meas = (st[0x25] as i32) << 16;
    let mut d = high16(meas.wrapping_add((p[0] as i32).wrapping_mul(-0x10000)));
    if (d as i32) < -(lim as i32) {
        d = (-(lim as i32)) as i16;
    }

    let mut coef = 0i32;
    let mut update = true;
    if lim < d {
        coef = p[5] as i32;
    } else if d < 1 {
        if st[0x7b] < 0x4001
            || ctrl[5] > 0xccb
            || high16(meas.wrapping_add((st[0x28] as i32).wrapping_mul(-0x10000))) <= p[10]
        {
            if st[0x7b] < 0x2001 {
                update = false;
            } else {
                coef = p[8] as i32;
            }
        } else {
            coef = p[7] as i32;
        }
    } else {
        coef = p[6] as i32;
    }
    if update {
        p[0] = high16(
            coef.wrapping_mul(d as i32)
                .wrapping_add((p[0] as i32).wrapping_mul(0x8000))
                .wrapping_mul(2),
        );
    }
    if p[0] < p[4] {
        p[0] = p[4];
    }

    let mut g = high16(
        (p[1] as i32)
            .wrapping_mul(0x10000)
            .wrapping_add((p[0] as i32).wrapping_mul(-0x10000)),
    );
    if p[2] < g {
        g = p[2];
    } else if g < p[3] {
        g = p[3];
    }

    let above = high16(
        (p[0] as i32)
            .wrapping_mul(0x10000)
            .wrapping_add((st[0x28] as i32).wrapping_mul(-0x10000)),
    );
    if above < p[10] {
        let q = div32_half(((above as i32) << 16) >> 4, p[10]);
        let f = (((q as u32) << 0x14) >> 0x10) as i16;
        return high16((f as i32).wrapping_mul(g as i32).wrapping_mul(2));
    }
    g
}
