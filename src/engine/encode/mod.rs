//! The encoder: 8 kHz PCM in, payload bits out.
//!
//! [`enc_frame`] is the per-half-frame entry point: [`front_end()`] analyses
//! 10 ms of audio, and on the second half of a frame [`frame_tail`]
//! classifies the frame and packs its parameters.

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
use crate::engine::bitpack::init_bit_alloc_and_prev_params;
use crate::engine::encode::frame::frame_tail;
use crate::engine::encode::front_end::{front_end, FrontEndTables};
use crate::engine::encode::pack::PackTables;
use crate::engine::encode::state::{
    trk, ENC_STATE_WORDS, S_AGC, S_PITCH_CAND, S_TONE_TRK, S_TRACKERS,
};
use crate::engine::fixed::{high16, write_i32};
use crate::engine::params::gain_for_rate;
use crate::engine::vector::fill16;

/// Bring the encoder state to its power-on values and install the mode's bit
/// allocation.
///
/// The counterpart of `dec_init`. `mode` selects the codec (0 = IMBE, anything
/// else = AMBE half-rate) and is only read by [`init_bit_alloc_and_prev_params`], which
/// runs unconditionally as the last step and fills the bit-allocation
/// descriptor at `+0x138a` and the block at `+0xabc`. Everything else is
/// guarded by `reset`: with `reset == 0` the analysis history is preserved, so
/// the codec can be switched between AMBE and IMBE mid-stream.
///
/// The reset path zeroes the first `0xb70` words (bytes `0x000 .. 0x16e0`) and
/// then seeds the following on top. Byte offsets from the state base, with the
/// word index in brackets:
///
/// | offset | contents |
/// |---|---|
/// | `0x630` \[`0x318`\] | `0x2aab, 0x147b, 0x147b` — words 2..5 of the pitch-continuity tracker: the smoothed pitch (`S_PITCH_TARGET`), the long-term mean and the prediction |
/// | `0x63a` \[`0x31d`\] | the five-slot pitch history, `0x1000` each |
/// | `0x644` \[`0x322`\] | the five matching voicing ratios, `0x7fff` each |
/// | `0x64e` \[`0x327`\] | five 8-word rows of `3`: the band voicing measures (`S_BANDS`) |
/// | `0x69e` \[`0x34f`\] | five 8-word rows of `1`: the band energies (`S_BAND_MAGS`) |
/// | `0x6ee` \[`0x377`\] | their five exponents of `-30`, one per row |
/// | `0x70a` \[`0x385`\] | three exponents of `-30` (envelope tracker words 9..12) |
/// | `0x710` \[`0x388`\] | three 8-word rows of `0x7fff`: the band match scores (`S_BAND_MATCH`); their three exponents stay zero |
/// | `0x978 .. 0xabc` | seeds inside the level and noise trackers (below) |
/// | `0x1170` \[`0x8b8`\] | the sub-band stage's seven segment exponents, `-15` each |
/// | `0x122e` \[`0x917`\] | `0x2000`, in the last word of the sub-band block; no routine ported here reads it |
/// | `0x1372` \[`0x9b9`\] | tone tracker: the amplitude word for the default tone at `-10` dB ([`gain_for_rate`]) |
/// | `0x1374` \[`0x9ba`\] | tone tracker: the default tone id, `0x20` (the single tone at spectrum bin 32) |
/// | `0x137e` \[`0x9bf`\] | tone tracker: the two half-frame amplitude pairs and the two smoothed detector levels, `0xb001` each |
/// | `0x16a2` \[`0xb51`\] | the AGC parameter set ([`set_agc_defaults`]) |
///
/// The tracker seeds, given as word indices into the [`S_TRACKERS`] block
/// (`+0x938`):
///
/// * `0x20`/`0x21` = `0xfa000` as one 32-bit word, the background-floor
///   latch; `0x24` = `0xe201`, the long-term level; `0x26` = `0`, the
///   classification gate, and `0x27` = `300`, the floor hold length (nothing
///   in the encoder writes either of these two after reset); `0x28` =
///   `0xd301`, the background level;
/// * `0x29 .. 0x39`, the sixteen band noise floors: the descending ramp
///   `0xa401, 0xa001, 0x9c01, 0x9801, 0x9401, 0x9001` followed by ten of
///   `0x8c01`, with their sixteen exponents of `5` at `0x39 .. 0x49`;
/// * the sixteen running minima, `0x7fff` at `0x49` with exponents of `5` at
///   `0x59`, and the sixteen hold countdowns, `300` at `0x69`;
/// * `0x9d` = `0xe200`, the mean-level word, and the wideband energy tracker
///   at `0x9e`/`0x9f` = `20000` at exponent `-16`;
/// * `0xa0 .. 0xb0`, sixteen band-energy trackers of zero (only the upper
///   eight are ever updated), with their exponents of `-30` at
///   `0xb0 .. 0xc0`;
/// * `0xc0`, the high-band activity flag (`S_HIGH_BAND_ACTIVE`), and `0xc1`,
///   its vote register, zero.
///
/// The reference also calls `frame_size_class` with `0x20` on this path and
/// discards the result. That function is pure, so the call is omitted.
///
/// `st` must be at least [`ENC_STATE_WORDS`] words.
///
/// Reference routine: `0x10309ea0`.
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

        st[S_TONE_TRK + trk::FORCED_ID] = 0x20;
        gain_for_rate(&mut st[S_TONE_TRK + trk::FORCED_AMP], 0x20, -10);
        st[S_TONE_TRK] = 0;
        write_i32(st, S_TONE_TRK + trk::AMPS, 0xb001_b001u32 as i32);
        write_i32(st, S_TONE_TRK + trk::AMPS + 2, 0xb001_b001u32 as i32);
        write_i32(st, S_TONE_TRK + trk::AMPS + 4, 0xb001_b001u32 as i32);

        set_agc_defaults(st, -22, 20, -10);
    }

    // Unconditional: the bit-allocation descriptor at +0x138a and the block
    // at +0xabc.
    let (lo, hi) = st.split_at_mut(0x9c5);
    let alloc: &mut [i16; 13] = (&mut hi[..13]).try_into().unwrap();
    init_bit_alloc_and_prev_params(mode, alloc, &mut lo[0x55e..]);
}

/// Install the default AGC parameter set at `+0x16a2` ([`S_AGC`]).
///
/// A thin wrapper over [`set_agc_params`]: `a`, `b` and `c` become its first
/// three arguments and the remaining seven are the constants `-40, 0x4000,
/// 0xccc, 0x333, 0xa3, 10, 0x19`. [`enc_init`] calls it with `(-22, 20, -10)`.
///
/// Reference routine: `0x1030da60`.
fn set_agc_defaults(st: &mut [i16], a: i16, b: i16, c: i16) {
    set_agc_params(st, a, b, c, -0x28, 0x4000, 0xccc, 0x333, 0xa3, 10, 0x19);
}

/// Store ten values into the eleven-word AGC vector at [`S_AGC`].
///
/// `level` is biased by 4, scaled by 256 and written to slots 0 and 1; the
/// `q8_*` arguments are scaled by 256 and the `raw_*` arguments stored as they
/// are, each into the slot its name carries. All arithmetic wraps.
///
/// The parameters are named for their storage slots because what each one
/// means has not been established. The only evidence is how
/// [`level_follow_gain`] reads the vector, whose doc lists the role each slot
/// plays there. The levels that follower compares the Q8 slots with are in
/// units of 1/256 dB (see `log_mean_energy`), so the defaults read as −18 dB
/// for slots 0 and 1, +20 and −10 dB for the gain clamps, −40 dB for the
/// level floor, and 10 and 25 dB for slots 9 and 10.
///
/// Reference routine: `0x1030daa0`.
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

/// Lower bound of the window [`enc_frame`] forces its `nsamp` argument into.
const NSAMP_MIN: i16 = 0x4c;

/// Upper bound of that window; see [`NSAMP_MIN`].
const NSAMP_MAX: i16 = 0x54;

/// `flags` bit that enables the AGC level follower. The crate's `Encoder`
/// passes `flags = 0`, so it is never set there.
const F_AGC_BIAS: u32 = 0x2000;

/// The Q16 factor that turns the AGC follower's gain into the packer's
/// log-magnitude bias: `0x1542c` = 87084 ≈ 1.3288. The follower works in
/// 1/256 dB and the harmonic log magnitudes are base-2 logarithms at Q11,
/// where one dB is `2048·log2(10)/20` = 340.17 words; 340.17/256 = 1.3288.
///
/// The follower's `i16` result is sign-extended, multiplied in 32 bits and
/// shifted right arithmetically by 16. The product can exceed `i32` for a
/// result near `0x7fff`; the reference wraps rather than saturating, so the
/// multiply is `wrapping_mul`.
const GAIN_SCALE: i32 = 0x1542c;

/// Encode one 10 ms half-frame.
///
/// Runs the analysis front end unconditionally, then — only when bit 0 of
/// `half` is set — the AGC level follower (if `flags & 0x2000`) and
/// [`frame_tail`], which classifies the frame and writes the payload to
/// `bits`. Returns `frame_tail`'s disposition word, or `0` on an even
/// half-frame.
///
/// `nsamp` is the number of new samples in `pcm`; it is forced into
/// `[0x4c, 0x54]` by signed 16-bit compares, so a negative request lands on
/// the floor. `rate`, `flags` and `tbl` are passed through to [`frame_tail`].
///
/// The `flags` bits the callees test: `0x80` high-pitch permission (AMBE
/// pitch quantiser), `0x100` bypass the input high-pass, `0x200` the tone
/// flag of the IMBE tone path, `0x800` request a background-level frame
/// (AMBE only), `0x1000` run the tone classifier, `0x2000` run the AGC
/// follower, `0x4000` force a tone frame from the tracker's default tone.
/// The crate's `Encoder` passes `flags = 0` and `rate = 0`.
///
/// `blk0`/`blk1` are the frame tail's two 136-byte parameter blocks. In the
/// reference they are uninitialised stack inside the frame tail: for a speech
/// frame every word anything reads is written first, but the background-level
/// and signalling-tone classes copy a handful of never-written words into the
/// retained parameter block. They are arguments so that the caller decides
/// what those words hold.
///
/// Domain: `st` at least [`ENC_STATE_WORDS`] words, brought up by
/// [`enc_init`]; `pcm` at least the clamped `nsamp` words; `bits` at least the
/// payload width of the configured mode; `blk0`/`blk1` at least `0x44` words.
///
/// Reference routine: `0x1030a0f0`.
pub(crate) fn enc_frame(
    bits: &mut [i16],
    rate: i16,
    pcm: &[i16],
    nsamp: i16,
    flags: u32,
    half: i16,
    st: &mut [i16],
    blk0: &mut [i16],
    blk1: &mut [i16],
    fe: &FrontEndTables<'_>,
    tbl: &PackTables<'_>,
) -> u16 {
    debug_assert!(st.len() >= ENC_STATE_WORDS);

    // 1. the half-frame length window. Both compares are 16-bit and signed,
    //    so a negative request lands on the floor rather than the ceiling.
    //    Spelled out rather than `clamp` to keep the reference's order:
    //    ceiling first, then floor.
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

    // 3. only bit 0 of `half` is tested.
    if half & 1 == 0 {
        return 0;
    }

    // 4. the AGC log-domain bias, gated by `flags & 0x2000`.
    let gain: i16 = if flags & F_AGC_BIAS == 0 {
        0
    } else {
        // The follower reads the trackers at S+0x938 and one gate word out
        // of S+0x63a (two overlapping shared views of everything below the
        // AGC vector) and updates its own vector at S+0x16a2.
        let (head, tail) = st.split_at_mut(S_AGC);
        let g = level_follow_gain(&head[S_TRACKERS..], &head[S_PITCH_CAND..], tail) as i32;
        // Sign-extend, wrapping 32-bit multiply, arithmetic `>> 16`, keep the
        // low word.
        (g.wrapping_mul(GAIN_SCALE) >> 16) as i16
    };

    // 5. classify and pack.
    frame_tail(st, bits, rate, flags, gain, blk0, blk1, tbl)
}

/// One step of the AGC level follower; returns the gain for the frame.
///
/// `p` is the AGC vector at [`S_AGC`], `st` the tracker block at
/// [`S_TRACKERS`] and `ctrl` the state from [`S_PITCH_CAND`] on, so `ctrl[5]`
/// is the newest slot's voicing ratio (small means voiced). Of the tracker
/// words, `st[0x25]` is the frame's log energy, `st[0x28]` the background
/// level and `st[0x7b]` the newest classified level. The follower reads `p`
/// as:
///
/// | slot | role |
/// |---|---|
/// | `p[0]` | the followed level (updated here) |
/// | `p[1]` | gain offset: the raw gain is `p[1] - p[0]` |
/// | `p[2]`, `p[3]` | upper and lower clamp of the gain |
/// | `p[4]` | floor of the followed level |
/// | `p[5] ..= p[8]` | four Q15 smoothing coefficients |
/// | `p[9]` | step limit |
/// | `p[10]` | knee width |
///
/// With `d = st[0x25] - p[0]` (the frame's measured level against the followed
/// one, limited from below to `-p[9]`), the level moves by `coef · d >> 15`,
/// where `coef` is
///
/// * `p[5]` when `d > p[9]` (`d` itself is not limited on this side),
/// * `p[6]` when `0 < d <= p[9]`,
/// * for `d <= 0`: `p[7]` when `st[0x7b] > 0x4000`, `ctrl[5] <= 0xccb` and
///   `st[0x25] - st[0x28] > p[10]` all hold; otherwise `p[8]`, unless
///   `st[0x7b] <= 0x2000`, in which case the level is left alone.
///
/// The level is then floored at `p[4]`. The gain is `p[1] - p[0]` clamped
/// into `[p[3], p[2]]`; when the level is less than `p[10]` above `st[0x28]`
/// the gain is further multiplied by `(p[0] - st[0x28]) / p[10]`.
///
/// All the 16-bit differences are taken as the high word of a wrapping 32-bit
/// subtraction, so they wrap rather than saturate.
///
/// Domain: `p[10] != 0` — the knee divide faults on a zero width.
///
/// Reference routine: `0x1030db40`.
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
