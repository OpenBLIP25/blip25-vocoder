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
    alloc, lvl, sb, trk, ENC_STATE_WORDS, S_AGC, S_ALLOC, S_BANDS, S_BAND_MAGS, S_BAND_MAGS_EXP,
    S_BAND_MATCH, S_ENVELOPE_EXP, S_PITCH_CAND, S_PITCH_ERR, S_PITCH_MEAN, S_PITCH_TARGET,
    S_PREV_PARAMS, S_RESET_WORDS, S_SUBBAND, S_SUBBAND_WORDS, S_TONE_TRK, S_TRACKERS,
};
use crate::engine::fixed::{high16, write_i32};
use crate::engine::params::tone_level;
use crate::engine::vector::fill16;

/// Slots of the eleven-word AGC vector at [`S_AGC`] (`+0x16a2`), named for
/// the role each plays in [`level_follow_gain`].
mod agc {
    /// The followed level, in 1/256 dB.
    pub const LEVEL: usize = 0;
    /// The level the gain is measured from: the raw gain is `TARGET - LEVEL`.
    pub const TARGET: usize = 1;
    /// Upper clamp of the gain.
    pub const GAIN_MAX: usize = 2;
    /// Lower clamp of the gain.
    pub const GAIN_MIN: usize = 3;
    /// Floor of the followed level.
    pub const LEVEL_FLOOR: usize = 4;
    /// Q15 smoothing coefficient for a frame more than [`STEP_LIMIT`] above
    /// the followed level.
    pub const COEF_JUMP: usize = 5;
    /// Q15 smoothing coefficient for a frame above the followed level by at
    /// most [`STEP_LIMIT`].
    pub const COEF_RISE: usize = 6;
    /// Q15 smoothing coefficient for a frame at or below the followed level
    /// that is classified as speech, voiced, and clear of the background.
    pub const COEF_FALL_SPEECH: usize = 7;
    /// Q15 smoothing coefficient for any other frame at or below the
    /// followed level.
    pub const COEF_FALL: usize = 8;
    /// The step limit: the most a frame below the followed level may pull
    /// it down by, before smoothing.
    pub const STEP_LIMIT: usize = 9;
    /// The knee width: while the followed level is less than this above the
    /// background level, the gain is scaled down in proportion.
    pub const KNEE: usize = 10;
}

/// Half-frame slots the pitch and band histories hold (see
/// [`S_PITCH_CAND`]).
const SLOTS: usize = 5;

/// Voicing bands per slot.
const BANDS: usize = 8;

/// Sub-bands the noise trackers follow.
const SUBBANDS: usize = 16;

/// The reset values of the first six band noise floors; the other ten are
/// [`NOISE_FLOOR_REST`].
const NOISE_FLOOR_RAMP: [u16; 6] = [0xa401, 0xa001, 0x9c01, 0x9801, 0x9401, 0x9001];

/// The reset value of band noise floors 6 to 15.
const NOISE_FLOOR_REST: u16 = 0x8c01;

/// Bring the encoder state to its power-on values and install the mode's bit
/// allocation.
///
/// The counterpart of `dec_init`. `mode` selects the codec (0 = IMBE, anything
/// else = AMBE half-rate) and is only read by [`init_bit_alloc_and_prev_params`], which
/// runs unconditionally as the last step and fills the bit-allocation
/// descriptor at [`S_ALLOC`] and the retained parameter block at
/// [`S_PREV_PARAMS`]. Everything else is guarded by `reset`: with
/// `reset == 0` the analysis history is preserved, so the codec can be
/// switched between AMBE and IMBE mid-stream.
///
/// The reset path zeroes the first [`S_RESET_WORDS`] words (bytes
/// `0x000 .. 0x16e0`) and then seeds the following on top:
///
/// | field | seed |
/// |---|---|
/// | [`S_PITCH_TARGET`], [`S_PITCH_MEAN`] | `0x2aab, 0x147b, 0x147b` — the pitch-continuity tracker's smoothed pitch, long-term mean and prediction |
/// | [`S_PITCH_CAND`] | the five-slot pitch history, `0x1000` each |
/// | [`S_PITCH_ERR`] | the five matching voicing ratios, `0x7fff` each |
/// | [`S_BANDS`] | five 8-word rows of `3`: the band voicing measures |
/// | [`S_BAND_MAGS`] | five 8-word rows of `1`: the band energies |
/// | [`S_BAND_MAGS_EXP`] | their five exponents of `-30`, one per row |
/// | [`S_ENVELOPE_EXP`] | three exponents of `-30` |
/// | [`S_BAND_MATCH`] | three 8-word rows of `0x7fff`: the band match scores; their three exponents stay zero |
/// | [`S_TRACKERS`] | seeds inside the level and noise trackers (below) |
/// | [`sb::SEG_EXP`] | the sub-band stage's seven segment exponents, `-15` each |
/// | `+0x122e` | `0x2000`, in the last word of the sub-band block; no routine ported here reads it |
/// | [`trk::FORCED_AMP`] | tone tracker: the amplitude word for the default tone at `-10` dB ([`tone_level`]) |
/// | [`trk::FORCED_ID`] | tone tracker: the default tone id, `0x20` (the single tone at spectrum bin 32) |
/// | [`trk::AMPS`] ..= [`trk::REST_LEVEL`] | tone tracker: the two half-frame amplitude pairs and the two smoothed detector levels, `0xb001` each |
/// | [`S_AGC`] | the AGC parameter set ([`set_agc_defaults`]) |
///
/// The tracker seeds, by their names in [`lvl`]:
///
/// * `FLOOR_LATCH` = `0xfa000` as one 32-bit word; `LONG_TERM` = `0xe201`;
///   `GATE` = `0` and `FLOOR_HOLD` = `300` (nothing in the encoder writes
///   either of these two after reset); `BACKGROUND` = `0xd301`;
/// * `NOISE_FLOOR`, the sixteen band noise floors: the descending ramp
///   `0xa401, 0xa001, 0x9c01, 0x9801, 0x9401, 0x9001` followed by ten of
///   `0x8c01`, with their sixteen exponents of `5` at `NOISE_FLOOR_EXP`;
/// * the sixteen running minima, `0x7fff` at `NOISE_MIN` with exponents of
///   `5` at `NOISE_MIN_EXP`, and the sixteen hold countdowns, `300` at
///   `NOISE_HOLD`;
/// * `MEAN_LEVEL` = `0xe200`, and the wideband energy tracker
///   `WIDEBAND`/`WIDEBAND_EXP` = `20000` at exponent `-16`;
/// * `BAND_ENERGY`, sixteen band-energy trackers of zero (only the upper
///   eight are ever updated), with their exponents of `-30` at
///   `BAND_ENERGY_EXP`;
/// * `HIGH_BAND_ACTIVE`, the high-band activity flag, and `HIGH_BAND_VOTES`,
///   its vote register, zero.
///
/// The reference also calls `tone_code_class` with `0x20` on this path and
/// discards the result. That function is pure, so the call is omitted.
///
/// `st` must be at least [`ENC_STATE_WORDS`] words.
///
/// Reference routine: `0x10309ea0`.
pub(crate) fn enc_init(st: &mut [i16], mode: i16, reset: i16) {
    if reset != 0 {
        fill16(st, 0, S_RESET_WORDS as i16);
        fill16(&mut st[S_SUBBAND + sb::SEG_EXP..], -15, sb::SEGMENTS as i16);

        // The pitch-continuity tracker: smoothed pitch, long-term mean and
        // prediction.
        st[S_PITCH_TARGET] = 0x2aab;
        st[S_PITCH_MEAN] = 0x147b;
        st[S_PITCH_MEAN + 1] = 0x147b;

        // The five half-frame slots.
        st[S_PITCH_CAND..S_PITCH_CAND + SLOTS].fill(0x1000);
        st[S_PITCH_ERR..S_PITCH_ERR + SLOTS].fill(0x7fff);
        st[S_BANDS..S_BANDS + SLOTS * BANDS].fill(3);
        st[S_BAND_MAGS..S_BAND_MAGS + SLOTS * BANDS].fill(1);
        st[S_BAND_MAGS_EXP..S_BAND_MAGS_EXP + SLOTS].fill(-30);

        // The envelope tracker's three half-frames.
        st[S_ENVELOPE_EXP..S_ENVELOPE_EXP + 3].fill(-30);
        st[S_BAND_MATCH..S_BAND_MATCH + 3 * BANDS].fill(0x7fff);

        // The level and noise trackers.
        let t = &mut st[S_TRACKERS..];
        write_i32(t, lvl::FLOOR_LATCH, 0x000f_a000);
        t[lvl::LONG_TERM] = 0xe201u16 as i16;
        t[lvl::GATE] = 0;
        t[lvl::FLOOR_HOLD] = 300;
        t[lvl::BACKGROUND] = 0xd301u16 as i16;
        let floors = &mut t[lvl::NOISE_FLOOR..lvl::NOISE_FLOOR + SUBBANDS];
        for (d, &v) in floors.iter_mut().zip(&NOISE_FLOOR_RAMP) {
            *d = v as i16;
        }
        floors[NOISE_FLOOR_RAMP.len()..].fill(NOISE_FLOOR_REST as i16);
        t[lvl::NOISE_FLOOR_EXP..lvl::NOISE_FLOOR_EXP + SUBBANDS].fill(5);
        t[lvl::NOISE_MIN..lvl::NOISE_MIN + SUBBANDS].fill(0x7fff);
        t[lvl::NOISE_MIN_EXP..lvl::NOISE_MIN_EXP + SUBBANDS].fill(5);
        t[lvl::NOISE_HOLD..lvl::NOISE_HOLD + SUBBANDS].fill(300);
        t[lvl::MEAN_LEVEL] = 0xe200u16 as i16;
        t[lvl::WIDEBAND] = 20000;
        t[lvl::WIDEBAND_EXP] = -16;
        t[lvl::BAND_ENERGY..lvl::BAND_ENERGY + SUBBANDS].fill(0);
        t[lvl::BAND_ENERGY_EXP..lvl::BAND_ENERGY_EXP + SUBBANDS].fill(-30);
        t[lvl::HIGH_BAND_ACTIVE] = 0;
        t[lvl::HIGH_BAND_VOTES] = 0;

        // The last word of the sub-band block.
        st[S_SUBBAND + S_SUBBAND_WORDS - 1] = 0x2000;

        // The tone tracker: the default tone, and both amplitude pairs and
        // both smoothed levels at their floor.
        let tone = &mut st[S_TONE_TRK..];
        tone[trk::FORCED_ID] = 0x20;
        tone_level(&mut tone[trk::FORCED_AMP], 0x20, -10);
        tone[trk::FORCED] = 0;
        tone[trk::AMPS..=trk::REST_LEVEL].fill(0xb001u16 as i16);

        set_agc_defaults(st, -22, 20, -10);
    }

    // Unconditional: the bit-allocation descriptor and the retained parameter
    // block.
    let (lo, hi) = st.split_at_mut(S_ALLOC);
    let desc: &mut [i16; alloc::WORDS] = (&mut hi[..alloc::WORDS]).try_into().unwrap();
    init_bit_alloc_and_prev_params(mode, desc, &mut lo[S_PREV_PARAMS..]);
}

/// Install the default AGC parameter set at [`S_AGC`] (`+0x16a2`).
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
/// [`level_follow_gain`] reads the vector; the slot names in [`agc`] record
/// the role each slot plays there. The levels that follower compares the Q8
/// slots with are in units of 1/256 dB (see `log_mean_energy`), so the
/// defaults read as −18 dB for slots 0 and 1, +20 and −10 dB for the gain
/// clamps, −40 dB for the level floor, and 10 and 25 dB for slots 9 and 10.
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
    let p = &mut st[S_AGC..];
    let v = level.wrapping_add(4).wrapping_mul(0x100);
    p[agc::LEVEL] = v;
    p[agc::TARGET] = v;
    p[agc::GAIN_MAX] = q8_2.wrapping_mul(0x100);
    p[agc::GAIN_MIN] = q8_3.wrapping_mul(0x100);
    p[agc::LEVEL_FLOOR] = q8_4.wrapping_mul(0x100);
    p[agc::COEF_JUMP] = raw_5;
    p[agc::COEF_RISE] = raw_6;
    p[agc::COEF_FALL_SPEECH] = raw_7;
    p[agc::COEF_FALL] = raw_8;
    p[agc::STEP_LIMIT] = q8_9.wrapping_mul(0x100);
    p[agc::KNEE] = q8_10.wrapping_mul(0x100);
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
        // The follower reads the trackers and one gate word out of the pitch
        // history (two overlapping shared views of everything below the AGC
        // vector) and updates its own vector.
        let (head, tail) = st.split_at_mut(S_AGC);
        let g = level_follow_gain(&head[S_TRACKERS..], &head[S_PITCH_CAND..], tail) as i32;
        // Sign-extend, wrapping 32-bit multiply, arithmetic `>> 16`, keep the
        // low word.
        (g.wrapping_mul(GAIN_SCALE) >> 16) as i16
    };

    // 5. classify and pack.
    frame_tail(st, bits, rate, flags, gain, blk0, blk1, tbl)
}

/// Where the newest slot's voicing ratio sits in the view of the state that
/// starts at [`S_PITCH_CAND`]: the first word of [`S_PITCH_ERR`].
const NEWEST_RATIO: usize = S_PITCH_ERR - S_PITCH_CAND;

/// One step of the AGC level follower; returns the gain for the frame.
///
/// `p` is the AGC vector at [`S_AGC`] (slots in [`agc`]), `st` the tracker
/// block at [`S_TRACKERS`] (offsets in [`lvl`]) and `ctrl` the state from
/// [`S_PITCH_CAND`] on, of which only the newest slot's voicing ratio at
/// [`NEWEST_RATIO`] is read (small means voiced). Of the tracker words,
/// `FRAME_LEVEL` is the frame's log energy, `BACKGROUND` the background
/// level and `CLASS_LEVEL` the newest classified level.
///
/// With `d = FRAME_LEVEL - LEVEL` (the frame's measured level against the
/// followed one, limited from below to `-STEP_LIMIT`), the level moves by
/// `coef · d >> 15`, where `coef` is
///
/// * `COEF_JUMP` when `d > STEP_LIMIT` (`d` itself is not limited on this
///   side),
/// * `COEF_RISE` when `0 < d <= STEP_LIMIT`,
/// * for `d <= 0`: `COEF_FALL_SPEECH` when `CLASS_LEVEL > 0x4000`, the
///   voicing ratio is at most `0xccb` and `FRAME_LEVEL - BACKGROUND > KNEE`
///   all hold; otherwise `COEF_FALL`, unless `CLASS_LEVEL <= 0x2000`, in
///   which case the level is left alone.
///
/// The level is then floored at `LEVEL_FLOOR`. The gain is `TARGET - LEVEL`
/// clamped into `[GAIN_MIN, GAIN_MAX]`; when the level is less than `KNEE`
/// above `BACKGROUND` the gain is further multiplied by
/// `(LEVEL - BACKGROUND) / KNEE`.
///
/// All the 16-bit differences are taken as the high word of a wrapping 32-bit
/// subtraction, so they wrap rather than saturate.
///
/// Domain: `p[agc::KNEE] != 0` — the knee divide faults on a zero width.
///
/// Reference routine: `0x1030db40`.
fn level_follow_gain(st: &[i16], ctrl: &[i16], p: &mut [i16]) -> i16 {
    let lim = p[agc::STEP_LIMIT];
    let meas = (st[lvl::FRAME_LEVEL] as i32) << 16;
    let mut d = high16(meas.wrapping_add((p[agc::LEVEL] as i32).wrapping_mul(-0x10000)));
    if (d as i32) < -(lim as i32) {
        d = (-(lim as i32)) as i16;
    }

    let mut coef = 0i32;
    let mut update = true;
    if lim < d {
        coef = p[agc::COEF_JUMP] as i32;
    } else if d < 1 {
        if st[lvl::CLASS_LEVEL] < 0x4001
            || ctrl[NEWEST_RATIO] > 0xccb
            || high16(meas.wrapping_add((st[lvl::BACKGROUND] as i32).wrapping_mul(-0x10000)))
                <= p[agc::KNEE]
        {
            if st[lvl::CLASS_LEVEL] < 0x2001 {
                update = false;
            } else {
                coef = p[agc::COEF_FALL] as i32;
            }
        } else {
            coef = p[agc::COEF_FALL_SPEECH] as i32;
        }
    } else {
        coef = p[agc::COEF_RISE] as i32;
    }
    if update {
        p[agc::LEVEL] = high16(
            coef.wrapping_mul(d as i32)
                .wrapping_add((p[agc::LEVEL] as i32).wrapping_mul(0x8000))
                .wrapping_mul(2),
        );
    }
    if p[agc::LEVEL] < p[agc::LEVEL_FLOOR] {
        p[agc::LEVEL] = p[agc::LEVEL_FLOOR];
    }

    let mut g = high16(
        (p[agc::TARGET] as i32)
            .wrapping_mul(0x10000)
            .wrapping_add((p[agc::LEVEL] as i32).wrapping_mul(-0x10000)),
    );
    if p[agc::GAIN_MAX] < g {
        g = p[agc::GAIN_MAX];
    } else if g < p[agc::GAIN_MIN] {
        g = p[agc::GAIN_MIN];
    }

    let above = high16(
        (p[agc::LEVEL] as i32)
            .wrapping_mul(0x10000)
            .wrapping_add((st[lvl::BACKGROUND] as i32).wrapping_mul(-0x10000)),
    );
    if above < p[agc::KNEE] {
        let q = div32_half(((above as i32) << 16) >> 4, p[agc::KNEE]);
        let f = (((q as u32) << 0x14) >> 0x10) as i16;
        return high16((f as i32).wrapping_mul(g as i32).wrapping_mul(2));
    }
    g
}
