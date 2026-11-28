//! The frame tail: classify the finished 20 ms frame and hand the analysis
//! to the packer.

use crate::engine::encode::pack::{pack_frame, FrameCtx, PackTables};
use crate::engine::encode::slot::SlotCtx;
use crate::engine::encode::state::{
    ENC_STATE_WORDS, S_ACTIVE_MASK, S_ALLOC, S_BANDS, S_BAND_MAGS, S_BAND_MATCH, S_BAND_MATCH_EXP,
    S_ENVELOPE, S_PITCH_CAND, S_PITCH_ERR, S_PITCH_TARGET, S_PREV_PARAMS, S_SPEC, S_SPEC_EXP,
    S_TONE_SEQ, S_TONE_SEQ_WORDS, S_TONE_TRK, S_TONE_TRK_WORDS, S_TRACKERS, S_TRACKERS_WORDS,
};
use crate::engine::fixed::{high16, read_i32, shift32, up16, write_i32};
use crate::engine::math::log2_at_q;
use crate::engine::params::tone_seq_track;
use crate::engine::vector::vec_add_scalar;

/// The frame disposition [`frame_tail`] returns, as named bits.
pub(crate) mod disposition {
    /// The frame is a tone frame: forced by the caller, or taken from one of
    /// the tone tracker's two half-frame slots.
    pub const TONE: u16 = 0x8000;
    /// The background-floor latch at tracker `+0x40` was reset this frame.
    pub const FLOOR_RESET: u16 = 0x0400;
    /// A speech or tone frame, or a background-level frame whose floor moved.
    pub const ACTIVE: u16 = 0x0002;
}

/// Classify the finished 20 ms frame and hand the analysis to the packer.
///
/// [`enc_frame`] calls this on the odd half-frame only, after [`front_end`]
/// has run for both halves. `gain` is the AGC follower's log-domain bias for
/// the frame ([`level_follow_gain`] scaled by `0x1542c / 2^16`), zero unless
/// bit `0x2000` of `flags` is set. Four steps:
///
/// 1. **A gate and a latch reset.** Bit `0x800` of `flags`, the caller's
///    request for a background-level frame, is cleared when the allocation
///    descriptor's mode word at `S+0x138a` is zero: an IMBE frame is always
///    class 1 or class 3.
///
///    Then [`reset_floor_latch`] reloads the 32-bit word at tracker `+0x40`
///    with 1024000 if either bit of the pair at bit `cfg[1] + 2` is set in
///    the tracker's classification history at `+0x44`. `cfg[1]` is always 1,
///    so these are bits 3 and 4, the activity bits of the two slots the
///    packer codes. Whether it fired is the `0x400` bit of the returned
///    disposition and the gate on step 2's second arm.
///
///    That word is where [`band_level_floor`] latches the running minimum of
///    its band-level total, and 1024000 is above any total it can produce,
///    so a reset restarts the minimum search. Nothing counts the word down.
///
/// 2. **The class**, one of three, in the order the reference tests them:
///    * **3, tone.** [`take_signalling_entry`] produced an entry: forced by
///      bit `0x4000`, or found in one of the tone tracker's two half-frame
///      slots. Its two-word amplitude pair is biased by `gain` and becomes
///      the packer's `peaks`; the disposition gains `0x8002`.
///    * **2, background level.** Only when the latch was not reset and bit
///      `0x800` survived step 1. [`band_level_floor`] writes the 16
///      log-domain band levels, biased by `gain`, into the packer's
///      `template`, and its result **replaces** the disposition: `2` if the
///      latched minimum moved down this frame, `0` if not.
///    * **1, speech**, otherwise. `gain` becomes the context's log-magnitude
///      bias, which the packer adds to every harmonic level; the disposition
///      gains `2`.
///
///    With the crate's `flags = 0` the tone classifier never runs (it needs
///    bit `0x1000`), so both tracker slots hold `0xff`, nothing is forced,
///    and every frame is class 1: in that configuration the engine never
///    turns audio into a tone frame.
///
/// 3. **The signalling sequence tracker** ([`tone_seq_track`], always mode 1)
///    sees the entry's tone id whatever the class was (`0xff` when there is
///    no tone), and while its countdown runs it substitutes a scripted symbol
///    for it. The packer receives the substituted id, not the original.
///
/// 4. **The packer** ([`pack_frame`]) turns all of that into the channel
///    frame, with `flags & 0x200` as its tone flag and `flags & 0x80` as the
///    high-pitch permission. Its [`FrameCtx`] is a set of views into the
///    state: the per-slot band voicing measures and energies, the five pitch
///    slots and their voicing ratios, the pitch tracker's smoothed pitch, the
///    three-row spectrum matrix and its exponents, the spectral-envelope
///    tracker with its band match scores and their exponents, and the
///    classification history at `S+0x97c`; plus the log-magnitude bias from
///    step 2.
///
/// `flags & 0x80` cannot change the result. It only lifts the upper clamp
/// `0x6bca` on the fundamental the AMBE pitch quantiser reconstructs, and
/// that quantiser's highest cell reconstructs below the clamp.
///
/// `S+0xac2`, word 3 of the retained parameter block, is copied from a word
/// of `blk0` that no speech path fills, so in the reference it is stack
/// residue for a speech frame.
///
/// Returns the disposition word (see [`disposition`]). The reference can also
/// call an optional per-slot callback from the packer when bit `0x40` of
/// `flags` is set; nothing enables it, so this implementation omits it.
///
/// The two `0x44`-word parameter blocks are uninitialised stack in the
/// reference. For a speech frame the slot analysis and the quantiser fill
/// every word anything reads; for the other classes a handful of words are
/// promoted into the state block unwritten. They are arguments here so that
/// the caller decides what those words hold.
///
/// Domain: `st` the whole [`ENC_STATE_WORDS`]-word encoder state after a
/// [`front_end`] pair; `bits` at least the payload; `blk0`/`blk1` at least
/// `0x44` words.
///
/// [`enc_frame`]: crate::engine::encode::enc_frame
/// [`front_end`]: crate::engine::encode::front_end::front_end
/// [`level_follow_gain`]: crate::engine::encode::level_follow_gain
///
/// Reference routine: `0x1030ff60`.
pub(crate) fn frame_tail(
    st: &mut [i16],
    bits: &mut [i16],
    rate: i16,
    flags: u32,
    gain: i16,
    blk0: &mut [i16],
    blk1: &mut [i16],
    tbl: &PackTables<'_>,
) -> u16 {
    // 1a. IMBE has no background-noise frame.
    let flags = if st[S_ALLOC] == 0 {
        flags & 0xffff_f7ff
    } else {
        flags
    };

    // 1b. the floor-latch reset. Whether it fires is both a bit of the
    // disposition and the gate below, so the condition is formed here as well
    // as inside the call.
    let sel = get_word1(&st[S_ALLOC..]);
    let trk_flags = st[S_ACTIVE_MASK];
    let hit =
        3i32.wrapping_shl(((sel as u16 as u32).wrapping_add(2)) & 0x1f) & (trk_flags as i32) != 0;
    {
        let mut latch = read_i32(st, S_TRACKERS + 0x40 / 2);
        reset_floor_latch(trk_flags, sel as i8, &mut latch);
        write_i32(st, S_TRACKERS + 0x40 / 2, latch);
    }
    let mut code: u16 = if hit { disposition::FLOOR_RESET } else { 0 };

    // 2. the class.
    let mut unit = 0i16;
    let mut peaks = [0i16; 2];
    let mut template = [0i16; 0x10];
    let class: i16;
    let mut level_bias = 0i16;

    let tone = take_signalling_entry(
        &mut unit,
        &mut peaks,
        flags,
        &mut st[S_TONE_TRK..S_TONE_TRK + S_TONE_TRK_WORDS],
    );

    if tone {
        class = 3;
        code |= disposition::TONE | disposition::ACTIVE;
        let src = peaks;
        vec_add_scalar(&mut peaks, &src, gain, 2);
    } else if code == 0 && (flags & 0x800) != 0 {
        class = 2;
        code = band_level_floor(
            &mut template,
            &mut st[S_TRACKERS..S_TRACKERS + S_TRACKERS_WORDS],
        ) as u16;
        let src = template;
        vec_add_scalar(&mut template, &src, gain, 0x10);
    } else {
        class = 1;
        code |= disposition::ACTIVE;
        // The reference adds `gain` to the context's log-magnitude bias word,
        // which starts every frame at zero.
        level_bias = level_bias.wrapping_add(gain);
    }

    // 3. the signalling sequence tracker may rewrite the tone id.
    {
        tone_seq_track(
            &mut unit,
            &mut st[S_TONE_SEQ..S_TONE_SEQ + S_TONE_SEQ_WORDS],
            1,
        );
    }

    // 4. the packer. It writes only the retained parameter block (`pblk`,
    // `S+0xabc`) and the allocation descriptor (`cfg`, `S+0x138a`), which
    // together are a strict suffix of the state; every view the context
    // hands out lies below them. Two `split_at_mut`s therefore give the same
    // aliasing the reference's raw pointers have, provided the packer never
    // reaches past `S+0x138a` through `pblk`.
    let (snap, tail) = st[..ENC_STATE_WORDS].split_at_mut(S_PREV_PARAMS);
    let (pblk, cfg) = tail.split_at_mut(S_ALLOC - S_PREV_PARAMS);
    let ctx = FrameCtx {
        slot: SlotCtx {
            bands: &snap[S_BANDS..],
            mags: &snap[S_BAND_MAGS..],
            pitch_cand: &snap[S_PITCH_CAND..S_PITCH_ERR],
            pitch_err: &snap[S_PITCH_ERR..S_BANDS],
            pitch_target: snap[S_PITCH_TARGET],
            match_scores: &snap[S_BAND_MATCH..],
            match_exp: &snap[S_BAND_MATCH_EXP..],
            active_mask: snap[S_ACTIVE_MASK] as i32,
        },
        level_bias,
        env: &snap[S_ENVELOPE..],
        spec: &snap[S_SPEC..],
        exps: &snap[S_SPEC_EXP..],
    };

    pack_frame(
        bits,
        rate,
        blk0,
        blk1,
        pblk,
        unit,
        &peaks,
        (flags & 0x200) as i16,
        &template,
        class,
        cfg,
        &ctx,
        (flags & 0x80) as i16,
        tbl,
    );
    code
}

/// Turn the sixteen tracked band noise floors into the band levels of a
/// background-level frame, and update the running minimum of their total.
///
/// `state` is the tracker block ([`S_TRACKERS`]), addressed by byte offset:
/// the 16 noise-floor mantissas at `+0x52` (base-2 logarithms of band
/// energy), their 16 exponents at `+0x72`, and an `i32` at `+0x40` holding
/// the latched total.
///
/// For each band `k`:
///
/// * the mantissa is aligned to exponent 5 (a shift of `exp − 5`) and biased
///   by `0x7800 << 16`, the top of the log-amplitude range `log_amp_clamped`
///   clamps to; the high word of that is the band's provisional level;
/// * a second value adds a per-band offset to it: `0x400` for band 0, growing
///   by `0x40` per band (the code subtracts a negative ramp);
/// * that second value is floored at `0x66`, its base-2 logarithm is taken
///   with ten fractional bits ([`log2_at_q`] at exponent 5) and `0x21d` is
///   subtracted. If the result is negative it is added to the provisional
///   level with 32-bit saturation. The saturation limit is chosen by the
///   sign of the **second** operand (the level);
/// * the result is written to `out[k]` and summed.
///
/// The total is then compared against the latched one with a hysteresis of
/// `30·K/64` where `K` is `0x4000`, or `0x2000` once the total exceeds
/// `0x10000` — a *smaller* margin for loud frames. Only a total that falls
/// below the latched value by more than that margin replaces it, and only
/// then does the function return `2`; otherwise `0`. So the latch only moves
/// down here; [`reset_floor_latch`] is what raises it again.
///
/// Reference routine: `0x1031d6c0`.
fn band_level_floor(out: &mut [i16], state: &mut [i16]) -> i32 {
    const MANT: usize = 0x52 / 2;
    const EXPS: usize = 0x72 / 2;

    let mut total: i32 = 0;
    let mut tilt: i16 = -0x400;

    for k in 0..16usize {
        let mut v = shift32(up16(state[MANT + k]), state[EXPS + k].wrapping_sub(5));
        v = v.wrapping_add(0x78000000u32 as i32);
        let mut level = high16(v);

        let t = high16(v.wrapping_sub(up16(tilt))) as u16;
        let t = if (t as i16) < 0x66 { 0x66 } else { t };

        let l = log2_at_q(t as i16, 5, 5) as i16;
        let corr = high16(up16(l).wrapping_sub(0x21c0001));

        if corr < 0 {
            let a = up16(corr);
            let b = up16(level);
            let s = a.wrapping_add(b);
            let s = if ((a ^ s) & (s ^ b)) < 0 {
                // Limit chosen from the *second* operand. `a` is always
                // negative here (the `corr < 0` guard), so an overflow implies
                // `b < 0` too and the choice of operand is not separately
                // observable at this site — but it is what the reference does.
                (0x7fffffffu32.wrapping_add((b < 0) as u32)) as i32
            } else {
                s
            };
            level = high16(s);
        }

        out[k] = level;
        total = total.wrapping_add(level as i32);
        tilt = high16(up16(tilt).wrapping_sub(0x3f0001));
    }

    let margin = if total > 0x10000 { 0x2000i32 } else { 0x4000 };
    let m = (margin as i16) as i32;
    let hyst = (m << 4).wrapping_sub(m); // 15·margin
    let prev = read_i32(state, (0x40) / 2);
    let d = total.wrapping_sub(prev).wrapping_shl(6);
    if d.wrapping_add(hyst.wrapping_mul(2)) < 0 {
        write_i32(state, (0x40) / 2, total);
        return 2;
    }
    0
}

/// Fetch the frame's tone entry: the forced one, or the first one detected.
///
/// `state` is the tone tracker ([`S_TONE_TRK`]). With bit `0x4000` set in
/// `flags` the entry is the tracker's default tone — `state[2]`
/// (`trk::FORCED_ID`) as the tone id, `state[1]` (`trk::FORCED_AMP`)
/// duplicated into both amplitude words — and `state[0]` is set to 1;
/// otherwise [`find_active_entry`] scans the two half-frame slots and
/// `state[0]` is cleared. Returns whether an entry was produced.
///
/// Reference routine: `0x103100e0`.
fn take_signalling_entry(
    out_tag: &mut i16,
    out_pair: &mut [i16; 2],
    flags: u32,
    state: &mut [i16],
) -> bool {
    if (flags & 0x4000) != 0 {
        *out_tag = state[2];
        out_pair[0] = state[1];
        out_pair[1] = state[1];
        state[0] = 1;
        return true;
    }
    let mut bytes = [0u8; 0x16];
    for (k, w) in state[..0x0b].iter().enumerate() {
        bytes[2 * k..2 * k + 2].copy_from_slice(&w.to_le_bytes());
    }
    let found = find_active_entry(&bytes, out_tag, out_pair);
    state[0] = 0;
    found
}

/// Select the first half-frame slot of the tone tracker that holds a tone.
///
/// `state` is the first `0x16` bytes of the tracker. The two per-half-frame
/// class words are at byte offsets 10 and 12; the first that is not `0xff`
/// (no tone) is chosen, stored to `out_tag`, and its amplitude pair (at
/// `+0xe/+0x10` for slot 0, `+0x12/+0x14` for slot 1) copied to `out_pair`.
/// Returns whether a tone was found. When neither slot holds one, `out_tag`
/// is `0xff` and `out_pair` is left untouched.
///
/// Reference routine: `0x10316ee0`.
fn find_active_entry(state: &[u8], out_tag: &mut i16, out_pair: &mut [i16; 2]) -> bool {
    let rd = |off: usize| i16::from_le_bytes([state[off], state[off + 1]]);
    *out_tag = 0xff;
    for i in 0..2usize {
        let t = rd(10 + i * 2);
        if t != 0xff {
            *out_tag = t;
            out_pair[0] = rd(0xe + i * 4);
            out_pair[1] = rd(0x10 + i * 4);
            return *out_tag != 0xff;
        }
    }
    *out_tag != 0xff
}

/// Reload the background-floor latch (tracker `+0x40`) with `0xfa000`
/// (1024000) if either bit of the pair selected by `sel` is set in `flags`,
/// the tracker's classification history at `+0x44`.
///
/// The pair mask is `3 << (sel + 2)`, with the shift count masked to five
/// bits as on x86. The reference routine also returns `0x400` when it fires;
/// [`frame_tail`] forms the same condition itself instead.
///
/// Reference routine: `0x1031d680`.
fn reset_floor_latch(flags: i16, sel: i8, latch: &mut i32) {
    let mask = 3i32.wrapping_shl((sel as i32 + 2) as u32 & 0x1f);
    if mask & (flags as i32) != 0 {
        *latch = 0xfa000;
    }
}

/// Read word 1 of a block. For the allocation descriptor that is the slot
/// base, which both bit-allocation routines set to 1.
///
/// Reference routine: `0x1030b8d0`.
fn get_word1(p: &[i16]) -> i16 {
    p[1]
}
