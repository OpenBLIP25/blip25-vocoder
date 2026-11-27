//! The frame tail: classify the finished 20 ms frame and hand the analysis
//! to the packer.
use crate::engine::encode::pack::{pack_frame, FrameCtx, PackTables};
use crate::engine::encode::slot::{SinkCall, SlotContext, SlotCtx};
use crate::engine::encode::state::{
    ENC_STATE_WORDS, S_ACTIVE_MASK, S_ALLOC, S_BANDS, S_BAND_MAGS, S_ENERGIES, S_ENERGY_EXP,
    S_ENVELOPE, S_PITCH_CAND, S_PITCH_ERR, S_PITCH_TARGET, S_PREV_PARAMS, S_SPEC, S_SPEC_EXP,
    S_TONE_SEQ, S_TONE_SEQ_WORDS, S_TONE_TRK, S_TONE_TRK_WORDS, S_TRACKERS, S_TRACKERS_WORDS,
};
use crate::engine::fixed::{high16, read_i32, shift32, up16, write_i32};
use crate::engine::math::log2_at_q;
use crate::engine::params::tone_seq_track;
use crate::engine::vector::vec_add_scalar;

/// The two runtime addresses `0x1030fe40` bakes into the packer's context view.
///
/// They reach no arithmetic: the state base and the sink's own address are
/// forwarded verbatim to the registered sink, so a port needs them only to
/// reproduce that call's argument vector. Pass zeros when the sink is disabled
/// — which is every path the P25 wrapper takes — and the addresses are not
/// wanted.
#[derive(Clone, Copy, Default)]
pub(crate) struct Bases {
    /// The runtime address of the encoder state block.
    pub state: u32,
}

/// The frame disposition [`frame_tail`] returns, as named bits.
pub(crate) mod disposition {
    /// A signalling-tone frame was taken from the pending-entry queue.
    pub const TONE: u16 = 0x8000;
    /// The activity timer at tracker `+0x40` was re-armed this frame.
    pub const REARMED: u16 = 0x0400;
    /// Speech, or a background-level frame whose floor moved.
    pub const ACTIVE: u16 = 0x0002;
}

/// `0x1030ff60` — classify the finished 20 ms frame and hand the analysis to
/// the packer.
///
/// `enc_frame` calls this on the **odd** half-frame only, after [`front_end`]
/// has filled the state block for both halves, and it is where the encoder
/// decides what kind of frame to transmit. Its `gain` is the AGC follower's
/// per-frame value, `0x1030db40` scaled by `0x1542c / 2^16`, and zero unless
/// bit `0x2000` of `flags` is set. Four steps:
///
/// 1. **A gate and a timer.** Bit `0x800` of `flags` — the caller's request for
///    a background-noise frame — is cleared outright when the allocation
///    vector's mode word at `S+0x138a` is zero, i.e. **IMBE never emits one**;
///    an IMBE frame is always class 1 or class 3.
///
///    Then [`rearm_timer`] (`0x1031d680`) reloads the activity countdown at
///    tracker `+0x40` with 1024000 if either bit of the pair at bit
///    `cfg[1] + 2` is set in the tracker's flag word at `+0x44` — the same word
///    the packer's per-slot activity mask comes from. The decompiler types that
///    helper `void`, but it leaves `0x400` (fired) or `0` in `eax` and the
///    caller uses it: it is the first bit of the returned disposition *and* the
///    gate on step 2's second arm.
///
///    That countdown is the very word [`band_level_floor`] latches its running
///    minimum in, so a re-arm resets the noise floor high — and the two can
///    never collide, because the class-2 arm is reachable only when the timer
///    did *not* fire.
///
/// 2. **The class**, one of three, in the order the original tests them:
///    * **3, signalling tone.** [`take_signalling_entry`] (`0x103100e0`) found
///      a pending entry, either forced by bit `0x4000` or waiting in one of the
///      tracker's two slots. Its two-word data pair is biased by `gain` and
///      becomes the packer's `peaks`; the disposition gains `0x8002`.
///    * **2, background level.** Only when the timer did *not* re-arm and bit
///      `0x800` survived step 1. [`band_level_floor`] (`0x1031d6c0`) writes the
///      16 log-domain band levels, biased by `gain`, into the packer's
///      `template`, and **replaces** the disposition with its own result — `2`
///      if the minimum-statistics noise floor moved down this frame, `0` if
///      not.
///    * **1, speech**, otherwise. `gain` goes into the context's log-magnitude
///      bias instead, so the AGC reaches the harmonic amplitudes rather than a
///      parameter vector; the disposition gains `2`.
///
///    So the AGC gain lands in exactly one of three places depending on what
///    the frame turned out to be, and never in more than one.
///
/// 3. **The signalling sequence tracker** ([`tone_seq_track`], `0x1030d2c0`,
///    always mode 1) sees the entry's tag whatever the class was, and while its
///    countdown runs it *substitutes* a scripted symbol for it. The packer
///    receives the substituted tag as its channel-unit word, not the original.
///
/// 4. **The packer** ([`pack_frame`], `0x1030b660`) turns all of that into the
///    channel frame, with `flags & 0x200` as the tone flag and `flags & 0x80`
///    as the high-band permission. Its 0x4c-byte context is `0x1030fe40`'s
///    block of nineteen interior pointers into the state — the sub-band history
///    and magnitudes, the five pitch candidates and their errors, the previous
///    frame's pitch, the three-slot spectrum matrix and its exponents, the
///    spectral-envelope tracker, the per-slot band energies and exponents, the
///    activity mask at `S+0x97c` and the level trackers — re-expressed here as
///    the views the port's packer wants. Bit `0x40` of `flags` becomes the
///    sink's enable and `p4` its last argument.
///
/// Two things this establishes that are worth writing down. `flags & 0x80`,
/// the high-pitch permission, is **unreachable from here**: it only changes the
/// answer when the reconstructed fundamental clears `0x6bca`, and the AMBE
/// pitch codebook's own reconstruction is bounded below that, so no input to
/// `0x1030ff60` can exercise it. And `S+0xac2` — word 3 of the retained
/// parameter block — is written from one of the two stack blocks that no path
/// ever fills, so its value is stack residue; nothing reads it back.
///
/// Returns the disposition word and the packer's two sink dispatches (see
/// [`pack_frame`]); the original performs the calls, which bit `0x40` of
/// `flags` enables and which are disabled on every path the P25 wrapper takes.
///
/// **The two `0x44`-word parameter blocks are uninitialised stack in the
/// original.** For a speech frame the slot analysis and the quantiser fill
/// every word anything reads; for the other classes a handful of words are
/// simply promoted into the state block unwritten. They are arguments here so
/// the caller decides what the packer sees in them, and so a differential test
/// can plant the same contents on both sides instead of passing by luck.
///
/// Domain: `st` the whole [`ENC_STATE_WORDS`]-word encoder state after a
/// [`front_end`] pair; `bits` at least the payload; `blk0`/`blk1` at least
/// `0x44` words.
pub(crate) fn frame_tail(
    st: &mut [i16],
    bits: &mut [i16],
    rate: i16,
    flags: u32,
    p4: i16,
    gain: i16,
    blk0: &mut [i16],
    blk1: &mut [i16],
    bases: Bases,
    tbl: &PackTables<'_>,
) -> (u16, [Option<SinkCall>; 2]) {
    // 1a. IMBE has no background-noise frame.
    let flags = if st[S_ALLOC] == 0 {
        flags & 0xffff_f7ff
    } else {
        flags
    };

    // 1b. the activity timer. Its `eax` is both a bit of the disposition and
    // the gate below, so the condition is formed here as well as inside the
    // call.
    let sel = get_word1(&st[S_ALLOC..]);
    let trk_flags = st[S_ACTIVE_MASK];
    let hit =
        3i32.wrapping_shl(((sel as u16 as u32).wrapping_add(2)) & 0x1f) & (trk_flags as i32) != 0;
    {
        let mut timer = read_i32(st, S_TRACKERS + 0x40 / 2);
        rearm_timer(trk_flags, sel as i8, &mut timer);
        write_i32(st, S_TRACKERS + 0x40 / 2, timer);
    }
    let mut code: u16 = if hit { disposition::REARMED } else { 0 };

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
        // The original bumps the context view's own log-magnitude bias word,
        // which `0x1030fe40` had just set to zero.
        level_bias = level_bias.wrapping_add(gain);
    }

    // 3. the signalling sequence tracker may rewrite the tag.
    {
        tone_seq_track(
            &mut unit,
            &mut st[S_TONE_SEQ..S_TONE_SEQ + S_TONE_SEQ_WORDS],
            1,
        );
    }

    // 4. the packer. The context's pointer slots become value views over a
    // snapshot of the state; the two regions the packer writes — the retained
    // parameter block and the allocation vector — are put back afterwards, and
    // neither overlaps anything the context points at.
    //
    // No snapshot is taken: the two written regions are a strict suffix of the
    // state and every view the context hands out lives below them, so a pair of
    // `split_at_mut`s reproduces the original's aliasing exactly and for free.
    // `pblk` (`S+0xabc`) and `cfg` (`S+0x138a`) overlapped in the snapshot form
    // — `cfg` was copied back last and therefore won — and here they are simply
    // adjacent, which is the same thing as long as the packer never reaches
    // past `S+0x138a` through `pblk`.
    let (snap, tail) = st[..ENC_STATE_WORDS].split_at_mut(S_PREV_PARAMS);
    let (pblk, cfg) = tail.split_at_mut(S_ALLOC - S_PREV_PARAMS);
    let ctx = FrameCtx {
        slot: SlotCtx {
            bands: &snap[S_BANDS..],
            mags: &snap[S_BAND_MAGS..],
            pitch_cand: &snap[S_PITCH_CAND..S_PITCH_ERR],
            pitch_err: &snap[S_PITCH_ERR..S_BANDS],
            pitch_target: snap[S_PITCH_TARGET],
            energies: &snap[S_ENERGIES..],
            energy_exp: &snap[S_ENERGY_EXP..],
            active_mask: snap[S_ACTIVE_MASK] as i32,
        },
        amp: SlotContext {
            sink_a: bases.state.wrapping_add(0x746),
            sink_b: bases.state.wrapping_add(0x926),
            sink_arg0: snap[S_ACTIVE_MASK] as u16,
            sink_enable: ((flags >> 6) & 1) as i16,
            sink_c: bases.state.wrapping_add(0xa2e),
            sink_d: bases.state.wrapping_add(0x122e),
            sink_e: bases.state.wrapping_add(0x938),
            level_bias,
            sink_arg9: p4 as u16,
        },
        env: &snap[S_ENVELOPE..],
        spec: &snap[S_SPEC..],
        exps: &snap[S_SPEC_EXP..],
    };

    let sinks = pack_frame(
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
    (code, sinks)
}

/// `0x1031d6c0` — convert the 16 band energies to the log domain and update the
/// running background minimum.
///
/// `state` is addressed by byte offset: 16 band mantissas at `+0x52`, their 16
/// exponents at `+0x72`, and an `i32` at `+0x40` holding the previously latched
/// total.
///
/// For each band `k`:
///
/// * the mantissa is aligned by `exp − 5` and biased by `0x7800 << 16`, giving
///   the same log-domain origin the amplitude clamp of [`log_amp_clamped`]
///   uses; the high word of that is the band's provisional level;
/// * a per-band tilt is subtracted — a ramp starting at `-0x400` and stepping by
///   `-0x40` per band, i.e. a fixed spectral pre-emphasis across the 16 bands;
/// * the tilted value is floored at `0x66`, passed through [`log2_at_q`] at Q5
///   and biased by `-0x21d`, and if that correction is negative it is added to
///   the provisional level with 32-bit saturation. The saturation limit is taken
///   from the **second** operand (the level), the per-call-site variation SPEC
///   §4.1 warns about;
/// * the result is written to `out[k]` and summed.
///
/// The total is then compared against the latched one with a hysteresis of
/// `30·K/64` where `K` is `0x4000`, or `0x2000` once the total exceeds
/// `0x10000` — a *smaller* margin for loud frames. Only a total that falls
/// below the latched value by more than that margin replaces it, and only then
/// does the function return `2`; otherwise `0`. It is therefore a
/// minimum-statistics noise-floor tracker: it follows the level down quickly
/// and never follows it up.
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
                // observable at this site — but it is what the original does.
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

/// `0x103100e0` — fetch the active signalling entry, or synthesise one from
/// the caller's flags.
///
/// With bit 0x4000 set in `flags` the entry is taken straight from the state
/// block (`state[2]` as the tag, `state[1]` duplicated into both data words)
/// and `state[0]` is armed with 1; otherwise [`find_active_entry`] scans the
/// two slots and `state[0]` is cleared. Returns whether an entry was produced.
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

/// `0x10316ee0` — select the first "active" entry in a two-slot table.
///
/// The state block holds two tag words at byte offsets 10 and 12; the first
/// whose tag != 0xff is chosen, its tag stored to `out_tag` and its two data
/// words (at `+0xe/+0x10` for slot 0, `+0x12/+0x14` for slot 1) copied to
/// `out_pair`. Returns whether an active entry was found (`tag != 0xff`).
/// `out_pair` is left untouched when nothing is active.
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

/// `0x1031d680` — if either bit of the pair selected by `sel` is set in the
/// flag word at state `+0x44`, re-arm the timer at state `+0x40` to 0xfa000.
///
/// The decompiled `-(ushort)(cond) & 0x400` is just the compiler materialising
/// a boolean; the mask value is irrelevant to the branch. The pair mask is
/// `3 << (sel + 2)`, so `sel` selects a two-bit field starting at bit 2.
/// 0xfa000 = 1024000, a countdown reload.
fn rearm_timer(flags: i16, sel: i8, timer: &mut i32) {
    let mask = 3i32.wrapping_shl((sel as i32 + 2) as u32 & 0x1f);
    if mask & (flags as i32) != 0 {
        *timer = 0xfa000;
    }
}

/// `0x1030b8d0` — read the second 16-bit field of a structure.
///
/// Ghidra types this `undefined2 f(int)`; it is `mov ax, [arg+2]`, so only the
/// low half of the returned register is meaningful. Used as an accessor for a
/// packed pair whose first word is the one the caller already has.
fn get_word1(p: &[i16]) -> i16 {
    p[1]
}
