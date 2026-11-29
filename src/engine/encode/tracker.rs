//! Level and noise trackers, stepped once per half-frame: the sixteen-band
//! noise-floor tracker, the long-term and background level smoothers it
//! drives, and the activity classification built on them.

use crate::engine::bfp::{add_norm, div32_half, div_norm, mant_exp_lt, norm_sum64, sub_norm};
use crate::engine::fixed::{
    high16, norm_bsr, norm_bsr_or_zero, norm_scan, norm_scan_or_zero, popcount_bits, read_i32,
    sar64, shift32, shl64, shl_sat, up16, write_i32,
};
use crate::engine::math::{log2_q, pow2_scaled};

/// Word offsets inside the level and noise tracker block (`S_TRACKERS`,
/// state `+0x938`), which every routine here is handed as `state`. Each doc
/// gives the byte offset from the start of that block.
mod lvl {
    /// Byte `+0x00` — the sixteen band energies of the previous step, as
    /// `i32` word pairs.
    pub const PREV_ENERGY: usize = 0x00;
    /// Byte `+0x44` — the classification history: one activity bit per step,
    /// the newest in bit 0.
    pub const ACTIVE_MASK: usize = 0x44 / 2;
    /// Byte `+0x48` — the long-term level, in 1/256 dB.
    pub const LONG_TERM: usize = 0x48 / 2;
    /// Byte `+0x4a` — this step's log mean energy, in 1/256 dB.
    pub const FRAME_LEVEL: usize = 0x4a / 2;
    /// Byte `+0x4c` — the classification gate; only its low byte is used.
    pub const GATE: usize = 0x4c / 2;
    /// Byte `+0x4e` — the floor hold length: the value the band hold
    /// countdowns are reloaded with.
    pub const FLOOR_HOLD: usize = 0x4e / 2;
    /// Byte `+0x50` — the background level, in 1/256 dB.
    pub const BACKGROUND: usize = 0x50 / 2;
    /// Byte `+0x52` — the sixteen band noise-floor mantissas.
    pub const NOISE_FLOOR: usize = 0x52 / 2;
    /// Byte `+0x72` — the sixteen band noise-floor exponents.
    pub const NOISE_FLOOR_EXP: usize = 0x72 / 2;
    /// Byte `+0x92` — the sixteen running-minimum mantissas.
    pub const NOISE_MIN: usize = 0x92 / 2;
    /// Byte `+0xb2` — the sixteen running-minimum exponents.
    pub const NOISE_MIN_EXP: usize = 0xb2 / 2;
    /// Byte `+0xd2` — the sixteen band hold countdowns.
    pub const NOISE_HOLD: usize = 0xd2 / 2;
    /// Byte `+0xf2` — the block exponent of [`PREV_ENERGY`].
    pub const PREV_ENERGY_EXP: usize = 0xf2 / 2;
    /// Byte `+0xf4` — the energy-weighted mean distance of the low six bands
    /// above their noise floors.
    pub const WEIGHTED_DIST: usize = 0xf4 / 2;
    /// Byte `+0xf6` — the classified level: six steps, newest first.
    pub const CLASS_LEVEL: usize = 0xf6 / 2;
    /// Words in the [`CLASS_LEVEL`] history.
    pub const CLASS_LEVEL_N: usize = 6;
    /// Byte `+0x102` — how far each band pair stands above its noise floor:
    /// three steps of [`PAIR_DIST_ROW`] words, newest first.
    pub const PAIR_DIST: usize = 0x102 / 2;
    /// Words per [`PAIR_DIST`] row: one per band pair.
    pub const PAIR_DIST_ROW: usize = 8;
    /// Byte `+0x132` — band 0's own distance above its noise floor: three
    /// steps, newest first.
    pub const BAND0_DIST: usize = 0x132 / 2;
    /// Byte `+0x138` — the startup counter: steps since reset, saturating
    /// at 8.
    pub const STARTUP: usize = 0x138 / 2;
    /// Byte `+0x13a` — the mean-level word: the smoothed mean of the sixteen
    /// band log energies.
    pub const MEAN_LEVEL: usize = 0x13a / 2;
}

/// Advance the encoder's level and noise trackers by one step.
///
/// This owns the encoder's slow state: the per-band noise floors, the
/// long-term and background levels, the classification history and the
/// startup counter. The sub-band stage calls it on every 10 ms half-frame
/// with the sixteen sub-band energies accumulated over that half-frame, so a
/// "step" below is a half-frame.
///
/// 1. **Age the history.** The three rows at [`lvl::PAIR_DIST`] are a
///    three-step history of how far each band pair stands above its noise
///    floor; they are shifted one step older. The six words at
///    [`lvl::CLASS_LEVEL`] (the classified level) and the three at
///    [`lvl::BAND0_DIST`] (band 0's own distance) are shifted the same way.
/// 2. **Frame energy.** [`log_mean_energy`] reduces the sixteen
///    band energies to one log level, stored at [`lvl::FRAME_LEVEL`].
/// 3. **Gain schedule.** When the long-term level [`lvl::LONG_TERM`] is below
///    `-0x1400` the gain handed to the band tracker is
///    `2^((level + 0x1400)·0.332 / 256) · 0.5437`, the argument
///    `(level + 0x1400)·0.332` being floored at `-0x352`; otherwise it is the
///    fixed `0x459a`. The two arms meet at the threshold: `0x459a` is
///    `0x8b34` (0.5437 as an unsigned Q16 fraction) in Q15, the value the
///    first arm tends to as the argument goes to zero. The levels are in
///    1/256 dB, and 0.332 is `log2(10)/10`, so the first arm is 0.5437 times
///    the linear power ratio of `level` to `-0x1400`.
/// 4. **Band tracker.** [`noise_floor_tracker`] does the actual per-band
///    work. It is handed the hold length [`lvl::FLOOR_HOLD`] and returns the
///    gain-weighted mean distance of the bands above their noise floors,
///    with a scaled peak distance through its out-parameter.
/// 5. **Level smoothing and classification.** [`smooth_level`] updates the
///    long-term level, choosing its rate from the tracker's return value; the
///    larger of that value and the peak then goes through [`level_penalty`],
///    whose result is stored at [`lvl::CLASS_LEVEL`] and whose return value is this
///    step's classification bit. A zero bit — the half-frame counts as
///    background — also runs [`update_smoothed_level`].
/// 6. **Bookkeeping.** The startup counter [`lvl::STARTUP`] saturates at 8
///    (the band tracker uses `< 8` to mean "still initialising"), and the
///    classification bit is shifted into the history word
///    [`lvl::ACTIVE_MASK`].
///
/// `bands` is the sixteen 32-bit band energies at block exponent `exp`; `den`
/// is the number of transforms they were accumulated over. It is the divisor
/// that turns their sum into a mean and is also the band tracker's `count`,
/// so it must be neither `0` nor `-1`.
///
/// Reference routine: `0x1031d810`.
pub(crate) fn frame_tracker_step(state: &mut [i16], bands: &[i32], exp: i32, den: i16) {
    // 1. age the histories
    state.copy_within(
        lvl::CLASS_LEVEL..lvl::CLASS_LEVEL + lvl::CLASS_LEVEL_N - 1,
        lvl::CLASS_LEVEL + 1,
    );
    state.copy_within(
        lvl::PAIR_DIST..lvl::PAIR_DIST + 2 * lvl::PAIR_DIST_ROW,
        lvl::PAIR_DIST + lvl::PAIR_DIST_ROW,
    );
    state.copy_within(lvl::BAND0_DIST..lvl::BAND0_DIST + 2, lvl::BAND0_DIST + 1);

    // 2. frame energy
    state[lvl::FRAME_LEVEL] = log_mean_energy(bands, exp, den) as i16;

    // 3. gain schedule
    let gain = if state[lvl::LONG_TERM] < -0x1400 {
        let d = (state[lvl::LONG_TERM] as i32).wrapping_add(0x1400) as i16;
        let s = high16((d as i32).wrapping_mul(0x550a));
        let arg = if s < -0x352 { -0x352 } else { s };
        let p = pow2_scaled(arg, 7, 0) as i16;
        high16((p as i32).wrapping_mul(0x8b34)) as u16 as i16
    } else {
        0x459a
    };

    // 4. band tracker
    let mut peak: i16 = 0;
    let passthru = state[lvl::FLOOR_HOLD];
    let level_u = noise_floor_tracker(state, bands, exp as i16, den, passthru, &mut peak, gain);
    let level_s = level_u as i16;

    // 5. level smoothing and classification
    smooth_level(state, level_s);
    let mut level = if level_s < peak { peak } else { level_s };
    let pen = level_penalty(state, &mut level) as u16;
    state[lvl::CLASS_LEVEL] = level;
    if pen == 0 {
        update_smoothed_level(state);
    }

    // 6. bookkeeping
    if state[lvl::STARTUP] < 8 {
        state[lvl::STARTUP] = state[lvl::STARTUP].wrapping_add(1);
    }
    state[lvl::ACTIVE_MASK] = state[lvl::ACTIVE_MASK].wrapping_mul(2) | (pen as i16);
}

/// Attack/release smoother for the long-term level [`lvl::LONG_TERM`],
/// driven by the frame's log energy [`lvl::FRAME_LEVEL`]. `level` is the band
/// tracker's frame measure and only selects the rate; "new" below is the
/// frame's log energy and "old" the long-term level.
///
/// Three coefficient pairs are selected by how loud the frame is and whether
/// the level is rising:
///
/// | condition | on new | on old | exponent |
/// |---|---|---|---|
/// | rising, `level > 0x4000`, new > −0x2800 | `0xcccc` (0.8) | `0xe666` (0.9) | 4 |
/// | rising, or `level > 0x2000` | `0xa3d8` (0.64) | `0xfd70` (0.99) | 1 |
/// | otherwise | `0x8312` (0.51) | `0xffbe` (~1.0) | −2 |
///
/// The multipliers are **unsigned Q16 fractions**, not negative Q15 words.
/// In the last row, an old value already at or below −0x2800 is left exactly
/// where it is (a floor, not a decay).
///
/// Each pair is a one-pole smoother `y = α·new + (1−α)·old` in disguise: the
/// exponent gap between the two terms is 3, 6 and 9 bits, so the new-sample
/// weights are `0.8/8 = 0.1`, `0.64/64 = 0.01` and `0.512/512 = 0.001` against
/// old-sample weights of `0.9`, `0.99` and `0.999`. The three paths are a fast
/// attack, a normal track and a slow decay, and each pair sums to 1 to the
/// precision of the constants.
///
/// The two terms are combined by [`add_norm`] and the result is rescaled back
/// to Q15 by the exponent it reports.
///
/// Reference routine: `0x1031ea20`.
fn smooth_level(state: &mut [i16], level: i16) {
    let cur = state[lvl::FRAME_LEVEL];
    let prev = state[lvl::LONG_TERM];

    let (m1, ebase, m2): (i32, i32, i32) = if cur > prev {
        if level > 0x4000 && cur > -0x2800 {
            (
                (cur as i32).wrapping_mul(0xcccc),
                4,
                (prev as i32).wrapping_mul(0xe666),
            )
        } else {
            (
                (cur as i32).wrapping_mul(0xa3d8),
                1,
                (prev as i32).wrapping_mul(0xfd70),
            )
        }
    } else if level > 0x2000 {
        (
            (cur as i32).wrapping_mul(0xa3d8),
            1,
            (prev as i32).wrapping_mul(0xfd70),
        )
    } else if prev <= -0x2800 {
        state[lvl::LONG_TERM] = prev;
        return;
    } else {
        (
            (cur as i32).wrapping_mul(0x8312),
            -2,
            (prev as i32).wrapping_mul(0xffbe),
        )
    };

    let n1 = if m1 == 0 { 0u16 } else { norm_scan(m1) as u16 };
    let e1 = ebase.wrapping_sub(n1 as i32) as i16;
    let a = (((m1 as u32) << (n1 as u32 & 0x1f)) as i32 >> 16) as i16;

    let n2 = if m2 == 0 { 0u16 } else { norm_scan(m2) as u16 };
    let b = (((m2 as u32) << (n2 as u32 & 0x1f)) as i32 >> 16) as i16;

    let mut e: i16 = 0;
    let r = add_norm(a, e1, b, (7i32.wrapping_sub(n2 as i32)) as i16, &mut e);
    state[lvl::LONG_TERM] = (shift32((r as i32) << 16, e.wrapping_sub(7)) >> 16) as i16;
}

/// One step of the background-level smoother, [`lvl::BACKGROUND`].
///
/// `new = 0.8 · frame · 2^4 + 0.9 · old · 2^7` — that is,
/// `0.1·frame + 0.9·old` — computed in block floating point (`0xcccc` and
/// `0xe666` are *unsigned* Q16 0.8 and 0.9) and written back requantised to
/// exponent 7. A requantising right shift of more than 30 leaves only the
/// sign.
///
/// `frame` is the frame's log energy, [`lvl::FRAME_LEVEL`]. The caller runs
/// this only on frames classed as background.
///
/// Reference routine: `0x1031ebf0`.
fn update_smoothed_level(st: &mut [i16]) {
    let a = (st[lvl::FRAME_LEVEL] as i32).wrapping_mul(0xcccc);
    let na = norm_bsr_or_zero(a) as u16 as u32;
    let b = (st[lvl::BACKGROUND] as i32).wrapping_mul(0xe666);
    let nb = norm_bsr_or_zero(b) as u16 as u32;

    let mut e: i16 = 0;
    let m = add_norm(
        high16(((a as u32) << (na & 0x1f)) as i32),
        (4u32.wrapping_sub(na) & 0xffff) as i16,
        high16(((b as u32) << (nb & 0x1f)) as i32),
        (7u32.wrapping_sub(nb)) as i16,
        &mut e,
    );
    let sh = e.wrapping_sub(7);
    st[lvl::BACKGROUND] = if sh >= 0 {
        high16(((m as i32) << 16).wrapping_shl(sh as u32 & 0x1f))
    } else if sh < -0x1e {
        m >> 0xf
    } else {
        high16(((m as i32) << 16) >> ((sh.wrapping_neg() as u8) as u32 & 0x1f))
    };
}

/// Apply the frame-classification penalty to a level word.
///
/// Reads the long-term level [`lvl::LONG_TERM`], the frame's log energy
/// [`lvl::FRAME_LEVEL`], the background level [`lvl::BACKGROUND`], the
/// classification history [`lvl::ACTIVE_MASK`], the gate word [`lvl::GATE`]
/// and the startup counter [`lvl::STARTUP`], and subtracts a penalty from
/// `*level`, working in Q16.
///
/// Nothing is subtracted unless the gate — the low byte of the gate word,
/// sign-extended and scaled by 256 — exceeds −0x5a00 and is at least the
/// frame's log energy. Then, with `d` the frame's log energy less the
/// long-term level, the first matching case applies:
///
/// * startup counter below 8: `0x3800`;
/// * `d` above about −0x1400 (`-0x13fffb00` in Q16) and either the previous
///   step classed active (bit 0 of the history) or the long-term level less
///   than `0x800` above the background level: `0x0999.8`;
/// * `d` above −0x1400: `0x1000`;
/// * `d` above −0x1e00, −0x2800 or −0x3200: three linear segments along which
///   the penalty rises from `0x1000` to `0x1800`, on to `0x1c00`, and on to
///   `0x3c00` (slope constants `0xccca`, `0xcccc / 2` and `0x33328`). The
///   last segment also requires [`popcount_bits`] of the history over 18
///   bits to be at least two (the history is a 16-bit word, so its top bit
///   counts three times);
/// * otherwise: `0x1c00`.
///
/// The penalised level's high word is written back to `*level`. Returns 1 if
/// it is strictly positive, 0 otherwise.
///
/// Reference routine: `0x1031e080`.
fn level_penalty(state: &[i16], level: &mut i16) -> i32 {
    let s48 = state[lvl::LONG_TERM] as i32;
    let s4a = state[lvl::FRAME_LEVEL];
    let flags = state[lvl::ACTIVE_MASK] as u16;
    let d = ((s4a as i32) << 16).wrapping_sub(s48 << 16);
    let t = (((state[lvl::GATE] as i32) << 24) >> 16) as i16;
    let mut acc = (*level as i32) << 16;

    if t > -0x5a00 && s4a <= t {
        if state[lvl::STARTUP] < 8 {
            acc = acc.wrapping_sub(0x3800_0000);
        } else if d > -0x13ff_fb00
            && ((flags & 1) != 0 || s48.wrapping_sub(state[lvl::BACKGROUND] as i32) < 0x800)
        {
            acc = acc.wrapping_sub(0x0999_8000);
        } else if d > -0x1400_0000 {
            acc = acc.wrapping_sub(0x1000_0000);
        } else if d > -0x1e00_0000 {
            let s = ((d.wrapping_add(0x1e00_0000) >> 16) as i16 as i32).wrapping_mul(0xccca);
            acc = acc.wrapping_add(0xe800_0000u32 as i32).wrapping_add(s);
        } else if d > -0x2800_0000 {
            let s = ((d.wrapping_add(0x2800_0000) >> 16) as i16 as i32)
                .wrapping_mul(0xffff_3334u32 as i32);
            acc = acc.wrapping_add((0xe400_0000u32 as i32).wrapping_sub(s >> 1));
        } else if d > -0x3200_0000 && popcount_bits(flags as u32, 0x12) >= 2 {
            let s = ((d.wrapping_add(0x3200_0000) >> 16) as i16 as i32).wrapping_mul(0x33328);
            acc = acc.wrapping_add(0xc400_0000u32 as i32).wrapping_add(s);
        } else {
            acc = acc.wrapping_sub(0x1c00_0000);
        }
    }
    let r = high16(acc);
    *level = r;
    if r > 0 {
        1
    } else {
        0
    }
}

/// Log of a 16-band mean energy, in units of 1/256 dB plus a fixed bias.
///
/// The block is summed in 64 bits with `-v[0]/2` pre-loaded (so `v[0]` ends up
/// weighted 0.5 while the other fifteen count fully), normalised, divided by
/// `den`, and passed through [`log2_q`]. The logarithm is then renormalised and
/// scaled by `0xc0a8` — an *unsigned* Q16 fraction, 0.7526 — with the
/// normalisation exponent as the shift, and biased by `0x4ba7000`. The net
/// scale is `0.7526 · 2^10` = 770.6 per unit of `log2`, i.e.
/// `256 · 10·log10(2)`: the result is `256 · 10·log10(mean) + 0x4ba`. A zero
/// quotient or an exponent below -31 returns the floor `-0x59ff`.
///
/// A right shift of more than 30 in that scaling is taken as exactly 31.
///
/// Domain: `den` must be neither `0` nor `-1` — both normalise to a zero
/// divisor mantissa and fault.
///
/// Reference routine: `0x1031e8c0`.
fn log_mean_energy(v: &[i32], exp: i32, den: i16) -> i32 {
    let x0 = v[0];
    let neg = if x0 as u32 == 0x8000_0000 {
        0x7fff_ffff
    } else {
        x0.wrapping_neg()
    };
    let mut acc: i64 = (neg >> 1) as i64;
    for &x in &v[..0x10] {
        acc = acc.wrapping_add(x as i64);
    }
    let (lo, sh) = norm_sum64(acc);

    let mut e = (exp.wrapping_sub(sh as u16 as i32).wrapping_add(1) & 0xffff) as u16 as i16;
    let dv = up16(den);
    let nd = norm_bsr_or_zero(dv) as u16;
    let q = div_norm(
        lo as i32,
        e,
        high16(dv.wrapping_shl(nd as u32 & 0x1f)),
        (0xf - nd as i32) as i16,
        &mut e,
    );
    if q == 0 || e < -0x1f {
        return -0x59ff;
    }

    let l = log2_q(q, e);
    let n = norm_bsr_or_zero(l) as u16;
    let m = high16(l.wrapping_shl(n as u32 & 0x1f)) as i32;
    let s = ((0xfu32.wrapping_sub(n as u32) & 0xffff) as i32).wrapping_sub(5);
    let scaled = m.wrapping_mul(0xc0a8u32 as i32);
    let t = if (s as i16) >= 0 {
        scaled.wrapping_shl(s as u32 & 0x1f)
    } else if (s as i16) < -0x1e {
        scaled >> 31
    } else {
        scaled >> ((s as u8).wrapping_neg() as u32 & 0x1f)
    };
    t.wrapping_add(0x4ba_7000) >> 16
}

/// The sixteen-band noise-floor tracker.
///
/// This is the per-step update that turns the sixteen sub-band energies into
/// each band's log energy and noise floor, and into the measures built on the
/// distance between the two. The shape first:
///
/// **Set-up.** `0x5b95 / count` (a [`div_norm`] of the constant `0x5b950000`
/// by the normalised `count`, the number of transforms the energies were
/// accumulated over) is a scale factor carried into every band.
/// [`band_gain_envelope`] builds the sixteen
/// per-band gains from the retained floors at [`lvl::NOISE_FLOOR`] /
/// [`lvl::NOISE_FLOOR_EXP`]. A tracking step `0.2 · (lvl - ref)` is derived
/// from the long-term and background levels ([`lvl::LONG_TERM`],
/// [`lvl::BACKGROUND`]) and clamped into
/// `[0x100, 0x200]` (1.0 to 2.0 at exponent 7); a long-term level of
/// `-0x1900` or less (very quiet) forces the maximum step.
///
/// **Per band `i` of 16.** The new energy `new[i]` and the previous step's
/// energy at [`lvl::PREV_ENERGY`] (exponent at [`lvl::PREV_ENERGY_EXP`]) are
/// normalised and summed ([`add_norm`]), and [`log_scaled_product`] takes the
/// base-2 logarithm of that sum times the scale factor — this is the band's
/// log energy, the quantity everything downstream works in. The band's floor
/// ([`lvl::NOISE_FLOOR`] / [`lvl::NOISE_FLOOR_EXP`]) and running minimum
/// ([`lvl::NOISE_MIN`] / [`lvl::NOISE_MIN_EXP`]) then update by one of three
/// paths:
///
/// * startup counter [`lvl::STARTUP`] below 8: [`startup_floor_mean`] makes
///   the floor the running mean of the log energies seen so far;
/// * otherwise, if the log energy is below the floor plus the tracking step
///   ([`mant_exp_lt`]): [`blend_toward`] moves the floor towards it;
/// * otherwise the band stands above its floor, and the floor is held while
///   the band's countdown at [`lvl::NOISE_HOLD`] runs. [`track_level_ar`] follows
///   the minimum of the log energy meanwhile; when the countdown reaches
///   zero that minimum is promoted to the floor and the search restarts from
///   the maximum, `0x7fff @ 2^5`.
///
/// The first two paths also restart the minimum, and every path but the
/// counting-down one reloads the countdown from `passthru`.
///
/// [`accumulate_weighted_diff`] then forms the band's distance (log energy
/// less floor) and accumulates its magnitude, weighted by the band energy,
/// over the low six bands, and [`noise_track_update`] folds the same
/// magnitude into a sum weighted by `gain` and the band gain envelope, and
/// into the peak over adjacent band pairs.
///
/// **Outputs.** The signed distances of each band pair are summed
/// ([`add_norm`]) and written as the newest row of [`lvl::PAIR_DIST`]; band
/// 0's own distance goes to [`lvl::BAND0_DIST`]; the mean of the sixteen log
/// energies drives the mean-level word [`lvl::MEAN_LEVEL`] through a
/// `0.602 / 0.8`
/// one-pole (whose weights do not sum to one: it settles at
/// `0.602 / 0.2` = 3.01 times its input, and 3.01 is `10·log10(2)`, so the
/// word is the mean log energy in the levels' 1/256 dB units, up to a
/// constant offset);
/// [`lvl::WEIGHTED_DIST`] receives the energy-weighted mean
/// distance, `*peak` 0.2 of the pair peak, and [`lvl::PREV_ENERGY_EXP`] the
/// input exponent for the next step's retained energies. The return value is
/// the gain-weighted
/// mean distance, in Q15 at exponent 3, rounded with saturation.
///
/// Domain: the divides inside want non-degenerate inputs — a zero `count` or a
/// zero smoothing denominator faults in [`div_norm`].
///
/// Reference routine: `0x1031e1d0`.
fn noise_floor_tracker(
    state: &mut [i16],
    new: &[i32],
    new_exp: i16,
    count: i16,
    passthru: i16,
    peak: &mut i16,
    gain: i16,
) -> u16 {
    let mut acc_m: i16 = 0;
    let mut acc_e: i16 = 0;
    let mut noise_m: i16 = 0;
    let mut noise_e: i16 = 0;
    let mut cur_m: i16 = 0;
    let mut cur_e: i16 = 0;
    let mut peak_e: i16 = 0;
    let mut dist_m: i16 = 0;
    let mut dist_e: i16 = 0;
    let mut wsum_m: i16 = 32000;
    let mut wsum_e: i16 = 10;
    let mut prev_m: i16 = 0;
    let mut prev_e: i16 = 0;

    *peak = 0;

    // Scale factor: 0x5b95 / count.
    let fv = up16(count);
    let nf = (norm_bsr_or_zero(fv) as i16) as u16;
    let mut scale_e: i16 = 0;
    let scale = div_norm(
        0x5b95_0000u32 as i32,
        0,
        high16(fv.wrapping_shl(nf as u32 & 0x1f)),
        (0xfu32.wrapping_sub(nf as u32)) as i16,
        &mut scale_e,
    ) as u16;

    let mut env = [0i16; 16];
    {
        let mut m = [0i16; 16];
        let mut e = [0i16; 16];
        m.copy_from_slice(&state[lvl::NOISE_FLOOR..lvl::NOISE_FLOOR + 16]);
        e.copy_from_slice(&state[lvl::NOISE_FLOOR_EXP..lvl::NOISE_FLOOR_EXP + 16]);
        band_gain_envelope(&m, &e, &mut env);
    }

    // Tracking step, clamped into [0x100, 0x200].
    let long_term = state[lvl::LONG_TERM];
    let step: i32 = if long_term < -0x18ff {
        0x200
    } else {
        let d = (long_term as i32).wrapping_sub(state[lvl::BACKGROUND] as i32) as i16;
        let t = (((d as i32).wrapping_mul(0x3332)) >> 16) as i16;
        if t > 0x200 {
            0x200
        } else if t <= 0x100 {
            0x100
        } else {
            t as u16 as i32
        }
    };

    let mut sum: i64 = 0;
    for band in 0..16i16 {
        let i = band as usize;
        let f2 = state[lvl::PREV_ENERGY_EXP] as u16;

        let a = new[i];
        let b = read_i32(state, lvl::PREV_ENERGY + 2 * i);
        let na = (norm_bsr_or_zero(a) as i16) as u16;
        let nb = (norm_bsr_or_zero(b) as i16) as u16;
        let mut e_sum: i16 = 0;
        let m_sum = add_norm(
            high16(a.wrapping_shl(na as u32 & 0x1f)),
            (new_exp as u16).wrapping_sub(na) as i16,
            high16(b.wrapping_shl(nb as u32 & 0x1f)),
            f2.wrapping_sub(nb) as i16,
            &mut e_sum,
        ) as u16;
        e_sum = e_sum.wrapping_sub(1);

        let mut floor_m = state[lvl::NOISE_FLOOR + i] as u16;
        let mut floor_e = state[lvl::NOISE_FLOOR_EXP + i] as u16;
        let mut min_m = state[lvl::NOISE_MIN + i] as u16;
        let mut min_e = state[lvl::NOISE_MIN_EXP + i] as u16;

        let mut d_mant: i16 = 0;
        let mut d_exp: i16 = 0;
        let mut log_e: i16 = 0;
        let log_m = log_scaled_product(
            &mut d_mant,
            &mut d_exp,
            &mut log_e,
            band,
            m_sum as i16,
            e_sum,
            scale as i16,
            scale_e,
        ) as u16 as i16;

        let mut thr_e: i16 = 0;
        let thr = add_norm(floor_m as i16, floor_e as i16, step as i16, 7, &mut thr_e) as u16;

        let hang = state[lvl::STARTUP];
        let ret: u16;
        if hang < 8 {
            let mut c = min_m as i16;
            let mut ag = min_e as i16;
            let mut v = floor_m as i16;
            let mut e = floor_e;
            ret = startup_floor_mean(
                &mut v, &mut e, &mut c, &mut ag, log_m, log_e, passthru, hang,
            ) as u16;
            floor_m = v as u16;
            floor_e = e;
            min_m = c as u16;
            min_e = ag as u16;
        } else if mant_exp_lt(log_m, log_e, thr as i16, thr_e) {
            let mut oa = min_m as i16;
            let mut ob = min_e as i16;
            let mut v = floor_m as i16;
            let mut e = floor_e;
            ret = blend_toward(
                &mut v,
                &mut e,
                &mut oa,
                &mut ob,
                log_m,
                log_e as u16,
                passthru as u16,
            );
            floor_m = v as u16;
            floor_e = e;
            min_m = oa as u16;
            min_e = ob as u16;
        } else {
            let age = state[lvl::NOISE_HOLD + i];
            if age > 0 {
                let mut m = min_m as i16;
                let mut e = min_e as i16;
                ret = track_level_ar(&mut m, &mut e, log_m, log_e, age as i32, step as i16) as u16;
                min_m = m as u16;
                min_e = e as u16;
            } else {
                // The hold has run out: promote the minimum to the floor and
                // restart the minimum search from the maximum.
                floor_m = min_m;
                floor_e = min_e;
                ret = passthru as u16;
                min_m = 0x7fff;
                min_e = 5;
            }
        }

        state[lvl::NOISE_HOLD + i] = ret as i16;
        state[lvl::NOISE_MIN + i] = min_m as i16;
        state[lvl::NOISE_MIN_EXP + i] = min_e as i16;
        state[lvl::NOISE_FLOOR + i] = floor_m as i16;
        state[lvl::NOISE_FLOOR_EXP + i] = floor_e as i16;
        write_i32(state, lvl::PREV_ENERGY + 2 * i, new[i]);

        let mut diff_m: i16 = 0;
        let mut diff_e: i16 = 0;
        accumulate_weighted_diff(
            &mut dist_m,
            &mut dist_e,
            &mut wsum_m,
            &mut wsum_e,
            &mut diff_m,
            &mut diff_e,
            floor_m as i16,
            floor_e as i16,
            log_m,
            log_e,
            m_sum as i16,
            e_sum,
            band,
        );

        noise_track_update(
            &mut acc_m,
            &mut acc_e,
            &mut noise_m,
            &mut noise_e,
            m_sum as i16,
            e_sum,
            log_m,
            log_e,
            floor_m as i16,
            floor_e as i16,
            &mut cur_m,
            &mut cur_e,
            peak,
            &mut peak_e,
            band,
            gain,
            env[i],
            state[lvl::LONG_TERM],
            state[lvl::BACKGROUND],
        );

        let dm = diff_m;
        let de = diff_e;
        if band & 1 == 0 {
            prev_m = dm;
            prev_e = de;
        } else {
            let mut e = prev_e;
            let r = add_norm(prev_m, prev_e, dm, de, &mut e);
            prev_m = r;
            prev_e = e;
            state[lvl::PAIR_DIST + i / 2] = high16(shift32(up16(r), e.wrapping_sub(7)));
        }

        if band == 0 {
            state[lvl::BAND0_DIST] = high16(shift32(up16(dm), de.wrapping_sub(5)));
        }

        sum = sum.wrapping_add(shift32(up16(log_m), log_e.wrapping_sub(7)) as i64);
    }

    // Mean-level word, a one-pole whose weights deliberately do not sum to 1:
    // 0x9a1c/2^16 = 0.602 on the frame mean, 0xcccc/2^16 = 0.8 on the retained
    // value, so it settles at about three times the mean.
    let mean = (((sum >> 4) as i32).wrapping_add(0x0700_0000) >> 16) as i16;
    state[lvl::MEAN_LEVEL] = high16(
        (mean as i32)
            .wrapping_mul(0x9a1c)
            .wrapping_add((state[lvl::MEAN_LEVEL] as i32).wrapping_mul(0xcccc)),
    );

    let mut e88: i16 = 0;
    let q = div_norm(up16(dist_m), dist_e, wsum_m, wsum_e, &mut e88);
    state[lvl::WEIGHTED_DIST] = high16(shl_sat(up16(q), e88.wrapping_sub(2)));

    let v = shl_sat((*peak as i32).wrapping_mul(0x3332), peak_e.wrapping_sub(3));
    let r = v.wrapping_add(0x8000);
    let r = if ((r ^ v) & r) < 0 {
        0x7fff_ffffi32.wrapping_add(if v < 0 { 1 } else { 0 })
    } else {
        r
    };
    *peak = high16(r);

    let (fm, fe) = if noise_e < 3 {
        (0x4000i16, 3i16)
    } else {
        (noise_m, noise_e)
    };
    let mut e80 = acc_e;
    let s = div_norm(up16(acc_m), acc_e, fm, fe, &mut e80);
    let v = shl_sat(up16(s), e80.wrapping_sub(3));
    let r = v.wrapping_add(0x8000);
    let r = if ((r ^ v) & r) < 0 {
        0x7fff_ffffi32.wrapping_add(if v < 0 { 1 } else { 0 })
    } else {
        r
    };
    state[lvl::PREV_ENERGY_EXP] = new_exp;
    (r >> 16) as u16
}

/// Fold a new observation into a block-floating-point running mean and
/// restart the running minimum that goes with it.
///
/// `*val`/`*exp` is the mean of `k` terms. `(*val · k)` is normalised and
/// [`add_norm`]-ed with the new term `(add, add_exp)`; the sum is then
/// divided by `k + 1`, so the accumulator holds the mean over `k + 1` terms.
/// `*min_m` and `*min_e` are the mantissa and exponent of the caller's running
/// minimum, reset to the maximum `0x7fff @ 2^5`.
///
/// Returns `passthru` unchanged.
///
/// Reference routine: `0x1031dbc0`.
fn startup_floor_mean(
    val: &mut i16,
    exp: &mut u16,
    min_m: &mut i16,
    min_e: &mut i16,
    add: i16,
    add_exp: i16,
    passthru: i16,
    k: i16,
) -> i16 {
    let m = (*val as i32).wrapping_mul(k as i32).wrapping_mul(2);
    let n = if m == 0 { 0u16 } else { norm_scan(m) as u16 };
    let e = (*exp as i32).wrapping_add(0xfi32.wrapping_sub(n as i32));

    let mut oe: i16 = 0;
    let r = add_norm(
        (((m as u32) << (n as u32 & 0x1f)) as i32 >> 16) as i16,
        e as i16,
        add,
        add_exp,
        &mut oe,
    );

    let m2 = ((k as i32) + 1) << 16;
    let n2 = if m2 == 0 { 0u16 } else { norm_scan(m2) as u16 };
    let mut oe2 = oe;
    let q = div_norm(
        (r as i32) << 16,
        oe,
        (((m2 as u32) << (n2 as u32 & 0x1f)) as i32 >> 16) as i16,
        (0xfi32.wrapping_sub(n2 as i32)) as i16,
        &mut oe2,
    );

    *val = q;
    *exp = oe2 as u16;
    *min_m = 0x7fff;
    *min_e = 5;
    passthru
}

/// Leaky blend of a level towards a new observation.
///
/// Normally `new = 0.8·x·2^(x_exp-3) + 0.9·old`, i.e. `0.1·x + 0.9·old`. If
/// the observation is both below the retained level *and* below
/// `-0x7000 @ 2^5` (−28), the weights switch to 0.5/0.5 at the observation's
/// own exponent, so the level drops quickly onto a very quiet input.
///
/// `0x6666`, `0x7333` and `0x4000` are Q15 0.8, 0.9 and 0.5. `*min_m` and
/// `*min_e` — the mantissa and exponent of the caller's running minimum — are
/// unconditionally reset to `0x7fff` and `5`. Returns `ret` unchanged.
///
/// Reference routine: `0x1031dcb0`.
fn blend_toward(
    val: &mut i16,
    exp: &mut u16,
    min_m: &mut i16,
    min_e: &mut i16,
    x: i16,
    x_exp: u16,
    ret: u16,
) -> u16 {
    let mut ca: i16 = 0x6666;
    let mut cb: i16 = 0x7333;
    let mut ea = x_exp.wrapping_sub(3);
    let v = *val;
    let ev = *exp;

    if mant_exp_lt(x, x_exp as i16, v, ev as i16) && mant_exp_lt(x, x_exp as i16, -0x7000, 5) {
        ca = 0x4000;
        cb = 0x4000;
        ea = x_exp;
    }

    let pa = (ca as i32).wrapping_mul(x as i32).wrapping_mul(2);
    let na = norm_bsr_or_zero(pa) as u16 as u32;
    let pb = (v as i32).wrapping_mul(cb as i32).wrapping_mul(2);
    let nb = norm_bsr_or_zero(pb) as u16 as u32;

    let mut e: i16 = 0;
    let m = add_norm(
        high16(((pa as u32) << (na & 0x1f)) as i32),
        ea.wrapping_sub(na as u16) as i16,
        high16(((pb as u32) << (nb & 0x1f)) as i32),
        ev.wrapping_sub(nb as u16) as i16,
        &mut e,
    );
    *val = m;
    *exp = e as u16;
    *min_m = 0x7fff;
    *min_e = 5;
    ret
}

/// `log2` of a scaled product, in block floating point.
///
/// Forms `a·b` (Q15×Q15, doubled), normalises it into `(*mant, *exp)` with
/// `*exp = a_exp - norm + tail`, adds the term `(0x20 - n)·2^25 @ 2^-30` — a
/// small bias that grows as `n` falls below 32 — and takes the base-2 logarithm
/// of the sum. The logarithm is renormalised and returned as a 16-bit mantissa
/// with its exponent in `*exp2`.
///
/// A sum that cancels to zero returns `0xffff8000` (i.e. −1.0 in Q15, sign
/// extended) with `*exp2 = 15`.
///
/// Reference routine: `0x1031d3f0`.
fn log_scaled_product(
    mant: &mut i16,
    exp: &mut i16,
    exp2: &mut i16,
    n: i16,
    a: i16,
    a_exp: i16,
    b: i16,
    tail: i16,
) -> u32 {
    let p = (a as i32).wrapping_mul(b as i32).wrapping_mul(2);
    let s = if p == 0 { 0i16 } else { norm_bsr(p) as i16 };
    *exp = a_exp.wrapping_sub(s).wrapping_add(tail);
    *mant = high16(((p as u32) << (s as u32 & 0x1f)) as i32);

    let q = (0x20i32 - n as i32).wrapping_shl(0x19);
    let nq = norm_bsr_or_zero(q) as u16 as u32;
    let m = add_norm(
        *mant,
        *exp,
        high16(((q as u32) << (nq & 0x1f)) as i32),
        (-0x1ei32 - nq as i32) as i16,
        exp2,
    );
    if m == 0 {
        *exp2 = 0xf;
        return 0xffff_8000;
    }
    let l = log2_q(m, *exp2);
    let sl = if l == 0 { 0i16 } else { norm_bsr(l) as i16 };
    *exp2 = 0xfi16.wrapping_sub(sl);
    high16(((l as u32) << (sl as u32 & 0x1f)) as i32) as u16 as u32
}

/// Derive the 16-band spectral gain envelope.
///
/// Two passes over the 16 `(mantissa, exponent)` band noise floors. The first
/// accumulates them in 64 bits at a common Q, keeping bits 20.. of the sum as
/// a mean level (floored at `-0x5a00`); the second forms, per band, a ramp
/// starting at `mean + 0x2800` and falling by `0x266.6` per band, minus the
/// band's own level, clamped into `[0x400, 0x2800]`.
///
/// The band level enters *negated*, so the shape is `ramp - level`, not
/// `ramp + level`. Finally the whole envelope is normalised so the 16 values
/// sum to a constant, by scaling with `0x3ffffff / (sum >> 4) / 2`.
///
/// Reference routine: `0x1031d4f0`.
fn band_gain_envelope(mant: &[i16], exp: &[i16], out: &mut [i16]) {
    let mut acc: i64 = 0;
    for (&m, &e) in mant[..16].iter().zip(&exp[..16]) {
        let v = shift32((m as i32) << 16, e.wrapping_sub(5));
        acc = acc.wrapping_add(v as i64);
    }
    let t = ((((acc as u64) >> 4) as u32) as i32) >> 16;
    let mean = if (t as i16) < -0x5a00 {
        -0x5a00i32
    } else {
        (t as i16) as i32
    };

    let mut ramp = (mean.wrapping_add(0x2800) as u32).wrapping_shl(16) as i32;
    let mut total = 0i32;
    for ((o, &m), &e) in out[..16].iter_mut().zip(&mant[..16]).zip(&exp[..16]) {
        let x = ((m.wrapping_neg() as i32) << 16) as i64;
        let s = e.wrapping_sub(5) as i32;
        let sv = if s < 0 {
            sar64(x, (-s) as u32 as u8)
        } else {
            shl64(x, s as u32 as u8)
        } as i32;
        let mut v = high16(sv.wrapping_add(ramp));
        v = v.clamp(0x400, 0x2800);
        ramp = ramp.wrapping_sub(0x266_6000);
        *o = v;
        total = total.wrapping_add(v as i32);
    }
    let g = div32_half(0x3ff_ffff, (total >> 4) as i16) as i16;
    for o in &mut out[..16] {
        *o = high16((*o as i32).wrapping_mul(g as i32).wrapping_mul(2));
    }
}

/// Fold one band into the tracker's weighted distance sums and its peak.
///
/// `(c_m, c_e)` is the band energy, `(d_m, d_e)` its log energy and
/// `(e_m, e_e)` its floor; `sel` is the band index, `g1` the frame gain and
/// `g2` the band's envelope gain.
///
/// With `d_m == 0` nothing is measured: the pending level in `(cur_m, cur_e)`
/// is promoted to the peak in `(max_m, max_e)` if it is larger, and cleared.
/// Otherwise:
///
/// * a weight is built from `sel` (`1 - sel/32`, times `g1`), and
///   `(c_m, c_e) / (that + (c_m, c_e))` gives a normalised step, scaled by
///   `g2`;
/// * that step accumulates into `(b_m, b_e)`, and the step times the
///   magnitude of `(e) - (d)` accumulates into `(a_m, a_e)`;
/// * the band's level is that magnitude, halved for `sel == 0` or scaled by
///   0.75 for `sel == 1` when `lvl - ref_lvl > 0x800` or `lvl < -0x1900`;
/// * the peak is raised to the sum of this band's level and the previous
///   band's (the pending level) if that is larger, and this band's level
///   becomes the pending one.
///
/// Domain: the smoothing denominator must be non-zero, i.e.
/// `add_norm(c_m, c_e, …) != 0`.
///
/// Reference routine: `0x1031dde0`.
fn noise_track_update(
    a_m: &mut i16,
    a_e: &mut i16,
    b_m: &mut i16,
    b_e: &mut i16,
    c_m: i16,
    c_e: i16,
    d_m: i16,
    d_e: i16,
    e_m: i16,
    e_e: i16,
    cur_m: &mut i16,
    cur_e: &mut i16,
    max_m: &mut i16,
    max_e: &mut i16,
    sel: i16,
    g1: i16,
    g2: i16,
    lvl: i16,
    ref_lvl: i16,
) {
    if d_m == 0 {
        let mut ex = 0i16;
        let s = sub_norm(*max_m, *max_e, *cur_m, *cur_e, &mut ex);
        if s > 0 {
            *max_m = *cur_m;
            *max_e = *cur_e;
        }
        *cur_m = 0;
        *cur_e = 0;
        return;
    }

    let t = ((sel as i32) << 16) >> 5;
    let t = if t == i32::MIN { i32::MAX } else { -t };
    let w = (high16(t.wrapping_add(0x10000).wrapping_mul(0x4000)) as i32)
        .wrapping_mul(g1 as i32)
        .wrapping_mul(2);
    let nw = norm_scan_or_zero(w) as u16 as u32;
    let mut e8 = 0i16;
    let den = add_norm(
        c_m,
        c_e,
        high16(((w as u32) << (nw & 0x1f)) as i32),
        ((-0x13i32) - nw as i32) as i16,
        &mut e8,
    );
    let mut p7 = 0i16;
    let q = div_norm((c_m as i32) << 16, c_e, den, e8, &mut p7);
    p7 = p7.wrapping_add(5);
    let step = high16((q as i32).wrapping_mul(g2 as i32).wrapping_mul(2));

    let bm = *b_m;
    let be = *b_e;
    let r = add_norm(bm, be, step, p7, b_e);
    *b_m = r;

    let mut lc = 0i16;
    let sn = sub_norm(d_m, d_e, e_m, e_e, &mut lc);
    let mag: i16 = if sn < 0 {
        if sn == i16::MIN {
            0x7fff
        } else {
            sn.wrapping_neg()
        }
    } else {
        sn
    };
    let iv = mag as i32;

    let prod = (step as i32).wrapping_mul(iv).wrapping_mul(2);
    let sh = if prod == 0 {
        0i16
    } else {
        norm_scan(prod) as i16
    };
    p7 = p7.wrapping_add(lc.wrapping_sub(sh));
    let am = *a_m;
    let ae = *a_e;
    let r = add_norm(
        am,
        ae,
        high16(((prod as u32) << (sh as u32 & 0x1f)) as i32),
        p7,
        a_e,
    );
    *a_m = r;

    let saved_e = lc;
    let mut out_m = mag;
    if ((lvl as i32) - (ref_lvl as i32) > 0x800) || (lvl < -0x1900) {
        if sel == 0 {
            out_m = ((iv << 15) >> 16) as i16;
        } else if sel == 1 {
            out_m = high16(iv.wrapping_mul(0xc000));
        }
    }

    let mut e8b = 0i16;
    let nm = add_norm(*cur_m, *cur_e, out_m, lc, &mut e8b);
    let mut diff_e = 0i16;
    let s = sub_norm(*max_m, *max_e, nm, e8b, &mut diff_e);
    if s > 0 {
        *max_m = nm;
        *max_e = e8b;
    }
    *cur_m = out_m;
    *cur_e = saved_e;
}

/// Form one band's difference `b - a` and accumulate its weighted magnitude.
///
/// The signed difference `(b) - (a)` is reported through `out_m`/`out_e`. Its
/// magnitude is found by running [`sub_norm`] both ways round and keeping
/// whichever result is non-negative. For the first six bands (`idx < 6`) the
/// magnitude is multiplied by the band weight `(w_m, w_e)`, renormalised, and
/// added into the running accumulator `(acc_m, acc_e)`, while the weight
/// itself is added into `(wsum_m, wsum_e)` — so the caller ends up with a
/// weighted mean.
///
/// Reference routine: `0x1031d970`.
fn accumulate_weighted_diff(
    acc_m: &mut i16,
    acc_e: &mut i16,
    wsum_m: &mut i16,
    wsum_e: &mut i16,
    out_m: &mut i16,
    out_e: &mut i16,
    a_m: i16,
    a_e: i16,
    b_m: i16,
    b_e: i16,
    w_m: i16,
    w_e: i16,
    idx: i16,
) {
    let mut e1: i16 = 0;
    let r1 = sub_norm(a_m, a_e, b_m, b_e, &mut e1);
    *out_m = r1;
    *out_e = e1;
    let mut e2: i16 = 0;
    let r2 = sub_norm(b_m, b_e, a_m, a_e, &mut e2);
    let (mant, exp) = if r1 < 0 { (r2, e2) } else { (r1, e1) };

    if idx < 6 {
        let p = (mant as i32).wrapping_mul(w_m as i32).wrapping_mul(2);
        let nrm = if p == 0 { 0u16 } else { norm_scan(p) as u16 };
        let ne = (exp as u16).wrapping_sub(nrm).wrapping_add(w_e as u16) as i16;
        let m = ((p.wrapping_shl(nrm as u32 & 0x1f)) >> 16) as i16;

        let (am, ae) = (*acc_m, *acc_e);
        *acc_m = add_norm(am, ae, m, ne, acc_e);
        let (sm, se) = (*wsum_m, *wsum_e);
        *wsum_m = add_norm(sm, se, w_m, w_e, wsum_e);
    }
}

/// Follow the minimum of a block-floating-point level.
///
/// `(*mant, *exp)` is the tracked minimum, `new@new_exp` the frame's value
/// and `thr@7` the tracking step. Three regimes:
///
/// - `new` more than 2.0 below the minimum (below the [`sub_norm`] of
///   `0x4000@2` from it): the minimum jumps straight to `new`.
/// - otherwise, `new` below `minimum + thr@7`: the minimum moves to
///   `0.9·minimum + 0.1·new` (`0xcccc` is 0.8 and the extra `-3` on its
///   exponent makes it 0.1).
/// - otherwise: the minimum is left alone.
///
/// `0xe666` and `0xcccc` are *unsigned* Q16 fractions (0.9, 0.8), not negative
/// Q15 values. Returns `hold - 1`, the caller's countdown.
///
/// Reference routine: `0x1031da80`.
fn track_level_ar(
    mant: &mut i16,
    exp: &mut i16,
    new: i16,
    new_exp: i16,
    hold: i32,
    thr: i16,
) -> i32 {
    let m = *mant;
    let mut e = *exp;

    let mut e_lo: i16 = 0;
    let lo = sub_norm(0x4000, 2, m, e, &mut e_lo);
    let mut e_hi: i16 = 0;
    let hi = add_norm(thr, 7, m, e, &mut e_hi);

    let (out_m, out_e) = if !mant_exp_lt(new, new_exp, lo, e_lo) {
        let mut r = m;
        if mant_exp_lt(new, new_exp, hi, e_hi) {
            let a = (m as i32).wrapping_mul(0xe666u32 as i32);
            let na = norm_bsr_or_zero(a) as u16;
            let ea = e.wrapping_sub(na as i16);
            let ma = high16(a.wrapping_shl(na as u32 & 0x1f));

            let b = (new as i32).wrapping_mul(0xccccu32 as i32);
            let nb = norm_bsr_or_zero(b) as u16;
            let eb = new_exp.wrapping_sub(nb as i16).wrapping_sub(3);

            r = add_norm(ma, ea, high16(b.wrapping_shl(nb as u32 & 0x1f)), eb, &mut e);
        }
        (r, e)
    } else {
        (new, new_exp)
    };

    *mant = out_m;
    *exp = out_e;
    hold.wrapping_sub(1)
}
