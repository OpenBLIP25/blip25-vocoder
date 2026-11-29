//! The encoder's voicing analysis: the eight-band voicing measure and
//! decision, the band energies they are computed from, and the per-frame
//! band voicing levels.

use crate::engine::bfp::{
    add_norm, div_norm, mant_exp_gt, mant_exp_lt, norm_sum64, one_minus_ratio,
};
use crate::engine::encode::pitch::{hist, pick_pitch_by_band_ratio, pitch_track_frame};
use crate::engine::encode::state::{sp, SPEC_ROW_WORDS};
use crate::engine::fixed::{
    acc64, high16, mul_q15, norm64, norm64_align, norm_bsr, norm_bsr_or_zero, popcount_low,
    read_i32, sar64, shift32, shift64_signed, shl64, shl_sat, up16,
};
use crate::engine::math::pow2_scaled;
use crate::engine::vector::{align_block_exp, align_to_max_exp, snap32};

/// Byte `+0x614` of the spectral state window — the seven-word
/// pitch-continuity tracker (`S+0x62c`).
const SP_PITCH_TRK: usize = 0x614 / 2;

/// Byte `+0x91a` of the spectral state window — this frame's band-voicing
/// bitmap (`S+0x932`), band 0 in bit 7. It heads a three-deep history.
const SP_VOICED: usize = 0x91a / 2;

/// Byte `+0x91c` of the spectral state window — the previous frame's
/// band-voicing bitmap.
const SP_VOICED_PREV: usize = 0x91c / 2;

/// Byte `+0x91e` of the spectral state window — the band-voicing bitmap of
/// two frames back.
const SP_VOICED_OLDEST: usize = 0x91e / 2;

/// Word offsets inside the band voicing working block (`sp::BANDS`,
/// `S+0x64e`). It holds three histories of five half-frame slots each; slot 0
/// is the current frame, 1 the mid-frame and 2 the previous frame, as in
/// [`hist`].
mod vb {
    /// Bands, and so words, in one slot of the measures or of the energies.
    pub const ROW: usize = 8;
    /// Slots in each history.
    pub const SLOTS: usize = 5;
    /// Byte `+0x00` — the band voicing measures (Q15, small means voiced),
    /// eight per slot. This is the current frame's row.
    pub const MEASURE: usize = 0;
    /// Byte `+0x10` — the mid-frame voicing measures.
    pub const MEASURE_MID: usize = 0x10 / 2;
    /// Byte `+0x20` — the previous frame's voicing measures.
    pub const MEASURE_PREV: usize = 0x20 / 2;
    /// Byte `+0x50` — the band energy mantissas (`sp::LVL`), eight per slot.
    /// This is the current frame's row.
    pub const ENERGY: usize = 0x50 / 2;
    /// Byte `+0x60` — the mid-frame band energies.
    pub const ENERGY_MID: usize = 0x60 / 2;
    /// Byte `+0x70` — the previous frame's band energies.
    pub const ENERGY_PREV: usize = 0x70 / 2;
    /// Byte `+0xa0` — the block exponent of each slot's energies
    /// (`sp::LVL_EXP`), one word per slot. This is the current frame's.
    pub const ENERGY_EXP: usize = 0xa0 / 2;
    /// Byte `+0xa2` — the block exponent of the mid-frame energies.
    pub const ENERGY_EXP_MID: usize = 0xa2 / 2;
    /// Byte `+0xa4` — the block exponent of the previous frame's energies.
    pub const ENERGY_EXP_PREV: usize = 0xa4 / 2;
}

/// Word offsets inside the spectral-envelope tracker window (`sp::TRK`,
/// `S+0x6f8`).
mod env {
    /// Byte `+0x18` — the band match scores (`S_BAND_MATCH`): three rows of
    /// eight, newest first.
    pub const SCORES: usize = 0x18 / 2;
    /// Byte `+0x48` — the block exponent of each row of scores
    /// (`S_BAND_MATCH_EXP`).
    pub const SCORE_EXP: usize = 0x48 / 2;
}

/// Word offsets inside the level and noise tracker window (`S_TRACKERS`,
/// `S+0x938`).
mod trackers {
    /// Byte `+0x44` — the classification history (`S_ACTIVE_MASK`): one
    /// activity bit per half-frame, the newest in bit 0.
    pub const ACTIVE_MASK: usize = 0x44 / 2;
    /// Byte `+0x48` — the long-term level.
    pub const LEVEL: usize = 0x48 / 2;
    /// Byte `+0x52` — the sixteen band noise-floor mantissas.
    pub const FLOOR: usize = 0x52 / 2;
    /// Byte `+0x72` — the sixteen band noise-floor exponents.
    pub const FLOOR_EXP: usize = 0x72 / 2;
    /// Byte `+0xfa` — the classified level of two steps back: the third word
    /// of the six-deep history at `+0xf6`.
    pub const CLASS_LEVEL_2: usize = 0xfa / 2;
    /// Byte `+0x122` — the oldest of three eight-word rows of band-pair
    /// distances above the noise floor.
    pub const DIST_OLDEST: usize = 0x122 / 2;
    /// Byte `+0x13a` — the mean-level word.
    pub const MEAN_LEVEL: usize = 0x13a / 2;
    /// Byte `+0x13c` — mantissa of the tracked wideband energy.
    pub const WIDE: usize = 0x13c / 2;
    /// Byte `+0x13e` — exponent of the tracked wideband energy.
    pub const WIDE_EXP: usize = 0x13e / 2;
    /// Byte `+0x150` — mantissas of the tracked energies of the upper eight
    /// sub-bands.
    pub const HIGH: usize = 0x150 / 2;
    /// Byte `+0x170` — exponents of the tracked energies of the upper eight
    /// sub-bands.
    pub const HIGH_EXP: usize = 0x170 / 2;
    /// Byte `+0x180` — the high-band activity flag (`S_HIGH_BAND_ACTIVE`).
    pub const HIGH_ACTIVE: usize = 0x180 / 2;
    /// Byte `+0x182` — a shift register of per-frame high-band votes, the
    /// newest in bit 0.
    pub const HIGH_VOTES: usize = 0x182 / 2;
}

/// Run one frame of pitch tracking and the band voicing decision, then
/// condition the low voicing bands on the frame's noise picture.
///
/// `st` is the spectral state window. Four regions of it are used here:
///
/// | offset | byte | contents |
/// |---|---|---|
/// | [`SP_PITCH_TRK`] | `0x614` | pitch-continuity tracker state (7 words) |
/// | [`sp::MID`] | `0x622` | pitch history and its voicing ratios (10 words, [`hist`]) |
/// | [`sp::BANDS`] | `0x636` | per-band voicing measures and their histories ([`vb`]) |
/// | [`SP_VOICED`] | `0x91a` | three-deep history of the voicing bitmap |
///
/// `aux` is the level/noise tracker block ([`trackers`] names the words read
/// here), `energy` the 129-bin power
/// spectrum at block exponent `energy_exp`, and `spec`/`band_exp` the eight
/// 32-word band-energy blocks and their exponents.
///
/// Order of business:
///
/// 1. [`pitch_track_frame`] finds the fundamental from `corr` and `energy`,
///    guarding against octave errors, and publishes the mid-frame
///    pitch/voicing pair. Its `first` input is the *previous* frame's voicing
///    bitmap, read before the history is shifted. It always clears `*flag`,
///    so the flag-dependent paths below see zero; they are kept as the
///    reference has them.
/// 2. The bitmap history shifts one frame older and
///    [`band_voicing_decision`] produces this frame's bitmap from the
///    band-energy vector, landing in [`SP_VOICED`].
/// 3. **Pitch halving.** A pitch above `0x3759` is halved outright. The word
///    at [`hist::PITCH`] is the pitch the tracker just wrote, so this is a
///    hard octave clamp applied after tracking, not during it.
/// 4. If the pitch is above `0x1000` *or* the flag is set, [`voicing_measure`]
///    re-scores the eight voicing bands at that spacing, and a set flag
///    additionally floors band 7's measure at `0x1999` (0.2).
/// 5. [`subband_energy_update`] folds the frame's energy into the upper-band
///    energy trackers and the high-band activity flag held in `aux`.
///
/// **Conditioning.** `n` is the number of voiced bands in the current and the
/// two-frames-ago bitmaps together ([`popcount_low`] over the low 8 bits of
/// each), forced to 0 when bits 2..4 of the tracker's classification history
/// [`trackers::ACTIVE_MASK`] are all clear. Both branches below share a
/// low-band noise test: band 0's tracked floor ([`trackers::FLOOR`] at
/// exponent [`trackers::FLOOR_EXP`]) must exceed both `0.332·level - bias` at
/// exponent 7, where `level` is the tracker's long-term level
/// [`trackers::LEVEL`] and `0x550a` the 0.332, and band 2's tracked floor.
///
/// * **Voiced branch** — taken when the current or the previous voicing ratio
///   ([`hist::RATIO`], [`hist::RATIO_PREV`]; small means voiced) is at or
///   below `0x2000` and `n >= 4`. If the noise test holds with a bias of
///   `0x0b00` and band 1's measure is below `0x199a`, band 0's measure is
///   multiplied by band 1's and then by `0xa000` with a saturating `<< 3` —
///   a net `×5` with saturation, since `0xa000 · 8 / 2^16 = 5`. `0xa000` is
///   an **unsigned** Q16 immediate; reading it as a negative `i16` inverts
///   the sign of the result.
///
/// * **Noise-floor branch** — taken otherwise. [`boost_three_band_gains`]
///   scales up the measures of the three lowest bands. Then, if the noise
///   test holds with a bias of `0x0d00`, the tracker's classified level of
///   two steps back, [`trackers::CLASS_LEVEL_2`], is below `0x1c00`, both
///   bitmaps have their low seven bits clear, and the long-term level exceeds
///   the mean-level word [`trackers::MEAN_LEVEL`] by more than `0x1600`, band
///   0's measure is floored at `0x1c29` — just above the 0.2 at which a band
///   counts as voiced.
///
/// Reference routine: `0x1030eaa0`.
pub(crate) fn pitch_voicing_frame(
    st: &mut [i16],
    corr: &[i16],
    spec: &[i16],
    band_exp: &[i16],
    aux: &mut [i16],
    energy: &[i32],
    energy_exp: i16,
    flag: &mut i16,
) {
    // The frame's pitch, its voicing ratio and the previous frame's, and the
    // newest slot's eight band voicing measures.
    const PITCH: usize = sp::MID + hist::PITCH;
    const RATIO: usize = sp::MID + hist::RATIO;
    const RATIO_PREV: usize = sp::MID + hist::RATIO_PREV;
    const MEASURE: usize = sp::BANDS + vb::MEASURE;

    let first = st[SP_VOICED];

    let v = {
        let (a, b) = st.split_at_mut(sp::MID);
        pitch_track_frame(&mut a[SP_PITCH_TRK..], b, corr, energy, first, flag)
    };

    st[SP_VOICED_OLDEST] = st[SP_VOICED_PREV];
    st[SP_VOICED_PREV] = st[SP_VOICED];
    st[SP_VOICED] = band_voicing_decision(&mut st[sp::BANDS..], v as u16 as i16, spec, band_exp);

    if st[PITCH] > 0x3759 {
        st[PITCH] >>= 1;
    }
    if st[PITCH] > 0x1000 || *flag != 0 {
        let step = st[PITCH];
        voicing_measure(&mut st[MEASURE..], step, energy);
        if *flag != 0 && st[MEASURE + 7] < 0x1999 {
            st[MEASURE + 7] = 0x1999;
        }
    }

    subband_energy_update(energy, energy_exp, st, aux, *flag);

    // Voiced-band count over two bitmaps, zeroed when bits 2..4 of the
    // classification history are clear.
    let mut n = (popcount_low(st[SP_VOICED_OLDEST] as i32 as u32, 8) as i16)
        .wrapping_add(popcount_low(st[SP_VOICED] as i32 as u32, 8) as i16);
    if aux[trackers::ACTIVE_MASK] as u16 & 0x1c == 0 {
        n = 0;
    }

    // The tracked noise floors of bands 0 and 2, as (mantissa, exponent).
    let floor0 = (aux[trackers::FLOOR], aux[trackers::FLOOR_EXP]);
    let floor2 = (aux[trackers::FLOOR + 2], aux[trackers::FLOOR_EXP + 2]);

    let voiced = st[RATIO] <= 0x2000 || st[RATIO_PREV] <= 0x2000;
    if voiced && n >= 4 {
        // -- voiced branch --------------------------------------------------
        let level = ((aux[trackers::LEVEL] as i32)
            .wrapping_mul(0x550a)
            .wrapping_sub(0x0b00_0000)
            >> 16) as i16;
        if mant_exp_lt(level, 7, floor0.0, floor0.1)
            && mant_exp_lt(floor2.0, floor2.1, floor0.0, floor0.1)
            && st[MEASURE + 1] < 0x199a
        {
            let t = ((st[MEASURE] as i32)
                .wrapping_mul(st[MEASURE + 1] as i32)
                .wrapping_mul(2)
                >> 16) as i16;
            // 0xa000 is unsigned Q16: 40960, not -24576.
            st[MEASURE] = (shl_sat((t as i32).wrapping_mul(0xa000), 3) >> 16) as i16;
        }
    } else {
        // -- noise-floor branch ----------------------------------------------
        boost_three_band_gains(
            &mut st[MEASURE..],
            &aux[trackers::DIST_OLDEST..],
            &aux[trackers::FLOOR..],
            &aux[trackers::FLOOR_EXP..],
            n,
        );

        let l = ((aux[trackers::LEVEL] as i32)
            .wrapping_mul(0x550a)
            .wrapping_sub(0x0d00_0000)
            >> 16) as i16;
        if mant_exp_lt(l, 7, floor0.0, floor0.1)
            && aux[trackers::CLASS_LEVEL_2] < 0x1c00
            && mant_exp_lt(floor2.0, floor2.1, floor0.0, floor0.1)
            && (st[SP_VOICED] as u16) as u8 & 0x7f == 0
            && (st[SP_VOICED_OLDEST] as u16) as u8 & 0x7f == 0
            && (aux[trackers::LEVEL] as i32).wrapping_sub(aux[trackers::MEAN_LEVEL] as i32) > 0x1600
            && st[MEASURE] < 0x1c29
        {
            st[MEASURE] = 0x1c29;
        }
    }
}

/// Re-score the eight voicing bands at harmonic spacing `step` from the
/// power spectrum.
///
/// Two integrations of the same spectrum are performed with the same
/// harmonic spacing but different band widths:
///
/// - [`band_energy`] integrates over the **full** harmonic band
///   `[(k - 0.5)·w0, (k + 0.5)·w0]` — the total energy attributable to harmonic
///   *k*. It also determines how many harmonics fit below bin 128 and returns
///   that count.
/// - [`band_energy_sum`] integrates over the **central half**
///   `[(k - 0.25)·w0, (k + 0.25)·w0]` — the energy that a single clean harmonic
///   would account for.
///
/// Each set is then brought to a common block exponent with
/// [`align_to_max_exp`], and [`band_voicing_measure`] groups the harmonics
/// into eight voicing bands and forms `1 - Σ(half-band) / Σ(full band)` per
/// group. That ratio is the fraction of each band's energy lying *away* from
/// the harmonic peak: near zero for a clean periodic band, large for a noisy
/// one. It is minimised into `measure`, so repeated calls keep the strongest
/// voicing evidence.
///
/// The grouping indexes both energy arrays from one element before the first
/// harmonic, so each is 56 words with a zero in front and the integrators
/// fill from index 1.
///
/// `measure` is 8 words and must be pre-loaded by the caller (the minimum is
/// taken against whatever is already there). `step` is the fundamental in units
/// of 1/1024 of an FFT bin, and `spec` is the 129-bin power spectrum.
///
/// Domain: `step` must be strictly positive, and large enough that no more
/// than 55 harmonics fit below bin 128, which holds from `step = 2311` up.
/// The caller's `step > 0x1000` gate leaves at most 31.
///
/// Reference routine: `0x1031c820`.
fn voicing_measure(measure: &mut [i16], step: i16, spec: &[i32]) {
    // 56 words with index 0 the planted zero; the integrators fill 1..
    let mut full = [0i32; 56];
    let mut half = [0i32; 56];
    let mut exps = [0i16; 55];

    let n = band_energy(&mut full[1..], &mut exps, step, spec);
    let mut sbuf = [0i32; 55];
    let src = snap32(&mut sbuf, &full[1..]);
    let exp_full = align_to_max_exp(&mut full[1..], src, &exps, n as u16) as u16 as i32;

    band_energy_sum(&mut half[1..], &mut exps, step, n as u16, spec);
    let src = snap32(&mut sbuf, &half[1..]);
    let exp_half = align_to_max_exp(&mut half[1..], src, &exps, n as u16) as u16 as i16;

    band_voicing_measure(measure, &full, exp_full, &half, exp_half, step, n as u16);
}

/// Accumulate the eight-band voicing measure `1 - Σcentre / Σfull`.
///
/// `full` and `centre` are the per-harmonic energies of the whole harmonic
/// band and of its central half, at block exponents `full_exp` and
/// `centre_exp`, each with a zero word in front of the first harmonic. The
/// index range `0 ..= max_idx` is split into eight groups by a running Q16
/// edge whose increment is `2 · 2^29 / spacing` brought to Q16, i.e. an
/// eighth of the harmonics that fit. Group *k* (from 1) ends at index
/// `round(k · inc)` clamped to `max_idx`. The first group starts at index 0
/// and each later one at `round((k - 1.5) · inc)`, so the groups reach half
/// an increment back into their predecessors and a harmonic near a boundary
/// contributes to both neighbours.
///
/// Both `centre` and `full` are summed over the group in 64 bits and
/// normalised
/// with [`norm64`] and a 64-bit shift, and [`one_minus_ratio`] forms the Q15
/// result, floored at zero. The result is **minimised** into `measure[k]`, so
/// a caller sweeping several analysis windows keeps the most-voiced evidence
/// for each band.
///
/// Domain: `spacing != 0` (a zero divisor faults inside `div_norm`), and both
/// arrays must extend to `max_idx`.
///
/// Reference routine: `0x1031c660`.
fn band_voicing_measure(
    measure: &mut [i16],
    full: &[i32],
    full_exp: i32,
    centre: &[i32],
    centre_exp: i16,
    spacing: i16,
    max_idx: u16,
) {
    let mut e: i16 = 0;
    let m = div_norm(0x2000_0000, -3, spacing, -3, &mut e);
    let half = shift32((m as i32) << 16, e.wrapping_sub(0xf));
    let inc = half.wrapping_mul(2);

    let mut start: u16 = 0;
    let mut edge: i32 = 0;

    for slot in measure.iter_mut().take(8) {
        edge = edge.wrapping_add(inc);
        let rounded = (edge.wrapping_add(0x8000) >> 16) as i16;
        let stop = if rounded > max_idx as i16 {
            max_idx as u32
        } else {
            rounded as u16 as u32
        };
        let span = stop.wrapping_sub(start as u32) as u16;
        // The group start is sign-extended from 16 bits before it is used as
        // an index, as in the reference.
        let base = (start as i16) as usize;

        let num = accumulate(centre, base, span);
        let n1 = norm64(num as u32, (num >> 32) as u32) as i16;
        let s1 = if n1 >= 0 {
            shl64(num, n1 as u8)
        } else {
            sar64(num, n1.wrapping_neg() as u8)
        };
        let num_m = ((s1 as i32) >> 16) as i16;
        let num_e = (centre_exp as i32).wrapping_sub(n1 as u16 as i32) as u16 as i16;

        let den = accumulate(full, base, span);
        let n2 = norm64(den as u32, (den >> 32) as u32) as i16;
        let s2 = if n2 >= 0 {
            shl64(den, n2 as u8)
        } else {
            sar64(den, n2.wrapping_neg() as u8)
        };
        let den_m = ((s2 as i32) >> 16) as i16;
        let den_e = (full_exp.wrapping_sub(n2 as u16 as i32)) as i16;

        let v = one_minus_ratio(num_m, num_e, den_m, den_e) as i16;
        if v < *slot {
            *slot = v;
        }

        start = (edge.wrapping_sub(half).wrapping_add(0x8000) >> 16) as u16;
    }
}

/// The 64-bit accumulation loop inside [`band_voicing_measure`]: `span + 1` words starting
/// at `base`, skipped entirely when `span` is negative as an `i16`.
fn accumulate(v: &[i32], base: usize, span: u16) -> i64 {
    if (span as i16) < 0 {
        return 0;
    }
    v[base..=base + span as usize]
        .iter()
        .fold(0i64, |acc, &w| acc.wrapping_add(w as i64))
}

/// Integrate the power spectrum over each whole harmonic band.
///
/// `step` is the fundamental in units of `1/1024` of a bin (`inc = step · 64`
/// as a Q16 bin position). Successive harmonic band edges are the running
/// positions `a`, `a+inc`, `a+2·inc`, …, starting half a spacing (plus half a
/// bin of rounding) up; for each band the whole bins strictly inside it are
/// summed in 64 bits and the two partial bins at the edges are added with a
/// Q15 fractional weight — the low edge's contribution is *subtracted* from
/// its bin (`v − v·frac`) and the high edge's is added.
///
/// Each band sum is normalised by [`norm64`]; the low word of the normalised
/// value goes to `mags[k]` and the *negated* shift to `exps[k]`. Bands are
/// produced until the upper edge reaches bin 128, and the count is returned.
///
/// `step` must be strictly positive, otherwise the edge never reaches bin 128
/// and the loop does not terminate.
///
/// Reference routine: `0x103201d0`.
fn band_energy(mags: &mut [i32], exps: &mut [i16], step: i16, spec: &[i32]) -> i16 {
    let inc = ((step as i32) << 9) >> 3;
    let mut a = (((step as i32) << 9) >> 4).wrapping_add(0x8000);
    let mut b = a.wrapping_add(inc);
    let mut k: i16 = 0;

    while ((b >> 16) as i16) < 0x80 {
        let i0 = ((a as u32) >> 16) as u16 as i16;
        let i1 = ((b as u32) >> 16) as u16;
        let cnt = i1.wrapping_sub(i0 as u16) as i16;

        // Low edge: remove the fraction of the bin that lies below the band.
        let f0 = ((a as u32 & 0xffff) >> 1) as i32;
        let v = spec[i0 as usize];
        let p = (((v as u32 & 0xffff) as i32).wrapping_mul(f0) >> 15)
            .wrapping_add(((v >> 16) as i16 as i32).wrapping_mul(f0).wrapping_mul(2));
        let p = if p == i32::MIN {
            i32::MAX
        } else {
            p.wrapping_neg()
        };
        let mut acc = v.wrapping_add(p) as i64;

        // High edge: add the fraction of the last bin that lies inside it.
        let f1 = (((b as u32) >> 1) & 0x7fff) as i32;
        let v2 = spec[(i0 as usize).wrapping_add(cnt as u16 as usize)];
        let q = (((v2 as u32 & 0xffff) as i32).wrapping_mul(f1) >> 15)
            .wrapping_add(((v2 >> 16) as i16 as i32).wrapping_mul(f1).wrapping_mul(2));
        acc = acc.wrapping_add(q as i64);

        // The whole bins between the two edges.
        if cnt > 1 {
            for &bin in &spec[i0 as usize + 1..i0 as usize + cnt as usize] {
                acc = acc.wrapping_add(bin as i64);
            }
        }

        let s = norm64(acc as u32, (acc >> 32) as u32) as i16;
        let sh = shift64_signed(acc, s);
        exps[k as usize] = s.wrapping_neg();
        mags[k as usize] = sh as i32;
        k = k.wrapping_add(1);

        a = b;
        b = b.wrapping_add(inc);
    }
    k
}

/// Integrate the power spectrum over the central half of each harmonic band.
///
/// `step` is the fundamental in units of `1/1024` of a bin, as for
/// [`band_energy`]. Band `k` of the `n` requested runs from `(k + 0.75)·w0`
/// to `(k + 1.25)·w0` (plus half a bin of rounding): the middle half of the
/// band that [`band_energy`] sums in full. The two partial bins at the ends
/// are weighted by their fractional coverage with [`mul_q15`] (`v − v·frac`
/// for the leading bin, `v·frac` for the trailing one), and the whole bins
/// between them are added at full weight into the same 64-bit accumulator.
/// Each band's total is normalised into `out[k]` with `exps[k] = -shift`.
///
/// The upper edge's bin index is clamped to `0x7f`, so the last band never
/// runs off the 129-bin spectrum. Once it is clamped the span can come out
/// negative, and the trailing bin is then read *behind* the leading one, as
/// in the reference.
///
/// Domain: `step > 0` — a negative spacing walks the index backwards out of the
/// table.
///
/// Reference routine: `0x10320390`.
fn band_energy_sum(out: &mut [i32], exps: &mut [i16], step: i16, n: u16, table: &[i32]) {
    if (n as i16) <= 0 {
        return;
    }
    let inc = ((step as i32) << 9) >> 4;
    let mut cur = ((((step as i32) << 9) >> 5).wrapping_add(0x8000)) as u32;

    let n = n as usize;
    for (mag, exp) in out[..n].iter_mut().zip(&mut exps[..n]) {
        cur = cur.wrapping_add(inc as u32);
        let i0 = ((cur >> 16) as i16) as i32;
        let nxt = (((i0 as u32) << 16) | (cur & 0xffff)).wrapping_add(inc as u32);
        let mut top = ((nxt as i32) >> 16) as u32 & 0xffff;
        if high16(nxt as i32) > 0x7f {
            top = 0x7f;
        }
        let span = (top.wrapping_sub(((cur as i32) >> 16) as u32 & 0xffff)) as u16;

        // Leading partial bin: `v · (1 - frac)`.
        let v0 = table[i0 as usize] as u32;
        let f0 = (((cur & 0xffff) as i32) >> 1) as i16 as i32;
        let t = mul_q15(v0 as i32, f0);
        let t = if t == i32::MIN {
            i32::MAX
        } else {
            t.wrapping_neg()
        };
        let head = t.wrapping_add(v0 as i32) as u32;

        // Trailing partial bin: `v · frac`.
        let f1 = ((((nxt as i32) >> 1) as u16) & 0x7fff) as i16 as i32;
        // `span` is signed here: once the upper edge saturates at bin 0x7f it
        // can fall *below* the lower edge, and the reference indexes backwards.
        let edge = (i0 as isize).wrapping_add((span as i16) as isize);
        let tail = mul_q15((table[edge as usize] as u32) as i32, f1) as u32;

        let mut lo = head.wrapping_add(tail);
        let mut hi = ((head as i32) >> 31)
            .wrapping_add((tail as i32) >> 31)
            .wrapping_add((((head as u64) + (tail as u64)) >> 32) as i32);

        // The whole bins between the two edges.
        if (span as i16) > 1 {
            for &bin in &table[i0 as usize + 1..i0 as usize + span as usize] {
                acc64(&mut lo, &mut hi, bin as u32);
            }
        }

        let (s, low) = norm64_align(lo, hi as u32);
        *exp = -s;
        *mag = low;
        cur = (((top as i16) as u32) << 16) | (nxt & 0xffff);
    }
}

/// Score the eight analysis bands for voicing and return the
/// voiced/unvoiced bitmap.
///
/// The encoder's V/UV decision. `spec` is the frame's band-energy vector laid
/// out as eight contiguous 32-word blocks (`0x40` bytes apart), one per band;
/// `band_exp` carries each band's incoming exponent.
///
/// **History shift first.** Before anything is computed, the three parallel
/// histories of `st` (laid out as [`vb`] names them) are advanced. Each is a
/// row of five slots — eight words per slot, or one for the exponents — and
/// each is shifted by **two** slots, not one: slot 4 from slot 2, 3 from 1
/// and 2 from 0.
///
/// | history | base | slot size |
/// |---|---|---|
/// | per-band voicing measure | [`vb::MEASURE`] | 8 words |
/// | per-band denominator (the band energy) | [`vb::ENERGY`] | 8 words |
/// | shared exponent | [`vb::ENERGY_EXP`] | 1 word |
///
/// Slots 0 and 2 of each row are the current and the previous frame. This
/// function writes slot 0, and [`frame_band_voicing`] later fills slot 1 with
/// the mid-frame values, which is why advancing by one frame moves each entry
/// two slots.
///
/// **Per band**, [`pick_pitch_by_band_ratio`] scores the band's
/// 32 energy words against two candidate harmonic spacings — `step` and
/// half of it — and returns the winner as two block-floating pairs: `num`
/// (energy captured by harmonically-spaced bands) and `den` (total energy
/// competing for it). [`one_minus_ratio`] turns that into `1 - num/den` in
/// Q15, so **a small value means the band's energy sits on the harmonic
/// grid**, i.e. it is voiced. The threshold is `0x199a` = 0.2: below it the
/// band's bit is set.
///
/// The bitmap is built MSB-first (`mask = mask*2 + bit`), so band 0 lands in
/// bit 7 of the returned 8-bit value.
///
/// **Denominator bookkeeping.** Each band's `den` mantissa is stored in the
/// [`vb::ENERGY`] row with exponent `band_exp[i] + den_exp`, and the eight
/// are then brought onto one shared exponent by [`align_block_exp`], which is
/// written to [`vb::ENERGY_EXP`]. If every aligned mantissa comes out zero —
/// a silent frame — the vector is forced to eight ones at exponent `-30`, the
/// smallest representable non-zero level, so that downstream divisions never
/// see a zero denominator.
///
/// Returns the bitmap in the low eight bits.
///
/// Domain: `step > 0` (the band start indices are formed by an arithmetic
/// shift and go out of range for a negative step); `spec` at least 256 words;
/// `st` at least `0x55` words; `band_exp` 8 words, read-only.
///
/// Reference routine: `0x1031c960`.
fn band_voicing_decision(st: &mut [i16], step: i16, spec: &[i16], band_exp: &[i16]) -> i16 {
    // Each history moves two slots older, oldest slot first.
    for slot in (2..vb::SLOTS).rev() {
        let from = (slot - 2) * vb::ROW;
        let to = slot * vb::ROW;
        st.copy_within(
            vb::MEASURE + from..vb::MEASURE + from + vb::ROW,
            vb::MEASURE + to,
        );
        st.copy_within(
            vb::ENERGY + from..vb::ENERGY + from + vb::ROW,
            vb::ENERGY + to,
        );
        st[vb::ENERGY_EXP + slot] = st[vb::ENERGY_EXP + slot - 2];
    }

    let iv = (step as i32) << 16;
    let start1 = ((((iv >> 10).wrapping_add(0x10000)) >> 16) as u16) as i32;
    let start2 = ((((iv >> 11).wrapping_add(0x10000)) >> 16) as u16) as i32;

    let mut mask: i16 = 0;
    let mut exps = [0i16; 8];

    for i in 0..8usize {
        let (mut num, mut num_e, mut den, mut den_e) = (0i16, 0i16, 0i16, 0i16);
        pick_pitch_by_band_ratio(
            &mut num,
            &mut num_e,
            &mut den,
            &mut den_e,
            &spec[i * 0x20..],
            step as i32,
            start1,
            start2,
        );
        st[vb::ENERGY + i] = den;
        exps[i] = band_exp[i].wrapping_add(den_e);

        let r = one_minus_ratio(num, num_e, den, den_e) as i16;
        mask = mask.wrapping_mul(2);
        st[vb::MEASURE + i] = r;
        if r < 0x199a {
            mask = mask.wrapping_add(1);
        }
    }

    let energy = &mut st[vb::ENERGY..vb::ENERGY + vb::ROW];
    let mants: [i16; 8] = (&*energy).try_into().unwrap();
    let e = align_block_exp(energy, &mants, &exps, 8);
    let silent = energy.iter().fold(0i16, |a, &b| a | b) == 0;
    if silent {
        energy.fill(1);
    }
    st[vb::ENERGY_EXP] = if silent { -30 } else { e };

    mask
}

/// Apply the conditional boost to the voicing measures of the three lowest
/// bands, which makes those bands less voiced.
///
/// Three back-to-back calls to [`boost_gain_if_above_floor`],
/// one per band, each with its own ceiling, level floor and boost rate:
///
/// | band | ceiling | floor | rate |
/// |---|---|---|---|
/// | 0 | `0x0480` | `-0x4800` | `0x42b8` |
/// | 1 | `0x0400` | `-0x5000` | `0x32b8` |
/// | 2 | `0x0380` | `-0x5400` | `0x22b8` |
///
/// Higher bands get a lower ceiling, a lower level floor and a smaller rate —
/// the boost is progressively gentler with frequency.
///
/// `bias` is the *low byte* of `count` sign-extended and scaled by 256, so a
/// voiced-band count of `n` becomes a headroom penalty of `n · 256` in the
/// Q16 subtraction `hi - lo - bias`. The same bias applies to all three
/// bands.
///
/// `gains` (the measures) and `lo` are read at consecutive words; the caller
/// passes as `lo` the oldest row of the tracker's band-pair distances above
/// the noise floor. `level` and `level_exp` are read at every second word:
/// they are the sixteen band noise floors, of which bands 0, 2 and 4 are
/// used.
///
/// Reference routine: `0x1030dc80`.
fn boost_three_band_gains(
    gains: &mut [i16],
    lo: &[i16],
    level: &[i16],
    level_exp: &[i16],
    count: i16,
) {
    // Sign-extend the low byte, then scale by 256.
    let bias = (count as i8 as i16).wrapping_mul(0x100);
    const HI: [i16; 3] = [0x480, 0x400, 0x380];
    const FLOOR: [i16; 3] = [-0x4800, -0x5000, -0x5400];
    const RATE: [i16; 3] = [0x42b8, 0x32b8, 0x22b8];
    for b in 0..3usize {
        boost_gain_if_above_floor(
            &mut gains[b],
            lo[b],
            level[2 * b],
            level_exp[2 * b],
            HI[b],
            FLOOR[b],
            RATE[b],
            bias,
        );
    }
}

/// Conditional log-domain gain boost.
///
/// Gates on two tests and, when both pass, multiplies the caller's Q15 gain by
/// `2^(headroom · rate)`.
///
/// 1. The block-floating level `(level, level_exp)` is aligned to exponent 5
///    — `level << 16` shifted by `level_exp - 5`, then taken as its high word
///    — and must exceed `floor`.
/// 2. The headroom `hi - lo - bias`, formed in Q16 so the subtraction cannot
///    lose the low bits, must be positive. Its high word is clamped to `0x200`,
///    capping the boost this call may apply.
///
/// The clamped headroom times `rate` (doubled, the standard Q15×Q15 → Q31
/// idiom) is normalised and fed to [`pow2_scaled`] at input exponent
/// `8 - shift` and output exponent 3, so the exponential is evaluated on the
/// mantissa with the normalisation folded into its scale. The result multiplies
/// the gain, and the product is shifted back by 3 with saturation
/// ([`shl_sat`]) before its high word is stored.
///
/// Returns 0 when the gain was updated and 1 when either gate rejected; the
/// caller ignores it.
///
/// Reference routine: `0x1030f630`.
fn boost_gain_if_above_floor(
    gain: &mut i16,
    lo: i16,
    level: i16,
    level_exp: i16,
    hi: i16,
    floor: i16,
    rate: i16,
    bias: i16,
) -> u32 {
    let at_scale = high16(shift32((level as i32) << 16, level_exp.wrapping_sub(5)));
    if at_scale <= floor {
        return 1;
    }
    let headroom = ((hi as i32) << 16)
        .wrapping_sub((lo as i32) << 16)
        .wrapping_sub((bias as i32) << 16);
    if headroom <= 0 {
        return 1;
    }
    let mut h = high16(headroom);
    if h > 0x200 {
        h = 0x200;
    }

    let p = (h as i32).wrapping_mul(rate as i32).wrapping_mul(2);
    let sh = if p == 0 { 0 } else { norm_bsr(p) as u16 };
    let mant = (((p as u32) << (sh as u32 & 0x1f)) as i32 >> 16) as i16;
    let g = pow2_scaled(mant, 8i16.wrapping_sub(sh as i16), 3) as i16;

    let prod = (g as i32).wrapping_mul(*gain as i32).wrapping_mul(2);
    *gain = high16(shl_sat(prod, 3));
    0
}

/// Fold a 125-bin energy vector into 16 sub-bands, update the upper eight
/// bands' energy trackers, and update the high-band activity flag.
///
/// Sub-band 0 is 5 bins wide and sub-bands 1..15 are 8 bins each. Each
/// 64-bit total is shifted right by 2 (guard bits) and scaled by
/// `0x4800/2^15 = 0.5625` to give one 32-bit sub-band energy at exponent
/// `exp_in + 3`.
///
/// The 16 energies are summed and normalised into the *wideband* level.
/// Then, if `scale_flag == 0`, the upper eight are attenuated in pairs: pair
/// `i` is multiplied by five times the voicing measure of voicing band
/// `4 + i` (the newest slot at [`sp::BANDS`] of `st_a`) whenever that measure
/// is below `0x199a`, so a strongly voiced band contributes little. The upper
/// eight alone are then summed into a *high-band* level.
///
/// Each of the eight upper sub-bands updates its own tracker in `st_b`
/// ([`trackers::HIGH`] mantissa, [`trackers::HIGH_EXP`] exponent) with
/// `new = 0.995·old + 0.0050·energy` (`0xfeb8` is unsigned Q16 0.995 and
/// `0xa3 = 163` is Q15 0.00497), and the eight trackers are summed into a
/// running total. The wideband tracker at [`trackers::WIDE`] gets the same
/// leak from the wideband level.
///
/// Decision: [`trackers::HIGH_VOTES`] is a shift register of per-frame votes,
/// a vote being cast when the high-band level exceeds both 0.03 (`0x7ae`) of
/// the tracked total and the absolute level `2000 @ 2^-16`;
/// [`trackers::HIGH_ACTIVE`] is the resulting high-band activity flag. With
/// no vote in the last four frames the flag
/// clears. Otherwise the tracked total is tested against three absolute
/// thresholds in turn (`0x7a12 @ 2^-10`, `0x9c4 @ 2^-13`, `0xc35 @ 2^-10`):
/// above the first the flag is set; above the second or third it is set only
/// if the total also exceeds 0.8 or 0.55 of the wideband tracker
/// respectively, and is otherwise left as it was; below all three it clears.
///
/// `energy` is 125 words; `st_a` must reach the eight measures at
/// [`sp::BANDS`] and `st_b` the word at [`trackers::HIGH_VOTES`].
///
/// Reference routine: `0x1030e660`.
fn subband_energy_update(
    energy: &[i32],
    exp_in: i16,
    st_a: &[i16],
    st_b: &mut [i16],
    scale_flag: i16,
) {
    use trackers::{HIGH, HIGH_ACTIVE, HIGH_EXP, HIGH_VOTES, WIDE, WIDE_EXP};

    // Sub-band 0 is the first five bins; sub-bands 1..15 take eight each.
    let fold = |bins: &[i32]| -> i32 {
        let v = bins.iter().fold(0i64, |v, &e| v.wrapping_add(e as i64));
        mul_q15(((v >> 2) as u32) as i32, 0x4800)
    };
    let mut groups = [0i32; 16];
    groups[0] = fold(&energy[..5]);
    for (g, bins) in groups[1..].iter_mut().zip(energy[5..125].chunks_exact(8)) {
        *g = fold(bins);
    }

    let (s1, lo1) = {
        let (mut lo, mut hi) = (0u32, 0i32);
        for g in groups.iter() {
            acc64(&mut lo, &mut hi, *g as u32);
        }
        norm64_align(lo, hi as u32)
    };
    let e1 = ((exp_in as i32) - (s1 as i32) + 3) as i16;

    if scale_flag == 0 {
        // Voicing bands 4..8 each cover one pair of the upper sub-bands.
        let measures = &st_a[sp::BANDS + 4..sp::BANDS + 8];
        for (pair, &sv) in groups[8..].chunks_exact_mut(2).zip(measures) {
            if sv < 0x199a {
                let m = sv.wrapping_mul(5) as i32;
                for g in pair {
                    *g = mul_q15((*g as u32) as i32, m);
                }
            }
        }
    }

    let (s2, lo2) = {
        let (mut lo, mut hi) = (0u32, 0i32);
        for g in groups[8..].iter() {
            acc64(&mut lo, &mut hi, *g as u32);
        }
        norm64_align(lo, hi as u32)
    };
    let e2 = ((exp_in as i32) - (s2 as i32) + 3) as i16;
    let m2 = high16(lo2);

    for i in 0..8usize {
        let v = groups[8 + i] as u32;
        let n = norm_bsr_or_zero(v as i32) as u16 as u32;
        let vs = v << (n & 0x1f);
        let a = high16((st_b[HIGH + i] as i32).wrapping_mul(0xfeb8));
        let b = high16(mul_q15(vs as i32, 0xa3));
        let mut e = st_b[HIGH_EXP + i];
        let r = add_norm(a, e, b, ((exp_in as i32) - (n as i32) + 3) as i16, &mut e);
        st_b[HIGH_EXP + i] = e;
        st_b[HIGH + i] = r;
    }

    let mut acc_m: i16 = 0;
    let mut acc_e: i16 = 0;
    for i in 0..8usize {
        acc_m = add_norm(acc_m, acc_e, st_b[HIGH + i], st_b[HIGH_EXP + i], &mut acc_e);
    }

    let a = high16((st_b[WIDE] as i32).wrapping_mul(0xfeb8));
    let b = high16(mul_q15((lo1 as u32) as i32, 0xa3));
    let mut we = st_b[WIDE_EXP];
    let nw = add_norm(a, we, b, e1, &mut we);
    st_b[WIDE_EXP] = we;
    st_b[HIGH_VOTES] = st_b[HIGH_VOTES].wrapping_mul(2);
    st_b[WIDE] = nw;

    if mant_exp_gt(m2, e2, high16((acc_m as i32).wrapping_mul(0x7ae)), acc_e)
        && mant_exp_gt(m2, e2, 2000, -0x10)
    {
        st_b[HIGH_VOTES] = (st_b[HIGH_VOTES] as u16 | 1) as i16;
    }
    if (st_b[HIGH_VOTES] as u16 as u8) & 0xf == 0 {
        st_b[HIGH_ACTIVE] = 0;
        return;
    }
    if mant_exp_gt(acc_m, acc_e, 0x7a12, -10) {
        st_b[HIGH_ACTIVE] = 1;
        return;
    }
    if mant_exp_gt(acc_m, acc_e, 0x9c4, -13) {
        if mant_exp_gt(
            acc_m,
            acc_e,
            high16((st_b[WIDE] as i32).wrapping_mul(0xcccc)),
            st_b[WIDE_EXP],
        ) {
            st_b[HIGH_ACTIVE] = 1;
        }
        return;
    }
    if mant_exp_gt(acc_m, acc_e, 0xc35, -10) {
        if mant_exp_gt(
            acc_m,
            acc_e,
            high16((st_b[WIDE] as i32).wrapping_mul(0x8ccc)),
            st_b[WIDE_EXP],
        ) {
            st_b[HIGH_ACTIVE] = 1;
        }
        return;
    }
    st_b[HIGH_ACTIVE] = 0;
}

/// Fill in the mid-frame slot of the band voicing block.
///
/// Three stages, in order:
///
/// 1. [`interp_mid`] resolves the mid-frame pitch and voicing ratio. `mid`
///    is the first eight words of the pitch history ([`hist`]): the pitch
///    triple (current, mid-frame, previous) at [`hist::PITCH`] and the
///    matching voicing ratios at [`hist::RATIO`].
/// 2. [`ratio_of_block_sums`] divides the sum of the first 128 bins of the
///    previous spectrum row (byte `0x204` of `spec`) by the sum of the first
///    128 of the newest row, with the two block exponents taken from the two
///    words at [`sp::EXP`] (bytes `0x60c`, `0x60e`). The quotient is the
///    previous frame's energy relative to this frame's; its exponent, added
///    to the current slot's energy exponent, gives the mid-frame slot's
///    ([`vb::ENERGY_EXP_MID`]).
/// 3. [`band_ratio_weights`] turns that ratio, together with the current and
///    previous rows of `bands`, into the mid-frame measures and energies, and
///    [`band_floor`] finally floors the two older rows of band match scores
///    in `out` at 0.1.
///
/// `bands` is the working block [`band_voicing_decision`] maintains, laid
/// out as [`vb`] names it: the current and previous slots of the voicing
/// measures and of the band energies are read, with their two block
/// exponents, and the mid-frame slot of each is written. `out` is the
/// spectral-envelope tracker window: [`env::SCORES`] heads the three rows of
/// band match scores, newest first, and [`env::SCORE_EXP`] their three
/// exponents. Eight words are copied from [`env::SCORE_EXP`], of which
/// [`band_floor`] reads those three. `high_band_active` is the tracker's high-band activity
/// flag.
///
/// Reference routine: `0x1030f470`.
pub(crate) fn frame_band_voicing(
    bands: &mut [i16],
    mid: &mut [i16],
    spec: &[i16],
    out: &mut [i16],
    high_band_active: i16,
) {
    {
        let (v, w) = mid.split_at_mut(hist::RATIO);
        interp_mid(w, v);
    }

    let mut exp: i16 = 0;
    // The newest row's exponent in the low word, the previous row's in the
    // high word.
    let exps = read_i32(spec, sp::EXP);
    let ratio = ratio_of_block_sums(
        &spec[SPEC_ROW_WORDS..],
        (exps >> 16) as u16 as i32,
        spec,
        exps as i16,
        &mut exp,
    );
    bands[vb::ENERGY_EXP_MID] = bands[vb::ENERGY_EXP].wrapping_add(exp);

    // The six vectors `band_ratio_weights` takes are windows of the one
    // `bands` slice, so they are copied out and the two outputs copied back.
    let mut a = [0i16; 8];
    let mut c = [0i16; 8];
    let mut d = [0i16; 8];
    let mut f = [0i16; 8];
    a.copy_from_slice(&bands[vb::MEASURE..vb::MEASURE + vb::ROW]);
    c.copy_from_slice(&bands[vb::MEASURE_PREV..vb::MEASURE_PREV + vb::ROW]);
    d.copy_from_slice(&bands[vb::ENERGY..vb::ENERGY + vb::ROW]);
    f.copy_from_slice(&bands[vb::ENERGY_PREV..vb::ENERGY_PREV + vb::ROW]);
    let mut metric = [0i16; 8];
    let mut weights = [0i16; 8];
    metric.copy_from_slice(&bands[vb::MEASURE_MID..vb::MEASURE_MID + vb::ROW]);
    weights.copy_from_slice(&bands[vb::ENERGY_MID..vb::ENERGY_MID + vb::ROW]);
    band_ratio_weights(
        &a,
        &mut metric,
        &c,
        &d,
        &mut weights,
        &f,
        bands[vb::ENERGY_EXP] as u16 as i32,
        bands[vb::ENERGY_EXP_PREV] as u16 as i32,
        ratio,
    );
    bands[vb::MEASURE_MID..vb::MEASURE_MID + vb::ROW].copy_from_slice(&metric);
    bands[vb::ENERGY_MID..vb::ENERGY_MID + vb::ROW].copy_from_slice(&weights);

    // The three rows of band match scores: newest, previous, oldest.
    const ROW0: usize = env::SCORES;
    const ROW1: usize = env::SCORES + 8;
    const ROW2: usize = env::SCORES + 16;
    let mut src = [0i16; 8];
    let mut levels = [0i16; 8];
    src.copy_from_slice(&out[ROW0..ROW0 + 8]);
    levels.copy_from_slice(&out[env::SCORE_EXP..env::SCORE_EXP + 8]);
    let mut cur = [0i16; 8];
    let mut alt = [0i16; 8];
    cur.copy_from_slice(&out[ROW1..ROW1 + 8]);
    alt.copy_from_slice(&out[ROW2..ROW2 + 8]);
    band_floor(mid, &src, &mut cur, &mut alt, &levels, high_band_active);
    out[ROW1..ROW1 + 8].copy_from_slice(&cur);
    out[ROW2..ROW2 + 8].copy_from_slice(&alt);
}

/// Pick the mid-frame value of a parameter, rejecting transitions.
///
/// `v` is the parameter triple, of which `v[1]` is the mid-frame value to
/// fill in between the two ends `v[0]` and `v[2]`, and `w` the matching
/// triple of Q15 voicing ratios (small means voiced). If one end's ratio is
/// high while the other's is low — above 0.4 (`0x3333`) against below 0.4,
/// or above 0.2 (`0x1999`) against less than half of it — the mid values of
/// both triples are copied from the *low* end: a voicing onset or offset
/// inside the frame, resolved in favour of the voiced side. Failing that,
/// `w[1]` and `v[1]` become the averages of their ends.
///
/// When `w[0]` is below 0.1 (`0xccc`) the average of `v` is corrected for an
/// octave step between the ends: if `v[0]` is within 20 % (of `v[0]`) of
/// `v[2]/2` the
/// mid value is `v[0]/2 + v[2]/4`, and otherwise, if `v[2]` is within 10 %
/// (of `v[0]`) of `v[0]/2`, it is `v[0]/2 + v[2]`. Both triples are updated
/// in place.
///
/// Reference routine: `0x1030efd0`.
fn interp_mid(w: &mut [i16], v: &mut [i16]) {
    let w0 = w[0];
    let w2 = w[2];

    if w0 > 0x3333 && w2 < 0x3333 {
        v[1] = v[2];
        w[1] = w[2];
        return;
    }
    if w0 > 0x1999 && w2 < (w0 >> 1) {
        v[1] = v[2];
        w[1] = w[2];
        return;
    }
    if (w2 > 0x3333 && w0 < 0x3333) || (w2 > 0x1999 && w0 < (w2 >> 1)) {
        v[1] = v[0];
        w[1] = w[0];
        return;
    }

    w[1] = high16(
        (((w2 as i32).wrapping_mul(0x10000)) >> 1)
            .wrapping_add(((w0 as i32).wrapping_mul(0x10000)) >> 1),
    );
    let next = (v[2] as i32).wrapping_mul(0x10000);
    let half_prev = ((v[0] as i32).wrapping_mul(0x10000)) >> 1;
    let half_next = next >> 1;
    v[1] = high16(half_next.wrapping_add(half_prev));

    if w[0] < 0xccc {
        let d = (((v[0] as i32).wrapping_mul(0x10000)).wrapping_sub(half_next)).saturating_abs();
        if d.wrapping_add((v[0] as i32).wrapping_mul(-0x3332)) < 0 {
            v[1] = high16((next >> 2).wrapping_add(half_prev));
            return;
        }
        let d2 = (next.wrapping_sub(half_prev)).saturating_abs();
        if d2.wrapping_add((v[0] as i32).wrapping_mul(-0x1998)) < 0 {
            v[1] = high16(next.wrapping_add(half_prev));
        }
    }
}

/// Floor band match scores at 0.1.
///
/// `src`, `cur` and `alt` are three rows of eight scores — the newest, the
/// previous and the one before — and `levels[0..3]` their block exponents.
/// The floor mantissa for exponent `e` is `0.8 · 2^(-3-e)` in Q15 (the
/// constant `0x66660000` is 0.8 in Q31), which at exponent `e` is the value
/// 0.1. Which rows are floored depends on the band and on the high-band
/// activity flag:
///
/// * `high_band_active != 0` and band ≥ 5: `alt` and `cur` are both floored,
///   unconditionally.
/// * otherwise: `cur` is floored, but only if `src` for that band exceeds
///   0.1 **and** the previous frame's voicing ratio is below `0xccc`. The
///   caller passes the pitch history as `state`, and the ratio is read at
///   [`hist::RATIO_PREV`] (byte `0xe`).
///
/// The gate word is read once, before the loop.
///
/// Reference routine: `0x1030f510`.
fn band_floor(
    state: &[i16],
    src: &[i16],
    cur: &mut [i16],
    alt: &mut [i16],
    levels: &[i16],
    high_band_active: i16,
) {
    const Q: i32 = 0x6666_0000u32 as i32;
    let gate = state[hist::RATIO_PREV] < 0xccc;
    for i in 0..8usize {
        if high_band_active != 0 && i >= 5 {
            let v = (shl_sat(Q, (-3i16).wrapping_sub(levels[2])) >> 16) as i16;
            if alt[i] < v {
                alt[i] = v;
            }
            let v = (shl_sat(Q, (-3i16).wrapping_sub(levels[1])) >> 16) as i16;
            if cur[i] < v {
                cur[i] = v;
            }
        } else {
            let v0 = (shl_sat(Q, (-3i16).wrapping_sub(levels[0])) >> 16) as i16;
            let ok = gate && src[i] > v0;
            let v1 = (shl_sat(Q, (-3i16).wrapping_sub(levels[1])) >> 16) as i16;
            if cur[i] < v1 && ok {
                cur[i] = v1;
            }
        }
    }
}

/// Combine two frames' band values into one: the minimum over the low three
/// bands and a weighted mean over the upper five.
///
/// Bands 0..2 take `min(a[i], c[i])`. Bands 3..7 form two block-floating
/// sums, `S1 = d[k]@exp_d + f[k]@exp_f` and
/// `S2 = a[k]·d[k]@exp_d + c[k]·f[k]@exp_f`, each aligned to one above the
/// larger exponent (the guard bit against the add overflowing), and store
/// `S2 / S1` — the mean of `a` and `c` weighted by `d` and `f` — brought back
/// to Q15 with a saturating shift. A zero `S1` mantissa yields `0x7fff`
/// rather than dividing.
///
/// For every band `w[i] = high16(2·d[i]·coef)` is written; if all eight come
/// out zero they are forced to 1, so a downstream divide by the weight cannot
/// fault.
///
/// Reference routine: `0x1030f120`.
fn band_ratio_weights(
    a: &[i16],
    out: &mut [i16],
    c: &[i16],
    d: &[i16],
    w: &mut [i16],
    f: &[i16],
    exp_d: i32,
    exp_f: i32,
    coef: i16,
) {
    for i in 0..3usize {
        out[i] = if a[i] < c[i] { a[i] } else { c[i] };
        w[i] = high16((d[i] as i32).wrapping_mul(coef as i32).wrapping_mul(2));
    }

    // Align two block-floating values to one above the larger exponent and add.
    let combine = |x: i32, ex: i32, y: i32, ey: i32| -> (i32, u32) {
        let nx = norm_bsr_or_zero(x) as u16;
        let ny = norm_bsr_or_zero(y) as u16;
        let ax = x.wrapping_shl(nx as u32 & 0x1f);
        let ay = y.wrapping_shl(ny as u32 & 0x1f);
        let e1 = ex.wrapping_sub(nx as i32);
        let e2 = ey.wrapping_sub(ny as i32);
        let top = if (e1 as i16) <= (e2 as i16) { e2 } else { e1 };
        let common = (top as i16 as i32 + 1) as u32 & 0xffff;
        let sx = shift32(ax, ((e1 & 0xffff) - common as i32) as i16);
        let sy = shift32(ay, ((e2 & 0xffff) - common as i32) as i16);
        (sx.wrapping_add(sy), common)
    };

    for k in 3..8usize {
        let dk = d[k] as i32;
        let (s1, e_s1) = combine(dk.wrapping_shl(16), exp_d, up16(f[k]), exp_f);
        let n1 = norm_bsr_or_zero(s1) as u16;
        let s1_norm = s1.wrapping_shl(n1 as u32 & 0x1f);

        let p = (a[k] as i32).wrapping_mul(dk).wrapping_mul(2);
        let q = (c[k] as i32).wrapping_mul(f[k] as i32).wrapping_mul(2);
        let (s2, e_s2) = combine(p, exp_d, q, exp_f);
        let n2 = norm_bsr_or_zero(s2) as u16;

        out[k] = if high16(s1_norm) == 0 {
            0x7fff
        } else {
            let mut e: i16 = 0;
            let r = div_norm(
                s2.wrapping_shl(n2 as u32 & 0x1f),
                e_s2.wrapping_sub(n2 as u32) as i16,
                high16(s1_norm),
                e_s1.wrapping_sub(n1 as u32) as i16,
                &mut e,
            );
            high16(shl_sat(up16(r), e))
        };
        w[k] = high16((d[k] as i32).wrapping_mul(coef as i32).wrapping_mul(2));
    }

    if w[..8].iter().all(|&x| x == 0) {
        w[..8].fill(1);
    }
}

/// Ratio of the sums of two 128-element 32-bit blocks.
///
/// Each block is summed in 64 bits, normalised, and reduced to a
/// mantissa/exponent pair; the quotient is then formed with [`div_norm`] and its
/// exponent written to `exp`. A denominator whose normalised mantissa is zero is
/// replaced by the fixed floor `0x68db · 2^-13` (≈ 0.82 · 2^-13), which keeps
/// the divide alive on an all-zero block instead of faulting.
///
/// Returns the quotient mantissa.
///
/// Reference routine: `0x1030df20`.
fn ratio_of_block_sums(num: &[i16], num_exp: i32, den: &[i16], den_exp: i16, exp: &mut i16) -> i16 {
    let dsum: i64 = (0..0x80).map(|i| read_i32(den, 2 * i) as i64).sum();
    let (dlo, dsh) = norm_sum64(dsum);
    let mut dm = ((dlo >> 16) & 0xffff) as i16;
    let mut de = den_exp.wrapping_sub(dsh);
    if dm == 0 {
        dm = 0x68db;
        de = -13;
    }

    let nsum: i64 = (0..0x80).map(|i| read_i32(num, 2 * i) as i64).sum();
    let (nlo, nsh) = norm_sum64(nsum);
    div_norm(
        nlo as i32,
        num_exp.wrapping_sub(nsh as u16 as i32) as i16,
        dm,
        de,
        exp,
    )
}
