//! The encoder's voicing analysis: the eight-band voicing measure and
//! decision, the band energies they are computed from, and the per-frame
//! band voicing levels.

use crate::engine::bfp::{
    add_norm, compare_scaled, div_norm, mant_exp_gt, norm_sum64, one_minus_ratio,
};
use crate::engine::encode::pitch::{pick_pitch_by_band_ratio, pitch_track_frame};
use crate::engine::fixed::{
    acc64, high16, mul_q15, norm64, norm64_align, norm_bsr, norm_bsr_or_zero, popcount_low,
    read_i32, sar64, shift32, shift64_signed, shl64, shl_sat, up16,
};
use crate::engine::math::pow2_scaled;
use crate::engine::vector::{align_block_exp, align_to_max_exp, snap32};

/// Run one frame of pitch tracking and the band voicing decision, then
/// condition the low voicing bands on the frame's noise picture.
///
/// `st` is the spectral state window. Four regions of it are used here,
/// addressed in `i16` words:
///
/// | words | byte | contents |
/// |---|---|---|
/// | `0x30a .. 0x311` | `0x614` | pitch-continuity tracker state (7 words) |
/// | `0x311 .. 0x31b` | `0x622` | pitch / voicing parameter block (10 words) |
/// | `0x31b .. ` | `0x636` | per-band voicing measures and their histories |
/// | `0x48d, 0x48e, 0x48f` | `0x91a` | three-deep history of the voicing bitmap |
///
/// `aux` is the level/noise tracker block, `energy` the 129-bin power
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
/// 2. The bitmap history shifts (`0x91e ← 0x91c ← 0x91a`) and
///    [`band_voicing_decision`] produces this frame's bitmap from the
///    band-energy vector, landing in `0x91a`.
/// 3. **Pitch halving.** A pitch above `0x3759` is halved outright. The word
///    at `0x622` is the pitch the tracker just wrote, so this is a hard
///    octave clamp applied after tracking, not during it.
/// 4. If the pitch is above `0x1000` *or* the flag is set, [`voicing_measure`]
///    re-scores the eight voicing bands at that spacing, and a set flag
///    additionally floors band 7's measure at `0x1999` (0.2).
/// 5. [`subband_energy_update`] folds the frame's energy into the upper-band
///    energy trackers and the high-band activity flag held in `aux`.
///
/// **Conditioning.** `n` is the number of voiced bands in the current and the
/// two-frames-ago bitmaps together ([`popcount_low`] over the low 8 bits of
/// each), forced to 0 when bits 2..4 of the tracker's classification history
/// `aux[0x22]` are all clear. Both branches below share a low-band noise
/// test: band 0's tracked floor (`aux[0x29]` at exponent `aux[0x39]`) must
/// exceed both `0.332·level - bias` at exponent 7, where `level` is the
/// tracker's long-term level `aux[0x24]` and `0x550a` the 0.332, and band
/// 2's tracked floor (`aux[0x2b]`, `aux[0x3b]`).
///
/// * **Voiced branch** — taken when the current or the previous voicing ratio
///   (`0x62c` = `par[5]`, `0x630` = `par[7]`; small means voiced) is at or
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
///   two steps back, `aux[0x7d]`, is below `0x1c00`, both bitmaps have their
///   low seven bits clear, and the long-term level exceeds the mean-level
///   word `aux[0x9d]`
///   by more than `0x1600`, band 0's measure is floored at `0x1c29` — just
///   above the 0.2 at which a band counts as voiced.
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
    let first = st[0x48d];

    let v = {
        let (a, b) = st.split_at_mut(0x311);
        pitch_track_frame(&mut a[0x30a..], b, corr, energy, first, flag)
    };

    st[0x48f] = st[0x48e];
    st[0x48e] = st[0x48d];
    st[0x48d] = band_voicing_decision(&mut st[0x31b..], v as u16 as i16, spec, band_exp);

    if st[0x311] > 0x3759 {
        st[0x311] >>= 1;
    }
    if st[0x311] > 0x1000 || *flag != 0 {
        let step = st[0x311];
        voicing_measure(&mut st[0x31b..], step, energy);
        if *flag != 0 && st[0x322] < 0x1999 {
            st[0x322] = 0x1999;
        }
    }

    subband_energy_update(energy, energy_exp, st, aux, *flag);

    // Voiced-band count over two bitmaps, zeroed when bits 2..4 of the
    // classification history are clear.
    let mut n = (popcount_low(st[0x48f] as i32 as u32, 8) as i16)
        .wrapping_add(popcount_low(st[0x48d] as i32 as u32, 8) as i16);
    if aux[0x22] as u16 & 0x1c == 0 {
        n = 0;
    }

    let voiced = st[0x316] <= 0x2000 || st[0x318] <= 0x2000;
    if voiced && n >= 4 {
        // -- voiced branch --------------------------------------------------
        let level = ((aux[0x24] as i32)
            .wrapping_mul(0x550a)
            .wrapping_sub(0x0b00_0000)
            >> 16) as i16;
        if compare_scaled(level, 7, aux[0x29], aux[0x39])
            && compare_scaled(aux[0x2b], aux[0x3b], aux[0x29], aux[0x39])
            && st[0x31c] < 0x199a
        {
            let t = ((st[0x31b] as i32)
                .wrapping_mul(st[0x31c] as i32)
                .wrapping_mul(2)
                >> 16) as i16;
            // 0xa000 is unsigned Q16: 40960, not -24576.
            st[0x31b] = (shl_sat((t as i32).wrapping_mul(0xa000), 3) >> 16) as i16;
        }
    } else {
        // -- noise-floor branch ----------------------------------------------
        boost_three_band_gains(
            &mut st[0x31b..],
            &aux[0x91..],
            &aux[0x29..],
            &aux[0x39..],
            n,
        );

        let l = ((aux[0x24] as i32)
            .wrapping_mul(0x550a)
            .wrapping_sub(0x0d00_0000)
            >> 16) as i16;
        if compare_scaled(l, 7, aux[0x29], aux[0x39])
            && aux[0x7d] < 0x1c00
            && compare_scaled(aux[0x2b], aux[0x3b], aux[0x29], aux[0x39])
            && (st[0x48d] as u16) as u8 & 0x7f == 0
            && (st[0x48f] as u16) as u8 & 0x7f == 0
            && (aux[0x24] as i32).wrapping_sub(aux[0x9d] as i32) > 0x1600
            && st[0x31b] < 0x1c29
        {
            st[0x31b] = 0x1c29;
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
    let mut acc: i64 = 0;
    for k in 0..=(span as usize) {
        acc = acc.wrapping_add(v[base + k] as i64);
    }
    acc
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

        if cnt > 1 {
            for j in 1..cnt as usize {
                acc = acc.wrapping_add(spec[i0 as usize + j] as i64);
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

    for k in 0..n as usize {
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

        if (span as i16) > 1 {
            for j in 1..span as usize {
                acc64(&mut lo, &mut hi, table[i0 as usize + j] as u32);
            }
        }

        let (s, low) = norm64_align(lo, hi as u32);
        exps[k] = -s;
        out[k] = low;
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
/// **History shift first.** Before anything is computed, three parallel
/// histories are advanced. Each is a row of five 8-word slots (one word for the
/// scalar history) and each is shifted by **two** slots, not one:
///
/// | history | slots (`i16` word index) | moves |
/// |---|---|---|
/// | per-band voicing measure | `0x00, 0x08, 0x10, 0x18, 0x20` | `0x10→0x20`, `0x08→0x18`, `0x00→0x10` |
/// | per-band denominator | `0x28, 0x30, 0x38, 0x40, 0x48` | `0x38→0x48`, `0x30→0x40`, `0x28→0x38` |
/// | shared exponent | `0x50 .. 0x54` (1 word each) | `0x52→0x54`, `0x51→0x53`, `0x50→0x52` |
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
/// **Denominator bookkeeping.** Each band's `den` mantissa is stored at
/// `st[0x28 + i]` with exponent `band_exp[i] + den_exp`, and the eight are then
/// brought onto one shared exponent by [`align_block_exp`],
/// which is written to `st[0x50]`. If every aligned mantissa comes out zero —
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
    // three-deep history shift, oldest first
    for k in 0..3usize {
        let d = 0x20 - 8 * k; // 0x20, 0x18, 0x10
        st.copy_within(d - 0x10..d - 8, d);
        let d2 = 0x48 - 8 * k; // 0x48, 0x40, 0x38
        st.copy_within(d2 - 0x10..d2 - 8, d2);
        let p = 0x54 - k; // 0x54, 0x53, 0x52
        st[p] = st[p - 2];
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
        st[0x28 + i] = den;
        exps[i] = band_exp[i].wrapping_add(den_e);

        let r = one_minus_ratio(num, num_e, den, den_e) as i16;
        mask = mask.wrapping_mul(2);
        st[i] = r;
        if r < 0x199a {
            mask = mask.wrapping_add(1);
        }
    }

    let mants: [i16; 8] = st[0x28..0x30].try_into().unwrap();
    let e = align_block_exp(&mut st[0x28..0x30], &mants, &exps, 8);
    st[0x50] = e;

    if st[0x28..0x30].iter().fold(0i16, |a, &b| a | b) == 0 {
        for i in 0..8 {
            st[0x28 + i] = 1;
        }
        st[0x50] = -30;
    }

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
/// `4 + i` (`st_a` word `0x31f + i`, byte `0x63e`) whenever that measure is
/// below `0x199a`, so a strongly voiced band contributes little. The upper
/// eight alone are then summed into a *high-band* level.
///
/// Each of the eight upper sub-bands updates its own tracker at
/// `st_b + 0x150` (mantissa) / `st_b + 0x170` (exponent) with
/// `new = 0.995·old + 0.0050·energy` (`0xfeb8` is unsigned Q16 0.995 and
/// `0xa3 = 163` is Q15 0.00497), and the eight trackers are summed into a
/// running total. The wideband tracker at `st_b + 0x13c/0x13e` gets the same
/// leak from the wideband level.
///
/// Decision: `st_b + 0x182` is a shift register of per-frame votes, a vote
/// being cast when the high-band level exceeds both 0.03 (`0x7ae`) of the
/// tracked total and the absolute level `2000 @ 2^-16`; `st_b + 0x180` is the
/// resulting high-band activity flag (`S_HIGH_BAND_ACTIVE`). With no vote in
/// the last four frames the flag
/// clears. Otherwise the tracked total is tested against three absolute
/// thresholds in turn (`0x7a12 @ 2^-10`, `0x9c4 @ 2^-13`, `0xc35 @ 2^-10`):
/// above the first the flag is set; above the second or third it is set only
/// if the total also exceeds 0.8 or 0.55 of the wideband tracker
/// respectively, and is otherwise left as it was; below all three it clears.
///
/// `energy` is 125 words; `st_a` must reach word `0x322` and `st_b` word `0xc1`.
///
/// Reference routine: `0x1030e660`.
fn subband_energy_update(
    energy: &[i32],
    exp_in: i16,
    st_a: &[i16],
    st_b: &mut [i16],
    scale_flag: i16,
) {
    const MB: usize = 0x150 / 2;
    const EB: usize = MB + 0x10;
    const WM: usize = 0x13c / 2;
    const WE: usize = 0x13e / 2;
    const FLAG: usize = 0x180 / 2;
    const VOTES: usize = 0x182 / 2;

    let mut groups = [0i32; 16];
    let mut p = 0usize;
    let mut cnt: i16 = 5;
    for g in groups.iter_mut() {
        let mut v: i64 = 0;
        if cnt != 0 {
            for _ in 0..cnt {
                v = v.wrapping_add(energy[p] as i64);
                p += 1;
            }
        }
        cnt = 8;
        *g = mul_q15(((v >> 2) as u32) as i32, 0x4800);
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
        for i in 0..4usize {
            let sv = st_a[0x63e / 2 + i];
            if sv < 0x199a {
                let m = sv.wrapping_mul(5) as i32;
                groups[8 + 2 * i] = mul_q15((groups[8 + 2 * i] as u32) as i32, m);
                groups[8 + 2 * i + 1] = mul_q15((groups[8 + 2 * i + 1] as u32) as i32, m);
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
        let a = high16((st_b[MB + i] as i32).wrapping_mul(0xfeb8));
        let b = high16(mul_q15(vs as i32, 0xa3));
        let mut e = st_b[EB + i];
        let r = add_norm(a, e, b, ((exp_in as i32) - (n as i32) + 3) as i16, &mut e);
        st_b[EB + i] = e;
        st_b[MB + i] = r;
    }

    let mut acc_m: i16 = 0;
    let mut acc_e: i16 = 0;
    for i in 0..8usize {
        acc_m = add_norm(acc_m, acc_e, st_b[MB + i], st_b[EB + i], &mut acc_e);
    }

    let a = high16((st_b[WM] as i32).wrapping_mul(0xfeb8));
    let b = high16(mul_q15((lo1 as u32) as i32, 0xa3));
    let mut we = st_b[WE];
    let nw = add_norm(a, we, b, e1, &mut we);
    st_b[WE] = we;
    st_b[VOTES] = st_b[VOTES].wrapping_mul(2);
    st_b[WM] = nw;

    if mant_exp_gt(m2, e2, high16((acc_m as i32).wrapping_mul(0x7ae)), acc_e)
        && mant_exp_gt(m2, e2, 2000, -0x10)
    {
        st_b[VOTES] = (st_b[VOTES] as u16 | 1) as i16;
    }
    if (st_b[VOTES] as u16 as u8) & 0xf == 0 {
        st_b[FLAG] = 0;
        return;
    }
    if mant_exp_gt(acc_m, acc_e, 0x7a12, -10) {
        st_b[FLAG] = 1;
        return;
    }
    if mant_exp_gt(acc_m, acc_e, 0x9c4, -13) {
        if mant_exp_gt(
            acc_m,
            acc_e,
            high16((st_b[WM] as i32).wrapping_mul(0xcccc)),
            st_b[WE],
        ) {
            st_b[FLAG] = 1;
        }
        return;
    }
    if mant_exp_gt(acc_m, acc_e, 0xc35, -10) {
        if mant_exp_gt(
            acc_m,
            acc_e,
            high16((st_b[WM] as i32).wrapping_mul(0x8ccc)),
            st_b[WE],
        ) {
            st_b[FLAG] = 1;
        }
        return;
    }
    st_b[FLAG] = 0;
}

/// Fill in the mid-frame slot of the band voicing block.
///
/// Three stages, in order:
///
/// 1. [`interp_mid`] resolves the mid-frame pitch and voicing ratio.
///    `mid[0..3]` is the pitch triple (current, mid-frame, previous) and
///    `mid[5..8]` the matching voicing ratios.
/// 2. [`ratio_of_block_sums`] divides the sum of the 128 `i32` at
///    `spec[129..257]` (byte `0x204`, the previous spectrum row) by the sum of
///    the 128 at `spec[0..128]` (the newest row), with the two block exponents
///    taken from the halves of `spec[387]` (bytes `0x60c`, `0x60e`). The
///    quotient is the previous frame's energy relative to this frame's; its
///    exponent, added to `bands[0x50]`, lands in `bands[0x51]`.
/// 3. [`band_ratio_weights`] turns that ratio, together with the current and
///    previous rows of `bands`, into the mid-frame measures and energies, and
///    [`band_floor`] finally floors the two older rows of band match scores
///    in `out` at 0.1.
///
/// `bands` is the working block [`band_voicing_decision`] maintains: words
/// `0..8` and `16..24` are the current and previous voicing measures and
/// `8..16` receives the mid-frame ones; `40..48` and `56..64` are the current
/// and previous band energies and `48..56` receives the mid-frame ones;
/// words `0x50` and `0x52` hold the two block exponents. `out` is the
/// spectral-envelope tracker window: its words `0x0c`, `0x14` and `0x1c` are
/// the three rows of band match scores, newest first, and `0x24..0x27` their
/// exponents. Eight words are copied from `0x24`, of which [`band_floor`]
/// reads those three. `high_band_active` is the tracker's high-band activity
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
        let (v, w) = mid.split_at_mut(5);
        interp_mid(w, v);
    }

    let mut exp: i16 = 0;
    // Row 1 is 129 `i32` in, and word 387 is the exponent pair.
    let exps = read_i32(spec, 2 * 387);
    let ratio = ratio_of_block_sums(
        &spec[2 * 129..],
        (exps >> 16) as u16 as i32,
        spec,
        exps as i16,
        &mut exp,
    );
    bands[0x51] = bands[0x50].wrapping_add(exp);

    // The six vectors `band_ratio_weights` takes are windows of the one
    // `bands` slice, so they are copied out and the two outputs copied back.
    let mut a = [0i16; 8];
    let mut c = [0i16; 8];
    let mut d = [0i16; 8];
    let mut f = [0i16; 8];
    a.copy_from_slice(&bands[0..8]);
    c.copy_from_slice(&bands[16..24]);
    d.copy_from_slice(&bands[40..48]);
    f.copy_from_slice(&bands[56..64]);
    let mut metric = [0i16; 8];
    let mut weights = [0i16; 8];
    metric.copy_from_slice(&bands[8..16]);
    weights.copy_from_slice(&bands[48..56]);
    band_ratio_weights(
        &a,
        &mut metric,
        &c,
        &d,
        &mut weights,
        &f,
        bands[0x50] as u16 as i32,
        bands[0x52] as u16 as i32,
        ratio,
    );
    bands[8..16].copy_from_slice(&metric);
    bands[48..56].copy_from_slice(&weights);

    let mut src = [0i16; 8];
    let mut levels = [0i16; 8];
    src.copy_from_slice(&out[0x0c..0x14]);
    levels.copy_from_slice(&out[0x24..0x2c]);
    let mut cur = [0i16; 8];
    let mut alt = [0i16; 8];
    cur.copy_from_slice(&out[0x14..0x1c]);
    alt.copy_from_slice(&out[0x1c..0x24]);
    band_floor(mid, &src, &mut cur, &mut alt, &levels, high_band_active);
    out[0x14..0x1c].copy_from_slice(&cur);
    out[0x1c..0x24].copy_from_slice(&alt);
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
///   0.1 **and** `state[7]` (byte `0xe`) is below `0xccc`. The caller passes
///   the pitch/voicing block as `state`, so that word is the previous
///   frame's voicing ratio.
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
    let gate = state[7] < 0xccc;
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
