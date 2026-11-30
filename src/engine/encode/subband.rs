//! Sub-band analysis: a sixteen-band transform taken hop by hop over the
//! input history, the eight-band spectrum over time built from its output,
//! and the activity gate and weights that spectrum is summed with.

use crate::engine::bfp::{add_norm, mant_exp_gt, mant_exp_lt, sqrt_to_exp};
use crate::engine::encode::front_end::apply_sym_window;
use crate::engine::encode::state::{lvl, sb, S_RING_WORDS};
use crate::engine::encode::tracker::frame_tracker_step;
use crate::engine::fft::rfft_forward;
use crate::engine::fixed::{
    high16, mul_q15, norm_scan, norm_scan_or_zero, read_i32, shift32, shl16, shl_sat, write_i32,
};
use crate::engine::math::{log2_q, pow2_frac};
use crate::engine::tables;
use crate::engine::vector::{
    acc_add_shifted, block_add_sat, block_normalise_to_q15, copy16, cplx_mag_sq_x2,
    normalise_to_exp, rebase_block_exp, scale_block_exp, snap, vec_max,
};

/// Columns in the grid of fresh sub-band amplitudes: the most hops one call
/// can produce.
const FRESH_COLS: usize = 11;

/// Samples in the window the sub-band spectrum is taken over.
const SPEC_WINDOW: usize = 0x3a;

/// Advance the sub-band analysis by the hops the new audio affords, update
/// the trackers from it, and on the second half-frame build the eight-band
/// spectrum.
///
/// `sub` is the `S_SUBBAND` block of the state (offsets in [`sb`]): bytes
/// `0 .. 0x620` are sixteen 49-word history rows of sub-band amplitudes, one
/// row per sub-band, and the words above them belong to
/// [`subband_analysis_frame`]. Four steps:
///
/// 1. [`subband_analysis_frame`] turns `advance` new samples into `hops`
///    eight-sample hops, producing a 16 × 11 grid of fresh sub-band amplitudes
///    (one row per sub-band, one column per hop) and the sixteen `i32` energy
///    accumulators in `acc`. It also updates the segment edges and exponents
///    that describe the history.
/// 2. [`frame_tracker_step`] folds those sixteen energies into the trackers in
///    `trk`, with `2 · hops` as the divisor and twice the history exponent
///    (`sb::HIST_EXP`), plus 7, as the energy exponent.
/// 3. [`subband_spectrum_frame`], **only when `active > 0`**, combines the
///    history rows with the fresh grid into the eight per-band spectra
///    (`spec`, `band_exp`) and the summed spectrum (`total`).
/// 4. [`shift_band_history`] slides every history row left by `hops` and
///    appends the fresh grid. Step 3 therefore sees the history *before* this
///    call's samples are folded in, and takes them from the grid instead.
///
/// In the reference `acc` and `total` are one buffer and the tail of `spec`
/// overlaps it; `acc` is consumed in step 2 before `total` is written in
/// step 3, so separate buffers behave identically.
///
/// Domain: `hops` must land in `0 ..= 11` (the grid's eleven columns), and in
/// `9 ..= 11` when `active > 0` (see [`subband_power_spectrum`]). `pcm` is the
/// 383-word analysis ring. `sub` needs `0x370` words.
///
/// Reference routine: `0x1030e5a0`.
pub(crate) fn subband_analysis_step(
    total: &mut [i16],
    spec: &mut [i16],
    band_exp: &mut [i16],
    acc: &mut [i32],
    sub: &mut [i16],
    active: i16,
    pcm: &[i16],
    advance: i16,
    trk: &mut [i16],
    taper: &[i16],
    interp_coef: &[i16],
    win: &[i16],
) {
    // The 16 x 11 grid of fresh sub-band amplitudes.
    let mut fresh = [0i16; sb::ROWS * FRESH_COLS];
    let mut rows: i16 = 0;

    let hops = subband_analysis_frame(
        sub,
        &mut fresh,
        acc,
        &mut rows,
        pcm,
        S_RING_WORDS as i16,
        advance,
        taper,
        interp_coef,
    );

    // `2·exp + 7`, formed in 16 bits and zero-extended.
    let energy_exp = (sub[sb::HIST_EXP].wrapping_mul(2).wrapping_add(7)) as u16 as i32;
    frame_tracker_step(trk, acc, energy_exp, rows);

    if active > 0 {
        // The 16 x 49 history is at the base of the sub-block, and the
        // seven-entry exponent and edge vectors sit immediately above it.
        // Nothing in the call writes `sub`, so the three views are plain
        // borrows into it rather than copies.
        subband_spectrum_frame(
            total,
            spec,
            band_exp,
            &sub[sb::HIST..sb::HIST + sb::ROWS * sb::ROW_WORDS],
            &fresh,
            hops as i16,
            &sub[sb::SEG_EXP..sb::SEG_EXP + sb::SEGMENTS],
            &sub[sb::SEG_EDGE..sb::SEG_EDGE + sb::SEGMENTS],
            trk,
            win,
        );
    }

    shift_band_history(sub, &fresh, hops as i16);
}

/// Advance the sixteen 49-word sub-band history rows by `n` samples.
///
/// `buf` is a 16 × 49 `i16` matrix. Each row is shifted left by `n` words and
/// its last `n` words are filled from `src`, which is read `n` words at a time
/// with a stride of 11 words per row.
///
/// `n` must lie in `0 ..= 11`, the width of a `src` row.
///
/// Reference routine: `0x1030e530`.
fn shift_band_history(buf: &mut [i16], src: &[i16], n: i16) {
    let keep = (sb::ROW_WORDS as i16).wrapping_sub(n);
    let rows = buf.chunks_exact_mut(sb::ROW_WORDS).take(sb::ROWS);
    for (row, fresh) in rows.zip(src.chunks_exact(FRESH_COLS)) {
        if keep > 0 {
            let k = keep as usize;
            let off = n as usize;
            row.copy_within(off..off + k, 0);
        }
        copy16(&mut row[sb::ROW_WORDS - n as usize..], fresh, n);
    }
}

/// Run the sub-band analysis over however many 8-sample hops the newly
/// arrived audio provides, and update the record of how the sub-band history
/// is segmented.
///
/// `state` is the `S_SUBBAND` block; the names below are its offsets in
/// [`sb`].
///
/// The word at `PHASE` is a **sample-phase accumulator**: `advance` is added
/// to it, the quotient by 8 is the number of complete hops now available, and
/// the remainder is written back so the phase carries into the next call.
/// Then:
///
/// * `0x1c + 8·hops` words are copied out of the ring `pcm`, ending
///   `origin - remainder` words from its base — the newest samples, backed
///   off by the leftover phase — and block-normalised from exponent 0.
/// * The seven **segment edges** at `SEG_EDGE` are updated. Each call's
///   output is produced at its own block exponent, and the edges record
///   where, in the 58-sample window [`subband_power_spectrum`] later
///   assembles, each of the last seven calls' samples begin. The upper six
///   are reduced by `hops`, floored at zero and moved down one slot; the top
///   slot becomes `0x3a - hops`, where this call's samples will start.
/// * The seven **segment exponents** at `SEG_EXP` follow them: slot `i`
///   takes slot `i + 1`'s value when segment `i` is non-empty (its edge is
///   below the next one) and `-0x8000` otherwise. The top slot, `HIST_EXP`,
///   is the history exponent [`subband_analysis`] maintains; it is read here
///   before this call's analysis updates it.
/// * `*rows` receives `2 · hops`, the number of 16-bin transforms about to be
///   taken.
/// * `acc` (16 `i32`) is zeroed, then [`subband_analysis`] runs the hops,
///   accumulating power into `acc` at exponent `2·exp + 7` and writing the
///   16 × 11 grid `out`. The 0x50 words at `INTERP_HIST` carry its
///   interpolation history between calls.
///
/// Returns the hop count.
///
/// Domain: the input buffer is 116 words, so `8·hops + 0x1c <= 116`, i.e.
/// `hops <= 11`; the output grid's eleven columns give the same bound.
///
/// Reference routine: `0x1031af90`.
fn subband_analysis_frame(
    state: &mut [i16],
    out: &mut [i16],
    acc: &mut [i32],
    rows: &mut i16,
    pcm: &[i16],
    origin: i16,
    advance: i16,
    taper: &[i16],
    interp_coef: &[i16],
) -> u16 {
    const TOP: usize = sb::SEGMENTS - 1; // the newest segment

    state[sb::PHASE] = state[sb::PHASE].wrapping_add(advance);
    let hops_i16 = state[sb::PHASE] >> 3;
    let hops = hops_i16 as u16 as u32;
    let rem = state[sb::PHASE].wrapping_add((hops_i16 as u16).wrapping_mul(0xfff8) as i16);
    let nwords = (hops.wrapping_mul(8).wrapping_add(0x1c)) as u16;
    state[sb::PHASE] = rem;

    // Only `nwords` of this is ever read.
    let mut inbuf = [0i16; 116];
    let start = (origin as i32) - (rem as i32) - (nwords as i16 as i32);
    copy16(&mut inbuf, &pcm[start as usize..], nwords as i16);

    // Move the segment edges down one slot, `hops` earlier, floored at zero;
    // the top edge is where this call's samples will start.
    for i in 0..TOP {
        let v = (state[sb::SEG_EDGE + i + 1] as i32) - (hops_i16 as i32);
        state[sb::SEG_EDGE + i] = if v > 0 { v as i16 } else { 0 };
    }
    state[sb::SEG_EDGE + TOP] = ((SPEC_WINDOW as u32).wrapping_sub(hops)) as u16 as i16;

    // Move the segment exponents down with them; an empty segment gets
    // -0x8000.
    for i in 0..TOP {
        let hi = state[sb::SEG_EDGE + i + 1] as i32;
        let lo = state[sb::SEG_EDGE + i] as i32;
        state[sb::SEG_EXP + i] = if hi - lo > 0 {
            state[sb::SEG_EXP + i + 1]
        } else {
            -0x8000i32 as i16
        };
    }

    *rows = (hops.wrapping_mul(2)) as u16 as i16;
    // The sixteen `i32` accumulators.
    acc[..0x10].fill(0);

    let mut exp: i16 = 0;
    {
        let mut sbuf = [0i16; 0x102];
        let src = snap(&mut sbuf, &inbuf[..nwords as usize]);
        normalise_to_exp(&mut inbuf, src, nwords, &mut exp);
    }
    let acc_exp = ((exp as u16 as i32) * 2 + 7) as i16;

    let mut work = [0i16; 112];
    let (head, tail) = state.split_at_mut(sb::INTERP_HIST);
    let mut hist_exp = head[sb::HIST_EXP];
    subband_analysis(
        tail,
        &mut hist_exp,
        out,
        &mut work,
        exp,
        acc,
        acc_exp,
        &inbuf,
        hops_i16,
        taper,
        interp_coef,
    );
    head[sb::HIST_EXP] = hist_exp;

    hops as u16
}

/// The sub-band analysis loop: two overlapping 32-point transforms per
/// 8-sample hop, each reduced to sixteen amplitudes, then smoothed across
/// time into one output column per hop.
///
/// For each of `frames` hops, twice over:
///
/// 1. 32 input samples are windowed with the symmetric taper
///    ([`apply_sym_window`]), the upper half written forward from word 16 and
///    the lower half backward from word 15;
/// 2. [`dft32_real`] transforms them in place;
/// 3. [`cplx_mag_sq_x2`] forms `2·(re² + im²)` for the sixteen retained bins;
/// 4. [`acc_add_shifted`] adds that power spectrum, which is at exponent
///    `2·exp`, into the caller's accumulator `acc` at `acc_exp`;
/// 5. a sixteen-word row is appended to `work`: bin 0 is the real part of the
///    DC bin floored at zero, bins 1..15 are `sqrt(power)` rescaled to `exp`
///    ([`sqrt_to_exp`]);
/// 6. the input advances by 4 samples, so consecutive transforms overlap by
///    28 of their 32 samples.
///
/// `work` begins with a 0x50-word prefix of five earlier rows, loaded from
/// `hist` on entry — verbatim if `exp` equals `*hist_exp`, otherwise rescaled
/// by [`scale_block_exp`]. That prefix is what lets the 7-tap filter reach
/// back in time.
///
/// After each hop [`interp_filter`] reduces the rows to one column of `out`
/// (sixteen bands, row stride 11, column = hop index). `work` is then slid
/// down by 0x20 words, or on the final hop its last 0x50 words are saved to
/// `hist`. `*hist_exp` is left holding `exp`.
///
/// The reference guards the interpolation with a phase-marker comparison that
/// would batch several hops into one call; with the marker's actual starting
/// values it is true on every hop. The comparison is kept as written.
///
/// Domain: a `frames < 1` only loads the prefix and stores `*hist_exp = exp`;
/// `input` must hold `0x20 + 4·(2·frames - 1)` words, `work` `0x70` words and
/// `out` `16·11` words.
///
/// Reference routine: `0x1031ab80`.
fn subband_analysis(
    hist: &mut [i16],
    hist_exp: &mut i16,
    out: &mut [i16],
    work: &mut [i16],
    exp: i16,
    acc: &mut [i32],
    acc_exp: i16,
    input: &[i16],
    frames: i16,
    taper: &[i16],
    interp_coef: &[i16],
) {
    let last = (frames as i32) - 1;
    // The phase marker starts at 0 when there is more than one hop, otherwise
    // at the final hop index — a single-hop call flushes immediately.
    let mut marker: i32 = if last > 0 {
        0
    } else {
        ((frames as i32) - 1) as u16 as i32
    };

    if (exp as u16) == (*hist_exp as u16) {
        copy16(work, hist, 0x50);
    } else {
        scale_block_exp(work, hist, 0x50, *hist_exp as u16 as i32, exp as i32);
    }

    let pow_exp = (exp.wrapping_mul(2)) as u16 as i16;

    if frames < 1 {
        *hist_exp = exp;
        return;
    }

    let mut spec = [0i16; 32];
    let mut power = [0i32; 16];

    let mut col: i32 = 0; // output column for `interp_filter`
    let mut wp: usize = 0x50; // running write cursor into `work`
    let mut in_off: usize = 0;

    for hop in 0..frames as i32 {
        for _ in 0..2 {
            apply_sym_window(&mut spec, &input[in_off..], 0x20, 0x10, taper, 0x20);
            dft32_real(&mut spec);
            let dc = spec[0];
            cplx_mag_sq_x2(&mut power, &spec, 0x10);
            in_off += 4;
            acc_add_shifted(&power, pow_exp, acc, acc_exp, 0x10);

            work[wp] = if dc > 0 { dc } else { 0 };
            for j in 0..15usize {
                work[wp + 1 + j] = sqrt_to_exp(power[1 + j], pow_exp, exp) as i16;
            }
            wp += 0x10;
        }

        // `marker` starts at 0 and both it and `hop` advance by one per
        // iteration, so they never diverge and this test is always true: the
        // interpolation runs once per hop with a width of one column. The
        // comparison is kept because the reference makes it.
        if (hop as i16) == (marker as i16) {
            interp_filter(out, interp_coef, work, (hop - col + 1) as i16, col as i16);
            if hop == last {
                let k = ((hop - (col as i16 as i32) + 1) * 0x20) as usize;
                copy16(hist, &work[k..], 0x50);
            } else {
                work.copy_within(0x20..0x20 + 0x50, 0);
                wp -= 0x20;
            }
            col += 1;
            marker += 1;
            if (marker as i16 as i32) > last {
                marker = ((frames as i32) - 1) as u16 as i32;
            }
        }
    }

    *hist_exp = exp;
}

/// The 7-tap smoothing filter that turns transform rows into output columns,
/// applied to each of the sixteen bands.
///
/// `src` is a sequence of sixteen-word rows. For each band and column `col`
/// the output is the symmetric FIR `[c0,c1,c2,c3,c2,c1,c0]` over that band's
/// entries in the seven consecutive rows starting at row `2·col`: the taps
/// are 16 words apart and the filter moves 32 words (two rows) per column.
/// `coef` supplies `c0..c3`.
///
/// `n` columns are written per band, starting at `out[off]`, with a row stride
/// of 11 words. Each product is a wrapping 32-bit `x·c·2`; the seven are
/// summed without wrapping, rounded with `+ 0x10000` and shifted right by 17.
///
/// Reference routine: `0x1031adf0`.
fn interp_filter(out: &mut [i16], coef: &[i16], src: &[i16], n: i16, off: i16) {
    let c = [
        coef[0] as i32,
        coef[1] as i32,
        coef[2] as i32,
        coef[3] as i32,
    ];
    let taps: [(isize, usize); 7] = [
        (-64, 0),
        (-48, 1),
        (-32, 2),
        (-16, 3),
        (32, 0),
        (16, 1),
        (0, 2),
    ];
    for row in 0..16isize {
        let first = off as isize + FRESH_COLS as isize * row;
        for col in 0..n as isize {
            let b = 64 + row + 32 * col;
            let mut sum = 0i64;
            for &(d, ci) in taps.iter() {
                let prod = (src[(b + d) as usize] as i32)
                    .wrapping_mul(c[ci])
                    .wrapping_mul(2);
                sum += prod as i64;
            }
            out[(first + col) as usize] = ((sum + 0x10000) >> 17) as i16;
        }
    }
}

/// 32-point real DFT, in place.
///
/// The input is folded into its even (sum) and odd (difference) halves with a
/// 1/2 scale. Each of bins 1..15 is then a dot product of those halves with
/// the Q15 twiddle table at `0x103821a0` ([`tables::TWIDDLE32`]), doubled,
/// accumulated in 64 bits and shifted right by 19. Bin 0 is the sum of the
/// even half shifted right by 3, with a zero imaginary part. The output
/// overwrites the input as interleaved `(real, imag)` pairs for bins 0..15;
/// the Nyquist bin is not produced.
///
/// The reference takes each dot product over all sixteen (cosine) or fifteen
/// (sine) taps. Every product fits 32 bits and the sums are exact, so the
/// terms can be regrouped freely, and the twiddles a bin meets are mirrored
/// about the middle tap: tap `16 - k` carries the same coefficient as tap
/// `k`, negated for the cosines of odd bins and the sines of even ones. The
/// taps are therefore folded once more, into sums and differences, and each
/// bin multiplies the half-length vector its parity selects ([`DFT32_COS`],
/// [`DFT32_SIN`]). The result is identical for half the multiplies.
///
/// `buf` must be 32 words.
///
/// Reference routine: `0x1031ffa0`.
fn dft32_real(buf: &mut [i16]) {
    let mut t = [0i16; 32];
    t[0] = buf[0] >> 1;
    for k in 0..15 {
        let hi = buf[31 - k] as i32;
        let lo = buf[1 + k] as i32;
        t[1 + k] = ((hi + lo) >> 1) as i16;
        t[17 + k] = ((lo - hi) >> 1) as i16;
    }
    let mid = buf[16];
    t[16] = mid >> 1;

    let mut sum = 0i32;
    for &x in &t[..17] {
        sum = sum.wrapping_add(x as i32);
    }
    buf[0] = (sum >> 3) as i16;
    buf[1] = 0;

    // The second fold. Row 0 of each pair feeds the even bins, row 1 the odd
    // ones. Cosine taps 8 and 16 and sine tap 8 have no mirror and are
    // carried over as they are.
    let (even, odd) = t.split_at(16);
    let mut cos_in = [[0i32; DFT32_COS_TAPS]; 2];
    let mut sin_in = [[0i32; DFT32_SIN_TAPS]; 2];
    for k in 1..8 {
        let (near, far) = (even[k] as i32, even[16 - k] as i32);
        cos_in[0][k - 1] = near + far;
        cos_in[1][k - 1] = near - far;
        let (near, far) = (odd[k] as i32, odd[16 - k] as i32);
        sin_in[0][k - 1] = near - far;
        sin_in[1][k - 1] = near + far;
    }
    for parity in 0..2 {
        cos_in[parity][7] = even[8] as i32;
        cos_in[parity][8] = odd[0] as i32;
        sin_in[parity][7] = odd[8] as i32;
    }

    let dc = (t[0] as i64) << 16;
    let bins = buf[2..].chunks_exact_mut(2);
    for (m, (bin, (cos, sin))) in bins.zip(DFT32_COS.iter().zip(&DFT32_SIN)).enumerate() {
        // `m` is the bin number less one, so its parity is the opposite.
        let parity = !m & 1;
        let re: i64 = cos
            .iter()
            .zip(&cos_in[parity])
            .map(|(&c, &x)| (c as i32 * x) as i64)
            .sum();
        let im: i64 = sin
            .iter()
            .zip(&sin_in[parity])
            .map(|(&c, &x)| (c as i32 * x) as i64)
            .sum();
        bin[0] = ((dc + 2 * re) >> 0x13) as i16;
        bin[1] = ((2 * im) >> 0x13) as i16;
    }
}

/// Taps per bin in [`DFT32_COS`]: seven mirrored pairs, then taps 8 and 16.
const DFT32_COS_TAPS: usize = 9;

/// Taps per bin in [`DFT32_SIN`]: seven mirrored pairs, then tap 8.
const DFT32_SIN_TAPS: usize = 8;

/// The tap of the unfolded transform that position `i` of a folded row stands
/// for: 1..=8, then 16.
const fn dft32_tap(i: usize) -> usize {
    if i < 8 {
        i + 1
    } else {
        16
    }
}

/// Entry `m·k mod 32` of the interleaved `(cos, sin)` twiddle table: the
/// coefficient the reference's index walk reaches at tap `k` of bin `m`.
const fn dft32_twiddle(m: usize, k: usize, sin: bool) -> i16 {
    tables::TWIDDLE32[((m * k) & 0x1f) * 2 + sin as usize]
}

/// [`dft32_real`]'s coefficient rows, `[m - 1][i]` for bin `m`.
///
/// Building them also checks the property the fold relies on: for every bin,
/// the coefficient at tap `16 - k` is that at tap `k`, with the sign the
/// fold assumes.
const fn dft32_rows<const TAPS: usize>(sin: bool) -> [[i16; TAPS]; 15] {
    let mut r = [[0i16; TAPS]; 15];
    let mut m = 1usize;
    while m < 16 {
        let mut i = 0usize;
        while i < TAPS {
            r[m - 1][i] = dft32_twiddle(m, dft32_tap(i), sin);
            i += 1;
        }
        // Odd-bin cosines and even-bin sines change sign across the mirror.
        let flips = (m % 2 == 1) != sin;
        let mut k = 1usize;
        while k < 8 {
            let (near, far) = (dft32_twiddle(m, k, sin), dft32_twiddle(m, 16 - k, sin));
            assert!(far == if flips { -near } else { near });
            k += 1;
        }
        m += 1;
    }
    r
}

/// [`dft32_rows`] for the real (cosine) part.
static DFT32_COS: [[i16; DFT32_COS_TAPS]; 15] = dft32_rows(false);

/// [`dft32_rows`] for the imaginary (sine) part.
static DFT32_SIN: [[i16; DFT32_SIN_TAPS]; 15] = dft32_rows(true);

/// Build the eight-band sub-band spectrum and the summed spectrum that goes
/// with it.
///
/// `hist` is the 16 × 49 sub-band history and `fresh` the 16 × 11 grid of new
/// amplitudes, one row per sub-band in each; the sixteen rows are taken as
/// eight bands of two rows each. Each row is turned into a 32-bin
/// power spectrum over time by [`subband_power_spectrum`] and accumulated two
/// ways: the two rows of a band together into `spec`, and all sixteen,
/// weighted, into `total`. `exps` and `edges` are the seven segment exponents
/// and edges, the same for every row; the largest exponent ([`vec_max`]) is
/// the common exponent every row is rebased to.
///
/// Bins 0 and 1 of every row's spectrum are forced to zero before anything
/// else is done with it.
///
/// **The weight depends on the band.** [`speech_activity_gate`] runs once. If
/// it rejects the frame, no weight is applied: every row enters `total`
/// unscaled. Otherwise:
///
/// * **Band 0** (rows 0 and 1) uses [`log_energy_to_gain`], called for each
///   row with the row's index within the band. Band 0 alone also has its
///   *per-band* spectrum scaled by the same gain and its exponent raised by
///   the gain's, so the gain reaches `spec` as well as `total`.
/// * **Bands 1..7** use [`subband_row_weight`] indexed by the running row
///   number `2 ..= 15`, applied only to the copy that enters `total`.
///
/// **`spec` is used at two widths.** While a band is being built it holds 32
/// `i32` power bins at word `band · 32`; [`block_add_sat`] adds the band's
/// second row to them, and [`block_normalise_to_q15`] then narrows the sum to
/// 32 `i16` words at the same offset, leaving the exponent in
/// `band_exp[band]`. The `i32` form is twice as long as the stride, so each
/// band's upper half is scratch that the next band overwrites, and band 7's
/// is left behind in words `0x100 .. 0x120`. The result is the eight
/// contiguous 32-word blocks that `band_voicing_decision` reads.
///
/// `total` receives the 32 bins summed over all sixteen rows with
/// [`block_add_sat`], starting from exponent `-30`, and normalised to Q15 at
/// the end; the running exponent is truncated to 16 bits after every step and
/// the final one is discarded.
///
/// Domain: `spec` at least `0x120` words, `total` 32, `band_exp` 8, `hist`
/// `16·49`, `fresh` `16·11`, `9 <= new_len <= 11`.
///
/// Reference routine: `0x1030e100`.
fn subband_spectrum_frame(
    total: &mut [i16],
    spec: &mut [i16],
    band_exp: &mut [i16],
    hist: &[i16],
    fresh: &[i16],
    new_len: i16,
    exps: &[i16],
    edges: &[i16],
    state: &[i16],
    win: &[i16],
) {
    let target = vec_max(exps, 7) as u16 as i32;

    let mut level = 0i16;
    let mut lexp = 0i16;
    let mut vflag = 0i16;
    let gate = speech_activity_gate(state, &mut level, &mut lexp, &mut vflag) as u16 as i16;
    // The exponent and the flag are zero-extended, as in the reference, so
    // the two `i32` arguments below are never negative.
    let lexp32 = lexp as u16 as i32;
    let flag32 = vflag as u16 as i32;

    let mut acc = [0i32; 32];
    let mut acc_exp: u16 = 0xffe2; // -30

    let mut work16 = [0i16; 80];
    let mut half1 = [0i32; 32]; // the band's second row's spectrum

    for band in 0..8usize {
        let base = band * 16; // `i32` index of this band's block
        let mut seg_exp = [0u16; 2];
        let mut gain_m = 0i16;
        let mut gain_e = 0u16;

        // `half` is the row within the band as well as its exponent's index.
        #[allow(clippy::needless_range_loop)]
        for half in 0..2usize {
            let row = 2 * band + half; // the sub-band, 0 ..= 15
            let mut mag = [0i32; 32];
            let e = subband_power_spectrum(
                &mut mag,
                &hist[row * sb::ROW_WORDS..],
                &fresh[row * FRESH_COLS..],
                new_len,
                edges,
                exps,
                target,
                &mut work16,
                win,
            );
            seg_exp[half] = e as u16;
            mag[0] = 0;
            mag[1] = 0;

            let mut uexp = e as u16 as u32;
            let mut weighted = [0i32; 32];
            if gate == 0 {
                weighted = mag;
            } else {
                let scale;
                let bexp;
                if band == 0 {
                    gain_e = log_energy_to_gain(&mut gain_m, state, half as i16) as u16;
                    scale = gain_m;
                    bexp = gain_e;
                } else {
                    let mut s = 0i16;
                    bexp =
                        subband_row_weight(&mut s, state, level, lexp32, row as i16, flag32) as u16;
                    scale = s;
                }
                for (w, &m) in weighted.iter_mut().zip(&mag) {
                    *w = mul_q15(m, scale as i32);
                }
                uexp = uexp.wrapping_add(bexp as u32);
                if band == 0 {
                    for m in &mut mag {
                        *m = mul_q15(*m, gain_m as i32);
                    }
                    seg_exp[half] = (gain_e as i16).wrapping_add(seg_exp[half] as i16) as u16;
                }
            }

            if half == 0 {
                for (k, &m) in mag.iter().enumerate() {
                    write_i32(spec, 2 * (base + k), m);
                }
            } else {
                half1 = mag;
            }

            let src = acc;
            acc_exp =
                block_add_sat(&mut acc, &src, &weighted, acc_exp as i16, uexp as i16, 0x20) as u16;
        }

        // Add the band's two rows together, then narrow the block to `i16`.
        let mut blk = [0i32; 32];
        for (k, b) in blk.iter_mut().enumerate() {
            *b = read_i32(spec, 2 * (base + k));
        }
        let src = blk;
        band_exp[band] = block_add_sat(
            &mut blk,
            &src,
            &half1,
            seg_exp[0] as i16,
            seg_exp[1] as i16,
            0x20,
        );
        for (k, &b) in blk.iter().enumerate() {
            write_i32(spec, 2 * (base + k), b);
        }
        let mut out = [0i16; 32];
        block_normalise_to_q15(&mut out, &blk, 0x20, &mut band_exp[band]);
        spec[band * 32..band * 32 + 32].copy_from_slice(&out);
    }

    let mut e = acc_exp as i16;
    block_normalise_to_q15(total, &acc, 0x20, &mut e);
}

/// Assemble the last 58 amplitudes of one sub-band row, put them on a common
/// block exponent, and take their 64-point power spectrum.
///
/// `hist` is the row's 49-word history and `fresh` its `new_len` new
/// amplitudes. The history was written over several calls, each at its own
/// block exponent; a single transform of the concatenation is only meaningful
/// once the pieces share one, which is what the [`rebase_block_exp`] loop
/// does.
///
/// 1. The last `0x3a - new_len` words of `hist` (those ending at word 49) are
///    copied to `work` and the `new_len` words of `fresh` appended, so `work`
///    holds exactly `0x3a = 58` samples with the newest last. This reads
///    `hist` from word `new_len - 9`, so `new_len` must be at least 9.
/// 2. `edges[0..7]` are segment start offsets inside that 58-word buffer and
///    `exps[0..7]` the segments' exponents. Segments `0..6` run to the next
///    edge; segment 6 runs from `edges[6]` to 58. Each is shifted to the
///    common exponent `target`.
/// 3. [`windowed_power_spectrum`] windows the 58 samples with the 29-tap
///    half-window `win`, zero-pads them to 64, takes the real transform in
///    place and squares the 32 retained bins into `mag`.
///
/// Returns the exponent of `mag`, which is twice the transform's because the
/// bins are squared.
///
/// Reference routine: `0x1030e460`.
fn subband_power_spectrum(
    mag: &mut [i32],
    hist: &[i16],
    fresh: &[i16],
    new_len: i16,
    edges: &[i16],
    exps: &[i16],
    target: i32,
    work: &mut [i16],
    win: &[i16],
) -> i16 {
    const TOP: usize = sb::SEGMENTS - 1; // the newest segment
    const N: usize = SPEC_WINDOW;

    let keep = (N as u32).wrapping_sub(new_len as u16 as u32) as i16;
    // The last `keep` words of the 49-word row: 49 - (58 - new_len).
    let start = (new_len as i32).wrapping_sub(9) as usize;
    copy16(work, &hist[start..], keep);
    copy16(&mut work[keep as u16 as usize..], fresh, new_len);

    for i in 0..TOP {
        let at = edges[i] as usize;
        let n = edges[i + 1].wrapping_sub(edges[i]) as u16;
        let mut sbuf = [0i16; N];
        let src = snap(&mut sbuf, &work[at..at + n as usize]);
        rebase_block_exp(&mut work[at..], src, n, exps[i] as i32, target);
    }
    let at = edges[TOP] as usize;
    let n = (N as u32).wrapping_sub(edges[TOP] as u16 as u32) as u16;
    let mut sbuf = [0i16; N];
    let src = snap(&mut sbuf, &work[at..at + n as usize]);
    rebase_block_exp(&mut work[at..], src, n, exps[TOP] as i32, target);

    let mut ibuf = [0i16; N];
    let input = snap(&mut ibuf, &work[..N]);
    windowed_power_spectrum(
        Some(mag),
        input,
        target,
        win,
        0,
        N as i16,
        (N / 2) as i16,
        work,
        6,
        0,
    )
}

/// Window a signal segment, transform it, and optionally form its power
/// spectrum.
///
/// 1. [`apply_sym_window`] multiplies `win_count` input samples by the
///    symmetric window `win` and lays them into `fft` around `out_off`,
///    zero-filling the rest of the `n = 1 << log2n` words.
/// 2. [`rfft_forward`] takes the real transform in place. Its block-exponent
///    input is the sum `exp_sig + exp_win`; its result is zero-extended from
///    16 bits before use.
/// 3. When `mag` is supplied, [`cplx_mag_sq_x2`] squares `n/2 + extra` complex
///    bins into it and the returned exponent is **doubled**, because the
///    magnitudes are squares. With `mag` absent the undoubled exponent of the
///    complex spectrum is returned.
///
/// `extra` is also passed to `rfft_forward` as its `stage_flag`. The one
/// caller, [`subband_power_spectrum`], passes 0 and so gets `n/2` bins.
///
/// Domain: `4 <= log2n <= 8`; `out_off` must be 0 or at least
/// `win_count / 2`; `fft` needs `n + 2` words.
///
/// Reference routine: `0x1030d810`.
fn windowed_power_spectrum(
    mag: Option<&mut [i32]>,
    input: &[i16],
    exp_sig: i32,
    win: &[i16],
    exp_win: i32,
    win_count: i16,
    out_off: i16,
    fft: &mut [i16],
    log2n: i16,
    extra: i16,
) -> i16 {
    let n = shl16(1, log2n as u32) as i16;
    apply_sym_window(fft, input, n, out_off, win, win_count);
    let exp = rfft_forward(fft, exp_sig.wrapping_add(exp_win), log2n, extra) as u16 as i32;
    match mag {
        None => exp as i16,
        Some(m) => {
            let count = (n >> 1).wrapping_add(extra);
            cplx_mag_sq_x2(m, fft, count);
            exp.wrapping_mul(2) as i16
        }
    }
}

/// The weight one sub-band row's spectrum is given in the summed spectrum,
/// as a mantissa (written to `out_mant`) and an exponent (returned).
///
/// `band` is the row number, `0 ..= 15`; `st` is the tracker block (offsets
/// in [`lvl`]); `base` and `exp` are the level and exponent
/// [`speech_activity_gate`] produced.
///
/// A threshold that falls with the row number is formed as the lower of two
/// ramps: with `k = band << 11`, `0x10000000 - k·0x2222` shifted by `5 - exp`
/// and biased by `base << 16`, and `-0x30000000 - k·0x4444` shifted the same
/// way. The row's tracked noise floor — mantissa `NOISE_FLOOR[band]`,
/// exponent `NOISE_FLOOR_EXP[band]`, a base-2 logarithm — is aligned to
/// `exp`; for `band > 8` with a non-zero `high_band_active` it is raised to
/// the base-2 log of the tracked band energy at `BAND_ENERGY[band]` /
/// `BAND_ENERGY_EXP[band]` when that is larger.
///
/// The margin is the threshold minus that floor. A negative margin gives
/// `2^margin` via [`pow2_frac`], renormalised; a non-negative one gives
/// `0x4000` at exponent 1, i.e. 1.0. So a row whose noise floor is above the
/// threshold is weighted down.
///
/// Only the low 16 bits of `high_band_active` are tested.
///
/// Reference routine: `0x1030ed30`.
fn subband_row_weight(
    out_mant: &mut i16,
    st: &[i16],
    base: i16,
    exp: i32,
    band: i16,
    high_band_active: i32,
) -> i16 {
    let k = band.wrapping_shl(11);
    let s = (5i32 - exp) as i16;

    let mut a = (k as i32).wrapping_mul(-0x2222).wrapping_add(0x10000000);
    a = shift32(a, s);
    a = a.wrapping_add((base as i32).wrapping_mul(0x10000));
    let mut b = (k as i32).wrapping_mul(-0x4444).wrapping_add(-0x30000000);
    b = shift32(b, s);
    if a < b {
        b = a;
    }

    let idx = band as usize;
    let mut floor = (st[lvl::NOISE_FLOOR + idx] as i32) << 16;
    floor = shift32(
        floor,
        st[lvl::NOISE_FLOOR_EXP + idx].wrapping_sub(exp as i16),
    );

    if (high_band_active as i16) != 0 && band > 8 {
        let l = log2_q(st[lvl::BAND_ENERGY + idx], st[lvl::BAND_ENERGY_EXP + idx]);
        let ln = norm_scan_or_zero(l) as u16 as u32;
        let v = high16(shl_sat(
            ((l as u32) << (ln & 0x1f)) as i32,
            (0x0fu32.wrapping_sub(ln) as i32).wrapping_sub(exp) as i16,
        ));
        if high16(floor) < v {
            floor = (v as i32) << 16;
        }
    }

    let margin = b.wrapping_sub(floor);
    if margin < 0 {
        let arg = ((high16(margin) as i32)
            .wrapping_mul(0x8000)
            .wrapping_add(((((margin as u32) & 0xffff) << 0xe) as i32) >> 0xf))
            >> 9;
        let mut e = 0i16;
        let m = pow2_frac(arg, &mut e);
        let sh = if m == 0 { 0i16 } else { norm_scan(m) as i16 };
        *out_mant = high16(((m as u32) << (sh as u32 & 0x1f)) as i32);
        return e.wrapping_sub(sh);
    }
    *out_mant = 0x4000;
    1
}

/// The gain applied to band 0 of the sub-band spectrum, from the tracker's
/// history of how far the lowest bands stand above their noise floors.
///
/// `state` is the tracker block. Of its two three-step histories (newest
/// first), `lvl::BAND0_DIST` gives band 0's distance above its floor one and
/// two tracker steps back (`b1`, `b2`), and the first word of each older row
/// of `lvl::PAIR_DIST` the same for the lowest band pair (`p1`, `p2`). The
/// log term is the mean of `b1` and `b2` (each halved before adding, so the
/// sum cannot overflow); for `half > 0` it becomes `2·(p1 + p2)` minus that
/// mean instead. `0x12000000` is
/// then subtracted. A non-negative remainder means the gain is at its
/// ceiling, and `0x4000` at exponent 1 (1.0) is returned.
/// Otherwise the remainder is multiplied by about 0.667 (high word by
/// `0xaac0`, low word by `0x5560 >> 15`), shifted down by 9 and
/// exponentiated with [`pow2_frac`]; the result is renormalised and raised to
/// `0x51eb · 2^-6` (0.01) if it is below that ([`mant_exp_lt`]).
///
/// Returns the exponent; the mantissa is written to `out`.
///
/// Reference routine: `0x1030eed0`.
fn log_energy_to_gain(out: &mut i16, state: &[i16], half: i16) -> i16 {
    // Band 0's distance, and the lowest band pair's, one and two steps back.
    let (b1, b2) = (state[lvl::BAND0_DIST + 1], state[lvl::BAND0_DIST + 2]);
    let (p1, p2) = (state[lvl::PAIR_DIST + 8], state[lvl::PAIR_DIST + 16]);

    let mut acc = (((b2 as i32) << 16) >> 1).wrapping_add(((b1 as i32) << 16) >> 1);
    if half > 0 {
        let c = (p2 as i32).wrapping_add(p1 as i32);
        acc = (c.wrapping_mul(0x10000).wrapping_sub(acc >> 1)).wrapping_mul(2);
    }
    let d = acc.wrapping_sub(0x1200_0000);
    if d >= 0 {
        *out = 0x4000;
        return 1;
    }
    let hi = ((d >> 16) as i16 as i32).wrapping_mul(0xaac0);
    let lo = ((d as u32 & 0xffff) as i32).wrapping_mul(0x5560) >> 15;
    let mut exp: i16 = 0;
    let m = pow2_frac(hi.wrapping_add(lo) >> 9, &mut exp);
    let nrm = if m == 0 { 0u16 } else { norm_scan(m) as u16 };
    let e = exp.wrapping_sub(nrm as i16);
    let mant = ((m.wrapping_shl(nrm as u32 & 0x1f)) >> 16) as i16;
    if mant_exp_lt(mant, e, 0x51eb, -6) {
        *out = 0x51eb;
        return -6;
    }
    *out = mant;
    e
}

/// The speech-activity gate for the sub-band spectrum weights.
///
/// `state` is the tracker block (offsets in [`lvl`]). Two quantities are
/// measured: the largest of the sixteen band noise floors (mantissas at
/// `NOISE_FLOOR`, exponents at `NOISE_FLOOR_EXP`; on a tie the earlier band
/// is kept), and the total of the eight tracked upper-band energies, the
/// upper halves of `BAND_ENERGY` / `BAND_ENERGY_EXP`, summed with
/// [`add_norm`].
///
/// The frame passes if the total exceeds `0x7a12·2^-10`, or if it exceeds
/// `0xc35·2^-10` and also 0.55 times the wideband energy tracker
/// (`WIDEBAND`/`WIDEBAND_EXP`); either of these also sets `*flag` to 1.
/// Failing both, the frame is rejected only when all three of these hold:
/// the background level `BACKGROUND` is at most `-0x1e00`, the largest
/// noise floor is not above `-0x5000·2^5`, and the long-term level
/// `LONG_TERM` is at least `0xf00` above the background level.
///
/// `*flag` is always loaded from the high-band activity flag
/// `HIGH_BAND_ACTIVE` first, so it keeps that value unless an energy test
/// sets it. On
/// acceptance the mean of the first eight noise floors, aligned to exponent
/// 5 and floored at `-0x7000`, is written to `*level` with `*exp = 5`, and 1
/// is returned. A rejected frame returns 0 and leaves `*level` and `*exp`
/// untouched.
///
/// Reference routine: `0x1030dd30`.
fn speech_activity_gate(state: &[i16], level: &mut i16, exp: &mut i16, flag: &mut i16) -> i32 {
    let floors = &state[lvl::NOISE_FLOOR..lvl::NOISE_FLOOR + 16];
    let floor_exps = &state[lvl::NOISE_FLOOR_EXP..lvl::NOISE_FLOOR_EXP + 16];

    let mut best_m = floors[0];
    let mut best_e = floor_exps[0];
    for (&m, &e) in floors.iter().zip(floor_exps).skip(1) {
        if mant_exp_gt(m, e, best_m, best_e) {
            best_m = m;
            best_e = e;
        }
    }

    // The upper eight of the sixteen tracked band energies.
    let mut tot_e: i16 = 0;
    let mut tot_m: i16 = 0;
    for j in 8..16 {
        tot_m = add_norm(
            tot_m,
            tot_e,
            state[lvl::BAND_ENERGY + j],
            state[lvl::BAND_ENERGY_EXP + j],
            &mut tot_e,
        );
    }
    *flag = state[lvl::HIGH_BAND_ACTIVE];

    let mut active = mant_exp_gt(tot_m, tot_e, 0x7a12, -10);
    if active {
        *flag = 1;
    } else {
        if mant_exp_gt(tot_m, tot_e, 0xc35, -10) {
            let t =
                (((state[lvl::WIDEBAND] as i32).wrapping_mul(0x8ccc) >> 16) as u32 & 0xffff) as u16;
            if mant_exp_gt(tot_m, tot_e, t as i16, state[lvl::WIDEBAND_EXP]) {
                *flag = 1;
                active = true;
            }
        }
        if !active
            && (state[lvl::BACKGROUND] as i32).wrapping_add(0x1e00) <= 0
            && !mant_exp_gt(best_m, best_e, 0xb000u16 as i16, 5)
            && (state[lvl::LONG_TERM] as i32)
                .wrapping_sub(state[lvl::BACKGROUND] as i32)
                .wrapping_sub(0xf00)
                >= 0
        {
            return 0;
        }
    }

    let mut acc: i64 = 0;
    for (&m, &e) in floors.iter().zip(floor_exps).take(8) {
        let v = shift32((m as i32) << 16, e.wrapping_sub(5));
        acc = acc.wrapping_add(v as i64);
    }
    let mut r = (((acc >> 3) as u32 as i32) >> 16) as i16;
    if r < -0x7000 {
        r = -0x7000;
    }
    *level = r;
    *exp = 5;
    1
}
