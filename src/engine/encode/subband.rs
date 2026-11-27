//! Sub-band analysis: the hop-by-hop 16-band transform over the input
//! history, the eight-band energy spectrum built from it, and the
//! speech-activity measures that spectrum feeds.

use crate::engine::bfp::{add_norm, compare_scaled, mant_exp_gt, sqrt_to_exp};
use crate::engine::encode::front_end::apply_sym_window;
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

/// Advance the encoder's sub-band front end by the hops the new
/// audio affords, then build the eight-band spectrum from them.
///
/// Four steps, in order:
///
/// 1. [`subband_analysis_frame`] converts `advance` new samples
///    into `hops` eight-sample analysis hops — the phase accumulator at
///    `sub[0x6dc]` carries the remainder between calls — and produces a
///    16 × 11 grid of sub-band amplitudes plus the 16 `i32` energy
///    accumulators. It also ages the band hold counters and peak trackers that
///    live immediately above the history in `sub[0x620 … 0x63c]`.
/// 2. [`frame_tracker_step`] folds those 16 energies into the
///    long-term level and gain trackers held in `trk`, with `2 · hops` as the
///    divisor and `2 · sub[0x62c] + 7` as the energy exponent.
/// 3. [`subband_spectrum_frame`], **only when `active > 0`**,
///    tiles the 784-word band history against the fresh grid into eight bands ×
///    two half-frames and produces the per-band spectra, their exponents, and
///    the summed spectrum. The peak/counter pair the previous step just aged is
///    what it uses as its per-segment block exponents and band edges.
/// 4. [`shift_band_history`] slides all sixteen 49-word history
///    rows left by `hops` and appends the fresh grid — so step 3 always sees
///    the history *before* this call's samples were folded in, and the next
///    call sees them.
///
/// **The caller aliases three of these buffers**, and an implementation is free
/// to keep them separate. [`analyse_frame`] passes one 64-byte stack slot as both
/// `acc` and `total`, which is safe because `acc` is consumed in step 2 before
/// `total` is written in step 3; and it places `spec` so that its last 64 bytes
/// *are* that slot, which is safe because those bytes are band 7's `i32`
/// scratch, written before and overwritten by `total` at the very end of
/// step 3. Neither alias is observable from inside this function.
///
/// Domain: `hops` must land in `0 ..= 11` (the analysis stage's 116-word input
/// buffer and the grid's eleven columns), so `sub[0x6dc] + advance <= 95`.
/// `pcm` is the 383-word analysis ring, indexed from its base with
/// `origin = 0x17f`. `sub` needs `0x370` words, of which `0 .. 0x310` is the
/// 16 × 49 band history.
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
    // The reference's 352-byte stack local: the 16 x 11 grid of fresh samples.
    let mut fresh = [0i16; 16 * 11];
    let mut rows: i16 = 0;

    let hops = subband_analysis_frame(
        sub,
        &mut fresh,
        acc,
        &mut rows,
        pcm,
        0x17f,
        advance,
        taper,
        interp_coef,
    );

    // `2·exp + 7`, formed in 16 bits and zero-extended.
    let energy_exp = (sub[0x62c / 2].wrapping_mul(2).wrapping_add(7)) as u16 as i32;
    frame_tracker_step(trk, acc, energy_exp, rows);

    if active > 0 {
        // `hist` is the 16 x 49 band history at the base of the sub-block, and
        // the seven-entry exponent and edge vectors sit immediately above it.
        // Nothing in the call writes `sub`, so the three views are plain
        // borrows into it rather than copies.
        subband_spectrum_frame(
            total,
            spec,
            band_exp,
            &sub[..0x310],
            &fresh,
            hops as i16,
            &sub[0x310..0x317],
            &sub[0x317..0x31e],
            trk,
            win,
        );
    }

    shift_band_history(sub, &fresh, hops as i16);
}

/// Advance sixteen 49-word band histories by `n` samples.
///
/// The buffer is a 16 × 49 `i16` matrix. Each row is shifted left by `n` words
/// and the vacated tail is filled from `src`, which is read with a stride of 11
/// words per row. This is the analysis delay line's per-frame update.
///
/// `n` must lie in `0..=0x31`: the reference computes `0x31 - n` as a word count
/// and indexes the row at that offset.
///
/// Reference routine: `0x1030e530`.
fn shift_band_history(buf: &mut [i16], src: &[i16], n: i16) {
    let keep = 0x31i16.wrapping_sub(n);
    let mut row = 0usize;
    let mut s = 0usize;
    for _ in 0..16 {
        if keep > 0 {
            let k = keep as usize;
            let off = n as usize;
            buf.copy_within(row + off..row + off + k, row);
        }
        copy16(&mut buf[row + (0x31 - n as usize)..], &src[s..], n);
        row += 0x31;
        s += 0xb;
    }
}

/// Advance the encoder's sub-band analysis by however many
/// 8-sample hops the newly-arrived audio provides, and age the band trackers by
/// the same amount.
///
/// The word at `state + 0x6dc` is a **sample-phase accumulator**: `advance`
/// samples are added to it, the quotient by 8 is the number of complete
/// analysis hops now available, and the remainder is written back so the phase
/// carries into the next frame. Everything else scales with that hop count:
///
/// * `0x1c + 8·hops` words are copied out of the analysis history ring, ending
///   `origin - remainder` words from the ring base — i.e. the newest samples,
///   backed off by the leftover phase — and block-normalised from exponent 0.
/// * The six **band hold counters** at `state + 0x630 … 0x63a` are decremented
///   by `hops`, floored at zero, and written one word lower (`0x62e … 0x638`):
///   the array shifts down by one word per call as well as counting down. The
///   new top counter is seeded to `0x3a - hops`.
/// * The six **band peak values** at `state + 0x620 … 0x62a` are refreshed from
///   that counter array: a band whose counter *rose* over its neighbour keeps
///   its successor's value, otherwise it is reset to `-0x8000`. This is the
///   hold-and-decay peak tracker the pitch/voicing decision reads.
/// * `*rows` receives `2 · hops` — the number of 16-bin spectral rows the
///   sub-band analysis is about to produce.
/// * `acc` (16 `i32`) is zeroed, then [`subband_analysis`] runs
///   the hops: 32-point transforms, magnitude-squared accumulation into `acc`
///   at exponent `2·exp + 7`, square roots into the 16 × 11 output grid `out`,
///   with the 0x50-word history at `state + 0x63c` carrying the filter's
///   overlap between calls and its exponent at `state + 0x62c`.
///
/// Returns the hop count.
///
/// Domain: the reference's stack scratch is 116 words of input and 112 of
/// working buffer, so `hops` must satisfy `8·hops + 0x1c <= 116`, i.e.
/// `hops <= 11`; the output grid has 11 columns, one per hop, which is the same
/// bound. `pcm` is indexed from the pointer the caller passes (the 383-word
/// analysis ring, with `origin = 0x17f`).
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
    const PHASE: usize = 0x6dc / 2;
    const PEAK: usize = 0x620 / 2;
    const HIST_EXP: usize = 0x62c / 2;
    const COUNT: usize = 0x630 / 2;
    const HIST: usize = 0x63c / 2;

    state[PHASE] = state[PHASE].wrapping_add(advance);
    let hops_i16 = state[PHASE] >> 3;
    let hops = hops_i16 as u16 as u32;
    let rem = state[PHASE].wrapping_add((hops_i16 as u16).wrapping_mul(0xfff8) as i16);
    let nwords = (hops.wrapping_mul(8).wrapping_add(0x1c)) as u16;
    state[PHASE] = rem;

    // 116 words: the reference's stack buffer. Only `nwords` of it is ever read.
    let mut inbuf = [0i16; 116];
    let start = (origin as i32) - (rem as i32) - (nwords as i16 as i32);
    copy16(&mut inbuf, &pcm[start as usize..], nwords as i16);

    // Age the six band hold counters, shifting them down one word.
    for i in 0..6usize {
        let v = (state[COUNT + i] as i32) - (hops_i16 as i32);
        state[COUNT - 1 + i] = if v > 0 { v as i16 } else { 0 };
    }
    state[0x63a / 2] = (0x3au32.wrapping_sub(hops)) as u16 as i16;

    // Refresh the six band peaks from the counters.
    for i in 0..6usize {
        let hi = state[PEAK + i + 8] as i32; // +0x10 bytes
        let lo = state[PEAK + i + 7] as i32; // +0x0e bytes
        state[PEAK + i] = if hi - lo > 0 {
            state[PEAK + i + 1]
        } else {
            -0x8000i32 as i16
        };
    }

    *rows = (hops.wrapping_mul(2)) as u16 as i16;
    // The reference memsets 0x20 *words* — exactly the 16 `i32` accumulators.
    acc[..0x10].fill(0);

    let mut exp: i16 = 0;
    {
        let mut sbuf = [0i16; 0x102];
        let src = snap(&mut sbuf, &inbuf[..nwords as usize]);
        normalise_to_exp(&mut inbuf, src, nwords, &mut exp);
    }
    let acc_exp = ((exp as u16 as i32) * 2 + 7) as i16;

    let mut work = [0i16; 112];
    let (head, tail) = state.split_at_mut(HIST);
    let mut hist_exp = head[HIST_EXP];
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
    head[HIST_EXP] = hist_exp;

    hops as u16
}

/// The encoder's sub-band analysis loop: 32-point transform per
/// 10 ms hop, magnitude, square root, and interpolation onto the output grid.
///
/// For each of `frames` hops (two 16-bin rows per hop, i.e. one row per 8-sample
/// half hop) the routine:
///
/// 1. windows 32 input samples with the symmetric 32-wide taper at
///    `0x1037fed4` ([`apply_sym_window`]) into a 32-word buffer, the second
///    half written forward from word 16 and the first half backward from
///    word 15 — the standard FFT input rotation;
/// 2. takes the 32-point real DFT in place ([`dft32_real`]);
/// 3. forms `2·(re² + im²)` for the 16 retained bins ([`cplx_mag_sq_x2`]);
/// 4. accumulates that power spectrum into the caller's long-term accumulator
///    at the caller's exponent ([`acc_add_shifted`]);
/// 5. writes bin 0 as a floored-at-zero DC term and bins 1..15 as
///    `sqrt(power)` rescaled to the caller's exponent ([`sqrt_to_exp`]);
/// 6. advances the input by 4 samples — the reference's `add edi, 8` is a
///    *byte* pointer bump, so consecutive rows overlap by 28 of their 32
///    samples and one hop covers 8 new samples.
///
/// The rows land in `work` after a 0x50-word history prefix, which is seeded
/// from `hist` on entry — verbatim if the caller's exponent is unchanged since
/// last call, otherwise rescaled by [`scale_block_exp`]. That prefix is what
/// lets the 7-tap interpolation filter reach backwards.
///
/// Every time the hop counter reaches the phase marker, [`interp_filter`]
/// ([`interp_filter`], taps at `0x1037fef4`) resamples the accumulated rows into
/// `out` — 16 output bands, row stride 11 — and the working buffer is either
/// slid down by 0x20 words (the common case, keeping the history prefix
/// aligned) or, on the final hop, the tail is copied back into `hist` for the
/// next call. `*hist_exp` is left holding `exp` so the next call knows whether
/// a rescale is needed.
///
/// The exponent passed to `acc_add_shifted` is `2·exp`, because the power
/// spectrum is the square of a value carried at `exp`.
///
/// Domain: `frames >= 1` (a non-positive count only stores `*hist_exp = exp`
/// and returns); `input` must hold `0x20 + 4·(2·frames - 1)` words; `work`
/// must hold `0x50 + 0x20·frames` words; `out` must hold
/// `16·11` words from `off = 0`.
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

    let mut col: i32 = 0; // output column for interp_filter
    let mut wp: usize = 0x50; // running write cursor into `work`
    let mut hop: i32 = 0; // absolute hop index
    let mut hop16: i32 = 0; // the same, compared as i16
    let mut in_off: usize = 0;

    loop {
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

        // `marker` starts at 0 and both it and `hop16` advance by one per
        // iteration, so with the argument shape the callers use they never
        // diverge and this test is always true — the interpolation runs once
        // per hop with a width of one column. The comparison is kept because
        // the reference makes it.
        if (hop16 as i16) == (marker as i16) {
            interp_filter(out, interp_coef, work, (hop16 - col + 1) as i16, col as i16);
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

        hop += 1;
        hop16 += 1;
        if (hop16 as i16) >= frames {
            break;
        }
    }

    *hist_exp = exp;
}

/// The 16-band, 7-tap interpolation filter used to expand a
/// coarse spectral grid into the synthesis grid.
///
/// Sixteen output rows of `n` columns each (row stride 11 words in the output,
/// starting at word `off`). Every output is a symmetric 7-tap FIR
/// `[c0,c1,c2,c3,c2,c1,c0]` over `src` sampled at 16-word spacing, phase-offset
/// by the row index and hopped 32 words per column. Products are doubled Q31
/// words that may individually wrap, but they are summed in 48 bits — that is
/// what Ghidra's `CARRY4` chain encodes — then rounded with `+ 0x10000` and
/// shifted right by 17 to a 16-bit result.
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
    let mut p = off as isize;
    for row in 0..16isize {
        if n > 0 {
            for col in 0..n as isize {
                let b = 64 + row + 32 * col;
                let mut sum = 0i64;
                for &(d, ci) in taps.iter() {
                    let prod = (src[(b + d) as usize] as i32)
                        .wrapping_mul(c[ci])
                        .wrapping_mul(2);
                    sum += prod as i64;
                }
                out[p as usize] = ((sum + 0x10000) >> 17) as i16;
                p += 1;
            }
        }
        p += (0xbi16).wrapping_sub(n) as isize;
    }
}

/// 32-point real DFT, in place.
///
/// The input is folded into its even (sum) and odd (difference) halves with a
/// 1/2 scale, then each of bins 1..15 is formed by a 15-tap dot product against
/// the Q15 twiddle table at `0x103821a0`, accumulated in 64 bits and scaled
/// down by 2^19. Bin 0 is the mean (sum of the even half, /8) with a zero
/// imaginary part; the output overwrites the input as interleaved
/// `(real, imag)` pairs.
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

    // The twiddle walk `ti = m·(j+1) mod 32` depends only on the bin, so it is
    // unrolled at compile time into per-bin coefficient rows; the arithmetic
    // (32-bit wrapping product, doubled, widened, summed) is unchanged.
    let mut te = [0i32; 16];
    let mut to = [0i32; 16];
    for j in 0..16 {
        te[j] = t[1 + j] as i32;
    }
    for j in 0..15 {
        to[j] = t[17 + j] as i32;
    }
    let dc = ((t[0] as i32).wrapping_shl(16)) as i64;
    for (m, (cr, sr)) in DFT32_COS.iter().zip(DFT32_SIN.iter()).enumerate() {
        let mut acc_c: i64 = dc;
        let mut acc_s: i64 = 0;
        for j in 0..16 {
            acc_c += (cr[j] as i32).wrapping_mul(te[j]).wrapping_mul(2) as i64;
            acc_s += (sr[j] as i32).wrapping_mul(to[j]).wrapping_mul(2) as i64;
        }
        buf[2 * (m + 1)] = (acc_c >> 0x13) as i16;
        buf[2 * (m + 1) + 1] = (acc_s >> 0x13) as i16;
    }
}

/// [`dft32_real`]'s coefficient rows: `[m-1][j]` is the twiddle the reference
/// reaches at step `j` of bin `m`, i.e. entry `m·(j+1) mod 32` of the
/// interleaved `(cos, sin)` table. The cosine row has 16 taps (15 folded pairs
/// and the centre sample); the sine row has 15 and a zero pad.
const fn dft32_rows(sin: bool) -> [[i16; 16]; 15] {
    let mut r = [[0i16; 16]; 15];
    let mut m = 1usize;
    while m < 16 {
        let mut j = 0usize;
        while j < 16 {
            let k = ((m * (j + 1)) & 0x1f) * 2;
            if !sin {
                r[m - 1][j] = tables::TWIDDLE32[k];
            } else if j < 15 {
                r[m - 1][j] = tables::TWIDDLE32[k + 1];
            }
            j += 1;
        }
        m += 1;
    }
    r
}

static DFT32_COS: [[i16; 16]; 15] = dft32_rows(false);

static DFT32_SIN: [[i16; 16]; 15] = dft32_rows(true);

/// Build the encoder's eight-band sub-band spectrum and the
/// summed spectrum that goes with it.
///
/// Eight bands × two half-frames = sixteen 58-sample analysis segments, each
/// turned into a 32-bin power spectrum by [`subband_power_spectrum`]
/// ([`subband_power_spectrum`]), weighted, and accumulated two ways: per band into `spec`,
/// and across everything into `total`.
///
/// **Geometry.** `hist` advances 49 words and `fresh` 11 words per segment, so
/// the sixteen segments tile a 784-word history against 176 fresh samples. That
/// is exactly what [`subband_power_spectrum`] wants: it keeps `0x3a - 11 = 47` history words
/// starting nine words back and appends the 11 new ones to make 58. `edges` and
/// `exps` are the same seven-entry pair for every segment, and their maximum
/// (`vec_max`, [`vec_max`]) is the common block exponent every segment is
/// rebased to.
///
/// **The weight depends on the band.** [`speech_activity_gate`]
/// ([`speech_activity_gate`]) runs once. If it says the frame is not speech, no weight is
/// applied at all — every segment enters the total unscaled. Otherwise:
///
/// * **Band 0** uses [`log_energy_to_gain`], *called separately
///   for each half-frame* with the half index — the automatic-gain term. Band 0
///   alone also has its own per-band spectrum scaled in place by the same gain
///   and its exponent raised by it, so the AGC follows band 0 into `spec` as
///   well as into `total`.
/// * **Bands 1..7** use [`voicing_threshold`] indexed by the
///   running segment number `0 ..= 15`, i.e. a per-(band, half-frame)
///   threshold, applied only to the copy that enters `total`.
///
/// **`spec` is used at two widths.** During a band it holds 32 `i32` power
/// bins at byte offset `band · 0x40`; [`block_normalise_to_q15`]
/// ([`block_normalise_to_q15`]) then rewrites the first 64 bytes of that as 32 `i16` and
/// leaves the exponent in `band_exp[band]`. Because the `i32` form is 128 bytes
/// and the stride is 64, each band's upper half is scratch that the next band
/// overwrites — and band 7's upper half is simply left behind. The result is
/// the eight contiguous 32-word blocks that [`band_voicing_decision`]
/// ([`band_voicing_decision`]) reads.
///
/// `total` receives the same 32 bins summed over all sixteen segments with
/// [`block_add_sat`], whose exponent starts at `-30`; the
/// running exponent is truncated to 16 bits after every step and discarded at
/// the end.
///
/// Bins 0 and 1 of every segment are forced to zero before weighting — DC and
/// the first bin carry no voicing information and would otherwise dominate.
///
/// Domains: `spec` at least `0x120` words (576 bytes), `total` and `band_exp`
/// 32 and 8 words, `hist` `16·49` words, `fresh` `16·11`, `new_len` 11 (the
/// value the geometry above is built on).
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
    // The reference zero-extends these three out-parameters into 32-bit slots
    // before the call, so the callee's 16-bit writes leave the high halves
    // clear and the two `i32` arguments below are never negative.
    let lexp32 = lexp as u16 as i32;
    let flag32 = vflag as u16 as i32;

    let mut acc = [0i32; 32];
    let mut acc_exp: u16 = 0xffe2; // -30
    let mut seg = 0i32; // running segment index, 0 ..= 15
    let mut hist_at = 0usize;
    let mut fresh_at = 0usize;

    let mut work16 = [0i16; 80];
    let mut half1 = [0i32; 32]; // the second half-frame's spectrum

    for band in 0..8usize {
        let base = band * 16; // `i32` index of this band's block
        let mut seg_exp = [0u16; 2];
        let mut gain_m = 0i16;
        let mut gain_e = 0u16;

        // `half` selects the half-frame as well as indexing its exponent.
        #[allow(clippy::needless_range_loop)]
        for half in 0..2usize {
            let mut mag = [0i32; 32];
            let e = subband_power_spectrum(
                &mut mag,
                &hist[hist_at..],
                &fresh[fresh_at..],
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
                        voicing_threshold(&mut s, state, level, lexp32, seg as i16, flag32) as u16;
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

            seg += 1;
            hist_at += 49;
            fresh_at += 11;
        }

        // Fold the two half-frames together, then narrow the block to `i16`.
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

/// Assemble one 58-sample analysis segment from the history ring
/// plus the newest samples, put its seven sub-bands on a common block exponent,
/// and take its 64-point power spectrum.
///
/// This is the sub-band front end of the voicing decision. The seven bands come
/// out of the filterbank at seven *different* block exponents; a single
/// transform of the concatenation is only meaningful once they share one, which
/// is what the [`rebase_block_exp`] loop does.
///
/// 1. `0x3a - new_len` words of history are copied from `hist` ending 9 words
///    before `hist[new_len]`, then `new_len` words of `fresh` are appended, so
///    `work` always holds exactly `0x3a = 58` samples with the newest at the
///    top.
/// 2. `edges[0..7]` are the band start offsets inside that 58-word buffer and
///    `exps[0..7]` their exponents. Bands `0..6` run to the next edge; band 6
///    runs from `edges[6]` to 58. Each is shifted to the common exponent
///    `target`.
/// 3. [`windowed_power_spectrum`] windows the 58 samples with
///    the 29-tap half-window at [`T_SUBBAND_WINDOW`], writing the halves either
///    side of offset `0x1d`, takes the 64-point real transform in place and
///    squares the 32 retained bins into `mag`.
///
/// The returned exponent is `2 ×` the transform's, because the bins are
/// squared; the reference discards it but it is the value the caller's spectrum
/// is scaled by.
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
    let keep = (0x3au32).wrapping_sub(new_len as u16 as u32) as i16;
    // `hist + 2*new_len - 0x12` — the history is read ending nine words before
    // the point the fresh samples take over.
    let start = (new_len as i32).wrapping_sub(9) as usize;
    copy16(work, &hist[start..], keep);
    copy16(&mut work[keep as u16 as usize..], fresh, new_len);

    for i in 0..6usize {
        let at = edges[i] as usize;
        let n = edges[i + 1].wrapping_sub(edges[i]) as u16;
        let mut sbuf = [0i16; 0x3a];
        let src = snap(&mut sbuf, &work[at..at + n as usize]);
        rebase_block_exp(&mut work[at..], src, n, exps[i] as i32, target);
    }
    let at = edges[6] as usize;
    let n = (0x3au32).wrapping_sub(edges[6] as u16 as u32) as u16;
    let mut sbuf = [0i16; 0x3a];
    let src = snap(&mut sbuf, &work[at..at + n as usize]);
    rebase_block_exp(&mut work[at..], src, n, exps[6] as i32, target);

    let mut ibuf = [0i16; 0x3a];
    let input = snap(&mut ibuf, &work[..0x3a]);
    windowed_power_spectrum(Some(mag), input, target, win, 0, 0x3a, 0x1d, work, 6, 0)
}

/// Window a signal segment, transform it, and optionally form
/// its power spectrum. This is the encoder's spectral analysis front door.
///
/// Three stages, exactly as the MBE analysis model prescribes:
///
/// 1. [`apply_sym_window`] multiplies `win_count` input samples
///    by a symmetric window stored as its right half, writing the halves to
///    opposite ends of `fft` and zero-filling the gap. `fft` is `n = 1 << log2n`
///    words long (plus the two the real transform needs for the Nyquist bin),
///    so the window is zero-padded up to the transform length.
/// 2. [`rfft_forward`] takes the real transform in place. Its
///    block-exponent input is the **sum** of the two exponents the caller
///    carries, `exp_sig + exp_win`, and its return is the running scaling
///    credit (SPEC §4.3 — zero-extended from 16 bits before use).
/// 3. When `mag` is supplied, [`cplx_mag_sq_x2`] squares
///    `n/2 + extra` complex bins into it, and the returned exponent is
///    **doubled** because the magnitudes are squares. `extra` is normally 1,
///    which makes the count `n/2 + 1` — the full set of retained bins of a real
///    transform, DC through Nyquist.
///
/// `extra` does double duty: it is also `rfft_forward`'s `stage_flag`, which
/// decides whether the Nyquist bin is written out past the end of the half
/// spectrum and whether the identically-zero imaginary part of DC is cleared.
/// The two uses agree — asking for the Nyquist bin to be produced is the same
/// thing as asking for one more magnitude.
///
/// Passing `None` for `mag` skips stage 3 and returns the *undoubled* exponent,
/// which is how the caller obtains a windowed complex spectrum rather than a
/// power spectrum.
///
/// Domain: `4 <= log2n <= 8` (the inner complex FFT wants `log2n - 1` in
/// `[2, 7]`), and `out_off` must be 0 or at least `win_count / 2`.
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

/// Adaptive voicing threshold for one harmonic band.
///
/// Builds a threshold that falls with harmonic index (the two ramps
/// `0x10000000 - k*0x2222` and `-0x30000000 - k*0x4444`, whichever is lower,
/// biased by `base`), floors it with the per-band history at state words
/// `0x29+k` / `0x39+k`, and — for bands above 8 when `use_hist` is set — with
/// the log-magnitude of the band held at words `0xa0+k` / `0xb0+k`.
///
/// The margin between the two is then exponentiated: a negative margin
/// (threshold below the floor) gives `2^margin` as a normalised
/// mantissa/exponent pair via [`pow2_frac`]; a non-negative margin saturates
/// the result at `0x4000@1` = 1.0. Returns the exponent, writes the mantissa
/// to `out_mant`.
///
/// Reference routine: `0x1030ed30`.
fn voicing_threshold(
    out_mant: &mut i16,
    st: &[i16],
    base: i16,
    exp: i32,
    band: i16,
    use_hist: i32,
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
    let mut floor = (st[0x29 + idx] as i32) << 16;
    floor = shift32(floor, st[0x39 + idx].wrapping_sub(exp as i16));

    if (use_hist as i16) != 0 && band > 8 {
        let l = log2_q(st[0xa0 + idx], st[0xb0 + idx]);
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

/// Convert an accumulated log-energy into a block-floating gain.
///
/// Combines the two 32-bit log terms at `state[0x9a]`/`state[0x9b]` (halved so
/// their sum cannot overflow); on the second half-frame the sum is instead
/// re-referenced against `state[0x89] + state[0x91]`. Subtracting `0x12000000`
/// puts it in the log domain the exponential expects: a non-negative remainder
/// means the gain has railed, and `0x4000 · 2^1` is returned. Otherwise the
/// value is scaled by the split 32×16 constant `0xaac0.5560` (≈ 0.6669),
/// shifted down by 9 and fed to `pow2_frac`; the mantissa is
/// renormalised and clamped from below at `0x51eb · 2^-6` (≈ 0.32) using
/// `compare_scaled`.
///
/// Returns the exponent; the mantissa is written to `out`. The reference leaves
/// stale bits in the high half of `eax` on the non-clamped path, so only the
/// low 16 bits are meaningful.
///
/// Reference routine: `0x1030eed0`.
fn log_energy_to_gain(out: &mut i16, state: &[i16], half: i16) -> i16 {
    let mut acc =
        (((state[0x9b] as i32) << 16) >> 1).wrapping_add(((state[0x9a] as i32) << 16) >> 1);
    if half > 0 {
        let c = (state[0x91] as i32).wrapping_add(state[0x89] as i32);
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
    if compare_scaled(mant, e, 0x51eb, -6) {
        *out = 0x51eb;
        return -6;
    }
    *out = mant;
    e
}

/// The speech-activity gate.
///
/// Three tests over the tracker state decide whether the frame carries speech:
/// the largest of the sixteen band levels at `state[0x29..0x39]` (mantissas)
/// with exponents at `state[0x39..0x49]`, the total of the eight band energies
/// at `state[0xa8..0xb0]`/`state[0xb8..0xc0]` summed with `add_norm`, and the
/// long/short-term level pair at `state[0x24]`/`state[0x28]`. The total above
/// `0x7a12·2^-10` is speech outright; above `0xc35·2^-10` it is speech if it
/// also exceeds `0.55 ·` the stored threshold at `state[0x9e..0x9f]`. Below
/// that, a loud enough peak (`> -0x5000·2^5`) or a level that has risen by more
/// than `0xf00` also counts.
///
/// `*flag` is preloaded from `state[0xc0]` and set to 1 when the gate fires.
/// On a positive decision the mean of the first eight band levels, aligned to
/// exponent 5 and floored at `-0x7000`, is written to `*level` with `*exp = 5`,
/// and 1 is returned; a rejected frame returns 0 and writes nothing.
///
/// Reference routine: `0x1030dd30`.
fn speech_activity_gate(state: &[i16], level: &mut i16, exp: &mut i16, flag: &mut i16) -> i32 {
    let mut best_m = state[0x29];
    let mut best_e = state[0x39];
    for i in 0..15 {
        if mant_exp_gt(state[0x2a + i], state[0x3a + i], best_m, best_e) {
            best_m = state[0x2a + i];
            best_e = state[0x3a + i];
        }
    }

    let mut tot_e: i16 = 0;
    let mut tot_m: i16 = 0;
    for j in 0..8 {
        tot_m = add_norm(tot_m, tot_e, state[0xa8 + j], state[0xb8 + j], &mut tot_e);
    }
    *flag = state[0xc0];

    let mut active = mant_exp_gt(tot_m, tot_e, 0x7a12, -10);
    if active {
        *flag = 1;
    } else {
        if mant_exp_gt(tot_m, tot_e, 0xc35, -10) {
            let t = (((state[0x9e] as i32).wrapping_mul(0x8ccc) >> 16) as u32 & 0xffff) as u16;
            if mant_exp_gt(tot_m, tot_e, t as i16, state[0x9f]) {
                *flag = 1;
                active = true;
            }
        }
        if !active
            && (state[0x28] as i32).wrapping_add(0x1e00) <= 0
            && !mant_exp_gt(best_m, best_e, 0xb000u16 as i16, 5)
            && (state[0x24] as i32)
                .wrapping_sub(state[0x28] as i32)
                .wrapping_sub(0xf00)
                >= 0
        {
            return 0;
        }
    }

    let mut acc: i64 = 0;
    for k in 0..8 {
        let v = shift32(
            (state[0x29 + k] as i32) << 16,
            state[0x39 + k].wrapping_sub(5),
        );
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
