//! Unvoiced synthesis: white noise shaped band by band in the frequency
//! domain, inverse-transformed and overlap-added.

use crate::engine::bfp::sqrt_norm;
use crate::engine::fft::{inverse_real_fft, rfft_forward};
use crate::engine::fixed::{high16, rand_step, shift32, shl_sat};
use crate::engine::vector::{
    copy16, fill16, fill_at, inv_rms, peak_exp_unflagged, resample_linear, scale_vec_shift,
};

/// The unvoiced half of one synthesis half-frame.
///
/// White noise is windowed out of the excitation ring, transformed, shaped so
/// that each unvoiced harmonic band carries the amplitude the parameters ask
/// for, transformed back, and overlap-added into the caller's accumulator:
///
/// 1. The transform length is 256, or for `n > 128` the smallest power of two
///    that holds the `2n` windowed samples; it is 256 for every `n` the
///    decoder uses (a half-frame is at most 84 samples). The table `sqrt_tbl`
///    (at `0x10381c30`), `sqrt(i/80)` for `i` in `0..=80`, is resampled onto
///    `n + 1` points ([`resample_linear`]) to give the synthesis window.
/// 2. A class-3 (tone) frame has no noise component at all: the ring and the
///    spectrum are simply zeroed and the exponent is 0.
/// 3. Otherwise [`window_overlap`] draws `2n` windowed noise samples from the
///    ring — refilling it from the generator seeded at `st[0]` — the forward
///    real FFT runs, [`shape_noise_bands`] imposes the band amplitudes, and
///    the inverse real FFT returns to the time domain.
/// 4. [`overlap_add_noise`] overlap-adds the result into `acc` and reloads
///    the `0x54`-word history at `st[0x55]`.
///
/// `st` is the noise state in words: `[0]` the generator seed, `[1..0x55]` the
/// excitation ring, `[0x55..0xa9]` the overlap history, `[0xa9]` its block
/// exponent. `params` is the parameter block, already in linear magnitudes,
/// and `flags` its per-harmonic voicing tag vector: noise is made for the
/// harmonics tagged 0. `zero_head` is the frequency, in `w0` units, below
/// which the noise spectrum is cleared (the decoder passes its tracked
/// fundamental).
///
/// Domain: `1 <= n <= 0x54`, the length of the ring and of the history.
///
/// Reference routine: `0x103181f0`.
pub(crate) fn synthesise_noise_subframe(
    acc: &mut [i32],
    n: i16,
    st: &mut [i16],
    params: &[i16],
    flags: &[i16],
    zero_head: i16,
    sqrt_tbl: &[i16],
) {
    let mut log2n: i32 = 8;
    if n > 0x80 {
        let mut k: i32 = 8;
        loop {
            log2n = k + 1;
            let probe = 1i32 << (k & 0x1f);
            k = log2n;
            if probe >= n as i32 {
                break;
            }
        }
    }
    // 16-bit `shl`: a count of 16 or more shifts the one clean out.
    let fftlen = if (log2n & 0x1f) >= 16 {
        0i16
    } else {
        (1u16 << (log2n & 0x1f)) as i16
    };

    let mut win = [0i16; 86];
    resample_linear(&mut win, n, sqrt_tbl, 0x50);

    let mut spec = [0i16; 256];
    let exp_out = if params[0] == 3 {
        fill16(&mut st[1..], 0, 0x54);
        fill16(&mut spec, 0, 0x100);
        0
    } else {
        let (seed, ring) = st.split_at_mut(1);
        window_overlap(&mut spec, &mut seed[0], ring, &win, n as u16, fftlen);
        let mut e = rfft_forward(&mut spec, 0, log2n as i16, 0) as u16 as i16;
        shape_noise_bands(&mut spec, &mut e, fftlen, params, flags, zero_head, n);
        // The reference passes the exponent zero-extended from 16 bits,
        // hence the `as u16`. It makes no observable difference — the
        // transform adds one to the value and truncates it to 16 bits
        // immediately.
        inverse_real_fft(&mut spec, e as u16 as i32, log2n, 0) as u16 as i16
    };

    let (head, tail) = st.split_at_mut(0xa9);
    overlap_add_noise(
        acc,
        &spec,
        exp_out,
        &mut head[0x55..],
        &mut tail[0],
        &win,
        n,
    );
}

/// Window `2n` samples out of the excitation ring, advancing it by `n` and
/// refilling it with noise.
///
/// Writes `2*n` windowed samples: the first `n` are `ring[i] * win[i]` (rising
/// edge), the second `n` are `ring[i] * win[n-i]` (falling edge, the window
/// read backwards) taken *after* the ring has moved, and the rest of `out` up
/// to `total` words is zeroed. In between, the 0x54-word ring is shifted down
/// by `n` and the vacated tail is refilled from the generator at `seed`
/// ([`rand_step`]), so consecutive half-frames window overlapping stretches of
/// one reproducible noise sequence.
///
/// `win` must hold `n+1` words. Domain: `1 <= n <= 0x54`, `total >= 2*n`.
///
/// Reference routine: `0x10318330`.
fn window_overlap(
    out: &mut [i16],
    seed: &mut i16,
    ring: &mut [i16],
    win: &[i16],
    n: u16,
    total: i16,
) {
    let cnt = n as i16;
    if cnt > 0 {
        for i in 0..n as usize {
            out[i] = high16((ring[i] as i32).wrapping_mul(win[i] as i32).wrapping_mul(2));
        }
    }
    let ni = cnt as i32;
    let mut kept = 0i16;
    let mut refill = true;
    if 0x54 - ni > 0 {
        let mut j = 0i32;
        loop {
            kept += 1;
            ring[j as usize] = ring[(j + ni) as usize];
            j = kept as i32;
            if j >= 0x54 - ni {
                break;
            }
        }
        if kept > 0x53 {
            refill = false;
        }
    }
    if refill {
        let mut p = kept as usize;
        let mut left = (0x54i16.wrapping_sub(kept)) as u16;
        loop {
            rand_step(seed);
            ring[p] = *seed;
            p += 1;
            left = left.wrapping_sub(1);
            if left == 0 {
                break;
            }
        }
    }
    if cnt > 0 {
        for i in 0..n as usize {
            out[n as usize + i] = high16(
                (ring[i] as i32)
                    .wrapping_mul(win[n as usize - i] as i32)
                    .wrapping_mul(2),
            );
        }
    }
    let tail = (total as i32).wrapping_sub((n as i32).wrapping_mul(2)) as i16;
    fill16(&mut out[2 * n as usize..], 0, tail);
}

/// Shape the noise spectrum band by band, so each unvoiced harmonic band
/// carries the amplitude the parameters ask for.
///
/// `spec` arrives holding `n` words of (real, imaginary) noise spectrum; `n`
/// is the transform length. The band edges are walked with a Q16 accumulator
/// stepping by `(w0 · n · 2) >> 4` — one harmonic spacing in bins — from a
/// first edge at half a harmonic spacing, rounded to a bin; each edge is
/// clamped to `n/2`. The bins below the first edge are cleared. Then for each
/// harmonic `i`, whose band runs from one edge to the next:
///
/// * `flags[i] != 0` (a band the voiced synthesiser renders) zeroes the
///   band's `2·count` words;
/// * otherwise the band is rescaled to `amps[i]` by [`scale_vec_shift`] and
///   the returned count is incremented.
///
/// The per-band coefficient is the harmonic amplitude times a normalisation
/// factor. In mode 2 that factor is a constant for the whole frame —
/// `sqrt(L · 0x86b6)` ([`sqrt_norm`]) further scaled by `0xaff4/2^16`, with
/// the incoming `*exp_out + 1` added to its exponent. In every other mode it
/// is `sqrt(L · scale · 0x86b6)` (`scale` is the half-frame length; the
/// product `L · scale` is formed in 16 bits) and the band's own measured RMS
/// ([`inv_rms`]) is multiplied in as well, so each band is normalised
/// individually.
///
/// Afterwards the spectrum's top is cleared: everything from the last band
/// edge up, and at least everything above bin `limit`, where `limit` is `0xf2`
/// for a 512-point transform and `0x79` otherwise. The first
/// `((zero_head · n · 2) >> 20) · 2` words (the bins below the frequency
/// `zero_head`) are cleared too.
///
/// `*exp_out` is read on entry only in mode 2, and always written on exit with
/// the block exponent the spectrum now carries: `st[0x42] + total`.
///
/// `st` is the parameter block in words — `[0]` mode, `[2]` `L`, `[6]` `w0`,
/// `[8..]` amplitudes, `[0x42]` their block exponent — and `flags` its
/// per-harmonic voicing tags.
///
/// Returns the number of bands rescaled, i.e. the unvoiced ones.
///
/// Domain: `w0 > 0`. A band whose edges are both clamped to `n/2` is empty
/// and nothing is written for it.
///
/// Reference routine: `0x10318430`.
fn shape_noise_bands(
    spec: &mut [i16],
    exp_out: &mut i16,
    n: i16,
    st: &[i16],
    flags: &[i16],
    zero_head: i16,
    scale: i16,
) -> i16 {
    let mode2 = st[0] == 2;
    let half = (n >> 1) as u16;
    let limit: i16 = if n == 0x200 { 0xf2 } else { 0x79 };

    // Block exponent of the loudest *unvoiced* harmonic amplitude.
    let peak = peak_exp_unflagged(&st[8..], flags, st[2]) as u16;

    let mut exp: u16 = 0x11;
    let mant: i16;
    if mode2 {
        let mut e = exp as i16;
        let r = sqrt_norm((st[2] as i32).wrapping_mul(0x86b6), &mut e);
        // The mantissa is the high half of the root.
        let c = ((r >> 16) as i16 as i32).wrapping_mul(0xaff4);
        exp = (e as u16).wrapping_add((*exp_out as u16).wrapping_add(1));
        mant = high16(c);
    } else {
        let mut e = exp as i16;
        let x = st[2].wrapping_mul(scale) as i32;
        let r = sqrt_norm(x.wrapping_mul(0x86b6), &mut e);
        exp = e as u16;
        mant = (r >> 16) as i16;
    }

    let total = exp.wrapping_add(peak).wrapping_add(2);
    let nn = n as i32;
    let step = (st[6] as i32).wrapping_mul(nn).wrapping_mul(2) >> 4;

    let mut acc = step.wrapping_add(0x10000) >> 1;
    let mut idx = (acc >> 16) as i16 as u16;
    let mut ptr = fill_at(spec, 0, 0, idx.wrapping_mul(2) as i16);

    let mut unvoiced_bands: i16 = 0;
    if 0 < st[2] {
        // The shift is `-(peak)` formed in 16 bits. `peak_exp_unflagged`
        // returns the negated normalisation shift of a positive 16-bit peak
        // promoted to the high word, `-14..=0`, so `sh` is non-negative and
        // `shift32` never shifts right here.
        let sh = (peak as i16).wrapping_neg();
        // One scratch for all bands: `scale_vec_shift` reads only
        // `src[..2*cnt]`, and those words are re-copied for every band that
        // uses them, so stale contents are never read.
        let mut src = [0i16; 112];
        let mut i: i16 = 0;
        loop {
            acc = acc.wrapping_add(step);
            let prev = idx;
            let mut cur = (acc >> 16) as i16;
            if cur > half as i16 {
                cur = half as i16;
            }
            idx = cur as u16;
            let cnt = idx.wrapping_sub(prev) as i16;

            if flags[i as usize] != 0 {
                fill_at(spec, ptr, 0, cnt.wrapping_mul(2));
            } else {
                let (m, e) = if mode2 {
                    (mant, exp as i16)
                } else {
                    let (mut rm, mut re) = (0i16, 0i16);
                    inv_rms(&mut rm, &mut re, &spec[ptr as usize..], cnt);
                    (
                        high16((rm as i32).wrapping_mul(mant as i32).wrapping_mul(2)),
                        re.wrapping_add(exp as i16),
                    )
                };
                let p = shift32(
                    (st[8 + i as usize] as i32)
                        .wrapping_mul(m as i32)
                        .wrapping_mul(2),
                    sh,
                );
                let e2 = e.wrapping_add(peak as i16);
                let coef = high16(p);
                let a = ptr as usize;
                let w = (cnt as usize).wrapping_mul(2);
                if cnt > 0 {
                    src[..w].copy_from_slice(&spec[a..a + w]);
                }
                scale_vec_shift(
                    &mut spec[a..],
                    &src,
                    cnt.wrapping_mul(2),
                    coef,
                    e2,
                    total as i16,
                );
                unvoiced_bands = unvoiced_bands.wrapping_add(1);
            }
            ptr += (cnt as isize) * 2;
            i = i.wrapping_add(1);
            if i >= st[2] {
                break;
            }
        }
    }

    // Clear the top of the spectrum, never leaving more than `limit` bins live.
    let mut rem = (half as i16).wrapping_sub(idx as i16) as u16;
    if (half as i16 as i32 - limit as i32) > (rem as i16) as i32 {
        rem = (half as i16).wrapping_sub(limit) as u16;
    }
    fill_at(
        spec,
        (nn - 2 * (rem as i16) as i32) as isize,
        0,
        rem.wrapping_mul(2) as i16,
    );
    // …and the bins below `zero_head` at the bottom.
    fill_at(
        spec,
        0,
        0,
        ((((zero_head as i32).wrapping_mul(nn).wrapping_mul(2)) >> 0x14) * 2) as i16,
    );

    *exp_out = st[0x42].wrapping_add(total as i16);
    unvoiced_bands
}

/// Overlap-add the new noise block against the saved tail of the last one,
/// and save the new tail.
///
/// For each of the `n` output samples the accumulator gets
/// `hist[i]·win[n-i]` (the previous block fading out) at exponent
/// `*hist_exp - 2` plus `win[i]·src[i]` (the new block fading in) at exponent
/// `exp_new - 2`. Each product is a saturating fractional multiply taken
/// through [`shl_sat`], and the sums saturate. The history is then reloaded
/// from the second half of `src` (`hist[0..n] = src[n..2n]`), the remainder of
/// its 0x54-word span is cleared, and `*hist_exp` is updated to `exp_new`.
///
/// `win` is indexed at `n` down to 1 for the history term and 0 up to `n-1`
/// for the current term, so it must hold `n + 1` words.
///
/// Reference routine: `0x103187f0`.
fn overlap_add_noise(
    acc: &mut [i32],
    src: &[i16],
    exp_new: i16,
    hist: &mut [i16],
    hist_exp: &mut i16,
    win: &[i16],
    n: i16,
) {
    if n > 0 {
        for i in 0..n as u16 as usize {
            let a = hist[i];
            let b = win[n as usize - i];
            let p1 = if a == i16::MIN && b == i16::MIN {
                i32::MAX
            } else {
                (a as i32).wrapping_mul(b as i32).wrapping_mul(2)
            };
            let u2 = shl_sat(p1, hist_exp.wrapping_sub(2));

            let c = src[i];
            let d = win[i];
            let p2 = if c == i16::MIN && d == i16::MIN {
                i32::MAX
            } else {
                (d as i32).wrapping_mul(c as i32).wrapping_mul(2)
            };
            let u3 = shl_sat(p2, exp_new.wrapping_sub(2));

            let s = u2.saturating_add(u3);
            acc[i] = s.saturating_add(acc[i]);
        }
    }
    let n_us = n as u16 as usize;
    copy16(hist, &src[n_us..], n);
    fill16(&mut hist[n_us..], 0, (0x54i32 - n as i32) as i16);
    *hist_exp = exp_new;
}
