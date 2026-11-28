//! Spectral reconstruction and enhancement between the decoded parameter
//! block and the synthesisers: log magnitudes to linear amplitudes, the
//! energy-preserving enhancement of the harmonic amplitudes, the roll-off
//! below the tracked fundamental, the boost at the top of the band, and the
//! Hilbert transform of the log envelope that supplies the voiced phases.
//!
//! The fundamental `w0` is in units of 2^-19 cycles per sample throughout:
//! `w0 = 2^18` is 4 kHz, and `k·w0 / 8` is harmonic `k`'s frequency as a Q15
//! fraction of 4 kHz.

use crate::engine::bfp::{div32_half, div_norm, dot_norm64, frac_at_exp, sqrt_norm};
use crate::engine::fixed::{
    high16, norm64, norm_bsr_or_zero, norm_clz_or_zero, norm_scan, popcount_low, sar64, shift32,
    shl64, up16,
};
use crate::engine::math::pow2_scaled;
use crate::engine::vector::{
    copy16, fill16, normalise_to_exp, rebase_block_exp, scale_block_exp, scale_vec,
};

/// Turn a vector of Q11 base-2 log magnitudes into linear magnitudes sharing
/// one block exponent, and zero-pad it to 56 harmonics.
///
/// Three passes over `v[0..n]`:
///
/// 1. Clamp every log value to `±0x77ff` — the codec's symmetric
///    log-magnitude range, not the usual `i16` saturation.
/// 2. Take the maximum, promoted to the high word (`x << 16`), starting from
///    `i32::MIN`.
/// 3. The shared output exponent is `high16((max >> 11) + 0x10000)`, which
///    is `floor(max / 2048) + 1`: one more than the integer part of the
///    largest log value, so no mantissa reaches 1.0. Every element then
///    becomes `pow2_scaled(v[i], 4, out_exp)` ([`pow2_scaled`]), i.e.
///    `2^(v[i] / 2048)` at that exponent, truncated to 16 bits.
///
/// `*exp` receives `out_exp - 15`, so a magnitude is its word times
/// `2^(*exp)`. The tail `v[n..56]` is zeroed so the harmonic loops downstream
/// can run to the codec's maximum *L* unconditionally.
///
/// With `n == 0` all three passes are skipped, the exponent is left at
/// `high16((i32::MIN >> 11) + 0x10000) - 15 = -30`, and the whole 56-word
/// vector is zero-filled.
///
/// Reference routine: `0x103176b0`.
pub(crate) fn expand_log_mags(v: &mut [i16], exp: &mut i16, n: u16) {
    let cnt = n as i16;
    if cnt > 0 {
        for x in v[..n as usize].iter_mut() {
            *x = if *x >= 0x7800 {
                0x77ff
            } else if *x < -0x77ff {
                -0x77ff
            } else {
                *x
            };
        }
    }

    let mut max = i32::MIN;
    if cnt > 0 {
        for &x in &v[..n as usize] {
            let p = (x as i32) << 16;
            if max < p {
                max = p;
            }
        }
    }
    let scaled = (max >> 0xb).wrapping_add(0x10000);
    let out_exp = high16(scaled);

    if cnt > 0 {
        for x in v[..n as usize].iter_mut() {
            *x = pow2_scaled(*x, 4, out_exp) as i16;
        }
    }
    *exp = out_exp.wrapping_sub(0xf);
    fill16(&mut v[cnt as usize..], 0, 0x38i16.wrapping_sub(cnt));
}

/// Boost the harmonics above 0.6 of the band (2.4 kHz) in proportion to their
/// frequency, and bring the magnitude vector back to one block exponent.
///
/// `state` is the parameter block by word: `[2]` is the harmonic count, `[6]`
/// the fundamental `w0`, `[8..]` the linear magnitudes and `[66]` their
/// shared block exponent. A running frequency `f` starts at `count · w0 / 8`
/// — the top harmonic as a Q15 fraction of 4 kHz — and walks down by
/// `w0 / 8` per harmonic for as long as it exceeds `0x4ccd` (Q15 0.6). Each
/// harmonic passed is multiplied by `f · 0xd556 / 2^16` (5/6; the constant
/// is unsigned), normalised, and given an exponent one above the block's, so
/// its gain is `f · 5/3 = f / 0.6`: 1.0 at the 0.6 corner, rising with
/// frequency. The largest per-harmonic exponent then becomes the common one,
/// every magnitude is shifted down to it, and it is written back to `[66]`.
///
/// The count must be at least 1 — with 0 the reference's new exponent is an
/// uninitialised value.
///
/// Reference routine: `0x1030c700`.
#[inline(never)]
pub(crate) fn refine_mags(state: &mut [i16]) {
    let l_raw = state[2] as u16;
    let l = l_raw as i16;
    let mut exps = [0i16; 56];
    let mut mags = [0i16; 56];

    if l > 0 {
        let e0 = state[66];
        for i in 0..l as usize {
            exps[i] = e0;
            mags[i] = state[8 + i];
        }
    }
    let u9 = l_raw;

    let f0 = state[6];
    let acc = (l as i32).wrapping_mul(f0 as i32).wrapping_mul(0x2000);
    let mut hi = (acc >> 16) as i16;
    let mut u7 = l_raw;

    while hi > 0x4ccd {
        let e0 = state[66];
        u7 = u7.wrapping_sub(1);
        let v = hi as i32;
        let m = ((v.wrapping_mul(0xd556) >> 16) as i16) as i32;
        let prod = m
            .wrapping_mul(mags[u7 as i16 as usize] as i32)
            .wrapping_mul(2);
        let sh = if prod == 0 {
            0
        } else {
            norm_clz_or_zero(prod) as i16
        };

        let next = (v << 16).wrapping_sub(((f0 as i32) << 16) >> 3);
        exps[u7 as i16 as usize] = e0.wrapping_sub(sh).wrapping_add(1);
        mags[u7 as i16 as usize] = (prod.wrapping_shl(sh as u32) >> 16) as i16;
        hi = (next >> 16) as i16;
    }

    // The common exponent is kept apart from `exps[0]`, so harmonic 0 is
    // rescaled like every other one.
    let mut max = exps[0];
    if (u9 as i16) > 1 {
        for &e in &exps[1..u9 as usize] {
            max = max.max(e);
        }
    }

    if (u9 as i16) > 0 {
        let mut i = 0i16;
        loop {
            let v = (mags[i as usize] as u16 as i32) << 16;
            let d = exps[i as usize].wrapping_sub(max);
            let r = if d < 0 {
                if d < -0x1e {
                    mags[i as usize] >> 15
                } else {
                    ((v >> (d.wrapping_neg() as u32 & 0x1f)) >> 16) as i16
                }
            } else {
                (v.wrapping_shl(d as u32) >> 16) as i16
            };
            state[8 + i as usize] = r;
            i += 1;
            if i >= state[2] {
                break;
            }
        }
    }
    state[66] = max;
}

/// Roll off the harmonics below `fmax` by `(k·w0 / fmax)^2`.
///
/// `state[6]` is the fundamental `w0` and `state[8..]` the per-harmonic
/// magnitudes; `fmax` is a frequency in the same units as `w0` (the decoder
/// passes its tracked fundamental, [`S_TRACKED_W0`]). `fmax` is clamped to
/// `0x3333` (200 Hz) and its reciprocal taken once with [`div_norm`]; the
/// loop then walks `k·w0` for as long as it stays below that limit, forming
/// `(k·w0 / fmax)^2` in block floating point and scaling the magnitude of
/// harmonic `k` (word `k - 1`) by it. Harmonics at or above the limit are
/// left alone. Each accumulation of `w0` saturates.
///
/// Domain: `fmax >= 1` (a zero divisor faults) and `state[6] >= 1` (the loop
/// advances by `w0` and never terminates otherwise). The vector must hold
/// `ceil(fmax / w0)` words.
///
/// [`S_TRACKED_W0`]: crate::engine::decode::state::S_TRACKED_W0
///
/// Reference routine: `0x1030cb40`.
pub(crate) fn weight_harmonics_by_freq_sq(state: &mut [i16], fmax: i16) {
    let lim = if fmax > 0x3333 { 0x3333 } else { fmax };
    let v = up16(lim);
    let n = norm_bsr_or_zero(v) as u16;
    let mut e: i16 = 0;
    let recip = div_norm(
        0x4000_0000,
        1,
        high16(v.wrapping_shl(n as u32 & 0x1f)),
        (-4i32 - n as i32) as i16,
        &mut e,
    );

    let mut i = 0usize;
    let mut f = state[6];
    while f < lim {
        let p = (recip as i32).wrapping_mul(f as i32).wrapping_mul(2);
        let pn = norm_bsr_or_zero(p) as i16;
        let m = high16(p.wrapping_shl(pn as u32 & 0x1f)) as i32;
        let sh = e.wrapping_sub(pn).wrapping_sub(4).wrapping_mul(2);
        let sq = m.wrapping_mul(m).wrapping_mul(2);
        let g = high16(shift32(sq, sh));

        state[8 + i] = high16((g as i32).wrapping_mul(state[8 + i] as i32).wrapping_mul(2));
        i += 1;
        f = high16((up16(state[6])).saturating_add(up16(f)));
    }
}

/// Spectral enhancement of a harmonic amplitude vector: sharpen the formant
/// structure without changing the vector's energy.
///
/// `amps` holds `n` harmonic amplitudes at block exponent `*exp`, and `omega`
/// is the frame's fundamental. In order:
///
/// 1. [`harmonic_energy_and_corr`] measures the vector's energy and its
///    correlation with a cosine at `omega`, and leaves that cosine in a
///    56-word scratch buffer.
/// 2. [`track_level`] folds the energy into the caller's leaky energy tracker
///    `(level, level_exp)`. This comes before the energy test, so the tracker
///    is updated even when nothing is enhanced.
/// 3. When the energy mantissa is positive, [`enhancement_coeffs`] turns the
///    two measurements into the frame-wide coefficients of the per-harmonic
///    weight, [`shape_by_headroom`] applies the weights against the cosine
///    reference, and [`scale_to_target_energy`] restores the *original*
///    energy, so the enhancement redistributes energy across the spectrum
///    without changing its total.
///
/// `enhancement_coeffs` overwrites the energy and correlation cells with its
/// results, so the target handed to [`scale_to_target_energy`] is the energy
/// saved before that call.
///
/// The decoder runs this on speech blocks only. Voicing plays no part in it.
///
/// Domain: `omega >= 0` and `omega·64·n < 512·65536` (the cosine index is not
/// masked), and the product `enhancement_coeffs` divides by must not be zero.
///
/// Reference routine: `0x10317aa0`.
pub(crate) fn enhance_spectrum(
    amps: &mut [i16],
    exp: &mut i16,
    level: &mut i16,
    level_exp: &mut i16,
    omega: i16,
    n: i16,
    cos_tbl: &[i16],
) {
    let mut cosines = [0i16; 56];
    let (mut e_m, mut e_e, mut c_m, mut c_e) = (0i16, 0i16, 0i16, 0i16);
    harmonic_energy_and_corr(
        &mut e_m,
        &mut e_e,
        &mut c_m,
        &mut c_e,
        &mut cosines,
        omega,
        amps,
        *exp,
        n as u16,
        cos_tbl,
    );

    let energy = e_m;
    let energy_exp = e_e;
    track_level(level, level_exp, e_m, e_e);

    if energy > 0 {
        let (a0, b0, c0, d0) = (e_m, e_e, c_m, c_e);
        let mut gain = 0i16;
        enhancement_coeffs(
            &mut gain, &mut e_m, &mut c_m, &mut c_e, a0, b0, c0, d0, omega,
        );
        shape_by_headroom(amps, exp, n, gain, e_m, c_m, c_e, &cosines);
        scale_to_target_energy(amps, exp, n as u16, energy, energy_exp);
    }
}

/// The two frame-wide coefficients of the enhancement weight, from the energy
/// and the cosine correlation.
///
/// Given the energy `amp @ 2^amp_exp` and the correlation
/// `cross @ 2^cross_exp`, forms the sum and difference of their squares at a
/// common exponent `2·amp_exp + 1`, takes the reciprocal
/// `0x3cd013a9 / (difference · amp · omega)` (`omega` is the fundamental) and
/// scales the sum of squares and the product `cross · amp` by it. The two
/// results come back as block-floating pairs: `(*v_mant, *v_exp)` for the
/// constant term (from the sum of squares) and `(*u_mant, *u_exp)` for the
/// coefficient of the per-harmonic cosine (from the product). A zero mantissa
/// comes back with exponent 0.
///
/// When the correlation is non-zero and the difference of squares comes out
/// zero in its 16-bit high word, the results are `(0, 0)` for the cosine term
/// and `(0x7fff, 0)` for the constant.
///
/// **The divisor must be non-zero**: if `(difference·amp)·omega` is zero the
/// reference normalises zero to zero and divides by it.
///
/// Reference routine: `0x10317b80`.
fn enhancement_coeffs(
    u_mant: &mut i16,
    u_exp: &mut i16,
    v_mant: &mut i16,
    v_exp: &mut i16,
    amp: i16,
    amp_exp: i16,
    cross: i16,
    cross_exp: i16,
    omega: i16,
) {
    let a = amp as i32;
    let common = amp_exp.wrapping_mul(2).wrapping_add(1) as u16;
    let e2 = shift32(
        a.wrapping_mul(a).wrapping_mul(2),
        amp_exp.wrapping_mul(2).wrapping_sub(common as i16),
    );

    let (sum, dif);
    if cross == 0 {
        dif = high16(e2);
        sum = dif;
    } else {
        let e3 = shift32(
            (cross as i32).wrapping_mul(cross as i32).wrapping_mul(2),
            cross_exp.wrapping_mul(2).wrapping_sub(common as i16),
        );
        sum = high16(e3.wrapping_add(e2));
        dif = high16(e2.wrapping_sub(e3));
        if dif == 0 {
            *u_mant = 0;
            *u_exp = 0;
            *v_mant = 0x7fff;
            *v_exp = 0;
            return;
        }
    }

    let den = (high16((dif as i32).wrapping_mul(a).wrapping_mul(2)) as i32)
        .wrapping_mul(omega as i32)
        .wrapping_mul(2);
    let nd = (norm_bsr_or_zero(den as i32) as u16 as u32) as i16;
    let recip = div32_half(
        0x3cd0_13a9,
        high16(((den as u32) << (nd as u32 & 0x1f)) as i32),
    ) as i16;
    let e_common = nd
        .wrapping_sub(common as i16)
        .wrapping_sub(amp_exp)
        .wrapping_add(4);

    let pv = (sum as i32).wrapping_mul(recip as i32).wrapping_mul(2);
    let nv = (norm_bsr_or_zero(pv as i32) as u16 as u32) as i16;
    *v_exp = -nv;
    let mv = high16(((pv as u32) << (nv as u32 & 0x1f)) as i32);
    *v_mant = mv;
    if mv != 0 {
        *v_exp = v_exp.wrapping_add(common as i16).wrapping_add(e_common);
    }

    let pu = ((high16(
        (high16((cross as i32).wrapping_mul(a).wrapping_mul(2)) as i32)
            .wrapping_mul(recip as i32)
            .wrapping_mul(2),
    ) as i32)
        .wrapping_shl(0xf)) as u32;
    let nu = (norm_bsr_or_zero(pu as i32) as u16 as u32) as i16;
    *u_exp = -nu;
    let mu = high16((pu << (nu as u32 & 0x1f)) as i32);
    *u_mant = mu;
    if mu != 0 {
        *u_exp = u_exp
            .wrapping_add(amp_exp)
            .wrapping_add(e_common)
            .wrapping_add(cross_exp)
            .wrapping_add(2);
    }
}

/// Harmonic-vector energy and its correlation with a cosine of the
/// fundamental.
///
/// Two block-floating-point results come out of one pass over the amplitude
/// vector `amps`:
///
/// * **Energy** — `sum a[i]²`, taken by the 64-bit dot product [`dot_norm64`]
///   of the vector with itself. Its mantissa is the high half of that
///   product's normalised value and its exponent is the dot product's, biased
///   by `2·exp_adj` (`exp_adj` is the vector's block exponent).
/// * **Correlation** — `sum (a[i]²>>15) · cos((i+1)·omega)`, accumulated in 64
///   bits and block-normalised by [`norm64`], exponent `2·exp_adj − shift`. A
///   mantissa of `-0x8000` is folded to `-0x7fff`, keeping it symmetric.
///
/// If the energy mantissa is zero the correlation is reported as `(0, 0)` and
/// the cosine buffer is left untouched.
///
/// The cosines are also written out to `cos_out`, one per harmonic; the phase
/// runs `omega·64·(i+1)` in Q16 — one table entry per `omega·(i+1) = 1024`,
/// so 4 kHz is entry 256, half the 512-entry period — and the table index is
/// the **signed** high half with no mask, so the caller must keep the
/// fundamental small enough.
///
/// Domain: `0 <= omega` and `omega·64·n < 512·65536` so the cosine index stays
/// inside the 512-word table.
///
/// Reference routine: `0x10317ff0`.
fn harmonic_energy_and_corr(
    out_energy: &mut i16,
    out_energy_exp: &mut i16,
    out_corr: &mut i16,
    out_corr_exp: &mut i16,
    cos_out: &mut [i16],
    omega: i16,
    amps: &[i16],
    exp_adj: i16,
    n: u16,
    cos_tbl: &[i16],
) {
    let mut e: i16 = 0;
    let energy = dot_norm64(&mut e, amps, amps, n);
    *out_energy = high16(energy);
    let adj = exp_adj.wrapping_mul(2);
    *out_energy_exp = e.wrapping_add(adj);

    if *out_energy == 0 {
        *out_corr = 0;
        *out_corr_exp = 0;
        return;
    }

    let step = ((omega as i32) << 10) >> 4;
    let mut phase = step;
    let mut acc: i64 = 0;
    if (n as i16) > 0 {
        for i in 0..n as usize {
            let ti = high16(phase) as i32;
            let c = cos_tbl[ti as usize];
            cos_out[i] = c;
            let sq = high16(
                (amps[i] as i32)
                    .wrapping_mul(amps[i] as i32)
                    .wrapping_mul(2),
            );
            acc = acc.wrapping_add((sq as i32).wrapping_mul(c as i32).wrapping_mul(2) as i64);
            phase = phase.wrapping_add(step);
        }
    }

    let sh = norm64(acc as u32, (acc >> 32) as u32) as u16 as i16;
    let shifted = if sh >= 0 {
        shl64(acc, (sh as u32 & 0xff) as u8)
    } else {
        sar64(acc, ((sh as i32).wrapping_neg() as u32 & 0xff) as u8)
    };
    *out_corr_exp = adj.wrapping_sub(sh);
    let m = high16(shifted as i32);
    *out_corr = if m == -0x8000 { -0x7fff } else { m };
}

/// Rescale a block-floating-point vector so its energy equals a target, in
/// place.
///
/// The vector is first renormalised to fill the word ([`normalise_to_exp`]),
/// which credits the shift to `*exp`. Its energy is then `dot(v, v)` in a
/// 64-bit accumulator ([`dot_norm64`]) with exponent `dot_exp + 2·(*exp)` —
/// twice the vector exponent, because energy is a square.
///
/// If the energy mantissa is zero the vector is left as renormalised.
/// Otherwise the gain is `sqrt(target / energy)` in block floating point
/// ([`div_norm`], then [`sqrt_norm`]), applied with [`scale_vec`]. The gain's
/// exponent is added to `*exp`; if the result is positive the mantissas are
/// shifted left to exponent 0, saturating ([`scale_block_exp`]), so the block
/// exponent never ends above zero.
///
/// Reference routine: `0x10317d70`.
fn scale_to_target_energy(buf: &mut [i16], exp: &mut i16, n: u16, target: i16, target_exp: i16) {
    // `buf` is both source and destination in the reference; every pass is
    // element-wise, so a snapshot in a fixed scratch is exactly equivalent.
    // `n` is a harmonic count, bounded by 56.
    let nn = if (n as i16) > 0 { n as usize } else { 0 };
    let mut src = [0i16; 56];
    src[..nn].copy_from_slice(&buf[..nn]);
    normalise_to_exp(buf, &src, n, exp);

    let mut e: i16 = 0;
    let energy = dot_norm64(&mut e, buf, buf, n);
    let e = e.wrapping_add(exp.wrapping_mul(2));

    let den = high16(energy);
    if den == 0 {
        return;
    }

    let mut scratch: i16 = 0;
    let m = div_norm(
        (target as i32).wrapping_mul(0x10000),
        target_exp,
        den,
        e,
        &mut scratch,
    );
    let g = sqrt_norm((m as i32).wrapping_mul(0x10000), &mut scratch);

    src[..nn].copy_from_slice(&buf[..nn]);
    scale_vec(buf, &src, n as i16, high16(g));

    *exp = exp.wrapping_add(scratch);
    if *exp > 0 {
        src[..nn].copy_from_slice(&buf[..nn]);
        scale_block_exp(buf, &src, n, *exp as u16 as i32, 0);
        *exp = 0;
    }
}

/// Apply the per-harmonic enhancement weights: leave the bottom eighth of the
/// spectrum alone and scale every other bin by a clamped weight.
///
/// The whole block's exponent is raised by one, so every bin is implicitly
/// halved. The lowest `n/8` bins are rescaled to that new exponent by
/// [`rebase_block_exp`] and therefore keep their value. Each remaining bin `i`
/// gets a gain
///
/// ```text
/// margin = (thresh · 2^16) @ exp_thresh  -  (ref[i] · scale · 2) @ exp_scale
/// g      = high16( sqrt( sqrt(margin) · spec[i] · 2 ) << (e - 1) )
/// spec[i] = spec[i] · clamp(g, 0x2000, 0x4ccd) · 2 >> 16
/// ```
///
/// where `(thresh, exp_thresh)` and `(scale, exp_scale)` are the constant and
/// cosine coefficients from [`enhancement_coeffs`] and `ref` (`reference`) is
/// the cosine vector. Both operands are first brought to the common exponent
/// `max(exp_scale, exp_thresh) + 1`, the two [`sqrt_norm`] calls thread one
/// exponent `e` through (with the block exponent added in between), and a
/// result whose exponent is still 2 or more is taken as "wide open" and given
/// the ceiling directly.
///
/// The clamp window `[0x2000, 0x4ccd]` is Q15 `[0.25, 0.6]`, so against the
/// doubled block exponent the effective per-bin gain is `[0.5, 1.2]`. A zero
/// margin takes the floor.
///
/// `exp` is the block exponent cell, read and then incremented. A count with
/// `n/8 >= n` — which includes every non-positive `n` — only bumps the
/// exponent and returns.
///
/// Reference routine: `0x10317e20`.
fn shape_by_headroom(
    spec: &mut [i16],
    exp: &mut i16,
    n: i16,
    scale: i16,
    exp_scale: i16,
    thresh: i16,
    exp_thresh: i16,
    reference: &[i16],
) {
    let lo = n >> 3;

    // `lo = n >> 3` with `n <= 56`, so at most 7 words are snapshotted.
    let keep = if lo > 0 { lo as usize } else { 0 };
    let mut head = [0i16; 7];
    head[..keep].copy_from_slice(&spec[..keep]);
    let e_blk = *exp as u16 as i32;
    rebase_block_exp(spec, &head, lo as u16, e_blk, e_blk + 1);

    // Common exponent for the two operands, formed in 16 bits.
    let e = if exp_thresh > exp_scale {
        exp_thresh
    } else {
        exp_scale
    }
    .wrapping_add(1);

    if lo >= n {
        *exp = exp.wrapping_add(1);
        return;
    }

    let sh_scale = exp_scale.wrapping_sub(e);
    let sh_thresh = exp_thresh.wrapping_sub(e);
    let t = (thresh as i32) << 16;
    let g = scale as i32;

    let count = (n as u16).wrapping_sub(lo as u16);
    for k in 0..count as usize {
        let i = (lo as u16 as usize).wrapping_add(k);
        let a = shift32(
            (reference[i] as i32).wrapping_mul(g).wrapping_mul(2),
            sh_scale,
        );
        let margin = shift32(t, sh_thresh).wrapping_sub(a);

        let gain: i16 = if margin == 0 {
            // exponent 0, mantissa 0 — the shift below yields 0 and the clamp
            // takes the floor.
            clamp_gain(0, -1)
        } else {
            let mut ex = e;
            let s1 = sqrt_norm(margin, &mut ex);
            ex = ex.wrapping_add(*exp);
            let arg = (high16(s1) as i32)
                .wrapping_mul(spec[i] as i32)
                .wrapping_mul(2);
            let s2 = sqrt_norm(arg, &mut ex);
            if ex < 2 {
                clamp_gain(s2, ex.wrapping_sub(1))
            } else {
                0x4ccd
            }
        };

        spec[i] = high16((spec[i] as i32).wrapping_mul(gain as i32).wrapping_mul(2));
    }

    *exp = exp.wrapping_add(1);
}

/// The gain clamp of [`shape_by_headroom`]: renormalise, take the high word and
/// hold it inside Q15 `[0.25, 0.6]`.
#[inline]
fn clamp_gain(v: i32, sh: i16) -> i16 {
    let h = high16(shift32(v, sh));
    h.clamp(0x2000, 0x4ccd)
}

/// Leaky accumulate of `add` into the block-floating-point value
/// `(*val, *exp)`: `val = 0.95·val + 0.05·add`.
///
/// `*val` is scaled by `0xf334 / 2^16` (0.95) and `add` by `0xcccc / 2^16`
/// (0.8) with a further 4-bit shift (0.05 in all), the two are aligned to the
/// larger exponent, summed and renormalised. A zero sum, or an exponent that
/// has fallen below −16, is pinned to mantissa `0x7fff`, exponent −17: the
/// tracker's floor.
///
/// Reference routine: `0x10318130`.
fn track_level(val: &mut i16, exp: &mut i16, add: i16, add_exp: i16) {
    let e0 = *exp;
    let m = if add_exp <= e0 { e0 } else { add_exp };

    let a = shift32((*val as i32).wrapping_mul(0xf334), e0.wrapping_sub(m));
    let b = shift32(
        (add as i32).wrapping_mul(0xcccc),
        add_exp.wrapping_sub(m).wrapping_sub(4),
    );
    let sum = a.wrapping_add(b);

    let nrm = if sum == 0 {
        0i16
    } else {
        norm_scan(sum) as i16
    };
    let mut ex = m.wrapping_sub(nrm);
    let mut v = ((sum as u32) << (nrm as u32 & 0x1f)) as i32;
    if v == 0 || ex < -0x10 {
        v = 0x7fff_0000;
        ex = -0x11;
    }
    *val = high16(v);
    *exp = ex;
}

/// Move the tracked fundamental `state` towards the frame's `obs`, but only
/// when enough of the frame is voiced.
///
/// If at least 8 of the 16 dibits of the voicing pattern `flags` have their
/// low (voiced) bit set, the result is `0.9 * state + 0.1 * obs` (`0xe666` and
/// `0xcccc >> 3` are unsigned Q16 fractions), truncated; otherwise `state` is
/// returned unchanged.
///
/// Reference routine: `0x10317780`.
pub(crate) fn track_w0_if_voiced(state: u16, obs: i16, flags: u32) -> u16 {
    if popcount_low(flags & 0x5555_5555, 0x20) >= 8 {
        let a = (obs as i32).wrapping_mul(0xcccc) >> 3;
        let b = (state as i16 as i32).wrapping_mul(0xe666);
        ((a.wrapping_add(b) >> 16) as u32 & 0xffff) as u16
    } else {
        state
    }
}

/// Hilbert transform of a log-magnitude envelope along the harmonic index.
/// The voiced synthesiser adds the result to each harmonic's phase.
///
/// [`build_spectrum_history`] lays `src[0..n]` into a 0x68-word scratch with
/// extensions at both edges, and [`hilbert_diff`] runs the ten-tap
/// antisymmetric filter `taps` (the table at `0x10381c18`) over it. The
/// extension is there so the filter has data on both sides of every harmonic.
///
/// `out` receives `n` values with words `n..0x38` zeroed.
///
/// Domain: `1 <= n <= 0x40` for the scratch; the decoder passes `L <= 0x38`,
/// the size of its destination.
///
/// Reference routine: `0x103178a0`.
pub(crate) fn envelope_phase_terms(out: &mut [i16], src: &[i16], n: i16, taps: &[i16]) {
    let mut scratch = [0i16; 0x68];
    build_spectrum_history(&mut scratch, src, n);
    hilbert_diff(out, &scratch, n as u16, taps);
}

/// Lay a spectral envelope into the Hilbert filter's scratch block and extend
/// it at both edges.
///
/// Word `0x13` of `state` (the scratch) is zeroed, `src[0..n]` is copied to
/// words `0x14..`, and the remainder out to word `0x53` is filled with a
/// straight ramp falling by `0x5c5` per bin from the last source value (a
/// saturating add of `0xfa3b << 16`). When `n` exceeds `0x2d`, words from
/// `0x54` up to `0x13 + n + 0x14` are then filled by walking *backwards* from
/// word `0x52`, mirroring the tail. Finally words `0x12` down to `0x00` mirror
/// words `0x14` upwards.
///
/// Domain: `1 <= n <= 0x40`; `state` must hold `0x68` words.
///
/// Reference routine: `0x103178e0`.
fn build_spectrum_history(state: &mut [i16], src: &[i16], n: i16) {
    state[0x13] = 0;
    copy16(&mut state[0x14..], src, n);

    let mut acc = up16(src[(n - 1) as usize]);
    let first = n.wrapping_add(1);
    if first < 0x41 {
        let count = (0x41u32.wrapping_sub(n as u32 + 1) & 0xffff) as usize;
        let mut at = 0x13 + first as usize;
        for _ in 0..count {
            acc = acc.saturating_add(0xfa3b_0000u32 as i32);
            state[at] = high16(acc);
            at += 1;
        }
    }

    let end = n as i32 + 0x14;
    if 0x41 < end {
        let mut read = 0x52usize;
        let mut i = 0x41i32;
        let mut s = 0x41i16;
        loop {
            let v = state[read];
            read -= 1;
            s = s.wrapping_add(1);
            state[0x13 + i as usize] = v;
            i = s as i32;
            if i >= end {
                break;
            }
        }
    }

    for j in 0..0x13usize {
        state[0x12 - j] = state[0x14 + j];
    }
}

/// Twenty-tap Hilbert transformer over a spectrum, sliding one word per
/// output.
///
/// The ten coefficients (the table at `0x10381c18`) are `18411/(2k+1)` for
/// `k = 0..=9`, applied with opposite signs at the odd offsets `±(2k+1)` from
/// the output's own word: the truncated impulse response of a Hilbert
/// transformer. Each output is `sum_k 2·t_k·(x[b+2+2k] − x[b−2k])`
/// accumulated in a wrapping 32-bit register, then reduced by
/// [`frac_at_exp`] at exponent 1. `b` starts at word `0x13` of `src`, one
/// below the first envelope word, and advances by one per output, so `src`
/// is read over words `1 ..= 0x26 + n`.
///
/// Outputs `n..0x38` are zeroed.
///
/// Reference routine: `0x103179d0`.
fn hilbert_diff(out: &mut [i16], src: &[i16], n: u16, taps: &[i16]) {
    if (n as i16) > 0 {
        let mut base = 0x13usize;
        for slot in &mut out[..n as usize] {
            let mut acc = 0i32;
            for k in 0..10 {
                let t = taps[k] as i32;
                let hi = src[base + 2 + 2 * k] as i32;
                let lo = src[base - 2 * k] as i32;
                acc = acc
                    .wrapping_add(hi.wrapping_mul(t).wrapping_mul(2))
                    .wrapping_sub(lo.wrapping_mul(t).wrapping_mul(2));
            }
            *slot = (frac_at_exp(acc, 1) >> 16) as i16;
            base += 1;
        }
    }
    let n = n as i16;
    fill16(&mut out[n as usize..], 0, 0x38i16.wrapping_sub(n));
}
