//! Spectral reconstruction and enhancement between the decoded parameter
//! block and the synthesisers: log magnitudes to linear amplitudes, and the
//! voicing-driven shaping of the harmonic spectrum.

use crate::engine::bfp::{div32_half, div_norm, dot_norm64, frac_at_exp, sqrt_norm};
use crate::engine::fixed::{
    high16, norm64, norm_bsr_or_zero, norm_clz_or_zero, norm_scan, popcount_low, sar64, shift32,
    shl64, up16,
};
use crate::engine::math::pow2_scaled;
use crate::engine::vector::{
    copy16, fill16, normalise_to_exp, rebase_block_exp, scale_block_exp, scale_vec,
};

/// Turn a vector of log2-domain harmonic magnitudes into linear
/// magnitudes sharing one block exponent, and zero-pad it to 56 harmonics.
///
/// Reached from the synthesiser ([`dec_synth_subframe`]). Three passes over `v[0..n]`:
///
/// 1. Clamp every log value to `±0x77ff` — a *symmetric* clamp one notch inside
///    full scale, not the usual `i16` saturation (SPEC §4, per-operation).
/// 2. Take the maximum, promoted to Q31 (`x << 16`), starting from `i32::MIN`.
/// 3. The shared output exponent is `high16((max >> 11) + 0x10000)`, i.e.
///    `ceil` of the largest log value in the coarse units the exponential
///    wants, plus one guard bit. Every element then becomes
///    `pow2_scaled(v[i], 4, out_exp)` ([`pow2_scaled`]), truncated to 16 bits.
///
/// `*exp` receives `out_exp - 15`, the block exponent of the resulting Q15
/// mantissas. The tail `v[n..56]` is zeroed so the harmonic loops downstream
/// can run to the codec's maximum *L* unconditionally.
///
/// `n` is signed: a non-positive count skips all three passes, leaves the
/// exponent at `high16(i32::MIN >> 11 + 0x10000) - 15 = -30`, and zero-fills
/// the whole 56-word vector.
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

/// Renormalise the harmonic magnitude vector held in the
/// decoder state, dropping harmonics that fall past the band edge.
///
/// The state is addressed by word: `[2]` is the harmonic count, `[6]` the
/// fundamental in Q15, `[8..]` the magnitudes and `[66]` their shared block
/// exponent. Starting from `count * f0` scaled by 2^13, harmonics are peeled
/// off the top while the running frequency exceeds `0x4ccd` (0.6 of Nyquist);
/// each peeled magnitude is scaled by 1/3 (`0xd556`, verified as a positive
/// 54614 in the disassembly), individually normalised, and given its own
/// exponent, while the frequency drops by `f0/8`. The per-harmonic exponents
/// are then maximised and every magnitude is shifted down to that common
/// exponent, which is written back to `[66]`.
///
/// The count must be at least 1 — with 0 the reference returns an uninitialised
/// stack word as the new exponent.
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

    // The common exponent is kept in a register; `exps[0]` itself is *not*
    // overwritten, so harmonic 0 is rescaled like every other one.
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

/// Weight a harmonic magnitude vector by `(k·w0 / wmax)^2`.
///
/// `state[6]` (`+0x0c`) is the fundamental `w0` and `state[8..]` (`+0x10`) the
/// per-harmonic vector. `fmax` is clamped to `0x3333` (0.4 of full scale) and
/// its reciprocal taken once with [`div_norm`]; the loop then walks `k·w0` up to
/// that limit, forming `(k·w0 · 1/wmax)^2` in block floating point and scaling
/// harmonic `k-1` by it. Each accumulation of `w0` saturates.
///
/// The result is the rising `f^2` tilt applied to the spectrum before the
/// voicing decision.
///
/// Domain: `fmax >= 1` (a zero divisor faults) and `state[6] >= 1` (the loop
/// advances by `w0` and never terminates otherwise). The vector must hold
/// `ceil(fmax / w0)` words.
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

/// One pass of voicing-driven spectral shaping over a harmonic
/// amplitude vector.
///
/// `amps` holds `n` harmonic amplitudes at block exponent `*exp`. The stage
/// runs four of the layer-2/3 routines in sequence:
///
/// 1. [`harmonic_energy_and_corr`] measures the vector's energy
///    and its correlation with a cosine at the trial fundamental `omega`, and
///    leaves that cosine in a 56-word scratch buffer.
/// 2. [`track_level`] folds the energy into the caller's leaky
///    background-level tracker `(level, level_exp)`. This happens
///    unconditionally — the tracker keeps running even on frames that are not
///    shaped.
/// 3. When the energy mantissa is positive, [`voicing_gains`]
///    splits it into voiced and unvoiced gains, [`shape_by_headroom`]
///    ([`shape_by_headroom`]) applies them against the cosine reference, and
///    [`scale_to_target_energy`] restores the *original*
///    energy, so the shaping redistributes energy across the spectrum without
///    changing its total.
///
/// The energy mantissa slot is reused as the unvoiced gain's exponent by
/// `voicing_gains`, so the target handed to step 3 is the value saved before
/// step 2 — reproducing that save is load-bearing.
///
/// Domain: `omega >= 0` and `omega·64·n < 512·65536` (the cosine index is not
/// masked), and the voiced/unvoiced difference must not cancel exactly, since
/// `voicing_gains` divides by it unguarded.
///
/// Reference routine: `0x10317aa0`.
pub(crate) fn shape_spectrum_by_voicing(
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
        voicing_gains(
            &mut gain, &mut e_m, &mut c_m, &mut c_e, a0, b0, c0, d0, omega,
        );
        shape_by_headroom(amps, exp, n, gain, e_m, c_m, c_e, &cosines);
        scale_to_target_energy(amps, exp, n as u16, energy, energy_exp);
    }
}

/// Split a harmonic into its voiced and unvoiced gains.
///
/// Given a total amplitude `amp @ 2^amp_exp` and a cross term `cross @
/// 2^cross_exp`, forms the sum and difference of their energies at a common
/// exponent `2·amp_exp + 1`, divides the fixed constant `0x3cd013a9` by
/// `(difference · amp · gain)` and scales the sum and the cross term by that
/// reciprocal. The two results come back as block-floating pairs:
/// `(*v_mant, *v_exp)` for the voiced gain and `(*u_mant, *u_exp)` for the
/// unvoiced one. A difference that cancels exactly yields
/// `(0, 0)` and `(0x7fff, 0)`.
///
/// **The divisor must be non-zero**: if `(difference·amp)·gain` is zero the
/// original normalises zero to zero and divides by it.
///
/// Reference routine: `0x10317b80`.
fn voicing_gains(
    u_mant: &mut i16,
    u_exp: &mut i16,
    v_mant: &mut i16,
    v_exp: &mut i16,
    amp: i16,
    amp_exp: i16,
    cross: i16,
    cross_exp: i16,
    gain: i16,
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
        .wrapping_mul(gain as i32)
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

/// Harmonic-vector energy and its correlation with a cosine of
/// the trial fundamental.
///
/// Two block-floating-point results come out of one pass over the amplitude
/// vector `amps`:
///
/// * **Energy** — `sum a[i]²`, taken by the 64-bit dot product [`dot_norm64`]
///   ([`dot_norm64`]) of the vector with itself. Its mantissa is `high16` of
///   that call's return (the decompiler's bare `extraout_var`) and
///   its exponent is the callee's, biased by `2·exp_adj`.
/// * **Correlation** — `sum (a[i]²>>16) · cos(i·omega)`, accumulated in 64 bits
///   and block-normalised by `norm64` plus the 64-bit shift
///   helpers, exponent `2·exp_adj − shift`. A mantissa of `-0x8000` is folded
///   to `-0x7fff` (the symmetric-Q15 clamp of SPEC §4.1).
///
/// If the energy mantissa is zero the correlation is reported as `(0, 0)` and
/// the cosine buffer is left untouched.
///
/// The cosines are also written out to `cos_out`, one per harmonic; the phase
/// runs `omega·64·(i+1)` in Q16 and the table index is the **signed** high half
/// with no mask, so the reference relies on the caller keeping the trial
/// fundamental small.
///
/// Domain: `0 <= omega` and `omega·64·n < 512·65536` so the cosine index stays
/// inside the 512-word table; `cos_out` must not alias `amps` (the reference
/// stores the cosine before reading the amplitude at the same index).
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

/// Rescale a block-floating-point vector so its energy equals a
/// target, in place.
///
/// The vector is first renormalised to fill the word ([`normalise_to_exp`],
/// [`normalise_to_exp`]), which credits the shift to `*exp`. Its energy is then
/// `dot(v, v)` in a 64-bit accumulator ([`dot_norm64`]) with
/// exponent `dot_exp + 2·(*exp)` — twice the vector exponent, because energy is
/// a square.
///
/// If the energy mantissa is zero the vector is left alone. Otherwise the gain
/// is `sqrt(target / energy)` in block floating point ([`div_norm`],
/// [`div_norm`], then [`sqrt_norm`]), applied with
/// [`scale_vec`]. The gain's exponent is added to `*exp`; if the result is
/// positive the vector is shifted back down to exponent 0 with
/// [`scale_block_exp`] so it cannot be left over-scaled.
///
/// Decompiler artefact: the `exp` *argument slot* is reused as the
/// scratch exponent handed to `div_norm` and `sqrt_norm`, which is why Ghidra
/// shows `&param_2` being passed after `param_2` was a pointer. `div_norm`
/// always writes it before `sqrt_norm` reads it, so its initial contents never
/// matter — confirmed by mutation: seeding `scratch` non-zero leaves every test
/// green.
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

/// Halve the bottom eighth of a spectrum and shape the rest by
/// how much headroom each bin has under a threshold.
///
/// The whole block's exponent is raised by one, so every bin is implicitly
/// halved. The lowest `n/8` bins are rescaled to that new exponent by
/// [`rebase_block_exp`] and therefore keep their value exactly.
/// Each remaining bin `i` gets a gain
///
/// ```text
/// margin = (thresh · 2^16) @ exp_thresh  -  (ref[i] · scale · 2) @ exp_scale
/// g      = high16( sqrt( sqrt(margin) · spec[i] · 2 ) << (e - 1) )
/// spec[i] = spec[i] · clamp(g, 0x2000, 0x4ccd) · 2 >> 16
/// ```
///
/// where both operands are first brought to the common exponent
/// `e = max(exp_scale, exp_thresh) + 1`, the two [`sqrt_norm`]
/// calls thread one exponent through (with the block exponent added in
/// between), and a result still normalised at exponent 2 or more is taken as
/// "wide open" and given the ceiling directly.
///
/// The clamp window `[0x2000, 0x4ccd]` is Q15 `[0.25, 0.6]`, so against the
/// doubled block exponent the effective per-bin gain is `[0.5, 1.2]`: the low
/// eighth is passed through and the upper bins are attenuated or mildly lifted
/// according to their margin. A zero margin takes the floor.
///
/// `exp` is the block exponent cell, read and post-incremented. A count with
/// `n/8 >= n` — which includes every non-positive `n` — only bumps the exponent
/// and returns.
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

    // Common exponent for the two operands, formed 16-bit and zero-extended.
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
/// `(*val, *exp)`.
///
/// `*val` is scaled by 0xf334/2^16 (0.95) and `add` by 0xcccc/2^16 (0.8) with a
/// further 4-bit attenuation, the two are aligned to the larger exponent,
/// summed and renormalised. A zero sum, or an exponent that has fallen below
/// −16, is pinned to 0x7fff with exponent −17 — the "value is effectively
/// infinite / uninitialised" sentinel. This is a background-level tracker with
/// a 0.95 forget factor.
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

/// Leak a tracked level towards a new observation, but only
/// once the voicing pattern is dense enough.
///
/// If at least 8 of the 16 even-numbered bits of `flags` are set, the state
/// becomes `0.9 * state + 0.1 * obs` (`0xe666` and `0xcccc >> 3` are unsigned
/// Q16 fractions); otherwise it is held. The 8-of-16 test uses
/// `popcount_low` over the masked word.
///
/// Reference routine: `0x10317780`.
pub(crate) fn smooth_level_if_voiced(state: u16, obs: i16, flags: u32) -> u16 {
    if popcount_low(flags & 0x5555_5555, 0x20) >= 8 {
        let a = (obs as i32).wrapping_mul(0xcccc) >> 3;
        let b = (state as i16 as i32).wrapping_mul(0xe666);
        ((a.wrapping_add(b) >> 16) as u32 & 0xffff) as u16
    } else {
        state
    }
}

/// Spectral slope: extend the envelope, then differentiate it.
///
/// [`build_spectrum_history`] lays `src[0..n]` into a 0x68-word
/// scratch with symmetric extensions at both edges, and
/// [`hilbert_diff`] runs the ten-tap antisymmetric
/// (Hilbert / differentiating) filter of `0x10381c18` over it. The extension
/// exists purely so the filter never reads past the data.
///
/// `out` receives `n` slope values with words `n..0x38` zeroed.
///
/// Domain: `1 <= n <= 0x40`.
///
/// Reference routine: `0x103178a0`.
pub(crate) fn spectral_slope(out: &mut [i16], src: &[i16], n: i16, taps: &[i16]) {
    let mut scratch = [0i16; 0x68];
    build_spectrum_history(&mut scratch, src, n);
    hilbert_diff(out, &scratch, n as u16, taps);
}

/// Lay a spectral envelope into the analysis history block and
/// extend it.
///
/// Word `0x13` is zeroed, `src[0..n]` is copied to words `0x14..`, and the
/// remainder out to word `0x53` is filled with a straight ramp falling by
/// `0x5c5` per bin from the last source value (a saturating subtract of
/// `0xfa3b << 16`). Words past `0x54` are then filled by walking *backwards*
/// from word `0x52`, mirroring the tail, and finally words `0x12` down to `0x00`
/// mirror words `0x14` upwards. The result is a symmetric extension on both
/// edges so the following interpolation never reads past the data.
///
/// Domain: `1 <= n <= 0x40`; the state must hold `0x68` words.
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

/// Ten-tap antisymmetric (Hilbert / differentiating) filter over
/// a spectrum, sliding one word per output.
///
/// The taps at `0x10381c18` are `18411/(2k+1)` for `k = 0..9`, i.e. the
/// truncated impulse response of a Hilbert transformer. Each output is
/// `sum_k 2·t_k·(x[b+2+2k] − x[b−2k])` accumulated in a wrapping 32-bit
/// register, then reduced by [`frac_at_exp`] at exponent 1. `b` starts at word
/// `0x13` of `src` and advances by one per output, so `src` is read over words
/// `1 ..= 0x32 + n`.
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
