//! Between the payload decoders and the synthesiser: the first half-frame's
//! parameters, interpolated between the previous frame and the current one,
//! and the suppression of spectral peaks that appear suddenly on a frame
//! received with errors.

use crate::engine::bfp::{div_norm, dot_norm64, ratio_q16, sqrt_to_exp};
use crate::engine::fixed::{
    high16, norm_scan_or_zero, read_i32, shift32, shl_sat, up16, write_i32,
};
use crate::engine::params::{copy_params_spectrum, harmonic_count};

/// Complete the parameter block of a frame's first half-frame.
///
/// Both payload decoders call this at the end of every decoded frame. `cur`
/// is the frame just decoded, which the second half-frame is synthesised from
/// as it stands, and `prev` the previous decoded frame. `dst` is the first
/// half-frame's block; the decoder has already written its class, tone code,
/// voicing dibits (words 4–5) and pulse offset (word 7).
///
/// Words of a block: `[0]` frame class, `[1]` tone code (`0xff` for none),
/// `[2]` `L`, `[4..6]` the packed voicing dibits, `[6]` `w0`, `[7]` the pulse
/// offset, `[8..0x40]` the log-magnitude envelope, `[0x43]` (in `prev` only)
/// the count of frames since `prev` was decoded.
///
/// If either block is a tone (`[1] != 0xff`) there is nothing to interpolate
/// and `dst` is [`copy_params_spectrum`] of `cur`. Otherwise:
///
/// * `prev` is a silence frame (class 2): copy `cur` but keep `dst`'s own
///   voicing word and word 7, and — unless `cur` is silence too — halve every
///   log magnitude (an arithmetic shift of the 56 envelope words).
/// * neither is silence: interpolate. The fundamental comes from
///   [`interp_fundamental`], steered by the voicing word already in `dst`;
///   that sets `L` ([`harmonic_count`]); and the envelope becomes the average
///   of the two frames' envelopes resampled onto the new harmonic grid
///   ([`average_neighbour_envelopes`]). `dst`'s class, voicing word and word 7
///   stay as the decoder wrote them.
/// * `cur` is silence and `prev` is not: copy `prev`, or `cur` if `prev` is
///   stale (`prev[0x43] >= 2`, a frame went undecoded in between) or is class
///   3. Then, if word 7 of the copy is positive, lower it by `0x5000`;
///   otherwise clear the high bit of every voicing dibit
///   (`mask &= 0x55555555`) and zero word 7.
///
/// Reference routine: `0x10314980`.
pub(crate) fn first_half_params(dst: &mut [i16], cur: &[i16], prev: &[i16]) {
    if cur[1] as u16 != 0xff || prev[1] as u16 != 0xff {
        copy_params_spectrum(dst, cur);
        return;
    }

    if prev[0] == 2 {
        // The voicing mask and word 7 survive the copy.
        let mask = read_i32(dst, 4) as u32;
        let offs = dst[7];
        copy_params_spectrum(dst, cur);
        write_i32(dst, 4, mask as i32);
        dst[7] = offs;
        if cur[0] != 2 {
            for w in dst.iter_mut().skip(8).take(0x38) {
                *w >>= 1;
            }
        }
        return;
    }

    if cur[0] != 2 {
        let w0 = interp_fundamental(read_i32(dst, 4) as u32, cur, prev);
        dst[6] = w0 as i16;
        dst[2] = harmonic_count(w0 as i16);
        dst[1] = cur[1];
        average_neighbour_envelopes(dst, cur, prev);
        return;
    }

    let src = if prev[0x43] < 2 && prev[0] != 3 {
        prev
    } else {
        cur
    };
    copy_params_spectrum(dst, src);
    if dst[7] > 0 {
        // The reference forms this as `((x << 16) - 0x4fff0001) >> 16`, which
        // is `x - 0x5000` with 16-bit wraparound.
        dst[7] = dst[7].wrapping_sub(0x5000);
    } else {
        write_i32(dst, 4, ((read_i32(dst, 4) as u32) & 0x5555_5555) as i32);
        dst[7] = 0;
    }
}

/// Choose the fundamental for a half-frame interpolated between two parameter
/// blocks, according to their voicing patterns.
///
/// `a` and `b` are parameter blocks — the caller passes the current frame as
/// `a` and the previous one as `b` — with a 32-bit voicing pattern in words
/// 4–5 and the fundamental `w0` in word 6. The patterns are packed dibits;
/// the low bit of a dibit (`& 0x55555555`) marks a voiced band and the high
/// bit (`& 0xaaaaaaaa`) a pulsed one. `flags` is the interpolated
/// half-frame's own pattern.
///
/// If `b` has a voiced band and `flags` has no pulsed band, the result is
/// `sqrt(a.w0 · b.w0)` — the geometric mean, evaluated by [`sqrt_to_exp`] on
/// the doubled product at input exponent −8 and output exponent −4 —
/// provided `a` also has a voiced band; if `a` has none the result is `b`'s
/// `w0` unchanged. In every other case `a`'s `w0` passes through.
///
/// The result is zero-extended from 16 bits.
///
/// Reference routine: `0x10314a90`.
fn interp_fundamental(flags: u32, a: &[i16], b: &[i16]) -> u16 {
    if (read_i32(b, 4) as u32) & 0x5555_5555 != 0 && flags & 0xaaaa_aaaa == 0 {
        if (read_i32(a, 4) as u32) & 0x5555_5555 != 0 {
            let p = (a[6] as i32).wrapping_mul(b[6] as i32).wrapping_mul(2);
            return sqrt_to_exp(p, -8, -4) as u16;
        }
        return b[6] as u16;
    }
    a[6] as u16
}

/// Average two frames' spectral envelopes onto the harmonic grid of the block
/// between them.
///
/// `dst` already holds its own `L` and `w0`. The envelopes of `p` and `q` are
/// each resampled by [`interp_envelope`] from their own fundamental onto
/// `dst`'s, then averaged elementwise as `(a + b) >> 1` (rounding towards
/// −∞) and clamped to the codec's symmetric log-magnitude range `±0x77ff`.
/// The result is written into `dst`'s envelope, and the tail out to harmonic
/// 55 is filled by repeating the last live harmonic.
///
/// Each parameter block is addressed in words: `[2]` is `L`, `[6]` is the
/// fundamental `w0`, and `[8 ..= 0x3f]` the 56-point envelope.
///
/// Domain: `1 <= dst[2] <= 0x38`, and the `w0` of both `p` and `q` non-zero
/// (a zero divisor faults inside [`ratio_q16`]).
///
/// Reference routine: `0x10314ae0`.
fn average_neighbour_envelopes(dst: &mut [i16], p: &[i16], q: &[i16]) {
    let l = dst[2];
    let mut a = [0i16; 0x38];
    let mut b = [0i16; 0x38];
    interp_envelope(&mut a, dst[6], p[6], &p[8..], l as u16);
    interp_envelope(&mut b, dst[6], q[6], &q[8..], l as u16);

    let mut i: i16 = 0;
    while i < dst[2] {
        let s = (b[i as usize] as i32).wrapping_add(a[i as usize] as i32) >> 1;
        let mut v = s as i16;
        v = v.clamp(-0x77ff, 0x77ff);
        dst[8 + i as usize] = v;
        i = i.wrapping_add(1);
    }

    let n = dst[2];
    if n < 0x38 {
        let pad = dst[7 + n as usize];
        let mut k = (0x38u16.wrapping_sub(n as u16)) as u32;
        let mut d = 8 + n as usize;
        while k != 0 {
            dst[d] = pad;
            d += 1;
            k -= 1;
        }
    }
}

/// Resample a 56-point spectral envelope onto `n` points at the rate
/// `num/den`, with linear interpolation between neighbours.
///
/// `num` is the fundamental of the grid being produced and `den` that of the
/// envelope's own grid. The envelope is first edge-extended to 60 points by
/// [`spread_hold`], which delays it one place and repeats the first and last
/// values, so table entry `j` is source harmonic `j` counted from 1. The step
/// is the Q16 ratio `num/den` from [`ratio_q16`]; the accumulator starts at
/// one whole step and advances by it each output, so output harmonic `k`
/// (from 1) reads the table at `k·num/den`. Its integer part indexes the
/// table — clamped to 59 at both taps, so the tail saturates rather than
/// running off — and its fractional part, **halved to a Q15 weight**, mixes
/// the two taps: `out[k] = tmp[i]·(0x7fff − w) + tmp[i+1]·w` on a saturating
/// Q31 accumulator.
///
/// Domain: `den != 0` (a zero divisor faults inside [`ratio_q16`]) and the
/// step must be non-negative with `n · step` not wrapping into the sign bit —
/// the index is used signed and unguarded below zero. `src` must hold 56
/// words.
///
/// Reference routine: `0x10314be0`.
fn interp_envelope(out: &mut [i16], num: i16, den: i16, src: &[i16], n: u16) {
    let mut tmp = [0i16; 60];
    spread_hold(&mut tmp, src, 0x3c);
    let step = ratio_q16(num, den);

    if (n as i16) <= 0 {
        return;
    }
    let mut acc = step;
    for slot in out.iter_mut().take(n as usize) {
        let idx = high16(acc);
        // fractional part, then >>1: a Q16 fraction becomes a Q15 weight.
        let w = high16(((acc.wrapping_sub(up16(idx)) as u32) << 15) as i32);

        let i0 = if idx > 0x3b { 0x3b } else { idx };
        let i1 = {
            let t = i0.wrapping_add(1);
            if t > 0x3b {
                0x3b
            } else {
                t
            }
        };

        let lo = (tmp[i0 as usize] as i32)
            .wrapping_mul(0x7fffi16.wrapping_sub(w) as i32)
            .wrapping_mul(2);
        // The saturating fractional multiply's (-32768, -32768) guard.
        // Unreachable here: `w` is a halved 16-bit fraction and so never
        // leaves [0, 0x7fff], so the second operand is never -0x8000.
        let hi = if w == i16::MIN && tmp[i1 as usize] == i16::MIN {
            i32::MAX
        } else {
            (tmp[i1 as usize] as i32)
                .wrapping_mul(w as i32)
                .wrapping_mul(2)
        };

        // The two weights sum to exactly 0x7fff, which bounds |lo + hi| by
        // 2 * 0x8000 * 0x7fff = 0x7fff0000: this saturation is also
        // unreachable, and is kept only because the reference has it.
        *slot = high16(hi.saturating_add(lo));
        acc = acc.wrapping_add(step);
    }
}

/// Edge-extend a 56-point envelope to `n` points: delay it one place with
/// the first value duplicated, then hold the last value out to `n`.
///
/// `dst[0] = src[0]` and `dst[i] = src[i-1]` for `i` in 1..=56; anything from
/// index 57 up to `n` repeats `src[55]`. Applied to a spectral envelope
/// before interpolation so both taps always exist.
///
/// Reference routine: `0x10314870`.
fn spread_hold(dst: &mut [i16], src: &[i16], n: i16) {
    dst[0] = src[0];
    dst[1..(0x38usize + 1)].copy_from_slice(&src[..((0x38usize - 1) + 1)]);
    if n > 0x39 {
        dst[0x39..n as usize].fill(src[0x37]);
    }
}

/// [`spread_hold`] with the arguments in (dst, n, src) order.
///
/// The reference has this as a separate routine that reads the hold value
/// back from `dst[56]` instead of `src[55]`; `dst[56]` has just been written
/// from `src[55]`, so the output is identical.
///
/// Reference routine: `0x10314d10`.
fn spread_hold_alt(dst: &mut [i16], n: i16, src: &[i16]) {
    spread_hold(dst, src, n);
}

/// Adaptive suppression of spectral peaks that appear suddenly against the
/// previous frame.
///
/// `cur` and `prev` are the frame just decoded and the previous decoded
/// frame, word-indexed here: `[2]` is the harmonic count `L`, `[6]` the
/// fundamental `w0`, `[8..]` the Q11 log magnitudes, and `prev[0x41]` a slow
/// level tracker. `err_total` is the control block's total error count and
/// `err_1` the error count at `C_ERROR_RATE`, the word the wrapper's
/// `FrameStatus::error_rate` drives.
///
/// Three stages:
///
/// 1. **Level tracking.** The RMS of `cur`'s log magnitudes is formed as
///    `sqrt(dot(m,m) / L)` in block floating point ([`dot_norm64`],
///    [`div_norm`], [`sqrt_to_exp`] at exponent 4). If that RMS is above
///    `tracker - 0x800` the tracker moves toward it as
///    `0.98·tracker + 0.02·rms` — the unsigned Q16 constants `0xfae0` and
///    `0xa3d6 >> 5` — otherwise it decays by 20 per frame.
///
/// 2. **Threshold.** Gated on `err_total >= 4 || err_1 >= 2`; otherwise the
///    routine stops after stage 1. The previous frame's magnitudes are
///    spread one place right into a 60-point curve ([`spread_hold_alt`]), and
///    a floor `tracker + 0x2c00 - 0x400·err_1` is computed with saturation.
///    The `0x400·err_1` term is formed as `(err_1 << 27) >> 1`, which wraps
///    for `err_1 >= 16`.
///
/// 3. **Per-harmonic clamp.** For harmonic `k = i+1` the floor is tilted down
///    by `min(6·k·w0 / 256, 0x1000)`. The previous frame's curve is resampled
///    at the warped position `k · w0_cur / w0_prev` with linear
///    interpolation, so harmonics are compared across a pitch change. Where
///    the current magnitude exceeds *both* that resampled value by more than
///    `0x1000` *and* the tilted floor, it is moved toward the previous frame
///    by `(interp - cur) · min(cur - floor, 0x400) / 0x800` — at most half
///    way — and re-clamped to the log-magnitude range `±0x77ff`.
///
/// Domain: `cur[2] = L` in `1..=56`; `cur[6]` and `prev[6]` non-zero (both
/// divides fault otherwise) and their ratio small enough that the warped
/// index stays inside the 60-word curve.
///
/// Reference routine: `0x10314f30`.
pub(crate) fn suppress_spectral_peaks(
    cur: &mut [i16],
    prev: &mut [i16],
    err_total: i16,
    err_1: i16,
) {
    let l = cur[2];

    // -- stage 1: RMS and the level tracker ---------------------------------
    let vn = if l > 0 { l as usize } else { 0 };
    let mut e: i16 = 0;
    let energy = {
        let mags = &cur[8..8 + vn];
        dot_norm64(&mut e, mags, mags, l as u16)
    };
    e = e.wrapping_add(8);

    let ll = (l as i32) << 16;
    let sh = norm_scan_or_zero(ll) as u16;
    let den = (((ll as u32) << (sh as u32 & 0x1f)) as i32) >> 16;
    let mean = div_norm(energy, e, den as i16, (0xf - sh as i32) as i16, &mut e);
    let rms = sqrt_to_exp((mean as i32) << 16, e, 4) as u16;

    let t = prev[0x41] as i32;
    let s0 = (t << 16).saturating_add(0xf800_0000u32 as i32);
    let s1 = s0.saturating_sub(((rms as i16) as i32) << 16);
    prev[0x41] = if s1 < 0 {
        ((t.wrapping_mul(0xfae0)).wrapping_add(((rms as i16 as i32).wrapping_mul(0xa3d6)) >> 5)
            >> 16) as i16
    } else {
        (((t << 16).wrapping_sub(0x0013_0001)) >> 16) as i16
    };

    if err_total < 4 && err_1 < 2 {
        return;
    }

    // -- stage 2: the previous frame's curve and the floor -------------------
    let mut curve = [0i16; 60];
    spread_hold_alt(&mut curve, 0x3c, &prev[8..]);

    let tr = prev[0x41] as i32;
    let base = 0x2c00_0000i32.wrapping_sub(((err_1 as i32) << 27) >> 1);
    let floor0 = ((tr << 16).saturating_add(base) >> 16) as u16;

    // w0_cur / w0_prev in block floating point
    let w1 = (cur[6] as i32) << 16;
    let n1 = norm_scan_or_zero(w1) as u16;
    let num = ((w1 as u32) << (n1 as u32 & 0x1f)) as i32;
    let w2 = (prev[6] as i32) << 16;
    let n2 = norm_scan_or_zero(w2) as u16;
    let den2 = (((w2 as u32) << (n2 as u32 & 0x1f)) as i32) >> 16;
    let mut ratio_exp: i16 = 0;
    let ratio = div_norm(
        num,
        (0u32.wrapping_sub(n1 as u32).wrapping_sub(4)) as u16 as i16,
        den2 as i16,
        (0xffff_fffcu32.wrapping_sub(n2 as u32)) as u16 as i16,
        &mut ratio_exp,
    );

    if l <= 0 {
        return;
    }

    // -- stage 3: per-harmonic clamp ----------------------------------------
    let floor_q31 = ((floor0 as i16) as i32) << 16;
    let ratio_i = ratio as i32;
    let mut i: u16 = 0;
    loop {
        let k = i.wrapping_add(1) as i16;
        let tilt6 = (((k as i32).wrapping_mul(0x60000)) >> 16) as i16 as i32;
        let tilt = (tilt6.wrapping_mul(cur[6] as i32) << 8) >> 16;
        let mut tilt = tilt as u16 as i32;
        if (tilt as u16 as i16) > 0x1000 {
            tilt = 0x1000;
        }
        let fl = floor_q31.wrapping_sub(((tilt as u16 as i16) as i32) << 16);
        let fl16 = (fl >> 16) as u16;

        let warped = shift32(ratio_i.wrapping_mul(k as i32).wrapping_mul(2), ratio_exp);
        let idx = ((warped >> 16) as u16 as i16) as i32;
        let frac = ((warped.wrapping_sub(idx << 16) << 15) >> 16) as u16 as i16 as i32;
        let co = ((0x7fffi32 - frac) as i16) as i32;
        let interp = (((co.wrapping_mul(curve[idx as usize] as i32))
            .wrapping_add((curve[idx as usize + 1] as i32).wrapping_mul(frac)))
        .wrapping_mul(2)
            >> 16) as u16 as i16 as i32;

        let p = 8usize + (i as i16) as usize;
        let interp_q31 = interp << 16;
        let c = cur[p] as i32;
        let d1 = (c << 16).saturating_sub(interp_q31);
        if d1.saturating_add(-0x1000_0000) > 0 {
            let c = cur[p] as i32;
            let d3 = (c << 16).saturating_sub(((fl16 as i16) as i32) << 16);
            if d3 > 0 {
                let mut g = (d3 >> 16) as u16 as i16;
                if g > 0x400 {
                    g = 0x400;
                }
                let c = cur[p] as i32;
                let delta = (interp_q31.saturating_sub(c << 16) >> 16) as i16;
                let prod = if delta == -0x8000 && g == -0x8000 {
                    0x7fff_ffff
                } else {
                    (delta as i32).wrapping_mul(g as i32).wrapping_mul(2)
                };
                let step = shl_sat(prod, 4);
                let c = cur[p] as i32;
                let ns = (((c << 16).saturating_add(step)) >> 16) as i16;
                cur[p] = ns;
                cur[p] = ns.clamp(-0x77ff, 0x77ff);
            }
        }

        i = i.wrapping_add(1);
        if (i as i16) >= l {
            break;
        }
    }
}
