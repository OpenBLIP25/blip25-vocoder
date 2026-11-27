//! Concealment and parameter repair: choosing what to synthesise from when a
//! frame repeats, interpolating envelopes across the gap, and suppressing
//! spectral peaks that appear too suddenly to be speech.

use crate::engine::bfp::{div_norm, dot_norm64, ratio_q16, sqrt_to_exp};
use crate::engine::fixed::{
    high16, norm_scan_or_zero, read_i32, shift32, shl_sat, up16, write_i32,
};
use crate::engine::params::{copy_params_spectrum, harmonic_count};

/// Decide which parameters a frame should be synthesised from
/// when the payload said "repeat".
///
/// `cur` and `prev` are two decoded parameter blocks (words: `[0]` frame
/// class, `[1]` a repeat tag, `[2]` `L`, `[4..6]` the packed voicing dibits,
/// `[6]` `w0`, `[7]` a mute/level word, `[8..0x40]` the log-magnitude envelope,
/// `[0x43]` a hangover counter). `dst` receives the block synthesis will use.
///
/// A repeat tag of `0xff` on **both** blocks means the frame carried no new
/// spectrum, and the four cases below decide what to play instead. Any other
/// tag is an ordinary frame: `dst` is just [`copy_params_spectrum`] of `cur`.
///
/// * `prev` is a silence frame (class 2): copy `cur` but keep `dst`'s own
///   voicing word and level, and — unless `cur` is silence too — halve the
///   whole envelope, i.e. fade by 6 dB per repeat.
/// * neither is silence: interpolate. The voicing mask already in `dst`
///   selects a merged fundamental ([`merge_voiced_amplitude`]), that sets `L`
///   ([`harmonic_count`]) and the envelope becomes the average of the two
///   neighbours resampled onto the new grid
///   ([`average_neighbour_envelopes`]).
/// * `cur` is silence: play `prev` instead unless `prev` has been repeating
///   for two frames or is itself a class-3 (tone) frame. Then either decay the
///   level by `0x5000` per frame, or — once it has run out — force every band
///   unvoiced (`mask &= 0x55555555`) and mute.
///
/// The fourth argument the reference passes to `average_neighbour_envelopes` is
/// not read by it; the prototype simply has one parameter more than the body.
///
/// Reference routine: `0x10314980`.
pub(crate) fn select_repeat_params(dst: &mut [i16], cur: &[i16], prev: &[i16]) {
    if cur[1] as u16 != 0xff || prev[1] as u16 != 0xff {
        copy_params_spectrum(dst, cur);
        return;
    }

    if prev[0] == 2 {
        // The voicing mask and level survive the copy.
        let mask = read_i32(dst, 4) as u32;
        let lvl = dst[7];
        copy_params_spectrum(dst, cur);
        write_i32(dst, 4, mask as i32);
        dst[7] = lvl;
        if cur[0] != 2 {
            for w in dst.iter_mut().skip(8).take(0x38) {
                *w >>= 1;
            }
        }
        return;
    }

    if cur[0] != 2 {
        let w0 = merge_voiced_amplitude(read_i32(dst, 4) as u32, cur, prev);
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
        // `((x << 16) - 0x4fff0001) >> 16` is `x - 0x5000`: the constant is
        // `0x5000 << 16` less `0xffff`, so the low half never borrows.
        dst[7] = dst[7].wrapping_sub(0x5000);
    } else {
        write_i32(dst, 4, ((read_i32(dst, 4) as u32) & 0x5555_5555) as i32);
        dst[7] = 0;
    }
}

/// Combine two harmonic records' amplitudes according to their
/// voicing masks.
///
/// A record is `i16` words with a 32-bit voicing mask at byte `+8` (words 4–5)
/// and a Q15 amplitude at byte `+0xc` (word 6). The masks are packed dibits: an
/// odd bit set (`& 0x55555555`) means "voiced somewhere", an even bit set
/// (`& 0xaaaaaaaa`) means "unvoiced somewhere".
///
/// If `b` has voiced content and the free-standing mask `flags` has no unvoiced
/// content, the result is `sqrt(a.amp · b.amp)` — the geometric mean, evaluated
/// by [`sqrt_to_exp`] ([`sqrt_to_exp`]) on the doubled product at input exponent
/// −8 and output exponent −4 — provided `a` also has voiced content; if `a` is
/// wholly unvoiced the result is `b`'s amplitude unchanged. In every other case
/// `a`'s amplitude passes through.
///
/// The reference returns `movzx eax,ax`, so only the low 16 bits are meaningful.
///
/// Reference routine: `0x10314a90`.
fn merge_voiced_amplitude(flags: u32, a: &[i16], b: &[i16]) -> u16 {
    if (read_i32(b, 4) as u32) & 0x5555_5555 != 0 && flags & 0xaaaa_aaaa == 0 {
        if (read_i32(a, 4) as u32) & 0x5555_5555 != 0 {
            let p = (a[6] as i32).wrapping_mul(b[6] as i32).wrapping_mul(2);
            return sqrt_to_exp(p, -8, -4) as u16;
        }
        return b[6] as u16;
    }
    a[6] as u16
}

/// Average the two neighbouring frames' spectral envelopes onto
/// the current frame's harmonic grid.
///
/// Both neighbours are resampled by [`interp_envelope`] from
/// their own fundamental onto this frame's, then averaged elementwise with a
/// floor-halving 48-bit add (`shrd`/`sar`, i.e. `(a + b) >> 1`) and clamped to
/// the codec's symmetric log-magnitude range `±0x77ff`. The result is written
/// into the current frame's own envelope slot, and the tail out to harmonic 55
/// is filled by repeating the last live harmonic so downstream code can index
/// the full 56 words unconditionally.
///
/// Each parameter block is addressed in words: `[2]` is `L`, `[6]` is the
/// fundamental `w0`, and `[8 ..= 0x3f]` the 56-point envelope.
///
/// Domain: `1 <= cur[2] <= 0x38`, and both neighbours' `w0` non-zero (a zero
/// divisor faults inside `ratio_q16`).
///
/// Reference routine: `0x10314ae0`.
fn average_neighbour_envelopes(cur: &mut [i16], prev: &[i16], next: &[i16]) {
    let l = cur[2];
    let mut a = [0i16; 0x38];
    let mut b = [0i16; 0x38];
    interp_envelope(&mut a, cur[6], prev[6], &prev[8..], l as u16);
    interp_envelope(&mut b, cur[6], next[6], &next[8..], l as u16);

    let mut i: i16 = 0;
    while i < cur[2] {
        let s = (b[i as usize] as i32).wrapping_add(a[i as usize] as i32) >> 1;
        let mut v = s as i16;
        v = v.clamp(-0x77ff, 0x77ff);
        cur[8 + i as usize] = v;
        i = i.wrapping_add(1);
    }

    let n = cur[2];
    if n < 0x38 {
        let pad = cur[7 + n as usize];
        let mut k = (0x38u16.wrapping_sub(n as u16)) as u32;
        let mut d = 8 + n as usize;
        while k != 0 {
            cur[d] = pad;
            d += 1;
            k -= 1;
        }
    }
}

/// Resample a 56-point spectral envelope onto `n` points at the
/// rate `num/den`, with linear interpolation between neighbours.
///
/// The envelope is first edge-extended to 60 points by [`spread_hold`]
/// ([`spread_hold`]), which delays it one place and repeats the first and last
/// values. The step is the Q16 ratio `num/den` from [`ratio_q16`]
/// ([`ratio_q16`]); the accumulator starts at one whole step (so output 0 is
/// already one step in, not the envelope's own first point) and advances by it
/// each output sample. Its integer part indexes the table — clamped to 59 at
/// both taps, so the tail saturates rather than running off — and its
/// fractional part, **halved to a Q15 weight**, mixes the two taps:
/// `out[k] = tmp[i]·(0x7fff − w) + tmp[i+1]·w` on a saturating Q31 accumulator.
///
/// Domain: `den != 0` (a zero divisor faults inside `ratio_q16`) and the step
/// must be non-negative with `n · step` not wrapping into the sign bit — the
/// index is used signed and unguarded below zero. `src` must hold 56 words.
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
        // The (-32768, -32768) guard of §4.1. Unreachable here: `w` is a
        // halved 16-bit fraction and so never leaves [0, 0x7fff], so the
        // second operand of the multiply is never -0x8000.
        let hi = if w == i16::MIN && tmp[i1 as usize] == i16::MIN {
            i32::MAX
        } else {
            (tmp[i1 as usize] as i32)
                .wrapping_mul(w as i32)
                .wrapping_mul(2)
        };

        // The two weights sum to exactly 0x7fff, which bounds
        // |lo + hi| by 2 * 0x8000 * 0x7fff = 0x7fff0000: this saturation is
        // also unreachable, and is kept only for fidelity.
        *slot = high16(hi.saturating_add(lo));
        acc = acc.wrapping_add(step);
    }
}

/// Copy 57 words with the first sample duplicated, then hold
/// the last value out to `n`.
///
/// `dst[0] = src[0]` and `dst[i] = src[i-1]` for `i` in 1..=56, so the source's
/// 56 values become a 57-point sequence delayed by one with its left edge
/// extended; anything past index 56 repeats `src[55]`. This is the standard
/// edge extension applied to a spectral envelope before interpolation.
///
/// Reference routine: `0x10314870`.
fn spread_hold(dst: &mut [i16], src: &[i16], n: i16) {
    dst[0] = src[0];
    dst[1..(0x38usize + 1)].copy_from_slice(&src[..((0x38usize - 1) + 1)]);
    if n > 0x39 {
        dst[0x39..n as usize].fill(src[0x37]);
    }
}

/// Identical to [`spread_hold`] but with the arguments in
/// (dst, n, src) order and the hold value read back from `dst[56]`.
///
/// Since `dst[56]` was just written from `src[55]`, the two produce the same
/// bytes; the reference contains both because the call sites differ.
///
/// Reference routine: `0x10314d10`.
fn spread_hold_alt(dst: &mut [i16], n: i16, src: &[i16]) {
    // `dst[0x38]` was just written from `src[0x37]`, so reading the pad from
    // either buffer gives the same word; one body serves both entry points.
    spread_hold(dst, src, n);
}

/// Adaptive suppression of spectral peaks that appear suddenly
/// against the previous frame.
///
/// `cur` and `prev` are two parameter blocks, word-indexed here: `[2]` is the
/// harmonic count `L`, `[6]` the fundamental `w0`, `[8..]` the Q15 log
/// magnitudes, and `prev[0x41]` a slow level tracker.
///
/// Three stages:
///
/// 1. **Level tracking.** The RMS of `cur`'s magnitudes is formed as
///    `sqrt(dot(m,m) / L)` in block floating point ([`dot_norm64`],
///    [`div_norm`], [`sqrt_to_exp`] at exponent 4). If that RMS is above
///    `tracker - 0x800` the tracker moves toward it as `0.98·tracker +
///    0.02·rms` — the unsigned Q16 constants `0xfae0` and `0xa3d6 >> 5` of SPEC
///    §4.1 — otherwise it decays by 20 per frame.
///
/// 2. **Threshold.** Gated on `frame_kind >= 4 || sub_mode >= 2`. The previous
///    frame's magnitudes are spread one place right into a 60-tap curve
///    ([`spread_hold_alt`]), and a floor `tracker + 0x2c00 - 0x400·sub_mode` is
///    computed with saturation.
///
/// 3. **Per-harmonic clamp.** For harmonic `k = i+1` the floor is tilted down
///    by `min(6·k·w0 / 256, 0x1000)` — a fixed spectral tilt. The previous
///    frame's curve is resampled at the warped position `k · w0_cur / w0_prev`
///    with linear interpolation, so harmonics are compared across a pitch
///    change. Where the current magnitude exceeds *both* that resampled value
///    by more than `0x1000` *and* the tilted floor, it is pulled back toward
///    the previous frame by `(interp - cur) · min(cur - floor, 0x400)` scaled
///    up 4 bits, and re-clamped to the log-magnitude envelope `±0x77ff`.
///
/// Note the saturating add at the update takes its clamp sign from the
/// **addend**, not the accumulator.
///
/// Domain: `cur[2] = L` in `1..=56`; `cur[6]` and `prev[6]` non-zero (both
/// divides fault otherwise) and their ratio at most 1 so the warped index stays
/// inside the 60-word curve.
///
/// Reference routine: `0x10314f30`.
pub(crate) fn suppress_spectral_peaks(
    cur: &mut [i16],
    prev: &mut [i16],
    frame_kind: i16,
    sub_mode: i16,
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

    if frame_kind < 4 && sub_mode < 2 {
        return;
    }

    // -- stage 2: the previous frame's curve and the floor -------------------
    let mut curve = [0i16; 60];
    spread_hold_alt(&mut curve, 0x3c, &prev[8..]);

    let tr = prev[0x41] as i32;
    let base = 0x2c00_0000i32.wrapping_sub(((sub_mode as i32) << 27) >> 1);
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
