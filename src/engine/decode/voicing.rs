//! Decoder-side voicing: unpacking the band voicing fields into per-harmonic
//! tags, and the full-rate decoder's error-driven voicing override.
//!
//! A voicing pattern is a 32-bit word of dibits, one per band, lowest band in
//! the low bits: `00` unvoiced (noise), `01` voiced (harmonic), `10` pulsed (a
//! single pulse per half-frame, placed by the block's word 7).

use crate::engine::bfp::div32_half;
use crate::engine::fixed::{high16, norm_scan_or_zero, read_i32, shift32, shl_sat, write_i32};
use crate::engine::math::{log2_q, log2_q11};
use crate::engine::params::{
    expand_dibits, frame_size_class, gather_dibits, triads_capped, voicing_pattern,
};
use crate::engine::vector::fill16;

/// Override band voicing decisions on a frame received with errors: declare
/// voiced every three-harmonic band whose peak exceeds an error-dependent
/// threshold, take the pitch-dependent floor out of the bands so declared,
/// and publish the result as a dibit pattern into both parameter blocks.
///
/// This is the decoder's form of IMBE adaptive smoothing (TIA-102.BABA-A
/// Eq. 112–113), applied per band and in the log domain.
///
/// `cur` and `synth` are the frame's two parameter blocks, second half-frame
/// and first, viewed as `i16`: word 2 is the harmonic count *L*, words 4/5 a
/// 32-bit voicing dibit pattern, word 6 the fundamental `w0`, and words `8..`
/// the per-harmonic log magnitudes. `prev` is the decoder's previous-frame
/// block; only its voicing pattern (`+0x08`) and its `PREV_TRACK` counter
/// (`+0x88`) are read. `mask_io` is the frame's band voicing field, read and
/// written: bit 0 is the top band. `err_rate`, `err_total` and `err_counts`
/// come from the control block (smoothed error rate, total error count, and
/// the per-code-vector counts); `mant`/`exp` are the running energy estimate
/// passed on to [`voicing_level`].
///
/// **Guard.** Nothing happens unless `err_rate > 0x28f` (0.005 in Q17) or
/// `err_total >= 4`; *and* neither parameter block's pattern has the high bit
/// of any dibit set (`pattern & 0xaaaaaaaa`); *and* one of: `PREV_TRACK` is
/// positive, `cur`'s pattern is non-zero, or `w0` falls outside the narrow
/// band `[0x3d63, 0x40b5]`. The crate's own wrapper leaves both error words
/// zero, so through it the routine always returns at the first test.
///
/// **Per-band test.** Bands run from the top down: band `triads-1` covers
/// harmonics `3*(triads-1) ..= 55`, and band `k` covers `3k ..= 3k+2`, where
/// `triads` is [`triads_capped`] of *L*. For each band the peak magnitude is
/// taken (floored at `-0x5000`) and the pitch-dependent floor
/// `log2_q11(w0) / 4` ([`log2_q11`]) is subtracted. For a band whose upper
/// edge is above `L / 2`, a negative spectral tilt from [`weighted_slope`]
/// adds a further `slope / 4`. If what remains exceeds the level from
/// [`voicing_level`] and the band is not already flagged, the band is marked
/// voiced and the floor is **saturatingly subtracted out of every harmonic in
/// it**, each result clamped to the symmetric `±0x77ff`.
///
/// **Publication.** The 16-bit mask goes back to `*mask_io`. With more than
/// eight bands it is folded onto the eight fixed frequency bands by
/// [`map_voicing_bits`]; the previous frame's dibits are gathered from `prev`
/// by [`gather_dibits`], the pair is run through the voicing codebook
/// [`voicing_pattern`] with the mask offset by `0x38`, and [`expand_dibits`]
/// writes the half *combined* with the previous frame into `synth`'s pattern
/// word and the *fresh* half into `cur`'s.
///
/// Note the `& 0xffff` on the already-flagged test: the band bit is shifted
/// left in a 32-bit register but tested 16-bit, so a seventeenth band could
/// never see itself as flagged. `triads` caps at 12, so this is unreachable.
///
/// Reference routine: `0x103153a0`.
pub(crate) fn voicing_decision(
    cur: &mut [i16],
    synth: &mut [i16],
    prev: &[i16],
    mask_io: &mut u16,
    err_rate: i16,
    err_total: i16,
    err_counts: &[i16],
    mant: i16,
    exp: i16,
) {
    if err_rate <= 0x28f && err_total < 4 {
        return;
    }
    let cur_pat = read_i32(cur, 4) as u32;
    if cur_pat & 0xaaaa_aaaa != 0 {
        return;
    }
    if (read_i32(synth, 4) as u32) & 0xaaaa_aaaa != 0 {
        return;
    }
    let w0 = cur[6];
    if !(prev[0x44] > 0 || cur_pat != 0 || !(0x3d63..=0x40b5).contains(&w0)) {
        return;
    }

    let l = cur[2];
    let slope = weighted_slope(&cur[8..], l) as i16;
    let level = voicing_level(mant, exp, err_rate, err_counts) as i16;
    let floor = ((log2_q11(w0) as i16 as i32) << 16) >> 2;
    let triads = triads_capped(l);

    let mut bit: u32 = 1;
    let mut mask: u32 = *mask_io as u32;

    let mut k = (triads.wrapping_sub(1)) as u16; // band counter, tested as i16
    if (k as i16) >= 0 {
        let mut lo = (k as i16 as i32).wrapping_mul(3); // first harmonic of the band
        let mut top = (k.wrapping_mul(3)) as u32; // one past the band's last harmonic
        let mut hi: u32 = 0x38;
        loop {
            let prev_top = top;
            // Peak of the band, seeded at -0x5000 — a floor, not a sentinel:
            // a band entirely quieter than that scores as if it were at
            // -0x5000. The scan runs downward and the comparison is strict, so
            // ties keep the highest index; only the value is used, so the
            // tie rule is not observable.
            let mut peak: i16 = -0x5000;
            let last = hi.wrapping_sub(1);
            let mut c = last as u16;
            while (c as i16 as i32) >= lo {
                let v = cur[8 + (c as i16 as i32) as usize];
                if peak < v {
                    peak = v;
                }
                c = c.wrapping_sub(1);
            }
            let mut s = (((peak as i32) << 16).wrapping_sub(floor) >> 16) as i16;
            if ((hi as u16 as i16 as i32) * 2) > (l as i32) && slope < 0 {
                s = ((((slope as i32) << 16) >> 2).wrapping_add((s as i32) << 16) >> 16) as i16;
            }

            if s > level && ((bit as u16) & (mask as u16)) == 0 {
                mask |= bit;
                let mut j = last as u16;
                while (j as i16 as i32) >= lo {
                    let idx = 8 + (j as i16 as i32) as usize;
                    let a = (cur[idx] as i32) << 16;
                    let d = a.wrapping_sub(floor);
                    let r = if ((d ^ a) & (!floor ^ d)) < 0 {
                        0x7fff_ffffi32.wrapping_add((a < 0) as i32)
                    } else {
                        d
                    };
                    let v = high16(r);
                    cur[idx] = v.clamp(-0x77ff, 0x77ff);
                    j = j.wrapping_sub(1);
                }
            }

            lo = lo.wrapping_sub(3);
            bit = bit.wrapping_shl(1);
            k = k.wrapping_sub(1);
            hi = (prev_top as u16) as u32;
            top = prev_top.wrapping_sub(3);
            if (k as i16) < 0 {
                break;
            }
        }
    }

    *mask_io = mask as u16;

    // At exactly eight bands the fold would change nothing: map_voicing_bits
    // with nbands = 8 returns `mask & 0xff` for every L that yields eight
    // triads (22..=24).
    let mut nbands = triads;
    if nbands > 8 {
        mask = map_voicing_bits(mask as i16, nbands as i32, l) as u16 as u32;
        nbands = 8;
    }
    let prev_dibits = gather_dibits((read_i32(prev, 4) as u32) as i32) as u16;
    let pat = voicing_pattern(
        (mask as u16).wrapping_add(0x38) as i16,
        prev_dibits as u32,
        nbands,
    );
    let mut o0 = read_i32(synth, 4) as u32;
    let mut o1 = read_i32(cur, 4) as u32;
    expand_dibits(&mut o0, &mut o1, pat);
    write_i32(synth, 4, o0 as i32);
    write_i32(cur, 4, o1 as i32);
}

/// Tilt of `v[..n]`: `4 * sum(w[i]*v[i]) / n^2` with the antisymmetric ramp
/// `w[i] = n + 1 - 2*(i+1)`, truncated.
///
/// The weights run from `n-1` down to `-(n-1)` in steps of two, so a flat
/// vector gives zero and a vector that falls with `i` gives a positive
/// result. Both the numerator and `n^2` are renormalised before a single
/// divide, and the quotient is shifted back by the difference of their
/// exponents. The result is in the units of `v`; the caller keeps its low 16
/// bits.
///
/// Domain: `n >= 1` — `n == 0` divides by zero.
///
/// Reference routine: `0x10314d80`.
#[inline(never)]
fn weighted_slope(v: &[i16], n: i16) -> i32 {
    let mut acc = 0i32;
    let mut i = 0i16;
    if n > 0 {
        while i < n {
            i += 1;
            let w = high16(
                ((n.wrapping_add(1) as i32).wrapping_mul(0x10000))
                    .wrapping_add((i as i32).wrapping_mul(-0x20000)),
            );
            acc = acc.wrapping_add(
                (w as i32)
                    .wrapping_mul(v[(i - 1) as usize] as i32)
                    .wrapping_mul(2),
            );
        }
    }
    let na = norm_scan_or_zero(acc) as u16 as u32;
    let sq = (n as i32).wrapping_mul(n as i32).wrapping_mul(2);
    let ns = norm_scan_or_zero(sq) as u16 as u32;
    let q = div32_half(
        (((acc as u32) << (na & 0x1f)) as i32) >> 1,
        ((((sq as u32) << (ns & 0x1f)) as i32) >> 16) as i16,
    ) as i16;
    let qh = (q as i32) << 16;
    let s = ((0x13u32.wrapping_sub(na) & 0xffff) as i32 - 0x1f) + ns as i32;
    let sw = s as i16;
    if sw >= 0 {
        (((qh as u32) << ((sw as u8) & 0x1f) as u32) as i32) >> 16
    } else if sw < -0x1e {
        qh >> 31
    } else {
        (qh >> ((sw as u8).wrapping_neg() & 0x1f) as u32) >> 16
    }
}

/// The level a band's peak must exceed to be declared voiced, as a Q11 base-2
/// logarithm: an error-dependent offset plus 0.375 of the log of the running
/// energy estimate.
///
/// The offset is `0x400` (0.5) unless `err_counts[4]` is zero and
/// `err_rate <= 0x666`, in which case it is
/// `(0x2c000000 - err_rate * 0x64000) >> 16`, i.e. `5.5 - 400·ε` for the Q17
/// error rate `ε = err_rate / 2^17 <= 0.0125`. The energy term is
/// `log2_q(mant, exp + 30)` ([`log2_q`]) brought to Q10 by `shl_sat(_, 10)`
/// and weighted by `0xc000` — the unsigned Q16 fraction 0.75, which against
/// the Q11 result is 0.375. A non-positive mantissa substitutes the constant
/// `-10.0` (`0xfff60000`) for the logarithm.
///
/// These are the two finite cases of BABA-A Eq. 112 in the log domain:
/// `V_M = 45.255·S_E^0.375·exp(-277.26·ε_R)` when `ε_R <= 0.0125` and
/// `ε_4 = 0`, else `1.414·S_E^0.375` (`log2 45.255 = 5.5`,
/// `277.26·log2 e = 400`, `log2 1.414 = 0.5`). The match is what identifies
/// `err_rate` as `ε_R` and `err_counts[4]` as `ε_4`.
///
/// Reference routine: `0x10314e60`.
fn voicing_level(mant: i16, exp: i16, err_rate: i16, err_counts: &[i16]) -> i32 {
    let floor: i16 = if err_counts[4] == 0 && err_rate <= 0x666 {
        (0x2c00_0000i32.wrapping_sub((err_rate as i32).wrapping_mul(0x64000)) >> 16) as i16
    } else {
        0x400
    };
    let l = if mant < 1 {
        0xfff6_0000u32 as i32
    } else {
        log2_q(mant, exp.wrapping_add(0x1e))
    };
    let h = high16(shl_sat(l, 10)) as i32;
    h.wrapping_mul(0xc000).wrapping_add((floor as i32) << 16) >> 16
}

/// Remap a packed voicing field onto eight fixed frequency bands.
///
/// `bits` holds one bit per coded band of three harmonics, the lowest band in
/// bit `nbands - 1`, and `l` is the harmonic count. For each of eight band
/// centres (0x0c00, 0x1c00 … 0x7c00 in Q15 of half the sample rate) the
/// routine works out which coded band the centre falls in, as
/// `floor((centre·l/0.9254 - 2) / 3)`: `0xece6` is 0.9254 in Q16, the share
/// of the band that `l` harmonics span, and the normalise-and-multiply by
/// `0xb86c` (`2 / (3·0.9254)` in Q16) does the rest. A negative numerator
/// gives band 0. The bit index is `nbands - 1 - band`; for the `i`-th centre
/// an index below `7 - i` is replaced by `7 - i`. The selected bit of `bits`
/// is shifted into the result, lowest centre first, so the lowest fixed band
/// ends in bit 7.
///
/// The low 16 bits of the return are the eight collected bits. The high half
/// is what the last doubling of the accumulator carried out of 16 bits, which
/// for eight bits is always zero.
///
/// Reference routine: `0x10312620`.
pub(crate) fn map_voicing_bits(bits: i16, nbands: i32, l: i16) -> u32 {
    let mut acc: u32 = 0;
    let mut ctr: i32 = 7;
    let mut limit: i32 = 7;
    let mut centre: i32 = 0x0c00_0000;
    let mut doubled: i32;
    let mut last: u16;

    loop {
        let u = (high16(centre) as i32)
            .wrapping_mul(l as i32)
            .wrapping_sub(0xece6)
            .wrapping_mul(0x10);

        let mut idx: i32 = if u < 0 {
            0
        } else {
            // `u` is non-negative here.
            let e = norm_scan_or_zero(u) as u16 as u32;
            let m = high16(((u as u32) << (e & 0x1f)) as i32) as i32;
            let sh = ((0xfu32.wrapping_sub(e) & 0xffff) as i32).wrapping_sub(0x13);
            shift32(m.wrapping_mul(0xb86c), sh as i16)
        };

        idx = nbands.wrapping_sub(idx >> 16).wrapping_sub(1);
        if (idx as i16 as i32) < limit {
            idx = ctr;
        }
        ctr -= 1;
        centre = centre.wrapping_add(0x1000_0000);
        doubled = (acc as i32).wrapping_mul(2);
        limit -= 1;
        last = ((((bits as i32) >> (idx as u32 & 0x1f)) & 1) as u16) | (doubled as u16);
        acc = last as u32;

        if (ctr as u16) >= 0x8000 {
            break;
        }
    }
    ((high16(doubled) as u16 as u32) << 16) | last as u32
}

/// Derive a parameter block's pulse offset (word 7) from its voicing pattern
/// and the block before it.
///
/// `mask_a` is this block's pattern, `a` and `mask_b` the preceding block's
/// offset word and pattern, and `b` the half-frame length in samples.
/// `0xaaaaaaaa` selects the high bit of every dibit: the pulsed bands, which
/// the voiced synthesiser renders as a single pulse per half-frame at
/// `word 7 / 256 + n - 16` samples. With no such band in `mask_a` the result
/// is zero. If `a` is positive and `mask_b` also has such a band the result
/// is `a - 256*b`: the preceding offset moved back one half-frame. Otherwise
/// it is the sign-extended low byte of `b` times 128, the middle of the
/// half-frame. All three results are truncated to 16 bits.
///
/// Reference routine: `0x10313e60`.
#[inline(never)]
pub(crate) fn voiced_offset(out: &mut i16, mask_a: u32, a: i16, mask_b: u32, b: i16) {
    if mask_a & 0xaaaa_aaaa == 0 {
        *out = 0;
        return;
    }
    if a > 0 && (mask_b & 0xaaaa_aaaa) != 0 {
        *out = a.wrapping_sub(b.wrapping_mul(256));
        return;
    }
    *out = (b as i8 as i16).wrapping_mul(128);
}

/// Look up a pre-baked voicing pattern and expand it into two pattern words.
///
/// For `mode == 1` (a speech frame) the index `(idx << (7 - sh)) as i16`
/// selects a 32-bit pattern from `table` (the table at `0x10381720`), which
/// [`expand_dibits`] then spreads over `out0` (from its low half) and `out1`
/// (from its high half). Any other mode clears both outputs. The AMBE
/// decoder passes the first half-frame's pattern word as `out0`, the second's
/// as `out1`, and the width of the index field as `sh`.
///
/// The shift count is a full 32-bit `7 - sh` masked to five bits, as an x86
/// shift does, and the shift itself is 16-bit, so a count of 16 or more
/// yields index 0.
///
/// Reference routine: `0x103125d0`.
pub(crate) fn voicing_from_table(
    mode: i16,
    out0: &mut u32,
    out1: &mut u32,
    idx: i16,
    sh: i32,
    table: &[u32],
) {
    if mode == 1 {
        let c = (7i32.wrapping_sub(sh)) as u32 & 0x1f;
        let i = (((idx as u16 as u32) << c) as u16) as i16;
        expand_dibits(out0, out1, table[i as usize]);
    } else {
        *out1 = 0;
        *out0 = 0;
    }
}

/// Build the per-harmonic voicing tag vector for a parameter block: 0
/// unvoiced, 1 voiced, 2 pulsed.
///
/// `cfg` is the parameter block viewed as `i16`; `dst` is its 56-word tag
/// array. (The reference reaches the array through a pointer stored at byte
/// offset `0x80` of the block; here it is a separate argument.)
///
/// | `cfg[0]` | action |
/// |---|---|
/// | 1 | expand the packed dibit pattern at `cfg[4..6]` with [`voicing_expand`] |
/// | 2 | all-unvoiced |
/// | 3 | a tone: all-unvoiced, then one or two harmonics tagged voiced |
///
/// In class 3 the tone code `cfg[1]`, classified by [`frame_size_class`],
/// decides how `cfg[3]` is read: class 0 (a single tone) uses it as one
/// harmonic index, classes 1–3 (dual tones) as a packed pair of byte indices
/// (`cfg[3] >> 8` and `cfg[3] & 0xff`). Class 4 sets nothing. Any other
/// `cfg[0]` leaves `dst` untouched.
///
/// Reference routine: `0x1030cc90`.
pub(crate) fn voicing_setup(cfg: &[i16], dst: &mut [i16]) {
    match cfg[0] {
        1 => {
            let mask = (cfg[4] as u16 as u32) | ((cfg[5] as u16 as u32) << 16);
            voicing_expand(dst, mask as i32, cfg[6], cfg[2]);
        }
        2 => {
            fill16(dst, 0, 0x38);
        }
        3 => {
            fill16(dst, 0, 0x38);
            let class = frame_size_class(cfg[1]) as i32;
            if class == 0 {
                dst[cfg[3] as usize] = 1;
            } else if ((class - 1) as u32) < 3 {
                let u = cfg[3] as u16;
                dst[(u >> 8) as usize] = 1;
                dst[(u & 0xff) as usize] = 1;
            }
        }
        _ => {}
    }
}

/// Expand a packed voicing decision word into one tag per harmonic.
///
/// `mask` holds sixteen 2-bit band decisions (LSB = band 0). `step` is the
/// fundamental; the band index is the high half of an accumulator that
/// advances by `step * 4` per harmonic, clamped to 15, which makes each band
/// 250 Hz wide. Each harmonic ORs its band's dibit with the next band's, and
/// a resulting 3 is folded back to 1, so `dst[..n]` holds 0 (unvoiced), 1
/// (voiced) or 2 (pulsed). Entries from `n` up to 56 are zeroed.
///
/// `step` must be non-negative: a negative accumulator would index the band
/// table backwards, which the reference does not guard.
///
/// Reference routine: `0x103177d0`.
fn voicing_expand(dst: &mut [i16], mask: i32, step: i16, n: i16) {
    let mut bands = [0i16; 16];
    let mut m = mask;
    for b in bands.iter_mut() {
        *b = (m as u16 & 3) as i16;
        m >>= 2;
    }

    let inc = ((step as i32) << 6) >> 4;
    if n > 0 {
        let mut acc = inc;
        for slot in &mut dst[..n as usize] {
            let mut lo = (acc >> 16) as i16;
            if lo > 0xf {
                lo = 0xf;
            }
            let mut hi = lo.wrapping_add(1);
            let mut v = bands[lo as usize];
            if hi > 0xf {
                hi = 0xf;
            }
            v |= bands[hi as usize];
            if v > 2 {
                v = 1;
            }
            *slot = v;
            acc = acc.wrapping_add(inc);
        }
    }
    if n < 0x38 {
        dst[n.max(0) as usize..0x38].fill(0);
    }
}
