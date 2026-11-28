//! Signalling tones on the decode side: tone-frame payloads, detecting a tone
//! in decoded speech parameters, and the synthesiser's fix-ups of a tone
//! block.
//!
//! A tone code is word 1 of a parameter block (`0xff` when the block is not a
//! tone). Codes `5..=0x7a` are single tones at `code · 31.25 Hz`; codes
//! `0x80..=0xa3` are dual tones whose two harmonic slots come from a table.

use crate::engine::bfp::{div32, div32_half, div_norm, sqrt_to_exp, sum_norm};
use crate::engine::bitpack::read_field;
use crate::engine::fixed::{
    high16, norm_bsr_or_zero, popcount_low, read_i32, shift32, shift32_wide, up16,
};
use crate::engine::math::pow2_vector;
use crate::engine::params::{
    band_count_for_mode, copy_params_spectrum, frame_size_class, pitch_config_init,
};
use crate::engine::vector::fill16;

/// Decode a tone (signalling) frame from the payload bits and build the
/// synthetic spectrum it describes.
///
/// The frame is read as it arrives, in channel order (the AMBE decoder does
/// not de-interleave a tone frame):
///
/// | field | bits | use |
/// |---|---|---|
/// | — | 6 | discarded (read only to advance the cursor) |
/// | amplitude, high part | 6 | |
/// | tone code | 8 × `n` | the same 8-bit code repeated `n` times |
/// | amplitude, low bit | 1 | |
///
/// with `n = (alloc[2] - 13) >> 3` derived from the frame's payload length, so
/// the tone code occupies whatever whole bytes are left after the 13 bits of
/// amplitude and header: four copies in a 49-bit frame. The repeats are only
/// an integrity check: copy 0 is taken as the value, and the frame is rejected
/// if the **high nibble** of copy 1 differs from copy 0 at all, or if the
/// total Hamming distance from copy 0 over all later copies reaches 6. A
/// rejected frame passes `-1` as the tone code, which [`pitch_config_init`]
/// refuses.
///
/// The 7-bit amplitude `v` becomes the level
/// `((2·v - 17) · 0x78f2 · 256) >> 16` — about 242 per code, i.e. 0.118 as a
/// Q11 base-2 log magnitude — and is used for both peaks of a dual tone.
///
/// On success (`pitch_config_init` returning 0) the freshly built block is
/// also copied into `synth`, the first half-frame's block, by
/// [`copy_params_spectrum`], so both half-frames play the same spectrum.
/// Returns the `pitch_config_init` status: 0 accepted, 4 rejected.
///
/// `bits`/`pos` are the payload and its bit cursor, `alloc` the bit-allocation
/// descriptor, and `tbl` the constant blob based at `0x1037f978`.
///
/// Domain: `n <= 8` — the repeats land in an eight-word buffer — i.e.
/// `alloc[2] <= 84`.
///
/// Reference routine: `0x10310330`.
pub(crate) fn decode_tone_frame(
    cfg: &mut [i16],
    synth: &mut [i16],
    bits: &[i16],
    pos: &mut i32,
    alloc: &[i16],
    tbl: &[i16],
) -> i16 {
    read_field(bits, pos, 6);
    let amp_hi = read_field(bits, pos, 6) as i16;
    // `add ax,ax`: the doubled field is kept as a 16-bit quantity.
    let amp2 = amp_hi.wrapping_mul(2);

    let mut rep = [0i16; 8];
    fill16(&mut rep, 0, 8);

    let n = (((alloc[2] as i32) - 0xd) >> 3) as i16;
    if n > 0 {
        for slot in rep.iter_mut().take(n as u16 as usize) {
            *slot = read_field(bits, pos, 8) as i16;
        }
    }

    let mut tone = rep[0];
    let mut errs: i16 = 0;
    if n > 1 {
        for k in 1..(n as u16 as usize) {
            let d = (rep[k] as i32) ^ (rep[0] as i32);
            errs = errs.wrapping_add(popcount_low(d as u32, 8) as i16);
        }
    }
    if ((rep[1] as u8) ^ (rep[0] as u8)) & 0xf0 != 0 || errs >= 6 {
        tone = -1;
    }

    let lsb = read_field(bits, pos, 1) as i16;
    let v = (lsb as i32) | (amp2 as i32);
    let r = ((v << 17).wrapping_sub(0x0010_0001) >> 16) as i16;
    let level = (((r as i32).wrapping_mul(0x0078_f200)) >> 16) as i16;

    let st = pitch_config_init(cfg, tone, level, level, 0, tbl) as u16 as i16;
    if st == 0 {
        copy_params_spectrum(synth, cfg);
    }
    st
}

/// Decide whether the IMBE frame just decoded is a signalling tone, and if so
/// which one.
///
/// The log-domain envelope in `p[8..8+L]` is exponentiated to linear magnitudes
/// by [`pow2_vector`] into a 56-word scratch sharing one block exponent, and
/// [`sum_norm`] gives the normalised total. The loudest harmonic is found
/// with a strict `>` scan, so ties keep the *first* index.
///
/// The decision has two arms.
///
/// **Single-tone arm** — taken when the peak harmonic's voicing dibit
/// ([`voiced_dibit`]) equals 1 and the peak lies at index ≤ 10. The
/// peak-to-total threshold is `0x7fdf` (Q15 0.99899) for a peak at index 0;
/// otherwise `0x7eb8` (0.98999), or `0x7f5c` (0.99500) when the peak is at
/// index 1 and the single-tone slot of `prev_code` is also 1. The
/// arm proceeds only if `thresh · total < peak`; if not, the dual-tone arm is
/// tried. The codeword search [`nearest_codeword`] then runs first over
/// `prev_code` alone (when that is below `0x80`) and then over the codes
/// whose slot is the peak index `k` — `floor(12.8·k) + 1 ..= floor(12.8·(k+1))`,
/// `0xccc00` being 12.8 in Q16. The window is instead the fixed `0x14..=0x16`
/// when the peak index is 1, `prev_code` is one of those three, and either of
/// the two older history words differs from the newest; that case also
/// accepts any match within distance 16. Otherwise a Hamming distance of ≤ 1,
/// or 2 with the code unchanged from the previous frame, is required.
/// Whatever the search decides, the function returns without trying the
/// dual-tone arm.
///
/// **Dual-tone arm** — the search runs over the whole dual-tone code range
/// `0x80..=0xa3` (again trying `prev_code` first) and needs the same distance
/// of ≤ 1, or 2 with the code unchanged. The winner's two harmonic legs (each
/// counted only if its voicing dibit is 1) are summed, block-normalised,
/// scaled by *L* and compared against the total times `min(sel, 0.9·L)`,
/// where `sel` is 12.5, 13.5 or 30 (`0x3200`, `0x3600`, `0x7800` in Q10) for
/// codes below `0x90`, below `0xa0`, and the rest. The comparison is done at
/// whichever side has the smaller exponent, which is why it appears twice
/// with the shift on opposite operands.
///
/// On acceptance `p[0]` becomes 3 (tone frame), `p[1]` the code, and `p[3]`
/// either the single harmonic index or the packed pair
/// `slot(b = 0) << 8 | slot(b = 1)` of [`band_count_for_mode`]. `p[1]` is
/// pre-set to `0xff` (no tone) on every call.
///
/// `prev_code` is the previous frame's tone code. `hist` is the caller's
/// three-word status history: `hist[2]` is this frame's status word — the
/// pitch code in the high byte, the voicing field narrowed to a byte in the
/// low — which is the pattern the codeword search matches, and `hist[0..2]`
/// are the two frames before it. `cos_tbl` is the blob
/// [`band_count_for_mode`] reads and `codewords` the table
/// [`nearest_codeword`] searches.
///
/// Domain: `1 <= p[2] <= 56`. To match the reference `p[2]` must also exceed
/// both harmonic legs the tone table can name (24 is enough), because the
/// reference leaves the scratch beyond `p[2]` uninitialised; here it is zero.
///
/// Coverage notes — the whole function is bit-exact against the reference,
/// but four details are transcribed rather than *distinguished* by any input
/// found:
///
/// * `0xe666` (the `0.9·L` cap on the accept floor). The cap does bind — in
///   roughly 420 000 of the swept evaluations — but replacing it with `0xe000`
///   changes no decision anywhere in that sweep: the accept margin in the
///   capped regime is never within 3 % of zero.
/// * the `+0xf` / `+5` exponent bias that picks between the two comparison
///   forms, and branch B's `+10` shift bias. Branch B is evaluated often but
///   never yields an accept — algebraically it is branch A with the shift moved
///   to the other operand, and its operands cannot reach the crossing.
/// * the argmax tie-break (`<`, first index wins). A tie at the maximum forces
///   the residual energy to at least equal the peak, which cannot satisfy a
///   99 %-of-total threshold, so the chosen index never reaches an output.
/// * `dist > 0x10` as the give-up distance. `dist` is a ten-bit popcount or the
///   `0x7fff` no-match seed, so any threshold in `10 ..= 0x7ffe` behaves the
///   same.
///
/// Reference routine: `0x103165e0`.
pub(crate) fn detect_tone_frame(
    p: &mut [i16],
    prev_code: i16,
    hist: &[i16],
    cos_tbl: &[i16],
    codewords: &[u16],
) {
    p[1] = 0xff;

    let n = p[2] as u16;
    let mut lin = [0i16; 56];
    let mut blk_exp: i16 = 0;
    pow2_vector(&mut lin, &mut blk_exp, &p[8..], n);

    let mut mean: i16 = 0;
    let sum_exp = (sum_norm(&mut mean, &lin, blk_exp as i32, n) as u16) as i32;
    let blk = blk_exp as i32;

    let mut peak = lin[0];
    let mut peak_i: i16 = 0;
    let mut i: i16 = 1;
    while i < n as i16 {
        if peak < lin[i as usize] {
            peak = lin[i as usize];
            peak_i = i;
        }
        i += 1;
    }

    if voiced_dibit(p, peak_i) == 1 && peak_i <= 10 {
        let thresh: i16 = if peak_i <= 0 {
            0x7fdf
        } else {
            let mut t = 0x7eb8;
            if peak_i <= 1 && peak_i == band_count_for_mode(0, prev_code, 0, cos_tbl) as i16 {
                t = 0x7f5c;
            }
            t
        };

        let scaled = shift32((peak as i32) << 16, blk.wrapping_sub(sum_exp) as i16);
        let cmp = (thresh as i32)
            .wrapping_mul(mean as i32)
            .wrapping_mul(2)
            .wrapping_sub(scaled);
        if cmp < 0 {
            // A tone: pick the code window and search it.
            let mut forced = 0i16;
            let lo;
            let hi;
            let mut matched = false;
            if peak_i == 1 && (prev_code as u16).wrapping_sub(0x14) < 3 {
                let d = hist[2];
                let mut k: i16 = 0;
                while k < 2 {
                    if hist[k as usize] != d {
                        matched = true;
                        break;
                    }
                    k += 1;
                }
            }
            if matched {
                forced = 1;
                lo = 0x14i32;
                hi = 0x16i32;
            } else {
                let c = (peak_i as i32).wrapping_mul(0xccc00);
                lo = ((c >> 16).wrapping_add(1)) as u16 as i32;
                hi = (c.wrapping_add(0xccc00) >> 16) as u16 as i32;
            }

            let mut dist: i16 = 0x7fff;
            let mut code = lo as i16;
            if (prev_code as u16) < 0x80 {
                nearest_codeword(
                    hist[2] as u16,
                    &mut dist,
                    &mut code,
                    prev_code,
                    prev_code,
                    codewords,
                );
            }
            nearest_codeword(
                hist[2] as u16,
                &mut dist,
                &mut code,
                lo as i16,
                hi as i16,
                codewords,
            );

            let accept = if dist <= 1 || (dist <= 2 && code == prev_code) {
                true
            } else if dist > 0x10 {
                return;
            } else {
                forced != 0
            };
            if accept {
                p[1] = code;
                p[0] = 3;
                p[3] = band_count_for_mode(0, code, 0, cos_tbl) as u16 as i16;
            }
            return;
        }
    }

    // Dual-tone arm.
    let mut dist: i16 = 0x7fff;
    let mut code: i16 = 0x80;
    if (0x80..=0xa3).contains(&prev_code) {
        nearest_codeword(
            hist[2] as u16,
            &mut dist,
            &mut code,
            prev_code,
            prev_code,
            codewords,
        );
    }
    nearest_codeword(hist[2] as u16, &mut dist, &mut code, 0x80, 0xa3, codewords);

    if dist > 1 && (dist > 2 || code != prev_code) {
        return;
    }

    let leg_a = band_count_for_mode(1, code, 0, cos_tbl) as u16 as i16;
    let e_a = if voiced_dibit(p, leg_a) == 1 {
        ((lin[leg_a as usize] as i32) << 16) >> 1
    } else {
        0
    };
    let leg_b = band_count_for_mode(1, code, 1, cos_tbl) as u16 as i16;
    let e_b = if voiced_dibit(p, leg_b) == 1 {
        ((lin[leg_b as usize] as i32) << 16) >> 1
    } else {
        0
    };

    let energy = e_a.wrapping_add(e_b);
    let norm = norm_bsr_or_zero(energy) as u16 as i32;
    let e_exp = blk.wrapping_sub(norm).wrapping_add(1) as u16 as i32;
    let mant = (((energy as u32) << (norm as u32 & 0x1f)) as i32 >> 16) as i16;

    let sel: i16 = if code < 0x90 {
        0x3200
    } else if code < 0xa0 {
        0x3600
    } else {
        0x7800
    };
    let mut lim = ((sel as i32) << 16) >> 10;
    let cap = (p[2] as i32).wrapping_mul(0xe666);
    if lim > cap {
        lim = cap;
    }
    let floor = high16(lim.wrapping_shl(10));

    let below = if (e_exp as i16 as i32).wrapping_add(0xf) > (sum_exp as i16 as i32).wrapping_add(5)
    {
        let d = (floor as i32).wrapping_mul(mean as i32).wrapping_mul(2);
        let cnt = sum_exp.wrapping_sub(e_exp).wrapping_sub(10) as i16;
        let a = (mant as i32).wrapping_mul(p[2] as i32).wrapping_mul(2);
        a.wrapping_sub(shift32(d, cnt)) < 0
    } else {
        let a = (mant as i32).wrapping_mul(p[2] as i32).wrapping_mul(2);
        let cnt = e_exp.wrapping_sub(sum_exp).wrapping_add(10) as i16;
        let d = (floor as i32).wrapping_mul(mean as i32).wrapping_mul(2);
        shift32(a, cnt).wrapping_sub(d) < 0
    };

    if !below {
        p[1] = code;
        p[0] = 3;
        p[3] = (((leg_a as i32) << 8) | (leg_b as u16 as i32)) as i16;
    }
}

/// The voicing dibit of harmonic `k`, as [`detect_tone_frame`] extracts it:
/// the 32-bit voicing word at `p[4..6]` is shifted right by `4 · t` where
/// `t = round((k+1) · p[6] / 2^15)`, and the low two bits taken. `1` marks a
/// voiced band, the only kind the detector accepts a tone in.
///
/// The shift count is formed and tested at 32 bits, so it uses
/// [`shift32_wide`].
fn voiced_dibit(p: &[i16], k: i16) -> u8 {
    let word = read_i32(p, 4);
    let t = ((k as i32).wrapping_add(1) as i16 as i32)
        .wrapping_mul(p[6] as i32)
        .wrapping_mul(4)
        .wrapping_add(0x8000)
        >> 0x11;
    let t = t as i16 as i32;
    (shift32_wide(word, t.wrapping_mul(-4)) as u8) & 3
}

/// Nearest codeword by Hamming distance over the 10-bit table at
/// `0x10381a60`.
///
/// The table is indexed by tone code. Scans entries `from..=to`, skipping any
/// whose top six bits differ from `pattern`, and keeps the entry with the
/// fewest differing bits among the low ten. `*best` and `*best_idx` are only
/// updated on a strict improvement, so the caller seeds `*best` with the
/// incumbent distance and ties keep the earlier index. An empty range
/// (`from > to`) changes nothing.
///
/// Reference routine: `0x10315c60`.
fn nearest_codeword(
    pattern: u16,
    best: &mut i16,
    best_idx: &mut i16,
    from: i16,
    to: i16,
    table: &[u16],
) {
    if from > to {
        return;
    }
    let mut i = from;
    loop {
        let x = table[i as u16 as usize] ^ pattern;
        if (x as u32) & 0xfc00 == 0 {
            let d = popcount_low(x as u32, 10) as i16;
            if d < *best {
                *best = d;
                *best_idx = i;
            }
        }
        if i == to {
            break;
        }
        i = i.wrapping_add(1);
    }
}

/// Force a tone block's linear magnitudes to a pure tone. The synthesiser
/// applies this to a tone block on an IMBE stream.
///
/// The block's word 1 carries a *tone code*. [`frame_size_class`] classifies
/// it and [`band_count_for_mode`] is asked twice, with `b = 0` and `b = 1`,
/// for the pair of harmonic indices that carry the tone — for codes
/// `0x80..=0xa3` those come straight out of the two-word-per-code table at
/// `0x1037fdd0` (word `300 + 2·code` of `cos_tbl`), for the single-tone codes
/// they are computed arithmetically and both calls give the same index.
///
/// Every *other* harmonic magnitude in `p[8..8+L]` is attenuated by
/// `0xa3c / 2^16 = 0.04` (−28 dB), leaving only the tone pair. For the
/// dual-tone codes `0x80..=0x9f` the two survivors are then both replaced by
/// their RMS, `sqrt((a² + b²) / 2)` (via [`sqrt_to_exp`], exponent 8 → 4),
/// so the two legs come out equal.
///
/// Finally, for the three single-tone codes `0x14..=0x16` the fundamental in
/// word 6 is re-derived as `(code · 2^20) / ((p[3]+1) · 256)` halved —
/// [`div32_half`] — which is `code · 2^11 / (p[3] + 1)`.
///
/// `p` is the parameter block: word 1 = tone code, word 2 = harmonic count
/// *L*, word 3 = the tone's harmonic index, word 6 = fundamental, words
/// `8..8+L` = harmonic magnitudes.
///
/// Domain: `(p[3] + 1) * 256` must be non-zero as an `i16` — the divide faults
/// otherwise — and the two harmonic indices must be inside `0..L`.
///
/// Reference routine: `0x1030c970`.
pub(crate) fn tone_frame_fixup(p: &mut [i16], cos_tbl: &[i16]) {
    let code = p[1];
    let class = frame_size_class(code) as i32;
    let ia = band_count_for_mode(class, code, 0, cos_tbl) as u16 as i16;
    let ib = band_count_for_mode(class, code, 1, cos_tbl) as u16 as i16;

    let n = p[2];
    let mut i: i16 = 0;
    while i < n {
        if i != ia && i != ib {
            let x = p[8 + i as usize] as i32;
            p[8 + i as usize] = (x.wrapping_mul(0xa3c) >> 16) as i16;
        }
        i += 1;
    }

    if p[1] >= 0x80 && p[1] < 0xa0 {
        let a = p[8 + ia as usize] as i32;
        let b = p[8 + ib as usize] as i32;
        let m = b.wrapping_mul(b).wrapping_add(a.wrapping_mul(a));
        let v = sqrt_to_exp(m, 8, 4) as i16;
        p[8 + ib as usize] = v;
        p[8 + ia as usize] = v;
    }

    let code = p[1];
    if (0x14..=0x16).contains(&code) {
        let den = p[3].wrapping_add(1).wrapping_mul(0x100);
        p[6] = div32_half((code as i32) << 0x14, den) as i16;
    }
}

/// Keep a single tone on a harmonic consistent with the block before it. The
/// synthesiser applies this to a tone block on an AMBE stream.
///
/// `params` is the tone block about to be synthesised: `[1]` is its tone
/// code and `[3]` the harmonic index that carries the tone. `prev` is the
/// block synthesised before it (the hold block), of which `[0]` (class),
/// `[1]` (tone code) and `[3]` (harmonic index) are read. Nothing happens
/// unless both codes are single-tone codes ([`frame_size_class`] 0) and `prev`
/// is a tone block (class 3).
///
/// If the previous index is within one of ours *and* our code is below
/// `(idx + 1) · 16`, the previous index is adopted as it is. Otherwise it is
/// rescaled by the ratio of the two codes,
/// `idx' = (idx + 1)·params[1] / prev[1]` rounded to nearest, and then walked
/// **up** until `idx' · 16` exceeds `params[1]`; the value one below that is
/// adopted. The rescale is [`div32`] and its `prev[1] / 2` rounding bias
/// truncates toward zero. The `· 16` tests keep the fundamental
/// [`select_harmonic`] derives, `code · 2^11 / (index + 1)`, below `0x8000`.
///
/// `tags` is the block's per-harmonic voicing tag vector, which
/// [`select_harmonic`] updates (the reference reaches it through the pointer
/// at `+0x80` of the block).
///
/// Domain: the adopted index must land inside the 56-entry harmonic arrays;
/// nothing checks it.
///
/// Reference routine: `0x1030ca70`.
pub(crate) fn retune_tone_from_prev(params: &mut [i16], tags: &mut [i16], prev: &[i16]) {
    if frame_size_class(params[1]) != 0 {
        return;
    }
    if prev[0] != 3 {
        return;
    }
    if frame_size_class(prev[1]) != 0 {
        return;
    }

    let idx = prev[3];
    let d = params[3].wrapping_sub(idx);
    let d = if d < 0 { d.wrapping_neg() } else { d };
    if d <= 1 && (params[1] as i32) < ((idx as i32) + 1) * 0x10 {
        select_harmonic(params, tags, idx);
        return;
    }

    let num = ((idx as i32) + 1)
        .wrapping_mul(params[1] as i32)
        .wrapping_add((prev[1] as i32) / 2);
    let mut e = div32(num, prev[1]) as u16 as u32;
    while ((e as u16 as i16) as i32) * 0x10 <= params[1] as i32 {
        e = e.wrapping_add(1);
    }
    select_harmonic(params, tags, e.wrapping_sub(1) as u16 as i16);
}

/// Move a single tone to harmonic `idx` and recompute the fundamental and
/// harmonic count to suit.
///
/// `params` is the tone's parameter block (word indices): `[1]` the tone
/// code, `[2]` the harmonic count *L*, `[3]` the harmonic index carrying the
/// tone, `[6]` the fundamental, `[8..]` the magnitudes. `tags` is its
/// per-harmonic voicing tag vector.
///
/// The magnitude at the old index is moved to `idx` (the old slot is
/// zeroed), the old tag is cleared and the new one set to 1, then
/// `w0 = code · 2^11 / (idx + 1)` is evaluated in block floating point and
/// truncated, so that harmonic `idx + 1` of the new fundamental is still the
/// tone's frequency. *L* is raised to at least `idx + 1` and clamped to the
/// codec's range `[9, 56]`.
///
/// Domain: `0 <= idx < 56` and `0 <= params[3] < 56`; both arrays are indexed
/// unguarded, and `idx == -1` would fault in the divide. `code` must be below
/// `16·(idx + 1)` for `w0` to fit 16 bits.
///
/// Reference routine: `0x1030d490`.
fn select_harmonic(params: &mut [i16], tags: &mut [i16], idx: i16) {
    let old = params[3] as usize;
    let held = params[8 + old];
    params[8 + old] = 0;
    tags[old] = 0;
    params[3] = idx;
    params[8 + idx as usize] = held;
    tags[params[3] as usize] = 1;

    let num = up16(params[1]);
    let n1 = norm_bsr_or_zero(num) as u16;
    let den = up16(params[3].wrapping_add(1));
    let n2 = norm_bsr_or_zero(den) as u16;

    let mut e: i16 = 0;
    let m = div_norm(
        num.wrapping_shl(n1 as u32 & 0x1f),
        (0xf - n1 as i32) as i16,
        high16(den.wrapping_shl(n2 as u32 & 0x1f)),
        (0x17 - n2 as i32) as i16,
        &mut e,
    );
    e = e.wrapping_add(4);
    params[6] = high16(shift32(up16(m), e));

    if params[2] <= params[3] {
        params[2] = params[3].wrapping_add(1);
    }
    params[2] = params[2].clamp(9, 0x38);
}
