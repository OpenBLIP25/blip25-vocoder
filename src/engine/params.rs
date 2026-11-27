//! The frame parameter block both directions share: its layout, the helpers
//! that copy it, and the small rate- and pitch-dependent derivations
//! (frame-size class, band and harmonic counts, fundamental, band
//! configuration) that the encoder and the decoder must agree on.

use crate::engine::bfp::{div32, div32_half, div_norm, scale_ceil16};
use crate::engine::fixed::{high16, norm_scan, read_i32, shift32, shl16, up16};
use crate::engine::math::db_to_gain;
use crate::engine::tables;
use crate::engine::vector::{copy16, fill16};

/// Frame class (1 = speech, 2 = silence, 3 = tone).
pub(crate) const P_CLASS: usize = 0;

/// Repeat tag; `0xff` means "this frame carried a new spectrum".
pub(crate) const P_TAG: usize = 1;

/// Harmonic count *L*.
pub(crate) const P_L: usize = 2;

/// Packed per-band voicing dibits, 32 bits over words 4 and 5.
pub(crate) const P_VOICE: usize = 4;

/// Fundamental `w0`.
pub(crate) const P_W0: usize = 6;

/// Pitch-refinement / level word.
pub(crate) const P_OFFS: usize = 7;

/// A parameter block is 0x44 words; the reference's scratch copy is the
/// 0x88-byte stack local `local_88`, and `fill16(local_88, 0, 0x44)` zeroes
/// exactly that.
pub(crate) const PARAM_WORDS: usize = 0x44;

/// The voicing-tag vector a parameter block points at.
pub(crate) const TAG_WORDS: usize = 0x38;

/// Copy an MBE parameter block (voiced case) or clear it.
///
/// When `src[0] == 1` the header words, harmonic count `src[2]`, the first
/// `src[2]` harmonic amplitudes, and a tail padded up to 0x38 with the last
/// amplitude are all copied; `mask` lands in `dst[0x45]`. Otherwise the block is
/// cleared. `dst`/`src` must be ≥0x46 words.
///
/// Reference routine: `0x10311a20`.
pub(crate) fn copy_params_padded(dst: &mut [i16], src: &[i16], mask: i16) {
    dst[0] = src[0];
    dst[1] = src[1];
    dst[3] = src[3];
    if src[0] == 1 {
        dst[2] = src[2];
        dst[6] = src[6];
        dst[4] = src[4];
        dst[5] = src[5];
        dst[0x45] = mask;
        dst[7] = src[7];
        let cnt = src[2];
        if cnt > 0 {
            dst[8..(cnt as usize + 8)].copy_from_slice(&src[8..(cnt as usize + 8)]);
        }
        let harmonics = src[2] as u16;
        if (harmonics as i16) < 0x38 {
            let fillval = src[src[2] as usize + 7];
            let count = 0x38u32.wrapping_sub(harmonics as u32) & 0xffff;
            let mut j = harmonics as usize + 8;
            for _ in 0..count {
                dst[j] = fillval;
                j += 1;
            }
        }
        dst[0x43] = 0;
    } else {
        dst[4] = 0;
        dst[5] = 0;
        dst[0x45] = 0;
        dst[7] = 0;
        dst[0x43] = 0;
    }
}

/// Copy a decoder parameter block, resetting the phase
/// accumulator.
///
/// The block is 0x43 words: a header of eight words, a 0x38-word harmonic
/// vector at word 8, and a tail. Words 0x40/0x41 (a 32-bit running phase or
/// sample counter) are cleared rather than copied; word 0x42 is copied.
/// Used when a frame's parameters are promoted to "previous frame" state.
///
/// Reference routine: `0x1030c8b0`.
pub(crate) fn copy_params_reset_phase(dst: &mut [i16], src: &[i16]) {
    // The tail words 0x40..=0x42 are disjoint from the 0..0x40 that
    // `copy_params_spectrum` writes, so the order of the two halves is free.
    dst[0x40] = 0;
    dst[0x41] = 0;
    dst[0x42] = src[0x42];
    copy_params_spectrum(dst, src);
}

/// Copy a decoder parameter block: the eight-word header plus
/// the 0x38-word harmonic vector at word 8.
///
/// Same shape as [`copy_params_reset_phase`] without the phase reset or the
/// word-0x42 tail, i.e. only the 0x40 words that describe the spectrum.
///
/// Reference routine: `0x1031f990`.
#[inline(never)]
pub(crate) fn copy_params_spectrum(dst: &mut [i16], src: &[i16]) {
    dst[..4].copy_from_slice(&src[..4]);
    dst[4] = src[4];
    dst[5] = src[5];
    dst[6] = src[6];
    dst[7] = src[7];
    copy16(&mut dst[8..], &src[8..], 0x38);
}

/// Classify a channel-unit length into one of five frame
/// classes.
///
/// The comparisons are unsigned-after-bias, so exactly these windows map:
/// `5..=0x7a` → 0, `0x80..=0x8f` → 1, `0x90..=0x9f` → 2, `0xa0..=0xa3` → 3,
/// everything else → 4. Returned in `al`; Ghidra types it `char`.
///
/// Reference routine: `0x1030cdb0`.
#[inline(never)]
pub(crate) fn frame_size_class(x: i16) -> i8 {
    let u = x as u16;
    if u.wrapping_sub(5) < 0x76 {
        return 0;
    }
    if u.wrapping_sub(0x80) < 0x10 {
        return 1;
    }
    if u.wrapping_sub(0x90) < 0x10 {
        return 2;
    }
    3 + (u.wrapping_sub(0xa0) > 3) as i8
}

/// Harmonic/band count for a frame, by mode.
///
/// Mode 0 computes it arithmetically: `ceil(a · 0xa000 · 2^-19) - 1`, floored
/// at 0 (`0xa000 · 2^-19 = 1/12.8`, i.e. the 8 kHz half-band divided by the
/// fundamental). Modes 1..3 instead read a table — which turns out to be the
/// shared cosine table at `0x1037f978` indexed from word 300 — at `b + 2·a`,
/// minus one. Any other mode returns 0.
///
/// `cos_tbl` is the 512-word table at `0x1037f978`.
///
/// Reference routine: `0x1030cd50`.
pub(crate) fn band_count_for_mode(mode: i32, a: i16, b: i16, cos_tbl: &[i16]) -> u32 {
    if mode == 0 {
        let r = scale_ceil16((a as i32).wrapping_mul(0xa000), 0xc).wrapping_sub(0x10000);
        if r < 0 {
            return 0;
        }
        return (r >> 16) as u16 as u32;
    }
    if (mode as u32).wrapping_sub(1) < 3 {
        let idx = 300 + b as i32 + (a as i32) * 2;
        return cos_tbl[idx as usize].wrapping_sub(1) as u16 as u32;
    }
    0
}

/// `(n + 2) / 3`, capped at 12.
///
/// The number of 3-bit groups a field of `n` bits occupies, limited to the
/// twelve the frame layout provides.
///
/// Reference routine: `0x10312480`.
#[inline(never)]
pub(crate) fn triads_capped(n: i16) -> i16 {
    let q = div32(n as i32 + 2, 3) as i16;
    if q > 0xc {
        0xc
    } else {
        q
    }
}

/// Harmonic count `L` from the fundamental.
///
/// `L = floor(242588 / w0)` with a correction: if the reconstructed
/// `(2L+1) * w0` exceeds `0x80000` the count is recomputed as
/// `floor(0x80000 / w0 / 2)` (via `((q << 16) - 1) >> 17`), which is the
/// "no harmonic past 3.8 kHz" rule. Clamped to the codec's range 9..=56.
///
/// `w0` must be non-zero — the division faults otherwise.
///
/// Reference routine: `0x10310f10`.
pub(crate) fn harmonic_count(w0: i16) -> i16 {
    let mut l = div32(0x3b39c, w0) as i16;
    if (l.wrapping_mul(2).wrapping_add(1) as i32) * (w0 as i32) > 0x7ffff {
        let q = div32(0x80000, w0) as i16;
        l = (((q as i32).wrapping_mul(0x10000).wrapping_sub(1)) >> 17) as i16;
    }
    if l > 0x38 {
        return 0x38;
    }
    if l < 9 {
        return 9;
    }
    l
}

/// Turn a log-domain pitch into the fundamental `w0` and the
/// harmonic count `L`.
///
/// `log_pitch` is a Q12 base-2 logarithm. The value is first range-reduced into
/// `[-1, 0)` by adding whole units of `0x1000`, which also fixes the final
/// shift count; the fractional part is then run through a quartic Horner
/// polynomial with the Q12 coefficients `0x13b, 0x71b, 0x1ec0, 0x58b9` and
/// biased by `-0x8000`, i.e. a `2^x` evaluation. The 16-bit result is shifted
/// right by `units - 4`.
///
/// **The shift is a 16-bit `sar` and its count is masked to 5 bits** (SPEC
/// §4.2): for a `log_pitch` at or above `-0x1000` no reduction happens, the
/// count is `0xfc & 0x1f = 28`, and the result collapses to a full sign fill —
/// so the whole high-pitch region simply lands on the lower clamp.
///
/// `w0` is clamped to `[0x1079, 0x6bca]`, the upper limit only when
/// `allow_high == 0`; those two limits are exactly the ends of the codec's
/// `L = 9 … 56` range. `L` is then [`harmonic_count`] of it.
///
/// Reference routine: `0x10310e60`.
pub(crate) fn fundamental_from_log2(
    w0_out: &mut i16,
    l_out: &mut i16,
    log_pitch: i16,
    allow_high: i16,
) {
    let mut cl: u8 = 0xfc;
    let mut x = log_pitch;
    if log_pitch < -0x1000 {
        let units = ((0xefffu16.wrapping_sub(log_pitch as u16)) >> 12).wrapping_add(1);
        x = log_pitch.wrapping_add((units as i16).wrapping_mul(0x1000));
        cl = units.wrapping_sub(4) as u8;
    }
    let d = x as i32;
    let mut a = (d.wrapping_mul(0x13b) >> 12).wrapping_add(0x71b) as i16 as i32;
    a = (a.wrapping_mul(d) >> 12).wrapping_add(0x1ec0) as i16 as i32;
    a = (a.wrapping_mul(d) >> 12).wrapping_add(0x58b9) as i16 as i32;
    let v = (a.wrapping_mul(d) >> 12).wrapping_sub(0x8000) as i16;

    let c = (cl & 0x1f) as u32;
    let mut w0 = if c >= 16 { v >> 15 } else { v >> c };

    if w0 < 0x1079 {
        w0 = 0x1079;
    } else if w0 > 0x6bca && allow_high == 0 {
        w0 = 0x6bca;
    }
    *w0_out = w0;
    *l_out = harmonic_count(w0);
}

/// Derive the pitch-search step and the harmonic-count limit
/// from a pitch period.
///
/// `word 6` gets `0x800000 / (4 * period + 0x9e)` halved — the fundamental in
/// the engine's Q units — and `word 2` gets `(period / 4 + 10) * 0.925`
/// clamped to the codec's harmonic range `[9, 56]`. Note `0xece8` is the
/// unsigned Q16 fraction 0.9254, not a negative Q15.
///
/// Reference routine: `0x10310f80`.
#[inline(never)]
pub(crate) fn set_pitch_params(cfg: &mut [i16], period: i16) {
    let den = period.wrapping_mul(4).wrapping_add(1).wrapping_add(0x9d);
    cfg[6] = div32_half(0x0080_0000, den) as i16;
    let l = ((period >> 2).wrapping_add(10) as i32).wrapping_mul(0xece8);
    let mut l = (l >> 16) as i16;
    if l > 0x38 {
        cfg[2] = 0x38;
        return;
    }
    if l < 9 {
        l = 9;
    }
    cfg[2] = l;
}

/// Map a frame-type code to a starting gain word.
///
/// `code` selects one of five classes: `5..=0x7a` (a normal speech frame),
/// `0x80..=0x8f`, `0x90..=0x9f`, `0xa0..=0xa3`, and everything else. The first
/// four all convert the dB level in `db` through [`db_to_gain`] and return 1;
/// classes 1..3 additionally subtract 0x800 (a fixed 6 dB pad for the
/// non-speech frame types). The last class writes 0 and returns 0, i.e.
/// "no gain available for this frame type".
///
/// Reference routine: `0x1030d3c0`.
pub(crate) fn gain_for_rate(out: &mut i16, code: u16, db: i16) -> i32 {
    let class: i16 = if code.wrapping_sub(5) < 0x76 {
        0
    } else if code.wrapping_sub(0x80) < 0x10 {
        1
    } else if code.wrapping_sub(0x90) < 0x10 {
        2
    } else {
        3 + (code.wrapping_sub(0xa0) > 3) as i16
    };
    if class != 0 {
        if (class as i32 - 1) < 3 {
            let g = db_to_gain(db) as i32;
            *out = (g.wrapping_mul(0x10000).wrapping_sub(0x07ff_0001) >> 16) as i16;
            return 1;
        }
        *out = 0;
        return 0;
    }
    *out = db_to_gain(db);
    1
}

/// The midpoint of the two band values a channel-unit length
/// selects.
///
/// Classifies `rate` with [`frame_size_class`], asks
/// [`band_count_for_mode`] for its low and high band indices, and returns the
/// mean of `arr` at those two indices. Both terms are promoted to Q31 and
/// halved before the (non-saturating) add, so the mean is exact and cannot
/// overflow; the result is returned as a full 32-bit `arr[hi]/2 + arr[lo]/2`
/// shifted back down by 16, i.e. a Q15 word sign-extended to `i32`.
///
/// `tbl` is the constant blob based at `0x1037f978` (see
/// [`pitch_config_init`]). For class 4 — an out-of-range `rate` — both indices
/// come back 0, so the answer is `arr[0]`.
///
/// Reference routine: `0x10312030`.
pub(crate) fn band_pair_mean(arr: &[i16], rate: i16, tbl: &[i16]) -> i32 {
    let cls = frame_size_class(rate) as i16 as i32;
    let i_lo = band_count_for_mode(cls, rate, 0, tbl) as u16 as i16;
    let i_hi = band_count_for_mode(cls, rate, 1, tbl) as u16 as i16;
    let a = up16(arr[i_hi as usize]) >> 1;
    let b = up16(arr[i_lo as usize]) >> 1;
    a.wrapping_add(b) >> 16
}

/// Word offsets, from the base of the constant blob at `0x1037f978`, of the two
/// small tables `pitch_config_init` reads. They sit immediately after the
/// 328-word band-count table at `0x1037fbd0` that `band_count_for_mode`
/// ([`band_count_for_mode`]) indexes, which is itself contiguous with the cosine table —
/// the whole region is one blob, and callers must pass it as one slice.
const T_STEP: usize = (0x1037_fd88 - 0x1037_f978) / 2; // 520

const T_DEV: usize = (0x1037_fe60 - 0x1037_f978) / 2; //  628

/// Build the per-channel band configuration for a channel-unit
/// length, and seed the band-level array with one or two spectral peaks.
///
/// `rate` is the same channel-unit length that [`frame_size_class`]
/// ([`frame_size_class`]) classifies: class 0 (`5..=0x7a`) is the single-peak
/// arithmetic case, classes 1..3 (`0x80..=0xa3`) are the two-peak table-driven
/// cases, and anything else is rejected with a return of 4.
///
/// The 64-word `cfg` block is laid out as
///
/// | word | meaning |
/// |---|---|
/// | 0 | version tag, always 3 |
/// | 1 | the channel-unit length as given |
/// | 2 | harmonic count, clamped to the codec's `[9, 56]` |
/// | 3 | band index (class 0) or the packed pair `hi<<8 \| lo` |
/// | 4,5 | the dword 1 |
/// | 6 | frequency step: computed by division for class 0, read from the table at `0x1037fd88` otherwise |
/// | 7 | 0 |
/// | 8.. | 56 band levels, pre-filled with the floor `-0x4fff` |
///
/// With `apply != 0` the band levels are additionally shaped: each peak is
/// written at its own index and [`spread_peak`] lays a skirt
/// falling 0x400 per band from 1.25 full-scale below it. For classes 1..3 the
/// two peak levels are first replaced by `mid ± dev`, where `mid` is the
/// (halved, saturating) mean of `lo` and `hi` and `dev` comes from the table at
/// `0x1037fe60`; the clamp window is `[-0x5000, 0x6fff]` there but
/// `[-0x5000, 0x77ff]` for class 0.
///
/// `tbl` is the constant blob based at `0x1037f978`; at least 664 words are
/// touched. Returns 0 on success, 4 for an out-of-range `rate`.
///
/// Reference routine: `0x1030ce40`.
pub(crate) fn pitch_config_init(
    cfg: &mut [i16],
    rate: i16,
    lo: i16,
    hi: i16,
    apply: i16,
    tbl: &[i16],
) -> u32 {
    let u = rate as u16;
    let cls: i16 = if u.wrapping_sub(5) < 0x76 {
        0
    } else if u.wrapping_sub(0x80) < 0x10 {
        1
    } else if u.wrapping_sub(0x90) < 0x10 {
        2
    } else if u.wrapping_sub(0xa0) < 4 {
        3
    } else {
        return 4;
    };

    cfg[0] = 3;
    cfg[4] = 1;
    cfg[5] = 0;
    cfg[7] = 0;
    fill16(&mut cfg[8..], -0x4fff, 0x38);

    let clamp_l = |v: i16, top: i16| -> i16 {
        if v > top {
            top
        } else if v < -0x5000 {
            -0x5000
        } else {
            v
        }
    };

    if cls == 0 {
        let band = band_count_for_mode(0, rate, 0, tbl) as u16 as i16;
        cfg[1] = rate;
        cfg[3] = band;

        // step = (rate << 20) / (byte-truncated (band+1) << 8), halved.
        let num = ((rate as i32) as u32).wrapping_shl(20) as i32;
        let den = high16(((band as i32 + 1) as u32).wrapping_shl(24) as i32) as i16;
        cfg[6] = div32_half(num, den) as i16;

        let l = band.wrapping_add(1);
        cfg[2] = l.clamp(9, 0x38);

        let peak = clamp_l(hi, 0x77ff);
        cfg[8 + band as usize] = peak;
        if apply != 0 {
            spread_peak(&mut cfg[8..], band, minus_1p25(peak), 0x400);
        }
        return 0;
    }

    let b_lo = band_count_for_mode(cls as i32, rate, 0, tbl) as u16 as i16;
    let b_hi = band_count_for_mode(cls as i32, rate, 1, tbl) as u16 as i16;
    cfg[1] = rate;
    let k = rate.wrapping_sub(0x80) as usize;
    cfg[3] = ((b_lo as u16 as u32) << 8).wrapping_add(b_hi as u16 as u32) as i16;
    cfg[6] = tbl[T_STEP + k];

    let l = b_hi.wrapping_add(1);
    cfg[2] = l.clamp(9, 0x38);

    let (mut v_lo, mut v_hi) = (lo, hi);
    if apply != 0 {
        // mid = (hi/2 + lo/2), saturating with the limit signed by the *lo*
        // term. Both operands are pre-halved, so the sum cannot leave `i32`
        // and this saturation is unreachable; it is kept for fidelity.
        let a = up16(hi) >> 1;
        let b = up16(lo) >> 1;
        let mid = high16(a.saturating_add(b));

        let dev = up16(tbl[T_DEV + k]);
        let mv = up16(mid);

        // mid - dev, saturating; the compiler spells the overflow test with the
        // subtrahend complemented, and the limit is signed by `mid`.
        let d = mv.wrapping_sub(dev);
        let d = if (((!dev) ^ d) & (d ^ mv)) < 0 {
            if mv < 0 {
                i32::MIN
            } else {
                i32::MAX
            }
        } else {
            d
        };
        v_lo = high16(d);
        v_hi = high16(dev.saturating_add(mv));
    }

    let p_lo = clamp_l(v_lo, 0x6fff);
    cfg[8 + b_lo as usize] = p_lo;
    if apply != 0 {
        spread_peak(&mut cfg[8..], b_lo, minus_1p25(p_lo), 0x400);
    }

    let p_hi = clamp_l(v_hi, 0x6fff);
    cfg[8 + b_hi as usize] = p_hi;
    if apply != 0 {
        spread_peak(&mut cfg[8..], b_hi, minus_1p25(p_hi), 0x400);
    }
    0
}

/// Impose a decaying skirt around a spectral peak.
///
/// Starting from `level` at the bins either side of `peak` and falling by `dec`
/// per bin outwards, each of the 56 bins is raised to the skirt if it sits
/// below it. The peak bin itself is skipped. The running level is held in Q16
/// with a saturating subtract, truncated back to 16 bits each step, and floored
/// at -0x77ff — the same floor that is applied to the incoming `level`.
///
/// Domain: `0 <= peak < 56`; the reference indexes unguarded.
///
/// Reference routine: `0x1030d1b0`.
fn spread_peak(arr: &mut [i16], peak: i16, level: i16, dec: i16) {
    const FLOOR: i16 = -0x77ff;
    let start = if level < FLOOR { FLOOR } else { level };

    let decay = |cur: i16| -> i16 {
        let d = ((cur as i32).wrapping_shl(16)).saturating_sub((dec as i32).wrapping_shl(16));
        let next = (d >> 16) as i16;
        if next < FLOOR {
            FLOOR
        } else {
            next
        }
    };

    let mut cur = start;
    let mut i = peak - 1;
    while i >= 0 {
        if arr[i as usize] < cur {
            arr[i as usize] = cur;
        }
        cur = decay(cur);
        i -= 1;
    }

    let mut cur = start;
    let first = peak.wrapping_add(1);
    if first < 0x38 {
        for i in first..0x38 {
            if arr[i as usize] < cur {
                arr[i as usize] = cur;
            }
            cur = decay(cur);
        }
    }
}

/// `x + 0xb0000000` (i.e. `x - 0x50000000`) with saturation, the "drop the
/// spreading floor 1.25 full-scale below the peak" step that `pitch_config_init`
/// performs three times. The compiler folded the constant operand out of the
/// overflow test, leaving `(r ^ x) & ~r`; that is reproduced literally.
#[inline]
fn minus_1p25(x: i16) -> i16 {
    high16(up16(x).saturating_add(-0x5000_0000))
}

/// Convert a frequency to a harmonic index and return the
/// residual frequency error.
///
/// `1/L` is formed once as `div_norm(0x41000000, 8, L)`. When `enable` is set,
/// `(w/2 + 0x20800000)` is divided by it to give a harmonic number, which is
/// clamped into `[0, min(L-1, cap)]` and stored to `*index`. The return value
/// is `(index · 2 · (1/L)) − 1/L` re-rounded to 16 bits — the offset of that
/// harmonic's centre from the queried frequency.
///
/// With `enable == 0` the stored index is left alone and only the return value
/// is recomputed from it.
///
/// `l` must be non-zero: [`div_norm`] faults on a zero divisor.
///
/// Reference routine: `0x10313540`.
fn harmonic_index(index: &mut i16, l: i16, w: i16, cap: i16, enable: i16) -> i32 {
    let lv = (l as i32) << 16;
    let n1 = if lv == 0 { 0u16 } else { norm_scan(lv) as u16 };
    let mut e1: i16 = 0;
    let recip = div_norm(
        0x4100_0000,
        8,
        (((lv as u32) << (n1 as u32 & 0x1f)) as i32 >> 16) as i16,
        (0xfi32.wrapping_sub(n1 as i32)) as i16,
        &mut e1,
    );
    let recip_u = recip as u16;

    if enable != 0 {
        let v = (((w as i32) << 16) >> 1).wrapping_add(0x2080_0000);
        let n2 = if v == 0 { 0u16 } else { norm_scan(v) as u16 };
        let mut e2: i16 = 0;
        let r = div_norm(
            ((v as u32) << (n2 as u32 & 0x1f)) as i32,
            (8i32.wrapping_sub(n2 as i32)) as i16,
            recip_u as i16,
            e1,
            &mut e2,
        );
        let sh = shift32((r as i32) << 16, e2.wrapping_sub(0xf));
        let mut d = (sh >> 16) as i16;
        if (d as i32) > (l as i32) - 1 {
            d = ((l as i32) - 1) as i16;
        } else if d < 0 {
            d = 0;
        }
        if d > cap {
            d = cap;
        } else if d < 0 {
            d = 0;
        }
        *index = d;
    }

    let base = shift32(-0x4100_0000, (-7i16).wrapping_sub(e1));
    let t = ((((*index as i32) << 17).wrapping_add(0x10000)) >> 16) as i16;
    let acc = base.wrapping_add(
        (t as i32)
            .wrapping_mul(recip_u as i16 as i32)
            .wrapping_mul(2),
    );
    shift32(acc, e1.wrapping_add(7)).wrapping_add(0x8000) >> 16
}

/// Split one joint frequency code between two voiced sub-bands.
///
/// `a` and `b` are two band descriptors, each carrying a 32-bit per-band dibit
/// map at word 4 and receiving a residual frequency error at word 7. The dibit
/// alphabet is the codec's usual one: bit 0 of a dibit marks unvoiced, bit 1
/// voiced (the all-unvoiced base pattern is `0x55555555`).
///
/// The gate rejects outright — zeroing both residuals and returning 0 — if
/// either band contains an unvoiced dibit, if `b[0] != 1` while `enable` is
/// set, or if neither band is voiced at all. Otherwise:
///
/// * only `b` voiced → the whole `2^bits` code space goes to `b`;
/// * only `a` voiced → it goes to `a`;
/// * both voiced → the code space is factored as `n × n` with
///   `n = 2^(bits/2)`, scaled by `sqrt(2) = 0x16a08 / 2^16` when `bits` is odd,
///   and `*code` is divided by `n` ([`div32`]) into a quotient and
///   remainder, each clamped to `n − 1`.
///
/// Each part is converted to a harmonic index by [`harmonic_index`]
/// ([`harmonic_index`]), whose residual lands in the corresponding word 7. With
/// `enable` set the two clamped parts are recombined into `*code`, itself
/// clamped to `[0, (0x3c << (bits − 6)) − 1]`.
///
/// Returns 1 when the split happened, 0 when the gate rejected.
///
/// Domain: `1 <= bits <= 15` — [`harmonic_index`] divides by `2^bits` truncated
/// to 16 bits, which is zero for `bits >= 16`, and [`div32`] by `n`.
///
/// Note on the decompilation: [`split_voiced_freq_code`] reuses the argument slots of
/// `param_3` and `param_7` as the scratch for the quotient and remainder
///. When `enable != 0` those slots are never initialised before
/// [`harmonic_index`] overwrites them, which is why the port can start them at
/// zero.
///
/// Reference routine: `0x103132b0`.
pub(crate) fn split_voiced_freq_code(
    code: &mut i16,
    a: &mut [i16],
    b: &mut [i16],
    freq_a: i16,
    freq_b: i16,
    bits: u32,
    enable: i32,
) -> i32 {
    let map_a = read_i32(a, 4);
    let map_b = read_i32(b, 4);
    let a_unvoiced = (map_a as u32 & 0x5555_5555) != 0;
    let b_unvoiced = (map_b as u32 & 0x5555_5555) != 0;
    let a_voiced = (map_a as u32 & 0xaaaa_aaaa) != 0;
    let b_voiced = (map_b as u32 & 0xaaaa_aaaa) != 0;
    let on = enable as i16 != 0;
    let ok = if on { b[0] == 1 } else { true };

    if a_unvoiced || b_unvoiced {
        b[7] = 0;
        a[7] = 0;
        return 0;
    }
    if !ok || (!a_voiced && !b_voiced) {
        b[7] = 0;
        a[7] = 0;
        return 0;
    }

    let cap: i16 = if on {
        (shl16(0x3c, bits.wrapping_sub(6)) as i16).wrapping_sub(1)
    } else {
        0
    };

    if !a_voiced {
        // only b carries voiced energy
        if b_voiced {
            a[7] = 0;
            let n = shl16(1, bits) as i16;
            b[7] = harmonic_index(code, n, freq_b, cap, enable as i16) as i16;
        }
        return 1;
    }
    if !b_voiced {
        b[7] = 0;
        let n = shl16(1, bits) as i16;
        a[7] = harmonic_index(code, n, freq_a, cap, enable as i16) as i16;
        return 1;
    }

    let mut n = shl16(1, (bits as i32 >> 1) as u32);
    if bits & 1 != 0 {
        n = high16((n as i16 as i32).wrapping_mul(0x16a08)) as u16;
    }
    let ni = n as i16;

    let mut q: i16 = 0;
    let mut r: i16 = 0;
    if !on {
        let quo = div32(*code as i32, ni) as i16;
        let rem = code.wrapping_sub(quo.wrapping_mul(ni));
        q = quo;
        r = rem;
        if quo as i32 > (ni as i32).wrapping_sub(1) {
            q = n.wrapping_sub(1) as i16;
        }
        // UNVERIFIED: dead in the reference. `rem` is the remainder of a
        // truncating divide by `ni`, so `|rem| < ni` always holds and this
        // clamp can never fire; no input distinguishes it. Kept because the
        // original carries it. (The matching clamp on the quotient *is*
        // reachable — `ni == 1` with a large code hits it.)
        if rem as i32 > (ni as i32).wrapping_sub(1) {
            r = n.wrapping_sub(1) as i16;
        }
    }

    a[7] = harmonic_index(&mut r, ni, freq_a, cap, enable as i16) as i16;
    b[7] = harmonic_index(&mut q, ni, freq_b, cap, enable as i16) as i16;

    if on {
        let v = r.wrapping_add(q.wrapping_mul(ni));
        *code = v;
        if cap < v {
            *code = cap;
        } else if v < 1 {
            *code = 0;
        }
    }
    1
}

/// Expand a voicing-decision codebook index into a band mask.
///
/// For `idx < 0x38` the answer is a straight table lookup of one of 56
/// pre-baked patterns. Above that, `idx - 0x38` is treated as `nbits` raw bits
/// and each bit is replicated across the eight output dibits according to the
/// allocation table at `0x10381920` (`nbits` is clamped to 8).
///
/// The return packs two halves: the high 16 bits are the freshly built pattern,
/// the low 16 a combination of it with the previous frame's pattern
/// (`prev & 0x5555`) — agreement is kept and disagreement is smeared one dibit
/// left, which is the "repeat the previous voicing decision" rule.
///
/// Domain: `nbits <= 0` or `3 <= nbits`; `1` and `2` index before the table in
/// the reference and are not reachable from the codec.
///
/// Reference routine: `0x103124b0`.
pub(crate) fn voicing_pattern(idx: i16, prev: u32, nbits: i16) -> u32 {
    if idx <= 0x37 {
        return tables::VOICING_LUT[idx as usize];
    }
    let nb = if nbits > 8 { 8 } else { nbits };
    let mut pat: u16 = 0;
    let mut s: i16 = 0;
    while s < nb {
        debug_assert!(
            nb >= 3,
            "voicing_pattern: nbits 1..2 reads before the table"
        );
        let rep = tables::BIT_ALLOC[(nb as usize - 3) * 8 + s as usize];
        if rep > 0 {
            let bit = (((idx.wrapping_sub(0x38) as i32) >> (s as u32 & 0x1f)) & 1) as u16;
            for _ in 0..rep as u16 {
                pat = (((pat as i16) >> 2) as u16) | (bit << 14);
            }
        }
        s += 1;
    }
    let x = (prev & 0x5555) ^ pat as u32;
    (x.wrapping_mul(4) & x) | (prev & 0x5555 & pat as u32) | ((pat as i16 as i32) << 16) as u32
}

/// Expand 32 packed dibits into two words of doubled dibits.
///
/// Each 2-bit symbol of `bits` is written twice into the output, so a 16-bit
/// run of dibits becomes a 32-bit word in which every symbol occupies four
/// bits. The low 16 bits of `bits` produce `out0`, the high 16 `out1`, and both
/// are emitted most-significant-symbol-first. This is how a packed voicing
/// decision is stretched to the 4-bit-per-band form the rest of the DSP uses.
///
/// Reference routine: `0x10312570`.
#[inline(never)]
pub(crate) fn expand_dibits(out0: &mut u32, out1: &mut u32, bits: u32) {
    let mut src = bits as i32;
    for w in 0..2 {
        let mut acc = 0u32;
        let mut b = 30i32;
        for _ in 0..8 {
            let d = (src & 3) as u32;
            src >>= 2;
            acc |= (d << (b & 31)) | (d << ((b - 2) & 31));
            b -= 4;
        }
        if w == 0 {
            *out0 = acc;
        } else {
            *out1 = acc;
        }
    }
}

/// Gather eight dibits from a word, reversing their order.
///
/// Takes bits `[1:0]`, `[5:4]`, `[9:8]`, … (every fourth bit-pair, low to
/// high) of `x` and packs them into a 16-bit result at positions 14, 12, 10,
/// … 0 — i.e. it reverses the eight 2-bit groups. The reference returns this in the
/// low half of `eax`; the high half is a constant `0xffff` left over from the
/// loop counter (`-2`), which is reproduced here so the full return matches.
///
/// Reference routine: `0x10317060`.
pub(crate) fn gather_dibits(mut x: i32) -> u32 {
    let mut shift: i32 = 14;
    let mut out: u16 = 0;
    for _ in 0..8 {
        let lo = (x as u16) & 3;
        x >>= 4;
        out |= lo << (shift & 0x1f);
        shift -= 2;
    }
    // eax = CONCAT22((short)((uint)iVar3 >> 16), out); iVar3 ends at -2.
    0xffff_0000u32 | out as u32
}

/// Byte table at `0x1037fea8` — two 17-entry reference sequences used by
/// [`tone_seq_track`], one per mode. Entries are the symbol codes 20/21/22
/// (the trailing zeros at 17..19 are padding between the two rows).
const TONE_SEQ: [u8; 0x25] = [
    21, 20, 20, 21, 21, 20, 20, 20, 21, 21, 22, 22, 22, 22, 22, 21, 21, 0, 0, 0, 21, 20, 20, 20,
    20, 20, 21, 21, 22, 22, 21, 21, 22, 22, 22, 21, 21,
];

/// Track a 17-symbol signalling sequence and drive its
/// countdown.
///
/// `state[0]` is the countdown, `state[1..0x12]` a 17-deep history of received
/// symbols (shifted down by one each call) and `state[0x11]` the newest, taken
/// from `sym`. Mode 1 matches against the first row of [`TONE_SEQ`], any other
/// mode against the row at offset 0x14.
///
/// While the countdown is running and the incoming symbol is in 19..=22, the
/// caller's symbol is *overwritten* with a scripted replacement — `0x15` minus
/// one bit of the mask `0x02b4e4c3` selected by the countdown — and the
/// countdown decrements; the function returns 1 to say it substituted.
/// Otherwise the history is scored against the reference: two or fewer
/// mismatches arms the countdown at 0x20. A symbol of 0xff clears the
/// countdown and is not scored.
///
/// (In the binary the mask is assembled at run time from the four bytes at
/// `0x1037fed0` and XORed with `0x3c670ce3`; the value is `0x02b4e4c3`.)
///
/// Reference routine: `0x1030d2c0`.
pub(crate) fn tone_seq_track(sym: &mut i16, state: &mut [i16], mode: i16) -> i32 {
    let base = if mode == 1 { 0usize } else { 0x14 };

    state.copy_within(2..2 + 0x10, 1);
    state[0x11] = *sym;
    let s = *sym;
    if s == 0xff {
        state[0] = 0;
        return 0;
    }
    if state[0] > 0 && s > 0x12 && s < 0x17 {
        let sh = (0x20i32 - state[0] as i32) as u32 & 0x1f;
        *sym = 0x15 - ((0x02b4_e4c3i32 >> sh) & 1) as i16;
        state[0] -= 1;
        return 1;
    }
    let mut miss = 0x11i16;
    state[0] = 0;
    for k in 0..0x11usize {
        if (state[1 + k] as u16) == TONE_SEQ[base + k] as u16 {
            miss -= 1;
        }
    }
    if miss < 2 {
        state[0] = 0x20;
    }
    0
}
