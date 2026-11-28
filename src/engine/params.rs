//! The frame parameter block both directions share: its layout, the helpers
//! that copy it, and the small derivations the encoder and the decoder must
//! agree on (harmonic count and fundamental from the pitch code, tone-frame
//! parameters from a tone code, voicing-pattern expansion).
//!
//! Units, as the arithmetic here fixes them: `w0` counts `2^-19` cycles per
//! sample (`0x80000 / w0` is the pitch period), and a *tone code* `c` in
//! `5..=0x7a` is a single tone at `c / 256` cycles per sample, 31.25 Hz per
//! step at 8 kHz. Codes `0x80..=0xa3` are two-frequency tones looked up in a
//! table, and `0xff` in word 1 means the frame is not a tone. Several names
//! here predate that reading: `rate` parameters, [`frame_size_class`],
//! [`band_count_for_mode`], [`gain_for_rate`] and [`pitch_config_init`] all
//! deal in tone codes.

use crate::engine::bfp::{div32, div32_half, div_norm, scale_ceil16};
use crate::engine::fixed::{high16, norm_scan, read_i32, shift32, shl16, up16};
use crate::engine::math::db_to_gain;
use crate::engine::tables;
use crate::engine::vector::{copy16, fill16};

/// Frame class (1 = speech, 2 = silence, 3 = tone).
pub(crate) const P_CLASS: usize = 0;

/// Tone code: the tone a class-3 block describes ([`pitch_config_init`] stores
/// it here); `0xff` in a block that is not a tone.
pub(crate) const P_TAG: usize = 1;

/// Harmonic count *L*.
pub(crate) const P_L: usize = 2;

/// Packed per-band voicing dibits, 32 bits over words 4 and 5. A dibit of 0 is
/// an unvoiced band, the low bit (`0x55555555`) marks a voiced one, and the
/// high bit (`0xaaaaaaaa`) a third voicing state.
pub(crate) const P_VOICE: usize = 4;

/// Fundamental `w0`, in units of `2^-19` cycles per sample.
pub(crate) const P_W0: usize = 6;

/// The offset word that [`split_voiced_freq_code`] quantises for a block with
/// a third-state band, and zeroes otherwise.
pub(crate) const P_OFFS: usize = 7;

/// Words in a parameter block: 0x44, i.e. 0x88 bytes.
pub(crate) const PARAM_WORDS: usize = 0x44;

/// Length of a block's per-harmonic vectors: the 0x38 magnitude words at word
/// 8, and the synthesiser's per-harmonic tag vector.
pub(crate) const TAG_WORDS: usize = 0x38;

/// Promote a frame's parameter block to "previous frame", padding the
/// magnitudes.
///
/// Words 0, 1 and 3 are always copied. For a speech block (`src[0] == 1`) the
/// harmonic count `L`, the voicing dibits, `w0` and word 7 follow, then the `L`
/// magnitudes with the last one repeated out to the end of the 0x38-word
/// vector, and `mask` — the frame's band voicing bits — is stored in
/// `dst[0x45]`. For any other class words 4, 5, 7 and 0x45 are cleared and `L`,
/// `w0` and the magnitudes are left as they were. Word 0x43 is cleared either
/// way. `dst` must hold at least 0x46 words.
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

/// Copy a parameter block, clearing words 0x40 and 0x41.
///
/// The eight-word header and the 0x38 magnitudes are copied by
/// [`copy_params_spectrum`], and word 0x42 after them; words 0x40 and 0x41
/// are cleared rather than copied. The decoder uses it to hand a block to the
/// synthesiser and to save to and restore from the hold and give-up blocks.
/// (The name calls those two words a phase accumulator; nothing in this module
/// establishes what they hold.)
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

/// Copy the 0x40 words of a parameter block that describe the spectrum: the
/// eight-word header and the 0x38 magnitudes at word 8.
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

/// Classify a tone code into one of five classes.
///
/// `5..=0x7a` → 0 (a single tone), `0x80..=0x8f` → 1, `0x90..=0x9f` → 2,
/// `0xa0..=0xa3` → 3 (the table-driven two-frequency tones), everything else
/// → 4 (not a tone). The comparisons are unsigned after a bias, so exactly
/// these windows map and a negative input is class 4.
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

/// The harmonic slot (a zero-based index, not a count) at which tone code `a`
/// puts a peak, `mode` being the code's class from [`frame_size_class`].
///
/// Class 0 computes it: `ceil(a · 0xa000 · 2^-19) - 1`, i.e.
/// `ceil(a / 12.8) - 1`, floored at 0; `b` is ignored. Classes 1..3 read blob
/// word `300 + b + 2·a` and subtract one: such a code names a pair of slots,
/// and `b` (0 or 1) picks which. Since `a` is at least `0x80` there, the pairs
/// actually occupy words 556..628, between [`T_STEP`] and [`T_DEV`]; the base
/// of 300 lies inside the cosine table. Any other class returns 0.
///
/// `cos_tbl` is the blob at `0x1037f978`. The result is a 16-bit value,
/// zero-extended.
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
/// The number of three-harmonic voicing bands that `n` harmonics make, limited
/// to the twelve the frame layout provides.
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
/// `L = floor(242588 / w0)`, with a correction: if `(2L+1) · w0` would exceed
/// `0x7ffff` the count is recomputed from `q = 0x80000 / w0` as
/// `((q << 16) - 1) >> 17` — half of `q` rounded down, less one when `q` is
/// even — so the top harmonic stays inside the band. The result is clamped to
/// the codec's range `9..=56`.
///
/// `w0` must be non-zero: the division faults otherwise.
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

/// Turn a log-domain pitch into the fundamental `w0` and the harmonic count
/// `L`.
///
/// `log_pitch` is a Q12 base-2 logarithm. It is first range-reduced into
/// `[-1, 0)` by adding `units` whole steps of `0x1000`; the fraction is then
/// run through a quartic Horner polynomial whose Q15 coefficients `0x13b`,
/// `0x71b`, `0x1ec0`, `0x58b9` are the series terms `(ln 2)^k / k!` of `2^x`.
/// The `-0x8000` that follows, truncated to 16 bits, adds the series' leading
/// 1, leaving `2^x` in Q15, between `0x4000` and `0x7fff`. That is shifted
/// right by `units - 4`.
///
/// **The shift is a 16-bit arithmetic one and its count is masked to 5 bits.**
/// Only `units >= 4`, i.e. `log_pitch < -0x4000`, gives a real shift. From
/// `-0x4000` up the count is 28..=31 (`units` of 1..=3 wrap below zero, and a
/// `log_pitch` at or above `-0x1000` is not reduced at all and uses
/// `0xfc & 0x1f = 28`), the result collapses to a sign fill, and `w0` lands on
/// the lower clamp.
///
/// `w0` is clamped to `[0x1079, 0x6bca]`, the upper limit applying only when
/// `allow_high == 0`; those two limits are the ends of the codec's
/// `L = 9 … 56` range. `L` is then [`harmonic_count`] of the result.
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

/// Decode the IMBE pitch field into the fundamental and the harmonic count.
///
/// `cfg` is a parameter block and `period` the 8-bit pitch code. Word 6 (`w0`)
/// becomes `0x800000 / (4 · period + 0x9e)` halved ([`div32_half`]), and word 2
/// (`L`) becomes `(period / 4 + 10) · 0.9254` rounded down and clamped to the
/// codec's range `[9, 56]`. Note `0xece8` is the unsigned Q16 fraction 0.9254,
/// not a negative Q15 value.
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

/// Level word for tone code `code` at `db` decibels.
///
/// `code` is classified as by [`frame_size_class`]. Class 0 (`5..=0x7a`)
/// writes [`db_to_gain`] of `db`; classes 1..3 (`0x80..=0xa3`) write that less
/// `0x800`. Both return 1. Anything else writes 0 and returns 0: such a code
/// is not a tone.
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

/// Mean of the two entries of `arr` at the slots a tone code names.
///
/// `rate` is the tone code. It is classified with [`frame_size_class`] and
/// [`band_count_for_mode`] gives its two slot indices. The result is
/// `floor((arr[hi] + arr[lo]) / 2)`: both
/// terms are promoted to Q31 and halved before the add, so the sum is exact
/// and cannot overflow, and its high word is returned sign-extended to `i32`.
///
/// `tbl` is the constant blob based at `0x1037f978` (see
/// [`pitch_config_init`]). For class 0 the two indices coincide; for class 4 —
/// an out-of-range `rate` — both are 0, so the answer is `arr[0]`.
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

/// Word offset, from the base of the constant blob at `0x1037f978`, of the
/// fundamental table [`pitch_config_init`] reads: 36 words, indexed by the
/// tone code less `0x80`. The blob runs: the 512-word cosine table, eight
/// other words, this table at 520..556, the 36 slot pairs
/// [`band_count_for_mode`] reads at 556..628, then [`T_DEV`] at 628..664.
/// Callers must pass it as one slice.
const T_STEP: usize = (0x1037_fd88 - 0x1037_f978) / 2; // 520

/// Word offset in the same blob of the peak-deviation table, also 36 words
/// indexed by the tone code less `0x80`.
const T_DEV: usize = (0x1037_fe60 - 0x1037_f978) / 2; //  628

/// Build the parameter block of a tone frame from its tone code, with one or
/// two spectral peaks.
///
/// `rate` is the tone code that [`frame_size_class`] classifies:
/// class 0 (`5..=0x7a`) is the single-peak arithmetic case, classes 1..3
/// (`0x80..=0xa3`) are the two-peak table-driven cases, and anything else is
/// rejected with a return of 4 before `cfg` is touched.
///
/// The first 64 words of `cfg` are written as
///
/// | word | meaning |
/// |---|---|
/// | 0 | frame class, always 3 (tone) |
/// | 1 | the tone code as given |
/// | 2 | harmonic count: the top peak's slot + 1, clamped to `[9, 56]` |
/// | 3 | the peak slot (class 0) or the two slots packed `lower<<8 \| upper` |
/// | 4,5 | the dword 1: the lowest band voiced, the rest unvoiced |
/// | 6 | fundamental: `rate · 2^11 / (slot + 1)` for class 0, which puts harmonic `slot + 1` on the tone; else from [`T_STEP`] |
/// | 7 | 0 |
/// | 8.. | 56 magnitudes, pre-filled with the floor `-0x4fff` |
///
/// Each peak is written at its own slot. Class 0 has one peak, of level `hi`
/// (`lo` is unused), clamped to `[-0x5000, 0x77ff]`. Classes 1..3 have two,
/// at the slots [`band_count_for_mode`] names, of levels `lo` and `hi` clamped
/// to `[-0x5000, 0x6fff]`.
///
/// With `apply != 0` the magnitudes are additionally shaped: [`spread_peak`]
/// lays a skirt around each peak that starts `0x5000` below it and falls
/// `0x400` per slot. For classes 1..3 the two levels are first replaced by
/// `mid - dev` and `mid + dev`, where `mid` is the mean of `lo` and `hi` and
/// `dev` comes from [`T_DEV`].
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

        // mid - dev, saturating towards the sign of `mid`. The overflow test
        // is written the way the reference forms it.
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

/// `x - 0x5000`, saturating: formed as `up16(x) + 0xb0000000` with the high
/// word kept. This is the level at which [`pitch_config_init`] starts the
/// skirt below a peak.
#[inline]
fn minus_1p25(x: i16) -> i16 {
    high16(up16(x).saturating_add(-0x5000_0000))
}

/// Uniform scalar quantiser of a word over `[-0x4100, 0x4100)` in `l` cells.
///
/// The half cell width, `0x4100 / l`, is formed once in block floating point
/// (`div_norm(0x41000000, 8, l)`, i.e. `130 / l` at a scale of 128). When
/// `enable` is set, `w/2 + 0x20800000` (in the high word: `(w + 0x4100) / 2`)
/// is divided by it, giving the cell number `floor(l · (w + 0x4100) / 0x8200)`,
/// which is clamped to `l - 1` and then to `cap` — a negative `cap` is stored
/// as it stands — and written to `*index`.
///
/// The return value is the reconstruction, the centre of cell `*index`:
/// `(2·index + 1) · 0x4100 / l − 0x4100`, rounded to 16 bits and
/// sign-extended. With `enable == 0` the stored index is left alone and only
/// the reconstruction is computed from it, so the two settings are the encode
/// and decode directions.
///
/// `l` must be non-zero: [`div_norm`] faults on a zero divisor.
///
/// Reference routine: `0x10313540`.
fn quantise_uniform(index: &mut i16, l: i16, w: i16, cap: i16, enable: i16) -> i32 {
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

/// Code the word-7 offsets of two blocks that have no voiced band, through
/// the field that otherwise carries the pitch.
///
/// `a` and `b` are two parameter blocks, each with its dibit voicing map at
/// word 4 ([`P_VOICE`]) and its offset at word 7 ([`P_OFFS`]). Despite the
/// function's name, the low dibit bit (`0x55555555`) is the *voiced* flag, as
/// everywhere else in the engine; the high bit (`0xaaaaaaaa`) is the third
/// voicing state, and it is the third-state bands this routine serves.
///
/// The gate rejects outright — zeroing both word 7s and returning 0 — if
/// either block has a voiced band, if `b[0] != 1` while `enable` is set, or if
/// neither block has a third-state band. Otherwise:
///
/// * only `b` has one → the whole `2^bits` code space goes to `b`;
/// * only `a` has one → it goes to `a`;
/// * both do → the code space is factored as `n × n` with `n = 2^(bits/2)`,
///   scaled by `sqrt(2) = 0x16a08 / 2^16` when `bits` is odd. With `enable`
///   clear `*code` is divided by `n` ([`div32`]) into a quotient for `b` and a
///   remainder for `a`, the quotient clamped to `n − 1`.
///
/// `enable` is the direction. Clear (the decoder): each part of `*code` is an
/// index that [`quantise_uniform`] turns into a reconstruction level, written
/// to the block's word 7. Set (the encoder): [`quantise_uniform`] quantises
/// `freq_a` / `freq_b` — the callers pass the blocks' own word 7 — to an
/// index, writes the reconstruction back to word 7, and in the both-blocks
/// case the two indices are recombined into `*code` as `r + q·n`, clamped to
/// `[0, (0x3c << (bits − 6)) − 1]`.
///
/// Returns 1 when the split happened, 0 when the gate rejected.
///
/// Domain: `6 <= bits <= 14` on encode — below 6 the 16-bit shift count wraps
/// and the cap comes out as −1 — and `1 <= bits <= 14` on decode: the cell
/// count `2^bits` is a signed 16-bit word.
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
    let a_has_voiced = (map_a as u32 & 0x5555_5555) != 0;
    let b_has_voiced = (map_b as u32 & 0x5555_5555) != 0;
    let a_third = (map_a as u32 & 0xaaaa_aaaa) != 0;
    let b_third = (map_b as u32 & 0xaaaa_aaaa) != 0;
    let on = enable as i16 != 0;
    let ok = if on { b[0] == 1 } else { true };

    if a_has_voiced || b_has_voiced {
        b[7] = 0;
        a[7] = 0;
        return 0;
    }
    if !ok || (!a_third && !b_third) {
        b[7] = 0;
        a[7] = 0;
        return 0;
    }

    let cap: i16 = if on {
        (shl16(0x3c, bits.wrapping_sub(6)) as i16).wrapping_sub(1)
    } else {
        0
    };

    if !a_third {
        // only b has a third-state band
        if b_third {
            a[7] = 0;
            let n = shl16(1, bits) as i16;
            b[7] = quantise_uniform(code, n, freq_b, cap, enable as i16) as i16;
        }
        return 1;
    }
    if !b_third {
        b[7] = 0;
        let n = shl16(1, bits) as i16;
        a[7] = quantise_uniform(code, n, freq_a, cap, enable as i16) as i16;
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
        // Unreachable: `rem` is the remainder of a truncating divide by `ni`,
        // so `|rem| < ni` always holds and this clamp can never fire. It is
        // kept because the reference carries it. (The matching clamp on the
        // quotient *is* reachable: `ni == 1` with a large code hits it.)
        if rem as i32 > (ni as i32).wrapping_sub(1) {
            r = n.wrapping_sub(1) as i16;
        }
    }

    a[7] = quantise_uniform(&mut r, ni, freq_a, cap, enable as i16) as i16;
    b[7] = quantise_uniform(&mut q, ni, freq_b, cap, enable as i16) as i16;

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
/// For `idx < 0x38` the answer is a straight lookup of one of the 56 pre-baked
/// patterns in [`tables::VOICING_LUT`]. Above that, `idx - 0x38` is treated as
/// `nbits` raw bits (`nbits` clamped to 8), and each bit is replicated across
/// the eight output dibits according to [`tables::BIT_ALLOC`], the allocation
/// table at `0x10381920`. A set bit becomes the dibit `01`, a voiced band.
///
/// The return packs two halves: the high 16 bits are the freshly built
/// pattern, and the low 16 combine it with the voiced bits of the previous
/// frame's pattern (`prev & 0x5555`): a band is voiced there if it is voiced
/// in both, or if the two disagree both in that band and in the next lower
/// one. The callers hand the result to [`expand_dibits`], which makes the low
/// half the first block's map and the high half the second's. A table lookup
/// returns the table's word as it stands.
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
/// bits. The low 16 bits of `bits` produce `out0`, the high 16 `out1`, and in
/// both the order of the symbols is reversed: the lowest dibit of the source
/// lands in the top four bits of the output. This stretches an eight-symbol
/// voicing pattern to the sixteen-dibit map a parameter block holds;
/// [`gather_dibits`] undoes it for one word.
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
/// Takes bits `[1:0]`, `[5:4]`, `[9:8]`, … of `x` (every other bit pair, low to
/// high) and packs them into a 16-bit result at positions 14, 12, 10, … 0,
/// i.e. it reverses the eight 2-bit groups. Only the low word of the return
/// carries the result. The reference's 32-bit return has `0xffff` in its high
/// half, left over from a loop counter, and that is reproduced so the full
/// value matches.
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
    // The high half is the reference's leftover loop counter.
    0xffff_0000u32 | out as u32
}

/// Byte table at `0x1037fea8`: the two 17-entry reference sequences
/// [`tone_seq_track`] matches against, one per mode. Entries are the symbol
/// codes 20, 21 and 22; the zeros at 17..19 are padding between the two rows.
const TONE_SEQ: [u8; 0x25] = [
    21, 20, 20, 21, 21, 20, 20, 20, 21, 21, 22, 22, 22, 22, 22, 21, 21, 0, 0, 0, 21, 20, 20, 20,
    20, 20, 21, 21, 22, 22, 21, 21, 22, 22, 22, 21, 21,
];

/// Track a 17-symbol signalling sequence and drive its countdown.
///
/// `state[0]` is the countdown and `state[1..0x12]` a 17-deep history of
/// received symbols, shifted down by one on each call with the newest, `*sym`,
/// entering at `state[0x11]`. Mode 1 matches against the first row of
/// [`TONE_SEQ`], any other mode against the row at offset 0x14.
///
/// While the countdown is running and the incoming symbol is in `19..=22`, the
/// caller's symbol is *overwritten* with a scripted replacement — `0x15` minus
/// one bit of the mask `0x02b4e4c3`, selected by the countdown — the countdown
/// decrements, and the function returns 1 to say it substituted. Otherwise it
/// returns 0 and the history is scored against the reference sequence: at most
/// one mismatch arms the countdown at 0x20, anything more clears it. A symbol
/// of `0xff` clears the countdown and is not scored.
///
/// (The reference assembles the mask at run time from the four bytes at
/// `0x1037fed0`; its value is `0x02b4e4c3`.)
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
