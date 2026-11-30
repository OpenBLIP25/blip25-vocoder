//! Quantiser building blocks used in both directions: the uniform scalar
//! quantisers of the IMBE coefficients, codebook search for the AMBE fields,
//! and the harmonic cosine transforms both amplitude coders are built on.

use crate::engine::bfp::{div32, div32_half};
use crate::engine::bitpack::{emit_bits, emit_bits_i16, read_field};
use crate::engine::fixed::{high16, norm64, sar64, sat15, shift32, shl16, shl64, shl_sat, subc};
use crate::engine::math::log2_at_q;
use crate::engine::tables;
use crate::engine::vector::{copy16, fill16, shift_copy16};

/// Per-coefficient scale of the five higher-order block-mean coefficients that
/// [`code_higher_order_coeffs`] quantises. The values decrease, so the later
/// coefficients get a proportionally narrower quantiser span.
///
/// Reference data: `0x103813f0`.
const HOC_SCALE: [i16; 5] = [20316, 13173, 11010, 9503, 8651];

/// Span factor of a uniform quantiser, indexed by the field width in bits.
/// Index 0 belongs to a zero-bit field, which codes nothing. Entries saturate
/// at 20972 from 7 bits up; the table ends at index 12, where the packed-nibble
/// allocation table at `0x10381428` begins. Callers that take a `loading`
/// slice are handed this same table.
///
/// Reference data: `0x1038140e`.
const HOC_STEP: [i16; 13] = [
    0, 4915, 6963, 10650, 13107, 18350, 19661, 20972, 20972, 20972, 20972, 20972, 20972,
];

/// Scalar quantise (or dequantise) the five higher-order block-mean
/// coefficients through the frame's bit cursor.
///
/// The coefficients live at `params[1..6]`; `nbits[i]` is the field width `b`
/// allocated to coefficient `i`. Each has a uniform quantiser of `2^b` cells
/// centred on zero, whose full span (the local `step`) is
///
/// ```text
/// span = (HOC_STEP[b] * HOC_SCALE[i] * 2) >> 17
/// ```
///
/// With `encode` set the index is `floor((x + span/2) · 2^b / span)`, formed by
/// `b` [`subc`] steps over a Q16 accumulator; a negative numerator gives index
/// 0 and one at or past the top of the span clamps to `2^b - 1`. The index is
/// then written at the cursor ([`emit_bits_i16`]). With `encode` clear the
/// index is read back from the cursor with [`read_field`] instead.
///
/// Either way the coefficient is **overwritten with the reconstruction**, the
/// centre of the selected cell: `(2·idx + 1 - 2^b) · span / 2^(b+1)`, computed
/// as the product shifted by `14 - b` ([`shift32`]) with the high word kept. A
/// zero-bit field has a zero span and reconstructs to 0.
///
/// `2^b` is formed by a **16-bit** shift, so a width of 16 or more gives 0, and
/// it is *sign*-extended in the reconstruction (a width of 15 gives −32768).
///
/// Domain: `nbits[i]` in `0..=12`. In the reference index 13 and up runs off
/// the end of `HOC_STEP` into the allocation table at `0x10381428`.
///
/// Reference routine: `0x103114d0`.
pub(crate) fn code_higher_order_coeffs(
    bits: &mut [i16],
    pos: &mut i32,
    nbits: &[u16; 5],
    params: &mut [i16],
    encode: bool,
) {
    for i in 0..5usize {
        let b = nbits[i];
        let prod = (HOC_STEP[b as usize] as i32)
            .wrapping_mul(HOC_SCALE[i] as i32)
            .wrapping_mul(2);
        // 2^b as a 16-bit shift: a count of 16..31 shifts everything out.
        let levels: u16 = if (b & 0x1f) >= 16 {
            0
        } else {
            1u16 << (b & 0x1f)
        };
        let step = (prod >> 0x11) as i16;

        let idx: u16 = if !encode {
            read_field(bits, pos, b as i16)
        } else {
            let acc = ((params[1 + i] as i32) << 16).wrapping_add(((step as i32) << 16) >> 1);
            let v = if acc < 0 {
                0u16
            } else if high16(acc) < step {
                let mut a = acc;
                if (b as i16) > 0 {
                    for _ in 0..b {
                        subc(step, &mut a);
                    }
                }
                a as u16
            } else {
                levels.wrapping_sub(1)
            };
            emit_bits_i16(bits, pos, b as i16, v as i16);
            v
        };

        let centre = high16(
            ((idx as i16 as i32) << 17)
                .wrapping_sub((levels as i16 as i32) << 16)
                .wrapping_add(0x10000),
        );
        let recon = (centre as i32).wrapping_mul(step as i32).wrapping_mul(2);
        params[1 + i] = high16(shift32(recon, (0xei32 - b as i32) as i16));
    }
}

/// Quantise (or dequantise) the IMBE block coefficients: `total` harmonics
/// split over **six** blocks as evenly as the count allows, each block coded by
/// [`quantize_coeff_blocks`].
///
/// With `q = total / 6` ([`div32`]) and `r = 6·(q + 1) − total`, the split is
/// `r` blocks of `q` words followed by `6 − r` blocks of `q + 1`, so the short
/// blocks come first and the lengths sum to exactly `total`. The first word of
/// each block is skipped by the quantiser (it holds the block mean, which is
/// coded through the block-mean vector instead), so a block of `q` words has
/// `q − 1` coded coefficients. The allocation vector starts five entries in:
/// the first five widths belong to the block-mean coefficients.
///
/// The second call is therefore handed `vals + q·r` and
/// `allocs + 5 + (q−1)·r`, both offsets computed with 16-bit multiplies.
///
/// Domain: `total >= 6`, so that `q >= 1` and both offsets are non-negative.
///
/// Reference routine: `0x10311620`.
pub(crate) fn quantize_coeffs_six_blocks(
    payload: &mut [i16],
    pos: &mut i32,
    vals: &mut [i16],
    allocs: &[u16],
    total: i16,
    encode: i16,
    weight: &[i16],
    loading: &[i16],
) {
    let q = div32(total as i32, 6) as u16;
    let r = (((q as i32).wrapping_add(1).wrapping_mul(6)).wrapping_sub(total as i32)) as u16;

    quantize_coeff_blocks(
        payload,
        pos,
        r as i16,
        q.wrapping_sub(1),
        vals,
        &allocs[5..],
        encode,
        weight,
        loading,
    );

    let v_off = (q as i16).wrapping_mul(r as i16) as usize;
    let a_off = 5 + (q.wrapping_sub(1) as i16).wrapping_mul(r as i16) as usize;
    quantize_coeff_blocks(
        payload,
        pos,
        (6i32 - r as i32) as i16,
        q,
        &mut vals[v_off..],
        &allocs[a_off..],
        encode,
        weight,
        loading,
    );
}

/// The uniform scalar quantiser / dequantiser of the IMBE block coefficients,
/// run over `blocks` blocks of `per_block` coefficients.
///
/// A coefficient allocated `bits` bits has `2^bits` cells centred on zero over
/// a full span (the local `step`) of `(loading[bits] · weight[j] · 2) >> 17`,
/// where `j` is its position in the block. `weight` is the nine-entry table at
/// `0x103813fc` (`20120, 15794, 13566, 12452, 11731, 11338, 10813, 11141,
/// 11141`, the per-coefficient scales, restarted at every block) and `loading`
/// the table at `0x1038140e` indexed by the bit count (`4915, 6963, 10650,
/// 13107, 18350, 19661, 20972, 20972 …` for 1…8 bits). A zero or negative
/// allocation zeroes the coefficient outright and codes nothing.
///
/// With `encode != 0` the value is quantised: the index is
/// `floor((x + span/2) · 2^bits / span)`, computed as `bits` [`subc`] steps and
/// clamped to `[0, 2^bits − 1]`, and written to the payload by [`emit_bits`].
/// With `encode == 0` the index is read back instead ([`read_field`]).
///
/// Either way the coefficient is then **reconstructed at the cell centre**,
/// `(2·idx + 1 − 2^bits) · span / 2^(bits+1)`, formed as the product shifted
/// by `14 − bits`, so every coefficient comes back on the same Q scale
/// whatever its allocation.
///
/// `vals` is walked with one word skipped at the head of each block (that slot
/// holds the block mean and is coded elsewhere); `allocs` runs continuously
/// across all blocks.
///
/// The over-range test is `high16(acc) < step`. `<=` would behave identically:
/// at exactly `high16(acc) == step` the `subc` division produces `2^bits − 1`,
/// which is what the clamp branch writes anyway.
///
/// Reference routine: `0x103116b0`.
fn quantize_coeff_blocks(
    payload: &mut [i16],
    pos: &mut i32,
    blocks: i16,
    per_block: u16,
    vals: &mut [i16],
    allocs: &[u16],
    encode: i16,
    weight: &[i16],
    loading: &[i16],
) {
    // `vi` walks `vals` and `ai` walks `allocs`; both run on across blocks.
    let mut vi = 0usize;
    let mut ai = 0usize;
    for _ in 0..blocks {
        // Skip the block-mean slot.
        vi += 1;
        if (per_block as i16) > 0 {
            // `weight[j]` is read only for a coefficient that has bits, so
            // the loop is counted rather than run over the table.
            #[allow(clippy::needless_range_loop)]
            for j in 0..per_block as usize {
                let bits = allocs[ai];
                ai += 1;
                if (bits as i16) < 1 {
                    vals[vi] = 0;
                } else {
                    let prod = (loading[bits as usize] as i32)
                        .wrapping_mul(weight[j] as i32)
                        .wrapping_mul(2);
                    let cells = shl16(1, bits as u32);
                    let step = (prod >> 0x11) as i16;

                    let idx: u16 = if encode == 0 {
                        read_field(payload, pos, bits as i16)
                    } else {
                        let acc = (((step as i32) << 16) >> 1)
                            .wrapping_add((vals[vi] as i32).wrapping_mul(0x10000));
                        let v = if acc < 0 {
                            0u16
                        } else if high16(acc) < step {
                            let mut a = acc;
                            for _ in 0..bits {
                                subc(step, &mut a);
                            }
                            a as u16
                        } else {
                            cells.wrapping_sub(1)
                        };
                        let mut cur = *pos as usize;
                        emit_bits(&mut cur, payload, bits as i16, v as i16);
                        *pos = cur as i32;
                        v
                    };

                    let centre = ((idx as i16 as i32).wrapping_mul(0x20000))
                        .wrapping_add((cells as i16 as i32).wrapping_mul(-0x10000))
                        .wrapping_add(0x10000);
                    let acc = (high16(centre) as i32)
                        .wrapping_mul(step as i32)
                        .wrapping_mul(2);
                    vals[vi] = high16(shift32(acc, 0x0eu16.wrapping_sub(bits) as i16));
                }
                vi += 1;
            }
        }
    }
}

/// Encode or decode one vector-quantised field, and hand back the codebook
/// entry it names.
///
/// With `encode != 0` the `nwords`-long vector already in `out` is matched
/// against the codebook by [`vq_search`] and the winning index is written to
/// the bit stream with [`emit_bits`]; with `encode == 0` the index is read back
/// out of the bit stream by [`read_field`]. Either way `out` is then
/// overwritten with the codebook entry, so the two directions leave the caller
/// holding the same quantised vector.
///
/// `book` holds `2^nbits` entries `stride` words apart. `bits_avail` truncates
/// the field: when it is smaller than `nbits` the field is shortened to
/// `bits_avail` bits and the codebook stride is multiplied by
/// `1 << (nbits − bits_avail)`, i.e. the codebook is decimated rather than the
/// index. Both the shift and the stride multiply are 16-bit and wrap; the
/// shift count is masked to five bits, so a gap of 16 or more collapses the
/// stride to zero.
///
/// `bits` is the one-bit-per-word payload array and `pos` the shared word
/// cursor into it. Returns the codebook index.
///
/// Reference routine: `0x1031fd80`.
pub(crate) fn codebook_field(
    out: &mut [i16],
    nwords: u16,
    bits_avail: i16,
    book: &[i16],
    nbits: i16,
    stride: i16,
    bits: &mut [i16],
    pos: &mut i32,
    encode: i16,
) -> i16 {
    let mut nb = nbits;
    let mut st = stride;
    if bits_avail < nbits {
        let k = ((nbits as u8).wrapping_sub(bits_avail as u8)) & 0x1f;
        nb = bits_avail;
        let f: i16 = if k >= 16 { 0 } else { 1i16 << k };
        st = f.wrapping_mul(stride);
    }

    let idx = if encode != 0 {
        let cand: i16 = {
            let k = (nb as u8) & 0x1f;
            if k >= 16 {
                0
            } else {
                1i16 << k
            }
        };
        let found = vq_search(out, book, nwords as i16, cand, st);
        let mut cur = *pos as usize;
        emit_bits(&mut cur, bits, nb, found);
        *pos = cur as i32;
        found
    } else {
        read_field(bits, pos, nb) as i16
    };

    if (nwords as i16) > 0 {
        let base = (idx as i32).wrapping_mul(st as i32) as usize;
        let n = nwords as usize;
        out[..n].copy_from_slice(&book[base..base + n]);
    }
    idx
}

/// Codebook search: index of the entry minimising the summed squared error
/// against `target`.
///
/// `book` is scanned `cand` times with a word stride of `stride`, comparing
/// `n` words. Each candidate's error is `sum(2 · (target[i] - book[i])^2)` on a
/// saturating 32-bit accumulator; the difference is taken in the high half, so
/// it clamps to 16 bits, and the square of −32768 is forced to `0x7fffffff`.
/// Ties keep the earliest index, and a non-positive `cand` returns 0.
///
/// Reference routine: `0x1031fc50`.
fn vq_search(target: &[i16], book: &[i16], n: i16, cand: i16, stride: i16) -> i16 {
    if cand <= 0 {
        return 0;
    }
    let mut best = 0i16;
    let mut min = i32::MAX;
    for k in 0..cand {
        let mut acc = 0i32;
        if n > 0 {
            let off = ((k as isize) * (stride as isize)) as usize;
            let n = n as usize;
            for (&t, &c) in target[..n].iter().zip(&book[off..off + n]) {
                let a = (t as i32) << 16;
                let b = (c as i32) << 16;
                let d = (a.saturating_sub(b) >> 16) as i16;
                let sq = if d == i16::MIN {
                    i32::MAX
                } else {
                    (d as i32).wrapping_mul(d as i32).wrapping_mul(2)
                };
                acc = acc.saturating_add(sq);
            }
        }
        if acc < min {
            min = acc;
            best = k;
        }
    }
    best
}

/// Nearest-neighbour search of the 64-entry gain codebook [`tables::GAIN64`].
///
/// Replaces `*x` with the closest codebook entry and returns its index. The
/// distance is `2 · (x - c)^2` computed on a saturating 32-bit difference, so a
/// difference that saturates still compares sanely. Ties go to the lower index
/// (the comparison is strict). Note that the entry-0 distance is computed
/// without the −32768 guard the loop applies, so a difference of exactly
/// −32768 against entry 0 wraps to a large negative metric and wins; that
/// quirk is reproduced.
///
/// Reference routine: `0x10312330`.
pub(crate) fn quantize_codebook64(x: &mut i16) -> i16 {
    let a = (*x as i32).wrapping_mul(0x10000);

    let d0 = high16(a.saturating_add((tables::GAIN64[0] as i32).wrapping_mul(-0x10000))) as i32;
    let mut best = d0.wrapping_mul(d0).wrapping_mul(2);
    let mut best_i: i16 = 0;

    for i in 1..64usize {
        let d = high16(a.saturating_add((tables::GAIN64[i] as i32).wrapping_mul(-0x10000)));
        let metric = if d == i16::MIN {
            i32::MAX
        } else {
            (d as i32).wrapping_mul(d as i32).wrapping_mul(2)
        };
        if metric < best {
            best = metric;
            best_i = i as i16;
        }
    }
    *x = tables::GAIN64[best_i as usize];
    best_i
}

/// Forward cosine transform (a DCT-II), in place: the first `min(count, n)`
/// coefficients of an `n`-point vector.
///
/// The `n` input words are copied to a scratch buffer. Output `k` is
/// `sum_i x[i] · cos(phase_k + i · step_k)`, i.e. `cos(π·k·(i + ½)/n)`:
/// angles are 16-bit fractions of a turn, `step_k = k · RECIP_N[n]`
/// (`1/n` in Q15) and `phase_k = step_k/2 + 0x40` is the half-sample offset
/// plus rounding; an angle indexes the 512-entry cosine table by its nine bits
/// 7..=15. The sum is accumulated in 64 bits, block-normalised, scaled by
/// `1/n` ([`tables::RECIP_N`]) and rounded to 16 bits. Words of `buf` past the
/// outputs are left alone.
///
/// `cos_tbl` is the 512-word table at `0x1037f978`. `n` must be in `0..=56`:
/// the reference's scratch buffer is 56 words and `RECIP_N` ends there.
///
/// Reference routine: `0x1031f9e0`.
pub(crate) fn harmonic_dct(buf: &mut [i16], n: u16, count: i16, cos_tbl: &[i16]) {
    let mut local = [0i16; 64];
    let ni = n as i16;
    copy16(&mut local, buf, ni);
    let recip = tables::RECIP_N[ni as usize] as i32;
    let cnt = if ni <= count { ni } else { count };
    if cnt <= 0 {
        return;
    }
    let mut step_acc: i32 = 0;
    for slot in &mut buf[..cnt as u16 as usize] {
        let mut acc: i64 = 0;
        let mut phase = (step_acc >> 1).wrapping_add(0x40);
        let step = step_acc as u16 as i16 as i32;
        for &x in &local[..n as usize] {
            let c = cos_tbl[((phase >> 7) & 0x1ff) as usize] as i32;
            acc = acc.wrapping_add((x as i32).wrapping_mul(c).wrapping_mul(2) as i64);
            phase = phase.wrapping_add(step);
        }
        let s = norm64(acc as u32, (acc >> 32) as u32) as i16;
        let r = if s < 0 {
            sar64(acc, ((s as i32).wrapping_neg() as u32 & 0xff) as u8)
        } else {
            shl64(acc, (s as u32 & 0xff) as u8)
        };
        let hi = ((r as i32) >> 16) as i16 as i32;
        let t = shift32(
            hi.wrapping_mul(recip).wrapping_mul(2),
            (0u16.wrapping_sub(s as u16)) as i16,
        );
        *slot = high16(t.wrapping_add(0x8000));
        step_acc = step_acc.wrapping_add(recip);
    }
}

/// Inverse harmonic cosine transform: expand `count` coefficients back into
/// `n` values, in place.
///
/// `count` is first clamped to `n`. The coefficients are copied to a 56-word
/// scratch with every term *except the first* doubled ([`shift_copy16`] with a
/// shift of 1; the DC term carries half weight), and output `k` is
///
/// ```text
/// buf[k] = round16( 2 · sum_i c[i] · cos(0x40 + i·step_k) )
/// ```
///
/// with the angle indexing the 512-entry cosine table by its bits 7..=15 and
/// `step_k = RECIP_N[n]/2 + k·RECIP_N[n]` accumulated in **16 bits**, so it
/// wraps; that wrap is the frequency folding of the transform and is
/// load-bearing. [`tables::RECIP_N`] (`0x103820e8`) is `trunc(32768/n)`,
/// saturated to `0x7fff` at `n = 1`. The accumulator wraps rather than
/// saturating, and the result is rounded with `+0x8000 >> 16`.
///
/// Domain: `1 <= n <= 56` (the reciprocal table ends at 56 and the scratch
/// holds 56 words); a non-positive `n` is a no-op.
///
/// Reference routine: `0x1031fb40`.
pub(crate) fn harmonic_idct(buf: &mut [i16], n: i16, count: i16, cos_tbl: &[i16]) {
    let cnt = if count >= n { n } else { count };

    let mut local = [0i16; 56];
    local[0] = buf[0];
    if cnt > 1 {
        shift_copy16(&mut local[1..], &buf[1..], (cnt - 1) as u16, 1);
    }
    if n <= 0 {
        return;
    }

    let recip = tables::RECIP_N[n as usize];
    let mut step = recip >> 1;
    // Slice both operands once: `ti` is masked to 9 bits, and `cnt` and `n`
    // are loop-invariant, so the loops below need no further bounds checks.
    let ct = &cos_tbl[..0x200];
    let src = &local[..if cnt > 0 { cnt as usize } else { 0 }];
    for slot in buf[..n as usize].iter_mut() {
        let mut acc: i32 = 0;
        let mut phase: i32 = 0x40;
        for &c in src {
            let ti = ((phase >> 7) & 0x1ff) as usize;
            phase = phase.wrapping_add(step as i32);
            acc = acc.wrapping_add((ct[ti] as i32).wrapping_mul(c as i32).wrapping_mul(2));
        }
        step = step.wrapping_add(recip);
        *slot = high16(acc.wrapping_add(0x8000));
    }
}

/// Transform `count` consecutive `n`-word blocks and collect each one's DC
/// coefficient.
///
/// Walks `src` in blocks of `n` words, runs [`harmonic_dct`] in place over
/// each block with both its length and its output count set to `n`, and copies
/// the block's first (DC) output word into `dst`. **`src` is rewritten in
/// place** — every block is replaced by its own transform — so a caller that
/// still needs the input must copy it first.
///
/// Returns the word offset one past the last block (the reference returns the
/// end pointer). A non-positive `count` does nothing and returns 0.
///
/// Domain: `1 <= n <= 56` (the transform's scratch buffer and reciprocal
/// table).
///
/// Reference routine: `0x10311870`.
pub(crate) fn block_dct_dc(
    dst: &mut [i16],
    src: &mut [i16],
    count: u16,
    n: u32,
    cos_tbl: &[i16],
) -> i32 {
    let mut off: i32 = 0;
    if (count as i16) > 0 {
        for slot in &mut dst[..count as usize] {
            harmonic_dct(&mut src[off as usize..], n as u16, n as i16, cos_tbl);
            *slot = src[off as usize];
            off = off.wrapping_add(n as u16 as i16 as i32);
        }
    }
    off
}

/// Inverse of [`block_dct_dc`]: walk `count` consecutive `n`-word blocks,
/// seeding each one's DC term from `src` and expanding it in place.
///
/// For block `i` the routine writes `src[i]` into word 0 and then runs
/// [`harmonic_idct`] over the block with `n` points and `n` coefficients.
/// **Only the DC word is written by this function**: the rest of the block is
/// whatever the caller left there, and the transform reads all `n` words, so
/// the caller owns the higher coefficients.
///
/// Returns the word offset one past the last block, `count · n` (the reference
/// returns the end pointer). A non-positive `count` does nothing and returns
/// 0.
///
/// Domain: `1 <= n <= 56` — [`harmonic_idct`]'s reciprocal table ends at 56.
///
/// Reference routine: `0x103118c0`.
pub(crate) fn expand_rows_idct(
    dst: &mut [i16],
    src: &[i16],
    count: i16,
    n: i16,
    cos_tbl: &[i16],
) -> usize {
    if count <= 0 {
        return 0;
    }
    let stride = n as isize;
    let mut off: isize = 0;
    for &value in &src[..count as u16 as usize] {
        dst[off as usize] = value;
        harmonic_idct(&mut dst[off as usize..], n, n, cos_tbl);
        off += stride;
    }
    off as usize
}

/// The PRBA (predictive residual block average) transform: four block DCTs, a
/// rotation of each output pair, and an 8-point DCT.
///
/// `scratch[i] = a[i] - b[i]` over `n` words, clamped symmetrically to
/// `±0x7fff`, forms the prediction residual of the log-magnitude vector (`a`
/// the magnitudes, `b` the prediction). It is then cut into four consecutive
/// blocks whose lengths come from `lens`; each block is run through
/// [`harmonic_dct`] asking for 6 outputs, of which the first two — the block's
/// DC and first cosine coefficient — are copied to `out`, and the block's tail
/// from index 6 on is zeroed. The block's coefficients 2..6 stay in `scratch`
/// for the caller.
///
/// The eight copied values are read as four `(dc, c1)` pairs and rotated:
/// `dc' = dc + c1·√2`, `c1' = dc - c1·√2`, with `0xb504` as `√2` in Q15 and
/// both results saturating symmetrically ([`sat15`]). A final 8-point
/// [`harmonic_dct`] over the rotated vector produces the PRBA coefficients
/// that the vector quantisers search.
///
/// Domain: exactly four `lens`, each in `6..=56` (the transform's reciprocal
/// table stops at 56), and `scratch` at least `sum(lens)` words long.
///
/// Reference routine: `0x10312090`.
pub(crate) fn prba_transform(
    out: &mut [i16],
    scratch: &mut [i16],
    b: &[i16],
    a: &[i16],
    n: u16,
    lens: &[u16],
    cos_tbl: &[i16],
) {
    if (n as i16) > 0 {
        let n = n as usize;
        for ((s, &x), &y) in scratch[..n].iter_mut().zip(&a[..n]).zip(&b[..n]) {
            let d = (x as i32) - (y as i32);
            *s = if d > 0x7fff {
                0x7fff
            } else if d < -0x7fff {
                -0x7fff
            } else {
                d as i16
            };
        }
    }

    let mut off = 0usize;
    for k in 0..4usize {
        let len = lens[k];
        harmonic_dct(&mut scratch[off..], len, 6, cos_tbl);
        out[2 * k] = scratch[off];
        out[2 * k + 1] = scratch[off + 1];
        fill16(&mut scratch[off + 6..], 0, (len as i16).wrapping_sub(6));
        off = off.wrapping_add((len as i16) as usize);
    }

    for pair in out[..8].chunks_exact_mut(2) {
        let p = (pair[1] as i32).wrapping_mul(0xb504);
        let q = ((pair[0] as i32) << 16) >> 1;
        pair[0] = sat15(p.wrapping_add(q) >> 15);
        pair[1] = sat15(q.wrapping_sub(p) >> 15);
    }

    harmonic_dct(out, 8, 8, cos_tbl);
}

/// Rebuild the `l` log2 spectral magnitudes from the decoded PRBA vector, the
/// per-block coefficients and the frame gain.
///
/// This is the inverse of [`prba_transform`], and runs in four stages:
///
/// 1. **PRBA inverse transform.** `prba` holds eight coded values; an 8-point
///    [`harmonic_idct`] expands them in place.
/// 2. **Inverse rotation.** Each adjacent pair `(a, b)` becomes `(a + b)/2` and
///    `(a − b)/2 · 0xb504/2^16`, the sum and the difference scaled by
///    `1/sqrt(2)` (an *unsigned* Q16 constant). The four sums are the four
///    blocks' mean log-magnitudes.
/// 3. **Per-block expansion.** Block `i` covers `block_len[i]` harmonics. Its
///    first two words are seeded from stage 2; the next four already hold the
///    decoded block coefficients, and a 6-term [`harmonic_idct`] over the
///    block's own length turns the six coefficients into `block_len[i]` log
///    magnitudes, written back into `mags`.
/// 4. **Gain restoration.** The frame's mean is removed and the coded gain put
///    back: `offset = gain − log2(l) − Σ block_len[i]·prba[2i] / l`, with the
///    logarithm at exponent 5, ten fractional bits ([`log2_at_q`]), and the
///    division by [`div32_half`], and every magnitude becomes
///    `sat(mags[i] + offset)` through [`shl_sat`] on the halved Q31 forms.
///
/// `prba` and `mags` are modified in place; `out` receives the final `l` words.
///
/// Domain: `1 <= l`, `1 <= block_len[i] <= 56` (the transform's reciprocal
/// table stops at 56), `Σ block_len[i] <= mags.len()`.
///
/// Reference routine: `0x103121d0`.
pub(crate) fn expand_prba_to_log_mags(
    out: &mut [i16],
    l: u16,
    prba: &mut [i16],
    mags: &mut [i16],
    block_len: &[i16],
    gain: i16,
    cos_tbl: &[i16],
) {
    harmonic_idct(prba, 8, 8, cos_tbl);

    for pair in prba[..8].chunks_exact_mut(2) {
        let a = (pair[0] as i32).wrapping_mul(0x8000);
        let b = (pair[1] as i32).wrapping_mul(0x8000);
        pair[0] = high16(b.wrapping_add(a));
        let d = high16(a.wrapping_sub(b)) as i32;
        pair[1] = high16(d.wrapping_mul(0xb504));
    }

    let mut dst = 0usize;
    for i in 0..4usize {
        mags[dst] = prba[2 * i];
        mags[dst + 1] = prba[2 * i + 1];
        let n = block_len[i];
        harmonic_idct(&mut mags[dst..], n, 6, cos_tbl);
        dst = dst.wrapping_add(n as usize);
    }

    let lg = log2_at_q(l as i16, 0xf, 5) as i16;
    let mut acc = (gain.wrapping_sub(lg) as i32)
        .wrapping_mul(l as i16 as i32)
        .wrapping_mul(2);
    for i in 0..4usize {
        let t = (block_len[i] as i32)
            .wrapping_mul(prba[2 * i] as i32)
            .wrapping_mul(2);
        acc = acc.wrapping_sub(t);
    }
    let offset = div32_half(acc, l as i16) as i16;

    if (l as i16) > 0 {
        let base = (offset as i32).wrapping_mul(0x8000);
        let l = l as usize;
        for (o, &m) in out[..l].iter_mut().zip(&mags[..l]) {
            let x = (m as i32).wrapping_mul(0x8000);
            *o = (shl_sat(x.wrapping_add(base), 1) >> 16) as i16;
        }
    }
}
