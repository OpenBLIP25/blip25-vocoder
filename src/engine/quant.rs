//! Quantiser building blocks used in both directions: uniform scalar
//! quantisers for the higher-order coefficients, codebook search, and the
//! small cosine transforms the amplitude coder is built on.

use crate::engine::bfp::{div32, div32_half};
use crate::engine::bitpack::{emit_bits, emit_bits_i16, read_field};
use crate::engine::fixed::{high16, norm64, sar64, sat15, shift32, shl16, shl64, shl_sat, subc};
use crate::engine::math::log2_at_q;
use crate::engine::tables;
use crate::engine::vector::{copy16, fill16, shift_copy16};

/// Per-coefficient scale for the five scalar-quantised
/// higher-order cepstral coefficients. Monotonically decreasing: the later
/// coefficients carry less energy and get a proportionally smaller step.
///
/// Reference data: `0x103813f0`.
const HOC_SCALE: [i16; 5] = [20316, 13173, 11010, 9503, 8651];

/// Step-size normaliser indexed by the *number of bits* a field
/// gets, i.e. the standard-deviation multiplier of a uniform quantiser with
/// `2^b` levels. Index 0 is unused (a zero-bit field is skipped). Entries
/// saturate at 20972 from 7 bits up; the table runs out at index 12, where the
/// packed-nibble allocation table at `0x10381428` begins.
///
/// Reference data: `0x1038140e`.
const HOC_STEP: [i16; 13] = [
    0, 4915, 6963, 10650, 13107, 18350, 19661, 20972, 20972, 20972, 20972, 20972, 20972,
];

/// Scalar quantise (or dequantise) the five higher-order
/// cepstral coefficients through the frame's bit cursor.
///
/// Five coefficients live at `params[1..6]`; `nbits[i]` is the field width
/// allocated to coefficient `i`. The quantiser step for coefficient `i` is
///
/// ```text
/// step = (HOC_STEP[nbits[i]] * HOC_SCALE[i] * 2) >> 17
/// ```
///
/// — the per-coefficient standard deviation times the uniform-quantiser
/// normaliser for that many levels.
///
/// With `encode` set, the index is `(x/2 + step/2) / step` computed by
/// `nbits[i]` [`subc`] steps over a Q16 accumulator: a negative numerator
/// floors to index 0 and a numerator at or past the top of the range clamps to
/// `2^b - 1`, which is the codec's *floor*-toward-negative-infinity quantiser
///. The index is then emitted at the cursor with [`emit_bits`].
/// With `encode` clear the index is read back from the cursor with
/// [`read_field`] instead.
///
/// Either way the coefficient is **overwritten with the reconstruction**
/// `(2*idx + 1 - 2^b) * step`, i.e. the centre of the selected cell, scaled by
/// `2^(14 - nbits[i])` with x86 variable-shift semantics and kept as `high16`.
/// A zero-bit field therefore reconstructs as exactly `-step << 14`… and in
/// practice `HOC_STEP[0]` is 0, so a zero-bit coefficient reconstructs to 0.
///
/// `2^b` is formed as a **16-bit** `shl ax,cl`, so a width of 16 or more gives
/// 0, and it is then *sign*-extended (`cwde`) in the reconstruction.
///
/// Domain: `nbits[i]` in `0..=12` — index 13 and up runs off the end of
/// `HOC_STEP` into the packed-nibble allocation table at `0x10381428`.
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

/// Spread `total` higher-order spectral coefficients over
/// **six** blocks as evenly as the count allows, and quantise each block with
/// [`quantize_coeff_blocks`].
///
/// With `q = total / 6` ([`div32`]) and `r = 6·(q + 1) − total`, the split is
/// `r` blocks of `q` coefficients followed by `6 − r` blocks of `q + 1`, so the
/// short blocks come first and the total is exactly `total`. Each block's first
/// slot is skipped by the quantiser (it carries the block mean, coded in the
/// PRBA vector instead), and the allocation vector starts five entries in — the
/// first five nibbles belong to the gain and PRBA fields.
///
/// The two calls therefore hand the second pass `vals + q·r` and
/// `allocs + 5 + (q−1)·r`, both computed with 16-bit multiplies.
///
/// Decompiler artefact: the routine parks `q − 1` in its own
/// `total` argument slot and reloads it for the second call, which Ghidra
/// renders as an assignment to the parameter.
///
/// Domain: `total >= 6` so that `q >= 1` and both offsets are non-negative.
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

/// The uniform scalar quantiser / dequantiser for the
/// higher-order spectral coefficients, run over `blocks` blocks of
/// `per_block` coefficients.
///
/// Each coefficient gets its own step size
/// `step = (loading[bits] · weight[j] · 2) >> 17`, where `weight` is the
/// nine-entry table at `0x103813fc` (`20120, 15794, 13566, 12452, 11731,
/// 11338, 10813, 11141, 11141` — the per-coefficient standard deviations,
/// restarted at every block) and `loading` is the table at `0x1038140e`
/// indexed by the bit count (`4915, 6963, 10650, 13107, 18350, 19661, 20972,
/// 20972 …` for 1…8 bits — the optimum-loading factors of a uniform quantiser).
/// A zero or negative allocation zeroes the coefficient outright.
///
/// With `encode != 0` the value is quantised: the index is
/// `(x + step/2) / step` computed as `bits` [`subc`] steps, clamped to
/// `[0, 2^bits − 1]`, and written to the payload by [`emit_bits`]
/// ([`emit_bits`]). With `encode == 0` the index is read back instead
/// ([`read_field`]).
///
/// Either way the coefficient is then **reconstructed at the cell centre**,
/// `(2·idx + 1 − 2^bits) · step`, and rescaled by `2^(14 − bits)` so every
/// coefficient comes back on the same Q scale regardless of its allocation.
///
/// `vals` is walked with one word skipped at the head of each block (that slot
/// holds the block's gain and is quantised elsewhere); `allocs` runs
/// continuously across all blocks.
///
/// Note: the over-range test is `high16(acc) < step`, but `<=` is
/// indistinguishable — at exactly `high16(acc) == step` the `subc` division
/// produces `2^bits − 1`, which is what the clamp branch writes anyway. Every
/// (bits, coefficient) pair was checked; the two branches agree on the
/// boundary by construction.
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
    let mut left = blocks.wrapping_sub(1);
    let mut vi = 0usize;
    let mut ai = 0usize;
    while left >= 0 {
        left = left.wrapping_sub(1);
        vi += 1;
        if (per_block as i16) > 0 {
            let mut j = 0usize;
            let mut rem = per_block;
            loop {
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
                j += 1;
                vi += 1;
                rem -= 1;
                if rem == 0 {
                    break;
                }
            }
        }
    }
}

/// Encode or decode one vector-quantised field, and hand back
/// the codebook entry it names.
///
/// With `encode != 0` the `nwords`-long vector already in `out` is matched
/// against the codebook by [`vq_search`] and the winning index
/// is written to the bit stream through `emit_bits`; with
/// `encode == 0` the index is read back out of the bit stream by `read_field`
/// ([`read_field`]). Either way `out` is then overwritten with the codebook
/// entry, so the two directions leave the caller holding the same quantised
/// vector.
///
/// `bits_avail` truncates the field: when it is smaller than `nbits` the field
/// is shortened to `bits_avail` bits and the codebook stride is multiplied by
/// `1 << (nbits − bits_avail)`, i.e. the codebook is decimated instead of the
/// index. Both the shift and the stride multiply are 16-bit and wrap; the
/// shift count is masked to five bits, so a gap of 16 or more collapses the
/// stride to zero.
///
/// `bits` is the one-bit-per-word payload array and `pos` the shared word
/// cursor into it. Returns the codebook index (the reference leaves junk in the
/// high half of `eax`; only `ax` is meaningful).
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
        let base = (idx as i32).wrapping_mul(st as i32);
        for i in 0..nwords as usize {
            out[i] = book[(base + i as i32) as usize];
        }
    }
    idx
}

/// Codebook search: index of the entry minimising the summed
/// squared error against `target`.
///
/// `book` is scanned `cand` times with a word stride of `stride`; each
/// candidate's error is `sum(2 * (target[i] - book[i])^2)` computed on
/// saturating 32-bit accumulators with the difference taken in the high half
/// (so it clamps to a 16-bit range), and `(-32768)^2` is forced to
/// `0x7fffffff`. Ties keep the earliest index.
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
            let off = (k as isize) * (stride as isize);
            for i in 0..n as isize {
                let a = (target[i as usize] as i32) << 16;
                let b = (book[(off + i) as usize] as i32) << 16;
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

/// Nearest-neighbour search of the 64-entry [`tables::GAIN64`].
///
/// Replaces `*x` with the closest codebook entry and returns its index. The
/// distance is `(x - c)^2` computed on saturating 32-bit differences, so a
/// difference that saturates still compares sanely. Ties go to the lower index
/// (the comparison is strict). Note the entry-0 distance is computed without
/// the `-0x8000` guard the loop applies, so a difference of exactly −32768
/// against entry 0 wraps to a large negative metric and wins; that quirk is
/// reproduced.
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

/// Resample a harmonic-amplitude vector through a cosine
/// transform.
///
/// The `n` input words are copied to a scratch buffer, then each of the first
/// `min(count, n)` outputs is `sum_i x[i] · cos((base + i·step) · 2π/512)`
/// accumulated in 64 bits, block-normalised, scaled by `1/n`
/// (`tables::RECIP_N[n]`) and rounded to Q15 — with `step` growing by `1/n` per output
/// bin and `base = step_acc/2 + 0x40` (the half-bin offset). Written in place.
///
/// `cos_tbl` is the 512-word table at `0x1037f978`. `n` must be in `0..=56`:
/// the reference's scratch buffer is 56 words and `tables::RECIP_N` has no entry beyond.
///
/// Reference routine: `0x1031f9e0`.
pub(crate) fn harmonic_dft(buf: &mut [i16], n: u16, count: i16, cos_tbl: &[i16]) {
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

/// Inverse harmonic cosine transform: expand `count` spectral
/// coefficients back into `n` harmonic amplitudes, in place.
///
/// `count` is first clamped to `n`. The coefficients are copied to a 56-word
/// scratch with every term *except the DC one* doubled ([`shift_copy16`] with a
/// shift of 1 — the standard DCT-I half-weighting of the DC term), and output
/// `k` is
///
/// ```text
/// buf[k] = round16( sum_i c[i] · cos( (0x40 + i·step_k) · 2π/(512·128) ) · 2 )
/// ```
///
/// with `step_k = tables::RECIP_N[n]/2 + k·tables::RECIP_N[n]` accumulated in **16 bits**, so it
/// wraps — that wrap is the frequency folding of the transform and is
/// load-bearing. `RECIP_N` is `0x103820e8`, `trunc(32768/n)` saturated to
/// `0x7fff` at `n = 1`. The accumulator wraps rather than saturating, and the
/// result is rounded with `+0x8000 >> 16`.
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
    // Both bounds are proved once here: `ti` is masked to 9 bits, and `cnt`
    // and `n` are loop-invariant. Inside the pair of loops nothing is checked.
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

/// Take the DC coefficient of each of `count` consecutive
/// `n`-point harmonic cosine transforms.
///
/// Walks `src` in blocks of `n` words, runs the in-place harmonic DFT
/// ([`harmonic_dft`], [`harmonic_dft`]) over each block with both its length and
/// its output count set to `n`, and copies the block's first (DC) output word
/// into `dst`. **`src` is rewritten in place** — every block is replaced by its
/// own transform — so a caller that still needs the input must copy it first.
///
/// Returns the word offset one past the last block, i.e. the pointer the
/// original leaves in `eax`. A non-positive `count` does nothing and returns 0.
///
/// Domain: `1 <= n <= 56` (the callee's scratch buffer and reciprocal table).
///
/// Reference routine: `0x10311870`.
pub(crate) fn block_dft_dc(
    dst: &mut [i16],
    src: &mut [i16],
    count: u16,
    n: u32,
    cos_tbl: &[i16],
) -> i32 {
    let mut off: i32 = 0;
    if (count as i16) > 0 {
        for slot in &mut dst[..count as usize] {
            harmonic_dft(&mut src[off as usize..], n as u16, n as i16, cos_tbl);
            *slot = src[off as usize];
            off = off.wrapping_add(n as u16 as i16 as i32);
        }
    }
    off
}

/// Walk a `count × n` matrix of harmonic coefficients, seeding
/// each row's DC term from `src` and expanding the row in place.
///
/// For row `i` the routine writes `src[i]` into word 0 of the row and then runs
/// [`harmonic_idct`] over the row with `n` points and `n`
/// coefficients. **Only the DC word is written by this function** — the rest of
/// the row is whatever the caller left there, and the transform reads all `n`
/// of them, so the caller owns the higher coefficients.
///
/// Returns the word offset one past the last row, i.e. `count · n`, which is
/// the reference's returned end pointer (a `count <= 0` returns `dst`
/// untouched).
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

/// The PRBA (pitch-refinement block average) transform: four
/// band DCTs, a 45° rotation of each output pair, and an 8-point DCT.
///
/// `scratch[i] = sat(a[i] - b[i])` over `n` words (symmetric Q15, clamped to
/// `±0x7fff`) forms the prediction residual of the log-magnitude vector. It is
/// then cut into four consecutive bands whose lengths come from `lens`; each
/// band is run through [`harmonic_dft`] asking for 6 outputs, of which only the
/// first two — the band's DC and first cosine coefficient — are kept, and the
/// band's tail from index 6 on is zeroed.
///
/// The eight kept values are read as four `(dc, c1)` pairs and rotated by 45°:
/// `dc' = dc + c1·√2`, `c1' = dc - c1·√2` in Q15 with `0xb504 = 46340` as the
/// (unsigned Q16) `√2/2`, both saturating symmetrically. A final 8-point
/// [`harmonic_dft`] over the rotated vector produces the PRBA coefficients that
/// the vector quantiser searches.
///
/// Domain: exactly four `lens`, each in `6..=56` (the DFT's reciprocal table
/// stops at 56 — SPEC §5), and `scratch` at least `sum(lens)` words long.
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
        for i in 0..n as usize {
            let d = (a[i] as i32) - (b[i] as i32);
            scratch[i] = if d > 0x7fff {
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
        harmonic_dft(&mut scratch[off..], len, 6, cos_tbl);
        out[2 * k] = scratch[off];
        out[2 * k + 1] = scratch[off + 1];
        fill16(&mut scratch[off + 6..], 0, (len as i16).wrapping_sub(6));
        off = off.wrapping_add((len as i16) as usize);
    }

    for k in 0..4usize {
        let p = (out[2 * k + 1] as i32).wrapping_mul(0xb504);
        let q = ((out[2 * k] as i32) << 16) >> 1;
        out[2 * k] = sat15(p.wrapping_add(q) >> 15);
        out[2 * k + 1] = sat15(q.wrapping_sub(p) >> 15);
    }

    harmonic_dft(out, 8, 8, cos_tbl);
}

/// Rebuild the `L` log2 spectral magnitudes from the decoded
/// PRBA vector, the higher-order coefficients and the frame gain.
///
/// This is the inverse of the encoder's amplitude analysis, and runs in four
/// stages:
///
/// 1. **PRBA inverse transform.** `prba` holds eight coded values; an 8-point
///    inverse harmonic cosine transform ([`harmonic_idct`])
///    expands them in place.
/// 2. **Radix-2 butterfly.** Each adjacent pair becomes
///    `(a + b)/2, (a − b)/2 · 0x16a08/2^16`, i.e. sum and scaled difference at
///    `1/sqrt(2) = 0xb504/2^16` (an *unsigned* Q16 constant). The
///    four sums are the four blocks' mean log-magnitudes.
/// 3. **Per-block expansion.** Block `i` covers `block_len[i]` harmonics. Its
///    first two words are seeded from the butterfly output; the remaining four
///    slots already hold the decoded higher-order coefficients, and a 6-term
///    inverse harmonic cosine transform over the block's own length turns the
///    six coefficients into `block_len[i]` log magnitudes, written back into
///    `mags`.
/// 4. **Gain restoration.** The frame's mean is removed and the coded gain put
///    back: `offset = (2·L·(gain − log2(L)/2^5) − 2·Σ block_len[i]·prba[2i]) / L`
///    ([`log2_at_q`], [`div32_half`]), and every magnitude becomes
///    `sat(mags[i] + offset)` through [`shl_sat`] on the halved Q31 forms.
///
/// `prba` and `mags` are modified in place; `out` receives the final `L` words.
///
/// Domain: `1 <= L`, `1 <= block_len[i] <= 56` (the transform's reciprocal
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

    for i in 0..4usize {
        let a = (prba[2 * i] as i32).wrapping_mul(0x8000);
        let b = (prba[2 * i + 1] as i32).wrapping_mul(0x8000);
        prba[2 * i] = high16(b.wrapping_add(a));
        let d = high16(a.wrapping_sub(b)) as i32;
        prba[2 * i + 1] = high16(d.wrapping_mul(0xb504));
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
        for i in 0..l as usize {
            let x = (mags[i] as i32).wrapping_mul(0x8000);
            out[i] = (shl_sat(x.wrapping_add(base), 1) >> 16) as i16;
        }
    }
}
