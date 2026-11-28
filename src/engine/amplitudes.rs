//! The spectral-amplitude coders: [`code_gain_and_amplitudes`] for AMBE and
//! [`code_log_mags_with_voicing`] for IMBE. Every routine here runs in either
//! direction — quantising the encoder's log magnitudes into payload fields,
//! or rebuilding them from the fields the decoder unpacked — so that both
//! sides track the same prediction state.

use crate::engine::bfp::div32;
use crate::engine::bitpack::{emit_bits, read_field};
use crate::engine::fixed::{high16, shl_sat};
use crate::engine::math::{log2_at_q, log2_q};
use crate::engine::params::{band_pair_mean, triads_capped, TAG_WORDS};
use crate::engine::quant::{
    block_dct_dc, code_higher_order_coeffs, codebook_field, expand_prba_to_log_mags,
    expand_rows_idct, harmonic_dct, harmonic_idct, prba_transform, quantize_codebook64,
    quantize_coeffs_six_blocks,
};
use crate::engine::vector::{
    mean_i16, resample_lerp, scale_bias_vec, sum_and_extend, vec_add3_clamp, vsub_sat,
};

/// Code (or decode) an AMBE frame's gain and then its harmonic amplitudes.
///
/// Two calls in sequence:
///
/// 1. [`quantise_gain`] codes the frame energy against the 32-entry Q11 gain
///    codebook at `0x10382160`, using `cfg[6]` as the field width and
///    `prev[0x42]` as the one-frame predictor.
/// 2. [`code_amplitudes`] codes the amplitude vector *relative to that gain*.
///
/// `prev` is the previous frame's parameter block, of which the magnitudes are
/// read and only word `0x42`, the gain predictor, is written. `cur` is the
/// block being coded, `cfg` the bit-allocation descriptor, and `bits`/`pos`
/// the payload bit array and cursor. `encode` selects the direction.
///
/// The gain cell handed from the first call to the second is always written by
/// [`quantise_gain`]'s codebook field before it is read.
///
/// Reference routine: `0x10311470`.
pub(crate) fn code_gain_and_amplitudes(
    prev: &mut [i16],
    cur: &mut [i16],
    cfg: &[i16],
    bits: &mut [i16],
    pos: &mut i32,
    encode: i16,
    gain_book: &[i16],
    block_lens: &[i16],
    prba_book9: &[i16],
    prba_book7: &[i16],
    coef_books: &[i16],
    cos_tbl: &[i16],
) {
    // The reconstructed gain, handed from the first call to the second.
    let mut gain = [0i16; 1];
    {
        let mode = cur[0];
        let nmags = cur[2];
        let (chead, ctail) = cur.split_at(8);
        let _ = chead;
        quantise_gain(
            &mut gain,
            mode,
            ctail,
            nmags,
            &mut prev[0x42],
            cfg[6],
            gain_book,
            bits,
            pos,
            encode,
        );
    }
    code_amplitudes(
        prev, cur, gain[0], cfg, bits, pos, encode, block_lens, prba_book9, prba_book7, coef_books,
        cos_tbl,
    );
}

/// Quantise (or dequantise) the frame gain, with a one-frame predictor.
///
/// On the **encode** side (`encode != 0`) the value to be coded is derived from
/// the log-magnitude vector: the mean of `mags` ([`mean_i16`]) plus `log2` of
/// the harmonic count `nmags` with ten fractional bits ([`log2_at_q`] at
/// exponent 5) — on the magnitudes' Q11 scale that is `½·log2(nmags)`, so the
/// mean level is corrected for the harmonic count — minus half the previous
/// frame's gain, which is the predictor. The two adds and the rounding
/// saturate. A class-2 (silence) frame, `mode == 2`, then adds `0x1000`.
///
/// [`codebook_field`] codes or decodes that scalar against the 32-entry Q11
/// gain codebook at `0x10382160`, leaving the reconstructed value in
/// `gain[0]`; a class-2 frame has its `0x1000` offset removed again
/// afterwards.
///
/// Finally the predictor is undone — `gain = (prev + 2·gain) / 2` — the result
/// is capped at `0x6800`, and outside class 2 it becomes the new `*prev`. A
/// silence frame therefore leaves the predictor state undisturbed.
///
/// Domain: `nmags >= 1` (a zero count faults in `mean_i16`'s divide), and
/// `nbits` at most 5 — beyond that the search runs off the end of the 32-entry
/// codebook.
///
/// Reference routine: `0x1031fe40`.
fn quantise_gain(
    gain: &mut [i16],
    mode: i16,
    mags: &[i16],
    nmags: i16,
    prev: &mut i16,
    nbits: i16,
    book: &[i16],
    bits: &mut [i16],
    pos: &mut i32,
    encode: i16,
) {
    if encode != 0 {
        gain[0] = mean_i16(mags, nmags as u16) as i16;
        let lg = log2_at_q(nmags, 0xf, 5) as i16;
        // The reference takes the saturation limit from the second operand
        // (`mean << 16`). An add can only overflow when both operands share a
        // sign, so that is the same as an ordinary saturating add.
        let s1 = ((lg as i32) << 16).saturating_add((gain[0] as i32) << 16);
        let s2 = s1.saturating_sub((*prev as i32) << 15);
        let s3 = shl_sat(s2, 0);
        gain[0] = high16(s3.saturating_add(0x8000));
        if mode == 2 {
            let v = (gain[0] as i32) << 16;
            gain[0] = high16(v.saturating_add(0x1000_0000));
        }
    }

    codebook_field(gain, 1, nbits, book, nbits, 1, bits, pos, encode);

    if mode == 2 {
        gain[0] = high16(((gain[0] as i32) << 16).wrapping_sub(0x0fff_0001));
    }
    let mut g = high16(
        ((*prev as i32).wrapping_add((gain[0] as i32).wrapping_mul(2)) as u32).wrapping_shl(15)
            as i32,
    );
    if g > 0x67ff {
        g = 0x6800;
    }
    gain[0] = g;
    if mode != 2 {
        *prev = g;
    }
}

/// Word offsets, inside the 288-word coefficient-codebook blob at
/// `0x10381130`, of the four per-block codebooks: `0x10381130` (32 entries),
/// `0x10381230` (16), `0x103812b0` (16) and `0x10381330` (8), all of stride 4.
const COEF_BOOK_OFF: [usize; 4] = [0, 128, 192, 256];

/// Field widths, in bits, of those four codebooks.
const COEF_BOOK_BITS: [i16; 4] = [5, 4, 4, 3];

/// Code (or decode) an AMBE frame's spectral amplitudes.
///
/// This is the amplitude half of the AMBE payload, and it is symmetric:
/// `encode` selects the direction and every stage below runs either way.
///
/// The log-magnitude vector is coded as a *prediction residual*. The previous
/// frame's envelope in `prev[8..]` is resampled onto this frame's `L` harmonics
/// ([`resample_lerp`]) and scaled by `0x5333` (0.65 in Q15) with its mean
/// removed, the mean coming from the resample's own sum ([`scale_bias_vec`]) —
/// that is the prediction. `L` also selects a **block split**: the word at
/// `0x103800d0 + 2·(L−9)` (`block_lens`) packs four nibbles, and block `k` is
/// `nibble_k + 2` harmonics long. The four lengths sum to exactly `L` for
/// every `L` in `9..=56`.
///
/// On encode, [`prba_transform`] subtracts the prediction, takes each block's
/// first two DCT coefficients, rotates the pairs and runs an 8-point DCT over
/// the result. The eight PRBA coefficients that come out are coded as two
/// vector-quantised fields — 3 words at 9 bits from the codebook at
/// `0x10380130` and 4 words at 7 bits from `0x10380d30` — with the leading
/// coefficient forced to zero, since it is the frame gain and is coded
/// elsewhere. Each block's next coefficients, up to four, are then coded
/// against its own stride-4 codebook, at 5, 4, 4 and 3 bits. A block only two
/// harmonics long has no coefficients of its own, and its bit field is skipped (read and
/// discarded, or emitted as zero) so the bit budget stays aligned.
///
/// [`expand_prba_to_log_mags`] then rebuilds the `L` log magnitudes from the
/// quantised PRBA vector, block coefficients and `gain`, and
/// [`sum_and_extend`] adds the prediction back, saturating, and extends the
/// tail out to word 55 by repeating the last value.
///
/// `cfg` is the bit-allocation descriptor: word 7 is the field width available
/// for the 9-bit PRBA vector, word 8 for the 7-bit one, and words 9..13 for
/// the four blocks. A width narrower than the codebook decimates the codebook
/// rather than the index (see [`codebook_field`]).
///
/// `cur[8..]` is used as the transform's own scratch, so it must hold the full
/// `0x38` words even when `L` is small.
///
/// Reference routine: `0x10311250`.
fn code_amplitudes(
    prev: &[i16],
    cur: &mut [i16],
    gain: i16,
    cfg: &[i16],
    bits: &mut [i16],
    pos: &mut i32,
    encode: i16,
    block_lens: &[i16],
    prba_book9: &[i16],
    prba_book7: &[i16],
    coef_books: &[i16],
    cos_tbl: &[i16],
) {
    let l = cur[2] as u16;

    // The prediction: last frame's envelope resampled onto this frame's grid.
    let mut pred = [0i16; 56];
    let sum = resample_lerp(&mut pred, l, &prev[8..], prev[2]);
    scale_bias_vec(&mut pred, sum, l as i16, 0x5333);

    // Four block lengths from one packed word. The reference's shift is a
    // 16-bit arithmetic one; only four bits are kept each time, so a logical
    // shift would give the same lengths.
    let mut packed = block_lens[(l as i16).wrapping_sub(9) as usize] as u16;
    let mut lens = [0i16; 4];
    for slot in lens.iter_mut() {
        *slot = ((packed & 0xf) as i16).wrapping_add(2);
        packed = ((packed as i16) >> 4) as u16;
    }

    let mut prba = [0i16; 8];
    if encode != 0 {
        // `scratch` and `a` are the same buffer in the reference; the residual
        // is written element-wise so a copy of `a` is exactly equivalent.
        let mut a = [0i16; 0x38];
        a.copy_from_slice(&cur[8..8 + 0x38]);
        let lens_u: [u16; 4] = [
            lens[0] as u16,
            lens[1] as u16,
            lens[2] as u16,
            lens[3] as u16,
        ];
        prba_transform(&mut prba, &mut cur[8..], &pred, &a, l, &lens_u, cos_tbl);
    }
    // Coefficient 0 is the frame gain; it travels in its own field.
    prba[0] = 0;

    codebook_field(
        &mut prba[1..],
        3,
        cfg[7],
        prba_book9,
        9,
        3,
        bits,
        pos,
        encode,
    );
    codebook_field(
        &mut prba[4..],
        4,
        cfg[8],
        prba_book7,
        7,
        4,
        bits,
        pos,
        encode,
    );

    let mut base = 0usize;
    for k in 0..4usize {
        let coeffs = lens[k].wrapping_sub(2);
        let avail = cfg[9 + k];
        if coeffs < 1 {
            if encode == 0 {
                read_field(bits, pos, avail);
            } else {
                let mut cur_pos = *pos as usize;
                emit_bits(&mut cur_pos, bits, avail, 0);
                *pos = cur_pos as i32;
            }
        } else {
            let nwords = if coeffs > 4 { 4 } else { coeffs } as u16;
            codebook_field(
                &mut cur[8 + base + 2..],
                nwords,
                avail,
                &coef_books[COEF_BOOK_OFF[k]..],
                COEF_BOOK_BITS[k],
                4,
                bits,
                pos,
                encode,
            );
        }
        base = base.wrapping_add(lens[k] as usize);
    }

    // `out` and `mags` are the same buffer in the reference. The final pass
    // is element-wise, so splitting them and stitching at `L` reproduces the
    // aliased call. (The two halves in fact agree past `L`, because the block
    // lengths sum to exactly `L` and nothing writes beyond it.)
    let mut out = [0i16; 0x38];
    out.copy_from_slice(&cur[8..8 + 0x38]);
    let mut mags = out;
    expand_prba_to_log_mags(&mut out, l, &mut prba, &mut mags, &lens, gain, cos_tbl);
    for i in 0..0x38usize {
        cur[8 + i] = if i < l as usize { out[i] } else { mags[i] };
    }

    sum_and_extend(&mut cur[8..], &pred, l);
}

/// Code (or decode) an IMBE frame's log magnitudes, bracketing the coder with
/// the voicing-dependent offset.
///
/// [`attenuate_unvoiced_bands`] subtracts a log-domain offset, derived from the
/// fundamental, from every harmonic in a band whose voicing bit is clear. It
/// is applied in place to `cur[8..]`:
///
/// * on **encode**, once with `negate = 0` before coding, so the quantiser sees
///   the magnitudes with the offset taken out of the unvoiced bands;
/// * always once with `negate = 1` afterwards — undoing it on the encode side
///   and *applying* the opposite offset on the decode side, which is how the
///   decoder gets the unvoiced bands back at the right level.
///
/// Between them, [`code_log_mag_residual`] does the actual coding.
///
/// The `encode` guard on the *first* call is not needed for correctness: on
/// decode `code_log_mag_residual` rebuilds `cur[8..]` wholesale from the
/// payload, so anything written there beforehand is discarded.
///
/// On encode the routine also emits **one payload bit: the low bit of a frame
/// counter** kept in `prev[0x44]`, which is then incremented. That is the
/// frame's final, alternating bit; it carries no spectral information. On
/// decode the bit is not read.
///
/// `mask` is the packed band voicing bits, one per three-harmonic band; bit 0
/// belongs to the *top* band. `cur[6]` (`w0`) supplies the offset and `cur[2]`
/// the harmonic count from which the band count is derived. `alloc` is the
/// per-coefficient bit allocation
/// ([`unpack_nibbles`](crate::engine::bitpack::unpack_nibbles)); `weight` and
/// `loading` are the scalar quantiser's tables, `gain_book` the 64-entry gain
/// codebook, and `band_tbl` / `cos_tbl` the blob at `0x1037f978`.
///
/// Reference routine: `0x10311fa0`.
pub(crate) fn code_log_mags_with_voicing(
    prev: &mut [i16],
    cur: &mut [i16],
    mask: i16,
    alloc: &[u16],
    bits: &mut [i16],
    pos: &mut i32,
    encode: i16,
    gain_book: &[i16],
    weight: &[i16],
    loading: &[i16],
    band_tbl: &[i16],
    cos_tbl: &[i16],
) {
    if encode != 0 {
        attenuate_in_place(cur, mask, 0);
    }

    code_log_mag_residual(
        bits, pos, prev, cur, alloc, encode, gain_book, weight, loading, band_tbl, cos_tbl,
    );

    attenuate_in_place(cur, mask, 1);

    if encode != 0 {
        let mut cursor = *pos as usize;
        emit_bits(&mut cursor, bits, 1, prev[0x44] & 1);
        *pos = cursor as i32;
        prev[0x44] = prev[0x44].wrapping_add(1);
    }
}

/// Code (or decode) an IMBE frame's log-magnitude residual and its gain.
///
/// The magnitudes are coded as a residual against a prediction from the
/// previous frame ([`predict_log_mags`]): `prev`'s magnitudes, offset
/// according to its voicing mask, resampled onto `cur`'s `L` harmonics and
/// scaled.
///
/// `L` is split into six blocks as evenly as it allows — with `q = L/6` and
/// `r = L mod 6`, the first `6 − r` blocks are `q` long and the last `r` are
/// `q + 1`, so the lengths sum to exactly `L`. On encode the prediction is
/// subtracted ([`vsub_sat`]) and [`block_dct_dc`] transforms each block in
/// place and collects its DC term; a six-point [`harmonic_dct`] over those six
/// DC terms yields the block-mean vector. Decoding runs the same geometry
/// backwards through [`harmonic_idct`] and [`expand_rows_idct`]; the encoder
/// runs that half too, so both sides hold the same quantised magnitudes.
///
/// The block-mean vector's own DC term is the frame gain. It is coded
/// separately against the 64-entry Q11 codebook at `0x10381370`
/// ([`quantize_codebook64`], six bits, placed after the coefficients), while
/// the other five means go through [`code_higher_order_coeffs`] and the per-block
/// coefficients through [`quantize_coeffs_six_blocks`]. For a class-3 (tone)
/// frame the encoder instead measures the gain as [`band_pair_mean`] of the
/// residual at the slots of the tone named by `cur[1]`, less the same mean of
/// the reconstruction.
///
/// Finally the prediction and the gain are added back with
/// [`vec_add3_clamp`]; on decode the tail past `L` is filled by repeating the
/// last live harmonic. The reconstructed gain is stored in `prev[0x42]`.
///
/// `alloc` is the per-coefficient bit allocation: its first five entries
/// belong to the block means and the rest to the block coefficients.
///
/// Reference routine: `0x10311ba0`.
fn code_log_mag_residual(
    bits: &mut [i16],
    pos: &mut i32,
    prev: &mut [i16],
    cur: &mut [i16],
    alloc: &[u16],
    encode: i16,
    gain_book: &[i16],
    weight: &[i16],
    loading: &[i16],
    band_tbl: &[i16],
    cos_tbl: &[i16],
) {
    let l = cur[2];
    let q = div32(l as i32, 6) as u16;
    // `6·(q+1) − L` is `6 − (L mod 6)`: the count of short blocks, and equally
    // the index at which the long ones start.
    let split = (((q as u32).wrapping_mul(3).wrapping_add(3)).wrapping_mul(2))
        .wrapping_sub(l as u16 as u32) as u16;

    let mut pred = [0i16; 56];
    predict_log_mags(&mut pred, l, &prev[8..], prev[2], prev[6], prev[0x45]);

    let mut means = [0i16; 6];
    let mut gain: i16 = 0;
    if encode != 0 {
        vsub_sat(&mut cur[8..], &pred, l as u16);
        if cur[0] == 3 {
            gain = band_pair_mean(&cur[8..], cur[1], band_tbl) as i16;
        }
        let off = block_dct_dc(&mut means, &mut cur[8..], split, q as u32, cos_tbl);
        block_dct_dc(
            &mut means[split as usize..],
            &mut cur[8 + off as usize..],
            6u16.wrapping_sub(split),
            (q as u32).wrapping_add(1),
            cos_tbl,
        );
        harmonic_dct(&mut means, 6, 6, cos_tbl);
        if cur[0] != 3 {
            gain = means[0];
        }
    }
    means[0] = 0;

    let nbits: [u16; 5] = [alloc[0], alloc[1], alloc[2], alloc[3], alloc[4]];
    code_higher_order_coeffs(bits, pos, &nbits, &mut means, encode != 0);
    quantize_coeffs_six_blocks(bits, pos, &mut cur[8..], alloc, l, encode, weight, loading);

    harmonic_idct(&mut means, 6, 6, cos_tbl);
    let off = expand_rows_idct(&mut cur[8..], &means, split as i16, q as i16, cos_tbl);
    expand_rows_idct(
        &mut cur[8 + off..],
        &means[split as usize..],
        (6i32 - split as i32) as i16,
        (q as i16).wrapping_add(1),
        cos_tbl,
    );

    if encode == 0 {
        let idx = read_field(bits, pos, 6) as i16;
        gain = gain_book[idx as usize];
    } else {
        if cur[0] == 3 {
            gain = gain.wrapping_sub(band_pair_mean(&cur[8..], cur[1], band_tbl) as i16);
        }
        let idx = quantize_codebook64(&mut gain);
        let mut cursor = *pos as usize;
        emit_bits(&mut cursor, bits, 6, idx);
        *pos = cursor as i32;
    }

    vec_add3_clamp(&mut cur[8..], &pred, l as u16, gain);

    if encode == 0 && l < 0x38 {
        // Overlapping forward copy: the last live harmonic is replicated.
        for i in 0..(0x38u16.wrapping_sub(l as u16)) as usize {
            cur[8 + l as usize + i] = cur[7 + l as usize + i];
        }
    }
    prev[0x42] = gain;
}

/// Build the IMBE magnitude prediction from the previous frame and resample it
/// onto `n` harmonics.
///
/// Three steps, all in the log-magnitude domain:
///
/// 1. [`attenuate_unvoiced_bands`] copies the previous frame's 56 magnitudes
///    `mags` into scratch, offsetting every harmonic in a band whose bit in
///    `mask` is clear by an amount derived from `level` (the previous frame's
///    `w0`).
/// 2. [`resample_lerp`] stretches those points onto `n` output harmonics in
///    steps of `l / n`, `l` being the previous harmonic count, and returns the
///    summed output.
/// 3. [`scale_bias_vec`] removes the mean and scales the result in place.
///
/// The scale ramps with `n`: `0x3333` (0.4 in Q15) below 16 harmonics,
/// `0x599a` (0.7) from 25 up, and a straight line between — `0x3d70800·n`
/// minus `0x6660000`, taken from the high word, which is 0.4 at `n = 15` and
/// 0.7 at `n = 25`.
///
/// Domain: `l >= 1`, or the first step writes nothing and the reference reads
/// its scratch buffer uninitialised.
///
/// Reference routine: `0x10311ee0`.
fn predict_log_mags(out: &mut [i16], n: i16, mags: &[i16], l: i16, level: i16, mask: i16) {
    let mut scratch = [0i16; 0x38];
    attenuate_unvoiced_bands(&mut scratch, mags, mask, level, l, 0);
    let sum = resample_lerp(out, n as u16, &scratch, l);
    let coef: i16 = if n < 0x10 {
        0x3333
    } else if n < 0x19 {
        high16((n as i32).wrapping_mul(0x3d7_0800).wrapping_sub(0x666_0000))
    } else {
        0x599a
    };
    scale_bias_vec(out, sum, n, coef);
}

/// [`attenuate_unvoiced_bands`] over `cur`'s own magnitudes, with the offset
/// taken from `cur[6]` and the band count from `cur[2]`. The reference passes
/// the same buffer as source and destination; the sweep reads `inp[i]` before
/// writing `out[i]`, so a snapshot of the source is equivalent.
fn attenuate_in_place(cur: &mut [i16], mask: i16, negate: i16) {
    let level = cur[6];
    let nbits = cur[2];
    let mut src = [0i16; TAG_WORDS];
    src.copy_from_slice(&cur[8..8 + TAG_WORDS]);
    attenuate_unvoiced_bands(&mut cur[8..], &src, mask, level, nbits, negate);
}

/// Copy a 56-harmonic magnitude vector, subtracting a fixed log-domain offset
/// from the harmonics of every band whose voicing bit is clear.
///
/// The offset is derived from `level`, which callers set to the block's
/// fundamental `w0`, by [`log2_q`] at exponent 4:
/// `off = high16((log2_q(level, 4) << 10) − 0x314fc01)`, negated when `negate`
/// is non-zero: `log2(level · 2^-11) − 0.7705` with ten fractional bits. The
/// offset is not zero at a unity argument; it crosses zero where
/// `level@4` is about 1.706.
///
/// `nbits` — the harmonic count — is turned into a band count by
/// [`triads_capped`], and the vector is then walked **downwards** from
/// harmonic `0x37` to `0`, three harmonics per band. `mask` supplies one
/// voicing bit per band, taken from bit 0 upwards (the shift is arithmetic) as
/// the walk proceeds, so **bit 0 belongs to the top band**. A set bit copies
/// the harmonic verbatim; a clear bit subtracts `off` with saturation and then
/// clamps the word to `[-0x7800, 0x77ff]`, the codec's log-magnitude range.
///
/// The top band is not three harmonics wide: it absorbs everything from
/// `3·(bands−1)` up to `0x37`.
///
/// `out` and `inp` must hold 0x38 words. Nothing is written when the band
/// count is zero; otherwise the whole vector is.
///
/// Reference routine: `0x10316f40`.
fn attenuate_unvoiced_bands(
    out: &mut [i16],
    inp: &[i16],
    mask: i16,
    level: i16,
    nbits: i16,
    negate: i16,
) {
    let l = log2_q(level, 4);
    let mut off = high16((l.wrapping_shl(10)).wrapping_sub(0x0314_fc01));
    if negate != 0 {
        off = off.wrapping_neg();
    }

    let mut bands = triads_capped(nbits).wrapping_sub(1);
    if bands < 0 {
        return;
    }

    let mut m = mask;
    let mut lo = (bands as i32) * 3;
    let mut idx: i16 = 0x37;
    let mut cur: i32 = 0x37;
    loop {
        let voiced = (m & 1) != 0;
        m >>= 1;
        while lo <= cur {
            let mut v = inp[cur as usize];
            if !voiced {
                let r = ((v as i32) << 16).saturating_sub((off as i32) << 16);
                v = high16(r);
                v = v.clamp(-0x7800, 0x77ff);
            }
            idx = idx.wrapping_sub(1);
            out[cur as usize] = v;
            cur = idx as i32;
        }
        bands = bands.wrapping_sub(1);
        lo -= 3;
        if bands < 0 {
            return;
        }
    }
}
