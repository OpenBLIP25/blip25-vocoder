//! The spectral-amplitude coder. Every routine here runs in either direction
//! — quantising the encoder's log magnitudes into payload fields, or
//! rebuilding them from the fields the decoder unpacked — so that both sides
//! track the same prediction state.
use crate::engine::bfp::div32;
use crate::engine::bitpack::{emit_bits, read_field_i16};
use crate::engine::fixed::{high16, shl_sat};
use crate::engine::math::{log2_at_q, log2_q};
use crate::engine::params::{band_pair_mean, triads_capped, TAG_WORDS};
use crate::engine::quant::{
    block_dft_dc, code_higher_order_coeffs, codebook_field, expand_prba_to_log_mags,
    expand_rows_idct, harmonic_dft, harmonic_idct, prba_transform, quantize_codebook64,
    quantize_coeffs_six_blocks,
};
use crate::engine::vector::{
    avg_and_extend, mean_i16, resample_lerp, scale_bias_vec, vec_add3_clamp, vsub_sat,
};

/// `0x10311470` — code (or decode) a frame's gain and then its harmonic
/// amplitudes.
///
/// Two calls in sequence:
///
/// 1. [`quantise_gain`] (`0x1031fe40`) codes the frame energy against the
///    32-entry Q11 gain codebook at `0x10382160`, using `cfg[6]` as the field
///    width and `prev[0x42]` as the one-frame predictor.
/// 2. [`code_amplitudes`] (`0x10311250`) codes the amplitude vector *relative
///    to that gain*.
///
/// **The gain travels through the `cfg` argument slot.** The original passes
/// `&param_3` — the address of its own third argument — as the gain
/// out-parameter, having saved the real `cfg` pointer in a register first.
/// `quantise_gain` writes two bytes there, so the slot ends up holding
/// `hi16(cfg_ptr) : gain`, and `code_amplitudes` reads it as an `i16`. This is
/// exactly the aliasing artefact of SPEC §4.2, and it means the *initial*
/// contents of the gain cell are the low half of a pointer: reproducing the
/// call faithfully requires `cfg[6] >= 1`, so that the codebook field always
/// overwrites the cell before it is read.
///
/// `prev` is the previous frame's parameter block — only word `0x42`, the gain
/// predictor, is written. `cur` is the block being coded. `bits`/`pos` are the
/// payload bit array and cursor.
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
    // The stack cell that is both the gain out-parameter and (in the caller's
    // frame) the `cfg` argument slot.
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

/// `0x1031fe40` — quantise (or dequantise) the frame gain, with a one-frame
/// predictor.
///
/// On the **encode** side (`encode != 0`) the gain to be coded is derived from
/// the log-magnitude vector: the mean of `mags` ([`mean_i16`], `0x103171d0`)
/// plus `log2(L)` at Q5 ([`log2_at_q`], `0x1030b1f0`) — i.e. the mean log
/// amplitude corrected for the harmonic count, so the value coded is the frame
/// energy rather than the per-harmonic level — minus half the previous frame's
/// gain, which is the predictor. Every step saturates. Mode 2 then adds
/// `0x1000`.
///
/// [`codebook_field`] (`0x1031fd80`) codes or decodes that scalar against the
/// 32-entry Q11 gain codebook at `0x10382160`, leaving the reconstructed value
/// in `gain[0]`; mode 2 removes its `0x1000` offset again afterwards.
///
/// Finally the predictor is undone — `gain = (prev + 2·gain) / 2` — the result
/// is clamped at `0x6800`, and outside mode 2 it becomes the new `*prev`. Mode
/// 2 therefore quantises without disturbing the predictor state, which is what
/// makes it usable for a trial encode.
///
/// Domain: `nmags >= 1` (a zero count faults in `mean_i16`'s divide), and
/// `nbits` at most 5 — beyond that `vq_search` runs off the end of the
/// 32-entry codebook.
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
        // The original takes the saturation limit from the second operand
        // (`mean << 16`). For a two-operand `L_add` that is indistinguishable
        // from the first — an add can only overflow when both operands share a
        // sign — so the choice is immaterial here; see the module notes.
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

/// `0x10311250` — code (or decode) a frame's spectral amplitudes.
///
/// This is the amplitude half of the payload, and it is symmetric: `encode`
/// selects the direction and every stage below runs either way.
///
/// The log-magnitude vector is coded as a *prediction residual*. The previous
/// frame's envelope in `prev[8..]` is resampled onto this frame's `L`
/// harmonics ([`resample_lerp`], `0x10311910`) and scaled by `0x5333/2^16`
/// (0.65) with a DC correction taken from the resample's own sum
/// ([`scale_bias_vec`], `0x10312400`) — that is the prediction. `L` also
/// selects a **block split**: the word at `0x103800d0 + 2·(L−9)` packs four
/// nibbles, and block `k` is `nibble_k + 2` harmonics long. The four lengths
/// sum to exactly `L` for every `L` in `9..=56`.
///
/// On encode, [`prba_transform`] (`0x10312090`) subtracts the prediction,
/// takes each block's first two DCT coefficients, rotates the pairs by 45° and
/// runs an 8-point DCT over the result; the eight PRBA coefficients that come
/// out are coded as two vector-quantised fields — 3 words at 9 bits from the
/// codebook at `0x10380130` and 4 words at 7 bits from `0x10380d30` — with
/// the leading coefficient forced to zero, since it is the frame gain and is
/// coded elsewhere. Each block's remaining four coefficients are then coded
/// against its own stride-4 codebook, at 5, 4, 4 and 3 bits. A block only two
/// harmonics long has no coefficients of its own, and its bit field is skipped
/// (read and discarded, or emitted as zero) so the bit budget stays aligned.
///
/// [`expand_prba_to_log_mags`] (`0x103121d0`) then rebuilds the `L` log
/// magnitudes from the decoded PRBA vector, block coefficients and `gain`, and
/// [`avg_and_extend`] (`0x103111b0`) averages the prediction back in and
/// edge-extends the tail out to harmonic 55.
///
/// `cfg` is the bit-allocation block: word 7 is the field width available for
/// the 9-bit PRBA vector, word 8 for the 7-bit one, and words 9..13 for the
/// four blocks. A width narrower than the codebook decimates the codebook
/// rather than the index (see [`codebook_field`]).
///
/// `cur[8..]` is used as the transform's own scratch, so it must hold the full
/// `0x38` words even when `L` is small.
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

    // Four block lengths from one packed word; the shift is a 16-bit `sar`.
    // The original's shift is a 16-bit `sar`, but only four bits are kept and
    // it runs at most three times, so a logical shift is indistinguishable —
    // mutating it does not fail. It is spelled arithmetically anyway.
    let mut packed = block_lens[(l as i16).wrapping_sub(9) as usize] as u16;
    let mut lens = [0i16; 4];
    for slot in lens.iter_mut() {
        *slot = ((packed & 0xf) as i16).wrapping_add(2);
        packed = ((packed as i16) >> 4) as u16;
    }

    let mut prba = [0i16; 8];
    if encode != 0 {
        // `scratch` and `a` are the same buffer in the original; the residual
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
                read_field_i16(bits, pos, avail);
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

    // `out` and `mags` are the same buffer: the final pass is element-wise, so
    // splitting them and stitching at `L` reproduces the aliased original.
    // (The two halves in fact agree past `L`, because the block lengths sum to
    // exactly `L` and nothing writes beyond it, so the stitch is defensive:
    // dropping it leaves the tests green.)
    let mut out = [0i16; 0x38];
    out.copy_from_slice(&cur[8..8 + 0x38]);
    let mut mags = out;
    expand_prba_to_log_mags(&mut out, l, &mut prba, &mut mags, &lens, gain, cos_tbl);
    for i in 0..0x38usize {
        cur[8 + i] = if i < l as usize { out[i] } else { mags[i] };
    }

    avg_and_extend(&mut cur[8..], &pred, l);
}

/// `0x10311fa0` — code (or decode) the log-magnitude residual, bracketing it
/// with the voicing attenuation so the quantiser only ever sees the *voiced*
/// spectrum.
///
/// [`attenuate_unvoiced_bands`] (`0x10316f40`) subtracts a level-dependent
/// log-domain offset from every harmonic in an unvoiced band. It is applied
/// in place to `cur[8..]`:
///
/// * on **encode**, once with `negate = 0` before coding — the analysis
///   spectrum is pushed down in the unvoiced bands so the quantiser spends its
///   bits on the voiced ones;
/// * always once with `negate = 1` afterwards — undoing it on the encode side
///   and *applying* it on the decode side, which is how the decoder gets the
///   unvoiced bands back at the right level.
///
/// Between them, [`code_log_mag_residual`] (`0x10311ba0`) does the actual
/// coding.
///
/// The `encode` guard on the *first* attenuation is a decode-side no-op rather
/// than a correctness requirement: on decode `code_log_mag_residual` rebuilds
/// `cur[8..]` wholesale from the payload, so anything written there beforehand
/// is discarded. Removing the guard is bit-exactly indistinguishable; removing
/// the call is not (confirmed by mutation both ways).
///
/// On encode the routine also emits **one payload bit: the low bit of a frame
/// counter** kept in `prev[0x44]`, which is then incremented. That is the
/// alternating framing bit; it costs one bit per frame and carries no
/// spectral information.
///
/// `mask` is the packed voicing bit vector (one bit per band, LSB = lowest
/// band). `cur[6]` supplies the attenuation level and `cur[2]` the harmonic
/// count from which the band count is derived.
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

/// `0x10311ba0` — code (or decode) a frame's log-magnitude residual and its
/// gain.
///
/// Where [`code_amplitudes`] predicts from the previous frame's *envelope*,
/// this routine predicts from the previous frame's *unvoiced* envelope and
/// codes the difference as six blocks of harmonic-DCT coefficients plus a
/// scalar gain. It is the second, and larger, half of the amplitude payload.
///
/// The prediction is [`unvoiced_envelope`] (`0x10311ee0`): `prev`'s magnitudes
/// attenuated according to its voicing mask, resampled onto `cur`'s `L`
/// harmonics and widened as `L` grows.
///
/// `L` is split into six blocks as evenly as it allows — with `q = L/6` and
/// `r = L mod 6`, the first `6 − r` blocks are `q` long and the last `r` are
/// `q + 1`, so the lengths sum to exactly `L`. On encode the prediction is
/// subtracted ([`vsub_sat`]) and [`block_dft_dc`] (`0x10311870`) transforms
/// each block in place and collects its DC term; a six-point harmonic DFT over
/// those six DC terms yields the block-mean vector. On decode the same
/// geometry runs backwards through [`expand_rows_idct`] (`0x103118c0`).
///
/// The block-mean vector's own DC term is the frame gain. It is coded
/// separately against the 64-entry Q11 codebook at `0x10381370`
/// ([`quantize_codebook64`], six bits), while the other five means go through
/// [`code_higher_order_coeffs`] (`0x103114d0`) and the per-block coefficients
/// through [`quantize_coeffs_six_blocks`] (`0x10311620`). For a class-3 (tone)
/// frame the gain is measured instead as [`band_pair_mean`] of the residual —
/// once before coding to form the value, once after to remove it again.
///
/// Finally the prediction is added back with [`vec_add3_clamp`]; on decode the
/// envelope tail past `L` is filled by repeating the last live harmonic, and
/// the reconstructed gain is remembered in `prev[0x42]`.
///
/// `alloc` is the per-coefficient bit allocation: its first five nibbles
/// belong to the block means and the rest to the block coefficients.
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
    unvoiced_envelope(&mut pred, l, &prev[8..], prev[2], prev[6], prev[0x45]);

    let mut means = [0i16; 6];
    let mut gain: i16 = 0;
    if encode != 0 {
        vsub_sat(&mut cur[8..], &pred, l as u16);
        if cur[0] == 3 {
            gain = band_pair_mean(&cur[8..], cur[1], band_tbl) as i16;
        }
        let off = block_dft_dc(&mut means, &mut cur[8..], split, q as u32, cos_tbl);
        block_dft_dc(
            &mut means[split as usize..],
            &mut cur[8 + off as usize..],
            6u16.wrapping_sub(split),
            (q as u32).wrapping_add(1),
            cos_tbl,
        );
        harmonic_dft(&mut means, 6, 6, cos_tbl);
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
        let idx = read_field_i16(bits, pos, 6) as i16;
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

/// `0x10311ee0` — build the unvoiced (noise) spectral envelope for one frame
/// and resample it onto `n` synthesis bins.
///
/// Three steps, all in the log-magnitude domain:
///
/// 1. [`attenuate_unvoiced_bands`] (`0x10316f40`) copies the 56 harmonic
///    magnitudes into scratch, pushing every harmonic that falls in a *voiced*
///    band down by a level-dependent offset — what is left is the noise floor.
/// 2. [`resample_lerp`] (`0x10311910`) stretches those 56 points onto `n`
///    output bins, `l` setting the phase increment, and returns the summed
///    output (the envelope's mean energy).
/// 3. [`scale_bias_vec`] (`0x10312400`) mean-removes and gain-scales the
///    result in place.
///
/// The gain ramps with the output width: `0x3333` (0.4) below 16 bins,
/// `0x599a` (0.7) from 25 up, and a straight line between — `0x3d70800·n`
/// minus `0x6660000`, taken from the high word, which is 0.4 at n = 15 and 0.7
/// at n = 25. That is a deliberate widening of the unvoiced contribution as the
/// synthesis band count grows.
///
/// Domain: `l >= 1`, or the attenuation pass writes nothing and the scratch
/// buffer is read uninitialised.
fn unvoiced_envelope(out: &mut [i16], n: i16, mags: &[i16], l: i16, level: i16, mask: i16) {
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

/// `attenuate_unvoiced_bands` with `out == inp`, as the original calls it. The
/// sweep runs downwards and reads `inp[i]` before writing `out[i]`, so a
/// snapshot of the source is equivalent to the aliased call.
fn attenuate_in_place(cur: &mut [i16], mask: i16, negate: i16) {
    let level = cur[6];
    let nbits = cur[2];
    let mut src = [0i16; TAG_WORDS];
    src.copy_from_slice(&cur[8..8 + TAG_WORDS]);
    attenuate_unvoiced_bands(&mut cur[8..], &src, mask, level, nbits, negate);
}

/// `0x10316f40` — copy a 56-harmonic magnitude vector, attenuating the
/// harmonics that fall in unvoiced bands by a fixed log-domain offset.
///
/// The offset is derived from `level` by `log2_q` (`0x1030b100`) at exponent 4:
/// `off = high16( (log2_q(level, 4) << 10) − 0x314fc01 )`, negated when
/// `negate` is non-zero. `0x314fc01` is the bias that puts a unity level at a
/// zero offset.
///
/// `nbits` is turned into a band count by `0x10312480` ([`triads_capped`]) —
/// `(nbits+2)/3` capped at 12 — and the vector is then walked **downwards**
/// from harmonic `0x37` to `0`, three harmonics per band. `mask` supplies one
/// voicing bit per band, LSB first and shifted right (arithmetically) as the
/// walk proceeds, **starting at the top band**. A set bit copies the harmonic
/// verbatim; a clear bit subtracts `off` in Q15 with the ETSI `L_sub`
/// saturation and then clamps the word to `[-0x7800, 0x77ff]` — the codec's
/// symmetric log-magnitude range, deliberately one notch inside full scale.
///
/// The top band is not three harmonics wide: it absorbs everything from
/// `3·(bands−1)` up to `0x37`.
///
/// `out` and `inp` must hold 0x38 words; `out` is only written in the swept
/// range, which reaches 0 whenever `bands >= 1`.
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
