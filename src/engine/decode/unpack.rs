//! Payload unpacking: one frame's bits to a parameter block, for each rate.
use crate::engine::amplitudes::{code_gain_and_amplitudes, code_log_mags_with_voicing};
use crate::engine::bfp::div32;
use crate::engine::bitpack::{
    ambe_bit_alloc, frame_bit_permute, imbe_bit_alloc, imbe_deinterleave, pack_bits_i16,
    read_field, unpack_nibbles,
};
use crate::engine::decode::conceal::{first_half_params, suppress_spectral_peaks};
use crate::engine::decode::state::{
    C_ERROR_RATE, C_ERR_COUNTS, C_ERR_SMOOTHED, C_ERR_TOTAL, PREV_STATUS, PREV_TONE_HIST,
    PREV_TRACK,
};
use crate::engine::decode::tone::{decode_tone_frame, detect_tone_frame};
use crate::engine::decode::voicing::{
    map_voicing_bits, voiced_offset, voicing_decision, voicing_from_table,
};
use crate::engine::fixed::{read_i32, shl16, write_i32};
use crate::engine::params::{
    copy_params_padded, expand_dibits, fundamental_from_log2, gather_dibits, set_pitch_params,
    split_offset_code, triads_capped, voicing_pattern, P_CLASS, P_L, P_OFFS, P_TONE_CODE, P_VOICE,
    P_W0,
};
use crate::engine::vector::copy16;

/// Decode one AMBE half-rate frame's payload into a parameter block.
///
/// `cur` receives the frame's parameters, which the second half-frame is
/// synthesised from, and `synth` those of the first half-frame; `prev` is the
/// previous decoded frame.
///
/// The first six payload bits are peeked without advancing the cursor
/// ([`pack_bits_i16`]) and sort the frame into four classes:
///
/// | code | class | meaning |
/// |---|---|---|
/// | `0x3f` | 3 | signalling tone |
/// | `0x3e` | 2 | silence / comfort noise |
/// | `< 0x3c` | 1 | ordinary speech |
/// | `0x3c`, `0x3d` | 0 | rejected, returns 4 |
///
/// The peek is taken in channel order, where a speech frame's first six bits
/// are the top four bits of the pitch field followed by the top two of the
/// voicing index ([`frame_bit_permute`]). A code below `0x3c` is therefore a
/// 7-bit pitch code below 120.
///
/// **Bit allocation first.** `alloc` is the 13-word allocation descriptor. A
/// zero word 0 marks an IMBE descriptor, which is simply rebuilt as one
/// ([`imbe_bit_alloc`]); otherwise it is rebuilt for the AMBE sub-mode
/// `0x31 - table[rate]`, where the seven-entry table at `0x1037fd78` holds the
/// payload sizes `0x31, 0x30, 0x2f, 0x2e, 0x2d, 0x2d, 0x2d` — i.e. sub-modes
/// `0, 1, 2, 3, 4, 4, 4`, the five allocations of [`ambe_bit_alloc`] with the
/// last repeated.
///
/// **Speech and silence (classes 1 and 2).** The frame is de-interleaved in
/// place by [`frame_bit_permute`] and then parsed in field order:
///
/// 1. `b1` bits: the pitch code;
/// 2. `b0` bits: an index into the pre-baked voicing patterns
///    ([`voicing_from_table`]), which writes the dibit words of *both* blocks.
///    Class 2 clears them instead;
/// 3. [`split_offset_code`] accepts when neither block has a voiced band
///    (low dibit bit) and at least one has a pulsed band (high dibit bit).
///    Such a frame needs no pitch, and the pitch code is taken apart into
///    the two blocks' word 7, which places their pulses; both blocks are
///    then forced to `w0 = 0x1079`, `L = 0x38`. Otherwise both word 7s are
///    zeroed, the code is an ordinary pitch, and [`fundamental_from_lag`]
///    turns it into `w0` and `L`;
/// 4. the gain and amplitude coder ([`code_gain_and_amplitudes`]) consumes the
///    rest of the payload;
/// 5. [`suppress_spectral_peaks`] post-processes the envelope.
///
/// **Tone (class 3).** [`decode_tone_frame`] does the whole frame, reading it
/// in channel order. A non-zero status is returned straight to the caller.
///
/// **Tail, common to every accepted frame.** [`first_half_params`] completes
/// `synth` and [`copy_params_padded`] promotes `cur` to `prev`. The counter
/// `prev[PREV_TRACK]` is set to −3 on every exit, including the rejected
/// ones; only the IMBE decoder counts with it.
///
/// Returns 0 on success or 4 for a rejected frame: a reserved code, or a tone
/// frame the tone decoder refused.
///
/// Domain: `alloc[0] != 0` (an AMBE descriptor) for classes 1–3 —
/// [`frame_bit_permute`]'s fixed 35-bit first pass and [`decode_tone_frame`]'s
/// eight-word repeat buffer both overrun on the 88-bit IMBE descriptor. `rate`
/// indexes the sub-mode table and must be in `0..=6`. `bits` must hold at
/// least `alloc[2]` payload bits.
///
/// Reference routine: `0x1030ba70`.
pub(crate) fn decode_frame_ambe(
    cur: &mut [i16],
    synth: &mut [i16],
    prev: &mut [i16],
    bits: &mut [i16],
    rate: i16,
    ctrl: &[i16],
    alloc: &mut [i16; 13],
    allow_high: i16,
    submode_tbl: &[i16],
    voicing_tbl: &[u32],
    gain_book: &[i16],
    block_lens: &[i16],
    prba_book9: &[i16],
    prba_book7: &[i16],
    coef_books: &[i16],
    blob: &[i16],
) -> i16 {
    if alloc[0] == 0 {
        imbe_bit_alloc(alloc);
    } else {
        // The table entry is read *unsigned*; the subtraction is 32-bit and the
        // callee clamps the result into 0..=4.
        let sub = 0x31i32.wrapping_sub(submode_tbl[rate as i32 as usize] as u16 as i32);
        ambe_bit_alloc(alloc, sub as i16);
    }

    let mut pos: i32 = 0;
    // A peek: `pack_bits_i16` does not move the cursor.
    let code = pack_bits_i16(bits, 6) as i16;

    let class: i16 = if code as u16 == 0x3f {
        3
    } else if code as u16 == 0x3e {
        2
    } else {
        (code < 0x3c) as i16
    };

    if class <= 0 {
        prev[PREV_TRACK] = -3;
        return 4;
    }

    if class <= 2 {
        synth[P_CLASS] = class;
        cur[P_CLASS] = class;
        synth[P_TONE_CODE] = 0xff;
        cur[P_TONE_CODE] = 0xff;

        frame_bit_permute(bits, &alloc[..], 1);

        let mut lag = read_field(bits, &mut pos, alloc[5]) as i16;
        let vidx = read_field(bits, &mut pos, alloc[4]) as i16;

        {
            let mut m_synth = read_i32(synth, P_VOICE) as u32;
            let mut m_cur = read_i32(cur, P_VOICE) as u32;
            voicing_from_table(
                class,
                &mut m_synth,
                &mut m_cur,
                vidx,
                alloc[4] as u16 as i32,
                voicing_tbl,
            );
            write_i32(synth, P_VOICE, m_synth as i32);
            write_i32(cur, P_VOICE, m_cur as i32);
        }

        // With `enable == 0`, as here, `split_offset_code` only reads
        // the code, so the pitch conversion below sees the field as read.
        let split = split_offset_code(&mut lag, synth, cur, 0, 0, alloc[5] as u16 as u32, 0);

        if split != 0 {
            // The two writes into `synth` have no effect: `first_half_params`
            // rewrites `synth[2]` and `synth[6]` on every one of its paths
            // before anything reads them, and nothing between here and there
            // touches those two words. They are kept because the reference
            // makes them; the matching writes into `cur` do matter.
            synth[P_W0] = 0x1079;
            cur[P_W0] = 0x1079;
            synth[P_L] = 0x38;
            cur[P_L] = 0x38;
        } else {
            let mode = cur[P_CLASS];
            let (lo, hi) = cur.split_at_mut(P_W0);
            fundamental_from_lag(mode, &mut hi[0], &mut lo[P_L], lag, alloc[5], allow_high);
        }

        code_gain_and_amplitudes(
            prev,
            cur,
            &alloc[..],
            bits,
            &mut pos,
            0,
            gain_book,
            block_lens,
            prba_book9,
            prba_book7,
            coef_books,
            blob,
        );
        suppress_spectral_peaks(cur, prev, ctrl[C_ERR_TOTAL], ctrl[C_ERROR_RATE]);
    } else {
        let status = decode_tone_frame(cur, synth, bits, &mut pos, &alloc[..], blob);
        if status != 0 {
            prev[PREV_TRACK] = -3;
            return status;
        }
    }

    first_half_params(synth, cur, prev);
    copy_params_padded(prev, cur, 0);
    prev[PREV_TRACK] = -3;
    0
}

/// Decode one IMBE frame's payload into a parameter block.
///
/// `cur` receives the frame's parameters, which the second half-frame is
/// synthesised from, and `synth` those of the first half-frame; `prev` is the
/// previous decoded frame, followed by the decoder's trackers.
///
/// The 88-bit payload has no frame-type code; instead its leading pitch field
/// doubles as the sanity check. The **top 6 bits** are peeked first
/// ([`pack_bits_i16`]) and a value of `0x34` or more — a pitch code of 208 or
/// more — rejects the frame: `prev[PREV_STATUS]` becomes `0xffff` and the call
/// returns 4 without touching either parameter block.
///
/// Once accepted:
///
/// 1. the coarse 6-bit pitch is scaled back up to the field's full width
///    (`<< (alloc[5] - 6)`, a 16-bit shift) and run through
///    [`set_pitch_params`] to get a provisional *L*;
/// 2. that *L* drives [`unpack_nibbles`], which reads the per-field bit
///    allocation out of the packed table at `0x10381428`, and then
///    [`imbe_deinterleave`] puts the payload into field order in place;
/// 3. the pitch is re-read at full width from the de-interleaved payload and
///    `set_pitch_params` is applied again — this is the *L* everything
///    downstream uses;
/// 4. `triads_capped(L)` bits of voicing field follow, one per band of three
///    harmonics, the lowest band first.
///
/// `prev[PREV_STATUS]` records the frame as `pitch << 8 | voicing`, the
/// voicing field first shifted right down to 8 bits when it is wider.
///
/// **An all-zero voicing field** takes its dibit pattern from the pitch code
/// and a counter. `prev[PREV_TRACK]` is kept within `[-3, 10]`: a pitch code
/// whose low byte satisfies `& 0x7c == 0x18`, or one in `0x80..0xb8`, counts
/// it *down*, anything else counts it *up*. While the count (as it stood
/// before this frame) is positive, or the pitch is outside `0x80..0xb8`, the
/// voicing codebook is indexed at `0x38`, which with a zero field is the
/// all-unvoiced pattern; once the count is zero or negative and the pitch is
/// inside that range the index becomes `pitch - 0x80`, one of the 56 pre-baked
/// patterns of [`voicing_pattern`]. A non-zero voicing field does not touch
/// the counter and indexes at `field + 0x38`, first folded onto eight fixed
/// frequency bands ([`map_voicing_bits`]) when there are more than eight.
///
/// The index is expanded by [`voicing_pattern`] — whose bit count is the
/// triad count, or 8 after folding — against the previous frame's dibits
/// ([`gather_dibits`]) and written into both blocks by [`expand_dibits`]: the
/// half combined with the previous frame goes to `synth`, the fresh half to
/// `cur`. Two chained [`voiced_offset`] calls then derive each block's word 7
/// from the block before it.
///
/// The rest is the spectral coder ([`code_log_mags_with_voicing`]), the
/// error-driven voicing override ([`voicing_decision`], which updates the band
/// mask in place), peak suppression, the signalling-tone detector
/// ([`detect_tone_frame`]) over the three most recent status words — the
/// history is shifted down one place at the very top of the call — and the
/// same [`first_half_params`] / [`copy_params_padded`] tail as the AMBE
/// decoder. `cur[0]` is forced back to 1 after the tone detector, so a
/// detected tone changes `cur[1]`/`cur[3]` but never the frame class.
///
/// Returns 0, or 4 when the pitch field was out of range.
///
/// Domain: `alloc[0] == 0` (an IMBE descriptor) — [`imbe_deinterleave`] is
/// IMBE-only. For [`detect_tone_frame`] to match the reference `L` must be at
/// least 24: the reference leaves its scratch beyond `L` uninitialised (here
/// it is zero) while the dual-tone table can name harmonic 23.
///
/// Reference routine: `0x1030bfd0`.
pub(crate) fn decode_frame_imbe(
    cur: &mut [i16],
    synth: &mut [i16],
    prev: &mut [i16],
    bits: &mut [i16],
    voffs: i16,
    ctrl: &[i16],
    alloc: &mut [i16; 13],
    mant: i16,
    exp: i16,
    nib_tbl: &[i16],
    gain_book: &[i16],
    weight: &[i16],
    loading: &[i16],
    codewords: &[u16],
    blob: &[i16],
) -> i16 {
    if alloc[0] == 0 {
        imbe_bit_alloc(alloc);
    } else {
        ambe_bit_alloc(alloc, 0);
    }

    let mut pos: i32 = 0;
    let coarse = pack_bits_i16(bits, 6);

    // Age the three-word status history by one frame: a two-word
    // overlapping forward copy.
    {
        let src = [prev[PREV_TONE_HIST + 1], prev[PREV_TONE_HIST + 2]];
        copy16(&mut prev[PREV_TONE_HIST..], &src, 2);
    }

    if (coarse as i16) >= 0x34 {
        prev[PREV_STATUS] = -1;
        return 4;
    }

    synth[P_CLASS] = 1;
    cur[P_CLASS] = 1;
    synth[P_TONE_CODE] = 0xff;
    cur[P_TONE_CODE] = 0xff;

    let widen = (alloc[5] as i32).wrapping_sub(6);
    set_pitch_params(cur, shl16(coarse, widen as u32) as i16);

    // The per-field bit allocation for this harmonic count.
    let mut hbits = [0u16; 56];
    unpack_nibbles(&mut hbits, cur[P_L], nib_tbl);
    let mut hbits_i = [0i16; 56];
    for (d, &v) in hbits_i.iter_mut().zip(hbits.iter()) {
        *d = v as i16;
    }
    imbe_deinterleave(bits, cur[P_L], &hbits_i, &alloc[..]);

    let pitch = { read_field(bits, &mut pos, alloc[5]) as u32 };
    set_pitch_params(cur, pitch as i16);

    let triads = triads_capped(cur[P_L]);
    let vfield = { read_field(bits, &mut pos, triads) };

    // The status word packs the pitch against the voicing field narrowed to a
    // byte. The narrowing is an arithmetic shift of the sign-extended field.
    let mut vnarrow = vfield as i16 as i32;
    if triads > 8 {
        vnarrow >>= (triads as i32 - 8) as u32 & 0x1f;
    }
    prev[PREV_STATUS] = ((pitch << 8) as i32).wrapping_add(vnarrow) as u16 as i16;

    let mut mask: u16 = vfield;

    // `idx` is the voicing-codebook index and `nb` the triad count that reaches
    // `voicing_pattern` as its third argument.
    let idx: i32;
    let mut nb = triads;
    if vfield == 0 {
        let track = prev[PREV_TRACK];
        let below = (pitch as u16).wrapping_sub(0x80);
        idx = if track > 0 || below > 0x37 {
            0x38
        } else {
            below as i32
        };

        let suspicious = ((pitch as u8) & 0x7c) == 0x18
            || ((pitch as u16 as i16) >= 0x80 && (pitch as u16 as i16) < 0xb8);
        if suspicious {
            if track > -3 {
                prev[PREV_TRACK] = track.wrapping_sub(1);
            }
        } else if track < 10 {
            prev[PREV_TRACK] = track.wrapping_add(1);
        }
    } else if triads > 8 {
        let folded = map_voicing_bits(vfield as i16, triads as i32, cur[P_L]);
        idx = (folded as u16 as i32).wrapping_add(0x38);
        nb = 8;
    } else {
        idx = (vfield as i32).wrapping_add(0x38);
    }

    let dibits = gather_dibits((read_i32(prev, P_VOICE) as u32) as i32) as u16 as u32;
    let pattern = voicing_pattern(idx as i16, dibits, nb);

    {
        let mut m_synth = read_i32(synth, P_VOICE) as u32;
        let mut m_cur = read_i32(cur, P_VOICE) as u32;
        expand_dibits(&mut m_synth, &mut m_cur, pattern);
        write_i32(synth, P_VOICE, m_synth as i32);
        write_i32(cur, P_VOICE, m_cur as i32);
    }

    let synth_mask = read_i32(synth, P_VOICE) as u32;
    voiced_offset(
        &mut synth[P_OFFS],
        synth_mask,
        prev[P_OFFS],
        read_i32(prev, P_VOICE) as u32,
        voffs,
    );
    let synth_offs = synth[P_OFFS];
    let cur_mask = read_i32(cur, P_VOICE) as u32;
    voiced_offset(&mut cur[P_OFFS], cur_mask, synth_offs, synth_mask, voffs);

    code_log_mags_with_voicing(
        prev,
        cur,
        mask as i16,
        &hbits,
        bits,
        &mut pos,
        0,
        gain_book,
        weight,
        loading,
        blob,
        blob,
    );

    voicing_decision(
        cur,
        synth,
        prev,
        &mut mask,
        ctrl[C_ERR_SMOOTHED],
        ctrl[C_ERR_TOTAL],
        &ctrl[C_ERR_COUNTS..],
        mant,
        exp,
    );

    suppress_spectral_peaks(cur, prev, ctrl[C_ERR_TOTAL], ctrl[C_ERROR_RATE]);

    {
        let prev_code = prev[P_TONE_CODE];
        let mut hist = [0i16; 3];
        hist.copy_from_slice(&prev[PREV_TONE_HIST..PREV_TONE_HIST + 3]);
        detect_tone_frame(cur, prev_code, &hist, blob, codewords);
    }

    // The detector may have set the class to 3; it is forced back to 1.
    // UNVERIFIED: no payload has been found that makes the detector accept —
    // it needs a decoded envelope whose loudest harmonic carries 99 % of the
    // frame's energy, which cannot be steered through the bit stream — so
    // neither this write nor the exact three-word history window handed to
    // `detect_tone_frame` is exercised by a decoded frame.
    cur[P_CLASS] = 1;
    first_half_params(synth, cur, prev);
    copy_params_padded(prev, cur, mask as i16);
    0
}

/// Turn the AMBE pitch code into the fundamental `w0` and the harmonic count
/// `L`.
///
/// `mode` is the frame class. For anything but 1 — the caller's other class
/// is 2, silence — this just writes the defaults `w0 = 0x4027`, `L = 0xf` and
/// returns.
///
/// For a speech frame the code `lag` is turned into a base-2 logarithm and
/// handed to [`fundamental_from_log2`]. `win` is the width of the pitch field,
/// whose speech codes number `0x3c << (win − 6)` (120 for the 7-bit field).
/// The code is taken at the centre of its cell — `2·lag + 1` — scaled by
/// `0x2a52` and divided by twice that code count ([`div32`]); the Q12
/// quotient is subtracted from `-0x44fd` to give the Q12 log2 pitch the
/// helper expects. A larger code is a lower fundamental.
///
/// Note the divisor is formed in **16-bit** arithmetic: `0x3c << k` wraps, so
/// `k >= 13` yields a zero divisor and faults inside `div32`. `k` is
/// `(win − 6) & 0x1f`.
///
/// Reference routine: `0x10310ff0`.
fn fundamental_from_lag(mode: i16, w0: &mut i16, l: &mut i16, lag: i16, win: i16, allow_high: i16) {
    if mode != 1 {
        *w0 = 0x4027;
        *l = 0xf;
        return;
    }
    let k = ((win as i32).wrapping_sub(6) as u32) & 0x1f;
    let den = (if k >= 16 { 0u16 } else { 0x3cu16 << k }).wrapping_mul(2) as i16;
    let num = (lag.wrapping_mul(2).wrapping_add(1) as i32).wrapping_mul(0x2a52);
    let q = div32(num, den) as i16;
    let log_pitch = (0xbb03u16 as i16).wrapping_sub(q);
    fundamental_from_log2(w0, l, log_pitch, allow_high);
}
