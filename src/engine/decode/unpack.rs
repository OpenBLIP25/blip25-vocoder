//! Payload unpacking: one frame's bits to a parameter block, for each rate.
use crate::engine::amplitudes::{code_gain_and_amplitudes, code_log_mags_with_voicing};
use crate::engine::bfp::div32;
use crate::engine::bitpack::{
    ambe_bit_alloc, frame_bit_permute, imbe_bit_alloc, pack_bits_i16, pack_imbe_frame, read_field,
    unpack_nibbles,
};
use crate::engine::decode::conceal::{select_repeat_params, suppress_spectral_peaks};
use crate::engine::decode::state::{
    C_CFG, C_ERROR_RATE, C_FRAMES, C_THRESH, PREV_STATUS, PREV_TONE_HIST, PREV_TRACK,
};
use crate::engine::decode::tone::{decode_tone_frame, detect_tone_frame};
use crate::engine::decode::voicing::{
    map_voicing_bits, voiced_offset, voicing_decision, voicing_from_table,
};
use crate::engine::fixed::{read_i32, shl16, write_i32};
use crate::engine::params::{
    copy_params_padded, expand_dibits, fundamental_from_log2, gather_dibits, set_pitch_params,
    split_voiced_freq_code, triads_capped, voicing_pattern, P_CLASS, P_L, P_OFFS, P_TAG, P_VOICE,
    P_W0,
};
use crate::engine::vector::copy16;

/// `0x1030ba70` — decode one AMBE half-rate frame's payload into a parameter
/// block.
///
/// The 49-bit payload opens with a **6-bit frame-type code**, read *without*
/// advancing the cursor (`pack_bits_i16`, `0x10310250`), which sorts the frame into
/// four classes:
///
/// | code | class | meaning |
/// |---|---|---|
/// | `0x3f` | 3 | signalling tone |
/// | `0x3e` | 2 | silence / comfort noise |
/// | `< 0x3c` | 1 | ordinary speech |
/// | `0x3c`, `0x3d` | 0 | reserved — rejected, returns 4 |
///
/// **Bit allocation first.** `alloc` is the 13-word allocation descriptor of
/// SPEC §3. A zero word 0 means "not yet built" and gets the IMBE vector
/// ([`imbe_bit_alloc`], `0x1030c300`); otherwise it is rebuilt for the AMBE
/// sub-mode selected by `rate` through the seven-entry table at `0x1037fd78`,
/// as `0x31 - table[rate]`. That table holds `0x31, 0x30, 0x2f, 0x2e, 0x2d,
/// 0x2d, 0x2d`, i.e. sub-modes `0, 1, 2, 3, 4, 4, 4` — the five reduced
/// allocations of SPEC §3.1 with the last repeated. (The entry Ghidra prints as
/// a wide string `L"10/.---"` is this table.)
///
/// **Speech and silence (classes 1 and 2).** The frame is de-interleaved in
/// place by [`frame_bit_permute`] (`0x10312cb0`) — the AMBE-only two-pass
/// permutation — and then parsed in payload order:
///
/// 1. `b1` bits: the pitch lag;
/// 2. `b0` bits: an index into the pre-baked voicing patterns
///    ([`voicing_from_table`], `0x103125d0`), which writes the dibit word of
///    *both* blocks. Class 2 clears them instead;
/// 3. [`split_voiced_freq_code`] (`0x103132b0`) reinterprets the lag as a joint
///    frequency code across the two blocks' voiced bands. If it accepts, the
///    frame is a **dual tone**: both blocks are forced to `w0 = 0x1079`,
///    `L = 0x38`. If it rejects, the lag is an ordinary pitch and
///    [`fundamental_from_lag`] (`0x10310ff0`) turns it into `w0` and `L`;
/// 4. the gain and amplitude codec ([`code_gain_and_amplitudes`],
///    `0x10311470`) consumes the rest of the payload;
/// 5. [`suppress_spectral_peaks`] (`0x10314f30`) post-processes the envelope.
///
/// **Tone (class 3).** [`decode_tone_frame`] (`0x10310330`) does the whole
/// frame. A non-zero status is returned straight to the caller.
///
/// **Tail, common to every accepted frame.** [`select_repeat_params`]
/// (`0x10314980`) decides what `synth` should actually play, [`copy_params_padded`]
/// (`0x10311a20`) promotes `cur` to `prev`, and the frame tracker
/// `prev[0x44]` is stamped with `-3` — unconditionally, including on the
/// rejected paths. The AMBE side never uses the tracker as a counter; it just
/// keeps it pinned so an IMBE frame arriving on the same stream starts from a
/// known value.
///
/// Returns 0 on success, 4 for a reserved frame-type code, or the tone
/// decoder's own status.
///
/// Domain: `alloc[0] != 0` (an AMBE vector) for classes 1–3 —
/// [`frame_bit_permute`]'s fixed 35-bit first pass and
/// [`decode_tone_frame`]'s eight-word repeat buffer both overrun on the 88-bit
/// IMBE vector (SPEC §3.1). `rate` indexes the sub-mode table and must be in
/// `0..=6`. `bits` must hold at least `alloc[2]` payload bits.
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
    // The frame-type code is a peek: `pack_bits_i16` does not move the cursor.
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
        synth[P_TAG] = 0xff;
        cur[P_TAG] = 0xff;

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

        // The lag cell is also the joint frequency code; `split_voiced_freq_code`
        // may rewrite it, and whatever it leaves is what the pitch conversion
        // below sees.
        let split = split_voiced_freq_code(&mut lag, synth, cur, 0, 0, alloc[5] as u16 as u32, 0);

        if split != 0 {
            // The two writes into `synth` are dead: `select_repeat_params`
            // rewrites `synth[2]` and `synth[6]` on every one of its paths
            // before anything reads them, and nothing between here and there
            // touches those two words. Confirmed by mutation — perturbing
            // either is bit-exactly indistinguishable, while perturbing the
            // matching `cur` write is caught immediately. Kept because the
            // original does it.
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
        suppress_spectral_peaks(cur, prev, ctrl[C_FRAMES], ctrl[C_ERROR_RATE]);
    } else {
        let status = decode_tone_frame(cur, synth, bits, &mut pos, &alloc[..], blob);
        if status != 0 {
            prev[PREV_TRACK] = -3;
            return status;
        }
    }

    select_repeat_params(synth, cur, prev);
    copy_params_padded(prev, cur, 0);
    prev[PREV_TRACK] = -3;
    0
}

/// `0x1030bfd0` — decode one IMBE frame's payload into a parameter block.
///
/// The 88-bit payload has no frame-type code; instead its leading pitch field
/// doubles as the sanity check. The **top 6 bits** are peeked first
/// (`pack_bits_i16`, `0x10310250`) and a value of `0x34` or more rejects the frame:
/// `prev[0x48]` becomes `0xffff` and the call returns 4 without touching either
/// parameter block.
///
/// Once accepted:
///
/// 1. the coarse 6-bit pitch is scaled back up to the field's full width
///    (`<< (b1 - 6)`, a 16-bit shift) and run through
///    [`set_pitch_params`] (`0x10310f80`) to get a provisional *L*;
/// 2. that *L* drives [`unpack_nibbles`] (`0x10311b00`), which reads the
///    per-harmonic bit allocation out of the packed table at `0x10381428`, and
///    then [`pack_imbe_frame`] (`0x10312fa0`) permutes the payload in place;
/// 3. the pitch is re-read at full width from the permuted payload and
///    `set_pitch_params` is applied again — this is the *L* everything
///    downstream uses;
/// 4. `triads_capped(L)` (`0x10312480`) bits of voicing field follow.
///
/// `prev[0x48]` records the frame as `pitch << 8 | voicing`, the voicing field
/// first right-shifted down to 8 bits when it is wider.
///
/// **The hangover tracker.** An all-zero voicing field means the frame claims
/// to be entirely unvoiced, which is also what a dead or mis-framed stream
/// looks like. `prev[0x44]` counts the evidence, saturating in `[-3, 10]`: a
/// pitch code in the "suspicious" set — low byte `& 0x7c == 0x18`, or
/// `0x80 <= pitch < 0xb8` — counts *down*, anything else counts *up*. While the
/// count is still positive (or the pitch is outside `0x80..0xb8`) the voicing
/// codebook is indexed at `0x38`, the "all bands unvoiced" entry; once it has
/// gone non-positive with a plausible pitch the index becomes `pitch - 0x80`,
/// i.e. the stream is treated as carrying a genuine 56-entry voicing pattern.
/// A non-zero voicing field bypasses the tracker entirely and indexes at
/// `field + 0x38`, folding down onto eight fixed frequency bands
/// ([`map_voicing_bits`], `0x10312620`) when there are more than eight.
///
/// The index is expanded by [`voicing_pattern`] (`0x103124b0`) against the
/// previous frame's dibits ([`gather_dibits`], `0x10317060`) and written into
/// both blocks by [`expand_dibits`] (`0x10312570`); two chained
/// [`voiced_offset`] calls (`0x10313e60`) then derive each block's pitch
/// refinement from the other's.
///
/// **`voicing_pattern`'s third argument is not lost.** Ghidra shows the call
/// with two arguments; the compiler left the third — the triad count — on the
/// stack from the `gather_dibits` call two instructions earlier and popped only
/// one word (`add esp,4`). The callee genuinely reads it, so a two-argument
/// transcription silently substitutes garbage.
///
/// The rest is the spectral codec ([`code_log_mags_with_voicing`],
/// `0x10311fa0`), the band voicing decision ([`voicing_decision`],
/// `0x103153a0`, which updates the band mask in place), peak suppression, the
/// signalling-tone detector ([`detect_tone_frame`], `0x103165e0`) over a
/// three-word symbol history that is shifted down one place at the very top of
/// the call, and the same `select_repeat_params` / `copy_params_padded` tail as the
/// AMBE decoder. `cur[0]` is forced back to 1 after the tone detector, so a
/// detected tone changes `cur[1]`/`cur[3]` but never the frame class.
///
/// Returns 0, or 4 when the pitch field was out of range.
///
/// Domain: `alloc[0] == 0` (an IMBE vector) — [`pack_imbe_frame`] is IMBE-only.
/// `L` must be at least 24 for [`detect_tone_frame`], whose scratch beyond `L`
/// is left uninitialised by the original while the dual-tone table can name
/// harmonic 23.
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

    // `copy16(prev+0x8c, prev+0x8e, 2)` — a two-word overlapping forward copy
    // that ages the tone-symbol history by one frame.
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
    synth[P_TAG] = 0xff;
    cur[P_TAG] = 0xff;

    let widen = (alloc[5] as i32).wrapping_sub(6);
    set_pitch_params(cur, shl16(coarse, widen as u32) as i16);

    // The original's 112-byte stack local: the per-harmonic bit allocation.
    let mut hbits = [0u16; 56];
    unpack_nibbles(&mut hbits, cur[P_L], nib_tbl);
    let mut hbits_i = [0i16; 56];
    for (d, &v) in hbits_i.iter_mut().zip(hbits.iter()) {
        *d = v as i16;
    }
    pack_imbe_frame(bits, cur[P_L], &hbits_i, &alloc[..]);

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
        ctrl[C_THRESH],
        ctrl[C_FRAMES],
        &ctrl[C_CFG..],
        mant,
        exp,
    );

    suppress_spectral_peaks(cur, prev, ctrl[C_FRAMES], ctrl[C_ERROR_RATE]);

    {
        let prev_code = prev[P_TAG];
        let mut hist = [0i16; 3];
        hist.copy_from_slice(&prev[PREV_TONE_HIST..PREV_TONE_HIST + 3]);
        detect_tone_frame(cur, prev_code, &hist, blob, codewords);
    }

    // UNVERIFIED: this write and the exact three-word window handed to
    // `detect_tone_frame` are both indistinguishable in the differential
    // sweep, because no payload found makes the detector accept — it needs a
    // decoded envelope whose loudest harmonic carries 99 % of the frame's
    // energy, which cannot be steered through the bit stream. `0x103165e0`
    // itself is covered directly by `diff_aL2b2`; what is untested here is
    // only that this decoder resets the class the detector may have set to 3.
    cur[P_CLASS] = 1;
    select_repeat_params(synth, cur, prev);
    copy_params_padded(prev, cur, mask as i16);
    0
}

/// `0x10310ff0` — pick the frame's fundamental from a coarse pitch-lag index,
/// or fall back to a fixed default outside AMBE mode.
///
/// For `mode != 1` (i.e. IMBE, whose pitch arrives already quantised elsewhere)
/// this just writes the constants `w0 = 0x4027`, `L = 0xf` and returns.
///
/// For AMBE the lag index is turned into a base-2 logarithm and handed to
/// [`fundamental_from_log2`] (`0x10310e60`). The lag is taken at half-sample
/// resolution — `2·lag + 1` — scaled by `0x2a52` and divided by
/// `2·(0x3c << (win − 6))`, the analysis window length for the current
/// sub-sampling factor, by [`div32`] (`0x1030b430`). The quotient is a Q12
/// log-period which is negated and biased by `-0x44fd` to become the Q12
/// log-frequency the fundamental helper expects.
///
/// Note the divisor is formed in **16-bit** arithmetic: `0x3c << k` wraps, so
/// `k >= 13` yields a zero divisor and faults inside `div32`. `k` is
/// `(win − 6) & 0x1f`.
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
