//! Parameter quantisation and payload packing: one analysed frame to channel
//! bits, for each rate.

use crate::engine::amplitudes::{code_gain_and_amplitudes, code_log_mags_with_voicing};
use crate::engine::bfp::{div32, div32_half};
use crate::engine::bitpack::{
    ambe_bit_alloc, emit_bits, frame_bit_permute, imbe_bit_alloc, imbe_interleave, unpack_nibbles,
};
use crate::engine::encode::slot::{slot_amplitudes, slot_analysis, SlotCtx};
use crate::engine::encode::state::alloc;
use crate::engine::fixed::{
    acc64, high16, norm64_align, norm_scan, read_i32, shift32, shl16, write_i32,
};
use crate::engine::math::log2_q;
use crate::engine::params::{
    build_tone_params, copy_params_padded, expand_dibits, fundamental_from_log2, gather_dibits,
    set_pitch_params, split_offset_code, tone_code_class, tone_slot, triads_capped,
    voicing_pattern, P_CLASS, P_L, P_OFFS, P_TONE_CODE, P_VOICE, P_W0,
};
use crate::engine::vector::fill16;

/// Layout of the 48-word scratch [`pack_frame`] hands the voicing
/// quantisers: three 16-word vectors, each eight bands for half-frame 0
/// followed by eight for half-frame 1.
mod bandvec {
    /// The voicing weights.
    pub const WEIGHTS: usize = 0;
    /// The match levels.
    pub const LEVELS: usize = 0x10;
    /// The floored band energies.
    pub const ENERGIES: usize = 0x20;
    /// Words in one vector.
    pub const LEN: usize = 0x10;
}

/// The analysis context [`pack_frame`] is handed: views into the encoder
/// state, plus the frame's log-magnitude bias.
///
/// The reference passes one 0x4c-byte block of pointers; where a field
/// corresponds to one of them, its byte offset in that block is given.
pub(crate) struct FrameCtx<'a> {
    /// `+0x00 … +0x30` — what the per-slot analysis reads.
    pub slot: SlotCtx<'a>,
    /// The log-magnitude bias added to every harmonic level of a speech
    /// frame: the AGC gain, or zero.
    pub level_bias: i16,
    /// `+0x24` — the spectral-envelope tracker (`S_ENVELOPE`), read as
    /// consecutive `i16`: with `base` the allocation descriptor's slot base,
    /// entry `base` goes to half-frame 0's offset word (`P_OFFS`) and entry
    /// `base + 1` to half-frame 1's.
    pub env: &'a [i16],
    /// `+0x14` — the per-slot magnitude-squared spectrum matrix, 129 `i32` per
    /// slot, borrowed as the raw state words it is stored in.
    pub spec: &'a [i16],
    /// `+0x18` — the matching per-slot block exponents.
    pub exps: &'a [i16],
}

/// The constant tables [`pack_frame`] and its callees use. They are global
/// data in the reference; each field must be the table at the address given.
pub(crate) struct PackTables<'a> {
    /// `0x1037f978` — the 512-entry cosine table and the blob around it, which
    /// several callees index far past 512 words.
    pub blob: &'a [i16],
    /// `0x10381920` — the two-group partition table.
    pub partitions: &'a [i16],
    /// `0x10381720` — the voicing codebook, packed dibits, as `i32`.
    pub voicing_book: &'a [u32],
    /// `0x10381428` — packed per-harmonic bit allocation nibbles.
    pub nibbles: &'a [i16],
    /// `0x10381370` — the 64-entry Q11 block-gain codebook.
    pub gain64: &'a [i16],
    /// `0x10382160` — the 32-entry Q11 frame-gain codebook.
    pub gain32: &'a [i16],
    /// `0x103813fc` / `0x1038140e` — higher-order-coefficient weight and
    /// loading vectors.
    pub hoc_weight: &'a [i16],
    pub hoc_loading: &'a [i16],
    /// `0x103800d0` — per-block lengths for the amplitude codec.
    pub block_lens: &'a [i16],
    /// `0x10380130` / `0x10380d30` — the two PRBA vector-quantiser codebooks.
    pub prba9: &'a [i16],
    pub prba7: &'a [i16],
    /// `0x10381130` — the higher-order-coefficient codebooks.
    pub coef_books: &'a [i16],
}

/// Turn one analysed 20 ms frame into a channel frame.
///
/// This is the encoder's packing hub, and the whole encode-side parameter
/// path is visible in it. It runs once per 20 ms frame, from `frame_tail`,
/// after the front end has filled the state block for both half-frames.
///
/// It works on two parameter blocks, one per 10 ms half-frame: `blk0` is the
/// block that will be transmitted and `blk1` the second half's. Both are
/// 0x44 words, laid out as the `P_*` constants of `engine::params` name
/// them. `pblk` is the previous frame's retained block and `cfg` the
/// bit-allocation descriptor (offsets in [`alloc`]), whose `MODE` word is 0
/// for IMBE and whose `SLOT_BASE` is always 1.
///
/// 1. **Envelope hand-off.** The offset words (`P_OFFS`) of `blk1` and
///    `blk0` are loaded from the spectral-envelope tracker (`ctx.env`) at
///    entries `SLOT_BASE + 1` and `SLOT_BASE` — two *consecutive* words, one
///    per half-frame. With the slot base at 1 these are tracker words 2 and
///    1: the linear phase offsets of the two half-frames before the newest.
///    The offset word is what the AMBE joint code ([`split_offset_code`])
///    quantises into the pitch field, so this is where the envelope tracker
///    reaches the payload.
///
/// 2. **Slot analysis — only for `class == 1`.** [`slot_analysis`] runs
///    twice, half 1 into `blk1` and then half 0 into `blk0`, over slot base
///    `SLOT_BASE`. Each call produces three eight-word vectors — voicing
///    weights, match levels and floored band energies — and writes the
///    chosen pitch into `P_W0` of its block. The two halves' vectors are
///    stored side by side, half 0 first, so that the voicing quantiser sees
///    three 16-word vectors ([`bandvec`]).
///
///    For any other class those vectors are **never written** in the
///    reference: the quantiser is handed uninitialised stack. On the AMBE
///    side that is harmless — [`pack_pitch_and_voicing`] only searches the
///    voicing codebook when the class is 1. On the IMBE side
///    [`encode_frame_params`] searches it for every frame except a class-3
///    one whose pitch configuration was accepted, so a non-speech frame that
///    reaches the search reads stack residue there and cannot be reproduced;
///    this implementation passes zeros.
///
/// 3. **Parameter quantisation**, selected by the allocation descriptor's
///    mode word:
///    * `MODE == 0` (IMBE) → [`encode_frame_params`], which returns the
///      voicing field and leaves the cursor past it;
///    * otherwise (AMBE) → [`pack_pitch_and_voicing`], which emits both
///      fields itself and yields no code.
///
///    Both rebuild `cfg` in place, clear the payload and reset the cursor, so
///    the frame layout is established here and nowhere earlier.
///
/// 4. **Amplitudes**, skipped entirely for `class == 3` (a tone frame: its
///    AMBE payload is already complete, and on IMBE its magnitudes come from
///    [`build_tone_params`]). [`slot_amplitudes`] fills
///    half-frame 0's harmonic amplitude vector in `blk0`: from the spectrum
///    for a speech frame, from `template` for a background-level one. `blk1`
///    is never amplitude-coded. The reference can also hand each half-frame's
///    block to an optional callback at this point; nothing enables it, so
///    this implementation omits it.
///
/// 5. **Spectral envelope and packing**, again by mode:
///    * IMBE → [`encode_frame_imbe_spectrum`] codes the log magnitudes,
///      interleaves the 88-bit frame and promotes `blk0` into `pblk`. The
///      IMBE frame is then done.
///    * AMBE → for any class but 3, [`code_gain_and_amplitudes`] writes the
///      gain and harmonic fields and [`frame_bit_permute`] applies the
///      two-pass AMBE bit permutation. Then, for **every** class,
///      [`copy_params_padded`] promotes `blk0` into `pblk` for the next
///      frame's prediction.
///
/// `unit` is the tone id the caller took from the tone tracker, `0xff` when
/// the frame is not a tone. The AMBE path writes it into `blk0`'s
/// `P_TONE_CODE` and the payload; the IMBE path hands it to [`build_tone_params`] and tests it
/// twice (`== 0x20`, the default tone, forces the fundamental; `> 0x7a`, any
/// tone that is not a single tone, selects the two-group voicing mask).
/// `peaks` is the tone's amplitude pair, `tone_flag` and `allow_high` are
/// the caller's `flags & 0x200` and `flags & 0x80`, and `rate` is the AMBE
/// rate index.
///
/// Reference routine: `0x1030b660`.
pub(crate) fn pack_frame(
    bits: &mut [i16],
    rate: i16,
    blk0: &mut [i16],
    blk1: &mut [i16],
    pblk: &mut [i16],
    unit: i16,
    peaks: &[i16],
    tone_flag: i16,
    template: &[i16],
    class: i16,
    cfg: &mut [i16],
    ctx: &FrameCtx<'_>,
    allow_high: i16,
    tbl: &PackTables<'_>,
) {
    let base = cfg[alloc::SLOT_BASE];
    let bi = base as isize;
    blk1[P_OFFS] = ctx.env[(bi + 1) as usize];
    blk0[P_OFFS] = ctx.env[bi as usize];

    // Six eight-word vectors, contiguous because the voicing quantisers read
    // each pair as one 16-word vector: weights, levels and clamped magnitudes
    // for each half.
    let mut locals = [0i16; 3 * bandvec::LEN];
    if class == 1 {
        let (weights0, rest) = locals.split_at_mut(8);
        let (weights1, rest) = rest.split_at_mut(8);
        let (levels0, rest) = rest.split_at_mut(8);
        let (levels1, rest) = rest.split_at_mut(8);
        let (clamped0, clamped1) = rest.split_at_mut(8);
        slot_analysis(
            blk1,
            weights1,
            clamped1,
            levels1,
            1,
            base as i32,
            &ctx.slot,
            tbl.blob,
        );
        slot_analysis(
            blk0,
            weights0,
            clamped0,
            levels0,
            0,
            base as i32,
            &ctx.slot,
            tbl.blob,
        );
    }

    let mut cursor = 0usize;
    let code: u16 = if cfg[alloc::MODE] == 0 {
        encode_frame_params(
            bits,
            &mut cursor,
            blk0,
            blk1,
            pblk,
            unit,
            peaks,
            tone_flag,
            class,
            cfg,
            &locals,
            tbl.blob,
            tbl.partitions,
        )
    } else {
        let mut c13 = [0i16; alloc::WORDS];
        c13.copy_from_slice(&cfg[..alloc::WORDS]);
        pack_pitch_and_voicing(
            bits,
            &mut cursor,
            rate,
            blk0,
            blk1,
            unit,
            peaks,
            class,
            &mut c13,
            &locals,
            tbl.voicing_book,
            allow_high,
        );
        cfg[..alloc::WORDS].copy_from_slice(&c13);
        0
    };

    if class != 3 {
        slot_amplitudes(
            blk0,
            pblk,
            0,
            base,
            ctx.level_bias,
            template,
            ctx.spec,
            ctx.exps,
        );
    }

    if cfg[alloc::MODE] == 0 {
        let mut pos = cursor as i32;
        encode_frame_imbe_spectrum(
            bits,
            &mut pos,
            blk0,
            pblk,
            code as i16,
            cfg,
            tbl.nibbles,
            tbl.gain64,
            tbl.hoc_weight,
            tbl.hoc_loading,
            tbl.blob,
            tbl.blob,
        );
        return;
    }

    if class != 3 {
        let mut pos = cursor as i32;
        code_gain_and_amplitudes(
            pblk,
            blk0,
            cfg,
            bits,
            &mut pos,
            1,
            tbl.gain32,
            tbl.block_lens,
            tbl.prba9,
            tbl.prba7,
            tbl.coef_books,
            tbl.blob,
        );
        frame_bit_permute(bits, cfg, 0);
    }
    copy_params_padded(pblk, blk0, 0);
}

/// The IMBE front half of the packer: pick the bit allocation, derive the
/// pitch parameters, quantise the band voicing, and emit the first two fields
/// of the channel stream.
///
/// `cur` and `prev` are the two half-frame parameter blocks (`blk0` and
/// `blk1` of [`pack_frame`]), `pblk` the previous frame's retained block and
/// `tone` the tone id (`0xff` for none). Block words are named by the `P_*`
/// constants and descriptor words by [`alloc`].
///
/// 1. **Bit allocation.** `MODE` selects the allocation: 0 selects
///    [`imbe_bit_alloc`], anything else [`ambe_bit_alloc`] at sub-mode 0. The
///    *previous* `TOTAL_BITS` — read before the allocation is rebuilt — is
///    the number of payload words zeroed in `bits`, so a mode change clears
///    exactly the old frame's footprint. The write cursor is then reset to
///    the start of `bits`.
///
/// 2. **Frame class.** `frame_class` is stored in both parameter blocks and
///    `cur`'s `P_TONE_CODE` is invalidated to `0xff`. Only class 3 (tone)
///    runs [`build_tone_params`] over the two tone amplitudes in `peaks`,
///    which sets `P_TONE_CODE` again if it accepts the tone id; if the tone
///    flag is set and the id is exactly `0x20`, the fundamental `P_W0` is
///    then forced to `0x563b`.
///
/// 3. **Pitch.** [`fundamental_to_pitch_index`] maps the fundamental to the
///    8-bit pitch index that goes on the wire, and [`set_pitch_params`]
///    expands it back into the fundamental `P_W0` and the harmonic count
///    `P_L`.
///    `nbits = min(triads_capped(L), 8)` — the number of voicing bands,
///    `ceil(L/3)` capped at 8 — sizes everything downstream.
///
/// 4. **Voicing.** Two paths.
///    * *All-voiced / two-group*: reached only for a class-3 frame whose
///      `P_TONE_CODE` was set by `build_tone_params`. With no tone flag, or a
///      tone id above `0x7a`, the mask is the union of two
///      [`two_group_mask`] searches with table bases 0 and 1; otherwise it is
///      the all-ones mask `(1 << nbits) - 1`. The code is `mask + 0x38`, i.e.
///      it sits *above* the 56-entry voicing codebook, and the pattern is
///      expanded straight through [`voicing_pattern`], seeded by the previous
///      frame's dibits ([`gather_dibits`]).
///    * *Quantised*: otherwise [`quantise_voicing_predictive`] searches the
///      codebook against the three 16-word band-measure vectors and returns
///      the index.
///
///    Either way [`expand_dibits`] leaves the chosen dibit pattern as two
///    dwords at `P_VOICE` of both parameter blocks.
///
/// 5. **Split.** A code of `0x38` or below is a *codebook* index: the pitch
///    field becomes `0x19` for exactly `0x38` and `code + 0x80` otherwise,
///    the pitch parameters are recomputed from it, and the voicing field
///    emitted is zero. A code above `0x38` is a *raw* mask: `0x38` is
///    subtracted and, when the band count exceeds 8, [`extract_bit_pattern`]
///    re-encodes it against `L`.
///
/// 6. **Emit.** `PITCH_BITS` bits of the pitch field, then
///    `triads_capped(L)` bits of the voicing field, MSB first
///    ([`emit_bits`]). `PITCH_BITS` is the second allocation entry, 8 for
///    IMBE.
///
/// Returns the voicing field.
///
/// `cursor` is the write position, a word index into `bits`. `P_VOICE` of
/// `pblk` is the previous frame's packed voicing dword, and `weights` holds
/// the three 16-word band-measure vectors laid out as [`bandvec`] names
/// them. `tbl` is the cosine-table blob and `parts` the two-group partition
/// table.
///
/// Reference routine: `0x1030bda0`.
fn encode_frame_params(
    bits: &mut [i16],
    cursor: &mut usize,
    cur: &mut [i16],
    prev: &mut [i16],
    pblk: &[i16],
    tone: i16,
    peaks: &[i16],
    tone_flag: i16,
    frame_class: i16,
    cfg: &mut [i16],
    weights: &[i16],
    tbl: &[i16],
    parts: &[i16],
) -> u16 {
    let prev_total = cfg[alloc::TOTAL_BITS];
    {
        let t: &mut [i16; alloc::WORDS] = (&mut cfg[..alloc::WORDS]).try_into().unwrap();
        if t[alloc::MODE] == 0 {
            imbe_bit_alloc(t);
        } else {
            ambe_bit_alloc(t, 0);
        }
    }
    fill16(bits, 0, prev_total);
    *cursor = 0; // back to the start of `bits`

    prev[P_CLASS] = frame_class;
    cur[P_CLASS] = frame_class;
    cur[P_TONE_CODE] = 0xff;
    if frame_class == 3 {
        build_tone_params(cur, tone, peaks[0], peaks[1], 1, tbl);
        if tone_flag != 0 && tone == 0x20 {
            cur[P_W0] = 0x563b;
        }
    }

    let mut val = fundamental_to_pitch_index(cur[P_W0]) as u16 as u32;
    set_pitch_params(cur, val as u16 as i16);
    let t = triads_capped(cur[P_L]);
    let nbits: u32 = if t > 8 { 8 } else { t as u16 as u32 };

    let mut code: u32;
    if frame_class == 3 && cur[P_TONE_CODE] != 0xff {
        let mask: u32 = if tone_flag == 0 || tone > 0x7a {
            let m0 = two_group_mask(cur, nbits as u16 as i16, 0, tbl, parts);
            let m1 = two_group_mask(cur, nbits as u16 as i16, 1, tbl, parts);
            (m0 | m1) as u32
        } else {
            // shl ax,cl / dec ax — a 16-bit shift with the count masked to 5.
            let sh = nbits & 0x1f;
            (if sh >= 16 { 0u16 } else { 1u16 << sh }).wrapping_sub(1) as u32
        };
        code = mask.wrapping_add(0x38);
        let dib = gather_dibits(read_i32(pblk, P_VOICE)) as u16 as u32;
        let pat = voicing_pattern(code as u16 as i16, dib, nbits as u16 as i16);
        let mut a = 0u32;
        let mut b = 0u32;
        expand_dibits(&mut a, &mut b, pat);
        write_i32(prev, P_VOICE, a as i32);
        write_i32(cur, P_VOICE, b as i32);
    } else {
        let mut a = 0u32;
        let mut b = 0u32;
        code = quantise_voicing_predictive(
            &mut a,
            &mut b,
            read_i32(pblk, P_VOICE),
            &weights[bandvec::WEIGHTS..],
            &weights[bandvec::LEVELS..],
            &weights[bandvec::ENERGIES..],
            nbits as i32,
        ) as u32;
        write_i32(prev, P_VOICE, a as i32);
        write_i32(cur, P_VOICE, b as i32);
    }

    let nb: i16;
    if (code as u16 as i16) <= 0x38 {
        val = if (code as u16 as i16) == 0x38 {
            0x19
        } else {
            code.wrapping_add(0x80) & 0xffff
        };
        code = 0;
        set_pitch_params(cur, val as u16 as i16);
        nb = triads_capped(cur[P_L]);
    } else {
        code = code.wrapping_sub(0x38);
        nb = triads_capped(cur[P_L]);
        if nb > 8 {
            code = extract_bit_pattern(code as u16 as i16, nb as u16, cur[P_L]) as u32;
        }
    }

    emit_bits(cursor, bits, cfg[alloc::PITCH_BITS], val as u16 as i16);
    emit_bits(cursor, bits, nb, code as u16 as i16);
    code as u16
}

/// Pick two of `groups` harmonic groups and return them as a bit mask.
///
/// `cfg` is the tone frame's parameter block: `P_TONE_CODE` the tone id,
/// `P_W0` the fundamental. The harmonic count `L` comes from
/// [`tone_code_class`] feeding [`tone_slot`] (plus one). The first
/// selection walks the partition table `parts` (`0x10381920`) — six rows of
/// eight group widths, one row per `groups` value in `3..=8`, each row
/// summing to exactly 8 — starting from the offset
/// `(2·L·w0 + 0x4000) >> 16` and stopping at the group where the running
/// total reaches 8. That is: the eight harmonic bands are distributed over
/// `groups` slots, and the walk finds which slot a given fractional position
/// falls in. If the total never reaches 8 the last group is taken.
///
/// The second selection is arithmetic: `groups - (L + 2) / 3`, clamped at zero.
///
/// Both shifts are 16-bit, so a count of 16 or more shifts the bit out entirely
/// rather than wrapping.
///
/// Domain: `3 <= groups <= 8`, otherwise the table index leaves the six rows.
/// Note that [`tone_slot`]'s own table path indexes the cosine table
/// from word 300 and, for the frame classes this function can reach, runs past
/// its 512 words into the adjacent image data — so `cos_tbl` must be a window
/// wide enough to cover `300 + tbl_base + 2·tone id`.
///
/// Reference routine: `0x10316b10`.
fn two_group_mask(cfg: &[i16], groups: i16, tbl_base: i16, cos_tbl: &[i16], parts: &[i16]) -> u16 {
    let cls = tone_code_class(cfg[P_TONE_CODE]);
    let l = (tone_slot(cls as i32, cfg[P_TONE_CODE], tbl_base, cos_tbl) as u16).wrapping_add(1);

    let start = high16(
        ((((l as u32) << 4) as u16 as i16 as i32)
            .wrapping_mul(cfg[P_W0] as i32)
            .wrapping_mul(2)
            >> 4)
            .wrapping_add(0x4000),
    );

    // The first group at which the running total reaches 8, or the last
    // group if it never does.
    let mut pick = groups.wrapping_sub(1);
    let mut acc = start;
    for i in 0..groups {
        let idx = (i as i32) + (groups as i32) * 8 - 0x18;
        acc = acc.wrapping_add(parts[idx as usize]);
        if acc >= 8 {
            pick = i;
            break;
        }
    }

    let q = div32((l as i16 as i32).wrapping_add(2), 3) as i16;
    let d = (groups as i32).wrapping_sub(q as i32) as i16;
    let c = if d < 0 { 0u16 } else { d as u16 };

    shl16(1, c as u32) | shl16(1, (pick as u16) as u32)
}

/// Resample the bits of `word` onto `n` output bits on a schedule set by
/// `scale`.
///
/// `scale` is normalised and inverted (`0x3b39c0ec / scale`, halved); for each
/// of the `n` output bits the index is `7 - round(k · quotient)` with
/// `k = 0x20, 0x50, 0x80, …` (step 0x30), floored at 0 and capped at the number
/// of bits still to go. The selected bit of `word` is shifted into the result
/// MSB first; a bit index of 16 or more selects the sign bit. The packer uses
/// this to spread an eight-band raw voicing mask over the `n > 8` bands of a
/// frame with `scale` harmonics.
///
/// Reference routine: `0x10312b90`.
fn extract_bit_pattern(word: i16, n: u16, scale: i16) -> u16 {
    let v = (scale as i32) << 16;
    let nrm = if v == 0 { 0u16 } else { norm_scan(v) as u16 };
    let mant = ((v.wrapping_shl(nrm as u32 & 0x1f)) >> 16) as i16;
    let q = div32_half(0x3b39_c0ec, mant) as u16 as i16 as i32;
    let sh = nrm.wrapping_sub(0xf) as i16;

    if (n as i16) <= 0 {
        return 0;
    }
    let mut acc: u16 = 0;
    for j in 0..n {
        // `k = 0x20 + 0x30·j`, formed in 16 bits.
        let k = 0x20i16.wrapping_add((j as i16).wrapping_mul(0x30));
        let left = n - 1 - j; // output bits still to go after this one
        let e = shift32((k as i32).wrapping_mul(q).wrapping_mul(2), sh);
        let mut idx = (7i32.wrapping_sub(e.wrapping_add(0x4000) >> 16)) as u16;
        if (idx as i16) < 0 {
            idx = 0;
        }
        if (idx as i16 as i32) > left as i32 {
            idx = left;
        }
        let c = idx & 0x1f;
        let bit = if c >= 16 {
            ((word >> 15) & 1) as u16
        } else {
            ((word >> c) & 1) as u16
        };
        acc = acc.wrapping_mul(2) | bit;
    }
    acc
}

/// Map the fundamental `w0` to the 0..207 IMBE pitch index.
///
/// `q = 0x8000000 / w0`, halved by [`div32_half`] and truncated to 16 bits,
/// is `2^26 / w0`, proportional to the pitch period. Scaling it by 2^11,
/// subtracting `0x4e0000` and shifting down 17 gives `q/64 - 39`, i.e.
/// `2^20 / w0 - 39`, which is clamped to `[0, 0xcf]`. The index is therefore
/// linear in the period, and [`set_pitch_params`] inverts it as
/// `w0 = 2^22 / (4·index + 158)`. The clamp bounds are the pitch codebook's
/// size.
///
/// Domain: `w0 != 0` — the division faults on a zero divisor.
///
/// Reference routine: `0x10311170`.
fn fundamental_to_pitch_index(w0: i16) -> i16 {
    let q = div32_half(0x800_0000, w0) as i16;
    let v = ((((q as i32) << 16) >> 5).wrapping_sub(0x4e_0000) >> 0x11) as i16;
    if v > 0xcf {
        return 0xcf;
    }
    if v < 0 {
        return 0;
    }
    v
}

/// The AMBE rate table (`0x1037fd78`): the payload size in bits for each rate
/// index — **49, 48, 47, 46, 45, 45, 45** — with the top three indices
/// saturating at the smallest. The caller's rate index selects a sub-mode as
/// `49 - table[rate]`, i.e. the sub-mode number *is* the count of bits shed
/// from the 49-bit frame.
const AMBE_RATE_TABLE: [u16; 7] = [49, 48, 47, 46, 45, 45, 45];

/// The AMBE front half of the packer: rebuild the bit allocation, clear the
/// payload, and emit the fundamental and voicing fields.
///
/// `cur` and `prev` are the two half-frame parameter blocks (`blk0` and
/// `blk1` of [`pack_frame`]). `tone` is the tone index and `tone_amp` its
/// amplitude pair, both used only for class 3. Block words are named by the
/// `P_*` constants and descriptor words by [`alloc`].
///
/// 1. The allocation descriptor `cfg` is rebuilt in place. `MODE == 0`
///    selects [`imbe_bit_alloc`]; anything else selects [`ambe_bit_alloc`] at
///    the sub-mode `0x31 - `[`AMBE_RATE_TABLE`]`[rate]`. So the rate index is
///    a *per-frame* input, not a session constant.
/// 2. `payload` is cleared to `0x31 = 49` words — one word per bit — and the
///    write cursor reset to its start.
/// 3. Both parameter blocks record the frame class in `P_CLASS`. **Class 3
///    is the signalling-tone frame**: `P_TONE_CODE` of `cur` takes the tone
///    index, [`pack_tone_frame`] writes the whole payload, and nothing else
///    happens.
/// 4. Otherwise `P_TONE_CODE` is set to `0xff` (no tone) and the two fields
///    are packed:
///    * [`quantise_voicing_from_book`] searches the voicing codebook over the
///      three 16-word blocks of `weights` (speech frames only; any other
///      class is declared unvoiced) and writes the expanded dibit map into
///      `P_VOICE` of *both* parameter blocks;
///    * [`split_offset_code`] tries to put a joint code of the two
///      blocks' `P_OFFS` in the pitch field, which it does only when neither
///      block has a voiced band and at least one has a band in the third
///      voicing state. If it declines, the pitch field is
///      [`quantise_pitch`] of the fundamental in `P_W0`, which also rewrites
///      `P_W0` and the harmonic count in `P_L` with the dequantised values.
///      If it succeeds it has already written the field, and both blocks are
///      forced to the fixed `w0 = 0x1079`, `L = 0x38` that the joint code
///      implies — the maximum harmonic count.
/// 5. The two fields are emitted **`b1` first, then `b0`** (`PITCH_BITS`
///    bits then `VOICING_BITS` bits). `b1` is therefore the
///    fundamental/pitch field (7 bits for AMBE) and `b0` the voicing field
///    (5 bits for AMBE).
///
/// [`pack_frame`] calls this for AMBE only, so the IMBE arm of step 1 is not
/// exercised. If it were, `b0` would be 12 bits wide and a class-1 frame
/// would ask [`quantise_voicing_from_book`] for a 12-bit index. The reference
/// copes: its codebook stride `1 << (7 - 12)` is a 16-bit `shl` by 27 and
/// comes out **zero**, so all 4096 candidates score book entry 0 and the
/// search returns the first. [`voicing_codebook_search`] forms that stride
/// with a Rust shift, which overflows for counts above 15, so that
/// combination is not reproduced.
///
/// Reference routine: `0x1030b920`.
fn pack_pitch_and_voicing(
    payload: &mut [i16],
    cursor: &mut usize,
    rate: i16,
    cur: &mut [i16],
    prev: &mut [i16],
    tone: i16,
    tone_amp: &[i16],
    class: i16,
    cfg: &mut [i16; alloc::WORDS],
    weights: &[i16],
    book: &[u32],
    allow_high: i16,
) {
    if cfg[alloc::MODE] == 0 {
        imbe_bit_alloc(cfg);
    } else {
        let sub = (0x31u32).wrapping_sub(AMBE_RATE_TABLE[rate as usize] as u32) as i16;
        ambe_bit_alloc(cfg, sub);
    }
    fill16(payload, 0, 0x31);
    *cursor = 0;

    prev[P_CLASS] = class;
    cur[P_CLASS] = class;
    if class == 3 {
        cur[P_TONE_CODE] = tone;
        pack_tone_frame(tone, tone_amp, cfg, cursor, payload);
        return;
    }
    cur[P_TONE_CODE] = 0xff;

    let mut mask_prev = read_i32(prev, P_VOICE) as u32;
    let mut mask_cur = read_i32(cur, P_VOICE) as u32;
    let vidx = quantise_voicing_from_book(
        class,
        &mut mask_prev,
        &mut mask_cur,
        &weights[bandvec::WEIGHTS..][..bandvec::LEN],
        &weights[bandvec::LEVELS..][..bandvec::LEN],
        &weights[bandvec::ENERGIES..][..bandvec::LEN],
        book,
        cfg[alloc::VOICING_BITS] as i32,
    );
    write_i32(prev, P_VOICE, mask_prev as i32);
    write_i32(cur, P_VOICE, mask_cur as i32);

    let mut code = rate;
    let (fa, fb) = (prev[P_OFFS], cur[P_OFFS]);
    let bits = cfg[alloc::PITCH_BITS] as u32;
    let split = split_offset_code(&mut code, prev, cur, fa, fb, bits, 1);
    if split == 0 {
        let mut w0 = cur[P_W0];
        let mut l = cur[P_L];
        code = quantise_pitch(
            &mut w0,
            &mut l,
            class,
            cfg[alloc::PITCH_BITS] as i32,
            allow_high,
        );
        cur[P_W0] = w0;
        cur[P_L] = l;
    } else {
        prev[P_W0] = 0x1079;
        cur[P_W0] = 0x1079;
        prev[P_L] = 0x38;
        cur[P_L] = 0x38;
    }

    emit_bits(cursor, payload, cfg[alloc::PITCH_BITS], code);
    emit_bits(cursor, payload, cfg[alloc::VOICING_BITS], vidx as i16);
}

/// Quantise the fundamental to a channel index, then re-derive
/// the fundamental and harmonic count from that index.
///
/// `w0` is read as the analysed fundamental in the parameter block's units —
/// 2048 per bin of the 256-point spectrum, i.e. `2^19 · f0/fs` — and, on
/// return, is **overwritten with the dequantised value**; `l` receives the
/// matching harmonic count. The returned index is what the packer transmits.
/// Quantising and dequantising in one call is what keeps the encoder's
/// harmonic analysis aligned with what the decoder will reconstruct.
///
/// The quantiser is uniform in `log2(w0)`:
///
/// ```text
/// x   = -log2(w0 / 2^19)             (log2_q at exponent -4, then negated)
/// x   = hi16(x << 12) - 0x44fd       (to Q12, less the offset of the top)
/// idx = x · 2N / 0x54a4              clamped to [0, N-1]
/// w0' = fundamental_from_log2( -0x44fd - (2·idx + 1)·0x2a52 / 2N )
/// ```
///
/// `0x2a52` is exactly half of `0x54a4`, so the reconstruction lands on the
/// **centre** of cell `idx` while the forward map floors: quantise by
/// flooring, reconstruct to the cell centre. `0x44fd` is `-log2` of the
/// highest representable fundamental in Q12 (4.31 octaves below `fs`), and
/// the `N` cells span the `0x2a52` (2.65 octaves) below it, so a larger index
/// is a lower pitch. The negation saturates, so a logarithm of `i32::MIN`
/// becomes `i32::MAX`.
///
/// `levels_shift` sets the codebook size: `N = 0x3c << (levels_shift - 6)`, so
/// `levels_shift = 6` gives the 60-level codebook that fits a 6-bit field and
/// each further bit doubles it. The shift is `shl ax,cl` with the count masked
/// to five bits, so `levels_shift - 6 >= 16` collapses `N` to zero and the
/// division by `2N` faults.
///
/// `mode` selects the operation:
/// - `1` — quantise as above and return the index.
/// - `2` — the fixed default: `w0 = 0x4027`, `L = 15`, return
///   `0x3e << (levels_shift - 6)`, an index above the codebook's `N` (124
///   against 120 for a seven-bit field). This is the escape for a
///   background-level frame (class 2), which carries no pitch.
/// - anything else — no effect, return 0.
///
/// `allow_high` is passed through to [`fundamental_from_log2`]: zero clamps the
/// reconstructed fundamental at the `L = 9` end.
///
/// Domain: `mode == 1` requires `w0 != 0` (`log2_q` of zero is meaningless) and
/// `N != 0`.
///
/// Reference routine: `0x10311070`.
fn quantise_pitch(w0: &mut i16, l: &mut i16, mode: i16, levels_shift: i32, allow_high: i16) -> i16 {
    if mode == 1 {
        let n = shl16(0x3c, levels_shift.wrapping_sub(6) as u32) as i16;
        let two_n = (n as u16).wrapping_mul(2) as i16;

        let lg = log2_q(*w0, -4);
        let neg = if lg == i32::MIN { 0x7fff_ffff } else { -lg };
        let hi = (((neg as u32) << 12) as i32 >> 16) as i16;
        let d = hi.wrapping_sub(0x44fd);

        let mut idx = div32((d as i32).wrapping_mul(two_n as i32), 0x54a4) as i16;
        if idx < 0 {
            idx = 0;
        } else if idx >= n {
            idx = (n as u16).wrapping_sub(1) as i16;
        }

        let cell = (idx as u16).wrapping_mul(2).wrapping_add(1) as i16;
        let recon = div32((cell as i32).wrapping_mul(0x2a52), two_n) as i16;
        let log_pitch = (-0x44fd_0000i32).wrapping_sub((recon as i32) << 16) >> 16;
        fundamental_from_log2(w0, l, log_pitch as i16, allow_high);
        idx
    } else if mode == 2 {
        let n = shl16(0x3e, levels_shift.wrapping_sub(6) as u32) as i16;
        *w0 = 0x4027;
        *l = 0x000f;
        n
    } else {
        0
    }
}

/// Pack a tone (signalling) frame into the channel bit array.
///
/// A tone frame replaces the usual speech parameters with a fixed layout:
///
/// | field | bits | contents |
/// |---|---|---|
/// | marker | 6 | `0x3f` — an all-ones escape the decoder recognises |
/// | amplitude, high | 6 | bits 6..1 of a 7-bit level index |
/// | tone id | 8 × *n* | the tone identifier, repeated |
/// | amplitude, low | 1 | bit 0 of the level index |
///
/// `n = (total_bits - 13) >> 3`, with the total taken from `TOTAL_BITS` of
/// the bit-allocation descriptor `cfg`: 4 repeats for AMBE's 49 bits. The amplitude
/// and marker fields cost a fixed 13 bits and the tone id fills whatever is
/// left, in whole bytes (an 88-bit total would give 9 repeats, but only the
/// AMBE path calls this).
///
/// The level is quantised from a log-amplitude word by
/// `clamp((a + 0x800) * 0x220 >> 17, 0, 0x7f)`, i.e. a 7-bit uniform quantiser
/// with a step of `2^17/0x220 = 240.9` and an offset of `-0x800`. Which
/// amplitude is quantised depends on the tone id: ids below `0x80` are single
/// tones and take `amp[1]`, while `id >= 0x80` takes the mean
/// `(amp[0] + amp[1]) >> 1`, clamped to `[-0x5000, 0x6fff]` first.
///
/// Reference routine: `0x10310460`.
fn pack_tone_frame(tone: i16, amp: &[i16], cfg: &[i16], cursor: &mut usize, dst: &mut [i16]) {
    emit_bits(cursor, dst, 6, 0x3f);

    let level = if tone < 0x80 {
        amp[1]
    } else {
        // Both operands are promoted by << 16 and halved before the add, so the
        // sum cannot overflow; the result is (amp[0] + amp[1]) >> 1.
        let s = (((amp[1] as i32) << 16) >> 1).wrapping_add(((amp[0] as i32) << 16) >> 1);
        let m = (s >> 16) as i16;
        // This clamp is invisible downstream: the quantiser below already maps
        // everything from about -0x800 down to index 0 and everything from
        // 0x6f88 up to index 0x7f, so both limits sit inside a saturated
        // region. Kept because it is what the reference does.
        m.clamp(-0x5000, 0x6fff)
    };

    let q = ((level as i32).wrapping_add(0x800)).wrapping_mul(0x220) >> 17;
    let mut idx = q as i16;
    idx = idx.clamp(0, 0x7f);
    emit_bits(cursor, dst, 6, idx >> 1);

    let repeats = (((cfg[alloc::TOTAL_BITS] as i32) - 0xd) >> 3) as i16;
    for _ in 0..repeats {
        emit_bits(cursor, dst, 8, tone);
    }
    emit_bits(cursor, dst, 1, idx & 1);
}

/// Quantise the band voicing decisions, or force all-unvoiced.
///
/// `enable` is the frame class. `enable == 1` (speech) runs
/// [`voicing_codebook_search`] over the band-measure vectors `w_a`, `w_b`,
/// `w_c` against the packed-dibit book at `0x10381720`, then expands the
/// winning codeword with [`expand_dibits`] into the two 32-bit voicing maps
/// `mask0` and `mask1`, one per half-frame block. The returned index is
/// the *sub-sampled* one: the book is 128 entries and an `nbits`-bit field
/// selects one of `2^nbits` of them at stride `2^(7-nbits)`, so the table is
/// indexed by `idx << (7 - nbits)` while the transmitted field is `idx`.
///
/// Any other `enable` short-circuits: both masks are cleared and the index of
/// book entry 64 in the same sub-sampled space, `0x40 >> (7 - nbits)`, is
/// returned. Entry 64 is the all-zero pattern, every band unvoiced (entry 0,
/// `0x55555555`, is every band voiced), so this is the "declare the frame
/// unvoiced without searching" path, taken by every class but speech.
///
/// The 16-bit `idx << (7 - nbits)` is a hardware shift: a count of 16 or more
/// clears the word, and the product is sign-extended before indexing.
///
/// Reference routine: `0x10312a10`.
fn quantise_voicing_from_book(
    enable: i16,
    mask0: &mut u32,
    mask1: &mut u32,
    w_a: &[i16],
    w_b: &[i16],
    w_c: &[i16],
    book: &[u32],
    nbits: i32,
) -> u16 {
    let sh = (7i32).wrapping_sub(nbits) as u32;
    if enable == 1 {
        let idx = voicing_codebook_search(w_a, w_b, w_c, book, nbits as u8, 1) as u16;
        let slot = shl16(idx, sh) as i16 as i32;
        expand_dibits(mask0, mask1, book[slot as usize]);
        idx
    } else {
        *mask1 = 0;
        *mask0 = 0;
        0x40i32.wrapping_shr(sh) as i16 as u16
    }
}

/// Quantise the band voicing decisions.
///
/// `prev_bits` is the previous frame's voicing word; [`gather_dibits`] squeezes
/// its 16 dibits down to 16 bits, which seeds the predictive part of the
/// codebook. [`build_voicing_table`] then materialises every reachable
/// candidate pattern (`0x38` pre-baked ones plus `2^nbits` raw-bit ones) into a
/// 312-dword scratch array, [`voicing_codebook_search`] picks the index that
/// minimises the weighted error against the three band-measure vectors, and
/// [`voicing_pattern`] expands the winner back to a 32-bit dibit word which
/// [`expand_dibits`] splits into the two dwords the caller keeps as the current
/// voicing state.
///
/// The return value is the codebook index — the quantised voicing field that
/// goes into the payload. Callers use the low 16 bits.
///
/// Domain: `3 <= nbits <= 8` (below 3 the table walk does not terminate; the
/// 312-dword table holds `0x38 + 2^8` entries).
///
/// Reference routine: `0x10312af0`.
fn quantise_voicing_predictive(
    out0: &mut u32,
    out1: &mut u32,
    prev_bits: i32,
    w_a: &[i16],
    w_b: &[i16],
    w_c: &[i16],
    nbits: i32,
) -> u16 {
    let prev = gather_dibits(prev_bits) as u16 as u32;
    // The reference zeroes all 312 dwords before filling the reachable ones.
    // Nothing reads the gap the table builder skips, so the fill is defensive.
    let mut book = [0u32; 312];
    build_voicing_table(&mut book, prev, nbits);
    let idx = voicing_codebook_search(w_a, w_b, w_c, &book, nbits as u8, 0) as u16;
    let pat = voicing_pattern(idx as i16, prev, nbits as i16);
    expand_dibits(out0, out1, pat);
    idx
}

/// Build the voicing-pattern lookup for a sub-mode.
///
/// Fills `out[i]` with [`voicing_pattern`] for every reachable codebook index:
/// the 56 pre-baked patterns plus `2^nbits` raw-bit patterns. Index 0x39 is a
/// jump point — on reaching it the walk skips forward to `0x38 + 2^(nbits-1)`,
/// so the entries in between are left untouched. `out` must hold
/// `0x38 + 2^nbits` dwords.
///
/// Domain: `nbits >= 3` (see [`voicing_pattern`]; `nbits <= 2` makes the skip
/// target 0x39 itself and the walk never terminates).
///
/// Reference routine: `0x10312a90`.
fn build_voicing_table(out: &mut [u32], prev: u32, nbits: i32) {
    let end = ((1i32 << (nbits as u8 & 0x1f)) as i16).wrapping_add(0x38);
    let mut i: u32 = 0;
    if end <= 0 {
        return;
    }
    loop {
        if (i as i16) == 0x39 {
            i = ((end - 0x38) >> 1).wrapping_add(0x38) as u32 & 0xffff;
        }
        let v = voicing_pattern(i as i16, prev, nbits as i16);
        let at = i as i16;
        i = i.wrapping_add(1);
        out[at as usize] = v;
        if (i as i16) >= end {
            break;
        }
    }
}

/// Codebook search over voicing patterns.
///
/// The three 16-word inputs each cover eight bands for two half-frames:
/// `w_a` is the voicing weight (1.0 for a clearly voiced band), `w_b` the
/// match level (1.0 for a good match to the minimum-phase reference) and
/// `w_c` the band energy. Three per-band cost tables are precomputed from
/// the first two (read *backwards*, so table slot `k` corresponds to source
/// index `15 - k`):
///
/// ```text
/// t_voiced[k]   = (1 - (1-A)^2)·B^2 / 2 + (1-A)^2     symbol 1
/// t_unvoiced[k] = (1 - A^2)·B^2 / 2 + A^2             symbols 0 and 3
/// t_third[k]    = (1-B)^2·(1 - A^2) / 2 + A^2         symbol 2
/// ```
///
/// where `A = w_a[j]`, `B = w_b[j]` and every product is the Q15 `x·y·2 >> 16`
/// idiom. Each codebook entry is a 32-bit word of 16 two-bit symbols: 1 is a
/// voiced band, 0 an unvoiced one and 2 the third voicing state. The cost of
/// calling a band voiced is lowest at `A = 1, B = 0`, unvoiced at
/// `A = 0, B = 0`, and the third state at `A = 0, B = 1`. The selected costs
/// are dotted against `w_c` in 64 bits, normalised, and the entry with the
/// smallest (exponent, mantissa) wins — an exact zero returns immediately.
///
/// `mode == 0` scans indices `0 ..= 0x38` and then jumps to
/// `0x38 + 2^(nbits-1)`, ending at `0x38 + 2^nbits`, at stride 1 (`nbits`
/// up to 8); otherwise it scans `2^nbits` candidates at stride
/// `2^(7-nbits)`, i.e. the first 128 entries of the book sub-sampled
/// (`nbits <= 7`).
///
/// Reference routine: `0x10312700`.
fn voicing_codebook_search(
    w_a: &[i16],
    w_b: &[i16],
    w_c: &[i16],
    book: &[u32],
    nbits: u8,
    mode: i16,
) -> u32 {
    let mut t_voiced = [0i16; 16];
    let mut t_unvoiced = [0i16; 16];
    let mut t_third = [0i16; 16];

    for k in 0..16usize {
        let j = 15 - k;
        let a = w_a[j] as i32;
        let b = w_b[j] as i32;

        let a2 = high16(a.wrapping_mul(a).wrapping_mul(2)) as i32;
        let na = ((0x7fff - a) as i16) as i32;
        let na2 = high16(na.wrapping_mul(na).wrapping_mul(2)) as i32;
        let b2 = high16(b.wrapping_mul(b).wrapping_mul(2)) as i32;
        let ia2 = ((0x7fff - a2) as i16) as i32;
        let nb = ((0x7fff - b) as i16) as i32;
        let nb2 = high16(nb.wrapping_mul(nb).wrapping_mul(2)) as i32;
        let ina2 = ((0x7fff - na2) as i16) as i32;

        t_voiced[k] =
            high16((ina2.wrapping_mul(b2).wrapping_mul(2) >> 1).wrapping_add(na2.wrapping_shl(16)));
        t_unvoiced[k] =
            high16((ia2.wrapping_mul(b2).wrapping_mul(2) >> 1).wrapping_add(a2.wrapping_shl(16)));
        t_third[k] =
            high16((nb2.wrapping_mul(ia2).wrapping_mul(2) >> 1).wrapping_add(a2.wrapping_shl(16)));
    }

    let (limit, stride, wrap): (i16, i16, u16);
    if mode == 0 {
        limit = ((1u16 << (nbits & 0x1f)) as i16).wrapping_add(0x38);
        stride = 1;
        wrap = ((((limit as i32) - 0x38) >> 1) + 0x38) as u16;
    } else {
        let nb = nbits as i8 as i16;
        stride = (1u16 << ((7i16.wrapping_sub(nb)) as u32 & 0x1f)) as i16;
        limit = (1u16 << (nb as u32 & 0x1f)) as i16;
        wrap = 0; // never read: the wrap only fires when `mode == 0`
    }

    let mut best_exp: i16 = 0x7fff;
    let mut best_mant: i16 = 0x7fff;
    let mut best_idx: u32 = 0;

    if limit > 0 {
        let mut idx: u16 = 0;
        loop {
            if mode == 0 && (idx as i16) == 0x39 {
                idx = wrap;
            }
            let mut code = book[((idx as i16) as i32 * stride as i32) as usize] as i32;
            let (mut lo, mut hi) = (0u32, 0i32);
            for k in 0..16usize {
                let s = match (code as u16) & 3 {
                    1 => t_voiced[k],
                    2 => t_third[k],
                    _ => t_unvoiced[k],
                };
                let prod = (w_c[15 - k] as i32).wrapping_mul(s as i32).wrapping_mul(2);
                acc64(&mut lo, &mut hi, prod as u32);
                code >>= 2;
            }
            let (s, low) = norm64_align(lo, hi as u32);
            let e = -s;
            let m = high16(low);
            if m == 0 {
                return idx as u32;
            }
            if e <= best_exp && (e != best_exp || m < best_mant) {
                best_idx = idx as u32;
                best_mant = m;
                best_exp = e;
            }
            idx = idx.wrapping_add(1);
            if (idx as i16) >= limit {
                break;
            }
        }
    }
    best_idx
}

/// Quantise one IMBE frame's spectral envelope into the channel bit stream,
/// interleave the frame, and promote the current parameter block.
///
/// This is the encode-side mirror of the tail of the decoder's
/// `decode_frame_imbe`, and it runs the same three routines in the opposite
/// direction:
///
/// 1. [`unpack_nibbles`] reads the **per-harmonic bit allocation** for
///    `L` (`P_L` of `cur`) harmonics out of the packed nibble table at
///    `0x10381428` into
///    a 56-word scratch. The allocation is a function of the harmonic count
///    alone, so the encoder and the decoder derive it independently and never
///    transmit it.
/// 2. [`code_log_mags_with_voicing`] with `encode = 1` codes the
///    log-magnitude residual into the payload, bracketed by the unvoiced-band
///    attenuation, and emits the alternating framing bit from `prev[0x44]`.
/// 3. [`imbe_interleave`] permutes the finished payload from
///    parameter order into channel order. The direction flag is the opposite
///    of the one the decoder uses, so a single routine serves both sides.
///
/// Then `cur`'s `P_CLASS` is set to 1 — the block is unconditionally marked
/// as speech, whatever class it was packed as — and [`copy_params_padded`]
/// promotes
/// `cur` into `prev` with `mask` landing in `prev[0x45]`, which is what makes
/// the next frame's prediction work.
///
/// `pos` is the channel bit cursor, an index into `chan`, as
/// [`encode_frame_params`] left it. `mask` is the voicing field that routine
/// returned.
///
/// Domain: `alloc` an IMBE allocation descriptor (mode word 0) — the
/// interleave is IMBE-only. The harmonic count *L* in `cur` is 9…56.
///
/// Reference routine: `0x1030c360`.
fn encode_frame_imbe_spectrum(
    chan: &mut [i16],
    pos: &mut i32,
    cur: &mut [i16],
    prev: &mut [i16],
    mask: i16,
    alloc: &[i16],
    nib_tbl: &[i16],
    gain_book: &[i16],
    weight: &[i16],
    loading: &[i16],
    band_tbl: &[i16],
    cos_tbl: &[i16],
) {
    // Per-harmonic bit counts, for up to 56 harmonics.
    let mut hbits = [0u16; 56];
    unpack_nibbles(&mut hbits, cur[P_L], nib_tbl);

    code_log_mags_with_voicing(
        prev, cur, mask, &hbits, chan, pos, 1, gain_book, weight, loading, band_tbl, cos_tbl,
    );

    let mut hbits_i = [0i16; 56];
    for (d, &x) in hbits_i.iter_mut().zip(hbits.iter()) {
        *d = x as i16;
    }
    imbe_interleave(chan, cur[P_L], &hbits_i, alloc);

    cur[P_CLASS] = 1;
    copy_params_padded(prev, cur, mask);
}
