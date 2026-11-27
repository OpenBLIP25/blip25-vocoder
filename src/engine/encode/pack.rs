//! Parameter quantisation and payload packing: one analysed frame to channel
//! bits, for each rate.
use crate::engine::amplitudes::{code_gain_and_amplitudes, code_log_mags_with_voicing};
use crate::engine::bfp::{div32, div32_half};
use crate::engine::bitpack::{
    ambe_bit_alloc, emit_bits, frame_bit_permute, imbe_bit_alloc, imbe_frame_deinterleave,
    unpack_nibbles,
};
use crate::engine::encode::slot::{
    slot_amplitudes_and_dispatch, slot_analysis, SinkCall, SlotContext, SlotCtx,
};
use crate::engine::fixed::{
    acc64, high16, norm64_align, norm_scan, read_i32, shift32, shl16, write_i32,
};
use crate::engine::math::log2_q;
use crate::engine::params::{
    band_count_for_mode, copy_params_padded, expand_dibits, frame_size_class,
    fundamental_from_log2, gather_dibits, pitch_config_init, set_pitch_params,
    split_voiced_freq_code, triads_capped, voicing_pattern,
};
use crate::engine::vector::fill16;

/// The analysis context `0x1030b660` is handed (`0x1030fe40`'s output), split
/// into the views its callees want.
///
/// The original is one 0x4c-byte pointer block; the two halves overlap in the
/// word at `+0x30`, which `0x1030c3f0` reads as a slot-activity mask and
/// `0x1030c480` forwards to the sink as its first argument. They are the same
/// word and must be set consistently.
pub(crate) struct FrameCtx<'a> {
    /// `+0x00 … +0x30` — what the per-slot analysis reads.
    pub slot: SlotCtx<'a>,
    /// `+0x14 … +0x48` — what the amplitude stage and the sink read.
    pub amp: SlotContext,
    /// `+0x24` — the spectral-envelope tracker at `S+0x6f8`, read as
    /// consecutive `i16`: entry `cfg[1]` goes to half-frame 0's word 7 and
    /// entry `cfg[1] + 1` to half-frame 1's.
    pub env: &'a [i16],
    /// `+0x14` — the per-slot magnitude-squared spectrum matrix, 129 `i32` per
    /// slot, borrowed as the raw state words it is stored in.
    /// (`amp.spec_off` is the same pointer as the original sees it.)
    pub spec: &'a [i16],
    /// `+0x18` — the matching per-slot block exponents.
    pub exps: &'a [i16],
}

/// The constant tables `0x1030b660`'s closure reaches as globals. They are
/// arguments so that a differential test can prove the port and the reference share
/// them rather than assuming it.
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

/// `0x1030b660` — turn one analysed 20 ms frame into a channel frame.
///
/// This is the encoder's packing hub, and the whole encode-side parameter path
/// is visible in it. It runs once per 20 ms frame, from `0x1030ff60`, on the
/// **second** half-frame call only, after the front end has already filled the
/// state block for both halves.
///
/// It owns two parameter blocks, one per 10 ms half-frame: `blk0` is the block
/// that will be transmitted and `blk1` the second half's. Both are 0x44 words.
///
/// 1. **Envelope hand-off.** `blk1[7]` and `blk0[7]` are loaded from the
///    spectral-envelope tracker (`ctx.env`) at entries `cfg[1] + 1` and
///    `cfg[1]` — two *consecutive* words, one per half-frame. Word 7 is the
///    harmonic frequency, and it is the input to the joint pitch/voicing code
///    (`0x103132b0`), so this is where the envelope tracker reaches the pitch
///    field.
///
/// 2. **Slot analysis — only for `class == 1`.** [`slot_analysis`]
///    (`0x1030c3f0`) runs twice, half 1 into `blk1` and then half 0 into
///    `blk0`, over slot base `cfg[1]`. Each call produces three eight-word
///    vectors — spectral weights, band levels and floored magnitudes — and
///    writes the chosen pitch into word 6 of its block. The original stacks
///    them so that **the second call's** three vectors land at byte offsets 0,
///    0x20 and 0x40 of one 96-byte area, which is exactly the layout the
///    voicing quantiser wants; the first call's land in the gaps and are
///    dead. So the transmitted voicing decision is made from half-frame 0's
///    weights, levels and magnitudes, and half-frame 1's slot analysis exists
///    only to set `blk1[6]`.
///
///    For any other class the 96-byte area is **never written**: the quantiser
///    below is handed uninitialised stack. On the AMBE side that is harmless —
///    `0x1030b920` only searches the voicing codebook when the class is 1. On
///    the IMBE side it is not: `0x1030bda0`'s codebook path *does* read the
///    three vectors, and it is taken by every class but 1 except a class-3
///    frame whose pitch configuration was accepted. Those combinations read
///    stack residue and are not reproducible by any implementation; this port
///    passes a zeroed area, and the differential tests exclude them rather than
///    pretend to match.
///
/// 3. **Parameter quantisation**, selected by the allocation vector's mode
///    word:
///    * `cfg[0] == 0` (IMBE) → [`encode_frame_params`] (`0x1030bda0`), which
///      returns the voicing field and leaves the cursor past it;
///    * otherwise (AMBE) → [`pack_pitch_and_voicing`] (`0x1030b920`), which
///      emits both fields itself and yields no code.
///
///    Both rebuild `cfg` in place, clear the payload and reset the cursor, so
///    the frame layout is established here and nowhere earlier.
///
/// 4. **Amplitudes**, skipped entirely for `class == 3` (the signalling-tone
///    frame, whose payload is already complete). First the *second* half-frame
///    is dispatched to the registered sink — slot 1, absolute slot
///    `cfg[1] + 1`, gated on `blk1[0] != 3` — and then
///    [`slot_amplitudes_and_dispatch`] (`0x1030c480`) computes half-frame 0's
///    harmonic amplitude vector and dispatches that as slot 0. So the sink sees
///    the two half-frames in the order 1, 0, and only half-frame 0's
///    amplitudes are actually derived from the spectrum: `blk1` is dispatched
///    as analysed, never amplitude-coded.
///
/// 5. **Spectral envelope and packing**, again by mode:
///    * IMBE → [`encode_frame_imbe_spectrum`] (`0x1030c360`) codes the log
///      magnitudes, interleaves the 88-bit frame and promotes `blk0` into
///      `pblk`. It returns immediately afterwards — the IMBE frame is done.
///    * AMBE → for any class but 3, [`code_gain_and_amplitudes`]
///      (`0x10311470`) writes the gain and harmonic fields and
///      [`frame_bit_permute`] (`0x10312cb0`) applies the two-pass AMBE bit
///      permutation of SPEC §3.1. Then, for **every** class,
///      [`copy_params_padded`] (`0x10311a20`) promotes `blk0` into `pblk` for the next
///      frame's prediction.
///
/// The inline dispatch's `blk1[0] != 3` guard is **dead**: it sits inside the
/// `class != 3` arm and the quantiser has already written `class` into
/// `blk1[0]`, so the two tests are the same one. It is reproduced because it is
/// there, and a mutation to `blk0[0]` is (correctly) undetectable.
///
/// Returns the two sink dispatches in the order the original makes them —
/// half-frame 1 first, then half-frame 0 — as [`SinkCall`] argument vectors
/// rather than performing the indirect call. Argument 2 of each is the address
/// of the parameter block, which the port cannot express, and is left zero.
///
/// The original's fourth and sixth arguments (both `0x44`, the parameter-block
/// size) are pushed and never read; they are not modelled. Its cursor lives in
/// its own argument slot for `cfg`, which the caller cannot observe (SPEC
/// §4.2), so it is internal here.
///
/// `unit` is the channel-unit descriptor the caller took from the signalling
/// tracker: the IMBE hub treats it as a unit *length* (`== 0x20` is the
/// signalling-tone length, `> 0x7a` disables the all-ones voicing mask) and the
/// AMBE hub as the *tone index* written into `blk0[1]`. It is one value with
/// two readings, not two arguments.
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
) -> [Option<SinkCall>; 2] {
    let base = cfg[1];
    let bi = base as isize;
    blk1[7] = ctx.env[(bi + 1) as usize];
    blk0[7] = ctx.env[bi as usize];

    // Six eight-word vectors, contiguous because the packer below indexes
    // across them: weights, levels and clamped magnitudes for each half.
    let mut locals = [0i16; 48];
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
    let code: u16 = if cfg[0] == 0 {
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
        let mut c13 = [0i16; 13];
        c13.copy_from_slice(&cfg[..13]);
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
        cfg[..13].copy_from_slice(&c13);
        0
    };

    let mut sinks = [None, None];
    if class != 3 {
        if ctx.amp.sink_enable != 0 && blk1[0] != 3 {
            sinks[0] = Some(SinkCall {
                args: [
                    ctx.amp.sink_arg0 as u32,
                    ctx.amp.sink_d,
                    0, // the address of `blk1`
                    ctx.amp.sink_e,
                    ctx.amp.sink_c,
                    ctx.amp.sink_a,
                    ctx.amp.sink_b,
                    1,
                    (base as u16).wrapping_add(1) as u32,
                    ctx.amp.sink_arg9 as u32,
                ],
            });
        }
        sinks[1] = slot_amplitudes_and_dispatch(
            blk0, pblk, 0, base, &ctx.amp, template, ctx.spec, ctx.exps,
        );
    }

    if cfg[0] == 0 {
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
        return sinks;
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
    sinks
}

/// `0x1030bda0` — turn one analysed frame into payload fields: pick the bit
/// allocation, derive the pitch parameters, quantise the band voicing, and emit
/// the first two fields of the channel stream.
///
/// This is the encoder's counterpart to the decoder's parameter decode, and it
/// makes the shape of the payload explicit:
///
/// 1. **Bit allocation.** `cfg[0]` is the mode word: 0 selects
///    [`imbe_bit_alloc`] (`0x1030c300`), anything else [`ambe_bit_alloc`]
///    (`0x1030bc70`) at sub-mode 0. The *previous* total `cfg[2]` — read before
///    the allocation is rebuilt — is the number of payload words zeroed in
///    `bits`, so a mode change clears exactly the old frame's footprint. The
///    write cursor is then reset to the start of `bits`.
///
/// 2. **Frame class.** `frame_class` is stored in both parameter blocks and
///    `cur[1]` is invalidated to `0xff`. Only class 3 (speech) runs
///    [`pitch_config_init`] (`0x1030ce40`) over the two pitch peaks; if the
///    tone flag is set and the channel unit length is exactly `0x20`, the pitch
///    lag `cur[6]` is forced to `0x563b` — the signalling-tone lag.
///
/// 3. **Pitch.** [`lag_to_pitch_index`] (`0x10311170`) maps the lag to the
///    8-bit pitch index that goes on the wire, and [`set_pitch_params`]
///    (`0x10310f80`) expands it back into the fundamental `cur[6]` and the
///    harmonic count `cur[2]`. `nbits = min(triads_capped(L), 8)` — the number
///    of voicing bands, `ceil(L/3)` capped at 8 — sizes everything downstream.
///
/// 4. **Voicing.** Two paths.
///    * *All-voiced / two-group*: reached only for a class-3 frame whose
///      `cur[1]` survived `pitch_config_init`. With no tone flag, or a channel
///      unit longer than `0x7a`, the mask is the union of two
///      [`two_group_mask`] searches (`0x10316b10`) with table bases 0 and 1;
///      otherwise it is the all-ones mask `(1 << nbits) - 1`. The code is
///      `mask + 0x38`, i.e. it sits *above* the 56-entry voicing codebook, and
///      the pattern is expanded straight through [`voicing_pattern`]
///      (`0x103124b0`) seeded by the previous frame's dibits
///      ([`gather_dibits`]).
///    * *Quantised*: otherwise [`quantise_voicing`] (`0x10312af0`) searches the
///      codebook against the three 16-word band-measure vectors and returns the
///      index.
///
///    Either way [`expand_dibits`] leaves the chosen dibit pattern as two
///    dwords at word 4 of both parameter blocks.
///
/// 5. **Split.** A code of `0x38` or below is a *codebook* index: the pitch
///    field becomes `0x19` for exactly `0x38` and `code + 0x80` otherwise, the
///    pitch parameters are recomputed from it, and the voicing field emitted is
///    zero. A code above `0x38` is a *raw* mask: `0x38` is subtracted and, when
///    the band count exceeds 8, [`extract_bit_pattern`] (`0x10312b90`)
///    re-encodes it against `L`.
///
/// 6. **Emit.** `cfg[5]` bits of the pitch field, then `triads_capped(L)` bits
///    of the voicing field, MSB first ([`emit_bits`], `0x10310310`). `cfg[5]`
///    is the second allocation entry — 7 for AMBE, 8 for IMBE — which is why
///    the pitch field leads the AMBE frame image (SPEC §3.1).
///
/// Returns the voicing field.
///
/// `cursor` is the original's `i16**` write pointer, expressed as a word index
/// into `bits`. `pblk[4..6]` is the previous frame's packed voicing dword and
/// `weights` the three 16-word band-measure vectors at byte offsets 0, 0x20 and
/// 0x40.
fn encode_frame_params(
    bits: &mut [i16],
    cursor: &mut usize,
    cur: &mut [i16],
    prev: &mut [i16],
    pblk: &[i16],
    rate: i16,
    peaks: &[i16],
    tone_flag: i16,
    frame_class: i16,
    cfg: &mut [i16],
    weights: &[i16],
    tbl: &[i16],
    parts: &[i16],
) -> u16 {
    let prev_total = cfg[2];
    {
        let t: &mut [i16; 13] = (&mut cfg[..13]).try_into().unwrap();
        if t[0] == 0 {
            imbe_bit_alloc(t);
        } else {
            ambe_bit_alloc(t, 0);
        }
    }
    fill16(bits, 0, prev_total);
    *cursor = 0; // store32: the cursor is seeded with `bits` itself

    prev[0] = frame_class;
    cur[0] = frame_class;
    cur[1] = 0xff;
    if frame_class == 3 {
        pitch_config_init(cur, rate, peaks[0], peaks[1], 1, tbl);
        if tone_flag != 0 && rate == 0x20 {
            cur[6] = 0x563b;
        }
    }

    // `val` and `code` live in the argument slots the original reuses.
    let mut val = lag_to_pitch_index(cur[6]) as u16 as u32;
    set_pitch_params(cur, val as u16 as i16);
    let t = triads_capped(cur[2]);
    let nbits: u32 = if t > 8 { 8 } else { t as u16 as u32 };

    let mut code: u32;
    if frame_class == 3 && cur[1] != 0xff {
        let mask: u32 = if tone_flag == 0 || rate > 0x7a {
            let m0 = two_group_mask(cur, nbits as u16 as i16, 0, tbl, parts);
            let m1 = two_group_mask(cur, nbits as u16 as i16, 1, tbl, parts);
            (m0 | m1) as u32
        } else {
            // shl ax,cl / dec ax — a 16-bit shift with the count masked to 5.
            let sh = nbits & 0x1f;
            (if sh >= 16 { 0u16 } else { 1u16 << sh }).wrapping_sub(1) as u32
        };
        code = mask.wrapping_add(0x38);
        let dib = gather_dibits(read_i32(pblk, 4)) as u16 as u32;
        let pat = voicing_pattern(code as u16 as i16, dib, nbits as u16 as i16);
        let mut a = 0u32;
        let mut b = 0u32;
        expand_dibits(&mut a, &mut b, pat);
        write_i32(prev, 4, a as i32);
        write_i32(cur, 4, b as i32);
    } else {
        let mut a = 0u32;
        let mut b = 0u32;
        code = quantise_voicing_predictive(
            &mut a,
            &mut b,
            read_i32(pblk, 4),
            &weights[0..],
            &weights[0x10..],
            &weights[0x20..],
            nbits as i32,
        ) as u32;
        write_i32(prev, 4, a as i32);
        write_i32(cur, 4, b as i32);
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
        nb = triads_capped(cur[2]);
    } else {
        code = code.wrapping_sub(0x38);
        nb = triads_capped(cur[2]);
        if nb > 8 {
            code = extract_bit_pattern(code as u16 as i16, nb as u16, cur[2]) as u32;
        }
    }

    emit_bits(cursor, bits, cfg[5], val as u16 as i16);
    emit_bits(cursor, bits, nb, code as u16 as i16);
    code as u16
}

/// `0x10316b10` — pick two of `groups` harmonic groups and return them as a
/// bit mask.
///
/// The harmonic count `L` comes from [`frame_size_class`] feeding
/// [`band_count_for_mode`] (plus one). The first selection walks the partition
/// table at `0x10381920` — six rows of eight nibble-sized group widths, one row
/// per `groups` value in `3..=8`, each row summing to exactly 8 — starting from
/// the offset `round(L · 16 · cfg[6] / 8)` and stopping at the group where the
/// running total reaches 8. That is: the eight harmonic bands are distributed
/// over `groups` slots, and the walk finds which slot a given fractional
/// position falls in.
///
/// The second selection is arithmetic: `groups - (L + 2) / 3`, clamped at zero.
///
/// Both shifts are 16-bit, so a count of 16 or more shifts the bit out entirely
/// rather than wrapping.
///
/// Domain: `3 <= groups <= 8`, otherwise the table index leaves the six rows.
/// Note that [`band_count_for_mode`]'s own table path indexes the cosine table
/// from word 300 and, for the frame classes this function can reach, runs past
/// its 512 words into the adjacent image data — so `cos_tbl` must be a window
/// wide enough to cover `300 + tbl_base + 2·cfg[1]`.
fn two_group_mask(cfg: &[i16], groups: i16, tbl_base: i16, cos_tbl: &[i16], parts: &[i16]) -> u16 {
    let cls = frame_size_class(cfg[1]);
    let l = (band_count_for_mode(cls as i32, cfg[1], tbl_base, cos_tbl) as u16).wrapping_add(1);

    let start = high16(
        ((((l as u32) << 4) as u16 as i16 as i32)
            .wrapping_mul(cfg[6] as i32)
            .wrapping_mul(2)
            >> 4)
            .wrapping_add(0x4000),
    );

    let mut pick: i16 = 0;
    let mut fell_through = true;
    if 0 < groups {
        let mut acc = start;
        let mut i: i16 = 0;
        loop {
            let idx = (i as i32) + (groups as i32) * 8 - 0x18;
            acc = acc.wrapping_add(parts[idx as usize]);
            if acc >= 8 {
                if i < groups {
                    pick = i;
                    fell_through = false;
                }
                break;
            }
            i = i.wrapping_add(1);
            if i >= groups {
                break;
            }
        }
        if fell_through {
            pick = groups.wrapping_sub(1);
        }
    } else {
        pick = groups.wrapping_sub(1);
    }

    let q = div32((l as i16 as i32).wrapping_add(2), 3) as i16;
    let d = (groups as i32).wrapping_sub(q as i32) as i16;
    let c = if d < 0 { 0u16 } else { d as u16 };

    shl16(1, c as u32) | shl16(1, (pick as u16) as u32)
}

/// `0x10312b90` — read a bit field out of `word` on a logarithmically spaced
/// index schedule.
///
/// `scale` is normalised and inverted (`0x3b39c0ec / scale`, halved); for each
/// of the `n` output bits the index is `7 - round(k · quotient)` with
/// `k = 0x20, 0x50, 0x80, …` (step 0x30), floored at 0 and capped at the number
/// of bits still to go. The selected bit of `word` is shifted into the result
/// MSB first. This is how the per-harmonic quantiser allocation is turned into
/// a bit-plane selection.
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
    let mut k: i16 = 0x20;
    let mut left = (n as i16 as i32).wrapping_sub(1);
    let mut floor_idx = n.wrapping_sub(1);
    for _ in 0..n {
        let e = shift32((k as i32).wrapping_mul(q).wrapping_mul(2), sh);
        let mut idx = (7i32.wrapping_sub(e.wrapping_add(0x4000) >> 16)) as u16;
        if (idx as i16) < 0 {
            idx = 0;
        }
        if (idx as i16 as i32) > left {
            idx = floor_idx;
        }
        let c = idx & 0x1f;
        let bit = if c >= 16 {
            ((word >> 15) & 1) as u16
        } else {
            ((word >> c) & 1) as u16
        };
        acc = acc.wrapping_mul(2) | bit;
        k = k.wrapping_add(0x30);
        floor_idx = floor_idx.wrapping_sub(1);
        left -= 1;
    }
    acc
}

/// `0x10311170` — map a pitch lag to a 0..207 quantiser index.
///
/// `0x8000000 / lag` (halved by [`div32_half`], then truncated to 16 bits) is
/// the fundamental frequency; scaling it by 2^11, subtracting `0x4e0000` and
/// shifting down 17 gives an index that is clamped to `[0, 0xcf]`. The clamp
/// bounds are the pitch codebook's size.
///
/// Domain: `lag != 0` — the division faults on a zero divisor.
fn lag_to_pitch_index(lag: i16) -> i16 {
    let q = div32_half(0x800_0000, lag) as i16;
    let v = ((((q as i32) << 16) >> 5).wrapping_sub(0x4e_0000) >> 0x11) as i16;
    if v > 0xcf {
        return 0xcf;
    }
    if v < 0 {
        return 0;
    }
    v
}

/// The AMBE rate table at `0x1037fd78`, which Ghidra renders as the wide string
/// `L"10/.---"` because its entries fall in the printable ASCII range. In
/// decimal it reads **49, 48, 47, 46, 45, 45, 45** — the payload size in bits
/// of each of the five sub-modes of SPEC §3.1, with the top three rate indices
/// saturating at the smallest. The caller's rate index selects a sub-mode as
/// `49 - table[rate]`, i.e. the sub-mode number *is* the count of bits shed
/// from the 49-bit frame.
const AMBE_RATE_TABLE: [u16; 7] = [49, 48, 47, 46, 45, 45, 45];

/// `0x1030b920` — open a channel frame: rebuild the bit allocation, clear the
/// payload, and emit the fundamental and voicing fields.
///
/// This is the first thing the encoder does with a finished parameter block,
/// and it establishes the frame layout for everything that follows.
///
/// 1. The allocation vector `cfg` is rebuilt in place. `cfg[0] == 0` selects
///    [`imbe_bit_alloc`] (`0x1030c300`); anything else selects
///    [`ambe_bit_alloc`] (`0x1030bc70`) at the sub-mode `0x31 - `
///    [`AMBE_RATE_TABLE`]`[rate]`. So the rate index is a *per-frame* input,
///    not a session constant.
/// 2. `payload` is cleared to `0x31 = 49` words — one word per bit — and the
///    write cursor reset to its start.
/// 3. Both the current (`cur`) and previous (`prev`) parameter blocks record
///    the frame class in word 0. **Class 3 is the signalling-tone frame**: word
///    1 takes the tone index and [`pack_tone_frame`] (`0x10310460`) writes the
///    whole payload, and nothing else happens.
/// 4. Otherwise word 1 is set to `0xff` (no tone) and the two fields are
///    packed:
///    * [`quantise_voicing_from_book`] (`0x10312a10`) searches the voicing codebook over
///      the three 16-word weight blocks of `weights` and writes the expanded
///      dibit map into word 4 of *both* parameter blocks;
///    * [`split_voiced_freq_code`] (`0x103132b0`) tries to carry a joint
///      frequency refinement in the pitch field. If it declines, the pitch
///      field is [`quantise_pitch`] (`0x10311070`) of the fundamental in word
///      6 with the harmonic count in word 2. If it succeeds it has already
///      written the field, and both blocks are forced to the fixed
///      `w0 = 0x1079`, `L = 0x38` that the joint code implies — i.e. the
///      maximum harmonic count of SPEC §5.
/// 5. The two fields are emitted **`b1` first, then `b0`** (`cfg[5]` bits then
///    `cfg[4]` bits), which is where SPEC §3.1's "`b1` leads, not `b0`" comes
///    from. `b1` is therefore the fundamental/pitch field (7 bits AMBE, 8 bits
///    IMBE) and `b0` the voicing field (5 bits AMBE, 12 bits IMBE).
///
/// `weights` is three consecutive 16-word blocks (the voicing codebook search
/// reads `w`, `w + 0x20` and `w + 0x40` bytes).
///
/// Note that `b0` is 12 bits wide for IMBE, so an IMBE frame of class 1 asks
/// [`quantise_voicing_from_book`] for a 12-bit index. The original copes: the codebook
/// stride `1 << (7 - 12)` is a 16-bit `shl` by 27 and comes out **zero**, so
/// all 4096 candidates score book entry 0 and the search returns the first.
/// That combination cannot currently be exercised through the port because
/// `l1_batch2::voicing_codebook_search` forms the same stride with a Rust
/// shift, which overflows for counts above 15 — a defect in that batch, not
/// here.
fn pack_pitch_and_voicing(
    payload: &mut [i16],
    cursor: &mut usize,
    rate: i16,
    cur: &mut [i16],
    prev: &mut [i16],
    tone: i16,
    tone_amp: &[i16],
    class: i16,
    cfg: &mut [i16; 13],
    weights: &[i16],
    book: &[u32],
    allow_high: i16,
) {
    if cfg[0] == 0 {
        imbe_bit_alloc(cfg);
    } else {
        let sub = (0x31u32).wrapping_sub(AMBE_RATE_TABLE[rate as usize] as u32) as i16;
        ambe_bit_alloc(cfg, sub);
    }
    fill16(payload, 0, 0x31);
    *cursor = 0;

    prev[0] = class;
    cur[0] = class;
    if class == 3 {
        cur[1] = tone;
        pack_tone_frame(tone, tone_amp, cfg, cursor, payload);
        return;
    }
    cur[1] = 0xff;

    let mut mask_prev = ((prev[5] as u16 as u32) << 16) | prev[4] as u16 as u32;
    let mut mask_cur = ((cur[5] as u16 as u32) << 16) | cur[4] as u16 as u32;
    let vidx = quantise_voicing_from_book(
        class,
        &mut mask_prev,
        &mut mask_cur,
        &weights[..0x10],
        &weights[0x10..0x20],
        &weights[0x20..0x30],
        book,
        cfg[4] as i32,
    );
    prev[4] = mask_prev as u16 as i16;
    prev[5] = (mask_prev >> 16) as u16 as i16;
    cur[4] = mask_cur as u16 as i16;
    cur[5] = (mask_cur >> 16) as u16 as i16;

    let mut code = rate;
    let (fa, fb) = (prev[7], cur[7]);
    let bits = cfg[5] as u32;
    let split = split_voiced_freq_code(&mut code, prev, cur, fa, fb, bits, 1);
    if split == 0 {
        let mut w0 = cur[6];
        let mut l = cur[2];
        code = quantise_pitch(&mut w0, &mut l, class, cfg[5] as i32, allow_high);
        cur[6] = w0;
        cur[2] = l;
    } else {
        prev[6] = 0x1079;
        cur[6] = 0x1079;
        prev[2] = 0x38;
        cur[2] = 0x38;
    }

    emit_bits(cursor, payload, cfg[5], code);
    emit_bits(cursor, payload, cfg[4], vidx as i16);
}

/// `0x10311070` — quantise the fundamental to a channel index, then re-derive
/// the fundamental and harmonic count from that index.
///
/// `w0` is read as the analysed fundamental (Q15 radians/sample) and, on
/// return, is **overwritten with the dequantised value**; `l` receives the
/// matching harmonic count. The returned index is what the packer transmits.
/// Quantising and dequantising in one call is what keeps the encoder's
/// harmonic analysis aligned with what the decoder will reconstruct.
///
/// The quantiser is uniform in `log2(w0)`:
///
/// ```text
/// x   = -log2(w0 · 2^4)              (0x1030b100, then negated)
/// x   = hi16(x << 12) - 0x44fd       (to Q12, biased by the low pitch limit)
/// idx = x · 2N / 0x54a4              clamped to [0, N-1]
/// w0' = 0x1030e60( -0x44fd - (2·idx + 1)·0x2a52 / 2N )
/// ```
///
/// `0x2a52` is exactly half of `0x54a4`, so the reconstruction lands on the
/// **centre** of cell `idx` while the forward map floors — SPEC §4's
/// quantise-floors / reconstruct-to-centre rule, here in its clearest form.
/// `0x44fd` is the log-domain offset of the lowest representable pitch.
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
///   `0x3e << (levels_shift - 6)`, i.e. an out-of-range index two levels above
///   the codebook. This is the escape the frame classifier uses for a frame
///   that carries no pitch.
/// - anything else — no effect, return 0.
///
/// `allow_high` is passed through to [`fundamental_from_log2`]: zero clamps the
/// reconstructed fundamental at the `L = 9` end.
///
/// Domain: `mode == 1` requires `w0 != 0` (`log2_q` of zero is meaningless) and
/// `N != 0`.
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

/// `0x10310460` — pack a tone (signalling) frame into the channel bit array.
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
/// `n = (total_bits - 13) >> 3` is taken from word 2 of the bit-allocation
/// config block that `init` builds at `state+0x7a0` (FINDINGS §4): 4 repeats
/// for AMBE's 49 bits, 9 for IMBE's 88. The repeat count is what makes one
/// routine serve both codecs — the amplitude and marker fields cost a fixed 13
/// bits and the tone id fills whatever is left, in whole bytes.
///
/// The level is quantised from a Q15 log amplitude by
/// `clamp((a + 0x800) * 0x220 >> 17, 0, 0x7f)`, i.e. a 7-bit uniform quantiser
/// with a step of `2^17/0x220 = 241.4` over the useful range and an offset of
/// `-0x800`. Which amplitude is quantised depends on the tone id: ids below
/// `0x80` are single tones and take `amp[1]`, while `id >= 0x80` marks a dual
/// tone and takes the mean `(amp[0] + amp[1]) >> 1`, clamped to
/// `[-0x5000, 0x6fff]` first.
///
/// Splitting the level index 6 + 1 around the repeated id is not decorative:
/// it puts the marker, the coarse level and the id in the first bits of the
/// frame so a truncated payload still carries them.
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
        // 0x6fdf up to index 0x7f, so both limits sit inside a saturated
        // region. Transcribed because it is what the original does, not
        // because a differential test can see it.
        m.clamp(-0x5000, 0x6fff)
    };

    let q = ((level as i32).wrapping_add(0x800)).wrapping_mul(0x220) >> 17;
    let mut idx = q as i16;
    idx = idx.clamp(0, 0x7f);
    emit_bits(cursor, dst, 6, idx >> 1);

    let mut n = (((cfg[2] as i32) - 0xd) >> 3) as i16;
    while n > 0 {
        emit_bits(cursor, dst, 8, tone);
        n = n.wrapping_sub(1);
    }
    emit_bits(cursor, dst, 1, idx & 1);
}

/// `0x10312a10` — quantise the band voicing decisions, or force all-unvoiced.
///
/// `enable == 1` runs the voicing codebook search (`0x10312700`) over the
/// weight vectors `w_a`, `w_b`, `w_c` against the packed-dibit book at
/// `0x10381720`, then expands the winning codeword into the two 32-bit
/// nibble-per-band masks the rest of the encoder uses. The returned index is
/// the *sub-sampled* one: the book is 128 entries and an `nbits`-bit field
/// selects one of `2^nbits` of them at stride `2^(7-nbits)`, so the table is
/// indexed by `idx << (7 - nbits)` while the transmitted field is `idx`.
///
/// Any other `enable` short-circuits: both masks are cleared and the index of
/// book entry 64 in the same sub-sampled space, `0x40 >> (7 - nbits)`, is
/// returned. Entry 64 is the all-unvoiced pattern (`0x55555555`), so this is
/// the "declare the frame unvoiced without searching" path — used for tone,
/// silence and repeat frames.
///
/// The 16-bit `idx << (7 - nbits)` is a hardware shift: a count of 16 or more
/// clears the word, and the product is sign-extended before indexing.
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

/// `0x10312af0` — quantise the band voicing decisions.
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
/// Domain: `3 <= nbits <= 7` (below 3 the table walk does not terminate; above
/// 7 the search overruns).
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
    // The original zeroes all 312 dwords before filling the reachable ones.
    // Nothing reads the gap the table builder skips, so the fill is defensive.
    let mut book = [0u32; 312];
    build_voicing_table(&mut book, prev, nbits);
    let idx = voicing_codebook_search(w_a, w_b, w_c, &book, nbits as u8, 0) as u16;
    let pat = voicing_pattern(idx as i16, prev, nbits as i16);
    expand_dibits(out0, out1, pat);
    idx
}

/// `0x10312a90` — build the voicing-pattern lookup for a sub-mode.
///
/// Fills `out[i]` with [`voicing_pattern`] for every reachable codebook index:
/// the 56 pre-baked patterns plus `2^nbits` raw-bit patterns. Index 0x39 is a
/// jump point — on reaching it the walk skips forward to `0x38 + 2^(nbits-1)`,
/// so the entries in between are left untouched. `out` must hold
/// `0x38 + 2^nbits` dwords.
///
/// Domain: `nbits >= 3` (see [`voicing_pattern`]; `nbits <= 2` makes the skip
/// target 0x39 itself and the walk never terminates).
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

/// `0x10312700` — codebook search over voicing patterns.
///
/// Three per-harmonic weight tables are precomputed from the two input vectors
/// (16 words each, read *backwards*, so table slot `k` corresponds to source
/// index `15 - k`):
///
/// ```text
/// t_unv[k] = (1 - (1-A)^2)·B^2 / 2 + (1-A)^2      "unvoiced"
/// t_mid[k] = (1 - A^2)·B^2 / 2 + A^2              "mixed"
/// t_voi[k] = (1-B)^2·(1 - A^2) / 2 + A^2          "voiced"
/// ```
///
/// where `A = w_a[j]`, `B = w_b[j]` and every product is the Q15 `x·y·2 >> 16`
/// idiom. Each codebook entry is a 32-bit word of 16 two-bit symbols; symbol 1
/// selects `t_unv`, 2 selects `t_voi` and 0/3 select `t_mid`. The selected
/// weights are dotted against `w_c` in 64 bits, normalised, and the entry with
/// the smallest (exponent, mantissa) wins — an exact zero returns immediately.
///
/// `mode == 0` scans indices `0 ..= 0x38` and then jumps to
/// `0x38 + 2^(nbits-1)`, covering `0x38 + 2^nbits` candidates at stride 1;
/// otherwise it scans `2^nbits` candidates at stride `2^(7-nbits)`, i.e. a
/// 128-entry book sub-sampled. `nbits <= 7`.
fn voicing_codebook_search(
    w_a: &[i16],
    w_b: &[i16],
    w_c: &[i16],
    book: &[u32],
    nbits: u8,
    mode: i16,
) -> u32 {
    let mut t_unv = [0i16; 16];
    let mut t_mid = [0i16; 16];
    let mut t_voi = [0i16; 16];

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

        t_unv[k] =
            high16((ina2.wrapping_mul(b2).wrapping_mul(2) >> 1).wrapping_add(na2.wrapping_shl(16)));
        t_mid[k] =
            high16((ia2.wrapping_mul(b2).wrapping_mul(2) >> 1).wrapping_add(a2.wrapping_shl(16)));
        t_voi[k] =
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
                    1 => t_unv[k],
                    2 => t_voi[k],
                    _ => t_mid[k],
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

/// `0x1030c360` — quantise one IMBE frame's spectral envelope into the channel
/// bit stream, interleave the frame, and promote the current parameter block.
///
/// This is the encode-side mirror of the decoder's `0x1030bfd0` tail, and it
/// runs the same three routines in the opposite direction:
///
/// 1. [`unpack_nibbles`] (`0x10311b00`) reads the **per-harmonic bit
///    allocation** for `cur[2]` harmonics out of the packed nibble table at
///    `0x10381428` into a 56-word scratch. The allocation is a function of the
///    harmonic count alone, so the encoder and the decoder derive it
///    independently and never transmit it.
/// 2. [`code_log_mags_with_voicing`] (`0x10311fa0`) with `encode = 1` codes the
///    log-magnitude residual into the payload, bracketed by the unvoiced-band
///    attenuation, and emits the alternating framing bit from `prev[0x44]`.
/// 3. [`imbe_frame_deinterleave`] (`0x10312fc0`) permutes the finished
///    payload from parameter order into channel order (SPEC §3.2). The
///    direction flag is the opposite of the one the decoder uses, so a single
///    routine serves both sides.
///
/// Then `cur[0] = 1` — the frame is unconditionally marked *speech*, because
/// only the speech path reaches this function — and [`copy_params_padded`]
/// (`0x10311a20`) promotes `cur` into `prev` with `mask` landing in
/// `prev[0x45]`, which is what makes the next frame's prediction work.
///
/// `pos` is the channel bit cursor. In the original it is a `short **` cell
/// that the quantisation hub `0x1030bda0` left pointing into `chan`; here it is
/// an index into `chan`, which is the same thing for every reachable call.
///
/// The original also passes `alloc` to `copy_params_padded` as a fourth argument that
/// the callee never reads; it is not modelled.
///
/// Domain: `alloc[0] == 0` (an IMBE allocation vector) — the interleave is
/// IMBE-only. `cur[2]` is the harmonic count *L*, 9…56.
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
    // The original's 112-byte stack local.
    let mut hbits = [0u16; 56];
    unpack_nibbles(&mut hbits, cur[2], nib_tbl);

    code_log_mags_with_voicing(
        prev, cur, mask, &hbits, chan, pos, 1, gain_book, weight, loading, band_tbl, cos_tbl,
    );

    let mut hbits_i = [0i16; 56];
    for (d, &x) in hbits_i.iter_mut().zip(hbits.iter()) {
        *d = x as i16;
    }
    imbe_frame_deinterleave(chan, cur[2], &hbits_i, alloc);

    cur[0] = 1;
    copy_params_padded(prev, cur, mask);
}
