//! Payload bit handling: field packing and unpacking, the per-rate bit
//! allocation descriptors, and the frame interleavers.

use crate::engine::fixed::write_i32;
use crate::engine::params::triads_capped;
use crate::engine::vector::{copy16, copy16_dir, fill16};

/// Fold `n` one-bit-per-word values into a single word, most significant first.
///
/// Payload bits are held one per `i16`; quantiser indices are reassembled from
/// them here. The reference ORs the whole word rather than masking bit 0, so a
/// non-boolean input contaminates the result; that is reproduced. `n` is tested
/// as signed, so a non-positive count yields 0.
///
/// Reference routine: `0x10310250`.
pub(crate) fn pack_bits_i16(bits: &[i16], n: i16) -> u16 {
    let mut acc: u16 = 0;
    if n > 0 {
        for &b in &bits[..n as usize] {
            acc = acc.wrapping_mul(2) | b as u16;
        }
    }
    acc
}

/// Unpack the low `n` bits of `word` into one bit per element of `dst`, most
/// significant first.
///
/// `dst[n-1]` receives bit 0, `dst[n-2]` bit 1 and so on. The source is shifted
/// *arithmetically* as a 16-bit value, so asking for more than 16 bits
/// replicates the sign. A non-positive `n` writes nothing. Returns `n`
/// unchanged: the number of words written when it is positive.
///
/// Reference routine: `0x10310280`.
fn unpack_bits(word: i16, dst: &mut [i16], n: i16) -> i16 {
    let mut w = word;
    let mut i = n.wrapping_sub(1);
    while i >= 0 {
        dst[i as usize] = w & 1;
        w >>= 1;
        i -= 1;
    }
    n
}

/// Write an `n`-bit field at a moving cursor.
///
/// The low `n` bits of `word` are written to `dst[*cursor..]`, one per word and
/// most significant first ([`unpack_bits`]), and `*cursor` is advanced past
/// them. This is how the frame packers lay a payload down field by field.
///
/// Reference routine: `0x10310310`.
pub(crate) fn emit_bits(cursor: &mut usize, dst: &mut [i16], n: i16, word: i16) {
    let at = *cursor;
    let written = unpack_bits(word, &mut dst[at..], n);
    *cursor = at.wrapping_add(written as usize);
}

/// [`emit_bits`] with the cursor held as an `i32` word index, the form the
/// frame coders keep it in.
pub(crate) fn emit_bits_i16(bits: &mut [i16], pos: &mut i32, n: i16, word: i16) {
    let mut c = *pos as usize;
    emit_bits(&mut c, bits, n, word);
    *pos = c as i32;
}

/// Read an `n`-bit field at a moving cursor.
///
/// The `n` one-bit words at `payload[*pos..]` are folded into a value, most
/// significant first ([`pack_bits_i16`]), and `*pos` is advanced by `n`. Only
/// the `n` words the field occupies are touched.
///
/// Reference routine: `0x103102e0`.
pub(crate) fn read_field(payload: &[i16], pos: &mut i32, n: i16) -> u16 {
    let at = *pos as usize;
    let v = pack_bits_i16(&payload[at..], n);
    *pos = pos.wrapping_add(n as i32);
    v
}

/// Read the IMBE field widths for a frame of `n` harmonics from the packed
/// allocation table at `0x10381428`.
///
/// For each harmonic count from 9 up the table holds a row of `n-1` four-bit
/// widths — the five block-mean coefficients first, then the `n-6` block
/// coefficients — packed four to a word, low nibble first. Rows are contiguous,
/// so the row for `n` starts at nibble `(n-9)(n+6)/2`. `out` receives the `n-1`
/// widths; `table` must be the `i16` table at `0x10381428`.
///
/// Domain: `n >= 9`, so that the row index is non-negative.
///
/// Reference routine: `0x10311b00`.
pub(crate) fn unpack_nibbles(out: &mut [u16], n: i16, table: &[i16]) {
    let mut remaining = n - 2;
    let tri = ((n as i32 - 9).wrapping_mul(n as i32 + 6) >> 1) as u32;
    let word0 = (tri as u16 as i16) >> 2;
    let mut nib = (tri & 0xffff).wrapping_add((word0 as u32).wrapping_mul(0xffff_fffc)) as i32;
    let mut next_word = word0 as i32 + 1;
    let shift0 = (((nib as u8) & 7) as u32) << 2;
    let mut bits: u16 = ((table[word0 as usize] as i32) >> shift0) as u16;
    let mut oi = 0usize;
    while remaining >= 0 {
        let nibble = bits & 0xf;
        bits = ((bits as i16) >> 4) as u16;
        nib += 1;
        out[oi] = nibble;
        oi += 1;
        remaining -= 1;
        if (nib as i16) > 3 {
            let w = next_word as i16;
            next_word += 1;
            bits = table[w as usize] as u16;
            nib = 0;
        }
    }
}

/// Fill the IMBE frame's bit-allocation descriptor.
///
/// The 13-word descriptor is
///
/// | word | meaning |
/// |---|---|
/// | 0 | codec: 0 = IMBE, 1 = AMBE |
/// | 1 | always 1 |
/// | 2 | total payload bits |
/// | 3 | AMBE sub-mode (0 for IMBE) |
/// | 4..13 | nine field widths |
///
/// For IMBE the widths are 12 (the most the voicing field can take), 8 (pitch),
/// 6 (gain) and 62 (the remainder), then five zeros. Word 2 is their sum,
/// **88**, the IMBE payload size.
///
/// Reference routine: `0x1030c300`.
#[inline(never)]
pub(crate) fn imbe_bit_alloc(t: &mut [i16; 13]) {
    t[0] = 0;
    t[1] = 1;
    t[3] = 0;
    t[4] = 12;
    t[5] = 8;
    t[6] = 6;
    t[7] = 0x3e;
    t[8] = 0;
    t[9] = 0;
    t[10] = 0;
    t[11] = 0;
    t[12] = 0;

    let mut total = t[5].wrapping_add(t[4]);
    t[2] = total;
    for i in 0..7 {
        total = total.wrapping_add(t[6 + i]);
        t[2] = total;
    }
}

/// Fill the AMBE frame's bit-allocation descriptor for sub-mode `mode`.
///
/// Same 13-word layout as [`imbe_bit_alloc`], with word 0 set to 1. The nine
/// widths in words 4..13 are 5, 7, 5, 9, 7, 5, 4, 4, 3 for sub-mode 0, the 49
/// payload bits of AMBE half rate. As in the IMBE descriptor the voicing width
/// (5) comes first and the pitch width (7) second; the gain (5), the two PRBA
/// vectors (9, 7) and the four block codebooks (5, 4, 4, 3) follow. `mode` is
/// clamped to `0..=4` and stored in word 3; sub-modes 1 to 4 trim the last
/// fields, giving totals of 48, 47, 46 and 45.
///
/// Reference routine: `0x1030bc70`.
pub(crate) fn ambe_bit_alloc(t: &mut [i16; 13], mode: i16) {
    let mode = mode.clamp(0, 4);
    t[3] = mode;
    t[0] = 1;
    t[1] = 1;
    t[4] = 5;
    t[5] = 7;
    t[6] = 5;
    t[7] = 9;
    t[8] = 7;
    t[9] = 5;
    t[10] = 4;
    t[11] = 4;
    t[12] = 3;
    match mode {
        1 => t[12] = 2,
        3 => {
            t[11] = 3;
            t[12] = 1;
        }
        4 => {
            t[10] = 3;
            t[11] = 3;
            t[12] = 1;
        }
        2 => t[12] = 1,
        _ => {}
    }

    let mut total = t[4].wrapping_add(t[5]);
    t[2] = total;
    for i in 0..7 {
        total = total.wrapping_add(t[6 + i]);
        t[2] = total;
    }
}

/// Install a stream's bit-allocation descriptor and reset its previous-frame
/// parameter block.
///
/// Called from both `dec_init` and `enc_init`. `mode == 0` selects IMBE
/// ([`imbe_bit_alloc`], 88 payload bits); any other value selects AMBE half
/// rate ([`ambe_bit_alloc`], 49 bits). The AMBE sub-mode is hard-wired to 0
/// here, so the reduced 48- to 45-bit variants are not reachable through
/// `init`.
///
/// `prev` is each side's previous-frame parameter block (`+0x580` in the
/// decoder state, `+0xabc` in the encoder's); [`init_prev_params`] resets it
/// unconditionally, before the branch.
///
/// Always returns 0.
///
/// Reference routine: `0x1030b8e0`.
pub(crate) fn init_bit_alloc_and_prev_params(
    mode: i16,
    alloc: &mut [i16; 13],
    prev: &mut [i16],
) -> i32 {
    init_prev_params(prev);
    if mode == 0 {
        imbe_bit_alloc(alloc);
    } else {
        ambe_bit_alloc(alloc, 0);
    }
    0
}

/// Write the power-on contents of the previous-frame parameter block, 146
/// bytes with the words that trail it.
///
/// It is a speech frame with no history: class 1, tone code `0xff` (none),
/// `L = 15`, every band unvoiced, `w0 = 0x4027`, word 7 zero and 56 zero
/// magnitudes. Words 0x40 and 0x41 are `0x3333` and `0x3800`, and the seven
/// words after them, 0x42..=0x48, are zero. `st` must be at least 73 words
/// long.
///
/// Reference routine: `0x1030bd40`.
fn init_prev_params(st: &mut [i16]) {
    write_i32(st, 0, 0x00ff_0001);
    write_i32(st, 2, 0x0000_000f);
    write_i32(st, 4, 0);
    write_i32(st, 6, 0x0000_4027);
    fill16(&mut st[8..], 0, 0x38);
    write_i32(st, 64, 0x3800_3333);
    write_i32(st, 66, 0);
    write_i32(st, 68, 0);
    fill16(&mut st[70..], 0, 3);
}

/// Interleave or de-interleave an AMBE frame's fields, in place.
///
/// `buf` holds the frame one bit per `i16`. Below, `b0..b8` name the nine
/// widths in *descriptor* order, `cfg[4..13]`, so `b0` is the voicing field
/// and `b1` the pitch. In *field order* the fields are concatenated as
/// `b1, b0, b2, b3, b4, b5, b6, b7, b8` — pitch first, then voicing, gain and
/// the six spectral fields — each most significant bit first. *Channel order*
/// is two passes over that image: first the leading 4 bits of `b1`, `b0`,
/// `b2`, `b4` and `b5` (8 of `b3`), the leading 3 of `b6` and `b7` and the
/// first of `b8`, in image order, 35 bits in all; then the remainders, in the
/// order `b0, b2, b1, b4, b3, b5, b6, b7, b8`. Every field's most significant
/// bits therefore sit at the front of the channel stream.
///
/// `store == 0` turns field order into channel order, the encoder's direction;
/// `store != 0` turns channel order back into field order, the decoder's.
///
/// `cfg` is the allocation descriptor ([`ambe_bit_alloc`]; `state+0x7a0` in
/// the decoder): `cfg[2]` is the total bit count and `cfg[4..13]` the widths of
/// `b0..b8`.
///
/// Domain: the AMBE allocations (49, 48, 47, 46, 45 bits). The IMBE descriptor
/// (`12, 8, 6, 62` and five zeros) does not fit the fixed 35-bit first pass.
///
/// Reference routine: `0x10312cb0`.
pub(crate) fn frame_bit_permute(buf: &mut [i16], cfg: &[i16], store: i16) {
    let mut img = [0i16; 192];
    let st = store != 0;
    if !st {
        copy16(&mut img, buf, cfg[2]);
    }

    let (b0, b1, b2, b3) = (cfg[4], cfg[5], cfg[6], cfg[7]);
    let (b4, b5, b6, b7, b8) = (cfg[8], cfg[9], cfg[10], cfg[11], cfg[12]);

    // The eighteen moves as `(image offset, word count)`. Pass 1 is the leading
    // bits of every field in image order; pass 2 the remainders, in the
    // reference's own, different, order.
    let off1 = b1;
    let off2 = off1.wrapping_add(b0);
    let off3 = off2.wrapping_add(b2);
    let off4 = off3.wrapping_add(b3);
    let off5 = off4.wrapping_add(b4);
    let off6 = off5.wrapping_add(b5);
    let off7 = off6.wrapping_add(b6);
    let q = b3.wrapping_add(b2).wrapping_add(b0).wrapping_add(b1);
    let q1 = q.wrapping_add(b4);
    let q2 = q1.wrapping_add(b5);
    let q3 = q2.wrapping_add(b6);
    let sched: [(i16, i16); 18] = [
        (0, 4),
        (off1, 4),
        (off2, 4),
        (off3, 8),
        (off4, 4),
        (off5, 4),
        (off6, 3),
        (off7, 3),
        (off7.wrapping_add(b7), 1),
        (b1.wrapping_add(4), b0 - 4),
        (b0.wrapping_add(b1).wrapping_add(4), b2 - 4),
        (4, b1 - 4),
        (q.wrapping_add(4), b4 - 4),
        (
            q.wrapping_sub(b3).wrapping_add(8),
            (b3 as u16).wrapping_sub(8) as i16,
        ),
        (q1.wrapping_add(4), b5 - 4),
        (q2.wrapping_add(3), b6 - 3),
        (q3.wrapping_add(3), b7 - 3),
        (b7.wrapping_add(q3).wrapping_add(1), b8 - 1),
    ];

    let mut cur = 0usize;
    for &(off, n) in sched.iter() {
        let moved = copy16_dir(&mut buf[cur..], &mut img[off as usize..], n, st);
        cur = cur.wrapping_add(moved as usize);
    }

    if st {
        copy16(buf, &img, cfg[2]);
    }
}

/// Interleave or de-interleave an **IMBE** 88-bit frame between field order
/// and channel order, in place.
///
/// Reached through two wrappers, [`imbe_deinterleave`] (`store = true`) and
/// [`imbe_interleave`] (`store = false`). `chan` is the frame, one bit
/// per `i16`; `nharm` is the harmonic count `L`; `hbits[k]` is the width of the
/// `k`-th variable-width coefficient field (the output of [`unpack_nibbles`]);
/// `alloc` is the frame's bit-allocation descriptor, of which word 2 (the
/// payload total, 88), word 5 (the pitch width, 8) and word 6 (the gain width,
/// 6) are used.
///
/// Field order is: pitch, the voicing field of `t = triads_capped(nharm)` bits
/// ([`triads_capped`]), the coefficient fields back to back, the gain, and one
/// final bit. A 192-word scratch holds the frame in that order. With `store`
/// false the frame arrives in field order: it is snapshotted into the scratch
/// and every channel word is read from its scratch source. With `store` true
/// the frame arrives in channel order: every channel word is written to its
/// scratch position, and the scratch is copied back at the end. The
/// correspondence is
///
/// | channel words | field-order (scratch) words |
/// |---|---|
/// | `0 ..6` | `0..6`, the top six pitch bits |
/// | `6 ..9` | `81..84`, the top three gain bits |
/// | `9 ..48` | coefficient bit planes, most significant first |
/// | `48 ..48+t` | `8..8+t`, the voicing field |
/// | `48+t..50+t` | `84..86`, the next two gain bits |
/// | `50+t..84` | the remaining coefficient bit planes |
/// | `84 ..85` | `86`, the last gain bit |
/// | `85 ..87` | `6..8`, the low two pitch bits |
/// | `87 ..88` | `87`, the final bit |
///
/// The bit planes are produced by [`interleave_walk`], which sweeps a threshold
/// `off` down from the largest allocation: each sweep visits fields
/// `0..nharm-1` and takes the bit at offset `hbits[k] - off` into field `k`
/// whenever that is non-negative, so bits of equal weight travel together. The
/// two walks share one set of cursors, so the second resumes exactly where the
/// first stopped.
///
/// **This is IMBE-only.** The fixed 48-word boundary of the first walk and the
/// `total - 4` of the second only balance for an 88-bit payload; on a 49-bit
/// AMBE descriptor the layout runs past the end of the frame.
///
/// Reference routine: `0x10312fe0`.
fn interleave_imbe_frame(chan: &mut [i16], nharm: i16, hbits: &[i16], alloc: &[i16], store: bool) {
    let mut scratch = [0i16; 192];
    let total = alloc[2];
    let f5 = alloc[5];
    let f6 = alloc[6];

    if !store {
        copy16(&mut scratch, chan, total);
    }

    let mut o = copy_seg(chan, 0, &mut scratch, 0, 6, store);
    let tail = (total.wrapping_sub(f6).wrapping_sub(1)) as i32; // first scratch word of the gain field
    o = copy_seg(chan, o, &mut scratch, tail, 3, store);

    // The threshold sweep starts at the largest per-harmonic allocation.
    let limit = nharm.wrapping_sub(1);
    let mut off: i16 = 0;
    if limit > 0 {
        for &h in &hbits[..limit as u16 as usize] {
            if off < h {
                off = h;
            }
        }
    }
    let triads = triads_capped(nharm);
    let mut cnt: i16 = 1;
    let base = (triads as i32).wrapping_add(f5 as i32) as isize;
    let mut dpos = base;
    let mut spos: isize = 0;

    if o < 0x30 {
        let mut op = o as usize;
        off = interleave_walk(
            chan,
            &mut op,
            0x30,
            &mut scratch,
            &mut dpos,
            hbits,
            &mut spos,
            &mut cnt,
            base,
            off,
            limit,
            store,
        );
        o = op as i32;
    }

    o = copy_seg(chan, o, &mut scratch, f5 as i32, triads, store);
    o = copy_seg(chan, o, &mut scratch, tail.wrapping_add(3), 2, store);

    let end2 = (total as i32).wrapping_sub(4);
    if o < end2 {
        let mut op = o as usize;
        interleave_walk(
            chan,
            &mut op,
            end2 as usize,
            &mut scratch,
            &mut dpos,
            hbits,
            &mut spos,
            &mut cnt,
            base,
            off,
            limit,
            store,
        );
        o = op as i32;
    }

    o = copy_seg(chan, o, &mut scratch, tail.wrapping_add(5), 1, store);
    o = copy_seg(chan, o, &mut scratch, 6, 2, store);
    copy_seg(
        chan,
        o,
        &mut scratch,
        (total as i32).wrapping_sub(1),
        1,
        store,
    );

    if store {
        copy16(chan, &scratch, total);
    }
}

/// One run of the bit-plane walk that [`interleave_imbe_frame`] performs twice.
///
/// `steps[k]` is the width of field `k`; the fields lie back to back in `data`
/// from `base_pos`. A sweep visits the `limit` fields in turn, and for each one
/// whose `steps[k] - off` is non-negative, the bit at that offset into the
/// field is exchanged with the next word of `out`: read from `data` when
/// `store` is false, written to it when true. After `limit` fields the sweep
/// restarts at `base_pos` with `off` one lower, so successive sweeps take
/// successively less significant bits. The run ends when `*out_pos` reaches
/// `out_end`.
///
/// The reference passes the cursors by pointer and updates them in place:
/// `out_pos`, `data_pos`, `step_pos` and `count` (the 1-based position within
/// the sweep) persist across calls, so a later call resumes mid-sweep. They are
/// word indices here. Returns the updated `off`.
///
/// Reference routine: `0x103131f0`.
fn interleave_walk(
    out: &mut [i16],
    out_pos: &mut usize,
    out_end: usize,
    data: &mut [i16],
    data_pos: &mut isize,
    steps: &[i16],
    step_pos: &mut isize,
    count: &mut i16,
    base_pos: isize,
    off: i16,
    limit: i16,
    store: bool,
) -> i16 {
    let mut off = off;
    while *out_pos < out_end {
        let s = steps[*step_pos as usize].wrapping_sub(off);
        if s >= 0 {
            let idx = (*data_pos + s as isize) as usize;
            if store {
                data[idx] = out[*out_pos];
            } else {
                out[*out_pos] = data[idx];
            }
            *out_pos += 1;
        }
        let d = steps[*step_pos as usize];
        *step_pos += 1;
        *count = count.wrapping_add(1);
        *data_pos += d as isize;
        if (limit as i32) < *count as i32 {
            *count = 1;
            off = off.wrapping_sub(1);
            *step_pos -= limit as isize;
            *data_pos = base_pos;
        }
    }
    off
}

/// One [`copy16_dir`] copy step, with word indices instead of pointers: moves
/// `n` words between the channel array and the scratch (into the scratch when
/// `store`), and returns the advanced channel cursor. A non-positive `n` leaves
/// the cursor alone.
fn copy_seg(chan: &mut [i16], o: i32, scratch: &mut [i16], s: i32, n: i16, store: bool) -> i32 {
    copy16_dir(
        &mut chan[o as usize..],
        &mut scratch[s as usize..],
        n,
        store,
    );
    if n > 0 {
        o.wrapping_add(n as i32)
    } else {
        o
    }
}

/// [`interleave_imbe_frame`] with `store = true`: channel order in, field order
/// out.
///
/// This is the direction the IMBE *decoder* applies to a received frame. The
/// opposite direction is [`imbe_interleave`].
///
/// Reference routine: `0x10312fa0`.
pub(crate) fn imbe_deinterleave(chan: &mut [i16], nharm: i16, hbits: &[i16], alloc: &[i16]) {
    interleave_imbe_frame(chan, nharm, hbits, alloc, true);
}

/// [`interleave_imbe_frame`] with `store = false`: field order in, channel
/// order out.
///
/// This is the direction the IMBE *encoder* applies to a finished frame. The
/// opposite direction is [`imbe_deinterleave`].
///
/// Reference routine: `0x10312fc0`.
pub(crate) fn imbe_interleave(chan: &mut [i16], nharm: i16, hbits: &[i16], alloc: &[i16]) {
    interleave_imbe_frame(chan, nharm, hbits, alloc, false);
}
