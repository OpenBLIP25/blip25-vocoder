//! Payload bit handling: field packing and unpacking, the per-rate bit
//! allocation descriptors, and the frame interleavers.
use crate::engine::fixed::write_i32;
use crate::engine::params::triads_capped;
use crate::engine::vector::{copy16_batch3, copy16_batch4, fill16};

/// `0x10310250` — fold `n` one-bit-per-word values into a single word, MSB
/// first.
///
/// This is the inverse of the wrapper's bit unpacking: the channel bits arrive
/// as an array of 0/1 `i16`, and quantiser indices are reassembled from them
/// here. The original ORs the whole word rather than masking bit 0, so a
/// non-boolean input contaminates the result; that is reproduced.
/// `n` is tested as signed, so a non-positive count yields 0.
pub(crate) fn pack_bits_i16(bits: &[i16], n: i16) -> u16 {
    let mut acc: u16 = 0;
    if n > 0 {
        for &b in &bits[..n as usize] {
            acc = acc.wrapping_mul(2) | b as u16;
        }
    }
    acc
}

/// `0x10310280` — unpack the low `n` bits of `word` into one bit per output
/// element, most significant first.
///
/// `dst[n-1]` receives bit 0, `dst[n-2]` bit 1 and so on. The source is
/// shifted *arithmetically* as a 16-bit value, so asking for more than 16 bits
/// replicates the sign. Returns the number of words written (the original
/// returns a pointer one past the end).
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

/// `0x10310310` — unpack `n` bits of `word` at a moving cursor.
///
/// A one-line wrapper over [`unpack_bits`] (`0x10310280`) that keeps the write
/// cursor in memory: the destination pointer is read from `*cursor`, `n` bits
/// are written there most significant first, and the advanced pointer is stored
/// back. This is how the frame packer walks a bit array field by field.
pub(crate) fn emit_bits(cursor: &mut usize, dst: &mut [i16], n: i16, word: i16) {
    let at = *cursor;
    let written = unpack_bits(word, &mut dst[at..], n);
    *cursor = at.wrapping_add(written as usize);
}

/// [`emit_bits`] over an `i16` bit array with a word cursor.
pub(crate) fn emit_bits_i16(bits: &mut [i16], pos: &mut i32, n: i16, word: i16) {
    let mut c = *pos as usize;
    emit_bits(&mut c, bits, n, word);
    *pos = c as i32;
}

/// [`read_field_l1_batch4`] (`0x103102e0`) over an `i16` bit array addressed by a word
/// cursor. Only the `n` words the field occupies are ever touched.
pub(crate) fn read_field_i16(bits: &[i16], pos: &mut i32, n: i16) -> u16 {
    let r = pack_bits_i16(&bits[*pos as usize..], n);
    *pos = pos.wrapping_add(n as i32);
    r
}

/// `0x103102e0` in its `i16`-payload form: fold `n` one-bit-per-word values
/// into a word and advance the cursor. The layer-1 port takes a `&[u16]`
/// payload; the quantiser above holds the same buffer as `&mut [i16]`, so this
/// adapts the slice rather than duplicating the logic of [`pack_bits`].
pub(crate) fn read_field_al2b2(payload: &[i16], pos: &mut i32, n: i16) -> u16 {
    let at = *pos as usize;
    let v = pack_bits_i16(&payload[at..], n);
    *pos = pos.wrapping_add(n as i32);
    v
}

/// `0x10311b00` — unpack `p2-1` nibbles from the packed table at `0x10381428`.
///
/// A triangular index `((p2-9)*(p2+6))/2` selects a starting 16-bit word and
/// nibble within it; the routine then streams 4-bit values low-to-high,
/// reloading successive table words. This is a bit-allocation / quantiser
/// table read. `table` = the `i16` at `0x10381428`; `out` receives `p2-1`
/// nibble values. Valid for `p2` in the range the codec actually uses (≥ ~9,
/// so the index and output length are non-negative).
pub(crate) fn unpack_nibbles(out: &mut [u16], p2: i16, table: &[i16]) {
    let mut s8 = p2 - 2;
    let uv5 = ((p2 as i32 - 9).wrapping_mul(p2 as i32 + 6) >> 1) as u32;
    let uv3_init = (uv5 as u16 as i16) >> 2;
    let mut iv2 = (uv5 & 0xffff).wrapping_add((uv3_init as u32).wrapping_mul(0xffff_fffc)) as i32;
    let mut iv7 = uv3_init as i32 + 1;
    let shift0 = (((iv2 as u8) & 7) as u32) << 2;
    let mut uv3: u16 = ((table[uv3_init as usize] as i32) >> shift0) as u16;
    let mut oi = 0usize;
    while s8 >= 0 {
        let uv4 = uv3 & 0xf;
        uv3 = ((uv3 as i16) >> 4) as u16;
        iv2 += 1;
        out[oi] = uv4;
        oi += 1;
        s8 -= 1;
        if (iv2 as i16) > 3 {
            let s6 = iv7 as i16;
            iv7 += 1;
            uv3 = table[s6 as usize] as u16;
            iv2 = 0;
        }
    }
}

/// `0x1030c300` — fill the IMBE frame's bit-allocation descriptor.
///
/// The 13-word block is laid out as
/// `[0]=0, [1]=1, [2]=total, [3]=0, [4]=12, [5]=8, [6..13]=per-vector counts`;
/// word 2 is filled in by summing words 4, 5 and 6..12, giving **88** — the
/// IMBE payload size. Ghidra's `undefined4` writes are pairs of `i16`.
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

/// `0x1030bc70` — fill the AMBE frame's bit-allocation descriptor for `mode`.
///
/// Same 13-word layout as [`imbe_bit_alloc`]. `mode` is clamped to 0..=4 and
/// stored in word 3; it progressively strips bits off the last vectors, giving
/// totals 49, 48, 47, 46 and 45 — mode 0 being AMBE half rate's 49 payload
/// bits.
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

/// `0x1030b8e0` — install the frame's bit-allocation descriptor and the
/// default AGC configuration.
///
/// Called from both `dec_init` (`0x10309cd0`) and `enc_init` (`0x10309ea0`).
/// `mode == 0` selects IMBE (four fields, 88 payload bits,
/// [`imbe_bit_alloc`]); any other value selects AMBE half-rate
/// with sub-mode 0 (nine fields, 49 payload bits,
/// [`ambe_bit_alloc`]) — note the AMBE sub-mode is hard-wired to
/// 0 here, so the reduced 48/47/46/45-bit variants are not reachable through
/// `init`. The AGC block is written unconditionally, before the branch.
///
/// Returns 0 always (`xor eax,eax`).
pub(crate) fn init_bit_alloc_and_agc(mode: i16, alloc: &mut [i16; 13], agc: &mut [i16]) -> i32 {
    init_agc_config(agc);
    if mode == 0 {
        imbe_bit_alloc(alloc);
    } else {
        ambe_bit_alloc(alloc, 0);
    }
    0
}

/// `0x1030bd40` — write the default contents of the 146-byte gain/AGC control
/// block.
///
/// Four 32-bit fields, then 56 zero words, then `0x38003333`, two zero dwords
/// and three zero words. `st` is the block viewed as `i16`; it must be at least
/// 73 words long. The interesting immediates are `0x00ff0001` (a pair of byte
/// flags plus a 16-bit limit), `0x0000000f`, `0x00004027` and `0x38003333`.
fn init_agc_config(st: &mut [i16]) {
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

/// `0x10312cb0` — interleave (or de-interleave) a frame's quantiser fields.
///
/// The channel bits are held one per `i16`. In the transmit direction
/// (`store != 0`) the fields are gathered from `buf` into a local frame image
/// and written back; in the receive direction (`store == 0`) `buf` is copied
/// into the image first and the fields are scattered out of it. The image
/// orders the nine fields as `b1, b0, b2, b3, b4, b5, b6, b7, b8` — note `b1`
/// leads, not `b0`.
///
/// The permutation is two-pass and MSB-first: the leading 4 bits of `b0..b5`
/// (8 of `b3`) and the leading 3 of `b6`, `b7` and 1 of `b8` are moved first, in
/// field order, and only then the remainders. That places every field's most
/// significant bits at the front of the channel stream, where the transport's
/// stronger FEC sits.
///
/// `cfg` is the allocation vector the codec builds at `init` (`state+0x7a0`):
/// `cfg[2]` is the total bit count and `cfg[4..13]` are `b0..b8`.
///
/// Domain: the AMBE allocations (49, 48, 47, 46, 45 bits). The IMBE vector
/// (`12, 8, 6, 62` with five trailing zeros) makes the fixed 35-bit first pass
/// exceed the 88-bit payload and reads uninitialised stack.
pub(crate) fn frame_bit_permute(buf: &mut [i16], cfg: &[i16], store: i16) {
    let mut img = [0i16; 192];
    let st = store != 0;
    if !st {
        copy16_batch3(&mut img, buf, cfg[2]);
    }

    let (b0, b1, b2, b3) = (cfg[4], cfg[5], cfg[6], cfg[7]);
    let (b4, b5, b6, b7, b8) = (cfg[8], cfg[9], cfg[10], cfg[11], cfg[12]);

    // The eighteen moves as `(image offset, word count)`. Pass 1 is the leading
    // bits of every field in image order; pass 2 the remainders, in a
    // deliberately different order. Building the schedule and running it
    // through one loop is the same eighteen moves in the same order, and saves
    // the eighteen inlined copies of the call setup.
    let p1 = b1;
    let p2 = p1.wrapping_add(b0);
    let p3 = p2.wrapping_add(b2);
    let p4 = p3.wrapping_add(b3);
    let p5 = p4.wrapping_add(b4);
    let p6 = p5.wrapping_add(b5);
    let p7 = p6.wrapping_add(b6);
    let q = b3.wrapping_add(b2).wrapping_add(b0).wrapping_add(b1);
    let q1 = q.wrapping_add(b4);
    let q2 = q1.wrapping_add(b5);
    let q3 = q2.wrapping_add(b6);
    let sched: [(i16, i16); 18] = [
        (0, 4),
        (p1, 4),
        (p2, 4),
        (p3, 8),
        (p4, 4),
        (p5, 4),
        (p6, 3),
        (p7, 3),
        (p7.wrapping_add(b7), 1),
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
        let moved = copy16_batch4(&mut buf[cur..], &mut img[off as usize..], n, st);
        cur = cur.wrapping_add(moved as usize);
    }

    if st {
        copy16_batch3(buf, &img, cfg[2]);
    }
}

/// `0x10312fe0` — interleave (or de-interleave) an **IMBE** 88-bit frame
/// between natural info-vector order and channel order.
///
/// Reached through the two one-line wrappers `0x10312fa0` (`store = true`, the
/// encoder's pack) and `0x10312fc0` (`store = false`, the decoder's unpack).
/// `chan` is the channel-order bit array, one payload bit per `i16`;
/// `hbits[k]` is the number of bits harmonic `k` was allocated (the output of
/// [`unpack_nibbles`], `0x10311b00`); `alloc` is the frame's
/// bit-allocation descriptor, of which word 2 (the payload total, 88), word 5
/// (8) and word 6 (6) are used.
///
/// The routine works through a 192-word stack scratch holding the frame in
/// natural order. Unpacking snapshots `chan` into it first; packing writes it
/// back at the end. The channel image is then laid out as
///
/// | channel words | source |
/// |---|---|
/// | `0 ..6` | scratch `0..6` |
/// | `6 ..9` | scratch `81..84` |
/// | `9 ..48` | harmonic bit planes, MSB first |
/// | `48 ..48+t` | scratch `8..8+t` |
/// | `48+t..50+t` | scratch `84..86` |
/// | `50+t..84` | more harmonic bit planes |
/// | `84 ..85` | scratch `86` |
/// | `85 ..87` | scratch `6..8` |
/// | `87 ..88` | scratch `87` |
///
/// where `t = triads_capped(nharm)` (`0x10312480`). The harmonic planes are
/// emitted by [`interleave_walk`] (`0x103131f0`), which sweeps a threshold
/// `off` down from the largest allocation: on each pass it visits harmonics
/// `0 ..nharm-1` and emits the bit at position `hbits[k] - off` of harmonic
/// `k`'s field whenever that is non-negative. The two walks share one cursor
/// set, so the second resumes exactly where the first stopped — which is how
/// the most significant harmonic bits end up before the gain/PRBA words and the
/// rest after them.
///
/// **This is IMBE-only.** The fixed `0x30`-word first-walk boundary and the
/// `total - 4` second only balance for an 88-bit payload; applied to the 49-bit
/// AMBE vector the layout runs past the end of the frame, exactly as SPEC §3.1
/// records for the mirror-image AMBE-only packer.
fn interleave_imbe_frame(chan: &mut [i16], nharm: i16, hbits: &[i16], alloc: &[i16], store: bool) {
    let mut scratch = [0i16; 192];
    let total = alloc[2];
    let f5 = alloc[5];
    let f6 = alloc[6];

    if !store {
        copy16_batch3(&mut scratch, chan, total);
    }

    let mut o = copy_seg(chan, 0, &mut scratch, 0, 6, store);
    let tail = (total.wrapping_sub(f6).wrapping_sub(1)) as i32; // scratch word of the b2 field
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
        copy16_batch3(chan, &scratch, total);
    }
}

/// `0x103131f0` — one pass of the bit de/interleaver.
///
/// Walks a table of signed steps, advancing a cursor through `data` by each
/// step; whenever `steps[k] - off` is non-negative that position is exchanged
/// with the next word of `out` (read when `store` is false, written when it is
/// true). After `limit` steps the walk restarts from `base` with `off`
/// decremented, which is what sweeps the diagonal of the interleaving matrix.
/// Runs until the `out` cursor reaches `out_end`.
///
/// The original passes the three cursors by pointer and updates them in place;
/// they are `&mut` here, and word indices replace the raw addresses.
/// The returned value is the updated `off`.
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

/// One `0x10312f30` copy step, with word indices instead of pointers: moves
/// `n` words between the channel array and the scratch (into the scratch when
/// `store`), and returns the advanced channel cursor. A non-positive `n` leaves
/// the cursor alone.
fn copy_seg(chan: &mut [i16], o: i32, scratch: &mut [i16], s: i32, n: i16, store: bool) -> i32 {
    copy16_batch4(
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

/// `0x10312fa0` — the encoder's IMBE frame packer.
///
/// A one-line wrapper that calls [`interleave_imbe_frame`] (`0x10312fe0`) with
/// its store flag set, i.e. natural info-vector order in, channel order out.
/// The matching de-interleaver is `0x10312fc0`.
pub(crate) fn pack_imbe_frame(chan: &mut [i16], nharm: i16, hbits: &[i16], alloc: &[i16]) {
    interleave_imbe_frame(chan, nharm, hbits, alloc, true);
}

/// `0x10312fc0` — de-interleave an 88-bit IMBE channel frame into parameter
/// order.
///
/// A three-instruction wrapper: `interleave_imbe_frame(chan, nharm, hbits,
/// alloc, store = false)` (`0x10312fe0`, SPEC §3.2). The `store` flag is the
/// direction switch inside [`copy16_batch4`]; hard-wiring it to `false`
/// makes this the **unpack** direction — the frame image is read into the
/// routine's scratch and the parameter fields are written back out over `chan`.
/// The encoder's packing side calls `0x10312fe0` directly with `store = true`.
pub(crate) fn imbe_frame_deinterleave(chan: &mut [i16], nharm: i16, hbits: &[i16], alloc: &[i16]) {
    interleave_imbe_frame(chan, nharm, hbits, alloc, false);
}
