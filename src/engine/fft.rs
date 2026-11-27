//! Radix-2 complex FFT and the real-input forward / inverse transforms built
//! on it.

use crate::engine::fixed::high16;
use crate::engine::tables;
use crate::engine::vector::cplx_block_exp;

/// The complete in-place radix-2 FFT.
///
/// `buf` holds `2^log2n` interleaved `(re, im)` pairs, and the return value is
/// the block exponent of the result given that of the input, `exp_in`.
///
/// Growth is controlled pass by pass. The headroom of the block is measured
/// with [`cplx_block_exp`] at the start and again before every other pass
/// (in between it is assumed to drop by two bits per pass). A block that
/// still has headroom (more than 1) runs the plain pass; otherwise the
/// halving pass runs and the block exponent is credited (see
/// [`radix2_pass`]). The first pass scales by 1, 1/2 or 1/4 for a headroom of
/// 2 or more, 0..=1, or negative. Each halving is accumulated as the 16-bit
/// pattern `0xffff` — reproduced literally, because the reference adds it
/// into a 32-bit accumulator without sign extension — and the total is
/// subtracted from `exp_in`. The result is therefore `exp_in` plus the number
/// of halvings only in its low 16 bits, which is the part callers use.
///
/// Structure: [`bit_reverse`], then [`bfly_pairs`] for the first (twiddle-free)
/// pass, then `log2n - 1` twiddled passes with the span doubling each time.
///
/// Domain: `3 <= log2n <= 7` — the bit-reversal tables cover 8 to 128 points.
/// (The debug assertion also admits 2, but [`bit_reverse`] has no 4-point
/// table and would permute such a block with the 128-point one.)
///
/// Reference routine: `0x1031a370`.
pub(crate) fn fft(buf: &mut [i16], exp_in: i32, log2n: i16) -> i32 {
    let size = (1i32 << ((log2n as u8) & 0x1f)) as i16;
    let mut be = cplx_block_exp(buf, size) as i16;
    let mut acc: u32 = 0;
    if be < 2 {
        acc = 0xffff_ffff;
    }
    if be < 0 {
        acc = acc.wrapping_sub(1);
    }
    bit_reverse(buf, size);
    bfly_pairs(buf, size, acc as i16);
    acc &= 0xffff;

    // `bit_reverse` only has tables up to 128 points, and the stage twiddles
    // stop at span 64; beyond that the transform was never defined.
    debug_assert!((2..=7).contains(&log2n), "fft: log2n {log2n} out of range");
    let data = &mut buf[..2 * size as usize];
    for pass in 1..log2n {
        be = be.wrapping_sub(2);
        if (pass & 1) == 0 {
            be = cplx_block_exp(data, size) as i16;
        }
        let span = 1usize << pass;
        if be <= 1 {
            radix2_pass::<16>(data, span);
            acc = acc.wrapping_add(0xffff);
        } else {
            radix2_pass::<15>(data, span);
        }
    }
    exp_in.wrapping_sub(acc as i32)
}

/// In-place bit-reversal permutation for an FFT of `size`
/// points.
///
/// The swap lists are stored as *incremental* index deltas, after a leading
/// count: two running cursors start at the base of the buffer, each entry
/// advances them by its delta pair, and the two words at the resulting
/// positions are exchanged — then both cursors step one further and a second
/// exchange is made. Data is interleaved `(real, imag)`, which is why swaps
/// come in adjacent pairs.
///
/// Sizes 8, 16, 32 and 64 select their own table; anything else — including
/// 4, for which no table exists — falls to the 128-point table, which needs a
/// 256-word buffer.
///
/// Reference routine: `0x1031a870`.
fn bit_reverse(buf: &mut [i16], size: i16) {
    let tbl: &[i16] = match size {
        8 => &tables::BITREV8,
        16 => &tables::BITREV16,
        32 => &tables::BITREV32,
        64 => &tables::BITREV64,
        _ => &tables::BITREV128,
    };
    if tbl[0] <= 0 {
        return;
    }
    let (mut pa, mut pb) = (0isize, 0isize);
    for k in 0..tbl[0] as u16 as usize {
        let ia = pa + tbl[1 + 2 * k] as isize;
        pa = ia + 1;
        let ib = pb + tbl[2 + 2 * k] as isize;
        pb = ib + 1;
        buf.swap(ia as usize, ib as usize);
        buf.swap(pa as usize, pb as usize);
    }
}

/// Twiddles regrouped per FFT pass so [`radix2_pass`] reads them
/// contiguously: the pass of span `S` (2, 4, .. 64) owns `[S-2 .. 2S-2)`,
/// entry `k` being `tables::COS512[k * 256/S]` (cos) or
/// `tables::COS512[128 + k * 256/S]` (sin).
const fn stage_twiddles(sin: bool) -> [i16; 126] {
    let mut t = [0i16; 126];
    let mut span = 2usize;
    while span <= 64 {
        let stride = 256 / span;
        let mut k = 0;
        while k < span {
            t[span - 2 + k] = tables::COS512[k * stride + if sin { 128 } else { 0 }];
            k += 1;
        }
        span *= 2;
    }
    t
}

static STAGE_COS: [i16; 126] = stage_twiddles(false);

static STAGE_SIN: [i16; 126] = stage_twiddles(true);

/// Lane-expanded twiddles for the two shortest passes (span 2 and 4), where a
/// group is too short for the butterfly loop to vectorise. Lane `l` of a group
/// is word `l` of its even half; `.0[l]` multiplies the odd half's word `l`
/// and `.1[l]` its partner `l ^ 1`: `(c, -s)` on real lanes, `(c, s)` on
/// imaginary ones.
const fn lane_twiddles<const L: usize>() -> ([i32; L], [i32; L]) {
    let span = L / 2;
    let (mut a, mut b) = ([0i32; L], [0i32; L]);
    let mut l = 0;
    while l < L {
        let c = STAGE_COS[span - 2 + l / 2] as i32;
        let s = STAGE_SIN[span - 2 + l / 2] as i32;
        a[l] = c;
        b[l] = if l & 1 == 0 { -s } else { s };
        l += 1;
    }
    (a, b)
}

static LANES2: ([i32; 4], [i32; 4]) = lane_twiddles::<4>();

static LANES4: ([i32; 8], [i32; 8]) = lane_twiddles::<8>();

/// One twiddled FFT pass over the whole buffer, in its scaled or plain form.
///
/// The buffer is walked in groups of `2 * span` complex points; each group's
/// even half `e` is combined with its rotated odd half `o`:
///
/// ```text
/// t  = c*o.re - s*o.im        u  = c*o.im + s*o.re      (Q15 rotate)
/// e' = e/2 + (t, u)           o' = e/2 - (t, u)
/// ```
///
/// The reference has two routines for this. They are the same butterfly and
/// differ only in which 16 bits of the 32-bit result they keep: `SH = 16` is
/// the scaled pass (bits 16..=31, halving the block), `SH = 15` the plain one
/// (bits 15..=30, wrapping if the block has no headroom). Spans 2 and 4 are
/// handed to [`radix2_lanes`].
#[inline(always)]
fn radix2_pass<const SH: u32>(data: &mut [i16], span: usize) {
    match span {
        2 => radix2_lanes::<SH, 4>(data, &LANES2.0, &LANES2.1),
        4 => radix2_lanes::<SH, 8>(data, &LANES4.0, &LANES4.1),
        _ => {
            let cos = &STAGE_COS[span - 2..2 * span - 2];
            let sin = &STAGE_SIN[span - 2..2 * span - 2];
            for group in data.chunks_exact_mut(4 * span) {
                let (even, odd) = group.split_at_mut(2 * span);
                for (((e, o), &c), &s) in even
                    .chunks_exact_mut(2)
                    .zip(odd.chunks_exact_mut(2))
                    .zip(cos)
                    .zip(sin)
                {
                    let (c, s) = (c as i32, s as i32);
                    let (re, im) = (o[0] as i32, o[1] as i32);
                    let t = c.wrapping_mul(re).wrapping_sub(s.wrapping_mul(im));
                    let u = c.wrapping_mul(im).wrapping_add(s.wrapping_mul(re));
                    let half_re = (e[0] as i32) << 15;
                    let half_im = (e[1] as i32) << 15;
                    e[0] = (half_re.wrapping_add(t) >> SH) as i16;
                    o[0] = (half_re.wrapping_sub(t) >> SH) as i16;
                    e[1] = (half_im.wrapping_add(u) >> SH) as i16;
                    o[1] = (half_im.wrapping_sub(u) >> SH) as i16;
                }
            }
        }
    }
}

/// [`radix2_pass`] for the two shortest spans, where a group is too short for
/// the pairwise loop to vectorise. The same butterflies are written lane-wise
/// over fixed-size groups of `L` words per half, with `c*re - s*im` formed as
/// `c*re + (-s)*im` — identical modulo 2^32.
#[inline(always)]
fn radix2_lanes<const SH: u32, const L: usize>(data: &mut [i16], cc: &[i32; L], ss: &[i32; L]) {
    for group in data.chunks_exact_mut(2 * L) {
        let (even, odd) = group.split_at_mut(L);
        let mut rotated = [0i32; L];
        for l in 0..L {
            rotated[l] = cc[l]
                .wrapping_mul(odd[l] as i32)
                .wrapping_add(ss[l].wrapping_mul(odd[l ^ 1] as i32));
        }
        for l in 0..L {
            let half = (even[l] as i32) << 15;
            even[l] = (half.wrapping_add(rotated[l]) >> SH) as i16;
            odd[l] = (half.wrapping_sub(rotated[l]) >> SH) as i16;
        }
    }
}

/// The first, twiddle-free FFT pass: in-place butterflies over adjacent pairs
/// of complex points, with an optional downscale.
///
/// Each group of four words is one butterfly on the complex pair
/// `(x[0], x[1])` / `(x[2], x[3])`: sum into the first, difference into the
/// second. `mode == 0` is unscaled and wraps at 16 bits; `mode == -2` scales
/// by 1/4 and any other value by 1/2, both computed in 32 bits before
/// truncation — the block-floating-point guard against growth through the
/// FFT passes. `n` counts complex points; `ceil(n/2)` groups are processed.
///
/// Reference routine: `0x1031aa20`.
fn bfly_pairs(x: &mut [i16], n: i16, mode: i16) {
    if n <= 0 {
        return;
    }
    let cnt = ((((n.wrapping_sub(1)) as u16) >> 1).wrapping_add(1)) as u32;
    let sh = match mode {
        -2 => 2,
        0 => 0,
        _ => 1,
    };
    for q in x[..4 * cnt as usize].chunks_exact_mut(4) {
        // The reference's unscaled arm adds in 16 bits. That is the same
        // expression with `sh == 0`: `(a + b) as i16` is exactly
        // `a.wrapping_add(b)`, so one arm covers all three modes.
        let (a0, a2) = (q[0] as i32, q[2] as i32);
        q[0] = ((a0 + a2) >> sh) as i16;
        q[2] = ((a0 - a2) >> sh) as i16;
        let (a1, a3) = (q[1] as i32, q[3] as i32);
        q[1] = ((a1 + a3) >> sh) as i16;
        q[3] = ((a1 - a3) >> sh) as i16;
    }
}

/// Forward real-input FFT of `2^log2n` samples.
///
/// A real transform of length `N = 2^log2n` is computed as a complex transform
/// of length `N/2` ([`fft`]) followed by one conjugate-symmetric merge stage
/// ([`fft_merge_stage`], variant 0). `buf` holds the `N` real samples on entry
/// and the complex bins, interleaved, on exit.
///
/// `stage_flag` selects how the DC/Nyquist pair is handled. Non-zero, the
/// merge writes the Nyquist bin out to `buf[N]` with `buf[N+1] = 0`, giving
/// `N/2 + 1` bins, so `buf` must be at least `N + 2` words long. Zero, the
/// merge leaves the Nyquist value in `buf[1]` and it is then cleared here, so
/// only bins `0..N/2` are produced and the Nyquist bin is dropped. Either way
/// `buf[1]`, the imaginary part of DC, ends up zero.
///
/// The return value is the block exponent of the result. Both intermediate
/// exponents are **truncated to 16 bits and zero-extended** before use, as in
/// the reference, so it is a 16-bit pattern in an `i32` rather than a small
/// signed exponent (see [`fft`] for why the low 16 bits are the meaningful
/// part).
///
/// Domain: `4 <= log2n <= 8` — the inner complex FFT wants `log2n - 1` in
/// `[3, 7]`.
///
/// Reference routine: `0x1031a2f0`.
pub(crate) fn rfft_forward(buf: &mut [i16], exp_in: i32, log2n: i16, stage_flag: i16) -> i32 {
    let c = fft(buf, exp_in, log2n.wrapping_sub(1)) as u16 as i32;
    let r = fft_merge_stage(buf, c, log2n, 0, stage_flag) as u16 as i32;
    if stage_flag == 0 {
        buf[1] = 0;
    }
    r
}

/// The inverse FFT of a real, conjugate-symmetric spectrum.
///
/// One un-merge stage ([`fft_merge_stage`], variant 1) folds the half-spectrum
/// of a `2^log2n`-point real signal into a `2^(log2n−1)`-point complex
/// sequence, which [`fft`] then transforms in place. `first` is passed to the
/// merge stage as its `stage_flag`: zero means the spectrum carries no
/// separate Nyquist bin at `buf[2^log2n]`, and `buf[1]` is cleared before the
/// merge; non-zero means that bin is present and is folded in.
///
/// The exponent handed from the merge stage to the transform is **truncated to
/// 16 bits and zero-extended**, not sign-extended; the return value is the
/// transform's block exponent less `log2n − 1`.
///
/// Reference routine: `0x1031a330`.
pub(crate) fn inverse_real_fft(buf: &mut [i16], exp: i32, log2n: i32, first: i16) -> i32 {
    if first == 0 {
        buf[1] = 0;
    }
    let e = fft_merge_stage(buf, exp, log2n as i16, 1, first) as u16 as i32;
    fft(buf, e, (log2n - 1) as i16)
        .wrapping_sub(log2n)
        .wrapping_add(1)
}

/// One merge stage of the real-input FFT, in place.
///
/// This is the step that converts between an `N/2`-point complex transform
/// and the spectrum of an `N = 2^log2n`-point real signal; `variant` 0 is the
/// forward direction and anything else the inverse. It:
///
/// 1. handles the DC/Nyquist pair. With `stage_flag == 0`, `buf[0]` and
///    `buf[1]` become their half-sum and half-difference. Otherwise the
///    forward variant writes the half-sum to `buf[0]` and the half-difference
///    out to `buf[N]`, clearing `buf[1]` and `buf[N+1]`, and the inverse
///    variant combines `buf[0]` and `buf[N]`, each quartered, into `buf[0]`
///    and `buf[1]`;
/// 2. runs the half-sum/half-difference butterfly over the interior with
///    [`butterfly_a`] (forward) or [`butterfly_b`] (inverse);
/// 3. applies the twiddled conjugate-symmetric merge [`fft_butterfly_pass`]
///    with stride `0x200 >> log2n`;
/// 4. halves the centre bin `buf[N/2]` and negates-and-halves its imaginary
///    partner, the negation saturating.
///
/// Returns `count + 1`: `count` is the running block exponent and the stage
/// halves the data once.
///
/// `buf` must hold at least `N` words, or `N + 2` when the Nyquist bin at
/// `buf[N]` is read or written. The forward and backward halves of the
/// butterfly are disjoint (the forward run ends below `N/2` and the backward
/// run starts above it), which is why the buffer can be split in two without
/// changing behaviour.
///
/// Reference routine: `0x1031a1b0`.
fn fft_merge_stage(buf: &mut [i16], count: i32, log2n: i16, variant: i16, stage_flag: i16) -> i32 {
    let size = (1u16 << (log2n as u32 & 0x1f)) as i16;
    let n = ((size >> 2).wrapping_sub(1)) as u16;
    let stride = ((0x200i32 >> (log2n as u32 & 0x1f)) as u16) as i16;
    let sz = size as usize;

    if stage_flag == 0 {
        let a = ((buf[1] as i32) << 16) >> 1;
        let b = ((buf[0] as i32) << 16) >> 1;
        buf[0] = high16(b.wrapping_add(a));
        buf[1] = high16(b.wrapping_sub(a));
    } else if variant == 0 {
        let a = ((buf[0] as i32) << 16) >> 1;
        let b = ((buf[1] as i32) << 16) >> 1;
        buf[0] = high16(b.wrapping_add(a));
        buf[sz] = high16(a.wrapping_sub(b));
        buf[sz + 1] = 0;
        buf[1] = 0;
    } else {
        let a = ((buf[0] as i32) << 16) >> 2;
        let b = ((buf[sz] as i32) << 16) >> 2;
        buf[0] = high16(b.wrapping_add(a));
        buf[1] = high16(a.wrapping_sub(b));
    }

    let half = ((size as i32) >> 1) as usize;
    {
        let (front, back) = buf.split_at_mut(half);
        let p2_start = sz - 2 - half;
        if variant == 0 {
            butterfly_a(&mut front[2..], back, p2_start, n);
        } else {
            butterfly_b(&mut front[2..], back, p2_start, n);
        }
    }
    fft_butterfly_pass(buf, 2, sz - 2, stride, n);

    buf[half] = (((buf[half] as i32) << 16) >> 17) as i16;
    let x = (buf[half + 1] as i32) << 16;
    buf[half + 1] = if x == i32::MIN {
        (i32::MAX >> 17) as i16
    } else {
        (x.wrapping_neg() >> 17) as i16
    };
    count.wrapping_add(1)
}

/// One complex butterfly pass over a Hermitian-symmetric
/// spectrum.
///
/// Point `a` walks forwards from word `a_off` and point `b` walks backwards
/// from word `b_off` through the same buffer, two words (one complex value)
/// at a time for `n` butterflies, with the twiddle index advancing by
/// `stride` per butterfly. `b` is rotated by the twiddle and combined with
/// half of `a`: the real parts become `a.re/2 ± rot.re`, and the imaginary
/// parts `rot.im + a.im/2` for `a` but `rot.im - a.im/2` for `b` — note the
/// reversed sign on `b`'s imaginary output, which is what makes this the
/// conjugate-symmetric merge stage of a real FFT rather than a plain radix-2
/// butterfly. Each result keeps bits 16..=31 of the 32-bit sum.
///
/// Twiddles come from [`tables::COS512`], the sine being read 128 entries
/// further on. Indices used are `k*stride` for `k = 1..=n`, so `n * stride`
/// must stay below 384. `n` is read as signed; a non-positive count does
/// nothing.
///
/// Reference routine: `0x1031a060`.
fn fft_butterfly_pass(buf: &mut [i16], a_off: usize, b_off: usize, stride: i16, n: u16) {
    if (n as i16) <= 0 {
        return;
    }
    let n = n as usize;
    let stride = stride as usize;
    // The forward run `[a_off, a_off + 2n)` and the backward run ending at
    // `b_off + 2` never meet, so the buffer splits cleanly between them.
    let (front, back) = buf.split_at_mut(b_off + 2 - 2 * n);
    let cos = tables::COS512[stride..].iter().step_by(stride);
    let sin = tables::COS512[128 + stride..].iter().step_by(stride);
    for (((a, b), &c), &s) in front[a_off..a_off + 2 * n]
        .chunks_exact_mut(2)
        .zip(back[..2 * n].rchunks_exact_mut(2))
        .zip(cos)
        .zip(sin)
    {
        let (c, s) = (c as i32, s as i32);
        let (b_re, b_im) = (b[0] as i32, b[1] as i32);
        let half_re = (a[0] as i32) << 15;
        let half_im = (a[1] as i32) << 15;
        let rot_re = c.wrapping_mul(b_re).wrapping_sub(s.wrapping_mul(b_im));
        let rot_im = s.wrapping_mul(b_re).wrapping_add(c.wrapping_mul(b_im));
        a[0] = (half_re.wrapping_add(rot_re) >> 16) as i16;
        b[0] = (half_re.wrapping_sub(rot_re) >> 16) as i16;
        a[1] = (half_im.wrapping_add(rot_im) >> 16) as i16;
        b[1] = (rot_im.wrapping_sub(half_im) >> 16) as i16;
    }
}

/// Half-sum/half-difference butterfly between mirrored points, forward
/// variant.
///
/// For each of `n` steps a forward point `(f.re, f.im)` — taken from `fwd` in
/// ascending order — is paired with a backward point `(b.re, b.im)`, taken
/// from `back` in descending order starting at word `back_start`. Both are
/// overwritten:
///
/// ```text
/// f.re = (b.re + f.re) / 2        f.im = (f.im - b.im) / 2
/// b.re = (f.im + b.im) / 2        b.im = (b.re - f.re) / 2
/// ```
///
/// Sums and differences are formed in 32 bits and halved with an arithmetic
/// shift. `n` is read as signed; `n <= 0` is a no-op.
///
/// Reference routine: `0x1031a140`.
fn butterfly_a(fwd: &mut [i16], back: &mut [i16], back_start: usize, n: u16) {
    butterfly(fwd, back, back_start, n, false);
}

/// Half-sum/half-difference butterfly between mirrored points, inverse
/// variant.
///
/// As [`butterfly_a`] but with the two differences taken the other way round:
/// `f.im = (b.im - f.im) / 2` and `b.im = (f.re - b.re) / 2`.
///
/// Reference routine: `0x10319ff0`.
fn butterfly_b(fwd: &mut [i16], back: &mut [i16], back_start: usize, n: u16) {
    butterfly(fwd, back, back_start, n, true);
}

/// The body shared by [`butterfly_a`] and [`butterfly_b`]: `flip` swaps the
/// operand order of the two imaginary outputs, which is the only difference
/// between the variants. The subtraction is done before the `>> 1`, so the two
/// orders are not interchangeable and the flag cannot be folded into a negate.
fn butterfly(fwd: &mut [i16], back: &mut [i16], back_start: usize, n: u16, flip: bool) {
    if (n as i16) <= 0 {
        return;
    }
    let n = n as usize;
    let backward = &mut back[back_start + 2 - 2 * n..back_start + 2];
    for (a, b) in fwd[..2 * n]
        .chunks_exact_mut(2)
        .zip(backward.rchunks_exact_mut(2))
    {
        let (s1, s2, s3, s4) = (b[0] as i32, b[1] as i32, a[0] as i32, a[1] as i32);
        let (d1, d2) = if flip {
            (s2 - s4, s3 - s1)
        } else {
            (s4 - s2, s1 - s3)
        };
        a[0] = ((s1 + s3) >> 1) as i16;
        a[1] = (d1 >> 1) as i16;
        b[0] = ((s4 + s2) >> 1) as i16;
        b[1] = (d2 >> 1) as i16;
    }
}
