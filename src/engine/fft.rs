//! Radix-2 complex FFT and the real-input forward / inverse transforms built
//! on it.

use crate::engine::fixed::high16;
use crate::engine::tables;
use crate::engine::vector::cplx_block_exp;

avx2_dispatched! {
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
    /// The helpers it calls are inlined into it, so that on x86-64 the whole
    /// transform exists in an AVX2 copy as well (see `avx2_dispatched!`).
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
}

/// In-place bit-reversal permutation for an FFT of `size` points.
///
/// Each entry of the size's swap list exchanges two complex points, that is
/// two adjacent `(real, imag)` word pairs.
///
/// Sizes 8, 16, 32 and 64 select their own list; anything else — including
/// 4, for which no list exists — falls to the 128-point one, which needs a
/// 256-word buffer.
///
/// Reference routine: `0x1031a870`.
#[inline(always)]
fn bit_reverse(buf: &mut [i16], size: i16) {
    let swaps: &[[u8; 2]] = match size {
        8 => &SWAPS8,
        16 => &SWAPS16,
        32 => &SWAPS32,
        64 => &SWAPS64,
        _ => &SWAPS128,
    };
    for &[a, b] in swaps {
        let (a, b) = (a as usize, b as usize);
        buf.swap(a, b);
        buf.swap(a + 1, b + 1);
    }
}

/// The swap list of one bit-reversal table as absolute word offsets.
///
/// The reference stores each list as a count followed by *incremental* index
/// deltas: two running cursors start at the base of the buffer, each entry
/// advances them by its delta pair, the words there are exchanged, and both
/// cursors then step one further for a second exchange. That walk is done
/// here, at compile time; an entry is the pair of cursor positions for the
/// first exchange, the second being one word on from each.
const fn swap_list<const N: usize>(deltas: &[i16]) -> [[u8; 2]; N] {
    assert!(deltas[0] as usize == N);
    let mut swaps = [[0u8; 2]; N];
    let (mut a, mut b) = (0i32, 0i32);
    let mut k = 0;
    while k < N {
        a += deltas[1 + 2 * k] as i32;
        b += deltas[2 + 2 * k] as i32;
        assert!(0 <= a && a < 255 && 0 <= b && b < 255);
        swaps[k] = [a as u8, b as u8];
        a += 1;
        b += 1;
        k += 1;
    }
    swaps
}

static SWAPS8: [[u8; 2]; 2] = swap_list(&tables::BITREV8);
static SWAPS16: [[u8; 2]; 6] = swap_list(&tables::BITREV16);
static SWAPS32: [[u8; 2]; 12] = swap_list(&tables::BITREV32);
static SWAPS64: [[u8; 2]; 28] = swap_list(&tables::BITREV64);
static SWAPS128: [[u8; 2]; 56] = swap_list(&tables::BITREV128);

/// Words in each rotor table: two per point, for spans 2, 4, .. 128.
const ROTOR_WORDS: usize = 2 * (2 + 4 + 8 + 16 + 32 + 64 + 128);

/// Twiddles regrouped so that every pass reads its own contiguously, each
/// stored as the pair of 16-bit factors that produce one output of the
/// rotation as a sum of two adjacent products:
///
/// ```text
/// t = re*c + im*(-s)     real table holds (c, -s)
/// u = re*s + im*c        imaginary table holds (s, c)
/// ```
///
/// Span `S` owns words `[2S-4 .. 4S-4)`; its point `k` has
/// `c = COS512[k * 256/S]` and `s = COS512[128 + k * 256/S]`. Spans 2..=64
/// serve [`radix2_pass`] and the first half of spans 8..=128 serves
/// [`fft_butterfly_pass`]. No entry of `COS512` is `-32768`, so `-s` fits.
const fn stage_rotors(imag: bool) -> [i16; ROTOR_WORDS] {
    let mut t = [0i16; ROTOR_WORDS];
    let mut span = 2usize;
    while span <= 128 {
        let stride = 256 / span;
        let mut k = 0;
        while k < span {
            let c = tables::COS512[k * stride];
            let s = tables::COS512[128 + k * stride];
            let at = 2 * (span - 2 + k);
            (t[at], t[at + 1]) = if imag { (s, c) } else { (c, -s) };
            k += 1;
        }
        span *= 2;
    }
    t
}

static ROTOR_RE: [i16; ROTOR_WORDS] = stage_rotors(false);

static ROTOR_IM: [i16; ROTOR_WORDS] = stage_rotors(true);

/// The real and imaginary factor pairs for `count` points of the pass of
/// `span`, starting at point `first`.
fn rotors(span: usize, first: usize, count: usize) -> (&'static [i16], &'static [i16]) {
    let at = 2 * (span - 2 + first);
    (&ROTOR_RE[at..at + 2 * count], &ROTOR_IM[at..at + 2 * count])
}

/// The whole of one short pass (`L / 2` points) as fixed-size arrays, for
/// [`radix2_lanes`].
const fn lane_rotors<const L: usize>(imag: bool) -> [i16; L] {
    let src = if imag { &ROTOR_IM } else { &ROTOR_RE };
    let mut t = [0i16; L];
    let mut l = 0;
    while l < L {
        t[l] = src[L - 4 + l];
        l += 1;
    }
    t
}

static LANES2: ([i16; 4], [i16; 4]) = (lane_rotors(false), lane_rotors(true));

static LANES4: ([i16; 8], [i16; 8]) = (lane_rotors(false), lane_rotors(true));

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
/// handed to [`radix2_lanes`], longer ones group by group to
/// [`radix2_group`].
#[inline(always)]
fn radix2_pass<const SH: u32>(data: &mut [i16], span: usize) {
    match span {
        2 => radix2_lanes::<SH, 4>(data, &LANES2.0, &LANES2.1),
        4 => radix2_lanes::<SH, 8>(data, &LANES4.0, &LANES4.1),
        _ => {
            let (rotor_re, rotor_im) = rotors(span, 0, span);
            for group in data.chunks_exact_mut(4 * span) {
                let (even, odd) = group.split_at_mut(2 * span);
                radix2_group::<SH>(even, odd, rotor_re, rotor_im);
            }
        }
    }
}

avx2_dispatched! {
    /// One group of [`radix2_pass`]: `even` and `odd` are its two halves and the
    /// rotor slices the factor pairs for the pass (see [`stage_rotors`]). The
    /// rotation is `c*re + (-s)*im`, identical to `c*re - s*im` modulo 2^32.
    ///
    /// Deliberately not inlined. As a function of its own, the two `&mut` halves
    /// are known not to overlap and the loop vectorises unconditionally. Inlined
    /// into the loop over groups, the compiler instead guards the vector code
    /// with an overlap test taken across *all* groups, where the even and odd
    /// halves interleave, so the test always fails and every butterfly runs
    /// through the scalar fallback.
    fn radix2_group<const SH: u32>(
        even: &mut [i16],
        odd: &mut [i16],
        rotor_re: &[i16],
        rotor_im: &[i16],
    ) {
        let rotors = rotor_re.chunks_exact(2).zip(rotor_im.chunks_exact(2));
        let points = even.chunks_exact_mut(2).zip(odd.chunks_exact_mut(2));
        for ((e, o), (rr, ri)) in points.zip(rotors) {
            let (re, im) = (o[0] as i32, o[1] as i32);
            let t = (re * rr[0] as i32).wrapping_add(im * rr[1] as i32);
            let u = (re * ri[0] as i32).wrapping_add(im * ri[1] as i32);
            let half_re = (e[0] as i32) << 15;
            let half_im = (e[1] as i32) << 15;
            e[0] = (half_re.wrapping_add(t) >> SH) as i16;
            o[0] = (half_re.wrapping_sub(t) >> SH) as i16;
            e[1] = (half_im.wrapping_add(u) >> SH) as i16;
            o[1] = (half_im.wrapping_sub(u) >> SH) as i16;
        }
    }
}

/// [`radix2_pass`] for the two shortest spans, where a group is too short for
/// the loop in [`radix2_group`] to vectorise. The same butterflies are written
/// over fixed-size groups of `L` words per half, `rr` and `ri` being the
/// pass's whole rotor tables.
#[inline(always)]
fn radix2_lanes<const SH: u32, const L: usize>(data: &mut [i16], rr: &[i16; L], ri: &[i16; L]) {
    for group in data.chunks_exact_mut(2 * L) {
        let (even, odd) = group.split_at_mut(L);
        let mut rotated = [0i32; L];
        for k in 0..L / 2 {
            let (re, im) = (odd[2 * k] as i32, odd[2 * k + 1] as i32);
            rotated[2 * k] = (re * rr[2 * k] as i32).wrapping_add(im * rr[2 * k + 1] as i32);
            rotated[2 * k + 1] = (re * ri[2 * k] as i32).wrapping_add(im * ri[2 * k + 1] as i32);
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
#[inline(always)]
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
///    (a twiddle stride of `0x200 >> log2n` in the reference);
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
    fft_butterfly_pass(buf, 2, sz - 2, n);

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
/// at a time for `n` butterflies. `b` is rotated by the twiddle and combined with
/// half of `a`: the real parts become `a.re/2 ± rot.re`, and the imaginary
/// parts `rot.im + a.im/2` for `a` but `rot.im - a.im/2` for `b` — note the
/// reversed sign on `b`'s imaginary output, which is what makes this the
/// conjugate-symmetric merge stage of a real FFT rather than a plain radix-2
/// butterfly. Each result keeps bits 16..=31 of the 32-bit sum.
///
/// Butterfly `k` (1-based) is rotated by `k / (n + 1)` of a quarter turn. For
/// the `N`-point real transform `n + 1` is `N/4`, so these are `COS512`
/// entries `k * 512/N` and the same 128 further on, which is the stride the
/// reference steps by; they are read here as points `1..=n` of the rotor
/// table for span `N/2` (see [`stage_rotors`]), where they sit contiguously.
/// `n + 1` must therefore be a power of two from 2 to 64. `n` is read as
/// signed; a non-positive count does nothing.
///
/// Reference routine: `0x1031a060`.
fn fft_butterfly_pass(buf: &mut [i16], a_off: usize, b_off: usize, n: u16) {
    if (n as i16) <= 0 {
        return;
    }
    let n = n as usize;
    let (rotor_re, rotor_im) = rotors(2 * (n + 1), 1, n);
    // The forward run `[a_off, a_off + 2n)` and the backward run ending at
    // `b_off + 2` never meet, so the buffer splits cleanly between them.
    let (front, back) = buf.split_at_mut(b_off + 2 - 2 * n);
    merge_rotate(
        &mut front[a_off..a_off + 2 * n],
        &mut back[..2 * n],
        rotor_re,
        rotor_im,
    );
}

avx2_dispatched! {
    /// The butterflies of [`fft_butterfly_pass`]: `fwd` is walked forwards and
    /// `back` backwards, a complex point at a time. Kept out of line for the same
    /// reason as [`radix2_group`]: as separate `&mut` arguments the two runs are
    /// known to be disjoint, which is what lets the loop vectorise.
    fn merge_rotate(fwd: &mut [i16], back: &mut [i16], rotor_re: &[i16], rotor_im: &[i16]) {
        let rotors = rotor_re.chunks_exact(2).zip(rotor_im.chunks_exact(2));
        let points = fwd.chunks_exact_mut(2).zip(back.rchunks_exact_mut(2));
        for ((a, b), (rr, ri)) in points.zip(rotors) {
            let (b_re, b_im) = (b[0] as i32, b[1] as i32);
            let half_re = (a[0] as i32) << 15;
            let half_im = (a[1] as i32) << 15;
            let rot_re = (b_re * rr[0] as i32).wrapping_add(b_im * rr[1] as i32);
            let rot_im = (b_re * ri[0] as i32).wrapping_add(b_im * ri[1] as i32);
            a[0] = (half_re.wrapping_add(rot_re) >> 16) as i16;
            b[0] = (half_re.wrapping_sub(rot_re) >> 16) as i16;
            a[1] = (half_im.wrapping_add(rot_im) >> 16) as i16;
            b[1] = (rot_im.wrapping_sub(half_im) >> 16) as i16;
        }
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
