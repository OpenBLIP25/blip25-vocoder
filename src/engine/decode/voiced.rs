//! Voiced synthesis: a bank of harmonic oscillators with interpolated phase
//! and amplitude for the low harmonics, an inverse FFT for the rest, and the
//! cross-fade between consecutive half-frames.

use crate::engine::bfp::{
    add_norm, add_recip_split, ceil_and_residual, div_norm, frac_at_exp, ratio_q15, sqrt_norm,
    sub_norm,
};
use crate::engine::fft::inverse_real_fft;
use crate::engine::fixed::{
    high16, norm_bsr_or_zero, norm_scan, norm_scan_or_zero, read_i32, shift32, shift_trunc_mag16,
    shl_sat, up16, write_i32,
};
use crate::engine::math::cos_lookup;
use crate::engine::vector::{fill16, norm_exp_max_tagged};

/// Synthesise one voiced half-frame and cross-fade it into the
/// output accumulator.
///
/// This is the voiced counterpart of [`synthesise_noise_subframe`] and the
/// busiest function in the batch. Two harmonic banks are laid down — one
/// continuing the *previous* frame's parameters, one starting the *current*
/// frame's — into a 168-slot Q31 scratch buffer that is twice as long as a
/// half-frame, so a harmonic may run past the frame boundary and be picked up
/// by the next call.
///
/// In order:
///
/// 1. `1/n` is formed once in block floating point ([`div_norm`]) and becomes
///    the cross-fade slope for both [`ramp_mix`] and [`mac_ramp`].
/// 2. [`refine_pitch`] chooses between the two frames'
///    fundamentals — possibly halving or doubling one of them, which it reports
///    through the two flag words — and returns the running phase accumulator
///    advanced by this half-frame. Its high half is the number of harmonic
///    onsets that fall inside the frame.
/// 3. If the previous frame was voiced, that many harmonics are laid down with
///    [`synth_harmonic_bank`] from the *previous* state, and the
///    result is faded **out** into `acc` by [`ramp_mix`].
/// 4. The scratch is cleared and the current frame's spectrum built:
///    [`build_voiced_spectrum`] with tag 2 (and a starting
///    harmonic taken from the Q15 ratio `kmin_freq / w0`) for the leading partial
///    harmonic, then, if the current frame is voiced, again with tags `0..1`
///    for the full bank. The phase state is advanced either by halving it —
///    when `refine_pitch` reported the "pitch halved" flag — or by
///    [`pitch_advance`].
/// 5. [`mac_ramp`] fades that **in** to `acc`, the scratch's second half
///    becomes the new overlap state, and the leftover fractional harmonic
///    position is recomputed by [`sub_norm`] — or zeroed when neither frame was
///    voiced.
///
/// `state` in words: `[0..0xa8]` the 84-sample Q31 overlap buffer, `[0xa8]` the
/// 32-bit phase accumulator, `[0xaa]`/`[0xab]` the cached fractional harmonic
/// position and its exponent, `[0xad..0xe5]` the per-harmonic phase residual,
/// `[0xe5]` the spectrum's block exponent and `[0xe6..]` the 0x101-word
/// spectrum itself. `cur_tags` is the voicing tag vector `cur`'s word `0x40`
/// points at.
///
/// The word pair at `[0xaa]` is *copied into locals* before the first bank and
/// only written back at the very end, so the second `synth_harmonic_span` still
/// sees the value the frame started with — reproducing that is load-bearing.
///
/// Domain: `n` in `1..=84`; `cur[6]` and `prev[6]` non-zero (both
/// [`ratio_q15`] and [`pitch_advance`] divide by them unguarded).
///
/// Reference routine: `0x10318b00`.
pub(crate) fn synthesise_voiced_subframe(
    acc: &mut [i32],
    n: i16,
    state: &mut [i16],
    cur: &[i16],
    cur_tags: &[i16],
    prev: &[i16],
    kmin_freq: i16,
    cos_tbl: &[i16],
) {
    let mut last_pos = state[0xaa];
    let mut last_exp = state[0xab];
    let prev_voiced = (((read_i32(prev, 4) as u32) & 0x5555_5555) != 0) as i16;
    let cur_voiced = (((read_i32(cur, 4) as u32) & 0x5555_5555) != 0) as i16;

    let nsig = n as i32;
    let nq = nsig << 16;
    let sh = norm_bsr_or_zero(nq) as u16;
    let mut fade_exp = (0x0fu16.wrapping_sub(sh)) as i16;
    let fade_step = div_norm(
        0x4000_0000,
        1,
        high16(nq.wrapping_shl(sh as u32)),
        fade_exp,
        &mut fade_exp,
    ) as u16 as i16;

    let mut pitch = read_i32(state, 0xa8);
    let mut pitch_a = pitch;
    let (mut ra, mut rb, mut f_half, mut f_dbl) = (0i16, 0i16, 0i16, 0i16);
    let refined = refine_pitch(
        pitch,
        &mut ra,
        &mut rb,
        &mut f_half,
        &mut f_dbl,
        prev[6],
        cur[6],
        prev_voiced,
        cur_voiced,
        n,
    );
    let mut count = (refined >> 16) as i16;
    let saved = refined;
    let mut acc_b = refined;
    let (mut ca, mut cb) = (ra, rb);

    // The scratch is one 168-slot Q31 buffer; the decompilation splits it in
    // two only because the first half is initialised by a copy and the second
    // by a fill.
    let mut buf = [0i32; 168];
    for (i, slot) in buf.iter_mut().take(84).enumerate() {
        *slot = read_i32(state, 2 * i);
    }

    if prev_voiced != 0 && ((refined >> 16) as i16) > 0 {
        let exp = state[0xe5] as u16 as i32;
        synth_harmonic_bank(
            &mut buf,
            &mut last_pos,
            &mut last_exp,
            prev[6],
            &state[0xe6..],
            exp,
            pitch,
            rb,
            ra,
            n,
            count as u16,
            cos_tbl,
        );
    }
    ramp_mix(acc, &buf, fade_step, fade_exp, n);
    buf = [0i32; 168];

    // `-(w0 << 5)`: the decompiler's `& 0x7ffffff == 0x4000000` test is a
    // saturation guard for a `neg` that an `i16` operand can never trigger.
    let w_prev = ((cur[6] as i32) << 5).wrapping_neg();
    let kmin = ratio_q15(kmin_freq, cur[6]) as u16 as i16;
    let voiced_cnt = {
        let (head, tail) = state.split_at_mut(0xe5);
        let (ex, spec) = tail.split_at_mut(1);
        build_voiced_spectrum(
            spec,
            &mut ex[0],
            ((w_prev << 0xb) >> 0x10) as i16,
            &head[0xad..],
            cur_tags,
            &cur[8..],
            cur[0x42] as u16 as i32,
            cur[2],
            kmin,
            2,
            cos_tbl,
        )
    };

    if voiced_cnt != 0 {
        let v = (((cur[7] as i32) << 16) >> 8).wrapping_add((nsig - 0x10) << 16);
        let sh2 = norm_bsr_or_zero(v) as u16;
        let exp = state[0xe5] as u16 as i32;
        synth_harmonic_span(
            &mut buf,
            high16(v.wrapping_shl(sh2 as u32)),
            (0x0fu16.wrapping_sub(sh2)) as i16,
            cur[6],
            &state[0xe6..],
            exp,
            cos_tbl,
        );
    }

    let mut out_acc = saved;
    if cur_voiced != 0 {
        if f_half == 0 {
            if f_dbl != 0 {
                cb = (((rb as i32) << 16) >> 0x11) as i16;
                let half = read_i32(state, 0xa8) >> 1;
                ca = (((ra as i32) << 16) >> 0x11) as i16;
                out_acc = (saved.wrapping_sub(read_i32(state, 0xa8)) >> 1).wrapping_add(half);
                write_i32(state, 0xa8, half);
                pitch = half;
            }
        } else {
            pitch_advance(&mut pitch_a, &mut acc_b, &mut ra, &mut rb, prev[6], state);
            pitch = pitch_a;
            ca = ra;
            cb = rb;
            out_acc = acc_b;
        }
        count = (out_acc >> 16) as i16;

        let w_cur = ((cur[6] as i32) << 5).wrapping_neg();
        {
            let (head, tail) = state.split_at_mut(0xe5);
            let (ex, spec) = tail.split_at_mut(1);
            build_voiced_spectrum(
                spec,
                &mut ex[0],
                ((w_cur << 0xb) >> 0x10) as i16,
                &head[0xad..],
                cur_tags,
                &cur[8..],
                cur[0x42] as u16 as i32,
                cur[2],
                0,
                1,
                cos_tbl,
            );
        }
        let exp = state[0xe5] as u16 as i32;
        synth_harmonic_span(
            &mut buf,
            state[0xaa],
            state[0xab],
            cur[6],
            &state[0xe6..],
            exp,
            cos_tbl,
        );
        if count > 0 {
            synth_harmonic_bank(
                &mut buf,
                &mut last_pos,
                &mut last_exp,
                cur[6],
                &state[0xe6..],
                exp,
                pitch,
                cb,
                ca,
                n,
                count as u16,
                cos_tbl,
            );
        }
    }

    write_i32(state, 0xa8, out_acc.wrapping_sub((count as i32) << 16));
    mac_ramp(acc, &buf, fade_step, fade_exp, n);
    for i in 0..84usize {
        write_i32(state, 2 * i, buf[n as usize + i]);
    }

    if prev_voiced == 0 && cur_voiced == 0 {
        write_i32(state, 0xaa, 0);
        return;
    }
    let sh3 = norm_bsr_or_zero(nq) as u16;
    let m = sub_norm(
        high16(nq.wrapping_shl(sh3 as u32)),
        (0x0fu16.wrapping_sub(sh3)) as i16,
        last_pos,
        last_exp,
        &mut state[0xab],
    );
    state[0xaa] = m;
}

/// Pitch/energy candidate refinement.
///
/// Depending on the voicing flags `prev_voiced`/`cur_voiced`, picks between two pitch estimates
/// `w0_prev`/`w0_cur` (or a doubled/halved variant, flagging the choice in the three
/// output words), forms an energy term, adds the bias `phase`, and returns it
/// block-normalised. `out_w0` receives the chosen pitch; `out_delta/4/5` the flags.
///
/// Reference routine: `0x103193d0`.
#[inline(never)]
fn refine_pitch(
    phase: i32,
    out_w0: &mut i16,
    out_delta: &mut i16,
    out_halved: &mut i16,
    out_doubled: &mut i16,
    w0_prev: i16,
    w0_cur: i16,
    prev_voiced: i16,
    cur_voiced: i16,
    n: i16,
) -> i32 {
    *out_w0 = w0_prev;
    *out_delta = 0;
    *out_halved = 0;
    *out_doubled = 0;

    let mut w_from = w0_prev;
    let mut adv: i32;
    let mut acc: u32 = 0;
    let mut go_final = false;

    if prev_voiced == 0 {
        if cur_voiced == 0 {
            adv = 0;
            go_final = true;
        } else {
            *out_w0 = w0_cur;
            w_from = w0_cur;
            adv = w_from as i32 * n as i32;
        }
    } else if cur_voiced == 0 {
        adv = w_from as i32 * n as i32;
    } else {
        let mut w_to = w0_cur;
        let w_cur32 = w0_cur as i32;
        let w_prev32 = w0_prev as i32;
        if w_from < ((w_cur32.wrapping_mul(0x9998) as u32 >> 16) as i16)
            && ((w_cur32.wrapping_mul(0x6666) as u32 >> 16) as i16) < w_from
            && w_from < 0x4000
        {
            w_to = w0_cur >> 1;
            *out_halved = 1;
        } else if ((w_prev32.wrapping_mul(0x6aaa) as u32 >> 16) as i16) < w_to
            && w_to < ((w_prev32.wrapping_mul(0xa000u32 as i32) as u32 >> 16) as i16)
            && w_to < 0x4000
        {
            w_to = (w_cur32.wrapping_shl(0x11) as u32 >> 16) as i16;
            *out_doubled = 1;
        }
        *out_delta = ((w_to as i32)
            .wrapping_mul(0x10000)
            .wrapping_add(w_prev32.wrapping_mul(-0x10000)) as u32
            >> 16) as i16;
        adv = ((((((w_to as i32) << 16) >> 1).wrapping_add(w_prev32.wrapping_mul(0x10000) >> 1))
            as u32
            >> 16) as i16 as i32)
            .wrapping_mul(n as i32);
    }

    if !go_final {
        acc = (adv.wrapping_mul(2) >> 4).wrapping_add(phase) as u32;
        if acc == 0 {
            adv = 0;
            acc = 0xf;
        } else {
            let nrm = (norm_scan(acc as i32) as u32) & 0xffff;
            adv = acc.wrapping_shl(nrm & 0x1f) as i32;
            acc = 0xfu32.wrapping_sub(nrm) & 0xffff;
        }
    }

    let diff = acc.wrapping_sub(0xf);
    let s4 = diff as i16;
    // The reference masks the count out of `diff`'s low byte; that agrees with
    // `s4` modulo 32, so this is just the library's signed shift.
    shift32(adv, s4)
}

/// Advance the interpolated pitch state by one half-frame.
///
/// The state holds a 32-bit phase/period accumulator at word 0xa8. It is
/// doubled; while its high half is still positive one unit (`0x10000`) is
/// consumed and the remainder divided by `w` to give the fractional position,
/// cached as mantissa/exponent at words 0xaa/0xab. `io` carries the companion
/// accumulator and is advanced by twice the change in the primary one.
///
/// `dbl_sat` is doubled with saturation, `dbl_wrap` doubled with wraparound —
/// the pair is a magnitude and a phase, which is why only one of them clamps.
///
/// Domain: `w != 0` whenever the divide is reached.
///
/// Reference routine: `0x10319570`.
fn pitch_advance(
    out: &mut i32,
    io: &mut i32,
    dbl_sat: &mut i16,
    dbl_wrap: &mut i16,
    w: i16,
    st: &mut [i16],
) {
    let io0 = *io;
    let prev = read_i32(st, 0xa8);
    let mut v = prev.wrapping_mul(2);
    if high16(v) > 0 {
        v = v.wrapping_sub(0x10000);
        let neg = if v == i32::MIN { i32::MAX } else { -v };
        let u = neg >> 1;
        let nu = norm_scan_or_zero(u) as u16 as u32;
        let wq = (w as i32) << 16;
        let nw = norm_scan_or_zero(wq) as u16 as u32;
        let mut ex = 0i16;
        let q = div_norm(
            ((u as u32) << (nu & 0x1f)) as i32,
            (0x0fu32.wrapping_sub(nu) & 0xffff) as i16,
            high16(((wq as u32) << (nw & 0x1f)) as i32),
            (0u32.wrapping_sub(4).wrapping_sub(nw)) as u16 as i16,
            &mut ex,
        );
        st[0xab] = ex;
        st[0xaa] = q;
    }
    write_i32(st, 0xa8, v);
    *out = v;
    *dbl_wrap = high16((*dbl_wrap as i32) << 0x11);
    *dbl_sat = high16(shl_sat((*dbl_sat as i32) << 16, 1));
    *io = read_i32(st, 0xa8).wrapping_add((io0.wrapping_sub(prev)).wrapping_mul(2));
}

/// Accumulate a linearly-faded copy of `src` into `dst`.
///
/// Each sample is `src[i] * (1 - g)` where `g` is the Q15 high half of a phase
/// accumulator that advances by `step * 2^step_exp` every sample; the product
/// is formed as `x - x*g` with the 32×16 fractional multiply, then added into
/// `dst[i]` with 32-bit saturation. The accumulator itself saturates too, so
/// once the ramp reaches full scale it stays there. This is the overlap-add
/// cross-fade between the previous and current synthesis frame.
///
/// Reference routine: `0x10319a80`.
fn ramp_mix(dst: &mut [i32], src: &[i32], step: i16, step_exp: i16, n: i16) {
    if n <= 0 {
        return;
    }
    let base = (step as i32).wrapping_mul(0x10000);
    let mut acc: i32 = 0;
    for i in 0..n as usize {
        let x = src[i];
        let g = high16(acc) as i32;
        let y = (high16(x) as i32)
            .wrapping_mul(g)
            .wrapping_mul(-2)
            .wrapping_sub(((((x as u32) & 0xffff).wrapping_mul(g as u32)) as i32) >> 15)
            .wrapping_add(x);
        dst[i] = y.saturating_add(dst[i]);
        acc = acc.saturating_add(shift32(base, step_exp));
    }
}

/// Accumulate a Q31 sequence scaled by a linearly ramping gain.
///
/// `dst[i] += src[i] * gain`, saturating, where `gain` is the high half of a
/// phase accumulator that starts at zero and advances by `step << 16` shifted
/// by `shift` (also saturating). The multiply is the usual 32x16 split:
/// `(lo * g) >> 15` plus `hi * g * 2`. This is how one sinusoid is added into
/// the synthesis buffer with an amplitude that tracks across the frame.
///
/// Reference routine: `0x10319b80`.
fn mac_ramp(dst: &mut [i32], src: &[i32], step: i16, shift: i16, n: i16) {
    if n <= 0 {
        return;
    }
    let base = (step as i32) << 16;
    let mut phase = 0i32;
    for i in 0..n as usize {
        let s = src[i];
        let g = (phase >> 16) as i16 as i32;
        let lo = ((s as u32 & 0xffff).wrapping_mul(g as u32) as i32) >> 15;
        let hi = ((s >> 16) as i16 as i32).wrapping_mul(g).wrapping_mul(2);
        dst[i] = dst[i].saturating_add(lo.wrapping_add(hi));
        phase = shift32(base, shift).saturating_add(phase);
    }
}

/// Build the voiced half of the synthesis spectrum and inverse
/// transform it.
///
/// This is the sparse-spectrum construction of SPEC §7.1. Harmonics `k` in
/// `[kmin, kmax)` whose voicing tag equals `tag` are written into `spec` as
/// interleaved `(real, imaginary)` pairs at complex index `k + 1`; everything
/// else stays zero, so the buffer is genuinely sparse and one 256-point inverse
/// real FFT produces the whole voiced contribution.
///
/// Per harmonic:
///
/// * the phase is `((w0·(k+1) + 0x20) + phase_resid[k]) << 10` — the
///   fundamental times the harmonic number plus the cached per-lag residual,
///   both left-shifted by 10 as SPEC §7.1 describes;
/// * that goes through [`frac_at_exp`] (exponent 6) to keep only
///   the fractional turn, then `<< 10` and [`shift_trunc_mag16`] ([`shift_trunc_mag16`],
///   exponent 15), and the top nine bits index the 512-entry cosine table;
/// * the imaginary index is the same one **minus 0x80**, formed as
///   `high16((i << 16) − 0x7f0001)`, i.e. a quarter period — sine and cosine
///   share one table;
/// * both are multiplied by the harmonic's magnitude (`c·m·2`) and shifted by
///   `−e`, where `e` is the block exponent of the largest tagged magnitude
///   ([`norm_exp_max_tagged`]).
///
/// The spectrum exponent handed to [`inverse_real_fft`] is
/// `exp_in + 0x17 + e` with `e` **zero-extended** from 16 bits (`movzx eax,ax`
/// — `e` is negative when anything matched, so this is a 65536 offset, not a
/// no-op). It is not observable: `*exp_out` keeps only the low half and
/// `fft_merge_stage` truncates its exponent to 16 bits too. Reproduced anyway,
/// since the same idiom is load-bearing elsewhere. If no harmonic
/// matched, the transform is skipped entirely and the exponent is set to the
/// −32 "silence" sentinel. Finally `spec[0x100]` is set to `spec[0]` — the
/// wrap-around sample the overlap-add stage reads.
///
/// Returns the number of harmonics written.
///
/// Domain: `spec` is 0x101 words; `0 <= kmin`, `kmax <= 127` so the last pair
/// fits, and `freq`/`tags`/`mags` are at least `kmax` long.
///
/// Reference routine: `0x10319140`.
fn build_voiced_spectrum(
    spec: &mut [i16],
    exp_out: &mut i16,
    w0: i16,
    phase_resid: &[i16],
    tags: &[i16],
    mags: &[i16],
    exp_in: i32,
    kmax: i16,
    kmin: i16,
    tag: i16,
    cos_tbl: &[i16],
) -> i16 {
    let e = norm_exp_max_tagged(mags, tags, kmin, kmax, tag) as u16;
    fill16(spec, 0, 0x100);

    let mut cnt: i16 = 0;
    if kmin < kmax {
        let sh = (e as i16).wrapping_neg();
        let mut idx = kmin as u16 as usize;
        let mut kp1 = (kmin as u16).wrapping_add(1);
        let mut left = kmax.wrapping_sub(kmin) as u16;
        loop {
            if tags[idx] == tag {
                let k = kp1 as i16 as i32;
                let phase = (w0 as i32)
                    .wrapping_mul(k)
                    .wrapping_add(0x20)
                    .wrapping_mul(0x400)
                    .wrapping_add(((phase_resid[idx] as i32) << 16) >> 6);
                let f = high16(frac_at_exp(phase, 6)) as i32;
                let r = shift_trunc_mag16(f.wrapping_mul(0x400), 0xf);
                let ci = (((r as i32) >> 16) & 0x1ff) as usize;

                let m = mags[idx] as i32;
                let p = (cos_tbl[ci] as i32).wrapping_mul(m).wrapping_mul(2);
                spec[k as usize * 2] = high16(shift32(p, sh));

                let ci2 = ((((ci as i32) << 16).wrapping_sub(0x7f_0001)) >> 16) as usize & 0x1ff;
                let p2 = (cos_tbl[ci2] as i32).wrapping_mul(m).wrapping_mul(2);
                cnt = cnt.wrapping_add(1);
                spec[k as usize * 2 + 1] = high16(shift32(p2, sh));
            }
            kp1 = kp1.wrapping_add(1);
            idx += 1;
            left = left.wrapping_sub(1);
            if left == 0 {
                break;
            }
        }
    }

    let ex = exp_in.wrapping_add(0x17).wrapping_add(e as i32);
    *exp_out = ex as i16;
    let r = if cnt < 1 {
        -0x20i32
    } else {
        inverse_real_fft(spec, ex, 8, 0)
    };
    *exp_out = r as i16;
    spec[0x100] = spec[0];
    cnt
}

/// Lay a whole bank of voiced harmonics into the synthesis
/// buffer.
///
/// [`solve_quad_ramp`] first solves the harmonic-position
/// quadratic for all `count` harmonics, producing a block-floating
/// (mantissa, exponent) pair per harmonic; each pair is then handed to
/// [`synth_harmonic_span`], which writes that harmonic's
/// raised-cosine span into `dst` at the shared phase increment `step`, window
/// `table` and block exponent `exp`. The last harmonic's position is returned
/// through `last_pos` / `last_exp` so the caller can continue the ramp into the
/// next subframe.
///
/// Domain: `1 <= count <= 20` — the two stack arrays hold twenty words each,
/// and the trailing read of element `count - 1` happens unconditionally, so a
/// non-positive `count` reads off the front of the frame. `a` and `c` must be
/// non-zero and `step` non-zero (both callees divide unguarded).
///
/// Reference routine: `0x10319330`.
fn synth_harmonic_bank(
    dst: &mut [i32],
    last_pos: &mut i16,
    last_exp: &mut i16,
    step: i16,
    table: &[i16],
    exp: i32,
    x0: i32,
    k: i16,
    a: i16,
    c: i16,
    count: u16,
    cos_tbl: &[i16],
) {
    let mut pos = [0i16; 20];
    let mut pexp = [0i16; 20];
    solve_quad_ramp(&mut pos, &mut pexp, x0, a, k, c, count);

    if (count as i16) > 0 {
        for i in 0..(count as usize) {
            synth_harmonic_span(dst, pos[i], pexp[i], step, table, exp, cos_tbl);
        }
    }

    let last = (count as i16 - 1) as usize;
    *last_pos = pos[last];
    *last_exp = pexp[last];
}

/// Solve `y·(2·ac + k·y) = m` for each of `count` harmonics.
///
/// For harmonic `i` the driving term is `m = (i·2^16 - x0)·c`, and the answer is
/// written in block-floating form as
/// `y = m / (ac + sqrt((ac)^2 + k·m))` — the numerically stable root of the
/// quadratic, formed with [`add_norm`], [`sqrt_norm`] and [`div_norm`] so every
/// intermediate keeps its own exponent. Results at or above `c` are replaced by
/// `c` itself, normalised, which is the saturation of the ramp.
///
/// `out[i]` receives the mantissa and `exps[i]` the exponent, both for harmonic
/// `i + 1`; a non-positive `count` writes nothing.
///
/// Domain: the denominator `ac + sqrt(...)` must be non-zero, which in practice
/// means `a` and `c` non-zero; a zero denominator faults in the divide.
///
/// Reference routine: `0x10319760`.
fn solve_quad_ramp(out: &mut [i16], exps: &mut [i16], x0: i32, a: i16, k: i16, c: i16, count: u16) {
    if (count as i16) <= 0 {
        return;
    }
    let a2 = (a as i32).wrapping_mul(a as i32).wrapping_mul(2);
    let c32 = (c as i32).wrapping_mul(0x10000);
    let ac = (a as i32).wrapping_mul(c as i32).wrapping_mul(2);
    let c2 = (c as i32).wrapping_mul(c as i32).wrapping_mul(2);

    let mut i: i16 = 0;
    for slot in 0..count as usize {
        i = i.wrapping_add(1);
        let t = (i as i32).wrapping_mul(0x10000).wrapping_sub(x0);
        let n1 = norm_bsr_or_zero(t) as u16;
        let u = (high16(t.wrapping_shl(n1 as u32 & 0x1f)) as i32)
            .wrapping_mul(c as i32)
            .wrapping_mul(2);
        let n2 = norm_bsr_or_zero(u as i32) as u16;
        let e_m = ((0xfu32.wrapping_sub(n1 as u32) & 0xffff) as i32)
            .wrapping_add(0x10i32.wrapping_sub(n2 as i32));

        let n3 = norm_bsr_or_zero(a2) as u16;
        let n4 = norm_bsr_or_zero(c2) as u16;
        let prod = (high16(c2.wrapping_shl(n4 as u32 & 0x1f)) as i32)
            .wrapping_mul(high16(a2.wrapping_shl(n3 as u32 & 0x1f)) as i32)
            .wrapping_mul(2);
        let n5 = norm_bsr_or_zero(prod as i32) as u16;
        let m = high16(u.wrapping_shl(n2 as u32 & 0x1f)) as i32;

        let mut e = ((n3 as u32).wrapping_neg().wrapping_sub(8) & 0xffff)
            .wrapping_add(0x1eu32.wrapping_sub(n4 as u32))
            .wrapping_sub(n5 as u32) as i16;

        let kw = (k as i32).wrapping_mul(m).wrapping_mul(2);
        let n6 = norm_bsr_or_zero(kw as i32) as u16;
        let s = add_norm(
            high16(prod.wrapping_shl(n5 as u32 & 0x1f)),
            e,
            high16(kw.wrapping_shl(n6 as u32 & 0x1f)),
            e_m.wrapping_sub(n6 as i32).wrapping_sub(4) as i16,
            &mut e,
        );

        let r = sqrt_norm(up16(s), &mut e);
        let n7 = if r != 0 {
            norm_bsr_or_zero(r as i32) as u16
        } else {
            0
        };
        e = e.wrapping_sub(n7 as i16);

        let n8 = norm_bsr_or_zero(ac) as u16;
        let g = add_norm(
            high16(ac.wrapping_shl(n8 as u32 & 0x1f)),
            (0xbu32.wrapping_sub(n8 as u32)) as i16,
            high16(r.wrapping_shl(n7 as u32 & 0x1f)),
            e,
            &mut e,
        );

        let mut v = div_norm(m.wrapping_mul(0x10000), e_m as i16, g, e, &mut e);
        let scaled = shift32(up16(v), e.wrapping_sub(0xf));
        if scaled.wrapping_add((c as i32).wrapping_mul(-0x10000)) >= 0 {
            let n9 = norm_bsr_or_zero(c32) as u16;
            e = (0xfu32.wrapping_sub(n9 as u32) & 0xffff) as i16;
            v = high16(c32.wrapping_shl(n9 as u32 & 0x1f));
        }
        out[slot] = v;
        exps[slot] = e;
    }
}

/// Lay one harmonic down across the synthesis buffer with a
/// raised-cosine rise, a flat body and a matching fall.
///
/// `(pos, pos_exp)` is the harmonic's block-floating start position and `step`
/// its per-sample phase increment. [`ceil_and_residual`] splits the start into
/// an integer sample index and the sub-sample residual that seeds the
/// oscillator's phase; [`add_recip_split`] adds `1/step` — one period — to get
/// the end index. The end is clamped to sample `0xa6` (166) and the whole span
/// is abandoned if it would end before sample 0.
///
/// The span is then written in three [`synth_harmonic`] calls sharing one phase
/// accumulator and one cursor: a 16-sample rise with taper step `+1`, the body
/// with taper step `0`, and the fall to `end + 16` with taper step `-1`. The
/// taper phases are the two residuals scaled to Q16 (`+0xf0000` on the falling
/// side, so the two windows meet), and every sample is placed at block exponent
/// `exp - 0x10`.
///
/// A negative start index folds into the phase instead of the cursor: the
/// oscillator is advanced by `-start · step · 32` and both taper phases are
/// corrected, so the harmonic is written from sample 0 with the phase it would
/// have had.
///
/// Domain: `step` non-zero (the reciprocal divide faults); the integer start
/// must land inside `dst`.
///
/// Reference routine: `0x10319c80`.
fn synth_harmonic_span(
    dst: &mut [i32],
    pos: i16,
    pos_exp: i16,
    step: i16,
    table: &[i16],
    exp: i32,
    cos_tbl: &[i16],
) {
    let mut start: i16 = 0;
    let mut start_frac: i16 = 0;
    ceil_and_residual(&mut start, &mut start_frac, pos, pos_exp);

    let mut end: i16 = 0;
    let mut end_frac: i16 = 0;
    add_recip_split(&mut end, &mut end_frac, pos, pos_exp, step);

    let mut e = end;
    if 0xa6 < e {
        e = 0xa6;
    }
    let last: u16;
    if (e as i32) + 0x10 <= 0xa6 {
        last = (e as u16).wrapping_add(0x10);
        if (last as i16) <= 0 {
            return;
        }
    } else {
        last = 0xa6;
    }

    let mut fall_phase = (((end_frac as i32) << 16) >> 15).wrapping_add(0xf_0000);
    let mut rise_phase = ((start_frac as i32) << 16) >> 15;
    let stp = step as i32;
    let mut phase = stp.wrapping_mul(start_frac as i32).wrapping_mul(2) >> 11;

    let mut cur: u16;
    if start < 0 {
        phase = phase.wrapping_add((start.wrapping_neg() as i32).wrapping_mul(stp) << 5);
        if start < -0x10 {
            rise_phase = rise_phase.wrapping_add(0x10_0000);
        } else {
            rise_phase = rise_phase.wrapping_sub((start as i32) << 16);
        }
        if e < 0 {
            fall_phase = fall_phase.wrapping_add((e.wrapping_add(1) as i32) << 16);
        }
        cur = 0;
    } else {
        cur = start as u16;
    }

    let shift = (exp.wrapping_sub(0x10) as u16) as i16;
    let mut cursor = ((cur as i16) as i32) as usize;

    let n_rise = (start as u16).wrapping_sub(cur).wrapping_add(0x10);
    if (n_rise as i16) > 0 {
        cur = cur.wrapping_add(n_rise);
        synth_harmonic(
            &mut phase,
            table,
            step,
            rise_phase,
            &mut cursor,
            dst,
            shift,
            1,
            n_rise,
            cos_tbl,
        );
    }

    let n_body = (e as u16).wrapping_sub(cur).wrapping_add(1);
    if (n_body as i16) > 0 {
        cur = cur.wrapping_add(n_body);
        synth_harmonic(
            &mut phase,
            table,
            step,
            0,
            &mut cursor,
            dst,
            shift,
            0,
            n_body,
            cos_tbl,
        );
    }

    let n_fall = last.wrapping_sub(cur).wrapping_add(1);
    synth_harmonic(
        &mut phase,
        table,
        step,
        fall_phase,
        &mut cursor,
        dst,
        shift,
        -1,
        n_fall,
        cos_tbl,
    );
}

/// Accumulate one harmonic's contribution into the synthesis
/// buffer.
///
/// A 32-bit phase accumulator advances by `step << 5` (the decompilation's
/// `(step << 16) >> 11`) per sample. Its top byte indexes a 257-entry waveform
/// table and the next 15 bits linearly interpolate to the following entry —
/// exactly the "phase masked to 9 bits, cosine table" scheme of SPEC §7.1, one
/// octave finer.
///
/// When `taper_step != 0` the sample is additionally scaled by
/// `(0x8000 − cos(taper_phase)) / 2`, a raised-cosine fade whose own phase
/// advances by `taper_step` per sample — this is the overlap-add ramp.
///
/// The result is shifted by the block exponent `shift` and **saturating**-added
/// into `dst` from index `*cursor`, which is advanced by `n`. Note the
/// saturation limit takes its sign from the *addend*, not from the running
/// sum: `0x7fffffff + (v < 0)`.
///
/// Reference routine: `0x10319e30`.
fn synth_harmonic(
    phase: &mut i32,
    table: &[i16],
    step: i16,
    taper_phase: i32,
    cursor: &mut usize,
    dst: &mut [i32],
    shift: i16,
    taper_step: i16,
    n: u16,
    cos_tbl: &[i16],
) {
    if (n as i16) <= 0 {
        return;
    }
    let inc = ((step as i32) << 16) >> 11;
    let mut tp = taper_phase;
    let mut p = *cursor;

    for _ in 0..n {
        let acc = *phase;
        *phase = acc.wrapping_add(inc);

        let hi = ((acc as u32) >> 16) as u16;
        let idx = (hi & 0xff) as usize;
        let frac = ((acc.wrapping_sub((hi as i16 as i32) << 16)).wrapping_shl(15) >> 16) as i16;

        let t0 = ((table[idx] as i32) << 16) >> 1;
        let t1 = ((table[idx + 1] as i32) << 16) >> 1;
        let d = (t1.wrapping_sub(t0) >> 16) as i16;
        let mut v = t0.wrapping_add((d as i32).wrapping_mul(frac as i32).wrapping_mul(2));

        if taper_step != 0 {
            let c = cos_lookup((tp << 10 >> 16) as i16, cos_tbl) as i16;
            let g = ((0x8000i32.wrapping_sub(c as i32)).wrapping_shl(15) >> 16) as i16;
            let lo = (v as u32 & 0xffff) as i32;
            let vhi = ((v >> 16) as i16) as i32;
            v = (lo.wrapping_mul(g as i32) >> 15)
                .wrapping_add(vhi.wrapping_mul(g as i32).wrapping_mul(2));
            tp = tp.wrapping_add((taper_step as i32) << 16);
        }

        let v = shift32(v, shift);
        let cur = dst[p];
        let r = cur.wrapping_add(v);
        dst[p] = if ((r ^ cur) & (r ^ v)) < 0 {
            (0x7fff_ffffu32).wrapping_add((v < 0) as u32) as i32
        } else {
            r
        };
        p += 1;
    }
    *cursor = p;
}
