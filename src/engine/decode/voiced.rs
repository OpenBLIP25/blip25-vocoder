//! Voiced synthesis. The voiced harmonics are inverse-transformed into one
//! pitch cycle, and that cycle is laid down once per pitch period along a
//! pitch track interpolated across the half-frame; consecutive half-frames
//! are cross-faded.
//!
//! The fundamental `w0` is in units of 2^-19 cycles per sample, and the phase
//! accumulator counts pitch cycles in Q16, so a sample at fundamental `w`
//! advances it by `w / 8`.

use crate::engine::bfp::{
    add_norm, add_recip_split, ceil_and_residual, div_norm, frac_at_exp, ratio_round, sqrt_norm,
    sub_norm,
};
use crate::engine::decode::state::{
    V_ONSET_EXP, V_ONSET_POS, V_PHASE, V_PHASE_TERMS, V_TABLE, V_TABLE_EXP,
};
use crate::engine::fft::inverse_real_fft;
use crate::engine::fixed::{
    high16, norm_bsr_or_zero, norm_scan, norm_scan_or_zero, read_i32, shift32, shift_trunc_mag16,
    shl_sat, up16, write_i32,
};
use crate::engine::math::cos_lookup;
use crate::engine::vector::{fill16, norm_exp_max_tagged};

/// Synthesise one voiced half-frame and cross-fade it into the output
/// accumulator.
///
/// This is the voiced counterpart of the noise synthesiser. The voiced
/// harmonics are turned into one pitch cycle by an inverse FFT
/// ([`build_voiced_spectrum`]), and that cycle is laid down once per pitch
/// period ([`lay_pitch_cycle`]) at onsets placed along a pitch track that
/// runs linearly from the previous fundamental to the current one. Two such
/// passes are made — one from the *previous* call's cycle, faded out, and one
/// from the *current* block's, faded in — in a 168-slot 32-bit scratch that
/// is twice as long as a half-frame, so a cycle may run past the half-frame
/// boundary and be picked up by the next call.
///
/// In order:
///
/// 1. `1/n` is formed once in block floating point ([`div_norm`]) and becomes
///    the cross-fade slope for both [`ramp_mix`] and [`mac_ramp`].
/// 2. [`plan_pitch_track`] sets up the pitch track between the two blocks'
///    fundamentals — moving its target an octave when they are about an
///    octave apart, which it reports through two flags — and returns the phase
///    accumulator advanced over this half-frame. Its high half is the number
///    of pitch-cycle onsets that fall inside the half-frame.
/// 3. The scratch's first half is loaded with the saved overlap. If the
///    previous block had a voiced band and there is at least one onset,
///    [`lay_pitch_cycles`] lays that many cycles of the *previous* call's
///    wavetable. [`ramp_mix`] fades the result **out** into `acc`.
/// 4. The scratch is cleared. [`build_voiced_spectrum`] first collects the
///    harmonics tagged 2 (pulsed), from harmonic index
///    `round(kmin_freq / w0)` upwards; if there are any, a single cycle of
///    them is laid at the position given by the block's offset word
///    (`cur[7] / 256 + n - 16`).
/// 5. If the current block has a voiced band, the track is first brought into
///    the current block's octave: when `plan_pitch_track` halved its target,
///    phase, start and slope are doubled by [`octave_up_track`]; when it
///    doubled its target, they are halved. The wavetable is rebuilt from the
///    harmonics tagged 1, one cycle is laid at the onset carried over from
///    the last call, and [`lay_pitch_cycles`] lays the onsets inside this
///    half-frame.
/// 6. The whole onsets are subtracted from the phase accumulator, [`mac_ramp`]
///    fades the scratch **in** to `acc`, the scratch from sample `n` on
///    becomes the new overlap, and the last onset's position is re-expressed
///    against `n` by [`sub_norm`] for the next call — or zeroed when neither
///    block had a voiced band.
///
/// `state` in words: `[0..0xa8]` the 84-sample 32-bit overlap buffer,
/// `[0xa8]` the 32-bit phase accumulator (Q16 pitch cycles), `[0xaa]`/`[0xab]`
/// the carried-over onset position and its exponent, `[0xad..0xe5]` the
/// per-harmonic phase terms, `[0xe5]` the wavetable's block exponent and
/// `[0xe6..]` the 0x101-word wavetable itself. `cur` is the block being
/// synthesised and `prev` the one synthesised before it (the hold block);
/// `cur_tags` is `cur`'s per-harmonic voicing tag vector, and `kmin_freq` is
/// the decoder's tracked fundamental.
///
/// The onset pair at `[0xaa]` is copied into locals on entry. If no bank is
/// laid those locals are what step 6 uses, even when [`octave_up_track`] has
/// rewritten the pair in the state meanwhile.
///
/// Domain: `n` in `1..=84`; `cur[6]` and `prev[6]` non-zero (both
/// [`ratio_round`] and [`octave_up_track`] divide by them unguarded).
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
    let mut last_pos = state[V_ONSET_POS];
    let mut last_exp = state[V_ONSET_EXP];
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

    let mut pitch = read_i32(state, V_PHASE);
    let mut pitch_a = pitch;
    let (mut ra, mut rb, mut f_half, mut f_dbl) = (0i16, 0i16, 0i16, 0i16);
    let refined = plan_pitch_track(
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

    // One 168-slot Q31 scratch: the first half starts as the saved overlap,
    // the second half as zero.
    let mut buf = [0i32; 168];
    for (i, slot) in buf.iter_mut().take(84).enumerate() {
        *slot = read_i32(state, 2 * i);
    }

    if prev_voiced != 0 && ((refined >> 16) as i16) > 0 {
        let exp = state[V_TABLE_EXP] as u16 as i32;
        lay_pitch_cycles(
            &mut buf,
            &mut last_pos,
            &mut last_exp,
            prev[6],
            &state[V_TABLE..],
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

    // `-(w0 << 5)`. The reference guards this negate against saturation,
    // which an `i16` operand can never trigger. Shifted on below, it reaches
    // `build_voiced_spectrum` as `-w0`.
    let neg_w0 = ((cur[6] as i32) << 5).wrapping_neg();
    // `ratio_round` returns the ratio rounded to an integer, used here as the
    // index of the first harmonic collected.
    let kmin = ratio_round(kmin_freq, cur[6]) as u16 as i16;
    let voiced_cnt = {
        let (head, tail) = state.split_at_mut(V_TABLE_EXP);
        let (ex, spec) = tail.split_at_mut(1);
        build_voiced_spectrum(
            spec,
            &mut ex[0],
            ((neg_w0 << 0xb) >> 0x10) as i16,
            &head[V_PHASE_TERMS..],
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
        let exp = state[V_TABLE_EXP] as u16 as i32;
        lay_pitch_cycle(
            &mut buf,
            high16(v.wrapping_shl(sh2 as u32)),
            (0x0fu16.wrapping_sub(sh2)) as i16,
            cur[6],
            &state[V_TABLE..],
            exp,
            cos_tbl,
        );
    }

    let mut out_acc = saved;
    if cur_voiced != 0 {
        if f_half == 0 {
            if f_dbl != 0 {
                cb = (((rb as i32) << 16) >> 0x11) as i16;
                let half = read_i32(state, V_PHASE) >> 1;
                ca = (((ra as i32) << 16) >> 0x11) as i16;
                out_acc = (saved.wrapping_sub(read_i32(state, V_PHASE)) >> 1).wrapping_add(half);
                write_i32(state, V_PHASE, half);
                pitch = half;
            }
        } else {
            octave_up_track(&mut pitch_a, &mut acc_b, &mut ra, &mut rb, prev[6], state);
            pitch = pitch_a;
            ca = ra;
            cb = rb;
            out_acc = acc_b;
        }
        count = (out_acc >> 16) as i16;

        let neg_w0 = ((cur[6] as i32) << 5).wrapping_neg();
        {
            let (head, tail) = state.split_at_mut(V_TABLE_EXP);
            let (ex, spec) = tail.split_at_mut(1);
            build_voiced_spectrum(
                spec,
                &mut ex[0],
                ((neg_w0 << 0xb) >> 0x10) as i16,
                &head[V_PHASE_TERMS..],
                cur_tags,
                &cur[8..],
                cur[0x42] as u16 as i32,
                cur[2],
                0,
                1,
                cos_tbl,
            );
        }
        let exp = state[V_TABLE_EXP] as u16 as i32;
        lay_pitch_cycle(
            &mut buf,
            state[V_ONSET_POS],
            state[V_ONSET_EXP],
            cur[6],
            &state[V_TABLE..],
            exp,
            cos_tbl,
        );
        if count > 0 {
            lay_pitch_cycles(
                &mut buf,
                &mut last_pos,
                &mut last_exp,
                cur[6],
                &state[V_TABLE..],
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

    write_i32(state, V_PHASE, out_acc.wrapping_sub((count as i32) << 16));
    mac_ramp(acc, &buf, fade_step, fade_exp, n);
    for i in 0..84usize {
        write_i32(state, 2 * i, buf[n as usize + i]);
    }

    if prev_voiced == 0 && cur_voiced == 0 {
        // Clears the position and its exponent together.
        write_i32(state, V_ONSET_POS, 0);
        return;
    }
    let sh3 = norm_bsr_or_zero(nq) as u16;
    let m = sub_norm(
        high16(nq.wrapping_shl(sh3 as u32)),
        (0x0fu16.wrapping_sub(sh3)) as i16,
        last_pos,
        last_exp,
        &mut state[V_ONSET_EXP],
    );
    state[V_ONSET_POS] = m;
}

/// Set up the pitch track for one half-frame and advance the phase
/// accumulator along it.
///
/// `w0_prev` and `w0_cur` are the previous and current blocks' fundamentals,
/// `prev_voiced` / `cur_voiced` say whether each block has any voiced band,
/// `n` is the half-frame length and `phase` the accumulator on entry, in Q16
/// pitch cycles. The track is a straight line in frequency: it starts at
/// `*out_w0` and changes by `*out_delta` over the `n` samples.
///
/// * Neither block voiced: nothing to track. `*out_w0 = w0_prev`,
///   `*out_delta = 0`, and the return is 0 — the incoming phase is dropped.
/// * Only one block voiced: a constant track at that block's fundamental
///   (`*out_w0` is `w0_cur` if only the current block is voiced, else
///   `w0_prev`), `*out_delta = 0`.
/// * Both voiced: the track runs from `w0_prev` to a target that is normally
///   `w0_cur`. If the previous fundamental is about half the current one
///   (`0.4·w0_cur < w0_prev < 0.6·w0_cur`, and `w0_prev < 0x4000`) the target
///   is `w0_cur >> 1` and `*out_halved` is set. Otherwise, if the current one
///   is about half the previous (`0.4167·w0_prev < w0_cur < 0.625·w0_prev`,
///   and `w0_cur < 0x4000`), the target is `w0_cur << 1` truncated to 16 bits
///   and `*out_doubled` is set. Either way the track stays in the previous
///   block's octave. `*out_delta = target - w0_prev` in 16 bits.
///
/// Both flags are cleared in every other case. The comparison factors are
/// the unsigned Q16 constants `0x6666`, `0x9998`, `0x6aaa` and `0xa000`, each
/// product truncated to a signed 16-bit word.
///
/// The return value is `phase + (mean · n) / 8`, where `mean` is the track's
/// average fundamental, `(w0_prev + target) >> 1` when both blocks are voiced.
/// Its high half counts the pitch-cycle onsets up to the end of the
/// half-frame; the low half is the fraction of a cycle left over. The sum is
/// normalised and denormalised again on the way out, which changes nothing
/// except that a sum of exactly −1 comes back as 0.
///
/// Reference routine: `0x103193d0`.
#[inline(never)]
fn plan_pitch_track(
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
    // Undo the normalisation: `acc` now holds its exponent, and the shift
    // by `exponent - 15` restores the unnormalised sum.
    shift32(adv, s4)
}

/// Move the pitch track up one octave: double the phase accumulator, the
/// track's start and its slope.
///
/// The state's 32-bit phase accumulator at word 0xa8 is doubled. If its high
/// half is then positive, one whole cycle (`0x10000`) is taken off, and the
/// carried-over onset position is recomputed from the result `v` as
/// `(-v / 2) / w` in block floating point, `w` being the fundamental the
/// caller passes (the previous block's), and stored as mantissa/exponent at
/// words 0xaa/0xab. `*out` receives the new accumulator. `*io`, the
/// accumulator as advanced over the half-frame, becomes the new value plus
/// twice the advance.
///
/// `*dbl_sat`, the track's start, is doubled with saturation; `*dbl_wrap`,
/// its slope, is doubled with wraparound.
///
/// Domain: `w != 0` whenever the divide is reached.
///
/// Reference routine: `0x10319570`.
fn octave_up_track(
    out: &mut i32,
    io: &mut i32,
    dbl_sat: &mut i16,
    dbl_wrap: &mut i16,
    w: i16,
    st: &mut [i16],
) {
    let io0 = *io;
    let prev = read_i32(st, V_PHASE);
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
        st[V_ONSET_EXP] = ex;
        st[V_ONSET_POS] = q;
    }
    write_i32(st, V_PHASE, v);
    *out = v;
    *dbl_wrap = high16((*dbl_wrap as i32) << 0x11);
    *dbl_sat = high16(shl_sat((*dbl_sat as i32) << 16, 1));
    *io = read_i32(st, V_PHASE).wrapping_add((io0.wrapping_sub(prev)).wrapping_mul(2));
}

/// Accumulate a linearly faded-out copy of `src` into `dst`.
///
/// Each sample is `src[i] * (1 - g)` where `g` is the Q15 high half of an
/// accumulator that starts at zero and advances by `step * 2^step_exp` every
/// sample; the product is formed as `x - x*g` with the split 32×16 fractional
/// multiply, then added into `dst[i]` with 32-bit saturation. The accumulator
/// itself saturates too, so once the ramp reaches full scale it stays there.
/// This is the outgoing side of the cross-fade between half-frames.
///
/// Reference routine: `0x10319a80`.
fn ramp_mix(dst: &mut [i32], src: &[i32], step: i16, step_exp: i16, n: i16) {
    if n <= 0 {
        return;
    }
    let base = (step as i32).wrapping_mul(0x10000);
    let mut acc: i32 = 0;
    let n = n as usize;
    for (d, &x) in dst[..n].iter_mut().zip(&src[..n]) {
        let g = high16(acc) as i32;
        let y = (high16(x) as i32)
            .wrapping_mul(g)
            .wrapping_mul(-2)
            .wrapping_sub(((((x as u32) & 0xffff).wrapping_mul(g as u32)) as i32) >> 15)
            .wrapping_add(x);
        *d = y.saturating_add(*d);
        acc = acc.saturating_add(shift32(base, step_exp));
    }
}

/// Accumulate a linearly faded-in copy of `src` into `dst`.
///
/// `dst[i] += src[i] * g`, saturating, where `g` is the high half of an
/// accumulator that starts at zero and advances by `step << 16` shifted by
/// `shift` (also saturating). The multiply is the split 32×16 one:
/// `(lo * g) >> 15` plus `hi * g * 2`. This is the incoming side of the
/// cross-fade between half-frames.
///
/// Reference routine: `0x10319b80`.
fn mac_ramp(dst: &mut [i32], src: &[i32], step: i16, shift: i16, n: i16) {
    if n <= 0 {
        return;
    }
    let base = (step as i32) << 16;
    let mut phase = 0i32;
    let n = n as usize;
    for (d, &s) in dst[..n].iter_mut().zip(&src[..n]) {
        let g = (phase >> 16) as i16 as i32;
        let lo = ((s as u32 & 0xffff).wrapping_mul(g as u32) as i32) >> 15;
        let hi = ((s >> 16) as i16 as i32).wrapping_mul(g).wrapping_mul(2);
        *d = d.saturating_add(lo.wrapping_add(hi));
        phase = shift32(base, shift).saturating_add(phase);
    }
}

/// Build a sparse spectrum from the harmonics carrying one voicing tag and
/// inverse-transform it into one pitch cycle.
///
/// Harmonics `k` in `[kmin, kmax)` whose entry in `tags` equals `tag` are
/// written into `spec` as interleaved `(real, imaginary)` pairs at complex
/// index `k + 1`; everything else stays zero, and one 256-point inverse real
/// FFT turns the lot into a 256-sample wavetable holding exactly one pitch
/// cycle.
///
/// Per harmonic:
///
/// * the phase is `(phase_step·(k+1) + 0x20) << 10` plus
///   `phase_resid[k] << 10` — a term linear in the harmonic number plus the
///   per-harmonic term. The synthesiser passes the negated fundamental as
///   `phase_step`;
/// * that goes through [`frac_at_exp`] (exponent 6) to keep only the
///   fractional turn, then `<< 10` and [`shift_trunc_mag16`] (exponent 15),
///   and the top nine bits index the 512-entry cosine table;
/// * the imaginary index is the same one **minus 0x80**, formed as
///   `high16((i << 16) − 0x7f0001)`, i.e. a quarter period — sine and cosine
///   share one table;
/// * both are multiplied by the harmonic's magnitude (`c·m·2`) and shifted by
///   `−e`, where `e` is the block exponent of the largest tagged magnitude
///   ([`norm_exp_max_tagged`]), zero or negative.
///
/// The spectrum exponent handed to [`inverse_real_fft`] is
/// `exp_in + 0x17 + e` with `e` **zero-extended** from 16 bits, so a negative
/// `e` adds 65536. `*exp_out` keeps only the low half of the transform's
/// returned exponent. If no harmonic matched, the transform is skipped and
/// the exponent is set to −32. Finally `spec[0x100]` is set to `spec[0]`, the
/// wrap-around sample the wavetable interpolation reads.
///
/// Returns the number of harmonics written.
///
/// Domain: `spec` is 0x101 words; `0 <= kmin`, `kmax <= 127` so the last pair
/// fits, and `phase_resid`/`tags`/`mags` are at least `kmax` long.
///
/// Reference routine: `0x10319140`.
fn build_voiced_spectrum(
    spec: &mut [i16],
    exp_out: &mut i16,
    phase_step: i16,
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
        let first = kmin as u16 as usize;
        let count = kmax.wrapping_sub(kmin) as u16 as usize;
        for idx in first..first + count {
            if tags[idx] == tag {
                // The harmonic number, one above its index.
                let k = (idx + 1) as i32;
                let phase = (phase_step as i32)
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

/// Lay one pitch cycle of the wavetable at each of `count` onsets along the
/// pitch track.
///
/// [`solve_quad_ramp`] first solves for the sample position of every onset,
/// producing a block-floating (mantissa, exponent) pair each; each pair is
/// then handed to [`lay_pitch_cycle`], which writes one tapered cycle of
/// `table` into `dst` at the fundamental `step` and block exponent `exp`.
/// `x0`, `a`, `k` and `c` are the phase accumulator, the track's start, its
/// slope and the half-frame length, as [`solve_quad_ramp`] takes them. The
/// last onset's position is returned through `last_pos` / `last_exp` so the
/// caller can carry it into the next half-frame.
///
/// Domain: `1 <= count <= 20` — the two position arrays hold twenty words
/// each, and the trailing read of element `count - 1` happens
/// unconditionally. `a` and `c` must be non-zero and `step` non-zero (both
/// callees divide unguarded).
///
/// Reference routine: `0x10319330`.
fn lay_pitch_cycles(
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
        let onsets = count as usize;
        for (&p, &e) in pos[..onsets].iter().zip(&pexp[..onsets]) {
            lay_pitch_cycle(dst, p, e, step, table, exp, cos_tbl);
        }
    }

    let last = (count as i16 - 1) as usize;
    *last_pos = pos[last];
    *last_exp = pexp[last];
}

/// Find where the phase of a linearly gliding pitch crosses each whole cycle:
/// solve `y·(2·ac + k·y) = m` for each of `count` onsets.
///
/// `a` is the track's starting fundamental, `k` its change over the
/// half-frame, `c` the half-frame length and `x0` the phase accumulator in Q16
/// cycles. For onset `i` (counting from 1) the driving term is
/// `m = (i·2^16 - x0)·c`, and the answer is written in block-floating form as
/// `y = m / (ac + sqrt((ac)^2 + k·m))` — the numerically stable root of the
/// quadratic, formed with [`add_norm`], [`sqrt_norm`] and [`div_norm`] so
/// every intermediate keeps its own exponent. Results at or above `c` are
/// replaced by `c` itself, normalised: an onset is never placed past the end
/// of the half-frame.
///
/// `out[i - 1]` receives the mantissa and `exps[i - 1]` the exponent; a
/// non-positive `count` writes nothing.
///
/// Domain: the denominator `ac + sqrt(...)` must be non-zero, which in
/// practice means `a` and `c` non-zero; a zero denominator faults in the
/// divide.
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

    let count = count as usize;
    let slots = out[..count].iter_mut().zip(&mut exps[..count]);
    // `onset` counts the onsets from 1.
    for (onset, (out_slot, exp_slot)) in (1i32..).zip(slots) {
        let t = onset.wrapping_mul(0x10000).wrapping_sub(x0);
        let n1 = norm_bsr_or_zero(t) as u16;
        let u = (high16(t.wrapping_shl(n1 as u32 & 0x1f)) as i32)
            .wrapping_mul(c as i32)
            .wrapping_mul(2);
        let n2 = norm_bsr_or_zero(u) as u16;
        let e_m = ((0xfu32.wrapping_sub(n1 as u32) & 0xffff) as i32)
            .wrapping_add(0x10i32.wrapping_sub(n2 as i32));

        let n3 = norm_bsr_or_zero(a2) as u16;
        let n4 = norm_bsr_or_zero(c2) as u16;
        let prod = (high16(c2.wrapping_shl(n4 as u32 & 0x1f)) as i32)
            .wrapping_mul(high16(a2.wrapping_shl(n3 as u32 & 0x1f)) as i32)
            .wrapping_mul(2);
        let n5 = norm_bsr_or_zero(prod) as u16;
        let m = high16(u.wrapping_shl(n2 as u32 & 0x1f)) as i32;

        let mut e = ((n3 as u32).wrapping_neg().wrapping_sub(8) & 0xffff)
            .wrapping_add(0x1eu32.wrapping_sub(n4 as u32))
            .wrapping_sub(n5 as u32) as i16;

        let kw = (k as i32).wrapping_mul(m).wrapping_mul(2);
        let n6 = norm_bsr_or_zero(kw) as u16;
        let s = add_norm(
            high16(prod.wrapping_shl(n5 as u32 & 0x1f)),
            e,
            high16(kw.wrapping_shl(n6 as u32 & 0x1f)),
            e_m.wrapping_sub(n6 as i32).wrapping_sub(4) as i16,
            &mut e,
        );

        let r = sqrt_norm(up16(s), &mut e);
        let n7 = if r != 0 {
            norm_bsr_or_zero(r) as u16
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
        *out_slot = v;
        *exp_slot = e;
    }
}

/// Lay one pitch cycle of the wavetable into the synthesis buffer with a
/// raised-cosine rise, a flat body and a matching fall.
///
/// `(pos, pos_exp)` is the cycle's block-floating start position in samples
/// and `step` the fundamental, which sets the wavetable's per-sample phase
/// increment. [`ceil_and_residual`] splits the start into an integer sample
/// index and the sub-sample residual that seeds the wavetable phase;
/// [`add_recip_split`] adds `1/step` — one period — to get the end index. The
/// end is clamped to sample `0xa6` (166) and the whole span is abandoned if
/// its fall would end at or before sample 0.
///
/// The span is then written in three [`add_wavetable_run`] calls sharing one
/// phase accumulator and one cursor: a 16-sample rise with taper step `+1`,
/// the body with taper step `0`, and the fall to `end + 16` with taper step
/// `-1`. The taper phases are the two residuals scaled to Q16 samples
/// (`+0xf0000` on the falling side, so the fall of one cycle complements the
/// rise of the next), and every sample is placed at block exponent
/// `exp - 0x10`.
///
/// A negative start index folds into the phase instead of the cursor: the
/// wavetable phase is advanced by `-start · step · 32`, the rise phase is
/// moved on by `-start` samples (or by a whole 16 when the rise lies entirely
/// before sample 0), and the fall phase is adjusted by `end + 1` samples when
/// the end index is negative, so the cycle is written from sample 0 with the
/// phase it would have had.
///
/// Domain: `step` non-zero (the reciprocal divide faults).
///
/// Reference routine: `0x10319c80`.
fn lay_pitch_cycle(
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
        add_wavetable_run(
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
        add_wavetable_run(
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
    add_wavetable_run(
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

/// Accumulate a run of wavetable samples into the synthesis buffer, with an
/// optional raised-cosine taper.
///
/// A 32-bit phase accumulator advances by `step << 5` per sample, one pitch
/// cycle being `2^24`. Bits 16–23 index the 257-entry wavetable `table` and
/// the 15 bits below the index linearly interpolate to the following entry.
///
/// When `taper_step != 0` the sample is additionally scaled by
/// `(0x8000 − cos(π · taper_phase / 16)) / 2`, a raised-cosine fade over 16
/// samples whose phase, in Q16 samples, advances by `taper_step` per sample:
/// `+1` rises, `-1` falls.
///
/// The result is shifted by the block exponent `shift` and
/// **saturating**-added into `dst` from index `*cursor`, which is advanced by
/// `n`, or to the end of `dst` if the run would pass it. Note the saturation limit takes its sign from the *addend*, not from
/// the running sum: `0x7fffffff + (v < 0)`.
///
/// Reference routine: `0x10319e30`.
fn add_wavetable_run(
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
    // The run is clipped to `dst`. In domain (`lay_pitch_cycle`: the integer
    // start lands inside the subframe) it always fits and the clip does
    // nothing; the reference wrote past the buffer otherwise. A corrupt frame
    // received off the air has placed a cycle at sample 16128 of a 168-sample
    // subframe, and indexing that panicked the whole receiver. Such a run is
    // now dropped. The cursor never moves past the end of `dst`.
    let start = (*cursor).min(dst.len());
    let end = start.saturating_add(n as usize).min(dst.len());

    for slot in &mut dst[start..end] {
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
        let cur = *slot;
        let r = cur.wrapping_add(v);
        *slot = if ((r ^ cur) & (r ^ v)) < 0 {
            (0x7fff_ffffu32).wrapping_add((v < 0) as u32) as i32
        } else {
            r
        };
    }
    *cursor = end;
}

#[cfg(test)]
mod add_wavetable_run_tests {
    use super::add_wavetable_run;

    fn cos_tbl() -> [i16; 512] {
        core::array::from_fn(|i| {
            ((i as f64 * core::f64::consts::TAU / 512.0).cos() * 32767.0) as i16
        })
    }

    fn table() -> [i16; 257] {
        core::array::from_fn(|i| (i as i16).wrapping_mul(97))
    }

    /// A run that starts past the subframe writes nothing, and one that runs
    /// off the end stops there. Both used to panic.
    #[test]
    fn out_of_range_runs_are_clipped() {
        let (table, cos) = (table(), cos_tbl());
        let mut dst = [7i32; 168];
        let mut phase = 0i32;

        let mut cursor = 16128usize;
        add_wavetable_run(
            &mut phase,
            &table,
            300,
            0,
            &mut cursor,
            &mut dst,
            2,
            0,
            16,
            &cos,
        );
        assert!(dst.iter().all(|&v| v == 7));
        assert_eq!(cursor, 168);

        let mut cursor = 160usize;
        add_wavetable_run(
            &mut phase,
            &table,
            300,
            0,
            &mut cursor,
            &mut dst,
            2,
            0,
            16,
            &cos,
        );
        assert_eq!(cursor, 168);
        assert!(dst[..160].iter().all(|&v| v == 7));
        assert!(dst[160..].iter().any(|&v| v != 7));
    }

    /// A run that fits is written in full and the cursor advances by `n`.
    #[test]
    fn in_range_run_is_written_in_full() {
        let (table, cos) = (table(), cos_tbl());
        let mut dst = [0i32; 168];
        let mut phase = 0x12_3456i32;
        let mut cursor = 40usize;
        add_wavetable_run(
            &mut phase,
            &table,
            300,
            0,
            &mut cursor,
            &mut dst,
            2,
            0,
            16,
            &cos,
        );
        assert_eq!(cursor, 56);
        assert!(dst[..40].iter().all(|&v| v == 0));
        assert!(dst[56..].iter().all(|&v| v == 0));
        assert!(dst[40..56].iter().any(|&v| v != 0));
    }
}
