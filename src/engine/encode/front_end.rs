//! The analysis front end: input high-pass, the analysis ring, the two
//! windowed spectra, and the per-half-frame sequencing of the analysis stages.

use crate::engine::encode::envelope::spectral_envelope_frame;
use crate::engine::encode::filterbank::subband_filterbank;
use crate::engine::encode::state::{
    lvl, sp, RING_ANALYSIS, SPEC_ROW_WORDS, S_DC_BLOCKER, S_HIGH_BAND_ACTIVE, S_RING, S_RING_WORDS,
    S_SPEC, S_SPEC_EXP, S_SPEC_ROW1, S_SPEC_ROW2, S_SPEC_WORDS, S_SUBBAND, S_SUBBAND_WORDS,
    S_TONE_TRK, S_TONE_TRK_WORDS, S_TRACKERS, S_TRACKERS_WORDS,
};
use crate::engine::encode::subband::subband_analysis_step;
use crate::engine::encode::tone::{tone_class_half_frame, ToneTables, TONE_BANDS};
use crate::engine::encode::voicing::{frame_band_voicing, pitch_voicing_frame};
use crate::engine::fft::rfft_forward;
use crate::engine::fixed::{high16, mul_q15, mul_round, read_i32, sat64, shl_sat, write_i32};
use crate::engine::vector::{copy16, cplx_mag_sq_x2, fill16, normalise_to_exp_inplace};

/// The constant tables the front end reads. They are passed in rather than
/// referenced as globals so that a test can supply the reference's own copies.
pub(crate) struct FrontEndTables<'a> {
    /// `0x1037f880` — 100 Q15 taps: the first half, centre tap included, of the
    /// symmetric 199-tap Hamming window of the **primary** analysis.
    pub hamming: &'a [i16],
    /// `0x1037f780` — 128 Q15 taps: the first half, centre tap included, of the
    /// 255-tap window of the **secondary** (pitch) analysis.
    pub wide_win: &'a [i16],
    /// `0x1037fed4` — 16 Q15 taps, half of the 32-sample sub-band taper.
    pub taper: &'a [i16],
    /// `0x1037fef4` — the symmetric 7-tap interpolation filter, stored as its
    /// four distinct taps.
    pub interp: &'a [i16],
    /// `0x1037ff04` — the 58-sample sub-band spectrum window, stored as its
    /// 29-tap half.
    pub subband_win: &'a [i16],
    /// `0x1037f978` — the 512-entry Q15 cosine table.
    pub cos: &'a [i16],
    /// `0x10380080` — the Q15 fold taps of the 40-band filter bank.
    pub fb_win: &'a [i16],
    /// `0x10381ba8` — the signalling-tone class and frequency tables.
    pub tone: ToneTables<'a>,
}

/// Slots of the input high-pass's six-word `i32` memory ([`S_DC_BLOCKER`]),
/// in the terms of [`dc_blocker`]'s two recursions.
mod dc {
    /// `x[n-1]`, the previous scaled input.
    pub const X1: usize = 0;
    /// `y1[n-1]`, the first stage's previous output, saturated.
    pub const Y1_1: usize = 1;
    /// A second copy of `y1[n-1]`; the second stage reads this one.
    pub const Y1_1B: usize = 2;
    /// `Y[n-1]`, the second stage's previous output.
    pub const Y_1: usize = 3;
    /// `y1[n-2]`.
    pub const Y1_2: usize = 4;
    /// `Y[n-2]`.
    pub const Y_2: usize = 5;
    /// Words of memory.
    pub const WORDS: usize = 6;
}

/// Words in one filter-bank output row: two 40-band outputs.
const FB_ROW_WORDS: usize = 0x50;

/// Bands one filter-bank output holds.
const FB_BANDS: usize = 0x28;

/// Take one half-frame of new audio and run the whole analysis front end over
/// it.
///
/// This is the encoder's per-half-frame sequencer. Five stages, in order:
///
/// 1. **The analysis ring advances.** The 383-word history at `S_RING`
///    (`+0x13a4`) shifts down by `nsamp` words and the new audio lands at the
///    top. Unless bit `0x100` of `flags` is set, the audio is filtered on the
///    way in by [`dc_blocker`], whose six-word `i32` memory is the first
///    twelve words of the state block (`S_DC_BLOCKER`); with the bit set the
///    samples are
///    copied straight through and the filter memory is not touched.
///
/// 2. **The spectrum rows age.** The three `0x102`-word rows at `S_SPEC`,
///    `S_SPEC_ROW1` and `S_SPEC_ROW2` move down one place, as do their three
///    block exponents at `S_SPEC_EXP`. The state therefore always holds the
///    three most recent power spectra, newest first.
///
/// 3. **The primary analysis.** [`analysis_fft`] windows 199 ring samples,
///    starting `RING_ANALYSIS` (28) words in, with the Hamming window, takes
///    a 256-point real FFT at exponent −7, and writes the 129
///    magnitude-squared bins into the newest spectrum row and their block
///    exponent into `S_SPEC_EXP`.
///
/// 4. **The sub-band front end and the pitch / voicing decision.**
///    [`analyse_frame`] always advances the sixteen-band sub-band analysis and
///    the level and noise trackers, and when `half > 0` additionally runs the
///    255-tap secondary analysis and the pitch stage. The flag word it is
///    handed starts at zero on every call and is discarded afterwards.
///
/// 5. **Spectral envelope, band voicing and the 40-band filter bank**
///    ([`analyse_frame_spectrum`]), then **signalling-tone classification**
///    ([`tone_class_half_frame`]) over the newest spectrum row at the
///    exponent stage 3 returned, together with the high-band activity flag
///    at `S_HIGH_BAND_ACTIVE`. Without bit `0x1000` of `flags` that stage
///    only records "no tone" for the half-frame.
///
/// One 258-word scratch buffer is stage 3's FFT buffer and is then used
/// twice by stage 5: the envelope stage reads stage 3's complex spectrum out
/// of it, overwriting it, and the filter bank takes it as its input buffer.
///
/// Domain: `0 < nsamp <= 84`, the DC blocker's limit, or `<= 0x72` with the
/// blocker bypassed ([`enc_frame`] clamps it to `[0x4c, 0x54]`); `pcm` at
/// least `nsamp` words; `st` the whole `ENC_STATE_WORDS`-word encoder state,
/// brought up by `enc_init`.
///
/// [`enc_frame`]: crate::engine::encode::enc_frame
///
/// Reference routine: `0x1030a190`.
pub(crate) fn front_end(
    st: &mut [i16],
    pcm: &[i16],
    nsamp: i16,
    flags: u32,
    half: i16,
    t: &FrontEndTables<'_>,
) {
    // 1a. age the ring. The ring length less `nsamp` is formed in 16 bits and
    // the copy count is signed, so a `nsamp` past the ring length copies
    // nothing.
    let keep = ((S_RING_WORDS as u16).wrapping_sub(nsamp as u16)) as i16;
    if keep > 0 {
        let src = S_RING + (nsamp as usize);
        st.copy_within(src..src + keep as usize, S_RING);
    }

    // 1b. the new audio, filtered unless bit 0x100 says otherwise.
    let at = S_RING + keep as usize;
    if flags & 0x100 != 0 {
        if nsamp > 0 {
            st[at..at + nsamp as usize].copy_from_slice(&pcm[..nsamp as usize]);
        }
    } else {
        let mut mem = [0i32; dc::WORDS];
        for (k, m) in mem.iter_mut().enumerate() {
            *m = read_i32(st, S_DC_BLOCKER + 2 * k);
        }
        let n = nsamp.max(0) as usize;
        // Filter straight into the ring: `pcm` cannot alias the state, so no
        // scratch is needed.
        dc_blocker(&mut mem, &mut st[at..at + n], pcm, nsamp as u16);
        for (k, m) in mem.iter().enumerate() {
            write_i32(st, S_DC_BLOCKER + 2 * k, *m);
        }
    }

    // 2. age the spectrum shift register, oldest row first.
    st.copy_within(S_SPEC_ROW1..S_SPEC_ROW1 + SPEC_ROW_WORDS, S_SPEC_ROW2);
    st[S_SPEC_EXP + 2] = st[S_SPEC_EXP + 1];
    st.copy_within(S_SPEC..S_SPEC + SPEC_ROW_WORDS, S_SPEC_ROW1);
    st[S_SPEC_EXP + 1] = st[S_SPEC_EXP];

    // 3. the primary 199-tap Hamming analysis into the newest row.
    let mut work = [0i16; 258];
    {
        let mut mag = [0i32; 0x81];
        let e = analysis_fft(
            Some(&mut mag),
            &st[S_RING + RING_ANALYSIS..S_RING + RING_ANALYSIS + 199],
            t.hamming,
            -7,
            199,
            0,
            &mut work,
            8,
            1,
        );
        for (i, v) in mag.iter().enumerate() {
            write_i32(st, S_SPEC + 2 * i, *v);
        }
        st[S_SPEC_EXP] = e;
    }

    // Stages 4 and 5a work directly on the state block. The spectrum, tracker
    // and sub-band blocks are three *adjacent* windows, so one `split_at_mut`
    // chain hands out all three at their full lengths; the analysis ring sits
    // above all of them.
    const _: () = assert!(
        S_SPEC + S_SPEC_WORDS == S_TRACKERS
            && S_TRACKERS + S_TRACKERS_WORDS == S_SUBBAND
            && S_SUBBAND + S_SUBBAND_WORDS <= S_RING
    );
    {
        let (lo, hi) = st.split_at_mut(S_RING);
        let ring = &hi[..S_RING_WORDS];
        let (_, rest) = lo.split_at_mut(S_SPEC);
        let (sp, rest) = rest.split_at_mut(S_SPEC_WORDS);
        let (trk, rest) = rest.split_at_mut(S_TRACKERS_WORDS);
        let sub = &mut rest[..S_SUBBAND_WORDS];

        // 4. sub-band front end, and once per frame the pitch / voicing
        //    decision.
        // The pitch stage's flag word: zero going in, not read after the call.
        let mut dead = 0i16;
        analyse_frame(
            sub,
            sp,
            half,
            ring,
            nsamp,
            trk,
            &mut dead,
            t.taper,
            t.interp,
            t.subband_win,
            t.wide_win,
        );

        // 5a. spectral envelope, band voicing and the two filter-bank taps.
        analyse_frame_spectrum(sp, half, ring, &mut work, nsamp, trk, t.cos, t.fb_win);
    }

    // 5b. signalling-tone classification over the new spectrum.
    {
        let mut energy = [0i32; 0x81];
        for (i, d) in energy.iter_mut().enumerate() {
            *d = read_i32(st, S_SPEC + 2 * i);
        }
        let exp = st[S_SPEC_EXP];
        let high_band_active = st[S_HIGH_BAND_ACTIVE];
        let mut tone = [0i16; S_TONE_TRK_WORDS];
        tone.copy_from_slice(&st[S_TONE_TRK..S_TONE_TRK + S_TONE_TRK_WORDS]);
        tone_class_half_frame(
            &mut tone,
            &energy,
            exp,
            flags,
            half,
            high_band_active,
            &t.tone,
            &TONE_BANDS,
        );
        st[S_TONE_TRK..S_TONE_TRK + S_TONE_TRK_WORDS].copy_from_slice(&tone);
    }
}

/// The encoder's input high-pass: a third-order DC blocker followed by a gain
/// and rounding stage.
///
/// Each input word is promoted to Q31 and scaled by 1/4, then run through
///
/// ```text
/// y1[n] = C1·y1[n-1] + x[n] - x[n-1]
/// Y[n]  = y1[n] + (y1[n-2] - 2·y1[n-1]) + C2·Y[n-1] - C3·Y[n-2]
/// ```
///
/// with `C1 = 0x78ab/2^15 = 0.9427`, `C2 = 2·0x7c20/2^15 = 1.9395` and
/// `C3 = 0x78af/2^15 = 0.9428` — a triple zero at DC. Both recursions are
/// accumulated in 64 bits and clamped to `i32` on store, but **the unclamped
/// `y1` feeds the second stage**: the saturated value is only what is
/// remembered as `y1[n-1]`.
///
/// The output stage multiplies `Y` by `0x78aa` (Q15), shifts left by 2 with
/// saturation, adds `0x8000` with saturation and takes the high word.
///
/// `st` is the six-word `i32` memory, laid out as [`dc`] names it:
/// `[x[n-1], y1[n-1], y1[n-1], Y[n-1], y1[n-2], Y[n-2]]`. `Y1_1` and `Y1_1B`
/// hold the same value, as in the reference. `n` is a signed 16-bit count: a
/// non-positive `n` does nothing at all, the memory included, and `n` must
/// not exceed 84, the size of the intermediate buffer.
///
/// Reference routine: `0x1030fa40`.
fn dc_blocker(st: &mut [i32], out: &mut [i16], src: &[i16], n: u16) {
    if (n as i16) <= 0 {
        return;
    }
    let n = n as usize;
    let mut tmp = [0i32; 84];
    let tmp = &mut tmp[..n];

    for (t, &x) in tmp.iter_mut().zip(&src[..n]) {
        *t = ((x as i32) << 16) >> 2;
    }

    let mut y1p = st[dc::Y1_1];
    let mut y1p2 = st[dc::Y1_2];
    let mut y_p = st[dc::Y_1];
    let mut y1b = st[dc::Y1_1B];
    let mut y_p2 = st[dc::Y_2];

    for slot in tmp.iter_mut() {
        let a = y1b;
        let b = y_p;
        let x = *slot;

        let prod = mul_q15((y1p as u32) as i32, 0x78ab);
        let xprev = st[dc::X1];
        let v = (prod as i64) - (xprev as i64) + (x as i64);
        let y1 = sat64(v);
        st[dc::X1] = x;

        let v2 = v + (y1p2 as i64) - 2 * (a as i64)
            + 2 * (mul_q15((b as u32) as i32, 0x7c20) as i64)
            - (mul_q15((y_p2 as u32) as i32, 0x78af) as i64);
        y1p2 = a;
        let y = sat64(v2);
        *slot = y;

        y1b = y1;
        y1p = y1;
        y_p = y;
        y_p2 = b;
    }
    st[dc::Y1_1B] = y1p;
    st[dc::Y_1] = y_p;
    st[dc::Y1_1] = y1p;
    st[dc::Y1_2] = y1p2;
    st[dc::Y_2] = y_p2;

    for (o, &t) in out[..n].iter_mut().zip(tmp.iter()) {
        let v = shl_sat(mul_q15((t as u32) as i32, 0x78aa), 2);
        let r = v.wrapping_add(0x8000);
        let r = if ((r ^ v) & r) < 0 {
            (0x7fff_ffffu32).wrapping_add((v < 0) as u32) as i32
        } else {
            r
        };
        *o = high16(r);
    }
}

/// Window a segment of the input, transform it, and optionally take its
/// magnitude-squared spectrum.
///
/// 1. `count` input words are copied into a 256-word scratch buffer and
///    renormalised in place ([`normalise_to_exp_inplace`]), which yields a
///    block exponent `s`.
/// 2. The scratch is multiplied by the symmetric window `win` and laid into
///    `fft_buf` by [`apply_sym_window`], zero-padded to the transform length
///    `N = 1 << log2n`. With `out_off == 0` the two window halves go to
///    opposite ends of the buffer, which puts the window's centre at sample 0:
///    the transform's phase reference is the middle of the analysis window
///    rather than its edge.
/// 3. A real forward FFT ([`rfft_forward`]) at exponent `exp_in + s`, with
///    `extra` as its `stage_flag`.
/// 4. If `mag` is supplied, `N/2 + extra` bins are converted to `2(re²+im²)`
///    ([`cplx_mag_sq_x2`]) and the returned exponent is **doubled**, because
///    squaring doubles the exponent.
///
/// Returns the block exponent of whichever spectrum was produced.
///
/// Domain: `0 < count <= 0x100`, `4 <= log2n <= 8`; `input` at least `count`
/// words, `win` at least `count/2` taps plus the centre tap for an odd
/// `count`, `fft_buf` at least `N + 2` words, `mag` at least `N/2 + extra`
/// entries. `out_off` must be 0 or `count/2`; any other value makes the
/// window halves or the zero-fill overrun the transform buffer.
///
/// Reference routine: `0x1030d890`.
fn analysis_fft(
    mag: Option<&mut [i32]>,
    input: &[i16],
    win: &[i16],
    exp_in: i32,
    count: i16,
    out_off: i16,
    fft_buf: &mut [i16],
    log2n: i16,
    extra: i16,
) -> i16 {
    let mut scratch = [0i16; 256];
    let mut exp: i16 = 0;

    copy16(&mut scratch, input, count);
    normalise_to_exp_inplace(&mut scratch, count as u16, &mut exp);

    let n = (1u16 << (log2n as u16 & 0x1f)) as i16;
    apply_sym_window(fft_buf, &scratch, n, out_off, win, count);

    let e = rfft_forward(
        fft_buf,
        exp_in.wrapping_add(exp as u16 as i32),
        log2n,
        extra,
    ) as i16;

    match mag {
        None => e,
        Some(m) => {
            cplx_mag_sq_x2(m, fft_buf, (n >> 1).wrapping_add(extra));
            e.wrapping_mul(2)
        }
    }
}

/// Multiply a signal segment by a symmetric window stored as one half,
/// writing the result outwards from the centre and zero-padding to `len`.
///
/// With `h = count / 2`, `win[0]` is the window's edge and `win[h-1]` the tap
/// next to the centre; the same coefficient `win[h-1-j]` scales
/// `input[h+odd+j]` and `input[h-1-j]`. An odd `count` has a centre tap
/// `win[h]`, which is emitted first. Each product is [`mul_round`].
///
/// The upper half of the segment is written forward from `out[out_off]` and
/// the lower half backward from `out[out_off - 1]`; when `out_off == 0` the
/// backward half instead starts at `out[len - 1]`, i.e. it wraps to the end
/// of the buffer. The `len - count` words following the forward half are
/// zeroed.
///
/// `out_off` must be 0 or at least `h`, otherwise the backward half runs off
/// the front of the buffer.
///
/// Reference routine: `0x1030d960`.
pub(crate) fn apply_sym_window(
    out: &mut [i16],
    input: &[i16],
    len: i16,
    out_off: i16,
    win: &[i16],
    count: i16,
) {
    let h = ((count >> 1) as u16) as i16 as isize;
    let (mut fwd, mut bwd): (isize, isize) = if out_off == 0 {
        (0, len as isize - 1)
    } else {
        (out_off as isize, out_off as isize - 1)
    };

    let mut in_fwd = h;
    if count & 1 != 0 {
        out[fwd as usize] = mul_round(input[h as usize], win[h as usize]);
        in_fwd = h + 1;
        fwd += 1;
    }
    for j in 0..h {
        let c = win[(h - 1 - j) as usize];
        out[fwd as usize] = mul_round(input[(in_fwd + j) as usize], c);
        fwd += 1;
        out[bwd as usize] = mul_round(input[(h - 1 - j) as usize], c);
        bwd -= 1;
    }
    fill16(&mut out[fwd as usize..], 0, len.wrapping_sub(count));
}

/// Advance the sub-band front end, and once per frame run the secondary
/// spectral analysis and the pitch / voicing decision.
///
/// Called by [`front_end`] for every half-frame, after the new audio is in the
/// analysis ring. Two parts:
///
/// 1. [`subband_analysis_step`] always runs. It turns the `advance` new ring
///    samples into eight-sample analysis hops, folds the sixteen sub-band
///    energies into the level and noise trackers in `trk`, and — when
///    `half > 0` — builds the eight-band spectrum (`spec`, `band_exp`) and
///    the summed spectrum (`total`).
///
/// 2. Everything else runs **only when `half > 0`**:
///
///    * [`analysis_fft`] takes the **secondary** analysis: the first 255 ring
///      samples through the wide window, a 256-point real FFT at exponent −7,
///      and the magnitude-squared spectrum of its 128 bins. This is a
///      different window from the front end's 199-tap Hamming: the encoder
///      analyses the same audio twice, once for the amplitude envelope and
///      once, here, for pitch.
///    * [`pitch_voicing_frame`] then finds the pitch from the peaks of
///      `total`, checks it against that power spectrum, takes the band
///      voicing decision from the eight-band spectrum, and updates the
///      per-band voicing measures in `st` (the `S_SPEC` window) using the
///      tracker state in `trk`.
///
/// `flag` is the pitch stage's flag word. The pitch tracker clears it on
/// every call, so the paths of [`pitch_voicing_frame`] that test it never
/// run.
///
/// The reference keeps the transform buffer and the power spectrum in one
/// stack buffer, so its 129th power entry is really the transform's Nyquist
/// pair (words 256 and 257) read as an `i32`. That value is reproduced in
/// `energy[128]`; the pitch stage's readers stop at bin 127. The reference
/// likewise overlaps `acc`, `total` and the tail of `spec`; their uses never
/// overlap in time, so they are separate arrays here.
///
/// Reference routine: `0x1030e020`.
fn analyse_frame(
    sub: &mut [i16],
    st: &mut [i16],
    half: i16,
    ring: &[i16],
    advance: i16,
    trk: &mut [i16],
    flag: &mut i16,
    taper: &[i16],
    interp: &[i16],
    subband_win: &[i16],
    wide_win: &[i16],
) {
    // The eight band exponents, the eight-band spectrum, the summed spectrum
    // and the sixteen sub-band energy accumulators.
    let mut band_exp = [0i16; 8];
    let mut spec = [0i16; 0x120];
    let mut total = [0i16; 32];
    let mut acc = [0i32; 16];

    subband_analysis_step(
        &mut total,
        &mut spec,
        &mut band_exp,
        &mut acc,
        sub,
        half,
        ring,
        advance,
        trk,
        taper,
        interp,
        subband_win,
    );

    if half >= 1 {
        let mut fft_buf = [0i16; 258];
        let mut energy = [0i32; 129];
        let exp = analysis_fft(
            Some(&mut energy),
            ring,
            wide_win,
            -7,
            0xff,
            0,
            &mut fft_buf,
            8,
            0,
        );
        // The 129th entry is the transform buffer's Nyquist pair, as in the
        // reference, where the two buffers are one.
        energy[128] = ((fft_buf[257] as u16 as u32) << 16 | fft_buf[256] as u16 as u32) as i32;

        pitch_voicing_frame(
            st,
            &total,
            &spec[..0x100],
            &band_exp,
            trk,
            &energy,
            exp,
            flag,
        );
    }
}

/// The spectral stage of the front end: envelope matching, band voicing, and
/// two 40-band filter-bank outputs over the new audio.
///
/// `sp` is the `S_SPEC` window of the state (offsets in [`sp`]), `cfg` the
/// tracker block at `S_TRACKERS`, `ring` the analysis ring and `work` the
/// caller's scratch, which on entry still holds the primary analysis's complex
/// spectrum.
///
/// **Envelope first.** [`spectral_envelope_frame`] compares that complex
/// spectrum against a minimum-phase reference built from the newest power
/// row, and writes the linear phase and the eight per-band match scores into
/// the tracker at `sp::TRK`. Both of its exponent arguments come from the one
/// spectrum exponent word at `sp::EXP`: the power spectrum uses it as it
/// stands, the complex spectrum uses it **halved** — an arithmetic 16-bit
/// `>> 1`. Both are then zero-extended, so a negative exponent enters the
/// callee as a large positive 32-bit value. Its band-mask inputs are the
/// newest slot's eight voicing measures at `sp::BANDS` and eight band
/// energies at `sp::LVL`, with `sp::LVL_EXP` as the latter's exponent.
///
/// **Then the mid-frame band voicing**, only when `active > 0` (the caller
/// passes its `half`). [`frame_band_voicing`] works on copies of the
/// `sp::BANDS` block, the eight words at `sp::MID` and the first `sp::TRK_V`
/// words of the tracker, which are written back afterwards; its last
/// argument is the high-band activity flag, `lvl::HIGH_BAND_ACTIVE` of `cfg`.
///
/// **Then the filter-bank history ages and two new outputs are taken.** The
/// three 80-word rows at `sp::FB` (`+0x72e`, `+0x7ce`, `+0x86e`) move up one
/// place, as do their exponent pairs at `sp::FB_EXP` (`+0x90e`, `+0x912`,
/// `+0x916`). Then two 80-sample stretches of the ring — starting at ring
/// word `2·(0x72 − advance)` and 40 words later, so they overlap by half —
/// are copied into `work` and run through [`subband_filterbank`] at exponent
/// 15. Each writes 40 sub-band amplitudes into its half of the newest row,
/// and the two block exponents go to the newest pair at `sp::FB_EXP`.
///
/// Domain: `advance <= 0x72` so the ring index is non-negative; the ring must
/// hold `2·(0x72 − advance) + 0x78` words; `work` at least 258 words, of which
/// the filter bank uses the first 80.
///
/// Reference routine: `0x1030f710`.
fn analyse_frame_spectrum(
    sp: &mut [i16],
    active: i16,
    ring: &[i16],
    work: &mut [i16],
    advance: i16,
    cfg: &[i16],
    cos_tbl: &[i16],
    fb_win: &[i16],
) {
    // Both exponents are formed in 16 bits and zero-extended into the call.
    let power_exp = sp[sp::EXP] as u16 as i32;
    let meas_exp = (sp[sp::EXP] >> 1) as u16 as i32;

    {
        let mut measure = [0i16; 8];
        let mut lvl = [0i16; 8];
        measure.copy_from_slice(&sp[sp::BANDS..sp::BANDS + 8]);
        lvl.copy_from_slice(&sp[sp::LVL..sp::LVL + 8]);
        let lvl_exp = sp[sp::LVL_EXP];
        let mut trk = [0i16; sp::TRK_N];
        trk.copy_from_slice(&sp[sp::TRK..sp::TRK + sp::TRK_N]);
        spectral_envelope_frame(
            &mut trk, work, meas_exp, sp, power_exp, &measure, &lvl, lvl_exp, cos_tbl,
        );
        sp[sp::TRK..sp::TRK + sp::TRK_N].copy_from_slice(&trk);
    }

    if active > 0 {
        let mut bands = [0i16; sp::BANDS_N];
        let mut mid = [0i16; 8];
        let mut out = [0i16; sp::TRK_V];
        bands.copy_from_slice(&sp[sp::BANDS..sp::BANDS + sp::BANDS_N]);
        mid.copy_from_slice(&sp[sp::MID..sp::MID + 8]);
        out.copy_from_slice(&sp[sp::TRK..sp::TRK + sp::TRK_V]);
        frame_band_voicing(
            &mut bands,
            &mut mid,
            sp,
            &mut out,
            cfg[lvl::HIGH_BAND_ACTIVE],
        );
        sp[sp::BANDS..sp::BANDS + sp::BANDS_N].copy_from_slice(&bands);
        sp[sp::MID..sp::MID + 8].copy_from_slice(&mid);
        sp[sp::TRK..sp::TRK + sp::TRK_V].copy_from_slice(&out);
    }

    // Age the three filter-bank rows and their exponent pairs, oldest first.
    for k in (1..3).rev() {
        let row = sp::FB + k * FB_ROW_WORDS;
        sp.copy_within(row - FB_ROW_WORDS..row, row);
        let exps = sp::FB_EXP + 2 * k;
        sp.copy_within(exps - 2..exps, exps);
    }

    // Two 80-sample filter-bank inputs, 40 samples apart. The ring position
    // is formed in 16 bits.
    let first = (0x72i16.wrapping_sub(advance)).wrapping_mul(2);
    for half in 0..2 {
        let at = first.wrapping_add((FB_BANDS * half) as i16);
        copy16(work, &ring[at as i32 as usize..], FB_ROW_WORDS as i16);
        let e = subband_filterbank(
            &mut sp[sp::FB + FB_BANDS * half..],
            work,
            0xf,
            fb_win,
            FB_BANDS as i32,
        );
        sp[sp::FB_EXP + half] = e as i16;
    }
}
