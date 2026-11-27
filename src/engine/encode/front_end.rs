//! The analysis front end: input conditioning, the windowed spectrum, and
//! the per-half-frame sequencing of the analysis stages.
use crate::engine::encode::envelope::spectral_envelope_frame;
use crate::engine::encode::filterbank::subband_filterbank;
use crate::engine::encode::state::{
    sp, RING_ANALYSIS, SPEC_ROW_WORDS, S_RING, S_RING_WORDS, S_SPEC, S_SPEC_EXP, S_SPEC_ROW1,
    S_SPEC_ROW2, S_SPEC_WORDS, S_SUBBAND, S_SUBBAND_WORDS, S_TONE_ENABLE, S_TONE_TRK,
    S_TONE_TRK_WORDS, S_TRACKERS, S_TRACKERS_WORDS,
};
use crate::engine::encode::subband::subband_analysis_step;
use crate::engine::encode::tone::{tone_class_half_frame, ToneTables, TONE_BANDS};
use crate::engine::encode::voicing::{frame_band_voicing, pitch_voicing_frame};
use crate::engine::fft::rfft_forward;
use crate::engine::fixed::{high16, mul_q15, mul_round, read_i32, sat64, shl_sat, write_i32};
use crate::engine::vector::{copy16, cplx_mag_sq_x2, fill16, normalise_to_exp_inplace};

/// Every constant table `0x1030a190`'s closure reaches as a global. They are
/// arguments so a differential test can prove the port and the reference share them
/// rather than assuming it.
pub(crate) struct FrontEndTables<'a> {
    /// `0x1037f880` — 100 Q15 taps, half of the symmetric 199-tap Hamming
    /// **primary** analysis window (SPEC §5).
    pub hamming: &'a [i16],
    /// `0x1037f780` — 128 Q15 taps, half of the 255-tap wide ramp used by the
    /// **secondary** (pitch) analysis.
    pub wide_win: &'a [i16],
    /// `0x1037fed4` — half of the 32-wide sub-band taper.
    pub taper: &'a [i16],
    /// `0x1037fef4` — the 7 × 16 interpolation filter; four taps are read.
    pub interp: &'a [i16],
    /// `0x1037ff04` — the 64-tap sub-band analysis window.
    pub subband_win: &'a [i16],
    /// `0x1037f978` — the 512-entry Q15 cosine table.
    pub cos: &'a [i16],
    /// `0x10380080` — 80 Q15 taps for the 40-band filter bank.
    pub fb_win: &'a [i16],
    /// `0x1037ff40` — the 160-entry DCT-IV kernel of that filter bank.
    pub fb_tbl: &'a [i16],
    /// `0x10381ba8` — the signalling-tone class and frequency tables.
    pub tone: ToneTables<'a>,
}

/// `0x1030a190` — take 10 ms of new audio and run the whole analysis front end
/// over it.
///
/// This is the encoder's per-half-frame sequencer, and it establishes the order
/// the whole analysis happens in. Five stages:
///
/// 1. **The analysis ring advances.** The 383-word history at `S+0x13a4`
///    shifts down by `nsamp` words and the new audio lands at the top. Unless
///    bit `0x100` of `flags` is set the audio is filtered on the way in by the
///    third-order DC blocker of SPEC §7.2 ([`dc_blocker`], `0x1030fa40`) whose
///    six-word `i32` memory is the very base of the state block; with that bit
///    set the samples are copied straight through and the filter memory is not
///    touched. So the ring holds *filtered* audio and everything downstream
///    sees a signal with a triple zero at DC.
///
/// 2. **The spectrum shift register ages.** The three `0x102`-word rows at
///    `S+0x18`, `S+0x21c` and `S+0x420` move down one place, as do their three
///    block exponents at `S+0x624`…`S+0x628`. The encoder therefore keeps the
///    three most recent power spectra, which is what lets the packer address
///    them by slot number.
///
/// 3. **The primary analysis.** [`analysis_fft`] (`0x1030d890`) windows 199
///    ring samples — starting 28 words in, so the window's centre sits a fixed
///    distance behind the newest sample — with the symmetric Hamming window at
///    `0x1037f880`, takes a 256-point real FFT at exponent −7, and writes the
///    129 magnitude-squared bins into the newest spectrum row. Its returned
///    block exponent becomes `S+0x624`. This is the *narrow* analysis, and it
///    is the one the amplitude envelope is measured from.
///
/// 4. **The sub-band front end and the pitch / voicing decision.**
///    [`analyse_frame`] (`0x1030e020`) always advances the sixteen-band filter
///    bank and the noise trackers, and on the odd half-frame additionally runs
///    the *wide* 255-tap secondary analysis and the pitch refinement. Its
///    out-parameter is dead: it is forwarded to stage 5, which never reads it.
///
/// 5. **Spectral envelope, band voicing, filter-bank taps**
///    ([`analyse_frame_spectrum`], `0x1030f710`) and then **signalling-tone
///    classification** ([`tone_class_half_frame`], `0x1030f920`) over the
///    freshly written spectrum, at the exponent stage 3 returned, gated by the
///    enable word at `S+0xab8`.
///
/// The 516-byte scratch is shared between stages 3 and 5 — it is the FFT
/// buffer and then the filter bank's window scratch — which is exact because
/// nothing reads it across the boundary.
///
/// Domain: `0 < nsamp <= 0x72`, the half-frame length `enc_frame` clamps to
/// `[0x4c, 0x54]`; `pcm` at least `nsamp` words; `st` the whole
/// [`ENC_STATE_WORDS`]-word encoder state, brought up by `enc_init`.
pub(crate) fn front_end(
    st: &mut [i16],
    pcm: &[i16],
    nsamp: i16,
    flags: u32,
    half: i16,
    t: &FrontEndTables<'_>,
) {
    // 1a. age the ring. `0x17f - nsamp` is formed in 16 bits and the copy
    // count is signed, so a `nsamp` past the ring length copies nothing.
    let keep = (0x17fu16.wrapping_sub(nsamp as u16)) as i16;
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
        let mut mem = [0i32; 6];
        for (k, m) in mem.iter_mut().enumerate() {
            *m = read_i32(st, 2 * k);
        }
        let n = nsamp.max(0) as usize;
        // The original filters straight into the ring; `pcm` is the caller's
        // buffer and cannot alias the state, so no scratch is needed.
        dc_blocker(&mut mem, &mut st[at..at + n], pcm, nsamp as u16);
        for (k, m) in mem.iter().enumerate() {
            write_i32(st, 2 * k, *m);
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

    // Stages 4 and 5a work directly on the state block, exactly as the original
    // does: the spectrum, level-tracker and sub-band sub-states are three
    // *adjacent* windows (`0x18 + 0x490 == 0x938`, `0x938 + 0x10c == 0xb50`),
    // so one `split_at_mut` chain hands out all three with their original
    // lengths, and the analysis ring sits above all of them.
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
        // The original's `local_208`, initialised to zero and never read again.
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
        analyse_frame_spectrum(
            sp, half, ring, &mut work, nsamp, trk, t.cos, t.fb_win, t.fb_tbl,
        );
    }

    // 5b. signalling-tone classification over the new spectrum.
    {
        let mut energy = [0i32; 0x81];
        for (i, d) in energy.iter_mut().enumerate() {
            *d = read_i32(st, S_SPEC + 2 * i);
        }
        let exp = st[S_SPEC_EXP];
        let enable = st[S_TONE_ENABLE];
        let mut tone = [0i16; S_TONE_TRK_WORDS];
        tone.copy_from_slice(&st[S_TONE_TRK..S_TONE_TRK + S_TONE_TRK_WORDS]);
        tone_class_half_frame(
            &mut tone,
            &energy,
            exp,
            flags,
            half,
            enable,
            &t.tone,
            &TONE_BANDS,
        );
        st[S_TONE_TRK..S_TONE_TRK + S_TONE_TRK_WORDS].copy_from_slice(&tone);
    }
}

/// `0x1030fa40` — the decoder's third-order DC blocker and output stage.
///
/// Input words are promoted to Q31 and scaled by 1/4, then run through
///
/// ```text
/// y1[n] = C1·y1[n-1] + x[n] - x[n-1]
/// Y[n]  = y1[n] + (y1[n-2] - 2·y1[n-1]) + C2·Y[n-1] - C3·Y[n-2]
/// ```
///
/// with `C1 = 0x78ab/2^15 = 0.9424`, `C2 = 2·0x7c20/2^15 = 1.9398` and
/// `C3 = 0x78af/2^15 = 0.9428` — a triple zero at DC. Both recursions are
/// accumulated in 64 bits and clamped to `i32` on store, but note that **the
/// unclamped `y1` feeds the second stage**: the saturated value is only what
/// gets remembered as `y1[n-1]`.
///
/// The output stage multiplies by `0x78aa`, saturating-shifts left by 2 and
/// rounds with `+0x8000` before taking the high word.
///
/// `st` is the six-word `i32` state: `[x[n-1], y1[n-1], y1[n-1], Y[n-1],
/// y1[n-2], Y[n-2]]` — slots 1 and 2 are genuinely duplicated by the original.
/// `n <= 84` (the scratch buffer is 84 words) and a non-positive `n` is a
/// complete no-op, state included.
fn dc_blocker(st: &mut [i32], out: &mut [i16], src: &[i16], n: u16) {
    let mut tmp = [0i32; 84];
    if (n as i16) > 0 {
        for i in 0..n as usize {
            tmp[i] = ((src[i] as i32) << 16) >> 2;
        }
    }

    if (n as i16) > 0 {
        let mut y1p = st[1];
        let mut y1p2 = st[4];
        let mut y_p = st[3];
        let mut y1b = st[2];
        let mut y_p2 = st[5];

        for slot in tmp.iter_mut().take(n as usize) {
            let a = y1b;
            let b = y_p;
            let x = *slot;

            let prod = mul_q15((y1p as u32) as i32, 0x78ab);
            let xprev = st[0];
            let v = (prod as i64) - (xprev as i64) + (x as i64);
            let y1 = sat64(v);
            st[0] = x;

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
        st[2] = y1p;
        st[3] = y_p;
        st[1] = y1p;
        st[4] = y1p2;
        st[5] = y_p2;
    }

    if (n as i16) > 0 {
        for i in 0..n as usize {
            let v = shl_sat(mul_q15((tmp[i] as u32) as i32, 0x78aa), 2);
            let r = v.wrapping_add(0x8000);
            let r = if ((r ^ v) & r) < 0 {
                (0x7fff_ffffu32).wrapping_add((v < 0) as u32) as i32
            } else {
                r
            };
            out[i] = high16(r);
        }
    }
}

/// `0x1030d890` — window a segment of the input, transform it, and optionally
/// take its magnitude-squared spectrum.
///
/// This is the encoder's spectral analysis stage, and it is where the
/// `state+0x22c` magnitude-squared array documented in FINDINGS §7 comes from.
/// Four steps:
///
/// 1. `count` input words are copied into a 256-word scratch buffer and
///    renormalised in place ([`normalise_to_exp`], `0x103175d0`), which yields
///    a block exponent `s`. **The scratch buffer is the reason `count` is
///    capped at 256** — the window is 199 taps (SPEC §6), well inside it.
/// 2. The scratch is multiplied by the symmetric window `win` and laid into
///    `fft_buf` split around the buffer's ends ([`apply_sym_window`],
///    `0x1030d960`), zero-padding the middle to the transform length
///    `N = 1 << log2n`. That split is the circular time-alignment which puts
///    the window's centre at sample 0, so the transform's phase reference is
///    the middle of the analysis window rather than its edge.
/// 3. A real forward FFT ([`rfft_forward`], `0x1031a2f0`) at exponent
///    `exp_in + s` — the caller's exponent plus the credit earned in step 1.
/// 4. If `mag` is supplied, `N/2 + extra` bins are converted to `2(re²+im²)`
///    ([`cplx_mag_sq_x2`], `0x10317610`) and the returned exponent is
///    **doubled**, because squaring doubles the exponent.
///
/// Returns the spectrum's block exponent (`i16`; the original leaves junk in
/// the high half of `eax`, `mov ax, si`).
///
/// Domain: `0 < count <= 0x100`, `4 <= log2n <= 8`; `input` at least `count`
/// words, `win` at least `count/2 + 1`, `fft_buf` at least `N + 2`, `mag` at
/// least `N/2 + extra`. `out_off` must be 0 for an odd `count` or `count/2` for
/// an even one — any other value makes the two window halves and the zero-fill
/// overrun the transform buffer, in the original as much as here.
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

/// `0x1030d960` — multiply a signal segment by a symmetric window stored as its
/// right half, writing the result outwards from the centre.
///
/// `win[h]` is the window's centre (`h = count / 2`) and `win[h-1-j]` walks out
/// towards the edge; the same coefficient scales `input[h+odd+j]` and
/// `input[h-1-j]`, which is what makes the window symmetric with only half of
/// it stored. An odd `count` emits the centre tap first.
///
/// The two halves are written to opposite ends of `out`: forward from
/// `out_off` (or from 0 when `out_off == 0`) and backward from `out_off - 1`
/// (or `len - 1`). The gap left in the middle, `len - count` words, is zeroed —
/// this is the zero-padding that precedes the FFT.
///
/// `out_off` must be 0 or at least `h`, otherwise the backward half runs off
/// the front of the buffer.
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
    if h > 0 {
        for j in 0..h {
            let c = win[(h - 1 - j) as usize];
            out[fwd as usize] = mul_round(input[(in_fwd + j) as usize], c);
            fwd += 1;
            out[bwd as usize] = mul_round(input[(h - 1 - j) as usize], c);
            bwd -= 1;
        }
    }
    fill16(&mut out[fwd as usize..], 0, len.wrapping_sub(count));
}

/// `0x1030e020` — advance the sub-band front end, and once per frame run the
/// spectral analysis and the pitch / voicing decision.
///
/// Called from the front end (`0x1030a190`) for **every** half-frame, after the
/// DC blocker has pushed the new audio into the 383-word analysis ring and
/// after the primary 199-tap Hamming analysis has produced this frame's
/// magnitude-squared spectrum. It splits cleanly in two:
///
/// 1. [`subband_analysis_step`] (`0x1030e5a0`) always runs. It converts
///    `advance` new ring samples into eight-sample analysis hops, ages the
///    band hold counters and peak trackers, folds the sixteen sub-band
///    energies into the long-term level/gain trackers in `trk`, and — when
///    `half > 0` — builds the eight-band × two-half-frame spectrum and its
///    per-band exponents.
///
/// 2. Everything else runs **only when `half > 0`**, i.e. once per 20 ms
///    frame, on the second half-frame call. That is the whole reason the
///    encoder has a one-frame delay (SPEC §2.1): the pitch and voicing decision
///    cannot be made until both halves of the frame have been analysed.
///
///    * [`analysis_fft`] (`0x1030d890`) takes the **secondary** analysis: 255
///      ring samples through the 128-tap wide ramp window at `0x1037f780`, a
///      256-point real FFT at exponent −7, and the magnitude-squared spectrum
///      of its 128 bins. This is a *different* window from the front end's
///      199-tap Hamming — the encoder runs two analyses of the same audio, a
///      narrow one for the amplitude envelope and this wide one for pitch.
///    * [`pitch_voicing_frame`] (`0x1030eaa0`) then refines the fundamental
///      against that power spectrum with the sub-band `total` vector as its
///      correlation input, takes the band voicing decision from the eight-band
///      spectrum, applies the octave clamp, and conditions the per-band voicing
///      gains on the noise picture in `trk`.
///
/// **Three stack buffers are aliased in the original**, and all three aliases
/// turn out to be unobservable — which is worth stating explicitly, because two
/// of them look load-bearing.
///
/// * The 516-byte spectral buffer is passed to `0x1030d890` as *both* the
///   transform buffer and the magnitude output. The magnitudes overwrite the
///   128 complex bins in place, which is exact because each `i32` result lands
///   on precisely the pair it was computed from. The transform buffer is
///   `N + 2 = 258` words and the magnitudes cover only 256, so the 129th `i32`
///   is the Nyquist bin's two words reinterpreted rather than a magnitude.
///   This port reconstructs that word anyway; a mutation test confirms the
///   pitch stage reads only the 128 real magnitudes and never the 129th, while
///   perturbing the 128th does break the comparison.
/// * The 64-byte slot serves as both the sub-band energy accumulator and the
///   eight-band total. The accumulator is consumed before the total is written,
///   and the total is written in full (32 words), so separating them is exact.
/// * The 512-byte band spectrum abuts that slot, and band 7's `i32` scratch
///   runs 64 bytes past its end into it; the total overwrites those bytes
///   afterwards, so nothing survives the call that the caller reads.
///
/// The original's seventh and ninth arguments (the caller's `flags & 0x80` and
/// `S+0x16b8`), and the word it fetches from `trk[0xc0]` to pass on, are pushed
/// and read by nothing.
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
    // The original's stack frame, in ascending address order: local_454 (the
    // eight band exponents), local_444 (the band spectrum), local_244 (the
    // sub-band accumulator, then the eight-band total), local_204 (the
    // transform buffer, then the power spectrum).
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
        // The 129th entry is the transform buffer's Nyquist pair, which the
        // in-place magnitude pass never reaches.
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

/// `0x1030f710` — the encoder's spectral analysis stage: envelope matching,
/// band voicing, and two 40-band filter-bank taps over the new audio.
///
/// **Envelope first.** [`spectral_envelope_frame`] (`0x10314070`) constructs the
/// minimum-phase reference spectrum from the frame's 129 power bins, compares
/// the measured spectrum against it, and writes the linear phase plus the eight
/// per-band match scores into the tracker at `+0x6e0`. Both of its exponent
/// arguments come from the single spectrum exponent word at `+0x60c`: the power
/// spectrum uses it as it stands, the complex spectrum uses it **halved** — an
/// arithmetic 16-bit `>> 1`, then zero-extended, so a negative exponent enters
/// the callee as a large positive one. The two eight-word vectors it reads,
/// `amp` at `+0x636` and `lvl` at `+0x686`, are the first and the sixth vectors
/// of the band voicing working block, and `+0x6d6` is that block's exponent.
///
/// **Then band voicing**, but only when `active > 0` — i.e. once per 20 ms
/// frame, not once per half. [`frame_band_voicing`] (`0x1030f470`) resolves the
/// mid-frame parameter triple, divides the upper 128 spectral bins by the lower
/// 128 to get the high-band energy ratio, and turns that plus the four
/// eight-band vectors into the per-band voicing metric and weights, which land
/// back in the same tracker. `mode` is the word at `cfg + 0x180`.
///
/// **Then the filter-bank history ages and two new taps are taken.** The three
/// 80-word output rows at `+0x72e`, `+0x7ce`, `+0x86e` shift up one place, as do
/// their exponent pairs at `+0x90e`, `+0x912`, `+0x916`; then two consecutive
/// 80-sample windows of the analysis ring — starting at ring word
/// `2·(0x72 − advance)` and 40 words later — are copied into the scratch buffer
/// and run through [`subband_filterbank`] (`0x1031cb10`) with `n = 40` at
/// exponent 15, writing 40 sub-band amplitudes each into the newest row and
/// their block exponents into `+0x90e` and `+0x910`.
///
/// So the two taps overlap by half a window and land 40 samples apart: a 10 ms
/// hop at 8 kHz, one per half-frame.
///
/// The original passes a sixth argument to `0x1030f470` that the callee never
/// reads; it is not modelled.
///
/// Domain: `advance` is the number of new samples, `<= 0x72` so the ring index
/// stays non-negative, and the ring must hold `2·(0x72 − advance) + 0x78` words.
/// `work` is the caller's 258-word scratch, of which the first 80 are used.
fn analyse_frame_spectrum(
    sp: &mut [i16],
    active: i16,
    ring: &[i16],
    work: &mut [i16],
    advance: i16,
    cfg: &[i16],
    cos_tbl: &[i16],
    fb_win: &[i16],
    fb_tbl: &[i16],
) {
    // Both exponents are formed in 16 bits and zero-extended into the call.
    let power_exp = sp[sp::EXP] as u16 as i32;
    let meas_exp = (sp[sp::EXP] >> 1) as u16 as i32;

    {
        let mut amp = [0i16; 8];
        let mut lvl = [0i16; 8];
        amp.copy_from_slice(&sp[sp::BANDS..sp::BANDS + 8]);
        lvl.copy_from_slice(&sp[sp::LVL..sp::LVL + 8]);
        let lvl_exp = sp[sp::LVL_EXP];
        let mut trk = [0i16; sp::TRK_N];
        trk.copy_from_slice(&sp[sp::TRK..sp::TRK + sp::TRK_N]);
        spectral_envelope_frame(
            &mut trk, work, meas_exp, sp, power_exp, &amp, &lvl, lvl_exp, cos_tbl,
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
        frame_band_voicing(&mut bands, &mut mid, sp, &mut out, cfg[0x180 / 2]);
        sp[sp::BANDS..sp::BANDS + sp::BANDS_N].copy_from_slice(&bands);
        sp[sp::MID..sp::MID + 8].copy_from_slice(&mid);
        sp[sp::TRK..sp::TRK + sp::TRK_V].copy_from_slice(&out);
    }

    // Age the three filter-bank rows and their exponent pairs, oldest first.
    let mut row = sp::FB + 2 * 0x50;
    let mut ew = sp::FB_EXP + 4;
    for _ in 0..2 {
        sp.copy_within(row - 0x50..row, row);
        sp[ew] = sp[ew - 2];
        sp[ew + 1] = sp[ew - 1];
        row -= 0x50;
        ew -= 2;
    }

    // Two 80-sample taps, 40 samples apart.
    let mut at = (0x72i16.wrapping_sub(advance)).wrapping_mul(2);
    let mut out_w = sp::FB;
    let mut exp_w = sp::FB_EXP;
    for _ in 0..2 {
        copy16(work, &ring[at as i32 as usize..], 0x50);
        let e = subband_filterbank(&mut sp[out_w..], work, 0xf, fb_win, 0x28, fb_tbl);
        sp[exp_w] = e as i16;
        at = at.wrapping_add(0x28);
        out_w += 0x28;
        exp_w += 1;
    }
}
