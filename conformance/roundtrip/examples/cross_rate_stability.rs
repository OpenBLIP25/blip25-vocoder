//! Cross-rate stability harness — does a rate conversion hold still over a
//! long, sustained sound?
//!
//! ## What it is for
//!
//! `RHO_CROSS_RATE` is 0.0, so the §4.5 cross-rate magnitude blend is inert: a
//! converted frame carries no weighted contribution from the previous frame's
//! blended output. US7634399 col. 7 describes that blend as damping a feedback
//! loop between the source decoder and the target encoder, on a timescale of
//! roughly 50 frames — longer than most clips in the corpus, and invisible to a
//! metric that averages over a whole file. The crate's other rate-conversion
//! instruments are short-clip spectral distortion and a three-stem
//! bit-exactness comparison, and neither can see a *slow* instability. This
//! harness covers that band: long sustained stimuli, and metrics about *time
//! evolution* rather than average error, run at ρ = 0 and at candidate weights
//! so the difference between them is measurable.
//!
//! ## What it measures, and where
//!
//! Measurement is in the **parameter domain of the destination wire**, not in
//! decoded audio. The blend moves harmonic magnitudes, and the audio path runs
//! them through the engine's synthesis and enhancement, which smooth exactly the
//! frame-to-frame wobble under investigation. So each destination frame — both
//! the converted one and a native encode of the same PCM at the same rate — is
//! decoded back to `MbeParams` with this crate's own dequantizer, and compared
//! trajectory against trajectory.
//!
//! Per stimulus, direction and blend mode:
//!
//! - **bias** — mean of `level(converted) − level(native)` in dB, where level is
//!   `10·log₁₀ Σ M̃ₗ²`, the frame's harmonic energy. A constant offset. Not
//!   instability; reported so it can be subtracted from the next number.
//! - **slow** — worst `|level difference − bias|` in dB after a 25-frame boxcar.
//!   Slow wander about the offset, in the band US7634399 names, with per-frame
//!   quantizer noise averaged out. **This is the headline number**: it is what an
//!   undamped feedback loop would make grow.
//! - **peak** — the same worst excursion without smoothing. Larger than `slow` by
//!   whatever the per-frame jitter contributes; reported so a large `slow` can be
//!   distinguished from a single noisy frame.
//! - **lvl jit** — *excess* level jitter: RMS frame-to-frame change of the
//!   converted level minus the same for the native encode. Negative means the
//!   conversion is smoother than a native encode of the same audio.
//! - **env jit** — *excess* envelope jitter: RMS frame-to-frame change of the
//!   level-normalised log-magnitude envelope, converted minus native. Frames are
//!   compared over the `min(L)` prefix when `L` moves, so a harmonic-count change
//!   contributes only over the harmonics both frames have.
//! - **growth** — RMS of the smoothed drift over the last quarter of the run
//!   divided by the same over the first quarter. A ratio near 1 means whatever
//!   error exists is stationary; a ratio well above 1 is the signature of
//!   divergence.
//! - **chg** / **eff** — destination frames this mode changed against the shipped
//!   ρ = 0 run: `chg` counts changed wire *bits*, `eff` counts changed
//!   reconstructed *level*. Believe `eff`. A predictive destination quantizer
//!   emits different residual bits once its state has been perturbed even where
//!   the reconstruction is identical, so `chg` runs high for free. A row with
//!   `eff = 0` measured nothing about its mode.
//!
//! A stimulus is called **DIVERGENT** if any frame is non-finite, or `slow`
//! exceeds 6 dB, or `peak` exceeds 15 dB, or growth exceeds 1.5 while the last
//! quarter's RMS smoothed drift is itself above 2 dB. The double condition on
//! growth matters: a ratio of 3 on a run whose drift is 0.05 dB throughout is
//! floating-point noise, not instability.
//!
//! ## Stimuli
//!
//! Every stimulus is at least 500 measured frames after the warm-up drop
//! (default 640 total, 600 measured, 12.8 s), which is >10× the ~50-frame
//! timescale US7634399 names. `--frames 5000` runs 100 s.
//!
//! - `held_vowel` — a formant-shaped /a/ at a fixed 115 Hz. Nothing moves, so
//!   any wandering output is the converter's own.
//! - `slow_vibrato` — the same vowel with ±5% pitch vibrato at 3 Hz. The pitch
//!   crosses the fast-path threshold constantly, so the mix actually runs.
//! - `vowel_swell` — a held vowel whose *level* swings ±10 dB with a 4 s period.
//!   The only stimulus here that can testify about a **level**-domain feedback
//!   loop: the others hold level constant, which leaves such a loop nothing to
//!   lag, and measurably nothing to do.
//! - `slow_pitch_ramp` — the same vowel sweeping 100 → 200 Hz across the whole
//!   run. Its source pitch never settles, so `R_prev` stays off 1 and the §4.5
//!   mix runs continuously rather than in bursts.
//! - `long_tone` — a 1 kHz sinusoid. A control: full→half diverts tones to the
//!   wire's tone frame and skips the predictor entirely, so this stimulus mostly
//!   checks that the tone path stays put.
//!
//! ## Modes
//!
//! ρ = 0 (shipped), ρ = 0.65 as a level blend (the US7634399 value), ρ = 0.65 as
//! a shape-only blend, and **ρ = 0.99 as a sensitivity control** — near-pure
//! feedback, which is the runaway the other rows are screened for. A stimulus on
//! which the control is no worse than ρ = 0 does not excite the loop and cannot
//! testify about it; read the control row before believing a "stable" verdict.
//!
//! Run: cargo run --release -p blip25-conformance-roundtrip \
//!          --example cross_rate_stability -- [--frames N] [--per-frame]

use blip25_vocoder::fullrate::dequantize::{
    dequantize as full_dequantize, DecoderState as FullDecoderState,
};
use blip25_vocoder::fullrate::frame::decode_frame as decode_full_frame;
use blip25_vocoder::halfrate::dequantize::{
    classify_frame, decode_to_params as half_decode_to_params, Decoded as HalfDecoded,
    DecoderState as HalfDecoderState, FrameKind,
};
use blip25_vocoder::halfrate::frame::{decode_frame as decode_half_frame, DIBITS_PER_FRAME};
use blip25_vocoder::mbe_params::MbeParams;
use blip25_vocoder::rate_conversion::{CrossRateBlend, FullToHalfConverter, HalfToFullConverter};
use blip25_vocoder::vocoder::{Rate, Vocoder, FRAME_SAMPLES};

const FULL: Rate = Rate::FullRate7200x4400;
const HALF: Rate = Rate::HalfRate3600x2450;

/// Frames dropped from the head of every run before any metric accumulates: the
/// silent lead-in and onset ramp every stimulus carries (see [`ONSET_SECS`]), the
/// encoder's one-frame delay, the cross-rate predictor's cold start (Annex L row
/// 30, nothing to do with the signal) and the destination quantizer's own
/// predictor settling. Start-up error is real but it is not a stability
/// question.
const WARMUP_FRAMES: usize = 40;

/// Silence before, and raised-cosine fade-in of, every stimulus.
///
/// Not cosmetic. A sustained sound that starts at full amplitude on sample 0
/// makes the **full-rate** pitch estimator lock to a wrong candidate and stay
/// there for the whole run: measured on a 110 Hz harmonic stack, it reported
/// `ω̃₀ = 0.19483` (248 Hz, L = 14) bit-identically on every frame and for every
/// `f₀` from 90 to 260 Hz, while the half-rate estimator tracked the true pitch
/// throughout. With a 200 ms silent lead-in and a 100 ms fade the same stimulus
/// reports 0.08637 (110 Hz, L = 33) and the converter lands within one grid step
/// of a native encode. Corpus speech never shows the failure because it begins
/// from silence.
///
/// A pinned source pitch would also silently void the whole experiment: `R_prev`
/// stays at 1, the §4.5 fast path takes every frame, and no blend mode can
/// change anything.
const ONSET_SECS: (f64, f64) = (0.2, 0.1);

/// Decibels per unit of `log₂` magnitude: `20·log₁₀ 2`.
const DB_PER_LOG2: f64 = 6.020_599_913_279_624;

// ------------------------------------------------------------------- stimuli

/// A vowel-like harmonic envelope evaluated at `hz`: a `1/f` glottal source
/// through three formant resonances over a broadband floor.
///
/// The floor and the source tilt are load-bearing, not cosmetic. Narrow
/// resonances alone put nearly all the frame's energy into two or three
/// harmonics, and `params_to_tone`'s energy-concentration test then reads the
/// frame as a **tone** — which diverts `FullToHalfConverter` to the wire's tone
/// frame and skips the cross-rate predictor entirely, making every blend mode
/// produce identical output. A stimulus that cannot reach the code under test is
/// worse than no stimulus, so the envelope here is deliberately broad. The
/// harness reports the tone-frame count per run so a regression to that state is
/// visible rather than silent.
fn formant_gain(hz: f64) -> f64 {
    // /a/-ish: F1 730, F2 1090, F3 2440, with realistic wide bandwidths.
    const FORMANTS: [(f64, f64); 3] = [(730.0, 130.0), (1090.0, 170.0), (2440.0, 260.0)];
    let mut g = 0.12; // broadband floor: real vowels do not drop 40 dB between formants
    for (f, bw) in FORMANTS {
        let d = (hz - f) / bw;
        g += 1.0 / (1.0 + d * d);
    }
    // 1/f glottal source: low harmonics carry most of the energy, as in speech.
    g * (150.0 / hz.max(80.0))
}

/// Amplitude envelope at time `t`: zero through the silent lead-in, a
/// raised-cosine through the fade, unity after. See [`ONSET_SECS`].
fn onset(t: f64) -> f64 {
    let (lead, ramp) = ONSET_SECS;
    if t < lead {
        0.0
    } else if t < lead + ramp {
        0.5 - 0.5 * (std::f64::consts::PI * (t - lead) / ramp).cos()
    } else {
        1.0
    }
}

/// Sum a harmonic series whose fundamental follows `f0(t)` and whose overall
/// level follows `gain(t)`. Phase is integrated per sample so a moving `f0` stays
/// continuous, and each harmonic carries a fixed phase offset so the waveform is
/// not an impulse train.
fn voiced_stimulus_gain(
    frames: usize,
    f0: impl Fn(f64) -> f64,
    gain: impl Fn(f64) -> f64,
) -> Vec<i16> {
    let n = frames * FRAME_SAMPLES;
    let mut out = Vec::with_capacity(n);
    // One phase accumulator for the fundamental; harmonic k rides at k·φ.
    let mut phase = 0.0f64;
    for i in 0..n {
        let t = i as f64 / 8000.0;
        let f = f0(t);
        let mut s = 0.0f64;
        let mut k = 1usize;
        while (k as f64) * f < 3800.0 && k <= 56 {
            let phi = ((k * 7919) % 1000) as f64 / 1000.0 * 2.0 * std::f64::consts::PI;
            s += formant_gain((k as f64) * f) * ((k as f64) * phase + phi).sin();
            k += 1;
        }
        phase += 2.0 * std::f64::consts::PI * f / 8000.0;
        if phase > 2.0 * std::f64::consts::PI {
            phase -= 2.0 * std::f64::consts::PI;
        }
        out.push(s * onset(t) * gain(t));
    }
    normalise(out, 8000.0)
}

/// [`voiced_stimulus_gain`] at a constant level.
fn voiced_stimulus(frames: usize, f0: impl Fn(f64) -> f64) -> Vec<i16> {
    voiced_stimulus_gain(frames, f0, |_| 1.0)
}

/// Scale a float buffer to a given peak and quantise to `i16`.
fn normalise(x: Vec<f64>, peak: f64) -> Vec<i16> {
    let m = x.iter().fold(0.0f64, |a, &v| a.max(v.abs())).max(1e-12);
    x.iter()
        .map(|&v| (v / m * peak).round().clamp(-32768.0, 32767.0) as i16)
        .collect()
}

fn stimuli(frames: usize) -> Vec<(String, Vec<i16>)> {
    let mut out = Vec::new();
    out.push(("held_vowel".to_string(), voiced_stimulus(frames, |_| 115.0)));
    out.push((
        "slow_vibrato".to_string(),
        voiced_stimulus(frames, |t| {
            150.0 * (1.0 + 0.05 * (2.0 * std::f64::consts::PI * 3.0 * t).sin())
        }),
    ));
    // A held vowel whose *level* swings ±10 dB with a 4 s period. The other
    // stimuli hold level constant, which gives a level-domain feedback loop
    // nothing to lag: measured, even ρ = 0.99 moves their level by under 0.02 dB.
    // A loop that damps loudness can only be exercised by loudness that moves,
    // and a slow swell is the sustained form of that.
    out.push((
        "vowel_swell".to_string(),
        voiced_stimulus_gain(
            frames,
            |_| 130.0,
            |t| {
                let db = -10.0 + 10.0 * (2.0 * std::f64::consts::PI * t / 4.0).sin();
                10f64.powf(db / 20.0)
            },
        ),
    ));
    let secs = (frames * FRAME_SAMPLES) as f64 / 8000.0;
    out.push((
        "slow_pitch_ramp".to_string(),
        voiced_stimulus(frames, move |t| 100.0 + 100.0 * (t / secs).min(1.0)),
    ));
    let tone: Vec<f64> = (0..frames * FRAME_SAMPLES)
        .map(|i| {
            let t = i as f64 / 8000.0;
            (2.0 * std::f64::consts::PI * 1000.0 * t).sin() * onset(t)
        })
        .collect();
    out.push(("long_tone".to_string(), normalise(tone, 8000.0)));
    out
}

// --------------------------------------------------------------- wire plumbing

/// Wire bytes → dibits, MSB-first, two bits per dibit. Same convention as the
/// `Transcoder`'s internal unpacker; reproduced here because the harness drives
/// the converters directly in order to reach their blend-mode setter.
fn unpack_dibits<const N: usize>(bytes: &[u8]) -> [u8; N] {
    let mut out = [0u8; N];
    for (i, slot) in out.iter_mut().enumerate() {
        let hi = (bytes[i / 4] >> (7 - 2 * (i % 4))) & 1;
        let lo = (bytes[i / 4] >> (6 - 2 * (i % 4))) & 1;
        *slot = (hi << 1) | lo;
    }
    out
}

/// Native encode of `pcm` at `rate`. One wire frame per 20 ms; the engine's
/// one-frame delay means frame `k` of the result describes frame `k − 1` of the
/// audio, which is true of every run here and so cancels in the comparison.
fn native_wire(rate: Rate, pcm: &[i16]) -> Vec<Vec<u8>> {
    let mut tx = Vocoder::new(rate);
    pcm.chunks_exact(FRAME_SAMPLES)
        .map(|f| tx.encode_pcm(f).expect("frame length is FRAME_SAMPLES"))
        .collect()
}

// ---------------------------------------------------------------- readback

/// One destination frame reduced to the two quantities a stability question is
/// about: where the frame's energy sits, and what shape it has.
#[derive(Clone)]
struct Reading {
    /// `10·log₁₀ Σ M̃ₗ²` — the frame's harmonic energy in dB. Chosen over the
    /// mean log magnitude because it is stable when `L` changes.
    level_db: f64,
    /// Level-normalised log-magnitude envelope in dB, one entry per harmonic.
    shape_db: Vec<f64>,
}

fn read_params(p: &MbeParams) -> Option<Reading> {
    let amps = p.amplitudes_slice();
    if amps.is_empty() || amps.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let energy: f64 = amps.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let logs: Vec<f64> = amps
        .iter()
        .map(|&v| f64::from(v).max(1e-10).log2())
        .collect();
    let mean = logs.iter().sum::<f64>() / logs.len() as f64;
    Some(Reading {
        level_db: 10.0 * (energy + 1e-12).log10(),
        shape_db: logs.iter().map(|l| DB_PER_LOG2 * (l - mean)).collect(),
    })
}

/// Decode a stream of destination-rate wire frames back to readings. `None`
/// marks a frame the destination decoder rejected (erasure / repeat trigger).
fn read_full_stream(frames: &[Vec<u8>]) -> Vec<Option<Reading>> {
    let mut state = FullDecoderState::new();
    frames
        .iter()
        .map(|f| {
            let frame = decode_full_frame(&unpack_dibits::<72>(f));
            full_dequantize(&frame.info, &mut state)
                .ok()
                .and_then(|p| read_params(&p))
        })
        .collect()
}

fn read_half_stream(frames: &[Vec<u8>]) -> Vec<Option<Reading>> {
    let mut state = HalfDecoderState::new();
    frames
        .iter()
        .map(|f| {
            let frame = decode_half_frame(&unpack_dibits::<DIBITS_PER_FRAME>(f));
            match half_decode_to_params(&frame.info, &mut state) {
                Ok(HalfDecoded::Voice(p)) | Ok(HalfDecoded::Tone { params: p, .. }) => {
                    read_params(&p)
                }
                _ => None,
            }
        })
        .collect()
}

// ----------------------------------------------------------------- conversion

/// Convert a full-rate stream to half-rate under `blend`. Rejected frames are
/// reported as `None` so the output stays frame-aligned with the native run.
fn convert_full_to_half(src: &[Vec<u8>], blend: CrossRateBlend) -> (Vec<Vec<u8>>, usize) {
    let mut conv = FullToHalfConverter::new();
    conv.set_cross_rate_blend(blend);
    let mut out = Vec::with_capacity(src.len());
    let mut rejects = 0usize;
    for f in src {
        match conv.convert(&unpack_dibits::<72>(f)) {
            Ok(d) => out.push(pack_dibits(&d)),
            Err(_) => {
                rejects += 1;
                out.push(vec![0u8; HALF.fec_frame_bytes()]);
            }
        }
    }
    (out, rejects)
}

fn convert_half_to_full(src: &[Vec<u8>], blend: CrossRateBlend) -> (Vec<Vec<u8>>, usize) {
    let mut conv = HalfToFullConverter::new();
    conv.set_cross_rate_blend(blend);
    let mut out = Vec::with_capacity(src.len());
    let mut rejects = 0usize;
    for f in src {
        match conv.convert(&unpack_dibits::<DIBITS_PER_FRAME>(f)) {
            Ok(d) => out.push(pack_dibits(&d)),
            Err(_) => {
                rejects += 1;
                out.push(vec![0u8; FULL.fec_frame_bytes()]);
            }
        }
    }
    (out, rejects)
}

/// How many half-rate frames in a stream carry the wire's tone signature. A
/// voiced stimulus should score 0: a tone frame bypasses the cross-rate
/// predictor, so a nonzero count on a vowel means the row below it is measuring
/// nothing.
fn tone_frames(frames: &[Vec<u8>]) -> usize {
    frames
        .iter()
        .filter(|f| {
            let frame = decode_half_frame(&unpack_dibits::<DIBITS_PER_FRAME>(f));
            classify_frame(&frame.info) == FrameKind::Tone
        })
        .count()
}

fn frames_differing(a: &[Vec<u8>], b: &[Vec<u8>]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

/// Measured frames whose reconstructed level differs from the baseline run by
/// more than 0.01 dB.
///
/// The companion to [`frames_differing`], and the one to believe. Destination
/// quantizers are predictive, so once a mode has perturbed the encoder's state
/// the emitted *bits* differ on nearly every subsequent frame even where the
/// reconstructed parameters are identical — measured on a held vowel, ρ = 0.65
/// changed 639 of 640 half→full wire frames while the decoded level matched the
/// ρ = 0 run exactly from frame 94 onward. A row with a large `chg` and `eff = 0`
/// changed the bits and nothing else.
fn frames_effective(a: &[Option<Reading>], b: &[Option<Reading>]) -> usize {
    let n = a.len().min(b.len());
    let lo = WARMUP_FRAMES.min(n);
    (lo..n)
        .filter(|&k| match (&a[k], &b[k]) {
            (Some(x), Some(y)) => (x.level_db - y.level_db).abs() > 0.01,
            (None, None) => false,
            _ => true,
        })
        .count()
}

fn pack_dibits(dibits: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; dibits.len() / 4];
    for (i, &d) in dibits.iter().enumerate() {
        out[i / 4] |= (d & 3) << (6 - 2 * (i % 4));
    }
    out
}

// -------------------------------------------------------------------- metrics

/// Width of the boxcar that separates slow wander from frame-to-frame jitter.
/// US7634399 col. 7 puts the feedback loop it damps at roughly 50 frames, so a
/// 25-frame average passes that band and rejects per-frame quantizer noise.
const SLOW_WINDOW: usize = 25;

struct Metrics {
    n: usize,
    bias_db: f64,
    worst_drift_db: f64,
    worst_slow_db: f64,
    excess_level_jitter_db: f64,
    excess_env_jitter_db: f64,
    growth: f64,
    last_quarter_rms_db: f64,
    bad_frames: usize,
    l_changes: usize,
}

impl Metrics {
    fn divergent(&self) -> bool {
        self.n == 0
            || !self.worst_slow_db.is_finite()
            || self.worst_drift_db > 15.0
            || self.worst_slow_db > 6.0
            || (self.growth > 1.5 && self.last_quarter_rms_db > 2.0)
    }
}

/// `SLOW_WINDOW`-wide boxcar. Shorter than the window at the ends, which is
/// harmless: the metric taken from it is a worst-case magnitude.
fn smooth(v: &[f64]) -> Vec<f64> {
    (0..v.len())
        .map(|i| {
            let lo = i.saturating_sub(SLOW_WINDOW / 2);
            let hi = (i + SLOW_WINDOW / 2 + 1).min(v.len());
            v[lo..hi].iter().sum::<f64>() / (hi - lo) as f64
        })
        .collect()
}

/// RMS frame-to-frame change of a per-frame vector, over the `min(len)` prefix
/// of each consecutive pair. `None` entries break the chain rather than being
/// interpolated across.
fn shape_jitter_db(r: &[Option<Reading>]) -> (f64, usize) {
    let mut acc = 0.0f64;
    let mut n = 0usize;
    let mut l_changes = 0usize;
    for w in r.windows(2) {
        let (Some(a), Some(b)) = (&w[0], &w[1]) else {
            continue;
        };
        if a.shape_db.len() != b.shape_db.len() {
            l_changes += 1;
        }
        let m = a.shape_db.len().min(b.shape_db.len());
        for i in 0..m {
            let d = b.shape_db[i] - a.shape_db[i];
            acc += d * d;
            n += 1;
        }
    }
    (
        if n == 0 { 0.0 } else { (acc / n as f64).sqrt() },
        l_changes,
    )
}

/// RMS frame-to-frame change of the frame level.
fn level_jitter_db(r: &[Option<Reading>]) -> f64 {
    let mut acc = 0.0f64;
    let mut n = 0usize;
    for w in r.windows(2) {
        let (Some(a), Some(b)) = (&w[0], &w[1]) else {
            continue;
        };
        let d = b.level_db - a.level_db;
        acc += d * d;
        n += 1;
    }
    if n == 0 {
        0.0
    } else {
        (acc / n as f64).sqrt()
    }
}

fn rms(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt()
}

fn metrics(out: &[Option<Reading>], reference: &[Option<Reading>]) -> Metrics {
    let n = out.len().min(reference.len());
    let lo = WARMUP_FRAMES.min(n);
    let out = &out[lo..n];
    let reference = &reference[lo..n];

    let mut diffs = Vec::new();
    let mut bad = 0usize;
    for (o, r) in out.iter().zip(reference) {
        match (o, r) {
            (Some(o), Some(r)) => diffs.push(o.level_db - r.level_db),
            _ => bad += 1,
        }
    }
    let bias = if diffs.is_empty() {
        0.0
    } else {
        diffs.iter().sum::<f64>() / diffs.len() as f64
    };
    let centred: Vec<f64> = diffs.iter().map(|d| d - bias).collect();
    let worst = centred.iter().fold(0.0f64, |a, &v| a.max(v.abs()));

    // Slow wander and its growth are both taken from the smoothed series: a
    // per-frame maximum is dominated by quantizer noise, which is not the
    // quantity a feedback loop would make grow.
    let slow = smooth(&centred);
    let worst_slow = slow.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
    let q = slow.len() / 4;
    let (first_q, last_q) = if q >= 8 {
        (rms(&slow[..q]), rms(&slow[slow.len() - q..]))
    } else {
        (0.0, 0.0)
    };
    let growth = if first_q > 1e-9 {
        last_q / first_q
    } else {
        1.0
    };

    let (env_out, l_changes) = shape_jitter_db(out);
    let (env_ref, _) = shape_jitter_db(reference);

    Metrics {
        n: diffs.len(),
        bias_db: bias,
        worst_drift_db: worst,
        worst_slow_db: worst_slow,
        excess_level_jitter_db: level_jitter_db(out) - level_jitter_db(reference),
        excess_env_jitter_db: env_out - env_ref,
        growth,
        last_quarter_rms_db: last_q,
        bad_frames: bad,
        l_changes,
    }
}

// ----------------------------------------------------------------------- main

fn arg_usize(name: &str, default: usize) -> usize {
    let args: Vec<String> = std::env::args().collect();
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn main() {
    // Clamped so at least 500 frames survive the warm-up drop, which is the
    // sustained-material requirement this harness exists to satisfy.
    let frames = arg_usize("--frames", 640).max(500 + WARMUP_FRAMES);
    let per_frame = std::env::args().any(|a| a == "--per-frame");

    // The last row is a **sensitivity control**, not a candidate. At ρ = 0.99 the
    // blend is almost pure feedback: the frame is 99% the previous frame's own
    // blended output, which is the runaway the other rows are being screened for.
    // If the harness cannot flag that, it cannot flag anything, and the "stable"
    // verdicts above it are not evidence.
    let modes: [(&str, CrossRateBlend); 4] = [
        ("rho=0.00 level", CrossRateBlend::Level(0.0)),
        ("rho=0.65 level", CrossRateBlend::Level(0.65)),
        ("rho=0.65 shape", CrossRateBlend::ShapeOnly(0.65)),
        ("rho=0.99 CONTROL", CrossRateBlend::Level(0.99)),
    ];

    println!(
        "Cross-rate stability harness — {frames} frames per stimulus \
         ({:.1} s), first {WARMUP_FRAMES} dropped as warm-up, \
         {} measured.\n\
         Parameter-domain measurement on the destination wire; the reference is \
         a native encode\nof the same PCM at the destination rate.\n\
         Metric definitions are in this example's module docs.",
        (frames * FRAME_SAMPLES) as f64 / 8000.0,
        frames - WARMUP_FRAMES
    );

    for (name, pcm) in stimuli(frames) {
        let wire_full = native_wire(FULL, &pcm);
        let wire_half = native_wire(HALF, &pcm);
        let ref_half = read_half_stream(&wire_half);
        let ref_full = read_full_stream(&wire_full);

        // ρ = 0 is the shipped configuration and the baseline every other mode is
        // read against, including for the `chg` column.
        let base_fh = convert_full_to_half(&wire_full, CrossRateBlend::Level(0.0)).0;
        let base_hf = convert_half_to_full(&wire_half, CrossRateBlend::Level(0.0)).0;
        let base_fh_read = read_half_stream(&base_fh);
        let base_hf_read = read_full_stream(&base_hf);

        println!("\n=== {name} ===");
        let tones = tone_frames(&base_fh);
        if tones > 0 {
            println!(
                "  note: {tones} of {} converted half-rate frames carry the wire tone \
                 signature.\n  Tone frames bypass the cross-rate predictor, so \
                 full->half rows below are inert there.",
                base_fh.len()
            );
        }
        println!(
            "{:<16} {:>10} {:>8} {:>8} {:>8} {:>8} {:>8} {:>7} {:>6} {:>5} {:>6} {:>4}  verdict",
            "mode",
            "direction",
            "bias dB",
            "slow dB",
            "peak dB",
            "lvl jit",
            "env jit",
            "growth",
            "chg",
            "eff",
            "L chg",
            "bad"
        );

        for (label, blend) in modes {
            let (dst, rejects) = convert_full_to_half(&wire_full, blend);
            let readings = read_half_stream(&dst);
            let m = metrics(&readings, &ref_half);
            report(
                label,
                "full->half",
                &m,
                rejects,
                frames_differing(&dst, &base_fh),
                frames_effective(&readings, &base_fh_read),
            );
            if per_frame {
                dump(&name, label, "full->half", &readings, &ref_half);
            }

            let (dst, rejects) = convert_half_to_full(&wire_half, blend);
            let readings = read_full_stream(&dst);
            let m = metrics(&readings, &ref_full);
            report(
                label,
                "half->full",
                &m,
                rejects,
                frames_differing(&dst, &base_hf),
                frames_effective(&readings, &base_hf_read),
            );
            if per_frame {
                dump(&name, label, "half->full", &readings, &ref_full);
            }
        }
    }

    println!(
        "\nRead `eff` first: how many measured frames this mode changed the \
         reconstructed level\non, against the shipped ρ = 0 run. A row with \
         eff = 0 measured nothing about its mode,\nwhatever `chg` says. Then read \
         `slow` and `growth`: a stable configuration holds slow\nwander small and \
         growth near 1, regardless of how large `bias` is — bias is a fixed\n\
         offset the blend question does not touch, and on these stimuli it is \
         mostly the two\ncodecs' own disagreement.\n\n\
         The ρ = 0.99 row is a control. If it is not worse than the rows above it \
         on a given\nstimulus, that stimulus does not excite the feedback loop and \
         cannot testify about it."
    );
}

fn report(
    label: &str,
    direction: &str,
    m: &Metrics,
    rejects: usize,
    changed: usize,
    effective: usize,
) {
    println!(
        "{:<16} {:>10} {:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>7.2} {:>6} {:>5} {:>6} {:>4}  {}",
        label,
        direction,
        m.bias_db,
        m.worst_slow_db,
        m.worst_drift_db,
        m.excess_level_jitter_db,
        m.excess_env_jitter_db,
        m.growth,
        changed,
        effective,
        m.l_changes,
        m.bad_frames + rejects,
        if m.divergent() { "DIVERGENT" } else { "stable" }
    );
}

/// Per-frame level trajectory, for eyeballing a suspicious run.
fn dump(
    stimulus: &str,
    label: &str,
    direction: &str,
    out: &[Option<Reading>],
    reference: &[Option<Reading>],
) {
    for (k, (o, r)) in out.iter().zip(reference).enumerate() {
        let f = |x: &Option<Reading>| {
            x.as_ref()
                .map(|v| (v.level_db, v.shape_db.len()))
                .unwrap_or((f64::NAN, 0))
        };
        let ((a, la), (b, lb)) = (f(o), f(r));
        println!("#frame {stimulus} {label} {direction} {k} {a:.3} L{la} {b:.3} L{lb}");
    }
}
