//! Post-decode PCM enhancement: an optional filter chain applied to decoded
//! audio before it leaves the [`Vocoder`](crate::vocoder::Vocoder).
//!
//! The codec's synthesis output is the reference's, sample for sample. A
//! radio's audio path adds its own processing between that output and the
//! speaker — equalisation, level control, a soft unmute — and this module
//! offers the same kind of chain as an opt-in [`EnhancementMode`].
//!
//! [`EnhancementMode::None`] is the default and does nothing at all: decoded
//! PCM is returned exactly as the codec produced it.
//! [`EnhancementMode::Classical`] runs these stages in order, each optional:
//!
//! 1. **Two biquads in cascade** — by default a 250 Hz high-pass to take out
//!    rumble below the speaker's range, then a +3 dB peak at 2.5 kHz for
//!    intelligibility.
//! 2. **A feed-forward compressor** on the signal envelope, for playback
//!    loudness control. Off by default.
//! 3. **A boundary fade** — a short raised-cosine fade-in on the first frame
//!    decoded after a concealed one, to suppress the click at the seam.
//! 4. **A fixed output gain.**
//!
//! None of this is on the conformance path; a consumer that needs the codec's
//! output bit for bit keeps [`EnhancementMode::None`].

use core::f32::consts::PI;

/// The sample rate the default chain is designed for, and the only one the
/// codec produces.
const SAMPLE_RATE_HZ: f32 = crate::mbe_params::SAMPLE_RATE_HZ as f32;

/// Samples the chain filters at a time: one codec frame.
const BLOCK: usize = crate::mbe_params::SAMPLES_PER_FRAME as usize;

/// Which enhancement, if any, a [`Vocoder`](crate::vocoder::Vocoder) applies
/// to decoded PCM. Set with
/// [`Vocoder::set_enhancement`](crate::vocoder::Vocoder::set_enhancement).
#[derive(Clone, Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum EnhancementMode {
    /// No post-processing: the codec's own output.
    #[default]
    None,

    /// The filter chain [`ClassicalConfig`] describes.
    Classical(ClassicalConfig),
}

/// The stages of [`EnhancementMode::Classical`].
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ClassicalConfig {
    /// Up to two biquads, run in order. A `None` slot is bypassed.
    pub biquads: [Option<Biquad>; 2],

    /// The compressor. `None` disables it.
    pub compressor: Option<Compressor>,

    /// Length in samples of the raised-cosine fade-in applied to the first
    /// frame decoded after a concealed one. 0 disables the fade.
    pub boundary_fade_samples: usize,

    /// Constant gain in dB applied after every other stage; the result
    /// saturates at the `i16` limits. 0 leaves the level alone. Decoders that
    /// present "loud" audio typically add 8–10 dB here.
    pub output_gain_db: f32,
}

impl Default for ClassicalConfig {
    /// A 250 Hz high-pass, a +3 dB peak at 2.5 kHz, and a 5 ms boundary fade.
    ///
    /// The high-pass and the peak help tones and leave speech alone. The
    /// compressor is off: at ordinary settings (3:1 above −18 dBFS) it costs
    /// more on speech than it gains elsewhere. The fade does nothing on a
    /// clean channel and softens the recovery from a dropped frame.
    fn default() -> Self {
        Self {
            biquads: [
                Some(Biquad::high_pass(SAMPLE_RATE_HZ, 250.0, 0.707)),
                Some(Biquad::peaking(SAMPLE_RATE_HZ, 2_500.0, 1.0, 3.0)),
            ],
            compressor: None,
            boundary_fade_samples: 40,
            output_gain_db: 0.0,
        }
    }
}

/// Coefficients of one second-order IIR section, normalized so that `a0` is 1:
///
/// ```text
/// y[n] = b0·x[n] + b1·x[n−1] + b2·x[n−2] − a1·y[n−1] − a2·y[n−2]
/// ```
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Biquad {
    /// Numerator coefficient on `x[n]`.
    pub b0: f32,
    /// Numerator coefficient on `x[n-1]`.
    pub b1: f32,
    /// Numerator coefficient on `x[n-2]`.
    pub b2: f32,
    /// Denominator coefficient on `y[n-1]`.
    pub a1: f32,
    /// Denominator coefficient on `y[n-2]`.
    pub a2: f32,
}

impl Biquad {
    /// Second-order high-pass with corner `fc_hz` and quality factor `q`, for
    /// a sample rate of `fs_hz`. `q = 0.707` gives a Butterworth response.
    /// Coefficients follow the RBJ Audio EQ Cookbook.
    #[must_use]
    pub fn high_pass(fs_hz: f32, fc_hz: f32, q: f32) -> Self {
        let w0 = 2.0 * PI * fc_hz / fs_hz;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        let b0 = (1.0 + cos_w0) / 2.0 / a0;
        let b1 = -(1.0 + cos_w0) / a0;
        let b2 = (1.0 + cos_w0) / 2.0 / a0;
        let a1 = -2.0 * cos_w0 / a0;
        let a2 = (1.0 - alpha) / a0;
        Self { b0, b1, b2, a1, a2 }
    }

    /// Peaking equaliser centred on `fc_hz` with quality factor `q` and a
    /// gain of `gain_db` at the centre, for a sample rate of `fs_hz`.
    /// Coefficients follow the RBJ Audio EQ Cookbook.
    #[must_use]
    pub fn peaking(fs_hz: f32, fc_hz: f32, q: f32, gain_db: f32) -> Self {
        let a = 10f32.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * fc_hz / fs_hz;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha / a;
        let b0 = (1.0 + alpha * a) / a0;
        let b1 = -2.0 * cos_w0 / a0;
        let b2 = (1.0 - alpha * a) / a0;
        let a1 = -2.0 * cos_w0 / a0;
        let a2 = (1.0 - alpha / a) / a0;
        Self { b0, b1, b2, a1, a2 }
    }
}

/// Feed-forward compressor driven by a smoothed envelope of the signal.
///
/// The envelope follows the rectified signal with separate attack and release
/// time constants. While it is above the threshold, the gain is reduced so
/// that every `ratio` dB of envelope above the threshold comes out as 1 dB.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Compressor {
    /// Threshold in dBFS; an envelope above it is reduced.
    pub threshold_db: f32,
    /// Compression ratio: 1.0 is no compression, 3.0 is 3:1. Values below 1
    /// are treated as 1.
    pub ratio: f32,
    /// Attack time constant in milliseconds. Values below 0.1 are treated as
    /// 0.1.
    pub attack_ms: f32,
    /// Release time constant in milliseconds. Values below 0.1 are treated as
    /// 0.1.
    pub release_ms: f32,
    /// Makeup gain in dB, applied after the gain reduction.
    pub makeup_db: f32,
}

/// The chain's running state: filter delay lines, the compressor envelope and
/// the fade still to be applied. One per channel; the default is the cold
/// start.
#[derive(Clone, Debug, Default)]
pub struct EnhancementState {
    biquads: [BiquadState; 2],
    /// Compressor envelope, in linear amplitude with full scale at 1.0.
    envelope: f32,
    /// Samples of the boundary fade not yet applied.
    pending_fade: usize,
}

/// A biquad's delay line in direct form I: the last two inputs and outputs.
#[derive(Clone, Copy, Debug, Default)]
struct BiquadState {
    x1: f32,
    x2: f32,
    y1: f32,
    y2: f32,
}

impl BiquadState {
    #[inline]
    fn process(&mut self, b: &Biquad, x: f32) -> f32 {
        let y = b.b0 * x + b.b1 * self.x1 + b.b2 * self.x2 - b.a1 * self.y1 - b.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

/// A [`Compressor`] with everything that depends only on its settings and the
/// sample rate worked out.
#[derive(Clone, Copy, Debug)]
struct CompressorGains {
    /// Envelope smoothing coefficient while the signal is above the envelope.
    attack: f32,
    /// Envelope smoothing coefficient while it is below.
    release: f32,
    /// Threshold as a linear amplitude.
    threshold: f32,
    /// Makeup gain as a linear factor.
    makeup: f32,
    /// dB of gain reduction per dB of envelope above the threshold.
    slope: f32,
}

impl CompressorGains {
    fn new(c: &Compressor, sample_rate_hz: f32) -> Self {
        Self {
            attack: (-1.0 / (c.attack_ms.max(0.1) * 0.001 * sample_rate_hz)).exp(),
            release: (-1.0 / (c.release_ms.max(0.1) * 0.001 * sample_rate_hz)).exp(),
            threshold: 10f32.powf(c.threshold_db / 20.0),
            makeup: 10f32.powf(c.makeup_db / 20.0),
            slope: 1.0 - 1.0 / c.ratio.max(1.0),
        }
    }

    #[inline]
    fn process(&self, envelope: &mut f32, x: f32) -> f32 {
        let level = x.abs();
        let alpha = if level > *envelope {
            self.attack
        } else {
            self.release
        };
        *envelope = alpha * *envelope + (1.0 - alpha) * level;
        let gain = if *envelope > self.threshold && *envelope > 0.0 {
            let over_db = 20.0 * (*envelope / self.threshold).log10();
            let reduce_db = over_db * self.slope;
            10f32.powf(-reduce_db / 20.0)
        } else {
            1.0
        };
        x * (gain * self.makeup)
    }
}

/// A [`ClassicalConfig`] prepared for one sample rate: the same stages, with
/// each one's per-sample constants computed once instead of every frame.
#[derive(Clone, Debug)]
struct Chain {
    biquads: [Option<Biquad>; 2],
    compressor: Option<CompressorGains>,
    fade_samples: usize,
    /// Output gain as a linear factor.
    output_gain: f32,
}

impl Chain {
    fn new(config: &ClassicalConfig, sample_rate_hz: f32) -> Self {
        Self {
            biquads: config.biquads,
            compressor: config
                .compressor
                .as_ref()
                .map(|c| CompressorGains::new(c, sample_rate_hz)),
            fade_samples: config.boundary_fade_samples,
            output_gain: if config.output_gain_db != 0.0 {
                10f32.powf(config.output_gain_db / 20.0)
            } else {
                1.0
            },
        }
    }

    /// Run the chain over `pcm` in place.
    ///
    /// The stages are independent of one another, so each is run across a
    /// block of samples before the next begins; a sample still passes through
    /// them in the documented order.
    fn process(&self, state: &mut EnhancementState, pcm: &mut [i16], previous_was_decoded: bool) {
        if !previous_was_decoded {
            state.pending_fade = self.fade_samples;
        }
        // The fade covers the leading samples of this call, and no more of
        // them than are still pending.
        let mut to_fade = state.pending_fade.min(self.fade_samples).min(pcm.len());

        for block in pcm.chunks_mut(BLOCK) {
            let mut samples = [0f32; BLOCK];
            let samples = &mut samples[..block.len()];
            for (x, &pcm) in samples.iter_mut().zip(block.iter()) {
                *x = f32::from(pcm) / 32_768.0;
            }

            for (biquad, delay) in self.biquads.iter().zip(&mut state.biquads) {
                if let Some(biquad) = biquad {
                    for x in samples.iter_mut() {
                        *x = delay.process(biquad, *x);
                    }
                }
            }

            if let Some(compressor) = &self.compressor {
                for x in samples.iter_mut() {
                    *x = compressor.process(&mut state.envelope, *x);
                }
            }

            let fading = to_fade.min(samples.len());
            to_fade -= fading;
            for x in &mut samples[..fading] {
                let n = self.fade_samples as f32;
                let pos = (self.fade_samples - state.pending_fade) as f32;
                let w = 0.5 - 0.5 * (PI * pos / n).cos();
                *x *= w;
                state.pending_fade -= 1;
            }

            for (pcm, &x) in block.iter_mut().zip(samples.iter()) {
                let x = x * self.output_gain;
                *pcm = (x * 32_768.0).clamp(-32_768.0, 32_767.0) as i16;
            }
        }
    }
}

/// One channel's enhancement: a mode prepared for the codec's sample rate,
/// and the running state that goes with it.
#[derive(Clone, Debug, Default)]
pub(crate) struct Enhancer {
    /// `None` for [`EnhancementMode::None`].
    chain: Option<Chain>,
    state: EnhancementState,
}

impl Enhancer {
    /// Prepare `mode` at the codec's sample rate, with cold state.
    pub(crate) fn new(mode: &EnhancementMode) -> Self {
        Self {
            chain: match mode {
                EnhancementMode::None => None,
                EnhancementMode::Classical(config) => Some(Chain::new(config, SAMPLE_RATE_HZ)),
            },
            state: EnhancementState::default(),
        }
    }

    /// Return the running state to its cold start, keeping the mode.
    pub(crate) fn reset(&mut self) {
        self.state = EnhancementState::default();
    }

    /// Enhance one decoded frame in place. `previous_was_decoded` is `false`
    /// when the frame before this one was concealed, which arms the boundary
    /// fade.
    pub(crate) fn process(&mut self, pcm: &mut [i16], previous_was_decoded: bool) {
        if let Some(chain) = &self.chain {
            chain.process(&mut self.state, pcm, previous_was_decoded);
        }
    }
}

/// Apply `mode` to a buffer of decoded PCM in place.
///
/// `state` carries the chain from one call to the next; use one per channel
/// and start it from [`EnhancementState::default`]. `previous_was_decoded`
/// should be `false` when the frame before this one was concealed
/// ([`FrameDisposition::is_concealed`]) and `true` otherwise: `false` arms the
/// boundary fade over the start of this buffer.
///
/// [`EnhancementMode::None`] returns without touching `pcm` or `state`.
///
/// A [`Vocoder`](crate::vocoder::Vocoder) configured with
/// [`set_enhancement`](crate::vocoder::Vocoder::set_enhancement) does this
/// itself on every decode; call it directly only to run the chain over PCM
/// from somewhere else.
///
/// [`FrameDisposition::is_concealed`]: crate::vocoder::FrameDisposition::is_concealed
pub fn apply(
    mode: &EnhancementMode,
    state: &mut EnhancementState,
    pcm: &mut [i16],
    sample_rate_hz: f32,
    previous_was_decoded: bool,
) {
    match mode {
        EnhancementMode::None => {}
        EnhancementMode::Classical(config) => {
            Chain::new(config, sample_rate_hz).process(state, pcm, previous_was_decoded);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn classical(config: ClassicalConfig) -> EnhancementMode {
        EnhancementMode::Classical(config)
    }

    /// A chain with every stage off, to switch one on at a time.
    fn bypass() -> ClassicalConfig {
        ClassicalConfig {
            biquads: [None, None],
            compressor: None,
            boundary_fade_samples: 0,
            output_gain_db: 0.0,
        }
    }

    fn tone(hz: f32, amplitude: f32, samples: usize) -> Vec<i16> {
        (0..samples)
            .map(|i| (amplitude * (2.0 * PI * hz * i as f32 / SAMPLE_RATE_HZ).sin()) as i16)
            .collect()
    }

    fn peak(pcm: &[i16]) -> i32 {
        pcm.iter().map(|&s| i32::from(s).abs()).max().unwrap_or(0)
    }

    fn run(config: ClassicalConfig, pcm: &mut [i16], previous_was_decoded: bool) {
        let mut state = EnhancementState::default();
        apply(
            &classical(config),
            &mut state,
            pcm,
            SAMPLE_RATE_HZ,
            previous_was_decoded,
        );
    }

    #[test]
    fn none_is_pass_through() {
        let original = tone(440.0, 30_000.0, 160);
        let mut pcm = original.clone();
        let mut state = EnhancementState::default();
        apply(
            &EnhancementMode::None,
            &mut state,
            &mut pcm,
            SAMPLE_RATE_HZ,
            false,
        );
        assert_eq!(pcm, original);
    }

    #[test]
    fn a_chain_with_every_stage_off_is_pass_through() {
        let original = tone(440.0, 30_000.0, 400);
        let mut pcm = original.clone();
        run(bypass(), &mut pcm, false);
        assert_eq!(pcm, original);
    }

    /// The default chain's two filters, measured: flat in the middle of the
    /// voice band, +3 dB at the peak, and well down below the high-pass.
    #[test]
    fn default_chain_has_the_documented_response() {
        let gain_db = |hz: f32| {
            let mut pcm = tone(hz, 8_000.0, 4_000);
            run(ClassicalConfig::default(), &mut pcm, true);
            // Measure after the filters have settled.
            20.0 * (peak(&pcm[2_000..]) as f32 / 8_000.0).log10()
        };
        assert!(gain_db(1_000.0).abs() < 0.5, "1 kHz: {}", gain_db(1_000.0));
        assert!(
            (gain_db(2_500.0) - 3.0).abs() < 0.3,
            "2.5 kHz: {}",
            gain_db(2_500.0)
        );
        assert!(gain_db(60.0) < -20.0, "60 Hz: {}", gain_db(60.0));
    }

    #[test]
    fn high_pass_removes_dc() {
        let mut pcm = vec![10_000i16; 8_000];
        let config = ClassicalConfig {
            biquads: [Some(Biquad::high_pass(SAMPLE_RATE_HZ, 250.0, 0.707)), None],
            ..bypass()
        };
        run(config, &mut pcm, true);
        assert!(peak(&pcm[4_000..]) < 100, "DC survived the high-pass");
    }

    #[test]
    fn output_gain_scales_and_saturates() {
        let original = tone(500.0, 5_000.0, 160);
        let mut pcm = original.clone();
        let plus_6_db = ClassicalConfig {
            output_gain_db: 6.0,
            ..bypass()
        };
        run(plus_6_db, &mut pcm, true);
        // +6 dB is ×1.995.
        for (&out, &inp) in pcm.iter().zip(&original) {
            let expected = f32::from(inp) * 1.995;
            assert!((f32::from(out) - expected).abs() < 2.0, "{inp} -> {out}");
        }

        let mut loud = vec![20_000i16, -20_000];
        let plus_20_db = ClassicalConfig {
            output_gain_db: 20.0,
            ..bypass()
        };
        run(plus_20_db, &mut loud, true);
        assert_eq!(loud, [i16::MAX, i16::MIN]);
    }

    /// 3:1 above −20 dBFS: a level 14 dB over the threshold comes out
    /// 14 × (1 − 1/3) dB down, and one under the threshold is left alone.
    ///
    /// Measured on a constant level, which the envelope settles to exactly; on
    /// a tone it rides somewhere between the mean and the peak, depending on
    /// the time constants.
    #[test]
    fn compressor_reduces_what_is_over_the_threshold() {
        let config = ClassicalConfig {
            compressor: Some(Compressor {
                threshold_db: -20.0,
                ratio: 3.0,
                attack_ms: 5.0,
                release_ms: 50.0,
                makeup_db: 0.0,
            }),
            ..bypass()
        };
        let reduction_db = |level_dbfs: f32| {
            let level = 32_768.0 * 10f32.powf(level_dbfs / 20.0);
            let mut pcm = vec![level as i16; 8_000];
            run(config.clone(), &mut pcm, true);
            20.0 * (f32::from(pcm[7_999]) / level).log10()
        };
        assert!(reduction_db(-24.0).abs() < 0.05, "{}", reduction_db(-24.0));
        let expected = -14.0 * (1.0 - 1.0 / 3.0);
        assert!(
            (reduction_db(-6.0) - expected).abs() < 0.05,
            "{} dB, expected {expected}",
            reduction_db(-6.0)
        );
    }

    #[test]
    fn fade_runs_only_after_a_concealed_frame() {
        let config = ClassicalConfig {
            boundary_fade_samples: 40,
            ..bypass()
        };
        let mut state = EnhancementState::default();
        let mut frame = |previous_was_decoded| {
            let mut pcm = [20_000i16; 160];
            apply(
                &classical(config.clone()),
                &mut state,
                &mut pcm,
                SAMPLE_RATE_HZ,
                previous_was_decoded,
            );
            pcm
        };

        assert_eq!(frame(true), [20_000; 160], "nothing to fade in from");

        let faded = frame(false);
        assert_eq!(faded[0], 0, "the fade starts from silence");
        assert!(faded[..40].windows(2).all(|w| w[0] <= w[1]), "and rises");
        assert!((9_900..=10_100).contains(&faded[20]), "half way at half");
        assert_eq!(faded[40..], [20_000; 120], "and is over after 40 samples");

        assert_eq!(frame(true), [20_000; 160], "one frame only");
    }

    /// A fade longer than the frame carries on into the frames that follow.
    #[test]
    fn a_fade_longer_than_a_frame_continues_into_the_next() {
        let config = ClassicalConfig {
            boundary_fade_samples: 240,
            ..bypass()
        };
        let mut state = EnhancementState::default();
        let mut out = Vec::new();
        for previous_was_decoded in [false, true, true] {
            let mut pcm = [20_000i16; 160];
            apply(
                &classical(config.clone()),
                &mut state,
                &mut pcm,
                SAMPLE_RATE_HZ,
                previous_was_decoded,
            );
            out.extend(pcm);
        }
        assert!(out[..240].windows(2).all(|w| w[0] <= w[1]));
        assert!(out[159] < 20_000 && out[160] < 20_000, "still fading");
        assert_eq!(out[240..], [20_000; 240]);
    }

    /// [`Enhancer`] prepares its coefficients once; [`apply`] prepares them on
    /// every call. Both must produce the same samples, including when a
    /// buffer is not one frame long.
    #[test]
    fn prepared_and_per_call_chains_agree() {
        let config = ClassicalConfig {
            compressor: Some(Compressor {
                threshold_db: -18.0,
                ratio: 3.0,
                attack_ms: 10.0,
                release_ms: 200.0,
                makeup_db: 3.0,
            }),
            output_gain_db: 4.5,
            ..ClassicalConfig::default()
        };
        let mode = classical(config);
        let mut enhancer = Enhancer::new(&mode);
        let mut state = EnhancementState::default();
        let signal = tone(700.0, 12_000.0, 2_000);
        let mut rest = &signal[..];
        for (i, len) in [160, 160, 7, 333, 160, 1, 500]
            .into_iter()
            .cycle()
            .enumerate()
        {
            if rest.is_empty() {
                break;
            }
            let (chunk, tail) = rest.split_at(len.min(rest.len()));
            rest = tail;
            let previous_was_decoded = i % 3 != 1;
            let (mut a, mut b) = (chunk.to_vec(), chunk.to_vec());
            enhancer.process(&mut a, previous_was_decoded);
            apply(
                &mode,
                &mut state,
                &mut b,
                SAMPLE_RATE_HZ,
                previous_was_decoded,
            );
            assert_eq!(a, b, "chunk {i}");
        }

        enhancer.reset();
        let mut cold = Enhancer::new(&mode);
        let (mut a, mut b) = (signal.clone(), signal);
        enhancer.process(&mut a, true);
        cold.process(&mut b, true);
        assert_eq!(a, b, "reset did not return to the cold start");
    }
}
