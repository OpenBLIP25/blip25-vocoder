//! Cross-rate conversion — parse at rate A, requantize, pack at rate B.
//!
//! ```text
//!   A-rate frame bits
//!     → the source rate's wire module (FEC decode + dequantize)
//!     → MbeParams
//!     → the destination rate's quantizer
//!     → the destination rate's wire module (prioritize + FEC encode)
//!     → B-rate frame bits
//! ```
//!
//! Each converter holds three pieces of state: the source rate's dequantizer
//! state, which advances as input frames are consumed; the destination rate's
//! quantizer state, which advances as output frames are produced; and the
//! cross-rate predictor's (see [`super::predictor`]). The first two are
//! separate because they track different peers — the upstream radio's encoder
//! and the downstream radio's decoder — and those do not evolve together.
//!
//! ## Frame kinds
//!
//! The half-rate wire defines four pitch-index regions (§13.1 Table 14): voice
//! `[0, 119]`, erasure `[120, 123]`, silence `[124, 125]` and tone
//! `[126, 127]`. The full-rate wire has no tone or silence signalling; any
//! `b̂₀` outside `[0, 207]` makes the decoder repeat its previous frame
//! (§1.11). The converters map between the two like this:
//!
//! | Source frame | Emitted frame | Quantizer and predictor state |
//! |---|---|---|
//! | Voice | Voice at the destination rate | advance |
//! | Full-rate voice with its energy on one or two harmonics — a tone | Half-rate tone frame | do **not** advance |
//! | Half-rate tone | Full-rate voice carrying the tone as one or two voiced harmonics | advance |
//! | Half-rate silence | Full-rate voice from the §13.1 Eq. 143–145 parameters (§17 Table 21) | advance |
//! | Half-rate erasure | Full-rate invalid frame (`b̂₀ = 240`, §17) | do **not** advance |
//! | Full-rate reserved pitch | Half-rate erasure (`b̂₀ = 120`, §17) | do **not** advance |
//!
//! State holds still on an erasure because the receiver holds still too: it
//! repeats or mutes from its previous parameters (§7.7, §14.6), and a
//! quantizer that moved on without it would predict from a frame the receiver
//! never saw. It holds still on a full → half tone because a tone frame
//! carries no spectral envelope for the quantizer or the predictor to track.
//!
//! The half → full tone arm is the one place a conversion is not purely
//! parametric; see the `tone_reanalysis` module for why its magnitudes are
//! measured.
//!
//! ## Pitch at the grid edges
//!
//! The full-rate pitch grid (`b̂₀ ∈ [0, 207]`, `ω̃₀ ∈ [4π/246.5, 4π/39.5]` ≈
//! `[0.05098, 0.31819]`) and the half-rate Annex L table (120 entries,
//! `ω̃₀ ∈ [0.05105, 0.31398]`) nearly coincide but not quite: the full-rate
//! grid reaches about 0.14% below the half-rate minimum and 1.3% above its
//! maximum. A frame at a half-rate grid endpoint, converted to full rate and
//! back, can drift far enough on the first hop to fall off the half-rate grid
//! on the second. Each converter therefore snaps the source `ω̃₀` into the
//! destination grid's range before quantizing — `L` is left alone, since the
//! boundary entries share it across rates — so a boundary frame encodes to the
//! nearest endpoint instead of being rejected.
//!
//! ## Harmonic count mismatches
//!
//! Magnitudes and voicing are carried across harmonic for harmonic. Where the
//! destination grid assigns the pitch more harmonics than the source frame
//! has, the extra ones repeat the source's last magnitude and voicing; where
//! it assigns fewer, the surplus is dropped. The current frame is not
//! resampled in frequency, as US7634399 describes doing. The two rates derive
//! `L` from `ω₀` by nearly the same rule, so the grids seldom disagree.

use core::f32::consts::PI;

use crate::fullrate::dequantize::{
    band_for_harmonic, dequantize, encode_pitch as full_encode_pitch,
    pitch_decode as full_pitch_decode, quantize, vuv_band_count, DecodeError, DecoderState,
    EncodeError, PITCH_INDEX_MAX,
};
use crate::fullrate::frame::{decode_frame as decode_full, encode_frame as encode_full};
use crate::fullrate::priority::prioritize as prioritize_full;
use crate::halfrate::dequantize::{
    decode_to_params, encode_pitch as half_encode_pitch, encode_tone_frame_info, params_to_tone,
    quantize as quantize_half, Decoded, DecoderState as HalfDecoderState,
};
use crate::halfrate::frame::{
    decode_frame as decode_half, encode_frame as encode_half, AMBE_PITCH_TABLE, DIBITS_PER_FRAME,
};
use crate::mbe_params::{MbeParams, L_MAX};
use crate::rate_conversion::predictor::{blend_with, CrossRateBlend, CrossRatePredictorState};
use crate::rate_conversion::tone_reanalysis::ToneEnvelopes;

/// Lowest `ω̃₀` in the half-rate Annex L table (entry 119, `L = 56`).
fn half_rate_omega_min() -> f32 {
    AMBE_PITCH_TABLE[AMBE_PITCH_TABLE.len() - 1].omega_0
}

/// Highest `ω̃₀` in the half-rate Annex L table (entry 0, `L = 9`).
fn half_rate_omega_max() -> f32 {
    AMBE_PITCH_TABLE[0].omega_0
}

/// Lowest `ω̃₀` the full-rate quantizer can emit (`b̂₀ = 207`): `4π/246.5`.
fn full_rate_omega_min() -> f32 {
    4.0 * PI / (f32::from(PITCH_INDEX_MAX) + 39.5)
}

/// Highest `ω̃₀` the full-rate quantizer can emit (`b̂₀ = 0`): `4π/39.5`.
fn full_rate_omega_max() -> f32 {
    4.0 * PI / 39.5
}

/// Snap `params`' fundamental into `[min, max]`, leaving `L`, voicing and
/// amplitudes as they are.
fn clamp_omega(params: &mut MbeParams, min: f32, max: f32) {
    let omega_0 = params.omega_0();
    if omega_0 < min || omega_0 > max {
        params.set_omega_0(omega_0.clamp(min, max));
    }
}

/// Widen `params`' per-harmonic voicing to whole full-rate V/UV bands: a band
/// with any voiced harmonic becomes wholly voiced, and every other band stays
/// wholly unvoiced.
///
/// Full-rate `b̂₁` carries one bit per band of up to three harmonics, and
/// [`collapse_vuv`] reads each band's **first** harmonic as that band's vote.
/// Voicing that is not already uniform across a band does not survive: a flag
/// on any harmonic but its band's first is discarded.
///
/// For a voiced spectrum that loses nothing, since neighbouring harmonics
/// agree. For the Eq. 206–209 tone bridge it loses the tone: the bridge flags
/// `l₁` and `l₂` and nothing else, so whenever `l₁` is not the first harmonic
/// of its band the band votes on an unvoiced neighbour, `b̂₁` comes out zero,
/// and the receiver synthesises the tone as band noise — about 5.6 dB hotter
/// than the tone asked for, on the reference corpus.
///
/// Widening has no threshold and no constant. It restates the bridge's own
/// intent — there is a voiced component in this band — at the only resolution
/// `b̂₁` has.
///
/// [`collapse_vuv`]: crate::fullrate::dequantize::collapse_vuv
fn widen_voicing_to_bands(params: &mut MbeParams) {
    let l = params.harmonic_count();
    let bands = vuv_band_count(l);
    let voiced = params.voiced_slice_mut();
    // Indexed by band number, which starts at 1 and never exceeds `L`.
    let mut band_voiced = [false; L_MAX as usize + 1];
    for (harmonic, &flag) in (1..=l).zip(voiced.iter()) {
        band_voiced[usize::from(band_for_harmonic(harmonic, bands))] |= flag;
    }
    for (harmonic, flag) in (1..=l).zip(voiced.iter_mut()) {
        *flag = band_voiced[usize::from(band_for_harmonic(harmonic, bands))];
    }
}

/// The half-rate erasure frame the converter emits: the dibits of a frame
/// whose pitch index is `b̂₀ = 120`, the first of the erasure range `[120, 123]`
/// (§13.1 Table 14), with every other parameter zero. A receiver classifies it
/// as [`FrameKind::Erasure`](crate::halfrate::dequantize::FrameKind::Erasure).
///
/// Written out because it never changes; `erasure_frames_are_what_the_wire_layer_encodes`
/// rebuilds it through the prioritizer and FEC encoder and compares.
const HALF_RATE_ERASURE: [u8; DIBITS_PER_FRAME] = [
    2, 2, 3, 0, 2, 2, 2, 2, 1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 2, 0, 0, 0,
    2, 0, 0, 0,
];

/// The full-rate erasure frame the converter emits: the dibits of a frame
/// whose pitch index is `b̂₀ = 240`, the value BABA-A §17 names for a full-rate
/// invalid frame, with every other parameter zero. Any `b̂₀ ≥ 208` is invalid at
/// the receiver, which repeats its previous frame (§7.7).
///
/// Written out for the same reason as [`HALF_RATE_ERASURE`], and checked by
/// the same test.
const FULL_RATE_ERASURE: [u8; 72] = [
    2, 3, 1, 1, 1, 2, 2, 3, 1, 3, 0, 3, 1, 3, 3, 2, 2, 1, 0, 0, 1, 0, 3, 2, 0, 0, 1, 0, 1, 0, 0, 3,
    0, 2, 2, 2, 0, 2, 1, 2, 3, 1, 3, 2, 1, 0, 2, 2, 2, 0, 0, 2, 0, 0, 0, 2, 0, 1, 3, 0, 0, 2, 0, 0,
    2, 1, 3, 1, 0, 2, 3, 1,
];

/// Why a frame could not be converted or repeated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConvertError {
    /// The source frame could not be dequantized. The converters handle the
    /// frames that carry no voice themselves, so from them this means the
    /// reconstructed parameters were invalid; the repeaters also return it,
    /// with [`DecodeError::BadPitch`], for an erasure or tone frame.
    ///
    /// The half-rate quantizer shares this error type, so a half-rate
    /// quantizer failure other than an out-of-table pitch arrives here too.
    Decode(DecodeError),
    /// The full-rate quantizer rejected the parameters.
    Encode(EncodeError),
    /// The half-rate quantizer rejected the parameters because their
    /// fundamental lies outside the Annex L pitch table.
    HalfPitchOutOfRange,
}

impl core::fmt::Display for ConvertError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Decode(e) => write!(f, "source frame could not be dequantized: {e}"),
            Self::Encode(e) => write!(f, "parameters could not be quantized: {e}"),
            Self::HalfPitchOutOfRange => {
                f.write_str("fundamental frequency is outside the half-rate pitch table")
            }
        }
    }
}

impl std::error::Error for ConvertError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Decode(e) => Some(e),
            Self::Encode(e) => Some(e),
            Self::HalfPitchOutOfRange => None,
        }
    }
}

impl From<DecodeError> for ConvertError {
    fn from(e: DecodeError) -> Self {
        Self::Decode(e)
    }
}

impl From<EncodeError> for ConvertError {
    fn from(e: EncodeError) -> Self {
        Self::Encode(e)
    }
}

/// The cross-rate magnitude predictor and its two switches — what both
/// directions carry besides the two rates' quantizer states.
#[derive(Clone, Debug)]
struct CrossRateStage {
    state: CrossRatePredictorState,
    /// Whether [`Self::apply`] does anything at all.
    enabled: bool,
    blend: CrossRateBlend,
}

impl Default for CrossRateStage {
    fn default() -> Self {
        Self {
            state: CrossRatePredictorState::default(),
            enabled: true,
            blend: CrossRateBlend::default(),
        }
    }
}

impl CrossRateStage {
    /// Move `params` onto the destination grid and run the §4.5 blend.
    ///
    /// `target` is the `(ω̂₀, L)` the destination quantizer will commit to for
    /// these parameters. The predictor has to work on that pair, not on the
    /// source's: the quantizer snaps the pitch to its own grid and takes `L`
    /// from the snapped value. With no target — the pitch has no index at the
    /// destination — the parameters pass through untouched and the quantizer
    /// is left to report the failure, so the predictor never advances on a
    /// frame that is not emitted.
    fn apply(&mut self, params: MbeParams, target: Option<(f32, u8)>) -> MbeParams {
        match target {
            Some((omega_0, l)) if self.enabled => {
                blend_with(&params, omega_0, l, &mut self.state, self.blend)
            }
            _ => params,
        }
    }
}

// ---------------------------------------------------------------------------
// Full rate (IMBE) → half rate (AMBE+2)
// ---------------------------------------------------------------------------

/// Full-rate (144-bit IMBE) → half-rate (72-bit AMBE+2) converter.
///
/// Call [`Self::convert`] once per 20 ms frame, in order: the converter
/// carries the source dequantizer's state, the destination quantizer's and
/// the cross-rate predictor's from frame to frame.
#[derive(Clone, Debug, Default)]
pub struct FullToHalfConverter {
    decoder: DecoderState,
    encoder: HalfDecoderState,
    cross_rate: CrossRateStage,
}

impl FullToHalfConverter {
    /// A converter in its cold-start state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Convert one full-rate frame (72 dibits) to one half-rate frame
    /// (36 dibits).
    ///
    /// - A voice frame is requantized on the half-rate grid, through the
    ///   cross-rate predictor.
    /// - A voice frame that is really a tone — full rate has no tone
    ///   signalling, so a tone arrives as a voiced frame with its energy on
    ///   one or two harmonics — becomes a half-rate tone frame. The quantizer
    ///   and predictor state are left alone.
    /// - A frame with a reserved pitch (`b̂₀ ∈ [208, 255]`) becomes a
    ///   half-rate erasure, again leaving the quantizer and predictor state
    ///   alone.
    ///
    /// # Errors
    ///
    /// [`ConvertError::Decode`] if the frame dequantizes to invalid
    /// parameters, and [`ConvertError::HalfPitchOutOfRange`] or
    /// [`ConvertError::Decode`] if the half-rate quantizer rejects them.
    pub fn convert(&mut self, dibits: &[u8; 72]) -> Result<[u8; DIBITS_PER_FRAME], ConvertError> {
        let frame = decode_full(dibits);
        let mut params = match dequantize(&frame.info, &mut self.decoder) {
            Ok(params) => params,
            Err(DecodeError::BadPitch) => return Ok(HALF_RATE_ERASURE),
            Err(other) => return Err(ConvertError::Decode(other)),
        };
        // The half-rate wire has tone frames, and a tone re-encoded as a
        // voiced spectrum instead of as one loses real spectral accuracy —
        // see `params_to_tone`. Advancing the quantizer or the predictor on a
        // frame with no envelope would also poison their prediction for the
        // voice frames around it.
        if let Some((id, amplitude)) = params_to_tone(&params) {
            return Ok(encode_half(&encode_tone_frame_info(id, amplitude)));
        }
        clamp_omega(&mut params, half_rate_omega_min(), half_rate_omega_max());
        let target = half_encode_pitch(params.omega_0()).map(|b0| {
            let entry = AMBE_PITCH_TABLE[usize::from(b0)];
            (entry.omega_0, entry.l)
        });
        let params = self.cross_rate.apply(params, target);
        let u = quantize_half(&params, &mut self.encoder).map_err(|e| match e {
            DecodeError::BadPitch => ConvertError::HalfPitchOutOfRange,
            other => ConvertError::Decode(other),
        })?;
        Ok(encode_half(&u))
    }

    /// The source (full-rate) dequantizer state.
    #[must_use]
    pub fn decoder_state(&self) -> &DecoderState {
        &self.decoder
    }

    /// The destination (half-rate) quantizer state.
    #[must_use]
    pub fn encoder_state(&self) -> &HalfDecoderState {
        &self.encoder
    }

    /// The cross-rate predictor state.
    #[must_use]
    pub fn predictor_state(&self) -> &CrossRatePredictorState {
        &self.cross_rate.state
    }

    /// Switch the cross-rate predictor stage on or off. On by default.
    ///
    /// Switched off, voice parameters go from the source dequantizer to the
    /// destination quantizer directly: the predictor does not run and its
    /// state does not advance. That skips more than the mix — the stage is
    /// also what moves the parameters onto the destination grid's `(ω̂₀, L)`
    /// and fills harmonics the source does not have — so this is for A/B
    /// measurement against an unpredicted baseline, not for production use.
    /// To keep the stage and change only how it mixes, use
    /// [`Self::set_cross_rate_blend`].
    ///
    /// Frames that bypass the stage anyway (erasures, and tones in this
    /// direction) are unaffected.
    pub fn set_predictor_enabled(&mut self, enabled: bool) {
        self.cross_rate.enabled = enabled;
    }

    /// Select how the cross-rate predictor mixes the previous frame into the
    /// current one.
    ///
    /// The default, [`CrossRateBlend::default`], mixes nothing in; the stage
    /// still moves the parameters onto the destination grid and advances its
    /// state. The other modes exist for A/B measurement; see
    /// `conformance/roundtrip/examples/cross_rate_stability.rs`.
    pub fn set_cross_rate_blend(&mut self, blend: CrossRateBlend) {
        self.cross_rate.blend = blend;
    }

    /// The mix mode currently selected.
    #[must_use]
    pub fn cross_rate_blend(&self) -> CrossRateBlend {
        self.cross_rate.blend
    }
}

// ---------------------------------------------------------------------------
// Half rate (AMBE+2) → full rate (IMBE)
// ---------------------------------------------------------------------------

/// Half-rate (72-bit AMBE+2) → full-rate (144-bit IMBE) converter.
///
/// Call [`Self::convert`] once per 20 ms frame, in order: the converter
/// carries the source dequantizer's state, the destination quantizer's and
/// the cross-rate predictor's from frame to frame.
#[derive(Clone, Debug, Default)]
pub struct HalfToFullConverter {
    decoder: HalfDecoderState,
    encoder: DecoderState,
    cross_rate: CrossRateStage,
    /// Measured magnitude envelopes of the last few tones converted. A cache
    /// and nothing more: measuring again would give the same output.
    tone_envelopes: ToneEnvelopes,
}

impl HalfToFullConverter {
    /// A converter in its cold-start state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Convert one half-rate frame (36 dibits) to one full-rate frame
    /// (72 dibits).
    ///
    /// - A voice frame is requantized on the full-rate grid, through the
    ///   cross-rate predictor.
    /// - A tone frame becomes a full-rate voice frame, also through the
    ///   predictor, so its state stays coherent across voice/tone
    ///   transitions. The frame keeps the `ω̃₀`, `L`, voicing and level of the
    ///   Eq. 206–209 tone parameters, but its magnitudes around the tone are
    ///   measured, not taken from Eq. 209: those are exactly zero off the
    ///   tone's own harmonics, which the full-rate log-magnitude quantizer
    ///   cannot represent. See the `tone_reanalysis` module.
    /// - A silence frame becomes a full-rate voice frame: its §13.1
    ///   Eq. 143–145 parameters are quantized like any voice frame (§17
    ///   Table 21).
    /// - An erasure frame, or one that cannot be dequantized, becomes a
    ///   full-rate invalid frame (`b̂₀ = 240`, §17). The quantizer and
    ///   predictor state are left alone.
    ///
    /// # Errors
    ///
    /// [`ConvertError::Encode`] if the full-rate quantizer rejects the
    /// parameters.
    pub fn convert(&mut self, dibits: &[u8; DIBITS_PER_FRAME]) -> Result<[u8; 72], ConvertError> {
        let frame = decode_half(dibits);
        let (mut params, is_tone) = match decode_to_params(&frame.info, &mut self.decoder) {
            Ok(Decoded::Voice(params) | Decoded::Silence(params)) => (params, false),
            Ok(Decoded::Tone { fields, params }) => (
                self.tone_envelopes
                    .substitute_magnitudes(fields.id, &params)
                    .unwrap_or(params),
                true,
            ),
            Ok(Decoded::Erasure) | Err(_) => return Ok(FULL_RATE_ERASURE),
        };
        clamp_omega(&mut params, full_rate_omega_min(), full_rate_omega_max());
        let target = full_encode_pitch(params.omega_0())
            .and_then(full_pitch_decode)
            .map(|pitch| (pitch.omega_0, pitch.l));
        let mut params = self.cross_rate.apply(params, target);
        // Only now is the band count known: it follows from the `L` the stage
        // above committed to.
        if is_tone {
            widen_voicing_to_bands(&mut params);
        }
        let b = quantize(&params, &mut self.encoder)?;
        Ok(encode_full(&prioritize_full(&b, params.harmonic_count())))
    }

    /// The source (half-rate) dequantizer state.
    #[must_use]
    pub fn decoder_state(&self) -> &HalfDecoderState {
        &self.decoder
    }

    /// The destination (full-rate) quantizer state.
    #[must_use]
    pub fn encoder_state(&self) -> &DecoderState {
        &self.encoder
    }

    /// The cross-rate predictor state.
    #[must_use]
    pub fn predictor_state(&self) -> &CrossRatePredictorState {
        &self.cross_rate.state
    }

    /// Switch the cross-rate predictor stage on or off. On by default.
    ///
    /// As [`FullToHalfConverter::set_predictor_enabled`], except that in this
    /// direction tone frames go through the stage too, so switching it off
    /// changes them as well as voice.
    pub fn set_predictor_enabled(&mut self, enabled: bool) {
        self.cross_rate.enabled = enabled;
    }

    /// Select how the cross-rate predictor mixes the previous frame into the
    /// current one. See [`FullToHalfConverter::set_cross_rate_blend`].
    pub fn set_cross_rate_blend(&mut self, blend: CrossRateBlend) {
        self.cross_rate.blend = blend;
    }

    /// The mix mode currently selected.
    #[must_use]
    pub fn cross_rate_blend(&self) -> CrossRateBlend {
        self.cross_rate.blend
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fullrate::priority::{L_MIN as FULL_L_MIN, PARAM_MAX};
    use crate::halfrate::dequantize::{classify_frame, dequantize as dequantize_half, FrameKind};
    use crate::halfrate::priority::{prioritize as prioritize_half, PARAM_COUNT};

    /// Build a valid voice MbeParams that lies inside both pitch tables.
    fn sample_params(omega_0: f32) -> MbeParams {
        let l = MbeParams::harmonic_count_for(omega_0);
        let voiced: Vec<bool> = (1..=l).map(|h| h <= l / 2).collect();
        let amps: Vec<f32> = (1..=l)
            .map(|h| 100.0 * (-(h as f32) * 0.05).exp())
            .collect();
        MbeParams::new(omega_0, l, &voiced, &amps).unwrap()
    }

    fn imbe_dibits_from(params: &MbeParams, state: &mut DecoderState) -> [u8; 72] {
        let l = params.harmonic_count();
        let b = quantize(params, state).expect("quantize imbe");
        let u = prioritize_full(&b, l);
        encode_full(&u)
    }

    fn ambe_plus2_dibits_from(
        params: &MbeParams,
        state: &mut HalfDecoderState,
    ) -> [u8; DIBITS_PER_FRAME] {
        let u = quantize_half(params, state).expect("quantize ambe_plus2");
        encode_half(&u)
    }

    /// A voice frame converts to a voice frame at the other rate with its
    /// pitch on the nearest point of that rate's grid and its level intact.
    #[test]
    fn voice_converts_to_voice_at_the_same_pitch_and_level() {
        let level = |p: &MbeParams| {
            let energy: f32 = p.amplitudes_slice().iter().map(|m| m * m).sum();
            10.0 * energy.log10()
        };
        for omega_0 in [0.08f32, 0.12, 0.18, 0.20, 0.26] {
            let params = sample_params(omega_0);

            let mut source = DecoderState::new();
            let mut sink = HalfDecoderState::new();
            let mut conv = FullToHalfConverter::new();
            let mut got = None;
            // A few frames, so both quantizers' predictors have settled.
            for _ in 0..6 {
                let out = conv
                    .convert(&imbe_dibits_from(&params, &mut source))
                    .expect("full → half");
                let info = decode_half(&out).info;
                assert_eq!(classify_frame(&info), FrameKind::Voice, "ω₀ = {omega_0}");
                got = Some(dequantize_half(&info, &mut sink).expect("half-rate decode"));
            }
            let got = got.expect("converted six frames");
            let drift = (got.omega_0() - omega_0).abs() / omega_0;
            assert!(
                drift < 0.02,
                "full → half at ω₀ = {omega_0}: pitch moved {drift}"
            );
            let change = level(&got) - level(&params);
            assert!(
                change.abs() < 3.0,
                "full → half at ω₀ = {omega_0}: {change} dB"
            );

            let mut source = HalfDecoderState::new();
            let mut sink = DecoderState::new();
            let mut conv = HalfToFullConverter::new();
            let mut got = None;
            for _ in 0..6 {
                let out = conv
                    .convert(&ambe_plus2_dibits_from(&params, &mut source))
                    .expect("half → full");
                got =
                    Some(dequantize(&decode_full(&out).info, &mut sink).expect("full-rate decode"));
            }
            let got = got.expect("converted six frames");
            let drift = (got.omega_0() - omega_0).abs() / omega_0;
            assert!(
                drift < 0.02,
                "half → full at ω₀ = {omega_0}: pitch moved {drift}"
            );
            let change = level(&got) - level(&params);
            assert!(
                change.abs() < 3.0,
                "half → full at ω₀ = {omega_0}: {change} dB"
            );
        }
    }

    #[test]
    fn cross_rate_round_trip_preserves_pitch_within_quantizer_grid() {
        let mut src_state = DecoderState::new();
        let mut a_to_b = FullToHalfConverter::new();
        let mut b_to_a = HalfToFullConverter::new();
        let mut sink_state = DecoderState::new();

        let params = sample_params(0.20);

        let mut last_omega = 0f32;
        for _ in 0..6 {
            let a = imbe_dibits_from(&params, &mut src_state);
            let b = a_to_b.convert(&a).expect("A→B");
            let a2 = b_to_a.convert(&b).expect("B→A");

            let frame = decode_full(&a2);
            let back = dequantize(&frame.info, &mut sink_state).expect("decode");
            last_omega = back.omega_0();
        }

        let rel = (last_omega - params.omega_0()).abs() / params.omega_0();
        assert!(rel < 0.05, "ω₀ drift {rel:.4} exceeds 5%");
    }

    #[test]
    fn half_grid_minimum_round_trips_without_rejection() {
        // Boundary case: a half-rate frame at the Annex L minimum
        // (b̂₀=119, ω₀=0.051051, L=56) comes back from full-rate as
        // b̂₀=207 → ω₀=0.050979, just below the half-rate grid minimum.
        // Without the boundary clamp FullToHalfConverter rejects it
        // with HalfPitchOutOfRange; the clamp snaps ω₀ to the
        // half-rate grid edge before quantizing.
        let mut src_state = HalfDecoderState::new();
        let l = 56u8;
        let voiced: Vec<bool> = (1..=l).map(|h| h <= l / 2).collect();
        let amps: Vec<f32> = (1..=l)
            .map(|h| 100.0 * (-(h as f32) * 0.05).exp())
            .collect();
        let params = MbeParams::new(half_rate_omega_min(), l, &voiced, &amps).unwrap();

        let mut a_to_b = HalfToFullConverter::new();
        let mut b_to_a = FullToHalfConverter::new();
        for _ in 0..4 {
            let a = ambe_plus2_dibits_from(&params, &mut src_state);
            let b = a_to_b.convert(&a).expect("half → full");
            let _ = b_to_a.convert(&b).expect("full → half (was failing)");
        }
    }

    #[test]
    fn full_grid_maximum_round_trips_without_rejection() {
        // Symmetric: full-rate b̂₀=0 → ω₀=0.318194 is above the
        // half-rate grid maximum (0.313977). FullToHalfConverter
        // should clamp down to the half-rate max rather than reject.
        let mut src_state = DecoderState::new();
        let params = MbeParams::silence(); // ω₀ = 4π/39.5 = full-rate max
        let mut conv = FullToHalfConverter::new();
        for _ in 0..4 {
            let a = imbe_dibits_from(&params, &mut src_state);
            let _ = conv.convert(&a).expect("full → half at grid top");
        }
    }

    #[test]
    fn clamp_moves_only_an_out_of_range_pitch() {
        let original = sample_params(0.20);
        let mut inside = original.clone();
        clamp_omega(&mut inside, 0.1, 0.3);
        assert_eq!(inside, original);

        for (omega_0, snapped) in [(0.10, 0.15), (0.30, 0.25)] {
            let original = sample_params(omega_0);
            let mut outside = original.clone();
            clamp_omega(&mut outside, 0.15, 0.25);
            assert_eq!(outside.omega_0(), snapped);
            // Nothing but the pitch moves.
            assert_eq!(outside.harmonic_count(), original.harmonic_count());
            assert_eq!(outside.voiced_slice(), original.voiced_slice());
            assert_eq!(outside.amplitudes_slice(), original.amplitudes_slice());
        }
    }

    /// Widening against its definition, band by band, for every `L` and a
    /// spread of voicing patterns.
    #[test]
    fn widening_voices_exactly_the_bands_that_hold_a_voiced_harmonic() {
        let mut seed = 0x2545_F491u32;
        for l in crate::mbe_params::L_MIN..=L_MAX {
            let bands = vuv_band_count(l);
            for pattern in 0..40 {
                let voiced: Vec<bool> = (0..l)
                    .map(|h| match pattern {
                        0 => false,
                        1 => true,
                        // One harmonic alone, as the tone bridge leaves it.
                        2..=10 => u32::from(h) == (pattern * 7) % u32::from(l),
                        _ => {
                            seed ^= seed << 13;
                            seed ^= seed >> 17;
                            seed ^= seed << 5;
                            seed % 5 == 0
                        }
                    })
                    .collect();
                let amps = vec![1.0f32; usize::from(l)];
                let mut params = MbeParams::new(0.1, l, &voiced, &amps).expect("params");
                widen_voicing_to_bands(&mut params);
                for band in 1..=bands {
                    let members = || (1..=l).filter(|&h| band_for_harmonic(h, bands) == band);
                    let any_voiced = members().any(|h| voiced[usize::from(h) - 1]);
                    for h in members() {
                        assert_eq!(params.voiced(h), any_voiced, "L = {l}, band {band}");
                    }
                }
                assert_eq!(params.amplitudes_slice(), &amps[..]);
            }
        }
    }

    // ---- Tone / silence / erasure handling -----------------------------

    /// Build a half-rate tone frame's 36 dibits for tone ID 5 (first
    /// valid Annex T entry, 156.25 Hz with l₁=l₂=1). Tone frames use
    /// a different bit layout from voice (§2.10.1 Table 20), so we
    /// set the signature bits directly rather than going through the
    /// voice-path prioritizer.
    fn ambe_plus2_tone_input() -> [u8; DIBITS_PER_FRAME] {
        // Signature: û₀(11..6) = 0x3F, û₃(3..0) = 0.
        // Tone ID copy 4 in û₃(12..5) = 5 (the primary ID the
        // parser reads).
        let mut u = [0u16; 4];
        u[0] = 0x3F << 6; // signature
        u[3] = 5u16 << 5; // tone ID = 5 in copy 4 position
        encode_half(&u)
    }

    /// The two erasure frames are written out as constants; this is where
    /// they come from.
    #[test]
    fn erasure_frames_are_what_the_wire_layer_encodes() {
        let mut b = [0u16; PARAM_COUNT];
        b[0] = 120;
        assert_eq!(HALF_RATE_ERASURE, encode_half(&prioritize_half(&b)));

        let mut b = [0u16; PARAM_MAX];
        b[0] = 240; // BABA-A §17: the full-rate invalid frame's b̂₀
                    // At the smallest L only the pitch and voicing fields have positions,
                    // which is all an erasure needs: the decoder rejects on pitch.
        assert_eq!(
            FULL_RATE_ERASURE,
            encode_full(&prioritize_full(&b, FULL_L_MIN))
        );
    }

    #[test]
    fn half_rate_erasure_classifies_as_an_erasure() {
        // A receiver must not take the converter's erasure for voice.
        let frame = decode_half(&HALF_RATE_ERASURE);
        assert_eq!(classify_frame(&frame.info), FrameKind::Erasure);
    }

    #[test]
    fn full_rate_erasure_decodes_to_a_reserved_pitch() {
        // A reserved `b̂₀` is what the full-rate dequantizer rejects as
        // BadPitch — the §1.11 frame-repeat trigger at the receiver.
        let frame = decode_full(&FULL_RATE_ERASURE);
        let mut state = DecoderState::new();
        match dequantize(&frame.info, &mut state) {
            Err(DecodeError::BadPitch) => {}
            other => panic!("expected BadPitch, got {other:?}"),
        }
    }

    #[test]
    fn full_to_half_emits_erasure_on_reserved_pitch() {
        // Full-rate input signaling a reserved b̂₀ → half-rate output must
        // classify as Erasure at the receiver (not Voice, which would
        // play garbage, or Tone, which would mis-interpret the frame).
        let mut conv = FullToHalfConverter::new();
        let input = FULL_RATE_ERASURE;
        let out = conv.convert(&input).expect("convert");
        let frame = decode_half(&out);
        assert_eq!(classify_frame(&frame.info), FrameKind::Erasure);
    }

    #[test]
    fn half_to_full_emits_erasure_on_erasure_input() {
        // Half-rate erasure input → full-rate invalid frame that
        // triggers frame repeat at the receiver. BABA-A §17 names the
        // exact value: b̃₀ = 240.
        let mut conv = HalfToFullConverter::new();
        let input = HALF_RATE_ERASURE;
        let out = conv.convert(&input).expect("convert");
        let frame = decode_full(&out);
        let b = crate::fullrate::priority::deprioritize(&frame.info, FULL_L_MIN);
        assert_eq!(b[0], 240, "§17: full-rate invalid frame carries b̃₀ = 240");
        let mut sink = DecoderState::new();
        match dequantize(&frame.info, &mut sink) {
            Err(DecodeError::BadPitch) => {}
            other => panic!("expected BadPitch on re-decode, got {other:?}"),
        }
    }

    /// BABA-A §17 Table 21: a half-rate silence frame becomes a full-rate
    /// **voice** frame — its §13.1 Eq. 143–145 parameters (`ω̃₀ = 2π/32`,
    /// `L̃ = 14`, all unvoiced) quantized like any voice frame — not an
    /// invalid frame.
    #[test]
    fn half_to_full_converts_silence_to_voice() {
        use crate::halfrate::frame::encode_frame as encode_half_frame;
        let mut b = [0u16; PARAM_COUNT];
        b[0] = 124; // silence (§13.1 Table 14)
        b[2] = 16;
        let input = encode_half_frame(&prioritize_half(&b));
        let mut conv = HalfToFullConverter::new();
        let out = conv.convert(&input).expect("convert");
        let frame = decode_full(&out);
        let mut sink = DecoderState::new();
        let p = dequantize(&frame.info, &mut sink).expect("silence must arrive as voice");
        // Nearest full-rate grid point to 2π/32 (Eq. 45–47).
        let omega = 2.0 * PI / 32.0;
        assert!(
            (p.omega_0() - omega).abs() < 0.002,
            "ω̃₀ = {} should sit on the full-rate grid next to 2π/32",
            p.omega_0()
        );
        for l_h in 1..=p.harmonic_count() {
            assert!(!p.voiced(l_h), "l={l_h}: silence is all unvoiced");
        }
    }

    /// A half-rate frame with pitch index `b0`, gain index `b2` and every other
    /// parameter zero, as wire dibits.
    fn half_frame(b0: u16, b2: u16) -> [u8; DIBITS_PER_FRAME] {
        let mut b = [0u16; PARAM_COUNT];
        b[0] = b0;
        b[2] = b2;
        encode_half(&prioritize_half(&b))
    }

    /// BABA-A §17 Table 21 over a stream rather than one frame: voice, silence
    /// and erasure frames interleaved through one converter.
    ///
    /// - An erasure emits exactly the full-rate invalid frame and moves no
    ///   state, so the voice around it converts exactly as it does without it.
    /// - A silence frame emits a full-rate voice frame, all unvoiced, that a
    ///   receiver following the whole output stream accepts in sequence.
    #[test]
    fn half_to_full_stream_follows_table_21() {
        let voice = [half_frame(20, 12), half_frame(45, 18), half_frame(80, 9)];
        let erasure = half_frame(121, 0);
        let silence = half_frame(125, 16);

        let mut plain = HalfToFullConverter::new();
        let want: Vec<[u8; 72]> = voice
            .iter()
            .map(|f| plain.convert(f).expect("voice"))
            .collect();

        let mut conv = HalfToFullConverter::new();
        let mut got = Vec::new();
        for (i, f) in voice.iter().enumerate() {
            got.push(conv.convert(f).expect("voice"));
            assert_eq!(
                conv.convert(&erasure).expect("erasure"),
                FULL_RATE_ERASURE,
                "erasure after voice frame {i}"
            );
        }
        assert_eq!(got, want, "an erasure moved converter state");

        // A receiver decoding the output in order: voice, silence, voice.
        let mut conv = HalfToFullConverter::new();
        let mut rx = DecoderState::new();
        for (i, f) in [&voice[0], &silence, &voice[1]].into_iter().enumerate() {
            let out = conv.convert(f).expect("convert");
            let p = dequantize(&decode_full(&out).info, &mut rx)
                .unwrap_or_else(|e| panic!("frame {i} not voice at full rate: {e:?}"));
            if i == 1 {
                assert!(
                    (1..=p.harmonic_count()).all(|l| !p.voiced(l)),
                    "silence must arrive all unvoiced"
                );
            }
        }
    }

    /// Speech must never be mistaken for a tone. The detector keys on energy
    /// concentration, and a voiced frame spreads energy across many harmonics;
    /// this pins that a broad spectrum stays voice.
    #[test]
    fn full_to_half_does_not_mistake_voice_for_a_tone() {
        let mut enc = DecoderState::new();
        let mut conv = FullToHalfConverter::new();
        for seed in 0..24u32 {
            // A decaying harmonic series — energy in every harmonic, which is
            // what a tone never has.
            let omega_0 = 0.18 + (seed as f32) * 0.002;
            let l = MbeParams::harmonic_count_for(omega_0);
            let voiced: Vec<bool> = (1..=l).map(|h| h % 3 != 0).collect();
            let amps: Vec<f32> = (1..=l)
                .map(|h| 2000.0 * (-(h as f32) * 0.08).exp() + 40.0)
                .collect();
            let params = MbeParams::new(omega_0, l, &voiced, &amps).expect("params");
            let Ok(b) = quantize(&params, &mut enc) else {
                continue;
            };
            let full = encode_full(&prioritize_full(&b, l));
            let out = conv.convert(&full).expect("convert");
            assert_ne!(
                classify_frame(&decode_half(&out).info),
                FrameKind::Tone,
                "seed {seed}: a broad voiced spectrum was classified as a tone"
            );
        }
    }

    #[test]
    fn half_to_full_encodes_tone_as_voice() {
        // Tone ID 1 → full-rate voice frame. The far-side receiver
        // will synthesize it as a 1-2-harmonic voiced sinusoid (not
        // exact to the reference's tone generator, but audible and continuous
        // rather than a dropout).
        let mut conv = HalfToFullConverter::new();
        let input = ambe_plus2_tone_input();
        let out = conv.convert(&input).expect("convert tone");
        let frame = decode_full(&out);
        let mut sink = DecoderState::new();
        let params = dequantize(&frame.info, &mut sink).expect("tone → voice");
        assert!(
            params.harmonic_count() >= 9,
            "tone yielded L={}",
            params.harmonic_count()
        );
    }

    /// A bridged tone has to come out at the level it asked for.
    ///
    /// Eq. 206–209 puts the tone's whole energy on `l₁`/`l₂` and leaves every
    /// other `M̃_l` at exactly zero. The full-rate quantiser works in `log₂ M̃`,
    /// where a zero is `−∞`, and one `−∞` in a DCT block drags the whole block
    /// with it: the transmitted gain lands on Annex E index 0 and the tone comes
    /// out tens of dB down — a DTMF digit converted half → full is inaudible.
    ///
    /// Measured against the Eq. 209 amplitude the tone frame itself carries,
    /// read back through the full-rate dequantizer, i.e. what a receiver would
    /// synthesize. Nothing here is derived from the substitution: the target is
    /// [`tone_to_mbe_params`]'s own output and the measurement is a round trip
    /// through the wire.
    #[test]
    fn half_to_full_tone_reaches_the_level_it_asked_for() {
        use crate::halfrate::dequantize::tone_to_mbe_params;
        use crate::halfrate::frame::ANNEX_T;

        let peak = |p: &MbeParams| {
            p.amplitudes_slice()
                .iter()
                .copied()
                .fold(0f32, |acc, m| if m > acc { m } else { acc })
        };

        let mut checked = 0usize;
        let mut skipped = 0usize;
        for id in 0..=254u8 {
            let Some(row) = ANNEX_T[usize::from(id)] else {
                continue;
            };
            for amplitude in [70u8, 127] {
                let Some(asked) = tone_to_mbe_params(id, amplitude) else {
                    continue;
                };
                // Eq. 207's L̃ and the full-rate grid's L(ω̃₀) do not agree
                // everywhere, and where the tone's own harmonic falls past the
                // full-rate L the component is dropped outright — a separate
                // defect of the bridge's grid, with a separate fix, and not a
                // level question. Six of 308 (I_D, A_D) pairs are affected.
                let l_full = MbeParams::harmonic_count_for(asked.omega_0());
                if row.l1 > l_full || row.l2 > l_full {
                    skipped += 1;
                    continue;
                }
                let input = encode_half(&encode_tone_frame_info(id, amplitude));
                assert_eq!(
                    classify_frame(&decode_half(&input).info),
                    FrameKind::Tone,
                    "tone {id}: the test input is not a tone frame"
                );
                let want = peak(&asked);

                let mut conv = HalfToFullConverter::new();
                let mut sink = DecoderState::new();
                let mut got = 0f32;
                // Four frames: the full-rate quantizer's magnitude predictor
                // needs a frame or two to settle, and a real tone runs for many.
                for _ in 0..4 {
                    let out = conv.convert(&input).expect("half → full on a tone");
                    let back =
                        dequantize(&decode_full(&out).info, &mut sink).expect("full-rate decode");
                    got = peak(&back);
                }
                let db = 20.0 * (got / want).log10();
                // Eq. 206–209's bare two-harmonic spectrum lands 38–41 dB down
                // here; a measured envelope's worst case over the whole table is
                // −15.7 dB. The bound separates those two populations and does
                // not sit at either.
                // Bounded on BOTH sides. The lower bound is what catches the
                // silent-tone fault; the upper one matters because the fix
                // traded "inaudible" for "sometimes too loud", and a one-sided
                // check cannot see that — on the reference corpus the envelope
                // overshoots by up to +27 dB on a frequency sweep. Over this
                // table the measured spread is −15.38 … +1.55 dB (302 pairs,
                // median −0.26, p95 +0.50), so +6 leaves ~4.5 dB of headroom
                // while still catching a gross overshoot.
                assert!(
                    db < 6.0,
                    "tone {id} at A_D {amplitude}: the converted full-rate frame peaks \
                     {db:.1} dB ABOVE the Eq. 209 amplitude it carries ({got} vs {want}) — \
                     the envelope is overshooting"
                );
                assert!(
                    db > -22.0,
                    "tone {id} at A_D {amplitude}: the converted full-rate frame peaks \
                     {db:.1} dB below the Eq. 209 amplitude it carries ({got} vs {want}) — \
                     the tone is effectively silent"
                );
                checked += 1;
            }
        }
        assert_eq!(
            (checked, skipped),
            (302, 6),
            "the Annex T sweep changed shape; the level bound was set against 302 cases"
        );
    }

    /// Every Annex T tone the bridge can carry must reach the wire with the
    /// band holding its strongest harmonic marked **voiced**.
    ///
    /// `b̂₁` is read raw off the emitted frame, never through
    /// [`expand_vuv`](crate::fullrate::dequantize::expand_vuv): that function
    /// rebuilds band-uniform per-harmonic flags whatever the wire said, so a
    /// check that reads voicing back through it cannot tell a voiced band from
    /// an unvoiced one and would pass with the widening deleted.
    ///
    /// The expected band is derived from the emitted frame's own magnitudes —
    /// which harmonic carries the tone — and not from the voicing under test.
    #[test]
    fn half_to_full_tone_voices_the_band_carrying_it() {
        use crate::fullrate::priority::deprioritize as deprioritize_full;
        use crate::halfrate::dequantize::tone_to_mbe_params;
        use crate::halfrate::frame::ANNEX_T;

        let mut checked = 0usize;
        let mut skipped = 0usize;
        let mut unvoiced = Vec::new();
        let mut wrong_band = Vec::new();
        for id in 0..=254u8 {
            let Some(row) = ANNEX_T[usize::from(id)] else {
                continue;
            };
            // Where Eq. 207's L̃ and the full-rate grid's L(ω̃₀) disagree the
            // tone's own harmonic falls past the destination L and the
            // component is dropped outright — a separate defect of the
            // bridge's grid with a separate fix. There is then no voiced
            // harmonic to widen and nothing here to assert.
            let Some(asked) = tone_to_mbe_params(id, 110) else {
                continue;
            };
            let l_full = MbeParams::harmonic_count_for(asked.omega_0());
            if row.l1 > l_full || row.l2 > l_full {
                skipped += 1;
                continue;
            }
            let input = encode_half(&encode_tone_frame_info(id, 110));
            let mut conv = HalfToFullConverter::new();
            let mut sink = DecoderState::new();
            // A run, because the frame the converter settles into is the one a
            // held tone actually transmits.
            let mut last = None;
            for _ in 0..4 {
                let out = conv.convert(&input).expect("half → full on a tone");
                let u = decode_full(&out).info;
                let params = dequantize(&u, &mut sink).expect("full-rate decode");
                last = Some((u, params));
            }
            let (u, params) = last.expect("four frames converted");
            let entry = full_pitch_decode(((u[0] >> 4) & 0xFF) as u8).expect("voice-range b̂₀");
            let b = deprioritize_full(&u, entry.l);
            let b1 = b[1];
            let k = vuv_band_count(entry.l);

            // Where the tone landed, from the magnitudes alone.
            let amps = params.amplitudes_slice();
            let (peak_idx, _) = amps[..usize::from(entry.l)]
                .iter()
                .enumerate()
                .max_by(|a, c| a.1.partial_cmp(c.1).expect("finite"))
                .expect("L >= 9");
            let peak_band = band_for_harmonic(peak_idx as u8 + 1, k);

            if b1 == 0 {
                unvoiced.push((id, row.l1, row.l2));
            } else if entry.l == asked.harmonic_count() && b1 & (1u16 << (k - peak_band)) == 0 {
                // Only where the destination grid kept the bridge's L. Where it
                // did not, the envelope was measured on one harmonic grid and
                // is being carried index-wise onto another, so the strongest
                // harmonic can land anywhere — a separate defect, and not the
                // one this test guards.
                wrong_band.push((id, peak_idx + 1, peak_band, b1));
            }
            checked += 1;
        }
        assert_eq!(
            (checked, skipped),
            (151, 3),
            "the Annex T sweep changed shape"
        );
        assert!(
            unvoiced.is_empty(),
            "{} of {checked} Annex T tones convert to a fully unvoiced full-rate frame \
             (b̂₁ = 0), so the receiver synthesises them as band noise: {:?}...",
            unvoiced.len(),
            &unvoiced[..unvoiced.len().min(8)]
        );
        assert!(
            wrong_band.is_empty(),
            "{} of {checked} Annex T tones voice a band that does not hold the tone's own \
             strongest harmonic (id, peak harmonic, its band, b̂₁): {:?}...",
            wrong_band.len(),
            &wrong_band[..wrong_band.len().min(8)]
        );
    }

    /// The audible consequence, measured on decoded audio: a converted tone
    /// must come out at the level the half-rate decoder gives the same tone
    /// frame, in **both** directions.
    ///
    /// A parameter-domain check cannot see this. The Eq. 209 amplitude survives
    /// conversion to within a fraction of a dB either way, yet a frame whose
    /// `b̂₁` collapsed to zero is synthesised as band noise instead of as a
    /// sinusoid and lands several dB hot — so the fault is only visible after
    /// synthesis, and only to a two-sided bound.
    #[test]
    fn half_to_full_tone_decodes_at_the_level_the_half_rate_decoder_gives_it() {
        use crate::halfrate::dequantize::tone_to_mbe_params;
        use crate::halfrate::frame::ANNEX_T;
        use crate::vocoder::{Rate, Vocoder};

        let level_db = |pcm: &[i16]| {
            let n = pcm.len().max(1) as f64;
            let e: f64 = pcm.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
            10.0 * ((e / n) / (32768.0 * 32768.0) + 1e-14).log10()
        };

        let mut worst_hot = (f64::NEG_INFINITY, 0u8);
        let mut worst_quiet = (f64::INFINITY, 0u8);
        let mut checked = 0usize;
        let mut skipped = 0usize;
        for id in 0..=254u8 {
            let Some(row) = ANNEX_T[usize::from(id)] else {
                continue;
            };
            // Same exclusion as `half_to_full_tone_voices_the_band_carrying_it`:
            // where the tone's harmonic falls past the destination L the
            // component is dropped and the frame is tens of dB down for a
            // reason this test is not the guard for.
            let Some(asked) = tone_to_mbe_params(id, 110) else {
                continue;
            };
            let l_full = MbeParams::harmonic_count_for(asked.omega_0());
            if row.l1 > l_full || row.l2 > l_full {
                skipped += 1;
                continue;
            }
            let input = encode_half(&encode_tone_frame_info(id, 110));
            let packed_half: [u8; 9] = pack_dibits(&input);
            let mut half_rx = Vocoder::new(Rate::HalfRate3600x2450);
            let mut conv = HalfToFullConverter::new();
            let mut full_rx = Vocoder::new(Rate::FullRate7200x4400);
            let (mut a, mut b) = (f64::NAN, f64::NAN);
            // Six frames: both decoders interpolate, and a real tone is held.
            for _ in 0..6 {
                let half_pcm = half_rx.decode_bits(&packed_half).expect("half-rate decode");
                let full = conv.convert(&input).expect("half → full on a tone");
                let full_pcm = full_rx
                    .decode_bits(&pack_dibits::<72, 18>(&full))
                    .expect("full-rate decode");
                a = level_db(&half_pcm);
                b = level_db(&full_pcm);
            }
            // The silence sentinel decodes to digital silence on both sides;
            // a ratio of two floors says nothing.
            if a < -80.0 {
                continue;
            }
            let d = b - a;
            if d > worst_hot.0 {
                worst_hot = (d, id);
            }
            if d < worst_quiet.0 {
                worst_quiet = (d, id);
            }
            checked += 1;
        }
        assert_eq!(
            (checked, skipped),
            (151, 3),
            "the Annex T sweep changed shape; the level bounds were set against 151 tones"
        );
        // Measured over these 151 tones the spread is −11.36 … +1.93 dB with
        // the band widening in place and −14.65 … +10.65 dB without it: the
        // tones whose band vote lands on an unvoiced neighbour go out fully
        // unvoiced, are synthesised as band noise, and read hot. Both bounds
        // sit between the two populations and at neither.
        assert!(
            worst_hot.0 < 5.0,
            "tone {} converts {:.2} dB HOTTER than the half-rate decoder renders the same \
             tone frame — the frame is going out unvoiced and being synthesised as noise",
            worst_hot.1,
            worst_hot.0
        );
        assert!(
            worst_quiet.0 > -13.0,
            "tone {} converts {:.2} dB quieter than the half-rate decoder renders the same \
             tone frame",
            worst_quiet.1,
            worst_quiet.0
        );
    }

    /// Pack dibits four to a byte, first dibit in the top bits — the layout a
    /// `Vocoder` takes its FEC frames in.
    fn pack_dibits<const N: usize, const BYTES: usize>(dibits: &[u8; N]) -> [u8; BYTES] {
        let mut out = [0u8; BYTES];
        for (i, &d) in dibits.iter().enumerate() {
            out[i / 4] |= d << (6 - 2 * (i % 4));
        }
        out
    }

    #[test]
    fn half_to_full_erasure_is_idempotent() {
        // Per §2.8 frame-repeat semantics the encoder state must not
        // advance on erasure. Observe externally: two consecutive
        // erasure inputs produce bit-identical output frames. A state
        // advance would produce different predictor residuals even
        // with identical inputs.
        let mut conv = HalfToFullConverter::new();
        let a = conv.convert(&HALF_RATE_ERASURE).unwrap();
        let b = conv.convert(&HALF_RATE_ERASURE).unwrap();
        assert_eq!(a, b, "erasure output should be deterministic");
    }

    #[test]
    fn full_to_half_erasure_is_idempotent() {
        let mut conv = FullToHalfConverter::new();
        let a = conv.convert(&FULL_RATE_ERASURE).unwrap();
        let b = conv.convert(&FULL_RATE_ERASURE).unwrap();
        assert_eq!(a, b, "erasure output should be deterministic");
    }

    // ---- Cross-rate predictor integration (§4.5) -----------------------

    /// After every voice frame the predictor holds the pitch the half-rate
    /// quantizer committed to — a point of the Annex L grid, not the source's
    /// pitch — and an erasure leaves it where it was.
    ///
    /// Run under the shipped mix, which is inert, and under a non-zero one,
    /// which takes the resampling path on the frame whose pitch moved: the
    /// state has to track the target either way.
    #[test]
    fn predictor_state_tracks_the_committed_pitch() {
        for blend in [CrossRateBlend::default(), CrossRateBlend::Level(0.65)] {
            let mut src_state = DecoderState::new();
            let mut conv = FullToHalfConverter::new();
            conv.set_cross_rate_blend(blend);
            let committed = |conv: &FullToHalfConverter| {
                let state = conv.predictor_state();
                (state.omega_0_prev(), state.l_prev())
            };
            let on_the_grid = |(omega_0, l): (f32, u8)| {
                AMBE_PITCH_TABLE
                    .iter()
                    .any(|entry| entry.omega_0 == omega_0 && entry.l == l)
            };
            // Cold start: the pitch of Annex L row 30 and a harmonic count of
            // 30, which is not that row's own L.
            let cold = committed(&conv);
            assert_eq!(cold, (AMBE_PITCH_TABLE[30].omega_0, 30));

            let mut previous = cold;
            for omega_0 in [0.20, 0.25] {
                let frame = imbe_dibits_from(&sample_params(omega_0), &mut src_state);
                conv.convert(&frame).expect("convert");
                let now = committed(&conv);
                assert_ne!(now, previous, "{blend:?}: ω₀ = {omega_0} did not advance");
                assert!(
                    on_the_grid(now),
                    "{blend:?}: {now:?} is not an Annex L entry"
                );
                assert!(
                    (now.0 - omega_0).abs() / omega_0 < 0.02,
                    "{blend:?}: {now:?}"
                );
                previous = now;
            }

            conv.convert(&FULL_RATE_ERASURE).expect("convert");
            assert_eq!(committed(&conv), previous, "{blend:?}: an erasure advanced");
        }
    }

    #[test]
    fn set_predictor_enabled_false_skips_blend() {
        // With the predictor off, the converter should route parameters
        // directly from source decoder to target encoder without
        // advancing CrossRatePredictorState. Confirmed by observing
        // that predictor state stays at cold-start across a frame.
        let mut src_state = DecoderState::new();
        let mut conv = FullToHalfConverter::new();
        conv.set_predictor_enabled(false);
        let initial_omega = conv.predictor_state().omega_0_prev();
        let initial_l = conv.predictor_state().l_prev();

        let p = sample_params(0.18);
        let a = imbe_dibits_from(&p, &mut src_state);
        let _ = conv.convert(&a).unwrap();

        assert_eq!(
            conv.predictor_state().omega_0_prev(),
            initial_omega,
            "predictor should not advance when disabled"
        );
        assert_eq!(
            conv.predictor_state().l_prev(),
            initial_l,
            "predictor l_prev should not advance when disabled"
        );
    }

    /// Run a pitch-moving full-rate sequence through a converter configured with
    /// `blend` and return the emitted half-rate frames.
    fn full_to_half_run(blend: CrossRateBlend) -> Vec<[u8; DIBITS_PER_FRAME]> {
        let mut src_state = DecoderState::new();
        let mut conv = FullToHalfConverter::new();
        conv.set_cross_rate_blend(blend);
        let mut out = Vec::new();
        // A pitch that moves every frame keeps |R − 1| above the 1% fast-path
        // threshold, which is the only condition under which the mix runs at all.
        for k in 0..24u32 {
            let omega = 0.16 + 0.02 * ((k as f32) * 0.7).sin();
            let a = imbe_dibits_from(&sample_params(omega), &mut src_state);
            out.push(conv.convert(&a).expect("convert"));
        }
        out
    }

    #[test]
    fn cross_rate_blend_mode_is_wired_to_the_emitted_frames() {
        // The setter has to reach the bits, and the default has to be the
        // shipped inert mix. Three runs of the same input:
        //  - default and an explicit Level(0.0) must be bit-identical (the
        //    default is not silently something else);
        //  - Level(0.65) must differ (the mode reaches the quantizer at all);
        //  - ShapeOnly(0.65) must differ from both (the two modes are distinct
        //    all the way to the wire, not just inside the predictor).
        let default_run = full_to_half_run(CrossRateBlend::default());
        let explicit_zero = full_to_half_run(CrossRateBlend::Level(0.0));
        assert_eq!(
            default_run, explicit_zero,
            "the default mix mode must be Level(0.0)"
        );

        let level_run = full_to_half_run(CrossRateBlend::Level(0.65));
        assert_ne!(
            default_run, level_run,
            "Level(0.65) did not reach the emitted frames"
        );

        let shape_run = full_to_half_run(CrossRateBlend::ShapeOnly(0.65));
        assert_ne!(
            default_run, shape_run,
            "ShapeOnly(0.65) did not reach the emitted frames"
        );
        assert_ne!(
            level_run, shape_run,
            "ShapeOnly and Level produced identical wire frames; the level \
             restoration is not doing anything"
        );
    }

    #[test]
    fn half_to_full_honours_the_cross_rate_blend_mode() {
        // Same wiring check in the other direction, which uses a different
        // target-pitch lookup and so a separate call site.
        let run = |blend: CrossRateBlend| {
            let mut src_state = HalfDecoderState::new();
            let mut conv = HalfToFullConverter::new();
            conv.set_cross_rate_blend(blend);
            assert_eq!(conv.cross_rate_blend(), blend);
            let mut out = Vec::new();
            for k in 0..24u32 {
                let omega = 0.16 + 0.02 * ((k as f32) * 0.7).sin();
                let a = ambe_plus2_dibits_from(&sample_params(omega), &mut src_state);
                out.push(conv.convert(&a).expect("convert"));
            }
            out
        };
        let default_run = run(CrossRateBlend::default());
        assert_eq!(default_run, run(CrossRateBlend::Level(0.0)));
        assert_ne!(
            default_run,
            run(CrossRateBlend::Level(0.65)),
            "Level(0.65) did not reach the emitted frames"
        );
        assert_ne!(
            default_run,
            run(CrossRateBlend::ShapeOnly(0.65)),
            "ShapeOnly(0.65) did not reach the emitted frames"
        );
    }
}
