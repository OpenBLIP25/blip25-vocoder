//! Same-rate repeater — parse, requantize, repack at the same rate.
//!
//! A repeater is a [`converter`](super::converter) whose input and output
//! rates match: it FEC-decodes a frame, dequantizes it to model parameters,
//! and quantizes and FEC-encodes those again. Its purpose is to retransmit a
//! frame with its channel errors corrected. On clean input the output carries
//! the same parameters, to within what the quantizer can express.
//!
//! A repeater holds two states, the upstream decoder's and the downstream
//! encoder's, for the reason a converter does: each peer's state evolves on
//! its own, and the repeater has to mirror both.
//!
//! ## Frames that carry no voice
//!
//! A repeater only handles voice frames. An erasure — and, at half rate, a
//! tone or silence frame — has no parameter set to requantize, and `repeat`
//! returns [`ConvertError::Decode`] for it without advancing either state. A
//! caller that wants such frames forwarded passes the original through itself.

use crate::fullrate::dequantize::{dequantize, quantize, DecoderState};
use crate::fullrate::frame::{decode_frame as decode_full, encode_frame as encode_full};
use crate::fullrate::priority::prioritize as prioritize_full;
use crate::halfrate::dequantize::{
    dequantize as dequantize_half, quantize as quantize_half, DecoderState as HalfDecoderState,
};
use crate::halfrate::frame::{
    decode_frame as decode_half, encode_frame as encode_half, DIBITS_PER_FRAME,
};

use super::converter::ConvertError;

/// Full-rate (144-bit IMBE) repeater.
#[derive(Clone, Debug, Default)]
pub struct FullRateRepeater {
    decoder: DecoderState,
    encoder: DecoderState,
}

impl FullRateRepeater {
    /// A repeater in its cold-start state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Decode and re-encode one full-rate voice frame (72 dibits).
    ///
    /// # Errors
    ///
    /// [`ConvertError::Decode`] if the frame is not a voice frame — its pitch
    /// index is reserved — or dequantizes to invalid parameters, and
    /// [`ConvertError::Encode`] if the quantizer rejects them.
    pub fn repeat(&mut self, dibits: &[u8; 72]) -> Result<[u8; 72], ConvertError> {
        let frame = decode_full(dibits);
        let params = dequantize(&frame.info, &mut self.decoder)?;
        let b = quantize(&params, &mut self.encoder)?;
        Ok(encode_full(&prioritize_full(&b, params.harmonic_count())))
    }
}

/// Half-rate (72-bit AMBE+2) repeater.
#[derive(Clone, Debug, Default)]
pub struct HalfRateRepeater {
    decoder: HalfDecoderState,
    encoder: HalfDecoderState,
}

impl HalfRateRepeater {
    /// A repeater in its cold-start state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Decode and re-encode one half-rate voice frame (36 dibits).
    ///
    /// # Errors
    ///
    /// [`ConvertError::Decode`] if the frame is not a voice frame — an
    /// erasure, silence or tone frame — or dequantizes to invalid parameters,
    /// or if the quantizer rejects them.
    pub fn repeat(
        &mut self,
        dibits: &[u8; DIBITS_PER_FRAME],
    ) -> Result<[u8; DIBITS_PER_FRAME], ConvertError> {
        let frame = decode_half(dibits);
        let params = dequantize_half(&frame.info, &mut self.decoder)?;
        let u = quantize_half(&params, &mut self.encoder)?;
        Ok(encode_half(&u))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fullrate::dequantize::DecodeError;
    use crate::halfrate::dequantize::encode_tone_frame_info;
    use crate::mbe_params::MbeParams;

    /// A voiced lower half over an unvoiced upper half, decaying with
    /// frequency.
    fn voice(omega_0: f32) -> MbeParams {
        let l = MbeParams::harmonic_count_for(omega_0);
        let voiced: Vec<bool> = (1..=l).map(|h| h <= l / 2).collect();
        let amps: Vec<f32> = (1..=l)
            .map(|h| 100.0 * (-f32::from(h) * 0.05).exp())
            .collect();
        MbeParams::new(omega_0, l, &voiced, &amps).unwrap()
    }

    fn level_db(p: &MbeParams) -> f32 {
        let energy: f32 = p.amplitudes_slice().iter().map(|m| m * m).sum();
        10.0 * energy.log10()
    }

    /// What a receiver hears from the repeater is what it would have heard
    /// from the source: same pitch, same voicing, and the level within what
    /// a second quantization costs.
    #[test]
    fn full_rate_repeater_carries_the_parameters_through() {
        let params = voice(0.20);
        let l = params.harmonic_count();
        let (mut source, mut direct, mut repeated) = (
            DecoderState::new(),
            DecoderState::new(),
            DecoderState::new(),
        );
        let mut repeater = FullRateRepeater::new();
        for frame in 0..30 {
            let b = quantize(&params, &mut source).unwrap();
            let input = encode_full(&prioritize_full(&b, l));
            let output = repeater.repeat(&input).expect("repeat");

            let heard_direct = dequantize(&decode_full(&input).info, &mut direct).unwrap();
            let heard = dequantize(&decode_full(&output).info, &mut repeated).unwrap();
            assert_eq!(heard.omega_0(), heard_direct.omega_0(), "frame {frame}");
            assert_eq!(heard.voiced_slice(), heard_direct.voiced_slice());
            let change = level_db(&heard) - level_db(&heard_direct);
            assert!(change.abs() < 1.0, "frame {frame}: level moved {change} dB");
        }
    }

    #[test]
    fn half_rate_repeater_carries_the_parameters_through() {
        let params = voice(0.18);
        let (mut source, mut direct, mut repeated) = (
            HalfDecoderState::new(),
            HalfDecoderState::new(),
            HalfDecoderState::new(),
        );
        let mut repeater = HalfRateRepeater::new();
        for frame in 0..30 {
            let input = encode_half(&quantize_half(&params, &mut source).unwrap());
            let output = repeater.repeat(&input).expect("repeat");

            let heard_direct = dequantize_half(&decode_half(&input).info, &mut direct).unwrap();
            let heard = dequantize_half(&decode_half(&output).info, &mut repeated).unwrap();
            assert_eq!(heard.omega_0(), heard_direct.omega_0(), "frame {frame}");
            assert_eq!(heard.voiced_slice(), heard_direct.voiced_slice());
            let change = level_db(&heard) - level_db(&heard_direct);
            assert!(change.abs() < 1.0, "frame {frame}: level moved {change} dB");
        }
    }

    /// The point of a repeater: channel errors within the FEC's reach do not
    /// reach the output.
    #[test]
    fn repeaters_emit_the_same_frame_for_a_damaged_input_as_for_a_clean_one() {
        let params = voice(0.20);
        let b = quantize(&params, &mut DecoderState::new()).unwrap();
        let clean = encode_full(&prioritize_full(&b, params.harmonic_count()));
        let mut damaged = clean;
        // One bit in each of three dibits, spread across code vectors.
        for dibit in [2, 23, 48] {
            damaged[dibit] ^= 1;
        }
        assert_eq!(
            FullRateRepeater::new().repeat(&damaged),
            FullRateRepeater::new().repeat(&clean)
        );

        let clean =
            encode_half(&quantize_half(&voice(0.18), &mut HalfDecoderState::new()).unwrap());
        let mut damaged = clean;
        for dibit in [0, 9] {
            damaged[dibit] ^= 2;
        }
        assert_eq!(
            HalfRateRepeater::new().repeat(&damaged),
            HalfRateRepeater::new().repeat(&clean)
        );
    }

    /// Frames with no voice parameters are an error, and one that leaves the
    /// repeater where it was: the voice frame after it comes out as it would
    /// have without the interruption.
    #[test]
    fn frames_that_carry_no_voice_are_rejected_without_advancing_state() {
        // Half rate: a tone frame and an erasure.
        let voice_frame =
            encode_half(&quantize_half(&voice(0.18), &mut HalfDecoderState::new()).unwrap());
        let tone = encode_half(&encode_tone_frame_info(5, 100));
        let mut erasure_info = [0u16; 4];
        erasure_info[0] = 0x3C << 6;
        let erasure = encode_half(&erasure_info);

        let mut interrupted = HalfRateRepeater::new();
        for frame in [&tone, &erasure] {
            assert_eq!(
                interrupted.repeat(frame),
                Err(ConvertError::Decode(DecodeError::BadPitch))
            );
        }
        assert_eq!(
            interrupted.repeat(&voice_frame),
            HalfRateRepeater::new().repeat(&voice_frame)
        );

        // Full rate: a reserved pitch index.
        let params = voice(0.20);
        let b = quantize(&params, &mut DecoderState::new()).unwrap();
        let voice_frame = encode_full(&prioritize_full(&b, params.harmonic_count()));
        let mut reserved = [0u16; 8];
        reserved[0] = 0xFFF;
        let erasure = encode_full(&reserved);

        let mut interrupted = FullRateRepeater::new();
        assert_eq!(
            interrupted.repeat(&erasure),
            Err(ConvertError::Decode(DecodeError::BadPitch))
        );
        assert_eq!(
            interrupted.repeat(&voice_frame),
            FullRateRepeater::new().repeat(&voice_frame)
        );
    }
}
