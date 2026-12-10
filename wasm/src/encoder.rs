//! The transmit half: PCM in, wire frames out. Built only with the `encode`
//! feature, so the decode-only package never links the analysis chain.

use blip25_vocoder::vocoder::{LiveEncoder, Rate, FRAME_SAMPLES};
use wasm_bindgen::prelude::*;

use crate::rate_from_code;

/// Convert Web Audio samples to the codec's 16-bit input.
///
/// The exact inverse of the decoder's `s / 32768`: scale by 32768, round to
/// nearest, saturate at the 16-bit limits. `NaN` becomes silence. Every `f32`
/// the decoder hands out converts back to the `i16` it came from.
fn pcm_from_f32(samples: &[f32]) -> Vec<i16> {
    // A float-to-int `as` cast saturates and maps NaN to 0.
    samples
        .iter()
        .map(|&s| (s * 32768.0).round() as i16)
        .collect()
}

/// A P25 MBE encoder, one per logical audio stream, exposed to JavaScript.
///
/// Wraps a stateful [`LiveEncoder`]: analysis carries state frame to frame, so
/// encode a stream through a single instance, in order.
///
/// **Encoding carries one frame of delay**, as the reference vocoder does. The
/// frame a call returns describes the *previous* 20 ms of audio: the first
/// frame out describes the encoder's silent pre-roll, and the last 20 ms of a
/// transmission stays inside the encoder until [`Self::flush`].
#[wasm_bindgen]
pub struct WasmEncoder {
    inner: LiveEncoder,
    rate: Rate,
}

#[wasm_bindgen]
impl WasmEncoder {
    /// Construct an encoder for the given rate code, the same codes
    /// `WasmDecoder` takes.
    #[wasm_bindgen(constructor)]
    pub fn new(rate_code: u8) -> Result<WasmEncoder, JsError> {
        let rate = rate_from_code(rate_code)?;
        Ok(WasmEncoder {
            inner: LiveEncoder::new(rate),
            rate,
        })
    }

    /// Bytes of one wire frame at this encoder's rate.
    #[wasm_bindgen(getter, js_name = frameBytes)]
    pub fn frame_bytes(&self) -> usize {
        self.rate.frame_bytes()
    }

    /// PCM samples consumed per encoded frame (always 160 at 8 kHz / 20 ms).
    #[wasm_bindgen(getter, js_name = frameSamples)]
    pub fn frame_samples(&self) -> usize {
        self.rate.frame_samples()
    }

    /// Samples [`Self::push`] is holding back because they do not yet fill a
    /// frame: fewer than 160, and zero after [`Self::flush`].
    #[wasm_bindgen(getter, js_name = pendingSamples)]
    pub fn pending_samples(&self) -> usize {
        self.inner.pending_samples()
    }

    /// Encode exactly one frame (160 samples of signed 16-bit PCM at 8 kHz)
    /// to one wire frame of [`Self::frame_bytes`] bytes.
    ///
    /// Fails if `pcm` is not 160 samples, or if [`Self::push`] has left a
    /// partial frame pending: mixing the two would reorder audio.
    #[wasm_bindgen(js_name = encodeFrame)]
    pub fn encode_frame(&mut self, pcm: &[i16]) -> Result<Vec<u8>, JsError> {
        if pcm.len() != FRAME_SAMPLES {
            return Err(JsError::new(&format!(
                "encodeFrame takes exactly {FRAME_SAMPLES} samples, got {}",
                pcm.len()
            )));
        }
        if self.inner.pending_samples() != 0 {
            return Err(JsError::new(
                "encodeFrame called with samples pending from push(); use one or the other",
            ));
        }
        Ok(self.push(pcm))
    }

    /// [`Self::encode_frame`] for `f32` samples in `[-1.0, 1.0]`, as Web Audio
    /// delivers them. Each sample is scaled by 32768, rounded to nearest and
    /// saturated to 16 bits.
    #[wasm_bindgen(js_name = encodeFrameF32)]
    pub fn encode_frame_f32(&mut self, pcm: &[f32]) -> Result<Vec<u8>, JsError> {
        self.encode_frame(&pcm_from_f32(pcm))
    }

    /// Append any number of 16-bit samples and return the wire frames they
    /// complete, concatenated: zero or more frames of [`Self::frame_bytes`]
    /// bytes each. Whatever does not fill a frame is held for the next call.
    ///
    /// This is the call for an audio callback whose block size is not a
    /// multiple of 160.
    pub fn push(&mut self, pcm: &[i16]) -> Vec<u8> {
        let frames = (self.inner.pending_samples() + pcm.len()) / FRAME_SAMPLES;
        let mut out = Vec::with_capacity(frames * self.rate.frame_bytes());
        self.inner
            .push_with(pcm, |frame| out.extend_from_slice(frame));
        out
    }

    /// [`Self::push`] for `f32` samples in `[-1.0, 1.0]`, converted as
    /// [`Self::encode_frame_f32`] converts them.
    #[wasm_bindgen(js_name = pushF32)]
    pub fn push_f32(&mut self, pcm: &[f32]) -> Vec<u8> {
        self.push(&pcm_from_f32(pcm))
    }

    /// Finish a transmission and return the remaining wire frames,
    /// concatenated: the pending samples zero-padded to a frame, if there are
    /// any, then the frame the codec itself was holding.
    ///
    /// Call it once at the end of each transmission, or the last 20 ms of
    /// audio is lost.
    pub fn flush(&mut self) -> Vec<u8> {
        let mut out = Vec::with_capacity(2 * self.rate.frame_bytes());
        self.inner.flush_with(|frame| out.extend_from_slice(frame));
        out
    }

    /// Return the encoder to its power-on state and drop any pending samples,
    /// ready for a new transmission.
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}
