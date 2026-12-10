//! The `blip25-vocoder` P25 MBE vocoder for the browser.
//!
//! This crate is a thin `#[wasm_bindgen]` shim over the public
//! [`blip25_vocoder::vocoder`] API, built into two npm packages:
//!
//! * without features it exports [`WasmDecoder`] only. Nothing then calls the
//!   encoder, so the linker drops it and its analysis pipeline from the wasm
//!   binary (`@blip25/vocoder-decode`);
//! * with the `encode` feature it also exports `WasmEncoder`
//!   (`@blip25/vocoder`).
//!
//! The JS side constructs a [`WasmDecoder`] with a rate code, then feeds it one
//! wire frame at a time (or a whole concatenated bitstream) and gets back 8 kHz
//! signed-16-bit PCM, one 20 ms / 160-sample block per frame.

use blip25_vocoder::vocoder::{FrameStatus, Rate, Vocoder};
use wasm_bindgen::prelude::*;

#[cfg(feature = "encode")]
mod encoder;
#[cfg(feature = "encode")]
pub use encoder::WasmEncoder;

/// Map a small integer rate code (stable across the JS boundary) to a [`Rate`].
///
/// | code | rate                     | wire bytes/frame |
/// |------|--------------------------|------------------|
/// | 0    | `FullRate7200x4400`          | 18 (FEC)         |
/// | 1    | `FullRate4400x4400`          | 11 (info-only)   |
/// | 2    | `HalfRate3600x2450`    | 9  (FEC)         |
/// | 3    | `HalfRate2450x2450`    | 7  (info-only)   |
pub(crate) fn rate_from_code(code: u8) -> Result<Rate, JsError> {
    Ok(match code {
        0 => Rate::FullRate7200x4400,
        1 => Rate::FullRate4400x4400,
        2 => Rate::HalfRate3600x2450,
        3 => Rate::HalfRate2450x2450,
        other => {
            return Err(JsError::new(&format!(
                "unknown rate code {other} (expected 0..=3)"
            )))
        }
    })
}

/// A P25 MBE decoder, one per logical audio stream, exposed to JavaScript.
///
/// Wraps a stateful [`Vocoder`]: the decoder carries inter-frame state
/// (previous-frame parameters for concealment, enhancement history), so decode
/// a stream through a single instance in order — do not reuse one instance
/// across unrelated streams.
#[wasm_bindgen]
pub struct WasmDecoder {
    inner: Vocoder,
    rate: Rate,
}

#[wasm_bindgen]
impl WasmDecoder {
    /// Construct a decoder for the given rate code (see [`rate_from_code`]).
    #[wasm_bindgen(constructor)]
    pub fn new(rate_code: u8) -> Result<WasmDecoder, JsError> {
        let rate = rate_from_code(rate_code)?;
        Ok(WasmDecoder {
            inner: Vocoder::new(rate),
            rate,
        })
    }

    /// Bytes of one wire frame at this decoder's rate. The JS harness slices the
    /// bitstream on this boundary.
    #[wasm_bindgen(getter, js_name = frameBytes)]
    pub fn frame_bytes(&self) -> usize {
        self.rate.frame_bytes()
    }

    /// PCM samples produced per decoded frame (always 160 at 8 kHz / 20 ms).
    #[wasm_bindgen(getter, js_name = frameSamples)]
    pub fn frame_samples(&self) -> usize {
        self.rate.frame_samples()
    }

    /// One wire frame marked as an erasure, for a frame the transport lost.
    ///
    /// Feed it to [`Self::decode_frame`] / [`Self::decode_frame_f32`] in place
    /// of the missing frame and the codec conceals: it holds the previous good
    /// frame and fades it out over roughly four frames. Decode state stays
    /// aligned with the sender's, which simply skipping the frame would break —
    /// the codec is stateful, so a dropped frame desynchronises every frame
    /// after it.
    #[wasm_bindgen(getter, js_name = erasureFrame)]
    pub fn erasure_frame(&self) -> Vec<u8> {
        self.rate.erasure_frame()
    }

    /// How the codec treated the most recent frame:
    ///
    /// * `"use"` — audio decoded from the frame's own bits.
    /// * `"concealed"` — the payload was unusable, so the previous frame is
    ///   being held and faded. Drives a "concealing" indicator in the UI.
    /// * `"tone"` — an in-band signalling tone rather than voice.
    #[wasm_bindgen(getter, js_name = lastDisposition)]
    pub fn last_disposition(&self) -> String {
        let d = self
            .inner
            .last_stats()
            .decode
            .as_ref()
            .map(|s| s.disposition)
            .unwrap_or_default();
        if d.is_concealed() {
            "concealed"
        } else if d.is_tone() {
            "tone"
        } else {
            "use"
        }
        .to_string()
    }

    /// Whether the most recent frame was muted.
    ///
    /// A `"concealed"` frame was either repeated (the previous frame held) or
    /// muted (the codec's running error-rate estimate was too high to hold
    /// anything). This is `true` for the second case, and `false` before the
    /// first decode.
    #[wasm_bindgen(getter, js_name = lastMuted)]
    pub fn last_muted(&self) -> bool {
        self.inner
            .last_stats()
            .decode
            .as_ref()
            .is_some_and(|s| s.muted)
    }

    /// Decode exactly one wire frame ([`Self::frame_bytes`] bytes) to signed
    /// 16-bit PCM (160 samples).
    #[wasm_bindgen(js_name = decodeFrame)]
    pub fn decode_frame(&mut self, bits: &[u8]) -> Result<Vec<i16>, JsError> {
        self.inner
            .decode_bits(bits)
            .map_err(|e| JsError::new(&format!("decode error: {e:?}")))
    }

    /// Decode exactly one wire frame to `f32` PCM normalized to `[-1.0, 1.0]`
    /// — ready to drop straight into a Web Audio `AudioBuffer` channel.
    #[wasm_bindgen(js_name = decodeFrameF32)]
    pub fn decode_frame_f32(&mut self, bits: &[u8]) -> Result<Vec<f32>, JsError> {
        let pcm = self.decode_frame(bits)?;
        Ok(pcm.iter().map(|&s| s as f32 / 32768.0).collect())
    }

    /// Decode one wire frame to `f32` PCM, telling the decoder how damaged the
    /// frame was.
    ///
    /// [`Self::decode_frame_f32`] treats every frame as received without
    /// error, which leaves the codec's error-driven smoothing and repeat
    /// logic off when a fading channel needs it. A receiver that knows how
    /// many bit errors its FEC layer corrected should pass that count here.
    ///
    /// `corrected_errors` is the number of bit errors corrected in the frame.
    /// `lost` marks a frame the transport never recovered; it decodes as
    /// [`Self::erasure_frame`] would.
    #[wasm_bindgen(js_name = decodeFrameWithStatusF32)]
    pub fn decode_frame_with_status_f32(
        &mut self,
        bits: &[u8],
        corrected_errors: u32,
        lost: bool,
    ) -> Result<Vec<f32>, JsError> {
        let pcm = self
            .inner
            .decode_bits_with_status(bits, FrameStatus::new(corrected_errors, lost))
            .map_err(|e| JsError::new(&format!("decode error: {e:?}")))?;
        Ok(pcm.iter().map(|&s| s as f32 / 32768.0).collect())
    }

    /// Decode a whole concatenated bitstream (any whole number of frames;
    /// trailing partial bytes are ignored) to one contiguous `f32` PCM buffer
    /// normalized to `[-1.0, 1.0]`. This is the one call the harness needs for
    /// gapless playback: decoder state is carried frame-to-frame internally.
    #[wasm_bindgen(js_name = decodeStreamF32)]
    pub fn decode_stream_f32(&mut self, bits: &[u8]) -> Result<Vec<f32>, JsError> {
        let mut out: Vec<f32> = Vec::new();
        for frame in self.inner.decode_stream(bits) {
            let pcm = frame.map_err(|e| JsError::new(&format!("decode error: {e:?}")))?;
            out.extend(pcm.iter().map(|&s| s as f32 / 32768.0));
        }
        Ok(out)
    }
}

/// The native sample rate of every P25 MBE frame (Hz). Exposed so the JS side
/// can build its `AudioBuffer` without hard-coding a magic number.
#[wasm_bindgen(js_name = sampleRateHz)]
pub fn sample_rate_hz() -> u32 {
    8000
}
