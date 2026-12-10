//! Python bindings for `blip25-vocoder`.
//!
//! Exposes the crate's façade — `Rate`, `Vocoder`, `Transcoder`, `LiveEncoder`,
//! `LiveDecoder` — with zero-copy numpy interop on the PCM boundary, plus the
//! `halfrate` channel-frame toolkit one layer below it.
//!
//! The codec is a pure bits-in/bits-out function: the only runtime lever is the
//! optional post-decode enhancement chain, which is off by default because
//! enabling it deviates from the reference.

// Every `?` in a `PyResult` function converts `PyErr` into `PyErr`, which
// clippy reads as a useless conversion. That is how pyo3 error propagation is
// written; the alternative is an explicit `return Err(..)` at each of these
// sites, which is worse code to read for no benefit.
#![allow(clippy::useless_conversion)]

use blip25_vocoder::enhancement::{ClassicalConfig, EnhancementMode};
use blip25_vocoder::fullrate::frame as frf;
use blip25_vocoder::halfrate::{frame as hrf, priority as hrp};
use blip25_vocoder::vocoder::{self as bv, FrameDisposition, Rate as BRate};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use pyo3::wrap_pyfunction;

/// Map a `VocoderError` to a Python `ValueError` with the upstream `Display`
/// text — preserves the actionable message without inventing a new exception
/// hierarchy.
fn map_err(e: bv::VocoderError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// On-wire rate. These four are the whole P25 rate space.
///
/// The two `_INFO` rates carry no FEC layer: they are the payload P25
/// encryption operates on, and they have no soft-decision form.
#[pyclass(eq, eq_int, frozen, name = "Rate")]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PyRate {
    /// P25 Phase 1 FDMA, on air. 18-byte frame, 7 200 bps.
    #[pyo3(name = "FULL_RATE_7200X4400")]
    FullRate7200x4400,
    /// Full-rate payload with the FEC layer stripped. 11-byte frame, 4 400 bps.
    #[pyo3(name = "FULL_RATE_4400X4400")]
    FullRate4400x4400,
    /// P25 Phase 2 TDMA, on air. 9-byte frame, 3 600 bps.
    #[pyo3(name = "HALF_RATE_3600X2450")]
    HalfRate3600x2450,
    /// Half-rate payload, 7-byte frame, 2 450 bps. The 49 info bits are packed
    /// in **natural / "AMBE_d" order** — sequential, MSB-first, bits 49..55
    /// zero pad. This is what P25 encrypts (TIA-102.AAAD-B §1.2) and what
    /// mbelib, DSD, MMDVM and an IDAS/NXDN wire use.
    #[pyo3(name = "HALF_RATE_2450X2450")]
    HalfRate2450x2450,
}

#[pymethods]
impl PyRate {
    /// On-wire byte count for one frame at this rate.
    #[getter]
    fn fec_frame_bytes(&self) -> usize {
        BRate::from(*self).frame_bytes()
    }

    /// PCM samples in one frame. `160` at every rate.
    #[getter]
    fn frame_samples(&self) -> usize {
        BRate::from(*self).frame_samples()
    }

    /// Per-bit LLR count [`Vocoder.decode_soft`] expects at this rate, or
    /// `None` on the two info-only rates, which carry no FEC to soft-decode.
    #[getter]
    fn soft_frame_bits(&self) -> Option<usize> {
        BRate::from(*self).soft_frame_bits()
    }

    /// One wire frame, [`fec_frame_bytes`] long, marked as an **erasure**.
    ///
    /// Pass it to [`Vocoder.decode_bits`] in place of a frame the transport
    /// lost. The decoder conceals: it holds the previous good frame and fades
    /// it out across successive erasures. Feeding this keeps decoder state
    /// aligned with the sender's, which simply skipping the frame would not.
    ///
    /// Both rates mark an erasure in-band by placing the pitch index outside
    /// its valid range, so this works on the info-only rates too, where there
    /// are no channel-error counts to drive concealment.
    fn erasure_frame<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new_bound(py, &BRate::from(*self).erasure_frame())
    }
}

impl From<PyRate> for BRate {
    fn from(r: PyRate) -> Self {
        match r {
            PyRate::FullRate7200x4400 => BRate::FullRate7200x4400,
            PyRate::FullRate4400x4400 => BRate::FullRate4400x4400,
            PyRate::HalfRate3600x2450 => BRate::HalfRate3600x2450,
            PyRate::HalfRate2450x2450 => BRate::HalfRate2450x2450,
        }
    }
}

impl From<BRate> for PyRate {
    fn from(r: BRate) -> Self {
        // Exhaustive in both directions: `Rate` is deliberately not
        // `#[non_exhaustive]` upstream, so a fifth rate stops this compiling
        // rather than reaching a runtime arm.
        match r {
            BRate::FullRate7200x4400 => PyRate::FullRate7200x4400,
            BRate::FullRate4400x4400 => PyRate::FullRate4400x4400,
            BRate::HalfRate3600x2450 => PyRate::HalfRate3600x2450,
            BRate::HalfRate2450x2450 => PyRate::HalfRate2450x2450,
        }
    }
}

/// Post-decode enhancement mode.
///
/// `NONE` is the default and is the reference decode path unaltered.
/// `CLASSICAL` applies the biquad + peaking-EQ + output-gain chain as an
/// opt-in research post-filter — a deliberate deviation from the reference.
#[pyclass(eq, eq_int, frozen, name = "EnhancementMode")]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PyEnhancementMode {
    #[pyo3(name = "NONE")]
    NoneMode,
    #[pyo3(name = "CLASSICAL")]
    Classical,
}

impl From<PyEnhancementMode> for EnhancementMode {
    fn from(m: PyEnhancementMode) -> Self {
        match m {
            PyEnhancementMode::NoneMode => EnhancementMode::None,
            PyEnhancementMode::Classical => EnhancementMode::Classical(ClassicalConfig::default()),
        }
    }
}

impl From<&EnhancementMode> for PyEnhancementMode {
    fn from(m: &EnhancementMode) -> Self {
        match m {
            EnhancementMode::None => PyEnhancementMode::NoneMode,
            // `EnhancementMode` is `#[non_exhaustive]` upstream, but Python can
            // only ever set one of the two names below, so nothing else can be
            // observed here. A future mode reads as "some enhancement is on"
            // until it gets a name of its own.
            _ => PyEnhancementMode::Classical,
        }
    }
}

/// What your FEC layer saw on a frame, handed to the codec so it can conceal.
///
/// Build with [`FrameStatus.clean`], [`FrameStatus.lost`], or
/// [`FrameStatus.new`]. Only pass `clean()` when the frame really was clean:
/// claiming a clean frame on a damaged stream disables concealment exactly
/// when the channel needs it.
#[pyclass(eq, frozen, name = "FrameStatus")]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct PyFrameStatus {
    inner: bv::FrameStatus,
}

#[pymethods]
impl PyFrameStatus {
    /// A clean frame: no concealment, nothing forced.
    #[staticmethod]
    fn clean() -> Self {
        Self {
            inner: bv::FrameStatus::CLEAN,
        }
    }

    /// A frame the transport could not recover: hold the previous one and fade
    /// out over roughly four frames. The usual status for a dropped frame.
    #[staticmethod]
    fn lost() -> Self {
        Self {
            inner: bv::FrameStatus::LOST,
        }
    }

    /// Build from a raw error metric of any range.
    ///
    /// The value is clamped into the codec's live 0..=15 band for you — a raw
    /// metric of 255 passed through unclamped would silently mean "no
    /// concealment" on the worst frame in the stream. Set `mute=True` to force
    /// silence within one frame instead of fading.
    #[new]
    #[pyo3(signature = (error_rate, mute = false))]
    fn new(error_rate: u32, mute: bool) -> Self {
        Self {
            inner: bv::FrameStatus::new(error_rate, mute),
        }
    }

    /// Severity of the errors the FEC layer corrected, 0 (clean) to 15 (worst).
    #[getter]
    fn error_rate(&self) -> u8 {
        self.inner.error_rate
    }

    /// The frame was lost entirely: hold the previous one and fade out.
    #[getter]
    fn lost_flag(&self) -> bool {
        self.inner.lost
    }

    /// Force silence within one frame. Takes precedence over `lost`.
    #[getter]
    fn mute(&self) -> bool {
        self.inner.mute
    }

    fn __repr__(&self) -> String {
        format!(
            "FrameStatus(error_rate={}, lost={}, mute={})",
            self.inner.error_rate,
            if self.inner.lost { "True" } else { "False" },
            if self.inner.mute { "True" } else { "False" },
        )
    }
}

/// What the codec made of one frame.
///
/// This is a **bit word**, not a classification: a tone frame reports tone
/// *and* speech. Read the individual flags rather than comparing the whole
/// value.
#[pyclass(eq, frozen, name = "Disposition")]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct PyDisposition {
    inner: FrameDisposition,
}

#[pymethods]
impl PyDisposition {
    /// Speech, or a background frame whose noise floor moved. Set on
    /// essentially every frame of real audio on both sides — this is **not** a
    /// voiced/unvoiced discriminator.
    #[getter]
    fn speech(&self) -> bool {
        self.inner.has(FrameDisposition::SPEECH)
    }

    /// Decode side: the payload was rejected as unusable and the previous
    /// frame was held instead, fading to silence over the following frames.
    /// When this is set, the audio just returned is **not** what the sender
    /// encoded.
    #[getter]
    fn concealed(&self) -> bool {
        self.inner.has(FrameDisposition::CONCEALED)
    }

    /// Encode side: the activity timer was re-armed on this frame.
    #[getter]
    fn activity(&self) -> bool {
        self.inner.has(FrameDisposition::ACTIVITY)
    }

    /// The frame is an in-band signalling tone rather than voice.
    #[getter]
    fn tone(&self) -> bool {
        self.inner.has(FrameDisposition::TONE)
    }

    /// The raw disposition word, including bits the crate does not name.
    #[getter]
    fn raw(&self) -> i16 {
        self.inner.raw()
    }

    fn __repr__(&self) -> String {
        // Python spelling of the booleans — this repr is read by Python users,
        // not Rust ones.
        fn b(v: bool) -> &'static str {
            if v {
                "True"
            } else {
                "False"
            }
        }
        format!(
            "Disposition(speech={}, concealed={}, activity={}, tone={}, raw={:#06x})",
            b(self.speech()),
            b(self.concealed()),
            b(self.activity()),
            b(self.tone()),
            self.inner.raw() as u16
        )
    }
}

impl From<FrameDisposition> for PyDisposition {
    fn from(inner: FrameDisposition) -> Self {
        Self { inner }
    }
}

/// One vocoder channel. Stateful across frames (analysis history, decoder
/// cross-frame memory). Use [`Vocoder.reset`] between independent streams.
#[pyclass(name = "Vocoder", unsendable)]
pub struct PyVocoder {
    inner: bv::Vocoder,
}

#[pymethods]
impl PyVocoder {
    #[new]
    fn new(rate: PyRate) -> Self {
        Self {
            inner: bv::Vocoder::new(rate.into()),
        }
    }

    /// The rate this vocoder was constructed for.
    #[getter]
    fn rate(&self) -> PyRate {
        self.inner.rate().into()
    }

    /// PCM samples in one frame. `160` at every rate.
    #[getter]
    fn frame_samples(&self) -> usize {
        self.inner.frame_samples()
    }

    /// On-wire byte count for one frame at this rate.
    #[getter]
    fn fec_frame_bytes(&self) -> usize {
        self.inner.frame_bytes()
    }

    /// Per-bit LLR count [`decode_soft`] expects, or `None` on the info-only
    /// rates.
    #[getter]
    fn soft_frame_bits(&self) -> Option<usize> {
        self.inner.rate().soft_frame_bits()
    }

    /// Encode one PCM frame to its on-wire bytes. `pcm` must be a 1-D
    /// `np.int16` array of length [`frame_samples`].
    ///
    /// The encoder carries one frame of look-ahead: the bytes returned for a
    /// given call describe the *previous* frame's audio. Drive a whole stream
    /// through [`LiveEncoder`] rather than reasoning about that offset.
    fn encode_pcm<'py>(
        &mut self,
        py: Python<'py>,
        pcm: PyReadonlyArray1<'py, i16>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self.inner.encode_pcm(pcm.as_slice()?).map_err(map_err)?;
        Ok(PyBytes::new_bound(py, &bytes))
    }

    /// Decode one on-wire frame to PCM. `bits` must be exactly
    /// [`fec_frame_bytes`] bytes.
    fn decode_bits<'py>(
        &mut self,
        py: Python<'py>,
        bits: &[u8],
    ) -> PyResult<Bound<'py, PyArray1<i16>>> {
        let pcm = self.inner.decode_bits(bits).map_err(map_err)?;
        Ok(pcm.into_pyarray_bound(py))
    }

    /// Decode one frame from per-bit log-likelihood ratios instead of hard
    /// bits. `llrs` must be a 1-D `np.int8` array of length
    /// [`soft_frame_bits`]: sign is the hard decision, magnitude is
    /// confidence. Worth roughly 2 dB over hard-decision decoding.
    ///
    /// Raises `ValueError` on the info-only rates, which carry no FEC.
    fn decode_soft<'py>(
        &mut self,
        py: Python<'py>,
        llrs: PyReadonlyArray1<'py, i8>,
    ) -> PyResult<Bound<'py, PyArray1<i16>>> {
        let pcm = self.inner.decode_soft(llrs.as_slice()?).map_err(map_err)?;
        Ok(pcm.into_pyarray_bound(py))
    }

    /// Decode one frame, telling the codec what the channel did to it.
    ///
    /// Use this when **your own** FEC layer ran upstream and already knows the
    /// error count — passing that in drives concealment correctly. Decoding a
    /// damaged frame as if it were clean disables concealment exactly when the
    /// channel needs it.
    fn decode_bits_with_status<'py>(
        &mut self,
        py: Python<'py>,
        bits: &[u8],
        status: &PyFrameStatus,
    ) -> PyResult<Bound<'py, PyArray1<i16>>> {
        let pcm = self
            .inner
            .decode_bits_with_status(bits, status.inner)
            .map_err(map_err)?;
        Ok(pcm.into_pyarray_bound(py))
    }

    /// Encode one PCM frame to **info vectors**, stopping before the wire
    /// layer.
    ///
    /// P25 encrypts these vectors, not the FEC-bearing frame: the keystream
    /// XOR sits between the vocoder and the burst. A sender handling encrypted
    /// voice encodes to info vectors here, encrypts, and applies FEC itself.
    fn encode_info(&mut self, pcm: PyReadonlyArray1<'_, i16>) -> PyResult<Vec<u16>> {
        self.inner.encode_info(pcm.as_slice()?).map_err(map_err)
    }

    /// Decode from info vectors you already recovered, skipping the wire layer.
    ///
    /// The receive side of [`encode_info`]: strip FEC, decrypt, then call this.
    /// Pass a `FrameStatus` describing what your FEC layer saw — use
    /// `FrameStatus.lost()` for a slot with nothing usable in it, and call it
    /// anyway so the codec stays in step with the sender.
    fn decode_info<'py>(
        &mut self,
        py: Python<'py>,
        info: Vec<u16>,
        status: &PyFrameStatus,
    ) -> PyResult<Bound<'py, PyArray1<i16>>> {
        let pcm = self
            .inner
            .decode_info(&info, status.inner)
            .map_err(map_err)?;
        Ok(pcm.into_pyarray_bound(py))
    }

    /// Drain the encoder's one-frame look-ahead at end of stream. Returns the
    /// remaining frames, if any.
    fn flush_encode<'py>(&mut self, py: Python<'py>) -> Vec<Bound<'py, PyBytes>> {
        self.inner
            .flush_encode()
            .iter()
            .map(|b| PyBytes::new_bound(py, b))
            .collect()
    }

    /// Clear cross-frame state. Call between independent streams, or between
    /// callers sharing one vocoder instance.
    fn reset(&mut self) {
        self.inner.reset();
    }

    /// Post-decode enhancement mode. `EnhancementMode.NONE` by default.
    #[getter]
    fn enhancement(&self) -> PyEnhancementMode {
        self.inner.enhancement().into()
    }

    fn set_enhancement(&mut self, mode: PyEnhancementMode) {
        self.inner.set_enhancement(mode.into());
    }

    /// [`Disposition`] for the last frame processed, or `None` if neither an
    /// encode nor a decode has run since the last [`reset`].
    fn last_disposition(&self) -> Option<PyDisposition> {
        let stats = self.inner.last_stats();
        stats
            .decode
            .as_ref()
            .map(|d| d.disposition.into())
            .or_else(|| stats.analysis.as_ref().map(|a| a.disposition.into()))
    }

    /// `(epsilon_0, epsilon_t)` for the last decoded frame — errors corrected
    /// in the highest-priority FEC word, and the total across all coded
    /// vectors — or `None` if no decode has run since the last [`reset`].
    ///
    /// Always `(0, 0)` on the info-only rates, which carry no parity to count.
    /// Rising values are the channel degrading before concealment engages.
    fn last_decode_errors(&self) -> Option<(u8, u8)> {
        self.inner
            .last_stats()
            .decode
            .as_ref()
            .map(|d| (d.epsilon_0, d.epsilon_t))
    }

    /// Whether the last decoded frame was muted, or `None` if no decode has
    /// run since the last [`reset`].
    ///
    /// A frame is muted when the codec's running error-rate estimate is above
    /// the rate's threshold, or when the [`FrameStatus`] passed in asked for a
    /// mute. A frame that is `concealed` but not muted was repeated: the
    /// previous frame was held instead.
    fn last_muted(&self) -> Option<bool> {
        self.inner.last_stats().decode.as_ref().map(|d| d.muted)
    }

    /// One wire frame marked as an erasure, for a frame the transport lost.
    /// Convenience for `vocoder.rate.erasure_frame()`.
    #[getter]
    fn erasure_frame<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new_bound(py, &self.inner.rate().erasure_frame())
    }

    fn __repr__(&self) -> String {
        format!("Vocoder(rate=Rate.{:?})", self.inner.rate())
    }
}

/// Chunk-driven streaming encoder. Buffers caller-supplied PCM into 160-sample
/// frames and emits one wire-byte blob per completed frame. Pass any chunk
/// size; partial frames are held until the next [`push`].
#[pyclass(name = "LiveEncoder", unsendable)]
pub struct PyLiveEncoder {
    inner: bv::LiveEncoder,
}

#[pymethods]
impl PyLiveEncoder {
    #[new]
    fn new(rate: PyRate) -> Self {
        Self {
            inner: bv::LiveEncoder::new(rate.into()),
        }
    }

    #[getter]
    fn rate(&self) -> PyRate {
        self.inner.rate().into()
    }

    /// Samples buffered but not yet part of a completed frame.
    #[getter]
    fn pending_samples(&self) -> usize {
        self.inner.pending_samples()
    }

    /// Push PCM (`np.int16`). Returns a list of `bytes`, one per completed
    /// frame — possibly empty.
    fn push<'py>(
        &mut self,
        py: Python<'py>,
        pcm: PyReadonlyArray1<'py, i16>,
    ) -> PyResult<Vec<Bound<'py, PyBytes>>> {
        let mut out = Vec::new();
        for r in self.inner.push(pcm.as_slice()?) {
            let bytes = r.map_err(map_err)?;
            out.push(PyBytes::new_bound(py, &bytes));
        }
        Ok(out)
    }

    /// Finish the stream: pad any pending residue with zeros and drain the
    /// codec's one-frame look-ahead. Returns 0, 1, or 2 frames.
    fn flush<'py>(&mut self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyBytes>>> {
        let frames = self.inner.flush().map_err(map_err)?;
        Ok(frames.iter().map(|b| PyBytes::new_bound(py, b)).collect())
    }

    fn discard_pending(&mut self) {
        self.inner.discard_pending();
    }

    fn reset(&mut self) {
        self.inner.reset();
    }
}

/// Chunk-driven streaming decoder. Buffers caller-supplied wire bytes into
/// frame-sized units and emits one PCM block per decoded frame.
#[pyclass(name = "LiveDecoder", unsendable)]
pub struct PyLiveDecoder {
    inner: bv::LiveDecoder,
}

#[pymethods]
impl PyLiveDecoder {
    #[new]
    fn new(rate: PyRate) -> Self {
        Self {
            inner: bv::LiveDecoder::new(rate.into()),
        }
    }

    #[getter]
    fn rate(&self) -> PyRate {
        self.inner.rate().into()
    }

    /// Bytes buffered but not yet part of a completed frame.
    #[getter]
    fn pending_bytes(&self) -> usize {
        self.inner.pending_bytes()
    }

    /// Push wire bytes. Returns a list of `np.int16` arrays, one per completed
    /// frame — possibly empty.
    fn push<'py>(
        &mut self,
        py: Python<'py>,
        bits: &[u8],
    ) -> PyResult<Vec<Bound<'py, PyArray1<i16>>>> {
        let mut out = Vec::new();
        for r in self.inner.push(bits) {
            let pcm = r.map_err(map_err)?;
            out.push(pcm.into_pyarray_bound(py));
        }
        Ok(out)
    }

    fn discard_pending(&mut self) {
        self.inner.discard_pending();
    }

    fn reset(&mut self) {
        self.inner.reset();
    }
}

/// Wire-format bridge — decodes one rate and re-encodes to another. Covers
/// Phase 1 ⇄ Phase 2 conversion and the same-rate FEC ⇄ no-FEC pairs.
///
/// Cross-rate conversion is close in audio terms but **not** bit-exact with
/// the reference converter; see the upstream CHANGELOG's known limitations
/// before relying on it for interop.
#[pyclass(name = "Transcoder", unsendable)]
pub struct PyTranscoder {
    inner: bv::Transcoder,
}

#[pymethods]
impl PyTranscoder {
    #[new]
    fn new(from: PyRate, to: PyRate) -> PyResult<Self> {
        let inner = bv::Transcoder::new(from.into(), to.into()).map_err(map_err)?;
        Ok(Self { inner })
    }

    /// Transcode one input frame to the destination rate.
    fn transcode<'py>(&mut self, py: Python<'py>, bits: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
        let out = self.inner.transcode(bits).map_err(map_err)?;
        Ok(PyBytes::new_bound(py, &out))
    }

    fn reset(&mut self) {
        self.inner.reset();
    }
}

// ── halfrate channel-frame toolkit ──────────────────────────────────────
// The bit-field layer below the PCM<->wire façade: the four info vectors
// u0..u3, the FEC code vectors c0..c3, the deprioritized b0..b8 voice
// parameter fields, and the natural (AMBE_d) no-FEC byte order. This is the
// seam a DMR or NXDN consumer uses, supplying its own interleave.

fn require_len(bytes: &[u8], n: usize, what: &str) -> PyResult<()> {
    if bytes.len() != n {
        return Err(PyValueError::new_err(format!(
            "{what}: expected {n} bytes, got {}",
            bytes.len()
        )));
    }
    Ok(())
}

/// Nine voice-parameter fields `b̂₀..b̂₈` recovered from a 9-byte FEC frame.
#[pyfunction]
fn fields_from_fec(bytes: &[u8]) -> PyResult<Vec<u16>> {
    require_len(bytes, 9, "fields_from_fec")?;
    Ok(hrf::fields_from_fec(bytes).to_vec())
}

/// Nine voice-parameter fields `b̂₀..b̂₈` recovered from a 7-byte natural /
/// AMBE_d no-FEC frame.
#[pyfunction]
fn fields_from_natural(bytes: &[u8]) -> PyResult<Vec<u16>> {
    require_len(bytes, 7, "fields_from_natural")?;
    Ok(hrf::fields_from_natural(bytes).to_vec())
}

/// Pack four info vectors `û₀..û₃` into 7 bytes in natural / AMBE_d order.
#[pyfunction]
fn pack_natural<'py>(py: Python<'py>, info: [u16; 4]) -> Bound<'py, PyBytes> {
    PyBytes::new_bound(py, &hrf::pack_natural(&info))
}

/// Unpack 7 natural / AMBE_d bytes into the four info vectors `û₀..û₃`.
#[pyfunction]
fn unpack_natural(bytes: &[u8]) -> PyResult<Vec<u16>> {
    require_len(bytes, 7, "unpack_natural")?;
    Ok(hrf::unpack_natural(bytes).to_vec())
}

/// Map the nine voice-parameter fields onto the four info vectors.
#[pyfunction]
fn prioritize(b: [u16; 9]) -> Vec<u16> {
    hrp::prioritize(&b).to_vec()
}

/// Map the four info vectors back onto the nine voice-parameter fields.
#[pyfunction]
fn deprioritize(u: [u16; 4]) -> Vec<u16> {
    hrp::deprioritize(&u).to_vec()
}

/// FEC-encode four info vectors to the 36 on-air dibits.
#[pyfunction]
fn encode_frame<'py>(py: Python<'py>, info: [u16; 4]) -> Bound<'py, PyBytes> {
    PyBytes::new_bound(py, &hrf::encode_frame(&info))
}

/// FEC-encode four info vectors to the four code vectors `c₀..c₃`, skipping
/// the P25 Annex-S interleave. This is the seam DMR and NXDN enter at.
#[pyfunction]
fn encode_code_vectors(info: [u16; 4]) -> Vec<u32> {
    hrf::encode_code_vectors(&info).to_vec()
}

fn register_halfrate(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new_bound(parent.py(), "halfrate")?;
    m.add_function(wrap_pyfunction!(fields_from_fec, &m)?)?;
    m.add_function(wrap_pyfunction!(fields_from_natural, &m)?)?;
    m.add_function(wrap_pyfunction!(pack_natural, &m)?)?;
    m.add_function(wrap_pyfunction!(unpack_natural, &m)?)?;
    m.add_function(wrap_pyfunction!(prioritize, &m)?)?;
    m.add_function(wrap_pyfunction!(deprioritize, &m)?)?;
    m.add_function(wrap_pyfunction!(encode_frame, &m)?)?;
    m.add_function(wrap_pyfunction!(encode_code_vectors, &m)?)?;
    m.add("INFO_WIDTHS", hrf::INFO_WIDTHS.to_vec())?;
    m.add("CODE_WIDTHS", hrf::CODE_WIDTHS.to_vec())?;
    m.add("INFO_BITS_TOTAL", hrf::INFO_BITS_TOTAL)?;
    m.add("DIBITS_PER_FRAME", hrf::DIBITS_PER_FRAME)?;
    m.add("SOFT_BITS", hrf::SOFT_BITS)?;
    m.add("PARAM_COUNT", hrp::PARAM_COUNT)?;
    m.add("PARAM_WIDTHS", hrp::PARAM_WIDTHS.to_vec())?;
    m.add("VECTOR_WIDTHS", hrp::VECTOR_WIDTHS.to_vec())?;
    parent.add_submodule(&m)?;
    // `add_submodule` does not register in `sys.modules`, so
    // `from blip25_vocoder._blip25_vocoder.halfrate import ...` would fail
    // without this.
    parent
        .py()
        .import_bound("sys")?
        .getattr("modules")?
        .set_item("blip25_vocoder._blip25_vocoder.halfrate", &m)?;
    Ok(())
}

// ── fullrate channel-frame toolkit ──────────────────────────────────────
// The peer of `halfrate`: the eight info vectors b̂₀..b̂₇ and the 72 on-air
// dibits of a P25 Phase 1 frame.

/// FEC-encode eight info vectors to the 72 on-air dibits.
///
/// The Rust name is disambiguated from the half-rate function of the same
/// purpose; on the Python side the two live in separate submodules and both
/// are called `encode_frame`.
#[pyfunction]
#[pyo3(name = "encode_frame")]
fn fr_encode_frame<'py>(py: Python<'py>, info: [u16; 8]) -> Bound<'py, PyBytes> {
    PyBytes::new_bound(py, &frf::encode_frame(&info))
}

/// Strip the FEC layer from an 18-byte on-air frame, returning the 11-byte
/// info-only payload — the bytes P25 encryption operates on.
#[pyfunction]
fn fec_to_info_bytes<'py>(py: Python<'py>, frame: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
    require_len(frame, 18, "fec_to_info_bytes")?;
    let arr: &[u8; 18] = frame.try_into().expect("length checked above");
    Ok(PyBytes::new_bound(
        py,
        &bv::full_rate_fec_to_info_bytes(arr),
    ))
}

fn register_fullrate(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new_bound(parent.py(), "fullrate")?;
    m.add_function(wrap_pyfunction!(fr_encode_frame, &m)?)?;
    m.add_function(wrap_pyfunction!(fec_to_info_bytes, &m)?)?;
    m.add("INFO_WIDTHS", frf::INFO_WIDTHS.to_vec())?;
    m.add("CODE_WIDTHS", frf::CODE_WIDTHS.to_vec())?;
    m.add("INFO_BITS_TOTAL", frf::INFO_BITS_TOTAL)?;
    parent.add_submodule(&m)?;
    parent
        .py()
        .import_bound("sys")?
        .getattr("modules")?
        .set_item("blip25_vocoder._blip25_vocoder.fullrate", &m)?;
    Ok(())
}

#[pymodule]
fn _blip25_vocoder(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("FRAME_SAMPLES", bv::FRAME_SAMPLES)?;
    m.add_class::<PyRate>()?;
    m.add_class::<PyEnhancementMode>()?;
    m.add_class::<PyDisposition>()?;
    m.add_class::<PyFrameStatus>()?;
    m.add_class::<PyVocoder>()?;
    m.add_class::<PyLiveEncoder>()?;
    m.add_class::<PyLiveDecoder>()?;
    m.add_class::<PyTranscoder>()?;
    register_halfrate(m)?;
    register_fullrate(m)?;
    Ok(())
}
