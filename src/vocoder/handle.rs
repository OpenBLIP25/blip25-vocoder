//! [`Vocoder`]: one channel's codec state behind one rate's wire format.

use core::fmt;

use super::error::front;
use super::stream::{DecodeSoftStream, DecodeStream, EncodeStream};
use super::wire::{self, Codec, Info, Payload, MAX_PAYLOAD_BITS};
use super::{
    AnalysisStats, DecodeStats, FrameDisposition, FrameStats, FrameStatus, Rate, VocoderError,
    FRAME_SAMPLES, MAX_FRAME_BYTES,
};
use crate::engine::{Decoder, Encoder};
use crate::enhancement::{self, EnhancementMode, EnhancementState};
use crate::mbe_params::MbeParams;
use crate::{fullrate, halfrate};

/// The one sample rate the codec runs at, as the enhancement chain wants it.
const SAMPLE_RATE_HZ: f32 = crate::mbe_params::SAMPLE_RATE_HZ as f32;

/// One codec channel: the engine plus one rate's wire layer.
///
/// A `Vocoder` holds both an encoder and a decoder, each with its own state,
/// so one handle serves one direction of a channel or both. The two never
/// interact; a consumer that keeps transmit and receive on separate handles
/// loses nothing.
///
/// Every per-frame operation comes in two forms. The `_into` form writes to a
/// buffer the caller owns and never touches the heap; the plain form returns a
/// fresh `Vec` and is a thin wrapper over it.
///
/// | Operation | Allocating | Caller's buffer |
/// |---|---|---|
/// | PCM → wire frame | [`encode_pcm`](Self::encode_pcm) | [`encode_into`](Self::encode_into) |
/// | PCM → info vectors | [`encode_info`](Self::encode_info) | [`encode_info_into`](Self::encode_info_into) |
/// | wire frame → PCM | [`decode_bits`](Self::decode_bits) | [`decode_into`](Self::decode_into) |
/// | wire frame + status → PCM | [`decode_bits_with_status`](Self::decode_bits_with_status) | [`decode_with_status_into`](Self::decode_with_status_into) |
/// | info vectors → PCM | [`decode_info`](Self::decode_info) | [`decode_info_into`](Self::decode_info_into) |
/// | LLRs → PCM | [`decode_soft`](Self::decode_soft) | [`decode_soft_into`](Self::decode_soft_into) |
///
/// The handle is `Send` but takes `&mut self` for every frame: one channel,
/// one thread at a time.
pub struct Vocoder {
    rate: Rate,
    encoder: Encoder,
    decoder: Decoder,
    last_stats: FrameStats,
    /// The post-decode filter chain. [`EnhancementMode::None`] unless the
    /// caller opts in, which leaves decoded PCM exactly as the engine made it.
    enhancement: EnhancementMode,
    enhancement_state: EnhancementState,
    /// Dequantizer state for [`AnalysisStats::params`].
    readback: ParamReadback,
}

impl Vocoder {
    /// Open a channel at `rate`, all state cold and enhancement off.
    #[must_use]
    pub fn new(rate: Rate) -> Self {
        let mode = rate.codec().mode();
        Self {
            rate,
            encoder: Encoder::new(mode),
            decoder: Decoder::new(mode),
            last_stats: FrameStats::default(),
            enhancement: EnhancementMode::None,
            enhancement_state: EnhancementState::default(),
            readback: ParamReadback::new(rate.codec()),
        }
    }

    /// Start a [`VocoderBuilder`] for this rate.
    #[inline]
    pub fn builder(rate: Rate) -> VocoderBuilder {
        VocoderBuilder::new(rate)
    }

    /// Configure the post-decode enhancement chain.
    ///
    /// Off by default ([`EnhancementMode::None`]), which leaves decoded PCM
    /// exactly as the codec produced it. With [`EnhancementMode::Classical`]
    /// every decoded frame passes through the chain described in
    /// [`crate::enhancement`] before a decode call returns.
    ///
    /// Setting a mode clears the chain's running state — filter delay lines,
    /// compressor envelope, pending fade — so the new mode starts clean. The
    /// mode itself is configuration and survives [`Self::reset`].
    pub fn set_enhancement(&mut self, mode: EnhancementMode) {
        self.enhancement = mode;
        self.enhancement_state = EnhancementState::default();
    }

    /// The configured enhancement mode.
    #[inline]
    #[must_use]
    pub fn enhancement(&self) -> &EnhancementMode {
        &self.enhancement
    }

    /// The rate this channel was built at. It cannot change: build a new
    /// [`Vocoder`] to switch rates, or a [`Transcoder`](super::Transcoder) to
    /// bridge two.
    #[inline]
    #[must_use]
    pub fn rate(&self) -> Rate {
        self.rate
    }

    /// PCM samples per frame, in and out: always [`FRAME_SAMPLES`].
    #[inline]
    #[must_use]
    pub fn frame_samples(&self) -> usize {
        self.rate.frame_samples()
    }

    /// Bytes per wire frame at this channel's rate. See [`Rate::frame_bytes`].
    #[inline]
    #[must_use]
    pub fn frame_bytes(&self) -> usize {
        self.rate.frame_bytes()
    }

    /// Bytes per wire frame at this channel's rate.
    ///
    /// The same as [`Self::frame_bytes`], which is the better name: the count
    /// covers the info-only rates too, whose frames carry no FEC.
    #[inline]
    #[must_use]
    pub fn fec_frame_bytes(&self) -> usize {
        self.frame_bytes()
    }

    /// LLRs per frame for [`Self::decode_soft`], or `None` at the info-only
    /// rates. See [`Rate::soft_frame_bits`].
    #[inline]
    #[must_use]
    pub fn soft_frame_bits(&self) -> Option<usize> {
        self.rate.soft_frame_bits()
    }

    /// Statistics from the most recent frame in each direction. Both sides are
    /// `None` until a frame has gone that way.
    #[inline]
    #[must_use]
    pub fn last_stats(&self) -> &FrameStats {
        &self.last_stats
    }

    /// Return the channel to the state [`Self::new`] left it in: encoder,
    /// decoder, enhancement filters and last-frame stats. The configured
    /// enhancement mode is kept.
    pub fn reset(&mut self) {
        self.encoder.reset();
        self.decoder.reset();
        self.last_stats = FrameStats::default();
        self.enhancement_state = EnhancementState::default();
        self.readback = ParamReadback::new(self.rate.codec());
    }

    // -- Encode ------------------------------------------------------------

    /// Encode one frame of PCM into the front of `out`, without allocating.
    ///
    /// Returns the [`Self::frame_bytes`] written. `out` may be longer than
    /// that; a buffer of [`MAX_FRAME_BYTES`] fits every rate.
    ///
    /// **Encoding carries one frame of delay**, as the reference does. The
    /// frame a call returns describes the *previous* 20 ms of audio, so the
    /// first frame after construction or [`Self::reset`] describes the
    /// encoder's silent pre-roll, and the last 20 ms of a stream stays inside
    /// the encoder until [`Self::flush_encode`] or
    /// [`Self::flush_encode_into`] pushes it out.
    ///
    /// Each call also updates [`FrameStats::analysis`], which includes
    /// dequantizing the emitted frame for [`AnalysisStats::params`].
    ///
    /// ```rust
    /// use blip25_vocoder::vocoder::{Rate, Vocoder, FRAME_SAMPLES, MAX_FRAME_BYTES};
    ///
    /// let mut tx = Vocoder::new(Rate::HalfRate3600x2450);
    /// let pcm = [0i16; FRAME_SAMPLES];
    /// let mut frame = [0u8; MAX_FRAME_BYTES];
    /// let n = tx.encode_into(&pcm, &mut frame)?;
    /// assert_eq!(n, 9);
    /// # Ok::<(), blip25_vocoder::vocoder::VocoderError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`VocoderError::OutputTooSmall`] if `out` is shorter than one frame.
    /// The encoder has then not consumed `pcm`.
    pub fn encode_into(
        &mut self,
        pcm: &[i16; FRAME_SAMPLES],
        out: &mut [u8],
    ) -> Result<usize, VocoderError> {
        let n = self.frame_bytes();
        let frame = front(out, n)?;
        self.encode_exact(pcm, frame);
        Ok(n)
    }

    /// Encode one frame of PCM into a freshly allocated wire frame of
    /// [`Self::frame_bytes`] bytes.
    ///
    /// The allocating form of [`Self::encode_into`], which documents the
    /// one-frame delay.
    ///
    /// # Errors
    ///
    /// [`VocoderError::WrongPcmLength`] unless `pcm` is exactly
    /// [`FRAME_SAMPLES`] long.
    pub fn encode_pcm(&mut self, pcm: &[i16]) -> Result<Vec<u8>, VocoderError> {
        Ok(self.encode_frame(one_frame(pcm)?))
    }

    /// Encode one frame of PCM to **info vectors** in the front of `out`,
    /// stopping short of any wire format and without allocating.
    ///
    /// The transmit mirror of [`Self::decode_info_into`], for a sender that
    /// owns everything below the codec — a subscriber radio or a dispatch
    /// console that has to encrypt. Encryption applies to these parameter
    /// bits, with FEC wrapped around the ciphertext afterwards, so such a
    /// sender needs the vectors before any packing has happened.
    ///
    /// Returns the [`Rate::info_vector_count`] written — 8 for full-rate IMBE
    /// (`û₀..û₇`), 4 for the half-rate AMBE+2 codec (`û₀..û₃`) — each vector
    /// already prioritized and masked to its field width. From there, encrypt
    /// if you need to, then apply your own FEC and interleave
    /// ([`crate::halfrate::frame::encode_code_vectors`] is the shared
    /// half-rate FEC core) or serialize with [`crate::halfrate::pack_natural`].
    ///
    /// The FEC-bearing and info-only rates of one codec produce the same
    /// vectors here; the rate only selects the codec. The one-frame delay of
    /// [`Self::encode_into`] applies.
    ///
    /// # Errors
    ///
    /// [`VocoderError::OutputTooSmall`] if `out` is shorter than
    /// [`Rate::info_vector_count`]; [`MAX_INFO_VECTORS`](super::MAX_INFO_VECTORS)
    /// fits every rate. The encoder has then not consumed `pcm`.
    pub fn encode_info_into(
        &mut self,
        pcm: &[i16; FRAME_SAMPLES],
        out: &mut [u16],
    ) -> Result<usize, VocoderError> {
        let n = self.rate.info_vector_count();
        let vectors = front(out, n)?;
        vectors.copy_from_slice(self.analyse(pcm).as_slice());
        Ok(n)
    }

    /// Encode one frame of PCM to a freshly allocated `Vec` of
    /// [`Rate::info_vector_count`] info vectors.
    ///
    /// The allocating form of [`Self::encode_info_into`].
    ///
    /// ```rust
    /// use blip25_vocoder::vocoder::{Rate, Vocoder};
    ///
    /// let mut tx = Vocoder::new(Rate::HalfRate3600x2450);
    /// let pcm = [0i16; 160];
    /// let info = tx.encode_info(&pcm)?;
    /// assert_eq!(info.len(), 4);
    ///
    /// // Encrypt here, then apply your protocol's FEC and interleave.
    /// let vectors: [u16; 4] = info.try_into().expect("4 at this rate");
    /// let _code = blip25_vocoder::halfrate::frame::encode_code_vectors(&vectors);
    /// # Ok::<(), blip25_vocoder::vocoder::VocoderError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`VocoderError::WrongPcmLength`] unless `pcm` is exactly
    /// [`FRAME_SAMPLES`] long.
    pub fn encode_info(&mut self, pcm: &[i16]) -> Result<Vec<u16>, VocoderError> {
        Ok(self.analyse(one_frame(pcm)?).as_slice().to_vec())
    }

    /// Push the encoder's held frame into the front of `out` at end of
    /// stream, without allocating.
    ///
    /// Feeds one frame of silence so the last real frame of audio emerges.
    /// Call it once after the final [`Self::encode_into`], or the trailing
    /// 20 ms is lost. Returns the [`Self::frame_bytes`] written.
    ///
    /// # Errors
    ///
    /// [`VocoderError::OutputTooSmall`] if `out` is shorter than one frame.
    pub fn flush_encode_into(&mut self, out: &mut [u8]) -> Result<usize, VocoderError> {
        self.encode_into(&[0; FRAME_SAMPLES], out)
    }

    /// Push the encoder's held frame out at end of stream.
    ///
    /// The allocating form of [`Self::flush_encode_into`]. The returned `Vec`
    /// always holds exactly one frame.
    pub fn flush_encode(&mut self) -> Vec<Vec<u8>> {
        vec![self.encode_frame(&[0; FRAME_SAMPLES])]
    }

    /// Encode a whole PCM buffer on a **fresh channel** at this handle's rate.
    ///
    /// This does not use — or change — the state of the handle it is called
    /// on; `self` supplies only the rate. It builds a new `Vocoder`, encodes
    /// `pcm` through it frame by frame, flushes, and drops it. For audio that
    /// continues a stream this handle has already been encoding, call
    /// [`Self::encode_pcm`] per frame instead.
    ///
    /// `pcm` may be any length; a trailing partial frame is zero-padded. The
    /// result is one wire frame per 20 ms of input plus the flush frame —
    /// `ceil(len / 160) + 1` in all, the first describing the silent pre-roll
    /// and the last carrying the final 20 ms out of the encoder's one-frame
    /// delay. Empty input yields no frames at all.
    ///
    /// The frames are byte-identical to those of
    /// [`LiveEncoder`](super::LiveEncoder), or of per-frame
    /// [`Self::encode_pcm`] calls followed by [`Self::flush_encode`], on a
    /// channel in its power-on state.
    #[must_use]
    pub fn encode(&self, pcm: &[i16]) -> Vec<Vec<u8>> {
        if pcm.is_empty() {
            return Vec::new();
        }
        let mut fresh = Vocoder::new(self.rate);
        let mut frames = Vec::with_capacity(pcm.len().div_ceil(FRAME_SAMPLES) + 1);
        let mut frame = [0; FRAME_SAMPLES];
        for chunk in pcm.chunks(FRAME_SAMPLES) {
            frame[..chunk.len()].copy_from_slice(chunk);
            frame[chunk.len()..].fill(0);
            frames.push(fresh.encode_frame(&frame));
        }
        frames.push(fresh.encode_frame(&[0; FRAME_SAMPLES]));
        frames
    }

    /// Encode one frame into a wire frame allocated to fit it.
    fn encode_frame(&mut self, pcm: &[i16; FRAME_SAMPLES]) -> Vec<u8> {
        let mut frame = vec![0; self.frame_bytes()];
        self.encode_exact(pcm, &mut frame);
        frame
    }

    /// Encode one frame into a buffer exactly one wire frame long.
    fn encode_exact(&mut self, pcm: &[i16; FRAME_SAMPLES], frame: &mut [u8]) {
        let info = self.analyse(pcm);
        wire::pack(&info, self.rate.has_fec(), frame);
    }

    /// Run the engine's analysis over one frame, record its stats, and return
    /// the info vectors it emitted.
    fn analyse(&mut self, pcm: &[i16; FRAME_SAMPLES]) -> Info {
        let codec = self.rate.codec();
        let mut payload: Payload = [0; MAX_PAYLOAD_BITS];
        let bits = codec.mode().payload_bits();
        let frame = self.encoder.encode(pcm, &mut payload[..bits]);
        let info = Info::from_payload(codec, &payload);
        self.last_stats.analysis = Some(AnalysisStats {
            disposition: FrameDisposition::of(frame),
            params: self.readback.read(&info),
        });
        info
    }

    // -- Decode ------------------------------------------------------------

    /// Decode one wire frame into `pcm`, without allocating.
    ///
    /// `frame` must be exactly [`Self::frame_bytes`] long. Any enhancement
    /// configured with [`Self::set_enhancement`] has been applied to `pcm` by
    /// the time this returns, and [`FrameStats::decode`] describes the frame.
    ///
    /// At the FEC-bearing rates the error counts this crate's FEC measured
    /// drive the codec's concealment, and a half-rate frame whose leading code
    /// vector is beyond repair is concealed rather than synthesised. At the info-only
    /// rates there is no FEC to measure anything, so every frame is treated as
    /// clean — right for storage, wrong for a live link, where
    /// [`Self::decode_with_status_into`] should carry what the upstream FEC
    /// found.
    ///
    /// ```rust
    /// use blip25_vocoder::vocoder::{Rate, Vocoder, FRAME_SAMPLES};
    ///
    /// let mut rx = Vocoder::new(Rate::FullRate7200x4400);
    /// let mut pcm = [0i16; FRAME_SAMPLES];
    /// rx.decode_into(&[0u8; 18], &mut pcm)?;
    /// # Ok::<(), blip25_vocoder::vocoder::VocoderError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`VocoderError::WrongBitsLength`] unless `frame` is one frame long.
    pub fn decode_into(
        &mut self,
        frame: &[u8],
        pcm: &mut [i16; FRAME_SAMPLES],
    ) -> Result<(), VocoderError> {
        self.decode_wire(frame, None, pcm)
    }

    /// Decode one wire frame into a freshly allocated frame of PCM.
    ///
    /// The allocating form of [`Self::decode_into`]: `bits` must be exactly
    /// [`Self::frame_bytes`] long and the result is [`FRAME_SAMPLES`] samples.
    ///
    /// # Errors
    ///
    /// [`VocoderError::WrongBitsLength`] unless `bits` is one frame long.
    pub fn decode_bits(&mut self, bits: &[u8]) -> Result<Vec<i16>, VocoderError> {
        let mut pcm = [0; FRAME_SAMPLES];
        self.decode_into(bits, &mut pcm)?;
        Ok(pcm.to_vec())
    }

    /// Decode one wire frame into `pcm`, telling the codec how badly **your**
    /// FEC layer had to work on it. Does not allocate.
    ///
    /// Use this whenever the FEC was stripped upstream — the normal case on an
    /// encrypted link, where decryption sits between the FEC layer and the
    /// codec, so the frame reaches an info-only rate
    /// ([`Rate::FullRate4400x4400`], [`Rate::HalfRate2450x2450`]) with its
    /// channel history already discarded.
    ///
    /// The status is not advisory: it drives error concealment inside the
    /// codec. [`Self::decode_into`] at an info-only rate claims every frame
    /// arrived perfect, which switches concealment off exactly when a
    /// degrading channel needs it. Pass what your FEC layer measured:
    ///
    /// - [`FrameStatus::new`] with the corrected-error count for a frame that
    ///   came through (it clamps into the codec's live `0..=15` band).
    /// - [`FrameStatus::LOST`] for one the FEC could not recover — hold the
    ///   previous frame and fade.
    ///
    /// At the FEC-bearing rates the supplied status **replaces** what this
    /// crate's own wire layer measured, on the assumption that a caller
    /// passing one knows something the local FEC decode does not.
    ///
    /// [`DecodeStats::epsilon_0`] and [`DecodeStats::epsilon_t`] go on
    /// reporting what *this* crate's FEC layer did, so they stay zero at the
    /// info-only rates however severe the status.
    ///
    /// # Errors
    ///
    /// [`VocoderError::WrongBitsLength`] unless `frame` is one frame long.
    pub fn decode_with_status_into(
        &mut self,
        frame: &[u8],
        status: FrameStatus,
        pcm: &mut [i16; FRAME_SAMPLES],
    ) -> Result<(), VocoderError> {
        self.decode_wire(frame, Some(status), pcm)
    }

    /// Decode one wire frame with a caller-supplied [`FrameStatus`] into a
    /// freshly allocated frame of PCM.
    ///
    /// The allocating form of [`Self::decode_with_status_into`], which says
    /// when to use it and what to pass.
    ///
    /// ```rust
    /// use blip25_vocoder::vocoder::{FrameStatus, Rate, Vocoder};
    ///
    /// // FEC stripped upstream: a 7-byte half-rate info frame, plus the error
    /// // count the upstream FEC layer reported for it.
    /// let mut rx = Vocoder::new(Rate::HalfRate2450x2450);
    /// let frame = [0u8; 7];
    /// let pcm = rx.decode_bits_with_status(&frame, FrameStatus::new(9, false))?;
    /// assert_eq!(pcm.len(), 160);
    ///
    /// // A frame the FEC could not recover at all.
    /// let pcm = rx.decode_bits_with_status(&frame, FrameStatus::LOST)?;
    /// assert_eq!(pcm.len(), 160);
    /// # Ok::<(), blip25_vocoder::vocoder::VocoderError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`VocoderError::WrongBitsLength`] unless `bits` is one frame long.
    pub fn decode_bits_with_status(
        &mut self,
        bits: &[u8],
        status: FrameStatus,
    ) -> Result<Vec<i16>, VocoderError> {
        let mut pcm = [0; FRAME_SAMPLES];
        self.decode_with_status_into(bits, status, &mut pcm)?;
        Ok(pcm.to_vec())
    }

    /// Decode into `pcm` from **info vectors you already recovered**, skipping
    /// the wire layer entirely. Does not allocate.
    ///
    /// This is the entry point for a receiver whose FEC layer lives upstream —
    /// which on an encrypted link is every receiver, since decryption sits
    /// between the FEC and the codec. Your deinterleave and FEC produce the
    /// info vectors; you decrypt them; you pass them here. Nothing is packed
    /// to a wire format and unpacked again on the way in.
    ///
    /// `info` must hold exactly [`Rate::info_vector_count`] values — 8 for
    /// full-rate IMBE, 4 for the half-rate AMBE+2 codec — each within its
    /// field width. They are used as given: no FEC, no grid validation.
    ///
    /// `status` is required, because a caller holding info vectors is by
    /// definition the party that ran the FEC and the only one who knows how it
    /// went. Pass [`FrameStatus::new`] with the corrected-error count,
    /// [`FrameStatus::LOST`] for a frame the FEC could not recover or that
    /// never arrived, or [`FrameStatus::CLEAN`] when it did arrive intact.
    /// The status drives concealment inside the codec; claiming `CLEAN` on a
    /// damaged stream switches concealment off exactly when it is needed.
    ///
    /// Call this for **every** frame slot, in order, including ones you are
    /// skipping — the codec is stateful in both spectral envelope and phase,
    /// so a missed frame desynchronises everything after it. For a slot with
    /// no usable data pass any info and [`FrameStatus::LOST`]: the payload is
    /// ignored and the previous frame is held and faded.
    ///
    /// # Errors
    ///
    /// [`VocoderError::WrongInfoLength`] unless `info` holds one frame's
    /// vectors.
    pub fn decode_info_into(
        &mut self,
        info: &[u16],
        status: FrameStatus,
        pcm: &mut [i16; FRAME_SAMPLES],
    ) -> Result<(), VocoderError> {
        let info = Info::from_slice(self.rate.codec(), info).ok_or_else(|| {
            VocoderError::WrongInfoLength {
                expected: self.rate.info_vector_count(),
                got: info.len(),
            }
        })?;
        // No FEC ran here, so there are no local error counts to report; the
        // status the caller supplied is what reaches the engine.
        self.synthesise(&info, status, 0, 0, pcm);
        Ok(())
    }

    /// Decode from info vectors into a freshly allocated frame of PCM.
    ///
    /// The allocating form of [`Self::decode_info_into`], which says what to
    /// pass and why every frame slot needs a call.
    ///
    /// ```rust
    /// use blip25_vocoder::vocoder::{FrameStatus, Rate, Vocoder};
    ///
    /// let mut rx = Vocoder::new(Rate::HalfRate2450x2450);
    /// assert_eq!(Rate::HalfRate2450x2450.info_vector_count(), 4);
    ///
    /// // A frame whose FEC corrected 5 bit errors.
    /// let info = [0x123u16, 0x456, 0x1FF, 0x2ABC];
    /// let pcm = rx.decode_info(&info, FrameStatus::new(5, false))?;
    /// assert_eq!(pcm.len(), 160);
    ///
    /// // A slot with nothing usable: still call, so the codec stays in step.
    /// let pcm = rx.decode_info(&info, FrameStatus::LOST)?;
    /// assert_eq!(pcm.len(), 160);
    /// # Ok::<(), blip25_vocoder::vocoder::VocoderError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`VocoderError::WrongInfoLength`] unless `info` holds one frame's
    /// vectors.
    pub fn decode_info(
        &mut self,
        info: &[u16],
        status: FrameStatus,
    ) -> Result<Vec<i16>, VocoderError> {
        let mut pcm = [0; FRAME_SAMPLES];
        self.decode_info_into(info, status, &mut pcm)?;
        Ok(pcm.to_vec())
    }

    /// Decode one frame into `pcm` from **soft-decision** channel bits (LLRs)
    /// instead of hard bytes.
    ///
    /// This call adds no allocation of its own, but unlike the other `_into`
    /// forms it is not allocation-free: the soft FEC decoder underneath
    /// builds a short work list on the heap for each code vector.
    ///
    /// `llrs` holds one signed value per FEC channel bit — sign is the hard
    /// decision, magnitude the confidence — in raw frame-bit order, first
    /// transmitted bit first. Its length must equal [`Self::soft_frame_bits`]:
    /// 144 at [`Rate::FullRate7200x4400`], 72 at [`Rate::HalfRate3600x2450`].
    /// A demodulator's per-bit confidence maps straight onto this; converting
    /// from a vocoder chip's packed 4-bit soft-decision nibbles is an interop
    /// concern outside this crate.
    ///
    /// The frame goes through this crate's soft Golay/Hamming FEC (Chase-II,
    /// about 2 dB of coding gain over hard slicing). The info vectors that
    /// recovers are then re-encoded to an error-free wire frame and decoded
    /// through [`Self::decode_into`].
    ///
    /// The consequence of that second step is that the codec always sees a
    /// **clean** frame. Whatever the soft FEC had to correct, the error counts
    /// do not reach the codec's concealment, and [`DecodeStats::epsilon_0`]
    /// and [`DecodeStats::epsilon_t`] read zero. Where the soft decoder
    /// recovers the bits that were sent, the audio is identical to a hard
    /// decode of an undamaged frame; where it does not, the wrong bits are
    /// synthesised as they stand.
    ///
    /// # Errors
    ///
    /// [`VocoderError::SoftUnsupported`] at the info-only rates, which have no
    /// FEC to soft-decode; [`VocoderError::WrongSoftLength`] unless `llrs` is
    /// one frame long.
    pub fn decode_soft_into(
        &mut self,
        llrs: &[i8],
        pcm: &mut [i16; FRAME_SAMPLES],
    ) -> Result<(), VocoderError> {
        let info = wire::unpack_soft(self.rate, llrs)?;
        let mut clean = [0; MAX_FRAME_BYTES];
        let clean = &mut clean[..self.frame_bytes()];
        wire::pack(&info, true, clean);
        self.decode_into(clean, pcm)
    }

    /// Decode one frame of LLRs into a freshly allocated frame of PCM.
    ///
    /// The allocating form of [`Self::decode_soft_into`], which describes the
    /// LLR convention and what the codec is told about the frame.
    ///
    /// ```rust
    /// # use blip25_vocoder::vocoder::{Rate, Vocoder};
    /// let mut rx = Vocoder::new(Rate::FullRate7200x4400);
    /// let llrs = [0i8; 144]; // one LLR per channel bit
    /// let pcm = rx.decode_soft(&llrs).unwrap();
    /// assert_eq!(pcm.len(), rx.frame_samples());
    /// ```
    ///
    /// # Errors
    ///
    /// As [`Self::decode_soft_into`].
    pub fn decode_soft(&mut self, llrs: &[i8]) -> Result<Vec<i16>, VocoderError> {
        let mut pcm = [0; FRAME_SAMPLES];
        self.decode_soft_into(llrs, &mut pcm)?;
        Ok(pcm.to_vec())
    }

    /// Strip the wire layer from one frame and synthesise it.
    ///
    /// `upstream` is channel quality the caller measured with its own FEC
    /// layer. When present it wins over anything this crate's wire layer
    /// concluded, because a caller that ran the FEC itself is the only party
    /// that knows.
    fn decode_wire(
        &mut self,
        frame: &[u8],
        upstream: Option<FrameStatus>,
        pcm: &mut [i16; FRAME_SAMPLES],
    ) -> Result<(), VocoderError> {
        if frame.len() != self.frame_bytes() {
            return Err(VocoderError::WrongBitsLength {
                expected: self.frame_bytes(),
                got: frame.len(),
            });
        }
        let wire::Unpacked {
            info,
            epsilon_0,
            epsilon_t,
        } = wire::unpack(self.rate, frame);
        // An uncorrectable leading code vector means the info bits cannot be
        // trusted at all, so the frame is reported lost — hold the previous
        // one and fade — instead of being synthesised from bits the FEC could
        // not vouch for. That is the BABA-A §4.1 repeat trigger. Only the
        // half-rate wire can raise it: its `c̃₀` is extended Golay [24, 12],
        // which detects four errors and says so, while every IMBE vector is
        // Golay [23, 12] or Hamming [15, 11], perfect codes that always return
        // an answer.
        //
        // Otherwise the frame's total error count is the severity.
        // `FrameStatus::new` clamps it into the engine's live 0..=15 band; a
        // saturated count passed through raw would land in the range the
        // engine ignores and switch concealment off on the worst frames.
        let status = match upstream {
            Some(supplied) => supplied,
            None if epsilon_0 == u8::MAX => FrameStatus::LOST,
            None => FrameStatus::new(u32::from(epsilon_t), false),
        };
        self.synthesise(&info, status, epsilon_0, epsilon_t, pcm);
        Ok(())
    }

    /// Drive the engine's synthesis from info vectors, run the enhancement
    /// chain over the result, and record the frame's stats.
    fn synthesise(
        &mut self,
        info: &Info,
        status: FrameStatus,
        epsilon_0: u8,
        epsilon_t: u8,
        pcm: &mut [i16; FRAME_SAMPLES],
    ) {
        let mut payload: Payload = [0; MAX_PAYLOAD_BITS];
        let bits = info.write_payload(&mut payload);
        let frame = self
            .decoder
            .decode_with_status(&payload[..bits], status, pcm);

        // The enhancement chain fades in the first frame decoded after a
        // concealed one, so it is told about the frame before this one.
        let previous_was_decoded = self
            .last_stats
            .decode
            .is_none_or(|previous| previous.disposition.is_decoded());
        enhancement::apply(
            &self.enhancement,
            &mut self.enhancement_state,
            pcm,
            SAMPLE_RATE_HZ,
            previous_was_decoded,
        );

        self.last_stats.decode = Some(DecodeStats {
            epsilon_0,
            epsilon_t,
            disposition: FrameDisposition::of(frame),
        });
    }

    // -- Streams -----------------------------------------------------------

    /// Encode a PCM slice of any length as a stream of wire frames.
    ///
    /// The iterator yields one `Result<Vec<u8>, _>` per whole 160-sample frame
    /// and drops a trailing partial frame. Pad to a multiple of
    /// [`FRAME_SAMPLES`] if every sample must be encoded, and call
    /// [`Self::flush_encode`] afterwards for the frame the encoder holds.
    ///
    /// State advances exactly as it would across per-frame
    /// [`Self::encode_pcm`] calls.
    ///
    /// ```rust
    /// # use blip25_vocoder::vocoder::{Rate, Vocoder};
    /// # let pcm: Vec<i16> = vec![0; 160 * 5];
    /// let mut tx = Vocoder::new(Rate::FullRate7200x4400);
    /// let bits: Result<Vec<Vec<u8>>, _> = tx.encode_stream(&pcm).collect();
    /// assert_eq!(bits.unwrap().len(), 5);
    /// ```
    pub fn encode_stream<'a>(&'a mut self, pcm: &'a [i16]) -> EncodeStream<'a> {
        EncodeStream::new(self, pcm)
    }

    /// Decode a wire byte slice of any length as a stream of PCM frames.
    ///
    /// The iterator yields one `Result<Vec<i16>, _>` per whole
    /// [`Self::frame_bytes`] of input and drops a trailing partial frame.
    ///
    /// ```rust
    /// # use blip25_vocoder::vocoder::{Rate, Vocoder};
    /// # let bits: Vec<u8> = vec![0; 18 * 5];
    /// let mut rx = Vocoder::new(Rate::FullRate7200x4400);
    /// let pcm_frames: Result<Vec<Vec<i16>>, _> = rx.decode_stream(&bits).collect();
    /// assert_eq!(pcm_frames.unwrap().len(), 5);
    /// ```
    pub fn decode_stream<'a>(&'a mut self, bits: &'a [u8]) -> DecodeStream<'a> {
        DecodeStream::new(self, bits)
    }

    /// Decode a soft-decision LLR slice of any length as a stream of PCM
    /// frames — the soft counterpart of [`Self::decode_stream`].
    ///
    /// The iterator yields one `Result<Vec<i16>, _>` per whole
    /// [`Self::soft_frame_bits`] of input, decoded with [`Self::decode_soft`],
    /// and drops a trailing partial frame. At the info-only rates, which have
    /// no soft frame, the stream is empty; call [`Self::decode_soft`] directly
    /// to get the explicit [`VocoderError::SoftUnsupported`].
    ///
    /// ```rust
    /// # use blip25_vocoder::vocoder::{Rate, Vocoder};
    /// # let llrs: Vec<i8> = vec![0; 144 * 5];
    /// let mut rx = Vocoder::new(Rate::FullRate7200x4400);
    /// let frames: Result<Vec<Vec<i16>>, _> = rx.decode_stream_soft(&llrs).collect();
    /// assert_eq!(frames.unwrap().len(), 5);
    /// ```
    pub fn decode_stream_soft<'a>(&'a mut self, llrs: &'a [i8]) -> DecodeSoftStream<'a> {
        DecodeSoftStream::new(self, llrs)
    }
}

impl fmt::Debug for Vocoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Vocoder")
            .field("rate", &self.rate)
            .field("enhancement", &self.enhancement)
            .finish_non_exhaustive()
    }
}

/// View a PCM slice as one frame, or report its length.
fn one_frame(pcm: &[i16]) -> Result<&[i16; FRAME_SAMPLES], VocoderError> {
    pcm.try_into().map_err(|_| VocoderError::WrongPcmLength {
        expected: FRAME_SAMPLES,
        got: pcm.len(),
    })
}

/// Dequantizer state for recovering the parameters an encoded frame carries.
///
/// The dequantizers are stateful — log-amplitude prediction, the previous
/// frame's `L` and gain — so reading the parameters back out of emitted frames
/// means walking every frame in order, exactly as a receiver would.
enum ParamReadback {
    Imbe(Box<fullrate::dequantize::DecoderState>),
    AmbePlus2(Box<halfrate::dequantize::DecoderState>),
}

impl ParamReadback {
    fn new(codec: Codec) -> Self {
        match codec {
            Codec::Imbe => Self::Imbe(Box::default()),
            Codec::AmbePlus2 => Self::AmbePlus2(Box::default()),
        }
    }

    fn read(&mut self, info: &Info) -> Option<MbeParams> {
        match (self, info) {
            (Self::Imbe(state), Info::Imbe(u)) => fullrate::dequantize::dequantize(u, state).ok(),
            (Self::AmbePlus2(state), Info::AmbePlus2(u)) => {
                halfrate::dequantize::dequantize(u, state).ok()
            }
            // Both sides are built from the one rate, so the codecs always
            // match.
            _ => None,
        }
    }
}

/// Fluent construction of a [`Vocoder`]: the rate and the optional post-decode
/// enhancement chain in one expression.
///
/// ```rust
/// use blip25_vocoder::enhancement::{ClassicalConfig, EnhancementMode};
/// use blip25_vocoder::vocoder::{Rate, Vocoder};
///
/// let rx = Vocoder::builder(Rate::HalfRate3600x2450)
///     .enhancement(EnhancementMode::Classical(ClassicalConfig::default()))
///     .build();
/// assert_eq!(rx.rate(), Rate::HalfRate3600x2450);
/// ```
#[derive(Clone, Debug)]
#[must_use = "a builder does nothing until `build` is called"]
pub struct VocoderBuilder {
    rate: Rate,
    enhancement: EnhancementMode,
}

impl VocoderBuilder {
    /// Start a builder at `rate` with enhancement off.
    #[inline]
    pub fn new(rate: Rate) -> Self {
        Self {
            rate,
            enhancement: EnhancementMode::None,
        }
    }

    /// Set the post-decode enhancement chain. See
    /// [`Vocoder::set_enhancement`].
    #[inline]
    pub fn enhancement(mut self, mode: EnhancementMode) -> Self {
        self.enhancement = mode;
        self
    }

    /// Build the [`Vocoder`].
    #[must_use]
    pub fn build(self) -> Vocoder {
        let mut vocoder = Vocoder::new(self.rate);
        vocoder.set_enhancement(self.enhancement);
        vocoder
    }
}
