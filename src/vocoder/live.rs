//! Push-driven wrappers for input that does not arrive on frame boundaries.

use core::fmt;

use super::{Rate, Vocoder, VocoderError, FRAME_SAMPLES, MAX_FRAME_BYTES};

/// The part of a chunked input stream that has not yet filled a frame.
///
/// Whole frames are handed on straight from the caller's slice; only the
/// fragment left over at the end of a push is copied here, to be completed by
/// the next one. The buffer is allocated once, at one frame.
struct Residue<T> {
    partial: Vec<T>,
    frame_len: usize,
}

impl<T: Copy> Residue<T> {
    fn new(frame_len: usize) -> Self {
        Self {
            partial: Vec::with_capacity(frame_len),
            frame_len,
        }
    }

    fn len(&self) -> usize {
        self.partial.len()
    }

    fn is_empty(&self) -> bool {
        self.partial.is_empty()
    }

    fn clear(&mut self) {
        self.partial.clear();
    }

    /// Take in `data`, calling `each` on every whole frame it completes, in
    /// order.
    fn feed(&mut self, mut data: &[T], mut each: impl FnMut(&[T])) {
        if !self.partial.is_empty() {
            let missing = self.frame_len - self.partial.len();
            let (head, rest) = data.split_at(missing.min(data.len()));
            self.partial.extend_from_slice(head);
            data = rest;
            if self.partial.len() < self.frame_len {
                return;
            }
            each(&self.partial);
            self.partial.clear();
        }
        let frames = data.chunks_exact(self.frame_len);
        self.partial.extend_from_slice(frames.remainder());
        frames.for_each(each);
    }
}

/// Push-driven encoder for live PCM that arrives in chunks of arbitrary length
/// — audio-device callbacks, network reads — instead of whole 160-sample
/// frames.
///
/// It holds back whatever does not fill a frame and emits one wire frame per
/// 160 samples accumulated, so a caller pushes what it has and collects frames
/// as they complete. [`Self::push_with`] hands each frame to a callback and
/// allocates nothing; [`Self::push`] collects them into a `Vec`.
///
/// Latency is the codec's own one-frame delay and nothing more: each frame
/// emitted describes the 20 ms before the one that completed it. There is no
/// look-ahead on top of that.
///
/// ```rust
/// # use blip25_vocoder::vocoder::{LiveEncoder, Rate};
/// let mut enc = LiveEncoder::new(Rate::FullRate7200x4400);
/// // 256 samples from an audio callback: not a multiple of 160.
/// let frames = enc.push(&[0i16; 256]);
/// assert_eq!(frames.len(), 1);              // one whole frame accumulated
/// assert_eq!(enc.pending_samples(), 96);    // the rest waits
/// // End of stream: flush pads the partial frame with silence and pushes the
/// // codec's held frame out, so no audio is lost.
/// let tail = enc.flush().unwrap();
/// assert_eq!(tail.len(), 2);                // the padded frame, then the held one
/// assert_eq!(enc.pending_samples(), 0);
/// ```
pub struct LiveEncoder {
    vocoder: Vocoder,
    residue: Residue<i16>,
}

impl LiveEncoder {
    /// Open a live encoder at `rate`, all state cold.
    #[must_use]
    pub fn new(rate: Rate) -> Self {
        Self {
            vocoder: Vocoder::new(rate),
            residue: Residue::new(FRAME_SAMPLES),
        }
    }

    /// The underlying [`Vocoder`], for stats and rate queries.
    #[inline]
    #[must_use]
    pub fn vocoder(&self) -> &Vocoder {
        &self.vocoder
    }

    /// The rate this encoder was opened at.
    #[inline]
    #[must_use]
    pub fn rate(&self) -> Rate {
        self.vocoder.rate()
    }

    /// Append PCM and hand every wire frame it completes to `frame`, in order.
    ///
    /// Each call to `frame` gets one frame of [`Rate::frame_bytes`] bytes,
    /// borrowed for the duration of the call. Nothing is allocated.
    ///
    /// ```rust
    /// # use blip25_vocoder::vocoder::{LiveEncoder, Rate};
    /// let mut enc = LiveEncoder::new(Rate::HalfRate3600x2450);
    /// let mut sent = 0;
    /// enc.push_with(&[0i16; 400], |frame| {
    ///     assert_eq!(frame.len(), 9);
    ///     sent += 1;
    /// });
    /// assert_eq!(sent, 2);
    /// ```
    pub fn push_with(&mut self, pcm: &[i16], mut frame: impl FnMut(&[u8])) {
        let vocoder = &mut self.vocoder;
        self.residue
            .feed(pcm, |samples| encode_one(vocoder, samples, &mut frame));
    }

    /// Append PCM and return the wire frames it completes, in order.
    ///
    /// The allocating form of [`Self::push_with`]. Every entry is `Ok`: the
    /// encoder is only ever handed whole frames, so it has nothing to reject.
    pub fn push(&mut self, pcm: &[i16]) -> Vec<Result<Vec<u8>, VocoderError>> {
        let mut frames = Vec::with_capacity((self.pending_samples() + pcm.len()) / FRAME_SAMPLES);
        self.push_with(pcm, |frame| frames.push(Ok(frame.to_vec())));
        frames
    }

    /// Samples held back because they do not yet fill a frame: fewer than
    /// [`FRAME_SAMPLES`], and zero after [`Self::flush`].
    #[inline]
    #[must_use]
    pub fn pending_samples(&self) -> usize {
        self.residue.len()
    }

    /// Drop the held-back samples without encoding them, for a shutdown that
    /// does not want a padded final frame.
    #[inline]
    pub fn discard_pending(&mut self) {
        self.residue.clear();
    }

    /// Finish the stream, handing the remaining wire frames to `frame` in
    /// order: the held-back samples zero-padded to a frame, if there are any,
    /// then the frame the codec itself was holding. Nothing is allocated.
    ///
    /// Call this once at end of stream, or the last 20 ms of audio is lost.
    pub fn flush_with(&mut self, mut frame: impl FnMut(&[u8])) {
        if !self.residue.is_empty() {
            let mut padded = [0; FRAME_SAMPLES];
            padded[..self.residue.len()].copy_from_slice(&self.residue.partial);
            self.residue.clear();
            encode_one(&mut self.vocoder, &padded, &mut frame);
        }
        encode_one(&mut self.vocoder, &[0; FRAME_SAMPLES], &mut frame);
    }

    /// Finish the stream and return the remaining wire frames.
    ///
    /// The allocating form of [`Self::flush_with`]. It always succeeds.
    pub fn flush(&mut self) -> Result<Vec<Vec<u8>>, VocoderError> {
        let mut frames = Vec::with_capacity(2);
        self.flush_with(|frame| frames.push(frame.to_vec()));
        Ok(frames)
    }

    /// Reset the codec and drop the held-back samples.
    pub fn reset(&mut self) {
        self.vocoder.reset();
        self.residue.clear();
    }
}

/// Encode one whole frame of samples and hand the wire frame to `sink`.
fn encode_one(vocoder: &mut Vocoder, samples: &[i16], sink: &mut impl FnMut(&[u8])) {
    let samples = samples
        .try_into()
        .expect("the residue only yields whole frames");
    let mut wire = [0; MAX_FRAME_BYTES];
    let n = vocoder
        .encode_into(samples, &mut wire)
        .expect("MAX_FRAME_BYTES holds a frame at every rate");
    sink(&wire[..n]);
}

impl fmt::Debug for LiveEncoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LiveEncoder")
            .field("rate", &self.rate())
            .field("pending_samples", &self.pending_samples())
            .finish_non_exhaustive()
    }
}

/// Push-driven decoder for a wire byte stream that arrives in chunks of
/// arbitrary length — socket reads, log replay. The mirror of [`LiveEncoder`].
///
/// [`Self::push_with`] hands each decoded frame to a callback and allocates
/// nothing; [`Self::push`] collects them into a `Vec`.
///
/// ```rust
/// # use blip25_vocoder::vocoder::{LiveDecoder, Rate};
/// let mut dec = LiveDecoder::new(Rate::HalfRate3600x2450);
/// let chunk = [0u8; 23];   // two 9-byte frames and 5 bytes over
/// let frames = dec.push(&chunk);
/// assert_eq!(frames.len(), 2);
/// assert_eq!(dec.pending_bytes(), 5);
/// ```
pub struct LiveDecoder {
    vocoder: Vocoder,
    residue: Residue<u8>,
}

impl LiveDecoder {
    /// Open a live decoder at `rate`, all state cold.
    #[must_use]
    pub fn new(rate: Rate) -> Self {
        Self {
            vocoder: Vocoder::new(rate),
            residue: Residue::new(rate.frame_bytes()),
        }
    }

    /// The underlying [`Vocoder`], for stats and rate queries.
    #[inline]
    #[must_use]
    pub fn vocoder(&self) -> &Vocoder {
        &self.vocoder
    }

    /// The rate this decoder was opened at.
    #[inline]
    #[must_use]
    pub fn rate(&self) -> Rate {
        self.vocoder.rate()
    }

    /// Append wire bytes and hand every frame of PCM they complete to `pcm`,
    /// in order.
    ///
    /// Each call to `pcm` gets one decoded frame, borrowed for the duration of
    /// the call. Nothing is allocated.
    ///
    /// ```rust
    /// # use blip25_vocoder::vocoder::{LiveDecoder, Rate};
    /// let mut dec = LiveDecoder::new(Rate::FullRate7200x4400);
    /// let mut played = 0;
    /// dec.push_with(&[0u8; 40], |pcm| played += pcm.len());
    /// assert_eq!(played, 2 * 160);
    /// ```
    pub fn push_with(&mut self, bits: &[u8], mut pcm: impl FnMut(&[i16; FRAME_SAMPLES])) {
        let vocoder = &mut self.vocoder;
        self.residue.feed(bits, |frame| {
            let mut samples = [0; FRAME_SAMPLES];
            vocoder
                .decode_into(frame, &mut samples)
                .expect("the residue only yields whole frames");
            pcm(&samples);
        });
    }

    /// Append wire bytes and return the frames of PCM they complete, in order.
    ///
    /// The allocating form of [`Self::push_with`]. Every entry is `Ok`: the
    /// decoder is only ever handed whole frames, and it conceals a damaged one
    /// instead of rejecting it.
    pub fn push(&mut self, bits: &[u8]) -> Vec<Result<Vec<i16>, VocoderError>> {
        let frame_len = self.vocoder.frame_bytes();
        let mut frames = Vec::with_capacity((self.pending_bytes() + bits.len()) / frame_len);
        self.push_with(bits, |pcm| frames.push(Ok(pcm.to_vec())));
        frames
    }

    /// Bytes held back because they do not yet fill a frame: fewer than
    /// [`Rate::frame_bytes`].
    #[inline]
    #[must_use]
    pub fn pending_bytes(&self) -> usize {
        self.residue.len()
    }

    /// Drop the held-back bytes without decoding them.
    #[inline]
    pub fn discard_pending(&mut self) {
        self.residue.clear();
    }

    /// Reset the codec and drop the held-back bytes.
    pub fn reset(&mut self) {
        self.vocoder.reset();
        self.residue.clear();
    }
}

impl fmt::Debug for LiveDecoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LiveDecoder")
            .field("rate", &self.rate())
            .field("pending_bytes", &self.pending_bytes())
            .finish_non_exhaustive()
    }
}
