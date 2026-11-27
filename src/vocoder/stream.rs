//! Iterators that walk a whole buffer one frame at a time.

use core::fmt;
use core::iter::FusedIterator;
use core::slice::ChunksExact;

use super::{Vocoder, VocoderError, FRAME_SAMPLES};

/// A channel and the whole frames of a buffer still waiting for it. The three
/// public iterators are this with a different per-frame call.
struct Frames<'a, T> {
    vocoder: &'a mut Vocoder,
    frames: ChunksExact<'a, T>,
}

impl<'a, T> Frames<'a, T> {
    /// Split `buffer` into frames of `frame_len`, dropping a trailing partial
    /// frame.
    fn new(vocoder: &'a mut Vocoder, buffer: &'a [T], frame_len: usize) -> Self {
        Self {
            vocoder,
            frames: buffer.chunks_exact(frame_len),
        }
    }

    fn next(&mut self) -> Option<(&mut Vocoder, &'a [T])> {
        let frame = self.frames.next()?;
        Some((&mut *self.vocoder, frame))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.frames.size_hint()
    }
}

impl<T> fmt::Debug for Frames<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Frames")
            .field("rate", &self.vocoder.rate())
            .field("remaining", &self.frames.len())
            .finish()
    }
}

/// Streaming encoder returned by [`Vocoder::encode_stream`]. Yields one wire
/// frame per whole 160-sample frame of input; a trailing partial frame is
/// dropped.
#[derive(Debug)]
#[must_use = "iterators are lazy and do nothing unless consumed"]
pub struct EncodeStream<'a>(Frames<'a, i16>);

impl<'a> EncodeStream<'a> {
    pub(super) fn new(vocoder: &'a mut Vocoder, pcm: &'a [i16]) -> Self {
        Self(Frames::new(vocoder, pcm, FRAME_SAMPLES))
    }
}

impl Iterator for EncodeStream<'_> {
    type Item = Result<Vec<u8>, VocoderError>;

    fn next(&mut self) -> Option<Self::Item> {
        let (vocoder, frame) = self.0.next()?;
        Some(vocoder.encode_pcm(frame))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.0.size_hint()
    }
}

impl ExactSizeIterator for EncodeStream<'_> {}
impl FusedIterator for EncodeStream<'_> {}

/// Streaming decoder returned by [`Vocoder::decode_stream`]. Yields one frame
/// of PCM per whole wire frame of input; a trailing partial frame is dropped.
#[derive(Debug)]
#[must_use = "iterators are lazy and do nothing unless consumed"]
pub struct DecodeStream<'a>(Frames<'a, u8>);

impl<'a> DecodeStream<'a> {
    pub(super) fn new(vocoder: &'a mut Vocoder, bits: &'a [u8]) -> Self {
        let frame_len = vocoder.frame_bytes();
        Self(Frames::new(vocoder, bits, frame_len))
    }
}

impl Iterator for DecodeStream<'_> {
    type Item = Result<Vec<i16>, VocoderError>;

    fn next(&mut self) -> Option<Self::Item> {
        let (vocoder, frame) = self.0.next()?;
        Some(vocoder.decode_bits(frame))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.0.size_hint()
    }
}

impl ExactSizeIterator for DecodeStream<'_> {}
impl FusedIterator for DecodeStream<'_> {}

/// Streaming soft-decision decoder returned by
/// [`Vocoder::decode_stream_soft`]. Yields one frame of PCM per whole frame of
/// LLRs; a trailing partial frame is dropped. Empty at the info-only rates.
#[derive(Debug)]
#[must_use = "iterators are lazy and do nothing unless consumed"]
pub struct DecodeSoftStream<'a>(Frames<'a, i8>);

impl<'a> DecodeSoftStream<'a> {
    pub(super) fn new(vocoder: &'a mut Vocoder, llrs: &'a [i8]) -> Self {
        // An info-only rate has no soft frame, so it gets no frames to walk.
        let (llrs, frame_len) = match vocoder.soft_frame_bits() {
            Some(frame_len) => (llrs, frame_len),
            None => (&llrs[..0], 1),
        };
        Self(Frames::new(vocoder, llrs, frame_len))
    }
}

impl Iterator for DecodeSoftStream<'_> {
    type Item = Result<Vec<i16>, VocoderError>;

    fn next(&mut self) -> Option<Self::Item> {
        let (vocoder, frame) = self.0.next()?;
        Some(vocoder.decode_soft(frame))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.0.size_hint()
    }
}

impl ExactSizeIterator for DecodeSoftStream<'_> {}
impl FusedIterator for DecodeSoftStream<'_> {}
