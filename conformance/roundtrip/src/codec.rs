//! Whole-buffer runs through the shipped `Vocoder` and `Transcoder`.

use blip25_vocoder::vocoder::{Rate, Transcoder, Vocoder, FRAME_SAMPLES};

/// The first FEC-bearing full-rate wire, 18 bytes per frame.
pub const FULL: Rate = Rate::FullRate7200x4400;
/// The FEC-bearing half-rate wire, 9 bytes per frame.
pub const HALF: Rate = Rate::HalfRate3600x2450;

/// Encode `pcm` at `rate` with a fresh encoder, one wire frame per 160 samples.
/// A trailing partial frame is dropped. Frame `k` of the result describes
/// frame `k - 1` of the audio, because the encoder holds one frame.
pub fn encode_all(rate: Rate, pcm: &[i16]) -> Vec<u8> {
    let mut tx = Vocoder::new(rate);
    pcm.chunks_exact(FRAME_SAMPLES)
        .flat_map(|frame| tx.encode_pcm(frame).expect("frame length"))
        .collect()
}

/// Decode `wire` at `rate` with a fresh decoder.
pub fn decode_all(rate: Rate, wire: &[u8]) -> Vec<i16> {
    let mut rx = Vocoder::new(rate);
    wire.chunks_exact(rate.fec_frame_bytes())
        .flat_map(|frame| rx.decode_bits(frame).expect("frame length"))
        .collect()
}

/// Convert `wire` from `from` to `to`. A frame the converter rejects becomes
/// the destination's erasure frame, so the output stays frame-aligned with the
/// input. Returns the converted wire and the number of rejected frames.
pub fn transcode_all(from: Rate, to: Rate, wire: &[u8]) -> (Vec<u8>, usize) {
    let mut tc = Transcoder::new(from, to).expect("supported direction");
    let erasure = to.erasure_frame();
    let mut rejected = 0;
    let mut out = Vec::new();
    for frame in wire.chunks_exact(from.fec_frame_bytes()) {
        match tc.transcode(frame) {
            Ok(converted) => out.extend(converted),
            Err(_) => {
                rejected += 1;
                out.extend_from_slice(&erasure);
            }
        }
    }
    (out, rejected)
}
