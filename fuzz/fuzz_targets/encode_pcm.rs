//! Encode must never panic on hostile PCM.
//!
//! The encoder runs pitch estimation, spectral analysis, and vector
//! quantization over caller-supplied audio. Pathological input — full-scale
//! square waves, alternating rails, pure DC, all-zero silence — drives the
//! analysis chain into edge cases that ordinary speech never reaches.

#![no_main]

use blip25_vocoder::vocoder::{Rate, Vocoder};
use libfuzzer_sys::fuzz_target;

const RATES: [Rate; 4] = [
    Rate::FullRate7200x4400,
    Rate::FullRate4400x4400,
    Rate::HalfRate3600x2450,
    Rate::HalfRate2450x2450,
];

fuzz_target!(|data: &[u8]| {
    let Some((&sel, payload)) = data.split_first() else {
        return;
    };
    let rate = RATES[sel as usize % RATES.len()];

    // Two bytes per sample, big-endian, so the fuzzer can reach i16::MIN and
    // i16::MAX rails directly.
    let pcm: Vec<i16> = payload
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| i16::from_be_bytes(c))
        .collect();

    let mut v = Vocoder::new(rate);
    let n = v.frame_samples();

    for frame in pcm.chunks(n) {
        let _ = v.encode_pcm(frame);
    }

    // Wrong-length input must be rejected, not panic.
    let _ = v.encode_pcm(&pcm);
    let _ = v.flush_encode();
});
