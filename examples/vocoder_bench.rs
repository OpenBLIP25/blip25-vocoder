//! Print how many times faster than real time this machine encodes and decodes.
//!
//! One wall-clock pass over 20 seconds of synthetic audio per rate: enough to
//! tell whether a target can keep up with a live channel. For measurements
//! worth comparing between commits, use `cargo bench`.
//!
//! ```sh
//! cargo run --release --example vocoder_bench
//! ```

use blip25_vocoder::vocoder::{Rate, Vocoder, FRAME_SAMPLES};
use std::time::Instant;

const FRAMES: usize = 1000;
const AUDIO_SECONDS: f64 = FRAMES as f64 * 0.020;

fn main() {
    // Two harmonically related tones: voiced-looking input for the analyser.
    let pcm: Vec<i16> = (0..FRAMES * FRAME_SAMPLES)
        .map(|n| {
            let t = n as f64 / 8000.0;
            let tau = std::f64::consts::TAU;
            (4000.0 * (tau * 220.0 * t).sin() + 2000.0 * (tau * 660.0 * t).sin()) as i16
        })
        .collect();

    println!("{:<20} {:>16} {:>16}", "rate", "encode", "decode");
    for rate in [
        Rate::FullRate7200x4400,
        Rate::FullRate4400x4400,
        Rate::HalfRate3600x2450,
        Rate::HalfRate2450x2450,
    ] {
        let mut tx = Vocoder::new(rate);
        let start = Instant::now();
        let wire: Vec<Vec<u8>> = pcm
            .chunks_exact(FRAME_SAMPLES)
            .map(|frame| tx.encode_pcm(frame).expect("frame length"))
            .collect();
        let encode = AUDIO_SECONDS / start.elapsed().as_secs_f64();

        let mut rx = Vocoder::new(rate);
        let start = Instant::now();
        for frame in &wire {
            std::hint::black_box(rx.decode_bits(frame).expect("frame length"));
        }
        let decode = AUDIO_SECONDS / start.elapsed().as_secs_f64();

        println!(
            "{:<20} {:>9.0}x real time {:>6.0}x real time",
            format!("{rate:?}"),
            encode,
            decode
        );
    }
}
