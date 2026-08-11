//! End-to-end demo of the [`blip25_vocoder::vocoder`] API.
//!
//! Run:
//!   `cargo run --release --example vocoder_demo`
//!
//! The example walks through every public surface of `Vocoder`:
//! one-shot encode/decode, slice streaming, live chunk-driven
//! encode/decode, transcoding, the builder, and encode-stats inspection.

use blip25_vocoder::vocoder::{LiveEncoder, Rate, Transcoder, Vocoder};

const FRAMES: usize = 50; // 1.0 second of audio at 8 kHz / 20 ms/frame.

fn main() {
    let pcm = synthetic_speech(FRAMES);

    println!("=== One-shot encode/decode ===");
    one_shot(&pcm);

    println!("\n=== Slice streaming (Iterator) ===");
    slice_streaming(&pcm);

    println!("\n=== Live chunk-driven streaming ===");
    live_streaming(&pcm);

    println!("\n=== Parameter-layer (extract → mutate → synthesize) ===");

    println!("\n=== Builder + opt-in knobs ===");
    builder_demo(&pcm);

    println!("\n=== Transcoder: P25 Phase 1 → Phase 2 ===");
    transcode_demo(&pcm);
}

fn one_shot(pcm: &[i16]) {
    let mut tx = Vocoder::new(Rate::FullRate7200x4400);
    let mut rx = Vocoder::new(Rate::FullRate7200x4400);
    let mut encoded: Vec<u8> = Vec::new();
    let mut decoded: Vec<i16> = Vec::new();

    for chunk in pcm.chunks_exact(tx.frame_samples()) {
        let bits = tx.encode_pcm(chunk).expect("encode");
        let pcm_out = rx.decode_bits(&bits).expect("decode");
        encoded.extend(&bits);
        decoded.extend(&pcm_out);
    }

    let stats = tx.last_stats();
    println!(
        "encoded {} bytes, decoded {} samples; last enc disposition = {:?}",
        encoded.len(),
        decoded.len(),
        stats.analysis.as_ref().map(|a| a.disposition),
    );
}

fn slice_streaming(pcm: &[i16]) {
    let mut tx = Vocoder::new(Rate::HalfRate3600x2450); // half-rate for variety
    let bits: Vec<Vec<u8>> = tx
        .encode_stream(pcm)
        .collect::<Result<Vec<_>, _>>()
        .expect("encode-stream");
    println!(
        "encode_stream: produced {} half-rate frames (9 bytes each)",
        bits.len()
    );

    // Flatten bits + decode through a fresh channel.
    let bytes: Vec<u8> = bits.into_iter().flatten().collect();
    let mut rx = Vocoder::new(Rate::HalfRate3600x2450);
    let frames: Vec<Vec<i16>> = rx
        .decode_stream(&bytes)
        .collect::<Result<Vec<_>, _>>()
        .expect("decode-stream");
    println!("decode_stream: produced {} PCM frames", frames.len());
}

fn live_streaming(pcm: &[i16]) {
    let mut enc = LiveEncoder::new(Rate::FullRate7200x4400);
    // Feed in odd-sized chunks (250, 50, 333, …) so residue
    // accumulates across calls.
    let splits = [250usize, 50, 333, 256, 128];
    let mut pos = 0;
    let mut bits: Vec<u8> = Vec::new();
    let mut chunks_pushed = 0;
    for n in splits.iter().cycle() {
        if pos >= pcm.len() {
            break;
        }
        let end = (pos + n).min(pcm.len());
        for f in enc.push(&pcm[pos..end]) {
            bits.extend(f.expect("encode-frame"));
        }
        chunks_pushed += 1;
        pos = end;
    }
    // Flush the residue tail (zero-padded) and drain the look-ahead —
    // may return more than one frame, so extend from all of them.
    for tail in enc.flush().expect("flush") {
        bits.extend(tail);
    }
    println!(
        "LiveEncoder: pushed {} odd-sized chunks → {} FEC bytes (residue flushed)",
        chunks_pushed,
        bits.len(),
    );
}

fn builder_demo(pcm: &[i16]) {
    let mut tx = Vocoder::builder(Rate::HalfRate3600x2450).build();

    println!("Built: rate={:?}", tx.rate());

    let mut frame_buf: Vec<u8> = Vec::new();
    for chunk in pcm.chunks_exact(tx.frame_samples()) {
        frame_buf.extend(tx.encode_pcm(chunk).expect("encode"));
    }
    println!(
        "Encoded {} bytes via builder-configured channel",
        frame_buf.len()
    );
}

fn transcode_demo(pcm: &[i16]) {
    // Encode at Phase 1 (full-rate, 18-byte FEC frames) and transcode
    // each frame to Phase 2 (half-rate, 9-byte). The bridge runs in
    // the parameter domain — no PCM round-trip — so quality stays at
    // the parameter-extraction floor instead of the lossy
    // analysis-encode → synthesis → analysis-encode chain.
    let mut enc = Vocoder::new(Rate::FullRate7200x4400);
    let mut tx = Transcoder::new(Rate::FullRate7200x4400, Rate::HalfRate3600x2450)
        .expect("supported direction");
    let mut p1_total = 0usize;
    let mut p2_total = 0usize;
    for chunk in pcm.chunks_exact(enc.frame_samples()) {
        let p1 = enc.encode_pcm(chunk).expect("encode phase1");
        let p2 = tx.transcode(&p1).expect("transcode phase1 → phase2");
        p1_total += p1.len();
        p2_total += p2.len();
    }
    println!(
        "Transcoder: {} P1 bytes → {} P2 bytes ({}× compression)",
        p1_total,
        p2_total,
        p1_total as f32 / p2_total as f32,
    );
}

// Synthesize a 1-second test signal: a 312.5 Hz tone for the first
// half, silence for the second half. Demonstrates voice + silence
// transitions.
fn synthetic_speech(n_frames: usize) -> Vec<i16> {
    let total = n_frames * 160;
    let mut pcm = vec![0i16; total];
    let half = total / 2;
    for (n, slot) in pcm[..half].iter_mut().enumerate() {
        let s = 4000.0 * (2.0 * core::f64::consts::PI * 312.5 * n as f64 / 8000.0).sin();
        *slot = s.round() as i16;
    }
    // Second half stays at 0.
    pcm
}
