//! Regenerate `tests/golden_corpus.bin` — the shippable regression corpus.
//!
//! **This fixture is not an oracle.** Every byte in it was produced by this
//! crate, so it can only ever answer "is the output still what it was when
//! this was built", never "is the output correct". Correctness is established
//! against the reference vocoder by `tests/dvsi_gold.rs`, whose fixture is not
//! redistributable and stays in the repository. This corpus exists so that the
//! drift and cross-platform questions have an answer anyone can run — a
//! consumer, CI on aarch64, a downstream packager — without that data.
//!
//! Regenerate only when the codec output is *intended* to change, and re-run
//! `dvsi_gold` first: a regenerated corpus agrees with whatever the code does
//! at the moment it runs, including a mistake.
//!
//! ```sh
//! cargo run --release -p blip25-vocoder --example build_golden_corpus -- \
//!     <osr-dir> [seconds-per-speaker]
//! ```
//!
//! `<osr-dir>` holds 8 kHz mono 16-bit `.wav` files. The corpus of record is
//! the Open Speech Repository's American English Harvard sentences
//! (<https://www.voiptroubleshooter.com/open_speech/american.html>), which the
//! publisher makes freely available and asks be credited as "Open Speech
//! Repository". That credit is carried in `ATTRIBUTION.md` and in the fixture
//! header.
//!
//! Speech alone does not exercise the codec. Harvard sentences are clean
//! studio voice: they never reach tone synthesis, the silence descriptor, or
//! the level extremes. Synthetic sources covering those are appended here —
//! they are signal generation, owe nothing to anyone, and are reproducible
//! from the constants below.

use blip25_vocoder::vocoder::{FrameStatus, Rate, Vocoder, FRAME_SAMPLES};
use std::f32::consts::PI;
use std::fs;
use std::path::Path;

/// Rates in the order `tests/golden_corpus.rs` replays them.
const RATES: [Rate; 4] = [
    Rate::FullRate7200x4400,
    Rate::FullRate4400x4400,
    Rate::HalfRate3600x2450,
    Rate::HalfRate2450x2450,
];

const SAMPLE_RATE: usize = 8_000;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = Path::new(args.get(1).map(String::as_str).unwrap_or_else(|| {
        eprintln!("usage: build_golden_corpus <osr-dir> [seconds-per-speaker]");
        std::process::exit(2)
    }));
    let secs: f32 = args
        .get(2)
        .map(|s| s.parse().expect("seconds must be a number"))
        .unwrap_or(1.0);
    let window = (secs * SAMPLE_RATE as f32) as usize / FRAME_SAMPLES * FRAME_SAMPLES;
    assert!(window >= FRAME_SAMPLES, "window is shorter than one frame");

    let mut sources: Vec<(String, Vec<i16>)> = Vec::new();

    let mut wavs: Vec<_> = fs::read_dir(dir)
        .expect("osr dir")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "wav"))
        .collect();
    wavs.sort();
    assert!(!wavs.is_empty(), "no .wav files in {}", dir.display());

    for path in &wavs {
        let pcm = read_wav_8k_mono(path);
        let name = path.file_stem().unwrap().to_string_lossy().to_string();
        sources.push((name, loudest_window(&pcm, window)));
    }
    eprintln!("{} speaker(s) at {window} samples each", sources.len());

    for (name, pcm) in synthetic_sources(window) {
        sources.push((name, pcm));
    }
    eprintln!("{} source(s) total including synthetic", sources.len());

    let mut out: Vec<u8> = Vec::new();
    out.extend(b"B25CORP\x01");
    // The attribution travels with the bytes, so a fixture that outlives this
    // file still says where the speech came from.
    let credit = b"speech: Open Speech Repository (Harvard sentences, American English)";
    out.extend((credit.len() as u32).to_le_bytes());
    out.extend(credit);
    out.extend((sources.len() as u32).to_le_bytes());

    for (name, pcm) in &sources {
        let n_frames = pcm.len() / FRAME_SAMPLES;
        out.extend((name.len() as u32).to_le_bytes());
        out.extend(name.as_bytes());
        out.extend((n_frames as u32).to_le_bytes());
        for s in pcm {
            out.extend(s.to_le_bytes());
        }

        // Encode side: every wire byte this crate emits, at all four rates.
        for rate in RATES {
            let mut tx = Vocoder::new(rate);
            let mut wire: Vec<u8> = Vec::new();
            for frame in pcm.chunks_exact(FRAME_SAMPLES) {
                wire.extend(tx.encode_pcm(frame).expect("frame length"));
            }
            out.extend((rate.fec_frame_bytes() as u16).to_le_bytes());
            out.extend((wire.len() as u32).to_le_bytes());
            out.extend(&wire);
        }

        // Decode side: re-decode this crate's own bits at the two FEC-bearing
        // rates, and once more through `decode_info` under a severity the
        // wire path cannot express, so concealment is covered too.
        for rate in [Rate::FullRate7200x4400, Rate::HalfRate3600x2450] {
            let mut tx = Vocoder::new(rate);
            let mut wire: Vec<u8> = Vec::new();
            for frame in pcm.chunks_exact(FRAME_SAMPLES) {
                wire.extend(tx.encode_pcm(frame).expect("frame length"));
            }
            let mut rx = Vocoder::new(rate);
            let mut pcm_out: Vec<i16> = Vec::new();
            for f in wire.chunks_exact(rate.fec_frame_bytes()) {
                pcm_out.extend(rx.decode_bits(f).expect("frame length"));
            }
            out.extend((pcm_out.len() as u32).to_le_bytes());
            for s in &pcm_out {
                out.extend(s.to_le_bytes());
            }
        }
    }

    // Concealment: a fixed severity ramp over one source, so the FrameStatus
    // path is pinned rather than merely exercised.
    let (_, probe) = &sources[0];
    let mut rx = Vocoder::new(Rate::HalfRate3600x2450);
    let mut tx = Vocoder::new(Rate::HalfRate3600x2450);
    let mut conceal: Vec<i16> = Vec::new();
    for (i, frame) in probe.chunks_exact(FRAME_SAMPLES).enumerate() {
        let bits = tx.encode_pcm(frame).expect("frame length");
        let info = blip25_vocoder::halfrate::frame::decode_frame(&unpack_dibits(&bits)).info;
        // 0, 1, .. 15, then LOST every 17th frame.
        let status = if i % 17 == 16 {
            FrameStatus::LOST
        } else {
            FrameStatus::new((i % 16) as u32, false)
        };
        conceal.extend(rx.decode_info(&info, status).expect("info length"));
    }
    out.extend((conceal.len() as u32).to_le_bytes());
    for s in &conceal {
        out.extend(s.to_le_bytes());
    }

    let dest = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden_corpus.bin");
    fs::write(&dest, &out).expect("write fixture");
    eprintln!("wrote {} ({} bytes)", dest.display(), out.len());
}

/// 36 dibits from a 9-byte half-rate frame, MSB-first.
fn unpack_dibits(bytes: &[u8]) -> [u8; 36] {
    let mut d = [0u8; 36];
    for (i, slot) in d.iter_mut().enumerate() {
        let hi = (bytes[(2 * i) / 8] >> (7 - ((2 * i) % 8))) & 1;
        let lo = (bytes[(2 * i + 1) / 8] >> (7 - ((2 * i + 1) % 8))) & 1;
        *slot = (hi << 1) | lo;
    }
    d
}

/// The frame-aligned window with the most energy — speech, not leading silence.
fn loudest_window(pcm: &[i16], window: usize) -> Vec<i16> {
    if pcm.len() <= window {
        let mut v = pcm.to_vec();
        v.resize(window, 0);
        return v;
    }
    let (mut best_at, mut best) = (0usize, -1f64);
    let mut at = 0usize;
    while at + window <= pcm.len() {
        let e: f64 = pcm[at..at + window]
            .iter()
            .map(|&s| (s as f64) * (s as f64))
            .sum();
        if e > best {
            best = e;
            best_at = at;
        }
        at += FRAME_SAMPLES;
    }
    pcm[best_at..best_at + window].to_vec()
}

/// Sources Harvard sentences cannot reach: tones, silence and level extremes.
fn synthetic_sources(window: usize) -> Vec<(String, Vec<i16>)> {
    let tone = |f: f32, amp: f32| -> Vec<i16> {
        (0..window)
            .map(|n| (amp * (2.0 * PI * f * n as f32 / SAMPLE_RATE as f32).sin()) as i16)
            .collect()
    };
    let dual = |f1: f32, f2: f32, amp: f32| -> Vec<i16> {
        (0..window)
            .map(|n| {
                let t = n as f32 / SAMPLE_RATE as f32;
                (amp * 0.5 * ((2.0 * PI * f1 * t).sin() + (2.0 * PI * f2 * t).sin())) as i16
            })
            .collect()
    };
    vec![
        // Silence: the comfort-noise / silence-descriptor path.
        ("syn-silence".into(), vec![0i16; window]),
        // DTMF pairs — the low and high extremes of the keypad.
        ("syn-dtmf-1".into(), dual(697.0, 1209.0, 8000.0)),
        ("syn-dtmf-D".into(), dual(941.0, 1633.0, 8000.0)),
        // Call-progress and alert single tones.
        ("syn-tone-350".into(), tone(350.0, 8000.0)),
        ("syn-tone-1004".into(), tone(1004.0, 12000.0)),
        ("syn-tone-2805".into(), tone(2805.0, 6000.0)),
        // Level extremes: near-clipping, and barely above the noise floor.
        ("syn-loud".into(), tone(440.0, 32000.0)),
        ("syn-quiet".into(), tone(440.0, 40.0)),
        // Full-scale square-ish transient train: attack behaviour.
        (
            "syn-impulses".into(),
            (0..window)
                .map(|n| if n % 800 < 8 { 30000 } else { 0 })
                .collect(),
        ),
        // Deterministic broadband noise (LCG, so it regenerates identically).
        ("syn-noise".into(), {
            let mut s = 0x2545_F491_4F6C_DD1Du64;
            (0..window)
                .map(|_| {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((s >> 48) as i16) / 4
                })
                .collect()
        }),
    ]
}

/// Minimal RIFF reader: 8 kHz mono 16-bit PCM only, which is what the corpus is.
fn read_wav_8k_mono(path: &Path) -> Vec<i16> {
    let b = fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert!(
        &b[0..4] == b"RIFF" && &b[8..12] == b"WAVE",
        "not a WAV: {}",
        path.display()
    );
    let (mut at, mut data) = (12usize, None);
    while at + 8 <= b.len() {
        let id = &b[at..at + 4];
        let sz = u32::from_le_bytes(b[at + 4..at + 8].try_into().unwrap()) as usize;
        let body = at + 8;
        if id == b"fmt " {
            let ch = u16::from_le_bytes(b[body + 2..body + 4].try_into().unwrap());
            let rate = u32::from_le_bytes(b[body + 4..body + 8].try_into().unwrap());
            let bits = u16::from_le_bytes(b[body + 14..body + 16].try_into().unwrap());
            assert_eq!(
                (ch, rate, bits),
                (1, 8000, 16),
                "{}: want 8 kHz mono 16-bit",
                path.display()
            );
        } else if id == b"data" {
            data = Some(&b[body..(body + sz).min(b.len())]);
        }
        at = body + sz + (sz & 1);
    }
    data.unwrap_or_else(|| panic!("{}: no data chunk", path.display()))
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect()
}
