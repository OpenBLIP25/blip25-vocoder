//! Regenerate `tests/golden_corpus.bin`, the regression corpus that ships
//! with the crate.
//!
//! Every byte in the fixture was produced by this crate, so it detects change
//! and cannot show that the output is correct. Correctness is established
//! against the reference vocoder by `tests/dvsi_gold.rs`, whose fixture is not
//! redistributable.
//!
//! Regenerate only when the codec output is meant to change, and run
//! `dvsi_gold` first: a regenerated corpus agrees with whatever the code does
//! at the moment it runs, including a mistake.
//!
//! ```sh
//! cargo run --release -p blip25-conformance-roundtrip --example build_golden_corpus -- \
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
//! Harvard sentences are clean studio voice and never reach tone synthesis,
//! the silence descriptor or the level extremes. Synthetic sources covering
//! those are appended; they are generated from the constants below.

use blip25_conformance_roundtrip::codec::{decode_all, encode_all};
use blip25_conformance_roundtrip::corpus::{repo_root, RATES};
use blip25_conformance_roundtrip::dibits;
use blip25_conformance_roundtrip::io::read_wav;
use blip25_vocoder::vocoder::{FrameStatus, Rate, Vocoder, FRAME_SAMPLES};
use std::f32::consts::PI;
use std::fs;
use std::path::Path;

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
        let pcm = read_wav(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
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
            let wire = encode_all(rate, pcm);
            out.extend((rate.fec_frame_bytes() as u16).to_le_bytes());
            out.extend((wire.len() as u32).to_le_bytes());
            out.extend(&wire);
        }

        // Decode side: re-decode this crate's own bits at the two FEC-bearing
        // rates, and once more through `decode_info` under a severity the
        // wire path cannot express, so concealment is covered too.
        for rate in [Rate::FullRate7200x4400, Rate::HalfRate3600x2450] {
            let pcm_out = decode_all(rate, &encode_all(rate, pcm));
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
        let info = blip25_vocoder::halfrate::frame::decode_frame(&dibits::unpack(&bits)).info;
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

    let dest = repo_root().join("tests/golden_corpus.bin");
    fs::write(&dest, &out).expect("write fixture");
    eprintln!("wrote {} ({} bytes)", dest.display(), out.len());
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
