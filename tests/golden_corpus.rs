//! Regression corpus: does the codec still produce what it produced?
//!
//! Every byte of `golden_corpus.bin` was produced by this crate, so this test
//! detects change and cannot show that the output is correct. Correctness rests
//! on `dvsi_gold.rs`, which replays a capture of the reference vocoder that is
//! not redistributable and is absent from a fresh checkout.
//!
//! What this test does provide:
//!
//! * Drift detection. An edit that changes one output sample fails here, naming
//!   the source and the rate.
//! * A cross-platform check. The engine is integer arithmetic and should not
//!   vary by target; the fixture is fixed bytes, so if it ever did, the CI
//!   matrix (aarch64, macOS, Windows) would show it.
//! * Something a consumer or packager can run without the reference corpus.
//!
//! Speech is from the Open Speech Repository (Harvard sentences, American
//! English), credited per their request; see `ATTRIBUTION.md`. Synthetic
//! sources (`syn-*`) cover what clean studio speech does not reach: tone
//! synthesis, the silence descriptor, near-clipping and near-floor levels,
//! transients and broadband noise.
//!
//! Regenerate with the `build_golden_corpus` example in `conformance/roundtrip`,
//! and only when output is meant to change. Run `dvsi_gold` first: a
//! regenerated corpus agrees with whatever the code does at that moment.
//!
//! Format (little-endian), written by that tool:
//!
//! ```text
//! magic  "B25CORP\x01"
//! u32    credit_len ; u8 credit[credit_len]
//! u32    n_sources
//! per source:
//!     u32  name_len ; u8 name[name_len]
//!     u32  n_frames
//!     i16  pcm[n_frames * 160]              input audio
//!     per rate, in RATES order:
//!         u16  frame_bytes
//!         u32  n_wire ; u8 wire[n_wire]     expected encoder output
//!     per codec, full rate then half rate:
//!         u32  n_pcm ; i16 decoded[n_pcm]   expected decoder output
//! u32    n_conceal ; i16 conceal[n_conceal] expected concealment ramp
//! ```

mod common;

use blip25_vocoder::vocoder::{FrameStatus, Rate, Vocoder, FRAME_SAMPLES};
use common::{load, unpack_dibits, RATES};

#[test]
fn corpus_covers_speech_and_the_corners_speech_misses() {
    let (sources, _) = load();
    assert!(
        sources.len() >= 20,
        "corpus is thin: {} sources",
        sources.len()
    );
    let syn = sources
        .iter()
        .filter(|s| s.name.starts_with("syn-"))
        .count();
    assert!(
        syn >= 8,
        "synthetic corner coverage is what speech cannot reach; found {syn}"
    );
    // Every source must carry whole frames, or the comparison below silently
    // tests a prefix.
    for s in &sources {
        assert_eq!(s.pcm.len() % FRAME_SAMPLES, 0, "{}: ragged input", s.name);
        assert!(!s.pcm.is_empty(), "{}: empty input", s.name);
    }
}

#[test]
fn encode_output_is_unchanged_at_every_rate() {
    let (sources, _) = load();
    for s in &sources {
        for (ri, rate) in RATES.iter().enumerate() {
            let mut tx = Vocoder::new(*rate);
            let mut got: Vec<u8> = Vec::new();
            for frame in s.pcm.chunks_exact(FRAME_SAMPLES) {
                got.extend(tx.encode_pcm(frame).expect("frame length"));
            }
            assert_eq!(
                got.len(),
                s.wire[ri].len(),
                "{} @ {rate:?}: wire length changed",
                s.name
            );
            if got != s.wire[ri] {
                let at = got
                    .iter()
                    .zip(&s.wire[ri])
                    .position(|(a, b)| a != b)
                    .expect("lengths already equal");
                panic!(
                    "{} @ {rate:?}: encoder output changed at byte {at} \
                     (frame {}), got {:#04x} want {:#04x}",
                    s.name,
                    at / rate.fec_frame_bytes(),
                    got[at],
                    s.wire[ri][at]
                );
            }
        }
    }
}

#[test]
fn decode_output_is_unchanged_for_both_codecs() {
    let (sources, _) = load();
    for s in &sources {
        for (ci, rate) in [Rate::FullRate7200x4400, Rate::HalfRate3600x2450]
            .iter()
            .enumerate()
        {
            let ri = RATES.iter().position(|r| r == rate).unwrap();
            let mut rx = Vocoder::new(*rate);
            let mut got: Vec<i16> = Vec::new();
            for f in s.wire[ri].chunks_exact(rate.fec_frame_bytes()) {
                got.extend(rx.decode_bits(f).expect("frame length"));
            }
            assert_eq!(
                got.len(),
                s.decoded[ci].len(),
                "{} @ {rate:?}: decoded length changed",
                s.name
            );
            if got != s.decoded[ci] {
                let at = got
                    .iter()
                    .zip(&s.decoded[ci])
                    .position(|(a, b)| a != b)
                    .expect("lengths already equal");
                panic!(
                    "{} @ {rate:?}: decoder output changed at sample {at} \
                     (frame {}), got {} want {}",
                    s.name,
                    at / FRAME_SAMPLES,
                    got[at],
                    s.decoded[ci][at]
                );
            }
        }
    }
}

/// Soft-decision decode of an undamaged frame is the hard decode: confident
/// soft bits with the right signs (positive is a 1) must give the same audio.
#[test]
fn soft_decode_of_clean_frames_matches_hard_decode() {
    let (sources, _) = load();
    for s in &sources {
        for (ci, rate) in [Rate::FullRate7200x4400, Rate::HalfRate3600x2450]
            .into_iter()
            .enumerate()
        {
            let ri = RATES.iter().position(|&r| r == rate).unwrap();
            let mut rx = Vocoder::new(rate);
            let mut got: Vec<i16> = Vec::new();
            for f in s.wire[ri].chunks_exact(rate.fec_frame_bytes()) {
                let soft: Vec<i8> = (0..f.len() * 8)
                    .map(|b| match (f[b / 8] >> (7 - b % 8)) & 1 {
                        1 => 90,
                        _ => -90,
                    })
                    .collect();
                got.extend(rx.decode_soft(&soft).expect("soft bit count"));
            }
            assert!(
                got == s.decoded[ci],
                "{} @ {rate:?}: soft decode differs from hard decode",
                s.name
            );
        }
    }
}

/// The severity path has no wire representation, so nothing above would catch a
/// regression in it. This replays a fixed severity ramp through `decode_info`.
#[test]
fn concealment_response_to_severity_is_unchanged() {
    let (sources, conceal) = load();
    let probe = &sources[0];
    let rate = Rate::HalfRate3600x2450;
    let mut tx = Vocoder::new(rate);
    let mut rx = Vocoder::new(rate);
    let mut got: Vec<i16> = Vec::new();
    for (i, frame) in probe.pcm.chunks_exact(FRAME_SAMPLES).enumerate() {
        let bits = tx.encode_pcm(frame).expect("frame length");
        let info = blip25_vocoder::halfrate::frame::decode_frame(&unpack_dibits(&bits)).info;
        let status = if i % 17 == 16 {
            FrameStatus::LOST
        } else {
            FrameStatus::new((i % 16) as u32, false)
        };
        got.extend(rx.decode_info(&info, status).expect("info length"));
    }
    assert_eq!(got.len(), conceal.len(), "concealment length changed");
    if got != conceal {
        let at = got
            .iter()
            .zip(&conceal)
            .position(|(a, b)| a != b)
            .expect("lengths already equal");
        panic!(
            "concealment changed at sample {at} (frame {}), got {} want {}",
            at / FRAME_SAMPLES,
            got[at],
            conceal[at]
        );
    }
}
