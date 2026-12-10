//! Drift snapshot — the paths `golden_corpus` does not reach.
//!
//! `golden_corpus` pins clean encode and decode byte for byte. This test pins
//! what happens off the clean path: channel errors through the FEC, the
//! concealment ladder at both codecs, soft-decision decode, garbage frames,
//! tone frames, awkward encoder input, and rate conversion.
//!
//! **Like `golden_corpus`, this is not a correctness test.** The expected
//! hashes were produced by this crate and only detect *change*. They exist so
//! that a refactor or optimisation of the codec can be proven to leave every
//! output byte alone without anyone having to listen to it.
//!
//! Each scenario reduces its whole output to one hash. On a mismatch the test
//! names every scenario that moved. To regenerate — only when output is
//! *meant* to change — run
//!
//! ```text
//! BLIP25_PRINT_SNAPSHOT=1 cargo test --release --test drift_snapshot -- --nocapture
//! ```
//!
//! and paste the printed table over `EXPECTED`.

mod common;

use blip25_vocoder::halfrate;
use blip25_vocoder::vocoder::{FrameStatus, Rate, Vocoder, FRAME_SAMPLES};
use common::{fnv1a, load, pack_dibits, Lcg, Source, RATES};

/// Scenario name and the hash of its output, as produced by the code at the
/// time the snapshot was taken.
const EXPECTED: &[(&str, u64)] = &[
    ("bit_errors/FullRate7200x4400", 0xfd2923e18dab8776),
    ("bit_errors/FullRate4400x4400", 0x88ab7834218bf271),
    ("bit_errors/HalfRate3600x2450", 0xa82a777a7969e386),
    ("bit_errors/HalfRate2450x2450", 0x77269a8f77972bf6),
    ("status_ramp/FullRate7200x4400", 0x0ba4d4da1b1576d8),
    ("status_ramp/HalfRate3600x2450", 0x11ee7efe769623ad),
    ("soft_decode/FullRate7200x4400", 0x5a3fb86af5fc0cf7),
    ("soft_decode/HalfRate3600x2450", 0x60a45572be22f0c0),
    ("soft_decode_noisy/FullRate7200x4400", 0x519b581ace426b8a),
    ("soft_decode_noisy/HalfRate3600x2450", 0x653076b7a6d54e65),
    ("garbage/FullRate7200x4400", 0x47210498f66eea8e),
    ("garbage/FullRate4400x4400", 0x2840da1532424a80),
    ("garbage/HalfRate3600x2450", 0xfcd889700974ee58),
    ("garbage/HalfRate2450x2450", 0xf7eb8eba21f5553f),
    ("tones/HalfRate3600x2450", 0xd8b9011b413732ef),
    ("awkward_encode/FullRate7200x4400", 0xbf6b68296e499eee),
    ("awkward_encode/FullRate4400x4400", 0x95e7b89f8f167232),
    ("awkward_encode/HalfRate3600x2450", 0xa0883cf9d41c0b7e),
    ("awkward_encode/HalfRate2450x2450", 0x58c97f3380d69a22),
    (
        "transcode/FullRate7200x4400->FullRate4400x4400",
        0xb1a0bc13b4bc39fa,
    ),
    (
        "transcode/FullRate7200x4400->HalfRate3600x2450",
        0x2aeb475c8e4ca375,
    ),
    (
        "transcode/FullRate4400x4400->FullRate7200x4400",
        0xa368bf6e1255f108,
    ),
    (
        "transcode/HalfRate3600x2450->FullRate7200x4400",
        0xcc07d9bf477039e4,
    ),
    (
        "transcode/HalfRate3600x2450->HalfRate2450x2450",
        0x72a3eeb419ce098c,
    ),
    (
        "transcode/HalfRate2450x2450->HalfRate3600x2450",
        0xd0b891ae8f064565,
    ),
];

/// The two rates that carry FEC, with their index into [`RATES`].
const FEC_RATES: [(usize, Rate); 2] = [(0, Rate::FullRate7200x4400), (2, Rate::HalfRate3600x2450)];

fn pcm_bytes(pcm: &[i16]) -> impl Iterator<Item = u8> + '_ {
    pcm.iter().flat_map(|s| s.to_le_bytes())
}

/// Every third speech source plus all the synthetic corner cases: enough
/// variety to exercise the codec without tripling the suite's run time.
fn probes(sources: &[Source]) -> impl Iterator<Item = &Source> {
    sources
        .iter()
        .enumerate()
        .filter(|(i, s)| i % 3 == 0 || s.name.starts_with("syn-"))
        .map(|(_, s)| s)
}

fn flip_bit(frame: &mut [u8], bit: u32) {
    frame[(bit / 8) as usize] ^= 0x80 >> (bit % 8);
}

/// Flip a varying number of bits per frame: mostly light, every eleventh frame
/// heavy enough to defeat the FEC.
fn corrupt(wire: &[u8], frame_bytes: usize, rng: &mut Lcg) -> Vec<u8> {
    let mut out = wire.to_vec();
    for (i, frame) in out.chunks_exact_mut(frame_bytes).enumerate() {
        let flips = if i % 11 == 10 { 24 } else { i % 6 };
        for _ in 0..flips {
            flip_bit(frame, rng.below(frame_bytes as u32 * 8));
        }
    }
    out
}

/// Channel errors into `decode_bits`, at every rate. On the FEC rates this
/// drives error correction and the error-rate-driven concealment; on the
/// info-only rates it feeds the engine parameter combinations no encoder emits.
fn bit_errors(sources: &[Source]) -> Vec<(String, u64)> {
    RATES
        .iter()
        .enumerate()
        .map(|(ri, &rate)| {
            let mut rng = Lcg(0x1000 + ri as u64);
            let mut out = Vec::new();
            for s in probes(sources) {
                let mut rx = Vocoder::new(rate);
                let wire = corrupt(&s.wire[ri], rate.frame_bytes(), &mut rng);
                for f in wire.chunks_exact(rate.frame_bytes()) {
                    out.extend(rx.decode_bits(f).expect("frame length"));
                }
            }
            (format!("bit_errors/{rate:?}"), fnv1a(pcm_bytes(&out)))
        })
        .collect()
}

/// The concealment ladder: a severity ramp with periodic lost frames, applied
/// to clean frames at both codecs.
fn status_ramp(sources: &[Source]) -> Vec<(String, u64)> {
    FEC_RATES
        .iter()
        .map(|&(ri, rate)| {
            let mut out = Vec::new();
            for s in probes(sources) {
                let mut rx = Vocoder::new(rate);
                for (i, f) in s.wire[ri].chunks_exact(rate.frame_bytes()).enumerate() {
                    let status = match i % 23 {
                        20..=22 => FrameStatus::LOST,
                        k => FrameStatus::new((k % 16) as u32, k == 19),
                    };
                    out.extend(rx.decode_bits_with_status(f, status).expect("frame length"));
                }
            }
            (format!("status_ramp/{rate:?}"), fnv1a(pcm_bytes(&out)))
        })
        .collect()
}

/// Soft-decision decode from soft bits whose confidence varies and whose sign
/// is sometimes flipped.
///
/// `decode_soft` takes a positive LLR as a 1. With `one_is_positive` the frames
/// arrive as sent, with noise the soft FEC mostly repairs. Without it most
/// frames arrive inverted, which pins the decoder's response to badly damaged
/// input.
fn soft_decode(sources: &[Source], one_is_positive: bool) -> Vec<(String, u64)> {
    FEC_RATES
        .iter()
        .map(|&(ri, rate)| {
            let mut rng = Lcg(0x2000 + ri as u64);
            let n_llr = rate.frame_bytes() * 8;
            let mut out = Vec::new();
            for s in probes(sources) {
                let mut rx = Vocoder::new(rate);
                assert_eq!(rx.soft_frame_bits(), Some(n_llr));
                for (i, f) in s.wire[ri].chunks_exact(rate.frame_bytes()).enumerate() {
                    let wrong_one_in = if i % 7 == 6 { 6 } else { 40 };
                    let llrs: Vec<i8> = (0..n_llr)
                        .map(|b| {
                            let bit = (f[b / 8] >> (7 - b % 8)) & 1;
                            let mut llr = if (bit == 1) == one_is_positive {
                                1i8
                            } else {
                                -1
                            };
                            if rng.below(wrong_one_in) == 0 {
                                llr = -llr * (1 + rng.below(30) as i8);
                            } else {
                                llr *= 20 + rng.below(100) as i8;
                            }
                            llr
                        })
                        .collect();
                    out.extend(rx.decode_soft(&llrs).expect("llr count"));
                }
            }
            let name = if one_is_positive {
                "soft_decode_noisy"
            } else {
                "soft_decode"
            };
            (format!("{name}/{rate:?}"), fnv1a(pcm_bytes(&out)))
        })
        .collect()
}

/// Frames that are pure noise, plus the all-zero and all-one frames and the
/// rate's own erasure frame, interleaved.
fn garbage_frames() -> Vec<(String, u64)> {
    RATES
        .iter()
        .enumerate()
        .map(|(ri, &rate)| {
            let mut rng = Lcg(0x3000 + ri as u64);
            let mut rx = Vocoder::new(rate);
            let n = rate.frame_bytes();
            let mut out = Vec::new();
            for i in 0..1500 {
                let frame: Vec<u8> = match i % 50 {
                    47 => vec![0x00; n],
                    48 => vec![0xff; n],
                    49 => rate.erasure_frame(),
                    _ => (0..n).map(|_| rng.next_u32() as u8).collect(),
                };
                out.extend(rx.decode_bits(&frame).expect("frame length"));
            }
            (format!("garbage/{rate:?}"), fnv1a(pcm_bytes(&out)))
        })
        .collect()
}

/// A half-rate FEC frame for every tone id, at four amplitudes.
fn tone_frames() -> Vec<Vec<u8>> {
    (0u16..=255)
        .flat_map(|id| [0u8, 40, 90, 127].map(|amp| (id as u8, amp)))
        .map(|(id, amp)| {
            let info = halfrate::dequantize::encode_tone_frame_info(id, amp);
            pack_dibits(&halfrate::frame::encode_frame(&info))
        })
        .collect()
}

/// Half-rate FEC frames for the two non-voice, non-tone kinds of §13.1
/// Table 14 — every silence and erasure `b̂₀` — each between voice frames, so a
/// converter's handling of the state around them is pinned too.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn silence_and_erasure_frames() -> Vec<Vec<u8>> {
    use halfrate::priority::{prioritize, PARAM_COUNT};
    let frame = |b0: u16, b2: u16| {
        let mut b = [0u16; PARAM_COUNT];
        b[0] = b0;
        b[2] = b2;
        pack_dibits(&halfrate::frame::encode_frame(&prioritize(&b)))
    };
    (120u16..=125)
        .flat_map(|b0| [frame(30 + b0 % 7 * 10, 14), frame(b0, 12 + b0 % 5)])
        .collect()
}

/// Tone synthesis: every tone id held for a few frames, then the switch to the
/// next.
fn tones() -> Vec<(String, u64)> {
    let mut rx = Vocoder::new(Rate::HalfRate3600x2450);
    let mut out = Vec::new();
    for frame in tone_frames() {
        for _ in 0..2 {
            out.extend(rx.decode_bits(&frame).expect("frame length"));
        }
    }
    vec![(
        "tones/HalfRate3600x2450".to_string(),
        fnv1a(pcm_bytes(&out)),
    )]
}

/// Encoder input that clean speech never produces: full-scale noise, a clipped
/// square wave, a large DC offset, single-sample impulses and a chirp.
fn awkward_pcm() -> Vec<i16> {
    let mut rng = Lcg(0x4000);
    let mut pcm = Vec::new();
    let frames = 60 * FRAME_SAMPLES;
    pcm.extend((0..frames).map(|_| rng.next_u32() as i16));
    pcm.extend((0..frames).map(|n| {
        if (n / 37) % 2 == 0 {
            i16::MAX
        } else {
            i16::MIN
        }
    }));
    pcm.extend((0..frames).map(|n| 20_000 + ((n % 80) as i16 - 40) * 50));
    pcm.extend((0..frames).map(|n| if n % 211 == 0 { 30_000 } else { 0 }));
    // Integer chirp: the phase step grows steadily, sweeping the band.
    let mut phase: u32 = 0;
    pcm.extend((0..frames as u32).map(|n| {
        phase = phase.wrapping_add(n.wrapping_mul(52_000));
        // Triangle wave from the phase accumulator's top bits.
        let t = (phase >> 16) as i32;
        let tri = if t < 0x8000 { t } else { 0xffff - t };
        ((tri - 0x4000) / 2) as i16
    }));
    pcm
}

fn awkward_encode() -> Vec<(String, u64)> {
    let pcm = awkward_pcm();
    RATES
        .iter()
        .map(|&rate| {
            let mut tx = Vocoder::new(rate);
            let mut rx = Vocoder::new(rate);
            let mut wire = Vec::new();
            let mut decoded = Vec::new();
            for frame in pcm.chunks_exact(FRAME_SAMPLES) {
                let bits = tx.encode_pcm(frame).expect("frame length");
                decoded.extend(rx.decode_bits(&bits).expect("frame length"));
                wire.extend(bits);
            }
            let hash = fnv1a(wire.into_iter().chain(pcm_bytes(&decoded)));
            (format!("awkward_encode/{rate:?}"), hash)
        })
        .collect()
}

/// Rate conversion in every supported direction, over clean frames, corrupted
/// frames and (from half rate) tone, silence and erasure frames. A conversion error is hashed as a
/// marker so that a change in *which* frames fail is drift too.
///
/// The parameter-domain converters use floating-point library functions whose
/// last bit can differ between platforms, so this scenario is only pinned on
/// the platform the snapshot was taken on.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn transcode(sources: &[Source]) -> Vec<(String, u64)> {
    use blip25_vocoder::vocoder::Transcoder;

    let mut rows = Vec::new();
    for (fi, &from) in RATES.iter().enumerate() {
        for &to in &RATES {
            let Ok(mut tc) = Transcoder::new(from, to) else {
                continue;
            };
            let mut rng = Lcg(0x5000 + fi as u64);
            let n = from.frame_bytes();
            let mut out = Vec::new();
            let mut feed = |tc: &mut Transcoder, wire: &[u8]| {
                for f in wire.chunks_exact(n) {
                    match tc.transcode(f) {
                        Ok(bytes) => out.extend(bytes),
                        Err(_) => out.extend(*b"ERR"),
                    }
                }
            };
            for s in probes(sources) {
                tc.reset();
                feed(&mut tc, &s.wire[fi]);
                feed(&mut tc, &corrupt(&s.wire[fi], n, &mut rng));
            }
            if from == Rate::HalfRate3600x2450 {
                tc.reset();
                feed(&mut tc, &tone_frames().concat());
                tc.reset();
                feed(&mut tc, &silence_and_erasure_frames().concat());
            }
            rows.push((format!("transcode/{from:?}->{to:?}"), fnv1a(out)));
        }
    }
    rows
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn transcode(_: &[Source]) -> Vec<(String, u64)> {
    Vec::new()
}

#[test]
fn output_off_the_clean_path_is_unchanged() {
    let (sources, _) = load();
    let mut got = Vec::new();
    got.extend(bit_errors(&sources));
    got.extend(status_ramp(&sources));
    got.extend(soft_decode(&sources, false));
    got.extend(soft_decode(&sources, true));
    got.extend(garbage_frames());
    got.extend(tones());
    got.extend(awkward_encode());
    let n_portable = got.len();
    got.extend(transcode(&sources));

    if std::env::var_os("BLIP25_PRINT_SNAPSHOT").is_some() {
        for (name, hash) in &got {
            println!("    (\"{name}\", {hash:#018x}),");
        }
        return;
    }

    let moved: Vec<&str> = got
        .iter()
        .filter(|(name, hash)| {
            let want = EXPECTED.iter().find(|(n, _)| n == name);
            want.map(|(_, h)| h) != Some(hash)
        })
        .map(|(name, _)| name.as_str())
        .collect();
    assert!(moved.is_empty(), "output changed in: {moved:#?}");
    // Nothing may quietly drop out of the snapshot either.
    let expected_here = if got.len() > n_portable {
        EXPECTED.len()
    } else {
        EXPECTED
            .iter()
            .filter(|(n, _)| !n.starts_with("transcode/"))
            .count()
    };
    assert_eq!(got.len(), expected_here, "scenario set changed");
}
