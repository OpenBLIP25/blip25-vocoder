//! Memory soak for the streaming APIs.
//!
//! Runs [`LiveEncoder`], [`Vocoder::decode_stream`] and [`LiveDecoder`] for
//! several thousand frames each and checks two things:
//!
//! * the residue buffers stay below one frame (`pending_samples`,
//!   `pending_bytes`), on every platform;
//! * on Linux, resident memory does not grow between a post-warm-up snapshot
//!   and the end of the run.
//!
//! The memory check reads `VmRSS` from `/proc/self/status`. RSS moves in whole
//! pages and depends on what the allocator returns to the kernel, so this is a
//! coarse check: with the frame counts and [`RSS_DELTA_LIMIT`] below it catches
//! a leak of roughly 1 KiB per encoded frame or 150 bytes per decoded frame,
//! and nothing slower than that. `tests/alloc_count.rs` counts allocations per
//! frame exactly; this test covers retained growth over a long run, which a
//! per-frame count cannot see.
//!
//! All phases run inside one `#[test]` so that no sibling test allocates in the
//! same process between the two snapshots.

mod common;

use blip25_vocoder::vocoder::{LiveDecoder, LiveEncoder, Rate, Vocoder, FRAME_SAMPLES};
use common::Lcg;

const HALF: Rate = Rate::HalfRate3600x2450;

/// Growth allowed per phase. Steady-state growth is zero; the margin absorbs
/// page-granular allocator noise.
const RSS_DELTA_LIMIT: usize = 2 * 1024 * 1024;

/// Two sines plus noise with a slow amplitude wobble: voiced-looking input
/// whose gain and voicing keep moving.
fn synth_frame(lcg: &mut Lcg, t: &mut f64) -> [i16; FRAME_SAMPLES] {
    use std::f64::consts::TAU;
    core::array::from_fn(|_| {
        let noise = (f64::from(lcg.next_u32()) / f64::from(u32::MAX) - 0.5) * 900.0;
        let wobble = 0.75 + 0.25 * (TAU * 2.3 * *t).sin();
        let v = wobble * (6000.0 * (TAU * 211.0 * *t).sin() + 2200.0 * (TAU * 733.0 * *t).sin())
            + noise;
        *t += 1.0 / 8000.0;
        v.clamp(-30000.0, 30000.0) as i16
    })
}

/// Resident set size in bytes, or `None` where `/proc` is not available.
fn rss_bytes() -> Option<usize> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find_map(|l| l.strip_prefix("VmRSS:"))?;
    let kib: usize = line.trim().trim_end_matches("kB").trim().parse().ok()?;
    Some(kib * 1024)
}

/// Fail if resident memory grew by more than the limit over `frames` frames.
fn check_growth(what: &str, before: Option<usize>, frames: usize) {
    let (Some(before), Some(after)) = (before, rss_bytes()) else {
        return;
    };
    let delta = after.saturating_sub(before);
    let per_frame = delta as f64 / frames as f64;
    eprintln!("[soak] {what}: {frames} frames, RSS +{delta} bytes ({per_frame:.1} B/frame)");
    assert!(
        delta < RSS_DELTA_LIMIT,
        "{what}: RSS grew {delta} bytes over {frames} frames ({per_frame:.1} B/frame)"
    );
}

fn soak_live_encoder(rate: Rate) {
    const WARMUP: usize = 200;
    const SOAK: usize = 2_000;

    let mut enc = LiveEncoder::new(rate);
    let mut lcg = Lcg(0xB1_1925);
    let mut t = 0.0f64;
    let mut frames_out = 0usize;

    let mut feed = |enc: &mut LiveEncoder, frames: usize| {
        for _ in 0..frames {
            let pcm = synth_frame(&mut lcg, &mut t);
            // Split each frame unevenly so the residue buffer is always in use.
            for chunk in [&pcm[..37], &pcm[37..]] {
                for bits in enc.push(chunk) {
                    assert_eq!(bits.expect("encode").len(), rate.fec_frame_bytes());
                    frames_out += 1;
                }
                assert!(enc.pending_samples() < FRAME_SAMPLES);
            }
        }
    };

    feed(&mut enc, WARMUP);
    let before = rss_bytes();
    feed(&mut enc, SOAK);
    check_growth(&format!("LiveEncoder({rate:?})"), before, SOAK);

    assert_eq!(frames_out, WARMUP + SOAK);
    let tail = enc.flush().expect("flush");
    assert_eq!(tail.len(), 1, "flush emits the codec's one held frame");
    assert_eq!(enc.pending_samples(), 0);
}

/// One frame from the pool, or now and then nine random bytes, which the
/// decoder must conceal without keeping anything.
fn next_frame(pool: &[Vec<u8>], lcg: &mut Lcg, out: &mut Vec<u8>) {
    let pick = lcg.below(pool.len() as u32 + 1) as usize;
    match pool.get(pick) {
        Some(frame) => out.extend_from_slice(frame),
        None => out.extend(lcg.bytes(HALF.fec_frame_bytes())),
    }
}

fn soak_decode_stream(pool: &[Vec<u8>]) {
    const WARMUP: usize = 2_000;
    const SOAK: usize = 15_000;
    const CHUNK: usize = 10;

    let mut voc = Vocoder::new(HALF);
    let mut lcg = Lcg(0xDEC_0DE);
    let mut buf = Vec::with_capacity(CHUNK * HALF.fec_frame_bytes());

    let mut run = |voc: &mut Vocoder, frames: usize| {
        for _ in 0..frames / CHUNK {
            buf.clear();
            for _ in 0..CHUNK {
                next_frame(pool, &mut lcg, &mut buf);
            }
            let mut decoded = 0;
            for pcm in voc.decode_stream(&buf) {
                assert_eq!(pcm.expect("decode").len(), FRAME_SAMPLES);
                decoded += 1;
            }
            assert_eq!(decoded, CHUNK);
        }
    };

    run(&mut voc, WARMUP);
    let before = rss_bytes();
    run(&mut voc, SOAK);
    check_growth("DecodeStream", before, SOAK);
}

fn soak_live_decoder(pool: &[Vec<u8>]) {
    const WARMUP: usize = 1_000;
    const SOAK: usize = 6_000;

    let mut dec = LiveDecoder::new(HALF);
    let mut lcg = Lcg(0x11FE);
    let mut frames_out = 0usize;

    let mut run = |dec: &mut LiveDecoder, frames: usize| {
        let mut wire: Vec<u8> = Vec::new();
        let mut fed = 0usize;
        while fed < frames || !wire.is_empty() {
            while wire.len() < 64 && fed < frames {
                next_frame(pool, &mut lcg, &mut wire);
                fed += 1;
            }
            // Pushes of 1 to 23 bytes never line up with the 9-byte frame.
            let take = (1 + lcg.below(23) as usize).min(wire.len());
            let chunk: Vec<u8> = wire.drain(..take).collect();
            for pcm in dec.push(&chunk) {
                assert_eq!(pcm.expect("decode").len(), FRAME_SAMPLES);
                frames_out += 1;
            }
            assert!(dec.pending_bytes() < HALF.fec_frame_bytes());
        }
    };

    run(&mut dec, WARMUP);
    let before = rss_bytes();
    run(&mut dec, SOAK);
    check_growth("LiveDecoder", before, SOAK);
    assert_eq!(frames_out, WARMUP + SOAK);
}

/// A small pool of real half-rate frames for the decode phases.
fn frame_pool() -> Vec<Vec<u8>> {
    let mut lcg = Lcg(0x9001);
    let mut t = 0.0f64;
    let pcm: Vec<i16> = (0..16)
        .flat_map(|_| synth_frame(&mut lcg, &mut t))
        .collect();
    let pool = Vocoder::new(HALF).encode(&pcm);
    assert!(!pool.is_empty());
    pool
}

#[test]
fn streaming_memory_stays_bounded() {
    let pool = frame_pool();
    for rate in common::RATES {
        soak_live_encoder(rate);
    }
    soak_decode_stream(&pool);
    soak_live_decoder(&pool);
}
