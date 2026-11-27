//! Throughput of the codec over real speech.
//!
//! Input is the audio in `tests/golden_corpus.bin`: 26 Open Speech Repository
//! speakers plus the synthetic tone, silence and level sources. Each iteration
//! runs the whole corpus through a fresh codec, so the reported time divided by
//! the frame count is the steady-state cost of one 20 ms frame, and Criterion's
//! throughput line reads directly as frames per second.
//!
//! ```text
//! cargo bench                       # everything
//! cargo bench -- encode             # one group
//! cargo bench -- --save-baseline before    # then, after a change:
//! cargo bench -- --baseline before
//! ```

#[path = "../tests/common/mod.rs"]
mod common;

use std::hint::black_box;
use std::time::Duration;

use blip25_vocoder::vocoder::{Rate, Transcoder, Vocoder, FRAME_SAMPLES};
use common::{load, Source, RATES};
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};

fn frames(sources: &[Source]) -> u64 {
    sources
        .iter()
        .map(|s| (s.pcm.len() / FRAME_SAMPLES) as u64)
        .sum()
}

fn encode(c: &mut Criterion) {
    let (sources, _) = load();
    let mut group = c.benchmark_group("encode");
    group.throughput(Throughput::Elements(frames(&sources)));
    for rate in RATES {
        group.bench_function(BenchmarkId::from_parameter(format!("{rate:?}")), |b| {
            b.iter(|| {
                for s in &sources {
                    let mut tx = Vocoder::new(rate);
                    for frame in s.pcm.chunks_exact(FRAME_SAMPLES) {
                        black_box(tx.encode_pcm(black_box(frame)).expect("frame length"));
                    }
                }
            });
        });
    }
    group.finish();
}

fn decode(c: &mut Criterion) {
    let (sources, _) = load();
    let mut group = c.benchmark_group("decode");
    group.throughput(Throughput::Elements(frames(&sources)));
    for (ri, rate) in RATES.into_iter().enumerate() {
        group.bench_function(BenchmarkId::from_parameter(format!("{rate:?}")), |b| {
            b.iter(|| {
                for s in &sources {
                    let mut rx = Vocoder::new(rate);
                    for frame in s.wire[ri].chunks_exact(rate.fec_frame_bytes()) {
                        black_box(rx.decode_bits(black_box(frame)).expect("frame length"));
                    }
                }
            });
        });
    }
    group.finish();
}

fn transcode(c: &mut Criterion) {
    let (sources, _) = load();
    let mut group = c.benchmark_group("transcode");
    group.throughput(Throughput::Elements(frames(&sources)));
    let full = Rate::FullRate7200x4400;
    let half = Rate::HalfRate3600x2450;
    for (from, to) in [(full, half), (half, full)] {
        let ri = RATES.iter().position(|&r| r == from).expect("listed rate");
        let name = format!("{from:?}->{to:?}");
        group.bench_function(BenchmarkId::from_parameter(name), |b| {
            b.iter(|| {
                for s in &sources {
                    let mut tc = Transcoder::new(from, to).expect("supported pair");
                    for frame in s.wire[ri].chunks_exact(from.fec_frame_bytes()) {
                        black_box(tc.transcode(black_box(frame)).expect("frame length"));
                    }
                }
            });
        });
    }
    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .sample_size(20)
        .measurement_time(Duration::from_secs(8));
    targets = encode, decode, transcode
}
criterion_main!(benches);
