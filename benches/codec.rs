//! Throughput of the codec over real speech.
//!
//! Input is the audio in `tests/golden_corpus.bin`: 26 Open Speech Repository
//! speakers plus the synthetic tone, silence and level sources. Each iteration
//! runs the whole corpus through a fresh codec, so the reported time divided by
//! the frame count is the steady-state cost of one 20 ms frame, and Criterion's
//! throughput line reads directly as frames per second.
//!
//! Groups:
//!
//! * `encode`, `decode`, `transcode`: the `Vocoder` and `Transcoder` façade.
//! * `decode_soft`: soft-decision decode from LLRs, at the two FEC rates.
//! * `decode_info`: the codec without the wire layer, from info vectors.
//! * `fec`: the wire layer alone (`frame::encode_frame`, `decode_frame`,
//!   `decode_frame_soft`) for both codecs. No audio is produced.
//!
//! ```text
//! cargo bench                       # everything
//! cargo bench -- encode             # one group
//! cargo bench -- --save-baseline before    # then, after a change:
//! cargo bench -- --baseline before
//! ```

// `criterion_group!` expands to an undocumented `pub fn`.
#![allow(missing_docs)]

#[path = "../tests/common/mod.rs"]
mod common;

use std::hint::black_box;
use std::time::Duration;

use blip25_vocoder::vocoder::{FrameStatus, Rate, Transcoder, Vocoder, FRAME_SAMPLES};
use blip25_vocoder::{fullrate, halfrate};
use common::{load, unpack_dibits, Source, RATES};
use criterion::measurement::WallTime;
use criterion::{
    criterion_group, criterion_main, BenchmarkGroup, BenchmarkId, Criterion, Throughput,
};

const FULL: Rate = Rate::FullRate7200x4400;
const HALF: Rate = Rate::HalfRate3600x2450;

fn rate_index(rate: Rate) -> usize {
    RATES.iter().position(|&r| r == rate).expect("listed rate")
}

/// A group whose throughput is the corpus frame count.
fn group<'a>(c: &'a mut Criterion, name: &str, sources: &[Source]) -> BenchmarkGroup<'a, WallTime> {
    let frames: usize = sources.iter().map(|s| s.pcm.len() / FRAME_SAMPLES).sum();
    let mut group = c.benchmark_group(name);
    group.throughput(Throughput::Elements(frames as u64));
    group
}

/// Every wire frame of the corpus at `rate`, source after source.
fn wire_frames(sources: &[Source], rate: Rate) -> impl Iterator<Item = &[u8]> {
    let ri = rate_index(rate);
    sources
        .iter()
        .flat_map(move |s| s.wire[ri].chunks_exact(rate.fec_frame_bytes()))
}

/// One confident LLR per channel bit: positive for 1, negative for 0.
fn llrs(frame: &[u8]) -> Vec<i8> {
    (0..frame.len() * 8)
        .map(|b| match (frame[b / 8] >> (7 - b % 8)) & 1 {
            1 => 100,
            _ => -100,
        })
        .collect()
}

fn encode(c: &mut Criterion) {
    let (sources, _) = load();
    let mut group = group(c, "encode", &sources);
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
    let mut group = group(c, "decode", &sources);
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

fn decode_soft(c: &mut Criterion) {
    let (sources, _) = load();
    let mut group = group(c, "decode_soft", &sources);
    for rate in [FULL, HALF] {
        let ri = rate_index(rate);
        let soft: Vec<Vec<Vec<i8>>> = sources
            .iter()
            .map(|s| {
                s.wire[ri]
                    .chunks_exact(rate.fec_frame_bytes())
                    .map(llrs)
                    .collect()
            })
            .collect();
        group.bench_function(BenchmarkId::from_parameter(format!("{rate:?}")), |b| {
            b.iter(|| {
                for source in &soft {
                    let mut rx = Vocoder::new(rate);
                    for frame in source {
                        black_box(rx.decode_soft(black_box(frame)).expect("llr count"));
                    }
                }
            });
        });
    }
    group.finish();
}

/// The info vectors of every frame of each source, FEC already removed.
fn info_vectors(sources: &[Source], rate: Rate) -> Vec<Vec<Vec<u16>>> {
    let ri = rate_index(rate);
    sources
        .iter()
        .map(|s| {
            s.wire[ri]
                .chunks_exact(rate.fec_frame_bytes())
                .map(|f| match rate {
                    FULL => fullrate::frame::decode_frame(&unpack_dibits(f))
                        .info
                        .to_vec(),
                    _ => halfrate::frame::decode_frame(&unpack_dibits(f))
                        .info
                        .to_vec(),
                })
                .collect()
        })
        .collect()
}

fn decode_info(c: &mut Criterion) {
    let (sources, _) = load();
    let mut group = group(c, "decode_info", &sources);
    for rate in [FULL, HALF] {
        let info = info_vectors(&sources, rate);
        group.bench_function(BenchmarkId::from_parameter(format!("{rate:?}")), |b| {
            b.iter(|| {
                for source in &info {
                    let mut rx = Vocoder::new(rate);
                    for frame in source {
                        black_box(
                            rx.decode_info(black_box(frame), FrameStatus::CLEAN)
                                .expect("info length"),
                        );
                    }
                }
            });
        });
    }
    group.finish();
}

fn fec(c: &mut Criterion) {
    let (sources, _) = load();
    let mut group = group(c, "fec", &sources);

    let full: Vec<[u8; 72]> = wire_frames(&sources, FULL).map(unpack_dibits).collect();
    let full_info: Vec<[u16; 8]> = full
        .iter()
        .map(|d| fullrate::frame::decode_frame(d).info)
        .collect();
    let full_soft: Vec<[i8; fullrate::fec::SOFT_BITS]> = wire_frames(&sources, FULL)
        .map(|f| llrs(f).try_into().expect("144 soft bits"))
        .collect();
    group.bench_function("full/encode_frame", |b| {
        b.iter(|| {
            for info in &full_info {
                black_box(fullrate::frame::encode_frame(black_box(info)));
            }
        });
    });
    group.bench_function("full/decode_frame", |b| {
        b.iter(|| {
            for dibits in &full {
                black_box(fullrate::frame::decode_frame(black_box(dibits)));
            }
        });
    });
    group.bench_function("full/decode_frame_soft", |b| {
        b.iter(|| {
            for soft in &full_soft {
                black_box(fullrate::frame::decode_frame_soft(black_box(soft)));
            }
        });
    });

    let half: Vec<[u8; halfrate::frame::DIBITS_PER_FRAME]> =
        wire_frames(&sources, HALF).map(unpack_dibits).collect();
    let half_info: Vec<[u16; 4]> = half
        .iter()
        .map(|d| halfrate::frame::decode_frame(d).info)
        .collect();
    let half_soft: Vec<[i8; halfrate::frame::SOFT_BITS]> = wire_frames(&sources, HALF)
        .map(|f| llrs(f).try_into().expect("72 soft bits"))
        .collect();
    group.bench_function("half/encode_frame", |b| {
        b.iter(|| {
            for info in &half_info {
                black_box(halfrate::frame::encode_frame(black_box(info)));
            }
        });
    });
    group.bench_function("half/decode_frame", |b| {
        b.iter(|| {
            for dibits in &half {
                black_box(halfrate::frame::decode_frame(black_box(dibits)));
            }
        });
    });
    group.bench_function("half/decode_frame_soft", |b| {
        b.iter(|| {
            for soft in &half_soft {
                black_box(halfrate::frame::decode_frame_soft(black_box(soft)));
            }
        });
    });
    group.finish();
}

fn transcode(c: &mut Criterion) {
    let (sources, _) = load();
    let mut group = group(c, "transcode", &sources);
    for (from, to) in [(FULL, HALF), (HALF, FULL)] {
        let ri = rate_index(from);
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
    targets = encode, decode, decode_soft, decode_info, fec, transcode
}
criterion_main!(benches);
