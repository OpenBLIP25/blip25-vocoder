//! Heap allocations per frame.
//!
//! The codec core allocates nothing; `conformance/no-std-guard` proves that by
//! building it with no allocator. The `Vocoder` façade around it returns owned
//! `Vec`s from its convenience methods and nothing from its caller-buffer
//! (`_into`) methods. This test pins both so neither number can rise unnoticed.
//! It counts calls into the allocator on the test thread, over every frame of
//! the speech corpus, at every rate.
//!
//! `unsafe` is confined to the `GlobalAlloc` impl below, which only counts and
//! forwards to the system allocator. Integration tests are separate crates, so
//! the library's `forbid(unsafe_code)` is unaffected.

#![allow(unsafe_code)]

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use blip25_vocoder::vocoder::{
    FrameStatus, LiveDecoder, LiveEncoder, Transcoder, Vocoder, FRAME_SAMPLES, MAX_FRAME_BYTES,
    MAX_INFO_VECTORS,
};
use common::{load, RATES};

/// Allocator calls per frame once the codec is warm. The owned-`Vec` methods
/// make exactly one, for the buffer they return; the caller-buffer methods make
/// none. The first frame after start-up is excluded: it builds the wire
/// layer's lookup tables, once per process.
const VEC_API: usize = 1;
const INTO_API: usize = 0;

thread_local! {
    /// Allocator calls made by this thread. Per-thread, so the test harness's
    /// own threads cannot disturb the count.
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

struct Counting;

// SAFETY: every method forwards its arguments unchanged to `System`, which
// upholds the `GlobalAlloc` contract. The counter is a `Cell` with a constant
// initialiser and no destructor, so touching it never allocates.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|n| n.set(n.get() + 1));
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|n| n.set(n.get() + 1));
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.with(|n| n.set(n.get() + 1));
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Run `f` and return how many times it called the allocator.
fn allocations<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let before = ALLOCATIONS.with(Cell::get);
    let out = f();
    (out, ALLOCATIONS.with(Cell::get) - before)
}

#[test]
fn the_counter_counts() {
    let (v, n) = allocations(|| vec![0u8; 64]);
    assert_eq!((v.len(), n), (64, 1));
    let (_, n) = allocations(|| std::hint::black_box(1 + 1));
    assert_eq!(n, 0);
}

#[test]
fn steady_state_allocations_per_frame_are_pinned() {
    let (sources, _) = load();
    for (ri, rate) in RATES.into_iter().enumerate() {
        let mut tx = Vocoder::new(rate);
        let mut rx = Vocoder::new(rate);
        let mut tx_into = Vocoder::new(rate);
        let mut rx_into = Vocoder::new(rate);
        let mut wire = [0u8; MAX_FRAME_BYTES];
        let mut pcm = [0i16; FRAME_SAMPLES];

        // Warm-up: one frame through every path builds the one-time tables.
        let first: &[i16; FRAME_SAMPLES] = sources[0].pcm[..FRAME_SAMPLES].try_into().unwrap();
        let warm = tx.encode_pcm(first).expect("frame length");
        rx.decode_bits(&warm).expect("frame length");
        tx_into.encode_into(first, &mut wire).expect("buffer size");
        rx_into.decode_into(&warm, &mut pcm).expect("frame length");

        let mut worst = [0usize; 4];
        for source in &sources {
            for frame in source.pcm.chunks_exact(FRAME_SAMPLES) {
                let frame: &[i16; FRAME_SAMPLES] = frame.try_into().unwrap();
                let (_, n) = allocations(|| tx.encode_pcm(frame).expect("frame length"));
                worst[0] = worst[0].max(n);
                let (_, n) = allocations(|| tx_into.encode_into(frame, &mut wire).expect("size"));
                worst[2] = worst[2].max(n);
            }
            for frame in source.wire[ri].chunks_exact(rate.frame_bytes()) {
                let (_, n) = allocations(|| rx.decode_bits(frame).expect("frame length"));
                worst[1] = worst[1].max(n);
                let (_, n) = allocations(|| rx_into.decode_into(frame, &mut pcm).expect("length"));
                worst[3] = worst[3].max(n);
            }
        }
        assert_eq!(
            worst,
            [VEC_API, VEC_API, INTO_API, INTO_API],
            "{rate:?}: worst allocations per frame for \
             [encode_pcm, decode_bits, encode_into, decode_into]"
        );
    }
}

/// The largest count `f` reaches over `items`, after one uncounted warm-up
/// call on the first item.
fn worst<T: Copy>(items: &[T], mut f: impl FnMut(T)) -> usize {
    f(items[0]);
    items
        .iter()
        .map(|&item| allocations(|| f(item)).1)
        .max()
        .unwrap_or(0)
}

/// Every caller-buffer method not covered above, at every rate, over a slice of
/// the corpus: the info-vector pair, decode with a channel status, soft
/// decode, the encoder flush, the erasure frame, the streaming wrappers and
/// every transcoding pair.
#[test]
fn the_remaining_caller_buffer_methods_allocate_nothing() {
    let (sources, _) = load();
    let source = &sources[0];
    let frames: Vec<&[i16; FRAME_SAMPLES]> = source
        .pcm
        .chunks_exact(FRAME_SAMPLES)
        .map(|f| f.try_into().unwrap())
        .collect();

    for (ri, rate) in RATES.into_iter().enumerate() {
        let wire: Vec<&[u8]> = source.wire[ri].chunks_exact(rate.frame_bytes()).collect();
        let mut pcm = [0i16; FRAME_SAMPLES];
        let mut out = [0u8; MAX_FRAME_BYTES];
        let mut counts = Vec::new();

        let mut tx = Vocoder::new(rate);
        let mut rx = Vocoder::new(rate);
        let mut info = [0u16; MAX_INFO_VECTORS];
        counts.push((
            "encode_info_into + decode_info_into",
            worst(&frames, |frame| {
                let n = tx.encode_info_into(frame, &mut info).expect("size");
                rx.decode_info_into(&info[..n], FrameStatus::CLEAN, &mut pcm)
                    .expect("count");
            }),
        ));
        counts.push((
            "flush_encode_into",
            allocations(|| tx.flush_encode_into(&mut out).expect("size")).1,
        ));

        let mut rx = Vocoder::new(rate);
        let statuses = [
            FrameStatus::CLEAN,
            FrameStatus::new(3, false),
            FrameStatus::LOST,
        ];
        let mut turn = 0;
        counts.push((
            "decode_with_status_into",
            worst(&wire, |frame| {
                turn += 1;
                rx.decode_with_status_into(frame, statuses[turn % 3], &mut pcm)
                    .expect("length");
            }),
        ));

        if rate.has_fec() {
            let mut rx = Vocoder::new(rate);
            let mut llrs = vec![0i8; rate.frame_bytes() * 8];
            counts.push((
                "decode_soft_into",
                worst(&wire, |frame| {
                    for (b, llr) in llrs.iter_mut().enumerate() {
                        let one = (frame[b / 8] >> (7 - b % 8)) & 1 == 1;
                        // Mostly confident, with every 29th bit weakly wrong.
                        *llr = match (one, b % 29 == 0) {
                            (true, false) => 90,
                            (false, false) => -90,
                            (true, true) => -2,
                            (false, true) => 2,
                        };
                    }
                    rx.decode_soft_into(&llrs, &mut pcm).expect("llr count");
                }),
            ));
        }

        counts.push((
            "erasure_frame_into",
            allocations(|| rate.erasure_frame_into(&mut out).expect("size")).1,
        ));

        // The streaming wrappers, fed in pieces that do not line up with
        // frames. Their buffers are allocated when they are built.
        let mut enc = LiveEncoder::new(rate);
        let mut dec = LiveDecoder::new(rate);
        let mut seen = 0usize;
        let pieces: Vec<&[i16]> = source.pcm.chunks(131).collect();
        counts.push((
            "LiveEncoder::push_with",
            worst(&pieces, |piece| {
                enc.push_with(piece, |frame| seen += frame.len())
            }),
        ));
        counts.push((
            "LiveEncoder::flush_with",
            allocations(|| enc.flush_with(|frame| seen += frame.len())).1,
        ));
        let pieces: Vec<&[u8]> = source.wire[ri].chunks(7).collect();
        counts.push((
            "LiveDecoder::push_with",
            worst(&pieces, |piece| {
                dec.push_with(piece, |pcm| seen += pcm.len())
            }),
        ));
        assert!(seen > 0);

        for to in RATES {
            let Ok(mut transcoder) = Transcoder::new(rate, to) else {
                continue;
            };
            counts.push((
                "transcode_into",
                worst(&wire, |frame| {
                    transcoder.transcode_into(frame, &mut out).expect("length");
                }),
            ));
        }

        for (method, n) in counts {
            assert_eq!(n, INTO_API, "{rate:?}: {method} allocated");
        }
    }
}
