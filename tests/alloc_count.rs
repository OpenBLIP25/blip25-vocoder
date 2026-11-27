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

use blip25_vocoder::vocoder::{Vocoder, FRAME_SAMPLES, MAX_FRAME_BYTES};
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
