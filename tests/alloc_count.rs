//! Heap allocations per frame.
//!
//! The codec core allocates nothing; `conformance/no-std-guard` proves that by
//! building it with no allocator. The `Vocoder` façade around it returns owned
//! `Vec`s, and this test pins how many allocations that costs per frame so the
//! number cannot rise unnoticed. It counts calls into the allocator on the test
//! thread, over every frame of the speech corpus, at every rate.
//!
//! `unsafe` is confined to the `GlobalAlloc` impl below, which only counts and
//! forwards to the system allocator. Integration tests are separate crates, so
//! the library's `forbid(unsafe_code)` is unaffected.

#![allow(unsafe_code)]

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use blip25_vocoder::vocoder::{Vocoder, FRAME_SAMPLES};
use common::{load, RATES};

/// The most allocator calls one `encode_pcm` and one `decode_bits` call made
/// when this was last measured, per rate in [`RATES`] order. Lower these when
/// the façade improves; never raise them without knowing why. One allocation is
/// the returned `Vec`; the rest of the encode count at the two FEC rates is made
/// on the way to the wire frame and varies with the frame.
const PINNED: [(usize, usize); 4] = [(11, 1), (1, 1), (18, 1), (1, 1)];
// TODO: pin `Vocoder::encode_into` and `Vocoder::decode_into` at zero
// allocations per frame once they land.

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
fn allocations_per_frame_do_not_exceed_the_pinned_count() {
    let (sources, _) = load();
    let mut measured = [(0, 0); 4];
    for (ri, rate) in RATES.into_iter().enumerate() {
        let mut tx = Vocoder::new(rate);
        let mut rx = Vocoder::new(rate);
        let (encode, decode) = &mut measured[ri];
        for source in &sources {
            for frame in source.pcm.chunks_exact(FRAME_SAMPLES) {
                let (_, n) = allocations(|| tx.encode_pcm(frame).expect("frame length"));
                *encode = n.max(*encode);
            }
            for frame in source.wire[ri].chunks_exact(rate.fec_frame_bytes()) {
                let (_, n) = allocations(|| rx.decode_bits(frame).expect("frame length"));
                *decode = n.max(*decode);
            }
        }
    }
    println!("worst (encode, decode) allocations per frame: {measured:?}");
    for (ri, rate) in RATES.into_iter().enumerate() {
        assert!(
            measured[ri].0 <= PINNED[ri].0 && measured[ri].1 <= PINNED[ri].1,
            "{rate:?}: (encode, decode) allocations per frame rose from {:?} to {:?}",
            PINNED[ri],
            measured[ri]
        );
    }
}
