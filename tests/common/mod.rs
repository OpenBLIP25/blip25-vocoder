//! Helpers shared by the integration tests and the benchmark: the
//! golden-corpus reader, the policy for fixtures that are not tracked in git, a
//! little-endian cursor, a seeded generator and dibit packing.
//!
//! `conformance/roundtrip` mounts this file as its `testkit` module, so the
//! conformance tools read fixtures and pack dibits with the same code the tests
//! do. Each user needs a different subset, hence the `dead_code` allow.
#![allow(dead_code)]

use blip25_vocoder::vocoder::{Rate, FRAME_SAMPLES};

/// Read a reference-vocoder capture that is not tracked in git.
///
/// The captures are not ours to redistribute, so a fresh checkout does not have
/// them and the tests that need them report `SKIP` and pass. Set
/// `BLIP25_REQUIRE_GOLD=1` to turn a missing capture into a failure — do this
/// for any change to the codec, so a skipped oracle can never pass for a green
/// one.
pub fn untracked_fixture(name: &str) -> Option<Vec<u8>> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(name);
    match std::fs::read(&path) {
        Ok(bytes) => Some(bytes),
        Err(_) if std::env::var_os("BLIP25_REQUIRE_GOLD").is_some() => panic!(
            "{} is absent and BLIP25_REQUIRE_GOLD is set",
            path.display()
        ),
        Err(_) => {
            eprintln!(
                "SKIP: {} is absent. It is a capture of the reference vocoder and \
                 is not ours to redistribute.",
                path.display()
            );
            None
        }
    }
}

/// FNV-1a over a byte stream; enough to notice any changed output byte.
pub fn fnv1a(bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes.into_iter().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// A small deterministic generator for reproducible test input.
///
/// `next_u32` is the primitive. The hashes pinned in `drift_snapshot` depend on
/// its exact sequence, so it must not change.
pub struct Lcg(pub u64);

impl Lcg {
    /// The next 32 bits.
    pub fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 32) as u32
    }

    /// Uniform in `0..n`.
    pub fn below(&mut self, n: u32) -> u32 {
        self.next_u32() % n
    }

    /// The next byte.
    pub fn next_u8(&mut self) -> u8 {
        (self.next_u32() >> 24) as u8
    }

    /// The next 16 bits.
    pub fn next_u16(&mut self) -> u16 {
        (self.next_u32() >> 16) as u16
    }

    /// Full-range `i16`.
    pub fn next_i16(&mut self) -> i16 {
        self.next_u16() as i16
    }

    /// Full-range `i8`, including `i8::MIN`, whose negation overflows.
    pub fn next_i8(&mut self) -> i8 {
        self.next_u8() as i8
    }

    /// `n` random bytes.
    pub fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next_u8()).collect()
    }

    /// `n` random soft bits.
    pub fn i8s(&mut self, n: usize) -> Vec<i8> {
        (0..n).map(|_| self.next_i8()).collect()
    }

    /// `N` random dibits, each in `0..4`.
    pub fn dibits<const N: usize>(&mut self) -> [u8; N] {
        core::array::from_fn(|_| self.next_u8() & 3)
    }
}

/// Unpack wire bytes into dibits, most significant bit first: 9 bytes give the
/// 36 dibits of a half-rate frame, 18 bytes the 72 of a full-rate frame.
pub fn unpack_dibits<const N: usize>(bytes: &[u8]) -> [u8; N] {
    core::array::from_fn(|i| (bytes[i / 4] >> (6 - 2 * (i % 4))) & 3)
}

/// Pack dibits into wire bytes, most significant bit first. The inverse of
/// [`unpack_dibits`]; `dibits.len()` must be a multiple of four.
pub fn pack_dibits(dibits: &[u8]) -> Vec<u8> {
    assert_eq!(dibits.len() % 4, 0, "dibits do not fill whole bytes");
    dibits
        .chunks_exact(4)
        .map(|c| c.iter().fold(0u8, |byte, d| (byte << 2) | (d & 3)))
        .collect()
}

/// A little-endian read cursor over a fixture.
pub struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    /// A cursor at the start of `bytes`.
    pub fn new(bytes: &'a [u8]) -> Self {
        Cursor { bytes, at: 0 }
    }

    /// True once every byte has been read.
    pub fn is_at_end(&self) -> bool {
        self.at == self.bytes.len()
    }

    /// The next `n` bytes.
    pub fn bytes(&mut self, n: usize) -> &'a [u8] {
        let s = &self.bytes[self.at..self.at + n];
        self.at += n;
        s
    }

    /// The next `u16`, widened.
    pub fn u16(&mut self) -> usize {
        let b = self.bytes(2);
        usize::from(u16::from_le_bytes([b[0], b[1]]))
    }

    /// The next `u32`, widened.
    pub fn u32(&mut self) -> usize {
        let b = self.bytes(4);
        u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize
    }

    /// The next `n` 16-bit samples.
    pub fn pcm(&mut self, n: usize) -> Vec<i16> {
        self.bytes(n * 2)
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect()
    }

    /// A `u32` length followed by that many bytes of UTF-8.
    pub fn string(&mut self) -> &'a str {
        let n = self.u32();
        core::str::from_utf8(self.bytes(n)).expect("fixture string is UTF-8")
    }
}

const CORPUS: &[u8] = include_bytes!("../golden_corpus.bin");

/// The four rates, in the order every fixture stores them.
pub const RATES: [Rate; 4] = [
    Rate::FullRate7200x4400,
    Rate::FullRate4400x4400,
    Rate::HalfRate3600x2450,
    Rate::HalfRate2450x2450,
];

/// One source of `tests/golden_corpus.bin`.
pub struct Source {
    /// Speaker or synthetic-source name; synthetic names start with `syn-`.
    pub name: String,
    /// Input audio, a whole number of frames.
    pub pcm: Vec<i16>,
    /// The encoder's output at each of [`RATES`], frames concatenated.
    pub wire: [Vec<u8>; 4],
    /// The decoder's output at full rate and at half rate, both with FEC.
    pub decoded: [Vec<i16>; 2],
}

/// Parse `tests/golden_corpus.bin`: every source, then the concealment-ramp
/// audio. The layout is documented in `tests/golden_corpus.rs`.
pub fn load() -> (Vec<Source>, Vec<i16>) {
    let mut r = Cursor::new(CORPUS);
    assert_eq!(r.bytes(8), b"B25CORP\x01", "fixture magic");
    let credit = r.string();
    assert!(
        credit.contains("Open Speech Repository"),
        "the fixture must carry its source credit, found {credit:?}"
    );

    let n = r.u32();
    let mut sources = Vec::with_capacity(n);
    for _ in 0..n {
        let name = r.string().to_string();
        let n_frames = r.u32();
        let pcm = r.pcm(n_frames * FRAME_SAMPLES);
        let wire = core::array::from_fn(|_| {
            let _frame_bytes = r.u16();
            let n_wire = r.u32();
            r.bytes(n_wire).to_vec()
        });
        let decoded = core::array::from_fn(|_| {
            let n_pcm = r.u32();
            r.pcm(n_pcm)
        });
        sources.push(Source {
            name,
            pcm,
            wire,
            decoded,
        });
    }
    let n_conceal = r.u32();
    let conceal = r.pcm(n_conceal);
    assert!(r.is_at_end(), "fixture has trailing bytes");
    (sources, conceal)
}
