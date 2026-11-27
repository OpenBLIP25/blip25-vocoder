//! Helpers shared by the integration tests: the golden-corpus reader and the
//! policy for fixtures that are not tracked in git.
//!
//! Each test binary uses a different subset, hence the `dead_code` allow.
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

/// A small deterministic generator for reproducible corruption patterns.
pub struct Lcg(pub u64);

impl Lcg {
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
}

const CORPUS: &[u8] = include_bytes!("../golden_corpus.bin");

pub const RATES: [Rate; 4] = [
    Rate::FullRate7200x4400,
    Rate::FullRate4400x4400,
    Rate::HalfRate3600x2450,
    Rate::HalfRate2450x2450,
];

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn u16(&mut self) -> u16 {
        let v = u16::from_le_bytes(self.b[self.at..self.at + 2].try_into().unwrap());
        self.at += 2;
        v
    }
    fn u32(&mut self) -> u32 {
        let v = u32::from_le_bytes(self.b[self.at..self.at + 4].try_into().unwrap());
        self.at += 4;
        v
    }
    fn bytes(&mut self, n: usize) -> &'a [u8] {
        let s = &self.b[self.at..self.at + n];
        self.at += n;
        s
    }
    fn pcm(&mut self, n: usize) -> Vec<i16> {
        self.bytes(n * 2)
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect()
    }
    fn name(&mut self) -> String {
        let n = self.u32() as usize;
        String::from_utf8(self.bytes(n).to_vec()).expect("utf8 name")
    }
}

pub struct Source {
    pub name: String,
    pub pcm: Vec<i16>,
    pub wire: [Vec<u8>; 4],
    pub decoded: [Vec<i16>; 2],
}

pub fn load() -> (Vec<Source>, Vec<i16>) {
    assert_eq!(&CORPUS[0..8], b"B25CORP\x01", "fixture magic");
    let mut r = Reader { b: CORPUS, at: 8 };
    let credit_len = r.u32() as usize;
    let credit = core::str::from_utf8(r.bytes(credit_len)).expect("utf8 credit");
    assert!(
        credit.contains("Open Speech Repository"),
        "the fixture must carry its source credit, found {credit:?}"
    );

    let n = r.u32() as usize;
    let mut sources = Vec::with_capacity(n);
    for _ in 0..n {
        let name = r.name();
        let n_frames = r.u32() as usize;
        let pcm = r.pcm(n_frames * FRAME_SAMPLES);
        let wire = core::array::from_fn(|_| {
            let _frame_bytes = r.u16();
            let n_wire = r.u32() as usize;
            r.bytes(n_wire).to_vec()
        });
        let decoded = core::array::from_fn(|_| {
            let n_pcm = r.u32() as usize;
            r.pcm(n_pcm)
        });
        sources.push(Source {
            name,
            pcm,
            wire,
            decoded,
        });
    }
    let n_conceal = r.u32() as usize;
    let conceal = r.pcm(n_conceal);
    assert_eq!(r.at, CORPUS.len(), "fixture has trailing bytes");
    (sources, conceal)
}
