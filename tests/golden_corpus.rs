//! Regression corpus — does the codec still produce what it produced?
//!
//! **This is not a correctness test.** Every byte of `golden_corpus.bin` was
//! produced by this crate, so it can only ever detect *change*. If the codec
//! were wrong, this fixture would faithfully preserve the wrongness. The
//! correctness claim rests on `dvsi_gold.rs`, which replays a capture from the
//! reference vocoder — data that is not ours to redistribute and therefore
//! stays in the repository rather than in the published crate.
//!
//! What that leaves this test doing, which is worth doing:
//!
//! * **Drift.** Any edit that changes a single output sample fails here,
//!   naming the source and the rate.
//! * **Cross-platform bit-exactness.** The fixture is frozen bytes, so it
//!   cannot move with the host. A float divergence on aarch64 or Windows shows
//!   up as a mismatch; a test that compared the façade against the engine would
//!   not, because both sides would move together. This is what the CI matrix
//!   runs.
//! * **It ships.** A consumer, a distro packager or a CI runner can verify the
//!   build they have without the reference corpus.
//!
//! Speech is from the Open Speech Repository (Harvard sentences, American
//! English), credited per their request — see `ATTRIBUTION.md`. Synthetic
//! sources (`syn-*`) cover what clean studio speech never reaches: tone
//! synthesis, the silence descriptor, near-clipping and near-floor levels,
//! transients and broadband noise.
//!
//! Regenerate with `examples/build_golden_corpus.rs`, and only when output is
//! *meant* to change — run `dvsi_gold` first, because regenerating agrees with
//! whatever the code does at that moment, mistakes included.
//!
//! Format (little-endian), written by that example:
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

use blip25_vocoder::vocoder::{FrameStatus, Rate, Vocoder, FRAME_SAMPLES};

const CORPUS: &[u8] = include_bytes!("golden_corpus.bin");

const RATES: [Rate; 4] = [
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

struct Source {
    name: String,
    pcm: Vec<i16>,
    wire: [Vec<u8>; 4],
    decoded: [Vec<i16>; 2],
}

fn load() -> (Vec<Source>, Vec<i16>) {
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
        let mut dibits = [0u8; 36];
        for (j, slot) in dibits.iter_mut().enumerate() {
            let hi = (bits[(2 * j) / 8] >> (7 - ((2 * j) % 8))) & 1;
            let lo = (bits[(2 * j + 1) / 8] >> (7 - ((2 * j + 1) % 8))) & 1;
            *slot = (hi << 1) | lo;
        }
        let info = blip25_vocoder::halfrate::frame::decode_frame(&dibits).info;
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
