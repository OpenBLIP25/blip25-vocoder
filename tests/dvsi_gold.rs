//! Conformance against the reference vocoder, end to end through the wire layer.
//!
//! `dvsi_gold.bin` is captured from the reference implementation: the input PCM,
//! the payload bits it emitted for that PCM, and the audio it produced decoding
//! its own bits. Nothing in the fixture passed through this crate — it is the
//! reference's own round trip, frozen.
//!
//! What each side proves:
//!
//! * **Encode** — every wire byte, at all four rates. The reference emits payload
//!   bits; this crate must produce them *and* wrap them in the right wire format,
//!   so a defect in the engine binding, the bit ordering, the FEC coder or the
//!   interleave all show up here.
//! * **Decode** — every output sample, for both codecs. The reference's bits in,
//!   the reference's audio out.
//!
//! The engine's own function-level conformance lives in `src/engine/golden.rs`;
//! this is the layer above it.
//!
//! Format (little-endian), written by `examples/build_dvsi_gold.rs`:
//!
//! ```text
//! magic  "B25GOLD\x01"
//! u32    n_frames
//! i16    pcm[n_frames * 160]                 input audio
//! per rate, in RATES order:
//!     u16  frame_bytes
//!     u32  n_wire
//!     u8   wire[n_wire * frame_bytes]        expected encoder output
//! per codec, AMBE+2 then IMBE:
//!     u32  n_pcm
//!     i16  decoded[n_pcm]                    the reference's own decoded audio
//!     u16  payload_bytes
//!     u32  n_payload
//!     u8   payload[n_payload * payload_bytes]
//! ```

use blip25_vocoder::vocoder::{Rate, Vocoder, FRAME_SAMPLES};

/// The fixture is a capture of the reference vocoder's own behaviour and is
/// **not tracked** — see the module docs. Absent, this test reports what is
/// missing and passes, so a checkout without the capture is not a red suite.
/// Present, it is the strongest check in the repository.
fn gold() -> Option<Vec<u8>> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/dvsi_gold.bin");
    match std::fs::read(&path) {
        Ok(b) => Some(b),
        Err(_) => {
            eprintln!(
                "SKIP: {} is absent. This is the reference-conformance check; it \
                 needs a capture that is not ours to redistribute. Regenerate with \
                 `cargo run --release -p blip25-vocoder --example build_dvsi_gold -- \
                 <capture-dir>`.",
                path.display()
            );
            None
        }
    }
}

/// Rates in the order the fixture stores them.
const RATES: [Rate; 4] = [
    Rate::FullRate7200x4400,
    Rate::FullRate4400x4400,
    Rate::HalfRate3600x2450,
    Rate::HalfRate2450x2450,
];

struct Cursor {
    gold: Vec<u8>,
    at: usize,
}

impl Cursor {
    fn u16(&mut self) -> usize {
        let v = u16::from_le_bytes([self.gold[self.at], self.gold[self.at + 1]]);
        self.at += 2;
        v as usize
    }

    fn u32(&mut self) -> usize {
        let v = u32::from_le_bytes(self.gold[self.at..self.at + 4].try_into().expect("4 bytes"));
        self.at += 4;
        v as usize
    }

    fn bytes(&mut self, n: usize) -> Vec<u8> {
        let s = self.gold[self.at..self.at + n].to_vec();
        self.at += n;
        s
    }

    fn pcm(&mut self, n: usize) -> Vec<i16> {
        self.bytes(2 * n)
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect()
    }
}

/// Walk to the start of the fixture body, returning the input PCM. `None` when
/// the capture is not present in this checkout.
fn open() -> Option<(Cursor, Vec<i16>)> {
    let gold = gold()?;
    assert_eq!(&gold[..8], b"B25GOLD\x01", "bad magic in dvsi_gold.bin");
    let mut c = Cursor { gold, at: 8 };
    let n_frames = c.u32();
    let pcm = c.pcm(n_frames * FRAME_SAMPLES);
    Some((c, pcm))
}

/// Every wire byte this crate emits must equal what the reference emitted for
/// the same audio, at every rate.
///
/// The fixture drops the encoder's pre-roll frame, as the reference's capture
/// does: this crate's frame `i + 1` is the reference's frame `i`.
#[test]
fn encode_is_bit_exact_at_every_rate() {
    let Some((mut c, pcm)) = open() else { return };
    for rate in RATES {
        let frame_bytes = c.u16();
        assert_eq!(frame_bytes, rate.fec_frame_bytes());
        let n_wire = c.u32();
        let want = c.bytes(frame_bytes * n_wire);

        let ours = Vocoder::new(rate).encode(&pcm);
        assert!(
            ours.len() > n_wire,
            "{rate:?}: produced {} frames, need {}",
            ours.len(),
            n_wire + 1
        );
        for i in 0..n_wire {
            assert_eq!(
                ours[i + 1].as_slice(),
                &want[i * frame_bytes..(i + 1) * frame_bytes],
                "{rate:?}: frame {i} differs"
            );
        }
    }
}

/// Decoding the reference's own bits must reproduce the reference's own audio,
/// sample for sample, for both codecs.
#[test]
fn decode_is_sample_exact_for_both_codecs() {
    let Some((mut c, _pcm)) = open() else { return };
    // Skip the four encode blocks.
    for rate in RATES {
        let frame_bytes = c.u16();
        assert_eq!(frame_bytes, rate.fec_frame_bytes());
        let n = c.u32();
        let _ = c.bytes(frame_bytes * n);
    }

    for rate in [Rate::HalfRate2450x2450, Rate::FullRate4400x4400] {
        let n_pcm = c.u32();
        let want = c.pcm(n_pcm);
        let payload_bytes = c.u16();
        let n_payload = c.u32();
        let payload = c.bytes(payload_bytes * n_payload);

        let mut rx = Vocoder::new(rate);
        let mut got: Vec<i16> = Vec::with_capacity(n_pcm);
        for f in payload.chunks_exact(payload_bytes) {
            got.extend(rx.decode_bits(&to_wire(rate, f)).expect("decode"));
        }
        assert!(
            got.len() >= want.len(),
            "{rate:?}: short by {} samples",
            want.len() - got.len()
        );
        for (i, (&a, &b)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(a, b, "{rate:?}: sample {i} differs");
        }
    }
}

/// The capture stores raw payload bits; turn them into this rate's wire frame.
///
/// Both info-only wires are the payload bits as captured: IMBE left-aligned in
/// a 12-byte slot, AMBE+2 as 7 natural-order octets. Neither needs reordering,
/// which is the point — the fixture holds what the reference emitted.
fn to_wire(rate: Rate, payload: &[u8]) -> Vec<u8> {
    match rate {
        Rate::FullRate4400x4400 => payload[..11].to_vec(),
        Rate::HalfRate2450x2450 => payload[..7].to_vec(),
        other => panic!("fixture carries no payload capture for {other:?}"),
    }
}
