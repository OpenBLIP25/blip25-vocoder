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
//! Format (little-endian), written by the `build_dvsi_gold` example in `conformance/roundtrip`:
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

mod common;

use blip25_vocoder::vocoder::{Rate, Vocoder, FRAME_SAMPLES};
use common::{Cursor, RATES};

/// The capture, or `None` when it is not present in this checkout.
fn gold() -> Option<Vec<u8>> {
    let gold = common::untracked_fixture("dvsi_gold.bin")?;
    assert_eq!(&gold[..8], b"B25GOLD\x01", "bad magic in dvsi_gold.bin");
    Some(gold)
}

/// A cursor at the first per-rate block, and the input PCM that precedes it.
fn open(gold: &[u8]) -> (Cursor<'_>, Vec<i16>) {
    let mut c = Cursor::new(&gold[8..]);
    let n_frames = c.u32();
    let pcm = c.pcm(n_frames * FRAME_SAMPLES);
    (c, pcm)
}

/// Every wire byte this crate emits must equal what the reference emitted for
/// the same audio, at every rate.
///
/// The fixture drops the encoder's pre-roll frame, as the reference's capture
/// does: this crate's frame `i + 1` is the reference's frame `i`.
#[test]
fn encode_is_bit_exact_at_every_rate() {
    let Some(gold) = gold() else { return };
    let (mut c, pcm) = open(&gold);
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
    let Some(gold) = gold() else { return };
    let (mut c, _pcm) = open(&gold);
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
            got.extend(rx.decode_bits(to_wire(rate, f)).expect("decode"));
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

/// The wire frame for one captured payload. Both info-only wires are the
/// payload bits as the reference emitted them: IMBE fills the first 11 bytes of
/// its 12-byte slot, AMBE+2 is 7 octets.
fn to_wire(rate: Rate, payload: &[u8]) -> &[u8] {
    &payload[..rate.fec_frame_bytes()]
}
