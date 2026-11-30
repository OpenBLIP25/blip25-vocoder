# Integration

How a receiver or transmitter uses `blip25-vocoder`. The structure behind these
choices is described in [`DESIGN.md`](./DESIGN.md).

## What the crate covers

The crate takes the channel bits of one 20 ms voice frame and returns audio,
and the reverse. It knows the wire format of a voice frame (with or without
FEC), the parameter model, and the codec.

Everything about the radio system around the voice frame stays with the caller:

- demodulation and symbol timing;
- burst structure: where the voice frames sit in an LDU or a TDMA burst;
- scrambling keyed by system identity, such as the P25 Phase 2 LFSR, which runs
  before the 72-bit voice frames exist;
- link control, call setup, talkgroups;
- encryption;
- audio I/O, resampling and gain.

A hardware vocoder chip has the same contract: the host hands it descrambled
voice frames and it knows nothing about the system they came from.

## Choosing an entry point

| You have | Use |
|---|---|
| P25 Phase 1 voice frames (18 bytes) | `Vocoder` at `Rate::FullRate7200x4400` |
| P25 Phase 2 voice frames (9 bytes) | `Vocoder` at `Rate::HalfRate3600x2450` |
| Payload bytes with FEC already removed | `Vocoder` at `Rate::FullRate4400x4400` (11 bytes) or `Rate::HalfRate2450x2450` (7 bytes) |
| Info vectors from your own FEC, or an encrypted link | `Vocoder::decode_info` and `encode_info` |
| DMR or NXDN voice frames | your de-interleave, then `halfrate::frame::decode_code_vectors`, then `decode_info` |
| Frames to convert between rates | `Transcoder` |
| A need for the codes alone (for example P25 TSBK decode) | `fec` |

Do not re-implement the interleave, the FEC or the bit ordering for a wire this
crate already implements; `decode_frame` is the reference for its wire.

## The `Vocoder` handle

```rust
use blip25_vocoder::vocoder::{Rate, Vocoder};

let mut tx = Vocoder::new(Rate::HalfRate3600x2450);
let frame = tx.encode_pcm(&pcm_frame)?;      // 9 bytes

let mut rx = Vocoder::new(Rate::HalfRate3600x2450);
let pcm = rx.decode_bits(&frame)?;           // 160 samples

let stats = rx.last_stats();                 // .decode: speech, tone or concealed
rx.reset();                                  // back to the power-on state
```

- **One handle per channel direction.** Every method takes `&mut self` and
  there is no global state. A full-duplex call is two handles; N calls are N
  handles. `Vocoder` is `Send`.
- **A frame is 160 samples**, 20 ms at 8 kHz, at every rate. The wire side is
  18, 11, 9 or 7 bytes.
- **The encoder holds one frame**, as the reference vocoder does. The first
  `encode_pcm` after construction or `reset` returns the encoder's silent
  pre-roll, and the last 20 ms of audio comes out of `flush_encode`. Call it
  once at end of stream. `LiveEncoder::flush` does this for you.
- **For chunked I/O use `LiveEncoder` and `LiveDecoder`.** Push buffers of any
  length and get back the frames they complete. A frame that fails comes back
  as an `Err` entry and the buffer still drains.
- **Allocation.** The engine does not allocate. The `Vocoder` methods return
  owned `Vec`s, so each call allocates.

## Channel status and lost frames

The codec conceals damaged and missing frames, and how well it does so depends
on what it is told about the channel.

When this crate's FEC is in the path, `decode_bits` derives the status from
what the Golay and Hamming decoders corrected. For a frame that never arrived,
decode `Rate::erasure_frame()` in its place. It is a wire frame whose pitch
index is outside the valid range, which the codec treats as an erasure: it
holds the previous frame and fades it over successive erasures.
`FrameDisposition::is_concealed` reports when that is happening.

When your own FEC is upstream, pass what it measured:

| Situation | Status |
|---|---|
| Frame arrived clean | `FrameStatus::CLEAN` |
| Frame arrived, FEC corrected *n* bit errors | `FrameStatus::new(n, false)` |
| Frame lost or undecodable | `FrameStatus::LOST` |

`decode_info` takes info vectors and a status. `decode_bits_with_status` takes
wire bytes and a status.

Two rules:

- **Decode every frame slot, in order.** The codec carries state in the
  spectral envelope and in the harmonic phase. For a slot with no data, pass
  `FrameStatus::LOST` with any payload; the payload is not read.
- **Pass the real error count.** Reporting a damaged frame as clean turns
  concealment off when it is needed.

## Encrypted links

P25 encrypts the parameter bits and applies FEC to the ciphertext. A receiver
removes the FEC, decrypts, and then has codec input, so the codec never sees a
wire frame.

```rust
use blip25_vocoder::vocoder::{FrameStatus, Rate, Vocoder};

// Transmit: audio -> info vectors -> your encryption -> your FEC.
let mut tx = Vocoder::new(Rate::HalfRate3600x2450);
let info = tx.encode_info(&pcm_frame)?;      // 4 vectors (8 at full rate)

// Receive: your FEC -> your decryption -> info vectors -> audio.
let mut rx = Vocoder::new(Rate::HalfRate3600x2450);
let pcm = rx.decode_info(&info, FrameStatus::new(corrected_errors, false))?;
```

If the keystream is applied to bytes, the 7-byte and 11-byte rates are those
bytes: TIA-102.AAAD-B section 1.2 encrypts exactly the 49 half-rate bits as 7
octets and the 88 full-rate bits as 11.

## DMR, NXDN and IDAS

These carry the same 72-bit half-rate codec frame as P25 Phase 2. The channel
code is identical; the interleave and the burst around it differ.

| You supply | This crate supplies |
|---|---|
| burst framing, sync, signalling | |
| your protocol's interleave | |
| | the channel code: `halfrate::frame::encode_code_vectors`, `decode_code_vectors` |
| | the codec: `Vocoder::encode_info`, `decode_info` |

```rust
use blip25_vocoder::halfrate::frame::{decode_code_vectors, encode_code_vectors};
use blip25_vocoder::vocoder::{FrameStatus, Rate, Vocoder};

// Receive: your de-interleave leaves the burst's 72 bits in c[0..4].
let frame = decode_code_vectors(c);
let mut rx = Vocoder::new(Rate::HalfRate3600x2450);
let status = FrameStatus::new(frame.error_total().into(), false);
let pcm = rx.decode_info(&frame.info, status)?;

// Transmit: your interleave takes over from the code vectors.
let mut tx = Vocoder::new(Rate::HalfRate3600x2450);
let info: [u16; 4] = tx.encode_info(&pcm)?.try_into().unwrap();
let c = encode_code_vectors(&info);
```

The four code vectors are 24, 23, 11 and 14 bits wide (`CODE_WIDTHS`),
right-aligned in a `u32`, highest bit transmitted first.
`decode_code_vectors_soft` takes the same vectors as per-bit soft decisions.

`decode_frame` and `encode_frame` in the same module apply P25's Annex S
interleave. They are the P25 path and are wrong for another protocol.

To move parameter bits as bytes, use `pack_natural` and `unpack_natural`: the
49 bits in order, most significant first, with 7 bits of padding. mbelib, DSD
and MMDVM use this layout. The reference chip's rate index 34 uses a different
order; see [`docs/implementation-notes.md`](./docs/implementation-notes.md).

[`examples/foreign_protocol.rs`](./examples/foreign_protocol.rs) runs this path
in both directions, with soft decisions and injected bit errors.

## Tones

A half-rate frame can carry a tone (DTMF, call progress, a single frequency)
in place of voice parameters. On decode this is handled for you: a tone frame
through `decode_bits` is synthesised as the tone and reports
`FrameDisposition::is_tone`. The wire-level pieces are public for a caller that
needs them: `halfrate::dequantize::classify_frame`, `parse_tone_frame`,
`encode_tone_frame_info` and `tone_to_mbe_params`.

On encode, `encode_pcm` never turns audio into tone frames, by design. That is
how the reference hardware behaves: a tone frame is sent when the radio has a
tone event to signal, such as a keypad press, and not because a tone was heard
in the microphone audio. DTMF or a single tone in the audio is encoded as
voice. To send a tone frame, build it with `encode_tone_frame_info`.

Full rate has no tone frame. A pure sine through the full-rate codec comes back
with the same peak level and about 5 dB less RMS, because voiced harmonics are
synthesised with a new random phase each frame. On speech the RMS difference is
about 0.3 dB.

## Output level

The codec's level target is the reference vocoder's decoded audio. Other
open-source decoders apply gain after synthesis (SDRTrunk about 8 times), so
their output is not a calibration reference for the codec.

A caller that wants a louder output has two options: scale the PCM itself, or
set `ClassicalConfig::output_gain_db` on the enhancement chain, which runs
after the other enhancement stages and saturates at the `i16` limits.

## Enhancement

`set_enhancement` and `VocoderBuilder` configure an optional chain of output
stages (two biquad filters, a compressor and a gain). It is off by default: with it
off, decoded audio is the reference vocoder's. This is separate from the
spectral enhancement inside the codec, which is part of the engine and always
runs.
