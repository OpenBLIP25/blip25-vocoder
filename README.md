# blip25-vocoder

A Rust implementation of the P25 voice codecs: full rate (Phase 1, IMBE) and
half rate (Phase 2, AMBE+2). It encodes and decodes audio, implements the wire
formats with their error correction, and converts between the two rates without
going through audio. On the captured test material its output matches the
reference software vocoder bit for bit.

The same codec runs outside Rust, from this one source:

- **In a web browser.** `npm install @blip25/vocoder` for encode and decode in
  WebAssembly (237 kB, 116 kB gzipped), or `@blip25/vocoder-decode` for the
  decoder alone (118 kB, 59 kB gzipped). No dependencies, and byte-exact with
  the native crate. See [In the browser](#in-the-browser).
- **From Python.** `pip install blip25-vocoder`. See [Python](#python).

> **Patent notice.** This source code is provided for research and
> interoperability study only. The half-rate (AMBE+2) implementation
> unavoidably reads on the claims of **US8359197**, active until
> **2028-05-20**. See [`PATENT_NOTICE.md`](./PATENT_NOTICE.md) for the full
> list, comparable-project survey, and project policy.

> **Trademarks.** IMBE, AMBE, and AMBE+2 are trademarks of Digital Voice
> Systems, Inc.; NXDN and IDAS are trademarks of Icom Incorporated (NXDN
> jointly with JVC KENWOOD). This project is not affiliated with or endorsed by
> any of them, and uses those names only to identify the systems it
> interoperates with. See [`ATTRIBUTION.md`](./ATTRIBUTION.md#trademarks).

## Install

### Rust

```toml
[dependencies]
blip25-vocoder = "1.1"
```

Rust 1.85 or later. With default features the crate has no dependencies.

### Python

```bash
pip install blip25-vocoder
```

Python 3.9 or later and numpy 1.22 or later. Wheels are published for Linux,
macOS and Windows. The package is a binding to this crate, built from the
source in [`python/`](./python) and released at the same version, so a given
version number is the same codec in both languages.

```python
import numpy as np
from blip25_vocoder import Rate, Vocoder

tx = Vocoder(Rate.FULL_RATE_7200X4400)
rx = Vocoder(Rate.FULL_RATE_7200X4400)

pcm = np.zeros(160, dtype=np.int16)     # 20 ms of 8 kHz mono
frame = tx.encode_pcm(pcm)              # -> bytes, 18 long
out = rx.decode_bits(frame)             # -> np.int16, 160 long
```

[`python/README.md`](./python/README.md) documents the Python API: streaming,
lost frames, soft-decision decode and rate conversion.

## In the browser

[`wasm/`](./wasm) is this crate built for WebAssembly and published to npm,
with no server in the audio path. There are two packages, released at the
crate's version from the same tag:

| package | does | wasm | gzipped |
|---|---|---|---|
| [`@blip25/vocoder`](https://www.npmjs.com/package/@blip25/vocoder) | encode and decode | 237 kB | 116 kB |
| [`@blip25/vocoder-decode`](https://www.npmjs.com/package/@blip25/vocoder-decode) | decode | 118 kB | 59 kB |

```sh
npm install @blip25/vocoder
```

```js
import init, { WasmDecoder, WasmEncoder } from "@blip25/vocoder";
await init();

const enc = new WasmEncoder(0);           // 0 = full rate with FEC, 18-byte frames
const dec = new WasmDecoder(0);

const frames = enc.pushF32(micBlock);     // 8 kHz mono in, whole frames out
const pcm = dec.decodeFrameF32(frame);    // Float32Array, 160 samples at 8 kHz
```

- **The same output as native.** It is this crate compiled for
  `wasm32-unknown-unknown`, not a port. The built packages are checked byte
  for byte against the native crate on every change: the encoder's wire bytes
  and the decoder's samples, at all four rates. The decoder is also
  sample-exact with the reference vocoder's own decoded audio in both codecs.
- **Two sizes.** A receiver or player takes `@blip25/vocoder-decode`, where
  the encoder is never linked in. Anything that transmits takes
  `@blip25/vocoder`, which has the same decoder plus the encoder. Neither has
  dependencies.
- **All four wire formats**, with and without FEC.
- **Built for live streams.** The encoder takes audio in whatever block size
  the browser delivers and returns frames as they complete. Lost frames are
  concealed the way a radio conceals them, each decoded frame reports whether
  it was used, concealed or a tone, and a whole buffer of frames decodes in
  one call for gapless playback.

Both packages include `PATENT_NOTICE.md`; the patent position is the same in
the browser as anywhere else.

[`wasm/README.md`](./wasm/README.md) has the full API, the build, the
conformance check and a demo page that decodes eight seconds of speech and
plays it through Web Audio.

The rest of this page describes the Rust crate.

## Quick start

```rust
use blip25_vocoder::vocoder::{Rate, Vocoder};

let mut tx = Vocoder::new(Rate::FullRate7200x4400);
let pcm: [i16; 160] = [0; 160];
let frame = tx.encode_pcm(&pcm).unwrap();    // 18 bytes, FEC included

let mut rx = Vocoder::new(Rate::FullRate7200x4400);
let pcm = rx.decode_bits(&frame).unwrap();   // 160 samples
```

A frame is 160 `i16` samples (20 ms at 8 kHz, mono) at every rate. The encoder
holds one frame: the first call returns its silent pre-roll, and
`flush_encode` returns the last frame at end of stream. Use one `Vocoder` per
channel direction; it is `Send` and keeps the codec state between frames.

Those two calls return a new `Vec` each time. In a per-frame loop, use the
forms that write into your own buffers and allocate nothing:

```rust
use blip25_vocoder::vocoder::{Rate, Vocoder, FRAME_SAMPLES, MAX_FRAME_BYTES};

let mut tx = Vocoder::new(Rate::HalfRate3600x2450);
let mut rx = Vocoder::new(Rate::HalfRate3600x2450);
let mut frame = [0u8; MAX_FRAME_BYTES];
let mut pcm = [0i16; FRAME_SAMPLES];

let n = tx.encode_into(&pcm, &mut frame).unwrap();   // n == 9
rx.decode_into(&frame[..n], &mut pcm).unwrap();
```

```bash
cargo run --release --example vocoder_demo      # the API, step by step
cargo run --release --example foreign_protocol  # DMR / NXDN / IDAS integration
cargo run --release --example vocoder_bench     # real-time factor on this machine
```

## Rates

| `Rate` | Wire frame | Soft bits | Use |
|---|---:|---:|---|
| `FullRate7200x4400` | 18 bytes | 144 | P25 Phase 1 voice as transmitted, FEC included |
| `FullRate4400x4400` | 11 bytes | none | Full-rate payload without FEC; the layout JMBE and OP25 use |
| `HalfRate3600x2450` | 9 bytes | 72 | P25 Phase 2 voice as transmitted, FEC and interleave included |
| `HalfRate2450x2450` | 7 bytes | none | Half-rate payload without FEC, in natural order: what P25 encrypts and what mbelib, DSD and MMDVM use |

`Rate::frame_bytes` gives the frame length and `Rate::erasure_frame` builds
a frame to decode in place of one the transport lost. For which format to
store, see [`docs/wire_formats_and_storage.md`](./docs/wire_formats_and_storage.md).

## Beyond one frame at a time

- `encode_stream`, `decode_stream`: iterate over a whole buffer.
- `LiveEncoder`, `LiveDecoder`: accept chunks of any size and return the frames
  each chunk completes (`push`), or hand them to a closure without allocating
  (`push_with`).
- Every per-frame method has an `_into` form that writes into a caller's
  buffer: `encode_into`, `decode_into`, `decode_soft_into`, `encode_info_into`,
  `decode_info_into`, `Transcoder::transcode_into`.
- `decode_soft`, `decode_stream_soft`: decode from per-bit soft decisions
  (`i8`, positive for a 1) when the demodulator provides them.
- `encode_info`, `decode_info`: skip the wire layer and exchange the info
  vectors directly, for a link that does its own FEC or encrypts the payload.
  `decode_info` and `decode_bits_with_status` take a `FrameStatus` so that your
  FEC's error count drives the codec's concealment.
- `Transcoder`: convert wire frames between full and half rate, or add and
  strip FEC within one rate.
- `last_stats`: whether the last frame was speech, a tone or concealed.
- `set_enhancement`: an optional output filter chain. It is off by default
  because it changes the output away from the reference.

DMR and NXDN carry the same half-rate codec frame as P25 Phase 2 under a
different interleave. `halfrate::frame::encode_code_vectors` and
`decode_code_vectors` are the shared part; you supply the interleave.
[`INTEGRATION.md`](./INTEGRATION.md) covers this, encrypted links, lost frames
and threading.

## Cargo features

| Feature | Default | Effect |
|---|---|---|
| `serde` | off | `Serialize` and `Deserialize` for `MbeParams`, `Rate` and the statistics types. `MbeParams` is validated when deserialised. |
| `encode`, `decode` | on | None. The whole API is always built; the names remain so that existing feature lists still resolve. |

## How it is built

```text
PCM  <->  engine  <->  info vectors  <->  wire layer  <->  wire bytes
          analysis and    88 or 49 bits    priority, FEC,
          synthesis                        interleave, packing
```

The engine (`src/engine`, private) is one fixed-point implementation that runs
both codecs. It uses integer arithmetic only, does not allocate and builds
without `std`. The wire layers (`fullrate`, `halfrate`, `fec`) are public, so a
protocol with different framing can use them directly. `rate_conversion`
converts between rates through `MbeParams`, the codec's parameter set (pitch,
voicing and harmonic amplitudes), and uses floating point, as do the wire
layers' dequantizers and the enhancement chain.

The wire layers are written from the published standard, TIA-102.BABA-A. The
engine was reverse-engineered from a compiled image of the reference software
vocoder. [`ATTRIBUTION.md`](./ATTRIBUTION.md) states what is original and what
is derived. [`DESIGN.md`](./DESIGN.md) explains the structure.

## Testing

```bash
cargo test                 # everything that runs from a fresh checkout
cargo bench                # Criterion benchmarks over the speech corpus
```

| Test | What it checks |
|---|---|
| `golden_corpus` | Encode and decode output is unchanged, byte for byte, over 26 speakers and 10 synthetic sources. The fixture ships with the crate. |
| `drift_snapshot` | The same for bit errors, concealment, soft decode, garbage input, tones and rate conversion. |
| `dvsi_gold`, engine golden tests | Output equals the reference vocoder's. These need captures that cannot be redistributed. |
| `no_panic_garbage` | No public entry point panics on malformed input. |
| `roundtrip` | Rate conversion keeps pitch and voicing at nine fixed pitches. |
| `stream_soak` | The streaming types do not grow in memory over thousands of frames. |
| `alloc_count` | Allocations per frame do not rise above the pinned count. |

`golden_corpus` and `drift_snapshot` compare against output this crate
produced, so they detect change and cannot show correctness. Correctness comes
from the two reference comparisons. Their fixtures (`tests/dvsi_gold.bin`,
`tests/engine_golden.bin`) are not in the repository and are not available in
CI, where those tests print `SKIP` and pass. To make a missing fixture fail:

```bash
BLIP25_REQUIRE_GOLD=1 cargo test --workspace --release --all-features
```

Run that before any change to codec output is merged or released.

`fuzz/` holds seven `cargo fuzz` targets: `decode_bits`, `decode_soft`,
`encode_pcm` and `transcode` for the `Vocoder` API, and `fullrate_frame`,
`halfrate_frame` and `fec` for the wire layers. `conformance/roundtrip` holds
the tools that measure the codec against the reference test vectors and build
the fixtures.

## Performance

On the development machine (x86-64, one core), `cargo bench` over the speech
corpus measures about 76 µs per frame to encode and 19 µs per frame to decode,
at every rate. A frame is 20 ms of audio, so that is roughly 260 and 1,050
times real time.

The hot loops are plain Rust written so that the compiler vectorises them, so
the build target decides which vector instructions are used. A default x86-64
build is limited to SSE2. Building for AVX2 takes a further 15 to 20% off both
figures and produces the same output, which CI checks:

```bash
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release
```

64-bit ARM builds use NEON by default and need no flag.

The engine does not allocate. The `Vocoder` methods that return a `Vec`
allocate exactly that; the `_into` methods allocate nothing.
`tests/alloc_count.rs` pins both.

## Further reading

- [`PATENT_NOTICE.md`](./PATENT_NOTICE.md): the patents, comparable projects
  and project policy.
- [`ATTRIBUTION.md`](./ATTRIBUTION.md): provenance, speech-material credit and
  trademarks.
- [`DESIGN.md`](./DESIGN.md): structure and the reasons for it.
- [`INTEGRATION.md`](./INTEGRATION.md): using the crate from a receiver or
  transmitter.
- [`wasm/README.md`](./wasm/README.md): the browser decoder.
- [`python/README.md`](./python/README.md): the Python bindings.
- [`docs/wire_formats_and_storage.md`](./docs/wire_formats_and_storage.md):
  the four byte layouts and which to store.
- [`docs/codec_family_explainer.md`](./docs/codec_family_explainer.md):
  background on the MBE codec family.
- [`docs/implementation-notes.md`](./docs/implementation-notes.md): findings
  and measurements from building the codec.
- [`CHANGELOG.md`](./CHANGELOG.md), [`RELEASING.md`](./RELEASING.md).

## License

MIT. See [`LICENSE`](./LICENSE).
