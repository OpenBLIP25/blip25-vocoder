# blip25-wasm-decoder

The P25 MBE decoder, in a browser. Send it AMBE+2 or IMBE frames, get PCM back.

Decode only: the shim never calls the encoder, so the linker drops it and its
analysis chain from the wasm binary.

## Build

```sh
wasm-pack build --release --target web --out-dir www/pkg
python3 -m http.server -d www 8080        # then open http://localhost:8080
```

`www/pkg/` is a build artifact and is not committed.

## Using it

```js
import init, { WasmDecoder, sampleRateHz } from "./pkg/blip25_wasm_decoder.js";
await init();

const dec = new WasmDecoder(0);           // rate code, see below
const pcm = dec.decodeFrameF32(frame);    // Float32Array, 160 samples, [-1, 1]
```

| rate code | format | wire bytes |
|---|---|---|
| 0 | `FullRate7200x4400` — P25 Phase 1, with FEC | 18 |
| 1 | `FullRate4400x4400` — IMBE payload only | 11 |
| 2 | `HalfRate3600x2450` — P25 Phase 2, with FEC | 9 |
| 3 | `HalfRate2450x2450` — AMBE+2 payload only | 7 |

Rate code 3 takes the 7 octets in **natural / AMBE_d order** —
`û₀(12)‖û₁(12)‖û₂(11)‖û₃(14)` laid down sequentially, MSB-first, bits 49..55
zero pad. This is the layout P25 encrypts and the one mbelib / DSD / MMDVM and
an IDAS-NXDN wire use. It is **not** the reference chip's r34 column
interleave. A consumer that applies that permutation before calling
`decodeFrame` gets garbled audio.

The codec runs at 8 kHz (`sampleRateHz()`); resample or set your `AudioContext`
accordingly.

### One decoder per stream, fed in order

The codec is **stateful** — the spectral envelope and harmonic phase carry frame
to frame. Give each logical stream its own `WasmDecoder`, feed it in order, and
never interleave two streams through one instance.

### Lost frames: send the erasure, don't skip

Skipping a frame desynchronises the codec for everything after it. When the
transport drops one, feed `dec.erasureFrame` in its place. The codec holds the
previous frame and fades it out over roughly four frames — the concealment a
radio applies — and stays in step with the sender.

`dec.lastDisposition` reports `"use"`, `"concealed"` or `"tone"` for the frame
just decoded, which is enough to drive a "concealing" indicator.
`dec.lastMuted` is `true` when a concealed frame was muted because the error
rate was too high, and `false` when the previous frame was repeated.

### Whole buffers

`decodeStreamF32(bytes)` decodes any whole number of concatenated frames in one
call, carrying state across them. That is the one call gapless playback needs.

## Conformance

The browser artifact is checked against the reference vocoder itself, not
against a tolerance:

```sh
wasm-pack build --release --target nodejs --out-dir /tmp/pkg-node
node verify/verify.mjs /tmp/pkg-node ../tests/dvsi_gold.bin
```

It decodes the reference's own payloads and compares every sample against the
reference's own decoded audio, for both codecs. Both must be sample-exact. The
fixture is a capture of the reference vocoder and is not in the repository, so
this check runs only where a maintainer has built it (see
`conformance/roundtrip/examples/build_dvsi_gold.rs`).

## The bundled demo

`www/index.html` decodes `www/sample.bits` (400 frames / 8 s of IMBE 7200x4400)
and plays it through Web Audio. Speech material is from the
[Open Speech Repository](https://www.voiptroubleshooter.com/open_speech/),
encoded by `blip25-vocoder`. Leave the selector on rate 0; the other rates are wired
up to show the API surface and will decode this sample as noise, which is the
expected result of pointing a decoder at the wrong wire format.
