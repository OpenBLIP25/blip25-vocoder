# @blip25/vocoder-decode

The P25 voice decoder in WebAssembly: full-rate IMBE and half-rate AMBE+2
frames in, PCM out. No server in the audio path.

- Built from the Rust crate [`blip25-vocoder`](https://crates.io/crates/blip25-vocoder)
  at the same version, not a port. Sample-exact with the native crate and with
  the reference vocoder's own decoded audio, in both codecs.
- 118 kB of wasm, 59 kB gzipped. No dependencies. The encoder is not in the
  binary.
- Need to transmit as well? [`@blip25/vocoder`](https://www.npmjs.com/package/@blip25/vocoder)
  adds the encoder and has this same decoder; install that one instead.

```sh
npm install @blip25/vocoder-decode
```

```js
import init, { WasmDecoder, sampleRateHz } from "@blip25/vocoder-decode";
await init();

const dec = new WasmDecoder(0);           // 0 = P25 Phase 1, 18-byte frames
const pcm = dec.decodeFrameF32(frame);    // Float32Array, 160 samples, [-1, 1]
```

An ES module with an explicit `init()`. It loads in a browser with no bundler
and through Vite, webpack 5, Rollup or esbuild. `init()` fetches the `.wasm`
file from beside the module; pass it a URL, a `Response` or bytes if you serve
it from somewhere else. TypeScript types are included.

## Rates

| rate code | format | wire bytes |
|---|---|---|
| 0 | `FullRate7200x4400` — P25 Phase 1, with FEC | 18 |
| 1 | `FullRate4400x4400` — IMBE payload only | 11 |
| 2 | `HalfRate3600x2450` — P25 Phase 2, with FEC | 9 |
| 3 | `HalfRate2450x2450` — AMBE+2 payload only | 7 |

Rate code 3 uses the 7 octets in **natural / AMBE_d order** —
`û₀(12)‖û₁(12)‖û₂(11)‖û₃(14)` laid down sequentially, MSB-first, bits 49..55
zero pad. This is the layout P25 encrypts and the one mbelib / DSD / MMDVM and
an IDAS-NXDN wire use. It is **not** the reference chip's r34 column
interleave. A consumer that applies that permutation before calling
`decodeFrame` gets garbled audio.

The codec runs at 8 kHz (`sampleRateHz()`); resample or set your `AudioContext`
accordingly.

## Decoding

`decodeFrame(frame)` returns an `Int16Array` of 160 samples;
`decodeFrameF32(frame)` the same audio as a `Float32Array` in `[-1, 1]`.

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

A receiver that knows how many bit errors its FEC layer corrected can pass that
to `decodeFrameWithStatusF32(frame, correctedErrors, lost)`.

### Whole buffers

`decodeStreamF32(bytes)` decodes any whole number of concatenated frames in one
call, carrying state across them. That is the one call gapless playback needs.

Source, build and the conformance check:
<https://github.com/OpenBLIP25/blip25-vocoder/tree/main/wasm>

## Patents, trademarks and licence

The code is MIT-licensed (`LICENSE`). The codec it implements is
patent-encumbered: this package is provided for research and interoperability
study, and the half-rate (AMBE+2) implementation unavoidably reads on the
claims of US8359197, active until 2028-05-20. **Read `PATENT_NOTICE.md` in
this package before you distribute anything built on it.**

IMBE, AMBE and AMBE+2 are trademarks of Digital Voice Systems, Inc. This
project is not affiliated with or endorsed by them; see `ATTRIBUTION.md`.
