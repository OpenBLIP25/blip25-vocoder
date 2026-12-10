# @blip25/vocoder

The P25 voice codec in WebAssembly: full-rate IMBE and half-rate AMBE+2,
**encode and decode**, for two-way audio in the browser. PCM in, wire frames
out; wire frames in, PCM out. No server in the audio path.

- Built from the Rust crate [`blip25-vocoder`](https://crates.io/crates/blip25-vocoder)
  at the same version, not a port. Every release is checked byte for byte
  against the native crate, encoder and decoder, at all four rates.
- 237 kB of wasm, 116 kB gzipped. No dependencies.
- Only receiving? [`@blip25/vocoder-decode`](https://www.npmjs.com/package/@blip25/vocoder-decode)
  is the same decoder at half the size.

```sh
npm install @blip25/vocoder
```

```js
import init, { WasmDecoder, WasmEncoder, sampleRateHz } from "@blip25/vocoder";
await init();

const enc = new WasmEncoder(0);           // 0 = P25 Phase 1, 18-byte frames
const dec = new WasmDecoder(0);

const frames = enc.pushF32(micBlock);     // 8 kHz mono in, whole frames out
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

## Encoding

```js
const enc = new WasmEncoder(0);

// From an audio callback, any block size: frames come out as they complete.
const frames = enc.pushF32(block);        // Uint8Array, 0 or more whole frames
for (let i = 0; i < frames.length; i += enc.frameBytes) {
  send(frames.subarray(i, i + enc.frameBytes));
}

// End of the transmission (PTT released): get the last audio out.
const tail = enc.flush();                 // 1 or 2 frames
enc.reset();                              // ready for the next transmission
```

| call | input | returns |
|---|---|---|
| `push(Int16Array)` / `pushF32(Float32Array)` | any number of samples | the frames completed, concatenated |
| `encodeFrame(Int16Array)` / `encodeFrameF32(Float32Array)` | exactly 160 samples | one frame |
| `flush()` | — | the pending samples zero-padded to a frame, if any, then the held frame |
| `reset()` | — | power-on state, pending samples dropped |

`frameBytes`, `frameSamples` and `pendingSamples` are read-only properties.

- **Input is 8 kHz mono.** A microphone `AudioContext` usually runs at 44.1 or
  48 kHz; resample before `push`. The encoder does not resample.
- **`f32` conversion is exact and fixed.** Each sample is multiplied by 32768,
  rounded to nearest and saturated to 16 bits; `NaN` becomes 0. This inverts
  the decoder's `s / 32768`.
- **One frame of delay.** As in the reference vocoder, the frame a call
  returns describes the previous 20 ms. The first frame of a transmission
  describes silence, and the last 20 ms stays in the encoder until `flush()`.
- **One encoder per stream**, fed in order, like the decoder.
- **Tones are not detected.** Audio that happens to be a tone is encoded as
  voice; the encoder never emits tone frames from audio.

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
