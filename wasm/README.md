# blip25-vocoder in the browser

The P25 voice codec compiled to WebAssembly, published to npm as two packages
built from this one crate:

| package | does | wasm | gzipped |
|---|---|---|---|
| [`@blip25/vocoder-decode`](https://www.npmjs.com/package/@blip25/vocoder-decode) | decode | 118 kB | 59 kB |
| [`@blip25/vocoder`](https://www.npmjs.com/package/@blip25/vocoder) | encode and decode | 237 kB | 116 kB |

Pick `@blip25/vocoder-decode` for a receiver or a player. Pick
`@blip25/vocoder` for anything that also transmits; it contains the same
`WasmDecoder`, so there is never a reason to install both. Both carry the
version of the `blip25-vocoder` crate they were built from and are released
from the same tag.

The two are one crate with one cargo feature. Without `encode`, nothing calls
the encoder and the linker drops it and its analysis chain from the binary.
The build fails if the decode-only package exports an encoder or grows past
150 kB.

## Using it

```sh
npm install @blip25/vocoder            # or @blip25/vocoder-decode
```

```js
import init, { WasmDecoder, WasmEncoder, sampleRateHz } from "@blip25/vocoder";
await init();

const dec = new WasmDecoder(0);           // rate code, see below
const pcm = dec.decodeFrameF32(frame);    // Float32Array, 160 samples, [-1, 1]
```

The packages are ES modules with an explicit `init()` (wasm-pack's `web`
target). They load in a browser with no bundler, and through Vite, webpack 5,
Rollup or esbuild. `init()` fetches the `.wasm` file from beside the module;
pass it a URL, a `Response` or bytes if your setup serves it from somewhere
else. In Node, use `initSync({ module: bytes })`, as `verify/verify.mjs` does.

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

`WasmEncoder` is in `@blip25/vocoder` only.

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

## Build

Needs [`wasm-pack`](https://wasm-bindgen.github.io/wasm-pack/) 0.15 and Node 22
or later.

```sh
node npm/build.mjs            # writes pkg/vocoder-decode and pkg/vocoder
```

It prints the size of each package and writes each one complete: the module,
its types, `package.json`, the README from `npm/`, and `LICENSE`,
`PATENT_NOTICE.md` and `ATTRIBUTION.md` copied from the repository root.
`pkg/` is a build artifact and is not committed.

## Conformance

The packages are checked as built, byte for byte, with no tolerance:

```sh
node npm/build.mjs
node verify/verify.mjs
```

- **Against the native crate, always.** `tests/golden_corpus.bin` holds what
  the native encoder and decoder produce for 36 sources, and `cargo test`
  fails if the native crate stops matching it. The wasm encoder must produce
  the same wire bytes at all four rates, through `encodeFrame`,
  `encodeFrameF32`, and `push` / `pushF32` in 128-sample blocks. The wasm
  decoder must produce the same samples. CI runs this on every change.
- **Against the reference vocoder, where its capture exists.** With
  `tests/dvsi_gold.bin` present, the decoder is also fed the reference's own
  payloads and compared against the reference's own audio, for both codecs.
  That fixture is a capture of the reference vocoder and is not in the
  repository (see `conformance/roundtrip/examples/build_dvsi_gold.rs`), so
  this part is skipped in CI. Set `BLIP25_REQUIRE_GOLD=1` to make its absence
  a failure.

## The bundled demo

```sh
node npm/build.mjs
python3 -m http.server -d . 8080          # then open http://localhost:8080/www/
```

`www/index.html` loads the decode-only package, decodes `www/sample.bits`
(400 frames / 8 s of IMBE 7200x4400) and plays it through Web Audio. Speech
material is from the
[Open Speech Repository](https://www.voiptroubleshooter.com/open_speech/),
encoded by `blip25-vocoder`. Leave the selector on rate 0; the other rates are wired
up to show the API surface and will decode this sample as noise, which is the
expected result of pointing a decoder at the wrong wire format.

## Patents and licence

The code is MIT-licensed. The codec it implements is patent-encumbered; read
[`PATENT_NOTICE.md`](../PATENT_NOTICE.md), which ships inside both packages,
before you distribute anything built on them.
