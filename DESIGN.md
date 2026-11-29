# Design

How the crate is structured and why. For how to use it from a receiver or
transmitter, see [`INTEGRATION.md`](./INTEGRATION.md).

## Layers

A digital voice codec of this family has three parts that change
independently:

1. The **wire format**: a bit layout with error correction, fixed by the
   standard. It is the only part that cannot change without breaking
   interoperability.
2. The **parameter model**: a compact description of 20 ms of speech. For the
   MBE family it is a fundamental frequency ω₀, a voiced/unvoiced decision per
   harmonic and an amplitude per harmonic. `MbeParams` is this model.
3. The **codec**: the analysis that turns audio into parameters and the
   synthesis that turns them back.

```text
wire bytes  <->  info vectors  <->  MbeParams  <->  audio
        FEC, interleave    quantizers      analysis, synthesis
```

The crate keeps these apart. Rate conversion works on the middle form:

```text
bits at rate A  ->  dequantize  ->  MbeParams  ->  quantize  ->  bits at rate B
```

No audio is synthesised or re-analysed on that path.

## Source layout

```text
src/
  lib.rs              module map and crate documentation
  vocoder.rs          the Vocoder façade: one handle per channel direction
  mbe_params.rs       MbeParams
  engine/             the codec: analysis and synthesis (private)
  fullrate/           full-rate wire layer: 144-bit frame, BABA-A sections 1-12
  halfrate/           half-rate wire layer: 72-bit frame, BABA-A sections 13-17
  rate_conversion/    conversion between rates through MbeParams
  fec.rs              Golay and Hamming codes, hard and soft decision
  enhancement.rs      optional output filter chain, off by default
  bits.rs             bit-map helper shared by the wire layers (private)
  generated/          the standard's Annex tables, transcribed
conformance/
  roundtrip/          measurement tools and fixture builders
  no-std-guard/       builds the engine as a no_std crate
fuzz/, wasm/          separate workspaces: fuzz targets, browser decoder
```

The wire modules are named by rate because they model the codec's channel
frame: the Golay, Hamming, PN and interleave layer directly around the
parameter bits. Burst layout, sync and scrambling belong to each protocol's air
interface and are outside this crate.

A `Vocoder`'s `Rate` is fixed for its lifetime. Predictor history, the frame
held for concealment and the enhancement filters are all on the grid of the
rate that produced them, and cannot be reinterpreted under another.

## The engine

`src/engine/` is one fixed-point implementation that runs both codecs, selected
by a mode flag. The modes differ in payload width (88 bits at full rate, 49 at
half rate) and in the tables they index. The engine takes info vectors and a
`FrameStatus` and produces audio, or the reverse. It does no error correction.

It is a private module. The only item it contributes to the public API is the
re-exported `FrameStatus`. The reasons:

- Its function signatures follow the reference implementation's internal call
  structure: `i16` bit arrays, fixed scratch buffers, packed state words.
  Publishing them would make that shape part of the semver contract.
- A caller holding the engine would still need framing, FEC and erasure
  marking. `Vocoder` carries a whole channel, and the wire modules give
  frame-level access.
- The engine is reverse-engineered and patent-encumbered, and the wire layers
  are written from the standard. A module boundary keeps the two apart in the
  source tree.

The engine uses integer arithmetic only, does not allocate and does not use
`std`. Nothing in this crate's own build enforces that, because the crate as a
whole uses `std`. `conformance/no-std-guard` is a `#![no_std]` crate that
mounts `src/engine/mod.rs` as its root module, and CI builds it for
`thumbv7em-none-eabi`, a target with no `std` and no allocator. A stray `std::`
path or allocation in the engine fails that build.

On x86-64 a few of the engine's loops (the FFT, its butterfly kernels and the
filter-bank sums) are defined through `avx2_dispatched!` in
`src/engine/mod.rs`. The macro compiles the same safe body twice, once for the
build's own instruction set and once for AVX2, and calls the AVX2 copy when
the processor reports it. The arithmetic is integer and identical in both, so
the output cannot differ; CI runs the output tests with the `runtime-avx2`
feature on and off. The call into the AVX2 copy is the crate's one `unsafe`
block. The `no_std` mount never sees it.

The engine's target is the reference vocoder's output. A change that scores
better on a spectral or perceptual metric but moves the output away from the
reference is a regression.

## The half-rate frame and other protocols

Two things are layered in the half-rate wire format, and only one of them is
specific to P25:

- **The codec's channel code** is shared. Extended Golay (24,12) on `c₀`,
  Golay (23,12) on `c₁` with a PN scramble seeded by `û₀`, `c₂` and `c₃`
  uncoded, and the bit prioritisation into `û₀..û₃` are defined by the codec at
  its 3600/2450 operating point. P25 Phase 2, DMR and NXDN carry this same
  72-bit frame. `halfrate::frame::encode_code_vectors`, `decode_code_vectors`
  and `decode_code_vectors_soft` are this layer.
- **The interleave** is P25's. The map from transmitted dibits to the four code
  vectors is Annex S. `encode_frame`, `decode_frame` and `decode_frame_soft`
  apply it and are P25-only. DMR and NXDN define their own.

A DMR or NXDN implementation supplies its own interleave and calls the
code-vector functions.

Below the channel code is the bare parameter frame: 49 bits at half rate, 88 at
full rate. Encryption applies there. P25, DMR and NXDN encrypt the parameter
bits and wrap the FEC around the ciphertext, so a receiver removes FEC,
decrypts, and only then has codec input. `encode_info` and `decode_info`
exchange that frame directly, and `halfrate::priority` is public so that a
protocol with a different channel code can still order the bits.

The crate keeps its own Golay and Hamming code. It cannot depend on a
consumer's, and the codes are generic coding theory.

## Rate conversion

BABA-A consolidates two documents: the 1998 full-rate standard and the
half-rate addendum. The two wires share a parameter model and nothing else.
`rate_conversion` dequantizes on one grid and quantizes on the other, and holds
its own predictor state, separate from the source decoder's and the target
encoder's.

Conversion is lossy. The two pitch grids disagree on the harmonic count for the
same pitch in 36 of 120 entries, and the two quantizers discard different
information. The same-rate conversions, which only add or remove FEC, are
exact. [`docs/implementation-notes.md`](./docs/implementation-notes.md) has the
measured quality and the known limits.

## Provenance

- The wire layers, FEC, bit priority and quantizer grids are written from
  TIA-102.BABA and BABA-A. The Annex tables in `src/generated/` are transcribed
  from the standard.
- `src/engine/`, including its constant tables in `src/engine/tables.rs`, was
  recovered by reverse engineering a compiled image of the reference software
  vocoder. Each table records the address it came from.

[`ATTRIBUTION.md`](./ATTRIBUTION.md) is the authoritative statement, and
[`PATENT_NOTICE.md`](./PATENT_NOTICE.md) lists the patents the engine reads on.

## Testing

There are two kinds of test, and they answer different questions.

**Is the output correct?** `tests/dvsi_gold.rs` and the golden tests in
`src/engine/golden.rs` replay captures of the reference vocoder and require
exact equality: every wire byte on encode, every sample on decode, and the
engine's internal state function by function. The captures
(`tests/dvsi_gold.bin`, `tests/engine_golden.bin`) are derived from material
that cannot be redistributed. They are git-ignored and absent from CI. Without
them these tests print `SKIP` and pass; with `BLIP25_REQUIRE_GOLD=1` a missing
capture is a failure.

**Has the output changed?** `tests/golden_corpus.rs` compares encode and decode
output against `tests/golden_corpus.bin`, and `tests/drift_snapshot.rs` hashes
the output of scenarios off the clean path. Both fixtures were produced by this
crate, so they detect change and would preserve a mistake as faithfully as a
correct result. They run everywhere, including CI on aarch64, macOS and
Windows. The engine is integer arithmetic and is expected to give identical
output on every target; the fixture is fixed bytes, so CI would show it if that
ever failed. The cross-codec rate conversions use floating-point library
functions and are pinned on x86-64 Linux only.

The wire layers also have unit tests against the standard's own examples.
Perceptual quality is a separate question, judged by listening and by the
distortion measurements in `conformance/roundtrip`. Waveform SNR does not
measure a parametric codec: unvoiced energy is rebuilt with random phase, so
decodes of two different but equivalent bitstreams are uncorrelated.

The published crate contains no reference-vendor material. A fresh checkout
builds and passes `cargo test` with no external files, with the reference
comparisons skipped as described above.
