# Changelog

All notable changes to **blip25-vocoder** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.3.0] - 2026-12-10

The first release on npm. Nothing in the Rust crate or the Python bindings
changed: codec output and the public API are identical to 1.2.0.

### Added

- **Browser packages on npm.** `wasm/` is now published from the release tag,
  at the crate's version, as two packages: `@blip25/vocoder` (encode and
  decode, 237 kB of wasm, 116 kB gzipped) and `@blip25/vocoder-decode` (decode
  only, 118 kB, 59 kB gzipped). Both ship `LICENSE`, `PATENT_NOTICE.md` and
  `ATTRIBUTION.md`.
- **Encoding in the browser.** `@blip25/vocoder` exports `WasmEncoder`:
  `push` / `pushF32` take audio in any block size and return the frames it
  completes, `encodeFrame` / `encodeFrameF32` take exactly one frame, and
  `flush` and `reset` end a transmission. The built package is checked byte
  for byte against the native encoder at all four rates.

### Changed

- **The wasm crate is `blip25-vocoder-wasm`** (was `blip25-wasm-decoder`) and
  carries the crate's version. Its module file is now
  `blip25_vocoder_decode.js` or `blip25_vocoder.js`; a page that imported
  `blip25_wasm_decoder.js` from a local `wasm-pack` build needs the new name.
  `WasmDecoder` itself is unchanged, and the decode-only binary is still about
  118 kB.
- **`wasm/verify/verify.mjs` checks the packages as published**, against
  `tests/golden_corpus.bin` (so it runs in CI) and, where the capture is
  present, against the reference vocoder as before.

## [1.2.0] - 2026-12-10

Codec output changes for damaged streams and for half-rate silence frames,
which now follow TIA-102.BABA-A where 1.1.0 did not. Clean voice frames decode
byte-identically to 1.1.0: the reference captures and the golden corpus still
match. Nothing in the public API was removed.

### Added

- **`DecodeStats::muted`** reports whether a frame was muted by the §7.8 /
  §14.7 error-rate rule (or a caller-supplied mute status). A concealed frame
  that is not muted was repeated, so callers can count the two separately.
  `DecodeStats` is `#[non_exhaustive]`, so the field is not breaking. The
  Python bindings expose it as `Vocoder.last_muted()` and the browser decoder
  as `lastMuted`.
- **`halfrate::dequantize::is_silence_frame`** tells a half-rate silence
  frame from a voice frame. The two share a bit layout and a decode path, and
  both are reported as `FrameKind::Voice` / `Decoded::Voice`.

### Changed

- **Frame repeat and mute follow TIA-102.BABA-A.** Decoding now tracks the
  error-rate estimate `ε_R` (Eq. 96 / Eq. 197) and repeats frames that meet
  the §7.7 Eq. 97–98 (full rate) or §14.6 Eq. 198–199 (half rate) conditions.
  It mutes while `ε_R` exceeds 0.0875 (§7.8) or 0.096 (§14.7). Clean frames
  decode byte-identically to 1.1.0 (golden corpus unchanged); only damaged
  streams change. The drift snapshot's `bit_errors`, `soft_decode`,
  `soft_decode_noisy` and `garbage` hashes at the two FEC-bearing rates were
  regenerated for it; every other portable scenario still matches. The
  `transcode` scenario runs only on Linux x86_64 and now also feeds every
  half-rate silence and erasure `b̂₀`; its hashes are regenerated there.
- **`decode_soft` reports and acts on its own FEC error counts.** It
  previously re-encoded a clean frame, so soft-decoded frames always looked
  error-free to concealment.
- **Half-rate silence frames decode** (§13.1 Eq. 143–145): `ω̃₀ = 2π/32`,
  `L̃ = 14`, all bands unvoiced, amplitudes decoded as for voice. A silence
  frame reads the decoder's predictor state and does not advance it, since
  `γ̃(−1)` and `Λ̃_l(−1)` are those of the last voice frame (§13.4.1).
  `halfrate::dequantize::dequantize` now returns parameters for these frames
  where it returned `DecodeError::BadPitch`.
- **Rate conversion follows §17 Table 21**: half-rate silence becomes a
  full-rate voice frame, and a half-rate erasure becomes a full-rate invalid
  frame with `b̃₀ = 240`.
- The Python bindings now live in this repository under `python/`, moved from
  `blip25-vocoder-py`. They build from the crate source in the same checkout,
  take the crate's version, and are published to PyPI by the same tag that
  publishes the crate. The Python API is unchanged.

## [1.1.0] - 2026-11-30

Codec output is unchanged from 1.0.0: the reference captures, the golden corpus
and the drift snapshot all still match. Nothing in the public API was removed.

### Added

- Encode and decode methods that write into a caller-supplied buffer and
  allocate nothing: `Vocoder::encode_into`, `decode_into`,
  `decode_with_status_into`, `decode_soft_into`, `encode_info_into`,
  `decode_info_into` and `flush_encode_into`; `Transcoder::transcode_into`;
  `LiveEncoder::push_with` and `flush_with`; `LiveDecoder::push_with`;
  `Rate::erasure_frame_into`. `MAX_FRAME_BYTES` and `MAX_INFO_VECTORS` size
  the buffers, and `VocoderError::OutputTooSmall` reports one that is too
  short.
- `Rate::ALL`, `Rate::has_fec`, `Rate::frame_bytes`, `Vocoder::frame_bytes`
  and `Display` for `Rate`.
- `Display` and `std::error::Error` for `MbeParamsError`, the wire layers'
  `DecodeError` and `EncodeError`, and `ConvertError`.
- `MbeParamsError::LengthMismatch`, returned by `MbeParams::new` when the
  voicing or amplitude slice does not match the harmonic count.
- Criterion benchmarks (`cargo bench`) over the speech corpus: encode, decode,
  soft decode, info-vector decode, the wire layers alone, and rate conversion.
- `tests/drift_snapshot.rs`, which pins output for bit errors, concealment,
  soft decode, garbage input, tones and rate conversion.
- `tests/alloc_count.rs`, which pins the allocations per frame: one for each
  method that returns a `Vec`, none for the caller-buffer methods.
- Fuzz targets for the wire layers: `fullrate_frame`, `halfrate_frame`, `fec`.
- `BLIP25_REQUIRE_GOLD=1` makes a missing reference capture a test failure
  where it is otherwise a skip.
- CI runs the output tests on an AVX2 build (`-C target-cpu=x86-64-v3`) as well
  as on ARM Linux, macOS and Windows.
- The published crate now includes `CHANGELOG.md`, `PATENT_NOTICE.md` and
  `ATTRIBUTION.md`.

### Changed

- Encoding and decoding are each about 39% faster than 1.0.0 (125 to 76 µs and
  31 to 19 µs per frame on the development machine), with identical output.
  The FFT, the filter bank, the encoder's 32-point transform and the FEC
  decoders account for most of it.
- The `encode` and `decode` cargo features no longer gate anything. The whole
  API is always built, and `--no-default-features` now compiles and passes its
  tests. Both names remain so that existing feature lists resolve.
- `examples/vocoder_bench.rs` prints a real-time factor per rate; measurement
  moved to `cargo bench`.
- The fixture builders and the frame inspector moved from `examples/` to
  `conformance/roundtrip/examples/`. The conformance tools find the reference
  vectors through `--vectors <dir>` or `BLIP25_VECTORS`.
- The engine's internal documentation was checked against the code line by
  line and corrected, and misleading internal names were replaced. Offsets
  into the codec state are named constants, and loops that had been
  transcribed literally from the reference are written as ordinary Rust.
  None of this is visible in the public API.

### Deprecated

- `Rate::fec_frame_bytes` and `Vocoder::fec_frame_bytes`, renamed to
  `frame_bytes`. The count always covered the two rates that carry no FEC.

### Fixed

- `MbeParams` is validated when deserialised with `serde`. An out-of-range
  harmonic count is now an error; it could previously cause an out-of-bounds
  panic later.

## [1.0.0] - 2026-08-11

First stable release.

### What ships

- Both P25 rates: full rate (Phase 1 FDMA, which TIA-102.BABA-A titles IMBE)
  and half rate (Phase 2 TDMA, AMBE+2), from one fixed-point engine in the
  private `src/engine` module, bit-exact against the reference software vocoder
  on the captured test material.
- Four wire formats as `Rate` variants: 18-byte and 11-byte full rate, 9-byte
  and 7-byte half rate.
- The `Vocoder` façade: per-frame encode and decode, streaming iterators,
  `LiveEncoder` and `LiveDecoder`, `Transcoder`, and a builder for the optional
  enhancement chain.
- Soft-decision FEC on both FEC-bearing rates, and `FrameStatus` so that a
  receiver whose FEC ran upstream can drive concealment.
- Rate conversion between the two codecs through `MbeParams`.
- Public wire and parameter layers (`fullrate`, `halfrate`, `fec`,
  `mbe_params`, `rate_conversion`) for protocols whose framing differs: DMR,
  NXDN and IDAS use the shared code-vector functions.

The wire layers are written from TIA-102.BABA and BABA-A. The engine is
reverse-engineered and patent-encumbered. Read
[`PATENT_NOTICE.md`](./PATENT_NOTICE.md) and
[`ATTRIBUTION.md`](./ATTRIBUTION.md) before use.

### Known limitations

The measurements behind each item are in
[`docs/implementation-notes.md`](./docs/implementation-notes.md).

- **Cross-codec rate conversion is close in audio terms and far from bit-exact
  with the reference's converter.** Converted audio is about 0.3 dB of
  log-spectral distortion above the floor set by the two codecs themselves.
  Only 35.8% of full → half frames and 0.5% of half → full frames are identical
  to the reference converter's. Interoperating bit-exactly with
  reference-converted traffic is not supported. Same-rate FEC ↔ no-FEC
  conversion is exact.
- **The Annex M voicing codebook is degenerate in its upper half**, so this
  crate never emits `b̂₁ ≥ 17`, which the reference uses in 16.4% of frames.
  This affects rate conversion and encode-side parameter readback. Decoded
  audio is unaffected.
- **Tone frames converted half → full are not at reference parity.** The level
  is typically a few dB below the reference converter's, and a minority of
  frames are more than 20 dB off. The first frame of a new tone costs 0.28 ms.
- **The tone bridge's voicing does not match the reference** on 72% of tone
  frames, which caps tone frame exactness.

[Unreleased]: https://github.com/openBLIP25/blip25-vocoder/compare/v1.3.0...HEAD
[1.3.0]: https://github.com/openBLIP25/blip25-vocoder/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/openBLIP25/blip25-vocoder/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/openBLIP25/blip25-vocoder/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/openBLIP25/blip25-vocoder/releases/tag/v1.0.0
