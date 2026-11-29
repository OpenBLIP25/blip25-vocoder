# Changelog

All notable changes to **blip25-vocoder** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.1.0] - 2026-11-29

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
- The `runtime-avx2` feature, on by default. On x86-64 the FFT and filter-bank
  loops are also compiled for AVX2, and that copy runs when the processor
  reports AVX2: about 5% faster encoding and 9% faster decoding, with identical
  output. It introduces the crate's only `unsafe`, one call made after the CPU
  check; with the feature off the crate is still built under
  `#![forbid(unsafe_code)]`.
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

[Unreleased]: https://github.com/openBLIP25/blip25-vocoder/compare/v1.1.0...HEAD
[1.1.0]: https://github.com/openBLIP25/blip25-vocoder/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/openBLIP25/blip25-vocoder/releases/tag/v1.0.0
