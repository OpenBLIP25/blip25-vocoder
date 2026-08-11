# Changelog

All notable changes to **blip25-vocoder** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-08-11

First stable release.

### What ships

- **Both P25 rates**: full rate (Phase 1 FDMA, the vocoder TIA-102.BABA-A titles
  IMBE) and half rate (Phase 2 TDMA, AMBE+2). One fixed-point
  analysis/synthesis core in the private `src/engine` module selects between
  them on a mode flag, bit-exact against the reference software vocoder.
- **Four wire formats** as `Rate` variants — 18-byte and 11-byte full rate,
  9-byte and 7-byte half rate — covering FEC-bearing air-interface frames and
  the info-only payloads P25 encryption operates on.
- **The `Vocoder` façade**: per-frame encode/decode, streaming iterators,
  chunk-driven `LiveEncoder` / `LiveDecoder`, `Transcoder`, and a builder for
  the optional post-decode enhancement chain.
- **Soft-decision FEC** on both FEC-bearing rates, and `FrameStatus` so a
  receiver whose FEC ran upstream can drive concealment correctly.
- **Parametric rate conversion** between the two codecs via `MbeParams`.
- **Wire and parameter layers exposed** (`fullrate`, `halfrate`, `fec`,
  `mbe_params`, `rate_conversion`) for protocols whose framing differs — DMR,
  NXDN, and IDAS reach the shared code-vector core directly.

Provenance is split and documented: the wire layers are spec-derived from
TIA-102.BABA / BABA-A; the codec engine is reverse-engineered and
patent-encumbered. Read [`PATENT_NOTICE.md`](./PATENT_NOTICE.md) and
[`ATTRIBUTION.md`](./ATTRIBUTION.md) before use.

### Known limitations

- **The Annex M V/UV codebook is degenerate in its upper half.** 16 of the 32
  rows of `AMBE_VUV_CODEBOOK` are byte-identical, so `encode_vuv`'s tie-break
  makes index 16 win every search and this crate never emits `b̂₁ ≥ 17` — while
  the reference uses that range in 16.4% of frames. Those frames cannot be
  matched, which caps full→half frame-exactness near 83.6% and carries ~95% of
  the pitch-field error. Affects rate conversion and encode-side parameter
  readback only; **decoded audio is unaffected**, since that path is the engine
  core rather than the parameter converter. Making the rows merely reachable
  measures *worse*: the reference selects them from a spectral tonality
  measurement a parameter-domain converter does not have, so this is a tone-path
  problem, not a table swap. See the doc comment on
  `annex_m_codewords_are_all_distinct`, the one ignored test in the suite.

- **Cross-codec rate conversion is close in audio terms, far from bit-exact.**
  Same-rate FEC ↔ no-FEC hops are exact. Full ↔ half conversion measures
  6.50 dB log-spectral distortion from a native encode on speech (full→half) and
  6.46 dB (half→full), against a 6.20 dB floor that is what the two codecs cost
  each other with no conversion at all — so roughly 0.3 dB of avoidable loss
  remains, and that is the number a listener corresponds to. Bit-exactness
  against the reference's own transcoder is a different and much worse story:
  35.8% of frames full→half (1019 of 2850), 0.5% half→full (14 of 2850, all on
  the speech stem). Those facts are consistent — this crate's output looks like a
  native encode; the reference's converter makes different choices.
  **Interoperating bit-exactly with reference-converted traffic is not
  supported.** Run `conformance/roundtrip`'s `transcode_quality_gate` and
  `cross_rate_compare` for current numbers, and `cross_rate_stability` for
  sustained-material behaviour.

- **Half→full is where the bit-exactness gap lives**, and two ceilings on it are
  measured. The reference's frame sync bit does not purely alternate — it
  differs on 7.76% of its own frames even with the phase correct — which caps
  that direction near 92%. And the two tone-heavy stems are 65% and 97% tone
  frames, owned by the tone bridge below.

- **Half→full tone level is partial, and the tone path is not at reference
  parity.** The bridge substitutes a magnitude envelope measured by re-analysing
  the synthesised tone through the engine, anchored on the Eq. 209 amplitude the
  frame asked for; no converted tone frame lands on the gain codebook floor.
  Median level error against the reference converter is −0.55 dB (alltone) and
  +5.11 dB (sine0_4k), and 5.5 dB over 8684 real DTMF frames. Converted tone
  frames sit a median 2.65 dB (alltone) and 5.60 dB (DTMF) below the reference
  converter; the sweep stem is at parity (−0.01 dB). Of 9908 tone frames, 781 are
  more than 20 dB below the reference and 27 more than 20 dB above. The
  transmitted gain word disagrees with the reference on 98–99.8% of tone frames,
  averaging 8–15 quantizer steps bright, because the analysis probe's magnitude
  floor stops the measured skirts decaying as the reference's do — it costs
  little level because the energy is peak-dominated. Where a tone's harmonic
  index falls past the destination frame's harmonic limit the component is
  dropped outright (6 of 308 cases).
  **Cost**: envelope measurement is 0.28 ms and is cached three deep, keyed on
  tone identity, so a cadence of up to three alternating tones is held. A cached
  tone frame costs 0.020 ms and a voice frame 0.0080 ms. The first frame of any
  tone not in the cache pays in full — 1.4% of the 20 ms frame budget. The cache
  reduces how often that is paid, not what it costs.
  **The quality gate cannot see any of this**: its corpus has no tone frames in
  native half-rate encode, so it verifies only that conversion work has not
  leaked into encode or decode output. Tone regressions are caught by
  `tone_level_audible` and `cross_rate_compare` instead.

- **The tone bridge's voicing does not match the reference.** `b̂₁` disagrees
  with the reference on 72% of tone frames, which caps half→full tone
  frame-exactness at 2.3–14.8% however good the envelope becomes.

### Notes for implementers

Findings that are easier to get wrong than to look up.

- **The half-rate no-FEC wire is natural / AMBE_d order** —
  `û₀(12)‖û₁(12)‖û₂(11)‖û₃(14)` sequential, MSB-first, bits 49..55 zero pad.
  Reference silicon at its rate index 34 instead emits a 3-way column
  interleave over rows of 18/18/13 bits, mapping frame bit `j` to natural bit:

  ```text
  0,18,36, 1,19,37, 2,20,38, 3,21,39, 4,22,40, 5,23,41, 6,24,42, 7,25,43,
  8,26,44, 9,27,45, 10,28,46, 11,29,47, 12,30,48, 13,31, 14,32, 15,33,
  16,34, 17,35
  ```

  That ordering is real — over 110,840 frames it reproduces the chip corpus on
  94 of 101 vectors at exactly 100%, where natural order matches none — but it
  appears in **no air interface**, and the reference software vocoder has no
  rate-34 concept at all. This crate does not implement it: the format P25
  needs is the natural one, because TIA-102.AAAD-B §1.2 encrypts exactly these
  49 bits as 7 octets and puts the keystream XOR between the vocoder and the
  burst. A consumer talking to reference silicon applies the permutation above
  at its own adapter edge.

- **Encryption sits between the codec and the FEC layer**, both phases. A
  receiver handling encrypted voice strips FEC to reach the 7-octet (half-rate)
  or 11-octet (full-rate) payload, decrypts, and only then has vocoder input.
  `decode_info` / `encode_info` take info vectors directly if the keystream
  works pre-serialization.

- **Pass a real error count to `decode_info`.** It drives concealment inside the
  codec. Claiming a clean frame on a damaged stream disables concealment
  exactly when the channel needs it, and `FrameStatus::new` clamps the value
  because a raw metric of 255 would silently mean "no concealment".

- **A shared-table round trip proves nothing about a coding bug.** Encode and
  decode reading one wrong table agree with each other perfectly. Conformance
  here runs against captured reference output, not self-consistency.

- **Never let an empty harmonic slot reach a quantizer.** `m_tilde_to_lambda`
  maps `m ≤ 0` to `Λ = −1000`, and the gain `γ` is the *mean* of `Λ` across the
  frame, so one zero slot out of ~30 drags the whole frame's gain index to the
  codebook floor — a ~40 dB error from an empty slot. The two codecs' Annex L
  grids disagree on the harmonic count for the same audio (36 of 120 entries),
  so conversion routinely needs more harmonics than the source carries. The
  converter holds the edge magnitude, per BABA-A Eq. 186/187, which is worth
  3.15 dB on speech.

- **The cross-rate magnitude blend is off, and that is deliberate.** US7634399
  specifies mixing 65% of the previous frame's level into each converted frame.
  Because the blend's state stores its own output, that puts loudness through a
  feedback loop and compresses dynamic range — regressing the gain target on the
  reference converter's gives a slope of 0.84 rather than 1.0, so quiet frames
  come out up to +9.7 dB loud and loud frames −1.6 dB quiet. `RHO_CROSS_RATE` is
  0, which holds the slope at 0.997 and is worth ~2 dB of speech quality in both
  directions. If a long sustained note ever exposes the instability the blend
  exists to damp, the answer is a small weight on the spectral *shape* only,
  never on the level.

- **Full-rate bit prioritization is `L`-dependent** — a separate map for every
  harmonic count in `[9, 56]`. Half-rate's is fixed, because its pitch index
  encodes the `(L, ω₀)` pair via Annex L rather than letting field widths float.

[1.0.0]: https://github.com/openBLIP25/blip25-vocoder/releases/tag/v1.0.0
