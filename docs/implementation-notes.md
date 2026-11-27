# Implementation notes

Findings from building the codec that are easier to get wrong than to look up,
followed by the measurements behind the limitations listed in the changelog.
The measurements are dated; rerun the named tool for current numbers.

## Findings

### The half-rate no-FEC wire is in natural order

`Rate::HalfRate2450x2450` lays the info vectors down in sequence,
`û₀(12)‖û₁(12)‖û₂(11)‖û₃(14)`, most significant bit first, with bits 49..55
zero. This is sometimes called AMBE_d order. It is what TIA-102.AAAD-B section
1.2 encrypts (49 bits as 7 octets, with the keystream XOR between the vocoder
and the burst) and what mbelib, DSD and MMDVM use.

Reference silicon at its rate index 34 emits a different order: a 3-way column
interleave over rows of 18, 18 and 13 bits. Frame bit `j` maps to natural bit:

```text
0,18,36, 1,19,37, 2,20,38, 3,21,39, 4,22,40, 5,23,41, 6,24,42, 7,25,43,
8,26,44, 9,27,45, 10,28,46, 11,29,47, 12,30,48, 13,31, 14,32, 15,33,
16,34, 17,35
```

Over 110,840 frames this reproduces the chip corpus exactly on 94 of 101
vectors, where natural order matches none. It appears in no air interface, and
the reference software vocoder has no rate-34 concept. This crate does not
implement it. A consumer talking to reference silicon applies the permutation
in its own adapter.

### Encryption sits between the codec and the FEC

In both phases, a receiver handling encrypted voice strips FEC to reach the
7-octet (half-rate) or 11-octet (full-rate) payload, decrypts, and only then
has vocoder input. `decode_info` and `encode_info` take info vectors directly
if the keystream is applied before serialisation.

### Pass a real error count to `decode_info`

The error count drives concealment inside the codec. Reporting a damaged frame
as clean disables concealment when it is needed. `FrameStatus::new` clamps the
value, because a raw metric of 255 would otherwise mean "no concealment".

### A round trip through a shared table proves nothing

An encoder and a decoder that read the same wrong table agree with each other
perfectly. Conformance here runs against captured reference output and never
against the crate's own round trip.

### Never let an empty harmonic slot reach a quantizer

`m_tilde_to_lambda` maps `m ≤ 0` to `Λ = −1000`, and the gain `γ` is the mean
of `Λ` across the frame. One zero slot out of about 30 drags the frame's gain
index to the codebook floor, an error of about 40 dB. The two codecs' Annex L
grids disagree on the harmonic count for the same audio in 36 of 120 entries,
so conversion routinely needs more harmonics than the source carries. The
converter holds the edge magnitude, per BABA-A Eq. 186/187, which is worth
3.15 dB on speech.

### The cross-rate magnitude blend is off

US7634399 specifies mixing 65% of the previous frame's level into each
converted frame. The blend's state stores its own output, so this puts loudness
through a feedback loop and compresses dynamic range: regressing the gain
target on the reference converter's gives a slope of 0.84, so quiet frames come
out up to 9.7 dB loud and loud frames 1.6 dB quiet. `RHO_CROSS_RATE` is 0,
which holds the slope at 0.997 and is worth about 2 dB of speech quality in
both directions. If a long sustained note ever exposes the instability the
blend exists to damp, apply a small weight to the spectral shape only and leave
the level alone. `cross_rate_stability` screens for that instability.

### Full-rate bit prioritisation depends on L

There is a separate priority map for every harmonic count in `[9, 56]`.
Half-rate has one fixed map, because its pitch index encodes the `(L, ω₀)` pair
through Annex L and the field widths do not vary.

### Soft-decision sign

A positive soft bit is a hard 1. `tests/golden_corpus.rs` checks that confident
soft bits with the right signs decode to the same audio as the hard frame.

## Measurements (1.0.0, 2026-08-11)

Tools named below are examples in `conformance/roundtrip`. The stems `dam`,
`alltone` and `sine0_4k` are reference test vectors.

### Rate conversion against a native encode

`transcode_quality_gate`, over the speech in `tests/golden_corpus.bin`:

| Path | Log-spectral distortion from a native encode |
|---|---:|
| full → half | 6.50 dB |
| half → full | 6.46 dB |
| floor: native half against native full, no conversion | 6.20 dB |

About 0.3 dB of avoidable loss remains above the floor.

### Rate conversion against the reference's converter

`cross_rate_compare`. Same-rate FEC ↔ no-FEC conversions are exact.

| Path | Frames identical to the reference converter |
|---|---:|
| full → half | 35.8% (1019 of 2850) |
| half → full | 0.5% (14 of 2850, all on the speech stem) |

Two measured ceilings apply to half → full. The reference's frame sync bit does
not purely alternate: it differs on 7.76% of its own frames even with the phase
correct, which caps the direction near 92%. And the two tonal stems are 65% and
97% tone frames, which the tone bridge handles (below).

### The Annex M voicing codebook

16 of the 32 rows of `AMBE_VUV_CODEBOOK` are identical, so the search always
selects index 16 among them and this crate never emits `b̂₁ ≥ 17`. The
reference uses that range in 16.4% of frames. This caps full → half frame
exactness near 83.6% and accounts for about 95% of the pitch-field error. It
affects rate conversion and the parameter readback in `AnalysisStats`; decoded
audio goes through the engine and is unaffected. Making the rows reachable
measured worse, because the reference selects them from a spectral tonality
measurement that a parameter-domain converter does not have. See the ignored
test `annex_m_codewords_are_all_distinct`.

### Tone frames converted half → full

`tone_level_audible`. The bridge substitutes a magnitude envelope measured by
re-analysing the synthesised tone through the engine, anchored on the Eq. 209
amplitude the frame asked for.

| Measure | Value |
|---|---|
| Median level error against the reference converter | −0.55 dB (alltone), +5.11 dB (sine0_4k), 5.5 dB over 8684 DTMF frames |
| Median level below the reference converter | 2.65 dB (alltone), 5.60 dB (DTMF), 0.01 dB (sweep) |
| Tone frames more than 20 dB below the reference | 781 of 9908 |
| Tone frames more than 20 dB above the reference | 27 of 9908 |
| Gain word differs from the reference | 98 to 99.8% of tone frames, 8 to 15 quantizer steps high |
| Voicing word `b̂₁` differs from the reference | 72% of tone frames |
| Tones dropped because the harmonic index exceeds the frame's limit | 6 of 308 cases |

The gain word reads high because the analysis probe's magnitude floor stops the
measured skirts decaying as the reference's do. It costs little level because
the energy is in the peaks. The voicing disagreement caps tone frame exactness
at 2.3 to 14.8%.

Cost: measuring an envelope takes 0.28 ms and is cached three deep, keyed on
tone identity. A cached tone frame costs 0.020 ms and a voice frame 0.0080 ms.
The first frame of a tone not in the cache pays the full 0.28 ms, 1.4% of the
20 ms frame.

`transcode_quality_gate` does not see any of this, because its corpus has no
tone frames in a native half-rate encode.

### Output level

Against the reference's decoded audio on the half-rate vectors `alert`,
`clean`, `cp0`, `cp1` and `cp31`, output RMS is 0.999 to 1.067 times the
reference.

A sine through the full-rate codec, 100 frames at 349 Hz:

| Input amplitude | Peak change | RMS change |
|---:|---:|---:|
| 16384 | −0.86 dB | −4.91 dB |
| 8192 | −0.52 dB | −5.19 dB |
| 4096 | −0.26 dB | −5.00 dB |
| 2048 | −0.65 dB | −5.14 dB |

Voiced harmonics are synthesised with a new random phase each frame (BABA-A
Eq. 141), so the reconstructed waveform has a higher crest factor than a sine.
On speech the RMS difference is about 0.3 dB. A half-rate tone frame is
synthesised from the Annex T table and comes back within 0.3 dB.
