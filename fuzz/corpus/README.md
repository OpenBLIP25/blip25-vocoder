# Fuzz seed corpus

Starting inputs for the `cargo fuzz` targets. They are committed because CI
runs each target for 60 seconds (`.github/workflows/ci.yml`), and without seeds
that budget goes into rediscovering frame structure a fuzzer does not reach by
chance: a valid Golay/Hamming codeword, an Annex T tone signature, a
soft-decision frame with correct signs.

Read the selector-byte layout below before adding or editing a seed. It differs
between targets, and a wrong selector byte produces a file that still runs but
fuzzes a different rate than its name says.

## Input encoding, per target

Each target reinterprets the raw libFuzzer byte string differently.

### `decode_bits`

```
[sel] [frame 0][frame 1] … [frame n-1]
```

* `sel` — **one** byte. `rate = RATES[sel % 4]`.
* Payload is chunked at `rate.fec_frame_bytes()`; a short trailing chunk is
  passed through and rejected as `WrongBitsLength`.
* After the loop the target calls `reset()` and then `decode_bits(payload)` on
  the *whole* payload, so a single-frame seed also exercises the post-reset
  success path.

`RATES` order (`fuzz_targets/decode_bits.rs`):

| `sel % 4` | rate | frame bytes |
|---|---|---|
| 0 | `FullRate7200x4400` | 18 |
| 1 | `FullRate4400x4400` | 11 |
| 2 | `HalfRate3600x2450` | 9 |
| 3 | `HalfRate2450x2450` | 7 |

### `decode_soft`

```
[sel] [llr 0][llr 1] … [llr m-1]
```

* `sel` — **one** byte. `rate = RATES[sel % 4]`.
* Every remaining byte is one signed LLR: the byte is reinterpreted as `i8`
  (`0x64` = +100, `0x9C` = −100, `0x80` = `i8::MIN`, `0x7F` = `i8::MAX`).
* One LLR per FEC channel bit, in raw frame-bit order (`SD0` first) — the same
  MSB-first bit order as the hard `decode_bits` frame. Sign is the hard
  decision, magnitude is confidence.
* Chunked at `rate.soft_frame_bits()`. The two no-FEC rates return `None`
  there, and the target instead makes a single whole-payload call that must
  return `SoftUnsupported`.

`RATES` order here differs from the other façade targets: the middle two are
swapped (`fuzz_targets/decode_soft.rs`):

| `sel % 4` | rate | LLRs per frame |
|---|---|---|
| 0 | `FullRate7200x4400` | 144 |
| 1 | `HalfRate3600x2450` | 72 |
| 2 | `FullRate4400x4400` | — (no FEC) |
| 3 | `HalfRate2450x2450` | — (no FEC) |

### `encode_pcm`

```
[sel] [sample 0 hi][sample 0 lo] [sample 1 hi][sample 1 lo] …
```

* `sel` — **one** byte. `rate = RATES[sel % 4]` (same order as `decode_bits`).
* Every remaining **pair** of bytes is one **big-endian** `i16` PCM sample. An
  odd trailing byte is dropped by `chunks_exact(2)`.
* Samples are chunked at 160 (`frame_samples()`), so one whole frame is 320
  payload bytes. A short trailing chunk is rejected as `WrongPcmLength`.
* The target then calls `encode_pcm(&pcm)` on the whole buffer (a length error
  unless the seed is exactly one frame) and `flush_encode()`.

### `transcode`

```
[sel_from][sel_to] [frame 0][frame 1] …
```

* **Two** selector bytes. `from = RATES[data[0] % 4]`, `to = RATES[data[1] % 4]`
  (same order as `decode_bits`).
* Payload is chunked at `from.fec_frame_bytes()`.
* `Transcoder::new` accepts only these six pairs; anything else returns early
  and the seed does nothing:
  `FullRate7200x4400` ↔ `HalfRate3600x2450`, `FullRate7200x4400` ↔
  `FullRate4400x4400`, `HalfRate3600x2450` ↔ `HalfRate2450x2450`.

### `fullrate_frame`, `halfrate_frame`

No selector byte. The whole input is read several ways, each in whole chunks
with any remainder dropped:

| view | `fullrate_frame` | `halfrate_frame` |
|---|---|---|
| packed FEC frames | 18 bytes | 9 bytes |
| packed no-FEC frames | — | 7 bytes |
| raw bytes used as dibits, unmasked | 72 bytes | 36 bytes |
| soft bits, each byte one `i8` | 144 bytes | 72 bytes |

Every decoded frame is dequantized through one `DecoderState`, so the views
share state in the order listed. The packed view also checks that re-encoding
the decoded info vectors gives a frame that decodes to the same vectors with no
errors. The seeds are 16 consecutive frames from `tests/golden_corpus.bin`
(speech, DTMF, silence), which is long enough to fill every view.

### `fec`

```
[word: u32 LE][info: u16 LE][pick 0][pick 1][pick 2] [soft 0][soft 1] …
```

* `word` goes to every hard decoder as an arbitrary received word.
* `info` is encoded by each code, damaged at up to three positions chosen by
  the `pick` bytes (`pick % width`; one position for Hamming), and must decode
  back to `info` with the matching error count.
* Each remaining byte is one `i8` soft bit, fed to the soft decoders in chunks
  of 23, 24 and 15.

## What the seeds cover

Filenames carry a rate tag that the selector byte must resolve to —
`imbe7200` = `FullRate7200x4400`, `imbe4400` = `FullRate4400x4400`,
`ambe3600` = `HalfRate3600x2450`, `ambe2450` = `HalfRate2450x2450` — and
`transcode` names are `<from>_to_<to>`.

* `valid_*`, `single_*` — real frames from `Vocoder::encode` on a deterministic
  speech-like signal. The highest-value class: a fuzzer will not synthesise a
  valid FEC codeword by chance.
* `conceal_*` — a run of frames the decoder must conceal, long enough to walk
  repeat → mute. For the half rates that is `b̂₀` in the BABA-1 erasure range
  `[120,123]`; for the full rates it is a pitch index outside Annex-L range
  (`> 207`),
  which trips the same `consecutive_invalid ≥ 4` hysteresis. Good frames on
  both sides of the run, so recovery is exercised too.
* `fec_errors_*` — one valid frame with 0 / 1 / 3 / 7 flipped channel bits:
  Golay corrects, corrects, then fails.
* `tone_annex_t_*` — valid Annex-T tone frames (`û₀(11..6) == 0x3F` with the
  `û₃(3..0) == 0` trailer). Random bytes will not produce this signature, and
  it must **not** be read as an erasure.
* `zeros_*`, `ones_*` — all-`0x00` and all-`0xFF` payloads.
* `zero_llr_*` — all-zero LLRs, i.e. maximum ambiguity, the Chase-II search's
  worst case. `min_llr_*` / `max_llr_*` saturate at `i8::MIN` / `i8::MAX`.
* `valid_weak_*` — correct signs at magnitude 1; `rescuable_*` /
  `unrescuable_*` — sign errors soft decode can and cannot recover from.
* `nofec_rejected_*` — must return `SoftUnsupported`.
* PCM edge cases: `digital_silence_*`, `rail_full_positive_*`,
  `rail_full_negative_*`, `rail_alternating_*` (±full scale at Nyquist),
  `dc_positive_*` / `dc_negative_*`, `impulse_*`, `ramp_*`,
  `speech_silence_speech_*` (silence-gate transitions), `odd_length_*`
  (one whole frame plus a 90-sample tail), `selector_only_*` (empty payload).

## Regenerating

The seeds for the four façade targets were produced by a scratch crate outside
this repository with a path dependency on `blip25-vocoder`, run once and
deleted. It is not committed, so that a seed is changed by someone who
understands why and not by re-running a generator.

To rebuild it, create a scratch crate outside the repo depending on
`blip25-vocoder` by path, and emit, per target:

* valid frames from `Vocoder::new(rate).encode(&pcm)` over a deterministic
  **integer-only** signal (no `libm`, no transcendentals — the input must be
  bit-identical on every target so only the codec is under test);
* erasure frames via `halfrate::priority::prioritize` with `b[0] ∈ [120,123]`,
  then `halfrate::frame::encode_frame`, packing the dibit stream MSB-first
  (2 bits per dibit) into bytes;
* full-rate invalid-pitch frames via `fullrate::frame::encode_frame` with
  `û₀ = 0xFFF`, which decodes to `b₀ = 252 > 207`;
* tone frames from `û₀ = (0x3F << 6) | (A_D >> 1)` and
  `û₃ = (I_D << 5) | ((A_D & 1) << 4)`, checked with
  `blip25_vocoder::halfrate::dequantize::classify_frame` before writing;
* soft LLRs by expanding a hard frame MSB-first, bit 1 → `+mag`, bit 0 → `−mag`
  (a positive soft bit is a hard 1);
* no-FEC frames by running the FEC-bearing frame through
  `Transcoder::new(fec_rate, nofec_rate)` rather than re-implementing the
  packing.

Then verify by driving the same public API each target drives, asserting the
seed reaches the state it was written to reach — that an erasure run really does
report `FrameDisposition::is_concealed`, across the hold and on into the fade to
silence the run is long enough to reach, that tone frames report
`FrameDisposition::is_tone` and *not* `is_concealed`, that the selector byte
still resolves to the rate in the filename. A seed that
silently stops reaching its target state is worse than no seed.

## Running

```sh
cd fuzz
cargo +nightly fuzz run decode_bits -- -runs=0            # replay seeds only
cargo +nightly fuzz run decode_bits -- -max_total_time=60 # what CI does
```

`cargo fuzz` writes its own discovered inputs back into these directories,
named by the SHA-1 of their contents. Those are gitignored (`.gitignore`
un-ignores only `*.bin`, which is what every committed seed is named), so a
local fuzzing session will not add noise to `git status`. Do not run
`cargo fuzz cmin` against these directories expecting the seeds to survive —
minimization rewrites the corpus and will drop seeds whose coverage is
subsumed, including ones kept here for the state they reach rather than the
edges they light up.
