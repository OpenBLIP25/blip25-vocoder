# Wire Formats and Storage — What Each Byte Layout Actually Means

This crate ships four `Rate` variants. To a casual reader they look like four
symmetric options — "with or without FEC, full-rate or half-rate." That
symmetry is misleading. Two of the four formats are normative P25 air-interface
formats; two are *conventions* whose exact byte layout depends on whose
implementation you're standing in. This article catalogues which is which and
recommends a storage format that won't trip future maintainers.

## The four formats

| `Rate` variant | Bytes / frame | Bits / frame | What it represents |
|---|---:|---:|---|
| `FullRate7200x4400` | 18 | 144 | **P25 Phase 1 full-rate IMBE with Annex H FEC.** Normative in TIA-102.BABA-A. This is what comes off the air on Phase 1 FDMA voice channels. |
| `FullRate4400x4400` | 11 | 88 | **IMBE info-only.** 88 prioritized info bits packed MSB-first. Not on the air anywhere — purely a storage convention. JMBE uses this layout, OP25 uses this layout, and the reference vocoder's `p25_nofec` test vectors use this layout. They all agree. |
| `HalfRate3600x2450` | 9 | 72 | **P25 Phase 2 half-rate AMBE+2 with Golay/Hamming/PN FEC.** Normative in BABA-A. Also the format DMR Tier II/III voice frames take at the vocoder layer (carrier-specific framing aside), and the reference vocoder's rate index 33. |
| `HalfRate2450x2450` | 7 | 49 + 7 pad | **AMBE+2 info-only.** 49 info bits in 7 bytes, natural / AMBE_d order. The 7-octet payload P25 encrypts, and what mbelib / DSD / MMDVM / an IDAS-NXDN wire use — see the next section. |

## Why the no-FEC half rate matters — the encryption boundary

The 7-byte half-rate frame is not just a compact archive format. It is where
P25 encryption happens.

TIA-102.AAAD-B §1.2 lists what gets encrypted, and for TDMA it is exactly
"AMBE+2 half-rate voice codewords: 49 bits per frame (7 octets x 18 frames =
126 octets)" per 360 ms interval. The FDMA side is the same shape: "IMBE voice
codewords: all 88 bits per frame (11 octets x 18 frames = 198 octets)".

The ordering in AAAD-B's architecture diagram is the part that matters:

```
  [IMBE/AMBE encode]  ->  [XOR with keystream]  ->  [Insert into LDU/burst]
```

Encryption sits between the vocoder and the burst, which means FEC is applied
*after* encryption on transmit and stripped *before* decryption on receive. A
P25 receiver handling encrypted voice therefore has to reach the info-bit
representation — it cannot hand a FEC-bearing frame to a decryptor. That is
what `FullRate4400x4400` (11 octets) and `HalfRate2450x2450` (7 octets) are
for, and it makes both of them load-bearing for P25 rather than merely
convenient.

The byte layout is **natural / AMBE_d** order: `û₀(12)‖û₁(12)‖û₂(11)‖û₃(14)`
laid down sequentially, MSB-first, bits 49..55 zero pad. Reach it with
`halfrate::pack_natural` / `unpack_natural`, or just use
`Rate::HalfRate2450x2450`, which emits it directly. This agrees with mbelib,
DSD, MMDVM (both its DMR and NXDN paths) and an IDAS/NXDN over-the-air wire.

## What "without FEC" means in each codec — they're not symmetric

The IMBE no-FEC layout (`p25_nofec`, 11 bytes) **is** standardized by
convention. JMBE, OP25, SDRTrunk, and the reference vocoder's own
`tv-std/tv/p25_nofec/` vectors all use the same layout: 88 prioritized info
bits, MSB-first, packed into 11 bytes with 8 bits of pad. This crate
round-trips it bit-exactly against the reference vectors. Anyone storing IMBE
info-only is using this layout, full stop.

The AMBE+2 no-FEC layout has no published-spec consensus the way IMBE does —
JMBE doesn't decode AMBE+2 info-only (its AMBE module consumes 9-byte FEC
frames) and OP25 doesn't expose an AMBE+2 info-only file format. In practice
everything that handles FEC-free AMBE+2 bits uses natural / AMBE_d order:
`û₀‖û₁‖û₂‖û₃` laid down sequentially. MMDVM's NXDN decoder is explicit —
after the Golay/PRNG pass it writes `û₀` at output bits 0..11, `û₁` at 12..23
and the uncoded remainder at 24..48, with no interleave. That is what
`Rate::HalfRate2450x2450` emits and what AAAD-B's 7-octet encryption payload
is.

Both no-FEC variants are faithful to their external authority, despite the
structural difference:
- `FullRate4400x4400`: matches the JMBE / OP25 / reference-vocoder `p25_nofec`
  consensus (sequential 88-bit MSB-first layout).
- `HalfRate2450x2450`: matches the reference vocoder's emitted payload
  bytes exactly, which is also the AAAD-B encryption payload and the
  mbelib/MMDVM order.

## Recommended storage format (read this if you only read one section)

**Store raw FEC-bearing frames as received.** That means:

- P25 Phase 1: 18-byte IMBE frames (`Rate::FullRate7200x4400`), exactly as they
  arrive from the demod-and-deinterleave layer.
- P25 Phase 2: 9-byte AMBE+2 frames (`Rate::HalfRate3600x2450`), exactly
  as they arrive from the burst payload.

Reasons:

1. **Universal interop in the smallest format that survives uncorrectable-frame
   analysis.** Every consumer in the P25 ecosystem speaks 18/9-byte FEC-bearing
   frames: JMBE, SDRTrunk, OP25, this crate, and the reference vocoder via
   its `PKT_CHANP` envelope.
   No transformation needed at replay time.
2. **FEC errors stay visible.** If you decode-and-re-encode (the "repeater"
   pattern), the stored stream is always FEC-valid and you can't tell from
   the file whether a frame was clean on receive or rescued by Golay. Storing
   raw bits preserves channel-quality forensics.
3. **No information loss.** Soft-bits preserve more, but at 8× the storage
   cost and zero ecosystem interop. For voice archives that's a bad trade.
4. **Erasures are handled by the decoder, not the storage layer.** BABA-A
   §1.11 defines what happens when FEC is uncorrectable: the codec
   substitutes Mute (first uncorrectable frame), Repeat (run), or Comfort
   Noise (extended run). You don't need to mark erasures in the bits — the
   FEC decoder detects them at replay time.

The info-only variants (`FullRate4400x4400`, `HalfRate2450x2450`) exist for
specialized use cases (compact same-implementation archive, JMBE-style export
for the IMBE side) but are not the recommended default. They drop the
FEC-error signal, which is the main reason they are not the default.

## Feeding stored frames back through the reference

A common workflow is "store FEC-bearing frames, later replay them through the
reference vocoder — a hardware AMBE-3000R board or the reference software
image — for an A/B." For both IMBE and AMBE+2:

```
18-byte IMBE frame  →  PKT_CHANP envelope (n_bits=144) →  reference decodes
9-byte r33 frame    →  PKT_CHANP envelope (n_bits=72)  →  reference decodes
```

No padding, no permutation, no transformation. The bytes go in
byte-for-byte; the reference's serial protocol wraps them in a header but does
not modify the payload.

The pitfall worth flagging: feeding info-only bytes
(11-byte IMBE or 7-byte AMBE+2) to a FEC-bearing rate by zero-padding them
to 18/9 bytes does *not* work. The reference vocoder's
Golay/Hamming decoders syndrome-check the parity bytes; zeroed parity is
not a valid codeword for arbitrary info bits, so the decoder either fails
or miscorrects to garbage. The correct path is `Transcoder::new(no_fec,
fec)` to re-apply Annex H FEC (IMBE) or Golay/Hamming/PN (AMBE+2) first.

## Summary table for future maintainers

| If you want to … | Use |
|---|---|
| Store P25 Phase 1 voice for replay through anything | `Rate::FullRate7200x4400` (18 bytes/frame) |
| Store P25 Phase 2 / DMR voice for replay through anything | `Rate::HalfRate3600x2450` (9 bytes/frame) |
| Compact archive, IMBE side, JMBE-compatible | `Rate::FullRate4400x4400` (11 bytes/frame) — matches the reference-vocoder / JMBE convention |
| Compact archive, AMBE+2 side, no-FEC | `Rate::HalfRate2450x2450` (7 bytes/frame) — natural / AMBE_d order |
| Encrypt or decrypt P25 voice | `Rate::FullRate4400x4400` (11 octets) or `Rate::HalfRate2450x2450` (7 octets) — the AAAD-B keystream XOR boundary |
| Hand bits to mbelib / DSD / MMDVM / an IDAS-NXDN wire | `Rate::HalfRate2450x2450`, or `halfrate::pack_natural` from info vectors |
