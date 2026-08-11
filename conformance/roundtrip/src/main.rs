//! `blip25-vocoder` conformance CLI.
//!
//! This binary has no subcommands of its own; the conformance tooling lives in
//! the examples of this crate, each of which documents its own arguments:
//!
//!   * `reference_roundtrip_sanity` — decode / encode / full WAV->codec->WAV
//!     roundtrip vs the reference vocoder's ground truth, driven through the
//!     shipped [`blip25_vocoder::vocoder`] API, with a phase-invariant per-frame
//!     energy-envelope metric.
//!   * `roundtrip_wav` — encode->decode a raw PCM file back to a WAV for an ear
//!     check of the shipped codec.
//!   * `cross_rate_compare` — rate conversion scored bit for bit against the
//!     reference's own transcoder output.
//!   * `cross_rate_quality` — rate conversion scored as log-spectral distortion,
//!     against the reference's own conversion loss.
//!   * `cross_rate_stability` — long sustained stimuli, for the slow drift a
//!     short clip cannot show.
//!   * `transcode_quality_gate` — how far transcoded audio sits from a native
//!     encode of the same audio, on generated material.
//!   * `tone_level_audible` — the level error on converted tone frames, in dB and
//!     in gain-index steps.
//!   * `requantize_gold` — each quantizer applied to the reference's own
//!     reconstruction points, in isolation.
//!   * `listening_set` — renders the rate-conversion listening set to WAV.

fn main() {
    eprintln!(
        "blip25-vocoder conformance — run the examples:\n  \
         cargo run -p blip25-conformance-roundtrip --example reference_roundtrip_sanity -- --help\n  \
         cargo run -p blip25-conformance-roundtrip --example roundtrip_wav -- <in.pcm> <out.wav>\n\
         \n\
         Others: cross_rate_compare, cross_rate_quality, cross_rate_stability,\n  \
         transcode_quality_gate, tone_level_audible, requantize_gold, listening_set"
    );
}
