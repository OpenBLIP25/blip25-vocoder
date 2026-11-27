//! Rate-conversion quality gate — how much worse is a transcode than a native
//! encode of the same audio?
//!
//! The reference corpus can only answer bit-exactness, and only on three stems.
//! A consumer hears transcoded audio, so this measures how far that audio sits
//! from what the destination codec would have produced from the original PCM.
//!
//! Conversion starts from parameters the source quantizer has already
//! discarded information from, so it cannot match a direct encode. The useful
//! number is the gap, read against its floor: the two codecs already differ
//! from each other on the same audio, and that difference is reported
//! alongside.
//!
//! Audio comes from `tests/golden_corpus.bin` (Open Speech Repository Harvard
//! sentences plus synthetic sources), so this runs with no external corpus.
//!
//! Run: cargo run --release -p blip25-conformance-roundtrip \
//!          --example transcode_quality_gate -- [--per-source]

use blip25_conformance_roundtrip::codec::{decode_all, encode_all, transcode_all, FULL, HALF};
use blip25_conformance_roundtrip::corpus::{golden_corpus, Args};
use blip25_conformance_roundtrip::metrics::{pcm_lsd_db, Stats};
use blip25_vocoder::halfrate::frame::fields_from_fec;
use blip25_vocoder::vocoder::{Transcoder, FRAME_SAMPLES};

fn main() {
    let mut args = Args::from_env();
    let per_source = args.flag("--per-source");
    args.finish();
    let (srcs, _) = golden_corpus();
    eprintln!("{} sources from golden_corpus.bin", srcs.len());

    // The three populations are pushed together, so one name list indexes all.
    let (mut gap_fh, mut gap_hf, mut floor) =
        (Stats::default(), Stats::default(), Stats::default());
    let mut scored: Vec<&str> = Vec::new();
    let mut field_diff = [0usize; 9];
    let mut field_frames = 0usize;
    let mut rejects = 0usize;

    if per_source {
        println!(
            "{:<22} {:>9} {:>9} {:>9}",
            "source", "f->h dB", "h->f dB", "floor dB"
        );
    }

    for src in &srcs {
        let (name, pcm) = (src.name.as_str(), &src.pcm);
        if pcm.len() < FRAME_SAMPLES * 4 {
            continue;
        }
        let wire_full = encode_all(FULL, pcm);
        let wire_half = encode_all(HALF, pcm);
        let pcm_full = decode_all(FULL, &wire_full);
        let pcm_half = decode_all(HALF, &wire_half);

        let (wire_fh, r1) = transcode_all(FULL, HALF, &wire_full);
        let (wire_hf, r2) = transcode_all(HALF, FULL, &wire_half);
        let pcm_fh = decode_all(HALF, &wire_fh);
        let pcm_hf = decode_all(FULL, &wire_hf);
        rejects += r1 + r2;

        // Parameter-domain agreement, half-rate destination: transcoded wire vs
        // the native half-rate wire, field by field.
        let mut tc = Transcoder::new(FULL, HALF).expect("direction");
        for (sf, nf) in wire_full
            .chunks_exact(FULL.fec_frame_bytes())
            .zip(wire_half.chunks_exact(HALF.fec_frame_bytes()))
        {
            if let Ok(got) = tc.transcode(sf) {
                let (g, w) = (fields_from_fec(&got), fields_from_fec(nf));
                for k in 0..9 {
                    if g[k] != w[k] {
                        field_diff[k] += 1;
                    }
                }
                field_frames += 1;
            }
        }

        let a = pcm_lsd_db(&pcm_fh, &pcm_half);
        let b = pcm_lsd_db(&pcm_hf, &pcm_full);
        let f = pcm_lsd_db(&pcm_half, &pcm_full);
        if let (Some(a), Some(b), Some(f)) = (a, b, f) {
            gap_fh.push(a);
            gap_hf.push(b);
            floor.push(f);
            scored.push(name);
            if per_source {
                println!("{name:<22} {a:9.2} {b:9.2} {f:9.2}");
            }
        }
    }

    let worst_name = |s: &Stats| s.max_index().map_or("", |i| scored[i]);
    println!(
        "\nLog-spectral distortion vs a native encode of the same audio (dB, lower is better)"
    );
    println!(
        "  full -> half   mean {:6.2}   worst {:6.2}  ({})",
        gap_fh.mean(),
        gap_fh.worst(),
        worst_name(&gap_fh)
    );
    println!(
        "  half -> full   mean {:6.2}   worst {:6.2}  ({})",
        gap_hf.mean(),
        gap_hf.worst(),
        worst_name(&gap_hf)
    );
    println!(
        "  codec floor    mean {:6.2}   worst {:6.2}  ({})",
        floor.mean(),
        floor.worst(),
        worst_name(&floor)
    );
    println!(
        "\n  The floor is native-half vs native-full on the same audio: the two codecs\n  \
         already differ by that much with no conversion involved. A gap at or below\n  \
         the floor means conversion costs less than the codec change itself."
    );

    println!("\nParameter agreement, full -> half vs native half ({field_frames} frames):");
    for (k, name) in [
        "b0 pitch", "b1 vuv", "b2 gain", "b3 prba", "b4 prba", "b5 prba", "b6 hoc", "b7 hoc",
        "b8 hoc",
    ]
    .iter()
    .enumerate()
    {
        println!(
            "  {name:8} differs in {:7} / {field_frames} ({:5.1}%)",
            field_diff[k],
            100.0 * field_diff[k] as f64 / field_frames.max(1) as f64
        );
    }
    if rejects > 0 {
        println!("\n  {rejects} frame(s) rejected by a converter and replaced with an erasure.");
    }
}
