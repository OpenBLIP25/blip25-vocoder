//! Render the rate-conversion listening set to WAV.
//!
//! The metrics in the other tools do not replace listening to the output.
//!
//! Every conversion is rendered next to its anchors. The two codecs already
//! differ from each other on the same audio with no conversion involved, and
//! that difference is the floor a conversion is judged against. Listen in this
//! order per source:
//!
//!   1. original          the input
//!   2. native-half       PCM -> half -> PCM            (what half rate costs)
//!   3. native-full       PCM -> full -> PCM            (what full rate costs)
//!   4. full-to-half      PCM -> full -> [convert] -> half -> PCM
//!   5. half-to-full      PCM -> half -> [convert] -> full -> PCM
//!
//! (4) should sound like (2) and (5) like (3). Any gap between them is what
//! conversion costs on top of the codec change.
//!
//! Tones are a separate chain. Encode-side Annex T tone detection is off, so a
//! tone encoded here goes out as an ordinary voice frame and never reaches the
//! tone bridge. The tone set is driven from the reference's own r33 bitstream,
//! which carries real Annex T tone frames.
//!
//! ```sh
//! cargo run --release -p blip25-conformance-roundtrip \
//!     --example listening_set -- [--vectors <dir>] [out-dir]
//! ```

use blip25_conformance_roundtrip::codec::{decode_all, encode_all, transcode_all, FULL, HALF};
use blip25_conformance_roundtrip::corpus::{rate_conversion_vectors, Args};
use blip25_conformance_roundtrip::io::{read_pcm, write_wav, write_wav_stereo};
use blip25_vocoder::vocoder::{Rate, FRAME_SAMPLES};
use std::path::Path;

/// PCM -> `from` -> convert -> `to` -> PCM.
fn converted(from: Rate, to: Rate, pcm: &[i16]) -> Vec<i16> {
    let (wire, _rejected) = transcode_all(from, to, &encode_all(from, pcm));
    decode_all(to, &wire)
}

fn wav(dir: &Path, name: &str, pcm: &[i16]) {
    write_wav(dir.join(name), pcm).expect("write wav");
}

fn main() {
    let mut args = Args::from_env();
    let root = rate_conversion_vectors(&mut args, "r33");
    let out = args.positional().unwrap_or_else(|| ".".into());
    args.finish();
    let out = Path::new(&out);

    // ---- speech and general material, both directions plus anchors --------
    // `dam` and `clean` render in full; `alltone` is a synthetic sweep where
    // 10 s tells you everything 60 s would.
    for (name, stem, frames) in [
        ("speech-dam", "dam", usize::MAX),
        ("speech-clean", "clean", usize::MAX),
        ("tonal", "alltone", 500usize),
    ] {
        let mut src = read_pcm(root.join(format!("{stem}.pcm"))).unwrap_or_default();
        src.truncate(frames.saturating_mul(FRAME_SAMPLES));
        if src.len() < FRAME_SAMPLES {
            eprintln!("SKIP {stem}: no input");
            continue;
        }
        let nat_half = decode_all(HALF, &encode_all(HALF, &src));
        let nat_full = decode_all(FULL, &encode_all(FULL, &src));
        let f2h = converted(FULL, HALF, &src);
        let h2f = converted(HALF, FULL, &src);

        wav(out, &format!("{name}-1-original.wav"), &src);
        wav(out, &format!("{name}-2-native-half.wav"), &nat_half);
        wav(out, &format!("{name}-3-native-full.wav"), &nat_full);
        wav(out, &format!("{name}-4-full-to-half.wav"), &f2h);
        wav(out, &format!("{name}-5-half-to-full.wav"), &h2f);

        // Stereo A/B. Each pair ends at the SAME rate, so the only difference
        // is whether conversion was in the path: left is that rate reached
        // natively, right is it reached by converting. Anything you hear as a
        // lateral shift is the cost of conversion and nothing else.
        write_wav_stereo(
            out.join(format!("{name}-6-STEREO-L-native-half-R-full-to-half.wav")),
            &nat_half,
            &f2h,
        )
        .expect("write wav");
        write_wav_stereo(
            out.join(format!("{name}-7-STEREO-L-native-full-R-half-to-full.wav")),
            &nat_full,
            &h2f,
        )
        .expect("write wav");
        eprintln!("{name}: 7 files ({} s)", src.len() / 8000);
    }

    // ---- tones: driven from the reference's own bitstream ------------------
    // Our encoder cannot produce Annex T tone frames (encode-side detection is
    // off), so a self-encoded tone would never reach the tone bridge. These
    // start from the reference's r33 frames, which carry real tone frames.
    for (name, stem, frames) in [("dtmf", "dtmf", 500usize), ("sweep", "sine0_4k", 500)] {
        let path = root.join("r33").join(format!("{stem}.bit"));
        let Ok(bits) = std::fs::read(&path) else {
            eprintln!("SKIP {stem}: {} absent", path.display());
            continue;
        };
        let fb = HALF.fec_frame_bytes();
        let take = (frames * fb).min(bits.len() / fb * fb);
        let src = &bits[..take];

        // What the source stream sounds like decoded natively at half rate.
        wav(
            out,
            &format!("{name}-1-source-half.wav"),
            &decode_all(HALF, src),
        );
        // The chain under test: half -> full conversion, decoded at full rate.
        wav(
            out,
            &format!("{name}-2-half-to-full.wav"),
            &decode_all(FULL, &transcode_all(HALF, FULL, src).0),
        );
        // The reference's OWN conversion of the same frames, if the corpus has
        // it -- the target to judge against.
        let refpath = root.join("r33/p25").join(format!("{stem}.bit"));
        if let Ok(rb) = std::fs::read(&refpath) {
            let n = (take / fb) * FULL.fec_frame_bytes();
            if rb.len() >= n {
                wav(
                    out,
                    &format!("{name}-3-reference-conversion.wav"),
                    &decode_all(FULL, &rb[..n]),
                );
            }
        }
        eprintln!("{name}: rendered from {} frames", take / fb);
    }

    eprintln!("\nwrote to {}", out.display());
}
