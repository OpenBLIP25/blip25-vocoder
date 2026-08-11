//! Render the rate-conversion listening set to WAV.
//!
//! Measurements put the converter ~0.3 dB from the codec floor. This is the
//! check no metric provides: a human ear on the actual output.
//!
//! Every conversion is rendered next to its ANCHORS, because "how good is the
//! conversion" is unanswerable alone — the two codecs already differ from each
//! other on the same audio with no conversion involved, and that difference is
//! the floor you are really judging against. Listen in this order per source:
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
//! TONES ARE A SEPARATE CHAIN and cannot use our own encoder: encode-side
//! Annex T tone detection is off, so a tone we encode ourselves goes out as an
//! ordinary voice frame and never exercises the tone bridge. The tone set is
//! therefore driven from the reference's own r33 bitstream, which carries real
//! Annex T tone frames.
//!
//! Run: cargo run --release -q -p blip25-conformance-roundtrip \
//!          --example listening_set -- <tv-rc-dir> <out-dir>

use blip25_vocoder::vocoder::{Rate, Transcoder, Vocoder, FRAME_SAMPLES};
use std::io::Write;

const FULL: Rate = Rate::FullRate7200x4400;
const HALF: Rate = Rate::HalfRate3600x2450;

fn wav(path: &str, pcm: &[i16]) {
    let n = pcm.len();
    let data = 2 * n;
    let mut f = std::fs::File::create(path).expect("create wav");
    let mut h: Vec<u8> = Vec::new();
    h.extend(b"RIFF");
    h.extend(((36 + data) as u32).to_le_bytes());
    h.extend(b"WAVEfmt ");
    h.extend(16u32.to_le_bytes());
    h.extend(1u16.to_le_bytes()); // PCM
    h.extend(1u16.to_le_bytes()); // mono
    h.extend(8000u32.to_le_bytes());
    h.extend(16000u32.to_le_bytes()); // byte rate
    h.extend(2u16.to_le_bytes()); // block align
    h.extend(16u16.to_le_bytes()); // bits
    h.extend(b"data");
    h.extend((data as u32).to_le_bytes());
    h.reserve(data);
    for s in pcm {
        h.extend(s.to_le_bytes());
    }
    f.write_all(&h).expect("write wav");
}

/// Interleave two mono takes into one stereo file: left is the anchor, right
/// the arm under test. Judging by ear balance beats switching between files —
/// a difference you cannot hear as a lateral shift is unlikely to matter.
fn wav_stereo(path: &str, left: &[i16], right: &[i16]) {
    let n = left.len().min(right.len());
    let data = 4 * n;
    let mut f = std::fs::File::create(path).expect("create wav");
    let mut h: Vec<u8> = Vec::new();
    h.extend(b"RIFF");
    h.extend(((36 + data) as u32).to_le_bytes());
    h.extend(b"WAVEfmt ");
    h.extend(16u32.to_le_bytes());
    h.extend(1u16.to_le_bytes()); // PCM
    h.extend(2u16.to_le_bytes()); // stereo
    h.extend(8000u32.to_le_bytes());
    h.extend(32000u32.to_le_bytes()); // byte rate = 8000 * 2ch * 2B
    h.extend(4u16.to_le_bytes()); // block align
    h.extend(16u16.to_le_bytes());
    h.extend(b"data");
    h.extend((data as u32).to_le_bytes());
    h.reserve(data);
    for i in 0..n {
        h.extend(left[i].to_le_bytes());
        h.extend(right[i].to_le_bytes());
    }
    f.write_all(&h).expect("write wav");
}

fn read_pcm(path: &str, max_frames: usize) -> Vec<i16> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    b.chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .take(max_frames * FRAME_SAMPLES)
        .collect()
}

/// PCM -> `rate` -> PCM, no conversion. The anchor.
fn native(rate: Rate, pcm: &[i16]) -> Vec<i16> {
    let mut tx = Vocoder::new(rate);
    let mut wire = Vec::new();
    for f in pcm.chunks_exact(FRAME_SAMPLES) {
        wire.extend(tx.encode_pcm(f).expect("frame"));
    }
    decode_all(rate, &wire)
}

/// PCM -> `from` -> convert -> `to` -> PCM.
fn converted(from: Rate, to: Rate, pcm: &[i16]) -> Vec<i16> {
    let mut tx = Vocoder::new(from);
    let mut wire = Vec::new();
    for f in pcm.chunks_exact(FRAME_SAMPLES) {
        wire.extend(tx.encode_pcm(f).expect("frame"));
    }
    decode_all(to, &transcode_all(from, to, &wire))
}

fn transcode_all(from: Rate, to: Rate, wire: &[u8]) -> Vec<u8> {
    let mut tc = Transcoder::new(from, to).expect("direction");
    let erasure = to.erasure_frame();
    let mut out = Vec::new();
    for f in wire.chunks_exact(from.fec_frame_bytes()) {
        match tc.transcode(f) {
            Ok(d) => out.extend(d),
            Err(_) => out.extend(erasure.iter().copied()),
        }
    }
    out
}

fn decode_all(rate: Rate, wire: &[u8]) -> Vec<i16> {
    let mut rx = Vocoder::new(rate);
    let mut out = Vec::new();
    for f in wire.chunks_exact(rate.fec_frame_bytes()) {
        out.extend(rx.decode_bits(f).expect("frame"));
    }
    out
}

fn main() {
    let mut args = std::env::args().skip(1);
    let root = args
        .next()
        .unwrap_or_else(|| "reference-material/Vectors/tv-rc".into());
    let out = args.next().unwrap_or_else(|| ".".into());
    std::fs::create_dir_all(&out).expect("out dir");

    // ---- speech and general material, both directions plus anchors --------
    // `dam` and `clean` render in full; `alltone` is a synthetic sweep where
    // 10 s tells you everything 60 s would.
    for (name, stem, frames) in [
        ("speech-dam", "dam", usize::MAX),
        ("speech-clean", "clean", usize::MAX),
        ("tonal", "alltone", 500usize),
    ] {
        let src = read_pcm(&format!("{root}/{stem}.pcm"), frames);
        if src.len() < FRAME_SAMPLES {
            eprintln!("SKIP {stem}: no input");
            continue;
        }
        let nat_half = native(HALF, &src);
        let nat_full = native(FULL, &src);
        let f2h = converted(FULL, HALF, &src);
        let h2f = converted(HALF, FULL, &src);

        wav(&format!("{out}/{name}-1-original.wav"), &src);
        wav(&format!("{out}/{name}-2-native-half.wav"), &nat_half);
        wav(&format!("{out}/{name}-3-native-full.wav"), &nat_full);
        wav(&format!("{out}/{name}-4-full-to-half.wav"), &f2h);
        wav(&format!("{out}/{name}-5-half-to-full.wav"), &h2f);

        // Stereo A/B. Each pair ends at the SAME rate, so the only difference
        // is whether conversion was in the path: left is that rate reached
        // natively, right is it reached by converting. Anything you hear as a
        // lateral shift is the cost of conversion and nothing else.
        wav_stereo(
            &format!("{out}/{name}-6-STEREO-L-native-half-R-full-to-half.wav"),
            &nat_half,
            &f2h,
        );
        wav_stereo(
            &format!("{out}/{name}-7-STEREO-L-native-full-R-half-to-full.wav"),
            &nat_full,
            &h2f,
        );
        eprintln!("{name}: 7 files ({} s)", src.len() / 8000);
    }

    // ---- tones: driven from the reference's own bitstream ------------------
    // Our encoder cannot produce Annex T tone frames (encode-side detection is
    // off), so a self-encoded tone would never reach the tone bridge. These
    // start from the reference's r33 frames, which carry real tone frames.
    for (name, stem, frames) in [("dtmf", "dtmf", 500usize), ("sweep", "sine0_4k", 500)] {
        let path = format!("{root}/r33/{stem}.bit");
        let Ok(bits) = std::fs::read(&path) else {
            eprintln!("SKIP {stem}: {path} absent");
            continue;
        };
        let fb = HALF.fec_frame_bytes();
        let take = (frames * fb).min(bits.len() / fb * fb);
        let src = &bits[..take];

        // What the source stream sounds like decoded natively at half rate.
        wav(
            &format!("{out}/{name}-1-source-half.wav"),
            &decode_all(HALF, src),
        );
        // The chain under test: half -> full conversion, decoded at full rate.
        wav(
            &format!("{out}/{name}-2-half-to-full.wav"),
            &decode_all(FULL, &transcode_all(HALF, FULL, src)),
        );
        // The reference's OWN conversion of the same frames, if the corpus has
        // it -- the target to judge against.
        let refpath = format!("{root}/r33/p25/{stem}.bit");
        if let Ok(rb) = std::fs::read(&refpath) {
            let n = (take / fb) * FULL.fec_frame_bytes();
            if rb.len() >= n {
                wav(
                    &format!("{out}/{name}-3-reference-conversion.wav"),
                    &decode_all(FULL, &rb[..n]),
                );
            }
        }
        eprintln!("{name}: rendered from {} frames", take / fb);
    }

    eprintln!("\nwrote to {out}");
}
