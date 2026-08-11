//! One-shot regeneration of `tests/dvsi_gold.bin` from reference captures.
//!
//! The fixture is committed, so this only needs running if the capture set
//! changes. It reads a directory of reference-produced artifacts — none of
//! which are redistributable — and writes the compact form the conformance
//! test replays. See `tests/dvsi_gold.rs` for the layout it emits.
//!
//! ```sh
//! cargo run --release -p blip25-vocoder --example build_dvsi_gold -- <capture-dir>
//! ```
//!
//! `<capture-dir>` must contain, for the vector named by the optional second
//! argument (default `mark`):
//!
//! ```text
//!   <vec>.pcm                  input audio, raw i16 LE @ 8 kHz
//!   <vec>.ambe2.bits           emitted AMBE+2 payloads, 7 bytes/frame, natural order
//!   <vec>.imbe.bits            emitted IMBE payloads, 11 bytes/frame
//!   ambe2/<vec>_decoded.wav    the reference's own decode of its own AMBE+2 bits
//!   ambe2/<vec>.bits           those bits, 7 bytes/frame
//!   imbe/<vec>_decoded.wav     the reference's own decode of its own IMBE bits
//!   imbe/<vec>.bits            those bits, 12 bytes/frame
//! ```

use blip25_vocoder::vocoder::{Rate, Transcoder};
use std::fs;
use std::path::Path;

/// Rates in the order `tests/dvsi_gold.rs` expects them.
const RATES: [Rate; 4] = [
    Rate::FullRate7200x4400,
    Rate::FullRate4400x4400,
    Rate::HalfRate3600x2450,
    Rate::HalfRate2450x2450,
];

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = Path::new(args.get(1).map(String::as_str).unwrap_or_else(|| {
        eprintln!("usage: build_dvsi_gold <capture-dir> [vector]");
        std::process::exit(2)
    }));
    let vec_name = args.get(2).map(String::as_str).unwrap_or("mark");

    let pcm = fs::read(dir.join(format!("{vec_name}.pcm"))).expect("input PCM");
    let n_frames = pcm.len() / 320;
    let ambe = fs::read(dir.join(format!("{vec_name}.ambe2.bits"))).expect("AMBE+2 payloads");
    let imbe = fs::read(dir.join(format!("{vec_name}.imbe.bits"))).expect("IMBE payloads");

    let mut out: Vec<u8> = Vec::new();
    out.extend(b"B25GOLD\x01");
    out.extend((n_frames as u32).to_le_bytes());
    out.extend(&pcm);

    for rate in RATES {
        let frame_bytes = rate.fec_frame_bytes();
        let src: Vec<&[u8]> = match rate {
            Rate::FullRate7200x4400 | Rate::FullRate4400x4400 => imbe.chunks_exact(11).collect(),
            _ => ambe.chunks_exact(7).collect(),
        };
        out.extend((frame_bytes as u16).to_le_bytes());
        out.extend((src.len() as u32).to_le_bytes());
        for payload in &src {
            let wire = to_wire(rate, payload);
            assert_eq!(wire.len(), frame_bytes, "{rate:?}");
            out.extend(&wire);
        }
    }

    for (subdir, payload_bytes) in [("ambe2", 7usize), ("imbe", 12)] {
        let wav = fs::read(dir.join(subdir).join(format!("{vec_name}_decoded.wav")))
            .expect("reference decoded audio");
        out.extend((((wav.len() - 44) / 2) as u32).to_le_bytes());
        out.extend(&wav[44..]);
        let bits = fs::read(dir.join(subdir).join(format!("{vec_name}.bits")))
            .expect("reference payloads");
        out.extend((payload_bytes as u16).to_le_bytes());
        out.extend(((bits.len() / payload_bytes) as u32).to_le_bytes());
        out.extend(&bits);
    }

    let dest = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/dvsi_gold.bin");
    fs::write(&dest, &out).expect("write fixture");
    println!(
        "wrote {} bytes ({n_frames} frames) to {}",
        out.len(),
        dest.display()
    );
}

/// Wrap reference payload bits in the wire format `rate` names.
fn to_wire(rate: Rate, payload: &[u8]) -> Vec<u8> {
    match rate {
        Rate::FullRate4400x4400 => payload.to_vec(),
        Rate::FullRate7200x4400 => {
            Transcoder::new(Rate::FullRate4400x4400, Rate::FullRate7200x4400)
                .expect("supported direction")
                .transcode(payload)
                .expect("add FEC")
        }
        // The capture's AMBE+2 payloads are already the 7-octet natural-order
        // no-FEC wire, so that rate is a straight copy and the FEC-bearing one
        // is a transcode up from it.
        Rate::HalfRate2450x2450 => payload.to_vec(),
        _ => Transcoder::new(Rate::HalfRate2450x2450, Rate::HalfRate3600x2450)
            .expect("supported direction")
            .transcode(payload)
            .expect("add FEC"),
    }
}
