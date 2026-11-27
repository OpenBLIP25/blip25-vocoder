//! Is rate conversion *good enough*? — log-spectral distortion, with the
//! reference's own conversion loss as the yardstick.
//!
//! [`cross_rate_compare`] answers "does it match bit for bit", and the answer
//! for cross-codec pairs is no. That is the wrong question for a converter:
//! decoding at one rate and re-encoding at another is lossy by construction,
//! and even the reference's own converter lands nowhere near its own direct
//! encode of the same audio. What matters is how much spectral damage the
//! conversion does, measured against how much the reference's own conversion
//! does.
//!
//! **Waveform metrics do not work here.** MBE synthesis rebuilds unvoiced
//! energy with random phase, so two decodes of different-but-equivalent
//! bitstreams are uncorrelated: the reference's own two outputs score −2.77 dB
//! SNR against each other. This compares the *harmonic envelope* instead,
//! sampled on a fixed frequency grid and differenced in dB, with the per-frame
//! mean removed so a pure level offset cannot masquerade as spectral error.
//!
//! Three distances per stem, and only the comparison between them means
//! anything:
//!
//! * **ours vs reference-conversion** — how far our converter is from theirs.
//! * **reference-conversion vs reference-direct** — the inherent cost of
//!   converting rather than encoding at the target rate. The yardstick: no
//!   converter can beat this without being a better encoder.
//! * **ours vs reference-direct** — our total distance from ideal. Compare it
//!   to the yardstick; the difference is the headroom actually available.
//!
//! Rough reading of log-spectral distortion: under 1 dB is transparent, 1–2 dB
//! good, 2–4 dB audible but serviceable, beyond 4 dB degraded.
//!
//! ```sh
//! cargo run --release -p blip25-conformance-roundtrip \
//!     --example cross_rate_quality -- [--vectors <dir>]
//! ```

use blip25_conformance_roundtrip::corpus::{rate_conversion_vectors, Args};
use blip25_conformance_roundtrip::dibits;
use blip25_conformance_roundtrip::metrics::{envelope, envelope_lsd as lsd};
use blip25_vocoder::halfrate::dequantize::{decode_to_params, Decoded, DecoderState};
use blip25_vocoder::halfrate::frame::decode_frame;
use blip25_vocoder::mbe_params::MbeParams;
use blip25_vocoder::rate_conversion::FullToHalfConverter;
use std::fs;
use std::path::Path;

const STEMS: [&str; 3] = ["dam", "alltone", "sine0_4k"];

fn main() {
    let mut args = Args::from_env();
    let root = rate_conversion_vectors(&mut args, "p25");
    args.finish();

    println!("log-spectral distortion, dB — mean removed, lower is closer\n");
    println!(
        "{:<10} {:>18} {:>26} {:>20} {:>10}",
        "stem", "ours vs ref-conv", "ref-conv vs ref-direct", "ours vs ref-direct", "headroom"
    );
    println!("{}", "-".repeat(88));

    for stem in STEMS {
        let Some((a, b, c)) = distances(&root, stem) else {
            println!("{stem:<10} (vectors missing)");
            continue;
        };
        // How much better our converter could get before it is as close to a
        // direct encode as the reference's converter manages.
        let headroom = c - b;
        println!(
            "{:<10} {:>15.2} dB {:>23.2} dB {:>17.2} dB {:>7.2} dB",
            stem, a, b, c, headroom
        );
    }

    println!(
        "\nheadroom = (ours vs ref-direct) - (ref-conv vs ref-direct): the spectral\n\
         distance still attributable to our converter rather than to conversion itself."
    );
}

/// `(ours vs ref-conv, ref-conv vs ref-direct, ours vs ref-direct)`.
fn distances(root: &Path, stem: &str) -> Option<(f64, f64, f64)> {
    let src = fs::read(root.join("p25").join(format!("{stem}.bit"))).ok()?;
    let ref_conv = fs::read(root.join("p25/r33").join(format!("{stem}.bit"))).ok()?;
    let ref_direct = fs::read(root.join("r33").join(format!("{stem}.bit"))).ok()?;

    let frames = src.len() / 18;
    let mut conv = FullToHalfConverter::new();
    let mut ours: Vec<u8> = Vec::with_capacity(frames * 9);
    for i in 0..frames {
        let d = dibits::unpack::<72>(&src[i * 18..(i + 1) * 18]);
        match conv.convert(&d) {
            // Hold the frame slot on rejection so the three streams stay
            // aligned; the frame is then simply excluded below.
            Ok(o) => ours.extend(dibits::pack(&o)),
            Err(_) => ours.extend([0u8; 9]),
        }
    }

    let (pa, pb, pc) = (params(&ours), params(&ref_conv), params(&ref_direct));
    let n = frames.min(pa.len()).min(pb.len()).min(pc.len());

    let (mut s1, mut s2, mut s3, mut counted) = (0.0, 0.0, 0.0, 0usize);
    for i in 0..n {
        let (Some(x), Some(y), Some(z)) = (&pa[i], &pb[i], &pc[i]) else {
            continue;
        };
        let (Some(ex), Some(ey), Some(ez)) = (envelope(x), envelope(y), envelope(z)) else {
            continue;
        };
        s1 += lsd(&ex, &ey);
        s2 += lsd(&ey, &ez);
        s3 += lsd(&ex, &ez);
        counted += 1;
    }
    (counted > 0).then(|| {
        let k = counted as f64;
        (s1 / k, s2 / k, s3 / k)
    })
}

/// Tone frames must be included, not skipped. A converter that emits them —
/// which the reference does on tonal input, and which this crate now does —
/// would otherwise have those frames dropped from the comparison, leaving only
/// the harder voice frames and making a genuine improvement read as a
/// regression. `Decoded::Tone` already carries the Eq. 206–209 parameters, so
/// both kinds land in the same envelope comparison.
fn params(bits: &[u8]) -> Vec<Option<MbeParams>> {
    let mut state = DecoderState::new();
    bits.chunks_exact(9)
        .map(|f| {
            let d = dibits::unpack::<36>(f);
            match decode_to_params(&decode_frame(&d).info, &mut state) {
                Ok(Decoded::Voice(p)) => Some(p),
                Ok(Decoded::Tone { params, .. }) => Some(params),
                _ => None,
            }
        })
        .collect()
}
