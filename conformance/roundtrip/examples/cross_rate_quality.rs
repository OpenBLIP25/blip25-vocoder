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
//!     --example cross_rate_quality -- [tv-rc-dir]
//! ```

use blip25_vocoder::halfrate::dequantize::{decode_to_params, Decoded, DecoderState};
use blip25_vocoder::halfrate::frame::decode_frame;
use blip25_vocoder::mbe_params::MbeParams;
use blip25_vocoder::rate_conversion::FullToHalfConverter;
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};

/// Frequency points the envelope is sampled at, spanning the band the codec
/// actually carries.
const BINS: usize = 32;
const F_LO: f64 = 200.0;
const F_HI: f64 = 3600.0;
const SAMPLE_RATE: f64 = 8000.0;

const STEMS: [&str; 3] = ["dam", "alltone", "sine0_4k"];

fn main() {
    let root = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("reference-material/Vectors/tv-rc"));

    if !root.join("p25").exists() {
        println!(
            "SKIP: no reference corpus at {}. It is not ours to redistribute;\n\
             point this at a local copy.",
            root.display()
        );
        return;
    }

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
        let d = to_dibits::<72>(&src[i * 18..(i + 1) * 18]);
        match conv.convert(&d) {
            // Hold the frame slot on rejection so the three streams stay
            // aligned; the frame is then simply excluded below.
            Ok(o) => ours.extend(pack(&o)),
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

/// Sample the harmonic envelope on the fixed grid, in dB. Harmonic `k` sits at
/// `k * omega_0`, so a grid frequency lands at a fractional harmonic index and
/// is interpolated between its neighbours in the log domain.
fn envelope(p: &MbeParams) -> Option<[f64; BINS]> {
    let l = p.harmonic_count() as usize;
    if l == 0 {
        return None;
    }
    let amps = p.amplitudes_slice();
    let w0 = f64::from(p.omega_0());
    // Rejects NaN as well as non-positive, which a damaged frame can produce.
    if !w0.is_finite() || w0 <= 0.0 {
        return None;
    }
    let mut out = [0.0; BINS];
    for (i, slot) in out.iter_mut().enumerate() {
        let hz = F_LO + (F_HI - F_LO) * (i as f64) / (BINS as f64 - 1.0);
        let k = hz * 2.0 * PI / SAMPLE_RATE / w0;
        let k0 = (k.floor() as usize).clamp(1, l);
        let k1 = (k0 + 1).min(l);
        let lo = f64::from(amps[k0 - 1]).max(1e-6);
        let hi = f64::from(amps[k1 - 1]).max(1e-6);
        let t = (k - k0 as f64).clamp(0.0, 1.0);
        *slot = 20.0 * ((1.0 - t) * lo.log10() + t * hi.log10());
    }
    Some(out)
}

/// Mean absolute dB difference after removing each envelope's own mean, so a
/// level offset is not counted as spectral distortion.
fn lsd(a: &[f64; BINS], b: &[f64; BINS]) -> f64 {
    let ma = a.iter().sum::<f64>() / BINS as f64;
    let mb = b.iter().sum::<f64>() / BINS as f64;
    a.iter()
        .zip(b)
        .map(|(x, y)| ((x - ma) - (y - mb)).abs())
        .sum::<f64>()
        / BINS as f64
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
            let d = to_dibits::<36>(f);
            match decode_to_params(&decode_frame(&d).info, &mut state) {
                Ok(Decoded::Voice(p)) => Some(p),
                Ok(Decoded::Tone { params, .. }) => Some(params),
                _ => None,
            }
        })
        .collect()
}

fn to_dibits<const N: usize>(bytes: &[u8]) -> [u8; N] {
    core::array::from_fn(|i| {
        let hi = (bytes[(2 * i) / 8] >> (7 - ((2 * i) % 8))) & 1;
        let lo = (bytes[(2 * i + 1) / 8] >> (7 - ((2 * i + 1) % 8))) & 1;
        (hi << 1) | lo
    })
}

fn pack(dibits: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; dibits.len() * 2 / 8];
    for (i, &d) in dibits.iter().enumerate() {
        out[(2 * i) / 8] |= ((d >> 1) & 1) << (7 - ((2 * i) % 8));
        out[(2 * i + 1) / 8] |= (d & 1) << (7 - ((2 * i + 1) % 8));
    }
    out
}
