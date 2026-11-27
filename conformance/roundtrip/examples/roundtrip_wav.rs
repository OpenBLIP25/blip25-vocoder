//! Encode a PCM file through the half-rate encoder and decode it straight back,
//! writing the result as a WAV for listening.
//!
//! Usage:
//!   roundtrip_wav <in.pcm> <out.wav>
//!
//! Field-match percentages do not measure perceptual quality, and raising a
//! field's agreement can cost audible quality. This tool is how a change is
//! checked by ear. Set `BLIP25_NO_ENHANCEMENT` to bypass the output
//! conditioning chain and hear the bare codec.

use blip25_conformance_roundtrip::io::{read_pcm, write_wav};
use blip25_vocoder::vocoder::{Rate, Vocoder, FRAME_SAMPLES};
use std::env;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: roundtrip_wav <in.pcm> <out.wav>");
        std::process::exit(2);
    }
    let pcm = read_pcm(&args[1])?;
    let n_frames = pcm.len() / FRAME_SAMPLES;

    let mut enc = Vocoder::new(Rate::HalfRate3600x2450);
    let mut dec = Vocoder::new(Rate::HalfRate3600x2450);
    // The outbound conditioning chain is default-ON and includes an output-gain
    // stage, so it confounds any measurement of the codec's own level
    // behaviour. This switch isolates the codec.
    if std::env::var("BLIP25_NO_ENHANCEMENT").is_ok() {
        enc.set_enhancement(blip25_vocoder::enhancement::EnhancementMode::None);
        dec.set_enhancement(blip25_vocoder::enhancement::EnhancementMode::None);
    }
    let mut out: Vec<i16> = Vec::with_capacity(n_frames * FRAME_SAMPLES);
    for f in 0..n_frames {
        let bits = enc.encode_pcm(&pcm[f * FRAME_SAMPLES..(f + 1) * FRAME_SAMPLES])?;
        out.extend_from_slice(&dec.decode_bits(&bits)?);
    }

    write_wav(&args[2], &out)?;

    let rms =
        |v: &[i16]| (v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
    eprintln!(
        "{} frames -> {} ({} samples, in_rms {:.0}, out_rms {:.0}, ratio {:.3})",
        n_frames,
        args[2],
        out.len(),
        rms(&pcm),
        rms(&out),
        rms(&out) / rms(&pcm).max(1.0)
    );
    Ok(())
}
