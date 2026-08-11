//! Rate-conversion quality gate — how much worse is a transcode than a native
//! encode of the same audio?
//!
//! The reference corpus can only answer bit-exactness, and only on three stems.
//! This asks the question that actually gates a release, on unlimited data: a
//! consumer hears transcoded audio, so the thing to bound is how far that audio
//! sits from what the destination codec would have produced from the original
//! PCM directly.
//!
//! **A native encode is a ceiling, not a target.** Conversion starts from
//! parameters the source quantizer already discarded information in, so it can
//! never match a direct encode and should not be scored as if it could. What is
//! meaningful is the *gap*, and its floor: the two codecs already differ from
//! each other on the same audio, and that difference is reported alongside so
//! the gap can be read against something.
//!
//! Audio comes from `tests/golden_corpus.bin` — Open Speech Repository Harvard
//! sentences plus synthetic corners, already in the repository, so this runs
//! anywhere with no external corpus.
//!
//! Run: cargo run --release -p blip25-conformance-roundtrip \
//!          --example transcode_quality_gate -- [--per-source]

use blip25_vocoder::halfrate::frame::fields_from_fec;
use blip25_vocoder::vocoder::{Rate, Transcoder, Vocoder, FRAME_SAMPLES};

const CORPUS: &[u8] = include_bytes!("../../../tests/golden_corpus.bin");

// --------------------------------------------------------------------- corpus

struct Rdr<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Rdr<'a> {
    fn u16(&mut self) -> usize {
        let v = u16::from_le_bytes(self.b[self.at..self.at + 2].try_into().unwrap());
        self.at += 2;
        v as usize
    }
    fn u32(&mut self) -> usize {
        let v = u32::from_le_bytes(self.b[self.at..self.at + 4].try_into().unwrap());
        self.at += 4;
        v as usize
    }
    fn take(&mut self, n: usize) -> &'a [u8] {
        let s = &self.b[self.at..self.at + n];
        self.at += n;
        s
    }
}

/// `(name, pcm)` for every source in the fixture.
fn sources() -> Vec<(String, Vec<i16>)> {
    assert_eq!(&CORPUS[0..8], b"B25CORP\x01", "fixture magic");
    let mut r = Rdr { b: CORPUS, at: 8 };
    let n = r.u32();
    r.take(n); // credit
    let n_src = r.u32();
    let mut out = Vec::with_capacity(n_src);
    for _ in 0..n_src {
        let n = r.u32();
        let name = String::from_utf8(r.take(n).to_vec()).expect("utf8");
        let n_frames = r.u32();
        let pcm: Vec<i16> = r
            .take(n_frames * FRAME_SAMPLES * 2)
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        for _ in 0..4 {
            let _ = r.u16();
            let n_wire = r.u32();
            r.take(n_wire);
        }
        for _ in 0..2 {
            let n_pcm = r.u32();
            r.take(n_pcm * 2);
        }
        out.push((name, pcm));
    }
    out
}

// ------------------------------------------------------------------- spectral

/// In-place radix-2 FFT. Vocoded audio is not waveform-preserving, so the
/// comparison has to be spectral — a time-domain SNR between two synthesised
/// signals measures phase, not quality.
fn fft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut m = n >> 1;
        while j >= m && m > 0 {
            j -= m;
            m >>= 1;
        }
        j += m;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * std::f64::consts::PI / len as f64;
        for i in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (wr, wi) = ((ang * k as f64).cos(), (ang * k as f64).sin());
                let (ur, ui) = (re[i + k], im[i + k]);
                let (vr, vi) = (
                    re[i + k + len / 2] * wr - im[i + k + len / 2] * wi,
                    re[i + k + len / 2] * wi + im[i + k + len / 2] * wr,
                );
                re[i + k] = ur + vr;
                im[i + k] = ui + vi;
                re[i + k + len / 2] = ur - vr;
                im[i + k + len / 2] = ui - vi;
            }
        }
        len <<= 1;
    }
}

const NFFT: usize = 256;

/// Root-mean-square log-spectral distortion in dB between two signals, over
/// Hann-windowed half-overlapping frames. Frames where both signals are near
/// silence are skipped: their log spectra are dominated by the 1e-10 floor and
/// would dilute the average toward zero.
fn lsd_db(a: &[i16], b: &[i16]) -> Option<f64> {
    let n = a.len().min(b.len());
    if n < NFFT {
        return None;
    }
    let win: Vec<f64> = (0..NFFT)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / NFFT as f64).cos())
        .collect();
    let mut acc = 0f64;
    let mut frames = 0usize;
    let mut at = 0usize;
    while at + NFFT <= n {
        let energy = |s: &[i16]| -> f64 {
            s[at..at + NFFT]
                .iter()
                .map(|&x| f64::from(x) * f64::from(x))
                .sum()
        };
        // ~ -60 dBFS on a 256-point frame; below this the spectra are noise.
        if energy(a).max(energy(b)) < 256.0 * 32.0 * 32.0 {
            at += NFFT / 2;
            continue;
        }
        let spec = |s: &[i16]| -> Vec<f64> {
            let mut re: Vec<f64> = (0..NFFT).map(|i| f64::from(s[at + i]) * win[i]).collect();
            let mut im = vec![0f64; NFFT];
            fft(&mut re, &mut im);
            (0..NFFT / 2)
                .map(|k| 10.0 * (re[k] * re[k] + im[k] * im[k] + 1e-10).log10())
                .collect()
        };
        let (sa, sb) = (spec(a), spec(b));
        let mut sum = 0f64;
        for k in 0..NFFT / 2 {
            let d = sa[k] - sb[k];
            sum += d * d;
        }
        acc += (sum / (NFFT / 2) as f64).sqrt();
        frames += 1;
        at += NFFT / 2;
    }
    (frames > 0).then(|| acc / frames as f64)
}

// ----------------------------------------------------------------------- runs

/// Native encode at `rate`, then decode its own bits. Returns `(wire, pcm)`.
fn native(rate: Rate, pcm: &[i16]) -> (Vec<u8>, Vec<i16>) {
    let mut tx = Vocoder::new(rate);
    let mut wire = Vec::new();
    for f in pcm.chunks_exact(FRAME_SAMPLES) {
        wire.extend(tx.encode_pcm(f).expect("frame"));
    }
    let mut rx = Vocoder::new(rate);
    let mut out = Vec::new();
    for f in wire.chunks_exact(rate.fec_frame_bytes()) {
        out.extend(rx.decode_bits(f).expect("frame"));
    }
    (wire, out)
}

/// Transcode `wire` from `from` to `to`, then decode. Frames the converter
/// rejects are replaced by the destination's erasure frame, so the output stays
/// frame-aligned with the native run and the rejection is audible rather than
/// silently dropped.
fn transcoded(from: Rate, to: Rate, wire: &[u8]) -> (Vec<i16>, usize) {
    let mut tc = Transcoder::new(from, to).expect("direction");
    let mut rx = Vocoder::new(to);
    let mut out = Vec::new();
    let mut rejected = 0usize;
    let erasure = to.erasure_frame();
    for f in wire.chunks_exact(from.fec_frame_bytes()) {
        let dst = match tc.transcode(f) {
            Ok(d) => d,
            Err(_) => {
                rejected += 1;
                erasure.clone()
            }
        };
        out.extend(rx.decode_bits(&dst).expect("frame"));
    }
    (out, rejected)
}

struct Agg {
    n: usize,
    sum: f64,
    worst: f64,
    worst_name: String,
}

impl Agg {
    fn new() -> Self {
        Agg {
            n: 0,
            sum: 0.0,
            worst: 0.0,
            worst_name: String::new(),
        }
    }
    fn push(&mut self, v: f64, name: &str) {
        self.n += 1;
        self.sum += v;
        if v > self.worst {
            self.worst = v;
            self.worst_name = name.to_string();
        }
    }
    fn mean(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.sum / self.n as f64
        }
    }
}

fn main() {
    let per_source = std::env::args().any(|a| a == "--per-source");
    let srcs = sources();
    eprintln!("{} sources from golden_corpus.bin", srcs.len());

    const FULL: Rate = Rate::FullRate7200x4400;
    const HALF: Rate = Rate::HalfRate3600x2450;

    let (mut gap_fh, mut gap_hf, mut floor) = (Agg::new(), Agg::new(), Agg::new());
    let mut field_diff = [0usize; 9];
    let mut field_frames = 0usize;
    let mut rejects = 0usize;

    if per_source {
        println!(
            "{:<22} {:>9} {:>9} {:>9}",
            "source", "f->h dB", "h->f dB", "floor dB"
        );
    }

    for (name, pcm) in &srcs {
        if pcm.len() < FRAME_SAMPLES * 4 {
            continue;
        }
        let (wire_full, pcm_full) = native(FULL, pcm);
        let (wire_half, pcm_half) = native(HALF, pcm);

        let (pcm_fh, r1) = transcoded(FULL, HALF, &wire_full);
        let (pcm_hf, r2) = transcoded(HALF, FULL, &wire_half);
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

        let a = lsd_db(&pcm_fh, &pcm_half);
        let b = lsd_db(&pcm_hf, &pcm_full);
        let f = lsd_db(&pcm_half, &pcm_full);
        if let (Some(a), Some(b), Some(f)) = (a, b, f) {
            gap_fh.push(a, name);
            gap_hf.push(b, name);
            floor.push(f, name);
            if per_source {
                println!("{name:<22} {a:9.2} {b:9.2} {f:9.2}");
            }
        }
    }

    println!(
        "\nLog-spectral distortion vs a native encode of the same audio (dB, lower is better)"
    );
    println!(
        "  full -> half   mean {:6.2}   worst {:6.2}  ({})",
        gap_fh.mean(),
        gap_fh.worst,
        gap_fh.worst_name
    );
    println!(
        "  half -> full   mean {:6.2}   worst {:6.2}  ({})",
        gap_hf.mean(),
        gap_hf.worst,
        gap_hf.worst_name
    );
    println!(
        "  codec floor    mean {:6.2}   worst {:6.2}  ({})",
        floor.mean(),
        floor.worst,
        floor.worst_name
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
