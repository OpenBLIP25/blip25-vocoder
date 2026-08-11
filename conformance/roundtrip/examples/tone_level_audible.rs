//! How loud is a converted tone? — the audible size of the tone-bridge level
//! error, and the ceiling a parameter-domain bridge can reach.
//!
//! `cross_rate_compare` scores rate conversion in bits, and bits understate a
//! level error. The half → full tone arm builds its full-rate frame from a
//! magnitude envelope measured by re-analysing the synthesised tone through the
//! engine, anchored on the Eq. 209 amplitude the frame asked for, so no
//! converted tone frame lands on the gain codebook floor. It is not at reference
//! parity: converted tone frames sit a median 2.65 dB (alltone) and 5.60 dB
//! (DTMF) below the reference converter, the sweep stem is at parity
//! (−0.01 dB), and the transmitted gain word disagrees with the reference on
//! 98–99.8% of tone frames. On the wire that is one field out of nine; in the
//! air it is a DTMF digit several dB quieter than the reference converter sends.
//!
//! So this measures the level error the way a listener meets it: decode both our
//! converted frames and the reference's converted frames through the bit-exact
//! engine and report the **broadband level difference in dB per frame**. Tone
//! frames and voice frames are reported apart, because the voice population is
//! the control — the same measurement over frames the tone arm never touches
//! should read near zero, and if it does not, the number above is measuring
//! something else.
//!
//! Three levels are reported, and the middle one is the point:
//!
//! ```text
//!   ours            vs  reference-converted   <- the defect
//!   reference-converted vs reference-direct   <- the CEILING
//! ```
//!
//! The reference's own converter does not reproduce its own direct full-rate
//! encode either. Whatever distance it leaves is distance no parameter-domain
//! bridge is obliged to close, so the second row is what "fixed" can mean. It is
//! reported in dB and, field by field, in gain-index steps.
//!
//! Both directions and both operating points are scored, because a fix aimed at
//! the wrong one is wasted: full → half has its own tone path (the source has no
//! tone flag at all, so ours and the reference's may disagree about *which*
//! frames are tones), and the info-only rate shares the parameter maths with the
//! FEC-bearing one.
//!
//! The corpus is not redistributable and is gitignored; without it this prints
//! what is missing and exits 0.
//!
//! ```sh
//! cargo run --release -p blip25-conformance-roundtrip \
//!     --example tone_level_audible -- [tv-rc-dir] [--csv out.csv]
//! ```

use blip25_vocoder::fullrate::dequantize::{decode_gain, pitch_decode as full_pitch_decode};
use blip25_vocoder::fullrate::frame::decode_frame as decode_full;
use blip25_vocoder::fullrate::priority::deprioritize as deprioritize_full;
use blip25_vocoder::halfrate::dequantize::{classify_frame, FrameKind};
use blip25_vocoder::halfrate::frame::decode_frame as decode_half;
use blip25_vocoder::vocoder::{full_rate_fec_to_info_bytes, Rate, Transcoder, Vocoder};
use std::fs;
use std::path::{Path, PathBuf};

/// The three stems the corpus carries nested `-rc` conversion outputs for.
/// `dam` is speech and carries almost no tone frames; it is here as the control
/// population, not for its tone count.
const STEMS: [&str; 3] = ["dam", "alltone", "sine0_4k"];

/// A codebook-floor gain index. The full-rate gain quantizer's Annex E table is
/// monotone increasing, so index 0 is its quietest representable overall gain —
/// where a frame whose magnitude envelope is mostly zeros lands.
const GAIN_FLOOR_INDEX: u16 = 0;

/// dB per unit of the Annex E gain table, which is a base-2 logarithm.
const DB_PER_LOG2: f64 = 20.0 * core::f64::consts::LOG10_2;

/// Full-scale for a 16-bit sample, so levels read as dBFS.
const FULL_SCALE: f64 = 32768.0;

// --------------------------------------------------------------------- helpers

/// Unpack MSB-first packed bytes into one dibit per slot. `N` is twice the byte
/// count: 9 bytes -> 36 dibits (half rate), 18 bytes -> 72 dibits (full rate).
fn dibits<const N: usize>(bytes: &[u8]) -> [u8; N] {
    let mut out = [0u8; N];
    for (i, slot) in out.iter_mut().enumerate() {
        let hi = (bytes[(2 * i) / 8] >> (7 - ((2 * i) % 8))) & 1;
        let lo = (bytes[(2 * i + 1) / 8] >> (7 - ((2 * i + 1) % 8))) & 1;
        *slot = (hi << 1) | lo;
    }
    out
}

/// Which kind each frame of a half-rate bitstream is, by the wire's own §2.10.1
/// signature dispatch.
fn half_frame_kinds(wire: &[u8], frame_bytes: usize) -> Vec<FrameKind> {
    wire.chunks_exact(frame_bytes)
        .map(|f| classify_frame(&decode_half(&dibits::<36>(f)).info))
        .collect()
}

/// The full-rate quantized parameter array `b̂₀..b̂_{L+2}` for one frame, plus
/// the `L` it was read at. `None` when `b̂₀` is outside the voice range, which is
/// the erasure / repeat signal and carries no parameters to compare.
fn full_params(frame: &[u8]) -> Option<(Vec<u16>, u8)> {
    let u = decode_full(&dibits::<72>(frame)).info;
    let l = full_pitch_decode(((u[0] >> 4) & 0xFF) as u8)?.l;
    let b = deprioritize_full(&u, l);
    Some((b.to_vec(), l))
}

/// Broadband level of every frame of `wire`, decoded at `rate` through the
/// bit-exact engine, in dBFS.
///
/// The decoder is stateful and interpolates across frame boundaries, so this
/// decodes the stream in order rather than frame-in-isolation: the level of a
/// tone frame includes whatever the decoder was carrying into it, which is what
/// a listener hears.
fn levels_dbfs(rate: Rate, wire: &[u8]) -> Vec<f64> {
    let mut rx = Vocoder::new(rate);
    let mut out = Vec::new();
    for f in wire.chunks_exact(rate.fec_frame_bytes()) {
        // A frame the decoder rejects contributes no samples, so it reads as the
        // silence floor rather than being dropped and shifting the alignment.
        let pcm = rx.decode_bits(f).unwrap_or_default();
        let n = pcm.len().max(1) as f64;
        let energy: f64 = pcm.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        // The floor keeps a genuinely silent frame finite. It sits far below
        // anything the codec emits, so it never truncates a real level.
        out.push(10.0 * ((energy / n) / (FULL_SCALE * FULL_SCALE) + 1e-14).log10());
    }
    out
}

/// Convert `wire` along a chain of rates, one hop at a time. A frame a converter
/// rejects is replaced by that destination's erasure frame so the output stays
/// index-aligned with the reference's, and counted.
///
/// A chain rather than a single hop because the crate has no *direct* converter
/// for half rate to the info-only full rate: that pair is reached as
/// `half -> full(FEC) -> full(info-only)`, whose second leg is the same-codec
/// wire transform `cross_rate_compare` scores at 100%. Composing it is therefore
/// the honest way to ask whether the info-only operating point carries the same
/// parameter-domain fault, rather than declaring the question unanswerable.
fn our_conversion(chain: &[Rate], wire: &[u8]) -> (Vec<u8>, usize) {
    let mut cur = wire.to_vec();
    let mut rejected = 0usize;
    for pair in chain.windows(2) {
        let (from, to) = (pair[0], pair[1]);
        let mut tc = Transcoder::new(from, to).expect("chain leg is a supported direction");
        let erasure = to.erasure_frame();
        let mut out = Vec::new();
        for f in cur.chunks_exact(from.fec_frame_bytes()) {
            match tc.transcode(f) {
                Ok(d) => out.extend(d),
                Err(_) => {
                    rejected += 1;
                    out.extend(erasure.iter().copied());
                }
            }
        }
        cur = out;
    }
    (cur, rejected)
}

// ----------------------------------------------------------------------- stats

/// A signed dB population, summarised the way an audible defect wants reading:
/// the median says what a typical frame does, and the extreme says how bad the
/// worst one gets. Mean alone hides a bimodal population.
#[derive(Default)]
struct Db {
    v: Vec<f64>,
}

impl Db {
    fn push(&mut self, x: f64) {
        self.v.push(x);
    }
    fn n(&self) -> usize {
        self.v.len()
    }
    fn mean(&self) -> f64 {
        if self.v.is_empty() {
            return 0.0;
        }
        self.v.iter().sum::<f64>() / self.v.len() as f64
    }
    fn median(&self) -> f64 {
        if self.v.is_empty() {
            return 0.0;
        }
        let mut s = self.v.clone();
        s.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
        s[s.len() / 2]
    }
    /// The entry furthest from zero, signed — "worst" for a level error means
    /// largest magnitude in either direction, but the sign carries the meaning
    /// (negative = our output is quieter).
    fn worst(&self) -> f64 {
        self.v
            .iter()
            .copied()
            .fold(0.0f64, |acc, x| if x.abs() > acc.abs() { x } else { acc })
    }
    /// Frames quieter than `db` below their reference.
    fn quieter_than(&self, db: f64) -> usize {
        self.v.iter().filter(|&&x| x < -db).count()
    }
    /// Frames further than `db` from their reference in EITHER direction.
    fn off_by_more_than(&self, db: f64) -> usize {
        self.v.iter().filter(|&&x| x.abs() > db).count()
    }
    /// Median of |error| — a two-sided accuracy figure.
    fn median_abs(&self) -> f64 {
        if self.v.is_empty() {
            return 0.0;
        }
        let mut s: Vec<f64> = self.v.iter().map(|x| x.abs()).collect();
        s.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
        s[s.len() / 2]
    }
    fn line(&self, label: &str) -> String {
        if self.v.is_empty() {
            return format!("  {label:<34}      (no frames)");
        }
        format!(
            "  {label:<34} {:>7} frames   mean {:>8.2}  median {:>8.2}  worst {:>8.2}   \
             >6dB down {:>6}  >20dB down {:>6}   |med| {:>7.2}  |>6dB| {:>6}  |>20dB| {:>6}",
            self.n(),
            self.mean(),
            self.median(),
            self.worst(),
            self.quieter_than(6.0),
            self.quieter_than(20.0),
            self.median_abs(),
            self.off_by_more_than(6.0),
            self.off_by_more_than(20.0),
        )
    }
}

/// Per-field agreement between two full-rate bitstreams, split by frame class.
#[derive(Default)]
struct Fields {
    frames: usize,
    b0: usize,
    b1: usize,
    b2: usize,
    gain_dct: usize,
    hoc: usize,
    whole: usize,
    /// Signed `b̂₂` gain-index difference, and its dB equivalent through the
    /// Annex E table — a raw index delta is not linear in dB.
    b2_steps: Vec<i32>,
    b2_db: Vec<f64>,
    /// How often each side sits on the codebook floor.
    floor_a: usize,
    floor_b: usize,
    ceil_a: usize,
    ceil_b: usize,
}

impl Fields {
    fn push(&mut self, a: &[u8], b: &[u8]) {
        let (Some((pa, la)), Some((pb, lb))) = (full_params(a), full_params(b)) else {
            return;
        };
        self.frames += 1;
        if a == b {
            self.whole += 1;
        }
        if pa[0] != pb[0] {
            self.b0 += 1;
        }
        if pa[1] != pb[1] {
            self.b1 += 1;
        }
        if pa[2] != pb[2] {
            self.b2 += 1;
        }
        if pa[3..8] != pb[3..8] {
            self.gain_dct += 1;
        }
        // HOC runs b̂₈..b̂_{L+2}; compare only where both frames have parameters.
        let top = (usize::from(la.min(lb)) + 3).min(pa.len()).min(pb.len());
        if top > 8 && pa[8..top] != pb[8..top] {
            self.hoc += 1;
        }
        self.b2_steps.push(pa[2] as i32 - pb[2] as i32);
        self.b2_db
            .push(f64::from(decode_gain(pa[2] as u8) - decode_gain(pb[2] as u8)) * DB_PER_LOG2);
        if pa[2] == GAIN_FLOOR_INDEX {
            self.floor_a += 1;
        }
        if pb[2] == GAIN_FLOOR_INDEX {
            self.floor_b += 1;
        }
        if pa[2] >= 63 {
            self.ceil_a += 1;
        }
        if pb[2] >= 63 {
            self.ceil_b += 1;
        }
    }

    fn report(&self, label: &str, name_a: &str, name_b: &str) {
        if self.frames == 0 {
            println!("  {label}: no comparable frames");
            return;
        }
        let pc = |k: usize| 100.0 * k as f64 / self.frames as f64;
        println!("  {label} ({} frames, {name_a} vs {name_b}):", self.frames);
        println!(
            "      whole frame equal {:>6} ({:5.1}%)   b0 pitch differs {:>6} ({:5.1}%)   \
             b1 vuv differs {:>6} ({:5.1}%)",
            self.whole,
            pc(self.whole),
            self.b0,
            pc(self.b0),
            self.b1,
            pc(self.b1)
        );
        println!(
            "      b2 gain differs   {:>6} ({:5.1}%)   b3-b7 gain DCT   {:>6} ({:5.1}%)   \
             b8+ HOC        {:>6} ({:5.1}%)",
            self.b2,
            pc(self.b2),
            self.gain_dct,
            pc(self.gain_dct),
            self.hoc,
            pc(self.hoc)
        );
        let mean_steps =
            self.b2_steps.iter().map(|&x| f64::from(x)).sum::<f64>() / self.frames as f64;
        let mean_abs_steps = self
            .b2_steps
            .iter()
            .map(|&x| f64::from(x.abs()))
            .sum::<f64>()
            / self.frames as f64;
        let mean_db = self.b2_db.iter().sum::<f64>() / self.frames as f64;
        println!(
            "      b2: mean signed {mean_steps:+.2} steps, mean |delta| {mean_abs_steps:.2} \
             steps, mean signed {mean_db:+.2} dB;  at codebook floor: {name_a} {} / {name_b} {}; at CEILING(63): {} / {}",
            self.floor_a, self.floor_b, self.ceil_a, self.ceil_b
        );
    }
}

// ------------------------------------------------------------------------ hops

/// One conversion direction worth scoring. `chain` is how this crate reaches it;
/// a three-entry chain is a composition, not a direct converter.
struct Hop {
    src_dir: &'static str,
    dst_dir: &'static str,
    chain: &'static [Rate],
    note: &'static str,
}

const FULL: Rate = Rate::FullRate7200x4400;
const FULL_INFO: Rate = Rate::FullRate4400x4400;
const HALF: Rate = Rate::HalfRate3600x2450;

const HOPS: [Hop; 4] = [
    Hop {
        src_dir: "r33",
        dst_dir: "p25",
        chain: &[HALF, FULL],
        note: "half -> full, FEC-bearing: the direction the tone arm is in",
    },
    Hop {
        src_dir: "r33",
        dst_dir: "p25_nofec",
        chain: &[HALF, FULL, FULL_INFO],
        note: "half -> full, info-only: composed via the FEC-bearing rate",
    },
    Hop {
        src_dir: "p25",
        dst_dir: "r33",
        chain: &[FULL, HALF],
        note: "full -> half, FEC-bearing: the opposite tone path",
    },
    Hop {
        src_dir: "p25_nofec",
        dst_dir: "r33",
        chain: &[FULL_INFO, FULL, HALF],
        note: "full -> half, info-only: composed via the FEC-bearing rate",
    },
];

/// One scored (hop, stem) pair, kept for the CSV.
struct Row {
    hop: String,
    stem: String,
    frames: usize,
    tone_frames: usize,
    tone_mean_db: f64,
    tone_worst_db: f64,
    voice_mean_db: f64,
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut root = PathBuf::from("reference-material/Vectors/tv-rc");
    let mut csv: Option<PathBuf> = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--csv" => csv = args.next().map(PathBuf::from),
            other => root = PathBuf::from(other),
        }
    }
    if !root.join("cmprc.txt").exists() {
        println!(
            "SKIP: no reference rate-conversion corpus at {}.\n\
             It is not ours to redistribute; point this at a local copy:\n  \
             cargo run --release -p blip25-conformance-roundtrip \\\n    \
             --example tone_level_audible -- <tv-rc-dir>",
            root.display()
        );
        return;
    }

    let mut rows = Vec::new();
    for hop in &HOPS {
        println!("\n=== {} -> {}  ({})", hop.src_dir, hop.dst_dir, hop.note);
        let mut scored = 0usize;
        for stem in STEMS {
            if let Some(r) = score_hop(&root, hop, stem) {
                rows.push(r);
                scored += 1;
            }
        }
        if scored == 0 {
            println!(
                "  no oracle: the corpus ships no {}/{}/*.bit, though cmprc.txt names the hop.\n  \
                 This direction has no reference output here and cannot be scored.",
                hop.src_dir, hop.dst_dir
            );
        }
    }

    operating_point_identity(&root);
    ceiling(&root);
    dtmf(&root);

    if let Some(path) = csv {
        write_csv(&path, &rows);
        println!("\nwrote {}", path.display());
    }
}

/// Census plus level error for one hop and stem.
fn score_hop(root: &Path, hop: &Hop, stem: &str) -> Option<Row> {
    let src = fs::read(root.join(hop.src_dir).join(format!("{stem}.bit"))).ok()?;
    let want = fs::read(
        root.join(hop.src_dir)
            .join(hop.dst_dir)
            .join(format!("{stem}.bit")),
    )
    .ok()?;

    let src_rate = hop.chain[0];
    let dst_rate = *hop.chain.last().expect("chain is non-empty");
    let in_bytes = src_rate.fec_frame_bytes();
    let out_bytes = dst_rate.fec_frame_bytes();
    let frames = (src.len() / in_bytes).min(want.len() / out_bytes);
    if frames == 0 {
        return None;
    }
    let src = &src[..frames * in_bytes];
    let want = &want[..frames * out_bytes];

    let (got, rejected) = our_conversion(hop.chain, src);
    let got = &got[..frames * out_bytes];

    // Which frames are tones. When the source is half rate the wire says so
    // outright. When the destination is half rate the source (full rate) has no
    // tone signalling at all, so the reference's own output is the classifier —
    // and our output is classified too, because a disagreement about *which*
    // frames are tones is itself part of the defect's scope.
    let src_is_half = in_bytes == 9;
    let (kinds, ours_tone) = if src_is_half {
        (half_frame_kinds(src, in_bytes), None)
    } else {
        (
            half_frame_kinds(want, out_bytes),
            Some(half_frame_kinds(got, out_bytes)),
        )
    };
    let tone_frames = kinds.iter().filter(|k| **k == FrameKind::Tone).count();
    let voice_frames = kinds.iter().filter(|k| **k == FrameKind::Voice).count();
    let erasure_frames = frames - tone_frames - voice_frames;

    let ours = levels_dbfs(dst_rate, got);
    let theirs = levels_dbfs(dst_rate, want);

    // Voice frames are the control, but not all of them are clean: the decoder
    // interpolates across frame boundaries, so a voice frame next to a silenced
    // tone frame inherits some of the silence. Splitting the control by
    // adjacency separates "the tone arm leaks into its neighbours" from
    // "the voice path is independently wrong".
    let adjacent_to_tone = |i: usize| {
        (i > 0 && kinds[i - 1] == FrameKind::Tone)
            || (i + 1 < frames && kinds[i + 1] == FrameKind::Tone)
    };

    let mut tone = Db::default();
    let mut voice_near = Db::default();
    let mut voice_far = Db::default();
    let (mut tone_abs_ours, mut tone_abs_theirs) = (0.0f64, 0.0f64);
    for i in 0..frames {
        let d = ours[i] - theirs[i];
        match kinds[i] {
            FrameKind::Tone => {
                tone.push(d);
                tone_abs_ours += ours[i];
                tone_abs_theirs += theirs[i];
            }
            FrameKind::Voice if adjacent_to_tone(i) => voice_near.push(d),
            FrameKind::Voice => voice_far.push(d),
            FrameKind::Erasure => {}
        }
    }

    println!(
        "\n  {stem}: {frames} frames — tone {tone_frames} ({:.1}%), voice {voice_frames} \
         ({:.1}%), erasure/silence {erasure_frames} ({:.1}%){}",
        100.0 * tone_frames as f64 / frames as f64,
        100.0 * voice_frames as f64 / frames as f64,
        100.0 * erasure_frames as f64 / frames as f64,
        if rejected > 0 {
            format!("; {rejected} frame(s) our converter rejected")
        } else {
            String::new()
        }
    );
    if let Some(ours_kinds) = &ours_tone {
        let mine = ours_kinds.iter().filter(|k| **k == FrameKind::Tone).count();
        let agree = kinds
            .iter()
            .zip(ours_kinds)
            .filter(|(a, b)| **a == FrameKind::Tone && **b == FrameKind::Tone)
            .count();
        println!(
            "    tone-frame detection: reference emits {tone_frames}, we emit {mine}, \
             both agree on {agree}"
        );
    }
    println!("{}", tone.line("tone frames, ours - reference"));
    println!("{}", voice_near.line("voice control, next to a tone"));
    println!("{}", voice_far.line("voice control, isolated"));
    if tone.n() > 0 {
        println!(
            "    absolute mean level on tone frames: ours {:.2} dBFS, reference {:.2} dBFS",
            tone_abs_ours / tone.n() as f64,
            tone_abs_theirs / tone.n() as f64
        );
    }

    Some(Row {
        hop: format!("{}->{}", hop.src_dir, hop.dst_dir),
        stem: stem.to_string(),
        frames,
        tone_frames,
        tone_mean_db: tone.mean(),
        tone_worst_db: tone.worst(),
        voice_mean_db: voice_far.mean(),
    })
}

/// Are the FEC-bearing and info-only full rates the same operating point?
///
/// The level figures for `r33 -> p25` and `r33 -> p25_nofec` come out identical,
/// and an identical number is exactly what a measurement bug looks like. So this
/// checks the claim behind it directly: strip the channel code from the
/// reference's `r33/p25` output and compare it against the reference's
/// `r33/p25_nofec` output byte for byte. If they agree, the two rates carry the
/// same 88 info bits, the defect is one defect rather than two, and a fix scoped
/// to the parameter path covers both.
fn operating_point_identity(root: &Path) {
    println!(
        "\n=== SCOPE: is the info-only full rate the same operating point as the FEC-bearing one?"
    );
    for stem in STEMS {
        let Ok(fec) = fs::read(root.join("r33").join("p25").join(format!("{stem}.bit"))) else {
            continue;
        };
        let Ok(info) = fs::read(
            root.join("r33")
                .join("p25_nofec")
                .join(format!("{stem}.bit")),
        ) else {
            continue;
        };
        let frames = (fec.len() / 18).min(info.len() / 11);
        let mut equal = 0usize;
        for i in 0..frames {
            let f: &[u8; 18] = fec[i * 18..i * 18 + 18].try_into().expect("18 bytes");
            if full_rate_fec_to_info_bytes(f) == info[i * 11..i * 11 + 11] {
                equal += 1;
            }
        }
        println!(
            "  {stem:<9} reference r33/p25 with FEC stripped == reference r33/p25_nofec on \
             {equal} / {frames} frames ({:.1}%)",
            100.0 * equal as f64 / frames.max(1) as f64
        );
    }
}

/// The ceiling: how far the reference's own converted output sits from the
/// reference's own *direct* full-rate encode of the same audio.
///
/// This is the honest bound. A parameter-domain bridge starts from parameters
/// the half-rate quantizer already threw information away in, and the reference
/// itself does not land on its direct encode — so the distance below is distance
/// no fix is obliged to close, and the distance in the section above is the part
/// that is actually ours.
fn ceiling(root: &Path) {
    println!(
        "\n=== CEILING: reference-converted (r33/p25) vs reference-direct (p25) full-rate encode"
    );
    for stem in STEMS {
        let Ok(src) = fs::read(root.join("r33").join(format!("{stem}.bit"))) else {
            continue;
        };
        let Ok(conv) = fs::read(root.join("r33").join("p25").join(format!("{stem}.bit"))) else {
            continue;
        };
        let Ok(direct) = fs::read(root.join("p25").join(format!("{stem}.bit"))) else {
            continue;
        };
        let frames = (src.len() / 9).min(conv.len() / 18).min(direct.len() / 18);
        if frames == 0 {
            continue;
        }
        let src = &src[..frames * 9];
        let conv = &conv[..frames * 18];
        let direct = &direct[..frames * 18];
        let (ours, _) = our_conversion(&[HALF, FULL], src);
        let ours = &ours[..frames * 18];

        let kinds = half_frame_kinds(src, 9);
        let lv_conv = levels_dbfs(FULL, conv);
        let lv_direct = levels_dbfs(FULL, direct);
        let lv_ours = levels_dbfs(FULL, ours);

        let (mut ceil_tone, mut ceil_voice) = (Db::default(), Db::default());
        let (mut gap_tone, mut gap_voice) = (Db::default(), Db::default());
        let mut f_ceil_tone = Fields::default();
        let mut f_ceil_voice = Fields::default();
        let mut f_ours_tone = Fields::default();
        for i in 0..frames {
            let (c, d, o) = (
                &conv[i * 18..i * 18 + 18],
                &direct[i * 18..i * 18 + 18],
                &ours[i * 18..i * 18 + 18],
            );
            match kinds[i] {
                FrameKind::Tone => {
                    ceil_tone.push(lv_conv[i] - lv_direct[i]);
                    gap_tone.push(lv_ours[i] - lv_direct[i]);
                    f_ceil_tone.push(c, d);
                    f_ours_tone.push(o, c);
                }
                FrameKind::Voice => {
                    ceil_voice.push(lv_conv[i] - lv_direct[i]);
                    gap_voice.push(lv_ours[i] - lv_direct[i]);
                    f_ceil_voice.push(c, d);
                }
                FrameKind::Erasure => {}
            }
        }

        println!("\n  {stem}: {frames} frames");
        println!("{}", ceil_tone.line("CEILING tone: ref-conv - ref-direct"));
        println!("{}", gap_tone.line("ours tone:    ours     - ref-direct"));
        println!("{}", ceil_voice.line("CEILING voice: ref-conv - direct"));
        println!("{}", gap_voice.line("ours voice:    ours     - direct"));
        f_ceil_tone.report("CEILING fields, tone", "ref-conv", "ref-direct");
        f_ceil_voice.report("CEILING fields, voice", "ref-conv", "ref-direct");
        f_ours_tone.report("our fields, tone", "ours", "ref-conv");
        splice_ceiling(&kinds, conv, direct, ours);
    }
}

/// What a field-splicing fix can reach on tone frames, if it were implemented
/// perfectly.
///
/// The candidate fixes on the table all say "keep some fields from the existing
/// tone bridge and take the rest from a re-analysis of the synthesised tone".
/// A re-analysis, done perfectly, produces the reference's own *direct* full-rate
/// encode — the corpus ships it as `p25/<stem>.bit`. So each policy's ceiling is
/// computable now, before anyone writes it: splice the named fields from the
/// named source and count agreement with the reference's converted output.
///
/// This is a ceiling, not a forecast. It assumes the re-analysis leg is exact,
/// which no implementation will be.
fn splice_ceiling(kinds: &[FrameKind], conv: &[u8], direct: &[u8], ours: &[u8]) {
    // (label, take b̂₀/b̂₁ from the bridge?) — the rest always comes from the
    // re-analysis. `false` is "everything from the re-analysis".
    let policies: [(&str, bool, bool); 3] = [
        ("all fields from re-analysis", false, false),
        ("b0+b1 from bridge, rest re-analysis", true, true),
        ("b0 from bridge, b1+rest re-analysis", true, false),
    ];
    for (label, bridge_b0, bridge_b1) in policies {
        let (mut hit, mut n, mut l_clash) = (0usize, 0usize, 0usize);
        for (i, kind) in kinds.iter().enumerate() {
            if *kind != FrameKind::Tone {
                continue;
            }
            let (Some((pc, lc)), Some((pd, ld)), Some((po, lo))) = (
                full_params(&conv[i * 18..i * 18 + 18]),
                full_params(&direct[i * 18..i * 18 + 18]),
                full_params(&ours[i * 18..i * 18 + 18]),
            ) else {
                continue;
            };
            n += 1;
            // A spliced frame only exists if the two donors agree on L; b̂₀
            // determines L, and the parameter array's length depends on it.
            let l_src = if bridge_b0 { lo } else { ld };
            if l_src != ld {
                l_clash += 1;
                continue;
            }
            let b0 = if bridge_b0 { po[0] } else { pd[0] };
            let b1 = if bridge_b1 { po[1] } else { pd[1] };
            let top = (usize::from(lc.min(ld)) + 3).min(pc.len()).min(pd.len());
            if l_src == lc && b0 == pc[0] && b1 == pc[1] && pd[2..top] == pc[2..top] {
                hit += 1;
            }
        }
        if n == 0 {
            continue;
        }
        println!(
            "      ceiling, {label:<36} {hit:>5} / {n} tone frames whole-frame exact \
             ({:5.1}%){}",
            100.0 * hit as f64 / n as f64,
            if l_clash > 0 {
                format!("  [{l_clash} frames the two donors disagree on L]")
            } else {
                String::new()
            }
        );
    }
}

/// The claim, on the signal the claim is about: DTMF.
///
/// The corpus ships no nested `-rc` output for its DTMF stems, so the
/// reference's *converter* cannot be the comparison here. Its direct full-rate
/// encode can: the ceiling section above measures the reference's converted tone
/// frames as sitting within 0.5 dB of its own direct encode, so on tone frames
/// the direct encode is a sound level reference even though it is not a
/// bit-exactness oracle.
///
/// This matters because `alltone` and `sine0_4k` are synthetic sweeps. If
/// "DTMF is inaudible after conversion" is going to be said out loud, it should
/// be said about DTMF.
fn dtmf(root: &Path) {
    println!("\n=== DTMF: our half -> full conversion vs the reference's direct full-rate encode");
    println!("  (level reference, not a bit oracle — the corpus ships no -rc output for these)");
    let Ok(dir) = fs::read_dir(root.join("r33")) else {
        return;
    };
    let mut stems: Vec<String> = dir
        .filter_map(|e| e.ok())
        .filter_map(|e| e.file_name().to_str().map(str::to_string))
        .filter_map(|n| n.strip_suffix(".bit").map(str::to_string))
        .filter(|n| n.starts_with("dtmf"))
        .collect();
    stems.sort();

    let mut all = Db::default();
    let (mut tone_total, mut frame_total) = (0usize, 0usize);
    for stem in &stems {
        let Ok(src) = fs::read(root.join("r33").join(format!("{stem}.bit"))) else {
            continue;
        };
        let Ok(direct) = fs::read(root.join("p25").join(format!("{stem}.bit"))) else {
            continue;
        };
        let frames = (src.len() / 9).min(direct.len() / 18);
        if frames == 0 {
            continue;
        }
        let src = &src[..frames * 9];
        let direct = &direct[..frames * 18];
        let (ours, _) = our_conversion(&[HALF, FULL], src);
        let ours = &ours[..frames * 18];

        let kinds = half_frame_kinds(src, 9);
        let lv_ours = levels_dbfs(FULL, ours);
        let lv_direct = levels_dbfs(FULL, direct);
        let mut tone = Db::default();
        for i in 0..frames {
            if kinds[i] == FrameKind::Tone {
                tone.push(lv_ours[i] - lv_direct[i]);
                all.push(lv_ours[i] - lv_direct[i]);
            }
        }
        tone_total += tone.n();
        frame_total += frames;
        println!(
            "  {stem:<10} {frames:>5} frames, {:>5} tone ({:5.1}%)   tone level ours - direct: \
             mean {:>8.2}  median {:>8.2}  worst {:>8.2} dB",
            tone.n(),
            100.0 * tone.n() as f64 / frames as f64,
            tone.mean(),
            tone.median(),
            tone.worst()
        );
    }
    if all.n() > 0 {
        println!(
            "\n  ALL DTMF: {tone_total} tone frames of {frame_total} across {} stems",
            stems.len()
        );
        println!("{}", all.line("tone level, ours - ref-direct"));
    }
}

fn write_csv(path: &Path, rows: &[Row]) {
    let mut s =
        String::from("hop,stem,frames,tone_frames,tone_mean_db,tone_worst_db,voice_mean_db\n");
    for r in rows {
        s.push_str(&format!(
            "{},{},{},{},{:.3},{:.3},{:.3}\n",
            r.hop,
            r.stem,
            r.frames,
            r.tone_frames,
            r.tone_mean_db,
            r.tone_worst_db,
            r.voice_mean_db
        ));
    }
    fs::write(path, s).expect("write csv");
}
