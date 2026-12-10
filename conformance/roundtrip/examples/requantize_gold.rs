//! Requantize the reference's own native bitstreams — is each quantizer an
//! identity on its own reconstruction points?
//!
//! Every scoreboard this crate has for the quantizers measures them *through*
//! something else: `cross_rate_compare` puts a whole parameter mapping between
//! the two codecs, `transcode_quality_gate` puts a synthesis filter after them.
//! Neither can say whether a residual disagreement lives in the mapping or in
//! the quantizer. This example removes the mapping entirely.
//!
//! For each native stream in `tv-rc/p25/*.bit` (full-rate IMBE) and
//! `tv-rc/r33/*.bit` (half-rate AMBE+2) it runs, per frame:
//!
//! ```text
//!   gold frame bits
//!     → wire decode (FEC) → û
//!     → dequantize with the decoder state the wire decoder would hold  → MbeParams
//!     → quantize those very parameters again
//!     → compare the emitted index vector, field by field, with the gold û
//! ```
//!
//! No rate conversion appears anywhere in that loop. The identity should hold:
//! the parameters handed to the quantizer are the reference decoder's own
//! reconstruction points, which are by construction the centroids the
//! reference's own codebook search would return. Re-encoding a centroid must
//! give back its index. Floating-point boundary cases are expected to show up
//! as isolated ±1 in a single field; anything with a *structured* deficit — a
//! consistent sign, or a rate far above the boundary-case floor — is a
//! quantizer defect that caps both conversion directions independently of any
//! parameter mapping.
//!
//! Two state disciplines are reported, because they answer different questions:
//!
//! - **isolated** (the headline): before decoding frame *i* the decoder state is
//!   snapshotted, and the requantization of frame *i* runs on that snapshot.
//!   Every frame is then scored against the exact predictor state the reference
//!   encoder held when it chose those indices, and a mismatch on frame *i*
//!   cannot poison frame *i+1*. This is the quantizer identity proper.
//! - **free-running**: a single second state is advanced by the requantizer's
//!   own output across the whole file, as a converter would drive it. This
//!   folds in state divergence, so it is an upper bound, not a diagnosis.
//!
//! ## What this cannot see
//!
//! A **symmetric** defect is invisible here. If a table value, a scale factor,
//! or a codebook entry is wrong but the *same* wrong value is used on both the
//! decode and the encode side, the reconstruction point moves and the codebook
//! search moves with it — the index comes back correct and this example reads
//! 100%. That is the self-consistency blind spot: a round trip through a shared
//! table proves the two halves agree with each other, never that either agrees
//! with the reference. A clean result here therefore exonerates the quantizers
//! only against *asymmetric* defects (a search rule, a rounding direction, a
//! prediction sign, a gain scaling applied on one side only), and the null must
//! not be read more broadly than that.
//!
//! The tone, silence and erasure frame kinds are excluded from the half-rate
//! score and counted separately: a tone frame's bits are not a quantizer's
//! output at all, a silence frame's `b̂₀` and voicing are fixed by BABA-A §13.1
//! rather than quantized, and an erasure carries no parameters.
//!
//! The corpus is not redistributable. `--vectors <dir>` or `BLIP25_VECTORS`
//! names the directory that contains `tv-rc/`; the default is
//! `reference-material/Vectors` in the repository.
//!
//! ```sh
//! cargo run --release -p blip25-conformance-roundtrip \
//!     --example requantize_gold -- [--vectors <dir>] [--limit N]
//! ```

use blip25_conformance_roundtrip::corpus::{corpus_not_found, vectors_root, Args};
use blip25_conformance_roundtrip::dibits::unpack as unpack_dibits;
use blip25_vocoder::fullrate::dequantize::{
    dequantize as full_dequantize, quantize as full_quantize, DecoderState as FullState,
};
use blip25_vocoder::fullrate::frame::decode_frame as decode_full;
use blip25_vocoder::fullrate::priority::deprioritize as deprioritize_full;
use blip25_vocoder::halfrate::dequantize::{
    classify_frame, decode_to_params as half_decode_to_params, expand_vuv as half_expand_vuv,
    is_silence_frame, quantize as half_quantize, Decoded, DecoderState as HalfState, FrameKind,
};
use blip25_vocoder::halfrate::frame::{
    decode_frame as decode_half, AMBE_BLOCK_LENGTHS, AMBE_HOC_B5, AMBE_HOC_B6, AMBE_HOC_B7,
    AMBE_HOC_B8, DIBITS_PER_FRAME,
};
use blip25_vocoder::halfrate::priority::deprioritize as deprioritize_half;
use std::fs;
use std::path::{Path, PathBuf};

/// Signed-difference buckets: `got - gold`, clamped into coarse bins so a
/// structured bias shows as an asymmetric shape rather than a long tail.
const BUCKETS: [&str; 7] = ["<=-9", "-8..-2", "-1", "0", "+1", "+2..+8", ">=+9"];

fn bucket_of(d: i32) -> usize {
    match d {
        i32::MIN..=-9 => 0,
        -8..=-2 => 1,
        -1 => 2,
        0 => 3,
        1 => 4,
        2..=8 => 5,
        _ => 6,
    }
}

/// One scored field: how often it differed, and the shape of the difference.
#[derive(Clone, Default)]
struct Field {
    name: &'static str,
    differ: usize,
    hist: [usize; 7],
    /// Largest `|got - gold|` seen, for scale.
    worst: i32,
}

impl Field {
    fn new(name: &'static str) -> Self {
        Self {
            name,
            ..Default::default()
        }
    }

    fn observe(&mut self, got: u16, gold: u16) {
        let d = i32::from(got) - i32::from(gold);
        self.hist[bucket_of(d)] += 1;
        if d != 0 {
            self.differ += 1;
            self.worst = self.worst.max(d.abs());
        }
    }
}

/// Accumulated score for one rate under one state discipline.
struct Score {
    label: String,
    files: usize,
    frames: usize,
    /// Frames whose whole index vector matched.
    frames_exact: usize,
    fields: Vec<Field>,
    /// Frames the gold stream signalled as something other than voice.
    tone: usize,
    silence: usize,
    erasure: usize,
    /// Frames our own decoder refused, which cannot be scored either way.
    undecodable: usize,
    /// Frames our own quantizer refused on parameters it had just decoded.
    unquantizable: usize,
    /// Half-rate only: frames where the emitted `b̂₁` expands to a *different*
    /// per-harmonic voicing pattern than the gold `b̂₁` does. See
    /// [`HALF_VUV_NOTE`] — the index identity is unreachable for `b̂₁`, so this
    /// reconstruction-level count is the meaningful voicing score.
    vuv_recon_differ: Option<usize>,
    /// Half-rate only: frames where the emitted `b̂₅..b̂₈` reconstruct
    /// *different* `C̃_{i,k}` coefficients than the gold indices do, counted
    /// over only the `k` each block actually carries. See [`HALF_HOC_NOTE`].
    hoc_recon_differ: Option<usize>,
}

impl Score {
    fn new(label: &str, names: &[&'static str], track_vuv_recon: bool) -> Self {
        Self {
            label: label.to_string(),
            files: 0,
            frames: 0,
            frames_exact: 0,
            fields: names.iter().map(|n| Field::new(n)).collect(),
            tone: 0,
            silence: 0,
            erasure: 0,
            undecodable: 0,
            unquantizable: 0,
            vuv_recon_differ: track_vuv_recon.then_some(0),
            hoc_recon_differ: track_vuv_recon.then_some(0),
        }
    }

    /// Score one frame from a pair of equal-length index vectors.
    fn observe_frame(&mut self, got: &[u16], gold: &[u16]) {
        self.frames += 1;
        let mut exact = true;
        for (k, f) in self.fields.iter_mut().enumerate() {
            f.observe(got[k], gold[k]);
            if got[k] != gold[k] {
                exact = false;
            }
        }
        if exact {
            self.frames_exact += 1;
        }
    }

    fn report(&self) {
        if self.frames == 0 {
            println!("\n{}: no scoreable frames", self.label);
            return;
        }
        let pct = |n: usize| 100.0 * n as f64 / self.frames as f64;
        println!(
            "\n{} — {} file(s), {} voice frame(s); whole-vector exact {} ({:.1}%)",
            self.label,
            self.files,
            self.frames,
            self.frames_exact,
            pct(self.frames_exact),
        );
        if self.tone + self.silence + self.erasure + self.undecodable + self.unquantizable > 0 {
            println!(
                "    excluded: {} tone, {} silence, {} erasure, {} undecodable, {} unquantizable",
                self.tone, self.silence, self.erasure, self.undecodable, self.unquantizable
            );
        }
        print!("    {:<10} {:>8} {:>7}  ", "field", "differ", "rate");
        for b in BUCKETS {
            print!("{b:>8}");
        }
        println!("{:>7}", "worst");
        for f in &self.fields {
            print!(
                "    {:<10} {:>8} {:>6.2}%  ",
                f.name,
                f.differ,
                pct(f.differ)
            );
            for h in f.hist {
                print!("{h:>8}");
            }
            println!("{:>7}", f.worst);
        }
        if let Some(n) = self.vuv_recon_differ {
            println!(
                "    b1 voicing at the *reconstruction* level: {} / {} frames ({:.2}%) expand to a\n    \
                 different per-harmonic pattern.  {}",
                n,
                self.frames,
                pct(n),
                HALF_VUV_NOTE
            );
        }
        if let Some(n) = self.hoc_recon_differ {
            println!(
                "    b5..b8 HOC at the *reconstruction* level: {} / {} frames ({:.2}%) reconstruct\n    \
                 different C-tilde coefficients.  {}",
                n,
                self.frames,
                pct(n),
                HALF_HOC_NOTE
            );
        }
    }
}

/// Why the residual half-rate HOC index differences are not a defect either.
///
/// A block of length `J̃_i` carries only `min(J̃_i, 6) − 2` HOC coefficients, so
/// the decoder reads only that many entries of the Annex R row it selects. Rows
/// that agree on their leading `dim` entries are therefore indistinguishable
/// after decode, and the encoder's first-min-wins search returns the lowest
/// member of that class. Like `b̂₁`, the surplus index bits are simply not
/// present in `MbeParams`.
const HALF_HOC_NOTE: &str = "0% here means every residual index difference above \
                             is a decoder-invisible tie.";

/// Why the half-rate `b̂₁` index column is not an identity target.
///
/// `AMBE_VUV_CODEBOOK` — the 8-band boolean form the decoder expands — is not
/// injective over the 32 indices: rows 16..=31 are *all* the all-unvoiced
/// pattern, rows 0/1/3 are all-voiced, and rows 10/13/15 coincide. A decoded
/// frame therefore carries strictly less information than the index that
/// produced it, and the encoder's first-min-wins search returns the lowest
/// member of the tie class. That is why every `b̂₁` difference below is
/// negative: it is the tie-break, not a search defect, and it is not
/// recoverable from `MbeParams`, whose voicing is one bool per harmonic.
const HALF_VUV_NOTE: &str = "0% here means the voicing round trip is lossless \
                             despite the index disagreement.";

/// Full-rate index-vector field names. `b̂₈..b̂_{L+1}` are the per-block HOC
/// words, whose count depends on L; they are aggregated into one column so the
/// table has a fixed shape across frames, with `hoc worst` carrying the largest
/// single-word disagreement.
const FULL_FIELDS: [&str; 10] = [
    "b0 pitch",
    "b1 vuv",
    "b2 gain",
    "b3 gain",
    "b4 gain",
    "b5 gain",
    "b6 gain",
    "b7 gain",
    "hoc (any)",
    "b_L+2 sync",
];

/// Half-rate `b̂₀..b̂₈`, the same names `cross_rate_compare` prints.
const HALF_FIELDS: [&str; 9] = [
    "b0 pitch", "b1 vuv", "b2 gain", "b3 prba", "b4 prba", "b5 hoc", "b6 hoc", "b7 hoc", "b8 hoc",
];

/// Collapse a full-rate `b̂` vector into the fixed-width row the table scores:
/// the eight named words, one HOC slot, and the sync bit.
///
/// The HOC slot is filled by the caller with a *witness* — the single
/// `b̂₈..b̂_{L+1}` index whose disagreement is largest in this frame — so the
/// signed histogram shows the worst HOC disagreement rather than an arbitrary
/// one. The count of frames with any HOC disagreement is what the `differ`
/// column then reports.
fn full_row(b: &[u16; 59], l: u8) -> [u16; 10] {
    let mut row = [0u16; 10];
    row[..8].copy_from_slice(&b[..8]);
    row[9] = b[(l + 2) as usize];
    row
}

/// Score one full-rate file. Returns nothing; folds into `iso` and `free`.
fn score_full_file(path: &Path, iso: &mut Score, free: &mut Score) {
    let Ok(bytes) = fs::read(path) else { return };
    const N: usize = 18; // FullRate7200x4400 wire frame
    let frames = bytes.len() / N;
    if frames == 0 {
        return;
    }
    iso.files += 1;
    free.files += 1;

    let mut dec = FullState::new();
    let mut free_enc = FullState::new();

    for i in 0..frames {
        let dibits = unpack_dibits::<72>(&bytes[i * N..(i + 1) * N]);
        let frame = decode_full(&dibits);
        // Snapshot before the decode advances it: this is the predictor state
        // the reference encoder held when it chose this frame's indices.
        let snapshot = dec.clone();
        let Ok(params) = full_dequantize(&frame.info, &mut dec) else {
            iso.erasure += 1;
            free.erasure += 1;
            continue;
        };
        let l = params.harmonic_count();
        let gold = deprioritize_full(&frame.info, l);

        for (score, state) in [
            (&mut *iso, &mut snapshot.clone()),
            (&mut *free, &mut free_enc),
        ] {
            let Ok(got) = full_quantize(&params, state) else {
                score.unquantizable += 1;
                continue;
            };
            let mut got_row = full_row(&got, l);
            let mut gold_row = full_row(&gold, l);
            // HOC witness: the largest-magnitude disagreement among
            // b̂₈..b̂_{L+1}, or an agreeing pair when there is none.
            let (mut wi, mut wd) = (8usize, 0i32);
            for k in 8..=(l + 1) as usize {
                let d = (i32::from(got[k]) - i32::from(gold[k])).abs();
                if d > wd {
                    wd = d;
                    wi = k;
                }
            }
            got_row[8] = got[wi];
            gold_row[8] = gold[wi];
            score.observe_frame(&got_row, &gold_row);
        }
    }
}

/// Score one half-rate file.
fn score_half_file(path: &Path, iso: &mut Score, free: &mut Score) {
    let Ok(bytes) = fs::read(path) else { return };
    const N: usize = 9; // HalfRate3600x2450 wire frame
    let frames = bytes.len() / N;
    if frames == 0 {
        return;
    }
    iso.files += 1;
    free.files += 1;

    let mut dec = HalfState::new();
    let mut free_enc = HalfState::new();

    for i in 0..frames {
        let dibits = unpack_dibits::<DIBITS_PER_FRAME>(&bytes[i * N..(i + 1) * N]);
        let frame = decode_half(&dibits);
        match classify_frame(&frame.info) {
            FrameKind::Voice if is_silence_frame(&frame.info) => {
                iso.silence += 1;
                free.silence += 1;
                // Silence reads the decoder state without advancing it
                // (§13.4.1); decoding it here changes nothing.
                let _ = half_decode_to_params(&frame.info, &mut dec);
                continue;
            }
            FrameKind::Voice => {}
            FrameKind::Tone => {
                iso.tone += 1;
                free.tone += 1;
                // A tone frame still advances the source decoder's state the
                // way the wire decoder would, so keep the stream in step.
                let _ = half_decode_to_params(&frame.info, &mut dec);
                continue;
            }
            FrameKind::Erasure => {
                iso.erasure += 1;
                free.erasure += 1;
                let _ = half_decode_to_params(&frame.info, &mut dec);
                continue;
            }
        }
        let snapshot = dec.clone();
        let params = match half_decode_to_params(&frame.info, &mut dec) {
            Ok(Decoded::Voice(p)) => p,
            _ => {
                iso.undecodable += 1;
                free.undecodable += 1;
                continue;
            }
        };
        let gold = deprioritize_half(&frame.info);

        for (score, state) in [
            (&mut *iso, &mut snapshot.clone()),
            (&mut *free, &mut free_enc),
        ] {
            let Ok(u) = half_quantize(&params, state) else {
                score.unquantizable += 1;
                continue;
            };
            let got = deprioritize_half(&u);
            score.observe_frame(&got, &gold);
            let l = params.harmonic_count();
            if let Some(n) = score.vuv_recon_differ.as_mut() {
                let w = params.omega_0();
                let a = half_expand_vuv(got[1] as u8, w, l);
                let b = half_expand_vuv(gold[1] as u8, w, l);
                if a[..l as usize] != b[..l as usize] {
                    *n += 1;
                }
            }
            if let Some(n) = score.hoc_recon_differ.as_mut() {
                if hoc_reconstruction_differs(&got, &gold, l) {
                    *n += 1;
                }
            }
        }
    }
}

/// Whether two half-rate `b̂` vectors select Annex R rows that differ over the
/// coefficients the blocks actually carry — i.e. whether the index difference is
/// visible to the decoder at all.
fn hoc_reconstruction_differs(got: &[u16; 9], gold: &[u16; 9], l: u8) -> bool {
    let blocks = AMBE_BLOCK_LENGTHS[(l - 9) as usize];
    let books: [&[[f32; 4]]; 4] = [&AMBE_HOC_B5, &AMBE_HOC_B6, &AMBE_HOC_B7, &AMBE_HOC_B8];
    for i in 0..4 {
        let j_i = blocks[i] as usize;
        if j_i < 3 {
            continue; // no HOCs in this block; the index is forced to 0
        }
        let dim = j_i.min(6) - 2;
        let a = &books[i][got[5 + i] as usize];
        let b = &books[i][gold[5 + i] as usize];
        if a[..dim] != b[..dim] {
            return true;
        }
    }
    false
}

fn bit_files(dir: &Path) -> Vec<PathBuf> {
    let Ok(rd) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out: Vec<PathBuf> = rd
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "bit"))
        .collect();
    out.sort();
    out
}

fn main() {
    let mut args = Args::from_env();
    let vectors = vectors_root(&mut args);
    let limit = args.parsed("--limit").unwrap_or(usize::MAX);
    args.finish();

    // Accept either the vector root or the `tv-rc` directory itself.
    let root = if vectors.join("tv-rc").is_dir() {
        vectors.join("tv-rc")
    } else {
        vectors
    };
    let full_dir = root.join("p25");
    let half_dir = root.join("r33");
    let full_files = bit_files(&full_dir);
    let half_files = bit_files(&half_dir);
    if full_files.is_empty() && half_files.is_empty() {
        corpus_not_found(&full_dir.join("*.bit"));
    }

    println!(
        "requantize identity over the reference's own streams: {} full-rate + {} half-rate file(s)\n\
         a quantizer that returns its own reconstruction points' indices reads 100% exact;\n\
         a symmetric (both-sides) table defect cancels here and is NOT covered — see the module docs.",
        full_files.len().min(limit),
        half_files.len().min(limit),
    );

    let mut full_iso = Score::new(
        "FULL RATE (IMBE, p25/*.bit) — isolated state",
        &FULL_FIELDS,
        false,
    );
    let mut full_free = Score::new(
        "FULL RATE (IMBE, p25/*.bit) — free-running",
        &FULL_FIELDS,
        false,
    );
    for p in full_files.iter().take(limit) {
        score_full_file(p, &mut full_iso, &mut full_free);
    }

    let mut half_iso = Score::new(
        "HALF RATE (AMBE+2, r33/*.bit) — isolated state",
        &HALF_FIELDS,
        true,
    );
    let mut half_free = Score::new(
        "HALF RATE (AMBE+2, r33/*.bit) — free-running",
        &HALF_FIELDS,
        true,
    );
    for p in half_files.iter().take(limit) {
        score_half_file(p, &mut half_iso, &mut half_free);
    }

    full_iso.report();
    full_free.report();
    half_iso.report();
    half_free.report();
}
