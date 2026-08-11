//! Cross-rate conformance scoreboard — how close is rate conversion to the
//! reference's own transcoder?
//!
//! The reference vector corpus contains a rate-conversion set that is easy to
//! miss: `tv-rc/<src>/<dst>/<stem>.bit` holds the reference's output for
//! decoding a `<src>` bitstream and re-encoding it at `<dst>`. The commands
//! that produced them are the `-rc -rd <in> -re <out>` lines near the end of
//! `tv-rc/cmprc.txt`:
//!
//! ```text
//! -c RC -q -rc -rd 33 -re 0x0558 0x086b 0x1030 0x0000 0x0000 0x0190 \
//!     ./r33/dam.bit -cmp ./r33/p25/dam.bit
//! ```
//!
//! That is the oracle for [`blip25_vocoder::rate_conversion`], and this example is
//! the scoreboard against it. It lives next to the conformance it measures:
//! without a runnable scoreboard, a known-incomplete area reads as finished.
//!
//! The same-codec FEC ↔ no-FEC hop (`p25` ↔ `p25_nofec`) is not parameter
//! conversion at all: it only adds or strips the channel code around unchanged
//! parameter bits, so it is exact by construction and should read 100%. It is
//! included precisely because a drop there means something broke in the wire
//! layer, not in the conversion maths.
//!
//! The corpus is not redistributable and is gitignored; without it this prints
//! what is missing and exits 0.
//!
//! ```sh
//! cargo run --release -p blip25-conformance-roundtrip \
//!     --example cross_rate_compare -- [tv-rc-dir] [--csv out.csv]
//! ```

use blip25_vocoder::halfrate::fields_from_fec;
use blip25_vocoder::vocoder::{Rate, Transcoder};
use std::fs;
use std::path::{Path, PathBuf};

/// A `-rd` / `-re` rate spec as it appears in `cmprc.txt`, and the [`Rate`] it
/// denotes. Bare numbers are the reference's rate-table index; the six-word
/// hex vectors are its rate-control form. Anything not listed here is a rate
/// this crate does not implement, and its lines are skipped.
/// Corpus rate index 34 is deliberately absent: its files are in the reference
/// chip's column-interleaved serialization, whereas `HalfRate2450x2450` is
/// natural / AMBE_d order — the layout P25 encrypts. Comparing against
/// `r34/*.bit` would report a permutation difference as a conversion
/// regression.
const SPECS: [(&str, Rate); 3] = [
    ("33", Rate::HalfRate3600x2450),
    (
        "0x0558 0x086b 0x1030 0x0000 0x0000 0x0190",
        Rate::FullRate7200x4400,
    ),
    (
        "0x0558 0x086b 0x0000 0x0000 0x0000 0x0158",
        Rate::FullRate4400x4400,
    ),
];

fn spec_to_rate(spec: &str) -> Option<Rate> {
    SPECS
        .iter()
        .find(|(s, _)| *s == spec.trim())
        .map(|(_, r)| *r)
}

/// One `-rc` line: what to read, what rate it is, what to write, and what the
/// reference produced.
struct Job {
    src_rate: Rate,
    dst_rate: Rate,
    input: PathBuf,
    expect: PathBuf,
    label_src: String,
    label_dst: String,
    stem: String,
}

/// Parse the `-rc -rd <spec> -re <spec> <input> -cmp <expected>` lines.
fn jobs_from_cmprc(root: &Path) -> Vec<Job> {
    let text = match fs::read_to_string(root.join("cmprc.txt")) {
        Ok(t) => t,
        Err(_) => return Vec::new(),
    };
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if !line.contains(" -rc ") {
            continue;
        }
        let (Some(rd), Some(re), Some(cmp)) =
            (line.find("-rd "), line.find("-re "), line.find("-cmp "))
        else {
            continue;
        };
        if !(rd < re && re < cmp) {
            continue;
        }
        let rd_spec = &line[rd + 4..re];
        // Between `-re` and `-cmp` sits the encode spec followed by the input
        // path; the path is the last whitespace-separated token.
        let mid = line[re + 4..cmp].trim();
        let Some(split) = mid.rfind(char::is_whitespace) else {
            continue;
        };
        let (re_spec, input) = (&mid[..split], mid[split..].trim());
        let expect = line[cmp + 5..].trim();

        let (Some(src_rate), Some(dst_rate)) = (spec_to_rate(rd_spec), spec_to_rate(re_spec))
        else {
            continue; // a rate this crate does not implement
        };
        let stem = Path::new(input)
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        out.push(Job {
            src_rate,
            dst_rate,
            input: root.join(input.trim_start_matches("./")),
            expect: root.join(expect.trim_start_matches("./")),
            label_src: dir_label(input),
            label_dst: dir_label(expect),
            stem,
        });
    }
    out
}

/// Whether two rates are the same codec, differing only by the presence of the
/// channel code. Conversion between them moves no parameters.
fn same_codec(a: Rate, b: Rate) -> bool {
    use Rate::*;
    matches!(
        (a, b),
        (FullRate7200x4400, FullRate4400x4400)
            | (FullRate4400x4400, FullRate7200x4400)
            | (HalfRate3600x2450, HalfRate2450x2450)
            | (HalfRate2450x2450, HalfRate3600x2450)
    )
}

/// The corpus directory a path sits in, which is how the reference names each
/// rate on disk (`./r33/p25/dam.bit` -> `p25`).
fn dir_label(p: &str) -> String {
    Path::new(p)
        .parent()
        .and_then(|d| d.file_name())
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default()
}

/// Half-rate parameter names, for the per-field breakdown.
const FIELDS: [&str; 9] = [
    "b0 pitch", "b1 vuv", "b2 gain", "b3 prba", "b4 prba", "b5 prba", "b6 hoc", "b7 hoc", "b8 hoc",
];

struct Row {
    src: String,
    dst: String,
    stem: String,
    frames: usize,
    frames_exact: usize,
    bytes: usize,
    bytes_exact: usize,
    /// Per-field mismatch counts, only when the destination is half rate.
    field_diff: Option<[usize; 9]>,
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
             --example cross_rate_compare -- <tv-rc-dir>",
            root.display()
        );
        return;
    }

    let jobs = jobs_from_cmprc(&root);
    if jobs.is_empty() {
        println!(
            "no -rc lines in {} name a rate this crate implements",
            root.display()
        );
        return;
    }

    let mut rows: Vec<Row> = Vec::new();
    let mut unsupported = 0usize;
    for j in &jobs {
        // Only the pairs the crate claims to convert directly. The corpus also
        // holds diagonal pairs reachable by composing hops; those are a
        // separate question and are not scored here.
        if Transcoder::new(j.src_rate, j.dst_rate).is_err() {
            unsupported += 1;
            continue;
        }
        if let Some(r) = score(j) {
            rows.push(r);
        }
    }
    println!(
        "{} -rc line(s) name implemented rates; {} scored, {} need a hop this crate has no direct converter for\n",
        jobs.len(),
        rows.len(),
        unsupported
    );

    if rows.is_empty() {
        println!("no scoreable pairs found under {}", root.display());
        return;
    }
    report(&rows);
    if let Some(path) = csv {
        write_csv(&path, &rows);
        println!("\nwrote {}", path.display());
    }
}

fn score(j: &Job) -> Option<Row> {
    let input = fs::read(&j.input).ok()?;
    let want = match fs::read(&j.expect) {
        Ok(w) => w,
        // The corpus ships no nested output for the same-codec FEC <-> no-FEC
        // hops. For those the conversion is a pure wire transform over
        // unchanged parameter bits, so the reference's *direct* encode at the
        // destination rate is the same bitstream — `./p25_nofec/dam.bit` stands
        // in for the absent `./p25/p25_nofec/dam.bit`. This is only valid
        // within a codec; across codecs a direct encode is a different
        // operation from a conversion and would be a meaningless comparison,
        // so it is not attempted there.
        Err(_) if same_codec(j.src_rate, j.dst_rate) => {
            // `<root>/<src>/<dst>/<stem>.bit` -> `<root>/<dst>/<stem>.bit`.
            let sibling = j
                .expect
                .parent()?
                .parent()?
                .parent()?
                .join(&j.label_dst)
                .join(format!("{}.bit", j.stem));
            fs::read(sibling).ok()?
        }
        Err(_) => return None,
    };

    let in_bytes = j.src_rate.fec_frame_bytes();
    let out_bytes = j.dst_rate.fec_frame_bytes();
    let frames = input.len() / in_bytes;
    if frames == 0 || want.len() / out_bytes < frames {
        return None;
    }

    let mut tx = Transcoder::new(j.src_rate, j.dst_rate).ok()?;
    let (mut frames_exact, mut bytes_exact) = (0usize, 0usize);
    let mut field_diff = [0usize; 9];
    let per_field = j.dst_rate == Rate::HalfRate3600x2450;

    for i in 0..frames {
        let src = &input[i * in_bytes..(i + 1) * in_bytes];
        let exp = &want[i * out_bytes..(i + 1) * out_bytes];
        // A frame the converter rejects counts as wrong, not as absent: the
        // reference produced an output for it.
        let Ok(got) = tx.transcode(src) else { continue };
        if got == exp {
            frames_exact += 1;
        }
        bytes_exact += got.iter().zip(exp).filter(|(a, b)| a == b).count();
        if per_field {
            let g = fields_from_fec(&got);
            let w = fields_from_fec(exp);
            for k in 0..9 {
                if g[k] != w[k] {
                    field_diff[k] += 1;
                }
            }
        }
    }

    Some(Row {
        src: j.label_src.clone(),
        dst: j.label_dst.clone(),
        stem: j.stem.clone(),
        frames,
        frames_exact,
        bytes: frames * out_bytes,
        bytes_exact,
        field_diff: per_field.then_some(field_diff),
    })
}

fn report(rows: &[Row]) {
    println!(
        "{:<10} {:<10} {:<9} {:>7} {:>14} {:>15}",
        "src", "dst", "stem", "frames", "frames exact", "bytes exact"
    );
    println!("{}", "-".repeat(70));
    for r in rows {
        println!(
            "{:<10} {:<10} {:<9} {:>7} {:>7} {:>5.1}% {:>8} {:>5.1}%",
            r.src,
            r.dst,
            r.stem,
            r.frames,
            r.frames_exact,
            100.0 * r.frames_exact as f64 / r.frames as f64,
            r.bytes_exact,
            100.0 * r.bytes_exact as f64 / r.bytes as f64,
        );
    }

    // Same-codec hops carry no parameter maths, so they are the control: if one
    // of them is not 100% the wire layer is broken, not the converter.
    let control: Vec<&Row> = rows
        .iter()
        .filter(|r| {
            (r.src.starts_with("p25") && r.dst.starts_with("p25"))
                || (r.src.starts_with("r3") && r.dst.starts_with("r3"))
        })
        .collect();
    let control_bad = control
        .iter()
        .filter(|r| r.frames_exact != r.frames)
        .count();
    println!(
        "\ncontrol (same-codec FEC <-> no-FEC, exact by construction): {}/{} at 100%",
        control.len() - control_bad,
        control.len()
    );
    if control_bad > 0 {
        println!("  ^ a control below 100% means the wire layer regressed, not the conversion");
    }

    for r in rows {
        let Some(fd) = r.field_diff else { continue };
        println!("\nper-field, {} -> {} {}:", r.src, r.dst, r.stem);
        for (k, name) in FIELDS.iter().enumerate() {
            println!(
                "    {:<9} differs in {:>6} / {} frames ({:5.1}%)",
                name,
                fd[k],
                r.frames,
                100.0 * fd[k] as f64 / r.frames as f64
            );
        }
    }
}

fn write_csv(path: &Path, rows: &[Row]) {
    let mut s = String::from("src,dst,stem,frames,frames_exact,bytes,bytes_exact\n");
    for r in rows {
        s.push_str(&format!(
            "{},{},{},{},{},{},{}\n",
            r.src, r.dst, r.stem, r.frames, r.frames_exact, r.bytes, r.bytes_exact
        ));
    }
    fs::write(path, s).expect("write csv");
}
