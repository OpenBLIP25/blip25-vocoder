//! Audio and table files: raw 16-bit PCM, 8 kHz WAV, CSV.

use std::fs;
use std::io;
use std::path::Path;

/// Sample rate of every file this crate reads or writes.
pub const SAMPLE_RATE: u32 = 8_000;

/// Read raw little-endian 16-bit PCM. A trailing odd byte is ignored.
pub fn read_pcm(path: impl AsRef<Path>) -> io::Result<Vec<i16>> {
    Ok(fs::read(path)?
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect())
}

/// Read an 8 kHz mono 16-bit WAV. Any other format is an error.
pub fn read_wav(path: impl AsRef<Path>) -> io::Result<Vec<i16>> {
    let reader = hound::WavReader::open(path).map_err(io::Error::other)?;
    let spec = reader.spec();
    if (spec.channels, spec.sample_rate, spec.bits_per_sample) != (1, SAMPLE_RATE, 16) {
        return Err(io::Error::other(format!(
            "want 8 kHz mono 16-bit, found {} Hz, {} channel(s), {} bits",
            spec.sample_rate, spec.channels, spec.bits_per_sample
        )));
    }
    reader
        .into_samples::<i16>()
        .collect::<Result<_, _>>()
        .map_err(io::Error::other)
}

fn write_wav_channels(path: &Path, channels: u16, samples: &[i16]) -> io::Result<()> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    let spec = hound::WavSpec {
        channels,
        sample_rate: SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(path, spec).map_err(io::Error::other)?;
    for &s in samples {
        w.write_sample(s).map_err(io::Error::other)?;
    }
    w.finalize().map_err(io::Error::other)
}

/// Write an 8 kHz mono 16-bit WAV, creating parent directories.
pub fn write_wav(path: impl AsRef<Path>, pcm: &[i16]) -> io::Result<()> {
    write_wav_channels(path.as_ref(), 1, pcm)
}

/// Write two mono takes as one stereo WAV, truncated to the shorter. Putting a
/// reference on the left and the take under test on the right makes a
/// difference between them audible as a shift in the stereo image.
pub fn write_wav_stereo(path: impl AsRef<Path>, left: &[i16], right: &[i16]) -> io::Result<()> {
    let interleaved: Vec<i16> = left.iter().zip(right).flat_map(|(&l, &r)| [l, r]).collect();
    write_wav_channels(path.as_ref(), 2, &interleaved)
}

/// Write a CSV: a header line, then one already-formatted line per row.
pub fn write_csv(
    path: impl AsRef<Path>,
    header: &str,
    rows: impl IntoIterator<Item = String>,
) -> io::Result<()> {
    let mut text = String::from(header);
    text.push('\n');
    for row in rows {
        text.push_str(&row);
        text.push('\n');
    }
    fs::write(path, text)
}
