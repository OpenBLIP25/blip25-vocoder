//! Distance measures and a summary accumulator.
//!
//! Vocoded audio does not preserve the waveform: unvoiced energy is rebuilt
//! with random phase, so a time-domain SNR between two decodes measures phase
//! and says little about quality. Both distances here are spectral.

use blip25_vocoder::mbe_params::MbeParams;
use std::f64::consts::PI;

/// Decibels per doubling of amplitude, `20 log10(2)`.
pub const DB_PER_LOG2: f64 = 20.0 * core::f64::consts::LOG10_2;

/// Points on the envelope grid.
pub const ENVELOPE_BINS: usize = 32;
const ENVELOPE_LO_HZ: f64 = 200.0;
const ENVELOPE_HI_HZ: f64 = 3600.0;
const SAMPLE_RATE_HZ: f64 = 8000.0;

/// A frame's harmonic envelope in dB, sampled on a fixed grid from 200 Hz to
/// 3600 Hz. Harmonic `k` sits at `k * omega_0`, so a grid frequency falls at a
/// fractional harmonic index and is interpolated between its neighbours in the
/// log domain. `None` for a frame with no harmonics or an unusable pitch.
pub fn envelope(p: &MbeParams) -> Option<[f64; ENVELOPE_BINS]> {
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
    let mut out = [0.0; ENVELOPE_BINS];
    for (i, slot) in out.iter_mut().enumerate() {
        let hz = ENVELOPE_LO_HZ
            + (ENVELOPE_HI_HZ - ENVELOPE_LO_HZ) * (i as f64) / (ENVELOPE_BINS as f64 - 1.0);
        let k = hz * 2.0 * PI / SAMPLE_RATE_HZ / w0;
        let k0 = (k.floor() as usize).clamp(1, l);
        let k1 = (k0 + 1).min(l);
        let lo = f64::from(amps[k0 - 1]).max(1e-6);
        let hi = f64::from(amps[k1 - 1]).max(1e-6);
        let t = (k - k0 as f64).clamp(0.0, 1.0);
        *slot = 20.0 * ((1.0 - t) * lo.log10() + t * hi.log10());
    }
    Some(out)
}

/// Mean absolute difference in dB between two envelopes, after removing each
/// one's own mean so that a level offset does not count as spectral distortion.
pub fn envelope_lsd(a: &[f64; ENVELOPE_BINS], b: &[f64; ENVELOPE_BINS]) -> f64 {
    let n = ENVELOPE_BINS as f64;
    let ma = a.iter().sum::<f64>() / n;
    let mb = b.iter().sum::<f64>() / n;
    a.iter()
        .zip(b)
        .map(|(x, y)| ((x - ma) - (y - mb)).abs())
        .sum::<f64>()
        / n
}

/// In-place radix-2 FFT; the length must be a power of two.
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
        let ang = -2.0 * PI / len as f64;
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
/// Hann-windowed half-overlapping 256-sample frames. Frames where both signals
/// are near silence are skipped: their log spectra are dominated by the 1e-10
/// floor and would pull the average toward zero. `None` if no frame counted.
pub fn pcm_lsd_db(a: &[i16], b: &[i16]) -> Option<f64> {
    let n = a.len().min(b.len());
    if n < NFFT {
        return None;
    }
    let win: Vec<f64> = (0..NFFT)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / NFFT as f64).cos())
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
        // About -60 dBFS on a 256-point frame; below this the spectra are noise.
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

/// Root mean square; zero for an empty slice.
pub fn rms(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt()
}

/// A population of measurements and the summaries the tools print. The mean
/// alone hides a bimodal population, so the median and the extreme are here
/// too. Every summary of an empty population is zero.
#[derive(Default)]
pub struct Stats {
    values: Vec<f64>,
}

impl Stats {
    /// Add one measurement.
    pub fn push(&mut self, x: f64) {
        self.values.push(x);
    }

    /// Number of measurements.
    pub fn n(&self) -> usize {
        self.values.len()
    }

    /// Arithmetic mean.
    pub fn mean(&self) -> f64 {
        if self.values.is_empty() {
            return 0.0;
        }
        self.values.iter().sum::<f64>() / self.values.len() as f64
    }

    fn middle(mut sorted: Vec<f64>) -> f64 {
        if sorted.is_empty() {
            return 0.0;
        }
        sorted.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
        sorted[sorted.len() / 2]
    }

    /// Median (the upper one for an even count).
    pub fn median(&self) -> f64 {
        Self::middle(self.values.clone())
    }

    /// Median of the absolute values.
    pub fn median_abs(&self) -> f64 {
        Self::middle(self.values.iter().map(|x| x.abs()).collect())
    }

    /// The measurement furthest from zero, with its sign.
    pub fn worst(&self) -> f64 {
        self.values
            .iter()
            .copied()
            .fold(0.0f64, |acc, x| if x.abs() > acc.abs() { x } else { acc })
    }

    /// Index, in push order, of the largest measurement.
    pub fn max_index(&self) -> Option<usize> {
        (0..self.values.len()).reduce(|best, i| {
            if self.values[i] > self.values[best] {
                i
            } else {
                best
            }
        })
    }

    /// How many measurements satisfy `pred`.
    pub fn count(&self, pred: impl Fn(f64) -> bool) -> usize {
        self.values.iter().filter(|&&x| pred(x)).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stats_summaries() {
        let mut s = Stats::default();
        assert_eq!((s.n(), s.mean(), s.median(), s.worst()), (0, 0.0, 0.0, 0.0));
        assert_eq!(s.max_index(), None);
        for x in [1.0, -7.0, 3.0, 2.0] {
            s.push(x);
        }
        assert_eq!(s.mean(), -0.25);
        assert_eq!(s.median(), 2.0);
        assert_eq!(s.median_abs(), 3.0);
        assert_eq!(s.worst(), -7.0);
        assert_eq!(s.max_index(), Some(2));
        assert_eq!(s.count(|x| x > 1.5), 2);
    }

    #[test]
    fn identical_signals_have_zero_distance() {
        let pcm: Vec<i16> = (0..2048).map(|n| ((n * 37) % 4001 - 2000) as i16).collect();
        assert_eq!(pcm_lsd_db(&pcm, &pcm), Some(0.0));
        assert_eq!(pcm_lsd_db(&pcm[..100], &pcm[..100]), None);
    }
}
