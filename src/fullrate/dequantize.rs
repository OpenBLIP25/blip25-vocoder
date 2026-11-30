//! Full-rate IMBE dequantization — turning the quantized parameter
//! array `b̂₀..b̂_{L+2}` into the codec-agnostic [`MbeParams`].
//!
//! Per TIA-102.BABA-A. This module is the bridge from the wire-side bit
//! layout (already deprioritized via [`super::priority`]) to the
//! synthesis-side parameter model.
//!
//! The dequantization pipeline as defined by BABA-A:
//! 1. Pitch decode (§1.3.1) — `b̂₀ → (ω̃₀, L̃, K̃)` via Eqs. 46–48.
//! 2. V/UV expansion (§1.3.2) — `b̂₁` (K bits) → per-harmonic `ṽ_l`.
//! 3. Gain dequantization (§6.3) — `b̂₂` via Annex E (64-level table).
//! 4. Gain DCT inverse (§6) — `b̂₃..b̂₇` via Annex F step sizes.
//! 5. HOC inverse (§6) — `b̂₈..b̂_{L+1}` via Annex G + final residual bit
//!    `b̂_{L+2}`.
//! 6. Inverse log-magnitude prediction (BABA-A §7) → `M̃_l`.
//!
//! The Annex E/F/G/J tables it reads are frozen in `src/generated/`.
//!
//! [`MbeParams`]: crate::mbe_params::MbeParams

use core::f32::consts::PI;

use crate::mbe_params::quantize::{bracket, dct32};
use crate::mbe_params::{MbeParams, MbeParamsError, L_MAX, L_MIN};

use super::priority::{deprioritize, PARAM_MAX};

include!("../generated/annex_e_gain.rs");

/// One row of Annex F: bit count and uniform-quantizer step size for
/// gain DCT coefficient `b̂_m` (`m ∈ {3..7}`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct GainAlloc {
    pub b_m: u8,
    pub delta_m: f32,
}

/// One row of Annex G: bit allocation for one HOC coefficient.
/// `c_i` is the 1-based block index (1..6); `c_k` is the 1-based DCT
/// position inside that block (k ≥ 2 — k=1 is reserved for the block
/// mean, which comes from the gain side via `R̃_i`); `b_m` is the
/// voice-parameter index (8 + offset); `b_m_bits` is `B_m` (0..10).
#[derive(Clone, Copy, Debug)]
pub(crate) struct HocAlloc {
    pub c_i: u8,
    pub c_k: u8,
    pub b_m: u8,
    pub b_m_bits: u8,
}

include!("../generated/annex_f_gain_alloc.rs");
include!("../generated/annex_g_hoc_alloc.rs");
include!("../generated/annex_j_blocks.rs");

/// Highest valid full-rate pitch index per BABA-A §1.3.1: values
/// `b̂₀ ∈ [0, 207]` are transmittable; `[208, 255]` are reserved and
/// indicate either uncorrectable FEC errors or a non-conformant encoder.
pub const PITCH_INDEX_MAX: u8 = 207;

/// Result of decoding a full-rate pitch index.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PitchInfo {
    /// Fundamental frequency in radians/sample (Eq. 46).
    pub omega_0: f32,
    /// Number of harmonics (Eq. 47), clamped to `[L_MIN, L_MAX]`.
    pub l: u8,
    /// Number of V/UV bands (Eq. 48): `floor((L+2)/3)` if `L ≤ 36` else 12.
    pub k: u8,
}

/// Decode the 8-bit full-rate pitch index `b̂₀` into `(ω̃₀, L̃, K̃)`.
///
/// Per BABA-A §6.1 Eqs. 46–48 (forwarded through impl-spec §1.3.1):
///
/// ```text
/// ω̃₀ = 4π / (b̂₀ + 39.5)                                    (Eq. 46)
/// L̃  = floor(0.9254 · floor(π/ω̃₀ + 0.25)), clamped [9, 56]  (Eq. 47)
/// K̃  = floor((L̃+2)/3)  if L̃ ≤ 36, else 12                  (Eq. 48)
/// ```
///
/// Returns `None` for reserved `b̂₀ ∈ [208, 255]`. Callers should treat
/// `None` as a bad-frame condition and trigger frame repeat / mute per
/// BABA-A §4.1.
pub fn pitch_decode(b0: u8) -> Option<PitchInfo> {
    if b0 > PITCH_INDEX_MAX {
        return None;
    }
    let omega_0 = 4.0 * PI / (f32::from(b0) + 39.5);
    let l = MbeParams::harmonic_count_for(omega_0);
    let k = vuv_band_count(l);
    Some(PitchInfo { omega_0, l, k })
}

/// Number of V/UV bands `K̃` for a given harmonic count `L̃` (Eq. 48).
#[inline]
pub(crate) const fn vuv_band_count(l: u8) -> u8 {
    if l <= 36 {
        l.div_ceil(3)
    } else {
        12
    }
}

/// Band index `k_l ∈ [1, K]` for harmonic `l ∈ [1, L]` per BABA-A §1.3.2.
///
/// ```text
/// k_l = floor((l+2)/3)  if l ≤ 36, else 12
/// ```
///
/// The result is clamped to `K` so that for `L ≤ 36` (where `K < 12`)
/// the highest band absorbs any harmonic whose computed band exceeds
/// the actual band count.
#[inline]
pub(crate) const fn band_for_harmonic(l: u8, k: u8) -> u8 {
    let raw = if l <= 36 { l.div_ceil(3) } else { 12 };
    if raw > k {
        k
    } else {
        raw
    }
}

// ---------------------------------------------------------------------------
// Gain dequantization (Annex E)
// ---------------------------------------------------------------------------

/// Number of entries in the Annex E gain quantizer (6-bit index → 64 levels).
pub(crate) const GAIN_LEVELS: usize = 64;

/// Decode the 6-bit gain index `b̂₂` to the overall log-gain `G̃₁`
/// per BABA-A §6 / impl-spec §12.1.
///
/// `G̃₁` is the first element of the 6-element gain DCT vector and
/// represents the overall block-average log-gain. Subsequent gain DCT
/// coefficients `G̃₂..G̃₆` are reconstructed from `b̂₃..b̂₇` via Annex F
/// step sizes (next pipeline step).
///
/// Over-width `b2` is masked to the 6-bit domain (never panics).
#[inline]
pub fn decode_gain(b2: u8) -> f32 {
    IMBE_GAIN_LEVELS[(b2 & 0x3F) as usize]
}

/// Encode an overall log-gain value `G_1` to the 6-bit Annex E index
/// `b̂₂` (argmin over the table).
///
/// The Annex E table is strictly monotone increasing, so this is a
/// binary search that reports whichever of the two bracketing entries
/// is closest. Ties go to the lower index.
pub(crate) fn encode_gain(g1: f32) -> u8 {
    // Saturate at the boundaries.
    if g1 <= IMBE_GAIN_LEVELS[0] {
        return 0;
    }
    if g1 >= IMBE_GAIN_LEVELS[GAIN_LEVELS - 1] {
        return (GAIN_LEVELS - 1) as u8;
    }
    // The largest index with level ≤ g1, and the one after it.
    let (lo, hi) = bracket(GAIN_LEVELS - 1, |i| IMBE_GAIN_LEVELS[i] <= g1);
    let lo_dist = (g1 - IMBE_GAIN_LEVELS[lo]).abs();
    let hi_dist = (IMBE_GAIN_LEVELS[hi] - g1).abs();
    if hi_dist < lo_dist {
        hi as u8
    } else {
        lo as u8
    }
}

// ---------------------------------------------------------------------------
// Inverse uniform quantizer (§1.8.2, Eq. 68 / 71)
// ---------------------------------------------------------------------------

/// Midtread inverse uniform quantizer shared by Annex F (gain DCT) and
/// Annex G (HOC) per BABA-A §1.8.2 Eq. 68 / 71:
///
/// ```text
/// value = 0                                       if B̃_m = 0
/// value = Δ̃_m · (b̃_m − 2^{B̃_m−1} + 0.5)         otherwise
/// ```
#[inline]
pub(crate) fn decode_uniform(b_m: u16, b_m_bits: u8, delta_m: f32) -> f32 {
    if b_m_bits == 0 {
        return 0.0;
    }
    let half = 1u32 << (b_m_bits - 1);
    delta_m * (f32::from(b_m) - half as f32 + 0.5)
}

/// HOC quantizer step-size table (`Table 3` from §1.8.2). Indexed by
/// `B̃_m ∈ [0, 10]`; entry 0 is unused (returns 0 step size for absent
/// coefficients).
const HOC_STEP: [f32; 11] = [
    0.0, 1.20, 0.85, 0.65, 0.40, 0.28, 0.15, 0.08, 0.04, 0.02, 0.01,
];

/// HOC variance scaling (`Table 4` from §1.8.2). Indexed by DCT
/// position `k`. Entries 0 and 1 are unused (k starts at 2; k=1 is the
/// block mean, sourced from the gain side via `R̃_i`). For `k ≥ 10` the
/// scaling clamps to 0.170 per the Table 4 last row.
const HOC_SIGMA: [f32; 11] = [
    0.0, 0.0, 0.307, 0.241, 0.207, 0.190, 0.179, 0.173, 0.165, 0.170, 0.170,
];

/// HOC step size `Δ̃_m = HOC_STEP[B̃_m] · HOC_SIGMA[k]` per §1.8.2.
/// `B̃_m` clamps to 10; `k` clamps to 10 (Table 4's last row).
#[inline]
pub(crate) fn hoc_step_size(b_m_bits: u8, k: u8) -> f32 {
    let step_idx = (b_m_bits as usize).min(10);
    let k_idx = (k as usize).min(10);
    HOC_STEP[step_idx] * HOC_SIGMA[k_idx]
}

// ---------------------------------------------------------------------------
// Gain vector recovery (§1.8.3, Eq. 68/69/70)
// ---------------------------------------------------------------------------

/// Decode the 6-element gain DCT vector `G̃_1..G̃_6` from the quantized
/// parameter array `b̂` and the harmonic count `L̃`.
///
/// `b[2]` (`b̂₂`) is dequantized via Annex E; `b[3]..b[7]` (`b̂₃..b̂₇`)
/// via Eq. 68 with step sizes from Annex F (`Δ̃_m`).
///
/// Output indexed 0..6 corresponds to spec `G̃_1..G̃_6` (1-based).
pub(crate) fn decode_gain_dct(b: &[u16; PARAM_MAX], l: u8) -> [f32; 6] {
    debug_assert!((L_MIN..=L_MAX).contains(&l));
    let l_idx = (l - L_MIN) as usize;
    let mut g = [0f32; 6];
    g[0] = decode_gain((b[2] & 0x3F) as u8); // Annex E
                                             // Spec m = 3..=7 → IMBE_GAIN_ALLOC column 0..=4; b̂_m at b[m].
    for ((g_m, &b_m), alloc) in g[1..].iter_mut().zip(&b[3..8]).zip(&IMBE_GAIN_ALLOC[l_idx]) {
        *g_m = decode_uniform(b_m, alloc.b_m, alloc.delta_m);
    }
    g
}

/// Reconstruct the 6 per-block prediction-residual means `R̃_1..R̃_6`
/// from the dequantized gain DCT vector via §1.8.3 Eq. 69 (corrected):
///
/// ```text
/// R̃_i = Σ_{m=1}^{6} α(m) · G̃_m · cos[π·(m−1)·(i − 0.5) / 6]
///         for 1 ≤ i ≤ 6
/// α(1) = 1,  α(m) = 2 for m > 1
/// ```
///
/// Eq. 69 as printed in BABA-A page 30 shows `J̃_i` in the denominator,
/// but that is an editorial carry-over from Eq. 73 (HOC inverse DCT,
/// which is genuinely per-block). Eq. 61 (the forward gain DCT) uses
/// `/6`, and round-trip identity at `L̃ = 36` (where `J̃_i = 6` for all
/// `i`) requires the inverse to match.
pub(crate) fn gain_to_residuals(g: &[f32; 6]) -> [f32; 6] {
    let mut r = [0f32; 6];
    dct32::inverse(g, &mut r);
    r
}

// ---------------------------------------------------------------------------
// HOC reconstruction (§1.8.4, Eq. 72/73/74)
// ---------------------------------------------------------------------------

/// Maximum block size: ⌈56 / 6⌉ = 10. Used to size HOC matrix rows.
pub const MAX_BLOCK_SIZE: usize = 10;

/// The Annex G rows for one harmonic count: `len` entries starting at `off`.
fn hoc_entries(off: u32, len: u32) -> &'static [HocAlloc] {
    &IMBE_HOC_ENTRIES[off as usize..][..len as usize]
}

/// Assemble the per-block DCT coefficient matrix `C̃_{i,k}` for HOC
/// reconstruction, per BABA-A §1.8 Eq. 67 + 72.
///
/// * `r_i` provides the block means: `C̃_{i,1} = R̃_i` (Eq. 67).
/// * Entries `C̃_{i,k}` for `k ≥ 2` come from `b̂₈..b̂_{L+1}` via the
///   inverse uniform quantizer with HOC step sizes.
/// * The Annex G rows are pre-sorted by `(L, b_m)`, with `b_m` walking
///   8↑; the `(C_i, C_k)` columns route each one to the correct block.
///
/// Output is a 6×`MAX_BLOCK_SIZE` matrix; only `[i][0..J̃_i]` is
/// populated for each block.
pub fn assemble_hoc_matrix(
    b: &[u16; PARAM_MAX],
    l: u8,
    r_i: &[f32; 6],
) -> [[f32; MAX_BLOCK_SIZE]; 6] {
    debug_assert!((L_MIN..=L_MAX).contains(&l));
    let l_idx = (l - L_MIN) as usize;
    let (off, len) = IMBE_HOC_OFFSETS[l_idx];

    let mut c = [[0f32; MAX_BLOCK_SIZE]; 6];
    // Block means from the gain side (k=1 → 0-based [0]).
    for (row, &mean) in c.iter_mut().zip(r_i) {
        row[0] = mean;
    }
    // Higher-order coefficients from Annex G.
    for entry in hoc_entries(off, len) {
        let val = decode_uniform(
            b[entry.b_m as usize],
            entry.b_m_bits,
            hoc_step_size(entry.b_m_bits, entry.c_k),
        );
        c[(entry.c_i - 1) as usize][(entry.c_k - 1) as usize] = val;
    }
    c
}

/// Run the per-block inverse DCT over `C̃_{i,k}` and concatenate to
/// produce `T̃_l` for `l = 1..=L̃` per BABA-A §1.8.4 Eq. 73 + 74:
///
/// ```text
/// c̃_{i,j} = Σ_{k=1}^{J̃_i} α(k) · C̃_{i,k} · cos[π·(k−1)·(j − 0.5) / J̃_i]
/// α(1) = 1,  α(k) = 2 for k > 1
/// T̃_l = c̃_{i,j}   where l = j + Σ_{n=1}^{i-1} J̃_n
/// ```
///
/// `T̃_l` is the log₂-domain spectral-amplitude prediction residual for
/// the current frame; it feeds the inverse log-magnitude prediction
/// step (§1.8.5).
///
/// Returns an `[f32; L_MAX]` array; only entries `0..L̃` are populated.
pub fn inverse_block_dct(
    c: &[[f32; MAX_BLOCK_SIZE]; 6],
    blocks: &[u8; 6],
) -> [f32; L_MAX as usize] {
    let mut t = [0f32; L_MAX as usize];
    let mut l_offset = 0usize;
    for (row, &j_i) in c.iter().zip(blocks) {
        let j_i = usize::from(j_i);
        dct32::inverse(&row[..j_i], &mut t[l_offset..]);
        l_offset += j_i;
    }
    t
}

// ---------------------------------------------------------------------------
// Inverse log-magnitude prediction (§1.8.5, Eq. 75–79)
// ---------------------------------------------------------------------------

/// Prediction gain `ρ` per BABA-A Eq. 55 / §1.8.5.
///
/// Full-rate ρ is an L̃(0)-dependent schedule (piecewise-linear in the
/// current frame's harmonic count), **not** the constant 0.65 that
/// applies only to half-rate (BABA-A Eq. 200). See spec §1.8.5.
#[inline]
pub(crate) fn imbe_rho(l: u8) -> f32 {
    if l <= 15 {
        0.40
    } else if l <= 24 {
        0.03 * f32::from(l) - 0.05
    } else {
        0.70
    }
}

/// Initial harmonic count for the very first frame after reset
/// (`L̃(−1) = 30`), per §1.8.5 / §10 Annex A.
pub const INIT_PREV_L: u8 = 30;

/// Cross-frame state required by the inverse log-magnitude predictor.
///
/// Per §1.9: this state must be **preserved through frame mute** and
/// **updated on every successful or repeated frame**. After a cold
/// start, all `prev_m_linear` entries are 1.0, so `log₂ M̃_l(−1) = 0`
/// and the predictor's contribution vanishes on frame 0 regardless of
/// the ρ schedule.
#[derive(Clone, Debug)]
pub struct DecoderState {
    /// Previous frame's spectral amplitudes `M̃_l(−1)` in **linear**
    /// units. Index 0 holds the virtual `M̃_0(−1) = 1.0` from Eq. 78;
    /// indices `1..=prev_l` hold the reconstructed amplitudes.
    /// Indices beyond `prev_l` are unused and clamp on read per Eq. 79.
    prev_m_linear: [f32; L_MAX as usize + 2],
    /// Previous frame's harmonic count `L̃(−1)`.
    prev_l: u8,
    /// Previous frame's sync bit (Eq. 80).
    prev_sync: bool,
}

impl DecoderState {
    /// New decoder state with the §1.8.5 / §10 Annex A initialization:
    /// `M̃_l(−1) = 1` for all l, `L̃(−1) = 30`.
    ///
    /// The notional frame −1 sync bit is 1, so the Eq. 80 toggle makes the
    /// first transmitted frame carry 0. That phase is set by the reference
    /// encoder, not by the equation: its full-rate output — both a native
    /// encode and a rate conversion into full rate — starts every stem at 0
    /// and alternates from there. `b̂_{L+2}` rides in the uncoded `û₇`, so the
    /// opposite phase costs a bit-exactness miss on every single frame.
    pub fn new() -> Self {
        Self {
            prev_m_linear: [1.0; L_MAX as usize + 2],
            prev_l: INIT_PREV_L,
            prev_sync: true,
        }
    }

    /// Read `M̃_l(−1)` per Eqs. 78–79: index 0 returns 1.0 (virtual),
    /// indices > `prev_l` clamp to `M̃_{prev_l}(−1)`.
    fn prev_m_at(&self, l: u8) -> f32 {
        if l == 0 {
            return 1.0; // Eq. 78
        }
        let idx = (l as usize).min(self.prev_l as usize);
        self.prev_m_linear[idx]
    }

    /// The previous frame as harmonic `l_h` of an `l`-harmonic frame sees it
    /// (Eqs. 75–76): the interpolation weight `δ̃` and the two bracketing
    /// previous-frame log₂ amplitudes, `log₂ M̃_⌊k̃⌋(−1)` and
    /// `log₂ M̃_{⌊k̃⌋+1}(−1)`, where `k̃ = L̃(−1) · l_h / L̃(0)`.
    fn interpolation(&self, l_h: u8, l: u8) -> (f32, f32, f32) {
        let k_l = f32::from(self.prev_l) * f32::from(l_h) / f32::from(l);
        let k_floor = k_l.floor();
        let delta = k_l - k_floor;
        let log_lo = self.prev_m_at(k_floor as u8).log2();
        let log_hi = self.prev_m_at(k_floor as u8 + 1).log2();
        (delta, log_lo, log_hi)
    }

    /// Mean over the frame's `l` harmonics of the interpolated previous-frame
    /// log₂ amplitude — the `(1/L̃(0)) · Σ` term of Eq. 77.
    fn interpolated_mean(&self, l: u8) -> f32 {
        let mut mean_sum = 0f32;
        for lambda in 1..=l {
            let (delta, log_lo, log_hi) = self.interpolation(lambda, l);
            mean_sum += (1.0 - delta) * log_lo + delta * log_hi;
        }
        mean_sum / f32::from(l)
    }

    /// Store a frame as the next frame's "previous": its reconstructed
    /// amplitudes `M̃_1..M̃_l`, harmonic count and sync bit.
    fn advance(&mut self, amplitudes: &[f32; L_MAX as usize], l: u8, sync: bool) {
        let n = usize::from(l);
        self.prev_m_linear[0] = 1.0;
        self.prev_m_linear[1..=n].copy_from_slice(&amplitudes[..n]);
        self.prev_l = l;
        self.prev_sync = sync;
    }

    /// Previous harmonic count `L̃(−1)`.
    pub fn previous_l(&self) -> u8 {
        self.prev_l
    }

    /// Previous frame's sync bit.
    pub fn previous_sync(&self) -> bool {
        self.prev_sync
    }
}

impl Default for DecoderState {
    fn default() -> Self {
        Self::new()
    }
}

/// Apply the inverse log-magnitude predictor (Eq. 75–79) to obtain the
/// log₂-domain spectral amplitudes for the current frame.
///
/// Returns an array sized to `L_MAX + 2`; index 0 is unused, indices
/// `1..=l` hold `log₂ M̃_l(0)`. The exponentiation step is left to the
/// caller so this stage is testable in isolation.
pub fn apply_log_prediction(
    t: &[f32; L_MAX as usize],
    l: u8,
    state: &DecoderState,
) -> [f32; L_MAX as usize + 2] {
    let mut log_m = [0f32; L_MAX as usize + 2];
    let mean = state.interpolated_mean(l);

    for l_h in 1..=l {
        let (delta, log_lo, log_hi) = state.interpolation(l_h, l);
        let rho = imbe_rho(l);
        log_m[l_h as usize] =
            t[(l_h - 1) as usize] + rho * (1.0 - delta) * log_lo + rho * delta * log_hi
                - rho * mean;
    }

    log_m
}

// ---------------------------------------------------------------------------
// Frame sync bit (§1.8.6, Eq. 80)
// ---------------------------------------------------------------------------

/// Compute the expected current-frame sync bit per Eq. 80: it toggles
/// each frame. The decoder can compare this to the received bit at
/// `b̂_{L+2}[0]` to detect frame-boundary anomalies.
#[inline]
pub fn expected_sync_bit(prev_sync: bool) -> bool {
    !prev_sync
}

// ---------------------------------------------------------------------------
// Pitch index extraction (§1.4.2 fixed slots)
// ---------------------------------------------------------------------------

/// Extract the 8-bit pitch index `b̂₀` directly from the info vectors,
/// before knowing `L`. Per §1.3.1 robustness note + §1.4.2 fixed
/// placement: `û₀[11..6] = b̂₀[7..2]`, `û₇[2..1] = b̂₀[1..0]`.
///
/// The 6 MSBs of `b̂₀` are protected by `û₀`'s `(23, 12)` Golay; the 2
/// LSBs are uncoded (in `û₇`). This split lets the decoder derive `L`
/// even when `û₇` errors are present.
#[inline]
pub(crate) fn extract_pitch_index(u: &[u16; 8]) -> u8 {
    let msbs = ((u[0] >> 6) & 0x3F) as u8; // û₀[11..6] → b̂₀[7..2]
    let lsbs = ((u[7] >> 1) & 0x03) as u8; // û₇[2..1]  → b̂₀[1..0]
    (msbs << 2) | lsbs
}

// ---------------------------------------------------------------------------
// Top-level full-rate dequantization
// ---------------------------------------------------------------------------

/// Errors returned by [`dequantize`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeError {
    /// `b̂₀` lies in the reserved range `[208, 255]` — frame should be
    /// muted or repeated per BABA-A §4.1 error logic.
    BadPitch,
    /// Reconstruction produced a non-finite or otherwise invalid
    /// spectral amplitude (typically a sign of FEC corruption).
    InvalidParams(MbeParamsError),
}

impl core::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::BadPitch => f.write_str("pitch index is in the reserved range"),
            Self::InvalidParams(e) => write!(f, "reconstructed parameters are invalid: {e}"),
        }
    }
}

impl std::error::Error for DecodeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::BadPitch => None,
            Self::InvalidParams(e) => Some(e),
        }
    }
}

/// Matched-decoder reconstruction of `M̃_l(0)` from the quantized `b`
/// array: `decode_gain_dct` → residuals → HOC matrix → inverse block DCT →
/// `apply_log_prediction` → exp2, **without** updating `state`.
///
/// This is the amplitude half of [`dequantize`], and it is also what
/// [`quantize`] runs on the bits it has just produced, so that the encoder's
/// predictor state tracks what the wire decoder will reconstruct.
pub(crate) fn reconstruct_amplitudes_from_bits(
    b: &[u16; PARAM_MAX],
    l: u8,
    state: &DecoderState,
) -> [f32; L_MAX as usize] {
    let blocks = IMBE_BLOCK_LENGTHS[(l - L_MIN) as usize];
    let g = decode_gain_dct(b, l);
    let r_i = gain_to_residuals(&g);
    let c = assemble_hoc_matrix(b, l, &r_i);
    let t = inverse_block_dct(&c, &blocks);
    let log_m = apply_log_prediction(&t, l, state);
    let mut out = [0f32; L_MAX as usize];
    for (m, log_m) in out.iter_mut().zip(&log_m[1..=usize::from(l)]) {
        *m = log_m.exp2();
    }
    out
}

/// Decode a full-rate IMBE info-vector bundle (`û₀..û₇`) into
/// [`MbeParams`], using and updating the receiver-side `state` per
/// §1.7–§1.10.
///
/// Pipeline (BABA-A §1.3, §1.8):
/// 1. Extract `b̂₀` directly from `û₀`/`û₇` fixed slots.
/// 2. Pitch decode → `(ω̃₀, L̃, K̃)`.
/// 3. Deprioritize `û₀..û₇` → `b̂₀..b̂_{L+2}` using the L-indexed map.
/// 4. V/UV expand `b̂₁` → per-harmonic voicing.
/// 5. Gain DCT recover `b̂₂..b̂₇` → `G̃_1..G̃_6` → `R̃_1..R̃_6`.
/// 6. HOC + per-block inverse DCT → `T̃_l`.
/// 7. Inverse log-magnitude prediction → `log₂ M̃_l(0)` → `M̃_l`.
/// 8. Update `state` (previous amplitudes, `L̃`, sync bit) for the next
///    frame. A frame that fails validation leaves `state` untouched.
pub fn dequantize(u: &[u16; 8], state: &mut DecoderState) -> Result<MbeParams, DecodeError> {
    let b0 = extract_pitch_index(u);
    let pitch = pitch_decode(b0).ok_or(DecodeError::BadPitch)?;
    let l = pitch.l;
    let k = pitch.k;

    let b = deprioritize(u, l);
    let voiced = expand_vuv(b[1], l, k);
    let amplitudes = reconstruct_amplitudes_from_bits(&b, l, state);

    let params = MbeParams::new(
        pitch.omega_0,
        l,
        &voiced[..l as usize],
        &amplitudes[..l as usize],
    )
    .map_err(DecodeError::InvalidParams)?;

    // Eq. 80 sync bit lives at b̂_{L+2}[0].
    state.advance(&amplitudes, l, (b[(l + 2) as usize] & 1) != 0);

    Ok(params)
}

/// Alias for [`DecoderState`] used by consumer-facing APIs that want
/// the rate-qualified name.
pub type FullrateDecoderState = DecoderState;

/// Parsed full-rate frame — voice parameters or an erasure marker.
///
/// Parallels the [`crate::halfrate::dequantize::Decoded`] shape
/// (minus the `Tone` variant — full-rate IMBE has no tone-frame
/// signaling; those cases only exist in half-rate AMBE+2).
///
/// An `Erasure` tells the consumer to repeat the previous voice frame
/// (BABA-A §4.1 "Repeat" disposition). Holding and fading across a run of
/// bad frames needs cross-frame state, so it belongs to the codec engine
/// rather than to this per-frame dequantizer.
/// [`crate::vocoder::FrameDisposition`] is the surfaced form of that
/// decision, and a concealed frame arms the enhancement boundary fade on
/// the next good one.
// Voice is the overwhelmingly common variant; boxing MbeParams would pessimize the
// hot path and change this public enum's shape for no runtime benefit.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug)]
pub enum Decoded {
    /// Normal voice frame with reconstructed [`MbeParams`]. The
    /// [`FullrateDecoderState`] has been advanced.
    Voice(MbeParams),
    /// Erasure — `b̂₀` was reserved (`[208, 255]`) or amplitude
    /// reconstruction was invalid. Caller should repeat the previous
    /// frame; state is **not** advanced.
    Erasure,
}

/// Top-level full-rate frame decoder: `(Frame → MbeParams)` with
/// erasure dispatch.
///
/// Consumes a [`Frame`] produced by
/// [`crate::fullrate::frame::decode_frame`] and the inter-frame
/// predictor state. On successful decode, the state is advanced per
/// §1.8. On erasure (reserved `b̂₀` or spectral reconstruction
/// failure), the state is left unchanged and [`Decoded::Erasure`] is
/// returned; the consumer should repeat the previous voice frame (or
/// emit silence on cold start).
///
/// This is the consumer-facing entry point paired with
/// [`crate::halfrate::dequantize::decode_to_params`] — both return
/// a `Decoded` variant so the consumer can dispatch uniformly.
///
/// [`Frame`]: crate::fullrate::frame::Frame
pub fn decode_to_params(
    frame: &crate::fullrate::frame::Frame,
    state: &mut FullrateDecoderState,
) -> Decoded {
    match dequantize(&frame.info, state) {
        Ok(params) => Decoded::Voice(params),
        // Both `BadPitch` (reserved b̂₀) and `InvalidParams` (non-finite
        // amplitude from FEC corruption) are §4.1 repeat triggers.
        Err(_) => Decoded::Erasure,
    }
}

// ===========================================================================
// ENCODE (forward direction) — paired with the decode functions above.
// All references to spec §1.8 use the same equations rearranged.
// ===========================================================================

/// Encode a fundamental frequency `ω̃₀` to the 8-bit pitch index `b̂₀`
/// per BABA-A §6.1 Eq. 45: `b̂₀ = floor(4π/ω̃₀ − 39)`.
///
/// Returns `None` if the result is outside `[0, 207]` — i.e. `ω̃₀` is
/// outside the pitch estimator's valid range
/// `(2π/123.125, 2π/19.875)`.
pub(crate) fn encode_pitch(omega_0: f32) -> Option<u8> {
    if !(omega_0 > 0.0 && omega_0 < PI) {
        return None;
    }
    let raw = (4.0 * PI / omega_0 - 39.0).floor() as i32;
    if (0..=PITCH_INDEX_MAX as i32).contains(&raw) {
        Some(raw as u8)
    } else {
        None
    }
}

/// Inverse of [`expand_vuv`]: collapse per-harmonic voicing into the
/// K-bit `b̂₁` band-level word.
///
/// Per §1.3.2, all harmonics in a band share one V/UV decision. The
/// per-harmonic input is expected to be already band-uniform — every
/// harmonic in the same band must agree. We use the first harmonic
/// of each band as the band's V/UV (any harmonic in the band would
/// give the same answer for round-trippable inputs).
pub(crate) fn collapse_vuv(voiced: &[bool], k: u8) -> u16 {
    debug_assert!(k > 0 && k <= 12);
    let l = voiced.len() as u8;
    let mut b1 = 0u16;
    for band in 1..=k {
        // First harmonic in the band: smallest `l` with band_for_harmonic(l, k) == band.
        let first = (1..=l).find(|&l_h| band_for_harmonic(l_h, k) == band);
        let v = first.is_some_and(|l_h| voiced[(l_h - 1) as usize]);
        // Band 1 → MSB at bit (k-1); band K → LSB at bit 0.
        if v {
            b1 |= 1u16 << (k - band);
        }
    }
    b1
}

/// Inverse of [`decode_uniform`]: midtread uniform encoder per Eq. 68/71.
///
/// `value = Δ̃_m · (b̃_m − 2^{B̃_m−1} + 0.5)` solved for `b̃_m`:
///
/// ```text
/// b̃_m = round(value / Δ̃_m + 2^{B̃_m−1} − 0.5),  clamped to [0, 2^B̃_m − 1]
/// ```
///
/// For `B̃_m = 0` the coefficient is not transmitted; this returns 0.
#[inline]
pub(crate) fn encode_uniform(value: f32, b_m_bits: u8, delta_m: f32) -> u16 {
    if b_m_bits == 0 {
        return 0;
    }
    let half = 1u32 << (b_m_bits - 1);
    let max = (1u32 << b_m_bits) - 1;
    let raw = (value / delta_m + half as f32 - 0.5).round() as i32;
    raw.clamp(0, max as i32) as u16
}

/// Encode a 6-element gain DCT vector `G̃_1..G̃_6` to quantizer indices
/// `b̂₂..b̂₇`. `b̂₂` uses Annex E (argmin via [`encode_gain`]); `b̂₃..b̂₇`
/// use [`encode_uniform`] with Annex F step sizes.
pub(crate) fn encode_gain_dct(g: &[f32; 6], l: u8) -> [u16; 6] {
    debug_assert!((L_MIN..=L_MAX).contains(&l));
    let l_idx = (l - L_MIN) as usize;
    let mut b = [0u16; 6];
    b[0] = u16::from(encode_gain(g[0]));
    for ((b_m, &g_m), alloc) in b[1..].iter_mut().zip(&g[1..]).zip(&IMBE_GAIN_ALLOC[l_idx]) {
        *b_m = encode_uniform(g_m, alloc.b_m, alloc.delta_m);
    }
    b
}

/// Forward gain DCT — given the 6 per-block prediction-residual means
/// `R̂_1..R̂_6`, compute the gain DCT vector `Ĝ_1..Ĝ_6` per BABA-A §6
/// Eq. 61:
///
/// ```text
/// Ĝ_m = (1/6) · Σ_{i=1}^{6} R̂_i · cos[π·(m−1)·(i−0.5) / 6]
///         for 1 ≤ m ≤ 6
/// ```
///
/// Exact inverse of [`gain_to_residuals`] under the corrected Eq. 69.
/// Both directions use denominator `6`; the forward DCT's `1/6`
/// normalization is what makes the pair self-inverse for 6-element
/// vectors.
pub(crate) fn residuals_to_gain(r: &[f32; 6]) -> [f32; 6] {
    let mut g = [0f32; 6];
    dct32::forward_sums(r, &mut g);
    for g_m in &mut g {
        *g_m /= 6.0;
    }
    g
}

/// Forward block DCT — pairs with [`inverse_block_dct`] per BABA-A §6
/// Eq. 73 inverse. Uses uniform `1/N` factor across all coefficients
/// (Eq. 61 convention); the `α(k)` weighting that distinguishes DC
/// from the rest lives entirely on the inverse side.
///
/// Run on each block independently to obtain `C̃_{i,k}`.
pub fn forward_block_dct(samples: &[f32], n: usize) -> [f32; MAX_BLOCK_SIZE] {
    let mut c = [0f32; MAX_BLOCK_SIZE];
    if n == 0 {
        return c;
    }
    let inv_n = 1.0 / n as f32;
    dct32::forward_sums(&samples[..n], &mut c);
    for c_k in &mut c[..n] {
        *c_k *= inv_n;
    }
    c
}

/// Disassemble the 6-block HOC matrix into the parameter array
/// `b̂₈..b̂_{L+1}` by re-quantizing `C̃_{i,k}` for `k ≥ 2` per Annex G's
/// `(C_i, C_k, b_m, B_m)` schema. Mirror of [`assemble_hoc_matrix`].
///
/// Writes into `b[8..=L+1]`. The block means `C̃_{i,1}` are produced by
/// the gain DCT path and are not encoded here.
pub fn disassemble_hoc_matrix(c: &[[f32; MAX_BLOCK_SIZE]; 6], l: u8, b: &mut [u16; PARAM_MAX]) {
    debug_assert!((L_MIN..=L_MAX).contains(&l));
    let l_idx = (l - L_MIN) as usize;
    let (off, len) = IMBE_HOC_OFFSETS[l_idx];
    for entry in hoc_entries(off, len) {
        let val = c[(entry.c_i - 1) as usize][(entry.c_k - 1) as usize];
        b[entry.b_m as usize] = encode_uniform(
            val,
            entry.b_m_bits,
            hoc_step_size(entry.b_m_bits, entry.c_k),
        );
    }
}

/// Forward of [`apply_log_prediction`]: given `log₂ M̃_l(0)` and the
/// previous frame's state, recover the prediction residual `T̃_l` per
/// BABA-A §1.8.5 Eq. 77 rearranged:
///
/// ```text
/// T̃_l = log₂ M̃_l(0)
///       − ρ·(1−δ̃_l)·log₂ M̃_{⌊k̃_l⌋}(−1)
///       − ρ·δ̃_l    ·log₂ M̃_{⌊k̃_l⌋+1}(−1)
///       + (ρ / L̃(0)) · Σ_{λ} […]
/// ```
pub(crate) fn forward_log_prediction(
    log_m: &[f32; L_MAX as usize + 2],
    l: u8,
    state: &DecoderState,
) -> [f32; L_MAX as usize] {
    let mut t = [0f32; L_MAX as usize];
    let mean = state.interpolated_mean(l);

    for l_h in 1..=l {
        let (delta, log_lo, log_hi) = state.interpolation(l_h, l);
        let rho = imbe_rho(l);
        t[(l_h - 1) as usize] =
            log_m[l_h as usize] - rho * (1.0 - delta) * log_lo - rho * delta * log_hi + rho * mean;
    }

    t
}

/// Errors returned by [`quantize`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncodeError {
    /// `ω₀` is outside the encodable range (`b̂₀` would fall outside
    /// `[0, 207]`).
    PitchOutOfRange,
}

impl core::fmt::Display for EncodeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::PitchOutOfRange => f.write_str("fundamental frequency has no pitch index"),
        }
    }
}

impl std::error::Error for EncodeError {}

/// Run the full-rate quantization pipeline end-to-end:
/// `(MbeParams, &mut state) → b̂₀..b̂_{L+2}`.
///
/// Pipeline (mirror of [`dequantize`]):
/// 1. Encode pitch → `b̂₀`; derive `K`.
/// 2. Collapse per-harmonic voicing → `b̂₁`.
/// 3. Forward log-magnitude prediction → `T̃_l` (uses `state.prev_l`,
///    `state.prev_m_linear` — must be the previous frame's, not the
///    current).
/// 4. Per-block forward DCT over `T̃` slices → `C̃_{i,k}`.
/// 5. Pull out block means → `R̃_i`; forward DCT to `G̃_1..G̃_6`.
/// 6. Quantize `G̃` → `b̂₂..b̂₇` (Annex E + F).
/// 7. Quantize HOC `C̃_{i,k≥2}` → `b̂₈..b̂_{L+1}` (Annex G).
/// 8. `b̂_{L+2}` is a single sync bit — toggled from `state.prev_sync`.
/// 9. Update `state.prev_m_linear` with the matched-decoder reconstruction
///    of `b` (closed-loop predictor feedback), plus `state.prev_l` and
///    `state.prev_sync`.
pub fn quantize(
    params: &MbeParams,
    state: &mut DecoderState,
) -> Result<[u16; PARAM_MAX], EncodeError> {
    let l = params.harmonic_count();
    let omega_0 = params.omega_0();
    let b0 = encode_pitch(omega_0).ok_or(EncodeError::PitchOutOfRange)?;
    let k = vuv_band_count(l);

    let mut b = [0u16; PARAM_MAX];
    b[0] = u16::from(b0);
    b[1] = collapse_vuv(params.voiced_slice(), k);

    // T̃_l = forward log-magnitude prediction of log₂ M̃_l(0).
    // Index 0 is the virtual M̃_0 = 1, whose log₂ is the 0 already there.
    let mut log_m = [0f32; L_MAX as usize + 2];
    for (log_m, &m) in log_m[1..].iter_mut().zip(params.amplitudes_slice()) {
        // `log₂(0)` is −∞ and it is deliberately left as −∞, despite flowing
        // through `forward_log_prediction` into a block DCT where it
        // contaminates every coefficient of its block.
        //
        // Substituting the half-rate side's finite −1000.0 floor here — the
        // obvious tidy-up — measures worse: `r33 → p25` byte agreement with the
        // reference converter on `sine0_4k` drops from 168 to 90 of 11250, with
        // every other field and stem unchanged. Whatever the reference does
        // with an empty harmonic, −∞ approximates it better than a large
        // negative does.
        *log_m = if m > 0.0 { m.log2() } else { f32::NEG_INFINITY };
    }
    let t = forward_log_prediction(&log_m, l, state);

    // Forward block DCT per block → C̃_{i,k}.
    let blocks = IMBE_BLOCK_LENGTHS[(l - L_MIN) as usize];
    let mut c_matrix = [[0f32; MAX_BLOCK_SIZE]; 6];
    let mut l_offset = 0usize;
    for (row, &j_i) in c_matrix.iter_mut().zip(&blocks) {
        let j_i = usize::from(j_i);
        *row = forward_block_dct(&t[l_offset..l_offset + j_i], j_i);
        l_offset += j_i;
    }

    // Block means R̃_i = C̃_{i,1} → gain DCT → b̂₂..b̂₇.
    let r_i = c_matrix.map(|row| row[0]);
    let g = residuals_to_gain(&r_i);
    b[2..8].copy_from_slice(&encode_gain_dct(&g, l));

    // HOC C̃_{i,k≥2} → b̂₈..b̂_{L+1}.
    disassemble_hoc_matrix(&c_matrix, l, &mut b);

    // Sync bit b̂_{L+2}: toggle.
    let sync = !state.prev_sync;
    b[(l + 2) as usize] = u16::from(sync);

    // Update state for the next frame: prev_m must be the matched-decoder
    // reconstruction of this frame's amplitudes, so the encoder's predictor
    // state evolves in lockstep with what the wire decoder sees (closed-loop
    // predictor feedback).
    // Feeding the raw input amplitudes here instead would diverge after a
    // few frames on synthetic sequences — masked on natural speech because
    // the quantizer is near-lossless there.
    //
    // The reconstruction uses `state` unchanged (still holding the prior
    // frame's `prev_m_linear` and `prev_l`), so it re-runs exactly the
    // inverse pipeline the wire decoder will run on the same bits.
    let m_reconstructed = reconstruct_amplitudes_from_bits(&b, l, state);
    state.advance(&m_reconstructed, l, sync);

    Ok(b)
}

// ---------------------------------------------------------------------------
// V/UV expansion (§1.3.2)
// ---------------------------------------------------------------------------

/// Expand the K-bit voicing word `b̂₁` into per-harmonic V/UV decisions.
///
/// Per BABA-A §1.3.2: each harmonic `l ∈ [1, L]` inherits the V/UV
/// decision of band `k_l` (see [`band_for_harmonic`]). The K bits of
/// `b̂₁` are stored MSB-first (band 1 = bit `K-1`, band K = bit 0)
/// per the §1.4.2 placement order.
///
/// Returns an array sized to `L_MAX`; only entries `0..(l as usize)`
/// are populated, the rest are `false`.
///
/// Panics in debug builds if `l` exceeds `L_MAX` or `k > 12`.
pub fn expand_vuv(b1: u16, l: u8, k: u8) -> [bool; L_MAX as usize] {
    debug_assert!(l <= L_MAX, "L exceeds L_MAX");
    debug_assert!(k > 0 && k <= 12, "K out of range");
    let mut out = [false; L_MAX as usize];
    for harm in 1..=l {
        let band = band_for_harmonic(harm, k); // 1..=K
        let bit_pos = k - band; // band 1 → MSB (bit K-1); band K → LSB (bit 0)
        out[(harm - 1) as usize] = ((b1 >> bit_pos) & 1) == 1;
    }
    out
}

#[cfg(test)]
mod tests;
