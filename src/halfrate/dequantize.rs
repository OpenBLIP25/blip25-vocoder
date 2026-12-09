//! Half-rate AMBE+2 dequantization — `b̂₀..b̂₈ → MbeParams` per
//! TIA-102.BABA-A §2.11–§2.13.
//!
//! These quantizer tables (Annexes L, M, N, O, P, Q, R) and the
//! reconstruction equations are the AMBE+2 codec's normative bit
//! interpretation as published in BABA-A's half-rate sections (the
//! BABA-1 addendum, originally). The spec calls this "Half-Rate
//! Vocoder" rather than "AMBE+2" to dodge the reference's trademark, but
//! the bit rate, frame structure, and quantizer behaviour are AMBE+2
//! in everything but name.
//!
//! Pipeline (mirrors full-rate's `dequantize` but with
//! different quantizer structure):
//!
//! 1. Pitch: `b̂₀` (7 bits) → Annex L lookup → `(L̃, ω̃₀)`.
//! 2. V/UV: `b̂₁` (5 bits) → Annex M codebook → 8-entry vector,
//!    expanded per-harmonic via `k_l = ⌊l · 16 · ω̃₀ / (2π)⌋`
//!    (§2.3.6 Eq. 147, 149).
//! 3. Gain: `b̂₂` (5 bits) → Annex O differential quantizer,
//!    `γ̃(0) = Δ̃_γ + 0.5·γ̃(−1)` (Eq. 168, cross-frame stateful).
//! 4. PRBA: `b̂₃` → Annex P (G̃₂..G̃₄); `b̂₄` → Annex Q (G̃₅..G̃₈);
//!    G̃₁ = 0. Fixed 8-point inverse DCT (Eq. 169) → R̃₁..R̃₈.
//!    Pair-wise split (Eq. 171–178) → C̃_{i, 1..2} for i = 1..4.
//! 5. HOC: `b̂₅..b̂₈` → Annex R placement per Reading #1 of Eq. 179:
//!    `C̃_{i, k} = H̃_{i, k−2}` for `3 ≤ k ≤ min(J̃_i, 6)`, zero-fill
//!    elsewhere. §2.12 admits more than one reading; this is the one
//!    the codec implements.
//! 6. Per-block inverse DCT (Eq. 180–181) — same form as §1.8.4 but
//!    over 4 blocks from Annex N instead of 6 from Annex J.
//! 7. Log-mag prediction (Eq. 182–187) with Γ̃ intercept from Eq. 184
//!    and cross-frame `Λ̃_l(−1)` state (initialized to 1, `L̃(−1) = 15`).
//! 8. Final M̃_l (Eq. 188) with the half-rate-specific voicing
//!    branch: unvoiced harmonics scaled by `(0.2046 / √ω̃₀)`.

use core::f64::consts::{LN_2, PI as PI64, SQRT_2};

use crate::fullrate::dequantize::DecodeError;
use crate::halfrate::frame::{
    PitchEntry, ToneParams, AMBE_BLOCK_LENGTHS, AMBE_GAIN_LEVELS, AMBE_HOC_B5, AMBE_HOC_B6,
    AMBE_HOC_B7, AMBE_HOC_B8, AMBE_PITCH_TABLE, AMBE_PRBA24, AMBE_PRBA58, AMBE_VUV_CODEBOOK,
    AMBE_VUV_CODEBOOK_16, ANNEX_T,
};
use crate::halfrate::priority::{deprioritize, prioritize};
use crate::mbe_params::quantize::{bracket, dct64};
use crate::mbe_params::{MbeParams, L_MAX, L_MIN};

/// Maximum per-block length observed in Annex N (`L̃ = 56` row has
/// `J̃₄ = 17`). Sized generously to cover the full table.
pub const MAX_BLOCK_SIZE: usize = 17;

/// Initial value of `L̃(−1)` for the half-rate decoder (§2.13 Annex A).
/// Differs from full-rate's 30 (§1.8.5).
pub const INIT_PREV_L: u8 = 15;

/// Highest valid half-rate pitch index per Annex L (120 entries,
/// `b̂₀ ∈ [0, 119]`). Values `[120, 127]` indicate tone frames;
/// `[128, 255]` are reserved / error conditions.
pub const PITCH_INDEX_MAX: u8 = 119;

/// `b̂₀` values that mark a silence frame (BABA-A §13.1 Table 14).
pub const SILENCE_B0: core::ops::RangeInclusive<u8> = 124..=125;

/// Harmonic count of a silence frame, BABA-A §13.1 Eq. 144.
pub const SILENCE_L: u8 = 14;

/// Fundamental of a silence frame, `2π/32`, BABA-A §13.1 Eq. 143.
pub const SILENCE_OMEGA_0: f32 = core::f32::consts::PI / 16.0;

/// Cross-frame state for the half-rate decoder.
///
/// Two key differences from [`crate::fullrate::dequantize::DecoderState`]:
/// - `prev_lambda` is stored in **log₂** domain (Λ̃_l(−1)), not linear.
/// - `prev_l` initializes to 15, not 30.
/// - `prev_gamma` carries the Eq. 168 differential-gain state, updated
///   only on voice frames.
#[derive(Clone, Debug)]
pub struct DecoderState {
    /// Previous frame's `Λ̃_l(−1)` in log₂ domain. Index 0 unused —
    /// Eq. 186 says `Λ̃_0(−1) = Λ̃_1(−1)`, so the virtual index 0
    /// reads mirror `Λ̃_1`. Indices `1..=prev_l` populated; reads
    /// beyond `prev_l` clamp to `Λ̃_{prev_l}` (Eq. 187).
    prev_lambda: [f64; L_MAX as usize + 2],
    /// Previous frame's `L̃(−1)`. Init: 15.
    prev_l: u8,
    /// Previous voice frame's reconstructed gain `γ̃(−1)`. Init: 0.
    /// Tone/silence/erasure frames do not update this.
    prev_gamma: f64,
    /// Decode-only: apply the reference `L = 56` / `step = 0x1079` harmonic-grid
    /// override on frames whose `b̂₁` trips [`l56_gate_from_b1`]. Default
    /// `false` keeps the Annex L pitch-table pairing for every frame.
    l56_override: bool,
}

impl DecoderState {
    /// Cold-start state per §2.13 Annex A: `Λ̃_l(−1) = 1` for all l,
    /// `L̃(−1) = 15`, `γ̃(−1) = 0`.
    pub fn new() -> Self {
        Self {
            prev_lambda: [1.0; L_MAX as usize + 2],
            prev_l: INIT_PREV_L,
            prev_gamma: 0.0,
            l56_override: false,
        }
    }

    /// Enable the decode-side `L = 56` / `step = 0x1079` harmonic-grid
    /// override. Default off. See [`l56_gate_from_b1`].
    pub fn set_l56_override(&mut self, on: bool) {
        self.l56_override = on;
    }

    /// Whether the `L = 56` override is active on this state.
    #[inline]
    pub fn l56_override(&self) -> bool {
        self.l56_override
    }

    /// Read `Λ̃_l(−1)` with the §2.13 edge cases:
    /// - `l = 0` returns `Λ̃_1(−1)` (Eq. 186).
    /// - `l > prev_l` returns `Λ̃_{prev_l}(−1)` (Eq. 187).
    fn prev_lambda_at(&self, l: u8) -> f64 {
        if l == 0 {
            return self.prev_lambda[1];
        }
        let idx = (l as usize).min(self.prev_l as usize);
        self.prev_lambda[idx]
    }

    /// The previous frame as harmonic `l_h` of an `l`-harmonic frame sees it
    /// (Eqs. 182–183): the interpolation weight `δ̃` and the two bracketing
    /// previous-frame values `Λ̃_⌊k̃⌋(−1)` and `Λ̃_{⌊k̃⌋+1}(−1)`, where
    /// `k̃ = L̃(−1) · l_h / L̃(0)`.
    fn interpolation(&self, l_h: u8, l: u8) -> (f64, f64, f64) {
        let k_l = f64::from(self.prev_l) * f64::from(l_h) / f64::from(l);
        let k_floor = k_l.floor();
        let delta = k_l - k_floor;
        let log_lo = self.prev_lambda_at(k_floor as u8);
        let log_hi = self.prev_lambda_at(k_floor as u8 + 1);
        (delta, log_lo, log_hi)
    }

    /// The previous frame's `Λ̃` interpolated onto harmonic `l_h` of an
    /// `l`-harmonic frame: `(1 − δ̃) · Λ̃_⌊k̃⌋(−1) + δ̃ · Λ̃_{⌊k̃⌋+1}(−1)`.
    fn interpolated(&self, l_h: u8, l: u8) -> f64 {
        let (delta, log_lo, log_hi) = self.interpolation(l_h, l);
        (1.0 - delta) * log_lo + delta * log_hi
    }

    /// Store a voice frame as the next frame's "previous": `Λ̃_1..Λ̃_l`
    /// (with the tail held at `Λ̃_l`), the harmonic count and the gain.
    fn advance(&mut self, lambda: &[f64; L_MAX as usize + 2], l: u8, gamma: f64) {
        let n = usize::from(l);
        self.prev_lambda[1..=n].copy_from_slice(&lambda[1..=n]);
        self.prev_lambda[n + 1..].fill(lambda[n]);
        self.prev_l = l;
        self.prev_gamma = gamma;
    }

    /// Exposes `L̃(−1)` for diagnostics.
    pub fn previous_l(&self) -> u8 {
        self.prev_l
    }

    /// Exposes `γ̃(−1)` for diagnostics.
    pub fn previous_gamma(&self) -> f64 {
        self.prev_gamma
    }
}

impl Default for DecoderState {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// §1.3.1 half-rate analog — pitch decode via Annex L
// ---------------------------------------------------------------------------

/// Result of decoding a half-rate pitch index. `k` is not carried here
/// because half-rate doesn't have the per-band V/UV structure of full
/// rate — V/UV is codebook-indexed per §2.3.6.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PitchInfo {
    /// Fundamental frequency in radians/sample.
    pub omega_0: f32,
    /// Number of harmonics.
    pub l: u8,
}

/// Decode the 7-bit half-rate pitch index `b̂₀`.
///
/// * `b̂₀ ∈ [0, 119]` → valid voice frame: looked up in
///   [`AMBE_PITCH_TABLE`] to obtain `(L̃, ω̃₀)`.
/// * `b̂₀ ∈ [120, 127]` → tone frame; returns `None` and the caller
///   should switch to the §2.10 tone path.
pub fn decode_pitch(b0: u8) -> Option<PitchInfo> {
    if b0 > PITCH_INDEX_MAX {
        return None;
    }
    let PitchEntry { l, omega_0 } = AMBE_PITCH_TABLE[b0 as usize];
    Some(PitchInfo { omega_0, l })
}

// ---------------------------------------------------------------------------
// The `L = 56` harmonic-grid override
// ---------------------------------------------------------------------------

/// Harmonic count used when [`l56_gate_from_b1`] fires.
pub const L56_L: u8 = 56;

/// Fundamental-frequency step used when [`l56_gate_from_b1`] fires, in the
/// reference decoder's Q19-cycles-per-sample units: `ω₀ · 2¹⁹ / 2π`.
/// Deliberately outside the Annex L pitch table's range.
pub const L56_STEP: i16 = 0x1079;

/// `ω₀` implied by [`L56_STEP`]: `0x1079 · 2π / 2¹⁹` ≈ 64.35 Hz at 8 kHz.
pub(crate) const L56_OMEGA_0: f32 = 0.050_537_48;

/// Does this frame's `b̂₁` select the `L = 56` harmonic grid?
///
/// The reference decoder does **not** always pair `L` and `ω₀` through the Annex L
/// pitch table. Before the lookup it inspects the V/UV codeword's per-band
/// codes and, on a structural condition, substitutes a fixed dense grid of
/// `L = 56` harmonics at `ω₀ =` [`L56_OMEGA_0`] regardless of `b̂₀`.
///
/// The condition is *not* a numeric threshold on `b̂₁`: it fires exactly when
/// **no band carries code 1** and **at least one band carries code 2**, i.e.
/// when the codeword's voicing information is expressed entirely in the third
/// per-band state. Over the 32 rows of [`AMBE_VUV_CODEBOOK_16`] that predicate
/// happens to select `b̂₁ ∈ {18..=31}`, so the gate is easy to mistake for a
/// `b̂₁ ≥ 18` threshold. That range is an emergent property of the codebook's
/// ordering, not the mechanism — do not reimplement it as a comparison.
///
/// Both halves of the override are required: applying `L = 56` while keeping
/// the pitch table's own `ω₀` moves the harmonic sampling of the spectrum
/// without moving the grid it is read on, and measures far worse than not
/// applying the override at all.
///
/// Gated off by default; see [`DecoderState::set_l56_override`].
#[inline]
pub fn l56_gate_from_b1(b1: u8) -> bool {
    let cb = match AMBE_VUV_CODEBOOK_16.get(b1 as usize) {
        Some(c) => c,
        None => return false,
    };
    !cb.iter().any(|&c| c & 1 != 0) && cb.iter().any(|&c| c & 2 != 0)
}

// ---------------------------------------------------------------------------
// §2.3.6 — V/UV codebook expansion
// ---------------------------------------------------------------------------

/// Expand the 5-bit `b̂₁` V/UV codebook index into per-harmonic
/// decisions per Eq. 147/149: `j_l = ⌊l · 16 · ω̃₀ / (2π)⌋`, clamped
/// to `[0, 7]`; `v̄_l = v_{j_l}(b̂₁)`.
///
/// Returns an `[bool; L_MAX]` with entries `0..(l as usize)` populated.
pub fn expand_vuv(b1: u8, omega_0: f32, l: u8) -> [bool; L_MAX as usize] {
    debug_assert!(b1 < 32, "b̂₁ is a 5-bit index");
    debug_assert!(l <= L_MAX);
    let omega_0 = f64::from(omega_0);
    let mut out = [false; L_MAX as usize];

    let codebook = &AMBE_VUV_CODEBOOK[b1 as usize];
    for l_h in 1..=l {
        let j = (f64::from(l_h) * 16.0 * omega_0 / (2.0 * PI64)).floor() as i32;
        let j = j.clamp(0, 7) as usize;
        out[(l_h - 1) as usize] = codebook[j];
    }
    out
}

// ---------------------------------------------------------------------------
// §2.11 — Gain + PRBA decomposition
// ---------------------------------------------------------------------------

/// Decode the 5-bit gain index per Eq. 168:
/// `γ̃(0) = Δ̃_γ + 0.5 · γ̃(−1)` with `Δ̃_γ = AMBE_GAIN_QUANTIZER[b̂₂]`.
pub fn decode_gain(b2: u8, prev_gamma: f64) -> f64 {
    debug_assert!(b2 < 32);
    f64::from(AMBE_GAIN_LEVELS[b2 as usize]) + 0.5 * prev_gamma
}

/// Combine the two-stage PRBA codebooks into the 8-element G̃ vector.
/// `G̃₁ = 0` per §2.11 Stage 2 ("discarded at encoder per §13.3.1").
/// `G̃₂..G̃₄` come from [`AMBE_PRBA24`]; `G̃₅..G̃₈` from [`AMBE_PRBA58`].
pub fn decode_prba_vector(b3: u16, b4: u8) -> [f64; 8] {
    debug_assert!(b3 < 512 && b4 < 128);
    let p = AMBE_PRBA24[b3 as usize];
    let q = AMBE_PRBA58[b4 as usize];
    [
        0.0,
        f64::from(p[0]),
        f64::from(p[1]),
        f64::from(p[2]),
        f64::from(q[0]),
        f64::from(q[1]),
        f64::from(q[2]),
        f64::from(q[3]),
    ]
}

/// Apply the fixed 8-point inverse DCT (Eq. 169–170) to the
/// transformed PRBA vector `G̃₁..G̃₈`, producing `R̃₁..R̃₈`.
pub fn prba_to_residuals(g: &[f64; 8]) -> [f64; 8] {
    let mut r = [0f64; 8];
    dct64::inverse(g, &mut r);
    r
}

/// Pair-wise split (Eq. 171–178) of `R̃₁..R̃₈` into per-block
/// `(C̃_{i,1}, C̃_{i,2})` for `i = 1..=4`.
pub fn pair_split(r: &[f64; 8]) -> [(f64, f64); 4] {
    // Eq. 172 weight: √2 / 4 = 1 / (2·√2).
    let w = SQRT_2 / 4.0;
    [
        ((r[0] + r[1]) / 2.0, w * (r[0] - r[1])),
        ((r[2] + r[3]) / 2.0, w * (r[2] - r[3])),
        ((r[4] + r[5]) / 2.0, w * (r[4] - r[5])),
        ((r[6] + r[7]) / 2.0, w * (r[6] - r[7])),
    ]
}

// ---------------------------------------------------------------------------
// §2.12 — HOC placement (Reading #1)
// ---------------------------------------------------------------------------

/// Populate the 4-block DCT coefficient matrix `C̃_{i, k}` for the
/// half-rate decoder. Block means and `k=2` come from the PRBA
/// pair-split; `k=3..min(J̃_i, 6)` come from Annex R (Reading #1 of
/// Eq. 179); everything else is zero.
///
/// Returns a 4×`MAX_BLOCK_SIZE` matrix; only `[i][0..J̃_i]`
/// is meaningful.
pub fn assemble_hoc_matrix(
    pair: &[(f64, f64); 4],
    b5: u8,
    b6: u8,
    b7: u8,
    b8: u8,
    blocks: &[u8; 4],
) -> [[f64; MAX_BLOCK_SIZE]; 4] {
    debug_assert!(b5 < 32 && b6 < 16 && b7 < 16 && b8 < 8);
    let hoc: [[f32; 4]; 4] = [
        AMBE_HOC_B5[b5 as usize],
        AMBE_HOC_B6[b6 as usize],
        AMBE_HOC_B7[b7 as usize],
        AMBE_HOC_B8[b8 as usize],
    ];
    let mut c = [[0f64; MAX_BLOCK_SIZE]; 4];
    for i in 0..4 {
        c[i][0] = pair[i].0; // C̃_{i,1} — block mean
        c[i][1] = pair[i].1; // C̃_{i,2} — first non-mean
        let j_i = blocks[i] as usize;
        // Reading #1: k = 3..=min(J̃_i, 6) → H̃_{i, k-2}.
        // 1-based k maps to 0-based index (k-1); H̃ array is 0-indexed
        // 0..=3 corresponding to 1-based (k-2)=1..=4.
        let k_max = j_i.min(6);
        for k in 3..=k_max {
            c[i][k - 1] = f64::from(hoc[i][k - 3]);
        }
    }
    c
}

// ---------------------------------------------------------------------------
// §2.13 — Per-block inverse DCT + log-mag reconstruction
// ---------------------------------------------------------------------------

/// Per-block inverse DCT (Eq. 180–181) with concatenation into `T̃_l`
/// for `l = 1..=L̃`. This is the §1.8.4 form but over four half-rate
/// blocks from Annex N rather than the six full-rate blocks from
/// Annex J.
pub fn inverse_block_dct(
    c: &[[f64; MAX_BLOCK_SIZE]; 4],
    blocks: &[u8; 4],
) -> [f64; L_MAX as usize] {
    let mut t = [0f64; L_MAX as usize];
    let mut l_offset = 0usize;
    for (row, &j_i) in c.iter().zip(blocks) {
        let j_i = usize::from(j_i);
        dct64::inverse(&row[..j_i], &mut t[l_offset..]);
        l_offset += j_i;
    }
    t
}

/// Apply the half-rate log-magnitude prediction (Eq. 182–187) to
/// produce `Λ̃_l(0)` for `l = 1..=L̃`. Returns an array sized to
/// `L_MAX + 2`; index 0 unused, indices `1..=l` hold the log₂-domain
/// magnitudes.
pub fn apply_log_prediction(
    t: &[f64; L_MAX as usize],
    l: u8,
    gamma: f64,
    state: &DecoderState,
) -> [f64; L_MAX as usize + 2] {
    let mut lambda = [0f64; L_MAX as usize + 2];
    let l_curr = f64::from(l);

    // Γ̃ = γ̃(0) − 0.5·log₂(L̃) − (1/L̃)·Σ T̃_λ  (Eq. 184)
    let t_sum: f64 = t[..l as usize].iter().sum();
    let gamma_intercept = gamma - 0.5 * l_curr.log2() - t_sum / l_curr;

    // Global mean of the predictor terms.
    let mut mean_sum = 0f64;
    for lambda_idx in 1..=l {
        mean_sum += state.interpolated(lambda_idx, l);
    }
    let mean = mean_sum / l_curr;

    // Per-harmonic reconstruction with +Γ̃ intercept.
    for l_h in 1..=l {
        let (delta, log_lo, log_hi) = state.interpolation(l_h, l);
        lambda[l_h as usize] =
            t[(l_h - 1) as usize] + 0.65 * (1.0 - delta) * log_lo + 0.65 * delta * log_hi
                - 0.65 * mean
                + gamma_intercept;
    }
    lambda
}

/// Convert `Λ̃_l(0)` to linear `M̃_l` per Eq. 188:
/// voiced → `exp(ln 2 · Λ̃_l)`; unvoiced → `(0.2046/√ω̃₀) · exp(ln 2 · Λ̃_l)`.
///
/// The unvoiced rescale is half-rate-specific (no analog in full-rate
/// Eq. 79).
pub fn compute_m_tilde(
    lambda: &[f64; L_MAX as usize + 2],
    voiced: &[bool],
    omega_0: f32,
) -> [f32; L_MAX as usize] {
    let l = voiced.len();
    debug_assert!(l <= L_MAX as usize);
    let mut m = [0f32; L_MAX as usize];
    let uv_scale = 0.2046 / f64::from(omega_0).sqrt();
    for l_h in 1..=l {
        let linear = (LN_2 * lambda[l_h]).exp();
        m[l_h - 1] = if voiced[l_h - 1] {
            linear as f32
        } else {
            (uv_scale * linear) as f32
        };
    }
    m
}

// ---------------------------------------------------------------------------
// Top-level half-rate dequantization
// ---------------------------------------------------------------------------

/// Run the half-rate dequantization pipeline end-to-end:
/// `(û₀..û₃, state) → MbeParams`.
///
/// Voice frames (`b̂₀ ≤ 119`) take `(L̃, ω̃₀)` from Annex L and their
/// voicing from `b̂₁`. Silence frames (`b̂₀ ∈ [124, 125]`) take the fixed
/// §13.1 Eq. 143–145 values — `ω̃₀ = 2π/32`, `L̃ = 14`, every band
/// unvoiced, `b̂₁` ignored — and decode their spectral amplitudes through
/// the same §13.4 procedure. A voice frame advances the decoder state; a
/// silence frame reads it and leaves it alone, because BABA-A defines
/// `γ̃(−1)` (§13.4.1) and `Λ̃_l(−1)` (after Eq. 185) as those of the last
/// voice frame. Use [`is_silence_frame`] to tell the two apart.
///
/// Returns `DecodeError::BadPitch` for any other `b̂₀` — erasure
/// (`[120, 123]`) or the tone range, whose frames use the §16.2 layout
/// rather than this one (see [`decode_to_params`]).
pub fn dequantize(u: &[u16; 4], state: &mut DecoderState) -> Result<MbeParams, DecodeError> {
    let b = deprioritize(u);
    let b0 = b[0] as u8;
    let silence = SILENCE_B0.contains(&b0);
    let (l, omega_0, voiced) = if silence {
        (SILENCE_L, SILENCE_OMEGA_0, [false; L_MAX as usize])
    } else {
        let pitch = decode_pitch(b0).ok_or(DecodeError::BadPitch)?;
        let b1 = b[1] as u8;

        // The `L = 56` override is applied AFTER the pitch lookup on purpose.
        // Testing the gate first sends tone/erasure `b̂₀ ≥ 120` frames down the
        // speech path, which collapses tones to silence. The tone path here
        // matches the reference to within 0.61 dB and must keep priority over
        // the override.
        let (l, omega_0) = if state.l56_override && l56_gate_from_b1(b1) {
            (L56_L, L56_OMEGA_0)
        } else {
            (pitch.l, pitch.omega_0)
        };
        (l, omega_0, expand_vuv(b1, omega_0, l))
    };

    let b2 = b[2] as u8;
    let gamma = decode_gain(b2, state.prev_gamma);

    let g = decode_prba_vector(b[3], b[4] as u8);
    let r = prba_to_residuals(&g);
    let pair = pair_split(&r);

    let blocks = AMBE_BLOCK_LENGTHS[(l - L_MIN) as usize];
    let c = assemble_hoc_matrix(
        &pair, b[5] as u8, b[6] as u8, b[7] as u8, b[8] as u8, &blocks,
    );

    let t = inverse_block_dct(&c, &blocks);
    let lambda = apply_log_prediction(&t, l, gamma, state);
    let m_tilde = compute_m_tilde(&lambda, &voiced[..l as usize], omega_0);

    let params = MbeParams::new(omega_0, l, &voiced[..l as usize], &m_tilde[..l as usize])
        .map_err(DecodeError::InvalidParams)?;

    // Voice frame — γ̃ and Λ̃ both advance. A silence frame predicts from
    // the state but does not become anyone's previous frame.
    if !silence {
        state.advance(&lambda, l, gamma);
    }

    Ok(params)
}

// ===========================================================================
// Half-rate encoder (forward / quantize path) — symmetric to the decoder
// blocks above. References: inverse of §2.11 Eq. 168–178 pair-sum/DCT,
// inverse of §2.12 HOC placement (Reading #1), inverse of §2.13 Eq. 182–188.
// ===========================================================================

/// Encode a fundamental frequency to a 7-bit half-rate pitch index by
/// argmin over [`AMBE_PITCH_TABLE`]. The table is monotone decreasing
/// in ω̃₀, so we binary-search.
///
/// This nearest-neighbour rule is the one [`quantize`] and the rate
/// converter use. It is not the reference encoder's rule: see
/// [`encode_pitch_reference`], against which this returns the same index or
/// exactly one lower.
///
/// Returns `None` if `omega_0` is not in the table's range.
pub(crate) fn encode_pitch(omega_0: f32) -> Option<u8> {
    if !(omega_0.is_finite()) || omega_0 <= 0.0 {
        return None;
    }
    let target = f64::from(omega_0);
    let (first, last) = (
        f64::from(AMBE_PITCH_TABLE[0].omega_0),
        f64::from(AMBE_PITCH_TABLE[AMBE_PITCH_TABLE.len() - 1].omega_0),
    );
    if target > first * 1.000001 || target < last * 0.999999 {
        return None;
    }

    // The table is monotone decreasing: `lo` is the last entry ≥ target.
    let (lo, hi) = bracket(AMBE_PITCH_TABLE.len() - 1, |i| {
        f64::from(AMBE_PITCH_TABLE[i].omega_0) >= target
    });
    // Pick whichever of `lo`, `hi` is closer.
    let d_lo = (target - f64::from(AMBE_PITCH_TABLE[lo].omega_0)).abs();
    let d_hi = (target - f64::from(AMBE_PITCH_TABLE[hi].omega_0)).abs();
    Some(if d_hi < d_lo { hi as u8 } else { lo as u8 })
}

/// Quantize `ω̃₀` to a 7-bit `b̂₀` index using the **closed-form floor rule**
/// observed in the reference, rather than a nearest-neighbour search of
/// [`AMBE_PITCH_TABLE`].
///
/// Given the pitch period `P = 2π/ω̃₀` in 8 kHz samples:
///
/// ```text
/// t  = floor(4096 · log2(P))
/// b0 = clamp( ((t − 17661) · 240) div 21668 − 120,  0, 119 )
/// ```
///
/// This is arithmetic, not table data: it *reproduces* all 120 Annex L rows
/// exactly (see `reference_pitch_quantizer_reproduces_annex_l`), so it carries no
/// codebook dependence.
///
/// # Why this differs from [`encode_pitch`]
///
/// [`encode_pitch`] picks the nearest Annex L reconstruction point, which
/// assumes the decision boundary sits at the midpoint between adjacent table
/// entries. It does not: the reconstruction point sits at roughly **78% of the
/// way through its own decision cell**. The two rules therefore disagree on
/// ~26% of uniformly drawn ω̃₀, and — because the asymmetry is one-sided —
/// **every disagreement is `encode_pitch` returning exactly one index too low**
/// (see `reference_pitch_quantizer_divergence_is_one_sided`).
///
/// Returns `None` outside the representable band, matching [`encode_pitch`].
pub fn encode_pitch_reference(omega_0: f32) -> Option<u8> {
    if !omega_0.is_finite() || omega_0 <= 0.0 {
        return None;
    }
    let target = f64::from(omega_0);
    let (first, last) = (
        f64::from(AMBE_PITCH_TABLE[0].omega_0),
        f64::from(AMBE_PITCH_TABLE[AMBE_PITCH_TABLE.len() - 1].omega_0),
    );
    if target > first * 1.000_001 || target < last * 0.999_999 {
        return None;
    }

    // Unit convention, and it is a trap worth spelling out.
    //
    // Annex L is published in *cycles/sample*; `AMBE_PITCH_TABLE` holds
    // *rad/sample* (2π×). The reference rule's constant 17661 is fitted
    // against `2π / ω₀_cycles`, i.e. 2π× the true pitch period — so feeding
    // it the true period `2π/ω₀_rad` is off by a factor of 2π and reproduces
    // 1/120 rows instead of 120/120.
    //
    // Expressed from rad/sample, the argument the constant expects is
    //   2π / (ω₀_rad / 2π) = 4π² / ω₀_rad.
    //
    // (The source spec's prose calls this "the pitch period in 8 kHz samples",
    // which contradicts its own verification script. The script is the part
    // that reproduces Annex L, so the script wins. Either way this stays a
    // pure closed form over the public table — no codebook dependence.)
    let scaled_period = 4.0 * PI64 * PI64 / target;
    let t = (4096.0 * scaled_period.log2()).floor() as i64;
    // `div_euclid` gives floor division, matching the reference on negative
    // numerators; within the valid band trunc and floor agree on all 120 rows.
    let b0 = ((t - 17_661) * 240).div_euclid(21_668) - 120;
    Some(b0.clamp(0, 119) as u8)
}

/// Encode per-harmonic voicing decisions into a 5-bit Annex M
/// codebook index (`b̂₁`) per §2.3.6 inverse.
///
/// Strategy: first bin each harmonic into one of the 8 codebook slots
/// using the same `j_l = ⌊l · 16 · ω̃₀ / (2π)⌋` rule the decoder uses;
/// take the majority vote (tie → voiced) for each **active** slot.
/// Inactive slots (no harmonic landed there) are "don't care" in the
/// argmin — a legitimate decoder interpretation since the decoder only
/// consults `codebook[b̂₁][j_l]` at the active `j_l` values.
///
/// This means rows that agree on the active slots but differ on the
/// inactive ones are indistinguishable; the encoder breaks such ties
/// by picking the lowest codebook index.
///
/// **Roundtrip note.** Because of the don't-care semantics, only
/// codebook rows whose active-slot pattern is unique in the codebook
/// (or that are the lowest-indexed row with that pattern) round-trip
/// bit-exact. Row 0 (all voiced) is always the lowest such row; other
/// rows may not.
pub(crate) fn encode_vuv(voiced: &[bool], omega_0: f32) -> u8 {
    let omega_0 = f64::from(omega_0);
    let mut voted = [0i32; 8]; // +1 voiced, −1 unvoiced, summed per slot
    let mut active = [false; 8];
    for (i, &v) in voiced.iter().enumerate() {
        let l_h = (i + 1) as f64;
        let j = (l_h * 16.0 * omega_0 / (2.0 * PI64)).floor() as i32;
        let j = j.clamp(0, 7) as usize;
        voted[j] += if v { 1 } else { -1 };
        active[j] = true;
    }
    let mut best_idx = 0u8;
    let mut best_d = u32::MAX;
    for (idx, row) in AMBE_VUV_CODEBOOK.iter().enumerate() {
        let mut d = 0u32;
        for k in 0..8 {
            if active[k] {
                // Active slot: target is voted-voiced if vote ≥ 0.
                let target_k = voted[k] >= 0;
                if row[k] != target_k {
                    d += 1;
                }
            }
            // Inactive slot: don't-care, contributes 0.
        }
        if d < best_d {
            best_d = d;
            best_idx = idx as u8;
        }
    }
    best_idx
}

/// Encode a raw Δ̃_γ (differential gain) to a 5-bit Annex O index by
/// nearest-neighbour argmin. Annex O is strictly monotone increasing
/// so binary search works. Ties go low.
pub(crate) fn encode_gain(delta_gamma: f64) -> u8 {
    if delta_gamma <= f64::from(AMBE_GAIN_LEVELS[0]) {
        return 0;
    }
    let last = AMBE_GAIN_LEVELS.len() - 1;
    if delta_gamma >= f64::from(AMBE_GAIN_LEVELS[last]) {
        return last as u8;
    }
    let (lo, hi) = bracket(last, |i| f64::from(AMBE_GAIN_LEVELS[i]) <= delta_gamma);
    let d_lo = (delta_gamma - f64::from(AMBE_GAIN_LEVELS[lo])).abs();
    let d_hi = (f64::from(AMBE_GAIN_LEVELS[hi]) - delta_gamma).abs();
    if d_hi < d_lo {
        hi as u8
    } else {
        lo as u8
    }
}

/// Inverse of [`pair_split`] — encoder Eq. 159–160 from BABA-A §13.3.1.
/// Given per-block `(C̃_{i,1}, C̃_{i,2})`, produce `R̃₁..R̃₈`.
pub(crate) fn pair_join(pair: &[(f64, f64); 4]) -> [f64; 8] {
    let mut r = [0f64; 8];
    for i in 0..4 {
        let (mean, k2) = pair[i];
        r[2 * i] = mean + SQRT_2 * k2;
        r[2 * i + 1] = mean - SQRT_2 * k2;
    }
    r
}

/// Forward 8-point DCT — inverse of [`prba_to_residuals`], producing
/// the transformed PRBA vector `G̃₁..G̃₈` from `R̃₁..R̃₈`. Uniform `1/8`
/// forward factor per the asymmetric DCT pairing (no α weighting —
/// that lives on the inverse side per §1.8.3 / disambiguations §9).
pub(crate) fn residuals_to_prba(r: &[f64; 8]) -> [f64; 8] {
    let mut g = [0f64; 8];
    dct64::forward_sums(r, &mut g);
    for g_m in &mut g {
        *g_m /= 8.0;
    }
    g
}

/// Find the closest entry in an N×K vector quantizer codebook to
/// `target`. Returns the codebook index.
fn vq_nearest<const K: usize>(target: &[f64; K], book: &[[f32; K]]) -> usize {
    vq_nearest_dim(target, book, K)
}

/// As [`vq_nearest`], but scoring only the leading `dim` dimensions.
///
/// The codebook rows keep their full width `K` — only the *search* is
/// narrowed. This matters when the source vector carries fewer than `K`
/// meaningful coefficients: scoring the absent tail against the codebook
/// biases selection toward rows with small trailing entries, because those
/// rows happen to sit closer to the zero-fill. Ties resolve to the lowest
/// index (strict `<`), which is first-min-wins.
fn vq_nearest_dim<const K: usize>(target: &[f64; K], book: &[[f32; K]], dim: usize) -> usize {
    let dim = dim.min(K);
    let mut best_idx = 0usize;
    let mut best_d = f64::INFINITY;
    for (idx, row) in book.iter().enumerate() {
        let mut d = 0f64;
        for k in 0..dim {
            let e = target[k] - f64::from(row[k]);
            d += e * e;
        }
        if d < best_d {
            best_d = d;
            best_idx = idx;
        }
    }
    best_idx
}

/// Quantize the PRBA vector `G̃₁..G̃₈` into the two VQ indices
/// `(b̂₃, b̂₄)`. `G̃₁` is always discarded at the encoder per §13.3.1
/// (it's reconstructed as 0 at the decoder), so only `G̃₂..G̃₈` are used.
pub(crate) fn quantize_prba(g: &[f64; 8]) -> (u16, u8) {
    let g24: [f64; 3] = [g[1], g[2], g[3]];
    let g58: [f64; 4] = [g[4], g[5], g[6], g[7]];
    let b3 = vq_nearest(&g24, &AMBE_PRBA24) as u16;
    let b4 = vq_nearest(&g58, &AMBE_PRBA58) as u8;
    (b3, b4)
}

/// Quantize the per-block HOC coefficients `C̃_{i, 3..=6}` for one
/// block to its Annex R codebook index. For blocks with `J̃_i < 3`
/// there are no HOCs to encode — returns 0.
///
/// The search is narrowed to the `dim = min(J̃_i − 2, 4)` dimensions the block
/// actually carries, matching [`assemble_hoc_matrix`], which reconstructs
/// `C̃_{i,k}` only for `k = 3..=min(J̃_i, 6)` and leaves the rest of the
/// codebook row unread. Scoring the unread tail against a zero-filled target
/// would bias selection toward rows whose trailing entries happen to be small,
/// so the encoder would answer a question the decoder never asks — and, being an
/// encode-only bias, the disagreement survives a decode/re-encode round trip.
/// The engine's amplitude quantizer narrows the same way: it derives
/// `coeffs = lens[k] - 2`, clamps it with `if coeffs > 4 { 4 } else { coeffs }`,
/// and passes that as the dimension count of its nearest-neighbour search over a
/// stride-4 codebook, copying back only that many entries.
fn quantize_hoc_block(c_block: &[f64; MAX_BLOCK_SIZE], j_i: u8, book: &[[f32; 4]]) -> u8 {
    if j_i < 3 {
        return 0;
    }
    // We encode C̃_{i,3..=min(J̃_i, 6)} → H̃_{i, 1..=(min-2)}.
    let k_max = j_i.min(6) as usize;
    let mut target = [0f64; 4];
    // C̃_{i,k} at 0-based index (k-1) → H̃_{i, k-2} at 0-based (k-3).
    target[..k_max - 2].copy_from_slice(&c_block[2..k_max]);
    vq_nearest_dim(&target, book, k_max - 2) as u8
}

/// Populate `(b̂₅..b̂₈)` from the per-block HOC coefficients.
pub(crate) fn quantize_hoc_all(
    c: &[[f64; MAX_BLOCK_SIZE]; 4],
    blocks: &[u8; 4],
) -> (u8, u8, u8, u8) {
    (
        quantize_hoc_block(&c[0], blocks[0], &AMBE_HOC_B5),
        quantize_hoc_block(&c[1], blocks[1], &AMBE_HOC_B6),
        quantize_hoc_block(&c[2], blocks[2], &AMBE_HOC_B7),
        quantize_hoc_block(&c[3], blocks[3], &AMBE_HOC_B8),
    )
}

/// Forward per-block DCT — inverse of [`inverse_block_dct`].
/// Uses uniform `1/J̃_i` factor per the asymmetric DCT pairing.
/// Reads `T̃_l` concatenated across `l = 1..=L̃`, partitions into 4
/// blocks per Annex N, and produces `C̃_{i, k}` for each.
pub fn forward_block_dct(
    t: &[f64; L_MAX as usize],
    blocks: &[u8; 4],
) -> [[f64; MAX_BLOCK_SIZE]; 4] {
    let mut c = [[0f64; MAX_BLOCK_SIZE]; 4];
    let mut l_offset = 0usize;
    for (row, &j_i) in c.iter_mut().zip(blocks) {
        let j_i = usize::from(j_i);
        let inv_j = 1.0 / j_i as f64;
        dct64::forward_sums(&t[l_offset..l_offset + j_i], row);
        for c_k in &mut row[..j_i] {
            *c_k *= inv_j;
        }
        l_offset += j_i;
    }
    c
}

/// Forward log-magnitude prediction — inverse of
/// [`apply_log_prediction`]. Given the target `Λ̃_l(0)`
/// values and the previous-frame state, produce `T̃_l` values that
/// the decoder will reconstruct back into `Λ̃_l(0)`.
///
/// The encoder chooses `T̃` to have **zero mean** (the simplest of
/// the infinite valid `T̃` families under Eq. 185; any choice with
/// mean `m_T` just offsets `Γ̃` by `−m_T`). With `mean(T̃) = 0` the
/// encoder gain is simply `γ̃(0) = 0.5·log₂(L̃) + mean(Λ̃)`.
pub(crate) fn forward_log_prediction(
    lambda: &[f64; L_MAX as usize + 2],
    l: u8,
    state: &DecoderState,
) -> ([f64; L_MAX as usize], f64) {
    let l_curr = f64::from(l);

    // Predictor terms (same linear interpolation as the decoder).
    let mut pred = [0f64; L_MAX as usize];
    let mut mean_pred = 0f64;
    for l_h in 1..=l {
        let p = state.interpolated(l_h, l);
        pred[(l_h - 1) as usize] = p;
        mean_pred += p;
    }
    mean_pred /= l_curr;

    // Target mean of Λ̃ sets γ̃(0) directly.
    let mut mean_lambda = 0f64;
    for l_h in 1..=l {
        mean_lambda += lambda[l_h as usize];
    }
    mean_lambda /= l_curr;
    let gamma = mean_lambda + 0.5 * l_curr.log2();
    // With mean(T̃) = 0, Γ̃ = mean(Λ̃) - mean(T̃) = mean(Λ̃).
    let gamma_intercept = mean_lambda;

    // T̃_l = Λ̃_l − 0.65·pred_l + 0.65·mean_pred − Γ̃.
    let mut t = [0f64; L_MAX as usize];
    for l_h in 1..=l {
        let idx = (l_h - 1) as usize;
        t[idx] = lambda[l_h as usize] - 0.65 * pred[idx] + 0.65 * mean_pred - gamma_intercept;
    }
    (t, gamma)
}

/// Convert linear `M̃_l` back to log₂-domain `Λ̃_l` per the inverse
/// of Eq. 188. The unvoiced rescale factor `(0.2046/√ω̃₀)` is removed
/// so `Λ̃_l` reflects the *pre-voicing-scale* log-magnitude.
pub(crate) fn m_tilde_to_lambda(
    m_tilde: &[f32],
    voiced: &[bool],
    omega_0: f32,
) -> [f64; L_MAX as usize + 2] {
    let l = m_tilde.len();
    debug_assert_eq!(voiced.len(), l);
    let mut lambda = [0f64; L_MAX as usize + 2];
    let uv_scale = 0.2046 / f64::from(omega_0).sqrt();
    for i in 0..l {
        let m = f64::from(m_tilde[i]);
        if m <= 0.0 {
            // log₂(0) is -∞; clamp to a very small value to avoid
            // NaNs. Zero amplitude frames are unusual for voiced MBE.
            lambda[i + 1] = -1000.0;
        } else {
            let linear = if voiced[i] { m } else { m / uv_scale };
            lambda[i + 1] = linear.log2();
        }
    }
    lambda
}

/// Top-level half-rate encoder: `(MbeParams, &mut state) → û₀..û₃`.
///
/// Mirrors [`dequantize`] exactly. The encoder uses the same
/// `DecoderState` that the decoder would — on successful
/// encode, state advances exactly as the decoder would advance after
/// re-parsing the produced bits, keeping encoder and decoder
/// synchronized for multi-frame bit-exact roundtrips.
pub fn quantize(params: &MbeParams, state: &mut DecoderState) -> Result<[u16; 4], DecodeError> {
    let l = params.harmonic_count();
    let omega_0 = params.omega_0();

    let b0 = encode_pitch(omega_0).ok_or(DecodeError::BadPitch)? as u16;

    let voiced_slice = params.voiced_slice();
    let b1 = u16::from(encode_vuv(voiced_slice, omega_0));

    // Target Λ̃_l from linear M̃_l, then forward log-mag prediction.
    let lambda = m_tilde_to_lambda(params.amplitudes_slice(), voiced_slice, omega_0);
    let (t, gamma) = forward_log_prediction(&lambda, l, state);

    // Quantize gain: Δ̃_γ = γ̃(0) − 0.5·γ̃(−1); argmin over Annex O.
    let delta_gamma = gamma - 0.5 * state.prev_gamma;
    let b2 = u16::from(encode_gain(delta_gamma));

    // Forward block DCT → C̃_{i,k}.
    let blocks = AMBE_BLOCK_LENGTHS[(l - L_MIN) as usize];
    let c = forward_block_dct(&t, &blocks);

    // Pair-join block means + k=2 → R̃₁..R̃₈.
    let pair: [(f64, f64); 4] = core::array::from_fn(|i| (c[i][0], c[i][1]));
    let r = pair_join(&pair);

    // Forward 8-point DCT → G̃₁..G̃₈. G̃₁ is discarded; quantize G̃₂..G̃₈.
    let g = residuals_to_prba(&r);
    let (b3, b4) = quantize_prba(&g);

    // HOC VQ per block.
    let (b5, b6, b7, b8) = quantize_hoc_all(&c, &blocks);

    // Prioritize b̂₀..b̂₈ into û₀..û₃.
    let u = prioritize(&[
        b0,
        b1,
        b2,
        b3,
        u16::from(b4),
        u16::from(b5),
        u16::from(b6),
        u16::from(b7),
        u16::from(b8),
    ]);

    // State advance — mirror the decoder's updates so encoder and
    // decoder stay in lockstep frame-by-frame. γ̃ advances on the
    // *quantized* value, not the target, so a decoder re-parsing the
    // produced bits sees the same state.
    let delta_gamma_q = f64::from(AMBE_GAIN_LEVELS[b2 as usize]);
    let gamma_q = delta_gamma_q + 0.5 * state.prev_gamma;
    // Λ̃, by contrast, is stored as the *target*, not the decoder's
    // reconstruction of the emitted bits, on the assumption that
    // gain/PRBA/HOC quantization is near-identity.
    state.advance(&lambda, l, gamma_q);

    Ok(u)
}

// ---------------------------------------------------------------------------
// §2.10 — Tone frame dispatch, parsing, and MBE-bridge synthesis
// ---------------------------------------------------------------------------

/// Annex T sinusoidal-amplitude scale factor per §2.10.3 Eq. 209.
/// `M̃_l = 16384 · 10^{0.03555·(A_D − 127)}` at the tone's harmonic
/// indices.
pub const TONE_AMPLITUDE_PEAK: f64 = 16384.0;

/// `log10` exponent multiplier in Eq. 209 — 0.711 dB/step in linear form.
pub const TONE_AMPLITUDE_EXPONENT_STEP: f64 = 0.03555;

/// Classification of a received half-rate frame prior to MBE decode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FrameKind {
    /// Normal voice frame — dequantize per §2.11–§2.13. Also a silence
    /// frame (§13.1 Table 14, `b̂₀ ∈ [124, 125]`), which has the voice
    /// frame's bit layout and goes through the same [`dequantize`] with the
    /// fixed Eq. 143–145 parameters; [`is_silence_frame`] tells them apart.
    Voice,
    /// Tone frame per §2.10 — parse ID/amplitude and synthesize via
    /// the MBE bridge.
    Tone,
    /// Erasure per §13.1 Table 14 (`b̂₀ ∈ [120, 123]`), or a tone-range
    /// `b̂₀` without the tone signature. Decoder should repeat the
    /// previous frame per §14.6.
    Erasure,
}

/// Bits extracted from a tone frame per §2.10.2.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ToneFrameFields {
    /// 8-bit tone ID (`I_D`).
    pub id: u8,
    /// 7-bit log-amplitude (`A_D ∈ [0, 127]`).
    pub amplitude: u8,
}

/// Parsed half-rate frame.
#[derive(Clone, Debug)]
pub enum Decoded {
    /// Normal voice frame with reconstructed [`MbeParams`], or a silence
    /// frame: the §13.1 Eq. 143–145 parameters with spectral amplitudes
    /// decoded as for voice.
    Voice(MbeParams),
    /// Tone frame with its ID/amplitude fields plus the MBE
    /// parameters produced by Eq. 206–209. The params feed directly
    /// into the §1.12 synthesizer.
    Tone {
        /// Annex T `(I_D, A_D)` extracted from the tone-frame layout.
        fields: ToneFrameFields,
        /// MBE parameters built from `fields` via Eq. 206–209;
        /// suitable for direct dispatch into the synthesizer.
        params: MbeParams,
    },
    /// Erasure — caller should repeat the previous frame.
    Erasure,
}

/// Whether a half-rate frame is a silence frame: no tone signature and
/// `b̂₀ ∈ [124, 125]` (BABA-A §13.1 Table 14).
///
/// [`classify_frame`] reports such a frame as [`FrameKind::Voice`] and
/// [`decode_to_params`] as [`Decoded::Voice`], because it has the voice
/// frame's layout and decodes through the same path. This is the test for a
/// caller that needs the distinction.
pub fn is_silence_frame(u: &[u16; 4]) -> bool {
    let tone = ((u[0] >> 6) & 0x3F) == 0x3F && (u[3] & 0x0F) == 0;
    !tone && SILENCE_B0.contains(&(deprioritize(u)[0] as u8))
}

/// Classify a half-rate frame from its prioritized info vectors
/// `û₀..û₃` per §2.10.1.
///
/// **Signature-first dispatch.** The tone-frame identification is
/// `û₀(11..6) == 0x3F` with trailer `û₃(3..0) == 0` — not the voice-
/// path `b̂₀` value. A legitimate voice frame cannot produce this
/// signature because voice-path `b̂₀(6..3) = 1111` would require
/// `b̂₀ ≥ 120`, which is outside Annex L's valid pitch range. A silence or
/// erasure frame whose `b̂₁` has both MSBs set does carry the signature, and
/// BABA-A §16.2 resolves that case as a tone frame — the signature *is* the
/// identification.
pub fn classify_frame(u: &[u16; 4]) -> FrameKind {
    // Signature + trailer check first — tone frames use their own
    // bit layout (Table 20), so voice deprioritization is irrelevant
    // until we've ruled out tone.
    if ((u[0] >> 6) & 0x3F) == 0x3F && (u[3] & 0x0F) == 0 {
        return FrameKind::Tone;
    }
    // Not a tone frame — deprioritize and read `b̂₀` against §13.1
    // Table 14. A tone-range `b̂₀` without the signature is an erasure.
    let b0 = deprioritize(u)[0] as u8;
    if b0 <= PITCH_INDEX_MAX || SILENCE_B0.contains(&b0) {
        FrameKind::Voice
    } else {
        FrameKind::Erasure
    }
}

/// Parse tone-frame fields per §2.10.2. Returns `None` if the signature
/// (`û₀(11..6) == 0x3F`) or fixed trailer (`û₃(3..0) == 0`) doesn't
/// match — caller should treat as erasure.
pub fn parse_tone_frame(u: &[u16; 4]) -> Option<ToneFrameFields> {
    // Signature check — required by §2.10.1.
    if (u[0] >> 6) & 0x3F != 0x3F {
        return None;
    }
    // Fixed trailer per Table 20.
    if u[3] & 0x0F != 0 {
        return None;
    }
    // I_D copy 4 — contiguous 8 bits in û₃(12..5).
    let id = ((u[3] >> 5) & 0xFF) as u8;
    // A_D: 6 MSBs in û₀(5..0) (= A_D(6..1)), LSB in û₃(4) (= A_D(0)).
    let ad_hi = (u[0] & 0x3F) as u8; // bits 6..1
    let ad_lo = ((u[3] >> 4) & 1) as u8; // bit 0
    let amplitude = (ad_hi << 1) | ad_lo;
    Some(ToneFrameFields { id, amplitude })
}

/// Encode a tone-frame's `(I_D, A_D)` into the prioritized 4-info-vector
/// shape that goes into [`crate::halfrate::frame::encode_frame`].
///
/// Inverse of [`parse_tone_frame`] — produces û₀..û₃ with the §2.10.1
/// signature (`û₀(11..6) = 0x3F`) and Table 20 layout (4 redundant
/// copies of `I_D`, split-encoded `A_D`, fixed-zero trailer in
/// `û₃(3..0)`). Caller feeds this directly to `encode_frame` to
/// produce the 36-dibit / 9-byte FEC frame; the dequantize side will
/// classify it as `FrameKind::Tone` and route through `parse_tone_frame`.
///
/// `id == 255` is the silence sentinel (zero-amplitude regardless of
/// `amplitude`); other reserved IDs (`ANNEX_T[id] == None`) are encoded
/// faithfully but `tone_to_mbe_params` will return `None` on decode.
pub fn encode_tone_frame_info(id: u8, amplitude: u8) -> [u16; 4] {
    let amplitude = amplitude & 0x7F; // 7-bit field
    let mut u = [0u16; 4];
    let ad_hi = (amplitude >> 1) & 0x3F;
    let ad_lo = amplitude & 1;
    // û₀: 0x3F signature in (11..6); A_D(6..1) in (5..0).
    u[0] = (0x3F << 6) | u16::from(ad_hi);
    // û₁: I_D copy 1 full 8 bits at (11..4); copy 2 MSB nibble at (3..0).
    u[1] = (u16::from(id) << 4) | u16::from(id >> 4);
    // û₂: copy 2 LSB nibble at (10..7); copy 3 top 7 bits at (6..0).
    let id_lo_nibble = u16::from(id & 0x0F);
    u[2] = (id_lo_nibble << 7) | u16::from(id >> 1);
    // û₃: bit 13 = I_D(0); bits (12..5) = copy 4 full 8 bits;
    //     bit 4 = A_D(0); bits (3..0) = 0 (fixed trailer).
    u[3] = (u16::from(id & 1) << 13) | (u16::from(id) << 5) | (u16::from(ad_lo) << 4);
    u
}

/// Convert `(I_D, A_D)` to `MbeParams` via the MBE bridge of Eq. 206–209.
///
/// Returns `None` for reserved `I_D` values (no row in `ANNEX_T`).
/// For `I_D = 255` (silence) the amplitude is overridden to zero
/// regardless of `A_D`.
pub fn tone_to_mbe_params(id: u8, amplitude: u8) -> Option<MbeParams> {
    let tone = ANNEX_T[id as usize]?;
    let ToneParams { f0, l1, l2 } = tone;
    let f0_f64 = f64::from(f0);
    if f0_f64 <= 0.0 {
        return None;
    }
    // Eq. 206–207: ω₀ and L̃ from f_0.
    let omega_0 = (2.0 * PI64 / 8000.0) * f0_f64;
    let l_tilde = (3812.5 / f0_f64).floor() as u8;
    let l = l_tilde.clamp(crate::mbe_params::L_MIN, L_MAX);

    // Eq. 208–209: voicing and magnitude at l_1 and l_2 only.
    let mut voiced = [false; L_MAX as usize];
    let mut amps = [0f32; L_MAX as usize];
    let tone_magnitude = if id == 255 {
        0.0 // silence override per §2.10.3 Step 3
    } else {
        TONE_AMPLITUDE_PEAK
            * 10f64.powf(TONE_AMPLITUDE_EXPONENT_STEP * (f64::from(amplitude) - 127.0))
    };
    // Voicing and amplitudes are set on l_1 and l_2 if they're in-range.
    for &l_tone in &[l1, l2] {
        if l_tone >= 1 && l_tone <= l {
            voiced[(l_tone - 1) as usize] = true;
            amps[(l_tone - 1) as usize] = tone_magnitude as f32;
        }
    }

    MbeParams::new(
        omega_0 as f32,
        l,
        &voiced[..l as usize],
        &amps[..l as usize],
    )
    .ok()
}

/// Fraction of the frame's harmonic energy that must sit in the two strongest
/// harmonics before the frame is treated as a tone.
///
/// Annex T tones put all their energy on `l₁` and `l₂` and nothing anywhere
/// else, so a genuine tone scores essentially 1.0 here; the margin below that
/// only has to absorb the quantizer's own noise floor. Speech never comes
/// close — even a strongly voiced vowel spreads energy across many harmonics.
const TONE_ENERGY_CONCENTRATION: f64 = 0.9995;

/// Recover `(I_D, A_D)` from parameters that describe a tone — the inverse of
/// [`tone_to_mbe_params`], and `None` for anything that is not one.
///
/// This exists for the **full-rate to half-rate** direction. Full-rate IMBE has
/// no tone signalling: a tone arrives as an ordinary voiced frame with its
/// energy piled onto one or two harmonics. The half-rate wire *does* have tone
/// frames, and the reference's own converter uses them — on the reference
/// rate-conversion vectors it emits 587 tone frames out of 625 for a swept
/// sine and 629 of 950 for the tone montage, where a converter without this
/// step emits none. Re-encoding a tone as a voiced spectrum instead costs
/// about 3 dB of log-spectral distortion on the sine vector, against a
/// reference that degrades it by barely 1 dB.
///
/// The test is energy concentration ([`TONE_ENERGY_CONCENTRATION`]), not a
/// harmonic count: a tone whose `l₁ == l₂` occupies a single harmonic, and one
/// with two distinct components occupies two, so counting peaks would have to
/// special-case both. Concentration covers them together.
///
/// Matching is by frequency rather than by harmonic index, because the source
/// grid's `ω₀` and the tone's own `f₀` are unrelated: the same 1 kHz component
/// is harmonic 5 of a 200 Hz grid and harmonic 8 of a 125 Hz one. Each
/// candidate row is scored on where its components actually land in Hz.
pub fn params_to_tone(p: &MbeParams) -> Option<(u8, u8)> {
    let l = p.harmonic_count() as usize;
    let amps = p.amplitudes_slice();
    if l == 0 || amps.len() < l {
        return None;
    }
    let omega_0 = f64::from(p.omega_0());
    if !omega_0.is_finite() || omega_0 <= 0.0 {
        return None;
    }

    // Energy, and the two strongest harmonics.
    let mut total = 0.0f64;
    let (mut i1, mut i2) = (0usize, 0usize);
    let (mut e1, mut e2) = (-1.0f64, -1.0f64);
    for (i, &a) in amps[..l].iter().enumerate() {
        let e = f64::from(a) * f64::from(a);
        total += e;
        if e > e1 {
            (e2, i2) = (e1, i1);
            (e1, i1) = (e, i);
        } else if e > e2 {
            (e2, i2) = (e, i);
        }
    }
    if total <= 0.0 || (e1 + e2.max(0.0)) / total < TONE_ENERGY_CONCENTRATION {
        return None;
    }

    // Harmonic index k sits at k · ω₀, in Hz.
    let hz = |idx: usize| (idx as f64 + 1.0) * omega_0 * 8000.0 / (2.0 * PI64);
    // A single-component tone repeats its one frequency, which is exactly how
    // Annex T stores it (`l₁ == l₂`).
    let single = e2 <= 0.0 || e2 / e1 < 0.01;
    let (f_a, f_b) = if single {
        (hz(i1), hz(i1))
    } else {
        let (lo, hi) = if i1 < i2 { (i1, i2) } else { (i2, i1) };
        (hz(lo), hz(hi))
    };

    // Closest Annex T row by summed frequency error. Silence (`I_D = 255`) is
    // excluded: it carries no frequency and would match anything.
    let mut best: Option<(f64, u8)> = None;
    for (id, row) in ANNEX_T.iter().enumerate() {
        if id == 255 {
            continue;
        }
        let Some(ToneParams { f0, l1, l2 }) = *row else {
            continue;
        };
        let f0 = f64::from(f0);
        if f0 <= 0.0 {
            continue;
        }
        let (c1, c2) = (f0 * f64::from(l1), f0 * f64::from(l2));
        let err = (c1 - f_a).abs() + (c2 - f_b).abs();
        if best.is_none_or(|(b, _)| err < b) {
            best = Some((err, id as u8));
        }
    }
    let (err, id) = best?;
    // A tone the table cannot represent is better sent as voice than as the
    // wrong tone: half the harmonic spacing is the point past which some other
    // row is nearer.
    let spacing = omega_0 * 8000.0 / (2.0 * PI64);
    if err > spacing {
        return None;
    }

    // Invert Eq. 209 for the amplitude index.
    let peak = f64::from(amps[i1]).max(1e-9);
    let a_d = (peak / TONE_AMPLITUDE_PEAK).log10() / TONE_AMPLITUDE_EXPONENT_STEP + 127.0;
    Some((id, a_d.round().clamp(0.0, 255.0) as u8))
}

/// Top-level half-rate frame decoder that handles all four frame kinds.
///
/// - Voice: returns `Decoded::Voice(MbeParams)`, updates the
///   `DecoderState` (γ̃, Λ̃, L̃(−1)).
/// - Silence: also returns `Decoded::Voice(MbeParams)`, carrying the §13.1
///   Eq. 143–145 parameters. Its amplitudes decode as for voice, against
///   the state, which it does not update.
/// - Tone: returns `Decoded::Tone { fields, params }`. Does
///   **not** update `prev_lambda`, `prev_l`, or `prev_gamma` — tone and
///   erasure frames do not advance voice-path state.
/// - Erasure: returns `Decoded::Erasure`. Caller repeats the
///   previous voice frame (or emits silence on cold start).
pub fn decode_to_params(u: &[u16; 4], state: &mut DecoderState) -> Result<Decoded, DecodeError> {
    match classify_frame(u) {
        FrameKind::Voice => Ok(Decoded::Voice(dequantize(u, state)?)),
        FrameKind::Tone => {
            let fields = parse_tone_frame(u).ok_or(DecodeError::BadPitch)?;
            let params =
                tone_to_mbe_params(fields.id, fields.amplitude).ok_or(DecodeError::BadPitch)?;
            Ok(Decoded::Tone { fields, params })
        }
        FrameKind::Erasure => Ok(Decoded::Erasure),
    }
}

#[cfg(test)]
mod tests;
