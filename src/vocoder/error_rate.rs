//! The decoder's channel error-rate estimate `ε_R`, and the frame-repeat and
//! mute rules built on it: TIA-102.BABA-A §7.6–§7.8 at full rate and
//! §14.5–§14.7 at half rate.

use super::wire::{Codec, FecErrors};
use super::FrameStatus;

/// `ε_R` for one decoder, and the one place a frame's FEC error counts become
/// the [`FrameStatus`] the engine acts on.
///
/// The engine has no equivalent. Its error-rate word only scales its
/// spectral-peak smoothing, and it repeats or mutes on the FEC's account only
/// when the status's lost / mute bits tell it to. Two neighbouring rules stay
/// with the engine because they read the payload or the frame history rather
/// than the FEC counts: an invalid `b̂₀` (full rate `≥ 208`, the half-rate
/// erasure range) repeats in-band, and a fourth consecutive failed frame mutes.
///
/// `ε_R(−1) = 0` at initialization (Annex A, §14.5). The ±5 comfort noise that
/// §7.8 / §14.7 recommend while muted is not generated; the engine's mute is
/// silence.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ErrorRateEstimate {
    eps_r: f32,
}

impl ErrorRateEstimate {
    /// Fold one frame's per-vector FEC error counts into `ε_R` and decide what
    /// the engine must do with the frame.
    pub(super) fn assess(&mut self, codec: Codec, errors: &FecErrors) -> FrameStatus {
        // §14.5 counts errors "corrected or detected": an extended-Golay c̃₀
        // that detected four errors reports u8::MAX, which is ε₀ = 4.
        let count = |e: u8| if e == u8::MAX { 4u16 } else { u16::from(e) };
        let eps_0 = errors.first().map_or(0, |&e| count(e));
        let eps_t: u16 = errors.iter().map(|&e| count(e)).sum();
        let (gain, mute_above) = match codec {
            Codec::Imbe => (0.000365, 0.0875),     // Eq. 96, §7.8
            Codec::AmbePlus2 => (0.001064, 0.096), // Eq. 197, §14.7
        };
        self.eps_r = 0.95 * self.eps_r + gain * f32::from(eps_t);
        let repeat = match codec {
            // Eq. 97–98: catches a c̃₀ the perfect Golay code mis-corrected.
            Codec::Imbe => eps_0 >= 2 && f32::from(eps_t) >= 10.0 + 40.0 * self.eps_r,
            // §14.6, Eq. 198–199.
            Codec::AmbePlus2 => eps_0 >= 4 || (eps_0 >= 2 && eps_t >= 6),
        };
        let status = if repeat {
            FrameStatus::LOST
        } else {
            FrameStatus::new(u32::from(eps_t), false)
        };
        status.with_mute(self.eps_r > mute_above)
    }
}
