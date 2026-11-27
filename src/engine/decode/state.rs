//! Word offsets into the decoder state block.

/// Six `i32` of DC-blocker / resonator state (byte `0x00`).
pub(crate) const S_RESON: usize = 0x00;

/// Voiced-synthesis state: overlap buffer, phase, spectrum (byte `0x18`).
pub(crate) const S_VOICED: usize = 0x0c;

/// `+0x170` — the half-frame length the callees read back, hard-wired to 0x50
/// (80 samples) on every entry regardless of what the caller asked for.
pub(crate) const S_NOMINAL_N: usize = 0x170 / 2;

/// The voiced state's per-harmonic phase-residual window (byte `0x172`),
/// which is also where the spectral slope is written.
pub(crate) const S_SLOPE: usize = 0xb9;

/// `+0x3e8` — the per-frame parameter block held in the state, in `i16` words.
/// This is the block half-frame 1 is synthesised from and the one
/// [`decode_frame_params`] treats as `cur`.
pub(crate) const S_FRAME_PARAMS: usize = 0x3e8 / 2;

/// Previous-frame parameter block (byte `0x470`), 0x44 words.
pub(crate) const S_PREV_AL5B1: usize = 0x238;

/// `+0x470` — the **hold** parameter template: the block copied into `cur`
/// when a frame is lost but the loss is not yet judged unrecoverable.
pub(crate) const S_TEMPLATE_HOLD: usize = 0x470 / 2;

/// Saved parameter block for mode-2 (tone) frames (byte `0x4f8`).
pub(crate) const S_TONE: usize = 0x27c;

/// `+0x4f8` — the **give-up** parameter template, used when the decoder
/// raised bit 3, when three consecutive frames have failed
/// (`status & 0xe == 0xe`), or when the caller forces a mute with flag 8.
pub(crate) const S_TEMPLATE_GIVEUP: usize = 0x4f8 / 2;

/// `+0x580` — the previous frame's parameter block, 0x43 words, with the
/// saturating frame counter of [`bump_frame_counter`] at its word 0x43.
pub(crate) const S_PREV_AL8B1: usize = 0x580 / 2;

/// `+0x614` — the 52-byte control block of SPEC §2 (FEC error counts).
pub(crate) const S_CTRL: usize = 0x614 / 2;

/// `+0x646` — the last word of that control block, which is **not** advisory:
/// it is OR-ed into the caller's flags on entry, so the control block can
/// force mute, repeat or the cached-tone path from outside.
pub(crate) const S_CTRL_FLAGS: usize = 0x646 / 2;

/// Unvoiced-synthesis (noise) state (byte `0x648`), 0xaa words.
pub(crate) const S_NOISE: usize = 0x324;

/// `+0x79c`, `+0x79e` — the cached channel-unit length and band level replayed
/// when the caller sets flag `0x4000`.
pub(crate) const S_TONE_RATE: usize = 0x79c / 2;

/// `+0x79e` — see [`S_TONE_RATE`].
pub(crate) const S_TONE_LEVEL: usize = 0x79e / 2;

/// "Use the pitch-message path" selector (byte `0x7a0`).
pub(crate) const S_PITCH_MSG: usize = 0x3d0;

/// `+0x7a0` — the 13-word bit-allocation descriptor of SPEC §3; word 0 is the
/// codec selector read by [`decode_frame`].
pub(crate) const S_ALLOC: usize = 0x7a0 / 2;

/// Bypass flag; only bit 0 of the low byte is tested (byte `0x7ba`).
pub(crate) const S_BYPASS: usize = 0x3dd;

/// `+0x7ba` — the **frame-history shift register**: shifted left one place on
/// every entry and OR-ed with 1 whenever the frame was *not* decoded, so its
/// low bits are a run of recent failures.
pub(crate) const S_STATUS_AL8B1: usize = 0x7ba / 2;

/// `+0x7bc` — a counter cleared on every successfully dispositioned frame.
pub(crate) const S_CLEARED: usize = 0x7bc / 2;

/// Tracked spectral level, the noise/voiced gain (byte `0x7be`).
pub(crate) const S_LEVEL: usize = 0x3df;

/// Voicing-shaper level and its exponent (bytes `0x7c0`, `0x7c2`).
pub(crate) const S_SHAPE_LEVEL: usize = 0x3e0;

pub(crate) const S_SHAPE_EXP: usize = 0x3e1;

/// `+0x7c0`, `+0x7c2` — the (mantissa, exponent) pair the frame decoders take
/// as the running level estimate.
pub(crate) const S_MANT: usize = 0x7c0 / 2;

/// `+0x7c2` — see [`S_MANT`].
pub(crate) const S_EXP: usize = 0x7c2 / 2;

/// `+0x7c4` — the 0x12-word signalling-sequence tracker of
/// [`tone_seq_track`].
pub(crate) const S_TONE_SEQ: usize = 0x7c4 / 2;

/// `prev`'s frame tracker (byte `0x88`).
pub(crate) const S_TRACK: usize = 0x44;

/// `prev`'s three-word tone-symbol history (byte `0x8c`).
pub(crate) const S_TONE_HIST: usize = 0x46;

/// `prev`'s status word (byte `0x90`).
pub(crate) const S_STATUS_AL6B1: usize = 0x48;

/// `0x10311a00` — advance a saturating frame counter held at state `+0x86`.
///
/// The counter stops at 100, so callers can use it as "at least N frames since
/// the event" without it ever wrapping. Ghidra types the field `short`; the
/// comparison is signed.
pub(crate) const FRAME_COUNTER_WORD: usize = 0x86 / 2;

/// Voicing-decision energy threshold (byte `0x20`).
pub(crate) const C_THRESH: usize = 0x10;

/// Start of the voicing-decision config vector (byte `0x22`) — the same words
/// SPEC §2 records as the received FEC error counts.
pub(crate) const C_CFG: usize = 0x11;

/// Sub-mode / peak-suppression selector (byte `0x24`).
pub(crate) const C_SUBMODE: usize = 0x12;

/// Talkspurt frame count, also the peak-suppression frame kind (byte `0x30`).
pub(crate) const C_FRAMES: usize = 0x18;

/// Words of the control block handed to [`decode_frame`] (52 bytes).
pub(crate) const CTRL_WORDS: usize = 0x34 / 2;
