//! Word offsets into the decoder state block.
//!
//! The state is one flat `[i16]` whose layout is fixed by the reference
//! decoder: sub-blocks overlap, and 32-bit fields are stored as word pairs, so
//! it is addressed through these constants rather than a typed struct. Each
//! doc gives the reference byte offset; the constants are in words.

// ---------------------------------------------------------------------------
// The state block, in address order
// ---------------------------------------------------------------------------

/// `+0x000` — six `i32` of output-filter (DC blocker / resonator) state.
pub(crate) const S_RESON: usize = 0x00;

/// `+0x018` — voiced-synthesis state: overlap buffer, phase, spectrum.
pub(crate) const S_VOICED: usize = 0x0c;

/// `+0x170` — the half-frame length the synthesisers read back. It is
/// hard-wired to 0x50 (80 samples) on every entry, whatever the caller asked
/// for.
pub(crate) const S_NOMINAL_N: usize = 0x170 / 2;

/// `+0x172` — the voiced state's per-harmonic phase-residual window, which
/// is also where the spectral slope is written.
pub(crate) const S_SLOPE: usize = 0xb9;

/// `+0x3e8` — the current frame's parameter block: what the frame decoder
/// fills and what the second half-frame is synthesised from.
pub(crate) const S_FRAME_PARAMS: usize = 0x3e8 / 2;

/// `+0x470` — the **hold** parameter block, 0x44 words. The synthesiser
/// treats it as the previous frame's parameters; the frame decoder copies it
/// into the current block when a frame is lost but the loss is not yet judged
/// unrecoverable.
pub(crate) const S_HOLD_PARAMS: usize = 0x470 / 2;

/// `+0x4f8` — the **give-up** parameter block. The frame decoder falls back
/// to it when the payload decoder raised bit 3, when three consecutive frames
/// have failed (`history & 0xe == 0xe`), or when the caller forces a mute
/// with flag 8. The synthesiser saves each class-2 parameter block here.
pub(crate) const S_GIVEUP_PARAMS: usize = 0x4f8 / 2;

/// `+0x580` — the previous frame's decoded parameter block, 0x43 words,
/// followed by the trackers at the `PREV_*` offsets below.
pub(crate) const S_PREV_PARAMS: usize = 0x580 / 2;

/// `+0x614` — the 52-byte control block latched by `dec_ctrl`: the transport
/// layer's per-frame status. See the `C_*` offsets below.
pub(crate) const S_CTRL: usize = 0x614 / 2;

/// `+0x646` — the control block's forcing word ([`C_FORCE`]). It is not
/// advisory: it is OR-ed into the caller's flags on entry, so the control
/// block can force mute, repeat or the cached-tone path from outside.
pub(crate) const S_CTRL_FLAGS: usize = 0x646 / 2;

/// `+0x648` — unvoiced-synthesis (noise) state, 0xaa words. Word 0 is the
/// noise generator's seed.
pub(crate) const S_NOISE: usize = 0x648 / 2;

/// `+0x79c` — the cached channel-unit length replayed, with
/// [`S_TONE_LEVEL`], when the caller sets flag `0x4000`.
pub(crate) const S_TONE_RATE: usize = 0x79c / 2;

/// `+0x79e` — the cached band level; see [`S_TONE_RATE`].
pub(crate) const S_TONE_LEVEL: usize = 0x79e / 2;

/// `+0x7a0` — the 13-word bit-allocation descriptor. Word 0 selects the
/// codec in the frame decoder, and the synthesiser reads it to choose the
/// pitch-message path.
pub(crate) const S_ALLOC: usize = 0x7a0 / 2;

/// `+0x7ba` — the frame-history shift register: shifted left one place on
/// every frame and OR-ed with 1 whenever the frame was *not* decoded, so its
/// low bits are a run of recent failures. The synthesiser tests bit 0 to
/// bypass spectral conditioning on such a frame.
pub(crate) const S_HISTORY: usize = 0x7ba / 2;

/// `+0x7bc` — a counter cleared on every successfully dispositioned frame.
pub(crate) const S_CLEARED: usize = 0x7bc / 2;

/// `+0x7be` — the tracked fundamental: a smoothed `w0` the synthesiser
/// weights harmonics against.
pub(crate) const S_LEVEL: usize = 0x7be / 2;

/// `+0x7c0` — mantissa of the running level estimate the frame decoders and
/// the voicing shaper share; its exponent is [`S_SHAPE_EXP`].
pub(crate) const S_SHAPE_MANT: usize = 0x7c0 / 2;

/// `+0x7c2` — exponent of [`S_SHAPE_MANT`].
pub(crate) const S_SHAPE_EXP: usize = 0x7c2 / 2;

/// `+0x7c4` — the 0x12-word signalling-sequence tracker.
pub(crate) const S_TONE_SEQ: usize = 0x7c4 / 2;

// ---------------------------------------------------------------------------
// Inside the previous-frame block at `S_PREV_PARAMS`
// ---------------------------------------------------------------------------

/// `+0x86` — a frame counter that saturates at 100, so it reads as "at least
/// N frames since the event" without ever wrapping. Compared as signed.
pub(crate) const PREV_FRAME_COUNTER: usize = 0x86 / 2;

/// `+0x88` — the frame tracker.
pub(crate) const PREV_TRACK: usize = 0x44;

/// `+0x8c` — the three-word tone-symbol history.
pub(crate) const PREV_TONE_HIST: usize = 0x46;

/// `+0x90` — the status word.
pub(crate) const PREV_STATUS: usize = 0x48;

// ---------------------------------------------------------------------------
// Inside the control block at `S_CTRL`
// ---------------------------------------------------------------------------

/// Words of the control block (52 bytes).
pub(crate) const CTRL_WORDS: usize = 0x34 / 2;

/// `+0x20` — voicing-decision energy threshold.
pub(crate) const C_THRESH: usize = 0x10;

/// `+0x22` — start of the voicing-decision config vector.
pub(crate) const C_CFG: usize = 0x11;

/// `+0x24` — the frame's error rate, `0..=15`. It selects the sub-mode of
/// the frame decoders' concealment and peak suppression.
pub(crate) const C_ERROR_RATE: usize = 0x24 / 2;

/// `+0x30` — talkspurt frame count, also the peak-suppression frame kind.
pub(crate) const C_FRAMES: usize = 0x18;

/// `+0x32` — the forcing word: bit 2 requests a repeat, bit 3 a mute. In the
/// state block this is [`S_CTRL_FLAGS`].
pub(crate) const C_FORCE: usize = 0x32 / 2;
