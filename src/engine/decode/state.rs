//! Word offsets into the decoder state block.
//!
//! The state is one flat `[i16]` whose layout is fixed by the reference
//! decoder: sub-blocks overlap, and 32-bit fields are stored as word pairs, so
//! it is addressed through these constants rather than a typed struct. Each
//! doc gives the reference byte offset; the constants are in words.

// ---------------------------------------------------------------------------
// The state block, in address order
// ---------------------------------------------------------------------------

/// `+0x000` — six `i32` of state for the output high-pass filter.
pub(crate) const S_RESON: usize = 0x00;

/// `+0x018` — voiced-synthesis state, `0x1e8` words: overlap buffer, phase
/// accumulator, carried-over onset, per-harmonic phase terms, wavetable.
/// `synthesise_voiced_subframe` gives the layout.
pub(crate) const S_VOICED: usize = 0x0c;

/// `+0x170` — written with 0x50 (80 samples) on every `dec_synth` call,
/// whatever half-frame length the caller asked for. Nothing in this port
/// reads it back. It lies inside the voiced state, at its word `0xac`.
pub(crate) const S_NOMINAL_N: usize = 0x170 / 2;

/// `+0x172` — the voiced state's 0x38 per-harmonic phase terms (its words
/// `0xad..0xe5`): the Hilbert-transformed log envelope that `envelope_phase_terms`
/// writes for a speech frame, zero for any other.
pub(crate) const S_PHASE_TERMS: usize = 0xb9;

/// `+0x3e8` — the current frame's parameter block: what the frame decoder
/// fills and what the second half-frame is synthesised from.
pub(crate) const S_FRAME_PARAMS: usize = 0x3e8 / 2;

/// `+0x470` — the **hold** parameter block, 0x44 words: a copy of the block
/// the synthesiser rendered last. The voiced synthesiser reads it as the
/// previous half-frame's parameters, and the frame decoder copies it into the
/// current block when a frame is not decoded but the give-up conditions are
/// not met.
pub(crate) const S_HOLD_PARAMS: usize = 0x470 / 2;

/// `+0x4f8` — the **give-up** parameter block. The frame decoder falls back
/// to it when the payload decoder raised status bit 3, when the three frames
/// before this one all went undecoded (`history & 0xe == 0xe`), or when the
/// caller forces a mute with flag 8. It starts as the silence block of
/// `dec_init`, and the synthesiser overwrites it with every class-2 (silence)
/// block it conditions.
pub(crate) const S_GIVEUP_PARAMS: usize = 0x4f8 / 2;

/// `+0x580` — the previous decoded frame's parameter block, 0x43 words,
/// followed by the trackers at the `PREV_*` offsets below.
pub(crate) const S_PREV_PARAMS: usize = 0x580 / 2;

/// `+0x614` — the 52-byte control block latched by `dec_ctrl`: the transport
/// layer's per-frame status. See the `C_*` offsets below.
pub(crate) const S_CTRL: usize = 0x614 / 2;

/// `+0x646` — the control block's forcing word ([`C_FORCE`]). It is OR-ed
/// into the caller's flags at the top of every frame, so the control block
/// can force a mute, a repeat or the cached tone.
pub(crate) const S_CTRL_FLAGS: usize = 0x646 / 2;

/// `+0x648` — unvoiced-synthesis (noise) state, 0xaa words. Word 0 is the
/// noise generator's seed.
pub(crate) const S_NOISE: usize = 0x648 / 2;

/// `+0x79c` — the cached tone code that flag `0x4000` replays, together with
/// [`S_TONE_LEVEL`]. `dec_init` sets it to 0x20 and nothing else writes it.
pub(crate) const S_TONE_CODE: usize = 0x79c / 2;

/// `+0x79e` — the cached tone's log-magnitude level; see [`S_TONE_CODE`].
pub(crate) const S_TONE_LEVEL: usize = 0x79e / 2;

/// `+0x7a0` — the 13-word bit-allocation descriptor. Word 0 is 0 for IMBE and
/// 1 for AMBE: the frame decoder picks the payload decoder by it, and the
/// synthesiser picks how a tone block is fixed up.
pub(crate) const S_ALLOC: usize = 0x7a0 / 2;

/// `+0x7ba` — the frame-history shift register: shifted left one place at
/// the top of every frame and OR-ed with 1 when the frame is *not* decoded,
/// so bit `k` says whether the frame `k` back went undecoded. The synthesiser
/// tests bit 0 to skip spectral conditioning on such a frame.
pub(crate) const S_HISTORY: usize = 0x7ba / 2;

/// `+0x7bc` — zeroed on every decoded exit of the frame sequencer. Nothing
/// in this port reads or increments it.
pub(crate) const S_CLEARED: usize = 0x7bc / 2;

/// `+0x7be` — the tracked fundamental: `w0` smoothed over mostly-voiced
/// frames (`track_w0_if_voiced`). The synthesisers use it as a low-frequency
/// cutoff. `dec_init` sets it to `0x1c94`.
pub(crate) const S_TRACKED_W0: usize = 0x7be / 2;

/// `+0x7c0` — mantissa of the running spectral-energy estimate. The spectral
/// enhancement updates it on every conditioned speech block, and the IMBE
/// frame decoder reads it for its voicing threshold. Its exponent is
/// [`S_SHAPE_EXP`].
pub(crate) const S_SHAPE_MANT: usize = 0x7c0 / 2;

/// `+0x7c2` — exponent of [`S_SHAPE_MANT`].
pub(crate) const S_SHAPE_EXP: usize = 0x7c2 / 2;

/// `+0x7c4` — the 0x12-word signalling-sequence tracker.
pub(crate) const S_TONE_SEQ: usize = 0x7c4 / 2;

// ---------------------------------------------------------------------------
// Inside the voiced-synthesis state at `S_VOICED`
// ---------------------------------------------------------------------------
//
// Words 0..0xa8 are the overlap buffer: 84 samples of 32 bits.

/// `+0x150` — the 32-bit phase accumulator, in Q16 pitch cycles.
pub(crate) const V_PHASE: usize = 0x150 / 2;

/// `+0x154` — mantissa of the last pitch-cycle onset's position, carried
/// into the next half-frame. Its exponent is [`V_ONSET_EXP`].
pub(crate) const V_ONSET_POS: usize = 0x154 / 2;

/// `+0x156` — exponent of [`V_ONSET_POS`].
pub(crate) const V_ONSET_EXP: usize = 0x156 / 2;

/// `+0x15a` — the 0x38 per-harmonic phase terms. In the state block this is
/// [`S_PHASE_TERMS`].
pub(crate) const V_PHASE_TERMS: usize = 0x15a / 2;

/// `+0x1ca` — block exponent of the wavetable at [`V_TABLE`].
pub(crate) const V_TABLE_EXP: usize = 0x1ca / 2;

/// `+0x1cc` — the 0x101-word wavetable: one pitch cycle in 256 samples, with
/// the first sample repeated at the end.
pub(crate) const V_TABLE: usize = 0x1cc / 2;

// ---------------------------------------------------------------------------
// Inside the noise state at `S_NOISE`
// ---------------------------------------------------------------------------
//
// Word 0 is the noise generator's seed.

/// `+0x002` — the 0x54-word excitation ring, refilled from the generator.
pub(crate) const N_RING: usize = 1;

/// `+0x0aa` — the 0x54-word overlap history: the tail of the last noise
/// block. Its block exponent is [`N_HISTORY_EXP`].
pub(crate) const N_HISTORY: usize = 0x0aa / 2;

/// `+0x152` — block exponent of [`N_HISTORY`].
pub(crate) const N_HISTORY_EXP: usize = 0x152 / 2;

// ---------------------------------------------------------------------------
// Inside the previous-frame block at `S_PREV_PARAMS`
// ---------------------------------------------------------------------------

/// `+0x82` — a slow tracker of the frame's RMS log magnitude, kept by
/// `suppress_spectral_peaks`: it moves 2 % of the way towards a frame's RMS
/// while that RMS is above the tracker less `0x800`, and otherwise decays by
/// 20 a frame. It starts at `0x3800`.
pub(crate) const PREV_LEVEL: usize = 0x82 / 2;

/// `+0x86` — frames since the block was last written by a payload decoder.
/// `copy_params_padded` zeroes it on every decoded frame and the frame
/// sequencer then increments it on every frame, saturating at 100, so a
/// payload decoder sees 1 when the frame before it was decoded and more when
/// frames in between were not.
pub(crate) const PREV_FRAME_COUNTER: usize = 0x86 / 2;

/// `+0x88` — the IMBE decoder's counter for frames whose voicing field is all
/// zero, kept within `[-3, 10]`; see `decode_frame_imbe`. The AMBE decoder
/// sets it to −3 on every frame.
pub(crate) const PREV_TRACK: usize = 0x44;

/// `+0x8c` — the IMBE decoder's three-word history of frame status words,
/// oldest first. Its third word is [`PREV_STATUS`].
pub(crate) const PREV_TONE_HIST: usize = 0x46;

/// `+0x90` — the IMBE frame's status word, `pitch << 8 | voicing` with the
/// voicing field narrowed to a byte, or `0xffff` for a rejected frame. It is
/// the newest word of [`PREV_TONE_HIST`].
pub(crate) const PREV_STATUS: usize = 0x48;

// ---------------------------------------------------------------------------
// Inside the control block at `S_CTRL`
// ---------------------------------------------------------------------------
//
// The decoder's tests on `C_ERR_SMOOTHED`, `C_ERR_TOTAL` and word 4 of
// `C_ERR_COUNTS` are those of the IMBE adaptive-smoothing threshold
// (TIA-102.BABA-A Eq. 112) on the smoothed error rate, the frame's total
// error count and the error count of code vector 4; see `voicing_level`. The
// three names follow from that match.

/// Words of the control block (52 bytes).
pub(crate) const CTRL_WORDS: usize = 0x34 / 2;

/// `+0x20` — the smoothed bit-error rate, Q17 (`0x28f` is 0.005).
pub(crate) const C_ERR_SMOOTHED: usize = 0x10;

/// `+0x22` — the first of seven per-code-vector error counts.
pub(crate) const C_ERR_COUNTS: usize = 0x11;

/// `+0x24` — the second word of [`C_ERR_COUNTS`], and the one the wrapper's
/// `FrameStatus::error_rate` drives, `0..=15`. Peak suppression is gated on
/// it and scales its floor by it.
pub(crate) const C_ERROR_RATE: usize = 0x24 / 2;

/// `+0x30` — the frame's total error count.
pub(crate) const C_ERR_TOTAL: usize = 0x18;

/// `+0x32` — the forcing word: bit 2 requests a repeat, bit 3 a mute, bit 14
/// the cached tone. In the state block this is [`S_CTRL_FLAGS`].
pub(crate) const C_FORCE: usize = 0x32 / 2;
