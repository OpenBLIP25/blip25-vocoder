//! Word offsets into the encoder state block.
//!
//! Like the decoder's, the encoder state is one flat `[i16]` whose layout is
//! fixed by the reference encoder. Sub-blocks overlap — several stages are
//! handed windows that run into their neighbours — and 32-bit fields are
//! stored as word pairs, so it is addressed through these constants rather
//! than a typed struct. Each doc gives the reference byte offset from the
//! state base; the constants are in words.

/// Words the encoder state block occupies.
pub(crate) const ENC_STATE_WORDS: usize = 0xb80;

/// `+0x018` — the magnitude-squared spectrum block: three rows of
/// [`SPEC_ROW_WORDS`], newest first, and everything after them through to
/// the newest filter-bank exponent pair at `+0x92e`. The analysis stages are
/// handed this whole window; [`sp`] names the offsets inside it.
pub(crate) const S_SPEC: usize = 0x18 / 2;

/// Words in the [`S_SPEC`] window.
pub(crate) const S_SPEC_WORDS: usize = 0x490;

/// `+0x21c` — the previous spectrum row.
pub(crate) const S_SPEC_ROW1: usize = 0x21c / 2;

/// `+0x420` — the oldest spectrum row.
pub(crate) const S_SPEC_ROW2: usize = 0x420 / 2;

/// Words per spectrum row: 129 `i32` bins.
pub(crate) const SPEC_ROW_WORDS: usize = 0x102;

/// `+0x624` — the newest row's block exponent; the two older rows' follow
/// at `+0x626` and `+0x628`.
pub(crate) const S_SPEC_EXP: usize = 0x624 / 2;

/// `+0x630` — the pitch the packer steers its candidate choice towards.
pub(crate) const S_PITCH_TARGET: usize = 0x630 / 2;

/// `+0x63a` — the five pitch candidates, one per analysis slot. The AGC
/// follower reads the sixth word from here (`+0x644`, the first pitch error)
/// as a confidence gate.
pub(crate) const S_PITCH_CAND: usize = 0x63a / 2;

/// `+0x644` — the five pitch-candidate errors.
pub(crate) const S_PITCH_ERR: usize = 0x644 / 2;

/// `+0x64e` — per-slot band voicing levels.
pub(crate) const S_BANDS: usize = 0x64e / 2;

/// `+0x69e` — per-slot band magnitudes.
pub(crate) const S_BAND_MAGS: usize = 0x69e / 2;

/// `+0x6f8` — the spectral-envelope tracker.
pub(crate) const S_ENVELOPE: usize = 0x6f8 / 2;

/// `+0x710` — per-slot band energies.
pub(crate) const S_ENERGIES: usize = 0x710 / 2;

/// `+0x740` — block exponents of [`S_ENERGIES`].
pub(crate) const S_ENERGY_EXP: usize = 0x740 / 2;

/// `+0x938` — the level and noise trackers. The AGC follower measures this
/// block too.
pub(crate) const S_TRACKERS: usize = 0x938 / 2;

/// Words in the [`S_TRACKERS`] block.
pub(crate) const S_TRACKERS_WORDS: usize = 0x10c;

/// `+0x97c` — the trackers' per-slot activity mask (tracker byte `+0x44`).
pub(crate) const S_ACTIVE_MASK: usize = 0x97c / 2;

/// `+0xab8` — the tone classifier's enable word (tracker byte `+0x180`).
pub(crate) const S_TONE_ENABLE: usize = 0xab8 / 2;

/// `+0xabc` — the previous frame's parameter block.
pub(crate) const S_PREV_PARAMS: usize = 0xabc / 2;

/// `+0xb50` — the sub-band analysis state.
pub(crate) const S_SUBBAND: usize = 0xb50 / 2;

/// Words in the [`S_SUBBAND`] block.
pub(crate) const S_SUBBAND_WORDS: usize = 0x370;

/// `+0x1370` — the signalling-tone tracker; [`trk`] names the offsets
/// inside it.
pub(crate) const S_TONE_TRK: usize = 0x1370 / 2;

/// Words in the [`S_TONE_TRK`] block.
pub(crate) const S_TONE_TRK_WORDS: usize = 0x20;

/// `+0x138a` — the bit-allocation descriptor.
pub(crate) const S_ALLOC: usize = 0x138a / 2;

/// `+0x13a4` — the 383-word analysis history ring.
pub(crate) const S_RING: usize = 0x13a4 / 2;

/// Words in the [`S_RING`] block.
pub(crate) const S_RING_WORDS: usize = 0x17f;

/// Where the 199-tap Hamming analysis starts inside the ring: 28 words in,
/// i.e. `+0x13dc`.
pub(crate) const RING_ANALYSIS: usize = 0x1c;

/// `+0x16a2` — the AGC follower's 12-word parameter and state vector.
pub(crate) const S_AGC: usize = 0x16a2 / 2;

/// `+0x16ba` — the 17-symbol signalling-sequence tracker.
pub(crate) const S_TONE_SEQ: usize = 0x16ba / 2;

/// Words in the [`S_TONE_SEQ`] block.
pub(crate) const S_TONE_SEQ_WORDS: usize = 0x12;

/// Word offsets inside the spectral block the caller passes as `S + 0x18`.
pub(crate) mod sp {
    /// Byte `+0x60c` — this frame's spectrum block exponent (`S+0x624`).
    pub const EXP: usize = 0x60c / 2;
    /// Byte `+0x622` — the mid-frame interpolation triple pair (`S+0x63a`).
    pub const MID: usize = 0x622 / 2;
    /// Byte `+0x636` — the eight-band voicing working block (`S+0x64e`).
    pub const BANDS: usize = 0x636 / 2;
    /// Words of that block the voicing stage touches.
    pub const BANDS_N: usize = 0x53;
    /// Byte `+0x686` — band levels, i.e. the working block at `+0x50`.
    pub const LVL: usize = 0x686 / 2;
    /// Byte `+0x6d6` — their block exponent, i.e. the working block at `+0xa0`.
    pub const LVL_EXP: usize = 0x6d6 / 2;
    /// Byte `+0x6e0` — the spectral-envelope tracker (`S+0x6f8`).
    pub const TRK: usize = 0x6e0 / 2;
    /// Words of that tracker the envelope stage writes: three one-word rows,
    /// three eight-word rows and three exponents. It stops exactly where the
    /// filter-bank history begins.
    pub const TRK_N: usize = 0x27;
    /// Words of it the band-voicing stage addresses. Its noise floor is the
    /// eight-word vector at byte `+0x48`, which runs five words *into* the
    /// filter-bank history — so the floor the voicing decision uses is the
    /// previous call's sub-band amplitudes.
    pub const TRK_V: usize = 0x2c;
    /// Byte `+0x72e` — newest filter-bank output row (`S+0x746`).
    pub const FB: usize = 0x72e / 2;
    /// Byte `+0x90e` — newest filter-bank exponent pair (`S+0x926`).
    pub const FB_EXP: usize = 0x90e / 2;
}

/// Word offsets inside the tone tracker (`state + 0x1370`).
pub(crate) mod trk {
    /// Byte `+0x02` — the cached band level for [`RATE`], seeded at reset.
    pub const LEVEL: usize = 1;
    /// Byte `+0x04` — the cached channel-unit length, seeded to `0x20`.
    pub const RATE: usize = 2;
    /// Byte `+0x06` — the hold budget: how many further half-frames may repeat
    /// the latched class.
    pub const HOLD: usize = 3;
    /// Byte `+0x08` — the last class emitted, and the hysteresis input the
    /// three detectors read as `st[4]`.
    pub const LAST: usize = 4;
    /// Byte `+0x0a` — per-half-frame class, indexed by the half.
    pub const CLASS: usize = 5;
    /// Byte `+0x0e` — per-half-frame amplitude pair, indexed by the half.
    pub const AMPS: usize = 7;
}
