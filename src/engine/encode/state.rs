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
/// [`SPEC_ROW_WORDS`], newest first, and everything after them up to the
/// trackers at `+0x938`. The last items in it are the filter-bank exponent
/// pairs (`+0x926 .. +0x932`) and the three-deep voicing-bitmap history
/// (`+0x932 .. +0x938`). The analysis stages are handed this whole window;
/// [`sp`] names the offsets inside it.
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

/// `+0x630` — the pitch-continuity tracker's smoothed pitch (word 2 of the
/// seven-word tracker at `+0x62c`). The packer steers its choice among the
/// pitch slots towards it.
pub(crate) const S_PITCH_TARGET: usize = 0x630 / 2;

/// `+0x63a` — the pitch history: the fundamental at five half-frame slots
/// (current, mid-frame, previous, previous mid-frame, two frames back), in
/// units of 1/1024 of a spectrum bin. The packer picks its pitch from these,
/// which is why they are called candidates. The AGC follower reads the sixth
/// word from here (`+0x644`, the newest voicing ratio) as a confidence gate.
pub(crate) const S_PITCH_CAND: usize = 0x63a / 2;

/// `+0x644` — the voicing ratio of each of those five slots, Q15: small
/// means voiced. The packer treats it as the slot's pitch error.
pub(crate) const S_PITCH_ERR: usize = 0x644 / 2;

/// `+0x64e` — the band voicing measures: five slots of eight bands, Q15,
/// small meaning voiced.
pub(crate) const S_BANDS: usize = 0x64e / 2;

/// `+0x69e` — the band energies that go with [`S_BANDS`]: five slots of
/// eight mantissas, followed at `+0x6ee` by one block exponent per slot.
pub(crate) const S_BAND_MAGS: usize = 0x69e / 2;

/// `+0x6f8` — the spectral-envelope tracker.
pub(crate) const S_ENVELOPE: usize = 0x6f8 / 2;

/// `+0x710` — the envelope tracker's band match scores (tracker word
/// `0x0c`): three half-frames of eight error-to-energy ratios, newest first.
pub(crate) const S_BAND_MATCH: usize = 0x710 / 2;

/// `+0x740` — block exponents of [`S_BAND_MATCH`], one per half-frame.
pub(crate) const S_BAND_MATCH_EXP: usize = 0x740 / 2;

/// `+0x938` — the level and noise trackers. The AGC follower measures this
/// block too.
pub(crate) const S_TRACKERS: usize = 0x938 / 2;

/// Words in the window the analysis stages are handed at [`S_TRACKERS`]. The
/// trackers themselves end at word `0xc2`; the rest of the window is the
/// retained parameter block at [`S_PREV_PARAMS`], which those stages do not
/// touch.
pub(crate) const S_TRACKERS_WORDS: usize = 0x10c;

/// `+0x97c` — the trackers' classification history (tracker byte `+0x44`):
/// one activity bit per half-frame, the newest in bit 0. The packer reads
/// bit `slot + 2` as slot `slot`'s activity bit.
pub(crate) const S_ACTIVE_MASK: usize = 0x97c / 2;

/// `+0xab8` — the high-band activity flag (tracker byte `+0x180`), which the
/// voicing stage sets from the tracked energy of the upper eight sub-bands.
/// It is read by the sub-band weighting, the band-score floor and the
/// single-tone detector.
pub(crate) const S_HIGH_BAND_ACTIVE: usize = 0xab8 / 2;

/// `+0xabc` — the previous frame's parameter block.
pub(crate) const S_PREV_PARAMS: usize = 0xabc / 2;

/// `+0xb50` — the sub-band analysis state.
pub(crate) const S_SUBBAND: usize = 0xb50 / 2;

/// Words in the [`S_SUBBAND`] block.
pub(crate) const S_SUBBAND_WORDS: usize = 0x370;

/// `+0x1370` — the signalling-tone tracker; [`trk`] names the offsets
/// inside it.
pub(crate) const S_TONE_TRK: usize = 0x1370 / 2;

/// Words in the window the tone stages are handed at [`S_TONE_TRK`]. The
/// tracker is its first 13 words; the rest overlaps the allocation
/// descriptor and the start of the ring, and is never changed through this
/// window.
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

/// `+0x16a2` — the AGC follower's parameter and state vector: eleven words,
/// with one unused word before [`S_TONE_SEQ`].
pub(crate) const S_AGC: usize = 0x16a2 / 2;

/// `+0x16ba` — the 17-symbol signalling-sequence tracker.
pub(crate) const S_TONE_SEQ: usize = 0x16ba / 2;

/// Words in the [`S_TONE_SEQ`] block.
pub(crate) const S_TONE_SEQ_WORDS: usize = 0x12;

/// Word offsets inside the spectral block the caller passes as `S + 0x18`.
pub(crate) mod sp {
    /// Byte `+0x60c` — this frame's spectrum block exponent (`S+0x624`).
    pub const EXP: usize = 0x60c / 2;
    /// Byte `+0x622` — the pitch history and its voicing ratios (`S+0x63a`).
    /// The band-voicing stage takes the first eight words: the (current,
    /// mid-frame, previous) pitch triple at words 0..3 and the matching
    /// ratios at words 5..8.
    pub const MID: usize = 0x622 / 2;
    /// Byte `+0x636` — the eight-band voicing working block (`S+0x64e`).
    pub const BANDS: usize = 0x636 / 2;
    /// Words of that block the voicing stage touches.
    pub const BANDS_N: usize = 0x53;
    /// Byte `+0x686` — band energies, i.e. the working block at `+0x50`.
    pub const LVL: usize = 0x686 / 2;
    /// Byte `+0x6d6` — their block exponent, i.e. the working block at `+0xa0`.
    pub const LVL_EXP: usize = 0x6d6 / 2;
    /// Byte `+0x6e0` — the spectral-envelope tracker (`S+0x6f8`).
    pub const TRK: usize = 0x6e0 / 2;
    /// Words in that tracker: three three-deep one-word histories (words
    /// 0..9), three exponent words (9..12), three eight-word rows of band
    /// match scores (`0x0c..0x24`) and the rows' three exponents
    /// (`0x24..0x27`). It stops exactly where the filter-bank history begins.
    pub const TRK_N: usize = 0x27;
    /// Words of it the band-voicing stage is handed. That stage copies eight
    /// words from byte `+0x48`, which run five words into the filter-bank
    /// history, but reads only the first three of them (the score rows'
    /// exponents); the other five are copied back unchanged.
    pub const TRK_V: usize = 0x2c;
    /// Byte `+0x72e` — newest filter-bank output row (`S+0x746`).
    pub const FB: usize = 0x72e / 2;
    /// Byte `+0x90e` — newest filter-bank exponent pair (`S+0x926`).
    pub const FB_EXP: usize = 0x90e / 2;
}

/// Word offsets inside the tone tracker (`state + 0x1370`).
pub(crate) mod trk {
    /// Byte `+0x02` — the amplitude word sent with [`FORCED_ID`], seeded at
    /// reset.
    pub const FORCED_AMP: usize = 1;
    /// Byte `+0x04` — the tone id sent when the caller forces a tone frame
    /// (`flags & 0x4000`), seeded to `0x20`. Nothing else reads it.
    pub const FORCED_ID: usize = 2;
    /// Byte `+0x06` — the hold budget: how many further half-frames may repeat
    /// the latched class.
    pub const HOLD: usize = 3;
    /// Byte `+0x08` — the last class emitted, and the hysteresis input the
    /// three detectors read as `st[4]`.
    pub const LAST: usize = 4;
    /// Byte `+0x0a` — per-half-frame class, indexed by the half; `0xff` is
    /// "no tone".
    pub const CLASS: usize = 5;
    /// Byte `+0x0e` — per-half-frame amplitude pair, indexed by the half. The
    /// two words after the second pair (bytes `+0x16`, `+0x18`) are the
    /// detectors' two smoothed levels.
    pub const AMPS: usize = 7;
}
