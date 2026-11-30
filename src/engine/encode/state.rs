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

/// `+0x62c` — the seven-word pitch-continuity tracker; [`pitch_trk`] names
/// the offsets inside it.
pub(crate) const S_PITCH_TRK: usize = 0x62c / 2;

/// `+0x630` — the pitch-continuity tracker's smoothed pitch
/// ([`pitch_trk::SMOOTHED`]). The packer steers its choice among the pitch
/// slots towards it.
pub(crate) const S_PITCH_TARGET: usize = S_PITCH_TRK + pitch_trk::SMOOTHED;

/// `+0x632` — the pitch-continuity tracker's long-term mean
/// ([`pitch_trk::MEAN`]) and, in the next word, its prediction
/// ([`pitch_trk::PREDICTED`]).
pub(crate) const S_PITCH_MEAN: usize = S_PITCH_TRK + pitch_trk::MEAN;

/// `+0x63a` — the pitch history: the fundamental at five half-frame slots
/// (current, mid-frame, previous, previous mid-frame, two frames back), in
/// units of 1/1024 of a spectrum bin. The packer picks its pitch from these,
/// which is why they are called candidates. The AGC follower reads the sixth
/// word from here (`+0x644`, the newest voicing ratio) as a confidence gate.
/// [`hist`] names the offsets inside the ten-word history.
pub(crate) const S_PITCH_CAND: usize = 0x63a / 2;

/// `+0x644` — the voicing ratio of each of those five slots, Q15: small
/// means voiced ([`hist::RATIO`]). The packer treats it as the slot's pitch
/// error.
pub(crate) const S_PITCH_ERR: usize = S_PITCH_CAND + hist::RATIO;

/// `+0x64e` — the band voicing measures: five slots of eight bands, Q15,
/// small meaning voiced. It heads the band voicing working block; [`vb`]
/// names the offsets inside it.
pub(crate) const S_BANDS: usize = 0x64e / 2;

/// `+0x69e` — the band energies that go with [`S_BANDS`] ([`vb::ENERGY`]):
/// five slots of eight mantissas, followed at `+0x6ee` by one block exponent
/// per slot.
pub(crate) const S_BAND_MAGS: usize = S_BANDS + vb::ENERGY;

/// `+0x6ee` — block exponents of [`S_BAND_MAGS`] ([`vb::ENERGY_EXP`]), one
/// per slot.
pub(crate) const S_BAND_MAGS_EXP: usize = S_BANDS + vb::ENERGY_EXP;

/// `+0x6f8` — the spectral-envelope tracker; [`env`] names the offsets
/// inside it.
pub(crate) const S_ENVELOPE: usize = 0x6f8 / 2;

/// `+0x70a` — the envelope tracker's three exponent words (tracker words
/// 9..12), the first of which is [`env::ENERGY_EXP`].
pub(crate) const S_ENVELOPE_EXP: usize = S_ENVELOPE + env::ENERGY_EXP;

/// `+0x710` — the envelope tracker's band match scores
/// ([`env::BAND_MATCH`]): three half-frames of eight error-to-energy ratios,
/// newest first.
pub(crate) const S_BAND_MATCH: usize = S_ENVELOPE + env::BAND_MATCH;

/// `+0x740` — block exponents of [`S_BAND_MATCH`]
/// ([`env::BAND_MATCH_EXP`]), one per half-frame.
pub(crate) const S_BAND_MATCH_EXP: usize = S_ENVELOPE + env::BAND_MATCH_EXP;

/// `+0x938` — the level and noise trackers; [`lvl`] names the offsets
/// inside the block. The AGC follower measures this block too.
pub(crate) const S_TRACKERS: usize = 0x938 / 2;

/// Words in the window the analysis stages are handed at [`S_TRACKERS`]. The
/// trackers themselves end at word `0xc2`; the rest of the window is the
/// retained parameter block at [`S_PREV_PARAMS`], which those stages do not
/// touch.
pub(crate) const S_TRACKERS_WORDS: usize = 0x10c;

/// `+0x97c` — the trackers' classification history ([`lvl::ACTIVE_MASK`]):
/// one activity bit per half-frame, the newest in bit 0. The packer reads
/// bit `slot + 2` as slot `slot`'s activity bit.
pub(crate) const S_ACTIVE_MASK: usize = S_TRACKERS + lvl::ACTIVE_MASK;

/// `+0xab8` — the high-band activity flag ([`lvl::HIGH_BAND_ACTIVE`]), which
/// the voicing stage sets from the tracked energy of the upper eight
/// sub-bands. It is read by the sub-band weighting, the band-score floor and
/// the single-tone detector.
pub(crate) const S_HIGH_BAND_ACTIVE: usize = S_TRACKERS + lvl::HIGH_BAND_ACTIVE;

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

/// Word offsets inside the spectral block the caller passes as `S + 0x18`
/// ([`S_SPEC`]).
pub(crate) mod sp {
    use super::{vb, S_BANDS, S_ENVELOPE, S_PITCH_CAND, S_PITCH_TRK, S_SPEC, S_SPEC_EXP};

    /// Byte `+0x60c` — this frame's spectrum block exponent (`S+0x624`).
    pub const EXP: usize = S_SPEC_EXP - S_SPEC;
    /// Byte `+0x614` — the seven-word pitch-continuity tracker (`S+0x62c`,
    /// [`pitch_trk`](super::pitch_trk)).
    pub const PITCH_TRK: usize = S_PITCH_TRK - S_SPEC;
    /// Byte `+0x622` — the pitch history and its voicing ratios (`S+0x63a`,
    /// [`hist`](super::hist)). The band-voicing stage takes the first eight
    /// words: the (current, mid-frame, previous) pitch triple at words 0..3
    /// and the matching ratios at words 5..8.
    pub const MID: usize = S_PITCH_CAND - S_SPEC;
    /// Byte `+0x636` — the eight-band voicing working block (`S+0x64e`,
    /// [`vb`]).
    pub const BANDS: usize = S_BANDS - S_SPEC;
    /// Words of that block the voicing stage touches.
    pub const BANDS_N: usize = 0x53;
    /// Byte `+0x686` — band energies, i.e. the working block at `+0x50`.
    pub const LVL: usize = BANDS + vb::ENERGY;
    /// Byte `+0x6d6` — their block exponent, i.e. the working block at `+0xa0`.
    pub const LVL_EXP: usize = BANDS + vb::ENERGY_EXP;
    /// Byte `+0x6e0` — the spectral-envelope tracker (`S+0x6f8`,
    /// [`env`](super::env)).
    pub const TRK: usize = S_ENVELOPE - S_SPEC;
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
    /// Byte `+0x91a` — this frame's band-voicing bitmap (`S+0x932`), band 0
    /// in bit 7. It heads a three-deep history.
    pub const VOICED: usize = 0x91a / 2;
    /// Byte `+0x91c` — the previous frame's band-voicing bitmap.
    pub const VOICED_PREV: usize = VOICED + 1;
    /// Byte `+0x91e` — the band-voicing bitmap of two frames back.
    pub const VOICED_OLDEST: usize = VOICED + 2;
}

/// Word offsets inside the seven-word pitch-continuity tracker
/// ([`S_PITCH_TRK`], `state + 0x62c`). Each doc gives the byte offset from
/// the state base.
pub(crate) mod pitch_trk {
    /// `+0x62c` — mantissa of the pitch trend, the frame-to-frame change.
    pub const TREND: usize = 0;
    /// `+0x62e` — exponent of the pitch trend.
    pub const TREND_EXP: usize = 1;
    /// `+0x630` — the smoothed pitch
    /// ([`S_PITCH_TARGET`](super::S_PITCH_TARGET)).
    pub const SMOOTHED: usize = 2;
    /// `+0x632` — the long-term pitch mean
    /// ([`S_PITCH_MEAN`](super::S_PITCH_MEAN)).
    pub const MEAN: usize = 3;
    /// `+0x634` — the prediction of the next frame's pitch.
    pub const PREDICTED: usize = 4;
    /// `+0x636` — confidence in the prediction: `0x7fff` when it was just
    /// re-based, decaying by 0.9 per frame after that.
    pub const CONFIDENCE: usize = 5;
    /// `+0x638` — count of consecutive frames whose pitch moved by less than
    /// 15 %.
    pub const STABLE_RUN: usize = 6;
}

/// Word offsets inside the ten-word pitch history ([`S_PITCH_CAND`],
/// `state + 0x63a`, [`sp::MID`]): the pitch at five half-frame slots followed
/// by the voicing ratio (Q15, small means voiced) at the same five. Slot 0 is
/// the current frame, 1 the mid-frame, 2 the previous frame, 3 the previous
/// mid-frame and 4 two frames back. Each doc gives the byte offset from the
/// state base.
pub(crate) mod hist {
    /// Slots in each of the two histories.
    pub const SLOTS: usize = 5;
    /// `+0x63a` — the current frame's pitch, and the base of the pitch slots.
    pub const PITCH: usize = 0;
    /// `+0x63c` — the mid-frame pitch.
    pub const PITCH_MID: usize = 1;
    /// `+0x63e` — the previous frame's pitch.
    pub const PITCH_PREV: usize = 2;
    /// `+0x644` — the current frame's voicing ratio
    /// ([`S_PITCH_ERR`](super::S_PITCH_ERR)), and the base of the ratio
    /// slots.
    pub const RATIO: usize = 5;
    /// `+0x646` — the mid-frame voicing ratio.
    pub const RATIO_MID: usize = 6;
    /// `+0x648` — the previous frame's voicing ratio.
    pub const RATIO_PREV: usize = 7;
}

/// Word offsets inside the band voicing working block ([`S_BANDS`],
/// `state + 0x64e`, [`sp::BANDS`]). It holds three histories of five
/// half-frame slots each; slot 0 is the current frame, 1 the mid-frame and 2
/// the previous frame, as in [`hist`].
pub(crate) mod vb {
    /// Bands, and so words, in one slot of the measures or of the energies.
    pub const ROW: usize = 8;
    /// Slots in each history.
    pub const SLOTS: usize = 5;
    /// Byte `+0x00` — the band voicing measures (Q15, small means voiced),
    /// eight per slot. This is the current frame's row.
    pub const MEASURE: usize = 0;
    /// Byte `+0x10` — the mid-frame voicing measures.
    pub const MEASURE_MID: usize = 0x10 / 2;
    /// Byte `+0x20` — the previous frame's voicing measures.
    pub const MEASURE_PREV: usize = 0x20 / 2;
    /// Byte `+0x50` — the band energy mantissas
    /// ([`S_BAND_MAGS`](super::S_BAND_MAGS), [`sp::LVL`](super::sp::LVL)),
    /// eight per slot. This is the current frame's row.
    pub const ENERGY: usize = 0x50 / 2;
    /// Byte `+0x60` — the mid-frame band energies.
    pub const ENERGY_MID: usize = 0x60 / 2;
    /// Byte `+0x70` — the previous frame's band energies.
    pub const ENERGY_PREV: usize = 0x70 / 2;
    /// Byte `+0xa0` — the block exponent of each slot's energies
    /// ([`S_BAND_MAGS_EXP`](super::S_BAND_MAGS_EXP),
    /// [`sp::LVL_EXP`](super::sp::LVL_EXP)), one word per slot. This is the
    /// current frame's.
    pub const ENERGY_EXP: usize = 0xa0 / 2;
    /// Byte `+0xa2` — the block exponent of the mid-frame energies.
    pub const ENERGY_EXP_MID: usize = 0xa2 / 2;
    /// Byte `+0xa4` — the block exponent of the previous frame's energies.
    pub const ENERGY_EXP_PREV: usize = 0xa4 / 2;
}

/// Word offsets inside the spectral-envelope tracker ([`S_ENVELOPE`],
/// `state + 0x6f8`, [`sp::TRK`]). Each doc gives the byte offset from the
/// start of the tracker. Every history here is three half-frames deep, newest
/// first.
pub(crate) mod env {
    /// Byte `+0x00` — the linear phase offset history.
    pub const PHASE: usize = 0x00;
    /// Byte `+0x12` — the shared exponent of this half-frame's band energies
    /// ([`S_ENVELOPE_EXP`](super::S_ENVELOPE_EXP)). It is the first of three
    /// words that reset seeds alike; the envelope stage reads and writes
    /// only this one.
    pub const ENERGY_EXP: usize = 0x12 / 2;
    /// Byte `+0x18` — the band match scores
    /// ([`S_BAND_MATCH`](super::S_BAND_MATCH)): three rows of
    /// [`BAND_MATCH_ROW`] error-to-energy ratios.
    pub const BAND_MATCH: usize = 0x18 / 2;
    /// Words per [`BAND_MATCH`] row: one per band.
    pub const BAND_MATCH_ROW: usize = 8;
    /// Byte `+0x48` — the block exponent of each [`BAND_MATCH`] row
    /// ([`S_BAND_MATCH_EXP`](super::S_BAND_MATCH_EXP)).
    pub const BAND_MATCH_EXP: usize = 0x48 / 2;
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
    /// Byte `+0x08` — the last class emitted, and the hysteresis input of
    /// the three detectors.
    pub const LAST: usize = 4;
    /// Byte `+0x0a` — per-half-frame class, indexed by the half; `0xff` is
    /// "no tone".
    pub const CLASS: usize = 5;
    /// Byte `+0x0e` — per-half-frame amplitude pair, indexed by the half. The
    /// two words after the second pair are the detectors' two smoothed
    /// levels, [`TONE_LEVEL`] and [`REST_LEVEL`].
    pub const AMPS: usize = 7;
    /// Byte `+0x00` — whether the frame tail's tone entry was forced by the
    /// caller: 1 after a forced frame, 0 after any other.
    pub const FORCED: usize = 0;
    /// Byte `+0x16` — the detectors' smoothed log level of the tone itself:
    /// the spectral peak for a single tone, the band for a fixed-band tone.
    pub const TONE_LEVEL: usize = 0xb;
    /// Byte `+0x18` — the smoothed log level of the rest of the frame, the
    /// energy outside that peak or band.
    pub const REST_LEVEL: usize = 0xc;
}

/// `+0x000` — the input high-pass's memory: six `i32`.
pub(crate) const S_DC_BLOCKER: usize = 0;

/// Words the reset path of `enc_init` zeroes, from the state base: everything
/// below `+0x16e0`.
pub(crate) const S_RESET_WORDS: usize = 0x16e0 / 2;

/// Word offsets inside the level and noise tracker block ([`S_TRACKERS`],
/// `state + 0x938`). Each doc gives the byte offset from the start of that
/// block. The trackers advance once per 10 ms half-frame, so a "step" below
/// is a half-frame.
pub(crate) mod lvl {
    /// Byte `+0x00` — the sixteen band energies of the previous step, as
    /// `i32` word pairs.
    pub const PREV_ENERGY: usize = 0x00;
    /// Byte `+0x40` — the background-floor latch, an `i32`: the running
    /// minimum of the band-level total of a background-level frame.
    pub const FLOOR_LATCH: usize = 0x40 / 2;
    /// Byte `+0x44` — the classification history
    /// ([`S_ACTIVE_MASK`](super::S_ACTIVE_MASK)): one activity bit per step,
    /// the newest in bit 0.
    pub const ACTIVE_MASK: usize = 0x44 / 2;
    /// Byte `+0x48` — the long-term level, in 1/256 dB.
    pub const LONG_TERM: usize = 0x48 / 2;
    /// Byte `+0x4a` — this step's log mean energy, in 1/256 dB.
    pub const FRAME_LEVEL: usize = 0x4a / 2;
    /// Byte `+0x4c` — the classification gate; only its low byte is used.
    /// Nothing writes it after reset.
    pub const GATE: usize = 0x4c / 2;
    /// Byte `+0x4e` — the floor hold length, in steps: the value the band
    /// hold countdowns are reloaded with. Nothing writes it after reset.
    pub const FLOOR_HOLD: usize = 0x4e / 2;
    /// Byte `+0x50` — the background level, in 1/256 dB.
    pub const BACKGROUND: usize = 0x50 / 2;
    /// Byte `+0x52` — the sixteen band noise floors: mantissas of base-2
    /// logarithms of band energy.
    pub const NOISE_FLOOR: usize = 0x52 / 2;
    /// Byte `+0x72` — the noise floors' sixteen exponents.
    pub const NOISE_FLOOR_EXP: usize = 0x72 / 2;
    /// Byte `+0x92` — the sixteen bands' running minima.
    pub const NOISE_MIN: usize = 0x92 / 2;
    /// Byte `+0xb2` — the running minima's sixteen exponents.
    pub const NOISE_MIN_EXP: usize = 0xb2 / 2;
    /// Byte `+0xd2` — the sixteen hold countdowns of the running minima.
    pub const NOISE_HOLD: usize = 0xd2 / 2;
    /// Byte `+0xf2` — the block exponent of [`PREV_ENERGY`].
    pub const PREV_ENERGY_EXP: usize = 0xf2 / 2;
    /// Byte `+0xf4` — the energy-weighted mean distance of the low six bands
    /// above their noise floors.
    pub const WEIGHTED_DIST: usize = 0xf4 / 2;
    /// Byte `+0xf6` — the classified level: [`CLASS_LEVEL_N`] steps, newest
    /// first.
    pub const CLASS_LEVEL: usize = 0xf6 / 2;
    /// Words in the [`CLASS_LEVEL`] history.
    pub const CLASS_LEVEL_N: usize = 6;
    /// Byte `+0x102` — how far each of the eight band pairs stands above its
    /// noise floor: three steps of [`PAIR_DIST_ROW`] words, newest first.
    pub const PAIR_DIST: usize = 0x102 / 2;
    /// Words per [`PAIR_DIST`] row: one per band pair.
    pub const PAIR_DIST_ROW: usize = 8;
    /// Byte `+0x122` — the oldest of the three [`PAIR_DIST`] rows.
    pub const PAIR_DIST_OLDEST: usize = PAIR_DIST + 2 * PAIR_DIST_ROW;
    /// Byte `+0x132` — band 0's own distance above its noise floor: three
    /// steps, newest first.
    pub const BAND0_DIST: usize = 0x132 / 2;
    /// Byte `+0x138` — the startup counter: steps since reset, saturating
    /// at 8.
    pub const STARTUP: usize = 0x138 / 2;
    /// Byte `+0x13a` — the mean-level word: the smoothed mean of the sixteen
    /// band log energies.
    pub const MEAN_LEVEL: usize = 0x13a / 2;
    /// Byte `+0x13c` — the wideband energy tracker's mantissa.
    pub const WIDEBAND: usize = 0x13c / 2;
    /// Byte `+0x13e` — the wideband energy tracker's exponent.
    pub const WIDEBAND_EXP: usize = 0x13e / 2;
    /// Byte `+0x140` — the sixteen tracked band energies. Only the upper
    /// eight, from [`HIGH_BAND_ENERGY`], are ever updated.
    pub const BAND_ENERGY: usize = 0x140 / 2;
    /// Byte `+0x150` — the tracked energies of the upper eight sub-bands:
    /// the second half of [`BAND_ENERGY`].
    pub const HIGH_BAND_ENERGY: usize = BAND_ENERGY + 8;
    /// Byte `+0x160` — the band energies' sixteen exponents.
    pub const BAND_ENERGY_EXP: usize = 0x160 / 2;
    /// Byte `+0x170` — the exponents of [`HIGH_BAND_ENERGY`]: the second
    /// half of [`BAND_ENERGY_EXP`].
    pub const HIGH_BAND_ENERGY_EXP: usize = BAND_ENERGY_EXP + 8;
    /// Byte `+0x180` — the high-band activity flag
    /// ([`S_HIGH_BAND_ACTIVE`](super::S_HIGH_BAND_ACTIVE)).
    pub const HIGH_BAND_ACTIVE: usize = 0x180 / 2;
    /// Byte `+0x182` — the vote register behind the high-band activity flag:
    /// a shift register of per-frame high-band votes, the newest in bit 0.
    pub const HIGH_BAND_VOTES: usize = 0x182 / 2;
}

/// Word offsets inside the sub-band analysis block ([`S_SUBBAND`],
/// `state + 0xb50`).
pub(crate) mod sb {
    /// Byte `+0x000` — the sub-band history: [`ROWS`] rows of [`ROW_WORDS`]
    /// amplitudes, one row per sub-band, newest last.
    pub const HIST: usize = 0;
    /// Sub-bands, and so rows in the history.
    pub const ROWS: usize = 16;
    /// Words in one history row.
    pub const ROW_WORDS: usize = 49;
    /// Byte `+0x620` — the block exponents of the [`SEGMENTS`] segments the
    /// history was written in, oldest first.
    pub const SEG_EXP: usize = 0x620 / 2;
    /// Byte `+0x62c` — the newest segment's exponent, which is also the
    /// exponent the interpolation history at [`INTERP_HIST`] is held at.
    pub const HIST_EXP: usize = 0x62c / 2;
    /// Byte `+0x62e` — the segments' start offsets inside the 58-sample
    /// window the sub-band spectrum is taken over.
    pub const SEG_EDGE: usize = 0x62e / 2;
    /// Segments the history is described by.
    pub const SEGMENTS: usize = 7;
    /// Byte `+0x63c` — the interpolation filter's history: five sixteen-word
    /// transform rows.
    pub const INTERP_HIST: usize = 0x63c / 2;
    /// Byte `+0x6dc` — the sample-phase accumulator: new samples not yet
    /// made into an eight-sample hop.
    pub const PHASE: usize = 0x6dc / 2;
}

/// Word offsets inside the bit-allocation descriptor ([`S_ALLOC`]).
pub(crate) mod alloc {
    /// Words in the descriptor.
    pub const WORDS: usize = 13;
    /// Word 0 — the codec: 0 is IMBE, anything else AMBE.
    pub const MODE: usize = 0;
    /// Word 1 — the slot base: the half-frame slot the packer codes as
    /// half-frame 0. Both allocation routines set it to 1.
    pub const SLOT_BASE: usize = 1;
    /// Word 2 — the total payload bits.
    pub const TOTAL_BITS: usize = 2;
    /// Word 4 — the width of the voicing field.
    pub const VOICING_BITS: usize = 4;
    /// Word 5 — the width of the pitch field.
    pub const PITCH_BITS: usize = 5;
}
