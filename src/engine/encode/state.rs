//! Word offsets into the encoder state block.

/// The number of words the encoder state block occupies.
pub(crate) const ENC_STATE_WORDS: usize = 0xb80;

/// `S+0x018` — the magnitude-squared spectrum block, through to the newest
/// filter-bank exponent pair at `S+0x92e`. This is what `0x1030e020` and
/// `0x1030f710` are both given.
pub(crate) const SPEC: usize = 0x18 / 2;

pub(crate) const SPEC_W: usize = 0x490;

/// `S+0x21c`, `S+0x420` — the two older spectrum rows.
pub(crate) const SPEC_ROW1: usize = 0x21c / 2;

pub(crate) const SPEC_ROW2: usize = 0x420 / 2;

/// `0x102` words — 129 `i32` bins — per row.
pub(crate) const ROW_W: usize = 0x102;

/// `S+0x624` — the newest row's block exponent; `+0x626`, `+0x628` the others.
pub(crate) const EXP0: usize = 0x624 / 2;

/// `S+0x63a` — the packer's per-slot analysis vectors; the follower reads one
/// word out of them (`ctrl[5]`, i.e. `S+0x644`) as a confidence gate.
pub(crate) const FOLLOW_CTRL: usize = 0x63a / 2;

/// `S+0x938` — the level and noise trackers.
pub(crate) const TRK: usize = 0x938 / 2;

/// `S+0x938` — the level / noise tracker block the AGC follower measures.
pub(crate) const LEVEL: usize = 0x938 / 2;

pub(crate) const TRK_W: usize = 0x10c;

/// `S+0xab8` — the tone classifier's enable word (tracker byte `+0x180`).
pub(crate) const TONE_ENABLE: usize = 0xab8 / 2;

/// `S+0xabc` — the previous frame's parameter block.
pub(crate) const PBLK: usize = 0xabc / 2;

/// `S+0xb50` — the sub-band analysis sub-state.
pub(crate) const SUB: usize = 0xb50 / 2;

pub(crate) const SUB_W: usize = 0x370;

/// `S+0x1370` — the signalling / tone tracker.
pub(crate) const TONE_TRK: usize = 0x1370 / 2;

pub(crate) const TONE_TRK_W: usize = 0x20;

/// `S+0x138a` — the bit-allocation vector.
pub(crate) const CFG: usize = 0x138a / 2;

/// `S+0x13a4` — the 383-word analysis history ring.
pub(crate) const RING: usize = 0x13a4 / 2;

pub(crate) const RING_W: usize = 0x17f;

/// `S+0x13dc` — where the 199-tap Hamming analysis starts inside the ring,
/// i.e. 28 words in.
pub(crate) const RING_ANALYSIS: usize = 0x1c;

/// `S+0x16a2` — the AGC follower's own 12-word parameter / state vector.
pub(crate) const AGC: usize = 0x16a2 / 2;

/// `S+0x16ba` — the 17-symbol signalling sequence tracker.
pub(crate) const SEQ: usize = 0x16ba / 2;

pub(crate) const SEQ_W: usize = 0x12;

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
