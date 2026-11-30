//! Bit-packing and bit-slicing primitives shared across wire formats.
//!
//! Wire formats in this crate pack fields at non-byte-aligned boundaries
//! and use specific bit orderings defined by their respective specs.
//! This module hosts the spec-traceable primitives that wire layers
//! compose.

/// Single entry in a bit-prioritization table: one quantized parameter
/// bit `(src_param, src_bit)` is transmitted at `(dst_vec, dst_bit)`
/// within the info-vector bundle.
///
/// Used by both [`crate::fullrate::priority`] (BABA-A §10) and
/// [`crate::halfrate::priority`] (BABA-A §16.7). The bit-priority tables in
/// `src/generated/` are `BitMap { ... }` literals, so this type must be in
/// scope at each `include!` site.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BitMap {
    pub src_param: u8,
    pub src_bit: u8,
    pub dst_vec: u8,
    pub dst_bit: u8,
}

/// Scatter the parameter bits of `b` into `V` info vectors as `map` directs.
/// All bit positions are LSB-first (bit 0 = LSB).
pub(crate) fn prioritize<const P: usize, const V: usize>(map: &[BitMap], b: &[u16; P]) -> [u16; V] {
    let mut u = [0u16; V];
    for m in map {
        let bit = (b[m.src_param as usize] >> m.src_bit) & 1;
        u[m.dst_vec as usize] |= bit << m.dst_bit;
    }
    u
}

/// Gather the info-vector bits of `u` back into `P` parameters as `map`
/// directs. Inverse of [`prioritize`]; parameters the map does not mention
/// stay zero.
pub(crate) fn deprioritize<const V: usize, const P: usize>(
    map: &[BitMap],
    u: &[u16; V],
) -> [u16; P] {
    let mut b = [0u16; P];
    for m in map {
        let bit = (u[m.dst_vec as usize] >> m.dst_bit) & 1;
        b[m.src_param as usize] |= bit << m.src_bit;
    }
    b
}

/// Mask with the low `width` bits set, for `width ≤ 16`.
pub(crate) const fn low_bits(width: u8) -> u16 {
    ((1u32 << width) - 1) as u16
}

/// Clear the bits of each word above its declared width.
pub(crate) fn mask_to_widths<const V: usize>(words: &[u16; V], widths: &[u8; V]) -> [u16; V] {
    core::array::from_fn(|i| words[i] & low_bits(widths[i]))
}

/// Sum of a width table, for compile-time checks on the frame layouts.
pub(crate) const fn total_width(widths: &[u8]) -> usize {
    let mut total = 0;
    let mut i = 0;
    while i < widths.len() {
        total += widths[i] as usize;
        i += 1;
    }
    total
}

/// A run of bits in transmission order.
pub(crate) trait BitStore {
    fn bit(&self, index: usize) -> bool;

    /// Write one bit. Bits are only ever written into a store that starts
    /// out cleared, so an implementation need not clear a set bit.
    fn put_bit(&mut self, index: usize, bit: bool);
}

/// Packed bytes, most significant bit of each byte first.
impl BitStore for [u8] {
    #[inline]
    fn bit(&self, index: usize) -> bool {
        (self[index / 8] >> (7 - index % 8)) & 1 != 0
    }

    #[inline]
    fn put_bit(&mut self, index: usize, bit: bool) {
        self[index / 8] |= u8::from(bit) << (7 - index % 8);
    }
}

/// The engine's payload: one bit per word.
impl BitStore for [i16] {
    #[inline]
    fn bit(&self, index: usize) -> bool {
        self[index] & 1 != 0
    }

    #[inline]
    fn put_bit(&mut self, index: usize, bit: bool) {
        self[index] = i16::from(bit);
    }
}

/// Lay `fields` end to end at the start of a cleared `store`, field `i`
/// contributing its low `widths[i]` bits, most significant first. Returns the
/// number of bits written.
#[inline]
pub(crate) fn write_fields<S, T>(fields: &[T], widths: &[u8], store: &mut S) -> usize
where
    S: BitStore + ?Sized,
    T: Copy + Into<u16>,
{
    let mut at = 0;
    for (&field, &width) in fields.iter().zip(widths) {
        let field: u16 = field.into();
        for k in (0..width).rev() {
            store.put_bit(at, (field >> k) & 1 != 0);
            at += 1;
        }
    }
    at
}

/// Cut the start of `store` into fields of the given widths. Inverse of
/// [`write_fields`].
#[inline]
pub(crate) fn read_fields<S, const N: usize>(store: &S, widths: &[u8; N]) -> [u16; N]
where
    S: BitStore + ?Sized,
{
    let mut at = 0;
    widths.map(|width| {
        let mut field = 0;
        for _ in 0..width {
            field = (field << 1) | u16::from(store.bit(at));
            at += 1;
        }
        field
    })
}

/// Unpack `N` dibit symbols from `N / 4` bytes, first symbol in the top two
/// bits of the first byte.
pub(crate) fn unpack_dibits<const N: usize>(bytes: &[u8]) -> [u8; N] {
    // A dibit is two bits wide, so the narrowing cannot lose anything.
    read_fields(bytes, &[2; N]).map(|dibit| dibit as u8)
}

/// Pack dibit symbols four to a byte. Inverse of [`unpack_dibits`]. Every
/// byte of `out` is overwritten.
pub(crate) fn pack_dibits<const N: usize>(dibits: &[u8; N], out: &mut [u8]) {
    out.fill(0);
    write_fields(dibits, &[2; N], out);
}

/// Deterministic inputs shared by the wire-layer unit tests.
#[cfg(test)]
pub(crate) mod testutil {
    use super::low_bits;

    /// The Numerical Recipes 32-bit linear congruential generator.
    pub(crate) struct Lcg(pub u32);

    impl Lcg {
        pub(crate) fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
            self.0
        }
    }

    /// Pseudo-random words, each confined to its declared width.
    pub(crate) fn sample_words<const N: usize>(seed: u32, widths: &[u8; N]) -> [u16; N] {
        let mut lcg = Lcg(seed);
        core::array::from_fn(|i| (lcg.next() as u16) & low_bits(widths[i]))
    }

    /// Inflate a hard dibit stream into soft bits of uniform confidence,
    /// high bit of each dibit first.
    pub(crate) fn dibits_to_soft<const BITS: usize>(dibits: &[u8], confidence: i8) -> [i8; BITS] {
        assert_eq!(dibits.len() * 2, BITS);
        core::array::from_fn(|i| {
            let bit = (dibits[i / 2] >> (1 - i % 2)) & 1;
            if bit == 1 {
                confidence
            } else {
                -confidence
            }
        })
    }
}
