//! The block codes must never panic and must correct what they claim to.
//!
//! Each input supplies an information word, an error pattern and a run of soft
//! bits. Arbitrary words, including ones with bits set above the codeword
//! width, go to every hard and soft decoder. Then a clean codeword is damaged
//! within the code's correction capacity (three bits for either Golay code, one
//! for Hamming) and must decode to the original word with the right error
//! count.

#![no_main]

use blip25_vocoder::fec::{
    golay_23_12_decode, golay_23_12_decode_soft, golay_23_12_encode, golay_24_12_decode,
    golay_24_12_decode_soft, golay_24_12_encode, hamming_15_11_decode, hamming_15_11_decode_soft,
    hamming_15_11_encode,
};
use libfuzzer_sys::fuzz_target;

/// Up to `max` distinct bit positions below `width`, chosen by `picks`.
fn error_pattern(picks: &[u8], width: u32, max: usize) -> u32 {
    picks
        .iter()
        .take(max)
        .fold(0, |pattern, &p| pattern | (1 << (u32::from(p) % width)))
}

fuzz_target!(|data: &[u8]| {
    let Some((head, soft)) = data.split_first_chunk::<9>() else {
        return;
    };
    let word = u32::from_le_bytes([head[0], head[1], head[2], head[3]]);
    let info = u16::from_le_bytes([head[4], head[5]]);
    let picks = &head[6..9];

    // Arbitrary received words, in and out of range.
    let _ = golay_23_12_decode(word);
    let _ = golay_24_12_decode(word);
    let _ = hamming_15_11_decode(word as u16);
    let _ = golay_23_12_encode(info);
    let _ = golay_24_12_encode(info);
    let _ = hamming_15_11_encode(info);

    // Damage within capacity is corrected exactly.
    let info12 = info & 0x0fff;
    let errors = error_pattern(picks, 23, 3);
    let decoded = golay_23_12_decode(golay_23_12_encode(info12) ^ errors);
    assert_eq!(
        (decoded.info, u32::from(decoded.errors)),
        (info12, errors.count_ones())
    );

    let errors = error_pattern(picks, 24, 3);
    let decoded = golay_24_12_decode(golay_24_12_encode(info12) ^ errors);
    assert_eq!(
        (decoded.info, u32::from(decoded.errors)),
        (info12, errors.count_ones())
    );

    let info11 = info & 0x07ff;
    let errors = error_pattern(picks, 15, 1) as u16;
    let decoded = hamming_15_11_decode(hamming_15_11_encode(info11) ^ errors);
    assert_eq!(
        (decoded.info, u32::from(decoded.errors)),
        (info11, errors.count_ones())
    );

    // Soft decoders: any magnitudes, including `i8::MIN`.
    for s in soft.as_chunks::<23>().0 {
        let _ = golay_23_12_decode_soft(&s.map(|b| b as i8));
    }
    for s in soft.as_chunks::<24>().0 {
        let _ = golay_24_12_decode_soft(&s.map(|b| b as i8));
    }
    for s in soft.as_chunks::<15>().0 {
        let _ = hamming_15_11_decode_soft(&s.map(|b| b as i8));
    }
});
