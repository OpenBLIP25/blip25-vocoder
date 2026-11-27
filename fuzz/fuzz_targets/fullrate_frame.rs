//! The full-rate wire layer must never panic, whatever arrives.
//!
//! `fullrate::frame` is the entry point for a consumer that does its own
//! framing: dibits or soft bits in, info vectors out. The same input is read
//! three ways: as packed 18-byte frames, as 72 raw bytes used directly as
//! "dibits" (the type does not enforce the 0..=3 domain), and as 144 soft bits.
//! Each decoded frame then goes through the dequantizer, which keeps state from
//! one frame to the next.

#![no_main]

use blip25_vocoder::fullrate::dequantize::{decode_to_params, DecoderState};
use blip25_vocoder::fullrate::fec::SOFT_BITS;
use blip25_vocoder::fullrate::frame::{decode_frame, decode_frame_soft, encode_frame};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut state = DecoderState::new();

    for frame in data.as_chunks::<18>().0 {
        let dibits: [u8; 72] = core::array::from_fn(|i| (frame[i / 4] >> (6 - 2 * (i % 4))) & 3);
        let decoded = decode_frame(&dibits);
        let _ = decode_to_params(&decoded, &mut state);

        // Whatever the decoder settled on is in range for the encoder, and a
        // freshly encoded frame decodes to the same vectors with no errors.
        let again = decode_frame(&encode_frame(&decoded.info));
        assert_eq!(again.info, decoded.info);
        assert_eq!(again.error_total(), 0);
    }

    for raw in data.as_chunks::<72>().0 {
        let _ = decode_to_params(&decode_frame(raw), &mut state);
    }

    for soft in data.as_chunks::<SOFT_BITS>().0 {
        let soft = soft.map(|b| b as i8);
        let _ = decode_to_params(&decode_frame_soft(&soft), &mut state);
    }
});
