//! The half-rate wire layer must never panic, whatever arrives.
//!
//! `halfrate::frame` is the entry point for a consumer that does its own
//! framing. The same input is read as packed 9-byte FEC frames, as 7-byte
//! no-FEC frames, as 36 raw bytes used directly as "dibits" (the type does not
//! enforce the 0..=3 domain), and as 72 soft bits. Each decoded frame then goes
//! through the dequantizer, which keeps state from one frame to the next and
//! dispatches voice, tone and erasure frames.

#![no_main]

use blip25_vocoder::halfrate::dequantize::{decode_to_params, DecoderState};
use blip25_vocoder::halfrate::frame::{
    decode_frame, decode_frame_soft, encode_frame, pack_natural, unpack_natural, DIBITS_PER_FRAME,
    SOFT_BITS,
};
use blip25_vocoder::halfrate::{fields_from_fec, fields_from_natural};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut state = DecoderState::new();

    for frame in data.as_chunks::<9>().0 {
        let dibits: [u8; DIBITS_PER_FRAME] =
            core::array::from_fn(|i| (frame[i / 4] >> (6 - 2 * (i % 4))) & 3);
        let decoded = decode_frame(&dibits);
        let _ = decode_to_params(&decoded.info, &mut state);
        let _ = fields_from_fec(frame);

        // Whatever the decoder settled on is in range for the encoder, and a
        // freshly encoded frame decodes to the same vectors with no errors.
        let again = decode_frame(&encode_frame(&decoded.info));
        assert_eq!(again.info, decoded.info);
        assert_eq!(again.error_total(), 0);
    }

    for frame in data.as_chunks::<7>().0 {
        let info = unpack_natural(frame);
        let _ = decode_to_params(&info, &mut state);
        let _ = fields_from_natural(frame);
        // Only the 49 info bits survive; the 7 padding bits are dropped.
        assert_eq!(unpack_natural(&pack_natural(&info)), info);
    }

    for raw in data.as_chunks::<DIBITS_PER_FRAME>().0 {
        let _ = decode_to_params(&decode_frame(raw).info, &mut state);
    }

    for soft in data.as_chunks::<SOFT_BITS>().0 {
        let soft = soft.map(|b| b as i8);
        let _ = decode_to_params(&decode_frame_soft(&soft).info, &mut state);
    }
});
