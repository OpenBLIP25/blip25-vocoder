//! Driving this crate from a protocol it does not implement — DMR, NXDN/IDAS,
//! or anything else carrying the half-rate AMBE+2 codec frame.
//!
//! The 49→72-bit voice-frame FEC is **the codec's**, not any protocol's: the
//! same extended Golay(24,12) on `c₀`, Golay(23,12) plus `û₀`-seeded PN on
//! `c₁`, and uncoded `c₂`/`c₃` carry P25 Phase 2, DMR Tier II/III and NXDN
//! alike. What differs between them is the interleave that lays those 72 bits
//! onto the air, and the burst framing around it.
//!
//! So the split is:
//!
//! | you supply | this crate supplies |
//! |---|---|
//! | burst framing, sync, signalling | — |
//! | your protocol's (de)interleave | — |
//! | — | the shared FEC core (`encode_code_vectors` / `decode_code_vectors`) |
//! | — | the vocoder (`encode_info` / `decode_info`) |
//!
//! `decode_frame` and `encode_frame` exist too, but they prepend P25 Phase 2's
//! Annex-S interleave — they are the P25 adapter, not the shared path. A
//! foreign protocol wants the `*_code_vectors` pair.
//!
//! Run: `cargo run --release -p blip25-vocoder --example foreign_protocol`

use blip25_vocoder::halfrate::frame::{
    decode_code_vectors, decode_code_vectors_soft, encode_code_vectors, SoftCodeVectors,
    CODE_WIDTHS,
};
use blip25_vocoder::vocoder::{FrameStatus, Rate, Vocoder, FRAME_SAMPLES};

/// The four code vectors as a flat bit stream, first-transmitted bit first.
///
/// `c₀..c₃` are LSB-aligned in their `u32`s and are 24, 23, 11 and 14 bits
/// wide, so the highest-indexed bit of each is the one that goes out first.
/// Your interleave takes over from here.
fn code_vectors_to_bits(c: &[u32; 4]) -> Vec<u8> {
    let mut bits = Vec::with_capacity(72);
    for (i, &word) in c.iter().enumerate() {
        for k in (0..CODE_WIDTHS[i] as usize).rev() {
            bits.push(((word >> k) & 1) as u8);
        }
    }
    bits
}

/// Inverse of [`code_vectors_to_bits`] — what your deinterleave should feed.
fn bits_to_code_vectors(bits: &[u8]) -> [u32; 4] {
    let mut at = 0usize;
    core::array::from_fn(|i| {
        let mut word = 0u32;
        for _ in 0..CODE_WIDTHS[i] {
            word = (word << 1) | u32::from(bits[at]);
            at += 1;
        }
        word
    })
}

/// Same, in the soft domain: sign is the hard decision, magnitude the
/// demodulator's confidence. Worth roughly 2 dB over hard slicing, and free if
/// your receiver already has per-bit confidence.
fn soft_bits_to_code_vectors(soft: &[i8; 72]) -> SoftCodeVectors {
    let mut at = 0usize;
    let mut take = |n: usize| -> Vec<i8> {
        let v = soft[at..at + n].to_vec();
        at += n;
        v
    };
    SoftCodeVectors {
        c0: take(24).try_into().unwrap(),
        c1: take(23).try_into().unwrap(),
        c2: take(11).try_into().unwrap(),
        c3: take(14).try_into().unwrap(),
    }
}

fn main() {
    // ---------------------------------------------------------------- transmit
    // Audio in, parameter bits out. Encrypt here if you encrypt: the keystream
    // goes onto these bits, and the FEC below wraps the ciphertext.
    let mut tx = Vocoder::new(Rate::HalfRate3600x2450);
    let pcm = tone(FRAME_SAMPLES, 440.0);
    let info = tx.encode_info(&pcm).expect("one 160-sample frame");
    let info: [u16; 4] = info.try_into().expect("4 vectors at half rate");
    println!("tx  parameter vectors  û₀..û₃ = {info:?}");

    // The shared FEC core. Everything below this line is your protocol's.
    let code = encode_code_vectors(&info);
    let air = code_vectors_to_bits(&code);
    println!("tx  code vectors        c₀..c₃ = {code:?}");
    println!("tx  {} channel bits, ready for your interleave", air.len());

    // ----------------------------------------------------------------- receive
    // Your deinterleave hands the 72 bits back. Hard decisions first:
    let frame = decode_code_vectors(bits_to_code_vectors(&air));
    assert_eq!(frame.info, info, "clean channel must round-trip");
    println!(
        "rx  recovered û₀..û₃ = {:?}, corrected {} bit(s)",
        frame.info,
        frame.error_total()
    );

    // Decrypt here if you encrypted, then synthesise. Pass what the FEC
    // measured: severity drives concealment inside the codec, and claiming a
    // clean frame on a damaged stream turns concealment off exactly when it is
    // needed. `error_total` is the count this crate's core corrected.
    let mut rx = Vocoder::new(Rate::HalfRate3600x2450);
    let audio = rx
        .decode_info(
            &frame.info,
            FrameStatus::new(u32::from(frame.error_total()), false),
        )
        .expect("4 vectors at half rate");
    println!("rx  {} PCM samples", audio.len());

    // ------------------------------------------------------- damaged, and soft
    // Three bit errors inside c₀ — beyond nothing, well inside extended Golay's
    // reach — to show the error count reaching the codec rather than being
    // discarded.
    let mut hurt = air.clone();
    for &b in &[2usize, 9, 17] {
        hurt[b] ^= 1;
    }
    let repaired = decode_code_vectors(bits_to_code_vectors(&hurt));
    println!(
        "rx  after 3 injected errors: recovered = {}, corrected {} bit(s)",
        if repaired.info == info { "yes" } else { "no" },
        repaired.error_total()
    );

    // The soft path takes the same 72 positions with confidence attached.
    let mut soft = [0i8; 72];
    for (s, &b) in soft.iter_mut().zip(&hurt) {
        *s = if b == 1 { 40 } else { -40 };
    }
    // Mark the damaged positions as low-confidence, which is what a real
    // demodulator would report for bits it is unsure of.
    for &b in &[2usize, 9, 17] {
        soft[b] /= 8;
    }
    let soft_frame = decode_code_vectors_soft(soft_bits_to_code_vectors(&soft));
    println!(
        "rx  soft decode: recovered = {}",
        if soft_frame.info == info { "yes" } else { "no" }
    );

    // ------------------------------------------------------------------- bytes
    // If you move parameter bits as bytes rather than vectors, use natural
    // order — û₀‖û₁‖û₂‖û₃ laid down sequentially, which is what mbelib, DSD,
    // MMDVM and an IDAS/NXDN over-the-air wire use, and what P25 encrypts.
    let natural = blip25_vocoder::halfrate::pack_natural(&info);
    assert_eq!(blip25_vocoder::halfrate::unpack_natural(&natural), info);
    println!("\n7-byte natural-order frame: {natural:02x?}");

    println!("\nfull path verified: audio -> parameters -> FEC -> [your interleave]");
    println!("                    [your deinterleave] -> FEC -> parameters -> audio");
}

/// One frame of a steady tone, so the example needs no input file.
fn tone(n: usize, hz: f32) -> Vec<i16> {
    (0..n)
        .map(|i| {
            let t = i as f32 / 8000.0;
            (8000.0 * (2.0 * core::f32::consts::PI * hz * t).sin()) as i16
        })
        .collect()
}
