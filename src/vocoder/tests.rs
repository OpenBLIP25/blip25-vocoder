use super::wire::{self, Payload, MAX_PAYLOAD_BITS};
use super::*;
use crate::enhancement::{ClassicalConfig, EnhancementMode};

/// The rates whose wire frame carries FEC.
const FEC_RATES: [Rate; 2] = [Rate::FullRate7200x4400, Rate::HalfRate3600x2450];

/// Each codec's FEC-bearing rate paired with its info-only one.
const CODEC_PAIRS: [(Rate, Rate); 2] = [
    (Rate::FullRate7200x4400, Rate::FullRate4400x4400),
    (Rate::HalfRate3600x2450, Rate::HalfRate2450x2450),
];

/// A warbling tone, so the encoder sees something other than silence.
fn program(frames: usize) -> Vec<i16> {
    (0..frames * FRAME_SAMPLES)
        .map(|i| {
            let t = i as f32 / 8000.0;
            let f = 220.0 + 400.0 * (t * 0.7).sin();
            (8000.0 * (2.0 * core::f32::consts::PI * f * t).sin()) as i16
        })
        .collect()
}

fn rms(pcm: &[i16]) -> f64 {
    let energy: f64 = pcm.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    (energy / pcm.len() as f64).sqrt()
}

// -- Framing ---------------------------------------------------------------

#[test]
fn frame_sizes_are_the_documented_ones() {
    let documented = [
        (Rate::FullRate7200x4400, 18, 8, Some(144)),
        (Rate::FullRate4400x4400, 11, 8, None),
        (Rate::HalfRate3600x2450, 9, 4, Some(72)),
        (Rate::HalfRate2450x2450, 7, 4, None),
    ];
    assert_eq!(documented.map(|row| row.0), Rate::ALL);
    for (rate, bytes, vectors, soft_bits) in documented {
        assert_eq!(rate.frame_bytes(), bytes, "{rate}");
        #[allow(deprecated)]
        let old_name = rate.fec_frame_bytes();
        assert_eq!(old_name, bytes, "{rate}");
        assert_eq!(rate.info_vector_count(), vectors, "{rate}");
        assert_eq!(rate.soft_frame_bits(), soft_bits, "{rate}");
        assert_eq!(rate.has_fec(), soft_bits.is_some(), "{rate}");
        assert_eq!(rate.frame_samples(), 160);
        assert!(bytes <= MAX_FRAME_BYTES && vectors <= MAX_INFO_VECTORS);

        let vocoder = Vocoder::new(rate);
        assert_eq!(vocoder.frame_bytes(), bytes);
        assert_eq!(vocoder.encode(&program(3))[0].len(), bytes);
        assert_eq!(rate.erasure_frame().len(), bytes);
    }
}

#[test]
fn wrong_lengths_are_rejected() {
    let mut v = Vocoder::new(Rate::FullRate7200x4400);
    assert_eq!(
        v.encode_pcm(&[0i16; 159]),
        Err(VocoderError::WrongPcmLength {
            expected: 160,
            got: 159
        })
    );
    assert_eq!(
        v.decode_bits(&[0u8; 17]),
        Err(VocoderError::WrongBitsLength {
            expected: 18,
            got: 17
        })
    );
    assert_eq!(
        v.decode_soft(&[0i8; 143]),
        Err(VocoderError::WrongSoftLength {
            expected: 144,
            got: 143
        })
    );
    // An info-only rate has no FEC to soft-decode, whatever the length.
    let mut n = Vocoder::new(Rate::FullRate4400x4400);
    for len in [0, 144] {
        assert_eq!(
            n.decode_soft(&vec![0i8; len]),
            Err(VocoderError::SoftUnsupported {
                rate: Rate::FullRate4400x4400
            })
        );
    }
}

/// A buffer too short for a frame is an error, and an error that has not
/// consumed anything: the next frame comes out as if the bad call never
/// happened.
#[test]
fn a_short_output_buffer_is_rejected_before_any_state_moves() {
    let pcm = program(6);
    for rate in Rate::ALL {
        let frame_len = rate.frame_bytes();
        let (mut clean, mut bumped) = (Vocoder::new(rate), Vocoder::new(rate));
        for (i, samples) in pcm.chunks_exact(FRAME_SAMPLES).enumerate() {
            let samples: &[i16; FRAME_SAMPLES] = samples.try_into().expect("whole frame");
            let (mut a, mut b) = ([0u8; MAX_FRAME_BYTES], [0u8; MAX_FRAME_BYTES]);
            if i == 3 {
                assert_eq!(
                    bumped.encode_into(samples, &mut b[..frame_len - 1]),
                    Err(VocoderError::OutputTooSmall {
                        expected: frame_len,
                        got: frame_len - 1
                    })
                );
                let mut vectors = [0u16; MAX_INFO_VECTORS];
                let short = rate.info_vector_count() - 1;
                assert!(bumped
                    .encode_info_into(samples, &mut vectors[..short])
                    .is_err());
            }
            assert_eq!(clean.encode_into(samples, &mut a), Ok(frame_len));
            assert_eq!(bumped.encode_into(samples, &mut b), Ok(frame_len));
            assert_eq!(a, b, "{rate}: frame {i}");
        }
        assert!(rate.erasure_frame_into(&mut [0u8; 6]).is_err());
    }
}

// -- The caller-buffer forms are the allocating forms ----------------------

#[test]
fn encode_into_writes_the_frames_encode_pcm_returns() {
    let pcm = program(12);
    for rate in Rate::ALL {
        let (mut boxed, mut direct, mut vectors) =
            (Vocoder::new(rate), Vocoder::new(rate), Vocoder::new(rate));
        for samples in pcm.chunks_exact(FRAME_SAMPLES) {
            let frame = boxed.encode_pcm(samples).expect("whole frame");
            let samples: &[i16; FRAME_SAMPLES] = samples.try_into().expect("whole frame");

            // Oversized and pre-dirtied: only the frame's bytes may be touched.
            let mut out = [0xA5u8; MAX_FRAME_BYTES + 2];
            let n = direct.encode_into(samples, &mut out).expect("fits");
            assert_eq!(&out[..n], &frame[..], "{rate}");
            assert!(out[n..].iter().all(|&b| b == 0xA5), "{rate}: wrote past");
            assert_eq!(direct.last_stats(), boxed.last_stats(), "{rate}");

            let mut info = [0u16; MAX_INFO_VECTORS];
            let n = vectors.encode_info_into(samples, &mut info).expect("fits");
            assert_eq!(n, rate.info_vector_count());
            // The info vectors are the frame with its wire layer taken off.
            assert_eq!(
                &info[..n],
                wire::unpack(rate, &frame).info.as_slice(),
                "{rate}"
            );
        }
        let mut out = [0u8; MAX_FRAME_BYTES];
        let n = direct.flush_encode_into(&mut out).expect("fits");
        assert_eq!(vec![out[..n].to_vec()], boxed.flush_encode(), "{rate}");
    }
}

#[test]
fn decode_into_forms_write_the_pcm_the_vec_forms_return() {
    for rate in Rate::ALL {
        let frames = Vocoder::new(rate).encode(&program(12));
        let (mut boxed, mut direct) = (Vocoder::new(rate), Vocoder::new(rate));
        let mut pcm = [0i16; FRAME_SAMPLES];
        for (i, frame) in frames.iter().enumerate() {
            // Walk all three wire-side entry points over the stream.
            let status = FrameStatus::new(i as u32, false);
            let info = wire::unpack(rate, frame).info;
            let expected = match i % 3 {
                0 => {
                    direct.decode_into(frame, &mut pcm).expect("decode");
                    boxed.decode_bits(frame)
                }
                1 => {
                    direct
                        .decode_with_status_into(frame, status, &mut pcm)
                        .expect("decode");
                    boxed.decode_bits_with_status(frame, status)
                }
                _ => {
                    direct
                        .decode_info_into(info.as_slice(), status, &mut pcm)
                        .expect("decode");
                    boxed.decode_info(info.as_slice(), status)
                }
            };
            assert_eq!(expected.expect("decode"), pcm, "{rate}: frame {i}");
            assert_eq!(direct.last_stats(), boxed.last_stats(), "{rate}: frame {i}");
        }
    }
}

#[test]
fn erasure_frame_into_writes_the_erasure_frame() {
    for rate in Rate::ALL {
        let mut out = [0xA5u8; MAX_FRAME_BYTES];
        let n = rate.erasure_frame_into(&mut out).expect("fits");
        assert_eq!(&out[..n], &rate.erasure_frame()[..], "{rate}");
    }
}

// -- Encode ----------------------------------------------------------------

/// The encoder holds exactly one frame and no more — 20 ms, not a look-ahead
/// window.
///
/// This is a latency budget: a radio pays encode delay on transmit and the
/// far end pays it again on receive, so a multi-frame look-ahead is felt
/// twice on every over.
///
/// Measured, not read off the API: two identical silence streams are encoded
/// side by side, one with a burst injected at frame 3, and the first output
/// frame that differs is located. Frame 4 means one frame of delay.
#[test]
fn encoder_holds_exactly_one_frame() {
    const INJECT_AT: usize = 3;
    let silence = [0i16; FRAME_SAMPLES];
    let burst: Vec<i16> = (0..FRAME_SAMPLES)
        .map(|i| {
            let t = i as f32 / 8000.0;
            (12000.0 * (2.0 * core::f32::consts::PI * 700.0 * t).sin()) as i16
        })
        .collect();
    let input = |n: usize| -> &[i16] {
        if n == INJECT_AT {
            &burst
        } else {
            &silence
        }
    };

    for rate in Rate::ALL {
        let (mut quiet, mut hit) = (Vocoder::new(rate), Vocoder::new(rate));
        let first_diff = (0..12).find(|&n| {
            quiet.encode_pcm(&silence).expect("frame") != hit.encode_pcm(input(n)).expect("frame")
        });
        assert_eq!(
            first_diff,
            Some(INJECT_AT + 1),
            "{rate}: encode_pcm delay is not one frame"
        );

        // The chunk-driven path must not add buffering of its own beyond what
        // a partial frame needs.
        let (mut quiet, mut hit) = (LiveEncoder::new(rate), LiveEncoder::new(rate));
        let first_diff = (0..12).find(|&n| quiet.push(&silence) != hit.push(input(n)));
        assert_eq!(
            first_diff,
            Some(INJECT_AT + 1),
            "{rate}: LiveEncoder delay is not one frame"
        );
    }
}

#[test]
fn whole_buffer_encode_matches_per_frame_plus_flush() {
    // Not a whole number of frames, so the padded tail is covered too.
    let pcm = &program(25)[..25 * FRAME_SAMPLES - 37];
    for rate in Rate::ALL {
        let whole = Vocoder::new(rate).encode(pcm);
        let mut v = Vocoder::new(rate);
        let mut piecewise = Vec::new();
        for chunk in pcm.chunks(FRAME_SAMPLES) {
            let mut frame = [0i16; FRAME_SAMPLES];
            frame[..chunk.len()].copy_from_slice(chunk);
            piecewise.push(v.encode_pcm(&frame).expect("whole frame"));
        }
        piecewise.extend(v.flush_encode());
        assert_eq!(whole, piecewise, "{rate}");
        assert_eq!(whole.len(), 25 + 1, "{rate}");
    }
}

/// `Vocoder::encode` runs on a fresh channel: it neither reads nor disturbs
/// the handle it is called on.
#[test]
fn whole_buffer_encode_ignores_and_preserves_the_handle() {
    let pcm = program(8);
    for rate in Rate::ALL {
        let mut used = Vocoder::new(rate);
        let mut twin = Vocoder::new(rate);
        for samples in pcm.chunks_exact(FRAME_SAMPLES).take(4) {
            used.encode_pcm(samples).expect("whole frame");
            twin.encode_pcm(samples).expect("whole frame");
        }
        assert_eq!(used.encode(&pcm), Vocoder::new(rate).encode(&pcm), "{rate}");
        assert!(used.encode(&[]).is_empty());
        for samples in pcm.chunks_exact(FRAME_SAMPLES).skip(4) {
            assert_eq!(used.encode_pcm(samples), twin.encode_pcm(samples), "{rate}");
        }
    }
}

#[test]
fn reset_returns_a_channel_to_its_power_on_output() {
    let pcm = program(10);
    for rate in Rate::ALL {
        let mut v = Vocoder::new(rate);
        let run = |v: &mut Vocoder| -> (Vec<Vec<u8>>, Vec<Vec<i16>>) {
            let wire: Vec<Vec<u8>> = pcm
                .chunks_exact(FRAME_SAMPLES)
                .map(|c| v.encode_pcm(c).expect("whole frame"))
                .collect();
            let audio = wire
                .iter()
                .map(|f| v.decode_bits(f).expect("decode"))
                .collect();
            (wire, audio)
        };
        let first = run(&mut v);
        assert!(v.last_stats().analysis.is_some() && v.last_stats().decode.is_some());
        v.reset();
        assert_eq!(*v.last_stats(), FrameStats::default(), "{rate}");
        assert_eq!(first, run(&mut v), "{rate}");
    }
}

#[test]
fn streams_yield_one_item_per_whole_frame() {
    let pcm = program(7);
    let mut tx = Vocoder::new(Rate::FullRate7200x4400);
    let stream = tx.encode_stream(&pcm);
    assert_eq!(stream.len(), 7);
    let wire: Vec<u8> = stream
        .map(|f| f.expect("encode"))
        .collect::<Vec<_>>()
        .concat();
    // A trailing partial frame is dropped, not processed.
    let mut tx = Vocoder::new(Rate::FullRate7200x4400);
    assert_eq!(tx.encode_stream(&pcm[..7 * FRAME_SAMPLES - 3]).count(), 6);

    let mut rx = Vocoder::new(Rate::FullRate7200x4400);
    assert_eq!(rx.decode_stream(&wire).len(), 7);
    assert_eq!(rx.decode_stream(&wire[..wire.len() - 1]).count(), 6);
    assert_eq!(rx.decode_stream_soft(&[0i8; 144 * 3 + 5]).count(), 3);

    // No soft frame at an info-only rate, so nothing to yield.
    let mut rx = Vocoder::new(Rate::FullRate4400x4400);
    assert_eq!(rx.decode_stream_soft(&[0i8; 144 * 3]).len(), 0);
}

// -- Live wrappers ---------------------------------------------------------

#[test]
fn live_encoder_matches_whole_buffer_across_ragged_chunks() {
    let pcm = &program(25)[..25 * FRAME_SAMPLES - 11];
    for rate in Rate::ALL {
        let whole = Vocoder::new(rate).encode(pcm);
        let (mut collecting, mut calling) = (LiveEncoder::new(rate), LiveEncoder::new(rate));
        let (mut collected, mut called) = (Vec::new(), Vec::new());
        // Chunk sizes that straddle, undershoot and overshoot a frame.
        let mut rest = pcm;
        for step in [37usize, 160, 1, 411, 256, 3, 3, 320].into_iter().cycle() {
            if rest.is_empty() {
                break;
            }
            let (chunk, tail) = rest.split_at(step.min(rest.len()));
            rest = tail;
            collected.extend(collecting.push(chunk).into_iter().map(Result::unwrap));
            calling.push_with(chunk, |frame| called.push(frame.to_vec()));
            assert!(calling.pending_samples() < FRAME_SAMPLES);
            assert_eq!(calling.pending_samples(), collecting.pending_samples());
        }
        collected.extend(collecting.flush().expect("flush"));
        calling.flush_with(|frame| called.push(frame.to_vec()));
        assert_eq!(whole, collected, "{rate}");
        assert_eq!(whole, called, "{rate}");
        assert_eq!(calling.pending_samples(), 0);
    }
}

#[test]
fn live_decoder_matches_per_frame_decode_across_ragged_chunks() {
    for rate in Rate::ALL {
        let frames = Vocoder::new(rate).encode(&program(9));
        let mut reference = Vocoder::new(rate);
        let expected: Vec<Vec<i16>> = frames
            .iter()
            .map(|f| reference.decode_bits(f).expect("decode"))
            .collect();

        let flat = frames.concat();
        let (mut collecting, mut calling) = (LiveDecoder::new(rate), LiveDecoder::new(rate));
        let (mut collected, mut called) = (Vec::new(), Vec::new());
        for chunk in flat.chunks(5) {
            collected.extend(collecting.push(chunk).into_iter().map(Result::unwrap));
            calling.push_with(chunk, |pcm| called.push(pcm.to_vec()));
            assert!(calling.pending_bytes() < rate.frame_bytes());
        }
        assert_eq!(expected, collected, "{rate}");
        assert_eq!(expected, called, "{rate}");
        assert_eq!(calling.pending_bytes(), 0);
    }
}

#[test]
fn discarding_pending_input_drops_only_the_partial_frame() {
    let mut enc = LiveEncoder::new(Rate::HalfRate3600x2450);
    assert_eq!(enc.push(&[0i16; 200]).len(), 1);
    assert_eq!(enc.pending_samples(), 40);
    enc.discard_pending();
    assert_eq!(enc.pending_samples(), 0);
    // With nothing pending, flush has only the codec's held frame to emit.
    assert_eq!(enc.flush().expect("flush").len(), 1);

    let mut dec = LiveDecoder::new(Rate::HalfRate3600x2450);
    assert_eq!(dec.push(&[0u8; 13]).len(), 1);
    assert_eq!(dec.pending_bytes(), 4);
    dec.discard_pending();
    assert_eq!(dec.pending_bytes(), 0);
    assert_eq!(dec.push(&[0u8; 9]).len(), 1);
}

// -- Decode ----------------------------------------------------------------

/// A round trip through the codec gives back audio at about the level that
/// went in. Loose on purpose — this is a vocoder, not a waveform coder — but
/// it does catch silence, a stuck concealment, and a gain error.
#[test]
fn round_trip_returns_audio_at_about_the_input_level() {
    let pcm = program(30);
    let input_level = rms(&pcm);
    for rate in Rate::ALL {
        let mut rx = Vocoder::new(rate);
        let decoded: Vec<i16> = Vocoder::new(rate)
            .encode(&pcm)
            .iter()
            .flat_map(|f| rx.decode_bits(f).expect("decode"))
            .collect();
        // Skip the pre-roll and the codec's attack.
        let level = rms(&decoded[5 * FRAME_SAMPLES..]);
        assert!(
            level > 0.5 * input_level && level < 2.0 * input_level,
            "{rate}: decoded RMS {level:.0} against an input of {input_level:.0}"
        );
        let stats = rx.last_stats().decode.as_ref().expect("decoded a frame");
        assert_eq!((stats.epsilon_0, stats.epsilon_t), (0, 0), "{rate}");
    }
}

/// Decode adds nothing: a frame of bits in is that frame of audio out.
#[test]
fn decoder_adds_no_delay() {
    const FLIP_AT: usize = 4;
    for rate in FEC_RATES {
        let frames = Vocoder::new(rate).encode(&program(12));
        let (mut quiet, mut hit) = (Vocoder::new(rate), Vocoder::new(rate));
        let first_diff = frames.iter().take(10).enumerate().position(|(n, f)| {
            // Damage one frame's payload and see when the audio reacts.
            let mut hurt = f.clone();
            if n == FLIP_AT {
                hurt[2] ^= 0xFF;
            }
            quiet.decode_bits(f).expect("decode") != hit.decode_bits(&hurt).expect("decode")
        });
        assert_eq!(
            first_diff,
            Some(FLIP_AT),
            "{rate}: decode reacted late, so it is buffering"
        );
    }
}

#[test]
fn erasure_frames_are_concealed_not_decoded() {
    for rate in Rate::ALL {
        let mut rx = Vocoder::new(rate);
        // Prime with real audio so there is something to hold on to.
        for f in Vocoder::new(rate).encode(&program(5)) {
            rx.decode_bits(&f).expect("decode");
            let d = rx.last_stats().decode.as_ref().expect("decode stats");
            assert!(d.disposition.is_decoded(), "{rate}: {:?}", d.disposition);
        }
        rx.decode_bits(&rate.erasure_frame()).expect("decode");
        let d = rx.last_stats().decode.as_ref().expect("decode stats");
        assert!(d.disposition.is_concealed(), "{rate}: {:?}", d.disposition);
    }
}

/// The two ways to cover a frame the transport lost are interchangeable.
///
/// A caller can either substitute [`Rate::erasure_frame`] and decode it
/// normally, or pass the damaged frame with [`FrameStatus::LOST`]. Both produce
/// byte-identical audio and leave byte-identical decoder state, so the frames
/// *after* the gap match too. Those recovery frames are the part worth
/// asserting: an in-band erasure is a frame the wire layer really decodes, so
/// it could in principle advance the predictor where the out-of-band flag does
/// not.
///
/// A third option, re-sending the previous good payload, is not equivalent:
/// the decoder sees a valid frame, so it neither conceals nor fades. That is a
/// transport decision with its own trade-off and is not asserted here.
#[test]
fn erasure_frame_and_lost_flag_are_interchangeable() {
    for rate in FEC_RATES {
        // A voiced signal, so concealment has something to hold on to.
        let pcm: Vec<i16> = (0..40 * FRAME_SAMPLES)
            .map(|i| {
                let t = i as f64 / 8000.0;
                ((0.6 * (2.0 * core::f64::consts::PI * 200.0 * t).sin()
                    + 0.3 * (2.0 * core::f64::consts::PI * 400.0 * t).sin())
                    * 9000.0) as i16
            })
            .collect();
        let mut tx = Vocoder::new(rate);
        let wire: Vec<Vec<u8>> = pcm
            .chunks_exact(FRAME_SAMPLES)
            .map(|f| tx.encode_pcm(f).expect("frame"))
            .collect();
        let erasure = rate.erasure_frame();

        // A gap long enough to enter the fade, not just the hold.
        let gap = 12..18;
        let decode = |cover: fn(&mut Vocoder, &[u8], &[u8]) -> Vec<i16>| -> Vec<Vec<i16>> {
            let mut rx = Vocoder::new(rate);
            wire.iter()
                .enumerate()
                .map(|(i, f)| {
                    if gap.contains(&i) {
                        cover(&mut rx, f, &erasure)
                    } else {
                        rx.decode_bits(f).expect("good")
                    }
                })
                .collect()
        };
        let by_erasure = decode(|rx, _, erasure| rx.decode_bits(erasure).expect("erasure"));
        let by_flag = decode(|rx, frame, _| {
            rx.decode_bits_with_status(frame, FrameStatus::LOST)
                .expect("lost")
        });
        let clean = decode(|rx, frame, _| rx.decode_bits(frame).expect("good"));

        for (i, (a, b)) in by_erasure.iter().zip(&by_flag).enumerate() {
            assert_eq!(
                a, b,
                "{rate}: frame {i} differs between the erasure and lost-flag routes \
                 (gap was {gap:?}, so frames from {} on are recovery)",
                gap.end
            );
        }
        // The gap must actually have concealed something, or the comparison
        // above would pass on two identical no-op runs.
        let gap_rms = |frames: &[Vec<i16>]| rms(&frames[gap.clone()].concat());
        assert!(
            gap_rms(&by_erasure) < 0.9 * gap_rms(&clean),
            "{rate}: the gap did not fade, so this proves nothing"
        );
    }
}

/// The two wire formats of one codec carry the same info bits, so decoding
/// either must produce the same audio.
#[test]
fn fec_and_info_only_wires_decode_identically() {
    for (fec, info) in CODEC_PAIRS {
        let frames = Vocoder::new(fec).encode(&program(12));
        let mut strip = Transcoder::new(fec, info).expect("supported");
        let (mut a, mut b) = (Vocoder::new(fec), Vocoder::new(info));
        for f in &frames {
            let stripped = strip.transcode(f).expect("strip");
            assert_eq!(
                a.decode_bits(f).expect("decode"),
                b.decode_bits(&stripped).expect("decode"),
                "{fec} vs {info}"
            );
        }
    }
}

#[test]
fn soft_decode_of_clean_llrs_matches_hard_decode() {
    for rate in FEC_RATES {
        let n = rate.soft_frame_bits().expect("FEC-bearing rate");
        let frames = Vocoder::new(rate).encode(&program(8));
        let (mut hard, mut soft) = (Vocoder::new(rate), Vocoder::new(rate));
        let mut pcm = [0i16; FRAME_SAMPLES];
        for f in &frames {
            // Full-confidence LLRs: the sign carries the hard decision.
            let llrs: Vec<i8> = (0..n)
                .map(|i| match (f[i / 8] >> (7 - i % 8)) & 1 {
                    1 => 127,
                    _ => -127,
                })
                .collect();
            soft.decode_soft_into(&llrs, &mut pcm).expect("soft");
            assert_eq!(hard.decode_bits(f).expect("hard"), pcm, "{rate}");
        }
    }
}

/// Soft decode reports the errors its FEC repaired, and the codec acts on them
/// exactly as it does for a hard decode of the same damaged frame: a repaired
/// frame does not pass for a clean one.
#[test]
fn soft_decode_reports_the_errors_it_repaired() {
    let rate = Rate::FullRate7200x4400;
    let frames = Vocoder::new(rate).encode(&program(12));
    let (mut hard, mut soft) = (Vocoder::new(rate), Vocoder::new(rate));
    for f in &frames {
        let mut llrs: Vec<i8> = (0..144)
            .map(|i| match (f[i / 8] >> (7 - i % 8)) & 1 {
                1 => 100,
                _ => -100,
            })
            .collect();
        // Three confident errors, far enough apart to land in separate code
        // vectors.
        let mut damaged = f.clone();
        for bit in [5usize, 47, 96] {
            llrs[bit] = -llrs[bit];
            damaged[bit / 8] ^= 0x80 >> (bit % 8);
        }
        assert_eq!(
            hard.decode_bits(&damaged).expect("hard"),
            soft.decode_soft(&llrs).expect("soft")
        );
        let (h, s) = (
            hard.last_stats().decode.clone().expect("stats"),
            soft.last_stats().decode.clone().expect("stats"),
        );
        assert_eq!(s, h);
        assert_eq!(s.epsilon_t, 3, "three repaired errors");
    }
}

/// The engine acts on the FEC severity this crate reports, so a frame the FEC
/// had to repair must not decode like one that arrived clean.
///
/// Both sides here see the *same* payload bits: the damage is corrected, so
/// the recovered info is identical to the clean info. The only difference is
/// that the FEC-bearing rate reports what it repaired and the info-only rate
/// has no FEC layer and reports clean. If the severity were not reaching the
/// engine, the two would produce identical audio.
#[test]
fn repaired_frames_conceal_where_clean_ones_do_not() {
    let frames = Vocoder::new(Rate::FullRate7200x4400).encode(&program(20));
    let mut strip =
        Transcoder::new(Rate::FullRate7200x4400, Rate::FullRate4400x4400).expect("wired");
    let (mut repaired, mut clean) = (
        Vocoder::new(Rate::FullRate7200x4400),
        Vocoder::new(Rate::FullRate4400x4400),
    );
    let (mut differed, mut severity_seen) = (0usize, 0u8);
    for f in &frames {
        // Damage bits far enough apart that the Annex H interleave spreads
        // them across separate code vectors, each within Golay's reach.
        let mut hurt = f.clone();
        for bit in [5usize, 47, 96] {
            hurt[bit / 8] ^= 1 << (7 - (bit % 8));
        }
        let a = repaired.decode_bits(&hurt).expect("decode");
        let stats = repaired.last_stats().decode.as_ref().expect("stats");
        severity_seen = severity_seen.max(stats.epsilon_t);
        // The same recovered info, carried on a wire with no FEC to report.
        let b = clean
            .decode_bits(&strip.transcode(&hurt).expect("strip"))
            .expect("decode");
        differed += usize::from(a != b);
    }
    assert!(
        severity_seen >= 2,
        "damage should report severity, got {severity_seen}"
    );
    assert!(
        differed > 0,
        "severity reached the engine on no frame — is it still being passed?"
    );
}

/// The info-only rates are the live receive path on an encrypted link, where
/// decryption sits between the FEC layer and the codec and the channel
/// history arrives out-of-band. A caller that supplies it must reach the
/// engine's concealment; if the status were dropped, every frame here would
/// decode identically to the clean path.
#[test]
fn supplied_status_reaches_the_engine_on_no_fec_rates() {
    for rate in [Rate::FullRate4400x4400, Rate::HalfRate2450x2450] {
        let frames = Vocoder::new(rate).encode(&program(20));
        let (mut quiet, mut told) = (Vocoder::new(rate), Vocoder::new(rate));
        let differed = frames
            .iter()
            .filter(|f| {
                quiet.decode_bits(f).expect("decode")
                    != told
                        .decode_bits_with_status(f, FrameStatus::new(15, false))
                        .expect("decode")
            })
            .count();
        assert!(
            differed > 0,
            "{rate}: supplied severity changed nothing — is it still reaching the engine?"
        );
        // The status is the caller's, not this crate's FEC, so the local
        // counts stay at zero.
        let stats = told.last_stats().decode.as_ref().expect("stats");
        assert_eq!((stats.epsilon_0, stats.epsilon_t), (0, 0), "{rate}");

        // LOST must hold and fade instead of synthesising the payload, so a
        // frame decoded as lost cannot match the same bits decoded normally.
        let (mut plain, mut lost) = (Vocoder::new(rate), Vocoder::new(rate));
        for f in frames.iter().take(5) {
            plain.decode_bits(f).expect("decode");
            lost.decode_bits(f).expect("decode");
        }
        let target = &frames[5];
        assert_ne!(
            plain.decode_bits(target).expect("decode"),
            lost.decode_bits_with_status(target, FrameStatus::LOST)
                .expect("decode"),
            "{rate}: FrameStatus::LOST did not conceal"
        );
    }
}

/// `decode_info` must be exactly the pack/unpack round trip it exists to
/// remove — a consumer switching to it may not hear a difference.
#[test]
fn decode_info_matches_the_wire_roundtrip_it_replaces() {
    for rate in [Rate::FullRate4400x4400, Rate::HalfRate2450x2450] {
        let frames = Vocoder::new(rate).encode(&program(20));
        let (mut via_wire, mut direct) = (Vocoder::new(rate), Vocoder::new(rate));
        for f in &frames {
            let info = wire::unpack(rate, f).info;
            assert_eq!(
                via_wire.decode_bits(f).expect("wire"),
                direct
                    .decode_info(info.as_slice(), FrameStatus::CLEAN)
                    .expect("info"),
                "{rate}: decode_info diverged from the wire path"
            );
        }
    }
}

/// The severity a caller supplies must reach the engine on the info path too,
/// and a wrong-length slice must be an error, not a panic.
#[test]
fn decode_info_carries_status_and_validates_length() {
    let rate = Rate::HalfRate2450x2450;
    let frames = Vocoder::new(rate).encode(&program(20));
    let (mut quiet, mut told) = (Vocoder::new(rate), Vocoder::new(rate));
    let differed = frames
        .iter()
        .filter(|f| {
            let info = crate::halfrate::frame::unpack_natural(f);
            quiet.decode_info(&info, FrameStatus::CLEAN).expect("clean")
                != told
                    .decode_info(&info, FrameStatus::new(15, false))
                    .expect("severe")
        })
        .count();
    assert!(differed > 0, "supplied severity never reached the engine");

    let mut rx = Vocoder::new(rate);
    for wrong in [3, 8] {
        assert_eq!(
            rx.decode_info(&vec![0; wrong], FrameStatus::CLEAN),
            Err(VocoderError::WrongInfoLength {
                expected: 4,
                got: wrong
            })
        );
    }
}

/// A half-rate frame whose leading codeword is beyond repair must be
/// concealed, not synthesised from bits the FEC could not vouch for.
#[test]
fn unrecoverable_half_rate_frames_are_reported_lost() {
    let frames = Vocoder::new(Rate::HalfRate3600x2450).encode(&program(20));
    let mut rx = Vocoder::new(Rate::HalfRate3600x2450);
    // Prime with clean frames so there is something to hold on to.
    for f in frames.iter().take(10) {
        rx.decode_bits(f).expect("decode");
    }
    // c̃₀ is extended Golay [24, 12]: it detects four errors and refuses to
    // guess. The Annex S interleave puts its bits at every fourth dibit.
    let mut wrecked = frames[10].clone();
    for dibit in [0usize, 4, 8, 12, 16, 20] {
        let bit = 2 * dibit;
        wrecked[bit / 8] ^= 1 << (7 - (bit % 8));
    }
    rx.decode_bits(&wrecked).expect("decode");
    let d = rx.last_stats().decode.as_ref().expect("stats");
    assert_eq!(d.epsilon_0, u8::MAX, "c0 should be uncorrectable");
    assert!(
        d.disposition.is_concealed(),
        "an unrecoverable frame must conceal, got {:?}",
        d.disposition
    );
}

/// [`FrameDisposition`] reads the engine's disposition word flag by flag; the
/// engine's own `Frame` sorts the same word into one class. Neither is derived
/// from the other, so pin them together over real decodes — if either reading
/// of a flag drifts, this fails instead of quietly changing what a caller
/// sees.
#[test]
fn our_flags_agree_with_the_engine_classification() {
    use crate::engine::{Decoder, Frame, Mode};

    let rate = Rate::HalfRate2450x2450;
    // Real speech bits, then a run of erasures to force concealment.
    let mut frames = Vocoder::new(rate).encode(&program(12));
    frames.extend(std::iter::repeat_n(rate.erasure_frame(), 6));

    let mut decoder = Decoder::new(Mode::HalfRate);
    let mut pcm = [0i16; FRAME_SAMPLES];
    let (mut seen_speech, mut seen_concealed) = (false, false);
    for frame in &frames {
        let mut payload: Payload = [0; MAX_PAYLOAD_BITS];
        let bits = wire::unpack(rate, frame).info.write_payload(&mut payload);
        let class = decoder.decode(&payload[..bits], &mut pcm);
        let flags = FrameDisposition::of(class);
        match class {
            // A tone sets the speech bit too, so the engine tests for it
            // first; the predicates are independent bit tests.
            Frame::Tone(_) => assert!(flags.is_tone()),
            Frame::Repeat(_) => {
                seen_concealed = true;
                assert!(flags.is_concealed() && !flags.is_tone());
            }
            Frame::Speech(_) => {
                seen_speech = true;
                assert!(flags.is_speech() && !flags.is_tone() && !flags.is_concealed());
            }
            Frame::Silence => {
                assert!(!flags.is_speech() && !flags.is_tone() && !flags.is_concealed());
            }
            Frame::Other(_) => {}
        }
    }
    assert!(seen_speech, "the corpus should decode some speech");
    assert!(seen_concealed, "erasures should conceal");
}

#[test]
fn disposition_flags_are_independent_bits() {
    let tone_and_speech = FrameDisposition::from_raw(0x8002u16 as i16);
    assert!(tone_and_speech.is_tone() && tone_and_speech.is_speech());
    assert!(tone_and_speech.is_decoded() && !tone_and_speech.activity_rearmed());
    assert_eq!(FrameDisposition::TONE as u16, 0x8000);
    // Bits the crate does not name survive the round trip.
    assert_eq!(FrameDisposition::from_raw(0x1234).raw(), 0x1234);
    assert!(FrameDisposition::default().is_decoded());
}

// -- Enhancement -----------------------------------------------------------

#[test]
fn builder_configures_the_channel_set_enhancement_would() {
    let classical = || EnhancementMode::Classical(ClassicalConfig::default());
    let rate = Rate::HalfRate3600x2450;
    let frames = Vocoder::new(rate).encode(&program(10));

    let mut built = Vocoder::builder(rate).enhancement(classical()).build();
    let mut set = Vocoder::new(rate);
    set.set_enhancement(classical());
    let mut plain = Vocoder::builder(rate).build();
    assert!(matches!(plain.enhancement(), EnhancementMode::None));
    assert!(matches!(built.enhancement(), EnhancementMode::Classical(_)));

    let mut enhanced_differs = false;
    for f in &frames {
        let a = built.decode_bits(f).expect("decode");
        assert_eq!(a, set.decode_bits(f).expect("decode"));
        enhanced_differs |= a != plain.decode_bits(f).expect("decode");
    }
    assert!(
        enhanced_differs,
        "the configured chain never touched the PCM"
    );
}

/// The handle's enhancement is `enhancement::apply` run over the codec's own
/// output, with the fade armed by the frame after a concealed one.
#[test]
fn enhancement_is_the_chain_applied_to_the_plain_decode() {
    use crate::enhancement::{apply, Compressor, EnhancementState};

    let mode = EnhancementMode::Classical(ClassicalConfig {
        compressor: Some(Compressor {
            threshold_db: -18.0,
            ratio: 3.0,
            attack_ms: 10.0,
            release_ms: 200.0,
            makeup_db: 3.0,
        }),
        ..ClassicalConfig::default()
    });
    for rate in Rate::ALL {
        let frames = Vocoder::new(rate).encode(&program(24));
        let erasure = rate.erasure_frame();
        let mut enhanced = Vocoder::builder(rate).enhancement(mode.clone()).build();
        let mut plain = Vocoder::new(rate);
        let mut state = EnhancementState::default();
        let mut previous_was_decoded = true;
        let mut fades = 0;
        for (i, frame) in frames.iter().enumerate() {
            // Two gaps, so the fade is armed more than once.
            let frame = if matches!(i, 8..=10 | 17) {
                &erasure
            } else {
                frame
            };
            let mut expected = plain.decode_bits(frame).expect("decode");
            apply(
                &mode,
                &mut state,
                &mut expected,
                8_000.0,
                previous_was_decoded,
            );
            fades += usize::from(!previous_was_decoded);
            previous_was_decoded = plain
                .last_stats()
                .decode
                .as_ref()
                .expect("stats")
                .disposition
                .is_decoded();
            assert_eq!(
                enhanced.decode_bits(frame).expect("decode"),
                expected,
                "{rate}: frame {i}"
            );
        }
        assert_eq!(fades, 4, "{rate}: one fade per frame after a concealed one");
    }
}

// -- Transcoder ------------------------------------------------------------

#[test]
fn transcoder_supports_exactly_the_documented_pairs() {
    use Rate::{FullRate4400x4400, FullRate7200x4400, HalfRate2450x2450, HalfRate3600x2450};
    let supported = [
        (FullRate7200x4400, HalfRate3600x2450),
        (HalfRate3600x2450, FullRate7200x4400),
        (FullRate7200x4400, FullRate4400x4400),
        (FullRate4400x4400, FullRate7200x4400),
        (HalfRate3600x2450, HalfRate2450x2450),
        (HalfRate2450x2450, HalfRate3600x2450),
    ];
    for from in Rate::ALL {
        for to in Rate::ALL {
            let opened = Transcoder::new(from, to);
            if !supported.contains(&(from, to)) {
                assert_eq!(
                    opened.err(),
                    Some(VocoderError::UnsupportedTranscode { from, to })
                );
                continue;
            }
            let mut boxed = opened.expect("supported direction");
            let mut direct = Transcoder::new(from, to).expect("supported direction");
            assert_eq!(boxed.direction(), TranscodeDirection::new(from, to));
            for f in Vocoder::new(from).encode(&program(6)) {
                let out = boxed.transcode(&f).expect("transcode");
                assert_eq!(out.len(), to.frame_bytes(), "{from} -> {to}");
                let mut buffer = [0xA5u8; MAX_FRAME_BYTES];
                let n = direct.transcode_into(&f, &mut buffer).expect("transcode");
                assert_eq!(&buffer[..n], &out[..], "{from} -> {to}");
            }
            assert_eq!(
                direct.transcode_into(&[0; MAX_FRAME_BYTES + 1], &mut [0; MAX_FRAME_BYTES]),
                Err(VocoderError::WrongBitsLength {
                    expected: from.frame_bytes(),
                    got: MAX_FRAME_BYTES + 1
                })
            );
            assert!(matches!(
                direct.transcode_into(&vec![0; from.frame_bytes()], &mut [0; 6]),
                Err(VocoderError::OutputTooSmall { .. })
            ));
        }
    }
}

#[test]
fn same_codec_transcode_round_trips_exactly() {
    for (fec, info) in CODEC_PAIRS {
        let mut strip = Transcoder::new(fec, info).expect("supported");
        let mut add = Transcoder::new(info, fec).expect("supported");
        for f in Vocoder::new(fec).encode(&program(6)) {
            let stripped = strip.transcode(&f).expect("strip");
            assert_eq!(add.transcode(&stripped).expect("add"), f);
        }
    }
    let frame: [u8; 18] = Vocoder::new(Rate::FullRate7200x4400).encode(&program(3))[2]
        .clone()
        .try_into()
        .expect("18 bytes");
    let mut strip =
        Transcoder::new(Rate::FullRate7200x4400, Rate::FullRate4400x4400).expect("supported");
    assert_eq!(
        full_rate_fec_to_info_bytes(&frame)[..],
        strip.transcode(&frame).expect("strip")[..]
    );
}

#[test]
fn transcoder_reset_restores_the_cold_start_output() {
    let (from, to) = (Rate::FullRate7200x4400, Rate::HalfRate3600x2450);
    let frames = Vocoder::new(from).encode(&program(10));
    let mut bridge = Transcoder::new(from, to).expect("supported");
    let run = |bridge: &mut Transcoder| -> Vec<Vec<u8>> {
        frames
            .iter()
            .map(|f| bridge.transcode(f).expect("transcode"))
            .collect()
    };
    let first = run(&mut bridge);
    // The converter is stateful: without a reset the same input continues the
    // stream instead of repeating it.
    assert_ne!(first, run(&mut bridge));
    bridge.reset();
    assert_eq!(first, run(&mut bridge));
}

// -- Wire plumbing ---------------------------------------------------------

#[test]
fn dibits_pack_four_to_a_byte_first_symbol_in_the_top_bits() {
    let dibits = [0b11, 0b00, 0b10, 0b01, 0b01, 0b10, 0b00, 0b11];
    let mut bytes = [0xFFu8; 2];
    crate::bits::pack_dibits(&dibits, &mut bytes);
    assert_eq!(bytes, [0b1100_1001, 0b0110_0011]);
    assert_eq!(crate::bits::unpack_dibits::<8>(&bytes), dibits);
}

#[test]
fn info_vectors_survive_the_payload_and_every_wire_layer() {
    for rate in Rate::ALL {
        for frame in Vocoder::new(rate).encode(&program(6)) {
            let info = wire::unpack(rate, &frame).info;

            let mut payload: Payload = [0; MAX_PAYLOAD_BITS];
            let bits = info.write_payload(&mut payload);
            assert_eq!(bits, rate.codec().mode().payload_bits(), "{rate}");
            assert!(payload.iter().all(|&bit| bit == 0 || bit == 1));
            assert_eq!(wire::Info::from_payload(rate.codec(), &payload), info);
            assert_eq!(
                wire::Info::from_slice(rate.codec(), info.as_slice()),
                Some(info)
            );

            let mut repacked = [0xFFu8; MAX_FRAME_BYTES];
            let repacked = &mut repacked[..rate.frame_bytes()];
            wire::pack(&info, rate.has_fec(), repacked);
            assert_eq!(repacked, &frame[..], "{rate}");
        }
    }
}

#[test]
fn rate_displays_as_a_short_label() {
    let labels: Vec<String> = Rate::ALL.iter().map(Rate::to_string).collect();
    assert_eq!(
        labels,
        [
            "full rate 7200 bps (FEC)",
            "full rate 4400 bps (no FEC)",
            "half rate 3600 bps (FEC)",
            "half rate 2450 bps (no FEC)",
        ]
    );
    assert_eq!(
        format!("[{:>26}]", Rate::FullRate7200x4400),
        "[  full rate 7200 bps (FEC)]"
    );
}

// -- BABA-A frame repeat and mute --------------------------------------------

/// Re-emit a FEC-bearing wire frame with exactly `flips[i]` channel-bit
/// errors in code vector `c̃ᵢ` — its low `flips[i]` bits, a weight every
/// code here corrects — so the frame's per-vector FEC counts are known
/// before it is decoded.
fn damaged(rate: Rate, frame: &[u8], flips: &[u32]) -> Vec<u8> {
    use crate::bits::{pack_dibits, unpack_dibits};
    let mask = |n: u32| (1u32 << n) - 1;
    let mut out = vec![0u8; rate.frame_bytes()];
    match rate {
        Rate::FullRate7200x4400 => {
            let mut c = crate::fullrate::fec::deinterleave(&unpack_dibits::<72>(frame));
            for (v, &n) in c.iter_mut().zip(flips) {
                *v ^= mask(n);
            }
            pack_dibits(&crate::fullrate::fec::interleave(&c), &mut out);
        }
        Rate::HalfRate3600x2450 => {
            let mut c = crate::halfrate::frame::deinterleave(&unpack_dibits::<36>(frame));
            for (v, &n) in c.iter_mut().zip(flips) {
                *v ^= mask(n);
            }
            pack_dibits(&crate::halfrate::frame::interleave(&c), &mut out);
        }
        _ => unreachable!("FEC-bearing rates only"),
    }
    out
}

/// Full-confidence LLRs for a hard wire frame: the sign is the bit.
fn llrs_of(frame: &[u8], n: usize) -> Vec<i8> {
    (0..n)
        .map(|i| {
            if (frame[i / 8] >> (7 - (i % 8))) & 1 == 1 {
                127
            } else {
                -127
            }
        })
        .collect()
}

/// BABA-A §7.7 Eq. 97–98 (full rate) and §14.6 Eq. 198–199 (half rate):
/// a frame is repeated when `ε₀ ≥ 2` and `ε_T` crosses the rate's bound.
/// The bound exists because a mis-corrected `c̃₀` decodes to plausible
/// but wrong bits; full rate's perfect Golay code cannot flag that by
/// itself.
#[test]
fn frames_the_spec_judges_corrupt_are_repeated() {
    // (rate, flips per code vector, repeat expected). On a cold
    // channel ε_R is 0 before the frame, so the full-rate bound is
    // 10 + 40·0.000365·ε_T.
    let cases: [(Rate, &[u32], bool); 8] = [
        (Rate::FullRate7200x4400, &[2, 3, 3, 1, 1, 1, 1], true), // ε_T 12
        (Rate::FullRate7200x4400, &[3, 3, 3, 3, 0, 0, 0], true), // ε_T 12
        (Rate::FullRate7200x4400, &[1, 3, 3, 3, 1, 1, 1], false), // ε₀ < 2
        (Rate::FullRate7200x4400, &[2, 3, 3, 0, 1, 0, 0], false), // ε_T 9
        (Rate::HalfRate3600x2450, &[3, 3], true),                // ε_T 6
        (Rate::HalfRate3600x2450, &[2, 3], false),               // ε_T 5
        (Rate::HalfRate3600x2450, &[3, 2], false),               // ε_T 5
        (Rate::HalfRate3600x2450, &[1, 3], false),               // ε₀ < 2
    ];
    for (rate, flips, repeat) in cases {
        let frames = Vocoder::new(rate).encode(&program(20));
        let mut rx = Vocoder::new(rate);
        for f in &frames[..10] {
            rx.decode_bits(f).expect("prime");
        }
        rx.decode_bits(&damaged(rate, &frames[10], flips))
            .expect("decode");
        let d = rx.last_stats().decode.clone().expect("stats");
        assert_eq!(u32::from(d.epsilon_0), flips[0], "{rate:?} {flips:?}");
        assert_eq!(
            u32::from(d.epsilon_t),
            flips.iter().sum::<u32>(),
            "{rate:?} {flips:?}"
        );
        assert_eq!(
            d.disposition.is_concealed(),
            repeat,
            "{rate:?} {flips:?}: {:?}",
            d.disposition
        );
        // One damaged frame leaves ε_R far below either threshold, so any
        // concealment here is a repeat, never a mute.
        assert!(!d.muted, "{rate:?} {flips:?}: one frame muted");
    }
}

/// BABA-A §7.6/§7.8 (full rate) and §14.5/§14.7 (half rate): the decoder
/// tracks `ε_R(0) = 0.95·ε_R(−1) + g·ε_T` and must mute while `ε_R`
/// exceeds the rate's threshold. The damage keeps every frame below the
/// repeat bound, so muting is the only reason any of them conceals. The
/// expected mute window is computed here from the spec's recursion, and
/// the mute must release as `ε_R` decays on clean frames.
#[test]
fn sustained_errors_mute_until_the_error_rate_estimate_recovers() {
    // (rate, flips, Eq. 96/197 gain, §7.8/§14.7 threshold).
    let cases: [(Rate, &[u32], f32, f32); 2] = [
        (
            Rate::FullRate7200x4400,
            &[1, 3, 3, 3, 1, 1, 1],
            0.000365,
            0.0875,
        ),
        (Rate::HalfRate3600x2450, &[2, 3], 0.001064, 0.096),
    ];
    for (rate, flips, gain, threshold) in cases {
        let eps_t = flips.iter().sum::<u32>() as f32;
        let frames = Vocoder::new(rate).encode(&program(120));
        let mut rx = Vocoder::new(rate);
        for f in &frames[..10] {
            rx.decode_bits(f).expect("prime");
        }
        let mut eps_r = 0.0f32;
        let mut muted = 0usize;
        let mut silent = false;
        for (i, f) in frames[10..90].iter().enumerate() {
            eps_r = 0.95 * eps_r + gain * eps_t;
            let pcm = rx.decode_bits(&damaged(rate, f, flips)).expect("decode");
            let d = rx.last_stats().decode.clone().expect("stats");
            let mute = eps_r > threshold;
            assert_eq!(
                d.disposition.is_concealed(),
                mute,
                "{rate:?} heavy frame {i}: ε_R = {eps_r}"
            );
            assert_eq!(d.muted, mute, "{rate:?} heavy frame {i}: ε_R = {eps_r}");
            if mute {
                muted += 1;
                // The mute crossfades out over its first frame; after that
                // the output must stay inside the [-5, 5] comfort-noise
                // band §7.8 / §14.7 allow a muted decoder.
                if muted > 1 {
                    let peak = pcm.iter().map(|s| s.unsigned_abs()).max().unwrap_or(0);
                    assert!(peak <= 5, "{rate:?} muted frame {muted}: peak {peak}");
                    silent = true;
                }
            }
        }
        assert!(muted > 0, "{rate:?}: ε_R never crossed {threshold}");
        assert!(silent, "{rate:?}: mute never held past its first frame");
        // Clean frames decay ε_R; speech returns once it is back under.
        let mut released = false;
        for f in &frames[90..120] {
            eps_r *= 0.95;
            rx.decode_bits(f).expect("decode");
            let d = rx.last_stats().decode.clone().expect("stats");
            assert_eq!(d.muted, eps_r > threshold, "{rate:?}: mute flag left ε_R");
            if eps_r > threshold {
                assert!(d.disposition.is_concealed(), "{rate:?}: released early");
            } else if d.disposition.is_speech() {
                released = true;
            }
        }
        assert!(released, "{rate:?}: mute never released");

        // ε_R is channel state: a reset clears it with everything else.
        rx.reset();
        let mut fresh = Vocoder::new(rate);
        for f in &frames[..5] {
            assert_eq!(
                rx.decode_bits(f).expect("decode"),
                fresh.decode_bits(f).expect("decode"),
                "{rate:?}: reset left error-rate state behind"
            );
        }
    }
}

/// The soft path must judge a damaged frame by the errors its own FEC
/// corrected, exactly as the hard path does: same counts, same repeat
/// decision, same audio.
#[test]
fn soft_decode_conceals_what_hard_decode_conceals() {
    let cases: [(Rate, &[u32]); 2] = [
        (Rate::FullRate7200x4400, &[3, 3, 3, 3, 0, 0, 0]),
        (Rate::HalfRate3600x2450, &[3, 3]),
    ];
    for (rate, flips) in cases {
        let n = rate.soft_frame_bits().expect("FEC-bearing rate");
        let frames = Vocoder::new(rate).encode(&program(20));
        let (mut hard, mut soft) = (Vocoder::new(rate), Vocoder::new(rate));
        for f in &frames[..10] {
            hard.decode_bits(f).expect("hard");
            soft.decode_soft(&llrs_of(f, n)).expect("soft");
        }
        let hurt = damaged(rate, &frames[10], flips);
        let a = hard.decode_bits(&hurt).expect("hard");
        let b = soft.decode_soft(&llrs_of(&hurt, n)).expect("soft");
        let (dh, ds) = (
            hard.last_stats().decode.clone().expect("stats"),
            soft.last_stats().decode.clone().expect("stats"),
        );
        assert_eq!(
            (ds.epsilon_0, ds.epsilon_t),
            (dh.epsilon_0, dh.epsilon_t),
            "{rate:?}: soft path lost its FEC counts"
        );
        assert!(
            ds.disposition.is_concealed(),
            "{rate:?}: soft did not repeat"
        );
        assert_eq!(a, b, "{rate:?}");
    }
}
