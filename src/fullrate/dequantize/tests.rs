use super::*;

// ---- Pitch decode ----------------------------------------------------

#[test]
fn pitch_decode_reserved_returns_none() {
    for b0 in 208u8..=255 {
        assert_eq!(pitch_decode(b0), None, "b0={b0}");
    }
}

#[test]
fn pitch_decode_b0_zero_gives_l9_k3() {
    let p = pitch_decode(0).unwrap();
    assert_eq!(p.l, 9);
    assert_eq!(p.k, 3);
    // ω̃₀ = 4π / 39.5 ≈ 0.31819
    assert!((p.omega_0 - 4.0 * PI / 39.5).abs() < 1e-6);
}

#[test]
fn pitch_decode_b0_max_gives_l56_k12() {
    let p = pitch_decode(PITCH_INDEX_MAX).unwrap();
    assert_eq!(p.l, 56);
    assert_eq!(p.k, 12);
    // ω̃₀ = 4π / 246.5
    assert!((p.omega_0 - 4.0 * PI / 246.5).abs() < 1e-6);
}

#[test]
fn pitch_decode_omega_strictly_decreasing_in_b0() {
    let mut prev = f32::INFINITY;
    for b0 in 0..=PITCH_INDEX_MAX {
        let p = pitch_decode(b0).unwrap();
        assert!(p.omega_0 < prev, "ω̃₀ not decreasing at b0={b0}");
        prev = p.omega_0;
    }
}

#[test]
fn pitch_decode_l_in_valid_range() {
    for b0 in 0..=PITCH_INDEX_MAX {
        let p = pitch_decode(b0).unwrap();
        assert!((9..=56).contains(&p.l), "L={} out of range at b0={b0}", p.l);
    }
}

#[test]
fn vuv_band_count_at_boundary() {
    // L=36 → K = floor(38/3) = 12
    assert_eq!(vuv_band_count(36), 12);
    // L=37..56 → K = 12 (capped)
    for l in 37..=56 {
        assert_eq!(vuv_band_count(l), 12, "L={l}");
    }
    // L=9 → K=3
    assert_eq!(vuv_band_count(9), 3);
}

// ---- Annex F / G / J generated tables --------------------------------

#[test]
fn annex_f_table_shape_and_spot_values() {
    // 48 L values × 5 m values (m=3..=7).
    assert_eq!(IMBE_GAIN_ALLOC.len(), 48);
    for row in IMBE_GAIN_ALLOC.iter() {
        assert_eq!(row.len(), 5);
        for entry in row {
            assert!(entry.b_m >= 1 && entry.b_m <= 10);
            assert!(entry.delta_m > 0.0);
        }
    }
    // L=9, m=3 first row: B_m=10, Delta_m=0.003100.
    let r = IMBE_GAIN_ALLOC[0][0];
    assert_eq!(r.b_m, 10);
    assert!((r.delta_m - 0.003100).abs() < 1e-6);
    // L=9, m=4: B_m=9, Delta_m=0.004020.
    let r = IMBE_GAIN_ALLOC[0][1];
    assert_eq!(r.b_m, 9);
    assert!((r.delta_m - 0.004020).abs() < 1e-6);
}

#[test]
fn annex_g_table_shape_and_offsets() {
    // 1272 entries total; 48 (offset, len) pairs.
    assert_eq!(IMBE_HOC_ENTRIES.len(), 1272);
    assert_eq!(IMBE_HOC_OFFSETS.len(), 48);

    // Per-L̂ length = L̂ − 6.
    for (i, &(_off, len)) in IMBE_HOC_OFFSETS.iter().enumerate() {
        let l = (i + 9) as u32;
        assert_eq!(len, l - 6, "L={l}");
    }
    // Offsets must be contiguous and cover all entries.
    let (last_off, last_len) = IMBE_HOC_OFFSETS[47];
    assert_eq!(last_off + last_len, IMBE_HOC_ENTRIES.len() as u32);

    // Spot: L=9 first row → C_i=4, C_k=2, b_m=8, B_m=9.
    let r = IMBE_HOC_ENTRIES[0];
    assert_eq!((r.c_i, r.c_k, r.b_m, r.b_m_bits), (4, 2, 8, 9));
}

#[test]
fn annex_g_b_m_walks_8_upward_per_l() {
    // Per spec §1.8.2 Eq. 72: the b_m index walks contiguously
    // from 8 upward within each L̂.
    for (l_idx, &(off, len)) in IMBE_HOC_OFFSETS.iter().enumerate() {
        let entries = &IMBE_HOC_ENTRIES[off as usize..(off + len) as usize];
        for (j, e) in entries.iter().enumerate() {
            assert_eq!(
                e.b_m,
                8 + j as u8,
                "L={}: row {j} expected b_m={}, got {}",
                l_idx + 9,
                8 + j as u8,
                e.b_m
            );
        }
    }
}

#[test]
fn annex_j_block_lengths_sum_to_l() {
    for (l_idx, row) in IMBE_BLOCK_LENGTHS.iter().enumerate() {
        let l = (l_idx + 9) as u32;
        let sum: u32 = row.iter().map(|&x| x as u32).sum();
        assert_eq!(sum, l, "L={l}");
        // Eq. 66: non-decreasing.
        for i in 0..5 {
            assert!(row[i] <= row[i + 1], "L={l}: blocks not non-decreasing");
        }
    }
}

// ---- Gain dequantization (Annex E) -----------------------------------

#[test]
fn gain_table_endpoints_match_spec() {
    // Spec spot values from impl-spec §7.1 / §12.1.
    assert!((decode_gain(0) - (-2.842205)).abs() < 1e-6);
    assert!((decode_gain(63) - 8.695827).abs() < 1e-6);
}

#[test]
fn gain_table_is_strictly_monotone() {
    for i in 0..63 {
        assert!(
            decode_gain(i) < decode_gain(i + 1),
            "gain table not strictly increasing at b̂₂={i}"
        );
    }
}

#[test]
fn gain_encode_decode_roundtrip_on_table_values() {
    // Encoding a table value must return its index (within ties).
    for i in 0..64u8 {
        let g = decode_gain(i);
        assert_eq!(encode_gain(g), i, "roundtrip failed at b̂₂={i}");
    }
}

#[test]
fn gain_encode_saturates_outside_range() {
    assert_eq!(encode_gain(-100.0), 0);
    assert_eq!(encode_gain(100.0), 63);
    assert_eq!(encode_gain(f32::NEG_INFINITY), 0);
    assert_eq!(encode_gain(f32::INFINITY), 63);
}

#[test]
fn gain_encode_picks_nearest_neighbour() {
    // For every adjacent pair, the midpoint should round to one
    // side and a value just past it to the other.
    for i in 0..63u8 {
        let lo = decode_gain(i);
        let hi = decode_gain(i + 1);
        let mid = (lo + hi) / 2.0;
        // Just below the midpoint → the lower bin.
        let just_below = mid - (hi - lo) * 0.01;
        assert_eq!(encode_gain(just_below), i, "below midpoint at i={i}");
        // Just above the midpoint → the upper bin.
        let just_above = mid + (hi - lo) * 0.01;
        assert_eq!(encode_gain(just_above), i + 1, "above midpoint at i={i}");
    }
}

// ---- Inverse uniform quantizer (§1.8.2) ------------------------------

#[test]
fn decode_uniform_zero_bits_is_zero() {
    for delta in [0.001f32, 1.0, 100.0] {
        assert_eq!(decode_uniform(0, 0, delta), 0.0);
        assert_eq!(decode_uniform(7, 0, delta), 0.0);
    }
}

#[test]
fn decode_uniform_midtread_centre_offset() {
    // For B=4: half = 8. Codes 7 and 8 straddle zero by ±0.5·Δ.
    let delta = 0.0964f32; // matches the spec example
    assert!((decode_uniform(7, 4, delta) - (-0.5 * delta)).abs() < 1e-7);
    assert!((decode_uniform(8, 4, delta) - 0.5 * delta).abs() < 1e-7);
    // Ends of the range:
    assert!((decode_uniform(0, 4, delta) - (-7.5 * delta)).abs() < 1e-7);
    assert!((decode_uniform(15, 4, delta) - 7.5 * delta).abs() < 1e-7);
}

#[test]
fn hoc_step_size_matches_spec_example() {
    // §1.8.2: 4 bits at k=3 → Δ̃ = 0.40 · 0.241 = 0.0964.
    let s = hoc_step_size(4, 3);
    assert!((s - 0.0964).abs() < 1e-6);
}

#[test]
fn hoc_step_size_clamps_high_k() {
    // k ≥ 10 must use the same value as k=10 (Table 4 last row).
    let s10 = hoc_step_size(5, 10);
    for k in 10..=20u8 {
        assert_eq!(hoc_step_size(5, k), s10);
    }
}

// ---- Gain vector recovery (§1.8.3) -----------------------------------

#[test]
fn decode_gain_dct_only_g1_with_zero_quantizer_indices() {
    // With b̂_3..b̂_7 all set to the midtread centre (2^{B-1}), the
    // decoded G̃_2..G̃_6 should each be +0.5·Δ_m, NOT zero — that's
    // the midtread bias. To get exactly zero across G̃_2..G̃_6 we
    // can't with this quantizer, but we can verify the formula
    // against direct computation.
    let mut b = [0u16; 59];
    b[2] = 31; // middle-ish gain index
    for m_idx in 0..5 {
        // Set b_m to the midtread centre.
        let alloc = IMBE_GAIN_ALLOC[0][m_idx]; // L=9
        b[m_idx + 3] = 1u16 << (alloc.b_m - 1);
    }
    let g = decode_gain_dct(&b, 9);
    assert!((g[0] - decode_gain(31)).abs() < 1e-6);
    for m_idx in 0..5 {
        let alloc = IMBE_GAIN_ALLOC[0][m_idx];
        let expected = alloc.delta_m * 0.5;
        assert!(
            (g[m_idx + 1] - expected).abs() < 1e-6,
            "G̃_{}: expected {expected}, got {}",
            m_idx + 2,
            g[m_idx + 1]
        );
    }
}

#[test]
fn gain_to_residuals_constant_g1_propagates_uniformly() {
    // If only G̃_1 = c (DC term) and the rest are zero, the inverse
    // 6-point DCT must produce R̃_i = c for every i.
    let g = [3.5f32, 0.0, 0.0, 0.0, 0.0, 0.0];
    let r = gain_to_residuals(&g);
    for (i, r) in r.iter().enumerate() {
        assert!((r - 3.5).abs() < 1e-5, "R̃_{}: {r}", i + 1);
    }
}

#[test]
fn gain_to_residuals_uses_fixed_six_denominator() {
    // The corrected Eq. 69 uses `/6` uniformly, so the output does
    // NOT depend on the per-block lengths (Annex J). With
    // only G̃_3 = 1 and α(3) = 2, the six outputs form a cosine
    // sequence at frequency m=3 over the six i-indices.
    //
    //   arg(i_0) = π · 2 · (i_0 + 0.5) / 6
    //   R̃_{i_0+1} = 2 · cos(arg)
    //
    // Check the full sequence.
    let mut g = [0f32; 6];
    g[2] = 1.0; // G̃_3 only (m_0 = 2)
    let r = gain_to_residuals(&g);
    for (i_0, r) in r.iter().enumerate() {
        let expected = 2.0 * (std::f32::consts::PI * 2.0 * (i_0 as f32 + 0.5) / 6.0).cos();
        assert!(
            (r - expected).abs() < 1e-5,
            "R̃_{}: got {}, expected {}",
            i_0 + 1,
            r,
            expected
        );
    }
}

// ---- HOC reconstruction (§1.8.4) -------------------------------------

#[test]
fn block_dct_forward_then_inverse_is_identity() {
    for &n in &[1usize, 2, 3, 5, 7, 10] {
        let samples: [f32; MAX_BLOCK_SIZE] = std::array::from_fn(|i| {
            if i < n {
                (i as f32 + 1.0).sin() * 2.0
            } else {
                0.0
            }
        });
        let c = forward_block_dct(&samples, n);
        // Place c into block 0 of a 6-block matrix; rest empty.
        let mut matrix = [[0f32; MAX_BLOCK_SIZE]; 6];
        matrix[0] = c;
        // Block layout: block 0 takes n samples, blocks 1..5 are 0.
        let mut blocks = [0u8; 6];
        blocks[0] = n as u8;
        let t = inverse_block_dct(&matrix, &blocks);
        for i in 0..n {
            assert!(
                (t[i] - samples[i]).abs() < 1e-4,
                "n={n}, i={i}: expected {}, got {}",
                samples[i],
                t[i]
            );
        }
    }
}

#[test]
fn assemble_hoc_matrix_block_means_match_r_i() {
    // C̃_{i,1} (k=1, 0-based [0]) must equal R̃_i for every block,
    // regardless of the b array (Annex G entries only fill k ≥ 2).
    let b = [0u16; 59];
    let r = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let c = assemble_hoc_matrix(&b, 9, &r);
    for i in 0..6 {
        assert_eq!(c[i][0], r[i]);
    }
}

#[test]
fn assemble_hoc_matrix_routes_via_eq_72() {
    // For L=9 the first three Annex G entries are
    // (C_i=4, C_k=2, b_m=8, B_m=9), (5,2,9,8), (6,2,10,7).
    // Setting b[8]=midtread+1, b[9]=midtread+1, b[10]=midtread+1
    // should produce non-zero C̃ at exactly (3,1), (4,1), (5,1)
    // (0-based) and zero elsewhere.
    let mut b = [0u16; 59];
    b[8] = (1u16 << 8) + 1; // B_m=9 → midtread offset, then +1
    b[9] = (1u16 << 7) + 1; // B_m=8
    b[10] = (1u16 << 6) + 1; // B_m=7
    let r = [0f32; 6];
    let c = assemble_hoc_matrix(&b, 9, &r);

    // All block means are zero (r = 0).
    for row in &c {
        assert_eq!(row[0], 0.0);
    }
    // Non-zero entries at the routed positions only.
    assert_ne!(c[3][1], 0.0, "(C_i=4, C_k=2)");
    assert_ne!(c[4][1], 0.0, "(C_i=5, C_k=2)");
    assert_ne!(c[5][1], 0.0, "(C_i=6, C_k=2)");
    // Untouched cells stay zero.
    assert_eq!(c[0][1], 0.0);
    assert_eq!(c[1][1], 0.0);
    assert_eq!(c[2][1], 0.0);
}

// ---- Inverse log-magnitude prediction (§1.8.5) -----------------------

#[test]
fn decoder_state_init_matches_spec() {
    let s = DecoderState::new();
    assert_eq!(s.previous_l(), 30);
    // Notional frame −1 carries 1, so the first emitted frame carries 0 —
    // the phase the reference encoder uses. See `quantize`'s sync step and
    // `first_emitted_sync_bit_is_zero_like_the_reference`.
    assert!(s.previous_sync());
    // All entries 1.0 (including index 0 which is the virtual M̃_0).
    for i in 0..=L_MAX as usize + 1 {
        assert_eq!(s.prev_m_linear[i], 1.0);
    }
}

#[test]
fn prev_m_at_clamps_for_indices_above_prev_l() {
    // Configure prev_l = 9 with distinct amplitudes; reads beyond
    // index 9 must return prev_m_linear[9].
    let mut s = DecoderState::new();
    s.prev_l = 9;
    for i in 0..=L_MAX as usize + 1 {
        s.prev_m_linear[i] = 0.5; // placeholder
    }
    s.prev_m_linear[0] = 1.0;
    for i in 1..=9 {
        s.prev_m_linear[i] = i as f32; // 1.0, 2.0, …, 9.0
    }
    assert_eq!(s.prev_m_at(0), 1.0);
    assert_eq!(s.prev_m_at(1), 1.0);
    assert_eq!(s.prev_m_at(9), 9.0);
    // Eq. 79: clamp.
    assert_eq!(s.prev_m_at(10), 9.0);
    assert_eq!(s.prev_m_at(56), 9.0);
    assert_eq!(s.prev_m_at(57), 9.0);
}

#[test]
fn log_prediction_with_unit_prev_m_subtracts_to_zero() {
    // prev_m all 1.0 → log₂ = 0 everywhere → predictor terms all 0
    // → log_m[l] = T̃_l directly. Tests that the global mean term
    // and the per-harmonic terms cancel correctly.
    let mut t = [0f32; L_MAX as usize];
    for (i, t) in t.iter_mut().enumerate().take(30) {
        *t = (i as f32) * 0.1 - 1.5; // varied non-trivial T values
    }
    let state = DecoderState::new();
    let log_m = apply_log_prediction(&t, 30, &state);
    for l in 1..=30usize {
        assert!(
            (log_m[l] - t[l - 1]).abs() < 1e-5,
            "l={l}: expected {}, got {}",
            t[l - 1],
            log_m[l]
        );
    }
}

#[test]
fn log_prediction_constant_prev_amplitude_subtracts_constant() {
    // If all prev M̃ are the same constant C ≠ 1 (so log₂C ≠ 0):
    //   per-harmonic prediction term = ρ · log₂C
    //   global mean term = ρ · log₂C
    //   net contribution = 0
    // Result: log_m[l] = T̃_l (same as unit case).
    let mut state = DecoderState::new();
    state.prev_l = 20;
    for i in 0..=L_MAX as usize + 1 {
        state.prev_m_linear[i] = 4.0;
    }
    state.prev_m_linear[0] = 1.0; // M̃_0 is always 1
    let mut t = [0f32; L_MAX as usize];
    t[..15].fill(0.5);
    let log_m = apply_log_prediction(&t, 15, &state);
    // Per-harmonic prediction term uses M̃_l(−1) for l>=1 (= 4.0).
    // Mean term averages the same 4.0 values.
    // The virtual M̃_0 = 1 introduces a small skew at l with
    // ⌊k_l⌋ = 0, but for l_curr=15 and l_prev=20 the smallest
    // k_l = 20·1/15 ≈ 1.33, so floor is 1 (not 0). No skew.
    for l in 1..=15 {
        assert!(
            (log_m[l] - t[l - 1]).abs() < 1e-5,
            "l={l}: expected {}, got {}",
            t[l - 1],
            log_m[l]
        );
    }
}

// ---- Frame sync (§1.8.6) ---------------------------------------------

#[test]
fn expected_sync_bit_toggles() {
    assert!(expected_sync_bit(false));
    assert!(!expected_sync_bit(true));
}

/// The reference's full-rate output starts every stem with `b̂_{L+2} = 0`
/// and alternates from there — measured on `tv-rc` for both its native
/// encodes (`p25/*.bit`) and its rate conversions into full rate
/// (`r33/p25/*.bit`), all three stems, 2850 frames, zero exceptions.
///
/// This pins the *phase*, which `expected_sync_bit_toggles` above cannot:
/// alternation holds for either phase, and the wrong one costs a
/// bit-exactness miss on every frame, because `b̂_{L+2}` rides in the
/// uncoded `û₇` where no FEC hides it.
#[test]
fn first_emitted_sync_bit_is_zero_like_the_reference() {
    let pitch = pitch_decode(0).unwrap();
    let l = pitch.l;
    let params = MbeParams::new(pitch.omega_0, l, &[true; 9], &[100.0f32; 9]).unwrap();

    let mut enc = DecoderState::new();
    let emitted: Vec<u16> = (0..6)
        .map(|_| quantize(&params, &mut enc).unwrap()[(l + 2) as usize] & 1)
        .collect();
    assert_eq!(
        emitted,
        vec![0, 1, 0, 1, 0, 1],
        "cold-start sync phase must put 0 on the first emitted frame"
    );
}

// ---- Pitch index extraction (§1.4.2 fixed slots) ---------------------

#[test]
fn extract_pitch_index_round_trip_via_priority_table() {
    // Build a known b array, prioritize at any L (any L works for
    // pitch since positions are L-invariant per §1.3.1 robustness),
    // and verify extraction recovers the exact b̂₀.
    for b0 in 0..=255u8 {
        let mut b = [0u16; 59];
        b[0] = u16::from(b0);
        // Other params kept zero.
        let u = crate::fullrate::priority::prioritize(&b, 9);
        assert_eq!(extract_pitch_index(&u), b0, "b̂₀ = {b0}");
    }
}

// ---- Top-level dequantize -----------------------------------

#[test]
fn dequantize_rejects_reserved_pitch() {
    let mut b = [0u16; 59];
    b[0] = 220; // reserved
    let u = crate::fullrate::priority::prioritize(&b, 9);
    let mut state = DecoderState::new();
    assert_eq!(dequantize(&u, &mut state), Err(DecodeError::BadPitch));
}

#[test]
fn dequantize_produces_sane_silence_for_zero_b() {
    // b̂₀ = 0 → ω₀ = 4π/39.5, L = 9, K = 3
    // All other bits zero → quantizer indices at midtread base
    //   (which represents −2^{B−1} + 0.5 step → small negative
    //    log-amplitudes, NOT silence per se). But this is a valid
    //    decode path — the caller should not crash.
    let b = [0u16; 59];
    let u = crate::fullrate::priority::prioritize(&b, 9);
    let mut state = DecoderState::new();
    let p = dequantize(&u, &mut state).expect("decode");
    assert_eq!(p.harmonic_count(), 9);
    assert!((p.omega_0() - 4.0 * PI / 39.5).abs() < 1e-6);
    // All voicing bits in b̂₁ are zero → all unvoiced.
    for l in 1..=9 {
        assert!(!p.voiced(l));
    }
    // All amplitudes finite and non-negative.
    for l in 1..=9 {
        let a = p.amplitude(l);
        assert!(a.is_finite() && a >= 0.0, "l={l}: M̃ = {a}");
    }
    // State updated.
    assert_eq!(state.previous_l(), 9);
}

#[test]
fn dequantize_advances_decoder_state() {
    let b = [0u16; 59];
    let u = crate::fullrate::priority::prioritize(&b, 9);
    let mut state = DecoderState::new();
    let p1 = dequantize(&u, &mut state).unwrap();
    let prev_l_after_first = state.previous_l();
    assert_eq!(prev_l_after_first, p1.harmonic_count());

    // Run a second frame; result will differ because prev_m is no
    // longer the uniform init state.
    let p2 = dequantize(&u, &mut state).unwrap();
    assert_eq!(p2.harmonic_count(), p1.harmonic_count());
    assert_eq!(state.previous_l(), p2.harmonic_count());
}

// ---- decode_to_params -------------------------------------------------

/// Build a synthetic full-rate [`Frame`] with a given `b̂₀` and
/// everything else zero. Returns the frame ready for
/// `decode_to_params`.
fn frame_with_pitch(b0: u8) -> crate::fullrate::frame::Frame {
    let mut b = [0u16; 59];
    b[0] = u16::from(b0);
    let u = crate::fullrate::priority::prioritize(&b, 9);
    crate::fullrate::frame::Frame {
        info: u,
        errors: [0u8; 8],
    }
}

#[test]
fn decode_to_params_dispatches_voice_on_valid_pitch() {
    let frame = frame_with_pitch(0);
    let mut state = FullrateDecoderState::new();
    match decode_to_params(&frame, &mut state) {
        Decoded::Voice(p) => {
            assert_eq!(p.harmonic_count(), 9);
            assert_eq!(state.previous_l(), 9);
        }
        Decoded::Erasure => panic!("expected Voice"),
    }
}

#[test]
fn decode_to_params_dispatches_erasure_on_reserved_pitch() {
    let frame = frame_with_pitch(220); // reserved range
    let mut state = FullrateDecoderState::new();
    // Seed non-trivial state so we can verify it's untouched.
    state.prev_l = 15;
    state.prev_sync = true;
    match decode_to_params(&frame, &mut state) {
        Decoded::Erasure => {}
        Decoded::Voice(_) => panic!("expected Erasure"),
    }
    // State unchanged on erasure.
    assert_eq!(state.previous_l(), 15);
    assert!(state.prev_sync);
}

#[test]
fn decode_to_params_voice_advances_state_erasure_does_not() {
    let voice_frame = frame_with_pitch(0);
    let erasure_frame = frame_with_pitch(230);
    let mut state = FullrateDecoderState::new();
    assert!(matches!(
        decode_to_params(&voice_frame, &mut state),
        Decoded::Voice(_)
    ));
    let l_after_voice = state.previous_l();
    let sync_after_voice = state.prev_sync;

    // Erasure must not touch state.
    assert!(matches!(
        decode_to_params(&erasure_frame, &mut state),
        Decoded::Erasure
    ));
    assert_eq!(state.previous_l(), l_after_voice);
    assert_eq!(state.prev_sync, sync_after_voice);
}

#[test]
fn imbe_decoder_state_alias_is_decoder_state() {
    // Compile-time check that the alias is a true alias, not a
    // newtype wrapper.
    fn takes_decoder_state(_: &mut DecoderState) {}
    let mut s: FullrateDecoderState = FullrateDecoderState::new();
    takes_decoder_state(&mut s);
}

// ---- Encoder side ----------------------------------------------------

#[test]
fn encode_pitch_roundtrip_across_full_range() {
    for b0 in 0..=PITCH_INDEX_MAX {
        let p = pitch_decode(b0).unwrap();
        assert_eq!(encode_pitch(p.omega_0), Some(b0), "b̂₀ = {b0}");
    }
}

#[test]
fn encode_pitch_rejects_out_of_range_omega() {
    assert_eq!(encode_pitch(0.0), None);
    assert_eq!(encode_pitch(-0.1), None);
    assert_eq!(encode_pitch(PI), None);
    assert_eq!(encode_pitch(PI + 0.1), None);
    // Just above the highest pitch (b̂₀ = 0 → ω₀ = 4π/39.5 ≈ 0.318).
    assert_eq!(encode_pitch(0.5), None);
}

#[test]
fn collapse_vuv_roundtrips_against_expand() {
    // For every L, K and every possible b̂₁ value, expand then
    // collapse should recover the original b̂₁.
    for l in [9u8, 16, 36, 37, 56] {
        let k = vuv_band_count(l);
        let max = 1u32 << k;
        for b1 in 0..max as u16 {
            let v = expand_vuv(b1, l, k);
            let b1_back = collapse_vuv(&v[..l as usize], k);
            assert_eq!(b1_back, b1, "L={l}, K={k}, b̂₁={b1:#x}");
        }
    }
}

#[test]
fn encode_uniform_roundtrips_at_quantizer_grid() {
    // For every B in 1..=10, every code 0..2^B-1 must roundtrip.
    for b_bits in 1..=10u8 {
        let max = 1u32 << b_bits;
        let delta = 0.5f32; // arbitrary positive
        for code in 0..max as u16 {
            let v = decode_uniform(code, b_bits, delta);
            let back = encode_uniform(v, b_bits, delta);
            assert_eq!(back, code, "B={b_bits}, code={code}");
        }
    }
}

#[test]
fn encode_uniform_zero_bits_returns_zero() {
    assert_eq!(encode_uniform(0.0, 0, 1.0), 0);
    assert_eq!(encode_uniform(123.0, 0, 1.0), 0);
}

#[test]
fn encode_uniform_clamps_outside_range() {
    // B=4, half=8, range = (-7.5..=7.5)*Δ.
    assert_eq!(encode_uniform(-1000.0, 4, 1.0), 0);
    assert_eq!(encode_uniform(1000.0, 4, 1.0), 15);
}

#[test]
fn forward_block_dct_inverts_inverse_block_dct() {
    // Check that the public forward_block_dct is the proper inverse
    // of inverse_block_dct (paired exact inversion).
    for &n in &[1usize, 2, 3, 5, 7, 10] {
        let samples: [f32; MAX_BLOCK_SIZE] = std::array::from_fn(|i| {
            if i < n {
                (i as f32 + 1.0).sin() * 2.0
            } else {
                0.0
            }
        });
        let c = forward_block_dct(&samples, n);
        let mut matrix = [[0f32; MAX_BLOCK_SIZE]; 6];
        matrix[0] = c;
        let mut blocks = [0u8; 6];
        blocks[0] = n as u8;
        let t = inverse_block_dct(&matrix, &blocks);
        for i in 0..n {
            assert!((t[i] - samples[i]).abs() < 1e-4, "n={n}, i={i}");
        }
    }
}

#[test]
fn gain_dct_is_self_inverse_post_eq_69_correction() {
    // Both Eq. 61 (forward) and the corrected Eq. 69 (inverse) use
    // denominator 6, so the pair is exact-inverse for
    // all 6-element vectors regardless of the Annex J block layout
    // the decoder later applies downstream.
    let r: [f32; 6] = [1.0, -2.5, 0.3, 0.0, -0.7, 1.8];
    let g = residuals_to_gain(&r);
    let r2 = gain_to_residuals(&g);
    for i in 0..6 {
        assert!(
            (r2[i] - r[i]).abs() < 1e-4,
            "round-trip: i={i}: {} vs {}",
            r2[i],
            r[i]
        );
    }
}

#[test]
fn gain_dct_dc_only_input_propagates_uniformly() {
    // R̂ = [c, c, c, c, c, c] → Ĝ_1 = c, Ĝ_2..6 ≈ 0 (DCT of constant).
    let c = 3.5;
    let r = [c; 6];
    let g = residuals_to_gain(&r);
    assert!((g[0] - c).abs() < 1e-5);
    for (m, g) in g.iter().enumerate().skip(1) {
        assert!(g.abs() < 1e-5, "Ĝ_{m} = {g}");
    }
}

#[test]
fn forward_log_prediction_inverts_apply_log_prediction() {
    // Pick a state and a current frame, feed log_m through forward
    // then inverse — should recover log_m exactly (modulo float).
    let state = DecoderState::new();
    let l = 30u8;
    let mut log_m = [0f32; L_MAX as usize + 2];
    log_m[0] = 0.0; // virtual M̃_0 = 1 → log = 0
    for (i, log_m) in log_m.iter_mut().enumerate().take(l as usize + 1).skip(1) {
        *log_m = (i as f32 * 0.1) - 1.5; // varied
    }
    let t = forward_log_prediction(&log_m, l, &state);
    let log_m_back = apply_log_prediction(&t, l, &state);
    for i in 1..=l as usize {
        assert!(
            (log_m_back[i] - log_m[i]).abs() < 1e-4,
            "i={i}: {} vs {}",
            log_m_back[i],
            log_m[i]
        );
    }
}

#[test]
fn quantize_pitch_and_vuv_roundtrip_against_dequantize() {
    // Pitch (Eq. 45 ↔ Eq. 46) and V/UV (collapse ↔ expand) are
    // both exact inverses; the gain DCT step is intentionally
    // lossy, so we don't expect b̂₂..b̂_{L+1} to roundtrip exactly. This
    // test pins down the bit-exact pieces.
    // Pick a pitch index whose decoded L lets us reuse the same L
    // in prioritize. b̂₀ = 0 → L = 9.
    let l = 9u8;
    let k = vuv_band_count(l);
    let mut b = [0u16; 59];
    b[0] = 0;
    b[1] = 0b101 & ((1u16 << k) - 1);
    let u = crate::fullrate::priority::prioritize(&b, l);

    let mut state_dec = DecoderState::new();
    let params = dequantize(&u, &mut state_dec).unwrap();

    let mut state_enc = DecoderState::new();
    let b_back = quantize(&params, &mut state_enc).unwrap();

    assert_eq!(b_back[0], b[0], "b̂₀ pitch");
    assert_eq!(b_back[1], b[1], "b̂₁ V/UV");
}

#[test]
fn quantize_multi_frame_predictor_state_tracks_decoder() {
    // Closed-loop invariant: after each call to quantize(), the encoder's predictor state must
    // equal what a fresh decoder reconstructs from the same bits. An
    // encoder that stored raw input amplitudes instead diverges from
    // the decoder after the first non-silent frame.
    use crate::fullrate::priority::prioritize;

    // Use an ω₀ whose decoder pairing lands at L=9 so encoder's
    // caller-supplied L matches decoder's Eq. 47 lookup — otherwise
    // the test conflates predictor-state drift with L-pairing disagreement.
    // b̂₀ = 0 pairs with L=9 at the decoder; encoder inverse uses
    // encode_pitch to land on the same index.
    let target_b0 = 0u8;
    let pitch = pitch_decode(target_b0).unwrap();
    let l = pitch.l;
    assert_eq!(l, 9, "sanity: b̂₀=0 pairs with L=9");
    let omega_0 = pitch.omega_0;
    // Round-trip the pitch through encode_pitch to make sure quantize()
    // emits the same b̂₀ (defensive; encoder uses a half-step floor that
    // can drift if the midpoint is borderline).
    assert_eq!(encode_pitch(omega_0), Some(target_b0));

    let voiced = [true; 9];
    let frames: Vec<MbeParams> = [[100.0f32; 9], [400.0; 9], [200.0; 9]]
        .iter()
        .map(|amps| MbeParams::new(omega_0, l, &voiced, amps).unwrap())
        .collect();

    let mut enc = DecoderState::new();
    let mut dec = DecoderState::new();

    for (i, params) in frames.iter().enumerate() {
        let b = quantize(params, &mut enc).unwrap();
        let u = prioritize(&b, l);
        let _ = dequantize(&u, &mut dec).unwrap();

        // Both state vectors track the same log-magnitude predictor
        // history after each frame; closed-loop feedback requires them
        // to be numerically identical.
        assert_eq!(
            enc.prev_l, dec.prev_l,
            "frame {i}: prev_l {} vs {}",
            enc.prev_l, dec.prev_l
        );
        for k in 0..=l as usize {
            assert!(
                (enc.prev_m_linear[k] - dec.prev_m_linear[k]).abs() < 1e-4,
                "frame {i}, harmonic {k}: enc={} dec={}",
                enc.prev_m_linear[k],
                dec.prev_m_linear[k]
            );
        }
    }
}

// ---- V/UV expansion --------------------------------------------------

#[test]
fn expand_vuv_all_voiced() {
    // L=9, K=3. b̂₁ = 0b111 → all 9 harmonics voiced.
    let v = expand_vuv(0b111, 9, 3);
    assert!(v[..9].iter().all(|&v| v), "a harmonic is not voiced: {v:?}");
    assert!(!v[9..].iter().any(|&v| v), "a padding bit is set: {v:?}");
}

#[test]
fn expand_vuv_all_unvoiced() {
    let v = expand_vuv(0, 9, 3);
    assert!(!v[..9].iter().any(|&v| v), "a harmonic is voiced: {v:?}");
}

#[test]
fn expand_vuv_band_groups_three_harmonics_each() {
    // L=9, K=3, b̂₁ = 0b101 (band 1 voiced, band 2 unvoiced, band 3 voiced).
    // Bands cover harmonics: 1..=3, 4..=6, 7..=9.
    let v = expand_vuv(0b101, 9, 3);
    for l in 1..=3 {
        assert!(v[l - 1], "band 1: l={l}");
    }
    for l in 4..=6 {
        assert!(!v[l - 1], "band 2: l={l}");
    }
    for l in 7..=9 {
        assert!(v[l - 1], "band 3: l={l}");
    }
}

#[test]
fn expand_vuv_band_msb_first() {
    // L=9, K=3, b̂₁ bit positions: bit 2 = band 1, bit 1 = band 2,
    // bit 0 = band 3. Set only band 1 (bit 2 = 1).
    let v = expand_vuv(0b100, 9, 3);
    for l in 1..=3 {
        assert!(v[l - 1], "band 1 MSB→bit K-1, l={l}");
    }
    for l in 4..=9 {
        assert!(!v[l - 1], "expected unvoiced, l={l}");
    }
}

#[test]
fn expand_vuv_l_above_36_absorbs_into_band_12() {
    // L=56, K=12. Harmonics 34..=56 all share band 12.
    // Set only band 12 (LSB of b̂₁).
    let mut b1 = 0u16;
    b1 |= 1 << 0; // band 12 voiced
    let v = expand_vuv(b1, 56, 12);
    for l in 1..=33 {
        assert!(!v[l - 1], "low band, l={l}");
    }
    for l in 34..=56 {
        assert!(v[l - 1], "band 12 absorbing, l={l}");
    }
}

#[test]
fn expand_vuv_l37_boundary() {
    // L=37, K=12. Harmonic 37 should map to band 12 even though
    // floor((37+2)/3) = 13 (out of K range) — the rule says
    // l > 36 → k_l = 12 directly.
    let mut b1 = 0u16;
    b1 |= 1 << 0; // band 12 voiced
    let v = expand_vuv(b1, 37, 12);
    assert!(v[36], "harmonic 37 should be band 12 (voiced)");
    for l in 1..=33 {
        assert!(!v[l - 1], "low band, l={l}");
    }
    for l in 34..=37 {
        assert!(v[l - 1], "band 12, l={l}");
    }
}

#[test]
fn expand_vuv_l_under_36_no_clamping_needed() {
    // For L=36, K=12 — all band indices floor((l+2)/3) for l=1..36
    // produce values 1..12, no clamping happens.
    let v_all_v = expand_vuv(0xFFFu16, 36, 12);
    for l in 1..=36 {
        assert!(v_all_v[l - 1], "l={l}");
    }
    let v_all_uv = expand_vuv(0, 36, 12);
    for l in 1..=36 {
        assert!(!v_all_uv[l - 1], "l={l}");
    }
}

#[test]
fn band_for_harmonic_matches_spec_examples() {
    // Cases from §1.3.2: L=9, K=3
    assert_eq!(band_for_harmonic(1, 3), 1);
    assert_eq!(band_for_harmonic(3, 3), 1);
    assert_eq!(band_for_harmonic(4, 3), 2);
    assert_eq!(band_for_harmonic(6, 3), 2);
    assert_eq!(band_for_harmonic(7, 3), 3);
    assert_eq!(band_for_harmonic(9, 3), 3);

    // L=37, K=12: harmonics 34..=36 → band 12 by formula;
    // harmonic 37 → band 12 by rule.
    assert_eq!(band_for_harmonic(33, 12), 11);
    assert_eq!(band_for_harmonic(34, 12), 12);
    assert_eq!(band_for_harmonic(36, 12), 12);
    assert_eq!(band_for_harmonic(37, 12), 12);
    assert_eq!(band_for_harmonic(56, 12), 12);
}
