"""End-to-end checks of the façade: rates, round trip, streaming, errors."""

import numpy as np
import pytest

from blip25_vocoder import (
    FRAME_SAMPLES,
    EnhancementMode,
    LiveDecoder,
    LiveEncoder,
    Rate,
    Transcoder,
    Vocoder,
)

ALL_RATES = [
    Rate.FULL_RATE_7200X4400,
    Rate.FULL_RATE_4400X4400,
    Rate.HALF_RATE_3600X2450,
    Rate.HALF_RATE_2450X2450,
]
FEC_RATES = [Rate.FULL_RATE_7200X4400, Rate.HALF_RATE_3600X2450]
INFO_RATES = [Rate.FULL_RATE_4400X4400, Rate.HALF_RATE_2450X2450]


def speech_like(n_frames: int) -> np.ndarray:
    """A tone with an envelope — enough structure that the codec emits real
    parameters rather than the silence descriptor."""
    t = np.arange(n_frames * FRAME_SAMPLES)
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 3 * t / 8000)
    return (9000 * env * np.sin(2 * np.pi * 440 * t / 8000)).astype(np.int16)


@pytest.mark.parametrize("rate", ALL_RATES)
def test_frame_geometry(rate):
    assert rate.frame_samples == FRAME_SAMPLES == 160
    assert len(rate.erasure_frame()) == rate.fec_frame_bytes
    assert Vocoder(rate).fec_frame_bytes == rate.fec_frame_bytes


@pytest.mark.parametrize("rate,nbytes", [(r, n) for r, n in zip(ALL_RATES, [18, 11, 9, 7])])
def test_wire_frame_sizes(rate, nbytes):
    assert rate.fec_frame_bytes == nbytes


@pytest.mark.parametrize("rate", FEC_RATES)
def test_fec_rates_have_soft_form(rate):
    assert rate.soft_frame_bits == rate.fec_frame_bytes * 8


@pytest.mark.parametrize("rate", INFO_RATES)
def test_info_rates_have_no_soft_form(rate):
    assert rate.soft_frame_bits is None


@pytest.mark.parametrize("rate", ALL_RATES)
def test_round_trip_produces_audio(rate):
    """A round trip returns the right shape and is not silent."""
    pcm = speech_like(20)
    enc, dec = LiveEncoder(rate), LiveDecoder(rate)
    frames = []
    for i in range(0, len(pcm), FRAME_SAMPLES):
        frames += enc.push(pcm[i : i + FRAME_SAMPLES])
    frames += enc.flush()
    assert frames, "encoder produced no frames"
    assert all(len(f) == rate.fec_frame_bytes for f in frames)

    out = []
    for f in frames:
        out += dec.push(f)
    audio = np.concatenate(out)
    assert audio.dtype == np.int16
    assert audio.size % FRAME_SAMPLES == 0
    assert np.abs(audio.astype(np.int32)).max() > 0, "decoded to digital silence"


def test_streaming_accepts_ragged_chunks():
    """Chunk size need not divide the frame size; nothing is lost or doubled."""
    rate = Rate.HALF_RATE_3600X2450
    pcm = speech_like(30)
    whole = LiveEncoder(rate)
    ragged = LiveEncoder(rate)

    a = []
    for i in range(0, len(pcm), FRAME_SAMPLES):
        a += whole.push(pcm[i : i + FRAME_SAMPLES])
    a += whole.flush()

    b = []
    for i in range(0, len(pcm), 137):
        b += ragged.push(pcm[i : i + 137])
    b += ragged.flush()

    assert a == b


def test_pending_tracks_residue():
    enc = LiveEncoder(Rate.HALF_RATE_3600X2450)
    assert enc.pending_samples == 0
    enc.push(np.zeros(100, dtype=np.int16))
    assert enc.pending_samples == 100
    enc.push(np.zeros(60, dtype=np.int16))
    assert enc.pending_samples == 0

    dec = LiveDecoder(Rate.HALF_RATE_3600X2450)
    dec.push(b"\x00" * 4)
    assert dec.pending_bytes == 4


def test_reset_clears_cross_frame_state():
    """Two vocoders fed identically agree; resetting one restores agreement
    after it has been driven out of step."""
    rate = Rate.HALF_RATE_3600X2450
    pcm = speech_like(6)
    a, b = Vocoder(rate), Vocoder(rate)
    frames = [a.encode_pcm(pcm[i : i + 160]) for i in range(0, len(pcm), 160)]

    da, db = Vocoder(rate), Vocoder(rate)
    for f in frames:
        da.decode_bits(f)
    db.decode_bits(frames[0])
    db.reset()
    for f in frames:
        db.decode_bits(f)
    assert np.array_equal(da.decode_bits(frames[0]), db.decode_bits(frames[0]))


@pytest.mark.parametrize("rate", ALL_RATES)
def test_erasure_conceals(rate):
    """An erasure frame reports concealment; a real frame does not."""
    pcm = speech_like(4)
    enc = LiveEncoder(rate)
    frames = []
    for i in range(0, len(pcm), FRAME_SAMPLES):
        frames += enc.push(pcm[i : i + FRAME_SAMPLES])
    frames += enc.flush()

    v = Vocoder(rate)
    v.decode_bits(frames[0])
    assert v.last_disposition().concealed is False

    v.decode_bits(rate.erasure_frame())
    assert v.last_disposition().concealed is True


def test_disposition_is_a_bit_word():
    v = Vocoder(Rate.HALF_RATE_3600X2450)
    assert v.last_disposition() is None
    v.decode_bits(Rate.HALF_RATE_3600X2450.erasure_frame())
    d = v.last_disposition()
    assert d.raw & 0x0020
    assert isinstance(d.speech, bool) and isinstance(d.tone, bool)
    assert "concealed=True" in repr(d)


@pytest.mark.parametrize("rate", INFO_RATES)
def test_no_fec_rates_report_no_errors(rate):
    v = Vocoder(rate)
    v.decode_bits(rate.erasure_frame())
    assert v.last_decode_errors() == (0, 0)


@pytest.mark.parametrize("rate", FEC_RATES)
def test_soft_decode_matches_hard_decode_on_confident_llrs(rate):
    """Saturated LLRs carry the same information as the hard bits, so both
    paths must produce identical audio."""
    pcm = speech_like(4)
    enc = LiveEncoder(rate)
    frames = []
    for i in range(0, len(pcm), FRAME_SAMPLES):
        frames += enc.push(pcm[i : i + FRAME_SAMPLES])
    frames += enc.flush()
    frame = frames[1]

    bits = np.unpackbits(np.frombuffer(frame, dtype=np.uint8))[: rate.soft_frame_bits]
    llrs = np.where(bits == 1, 127, -127).astype(np.int8)

    hard = Vocoder(rate).decode_bits(frame)
    soft = Vocoder(rate).decode_soft(llrs)
    assert np.array_equal(hard, soft)


@pytest.mark.parametrize("rate", INFO_RATES)
def test_soft_decode_rejected_without_fec(rate):
    with pytest.raises(ValueError):
        Vocoder(rate).decode_soft(np.zeros(72, dtype=np.int8))


def test_wrong_lengths_raise_value_error():
    v = Vocoder(Rate.FULL_RATE_7200X4400)
    with pytest.raises(ValueError):
        v.encode_pcm(np.zeros(159, dtype=np.int16))
    with pytest.raises(ValueError):
        v.decode_bits(b"\x00" * 17)
    with pytest.raises(ValueError):
        v.decode_soft(np.zeros(143, dtype=np.int8))


def test_transcode_between_rates():
    pcm = speech_like(4)
    enc = LiveEncoder(Rate.HALF_RATE_3600X2450)
    frames = []
    for i in range(0, len(pcm), FRAME_SAMPLES):
        frames += enc.push(pcm[i : i + FRAME_SAMPLES])
    frames += enc.flush()

    t = Transcoder(Rate.HALF_RATE_3600X2450, Rate.FULL_RATE_7200X4400)
    out = t.transcode(frames[0])
    assert len(out) == Rate.FULL_RATE_7200X4400.fec_frame_bytes
    assert Vocoder(Rate.FULL_RATE_7200X4400).decode_bits(out).size == FRAME_SAMPLES


def test_same_rate_fec_strip_round_trips_exactly():
    """FEC <-> no-FEC at the same rate is a pure reframing, so a round trip
    must return the original bytes."""
    pcm = speech_like(4)
    enc = LiveEncoder(Rate.FULL_RATE_7200X4400)
    frames = []
    for i in range(0, len(pcm), FRAME_SAMPLES):
        frames += enc.push(pcm[i : i + FRAME_SAMPLES])
    frames += enc.flush()

    strip = Transcoder(Rate.FULL_RATE_7200X4400, Rate.FULL_RATE_4400X4400)
    add = Transcoder(Rate.FULL_RATE_4400X4400, Rate.FULL_RATE_7200X4400)
    for f in frames:
        assert add.transcode(strip.transcode(f)) == f


def test_enhancement_defaults_off_and_toggles():
    v = Vocoder(Rate.HALF_RATE_3600X2450)
    assert v.enhancement == EnhancementMode.NONE
    v.set_enhancement(EnhancementMode.CLASSICAL)
    assert v.enhancement == EnhancementMode.CLASSICAL


def test_repr_is_informative():
    assert "FullRate7200x4400" in repr(Vocoder(Rate.FULL_RATE_7200X4400))
