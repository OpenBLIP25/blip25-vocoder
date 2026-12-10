"""The layer below the wire format: info vectors, FrameStatus, fullrate."""

import numpy as np
import pytest

from blip25_vocoder import (
    FRAME_SAMPLES,
    FrameStatus,
    LiveEncoder,
    Rate,
    Vocoder,
    fullrate,
)

ALL_RATES = [
    Rate.FULL_RATE_7200X4400,
    Rate.FULL_RATE_4400X4400,
    Rate.HALF_RATE_3600X2450,
    Rate.HALF_RATE_2450X2450,
]


def speech_like(n_frames: int) -> np.ndarray:
    t = np.arange(n_frames * FRAME_SAMPLES)
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 3 * t / 8000)
    return (9000 * env * np.sin(2 * np.pi * 440 * t / 8000)).astype(np.int16)


def frames_for(rate, n=6):
    enc = LiveEncoder(rate)
    pcm = speech_like(n)
    out = []
    for i in range(0, len(pcm), FRAME_SAMPLES):
        out += enc.push(pcm[i : i + FRAME_SAMPLES])
    return out + enc.flush()


# ── FrameStatus ────────────────────────────────────────────────────────


def test_clean_and_lost_differ():
    assert FrameStatus.clean() != FrameStatus.lost()
    assert FrameStatus.clean().error_rate == 0
    assert FrameStatus.clean().lost_flag is False
    assert FrameStatus.lost().lost_flag is True


def test_raw_error_metric_is_clamped():
    """An unclamped 255 would land outside the codec's live band and silently
    mean 'no concealment' on the worst frame in the stream."""
    assert FrameStatus(255).error_rate == 15
    assert FrameStatus(3).error_rate == 3
    assert FrameStatus(0).error_rate == 0


def test_mute_is_opt_in():
    assert FrameStatus(5).mute is False
    assert FrameStatus(5, mute=True).mute is True


def test_status_drives_concealment():
    """A frame declared lost conceals even though its bits are perfectly
    decodable — the status is not advisory."""
    rate = Rate.HALF_RATE_3600X2450
    frames = frames_for(rate)

    clean = Vocoder(rate)
    clean.decode_bits_with_status(frames[1], FrameStatus.clean())
    assert clean.last_disposition().concealed is False

    lost = Vocoder(rate)
    lost.decode_bits_with_status(frames[1], FrameStatus.lost())
    assert lost.last_disposition().concealed is True


def test_last_muted_tells_a_mute_from_a_repeat():
    rate = Rate.HALF_RATE_3600X2450
    frames = frames_for(rate)

    v = Vocoder(rate)
    assert v.last_muted() is None

    v.decode_bits_with_status(frames[1], FrameStatus.clean())
    assert v.last_muted() is False

    # A lost frame is repeated, not muted.
    v.decode_bits_with_status(frames[2], FrameStatus.lost())
    assert v.last_disposition().concealed is True
    assert v.last_muted() is False

    # A status that asks for a mute is reported as one.
    v.decode_bits_with_status(frames[3], FrameStatus(0, mute=True))
    assert v.last_muted() is True

    v.reset()
    assert v.last_muted() is None


def test_clean_status_matches_plain_decode():
    rate = Rate.HALF_RATE_3600X2450
    frames = frames_for(rate)
    a = Vocoder(rate).decode_bits(frames[1])
    b = Vocoder(rate).decode_bits_with_status(frames[1], FrameStatus.clean())
    assert np.array_equal(a, b)


# ── info vectors: the encryption seam ──────────────────────────────────


@pytest.mark.parametrize("rate", ALL_RATES)
def test_encode_info_returns_vectors(rate):
    v = Vocoder(rate)
    pcm = speech_like(1)
    info = v.encode_info(pcm)
    expected = 8 if "FULL" in repr(rate) else 4
    assert len(info) == expected
    assert all(isinstance(x, int) and x >= 0 for x in info)


@pytest.mark.parametrize("rate", ALL_RATES)
def test_info_round_trip_reconstructs_audio(rate):
    """encode_info -> decode_info skips the wire layer entirely, which is the
    path a caller with its own FEC and encryption takes."""
    tx, rx = Vocoder(rate), Vocoder(rate)
    pcm = speech_like(8)
    out = []
    for i in range(0, len(pcm), FRAME_SAMPLES):
        info = tx.encode_info(pcm[i : i + FRAME_SAMPLES])
        out.append(rx.decode_info(info, FrameStatus.clean()))
    audio = np.concatenate(out)
    assert audio.dtype == np.int16
    assert audio.size == len(pcm)
    assert np.abs(audio.astype(np.int32)).max() > 0


def test_decode_info_rejects_wrong_vector_count():
    v = Vocoder(Rate.HALF_RATE_3600X2450)
    with pytest.raises(ValueError):
        v.decode_info([1, 2, 3], FrameStatus.clean())


def test_decode_info_lost_conceals():
    rate = Rate.HALF_RATE_3600X2450
    tx, rx = Vocoder(rate), Vocoder(rate)
    pcm = speech_like(2)
    info = tx.encode_info(pcm[:FRAME_SAMPLES])
    rx.decode_info(info, FrameStatus.lost())
    assert rx.last_disposition().concealed is True


# ── flush_encode ───────────────────────────────────────────────────────


def test_flush_encode_drains_lookahead():
    v = Vocoder(Rate.HALF_RATE_3600X2450)
    pcm = speech_like(3)
    for i in range(0, len(pcm), FRAME_SAMPLES):
        v.encode_pcm(pcm[i : i + FRAME_SAMPLES])
    tail = v.flush_encode()
    assert all(len(f) == Rate.HALF_RATE_3600X2450.fec_frame_bytes for f in tail)


# ── fullrate toolkit ───────────────────────────────────────────────────


def test_fullrate_geometry():
    assert fullrate.INFO_WIDTHS == [12, 12, 12, 12, 11, 11, 11, 7]
    assert sum(fullrate.INFO_WIDTHS) == fullrate.INFO_BITS_TOTAL == 88
    assert len(fullrate.CODE_WIDTHS) == 8


def test_fec_to_info_bytes_matches_the_info_rate():
    """Stripping FEC from an 18-byte frame must give the same 11 bytes the
    info-only rate produces for the same audio."""
    pcm = speech_like(6)
    fec_frames = frames_for(Rate.FULL_RATE_7200X4400, 6)
    info_frames = frames_for(Rate.FULL_RATE_4400X4400, 6)
    assert len(fec_frames) == len(info_frames)
    for fec, info in zip(fec_frames, info_frames):
        stripped = fullrate.fec_to_info_bytes(fec)
        assert len(stripped) == 11
        assert stripped == info


def test_fullrate_encode_frame_produces_dibits():
    dibits = fullrate.encode_frame([1, 2, 3, 4, 5, 6, 7, 1])
    assert len(dibits) == 72
    assert all(d <= 3 for d in dibits)


def test_fec_to_info_bytes_rejects_wrong_length():
    with pytest.raises(ValueError):
        fullrate.fec_to_info_bytes(b"\x00" * 17)
