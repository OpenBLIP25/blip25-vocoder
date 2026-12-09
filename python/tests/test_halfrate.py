"""The channel-frame toolkit below the façade — the seam DMR and NXDN use."""

import numpy as np
import pytest

from blip25_vocoder import FRAME_SAMPLES, LiveEncoder, Rate, halfrate


@pytest.fixture(scope="module")
def frames():
    t = np.arange(8 * FRAME_SAMPLES)
    pcm = (9000 * np.sin(2 * np.pi * 440 * t / 8000)).astype(np.int16)
    enc = LiveEncoder(Rate.HALF_RATE_3600X2450)
    out = []
    for i in range(0, len(pcm), FRAME_SAMPLES):
        out += enc.push(pcm[i : i + FRAME_SAMPLES])
    return out + enc.flush()


def test_geometry_constants():
    assert halfrate.INFO_WIDTHS == [12, 12, 11, 14]
    assert sum(halfrate.INFO_WIDTHS) == halfrate.INFO_BITS_TOTAL == 49
    assert halfrate.PARAM_COUNT == 9
    assert len(halfrate.PARAM_WIDTHS) == halfrate.PARAM_COUNT
    assert halfrate.DIBITS_PER_FRAME == 36
    assert halfrate.SOFT_BITS == 72


def test_prioritize_round_trips(frames):
    b = halfrate.fields_from_fec(frames[0])
    assert len(b) == halfrate.PARAM_COUNT
    u = halfrate.prioritize(b)
    assert len(u) == 4
    assert halfrate.deprioritize(u) == b


def test_natural_pack_round_trips(frames):
    u = halfrate.prioritize(halfrate.fields_from_fec(frames[0]))
    packed = halfrate.pack_natural(u)
    assert isinstance(packed, bytes) and len(packed) == 7
    assert halfrate.unpack_natural(packed) == u


def test_fields_agree_across_wire_forms(frames):
    """The same frame read as 9-byte FEC and as 7-byte natural must yield the
    same nine voice-parameter fields."""
    b_fec = halfrate.fields_from_fec(frames[0])
    natural = halfrate.pack_natural(halfrate.prioritize(b_fec))
    assert halfrate.fields_from_natural(natural) == b_fec


def test_encode_frame_produces_dibits(frames):
    u = halfrate.prioritize(halfrate.fields_from_fec(frames[0]))
    dibits = halfrate.encode_frame(u)
    assert len(dibits) == halfrate.DIBITS_PER_FRAME
    assert all(d <= 3 for d in dibits), "dibits must be 0..3"


def test_encode_code_vectors_skips_interleave(frames):
    """The DMR/NXDN entry point returns the four code vectors themselves."""
    u = halfrate.prioritize(halfrate.fields_from_fec(frames[0]))
    c = halfrate.encode_code_vectors(u)
    assert len(c) == 4
    for width, vec in zip(halfrate.CODE_WIDTHS, c):
        assert vec < (1 << width), "code vector wider than its field"


def test_bad_lengths_raise(frames):
    with pytest.raises(ValueError):
        halfrate.fields_from_fec(b"\x00" * 8)
    with pytest.raises(ValueError):
        halfrate.fields_from_natural(b"\x00" * 6)
    with pytest.raises(ValueError):
        halfrate.unpack_natural(b"\x00" * 9)
