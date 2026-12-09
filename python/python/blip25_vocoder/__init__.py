"""Python bindings for blip25-vocoder — the P25 voice codec.

Full rate (Phase 1 FDMA) and half rate (Phase 2 TDMA) encode and decode,
four wire formats, soft-decision FEC, and rate conversion. PCM crosses the
boundary as 1-D ``numpy.int16``; wire frames cross as ``bytes``.

    >>> import numpy as np
    >>> from blip25_vocoder import Rate, Vocoder
    >>> tx = Vocoder(Rate.FULL_RATE_7200X4400)
    >>> frame = tx.encode_pcm(np.zeros(160, dtype=np.int16))
    >>> len(frame)
    18
"""

from . import fullrate
from . import halfrate
from ._blip25_vocoder import (
    FRAME_SAMPLES,
    Disposition,
    EnhancementMode,
    FrameStatus,
    LiveDecoder,
    LiveEncoder,
    Rate,
    Transcoder,
    Vocoder,
    __version__,
)

__all__ = [
    "FRAME_SAMPLES",
    "Disposition",
    "EnhancementMode",
    "FrameStatus",
    "LiveDecoder",
    "LiveEncoder",
    "Rate",
    "Transcoder",
    "Vocoder",
    "__version__",
    "fullrate",
    "halfrate",
]
