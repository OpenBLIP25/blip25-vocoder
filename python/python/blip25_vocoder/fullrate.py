"""Full-rate channel-frame toolkit — the peer of :mod:`blip25_vocoder.halfrate`.

The eight info vectors ``b̂₀..b̂₇`` and the 72 on-air dibits of a P25 Phase 1
frame, plus the FEC strip that yields the 11-byte info-only payload P25
encryption operates on.

    from blip25_vocoder import fullrate
    payload11 = fullrate.fec_to_info_bytes(frame18)
"""

from ._blip25_vocoder.fullrate import (
    CODE_WIDTHS,
    INFO_BITS_TOTAL,
    INFO_WIDTHS,
    encode_frame,
    fec_to_info_bytes,
)

__all__ = [
    "CODE_WIDTHS",
    "INFO_BITS_TOTAL",
    "INFO_WIDTHS",
    "encode_frame",
    "fec_to_info_bytes",
]
