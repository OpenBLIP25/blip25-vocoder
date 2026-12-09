"""Half-rate channel-frame toolkit — the bit-field layer below the façade.

The four info vectors ``û₀..û₃``, the FEC code vectors ``c₀..c₃``, the nine
deprioritized voice-parameter fields ``b̂₀..b̂₈``, and the natural / AMBE_d
no-FEC byte order.

Use this when your carrier is not P25. DMR Tier II/III and NXDN carry the same
49→72-bit codec frame and differ only in the interleave above it, so they enter
here — supply your own de-interleave and call
:func:`encode_code_vectors`.

    from blip25_vocoder import halfrate
    b = halfrate.fields_from_fec(frame9)        # 9-byte on-air frame
    b = halfrate.fields_from_natural(frame7)    # 7-byte natural / AMBE_d
"""

from ._blip25_vocoder.halfrate import (
    CODE_WIDTHS,
    DIBITS_PER_FRAME,
    INFO_BITS_TOTAL,
    INFO_WIDTHS,
    PARAM_COUNT,
    PARAM_WIDTHS,
    SOFT_BITS,
    VECTOR_WIDTHS,
    deprioritize,
    encode_code_vectors,
    encode_frame,
    fields_from_fec,
    fields_from_natural,
    pack_natural,
    prioritize,
    unpack_natural,
)

__all__ = [
    "CODE_WIDTHS",
    "DIBITS_PER_FRAME",
    "INFO_BITS_TOTAL",
    "INFO_WIDTHS",
    "PARAM_COUNT",
    "PARAM_WIDTHS",
    "SOFT_BITS",
    "VECTOR_WIDTHS",
    "deprioritize",
    "encode_code_vectors",
    "encode_frame",
    "fields_from_fec",
    "fields_from_natural",
    "pack_natural",
    "prioritize",
    "unpack_natural",
]
