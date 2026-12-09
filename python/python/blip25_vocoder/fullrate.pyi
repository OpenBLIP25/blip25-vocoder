"""Type stubs for the full-rate channel-frame toolkit."""

from typing import List, Sequence

INFO_WIDTHS: List[int]
CODE_WIDTHS: List[int]
INFO_BITS_TOTAL: int

def encode_frame(info: Sequence[int]) -> bytes:
    """Eight info vectors -> 72 on-air dibits."""
    ...

def fec_to_info_bytes(frame: bytes) -> bytes:
    """Strip FEC from an 18-byte on-air frame -> the 11-byte info payload."""
    ...
