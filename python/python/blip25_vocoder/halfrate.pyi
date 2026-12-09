"""Type stubs for the half-rate channel-frame toolkit."""

from typing import List, Sequence

INFO_WIDTHS: List[int]
CODE_WIDTHS: List[int]
INFO_BITS_TOTAL: int
DIBITS_PER_FRAME: int
SOFT_BITS: int
PARAM_COUNT: int
PARAM_WIDTHS: List[int]
VECTOR_WIDTHS: List[int]

def fields_from_fec(bytes_: bytes) -> List[int]:
    """Nine voice-parameter fields from a 9-byte on-air frame."""
    ...

def fields_from_natural(bytes_: bytes) -> List[int]:
    """Nine voice-parameter fields from a 7-byte natural / AMBE_d frame."""
    ...

def pack_natural(info: Sequence[int]) -> bytes:
    """Four info vectors -> 7 bytes, natural / AMBE_d order."""
    ...

def unpack_natural(bytes_: bytes) -> List[int]:
    """7 natural / AMBE_d bytes -> four info vectors."""
    ...

def prioritize(b: Sequence[int]) -> List[int]:
    """Nine voice-parameter fields -> four info vectors."""
    ...

def deprioritize(u: Sequence[int]) -> List[int]:
    """Four info vectors -> nine voice-parameter fields."""
    ...

def encode_frame(info: Sequence[int]) -> bytes:
    """Four info vectors -> 36 on-air dibits."""
    ...

def encode_code_vectors(info: Sequence[int]) -> List[int]:
    """Four info vectors -> four code vectors, skipping the P25 interleave.
    The entry point a DMR or NXDN consumer uses."""
    ...
