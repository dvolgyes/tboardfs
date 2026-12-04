"""Shortest decimals of floats, with no more digits than their own type holds."""

import math

import numpy as np

from tboardfs.decimals import near
from tboardfs.minifloat import MINIFLOATS, Minifloat

FLOAT, BFLOAT16, HALF = 1, 14, 19
NARROW = frozenset({BFLOAT16, *MINIFLOATS})
WIDENED = frozenset({FLOAT, HALF, *NARROW})
_BFLOAT16_DIGITS = 4


def shortest(values: np.ndarray, *, narrow: int | None = None) -> np.ndarray:
    """Return float64 values that print as the shortest digits of their own type.

    A narrow float widened to float64 prints float64 digits, such as
    0.10000000149011612 for float32 0.1. Each returned value is the float64
    nearest to the shortest decimal that reads back as the same value in the
    source type, so the float64 text of the value is that decimal. Complex64
    becomes complex128 in the same way. Narrow is the TensorProto dtype of a
    bfloat16 or MINIFLOATS format whose values come as the float32 values
    they encode. Other arrays, such as float64, integers or empty arrays,
    are returned as they are.
    """
    if (
        not values.size
        or values.dtype.kind not in "fc"
        or values.dtype in (np.float64, np.complex128)
    ):
        return values
    flat = np.ascontiguousarray(values).reshape(-1)
    if values.dtype == np.complex64:
        pairs = shortest(flat.view(np.float32))
        return pairs.view(np.complex128).reshape(values.shape)
    if (minifloat := Minifloat.of(narrow)) is not None:
        return minifloat.shortest(flat).reshape(values.shape)
    width = np.dtype(f"<u{values.dtype.itemsize}")
    patterns, inverse = np.unique(flat.view(width), return_inverse=True)
    if narrow == BFLOAT16:
        table = np.array([_bfloat16(int(bits)) for bits in patterns >> 16])
    else:
        table = patterns.view(values.dtype).astype(str).astype(np.float64)
    return table[inverse].reshape(values.shape)


def _bfloat16(bits: int) -> float:
    """Return the shortest decimal that rounds back to a bfloat16 pattern.

    Of the shortest decimals in the rounding interval, the one nearest to the
    value wins. A decimal reads back through float32, as bfloat16 readers do.
    """
    value = float(np.uint32(bits << 16).view(np.float32))
    if not math.isfinite(value) or value == 0:
        return value
    for digits in range(1, _BFLOAT16_DIGITS + 1):
        exact = [c for c in near(value, digits) if _bfloat16_bits(c) == bits]
        if exact:
            return min(exact, key=lambda c: abs(c - value))
    raise AssertionError(f"bfloat16 {bits:#06x} needs more than 4 digits")


def _bfloat16_bits(value: float) -> int:
    """Return the bfloat16 pattern that a float rounds to through float32."""
    with np.errstate(over="ignore"):
        single = int(np.float32(value).view(np.uint32))
    return (single + 0x7FFF + ((single >> 16) & 1)) >> 16
