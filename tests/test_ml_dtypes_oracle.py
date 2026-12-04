"""The narrow float formats agree with ml_dtypes, an independent implementation.

ml_dtypes decodes each pattern and rounds each decimal back to a pattern, so
the decoders and the shortest digits are checked against a reader that this
project did not write.
"""

import ml_dtypes
import numpy as np
import pytest

from tboardfs.float_text import BFLOAT16, shortest
from tboardfs.minifloat import MINIFLOATS

_FORMATS = {
    **{dtype: fmt.name for dtype, fmt in MINIFLOATS.items()},
    BFLOAT16: "bfloat16",
}


def _patterns(dtype: int) -> np.ndarray:
    """Return every pattern of a format as ml_dtypes values."""
    kind = np.dtype(getattr(ml_dtypes, _FORMATS[dtype]))
    if dtype == BFLOAT16:
        return np.arange(1 << 16, dtype=np.uint16).view(kind)
    return np.arange(MINIFLOATS[dtype].mask + 1, dtype=np.uint8).view(kind)


def _bits(values: np.ndarray) -> np.ndarray:
    return values.view(f"u{values.dtype.itemsize}")


def _finite(dtype: int) -> np.ndarray:
    values = _patterns(dtype)
    return values[np.isfinite(values.astype(np.float32))]


def _text(dtype: int) -> list[str]:
    widened = _finite(dtype).astype(np.float32)
    return [repr(v) for v in shortest(widened, narrow=dtype).tolist()]


def _digits(text: str) -> int:
    mantissa = text.lstrip("-").split("e")[0].split("E")[0]
    return len(mantissa.replace(".", "").strip("0")) or 1


@pytest.mark.parametrize("dtype", sorted(MINIFLOATS))
def test_every_pattern_decodes_as_ml_dtypes_does(dtype: int) -> None:
    expected = _patterns(dtype).astype(np.float32)
    table = MINIFLOATS[dtype].table()[: expected.size]

    nan = np.isnan(expected)
    assert np.array_equal(np.isnan(table), nan)
    assert np.array_equal(np.signbit(table[nan]), np.signbit(expected[nan]))
    assert np.array_equal(_bits(table[~nan]), _bits(expected[~nan]))


@pytest.mark.parametrize("dtype", sorted(_FORMATS))
@pytest.mark.parametrize("reader", [np.float32, np.float64])
def test_ml_dtypes_reads_every_shortest_decimal_back(
    dtype: int, reader: type[np.floating]
) -> None:
    finite = _finite(dtype)
    text = _text(dtype)

    back = np.array(text).astype(reader).astype(finite.dtype)

    wrong = [
        (str(value), decimal)
        for value, decimal, ok in zip(
            finite, text, _bits(back) == _bits(finite), strict=True
        )
        if not ok
    ]
    assert wrong == []


@pytest.mark.parametrize("dtype", sorted(_FORMATS))
def test_no_ml_dtypes_text_that_reads_back_is_shorter(dtype: int) -> None:
    finite = _finite(dtype)
    theirs = [str(value) for value in finite]
    back = np.array(theirs).astype(np.float64).astype(finite.dtype)

    longer = [
        (mine, other)
        for mine, other in zip(_text(dtype), theirs, strict=True)
        if _digits(mine) > _digits(other)
    ]
    assert np.array_equal(_bits(back), _bits(finite))
    assert longer == []
