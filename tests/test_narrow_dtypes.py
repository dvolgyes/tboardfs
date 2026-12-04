"""Float8, float4 and 2- or 4-bit integer tensors decode in both encodings.

TensorFlow stores a float8 or float4 value in one byte, in tensor_content or
in float8_val, and a 2- or 4-bit integer in one int_val item or one byte of
tensor_content. The Rust backend has tests with the same inputs and
expectations.
"""

import json
import math
import re
from pathlib import Path

import google_crc32c
import numpy as np
import pytest
from test_number_text import _read, _tensor_files
from test_tensor_dtypes import INT_VAL, _content, _log, _npy, _packed, _varints

from tboardfs.float_text import shortest
from tboardfs.minifloat import MINIFLOATS

FLOAT8_VAL = 18
FLOATS = {
    24: [(0x00, 0.0), (0x01, 2**-16), (0x3C, 1.0), (0x7B, 57344.0), (0x7C, math.inf),
         (0x7D, math.nan), (0xFC, -math.inf), (0x80, -0.0), (0xBC, -1.0)],
    25: [(0x01, 2**-9), (0x08, 2**-6), (0x38, 1.0), (0x7E, 448.0), (0x7F, math.nan),
         (0xFF, -math.nan), (0x80, -0.0), (0xFE, -448.0)],
    26: [(0x01, 2**-10), (0x40, 1.0), (0x7F, 240.0), (0x80, -math.nan), (0xC0, -1.0)],
    27: [(0x01, 2**-13), (0x58, 1.0), (0x7F, 30.0), (0x80, -math.nan)],
    28: [(0x01, 2**-17), (0x40, 1.0), (0x7F, 57344.0), (0x80, -math.nan)],
    33: [(0x0, 0.0), (0x1, 0.5), (0x2, 1.0), (0x3, 1.5), (0x4, 2.0), (0x5, 3.0),
         (0x6, 4.0), (0x7, 6.0), (0x8, -0.0), (0xF, -6.0), (0xF3, 1.5)],
    34: [(0x00, 2**-127), (0x7F, 1.0), (0x80, 2.0), (0xFE, 2**127), (0xFF, math.nan)],
}  # fmt: skip
INTS = {
    29: ("int4", "i1", [-8, -1, 0, 7]),
    30: ("uint4", "u1", [0, 1, 15]),
    31: ("int2", "i1", [-2, -1, 0, 1]),
    32: ("uint2", "u1", [0, 1, 3]),
}
WIDE = {29: [0xF8, 0x0F, 0x70, 0x07], 30: [0xF0, 0x01, 0xFF], 31: [0xFE, 0x03, 0xFC, 0x01], 32: [0xFC, 0x01, 0x03]}  # fmt: skip
OUTSIDE = {29: [-9, 8], 30: [-1, 16], 31: [-3, 2], 32: [-1, 4]}


def _same(actual: list[float], expected: list[float]) -> bool:
    return np.array_equal(
        np.array(actual, "<f4").view("<u4"), np.array(expected, "<f4").view("<u4")
    )


@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("encoding", ["content", "float8_val"])
def test_a_narrow_float_decodes_to_float32(
    tmp_path: Path, dtype: int, encoding: str
) -> None:
    patterns, values = zip(*FLOATS[dtype], strict=True)
    raw = bytes(patterns)
    wire = _content(np.frombuffer(raw, "u1")) if encoding == "content" else b""
    if encoding == "float8_val":
        wire = _packed(FLOAT8_VAL, raw)

    data = _npy(_log(tmp_path, dtype, [len(raw)], wire))

    assert data.dtype == np.dtype("<f4")
    assert _same(data.tolist(), list(values))


def test_one_float8_val_byte_fills_the_shape(tmp_path: Path) -> None:
    data = _npy(_log(tmp_path, 25, [3], _packed(FLOAT8_VAL, b"\x38")))

    assert data.tolist() == [1.0, 1.0, 1.0]


@pytest.mark.parametrize("dtype", INTS)
def test_a_low_bit_integer_decodes_from_int_val(tmp_path: Path, dtype: int) -> None:
    name, storage, values = INTS[dtype]
    fs = _log(tmp_path, dtype, [len(values)], _packed(INT_VAL, _varints(values)))

    data = _npy(fs)
    document = json.loads(fs.read("/tensors/t/000003.json", 1 << 20, 0))

    assert data.dtype == np.dtype(storage)
    assert data.tolist() == values
    assert document == {"shape": [len(values)], "dtype": name, "values": values}


@pytest.mark.parametrize("dtype", INTS)
def test_a_low_bit_integer_keeps_the_low_bits_of_each_content_byte(
    tmp_path: Path, dtype: int
) -> None:
    _, storage, values = INTS[dtype]
    raw = np.array(WIDE[dtype], "u1")

    data = _npy(_log(tmp_path, dtype, [raw.size], _content(raw)))

    assert data.dtype == np.dtype(storage)
    assert data.tolist() == values


@pytest.mark.parametrize("dtype", INTS)
@pytest.mark.parametrize("side", [0, 1])
def test_a_low_bit_integer_outside_its_range_is_left_out(
    tmp_path: Path, dtype: int, side: int
) -> None:
    fs = _log(tmp_path, dtype, [], _packed(INT_VAL, _varints([OUTSIDE[dtype][side]])))

    with pytest.raises(OSError):
        fs.getattr("/tensors/t/000003.npy")


def _digits(text: str) -> int:
    mantissa = text.lstrip("-").split("e")[0]
    return len(mantissa.replace(".", "").strip("0")) or 1


def _reads_back(text: list[str], dtype: int, reader: str) -> list[float]:
    """Return the value a reader rounds each decimal to, ties to the even pattern.

    The reader parses the decimal as float32 or float64 and then rounds to
    the nearest format value. Past an open end of the format, one more gap
    away, lies an overflow value that reads back as NaN.
    """
    fmt = MINIFLOATS[dtype]
    pairs = [(fmt.value(p), p) for p in range((fmt.mask >> fmt.signed) + 1)]
    pairs = [(value, p) for value, p in pairs if math.isfinite(value)]
    pairs.append((2 * pairs[-1][0] - pairs[-2][0], pairs[-1][1] + 1))
    if pairs[0][0] > 0:
        pairs.insert(0, (2 * pairs[0][0] - pairs[1][0], pairs[0][1] - 1))
    magnitudes = np.array([value for value, _ in pairs])
    patterns = np.array([p for _, p in pairs])
    real = np.ones(len(pairs), bool)
    real[[0, -1]] = [pairs[0][0] == 0, False]
    parsed = np.array(text).astype(reader).astype(np.float64)
    distance = np.abs(np.abs(parsed)[:, None] - magnitudes[None, :])
    ties = distance == distance.min(axis=1, keepdims=True)
    even = ties & (patterns % 2 == 0)[None, :]
    pick = np.where(even.any(axis=1), even.argmax(axis=1), ties.argmax(axis=1))
    values = np.where(real[pick], magnitudes[pick], np.nan)
    return np.copysign(values, parsed).tolist()


def _text(dtype: int) -> tuple[list[float], list[str]]:
    table = MINIFLOATS[dtype].table()
    finite = table[np.isfinite(table)]
    return finite.tolist(), [repr(v) for v in shortest(finite, narrow=dtype).tolist()]


@pytest.mark.parametrize("dtype", FLOATS)
def test_json_names_a_narrow_float_and_spells_out_specials(
    tmp_path: Path, dtype: int
) -> None:
    patterns, values = zip(*FLOATS[dtype], strict=True)
    fs = _log(tmp_path, dtype, [len(patterns)], _content(np.array(patterns, "u1")))

    document = json.loads(fs.read("/tensors/t/000003.json", 1 << 20, 0))

    assert document["dtype"] == MINIFLOATS[dtype].name
    spelled = {math.inf: "Infinity", -math.inf: "-Infinity"}
    for value, text in zip(values, document["values"], strict=True):
        if math.isfinite(value):
            assert _same(_reads_back([repr(text)], dtype, "<f8"), [value])
        else:
            assert text == ("NaN" if math.isnan(value) else spelled[value])


MOST = {24: 2, 25: 3, 26: 3, 27: 2, 28: 2, 33: 2, 34: 1}


@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("reader", ["<f4", "<f8"])
def test_every_narrow_pattern_reads_back_from_its_shortest_digits(
    dtype: int, reader: str
) -> None:
    values, text = _text(dtype)

    back = _reads_back(text, dtype, reader)

    wrong = [
        (v, t)
        for v, t, b in zip(values, text, back, strict=True)
        if not _same([b], [v])
    ]
    assert wrong == []
    assert max(map(_digits, text)) == MOST[dtype]


def _decade(value: float) -> int:
    return math.floor(math.log10(abs(value)))


@pytest.mark.parametrize("dtype", FLOATS)
def test_no_shorter_decimal_reads_back_as_a_narrow_float(dtype: int) -> None:
    for value, best in zip(*_text(dtype), strict=True):
        if value == 0:
            continue
        shorter = [
            f"{whole}e{exponent}"
            for exponent in range(_decade(value) - 10, _decade(value) + 2)
            for whole in {
                math.floor(abs(value) / 10.0**exponent),
                math.ceil(abs(value) / 10.0**exponent),
            }
            if 0 < whole < 10 ** (_digits(best) - 1)
        ]
        if shorter:
            assert abs(value) not in _reads_back(shorter, dtype, "<f8"), best


CRC = {
    24: 23_553_041,
    25: 2_256_782_462,
    26: 1_606_531_406,
    27: 3_025_749_591,
    28: 1_972_262_217,
    33: 4_268_453_081,
    34: 3_066_668_651,
}


@pytest.mark.parametrize("dtype", FLOATS)
def test_every_narrow_pattern_has_the_same_json_in_both_backends(
    tmp_path: Path, dtype: int
) -> None:
    fs = _log(tmp_path, dtype, [256], _content(np.arange(256, dtype="u1")))

    document = fs.read("/tensors/t/000003.json", 1 << 20, 0).decode()

    values = re.sub(r"[\s\[\]]", "", document.split('"values":')[1]).rstrip("}")
    assert google_crc32c.value(values.encode()) == CRC[dtype]


def test_a_narrow_float_scalar_is_served(tmp_path: Path) -> None:
    fs = _tensor_files(tmp_path, 25, np.array(0x3A, "u1"), "scalars")

    rows = json.loads(_read(fs, "/scalars/many.json"))

    assert rows[-1]["value"] == 1.25


def test_a_narrow_float_histogram_is_served(tmp_path: Path) -> None:
    raw = np.array([[0x30, 0x38, 0x40]], "u1")
    fs = _tensor_files(tmp_path, 25, raw, "histograms")

    (bucket,) = json.loads(_read(fs, "/histograms/many/000001.json"))

    assert (bucket["bucket_left"], bucket["bucket_right"], bucket["count"]) == (
        0.5,
        1.0,
        2.0,
    )
