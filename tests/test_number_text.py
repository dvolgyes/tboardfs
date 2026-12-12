"""Every tensor type round-trips, and text has no more digits than its type holds.

A float prints as the shortest decimal that reads back to the same value in
its own type: float16, bfloat16, float32 or float64.
The Rust backend has tests with the same inputs and expectations.
"""

import io
import re
from pathlib import Path

import google_crc32c
import numpy as np
import pytest
from test_corrupt_records import _frame, _mount
from test_event_size_limits import _tensor

from tboardfs import TensorBoardFS
from tboardfs.float_text import shortest
from tboardfs.proto import compat_pb2

NUMBER = re.compile(r'(?<![\w"])-?\d[\d.e+-]*')
TOKEN = re.compile(rf'"[^"]*"|{NUMBER.pattern}|true|false')
DT_BFLOAT16, DT_HALF = 14, 19
DT_FLOAT8_E4M3FN = 25
F16 = [0xFBFF, 0xAE66, 0x0001, 0x0400, 0x3555, 0x7BFF]
BF16 = [0xFF7F, 0xBDCD, 0x0001, 0x0080, 0x3EAB, 0x7F7F]
F32 = [-3.4028235e38, -0.1, 1e-45, 1.1754944e-38, 1 / 3, 3.4028235e38]
F64 = [-1.7976931348623157e308, -0.1, 5e-324, 2.2250738585072014e-308, 1 / 3, 1e308]
TYPES = {
    "float32": (1, np.array(F32, "<f4"), "float32", F32),
    "float64": (2, np.array(F64, "<f8"), "float64", F64),
    "int32": (3, np.array([-(2**31), 2**31 - 1], "<i4"), "int32", None),
    "uint8": (4, np.array([0, 255], "u1"), "uint8", None),
    "int16": (5, np.array([-(2**15), 2**15 - 1], "<i2"), "int16", None),
    "int8": (6, np.array([-128, 127], "i1"), "int8", None),
    "complex64": (8, np.array([0.1 - 0.1j], "<c8"), "complex64", None),
    "int64": (9, np.array([-(2**63), 2**63 - 1], "<i8"), "int64", None),
    "bool": (10, np.array([False, True]), "bool", None),
    "qint8": (11, np.array([-128, 127], "i1"), "int8", None),
    "quint8": (12, np.array([0, 255], "u1"), "uint8", None),
    "qint32": (13, np.array([-(2**31), 2**31 - 1], "<i4"), "int32", None),
    "bfloat16": (DT_BFLOAT16, np.array(BF16, "<u2"), "bfloat16", None),
    "qint16": (15, np.array([-(2**15), 2**15 - 1], "<i2"), "int16", None),
    "quint16": (16, np.array([0, 2**16 - 1], "<u2"), "uint16", None),
    "uint16": (17, np.array([0, 2**16 - 1], "<u2"), "uint16", None),
    "complex128": (18, np.array([0.1 - 0.1j], "<c16"), "complex128", None),
    "float16": (DT_HALF, np.array(F16, "<u2").view("<f2"), "float16", None),
    "uint32": (22, np.array([0, 2**32 - 1], "<u4"), "uint32", None),
    "uint64": (23, np.array([0, 2**64 - 1], "<u8"), "uint64", None),
}
DIGITS = {
    "float32": ["-3.4028235e38", "-0.1", "1e-45", "1.1754944e-38", "0.33333334"],
    "float64": ["-1.7976931348623157e308", "-0.1", "5e-324"],
    "float16": ["-65500.0", "-0.1", "6e-8", "0.00006104", "0.3333", "65500.0"],
    "bfloat16": ["-3.39e38", "-0.1", "9e-41", "1.18e-38", "0.334", "3.39e38"],
    "complex64": ["0.1", "-0.1"],
    "complex128": ["0.1", "-0.1"],
    "bool": ["false", "true"],
    "uint64": ["0", "18446744073709551615"],
    "int64": ["-9223372036854775808", "9223372036854775807"],
}


def _read(fs: TensorBoardFS, path: str) -> bytes:
    return fs.read(path, fs.getattr(path)["st_size"], 0)


def _tensor_files(
    tmp_path: Path, dtype: int, values: np.ndarray, plugin: str = "tensors"
) -> TensorBoardFS:
    event, tensor = _tensor(plugin, dtype, list(values.shape))
    tensor.tensor_content = values.tobytes()
    return _mount(tmp_path, _frame(event.SerializeToString()))


def _values(document: bytes) -> list[str]:
    return TOKEN.findall(document.decode().split('"values":')[1])


@pytest.mark.parametrize("name", TYPES)
def test_every_type_round_trips_through_npy(tmp_path: Path, name: str) -> None:
    dtype, values, _, _ = TYPES[name]
    fs = _tensor_files(tmp_path, dtype, values)

    data = np.load(io.BytesIO(_read(fs, "/tensors/many/000001.npy")))

    if dtype == DT_BFLOAT16:
        values = (values.astype("<u4") << 16).view("<f4")
    assert data.dtype == values.dtype
    assert data.tobytes() == values.tobytes()


@pytest.mark.parametrize("name", TYPES)
def test_json_names_the_type_and_has_its_digits(tmp_path: Path, name: str) -> None:
    dtype, values, label, _ = TYPES[name]
    fs = _tensor_files(tmp_path, dtype, values)

    document = _read(fs, "/tensors/many/000001.json")

    assert f'"dtype": "{label}"'.encode() in document
    tokens = _values(document)
    expected = DIGITS.get(name, [str(value) for value in values.tolist()])
    assert tokens[: len(expected)] == expected


@pytest.mark.parametrize(("dtype", "bits"), [(DT_HALF, F16), (DT_BFLOAT16, BF16)])
def test_half_val_matches_tensor_content(
    tmp_path: Path, dtype: int, bits: list[int]
) -> None:
    (tmp_path / "content").mkdir()
    content = _tensor_files(tmp_path / "content", dtype, np.array(bits, "<u2"))
    event, tensor = _tensor("tensors", dtype, [len(bits)])
    tensor.half_val.extend(bits)
    (tmp_path / "half").mkdir()
    half = _mount(tmp_path / "half", _frame(event.SerializeToString()))

    for path in ("/tensors/many/000001.npy", "/tensors/many/000001.json"):
        assert _read(half, path) == _read(content, path)


@pytest.mark.parametrize(
    ("dtype", "bits"),
    [
        (1, np.array([np.nan, np.inf, -np.inf], "<f4")),
        (2, np.array([np.nan, np.inf, -np.inf], "<f8")),
        (DT_HALF, np.array([0x7E00, 0x7C00, 0xFC00], "<u2")),
        (DT_BFLOAT16, np.array([0x7FC0, 0x7F80, 0xFF80], "<u2")),
    ],
)
def test_special_floats_are_spelled_out(
    tmp_path: Path, dtype: int, bits: np.ndarray
) -> None:
    fs = _tensor_files(tmp_path, dtype, bits)

    document = _read(fs, "/tensors/many/000001.json")

    assert _values(document) == ['"NaN"', '"Infinity"', '"-Infinity"']


F16_CRC = 3_817_714_550
BF16_CRC = 3_826_807_644
F32_CRC = 720_084_714
PATTERNS = np.arange(1 << 16, dtype="<u4")
EVERY = {
    "float16": (DT_HALF, PATTERNS.astype("<u2").view("<f2"), 5, F16_CRC),
    "bfloat16": (DT_BFLOAT16, (PATTERNS << 16).view("<f4"), 4, BF16_CRC),
    "float32": (1, (PATTERNS * 65_537).view("<f4"), 9, F32_CRC),
}


def _digits(value: float) -> int:
    mantissa = repr(value).split("e")[0]
    return len(mantissa.lstrip("-").replace(".", "").strip("0")) or 1


@pytest.mark.parametrize("name", EVERY)
def test_every_pattern_reads_back_from_its_shortest_digits(name: str) -> None:
    _, values, most, _ = EVERY[name]
    finite = values[np.isfinite(values)]

    text = shortest(finite, narrow=DT_BFLOAT16 if name == "bfloat16" else None)

    if name == "bfloat16":
        single = text.astype(np.float32).view("<u4")
        back = (single + 0x7FFF + ((single >> 16) & 1)) >> 16 << 16
        assert back.tobytes() == finite.tobytes()
    else:
        assert text.astype(finite.dtype).tobytes() == finite.tobytes()
    assert max(map(_digits, text.tolist())) == most


@pytest.mark.parametrize("name", EVERY)
def test_every_pattern_has_the_same_json_in_both_backends(
    tmp_path: Path, name: str
) -> None:
    dtype, values, _, crc = EVERY[name]
    stored = PATTERNS.astype("<u2") if name == "bfloat16" else values
    fs = _tensor_files(tmp_path, dtype, stored)

    document = _read(fs, "/tensors/many/000001.json").decode()

    values = re.sub(r"[\s\[\]]", "", document.split('"values":')[1]).rstrip("}")
    assert google_crc32c.value(values.encode()) == crc


SCALARS = {
    "simple_value": (None, None),
    "float32": (1, np.array([0.1], "<f4")),
    "float64": (2, np.array([0.1], "<f8")),
    "float16": (DT_HALF, np.array([0x2E66], "<u2")),
    "bfloat16": (DT_BFLOAT16, np.array([0x3DCD], "<u2")),
    "float8_e4m3fn": (DT_FLOAT8_E4M3FN, np.array([0x1D], "u1")),
}


@pytest.mark.parametrize("fmt", ["tsv", "json"])
@pytest.mark.parametrize("name", SCALARS)
def test_a_scalar_has_the_digits_of_its_type(
    tmp_path: Path, name: str, fmt: str
) -> None:
    dtype, values = SCALARS[name]
    if dtype is None:
        event = compat_pb2.Event(step=1, wall_time=1.0)
        event.summary.value.add(tag="many", simple_value=0.1)
        fs = _mount(tmp_path, _frame(event.SerializeToString()))
    else:
        fs = _tensor_files(tmp_path, dtype, values.reshape(()), "scalars")

    text = _read(fs, f"/scalars/many.{fmt}").decode()

    assert TOKEN.findall(text)[-1] == "0.1"


@pytest.mark.parametrize("fmt", ["tsv", "json"])
@pytest.mark.parametrize("dtype", [None, 1])
@pytest.mark.parametrize(
    ("value", "expected"), [(-8e-6, "-8e-6"), (9.007199e15, "9007199000000000.0")]
)
def test_a_float32_scalar_has_the_float64_layout(
    tmp_path: Path, value: float, expected: str, dtype: int | None, fmt: str
) -> None:
    """Both backends write a float32 with the float64 layout of its digits."""
    if dtype is None:
        event = compat_pb2.Event(step=1, wall_time=1.0)
        event.summary.value.add(tag="many", simple_value=value)
        fs = _mount(tmp_path, _frame(event.SerializeToString()))
    else:
        fs = _tensor_files(tmp_path, dtype, np.array(value, "<f4"), "scalars")

    text = _read(fs, f"/scalars/many.{fmt}").decode()

    assert TOKEN.findall(text)[-1] == expected


@pytest.mark.parametrize(
    ("dtype", "data", "text"),
    [
        (1, np.array(0.1, "<f4"), ["0.1", "-3.0"]),
        (2, np.array(0.1, "<f8"), ["0.1", "-3.0"]),
    ],
)
def test_an_int8_shard_takes_the_float_type_of_another_shard(
    tmp_path: Path, dtype: int, data: np.ndarray, text: list[str]
) -> None:
    for step, (kind, raw) in enumerate([(dtype, data), (6, np.array(-3, "i1"))]):
        event, tensor = _tensor("scalars", kind, [])
        event.step = event.wall_time = step + 1
        tensor.tensor_content = raw.tobytes()
        name = f"events.out.tfevents.{step + 1}.host"
        (tmp_path / name).write_bytes(_frame(event.SerializeToString()))
    fs = TensorBoardFS(tmp_path, refresh_age_seconds=0, source_check_seconds=0)

    rows = _read(fs, "/scalars/many.json").decode()

    values = re.findall(r'"value": ([^,\n]+)', rows)
    assert values == text


@pytest.mark.parametrize(
    ("narrow", "other", "dtype"),
    [
        ((DT_BFLOAT16, np.array(0x3DCD, "<u2")), (1, np.array(0.2, "<f4")), "f4"),
        ((DT_FLOAT8_E4M3FN, np.array(0x1D, "u1")), (2, np.array(0.2, "<f8")), "f8"),
    ],
)
@pytest.mark.parametrize("files", [1, 2])
def test_a_narrow_scalar_keeps_its_digits_beside_another_type(
    tmp_path: Path,
    narrow: tuple[int, np.ndarray],
    other: tuple[int, np.ndarray],
    dtype: str,
    files: int,
) -> None:
    frames = []
    for step, (kind, raw) in enumerate([narrow, other]):
        event, tensor = _tensor("scalars", kind, [])
        event.step = event.wall_time = step + 1
        tensor.tensor_content = raw.tobytes()
        frames.append(_frame(event.SerializeToString()))
    groups = [b"".join(frames)] if files == 1 else frames
    for index, data in enumerate(groups):
        (tmp_path / f"events.out.tfevents.{index + 1}.host").write_bytes(data)
    fs = TensorBoardFS(
        tmp_path,
        refresh_age_seconds=0,
        source_check_seconds=0,
        scalar_formats="json,tsv,npz",
    )

    rows = _read(fs, "/scalars/many.json").decode()
    tsv = _read(fs, "/scalars/many.tsv").decode()
    archive = np.load(io.BytesIO(_read(fs, "/scalars/many.npz")))

    assert re.findall(r'"value": ([^,\n]+)', rows) == ["0.1", "0.2"]
    assert [line.rsplit("\t", 1)[1] for line in tsv.splitlines()[1:]] == ["0.1", "0.2"]
    exact = 0.10009765625 if narrow[0] == DT_BFLOAT16 else 0.1015625
    assert archive.files == ["epoch", "step", "wall_time", "relative_time", "value"]
    assert archive["value"].tolist() == np.array([exact, 0.2], dtype).tolist()


@pytest.mark.parametrize(
    ("dtype", "values"),
    [
        (1, np.full((6, 1), 0.1, "<f4")),
        (DT_HALF, np.full((6, 1), 0x2E66, "<u2")),
        (DT_BFLOAT16, np.full((6, 1), 0x3DCD, "<u2")),
        (DT_FLOAT8_E4M3FN, np.full((6, 1), 0x1D, "u1")),
    ],
)
@pytest.mark.parametrize("fmt", ["tsv", "json"])
def test_a_pr_curve_has_the_digits_of_its_type(
    tmp_path: Path, dtype: int, values: np.ndarray, fmt: str
) -> None:
    fs = _tensor_files(tmp_path, dtype, values, "pr_curves")

    text = _read(fs, f"/pr_curves/many/000001.{fmt}").decode()

    numbers = set(NUMBER.findall(text.split("\n", 1)[1]))
    assert numbers - {"0.0", "1.0"} == {"0.1"}


@pytest.mark.parametrize(
    ("dtype", "values", "exact"),
    [
        (1, np.full((1, 3), 0.1, "<f4"), float(np.float32(0.1))),
        (DT_HALF, np.full((1, 3), 0x2E66, "<u2"), float(np.float16(0.1))),
        (DT_BFLOAT16, np.full((1, 3), 0x3DCD, "<u2"), 0.10009765625),
        (DT_FLOAT8_E4M3FN, np.full((1, 3), 0x1D, "u1"), 0.1015625),
    ],
)
def test_a_histogram_has_the_digits_of_its_type(
    tmp_path: Path, dtype: int, values: np.ndarray, exact: float
) -> None:
    event, tensor = _tensor("histograms", dtype, list(values.shape))
    event.step = 1
    tensor.tensor_content = values.tobytes()
    path = tmp_path / "events.out.tfevents.1.host"
    path.write_bytes(_frame(event.SerializeToString()))
    fs = TensorBoardFS(tmp_path, scalar_formats="json,tsv,npz")
    buckets = ["bucket_left", "bucket_right", "count"]

    rows = _read(fs, "/histograms/many/000001.json").decode()
    tsv = _read(fs, "/histograms/many/000001.tsv").decode().splitlines()
    archive = np.load(io.BytesIO(_read(fs, "/histograms/many/000001.npz")))

    assert re.findall(r'"(?:bucket_\w+|count)": ([^,\n}]+)', rows) == ["0.1"] * 3
    assert [line.split("\t")[-3:] for line in tsv] == [buckets, ["0.1"] * 3]
    assert archive.files[-3:] == buckets
    assert [archive[name].tolist() for name in buckets] == [[exact]] * 3
