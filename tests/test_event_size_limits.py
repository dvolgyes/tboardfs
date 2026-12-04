"""Size limits on event data: the 1 GiB record ceiling and NumPy's array limits.

The Rust backend has tests with the same inputs and expectations.
"""

import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from test_corrupt_records import NAME, _expected, _frame, _mount, _scalar, _warning
from test_incremental_parse import _files

from tboardfs.crc32c import masked_crc32c
from tboardfs.proto import compat_pb2

COUNT = 65_537
DT_FLOAT, DT_STRING, DT_HALF = 1, 7, 19


def _event(**plugin: str) -> tuple[compat_pb2.Event, compat_pb2.Summary.Value]:
    event = compat_pb2.Event(step=1, wall_time=1.0)
    value = event.summary.value.add(tag="many")
    value.metadata.plugin_data.plugin_name = plugin.get("plugin", "")
    return event, value


def _tensor(plugin: str, dtype: int, shape: list[int]) -> tuple[compat_pb2.Event, Any]:
    event, value = _event(plugin=plugin)
    value.tensor.dtype = dtype
    for size in shape:
        value.tensor.tensor_shape.dim.add(size=size)
    return event, value.tensor


def _header(size: int) -> bytes:
    length = struct.pack("<Q", size)
    return length + struct.pack("<I", masked_crc32c(length))


def _served(tmp_path: Path, event: compat_pb2.Event) -> list[str]:
    fs = _mount(tmp_path, _frame(event.SerializeToString()))
    assert _warning(fs) is None
    return list(_files(fs))


def test_a_record_over_64_mib_is_indexed(tmp_path: Path) -> None:
    padding = 64 << 20
    event = compat_pb2.Event(step=1, wall_time=1.0)
    event.summary.value.add(tag="large", simple_value=1.0)
    payload = event.SerializeToString() + b"\x7a\x81\x80\x80\x20" + bytes(padding + 1)

    fs = _mount(tmp_path, _frame(payload))

    assert "/scalars/large.tsv" in _files(fs)
    assert _warning(fs) is None


def test_a_record_over_1_gib_is_corruption(tmp_path: Path) -> None:
    before = _scalar("before", 1)
    fs = _mount(tmp_path, before + _header((1 << 30) + 1) + bytes(64))

    assert _warning(fs) == _expected(
        len(before), "length 1073741825 exceeds maximum 1073741824"
    )

    (tmp_path / NAME).write_bytes(before + _header(1 << 30) + bytes(64))

    assert _warning(fs) is None


def test_an_event_with_many_values_is_indexed(tmp_path: Path) -> None:
    event = compat_pb2.Event(step=1, wall_time=1.0)
    for index in range(COUNT):
        event.summary.value.add(tag="many", simple_value=index)
    fs = _mount(tmp_path, _frame(event.SerializeToString()))

    size = fs.getattr("/scalars/many.tsv")["st_size"]
    rows = fs.read("/scalars/many.tsv", size, 0).decode().splitlines()

    assert len(rows) == COUNT + 1
    assert rows[-1].endswith(f"\t{COUNT - 1}.0")


def test_a_histogram_with_many_buckets_is_indexed(tmp_path: Path) -> None:
    event, value = _event()
    value.histo.bucket_limit.extend(range(COUNT))
    value.histo.bucket.extend([1.0] * COUNT)

    files = _served(tmp_path, event)

    assert any(path.startswith("/histograms/many/") for path in files)


def test_a_pr_curve_with_many_cells_is_indexed(tmp_path: Path) -> None:
    event, value = _event(plugin="pr_curves")
    value.tensor.dtype = DT_FLOAT
    value.tensor.tensor_shape.dim.add(size=6)
    value.tensor.tensor_shape.dim.add(size=COUNT // 6 + 1)
    value.tensor.tensor_content = np.ones((6, COUNT // 6 + 1), np.float32).tobytes()

    files = _served(tmp_path, event)

    assert "/pr_curves/many/000001.tsv" in files


def test_a_text_with_many_strings_is_indexed(tmp_path: Path) -> None:
    event, value = _event(plugin="text")
    value.tensor.dtype = DT_STRING
    value.tensor.tensor_shape.dim.add(size=COUNT)
    value.tensor.string_val.extend([b"x"] * COUNT)

    files = _served(tmp_path, event)

    assert "/text/many/000001.txt" in files


def test_a_tensor_over_64_mib_is_indexed(tmp_path: Path) -> None:
    event, value = _event(plugin="tensors")
    size = (64 << 20) // 4 + 1
    value.tensor.dtype = DT_FLOAT
    value.tensor.tensor_shape.dim.add(size=size)
    value.tensor.tensor_content = bytes(4 * size)

    files = _served(tmp_path, event)

    assert "/tensors/many/000001.npy" in files


def test_a_record_length_of_2_64_minus_1_is_corruption(tmp_path: Path) -> None:
    before = _scalar("before", 1)
    fs = _mount(tmp_path, before + _header((1 << 64) - 1) + bytes(64))

    assert _warning(fs) == _expected(
        len(before), "length 18446744073709551615 exceeds maximum 1073741824"
    )


@pytest.mark.parametrize(("size", "served"), [(256, True), (257, False)])
def test_one_number_fills_at_most_1024_bytes(
    tmp_path: Path, size: int, served: bool
) -> None:
    event, tensor = _tensor("tensors", DT_FLOAT, [size])
    tensor.float_val.append(1.0)

    assert ("/tensors/many/000001.npy" in _served(tmp_path, event)) is served


@pytest.mark.parametrize(("size", "served"), [(256, True), (257, False)])
def test_one_string_fills_at_most_1024_bytes(
    tmp_path: Path, size: int, served: bool
) -> None:
    event, tensor = _tensor("text", DT_STRING, [size])
    tensor.string_val.append(b"x")

    assert ("/text/many/000001.txt" in _served(tmp_path, event)) is served


@pytest.mark.parametrize(("rank", "served"), [(64, True), (65, False)])
def test_a_tensor_has_at_most_64_dimensions(
    tmp_path: Path, rank: int, served: bool
) -> None:
    event, tensor = _tensor("tensors", DT_FLOAT, [1] * rank)
    tensor.float_val.append(1.0)

    assert ("/tensors/many/000001.npy" in _served(tmp_path, event)) is served


@pytest.mark.parametrize(
    ("dtype", "shape", "served"),
    [
        (DT_FLOAT, [0, 5], True),
        (DT_FLOAT, [0, (1 << 61) - 1], True),
        (DT_FLOAT, [0, 1 << 61], False),
        (DT_HALF, [0, (1 << 62) - 1], True),
        (DT_HALF, [0, 1 << 62], False),
    ],
)
def test_an_empty_array_must_fit_numpy_index_range(
    tmp_path: Path, dtype: int, shape: list[int], served: bool
) -> None:
    event, _ = _tensor("tensors", dtype, shape)

    assert ("/tensors/many/000001.npy" in _served(tmp_path, event)) is served


@pytest.mark.parametrize(("count", "served"), [(3, False), (4, True), (5, False)])
def test_tensor_content_must_fill_the_shape(
    tmp_path: Path, count: int, served: bool
) -> None:
    event, tensor = _tensor("tensors", DT_FLOAT, [4])
    tensor.tensor_content = np.ones(count, np.float32).tobytes()

    assert ("/tensors/many/000001.npy" in _served(tmp_path, event)) is served


def test_an_empty_pr_curve_is_not_a_table(tmp_path: Path) -> None:
    event, _ = _tensor("pr_curves", DT_FLOAT, [6, 0])

    assert "/pr_curves/many/000001.tsv" not in _served(tmp_path, event)
