"""Only the 1 GiB record ceiling limits how much of an event file is indexed.

The Rust backend has tests with the same inputs and expectations.
"""

import struct
from pathlib import Path

import numpy as np
from test_corrupt_records import NAME, _expected, _frame, _mount, _scalar, _warning
from test_incremental_parse import _files

from tboardfs.crc32c import masked_crc32c
from tboardfs.proto import compat_pb2

COUNT = 65_537
DT_FLOAT, DT_STRING = 1, 7


def _event(**plugin: str) -> tuple[compat_pb2.Event, compat_pb2.Summary.Value]:
    event = compat_pb2.Event(step=1, wall_time=1.0)
    value = event.summary.value.add(tag="many")
    value.metadata.plugin_data.plugin_name = plugin.get("plugin", "")
    return event, value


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
