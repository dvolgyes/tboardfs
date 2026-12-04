"""Corrupt data stops the scan of its event file, and WARNING.txt says where."""

import struct
from pathlib import Path
from typing import Any

import pytest

from tboardfs import TensorBoardFS, filesystem
from tboardfs import parallel_index as cold
from tboardfs.crc32c import masked_crc32c
from tboardfs.proto import compat_pb2

NAME = "events.out.tfevents.1.host"


def _frame(payload: bytes) -> bytes:
    length = struct.pack("<Q", len(payload))
    return (
        length
        + struct.pack("<I", masked_crc32c(length))
        + payload
        + struct.pack("<I", masked_crc32c(payload))
    )


def _scalar(tag: str, step: int) -> bytes:
    event = compat_pb2.Event(step=step, wall_time=float(step))
    event.summary.value.add(tag=tag, simple_value=1.0)
    return _frame(event.SerializeToString())


def _tags(fs: TensorBoardFS) -> set[str]:
    return {name.split(".")[0] for name in fs.readdir("/scalars")[2:]}


def _warning(fs: TensorBoardFS) -> str | None:
    if "WARNING.txt" not in fs.readdir("/")[2:]:
        return None
    size = fs.getattr("/WARNING.txt")["st_size"]
    return fs.read("/WARNING.txt", size + 1, 0).decode()


def _mount(tmp_path: Path, data: bytes) -> TensorBoardFS:
    (tmp_path / NAME).write_bytes(data)
    return TensorBoardFS(tmp_path, refresh_age_seconds=0, source_check_seconds=0)


def test_undecodable_record_stops_the_scan_with_a_warning(tmp_path: Path) -> None:
    before = _scalar("before", 1)
    fs = _mount(tmp_path, before + _frame(b"\x0f\x00") + _scalar("after", 2))

    assert _tags(fs) == {"before"}
    text = _warning(fs)
    assert text is not None
    assert NAME in text
    assert f"first {len(before)} bytes" in text
    assert "not a valid Event protobuf" in text


def test_parallel_cold_index_reports_the_same_damage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshots: list[Path] = []
    original = cold._index_snapshot

    def spy(path: Path, *args: Any) -> Any:
        snapshots.append(path)
        return original(path, *args)

    monkeypatch.setattr(cold, "_available_cpus", lambda: 4)
    monkeypatch.setattr(cold, "_index_snapshot", spy)
    monkeypatch.setattr(filesystem, "_PARALLEL_MIN_BYTES", 0)
    count = 4 * cold._PREFIX_RECORDS
    before = b"".join(_scalar("before", step) for step in range(1, count))
    fs = _mount(tmp_path, before + _frame(b"\x0f\x00") + _scalar("after", count))

    assert _tags(fs) == {"before"}
    assert snapshots == [tmp_path / NAME]
    text = _warning(fs)
    assert text is not None
    assert f"first {len(before)} bytes" in text


def test_payload_crc_mismatch_stops_the_scan_with_a_warning(tmp_path: Path) -> None:
    before = _scalar("before", 1)
    bad = bytearray(_scalar("middle", 2))
    bad[-5] ^= 1
    fs = _mount(tmp_path, before + bytes(bad) + _scalar("after", 3))

    assert _tags(fs) == {"before"}
    text = _warning(fs)
    assert text is not None
    assert f"first {len(before)} bytes" in text
    assert "checksum mismatch" in text


def test_incomplete_tail_is_not_a_warning(tmp_path: Path) -> None:
    fs = _mount(tmp_path, _scalar("before", 1) + _scalar("after", 2)[:-1])

    assert _tags(fs) == {"before"}
    assert _warning(fs) is None


def test_appended_corruption_adds_a_warning(tmp_path: Path) -> None:
    before = _scalar("before", 1)
    fs = _mount(tmp_path, before)
    assert _tags(fs) == {"before"}
    assert _warning(fs) is None

    with (tmp_path / NAME).open("ab") as handle:
        handle.write(_frame(b"\x0f\x00") + _scalar("after", 2))

    assert _tags(fs) == {"before"}
    text = _warning(fs)
    assert text is not None
    assert f"first {len(before)} bytes" in text
