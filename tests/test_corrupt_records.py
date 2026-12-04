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
HEADER = (
    "tboardfs stopped reading these event files at corrupt data.\n"
    "It shows only the data before the corruption.\n\n"
)
NESTED_GARBAGE = (
    b"\x10\x02\x2a\x10\x0a\x0e\x0a\x03mid\x4a\x02\x0f\x00\x15\x00\x00\x80\x3f"
)
NOT_EVENT = "the record is not a valid Event protobuf"
MID = b"\x10\x02\x2a\x0c\x0a\x0a\x0a\x03mid\x15\x00\x00\x80\x3f"
BAD_STRINGS = {
    "log_message": b"\x10\x02\x32\x04\x12\x02\xff\xfe",
    "session_log": b"\x10\x02\x3a\x04\x1a\x02\xff\xfe",
    "checkpoint_path": b"\x10\x02\x3a\x03\x12\x01\xff",
    "source_writer": b"\x10\x02\x52\x03\x0a\x01\xff",
    "tagged_tag": b"\x10\x02\x42\x03\x0a\x01\xff",
    "audio_content_type": b"\x10\x02\x2a\x07\x0a\x05\x32\x03\x2a\x01\xff",
    "resource_device": b"\x10\x02\x2a\x0b\x0a\x09\x42\x07\x08\x14\x72\x03\x0a\x01\xff",
    "surrogate": b"\x10\x02\x32\x05\x12\x03\xed\xa0\x80",
    "overlong": b"\x10\x02\x32\x04\x12\x02\xc0\x80",
}


def _expected(valid: int, reason: str) -> str:
    return (
        f"{HEADER}{NAME}: the first {valid} bytes are valid;"
        f" corrupt data starts at byte {valid} ({reason}).\n"
    )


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

    assert len(before) == 44
    assert _tags(fs) == {"before"}
    assert _warning(fs) == _expected(44, "the record is not a valid Event protobuf")


def test_malformed_nested_message_is_corruption(tmp_path: Path) -> None:
    fs = _mount(
        tmp_path, _scalar("before", 1) + _frame(NESTED_GARBAGE) + _scalar("after", 3)
    )

    assert _tags(fs) == {"before"}
    assert _warning(fs) == _expected(44, "the record is not a valid Event protobuf")


@pytest.mark.parametrize("payload", BAD_STRINGS.values(), ids=BAD_STRINGS.keys())
def test_invalid_utf8_in_any_string_field_is_corruption(
    tmp_path: Path, payload: bytes
) -> None:
    fs = _mount(tmp_path, _scalar("before", 1) + _frame(payload) + _scalar("after", 3))

    assert _tags(fs) == {"before"}
    assert _warning(fs) == _expected(44, NOT_EVENT)


def test_unknown_groups_nest_up_to_the_parser_limit(tmp_path: Path) -> None:
    def groups(depth: int) -> bytes:
        return _frame(MID + b"\x7b" * depth + b"\x7c" * depth)

    fs = _mount(tmp_path, _scalar("before", 1) + groups(100) + _scalar("after", 3))
    assert (_tags(fs), _warning(fs)) == ({"before", "mid", "after"}, None)

    (tmp_path / NAME).write_bytes(
        _scalar("before", 1) + groups(101) + _scalar("after", 3)
    )
    assert (_tags(fs), _warning(fs)) == ({"before"}, _expected(44, NOT_EVENT))


def test_wire_type_mismatch_is_an_unknown_field(tmp_path: Path) -> None:
    fs = _mount(tmp_path, _frame(b"\x28\x01\x12\x01\x00" + MID))

    assert (_tags(fs), _warning(fs)) == ({"mid"}, None)


def test_zero_filled_region_stops_the_scan_with_a_warning(tmp_path: Path) -> None:
    fs = _mount(tmp_path, _scalar("before", 1) + bytes(64) + _scalar("after", 3))

    assert _tags(fs) == {"before"}
    assert _warning(fs) == _expected(44, "length checksum mismatch")


def test_record_over_the_value_budget_is_skipped_without_a_warning(
    tmp_path: Path,
) -> None:
    event = compat_pb2.Event(step=2, wall_time=2.0)
    for _ in range(65_537):
        event.summary.value.add()
    fs = _mount(
        tmp_path,
        _scalar("before", 1) + _frame(event.SerializeToString()) + _scalar("after", 3),
    )

    assert _tags(fs) == {"before", "after"}
    assert _warning(fs) is None


def test_repaired_region_removes_the_warning(tmp_path: Path) -> None:
    before = _scalar("before", 1)
    middle = _scalar("middle", 2)
    fs = _mount(tmp_path, before + bytes(len(middle)))
    assert _warning(fs) == _expected(44, "length checksum mismatch")

    with (tmp_path / NAME).open("r+b") as handle:
        handle.seek(len(before))
        handle.write(middle)

    assert _tags(fs) == {"before", "middle"}
    assert _warning(fs) is None

    with (tmp_path / NAME).open("ab") as handle:
        handle.write(_scalar("after", 3))

    assert _tags(fs) == {"before", "middle", "after"}
    assert _warning(fs) is None


def test_rewritten_file_removes_the_warning(tmp_path: Path) -> None:
    before = _scalar("before", 1)
    fs = _mount(tmp_path, before + _frame(b"\x0f\x00") + _scalar("after", 2))
    assert _warning(fs) is not None

    (tmp_path / NAME).write_bytes(before + _scalar("after", 2))

    assert _tags(fs) == {"before", "after"}
    assert _warning(fs) is None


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
    assert _warning(fs) == _expected(
        len(before), "the record is not a valid Event protobuf"
    )


def test_payload_crc_mismatch_stops_the_scan_with_a_warning(tmp_path: Path) -> None:
    before = _scalar("before", 1)
    bad = bytearray(_scalar("middle", 2))
    bad[-5] ^= 1
    fs = _mount(tmp_path, before + bytes(bad) + _scalar("after", 3))

    assert _tags(fs) == {"before"}
    assert _warning(fs) == _expected(len(before), "payload checksum mismatch")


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
    assert _warning(fs) == _expected(
        len(before), "the record is not a valid Event protobuf"
    )
