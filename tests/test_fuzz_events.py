"""Random bytes, random protobuf and mutated crafted events mount consistently."""

import struct
import tempfile
from pathlib import Path

import pytest
from hypothesis import event, given
from hypothesis import strategies as st

from scripts.crafted_events import PLUGINS
from scripts.protowire import Wire
from tboardfs import TensorBoardFS
from tests.test_crafted_events import CASES, EVENTS, contents

FIELDS = st.integers(0, 20) | st.sampled_from([(1 << 29) - 1, 1 << 29, 1000])
LEAVES = st.one_of(
    st.builds(Wire.uint, FIELDS, st.integers(-(1 << 63), (1 << 64) - 1)),
    st.builds(Wire.f64, FIELDS, st.floats()),
    st.builds(Wire.f32, FIELDS, st.floats(width=32)),
    st.builds(Wire.blob, FIELDS, st.binary(max_size=24)),
    st.builds(Wire.blob, FIELDS, st.text(max_size=12)),
    st.builds(Wire.key, FIELDS, st.integers(0, 7)),
    st.binary(min_size=1, max_size=4),
)
MESSAGES = st.recursive(
    st.lists(LEAVES, max_size=4).map(b"".join),
    lambda inner: st.lists(
        LEAVES | st.builds(Wire.blob, FIELDS, inner), max_size=4
    ).map(b"".join),
    max_leaves=24,
)
DIMS = st.lists(st.sampled_from([-1, 0, 1, 2, 3, 6, 1 << 40]), max_size=3)
TENSORS = st.builds(
    lambda dtype, dims, body: Wire.tensor(dtype, tuple(dims), body),
    st.sampled_from([0, 1, 2, 3, 4, 7, 8, 9, 10, 14, 19, 21, 23, 99]),
    DIMS,
    MESSAGES,
)
VALUES = st.builds(
    lambda tag, meta, body: Wire.value(tag, meta, body),
    st.sampled_from(["loss", "a/b", "", "../x", "loss/"]),
    st.just(b"")
    | st.builds(Wire.metadata, st.sampled_from(PLUGINS), MESSAGES, content=MESSAGES),
    TENSORS | MESSAGES.map(lambda body: Wire.blob(5, body)) | MESSAGES,
)
EVENTS_PROTO = st.builds(
    lambda step, values, rest: Wire.event(Wire.summary(*values), rest, step=step),
    st.integers(-2, 4),
    st.lists(VALUES, min_size=1, max_size=3),
    MESSAGES,
)
RECORDS = st.lists(EVENTS_PROTO | MESSAGES, min_size=1, max_size=4)
EDITS = st.lists(st.tuples(st.integers(0, 1 << 32), st.integers(0, 255)), max_size=6)
FILES = RECORDS.map(Wire.event_file) | st.sampled_from(sorted(CASES)).map(
    CASES.__getitem__
)


def reframe(data: bytes) -> bytes:
    """Frame every record again with valid checksums, as the Rust harness does."""
    out = bytearray()
    while len(data) >= 12:
        size = min(struct.unpack("<Q", data[:8])[0], len(data) - 12)
        out += Wire.frame(data[12 : 12 + size])
        data = data[16 + size :]
    return bytes(out)


def mutate(data: bytes, edits: list[tuple[int, int]]) -> bytes:
    """Flip bytes, or cut the data where the mask is zero."""
    buffer = bytearray(data)
    for position, mask in edits:
        if not buffer:
            break
        if mask:
            buffer[position % len(buffer)] ^= mask
        else:
            del buffer[position % len(buffer) :]
    return bytes(buffer)


def stable(data: bytes) -> dict[str, bytes]:
    """Mount the file twice, and require the same tree from both mounts."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / EVENTS).write_bytes(data)
        first = contents(TensorBoardFS(root))
        assert contents(TensorBoardFS(root)) == first
        return first


@given(st.binary(max_size=4096))
def test_random_bytes(data: bytes) -> None:
    stable(data)


@given(st.lists(st.binary(max_size=256), max_size=8))
def test_random_framed_payloads(payloads: list[bytes]) -> None:
    stable(b"".join(map(Wire.frame, payloads)))


@given(RECORDS)
def test_random_protobuf_records(records: list[bytes]) -> None:
    stable(Wire.event_file(records))


@given(st.sampled_from(sorted(CASES)), EDITS)
def test_mutated_crafted_cases(name: str, edits: list[tuple[int, int]]) -> None:
    damaged = mutate(CASES[name], edits)
    stable(damaged)
    stable(reframe(damaged))


@given(FILES, st.floats(0, 1))
def test_append_matches_a_fresh_mount(data: bytes, fraction: float) -> None:
    split = int(len(data) * fraction)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        events = root / EVENTS
        events.write_bytes(data[:split])
        growing = TensorBoardFS(root, refresh_age_seconds=0, source_check_seconds=0)
        contents(growing)
        with events.open("ab") as handle:
            handle.write(data[split:])
        assert contents(growing) == contents(TensorBoardFS(root))


@given(FILES, EDITS)
def test_damaged_disk_index_keeps_the_tree(
    data: bytes, edits: list[tuple[int, int]]
) -> None:
    with (
        tempfile.TemporaryDirectory() as directory,
        pytest.MonkeyPatch.context() as patch,
    ):
        root = Path(directory)
        source = root / "runs"
        source.mkdir()
        (source / EVENTS).write_bytes(data)
        patch.setenv("XDG_CACHE_HOME", str(root / "cache"))
        expected = contents(TensorBoardFS(source))
        assert contents(TensorBoardFS(source, disk_index=True)) == expected
        stored = [p for p in (root / "cache").rglob("*") if p.is_file()]
        event(f"index files: {len(stored)}")
        for path in stored:
            path.write_bytes(mutate(path.read_bytes(), edits))
        assert contents(TensorBoardFS(source, disk_index=True)) == expected
