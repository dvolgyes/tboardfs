"""A damaged persistent index is a cache miss: the mounted tree stays the same."""

import os
import sqlite3
import tempfile
import time
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import pytest
import xxhash
from hypothesis import event, given

from tboardfs import TensorBoardFS
from tests.test_crafted_events import CASES, EVENTS, contents
from tests.test_fuzz_events import EDITS, FILES, mutate

SOURCES = (
    "event-session-log-restart",
    "legacy-histo-nan",
    "series-image-then-audio",
    "tensor-histograms-histogram-rows",
    "tensor-text-string-too-few",
)
CATALOG = "catalog.sqlite3"


def payloads(directory: Path) -> list[Path]:
    return sorted(directory.glob("index-*.idx"))


def update(directory: Path, sql: str, *params: object) -> None:
    """Change catalog rows in place, keeping the rollback-mode image format."""
    with closing(sqlite3.connect(directory / CATALOG)) as connection:
        connection.execute(sql, params)
        connection.commit()


def reseal(directory: Path, change: Callable[[bytes], bytes]) -> None:
    """Change every payload, then store its new checksum and length in the catalog."""
    for path in payloads(directory):
        body = change(path.read_bytes())
        path.write_bytes(body)
        update(
            directory,
            "UPDATE entries SET checksum = ?, length = ? WHERE name = ?",
            xxhash.xxh3_128_digest(body),
            len(body),
            path.name,
        )


def _rewrite(name: str, change: Callable[[bytes], bytes]) -> Callable[[Path], None]:
    def apply(directory: Path) -> None:
        for path in [directory / CATALOG] if name == CATALOG else payloads(directory):
            path.write_bytes(change(path.read_bytes()))

    return apply


def _replace(make: Callable[[Path], None]) -> Callable[[Path], None]:
    def apply(directory: Path) -> None:
        for path in payloads(directory):
            path.unlink()
            make(path)

    return apply


def _symlink(path: Path) -> None:
    target = path.with_name("elsewhere")
    target.mkdir(exist_ok=True)
    (target / path.name).write_bytes(b"")
    path.symlink_to(target / path.name)


def _hardlink(directory: Path) -> None:
    for path in payloads(directory):
        os.link(path, path.with_suffix(".link"))


def _chmod(directory: Path) -> None:
    for path in payloads(directory):
        path.chmod(0o644)


def _row(sql: str, *params: object) -> Callable[[Path], None]:
    return lambda directory: update(directory, f"UPDATE entries SET {sql}", *params)


def _sealed(change: Callable[[bytes], bytes]) -> Callable[[Path], None]:
    return lambda directory: reseal(directory, change)


def _wal(image: bytes) -> bytes:
    return image[:18] + b"\x02\x02" + image[20:]


DAMAGE: dict[str, Callable[[Path], None]] = {
    "catalog-missing": lambda directory: (directory / CATALOG).unlink(),
    "catalog-empty": _rewrite(CATALOG, lambda _: b""),
    "catalog-garbage": _rewrite(CATALOG, lambda _: b"not a database\n" * 64),
    "catalog-truncated": _rewrite(CATALOG, lambda image: image[: len(image) // 2]),
    "catalog-wal-mode": _rewrite(CATALOG, _wal),
    "catalog-foreign-schema": lambda directory: update(
        directory, "ALTER TABLE entries ADD COLUMN extra TEXT"
    ),
    "catalog-extra-table": lambda directory: update(directory, "CREATE TABLE t (x)"),
    "payload-missing": _replace(lambda _: None),
    "payload-empty": _rewrite("payload", lambda _: b""),
    "payload-flipped": _rewrite(
        "payload",
        lambda b: b[: len(b) // 2] + bytes([b[len(b) // 2] ^ 1]) + b[len(b) // 2 + 1 :],
    ),
    "payload-extended": _rewrite("payload", lambda body: body + b"\x00"),
    "payload-symlink": _replace(_symlink),
    "payload-directory": _replace(lambda path: path.mkdir()),
    "payload-hardlink": _hardlink,
    "payload-world-readable": _chmod,
    "row-written-in-future": _row("written = ?", time.time() + 1e6),
    "row-expired": _row("written = 0"),
    "row-short-checksum": _row("checksum = substr(checksum, 1, 8)"),
    "row-name-traversal": _row("name = '../' || name"),
    "row-wrong-length": _row("length = length + 1"),
    "row-wrong-digest": _row("digest = zeroblob(16)"),
    "row-other-size": _row("size = size + 1"),
    "row-other-policy": _row("policy = 'other'"),
    "sealed-empty": _sealed(lambda _: b""),
    "sealed-magic": _sealed(lambda body: b"X" + body[1:]),
    "sealed-version": _sealed(lambda body: body[:7] + b"\x05" + body[8:]),
    "sealed-truncated": _sealed(lambda body: body[: len(body) // 2]),
    "sealed-header-only": _sealed(lambda body: body[:8]),
    "sealed-trailing": _sealed(lambda body: body + b"\x00"),
}


def indexed(root: Path, data: bytes) -> tuple[Path, Path, dict[str, bytes]]:
    """Write an event file, store its index, and return the source, index and tree."""
    source = root / "runs"
    source.mkdir()
    (source / EVENTS).write_bytes(data)
    expected = contents(TensorBoardFS(source))
    assert contents(TensorBoardFS(source, disk_index=True)) == expected
    return source, root / "cache/tboardfs/indexes-v1", expected


@pytest.mark.parametrize("damage", sorted(DAMAGE))
@pytest.mark.parametrize("name", SOURCES)
def test_damaged_index_is_a_miss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, damage: str
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    source, directory, expected = indexed(tmp_path, CASES[name])
    assert payloads(directory)
    DAMAGE[damage](directory)
    assert contents(TensorBoardFS(source, disk_index=True)) == expected
    assert contents(TensorBoardFS(source, disk_index=True)) == expected


@pytest.mark.parametrize("name", SOURCES)
def test_resealed_unchanged_index_is_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    source, directory, expected = indexed(tmp_path, CASES[name])
    reseal(directory, lambda body: body)
    with monkeypatch.context() as patch:
        patch.setattr(
            "tboardfs.indexer._EventIndexer.parse_event_file",
            lambda *_args, **_kwargs: pytest.fail("the index must be reused"),
        )
        assert contents(TensorBoardFS(source, disk_index=True)) == expected


@given(FILES, EDITS)
def test_resealed_damaged_index_mounts_consistently(
    data: bytes, edits: list[tuple[int, int]]
) -> None:
    with (
        tempfile.TemporaryDirectory() as directory,
        pytest.MonkeyPatch.context() as patch,
    ):
        root = Path(directory)
        patch.setenv("XDG_CACHE_HOME", str(root / "cache"))
        source, cache, _ = indexed(root, data)
        event(f"payloads: {len(payloads(cache))}")
        reseal(cache, lambda body: mutate(body, edits))
        first = contents(TensorBoardFS(source, disk_index=True))
        assert contents(TensorBoardFS(source, disk_index=True)) == first
