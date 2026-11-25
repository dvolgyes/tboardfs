"""Directory listings follow published trees without repeating warm work."""

import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pytest
from test_open_handles import _append

from tboardfs import TensorBoardFS, paths
from tboardfs.file_times import FileTimes

EVENTS = "events.out.tfevents.host"


def test_warm_listing_reuses_sorted_keys_across_unrelated_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for run in ("a", "b"):
        (tmp_path / run).mkdir()
        _append(tmp_path / run / EVENTS, 0)
    fs = TensorBoardFS(
        tmp_path,
        refresh_age_seconds=0,
        source_check_seconds=0,
        scalar_formats=("json", "tsv"),
    )
    fs.virtual_tree()
    sorts = []

    def counting_sorted(values: Iterable[str], **kwargs: Any) -> list[str]:
        if isinstance(values, Mapping) and "loss.json" in values:
            sorts.append(1)
        return sorted(values, **kwargs)

    monkeypatch.setattr(paths, "sorted", counting_sorted, raising=False)
    expected = [".", "..", "loss.json", "loss.tsv"]
    listing = fs.readdir("/b/scalars")
    assert listing == expected
    listing.clear()
    assert fs.readdir("/b/scalars") == expected

    _append(tmp_path / "a" / EVENTS, 1)
    fs.readdir("/a")
    assert fs.readdir("/b/scalars") == expected
    assert len(sorts) == 1


def test_warm_listing_follows_discovery_and_collision_renames(tmp_path: Path) -> None:
    (tmp_path / "scalars").mkdir()
    _append(tmp_path / "scalars" / EVENTS, 0)
    fs = TensorBoardFS(tmp_path, refresh_age_seconds=0)
    assert fs.readdir("/") == [".", "..", "scalars"]
    assert "images" not in fs.readdir("/scalars")

    _append(tmp_path / EVENTS, 1)
    names = fs.readdir("/")
    assert names[2:] == sorted(names[2:])
    assert names.index("scalars") + 1 == names.index("scalars~2")
    assert "loss.json" in fs.readdir("/scalars")
    assert "images" not in fs.readdir("/scalars~2")

    (tmp_path / "scalars" / EVENTS).unlink()
    (tmp_path / "scalars").rmdir()
    (tmp_path / "extra").mkdir()
    names = fs.readdir("/")
    assert "extra" not in names and "scalars~2" not in names
    assert names[2:] == sorted(names[2:])


def test_passthrough_streams_regular_files_and_keeps_projection_names(
    tmp_path: Path,
) -> None:
    run = tmp_path / "run"
    run.mkdir()
    _append(run / EVENTS, 0)
    (run / "scalars").write_bytes(b"source collision")
    other = tmp_path / "other"
    other.mkdir()
    nested = other / "nested"
    nested.mkdir()
    (nested / "child").write_bytes(b"nested data")
    (other / "payload").write_bytes(b"abcdefgh")
    external = tmp_path / "external"
    external.write_bytes(b"not mounted")
    (other / "link").symlink_to(external)
    os.mkfifo(other / "fifo")

    fs = TensorBoardFS(tmp_path)

    assert "other" in fs.readdir("/")
    assert fs.readdir("/other")[2:] == ["nested", "payload"]
    assert fs.readdir("/other/nested")[2:] == ["child"]
    run_names = fs.readdir("/run")
    assert "events.out.tfevents.host" not in run_names
    assert "scalars~2" in run_names
    raw_fs = TensorBoardFS(tmp_path, raw=True)
    assert "events.out.tfevents.host" not in raw_fs.readdir("/run")
    assert fs.read("/other/payload", 3, 2) == b"cde"
    handle = fs.open("/other/payload", 0)
    try:
        assert fs.read("/other/payload", 3, 4, handle) == b"efg"
    finally:
        fs.release("/other/payload", handle)
    assert fs.read("/run/scalars~2", 100, 0) == b"source collision"


def test_passthrough_discovery_and_pruning_of_new_branch_files(tmp_path: Path) -> None:
    branch = tmp_path / "empty"
    branch.mkdir()
    fs = TensorBoardFS(tmp_path, refresh_age_seconds=0)
    assert "empty" not in fs.readdir("/")

    (branch / "payload").write_bytes(b"visible")
    assert "empty" in fs.readdir("/")
    assert fs.read("/empty/payload", 20, 0) == b"visible"

    (branch / "payload").unlink()
    assert "empty" not in fs.readdir("/")


def test_passthrough_opt_out_and_stale_symlink_replacement(tmp_path: Path) -> None:
    payload = tmp_path / "payload"
    payload.write_bytes(b"safe")
    fs = TensorBoardFS(tmp_path)
    assert "payload" in fs.readdir("/")
    payload.unlink()
    payload.symlink_to(tmp_path / "replacement")
    (tmp_path / "replacement").write_bytes(b"unsafe")
    with pytest.raises(FileNotFoundError):
        fs.read("/payload", 10, 0)

    projection = TensorBoardFS(tmp_path, passthrough=False)
    assert projection.readdir("/") == [".", ".."]


def test_stamp_reused_subtree_does_not_visit_children() -> None:
    empty: dict[str, Any] = {"type": "dir", "children": {}}
    tree: dict[str, Any] = {
        "type": "dir",
        "children": {"empty": empty, "file": {"type": "scalar", "mtime": 3}},
    }
    FileTimes.stamp_dirs(tree)
    assert empty["mtime"] == 3

    class StampedChildren(dict[str, Any]):
        def values(self) -> Any:
            pytest.fail("a stamped subtree was revisited")

    tree["children"] = StampedChildren(tree["children"])
    sibling: dict[str, Any] = {"type": "dir", "children": {}}
    combined: dict[str, Any] = {
        "type": "dir",
        "children": {
            "shared": tree,
            "empty": sibling,
            "new": {"type": "scalar", "mtime": 9},
        },
    }
    FileTimes.stamp_dirs(combined)
    assert combined["mtime"] == sibling["mtime"] == 9
    assert tree["mtime"] == empty["mtime"] == 3
