"""Malformed protobuf and wrong TensorBoard events hide only their own data."""

import json
import stat
from pathlib import Path

import pytest
from click.testing import CliRunner

from scripts import crafted_events
from tboardfs import TensorBoardFS
from tboardfs.file_cli import main

CASES = crafted_events.cases()
EVENTS = "events.out.tfevents.1.host"
PURGES_ANCHOR = {"event-session-log-restart-at-negative-step"}


def contents(fs: TensorBoardFS, path: str = "/") -> dict[str, bytes]:
    """Read every file of a mount, and check each size against its contents."""
    files: dict[str, bytes] = {}
    for name in fs.readdir(path)[2:]:
        child = f"{path.rstrip('/')}/{name}"
        status = fs.getattr(child)
        if stat.S_ISDIR(status["st_mode"]):
            files |= contents(fs, child)
            continue
        data = fs.read(child, status["st_size"] + 1, 0)
        assert len(data) == status["st_size"], child
        files[child] = data
    return files


def mount(directory: Path, data: bytes, **options: object) -> dict[str, bytes]:
    """Write one event file into an empty directory and read its whole tree."""
    (directory / EVENTS).write_bytes(data)
    return contents(TensorBoardFS(directory, **options))  # type: ignore[arg-type]


def test_committed_corpus_matches_the_generator() -> None:
    committed = {p.name: p.read_bytes() for p in crafted_events.DIRECTORY.iterdir()}
    assert sorted(committed) == sorted(CASES)
    assert [name for name, data in CASES.items() if committed[name] != data] == []


@pytest.mark.parametrize("name", sorted(CASES))
def test_crafted_case_keeps_earlier_data(tmp_path: Path, name: str) -> None:
    first = mount(tmp_path, CASES[name])
    assert contents(TensorBoardFS(tmp_path)) == first
    if name not in PURGES_ANCHOR:
        rows = json.loads(first["/scalars/anchor.json"])
        assert (rows[0]["step"], rows[0]["value"]) == (0, 1.25)


@pytest.mark.parametrize("name", sorted(CASES))
def test_single_file_command_accepts_or_rejects_cleanly(
    tmp_path: Path, name: str
) -> None:
    path = tmp_path / EVENTS
    path.write_bytes(CASES[name])
    result = CliRunner().invoke(main, ["list", str(path)])
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert result.exit_code in (0, 1), result.output
    if result.exit_code:
        assert str(path) in result.stderr and not result.stdout_bytes
