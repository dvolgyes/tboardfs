"""Check how the tboardfs command chooses between the Rust and the Python mount."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

LAUNCH = """\
import sys
from pathlib import Path

import tboardfs.launch as launch

launch.BINARY = Path(sys.argv.pop(1))
launch.main()
"""
PYTHON_HELP = "Mount TensorBoard logs as a read-only virtual filesystem."
ARGS = ["logs dir", "mnt", "--loglevel", "DEBUG", "-q"]


def _binary(tmp_path: Path, *, executable: bool = True) -> Path:
    path = tmp_path / "bin" / "tboardfs-rust"
    path.parent.mkdir()
    path.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    path.chmod(0o755 if executable else 0o644)
    return path


def _launch(
    binary: Path, args: list[str], engine: str | None
) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k != "TBOARDFS_ENGINE"}
    if engine is not None:
        env["TBOARDFS_ENGINE"] = engine
    return subprocess.run(
        [sys.executable, "-c", LAUNCH, str(binary), *args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("engine", [None, "auto", "rust", " Rust "])
def test_bundled_binary_receives_the_arguments_unchanged(
    tmp_path: Path, engine: str | None
) -> None:
    result = _launch(_binary(tmp_path), ARGS, engine)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ARGS


def test_python_engine_ignores_the_bundled_binary(tmp_path: Path) -> None:
    result = _launch(_binary(tmp_path), ["--help"], "python")
    assert result.returncode == 0, result.stderr
    assert PYTHON_HELP in result.stdout


@pytest.mark.parametrize("executable", [False, None])
def test_auto_falls_back_to_python_without_an_executable_binary(
    tmp_path: Path, executable: bool | None
) -> None:
    binary = (
        tmp_path / "missing"
        if executable is None
        else _binary(tmp_path, executable=executable)
    )
    result = _launch(binary, ["--help"], None)
    assert result.returncode == 0, result.stderr
    assert PYTHON_HELP in result.stdout


def test_rust_engine_without_a_binary_fails(tmp_path: Path) -> None:
    result = _launch(tmp_path / "missing", ["--help"], "rust")
    assert result.returncode == 1
    assert "TBOARDFS_ENGINE=rust needs the x86-64 Linux wheel" in result.stderr
    assert result.stdout == ""


def test_unknown_engine_fails(tmp_path: Path) -> None:
    result = _launch(_binary(tmp_path), ARGS, "java")
    assert result.returncode == 1
    assert (
        "TBOARDFS_ENGINE must be one of auto, python, rust, not 'java'" in result.stderr
    )
    assert result.stdout == ""


def test_launcher_import_leaves_numpy_unloaded() -> None:
    script = "import sys, tboardfs.launch; print('numpy' in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "False"
