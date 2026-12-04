"""Check how the tboardfs command chooses between the Rust and the Python mount."""

import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from tboardfs.cli import main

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


def _launch(binary: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", LAUNCH, str(binary), *args],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    "choice",
    [
        [],
        ["--backend", "auto"],
        ["--backend", "rust"],
        ["--backend=RUST"],
        ["--backend", "python", "--backend", "rust"],
        ["--", "--backend", "python"],
    ],
)
def test_bundled_binary_receives_the_arguments_unchanged(
    tmp_path: Path, choice: list[str]
) -> None:
    args = [*ARGS, *choice]
    result = _launch(_binary(tmp_path), args)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == args


@pytest.mark.parametrize(
    "choice",
    [
        ["--backend", "python"],
        ["--backend=Python"],
        ["--backend", "rust", "--backend=python"],
    ],
)
def test_python_backend_ignores_the_bundled_binary(
    tmp_path: Path, choice: list[str]
) -> None:
    result = _launch(_binary(tmp_path), [*choice, "--help"])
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
    result = _launch(binary, ["--help"])
    assert result.returncode == 0, result.stderr
    assert PYTHON_HELP in result.stdout


@pytest.mark.parametrize("executable", [False, None])
def test_rust_backend_without_an_executable_binary_warns_and_fails(
    tmp_path: Path, executable: bool | None
) -> None:
    binary = (
        tmp_path / "missing"
        if executable is None
        else _binary(tmp_path, executable=executable)
    )
    result = _launch(binary, ["--backend", "rust", "--help"])
    assert result.returncode == 1
    assert "warning: --backend rust is not available" in result.stderr
    assert result.stdout == ""


@pytest.mark.parametrize(
    ("choice", "shown"), [(["--backend", "java"], "'java'"), (["--backend"], "''")]
)
def test_unknown_backend_fails(tmp_path: Path, choice: list[str], shown: str) -> None:
    result = _launch(_binary(tmp_path), [*ARGS, *choice])
    assert result.returncode == 2
    assert f"--backend must be one of auto, python, rust, not {shown}" in result.stderr
    assert result.stdout == ""


def test_python_mount_rejects_the_rust_backend(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        main, ["--backend", "rust", str(tmp_path), str(tmp_path / "mnt")]
    )
    assert result.exit_code == 2
    assert "the Python mount cannot run the Rust backend" in result.output


def test_launcher_import_leaves_numpy_unloaded() -> None:
    script = "import sys, tboardfs.launch; print('numpy' in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "False"
