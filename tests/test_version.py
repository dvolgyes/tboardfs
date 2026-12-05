"""Check that the Python and the Rust mount report the same version."""

import tomllib
from importlib.metadata import version
from pathlib import Path

import pytest
from click.testing import CliRunner

from tboardfs.cli import main

ROOT = Path(__file__).parents[1]


def _version(path: str, table: str) -> str:
    value: str = tomllib.loads((ROOT / path).read_text())[table]["version"]
    return value


def test_rust_crate_has_the_package_version() -> None:
    assert _version("rust/Cargo.toml", "package") == _version(
        "pyproject.toml", "project"
    )


def test_fuzz_lock_has_the_package_version() -> None:
    lock = tomllib.loads((ROOT / "rust/fuzz/Cargo.lock").read_text())
    crate = next(p for p in lock["package"] if p["name"] == "tboardfs-rust")
    assert crate["version"] == _version("pyproject.toml", "project")


@pytest.mark.parametrize("flag", ["--version", "-V"])
def test_python_mount_reports_the_version_and_the_backend(flag: str) -> None:
    result = CliRunner().invoke(main, [flag])
    assert result.exit_code == 0, result.output
    assert result.output == f"tboardfs {version('tboardfs')} (python backend)\n"
