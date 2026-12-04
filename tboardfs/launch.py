"""Run the bundled Rust mount when the wheel ships one, and the Python mount otherwise."""

import importlib
import os
import sys
from pathlib import Path

ENGINE = "TBOARDFS_ENGINE"
ENGINES = ("auto", "python", "rust")
BINARY = Path(__file__).with_name("bin") / "tboardfs-rust"


def main() -> None:
    """Forward the command line to the mount that `TBOARDFS_ENGINE` selects.

    `auto` (the default) runs the bundled Rust mount if the installed wheel contains an
    executable one; `python` always runs the Python mount; `rust` requires the bundled
    binary. The launcher imports no third-party module before it replaces itself.
    """
    setting = os.environ.get(ENGINE, "auto").strip().lower() or "auto"
    if setting not in ENGINES:
        sys.exit(
            f"tboardfs: {ENGINE} must be one of {', '.join(ENGINES)}, not {setting!r}"
        )
    bundled = BINARY.is_file() and os.access(BINARY, os.X_OK)
    if setting == "rust" and not bundled:
        sys.exit(
            f"tboardfs: {ENGINE}=rust needs the x86-64 Linux wheel, "
            f"which bundles {BINARY}"
        )
    if bundled and setting != "python":
        os.execv(BINARY, ["tboardfs", *sys.argv[1:]])  # noqa: S606
    mount = importlib.import_module("tboardfs.cli").main
    mount()
