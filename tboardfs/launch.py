"""Run the bundled Rust mount when the wheel ships one, and the Python mount otherwise."""

import importlib
import os
import sys
from pathlib import Path

BACKENDS = ("auto", "python", "rust")
BINARY = Path(__file__).with_name("bin") / "tboardfs-rust"


def _backend(args: list[str]) -> str:
    """Return the last `--backend` value before `--`, as both mounts parse it."""
    backend = "auto"
    words = iter(args)
    for word in words:
        if word == "--":
            break
        if word == "--backend":
            backend = next(words, "")
        elif word.startswith("--backend="):
            backend = word.removeprefix("--backend=")
    return backend.lower()


def main() -> None:
    """Forward the command line, unchanged, to the mount that `--backend` selects.

    `auto` (the default) runs the bundled Rust mount if the installed wheel contains an
    executable one, and the Python mount otherwise; `python` always runs the Python
    mount; `rust` requires the bundled binary. The launcher imports no third-party
    module before it replaces itself.
    """
    backend = _backend(sys.argv[1:])
    if backend not in BACKENDS:
        sys.stderr.write(
            f"tboardfs: --backend must be one of {', '.join(BACKENDS)}, "
            f"not {backend!r}\n"
        )
        sys.exit(2)
    bundled = BINARY.is_file() and os.access(BINARY, os.X_OK)
    if backend == "rust" and not bundled:
        sys.exit(
            "tboardfs: warning: --backend rust is not available: only the x86-64 and "
            "ARM64 Linux wheels bundle the Rust mount, and there is no executable "
            f"{BINARY}"
        )
    if bundled and backend != "python":
        os.execv(BINARY, ["tboardfs", *sys.argv[1:]])  # noqa: S606
    mount = importlib.import_module("tboardfs.cli").main
    mount()
