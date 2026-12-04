import importlib
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from tboardfs.cli import main  # prr: noqa: PRR015
    from tboardfs.constants import FIXED_TABS  # prr: noqa: PRR015
    from tboardfs.filesystem import TensorBoardFS  # prr: noqa: PRR015
    from tboardfs.indexer import parse_file  # prr: noqa: PRR015
    from tboardfs.paths import find_tensorboard_files  # prr: noqa: PRR015

__all__ = (
    "FIXED_TABS",
    "TensorBoardFS",
    "find_tensorboard_files",
    "main",
    "parse_file",
)

_OWNERS: Final = MappingProxyType(
    {
        "FIXED_TABS": "tboardfs.constants",
        "TensorBoardFS": "tboardfs.filesystem",
        "find_tensorboard_files": "tboardfs.paths",
        "main": "tboardfs.cli",
        "parse_file": "tboardfs.indexer",
    }
)


def __getattr__(name: str) -> object:
    """Import an export when it is used.

    The launcher imports this package before it hands over to the Rust mount, so the
    package itself must not load numpy, and the mount command needs libfuse.
    """
    owner = _OWNERS.get(name)
    if owner is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value: object = getattr(importlib.import_module(owner), name)
    return value
