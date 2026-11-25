"""Render mounted cache misses through the source guard."""

from collections.abc import Callable
from errno import EIO, ENOENT
from pathlib import Path
from typing import Any

from tboardfs.errors import fuse_error
from tboardfs.event_source import EventSource
from tboardfs.extract import _IndexedBlobDecoder
from tboardfs.indexed_frame import IndexedFrame
from tboardfs.model import BinaryEntry
from tboardfs.node_source import _NodeSource
from tboardfs.render_node import render_node


def _render_miss(
    node: dict[str, Any],
    allowed: Callable[[Path], bool],
    mountpoint: Path | None,
    storage: Path | None,
) -> bytes:
    """Try a guarded frame read before falling back to ordinary rendering."""
    source = _NodeSource.path(node)
    if source is None:
        return render_node(node)
    data = _guarded_frame_bytes(node, source, allowed, mountpoint, storage)
    if data is not None:
        return data
    if not allowed(source):
        raise fuse_error(ENOENT)
    return render_node(node)


def _guarded_frame_bytes(
    node: dict[str, Any],
    source: Path,
    allowed: Callable[[Path], bool],
    mountpoint: Path | None,
    storage: Path | None,
) -> bytes | None:
    """Read one small frame through the checked descriptor for a mounted source."""
    raw = node["type"] == "raw"
    entry: BinaryEntry | None = node["entry"] if node["type"] == "binary" else None
    blob = entry.blob if entry is not None else None
    if raw:
        frame = node["frame"]
    elif blob is not None and blob.span is None:
        frame = blob.frame
    else:
        return None
    if mountpoint is None or not IndexedFrame._is_small_frame(frame):
        return None
    try:
        handle = EventSource.open(
            source, mountpoint=mountpoint, storage=storage, buffering=0
        )
    except OSError as error:
        raise fuse_error(EIO if allowed(source) else ENOENT) from error
    with handle:
        payload = IndexedFrame._read_small(source, frame, raw=raw, fd=handle.fileno())
    return payload if entry is None else _IndexedBlobDecoder.binary(entry, payload)
